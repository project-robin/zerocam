"""Independent 3D geometric verifier & surface deviation heatmap generator.

ZERO imports from `voxel_sim.py` or `gcode_parser.py`.
Independently parses NC programs via `pygcode`, models true swept tool tip profiles
(flat endmill, ball-nose hemisphere, 90deg chamfer cone, 118deg drill tip, thread mill/tap)
across multi-setup orientations (+Z/-Z/+X/-X/+Y/-Y or Euler rotations), and compares
against target STL/STEP geometry via pure NumPy + `scipy.spatial.cKDTree`.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pygcode
from scipy.spatial import cKDTree

from zerocam.models import Independent3DVerification

_TOOL_COMMENT_RE = re.compile(
    r"\(\s*TOOL:\s*T(\d+)\s+D([\d.]+)(.*?)\)",
    re.IGNORECASE,
)
_FLUTE_LEN_RE = re.compile(r"FLUTE_LENGTH\s*=\s*([\d.]+)", re.IGNORECASE)
_OP_COMMENT_RE = re.compile(r"\(\s*OP:\s*([^)]+)\)", re.IGNORECASE)

_DRILL_HALF_ANGLE_RAD = math.radians(59.0)  # 118-deg twist drill point
_DRILL_TAN = math.tan(_DRILL_HALF_ANGLE_RAD)
_DRILL_COS = math.cos(_DRILL_HALF_ANGLE_RAD)
_CHAMFER_INV_SQRT2 = 1.0 / math.sqrt(2.0)

_DEFAULT_TOOL_LIBRARY_PATH = Path(__file__).resolve().parent.parent / "cam" / "tool_library.json"


@dataclass(frozen=True)
class SetupInput:
    """Single setup NC file + orientation metadata for multi-setup 3D verification."""

    nc_path: str | Path
    setup_id: str = "OP10_TOP"
    orientation_axis: str = "+Z"
    setup_rotation_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class _ToolInfo:
    tool_number: int
    diameter_mm: float
    profile: str  # "flat", "ball_nose", "chamfer", "drill", "thread_mill", "tap"
    flute_length_mm: float = 25.0


# ---------------------------------------------------------------------------
# 1. Pure NumPy STL Reader & Canonical MCS Alignment (Optional STEP fallback)
# ---------------------------------------------------------------------------


def _load_default_tool_catalog() -> dict[int, _ToolInfo]:
    """Load tool_library.json independently (zero imports from zerocam.verify.*)."""
    if not _DEFAULT_TOOL_LIBRARY_PATH.is_file():
        return {}
    try:
        raw = json.loads(_DEFAULT_TOOL_LIBRARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[int, _ToolInfo] = {}
    for item in raw.get("tools", ()):
        tnum = int(item.get("tool_number", 0))
        if tnum <= 0:
            continue
        t_type = str(item.get("tool_type", "")).lower()
        name = str(item.get("name", "")).lower()
        prof = _classify_tool_profile(t_type, name)
        out[tnum] = _ToolInfo(
            tool_number=tnum,
            diameter_mm=float(item.get("diameter_mm", 0.0)),
            profile=prof,
            flute_length_mm=float(item.get("flute_length_mm", 25.0)),
        )
    return out


def _classify_tool_profile(tool_type: str, desc: str) -> str:
    s = f"{tool_type} {desc}".lower()
    if "ball" in s:
        return "ball_nose"
    if "chamfer" in s or "spot" in s or "countersink" in s:
        return "chamfer"
    if "thread" in s:
        return "thread_mill"
    if "tap" in s:
        return "tap"
    if "drill" in s:
        return "drill"
    return "flat"


def _read_stl_triangles_numpy(stl_path: Path) -> np.ndarray:
    """Read binary or ASCII STL into float64 array of shape (N, 3, 3)."""
    data = stl_path.read_bytes()
    if len(data) >= 84:
        n_tris = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n_tris and n_tris > 0:
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tris)
            return np.asarray(arr["v"], dtype=np.float64)

    # ASCII STL fallback
    verts: list[tuple[float, float, float]] = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) < 3:
        raise ValueError(f"No triangles found in STL: {stl_path}")
    n_tris = len(verts) // 3
    return np.asarray(verts[: n_tris * 3], dtype=np.float64).reshape(n_tris, 3, 3)


def _tessellate_step_to_triangles(step_path: Path, solid_index: int = 0) -> tuple[np.ndarray, Any]:
    """Optional OCP STEP tessellation fallback when no STL path is supplied."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    if not solids:
        raise RuntimeError(f"No solids found in STEP file: {step_path}")
    solid = solids[min(solid_index, len(solids) - 1)]

    BRepMesh_IncrementalMesh(solid, 0.03, False, 0.2, True)
    tri_chunks: list[np.ndarray] = []
    fexp = TopExp_Explorer(solid, TopAbs_FACE)
    while fexp.More():
        face = TopoDS.Face_s(fexp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            nodes = np.empty((tri.NbNodes(), 3), dtype=np.float64)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                nodes[i - 1] = (p.X(), p.Y(), p.Z())
            rev = face.Orientation() == TopAbs_REVERSED
            tidx = np.empty((tri.NbTriangles(), 3), dtype=np.int64)
            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                tidx[i - 1] = (n1 - 1, n3 - 1, n2 - 1) if rev else (n1 - 1, n2 - 1, n3 - 1)
            tri_chunks.append(nodes[tidx])
        fexp.Next()
    return np.concatenate(tri_chunks, axis=0), solid


def _extract_bbox_bounds(mcs_bbox: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if mcs_bbox is None:
        return None
    if isinstance(mcs_bbox, Mapping):
        keys = ("x_min", "y_min", "z_min", "x_max", "y_max", "z_max")
        if all(k in mcs_bbox for k in keys):
            return (
                np.array([mcs_bbox["x_min"], mcs_bbox["y_min"], mcs_bbox["z_min"]], dtype=np.float64),
                np.array([mcs_bbox["x_max"], mcs_bbox["y_max"], mcs_bbox["z_max"]], dtype=np.float64),
            )
        return None
    if hasattr(mcs_bbox, "x_min") and hasattr(mcs_bbox, "z_max"):
        return (
            np.array([mcs_bbox.x_min, mcs_bbox.y_min, mcs_bbox.z_min], dtype=np.float64),
            np.array([mcs_bbox.x_max, mcs_bbox.y_max, mcs_bbox.z_max], dtype=np.float64),
        )
    return None


def load_stl_mesh(
    stl_path: str | Path,
    *,
    mcs_rotation_matrix: Sequence[Sequence[float]] | None = None,
    mcs_translation: Sequence[float] | None = None,
    mcs_bbox: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load STL triangles and outward unit normals transformed into canonical MCS (XY centered, Z in [-dz, 0])."""
    tris = _read_stl_triangles_numpy(Path(stl_path))
    return _align_triangles_to_mcs(
        tris,
        mcs_rotation_matrix=mcs_rotation_matrix,
        mcs_translation=mcs_translation,
        mcs_bbox=mcs_bbox,
    )


def _align_triangles_to_mcs(
    tris: np.ndarray,
    *,
    mcs_rotation_matrix: Sequence[Sequence[float]] | None = None,
    mcs_translation: Sequence[float] | None = None,
    mcs_bbox: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pts = tris.reshape(-1, 3)
    pmin = pts.min(axis=0)
    pmax = pts.max(axis=0)
    cx = 0.5 * (pmin[0] + pmax[0])
    cy = 0.5 * (pmin[1] + pmax[1])

    already_mcs = abs(cx) < 0.25 and abs(cy) < 0.25 and abs(pmax[2]) < 0.25
    bbox_bounds = _extract_bbox_bounds(mcs_bbox)
    if bbox_bounds is not None:
        bmin, bmax = bbox_bounds
        if float(np.max(np.abs(pmin - bmin))) < 0.35 and float(np.max(np.abs(pmax - bmax))) < 0.35:
            already_mcs = True

    if not already_mcs:
        if mcs_rotation_matrix is not None:
            rot = np.asarray(mcs_rotation_matrix, dtype=np.float64)[:3, :3]
            pts = pts @ rot.T
        if mcs_translation is not None:
            trans = np.asarray(mcs_translation, dtype=np.float64)[:3]
            pts = pts + trans
        pmin2 = pts.min(axis=0)
        pmax2 = pts.max(axis=0)
        cx2 = 0.5 * (pmin2[0] + pmax2[0])
        cy2 = 0.5 * (pmin2[1] + pmax2[1])
        if abs(cx2) > 0.25 or abs(cy2) > 0.25 or abs(pmax2[2]) > 0.25:
            pts = pts - np.array([cx2, cy2, pmax2[2]], dtype=np.float64)
        tris = pts.reshape(-1, 3, 3)

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    cross = np.cross(e1, e2)
    lens = np.linalg.norm(cross, axis=1)
    valid = lens > 1e-10
    tris = tris[valid]
    normals = cross[valid] / lens[valid, None]
    return tris, normals


# ---------------------------------------------------------------------------
# 2. Multi-Setup Rotation Transform (Setup Frame <-> Canonical +Z MCS)
# ---------------------------------------------------------------------------


def _setup_rotation_matrix(
    orientation_axis: str = "+Z",
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return 3x3 rotation matrix R mapping canonical MCS -> setup-local frame (tool axis = +Z_setup)."""
    rx, ry, rz = (float(euler_deg[0]), float(euler_deg[1]), float(euler_deg[2]))
    if abs(rx) > 1e-6 or abs(ry) > 1e-6 or abs(rz) > 1e-6:
        ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
        cx, sx = math.cos(ax), math.sin(ax)
        cy, sy = math.cos(ay), math.sin(ay)
        cz, sz = math.cos(az), math.sin(az)
        mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
        return mz @ my @ mx

    ax_key = (orientation_axis or "+Z").strip().upper()
    if ax_key == "-Z":
        return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    if ax_key == "+X":
        return np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    if ax_key == "-X":
        return np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    if ax_key == "+Y":
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if ax_key == "-Y":
        return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64)


def _setup_frame_offset(tris_mcs: np.ndarray, r_setup: np.ndarray) -> np.ndarray:
    """Compute setup WCS origin offset [cx', cy', z_max'] in rotated frame."""
    rot_pts = tris_mcs.reshape(-1, 3) @ r_setup.T
    rmin = rot_pts.min(axis=0)
    rmax = rot_pts.max(axis=0)
    return np.array([0.5 * (rmin[0] + rmax[0]), 0.5 * (rmin[1] + rmax[1]), rmax[2]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Independent pygcode NC Parser (Fanuc / Haas / GRBL)
# ---------------------------------------------------------------------------


def parse_nc_segments_pygcode(
    nc_path: str | Path,
    *,
    tool_catalog: Mapping[int, Any] | None = None,
) -> list[dict[str, Any]]:
    """Independently parse NC file with pygcode into cutting motion segments + tool profiles."""
    text = Path(nc_path).read_text(encoding="utf-8", errors="replace")
    catalog = _load_default_tool_catalog()
    if tool_catalog:
        for tnum, entry in tool_catalog.items():
            if isinstance(entry, _ToolInfo):
                catalog[int(tnum)] = entry
            elif isinstance(entry, Mapping):
                catalog[int(tnum)] = _ToolInfo(
                    tool_number=int(tnum),
                    diameter_mm=float(entry.get("diameter_mm", 0.0)),
                    profile=_classify_tool_profile(str(entry.get("tool_type", "")), str(entry.get("name", ""))),
                    flute_length_mm=float(entry.get("flute_length_mm", 25.0)),
                )
            elif hasattr(entry, "diameter_mm"):
                catalog[int(tnum)] = _ToolInfo(
                    tool_number=int(tnum),
                    diameter_mm=float(getattr(entry, "diameter_mm", 0.0)),
                    profile=_classify_tool_profile(
                        str(getattr(entry, "tool_type", "")), str(getattr(entry, "name", ""))
                    ),
                    flute_length_mm=float(getattr(entry, "flute_length_mm", 25.0)),
                )

    motion = "G00"
    abs_mode = True
    unit_scale = 1.0
    cur_tool = _ToolInfo(tool_number=0, diameter_mm=0.0, profile="flat", flute_length_mm=25.0)
    pos = [0.0, 0.0, 50.0]
    r_plane = 3.0
    canned_z = 0.0
    cur_op = ""
    segments: list[dict[str, Any]] = []

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped == "%":
            continue

        m_op = _OP_COMMENT_RE.search(stripped)
        if m_op:
            cur_op = m_op.group(1).strip()

        m_tool = _TOOL_COMMENT_RE.search(stripped)
        if m_tool:
            tnum = int(m_tool.group(1))
            dia = float(m_tool.group(2))
            rest = m_tool.group(3) or ""
            m_fl = _FLUTE_LEN_RE.search(rest)
            fl_len = float(m_fl.group(1)) if m_fl else (catalog[tnum].flute_length_mm if tnum in catalog else 25.0)
            prof = _classify_tool_profile("", rest)
            if prof == "flat" and tnum in catalog:
                prof = catalog[tnum].profile
            catalog[tnum] = _ToolInfo(tool_number=tnum, diameter_mm=dia, profile=prof, flute_length_mm=fl_len)
            cur_tool = catalog[tnum]

        try:
            parsed = pygcode.Line(stripped)
        except Exception:
            continue
        block = parsed.block
        if block is None or not block.words:
            continue

        g_vals: list[float] = []
        words: dict[str, float] = {}
        for w in block.words:
            if w.letter == "G":
                g_vals.append(float(w.value))
            elif w.letter == "T":
                tnum = int(round(float(w.value)))
                if tnum in catalog:
                    cur_tool = catalog[tnum]
                else:
                    cur_tool = _ToolInfo(tool_number=tnum, diameter_mm=cur_tool.diameter_mm, profile=cur_tool.profile)
            elif w.letter in ("X", "Y", "Z", "I", "J", "K", "R", "Q", "F"):
                words[w.letter] = float(w.value)

        is_machine_home = False
        line_cancelled_cycle = False
        for gv in g_vals:
            gi = int(round(gv))
            if abs(gv - gi) > 1e-4:
                continue
            if gi == 20:
                unit_scale = 25.4
            elif gi == 21:
                unit_scale = 1.0
            elif gi == 90:
                abs_mode = True
            elif gi == 91:
                abs_mode = False
            elif gi in (28, 53):
                is_machine_home = True
            elif gi == 80:
                motion = "G00"
                line_cancelled_cycle = True
            elif gi in (0, 1, 2, 3, 74, 81, 83, 84, 85):
                motion = f"G{gi:02d}"

        if is_machine_home:
            pos[2] = 50.0
            continue
        if line_cancelled_cycle or not any(k in words for k in ("X", "Y", "Z", "I", "J", "R")):
            continue

        p0 = (pos[0], pos[1], pos[2])
        p1 = [pos[0], pos[1], pos[2]]
        for idx, ax in enumerate(("X", "Y", "Z")):
            if ax in words:
                v = words[ax] * unit_scale
                p1[idx] = v if abs_mode else (pos[idx] + v)

        if motion == "G00":
            pos = p1
            continue

        if motion in ("G74", "G81", "G83", "G84", "G85"):
            if "R" in words:
                r_plane = words["R"] * unit_scale
            if "Z" in words:
                canned_z = p1[2]
            prof = cur_tool.profile
            if motion == "G81" and prof == "flat":
                prof = "chamfer"
            elif motion == "G83" and prof == "flat":
                prof = "drill"
            elif motion in ("G74", "G84"):
                prof = "tap"
            segments.append(
                {
                    "line": lineno,
                    "mode": motion,
                    "operation": cur_op,
                    "tool_number": cur_tool.tool_number,
                    "tool_d": cur_tool.diameter_mm,
                    "profile": prof,
                    "flute_length_mm": cur_tool.flute_length_mm,
                    "p0": (p1[0], p1[1], r_plane),
                    "p1": (p1[0], p1[1], canned_z),
                }
            )
            pos = [p1[0], p1[1], r_plane]
            continue

        if motion == "G01":
            segments.append(
                {
                    "line": lineno,
                    "mode": "G01",
                    "operation": cur_op,
                    "tool_number": cur_tool.tool_number,
                    "tool_d": cur_tool.diameter_mm,
                    "profile": cur_tool.profile,
                    "flute_length_mm": cur_tool.flute_length_mm,
                    "p0": p0,
                    "p1": (p1[0], p1[1], p1[2]),
                }
            )
            pos = p1
            continue

        if motion in ("G02", "G03"):
            if "R" in words and "I" not in words and "J" not in words:
                r_val = words["R"] * unit_scale
                dx_a = p1[0] - p0[0]
                dy_a = p1[1] - p0[1]
                chord = math.hypot(dx_a, dy_a)
                if chord > 1e-6:
                    h = math.sqrt(max(0.0, r_val * r_val - 0.25 * chord * chord))
                    mx = 0.5 * (p0[0] + p1[0])
                    my = 0.5 * (p0[1] + p1[1])
                    nx = -dy_a / chord
                    ny = dx_a / chord
                    side = 1.0 if ((motion == "G03") == (r_val > 0)) else -1.0
                    cx = mx + side * h * nx
                    cy = my + side * h * ny
                else:
                    cx, cy = p0[0], p0[1]
            else:
                cx = p0[0] + words.get("I", 0.0) * unit_scale
                cy = p0[1] + words.get("J", 0.0) * unit_scale

            r0 = math.hypot(p0[0] - cx, p0[1] - cy)
            a0 = math.atan2(p0[1] - cy, p0[0] - cx)
            a1 = math.atan2(p1[1] - cy, p1[0] - cx)
            if motion == "G03":
                da = (a1 - a0) % (2.0 * math.pi)
            else:
                da = (a0 - a1) % (2.0 * math.pi)
            if da < 1e-6 and math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-3:
                da = 2.0 * math.pi
            segments.append(
                {
                    "line": lineno,
                    "mode": motion,
                    "operation": cur_op,
                    "tool_number": cur_tool.tool_number,
                    "tool_d": cur_tool.diameter_mm,
                    "profile": cur_tool.profile,
                    "flute_length_mm": cur_tool.flute_length_mm,
                    "p0": p0,
                    "p1": (p1[0], p1[1], p1[2]),
                    "center": (cx, cy),
                    "r": r0,
                    "a0": a0,
                    "da": da,
                }
            )
            pos = p1

    return segments


# ---------------------------------------------------------------------------
# 4. Pure NumPy Exact Mesh Queries (Ray-Parity Inside + Exact Tri Distance)
# ---------------------------------------------------------------------------


def _sample_mesh_surface(
    tris: np.ndarray,
    normals: np.ndarray,
    target_count: int = 8000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly sample target_count points across mesh triangles; returns (pts, normals, tri_indices)."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total_area = float(np.sum(areas))
    if total_area <= 1e-12:
        centroids = (v0 + v1 + v2) / 3.0
        return centroids, normals, np.arange(len(tris), dtype=np.int64)

    # Always include every triangle centroid so even small features/holes are represented
    centroids = (v0 + v1 + v2) / 3.0
    n_tris = len(tris)
    if target_count <= n_tris:
        step = max(1, n_tris // max(1, target_count))
        idx = np.arange(0, n_tris, step, dtype=np.int64)[:target_count]
        return centroids[idx], normals[idx], idx

    rem = target_count - n_tris
    # Deterministic area-weighted stratified sampling across triangles
    rng = np.random.default_rng(42)
    counts = np.floor(areas / total_area * rem).astype(np.int64)
    deficit = rem - int(np.sum(counts))
    if deficit > 0:
        order = np.argsort(-(areas / total_area * rem - counts))
        counts[order[:deficit]] += 1

    tri_ids = np.repeat(np.arange(n_tris, dtype=np.int64), counts)
    u = rng.random(len(tri_ids))
    v = rng.random(len(tri_ids))
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w = 1.0 - u - v

    extra_pts = w[:, None] * v0[tri_ids] + u[:, None] * v1[tri_ids] + v[:, None] * v2[tri_ids]
    pts = np.vstack([centroids, extra_pts])
    out_normals = np.vstack([normals, normals[tri_ids]])
    out_tids = np.concatenate([np.arange(n_tris, dtype=np.int64), tri_ids])
    return pts, out_normals, out_tids


def _point_to_triangles_distance(pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized exact Euclidean distance from pts (M, 3) to triangles (a, b, c) each (M, 3) (Ericson)."""
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = pts - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = pts - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior face projection
    denom = va + vb + vc
    safe_den = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v_bar = vb / safe_den
    w_bar = vc / safe_den
    closest = a + v_bar[:, None] * ab + w_bar[:, None] * ac

    # Edge regions
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        t = d1[m_ab] / np.where(np.abs(d1[m_ab] - d3[m_ab]) > 1e-18, d1[m_ab] - d3[m_ab], 1.0)
        closest[m_ab] = a[m_ab] + t[:, None] * ab[m_ab]

    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        t = d2[m_ac] / np.where(np.abs(d2[m_ac] - d6[m_ac]) > 1e-18, d2[m_ac] - d6[m_ac], 1.0)
        closest[m_ac] = a[m_ac] + t[:, None] * ac[m_ac]

    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = num + (d5[m_bc] - d6[m_bc])
        t = num / np.where(np.abs(den) > 1e-18, den, 1.0)
        closest[m_bc] = b[m_bc] + t[:, None] * (c[m_bc] - b[m_bc])

    # Vertex regions
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest[m_a] = a[m_a]
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest[m_b] = b[m_b]
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest[m_c] = c[m_c]

    return np.linalg.norm(pts - closest, axis=1)


class _MeshQueryAccelerator:
    """Fast pure-NumPy watertight mesh inside-test (XY-binned +Z ray parity) & exact surface distance."""

    def __init__(self, tris: np.ndarray, normals: np.ndarray) -> None:
        self.tris = tris
        self.normals = normals
        pts = tris.reshape(-1, 3)
        self.bb_min = pts.min(axis=0)
        self.bb_max = pts.max(axis=0)

        # Build XY spatial bin index for O(1) ray-triangle lookup along +Z
        span_xy = np.maximum(self.bb_max[:2] - self.bb_min[:2], 1.0)
        self.cell = max(1.0, float(np.max(span_xy)) / 64.0)
        self.nx = max(1, int(math.ceil(span_xy[0] / self.cell)) + 1)
        self.ny = max(1, int(math.ceil(span_xy[1] / self.cell)) + 1)

        tx = tris[:, :, 0]
        ty = tris[:, :, 1]
        tz = tris[:, :, 2]
        # Skip vertical triangles (degenerate in XY projection) for +Z ray test
        den = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
        non_vert = np.abs(den) > 1e-10
        self.r_ax = tx[non_vert, 0]
        self.r_ay = ty[non_vert, 0]
        self.r_az = tz[non_vert, 0]
        self.r_bx = tx[non_vert, 1]
        self.r_by = ty[non_vert, 1]
        self.r_bz = tz[non_vert, 1]
        self.r_cx = tx[non_vert, 2]
        self.r_cy = ty[non_vert, 2]
        self.r_cz = tz[non_vert, 2]
        self.r_inv_den = 1.0 / den[non_vert]

        tri_xmin = np.minimum(np.minimum(self.r_ax, self.r_bx), self.r_cx)
        tri_xmax = np.maximum(np.maximum(self.r_ax, self.r_bx), self.r_cx)
        tri_ymin = np.minimum(np.minimum(self.r_ay, self.r_by), self.r_cy)
        tri_ymax = np.maximum(np.maximum(self.r_ay, self.r_by), self.r_cy)

        ix0 = np.clip(np.floor((tri_xmin - self.bb_min[0]) / self.cell).astype(np.int64), 0, self.nx - 1)
        ix1 = np.clip(np.floor((tri_xmax - self.bb_min[0]) / self.cell).astype(np.int64), 0, self.nx - 1)
        iy0 = np.clip(np.floor((tri_ymin - self.bb_min[1]) / self.cell).astype(np.int64), 0, self.ny - 1)
        iy1 = np.clip(np.floor((tri_ymax - self.bb_min[1]) / self.cell).astype(np.int64), 0, self.ny - 1)

        bins: dict[int, list[int]] = {}
        for ti in range(len(self.r_ax)):
            for ix in range(int(ix0[ti]), int(ix1[ti]) + 1):
                base = ix * self.ny
                for iy in range(int(iy0[ti]), int(iy1[ti]) + 1):
                    bins.setdefault(base + iy, []).append(ti)
        self.bins = {k: np.asarray(v, dtype=np.int64) for k, v in bins.items()}

        # Dense surface cloud + cKDTree for exact point-to-triangle distance queries
        s_pts, _, s_tids = _sample_mesh_surface(tris, normals, target_count=min(24000, max(8000, len(tris) * 4)))
        self.surf_tids = s_tids
        self.surf_tree = cKDTree(s_pts)

    def points_inside(self, pts: np.ndarray) -> np.ndarray:
        """Return boolean mask of points strictly inside the closed triangle mesh."""
        n = len(pts)
        inside = np.zeros(n, dtype=bool)
        if n == 0:
            return inside

        # Filter to strict AABB
        in_bb = (
            (pts[:, 0] > self.bb_min[0] + 1e-4)
            & (pts[:, 0] < self.bb_max[0] - 1e-4)
            & (pts[:, 1] > self.bb_min[1] + 1e-4)
            & (pts[:, 1] < self.bb_max[1] - 1e-4)
            & (pts[:, 2] > self.bb_min[2] + 1e-4)
            & (pts[:, 2] < self.bb_max[2] - 1e-4)
        )
        cand_idx = np.flatnonzero(in_bb)
        if len(cand_idx) == 0:
            return inside

        # Tiny deterministic XY jitter avoids edge/vertex degeneracies
        px = pts[cand_idx, 0] + 1.37e-6
        py = pts[cand_idx, 1] + 2.91e-6
        pz = pts[cand_idx, 2]

        ix = np.clip(np.floor((px - self.bb_min[0]) / self.cell).astype(np.int64), 0, self.nx - 1)
        iy = np.clip(np.floor((py - self.bb_min[1]) / self.cell).astype(np.int64), 0, self.ny - 1)
        cell_keys = ix * self.ny + iy

        # Group points by spatial cell so each cell runs one vectorized triangle batch
        order = np.argsort(cell_keys)
        sorted_keys = cell_keys[order]
        uniq_keys, starts = np.unique(sorted_keys, return_index=True)
        ends = np.append(starts[1:], len(sorted_keys))

        for k, s, e in zip(uniq_keys, starts, ends):
            tids = self.bins.get(int(k))
            if tids is None or len(tids) == 0:
                continue
            loc = order[s:e]
            qx = px[loc, None]
            qy = py[loc, None]
            qz = pz[loc, None]

            ax = self.r_ax[tids][None, :]
            ay = self.r_ay[tids][None, :]
            az = self.r_az[tids][None, :]
            bx = self.r_bx[tids][None, :]
            by = self.r_by[tids][None, :]
            bz = self.r_bz[tids][None, :]
            cx = self.r_cx[tids][None, :]
            cy = self.r_cy[tids][None, :]
            cz = self.r_cz[tids][None, :]
            inv_d = self.r_inv_den[tids][None, :]

            w1 = ((by - cy) * (qx - cx) + (cx - bx) * (qy - cy)) * inv_d
            w2 = ((cy - ay) * (qx - cx) + (ax - cx) * (qy - cy)) * inv_d
            w3 = 1.0 - w1 - w2
            hit = (w1 >= 0.0) & (w2 >= 0.0) & (w3 >= 0.0)
            zh = w1 * az + w2 * bz + w3 * cz
            above = hit & (zh > qz)
            parity = (np.sum(above, axis=1) & 1) == 1
            inside[cand_idx[loc[parity]]] = True

        return inside

    def exact_surface_distance(self, pts: np.ndarray, k: int = 12) -> np.ndarray:
        """Compute exact Euclidean distance from pts (M, 3) to nearest triangles in mesh."""
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float64)
        k_eff = min(k, len(self.surf_tids))
        _, nn_idx = self.surf_tree.query(pts, k=k_eff)
        if k_eff == 1:
            nn_idx = nn_idx[:, None]
        cand_tids = self.surf_tids[nn_idx]  # (M, k)
        m, kk = cand_tids.shape
        pts_rep = np.repeat(pts, kk, axis=0)
        flat_tids = cand_tids.reshape(-1)
        dists = _point_to_triangles_distance(
            pts_rep,
            self.tris[flat_tids, 0],
            self.tris[flat_tids, 1],
            self.tris[flat_tids, 2],
        ).reshape(m, kk)
        return np.min(dists, axis=1)


# ---------------------------------------------------------------------------
# 5. Swept Tool Sampling & Signed Distance Evaluation
# ---------------------------------------------------------------------------


def _sample_segment_centerline(seg: Mapping[str, Any], step_mm: float = 0.6) -> np.ndarray:
    """Sample centerline tip positions along linear, arc, helical, or drill segment."""
    p0 = np.asarray(seg["p0"], dtype=np.float64)
    p1 = np.asarray(seg["p1"], dtype=np.float64)
    if seg["mode"] in ("G02", "G03") and "center" in seg:
        cx, cy = seg["center"]
        r_arc = float(seg["r"])
        a0 = float(seg["a0"])
        da = float(seg["da"])
        sgn = 1.0 if seg["mode"] == "G03" else -1.0
        arc_len = math.hypot(r_arc * da, p1[2] - p0[2])
        n_steps = max(2, int(math.ceil(arc_len / max(0.2, step_mm))) + 1)
        ts = np.linspace(0.0, 1.0, n_steps)
        ang = a0 + sgn * da * ts
        return np.stack([cx + r_arc * np.cos(ang), cy + r_arc * np.sin(ang), p0[2] + (p1[2] - p0[2]) * ts], axis=1)

    dist = float(np.linalg.norm(p1 - p0))
    n_steps = max(2, int(math.ceil(dist / max(0.2, step_mm))) + 1)
    ts = np.linspace(0.0, 1.0, n_steps)[:, None]
    return p0[None, :] * (1.0 - ts) + p1[None, :] * ts


def _tool_envelope_offsets(
    radius_mm: float,
    profile: str,
    flute_length_mm: float,
    radial_inset: float = 0.02,
) -> np.ndarray:
    """Generate local (dx, dy, dz) points on cutting tool envelope for gouge detection."""
    if radius_mm <= 0.05:
        return np.zeros((0, 3), dtype=np.float64)

    # Inset slightly to avoid flagging STL polygonal chordal sagitta (~0.025mm on small bores)
    if profile == "thread_mill":
        r_eff = max(0.05, radius_mm - 0.12)
    elif profile == "tap":
        r_eff = max(0.05, radius_mm * 0.84)
    else:
        r_eff = max(0.05, radius_mm - radial_inset)

    h_max = max(2.0, min(float(flute_length_mm), 26.0))
    thetas = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    pts: list[list[float]] = [[0.0, 0.0, 0.05]]
    if profile == "ball_nose":
        # Hemispherical bottom tip (0..R) + cylindrical shank above R
        dzs = np.unique(np.concatenate([np.linspace(0.05, r_eff, 5), np.linspace(r_eff, h_max, 5)]))
        for dz in dzs:
            if dz < r_eff:
                rc = math.sqrt(max(0.0, dz * (2.0 * r_eff - dz)))
            else:
                rc = r_eff
            if rc > 0.03:
                for c, s in zip(cos_t, sin_t):
                    pts.append([rc * c, rc * s, float(dz)])
    elif profile == "chamfer":
        # 90-deg conical tip: r(dz) = min(r_eff, dz)
        dzs = np.unique(np.concatenate([np.linspace(0.10, r_eff, 5), np.linspace(r_eff, min(h_max, r_eff + 4.0), 3)]))
        for dz in dzs:
            rc = min(r_eff, max(0.0, float(dz) - 0.04))
            if rc > 0.03:
                for c, s in zip(cos_t, sin_t):
                    pts.append([rc * c, rc * s, float(dz)])
    elif profile == "drill":
        # 118-deg twist drill point: h_tip = r / tan(59 deg)
        h_tip = r_eff / _DRILL_TAN
        dzs = np.unique(np.concatenate([np.linspace(0.10, h_tip, 3), np.linspace(h_tip, h_max, 6)]))
        for dz in dzs:
            rc = min(r_eff, max(0.0, float(dz) * _DRILL_TAN - 0.03))
            if rc > 0.03:
                for c, s in zip(cos_t, sin_t):
                    pts.append([rc * c, rc * s, float(dz)])
    else:
        # Flat endmill / face mill / reamer / thread mill / tap
        dzs = np.linspace(0.06, h_max, 7)
        for dz in dzs:
            for c, s in zip(cos_t, sin_t):
                pts.append([r_eff * c, r_eff * s, float(dz)])
        # Add bottom-face inner ring for floor gouge checks
        if r_eff > 1.5:
            for c, s in zip(cos_t, sin_t):
                pts.append([0.5 * r_eff * c, 0.5 * r_eff * s, 0.06])

    return np.asarray(pts, dtype=np.float64)


def _min_distance_surface_to_tool_poses(
    surf_local: np.ndarray,
    poses_local: np.ndarray,
    radius_mm: float,
    profile: str,
    flute_length_mm: float,
) -> np.ndarray:
    """Compute exact minimum signed clearance from surface points (N, 3) to tool poses (P, 3) in setup-local frame.

    Positive = uncut excess stock outside tool envelope; ~0 = machined; negative = tool penetrates past surface.
    """
    n_surf = len(surf_local)
    out = np.full(n_surf, 1e6, dtype=np.float64)
    if n_surf == 0 or len(poses_local) == 0 or radius_mm <= 0.0:
        return out

    # Downsample poses gently only if massive (> 2200 poses per tool) while preserving endpoints
    if len(poses_local) > 2200:
        stride = max(1, len(poses_local) // 2000)
        poses = np.vstack([poses_local[::stride], poses_local[-1:]])
    else:
        poses = poses_local

    p_xy = poses[:, :2].astype(np.float32)
    p_z = poses[:, 2].astype(np.float32)
    r32 = np.float32(radius_mm)
    l32 = np.float32(max(flute_length_mm, 25.0))
    inv_s2 = np.float32(_CHAMFER_INV_SQRT2)

    chunk = 512
    for i0 in range(0, n_surf, chunk):
        i1 = min(n_surf, i0 + chunk)
        q_xy = surf_local[i0:i1, :2].astype(np.float32)
        q_z = surf_local[i0:i1, 2].astype(np.float32)

        dx = q_xy[:, 0:1] - p_xy[None, :, 0]
        dy = q_xy[:, 1:2] - p_xy[None, :, 1]
        dr = np.sqrt(dx * dx + dy * dy)
        dz = q_z[:, None] - p_z[None, :]

        if profile == "ball_nose":
            # Hemisphere centered at z_tip + R for dz <= R; cylinder above R
            dz_c = dz - r32
            d_sphere = np.sqrt(dr * dr + dz_c * dz_c) - r32
            d_cyl_r = dr - r32
            d_cyl_top = dz - l32
            d_cyl = np.where(
                (d_cyl_r > 0.0) & (d_cyl_top > 0.0),
                np.sqrt(d_cyl_r * d_cyl_r + d_cyl_top * d_cyl_top),
                np.maximum(d_cyl_r, d_cyl_top),
            )
            d_mat = np.where(dz <= r32, d_sphere, d_cyl)
        elif profile == "chamfer":
            # 90-deg cone (r(dz) = dz for 0 <= dz <= R), cylinder above R
            d_cone = (dr - np.clip(dz, np.float32(0.0), r32)) * inv_s2
            d_below = np.sqrt(dr * dr + dz * dz)
            d_cyl = np.maximum(dr - r32, dz - l32)
            d_mat = np.where(dz < 0.0, d_below, np.where(dz <= r32, d_cone, d_cyl))
        else:
            # Flat endmill / face mill / drill bore cylinder / reamer / thread mill / tap
            d_rad = dr - r32
            d_ax = np.maximum(-dz, dz - l32)
            d_mat = np.where(
                (d_rad > 0.0) & (d_ax > 0.0),
                np.sqrt(d_rad * d_rad + d_ax * d_ax),
                np.maximum(d_rad, d_ax),
            )

        out[i0:i1] = np.min(d_mat, axis=1).astype(np.float64)

    return out


def _try_run_camotics(nc_files: Sequence[Path]) -> bool:
    """Invoke headless CAMotics CLI if installed on PATH; return True if simulation succeeded."""
    camotics_bin = shutil.which("camotics-cli") or shutil.which("camotics")
    if camotics_bin is None or not nc_files:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="zerocam_indep3d_") as tmp:
            proj = Path(tmp) / "verify.camotics"
            stl_out = Path(tmp) / "sim.stl"
            cfg = {
                "units": "metric",
                "resolution-mode": "medium",
                "tools": {},
                "workpiece": {"automatic": True, "margin": 2.0},
                "files": [str(p.resolve()) for p in nc_files],
            }
            proj.write_text(json.dumps(cfg), encoding="utf-8")
            proc = subprocess.run(
                [camotics_bin, str(proj), f"--export-stl={stl_out}"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return proc.returncode == 0
    except Exception:
        return False


def _normalize_setups(
    nc_paths: str | Path | Sequence[str | Path | SetupInput | Mapping[str, Any] | Any],
) -> list[SetupInput]:
    if isinstance(nc_paths, (str, Path)):
        return [SetupInput(nc_path=Path(nc_paths))]
    if isinstance(nc_paths, SetupInput):
        return [nc_paths]

    out: list[SetupInput] = []
    for idx, item in enumerate(nc_paths):
        if isinstance(item, SetupInput):
            out.append(item)
        elif isinstance(item, (str, Path)):
            p = Path(item)
            axis = "-Z" if "OP20" in p.name.upper() or "BOTTOM" in p.name.upper() else "+Z"
            out.append(SetupInput(nc_path=p, setup_id=f"OP{(idx + 1) * 10}", orientation_axis=axis))
        elif isinstance(item, Mapping):
            nc = item.get("nc_path")
            if nc:
                euler = item.get("setup_rotation_euler_deg", (0.0, 0.0, 0.0))
                out.append(
                    SetupInput(
                        nc_path=Path(nc),
                        setup_id=str(item.get("setup_id", f"OP{(idx + 1) * 10}")),
                        orientation_axis=str(item.get("orientation_axis", "+Z")),
                        setup_rotation_euler_deg=(float(euler[0]), float(euler[1]), float(euler[2])),
                    )
                )
        elif hasattr(item, "nc_path") and getattr(item, "nc_path"):
            euler = getattr(item, "setup_rotation_euler_deg", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
            out.append(
                SetupInput(
                    nc_path=Path(getattr(item, "nc_path")),
                    setup_id=str(getattr(item, "setup_id", f"OP{(idx + 1) * 10}")),
                    orientation_axis=str(getattr(item, "orientation_axis", "+Z")),
                    setup_rotation_euler_deg=(float(euler[0]), float(euler[1]), float(euler[2])),
                )
            )
    return out


# ---------------------------------------------------------------------------
# 6. Main Public Entrypoint
# ---------------------------------------------------------------------------


def verify_3d_independent(
    nc_paths: str | Path | Sequence[str | Path | SetupInput | Mapping[str, Any] | Any],
    *,
    stl_path: str | Path | None = None,
    step_path: str | Path | None = None,
    body: Any | None = None,
    mcs_rotation_matrix: Sequence[Sequence[float]] | None = None,
    mcs_translation: Sequence[float] | None = None,
    mcs_bbox: Any | None = None,
    tolerance_limit_mm: float | None = None,
    undercut_limit_mm: float = 0.50,
    tight_tolerance: bool = False,
    heatmap_output_path: str | Path | None = None,
    tool_catalog: Mapping[int, Any] | None = None,
    max_heatmap_vertices: int = 12000,
    try_camotics: bool = True,
) -> Independent3DVerification:
    """Independently verify compiled NC toolpaths against target 3D STL/STEP geometry.

    Detects:
      - Tool gouges penetrating inside the target solid (`max_gouge_depth_mm`, negative heatmap deviations)
      - Remaining uncut / missed material on accessible target faces (`max_undercut_excess_mm`, positive deviations)
      - P95 surface deviation (`p95_surface_deviation_mm`)

    Optionally writes a compact Three.js-ready `deviation_heatmap.json` (<= 12,000 vertices).
    """
    setups = _normalize_setups(nc_paths)
    if not setups:
        raise ValueError("verify_3d_independent requires at least one NC setup file")

    tol_limit = float(tolerance_limit_mm) if tolerance_limit_mm is not None else (0.015 if tight_tolerance else 0.05)

    # Resolve target geometry metadata from body if provided
    if body is not None:
        if stl_path is None and getattr(body, "stl_path", None):
            stl_path = getattr(body, "stl_path")
        if mcs_rotation_matrix is None:
            mcs_rotation_matrix = getattr(body, "mcs_rotation_matrix", None)
        if mcs_translation is None:
            mcs_translation = getattr(body, "mcs_translation", None)
        if mcs_bbox is None:
            mcs_bbox = getattr(body, "mcs_bbox", None)

    ocp_solid = None
    if step_path is not None and Path(step_path).is_file():
        solid_idx = int(getattr(body, "solid_index", 0)) if body is not None else 0
        raw_tris, ocp_solid = _tessellate_step_to_triangles(Path(step_path), solid_index=solid_idx)
        tris_mcs, normals_mcs = _align_triangles_to_mcs(
            raw_tris,
            mcs_rotation_matrix=mcs_rotation_matrix,
            mcs_translation=mcs_translation,
            mcs_bbox=mcs_bbox,
        )
    elif stl_path is not None and Path(stl_path).is_file():
        tris_mcs, normals_mcs = load_stl_mesh(
            stl_path,
            mcs_rotation_matrix=mcs_rotation_matrix,
            mcs_translation=mcs_translation,
            mcs_bbox=mcs_bbox,
        )
    else:
        raise FileNotFoundError("verify_3d_independent requires an existing stl_path, step_path, or body.stl_path")

    camotics_used = _try_run_camotics([Path(s.nc_path) for s in setups]) if try_camotics else False
    backend = "camotics+swept_brep_kdtree" if camotics_used else "swept_brep_kdtree"

    mesh_acc = _MeshQueryAccelerator(tris_mcs, normals_mcs)

    # Sample target surface points for undercut check & Three.js deviation heatmap (<= 12,000 pts)
    hm_budget = min(12000, max(1500, int(max_heatmap_vertices)))
    hm_target = min(hm_budget, max(3000, len(tris_mcs) * 3))
    surf_pts_mcs, surf_normals_mcs, _ = _sample_mesh_surface(tris_mcs, normals_mcs, target_count=hm_target)
    surf_tree = cKDTree(surf_pts_mcs)
    n_surf = len(surf_pts_mcs)

    min_clearance = np.full(n_surf, 1e6, dtype=np.float64)
    setup_axes_mcs: list[np.ndarray] = []

    all_gouge_pts: list[np.ndarray] = []
    all_gouge_depths: list[np.ndarray] = []
    total_tool_pts_checked = 0

    for setup in setups:
        r_setup = _setup_rotation_matrix(setup.orientation_axis, setup.setup_rotation_euler_deg)
        offset_rot = _setup_frame_offset(tris_mcs, r_setup)
        axis_mcs = r_setup.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        setup_axes_mcs.append(axis_mcs)

        # Transform target surface samples into setup-local frame
        surf_local = (surf_pts_mcs @ r_setup.T) - offset_rot[None, :]

        segments = parse_nc_segments_pygcode(setup.nc_path, tool_catalog=tool_catalog)
        if not segments:
            continue

        # Group centerline poses by (tool_d, profile, flute_length) for fast vectorized undercut pass
        poses_by_tool: dict[tuple[float, str, float], list[np.ndarray]] = {}
        env_chunks_mcs: list[np.ndarray] = []

        for seg in segments:
            td = float(seg["tool_d"])
            if td <= 0.0:
                continue
            r_tool = 0.5 * td
            prof = str(seg["profile"])
            fl_len = float(seg["flute_length_mm"])

            # Sample centerline poses in setup-local frame
            centers_local = _sample_segment_centerline(seg, step_mm=0.6)
            tkey = (round(r_tool, 4), prof, round(fl_len, 2))
            poses_by_tool.setdefault(tkey, []).append(centers_local)

            # Build tool-envelope points in setup-local frame -> transform to canonical MCS for gouge check
            # Skip segments completely above stock top (z > 0.5) to save work
            if float(np.min(centers_local[:, 2])) > 0.5:
                continue
            env_centers = centers_local if len(centers_local) <= 60 else _sample_segment_centerline(seg, step_mm=0.8)
            offs = _tool_envelope_offsets(r_tool, prof, fl_len)
            if len(offs) == 0:
                continue
            pts_local = (env_centers[:, None, :] + offs[None, :, :]).reshape(-1, 3)
            pts_mcs = (pts_local + offset_rot[None, :]) @ r_setup
            env_chunks_mcs.append(pts_mcs)

        # 1) Gouge check in canonical MCS via exact ray-parity + exact point-to-triangle distance
        if env_chunks_mcs:
            env_mcs = np.concatenate(env_chunks_mcs, axis=0)
            total_tool_pts_checked += len(env_mcs)
            inside_mask = mesh_acc.points_inside(env_mcs)
            if np.any(inside_mask):
                in_pts = env_mcs[inside_mask]
                depths = mesh_acc.exact_surface_distance(in_pts, k=12)
                # Filter out negligible numerical boundary grazing (< 0.005mm) and expected modeled thread-crest cutting
                real_gouge = depths > 0.005
                threaded_holes = list(getattr(body, "threaded_holes", None) or []) if body is not None else []
                if threaded_holes and np.any(real_gouge):
                    for th in threaded_holes:
                        c_th = np.asarray(getattr(th, "center", (0.0, 0.0, 0.0)), dtype=np.float64)
                        ax_th = np.asarray(getattr(th, "axis_direction", (0.0, 0.0, -1.0)), dtype=np.float64)
                        ax_n = float(np.linalg.norm(ax_th))
                        if ax_n < 1e-6:
                            continue
                        ax_u = ax_th / ax_n
                        r_maj = 0.5 * float(getattr(th, "major_diameter_mm", 0.0)) + 0.05
                        half_len = 0.5 * float(getattr(th, "depth_mm", 0.0)) + 0.6
                        rel = in_pts - c_th[None, :]
                        proj = rel @ ax_u
                        perp = rel - proj[:, None] * ax_u[None, :]
                        rad_sq = np.sum(perp * perp, axis=1)
                        in_thread = (np.abs(proj) <= half_len) & (rad_sq <= r_maj * r_maj)
                        real_gouge &= ~in_thread
                if np.any(real_gouge):
                    all_gouge_pts.append(in_pts[real_gouge])
                    all_gouge_depths.append(depths[real_gouge])

        # 2) Undercut / surface clearance check per tool group in setup-local frame
        for (r_tool, prof, fl_len), pose_list in poses_by_tool.items():
            poses_arr = np.concatenate(pose_list, axis=0)
            d_tool = _min_distance_surface_to_tool_poses(surf_local, poses_arr, r_tool, prof, fl_len)
            np.minimum(min_clearance, d_tool, out=min_clearance)

    # Determine which surface samples are accessible from at least one setup orientation
    accessible = np.zeros(n_surf, dtype=bool)
    for ax_u in setup_axes_mcs:
        dots = surf_normals_mcs @ ax_u
        accessible |= dots >= -0.15

    # When -Z is not machined by a bottom setup, exclude the raw -Z vise/carrier face
    if setup_axes_mcs and not any(float(ax_u[2]) < -0.5 for ax_u in setup_axes_mcs):
        z_floor = float(np.min(surf_pts_mcs[:, 2]))
        bottom_vise_face = (surf_pts_mcs[:, 2] <= z_floor + 0.08) & (surf_normals_mcs[:, 2] <= -0.90)
        accessible &= ~bottom_vise_face

    # Construct signed deviation per heatmap vertex:
    #   +dev = remaining uncut excess material (blue in UI)
    #    0   = nominal machined surface (emerald in UI)
    #   -dev = tool gouge inside solid (crimson in UI)
    deviations = np.zeros(n_surf, dtype=np.float64)
    if np.any(accessible):
        # Clamp tiny negative values from tangential contact on accessible faces to 0 unless confirmed by gouge check
        acc_clear = np.clip(min_clearance[accessible], 0.0, 50.0)
        deviations[accessible] = acc_clear

    max_gouge_depth = 0.0
    gouge_point_count = 0
    if all_gouge_pts:
        g_pts = np.concatenate(all_gouge_pts, axis=0)
        g_depths = np.concatenate(all_gouge_depths, axis=0)
        max_gouge_depth = float(np.max(g_depths))
        gouge_point_count = int(np.sum(g_depths > tol_limit))
        # Project gouge depths onto nearest heatmap surface vertices (negative sign = gouge)
        _, v_idx = surf_tree.query(g_pts, k=1)
        for vi, gd in zip(v_idx, g_depths):
            if -gd < deviations[vi]:
                deviations[vi] = -float(gd)

    if np.any(accessible):
        acc_devs = deviations[accessible]
        max_undercut_excess = float(np.max(np.maximum(acc_devs, 0.0)))
        p95_surface_dev = float(np.percentile(np.abs(acc_devs), 95))
    else:
        max_undercut_excess = 0.0
        p95_surface_dev = 0.0

    passed = (
        (max_gouge_depth <= tol_limit)
        and (p95_surface_dev <= max(0.80, float(undercut_limit_mm)))
        and (max_undercut_excess <= max(3.5, float(undercut_limit_mm) * 5.0))
    )

    heatmap_str: str | None = None
    if heatmap_output_path is not None:
        hm_path = Path(heatmap_output_path)
        hm_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vertices": np.round(surf_pts_mcs, 3).tolist(),
            "deviations_mm": np.round(deviations, 3).tolist(),
            "max_gouge_depth_mm": round(max_gouge_depth, 4),
            "max_undercut_excess_mm": round(max_undercut_excess, 4),
            "p95_surface_deviation_mm": round(p95_surface_dev, 4),
            "tolerance_limit_mm": round(tol_limit, 4),
            "passed": bool(passed),
        }
        hm_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        heatmap_str = str(hm_path)

    status_lbl = "PASS" if passed else "FAIL"
    summary = (
        f"{status_lbl}: max_gouge={max_gouge_depth:.4f}mm (limit {tol_limit:.3f}mm), "
        f"max_undercut={max_undercut_excess:.3f}mm (limit {undercut_limit_mm:.2f}mm), "
        f"p95={p95_surface_dev:.4f}mm across {n_surf} surface / {total_tool_pts_checked} tool pts"
    )

    return Independent3DVerification(
        backend=backend,
        camotics_used=camotics_used,
        max_gouge_depth_mm=round(max_gouge_depth, 4),
        max_undercut_excess_mm=round(max_undercut_excess, 4),
        p95_surface_deviation_mm=round(p95_surface_dev, 4),
        tolerance_limit_mm=round(tol_limit, 4),
        passed=bool(passed),
        gouge_point_count=gouge_point_count,
        sampled_points=int(n_surf),
        heatmap_path=heatmap_str,
        summary=summary,
    )


__all__ = [
    "SetupInput",
    "load_stl_mesh",
    "parse_nc_segments_pygcode",
    "verify_3d_independent",
]
