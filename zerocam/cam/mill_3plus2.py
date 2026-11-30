"""Deterministic B-Rep 3+2 Indexed 5-Axis CNC CAM Compiler (Fanuc G68.2/G53.1/G69 & Haas G254/G255)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon, box as shapely_box
from shapely.ops import unary_union

from zerocam.cam import load_tool_library, resolve_material_spec, sanitize_filename
from zerocam.cam.posts import get_post_processor
from zerocam.cam.posts.ir import (
    CancelTiltedWorkPlaneOp,
    CommentOp,
    LinearOp,
    ProgramHeader,
    ProgramIR,
    RapidOp,
    TiltedWorkPlaneOp,
    ToolChangeOp,
    ToolpathOp,
)
from zerocam.config import (
    DEFAULT_POST_PROCESSOR,
    MACHINE_5AXIS_B_MAX_DEG,
    MACHINE_5AXIS_B_MIN_DEG,
    MACHINE_5AXIS_C_MAX_DEG,
    MACHINE_5AXIS_C_MIN_DEG,
    MACHINE_MAX_RPM,
)
from zerocam.models import (
    BodyFeatures,
    BoundingBox,
    MaterialSpec,
    PartPolicyDecision,
    ProcessType,
    SetupProgram,
    ToolSpec,
    ToolpathMove,
)

# Through-holes longer than this (and longer than L/D below) are drilled from both ends.
from zerocam.cam.tool_reach import max_cut_depth_mm, max_stickout_mm  # noqa: E402

SPLIT_THROUGH_HOLE_MIN_DEPTH_MM = 40.0
SPLIT_THROUGH_HOLE_MIN_L_OVER_D = 5.0
# Holes smaller than this are always drilled with an exact-size (micro) drill, never helically bored.
MICRO_HOLE_DRILL_ONLY_BELOW_MM = 3.0
HIDDEN_SIDE_FACE_MIN_AREA_MM2 = 50.0


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_bc(b_deg: float, c_deg: float) -> np.ndarray:
    """Return 3x3 rotation matrix R = Rz(-C) @ Ry(B) mapping local TWP to global STEP frame."""
    return _rot_z(-c_deg) @ _rot_y(b_deg)


def _normal_to_bc_euler(normal: np.ndarray) -> tuple[float, float, tuple[float, float, float]]:
    """Map outward unit normal to (B_deg, C_deg, (I, J, K)) for Rz(-C)@Ry(B) == Rz(I)@Rx(J)@Rz(K)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(1e-12, float(np.linalg.norm(n)))
    nz = max(-1.0, min(1.0, float(n[2])))
    b_deg = math.degrees(math.acos(nz))
    if b_deg < 1e-3:
        return 0.0, 0.0, (0.0, 0.0, 0.0)
    c_deg = math.degrees(math.atan2(-float(n[1]), float(n[0]))) % 360.0
    if c_deg > 180.0:
        c_deg -= 360.0
    euler_i = ((90.0 - c_deg + 180.0) % 360.0) - 180.0
    euler_j = b_deg
    euler_k = -90.0
    return round(b_deg, 3), round(c_deg, 3), (round(euler_i, 3), round(euler_j, 3), round(euler_k, 3))


@dataclass
class _PlaneSpec:
    plane_id: str
    label: str
    normal: np.ndarray
    b_deg: float
    c_deg: float
    euler_ijk: tuple[float, float, float]
    rot: np.ndarray  # local -> global (about `origin`)
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


@dataclass
class _HoleItem:
    center: np.ndarray
    axis_inward: np.ndarray
    diameter_mm: float
    depth_mm: float
    cb_dia_mm: float | None = None
    cb_depth_mm: float | None = None
    is_partial: bool = False


@dataclass
class _RawStepContext:
    shape: Any
    bounds: tuple[float, float, float, float, float, float]  # xmin, ymin, zmin, xmax, ymax, zmax
    tris: np.ndarray  # (N, 3, 3)
    tri_normals: np.ndarray  # (N, 3)
    surf_pts: np.ndarray  # (M, 3)
    surf_tree: cKDTree
    classifier: BRepClass3d_SolidClassifier
    planar_faces: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]]  # (normal, center, area, face_tris)
    holes: list[_HoleItem]
    mesh_deflection: float = 0.25


_STEP_SOLIDS_CACHE: dict[tuple[str, int], list[Any]] = {}


def _extract_single_solid(step_path: Path, solid_index: int = 0) -> Any:
    """Isolate the exact `solid_index`-th B-Rep solid from a STEP file (supporting multi-body assemblies)."""
    try:
        key = (str(step_path.resolve()), int(step_path.stat().st_mtime_ns))
    except OSError:
        key = (str(step_path), 0)

    cached = _STEP_SOLIDS_CACHE.get(key)
    if cached is not None:
        if 0 <= solid_index < len(cached):
            return cached[solid_index]
        return cached[0]

    solids_list: list[Any] = []
    try:
        from zerocam.cad.analyzer import _load_xcaf_solids

        _, solids, _ = _load_xcaf_solids(step_path)
        if solids:
            solids_list = [s[1] for s in solids]
    except Exception:
        solids_list = []

    if not solids_list:
        reader = STEPControl_Reader()
        status = reader.ReadFile(str(step_path))
        if status != 1:
            raise RuntimeError(f"Failed to read STEP file: {step_path}")
        reader.TransferRoots()
        one_shape = reader.OneShape()

        exp = TopExp_Explorer(one_shape, TopAbs_SOLID)
        while exp.More():
            solids_list.append(TopoDS.Solid_s(exp.Current()))
            exp.Next()
        if not solids_list:
            solids_list = [one_shape]

    if len(_STEP_SOLIDS_CACHE) >= 8:
        _STEP_SOLIDS_CACHE.pop(next(iter(_STEP_SOLIDS_CACHE)))
    _STEP_SOLIDS_CACHE[key] = solids_list

    if 0 <= solid_index < len(solids_list):
        return solids_list[solid_index]
    return solids_list[0]


def _count_step_solids(step_path: Path) -> int:
    """Return the number of solids in a STEP file (reusing _STEP_SOLIDS_CACHE)."""
    try:
        key = (str(step_path.resolve()), int(step_path.stat().st_mtime_ns))
    except OSError:
        key = (str(step_path), 0)
    if key not in _STEP_SOLIDS_CACHE:
        _extract_single_solid(step_path, solid_index=0)
    return max(1, len(_STEP_SOLIDS_CACHE.get(key, [])))


def _load_raw_step_context(step_path: Path, solid_index: int = 0) -> _RawStepContext:
    shape = _extract_single_solid(step_path, solid_index=solid_index)

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    bounds = tuple(float(v) for v in box.Get())  # xmin, ymin, zmin, xmax, ymax, zmax
    span = max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2], 10.0)
    deflection = max(0.12, min(0.6, span / 250.0))

    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, True)

    all_tris: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    pts: list[list[float]] = []
    planar_faces: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []
    cyl_entries: list[tuple[np.ndarray, np.ndarray, float, float, float, float, float]] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face)
        is_rev = face.Orientation() == TopAbs_REVERSED
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        area = abs(float(props.Mass()))
        cm = props.CentreOfMass()
        f_center = np.array([cm.X(), cm.Y(), cm.Z()], dtype=np.float64)

        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        face_tris_list: list[list[list[float]]] = []
        if tri is not None:
            trsf = loc.Transformation()
            nb_tris = tri.NbTriangles()
            for idx in range(1, nb_tris + 1):
                t = tri.Triangle(idx)
                n1, n2, n3 = t.Get()
                p1 = tri.Node(n1).Transformed(trsf)
                p2 = tri.Node(n2).Transformed(trsf)
                p3 = tri.Node(n3).Transformed(trsf)
                v1 = [p1.X(), p1.Y(), p1.Z()]
                v2 = [p2.X(), p2.Y(), p2.Z()]
                v3 = [p3.X(), p3.Y(), p3.Z()]
                if is_rev:
                    face_tris_list.append([v1, v3, v2])
                else:
                    face_tris_list.append([v1, v2, v3])
                pts.extend([v1, v2, v3, [(v1[0] + v2[0] + v3[0]) / 3.0, (v1[1] + v2[1] + v3[1]) / 3.0, (v1[2] + v2[2] + v3[2]) / 3.0]])

        if face_tris_list:
            f_tris = np.asarray(face_tris_list, dtype=np.float64)
            e1 = f_tris[:, 1] - f_tris[:, 0]
            e2 = f_tris[:, 2] - f_tris[:, 0]
            fn = np.cross(e1, e2)
            fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = fn / np.where(fn_norm > 1e-12, fn_norm, 1.0)
            all_tris.append(f_tris)
            all_normals.append(fn)
        else:
            f_tris = np.zeros((0, 3, 3), dtype=np.float64)

        stype = surf.GetType()
        if stype == GeomAbs_Plane:
            d = surf.Plane().Axis().Direction()
            n_vec = np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)
            if is_rev:
                n_vec = -n_vec
            n_vec /= max(1e-12, float(np.linalg.norm(n_vec)))
            planar_faces.append((n_vec, f_center, area, f_tris))
        elif stype == GeomAbs_Cylinder and is_rev:
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            loc_p = ax.Location()
            d = ax.Direction()
            c_orig = np.array([loc_p.X(), loc_p.Y(), loc_p.Z()], dtype=np.float64)
            c_dir = np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)
            c_dir /= max(1e-12, float(np.linalg.norm(c_dir)))
            u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
            v0, v1 = surf.FirstVParameter(), surf.LastVParameter()
            span_deg = math.degrees(abs(u1 - u0))
            if span_deg >= 40.0 and len(f_tris) > 0:
                verts = f_tris.reshape(-1, 3)
                proj = (verts - c_orig) @ c_dir
                s_lo, s_hi = float(proj.min()), float(proj.max())
                cyl_entries.append((c_orig, c_dir, float(cyl.Radius()), s_lo, s_hi, span_deg, area))

        exp.Next()

    tris_arr = np.concatenate(all_tris, axis=0) if all_tris else np.zeros((0, 3, 3), dtype=np.float64)
    norms_arr = np.concatenate(all_normals, axis=0) if all_normals else np.zeros((0, 3), dtype=np.float64)
    surf_pts = np.unique(np.asarray(pts, dtype=np.float64), axis=0)
    if len(surf_pts) > 35000:
        stride = max(1, len(surf_pts) // 35000)
        surf_pts = surf_pts[::stride]
    surf_tree = cKDTree(surf_pts)
    classifier = BRepClass3d_SolidClassifier(shape)

    # Group coaxial concave cylinders into _HoleItem (merging counterbores)
    groups: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float, float, float]]]] = []
    for c_orig, c_dir, rad, s_lo, s_hi, span_deg, _ in cyl_entries:
        placed = False
        for g_orig, g_dir, g_items in groups:
            if abs(float(np.dot(c_dir, g_dir))) >= 0.995:
                diff = c_orig - g_orig
                perp = np.linalg.norm(diff - np.dot(diff, g_dir) * g_dir)
                if perp <= 0.25:
                    # Re-project s_lo/s_hi onto g_orig, g_dir
                    p_lo = c_orig + s_lo * c_dir
                    p_hi = c_orig + s_hi * c_dir
                    gs0 = float(np.dot(p_lo - g_orig, g_dir))
                    gs1 = float(np.dot(p_hi - g_orig, g_dir))
                    g_items.append((rad, min(gs0, gs1), max(gs0, gs1), span_deg))
                    placed = True
                    break
        if not placed:
            groups.append((c_orig, c_dir, [(rad, s_lo, s_hi, span_deg)]))

    # Coaxial pieces separated by solid material are distinct features (e.g. two 139-deg slot-end
    # fillets on one axis). Merging them invents a hole through metal and sums their arc spans
    # into a fake "full" hole that the move guard then rightly refuses to drill.
    split_groups: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float, float, float]]]] = []
    for g_orig, g_dir, items in groups:
        items_sorted = sorted(items, key=lambda it: it[1])
        clusters: list[list[tuple[float, float, float, float]]] = [[items_sorted[0]]]
        cluster_hi = items_sorted[0][2]
        for it in items_sorted[1:]:
            gap = it[1] - cluster_hi
            if gap > 0.3:
                mid = g_orig + (0.5 * (cluster_hi + it[1])) * g_dir
                classifier.Perform(gp_Pnt(float(mid[0]), float(mid[1]), float(mid[2])), 1e-4)
                if classifier.State() == TopAbs_IN:
                    clusters.append([it])
                    cluster_hi = it[2]
                    continue
            clusters[-1].append(it)
            cluster_hi = max(cluster_hi, it[2])
        split_groups.extend((g_orig, g_dir, cl) for cl in clusters)
    groups = split_groups

    holes: list[_HoleItem] = []
    for g_orig, g_dir, items in groups:
        s_min = min(it[1] for it in items)
        s_max = max(it[2] for it in items)
        depth = max(0.5, s_max - s_min)
        p_hi = g_orig + s_max * g_dir
        p_lo = g_orig + s_min * g_dir

        # Determine open direction using solid classifier just outside each end
        def _is_inside(pt: np.ndarray) -> bool:
            classifier.Perform(gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])), 1e-4)
            return classifier.State() == TopAbs_IN

        open_hi = not _is_inside(p_hi + 0.5 * g_dir)
        open_lo = not _is_inside(p_lo - 0.5 * g_dir)

        r_vals = sorted(set(round(it[0], 3) for it in items), reverse=True)
        pilot_r = r_vals[-1]
        cb_dia = round(2.0 * r_vals[0], 3) if len(r_vals) >= 2 and r_vals[0] > pilot_r + 0.15 else None
        cb_depth = None
        if cb_dia is not None:
            cb_items = [it for it in items if abs(it[0] - r_vals[0]) < 0.15]
            cb_depth = round(max(it[2] for it in cb_items) - min(it[1] for it in cb_items), 3)
            cb_mid = 0.5 * (max(it[2] for it in cb_items) + min(it[1] for it in cb_items))
            if cb_mid >= 0.5 * (s_min + s_max):
                entry_pt, inward = p_hi, -g_dir
            else:
                entry_pt, inward = p_lo, g_dir
        else:
            if open_hi and open_lo:
                # For through-holes or partial-arc side ports, pick the end closer to the outer bbox face
                xmin_b, ymin_b, zmin_b, xmax_b, ymax_b, zmax_b = bounds

                def _outer_clearance(pt: np.ndarray) -> float:
                    return min(
                        abs(pt[0] - xmin_b),
                        abs(xmax_b - pt[0]),
                        abs(pt[1] - ymin_b),
                        abs(ymax_b - pt[1]),
                        abs(zmax_b - pt[2]),
                    )

                c_hi = _outer_clearance(p_hi)
                c_lo = _outer_clearance(p_lo)
                if c_lo + 0.25 < c_hi:
                    entry_pt, inward = p_lo, g_dir
                elif c_hi + 0.25 < c_lo:
                    entry_pt, inward = p_hi, -g_dir
                elif p_hi[2] >= p_lo[2]:
                    entry_pt, inward = p_hi, -g_dir
                else:
                    entry_pt, inward = p_lo, g_dir
            elif open_hi:
                entry_pt, inward = p_hi, -g_dir
            elif open_lo:
                entry_pt, inward = p_lo, g_dir
            else:
                entry_pt, inward = p_hi, -g_dir

        pilot_span_sum = sum(it[3] for it in items if abs(it[0] - pilot_r) < 0.15)
        is_partial = pilot_span_sum < 270.0

        # Deep through-holes open at both ends (e.g. 63.5 mm cross-bores) exceed a single tool's
        # flute reach and are silently rejected by the move guard. Drill them from both ends
        # instead: two half-depth holes with a 1 mm overlap, each from its own indexed plane.
        unit_dir = g_dir / max(1e-12, float(np.linalg.norm(g_dir)))
        both_ends_reachable = float(unit_dir[2]) <= 0.45 and float(-unit_dir[2]) <= 0.45
        if (
            cb_dia is None
            and not is_partial
            and open_hi
            and open_lo
            and both_ends_reachable
            and depth > max(SPLIT_THROUGH_HOLE_MIN_DEPTH_MM, SPLIT_THROUGH_HOLE_MIN_L_OVER_D * 2.0 * pilot_r)
        ):
            half = round(0.5 * depth + 1.0, 3)
            for end_pt, end_in in ((p_hi, -unit_dir), (p_lo, unit_dir)):
                holes.append(
                    _HoleItem(
                        center=end_pt,
                        axis_inward=end_in,
                        diameter_mm=round(2.0 * pilot_r, 3),
                        depth_mm=half,
                        cb_dia_mm=None,
                        cb_depth_mm=None,
                        is_partial=False,
                    )
                )
            continue

        holes.append(
            _HoleItem(
                center=entry_pt,
                axis_inward=inward / max(1e-12, float(np.linalg.norm(inward))),
                diameter_mm=round(2.0 * pilot_r, 3),
                depth_mm=round(depth, 3),
                cb_dia_mm=cb_dia,
                cb_depth_mm=cb_depth,
                is_partial=is_partial,
            )
        )

    return _RawStepContext(
        shape=shape,
        bounds=bounds,
        tris=tris_arr,
        tri_normals=norms_arr,
        surf_pts=surf_pts,
        surf_tree=surf_tree,
        classifier=classifier,
        planar_faces=planar_faces,
        holes=holes,
        mesh_deflection=deflection,
    )


def _ray_hit_count(tris: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> int:
    """Number of mesh triangles a ray from `origin` along `direction` crosses (vectorized Moller-Trumbore)."""
    if len(tris) == 0:
        return 0
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(direction[None, :], e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    sv = origin[None, :] - v0
    u = np.einsum("ij,ij->i", sv, p) * inv
    q = np.cross(sv, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return int(np.count_nonzero(ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-6)))


def _discover_planes(ctx: _RawStepContext) -> list[_PlaneSpec]:
    """Discover +Z and all reachable tilted/side 3+2 planes within UMC-750 rotary limits."""
    planes: list[_PlaneSpec] = []

    def _add_plane(label: str, normal: np.ndarray) -> None:
        n = normal / max(1e-12, float(np.linalg.norm(normal)))
        b_deg, c_deg, eul = _normal_to_bc_euler(n)
        if b_deg < MACHINE_5AXIS_B_MIN_DEG - 1e-3 or b_deg > MACHINE_5AXIS_B_MAX_DEG + 1e-3:
            return
        for p in planes:
            if float(np.dot(p.normal, n)) >= math.cos(math.radians(2.5)):
                return
        planes.append(
            _PlaneSpec(
                plane_id=f"P{len(planes) + 1}_{label}",
                label=label,
                normal=n,
                b_deg=b_deg,
                c_deg=c_deg,
                euler_ijk=eul,
                rot=_rot_bc(b_deg, c_deg),
            )
        )

    _add_plane("+Z", np.array([0.0, 0.0, 1.0]))

    # Tilted planar faces (non-cardinal, area >= 50 mm2)
    for n_vec, _, area, _ in ctx.planar_faces:
        if area < 50.0 or n_vec[2] < -0.45:
            continue
        is_cardinal = any(abs(n_vec[i]) > 0.995 for i in range(3))
        if not is_cardinal:
            b_d, c_d, _ = _normal_to_bc_euler(n_vec)
            _add_plane(f"B{int(round(b_d))}_C{int(round(c_d))}", n_vec)

    # Holes & partial-arc side ports
    for h in ctx.holes:
        out_n = -h.axis_inward
        if out_n[2] < -0.45:
            continue
        b_d, c_d, _ = _normal_to_bc_euler(out_n)
        if b_d > 5.0:
            lbl = "+X" if out_n[0] > 0.99 else ("-X" if out_n[0] < -0.99 else ("+Y" if out_n[1] > 0.99 else ("-Y" if out_n[1] < -0.99 else f"B{int(round(b_d))}_C{int(round(c_d))}")))
            _add_plane(lbl, out_n)

    # Tall parts (> 70 mm) with compact XY footprint: add 6 radial B=90 deg planes for side/undercut clearing
    xmin_b, ymin_b, zmin_b, xmax_b, ymax_b, zmax_b = ctx.bounds
    dx = xmax_b - xmin_b
    dy = ymax_b - ymin_b
    dz = zmax_b - zmin_b
    if dz > 70.0 and max(dx, dy) <= 160.0 and len(planes) <= 2:
        for c_val in (0, 60, 120, 180, -120, -60):
            rad = math.radians(-c_val)
            n_rad = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
            lbl = "+X" if c_val == 0 else ("-X" if c_val == 180 else f"B90_C{c_val}")
            _add_plane(lbl, n_rad)

    # Side-facing flat faces hidden from +Z (material directly above them: side pockets, steps, slots under
    # an overhang). +Z contours cannot reach them, so index a cardinal side plane facing each such face.
    hidden_side_area: dict[str, float] = {}
    for n_vec, f_center, area, _ in ctx.planar_faces:
        if area < 50.0 or abs(float(n_vec[2])) > 0.05:
            continue
        for lbl, ax, ay in (("+X", 1.0, 0.0), ("-X", -1.0, 0.0), ("+Y", 0.0, 1.0), ("-Y", 0.0, -1.0)):
            if float(n_vec[0]) * ax + float(n_vec[1]) * ay > 0.995:
                probe = np.asarray(f_center, dtype=np.float64) + 1.0 * np.asarray(n_vec, dtype=np.float64)
                if _ray_hit_count(ctx.tris, probe, np.array([0.0, 0.0, 1.0])) > 0:
                    hidden_side_area[lbl] = hidden_side_area.get(lbl, 0.0) + float(area)
                break
    for lbl, ax, ay in (("+X", 1.0, 0.0), ("-X", -1.0, 0.0), ("+Y", 0.0, 1.0), ("-Y", 0.0, -1.0)):
        if hidden_side_area.get(lbl, 0.0) >= HIDDEN_SIDE_FACE_MIN_AREA_MM2:
            _add_plane(lbl, np.array([ax, ay, 0.0]))

    # Sort tilted planes deterministically by (b_deg, c_deg) keeping +Z first, capped at 8 planes
    if len(planes) > 1:
        rest = sorted(planes[1:], key=lambda p: (round(p.b_deg, 2), round(p.c_deg, 2)))[:7]
        planes = [planes[0]] + rest
        for idx, p in enumerate(planes, start=1):
            p.plane_id = f"P{idx}_{p.label}"
    return planes


class _FastSolidInsideFilter:
    """Conservative vectorized ray-triangle parity pre-filter to skip BRepClass3d on exterior air points."""

    def __init__(self, tris: np.ndarray, mesh_deflection: float = 0.25) -> None:
        self.mesh_deflection = float(mesh_deflection)
        ray = np.array([0.1371, 0.2937, 0.9460], dtype=np.float64)
        self.ray_dir = ray / float(np.linalg.norm(ray))
        u_raw = np.cross(self.ray_dir, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        self.u_ray = u_raw / float(np.linalg.norm(u_raw))
        self.v_ray = np.cross(self.ray_dir, self.u_ray)

        if len(tris) == 0:
            self.inv_det = np.zeros(0, dtype=np.float64)
            return

        tu = tris @ self.u_ray
        tv = tris @ self.v_ray
        tw = tris @ self.ray_dir
        e1u = tu[:, 1] - tu[:, 0]
        e1v = tv[:, 1] - tv[:, 0]
        e2u = tu[:, 2] - tu[:, 0]
        e2v = tv[:, 2] - tv[:, 0]
        det = e1u * e2v - e1v * e2u
        valid = np.abs(det) > 1e-9
        if not np.any(valid):
            self.inv_det = np.zeros(0, dtype=np.float64)
            return

        self.inv_det = 1.0 / det[valid]
        self.u0 = tu[valid, 0]
        self.v0 = tv[valid, 0]
        self.w0 = tw[valid, 0]
        self.e1u = e1u[valid]
        self.e1v = e1v[valid]
        self.e2u = e2u[valid]
        self.e2v = e2v[valid]
        self.ew1 = tw[valid, 1] - self.w0
        self.ew2 = tw[valid, 2] - self.w0
        self.umin = tu[valid].min(axis=1)
        self.umax = tu[valid].max(axis=1)
        self.vmin = tv[valid].min(axis=1)
        self.vmax = tv[valid].max(axis=1)
        self.wmax = tw[valid].max(axis=1)

    def needs_exact_check(self, pts: np.ndarray, surf_dists: np.ndarray) -> np.ndarray:
        k = len(pts)
        if k == 0:
            return np.zeros(0, dtype=bool)
        if len(self.inv_det) == 0:
            return np.ones(k, dtype=bool)

        safe_margin = max(self.mesh_deflection * 2.5, 0.85)
        out = np.asarray(surf_dists <= safe_margin, dtype=bool)
        far_idx = np.where(~out)[0]
        if len(far_idx) == 0:
            return out

        far_pts = pts[far_idx]
        pu = far_pts @ self.u_ray
        pv = far_pts @ self.v_ray
        pw = far_pts @ self.ray_dir

        active = np.where(
            (self.umax >= float(pu.min()) - 1e-3)
            & (self.umin <= float(pu.max()) + 1e-3)
            & (self.vmax >= float(pv.min()) - 1e-3)
            & (self.vmin <= float(pv.max()) + 1e-3)
            & (self.wmax >= float(pw.min()) - 1e-3)
        )[0]
        if len(active) == 0:
            return out

        hits = np.zeros(len(far_idx), dtype=np.int32)
        ambig = np.zeros(len(far_idx), dtype=bool)
        for s in range(0, len(active), 512):
            c = active[s : s + 512]
            du = pu[:, None] - self.u0[c][None, :]
            dv = pv[:, None] - self.v0[c][None, :]
            inv_d = self.inv_det[c][None, :]
            alpha = (du * self.e2v[c][None, :] - dv * self.e2u[c][None, :]) * inv_d
            beta = (self.e1u[c][None, :] * dv - self.e1v[c][None, :] * du) * inv_d
            in_tri = (alpha >= -1e-6) & (beta >= -1e-6) & (alpha + beta <= 1.0 + 1e-6)
            w_hit = self.w0[c][None, :] + alpha * self.ew1[c][None, :] + beta * self.ew2[c][None, :]
            hit = in_tri & (w_hit > pw[:, None])
            hits += hit.sum(axis=1)
            ambig |= np.any(hit & ((alpha < 1e-3) | (beta < 1e-3) | (alpha + beta > 1.0 - 1e-3)), axis=1)

        out[far_idx] = (hits % 2 == 1) | ambig
        return out


class _MoveSafetyGuard:
    """Vectorized 3D cutter gouge, ER32/CAT40 holder collision, and vise/trunnion keepout."""

    def __init__(self, ctx: _RawStepContext, tol_mm: float = 0.025) -> None:
        self.ctx = ctx
        self.tol_mm = tol_mm
        self.xmin, self.ymin, self.zmin, self.xmax, self.ymax, self.zmax = ctx.bounds
        self.vise_keepout_z = self.zmin - 2.0
        self.inside_filter = _FastSolidInsideFilter(ctx.tris, ctx.mesh_deflection)
        self.origin = np.zeros(3, dtype=np.float64)  # work origin of the active plane (global)

    def segment_safe(
        self,
        p0_local: np.ndarray,
        p1_local: np.ndarray,
        rot: np.ndarray,
        tool_r: float,
        stickout_mm: float,
        flute_len_mm: float,
        *,
        is_cutting: bool = True,
    ) -> bool:
        p0_g = rot @ p0_local + self.origin
        p1_g = rot @ p1_local + self.origin
        u_tool = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        seg_len = float(np.linalg.norm(p1_g - p0_g))
        n_steps = max(2, min(14, int(math.ceil(seg_len / 2.5)) + 1))

        ts = np.linspace(0.0, 1.0, n_steps)[:, None]
        tips = p0_g[None, :] * (1.0 - ts) + p1_g[None, :] * ts
        if float(tips[:, 2].min()) < self.vise_keepout_z + 0.5:
            return False

        if not is_cutting:
            return True

        collet_start = stickout_mm
        holder_start = stickout_mm + 35.0
        flute_h = min(flute_len_mm * 0.5, 4.0)

        # Vectorized holder & collet clearance check against surface KDTree
        h_specs = ((collet_start + 5.0, 16.0), (collet_start + 20.0, 16.0), (holder_start + 10.0, 31.5))
        h_pts = np.vstack([tips + u_tool[None, :] * h_off for h_off, _ in h_specs])
        h_rads = np.concatenate([np.full(n_steps, h_rad + 0.25) for _, h_rad in h_specs])
        h_dists, _ = self.ctx.surf_tree.query(h_pts)
        if bool(np.any(h_dists < h_rads)):
            return False

        # Only invoke BRepClass3d_SolidClassifier on points inside the solid AABB
        for h in (0.0, 0.5, flute_h):
            chks = tips + u_tool[None, :] * h
            in_box = (
                (chks[:, 0] >= self.xmin - 0.1)
                & (chks[:, 0] <= self.xmax + 0.1)
                & (chks[:, 1] >= self.ymin - 0.1)
                & (chks[:, 1] <= self.ymax + 0.1)
                & (chks[:, 2] >= self.zmin - 0.1)
                & (chks[:, 2] <= self.zmax + 0.1)
            )
            if not np.any(in_box):
                continue
            cand = chks[in_box]
            c_dists, _ = self.ctx.surf_tree.query(cand)
            deep_mask = c_dists > self.tol_mm + 0.12
            if not np.any(deep_mask):
                continue
            deep_pts = cand[deep_mask]
            need_mask = self.inside_filter.needs_exact_check(deep_pts, c_dists[deep_mask])
            for pt in deep_pts[need_mask]:
                self.ctx.classifier.Perform(gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])), 1e-4)
                if self.ctx.classifier.State() == TopAbs_IN:
                    return False

        return True


def _slice_triangles_poly_at_or_above(
    tris_local: np.ndarray,
    z_cut: float,
) -> Polygon | MultiPolygon | None:
    """Project all solid triangles with z_max >= z_cut + 0.05 onto XY plane (fast rasterized union for large meshes)."""
    if len(tris_local) == 0:
        return None
    z_max_per_tri = tris_local[:, :, 2].max(axis=1)
    sel = tris_local[z_max_per_tri >= z_cut + 0.05]
    if len(sel) == 0:
        return None

    if len(sel) <= 300:
        polys: list[Polygon] = []
        for tri in sel:
            pts2 = [
                (float(tri[0, 0]), float(tri[0, 1])),
                (float(tri[1, 0]), float(tri[1, 1])),
                (float(tri[2, 0]), float(tri[2, 1])),
            ]
            p = Polygon(pts2)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 1e-4:
                polys.append(p)
        if not polys:
            return None
        merged = unary_union(polys).buffer(0.01).buffer(-0.01)
        return merged if not merged.is_empty else None

    # Fast O(T) rasterized XY footprint for complex internet STEP meshes
    xs = sel[:, :, 0]
    ys = sel[:, :, 1]
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    dx = max(1e-3, x_max - x_min)
    dy = max(1e-3, y_max - y_min)
    max_dim = max(dx, dy)
    grid_n = 320
    res = max_dim / float(grid_n - 4)
    w = max(8, min(grid_n, int(math.ceil(dx / res)) + 4))
    h = max(8, min(grid_n, int(math.ceil(dy / res)) + 4))
    ox = x_min - 2.0 * res
    oy = y_min - 2.0 * res

    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    px = (xs - ox) / res
    py = (ys - oy) / res
    for i in range(len(sel)):
        draw.polygon(
            [(float(px[i, 0]), float(py[i, 0])), (float(px[i, 1]), float(py[i, 1])), (float(px[i, 2]), float(py[i, 2]))],
            fill=255,
        )

    mask = np.asarray(img) > 0
    if not np.any(mask):
        return None
    rects: list[Polygon] = []
    for row in range(h):
        r_mask = mask[row]
        if not np.any(r_mask):
            continue
        padded = np.concatenate(([False], r_mask, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        y0 = oy + row * res
        y1 = y0 + res
        for s_col, e_col in zip(starts, ends):
            rects.append(shapely_box(ox + float(s_col) * res, y0, ox + float(e_col) * res, y1))

    if not rects:
        return None
    merged = unary_union(rects).simplify(res * 0.55, preserve_topology=True)
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged if not merged.is_empty else None


def _extract_linestrings(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if not g.is_empty]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def _extract_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _clip_above_keepout(
    region: Polygon | MultiPolygon | None,
    rot: np.ndarray,
    z_local: float,
    keepout_z: float,
    margin_mm: float = 0.6,
) -> Polygon | MultiPolygon | None:
    """Keep the part of a local-plane XY region whose tool tip stays above the global vise keepout.

    On a tilted plane the local stock box reaches below the part (down to the fixture), so whole raster
    lines crossed the keepout and the guard dropped them, real cutting included. Global tip Z is
    rot[2] . (x, y, z_local); clip the region to the half-plane where it is >= keepout_z + margin.
    """
    if region is None or region.is_empty:
        return region
    a, b, c = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
    k = keepout_z + margin_mm - c * z_local
    nrm = math.hypot(a, b)
    if nrm < 1e-9:
        return region if k <= 0.0 else None
    nx, ny = a / nrm, b / nrm
    d = k / nrm
    big = 1.0e5
    px, py = nx * d, ny * d
    tx, ty = -ny, nx
    half = Polygon([
        (px + tx * big, py + ty * big),
        (px - tx * big, py - ty * big),
        (px - tx * big + nx * big, py - ty * big + ny * big),
        (px + tx * big + nx * big, py + ty * big + ny * big),
    ])
    out = region.intersection(half)
    return out if not out.is_empty else None


def _raster_clear_polygon(
    region: Polygon | MultiPolygon,
    stepover: float,
) -> list[list[tuple[float, float]]]:
    """Generate clipped zig-zag raster XY polylines inside a Shapely polygon/multipolygon."""
    if region is None or region.is_empty:
        return []
    minx, miny, maxx, maxy = region.bounds
    if maxx - minx < 0.1 or maxy - miny < 0.1:
        return []
    paths: list[list[tuple[float, float]]] = []
    ys = np.arange(miny + 0.15 * stepover, maxy + 0.1 * stepover, stepover)
    if len(ys) == 0:
        ys = np.array([0.5 * (miny + maxy)])
    flip = False
    for y in ys:
        line = LineString([(minx - 1.0, float(y)), (maxx + 1.0, float(y))])
        clipped = region.intersection(line)
        segs = _extract_linestrings(clipped)
        segs.sort(key=lambda s: s.coords[0][0], reverse=flip)
        for seg in segs:
            coords = [(float(c[0]), float(c[1])) for c in seg.coords]
            if len(coords) >= 2 and math.hypot(coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]) >= 0.2:
                if flip:
                    coords.reverse()
                paths.append(coords)
        flip = not flip
    return paths


def _emit_safe_xy_path(
    ops: list[ToolpathOp],
    pts_xy: list[tuple[float, float]],
    z_cut: float,
    z_safe_rapid: float,
    feed_cut: float,
    feed_plunge: float,
    rot: np.ndarray,
    guard: _MoveSafetyGuard,
    tool_r: float,
    stickout_mm: float,
    flute_len_mm: float,
    cur_pos: list[float],
) -> int:
    """Emit Rapid-XY -> Plunge-Z -> Cut-XY -> Retract-Z only if 100% guard-verified."""
    if len(pts_xy) < 2:
        return 0
    # Verify every cutting segment + entry/exit
    x0, y0 = pts_xy[0]
    p_entry_top = np.array([x0, y0, z_safe_rapid], dtype=np.float64)
    p_entry_bot = np.array([x0, y0, z_cut], dtype=np.float64)
    if not guard.segment_safe(p_entry_top, p_entry_bot, rot, tool_r, stickout_mm, flute_len_mm, is_cutting=True):
        return 0
    for idx in range(len(pts_xy) - 1):
        ax, ay = pts_xy[idx]
        bx, by = pts_xy[idx + 1]
        if not guard.segment_safe(
            np.array([ax, ay, z_cut], dtype=np.float64),
            np.array([bx, by, z_cut], dtype=np.float64),
            rot,
            tool_r,
            stickout_mm,
            flute_len_mm,
            is_cutting=True,
        ):
            return 0

    if cur_pos[2] < z_safe_rapid - 1e-3:
        ops.append(RapidOp(z=round(z_safe_rapid, 3)))
    ops.append(RapidOp(x=round(x0, 3), y=round(y0, 3)))
    ops.append(LinearOp(z=round(z_cut, 3), feed=feed_plunge))
    for bx, by in pts_xy[1:]:
        ops.append(LinearOp(x=round(bx, 3), y=round(by, 3), feed=feed_cut))
    ops.append(RapidOp(z=round(z_safe_rapid, 3)))
    cur_pos[0], cur_pos[1], cur_pos[2] = pts_xy[-1][0], pts_xy[-1][1], z_safe_rapid
    return len(pts_xy)


def _emit_helical_hole(
    ops: list[ToolpathOp],
    cx: float,
    cy: float,
    z_top: float,
    z_bot: float,
    hole_dia: float,
    tool_dia: float,
    z_safe_rapid: float,
    feed_cut: float,
    feed_plunge: float,
    rot: np.ndarray,
    guard: _MoveSafetyGuard,
    stickout_mm: float,
    flute_len_mm: float,
    cur_pos: list[float],
    *,
    is_partial: bool = False,
) -> int:
    """Helically interpolate or plunge-clear a circular hole/counterbore/partial-port safely."""
    r_orb = max(0.0, 0.5 * (hole_dia - tool_dia))
    if z_bot >= z_top - 0.1:
        return 0

    # Clamp z_bot so global tip Z stays above vise keepout
    u_tool = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    p_top_g = rot @ np.array([cx, cy, z_top], dtype=np.float64) + getattr(guard, "origin", np.zeros(3))
    if p_top_g[2] < guard.vise_keepout_z + 1.0:
        return 0
    if u_tool[2] > 1e-4:
        max_depth_vise = (p_top_g[2] - (guard.vise_keepout_z + 0.8)) / u_tool[2]
        z_bot = max(z_bot, z_top - max_depth_vise)
    if z_bot >= z_top - 0.2:
        return 0

    if cur_pos[2] < z_safe_rapid - 1e-3:
        ops.append(RapidOp(z=round(z_safe_rapid, 3)))

    z_approach = round(z_top + 1.5, 3)
    is_plus_z = float(rot[2, 2]) >= 0.999
    z_check_top = max(z_approach, 0.5) if (is_plus_z and z_approach < 0.5) else z_approach

    def _plunge_path_safe(px: float, py: float) -> bool:
        if z_approach < 0.5:
            if not guard.segment_safe(
                np.array([px, py, z_safe_rapid], dtype=np.float64),
                np.array([px, py, z_check_top], dtype=np.float64),
                rot,
                0.5 * tool_dia,
                stickout_mm,
                flute_len_mm,
                is_cutting=True,
            ):
                return False
        elif not is_plus_z and z_safe_rapid > z_approach:
            if not guard.segment_safe(
                np.array([px, py, z_safe_rapid], dtype=np.float64),
                np.array([px, py, z_approach], dtype=np.float64),
                rot,
                0.5 * tool_dia,
                stickout_mm,
                flute_len_mm,
                is_cutting=True,
            ):
                return False
        return guard.segment_safe(
            np.array([px, py, z_check_top], dtype=np.float64),
            np.array([px, py, z_bot], dtype=np.float64),
            rot,
            0.5 * tool_dia,
            stickout_mm,
            flute_len_mm,
            is_cutting=True,
        )

    def _emit_z_approach() -> None:
        if z_approach < 0.5:
            if is_plus_z and z_safe_rapid > 0.5:
                ops.append(RapidOp(z=0.5))
            ops.append(LinearOp(z=z_approach, feed=feed_cut))
        else:
            ops.append(RapidOp(z=z_approach))

    if r_orb < 0.15:
        # Straight plunge at center
        if not _plunge_path_safe(cx, cy):
            return 0
        ops.append(RapidOp(x=round(cx, 3), y=round(cy, 3)))
        _emit_z_approach()
        ops.append(LinearOp(z=round(z_bot, 3), feed=feed_plunge))
        ops.append(RapidOp(z=round(z_safe_rapid, 3)))
        cur_pos[0], cur_pos[1], cur_pos[2] = cx, cy, z_safe_rapid
        return 1

    # Multi-step circular orbit
    n_seg = 12
    dz_per_rev = min(2.5, max(0.8, 0.35 * tool_dia))
    total_depth = (z_top + 1.0) - z_bot
    n_revs = max(1, int(math.ceil(total_depth / dz_per_rev)))
    start_x, start_y = cx + r_orb, cy

    if not is_partial:
        if not _plunge_path_safe(start_x, start_y):
            return 0

        ops.append(RapidOp(x=round(start_x, 3), y=round(start_y, 3)))
        _emit_z_approach()
        z_curr = z_top + 1.0
        ops.append(LinearOp(z=round(z_curr, 3), feed=feed_plunge))

        emitted = 0
        for rev in range(n_revs):
            z_next = max(z_bot, (z_top + 1.0) - (rev + 1) * (total_depth / n_revs))
            for s in range(1, n_seg + 1):
                ang = 2.0 * math.pi * (s / n_seg)
                px = cx + r_orb * math.cos(ang)
                py = cy + r_orb * math.sin(ang)
                pz = z_curr + (z_next - z_curr) * (s / n_seg)
                ops.append(LinearOp(x=round(px, 3), y=round(py, 3), z=round(pz, 3), feed=feed_cut))
                emitted += 1
            z_curr = z_next
        for s in range(1, n_seg + 1):
            ang = 2.0 * math.pi * (s / n_seg)
            ops.append(LinearOp(x=round(cx + r_orb * math.cos(ang), 3), y=round(cy + r_orb * math.sin(ang), 3), feed=feed_cut))
            emitted += 1

        ops.append(RapidOp(z=round(z_safe_rapid, 3)))
        cur_pos[0], cur_pos[1], cur_pos[2] = start_x, start_y, z_safe_rapid
        return emitted

    # Partial-arc port: clear safe Z-stepped chords inside the open arc
    emitted = 0
    for rev in range(n_revs):
        z_next = max(z_bot, (z_top + 1.0) - (rev + 1) * (total_depth / n_revs))
        arc_pts: list[tuple[float, float]] = []
        for s in range(n_seg + 1):
            ang = 2.0 * math.pi * (s / n_seg)
            px = cx + r_orb * math.cos(ang)
            py = cy + r_orb * math.sin(ang)
            if guard.segment_safe(
                np.array([px, py, z_top + 1.5]),
                np.array([px, py, z_next]),
                rot,
                0.5 * tool_dia,
                stickout_mm,
                flute_len_mm,
                is_cutting=True,
            ):
                arc_pts.append((px, py))
            else:
                if len(arc_pts) >= 2:
                    emitted += _emit_safe_xy_path(
                        ops, arc_pts, round(z_next, 3), z_safe_rapid, feed_cut, feed_plunge, rot, guard, 0.5 * tool_dia, stickout_mm, flute_len_mm, cur_pos
                    )
                arc_pts = []
        if len(arc_pts) >= 2:
            emitted += _emit_safe_xy_path(
                ops, arc_pts, round(z_next, 3), z_safe_rapid, feed_cut, feed_plunge, rot, guard, 0.5 * tool_dia, stickout_mm, flute_len_mm, cur_pos
            )
    if emitted == 0:
        # Fallback center plunge for partial port
        if _plunge_path_safe(cx, cy):
            ops.append(RapidOp(x=round(cx, 3), y=round(cy, 3)))
            _emit_z_approach()
            ops.append(LinearOp(z=round(z_bot, 3), feed=feed_plunge))
            ops.append(RapidOp(z=round(z_safe_rapid, 3)))
            cur_pos[0], cur_pos[1], cur_pos[2] = cx, cy, z_safe_rapid
            emitted = 1
    return emitted


def _reach_capped(tool: ToolSpec) -> ToolSpec:
    """Clamp a tool's stickout (and flute length) to what a real cutter of that diameter can run at."""
    cap = max_stickout_mm(tool.diameter_mm)
    if tool.stickout_mm <= cap + 1e-6 and tool.flute_length_mm <= cap - 2.0 + 1e-6:
        return tool
    so = round(min(tool.stickout_mm, cap), 1)
    return tool.model_copy(update={"stickout_mm": so, "flute_length_mm": round(min(tool.flute_length_mm, so - 2.0), 1)})


def _select_hole_tool(
    hole_dia: float,
    catalog: list[ToolSpec],
    stickout_mm: float,
    flute_len_mm: float,
    rpm_cap: int,
    synth_cache: dict[float, ToolSpec],
    reserved_tnums: set[int] | None = None,
    is_partial: bool = False,
) -> tuple[ToolSpec, bool]:
    """Pick exact drill or <=0.82*dia endmill from tool library (supporting <5mm holes)."""
    reserved = reserved_tnums if reserved_tnums is not None else {1, 2, 30}

    def _safe_tnum(t: ToolSpec) -> int:
        if t.tool_number in reserved:
            return 70 + t.tool_number
        return t.tool_number

    drills = [t for t in catalog if t.tool_type == "drill"]
    exact_drills = [t for t in drills if abs(t.diameter_mm - hole_dia) <= 0.15]
    if exact_drills:
        best = min(exact_drills, key=lambda t: abs(t.diameter_mm - hole_dia))
        return (
            _reach_capped(
                best.model_copy(
                    update={
                        "tool_number": _safe_tnum(best),
                        "stickout_mm": max(best.stickout_mm, stickout_mm),
                        "flute_length_mm": max(best.flute_length_mm, flute_len_mm),
                        "max_rpm": min(best.max_rpm, rpm_cap),
                    }
                )
            ),
            True,
        )

    # Below 3 mm a helical bore with an undersized endmill (e.g. 1.0 mm in a 1.3 mm lube hole)
    # leaves no room for the helix and the move guard drops the hole. Peck-drill with an
    # exact-size micro drill instead (synthesised below).
    endmills = (
        []
        if hole_dia < MICRO_HOLE_DRILL_ONLY_BELOW_MM and not is_partial
        else [t for t in catalog if t.tool_type == "endmill" and t.diameter_mm <= hole_dia * 0.82 + 1e-4]
    )
    if endmills:
        best_em = max(endmills, key=lambda t: t.diameter_mm)
        return (
            _reach_capped(
                best_em.model_copy(
                    update={
                        "tool_number": _safe_tnum(best_em),
                        "stickout_mm": max(best_em.stickout_mm, stickout_mm),
                        "flute_length_mm": max(best_em.flute_length_mm, flute_len_mm),
                        "max_rpm": min(best_em.max_rpm, rpm_cap),
                    }
                )
            ),
            False,
        )

    # Synthesize precision carbide drill for sub-catalog diameters (e.g. 2.5mm, 3.0mm, 4.5mm)
    key = round(hole_dia, 2)
    if key not in synth_cache:
        tnum = 50 + len(synth_cache)
        while tnum in reserved or tnum in (71, 72, 100):
            tnum += 1
        synth_cache[key] = _reach_capped(ToolSpec(
            tool_id=f"drill_{key:.2f}mm".replace(".", "_"),
            tool_number=tnum,
            name=f"{key:.2f}mm Carbide Jobber Drill",
            tool_type="drill",
            diameter_mm=key,
            flute_count=2,
            flute_length_mm=max(20.0, flute_len_mm),
            stickout_mm=max(32.0, stickout_mm),
            max_rpm=rpm_cap,
        ))
    return synth_cache[key], True


def _compute_required_stickout(
    ctx: _RawStepContext,
    plane: _PlaneSpec,
    min_local_z: float,
    *,
    max_cap_mm: float = 70.0,
) -> float:
    """Size tool stickout so ER32 collet & CAT40 holder clear the highest local part geometry."""
    verts_local = ctx.tris.reshape(-1, 3) @ plane.rot
    max_local_z = float(verts_local[:, 2].max()) if len(verts_local) else 0.0
    reach_needed = max(0.0, max_local_z - min_local_z) + 24.0
    return round(min(max_cap_mm, max(35.0, reach_needed)), 1)


def _ops_to_mcs_moves(
    ops: list[ToolpathOp],
    mcs_trans: tuple[float, float, float],
    planes_by_id: dict[str, _PlaneSpec],
) -> list[ToolpathMove]:
    """Convert local TWP IR ops into global MCS-aligned ToolpathMoves for 3D viewport display."""
    moves: list[ToolpathMove] = []
    cur_rot = np.eye(3, dtype=np.float64)
    cur_plane = "P1_+Z"
    cur_tool_num = 1
    cur_tool_id = "T1"
    cur_dia = 8.0
    lx, ly, lz = 0.0, 0.0, 50.0
    tx, ty, tz = mcs_trans
    cur_org = np.zeros(3, dtype=np.float64)

    for op in ops:
        if isinstance(op, ToolChangeOp):
            cur_tool_num = op.tool_number
            cur_tool_id = f"T{op.tool_number}"
            cur_dia = float(op.diameter_mm or 8.0)
        elif isinstance(op, TiltedWorkPlaneOp):
            cur_plane = op.plane_id
            pl = planes_by_id.get(op.plane_id)
            cur_rot = pl.rot if pl is not None else _rot_bc(op.b_deg, op.c_deg)
            cur_org = pl.origin if pl is not None else np.array([op.origin_x, op.origin_y, op.origin_z], dtype=np.float64)
            lx, ly, lz = 0.0, 0.0, float(op.safe_z)
        elif isinstance(op, CancelTiltedWorkPlaneOp):
            cur_rot = np.eye(3, dtype=np.float64)
            cur_org = np.zeros(3, dtype=np.float64)
            cur_plane = "P1_+Z"
        elif isinstance(op, (RapidOp, LinearOp)):
            nx = float(op.x) if op.x is not None else lx
            ny = float(op.y) if op.y is not None else ly
            nz = float(op.z) if op.z is not None else lz
            g = cur_rot @ np.array([nx, ny, nz], dtype=np.float64) + cur_org
            is_rapid = isinstance(op, RapidOp)
            moves.append(
                ToolpathMove(
                    move_type="rapid" if is_rapid else "linear",
                    g_code="G00" if is_rapid else "G01",
                    x=round(float(g[0] + tx), 4),
                    y=round(float(g[1] + ty), 4),
                    z=round(float(g[2] + tz), 4),
                    feed_mm_min=None if is_rapid else op.feed,
                    tool_id=cur_tool_id,
                    tool_number=cur_tool_num,
                    tool_diameter_mm=cur_dia,
                    operation=cur_plane,
                )
            )
            lx, ly, lz = nx, ny, nz
    return moves


def compile_3plus2_mill(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: str | Path,
    repair_params: dict[str, Any] | None = None,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> list[SetupProgram]:
    """Compile a single-clamping 3+2 Indexed 5-Axis NC program (Fanuc G68.2/G53.1/G69 or Haas G254/G255)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    post = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR)
    material: MaterialSpec = resolve_material_spec(decision.material_id)

    step_str = str((decision.injected_cam_modifiers or {}).get("step_path") or "")
    step_path = Path(step_str) if step_str and Path(step_str).is_file() else None
    if step_path is None:
        raise FileNotFoundError(f"3+2 CAM compiler requires raw STEP path for '{body.name}'")

    ctx = _load_raw_step_context(step_path, solid_index=body.solid_index)
    xmin, ymin, zmin, xmax, ymax, zmax = ctx.bounds
    stock_bounds = (xmin - 2.0, xmax + 2.0, ymin - 2.0, ymax + 2.0, zmin - 4.0, zmax + 1.0)
    guard = _MoveSafetyGuard(ctx, tol_mm=float(decision.tightest_tolerance_mm or 0.025))

    planes = _discover_planes(ctx)
    skipped_plane_notes: list[str] = []
    keep_planes = [planes[0]]
    for pl in planes[1:]:
        # Checkers assume the tool at local (0, 0, 50) right after TWP activation, relative to the origin.
        start_z = 50.0 * float(pl.rot[2, 2])
        if start_z >= (zmin - 2.0) + 1.0:
            keep_planes.append(pl)
            continue
        if (post_processor or DEFAULT_POST_PROCESSOR) == "haas":
            skipped_plane_notes.append(
                f"PLANE {pl.label} B={pl.b_deg:.1f} C={pl.c_deg:.1f} SKIPPED: PART MODELLED {zmin:.1f} MM ABOVE Z0, "
                f"G254 HAS NO WORK ORIGIN TO START ABOVE THE VISE KEEPOUT"
            )
            continue
        pl.origin = np.array([0.0, 0.0, round(zmax + 10.0 - min(0.0, start_z), 3)], dtype=np.float64)
        keep_planes.append(pl)
    planes = keep_planes
    planes_by_id = {p.plane_id: p for p in planes}

    rp = repair_params or {}
    feed_scale = float(rp.get("feed_scale", 1.0))
    doc_scale = float(rp.get("doc_scale", 1.0))
    rpm_cap = int(rp.get("rpm_cap", MACHINE_MAX_RPM))

    vc = float(material.recommended_vc_m_min or 200.0)
    fz = float(material.recommended_fz_mm or 0.05)

    def _sf(dia_mm: float, flutes: int, stickout_mm: float) -> tuple[int, float, float]:
        rpm = min(rpm_cap, max(2500, int(round((1000.0 * vc) / (math.pi * dia_mm)))))
        stiff_scale = min(1.0, (35.0 / max(35.0, stickout_mm)) ** 1.5)
        feed_cut = round(max(250.0, rpm * flutes * fz * feed_scale * stiff_scale), 1)
        feed_plunge = round(min(350.0, max(150.0, feed_cut * 0.35)), 1)
        return rpm, feed_cut, feed_plunge

    # Compute stickout needed (per-plane for tall parts > 70 mm, unified <= 70 mm otherwise)
    dz = zmax - zmin
    is_tall_part = dz > 70.0
    stickout_cap = 260.0 if is_tall_part else 70.0
    z_stickout = _compute_required_stickout(ctx, planes[0], zmin, max_cap_mm=stickout_cap)
    z_flute_len = round(min(z_stickout - 6.0, max(22.0, z_stickout - 10.0)), 1)

    if is_tall_part:
        max_stickout = z_stickout
        for pl in planes[1:]:
            if abs(pl.b_deg - 90.0) > 1.0:
                verts_l = ctx.tris.reshape(-1, 3) @ pl.rot
                z_bot_plane = float(verts_l[:, 2].min())
                max_stickout = max(
                    max_stickout,
                    _compute_required_stickout(ctx, pl, z_bot_plane, max_cap_mm=stickout_cap),
                )
        flute_len = round(min(max_stickout - 6.0, max(22.0, max_stickout - 10.0)), 1)
    else:
        max_stickout = 35.0
        for pl in planes:
            verts_l = ctx.tris.reshape(-1, 3) @ pl.rot
            z_bot_plane = zmin if pl.b_deg < 1e-3 else float(verts_l[:, 2].min())
            max_stickout = max(max_stickout, _compute_required_stickout(ctx, pl, z_bot_plane, max_cap_mm=stickout_cap))
        flute_len = round(min(max_stickout - 6.0, max(22.0, max_stickout - 10.0)), 1)

    if is_tall_part and z_stickout > 70.0:
        t1_rough = ToolSpec(
            tool_id="T1_EM12_EXT",
            tool_number=1,
            name="12mm 3FL Extended Carbide Endmill (3+2)",
            tool_type="flat_endmill",
            diameter_mm=12.0,
            flute_count=3,
            flute_length_mm=z_flute_len,
            stickout_mm=z_stickout,
            max_rpm=rpm_cap,
        )
    else:
        t1_rough = ToolSpec(
            tool_id="T1_EM8",
            tool_number=1,
            name="8mm 3FL Carbide Endmill (3+2)",
            tool_type="flat_endmill",
            diameter_mm=8.0,
            flute_count=3,
            flute_length_mm=flute_len,
            stickout_mm=max_stickout,
            max_rpm=rpm_cap,
        )
    t1_rough = _reach_capped(t1_rough)
    t2_finish = ToolSpec(
        tool_id="T2_EM5",
        tool_number=2,
        name="5mm 3FL Carbide Endmill (Pockets/Ports)",
        tool_type="flat_endmill",
        diameter_mm=5.0,
        flute_count=3,
        flute_length_mm=flute_len,
        stickout_mm=max_stickout,
        max_rpm=rpm_cap,
    )
    t2_finish = _reach_capped(t2_finish)
    t_radial: ToolSpec | None = None
    if is_tall_part:
        rad_planes = [pl for pl in planes[1:] if abs(pl.b_deg - 90.0) <= 1.0]
        if rad_planes:
            rad_stickout = max(_compute_required_stickout(ctx, pl, 0.0, max_cap_mm=stickout_cap) for pl in rad_planes)
            rad_flute_len = round(min(rad_stickout - 6.0, max(22.0, rad_stickout - 10.0)), 1)
            t_radial = ToolSpec(
                tool_id="T3_EM10_RAD",
                tool_number=30,
                name="10mm 3FL Radial Carbide Endmill (3+2)",
                tool_type="flat_endmill",
                diameter_mm=10.0,
                flute_count=3,
                flute_length_mm=rad_flute_len,
                stickout_mm=rad_stickout,
                max_rpm=rpm_cap,
            )
            t_radial = _reach_capped(t_radial)
    reserved_tnums = {1, 2, 30}

    ops: list[ToolpathOp] = []
    stock_corners = np.array(
        [
            [x, y, z]
            for x in (stock_bounds[0], stock_bounds[1])
            for y in (stock_bounds[2], stock_bounds[3])
            for z in (stock_bounds[4], stock_bounds[5])
        ],
        dtype=np.float64,
    )

    catalog = load_tool_library()
    synth_cache: dict[float, ToolSpec] = {}
    used_tools: dict[int, ToolSpec] = {}
    active_tool_num: int | None = None

    def _ensure_tool(t: ToolSpec) -> tuple[int, float, float]:
        nonlocal active_tool_num
        used_tools[t.tool_number] = t
        rpm, fc, fp = _sf(t.diameter_mm, t.flute_count, t.stickout_mm)
        if active_tool_num != t.tool_number:
            ops.append(
                ToolChangeOp(
                    tool_number=t.tool_number,
                    spindle_rpm=rpm,
                    tool_name=t.name,
                    diameter_mm=t.diameter_mm,
                    flute_count=t.flute_count,
                    stickout_mm=t.stickout_mm,
                    flute_length_mm=t.flute_length_mm,
                )
            )
            active_tool_num = t.tool_number
        return rpm, fc, fp

    # Precompute raw stock top/local safe Z for +Z
    z_safe_top = round(zmax + 15.0, 2)
    rpm1, f_cut1, f_plunge1 = _ensure_tool(t1_rough)
    rpm2, f_cut2, f_plunge2 = _sf(t2_finish.diameter_mm, t2_finish.flute_count, t2_finish.stickout_mm)

    # ---------------- Plane 1: +Z (B=0, C=0) ----------------
    p0 = planes[0]
    ops.append(CommentOp(f"PLANE {p0.plane_id} B={p0.b_deg:.1f} C={p0.c_deg:.1f}"))
    cur_pos = [0.0, 0.0, z_safe_top]
    r1 = t1_rough.diameter_mm * 0.5
    z_so1 = t1_rough.stickout_mm
    z_fl1 = t1_rough.flute_length_mm
    stock_rect = shapely_box(stock_bounds[0], stock_bounds[2], stock_bounds[1], stock_bounds[3])

    # 1a. Top facing at zmax
    face_paths = _raster_clear_polygon(stock_rect.buffer(-0.5), stepover=t1_rough.diameter_mm * 0.65)
    for fp in face_paths:
        _emit_safe_xy_path(ops, fp, zmax, z_safe_top, f_cut1, f_plunge1, p0.rot, guard, r1, z_so1, z_fl1, cur_pos)

    # 1b. Stepped Z-level outer & shelf clearing
    horz_z = sorted(
        {
            round(float(c[2]), 3)
            for n, c, a, _ in ctx.planar_faces
            if n[2] > 0.99 and a > 10.0 and zmin <= c[2] <= zmax
        },
        reverse=True,
    )
    ap_step = max(1.5, 3.5 * doc_scale, (zmax - zmin) / 14.0)
    z_levels: list[float] = []
    z_cur = zmax
    while z_cur > zmin + 0.15:
        z_next = max(zmin, z_cur - ap_step)
        # Snap to horizontal shelf if one falls inside (z_next, z_cur)
        for hz in horz_z:
            if z_next - 0.05 <= hz < z_cur - 0.15:
                z_next = hz
                break
        z_levels.append(round(z_next, 3))
        z_cur = z_next
    if not z_levels or abs(z_levels[-1] - zmin) > 0.1:
        z_levels.append(round(zmin, 3))

    for zl in z_levels:
        part_poly = _slice_triangles_poly_at_or_above(ctx.tris, zl)
        if part_poly is None:
            continue
        clearable = stock_rect.difference(part_poly.buffer(r1 + 0.08))
        for poly in _extract_polygons(clearable):
            if poly.area < 4.0:
                continue
            for rp_xy in _raster_clear_polygon(poly, stepover=t1_rough.diameter_mm * 0.65):
                _emit_safe_xy_path(ops, rp_xy, zl, z_safe_top, f_cut1, f_plunge1, p0.rot, guard, r1, z_so1, z_fl1, cur_pos)
        # Clean perimeter finish contour around part_poly
        for poly in _extract_polygons(part_poly.buffer(r1 + 0.03)):
            ext_coords = [(float(c[0]), float(c[1])) for c in poly.exterior.coords]
            _emit_safe_xy_path(ops, ext_coords, zl, z_safe_top, f_cut1, f_plunge1, p0.rot, guard, r1, z_so1, z_fl1, cur_pos)

    # 1c. Switch to T2 (5mm) for +Z closed pockets
    ops.append(CancelTiltedWorkPlaneOp(return_home_bc=False, safe_z=z_safe_top))
    rpm2, f_cut2, f_plunge2 = _ensure_tool(t2_finish)
    cur_pos = [0.0, 0.0, z_safe_top]
    r2 = t2_finish.diameter_mm * 0.5

    # Closed +Z pockets from interior rings of part_poly
    top_poly = _slice_triangles_poly_at_or_above(ctx.tris, zmax - 1.0)
    # Also scan Z slices for interior pockets
    pocket_z_cands = sorted(
        {
            round(float(c[2]), 3)
            for n, c, a, _ in ctx.planar_faces
            if n[2] > 0.99 and a > 40.0 and zmin + 0.5 < c[2] < zmax - 0.5
        },
        reverse=True,
    )
    for pz in pocket_z_cands:
        p_above = _slice_triangles_poly_at_or_above(ctx.tris, pz)
        if p_above is None:
            continue
        for poly in _extract_polygons(p_above):
            for ring in poly.interiors:
                ring_poly = Polygon(ring).buffer(-r2 - 0.05)
                if ring_poly.is_empty or ring_poly.area < 4.0:
                    continue
                # Step down from zmax to pz
                z_p_cur = zmax
                while z_p_cur > pz + 0.05:
                    z_p_next = max(pz, z_p_cur - max(1.2, 2.5 * doc_scale))
                    for rp_xy in _raster_clear_polygon(ring_poly, stepover=t2_finish.diameter_mm * 0.55):
                        _emit_safe_xy_path(ops, rp_xy, round(z_p_next, 3), z_safe_top, f_cut2, f_plunge2, p0.rot, guard, r2, t2_finish.stickout_mm, t2_finish.flute_length_mm, cur_pos)
                    # Finish wall pass
                    for rp_poly in _extract_polygons(ring_poly):
                        w_coords = [(float(c[0]), float(c[1])) for c in rp_poly.exterior.coords]
                        _emit_safe_xy_path(ops, w_coords, round(z_p_next, 3), z_safe_top, f_cut2, f_plunge2, p0.rot, guard, r2, t2_finish.stickout_mm, t2_finish.flute_length_mm, cur_pos)
                    z_p_cur = z_p_next

    # +Z holes (dynamically picking exact drill or <=0.82*D endmill, incl. <5mm tools)
    plus_z_hole_so = z_stickout if is_tall_part else max_stickout
    plus_z_hole_fl = z_flute_len if is_tall_part else flute_len
    plus_z_holes = [h for h in ctx.holes if float(np.dot(-h.axis_inward, p0.normal)) >= 0.995]
    for h in plus_z_holes:
        if h.cb_dia_mm is not None and h.cb_depth_mm is not None:
            cb_tool, _ = _select_hole_tool(
                h.cb_dia_mm, catalog, plus_z_hole_so, plus_z_hole_fl, rpm_cap, synth_cache, reserved_tnums=reserved_tnums
            )
            _, fc_cb, fp_cb = _ensure_tool(cb_tool)
            _emit_helical_hole(
                ops,
                float(h.center[0]),
                float(h.center[1]),
                float(h.center[2]),
                float(h.center[2]) - h.cb_depth_mm,
                h.cb_dia_mm,
                cb_tool.diameter_mm,
                z_safe_top,
                fc_cb,
                fp_cb,
                p0.rot,
                guard,
                cb_tool.stickout_mm,
                cb_tool.flute_length_mm,
                cur_pos,
                is_partial=h.is_partial,
            )
        h_tool, is_drill = _select_hole_tool(
            h.diameter_mm,
            catalog,
            plus_z_hole_so,
            plus_z_hole_fl,
            rpm_cap,
            synth_cache,
            reserved_tnums=reserved_tnums,
            is_partial=h.is_partial,
        )
        reach_h = max_cut_depth_mm(h_tool.diameter_mm, is_drill)
        if h.depth_mm > reach_h + 1e-6:
            ops.append(CommentOp(
                f"SKIPPED HOLE D{h.diameter_mm:.2f} DEPTH {h.depth_mm:.1f}: EXCEEDS {reach_h:.1f} MM REACH OF "
                f"{h_tool.diameter_mm:.2f} MM {'DRILL' if is_drill else 'ENDMILL'}"
            ))
            continue
        _, fc_h, fp_h = _ensure_tool(h_tool)
        _emit_helical_hole(
            ops,
            float(h.center[0]),
            float(h.center[1]),
            float(h.center[2]),
            float(h.center[2]) - h.depth_mm,
            h_tool.diameter_mm if is_drill else h.diameter_mm,
            h_tool.diameter_mm,
            z_safe_top,
            fc_h,
            fp_h,
            p0.rot,
            guard,
            h_tool.stickout_mm,
            h_tool.flute_length_mm,
            cur_pos,
            is_partial=h.is_partial,
        )

    # ---------------- Tilted / Side Planes (B != 0) ----------------
    for pl in planes[1:]:
        guard.origin = pl.origin
        org = pl.origin
        keep_local = guard.vise_keepout_z - float(org[2])  # keepout height relative to the plane origin
        local_corners = (stock_corners - org) @ pl.rot
        lx_min, ly_min, lz_min = local_corners.min(axis=0)
        lx_max, ly_max, lz_max = local_corners.max(axis=0)
        local_safe_z = round(max(float(lz_max) + 15.0, 25.0), 2)

        # Tilted planar faces aligned with this plane normal
        aligned_faces = [
            (n_vec, f_center, area, f_tris)
            for n_vec, f_center, area, f_tris in ctx.planar_faces
            if float(np.dot(n_vec, pl.normal)) >= 0.995 and area >= 40.0 and len(f_tris) > 0
        ]
        is_radial_b90 = is_tall_part and abs(pl.b_deg - 90.0) <= 1.0 and not aligned_faces

        ops.append(CancelTiltedWorkPlaneOp(return_home_bc=False, safe_z=cur_pos[2]))
        if is_radial_b90 and t_radial is not None:
            if active_tool_num != t_radial.tool_number:
                _ensure_tool(t_radial)
        elif aligned_faces and active_tool_num != t2_finish.tool_number:
            # Face clearing below is planned for T2's radius and feeds; never run it with whatever tool
            # happens to be active (often the last hole drill).
            _ensure_tool(t2_finish)

        ops.append(
            TiltedWorkPlaneOp(
                plane_id=pl.plane_id,
                b_deg=pl.b_deg,
                c_deg=pl.c_deg,
                origin_x=float(org[0]),
                origin_y=float(org[1]),
                origin_z=float(org[2]),
                euler_i=pl.euler_ijk[0],
                euler_j=pl.euler_ijk[1],
                euler_k=pl.euler_ijk[2],
                safe_z=local_safe_z,
                comment=f"PLANE {pl.plane_id} B={pl.b_deg:.1f} C={pl.c_deg:.1f}",
            )
        )
        cur_pos = [0.0, 0.0, local_safe_z]
        tris_local = (ctx.tris - org) @ pl.rot
        local_stock_rect = shapely_box(float(lx_min), float(ly_min), float(lx_max), float(ly_max))

        if aligned_faces:
            # Group by local Z level
            z_face_groups: dict[float, list[np.ndarray]] = {}
            for _, f_center, _, f_tris in aligned_faces:
                f_local = (f_tris - org) @ pl.rot
                zf = round(float(f_local[:, :, 2].mean()), 2)
                if zf < lz_max - 0.2:
                    z_face_groups.setdefault(zf, []).append(f_local)

            deep_levels: list[tuple[Any, Any, float]] = []  # (target_area, upper_solid, z) T2 could not fully cut
            for zf, f_tris_list in sorted(z_face_groups.items(), reverse=True):
                face_polys = []
                for ft in f_tris_list:
                    for tri in ft:
                        p = Polygon([(float(tri[0, 0]), float(tri[0, 1])), (float(tri[1, 0]), float(tri[1, 1])), (float(tri[2, 0]), float(tri[2, 1]))])
                        if not p.is_valid:
                            p = p.buffer(0)
                        if not p.is_empty and p.area > 1e-4:
                            face_polys.append(p)
                if not face_polys:
                    continue
                target_area = unary_union(face_polys).buffer(r2 + 4.0)
                upper_solid = _slice_triangles_poly_at_or_above(tris_local, zf + 0.1)
                safe_zone = target_area.intersection(local_stock_rect)
                if upper_solid is not None:
                    safe_zone = safe_zone.difference(upper_solid.buffer(r2 + 0.15))
                if safe_zone.is_empty:
                    continue

                # Step down from lz_max to zf
                z_t_cur = float(lz_max)
                while z_t_cur > zf + 0.05:
                    z_t_next = max(zf, z_t_cur - max(1.5, 3.0 * doc_scale))
                    zone_z = _clip_above_keepout(safe_zone, pl.rot, z_t_next, keep_local)
                    n_try = n_ok = 0
                    for rp_xy in _raster_clear_polygon(zone_z, stepover=t2_finish.diameter_mm * 0.65):
                        n_try += 1
                        if _emit_safe_xy_path(ops, rp_xy, round(z_t_next, 3), local_safe_z, f_cut2, f_plunge2, pl.rot, guard, r2, t2_finish.stickout_mm, t2_finish.flute_length_mm, cur_pos) > 0:
                            n_ok += 1
                    if n_ok < n_try:
                        deep_levels.append((target_area, upper_solid, float(z_t_next)))
                    z_t_cur = z_t_next

            # Tall parts: T2 (5 mm) is reach-limited to 90 mm. Re-cut the levels where its paths were dropped
            # with the longer roughing tool; the region keeps T1's radius + 0.15 mm off all material above
            # the face, and the guard still checks every move (holder, collet, keepout).
            if is_tall_part and deep_levels and t1_rough.stickout_mm > t2_finish.stickout_mm + 5.0:
                ops.append(CancelTiltedWorkPlaneOp(return_home_bc=False, safe_z=cur_pos[2]))
                _ensure_tool(t1_rough)
                ops.append(
                    TiltedWorkPlaneOp(
                        plane_id=pl.plane_id,
                        b_deg=pl.b_deg,
                        c_deg=pl.c_deg,
                        origin_x=float(org[0]),
                        origin_y=float(org[1]),
                        origin_z=float(org[2]),
                        euler_i=pl.euler_ijk[0],
                        euler_j=pl.euler_ijk[1],
                        euler_k=pl.euler_ijk[2],
                        safe_z=local_safe_z,
                    )
                )
                cur_pos = [0.0, 0.0, local_safe_z]
                for tgt, upper, zl in deep_levels:
                    zone = tgt.intersection(local_stock_rect)
                    if upper is not None:
                        zone = zone.difference(upper.buffer(r1 + 0.15))
                    zone = _clip_above_keepout(zone, pl.rot, zl, keep_local)
                    if zone is None or zone.is_empty:
                        continue
                    for rp_xy in _raster_clear_polygon(zone, stepover=t1_rough.diameter_mm * 0.65):
                        _emit_safe_xy_path(ops, rp_xy, round(zl, 3), local_safe_z, f_cut1, f_plunge1, pl.rot, guard, r1, z_so1, z_fl1, cur_pos)
        elif is_radial_b90 and t_radial is not None:
            # F10: Radial B=90 deg stepped local Z-level stock clearing for tall parts (> 70 mm)
            r_rad = t_radial.diameter_mm * 0.5
            _, f_cut_rad, f_plunge_rad = _sf(
                t_radial.diameter_mm, t_radial.flute_count, t_radial.stickout_mm
            )
            lx_max_safe = min(float(lx_max), -(zmin - 1.0 - float(org[2])))
            if lx_max_safe > float(lx_min) + 1.0:
                lrect = shapely_box(float(lx_min), float(ly_min), lx_max_safe, float(ly_max))
                full_sil = _slice_triangles_poly_at_or_above(tris_local, 0.0)
                if full_sil is not None and not full_sil.is_empty:
                    work_zone = full_sil.buffer(r_rad + 2.0).intersection(lrect)
                    z_crest = float(tris_local[:, :, 2].max()) if len(tris_local) else 0.0
                    z_rad_levels = [round(float(z), 2) for z in np.arange(z_crest - 2.0, 14.0, -5.0)]
                    for z_tail in (8.0, 0.0):
                        if (not z_rad_levels or z_tail < z_rad_levels[-1] - 0.5) and z_tail < z_crest - 0.1:
                            z_rad_levels.append(z_tail)
                    for zl in z_rad_levels:
                        if zl < 0.0:
                            continue
                        pp = _slice_triangles_poly_at_or_above(tris_local, zl)
                        if pp is None or pp.is_empty:
                            continue
                        clearable = _clip_above_keepout(
                            work_zone.difference(pp.buffer(r_rad + 0.03)), pl.rot, zl, keep_local
                        )
                        for poly in _extract_polygons(clearable):
                            if poly.area < 4.0:
                                continue
                            for rp_xy in _raster_clear_polygon(poly, stepover=6.0):
                                _emit_safe_xy_path(
                                    ops,
                                    rp_xy,
                                    zl,
                                    local_safe_z,
                                    f_cut_rad,
                                    f_plunge_rad,
                                    pl.rot,
                                    guard,
                                    r_rad,
                                    t_radial.stickout_mm,
                                    t_radial.flute_length_mm,
                                    cur_pos,
                                )
                        perim = pp.buffer(r_rad + 0.02).intersection(lrect)
                        for poly in _extract_polygons(perim):
                            ext_coords = [(float(c[0]), float(c[1])) for c in poly.exterior.coords]
                            _emit_safe_xy_path(
                                ops,
                                ext_coords,
                                zl,
                                local_safe_z,
                                f_cut_rad,
                                f_plunge_rad,
                                pl.rot,
                                guard,
                                r_rad,
                                t_radial.stickout_mm,
                                t_radial.flute_length_mm,
                                cur_pos,
                            )

        # Holes & partial-arc ports aligned with this plane (with dynamic small-tool/drill selection)
        plane_hole_so = (t_radial.stickout_mm if (is_radial_b90 and t_radial is not None) else max_stickout)
        plane_hole_fl = (t_radial.flute_length_mm if (is_radial_b90 and t_radial is not None) else flute_len)
        plane_holes = [h for h in ctx.holes if float(np.dot(-h.axis_inward, pl.normal)) >= 0.995]
        for h in plane_holes:
            h_local = pl.rot.T @ (h.center - org)
            hx, hy, hz = float(h_local[0]), float(h_local[1]), float(h_local[2])
            if h.cb_dia_mm is not None and h.cb_depth_mm is not None:
                cb_tool, _ = _select_hole_tool(
                    h.cb_dia_mm, catalog, plane_hole_so, plane_hole_fl, rpm_cap, synth_cache, reserved_tnums=reserved_tnums
                )
                if active_tool_num != cb_tool.tool_number:
                    ops.append(CancelTiltedWorkPlaneOp(return_home_bc=False, safe_z=cur_pos[2]))
                    _, fc_cb, fp_cb = _ensure_tool(cb_tool)
                    ops.append(
                        TiltedWorkPlaneOp(
                            plane_id=pl.plane_id,
                            b_deg=pl.b_deg,
                            c_deg=pl.c_deg,
                            origin_x=float(org[0]),
                            origin_y=float(org[1]),
                            origin_z=float(org[2]),
                            euler_i=pl.euler_ijk[0],
                            euler_j=pl.euler_ijk[1],
                            euler_k=pl.euler_ijk[2],
                            safe_z=local_safe_z,
                        )
                    )
                    cur_pos = [0.0, 0.0, local_safe_z]
                else:
                    _, fc_cb, fp_cb = _sf(cb_tool.diameter_mm, cb_tool.flute_count, cb_tool.stickout_mm)
                _emit_helical_hole(
                    ops,
                    hx,
                    hy,
                    hz,
                    hz - h.cb_depth_mm,
                    h.cb_dia_mm,
                    cb_tool.diameter_mm,
                    local_safe_z,
                    fc_cb,
                    fp_cb,
                    pl.rot,
                    guard,
                    cb_tool.stickout_mm,
                    cb_tool.flute_length_mm,
                    cur_pos,
                    is_partial=h.is_partial,
                )

            h_tool, is_drill = _select_hole_tool(
                h.diameter_mm,
                catalog,
                plane_hole_so,
                plane_hole_fl,
                rpm_cap,
                synth_cache,
                reserved_tnums=reserved_tnums,
                is_partial=h.is_partial,
            )
            reach_h = max_cut_depth_mm(h_tool.diameter_mm, is_drill)
            if h.depth_mm > reach_h + 1e-6:
                ops.append(CommentOp(
                    f"SKIPPED HOLE D{h.diameter_mm:.2f} DEPTH {h.depth_mm:.1f}: EXCEEDS {reach_h:.1f} MM REACH OF "
                    f"{h_tool.diameter_mm:.2f} MM {'DRILL' if is_drill else 'ENDMILL'}"
                ))
                continue
            if active_tool_num != h_tool.tool_number:
                ops.append(CancelTiltedWorkPlaneOp(return_home_bc=False, safe_z=cur_pos[2]))
                _, fc_h, fp_h = _ensure_tool(h_tool)
                ops.append(
                    TiltedWorkPlaneOp(
                        plane_id=pl.plane_id,
                        b_deg=pl.b_deg,
                        c_deg=pl.c_deg,
                        origin_x=float(org[0]),
                        origin_y=float(org[1]),
                        origin_z=float(org[2]),
                        euler_i=pl.euler_ijk[0],
                        euler_j=pl.euler_ijk[1],
                        euler_k=pl.euler_ijk[2],
                        safe_z=local_safe_z,
                    )
                )
                cur_pos = [0.0, 0.0, local_safe_z]
            else:
                _, fc_h, fp_h = _sf(h_tool.diameter_mm, h_tool.flute_count, h_tool.stickout_mm)
            _emit_helical_hole(
                ops,
                hx,
                hy,
                hz,
                hz - h.depth_mm,
                h_tool.diameter_mm if is_drill else h.diameter_mm,
                h_tool.diameter_mm,
                local_safe_z,
                fc_h,
                fp_h,
                pl.rot,
                guard,
                h_tool.stickout_mm,
                h_tool.flute_length_mm,
                cur_pos,
                is_partial=h.is_partial,
            )

    guard.origin = np.zeros(3, dtype=np.float64)
    if len(planes) > 1:
        ops.append(CancelTiltedWorkPlaneOp(return_home_bc=True, safe_z=cur_pos[2]))
    for note in skipped_plane_notes:
        ops.append(CommentOp(note))

    stem = sanitize_filename(body.name or body.body_id)
    nc_path = out_path / f"{stem}_OP10_3PLUS2_{post.name}.nc"
    header = ProgramHeader(
        program_number=9010,
        title=f"{body.name} 3PLUS2 INDEXED 5AXIS",
        wcs="G54",
        units="mm",
        plane="G17",
        safe_z=z_safe_top,
        plunge_clear_z=round(zmax + 3.0, 2),
        comments=[
            f"MATERIAL: {material.material_id}",
            f"PROCESS: 3+2 INDEXED 5-AXIS ({post.name.upper()})",
            f"PLANES: {len(planes)} INDEXED ORIENTATIONS, 1 CLAMPING",
        ],
    )
    gcode_text = post.emit(ProgramIR(header=header, ops=ops))
    nc_path.write_text(gcode_text, encoding="utf-8")

    tx, ty, tz = body.mcs_translation
    mcs_part_bbox = body.mcs_bbox or BoundingBox(
        x_min=xmin + tx,
        x_max=xmax + tx,
        y_min=ymin + ty,
        y_max=ymax + ty,
        z_min=zmin + tz,
        z_max=zmax + tz,
    )
    mcs_stock_bbox = BoundingBox(
        x_min=stock_bounds[0] + tx,
        x_max=stock_bounds[1] + tx,
        y_min=stock_bounds[2] + ty,
        y_max=stock_bounds[3] + ty,
        z_min=stock_bounds[4] + tz,
        z_max=stock_bounds[5] + tz,
    )
    indexed_planes_meta = [
        {
            "plane_id": p.plane_id,
            "label": p.label,
            "b_deg": p.b_deg,
            "c_deg": p.c_deg,
            "euler_zxz_deg": list(p.euler_ijk),
            "origin_mm": [round(float(v), 3) for v in p.origin],
            "normal": [round(float(v), 5) for v in p.normal],
            "twp_code": "G54" if p.b_deg < 1e-3 else ("G68.2/G53.1" if post.name == "fanuc" else "G254"),
        }
        for p in planes
    ]

    return [
        SetupProgram(
            setup_id="OP10_3PLUS2",
            process=ProcessType.MILL_3PLUS2.value,
            work_offset="G54",
            wcs="G54",
            orientation_axis="+Z",
            plane_mode="G17",
            nc_path=str(nc_path),
            gcode_text=gcode_text,
            tools_used=list(used_tools.values()) or [t1_rough, t2_finish],
            moves=_ops_to_mcs_moves(ops, body.mcs_translation, planes_by_id),
            tool_change_count=max(1, len(used_tools)),
            stock_bbox=mcs_stock_bbox,
            part_bbox=mcs_part_bbox,
            fixture_keepout_max_z=round(mcs_part_bbox.z_min - 2.0, 3),
            post_processor=post.name,
            jaw_orientation="Single-clamping 5-axis trunnion vise (+Z datum)",
            indexed_planes=indexed_planes_meta,
            clamping_count=1,
            machine_envelope={
                "machine_name": "Haas UMC-750 / 5-Axis Trunnion",
                "b_min_deg": MACHINE_5AXIS_B_MIN_DEG,
                "b_max_deg": MACHINE_5AXIS_B_MAX_DEG,
                "c_min_deg": MACHINE_5AXIS_C_MIN_DEG,
                "c_max_deg": MACHINE_5AXIS_C_MAX_DEG,
                "vise_keepout_z_mm": round(zmin - 2.0, 3),
            },
            coordinate_frame="raw_step",
        )
    ]
