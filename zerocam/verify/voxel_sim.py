"""Fast 3D NumPy voxel stock-removal, collision, and engagement simulator."""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import shapely
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon, box

from zerocam.config import (
    MACHINE_RAPID_MM_MIN,
    MACHINE_TOOL_CHANGE_SEC,
    MCS_CONFIG,
)
from zerocam.models import (
    BodyFeatures,
    ToolSpec,
    VerificationErrorCode,
    VerificationIssue,
)
from zerocam.verify.gcode_parser import ParsedGCodeProgram, ParsedSegment
from zerocam.verify.physics import (
    CutEngagement,
    load_tool_catalog,
    resolve_tool_spec,
)


@dataclass
class VoxelGridSpec:
    """3D grid axes and canonical MCS bounds for the voxel simulator."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    part_dx: float
    part_dy: float
    part_dz: float
    resolution_mm: float
    fixture_keepout_max_z: float
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray


@dataclass
class VoxelSimulationResult:
    """Outputs of independent 3D voxel stock-removal simulation."""

    resolution_mm: float
    stock_removed_pct: float
    target_completeness_pct: float
    gouge_voxel_count: int
    excess_voxel_count: int
    fixture_collision_count: int
    rapid_collision_count: int
    expected_removable_volume_mm3: float
    removed_volume_mm3: float
    gouge_volume_mm3: float
    estimated_cycle_time_sec: float
    issues: list[VerificationIssue] = field(default_factory=list)
    engagements: list[CutEngagement] = field(default_factory=list)
    elapsed_sec: float = 0.0


@dataclass
class MultisetupInput:
    """Single setup entry for chained multi-face 3-axis voxel simulation."""

    setup_id: str
    orientation_axis: str
    program: ParsedGCodeProgram
    setup_rotation_euler_deg: tuple[float, float, float] | None = None


@dataclass
class ChainedMultisetupSimulationResult(VoxelSimulationResult):
    """Full-body chained multi-face (`+Z/-Z/+X/-X/+Y/-Y`) simulation result."""

    setup_ids: list[str] = field(default_factory=list)
    setup_axes: list[str] = field(default_factory=list)
    setup_results: list[VoxelSimulationResult] = field(default_factory=list)


@dataclass
class Chained2SetupSimulationResult(ChainedMultisetupSimulationResult):
    """Full-body 2-setup flip simulation result preserving per-setup summaries."""

    op10_result: VoxelSimulationResult | None = None
    op20_result: VoxelSimulationResult | None = None


# Exact right-handed 3x3 orthogonal rotation matrices mapping canonical +Z MCS -> setup local MCS
# where setup orientation_axis maps to +Z_setup (aligned with mill_3axis.py and independent_3d_verifier.py).
SETUP_ROTATION_MATRICES: dict[str, np.ndarray] = {
    "+Z": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "-Z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "+X": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
    "-X": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
    "+Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "-Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
}

SETUP_EULER_DEG: dict[str, tuple[float, float, float]] = {
    "+Z": (0.0, 0.0, 0.0),
    "-Z": (180.0, 0.0, 0.0),
    "+X": (0.0, -90.0, 0.0),
    "-X": (0.0, 90.0, 0.0),
    "+Y": (90.0, 0.0, 0.0),
    "-Y": (-90.0, 0.0, 0.0),
}

_AXIS_UNIT_VECS: dict[str, np.ndarray] = {
    "+Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    "-Z": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "+X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=np.float64),
}


def _euler_xyz_to_matrix(euler_deg: tuple[float, float, float]) -> np.ndarray:
    """Build right-handed `Rz @ Ry @ Rx` rotation matrix from Euler angles in degrees."""
    rx, ry, rz = (math.radians(float(a)) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mat = mz @ my @ mx
    rounded = np.round(mat)
    if np.allclose(mat, rounded, atol=1e-5):
        return rounded.astype(np.float64)
    return mat


def resolve_setup_rotation(
    orientation_axis: str = "+Z",
    setup_rotation_euler_deg: tuple[float, float, float] | None = None,
) -> tuple[str, np.ndarray]:
    """Return normalized axis label and exact 3x3 orthogonal rotation matrix `R` (canonical -> setup)."""
    axis = (orientation_axis or "+Z").strip().upper()
    if axis not in SETUP_ROTATION_MATRICES:
        axis = "+Z"
    if setup_rotation_euler_deg is not None and any(abs(float(a)) > 1e-4 for a in setup_rotation_euler_deg):
        cand = _euler_xyz_to_matrix(setup_rotation_euler_deg)
        # Accept Euler override only if it is an exact orthogonal signed-permutation matrix aligning axis -> +Z
        is_signed_perm = (
            np.all(np.isin(cand, (-1.0, 0.0, 1.0)))
            and np.allclose(np.abs(cand).sum(axis=0), 1.0)
            and np.allclose(np.abs(cand).sum(axis=1), 1.0)
        )
        if is_signed_perm and np.allclose(cand @ _AXIS_UNIT_VECS[axis], np.array([0.0, 0.0, 1.0]), atol=1e-5):
            return axis, cand
    return axis, SETUP_ROTATION_MATRICES[axis]


def setup_part_dims(
    canon_dims: tuple[float, float, float],
    rot: np.ndarray,
) -> tuple[float, float, float]:
    """Return `(dx_s, dy_s, dz_s)` part extents in setup local coordinates."""
    dims_s = np.abs(rot) @ np.asarray(canon_dims, dtype=np.float64)
    return (float(dims_s[0]), float(dims_s[1]), float(dims_s[2]))


def canonical_to_setup_point(
    pt: tuple[float, float, float],
    canon_dims: tuple[float, float, float],
    rot: np.ndarray,
) -> tuple[float, float, float]:
    """Map point `p_canon` in canonical `+Z` MCS to setup local MCS `p_setup`."""
    _, _, dz = canon_dims
    _, _, dz_s = setup_part_dims(canon_dims, rot)
    c_part = np.array([0.0, 0.0, -0.5 * dz], dtype=np.float64)
    p_s = rot @ (np.asarray(pt, dtype=np.float64) - c_part) - np.array([0.0, 0.0, 0.5 * dz_s], dtype=np.float64)
    return (float(p_s[0]), float(p_s[1]), float(p_s[2]))


def setup_to_canonical_point(
    pt: tuple[float, float, float],
    canon_dims: tuple[float, float, float],
    rot: np.ndarray,
) -> tuple[float, float, float]:
    """Map point `p_setup` in setup local MCS back to canonical `+Z` MCS `p_canon`."""
    _, _, dz = canon_dims
    _, _, dz_s = setup_part_dims(canon_dims, rot)
    c_part = np.array([0.0, 0.0, -0.5 * dz], dtype=np.float64)
    p_c = rot.T @ (np.asarray(pt, dtype=np.float64) + np.array([0.0, 0.0, 0.5 * dz_s], dtype=np.float64)) + c_part
    return (float(p_c[0]), float(p_c[1]), float(p_c[2]))


def _build_setup_grid_view(
    canon_grid: VoxelGridSpec,
    canon_arrays: dict[str, np.ndarray],
    orientation_axis: str = "+Z",
    setup_rotation_euler_deg: tuple[float, float, float] | None = None,
) -> tuple[VoxelGridSpec, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Build exact ZERO-COPY NumPy views of canonical `+Z` voxel arrays in any orthogonal setup frame.

    Returns `(setup_grid, setup_views, setup_fixture_mask, rot_mat)`.
    Mutating `setup_views[key]` mutates `canon_arrays[key]` directly in canonical `+Z` MCS with zero
    resampling blur and zero extra 3D array copies.
    """
    _, rot = resolve_setup_rotation(orientation_axis, setup_rotation_euler_deg)
    canon_dims = (canon_grid.part_dx, canon_grid.part_dy, canon_grid.part_dz)
    dx_s, dy_s, dz_s = setup_part_dims(canon_dims, rot)
    c_part = (0.0, 0.0, -0.5 * canon_grid.part_dz)
    shift_s = (0.0, 0.0, -0.5 * dz_s)
    canon_axes = (canon_grid.xs, canon_grid.ys, canon_grid.zs)

    perm_list: list[int] = []
    slice_list: list[slice] = []
    setup_axes: list[np.ndarray] = []
    for r in range(3):
        k = int(np.argmax(np.abs(rot[r])))
        sign = 1.0 if rot[r, k] >= 0.0 else -1.0
        perm_list.append(k)
        slice_list.append(slice(None) if sign > 0.0 else slice(None, None, -1))
        ax_c = canon_axes[k]
        if sign > 0.0:
            ax_s = (ax_c - c_part[k]) + shift_s[r]
        else:
            ax_s = -(ax_c[::-1] - c_part[k]) + shift_s[r]
        setup_axes.append(ax_s)

    perm = (perm_list[0], perm_list[1], perm_list[2])
    slices = (slice_list[0], slice_list[1], slice_list[2])
    xs_s, ys_s, zs_s = setup_axes
    res = canon_grid.resolution_mm
    keepout_max_z = MCS_CONFIG.fixture_keepout_max_z(dz_s)

    setup_grid = VoxelGridSpec(
        x_min=float(xs_s[0] - 0.5 * res),
        x_max=float(xs_s[-1] + 0.5 * res),
        y_min=float(ys_s[0] - 0.5 * res),
        y_max=float(ys_s[-1] + 0.5 * res),
        z_min=float(zs_s[0] - 0.5 * res),
        z_max=float(zs_s[-1] + 0.5 * res),
        part_dx=dx_s,
        part_dy=dy_s,
        part_dz=dz_s,
        resolution_mm=res,
        fixture_keepout_max_z=keepout_max_z,
        xs=xs_s,
        ys=ys_s,
        zs=zs_s,
    )

    views = {name: np.transpose(arr, perm)[slices] for name, arr in canon_arrays.items()}
    fixture_z_mask = zs_s <= keepout_max_z + 1e-9
    fixture_mask = np.broadcast_to(
        fixture_z_mask[None, None, :],
        (len(xs_s), len(ys_s), len(zs_s)),
    ).copy()
    return setup_grid, views, fixture_mask, rot


def _read_stl_triangles(stl_path: Path) -> np.ndarray:
    """Load binary or ASCII STL file into an `(N, 3, 3)` float64 triangle vertex array."""
    data = stl_path.read_bytes()
    if len(data) >= 84:
        n_tri = struct.unpack_from("<I", data, 80)[0]
        expected_len = 84 + n_tri * 50
        if len(data) == expected_len and n_tri > 0:
            dt = np.dtype(
                [
                    ("normal", "<f4", (3,)),
                    ("verts", "<f4", (3, 3)),
                    ("attr", "<u2"),
                ]
            )
            arr = np.frombuffer(data, dtype=dt, offset=84, count=n_tri)
            return arr["verts"].astype(np.float64, copy=True)

    # ASCII STL fallback
    tris: list[list[list[float]]] = []
    cur_verts: list[list[float]] = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                cur_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(cur_verts) == 3:
                    tris.append(cur_verts)
                    cur_verts = []
    if not tris:
        raise ValueError(f"STL file contains zero triangles: {stl_path}")
    return np.asarray(tris, dtype=np.float64)


def _get_xcaf_label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _load_step_shape(step_path: Path, body_name: str | None = None) -> TopoDS_Shape:
    """Load a solid shape from STEP via XCAF (or STEPControl_Reader fallback)."""
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")
    if reader.Transfer(doc):
        shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        collected: list[tuple[str, TopoDS_Shape]] = []

        def _collect(label: TDF_Label, parent_loc: TopLoc_Location) -> None:
            if shape_tool.IsAssembly_s(label):
                comps = TDF_LabelSequence()
                shape_tool.GetComponents_s(label, comps)
                for i in range(1, comps.Length() + 1):
                    comp = comps.Value(i)
                    comp_loc = shape_tool.GetLocation_s(comp)
                    combined_loc = parent_loc.Multiplied(comp_loc)
                    ref = TDF_Label()
                    if not shape_tool.GetReferredShape_s(comp, ref):
                        ref = comp
                    if shape_tool.IsAssembly_s(ref):
                        _collect(ref, combined_loc)
                    else:
                        nm = _get_xcaf_label_name(comp) or _get_xcaf_label_name(ref)
                        shp = shape_tool.GetShape_s(ref).Located(combined_loc)
                        collected.append((nm, shp))
            else:
                nm = _get_xcaf_label_name(label)
                shp = shape_tool.GetShape_s(label).Located(parent_loc)
                collected.append((nm, shp))

        free = TDF_LabelSequence()
        shape_tool.GetFreeShapes(free)
        for i in range(1, free.Length() + 1):
            _collect(free.Value(i), TopLoc_Location())

        if collected:
            if body_name:
                target_norm = body_name.strip().lower()
                for nm, shp in collected:
                    if nm.strip().lower() == target_norm:
                        return shp
                for nm, shp in collected:
                    if target_norm in nm.strip().lower():
                        return shp
                raise ValueError(
                    f"Body '{body_name}' not found in {step_path}. Available: {[n for n, _ in collected]}"
                )
            return collected[0][1]

    # Fallback: plain STEPControl_Reader
    plain = STEPControl_Reader()
    if plain.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEPControl_Reader failed for {step_path}")
    plain.TransferRoots()
    one_shape = plain.OneShape()
    exp = TopExp_Explorer(one_shape, TopAbs_SOLID)
    if exp.More():
        return exp.Current()
    return one_shape


def _tessellate_ocp_shape(shape: TopoDS_Shape, linear_deflection: float = 0.06) -> np.ndarray:
    """Tessellate an OpenCASCADE B-Rep shape directly into `(N, 3, 3)` float64 triangles."""
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, 0.25, True)
    all_tris: list[np.ndarray] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None and tri.NbTriangles() > 0:
            trsf = loc.Transformation()
            is_identity = loc.IsIdentity()
            nb_nodes = tri.NbNodes()
            nodes = np.empty((nb_nodes, 3), dtype=np.float64)
            for idx in range(1, nb_nodes + 1):
                pt = tri.Node(idx)
                if not is_identity:
                    pt = pt.Transformed(trsf)
                nodes[idx - 1, 0] = pt.X()
                nodes[idx - 1, 1] = pt.Y()
                nodes[idx - 1, 2] = pt.Z()

            nb_tris = tri.NbTriangles()
            t_idx = np.empty((nb_tris, 3), dtype=np.int64)
            reversed_face = face.Orientation() == TopAbs_REVERSED
            for idx in range(1, nb_tris + 1):
                n1, n2, n3 = tri.Triangle(idx).Get()
                if reversed_face:
                    t_idx[idx - 1] = (n1 - 1, n3 - 1, n2 - 1)
                else:
                    t_idx[idx - 1] = (n1 - 1, n2 - 1, n3 - 1)
            all_tris.append(nodes[t_idx])
        exp.Next()

    if not all_tris:
        raise ValueError("Tessellation produced zero triangles from STEP shape")
    return np.concatenate(all_tris, axis=0)


def _apply_mcs_rotation(tris: np.ndarray, rot_mat: list[list[float]] | None) -> np.ndarray:
    """Apply a 3x3 or 4x4 MCS rotation matrix to `(N, 3, 3)` triangles."""
    if not rot_mat:
        return tris
    mat = np.asarray(rot_mat, dtype=np.float64)
    if mat.shape == (4, 4):
        rot = mat[:3, :3]
        trans = mat[:3, 3]
        return np.einsum("ij,nkj->nki", rot, tris) + trans
    if mat.shape == (3, 3):
        return np.einsum("ij,nkj->nki", mat, tris)
    return tris


def load_triangles_canonical_mcs(
    body_or_step_path: BodyFeatures | str | Path,
    *,
    body: BodyFeatures | None = None,
    body_name: str | None = None,
    flip_180_x: bool = False,
    setup_axis: str = "+Z",
    setup_rotation_euler_deg: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load STL or STEP solid triangles transformed into Canonical MCS (or any orthogonal setup frame).

    Canonical MCS: XY centered at `(0, 0)`, part top at `Z = 0.0`, part bottom at `Z = -dz`.
    If `flip_180_x=True` or `setup_axis != "+Z"`, applies the exact orthogonal rigid rotation
    so `setup_axis` faces `+Z_setup = 0.0`.
    """
    eff_body = body or (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)

    if isinstance(body_or_step_path, BodyFeatures):
        target_name = body_name or body_or_step_path.name
        if body_or_step_path.stl_path and Path(body_or_step_path.stl_path).is_file():
            tris = _read_stl_triangles(Path(body_or_step_path.stl_path))
        else:
            raise FileNotFoundError(
                f"BodyFeatures '{target_name}' has no readable stl_path ({body_or_step_path.stl_path})"
            )
    else:
        path = Path(body_or_step_path)
        if not path.is_file():
            raise FileNotFoundError(f"CAD/STL file not found: {path}")
        if eff_body is not None and eff_body.stl_path and Path(eff_body.stl_path).is_file():
            tris = _read_stl_triangles(Path(eff_body.stl_path))
        else:
            suffix = path.suffix.lower()
            if suffix == ".stl":
                tris = _read_stl_triangles(path)
            elif suffix in (".step", ".stp"):
                shape = _load_step_shape(path, body_name=body_name or (eff_body.name if eff_body else None))
                tris = _tessellate_ocp_shape(shape)
                if eff_body is not None and eff_body.mcs_rotation_matrix is not None:
                    tris = _apply_mcs_rotation(tris, eff_body.mcs_rotation_matrix)
            else:
                raise ValueError(f"Unsupported geometry file format '{suffix}': {path}")

    flat = tris.reshape(-1, 3)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    dx, dy, dz = (float(maxs[0] - mins[0]), float(maxs[1] - mins[1]), float(maxs[2] - mins[2]))

    cx = 0.5 * (float(mins[0]) + float(maxs[0]))
    cy = 0.5 * (float(mins[1]) + float(maxs[1]))
    z_top = float(maxs[2])

    mcs_tris = tris.copy()
    mcs_tris[..., 0] -= cx
    mcs_tris[..., 1] -= cy
    mcs_tris[..., 2] -= z_top

    eff_axis = (setup_axis or "+Z").strip().upper()
    if flip_180_x and eff_axis == "+Z":
        eff_axis = "-Z"

    if eff_axis != "+Z":
        _, rot = resolve_setup_rotation(eff_axis, setup_rotation_euler_deg)
        dx_s, dy_s, dz_s = setup_part_dims((dx, dy, dz), rot)
        c_part = np.array([0.0, 0.0, -0.5 * dz], dtype=np.float64)
        mcs_tris = np.einsum("ij,nkj->nki", rot, mcs_tris - c_part) - np.array([0.0, 0.0, 0.5 * dz_s], dtype=np.float64)
        return mcs_tris, (dx_s, dy_s, dz_s)

    return mcs_tris, (dx, dy, dz)


def voxelize_mesh_to_mcs_masks(
    tris: np.ndarray,
    part_dims: tuple[float, float, float],
    *,
    requested_resolution_mm: float = 0.5,
    max_voxels: int = 2_600_000,
    adaptive_resolution: bool = True,
) -> tuple[VoxelGridSpec, dict[str, np.ndarray]]:
    """Voxelize closed triangle mesh via vectorized Z-column ray-triangle intersection.

    Builds `stock_mask`, `target_mask`, `eroded_target_mask`, `fixture_mask`, and
    `removable_mask` in Canonical MCS with symmetric XY axes around `(0, 0)`.
    """
    dx, dy, dz = part_dims
    x_min, x_max, y_min, y_max, z_min, z_max = MCS_CONFIG.stock_bounds(dx, dy, dz)
    fixture_keepout_max_z = MCS_CONFIG.fixture_keepout_max_z(dz)

    sx = x_max - x_min
    sy = y_max - y_min
    sz = z_max - z_min

    res = max(0.2, float(requested_resolution_mm))
    if adaptive_resolution and res <= 0.55 and (max(dx, dy, dz) <= 95.0 or min(dx, dy, dz) <= 28.0):
        res = min(res, 0.4)

    est_voxels = (sx / res) * (sy / res) * (sz / res)
    if est_voxels > max_voxels:
        scale = (est_voxels / max_voxels) ** (1.0 / 3.0)
        res = math.ceil((res * scale) * 40.0) / 40.0

    nx = max(1, int(math.ceil(sx / res)))
    ny = max(1, int(math.ceil(sy / res)))
    nz = max(1, int(math.ceil(sz / res)))
    if (nx * ny * nz) > int(max_voxels * 1.03):
        scale = ((nx * ny * nz) / max_voxels) ** (1.0 / 3.0)
        res = math.ceil((res * scale) * 40.0) / 40.0
        nx = max(1, int(math.ceil(sx / res)))
        ny = max(1, int(math.ceil(sy / res)))
        nz = max(1, int(math.ceil(sz / res)))

    # Symmetric XY centering ensures exact 180-deg X-flip alignment (ys[::-1] == -ys)
    x_grid_min = -0.5 * nx * res
    y_grid_min = -0.5 * ny * res
    xs = x_grid_min + (np.arange(nx, dtype=np.float64) + 0.5) * res
    ys = y_grid_min + (np.arange(ny, dtype=np.float64) + 0.5) * res
    zs = z_min + (np.arange(nz, dtype=np.float64) + 0.5) * res

    # Sub-micron asymmetric jitter avoids edge/vertex degeneracies on axis-aligned CAD meshes
    xs_ray = xs + 1.137e-6
    ys_ray = ys + 1.793e-6

    flip = np.zeros((nx, ny, nz), dtype=bool)

    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]

    x0_arr, y0_arr, z0_arr = v0[:, 0], v0[:, 1], v0[:, 2]
    x1_arr, y1_arr, z1_arr = v1[:, 0], v1[:, 1], v1[:, 2]
    x2_arr, y2_arr, z2_arr = v2[:, 0], v2[:, 1], v2[:, 2]

    area2_arr = (x1_arr - x0_arr) * (y2_arr - y0_arr) - (y1_arr - y0_arr) * (x2_arr - x0_arr)
    non_vert_idx = np.flatnonzero(np.abs(area2_arr) > 1e-11)

    for t_i in non_vert_idx:
        area2 = float(area2_arr[t_i])
        ax, ay, az = float(x0_arr[t_i]), float(y0_arr[t_i]), float(z0_arr[t_i])
        if area2 > 0.0:
            bx, by, bz = float(x1_arr[t_i]), float(y1_arr[t_i]), float(z1_arr[t_i])
            cx, cy, cz = float(x2_arr[t_i]), float(y2_arr[t_i]), float(z2_arr[t_i])
        else:
            bx, by, bz = float(x2_arr[t_i]), float(y2_arr[t_i]), float(z2_arr[t_i])
            cx, cy, cz = float(x1_arr[t_i]), float(y1_arr[t_i]), float(z1_arr[t_i])
            area2 = -area2

        tx_min = min(ax, bx, cx)
        tx_max = max(ax, bx, cx)
        ty_min = min(ay, by, cy)
        ty_max = max(ay, by, cy)

        ix0 = int(np.searchsorted(xs_ray, tx_min, side="left"))
        ix1 = int(np.searchsorted(xs_ray, tx_max, side="right"))
        iy0 = int(np.searchsorted(ys_ray, ty_min, side="left"))
        iy1 = int(np.searchsorted(ys_ray, ty_max, side="right"))
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        px = xs_ray[ix0:ix1, None]
        py = ys_ray[None, iy0:iy1]

        w0 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
        w1 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
        w2 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)

        # GPU top-left edge ownership rule prevents double-counting shared triangle edges
        tl0 = (cy < by) or (cy == by and cx < bx)
        tl1 = (ay < cy) or (ay == cy and ax < cx)
        tl2 = (by < ay) or (by == ay and bx < ax)

        inside = (
            (w0 >= 0.0 if tl0 else w0 > 0.0)
            & (w1 >= 0.0 if tl1 else w1 > 0.0)
            & (w2 >= 0.0 if tl2 else w2 > 0.0)
        )
        if not np.any(inside):
            continue

        hi, hj = np.nonzero(inside)
        z_hits = (w0[hi, hj] * az + w1[hi, hj] * bz + w2[hi, hj] * cz) / area2
        iz_hits = np.searchsorted(zs, z_hits, side="right")
        valid = iz_hits < nz
        if np.any(valid):
            np.bitwise_xor.at(flip, (ix0 + hi[valid], iy0 + hj[valid], iz_hits[valid]), True)

    target_mask = np.logical_xor.accumulate(flip, axis=2)
    z_part_mask = (zs >= -dz - 1e-6) & (zs <= 1e-6)
    target_mask &= z_part_mask[None, None, :]

    # 18-connected 1-voxel erosion (~0.4-0.5mm axial / ~0.56-0.7mm diagonal) avoids false gouges on curved/filleted edges
    struct = ndimage.generate_binary_structure(3, 2)
    eroded_target_mask = ndimage.binary_erosion(target_mask, structure=struct, border_value=0)

    stock_mask = np.ones((nx, ny, nz), dtype=bool)
    fixture_z_mask = zs <= fixture_keepout_max_z + 1e-9
    fixture_mask = np.broadcast_to(fixture_z_mask[None, None, :], (nx, ny, nz)).copy()
    removable_mask = stock_mask & (~target_mask) & (zs[None, None, :] >= -dz - 1e-6)

    grid = VoxelGridSpec(
        x_min=float(x_grid_min),
        x_max=float(-x_grid_min),
        y_min=float(y_grid_min),
        y_max=float(-y_grid_min),
        z_min=z_min,
        z_max=float(z_min + nz * res),
        part_dx=dx,
        part_dy=dy,
        part_dz=dz,
        resolution_mm=res,
        fixture_keepout_max_z=fixture_keepout_max_z,
        xs=xs,
        ys=ys,
        zs=zs,
    )
    masks = {
        "stock_mask": stock_mask,
        "target_mask": target_mask,
        "eroded_target_mask": eroded_target_mask,
        "fixture_mask": fixture_mask,
        "removable_mask": removable_mask,
    }
    return grid, masks


def _expand_arc_segment(
    seg: ParsedSegment,
    resolution_mm: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Discretize a `G02`/`G03` G17 arc (with optional helical Z) into linear chords."""
    x0, y0, z0 = seg.x0, seg.y0, seg.z0
    x1, y1, z1 = seg.x1, seg.y1, seg.z1
    clockwise = seg.move_type == "arc_cw"

    if seg.i is not None or seg.j is not None:
        xc = x0 + (seg.i or 0.0)
        yc = y0 + (seg.j or 0.0)
        radius = math.hypot(x0 - xc, y0 - yc)
    elif seg.r is not None:
        r_val = float(seg.r)
        radius = abs(r_val)
        dx = x1 - x0
        dy = y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 1e-7:
            return [(x0, y0, z0, x1, y1, z1)]
        half_c = min(radius, chord * 0.5)
        h = math.sqrt(max(0.0, radius * radius - half_c * half_c))
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        nx_u, ny_u = -dy / chord, dx / chord
        sign = 1.0 if ((not clockwise and r_val > 0.0) or (clockwise and r_val < 0.0)) else -1.0
        xc = mx + sign * h * nx_u
        yc = my + sign * h * ny_u
    else:
        return [(x0, y0, z0, x1, y1, z1)]

    if radius < 1e-6:
        return [(x0, y0, z0, x1, y1, z1)]

    a0 = math.atan2(y0 - yc, x0 - xc)
    a1 = math.atan2(y1 - yc, x1 - xc)
    chord_xy = math.hypot(x1 - x0, y1 - y0)

    if chord_xy < 1e-4:
        sweep = -2.0 * math.pi if clockwise else 2.0 * math.pi
    else:
        sweep = a1 - a0
        if clockwise:
            while sweep >= 0.0:
                sweep -= 2.0 * math.pi
        else:
            while sweep <= 0.0:
                sweep += 2.0 * math.pi

    arc_len = abs(sweep) * radius
    step_len = max(0.25, resolution_mm * 0.5)
    n_steps = max(4, min(120, int(math.ceil(arc_len / step_len))))
    if abs(z1 - z0) > step_len:
        n_steps = max(n_steps, min(120, int(math.ceil(abs(z1 - z0) / step_len))))

    out: list[tuple[float, float, float, float, float, float]] = []
    px, py, pz = x0, y0, z0
    for s in range(1, n_steps + 1):
        frac = s / n_steps
        if s == n_steps:
            nx, ny, nz = x1, y1, z1
        else:
            ang = a0 + sweep * frac
            nx = xc + radius * math.cos(ang)
            ny = yc + radius * math.sin(ang)
            nz = z0 + (z1 - z0) * frac
        out.append((px, py, pz, nx, ny, nz))
        px, py, pz = nx, ny, nz
    return out


def _subdivide_3d_ramp(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    resolution_mm: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Subdivide angled 3D linear ramps so bottom Z tracks slope accurately."""
    l_xy = math.hypot(x1 - x0, y1 - y0)
    dz_abs = abs(z1 - z0)
    if l_xy > 1e-4 and dz_abs > 0.5 * resolution_mm:
        n_steps = max(2, min(80, int(math.ceil(dz_abs / (0.5 * resolution_mm)))))
        out: list[tuple[float, float, float, float, float, float]] = []
        px, py, pz = x0, y0, z0
        for s in range(1, n_steps + 1):
            frac = s / n_steps
            if s == n_steps:
                nx, ny, nz = x1, y1, z1
            else:
                nx = x0 + (x1 - x0) * frac
                ny = y0 + (y1 - y0) * frac
                nz = z0 + (z1 - z0) * frac
            out.append((px, py, pz, nx, ny, nz))
            px, py, pz = nx, ny, nz
        return out
    return [(x0, y0, z0, x1, y1, z1)]


def _capsule_footprint_xy(
    xs_sub: np.ndarray,
    ys_sub: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
) -> np.ndarray:
    """Compute exact 2D boolean swept-circle footprint over local `[xs_sub, ys_sub]` patch."""
    vx = x1 - x0
    vy = y1 - y0
    len2 = vx * vx + vy * vy
    wx = xs_sub[:, None] - x0
    wy = ys_sub[None, :] - y0
    if len2 > 1e-12:
        t = np.clip((wx * vx + wy * vy) / len2, 0.0, 1.0)
        dx = wx - t * vx
        dy = wy - t * vy
    else:
        dx = wx
        dy = wy
    return (dx * dx + dy * dy) <= (radius * radius + 1e-6)


def _pocket_check_polygon(pocket: PocketFeature, setup_axis: str, res: float) -> Polygon:
    """Build 2D pocket check polygon from boundary_polygon_2d (or rounded box fallback), shrunk by 0.5*res."""
    poly: Polygon | None = None
    if pocket.boundary_polygon_2d and len(pocket.boundary_polygon_2d) >= 3:
        pts = [
            (float(pt[0]), -float(pt[1])) if setup_axis == "-Z" else (float(pt[0]), float(pt[1]))
            for pt in pocket.boundary_polygon_2d
        ]
        cand = Polygon(pts)
        if not cand.is_valid:
            cand = cand.buffer(0)
        if isinstance(cand, MultiPolygon) and not cand.is_empty:
            cand = max(cand.geoms, key=lambda g: g.area)
        if isinstance(cand, Polygon) and not cand.is_empty and cand.area > 1e-4:
            poly = cand

    if poly is None:
        px = float(pocket.center[0])
        py = -float(pocket.center[1]) if setup_axis == "-Z" else float(pocket.center[1])
        half_x = max(0.5, 0.5 * float(pocket.length_mm))
        half_y = max(0.5, 0.5 * float(pocket.width_mm))
        base = box(px - half_x, py - half_y, px + half_x, py + half_y)
        r_c = float(pocket.min_corner_radius_mm or 0.0)
        if r_c > 0.1 and r_c < min(half_x, half_y) * 0.95:
            poly = base.buffer(-r_c).buffer(r_c, quad_segs=12)
        else:
            poly = base

    shrunk = poly.buffer(-0.5 * res)
    if isinstance(shrunk, MultiPolygon) and not shrunk.is_empty:
        shrunk = max(shrunk.geoms, key=lambda g: g.area)
    if isinstance(shrunk, Polygon) and not shrunk.is_empty and shrunk.area > 1e-4:
        return shrunk
    return poly


def _check_cavity_clearance(
    grid: VoxelGridSpec,
    target_mask: np.ndarray,
    removable_mask: np.ndarray,
    current_stock: np.ndarray,
    *,
    body: BodyFeatures | None = None,
    setup_axis: str = "+Z",
    canon_part_dims: tuple[float, float, float] | None = None,
    setup_rot: np.ndarray | None = None,
) -> list[VerificationIssue]:
    """Check that accessible holes and pockets (including pocket floors) were cleared from stock."""
    issues: list[VerificationIssue] = []
    res = grid.resolution_mm
    eff_axis, eff_rot = resolve_setup_rotation(setup_axis)
    if setup_rot is not None:
        eff_rot = setup_rot
    eff_canon_dims = canon_part_dims or (grid.part_dx, grid.part_dy, grid.part_dz)

    if body is not None:
        for hole in body.holes:
            if eff_axis not in (hole.accessible_from or ["+Z"]):
                continue
            r_check = max(0.5, 0.5 * float(hole.diameter_mm) - 0.35 * res)
            if eff_axis in ("+Z", "-Z"):
                hx, hy = float(hole.center[0]), float(hole.center[1])
                if eff_axis == "-Z":
                    hy = -hy
                if hole.z_top is not None:
                    z_top = float(hole.z_top)
                    z_bot = max(-eff_canon_dims[2], z_top - float(hole.depth_mm))
                elif eff_axis == "-Z" and hole.z_bottom is not None:
                    z_bot = float(hole.z_bottom)
                    z_top = min(0.0, z_bot + float(hole.depth_mm))
                else:
                    z_top = 0.0
                    z_bot = max(-eff_canon_dims[2], z_top - float(hole.depth_mm))
                if eff_axis == "-Z":
                    z_top, z_bot = -z_bot - eff_canon_dims[2], -z_top - eff_canon_dims[2]
            else:
                # Transform canonical hole endpoints into orthogonal side setup local frame
                hc = np.asarray(hole.center, dtype=np.float64)
                hdir = np.asarray(hole.axis_direction, dtype=np.float64)
                hnorm = float(np.linalg.norm(hdir))
                u = (hdir / hnorm) if hnorm > 1e-6 else _AXIS_UNIT_VECS[eff_axis]
                half_d = 0.5 * max(0.5, float(hole.depth_mm))
                pa_s = canonical_to_setup_point(tuple((hc - half_d * u).tolist()), eff_canon_dims, eff_rot)
                pb_s = canonical_to_setup_point(tuple((hc + half_d * u).tolist()), eff_canon_dims, eff_rot)
                hx = 0.5 * (pa_s[0] + pb_s[0])
                hy = 0.5 * (pa_s[1] + pb_s[1])
                z_top = min(0.0, max(pa_s[2], pb_s[2]))
                z_bot = max(-grid.part_dz, min(pa_s[2], pb_s[2]))

            ix0 = int(np.searchsorted(grid.xs, hx - r_check, side="left"))
            ix1 = int(np.searchsorted(grid.xs, hx + r_check, side="right"))
            iy0 = int(np.searchsorted(grid.ys, hy - r_check, side="left"))
            iy1 = int(np.searchsorted(grid.ys, hy + r_check, side="right"))
            iz0 = int(np.searchsorted(grid.zs, z_bot, side="left"))
            iz1 = int(np.searchsorted(grid.zs, z_top, side="right"))
            if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
                continue

            dx_arr = grid.xs[ix0:ix1, None] - hx
            dy_arr = grid.ys[None, iy0:iy1] - hy
            in_cyl = (dx_arr * dx_arr + dy_arr * dy_arr) <= (r_check * r_check)
            rem_hole = removable_mask[ix0:ix1, iy0:iy1, iz0:iz1] & in_cyl[:, :, None]
            total_hole = int(rem_hole.sum())
            if total_hole < 4:
                continue
            uncut_hole = int((rem_hole & current_stock[ix0:ix1, iy0:iy1, iz0:iz1]).sum())
            uncut_frac = uncut_hole / total_hole
            if uncut_frac > 0.20:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.INCOMPLETE_MACHINING,
                        severity="error",
                        message=(
                            f"Hole {hole.hole_id or ''} (Ø{hole.diameter_mm:.1f}mm at "
                            f"X={hx:.1f}, Y={hy:.1f}) remains {uncut_frac * 100.0:.1f}% uncut"
                        ),
                        position=(round(hx, 3), round(hy, 3), round(z_bot, 3)),
                        measured_value=round((1.0 - uncut_frac) * 100.0, 2),
                        limit_value=80.0,
                        unit="%",
                    )
                )

        for pocket in body.pockets:
            if eff_axis not in (pocket.accessible_from or ["+Z"]):
                continue
            if (pocket.width_mm <= 0.0 or pocket.length_mm <= 0.0) and len(pocket.boundary_polygon_2d) < 3:
                continue
            if eff_axis in ("+Z", "-Z"):
                px, py = float(pocket.center[0]), float(pocket.center[1])
                if eff_axis == "-Z":
                    py = -py
                check_poly = _pocket_check_polygon(pocket, eff_axis, res)
                minx, miny, maxx, maxy = check_poly.bounds

                z_top = float(pocket.z_top)
                z_bot = max(-eff_canon_dims[2], float(pocket.z_bottom))
                if eff_axis == "-Z":
                    z_top, z_bot = -z_bot - eff_canon_dims[2], -z_top - eff_canon_dims[2]
            else:
                # Transform canonical pocket center/extents into orthogonal side setup local frame
                pc = (float(pocket.center[0]), float(pocket.center[1]), 0.5 * (float(pocket.z_top) + float(pocket.z_bottom)))
                half_c = (
                    max(0.5, 0.5 * float(pocket.length_mm)),
                    max(0.5, 0.5 * float(pocket.width_mm)),
                    max(0.5, 0.5 * abs(float(pocket.z_top) - float(pocket.z_bottom)) or 0.5 * float(pocket.depth_mm)),
                )
                corners_s = [
                    canonical_to_setup_point(
                        (pc[0] + sx * half_c[0], pc[1] + sy * half_c[1], pc[2] + sz * half_c[2]),
                        eff_canon_dims,
                        eff_rot,
                    )
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (-1.0, 1.0)
                ]
                xs_c = [p[0] for p in corners_s]
                ys_c = [p[1] for p in corners_s]
                zs_c = [p[2] for p in corners_s]
                minx, maxx = min(xs_c) + 0.5 * res, max(xs_c) - 0.5 * res
                miny, maxy = min(ys_c) + 0.5 * res, max(ys_c) - 0.5 * res
                if maxx <= minx:
                    minx, maxx = min(xs_c), max(xs_c)
                if maxy <= miny:
                    miny, maxy = min(ys_c), max(ys_c)
                check_poly = box(minx, miny, maxx, maxy)
                px, py = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
                z_top = min(0.0, max(zs_c))
                z_bot = max(-grid.part_dz, min(zs_c))

            ix0 = int(np.searchsorted(grid.xs, minx, side="left"))
            ix1 = int(np.searchsorted(grid.xs, maxx, side="right"))
            iy0 = int(np.searchsorted(grid.ys, miny, side="left"))
            iy1 = int(np.searchsorted(grid.ys, maxy, side="right"))
            iz0 = int(np.searchsorted(grid.zs, z_bot, side="left"))
            iz1 = int(np.searchsorted(grid.zs, z_top, side="right"))
            if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
                continue

            xg, yg = np.meshgrid(grid.xs[ix0:ix1], grid.ys[iy0:iy1], indexing="ij")
            in_poly = shapely.contains_xy(check_poly, xg, yg)
            if not np.any(in_poly):
                continue

            rem_pkt = removable_mask[ix0:ix1, iy0:iy1, iz0:iz1] & in_poly[:, :, None]
            total_pkt = int(rem_pkt.sum())
            if total_pkt < 8:
                continue
            stock_pkt = current_stock[ix0:ix1, iy0:iy1, iz0:iz1]
            uncut_pkt = int((rem_pkt & stock_pkt).sum())
            uncut_frac = uncut_pkt / total_pkt

            # Also explicitly inspect bottom floor Z-slices (within ~1.5*res above lowest removable slice)
            z_counts = rem_pkt.sum(axis=(0, 1))
            active_k = np.flatnonzero(z_counts >= 4)
            floor_uncut_frac = 0.0
            if len(active_k) > 0:
                k_low = int(active_k[0])
                floor_span_layers = max(1, min(2, int(round(max(0.6, 1.5 * res) / res))))
                k_hi = min(len(z_counts), k_low + floor_span_layers)
                rem_floor = rem_pkt[:, :, k_low:k_hi]
                total_floor = int(rem_floor.sum())
                if total_floor >= 8:
                    uncut_floor = int((rem_floor & stock_pkt[:, :, k_low:k_hi]).sum())
                    floor_uncut_frac = uncut_floor / total_floor

            worst_uncut = max(uncut_frac, floor_uncut_frac)
            if worst_uncut > 0.12:
                reason_tag = (
                    f"floor remains {floor_uncut_frac * 100.0:.1f}% uncut"
                    if floor_uncut_frac > uncut_frac and floor_uncut_frac > 0.12
                    else f"remains {uncut_frac * 100.0:.1f}% uncut"
                )
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.INCOMPLETE_MACHINING,
                        severity="error",
                        message=(
                            f"Pocket {pocket.pocket_id or ''} at ({px:.1f}, {py:.1f}) {reason_tag}"
                        ),
                        position=(round(px, 3), round(py, 3), round(z_bot, 3)),
                        measured_value=round((1.0 - worst_uncut) * 100.0, 2),
                        limit_value=88.0,
                        unit="%",
                    )
                )
        return issues

    # Standalone STEP/STL cavity check (no BodyFeatures provided): check +Z accessible internal cavities
    below_top = grid.zs < -1e-6
    part_xy = np.any(target_mask, axis=2)
    # Exclude exterior margin outside part XY silhouette
    filled_xy = ndimage.binary_fill_holes(part_xy)
    interior_xy = filled_xy & (
        (np.abs(grid.xs[:, None]) <= 0.5 * grid.part_dx - res)
        & (np.abs(grid.ys[None, :]) <= 0.5 * grid.part_dy - res)
    )
    # Only voxels reachable from +Z without solid target ceiling overhead
    target_above = np.cumsum(target_mask[:, :, ::-1], axis=2)[:, :, ::-1] > 0
    accessible_internal = (
        removable_mask
        & below_top[None, None, :]
        & interior_xy[:, :, None]
        & (~target_above)
    )
    labeled, n_cav = ndimage.label(accessible_internal)
    voxel_vol = res ** 3
    for cid in range(1, n_cav + 1):
        cav_mask = labeled == cid
        cav_vox = int(cav_mask.sum())
        if cav_vox * voxel_vol < 30.0:
            continue
        uncut_vox = int((cav_mask & current_stock).sum())
        uncut_frac = uncut_vox / cav_vox
        if uncut_frac > 0.50:
            coords = np.argwhere(cav_mask)
            cx = float(grid.xs[coords[:, 0]].mean())
            cy = float(grid.ys[coords[:, 1]].mean())
            cz = float(grid.zs[coords[:, 2]].min())
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.INCOMPLETE_MACHINING,
                    severity="error",
                    message=(
                        f"Internal hole/pocket cavity near ({cx:.1f}, {cy:.1f}, {cz:.1f}) "
                        f"({cav_vox * voxel_vol:.1f} mm³) remains {uncut_frac * 100.0:.1f}% uncut"
                    ),
                    position=(round(cx, 3), round(cy, 3), round(cz, 3)),
                    measured_value=round((1.0 - uncut_frac) * 100.0, 2),
                    limit_value=50.0,
                    unit="%",
                )
            )
    return issues


def _resolve_effective_tool_type(tool: ToolSpec, base_tool: ToolSpec | None) -> str:
    """Resolve true cutter profile type (preserving ball_nose/chamfer_mill/spot_drill/tap/thread_mill)."""
    if base_tool is not None and abs(float(base_tool.diameter_mm) - float(tool.diameter_mm)) < 0.05:
        return base_tool.tool_type
    up_name = (tool.name or "").upper()
    if "BALL" in up_name:
        return "ball_nose"
    if "CHAMFER" in up_name:
        return "chamfer_mill"
    if "SPOT" in up_name:
        return "spot_drill"
    if "THREAD MILL" in up_name or "THREAD_MILL" in up_name:
        return "thread_mill"
    if "TAP" in up_name:
        return "tap"
    return tool.tool_type or "endmill"


def _compute_3d_tool_masks(
    xs_sub: np.ndarray,
    ys_sub: np.ndarray,
    zs_cut: np.ndarray,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    radius: float,
    eff_type: str,
    base_tool: ToolSpec | None,
    gouge_tol: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(fp_xy_full, cut_3d_mask, gouge_3d_mask)` over `[nx_sub, ny_sub, nz_cut]`.

    Models hemispherical `ball_nose` tips and 90-deg conical `chamfer_mill`/`spot_drill` tips,
    and checks gouges against `target_mask` with a `gouge_tol` (0.15 mm) inward envelope
    so sub-0.5mm fillet/wall gouges are caught without false-flagging tangent finish passes.
    """
    fp_xy = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, radius)
    nx_s, ny_s = fp_xy.shape
    nz_c = len(zs_cut)
    z_bot = min(z0, z1)

    if not np.any(fp_xy) or nz_c == 0:
        empty = np.zeros((nx_s, ny_s, nz_c), dtype=bool)
        return fp_xy, empty, empty

    r_gouge = max(0.05, radius - gouge_tol)
    if eff_type == "ball_nose":
        ball_r = (
            min(radius, max(0.2, float(base_tool.corner_radius_mm)))
            if (base_tool is not None and base_tool.corner_radius_mm > 0.1)
            else radius
        )
        r_sphere_chk = max(0.05, ball_r - gouge_tol)
        cut_3d = np.zeros((nx_s, ny_s, nz_c), dtype=bool)
        gouge_3d = np.zeros((nx_s, ny_s, nz_c), dtype=bool)
        cyl_start = nz_c
        for kz in range(nz_c):
            dz = float(zs_cut[kz]) - z_bot
            if dz >= ball_r:
                cyl_start = kz
                break
            if dz > 0.0:
                r_tip = math.sqrt(max(0.0, ball_r * ball_r - (ball_r - dz) ** 2))
                if r_tip >= 0.05:
                    cut_3d[:, :, kz] = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_tip)
            if dz >= gouge_tol:
                r_chk = math.sqrt(max(0.0, r_sphere_chk * r_sphere_chk - (ball_r - dz) ** 2))
                if r_chk >= 0.05:
                    gouge_3d[:, :, kz] = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_chk)
        if cyl_start < nz_c:
            cut_3d[:, :, cyl_start:] = fp_xy[:, :, None]
            fp_g = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_gouge)
            gouge_3d[:, :, cyl_start:] = fp_g[:, :, None]
        return fp_xy, cut_3d, gouge_3d

    if eff_type in ("chamfer_mill", "spot_drill", "drill"):
        is_twist_drill = eff_type == "drill"
        tan_half = 1.6642795 if is_twist_drill else 1.0  # 118° twist drill (59° half-angle) vs 90° spot/chamfer (45°)
        sin_half = 0.515038 if is_twist_drill else 0.707107
        cone_h = radius / tan_half
        tol_z = gouge_tol / sin_half
        cut_3d = np.broadcast_to(fp_xy[:, :, None], (nx_s, ny_s, nz_c)) if is_twist_drill else np.zeros((nx_s, ny_s, nz_c), dtype=bool)
        gouge_3d = np.zeros((nx_s, ny_s, nz_c), dtype=bool)
        cyl_start = nz_c
        for kz in range(nz_c):
            dz = float(zs_cut[kz]) - z_bot
            if dz >= cone_h:
                cyl_start = kz
                break
            if not is_twist_drill and dz > 0.0:
                r_tip = min(radius, dz * tan_half)
                if r_tip >= 0.05:
                    cut_3d[:, :, kz] = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_tip)
            if dz > tol_z:
                r_chk = min(r_gouge, (dz - tol_z) * tan_half)
                if r_chk >= 0.05:
                    gouge_3d[:, :, kz] = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_chk)
        if cyl_start < nz_c:
            if not is_twist_drill:
                cut_3d[:, :, cyl_start:] = fp_xy[:, :, None]
            fp_g = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_gouge)
            gouge_3d[:, :, cyl_start:] = fp_g[:, :, None]
        return fp_xy, cut_3d, gouge_3d

    # Flat-bottom cylindrical tools (endmill, face_mill, drill, thread_mill, tap, reamer)
    # Taps and thread mills engage internal thread crests ~0.5-0.65mm radially into the smooth CAD pilot hole wall
    if eff_type == "tap":
        r_gouge_eff = max(0.05, 0.78 * radius - gouge_tol)
    elif eff_type == "thread_mill":
        r_gouge_eff = max(0.05, radius - max(gouge_tol, 0.65))
    else:
        r_gouge_eff = r_gouge
    cut_3d = np.broadcast_to(fp_xy[:, :, None], (nx_s, ny_s, nz_c))
    fp_g = _capsule_footprint_xy(xs_sub, ys_sub, x0, y0, x1, y1, r_gouge_eff)
    gouge_3d = np.zeros((nx_s, ny_s, nz_c), dtype=bool)
    z_g_mask = zs_cut >= (z_bot + gouge_tol - 1e-6)
    if np.any(z_g_mask) and np.any(fp_g):
        gouge_3d[:, :, z_g_mask] = fp_g[:, :, None]
    return fp_xy, cut_3d, gouge_3d


def _run_voxel_program_on_grid(
    program: ParsedGCodeProgram,
    grid: VoxelGridSpec,
    current_stock: np.ndarray,
    target_mask: np.ndarray,
    eroded_target_mask: np.ndarray,
    fixture_mask: np.ndarray,
    gouged_mask: np.ndarray,
    *,
    setup_id: str,
    tool_catalog: dict[int, ToolSpec],
) -> tuple[int, int, float, list[VerificationIssue], list[CutEngagement]]:
    """Execute parsed G-code segments on an active 3D voxel stock grid in-place."""
    res = grid.resolution_mm
    voxel_vol = res ** 3
    issues: list[VerificationIssue] = list(program.syntax_errors)
    engagements: list[CutEngagement] = []

    seen_rapid_lines: set[int] = set()
    seen_fixture_lines: set[int] = set()
    seen_gouge_lines: set[int] = set()

    rapid_collision_count = 0
    fixture_collision_count = 0
    t_sec = 0.0

    xs, ys, zs = grid.xs, grid.ys, grid.zs

    for seg in program.segments:
        if seg.move_type == "tool_change":
            t_sec += MACHINE_TOOL_CHANGE_SEC
            continue
        if seg.move_type == "dwell":
            t_sec += seg.dwell_sec
            continue

        tool = resolve_tool_spec(seg.tool_number, program.tool_annotations, tool_catalog)
        base_tool = tool_catalog.get(seg.tool_number)
        eff_type = _resolve_effective_tool_type(tool, base_tool)
        radius = 0.5 * float(tool.diameter_mm)
        stickout = max(float(tool.stickout_mm), 4.0)
        flute_len = max(float(tool.flute_length_mm), 2.2 * float(tool.diameter_mm))

        if seg.move_type in ("arc_cw", "arc_ccw"):
            sub_segs = _expand_arc_segment(seg, res)
        elif seg.move_type in ("linear", "rapid"):
            sub_segs = _subdivide_3d_ramp(seg.x0, seg.y0, seg.z0, seg.x1, seg.y1, seg.z1, res)
        else:
            sub_segs = [(seg.x0, seg.y0, seg.z0, seg.x1, seg.y1, seg.z1)]

        # Aggregate local engagement across sub-segments of this G-code line
        line_removed_voxels = 0
        line_ap_vals: list[float] = []
        line_ae_vals: list[float] = []
        line_engaged_area = 0.0
        line_is_plunge = False

        for x0, y0, z0, x1, y1, z1 in sub_segs:
            dist_3d = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
            l_xy = math.hypot(x1 - x0, y1 - y0)
            dz_seg = z1 - z0

            if seg.move_type == "rapid":
                t_sec += dist_3d / max(1.0, MACHINE_RAPID_MM_MIN / 60.0)
            else:
                eff_feed = seg.feed if seg.feed > 1e-6 else 300.0
                if seg.feed_mode == "G95" and seg.rpm > 0:
                    eff_feed = seg.feed * seg.rpm
                t_sec += dist_3d / max(1e-3, eff_feed / 60.0)

            z_bot = min(z0, z1)
            z_top_col = max(z0, z1) + stickout
            z_top_cut = max(z0, z1) + flute_len

            # Out-of-grid deep fixture collision check (e.g. Z <= -dz - 1.5 below z_min)
            xy_near_fixture = (
                max(x0, x1) + radius >= grid.x_min - 15.0
                and min(x0, x1) - radius <= grid.x_max + 15.0
                and max(y0, y1) + radius >= grid.y_min - 15.0
                and min(y0, y1) - radius <= grid.y_max + 15.0
            )
            if xy_near_fixture and z_bot <= grid.fixture_keepout_max_z + 1e-6:
                if seg.move_type == "rapid" and not seg.is_peck_rapid:
                    if seg.line_number not in seen_rapid_lines:
                        seen_rapid_lines.add(seg.line_number)
                        rapid_collision_count += 1
                        issues.append(
                            VerificationIssue(
                                code=VerificationErrorCode.RAPID_COLLISION,
                                severity="error",
                                message=f"G00 rapid crashes into vise/fixture keep-out zone (Z={z_bot:.2f} <= {grid.fixture_keepout_max_z:.2f})",
                                setup_id=setup_id,
                                line_number=seg.line_number,
                                gcode_line=seg.gcode_line,
                                position=(round(x1, 3), round(y1, 3), round(z1, 3)),
                                measured_value=round(z_bot, 3),
                                limit_value=round(grid.fixture_keepout_max_z, 3),
                                unit="mm",
                            )
                        )
                elif seg.move_type != "rapid":
                    if seg.line_number not in seen_fixture_lines:
                        seen_fixture_lines.add(seg.line_number)
                        fixture_collision_count += 1
                        issues.append(
                            VerificationIssue(
                                code=VerificationErrorCode.FIXTURE_COLLISION,
                                severity="error",
                                message=f"Cutting move enters vise/fixture keep-out zone (Z={z_bot:.2f} <= {grid.fixture_keepout_max_z:.2f})",
                                setup_id=setup_id,
                                line_number=seg.line_number,
                                gcode_line=seg.gcode_line,
                                position=(round(x1, 3), round(y1, 3), round(z1, 3)),
                                measured_value=round(z_bot, 3),
                                limit_value=round(grid.fixture_keepout_max_z, 3),
                                unit="mm",
                            )
                        )

            ix0 = int(np.searchsorted(xs, min(x0, x1) - radius, side="left"))
            ix1 = int(np.searchsorted(xs, max(x0, x1) + radius, side="right"))
            iy0 = int(np.searchsorted(ys, min(y0, y1) - radius, side="left"))
            iy1 = int(np.searchsorted(ys, max(y0, y1) + radius, side="right"))
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            iz_col0 = int(np.searchsorted(zs, z_bot - 1e-6, side="left"))
            iz_col1 = int(np.searchsorted(zs, z_top_col + 1e-6, side="right"))
            iz_cut0 = iz_col0
            iz_cut1 = int(np.searchsorted(zs, z_top_cut + 1e-6, side="right"))
            if iz_col1 <= iz_col0:
                continue

            fp_xy = _capsule_footprint_xy(xs[ix0:ix1], ys[iy0:iy1], x0, y0, x1, y1, radius)
            if not np.any(fp_xy):
                continue

            if seg.move_type == "rapid":
                if seg.is_peck_rapid:
                    if eff_type == "drill":
                        _, _, gouge_peck_3d = _compute_3d_tool_masks(
                            xs[ix0:ix1],
                            ys[iy0:iy1],
                            zs[iz_col0:iz_col1],
                            x0=x0,
                            y0=y0,
                            z0=z0,
                            x1=x1,
                            y1=y1,
                            z1=z1,
                            radius=radius,
                            eff_type=eff_type,
                            base_tool=base_tool,
                        )
                        collide_3d = (
                            eroded_target_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                            & gouge_peck_3d
                        ) | (fixture_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1] & fp_xy[:, :, None])
                    else:
                        # Peck retract/re-entry inside drilled hole: still forbid solid part/fixture hit
                        collide_3d = (
                            eroded_target_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                            | fixture_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                        ) & fp_xy[:, :, None]
                elif l_xy <= 1e-4:
                    # Pure vertical rapid (retract UP or GRBL expanded peck re-entry inside cleared hole):
                    # still catches rapid plunge into uncut stock/solid part (e.g. G00 Z-10) & fixture!
                    r_vert = max(0.05, (0.78 * radius if eff_type == "tap" else radius) - 0.20)
                    fp_vert = _capsule_footprint_xy(xs[ix0:ix1], ys[iy0:iy1], x0, y0, x1, y1, r_vert)
                    collide_3d = (
                        (
                            current_stock[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                            | eroded_target_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                        )
                        & fp_vert[:, :, None]
                    ) | (fixture_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1] & fp_xy[:, :, None])
                else:
                    collide_3d = (
                        current_stock[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                        | target_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                        | fixture_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1]
                    ) & fp_xy[:, :, None]

                if np.any(collide_3d) and seg.line_number not in seen_rapid_lines:
                    seen_rapid_lines.add(seg.line_number)
                    rapid_collision_count += 1
                    hit_coords = np.argwhere(collide_3d)
                    hx = float(xs[ix0 + int(hit_coords[:, 0].mean())])
                    hy = float(ys[iy0 + int(hit_coords[:, 1].mean())])
                    hz = float(zs[iz_col0 + int(hit_coords[:, 2].mean())])
                    issues.append(
                        VerificationIssue(
                            code=VerificationErrorCode.RAPID_COLLISION,
                            severity="error",
                            message=(
                                f"G00 rapid collision with stock/part/fixture at "
                                f"X={hx:.2f}, Y={hy:.2f}, Z={hz:.2f}"
                            ),
                            setup_id=setup_id,
                            line_number=seg.line_number,
                            gcode_line=seg.gcode_line,
                            position=(round(hx, 3), round(hy, 3), round(hz, 3)),
                            measured_value=float(len(hit_coords)) * voxel_vol,
                            limit_value=0.0,
                            unit="mm^3",
                        )
                    )
                continue

            # Cutting move: check fixture, check gouge, measure engagement BEFORE subtraction, then subtract
            fix_hit = fixture_mask[ix0:ix1, iy0:iy1, iz_col0:iz_col1] & fp_xy[:, :, None]
            if np.any(fix_hit) and seg.line_number not in seen_fixture_lines:
                seen_fixture_lines.add(seg.line_number)
                fixture_collision_count += 1
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.FIXTURE_COLLISION,
                        severity="error",
                        message=f"Cutting move intersects vise/fixture zone at Z={z_bot:.2f}",
                        setup_id=setup_id,
                        line_number=seg.line_number,
                        gcode_line=seg.gcode_line,
                        position=(round(x1, 3), round(y1, 3), round(z1, 3)),
                        measured_value=round(z_bot, 3),
                        limit_value=round(grid.fixture_keepout_max_z, 3),
                        unit="mm",
                    )
                )

            if iz_cut1 > iz_cut0:
                _, cut_3d, gouge_3d = _compute_3d_tool_masks(
                    xs[ix0:ix1],
                    ys[iy0:iy1],
                    zs[iz_cut0:iz_cut1],
                    x0,
                    y0,
                    z0,
                    x1,
                    y1,
                    z1,
                    radius,
                    eff_type,
                    base_tool,
                )
                gouge_hit = target_mask[ix0:ix1, iy0:iy1, iz_cut0:iz_cut1] & gouge_3d
                if np.any(gouge_hit):
                    gouged_mask[ix0:ix1, iy0:iy1, iz_cut0:iz_cut1] |= gouge_hit
                    if seg.line_number not in seen_gouge_lines:
                        seen_gouge_lines.add(seg.line_number)
                        g_coords = np.argwhere(gouge_hit)
                        gx = float(xs[ix0 + int(g_coords[:, 0].mean())])
                        gy = float(ys[iy0 + int(g_coords[:, 1].mean())])
                        gz = float(zs[iz_cut0 + int(g_coords[:, 2].mean())])
                        g_vol = float(len(g_coords)) * voxel_vol
                        issues.append(
                            VerificationIssue(
                                code=VerificationErrorCode.PART_GOUGE,
                                severity="error",
                                message=(
                                    f"Cutting move gouges finished part ({g_vol:.1f} mm³) near "
                                    f"X={gx:.2f}, Y={gy:.2f}, Z={gz:.2f}"
                                ),
                                setup_id=setup_id,
                                line_number=seg.line_number,
                                gcode_line=seg.gcode_line,
                                position=(round(gx, 3), round(gy, 3), round(gz, 3)),
                                measured_value=round(g_vol, 3),
                                limit_value=0.0,
                                unit="mm^3",
                            )
                        )

                stock_sub = current_stock[ix0:ix1, iy0:iy1, iz_cut0:iz_cut1]
                removed_3d = stock_sub & cut_3d
                n_rem = int(removed_3d.sum())

                if n_rem > 0:
                    line_removed_voxels += n_rem
                    col_z_counts = removed_3d.sum(axis=2)
                    engaged_xy = col_z_counts > 0
                    engaged_area = float(engaged_xy.sum()) * (res * res)
                    line_engaged_area = max(line_engaged_area, engaged_area)
                    ap_sub = float(np.percentile(col_z_counts[engaged_xy], 90)) * res
                    line_ap_vals.append(ap_sub)

                    if l_xy <= 1e-3 and dz_seg < -1e-6:
                        line_is_plunge = True
                        line_ae_vals.append(min(float(tool.diameter_mm), 2.0 * math.sqrt(engaged_area / math.pi)))
                    elif l_xy > 1e-3:
                        hi_e, hj_e = np.nonzero(engaged_xy)
                        ex = xs[ix0 + hi_e]
                        ey = ys[iy0 + hj_e]
                        ux, uy = (x1 - x0) / l_xy, (y1 - y0) / l_xy
                        s_proj = (ex - x0) * ux + (ey - y0) * uy
                        d_proj = (ex - x0) * (-uy) + (ey - y0) * ux
                        d_span = min(float(tool.diameter_mm), float(d_proj.max() - d_proj.min()) + res)
                        s_span = float(s_proj.max() - s_proj.min()) + res
                        l_eff = max(res, min(l_xy, s_span))
                        ae_vol = engaged_area / l_eff
                        ae_sub = min(float(tool.diameter_mm), d_span, max(res * 0.25, ae_vol))
                        line_ae_vals.append(ae_sub)

                    # Subtract swept tool footprint from live voxel stock
                    stock_sub &= ~cut_3d

        if line_removed_voxels > 0:
            eff_feed = seg.feed if seg.feed > 1e-6 else 300.0
            if seg.feed_mode == "G95" and seg.rpm > 0:
                eff_feed = seg.feed * seg.rpm
            ap_eff = max(line_ap_vals) if line_ap_vals else 0.0
            ae_eff = max(line_ae_vals) if line_ae_vals else 0.0
            engagements.append(
                CutEngagement(
                    line_number=seg.line_number,
                    gcode_line=seg.gcode_line,
                    setup_id=setup_id,
                    t_sec=t_sec,
                    x=seg.x1,
                    y=seg.y1,
                    z=seg.z1,
                    operation=seg.operation,
                    tool_id=tool.tool_id,
                    tool_diameter_mm=float(tool.diameter_mm),
                    flute_count=int(tool.flute_count),
                    stickout_mm=stickout,
                    youngs_modulus_gpa=float(tool.youngs_modulus_gpa),
                    spindle_rpm=seg.rpm,
                    feed_mm_min=eff_feed,
                    axial_doc_mm=ap_eff,
                    radial_woc_mm=ae_eff,
                    engaged_area_mm2=line_engaged_area,
                    is_plunge_or_drill=line_is_plunge or seg.move_type == "drill_plunge",
                    is_finishing=seg.is_finishing,
                )
            )
        elif seg.rpm > 0:
            # Record zero-engagement RPM entry so RPM_EXCEEDED is still checked
            engagements.append(
                CutEngagement(
                    line_number=seg.line_number,
                    gcode_line=seg.gcode_line,
                    setup_id=setup_id,
                    t_sec=t_sec,
                    x=seg.x1,
                    y=seg.y1,
                    z=seg.z1,
                    operation=seg.operation,
                    tool_id=tool.tool_id,
                    tool_diameter_mm=float(tool.diameter_mm),
                    flute_count=int(tool.flute_count),
                    stickout_mm=stickout,
                    youngs_modulus_gpa=float(tool.youngs_modulus_gpa),
                    spindle_rpm=seg.rpm,
                    feed_mm_min=0.0,
                    axial_doc_mm=0.0,
                    radial_woc_mm=0.0,
                    engaged_area_mm2=0.0,
                )
            )

    return rapid_collision_count, fixture_collision_count, t_sec, issues, engagements


def _summarize_voxel_state(
    *,
    grid: VoxelGridSpec,
    initial_stock: np.ndarray,
    current_stock: np.ndarray,
    target_mask: np.ndarray,
    removable_mask: np.ndarray,
    gouged_mask: np.ndarray,
    rapid_collision_count: int,
    fixture_collision_count: int,
    t_sec: float,
    issues: list[VerificationIssue],
    engagements: list[CutEngagement],
    setup_id: str,
    setup_axis: str,
    completeness_threshold_pct: float,
    target_body: BodyFeatures | None,
    t_start: float,
    check_cavities: bool = True,
    canon_part_dims: tuple[float, float, float] | None = None,
    setup_rot: np.ndarray | None = None,
) -> VoxelSimulationResult:
    """Compute honest ground-truth stock removal, volume metrics, and cavity checks."""
    res = grid.resolution_mm
    voxel_vol = res ** 3
    all_issues = list(issues)

    total_stock_vox = int(initial_stock.sum())
    removed_stock_vox = int((initial_stock & (~current_stock)).sum())
    stock_removed_pct = (100.0 * removed_stock_vox / total_stock_vox) if total_stock_vox > 0 else 100.0

    expected_rem_vox = int(removable_mask.sum())
    removed_rem_vox = int((removable_mask & (~current_stock)).sum())
    excess_vox = int((removable_mask & current_stock).sum())
    completeness_pct = (100.0 * removed_rem_vox / expected_rem_vox) if expected_rem_vox > 0 else 100.0

    if completeness_pct < completeness_threshold_pct:
        all_issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="error",
                message=(
                    f"Stock removal completeness {completeness_pct:.2f}% is below "
                    f"{completeness_threshold_pct:.1f}% threshold ({excess_vox} removable voxels unmachined)"
                ),
                setup_id=setup_id,
                measured_value=round(completeness_pct, 2),
                limit_value=round(completeness_threshold_pct, 1),
                unit="%",
            )
        )

    if check_cavities:
        cavity_issues = _check_cavity_clearance(
            grid,
            target_mask,
            removable_mask,
            current_stock,
            body=target_body,
            setup_axis=setup_axis,
            canon_part_dims=canon_part_dims,
            setup_rot=setup_rot,
        )
        for c_iss in cavity_issues:
            c_iss.setup_id = setup_id
            all_issues.append(c_iss)

    gouge_voxels = int(gouged_mask.sum())
    elapsed = time.perf_counter() - t_start

    return VoxelSimulationResult(
        resolution_mm=res,
        stock_removed_pct=round(stock_removed_pct, 2),
        target_completeness_pct=round(completeness_pct, 2),
        gouge_voxel_count=gouge_voxels,
        excess_voxel_count=excess_vox,
        fixture_collision_count=fixture_collision_count,
        rapid_collision_count=rapid_collision_count,
        expected_removable_volume_mm3=round(expected_rem_vox * voxel_vol, 2),
        removed_volume_mm3=round(removed_rem_vox * voxel_vol, 2),
        gouge_volume_mm3=round(gouge_voxels * voxel_vol, 2),
        estimated_cycle_time_sec=round(t_sec, 2),
        issues=all_issues,
        engagements=engagements,
        elapsed_sec=round(elapsed, 4),
    )


def simulate_3axis_voxel(
    program: ParsedGCodeProgram,
    body_or_step_path: BodyFeatures | str | Path,
    *,
    body: BodyFeatures | None = None,
    body_name: str | None = None,
    setup_id: str = "OP10_TOP",
    setup_axis: str = "+Z",
    setup_rotation_euler_deg: tuple[float, float, float] | None = None,
    resolution_mm: float = 0.5,
    tool_catalog: dict[int, ToolSpec] | None = None,
) -> VoxelSimulationResult:
    """Run independent 3D voxel simulation over parsed G-code against STEP/STL geometry."""
    t_start = time.perf_counter()

    target_body = body or (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)
    eff_name = body_name or (target_body.name if target_body is not None else None)
    eff_axis, rot_mat = resolve_setup_rotation(setup_axis, setup_rotation_euler_deg)

    # Load canonical dims when side/flipped setup needs canonical-to-setup cavity projection
    canon_tris, canon_dims = load_triangles_canonical_mcs(
        body_or_step_path,
        body=target_body,
        body_name=eff_name,
        setup_axis="+Z",
    )
    if eff_axis == "+Z":
        tris, part_dims = canon_tris, canon_dims
    else:
        dx_s, dy_s, dz_s = setup_part_dims(canon_dims, rot_mat)
        c_part = np.array([0.0, 0.0, -0.5 * canon_dims[2]], dtype=np.float64)
        tris = np.einsum("ij,nkj->nki", rot_mat, canon_tris - c_part) - np.array([0.0, 0.0, 0.5 * dz_s], dtype=np.float64)
        part_dims = (dx_s, dy_s, dz_s)

    grid, masks = voxelize_mesh_to_mcs_masks(
        tris,
        part_dims,
        requested_resolution_mm=resolution_mm,
    )

    current_stock = masks["stock_mask"].copy()
    target_mask = masks["target_mask"]
    eroded_target_mask = masks["eroded_target_mask"]
    fixture_mask = masks["fixture_mask"]
    removable_mask = masks["removable_mask"]
    gouged_mask = np.zeros_like(target_mask, dtype=bool)
    catalog = tool_catalog if tool_catalog is not None else load_tool_catalog()

    rapid_cnt, fix_cnt, t_sec, issues, engagements = _run_voxel_program_on_grid(
        program,
        grid,
        current_stock,
        target_mask,
        eroded_target_mask,
        fixture_mask,
        gouged_mask,
        setup_id=setup_id,
        tool_catalog=catalog,
    )

    return _summarize_voxel_state(
        grid=grid,
        initial_stock=masks["stock_mask"],
        current_stock=current_stock,
        target_mask=target_mask,
        removable_mask=removable_mask,
        gouged_mask=gouged_mask,
        rapid_collision_count=rapid_cnt,
        fixture_collision_count=fix_cnt,
        t_sec=t_sec,
        issues=issues,
        engagements=engagements,
        setup_id=setup_id,
        setup_axis=eff_axis,
        completeness_threshold_pct=90.0,
        target_body=target_body,
        t_start=t_start,
        canon_part_dims=canon_dims,
        setup_rot=rot_mat,
    )


def _normalize_multisetup_inputs(
    setups: Sequence[MultisetupInput | dict[str, Any] | tuple[Any, ...]],
) -> list[MultisetupInput]:
    """Normalize flexible setup descriptors into `MultisetupInput` instances."""
    out: list[MultisetupInput] = []
    for idx, item in enumerate(setups):
        if isinstance(item, MultisetupInput):
            out.append(item)
        elif isinstance(item, dict):
            out.append(
                MultisetupInput(
                    setup_id=str(item.get("setup_id") or f"OP{(idx + 1) * 10}"),
                    orientation_axis=str(item.get("orientation_axis") or "+Z"),
                    program=item["program"],
                    setup_rotation_euler_deg=item.get("setup_rotation_euler_deg"),
                )
            )
        elif isinstance(item, tuple):
            if len(item) == 3:
                out.append(MultisetupInput(setup_id=str(item[0]), orientation_axis=str(item[1]), program=item[2]))
            elif len(item) >= 4:
                out.append(
                    MultisetupInput(
                        setup_id=str(item[0]),
                        orientation_axis=str(item[1]),
                        program=item[2],
                        setup_rotation_euler_deg=item[3],
                    )
                )
            else:
                raise ValueError(f"Unsupported setup tuple length {len(item)} at index {idx}")
        else:
            raise TypeError(f"Unsupported setup input type {type(item).__name__} at index {idx}")
    return out


def simulate_multisetup_voxel(
    body_or_step_path: BodyFeatures | str | Path,
    setups: Sequence[MultisetupInput | dict[str, Any] | tuple[Any, ...]],
    tool_catalog: dict[int, ToolSpec] | None = None,
    *,
    body: BodyFeatures | None = None,
    body_name: str | None = None,
    resolution_mm: float = 0.5,
    completeness_threshold_pct: float = 92.0,
) -> ChainedMultisetupSimulationResult:
    """Generalized chained multi-face 3D voxel simulation across arbitrary orthogonal setups.

    Initializes canonical `+Z` stock and target voxel masks ONCE, then executes each setup
    (`+Z`, `-Z`, `+X`, `-X`, `+Y`, `-Y`, up to 4+ setups `OP10..OP40`) through an exact
    zero-copy 90°/180° orthogonal view of the live voxel grid (zero resampling blur) so every
    setup's rotated tool axis removes voxels directly in canonical `+Z` space.
    """
    t_start = time.perf_counter()
    norm_setups = _normalize_multisetup_inputs(setups)
    if not norm_setups:
        raise ValueError("simulate_multisetup_voxel requires at least one setup")

    target_body = body or (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)
    eff_name = body_name or (target_body.name if target_body is not None else None)
    catalog = tool_catalog if tool_catalog is not None else load_tool_catalog()

    # 1. Build canonical +Z billet grid & target mask ONCE
    tris_canon, canon_dims = load_triangles_canonical_mcs(
        body_or_step_path,
        body=target_body,
        body_name=eff_name,
        setup_axis="+Z",
    )
    canon_grid, canon_masks = voxelize_mesh_to_mcs_masks(
        tris_canon,
        canon_dims,
        requested_resolution_mm=resolution_mm,
    )
    dx, dy, dz = canon_dims

    initial_stock = canon_masks["stock_mask"]
    current_stock = initial_stock.copy()
    target_mask = canon_masks["target_mask"]
    eroded_target_mask = canon_masks["eroded_target_mask"]
    chained_gouged = np.zeros_like(target_mask, dtype=bool)

    resolved_axes = [resolve_setup_rotation(s.orientation_axis, s.setup_rotation_euler_deg)[0] for s in norm_setups]
    has_bottom_setup = "-Z" in resolved_axes
    if has_bottom_setup:
        full_removable_mask = initial_stock & (~target_mask)
    else:
        full_removable_mask = (
            initial_stock & (~target_mask) & (canon_grid.zs[None, None, :] >= -dz - 1e-6)
        )

    canon_arrays = {
        "stock": current_stock,
        "target": target_mask,
        "eroded": eroded_target_mask,
        "gouged": chained_gouged,
        "initial": initial_stock,
        "full_rem": full_removable_mask,
    }

    setup_results: list[VoxelSimulationResult] = []
    setup_ids: list[str] = []
    setup_axes: list[str] = []
    all_engagements: list[CutEngagement] = []
    total_rapid = 0
    total_fix = 0
    total_t = 0.0
    carrier_cleared_for_side = False

    n_setups = len(norm_setups)
    for idx, setup_in in enumerate(norm_setups):
        axis, rot_mat = resolve_setup_rotation(setup_in.orientation_axis, setup_in.setup_rotation_euler_deg)
        setup_ids.append(setup_in.setup_id)
        setup_axes.append(axis)

        # If transitioning to a side setup (±X/±Y) without a -Z bottom-facing setup, clear the
        # unmachined OP10 bottom vise-carrier tab (already excluded from full_removable_mask)
        # so re-clamping sideways does not collide with the vise-grip carrier tab.
        if axis in ("+X", "-X", "+Y", "-Y") and not has_bottom_setup and not carrier_cleared_for_side:
            current_stock[:, :, canon_grid.zs < -dz - 1e-6] = False
            carrier_cleared_for_side = True

        setup_grid, views, setup_fixture, _ = _build_setup_grid_view(
            canon_grid,
            canon_arrays,
            axis,
            setup_in.setup_rotation_euler_deg,
        )
        setup_gouged = np.zeros_like(views["target"], dtype=bool)
        s_rapid, s_fix, s_t, s_issues, s_eng = _run_voxel_program_on_grid(
            setup_in.program,
            setup_grid,
            views["stock"],
            views["target"],
            views["eroded"],
            setup_fixture,
            setup_gouged,
            setup_id=setup_in.setup_id,
            tool_catalog=catalog,
        )
        # Accumulate per-setup gouges directly back into canonical chained_gouged via zero-copy view
        views["gouged"] |= setup_gouged

        total_rapid += s_rapid
        total_fix += s_fix
        total_t += s_t
        all_engagements.extend(s_eng)

        is_last = idx == (n_setups - 1)
        if not is_last:
            # Per-setup completeness over stock accessible from this setup's +Z_setup direction
            target_above = np.cumsum(views["target"][:, :, ::-1], axis=2)[:, :, ::-1] > 0
            setup_accessible_rem = views["full_rem"] & (~target_above)
            s_res = _summarize_voxel_state(
                grid=setup_grid,
                initial_stock=views["initial"],
                current_stock=views["stock"],
                target_mask=views["target"],
                removable_mask=setup_accessible_rem,
                gouged_mask=setup_gouged,
                rapid_collision_count=s_rapid,
                fixture_collision_count=s_fix,
                t_sec=s_t,
                issues=s_issues,
                engagements=s_eng,
                setup_id=setup_in.setup_id,
                setup_axis=axis,
                completeness_threshold_pct=90.0,
                target_body=target_body,
                t_start=t_start,
                check_cavities=True,
                canon_part_dims=canon_dims,
                setup_rot=rot_mat,
            )
        else:
            final_thresh = completeness_threshold_pct if n_setups > 1 else min(completeness_threshold_pct, 90.0)
            s_res = _summarize_voxel_state(
                grid=setup_grid,
                initial_stock=views["initial"],
                current_stock=views["stock"],
                target_mask=views["target"],
                removable_mask=views["full_rem"],
                gouged_mask=setup_gouged,
                rapid_collision_count=s_rapid,
                fixture_collision_count=s_fix,
                t_sec=s_t,
                issues=s_issues,
                engagements=s_eng,
                setup_id=setup_in.setup_id,
                setup_axis=axis,
                completeness_threshold_pct=final_thresh,
                target_body=target_body,
                t_start=t_start,
                check_cavities=True,
                canon_part_dims=canon_dims,
                setup_rot=rot_mat,
            )
        setup_results.append(s_res)

    # 2. Final combined cavity verification across all earlier setup faces on the finished stock
    final_extra_cavities: list[VerificationIssue] = []
    seen_axes = {setup_axes[-1]}
    for idx in range(n_setups - 1):
        axis = setup_axes[idx]
        if axis in seen_axes:
            continue
        seen_axes.add(axis)
        s_in = norm_setups[idx]
        setup_grid, views, _, rot_mat = _build_setup_grid_view(
            canon_grid,
            canon_arrays,
            axis,
            s_in.setup_rotation_euler_deg,
        )
        cav_issues = _check_cavity_clearance(
            setup_grid,
            views["target"],
            views["full_rem"],
            views["stock"],
            body=target_body,
            setup_axis=axis,
            canon_part_dims=canon_dims,
            setup_rot=rot_mat,
        )
        for c_iss in cav_issues:
            c_iss.setup_id = s_in.setup_id
            final_extra_cavities.append(c_iss)

    last_res = setup_results[-1]
    chained_issues: list[VerificationIssue] = list(last_res.issues)
    for prev_res in setup_results[:-1]:
        chained_issues.extend(
            iss
            for iss in prev_res.issues
            if iss.severity == "error" and iss.code != VerificationErrorCode.INCOMPLETE_MACHINING
        )
    chained_issues.extend(final_extra_cavities)

    res_val = canon_grid.resolution_mm
    voxel_vol = res_val ** 3
    chained_gouge_vox = int(chained_gouged.sum())
    elapsed = time.perf_counter() - t_start

    return ChainedMultisetupSimulationResult(
        resolution_mm=res_val,
        stock_removed_pct=last_res.stock_removed_pct,
        target_completeness_pct=last_res.target_completeness_pct,
        gouge_voxel_count=chained_gouge_vox,
        excess_voxel_count=last_res.excess_voxel_count,
        fixture_collision_count=total_fix,
        rapid_collision_count=total_rapid,
        expected_removable_volume_mm3=last_res.expected_removable_volume_mm3,
        removed_volume_mm3=last_res.removed_volume_mm3,
        gouge_volume_mm3=round(chained_gouge_vox * voxel_vol, 2),
        estimated_cycle_time_sec=round(total_t, 2),
        issues=chained_issues,
        engagements=all_engagements,
        elapsed_sec=round(elapsed, 4),
        setup_ids=setup_ids,
        setup_axes=setup_axes,
        setup_results=setup_results,
    )


def simulate_2setup_flip_voxel(
    op10_program: ParsedGCodeProgram,
    op20_program: ParsedGCodeProgram,
    body_or_step_path: BodyFeatures | str | Path,
    *,
    body: BodyFeatures | None = None,
    body_name: str | None = None,
    op10_setup_id: str = "OP10_TOP",
    op20_setup_id: str = "OP20_BOTTOM",
    resolution_mm: float = 0.5,
    tool_catalog: dict[int, ToolSpec] | None = None,
) -> Chained2SetupSimulationResult:
    """True chained 2-setup simulation: OP10 on raw billet -> 180° X-flip -> OP20 on flipped stock.

    Backwards-compatible wrapper over `simulate_multisetup_voxel` returning
    `Chained2SetupSimulationResult` with `op10_result` and `op20_result`.
    """
    multi = simulate_multisetup_voxel(
        body_or_step_path,
        [
            MultisetupInput(setup_id=op10_setup_id, orientation_axis="+Z", program=op10_program),
            MultisetupInput(setup_id=op20_setup_id, orientation_axis="-Z", program=op20_program),
        ],
        tool_catalog=tool_catalog,
        body=body,
        body_name=body_name,
        resolution_mm=resolution_mm,
        completeness_threshold_pct=92.0,
    )
    return Chained2SetupSimulationResult(
        resolution_mm=multi.resolution_mm,
        stock_removed_pct=multi.stock_removed_pct,
        target_completeness_pct=multi.target_completeness_pct,
        gouge_voxel_count=multi.gouge_voxel_count,
        excess_voxel_count=multi.excess_voxel_count,
        fixture_collision_count=multi.fixture_collision_count,
        rapid_collision_count=multi.rapid_collision_count,
        expected_removable_volume_mm3=multi.expected_removable_volume_mm3,
        removed_volume_mm3=multi.removed_volume_mm3,
        gouge_volume_mm3=multi.gouge_volume_mm3,
        estimated_cycle_time_sec=multi.estimated_cycle_time_sec,
        issues=multi.issues,
        engagements=multi.engagements,
        elapsed_sec=multi.elapsed_sec,
        setup_ids=multi.setup_ids,
        setup_axes=multi.setup_axes,
        setup_results=multi.setup_results,
        op10_result=multi.setup_results[0] if len(multi.setup_results) >= 1 else None,
        op20_result=multi.setup_results[1] if len(multi.setup_results) >= 2 else None,
    )
