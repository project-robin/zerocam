"""Module A — Deterministic Multi-Body STEP B-Rep Analyzer via OpenCASCADE XCAF (OCP)."""

from __future__ import annotations

import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp, BRepGProp_Face
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GCPnts import GCPnts_AbscissaPoint
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.gp import gp_Ax3, gp_Dir, gp_Lin, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.Interface import Interface_Static
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_AttributeIterator, TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape, TopoDS_Wire
from OCP.TopTools import (
    TopTools_HSequenceOfShape,
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from shapely.geometry import MultiPoint, MultiPolygon, Polygon
from shapely.geometry.polygon import orient as orient_polygon
from shapely.ops import unary_union

from zerocam.cad.renderer import ensure_mesh, render_body_artifacts
from zerocam.cad.thread_detector import detect_threaded_features
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    BoundingBox,
    CylindricalFaceInfo,
    HoleFeature,
    OrientedBoundingBox,
    PlanarFaceInfo,
    PocketFeature,
    Point2D,
    SheetMetalInfo,
    ThreadedHoleFeature,
    UndercutFeature,
    Vector3,
)

_CARDINAL_AXES: dict[str, tuple[float, float, float]] = {
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
}


@dataclass
class _FaceRecord:
    face_index: int
    face: TopoDS_Face
    surf_type: Any
    surf_name: str
    area_mm2: float
    center: Vector3
    normal: Vector3
    bbox: BoundingBox
    # Axisymmetric properties (Cylinder, Cone, Torus, SurfaceOfRevolution, Sphere)
    axis_origin: Vector3 | None = None
    axis_direction: Vector3 | None = None
    radius_mm: float = 0.0
    minor_radius_mm: float = 0.0
    semi_angle_deg: float = 0.0
    is_concave: bool = False
    angular_span_deg: float = 0.0
    theta_mid_rad: float = 0.0
    t_min: float = 0.0
    t_max: float = 0.0


@dataclass
class _HoleSegment:
    face_indices: list[int]
    axis_origin: np.ndarray
    axis_unit: np.ndarray
    radius_mm: float
    s_min: float
    s_max: float
    angular_span_deg: float


# ---------------------------------------------------------------------------
# Basic Vector & B-Rep Helpers
# ---------------------------------------------------------------------------


def _clean_zero(val: float, tol: float = 1e-9) -> float:
    return 0.0 if abs(val) < tol else float(val)


def _round_vec3(v: np.ndarray | tuple[float, float, float], ndigits: int = 6) -> Vector3:
    return (
        _clean_zero(round(float(v[0]), ndigits)),
        _clean_zero(round(float(v[1]), ndigits)),
        _clean_zero(round(float(v[2]), ndigits)),
    )


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return v / n


def _canonical_unit_dir(d: np.ndarray) -> np.ndarray:
    u = _normalize(d)
    idx = int(np.argmax(np.abs(u)))
    if u[idx] < 0.0:
        u = -u
    return u


def _orthonormal_basis_for_dir(axis_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = _normalize(axis_dir)
    ref = np.array([1.0, 0.0, 0.0], dtype=float) if abs(w[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=float)
    u = _normalize(np.cross(w, ref))
    v = _normalize(np.cross(w, u))
    return u, v


def _point_to_line_dist(pt: np.ndarray, line_pt: np.ndarray, line_dir: np.ndarray) -> float:
    d = _normalize(line_dir)
    diff = pt - line_pt
    perp = diff - np.dot(diff, d) * d
    return float(np.linalg.norm(perp))


def _lines_coaxial(
    p1: np.ndarray,
    d1: np.ndarray,
    p2: np.ndarray,
    d2: np.ndarray,
    cos_tol: float = 0.998,
    dist_tol: float = 0.08,
) -> bool:
    u1 = _normalize(d1)
    u2 = _normalize(d2)
    if abs(float(np.dot(u1, u2))) < cos_tol:
        return False
    return _point_to_line_dist(p2, p1, u1) <= dist_tol


def _safe_slug(name: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_")
    return slug if slug else f"body_{fallback_idx}"


def _trsf_to_matrix4(trsf: gp_Trsf) -> list[list[float]]:
    mat: list[list[float]] = []
    for r in range(1, 4):
        row = [round(float(trsf.Value(r, c)), 8) for c in range(1, 5)]
        mat.append(row)
    mat.append([0.0, 0.0, 0.0, 1.0])
    return mat


def _compute_bbox(shape: TopoDS_Shape) -> BoundingBox:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return BoundingBox(
        x_min=_clean_zero(round(xmin, 6)),
        x_max=_clean_zero(round(xmax, 6)),
        y_min=_clean_zero(round(ymin, 6)),
        y_max=_clean_zero(round(ymax, 6)),
        z_min=_clean_zero(round(zmin, 6)),
        z_max=_clean_zero(round(zmax, 6)),
    )


def _orientation_label(normal: Vector3, cos_tol: float = 0.9958) -> str:
    nx, ny, nz = normal
    for label, axis in _CARDINAL_AXES.items():
        if nx * axis[0] + ny * axis[1] + nz * axis[2] >= cos_tol:
            return label
    return "other"


def _tilt_from_cardinal_deg(axis_dir: np.ndarray | Vector3) -> float:
    u = _normalize(np.array(axis_dir, dtype=float))
    max_dot = min(1.0, max(abs(float(u[0])), abs(float(u[1])), abs(float(u[2]))))
    return round(math.degrees(math.acos(max_dot)), 2)


# ---------------------------------------------------------------------------
# XCAF STEP Loader
# ---------------------------------------------------------------------------


def _get_label_name(label: TDF_Label) -> str:
    if label.IsNull():
        return ""
    it = TDF_AttributeIterator(label)
    while it.More():
        attr = it.Value()
        if isinstance(attr, TDataStd_Name):
            return attr.Get().ToExtString().strip()
        it.Next()
    return ""


def _collect_solids_from_shape(
    shape: TopoDS_Shape,
    base_name: str,
    loc: TopLoc_Location,
    out: list[tuple[str, TopoDS_Shape, list[list[float]]]],
) -> None:
    mat = _trsf_to_matrix4(loc.Transformation())
    solids: list[TopoDS_Shape] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()

    if solids:
        for idx, solid in enumerate(solids):
            name = base_name if len(solids) == 1 else f"{base_name}_solid_{idx + 1}"
            out.append((name, solid, mat))
        return

    # Fallback: shell-only geometry
    shell_exp = TopExp_Explorer(shape, TopAbs_SHELL)
    shells: list[TopoDS_Shape] = []
    while shell_exp.More():
        shells.append(TopoDS.Shell_s(shell_exp.Current()))
        shell_exp.Next()
    for idx, shell in enumerate(shells):
        name = base_name if len(shells) == 1 else f"{base_name}_shell_{idx + 1}"
        out.append((name, shell, mat))


def _load_xcaf_solids(
    step_path: Path,
) -> tuple[str, list[tuple[str, TopoDS_Shape, list[list[float]]]], list[str]]:
    warnings: list[str] = []
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(True)
    reader.SetPropsMode(True)

    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file {step_path}: status={status}")

    transferred = reader.Transfer(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    extracted: list[tuple[str, TopoDS_Shape, list[list[float]]]] = []
    assembly_name = step_path.stem

    if transferred:
        free_shapes = TDF_LabelSequence()
        shape_tool.GetFreeShapes(free_shapes)
        if free_shapes.Length() == 1:
            top_name = _get_label_name(free_shapes.Value(1))
            if top_name:
                assembly_name = top_name

        def _walk_label(label: TDF_Label, parent_loc: TopLoc_Location, inherited_name: str) -> None:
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
                    comp_name = _get_label_name(comp) or _get_label_name(ref) or inherited_name
                    _walk_label(ref, combined_loc, comp_name)
                return

            lbl_name = _get_label_name(label) or inherited_name or step_path.stem
            raw_shape = shape_tool.GetShape_s(label)
            if raw_shape.IsNull():
                return
            placed = raw_shape.Moved(parent_loc) if not parent_loc.IsIdentity() else raw_shape

            # Check whether XCAF attaches distinct subshape names to solids inside a compound
            sub_labels = TDF_LabelSequence()
            shape_tool.GetSubShapes_s(label, sub_labels)
            if sub_labels.Length() > 0:
                solids_in_raw: list[TopoDS_Shape] = []
                exp = TopExp_Explorer(placed, TopAbs_SOLID)
                while exp.More():
                    solids_in_raw.append(TopoDS.Solid_s(exp.Current()))
                    exp.Next()
                if len(solids_in_raw) > 1:
                    sub_named = 0
                    for j in range(1, sub_labels.Length() + 1):
                        sub_lbl = sub_labels.Value(j)
                        sub_sh = shape_tool.GetShape_s(sub_lbl)
                        if not sub_sh.IsNull() and sub_sh.ShapeType() == TopAbs_SOLID:
                            sname = _get_label_name(sub_lbl) or f"{lbl_name}_{j}"
                            placed_sub = sub_sh.Moved(parent_loc) if not parent_loc.IsIdentity() else sub_sh
                            _collect_solids_from_shape(placed_sub, sname, parent_loc, extracted)
                            sub_named += 1
                    if sub_named == len(solids_in_raw):
                        return

            _collect_solids_from_shape(placed, lbl_name, parent_loc, extracted)

        for i in range(1, free_shapes.Length() + 1):
            root_lbl = free_shapes.Value(i)
            _walk_label(root_lbl, TopLoc_Location(), _get_label_name(root_lbl) or step_path.stem)

    # Fallback ONLY if XCAF yields 0 shapes
    if not extracted:
        warnings.append("XCAF yielded 0 shapes; falling back to STEPControl_Reader.")
        fb_reader = STEPControl_Reader()
        fb_status = fb_reader.ReadFile(str(step_path))
        if fb_status != IFSelect_RetDone:
            raise RuntimeError(f"STEPControl_Reader fallback failed for {step_path}: {fb_status}")
        fb_reader.TransferRoots()
        one_shape = fb_reader.OneShape()
        _collect_solids_from_shape(one_shape, step_path.stem, TopLoc_Location(), extracted)

    return assembly_name, extracted, warnings


# ---------------------------------------------------------------------------
# OBB & Face Extraction
# ---------------------------------------------------------------------------


def _sample_shape_points(shape: TopoDS_Shape, span_mm: float) -> np.ndarray:
    ensure_mesh(shape, shape_span_mm=span_mm)
    pts_list: list[np.ndarray] = []

    vexp = TopExp_Explorer(shape, TopAbs_VERTEX)
    verts: list[tuple[float, float, float]] = []
    while vexp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
        verts.append((p.X(), p.Y(), p.Z()))
        vexp.Next()
    if verts:
        pts_list.append(np.asarray(verts, dtype=float))

    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    for i in range(1, fmap.Extent() + 1):
        face = TopoDS.Face_s(fmap.FindKey(i))
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbNodes() == 0:
            continue
        trsf = loc.Transformation()
        has_trsf = not loc.IsIdentity()
        arr = np.empty((tri.NbNodes(), 3), dtype=float)
        for ni in range(1, tri.NbNodes() + 1):
            p = tri.Node(ni)
            if has_trsf:
                p = p.Transformed(trsf)
            arr[ni - 1] = (p.X(), p.Y(), p.Z())
        pts_list.append(arr)

    if not pts_list:
        return np.zeros((0, 3), dtype=float)
    pts = np.vstack(pts_list)
    # Deduplicate roughly to speed up rotating calipers
    if len(pts) > 4000:
        step = max(1, len(pts) // 4000)
        pts = pts[::step]
    return pts


def _obb_for_primary_axis(pts: np.ndarray, axis_w: np.ndarray) -> tuple[float, Vector3, Vector3, list[Vector3]]:
    w = _normalize(axis_w)
    u0, v0 = _orthonormal_basis_for_dir(w)
    p_u = pts @ u0
    p_v = pts @ v0
    p_w = pts @ w

    w_min, w_max = float(p_w.min()), float(p_w.max())
    dw = max(0.0, w_max - w_min)

    pts2d = np.column_stack([p_u, p_v])
    if len(pts2d) >= 3:
        mrr = MultiPoint(pts2d).minimum_rotated_rectangle
        coords = list(mrr.exterior.coords) if isinstance(mrr, Polygon) else []
        if len(coords) >= 4:
            e1 = np.array([coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]], dtype=float)
            e2 = np.array([coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]], dtype=float)
            if np.linalg.norm(e1) > 1e-9 and np.linalg.norm(e2) > 1e-9:
                e1n = e1 / np.linalg.norm(e1)
                e2n = e2 / np.linalg.norm(e2)
                u_opt = _normalize(e1n[0] * u0 + e1n[1] * v0)
                v_opt = _normalize(np.cross(w, u_opt))
                if abs(float(np.dot(v_opt, e2n[0] * u0 + e2n[1] * v0))) < 0.99:
                    v_opt = _normalize(e2n[0] * u0 + e2n[1] * v0)
                pu = pts @ u_opt
                pv = pts @ v_opt
                umin, umax = float(pu.min()), float(pu.max())
                vmin, vmax = float(pv.min()), float(pv.max())
                du = max(0.0, umax - umin)
                dv = max(0.0, vmax - vmin)
                center_3d = (
                    0.5 * (umin + umax) * u_opt
                    + 0.5 * (vmin + vmax) * v_opt
                    + 0.5 * (w_min + w_max) * w
                )
                return (
                    du * dv * dw,
                    _round_vec3(center_3d),
                    (round(du, 6), round(dv, 6), round(dw, 6)),
                    [_round_vec3(u_opt), _round_vec3(v_opt), _round_vec3(w)],
                )

    umin, umax = float(p_u.min()), float(p_u.max())
    vmin, vmax = float(p_v.min()), float(p_v.max())
    du, dv = max(0.0, umax - umin), max(0.0, vmax - vmin)
    center_3d = 0.5 * (umin + umax) * u0 + 0.5 * (vmin + vmax) * v0 + 0.5 * (w_min + w_max) * w
    return (
        du * dv * dw,
        _round_vec3(center_3d),
        (round(du, 6), round(dv, 6), round(dw, 6)),
        [_round_vec3(u0), _round_vec3(v0), _round_vec3(w)],
    )


def _compute_obb(
    raw_solid: TopoDS_Shape,
    raw_bbox: BoundingBox,
    planar_faces: list[PlanarFaceInfo],
    cyl_faces: list[CylindricalFaceInfo],
) -> OrientedBoundingBox:
    span = max(raw_bbox.dx, raw_bbox.dy, raw_bbox.dz, 10.0)
    pts = _sample_shape_points(raw_solid, span_mm=span)
    if len(pts) < 3:
        return OrientedBoundingBox(
            center=raw_bbox.center,
            extents=(raw_bbox.dx, raw_bbox.dy, raw_bbox.dz),
            axes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
        )

    candidates: list[np.ndarray] = [
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ]

    # Add top planar normals & cylinder axes
    for pf in sorted(planar_faces, key=lambda x: x.area_mm2, reverse=True)[:4]:
        candidates.append(_canonical_unit_dir(np.array(pf.normal, dtype=float)))
    for cf in sorted(cyl_faces, key=lambda x: x.area_mm2, reverse=True)[:3]:
        candidates.append(_canonical_unit_dir(np.array(cf.axis_direction, dtype=float)))

    # Add PCA principal axes
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(pts))
    eigvals, eigvecs = np.linalg.eigh(cov)
    for k in range(3):
        candidates.append(_canonical_unit_dir(eigvecs[:, k]))

    # Deduplicate candidate axes
    unique_axes: list[np.ndarray] = []
    for c in candidates:
        cn = _canonical_unit_dir(c)
        if not any(abs(float(np.dot(cn, u))) > 0.999 for u in unique_axes):
            unique_axes.append(cn)

    best_vol = float("inf")
    best_res: tuple[float, Vector3, Vector3, list[Vector3]] | None = None

    for ax in unique_axes:
        res = _obb_for_primary_axis(pts, ax)
        if res[0] < best_vol:
            best_vol = res[0]
            best_res = res

    # Keep clean axis-aligned frame if tilted OBB saves < 0.2% volume vs raw AABB
    raw_aabb_vol = raw_bbox.dx * raw_bbox.dy * raw_bbox.dz
    if best_res is not None and raw_aabb_vol <= best_vol * 1.002:
        return OrientedBoundingBox(
            center=raw_bbox.center,
            extents=(raw_bbox.dx, raw_bbox.dy, raw_bbox.dz),
            axes=[(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
        )

    assert best_res is not None
    _, center, extents, axes = best_res

    # Refine OBB axes by snapping to dominant analytical planar normals / hole axes when aligned
    axis_area_groups: list[tuple[np.ndarray, float]] = []
    for pf in planar_faces:
        n_u = _canonical_unit_dir(np.array(pf.normal, dtype=float))
        matched = False
        for gi, (gn, ga) in enumerate(axis_area_groups):
            if abs(float(np.dot(n_u, gn))) > 0.999:
                axis_area_groups[gi] = (gn, ga + pf.area_mm2)
                matched = True
                break
        if not matched:
            axis_area_groups.append((n_u, pf.area_mm2))
    axis_area_groups.sort(key=lambda item: item[1], reverse=True)

    raw_axes = [_normalize(np.array(a, dtype=float)) for a in axes]
    # Try snapping each OBB axis to the strongest matching planar normal, then re-orthogonalize
    best_snap_idx = -1
    best_snap_vec: np.ndarray | None = None
    best_snap_area = -1.0
    for gn, ga in axis_area_groups[:6]:
        for k in range(3):
            if abs(float(np.dot(raw_axes[k], gn))) >= 0.995 and ga > best_snap_area:
                best_snap_area = ga
                best_snap_idx = k
                best_snap_vec = gn if float(np.dot(raw_axes[k], gn)) >= 0.0 else -gn

    if best_snap_idx >= 0 and best_snap_vec is not None:
        refined = list(raw_axes)
        refined[best_snap_idx] = best_snap_vec
        other_idxs = [i for i in range(3) if i != best_snap_idx]
        # Snap a second orthogonal axis if planar normal exists
        second_vec: np.ndarray | None = None
        second_idx = other_idxs[0]
        second_area = -1.0
        for gn, ga in axis_area_groups[:6]:
            if abs(float(np.dot(gn, best_snap_vec))) > 0.02:
                continue
            for k in other_idxs:
                if abs(float(np.dot(raw_axes[k], gn))) >= 0.995 and ga > second_area:
                    second_area = ga
                    second_idx = k
                    second_vec = gn if float(np.dot(raw_axes[k], gn)) >= 0.0 else -gn
        if second_vec is None:
            cand_v = raw_axes[second_idx] - float(np.dot(raw_axes[second_idx], best_snap_vec)) * best_snap_vec
            second_vec = _normalize(cand_v)
        else:
            cand_v = second_vec - float(np.dot(second_vec, best_snap_vec)) * best_snap_vec
            second_vec = _normalize(cand_v)
        refined[second_idx] = second_vec
        third_idx = [i for i in range(3) if i not in (best_snap_idx, second_idx)][0]
        third_vec = _normalize(np.cross(refined[0], refined[1])) if third_idx == 2 else (
            _normalize(np.cross(refined[1], refined[2])) if third_idx == 0 else _normalize(np.cross(refined[2], refined[0]))
        )
        if float(np.dot(third_vec, raw_axes[third_idx])) < 0.0:
            third_vec = -third_vec
        refined[third_idx] = third_vec

        # Recompute tight bounds in refined orthonormal axes
        pu = pts @ refined[0]
        pv = pts @ refined[1]
        pw = pts @ refined[2]
        umin, umax = float(pu.min()), float(pu.max())
        vmin, vmax = float(pv.min()), float(pv.max())
        wmin, wmax = float(pw.min()), float(pw.max())
        du, dv, dw = max(0.0, umax - umin), max(0.0, vmax - vmin), max(0.0, wmax - wmin)
        center = _round_vec3(
            0.5 * (umin + umax) * refined[0]
            + 0.5 * (vmin + vmax) * refined[1]
            + 0.5 * (wmin + wmax) * refined[2]
        )
        extents = (round(du, 6), round(dv, 6), round(dw, 6))
        axes = [_round_vec3(refined[0]), _round_vec3(refined[1]), _round_vec3(refined[2])]

    return OrientedBoundingBox(center=center, extents=extents, axes=axes)


def _compute_cylinder_axial_and_angular_span(
    face: TopoDS_Face,
    axis_origin: np.ndarray,
    axis_unit: np.ndarray,
    u1: float,
    u2: float,
) -> tuple[float, float, float, float]:
    """Return (t_min, t_max, angular_span_deg, theta_mid_rad) on the trimmed cylinder face."""
    projs: list[float] = []
    vexp = TopExp_Explorer(face, TopAbs_VERTEX)
    while vexp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
        v = np.array([p.X(), p.Y(), p.Z()], dtype=float) - axis_origin
        projs.append(float(np.dot(v, axis_unit)))
        vexp.Next()

    if projs:
        t_min, t_max = min(projs), max(projs)
    else:
        surf = BRepAdaptor_Surface(face, True)
        v1, v2 = surf.FirstVParameter(), surf.LastVParameter()
        t_min, t_max = min(v1, v2), max(v1, v2)

    span_rad = min(2.0 * math.pi, abs(float(u2 - u1)))
    span_deg = min(360.0, math.degrees(span_rad))

    # Compute midpoint angle in a deterministic world frame orthogonal to axis_unit
    um = 0.5 * (u1 + u2)
    vm = 0.5 * (t_min + t_max)
    surf = BRepAdaptor_Surface(face, True)
    sv1, sv2 = surf.FirstVParameter(), surf.LastVParameter()
    if math.isfinite(sv1) and math.isfinite(sv2):
        vm = 0.5 * (sv1 + sv2)
    pt = surf.Value(um, vm)
    rad_vec = np.array([pt.X(), pt.Y(), pt.Z()], dtype=float) - axis_origin
    rad_vec = rad_vec - np.dot(rad_vec, axis_unit) * axis_unit
    u_ref, v_ref = _orthonormal_basis_for_dir(axis_unit)
    theta_mid = math.atan2(float(np.dot(rad_vec, v_ref)), float(np.dot(rad_vec, u_ref)))

    return t_min, t_max, span_deg, theta_mid


def _extract_faces(
    mcs_solid: TopoDS_Shape,
) -> tuple[list[PlanarFaceInfo], list[CylindricalFaceInfo], dict[str, int], list[_FaceRecord]]:
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(mcs_solid, TopAbs_FACE, face_map)

    planar_faces: list[PlanarFaceInfo] = []
    cyl_faces: list[CylindricalFaceInfo] = []
    face_counts: dict[str, int] = {}
    records: list[_FaceRecord] = []

    type_labels = {
        GeomAbs_Plane: "plane",
        GeomAbs_Cylinder: "cylinder",
        GeomAbs_Cone: "cone",
        GeomAbs_Torus: "torus",
        GeomAbs_Sphere: "sphere",
        GeomAbs_BSplineSurface: "bspline",
        GeomAbs_SurfaceOfRevolution: "revolution",
    }

    for idx in range(1, face_map.Extent() + 1):
        face_idx = idx - 1
        face = TopoDS.Face_s(face_map.FindKey(idx))
        surf = BRepAdaptor_Surface(face, True)
        stype = surf.GetType()
        sname = type_labels.get(stype, "other")
        face_counts[sname] = face_counts.get(sname, 0) + 1

        gprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, gprops)
        area = float(gprops.Mass())
        com = gprops.CentreOfMass()
        center = _round_vec3((com.X(), com.Y(), com.Z()))

        u1, u2, v1, v2 = BRepTools.UVBounds_s(face)
        um = 0.5 * (u1 + u2)
        vm = 0.5 * (v1 + v2)
        bf = BRepGProp_Face(face)
        pnt = gp_Pnt()
        nvec = gp_Vec()
        bf.Normal(um, vm, pnt, nvec)

        if nvec.Magnitude() > 1e-9:
            nvec.Normalize()
            normal_arr = np.array([nvec.X(), nvec.Y(), nvec.Z()], dtype=float)
        elif stype == GeomAbs_Plane:
            pdir = surf.Plane().Axis().Direction()
            sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
            normal_arr = sign * np.array([pdir.X(), pdir.Y(), pdir.Z()], dtype=float)
        else:
            normal_arr = np.array([0.0, 0.0, 1.0], dtype=float)

        normal = _round_vec3(normal_arr)
        fbbox = _compute_bbox(face)

        rec = _FaceRecord(
            face_index=face_idx,
            face=face,
            surf_type=stype,
            surf_name=sname,
            area_mm2=round(area, 6),
            center=center,
            normal=normal,
            bbox=fbbox,
        )

        if stype == GeomAbs_Plane:
            nz = normal[2]
            is_horiz = abs(nz) >= 0.99
            is_vert = abs(nz) <= 0.01
            planar_faces.append(
                PlanarFaceInfo(
                    face_index=face_idx,
                    normal=normal,
                    center=center,
                    area_mm2=round(area, 6),
                    z_level=round(center[2], 6) if is_horiz else None,
                    is_horizontal=is_horiz,
                    is_vertical=is_vert,
                    orientation=_orientation_label(normal),
                    outer_wire_bbox=fbbox,
                )
            )
        elif stype == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            ax = cyl.Axis()
            loc = ax.Location()
            adir = ax.Direction()
            ax_loc_np = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
            ax_dir_np = _canonical_unit_dir(np.array([adir.X(), adir.Y(), adir.Z()], dtype=float))
            rad = float(cyl.Radius())

            radial = np.array([pnt.X() - loc.X(), pnt.Y() - loc.Y(), pnt.Z() - loc.Z()], dtype=float)
            radial = radial - float(np.dot(radial, ax_dir_np)) * ax_dir_np
            if np.linalg.norm(radial) > 1e-9:
                radial = radial / np.linalg.norm(radial)
                is_concave = float(np.dot(normal_arr, radial)) < 0.0
            else:
                is_concave = face.Orientation() == TopAbs_REVERSED

            t_min, t_max, span_deg, theta_mid = _compute_cylinder_axial_and_angular_span(
                face, ax_loc_np, ax_dir_np, u1, u2
            )
            height = max(0.0, t_max - t_min)
            # Midpoint on the axis between trimmed face bounds
            mid_on_axis = ax_loc_np + 0.5 * (t_min + t_max) * ax_dir_np

            rec.axis_origin = _round_vec3(mid_on_axis)
            rec.axis_direction = _round_vec3(ax_dir_np)
            rec.radius_mm = round(rad, 6)
            rec.is_concave = is_concave
            rec.angular_span_deg = round(span_deg, 3)
            rec.theta_mid_rad = theta_mid
            rec.t_min = t_min
            rec.t_max = t_max

            cyl_faces.append(
                CylindricalFaceInfo(
                    face_index=face_idx,
                    axis_origin=rec.axis_origin,
                    axis_direction=rec.axis_direction,
                    radius_mm=round(rad, 6),
                    diameter_mm=round(2.0 * rad, 6),
                    height_mm=round(height, 6),
                    area_mm2=round(area, 6),
                    is_concave=is_concave,
                    angular_span_deg=round(span_deg, 3),
                    is_full_cylinder=span_deg >= 355.0,
                )
            )
        elif stype == GeomAbs_Cone:
            cone = surf.Cone()
            ax = cone.Axis()
            loc = ax.Location()
            adir = ax.Direction()
            ax_loc_np = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
            ax_dir_np = _canonical_unit_dir(np.array([adir.X(), adir.Y(), adir.Z()], dtype=float))
            radial = np.array([pnt.X() - loc.X(), pnt.Y() - loc.Y(), pnt.Z() - loc.Z()], dtype=float)
            radial = radial - float(np.dot(radial, ax_dir_np)) * ax_dir_np
            is_concave = float(np.dot(normal_arr, _normalize(radial))) < 0.0 if np.linalg.norm(radial) > 1e-9 else False
            t_min, t_max, span_deg, theta_mid = _compute_cylinder_axial_and_angular_span(
                face, ax_loc_np, ax_dir_np, u1, u2
            )
            rec.axis_origin = _round_vec3(ax_loc_np)
            rec.axis_direction = _round_vec3(ax_dir_np)
            rec.radius_mm = round(float(cone.RefRadius()), 6)
            rec.semi_angle_deg = round(math.degrees(abs(float(cone.SemiAngle()))), 4)
            rec.is_concave = is_concave
            rec.angular_span_deg = round(span_deg, 3)
            rec.theta_mid_rad = theta_mid
            rec.t_min = t_min
            rec.t_max = t_max
        elif stype == GeomAbs_Torus:
            tor = surf.Torus()
            ax = tor.Axis()
            loc = ax.Location()
            adir = ax.Direction()
            ax_loc_np = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
            ax_dir_np = _canonical_unit_dir(np.array([adir.X(), adir.Y(), adir.Z()], dtype=float))
            maj_r = float(tor.MajorRadius())
            min_r = float(tor.MinorRadius())
            diff = np.array([pnt.X(), pnt.Y(), pnt.Z()], dtype=float) - ax_loc_np
            rad_plane = diff - float(np.dot(diff, ax_dir_np)) * ax_dir_np
            if np.linalg.norm(rad_plane) > 1e-9:
                spine_pt = ax_loc_np + maj_r * (rad_plane / float(np.linalg.norm(rad_plane)))
                minor_vec = np.array([pnt.X(), pnt.Y(), pnt.Z()], dtype=float) - spine_pt
                if np.linalg.norm(minor_vec) > 1e-9:
                    rec.is_concave = float(np.dot(normal_arr, minor_vec / float(np.linalg.norm(minor_vec)))) < 0.0
            t_min, t_max, span_deg, theta_mid = _compute_cylinder_axial_and_angular_span(
                face, ax_loc_np, ax_dir_np, u1, u2
            )
            rec.axis_origin = _round_vec3(ax_loc_np)
            rec.axis_direction = _round_vec3(ax_dir_np)
            rec.radius_mm = round(maj_r, 6)
            rec.minor_radius_mm = round(min_r, 6)
            rec.angular_span_deg = round(span_deg, 3)
            rec.theta_mid_rad = theta_mid
            rec.t_min = t_min
            rec.t_max = t_max
        elif stype == GeomAbs_SurfaceOfRevolution:
            ax = surf.AxeOfRevolution()
            loc = ax.Location()
            adir = ax.Direction()
            rec.axis_origin = _round_vec3((loc.X(), loc.Y(), loc.Z()))
            rec.axis_direction = _round_vec3(_canonical_unit_dir(np.array([adir.X(), adir.Y(), adir.Z()])))
        elif stype == GeomAbs_Sphere:
            loc = surf.Sphere().Location()
            rec.axis_origin = _round_vec3((loc.X(), loc.Y(), loc.Z()))
            rec.radius_mm = round(float(surf.Sphere().Radius()), 6)

        records.append(rec)

    return planar_faces, cyl_faces, face_counts, records


# ---------------------------------------------------------------------------
# Wire & Polygon Extraction
# ---------------------------------------------------------------------------


# Max chord-to-arc deviation (sagitta) when polygonising curved edges. A fixed angular step
# (e.g. 11.25 deg) leaves a 1.4 mm chord error on an R320 laser contour, which gouges the part.
CONTOUR_CHORD_TOL_MM = 0.02


def _edge_sample_count(curve: Any, u0: float, u1: float, max_arc_pts: int = 48) -> int:
    """Number of samples (including both ends) so chords stay within CONTOUR_CHORD_TOL_MM."""
    ctype = curve.GetType()
    if ctype == GeomAbs_Line:
        return 2
    span = abs(u1 - u0)
    if ctype == GeomAbs_Circle:
        radius = float(curve.Circle().Radius())
        n_angle = int(math.ceil(span / (math.pi / 16.0))) + 1
        if radius > CONTOUR_CHORD_TOL_MM:
            step = 2.0 * math.acos(max(-1.0, 1.0 - CONTOUR_CHORD_TOL_MM / radius))
            n_tol = int(math.ceil(span / max(step, 1e-6))) + 1
        else:
            n_tol = n_angle
        # Keep the historical angular density for small arcs; add points only where needed.
        return min(4096, max(10, min(max_arc_pts, n_angle), n_tol))
    try:
        arc_len = float(GCPnts_AbscissaPoint.Length_s(curve))
        return max(16, min(2048, int(math.ceil(arc_len / 1.5)) + 1))
    except Exception:
        return 24


def _wire_to_polygon_2d(wire: TopoDS_Wire, face: TopoDS_Face, max_arc_pts: int = 48) -> list[Point2D]:
    pts_2d: list[Point2D] = []
    we = BRepTools_WireExplorer(wire, face)
    while we.More():
        edge = we.Current()
        if not BRep_Tool.Degenerated_s(edge):
            curve = BRepAdaptor_Curve(edge)
            u0 = curve.FirstParameter()
            u1 = curve.LastParameter()
            if math.isfinite(u0) and math.isfinite(u1) and abs(u1 - u0) > 1e-9:
                reversed_edge = edge.Orientation() == TopAbs_REVERSED
                t_start, t_end = (u1, u0) if reversed_edge else (u0, u1)
                ctype = curve.GetType()
                n_samples = _edge_sample_count(curve, u0, u1, max_arc_pts=max_arc_pts)

                us = np.linspace(t_start, t_end, n_samples)
                # Skip final point except when wire ends; deduplication handles seams cleanly
                for u in us[:-1]:
                    p = curve.Value(float(u))
                    pt = (round(float(p.X()), 4), round(float(p.Y()), 4))
                    if not pts_2d or math.hypot(pt[0] - pts_2d[-1][0], pt[1] - pts_2d[-1][1]) > 1e-4:
                        pts_2d.append(pt)
        we.Next()

    if len(pts_2d) >= 2 and math.hypot(pts_2d[0][0] - pts_2d[-1][0], pts_2d[0][1] - pts_2d[-1][1]) <= 1e-4:
        pts_2d.pop()

    if len(pts_2d) >= 3:
        try:
            poly = Polygon(pts_2d)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if isinstance(poly, Polygon) and not poly.is_empty:
                poly = orient_polygon(poly, sign=1.0)
                coords = [(round(float(x), 4), round(float(y), 4)) for x, y in list(poly.exterior.coords)[:-1]]
                if len(coords) >= 3:
                    return coords
        except Exception:
            pass
    return pts_2d


def _wire_is_circular_for_axis(
    wire: TopoDS_Wire,
    face: TopoDS_Face,
    axis_pt: np.ndarray,
    axis_dir: np.ndarray,
    tol: float = 0.08,
) -> tuple[bool, float]:
    """Check if every edge on a wire is a circle centered on (axis_pt, axis_dir)."""
    we = BRepTools_WireExplorer(wire, face)
    radii: list[float] = []
    while we.More():
        edge = we.Current()
        if not BRep_Tool.Degenerated_s(edge):
            curve = BRepAdaptor_Curve(edge)
            if curve.GetType() != GeomAbs_Circle:
                return False, 0.0
            circ = curve.Circle()
            loc = circ.Location()
            c_pt = np.array([loc.X(), loc.Y(), loc.Z()], dtype=float)
            c_dir = np.array([circ.Axis().Direction().X(), circ.Axis().Direction().Y(), circ.Axis().Direction().Z()], dtype=float)
            if not _lines_coaxial(axis_pt, axis_dir, c_pt, c_dir, dist_tol=tol):
                return False, 0.0
            radii.append(float(circ.Radius()))
        we.Next()
    if not radii:
        return False, 0.0
    return True, max(radii)


def _wire_edge_adjacencies(
    wire: TopoDS_Wire,
    self_face: TopoDS_Face,
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape,
    records: list[_FaceRecord],
) -> list[tuple[float, list[_FaceRecord]]]:
    result: list[tuple[float, list[_FaceRecord]]] = []
    eexp = TopExp_Explorer(wire, TopAbs_EDGE)
    while eexp.More():
        edge = TopoDS.Edge_s(eexp.Current())
        if BRep_Tool.Degenerated_s(edge):
            eexp.Next()
            continue
        gp_e = GProp_GProps()
        BRepGProp.LinearProperties_s(edge, gp_e)
        elen = float(gp_e.Mass())
        adj_list: list[_FaceRecord] = []
        if edge_face_map.Contains(edge):
            for item in list(edge_face_map.FindFromKey(edge)):
                f = TopoDS.Face_s(item)
                if f.IsSame(self_face):
                    continue
                for rec in records:
                    if rec.face.IsSame(f):
                        adj_list.append(rec)
                        break
        result.append((elen, adj_list))
        eexp.Next()
    return result


# ---------------------------------------------------------------------------
# Hole & Counterbore Detection
# ---------------------------------------------------------------------------


def _merged_angular_span_deg(segments: list[_FaceRecord]) -> float:
    intervals: list[tuple[float, float]] = []
    for rec in segments:
        half = 0.5 * math.radians(rec.angular_span_deg)
        a0 = (rec.theta_mid_rad - half) % (2.0 * math.pi)
        a1 = a0 + 2.0 * half
        if a1 <= 2.0 * math.pi + 1e-6:
            intervals.append((a0, min(2.0 * math.pi, a1)))
        else:
            intervals.append((a0, 2.0 * math.pi))
            intervals.append((0.0, a1 - 2.0 * math.pi))

    if not intervals:
        return 0.0
    intervals.sort()
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + 0.05:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    total_rad = sum(e - s for s, e in merged)
    return min(360.0, math.degrees(total_rad))


def _samples_reachable_3plus2(
    intersector: IntCurvesFace_ShapeIntersector,
    samples_n: list[tuple[np.ndarray, np.ndarray]],
) -> bool:
    """True if every (point, outward normal) sample has a clear ray inside the 3+2 rotary envelope.

    Directions: 12 horizontal (B=90), 12 tilted up 45 deg, 12 tilted down ~25 deg (B<=115).
    A direction pointing into the face (n.d < -0.05) does not count.
    """
    if not samples_n:
        return False
    dirs: list[np.ndarray] = []
    for k in range(12):
        c, s_ = math.cos(math.radians(30.0 * k)), math.sin(math.radians(30.0 * k))
        dirs.append(np.array([c, s_, 0.0]))
        dirs.append(np.array([0.7071 * c, 0.7071 * s_, 0.7071]))
        dirs.append(np.array([0.906 * c, 0.906 * s_, -0.423]))
    for sp, n_sp in samples_n:
        n_arr = np.asarray(n_sp, dtype=float)
        p_arr = np.asarray(sp, dtype=float)
        if not any(float(np.dot(n_arr, d)) >= -0.05 and not _ray_hits(intersector, p_arr, d) for d in dirs):
            return False
    return True


def _ray_hits(
    intersector: IntCurvesFace_ShapeIntersector,
    origin: np.ndarray,
    direction: np.ndarray,
) -> list[float]:
    d = _normalize(direction)
    lin = gp_Lin(gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])), gp_Dir(float(d[0]), float(d[1]), float(d[2])))
    intersector.Perform(lin, 0.0, 10000.0)
    if not intersector.IsDone():
        return []
    return sorted(float(intersector.WParameter(i)) for i in range(1, intersector.NbPnt() + 1) if intersector.WParameter(i) > 1e-3)


def _build_face_adjacency(
    shape: TopoDS_Shape,
    records: list[_FaceRecord],
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape,
) -> dict[int, set[int]]:
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    adj: dict[int, set[int]] = {r.face_index: set() for r in records}
    for ei in range(1, edge_face_map.Extent() + 1):
        flist = list(edge_face_map.FindFromIndex(ei))
        idxs = [face_map.FindIndex(TopoDS.Face_s(f)) - 1 for f in flist]
        idxs = [i for i in idxs if 0 <= i < len(records)]
        for i in idxs:
            for j in idxs:
                if i != j:
                    adj[i].add(j)
    return adj


def _face_axial_and_radial_bounds(
    face: TopoDS_Face,
    axis_pt: np.ndarray,
    axis_unit: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return (s_min, s_max, r_min, r_max) of a face relative to (axis_pt, axis_unit)."""
    s_vals: list[float] = []
    r_vals: list[float] = []
    vexp = TopExp_Explorer(face, TopAbs_VERTEX)
    while vexp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
        diff = np.array([p.X(), p.Y(), p.Z()], dtype=float) - axis_pt
        s = float(np.dot(diff, axis_unit))
        r = float(np.linalg.norm(diff - s * axis_unit))
        s_vals.append(s)
        r_vals.append(r)
        vexp.Next()
    if s_vals:
        return min(s_vals), max(s_vals), min(r_vals), max(r_vals)
    surf = BRepAdaptor_Surface(face, True)
    u1, u2, v1, v2 = BRepTools.UVBounds_s(face)
    for u in (u1, 0.5 * (u1 + u2), u2):
        for v in (v1, 0.5 * (v1 + v2), v2):
            p = surf.Value(float(u), float(v))
            diff = np.array([p.X(), p.Y(), p.Z()], dtype=float) - axis_pt
            s = float(np.dot(diff, axis_unit))
            r = float(np.linalg.norm(diff - s * axis_unit))
            s_vals.append(s)
            r_vals.append(r)
    return min(s_vals), max(s_vals), min(r_vals), max(r_vals)


def _point_in_solid(solid: TopoDS_Shape, pt: np.ndarray) -> bool:
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN as _TOPABS_IN

    cls = BRepClass3d_SolidClassifier(solid, gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])), 1e-4)
    return cls.State() == _TOPABS_IN


def _detect_holes(
    mcs_solid: TopoDS_Shape,
    records: list[_FaceRecord],
    intersector: IntCurvesFace_ShapeIntersector,
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape | None = None,
    exclude_faces: set[int] | None = None,
) -> tuple[list[HoleFeature], set[int]]:
    excluded = exclude_faces or set()
    concave_cyls = [
        r
        for r in records
        if r.surf_type == GeomAbs_Cylinder and r.is_concave and r.face_index not in excluded
    ]
    if not concave_cyls:
        return [], set()

    if edge_face_map is None:
        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(mcs_solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)
    face_adj = _build_face_adjacency(mcs_solid, records, edge_face_map)

    # Group concave cylinders by coaxiality
    axis_groups: list[tuple[np.ndarray, np.ndarray, list[_FaceRecord]]] = []
    for rec in concave_cyls:
        assert rec.axis_origin is not None and rec.axis_direction is not None
        p = np.array(rec.axis_origin, dtype=float)
        d = _canonical_unit_dir(np.array(rec.axis_direction, dtype=float))
        placed = False
        for gp_pt, gp_dir, grp in axis_groups:
            if _lines_coaxial(gp_pt, gp_dir, p, d):
                grp.append(rec)
                placed = True
                break
        if not placed:
            axis_groups.append((p, d, [rec]))

    # Index coaxial concave cones & small-minor-radius concave toruses per axis group
    concave_conic = [
        r
        for r in records
        if r.surf_type in (GeomAbs_Cone, GeomAbs_Torus)
        and r.is_concave
        and r.face_index not in excluded
        and r.axis_origin is not None
        and r.axis_direction is not None
        and (r.surf_type != GeomAbs_Torus or r.minor_radius_mm <= 4.0)
    ]

    holes: list[HoleFeature] = []
    consumed_faces: set[int] = set()
    hole_counter = 0

    for base_pt, axis_unit, grp in axis_groups:
        # Sub-group by radius (tolerance 0.05 mm)
        radius_buckets: list[list[_FaceRecord]] = []
        for rec in grp:
            matched = False
            for bucket in radius_buckets:
                if abs(bucket[0].radius_mm - rec.radius_mm) <= 0.05:
                    bucket.append(rec)
                    matched = True
                    break
            if not matched:
                radius_buckets.append([rec])

        # Build axial-contiguous segments per radius
        segments: list[_HoleSegment] = []
        for bucket in radius_buckets:
            face_bounds: list[tuple[float, float, _FaceRecord]] = []
            for rec in bucket:
                s_lo, s_hi, _, _ = _face_axial_and_radial_bounds(rec.face, base_pt, axis_unit)
                face_bounds.append((s_lo, s_hi, rec))

            face_bounds.sort(key=lambda item: item[0])
            clusters: list[list[tuple[float, float, _FaceRecord]]] = []
            for item in face_bounds:
                if not clusters or item[0] > max(x[1] for x in clusters[-1]) + 0.15:
                    clusters.append([item])
                else:
                    clusters[-1].append(item)

            for cl in clusters:
                recs = [x[2] for x in cl]
                span_deg = _merged_angular_span_deg(recs)
                if span_deg >= 270.0:
                    s_lo = min(x[0] for x in cl)
                    s_hi = max(x[1] for x in cl)
                    avg_r = float(np.mean([r.radius_mm for r in recs]))
                    segments.append(
                        _HoleSegment(
                            face_indices=[r.face_index for r in recs],
                            axis_origin=base_pt,
                            axis_unit=axis_unit,
                            radius_mm=avg_r,
                            s_min=s_lo,
                            s_max=s_hi,
                            angular_span_deg=span_deg,
                        )
                    )

        if not segments:
            continue

        # Collect coaxial concave cones/toruses aligned with this hole axis
        group_conics: list[tuple[_FaceRecord, float, float, float, float]] = []
        for cr in concave_conic:
            assert cr.axis_origin is not None and cr.axis_direction is not None
            if _lines_coaxial(base_pt, axis_unit, np.array(cr.axis_origin), np.array(cr.axis_direction)):
                if cr.angular_span_deg >= 270.0:
                    c_lo, c_hi, c_rmin, c_rmax = _face_axial_and_radial_bounds(cr.face, base_pt, axis_unit)
                    group_conics.append((cr, c_lo, c_hi, c_rmin, c_rmax))

        # Cluster axially-touching OR chamfer/fillet-bridged concentric segments into single holes/counterbores
        segments.sort(key=lambda s: s.s_min)
        hole_clusters: list[list[_HoleSegment]] = []
        cluster_connectors: list[list[int]] = []
        for seg in segments:
            if not hole_clusters:
                hole_clusters.append([seg])
                cluster_connectors.append([])
                continue
            prev_segs = hole_clusters[-1]
            prev_max = max(s.s_max for s in prev_segs)
            if seg.s_min <= prev_max + 0.25:
                prev_segs.append(seg)
                continue

            # Check if a coaxial cone/torus bridges prev_segs and seg topologically
            prev_fids = {fid for ps in prev_segs for fid in ps.face_indices}
            seg_fids = set(seg.face_indices)
            bridged_by: list[int] = []
            for cr, c_lo, c_hi, _, _ in group_conics:
                if c_hi >= prev_max - 0.15 and c_lo <= seg.s_min + 0.15:
                    adj_set = face_adj.get(cr.face_index, set())
                    if (adj_set & prev_fids) and (adj_set & seg_fids):
                        bridged_by.append(cr.face_index)
            if bridged_by:
                prev_segs.append(seg)
                cluster_connectors[-1].extend(bridged_by)
            else:
                hole_clusters.append([seg])
                cluster_connectors.append([])

        for hsegs, conn_fids in zip(hole_clusters, cluster_connectors):
            s_lo = min(s.s_min for s in hsegs)
            s_hi = max(s.s_max for s in hsegs)
            if s_hi - s_lo < 0.05:
                continue

            h_fids = {fid for seg in hsegs for fid in seg.face_indices}
            consumed_faces.update(conn_fids)

            # Segment radii at each axial extreme before mouth extension
            hi_seg = max(hsegs, key=lambda s: s.s_max)
            lo_seg = min(hsegs, key=lambda s: s.s_min)
            r_at_hi = hi_seg.radius_mm
            r_at_lo = lo_seg.radius_mm

            # Traverse mouth chamfers (Cone) & mouth edge fillets (small Torus) at hi/lo ends
            hi_cones: list[tuple[_FaceRecord, float]] = []
            lo_cones: list[tuple[_FaceRecord, float]] = []
            for cr, c_lo, c_hi, c_rmin, c_rmax in group_conics:
                if cr.face_index in conn_fids or cr.face_index in consumed_faces:
                    continue
                if not (face_adj.get(cr.face_index, set()) & h_fids):
                    continue
                # Cone/torus at +axis end
                if abs(c_lo - s_hi) <= 0.15 and c_hi > s_hi + 0.02 and c_rmax >= r_at_hi - 0.05 and c_rmax <= r_at_hi + 4.0:
                    s_hi = max(s_hi, c_hi)
                    consumed_faces.add(cr.face_index)
                    if cr.surf_type == GeomAbs_Cone:
                        hi_cones.append((cr, c_rmax - r_at_hi))
                # Cone/torus at -axis end
                elif abs(c_hi - s_lo) <= 0.15 and c_lo < s_lo - 0.02 and c_rmax >= r_at_lo - 0.05 and c_rmax <= r_at_lo + 4.0:
                    s_lo = min(s_lo, c_lo)
                    consumed_faces.add(cr.face_index)
                    if cr.surf_type == GeomAbs_Cone:
                        lo_cones.append((cr, c_rmax - r_at_lo))

            depth = max(0.0, s_hi - s_lo)
            if depth < 0.05:
                continue

            pt_hi = base_pt + s_hi * axis_unit
            pt_lo = base_pt + s_lo * axis_unit
            # A concave cylinder whose axis runs through material is an annular recess around a solid core
            # (e.g. relief groove at a pin's head), not a hole: its "ends" probe solid metal on the axis.
            mid_pt = base_pt + 0.5 * (s_hi + s_lo) * axis_unit
            if _point_in_solid(mcs_solid, mid_pt):
                continue
            # Test accessibility from both ends slightly outside the extended hole bounds
            open_hi = len(_ray_hits(intersector, pt_hi + 0.05 * axis_unit, axis_unit)) == 0
            open_lo = len(_ray_hits(intersector, pt_lo - 0.05 * axis_unit, -axis_unit)) == 0
            is_through = open_hi and open_lo

            tilt_deg = _tilt_from_cardinal_deg(axis_unit)
            is_angled = tilt_deg > 5.2

            accessible_from: list[str] = []
            if is_angled:
                accessible_from = ["ANGLED"]
            else:
                if open_hi:
                    lbl = _orientation_label(_round_vec3(axis_unit))
                    if lbl != "other":
                        accessible_from.append(lbl)
                if open_lo:
                    lbl = _orientation_label(_round_vec3(-axis_unit))
                    if lbl != "other":
                        accessible_from.append(lbl)

            # Detect counterbore vs countersink vs simple (edge-chamfered simple remains simple)
            hole_type = "simple"
            cb_dia: float | None = None
            cb_depth: float | None = None
            csink_angle: float | None = None

            if len(hsegs) >= 2:
                by_r = sorted(hsegs, key=lambda s: s.radius_mm, reverse=True)
                largest = by_r[0]
                pilot = by_r[-1]
                if largest.radius_mm > pilot.radius_mm + 0.15:
                    hole_type = "counterbore"
                    cb_dia = round(2.0 * largest.radius_mm, 4)
                    # Include mouth chamfer depth above largest bore if present
                    cb_top_s = s_hi if abs(largest.s_max - hi_seg.s_max) < abs(largest.s_min - lo_seg.s_min) else s_lo
                    cb_depth = round(abs(cb_top_s - (largest.s_min if cb_top_s == s_hi else largest.s_max)), 4)
                    pilot_dia = round(2.0 * pilot.radius_mm, 4)
                    if abs(largest.s_max - hi_seg.s_max) < abs(largest.s_min - lo_seg.s_min):
                        entry_pt, bottom_pt = pt_hi, pt_lo
                        inward_dir = -axis_unit
                        if not is_angled:
                            lbl_entry = _orientation_label(_round_vec3(axis_unit))
                            accessible_from = [lbl_entry] if (open_hi and lbl_entry != "other") else []
                    else:
                        entry_pt, bottom_pt = pt_lo, pt_hi
                        inward_dir = axis_unit
                        if not is_angled:
                            lbl_entry = _orientation_label(_round_vec3(-axis_unit))
                            accessible_from = [lbl_entry] if (open_lo and lbl_entry != "other") else []
                else:
                    pilot_dia = round(2.0 * pilot.radius_mm, 4)
                    if open_hi and (not open_lo or pt_hi[2] >= pt_lo[2]):
                        entry_pt, bottom_pt, inward_dir = pt_hi, pt_lo, -axis_unit
                    elif open_lo:
                        entry_pt, bottom_pt, inward_dir = pt_lo, pt_hi, axis_unit
                    else:
                        entry_pt, bottom_pt, inward_dir = pt_hi, pt_lo, -axis_unit
            else:
                pilot_dia = round(2.0 * hsegs[0].radius_mm, 4)
                if open_hi and (not open_lo or pt_hi[2] >= pt_lo[2]):
                    entry_pt, bottom_pt, inward_dir = pt_hi, pt_lo, -axis_unit
                elif open_lo:
                    entry_pt, bottom_pt, inward_dir = pt_lo, pt_hi, axis_unit
                else:
                    entry_pt, bottom_pt, inward_dir = pt_hi, pt_lo, -axis_unit

                # Classify one-sided large conical mouth on an OPEN end that flares beyond drill radius as countersink;
                # never mistake a closed-end 118° conical drill tip for a countersink.
                csink_is_hi = bool(hi_cones) and open_hi and not (bool(lo_cones) and open_lo)
                csink_is_lo = bool(lo_cones) and open_lo and not (bool(hi_cones) and open_hi)
                if csink_is_hi or csink_is_lo:
                    active_cones = hi_cones if csink_is_hi else lo_cones
                    max_dr = max(dr for _, dr in active_cones)
                    cone_rec = active_cones[0][0]
                    if max_dr >= 0.15 and (max_dr >= 0.70 or abs(cone_rec.semi_angle_deg - 45.0) >= 3.0):
                        hole_type = "countersink"
                        csink_angle = round(2.0 * cone_rec.semi_angle_deg, 2)
                        if csink_is_hi:
                            entry_pt, bottom_pt, inward_dir = pt_hi, pt_lo, -axis_unit
                            accessible_from = [lbl_entry] if (
                                not is_angled and (lbl_entry := _orientation_label(_round_vec3(axis_unit))) != "other"
                            ) else ([] if not is_angled else ["ANGLED"])
                        else:
                            entry_pt, bottom_pt, inward_dir = pt_lo, pt_hi, axis_unit
                            accessible_from = [lbl_entry] if (
                                not is_angled and (lbl_entry := _orientation_label(_round_vec3(-axis_unit))) != "other"
                            ) else ([] if not is_angled else ["ANGLED"])

            hole_counter += 1
            for seg in hsegs:
                consumed_faces.update(seg.face_indices)

            # Also mark annular counterbore shelves / blind circular hole bottoms as hole-consumed
            max_r = max(s.radius_mm for s in hsegs)
            for rec in records:
                if rec.surf_type != GeomAbs_Plane or rec.face_index in consumed_faces:
                    continue
                if abs(float(np.dot(np.array(rec.normal), axis_unit))) < 0.99:
                    continue
                if _point_to_line_dist(np.array(rec.center), base_pt, axis_unit) > max_r + 0.15:
                    continue
                ow = BRepTools.OuterWire_s(rec.face)
                is_circ, circ_r = _wire_is_circular_for_axis(ow, rec.face, base_pt, axis_unit)
                if is_circ and circ_r <= max_r + 0.15:
                    consumed_faces.add(rec.face_index)

            mid_pt = 0.5 * (entry_pt + bottom_pt)
            z_top = round(float(max(entry_pt[2], bottom_pt[2])), 4)
            z_bot = round(float(min(entry_pt[2], bottom_pt[2])), 4)

            holes.append(
                HoleFeature(
                    hole_id=f"hole_{hole_counter}",
                    center=_round_vec3(mid_pt, 4),
                    axis_direction=_round_vec3(inward_dir, 4),
                    diameter_mm=pilot_dia,
                    depth_mm=round(depth, 4),
                    is_through=is_through,
                    hole_type=hole_type,
                    counterbore_diameter_mm=cb_dia,
                    counterbore_depth_mm=cb_depth,
                    countersink_angle_deg=csink_angle,
                    z_top=z_top,
                    z_bottom=z_bot,
                    accessible_from=accessible_from,
                    is_angled=is_angled,
                    tilt_from_cardinal_deg=tilt_deg,
                )
            )

    # Sort deterministically by (diameter_mm, center X, center Y)
    holes.sort(key=lambda h: (h.hole_type, round(h.diameter_mm, 2), round(h.center[0], 2), round(h.center[1], 2)))
    for i, h in enumerate(holes, start=1):
        h.hole_id = f"hole_{i}"
    return holes, consumed_faces


# ---------------------------------------------------------------------------
# Sheet Metal Detection
# ---------------------------------------------------------------------------


def _analyze_sheet_metal(
    mcs_solid: TopoDS_Shape,
    records: list[_FaceRecord],
    holes: list[HoleFeature],
    mcs_bbox: BoundingBox,
    obb: OrientedBoundingBox,
    total_area_mm2: float,
    hole_consumed_faces: set[int],
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape | None = None,
    volume_mm3: float = 0.0,
) -> SheetMetalInfo:
    if total_area_mm2 <= 1e-6:
        return SheetMetalInfo(is_sheet_metal=False)

    # Check multi-flange bent sheet-metal brackets (obb.min_dimension_mm > 6.5 due to L/U-bends)
    if obb.min_dimension_mm > 6.5:
        flange_recs = [
            r
            for r in records
            if r.surf_type == GeomAbs_Plane
            and r.face_index not in hole_consumed_faces
            and r.area_mm2 > 50.0
        ]
        cand_pairs: list[tuple[_FaceRecord, _FaceRecord, float, float]] = []
        used_idx: set[int] = set()
        flange_recs.sort(key=lambda r: r.area_mm2, reverse=True)
        for i in range(len(flange_recs)):
            if flange_recs[i].face_index in used_idx:
                continue
            f1 = flange_recs[i]
            n1 = np.array(f1.normal, dtype=float)
            c1 = np.array(f1.center, dtype=float)
            best_j = None
            best_score = -1.0
            best_dist = 0.0
            best_ratio = 0.0
            for j in range(i + 1, len(flange_recs)):
                f2 = flange_recs[j]
                if f2.face_index in used_idx:
                    continue
                n2 = np.array(f2.normal, dtype=float)
                if float(np.dot(n1, n2)) > -0.99:
                    continue
                dist = abs(float(np.dot(c1 - np.array(f2.center, dtype=float), n1)))
                if not (0.4 <= dist <= 6.0):
                    continue
                ratio = min(f1.area_mm2, f2.area_mm2) / max(f1.area_mm2, f2.area_mm2)
                if ratio < 0.25:
                    continue
                score = f1.area_mm2 + f2.area_mm2
                if score > best_score:
                    best_score = score
                    best_j = f2
                    best_dist = dist
                    best_ratio = ratio
            if best_j is not None:
                used_idx.add(f1.face_index)
                used_idx.add(best_j.face_index)
                cand_pairs.append((f1, best_j, best_dist, best_ratio))

        if len(cand_pairs) >= 2:
            # Cluster pairs by uniform sheet thickness within +-0.35mm
            best_cluster: list[tuple[_FaceRecord, _FaceRecord, float, float]] = []
            best_area = 0.0
            for _, _, ref_t, _ in cand_pairs:
                cluster = [cp for cp in cand_pairs if abs(cp[2] - ref_t) <= 0.35]
                cluster_area = sum(cp[0].area_mm2 + cp[1].area_mm2 for cp in cluster)
                if cluster_area > best_area:
                    best_area = cluster_area
                    best_cluster = cluster

            if best_cluster and (best_area / total_area_mm2) >= 0.50:
                avg_t = sum(cp[2] for cp in best_cluster) / len(best_cluster)
                est_wall = (2.0 * volume_mm3 / total_area_mm2) if volume_mm3 > 0.0 else avg_t
                if est_wall <= max(avg_t * 1.20, 6.2):
                    axes_u: list[np.ndarray] = []
                    for cp in best_cluster:
                        na = np.array(cp[0].normal, dtype=float)
                        if not any(abs(float(np.dot(na, ax))) >= 0.85 for ax in axes_u):
                            axes_u.append(na)
                    has_bend_radius = any(
                        r.surf_type == GeomAbs_Cylinder
                        and not r.is_concave
                        and r.angular_span_deg < 175.0
                        and r.axis_direction is not None
                        and sum(
                            1 for ax in axes_u if abs(float(np.dot(np.array(r.axis_direction, dtype=float), ax))) <= 0.15
                        ) >= 2
                        for r in records
                    )
                    if len(axes_u) >= 2 and has_bend_radius:
                        dom = max(best_cluster, key=lambda cp: cp[0].area_mm2 + cp[1].area_mm2)
                        dom_top = dom[0] if dom[0].normal[2] >= dom[1].normal[2] else dom[1]
                        return SheetMetalInfo(
                            is_sheet_metal=True,
                            thickness_mm=round(avg_t, 4),
                            thickness_uniformity_ratio=round(min(cp[3] for cp in best_cluster), 4),
                            flat_area_mm2=round(0.5 * best_area, 4),
                            bend_count=max(1, len(axes_u) - 1),
                            primary_normal=dom_top.normal,
                        )
        return SheetMetalInfo(is_sheet_metal=False)

    planar_recs = [
        r for r in records if r.surf_type == GeomAbs_Plane and r.face_index not in hole_consumed_faces and r.area_mm2 > 1.0
    ]
    if len(planar_recs) < 2:
        return SheetMetalInfo(is_sheet_metal=False)

    planar_recs.sort(key=lambda r: r.area_mm2, reverse=True)
    best_pair: tuple[_FaceRecord, _FaceRecord, float, float] | None = None

    for i in range(min(6, len(planar_recs))):
        f1 = planar_recs[i]
        n1 = np.array(f1.normal, dtype=float)
        c1 = np.array(f1.center, dtype=float)
        for j in range(i + 1, min(10, len(planar_recs))):
            f2 = planar_recs[j]
            n2 = np.array(f2.normal, dtype=float)
            if float(np.dot(n1, n2)) > -0.99:
                continue
            c2 = np.array(f2.center, dtype=float)
            dist = abs(float(np.dot(c1 - c2, n1)))
            if not (0.3 <= dist <= 6.0):
                continue
            area_ratio = min(f1.area_mm2, f2.area_mm2) / max(f1.area_mm2, f2.area_mm2)
            pair_frac = (f1.area_mm2 + f2.area_mm2) / total_area_mm2
            if area_ratio >= 0.85 and pair_frac >= 0.55:
                if best_pair is None or (f1.area_mm2 + f2.area_mm2) > (best_pair[0].area_mm2 + best_pair[1].area_mm2):
                    best_pair = (f1, f2, dist, area_ratio)

    if best_pair is None:
        return SheetMetalInfo(is_sheet_metal=False)

    f1, f2, thickness, area_ratio = best_pair
    # Prefer the +Z facing sheet face (or whichever has positive dominant normal)
    top_face = f1 if f1.normal[2] >= f2.normal[2] else f2
    prim_normal = top_face.normal

    # Extract 2D contours in XY (when flat on XY; project into sheet plane otherwise)
    u_ax, v_ax = _orthonormal_basis_for_dir(np.array(prim_normal, dtype=float))
    use_xy = abs(prim_normal[2]) >= 0.99

    def _wire_2d(w: TopoDS_Wire) -> list[Point2D]:
        if use_xy:
            return _wire_to_polygon_2d(w, top_face.face)
        pts3 = []
        we = BRepTools_WireExplorer(w, top_face.face)
        while we.More():
            e = we.Current()
            if not BRep_Tool.Degenerated_s(e):
                c = BRepAdaptor_Curve(e)
                u0, u1 = c.FirstParameter(), c.LastParameter()
                n_s = _edge_sample_count(c, u0, u1)
                t0, t1 = (u1, u0) if e.Orientation() == TopAbs_REVERSED else (u0, u1)
                for u in np.linspace(t0, t1, n_s)[:-1]:
                    p = c.Value(float(u))
                    pv = np.array([p.X(), p.Y(), p.Z()], dtype=float)
                    pts3.append((round(float(np.dot(pv, u_ax)), 4), round(float(np.dot(pv, v_ax)), 4)))
            we.Next()
        return pts3

    ow = BRepTools.OuterWire_s(top_face.face)
    outer_contour_2d = _wire_2d(ow)

    inner_cutouts_2d: list[list[Point2D]] = []
    hole_cutouts = [
        h for h in holes if abs(float(np.dot(np.array(h.axis_direction), np.array(prim_normal)))) >= 0.98
    ]

    wexp = TopExp_Explorer(top_face.face, TopAbs_WIRE)
    while wexp.More():
        w = TopoDS.Wire_s(wexp.Current())
        if not w.IsSame(ow):
            # Check if this inner wire is a circular hole (including chamfered mouth) or hole-consumed face loop
            is_hole_wire = False
            for h in hole_cutouts:
                ok, rad = _wire_is_circular_for_axis(w, top_face.face, np.array(h.center), np.array(prim_normal))
                if ok and (0.5 * h.diameter_mm - 0.1) <= rad <= (0.5 * h.diameter_mm + 4.0):
                    is_hole_wire = True
                    break
            if not is_hole_wire and edge_face_map is not None:
                adjs = _wire_edge_adjacencies(w, top_face.face, edge_face_map, records)
                adj_fids = [adj.face_index for _, adj_list in adjs for adj in adj_list]
                if adj_fids and all(fid in hole_consumed_faces for fid in adj_fids):
                    is_hole_wire = True
            if not is_hole_wire:
                poly_2d = _wire_2d(w)
                if len(poly_2d) >= 3:
                    inner_cutouts_2d.append(poly_2d)
        wexp.Next()

    # True sheet-metal bends have axis orthogonal to prim_normal (in the sheet plane), NOT vertical profile corner fillets!
    prim_np = np.array(prim_normal, dtype=float)
    bend_count = sum(
        1
        for r in records
        if r.surf_type == GeomAbs_Cylinder
        and not r.is_concave
        and r.angular_span_deg < 175.0
        and r.area_mm2 > 10.0
        and r.axis_direction is not None
        and abs(float(np.dot(np.array(r.axis_direction, dtype=float), prim_np))) <= 0.15
    )

    return SheetMetalInfo(
        is_sheet_metal=True,
        thickness_mm=round(thickness, 4),
        thickness_uniformity_ratio=round(area_ratio, 4),
        flat_area_mm2=round(top_face.area_mm2, 4),
        bend_count=bend_count,
        outer_contour_2d=outer_contour_2d,
        inner_cutouts_2d=inner_cutouts_2d,
        hole_cutouts=hole_cutouts,
        primary_normal=prim_normal,
    )


# ---------------------------------------------------------------------------
# Pocket & Slot Detection
# ---------------------------------------------------------------------------


def _section_loops_at_z(shape: TopoDS_Shape, z_slice: float) -> list[Polygon]:
    """Slice `shape` with horizontal plane Z=`z_slice` and return closed XY Polygons."""
    pln = gp_Pln(gp_Pnt(0.0, 0.0, float(z_slice)), gp_Dir(0.0, 0.0, 1.0))
    sec = BRepAlgoAPI_Section(shape, pln, False)
    sec.Build()
    if not sec.IsDone():
        return []
    sec_shape = sec.Shape()
    edges = TopTools_HSequenceOfShape()
    eexp = TopExp_Explorer(sec_shape, TopAbs_EDGE)
    while eexp.More():
        edges.Append(eexp.Current())
        eexp.Next()
    if edges.Length() == 0:
        return []
    wires = TopTools_HSequenceOfShape()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(edges, 1e-3, False, wires)
    loops: list[Polygon] = []
    for wi in range(1, wires.Length() + 1):
        w = TopoDS.Wire_s(wires.Value(wi))
        try:
            f = BRepBuilderAPI_MakeFace(pln, w, False).Face()
            pts = _wire_to_polygon_2d(w, f, max_arc_pts=64)
            if len(pts) >= 3:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 1e-3:
                    loops.append(poly)
                elif isinstance(poly, MultiPolygon):
                    loops.extend(g for g in poly.geoms if g.area > 1e-3)
        except Exception:
            continue
    return loops


def _extract_outer_contour_2d(
    mcs_solid: TopoDS_Shape,
    records: list[_FaceRecord],
    mcs_bbox: BoundingBox,
) -> list[Point2D]:
    """Extract exact 2D XY outer perimeter polygon of `mcs_solid` via face projection + planar slicing."""
    polys: list[Polygon] = []
    for r in records:
        if r.surf_type == GeomAbs_Plane and abs(r.normal[2]) <= 0.02:
            continue
        if r.surf_type == GeomAbs_Cylinder and r.axis_direction is not None and abs(r.axis_direction[2]) >= 0.99:
            continue
        ow = BRepTools.OuterWire_s(r.face)
        pts = _wire_to_polygon_2d(ow, r.face, max_arc_pts=64)
        if len(pts) >= 3:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if isinstance(p, Polygon) and not p.is_empty and p.area > 1e-3:
                polys.append(p)
            elif isinstance(p, MultiPolygon):
                polys.extend(g for g in p.geoms if g.area > 1e-3)

    if mcs_bbox.dz > 0.1:
        fracs = (0.5,) if mcs_bbox.dz <= 6.5 else (0.15, 0.5, 0.85)
        for frac in fracs:
            z = mcs_bbox.z_min + frac * mcs_bbox.dz
            polys.extend(_section_loops_at_z(mcs_solid, z))

    if not polys:
        return [
            (round(mcs_bbox.x_min, 4), round(mcs_bbox.y_min, 4)),
            (round(mcs_bbox.x_max, 4), round(mcs_bbox.y_min, 4)),
            (round(mcs_bbox.x_max, 4), round(mcs_bbox.y_max, 4)),
            (round(mcs_bbox.x_min, 4), round(mcs_bbox.y_max, 4)),
        ]

    merged = unary_union(polys)
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    if not isinstance(merged, Polygon) or merged.is_empty:
        return [
            (round(mcs_bbox.x_min, 4), round(mcs_bbox.y_min, 4)),
            (round(mcs_bbox.x_max, 4), round(mcs_bbox.y_min, 4)),
            (round(mcs_bbox.x_max, 4), round(mcs_bbox.y_max, 4)),
            (round(mcs_bbox.x_min, 4), round(mcs_bbox.y_max, 4)),
        ]
    outer = Polygon(merged.exterior).buffer(0)
    if isinstance(outer, MultiPolygon):
        outer = max(outer.geoms, key=lambda g: g.area)
    outer = outer.simplify(0.02, preserve_topology=True)
    if isinstance(outer, MultiPolygon):
        outer = max(outer.geoms, key=lambda g: g.area)
    outer = orient_polygon(outer, sign=1.0)
    return [(round(float(x), 4), round(float(y), 4)) for x, y in list(outer.exterior.coords)[:-1]]


def _detect_pockets(
    mcs_solid: TopoDS_Shape,
    records: list[_FaceRecord],
    holes: list[HoleFeature],
    hole_consumed_faces: set[int],
    mcs_bbox: BoundingBox,
    is_sheet_metal: bool,
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape,
    intersector: IntCurvesFace_ShapeIntersector,
    is_rot_symmetric: bool = False,
    thread_faces: set[int] | None = None,
) -> list[PocketFeature]:
    if is_sheet_metal or is_rot_symmetric:
        return []

    pockets: list[PocketFeature] = []
    thread_set = thread_faces or set()
    z_min, z_max = mcs_bbox.z_min, mcs_bbox.z_max
    face_adj = _build_face_adjacency(mcs_solid, records, edge_face_map)
    rec_by_idx = {r.face_index: r for r in records}

    def _is_vertical_wall(r: _FaceRecord) -> bool:
        if r.surf_type == GeomAbs_Plane and abs(r.normal[2]) <= 0.35:
            return True
        if (
            r.surf_type == GeomAbs_Cylinder
            and r.axis_direction is not None
            and abs(r.axis_direction[2]) >= 0.90
        ):
            return True
        return False

    def _is_blend_face(r: _FaceRecord) -> bool:
        if _is_vertical_wall(r):
            return False
        if r.surf_type == GeomAbs_Plane and abs(r.normal[2]) >= 0.95:
            return False
        return True

    # Candidate horizontal floors strictly between z_min and z_max
    for rec in records:
        if rec.surf_type != GeomAbs_Plane or rec.face_index in hole_consumed_faces:
            continue
        nz = rec.normal[2]
        if abs(nz) < 0.99:
            continue
        z_floor = rec.center[2]
        if not (z_min + 0.05 < z_floor < z_max - 0.05):
            continue

        is_top_facing = nz > 0.0
        # For downward-facing interior horizontal planes, only treat as a -Z pocket floor
        # if it's truly open to -Z (otherwise it's an undercut ceiling handled by undercut detector!)
        if not is_top_facing:
            samples = _face_sample_points(rec.face, rec.normal, max_samples=6)
            if any(
                len(_ray_hits(intersector, sp, np.array([0.0, 0.0, -1.0]))) > 0
                for sp in samples
            ):
                continue

        ow = BRepTools.OuterWire_s(rec.face)
        edge_adjs = _wire_edge_adjacencies(ow, rec.face, edge_face_map, records)
        total_len = sum(elen for elen, _ in edge_adjs)
        if total_len <= 1e-6:
            continue

        def _extends_up(r: _FaceRecord, z_ref: float) -> bool:
            return r.bbox.z_max > z_ref + 0.02 if is_top_facing else r.bbox.z_min < z_ref - 0.02

        def _starts_near(r: _FaceRecord, z_ref: float, tol: float = 0.08) -> bool:
            return r.bbox.z_min >= z_ref - tol if is_top_facing else r.bbox.z_max <= z_ref + tol

        rising_len = 0.0
        vertical_walls: dict[int, _FaceRecord] = {}
        floor_blends: dict[int, _FaceRecord] = {}

        for elen, adjs in edge_adjs:
            edge_rises = False
            blend_queue: list[_FaceRecord] = []
            for adj in adjs:
                if adj.face_index in hole_consumed_faces:
                    continue
                if _is_vertical_wall(adj) and _extends_up(adj, z_floor):
                    edge_rises = True
                    vertical_walls[adj.face_index] = adj
                elif _is_blend_face(adj) and _extends_up(adj, z_floor) and _starts_near(adj, z_floor):
                    blend_queue.append(adj)
                    floor_blends[adj.face_index] = adj

            # Traverse floor fillets / chamfers upward to the vertical walls
            seen_blends: set[int] = {b.face_index for b in blend_queue}
            while blend_queue:
                curr = blend_queue.pop(0)
                curr_top = curr.bbox.z_max if is_top_facing else curr.bbox.z_min
                for n_idx in face_adj.get(curr.face_index, set()):
                    if n_idx == rec.face_index or n_idx in hole_consumed_faces:
                        continue
                    nb = rec_by_idx[n_idx]
                    if _is_vertical_wall(nb) and _extends_up(nb, z_floor) and _starts_near(nb, curr_top, tol=0.25):
                        edge_rises = True
                        vertical_walls[nb.face_index] = nb
                    elif (
                        _is_blend_face(nb)
                        and nb.face_index not in seen_blends
                        and _extends_up(nb, curr_top)
                        and _starts_near(nb, z_floor)
                    ):
                        seen_blends.add(nb.face_index)
                        floor_blends[nb.face_index] = nb
                        blend_queue.append(nb)
                # Also accept pure chamfered/tapered walls without vertical segments if rising >= 0.3mm
                if abs(curr_top - z_floor) >= 0.30:
                    edge_rises = True

            if edge_rises:
                rising_len += elen

        rising_frac = rising_len / total_len

        boundary_2d = _wire_to_polygon_2d(ow, rec.face)
        if len(boundary_2d) < 3:
            continue
        floor_poly = Polygon(boundary_2d)
        if not floor_poly.is_valid:
            floor_poly = floor_poly.buffer(0)
        if not isinstance(floor_poly, Polygon) or floor_poly.is_empty or floor_poly.area < 0.25:
            continue

        # Inspect inner wires for islands (with per-island Z tops) vs holes vs deeper stepped pockets
        islands_2d: list[list[Point2D]] = []
        island_z_tops: list[float] = []
        island_touches_thread = False
        has_deeper_step = False
        wexp = TopExp_Explorer(rec.face, TopAbs_WIRE)
        while wexp.More():
            w = TopoDS.Wire_s(wexp.Current())
            if not w.IsSame(ow):
                inner_adjs = _wire_edge_adjacencies(w, rec.face, edge_face_map, records)
                goes_up = False
                goes_down = False
                is_hole_loop = False
                up_seed_faces: list[_FaceRecord] = []
                for _, adjs in inner_adjs:
                    for adj in adjs:
                        if adj.face_index in hole_consumed_faces:
                            is_hole_loop = True
                        if adj.face_index in thread_set:
                            island_touches_thread = True
                        if is_top_facing:
                            if adj.bbox.z_max > z_floor + 0.05:
                                goes_up = True
                                up_seed_faces.append(adj)
                            if adj.bbox.z_min < z_floor - 0.05:
                                goes_down = True
                        else:
                            if adj.bbox.z_min < z_floor - 0.05:
                                goes_up = True
                                up_seed_faces.append(adj)
                            if adj.bbox.z_max > z_floor + 0.05:
                                goes_down = True

                if goes_up and not is_hole_loop:
                    ipoly = _wire_to_polygon_2d(w, rec.face)
                    if len(ipoly) >= 3:
                        # Traverse island side/blend faces upward (stopping before horizontal planes) to get true boss top Z
                        seen_isl: set[int] = {f.face_index for f in up_seed_faces}
                        isl_q = list(up_seed_faces)
                        isl_faces: list[_FaceRecord] = list(up_seed_faces)
                        while isl_q:
                            cf = isl_q.pop(0)
                            if cf.surf_type == GeomAbs_Plane and abs(cf.normal[2]) >= 0.99:
                                continue
                            for n_idx in face_adj.get(cf.face_index, set()):
                                if n_idx == rec.face_index or n_idx in seen_isl or n_idx in hole_consumed_faces:
                                    continue
                                nf = rec_by_idx[n_idx]
                                if nf.face_index in thread_set:
                                    island_touches_thread = True
                                if nf.surf_type == GeomAbs_Plane and abs(nf.normal[2]) >= 0.99:
                                    continue
                                if _starts_near(nf, z_floor, tol=0.05) and _extends_up(nf, z_floor):
                                    seen_isl.add(n_idx)
                                    isl_faces.append(nf)
                                    isl_q.append(nf)
                        if is_top_facing:
                            z_isl_top = min(0.0, max(f.bbox.z_max for f in isl_faces))
                        else:
                            z_isl_top = max(z_min, min(f.bbox.z_min for f in isl_faces))
                        islands_2d.append(ipoly)
                        island_z_tops.append(round(float(z_isl_top), 4))
                elif goes_down and not is_hole_loop:
                    has_deeper_step = True
            wexp.Next()

        # Accept either concave walled pockets (rising_frac >= 0.18) OR open stepped decks with protruding bosses
        # (never misclassify an external fastener under-head collar around a threaded shank as a milled boss deck)
        is_open_boss_deck = (
            is_top_facing and rising_frac < 0.18 and len(islands_2d) > 0 and not island_touches_thread
        )
        if rising_frac < 0.18 and not is_open_boss_deck:
            continue

        # Recover true wall polygon when floor fillets inset the floor face
        poly = floor_poly
        if floor_blends and vertical_walls:
            if is_top_facing:
                blend_top = max(b.bbox.z_max for b in floor_blends.values())
                wall_top = min(w.bbox.z_max for w in vertical_walls.values())
                z_slice = min(wall_top - 0.02, blend_top + 0.15)
                blend_h = max(0.2, blend_top - z_floor)
                can_slice = z_slice > z_floor + 0.05 and z_slice < wall_top - 0.005
            else:
                blend_top = min(b.bbox.z_min for b in floor_blends.values())
                wall_top = max(w.bbox.z_min for w in vertical_walls.values())
                z_slice = max(wall_top + 0.02, blend_top - 0.15)
                blend_h = max(0.2, z_floor - blend_top)
                can_slice = z_slice < z_floor - 0.05 and z_slice > wall_top + 0.005

            recovered_poly: Polygon | None = None
            if can_slice and rising_frac >= 0.85:
                rep_pt = floor_poly.representative_point()
                max_expected_area = floor_poly.buffer(max(3.0, blend_h * 3.0)).area
                cands = [
                    lp
                    for lp in _section_loops_at_z(mcs_solid, z_slice)
                    if lp.contains(rep_pt) and lp.area >= floor_poly.area * 0.95 and lp.area <= max_expected_area
                ]
                if cands:
                    recovered_poly = min(cands, key=lambda g: g.area)

            if recovered_poly is None:
                blend_polys: list[Polygon] = [floor_poly]
                for bf in floor_blends.values():
                    bw_pts = _wire_to_polygon_2d(BRepTools.OuterWire_s(bf.face), bf.face)
                    if len(bw_pts) >= 3:
                        bp = Polygon(bw_pts)
                        if not bp.is_valid:
                            bp = bp.buffer(0)
                        if isinstance(bp, Polygon) and not bp.is_empty and bp.area > 0.01:
                            blend_polys.append(bp)
                unioned = unary_union(blend_polys)
                if isinstance(unioned, MultiPolygon):
                    unioned = max(unioned.geoms, key=lambda g: g.area)
                if isinstance(unioned, Polygon) and not unioned.is_empty and unioned.area >= floor_poly.area:
                    recovered_poly = Polygon(unioned.exterior).buffer(0)

            if isinstance(recovered_poly, Polygon) and not recovered_poly.is_empty:
                recovered_poly = orient_polygon(recovered_poly, sign=1.0)
                poly = recovered_poly
                boundary_2d = [(round(float(x), 4), round(float(y), 4)) for x, y in list(poly.exterior.coords)[:-1]]

        # Walk upward from vertical walls through any top rim chamfers / edge fillets to recover true z_top
        top_blends: dict[int, _FaceRecord] = {}
        for w in vertical_walls.values():
            w_top = w.bbox.z_max if is_top_facing else w.bbox.z_min
            tb_q: list[tuple[_FaceRecord, float]] = [(w, w_top)]
            seen_tb: set[int] = {w.face_index}
            while tb_q:
                curr_f, curr_top = tb_q.pop(0)
                for n_idx in face_adj.get(curr_f.face_index, set()):
                    if n_idx in seen_tb or n_idx in hole_consumed_faces or n_idx == rec.face_index:
                        continue
                    nb = rec_by_idx[n_idx]
                    if not _is_blend_face(nb):
                        continue
                    nb_start = nb.bbox.z_min if is_top_facing else nb.bbox.z_max
                    nb_end = nb.bbox.z_max if is_top_facing else nb.bbox.z_min
                    if abs(nb_start - curr_top) <= 0.15 and (
                        (nb_end > curr_top + 0.02) if is_top_facing else (nb_end < curr_top - 0.02)
                    ):
                        seen_tb.add(n_idx)
                        top_blends[n_idx] = nb
                        tb_q.append((nb, nb_end))

        # Bounding dimensions via minimum rotated rectangle
        mrr = poly.minimum_rotated_rectangle
        mrr_coords = list(mrr.exterior.coords) if isinstance(mrr, Polygon) else []
        if len(mrr_coords) >= 4:
            e1 = math.hypot(mrr_coords[1][0] - mrr_coords[0][0], mrr_coords[1][1] - mrr_coords[0][1])
            e2 = math.hypot(mrr_coords[2][0] - mrr_coords[1][0], mrr_coords[2][1] - mrr_coords[1][1])
        else:
            minx, miny, maxx, maxy = poly.bounds
            e1, e2 = maxx - minx, maxy - miny
        width_mm = round(min(e1, e2), 4)
        length_mm = round(max(e1, e2), 4)

        # Corner fillet radii from concave vertical cylindrical faces on vertical walls
        wall_pool = list(vertical_walls.values())
        corner_radii = [
            w.radius_mm
            for w in wall_pool
            if w.surf_type == GeomAbs_Cylinder
            and w.is_concave
            and w.axis_direction is not None
            and abs(w.axis_direction[2]) >= 0.90
            and w.radius_mm > 0.0
        ]
        min_corner_r = round(min(corner_radii), 4) if corner_radii else None

        top_pool = wall_pool + list(floor_blends.values()) + list(top_blends.values())
        if is_top_facing:
            if top_pool:
                z_top = min(0.0, max(w.bbox.z_max for w in top_pool))
            elif island_z_tops:
                z_top = min(0.0, max(island_z_tops))
            else:
                z_top = 0.0
            z_bot = z_floor
            depth_mm = max(0.0, z_top - z_bot)
            reach_depth = max(depth_mm, abs(0.0 - z_bot))
            acc_axes = ["+Z"]
        else:
            if top_pool:
                z_bot = max(z_min, min(w.bbox.z_min for w in top_pool))
            else:
                z_bot = z_min
            z_top = z_floor
            depth_mm = max(0.0, z_top - z_bot)
            reach_depth = max(depth_mm, abs(z_top - z_min))
            acc_axes = ["-Z"]

        dr_ratio = round(depth_mm / min_corner_r, 4) if min_corner_r and min_corner_r > 0.0 else None
        dw_ratio = round(depth_mm / width_mm, 4) if width_mm > 0.0 else None
        cent = poly.centroid

        floor_fillet_radii: list[float] = []
        for fb in floor_blends.values():
            if fb.surf_type == GeomAbs_Torus and fb.is_concave and fb.minor_radius_mm > 0.0:
                floor_fillet_radii.append(fb.minor_radius_mm)
            elif (
                fb.surf_type == GeomAbs_Cylinder
                and fb.is_concave
                and fb.radius_mm > 0.0
                and fb.axis_direction is not None
                and abs(fb.axis_direction[2]) <= 0.25
            ):
                floor_fillet_radii.append(fb.radius_mm)
        floor_fillet_r = round(max(floor_fillet_radii), 4) if floor_fillet_radii else None

        pocket_chamfers: list[float] = []
        for tb in top_blends.values():
            if not (0.1 <= tb.bbox.dz <= 5.0):
                continue
            if tb.surf_type == GeomAbs_Plane:
                nz_ok = (0.35 <= tb.normal[2] <= 0.90) if is_top_facing else (-0.90 <= tb.normal[2] <= -0.35)
                if nz_ok:
                    pocket_chamfers.append(tb.bbox.dz)
            elif tb.surf_type == GeomAbs_Cone and 25.0 <= tb.semi_angle_deg <= 65.0:
                nz_ok = (tb.normal[2] >= 0.35) if is_top_facing else (tb.normal[2] <= -0.35)
                if nz_ok:
                    pocket_chamfers.append(tb.bbox.dz)
        pocket_top_chamfer = round(max(pocket_chamfers), 4) if pocket_chamfers else None

        pockets.append(
            PocketFeature(
                pocket_id=f"pocket_{len(pockets) + 1}",
                center=(round(float(cent.x), 4), round(float(cent.y), 4), round(float(z_floor), 4)),
                width_mm=width_mm,
                length_mm=length_mm,
                depth_mm=round(depth_mm, 4),
                min_corner_radius_mm=min_corner_r,
                depth_to_radius_ratio=dr_ratio,
                depth_to_width_ratio=dw_ratio,
                z_top=round(float(z_top), 4),
                z_bottom=round(float(z_bot), 4),
                floor_area_mm2=round(rec.area_mm2, 4),
                is_open=rising_frac < 0.95 or is_open_boss_deck,
                is_stepped=has_deeper_step,
                has_islands=len(islands_2d) > 0,
                boundary_polygon_2d=boundary_2d,
                island_polygons_2d=islands_2d,
                island_z_tops=island_z_tops,
                floor_fillet_radius_mm=floor_fillet_r,
                top_chamfer_mm=pocket_top_chamfer,
                accessible_from=acc_axes,
            )
        )

    # Mark parent-child stepped pocket pairs (child inner pocket inside outer pocket)
    if len(pockets) >= 2:
        polys = [Polygon(p.boundary_polygon_2d) for p in pockets]
        for i, pi in enumerate(pockets):
            for j, pj in enumerate(pockets):
                if i == j:
                    continue
                if pi.accessible_from == pj.accessible_from == ["+Z"]:
                    if pi.z_bottom < pj.z_bottom - 0.05 and polys[j].buffer(0.1).contains(polys[i].centroid):
                        pi.is_stepped = True
                        pj.is_stepped = True

    pockets.sort(key=lambda p: (-p.z_top, -p.floor_area_mm2, p.center[0], p.center[1]))
    for idx, p in enumerate(pockets, start=1):
        p.pocket_id = f"pocket_{idx}"
    return pockets


# ---------------------------------------------------------------------------
# Modeled Helical Thread, Knurl & Undercut Accessibility Analysis
# ---------------------------------------------------------------------------


def _detect_helical_thread_faces(records: list[_FaceRecord]) -> set[int]:
    """Identify B-Rep faces belonging to modeled 3D helical threads (BSpline flanks or pitched cylinders)."""
    thread_faces: set[int] = set()
    thread_axes: list[np.ndarray] = []
    root_candidates: list[tuple[int, np.ndarray]] = []

    for r in records:
        if r.surf_type != GeomAbs_BSplineSurface or r.area_mm2 < 0.02:
            continue
        bf = BRepGProp_Face(r.face)
        u1, u2, v1, v2 = BRepTools.UVBounds_s(r.face)
        if not all(math.isfinite(x) for x in (u1, u2, v1, v2)):
            continue
        norms: list[list[float]] = []
        for u in np.linspace(u1 + 0.03 * (u2 - u1), u2 - 0.03 * (u2 - u1), 11):
            for v in np.linspace(v1 + 0.03 * (v2 - v1), v2 - 0.03 * (v2 - v1), 11):
                pnt = gp_Pnt()
                nvec = gp_Vec()
                bf.Normal(float(u), float(v), pnt, nvec)
                if nvec.Magnitude() > 1e-9:
                    nvec.Normalize()
                    norms.append([nvec.X(), nvec.Y(), nvec.Z()])
        if len(norms) < 6:
            continue
        N = np.asarray(norms, dtype=float)
        N_c = N - N.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(N_c, full_matrices=False)
        if S[0] <= 0.1 or S[2] > 0.05 * S[0] or S[1] < 0.08:
            continue
        ax = _canonical_unit_dir(Vt[-1])
        ax_comp = abs(float(np.dot(N.mean(axis=0), ax)))
        if 0.25 <= ax_comp <= 0.97:
            thread_faces.add(r.face_index)
            if not any(abs(float(np.dot(ax, ta))) >= 0.98 for ta in thread_axes):
                thread_axes.append(ax)
        elif ax_comp < 0.25:
            root_candidates.append((r.face_index, ax))

    for fid, ax in root_candidates:
        if any(abs(float(np.dot(ax, ta))) >= 0.98 for ta in thread_axes):
            thread_faces.add(fid)

    # Also catch periodic coaxial cylindrical thread crests/roots (e.g. >= 6 stepped half-cylinders at uniform pitch)
    cyl_recs = [
        r
        for r in records
        if r.surf_type == GeomAbs_Cylinder
        and r.area_mm2 >= 0.02
        and r.axis_origin is not None
        and r.axis_direction is not None
        and 0.05 <= (r.t_max - r.t_min) <= 2.5
    ]
    cyl_groups: list[tuple[np.ndarray, np.ndarray, float, list[_FaceRecord]]] = []
    for r in cyl_recs:
        p = np.array(r.axis_origin, dtype=float)
        d = _canonical_unit_dir(np.array(r.axis_direction, dtype=float))
        placed = False
        for gp_pt, gp_dir, gp_r, grp in cyl_groups:
            if abs(gp_r - r.radius_mm) <= 0.05 and _lines_coaxial(gp_pt, gp_dir, p, d):
                grp.append(r)
                placed = True
                break
        if not placed:
            cyl_groups.append((p, d, r.radius_mm, [r]))

    for _, _, _, grp in cyl_groups:
        if len(grp) < 6:
            continue
        mids = sorted(0.5 * (r.t_min + r.t_max) for r in grp)
        distinct_mids: list[float] = []
        for m in mids:
            if not distinct_mids or m - distinct_mids[-1] > 0.15:
                distinct_mids.append(m)
        if len(distinct_mids) >= 4:
            diffs = [distinct_mids[i + 1] - distinct_mids[i] for i in range(len(distinct_mids) - 1)]
            med_pitch = float(np.median(diffs))
            if 0.20 <= med_pitch <= 3.5:
                for r in grp:
                    thread_faces.add(r.face_index)

    return thread_faces


def _has_knurled_surface(records: list[_FaceRecord]) -> bool:
    """Return True if the body has a multi-flute knurled cylindrical pattern (>= 12 small parallel flutes)."""
    flutes = [
        r
        for r in records
        if r.surf_type == GeomAbs_Cylinder
        and 0.05 <= r.radius_mm <= 0.65
        and r.area_mm2 >= 0.02
        and r.axis_direction is not None
    ]
    if len(flutes) < 12:
        return False
    groups: list[tuple[np.ndarray, int]] = []
    for r in flutes:
        d = _canonical_unit_dir(np.array(r.axis_direction, dtype=float))
        matched = False
        for i, (gd, cnt) in enumerate(groups):
            if abs(float(np.dot(gd, d))) >= 0.99:
                groups[i] = (gd, cnt + 1)
                matched = True
                break
        if not matched:
            groups.append((d, 1))
    return any(cnt >= 12 for _, cnt in groups)


def _face_sample_points(face: TopoDS_Face, normal: Vector3, max_samples: int = 24) -> list[np.ndarray]:
    """Return interior surface sample points offset slightly into free space along normal."""
    n_vec = _normalize(np.array(normal, dtype=float))
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    pts: list[np.ndarray] = []

    if tri is not None and tri.NbTriangles() > 0:
        trsf = loc.Transformation()
        has_trsf = not loc.IsIdentity()
        n_tris = tri.NbTriangles()
        step = max(1, n_tris // max_samples)
        for ti in range(1, n_tris + 1, step):
            i1, i2, i3 = tri.Triangle(ti).Get()
            p1, p2, p3 = tri.Node(i1), tri.Node(i2), tri.Node(i3)
            if has_trsf:
                p1, p2, p3 = p1.Transformed(trsf), p2.Transformed(trsf), p3.Transformed(trsf)
            cx = (p1.X() + p2.X() + p3.X()) / 3.0
            cy = (p1.Y() + p2.Y() + p3.Y()) / 3.0
            cz = (p1.Z() + p2.Z() + p3.Z()) / 3.0
            pts.append(np.array([cx, cy, cz], dtype=float) + 0.05 * n_vec)
            if len(pts) >= max_samples:
                break

    if not pts:
        gprops = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, gprops)
        com = gprops.CentreOfMass()
        pts.append(np.array([com.X(), com.Y(), com.Z()], dtype=float) + 0.05 * n_vec)
    return pts


def _face_downward_samples(
    face: TopoDS_Face,
    rec_normal: Vector3,
    max_samples: int = 24,
    surf_type: Any = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return [(sample_point_in_free_space, unit_normal)] for downward-facing regions of a face."""
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    if surf_type == GeomAbs_Plane or surf_type is None:
        if rec_normal[2] < -0.15:
            for sp in _face_sample_points(face, rec_normal, max_samples=max_samples):
                samples.append((sp, _normalize(np.array(rec_normal, dtype=float))))

    if surf_type != GeomAbs_Plane or len(samples) == 0:
        # Sample exact B-Rep UV surface (avoids chord-sagitta inside-solid artifacts on curved bevels)
        bf = BRepGProp_Face(face)
        u1, u2, v1, v2 = BRepTools.UVBounds_s(face)
        if all(math.isfinite(x) for x in (u1, u2, v1, v2)):
            for u in np.linspace(u1 + 0.1 * (u2 - u1), u2 - 0.1 * (u2 - u1), 5):
                for v in np.linspace(v1 + 0.1 * (v2 - v1), v2 - 0.1 * (v2 - v1), 5):
                    pnt = gp_Pnt()
                    nvec = gp_Vec()
                    bf.Normal(float(u), float(v), pnt, nvec)
                    if nvec.Magnitude() > 1e-9:
                        nvec.Normalize()
                        narr = np.array([nvec.X(), nvec.Y(), nvec.Z()], dtype=float)
                        if narr[2] < -0.20:
                            sp = np.array([pnt.X(), pnt.Y(), pnt.Z()], dtype=float) + 0.05 * narr
                            samples.append((sp, narr))
        if not samples and rec_normal[2] < -0.15:
            for sp in _face_sample_points(face, rec_normal, max_samples=max_samples):
                samples.append((sp, _normalize(np.array(rec_normal, dtype=float))))
    return samples


def _detect_undercuts_and_accessibility(
    mcs_solid: TopoDS_Shape,
    records: list[_FaceRecord],
    pockets: list[PocketFeature],
    holes: list[HoleFeature],
    mcs_bbox: BoundingBox,
    is_sheet_metal: bool,
    is_rot_symmetric: bool,
    intersector: IntCurvesFace_ShapeIntersector,
    edge_face_map: TopTools_IndexedDataMapOfShapeListOfShape | None = None,
    hole_consumed_faces: set[int] | None = None,
    thread_faces: set[int] | None = None,
    signals: dict[str, Any] | None = None,
) -> tuple[list[UndercutFeature], bool, list[str]]:
    """`signals` (optional, filled in place): `radial_shadow_recess` = a coaxial wall is shadowed radially
    (bearing-ring signature), whether or not it is reachable along the spindle axis."""
    if is_sheet_metal:
        return [], False, ["+Z"]

    undercuts: list[UndercutFeature] = []
    extra_axes: list[str] = []
    z_min, z_max = mcs_bbox.z_min, mcs_bbox.z_max
    consumed = hole_consumed_faces or set()
    thread_set = thread_faces or set()

    ensure_mesh(mcs_solid, shape_span_mm=max(mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz, 10.0))

    if edge_face_map is None:
        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        TopExp.MapShapesAndAncestors_s(mcs_solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)
    face_adj = _build_face_adjacency(mcs_solid, records, edge_face_map)
    rec_by_idx = {r.face_index: r for r in records}

    # 1. Inspect downward-facing interior ceilings, conical dovetails, and non-planar overhangs
    #    Skip lathe parts whose exterior turned shoulders/cones are turned, not 3-axis milled cavities.
    blocked_overhang_faces: dict[int, tuple[_FaceRecord, list[str], list[np.ndarray]]] = {}

    if not is_rot_symmetric:
        for rec in records:
            if rec.face_index in consumed or rec.face_index in thread_set:
                continue
            if rec.area_mm2 < 0.02 or max(rec.bbox.dx, rec.bbox.dy, rec.bbox.dz) < 0.02:
                continue
            if not rec.is_concave and rec.bbox.z_min <= z_min + 0.05:
                continue
            z_lvl = rec.center[2]
            if z_lvl <= z_min + 0.05 or z_lvl >= z_max - 0.05:
                continue

            if rec.surf_type == GeomAbs_Plane:
                if rec.normal[2] > -0.35:
                    continue
                samples_n = [
                    (sp, _normalize(np.array(rec.normal, dtype=float)))
                    for sp in _face_sample_points(rec.face, rec.normal, max_samples=25)
                ]
            elif rec.surf_type in (
                GeomAbs_Cone,
                GeomAbs_Cylinder,
                GeomAbs_Torus,
                GeomAbs_Sphere,
                GeomAbs_BSplineSurface,
                GeomAbs_SurfaceOfRevolution,
            ):
                samples_n = _face_downward_samples(
                    rec.face, rec.normal, max_samples=25, surf_type=rec.surf_type
                )
                if not samples_n:
                    continue
            else:
                continue

            samples = [sp for sp, _ in samples_n]
            blocked_axes: list[str] = ["+Z"]
            open_axes: list[str] = []
            min_clear_samples = max(1, int(math.ceil(0.80 * len(samples_n))))

            for ax_name, ax_vec in _CARDINAL_AXES.items():
                if ax_name == "+Z":
                    continue
                ax_np = np.array(ax_vec, dtype=float)
                if rec.surf_type == GeomAbs_Plane and float(np.dot(np.array(rec.normal), ax_np)) < -0.05:
                    blocked_axes.append(ax_name)
                    continue
                clear_cnt = 0
                for sp, n_sp in samples_n:
                    if float(np.dot(n_sp, ax_np)) < -0.05:
                        continue
                    if len(_ray_hits(intersector, sp, ax_np)) == 0:
                        clear_cnt += 1
                is_open_ax = (
                    clear_cnt >= 1
                    if ax_name == "-Z"
                    else clear_cnt >= min_clear_samples
                )
                if is_open_ax:
                    open_axes.append(ax_name)
                else:
                    blocked_axes.append(ax_name)

            if "-Z" in blocked_axes and not open_axes:
                # Truly trapped overhang blocked from ALL 6 cardinal axes -> 5-axis / unmachinable undercut
                blocked_overhang_faces[rec.face_index] = (rec, blocked_axes, samples, samples_n)
            elif "-Z" in blocked_axes and open_axes:
                # Accessible from an orthogonal side axis (±X / ±Y) -> multi-face 3-axis setup, NOT 5-axis undercut!
                for side_ax in open_axes:
                    if side_ax not in extra_axes:
                        extra_axes.append(side_ax)
            elif (
                "-Z" in open_axes
                and rec.surf_type == GeomAbs_Plane
                and rec.normal[2] <= -0.95
                and rec.bbox.z_min > z_min + 0.05
                and "-Z" not in extra_axes
            ):
                # True horizontal -Z pocket/recess (NOT an external bottom chamfer touching z_min)
                extra_axes.append("-Z")
    else:
        # Rotationally symmetric part: detect internal bore raceways / annular face-grooves
        # (inaccessible to standard 2-axis OD turning + central drill).
        ax_pt_r = np.array([0.0, 0.0, 0.0], dtype=float)
        ax_dir_r = np.array([0.0, 0.0, 1.0], dtype=float)
        recess_recs: list[_FaceRecord] = []
        for rec in records:
            if rec.surf_type not in (
                GeomAbs_Cylinder,
                GeomAbs_Cone,
                GeomAbs_Torus,
                GeomAbs_Sphere,
                GeomAbs_SurfaceOfRevolution,
            ):
                continue
            bf_s = BRepGProp_Face(rec.face)
            su1, su2, sv1, sv2 = BRepTools.UVBounds_s(rec.face)
            spnt = gp_Pnt()
            snvec = gp_Vec()
            bf_s.Normal(0.5 * (su1 + su2), 0.5 * (sv1 + sv2), spnt, snvec)
            if snvec.Magnitude() <= 1e-9:
                continue
            snvec.Normalize()
            s_pt = np.array([spnt.X(), spnt.Y(), spnt.Z()], dtype=float)
            s_norm = np.array([snvec.X(), snvec.Y(), snvec.Z()], dtype=float)
            rad_vec = s_pt - ax_pt_r
            rad_vec = rad_vec - float(np.dot(rad_vec, ax_dir_r)) * ax_dir_r
            rad_mag = float(np.linalg.norm(rad_vec))
            if rad_mag <= 1e-4:
                continue
            rad_u = rad_vec / rad_mag

            # Case A: non-concave coaxial wall shadowed radially outward (internal axial face groove / seal recess)
            if float(np.dot(s_norm, rad_u)) > 0.05:
                if len(_ray_hits(intersector, s_pt + 0.05 * rad_u, rad_u)) > 0:
                    if signals is not None:
                        signals["radial_shadow_recess"] = True
                    # Only an enclosed recess if it is also closed along the spindle axis; a face groove or
                    # an annular pocket around a boss that opens to +Z or -Z is reachable by an endmill or a
                    # face-grooving tool.
                    sp_out = s_pt + 0.2 * s_norm
                    open_pz = len(_ray_hits(intersector, sp_out, np.array([0.0, 0.0, 1.0]))) == 0
                    open_nz = len(_ray_hits(intersector, sp_out, np.array([0.0, 0.0, -1.0]))) == 0
                    if not (open_pz or open_nz):
                        recess_recs.append(rec)
                continue

            # Case B: concave internal bore groove / raceway blocked from BOTH +Z and -Z
            if rec.is_concave or float(np.dot(s_norm, rad_u)) < -0.05:
                sp_in = s_pt + 0.05 * s_norm
                hits_pos_z = len(_ray_hits(intersector, sp_in, np.array([0.0, 0.0, 1.0]))) > 0
                hits_neg_z = len(_ray_hits(intersector, sp_in, np.array([0.0, 0.0, -1.0]))) > 0
                if hits_pos_z and hits_neg_z:
                    recess_recs.append(rec)

        if recess_recs:
            reg_bbox = BoundingBox(
                x_min=min(r.bbox.x_min for r in recess_recs),
                x_max=max(r.bbox.x_max for r in recess_recs),
                y_min=min(r.bbox.y_min for r in recess_recs),
                y_max=max(r.bbox.y_max for r in recess_recs),
                z_min=min(r.bbox.z_min for r in recess_recs),
                z_max=max(r.bbox.z_max for r in recess_recs),
            )
            undercuts.append(
                UndercutFeature(
                    undercut_id="undercut_1",
                    description=(
                        "Internal bearing raceway / annular face-groove undercut inaccessible to "
                        "2-axis OD turning and central drilling"
                    ),
                    region_bbox=reg_bbox,
                    center=reg_bbox.center,
                    blocked_axes=["+Z", "-Z", "+X", "-X", "+Y", "-Y"],
                    requires_5_axis=True,
                    is_unmachinable_3_axis=True,
                )
            )

    # Cluster connected undercut overhang faces into one UndercutFeature per cavity
    floor_polys: list[tuple[_FaceRecord, Polygon]] = []
    for cand in records:
        if cand.surf_type == GeomAbs_Plane and cand.normal[2] > 0.9:
            pts = _wire_to_polygon_2d(BRepTools.OuterWire_s(cand.face), cand.face)
            if len(pts) >= 3:
                fp = Polygon(pts)
                if not fp.is_valid:
                    fp = fp.buffer(0)
                if isinstance(fp, Polygon) and not fp.is_empty and fp.area > 1.0:
                    floor_polys.append((cand, fp))

    visited_uc: set[int] = set()
    for fid in sorted(blocked_overhang_faces.keys()):
        if fid in visited_uc:
            continue
        comp_fids: list[int] = []
        queue = [fid]
        visited_uc.add(fid)
        while queue:
            cur = queue.pop(0)
            comp_fids.append(cur)
            for nb in face_adj.get(cur, set()):
                if nb in blocked_overhang_faces and nb not in visited_uc:
                    visited_uc.add(nb)
                    queue.append(nb)

        comp_recs = [blocked_overhang_faces[i][0] for i in comp_fids]
        comp_samples = [sp for i in comp_fids for sp in blocked_overhang_faces[i][2]]
        comp_blocked_sets = [set(blocked_overhang_faces[i][1]) for i in comp_fids]
        comp_samples_n = [sn for i in comp_fids for sn in blocked_overhang_faces[i][3]]
        merged_blocked = [ax for ax in ("+Z", "-Z", "+X", "-X", "+Y", "-Y") if all(ax in s for s in comp_blocked_sets)]
        if "+Z" not in merged_blocked:
            merged_blocked.insert(0, "+Z")
        if "-Z" not in merged_blocked:
            merged_blocked.insert(1, "-Z")

        # Find shadowed +Z cavity floor directly beneath this undercut component
        z_comp_min = min(r.bbox.z_min for r in comp_recs)
        cavity_floor: _FaceRecord | None = None
        cavity_floor_poly: Polygon | None = None
        from shapely.geometry import Point as _ShapelyPoint

        for cand, fp in sorted(floor_polys, key=lambda item: -item[0].center[2]):
            if cand.center[2] > z_comp_min + 0.05:
                continue
            if any(fp.buffer(0.25).contains(_ShapelyPoint(float(sp[0]), float(sp[1]))) for sp in comp_samples):
                cavity_floor = cand
                cavity_floor_poly = fp
                break

        # If not paired yet, check bbox containment fallback
        if cavity_floor is None:
            for cand, fp in sorted(floor_polys, key=lambda item: -item[0].center[2]):
                if cand.center[2] < z_comp_min + 0.05:
                    if any(
                        cand.bbox.x_min - 0.1 <= sp[0] <= cand.bbox.x_max + 0.1
                        and cand.bbox.y_min - 0.1 <= sp[1] <= cand.bbox.y_max + 0.1
                        for sp in comp_samples
                    ):
                        cavity_floor = cand
                        cavity_floor_poly = fp
                        break

        neck_w: float | None = None
        cavity_w: float | None = None
        overhang_d: float | None = None
        reg_bbox = BoundingBox(
            x_min=min(r.bbox.x_min for r in comp_recs),
            x_max=max(r.bbox.x_max for r in comp_recs),
            y_min=min(r.bbox.y_min for r in comp_recs),
            y_max=max(r.bbox.y_max for r in comp_recs),
            z_min=min(r.bbox.z_min for r in comp_recs),
            z_max=max(r.bbox.z_max for r in comp_recs),
        )
        uc_center = reg_bbox.center

        if cavity_floor is not None and cavity_floor_poly is not None:
            cavity_w = round(min(cavity_floor.bbox.dx, cavity_floor.bbox.dy), 4)
            # Sample dense grid inside cavity floor polygon to measure exact unshadowed neck width
            fx0, fy0, fx1, fy1 = cavity_floor_poly.bounds
            fz = cavity_floor.center[2] + 0.05
            gxs = np.linspace(fx0 + 0.25, fx1 - 0.25, 22)
            gys = np.linspace(fy0 + 0.25, fy1 - 0.25, 22)
            unblocked_xy: list[tuple[float, float]] = []
            for gx in gxs:
                for gy in gys:
                    if cavity_floor_poly.contains(_ShapelyPoint(float(gx), float(gy))):
                        if len(_ray_hits(intersector, np.array([gx, gy, fz]), np.array([0.0, 0.0, 1.0]))) == 0:
                            unblocked_xy.append((float(gx), float(gy)))
            if unblocked_xy:
                ux = [p[0] for p in unblocked_xy]
                uy = [p[1] for p in unblocked_xy]
                neck_w = round(min(max(ux) - min(ux), max(uy) - min(uy)), 4)

            # Refine neck width from exact vertical neck walls above the overhang component
            z_comp_max = max(r.bbox.z_max for r in comp_recs)
            neck_walls = [
                r
                for r in records
                if r.surf_type == GeomAbs_Plane
                and abs(r.normal[2]) <= 0.1
                and r.bbox.z_max >= z_max - 0.05
                and r.bbox.z_min <= z_comp_max + 0.15
                and cavity_floor.bbox.x_min <= r.center[0] <= cavity_floor.bbox.x_max
                and cavity_floor.bbox.y_min <= r.center[1] <= cavity_floor.bbox.y_max
            ]
            if len(neck_walls) >= 2:
                xs_w = [w.center[0] for w in neck_walls if abs(w.normal[0]) > 0.9]
                ys_w = [w.center[1] for w in neck_walls if abs(w.normal[1]) > 0.9]
                cand_dims = []
                if len(xs_w) >= 2:
                    cand_dims.append(max(xs_w) - min(xs_w))
                if len(ys_w) >= 2:
                    cand_dims.append(max(ys_w) - min(ys_w))
                if cand_dims:
                    neck_w = round(min(cand_dims), 4)
            elif any(r.surf_type == GeomAbs_Cone for r in comp_recs) and cavity_w is not None:
                # Also inspect conical dovetail top vs bottom radii/diameters
                cone_rads = []
                for cr in comp_recs:
                    if cr.surf_type == GeomAbs_Cone and cr.axis_origin and cr.axis_direction:
                        _, _, rmin_c, rmax_c = _face_axial_and_radial_bounds(
                            cr.face, np.array(cr.axis_origin), np.array(cr.axis_direction)
                        )
                        cone_rads.append((rmin_c, rmax_c))
                if cone_rads and neck_w is None:
                    neck_w = round(2.0 * min(a for a, _ in cone_rads), 4)

            if neck_w is not None and cavity_w is not None and cavity_w > neck_w:
                overhang_d = round(0.5 * (cavity_w - neck_w), 4)

            reg_bbox = BoundingBox(
                x_min=min(reg_bbox.x_min, cavity_floor.bbox.x_min),
                x_max=max(reg_bbox.x_max, cavity_floor.bbox.x_max),
                y_min=min(reg_bbox.y_min, cavity_floor.bbox.y_min),
                y_max=max(reg_bbox.y_max, cavity_floor.bbox.y_max),
                z_min=cavity_floor.bbox.z_min,
                z_max=reg_bbox.z_max,
            )
            uc_center = reg_bbox.center
            for p in pockets:
                if abs(p.z_bottom - cavity_floor.center[2]) < 0.05 and cavity_floor_poly.buffer(0.5).contains(
                    _ShapelyPoint(p.center[0], p.center[1])
                ):
                    p.accessible_from = []

        # Side grooves / necks (e.g. a stepped tower) are blocked from every single cardinal axis
        # yet each point sees daylight sideways. Only call the undercut 3+2-reachable if EVERY
        # overhang sample and shadowed floor sample has an unobstructed sight line within the
        # rotary envelope; sealed cavities, dovetails and raceways keep failing this.
        reach_samples = list(comp_samples_n)
        if cavity_floor is not None and cavity_floor_poly is not None:
            fx0, fy0, fx1, fy1 = cavity_floor_poly.bounds
            fz_r = cavity_floor.center[2] + 0.15
            up = np.array([0.0, 0.0, 1.0])
            for gx in np.linspace(fx0 + 0.25, fx1 - 0.25, 12):
                for gy in np.linspace(fy0 + 0.25, fy1 - 0.25, 12):
                    pt = np.array([gx, gy, fz_r])
                    if not cavity_floor_poly.contains(_ShapelyPoint(float(gx), float(gy))):
                        continue
                    n_up = len(_ray_hits(intersector, pt, up))
                    # Even, non-zero hit count: shadowed free space. Odd: point is inside material.
                    if n_up > 0 and n_up % 2 == 0:
                        reach_samples.append((pt, up))
        uc_reachable_3plus2 = _samples_reachable_3plus2(intersector, reach_samples)

        has_conical = any(r.surf_type == GeomAbs_Cone for r in comp_recs)
        has_curved = any(
            r.surf_type in (GeomAbs_Torus, GeomAbs_Cylinder, GeomAbs_BSplineSurface, GeomAbs_Sphere, GeomAbs_SurfaceOfRevolution)
            for r in comp_recs
        )
        kind_tag = "conical dovetail / " if has_conical else ("non-planar " if has_curved else "")
        desc = f"Internal {kind_tag}overhanging cavity / undercut blocked from +Z and -Z"
        if neck_w is not None and cavity_w is not None:
            desc = f"Internal {kind_tag}undercut cavity (neck {neck_w:.1f}mm < cavity {cavity_w:.1f}mm) blocked from +Z/-Z"

        undercuts.append(
            UndercutFeature(
                undercut_id=f"undercut_{len(undercuts) + 1}",
                description=desc,
                region_bbox=reg_bbox,
                center=uc_center,
                neck_width_mm=neck_w,
                cavity_width_mm=cavity_w,
                overhang_depth_mm=overhang_d,
                blocked_axes=merged_blocked,
                requires_5_axis=True,
                is_unmachinable_3_axis=True,
                is_reachable_3plus2=uc_reachable_3plus2,
            )
        )

    # 2. Emit UndercutFeature for angled 5-axis holes and completely blocked cardinal holes
    for h in holes:
        if h.is_angled:
            out_dir = _normalize(-np.array(h.axis_direction, dtype=float))
            b_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(out_dir[2])))))
            probe_pt = np.array(h.center, dtype=float) + (0.5 * max(0.5, h.depth_mm) + 0.15) * out_dir
            clear_out = len(_ray_hits(intersector, probe_pt, out_dir)) == 0
            reachable_3plus2 = bool(clear_out and (-35.0 <= b_deg <= 120.0))
            undercuts.append(
                UndercutFeature(
                    undercut_id=f"undercut_{len(undercuts) + 1}",
                    description=(
                        f"Angled 5-axis hole {h.hole_id} (Ø{h.diameter_mm:.1f}mm, "
                        f"tilt {h.tilt_from_cardinal_deg:.1f}° from cardinal)"
                    ),
                    center=h.center,
                    blocked_axes=["+Z", "-Z", "+X", "-X", "+Y", "-Y"],
                    requires_5_axis=True,
                    is_unmachinable_3_axis=True,
                    is_reachable_3plus2=reachable_3plus2,
                )
            )
        elif not h.accessible_from:
            undercuts.append(
                UndercutFeature(
                    undercut_id=f"undercut_{len(undercuts) + 1}",
                    description=f"Inaccessible internal hole {h.hole_id} (Ø{h.diameter_mm:.1f}mm) blocked at both ends",
                    center=h.center,
                    blocked_axes=["+Z", "-Z", "+X", "-X", "+Y", "-Y"],
                    requires_5_axis=True,
                    is_unmachinable_3_axis=True,
                    is_reachable_3plus2=False,
                )
            )

    # 3. Check if any 3-axis pocket or hole requires a non-+Z cardinal setup
    for p in pockets:
        if p.accessible_from and "+Z" not in p.accessible_from:
            for ax in p.accessible_from:
                if ax != "ANGLED" and ax not in extra_axes:
                    extra_axes.append(ax)
    for h in holes:
        if not h.is_angled and h.accessible_from and "+Z" not in h.accessible_from:
            for ax in h.accessible_from:
                if ax != "ANGLED" and ax not in extra_axes:
                    extra_axes.append(ax)

    requires_multi_setup = len(extra_axes) > 0
    accessible_axes = ["+Z"] + extra_axes

    deduped_undercuts: list[UndercutFeature] = []
    seen_uc_descs: set[str] = set()
    for uc in undercuts:
        if uc.description in seen_uc_descs:
            continue
        seen_uc_descs.add(uc.description)
        uc.undercut_id = f"undercut_{len(deduped_undercuts) + 1}"
        deduped_undercuts.append(uc)

    return deduped_undercuts, requires_multi_setup, accessible_axes


# ---------------------------------------------------------------------------
# Rotational Symmetry & Lathe Profile
# ---------------------------------------------------------------------------


def _analyze_rotational_symmetry(
    records: list[_FaceRecord],
    total_area_mm2: float,
    intersector: IntCurvesFace_ShapeIntersector | None = None,
) -> tuple[float, bool, Vector3 | None, list[Point2D]]:
    if total_area_mm2 <= 1e-6:
        return 0.0, False, None, []

    # Candidate revolution axes from revolved surfaces
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for rec in records:
        if rec.surf_type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution):
            if rec.axis_origin is not None and rec.axis_direction is not None:
                pt = np.array(rec.axis_origin, dtype=float)
                dr = _canonical_unit_dir(np.array(rec.axis_direction, dtype=float))
                if not any(_lines_coaxial(cp, cd, pt, dr) for cp, cd in candidates):
                    candidates.append((pt, dr))

    if not candidates:
        return 0.0, False, None, []

    best_score = 0.0
    best_axis: tuple[np.ndarray, np.ndarray] | None = None

    for ax_pt, ax_dir in candidates:
        coaxial_curved_area = 0.0
        coaxial_plane_area = 0.0
        for rec in records:
            if rec.surf_type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution):
                if rec.axis_origin is not None and rec.axis_direction is not None:
                    if _lines_coaxial(ax_pt, ax_dir, np.array(rec.axis_origin), np.array(rec.axis_direction)):
                        coaxial_curved_area += rec.area_mm2
            elif rec.surf_type == GeomAbs_Sphere and rec.axis_origin is not None:
                if _point_to_line_dist(np.array(rec.axis_origin), ax_pt, ax_dir) <= 0.08:
                    coaxial_curved_area += rec.area_mm2
            elif rec.surf_type == GeomAbs_Plane:
                if abs(float(np.dot(np.array(rec.normal), ax_dir))) >= 0.995:
                    ow = BRepTools.OuterWire_s(rec.face)
                    is_circ, _ = _wire_is_circular_for_axis(ow, rec.face, ax_pt, ax_dir)
                    if is_circ:
                        coaxial_plane_area += rec.area_mm2

        score = min(1.0, (coaxial_curved_area + coaxial_plane_area) / total_area_mm2)
        if score > best_score:
            best_score = score
            best_axis = (ax_pt, ax_dir)

    score_rounded = round(best_score, 4)
    is_sym = score_rounded >= 0.75
    if not is_sym or best_axis is None:
        return score_rounded, False, None, []

    ax_pt, ax_dir = best_axis
    # Build (axial_pos_mm, outer_radius_mm) lathe profile from exterior turned OD surfaces ONLY
    face_intervals: list[tuple[float, float, list[tuple[float, float]]]] = []
    for rec in records:
        if rec.axis_origin is None or rec.axis_direction is None:
            continue
        if not _lines_coaxial(ax_pt, ax_dir, np.array(rec.axis_origin), np.array(rec.axis_direction)):
            continue
        if rec.surf_type == GeomAbs_Cylinder and rec.is_concave:
            continue

        bf_s = BRepGProp_Face(rec.face)
        su1, su2, sv1, sv2 = BRepTools.UVBounds_s(rec.face)
        spnt = gp_Pnt()
        snvec = gp_Vec()
        bf_s.Normal(0.5 * (su1 + su2), 0.5 * (sv1 + sv2), spnt, snvec)
        if snvec.Magnitude() > 1e-9:
            snvec.Normalize()
            s_pt = np.array([spnt.X(), spnt.Y(), spnt.Z()], dtype=float)
            s_norm = np.array([snvec.X(), snvec.Y(), snvec.Z()], dtype=float)
            rad_dir = s_pt - ax_pt
            rad_dir = rad_dir - float(np.dot(rad_dir, ax_dir)) * ax_dir
            rad_mag = float(np.linalg.norm(rad_dir))
            if rad_mag > 1e-6:
                rad_u = rad_dir / rad_mag
                if float(np.dot(s_norm, rad_u)) <= 0.05:
                    continue
                if intersector is not None and len(_ray_hits(intersector, s_pt + 0.05 * rad_u, rad_u)) > 0:
                    continue
            elif rec.is_concave:
                continue
        elif rec.is_concave:
            continue

        if rec.surf_type == GeomAbs_Cylinder:
            s_lo, s_hi, _, _ = _face_axial_and_radial_bounds(
                rec.face,
                np.array([0.0, 0.0, 0.0], dtype=float) if abs(ax_dir[2]) >= 0.99 else ax_pt,
                np.array([0.0, 0.0, 1.0], dtype=float) if abs(ax_dir[2]) >= 0.99 else ax_dir,
            )
            r = round(rec.radius_mm, 4)
            z_hi_r, z_lo_r = round(s_hi, 4), round(s_lo, 4)
            face_intervals.append((z_hi_r, z_lo_r, [(z_hi_r, r), (z_lo_r, r)]))
        elif rec.surf_type in (GeomAbs_Cone, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution):
            surf = BRepAdaptor_Surface(rec.face, True)
            u1, u2, v1, v2 = BRepTools.UVBounds_s(rec.face)
            um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
            n_samp = 2 if rec.surf_type == GeomAbs_Cone else 5
            ref_pt = np.array([0.0, 0.0, 0.0], dtype=float) if abs(ax_dir[2]) >= 0.99 else ax_pt
            ref_dir = np.array([0.0, 0.0, 1.0], dtype=float) if abs(ax_dir[2]) >= 0.99 else ax_dir

            def _eval_curve(pts_raw: list[gp_Pnt]) -> list[tuple[float, float]]:
                out: list[tuple[float, float]] = []
                for pt in pts_raw:
                    pv = np.array([pt.X(), pt.Y(), pt.Z()], dtype=float)
                    diff = pv - ref_pt
                    axial = float(np.dot(diff, ref_dir))
                    radial = float(np.linalg.norm(diff - axial * ref_dir))
                    out.append((round(axial, 4), round(radial, 4)))
                return out

            v_pts = _eval_curve([surf.Value(um, float(v)) for v in np.linspace(v1, v2, n_samp)])
            u_pts = _eval_curve([surf.Value(float(u), vm) for u in np.linspace(u1, u2, n_samp)])
            v_span = max(z for z, _ in v_pts) - min(z for z, _ in v_pts)
            u_span = max(z for z, _ in u_pts) - min(z for z, _ in u_pts)
            chosen = v_pts if v_span >= u_span else u_pts
            if chosen[0][0] < chosen[-1][0]:
                chosen.reverse()
            z_hi_r = max(z for z, _ in chosen)
            z_lo_r = min(z for z, _ in chosen)
            face_intervals.append((z_hi_r, z_lo_r, chosen))

    # Filter out shadowed/interior intervals that sit strictly below max_r(z) of overlapping outer OD intervals
    filtered_intervals: list[tuple[float, float, list[tuple[float, float]]]] = []
    for i, (zhi_i, zlo_i, pts_i) in enumerate(face_intervals):
        r_max_i = max(r for _, r in pts_i)
        is_shadowed = False
        for j, (zhi_j, zlo_j, pts_j) in enumerate(face_intervals):
            if i == j:
                continue
            # Check if interval j completely covers [zlo_i, zhi_i] with strictly larger radius
            if zhi_j >= zhi_i - 0.05 and zlo_j <= zlo_i + 0.05:
                r_min_j = min(r for _, r in pts_j)
                if r_min_j > r_max_i + 0.05:
                    is_shadowed = True
                    break
        if not is_shadowed:
            filtered_intervals.append((zhi_i, zlo_i, pts_i))

    # Deduplicate split half-cylinders / split identical intervals and order from nose Z=0 to chuck Z=-dz
    unique_intervals: list[tuple[float, float, list[tuple[float, float]]]] = []
    for zhi, zlo, pts in filtered_intervals:
        if any(
            abs(zhi - uzhi) < 1e-3 and abs(zlo - uzlo) < 1e-3 and abs(pts[0][1] - upts[0][1]) < 1e-3
            for uzhi, uzlo, upts in unique_intervals
        ):
            continue
        unique_intervals.append((zhi, zlo, pts))

    unique_intervals.sort(key=lambda iv: (-iv[0], -iv[1]))
    profile_pts: list[tuple[float, float]] = [pt for _, _, pts in unique_intervals for pt in pts]
    if profile_pts:
        max_ax = max(z_val for z_val, _ in profile_pts)
        if abs(ax_dir[2]) < 0.99 or abs(max_ax) > 1e-4:
            profile_pts = [(round(z_val - max_ax, 4), r_val) for z_val, r_val in profile_pts]

    deduped: list[Point2D] = []
    for z_val, r_val in profile_pts:
        if not deduped or abs(z_val - deduped[-1][0]) > 1e-3 or abs(r_val - deduped[-1][1]) > 1e-3:
            deduped.append((z_val, r_val))

    return score_rounded, True, _round_vec3(ax_dir), deduped


# ---------------------------------------------------------------------------
# Optimal Canonical MCS Rotation Selection
# ---------------------------------------------------------------------------


def _rotation_matrix_from_axes(x_ax: np.ndarray, y_ax: np.ndarray, z_ax: np.ndarray) -> tuple[np.ndarray, gp_Trsf]:
    x_u = _normalize(x_ax)
    z_u = _normalize(z_ax)
    x_u = _normalize(x_u - float(np.dot(x_u, z_u)) * z_u)
    y_u = _normalize(np.cross(z_u, x_u))
    R = np.vstack([x_u, y_u, z_u])
    src = gp_Ax3(
        gp_Pnt(0.0, 0.0, 0.0),
        gp_Dir(float(z_u[0]), float(z_u[1]), float(z_u[2])),
        gp_Dir(float(x_u[0]), float(x_u[1]), float(x_u[2])),
    )
    dst = gp_Ax3(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0), gp_Dir(1.0, 0.0, 0.0))
    trsf = gp_Trsf()
    trsf.SetTransformation(dst, src)
    return R, trsf


def _identity_rotation_4x4() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _score_prismatic_z_dir(
    d: np.ndarray,
    raw_solid: TopoDS_Shape,
    raw_records: list[_FaceRecord],
    raw_intersector: IntCurvesFace_ShapeIntersector,
) -> float:
    """Score how favorable raw direction `d` is as Canonical +Z setup axis."""
    d_u = _normalize(d)
    score = 0.0

    vexp = TopExp_Explorer(raw_solid, TopAbs_VERTEX)
    projs: list[float] = []
    while vexp.More():
        p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
        projs.append(float(np.dot(np.array([p.X(), p.Y(), p.Z()], dtype=float), d_u)))
        vexp.Next()
    d_min, d_max = (min(projs), max(projs)) if projs else (-10.0, 10.0)
    span_d = max(1e-3, d_max - d_min)

    for rec in raw_records:
        if rec.surf_type != GeomAbs_Plane:
            continue
        nd = float(np.dot(np.array(rec.normal, dtype=float), d_u))
        pos = float(np.dot(np.array(rec.center, dtype=float), d_u))
        if nd >= 0.99 and d_min + 0.05 < pos < d_max - 0.05:
            # Only count as accessible pocket/deck from +d if open (unblocked) along +d!
            samples = _face_sample_points(rec.face, rec.normal, max_samples=6)
            if any(len(_ray_hits(raw_intersector, sp, d_u)) == 0 for sp in samples):
                score += 2.0 + min(2.0, rec.area_mm2 / 1000.0)

    cyls = [
        r
        for r in raw_records
        if r.surf_type == GeomAbs_Cylinder
        and r.is_concave
        and r.axis_origin is not None
        and r.axis_direction is not None
        and abs(float(np.dot(np.array(r.axis_direction, dtype=float), d_u))) >= 0.995
    ]
    axis_groups: list[tuple[np.ndarray, list[_FaceRecord]]] = []
    for rec in cyls:
        p = np.array(rec.axis_origin, dtype=float)
        placed = False
        for gp_pt, grp in axis_groups:
            if _point_to_line_dist(p, gp_pt, d_u) <= 0.08:
                grp.append(rec)
                placed = True
                break
        if not placed:
            axis_groups.append((p, [rec]))

    for gp_pt, grp in axis_groups:
        seg_bounds: list[tuple[float, float, float]] = []
        for rec in grp:
            s0, s1, _, _ = _face_axial_and_radial_bounds(rec.face, gp_pt, d_u)
            seg_bounds.append((s0, s1, rec.radius_mm))
        if not seg_bounds:
            continue
        s_lo = min(a for a, _, _ in seg_bounds)
        s_hi = max(b for _, b, _ in seg_bounds)
        pt_hi = gp_pt + s_hi * d_u
        pt_lo = gp_pt + s_lo * d_u
        open_hi = len(_ray_hits(raw_intersector, pt_hi + 0.05 * d_u, d_u)) == 0
        open_lo = len(_ray_hits(raw_intersector, pt_lo - 0.05 * d_u, -d_u)) == 0

        r_hi = (
            max(r for _, b, r in seg_bounds if abs(b - s_hi) < 0.25)
            if any(abs(b - s_hi) < 0.25 for _, b, _ in seg_bounds)
            else seg_bounds[0][2]
        )
        r_lo = (
            max(r for a, _, r in seg_bounds if abs(a - s_lo) < 0.25)
            if any(abs(a - s_lo) < 0.25 for a, _, _ in seg_bounds)
            else seg_bounds[0][2]
        )

        if open_hi and r_hi > r_lo + 0.15:
            score += 5.0
        elif open_hi and not open_lo:
            score += 2.5
        elif open_hi and open_lo:
            score += 1.0
            for rec in raw_records:
                if (
                    rec.surf_type == GeomAbs_Cone
                    and rec.is_concave
                    and rec.axis_origin is not None
                    and rec.axis_direction is not None
                    and abs(float(np.dot(np.array(rec.axis_direction, dtype=float), d_u))) >= 0.995
                    and _point_to_line_dist(np.array(rec.axis_origin, dtype=float), gp_pt, d_u) <= 0.08
                ):
                    c_lo, c_hi, _, _ = _face_axial_and_radial_bounds(rec.face, gp_pt, d_u)
                    if abs(c_lo - s_hi) <= 0.2 or c_hi >= s_hi:
                        score += 1.5
                        break

    score -= 0.01 * span_d
    score += 0.005 * float(d_u[2])
    return score


def _choose_mcs_rotation(
    raw_solid: TopoDS_Shape,
    raw_bbox: BoundingBox,
    raw_obb: OrientedBoundingBox,
    raw_records: list[_FaceRecord],
    total_area_mm2: float,
    raw_intersector: IntCurvesFace_ShapeIntersector,
) -> tuple[np.ndarray, list[list[float]], gp_Trsf | None]:
    """Return (R_3x3, mcs_rotation_matrix_4x4, optional_gp_Trsf) to orient part into Canonical MCS."""
    _, is_rot_sym, rot_axis, _ = _analyze_rotational_symmetry(raw_records, total_area_mm2)
    if is_rot_sym and rot_axis is not None:
        ax_pt = np.array([0.0, 0.0, 0.0], dtype=float)
        ax_dir = _canonical_unit_dir(np.array(rot_axis, dtype=float))
        for rec in raw_records:
            if (
                rec.surf_type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution)
                and rec.axis_origin is not None
                and rec.axis_direction is not None
                and abs(float(np.dot(np.array(rec.axis_direction, dtype=float), ax_dir))) >= 0.995
            ):
                ax_pt = np.array(rec.axis_origin, dtype=float)
                break

        axial_r_pts: list[tuple[float, float]] = []
        for rec in raw_records:
            if rec.is_concave or rec.axis_origin is None or rec.axis_direction is None:
                continue
            if not _lines_coaxial(ax_pt, ax_dir, np.array(rec.axis_origin), np.array(rec.axis_direction)):
                continue
            if rec.surf_type in (GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Torus, GeomAbs_SurfaceOfRevolution):
                s0, s1, _, rmax_f = _face_axial_and_radial_bounds(rec.face, ax_pt, ax_dir)
                axial_r_pts.append((s0, rmax_f))
                axial_r_pts.append((s1, rmax_f))

        if axial_r_pts:
            s_min = min(s for s, _ in axial_r_pts)
            s_max = max(s for s, _ in axial_r_pts)
            span = max(1e-3, s_max - s_min)
            r_lo = max(r for s, r in axial_r_pts if s <= s_min + 0.15 * span)
            r_hi = max(r for s, r in axial_r_pts if s >= s_max - 0.15 * span)
            if r_hi > r_lo + 0.05:
                z_ax = -ax_dir
            elif r_lo > r_hi + 0.05:
                z_ax = ax_dir
            else:
                bore_s: list[float] = []
                for rec in raw_records:
                    if rec.is_concave and rec.surf_type == GeomAbs_Cylinder and rec.axis_origin and rec.axis_direction:
                        if _lines_coaxial(ax_pt, ax_dir, np.array(rec.axis_origin), np.array(rec.axis_direction)):
                            bs0, bs1, _, _ = _face_axial_and_radial_bounds(rec.face, ax_pt, ax_dir)
                            bore_s.extend([bs0, bs1])
                if bore_s:
                    open_hi = max(bore_s) >= s_max - 0.2 and min(bore_s) > s_min + 0.2
                    open_lo = min(bore_s) <= s_min + 0.2 and max(bore_s) < s_max - 0.2
                    z_ax = (
                        -ax_dir
                        if (open_lo and not open_hi)
                        else (ax_dir if open_hi else (ax_dir if ax_dir[2] >= 0 else -ax_dir))
                    )
                else:
                    z_ax = ax_dir if ax_dir[2] >= 0 else -ax_dir
        else:
            z_ax = ax_dir if ax_dir[2] >= 0 else -ax_dir

        if z_ax[2] >= 0.9999:
            return np.eye(3, dtype=float), _identity_rotation_4x4(), None

        cand_x = np.array([0.0, 1.0, 0.0], dtype=float) if abs(z_ax[0]) > 0.9 else np.array([1.0, 0.0, 0.0], dtype=float)
        x_ax = _normalize(cand_x - float(np.dot(cand_x, z_ax)) * z_ax)
        y_ax = _normalize(np.cross(z_ax, x_ax))
        R, trsf = _rotation_matrix_from_axes(x_ax, y_ax, z_ax)
        return R, _trsf_to_matrix4(trsf), trsf

    obb_axes = [_normalize(np.array(a, dtype=float)) for a in raw_obb.axes]
    is_obb_cardinal = all(
        max(abs(float(ax[0])), abs(float(ax[1])), abs(float(ax[2]))) >= 0.9999 for ax in obb_axes
    )

    sheet_normal: np.ndarray | None = None
    if raw_obb.min_dimension_mm <= 6.5 and total_area_mm2 > 1e-6:
        planar_recs = sorted(
            [r for r in raw_records if r.surf_type == GeomAbs_Plane and r.area_mm2 > 1.0],
            key=lambda r: r.area_mm2,
            reverse=True,
        )
        for i in range(min(6, len(planar_recs))):
            f1 = planar_recs[i]
            n1 = np.array(f1.normal, dtype=float)
            c1 = np.array(f1.center, dtype=float)
            for j in range(i + 1, min(10, len(planar_recs))):
                f2 = planar_recs[j]
                n2 = np.array(f2.normal, dtype=float)
                if float(np.dot(n1, n2)) > -0.99:
                    continue
                c2 = np.array(f2.center, dtype=float)
                dist = abs(float(np.dot(c1 - c2, n1)))
                area_ratio = min(f1.area_mm2, f2.area_mm2) / max(f1.area_mm2, f2.area_mm2)
                pair_frac = (f1.area_mm2 + f2.area_mm2) / total_area_mm2
                if 0.3 <= dist <= 6.0 and area_ratio >= 0.85 and pair_frac >= 0.55:
                    if abs(f1.area_mm2 - f2.area_mm2) > 10.0:
                        sheet_normal = n1 if f1.area_mm2 < f2.area_mm2 else n2
                    else:
                        sheet_normal = n1 if n1[2] >= n2[2] else n2
                    break
            if sheet_normal is not None:
                break

    if is_obb_cardinal:
        if sheet_normal is not None:
            if abs(sheet_normal[2]) >= 0.99:
                score_pos = _score_prismatic_z_dir(np.array([0.0, 0.0, 1.0]), raw_solid, raw_records, raw_intersector)
                score_neg = _score_prismatic_z_dir(np.array([0.0, 0.0, -1.0]), raw_solid, raw_records, raw_intersector)
                if score_pos >= score_neg - 0.5:
                    return np.eye(3, dtype=float), _identity_rotation_4x4(), None
        else:
            score_pos = _score_prismatic_z_dir(np.array([0.0, 0.0, 1.0]), raw_solid, raw_records, raw_intersector)
            score_neg = _score_prismatic_z_dir(np.array([0.0, 0.0, -1.0]), raw_solid, raw_records, raw_intersector)
            has_z_activity = any(
                r.surf_type == GeomAbs_Cylinder
                and r.is_concave
                and r.axis_direction is not None
                and abs(r.axis_direction[2]) >= 0.99
                for r in raw_records
            ) or any(
                r.surf_type == GeomAbs_Plane
                and abs(r.normal[2]) >= 0.99
                and raw_bbox.z_min + 0.05 < r.center[2] < raw_bbox.z_max - 0.05
                for r in raw_records
            )
            if has_z_activity and score_pos >= score_neg - 0.5:
                return np.eye(3, dtype=float), _identity_rotation_4x4(), None
            if not has_z_activity:
                best_other = max(
                    _score_prismatic_z_dir(np.array(ax, dtype=float), raw_solid, raw_records, raw_intersector)
                    for ax in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
                )
                if best_other <= score_pos + 0.5:
                    return np.eye(3, dtype=float), _identity_rotation_4x4(), None

    if sheet_normal is not None:
        best_k = int(np.argmax([abs(float(np.dot(ax, sheet_normal))) for ax in obb_axes]))
        z_ax = _normalize(sheet_normal)
        rem_axes = [obb_axes[i] for i in range(3) if i != best_k]
    else:
        signed_cands = [ax for base in obb_axes for ax in (base, -base)]
        scored = [
            (_score_prismatic_z_dir(c, raw_solid, raw_records, raw_intersector), idx, c)
            for idx, c in enumerate(signed_cands)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        _, win_idx, z_ax = scored[0]
        win_base_idx = win_idx // 2
        rem_axes = [obb_axes[i] for i in range(3) if i != win_base_idx]

    spans = []
    for r_ax in rem_axes:
        r_u = _normalize(r_ax - float(np.dot(r_ax, z_ax)) * z_ax)
        vexp = TopExp_Explorer(raw_solid, TopAbs_VERTEX)
        vals: list[float] = []
        while vexp.More():
            p = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vexp.Current()))
            vals.append(float(np.dot(np.array([p.X(), p.Y(), p.Z()], dtype=float), r_u)))
            vexp.Next()
        spans.append((max(vals) - min(vals) if vals else 0.0, r_u))
    spans.sort(key=lambda item: item[0], reverse=True)
    x_ax = spans[0][1]
    if x_ax[0] < -0.5 or (abs(x_ax[0]) <= 0.5 and x_ax[1] < 0.0):
        x_ax = -x_ax
    y_ax = _normalize(np.cross(z_ax, x_ax))

    if z_ax[2] >= 0.9999 and x_ax[0] >= 0.9999:
        return np.eye(3, dtype=float), _identity_rotation_4x4(), None

    R, trsf = _rotation_matrix_from_axes(x_ax, y_ax, z_ax)
    return R, _trsf_to_matrix4(trsf), trsf


def _promote_internal_threads_to_holes(
    holes: list[HoleFeature],
    threaded_holes: list[ThreadedHoleFeature],
) -> list[HoleFeature]:
    """Promote detected internal modeled threads into machinable tapped HoleFeature entries."""
    promoted = list(holes)
    for th in threaded_holes:
        if not th.is_internal:
            continue
        th_pt = np.array(th.center, dtype=float)
        th_dir = _canonical_unit_dir(np.array(th.axis_direction, dtype=float))
        callout = th.standard_guess or f"M{th.major_diameter_mm:.1f}x{th.pitch_mm:.2f}"
        tilt_deg = _tilt_from_cardinal_deg(th_dir)
        is_angled = tilt_deg > 5.2 or th.accessible_from == ["ANGLED"]

        # Enrich an existing coaxial overlapping hole if already present; else append a new tapped hole
        matched = False
        for h in promoted:
            h_pt = np.array(h.center, dtype=float)
            h_dir = _canonical_unit_dir(np.array(h.axis_direction, dtype=float))
            if _lines_coaxial(h_pt, h_dir, th_pt, th_dir, dist_tol=0.15):
                axial_sep = abs(float(np.dot(h_pt - th_pt, th_dir)))
                if axial_sep < 0.5 * (h.depth_mm + th.depth_mm) - 0.1:
                    h.hole_type = "tapped"
                    h.thread_callout = callout
                    matched = True
                    break
        if matched:
            continue

        half_z = 0.5 * th.depth_mm * abs(float(th_dir[2]))
        promoted.append(
            HoleFeature(
                hole_id=f"hole_{len(promoted) + 1}",
                center=th.center,
                axis_direction=th.axis_direction,
                diameter_mm=round(th.minor_diameter_mm, 4),
                depth_mm=round(th.depth_mm, 4),
                is_through=th.is_through,
                hole_type="tapped",
                thread_callout=callout,
                z_top=round(th.center[2] + half_z, 4),
                z_bottom=round(th.center[2] - half_z, 4),
                accessible_from=list(th.accessible_from),
                is_angled=is_angled,
                tilt_from_cardinal_deg=tilt_deg,
            )
        )

    promoted.sort(
        key=lambda h: (
            h.hole_type,
            round(h.diameter_mm, 2),
            round(h.center[0], 2),
            round(h.center[1], 2),
        )
    )
    for idx, h in enumerate(promoted, start=1):
        h.hole_id = f"hole_{idx}"
    return promoted


def _plan_setup_orientations(
    holes: list[HoleFeature],
    pockets: list[PocketFeature],
    threaded_holes: list[ThreadedHoleFeature],
    extra_axes: list[str],
    is_sheet_metal: bool,
    max_setups: int = 4,
) -> tuple[list[str], list[str], bool]:
    """Greedy minimum set-cover over cardinal axes (+Z, -Z, +X, -X, +Y, -Y), up to 4 setups."""
    if is_sheet_metal:
        return ["+Z"], ["+Z"], False

    valid_cardinals = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
    cardinal_set = set(valid_cardinals)
    requirements: list[set[str]] = []

    for h in holes:
        if h.is_angled:
            continue
        axes = {a for a in (h.accessible_from or []) if a in cardinal_set}
        if axes:
            requirements.append(axes)
    for p in pockets:
        axes = {a for a in (p.accessible_from or []) if a in cardinal_set}
        if axes:
            requirements.append(axes)
    for th in threaded_holes:
        if not th.is_internal:
            continue
        axes = {a for a in (th.accessible_from or []) if a in cardinal_set}
        if axes:
            requirements.append(axes)
    for ax in extra_axes:
        if ax in cardinal_set and ax != "+Z":
            # Only add standalone extra_axes (e.g. -Z horizontal recess) if not already represented
            if not any(ax in req and "+Z" not in req for req in requirements):
                requirements.append({ax})

    selected: list[str] = ["+Z"]
    uncovered = [req for req in requirements if "+Z" not in req]

    # Deterministic tie-break order: -Z first, then +X, -X, +Y, -Y
    candidates = ("-Z", "+X", "-X", "+Y", "-Y")
    while uncovered and len(selected) < max_setups:
        best_ax: str | None = None
        best_cover = 0
        for ax in candidates:
            if ax in selected:
                continue
            cnt = sum(1 for req in uncovered if ax in req)
            if cnt > best_cover:
                best_cover = cnt
                best_ax = ax
        if best_ax is None or best_cover == 0:
            break
        selected.append(best_ax)
        uncovered = [req for req in uncovered if best_ax not in req]

    return selected, list(selected), len(selected) > 1


def _detect_3d_sloped_and_filleted_surfaces(
    records: list[_FaceRecord],
    mcs_bbox: BoundingBox,
    hole_consumed_faces: set[int],
    thread_faces: set[int],
    is_sheet_metal: bool,
    is_rot_sym: bool,
) -> tuple[bool, int, float | None]:
    """Detect 3D sloped planar ramps (15° < tilt < 75° from MCS Z) & large 3D blends (R >= 3.0mm)."""
    if is_sheet_metal or is_rot_sym:
        return False, 0, None

    excluded = hole_consumed_faces | thread_faces
    sloped_count = 0
    large_fillets: list[float] = []

    for r in records:
        if r.face_index in excluded or r.area_mm2 < 10.0:
            continue
        if r.surf_type == GeomAbs_Plane:
            nz = min(1.0, abs(float(r.normal[2])))
            tilt_deg = math.degrees(math.acos(nz))
            if 15.0 < tilt_deg < 75.0:
                # Ignore small 45° top/bottom edge-break chamfers (handled separately by top_chamfer_mm)
                is_edge_chamfer = (
                    42.5 <= tilt_deg <= 47.5
                    and r.bbox.dz <= 2.5
                    and (
                        abs(r.bbox.z_max - mcs_bbox.z_max) <= 0.2
                        or abs(r.bbox.z_min - mcs_bbox.z_min) <= 0.2
                    )
                )
                if not is_edge_chamfer:
                    sloped_count += 1
        elif r.surf_type == GeomAbs_Torus and r.minor_radius_mm >= 3.0:
            large_fillets.append(float(r.minor_radius_mm))
        elif (
            r.surf_type == GeomAbs_Cylinder
            and r.radius_mm >= 3.0
            and r.angular_span_deg <= 190.0
            and r.axis_direction is not None
            and abs(float(r.axis_direction[2])) < 0.90
        ):
            large_fillets.append(float(r.radius_mm))

    large_fillet_r = round(max(large_fillets), 4) if large_fillets else None
    has_3d = sloped_count > 0 or large_fillet_r is not None
    return has_3d, sloped_count, large_fillet_r


def _detect_cots_signature_hints(
    records: list[_FaceRecord],
    mcs_bbox: BoundingBox,
    obb: OrientedBoundingBox,
    volume_mm3: float,
    surface_area_mm2: float,
    face_counts: dict[str, int],
    holes: list[HoleFeature],
    pockets: list[PocketFeature],
    undercuts: list[UndercutFeature],
    threaded_holes: list[ThreadedHoleFeature],
    is_sheet_metal: bool,
    is_rot_sym: bool,
    rot_score: float,
    has_knurl: bool,
    body_name: str = "",
    has_radial_shadow_recess: bool = False,
) -> list[str]:
    """Deterministically detect pure B-Rep COTS hardware signatures (balls, bearings, fasteners, washers)."""
    hints: list[str] = []
    if surface_area_mm2 <= 1e-6:
        return hints
    name_low = (body_name or "").strip().lower()

    # 1. Pure sphere -> bearing ball
    sphere_recs = [r for r in records if r.surf_type == GeomAbs_Sphere and r.area_mm2 >= 0.01]
    if sphere_recs:
        sphere_area = sum(r.area_mm2 for r in sphere_recs)
        radii = [r.radius_mm for r in sphere_recs if r.radius_mm > 0.0]
        if (
            radii
            and sphere_area / surface_area_mm2 >= 0.90
            and 0.5 <= min(radii)
            and max(radii) <= 50.0
            and (max(radii) - min(radii)) <= 0.15
        ):
            hints.append("cots_bearing_ball")

    # 2. Standard threaded fasteners (set screws, socket head cap screws)
    ext_threads = [th for th in threaded_holes if not th.is_internal]
    max_dim = max(mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz)
    min_dim = min(mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz)
    # A screw has a round, slender envelope (two smallest extents equal, hex heads within 1.155); a printed or milled
    # block with a threaded boss does not (orbiter adapter 48 x 41 x 14).
    ext_sorted = sorted((mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz))
    round_envelope = ext_sorted[1] <= 1.25 * max(1e-6, ext_sorted[0])
    # Z-symmetry score covers rings/collars standing on Z (5913K61 collar 0.82); the envelope covers screws lying
    # along X/Y (collar screw 0.23). A threaded block fails both (orbiter adapter: 0.03, envelope ratio 2.9).
    if ext_threads and max_dim <= 80.0 and min_dim <= 25.0 and (round_envelope or rot_score >= 0.5):
        # Check for hex socket drive (6 coaxial 60°-span 45° concave cones OR 6-wall small pocket)
        hex_cones = [
            r
            for r in records
            if r.surf_type == GeomAbs_Cone
            and r.is_concave
            and 50.0 <= r.angular_span_deg <= 70.0
            and 35.0 <= r.semi_angle_deg <= 55.0
            and r.radius_mm <= 8.0
        ]
        has_hex_socket = len(hex_cones) >= 6 or any(
            p.width_mm <= 12.0 and p.length_mm <= 14.0 and len(p.boundary_polygon_2d) in (6, 7)
            for p in pockets
        )
        max_th_dia = max(th.major_diameter_mm for th in ext_threads)
        body_od = max(mcs_bbox.dx, mcs_bbox.dy)
        if has_hex_socket or has_knurl or any(th.standard_guess is not None for th in ext_threads):
            hints.append("cots_fastener_screw")
            if body_od > max_th_dia * 1.25:
                hints.append("cots_socket_head_cap_screw")
            elif has_hex_socket:
                hints.append("cots_set_screw")
            if has_knurl:
                hints.append("knurled_fastener_head")
            if has_hex_socket:
                hints.append("hex_socket_drive")

    # 2b. Coil spring (wound wire): B-spline coil turns, <= 2 ground end planes, nothing else, round envelope,
    #     wire fills only a few percent of the bounding box (T8 anti-backlash nut spring: 8 turns, 5.6%).
    bb_vol = max(1e-6, mcs_bbox.dx * mcs_bbox.dy * mcs_bbox.dz)
    spr_ext = sorted((mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz))
    n_free = face_counts.get("bspline", 0) + face_counts.get("offset", 0) + face_counts.get("other", 0)
    n_analytic = sum(face_counts.get(k, 0) for k in ("cylinder", "cone", "torus", "sphere"))
    if (
        n_free >= 4
        and face_counts.get("plane", 0) <= 2
        and n_analytic == 0
        and volume_mm3 / bb_vol <= 0.15
        and (abs(spr_ext[1] - spr_ext[0]) <= 0.05 * spr_ext[1] or abs(spr_ext[2] - spr_ext[1]) <= 0.05 * spr_ext[2])
        and max_dim <= 300.0
    ):
        hints.append("cots_coil_spring")

    # 3. Bearing raceways / sealed bearing rings / extended inner locking rings
    if is_rot_sym:
        body_od = max(mcs_bbox.dx, mcs_bbox.dy)
        has_axial_bore = any(
            h.is_through
            and abs(float(h.axis_direction[2])) >= 0.95
            and h.diameter_mm >= 3.0
            and math.hypot(float(h.center[0]), float(h.center[1])) < 2.0
            for h in holes
        )
        has_off_axis_axial_holes = any(
            abs(float(h.axis_direction[2])) >= 0.95
            and math.hypot(float(h.center[0]), float(h.center[1])) >= 2.0
            for h in holes
        )
        has_toroidal_raceway = any(
            r.surf_type == GeomAbs_Torus
            and r.is_concave
            and r.minor_radius_mm >= 0.8
            and r.angular_span_deg >= 180.0
            and r.axis_direction is not None
            and abs(float(r.axis_direction[2])) >= 0.95
            for r in records
        )
        has_bearing_groove_uc = has_radial_shadow_recess or any(
            "raceway" in u.description.lower() or "face-groove" in u.description.lower()
            for u in undercuts
        )
        has_radial_set_threads = any(
            th.is_internal and abs(float(th.axis_direction[2])) <= 0.25
            for th in threaded_holes
        )

        if (
            not has_off_axis_axial_holes
            and has_axial_bore
            and (has_toroidal_raceway or (has_bearing_groove_uc and mcs_bbox.dz <= 1.25 * body_od))
        ):
            hints.append("cots_bearing_raceway")
            hints.append("cots_bearing_ring")
        if (
            not has_off_axis_axial_holes
            and has_axial_bore
            and has_radial_set_threads
            and mcs_bbox.dz <= 2.0 * body_od
        ):
            hints.append("cots_bearing_inner_ring")
        elif (
            not hints
            and not has_off_axis_axial_holes
            and rot_score >= 0.90
            and has_axial_bore
            and mcs_bbox.dz <= 4.0
            and body_od / max(mcs_bbox.dz, 0.1) >= 4.0
            and not pockets
            and not undercuts
            and not threaded_holes
        ):
            hints.append("cots_washer_or_ring")

    # 4. Stamped / deep-drawn thin-wall sheet-metal bearing housing shell (e.g. 5913K61_3 / 5913K61_6)
    if not is_sheet_metal and not is_rot_sym and volume_mm3 > 0.0:
        est_wall_mm = 2.0 * volume_mm3 / surface_area_mm2
        if est_wall_mm <= 2.5 and obb.min_dimension_mm >= 8.0 and face_counts.get("bspline", 0) >= 20:
            concave_cradles = [
                r
                for r in records
                if r.surf_type == GeomAbs_Cylinder
                and r.is_concave
                and r.radius_mm >= 10.0
                and r.axis_origin is not None
                and r.axis_direction is not None
            ]
            convex_shells = [
                r
                for r in records
                if r.surf_type == GeomAbs_Cylinder
                and not r.is_concave
                and r.radius_mm >= 11.0
                and r.axis_origin is not None
                and r.axis_direction is not None
            ]
            has_concentric_cradle = any(
                0.5 <= (cx.radius_mm - cc.radius_mm) <= 3.5
                and _lines_coaxial(
                    np.array(cc.axis_origin),
                    np.array(cc.axis_direction),
                    np.array(cx.axis_origin),
                    np.array(cx.axis_direction),
                    dist_tol=0.35,
                )
                for cc in concave_cradles
                for cx in convex_shells
            )
            if has_concentric_cradle:
                hints.append("cots_stamped_bearing_housing")

    # 5. Standard hex/square nuts and turned bolts/screws (including CAD without modeled 3D threads)
    if (
        len(holes) == 1
        and holes[0].is_through
        and not pockets
        and not undercuts
        and max_dim <= 60.0
        and min_dim <= 35.0
    ):
        is_named_nut = bool(re.search(r"(?:^|[_\-\s])nuts?(?:$|[_\-\s\d])", name_low))
        side_planes = [
            r for r in records if r.surf_type == GeomAbs_Plane and abs(float(r.normal[2])) < 0.15
        ]
        is_hex_nut = len(side_planes) == 6 and 2.0 <= min_dim <= 25.0 and 5.0 <= max_dim <= 50.0
        if is_named_nut or is_hex_nut:
            hints.append("cots_fastener_nut")

    if (
        not holes
        and not pockets
        and not undercuts
        and max_dim <= 100.0
        and min_dim <= 35.0
        and (is_rot_sym or face_counts.get("cylinder", 0) >= 1)
    ):
        is_named_bolt = bool(
            re.search(r"(?:^|[_\-\s])(?:bolt|screw|shcs|hhcs|fastener|set_?screw)s?(?:$|[_\-\s\d])", name_low)
        )
        if is_named_bolt:
            hints.append("cots_fastener_bolt")

    return list(dict.fromkeys(hints))


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def _normal_to_bc_euler(normal: np.ndarray) -> tuple[float, float, tuple[float, float, float]]:
    """Convert outward unit normal to (B_deg, C_deg, (I, J, K)) matching Rz(-C) @ Ry(B)."""
    n = _normalize(normal)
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


def _plan_3plus2_orientations(
    records: list[_FaceRecord],
    holes: list[HoleFeature],
    pockets: list[PocketFeature],
    is_sheet_metal: bool,
    is_rot_sym: bool,
    hole_consumed_faces: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Discover unique 3+2 indexed orientations (+Z, side ports/pockets, and tilted faces/holes)."""
    has_non_cardinal_rot = any(
        r.surf_type == GeomAbs_Plane
        and r.area_mm2 >= 120.0
        and _tilt_from_cardinal_deg(np.array(r.normal, dtype=float)) > 5.2
        and r.normal[2] >= -0.42
        for r in records
    )
    if is_rot_sym and not has_non_cardinal_rot and not any(h.is_angled for h in holes):
        return []
    consumed = hole_consumed_faces or set()
    normals: list[tuple[str, np.ndarray]] = [("+Z", np.array([0.0, 0.0, 1.0]))]

    def _add_norm(lbl: str, vec: np.ndarray) -> None:
        v = _normalize(vec)
        if v[2] < -0.5:  # exceeds B=120 deg trunnion limit
            return
        for _, existing in normals:
            if float(np.dot(existing, v)) >= math.cos(math.radians(2.5)):
                return
        normals.append((lbl, v))

    # 1. Angled holes and cardinal side holes/pockets
    for h in holes:
        if h.is_angled:
            out_v = -np.array(h.axis_direction, dtype=float)
            b_d, c_d, _ = _normal_to_bc_euler(out_v)
            _add_norm(f"B{int(round(b_d))}_C{int(round(c_d))}", out_v)
        else:
            for ax in (h.accessible_from or []):
                if ax in _CARDINAL_AXES and ax != "+Z":
                    _add_norm(ax, np.array(_CARDINAL_AXES[ax], dtype=float))
    for p in pockets:
        for ax in (p.accessible_from or []):
            if ax in _CARDINAL_AXES and ax != "+Z":
                _add_norm(ax, np.array(_CARDINAL_AXES[ax], dtype=float))

    # 2. Tilted planar faces (single >= 50mm2 OR co-normal non-45deg sum >= 50mm2) and partial-arc side ports
    tilted_groups: list[dict[str, Any]] = []
    co_normal_cos = math.cos(math.radians(2.5))
    for rec in records:
        if rec.face_index in consumed:
            continue
        if rec.surf_type == GeomAbs_Plane and rec.area_mm2 >= 2.0:
            n = _normalize(np.array(rec.normal, dtype=float))
            tilt_deg = _tilt_from_cardinal_deg(n)
            if tilt_deg > 5.2 and float(n[2]) >= -0.42:
                is_small_45_chamfer = rec.area_mm2 < 50.0 and (42.5 - 1e-6) <= tilt_deg <= (47.5 + 1e-6)
                if rec.area_mm2 >= 50.0:
                    b_d, c_d, _ = _normal_to_bc_euler(n)
                    _add_norm(f"B{int(round(b_d))}_C{int(round(c_d))}", n)
                if not is_small_45_chamfer:
                    matched_grp = None
                    for grp in tilted_groups:
                        if float(np.dot(grp["unit"], n)) >= co_normal_cos:
                            matched_grp = grp
                            break
                    if matched_grp is None:
                        tilted_groups.append(
                            {"unit": n, "sum_vec": n * rec.area_mm2, "sum_area": float(rec.area_mm2)}
                        )
                    else:
                        matched_grp["sum_vec"] = matched_grp["sum_vec"] + n * rec.area_mm2
                        matched_grp["sum_area"] += float(rec.area_mm2)
                        matched_grp["unit"] = _normalize(matched_grp["sum_vec"])
        elif rec.surf_type == GeomAbs_Cylinder and rec.is_concave and rec.angular_span_deg >= 40.0:
            if rec.axis_direction is not None:
                d = _normalize(np.array(rec.axis_direction, dtype=float))
                # For partial side port cylinders, outward normal is opposite inward axis
                for cand in (d, -d):
                    lbl = _orientation_label(_round_vec3(cand))
                    if lbl != "other" and lbl != "+Z" and lbl != "-Z":
                        _add_norm(lbl, cand)

    for grp in tilted_groups:
        if grp["sum_area"] >= 50.0:
            n_grp = grp["unit"]
            b_d, c_d, _ = _normal_to_bc_euler(n_grp)
            _add_norm(f"B{int(round(b_d))}_C{int(round(c_d))}", n_grp)

    if is_sheet_metal and not any(lbl not in {"+Z", "-Z", "+X", "-X", "+Y", "-Y"} for lbl, _ in normals):
        return []

    out: list[dict[str, Any]] = []
    for idx, (lbl, vec) in enumerate(normals, start=1):
        b_d, c_d, eul = _normal_to_bc_euler(vec)
        out.append(
            {
                "plane_id": f"P{idx}_{lbl}",
                "label": lbl,
                "normal": [round(float(vec[0]), 6), round(float(vec[1]), 6), round(float(vec[2]), 6)],
                "b_deg": b_d,
                "c_deg": c_d,
                "euler_zxz_deg": list(eul),
            }
        )
    return out


def analyze_solid_shape(
    raw_solid: TopoDS_Shape,
    name: str,
    solid_index: int = 0,
    body_id: str | None = None,
    step_transform_matrix: list[list[float]] | None = None,
    output_dir: str | Path | None = None,
    render_artifacts: bool = True,
) -> BodyFeatures:
    """Analyze a single OCP solid shape into canonical-MCS BodyFeatures + optional STL/PNG."""
    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(raw_solid, vprops)
    volume_mm3 = abs(float(vprops.Mass()))
    com_pnt = vprops.CentreOfMass()
    center_of_mass = _round_vec3((com_pnt.X(), com_pnt.Y(), com_pnt.Z()), 4)

    sprops = GProp_GProps()
    BRepGProp.SurfaceProperties_s(raw_solid, sprops)
    surface_area_mm2 = abs(float(sprops.Mass()))

    raw_bbox = _compute_bbox(raw_solid)
    raw_planar, raw_cyl, _, raw_records = _extract_faces(raw_solid)
    raw_obb = _compute_obb(raw_solid, raw_bbox, raw_planar, raw_cyl)

    raw_intersector = IntCurvesFace_ShapeIntersector()
    raw_intersector.Load(raw_solid, 1e-4)
    _, mcs_rot_matrix, rot_trsf = _choose_mcs_rotation(
        raw_solid, raw_bbox, raw_obb, raw_records, surface_area_mm2, raw_intersector
    )

    if rot_trsf is not None:
        rotated_solid = BRepBuilderAPI_Transform(raw_solid, rot_trsf, True).Shape()
        rot_bbox = _compute_bbox(rotated_solid)
        cx = 0.5 * (rot_bbox.x_min + rot_bbox.x_max)
        cy = 0.5 * (rot_bbox.y_min + rot_bbox.y_max)
        mcs_trans = _round_vec3((-cx, -cy, -rot_bbox.z_max), 6)

        trans_trsf = gp_Trsf()
        trans_trsf.SetTranslation(gp_Vec(mcs_trans[0], mcs_trans[1], mcs_trans[2]))
        total_trsf = gp_Trsf()
        total_trsf.Multiply(trans_trsf)
        total_trsf.Multiply(rot_trsf)
        mcs_solid = BRepBuilderAPI_Transform(raw_solid, total_trsf, True).Shape()
    else:
        cx = 0.5 * (raw_bbox.x_min + raw_bbox.x_max)
        cy = 0.5 * (raw_bbox.y_min + raw_bbox.y_max)
        mcs_trans = _round_vec3((-cx, -cy, -raw_bbox.z_max), 6)
        trans_trsf = gp_Trsf()
        trans_trsf.SetTranslation(gp_Vec(mcs_trans[0], mcs_trans[1], mcs_trans[2]))
        mcs_solid = BRepBuilderAPI_Transform(raw_solid, trans_trsf, True).Shape()

    mcs_bbox = _compute_bbox(mcs_solid)
    planar_faces, cyl_faces, face_counts, records = _extract_faces(mcs_solid)
    obb = raw_obb

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(mcs_solid, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    intersector = IntCurvesFace_ShapeIntersector()
    intersector.Load(mcs_solid, 1e-4)

    threaded_holes, thread_faces = detect_threaded_features(mcs_solid, records, intersector)
    holes, hole_consumed_faces = _detect_holes(
        mcs_solid, records, intersector, edge_face_map, exclude_faces=thread_faces
    )
    holes = _promote_internal_threads_to_holes(holes, threaded_holes)
    has_knurl = _has_knurled_surface(records)
    sheet_metal = _analyze_sheet_metal(
        mcs_solid,
        records,
        holes,
        mcs_bbox,
        obb,
        surface_area_mm2,
        hole_consumed_faces,
        edge_face_map,
        volume_mm3=volume_mm3,
    )
    rot_score, is_rot_sym, rot_axis, lathe_profile = _analyze_rotational_symmetry(
        records, surface_area_mm2, intersector=intersector
    )
    pockets = _detect_pockets(
        mcs_solid,
        records,
        holes,
        hole_consumed_faces,
        mcs_bbox,
        sheet_metal.is_sheet_metal,
        edge_face_map,
        intersector,
        is_rot_symmetric=is_rot_sym,
        thread_faces=thread_faces,
    )
    uc_signals: dict[str, Any] = {}
    undercuts, _, raw_accessible_axes = _detect_undercuts_and_accessibility(
        mcs_solid,
        records,
        pockets,
        holes,
        mcs_bbox,
        sheet_metal.is_sheet_metal,
        is_rot_sym,
        intersector,
        edge_face_map=edge_face_map,
        hole_consumed_faces=hole_consumed_faces,
        thread_faces=thread_faces,
        signals=uc_signals,
    )
    recommended_setup_orientations, accessible_axes, requires_multi_setup = _plan_setup_orientations(
        holes=holes,
        pockets=pockets,
        threaded_holes=threaded_holes,
        extra_axes=[ax for ax in raw_accessible_axes if ax != "+Z"],
        is_sheet_metal=sheet_metal.is_sheet_metal,
        max_setups=4,
    )
    has_true_internal_undercut = any(not getattr(u, "is_reachable_3plus2", False) for u in undercuts)
    indexed_orientations_3plus2 = _plan_3plus2_orientations(
        records=records,
        holes=holes,
        pockets=pockets,
        is_sheet_metal=sheet_metal.is_sheet_metal,
        is_rot_sym=is_rot_sym,
        hole_consumed_faces=hole_consumed_faces,
    )
    has_3d_sloped_surfaces, sloped_face_count, large_fillet_radius_mm = (
        _detect_3d_sloped_and_filleted_surfaces(
            records=records,
            mcs_bbox=mcs_bbox,
            hole_consumed_faces=hole_consumed_faces,
            thread_faces=thread_faces,
            is_sheet_metal=sheet_metal.is_sheet_metal,
            is_rot_sym=is_rot_sym,
        )
    )
    cots_signature_hints = _detect_cots_signature_hints(
        records=records,
        mcs_bbox=mcs_bbox,
        obb=obb,
        volume_mm3=volume_mm3,
        surface_area_mm2=surface_area_mm2,
        face_counts=face_counts,
        holes=holes,
        pockets=pockets,
        undercuts=undercuts,
        threaded_holes=threaded_holes,
        is_sheet_metal=sheet_metal.is_sheet_metal,
        is_rot_sym=is_rot_sym,
        rot_score=rot_score,
        has_knurl=has_knurl,
        body_name=name,
        has_radial_shadow_recess=bool(uc_signals.get("radial_shadow_recess")),
    )
    outer_contour_2d = _extract_outer_contour_2d(mcs_solid, records, mcs_bbox)
    if sheet_metal.is_sheet_metal and abs(sheet_metal.primary_normal[2]) >= 0.99 and len(outer_contour_2d) >= 3:
        sheet_metal.outer_contour_2d = list(outer_contour_2d)

    body_top_chamfer_mm: float | None = None
    if not sheet_metal.is_sheet_metal and not is_rot_sym:
        top_chamfer_cands: list[float] = []
        for pk in pockets:
            if pk.top_chamfer_mm is not None and pk.top_chamfer_mm > 0.05 and "+Z" in pk.accessible_from:
                top_chamfer_cands.append(pk.top_chamfer_mm)
        for r in records:
            if r.face_index in hole_consumed_faces or r.face_index in thread_faces:
                continue
            if abs(r.bbox.z_max - mcs_bbox.z_max) > 0.15 or not (0.15 <= r.bbox.dz <= 4.0):
                continue
            if r.surf_type == GeomAbs_Plane and 0.45 <= r.normal[2] <= 0.88:
                top_chamfer_cands.append(r.bbox.dz)
            elif r.surf_type == GeomAbs_Cone and 25.0 <= r.semi_angle_deg <= 65.0 and r.normal[2] >= 0.45:
                top_chamfer_cands.append(r.bbox.dz)
        if top_chamfer_cands:
            body_top_chamfer_mm = round(max(top_chamfer_cands), 4)

    corner_radii = [p.min_corner_radius_mm for p in pockets if p.min_corner_radius_mm is not None and p.min_corner_radius_mm > 0]
    min_corner_r = min(corner_radii) if corner_radii else None
    dr_ratios = [p.depth_to_radius_ratio for p in pockets if p.depth_to_radius_ratio is not None]
    max_dr = max(dr_ratios) if dr_ratios else None

    dfm_flags: list[str] = []
    if undercuts:
        dfm_flags.append("UNDERCUT_3AXIS_INACCESSIBLE")
    if any(h.is_angled for h in holes):
        dfm_flags.append("ANGLED_5AXIS_FEATURE")
    if thread_faces or threaded_holes:
        dfm_flags.append("MODELED_HELICAL_THREADS")
    if any(th.is_internal for th in threaded_holes):
        dfm_flags.append("INTERNAL_TAPPED_THREADS_DETECTED")
    if any(not th.is_internal for th in threaded_holes):
        dfm_flags.append("EXTERNAL_HELICAL_THREADS")
    if has_knurl:
        dfm_flags.append("KNURLED_EXTERIOR_SURFACE")
    if max_dr is not None and max_dr >= 10.0:
        dfm_flags.append("EXTREME_DEPTH_TO_RADIUS_RATIO")
        dfm_flags.append(f"DEEP_NARROW_POCKET_DR_{max_dr:.1f}")
    elif max_dr is not None and max_dr > 6.0:
        dfm_flags.append(f"HIGH_ASPECT_POCKET_DR_{max_dr:.1f}")
    if min_corner_r is not None and min_corner_r < 1.0:
        dfm_flags.append("MICRO_CORNER_RADIUS_UNDER_1MM")
    if requires_multi_setup:
        dfm_flags.append("MULTI_SETUP_REQUIRED")
    dfm_flags = list(dict.fromkeys(dfm_flags))

    resolved_id = body_id or _safe_slug(name, solid_index)
    body = BodyFeatures(
        body_id=resolved_id,
        name=name,
        solid_index=solid_index,
        volume_mm3=round(volume_mm3, 4),
        surface_area_mm2=round(surface_area_mm2, 4),
        center_of_mass=center_of_mass,
        bbox=raw_bbox,
        mcs_bbox=mcs_bbox,
        mcs_translation=mcs_trans,
        mcs_rotation_matrix=mcs_rot_matrix,
        obb=obb,
        outer_contour_2d=outer_contour_2d,
        planar_faces=planar_faces,
        cylindrical_faces=cyl_faces,
        face_counts=face_counts,
        holes=holes,
        pockets=pockets,
        undercuts=undercuts,
        sheet_metal=sheet_metal,
        is_rotationally_symmetric=is_rot_sym,
        rotational_symmetry_score=rot_score,
        rotational_axis=rot_axis,
        lathe_profile_radii_mm=lathe_profile,
        requires_multi_setup=requires_multi_setup,
        accessible_setup_axes=accessible_axes,
        min_internal_corner_radius_mm=min_corner_r,
        max_depth_to_radius_ratio=max_dr,
        dfm_geometric_flags=dfm_flags,
        step_transform_matrix=step_transform_matrix,
        top_chamfer_mm=body_top_chamfer_mm,
        threaded_holes=threaded_holes,
        has_3d_sloped_surfaces=has_3d_sloped_surfaces,
        sloped_face_count=sloped_face_count,
        large_fillet_radius_mm=large_fillet_radius_mm,
        cots_signature_hints=cots_signature_hints,
        recommended_setup_orientations=recommended_setup_orientations,
        has_true_internal_undercut=has_true_internal_undercut,
        indexed_orientations_3plus2=indexed_orientations_3plus2,
    )

    if render_artifacts:
        target_out = (
            Path(output_dir)
            if output_dir is not None
            else Path(tempfile.gettempdir()) / "zerocam_cad" / "standalone"
        )
        render_body_artifacts(mcs_solid, body, target_out, file_stem=resolved_id)

    return body


def _sorted_body_dims(b: BodyFeatures) -> tuple[float, float, float]:
    if b.obb is not None:
        d = sorted(float(v) for v in b.obb.extents)
        return (d[0], d[1], d[2])
    d = sorted((float(b.bbox.dx), float(b.bbox.dy), float(b.bbox.dz)))
    return (d[0], d[1], d[2])


def _bodies_same_geometry(a: BodyFeatures, b: BodyFeatures) -> bool:
    va, vb = max(float(a.volume_mm3), 1e-6), max(float(b.volume_mm3), 1e-6)
    if abs(va - vb) / max(va, vb) > 0.005:
        return False
    aa, ab = max(float(a.surface_area_mm2), 1e-6), max(float(b.surface_area_mm2), 1e-6)
    if abs(aa - ab) / max(aa, ab) > 0.01:
        return False
    da, db = _sorted_body_dims(a), _sorted_body_dims(b)
    if any(abs(x - y) > 0.5 for x, y in zip(da, db)):
        return False
    if (len(a.holes), len(a.pockets), len(a.threaded_holes)) != (
        len(b.holes),
        len(b.pockets),
        len(b.threaded_holes),
    ):
        return False
    return True


def _has_planar_hex_socket(body: BodyFeatures) -> bool:
    """Detect 6 equal-area vertical planes spaced ~60 deg apart (unthreaded hex-socket drive)."""
    vert = [
        f
        for f in (body.planar_faces or [])
        if f.normal
        and len(f.normal) >= 3
        and abs(float(f.normal[2])) < 0.1
        and 0.05 <= float(f.area_mm2) <= 50.0
    ]
    if len(vert) < 6:
        return False
    by_area = sorted(vert, key=lambda f: float(f.area_mm2))
    for i in range(len(by_area) - 5):
        grp = by_area[i : i + 6]
        a_min = float(grp[0].area_mm2)
        a_max = float(grp[-1].area_mm2)
        if a_min <= 0.0 or a_max > 1.25 * a_min:
            continue
        angles = sorted(
            math.degrees(math.atan2(float(f.normal[1]), float(f.normal[0]))) % 360.0
            for f in grp
        )
        diffs = [(angles[(k + 1) % 6] - angles[k]) % 360.0 for k in range(6)]
        if all(48.0 <= d <= 72.0 for d in diffs):
            return True
    return False


def _apply_bearing_assembly_cots_hints(bodies: list[BodyFeatures]) -> None:
    """Promote bearing-cartridge subcomponents to COTS via pure B-Rep assembly context."""
    groups: list[list[BodyFeatures]] = []
    for body in bodies:
        matched = False
        for grp in groups:
            if _bodies_same_geometry(grp[0], body):
                grp.append(body)
                matched = True
                break
        if not matched:
            groups.append([body])

    if len(groups) < 3:
        return

    has_bearing_cots = any(
        h in ("cots_bearing_ball", "cots_bearing_raceway")
        for b in bodies
        for h in (b.cots_signature_hints or [])
    )
    if not has_bearing_cots:
        return

    for grp in groups:
        for b in grp:
            if b.cots_signature_hints or b.sheet_metal.is_sheet_metal:
                continue
            mb = b.mcs_bbox or b.bbox
            body_od = max(float(mb.dx), float(mb.dy))
            max_dim = max(float(mb.dx), float(mb.dy), float(mb.dz))
            min_dim = min(float(mb.dx), float(mb.dy), float(mb.dz))
            mult = max(int(b.instance_count or 1), len(grp))
            fc = b.face_counts or {}

            # 1. Bearing inner ring (revolved/toroidal/spherical raceway with central bore, no off-axis bolt holes)
            has_central_bore = any(
                h.is_through
                and abs(float(h.axis_direction[2])) >= 0.95
                and float(h.diameter_mm) >= 3.0
                and math.hypot(float(h.center[0]), float(h.center[1])) < 2.0
                for h in (b.holes or [])
            )
            has_off_axis_axial_holes = any(
                abs(float(h.axis_direction[2])) >= 0.95
                and math.hypot(float(h.center[0]), float(h.center[1])) >= 2.0
                for h in (b.holes or [])
            )
            if (
                b.is_rotationally_symmetric
                and float(b.rotational_symmetry_score) >= 0.90
                and has_central_bore
                and not has_off_axis_axial_holes
                and not b.pockets
                and body_od <= 80.0
                and float(mb.dz) <= 2.0 * body_od
                and (fc.get("torus", 0) >= 1 or fc.get("revolution", 0) >= 1 or fc.get("sphere", 0) >= 1)
            ):
                b.cots_signature_hints = ["cots_bearing_inner_ring"]
                continue

            # 2. Micro-rivet / pin joining stamped ball cages (checked BEFORE cage because of spherical heads)
            if (
                b.is_rotationally_symmetric
                and not b.holes
                and not b.pockets
                and not b.undercuts
                and not b.threaded_holes
                and float(b.volume_mm3) <= 15.0
                and max_dim <= 5.0
                and (fc.get("sphere", 0) >= 1 or mult >= 2)
            ):
                b.cots_signature_hints = ["cots_fastener_pin"]
                continue

            # 3. Stamped thin-wall bearing ball cage / retainer
            if (
                not b.is_rotationally_symmetric
                and not b.pockets
                and not b.undercuts
                and not b.threaded_holes
                and float(b.volume_mm3) <= 150.0
                and max_dim <= 40.0
                and min_dim <= 2.0
                and fc.get("sphere", 0) >= 2
            ):
                b.cots_signature_hints = ["cots_bearing_cage"]
                continue

            # 4. Unthreaded hex-socket / tiny set screw
            if (
                not b.holes
                and not b.pockets
                and not b.undercuts
                and not b.threaded_holes
                and max_dim <= 12.0
                and float(b.volume_mm3) <= 80.0
                and (b.is_rotationally_symmetric or fc.get("cylinder", 0) >= 1)
                and (_has_planar_hex_socket(b) or (float(b.volume_mm3) <= 25.0 and max_dim <= 6.0))
            ):
                b.cots_signature_hints = ["cots_fastener_screw", "cots_set_screw"]


def analyze_step_file(
    step_path: str | Path,
    output_dir: str | Path | None = None,
) -> AssemblyAnalysis:
    """Load an XCAF STEP assembly/part and extract full B-Rep features + STL/multiview artifacts."""
    resolved_step = Path(step_path).resolve()
    if not resolved_step.is_file():
        raise FileNotFoundError(f"STEP file not found: {resolved_step}")

    assembly_name, solids, warnings = _load_xcaf_solids(resolved_step)
    if not solids:
        raise RuntimeError(f"No solid bodies found in STEP file: {resolved_step}")

    if output_dir is not None:
        out_root = Path(output_dir).resolve()
    else:
        out_root = Path(tempfile.gettempdir()) / "zerocam_cad" / _safe_slug(resolved_step.stem, 0)
    out_root.mkdir(parents=True, exist_ok=True)

    used_ids: set[str] = set()
    bodies: list[BodyFeatures] = []

    for idx, (name, shape, trsf_mat) in enumerate(solids):
        base_id = _safe_slug(name, idx)
        body_id = base_id
        suffix = 2
        while body_id in used_ids:
            body_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(body_id)

        body = analyze_solid_shape(
            raw_solid=shape,
            name=name,
            solid_index=idx,
            body_id=body_id,
            step_transform_matrix=trsf_mat,
            output_dir=out_root,
            render_artifacts=True,
        )
        bodies.append(body)

    _apply_bearing_assembly_cots_hints(bodies)

    assembly_bbox = BoundingBox(
        x_min=min(b.bbox.x_min for b in bodies),
        x_max=max(b.bbox.x_max for b in bodies),
        y_min=min(b.bbox.y_min for b in bodies),
        y_max=max(b.bbox.y_max for b in bodies),
        z_min=min(b.bbox.z_min for b in bodies),
        z_max=max(b.bbox.z_max for b in bodies),
    )

    return AssemblyAnalysis(
        step_path=str(resolved_step),
        assembly_name=assembly_name,
        units="mm",
        body_count=len(bodies),
        raw_body_count=len(bodies),
        bodies=bodies,
        assembly_bbox=assembly_bbox,
        warnings=warnings,
    )


def deduplicate_assembly_bodies(assembly: AssemblyAnalysis) -> AssemblyAnalysis:
    """Group geometrically identical repeated bodies inside an assembly into single BOM instances."""
    orig_bodies = list(assembly.bodies)
    if len(orig_bodies) <= 1:
        for b in orig_bodies:
            b.instance_count = 1
            b.instance_body_ids = [b.body_id]
        assembly.raw_body_count = len(orig_bodies)
        return assembly

    groups: list[list[BodyFeatures]] = []
    for body in orig_bodies:
        matched = False
        for grp in groups:
            if _bodies_same_geometry(grp[0], body):
                grp.append(body)
                matched = True
                break
        if not matched:
            groups.append([body])

    unique_bodies: list[BodyFeatures] = []
    for grp in groups:
        rep = grp[0].model_copy(deep=True)
        rep.instance_count = len(grp)
        rep.instance_body_ids = [g.body_id for g in grp]
        unique_bodies.append(rep)

    _apply_bearing_assembly_cots_hints(unique_bodies)

    return assembly.model_copy(
        update={
            "bodies": unique_bodies,
            "body_count": len(unique_bodies),
            "raw_body_count": len(orig_bodies),
        }
    )
