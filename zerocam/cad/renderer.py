"""Per-part STL export (canonical MCS) and multi-view engineering PNG renderer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

from zerocam.config import DREX_MAX_IMAGE_WIDTH_PX
from zerocam.models import BodyFeatures

# Light CAD engineering palette (high contrast for both VLM Drex inspection and UI)
_BG_FIG = "#F8FAFC"
_BG_AX = "#FFFFFF"
_EDGE_COLOR = "#1E293B"
_DATUM_COLOR = "#DC2626"
_DIM_COLOR = "#1D4ED8"
_TEXT_DARK = "#0F172A"
_TEXT_MUTED = "#475569"
_BASE_FACE_RGB = np.array([0.74, 0.80, 0.87], dtype=float)


def _compute_deflection(shape_span_mm: float) -> tuple[float, float]:
    span = max(1.0, float(shape_span_mm))
    linear = min(0.25, max(0.03, span * 0.0015))
    return linear, 0.22


def ensure_mesh(shape: TopoDS_Shape, shape_span_mm: float = 100.0) -> None:
    """Triangulate an OCP shape in-place with adaptive deflection."""
    linear, angular = _compute_deflection(shape_span_mm)
    mesher = BRepMesh_IncrementalMesh(shape, linear, False, angular, True)
    mesher.Perform()


def triangulate_shape(
    shape: TopoDS_Shape,
    shape_span_mm: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (triangles (N,3,3), normals (N,3)) in the shape's current coordinate frame."""
    ensure_mesh(shape, shape_span_mm=shape_span_mm)

    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)

    tris_list: list[np.ndarray] = []
    for idx in range(1, face_map.Extent() + 1):
        face = TopoDS.Face_s(face_map.FindKey(idx))
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or tri.NbTriangles() == 0 or tri.NbNodes() == 0:
            continue

        trsf = loc.Transformation()
        has_trsf = not loc.IsIdentity()
        n_nodes = tri.NbNodes()
        pts = np.empty((n_nodes, 3), dtype=float)
        for ni in range(1, n_nodes + 1):
            p = tri.Node(ni)
            if has_trsf:
                p = p.Transformed(trsf)
            pts[ni - 1, 0] = p.X()
            pts[ni - 1, 1] = p.Y()
            pts[ni - 1, 2] = p.Z()

        n_tris = tri.NbTriangles()
        indices = np.empty((n_tris, 3), dtype=np.int32)
        reversed_face = face.Orientation() == TopAbs_REVERSED
        for ti in range(1, n_tris + 1):
            i1, i2, i3 = tri.Triangle(ti).Get()
            if reversed_face:
                indices[ti - 1] = (i1 - 1, i3 - 1, i2 - 1)
            else:
                indices[ti - 1] = (i1 - 1, i2 - 1, i3 - 1)
        tris_list.append(pts[indices])

    if not tris_list:
        return np.zeros((0, 3, 3), dtype=float), np.zeros((0, 3), dtype=float)

    tris = np.concatenate(tris_list, axis=0)
    v1 = tris[:, 1] - tris[:, 0]
    v2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(v1, v2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    normals = normals / norms
    return tris, normals


def extract_feature_edges(shape: TopoDS_Shape, max_points_per_curve: int = 36) -> list[np.ndarray]:
    """Discretize unique B-Rep edges into 3D polylines for crisp CAD wireframe overlays."""
    edge_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, edge_map)

    polylines: list[np.ndarray] = []
    for idx in range(1, edge_map.Extent() + 1):
        edge = TopoDS.Edge_s(edge_map.FindKey(idx))
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        u0 = curve.FirstParameter()
        u1 = curve.LastParameter()
        if not math.isfinite(u0) or not math.isfinite(u1) or abs(u1 - u0) < 1e-9:
            continue

        ctype = curve.GetType()
        if ctype == GeomAbs_Line:
            n_pts = 2
        elif ctype == GeomAbs_Circle:
            span = abs(u1 - u0)
            n_pts = max(8, min(max_points_per_curve, int(math.ceil(span / (math.pi / 14.0))) + 1))
        else:
            n_pts = 20

        us = np.linspace(u0, u1, n_pts)
        pts = np.empty((n_pts, 3), dtype=float)
        for k, u in enumerate(us):
            p = curve.Value(float(u))
            pts[k, 0] = p.X()
            pts[k, 1] = p.Y()
            pts[k, 2] = p.Z()
        polylines.append(pts)
    return polylines


def export_stl(
    shape: TopoDS_Shape,
    stl_path: str | Path,
    shape_span_mm: float = 100.0,
) -> Path:
    """Export a binary STL mesh of the shape in its current (canonical MCS) coordinates."""
    dest = Path(stl_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Re-mesh strictly for exported verification/viewer STL without perturbing analysis OBB triangulation.
    span = max(1.0, float(shape_span_mm))
    linear_deflection = min(0.05, max(0.02, span * 0.0004))
    BRepTools.Clean_s(shape)
    BRepMesh_IncrementalMesh(shape, linear_deflection, False, 0.14, True).Perform()
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    ok = writer.Write(shape, str(dest))
    if not ok or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"StlAPI_Writer failed to write STL at {dest}")
    return dest


def _shade_triangles(normals: np.ndarray, light_dir: tuple[float, float, float]) -> np.ndarray:
    if len(normals) == 0:
        return np.zeros((0, 4), dtype=float)
    ld = np.array(light_dir, dtype=float)
    ld /= max(1e-12, float(np.linalg.norm(ld)))
    ndotl = np.abs(normals @ ld)
    intensity = 0.48 + 0.48 * ndotl
    rgb = np.clip(_BASE_FACE_RGB[None, :] * intensity[:, None], 0.0, 1.0)
    alpha = np.ones((len(normals), 1), dtype=float)
    return np.hstack([rgb, alpha])


def _plot_ortho_view(
    ax,
    tris: np.ndarray,
    normals: np.ndarray,
    edges: list[np.ndarray],
    proj_axes: tuple[int, int, int],
    depth_sign: float,
    light_dir: tuple[float, float, float],
    title: str,
    xlabel: str,
    ylabel: str,
    dim_text: str,
    draw_mcs_zero: bool = False,
) -> None:
    ix, iy, iz = proj_axes
    ax.set_facecolor(_BG_AX)
    ax.set_title(title, fontsize=9.5, fontweight="bold", color=_TEXT_DARK, loc="left", pad=6)

    if len(tris) > 0:
        depths = depth_sign * tris[:, :, iz].mean(axis=1)
        order = np.argsort(depths, kind="mergesort")
        sorted_tris = tris[order]
        sorted_normals = normals[order]

        # Back-face / edge-on culling for cleaner depth sorting in ortho view
        keep = np.abs(sorted_normals[:, iz]) > 1e-4
        if np.any(keep):
            kept_tris = sorted_tris[keep]
            kept_normals = sorted_normals[keep]
            polys_2d = kept_tris[:, :, [ix, iy]]
            colors = _shade_triangles(kept_normals, light_dir)
            pc = PolyCollection(
                polys_2d,
                facecolors=colors,
                edgecolors="none",
                linewidths=0.0,
                antialiased=False,
                zorder=2,
            )
            ax.add_collection(pc)

    if edges:
        segs_2d = [e[:, [ix, iy]] for e in edges]
        lc = LineCollection(segs_2d, colors=_EDGE_COLOR, linewidths=0.75, alpha=0.92, zorder=4)
        ax.add_collection(lc)

    # Bounds from triangles or edges
    if len(tris) > 0:
        xs = tris[:, :, ix]
        ys = tris[:, :, iy]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
    else:
        xmin, xmax, ymin, ymax = -20.0, 20.0, -20.0, 20.0

    span_x = max(1.0, xmax - xmin)
    span_y = max(1.0, ymax - ymin)
    pad = max(span_x, span_y) * 0.16
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal", adjustable="box")

    if draw_mcs_zero:
        ax.axhline(0.0, color=_DATUM_COLOR, linestyle="--", linewidth=0.85, alpha=0.8, zorder=5)
        ax.text(
            xmax + pad * 0.92,
            0.0,
            "Z=0",
            color=_DATUM_COLOR,
            fontsize=7.5,
            fontweight="bold",
            ha="right",
            va="bottom",
            zorder=6,
        )
    else:
        ax.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.6, alpha=0.6, zorder=1)
        ax.axvline(0.0, color="#94A3B8", linestyle=":", linewidth=0.6, alpha=0.6, zorder=1)

    ax.text(
        0.98,
        0.04,
        dim_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        fontfamily="monospace",
        fontweight="bold",
        color=_DIM_COLOR,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE", "lw": 0.8},
        zorder=7,
    )
    ax.set_xlabel(xlabel, fontsize=7.5, color=_TEXT_MUTED, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=7.5, color=_TEXT_MUTED, labelpad=2)
    ax.tick_params(labelsize=7.0, colors=_TEXT_MUTED)
    ax.grid(True, linestyle="-", linewidth=0.35, color="#E2E8F0", alpha=0.9, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(0.8)


def _plot_iso_view(
    ax,
    tris: np.ndarray,
    normals: np.ndarray,
    edges: list[np.ndarray],
    bbox_tuple: tuple[float, float, float, float, float, float],
) -> None:
    ax.set_facecolor(_BG_AX)
    ax.set_title("ISOMETRIC VIEW (3D MCS)", fontsize=9.5, fontweight="bold", color=_TEXT_DARK, loc="left", pad=6)

    # Cap plotted facets for ultra-fast rendering on very dense external meshes while preserving edges
    plot_tris = tris
    plot_normals = normals
    if len(tris) > 6000:
        stride = max(1, len(tris) // 6000)
        plot_tris = tris[::stride]
        plot_normals = normals[::stride]

    if len(plot_tris) > 0:
        colors = _shade_triangles(plot_normals, (0.45, -0.55, 0.72))
        poly3d = Poly3DCollection(
            plot_tris,
            facecolors=colors,
            edgecolors="none",
            linewidths=0.0,
            alpha=0.96,
        )
        ax.add_collection3d(poly3d)

    for poly in edges:
        ax.plot(poly[:, 0], poly[:, 1], poly[:, 2], color=_EDGE_COLOR, linewidth=0.75, alpha=0.88)

    xmin, xmax, ymin, ymax, zmin, zmax = bbox_tuple
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    cz = 0.5 * (zmin + zmax)
    half = max(xmax - xmin, ymax - ymin, zmax - zmin, 1.0) * 0.58

    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_zlim(cz - half, cz + half)
    try:
        ax.set_box_aspect((1.0, 1.0, 1.0))
    except Exception:
        pass
    ax.view_init(elev=28.0, azim=-48.0)
    ax.set_xlabel("X", fontsize=7.0, color=_TEXT_MUTED, labelpad=1)
    ax.set_ylabel("Y", fontsize=7.0, color=_TEXT_MUTED, labelpad=1)
    ax.set_zlabel("Z", fontsize=7.0, color=_TEXT_MUTED, labelpad=1)
    ax.tick_params(labelsize=6.5, colors=_TEXT_MUTED, pad=1)


def render_multiview_png(
    mcs_shape: TopoDS_Shape,
    body: BodyFeatures,
    png_path: str | Path,
    width_px: int = 1024,
    height_px: int = 768,
) -> Path:
    """Render Top/Front/Right orthographic + Isometric PNG annotated with part specs."""
    w_px = min(int(width_px), DREX_MAX_IMAGE_WIDTH_PX)
    h_px = int(round(w_px * (height_px / float(width_px))))
    dest = Path(png_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    b = body.mcs_bbox or body.bbox
    dx, dy, dz = b.dx, b.dy, b.dz
    span = max(dx, dy, dz, 10.0)

    tris, normals = triangulate_shape(mcs_shape, shape_span_mm=span)
    edges = extract_feature_edges(mcs_shape)

    dpi = 100
    fig = Figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=_BG_FIG)
    FigureCanvasAgg(fig)

    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.88, bottom=0.06, wspace=0.16, hspace=0.24)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_iso = fig.add_subplot(gs[0, 1], projection="3d")
    ax_front = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    _plot_ortho_view(
        ax_top,
        tris,
        normals,
        edges,
        proj_axes=(0, 1, 2),
        depth_sign=1.0,
        light_dir=(0.25, 0.25, 0.94),
        title="TOP VIEW (XY)",
        xlabel="X (mm)",
        ylabel="Y (mm)",
        dim_text=f"{dx:.1f} x {dy:.1f} mm",
        draw_mcs_zero=False,
    )
    _plot_iso_view(
        ax_iso,
        tris,
        normals,
        edges,
        bbox_tuple=(b.x_min, b.x_max, b.y_min, b.y_max, b.z_min, b.z_max),
    )
    _plot_ortho_view(
        ax_front,
        tris,
        normals,
        edges,
        proj_axes=(0, 2, 1),
        depth_sign=-1.0,
        light_dir=(0.25, -0.92, 0.30),
        title="FRONT VIEW (XZ)",
        xlabel="X (mm)",
        ylabel="Z (mm)",
        dim_text=f"{dx:.1f} x {dz:.1f} mm",
        draw_mcs_zero=True,
    )
    _plot_ortho_view(
        ax_right,
        tris,
        normals,
        edges,
        proj_axes=(1, 2, 0),
        depth_sign=1.0,
        light_dir=(0.92, 0.25, 0.30),
        title="RIGHT VIEW (YZ)",
        xlabel="Y (mm)",
        ylabel="Z (mm)",
        dim_text=f"{dy:.1f} x {dz:.1f} mm",
        draw_mcs_zero=True,
    )

    flags_summary = ", ".join(body.dfm_geometric_flags[:2]) if body.dfm_geometric_flags else "NONE"
    if len(flags_summary) > 48:
        flags_summary = flags_summary[:45] + "..."
    sheet_tag = (
        f"YES ({body.sheet_metal.thickness_mm:.1f}mm)"
        if body.sheet_metal.is_sheet_metal and body.sheet_metal.thickness_mm is not None
        else "NO"
    )
    max_dr = (
        f"{body.max_depth_to_radius_ratio:.1f}:1"
        if body.max_depth_to_radius_ratio is not None
        else "N/A"
    )
    fig.text(
        0.06,
        0.958,
        f"PART: {body.name}   |   DIMS: {dx:.1f} x {dy:.1f} x {dz:.1f} mm   |   VOL: {body.volume_mm3:,.1f} mm³",
        fontsize=11.0,
        fontweight="bold",
        fontfamily="monospace",
        color=_TEXT_DARK,
        va="top",
    )
    fig.text(
        0.06,
        0.924,
        f"HOLES: {len(body.holes)}  POCKETS: {len(body.pockets)}  D:R: {max_dr}  "
        f"SYM: {body.rotational_symmetry_score:.2f}  SHEET: {sheet_tag}  "
        f"UNDERCUTS: {len(body.undercuts)}  FLAGS: {flags_summary}",
        fontsize=8.0,
        fontfamily="monospace",
        color=_TEXT_MUTED,
        va="top",
    )

    fig.savefig(dest, format="png", dpi=dpi)
    fig.clear()
    return dest


def render_body_artifacts(
    mcs_shape: TopoDS_Shape,
    body: BodyFeatures,
    output_dir: str | Path,
    file_stem: str | None = None,
) -> tuple[str, str]:
    """Export canonical-MCS STL and multi-view PNG for a body, updating its path fields."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = file_stem or body.body_id or body.name
    b = body.mcs_bbox or body.bbox
    span = max(b.dx, b.dy, b.dz, 10.0)

    stl_file = export_stl(mcs_shape, out_root / f"{stem}.stl", shape_span_mm=span)
    png_file = render_multiview_png(mcs_shape, body, out_root / f"{stem}_multiview.png")

    body.stl_path = str(stl_file)
    body.multiview_png_path = str(png_file)
    body.render_views["multiview"] = str(png_file)
    return str(stl_file), str(png_file)
