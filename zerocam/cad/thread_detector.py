"""Deterministic 3D modeled helical thread detection & standard pitch matching via OCP B-Rep."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp_Face
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Torus,
)
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Vec
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Face, TopoDS_Shape

from zerocam.models import ThreadedHoleFeature, Vector3

# (standard_name, major_diameter_mm, pitch_mm)
_STANDARD_THREADS: tuple[tuple[str, float, float], ...] = (
    # ISO Metric Coarse & Common Fine (M2..M16)
    ("M2x0.4", 2.0, 0.4),
    ("M2.5x0.45", 2.5, 0.45),
    ("M3x0.5", 3.0, 0.5),
    ("M4x0.7", 4.0, 0.7),
    ("M5x0.8", 5.0, 0.8),
    ("M6x1.0", 6.0, 1.0),
    ("M8x1.25", 8.0, 1.25),
    ("M8x1.0", 8.0, 1.0),
    ("M10x1.5", 10.0, 1.5),
    ("M10x1.25", 10.0, 1.25),
    ("M12x1.75", 12.0, 1.75),
    ("M12x1.25", 12.0, 1.25),
    ("M14x2.0", 14.0, 2.0),
    ("M16x2.0", 16.0, 2.0),
    # Unified Inch UNC / UNF
    ("#2-56 UNC", 2.1844, 25.4 / 56.0),
    ("#4-40 UNC", 2.8448, 25.4 / 40.0),
    ("#6-32 UNC", 3.5052, 25.4 / 32.0),
    ("#8-32 UNC", 4.1656, 25.4 / 32.0),
    ("#10-24 UNC", 4.8260, 25.4 / 24.0),
    ("#10-32 UNF", 4.8260, 25.4 / 32.0),
    ("1/4-20 UNC", 6.3500, 25.4 / 20.0),
    ("1/4-28 UNF", 6.3500, 25.4 / 28.0),
    ("5/16-18 UNC", 7.9375, 25.4 / 18.0),
    ("5/16-24 UNF", 7.9375, 25.4 / 24.0),
    ("3/8-16 UNC", 9.5250, 25.4 / 16.0),
    ("3/8-24 UNF", 9.5250, 25.4 / 24.0),
    ("1/2-13 UNC", 12.7000, 25.4 / 13.0),
    ("1/2-20 UNF", 12.7000, 25.4 / 20.0),
)

_CARDINAL_AXES: dict[str, tuple[float, float, float]] = {
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
}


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


def _orthonormal_basis(axis_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = _normalize(axis_dir)
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = _normalize(np.cross(w, ref))
    v = _normalize(np.cross(w, u))
    return u, v


def _point_to_line_dist(pt: np.ndarray, line_pt: np.ndarray, line_dir: np.ndarray) -> float:
    d = _normalize(line_dir)
    diff = pt - line_pt
    perp = diff - float(np.dot(diff, d)) * d
    return float(np.linalg.norm(perp))


def _lines_coaxial(
    p1: np.ndarray,
    d1: np.ndarray,
    p2: np.ndarray,
    d2: np.ndarray,
    cos_tol: float = 0.992,
    dist_tol: float = 0.25,
) -> bool:
    u1 = _normalize(d1)
    u2 = _normalize(d2)
    if abs(float(np.dot(u1, u2))) < cos_tol:
        return False
    return _point_to_line_dist(p2, p1, u1) <= dist_tol


def _round_vec3(v: np.ndarray | tuple[float, float, float], ndigits: int = 4) -> Vector3:
    return (
        0.0 if abs(round(float(v[0]), ndigits)) < 1e-9 else round(float(v[0]), ndigits),
        0.0 if abs(round(float(v[1]), ndigits)) < 1e-9 else round(float(v[1]), ndigits),
        0.0 if abs(round(float(v[2]), ndigits)) < 1e-9 else round(float(v[2]), ndigits),
    )


def _orientation_label(v: np.ndarray, cos_tol: float = 0.9958) -> str:
    u = _normalize(v)
    for label, ax in _CARDINAL_AXES.items():
        if float(u[0] * ax[0] + u[1] * ax[1] + u[2] * ax[2]) >= cos_tol:
            return label
    return "other"


def _tilt_from_cardinal_deg(axis_dir: np.ndarray) -> float:
    u = _normalize(axis_dir)
    max_dot = min(1.0, max(abs(float(u[0])), abs(float(u[1])), abs(float(u[2]))))
    return round(math.degrees(math.acos(max_dot)), 2)


def _ray_hits(
    intersector: IntCurvesFace_ShapeIntersector,
    origin: np.ndarray,
    direction: np.ndarray,
) -> list[float]:
    d = _normalize(direction)
    lin = gp_Lin(
        gp_Pnt(float(origin[0]), float(origin[1]), float(origin[2])),
        gp_Dir(float(d[0]), float(d[1]), float(d[2])),
    )
    intersector.Perform(lin, 0.0, 10000.0)
    if not intersector.IsDone():
        return []
    return sorted(
        float(intersector.WParameter(i))
        for i in range(1, intersector.NbPnt() + 1)
        if intersector.WParameter(i) > 1e-3
    )


def _face_axial_radial_bounds(
    face: TopoDS_Face,
    axis_pt: np.ndarray,
    axis_unit: np.ndarray,
) -> tuple[float, float, float, float]:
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


def match_thread_standard(major_diameter_mm: float, pitch_mm: float) -> str | None:
    """Match (major_diameter_mm, pitch_mm) to the closest Metric (M2..M16) or UNC/UNF standard."""
    if major_diameter_mm <= 0.5:
        return None
    best_name: str | None = None
    best_score = float("inf")
    for name, std_d, std_p in _STANDARD_THREADS:
        dia_err = abs(major_diameter_mm - std_d)
        if dia_err > max(0.35, 0.08 * std_d):
            continue
        if pitch_mm > 0.05:
            pitch_err = abs(pitch_mm - std_p)
            if pitch_err > max(0.10, 0.14 * std_p):
                continue
            score = (dia_err / 0.25) ** 2 + (pitch_err / 0.07) ** 2
        else:
            score = (dia_err / 0.25) ** 2
        if score < best_score:
            best_score = score
            best_name = name
    return best_name


def _sample_bspline_face(
    face: TopoDS_Face,
    grid_n: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (points[K,3], unit_normals[K,3]) sampled across a B-Rep face UV domain."""
    bf = BRepGProp_Face(face)
    u1, u2, v1, v2 = BRepTools.UVBounds_s(face)
    if not all(math.isfinite(x) for x in (u1, u2, v1, v2)):
        return np.zeros((0, 3)), np.zeros((0, 3))
    pts: list[list[float]] = []
    norms: list[list[float]] = []
    for u in np.linspace(u1 + 0.03 * (u2 - u1), u2 - 0.03 * (u2 - u1), grid_n):
        for v in np.linspace(v1 + 0.03 * (v2 - v1), v2 - 0.03 * (v2 - v1), grid_n):
            pnt = gp_Pnt()
            nvec = gp_Vec()
            bf.Normal(float(u), float(v), pnt, nvec)
            if nvec.Magnitude() > 1e-9:
                nvec.Normalize()
                pts.append([pnt.X(), pnt.Y(), pnt.Z()])
                norms.append([nvec.X(), nvec.Y(), nvec.Z()])
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(pts, dtype=float), np.asarray(norms, dtype=float)


def _estimate_pitch_from_periodic_faces(
    faces: list[Any],
    axis_pt: np.ndarray,
    axis_dir: np.ndarray,
) -> float:
    """Estimate axial pitch from periodic coaxial cylindrical/conical/toroidal thread bands."""
    if len(faces) < 3:
        return 0.0

    # Group faces by (surf_type, approximate radius) and use the richest regular band set
    buckets: list[list[tuple[float, float, float, Any]]] = []
    for r in faces:
        s_lo, s_hi, _, _ = _face_axial_radial_bounds(r.face, axis_pt, axis_dir)
        s_mid = 0.5 * (s_lo + s_hi)
        placed = False
        for b in buckets:
            ref = b[0][3]
            if ref.surf_type == r.surf_type and abs(ref.radius_mm - r.radius_mm) <= 0.08:
                b.append((s_mid, float(r.theta_mid_rad), float(r.angular_span_deg), r))
                placed = True
                break
        if not placed:
            buckets.append([(s_mid, float(r.theta_mid_rad), float(r.angular_span_deg), r)])

    best_pitch = 0.0
    best_count = 0

    for b in buckets:
        if len(b) < 3:
            continue
        # Check same-azimuth spacing first (handles 360°, 180° alternating half-cylinders, 120°, 90° seamlessly!)
        sector_diffs: list[float] = []
        used = [False] * len(b)
        for i in range(len(b)):
            if used[i]:
                continue
            th_i = b[i][1]
            span_i = b[i][2]
            sector = [b[i][0]]
            used[i] = True
            for j in range(i + 1, len(b)):
                if used[j]:
                    continue
                if span_i >= 340.0 or math.cos(b[j][1] - th_i) >= 0.70:
                    sector.append(b[j][0])
                    used[j] = True
            sector.sort()
            uniq_s: list[float] = []
            for s in sector:
                if not uniq_s or s - uniq_s[-1] > 0.15:
                    uniq_s.append(s)
            for k in range(len(uniq_s) - 1):
                d = uniq_s[k + 1] - uniq_s[k]
                if 0.25 <= d <= 4.5:
                    sector_diffs.append(d)

        if len(sector_diffs) >= 2:
            med = float(np.median(sector_diffs))
            if len(b) > best_count:
                best_count = len(b)
                best_pitch = med
            continue

        # Fallback: all axial stations scaled by (360 / median_span) for alternating split helices
        all_s = sorted(item[0] for item in b)
        uniq_all: list[float] = []
        for s in all_s:
            if not uniq_all or s - uniq_all[-1] > 0.12:
                uniq_all.append(s)
        if len(uniq_all) >= 4:
            diffs = [uniq_all[k + 1] - uniq_all[k] for k in range(len(uniq_all) - 1)]
            med_d = float(np.median(diffs))
            med_span = float(np.median([item[2] for item in b]))
            mult = max(1, int(round(360.0 / max(60.0, med_span)))) if med_span < 300.0 else 1
            cand_pitch = med_d * mult
            if 0.25 <= cand_pitch <= 4.5 and len(b) > best_count:
                best_count = len(b)
                best_pitch = cand_pitch

    return best_pitch


def _estimate_pitch_from_bspline_samples(
    pts: np.ndarray,
    axis_pt: np.ndarray,
    axis_dir: np.ndarray,
) -> float:
    """Fallback pitch estimation directly from sampled helical BSpline surface points."""
    if len(pts) < 16:
        return 0.0
    u_ax, v_ax = _orthonormal_basis(axis_dir)
    rel = pts - axis_pt[None, :]
    s_vals = rel @ axis_dir
    pu = rel @ u_ax
    pv = rel @ v_ax
    r_vals = np.hypot(pu, pv)
    theta = np.arctan2(pv, pu)

    r_hi = float(np.percentile(r_vals, 85))
    r_lo = float(np.percentile(r_vals, 15))
    r_mid = 0.5 * (r_hi + r_lo)

    # Scan across 8 azimuth bins to find axial spacing between successive helical turns
    diffs: list[float] = []
    for k in range(8):
        th0 = -math.pi + (2.0 * math.pi * k) / 8.0
        dth = np.abs(np.arctan2(np.sin(theta - th0), np.cos(theta - th0)))
        mask = (dth < 0.22) & (r_vals >= r_mid)
        if int(np.sum(mask)) < 3:
            continue
        s_bin = np.sort(s_vals[mask])
        clusters: list[float] = []
        cur = [float(s_bin[0])]
        for sv in s_bin[1:]:
            if float(sv) - cur[-1] <= 0.18:
                cur.append(float(sv))
            else:
                clusters.append(float(np.mean(cur)))
                cur = [float(sv)]
        clusters.append(float(np.mean(cur)))
        for idx in range(len(clusters) - 1):
            d = clusters[idx + 1] - clusters[idx]
            if 0.25 <= d <= 4.5:
                diffs.append(d)
    return float(np.median(diffs)) if diffs else 0.0


def detect_threaded_features(
    mcs_solid: TopoDS_Shape,
    records: list[Any],
    intersector: IntCurvesFace_ShapeIntersector | None = None,
) -> tuple[list[ThreadedHoleFeature], set[int]]:
    """Detect modeled 3D helical threads (internal tapped holes & external shafts/screws).

    Returns `(threaded_holes, thread_face_indices)` where `thread_face_indices` contains every
    B-Rep face index belonging to any detected thread so downstream hole/pocket/undercut detectors
    never emit false positives on modeled thread geometry.
    """
    if intersector is None:
        intersector = IntCurvesFace_ShapeIntersector()
        intersector.Load(mcs_solid, 1e-4)

    # 1. Detect periodic coaxial cylindrical, conical, and toroidal thread bands
    periodic_groups: list[dict[str, Any]] = []

    def _collect_periodic_analytic(
        candidates: list[Any],
        min_faces: int,
        min_stations: int,
    ) -> None:
        # Cluster by coaxiality + concavity + matching radius (avoids mixing stepped collars/knurls with threads!)
        ax_clusters: list[tuple[np.ndarray, np.ndarray, bool, float, list[Any]]] = []
        for r in candidates:
            p = np.array(r.axis_origin, dtype=float)
            d = _canonical_unit_dir(np.array(r.axis_direction, dtype=float))
            placed = False
            for gp_pt, gp_dir, gp_conc, gp_r, grp in ax_clusters:
                if (
                    gp_conc == r.is_concave
                    and abs(gp_r - r.radius_mm) <= 0.08
                    and _lines_coaxial(gp_pt, gp_dir, p, d, dist_tol=0.10)
                ):
                    grp.append(r)
                    placed = True
                    break
            if not placed:
                ax_clusters.append((p, d, bool(r.is_concave), float(r.radius_mm), [r]))

        for ax_pt, ax_dir, is_conc, _, grp in ax_clusters:
            if len(grp) < min_faces:
                continue
            # Filter out smooth clearance/shoulder cylinders that are much taller than the periodic thread bands
            heights = [max(0.0, float(r.t_max - r.t_min)) for r in grp]
            med_h = float(np.median(heights)) if heights else 0.0
            if med_h > 0.0:
                grp = [
                    r
                    for r, h in zip(grp, heights)
                    if h <= max(0.85, 2.2 * med_h)
                ]
            if len(grp) < min_faces:
                continue

            # Require >= min_stations distinct axial positions with regular thread-like pitch
            mids = sorted(
                0.5 * sum(_face_axial_radial_bounds(r.face, ax_pt, ax_dir)[:2])
                for r in grp
            )
            uniq_mids: list[float] = []
            for m in mids:
                if not uniq_mids or m - uniq_mids[-1] > 0.14:
                    uniq_mids.append(m)
            if len(uniq_mids) < min_stations:
                continue
            diffs = [uniq_mids[i + 1] - uniq_mids[i] for i in range(len(uniq_mids) - 1)]
            med_diff = float(np.median(diffs))
            if not (0.15 <= med_diff <= 3.5):
                continue
            # Guard against random non-periodic stepped collars: at least half of diffs near median
            near_med = sum(1 for d in diffs if abs(d - med_diff) <= max(0.12, 0.30 * med_diff))
            if near_med < max(2, len(diffs) // 2):
                continue
            s_vals = [_face_axial_radial_bounds(r.face, ax_pt, ax_dir)[:2] for r in grp]
            periodic_groups.append(
                {
                    "axis_pt": ax_pt,
                    "axis_dir": ax_dir,
                    "is_internal": is_conc,
                    "radius_mm": float(np.median([r.radius_mm for r in grp])),
                    "s_span": (min(a for a, _ in s_vals), max(b for _, b in s_vals)),
                    "analytic_faces": list(grp),
                    "bspline_faces": [],
                    "bspline_samples": [],
                }
            )

    cyl_cands = [
        r
        for r in records
        if r.surf_type == GeomAbs_Cylinder
        and r.area_mm2 >= 0.015
        and r.axis_origin is not None
        and r.axis_direction is not None
        and 0.04 <= (r.t_max - r.t_min) <= 2.5
        and 0.5 <= r.radius_mm <= 20.0
    ]
    _collect_periodic_analytic(cyl_cands, min_faces=5, min_stations=4)

    cone_cands = [
        r
        for r in records
        if r.surf_type == GeomAbs_Cone
        and r.area_mm2 >= 0.015
        and r.axis_origin is not None
        and r.axis_direction is not None
        and 0.04 <= (r.t_max - r.t_min) <= 2.5
        and 15.0 <= r.semi_angle_deg <= 75.0
        and 0.5 <= r.radius_mm <= 20.0
    ]
    _collect_periodic_analytic(cone_cands, min_faces=6, min_stations=4)

    torus_cands = [
        r
        for r in records
        if r.surf_type == GeomAbs_Torus
        and r.area_mm2 >= 0.015
        and r.axis_origin is not None
        and r.axis_direction is not None
        and 0.04 <= r.minor_radius_mm <= 1.5
        and 0.5 <= r.radius_mm <= 20.0
    ]
    _collect_periodic_analytic(torus_cands, min_faces=4, min_stations=4)

    # Merge coaxial crest + root periodic groups whose radii differ by thread depth (<= 2.5mm) and axially overlap
    merged_groups: list[dict[str, Any]] = []
    for g in periodic_groups:
        placed = False
        g_lo, g_hi = g["s_span"]
        for mg in merged_groups:
            mg_lo, mg_hi = mg["s_span"]
            overlaps = g_hi >= mg_lo - 1.0 and g_lo <= mg_hi + 1.0
            if (
                mg["is_internal"] == g["is_internal"]
                and overlaps
                and abs(mg["radius_mm"] - g["radius_mm"]) <= 2.5
                and _lines_coaxial(mg["axis_pt"], mg["axis_dir"], g["axis_pt"], g["axis_dir"], dist_tol=0.15)
            ):
                existing = {f.face_index for f in mg["analytic_faces"]}
                for f in g["analytic_faces"]:
                    if f.face_index not in existing:
                        mg["analytic_faces"].append(f)
                        existing.add(f.face_index)
                mg["s_span"] = (min(mg_lo, g_lo), max(mg_hi, g_hi))
                mg["radius_mm"] = max(mg["radius_mm"], g["radius_mm"])
                placed = True
                break
        if not placed:
            merged_groups.append(g)

    # 2. Detect helical BSpline thread flank & root faces via surface-normal cone SVD
    root_candidates: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    unmatched_flanks: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []

    for r in records:
        if r.surf_type != GeomAbs_BSplineSurface or r.area_mm2 < 0.015:
            continue
        pts, norms = _sample_bspline_face(r.face, grid_n=11)
        if len(norms) < 6:
            continue
        N_c = norms - norms.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(N_c, full_matrices=False)
        if S[0] <= 0.1 or S[2] > 0.05 * S[0] or S[1] < 0.08:
            continue
        ax = _canonical_unit_dir(Vt[-1])
        ax_comp = abs(float(np.dot(norms.mean(axis=0), ax)))

        # Estimate axis center point in plane orthogonal to `ax`
        u_ax, v_ax = _orthonormal_basis(ax)
        pu = pts @ u_ax
        pv = pts @ v_ax
        ps = pts @ ax
        center_pt = (
            0.5 * (float(pu.min()) + float(pu.max())) * u_ax
            + 0.5 * (float(pv.min()) + float(pv.max())) * v_ax
            + 0.5 * (float(ps.min()) + float(ps.max())) * ax
        )

        # Determine internal vs external from radial normal sign
        rel = pts - center_pt[None, :]
        rad_vecs = rel - (rel @ ax)[:, None] * ax[None, :]
        rad_mags = np.linalg.norm(rad_vecs, axis=1)
        valid_r = rad_mags > 1e-4
        if np.any(valid_r):
            rad_u = rad_vecs[valid_r] / rad_mags[valid_r, None]
            radial_dots = np.einsum("ij,ij->i", norms[valid_r], rad_u)
            is_int = float(np.median(radial_dots)) < 0.0
        else:
            is_int = False

        if 0.25 <= ax_comp <= 0.97:
            # Try attaching to an existing periodic analytic group first (exact axis origin!)
            attached = False
            for mg in merged_groups:
                if abs(float(np.dot(ax, mg["axis_dir"]))) >= 0.985:
                    # Verify spatial proximity: BSpline points must lie within ~1.4x max radius of mg axis
                    dists = np.linalg.norm(
                        (pts - mg["axis_pt"][None, :])
                        - ((pts - mg["axis_pt"][None, :]) @ mg["axis_dir"])[:, None] * mg["axis_dir"][None, :],
                        axis=1,
                    )
                    max_r_mg = max(f.radius_mm for f in mg["analytic_faces"])
                    if float(np.max(dists)) <= max(max_r_mg * 1.45, max_r_mg + 1.0):
                        mg["bspline_faces"].append(r)
                        mg["bspline_samples"].append((pts, norms))
                        attached = True
                        break
            if not attached:
                unmatched_flanks.append((r, center_pt, ax, pts, norms, is_int))
        elif ax_comp < 0.25:
            root_candidates.append((r, center_pt, ax, pts, norms))

    # Cluster unmatched pure-BSpline helical flanks into standalone thread groups
    for r, center_pt, ax, pts, norms, is_int in unmatched_flanks:
        placed = False
        for mg in merged_groups:
            if abs(float(np.dot(ax, mg["axis_dir"]))) >= 0.985 and _point_to_line_dist(
                center_pt, mg["axis_pt"], mg["axis_dir"]
            ) <= 1.2:
                mg["bspline_faces"].append(r)
                mg["bspline_samples"].append((pts, norms))
                placed = True
                break
        if not placed:
            merged_groups.append(
                {
                    "axis_pt": center_pt,
                    "axis_dir": ax,
                    "is_internal": is_int,
                    "analytic_faces": [],
                    "bspline_faces": [r],
                    "bspline_samples": [(pts, norms)],
                }
            )

    # Attach coaxial helical root/crest BSpline ribbons (ax_comp < 0.25) to matching thread groups
    for r, center_pt, ax, pts, norms in root_candidates:
        for mg in merged_groups:
            if abs(float(np.dot(ax, mg["axis_dir"]))) >= 0.985 and _point_to_line_dist(
                center_pt, mg["axis_pt"], mg["axis_dir"]
            ) <= 1.2:
                mg["bspline_faces"].append(r)
                mg["bspline_samples"].append((pts, norms))
                break

    # Also absorb small cropped BSpline runout fragments sitting right on a detected thread cylinder
    # (e.g. thread exit fragments on curved OD of 6435K12_1 where UV normal spread is partial).
    used_fids: set[int] = {
        f.face_index
        for mg in merged_groups
        for f in (mg["analytic_faces"] + mg["bspline_faces"])
    }
    for mg in merged_groups:
        ax_pt = mg["axis_pt"]
        ax_dir = mg["axis_dir"]
        all_f = mg["analytic_faces"] + mg["bspline_faces"]
        if not all_f:
            continue
        s_lo_g = float("inf")
        s_hi_g = float("-inf")
        r_max_g = 0.0
        for f in all_f:
            sl, sh, _, rm = _face_axial_radial_bounds(f.face, ax_pt, ax_dir)
            s_lo_g = min(s_lo_g, sl)
            s_hi_g = max(s_hi_g, sh)
            r_max_g = max(r_max_g, rm)
        for r in records:
            if r.face_index in used_fids or r.surf_type != GeomAbs_BSplineSurface:
                continue
            if r.area_mm2 > 6.0:
                continue
            sl, sh, _, rm = _face_axial_radial_bounds(r.face, ax_pt, ax_dir)
            if rm <= r_max_g + 0.15 and sl >= s_lo_g - 1.5 and sh <= s_hi_g + 1.5:
                mg["bspline_faces"].append(r)
                used_fids.add(r.face_index)

    # 3. Build structured ThreadedHoleFeature descriptors
    threaded_holes: list[ThreadedHoleFeature] = []
    thread_face_indices: set[int] = set()

    for mg in merged_groups:
        analytic_faces: list[Any] = mg["analytic_faces"]
        bspline_faces: list[Any] = mg["bspline_faces"]
        all_faces = analytic_faces + bspline_faces
        if not all_faces:
            continue

        ax_pt: np.ndarray = mg["axis_pt"]
        ax_dir: np.ndarray = _canonical_unit_dir(mg["axis_dir"])
        is_internal: bool = bool(mg["is_internal"])

        # Refine radii & axial span from all analytic + BSpline faces
        s_lo = float("inf")
        s_hi = float("-inf")
        r_candidates: list[float] = []

        for f in analytic_faces:
            sl, sh, rmin_f, rmax_f = _face_axial_radial_bounds(f.face, ax_pt, ax_dir)
            s_lo = min(s_lo, sl)
            s_hi = max(s_hi, sh)
            if f.surf_type == GeomAbs_Cylinder and f.radius_mm > 0.0:
                r_candidates.append(float(f.radius_mm))
            else:
                r_candidates.extend([rmin_f, rmax_f])

        all_bsp_pts: list[np.ndarray] = []
        for pts, _ in mg["bspline_samples"]:
            if len(pts) > 0:
                all_bsp_pts.append(pts)
        for f in bspline_faces:
            sl, sh, rmin_f, rmax_f = _face_axial_radial_bounds(f.face, ax_pt, ax_dir)
            s_lo = min(s_lo, sl)
            s_hi = max(s_hi, sh)
            if rmax_f > 0.1:
                r_candidates.append(rmax_f)
            if rmin_f > 0.1:
                r_candidates.append(rmin_f)

        bsp_pts_arr = np.vstack(all_bsp_pts) if all_bsp_pts else np.zeros((0, 3))
        if len(bsp_pts_arr) > 0:
            rel = bsp_pts_arr - ax_pt[None, :]
            s_bsp = rel @ ax_dir
            r_bsp = np.linalg.norm(rel - s_bsp[:, None] * ax_dir[None, :], axis=1)
            s_lo = min(s_lo, float(s_bsp.min()))
            s_hi = max(s_hi, float(s_bsp.max()))
            r_candidates.append(float(np.percentile(r_bsp, 99)))
            r_candidates.append(float(np.percentile(r_bsp, 1)))

        if not r_candidates or not math.isfinite(s_lo) or not math.isfinite(s_hi):
            continue

        depth_mm = max(0.0, s_hi - s_lo)
        if depth_mm < 0.4:
            continue

        major_r = max(r_candidates)
        minor_r = min(r for r in r_candidates if r > 0.2 * major_r)
        major_dia = round(2.0 * major_r, 4)
        minor_dia = round(2.0 * minor_r, 4)

        pitch_mm = _estimate_pitch_from_periodic_faces(analytic_faces, ax_pt, ax_dir)
        if pitch_mm <= 0.05 and len(bsp_pts_arr) > 0:
            pitch_mm = _estimate_pitch_from_bspline_samples(bsp_pts_arr, ax_pt, ax_dir)

        # Fallback estimate from radial thread height (ISO/UTS 60° thread H_real ≈ 0.54..0.65 * pitch)
        if pitch_mm <= 0.05 and major_dia > minor_dia + 0.15:
            pitch_mm = (major_dia - minor_dia) / 1.15

        pitch_mm = round(float(pitch_mm), 4)
        if not (0.20 <= pitch_mm <= 4.5):
            continue
        if (major_dia - minor_dia) > 6.5 and not bspline_faces:
            continue
        std_guess = match_thread_standard(major_dia, pitch_mm)

        # If matched to a standard and minor_dia collapsed onto major_dia (crest-only cylinders), refine minor_dia
        if minor_dia >= major_dia - 0.1 and pitch_mm > 0.05:
            minor_dia = round(max(0.5, major_dia - 1.0825 * pitch_mm), 4)

        pt_hi = ax_pt + s_hi * ax_dir
        pt_lo = ax_pt + s_lo * ax_dir
        mid_pt = 0.5 * (pt_hi + pt_lo)

        open_hi = len(_ray_hits(intersector, pt_hi + 0.08 * ax_dir, ax_dir)) == 0
        open_lo = len(_ray_hits(intersector, pt_lo - 0.08 * ax_dir, -ax_dir)) == 0
        is_through = bool(open_hi and open_lo)

        tilt_deg = _tilt_from_cardinal_deg(ax_dir)
        if tilt_deg > 5.2:
            accessible_from = ["ANGLED"]
            inward_dir = -ax_dir
        else:
            accessible_from = []
            if open_hi:
                lbl = _orientation_label(ax_dir)
                if lbl != "other":
                    accessible_from.append(lbl)
            if open_lo:
                lbl = _orientation_label(-ax_dir)
                if lbl != "other":
                    accessible_from.append(lbl)
            if open_hi and (not open_lo or pt_hi[2] >= pt_lo[2]):
                inward_dir = -ax_dir
            elif open_lo:
                inward_dir = ax_dir
            else:
                inward_dir = -ax_dir

        fids = sorted({f.face_index for f in all_faces})
        thread_face_indices.update(fids)

        threaded_holes.append(
            ThreadedHoleFeature(
                thread_id=f"thread_{len(threaded_holes) + 1}",
                center=_round_vec3(mid_pt, 4),
                axis_direction=_round_vec3(inward_dir, 4),
                major_diameter_mm=major_dia,
                minor_diameter_mm=minor_dia,
                pitch_mm=pitch_mm,
                depth_mm=round(depth_mm, 4),
                is_internal=is_internal,
                is_through=is_through,
                standard_guess=std_guess,
                face_indices=fids,
                accessible_from=accessible_from,
            )
        )

    threaded_holes.sort(
        key=lambda t: (
            not t.is_internal,
            round(t.major_diameter_mm, 2),
            round(t.center[0], 2),
            round(t.center[1], 2),
        )
    )
    for i, th in enumerate(threaded_holes, start=1):
        th.thread_id = f"thread_{i}"

    return threaded_holes, thread_face_indices
