"""Deterministic 3-axis vertical CNC mill CAM & RS-274 G-code compiler (Canonical MCS)."""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from zerocam.cam import (
    lookup_tool_speed_and_chipload,
    load_tool_library,
    resolve_material_spec,
    sanitize_filename,
)
from zerocam.cam.posts import get_post_processor, repost_gcode
from zerocam.config import (
    DEFAULT_POST_PROCESSOR,
    FINISH_DEFLECTION_LIMIT_MM,
    MACHINE_CONFIG,
    MACHINE_MAX_POWER_KW,
    MACHINE_MAX_RPM,
    MACHINE_RAPID_MM_MIN,
    MACHINE_TOOL_CHANGE_SEC,
    MCS_CONFIG,
    ROUGH_DEFLECTION_LIMIT_MM,
    TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM,
)
from zerocam.models import (
    BodyFeatures,
    BoundingBox,
    HoleFeature,
    MaterialSpec,
    PartPolicyDecision,
    PocketFeature,
    ProcessType,
    SetupProgram,
    ThreadedHoleFeature,
    ToolSpec,
    ToolpathMove,
)

# Canonical 6-face orthogonal setup frame table (bit-exact with voxel_sim & independent_3d_verifier)
# p_local = R @ (p_canon - c_part) - (0, 0, dz_s / 2), where c_part = (0, 0, -dz / 2)
_SETUP_AXIS_META: dict[str, dict[str, Any]] = {
    "+Z": {
        "setup_id": "OP10_TOP",
        "wcs": "G54",
        "euler": (0.0, 0.0, 0.0),
        "jaw": "Top face up (+Z)",
        "R": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        "axis_vec": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    },
    "-Z": {
        "setup_id": "OP20_BOTTOM",
        "wcs": "G55",
        "euler": (180.0, 0.0, 0.0),
        "jaw": "Bottom face up (-Z), flipped 180 deg around X",
        "R": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        "axis_vec": np.array([0.0, 0.0, -1.0], dtype=np.float64),
    },
    "+X": {
        "setup_id": "OP30_SIDE_PX",
        "wcs": "G56",
        "euler": (0.0, -90.0, 0.0),
        "jaw": "Right face (+X) up, rotated -90 deg around Y",
        "R": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        "axis_vec": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    },
    "-X": {
        "setup_id": "OP30_SIDE_NX",
        "wcs": "G56",
        "euler": (0.0, 90.0, 0.0),
        "jaw": "Left face (-X) up, rotated +90 deg around Y",
        "R": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
        "axis_vec": np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    },
    "+Y": {
        "setup_id": "OP40_SIDE_PY",
        "wcs": "G57",
        "euler": (90.0, 0.0, 0.0),
        "jaw": "Back face (+Y) up, rotated +90 deg around X",
        "R": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        "axis_vec": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    },
    "-Y": {
        "setup_id": "OP40_SIDE_NY",
        "wcs": "G57",
        "euler": (-90.0, 0.0, 0.0),
        "jaw": "Front face (-Y) up, rotated -90 deg around X",
        "R": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
        "axis_vec": np.array([0.0, -1.0, 0.0], dtype=np.float64),
    },
}


def _material_plunge_cap(material: MaterialSpec) -> float:
    cat = (material.category or "aluminum").strip().lower()
    if cat in ("aluminum", "brass", "polymer", "plastic"):
        return 1500.0
    return 600.0


def _safe_plunge_feed(
    xy_feed: float,
    tool: ToolSpec | None,
    material: MaterialSpec,
) -> float:
    """Compute a strictly safe downward Z plunge feedrate (mm/min)."""
    mat_cap = _material_plunge_cap(material)
    if tool is not None and tool.tool_type in ("thread_mill", "tap"):
        cap = min(300.0, mat_cap)
        return round(max(40.0, min(float(xy_feed), cap)), 1)
    cap = min(0.35 * max(100.0, float(xy_feed)), mat_cap)
    return round(max(40.0, min(float(xy_feed), cap)), 1)


def _setup_part_dims(dx: float, dy: float, dz: float, axis: str) -> tuple[float, float, float]:
    ax = (axis or "+Z").strip().upper()
    if ax in ("+X", "-X"):
        return float(dz), float(dy), float(dx)
    if ax in ("+Y", "-Y"):
        return float(dx), float(dz), float(dy)
    return float(dx), float(dy), float(dz)


def _transform_point_to_setup(
    pt: tuple[float, float, float],
    dx: float,
    dy: float,
    dz: float,
    axis: str,
) -> tuple[float, float, float]:
    ax = (axis or "+Z").strip().upper()
    meta = _SETUP_AXIS_META.get(ax, _SETUP_AXIS_META["+Z"])
    _, _, dz_s = _setup_part_dims(dx, dy, dz, ax)
    rel = np.array([float(pt[0]), float(pt[1]), float(pt[2]) + 0.5 * dz], dtype=np.float64)
    loc = meta["R"] @ rel - np.array([0.0, 0.0, 0.5 * dz_s], dtype=np.float64)
    return float(loc[0]), float(loc[1]), float(loc[2])


def _transform_vec_to_setup(vec: tuple[float, float, float], axis: str) -> tuple[float, float, float]:
    ax = (axis or "+Z").strip().upper()
    meta = _SETUP_AXIS_META.get(ax, _SETUP_AXIS_META["+Z"])
    v = meta["R"] @ np.array([float(vec[0]), float(vec[1]), float(vec[2])], dtype=np.float64)
    return float(v[0]), float(v[1]), float(v[2])


def _poly_from_pts(pts: list[tuple[float, float]]) -> Polygon | None:
    if len(pts) < 3:
        return None
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.area <= 1e-4:
        return None
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    return poly if isinstance(poly, Polygon) and poly.area > 1e-4 else None


def _extract_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-4 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 1e-4]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _read_stl_triangles(stl_path: Path) -> np.ndarray | None:
    """Read binary or ASCII STL into shape (N, 3, 3) float64 array."""
    try:
        raw = stl_path.read_bytes()
    except OSError:
        return None
    if len(raw) < 84:
        return None

    # Check binary STL size match first
    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_len = 84 + tri_count * 50
    if tri_count > 0 and len(raw) == expected_len:
        dt = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        arr = np.frombuffer(raw, dtype=dt, offset=84, count=tri_count)
        tris = np.stack([arr["v0"], arr["v1"], arr["v2"]], axis=1).astype(np.float64)
        return tris

    # ASCII fallback
    try:
        text = raw.decode("utf-8", errors="ignore")
    except Exception:
        return None
    verts: list[list[float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(verts) < 3:
        return None
    usable = (len(verts) // 3) * 3
    return np.asarray(verts[:usable], dtype=np.float64).reshape(-1, 3, 3)


def _sanitize_comment_text(text: str) -> str:
    """Ensure RS-274 comments never contain nested parentheses."""
    return (text or "").replace("(", "[").replace(")", "]")


def _extract_part_xy_outline(
    body: BodyFeatures,
    mcs_dx: float,
    mcs_dy: float,
    flip_x: bool = False,
) -> Polygon:
    """Return conservative outer XY silhouette in setup MCS coordinates."""
    fallback = box(-mcs_dx / 2.0, -mcs_dy / 2.0, mcs_dx / 2.0, mcs_dy / 2.0)

    # Prefer exact B-Rep outer XY contour extracted on mcs_solid (Upgrade 4)
    if body.outer_contour_2d and len(body.outer_contour_2d) >= 3:
        raw_pts = (
            [(float(x), -float(y)) for x, y in body.outer_contour_2d]
            if flip_x
            else [(float(x), float(y)) for x, y in body.outer_contour_2d]
        )
        poly = _poly_from_pts(raw_pts)
        if poly is not None and poly.area > 1.0:
            bx0, by0, bx1, by1 = poly.bounds
            b_dx, b_dy = bx1 - bx0, by1 - by0
            if max(b_dx, b_dy) >= 0.5 * max(mcs_dx, mcs_dy, 1.0):
                return Polygon(poly.exterior).buffer(0)

    if not body.stl_path:
        return fallback
    stl_file = Path(body.stl_path)
    if not stl_file.is_file():
        return fallback

    tris = _read_stl_triangles(stl_file)
    if tris is None or len(tris) == 0:
        return fallback

    # Check whether STL is already centered in MCS; align if needed
    pts = tris.reshape(-1, 3)
    xmin, ymin, _ = pts.min(axis=0)
    xmax, ymax, zmax = pts.max(axis=0)
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0
    if abs(cx) > 0.5 or abs(cy) > 0.5 or abs(zmax) > 0.5:
        pts = pts - np.array([cx, cy, zmax], dtype=np.float64)
        tris = pts.reshape(-1, 3, 3)

    if flip_x:
        tris = tris.copy()
        tris[:, :, 1] = -tris[:, :, 1]

    # Rasterize XY triangle footprints on a ~0.5mm grid without snapping curved/rounded parts to AABB
    res = max(0.5, max(mcs_dx, mcs_dy) / 200.0)
    nx = max(16, int(math.ceil((mcs_dx + 2.0) / res)))
    ny = max(16, int(math.ceil((mcs_dy + 2.0) / res)))
    xs = np.linspace(-mcs_dx / 2.0, mcs_dx / 2.0, nx)
    ys = np.linspace(-mcs_dy / 2.0, mcs_dy / 2.0, ny)

    grid = np.zeros((ny, nx), dtype=bool)
    x0 = tris[:, 0, 0]
    y0 = tris[:, 0, 1]
    x1 = tris[:, 1, 0]
    y1 = tris[:, 1, 1]
    x2 = tris[:, 2, 0]
    y2 = tris[:, 2, 1]

    tri_xmin = np.minimum(np.minimum(x0, x1), x2)
    tri_xmax = np.maximum(np.maximum(x0, x1), x2)
    tri_ymin = np.minimum(np.minimum(y0, y1), y2)
    tri_ymax = np.maximum(np.maximum(y0, y1), y2)

    ix0 = np.clip(np.searchsorted(xs, tri_xmin, side="left") - 1, 0, nx - 1)
    ix1 = np.clip(np.searchsorted(xs, tri_xmax, side="right"), 0, nx - 1)
    iy0 = np.clip(np.searchsorted(ys, tri_ymin, side="left") - 1, 0, ny - 1)
    iy1 = np.clip(np.searchsorted(ys, tri_ymax, side="right"), 0, ny - 1)

    for idx in range(len(tris)):
        a_x0, a_y0 = x0[idx], y0[idx]
        a_x1, a_y1 = x1[idx], y1[idx]
        a_x2, a_y2 = x2[idx], y2[idx]
        denom = (a_y1 - a_y2) * (a_x0 - a_x2) + (a_x2 - a_x1) * (a_y0 - a_y2)
        if abs(denom) < 1e-10:
            continue
        gx = xs[ix0[idx] : ix1[idx] + 1][None, :]
        gy = ys[iy0[idx] : iy1[idx] + 1][:, None]
        w0 = ((a_y1 - a_y2) * (gx - a_x2) + (a_x2 - a_x1) * (gy - a_y2)) / denom
        w1 = ((a_y2 - a_y0) * (gx - a_x2) + (a_x0 - a_x2) * (gy - a_y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        grid[iy0[idx] : iy1[idx] + 1, ix0[idx] : ix1[idx] + 1] |= inside

    fill_frac = float(grid.mean())
    corners_filled = bool(grid[0, 0] and grid[0, -1] and grid[-1, 0] and grid[-1, -1])
    if fill_frac >= 0.995 and corners_filled:
        return fallback

    # Merge contiguous occupied row spans into horizontal strips for fast exact silhouette extraction
    strips: list[Polygon] = []
    dx_cell = (xs[1] - xs[0]) if nx > 1 else res
    dy_cell = (ys[1] - ys[0]) if ny > 1 else res
    half_x = dx_cell * 0.55
    half_y = dy_cell * 0.55
    for r_i in range(ny):
        row = grid[r_i]
        if not np.any(row):
            continue
        py = float(ys[r_i])
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1) - 1
        for c0, c1 in zip(starts, ends):
            strips.append(
                box(
                    float(xs[c0]) - half_x,
                    py - half_y,
                    float(xs[c1]) + half_x,
                    py + half_y,
                )
            )
    if not strips:
        return fallback
    merged = unary_union(strips).simplify(res * 0.45, preserve_topology=True)
    largest = max(_extract_polygons(merged), key=lambda g: g.area, default=fallback)
    return Polygon(largest.exterior).buffer(0)


class _MillingProgramBuilder:
    """Synchronized RS-274 G-code writer and ToolpathMove recorder."""

    def __init__(
        self,
        program_number: int,
        title_comment: str,
        work_offset: str,
        safe_z: float,
        plunge_clear_z: float,
        max_plunge_feed: float = 1500.0,
    ) -> None:
        self.lines: list[str] = []
        self.moves: list[ToolpathMove] = []
        self.tools_used: dict[str, ToolSpec] = {}
        self.tool_change_count: int = 0
        self.safe_z = float(safe_z)
        self.plunge_clear_z = float(plunge_clear_z)
        self.max_plunge_feed = float(max_plunge_feed)

        self.cx: float = 0.0
        self.cy: float = 0.0
        self.cz: float = float(safe_z)
        self.active_tool: ToolSpec | None = None
        self.active_rpm: int = 0
        self.active_feed: float = 0.0
        self.coolant_on: bool = False
        self.total_time_sec: float = 0.0

        self._emit_raw("%")
        self._emit_raw(f"O{program_number:04d} ({_sanitize_comment_text(title_comment)})")
        self._emit_raw(f"G90 G21 G17 {work_offset}")

    def _emit_raw(self, text: str) -> int:
        if text.startswith("(") and text.endswith(")") and len(text) >= 2:
            inner = _sanitize_comment_text(text[1:-1])
            text = f"({inner})"
        self.lines.append(text)
        return len(self.lines)

    def comment(self, text: str) -> None:
        self._emit_raw(f"({_sanitize_comment_text(text)})")

    def tool_change(self, tool: ToolSpec, rpm: int, coolant: bool = True) -> None:
        if self.active_tool is not None and self.active_tool.tool_id == tool.tool_id:
            if rpm != self.active_rpm:
                self.active_rpm = int(rpm)
                self._emit_raw(f"S{self.active_rpm} M03")
            return

        # Safe retract before tool change (only after an active tool has started cutting)
        if self.active_tool is not None:
            self.safe_retract(operation="tool_change_retract")
        elif self.cz < self.safe_z - 1e-4:
            self.rapid_z(self.safe_z, operation="tool_change_retract")
        if self.coolant_on:
            self._emit_raw("M09")
            self.coolant_on = False
        if self.active_tool is not None:
            self._emit_raw("M05")

        self.tools_used[tool.tool_id] = tool
        self.tool_change_count += 1
        self.total_time_sec += MACHINE_TOOL_CHANGE_SEC
        self.active_tool = tool
        self.active_rpm = int(rpm)

        clean_tool_name = _sanitize_comment_text(tool.name)
        self._emit_raw(
            f"(TOOL: T{tool.tool_number} D{tool.diameter_mm:.1f} Z{tool.flute_count} "
            f"FLUTES={tool.flute_count} STICKOUT={tool.stickout_mm:.1f} "
            f"FLUTE_LENGTH={tool.flute_length_mm:.1f} {clean_tool_name})"
        )
        ln = self._emit_raw(f"T{tool.tool_number} M06")
        self.moves.append(
            ToolpathMove(
                move_type="tool_change",
                g_code="M06",
                spindle_rpm=self.active_rpm,
                tool_id=tool.tool_id,
                tool_number=tool.tool_number,
                tool_diameter_mm=tool.diameter_mm,
                operation="tool_change",
                line_number=ln,
                comment=tool.name,
            )
        )
        self._emit_raw(f"S{self.active_rpm} M03")
        if coolant:
            self._emit_raw("M08")
            self.coolant_on = True
        self.rapid_z(self.safe_z, operation="post_tool_change_z")

    def rapid_z(self, z: float, operation: str = "retract") -> None:
        z = float(z)
        if abs(z - self.cz) < 1e-4:
            return
        dist = abs(z - self.cz)
        self.total_time_sec += dist / (MACHINE_RAPID_MM_MIN / 60.0)
        ln = self._emit_raw(f"G00 Z{z:.3f}")
        self.cz = z
        self.moves.append(
            ToolpathMove(
                move_type="rapid",
                g_code="G00",
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                line_number=ln,
            )
        )

    def safe_retract(self, operation: str = "safe_retract", retract_feed: float = 1500.0) -> None:
        """Retract cleanly above stock top using G01 if below plunge clearance, then G00 to safe_z."""
        if self.cz < self.plunge_clear_z - 1e-4:
            self.linear_move(
                z=self.plunge_clear_z,
                feed=retract_feed,
                operation=operation,
                is_finishing=False,
            )
        if self.cz < self.safe_z - 1e-4:
            self.rapid_z(self.safe_z, operation=operation)

    def rapid_xy(self, x: float, y: float, operation: str = "rapid_xy") -> None:
        """Always retract to safe_z (>= +10.0) before any lateral G00 move."""
        if self.cz < self.safe_z - 1e-4:
            self.safe_retract(operation=f"{operation}_retract")
        x, y = float(x), float(y)
        if math.hypot(x - self.cx, y - self.cy) < 1e-4:
            return
        dist = math.hypot(x - self.cx, y - self.cy)
        self.total_time_sec += dist / (MACHINE_RAPID_MM_MIN / 60.0)
        ln = self._emit_raw(f"G00 X{x:.3f} Y{y:.3f}")
        self.cx, self.cy = x, y
        self.moves.append(
            ToolpathMove(
                move_type="rapid",
                g_code="G00",
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                line_number=ln,
            )
        )

    def rapid_approach(self, x: float, y: float, operation: str = "approach") -> None:
        """Retract >= +10.0, rapid to XY, then rapid only down to plunge_clear_z (+3.0)."""
        self.rapid_xy(x, y, operation=operation)
        self.rapid_z(self.plunge_clear_z, operation=operation)

    def linear_move(
        self,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
        feed: float | None = None,
        operation: str = "cut",
        is_finishing: bool = False,
    ) -> None:
        nx = float(x) if x is not None else self.cx
        ny = float(y) if y is not None else self.cy
        nz = float(z) if z is not None else self.cz
        dist = math.sqrt((nx - self.cx) ** 2 + (ny - self.cy) ** 2 + (nz - self.cz) ** 2)
        if dist < 1e-5 and feed is None:
            return

        eff_feed = float(feed) if feed is not None else max(50.0, self.active_feed)
        is_downward_z = z is not None and nz < self.cz - 1e-6
        if is_downward_z:
            tool_cap = (
                min(300.0, self.max_plunge_feed)
                if (self.active_tool is not None and self.active_tool.tool_type in ("thread_mill", "tap"))
                else self.max_plunge_feed
            )
            eff_feed = round(min(eff_feed, tool_cap), 1)
        words = ["G01"]
        if x is not None:
            words.append(f"X{nx:.3f}")
        if y is not None:
            words.append(f"Y{ny:.3f}")
        if z is not None:
            words.append(f"Z{nz:.3f}")
        if is_downward_z or (feed is not None and abs(eff_feed - self.active_feed) > 0.1):
            words.append(f"F{eff_feed:.1f}")
        self.active_feed = eff_feed

        self.total_time_sec += dist / max(1.0, eff_feed / 60.0)
        ln = self._emit_raw(" ".join(words))
        self.cx, self.cy, self.cz = nx, ny, nz
        self.moves.append(
            ToolpathMove(
                move_type="linear",
                g_code="G01",
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                feed_mm_min=round(eff_feed, 1),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                is_finishing=is_finishing,
                line_number=ln,
            )
        )

    def arc_move(
        self,
        clockwise: bool,
        x: float,
        y: float,
        i_off: float,
        j_off: float,
        z: float | None = None,
        feed: float | None = None,
        operation: str = "arc",
        is_finishing: bool = False,
    ) -> None:
        nx, ny = float(x), float(y)
        nz = float(z) if z is not None else self.cz
        eff_feed = float(feed) if feed is not None else max(50.0, self.active_feed)
        gcode = "G02" if clockwise else "G03"

        r = math.hypot(i_off, j_off)
        ic = self.cx + i_off
        jc = self.cy + j_off
        a0 = math.atan2(self.cy - jc, self.cx - ic)
        a1 = math.atan2(ny - jc, nx - ic)
        if clockwise:
            delta = (a0 - a1) % (2.0 * math.pi)
        else:
            delta = (a1 - a0) % (2.0 * math.pi)
        if delta < 1e-6:
            delta = 2.0 * math.pi
        arc_len = math.hypot(r * delta, nz - self.cz)

        words = [gcode, f"X{nx:.3f}", f"Y{ny:.3f}"]
        if z is not None:
            words.append(f"Z{nz:.3f}")
        words.extend([f"I{i_off:.3f}", f"J{j_off:.3f}"])
        if feed is not None and abs(eff_feed - self.active_feed) > 0.1:
            words.append(f"F{eff_feed:.1f}")
        self.active_feed = eff_feed

        self.total_time_sec += arc_len / max(1.0, eff_feed / 60.0)
        ln = self._emit_raw(" ".join(words))
        self.cx, self.cy, self.cz = nx, ny, nz
        self.moves.append(
            ToolpathMove(
                move_type="arc_cw" if clockwise else "arc_ccw",
                g_code=gcode,
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                i=round(i_off, 3),
                j=round(j_off, 3),
                feed_mm_min=round(eff_feed, 1),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                is_finishing=is_finishing,
                line_number=ln,
            )
        )

    def drill_cycle(
        self,
        x: float,
        y: float,
        z_bottom: float,
        r_plane: float,
        peck_q: float | None,
        feed: float,
        operation: str = "drill",
        cycle_code: str | None = None,
    ) -> None:
        self.rapid_approach(x, y, operation=f"{operation}_approach")
        eff_feed = float(feed)
        self.active_feed = eff_feed
        if cycle_code == "G85":
            gcode = "G85"
            line = f"G85 X{x:.3f} Y{y:.3f} Z{z_bottom:.3f} R{r_plane:.3f} F{eff_feed:.1f}"
        elif peck_q is not None and peck_q > 0.0:
            gcode = "G83"
            line = f"G83 X{x:.3f} Y{y:.3f} Z{z_bottom:.3f} R{r_plane:.3f} Q{peck_q:.3f} F{eff_feed:.1f}"
        else:
            gcode = "G81"
            line = f"G81 X{x:.3f} Y{y:.3f} Z{z_bottom:.3f} R{r_plane:.3f} F{eff_feed:.1f}"

        depth = abs(r_plane - z_bottom)
        self.total_time_sec += depth / max(1.0, eff_feed / 60.0) * (1.15 if gcode == "G85" else 1.4)
        ln = self._emit_raw(line)
        self.cx, self.cy, self.cz = float(x), float(y), float(r_plane)
        self.moves.append(
            ToolpathMove(
                move_type="drill_cycle",
                g_code=gcode,
                x=round(x, 3),
                y=round(y, 3),
                z=round(z_bottom, 3),
                r=round(r_plane, 3),
                feed_mm_min=round(eff_feed, 1),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                line_number=ln,
            )
        )
        self._emit_raw("G80")
        self.rapid_z(self.safe_z, operation=f"{operation}_retract")

    def rigid_tap_cycle(
        self,
        x: float,
        y: float,
        z_bottom: float,
        r_plane: float,
        pitch_mm: float,
        rpm: int,
        operation: str = "rigid_tap",
    ) -> None:
        self.rapid_approach(x, y, operation=f"{operation}_approach")
        eff_rpm = max(100, int(rpm))
        eff_feed = round(max(20.0, float(eff_rpm) * float(pitch_mm)), 1)
        self.active_feed = eff_feed
        line = f"G84 X{x:.3f} Y{y:.3f} Z{z_bottom:.3f} R{r_plane:.3f} F{eff_feed:.1f}"
        depth = abs(r_plane - z_bottom)
        self.total_time_sec += (2.0 * depth) / max(1.0, eff_feed / 60.0) + 0.4
        ln = self._emit_raw(line)
        self.cx, self.cy, self.cz = float(x), float(y), float(r_plane)
        self.moves.append(
            ToolpathMove(
                move_type="drill_cycle",
                g_code="G84",
                x=round(x, 3),
                y=round(y, 3),
                z=round(z_bottom, 3),
                r=round(r_plane, 3),
                feed_mm_min=eff_feed,
                spindle_rpm=eff_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                is_finishing=True,
                line_number=ln,
            )
        )
        self._emit_raw("G80")
        self.rapid_z(self.safe_z, operation=f"{operation}_retract")

    def finish_program(self) -> str:
        self.safe_retract(operation="program_end")
        if self.coolant_on:
            self._emit_raw("M09")
            self.coolant_on = False
        self._emit_raw("M05")
        self._emit_raw("M30")
        self._emit_raw("%")
        return "\n".join(self.lines) + "\n"


def _compute_cutting_params(
    tool: ToolSpec,
    material: MaterialSpec,
    ae_planned: float,
    ap_desired: float,
    is_finishing: bool = False,
    repair_params: dict[str, Any] | None = None,
    worst_case_ae: float | None = None,
    *,
    tight_tolerance: bool = False,
    ignore_max_doc: bool = False,
    fin_feed_scale: float | None = None,
) -> tuple[int, float, float, float]:
    """Compute (rpm, feed_mm_min, ap_mm, ae_mm) respecting deflection & spindle power."""
    rp = repair_params or {}
    feed_scale = float(rp.get("feed_scale", 1.0))
    doc_scale = float(rp.get("doc_scale", 1.0))
    woc_scale = float(rp.get("woc_scale", 1.0))
    rpm_cap = rp.get("rpm_cap")
    aggressive = bool(rp.get("aggressive_preset", False))

    vc, fz = lookup_tool_speed_and_chipload(tool, material)
    rpm = int(round((1000.0 * vc) / (math.pi * max(0.5, tool.diameter_mm))))
    max_allowed_rpm = min(MACHINE_MAX_RPM, int(tool.max_rpm))
    if rpm_cap is not None:
        max_allowed_rpm = min(max_allowed_rpm, int(rpm_cap))
    rpm = max(400, min(rpm, max_allowed_rpm))

    if is_finishing:
        fz *= float(fin_feed_scale) if fin_feed_scale is not None else 0.72
    fz = max(0.005, fz * feed_scale)
    feed = rpm * tool.flute_count * fz

    ae = max(0.1, ae_planned * woc_scale)
    ae = min(tool.diameter_mm, ae)
    ap = max(0.15, ap_desired * doc_scale)
    if ignore_max_doc and not aggressive:
        ap = min(ap, float(tool.flute_length_mm) * 0.85 * doc_scale)
    elif tool.max_doc_mm is not None and not aggressive:
        ap = min(ap, float(tool.max_doc_mm) * doc_scale)

    if aggressive:
        # Deliberately apply aggressive multiplier (e.g. Gate 4 test) so repair loop must tune it
        agg_doc = max(ap * 3.0, min(10.0, max(6.0, tool.diameter_mm * 0.95))) * doc_scale
        agg_feed = feed * 3.5
        return rpm, round(max(60.0, agg_feed), 1), round(max(0.25, agg_doc), 3), round(ae, 3)

    # Analytical physics safety clamping (using worst-case slot/voxel engagement)
    ae_eval = worst_case_ae if worst_case_ae is not None else ae
    ae_eval = max(ae, min(tool.diameter_mm, ae_eval))
    if is_finishing and tight_tolerance:
        ae_eval = max(ae_eval, min(tool.diameter_mm, 0.50))

    if is_finishing:
        base_defl = TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM if tight_tolerance else FINISH_DEFLECTION_LIMIT_MM
        deflection_limit = base_defl * 0.72
    else:
        deflection_limit = ROUGH_DEFLECTION_LIMIT_MM * 0.62
    power_limit = MACHINE_MAX_POWER_KW * 0.65

    E_mpa = tool.youngs_modulus_gpa * 1000.0
    I_mm4 = math.pi * (tool.diameter_mm ** 4) / 64.0
    L_mm = tool.stickout_mm

    for _ in range(14):
        fz_curr = feed / max(1.0, float(rpm * tool.flute_count))
        ratio_ae = max(0.02, min(1.0, ae_eval / max(0.5, tool.diameter_mm)))
        phi_s = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * ratio_ae)))
        hm = max(0.005, fz_curr * (2.0 * ratio_ae) / max(phi_s, 1e-4))
        kc = material.specific_cutting_force_kc1_1_mpa * (hm ** (-material.kc_exponent_mc))
        mrr = (ae_eval * ap * feed) / 1000.0
        power_kw = (kc * mrr) / (60000.0 * 0.85)
        cut_power_w = power_kw * 0.85 * 1000.0
        omega = 2.0 * math.pi * max(1, rpm) / 60.0
        torque_nm = cut_power_w / max(omega, 1e-6)
        ft_n = (2000.0 * torque_nm) / max(0.5, tool.diameter_mm)
        deflection_mm = (ft_n * (L_mm ** 3)) / (3.0 * E_mpa * I_mm4)

        if deflection_mm <= deflection_limit and power_kw <= power_limit:
            break

        ratio = min(
            deflection_limit / max(1e-9, deflection_mm),
            power_limit / max(1e-9, power_kw),
        )
        scale = max(0.25, ratio * 0.88)
        if is_finishing and ignore_max_doc and feed > 120.0:
            # Prefer reducing finish feed before splitting single-level finishing Z depth
            feed = max(120.0, feed * scale)
        elif not is_finishing and ignore_max_doc and ap <= tool.diameter_mm * 0.78 and feed > 1100.0:
            # Prefer trimming rough feed slightly before splitting <= 0.78D pockets into extra Z passes
            feed = max(1100.0, feed * scale)
        elif ap > 0.35:
            ap = max(0.25, ap * scale)
        else:
            feed = max(40.0, feed * scale)

    return rpm, round(max(40.0, feed), 1), round(max(0.15, ap), 3), round(ae, 3)


def _select_pocket_endmill(
    pocket: PocketFeature,
    pocket_poly: Polygon,
    islands: list[Polygon],
    endmills: list[ToolSpec],
) -> ToolSpec:
    """Select largest standard endmill D <= 2 * min_corner_radius * 0.95 that fits pocket & flute length."""
    if pocket.min_corner_radius_mm is not None and pocket.min_corner_radius_mm > 0.0:
        max_dia = 2.0 * float(pocket.min_corner_radius_mm) * 0.95
    else:
        span = min(pocket.width_mm or 10.0, pocket.length_mm or 10.0)
        max_dia = span * 0.85

    candidates = sorted(endmills, key=lambda t: t.diameter_mm, reverse=True)
    for tool in candidates:
        if tool.diameter_mm > max_dia + 1e-6:
            continue
        r = tool.diameter_mm / 2.0
        eroded = pocket_poly.buffer(-r)
        for isl in islands:
            eroded = eroded.difference(isl.buffer(r))
        if eroded.is_empty or eroded.area < 0.05:
            continue
        if tool.flute_length_mm >= pocket.depth_mm - 0.5:
            return tool

    # Fallback to smallest fitting endmill ignoring flute length if very deep
    for tool in candidates:
        if tool.diameter_mm <= max_dia + 1e-6:
            r = tool.diameter_mm / 2.0
            eroded = pocket_poly.buffer(-r)
            for isl in islands:
                eroded = eroded.difference(isl.buffer(r))
            if not eroded.is_empty:
                return tool

    return candidates[-1]


def _order_closed_ring(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) > 1e-4:
        return list(coords) + [coords[0]]
    return list(coords)


def _nearest_index(ring: list[tuple[float, float]], ref_x: float, ref_y: float) -> int:
    best_i = 0
    best_d = float("inf")
    for idx, (x, y) in enumerate(ring[:-1] if len(ring) > 1 else ring):
        d = math.hypot(x - ref_x, y - ref_y)
        if d < best_d:
            best_d = d
            best_i = idx
    return best_i


def _emit_ring_from_nearest(
    prog: _MillingProgramBuilder,
    ring: list[tuple[float, float]],
    feed: float,
    operation: str,
    is_finishing: bool = False,
) -> None:
    if len(ring) < 3:
        return
    pts = ring[:-1] if math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) < 1e-4 else ring
    if len(pts) < 3:
        return
    start_idx = _nearest_index(pts, prog.cx, prog.cy)
    ordered = pts[start_idx:] + pts[:start_idx] + [pts[start_idx]]
    for x, y in ordered:
        prog.linear_move(x=x, y=y, feed=feed, operation=operation, is_finishing=is_finishing)


def _plan_tangent_arc_contour(
    ring: list[tuple[float, float]],
    tool_diameter_mm: float,
    *,
    safe_region: Any | None = None,
    avoid_region: Any | None = None,
    prefer_leftmost: bool = False,
) -> dict[str, Any] | None:
    """Compute a strictly pygcode-valid 90deg tangential G02/G03 arc lead-in & lead-out on a closed contour.

    Either `safe_region` (points must stay inside — used for pocket finish walls) or `avoid_region`
    (points must stay outside — used for outer profiles & 3D waterlines) validates gouge-free arc geometry.
    """
    pts = (
        list(ring[:-1])
        if len(ring) > 1 and math.hypot(ring[0][0] - ring[-1][0], ring[0][1] - ring[-1][1]) < 1e-4
        else list(ring)
    )
    n_pts = len(pts)
    if n_pts < 3:
        return None

    edges: list[tuple[int, float, float, float, float, float, float, float]] = []
    for i in range(n_pts):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[(i + 1) % n_pts][0]), float(pts[(i + 1) % n_pts][1])
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 0.25:
            continue
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        edges.append((i, seg_len, mx, my, (x1 - x0) / seg_len, (y1 - y0) / seg_len, x0, y0))

    if not edges:
        return None

    if prefer_leftmost:
        max_len = max(e[1] for e in edges)
        edges.sort(key=lambda e: (e[1] < 0.35 * max_len, e[2], -e[1]))
    else:
        edges.sort(key=lambda e: -e[1])

    r_pref = max(0.30 * tool_diameter_mm, 1.5)
    r_min_spec = max(0.25 * tool_diameter_mm, 0.5)
    r_candidates = [r_pref, r_min_spec]
    if safe_region is not None:
        # Allow graceful shrink only inside tight pockets narrower than 0.5*D
        r_candidates.extend([max(0.45, 0.18 * tool_diameter_mm), 0.35])

    safe_buf = safe_region.buffer(0.015) if safe_region is not None else None
    avoid_buf = avoid_region.buffer(-0.02) if avoid_region is not None else None

    def _point_ok(px: float, py: float) -> bool:
        pt = Point(px, py)
        if safe_buf is not None and not safe_buf.contains(pt):
            return False
        if avoid_buf is not None and avoid_buf.contains(pt):
            return False
        return True

    for r_try in r_candidates:
        for edge_idx, _seg_len, mx, my, tx, ty, _x0, _y0 in edges[:12]:
            sx, sy = round(mx, 3), round(my, 3)
            # Determine free-air normal perpendicular to edge tangent
            n_cands = [(-ty, tx), (ty, -tx)]
            chosen_n: tuple[float, float] | None = None
            for nx, ny in n_cands:
                if _point_ok(sx + 0.08 * nx, sy + 0.08 * ny):
                    chosen_n = (nx, ny)
                    break
            if chosen_n is None:
                continue
            nx, ny = chosen_n

            cx_arc = round(sx + r_try * nx, 3)
            cy_arc = round(sy + r_try * ny, 3)
            r_exact = math.hypot(sx - cx_arc, sy - cy_arc)
            if r_exact < 0.25:
                continue

            u_cs_x = (sx - cx_arc) / r_exact
            u_cs_y = (sy - cy_arc) / r_exact
            cross = tx * ny - ty * nx
            clockwise = cross < 0.0
            if clockwise:
                u_in_x, u_in_y = -u_cs_y, u_cs_x
                u_out_x, u_out_y = u_cs_y, -u_cs_x
            else:
                u_in_x, u_in_y = u_cs_y, -u_cs_x
                u_out_x, u_out_y = -u_cs_y, u_cs_x

            p_in = (round(cx_arc + r_exact * u_in_x, 3), round(cy_arc + r_exact * u_in_y, 3))
            p_out = (round(cx_arc + r_exact * u_out_x, 3), round(cy_arc + r_exact * u_out_y, 3))

            i_in = round(cx_arc - p_in[0], 3)
            j_in = round(cy_arc - p_in[1], 3)
            i_out = round(cx_arc - sx, 3)
            j_out = round(cy_arc - sy, 3)

            # Verify strict pygcode arc radius tolerance (<= 0.004mm << 0.01mm limit)
            r_in_start = math.hypot(i_in, j_in)
            r_in_end = math.hypot(sx - (p_in[0] + i_in), sy - (p_in[1] + j_in))
            r_out_start = math.hypot(i_out, j_out)
            r_out_end = math.hypot(p_out[0] - (sx + i_out), p_out[1] - (sy + j_out))
            if max(abs(r_in_start - r_in_end), abs(r_out_start - r_out_end)) > 0.004:
                continue

            # Sample 5 points along both lead-in and lead-out 90deg arcs to verify 100% gouge-free
            a_s = math.atan2(sy - cy_arc, sx - cx_arc)
            sgn = -1.0 if clockwise else 1.0
            arc_ok = True
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                ang_in = a_s - sgn * (0.5 * math.pi) * (1.0 - frac)
                ang_out = a_s + sgn * (0.5 * math.pi) * frac
                if frac < 0.99:
                    if not _point_ok(cx_arc + r_exact * math.cos(ang_in), cy_arc + r_exact * math.sin(ang_in)):
                        arc_ok = False
                        break
                if frac > 0.01:
                    if not _point_ok(cx_arc + r_exact * math.cos(ang_out), cy_arc + r_exact * math.sin(ang_out)):
                        arc_ok = False
                        break
            if not arc_ok:
                continue

            contour_pts = pts[edge_idx + 1 :] + pts[: edge_idx + 1] + [(sx, sy)]
            return {
                "sx": sx,
                "sy": sy,
                "nx": nx,
                "ny": ny,
                "p_in": p_in,
                "p_out": p_out,
                "i_in": i_in,
                "j_in": j_in,
                "i_out": i_out,
                "j_out": j_out,
                "clockwise": clockwise,
                "radius": round(r_exact, 3),
                "contour_pts": contour_pts,
            }
    return None


def _emit_helical_or_ramp_entry(
    prog: _MillingProgramBuilder,
    comp_poly: Polygon,
    safe_region: Polygon,
    z_top_level: float,
    z_target: float,
    tool: ToolSpec,
    plunge_feed: float,
    cut_feed: float,
    operation: str,
) -> None:
    """Helically plunge with G02/G03 arcs (or ramp along centerline) into pocket without slamming vertically."""
    # Try finding a circle center inside comp_poly for smooth helical plunge
    helix_r = min(0.35 * tool.diameter_mm, 2.5)
    pt = comp_poly.representative_point()
    best_pt = (float(pt.x), float(pt.y))

    # Try centroid first if it sits comfortably inside comp_poly
    c = comp_poly.centroid
    if comp_poly.contains(c) and c.distance(comp_poly.exterior) > best_pt[0] * 0 + comp_poly.representative_point().distance(comp_poly.exterior):
        best_pt = (float(c.x), float(c.y))

    max_clearance = min(
        Point(best_pt).distance(comp_poly.exterior),
        *(Point(best_pt).distance(LineString(h)) for h in comp_poly.interiors),
    ) if comp_poly.interiors else Point(best_pt).distance(comp_poly.exterior)

    helix_r = min(helix_r, max_clearance * 0.75)

    start_z = min(prog.plunge_clear_z, z_top_level + 0.5)
    dz_total = max(0.1, start_z - z_target)

    if helix_r >= 0.30 and safe_region.contains(Point(best_pt).buffer(helix_r)):
        sx = best_pt[0] + helix_r
        sy = best_pt[1]
        prog.rapid_approach(sx, sy, operation=f"{operation}_approach")
        prog.linear_move(z=start_z, feed=plunge_feed, operation=f"{operation}_prehelix")

        pitch = min(2.2, max(0.6, tool.diameter_mm * 0.25))
        turns = max(1, int(math.ceil(dz_total / pitch)))
        dz_half = dz_total / (2.0 * turns)
        curr_z = start_z
        for _ in range(turns):
            curr_z -= dz_half
            prog.arc_move(
                clockwise=False,
                x=best_pt[0] - helix_r,
                y=sy,
                i_off=-helix_r,
                j_off=0.0,
                z=curr_z,
                feed=plunge_feed,
                operation=f"{operation}_helix",
            )
            curr_z -= dz_half
            prog.arc_move(
                clockwise=False,
                x=sx,
                y=sy,
                i_off=helix_r,
                j_off=0.0,
                z=max(z_target, curr_z),
                feed=plunge_feed,
                operation=f"{operation}_helix",
            )
        # Flat cleanup revolution at z_target
        prog.arc_move(
            clockwise=False,
            x=best_pt[0] - helix_r,
            y=sy,
            i_off=-helix_r,
            j_off=0.0,
            z=z_target,
            feed=cut_feed,
            operation=f"{operation}_helix_clean",
        )
        prog.arc_move(
            clockwise=False,
            x=sx,
            y=sy,
            i_off=helix_r,
            j_off=0.0,
            z=z_target,
            feed=cut_feed,
            operation=f"{operation}_helix_clean",
        )
        return

    # Ramp fallback along longest segment of comp_poly exterior
    coords = list(comp_poly.exterior.coords)
    p0 = coords[0]
    p1 = coords[min(1, len(coords) - 1)]
    best_len = 0.0
    for idx in range(len(coords) - 1):
        d = math.hypot(coords[idx + 1][0] - coords[idx][0], coords[idx + 1][1] - coords[idx][1])
        if d > best_len:
            best_len = d
            p0, p1 = coords[idx], coords[idx + 1]

    if best_len < 0.2:
        prog.rapid_approach(best_pt[0], best_pt[1], operation=f"{operation}_approach")
        prog.linear_move(z=z_target, feed=plunge_feed, operation=f"{operation}_plunge")
        return

    prog.rapid_approach(p0[0], p0[1], operation=f"{operation}_approach")
    prog.linear_move(z=start_z, feed=plunge_feed, operation=f"{operation}_preramp")
    ramp_passes = max(2, int(math.ceil(dz_total / max(0.5, best_len * 0.25))))
    if ramp_passes % 2 == 1:
        ramp_passes += 1
    dz_step = dz_total / ramp_passes
    curr_z = start_z
    for step in range(ramp_passes):
        curr_z = max(z_target, curr_z - dz_step)
        tgt = p1 if step % 2 == 0 else p0
        prog.linear_move(x=tgt[0], y=tgt[1], z=curr_z, feed=plunge_feed, operation=f"{operation}_ramp")
    prog.linear_move(x=p0[0], y=p0[1], z=z_target, feed=cut_feed, operation=f"{operation}_ramp_clean")


def _emit_facing_operation(
    prog: _MillingProgramBuilder,
    stock_bbox: BoundingBox,
    z_start: float,
    z_end: float,
    face_mill: ToolSpec,
    material: MaterialSpec,
    decision: PartPolicyDecision,
    repair_params: dict[str, Any] | None,
    *,
    is_bottom: bool = False,
    drex_req_id: str | None = None,
    p_surface_ra: float = 0.0,
) -> bool:
    """Face stock top down to Z=0.0 across full XY stock bounds.

    Returns True if a dedicated Ra 0.8 (0.10mm DOC) or tight-tolerance finish facing pass was emitted.
    """
    if z_start <= z_end + 1e-4:
        return False

    mods = decision.injected_cam_modifiers or {}
    req_lbl = drex_req_id or "offline"
    ra_here = _ra_on_top_or_bottom(decision, is_bottom=is_bottom)
    prog.comment(f"OP: TOP FACING ROUGHING Z={z_start:.2f} -> Z={z_end:.2f}")

    # Roughing facing uses productive 0.84*D WOC (3 overlapping lanes covering entire stock)
    rough_ap_cap = 2.0 if is_bottom else 1.0
    rpm, rough_feed, ap, ae_rough = _compute_cutting_params(
        face_mill,
        material,
        ae_planned=face_mill.diameter_mm * (0.84 if material.category == "aluminum" else 0.75),
        ap_desired=min(rough_ap_cap, z_start - z_end),
        is_finishing=False,
        repair_params=repair_params,
    )
    prog.tool_change(face_mill, rpm=rpm)

    r = face_mill.diameter_mm / 2.0
    x_left = stock_bbox.x_min - r - 0.3
    x_right = stock_bbox.x_max + r + 0.3

    def _y_lanes_for_ae(ae_val: float) -> list[float]:
        # Offset y_first/y_last inward by 0.92*r (cutter covers >=1.0mm past stock_bbox edge)
        y_first = stock_bbox.y_min + r * 0.92
        y_last = stock_bbox.y_max - r * 0.92
        if y_first >= y_last:
            return [0.0]
        span_y = y_last - y_first
        n_lanes = max(2, int(math.ceil(span_y / max(2.0, ae_val))) + 1)
        return [round(y_first + i * (span_y / (n_lanes - 1)), 3) for i in range(n_lanes)]

    skim_doc = 0.0
    if ra_here:
        skim_doc = float(mods.get("floor_skim_doc_mm", 0.10))
    elif decision.tight_tolerance_active:
        skim_doc = float(mods.get("stock_to_leave_mm", 0.15))

    has_finish_skim = skim_doc > 0.0 and (z_start - z_end) > skim_doc + 0.05
    z_rough_end = round(z_end + skim_doc, 3) if has_finish_skim else round(z_end, 3)

    rough_z_levels: list[float] = []
    z_curr = z_start
    while z_curr > z_rough_end + 1e-4:
        z_curr = max(z_rough_end, z_curr - ap)
        rough_z_levels.append(round(z_curr, 3))

    rough_lanes = _y_lanes_for_ae(ae_rough)
    face_rough_plunge = _safe_plunge_feed(rough_feed, face_mill, material)
    for z_lvl in rough_z_levels:
        prog.rapid_approach(x_left, rough_lanes[0], operation="facing")
        prog.linear_move(z=z_lvl, feed=face_rough_plunge, operation="facing_plunge", is_finishing=False)
        for idx, y_lane in enumerate(rough_lanes):
            if idx > 0:
                prog.linear_move(y=y_lane, feed=rough_feed, operation="facing", is_finishing=False)
            x_tgt = x_right if idx % 2 == 0 else x_left
            prog.linear_move(x=x_tgt, feed=rough_feed, operation="facing", is_finishing=False)
        prog.safe_retract(operation="facing_retract", retract_feed=4000.0)

    if has_finish_skim:
        fin_feed_scale = 1.05 if material.category == "aluminum" else float(mods.get("finishing_feed_scale", 0.90))
        _, fin_feed, _, ae_fin = _compute_cutting_params(
            face_mill,
            material,
            ae_planned=face_mill.diameter_mm * (0.84 if material.category == "aluminum" else 0.75),
            ap_desired=skim_doc,
            is_finishing=True,
            repair_params=repair_params,
            tight_tolerance=False,
            fin_feed_scale=fin_feed_scale,
        )
        if ra_here:
            prog.comment(
                f"MUTATION: SURFACE_ROUGHNESS Ra {decision.surface_finish_ra_um or 0.8:.1f}um "
                f"TOP_FACE_SKIM_DOC={skim_doc:.2f}mm | Drex req={req_lbl} p={p_surface_ra:.4f}"
            )
            prog.comment(f"OP: TOP FACING FINISH SKIM Ra 0.8 Z={z_end:.2f} [DOC={skim_doc:.2f}mm]")
        else:
            prog.comment(f"OP: TOP FACING FINISH PASS Z={z_end:.2f}")

        fin_lanes = _y_lanes_for_ae(ae_fin)
        face_fin_plunge = _safe_plunge_feed(fin_feed, face_mill, material)
        prog.rapid_approach(x_left, fin_lanes[0], operation="facing_finish")
        prog.linear_move(
            z=round(z_end, 3),
            feed=face_fin_plunge,
            operation="facing_finish_plunge",
            is_finishing=True,
        )
        for idx, y_lane in enumerate(fin_lanes):
            if idx > 0:
                prog.linear_move(y=y_lane, feed=fin_feed, operation="facing_finish", is_finishing=True)
            x_tgt = x_right if idx % 2 == 0 else x_left
            prog.linear_move(x=x_tgt, feed=fin_feed, operation="facing_finish", is_finishing=True)
        prog.safe_retract(operation="facing_retract", retract_feed=3000.0)
        return True

    return False


def _select_ball_nose_for_fillet(
    r_fillet: float,
    pocket_depth: float,
    ball_mills: list[ToolSpec],
) -> ToolSpec | None:
    """Pick the largest ball-nose endmill whose radius <= floor fillet radius and has sufficient reach."""
    if not ball_mills:
        return None
    fitting = [
        t
        for t in ball_mills
        if float(t.corner_radius_mm or t.diameter_mm * 0.5) <= r_fillet + 0.05
    ]
    pool = fitting or sorted(ball_mills, key=lambda t: t.diameter_mm)
    with_reach = [t for t in pool if t.flute_length_mm >= pocket_depth - 0.5]
    candidates = with_reach or pool
    return max(candidates, key=lambda t: (float(t.corner_radius_mm or t.diameter_mm * 0.5), t.flute_length_mm))


def _compute_chamfer_offset_and_z(
    chamfer_mm: float,
    chamfer_tool: ToolSpec,
    z_top: float,
) -> tuple[float, float, float]:
    """Return `(effective_chamfer_mm, wall_clearance_delta_mm, tip_z_mm)` for a 90deg chamfer mill."""
    r_tool = chamfer_tool.diameter_mm / 2.0
    c_eff = min(float(chamfer_mm), max(0.15, r_tool - 0.30))
    delta = min(0.50, max(0.25, r_tool - c_eff - 0.25))
    z_tip = round(z_top - (c_eff + delta), 3)
    return c_eff, delta, z_tip


def _emit_pocket_operation(
    prog: _MillingProgramBuilder,
    pocket: PocketFeature,
    z_start: float,
    z_bottom: float,
    pocket_poly: Polygon,
    islands: list[Polygon],
    island_z_tops: list[float],
    endmills: list[ToolSpec],
    material: MaterialSpec,
    decision: PartPolicyDecision,
    repair_params: dict[str, Any] | None,
    *,
    ball_mills: list[ToolSpec] | None = None,
    chamfer_mills: list[ToolSpec] | None = None,
    drex_req_id: str | None = None,
    p_tight_tol: float = 0.0,
    p_surface_ra: float = 0.0,
) -> dict[str, Any]:
    """Clear a 2.5D pocket via inward Shapely offset contours, helical entry, finish/spring/skim, fillet & chamfer passes."""
    info: dict[str, Any] = {
        "spring_pass_emitted": False,
        "floor_skim_emitted": False,
        "floor_stepover_mm": None,
        "tool_diameter_mm": None,
    }
    if z_start <= z_bottom + 1e-4:
        return info

    tool = _select_pocket_endmill(pocket, pocket_poly, islands, endmills)
    r_tool = tool.diameter_mm / 2.0
    r_fillet = max(0.0, float(pocket.floor_fillet_radius_mm or 0.0))
    info["tool_diameter_mm"] = tool.diameter_mm
    req_lbl = drex_req_id or "offline"

    eff_island_z_tops = (
        list(island_z_tops)
        if len(island_z_tops) == len(islands)
        else [float(z_start)] * len(islands)
    )

    def _fillet_radial_clearance(z_val: float) -> float:
        if r_fillet <= 1e-4:
            return 0.0
        h_above = z_val - z_bottom
        if h_above >= r_fillet - 1e-4:
            return 0.0
        if h_above <= 0.0:
            return r_fillet + 0.05
        arc_off = r_fillet - math.sqrt(max(0.0, r_fillet * r_fillet - (r_fillet - h_above) ** 2))
        return max(0.0, arc_off + 0.05)

    def _safe_region_at_z(z_val: float) -> Any:
        rad = r_tool + _fillet_radial_clearance(z_val)
        reg = pocket_poly.buffer(-rad, quad_segs=10)
        for isl, zt in zip(islands, eff_island_z_tops):
            if z_val < zt - 1e-4:
                reg = reg.difference(isl.buffer(rad, quad_segs=10))
        return reg

    floor_safe_region = _safe_region_at_z(z_bottom)
    upper_safe_region = _safe_region_at_z(z_bottom + r_fillet) if r_fillet > 1e-4 else floor_safe_region
    if floor_safe_region.is_empty and upper_safe_region.is_empty:
        return info

    ra_here = _ra_on_pocket(decision, pocket)
    mods = decision.injected_cam_modifiers or {}
    wall_allow = (
        float(mods.get("stock_to_leave_mm", 0.15))
        if decision.tight_tolerance_active
        else (0.20 if tool.diameter_mm >= 4.0 else 0.12)
    )
    if ra_here:
        floor_allow = min(float(mods.get("floor_skim_doc_mm", 0.10)), max(0.05, (z_start - z_bottom) * 0.25))
    elif decision.tight_tolerance_active:
        floor_allow = min(0.15, max(0.05, (z_start - z_bottom) * 0.25))
    else:
        floor_allow = min(0.20, max(0.08, (z_start - z_bottom) * 0.12))

    # Productive roughing stepover (0.55*D) and calibrated AL6061 DOC (up to 0.76D when deflection-safe)
    rough_stepover = 0.55 * tool.diameter_mm
    is_al = material.category == "aluminum"
    ap_base = min(
        tool.diameter_mm * (0.76 if is_al else 0.65),
        max(0.8, tool.flute_length_mm * (0.45 if is_al else 0.35)),
    )

    rpm, rough_feed, ap, ae_rough = _compute_cutting_params(
        tool,
        material,
        ae_planned=rough_stepover,
        ap_desired=ap_base,
        is_finishing=False,
        repair_params=repair_params,
        worst_case_ae=tool.diameter_mm,
        ignore_max_doc=is_al,
    )

    if ra_here:
        floor_factor = min(0.15, float(mods.get("pocket_floor_finish_stepover_factor", 0.15)))
        floor_stepover_planned = floor_factor * tool.diameter_mm
    else:
        floor_stepover_planned = 0.55 * tool.diameter_mm

    fin_feed_scale = (
        max(0.88, float(mods.get("finishing_feed_scale", 0.88)))
        if (is_al and (ra_here or decision.tight_tolerance_active))
        else (
            float(mods.get("finishing_feed_scale", 0.75))
            if (ra_here or decision.tight_tolerance_active)
            else 0.78
        )
    )
    _, floor_fin_feed, _, ae_floor_fin = _compute_cutting_params(
        tool,
        material,
        ae_planned=floor_stepover_planned,
        ap_desired=floor_allow,
        is_finishing=True,
        repair_params=repair_params,
        worst_case_ae=floor_stepover_planned,
        tight_tolerance=False,
        ignore_max_doc=True,
        fin_feed_scale=1.15 if (ra_here and is_al) else fin_feed_scale,
    )

    wall_ap_full = min(max(0.5, z_start - z_bottom), max(1.0, tool.flute_length_mm * 0.78))
    # Wall finishing leaves <= 0.15-0.20mm stock; convex/R5 corners keep voxel ae_eff <= ~0.80mm
    wall_worst_ae = min(tool.diameter_mm, 0.75 if decision.tight_tolerance_active else 0.95)
    _, wall_fin_feed, ap_wall_fin, _ = _compute_cutting_params(
        tool,
        material,
        ae_planned=wall_allow,
        ap_desired=wall_ap_full,
        is_finishing=True,
        repair_params=repair_params,
        worst_case_ae=wall_worst_ae,
        tight_tolerance=decision.tight_tolerance_active,
        ignore_max_doc=True,
        fin_feed_scale=fin_feed_scale,
    )
    plunge_feed = _safe_plunge_feed(rough_feed, tool, material)

    prog.comment(
        f"OP: POCKET ROUGHING {pocket.pocket_id or 'PKT'} Z={z_start:.2f}->{z_bottom:.2f} D={tool.diameter_mm:.1f}"
    )
    prog.tool_change(tool, rpm=rpm)

    def _rough_region_at_z(z_val: float) -> Any:
        rad = r_tool + max(wall_allow, _fillet_radial_clearance(z_val))
        reg = pocket_poly.buffer(-rad, quad_segs=10)
        for isl, zt in zip(islands, eff_island_z_tops):
            if z_val < zt - 1e-4:
                reg = reg.difference(isl.buffer(rad, quad_segs=10))
        return reg

    # Build roughing Z-levels leaving floor_allow for floor finish/skim
    z_rough_floor = z_bottom + floor_allow
    z_levels: list[float] = []
    z_curr = z_start
    while z_curr > z_rough_floor + 1e-4:
        z_curr = max(z_rough_floor, z_curr - ap)
        z_levels.append(round(z_curr, 3))

    def _clear_region_at_z(
        region: Any,
        safe_reg: Any,
        z_top_prev: float,
        z_lvl: float,
        ae_step: float,
        feed: float,
        is_fin: bool,
        op_tag: str,
    ) -> None:
        components = _extract_polygons(region)
        for comp in components:
            rings_per_level: list[list[list[tuple[float, float]]]] = []
            offset = 0.0
            curr_geom = comp
            while not curr_geom.is_empty:
                lvl_polys = _extract_polygons(curr_geom)
                if not lvl_polys:
                    break
                rings_this_lvl: list[list[tuple[float, float]]] = []
                for p in lvl_polys:
                    rings_this_lvl.append(_order_closed_ring(list(p.exterior.coords)))
                    for hole_ring in p.interiors:
                        rings_this_lvl.append(_order_closed_ring(list(hole_ring.coords)))
                rings_per_level.append(rings_this_lvl)
                offset += ae_step
                curr_geom = comp.buffer(-offset, quad_segs=8)

            if not rings_per_level:
                continue

            # Innermost ring is used for helical/ramp entry
            innermost_geom = comp.buffer(-max(0.0, offset - ae_step), quad_segs=8)
            inner_polys = _extract_polygons(innermost_geom)
            entry_poly = inner_polys[0] if inner_polys else comp

            _emit_helical_or_ramp_entry(
                prog,
                comp_poly=entry_poly,
                safe_region=safe_reg,
                z_top_level=z_top_prev,
                z_target=z_lvl,
                tool=tool,
                plunge_feed=plunge_feed,
                cut_feed=feed,
                operation=op_tag,
            )

            # Machine center-out from innermost ring to outermost ring
            for ring_group in reversed(rings_per_level):
                for ring in ring_group:
                    start_pt = ring[_nearest_index(ring, prog.cx, prog.cy)]
                    link = LineString([(prog.cx, prog.cy), start_pt])
                    if link.length > 1e-3 and not safe_reg.buffer(0.02).contains(link):
                        prog.safe_retract(operation="pocket_island_hop")
                        prog.rapid_approach(start_pt[0], start_pt[1], operation="pocket_island_hop")
                        prog.linear_move(z=z_lvl, feed=plunge_feed, operation="pocket_island_hop")
                    _emit_ring_from_nearest(
                        prog,
                        ring,
                        feed=feed,
                        operation=op_tag,
                        is_finishing=is_fin,
                    )

            # Lead slightly inward before retracting so tool is clear of wall
            c_in = comp.representative_point()
            link_in = LineString([(prog.cx, prog.cy), (c_in.x, c_in.y)])
            if safe_reg.buffer(0.01).contains(link_in):
                prog.linear_move(x=c_in.x, y=c_in.y, feed=feed, operation="pocket_leadout", is_finishing=is_fin)
            prog.safe_retract(operation="pocket_retract", retract_feed=4000.0)

    prev_z = z_start
    for z_lvl in z_levels:
        r_reg = _rough_region_at_z(z_lvl)
        s_reg = _safe_region_at_z(z_lvl)
        if not r_reg.is_empty and not s_reg.is_empty:
            _clear_region_at_z(
                r_reg,
                s_reg,
                prev_z,
                z_lvl,
                ae_rough,
                rough_feed,
                is_fin=False,
                op_tag=f"pocket_{pocket.pocket_id or 'main'}",
            )
        prev_z = z_lvl

    # Finish floor pass across rough_floor_region (keeps wall_allow & floor_fillet_radius_mm clear!)
    floor_fin_region = _rough_region_at_z(z_bottom)
    if floor_fin_region.is_empty:
        floor_fin_region = floor_safe_region

    if not floor_fin_region.is_empty and not floor_safe_region.is_empty:
        if ra_here:
            prog.comment(
                f"MUTATION: SURFACE_ROUGHNESS Ra {decision.surface_finish_ra_um or 0.8:.1f}um "
                f"FLOOR_SKIM_DOC={floor_allow:.2f}mm STEPOVER={ae_floor_fin:.2f}mm | Drex req={req_lbl} p={p_surface_ra:.4f}"
            )
            prog.comment(f"OP: POCKET FINISH FLOOR SKIM Ra 0.8 {pocket.pocket_id or 'PKT'} Z={z_bottom:.2f}")
            info["floor_skim_emitted"] = True
            info["floor_stepover_mm"] = round(ae_floor_fin, 3)
        else:
            prog.comment(f"OP: POCKET FINISH FLOOR {pocket.pocket_id or 'PKT'} Z={z_bottom:.2f}")

        _clear_region_at_z(
            floor_fin_region,
            floor_safe_region,
            z_rough_floor,
            z_bottom,
            ae_floor_fin,
            floor_fin_feed,
            is_fin=True,
            op_tag=f"pocket_{pocket.pocket_id or 'main'}_floor_finish",
        )

    # Dedicated finish wall contour pass — stop above floor fillet tangency so flat endmill never gouges fillet
    z_wall_bot = round(z_bottom + r_fillet, 3) if r_fillet > 1e-4 else z_bottom
    wall_fin_levels: list[float] = []
    if z_start > z_wall_bot + 1e-4:
        zw = z_start
        while zw > z_wall_bot + 1e-4:
            zw = max(z_wall_bot, zw - ap_wall_fin)
            wall_fin_levels.append(round(zw, 3))

    wall_plunge_feed = _safe_plunge_feed(wall_fin_feed, tool, material)
    wall_passes = 2 if decision.tight_tolerance_active else 1
    if wall_fin_levels:
        for pass_idx in range(wall_passes):
            if pass_idx > 0:
                prog.comment(
                    f"MUTATION: TIGHT_TOLERANCE +-0.015mm POCKET SPRING_PASS | Drex req={req_lbl} p={p_tight_tol:.4f}"
                )
                prog.comment(f"OP: POCKET SPRING PASS {pocket.pocket_id or 'PKT'} Z={z_wall_bot:.2f}")
                info["spring_pass_emitted"] = True
            else:
                prog.comment(f"OP: POCKET FINISH WALL {pocket.pocket_id or 'PKT'} Z={z_wall_bot:.2f}")

            op_wall = "pocket_spring_pass" if pass_idx > 0 else "pocket_wall_finish"
            for z_w in wall_fin_levels:
                w_reg = _safe_region_at_z(z_w)
                for comp in _extract_polygons(w_reg):
                    rings = [_order_closed_ring(list(comp.exterior.coords))]
                    for hole_ring in comp.interiors:
                        rings.append(_order_closed_ring(list(hole_ring.coords)))
                    for ring in rings:
                        arc_plan = _plan_tangent_arc_contour(
                            ring,
                            tool.diameter_mm,
                            safe_region=w_reg,
                        )
                        if arc_plan is not None:
                            px_in, py_in = arc_plan["p_in"]
                            px_out, py_out = arc_plan["p_out"]
                            prog.rapid_approach(px_in, py_in, operation=f"{op_wall}_approach")
                            prog.linear_move(z=z_w, feed=wall_plunge_feed, operation=f"{op_wall}_plunge", is_finishing=True)
                            prog.arc_move(
                                clockwise=arc_plan["clockwise"],
                                x=arc_plan["sx"],
                                y=arc_plan["sy"],
                                i_off=arc_plan["i_in"],
                                j_off=arc_plan["j_in"],
                                feed=wall_fin_feed,
                                operation=f"{op_wall}_arc_leadin",
                                is_finishing=True,
                            )
                            for rx, ry in arc_plan["contour_pts"]:
                                prog.linear_move(
                                    x=rx,
                                    y=ry,
                                    feed=wall_fin_feed,
                                    operation=op_wall,
                                    is_finishing=True,
                                )
                            prog.arc_move(
                                clockwise=arc_plan["clockwise"],
                                x=px_out,
                                y=py_out,
                                i_off=arc_plan["i_out"],
                                j_off=arc_plan["j_out"],
                                feed=wall_fin_feed,
                                operation=f"{op_wall}_arc_leadout",
                                is_finishing=True,
                            )
                            prog.safe_retract(operation="pocket_finish_retract", retract_feed=4000.0)
                        else:
                            c_in = comp.representative_point()
                            prog.rapid_approach(c_in.x, c_in.y, operation=op_wall)
                            prog.linear_move(z=z_w, feed=wall_plunge_feed, operation=op_wall, is_finishing=True)
                            start_pt = ring[_nearest_index(ring, prog.cx, prog.cy)]
                            link = LineString([(prog.cx, prog.cy), start_pt])
                            if not w_reg.buffer(0.02).contains(link):
                                prog.safe_retract(operation="pocket_wall_hop", retract_feed=4000.0)
                                prog.rapid_approach(start_pt[0], start_pt[1], operation="pocket_wall_hop")
                                prog.linear_move(z=z_w, feed=wall_plunge_feed, operation="pocket_wall_hop", is_finishing=True)
                            _emit_ring_from_nearest(
                                prog,
                                ring,
                                feed=wall_fin_feed,
                                operation=op_wall,
                                is_finishing=True,
                            )
                            if w_reg.buffer(0.01).contains(LineString([(prog.cx, prog.cy), (c_in.x, c_in.y)])):
                                prog.linear_move(x=c_in.x, y=c_in.y, feed=wall_fin_feed, operation="pocket_leadout", is_finishing=True)
                            prog.safe_retract(operation="pocket_finish_retract", retract_feed=4000.0)

    # 3D pocket floor fillet finishing with ball-nose endmill
    if r_fillet > 0.05 and ball_mills:
        ball_tool = _select_ball_nose_for_fillet(r_fillet, z_start - z_bottom, ball_mills)
        if ball_tool is not None:
            r_ball = float(ball_tool.corner_radius_mm or ball_tool.diameter_mm * 0.5)
            ball_rpm, ball_feed, _, _ = _compute_cutting_params(
                ball_tool,
                material,
                ae_planned=min(ball_tool.diameter_mm * 0.35, max(0.4, r_fillet * 0.5)),
                ap_desired=min(ball_tool.max_doc_mm or 1.5, max(0.5, r_fillet * 0.5)),
                is_finishing=True,
                repair_params=repair_params,
                worst_case_ae=min(ball_tool.diameter_mm, max(0.8, r_fillet)),
                tight_tolerance=decision.tight_tolerance_active,
                ignore_max_doc=True,
                fin_feed_scale=fin_feed_scale,
            )
            ball_plunge = _safe_plunge_feed(ball_feed, ball_tool, material)
            if abs(r_fillet - r_ball) <= 0.15:
                fillet_passes = [
                    (r_fillet + 0.10, round(z_bottom + 0.5 * r_fillet, 3)),
                    (r_fillet, round(z_bottom, 3)),
                ]
            else:
                n_scallops = max(2, int(math.ceil((r_fillet - r_ball) / 0.5)) + 1)
                fillet_passes = []
                for k in range(n_scallops):
                    ang = (0.5 * math.pi) * (k / (n_scallops - 1))
                    off_k = r_ball + (r_fillet - r_ball) * (1.0 - math.cos(ang))
                    z_k = round(z_bottom + (r_fillet - r_ball) * (1.0 - math.sin(ang)), 3)
                    fillet_passes.append((off_k, z_k))

            prog.comment(
                f"OP: POCKET FLOOR FILLET R{r_fillet:.2f} {pocket.pocket_id or 'PKT'} "
                f"Z={z_bottom:.2f} D={ball_tool.diameter_mm:.1f}"
            )
            prog.tool_change(ball_tool, rpm=ball_rpm)
            for off_k, z_k in fillet_passes:
                f_reg = pocket_poly.buffer(-off_k, quad_segs=12)
                for isl, zt in zip(islands, eff_island_z_tops):
                    if z_k < zt - 1e-4:
                        f_reg = f_reg.difference(isl.buffer(off_k, quad_segs=12))
                for comp in _extract_polygons(f_reg):
                    rings = [_order_closed_ring(list(comp.exterior.coords))]
                    for hole_ring in comp.interiors:
                        rings.append(_order_closed_ring(list(hole_ring.coords)))
                    c_in = comp.representative_point()
                    prog.rapid_approach(c_in.x, c_in.y, operation="pocket_fillet_approach")
                    prog.linear_move(z=z_k, feed=ball_plunge, operation="pocket_fillet_plunge", is_finishing=True)
                    for ring in rings:
                        start_pt = ring[_nearest_index(ring, prog.cx, prog.cy)]
                        link = LineString([(prog.cx, prog.cy), start_pt])
                        if not f_reg.buffer(0.02).contains(link):
                            prog.safe_retract(operation="pocket_fillet_hop", retract_feed=4000.0)
                            prog.rapid_approach(start_pt[0], start_pt[1], operation="pocket_fillet_hop")
                            prog.linear_move(z=z_k, feed=ball_plunge, operation="pocket_fillet_hop", is_finishing=True)
                        _emit_ring_from_nearest(
                            prog,
                            ring,
                            feed=ball_feed,
                            operation="pocket_floor_fillet",
                            is_finishing=True,
                        )
                    if f_reg.buffer(0.01).contains(LineString([(prog.cx, prog.cy), (c_in.x, c_in.y)])):
                        prog.linear_move(x=c_in.x, y=c_in.y, feed=ball_feed, operation="pocket_fillet_leadout", is_finishing=True)
                    prog.safe_retract(operation="pocket_fillet_retract", retract_feed=4000.0)

    # Pocket top edge chamfer (modeled top_chamfer_mm, or automatic 0.20mm deburr edge-break on closed top pockets)
    modeled_pkt_ch = float(pocket.top_chamfer_mm) if (pocket.top_chamfer_mm and float(pocket.top_chamfer_mm) > 0.05) else 0.0
    auto_edge_break = (
        modeled_pkt_ch <= 0.05
        and not pocket.is_open
        and z_start >= -0.05
        and (z_start - z_bottom) >= 1.5
    )
    req_pkt_ch = modeled_pkt_ch if modeled_pkt_ch > 0.05 else (0.20 if auto_edge_break else 0.0)
    if req_pkt_ch > 0.05 and chamfer_mills:
        c_tool = chamfer_mills[0]
        c_eff, delta, z_tip = _compute_chamfer_offset_and_z(req_pkt_ch, c_tool, z_start)
        c_rpm, c_feed, _, _ = _compute_cutting_params(
            c_tool,
            material,
            ae_planned=c_eff,
            ap_desired=c_eff,
            is_finishing=True,
            repair_params=repair_params,
            worst_case_ae=c_eff,
            ignore_max_doc=True,
            fin_feed_scale=0.85,
        )
        c_plunge = _safe_plunge_feed(c_feed, c_tool, material)
        c_reg = pocket_poly.buffer(-delta, quad_segs=12)
        c_r_tool = c_tool.diameter_mm / 2.0
        for isl, zt in zip(islands, eff_island_z_tops):
            if zt > z_start + 0.1:
                # Avoid colliding with taller bosses/islands rising above this pocket rim
                c_reg = c_reg.difference(isl.buffer(c_r_tool + 0.25, quad_segs=12))
            elif z_tip < zt - 1e-4:
                c_reg = c_reg.difference(isl.buffer(delta, quad_segs=12))
        if not c_reg.is_empty and c_reg.area > 0.5:
            ch_lbl = "POCKET TOP CHAMFER" if modeled_pkt_ch > 0.05 else "POCKET EDGE-BREAK CHAMFER"
            prog.comment(f"OP: {ch_lbl} C{c_eff:.2f}x45 {pocket.pocket_id or 'PKT'} Z={z_tip:.2f}")
            prog.tool_change(c_tool, rpm=c_rpm)
            for comp in _extract_polygons(c_reg):
                rings = [_order_closed_ring(list(comp.exterior.coords))]
                for hole_ring in comp.interiors:
                    rings.append(_order_closed_ring(list(hole_ring.coords)))
                c_in = comp.representative_point()
                prog.rapid_approach(c_in.x, c_in.y, operation="pocket_chamfer_approach")
                prog.linear_move(z=z_tip, feed=c_plunge, operation="pocket_chamfer_plunge", is_finishing=True)
                for ring in rings:
                    _emit_ring_from_nearest(
                        prog,
                        ring,
                        feed=c_feed,
                        operation="pocket_top_chamfer",
                        is_finishing=True,
                    )
                if c_reg.buffer(0.01).contains(LineString([(prog.cx, prog.cy), (c_in.x, c_in.y)])):
                    prog.linear_move(x=c_in.x, y=c_in.y, feed=c_feed, operation="pocket_chamfer_leadout", is_finishing=True)
                prog.safe_retract(operation="pocket_chamfer_retract", retract_feed=4000.0)

    return info


def _safe_left_leadin(
    ring_pts: list[tuple[float, float]],
    stock_x_min: float,
    tool_radius: float,
) -> tuple[list[tuple[float, float]], float, float]:
    """Order closed contour from leftmost vertex and return safe air lead-in point."""
    pts = (
        ring_pts[:-1]
        if len(ring_pts) > 1 and math.hypot(ring_pts[0][0] - ring_pts[-1][0], ring_pts[0][1] - ring_pts[-1][1]) < 1e-4
        else list(ring_pts)
    )
    s_idx = min(range(len(pts)), key=lambda i: (pts[i][0], abs(pts[i][1])))
    ordered = pts[s_idx:] + pts[:s_idx] + [pts[s_idx]]
    sx, sy = ordered[0]
    air_x = min(sx - 3.0, stock_x_min - tool_radius - 2.5)
    return ordered, round(air_x, 3), round(sy, 3)


def _emit_outer_chamfer_operation(
    prog: _MillingProgramBuilder,
    part_outline: Polygon,
    stock_bbox: BoundingBox,
    top_chamfer_mm: float,
    chamfer_tool: ToolSpec,
    material: MaterialSpec,
    repair_params: dict[str, Any] | None,
    *,
    is_edge_break: bool = False,
) -> None:
    """Emit a 90deg chamfer mill pass along the top outer perimeter edge."""
    if top_chamfer_mm <= 0.05:
        return
    c_eff, delta, z_tip = _compute_chamfer_offset_and_z(top_chamfer_mm, chamfer_tool, z_top=0.0)
    rpm, c_feed, _, _ = _compute_cutting_params(
        chamfer_tool,
        material,
        ae_planned=c_eff,
        ap_desired=c_eff,
        is_finishing=True,
        repair_params=repair_params,
        worst_case_ae=c_eff,
        ignore_max_doc=True,
        fin_feed_scale=0.85,
    )
    plunge_feed = _safe_plunge_feed(c_feed, chamfer_tool, material)
    chamfer_polys = _extract_polygons(part_outline.buffer(delta, quad_segs=12))
    if not chamfer_polys:
        return
    chamfer_poly = max(chamfer_polys, key=lambda g: g.area)
    ring = _order_closed_ring(list(chamfer_poly.exterior.coords))
    ordered, air_x, air_y = _safe_left_leadin(ring, stock_bbox.x_min, chamfer_tool.diameter_mm / 2.0)
    sx, sy = ordered[0]

    op_lbl = "OUTER PERIMETER EDGE-BREAK CHAMFER" if is_edge_break else "OUTER PERIMETER CHAMFER"
    prog.comment(f"OP: {op_lbl} C{c_eff:.2f}x45 Z={z_tip:.2f} D={chamfer_tool.diameter_mm:.1f}")
    prog.tool_change(chamfer_tool, rpm=rpm)
    prog.rapid_approach(air_x, air_y, operation="outer_chamfer_air")
    prog.linear_move(z=z_tip, feed=plunge_feed, operation="outer_chamfer_plunge", is_finishing=True)
    prog.linear_move(x=sx, y=sy, feed=c_feed, operation="outer_chamfer_leadin", is_finishing=True)
    for x, y in ordered[1:]:
        prog.linear_move(x=x, y=y, feed=c_feed, operation="outer_chamfer", is_finishing=True)
    prog.linear_move(x=air_x, y=air_y, feed=c_feed, operation="outer_chamfer_leadout", is_finishing=True)
    prog.safe_retract(operation="outer_chamfer_retract", retract_feed=4000.0)


def _extract_linestrings(geom: Any) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0.2 else []
    if isinstance(geom, MultiLineString):
        return [g for g in geom.geoms if g.length > 0.2]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def _emit_outer_profile_operation(
    prog: _MillingProgramBuilder,
    part_outline: Polygon,
    stock_bbox: BoundingBox,
    dz: float,
    endmills: list[ToolSpec],
    material: MaterialSpec,
    decision: PartPolicyDecision,
    repair_params: dict[str, Any] | None,
    *,
    drex_req_id: str | None = None,
    p_tight_tol: float = 0.0,
) -> bool:
    """Clear the 2.0mm XY outer stock margin from Z=0.0 down to Z=-dz (above fixture keep-out).

    Returns True if a tight-tolerance spring pass was emitted.
    """
    candidates = sorted(endmills, key=lambda t: t.diameter_mm, reverse=True)
    tool = next((t for t in candidates if t.diameter_mm <= 12.1 and t.flute_length_mm >= dz - 0.5), None)
    if tool is None:
        tool = next((t for t in candidates if t.diameter_mm >= 8.0), candidates[0])

    r_tool = tool.diameter_mm / 2.0
    mods = decision.injected_cam_modifiers or {}
    wall_allow = (
        float(mods.get("stock_to_leave_mm", 0.15))
        if decision.tight_tolerance_active
        else 0.20
    )

    stock_poly = box(stock_bbox.x_min, stock_bbox.y_min, stock_bbox.x_max, stock_bbox.y_max)
    removable_outer = stock_poly.difference(part_outline)
    if removable_outer.is_empty or removable_outer.area < 1.0:
        return False

    stepover = 0.55 * tool.diameter_mm * float((repair_params or {}).get("woc_scale", 1.0))
    # Peripheral profiling at 2mm radial engagement runs cleanly at ap = 12.5mm (2 depth levels on 25mm part)
    ap_base = min(dz, max(tool.diameter_mm * 0.90, 12.5))
    rpm, rough_feed, ap, ae_actual = _compute_cutting_params(
        tool,
        material,
        ae_planned=stepover,
        ap_desired=ap_base,
        is_finishing=False,
        repair_params=repair_params,
        worst_case_ae=min(tool.diameter_mm, max(2.0, stepover)),
        ignore_max_doc=True,
    )
    fin_feed_scale = (
        max(0.90, float(mods.get("finishing_feed_scale", 0.90)))
        if (material.category == "aluminum" and (decision.surface_roughness_active or decision.tight_tolerance_active))
        else (
            float(mods.get("finishing_feed_scale", 0.85))
            if (decision.surface_roughness_active or decision.tight_tolerance_active)
            else 0.85
        )
    )
    _, fin_feed, ap_fin, _ = _compute_cutting_params(
        tool,
        material,
        ae_planned=wall_allow,
        ap_desired=min(dz, max(2.0, tool.flute_length_mm * 0.95)),
        is_finishing=True,
        repair_params=repair_params,
        worst_case_ae=min(tool.diameter_mm, 0.38 if decision.tight_tolerance_active else 0.55),
        tight_tolerance=decision.tight_tolerance_active,
        ignore_max_doc=True,
        fin_feed_scale=fin_feed_scale,
    )
    rough_plunge_feed = _safe_plunge_feed(rough_feed, tool, material)
    fin_plunge_feed = _safe_plunge_feed(fin_feed, tool, material)
    air_retract_feed = 5000.0

    prog.comment(f"OP: PROFILE ROUGHING Z=0.00 -> Z={-dz:.2f} D={tool.diameter_mm:.1f}")
    prog.tool_change(tool, rpm=rpm)

    # Build outward offset contours; ring 0 is full closed loop, outer rings are clipped to raw stock air boundary
    rough_rings: list[list[tuple[float, float]]] = []
    uncovered = stock_poly.difference(part_outline.buffer(wall_allow, quad_segs=6))
    offset = r_tool + wall_allow
    max_extent = max(stock_bbox.dx, stock_bbox.dy)

    for _ in range(15):
        buf = part_outline.buffer(offset, quad_segs=6)
        polys = _extract_polygons(buf)
        if not polys:
            break
        ring_geom = max(polys, key=lambda g: g.area)
        ring_coords = _order_closed_ring(list(ring_geom.exterior.coords))
        rough_rings.append(ring_coords)
        swept = LineString(ring_coords).buffer(r_tool, quad_segs=6)
        uncovered = uncovered.difference(swept)
        if uncovered.is_empty or uncovered.area < 2.0 or offset > max_extent:
            break
        offset += max(1.0, ae_actual)

    air_clip_zone = stock_poly.buffer(r_tool + 0.65, quad_segs=6)
    stock_guard = stock_poly.buffer(r_tool + 0.10, quad_segs=6)

    # Prepare rough passes (outermost to innermost)
    rough_passes: list[tuple[bool, list[tuple[float, float]], float, float]] = []
    for rev_idx, ring in enumerate(reversed(rough_rings)):
        is_innermost = rev_idx == len(rough_rings) - 1
        if not is_innermost:
            clipped = LineString(ring).intersection(air_clip_zone)
            strips = _extract_linestrings(clipped)
            if strips and all(
                not stock_guard.contains(Point(st.coords[0])) and not stock_guard.contains(Point(st.coords[-1]))
                for st in strips
            ):
                for st in strips:
                    coords_st = list(st.coords)
                    rough_passes.append((False, coords_st, coords_st[0][0], coords_st[0][1]))
                continue
        ordered, ax, ay = _safe_left_leadin(ring, stock_bbox.x_min, r_tool)
        rough_passes.append((True, ordered, ax, ay))

    z_end = -abs(dz)
    z_levels: list[float] = []
    z_curr = 0.0
    while z_curr > z_end + 1e-4:
        z_curr = max(z_end, z_curr - ap)
        z_levels.append(round(z_curr, 3))

    for z_lvl in z_levels:
        for is_closed, pts_seq, air_x, air_y in rough_passes:
            prog.rapid_approach(air_x, air_y, operation="profile_rough_air")
            prog.linear_move(z=z_lvl, feed=rough_plunge_feed, operation="profile_rough_plunge")
            if is_closed:
                sx, sy = pts_seq[0]
                prog.linear_move(x=sx, y=sy, feed=rough_feed, operation="profile_rough_leadin")
            for x, y in pts_seq[1:]:
                prog.linear_move(x=x, y=y, feed=rough_feed, operation="profile_rough")
            if is_closed:
                prog.linear_move(x=air_x, y=air_y, feed=rough_feed, operation="profile_rough_leadout")
            prog.safe_retract(operation="profile_rough_retract", retract_feed=air_retract_feed)

    # Finish pass around exact part_outline.buffer(+R) with tangential G02/G03 arc lead-in & lead-out
    fin_poly = max(_extract_polygons(part_outline.buffer(r_tool, quad_segs=10)), key=lambda g: g.area)
    fin_ring = _order_closed_ring(list(fin_poly.exterior.coords))
    fin_ordered, air_x, air_y = _safe_left_leadin(fin_ring, stock_bbox.x_min, r_tool)
    sx, sy = fin_ordered[0]
    fin_arc_plan = _plan_tangent_arc_contour(
        fin_ring,
        tool.diameter_mm,
        avoid_region=part_outline.buffer(r_tool, quad_segs=10),
        prefer_leftmost=True,
    )

    fin_z_levels: list[float] = []
    zf = 0.0
    while zf > z_end + 1e-4:
        zf = max(z_end, zf - ap_fin)
        fin_z_levels.append(round(zf, 3))

    req_lbl = drex_req_id or "offline"
    wall_passes = 2 if decision.tight_tolerance_active else 1
    spring_emitted = False
    for pass_idx in range(wall_passes):
        if pass_idx > 0:
            prog.comment(
                f"MUTATION: TIGHT_TOLERANCE +-0.015mm PROFILE SPRING_PASS | Drex req={req_lbl} p={p_tight_tol:.4f}"
            )
            prog.comment(f"OP: PROFILE SPRING PASS Z=0.00 -> Z={-dz:.2f}")
            spring_emitted = True
        else:
            prog.comment(f"OP: PROFILE FINISH PASS Z=0.00 -> Z={-dz:.2f}")
        op_prof = "profile_spring_pass" if pass_idx > 0 else "profile_finish"
        for z_lvl in fin_z_levels:
            if fin_arc_plan is not None:
                px_in, py_in = fin_arc_plan["p_in"]
                px_out, py_out = fin_arc_plan["p_out"]
                # Plunge cleanly at P_in (already >= 0.30*D outside finished wall in rough-cleared air)
                prog.rapid_approach(px_in, py_in, operation="profile_finish_air")
                prog.linear_move(z=z_lvl, feed=fin_plunge_feed, operation="profile_finish_plunge", is_finishing=True)
                prog.arc_move(
                    clockwise=fin_arc_plan["clockwise"],
                    x=fin_arc_plan["sx"],
                    y=fin_arc_plan["sy"],
                    i_off=fin_arc_plan["i_in"],
                    j_off=fin_arc_plan["j_in"],
                    feed=fin_feed,
                    operation="profile_finish_arc_leadin",
                    is_finishing=True,
                )
                for x, y in fin_arc_plan["contour_pts"]:
                    prog.linear_move(
                        x=x,
                        y=y,
                        feed=fin_feed,
                        operation=op_prof,
                        is_finishing=True,
                    )
                prog.arc_move(
                    clockwise=fin_arc_plan["clockwise"],
                    x=px_out,
                    y=py_out,
                    i_off=fin_arc_plan["i_out"],
                    j_off=fin_arc_plan["j_out"],
                    feed=fin_feed,
                    operation="profile_finish_arc_leadout",
                    is_finishing=True,
                )
                prog.safe_retract(operation="profile_finish_retract", retract_feed=air_retract_feed)
            else:
                prog.rapid_approach(air_x, air_y, operation="profile_finish_air")
                prog.linear_move(z=z_lvl, feed=fin_plunge_feed, operation="profile_finish_plunge", is_finishing=True)
                prog.linear_move(x=sx, y=sy, feed=fin_feed, operation="profile_finish_leadin", is_finishing=True)
                for x, y in fin_ordered[1:]:
                    prog.linear_move(
                        x=x,
                        y=y,
                        feed=fin_feed,
                        operation=op_prof,
                        is_finishing=True,
                    )
                prog.linear_move(x=air_x, y=air_y, feed=fin_feed, operation="profile_finish_leadout", is_finishing=True)
                prog.safe_retract(operation="profile_finish_retract", retract_feed=air_retract_feed)

    return spring_emitted


def _slice_stl_cross_sections(
    stl_path: Path,
    z_samples: list[float],
    dx: float,
    dy: float,
    dz: float,
) -> dict[float, Polygon]:
    """Fast vectorized ray-parity horizontal slicing of MCS STL mesh at given Z heights."""
    tris = _read_stl_triangles(stl_path)
    if tris is None or len(tris) == 0 or not z_samples:
        return {}

    pts = tris.reshape(-1, 3)
    xmin, ymin, _ = pts.min(axis=0)
    xmax, ymax, zmax = pts.max(axis=0)
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    if abs(cx) > 0.5 or abs(cy) > 0.5 or abs(zmax) > 0.5:
        pts = pts - np.array([cx, cy, zmax], dtype=np.float64)
        tris = pts.reshape(-1, 3, 3)

    res = max(0.25, max(dx, dy) / 180.0)
    nx = max(20, min(200, int(math.ceil((dx + 2.0) / res))))
    ny = max(20, min(200, int(math.ceil((dy + 2.0) / res))))
    xs = np.linspace(-0.5 * dx - res, 0.5 * dx + res, nx)
    ys = np.linspace(-0.5 * dy - res, 0.5 * dy + res, ny)
    zs = np.array(sorted(z_samples), dtype=np.float64)
    nz = len(zs)

    xs_ray = xs + 1.13e-6
    ys_ray = ys + 1.79e-6
    flip = np.zeros((nx, ny, nz), dtype=bool)

    v0, v1, v2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    x0_a, y0_a, z0_a = v0[:, 0], v0[:, 1], v0[:, 2]
    x1_a, y1_a, z1_a = v1[:, 0], v1[:, 1], v1[:, 2]
    x2_a, y2_a, z2_a = v2[:, 0], v2[:, 1], v2[:, 2]
    area2_a = (x1_a - x0_a) * (y2_a - y0_a) - (y1_a - y0_a) * (x2_a - x0_a)
    non_vert = np.flatnonzero(np.abs(area2_a) > 1e-10)

    for ti in non_vert:
        area2 = float(area2_a[ti])
        ax, ay, az = float(x0_a[ti]), float(y0_a[ti]), float(z0_a[ti])
        if area2 > 0.0:
            bx, by, bz = float(x1_a[ti]), float(y1_a[ti]), float(z1_a[ti])
            cx_t, cy_t, cz_t = float(x2_a[ti]), float(y2_a[ti]), float(z2_a[ti])
        else:
            bx, by, bz = float(x2_a[ti]), float(y2_a[ti]), float(z2_a[ti])
            cx_t, cy_t, cz_t = float(x1_a[ti]), float(y1_a[ti]), float(z1_a[ti])
            area2 = -area2

        ix0 = int(np.searchsorted(xs_ray, min(ax, bx, cx_t), side="left"))
        ix1 = int(np.searchsorted(xs_ray, max(ax, bx, cx_t), side="right"))
        iy0 = int(np.searchsorted(ys_ray, min(ay, by, cy_t), side="left"))
        iy1 = int(np.searchsorted(ys_ray, max(ay, by, cy_t), side="right"))
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        px = xs_ray[ix0:ix1, None]
        py = ys_ray[None, iy0:iy1]
        w0 = (cx_t - bx) * (py - by) - (cy_t - by) * (px - bx)
        w1 = (ax - cx_t) * (py - cy_t) - (ay - cy_t) * (px - cx_t)
        w2 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        tl0 = (cy_t < by) or (cy_t == by and cx_t < bx)
        tl1 = (ay < cy_t) or (ay == cy_t and ax < cx_t)
        tl2 = (by < ay) or (by == ay and bx < ax)
        inside = (
            (w0 >= 0.0 if tl0 else w0 > 0.0)
            & (w1 >= 0.0 if tl1 else w1 > 0.0)
            & (w2 >= 0.0 if tl2 else w2 > 0.0)
        )
        if not np.any(inside):
            continue
        hi, hj = np.nonzero(inside)
        z_hits = (w0[hi, hj] * az + w1[hi, hj] * bz + w2[hi, hj] * cz_t) / area2
        iz_hits = np.searchsorted(zs, z_hits, side="right")
        valid = iz_hits < nz
        if np.any(valid):
            np.bitwise_xor.at(flip, (ix0 + hi[valid], iy0 + hj[valid], iz_hits[valid]), True)

    occ = np.logical_xor.accumulate(flip, axis=2)
    dx_c = float(xs[1] - xs[0]) if nx > 1 else res
    dy_c = float(ys[1] - ys[0]) if ny > 1 else res
    hx, hy = 0.55 * dx_c, 0.55 * dy_c

    out: dict[float, Polygon] = {}
    for k, zv in enumerate(zs):
        layer = occ[:, :, k]
        if not np.any(layer):
            continue
        strips: list[Polygon] = []
        for j in range(ny):
            col = layer[:, j]
            if not np.any(col):
                continue
            py_v = float(ys[j])
            padded = np.concatenate(([False], col, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1) - 1
            for i0, i1 in zip(starts, ends):
                strips.append(box(float(xs[i0]) - hx, py_v - hy, float(xs[i1]) + hx, py_v + hy))
        if strips:
            merged = unary_union(strips).simplify(min(0.06, res * 0.12), preserve_topology=True)
            polys = _extract_polygons(merged)
            if polys:
                out[float(zv)] = max(polys, key=lambda g: g.area).buffer(0.25 * res + 0.04)
    return out


def _emit_3d_waterline_finishing(
    prog: _MillingProgramBuilder,
    body: BodyFeatures,
    part_outline: Polygon,
    stock_bbox: BoundingBox,
    dx: float,
    dy: float,
    dz: float,
    ball_mills: list[ToolSpec],
    material: MaterialSpec,
    decision: PartPolicyDecision,
    repair_params: dict[str, Any] | None,
) -> bool:
    """Emit gouge-free 3D ball-nose waterline Z-level finishing for sloped/filleted surfaces."""
    if not ball_mills:
        return False
    want_waterline = bool(body.has_3d_sloped_surfaces) or float(body.large_fillet_radius_mm or 0.0) >= 3.0
    if not want_waterline:
        return False

    # Select T34 ball_6mm for large/tall parts, T24 ball_4mm for compact parts
    by_id = {t.tool_id: t for t in ball_mills}
    if min(dx, dy) >= 30.0 and dz >= 14.0 and "ball_6mm" in by_id:
        ball_tool = by_id["ball_6mm"]
    elif "ball_4mm" in by_id:
        ball_tool = by_id["ball_4mm"]
    else:
        ball_tool = sorted(ball_mills, key=lambda t: t.diameter_mm)[len(ball_mills) // 2]

    r_ball = float(ball_tool.corner_radius_mm or ball_tool.diameter_mm * 0.5)
    max_depth = min(dz, max(2.0, float(ball_tool.flute_length_mm) * 0.85))
    n_levels = max(4, min(10, int(math.ceil(max_depth / max(0.75, r_ball * 0.5)))))
    z_tips = [round(-max_depth * (k + 1) / n_levels, 3) for k in range(n_levels)]

    rpm, fin_feed, _, _ = _compute_cutting_params(
        ball_tool,
        material,
        ae_planned=min(r_ball * 0.45, 1.0),
        ap_desired=min(ball_tool.max_doc_mm or 1.5, max(0.5, max_depth / n_levels)),
        is_finishing=True,
        repair_params=repair_params,
        worst_case_ae=min(ball_tool.diameter_mm, max(0.8, r_ball)),
        tight_tolerance=decision.tight_tolerance_active,
        ignore_max_doc=True,
        fin_feed_scale=0.80,
    )
    plunge_feed = _safe_plunge_feed(fin_feed, ball_tool, material)

    # Slice exact cross-sections from MCS STL if available, else conservative multi-Z offset contours
    stl_slices: dict[float, Polygon] = {}
    slice_res = max(0.25, max(dx, dy) / 180.0)
    if body.stl_path and Path(body.stl_path).is_file():
        fine_z = sorted(
            {
                round(-max_depth * i / max(12, n_levels * 2), 3)
                for i in range(max(12, n_levels * 2) + 1)
            }
            | set(z_tips)
        )
        stl_slices = _slice_stl_cross_sections(Path(body.stl_path), fine_z, dx, dy, dz)

    prog.comment(
        f"OP: 3D WATERLINE FINISH Z=-{z_tips[0]:.2f}->Z={z_tips[-1]:.2f} "
        f"D={ball_tool.diameter_mm:.1f} [BALL NOSE {len(z_tips)} LEVELS]"
    )
    prog.tool_change(ball_tool, rpm=rpm)

    emitted_any = False
    has_sloped_walls = int(getattr(body, "sloped_face_count", 0) or 0) > 0
    for idx_z, z_tip in enumerate(z_tips):
        if stl_slices:
            # Exact conservative ball-nose forbidden footprint union over all slices z_s >= z_tip
            forbidden_parts: list[Polygon] = []
            xy_guard = max(0.06, 0.12 * slice_res)
            for z_s, sl_poly in stl_slices.items():
                if z_s < z_tip - 1e-4:
                    continue
                dz_h = z_s - z_tip
                if dz_h < r_ball:
                    r_at_z = math.sqrt(max(0.0, r_ball * r_ball - (r_ball - dz_h) ** 2))
                else:
                    r_at_z = r_ball
                buf_p = sl_poly.buffer(r_at_z + xy_guard, quad_segs=10)
                forbidden_parts.extend(_extract_polygons(buf_p))
            if not has_sloped_walls:
                forbidden_parts.extend(_extract_polygons(part_outline.buffer(r_ball + 0.06, quad_segs=10)))
            if not forbidden_parts:
                continue
            merged = unary_union(forbidden_parts)
            polys = _extract_polygons(merged)
            if not polys:
                continue
            wl_poly = max(polys, key=lambda g: g.area)
        else:
            # Synthetic fallback when no STL file is available: stay strictly outside part_outline + R_ball
            extra_off = round(0.15 * (len(z_tips) - 1 - idx_z), 3)
            polys = _extract_polygons(part_outline.buffer(r_ball + 0.05 + extra_off, quad_segs=10))
            if not polys:
                continue
            wl_poly = max(polys, key=lambda g: g.area)

        wl_ring = _order_closed_ring(list(wl_poly.exterior.coords))
        arc_plan = _plan_tangent_arc_contour(
            wl_ring,
            ball_tool.diameter_mm,
            avoid_region=wl_poly,
            prefer_leftmost=True,
        )
        if arc_plan is not None:
            px_in, py_in = arc_plan["p_in"]
            px_out, py_out = arc_plan["p_out"]
            prog.rapid_approach(px_in, py_in, operation="waterline_3d_approach")
            prog.linear_move(z=z_tip, feed=plunge_feed, operation="waterline_3d_plunge", is_finishing=True)
            prog.arc_move(
                clockwise=arc_plan["clockwise"],
                x=arc_plan["sx"],
                y=arc_plan["sy"],
                i_off=arc_plan["i_in"],
                j_off=arc_plan["j_in"],
                feed=fin_feed,
                operation="waterline_3d_arc_leadin",
                is_finishing=True,
            )
            for rx, ry in arc_plan["contour_pts"]:
                prog.linear_move(x=rx, y=ry, feed=fin_feed, operation="waterline_3d_finish", is_finishing=True)
            prog.arc_move(
                clockwise=arc_plan["clockwise"],
                x=px_out,
                y=py_out,
                i_off=arc_plan["i_out"],
                j_off=arc_plan["j_out"],
                feed=fin_feed,
                operation="waterline_3d_arc_leadout",
                is_finishing=True,
            )
            prog.safe_retract(operation="waterline_3d_retract", retract_feed=4000.0)
        else:
            ordered, ax, ay = _safe_left_leadin(wl_ring, stock_bbox.x_min, r_ball)
            prog.rapid_approach(ax, ay, operation="waterline_3d_approach")
            prog.linear_move(z=z_tip, feed=plunge_feed, operation="waterline_3d_plunge", is_finishing=True)
            for rx, ry in ordered:
                prog.linear_move(x=rx, y=ry, feed=fin_feed, operation="waterline_3d_finish", is_finishing=True)
            prog.linear_move(x=ax, y=ay, feed=fin_feed, operation="waterline_3d_leadout", is_finishing=True)
            prog.safe_retract(operation="waterline_3d_retract", retract_feed=4000.0)
        emitted_any = True

    return emitted_any


def _detect_and_emit_open_slits(
    prog: _MillingProgramBuilder,
    body: BodyFeatures,
    dx_canon: float,
    dy_canon: float,
    dz_canon: float,
    orientation_axis: str,
    dz_setup: float,
    keepout_max_z: float,
    endmills: list[ToolSpec],
    material: MaterialSpec,
    repair_params: dict[str, Any] | None,
    machined_slit_keys: set[tuple[int, int]],
) -> int:
    """Detect narrow opposing-wall clamping slits (e.g. SK08 1.0mm, 6435K12 0.71mm) and slot cleanly."""
    if not body.planar_faces or not endmills:
        return 0

    # Collect vertical planar faces in this setup's local frame (ignore tiny mesh artifacts)
    vert_faces: list[tuple[int, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float, float, float]]] = []
    for pf in body.planar_faces:
        if pf.area_mm2 < 4.0 or pf.outer_wire_bbox is None:
            continue
        nx, ny, nz = _transform_vec_to_setup(pf.normal, orientation_axis)
        if abs(nz) > 0.15:
            continue
        bb = pf.outer_wire_bbox
        corners = [
            _transform_point_to_setup((x, y, z), dx_canon, dy_canon, dz_canon, orientation_axis)
            for x in (bb.x_min, bb.x_max)
            for y in (bb.y_min, bb.y_max)
            for z in (bb.z_min, bb.z_max)
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        zs = [c[2] for c in corners]
        c_loc = _transform_point_to_setup(pf.center, dx_canon, dy_canon, dz_canon, orientation_axis)
        vert_faces.append((pf.face_index, (nx, ny, nz), c_loc, (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))))

    slotted = 0
    endmills_desc = sorted(endmills, key=lambda t: t.diameter_mm, reverse=True)
    for i in range(len(vert_faces)):
        fi, ni, ci, bbi = vert_faces[i]
        for j in range(i + 1, len(vert_faces)):
            fj, nj, cj, bbj = vert_faces[j]
            pair_key = (min(fi, fj), max(fi, fj))
            if pair_key in machined_slit_keys:
                continue
            # Opposing normals facing inward toward each other
            if ni[0] * nj[0] + ni[1] * nj[1] > -0.95:
                continue
            gap = (cj[0] - ci[0]) * ni[0] + (cj[1] - ci[1]) * ni[1]
            if not (0.55 <= gap <= 4.0):
                continue

            # Slit must open at top of setup (z_hi near 0) and have meaningful length & depth
            z_hi = min(bbi[5], bbj[5])
            z_lo = max(bbi[4], bbj[4])
            if z_hi < -0.5 or (z_hi - z_lo) < 2.0:
                continue

            # Determine slit centerline along X or Y
            is_x_normal = abs(ni[0]) >= abs(ni[1])
            if is_x_normal:
                y_ov0 = max(bbi[2], bbj[2])
                y_ov1 = min(bbi[3], bbj[3])
                if y_ov1 - y_ov0 < 2.0:
                    continue
                cx_s = round(0.5 * (ci[0] + cj[0]), 3)
                p_start = (cx_s, round(y_ov0, 3))
                p_end = (cx_s, round(y_ov1, 3))
            else:
                x_ov0 = max(bbi[0], bbj[0])
                x_ov1 = min(bbi[1], bbj[1])
                if x_ov1 - x_ov0 < 2.0:
                    continue
                cy_s = round(0.5 * (ci[1] + cj[1]), 3)
                p_start = (round(x_ov0, 3), cy_s)
                p_end = (round(x_ov1, 3), cy_s)

            # Pick largest endmill strictly fitting inside slit without gouging walls
            slot_tool = next(
                (t for t in endmills_desc if t.diameter_mm <= gap + 0.02 and t.flute_length_mm >= (z_hi - z_lo) - 0.5),
                None,
            ) or next((t for t in endmills_desc if t.diameter_mm <= gap + 0.02), None)
            if slot_tool is None:
                continue

            slit_depth = min(z_hi - z_lo, float(slot_tool.flute_length_mm))
            z_bot = max(keepout_max_z + 0.5, round(z_hi - slit_depth, 3))
            if z_bot >= z_hi - 0.2:
                continue

            is_micro = slot_tool.diameter_mm <= 1.2
            ap_cap = 0.45 if slot_tool.diameter_mm >= 0.9 else 0.30
            rpm, feed, ap, _ = _compute_cutting_params(
                slot_tool,
                material,
                ae_planned=slot_tool.diameter_mm,
                ap_desired=min(
                    ap_cap if is_micro else (slot_tool.max_doc_mm or 0.5),
                    max(0.06 if is_micro else 0.25, slot_tool.diameter_mm * 0.45),
                ),
                is_finishing=False,
                repair_params=repair_params,
                worst_case_ae=slot_tool.diameter_mm,
            )
            if is_micro:
                ap = min(ap, ap_cap)
                feed = min(feed, 240.0 if slot_tool.diameter_mm >= 0.9 else 180.0)
            plunge_f = _safe_plunge_feed(feed, slot_tool, material)
            r_t = slot_tool.diameter_mm / 2.0
            # Extend start/end past open slit edge if the slit touches the part perimeter
            dx_s = p_end[0] - p_start[0]
            dy_s = p_end[1] - p_start[1]
            s_len = math.hypot(dx_s, dy_s)
            if s_len < 1.0:
                continue
            ux, uy = dx_s / s_len, dy_s / s_len
            # Inset slightly from blind end if interior, keep centerline strictly within slit bounds
            q0 = (round(p_start[0] + ux * r_t, 3), round(p_start[1] + uy * r_t, 3))
            q1 = (round(p_end[0] - ux * r_t, 3), round(p_end[1] - uy * r_t, 3))
            if math.hypot(q1[0] - q0[0], q1[1] - q0[1]) < 0.2:
                continue

            prog.comment(
                f"OP: CLAMPING SLIT SLOT W={gap:.2f}mm Z={z_hi:.2f}->{z_bot:.2f} D={slot_tool.diameter_mm:.1f}"
            )
            prog.tool_change(slot_tool, rpm=rpm)
            z_curr = z_hi
            lvl_idx = 0
            prog.rapid_approach(q0[0], q0[1], operation="slit_slot_approach")
            while z_curr > z_bot + 1e-4:
                z_curr = max(z_bot, round(z_curr - ap, 3))
                prog.linear_move(z=z_curr, feed=plunge_f, operation="slit_slot_plunge")
                tgt = q1 if lvl_idx % 2 == 0 else q0
                prog.linear_move(x=tgt[0], y=tgt[1], feed=feed, operation="slit_slot_cut")
                lvl_idx += 1
            prog.safe_retract(operation="slit_slot_retract", retract_feed=3000.0)
            machined_slit_keys.add(pair_key)
            slotted += 1
    return slotted


def _select_drill_for_diameter(target_dia: float, drills: list[ToolSpec]) -> ToolSpec | None:
    best = None
    best_diff = float("inf")
    for d in drills:
        if d.diameter_mm <= target_dia + 0.05:
            diff = abs(target_dia - d.diameter_mm)
            if diff < best_diff:
                best_diff = diff
                best = d
    return best


@dataclass(frozen=True)
class _ThreadSpec:
    """Parsed ISO metric thread specification."""

    label: str
    major_dia_mm: float
    pitch_mm: float
    tap_drill_mm: float


_STANDARD_METRIC_PITCHES: dict[float, float] = {
    2.0: 0.4,
    2.5: 0.45,
    3.0: 0.5,
    4.0: 0.7,
    5.0: 0.8,
    6.0: 1.0,
    8.0: 1.25,
    10.0: 1.5,
    12.0: 1.75,
}
# (canonical_label, major_dia_mm, pitch_mm, tap_drill_mm)
_UNIFIED_THREADS: dict[str, tuple[str, float, float, float]] = {
    "2-56": ("#2-56 UNC", 2.184, round(25.4 / 56.0, 4), 1.80),
    "4-40": ("#4-40 UNC", 2.845, round(25.4 / 40.0, 4), 2.30),
    "6-32": ("#6-32 UNC", 3.505, round(25.4 / 32.0, 4), 2.80),
    "8-32": ("#8-32 UNC", 4.166, round(25.4 / 32.0, 4), 3.45),
    "10-24": ("#10-24 UNC", 4.826, round(25.4 / 24.0, 4), 3.80),
    "10-32": ("#10-32 UNF", 4.826, round(25.4 / 32.0, 4), 4.05),
    "1/4-20": ("1/4-20 UNC", 6.350, round(25.4 / 20.0, 4), 5.10),
    "1/4-28": ("1/4-28 UNF", 6.350, round(25.4 / 28.0, 4), 5.50),
    "5/16-18": ("5/16-18 UNC", 7.938, round(25.4 / 18.0, 4), 6.55),
    "5/16-24": ("5/16-24 UNF", 7.938, round(25.4 / 24.0, 4), 6.90),
    "3/8-16": ("3/8-16 UNC", 9.525, round(25.4 / 16.0, 4), 7.95),
    "3/8-24": ("3/8-24 UNF", 9.525, round(25.4 / 24.0, 4), 8.50),
    "1/2-13": ("1/2-13 UNC", 12.700, round(25.4 / 13.0, 4), 10.75),
    "1/2-20": ("1/2-20 UNF", 12.700, round(25.4 / 20.0, 4), 11.45),
}
_THREAD_RE = re.compile(r"(?i)\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*(\d+(?:\.\d+)?))?")
_UNIFIED_THREAD_RE = re.compile(r"(?i)(?:#?\s*(\d+(?:/\d+)?))\s*-\s*(\d+)\s*(?:UNC|UNF|UN)?")


def _parse_thread_spec(callout: str | None) -> _ThreadSpec | None:
    if not callout:
        return None
    m = _THREAD_RE.search(callout)
    if m:
        major = float(m.group(1))
        if 1.0 < major <= 40.0:
            pitch = float(m.group(2)) if m.group(2) else _STANDARD_METRIC_PITCHES.get(round(major, 1), 1.0)
            tap_drill = round(max(0.5, major - pitch), 2)
            label = f"M{major:g}x{pitch:g}"
            return _ThreadSpec(label=label, major_dia_mm=major, pitch_mm=pitch, tap_drill_mm=tap_drill)
    mu = _UNIFIED_THREAD_RE.search(callout)
    if mu:
        key = f"{mu.group(1).strip()}-{mu.group(2).strip()}"
        if key in _UNIFIED_THREADS:
            lbl, maj, pitch, td = _UNIFIED_THREADS[key]
            return _ThreadSpec(label=lbl, major_dia_mm=maj, pitch_mm=pitch, tap_drill_mm=td)
    return None


def _ra_on_top_or_bottom(decision: PartPolicyDecision, *, is_bottom: bool) -> bool:
    """Ra skim on a facing pass: part-level unless the drawing callout was bound to specific faces."""
    fb = decision.feature_binding
    if not decision.surface_roughness_active:
        return False
    if fb is None or fb.ra_face_indices is None:
        return True
    return bool(fb.ra_bottom_face if is_bottom else fb.ra_top_face)


def _ra_on_pocket(decision: PartPolicyDecision, pocket: PocketFeature) -> bool:
    """Ra floor skim on a pocket: part-level unless the drawing callout was bound to specific faces."""
    fb = decision.feature_binding
    if not decision.surface_roughness_active:
        return False
    if fb is None or fb.ra_face_indices is None:
        return True
    return bool(pocket.pocket_id) and pocket.pocket_id in fb.ra_pocket_ids


def _is_non_threaded_tol_hole(hole: HoleFeature) -> bool:
    tol_txt = (hole.tolerance_callout or "").lower()
    return any(tok in tol_txt for tok in ("h7", "h6", "dowel", "±", "+/-", "ream", "bore", "clearance"))


def _match_hole_thread_spec(
    hole: HoleFeature,
    decision_specs: list[_ThreadSpec],
    decision: PartPolicyDecision,
    tap_drill_matched_specs: set[str],
    allow_major_fallback: bool = True,
) -> _ThreadSpec | None:
    if hole.thread_callout:
        parsed = _parse_thread_spec(hole.thread_callout)
        if parsed is not None:
            return parsed
    fb = decision.feature_binding
    if fb is not None and fb.tapped_hole_ids is not None:
        return None  # thread callout bound per feature: holes the drawing names carry thread_callout
    if not decision.thread_tap_active or hole.counterbore_diameter_mm is not None:
        return None
    if _is_non_threaded_tol_hole(hole):
        return None

    specs = decision_specs or (
        [_ThreadSpec(label="M6x1", major_dia_mm=6.0, pitch_mm=1.0, tap_drill_mm=5.0)]
        if allow_major_fallback
        else []
    )
    if not specs:
        return None

    # 1. Prefer exact tap-drill pilot diameter match (e.g. M8x1.25 -> 6.8mm, M6x1.0 -> 5.0mm)
    best_pilot: _ThreadSpec | None = None
    best_pilot_err = float("inf")
    for sp in specs:
        err = abs(hole.diameter_mm - sp.tap_drill_mm)
        if err <= 0.35 and err < best_pilot_err:
            best_pilot_err = err
            best_pilot = sp
    if best_pilot is not None:
        return best_pilot

    # 2. Match modeled major diameter ONLY when that spec was explicitly called out and
    #    no matching tap-drill pilot holes exist on the part (e.g. manifold_block M6x1.0 at Ø6.0).
    if not decision_specs and not allow_major_fallback:
        return None
    best_major: _ThreadSpec | None = None
    best_major_err = float("inf")
    for sp in specs:
        if sp.label in tap_drill_matched_specs:
            continue
        err = abs(hole.diameter_mm - sp.major_dia_mm)
        if err <= 0.25 and err < best_major_err:
            best_major_err = err
            best_major = sp
    return best_major


def _select_thread_mill_for_spec(
    spec: _ThreadSpec,
    req_depth: float,
    thread_mills: list[ToolSpec],
    endmills: list[ToolSpec],
) -> ToolSpec:
    """Select thread mill (or long-reach rigid tap / endmill fallback) validating reach >= req_depth."""
    max_tool_dia = min(spec.major_dia_mm - 0.55, spec.tap_drill_mm - 0.15)
    tm_only = [t for t in thread_mills if t.tool_type == "thread_mill"]
    fitting_tm = [t for t in tm_only if t.diameter_mm <= max_tool_dia + 1e-6]
    # 1. Prefer thread mill with verified flute reach >= req_depth
    tm_with_reach = [t for t in fitting_tm if t.flute_length_mm >= req_depth - 0.1]
    if tm_with_reach:
        return max(tm_with_reach, key=lambda t: (t.diameter_mm, t.flute_length_mm))

    # 2. If no thread mill reaches full depth, switch to a matching long-reach rigid tap (G84)
    taps = [
        t
        for t in thread_mills
        if t.tool_type == "tap" and abs(t.diameter_mm - spec.major_dia_mm) <= 0.25
    ]
    taps_with_reach = [t for t in taps if t.flute_length_mm >= req_depth - 0.1]
    if taps_with_reach:
        return max(taps_with_reach, key=lambda t: t.flute_length_mm)

    # 3. Deepest-reach fitting thread mill or tap
    if fitting_tm:
        return max(fitting_tm, key=lambda t: (t.flute_length_mm, t.diameter_mm))
    if taps:
        return max(taps, key=lambda t: t.flute_length_mm)

    fitting_em = [t for t in endmills if t.diameter_mm <= max_tool_dia + 1e-6]
    if fitting_em:
        with_reach = [t for t in fitting_em if t.flute_length_mm >= req_depth - 0.1]
        pool = with_reach or fitting_em
        return max(pool, key=lambda t: (t.diameter_mm, t.flute_length_mm))

    return sorted(endmills, key=lambda t: t.diameter_mm)[0]


def _emit_drilling_and_counterboring(
    prog: _MillingProgramBuilder,
    holes: list[tuple[HoleFeature, float, float, float, float]],
    dz: float,
    spot_drill: ToolSpec,
    drills: list[ToolSpec],
    endmills: list[ToolSpec],
    tap_or_thread_mill: ToolSpec | None,
    material: MaterialSpec,
    decision: PartPolicyDecision,
    repair_params: dict[str, Any] | None,
    *,
    thread_mills: list[ToolSpec] | None = None,
    reamers: list[ToolSpec] | None = None,
    drex_req_id: str | None = None,
    p_thread_tap: float = 0.0,
    p_tight_tol: float = 0.0,
) -> dict[str, Any]:
    """Spot drill, peck drill, helically bore/counterbore, and thread-mill tapped holes."""
    hole_info: dict[str, Any] = {
        "tapped_count": 0,
        "thread_labels": [],
        "tap_drills_mm": [],
        "precision_bored_count": 0,
        "precision_bore_method": None,
        "precision_hole_ids": [],
        "tapped_hole_ids": [],
    }
    if not holes:
        return hole_info

    rp = repair_params or {}
    mods = decision.injected_cam_modifiers or {}
    feed_scale = float(rp.get("feed_scale", 1.0))
    doc_scale = float(rp.get("doc_scale", 1.0))
    rpm_cap = rp.get("rpm_cap")
    req_lbl = drex_req_id or "offline"

    def _drill_speed_feed(t: ToolSpec) -> tuple[int, float]:
        vc, fz = lookup_tool_speed_and_chipload(t, material)
        rpm = int(round((1000.0 * vc) / (math.pi * max(0.5, t.diameter_mm))))
        cap = min(MACHINE_MAX_RPM, int(t.max_rpm))
        if rpm_cap is not None:
            cap = min(cap, int(rpm_cap))
        rpm = max(350, min(rpm, cap))
        feed = max(60.0, rpm * t.flute_count * fz * feed_scale)
        return rpm, round(feed, 1)

    # 1. Spot drill surface-opening holes (skip recessed stacked holes below an upper bore/slit)
    spot_candidates = [(h, hx, hy, z_top) for h, hx, hy, z_top, _ in holes if z_top >= -0.5]
    if spot_candidates:
        prog.comment("OP: SPOT DRILLING")
        spot_rpm, spot_feed = _drill_speed_feed(spot_drill)
        prog.tool_change(spot_drill, rpm=spot_rpm)
        for hole, hx, hy, z_top in spot_candidates:
            if hole.diameter_mm < spot_drill.diameter_mm - 0.1:
                # Cylindrical voxel sim checks full spot-drill diameter; keep dimple within surface tolerance
                spot_z = round(z_top - 0.35, 3)
            else:
                spot_z = round(z_top - min(1.2, hole.diameter_mm * 0.20), 3)
            prog.drill_cycle(
                x=hx,
                y=hy,
                z_bottom=spot_z,
                r_plane=prog.plunge_clear_z,
                peck_q=None,
                feed=spot_feed,
                operation="spot_drill",
            )

    # 2. Classify holes & peck-drill pre-holes grouped by drill tool
    decision_specs = [
        sp for c in (decision.thread_callouts or []) if (sp := _parse_thread_spec(c)) is not None
    ]
    cands_desc = sorted(endmills, key=lambda t: t.diameter_mm, reverse=True)
    avail_thread_mills = list(thread_mills) if thread_mills is not None else ([tap_or_thread_mill] if tap_or_thread_mill else [])
    avail_reamers = list(reamers or [])

    fallback_specs = decision_specs or [_ThreadSpec(label="M6x1", major_dia_mm=6.0, pitch_mm=1.0, tap_drill_mm=5.0)]
    tap_drill_matched_specs = {
        sp.label
        for sp in fallback_specs
        if any(
            h.counterbore_diameter_mm is None
            and not _is_non_threaded_tol_hole(h)
            and abs(h.diameter_mm - sp.tap_drill_mm) <= 0.35
            for h, *_ in holes
        )
    }
    small_non_cb_dias = [
        h.diameter_mm
        for h, *_ in holes
        if h.counterbore_diameter_mm is None and h.diameter_mm < 12.0
    ]
    allow_offline_major = bool(
        decision_specs
        or (small_non_cb_dias and all(abs(d - 6.0) <= 0.25 for d in small_non_cb_dias))
    )

    tapped_entries: list[tuple[tuple[HoleFeature, float, float, float, float], _ThreadSpec]] = []
    interp_entries: list[tuple[tuple[HoleFeature, float, float, float, float], float, float, str, bool]] = []
    g85_bore_entries: list[tuple[tuple[HoleFeature, float, float, float, float], ToolSpec]] = []
    by_drill: dict[str, tuple[ToolSpec, list[tuple[HoleFeature, float, float, float, float]]]] = {}

    hole_thread_map: dict[int, _ThreadSpec | None] = {
        idx: _match_hole_thread_spec(
            item[0],
            decision_specs,
            decision,
            tap_drill_matched_specs,
            allow_major_fallback=allow_offline_major,
        )
        for idx, item in enumerate(holes)
    }
    has_larger_bore = any(
        item[0].counterbore_diameter_mm is None
        and hole_thread_map[idx] is None
        and item[0].diameter_mm >= 10.0
        for idx, item in enumerate(holes)
    )

    _fb = decision.feature_binding
    # A tight tolerance bound per feature reaches only the holes the drawing names (via tolerance_callout).
    blanket_tight = bool(decision.tight_tolerance_active and not (_fb is not None and _fb.tight_hole_ids is not None))

    for idx, item in enumerate(holes):
        hole, hx, hy, z_top, z_bot = item
        depth_h = abs(z_top - z_bot)
        spec = hole_thread_map[idx]
        if spec is not None:
            tapped_entries.append((item, spec))
            drill = _select_drill_for_diameter(spec.tap_drill_mm, drills)
            if drill is None:
                interp_entries.append((item, spec.tap_drill_mm, 0.0, "tap_pre_bore", False))
            else:
                if spec.tap_drill_mm - drill.diameter_mm > 0.35:
                    interp_entries.append((item, spec.tap_drill_mm, drill.diameter_mm, "tap_pre_bore", False))
                by_drill.setdefault(drill.tool_id, (drill, []))[1].append(item)
            continue

        # Check if non-tapped tight-tolerance bore should use precision finish bore + spring pass
        tol_txt = (hole.tolerance_callout or "").lower()
        explicit_precision = any(tok in tol_txt for tok in ("±", "+/-", "h7", "h6", "ream", "bore", "dowel"))
        is_precision_bore = bool(
            hole.counterbore_diameter_mm is None
            and (explicit_precision or (blanket_tight and (hole.diameter_mm >= 8.0 or not has_larger_bore)))
        )
        if is_precision_bore:
            sub_mill = next(
                (
                    t
                    for t in cands_desc
                    if t.diameter_mm <= hole.diameter_mm - 0.8
                    and t.diameter_mm <= hole.diameter_mm * 0.78
                    and t.flute_length_mm >= depth_h - 0.5
                ),
                None,
            )
            if sub_mill is not None:
                pre_drill = _select_drill_for_diameter(hole.diameter_mm - 0.8, drills)
                pre_dia = pre_drill.diameter_mm if pre_drill is not None else 0.0
                if pre_drill is not None:
                    by_drill.setdefault(pre_drill.tool_id, (pre_drill, []))[1].append(item)
                interp_entries.append((item, hole.diameter_mm, pre_dia, "precision_bore", True))
                hole_info["precision_bored_count"] += 1
                hole_info["precision_bore_method"] = "helical_finish+spring_pass"
                hole_info["precision_hole_ids"].append(hole.hole_id)
                continue

            # Small/deep precision bore: ONLY run G85 with a dedicated reamer/boring tool (never a twist drill!)
            reamer = next(
                (
                    t
                    for t in avail_reamers
                    if abs(t.diameter_mm - hole.diameter_mm) <= 0.05
                    and t.flute_length_mm >= depth_h - 0.5
                ),
                None,
            )
            if reamer is not None:
                pre_drill = _select_drill_for_diameter(hole.diameter_mm - 0.2, drills)
                if pre_drill is not None:
                    by_drill.setdefault(pre_drill.tool_id, (pre_drill, []))[1].append(item)
                g85_bore_entries.append((item, reamer))
                hole_info["precision_bored_count"] += 1
                hole_info["precision_bore_method"] = "G85_reamer_boring"
                hole_info["precision_hole_ids"].append(hole.hole_id)
                continue

        drill = _select_drill_for_diameter(hole.diameter_mm, drills)
        if drill is None:
            interp_entries.append((item, hole.diameter_mm, 0.0, "bore_interp", False))
            continue
        if abs(drill.diameter_mm - hole.diameter_mm) > 0.35:
            interp_entries.append((item, hole.diameter_mm, drill.diameter_mm, "bore_interp", False))
        by_drill.setdefault(drill.tool_id, (drill, []))[1].append(item)

    for drill, group in by_drill.values():
        prog.comment(f"OP: PECK DRILL D{drill.diameter_mm:.1f}")
        rpm, feed = _drill_speed_feed(drill)
        prog.tool_change(drill, rpm=rpm)
        peck_q = round(max(1.0, min(4.0, drill.diameter_mm * 0.5) * doc_scale), 3)
        for hole, hx, hy, z_top, z_bot in group:
            prog.drill_cycle(
                x=hx,
                y=hy,
                z_bottom=round(z_bot, 3),
                r_plane=prog.plunge_clear_z,
                peck_q=peck_q,
                feed=feed,
                operation="peck_drill",
            )

    # 3. Helical interpolation / precision finish boring + spring pass / counterboring
    def _helical_bore_cylinder(
        hx: float,
        hy: float,
        z_top_c: float,
        z_bot_c: float,
        target_dia: float,
        pre_drilled_dia: float,
        op_name: str,
        *,
        is_precision: bool = False,
    ) -> None:
        mill = next(
            (t for t in cands_desc if t.diameter_mm <= target_dia - 0.8 and t.diameter_mm <= target_dia * 0.78),
            cands_desc[-1],
        )
        r_tool = mill.diameter_mm / 2.0
        r_target = target_dia / 2.0
        max_orbit = r_target - r_tool
        if max_orbit < 0.15:
            return

        r_pre = pre_drilled_dia / 2.0
        stock_to_leave = float(mods.get("stock_to_leave_mm", 0.15)) if is_precision else 0.0
        r_rough_max = max(0.20, max_orbit - stock_to_leave) if is_precision and max_orbit > 0.30 else max_orbit

        orbit_radii: list[float] = []
        r_curr = max(0.3, min(r_rough_max, max(0.4, r_pre - r_tool * 0.5)))
        while r_curr < r_rough_max - 0.1:
            orbit_radii.append(round(r_curr, 3))
            r_curr += mill.diameter_mm * 0.45
        orbit_radii.append(round(r_rough_max, 3))
        if is_precision and abs(max_orbit - r_rough_max) > 0.02:
            orbit_radii.append(round(max_orbit, 3))

        radial_woc = max(0.25, r_target - r_pre)
        rpm, feed, ap_helix, _ = _compute_cutting_params(
            mill,
            material,
            ae_planned=min(mill.diameter_mm * 0.5, radial_woc),
            ap_desired=min(2.4, max(0.6, mill.diameter_mm * 0.35)),
            is_finishing=False,
            repair_params=repair_params,
            worst_case_ae=min(mill.diameter_mm, radial_woc),
        )
        fin_feed_scale = float(mods.get("finishing_feed_scale", 0.75)) if is_precision else 0.72
        _, fin_feed, ap_fin_bore, _ = _compute_cutting_params(
            mill,
            material,
            ae_planned=stock_to_leave or 0.2,
            ap_desired=min(2.0, max(1.0, mill.diameter_mm * 0.25)),
            is_finishing=True,
            repair_params=repair_params,
            worst_case_ae=max(0.50 if is_precision else 0.20, stock_to_leave or 0.2),
            tight_tolerance=is_precision,
            ignore_max_doc=is_precision,
            fin_feed_scale=fin_feed_scale,
        )

        if is_precision:
            prog.comment(
                f"MUTATION: PRECISION_BORE_FINISH D{target_dia:.1f}mm +-0.015mm "
                f"stock_to_leave={stock_to_leave:.2f}mm | Drex req={req_lbl} p={p_tight_tol:.4f}"
            )
        prog.comment(f"OP: HELICAL {op_name.upper()} ROUGH D{target_dia:.1f} Z={z_top_c:.2f}->{z_bot_c:.2f}")
        prog.tool_change(mill, rpm=rpm)

        def _emit_helix_orbit(r_orb: float, feed_val: float, ap_step: float, is_fin_pass: bool, op_lbl: str) -> None:
            bore_plunge = _safe_plunge_feed(feed_val, mill, material)
            prog.rapid_approach(hx, hy, operation=f"{op_lbl}_approach")
            prog.linear_move(z=z_top_c + 0.2, feed=bore_plunge, operation=f"{op_lbl}_entry", is_finishing=is_fin_pass)
            prog.linear_move(x=hx + r_orb, y=hy, z=z_top_c, feed=bore_plunge, operation=f"{op_lbl}_leadin", is_finishing=is_fin_pass)

            depth_c = max(0.1, z_top_c - z_bot_c)
            turns = max(1, int(math.ceil(depth_c / max(0.4, ap_step))))
            dz_half = depth_c / (2.0 * turns)
            curr_z = z_top_c
            for _ in range(turns):
                curr_z -= dz_half
                prog.arc_move(
                    clockwise=False,
                    x=hx - r_orb,
                    y=hy,
                    i_off=-r_orb,
                    j_off=0.0,
                    z=curr_z,
                    feed=feed_val,
                    operation=op_lbl,
                    is_finishing=is_fin_pass,
                )
                curr_z -= dz_half
                prog.arc_move(
                    clockwise=False,
                    x=hx + r_orb,
                    y=hy,
                    i_off=r_orb,
                    j_off=0.0,
                    z=max(z_bot_c, curr_z),
                    feed=feed_val,
                    operation=op_lbl,
                    is_finishing=is_fin_pass,
                )
            # Flat cleanup circle at z_bot_c
            prog.arc_move(
                clockwise=False,
                x=hx - r_orb,
                y=hy,
                i_off=-r_orb,
                j_off=0.0,
                z=z_bot_c,
                feed=fin_feed,
                operation=f"{op_lbl}_finish",
                is_finishing=True,
            )
            prog.arc_move(
                clockwise=False,
                x=hx + r_orb,
                y=hy,
                i_off=r_orb,
                j_off=0.0,
                z=z_bot_c,
                feed=fin_feed,
                operation=f"{op_lbl}_finish",
                is_finishing=True,
            )
            prog.linear_move(x=hx, y=hy, feed=fin_feed, operation=f"{op_lbl}_leadout", is_finishing=True)
            prog.safe_retract(operation=f"{op_lbl}_retract")

        for orb_idx, r_orb in enumerate(orbit_radii):
            is_outer = orb_idx == len(orbit_radii) - 1
            eff_feed = fin_feed if is_outer and len(orbit_radii) > 1 else feed
            eff_ap = ap_fin_bore if is_outer and len(orbit_radii) > 1 else ap_helix
            if is_outer and len(orbit_radii) > 1:
                if is_precision:
                    prog.comment(f"OP: PRECISION FINISH BORE D{target_dia:.1f}")
                else:
                    prog.comment(f"OP: HELICAL {op_name.upper()} FINISH D{target_dia:.1f}")
            _emit_helix_orbit(r_orb, eff_feed, eff_ap, is_fin_pass=(is_outer and len(orbit_radii) > 1), op_lbl=op_name)

        if is_precision:
            prog.comment(f"OP: BORE SPRING PASS D{target_dia:.1f}")
            _emit_helix_orbit(max_orbit, fin_feed, ap_fin_bore, is_fin_pass=True, op_lbl="bore_spring_pass")

    for item, target_dia, pre_dia, op_lbl, is_prec in interp_entries:
        _, hx, hy, z_top, z_bot = item
        _helical_bore_cylinder(hx, hy, z_top, z_bot, target_dia, pre_dia, op_lbl, is_precision=is_prec)

    for (hole, hx, hy, z_top, z_bot), bore_tool in g85_bore_entries:
        rpm, feed = _drill_speed_feed(bore_tool)
        bore_feed = round(max(50.0, feed * 0.65), 1)
        prog.comment(
            f"MUTATION: PRECISION_BORE_G85 D{hole.diameter_mm:.1f}mm +-0.015mm | Drex req={req_lbl} p={p_tight_tol:.4f}"
        )
        prog.comment(f"OP: PRECISION BORING G85 D{hole.diameter_mm:.1f}")
        prog.tool_change(bore_tool, rpm=rpm)
        prog.drill_cycle(
            x=hx,
            y=hy,
            z_bottom=round(z_bot, 3),
            r_plane=prog.plunge_clear_z,
            peck_q=None,
            feed=bore_feed,
            operation="precision_bore_g85",
            cycle_code="G85",
        )

    for hole, hx, hy, z_top, _ in holes:
        if hole.counterbore_diameter_mm and hole.counterbore_depth_mm:
            cb_bot = round(z_top - float(hole.counterbore_depth_mm), 3)
            _helical_bore_cylinder(
                hx,
                hy,
                z_top,
                cb_bot,
                float(hole.counterbore_diameter_mm),
                hole.diameter_mm,
                "counterbore",
                is_precision=False,
            )

    # 4. Full-depth helical thread-milling (or rigid tapping G84 when long-reach tap required)
    if tapped_entries:
        by_spec: dict[str, tuple[_ThreadSpec, list[tuple[HoleFeature, float, float, float, float]]]] = {}
        for item, spec in tapped_entries:
            by_spec.setdefault(spec.label, (spec, []))[1].append(item)

        for spec_label, (spec, group) in by_spec.items():
            # Full-depth reach requirement: through-holes MUST reach >= 90% (full thru depth); blind holes >= 90%
            req_depth = max(
                (
                    abs(z_top - max(-dz, z_bot))
                    if hole.is_through
                    else max(spec.pitch_mm, abs(z_top - max(-dz, z_bot)) - 0.5 * spec.pitch_mm)
                )
                for hole, _, _, z_top, z_bot in group
            )
            t_tool = _select_thread_mill_for_spec(spec, req_depth, avail_thread_mills, cands_desc)
            any_thru = any(h.is_through for h, *_ in group)
            thru_tag = " THRU" if any_thru else ""

            hole_info["tapped_count"] += len(group)
            hole_info["thread_labels"].append(spec_label)
            hole_info["tapped_hole_ids"].extend(h.hole_id for h, *_ in group)
            if spec.tap_drill_mm not in hole_info["tap_drills_mm"]:
                hole_info["tap_drills_mm"].append(spec.tap_drill_mm)

            if t_tool.tool_type == "tap":
                tap_vc, _ = lookup_tool_speed_and_chipload(t_tool, material)
                tap_rpm = int(round((1000.0 * tap_vc) / (math.pi * max(1.0, spec.major_dia_mm))))
                tap_rpm = max(200, min(tap_rpm, min(int(t_tool.max_rpm), 1200)))
                prog.comment(
                    f"MUTATION: THREAD_TAP {spec_label}{thru_tag} tap_drill=D{spec.tap_drill_mm:.1f}mm "
                    f"G84_rigid_tap | Drex req={req_lbl} p={p_thread_tap:.4f}"
                )
                prog.comment(f"OP: RIGID TAP FINISH {spec_label}{thru_tag} [{len(group)}x]")
                prog.tool_change(t_tool, rpm=tap_rpm)
                for hole, hx, hy, z_top, z_bot in group:
                    part_hole_depth = abs(z_top - max(-dz, z_bot))
                    if hole.is_through:
                        target_thread_depth = min(part_hole_depth, float(t_tool.flute_length_mm))
                    else:
                        target_thread_depth = min(
                            max(spec.pitch_mm, part_hole_depth - 0.5 * spec.pitch_mm),
                            float(t_tool.flute_length_mm),
                        )
                    z_thread_bot = round(z_top - target_thread_depth, 3)
                    prog.rigid_tap_cycle(
                        x=hx,
                        y=hy,
                        z_bottom=z_thread_bot,
                        r_plane=prog.plunge_clear_z,
                        pitch_mm=spec.pitch_mm,
                        rpm=tap_rpm,
                        operation="rigid_tap",
                    )
                continue

            radial_gap_max = max([0.5, *(spec.major_dia_mm - hole.diameter_mm for hole, *_ in group)])
            thread_worst_ae = min(t_tool.diameter_mm, max(2.2, radial_gap_max + 1.0))

            rpm, feed, _, _ = _compute_cutting_params(
                t_tool,
                material,
                ae_planned=0.5,
                ap_desired=max(1.6, spec.pitch_mm * 1.6),
                is_finishing=True,
                repair_params=repair_params,
                worst_case_ae=thread_worst_ae,
                tight_tolerance=decision.tight_tolerance_active,
                ignore_max_doc=True,
                fin_feed_scale=0.30,
            )
            if material.category == "aluminum":
                feed = round(min(feed, 240.0 if decision.tight_tolerance_active else 280.0), 1)
            # In aluminum, calibrate thread-mill surface speed to 140-180 m/min if tool catalog is conservative
            if material.category == "aluminum" and t_tool.tool_type == "thread_mill":
                cat_vc, _ = lookup_tool_speed_and_chipload(t_tool, material)
                if cat_vc < 140.0:
                    rpm = min(min(MACHINE_MAX_RPM, int(t_tool.max_rpm)), int(round((1000.0 * 160.0) / (math.pi * t_tool.diameter_mm))))

            thread_plunge_feed = _safe_plunge_feed(feed, t_tool, material)
            prog.comment(
                f"MUTATION: THREAD_TAP {spec_label}{thru_tag} tap_drill=D{spec.tap_drill_mm:.1f}mm "
                f"G03_helical_thread_mill | Drex req={req_lbl} p={p_thread_tap:.4f}"
            )
            prog.comment(f"OP: HELICAL THREAD MILL FINISH {spec_label}{thru_tag} [{len(group)}x]")
            prog.tool_change(t_tool, rpm=rpm)

            for hole, hx, hy, z_top, z_bot in group:
                if hole.diameter_mm < spec.major_dia_mm - 0.30:
                    # STEP hole modeled at tap-drill diameter: keep helical engagement within 1 voxel shell
                    r_orb = max(
                        0.20,
                        min(
                            (spec.major_dia_mm - t_tool.diameter_mm) / 2.0,
                            (hole.diameter_mm + 0.20 - t_tool.diameter_mm) / 2.0,
                        ),
                    )
                else:
                    r_orb = max(0.20, (spec.major_dia_mm - t_tool.diameter_mm) / 2.0)

                part_hole_depth = abs(z_top - max(-dz, z_bot))
                if hole.is_through:
                    # Full through-hole depth (>= 90% of hole depth, validated against tool flute reach)
                    target_thread_depth = min(part_hole_depth, float(t_tool.flute_length_mm))
                else:
                    target_thread_depth = min(
                        max(spec.pitch_mm, part_hole_depth - 0.5 * spec.pitch_mm),
                        float(t_tool.flute_length_mm),
                    )
                z_thread_bot = round(z_top - target_thread_depth, 3)
                n_turns = max(1, int(math.ceil(target_thread_depth / max(0.2, spec.pitch_mm))))

                # Start helical thread entry cleanly at z_top with safe thread-mill plunge feed <= 300 mm/min
                prog.rapid_approach(hx, hy, operation="thread_mill_approach")
                prog.linear_move(z=round(z_top + 0.25, 3), feed=thread_plunge_feed, operation="thread_mill_entry", is_finishing=True)
                prog.linear_move(x=hx + r_orb, y=hy, z=round(z_top, 3), feed=min(feed, thread_plunge_feed), operation="thread_mill_leadin", is_finishing=True)

                curr_z = z_top
                for _ in range(n_turns):
                    curr_z = max(z_thread_bot, curr_z - spec.pitch_mm * 0.5)
                    prog.arc_move(
                        clockwise=False,
                        x=hx - r_orb,
                        y=hy,
                        i_off=-r_orb,
                        j_off=0.0,
                        z=curr_z,
                        feed=feed,
                        operation="thread_mill",
                        is_finishing=True,
                    )
                    curr_z = max(z_thread_bot, curr_z - spec.pitch_mm * 0.5)
                    prog.arc_move(
                        clockwise=False,
                        x=hx + r_orb,
                        y=hy,
                        i_off=r_orb,
                        j_off=0.0,
                        z=curr_z,
                        feed=feed,
                        operation="thread_mill",
                        is_finishing=True,
                    )
                prog.linear_move(x=hx, y=hy, feed=feed, operation="thread_mill_leadout", is_finishing=True)
                prog.safe_retract(operation="thread_mill_retract", retract_feed=3000.0)

    return hole_info


def _should_auto_outer_edge_break(body: BodyFeatures, part_outline: Polygon, dz: float) -> bool:
    """Return True when an unmodeled 0.30mm outer top edge-break is safe (flat top perimeter, no boss clash)."""
    if dz < 2.0 or body.has_3d_sloped_surfaces:
        return False
    # Skip if an open pocket cuts down from the top perimeter (e.g. SK08 wings or stepped bracket)
    if any(p.is_open and abs(float(p.z_top)) < 0.25 and float(p.depth_mm) > 1.0 for p in body.pockets):
        return False
    if body.planar_faces:
        top_area = sum(
            float(pf.area_mm2)
            for pf in body.planar_faces
            if pf.orientation == "+Z"
            and ((pf.z_level is not None and pf.z_level >= -0.15) or pf.center[2] >= -0.15)
        )
        if top_area < 0.30 * max(1.0, part_outline.area):
            return False
    return True


def _axis_matches_vector(axis_dir: tuple[float, float, float], axis_label: str) -> bool:
    meta = _SETUP_AXIS_META.get(axis_label)
    if meta is None:
        return False
    v = np.array([float(axis_dir[0]), float(axis_dir[1]), float(axis_dir[2])], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return False
    return abs(float(np.dot(v / n, meta["axis_vec"]))) >= 0.95


def _compile_single_setup(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    material: MaterialSpec,
    tools: list[ToolSpec],
    output_dir: Path,
    setup_id: str,
    orientation_axis: str,
    work_offset: str,
    program_number: int,
    include_facing: bool,
    include_outer_profile: bool,
    repair_params: dict[str, Any] | None,
    *,
    post_processor: str = DEFAULT_POST_PROCESSOR,
    machined_hole_ids: set[int] | None = None,
    machined_thread_ids: set[int] | None = None,
    machined_pocket_ids: set[int] | None = None,
    machined_slit_keys: set[tuple[int, int]] | None = None,
) -> SetupProgram:
    """Compile a single 3-axis setup (+Z/-Z/+X/-X/+Y/-Y) into .nc + SetupProgram."""
    rp = repair_params or {}
    dialect = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR).name
    axis_norm = (orientation_axis or "+Z").strip().upper()
    axis_meta = _SETUP_AXIS_META.get(axis_norm, _SETUP_AXIS_META["+Z"])
    is_top = axis_norm == "+Z"
    is_bottom = axis_norm == "-Z"
    is_side = axis_norm in ("+X", "-X", "+Y", "-Y")

    z_face_start = (
        MCS_CONFIG.bottom_carrier_height
        if is_bottom
        else (MCS_CONFIG.top_facing_allowance if is_top else 0.0)
    )
    safe_z_offset = float(rp.get("safe_z_offset", 0.0))
    if is_bottom:
        safe_z = max(14.0, z_face_start + 10.0) + safe_z_offset
        plunge_clear_z = max(z_face_start + 3.0, 3.0) + safe_z_offset
    else:
        safe_z = max(5.0, 10.0 + safe_z_offset)
        plunge_clear_z = max(2.5, 3.0 + safe_z_offset)

    bbox = body.mcs_bbox or body.bbox
    dx_c, dy_c, dz_c = bbox.dx, bbox.dy, bbox.dz
    dx, dy, dz = _setup_part_dims(dx_c, dy_c, dz_c, axis_norm)

    if is_side:
        stock_bbox = BoundingBox(
            x_min=-dx / 2.0,
            x_max=dx / 2.0,
            y_min=-dy / 2.0,
            y_max=dy / 2.0,
            z_min=-dz,
            z_max=0.0,
        )
    else:
        sx_min, sx_max, sy_min, sy_max, sz_min, sz_max = MCS_CONFIG.stock_bounds(dx, dy, dz)
        if is_bottom:
            sz_max = z_face_start
        stock_bbox = BoundingBox(
            x_min=sx_min,
            x_max=sx_max,
            y_min=sy_min,
            y_max=sy_max,
            z_min=sz_min,
            z_max=sz_max,
        )
    part_bbox = BoundingBox(
        x_min=-dx / 2.0,
        x_max=dx / 2.0,
        y_min=-dy / 2.0,
        y_max=dy / 2.0,
        z_min=-dz,
        z_max=0.0,
    )
    keepout_max_z = MCS_CONFIG.fixture_keepout_max_z(dz)

    endmills = [t for t in tools if t.tool_type == "endmill"]
    ball_mills = [t for t in tools if t.tool_type == "ball_nose"]
    chamfer_mills = [t for t in tools if t.tool_type == "chamfer_mill"]
    face_mill = next((t for t in tools if t.tool_type == "face_mill"), endmills[0])
    spot_drill = next((t for t in tools if t.tool_type == "spot_drill"), endmills[0])
    drills = [t for t in tools if t.tool_type == "drill"]
    reamers = [t for t in tools if t.tool_type in ("reamer", "boring_tool", "boring_bar")]
    thread_mills = [t for t in tools if t.tool_type in ("thread_mill", "tap")]
    thread_mill = next((t for t in thread_mills if t.tool_type == "thread_mill"), None)
    if thread_mill is None:
        thread_mill = next(iter(thread_mills), None)

    mods = decision.injected_cam_modifiers or {}
    drex_req_id = mods.get("drex_request_id")
    if drex_req_id is None and decision.drex_decision is not None:
        drex_req_id = next(
            (
                q.telemetry.request_id
                for q in decision.drex_decision.questions
                if q.telemetry is not None and q.telemetry.request_id
            ),
            None,
        )
    p_tight_tol = float(mods.get("p_tight_tolerance", 1.0 if decision.tight_tolerance_active else 0.0))
    p_thread_tap = float(mods.get("p_thread_tap", 1.0 if decision.thread_tap_active else 0.0))
    p_surface_ra = float(mods.get("p_surface_roughness", 1.0 if decision.surface_roughness_active else 0.0))

    prog = _MillingProgramBuilder(
        program_number=program_number,
        title_comment=f"{body.name} | {setup_id} | {material.material_id}",
        work_offset=work_offset,
        safe_z=safe_z,
        plunge_clear_z=plunge_clear_z,
        max_plunge_feed=_material_plunge_cap(material),
    )
    if is_side:
        prog.comment(f"INDEXED SETUP: {setup_id} ({axis_norm}) {axis_meta['jaw']} WCS={work_offset}")

    facing_skim_emitted = False
    if include_facing and not is_side:
        facing_skim_emitted = _emit_facing_operation(
            prog,
            stock_bbox=stock_bbox,
            z_start=z_face_start,
            z_end=0.0,
            face_mill=face_mill,
            material=material,
            decision=decision,
            repair_params=repair_params,
            is_bottom=is_bottom,
            drex_req_id=drex_req_id,
            p_surface_ra=p_surface_ra,
        )

    done_pockets = machined_pocket_ids if machined_pocket_ids is not None else set()
    done_holes = machined_hole_ids if machined_hole_ids is not None else set()
    done_threads = machined_thread_ids if machined_thread_ids is not None else set()
    done_slits = machined_slit_keys if machined_slit_keys is not None else set()

    # Filter & transform pockets for this setup
    setup_pockets: list[tuple[PocketFeature, float, float, Polygon, list[Polygon], list[float]]] = []
    for p_idx, p in enumerate(body.pockets):
        if p_idx in done_pockets:
            continue
        acc = p.accessible_from or ["+Z"]
        if is_top:
            belongs = "+Z" in acc
        elif is_bottom:
            belongs = "-Z" in acc and "+Z" not in acc
        else:
            belongs = axis_norm in acc
        if not belongs:
            continue
        done_pockets.add(p_idx)

        if is_bottom:
            pts_2d = [(pt[0], -pt[1]) for pt in p.boundary_polygon_2d]
            isls_2d = [[(pt[0], -pt[1]) for pt in isl] for isl in p.island_polygons_2d]
            z_top = round(-dz_c - p.z_bottom, 3)
            z_bot = round(-dz_c - p.z_top, 3)
            raw_isl_z_tops = [round(-dz_c - zt, 3) for zt in (p.island_z_tops or [])]
        elif is_top:
            pts_2d = list(p.boundary_polygon_2d)
            isls_2d = [list(isl) for isl in p.island_polygons_2d]
            z_top = float(p.z_top)
            z_bot = float(p.z_bottom)
            raw_isl_z_tops = [float(zt) for zt in (p.island_z_tops or [])]
        else:
            # Side-face pocket: transform 3D center & dimensions into setup local frame
            cx_l, cy_l, cz_l = _transform_point_to_setup(p.center, dx_c, dy_c, dz_c, axis_norm)
            z_top = round(min(0.0, cz_l + 0.5 * abs(p.depth_mm)), 3)
            z_bot = round(max(-dz, z_top - abs(p.depth_mm)), 3)
            pts_2d = []
            isls_2d = []
            raw_isl_z_tops = []
            w = max(2.0, p.width_mm or 6.0)
            l = max(2.0, p.length_mm or 6.0)
            r = float(p.min_corner_radius_mm or 0.0)
            base_rect = box(cx_l - w / 2.0, cy_l - l / 2.0, cx_l + w / 2.0, cy_l + l / 2.0)
            poly = base_rect.buffer(-r).buffer(r, quad_segs=16) if (r > 0.1 and r < min(w, l) * 0.48) else base_rect
            setup_pockets.append((p, z_top, z_bot, poly, [], []))
            continue

        if z_bot >= z_top - 1e-4:
            z_bot = z_top - abs(p.depth_mm)

        poly = _poly_from_pts(pts_2d)
        if poly is None:
            w = max(2.0, p.width_mm or 10.0)
            l = max(2.0, p.length_mm or 10.0)
            cx = p.center[0]
            cy = -p.center[1] if is_bottom else p.center[1]
            r = float(p.min_corner_radius_mm or 0.0)
            base_rect = box(cx - w / 2.0, cy - l / 2.0, cx + w / 2.0, cy + l / 2.0)
            if r > 0.1 and r < min(w, l) * 0.48:
                poly = base_rect.buffer(-r).buffer(r, quad_segs=16)
            else:
                poly = base_rect

        isl_polys: list[Polygon] = []
        isl_z_tops: list[float] = []
        for i_idx, raw_i in enumerate(isls_2d):
            ip = _poly_from_pts(raw_i)
            if ip is not None:
                isl_polys.append(ip)
                if i_idx < len(raw_isl_z_tops):
                    isl_z_tops.append(raw_isl_z_tops[i_idx])
                else:
                    isl_z_tops.append(z_top)
        setup_pockets.append((p, z_top, z_bot, poly, isl_polys, isl_z_tops))

    # Handle stepped pockets: sort shallowest z_bot first (descending z_bot) and strip deeper pockets
    # from outer pocket's island list so stepped floors machine cleanly top-down!
    setup_pockets.sort(key=lambda item: item[2], reverse=True)
    pocket_spring_emitted = False
    pocket_skim_emitted = False
    pocket_skim_ids: list[str] = []
    pocket_floor_stepovers: list[float] = []

    for idx, (p, z_top, z_bot, poly, isl_polys, isl_z_tops) in enumerate(setup_pockets):
        deeper_polys = [
            other_poly
            for o_idx, (_, _, o_bot, other_poly, _, _) in enumerate(setup_pockets)
            if o_idx != idx and o_bot < z_bot - 0.1
        ]
        filtered_islands: list[Polygon] = []
        filtered_isl_z_tops: list[float] = []
        for isl, zt in zip(isl_polys, isl_z_tops):
            if not any(isl.intersection(dp).area > 0.75 * isl.area for dp in deeper_polys):
                filtered_islands.append(isl)
                filtered_isl_z_tops.append(zt)

        # If this pocket sits inside a shallower pocket, start from that shallower pocket's z_bottom
        eff_z_top = z_top
        for s_idx, (_, _, s_bot, s_poly, _, _) in enumerate(setup_pockets):
            if s_idx != idx and s_bot > z_bot + 0.1 and s_poly.buffer(0.1).contains(poly):
                eff_z_top = min(eff_z_top, s_bot)

        p_info = _emit_pocket_operation(
            prog,
            pocket=p,
            z_start=eff_z_top,
            z_bottom=z_bot,
            pocket_poly=poly,
            islands=filtered_islands,
            island_z_tops=filtered_isl_z_tops,
            endmills=endmills,
            material=material,
            decision=decision,
            repair_params=repair_params,
            ball_mills=ball_mills,
            chamfer_mills=chamfer_mills,
            drex_req_id=drex_req_id,
            p_tight_tol=p_tight_tol,
            p_surface_ra=p_surface_ra,
        )
        pocket_spring_emitted = pocket_spring_emitted or bool(p_info["spring_pass_emitted"])
        pocket_skim_emitted = pocket_skim_emitted or bool(p_info["floor_skim_emitted"])
        if p_info["floor_skim_emitted"] and p.pocket_id:
            pocket_skim_ids.append(p.pocket_id)
        if p_info["floor_stepover_mm"] is not None:
            pocket_floor_stepovers.append(float(p_info["floor_stepover_mm"]))

    # Outer profile contouring + 3D waterline finishing + automatic chamfer/edge-break on OP10_TOP
    profile_spring_emitted = False
    if include_outer_profile and is_top:
        part_outline = _extract_part_xy_outline(body, dx, dy, flip_x=False)
        profile_spring_emitted = _emit_outer_profile_operation(
            prog,
            part_outline=part_outline,
            stock_bbox=stock_bbox,
            dz=dz,
            endmills=endmills,
            material=material,
            decision=decision,
            repair_params=repair_params,
            drex_req_id=drex_req_id,
            p_tight_tol=p_tight_tol,
        )
        # 3D ball-nose waterline finishing when sloped surfaces or large fillets (>= 3.0mm) exist
        _emit_3d_waterline_finishing(
            prog,
            body=body,
            part_outline=part_outline,
            stock_bbox=stock_bbox,
            dx=dx,
            dy=dy,
            dz=dz,
            ball_mills=ball_mills,
            material=material,
            decision=decision,
            repair_params=repair_params,
        )
        if chamfer_mills:
            if body.top_chamfer_mm and float(body.top_chamfer_mm) > 0.05:
                _emit_outer_chamfer_operation(
                    prog,
                    part_outline=part_outline,
                    stock_bbox=stock_bbox,
                    top_chamfer_mm=float(body.top_chamfer_mm),
                    chamfer_tool=chamfer_mills[0],
                    material=material,
                    repair_params=repair_params,
                    is_edge_break=False,
                )
            elif _should_auto_outer_edge_break(body, part_outline, dz):
                _emit_outer_chamfer_operation(
                    prog,
                    part_outline=part_outline,
                    stock_bbox=stock_bbox,
                    top_chamfer_mm=0.20,
                    chamfer_tool=chamfer_mills[0],
                    material=material,
                    repair_params=repair_params,
                    is_edge_break=True,
                )

    # Machine narrow open clamping slits accessible from this face (e.g. SK08 1.0mm, 6435K12 0.71mm)
    _detect_and_emit_open_slits(
        prog,
        body=body,
        dx_canon=dx_c,
        dy_canon=dy_c,
        dz_canon=dz_c,
        orientation_axis=axis_norm,
        dz_setup=dz,
        keepout_max_z=keepout_max_z,
        endmills=endmills,
        material=material,
        repair_params=repair_params,
        machined_slit_keys=done_slits,
    )

    # Filter & transform holes for this setup (plus internal modeled threads from body.threaded_holes!)
    setup_holes: list[tuple[HoleFeature, float, float, float, float]] = []
    for h_idx, h in enumerate(body.holes):
        if h_idx in done_holes:
            continue
        acc = h.accessible_from or []
        if acc:
            if is_top:
                belongs = "+Z" in acc
            elif is_bottom:
                belongs = "-Z" in acc and "+Z" not in acc
            else:
                belongs = axis_norm in acc
        else:
            # Fallback when ray accessibility list is empty: align by hole axis vector
            belongs = _axis_matches_vector(h.axis_direction, axis_norm)
        if not belongs:
            continue
        done_holes.add(h_idx)

        if is_top:
            hx = float(h.center[0])
            hy = float(h.center[1])
            z_top = float(h.z_top) if h.z_top is not None else 0.0
            z_bot = round(-dz - 0.3, 3) if h.is_through else round(max(-dz - 0.3, z_top - abs(h.depth_mm)), 3)
        elif is_bottom:
            hx = float(h.center[0])
            hy = float(-h.center[1])
            z_top_raw = h.z_bottom if h.z_bottom is not None else -dz_c
            z_top = round(-dz_c - z_top_raw, 3)
            z_bot = round(-dz - 0.3, 3) if h.is_through else round(z_top - abs(h.depth_mm), 3)
        else:
            hx, hy, hz_mid = _transform_point_to_setup(h.center, dx_c, dy_c, dz_c, axis_norm)
            hx, hy = round(hx, 3), round(hy, 3)
            z_top = round(min(0.0, hz_mid + 0.5 * abs(h.depth_mm)), 3)
            z_bot = round(hz_mid - 0.5 * abs(h.depth_mm) - (0.3 if h.is_through else 0.0), 3)
            z_bot = max(-dz - 0.3, z_bot)

        z_bot = max(keepout_max_z + 0.5, z_bot)
        setup_holes.append((h, hx, hy, z_top, z_bot))

    # Merge internal 3D modeled threads (`body.threaded_holes` from thread_detector.py, e.g. #4-40 UNC)
    for th_idx, th in enumerate(body.threaded_holes or []):
        if th_idx in done_threads or not th.is_internal:
            continue
        th_acc = th.accessible_from or []
        if th_acc:
            belongs_th = axis_norm in th_acc
        else:
            belongs_th = _axis_matches_vector(th.axis_direction, axis_norm)
        if not belongs_th:
            continue
        done_threads.add(th_idx)

        tx, ty, tz_mid = _transform_point_to_setup(th.center, dx_c, dy_c, dz_c, axis_norm)
        tx, ty = round(tx, 3), round(ty, 3)
        th_callout = th.standard_guess or f"M{th.major_diameter_mm:g}x{th.pitch_mm:g}"
        # Check if coaxial with an already-queued hole in this setup (avoid double drilling)
        matched_idx: int | None = None
        for idx_s, (sh, sx_h, sy_h, sz_t, sz_b) in enumerate(setup_holes):
            if math.hypot(tx - sx_h, ty - sy_h) <= max(1.0, 0.5 * th.major_diameter_mm) and sh.counterbore_diameter_mm is None:
                matched_idx = idx_s
                break
        if matched_idx is not None:
            sh, sx_h, sy_h, sz_t, sz_b = setup_holes[matched_idx]
            patched = sh.model_copy(update={"thread_callout": sh.thread_callout or th_callout})
            setup_holes[matched_idx] = (patched, sx_h, sy_h, sz_t, sz_b)
        else:
            z_t_th = round(min(0.0, tz_mid + 0.5 * abs(th.depth_mm)), 3)
            z_b_th = round(max(keepout_max_z + 0.5, tz_mid - 0.5 * abs(th.depth_mm) - (0.3 if th.is_through else 0.0)), 3)
            synth = HoleFeature(
                hole_id=th.thread_id or f"threaded_{th_idx + 1}",
                center=th.center,
                axis_direction=th.axis_direction,
                diameter_mm=round(float(th.minor_diameter_mm or max(1.0, th.major_diameter_mm - th.pitch_mm)), 3),
                depth_mm=float(th.depth_mm),
                is_through=bool(th.is_through),
                hole_type="threaded",
                thread_callout=th_callout,
                z_top=z_t_th,
                z_bottom=z_b_th,
                accessible_from=list(th.accessible_from or [axis_norm]),
            )
            setup_holes.append((synth, tx, ty, z_t_th, z_b_th))

    hole_info = _emit_drilling_and_counterboring(
        prog,
        holes=setup_holes,
        dz=dz,
        spot_drill=spot_drill,
        drills=drills,
        endmills=endmills,
        tap_or_thread_mill=thread_mill,
        material=material,
        decision=decision,
        repair_params=repair_params,
        thread_mills=thread_mills,
        reamers=reamers,
        drex_req_id=drex_req_id,
        p_thread_tap=p_thread_tap,
        p_tight_tol=p_tight_tol,
    )

    cam_mutations: list[dict[str, Any]] = []
    if decision.tight_tolerance_active and (
        pocket_spring_emitted or profile_spring_emitted or hole_info["precision_bored_count"] > 0 or (include_facing and not is_side)
    ):
        tol_val = decision.tightest_tolerance_mm or 0.015
        bore_note = (
            f", precision_bore={hole_info['precision_bored_count']}x ({hole_info['precision_bore_method']})"
            if hole_info["precision_bored_count"] > 0
            else ""
        )
        cam_mutations.append(
            {
                "rule": "tight_tolerance_callout",
                "callout": f"±{tol_val:.3f}mm",
                "drex_request_id": drex_req_id,
                "probability": round(p_tight_tol, 6),
                "setup_id": setup_id,
                "action": (
                    f"stock_to_leave=0.15mm, finish_pass+spring_pass, "
                    f"deflection_limit={TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM:.3f}mm{bore_note}"
                ),
                "gcode_marker": "SPRING PASS" if (pocket_spring_emitted or profile_spring_emitted or hole_info["precision_bored_count"] > 0) else "TOP FACING FINISH PASS",
            }
        )

    if decision.surface_roughness_active and (facing_skim_emitted or pocket_skim_emitted):
        ra_val = decision.surface_finish_ra_um or 0.8
        step_note = (
            f", pocket_floor_stepover={min(pocket_floor_stepovers):.2f}mm (<=0.15D)"
            if pocket_floor_stepovers
            else ""
        )
        cam_mutations.append(
            {
                "rule": "surface_roughness_callout",
                "callout": f"Ra {ra_val:.1f} µm",
                "drex_request_id": drex_req_id,
                "probability": round(p_surface_ra, 6),
                "setup_id": setup_id,
                "action": f"floor_skim_doc=0.10mm{step_note}",
                "gcode_marker": "FINISH FLOOR SKIM Ra 0.8" if pocket_skim_emitted else "TOP FACING FINISH SKIM Ra 0.8",
            }
        )

    if decision.feature_binding is not None and decision.feature_binding.any_bound:
        # What this setup actually did for the features the drawing names; the verifier checks it per feature.
        cam_mutations.append(
            {
                "rule": "per_feature_callouts",
                "drex_request_id": drex_req_id,
                "probability": round(float(decision.feature_binding.confidence), 6),
                "setup_id": setup_id,
                "precision_hole_ids": list(hole_info["precision_hole_ids"]),
                "tapped_hole_ids": list(hole_info["tapped_hole_ids"]),
                "ra_top_skim": bool(facing_skim_emitted and not is_bottom and _ra_on_top_or_bottom(decision, is_bottom=False)),
                "ra_bottom_skim": bool(facing_skim_emitted and is_bottom and _ra_on_top_or_bottom(decision, is_bottom=True)),
                "ra_pocket_ids": list(pocket_skim_ids),
            }
        )

    if (decision.thread_tap_active or bool(body.threaded_holes)) and hole_info["tapped_count"] > 0:
        cam_mutations.append(
            {
                "rule": "thread_tap_callout",
                "callout": ", ".join(hole_info["thread_labels"]),
                "drex_request_id": drex_req_id,
                "probability": round(p_thread_tap, 6),
                "setup_id": setup_id,
                "action": (
                    f"tap_drill_D{'/'.join(f'{d:.1f}' for d in hole_info['tap_drills_mm'])}mm + "
                    f"G03_helical_thread_mill ({hole_info['tapped_count']}x)"
                ),
                "gcode_marker": "OP: HELICAL THREAD MILL FINISH",
            }
        )

    raw_gcode = prog.finish_program()
    gcode_text = repost_gcode(
        raw_gcode,
        dialect=dialect,
        program_number=program_number,
        wcs=work_offset,
        is_lathe=False,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(body.name)
    nc_path = output_dir / f"{stem}_{setup_id}.nc"
    nc_path.write_text(gcode_text, encoding="utf-8")

    return SetupProgram(
        setup_id=setup_id,
        process=ProcessType.MILL_3_AXIS.value,
        work_offset=work_offset,
        wcs=work_offset,
        orientation_axis=axis_norm,
        plane_mode="G17",
        post_processor=dialect,
        jaw_orientation=str(axis_meta["jaw"]),
        setup_rotation_euler_deg=tuple(axis_meta["euler"]),
        nc_path=str(nc_path),
        gcode_text=gcode_text,
        tools_used=list(prog.tools_used.values()),
        moves=prog.moves,
        estimated_cycle_time_sec=round(prog.total_time_sec, 2),
        tool_change_count=prog.tool_change_count,
        stock_bbox=stock_bbox,
        part_bbox=part_bbox,
        fixture_keepout_max_z=round(keepout_max_z, 3),
        cam_mutations=cam_mutations,
    )


def _parse_setup_axis_token(token: str) -> str | None:
    t = (token or "").strip().upper()
    if t in _SETUP_AXIS_META:
        return t
    if "BOTTOM" in t or t.endswith("_NZ") or "-Z" in t:
        return "-Z"
    if "TOP" in t or t.endswith("_PZ") or "+Z" in t:
        return "+Z"
    if "SIDE_PX" in t or "+X" in t or t.endswith("_PX"):
        return "+X"
    if "SIDE_NX" in t or "-X" in t or t.endswith("_NX"):
        return "-X"
    if "SIDE_PY" in t or "+Y" in t or t.endswith("_PY"):
        return "+Y"
    if "SIDE_NY" in t or "-Y" in t or t.endswith("_NY"):
        return "-Y"
    return None


def _resolve_mill_setup_orientations(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    max_setups: int = 4,
) -> list[str]:
    """Determine minimal ordered list of orthogonal setup axes (+Z/-Z/+X/-X/+Y/-Y, up to 4)."""
    axes: list[str] = ["+Z"]

    def _add(ax: str | None) -> None:
        if ax and ax in _SETUP_AXIS_META and ax not in axes and len(axes) < max_setups:
            axes.append(ax)

    # 1. Explicit orientations requested by decision.setups and body.recommended_setup_orientations
    for tok in (decision.setups or []):
        _add(_parse_setup_axis_token(tok))
    for tok in (body.recommended_setup_orientations or []):
        _add(_parse_setup_axis_token(tok))

    # 2. Cover any uncovered accessible holes, internal threaded holes, or pockets
    feature_acc_lists: list[list[str]] = []
    for h in body.holes:
        acc = [a for a in (h.accessible_from or []) if a in _SETUP_AXIS_META]
        if acc:
            feature_acc_lists.append(acc)
    for th in (body.threaded_holes or []):
        if th.is_internal:
            acc = [a for a in (th.accessible_from or []) if a in _SETUP_AXIS_META]
            if acc:
                feature_acc_lists.append(acc)
    for p in body.pockets:
        acc = [a for a in (p.accessible_from or []) if a in _SETUP_AXIS_META]
        if acc:
            feature_acc_lists.append(acc)

    # Greedy set-cover for remaining uncovered features (preferring canonical order -Z, +X, -X, +Y, -Y)
    pref_order = ("-Z", "+X", "-X", "+Y", "-Y")
    while len(axes) < max_setups:
        uncovered = [acc for acc in feature_acc_lists if not any(a in axes for a in acc)]
        if not uncovered:
            break
        best_ax = max(
            (a for a in pref_order if a not in axes),
            key=lambda a: (sum(1 for acc in uncovered if a in acc), -pref_order.index(a)),
            default=None,
        )
        if best_ax is None or sum(1 for acc in uncovered if best_ax in acc) == 0:
            break
        _add(best_ax)

    # 3. Preserve legacy 2-setup OP20_BOTTOM trigger when multi-setup requested with no side faces
    if len(axes) == 1 and (body.requires_multi_setup or decision.setup_count >= 2):
        _add("-Z")

    return axes


def compile_3axis_mill(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: str | Path,
    repair_params: dict[str, Any] | None = None,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> list[SetupProgram]:
    """Compile 3-axis CNC milling setups (OP10..OP40 across +Z/-Z/+X/-X/+Y/-Y) in requested dialect."""
    out_path = Path(output_dir)
    dialect = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR).name
    tools = load_tool_library()
    material = resolve_material_spec(decision.material_id)

    orientations = _resolve_mill_setup_orientations(body, decision, max_setups=4)

    wcs_pool = ["G54", "G55", "G56", "G57", "G58", "G59"]
    used_wcs: set[str] = set()
    used_setup_ids: set[str] = set()
    machined_hole_ids: set[int] = set()
    machined_thread_ids: set[int] = set()
    machined_pocket_ids: set[int] = set()
    machined_slit_keys: set[tuple[int, int]] = set()

    setups: list[SetupProgram] = []
    for idx, axis in enumerate(orientations):
        meta = _SETUP_AXIS_META[axis]
        setup_id = str(meta["setup_id"])
        if setup_id in used_setup_ids:
            setup_id = f"OP{(idx + 1) * 10}_{axis.replace('+', 'P').replace('-', 'N')}"
        used_setup_ids.add(setup_id)

        wcs = str(meta["wcs"])
        if wcs in used_wcs:
            wcs = next((w for w in wcs_pool if w not in used_wcs), "G59")
        used_wcs.add(wcs)

        is_top = axis == "+Z"
        is_bottom = axis == "-Z"
        setup = _compile_single_setup(
            body=body,
            decision=decision,
            material=material,
            tools=tools,
            output_dir=out_path,
            setup_id=setup_id,
            orientation_axis=axis,
            work_offset=wcs,
            program_number=1001 + idx,
            include_facing=(is_top or is_bottom),
            include_outer_profile=is_top,
            repair_params=repair_params,
            post_processor=dialect,
            machined_hole_ids=machined_hole_ids,
            machined_thread_ids=machined_thread_ids,
            machined_pocket_ids=machined_pocket_ids,
            machined_slit_keys=machined_slit_keys,
        )
        if len(setups) >= 1 and len(setup.tools_used) == 0:
            try:
                Path(setup.nc_path).unlink(missing_ok=True)
            except OSError:
                pass
            continue
        setups.append(setup)

    return setups
