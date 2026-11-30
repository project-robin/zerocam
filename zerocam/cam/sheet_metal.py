"""Deterministic sheet-metal 2D DXF + fiber-laser NC compiler (lead-ins, kerf offset, inner-first)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import ezdxf
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from zerocam.cam import (
    load_tool_library,
    lookup_tool_speed_and_chipload,
    resolve_material_spec,
    sanitize_filename,
)
from zerocam.cam.posts import get_post_processor, repost_gcode
from zerocam.config import DEFAULT_POST_PROCESSOR, MACHINE_RAPID_MM_MIN, MACHINE_TOOL_CHANGE_SEC
from zerocam.models import (
    BodyFeatures,
    BoundingBox,
    HoleFeature,
    MaterialSpec,
    PartPolicyDecision,
    ProcessType,
    SetupProgram,
    ToolSpec,
    ToolpathMove,
)

LASER_KERF_WIDTH_MM = 0.20


def _sanitize_comment(text: str) -> str:
    """Replace parentheses inside G-code comment bodies so RS-274NGC has zero nested parens."""
    return (text or "").replace("(", "[").replace(")", "]").strip()


def _clean_polygon(pts: list[tuple[float, float]]) -> Polygon | None:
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


def _close_ring(coords: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(coords) >= 2 and math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) > 1e-4:
        return list(coords) + [coords[0]]
    return list(coords)


def _select_pierce_point(
    poly: Polygon,
    inward: bool,
    dist: float = 2.0,
) -> tuple[float, float, tuple[float, float], int]:
    """Return (pierce_x, pierce_y, contour_start_xy, edge_idx) using longest non-crossing edge."""
    coords = list(poly.exterior.coords)
    n_edges = max(1, len(coords) - 1)
    edge_indices = sorted(
        range(n_edges),
        key=lambda k: math.hypot(coords[k + 1][0] - coords[k][0], coords[k + 1][1] - coords[k][1]),
        reverse=True,
    )

    for edge_idx in edge_indices:
        p0 = coords[edge_idx]
        p1 = coords[edge_idx + 1]
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-5:
            continue
        n1 = (-dy / seg_len, dx / seg_len)
        n2 = (dy / seg_len, -dx / seg_len)

        for nx, ny in (n1, n2):
            cand = Point(mx + nx * dist, my + ny * dist)
            lead_seg = LineString([(cand.x, cand.y), (mx, my)])
            if inward:
                if poly.contains(cand) and not lead_seg.crosses(poly.exterior):
                    return float(cand.x), float(cand.y), (float(mx), float(my)), edge_idx
            else:
                if not poly.contains(cand) and not lead_seg.crosses(poly.exterior):
                    return float(cand.x), float(cand.y), (float(mx), float(my)), edge_idx

    # Fallback along longest edge
    edge_idx = edge_indices[0]
    p0 = coords[edge_idx]
    p1 = coords[(edge_idx + 1) % len(coords)]
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1])
    if inward:
        c = poly.representative_point()
        return float(c.x), float(c.y), (float(mx), float(my)), edge_idx
    minx, miny, maxx, maxy = poly.bounds
    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    vx, vy = mx - cx, my - cy
    vn = math.hypot(vx, vy) or 1.0
    return float(mx + (vx / vn) * dist), float(my + (vy / vn) * dist), (float(mx), float(my)), edge_idx


class _LaserProgramBuilder:
    """Synchronized laser cutting G-code writer and ToolpathMove recorder."""

    def __init__(self, program_number: int, title_comment: str, laser_tool: ToolSpec, cut_feed: float) -> None:
        self.lines: list[str] = []
        self.moves: list[ToolpathMove] = []
        self.laser_tool = laser_tool
        self.cut_feed = cut_feed

        self.cx: float = 0.0
        self.cy: float = 0.0
        self.cz: float = 15.0
        self.beam_on: bool = False
        self.total_time_sec: float = MACHINE_TOOL_CHANGE_SEC

        clean_name = _sanitize_comment(laser_tool.name)
        self._emit_raw("%")
        self._emit_raw(f"O{program_number:04d} ({_sanitize_comment(title_comment)})")
        self._emit_raw("G90 G21 G17 G54")
        self._emit_raw(f"(TOOL: T{laser_tool.tool_number} KERF={LASER_KERF_WIDTH_MM:.2f}mm {clean_name})")
        ln = self._emit_raw(f"T{laser_tool.tool_number} M06")
        self.moves.append(
            ToolpathMove(
                move_type="tool_change",
                g_code="M06",
                tool_id=laser_tool.tool_id,
                tool_number=laser_tool.tool_number,
                tool_diameter_mm=laser_tool.diameter_mm,
                operation="laser_init",
                line_number=ln,
                comment=clean_name,
            )
        )

    def _emit_raw(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def comment(self, text: str) -> None:
        self._emit_raw(f"({_sanitize_comment(text)})")

    def rapid_to(self, x: float | None = None, y: float | None = None, z: float | None = None, operation: str = "rapid") -> None:
        nx = float(x) if x is not None else self.cx
        ny = float(y) if y is not None else self.cy
        nz = float(z) if z is not None else self.cz
        dist = math.sqrt((nx - self.cx) ** 2 + (ny - self.cy) ** 2 + (nz - self.cz) ** 2)
        if dist < 1e-5:
            return
        self.total_time_sec += dist / (MACHINE_RAPID_MM_MIN / 60.0)
        words = ["G00"]
        if x is not None:
            words.append(f"X{nx:.3f}")
        if y is not None:
            words.append(f"Y{ny:.3f}")
        if z is not None:
            words.append(f"Z{nz:.3f}")
        ln = self._emit_raw(" ".join(words))
        self.cx, self.cy, self.cz = nx, ny, nz
        self.moves.append(
            ToolpathMove(
                move_type="rapid",
                g_code="G00",
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                tool_id=self.laser_tool.tool_id,
                tool_number=self.laser_tool.tool_number,
                tool_diameter_mm=self.laser_tool.diameter_mm,
                operation=operation,
                line_number=ln,
            )
        )

    def pierce_on(self, operation: str) -> None:
        self.rapid_to(z=0.5, operation=f"{operation}_standoff")
        self._emit_raw("M03 (BEAM ON / PIERCE)")
        self._emit_raw("G04 P0.15")
        self.total_time_sec += 0.15
        self.beam_on = True

    def beam_off_retract(self, operation: str) -> None:
        if self.beam_on:
            self._emit_raw("M05 (BEAM OFF)")
            self.beam_on = False
        self.rapid_to(z=15.0, operation=f"{operation}_retract")

    def cut_linear(self, x: float, y: float, operation: str) -> None:
        nx, ny = float(x), float(y)
        dist = math.hypot(nx - self.cx, ny - self.cy)
        if dist < 1e-4:
            return
        self.total_time_sec += dist / max(1.0, self.cut_feed / 60.0)
        ln = self._emit_raw(f"G01 X{nx:.3f} Y{ny:.3f} F{self.cut_feed:.1f}")
        self.cx, self.cy = nx, ny
        self.moves.append(
            ToolpathMove(
                move_type="linear",
                g_code="G01",
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                feed_mm_min=round(self.cut_feed, 1),
                tool_id=self.laser_tool.tool_id,
                tool_number=self.laser_tool.tool_number,
                tool_diameter_mm=self.laser_tool.diameter_mm,
                operation=operation,
                line_number=ln,
            )
        )

    def cut_arc(self, x: float, y: float, i_off: float, j_off: float, operation: str, clockwise: bool = False) -> None:
        nx, ny = float(x), float(y)
        cx_arc = self.cx + float(i_off)
        cy_arc = self.cy + float(j_off)
        r = math.hypot(i_off, j_off)
        a0 = math.atan2(self.cy - cy_arc, self.cx - cx_arc)
        a1 = math.atan2(ny - cy_arc, nx - cx_arc)
        delta = (a0 - a1) % (2.0 * math.pi) if clockwise else (a1 - a0) % (2.0 * math.pi)
        if delta < 1e-6:
            delta = 2.0 * math.pi
        arc_len = r * delta
        self.total_time_sec += arc_len / max(1.0, self.cut_feed / 60.0)
        gcode = "G02" if clockwise else "G03"
        ln = self._emit_raw(
            f"{gcode} X{nx:.3f} Y{ny:.3f} I{i_off:.3f} J{j_off:.3f} F{self.cut_feed:.1f}"
        )
        self.cx, self.cy = nx, ny
        self.moves.append(
            ToolpathMove(
                move_type="arc_cw" if clockwise else "arc_ccw",
                g_code=gcode,
                x=round(self.cx, 3),
                y=round(self.cy, 3),
                z=round(self.cz, 3),
                i=round(i_off, 3),
                j=round(j_off, 3),
                feed_mm_min=round(self.cut_feed, 1),
                tool_id=self.laser_tool.tool_id,
                tool_number=self.laser_tool.tool_number,
                tool_diameter_mm=self.laser_tool.diameter_mm,
                operation=operation,
                line_number=ln,
            )
        )

    def finish_program(self) -> str:
        self.beam_off_retract("program_end")
        self._emit_raw("M30")
        self._emit_raw("%")
        return "\n".join(self.lines) + "\n"


def _ordered_contour_path(
    kerf_poly: Polygon,
    start_xy: tuple[float, float],
    edge_idx: int,
) -> list[tuple[float, float]]:
    ring = _close_ring(list(kerf_poly.exterior.coords))
    pts = ring[:-1]
    if not pts:
        return []
    idx = max(0, min(edge_idx, len(pts) - 1))
    return [start_xy] + pts[idx + 1 :] + pts[: idx + 1] + [start_xy]


def compile_sheet_metal(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: str | Path,
    repair_params: dict[str, Any] | None = None,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> tuple[list[SetupProgram], str]:
    """Generate 2D DXF (OUTER_CONTOUR, INNER_CUTOUTS, HOLES) + kerf-compensated laser NC."""
    dialect = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR).name
    rp = repair_params or {}
    feed_scale = float(rp.get("feed_scale", 1.0))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(body.name)

    tools = load_tool_library()
    laser_tool = next((t for t in tools if t.tool_type == "laser"), tools[-1])
    material: MaterialSpec = resolve_material_spec(decision.material_id)

    sm = body.sheet_metal
    bbox = body.mcs_bbox or body.bbox
    thickness = float(sm.thickness_mm or min(bbox.dx, bbox.dy, bbox.dz))

    # Extract outer contour polygon (prefer sheet_metal.outer_contour_2d or body.outer_contour_2d)
    raw_outer = list(sm.outer_contour_2d) if sm.outer_contour_2d else list(body.outer_contour_2d)
    outer_poly = _clean_polygon(raw_outer)
    if outer_poly is None:
        dims = sorted([bbox.dx, bbox.dy, bbox.dz], reverse=True)
        outer_poly = box(-dims[0] / 2.0, -dims[1] / 2.0, dims[0] / 2.0, dims[1] / 2.0)

    # Extract hole circles (from sheet_metal.hole_cutouts or body.holes)
    holes_src: list[HoleFeature] = list(sm.hole_cutouts) if sm.hole_cutouts else list(body.holes)
    holes: list[tuple[float, float, float]] = [
        (float(h.center[0]), float(h.center[1]), float(h.diameter_mm))
        for h in holes_src
        if h.diameter_mm > 0.2
    ]

    # Extract non-circular inner cutouts (deduplicating any circular cutout that matches a hole)
    cutout_polys: list[Polygon] = []
    for raw_cut in sm.inner_cutouts_2d:
        c_poly = _clean_polygon(list(raw_cut))
        if c_poly is None:
            continue
        cent = c_poly.centroid
        is_dup_hole = any(
            math.hypot(cent.x - hx, cent.y - hy) < 1.0
            and abs(math.sqrt(4.0 * c_poly.area / math.pi) - hd) < 0.8
            for hx, hy, hd in holes
        )
        if not is_dup_hole:
            cutout_polys.append(c_poly)

    # 1. Emit 2D CAD DXF via ezdxf
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    doc.layers.add("OUTER_CONTOUR", color=3)
    doc.layers.add("INNER_CUTOUTS", color=4)
    doc.layers.add("HOLES", color=1)

    outer_coords = list(outer_poly.exterior.coords)[:-1]
    msp.add_lwpolyline(outer_coords, close=True, dxfattribs={"layer": "OUTER_CONTOUR"})

    for c_poly in cutout_polys:
        c_coords = list(c_poly.exterior.coords)[:-1]
        msp.add_lwpolyline(c_coords, close=True, dxfattribs={"layer": "INNER_CUTOUTS"})

    for hx, hy, hd in holes:
        msp.add_circle((hx, hy), radius=hd / 2.0, dxfattribs={"layer": "HOLES"})

    dxf_path = out_path / f"{stem}.dxf"
    doc.saveas(str(dxf_path))

    # 2. Emit kerf-compensated laser cutting NC (HOLES -> INNER_CUTOUTS -> OUTER_CONTOUR)
    vc_m_min, _ = lookup_tool_speed_and_chipload(laser_tool, material)
    thickness_factor = max(0.35, min(1.5, 3.0 / max(0.8, thickness)))
    cut_feed = round(max(300.0, vc_m_min * 1000.0 * thickness_factor * feed_scale), 1)
    kerf_r = LASER_KERF_WIDTH_MM / 2.0

    prog = _LaserProgramBuilder(
        program_number=3001,
        title_comment=f"{body.name} | OP10_LASER | {material.material_id} T={thickness:.2f}mm",
        laser_tool=laser_tool,
        cut_feed=cut_feed,
    )

    # Step A: Cut inner HOLES first (inward kerf offset: r_comp = r - kerf_r)
    if holes:
        prog.comment(f"LAYER: HOLES [{len(holes)}x] - KERF INWARD -{kerf_r:.2f}mm")
    for idx, (hx, hy, hd) in enumerate(holes, start=1):
        r_comp = max(0.2, hd / 2.0 - kerf_r)
        lead_len = min(2.0, r_comp * 0.6)
        pierce_x = hx + max(0.0, r_comp - lead_len)
        pierce_y = hy
        prog.rapid_to(z=15.0, operation="hole_retract")
        prog.rapid_to(x=pierce_x, y=pierce_y, operation=f"hole_{idx}_pierce")
        prog.pierce_on(f"hole_{idx}")
        if abs(pierce_x - (hx + r_comp)) > 1e-4:
            prog.cut_linear(x=hx + r_comp, y=hy, operation=f"hole_{idx}_leadin")
        prog.cut_arc(hx - r_comp, hy, i_off=-r_comp, j_off=0.0, operation=f"hole_{idx}_cut", clockwise=False)
        prog.cut_arc(hx + r_comp, hy, i_off=r_comp, j_off=0.0, operation=f"hole_{idx}_cut", clockwise=False)
        prog.beam_off_retract(f"hole_{idx}")

    # Step B: Cut INNER_CUTOUTS second (inward kerf offset: poly.buffer(-kerf_r))
    if cutout_polys:
        prog.comment(f"LAYER: INNER_CUTOUTS [{len(cutout_polys)}x] - KERF INWARD -{kerf_r:.2f}mm")
    for idx, c_poly in enumerate(cutout_polys, start=1):
        kerfed = c_poly.buffer(-kerf_r, join_style=2)
        kerf_poly = kerfed if isinstance(kerfed, Polygon) and not kerfed.is_empty else c_poly
        px, py, start_xy, edge_idx = _select_pierce_point(kerf_poly, inward=True, dist=2.0)
        ordered = _ordered_contour_path(kerf_poly, start_xy, edge_idx)

        prog.rapid_to(z=15.0, operation=f"cutout_{idx}_retract")
        prog.rapid_to(x=px, y=py, operation=f"cutout_{idx}_pierce")
        prog.pierce_on(f"cutout_{idx}")
        for x, y in ordered:
            prog.cut_linear(x, y, operation=f"cutout_{idx}")
        prog.beam_off_retract(f"cutout_{idx}")

    # Step C: Cut OUTER_CONTOUR LAST (outward kerf offset: poly.buffer(+kerf_r))
    prog.comment(f"LAYER: OUTER_CONTOUR - KERF OUTWARD +{kerf_r:.2f}mm")
    kerfed_outer = outer_poly.buffer(kerf_r, join_style=2)
    outer_kerf_poly = kerfed_outer if isinstance(kerfed_outer, Polygon) and not kerfed_outer.is_empty else outer_poly
    px, py, start_xy, edge_idx = _select_pierce_point(outer_kerf_poly, inward=False, dist=3.0)
    ordered = _ordered_contour_path(outer_kerf_poly, start_xy, edge_idx)

    prog.rapid_to(z=15.0, operation="outer_retract")
    prog.rapid_to(x=px, y=py, operation="outer_pierce")
    prog.pierce_on("outer_contour")
    for x, y in ordered:
        prog.cut_linear(x, y, operation="outer_contour")
    prog.beam_off_retract("outer_contour")

    raw_gcode = prog.finish_program()
    gcode_text = repost_gcode(
        raw_gcode,
        dialect=dialect,
        program_number=3001,
        wcs="G54",
        is_lathe=False,
    )
    nc_path = out_path / f"{stem}_OP10_LASER.nc"
    nc_path.write_text(gcode_text, encoding="utf-8")

    o_bounds = outer_poly.bounds
    stock_bbox = BoundingBox(
        x_min=round(o_bounds[0] - 5.0, 3),
        x_max=round(o_bounds[2] + 5.0, 3),
        y_min=round(o_bounds[1] - 5.0, 3),
        y_max=round(o_bounds[3] + 5.0, 3),
        z_min=-thickness,
        z_max=0.0,
    )
    part_bbox = BoundingBox(
        x_min=round(o_bounds[0], 3),
        x_max=round(o_bounds[2], 3),
        y_min=round(o_bounds[1], 3),
        y_max=round(o_bounds[3], 3),
        z_min=-thickness,
        z_max=0.0,
    )

    setup = SetupProgram(
        setup_id="OP10_LASER",
        process=ProcessType.SHEET_METAL_LASER.value,
        work_offset="G54",
        wcs="G54",
        orientation_axis="+Z",
        plane_mode="G17",
        post_processor=dialect,
        jaw_orientation="Flat sheet on laser slat bed (+Z)",
        setup_rotation_euler_deg=(0.0, 0.0, 0.0),
        nc_path=str(nc_path),
        gcode_text=gcode_text,
        dxf_path=str(dxf_path),
        tools_used=[laser_tool],
        moves=prog.moves,
        estimated_cycle_time_sec=round(prog.total_time_sec, 2),
        tool_change_count=1,
        stock_bbox=stock_bbox,
        part_bbox=part_bbox,
    )
    return [setup], str(dxf_path)
