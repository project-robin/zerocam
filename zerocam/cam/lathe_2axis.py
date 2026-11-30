"""Deterministic 2-axis CNC lathe CAM & G18 XZ diameter-mode G-code compiler."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from zerocam.cam import (
    load_tool_library,
    lookup_tool_speed_and_chipload,
    resolve_material_spec,
    sanitize_filename,
)
from zerocam.cam.posts import get_post_processor, repost_gcode
from zerocam.config import (
    DEFAULT_POST_PROCESSOR,
    MACHINE_MAX_RPM,
    MACHINE_RAPID_MM_MIN,
    MACHINE_TOOL_CHANGE_SEC,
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


def _sanitize_comment(text: str) -> str:
    """Replace parentheses inside G-code comment bodies so RS-274NGC has zero nested parens."""
    return (text or "").replace("(", "[").replace(")", "]").strip()


def _extract_bore_info(
    body: BodyFeatures,
    length: float,
) -> tuple[float | None, float | None, bool]:
    """Return (bore_dia_mm, bore_depth_mm, is_through) for a central lathe bore."""
    candidate_holes = [h for h in body.holes if h.diameter_mm > 0.5]
    if candidate_holes:
        hole = max(candidate_holes, key=lambda h: h.diameter_mm)
        dia = float(hole.diameter_mm)
        depth = float(hole.depth_mm) if hole.depth_mm and hole.depth_mm > 0.1 else length
        is_through = bool(hole.is_through) or (depth >= length - 0.5)
        return dia, depth, is_through

    concave_cyls = [c for c in body.cylindrical_faces if c.is_concave and c.is_full_cylinder]
    if concave_cyls:
        cyl = max(concave_cyls, key=lambda c: c.diameter_mm or 2.0 * c.radius_mm)
        dia = float(cyl.diameter_mm or 2.0 * cyl.radius_mm)
        depth = float(cyl.height_mm) if cyl.height_mm and cyl.height_mm > 0.1 else length
        is_through = depth >= length - 0.5
        return dia, depth, is_through

    return None, None, False


def _extract_counterbore_info(
    body: BodyFeatures,
    bore_dia: float | None,
    length: float,
    nose_was_z_lo: bool,
) -> tuple[float | None, float | None, bool]:
    """Return (cbore_dia_mm, cbore_depth_mm, is_at_op20_end) for a stepped nose counterbore."""
    if bore_dia is None or bore_dia <= 0.5:
        return None, None, False

    bbox = body.mcs_bbox or body.bbox
    z_lo_box = float(bbox.z_min)
    z_hi_box = float(bbox.z_max)

    for hole in body.holes:
        cb_d = float(hole.counterbore_diameter_mm or 0.0)
        cb_depth = float(hole.counterbore_depth_mm or 0.0)
        if cb_d > bore_dia + 0.5 and cb_depth > 0.5:
            z_top = float(hole.z_top) if hole.z_top is not None else z_hi_box
            at_lo = abs(z_top - z_lo_box) < abs(z_top - z_hi_box)
            is_op20 = (not at_lo) if nose_was_z_lo else at_lo
            return cb_d, min(length - 0.5, cb_depth), is_op20

    concave_cyls = [
        c
        for c in body.cylindrical_faces
        if c.is_concave and c.is_full_cylinder and float(c.diameter_mm or 2.0 * c.radius_mm) > bore_dia + 0.5
    ]
    if concave_cyls:
        cyl = max(concave_cyls, key=lambda c: c.diameter_mm or 2.0 * c.radius_mm)
        cb_d = float(cyl.diameter_mm or 2.0 * cyl.radius_mm)
        cb_depth = float(cyl.height_mm or 0.0)
        if cb_depth > 0.5 and cb_depth < length - 1.0:
            z_mid = float(cyl.axis_origin[2])
            at_lo = abs(z_mid - z_lo_box) < abs(z_mid - z_hi_box)
            is_op20 = (not at_lo) if nose_was_z_lo else at_lo
            return cb_d, cb_depth, is_op20

    return None, None, False


def _monotonic_outer_envelope(deduped: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Track monotonic outer radial envelope from nose (Z=0) to chuck (Z=-length)."""
    if len(deduped) < 2:
        return deduped
    z0 = deduped[0][0]
    r0_max = max(r for z, r in deduped if abs(z - z0) < 0.05)
    envelope: list[tuple[float, float]] = []
    max_r_seen = r0_max
    for zv, rv in deduped:
        if abs(zv - z0) < 0.05 and rv < r0_max - 0.05:
            continue
        if rv < max_r_seen - 0.05:
            continue
        max_r_seen = max(max_r_seen, rv)
        envelope.append((zv, rv))
    return envelope if len(envelope) >= 2 else deduped


def _extract_raw_oriented_profile(
    body: BodyFeatures,
) -> tuple[float, float, list[tuple[float, float]], bool]:
    """Orient raw lathe profile so OP10 nose is at Z=0.0 and chuck is at Z=-length.

    Returns (total_length_mm, fallback_radius_mm, raw_deduped_pts, nose_was_z_lo).
    """
    bbox = body.mcs_bbox or body.bbox
    dims = sorted([bbox.dx, bbox.dy, bbox.dz])
    axis = body.rotational_axis

    if axis is not None:
        ax = [abs(float(v)) for v in axis]
        idx = ax.index(max(ax))
        length = [bbox.dx, bbox.dy, bbox.dz][idx]
        radial_dims = [d for i, d in enumerate([bbox.dx, bbox.dy, bbox.dz]) if i != idx]
        fallback_r = max(radial_dims) / 2.0
    else:
        length = dims[2]
        fallback_r = dims[1] / 2.0

    raw_pts = [(float(z), float(r)) for z, r in body.lathe_profile_radii_mm if r > 0.1]
    if len(raw_pts) < 2:
        return length, fallback_r, [], False

    z_lo = min(z for z, _ in raw_pts)
    z_hi = max(z for z, _ in raw_pts)
    span = max(1e-3, z_hi - z_lo)
    length = max(length, span)

    # Compare quarter-span mean radii so small 1mm end chamfers never flip shaft orientation
    lo_radii = [r for z, r in raw_pts if z <= z_lo + 0.25 * span]
    hi_radii = [r for z, r in raw_pts if z >= z_hi - 0.25 * span]
    mean_lo = sum(lo_radii) / len(lo_radii) if lo_radii else raw_pts[0][1]
    mean_hi = sum(hi_radii) / len(hi_radii) if hi_radii else raw_pts[-1][1]

    nose_was_z_lo = mean_lo < mean_hi - 0.1
    if nose_was_z_lo:
        # Smallest OD near z_lo -> map z_lo to 0.0, z_hi to -span
        oriented = [(round(-(z - z_lo), 4), round(r, 4)) for z, r in raw_pts]
    else:
        # Smallest OD near z_hi -> map z_hi to 0.0, z_lo to -span
        oriented = [(round(z - z_hi, 4), round(r, 4)) for z, r in raw_pts]

    # Sort from nose (Z=0.0) toward chuck (Z=-length), increasing radius at equal-Z shoulders
    oriented.sort(key=lambda pt: (-pt[0], pt[1]))

    deduped: list[tuple[float, float]] = []
    for zv, rv in oriented:
        if not deduped or abs(zv - deduped[-1][0]) > 1e-4 or abs(rv - deduped[-1][1]) > 1e-4:
            deduped.append((zv, rv))

    return length, fallback_r, deduped, nose_was_z_lo


def _extract_oriented_profile(
    body: BodyFeatures,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Orient raw lathe profile so nose (smallest OD) is at Z=0.0 and chuck (largest OD) is at Z=-length.

    Returns (total_length_mm, fallback_radius_mm, [(z_mm, r_mm), ...]).
    """
    length, fallback_r, deduped, _ = _extract_raw_oriented_profile(body)
    return length, fallback_r, _monotonic_outer_envelope(deduped)


def _steps_from_oriented_profile(
    oriented: list[tuple[float, float]],
    length: float,
) -> list[tuple[float, float, float]]:
    """Extract stepped cylindrical intervals [(z_start_0, z_end_neg, outer_radius_mm), ...] from oriented profile."""
    if len(oriented) < 2:
        return []

    # 1. Identify cylindrical plateaus (constant-radius spans >= 1.0mm long)
    plateaus: list[tuple[float, float, float]] = []
    i = 0
    n = len(oriented)
    while i < n - 1:
        z0, r0 = oriented[i]
        j = i + 1
        while j < n and abs(oriented[j][1] - r0) < 0.05:
            j += 1
        z_end = oriented[j - 1][0]
        if abs(z0 - z_end) >= 1.0:
            avg_r = sum(oriented[k][1] for k in range(i, j)) / (j - i)
            if plateaus and abs(plateaus[-1][2] - avg_r) < 0.05:
                plateaus[-1] = (plateaus[-1][0], z_end, plateaus[-1][2])
            else:
                plateaus.append((z0, z_end, round(avg_r, 3)))
        i = j if j > i + 1 else i + 1

    if plateaus:
        tail_max_r = max(r for _, r in oriented)
        if tail_max_r > plateaus[-1][2] + 0.05:
            tail_zs = [z for z, r in oriented if r >= tail_max_r - 0.05]
            plateaus.append((max(tail_zs), round(-length, 3), round(tail_max_r, 3)))
        steps: list[tuple[float, float, float]] = []
        prev_z = 0.0
        prev_r = plateaus[0][2]
        for idx, (pz_start, pz_end, pr) in enumerate(plateaus):
            eff_r = round(max(prev_r, pr), 3)
            if idx + 1 < len(plateaus):
                next_z_start, _, next_r = plateaus[idx + 1]
                if abs(pz_end - next_z_start) < 0.25:
                    z_bound = round(0.5 * (pz_end + next_z_start), 3)
                else:
                    thresh = eff_r + 0.35 * max(0.0, next_r - eff_r)
                    trans = [
                        z for z, r in oriented
                        if next_z_start - 0.05 <= z <= pz_end + 0.05 and r <= thresh
                    ]
                    z_bound = round(min(trans), 3) if trans else round(0.5 * (pz_end + next_z_start), 3)
            else:
                z_bound = round(-length, 3)

            if z_bound < prev_z - 0.05:
                if steps and abs(steps[-1][2] - eff_r) < 0.05:
                    steps[-1] = (steps[-1][0], z_bound, steps[-1][2])
                else:
                    steps.append((round(prev_z, 3), z_bound, eff_r))
                prev_z = z_bound
                prev_r = eff_r

        if steps:
            steps[0] = (0.0, steps[0][1], steps[0][2])
            steps[-1] = (steps[-1][0], round(-length, 3), steps[-1][2])
            return steps

    # Fallback if profile is pure taper/curve with no cylindrical plateaus >= 1.0mm
    intervals: list[tuple[float, float, float]] = []
    max_seen_r = 0.0
    for idx in range(len(oriented) - 1):
        z0, r0 = oriented[idx]
        z1, r1 = oriented[idx + 1]
        if abs(z0 - z1) > 0.2:
            max_seen_r = max(max_seen_r, r0, r1)
            intervals.append((round(z0, 3), round(z1, 3), round(max_seen_r, 3)))
    if intervals:
        merged: list[tuple[float, float, float]] = []
        for zs, ze, r in intervals:
            if merged and abs(merged[-1][2] - r) < 0.05 and abs(merged[-1][1] - zs) < 0.25:
                merged[-1] = (merged[-1][0], ze, r)
            else:
                merged.append((zs, ze, r))
        return merged

    return []


def _extract_lathe_steps(
    body: BodyFeatures,
) -> tuple[float, list[tuple[float, float, float]], float | None]:
    """Return (total_length_mm, [(z_start_0, z_end_neg, outer_radius_mm), ...], bore_dia_mm)."""
    length, fallback_r, oriented = _extract_oriented_profile(body)
    bore_dia, _, _ = _extract_bore_info(body, length)

    steps = _steps_from_oriented_profile(oriented, length)
    if steps:
        return length, steps, bore_dia

    convex = [c for c in body.cylindrical_faces if not c.is_concave and c.radius_mm > 0.5]
    if convex:
        convex_sorted = sorted(convex, key=lambda c: c.radius_mm)
        steps_cyl: list[tuple[float, float, float]] = []
        z_cur = 0.0
        for c in convex_sorted:
            h = max(1.0, float(c.height_mm or (length / len(convex_sorted))))
            steps_cyl.append((round(z_cur, 3), round(z_cur - h, 3), round(float(c.radius_mm), 3)))
            z_cur -= h
        length = max(length, abs(z_cur))
        return length, steps_cyl, bore_dia

    return length, [(0.0, round(-length, 3), round(fallback_r, 3))], bore_dia


def _calc_turning_rpm(vc_m_min: float, dia_mm: float, max_rpm: int) -> int:
    rpm = int(round((1000.0 * vc_m_min) / (math.pi * max(10.0, dia_mm))))
    return max(350, min(rpm, max_rpm))


class _LatheProgramBuilder:
    """Synchronized G18 XZ diameter-mode NC writer and ToolpathMove recorder."""

    def __init__(self, program_number: int, title_comment: str, bar_od: float) -> None:
        self.lines: list[str] = []
        self.moves: list[ToolpathMove] = []
        self.tools_used: dict[str, ToolSpec] = {}
        self.tool_change_count: int = 0
        self.bar_od = bar_od

        self.cx: float = bar_od + 20.0  # diameter mode X
        self.cz: float = 50.0
        self.active_tool: ToolSpec | None = None
        self.active_rpm: int = 0
        self.active_feed_rev: float = 0.0
        self.coolant_on: bool = False
        self.total_time_sec: float = 0.0

        self._emit_raw("%")
        self._emit_raw(f"O{program_number:04d} ({_sanitize_comment(title_comment)})")
        self._emit_raw("G18 G21 G90 G95")
        self._emit_raw("G54")

    def _emit_raw(self, text: str) -> int:
        self.lines.append(text)
        return len(self.lines)

    def comment(self, text: str) -> None:
        self._emit_raw(f"({_sanitize_comment(text)})")

    def tool_change(self, tool: ToolSpec, rpm: int, coolant: bool = True) -> None:
        if self.active_tool is not None and self.active_tool.tool_id == tool.tool_id:
            if rpm != self.active_rpm:
                self.active_rpm = int(rpm)
                self._emit_raw(f"S{self.active_rpm} M03")
            return

        if self.active_tool is not None:
            self.rapid(x=self.bar_od + 20.0, z=50.0, operation="tool_change_home")
        if self.coolant_on:
            self._emit_raw("M09")
            self.coolant_on = False

        self.tools_used[tool.tool_id] = tool
        self.tool_change_count += 1
        self.total_time_sec += MACHINE_TOOL_CHANGE_SEC
        self.active_tool = tool
        self.active_rpm = int(rpm)

        clean_name = _sanitize_comment(tool.name)
        self._emit_raw(
            f"(TOOL: T{tool.tool_number} D{tool.diameter_mm:.1f} FLUTES={tool.flute_count} "
            f"STICKOUT={tool.stickout_mm:.1f} {clean_name})"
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
                comment=clean_name,
            )
        )
        self._emit_raw(f"S{self.active_rpm} M03")
        if coolant:
            self._emit_raw("M08")
            self.coolant_on = True

    def rapid(self, x: float | None = None, z: float | None = None, operation: str = "rapid") -> None:
        nx = float(x) if x is not None else self.cx
        nz = float(z) if z is not None else self.cz
        if abs(nx - self.cx) < 1e-4 and abs(nz - self.cz) < 1e-4:
            return
        radial_dx = (nx - self.cx) / 2.0
        dist = math.hypot(radial_dx, nz - self.cz)
        self.total_time_sec += dist / (MACHINE_RAPID_MM_MIN / 60.0)
        words = ["G00"]
        if x is not None:
            words.append(f"X{nx:.3f}")
        if z is not None:
            words.append(f"Z{nz:.3f}")
        ln = self._emit_raw(" ".join(words))
        self.cx, self.cz = nx, nz
        self.moves.append(
            ToolpathMove(
                move_type="rapid",
                g_code="G00",
                x=round(self.cx, 3),
                y=0.0,
                z=round(self.cz, 3),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                line_number=ln,
            )
        )

    def feed_move(
        self,
        x: float | None = None,
        z: float | None = None,
        feed_mm_rev: float | None = None,
        operation: str = "turn",
        is_finishing: bool = False,
    ) -> None:
        nx = float(x) if x is not None else self.cx
        nz = float(z) if z is not None else self.cz
        if abs(nx - self.cx) < 1e-4 and abs(nz - self.cz) < 1e-4:
            return
        eff_f_rev = float(feed_mm_rev) if feed_mm_rev is not None else max(0.05, self.active_feed_rev)
        feed_mm_min = max(10.0, self.active_rpm * eff_f_rev)

        radial_dx = (nx - self.cx) / 2.0
        dist = math.hypot(radial_dx, nz - self.cz)
        self.total_time_sec += dist / (feed_mm_min / 60.0)

        words = ["G01"]
        if x is not None:
            words.append(f"X{nx:.3f}")
        if z is not None:
            words.append(f"Z{nz:.3f}")
        if feed_mm_rev is not None and abs(eff_f_rev - self.active_feed_rev) > 1e-4:
            words.append(f"F{eff_f_rev:.3f}")
        self.active_feed_rev = eff_f_rev

        ln = self._emit_raw(" ".join(words))
        self.cx, self.cz = nx, nz
        self.moves.append(
            ToolpathMove(
                move_type="linear",
                g_code="G01",
                x=round(self.cx, 3),
                y=0.0,
                z=round(self.cz, 3),
                feed_mm_min=round(feed_mm_min, 1),
                spindle_rpm=self.active_rpm,
                tool_id=self.active_tool.tool_id if self.active_tool else None,
                tool_number=self.active_tool.tool_number if self.active_tool else None,
                tool_diameter_mm=self.active_tool.diameter_mm if self.active_tool else None,
                operation=operation,
                is_finishing=is_finishing,
                line_number=ln,
            )
        )

    def peck_drill_bore(
        self,
        z_bottom: float,
        r_plane: float,
        peck_q: float,
        feed_mm_rev: float,
        operation: str = "bore_drill",
    ) -> None:
        self.rapid(x=0.0, z=r_plane, operation=f"{operation}_approach")
        eff_f_rev = float(feed_mm_rev)
        peck = max(0.5, float(peck_q)) if peck_q > 0.0 else abs(float(r_plane) - float(z_bottom)) + 1.0
        cur_depth = float(r_plane)
        prev_bottom = float(r_plane)
        z_bot = float(z_bottom)
        self.active_feed_rev = 0.0
        while cur_depth > z_bot + 1e-6:
            next_z = round(max(z_bot, cur_depth - peck), 3)
            if prev_bottom < r_plane - 1e-4:
                reentry_z = round(min(float(r_plane), prev_bottom + 0.5), 3)
                self.rapid(z=reentry_z, operation=operation)
            self.feed_move(z=next_z, feed_mm_rev=eff_f_rev, operation=operation)
            self.rapid(z=r_plane, operation=operation)
            prev_bottom = next_z
            cur_depth = next_z

    def finish_program(self) -> str:
        self.rapid(x=self.bar_od + 20.0, z=50.0, operation="program_end")
        if self.coolant_on:
            self._emit_raw("M09")
            self.coolant_on = False
        self._emit_raw("M05")
        self._emit_raw("M30")
        self._emit_raw("%")
        return "\n".join(self.lines) + "\n"


def _compute_rough_z_limit(
    r_pass: float,
    profile: list[tuple[float, float]],
    default_z_end: float,
    length: float,
) -> float:
    """Return safe negative Z stop for an OD roughing pass at radius `r_pass`, clearing chamfers/fillets."""
    if not profile:
        return default_z_end

    # Leave 0.15mm radial clearance below r_pass (=0.20mm finish allow) and 0.20mm axial clearance
    r_thresh = r_pass - 0.15
    for idx in range(len(profile) - 1):
        za, ra = profile[idx]
        zb, rb = profile[idx + 1]
        if ra > r_thresh:
            return min(0.0, round(za + 0.20, 3))
        if rb > r_thresh:
            if abs(zb - za) < 1e-4:
                return min(0.0, round(zb + 0.20, 3))
            frac = (r_thresh - ra) / max(1e-6, rb - ra)
            z_cross = za + frac * (zb - za)
            return min(0.0, round(z_cross + 0.20, 3))
    return default_z_end


def _emit_od_turning(
    prog: _LatheProgramBuilder,
    od_tool: ToolSpec,
    steps: list[tuple[float, float, float]],
    profile: list[tuple[float, float]],
    start_od: float,
    bar_od: float,
    length: float,
    max_r: float,
    vc: float,
    max_lathe_rpm: int,
    f_rough: float,
    f_finish: float,
    doc_radial: float,
    finish_z_stop: float | None = None,
) -> None:
    """Emit stepped OD roughing (chamfer/fillet-safe) and OD finishing profile passes."""
    prog.comment("OP: OD ROUGHING STEPPED PASSES")
    finish_dia_allow = 0.4
    current_od = start_od
    for _, z_end, step_r in reversed(steps):
        target_rough_od = 2.0 * step_r + finish_dia_allow
        if current_od <= target_rough_od + 0.05:
            continue
        default_z = z_end + 0.2 if z_end > -length + 0.1 else z_end

        pass_od = current_od
        while pass_od > target_rough_od + 1e-4:
            pass_od = max(target_rough_od, pass_od - 2.0 * doc_radial)
            z_shoulder = _compute_rough_z_limit(0.5 * pass_od, profile, default_z, length)
            if z_shoulder >= -0.2:
                continue
            pass_rpm = _calc_turning_rpm(vc, pass_od, max_lathe_rpm)
            prog.tool_change(od_tool, rpm=pass_rpm)
            prog.rapid(x=bar_od + 2.0, z=2.0, operation="od_rough_clear")
            prog.rapid(x=round(pass_od, 3), z=2.0, operation="od_rough_approach")
            prog.feed_move(z=round(z_shoulder, 3), feed_mm_rev=f_rough, operation="od_rough")
            prog.feed_move(
                x=round(pass_od + 1.5, 3),
                z=round(z_shoulder + 0.75, 3),
                feed_mm_rev=f_rough,
                operation="od_rough_chamfer_out",
            )
            prog.rapid(x=bar_od + 2.0, operation="od_rough_retract")
        current_od = target_rough_od

    prog.comment("OP: OD FINISHING PROFILE PASS")
    if len(profile) >= 2:
        finish_pts: list[tuple[float, float]] = []
        env_r = 0.0
        for zp, rp in profile:
            if zp < -length + 2.5 and rp < max_r - 0.05:
                continue
            if finish_z_stop is not None and zp < finish_z_stop - 0.05:
                continue
            env_r = max(env_r, rp)
            finish_pts.append((round(zp, 3), round(env_r, 3)))
        end_z = round(finish_z_stop, 3) if finish_z_stop is not None else round(-length, 3)
        if finish_pts and abs(finish_pts[-1][0] - end_z) > 0.05:
            finish_pts.append((end_z, round(max(env_r, finish_pts[-1][1]), 3)))
    else:
        finish_pts = []
        for z_start, z_end, step_r in steps:
            finish_pts.append((round(z_start, 3), round(step_r, 3)))
            finish_pts.append((round(z_end, 3), round(step_r, 3)))

    first_dia = round(2.0 * finish_pts[0][1], 3)
    prog.tool_change(od_tool, rpm=_calc_turning_rpm(vc, max(12.0, first_dia), max_lathe_rpm))
    prog.rapid(x=bar_od + 2.0, z=2.0, operation="od_finish_approach")
    prog.rapid(x=max(0.0, first_dia - 1.0), z=1.5, operation="od_finish_entry")
    prog.feed_move(x=max(0.0, first_dia - 1.0), z=0.0, feed_mm_rev=f_finish, operation="od_finish", is_finishing=True)
    for z_pt, r_pt in finish_pts:
        dia = round(2.0 * r_pt, 3)
        prog.tool_change(od_tool, rpm=_calc_turning_rpm(vc, max(12.0, dia), max_lathe_rpm))
        prog.feed_move(x=dia, z=z_pt, feed_mm_rev=f_finish, operation="od_finish", is_finishing=True)
    prog.feed_move(x=bar_od + 2.0, feed_mm_rev=f_finish, operation="od_finish_retract", is_finishing=True)
    prog.rapid(z=2.5, operation="od_finish_clear_z")


def _emit_id_boring_counterbore(
    prog: _LatheProgramBuilder,
    bore_tool: ToolSpec,
    material: MaterialSpec,
    pilot_dia: float,
    cbore_dia: float,
    cbore_depth: float,
    max_lathe_rpm: int,
    feed_scale: float,
    doc_scale: float,
) -> None:
    """Emit stepped internal boring bar rough + finish passes for a nose counterbore."""
    b_vc, b_fz = lookup_tool_speed_and_chipload(bore_tool, material)
    max_bore_rpm = min(int(bore_tool.max_rpm), max_lathe_rpm)
    f_bore_rough = round(max(0.04, b_fz * feed_scale), 3)
    f_bore_finish = round(max(0.03, b_fz * 0.55 * feed_scale), 3)
    doc_radial = max(0.25, min(float(bore_tool.max_doc_mm or 1.0), 0.8) * doc_scale)

    retract_x = round(max(0.0, pilot_dia - 1.5), 3)
    target_rough_id = cbore_dia - 0.4

    prog.comment(
        f"OP: ID BORE COUNTERBORE D{cbore_dia:.1f} x {cbore_depth:.1f}mm (PILOT D{pilot_dia:.1f})"
    )
    if target_rough_id > pilot_dia + 0.05:
        pass_id = pilot_dia
        while pass_id < target_rough_id - 1e-4:
            pass_id = min(target_rough_id, pass_id + 2.0 * doc_radial)
            prog.tool_change(bore_tool, rpm=_calc_turning_rpm(b_vc, pass_id, max_bore_rpm))
            prog.rapid(x=retract_x, z=2.0, operation="id_bore_approach")
            prog.rapid(x=round(pass_id, 3), z=2.0, operation="id_bore_position")
            prog.feed_move(
                z=round(-cbore_depth + 0.15, 3),
                feed_mm_rev=f_bore_rough,
                operation="id_bore_rough",
            )
            prog.feed_move(x=retract_x, feed_mm_rev=f_bore_rough, operation="id_bore_retract")
            prog.rapid(z=2.5, operation="id_bore_clear")

    # Finish pass to final counterbore diameter & depth
    prog.tool_change(bore_tool, rpm=_calc_turning_rpm(b_vc, cbore_dia, max_bore_rpm))
    prog.rapid(x=retract_x, z=2.0, operation="id_bore_finish_approach")
    prog.rapid(x=round(cbore_dia, 3), z=2.0, operation="id_bore_finish_position")
    prog.feed_move(
        z=round(-cbore_depth, 3),
        feed_mm_rev=f_bore_finish,
        operation="id_bore_finish",
        is_finishing=True,
    )
    prog.feed_move(
        x=round(max(0.0, pilot_dia - 1.0), 3),
        feed_mm_rev=f_bore_finish,
        operation="id_bore_floor_finish",
        is_finishing=True,
    )
    prog.rapid(z=3.0, operation="id_bore_clear")


def _needs_op20_flip(
    raw_oriented: list[tuple[float, float]],
    length: float,
    max_r: float,
) -> tuple[bool, float]:
    """Return (needs_op20, z_flange_back) when a smaller rear journal lies behind the max-OD flange."""
    if len(raw_oriented) < 3:
        return False, -length
    flange_zs = [z for z, r in raw_oriented if r >= max_r - 0.05]
    if not flange_zs:
        return False, -length
    z_flange_back = min(flange_zs)
    if (z_flange_back - (-length)) < 2.0:
        return False, z_flange_back
    rear_smaller = [z for z, r in raw_oriented if z < z_flange_back - 0.25 and r <= max_r - 0.5]
    if not rear_smaller:
        return False, z_flange_back
    if (max(rear_smaller) - min(rear_smaller)) < 1.5:
        return False, z_flange_back
    return True, z_flange_back


def compile_2axis_lathe(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: str | Path,
    repair_params: dict[str, Any] | None = None,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> list[SetupProgram]:
    """Compile a 2-axis CNC lathe program (G18 XZ diameter mode, G95 mm/rev) for a turned body."""
    dialect = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR).name
    rp = repair_params or {}
    feed_scale = float(rp.get("feed_scale", 1.0))
    doc_scale = float(rp.get("doc_scale", 1.0))
    rpm_cap = rp.get("rpm_cap")

    out_path = Path(output_dir)
    tools = load_tool_library()
    material: MaterialSpec = resolve_material_spec(decision.material_id)

    od_tool = next((t for t in tools if t.tool_type == "lathe_od_turning"), tools[0])
    part_tool = next((t for t in tools if t.tool_type == "lathe_parting"), tools[0])
    bore_tool = next((t for t in tools if t.tool_type == "lathe_id_boring"), None)
    drills = [t for t in tools if t.tool_type == "drill"]

    length, fallback_r, raw_oriented, nose_was_z_lo = _extract_raw_oriented_profile(body)
    oriented_profile = _monotonic_outer_envelope(raw_oriented)
    _, steps, bore_dia = _extract_lathe_steps(body)
    _, bore_depth, bore_is_through = _extract_bore_info(body, length)
    cbore_dia, cbore_depth, cbore_at_op20 = _extract_counterbore_info(
        body, bore_dia, length, nose_was_z_lo
    )

    max_r = max([s[2] for s in steps] + [r for _, r in raw_oriented] or [fallback_r, 15.0])
    max_od = 2.0 * max_r

    # Match commercial round bar OD >= max_od + 1.5mm
    bar_candidates = sorted(material.available_round_diameters_mm or [max_od + 2.0])
    bar_od = next((d for d in bar_candidates if d >= max_od + 1.5), math.ceil((max_od + 2.0) / 5.0) * 5.0)

    vc, f_rev_nom = lookup_tool_speed_and_chipload(od_tool, material)
    max_lathe_rpm = min(MACHINE_MAX_RPM, int(od_tool.max_rpm), int(rpm_cap) if rpm_cap else MACHINE_MAX_RPM)
    rpm_turn = _calc_turning_rpm(vc, bar_od, max_lathe_rpm)

    f_rough = round(max(0.05, f_rev_nom * feed_scale), 3)
    f_finish = round(max(0.03, f_rev_nom * 0.50 * feed_scale), 3)
    f_face = round(max(0.05, min(f_rough, 0.11)), 3)
    f_face_fin = round(max(0.03, min(f_finish, 0.055)), 3)
    doc_radial = max(0.4, (2.0 if material.category == "aluminum" else 1.50) * doc_scale)

    needs_op20, z_flange_back = _needs_op20_flip(raw_oriented, length, max_r)

    prog = _LatheProgramBuilder(
        program_number=2001,
        title_comment=f"{body.name} | OP10_LATHE | {material.material_id}",
        bar_od=bar_od,
    )

    # 1. Facing cut (Z=+1.0 down to Z=0.0; add finish pass if tight tol/Ra)
    prog.comment(f"OP: FACING BAR OD={bar_od:.1f}mm Z=+1.0 -> Z=0.0")
    prog.tool_change(od_tool, rpm=rpm_turn)
    prog.rapid(x=bar_od + 2.0, z=2.5, operation="face_approach")
    face_passes = (
        [(0.25, False), (0.0, True)]
        if (decision.tight_tolerance_active or decision.surface_roughness_active)
        else [(0.0, False)]
    )
    for z_face, is_fin in face_passes:
        if is_fin:
            prog.comment("OP: FACING FINISH PASS Z=0.0")
        prog.rapid(x=bar_od + 2.0, z=z_face, operation="face_position")
        prog.feed_move(
            x=-0.8,
            feed_mm_rev=f_face_fin if is_fin else f_face,
            operation="facing",
            is_finishing=is_fin,
        )
        prog.feed_move(z=2.2, feed_mm_rev=f_rough, operation="face_retract", is_finishing=is_fin)
        prog.rapid(x=bar_od + 2.0, z=2.5, operation="face_clear")

    # 2 & 3. OD roughing + finishing (chamfer/fillet safe)
    _emit_od_turning(
        prog,
        od_tool,
        steps,
        oriented_profile,
        start_od=bar_od,
        bar_od=bar_od,
        length=length,
        max_r=max_r,
        vc=vc,
        max_lathe_rpm=max_lathe_rpm,
        f_rough=f_rough,
        f_finish=f_finish,
        doc_radial=doc_radial,
    )

    # 4. Central bore drilling + stepped nose counterbore boring if present
    if bore_dia is not None and bore_dia > 0.5:
        drill = min(drills, key=lambda d: abs(d.diameter_mm - bore_dia)) if drills else od_tool
        d_vc, d_fz = lookup_tool_speed_and_chipload(drill, material)
        d_rpm = int(round((1000.0 * d_vc) / (math.pi * max(1.0, drill.diameter_mm))))
        d_rpm = max(350, min(d_rpm, max_lathe_rpm))
        f_drill = round(max(0.04, d_fz * 2.0 * feed_scale), 3)
        peck_step = round(max(2.0, min(6.0, drill.diameter_mm * 0.8) * doc_scale), 3)

        eff_depth = length + 0.5 if bore_is_through else min(length + 0.5, float(bore_depth or length))
        z_bore_bot = round(-eff_depth, 3)

        prog.comment(f"OP: CENTRAL BORE DRILLING D{bore_dia:.1f} Z=0.0 -> Z={z_bore_bot:.2f}")
        prog.tool_change(drill, rpm=d_rpm)
        prog.peck_drill_bore(
            z_bottom=z_bore_bot,
            r_plane=3.0,
            peck_q=peck_step,
            feed_mm_rev=f_drill,
            operation="bore_drill",
        )
        prog.rapid(x=0.0, z=5.0, operation="bore_retract")

        if (
            not cbore_at_op20
            and cbore_dia is not None
            and cbore_depth is not None
            and bore_tool is not None
            and bore_dia >= bore_tool.diameter_mm + 0.5
        ):
            _emit_id_boring_counterbore(
                prog,
                bore_tool=bore_tool,
                material=material,
                pilot_dia=bore_dia,
                cbore_dia=cbore_dia,
                cbore_depth=cbore_depth,
                max_lathe_rpm=max_lathe_rpm,
                feed_scale=feed_scale,
                doc_scale=doc_scale,
            )

    # 5. Parting cut safely above chuck keep-out zone
    p_vc, p_fz = lookup_tool_speed_and_chipload(part_tool, material)
    p_rpm = int(round((1000.0 * p_vc) / (math.pi * max(10.0, bar_od))))
    p_rpm = max(300, min(p_rpm, min(int(part_tool.max_rpm), max_lathe_rpm)))
    f_part = round(max(0.03, p_fz * feed_scale), 3)
    z_part = round(-length - part_tool.diameter_mm, 3)

    prog.comment(f"OP: PARTING CUT AT Z={z_part:.2f} [FINISHED LENGTH={length:.2f}mm]")
    prog.tool_change(part_tool, rpm=p_rpm)
    prog.rapid(x=bar_od + 2.0, operation="parting_approach_x")
    prog.rapid(z=z_part, operation="parting_approach_z")
    part_x_end = max(0.0, round((bore_dia - 0.8) if (bore_dia and bore_is_through) else 0.0, 3))
    prog.feed_move(x=part_x_end, feed_mm_rev=f_part, operation="parting")
    prog.feed_move(x=bar_od + 2.0, feed_mm_rev=round(max(f_part, f_rough), 3), operation="parting_retract")

    raw_gcode = prog.finish_program()
    gcode_text = repost_gcode(
        raw_gcode,
        dialect=dialect,
        program_number=2001,
        wcs="G54",
        is_lathe=True,
    )
    out_path.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(body.name)
    nc_path = out_path / f"{stem}_OP10_LATHE.nc"
    nc_path.write_text(gcode_text, encoding="utf-8")

    stock_bbox = BoundingBox(
        x_min=-bar_od / 2.0,
        x_max=bar_od / 2.0,
        y_min=-bar_od / 2.0,
        y_max=bar_od / 2.0,
        z_min=-length - 10.0,
        z_max=1.0,
    )
    part_bbox = BoundingBox(
        x_min=-max_r,
        x_max=max_r,
        y_min=-max_r,
        y_max=max_r,
        z_min=-length,
        z_max=0.0,
    )

    setups = [
        SetupProgram(
            setup_id="OP10_LATHE",
            process=ProcessType.LATHE_2_AXIS.value,
            work_offset="G54",
            wcs="G54",
            orientation_axis="+Z",
            plane_mode="G18",
            post_processor=dialect,
            jaw_orientation="3-jaw chuck on bar stock (+Z nose out)",
            setup_rotation_euler_deg=(0.0, 0.0, 0.0),
            nc_path=str(nc_path),
            gcode_text=gcode_text,
            tools_used=list(prog.tools_used.values()),
            moves=prog.moves,
            estimated_cycle_time_sec=round(prog.total_time_sec, 2),
            tool_change_count=prog.tool_change_count,
            stock_bbox=stock_bbox,
            part_bbox=part_bbox,
            fixture_keepout_max_z=round(-length - 5.0, 3),
        )
    ]

    if needs_op20:
        op20_raw = [(round(-length - zp, 4), round(rp, 4)) for zp, rp in raw_oriented]
        op20_raw.sort(key=lambda pt: (-pt[0], pt[1]))
        op20_profile = _monotonic_outer_envelope(op20_raw)
        op20_steps = _steps_from_oriented_profile(op20_profile, length) or [
            (0.0, round(-length, 3), round(max_r, 3))
        ]
        # Stop OP20 finishing cleanly on the max-OD flange (just past the shoulder)
        z_flange_op20 = round(-length - z_flange_back, 3)
        op20_finish_stop = max(-length + 1.0, z_flange_op20 - 1.0)

        prog20 = _LatheProgramBuilder(
            program_number=2002,
            title_comment=f"{body.name} | OP20_LATHE | {material.material_id}",
            bar_od=max_od,
        )
        prog20.comment(
            f"OP: OP20 FLIP-CHUCK REAR FACING SKIM OD={max_od:.1f}mm Z=0.0"
        )
        prog20.tool_change(od_tool, rpm=_calc_turning_rpm(vc, max_od, max_lathe_rpm))
        prog20.rapid(x=max_od + 2.0, z=2.5, operation="face_approach")
        prog20.rapid(x=max_od + 2.0, z=0.0, operation="face_position")
        face_x_end = (
            max(0.0, round(bore_dia - 1.0, 3))
            if (bore_dia and bore_is_through)
            else -0.8
        )
        prog20.feed_move(
            x=face_x_end,
            feed_mm_rev=f_face_fin,
            operation="facing",
            is_finishing=True,
        )
        prog20.feed_move(z=2.2, feed_mm_rev=f_rough, operation="face_retract", is_finishing=True)
        prog20.rapid(x=max_od + 2.0, z=2.5, operation="face_clear")

        _emit_od_turning(
            prog20,
            od_tool,
            op20_steps,
            op20_profile,
            start_od=max_od,
            bar_od=max_od,
            length=length,
            max_r=max_r,
            vc=vc,
            max_lathe_rpm=max_lathe_rpm,
            f_rough=f_rough,
            f_finish=f_finish,
            doc_radial=doc_radial,
            finish_z_stop=op20_finish_stop,
        )

        if (
            cbore_at_op20
            and cbore_dia is not None
            and cbore_depth is not None
            and bore_tool is not None
            and bore_dia is not None
            and bore_dia >= bore_tool.diameter_mm + 0.5
        ):
            _emit_id_boring_counterbore(
                prog20,
                bore_tool=bore_tool,
                material=material,
                pilot_dia=bore_dia,
                cbore_dia=cbore_dia,
                cbore_depth=cbore_depth,
                max_lathe_rpm=max_lathe_rpm,
                feed_scale=feed_scale,
                doc_scale=doc_scale,
            )

        raw_op20_gcode = prog20.finish_program()
        op20_gcode = repost_gcode(
            raw_op20_gcode,
            dialect=dialect,
            program_number=2002,
            wcs="G55",
            is_lathe=True,
        )
        op20_nc_path = out_path / f"{stem}_OP20_LATHE.nc"
        op20_nc_path.write_text(op20_gcode, encoding="utf-8")

        setups.append(
            SetupProgram(
                setup_id="OP20_LATHE",
                process=ProcessType.LATHE_2_AXIS.value,
                work_offset="G55",
                wcs="G55",
                orientation_axis="-Z",
                plane_mode="G18",
                post_processor=dialect,
                jaw_orientation="Soft jaws gripping OP10 OD (-Z rear end out)",
                setup_rotation_euler_deg=(180.0, 0.0, 0.0),
                nc_path=str(op20_nc_path),
                gcode_text=op20_gcode,
                tools_used=list(prog20.tools_used.values()),
                moves=prog20.moves,
                estimated_cycle_time_sec=round(prog20.total_time_sec, 2),
                tool_change_count=prog20.tool_change_count,
                stock_bbox=part_bbox,
                part_bbox=part_bbox,
                fixture_keepout_max_z=round(-length - 5.0, 3),
            )
        )

    return setups
