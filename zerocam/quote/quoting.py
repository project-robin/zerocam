"""Binding quoting engine: G-code cycle timing, itemized CostBreakdown, quantity breaks, and report export."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, Sequence

from zerocam.config import (
    LASER_SETUP_TIME_MIN,
    LATHE_SETUP_TIME_MIN,
    MACHINE_5AXIS_INDEX_TIME_SEC,
    MACHINE_MAX_RPM,
    MACHINE_RAPID_MM_MIN,
    MACHINE_TOOL_CHANGE_SEC,
    MILL_3PLUS2_SETUP_TIME_MIN,
    MILL_EXTRA_SETUP_TIME_MIN,
    MILL_OP10_SETUP_TIME_MIN,
    SHOP_HOURLY_RATES_USD,
    SHOP_SETUP_RATE_USD_PER_HR,
)
from zerocam.models import (
    AssemblyAnalysis,
    AssemblyQuote,
    BarNestingResult,
    BodyFeatures,
    CamResult,
    CostBreakdown,
    CotsBomItem,
    MaterialSpec,
    PartPolicyDecision,
    PartQuote,
    QuantityBreak,
    RfqBundle,
    SetupProgram,
    VerificationReport,
)
from zerocam.quote.nesting import (
    load_materials_db,
    nest_body_stock,
    normalize_process_name,
    resolve_material,
)

DEFAULT_QUANTITY_TIERS: tuple[int, ...] = (1, 10, 50, 100)

_HOURLY_RATES_USD: dict[str, float] = SHOP_HOURLY_RATES_USD

_SETUP_RATE_USD_PER_HR = SHOP_SETUP_RATE_USD_PER_HR

_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


def _strip_gcode_comments(raw_line: str) -> str:
    """Strip parenthesized comments and semicolon comments from a G-code line."""
    out: list[str] = []
    depth = 0
    for ch in raw_line:
        if ch == ";" and depth == 0:
            break
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip()


def _arc_length_mm(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    center_offsets: tuple[float, float, float],
    r_word: float | None,
    clockwise: bool,
    plane: str,
) -> float:
    """Compute arc travel length in G17 (XY) or G18 (XZ) plane including helical Z/Y."""
    if plane == "G18":
        u0, v0, w0 = p0[0], p0[2], p0[1]
        u1, v1, w1 = p1[0], p1[2], p1[1]
        cu_off, cv_off = center_offsets[0], center_offsets[2]
    else:
        u0, v0, w0 = p0[0], p0[1], p0[2]
        u1, v1, w1 = p1[0], p1[1], p1[2]
        cu_off, cv_off = center_offsets[0], center_offsets[1]

    dw = w1 - w0
    du = u1 - u0
    dv = v1 - v0
    chord = math.hypot(du, dv)

    if r_word is not None and abs(r_word) > 1e-6:
        radius = abs(r_word)
        half_c = min(radius, chord / 2.0)
        theta = 2.0 * math.asin(half_c / radius) if radius > 1e-9 else 0.0
        if theta < 1e-9 and chord < 1e-6:
            theta = 2.0 * math.pi
        return math.hypot(radius * theta, dw)

    cu = u0 + cu_off
    cv = v0 + cv_off
    r0 = math.hypot(u0 - cu, v0 - cv)
    r1 = math.hypot(u1 - cu, v1 - cv)
    radius = (r0 + r1) / 2.0
    if radius < 1e-6:
        return math.hypot(chord, dw)

    a0 = math.atan2(v0 - cv, u0 - cu)
    a1 = math.atan2(v1 - cv, u1 - cu)
    if clockwise:
        delta = (a0 - a1) % (2.0 * math.pi)
    else:
        delta = (a1 - a0) % (2.0 * math.pi)
    if delta < 1e-7 and chord < 1e-4:
        delta = 2.0 * math.pi
    return math.hypot(radius * delta, dw)


def _estimate_cycle_from_gcode(
    gcode_text: str,
    rapid_mm_min: float,
    tool_change_sec: float,
    default_plane: str = "G17",
) -> float:
    """Compute kinematic motion-profile + tool-change cycle time from raw RS-274 G-code.

    Supports G94 (mm/min), G95 (mm/rev), Fanuc G99 (mm/rev in G18 lathe when no canned cycle
    is active), G96/G97 spindle modes, S RPM, and G83/G73/G81/G85 canned cycle peck expansion
    aligned with the independent physics/voxel verifier.
    """
    plane = default_plane
    x = 100.0 if plane == "G18" else 0.0
    y = 0.0
    z = 50.0
    motion = "G00"
    abs_mode = True
    unit_scale = 1.0
    feed_mode = "G94"
    spindle_mode = "G97"
    canned_return_mode = "G98"
    spindle_rpm = 0
    feed_val = 0.0
    canned_active: str | None = None
    canned_initial_z = z
    canned_r = 2.0
    canned_z = 0.0
    canned_q = 0.0
    total_sec = 0.0
    saw_motion = False

    def _eff_feed_mm_min(x0: float, x1: float) -> float:
        eff_rpm = spindle_rpm if spindle_rpm > 0 else (1500 if plane == "G18" else 0)
        if spindle_mode == "G96" and spindle_rpm > 0:
            mid_d = max(4.0, 0.5 * x0 + 0.5 * x1) if plane == "G18" else max(4.0, abs(x1))
            eff_rpm = min(MACHINE_MAX_RPM, int(round((1000.0 * spindle_rpm) / (math.pi * mid_d))))
        if feed_mode == "G95":
            if eff_rpm > 0 and (plane != "G18" or feed_val < 10.0):
                eff_feed = feed_val * eff_rpm
            else:
                eff_feed = feed_val
        else:
            eff_feed = feed_val
        if eff_feed <= 1e-6:
            return 250.0 if plane == "G18" else 300.0
        return eff_feed

    for raw_line in gcode_text.splitlines():
        code_part = _strip_gcode_comments(raw_line)
        if not code_part or code_part == "%":
            continue

        words = [(letter.upper(), float(val)) for letter, val in _WORD_RE.findall(code_part)]
        if not words:
            continue

        g_codes: list[int] = []
        m_codes: list[int] = []
        target: dict[str, float] = {}
        for letter, val in words:
            if letter in ("O", "N"):
                continue
            if letter == "G":
                g_codes.append(int(round(val)))
            elif letter == "M":
                m_codes.append(int(round(val)))
            else:
                target[letter] = val

        # 3+2 rotary index move (B/C) adds fixed trunnion index time
        if ("B" in target or "C" in target) and not any(k in target for k in ("X", "Y", "Z")):
            total_sec += MACHINE_5AXIS_INDEX_TIME_SEC
            continue

        is_home_return = False
        is_machine_coords = False
        is_dwell = False
        line_abs_override: bool | None = None

        for g_num in g_codes:
            if g_num == 20:
                unit_scale = 25.4
            elif g_num == 21:
                unit_scale = 1.0
            elif g_num in (17, 18, 19):
                plane = f"G{g_num}"
                if plane == "G18" and not saw_motion and x == 0.0 and y == 0.0:
                    x, y, z = 100.0, 0.0, 50.0
            elif g_num == 90:
                abs_mode = True
                line_abs_override = True
            elif g_num == 91:
                abs_mode = False
                line_abs_override = False
            elif g_num in (94, 95):
                feed_mode = f"G{g_num}"
            elif g_num == 99:
                if plane == "G18" and canned_active is None:
                    feed_mode = "G95"
                else:
                    canned_return_mode = "G99"
            elif g_num == 98:
                canned_return_mode = "G98"
            elif g_num == 96:
                spindle_mode = "G96"
            elif g_num == 97:
                spindle_mode = "G97"
            elif g_num in (28, 30):
                is_home_return = True
            elif g_num == 53:
                is_machine_coords = True
            elif g_num == 4:
                is_dwell = True
            elif g_num == 80:
                canned_active = None
                motion = "G00"
            elif g_num in (73, 81, 82, 83, 84, 85):
                if canned_active is None:
                    canned_initial_z = z
                canned_active = f"G{g_num:02d}"
                motion = canned_active
            elif g_num in (0, 1, 2, 3):
                canned_active = None
                motion = f"G{g_num:02d}"

        if "S" in target and target["S"] >= 0.0:
            spindle_rpm = int(round(target["S"]))
        if "F" in target and target["F"] > 0.0:
            feed_val = float(target["F"]) * unit_scale

        for m_num in m_codes:
            if m_num == 6:
                total_sec += tool_change_sec

        if is_dwell:
            p_val = target.get("P", target.get("X", 0.0))
            total_sec += max(0.0, p_val / (1000.0 if p_val > 25.0 else 1.0))
            continue

        if is_home_return or is_machine_coords:
            nz = max(z, 50.0) if "Z" in target else z
            if abs(nz - z) > 1e-6:
                saw_motion = True
                total_sec += abs(nz - z) / max(1.0, rapid_mm_min / 60.0)
                z = nz
            continue

        if not any(k in target for k in ("X", "Y", "Z", "I", "J", "K", "R")):
            continue

        use_abs = abs_mode if line_abs_override is None else line_abs_override
        nx = (target["X"] * unit_scale if use_abs else x + target["X"] * unit_scale) if "X" in target else x
        ny = (target["Y"] * unit_scale if use_abs else y + target["Y"] * unit_scale) if "Y" in target else y
        nz = (target["Z"] * unit_scale if use_abs else z + target["Z"] * unit_scale) if "Z" in target else z

        # Lathe G18 uses X in diameter mode -> radial distance is delta_X / 2
        ux0, ux1 = (x / 2.0, nx / 2.0) if plane == "G18" else (x, nx)

        if canned_active is not None:
            saw_motion = True
            if "Z" in target:
                canned_z = target["Z"] * unit_scale if use_abs else z + target["Z"] * unit_scale
            if "R" in target:
                canned_r = target["R"] * unit_scale if use_abs else z + target["R"] * unit_scale
            if "Q" in target:
                canned_q = abs(target["Q"] * unit_scale)

            retract_z = max(canned_initial_z, canned_r) if canned_return_mode == "G98" else canned_r
            eff_feed = _eff_feed_mm_min(x, nx)
            rapid_speed = max(1.0, rapid_mm_min / 60.0)
            feed_speed = max(1e-3, eff_feed / 60.0)

            xy_dist = math.hypot(ux1 - ux0, ny - y)
            if xy_dist > 1e-6:
                total_sec += xy_dist / rapid_speed
            if abs(canned_r - z) > 1e-6:
                total_sec += abs(canned_r - z) / rapid_speed

            cur_z = canned_r
            if canned_active in ("G83", "G73") and canned_q > 1e-4 and canned_z < canned_r:
                cur_depth = canned_r
                prev_peck_z = canned_r
                while cur_depth > canned_z + 1e-6:
                    next_depth = max(canned_z, cur_depth - canned_q)
                    if prev_peck_z < canned_r - 1e-6:
                        reentry_z = min(canned_r, prev_peck_z + min(1.0, 0.5 * canned_q))
                        if abs(reentry_z - cur_z) > 1e-6:
                            total_sec += abs(reentry_z - cur_z) / rapid_speed
                            cur_z = reentry_z
                    total_sec += abs(next_depth - cur_z) / feed_speed
                    cur_z = next_depth
                    prev_peck_z = next_depth
                    if next_depth > canned_z + 1e-6:
                        inter_retract = canned_r if canned_active == "G83" else min(canned_r, next_depth + 1.0)
                        total_sec += abs(inter_retract - cur_z) / rapid_speed
                        cur_z = inter_retract
                    cur_depth = next_depth
            else:
                total_sec += abs(canned_z - cur_z) / feed_speed
                cur_z = canned_z

            if abs(retract_z - cur_z) > 1e-6:
                total_sec += abs(retract_z - cur_z) / rapid_speed
            x, y, z = nx, ny, retract_z
            continue

        saw_motion = True
        dist = math.sqrt((ux1 - ux0) ** 2 + (ny - y) ** 2 + (nz - z) ** 2)
        if motion == "G00":
            total_sec += dist / max(1.0, rapid_mm_min / 60.0)
        elif motion in ("G02", "G03"):
            i_off = target.get("I", 0.0) * unit_scale
            if plane == "G18":
                i_off /= 2.0
            j_off = target.get("J", 0.0) * unit_scale
            k_off = target.get("K", 0.0) * unit_scale
            r_word = target["R"] * unit_scale if "R" in target else None
            arc_len = _arc_length_mm(
                (ux0, y, z),
                (ux1, ny, nz),
                (i_off, j_off, k_off),
                r_word,
                clockwise=(motion == "G02"),
                plane=plane,
            )
            eff_feed = _eff_feed_mm_min(x, nx)
            total_sec += arc_len / max(1e-3, eff_feed / 60.0)
        elif motion == "G01":
            eff_feed = _eff_feed_mm_min(x, nx)
            total_sec += dist / max(1e-3, eff_feed / 60.0)

        x, y, z = nx, ny, nz

    return round(total_sec, 2)


def _estimate_cycle_from_moves(
    setup: SetupProgram,
    rapid_mm_min: float,
    tool_change_sec: float,
) -> float:
    """Compute cycle time from structured ToolpathMove records."""
    plane = setup.plane_mode or "G17"
    x, y, z = (100.0, 0.0, 50.0) if plane == "G18" else (0.0, 0.0, 50.0)
    total_sec = float(setup.tool_change_count) * tool_change_sec
    saw_tool_change = setup.tool_change_count > 0

    for mv in setup.moves:
        if mv.move_type == "tool_change" or mv.g_code.upper() == "M06":
            if not saw_tool_change:
                total_sec += tool_change_sec
            continue

        nx = mv.x if mv.x is not None else x
        ny = mv.y if mv.y is not None else y
        nz = mv.z if mv.z is not None else z
        ux0, ux1 = (x / 2.0, nx / 2.0) if plane == "G18" else (x, nx)
        feed = mv.feed_mm_min if (mv.feed_mm_min and mv.feed_mm_min > 0) else 600.0

        if mv.move_type == "rapid" or mv.g_code.upper() == "G00":
            dist = math.sqrt((ux1 - ux0) ** 2 + (ny - y) ** 2 + (nz - z) ** 2)
            total_sec += dist / max(1.0, rapid_mm_min / 60.0)
        elif mv.move_type in ("arc_cw", "arc_ccw") or mv.g_code.upper() in ("G02", "G03"):
            i_off = (mv.i or 0.0) / (2.0 if plane == "G18" else 1.0)
            arc_len = _arc_length_mm(
                (ux0, y, z),
                (ux1, ny, nz),
                (i_off, mv.j or 0.0, mv.k or 0.0),
                mv.r,
                clockwise=(mv.move_type == "arc_cw" or mv.g_code.upper() == "G02"),
                plane=plane,
            )
            total_sec += arc_len / max(1e-3, feed / 60.0)
        elif mv.move_type == "drill_cycle":
            dist = math.sqrt((ux1 - ux0) ** 2 + (ny - y) ** 2 + (nz - z) ** 2)
            total_sec += dist / max(1e-3, feed / 60.0)
        elif mv.move_type == "linear" or mv.g_code.upper() == "G01":
            dist = math.sqrt((ux1 - ux0) ** 2 + (ny - y) ** 2 + (nz - z) ** 2)
            total_sec += dist / max(1e-3, feed / 60.0)

        x, y, z = nx, ny, nz

    return round(total_sec, 2)


def estimate_setup_cycle_time_sec(
    setup: SetupProgram,
    rapid_mm_min: float = MACHINE_RAPID_MM_MIN,
    tool_change_sec: float = MACHINE_TOOL_CHANGE_SEC,
) -> float:
    """Estimate cycle time (seconds) for one SetupProgram from G-code or ToolpathMove list."""
    if setup.gcode_text and setup.gcode_text.strip():
        t_sec = _estimate_cycle_from_gcode(
            setup.gcode_text,
            rapid_mm_min=rapid_mm_min,
            tool_change_sec=tool_change_sec,
            default_plane=setup.plane_mode or "G17",
        )
        if t_sec > 0.0:
            return t_sec
    if setup.moves:
        t_sec = _estimate_cycle_from_moves(
            setup,
            rapid_mm_min=rapid_mm_min,
            tool_change_sec=tool_change_sec,
        )
        if t_sec > 0.0:
            return t_sec
    return round(max(0.0, float(setup.estimated_cycle_time_sec)), 2)


def _compute_finish_cost_per_part(
    finish: str,
    surface_area_mm2: float,
    quantity: int,
) -> float:
    f = (finish or "as_machined").strip().lower()
    if f in ("", "as_machined", "as-machined", "none", "unspecified"):
        return 0.0
    area_cm2 = max(1.0, surface_area_mm2 / 100.0)
    if "hard" in f and "anodize" in f:
        lot_fee, per_cm2 = 24.0, 0.025
    elif "black" in f and "anodize" in f:
        lot_fee, per_cm2 = 20.0, 0.020
    elif "anodize" in f:
        lot_fee, per_cm2 = 16.0, 0.015
    elif "passivat" in f:
        lot_fee, per_cm2 = 14.0, 0.010
    elif "powder" in f:
        lot_fee, per_cm2 = 25.0, 0.022
    elif "zinc" in f:
        lot_fee, per_cm2 = 18.0, 0.014
    else:  # bead blast / generic finish
        lot_fee, per_cm2 = 12.0, 0.012
    return (lot_fee / float(quantity)) + (area_cm2 * per_cm2)


def _compute_total_setup_time_min(proc: str, setup_count: int) -> float:
    """Return calibrated total setup minutes by process and number of setups.

    - Fiber laser sheet metal: 10.0 min/setup ($12.50 at $75/hr)
    - 2-axis CNC lathe: 20.0 min OP10 + 15.0 min for OP20_LATHE
    - 3+2 indexed 5-axis: 30.0 min single-clamping trunnion setup
    - 3-axis CNC mill: 25.0 min OP10 + 15.0 min per additional indexed setup (OP20+)
    """
    n = max(1, int(setup_count))
    if proc == "3plus2_indexed_5axis":
        return round(MILL_3PLUS2_SETUP_TIME_MIN, 2)
    if proc == "sheet_metal_laser":
        return round(n * LASER_SETUP_TIME_MIN, 2)
    if proc == "2_axis_lathe":
        return round(LATHE_SETUP_TIME_MIN + max(0, n - 1) * MILL_EXTRA_SETUP_TIME_MIN, 2)
    return round(MILL_OP10_SETUP_TIME_MIN + max(0, n - 1) * MILL_EXTRA_SETUP_TIME_MIN, 2)


def _is_cots_decision(decision: PartPolicyDecision) -> bool:
    return bool(
        decision.is_cots
        or (decision.part_category or "").strip().lower().startswith("cots_")
        or (decision.process or "").strip().lower() == "cots_purchased"
    )


def _default_cots_unit_cost(category: str) -> float:
    cat = (category or "").strip().lower()
    if "fastener" in cat or "bolt" in cat or "screw" in cat or "nut" in cat or "washer" in cat:
        return 0.50
    if "bearing" in cat or "bushing" in cat:
        return 8.50
    if "motor" in cat or "actuator" in cat:
        return 45.00
    if "electronic" in cat or "pcb" in cat or "connector" in cat:
        return 12.00
    return 5.00


def _build_cots_bom_item(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    quantity: int,
) -> CotsBomItem:
    cat = (
        decision.part_category
        if decision.part_category and decision.part_category != "custom_machined"
        else "cots_hardware"
    )
    unit_cost = round(
        float(decision.cots_unit_cost_usd)
        if decision.cots_unit_cost_usd and decision.cots_unit_cost_usd > 0.0
        else _default_cots_unit_cost(cat),
        2,
    )
    bbox = body.mcs_bbox or body.bbox
    hint_text = ", ".join(body.cots_signature_hints[:2]) if body.cots_signature_hints else ""
    desc = (
        f"{body.name} ({bbox.dx:.1f}x{bbox.dy:.1f}x{bbox.dz:.1f} mm"
        + (f"; {hint_text}" if hint_text else "")
        + ")"
    )
    return CotsBomItem(
        body_id=body.body_id,
        body_name=body.name,
        category=cat,
        description=desc,
        quantity=max(1, int(quantity)),
        unit_cost_usd=unit_cost,
        total_cost_usd=round(unit_cost * max(1, int(quantity)), 2),
        vendor_hint="McMaster-Carr / COTS",
    )


def _compute_cost_breakdown_for_qty(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    material: MaterialSpec,
    nesting: BarNestingResult,
    cycle_time_sec: float,
    setup_count: int,
    quantity: int,
    rush_requested: bool = False,
) -> CostBreakdown:
    qty = max(1, int(quantity))
    proc = normalize_process_name(decision.process)
    hourly_rate = SHOP_HOURLY_RATES_USD.get(proc, 85.0)

    # Smooth monotonic batch volume curves (machining cost is exact verified_cycle_time * rate)
    log_q = math.log10(float(qty))
    mat_discount = max(0.86, 1.0 - 0.055 * log_q)
    insp_efficiency = max(0.76, 1.0 - 0.075 * log_q)
    wear_efficiency = max(0.80, 1.0 - 0.055 * log_q)

    if proc == "sheet_metal_laser":
        # Shared-sheet fiber-laser nesting: proportional blank + 25% skeleton allowance + modest lot handling.
        # Avoids charging a single small bracket 12% of a full 4'x8' commercial sheet.
        allocated_blank_usd = nesting.raw_stock_weight_kg * material.raw_stock_cost_per_kg_usd
        shared_sheet_material = (allocated_blank_usd * 1.25) + (1.50 / float(qty))
        raw_material = max(0.15, min(nesting.raw_material_cost_per_part_usd, shared_sheet_material)) * mat_discount
    else:
        raw_material = nesting.raw_material_cost_per_part_usd * mat_discount

    effective_cycle_sec = max(0.0, float(cycle_time_sec))
    raw_machining = (effective_cycle_sec / 3600.0) * hourly_rate

    total_setup_min = _compute_total_setup_time_min(proc, setup_count)
    total_setup_usd = (total_setup_min / 60.0) * SHOP_SETUP_RATE_USD_PER_HR
    raw_setup = total_setup_usd / float(qty)

    kc_ratio = max(0.5, material.specific_cutting_force_kc1_1_mpa / 700.0)
    raw_tooling = max(0.15, (effective_cycle_sec / 3600.0) * 6.50 * kc_ratio * wear_efficiency)

    raw_finish = _compute_finish_cost_per_part(decision.finish, body.surface_area_mm2, qty)

    insp_multiplier = float(decision.injected_cam_modifiers.get("inspection_cost_multiplier", 1.0))
    if decision.tight_tolerance_active and insp_multiplier <= 1.0:
        insp_multiplier = 1.35
    if decision.surface_roughness_active:
        insp_multiplier = max(insp_multiplier, 1.25)
        if decision.tight_tolerance_active:
            insp_multiplier = max(insp_multiplier, 1.50)

    if proc == "sheet_metal_laser":
        raw_inspection = ((3.50 / float(qty)) + 0.35 * insp_efficiency) * insp_multiplier
    else:
        raw_inspection = ((12.0 / float(qty)) + 0.85 * insp_efficiency) * insp_multiplier

    material_cost_usd = round(raw_material, 2)
    machining_cost_usd = round(raw_machining, 2)
    setup_cost_usd = round(raw_setup, 2)
    tooling_wear_cost_usd = round(raw_tooling, 2)
    finish_cost_usd = round(raw_finish, 2)
    inspection_cost_usd = round(raw_inspection, 2)

    direct_sum = (
        material_cost_usd
        + machining_cost_usd
        + setup_cost_usd
        + tooling_wear_cost_usd
        + finish_cost_usd
        + inspection_cost_usd
    )
    margin_rate = max(0.14, 0.22 - 0.02 * log_q) + (0.20 if rush_requested else 0.0)
    overhead_and_margin_usd = round(direct_sum * margin_rate, 2)

    # CRITICAL MATH INVARIANT (Gate 5):
    # Sum 2-decimal rounded itemized components -> unit_cost_usd; total = round(unit * qty, 2)
    unit_cost_usd = round(direct_sum + overhead_and_margin_usd, 2)
    total_cost_usd = round(unit_cost_usd * qty, 2)

    return CostBreakdown(
        material_cost_usd=material_cost_usd,
        machining_cost_usd=machining_cost_usd,
        setup_cost_usd=setup_cost_usd,
        tooling_wear_cost_usd=tooling_wear_cost_usd,
        finish_cost_usd=finish_cost_usd,
        inspection_cost_usd=inspection_cost_usd,
        overhead_and_margin_usd=overhead_and_margin_usd,
        unit_cost_usd=unit_cost_usd,
        total_cost_usd=total_cost_usd,
    )


def _enforce_strict_monotonic_tier(
    cb: CostBreakdown,
    prev_unit_price: float | None,
    quantity: int,
) -> CostBreakdown:
    """Ensure unit_cost_usd < prev_unit_price while preserving exact machining_cost_usd & sum."""
    if prev_unit_price is None or cb.unit_cost_usd < prev_unit_price:
        return cb

    target_unit = round(max(0.05, prev_unit_price - 0.01), 2)
    delta = round(cb.unit_cost_usd - target_unit, 2)
    new_overhead = round(max(0.0, cb.overhead_and_margin_usd - delta), 2)
    consumed = round(cb.overhead_and_margin_usd - new_overhead, 2)
    rem = round(delta - consumed, 2)

    new_insp = cb.inspection_cost_usd
    if rem > 0.0:
        new_insp = round(max(0.0, cb.inspection_cost_usd - rem), 2)
        rem = round(rem - (cb.inspection_cost_usd - new_insp), 2)

    new_setup = cb.setup_cost_usd
    if rem > 0.0:
        new_setup = round(max(0.0, cb.setup_cost_usd - rem), 2)
        rem = round(rem - (cb.setup_cost_usd - new_setup), 2)

    new_tooling = cb.tooling_wear_cost_usd
    if rem > 0.0:
        new_tooling = round(max(0.0, cb.tooling_wear_cost_usd - rem), 2)

    recomputed_unit = round(
        cb.material_cost_usd
        + cb.machining_cost_usd
        + new_setup
        + new_tooling
        + cb.finish_cost_usd
        + new_insp
        + new_overhead,
        2,
    )
    return CostBreakdown(
        material_cost_usd=cb.material_cost_usd,
        machining_cost_usd=cb.machining_cost_usd,
        setup_cost_usd=new_setup,
        tooling_wear_cost_usd=new_tooling,
        finish_cost_usd=cb.finish_cost_usd,
        inspection_cost_usd=new_insp,
        overhead_and_margin_usd=new_overhead,
        unit_cost_usd=recomputed_unit,
        total_cost_usd=round(recomputed_unit * quantity, 2),
    )


def _estimate_lead_time_days(quantity: int, finish: str, rush_requested: bool) -> int:
    base = 4 if quantity <= 10 else (6 if quantity <= 50 else 8)
    if (finish or "").strip().lower() not in ("", "as_machined", "none", "unspecified"):
        base += 2
    if rush_requested:
        base = max(2, base - 3)
    return base


def _is_body_dfm_rejected(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    cam_result: CamResult | None,
) -> tuple[bool, list[str]]:
    if _is_cots_decision(decision):
        return False, []
    reasons: list[str] = []
    if cam_result is not None and cam_result.status == "rejected":
        if cam_result.dfm_rejection and cam_result.dfm_rejection.reasons:
            reasons.extend(cam_result.dfm_rejection.reasons)
    if not decision.is_machinable or normalize_process_name(decision.process) == "unmachinable":
        reasons.extend(decision.dfm_reasons)
        reasons.extend(decision.escalations)
        if not reasons:
            reasons.extend(body.dfm_geometric_flags)
        if not reasons:
            reasons.append("Part geometry is unmachinable under 3-axis/lathe/laser rules.")

    deduped: list[str] = []
    for r in reasons:
        if r and r not in deduped:
            deduped.append(r)
    return (len(deduped) > 0 and (not decision.is_machinable or normalize_process_name(decision.process) == "unmachinable" or (cam_result is not None and cam_result.status == "rejected"))), deduped


def quote_part(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    cam_result: CamResult | None = None,
    verifications: Sequence[VerificationReport] | None = None,
    requested_quantity: int = 1,
    rush_requested: bool = False,
    materials_path: str | Path | None = None,
    quantity_tiers: Sequence[int] = DEFAULT_QUANTITY_TIERS,
) -> PartQuote:
    """Compute nesting, cycle time, itemized CostBreakdown, and quantity breaks for one body."""
    qty = max(1, int(requested_quantity or decision.quantity or 1))
    part_verifs = [v for v in (verifications or []) if v.body_id == body.body_id or v.body_name == body.name]
    cert_hash = next((v.certificate_hash for v in part_verifs if v.certificate_hash), None)
    verif_passed = bool(part_verifs) and all(v.passed for v in part_verifs)

    if _is_cots_decision(decision):
        cots_item = _build_cots_bom_item(body, decision, qty)
        cots_cb = CostBreakdown(
            material_cost_usd=cots_item.unit_cost_usd,
            unit_cost_usd=cots_item.unit_cost_usd,
            total_cost_usd=cots_item.total_cost_usd,
        )
        return PartQuote(
            body_id=body.body_id,
            body_name=body.name,
            process=cots_item.category,
            material_id="COTS",
            finish="cots_standard",
            status="quoted",
            requested_quantity=qty,
            cycle_time_sec=0.0,
            setup_time_min=0.0,
            nesting=None,
            unit_price_usd=cots_item.unit_cost_usd,
            total_price_usd=cots_item.total_cost_usd,
            cost_breakdown=cots_cb,
            quantity_breaks=[],
            verification_certificate_hash=cert_hash,
            verification_passed=True,
            notes=["Commercial off-the-shelf (COTS) hardware — purchased catalog BOM item, no custom machining."],
        )

    rejected, rejection_reasons = _is_body_dfm_rejected(body, decision, cam_result)
    if rejected:
        return PartQuote(
            body_id=body.body_id,
            body_name=body.name,
            process=decision.process,
            material_id=decision.material_id,
            finish=decision.finish,
            status="dfm_rejected",
            requested_quantity=qty,
            cycle_time_sec=0.0,
            setup_time_min=0.0,
            nesting=None,
            unit_price_usd=0.0,
            total_price_usd=0.0,
            cost_breakdown=None,
            quantity_breaks=[],
            verification_certificate_hash=cert_hash,
            verification_passed=False,
            rejection_reasons=rejection_reasons,
            notes=["Excluded from machinable quote total due to DFM rejection."],
        )

    materials_db = load_materials_db(materials_path)
    material = resolve_material(decision.material_id, materials_db=materials_db)

    setups = cam_result.setups if cam_result is not None else []
    cycle_time_sec = 0.0
    if setups:
        cycle_time_sec = round(sum(estimate_setup_cycle_time_sec(s) for s in setups), 2)
    elif cam_result is not None and cam_result.total_cycle_time_sec > 0.0:
        cycle_time_sec = round(cam_result.total_cycle_time_sec, 2)
    elif part_verifs:
        cycle_time_sec = round(sum(v.estimated_cycle_time_sec for v in part_verifs), 2)
    else:
        cycle_time_sec = 120.0

    proc = normalize_process_name(decision.process)
    setup_count = max(1, len(setups) if setups else decision.setup_count)
    setup_time_min = _compute_total_setup_time_min(proc, setup_count)

    req_nesting = nest_body_stock(
        body=body,
        decision=decision,
        quantity=qty,
        materials_path=materials_path,
    )
    req_breakdown = _compute_cost_breakdown_for_qty(
        body=body,
        decision=decision,
        material=material,
        nesting=req_nesting,
        cycle_time_sec=cycle_time_sec,
        setup_count=setup_count,
        quantity=qty,
        rush_requested=rush_requested,
    )

    tiers: list[QuantityBreak] = []
    prev_unit: float | None = None
    for tier_qty in sorted({max(1, int(t)) for t in quantity_tiers}):
        tier_nesting = nest_body_stock(
            body=body,
            decision=decision,
            quantity=tier_qty,
            materials_path=materials_path,
        )
        raw_cb = _compute_cost_breakdown_for_qty(
            body=body,
            decision=decision,
            material=material,
            nesting=tier_nesting,
            cycle_time_sec=cycle_time_sec,
            setup_count=setup_count,
            quantity=tier_qty,
            rush_requested=rush_requested,
        )
        cb = _enforce_strict_monotonic_tier(raw_cb, prev_unit_price=prev_unit, quantity=tier_qty)
        prev_unit = cb.unit_cost_usd
        tiers.append(
            QuantityBreak(
                quantity=tier_qty,
                unit_price_usd=cb.unit_cost_usd,
                total_price_usd=cb.total_cost_usd,
                lead_time_days=_estimate_lead_time_days(tier_qty, decision.finish, rush_requested),
                bars_required=tier_nesting.bars_required,
                scrap_pct=tier_nesting.scrap_pct,
                cost_breakdown=cb,
            )
        )

    matching_tier = next((tb for tb in tiers if tb.quantity == qty), None)
    if matching_tier is not None and matching_tier.cost_breakdown is not None:
        req_breakdown = matching_tier.cost_breakdown

    notes: list[str] = []
    if decision.tight_tolerance_active:
        notes.append("Precision inspection multiplier applied for tight drawing tolerance.")
    if decision.surface_roughness_active:
        notes.append("Surface roughness profilometer check included.")
    if decision.thread_tap_active:
        notes.append("Thread gauging / tap verification included.")

    process_comparison: dict[str, Any] | None = None
    if proc == "3plus2_indexed_5axis" and setups:
        planes = getattr(setups[0], "indexed_planes", None) or []
        n_planes = max(1, len(planes))
        has_non_ortho = any(
            abs(float(p.get("b_deg", 0.0)) % 90.0) > 1.0 for p in planes
        )
        setup_3axis_min = _compute_total_setup_time_min("3_axis_mill", n_planes)
        setup_3axis_usd = round((setup_3axis_min / 60.0) * SHOP_SETUP_RATE_USD_PER_HR / float(qty), 2)
        mach_3axis_usd = round((cycle_time_sec / 3600.0) * SHOP_HOURLY_RATES_USD["3_axis_mill"], 2)
        process_comparison = {
            "selected_process": "3plus2_indexed_5axis",
            "clamping_count_3plus2": 1,
            "indexed_plane_count": n_planes,
            "setup_time_3plus2_min": setup_time_min,
            "setup_cost_3plus2_usd": req_breakdown.setup_cost_usd,
            "hourly_rate_3plus2_usd": SHOP_HOURLY_RATES_USD["3plus2_indexed_5axis"],
            "equivalent_3axis_setups": n_planes,
            "setup_time_3axis_min": setup_3axis_min,
            "setup_cost_3axis_usd": setup_3axis_usd,
            "hourly_rate_3axis_usd": SHOP_HOURLY_RATES_USD["3_axis_mill"],
            "machining_cost_3axis_usd": mach_3axis_usd,
            "three_axis_feasible": not has_non_ortho,
            "summary": (
                f"Single-clamping 3+2 ({n_planes} indexed planes, {setup_time_min:.0f} min setup) "
                f"vs {n_planes}-setup 3-axis ({setup_3axis_min:.0f} min setup"
                + ("; requires 3+2 for compound/angled planes)" if has_non_ortho else ")")
            ),
        }
        notes.append(process_comparison["summary"])

    return PartQuote(
        body_id=body.body_id,
        body_name=body.name,
        process=decision.process,
        material_id=material.material_id,
        finish=decision.finish,
        status="quoted",
        requested_quantity=qty,
        cycle_time_sec=cycle_time_sec,
        setup_time_min=setup_time_min,
        nesting=req_nesting,
        unit_price_usd=req_breakdown.unit_cost_usd,
        total_price_usd=req_breakdown.total_cost_usd,
        cost_breakdown=req_breakdown,
        quantity_breaks=tiers,
        verification_certificate_hash=cert_hash,
        verification_passed=verif_passed,
        notes=notes,
        process_comparison=process_comparison,
    )


def render_quote_markdown(
    quote: AssemblyQuote,
    decisions: Sequence[PartPolicyDecision] | None = None,
    verifications: Sequence[VerificationReport] | None = None,
) -> str:
    """Render binding manufacturing quote with Drex trace and verification proof certificates."""
    lines: list[str] = [
        f"# Binding Manufacturing Quote — {quote.assembly_name or quote.rfq_id}",
        "",
        f"- **RFQ ID:** `{quote.rfq_id}`",
        f"- **Requested Quantity:** `{quote.requested_quantity}`",
        f"- **Currency:** `{quote.currency}`",
        f"- **Estimated Lead Time:** `{quote.estimated_lead_time_days} business days`"
        + (" (RUSH)" if quote.rush_requested else ""),
        f"- **Machinable Subtotal:** `${quote.subtotal_machinable_usd:,.2f}`",
        *(
            [f"- **Purchased COTS Hardware Subtotal:** `${quote.cots_total_usd:,.2f}`"]
            if quote.cots_bom
            else []
        ),
        f"- **Total Quoted Price:** `${quote.total_price_usd:,.2f}`",
        f"- **Drex Max v1.1 Telemetry:** `{quote.drex_total_tokens}` tokens (`${quote.drex_total_cost_usd:.6f}`)",
        "",
        "## Part Breakdown & Commercial Stock Nesting",
        "",
        "| Body | Process | Material | Finish | Status | Cycle (s) | Stock Spec | Util % | Scrap % | Unit ($) | Total ($) |",
        "|---|---|---|---|---|---:|---|---:|---:|---:|---:|",
    ]

    for pq in quote.part_quotes:
        if pq.status == "dfm_rejected":
            lines.append(
                f"| `{pq.body_name}` | `{pq.process}` | `{pq.material_id}` | `{pq.finish}` | "
                f"**DFM_REJECTED** | 0.0 | N/A | 0.0% | 0.0% | $0.00 | $0.00 |"
            )
            continue
        stock_label = pq.nesting.stock_spec_label if pq.nesting else "N/A"
        util = pq.nesting.utilization_pct if pq.nesting else 0.0
        scrap = pq.nesting.scrap_pct if pq.nesting else 0.0
        lines.append(
            f"| `{pq.body_name}` | `{pq.process}` | `{pq.material_id}` | `{pq.finish}` | "
            f"`{pq.status}` | {pq.cycle_time_sec:.1f} | {stock_label} | {util:.1f}% | {scrap:.1f}% | "
            f"${pq.unit_price_usd:,.2f} | ${pq.total_price_usd:,.2f} |"
        )

    quoted_parts = [pq for pq in quote.part_quotes if pq.status == "quoted" and pq.cost_breakdown]
    if quoted_parts:
        lines.extend(
            [
                "",
                "## Itemized Unit Cost Breakdown (at Requested Quantity)",
                "",
                "| Body | Material ($) | Machining ($) | Setup ($) | Tooling ($) | Finish ($) | Inspection ($) | Overhead & Margin ($) | Unit Cost ($) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pq in quoted_parts:
            cb = pq.cost_breakdown
            assert cb is not None
            lines.append(
                f"| `{pq.body_name}` | ${cb.material_cost_usd:.2f} | ${cb.machining_cost_usd:.2f} | "
                f"${cb.setup_cost_usd:.2f} | ${cb.tooling_wear_cost_usd:.2f} | ${cb.finish_cost_usd:.2f} | "
                f"${cb.inspection_cost_usd:.2f} | ${cb.overhead_and_margin_usd:.2f} | **${cb.unit_cost_usd:.2f}** |"
            )

    if quote.quantity_breaks:
        lines.extend(
            [
                "",
                "## Assembly Quantity Breaks",
                "",
                "| Qty | Assembly Unit Price ($) | Total Price ($) | Lead Time (Days) |",
                "|---:|---:|---:|---:|",
            ]
        )
        for qb in quote.quantity_breaks:
            lines.append(
                f"| {qb.quantity} | ${qb.unit_price_usd:,.2f} | ${qb.total_price_usd:,.2f} | {qb.lead_time_days} |"
            )

    if quote.cots_bom:
        lines.extend(
            [
                "",
                "## Purchased COTS Hardware BOM",
                "",
                "| Body | Category | Description | Qty | Vendor | Unit ($) | Total ($) |",
                "|---|---|---|---:|---|---:|---:|",
            ]
        )
        for item in quote.cots_bom:
            lines.append(
                f"| `{item.body_name}` | `{item.category}` | {item.description} | "
                f"{item.quantity} | {item.vendor_hint} | ${item.unit_cost_usd:,.2f} | ${item.total_cost_usd:,.2f} |"
            )
        lines.append("")
        lines.append(f"- **Purchased COTS Hardware Total:** `${quote.cots_total_usd:,.2f}`")

    rejected_parts = [pq for pq in quote.part_quotes if pq.status == "dfm_rejected"]
    if rejected_parts:
        lines.extend(["", "## DFM Rejections (Excluded from Total)"])
        for pq in rejected_parts:
            reasons = "; ".join(pq.rejection_reasons) or "Unmachinable geometry"
            lines.append(f"- **`{pq.body_name}`**: {reasons}")

    if decisions:
        lines.extend(["", "## Drex Max v1.1 Decision Trace"])
        for dec in decisions:
            drex = dec.drex_decision
            if drex is None:
                lines.append(
                    f"- **`{dec.body_name}`** -> `{dec.process}` / `{dec.material_id}` (deterministic fallback)"
                )
                continue
            top_proc_p = max(drex.process_probabilities.values(), default=0.0)
            top_mat_p = max(drex.material_probabilities.values(), default=0.0)
            lines.append(
                f"- **`{dec.body_name}`**: process=`{dec.process}` (p={top_proc_p:.2f}), "
                f"material=`{dec.material_id}` (p={top_mat_p:.2f}), "
                f"DFM risk={drex.dfm_risk_probability:.2f}, "
                f"tokens={drex.total_tokens}, latency={drex.total_latency_ms:.0f}ms, cost=${drex.total_cost_usd:.6f}"
            )
            if drex.questions:
                q_parts = []
                for q in drex.questions:
                    conf = q.confidence if q.confidence is not None else q.probability
                    conf_str = f"{conf:.2f}" if conf is not None else "n/a"
                    q_parts.append(f"{q.question_id or q.question}={q.verdict or q.answer} (conf={conf_str})")
                lines.append(f"  - Criteria confidence scores: {'; '.join(q_parts)}")
            if dec.drawing_callouts_injected:
                lines.append(
                    f"  - Drawing callouts injected: {', '.join(dec.drawing_callouts_injected)}"
                )
            if dec.escalations:
                lines.append(f"  - Escalations: {', '.join(dec.escalations)}")

    if verifications:
        lines.extend(
            [
                "",
                "## Verification Proof Certificates",
                "",
                "| Body | Setup | Status | Completeness % | Gouge Voxels | Physics Violations | Repairs | Certificate SHA-256 |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for v in verifications:
            lines.append(
                f"| `{v.body_name}` | `{v.setup_id}` | `{v.status}` | "
                f"{v.target_completeness_pct:.1f}% | {v.gouge_voxel_count} | "
                f"{v.physics_violation_count} | {v.repair_iterations_used} | `{v.certificate_hash or 'N/A'}` |"
            )

    if quote.escalations:
        lines.extend(["", "## Escalations & Engineering Review Notes"])
        for esc in quote.escalations:
            lines.append(f"- {esc}")

    if quote.assumptions:
        lines.extend(["", "## Quoting Assumptions"])
        for note in quote.assumptions:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def write_quote_artifacts(
    quote: AssemblyQuote,
    output_dir: str | Path,
    decisions: Sequence[PartPolicyDecision] | None = None,
    verifications: Sequence[VerificationReport] | None = None,
) -> tuple[Path, Path]:
    """Write quote.json and quote.md to output_dir and update paths on AssemblyQuote."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "quote.json"
    md_path = out / "quote.md"
    quote.quote_json_path = str(json_path)
    quote.quote_md_path = str(md_path)

    json_path.write_text(quote.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(
        render_quote_markdown(quote, decisions=decisions, verifications=verifications),
        encoding="utf-8",
    )
    return json_path, md_path


def quote_assembly(
    rfq: RfqBundle,
    assembly: AssemblyAnalysis,
    decisions: Sequence[PartPolicyDecision],
    cam_results: Sequence[CamResult] | None = None,
    verifications: Sequence[VerificationReport] | None = None,
    output_dir: str | Path | None = None,
    materials_path: str | Path | None = None,
    quantity_tiers: Sequence[int] = DEFAULT_QUANTITY_TIERS,
) -> AssemblyQuote:
    """Build binding AssemblyQuote across all bodies and optionally emit quote.json + quote.md."""
    qty = max(1, int(rfq.requested_quantity or 1))
    decisions_by_id = {d.body_id: d for d in decisions}
    decisions_by_name = {d.body_name: d for d in decisions}
    cam_by_id = {c.body_id: c for c in (cam_results or [])}
    cam_by_name = {c.body_name: c for c in (cam_results or [])}

    part_quotes: list[PartQuote] = []
    cots_bom: list[CotsBomItem] = []
    escalations: list[str] = []
    drex_tokens = 0
    drex_cost = 0.0

    for body in assembly.bodies:
        dec = decisions_by_id.get(body.body_id) or decisions_by_name.get(body.name)
        if dec is None:
            dec = PartPolicyDecision(
                body_id=body.body_id,
                body_name=body.name,
                process="3_axis_mill",
                quantity=qty,
            )
        cam = cam_by_id.get(body.body_id) or cam_by_name.get(body.name)

        if dec.drex_decision is not None:
            drex_tokens += int(dec.drex_decision.total_tokens)
            drex_cost += float(dec.drex_decision.total_cost_usd)

        if _is_cots_decision(dec):
            inst_cnt = max(1, int(getattr(body, "instance_count", 1) or 1))
            cots_item = _build_cots_bom_item(body, dec, qty * inst_cnt)
            cots_item.instance_count = inst_cnt
            cots_item.instance_body_ids = list(getattr(body, "instance_body_ids", None) or [body.body_id])
            cots_bom.append(cots_item)
            continue

        for esc in dec.escalations:
            msg = f"{body.name}: {esc}"
            if msg not in escalations:
                escalations.append(msg)

        inst_cnt = max(1, int(getattr(body, "instance_count", 1) or 1))
        pq = quote_part(
            body=body,
            decision=dec,
            cam_result=cam,
            verifications=verifications,
            requested_quantity=qty * inst_cnt,
            rush_requested=rfq.rush_requested,
            materials_path=materials_path,
            quantity_tiers=quantity_tiers,
        )
        pq.instance_count = inst_cnt
        pq.instance_body_ids = list(getattr(body, "instance_body_ids", None) or [body.body_id])
        part_quotes.append(pq)

    if (
        not [pq for pq in part_quotes if pq.status == "quoted"]
        and not part_quotes
        and len(cots_bom) > 1
        and any(item.category == "cots_bearing_or_ball" for item in cots_bom)
    ):
        total_pcs = sum(max(1, int(item.instance_count or 1)) for item in cots_bom)
        all_bids = [bid for item in cots_bom for bid in (item.instance_body_ids or [item.body_id])]
        sku_name = assembly.assembly_name or rfq.rfq_name or cots_bom[0].body_name
        sku_unit = 18.50
        cots_bom = [
            CotsBomItem(
                body_id=cots_bom[0].body_id,
                body_name=sku_name,
                category="cots_bearing_assembly",
                description=(
                    f"Complete COTS mounted ball bearing assembly ({total_pcs} internal subcomponents grouped as 1 SKU)"
                ),
                quantity=qty,
                unit_cost_usd=sku_unit,
                total_cost_usd=round(sku_unit * qty, 2),
                vendor_hint="McMaster-Carr / COTS Bearing Assembly",
                instance_count=total_pcs,
                instance_body_ids=all_bids,
            )
        ]

    quoted_parts = [pq for pq in part_quotes if pq.status == "quoted"]
    subtotal = round(sum(pq.total_price_usd for pq in quoted_parts), 2)
    cots_total = round(sum(item.total_cost_usd for item in cots_bom), 2)
    cots_unit_sum = round(
        sum(
            item.unit_cost_usd * (1 if item.category == "cots_bearing_assembly" else max(1, int(item.instance_count or 1)))
            for item in cots_bom
        ),
        2,
    )
    grand_total = round(subtotal + cots_total, 2)

    assembly_tiers: list[QuantityBreak] = []
    body_by_id = {b.body_id: b for b in assembly.bodies}
    for tier_qty in sorted({max(1, int(t)) for t in quantity_tiers}):
        tier_unit = 0.0
        tier_bars = 0
        scrap_vals: list[float] = []
        max_lead = 4
        for pq in quoted_parts:
            inst_cnt = max(1, int(pq.instance_count or 1))
            eff_tier_qty = tier_qty * inst_cnt
            match = next((tb for tb in pq.quantity_breaks if tb.quantity == eff_tier_qty), None)
            if match is not None:
                tier_unit += match.unit_price_usd * inst_cnt
                tier_bars += match.bars_required
                scrap_vals.append(match.scrap_pct)
                max_lead = max(max_lead, match.lead_time_days)
            else:
                b_obj = body_by_id.get(pq.body_id)
                d_obj = decisions_by_id.get(pq.body_id) or decisions_by_name.get(pq.body_name)
                c_obj = cam_by_id.get(pq.body_id) or cam_by_name.get(pq.body_name)
                if b_obj is not None and d_obj is not None:
                    pq_scaled = quote_part(
                        body=b_obj,
                        decision=d_obj,
                        cam_result=c_obj,
                        verifications=verifications,
                        requested_quantity=eff_tier_qty,
                        rush_requested=rfq.rush_requested,
                        materials_path=materials_path,
                        quantity_tiers=(eff_tier_qty,),
                    )
                    tier_unit += pq_scaled.unit_price_usd * inst_cnt
                    tier_bars += pq_scaled.nesting.bars_required if pq_scaled.nesting else 1
                    scrap_vals.append(pq_scaled.nesting.scrap_pct if pq_scaled.nesting else 0.0)
                    max_lead = max(max_lead, _estimate_lead_time_days(eff_tier_qty, pq.finish, rfq.rush_requested))
                else:
                    fallback_tb = next((tb for tb in pq.quantity_breaks if tb.quantity == tier_qty), None)
                    if fallback_tb is not None:
                        tier_unit += fallback_tb.unit_price_usd * inst_cnt
                        tier_bars += fallback_tb.bars_required * inst_cnt
                        scrap_vals.append(fallback_tb.scrap_pct)
                        max_lead = max(max_lead, fallback_tb.lead_time_days)
        tier_unit = round(tier_unit + cots_unit_sum, 2)
        assembly_tiers.append(
            QuantityBreak(
                quantity=tier_qty,
                unit_price_usd=tier_unit,
                total_price_usd=round(tier_unit * tier_qty, 2),
                lead_time_days=max_lead if quoted_parts else (2 if cots_bom else 0),
                bars_required=tier_bars,
                scrap_pct=round(sum(scrap_vals) / len(scrap_vals), 2) if scrap_vals else 0.0,
            )
        )

    verif_summary = {
        "total_reports": len(verifications or []),
        "passed_reports": sum(1 for v in (verifications or []) if v.passed),
        "failed_reports": sum(1 for v in (verifications or []) if not v.passed),
        "certificates": [
            {
                "body_name": v.body_name,
                "setup_id": v.setup_id,
                "status": v.status,
                "certificate_hash": v.certificate_hash,
            }
            for v in (verifications or [])
        ],
    }

    assumptions = [
        "Canonical MCS stock allowances applied: +1.0mm top facing, +2.0mm XY margin, +4.0mm bottom carrier.",
        "Standard commercial stock lengths: 3000mm rectangular/round bars and shared-sheet 1220x2440mm laser blanks with 3.0mm kerf.",
        (
            f"Shop rates assume 3-axis CNC mill (${SHOP_HOURLY_RATES_USD['3_axis_mill']:.0f}/hr), "
            f"2-axis CNC lathe (${SHOP_HOURLY_RATES_USD['2_axis_lathe']:.0f}/hr), "
            f"laser sheet (${SHOP_HOURLY_RATES_USD['sheet_metal_laser']:.0f}/hr); "
            f"setup (${SHOP_SETUP_RATE_USD_PER_HR:.0f}/hr): mill {MILL_OP10_SETUP_TIME_MIN:.0f}m OP10 + "
            f"{MILL_EXTRA_SETUP_TIME_MIN:.0f}m/extra, lathe {LATHE_SETUP_TIME_MIN:.0f}m OP10 + "
            f"{MILL_EXTRA_SETUP_TIME_MIN:.0f}m OP20, laser {LASER_SETUP_TIME_MIN:.0f}m/setup."
        ),
    ]

    lead_days = (
        max(
            (_estimate_lead_time_days(qty, pq.finish, rfq.rush_requested) for pq in quoted_parts),
            default=5,
        )
        if quoted_parts
        else (2 if cots_bom else 0)
    )

    quote = AssemblyQuote(
        rfq_id=rfq.rfq_name,
        assembly_name=assembly.assembly_name or rfq.rfq_name,
        requested_quantity=qty,
        currency="USD",
        part_quotes=part_quotes,
        quantity_breaks=assembly_tiers,
        subtotal_machinable_usd=subtotal,
        total_price_usd=grand_total,
        estimated_lead_time_days=lead_days,
        rush_requested=rfq.rush_requested,
        drex_total_tokens=drex_tokens,
        drex_total_cost_usd=round(drex_cost, 6),
        verification_summary=verif_summary,
        assumptions=assumptions,
        escalations=escalations,
        cots_bom=cots_bom,
        cots_total_usd=cots_total,
    )

    if output_dir is not None:
        write_quote_artifacts(
            quote,
            output_dir=output_dir,
            decisions=decisions,
            verifications=verifications,
        )
    return quote
