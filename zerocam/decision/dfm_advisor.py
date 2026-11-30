"""Actionable DFM redesign advisor with quantified 5-axis/EDM vs 3-axis VMC savings."""

from __future__ import annotations

import math

from zerocam.config import MILL_OP10_SETUP_TIME_MIN, SHOP_HOURLY_RATES_USD, SHOP_SETUP_RATE_USD_PER_HR
from zerocam.models import (
    BodyFeatures,
    DfmRedesignRecommendation,
    PartPolicyDecision,
)

# Material cost/density approximations for redesign economics (aligned with materials.json).
_MAT_DENSITY_G_CM3: dict[str, float] = {
    "AL6061-T6": 2.70,
    "AL7075-T6": 2.81,
    "AL5052-H32": 2.68,
    "SS304": 8.00,
    "SS316": 8.00,
    "STEEL1018": 7.87,
    "BRASS360": 8.49,
    "DELRIN_POM": 1.41,
}
_MAT_COST_USD_KG: dict[str, float] = {
    "AL6061-T6": 12.0,
    "AL7075-T6": 18.0,
    "AL5052-H32": 11.5,
    "SS304": 26.0,
    "SS316": 32.0,
    "STEEL1018": 9.5,
    "BRASS360": 24.0,
    "DELRIN_POM": 14.0,
}

_RATE_3AXIS_HR = SHOP_HOURLY_RATES_USD.get("3_axis_mill", 85.0)
_RATE_5AXIS_HR = 165.0
_RATE_EDM_HR = 145.0


def _estimate_3axis_redesigned_unit_cost(body: BodyFeatures, decision: PartPolicyDecision) -> float:
    """Estimate realistic 3-axis VMC unit cost after DFM redesign."""
    qty = max(1, int(decision.quantity or 1))
    bbox = body.mcs_bbox or body.bbox
    stock_cm3 = ((bbox.dx + 4.0) * (bbox.dy + 4.0) * (bbox.dz + 5.0)) / 1000.0
    part_cm3 = max(0.1, float(body.volume_mm3) / 1000.0)
    removed_cm3 = max(1.0, stock_cm3 - part_cm3)

    mat_id = decision.material_id or "AL6061-T6"
    density = _MAT_DENSITY_G_CM3.get(mat_id, 2.70)
    usd_kg = _MAT_COST_USD_KG.get(mat_id, 12.0)
    mat_cost = max(2.5, (stock_cm3 * density / 1000.0) * usd_kg * 1.15)

    # 3-axis VMC setup amortized over qty + realistic cycle time scaled by removed volume.
    setup_cost = ((MILL_OP10_SETUP_TIME_MIN / 60.0) * SHOP_SETUP_RATE_USD_PER_HR) / qty
    is_hard = mat_id.startswith("SS") or mat_id.startswith("STEEL")
    mrr_cm3_min = 6.0 if is_hard else 18.0
    cycle_min = max(4.0, min(35.0, 2.5 + removed_cm3 / mrr_cm3_min))
    machining_cost = (cycle_min / 60.0) * _RATE_3AXIS_HR
    inspection_and_overhead = 6.0 + 0.15 * (mat_cost + machining_cost)
    return round(mat_cost + setup_cost + machining_cost + inspection_and_overhead, 2)


def generate_dfm_redesign_recommendations(
    body: BodyFeatures,
    decision: PartPolicyDecision,
) -> list[DfmRedesignRecommendation]:
    """Generate concrete geometric redesign fixes and $/unit savings for unmachinable custom parts."""
    if decision.is_cots:
        return []
    is_unmachinable = (
        not decision.is_machinable
        or (decision.process or "").startswith("unmachinable")
        or decision.part_category == "custom_unmachinable"
    )
    if not is_unmachinable:
        return []

    qty = max(1, int(decision.quantity or 1))
    base_3axis = _estimate_3axis_redesigned_unit_cost(body, decision)
    recs: list[DfmRedesignRecommendation] = []

    if decision.process == "unsupported_sheet_metal_bending" or (
        body.sheet_metal.is_sheet_metal and body.sheet_metal.bend_count >= 1
    ):
        bends = max(1, int(body.sheet_metal.bend_count))
        t_mm = float(body.sheet_metal.thickness_mm or 2.0)
        flat_laser_cost = round(max(12.0, (base_3axis * 0.35) + bends * 4.5), 2)
        custom_hogout_cost = round(max(flat_laser_cost + 48.0, base_3axis * 1.45), 2)
        return [
            DfmRedesignRecommendation(
                feature_id="sheet_metal_bends",
                issue=(
                    f"Bent sheet-metal geometry (t={t_mm:.1f}mm, {bends} bend(s)) cannot be machined flat "
                    f"on fiber laser or 3-axis mill without press-brake forming."
                ),
                recommended_change=(
                    "Supply a 2D flat-pattern DXF with bend-deduction lines for fiber-laser cutting + "
                    "press-brake forming, or redesign into bolted flat laser-cut plates."
                ),
                current_process="3_axis_hogout_from_solid",
                target_process="laser_sheet_metal + press_brake",
                current_unit_cost_usd=custom_hogout_cost,
                redesigned_unit_cost_usd=flat_laser_cost,
                estimated_savings_usd_per_unit=round(custom_hogout_cost - flat_laser_cost, 2),
            )
        ]

    # 1. Extreme depth-to-radius pockets (D:R >= 10:1 -> sinker EDM / micro-tooling trap).
    extreme_pockets = [
        p
        for p in body.pockets
        if (
            p.depth_to_radius_ratio is not None and p.depth_to_radius_ratio >= 10.0
        )
        or (
            p.min_corner_radius_mm is not None
            and p.min_corner_radius_mm > 0.0
            and (p.depth_mm / p.min_corner_radius_mm) >= 10.0
        )
        or (
            p.depth_to_width_ratio is not None and p.depth_to_width_ratio >= 10.0
        )
    ]
    if extreme_pockets:
        worst = max(
            extreme_pockets,
            key=lambda p: (
                p.depth_to_radius_ratio
                if p.depth_to_radius_ratio is not None
                else (
                    p.depth_mm / max(0.05, p.min_corner_radius_mm)
                    if (p.min_corner_radius_mm is not None and p.min_corner_radius_mm > 0.0)
                    else 2.0 * float(p.depth_to_width_ratio or 0.0)
                )
            ),
        )
        cur_r = round(float(worst.min_corner_radius_mm or body.min_internal_corner_radius_mm or (0.5 * (worst.width_mm or 1.0)) or 0.5), 2)
        depth = round(float(worst.depth_mm), 1)
        cur_dr = round(
            float(worst.depth_to_radius_ratio or (2.0 * worst.depth_to_width_ratio if worst.depth_to_width_ratio else depth / max(0.05, cur_r))),
            1,
        )
        # Target standard carbide endmill radius keeping D:R <= 5:1 and R >= 3.0mm.
        target_r = round(max(3.0, math.ceil((depth / 5.0) * 2.0) / 2.0), 1)
        endmill_d = round(target_r * 2.0, 1)
        new_dr = round(depth / target_r, 1)

        # Sinker EDM electrode fabrication ($220) + EDM setup ($145) amortized + burn time per part.
        edm_setup_per_unit = (220.0 + 145.0) / qty
        edm_burn_per_unit = max(35.0, (depth * 0.9 / 60.0) * _RATE_EDM_HR)
        current_cost = round(base_3axis + edm_setup_per_unit + edm_burn_per_unit, 2)
        savings = round(current_cost - base_3axis, 2)
        recs.append(
            DfmRedesignRecommendation(
                feature_id=worst.pocket_id or "pocket_deep_corner",
                issue=(
                    f"Deep narrow pocket corner radius R={cur_r:g}mm at depth {depth:g}mm "
                    f"(D:R = {cur_dr:g}:1 >= 10:1 hard limit) cannot be milled without chatter/breakage; "
                    f"requires sinker EDM."
                ),
                recommended_change=(
                    f"Increase internal pocket corner radius from {cur_r:g}mm to >={target_r:g}mm "
                    f"(or reduce pocket depth) to achieve D:R={new_dr:g}:1 using a standard "
                    f"Ø{endmill_d:g}mm carbide endmill on a 3-axis VMC."
                ),
                current_process="sinker_edm_or_5axis",
                target_process="cnc_3axis_mill",
                current_unit_cost_usd=current_cost,
                redesigned_unit_cost_usd=base_3axis,
                estimated_savings_usd_per_unit=savings,
            )
        )
    elif body.max_depth_to_radius_ratio is not None and body.max_depth_to_radius_ratio >= 10.0:
        cur_r = round(float(body.min_internal_corner_radius_mm or 0.5), 2)
        cur_dr = round(float(body.max_depth_to_radius_ratio), 1)
        target_r = round(max(3.0, cur_r * 6.0), 1)
        edm_premium = round((340.0 / qty) + 42.0, 2)
        current_cost = round(base_3axis + edm_premium, 2)
        recs.append(
            DfmRedesignRecommendation(
                feature_id="internal_corner_dr",
                issue=f"Internal pocket corner D:R = {cur_dr:g}:1 (R={cur_r:g}mm) exceeds 3-axis 10:1 limit.",
                recommended_change=(
                    f"Increase internal corner radius from {cur_r:g}mm to >={target_r:g}mm "
                    f"for standard Ø{target_r * 2.0:g}mm 3-axis endmill clearance."
                ),
                current_process="sinker_edm_or_5axis",
                target_process="cnc_3axis_mill",
                current_unit_cost_usd=current_cost,
                redesigned_unit_cost_usd=base_3axis,
                estimated_savings_usd_per_unit=round(current_cost - base_3axis, 2),
            )
        )

    # 2. Trapped internal undercuts / overhanging cavities.
    if body.undercuts:
        first_uc = body.undercuts[0]
        uc_count = len(body.undercuts)
        neck_note = ""
        if first_uc.neck_width_mm and first_uc.cavity_width_mm:
            neck_note = (
                f" (entry neck {first_uc.neck_width_mm:.1f}mm < cavity width "
                f"{first_uc.cavity_width_mm:.1f}mm)"
            )
        # 5-axis programming/setup ($240) + multi-axis run premium vs 2-piece bolted 3-axis VMC.
        redesigned_split_cost = round(base_3axis * 1.18, 2)
        five_axis_premium = round((260.0 / qty) + (0.45 * _RATE_5AXIS_HR), 2)
        current_cost = round(base_3axis + five_axis_premium, 2)
        if current_cost <= redesigned_split_cost:
            current_cost = round(redesigned_split_cost + 45.0, 2)
        recs.append(
            DfmRedesignRecommendation(
                feature_id=first_uc.undercut_id or "internal_undercut",
                issue=(
                    f"{uc_count} trapped internal undercut(s) blocked from all 6 cardinal 3-axis "
                    f"directions{neck_note}: {first_uc.description or 'overhanging internal cavity'}."
                ),
                recommended_change=(
                    "Split housing into a 2-piece bolted assembly along the internal cavity plane, "
                    "or widen the top entry opening to match the internal cavity width so all walls "
                    "are line-of-sight accessible on a 3-axis VMC."
                ),
                current_process="5_axis_or_edm",
                target_process="cnc_3axis_mill",
                current_unit_cost_usd=current_cost,
                redesigned_unit_cost_usd=redesigned_split_cost,
                estimated_savings_usd_per_unit=round(current_cost - redesigned_split_cost, 2),
            )
        )

    # 3. Non-orthogonal angled 5-axis holes / ports.
    angled_holes = [h for h in body.holes if h.is_angled]
    if angled_holes or "ANGLED_5AXIS_FEATURE" in (body.dfm_geometric_flags or []):
        max_tilt = max((float(h.tilt_from_cardinal_deg) for h in angled_holes), default=45.0)
        count = len(angled_holes) or 1
        dia_note = (
            f" (Ø{angled_holes[0].diameter_mm:.1f}mm)" if angled_holes else ""
        )
        # 5-axis trunnion setup ($225) + 5-axis cycle vs indexed 3-axis OP10/OP20 (+15min setup).
        redesigned_indexed = round(base_3axis + ((15.0 / 60.0) * SHOP_SETUP_RATE_USD_PER_HR) / qty, 2)
        five_axis_cost = round(base_3axis + (225.0 / qty) + (0.35 * _RATE_5AXIS_HR), 2)
        if five_axis_cost <= redesigned_indexed:
            five_axis_cost = round(redesigned_indexed + 40.0, 2)
        recs.append(
            DfmRedesignRecommendation(
                feature_id=angled_holes[0].hole_id if angled_holes else "angled_5axis_holes",
                issue=(
                    f"{count} non-orthogonal angled hole(s){dia_note} tilted {max_tilt:.1f} deg "
                    f"from cardinal axes require 5-axis trunnion indexing or custom sine-plate fixturing."
                ),
                recommended_change=(
                    f"Re-orient the {max_tilt:.0f}-deg angled port(s) to cardinal axes (+Z/-Z/+X/-X/+Y/-Y) "
                    f"or replace angled fluid passages with orthogonal cross-drilled bores + threaded pipe plugs "
                    f"for standard 3-axis VMC setups."
                ),
                current_process="5_axis_cnc",
                target_process="cnc_3axis_mill",
                current_unit_cost_usd=five_axis_cost,
                redesigned_unit_cost_usd=redesigned_indexed,
                estimated_savings_usd_per_unit=round(five_axis_cost - redesigned_indexed, 2),
            )
        )

    # 4. General fallback if unmachinable for another reason (e.g., Drex-flagged complex cavity).
    if not recs:
        reason_summary = "; ".join(decision.dfm_reasons[:2]) or "Complex geometry requires 5-axis or EDM"
        current_cost = round(base_3axis + (240.0 / qty) + 55.0, 2)
        recs.append(
            DfmRedesignRecommendation(
                feature_id="general_dfm",
                issue=reason_summary,
                recommended_change=(
                    "Simplify inaccessible internal features to orthogonal 3-axis pockets/holes "
                    "with corner radii >= 3.0mm and D:R <= 5:1."
                ),
                current_process="5_axis_or_edm",
                target_process="cnc_3axis_mill",
                current_unit_cost_usd=current_cost,
                redesigned_unit_cost_usd=base_3axis,
                estimated_savings_usd_per_unit=round(current_cost - base_3axis, 2),
            )
        )

    return recs
