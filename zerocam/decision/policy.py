"""Deterministic engineering policy engine combining B-Rep invariants and Drex reasoning."""

from __future__ import annotations

import math
import re
from typing import Any

from zerocam.config import TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM
from zerocam.decision.dfm_advisor import generate_dfm_redesign_recommendations
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    DrexBodyDecision,
    DrexQuestionResult,
    PartPolicyDecision,
    RfqBundle,
)

# Canonical material IDs matching zerocam/cam/materials.json
MATERIAL_ID_MAP: dict[str, tuple[str, str]] = {
    "al_6061": ("AL6061-T6", "6061-T6 Aluminum"),
    "al_7075": ("AL7075-T6", "7075-T6 Aluminum"),
    "al_5052": ("AL5052-H32", "5052-H32 Aluminum"),
    "ss_304": ("SS304", "304 Stainless Steel"),
    "ss_316": ("SS316", "316 Stainless Steel"),
    "mild_steel_1018": ("STEEL1018", "1018 Mild Steel"),
    "brass_360": ("BRASS360", "360 Brass"),
    "delrin_pom": ("DELRIN_POM", "Delrin / Acetal (POM)"),
}

_HINT_TO_CANONICAL_MATERIAL: dict[str, str] = {
    "6061-t6 aluminum": "al_6061",
    "al6061-t6": "al_6061",
    "al6061": "al_6061",
    "al 6061": "al_6061",
    "6061-t6": "al_6061",
    "6061": "al_6061",
    "7075-t6 aluminum": "al_7075",
    "al7075-t6": "al_7075",
    "al7075": "al_7075",
    "al 7075": "al_7075",
    "7075-t6": "al_7075",
    "7075": "al_7075",
    "5052-h32 aluminum": "al_5052",
    "al5052-h32": "al_5052",
    "al5052": "al_5052",
    "al 5052": "al_5052",
    "5052-h32": "al_5052",
    "5052": "al_5052",
    "5052 aluminum": "al_5052",
    "aluminum 5052": "al_5052",
    "304 stainless steel": "ss_304",
    "ss304": "ss_304",
    "ss 304": "ss_304",
    "304": "ss_304",
    "316 stainless steel": "ss_316",
    "ss316": "ss_316",
    "ss 316": "ss_316",
    "316": "ss_316",
    "1018 mild steel": "mild_steel_1018",
    "steel1018": "mild_steel_1018",
    "1018": "mild_steel_1018",
    "brass": "brass_360",
    "brass360": "brass_360",
    "360 brass": "brass_360",
    "delrin": "delrin_pom",
    "acetal": "delrin_pom",
    "pom": "delrin_pom",
    "delrin_pom": "delrin_pom",
}
_GENERIC_MATERIAL_HINTS: set[str] = {
    "aluminum",
    "stainless steel",
    "steel",
    "plastic",
    "polymer",
}
_UNSUPPORTED_MATERIAL_RE = re.compile(
    r"(?i)\b(?:inconel|titanium|ti[\s-]*6al[\s-]*4v|4140|17-4\s*ph|peek|uhmw|hastelloy|monel)\b"
)
_THREAD_RE = re.compile(r"(?i)\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*(\d+(?:\.\d+)?))?(?:\s*-\s*\d[GHgh])?\b")

PROCESS_CANONICAL_MAP: dict[str, str] = {
    "cnc_3axis_mill": "cnc_3axis_mill",
    "3_axis_mill": "cnc_3axis_mill",
    "cnc_3plus2_mill": "3plus2_indexed_5axis",
    "3plus2_indexed_5axis": "3plus2_indexed_5axis",
    "5axis_3plus2": "3plus2_indexed_5axis",
    "cnc_2axis_lathe": "cnc_2axis_lathe",
    "2_axis_lathe": "cnc_2axis_lathe",
    "cnc_mill_turn": "cnc_mill_turn",
    "laser_sheet_metal": "laser_sheet_metal",
    "sheet_metal_laser": "laser_sheet_metal",
    "unsupported_sheet_metal_bending": "unsupported_sheet_metal_bending",
    "cots_purchased": "cots_purchased",
    "unmachinable_requires_5axis_or_edm": "unmachinable_requires_5axis_or_edm",
    "unmachinable": "unmachinable_requires_5axis_or_edm",
}
_RFQ_3PLUS2_RE = re.compile(
    r"(?i)\b(?:3\s*\+\s*2|indexed\s+5[\s-]*axis|5[\s-]*axis\s+indexed|single\s+(?:vise\s+)?clamping|trunnion)\b"
)

PROCESS_CONFIDENCE_THRESHOLD = 0.70
NOUL_ESCALATION_THRESHOLD = 0.65
COTS_CONFIDENCE_THRESHOLD = 0.65
DEPTH_TO_RADIUS_WARNING_THRESHOLD = 6.0
DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD = 10.0

_AXIS_SETUP_SUFFIX: dict[str, str] = {
    "+Z": "TOP",
    "-Z": "BOTTOM",
    "+X": "SIDE_PX",
    "-X": "SIDE_NX",
    "+Y": "SIDE_PY",
    "-Y": "SIDE_NY",
}
_CARDINAL_AXES: tuple[str, ...] = ("+Z", "-Z", "+X", "-X", "+Y", "-Y")
_TIGHT_TOL_VALUE_RE = re.compile(r"(?:±|\+/-)\s*(0?\.\d+)\s*mm", re.I)


def _classify_cots_part(
    body: BodyFeatures,
    drex: DrexBodyDecision,
) -> tuple[bool, str, float]:
    """Combine deterministic B-Rep COTS hints and Drex classification into (is_cots, category, unit_cost)."""
    hints_low = [h.strip().lower() for h in (body.cots_signature_hints or []) if h and h.strip()]
    flags_set = set(body.dfm_geometric_flags or [])
    name_low = (body.name or "").lower()

    # 1. Deterministic B-Rep COTS signature hints (authoritative).
    if hints_low:
        joined = " ".join(hints_low)
        if "bearing_ball" in joined or "steel_ball" in joined:
            return True, "cots_bearing_or_ball", 1.20
        if "stamped_bearing_housing" in joined or "pillow_block" in joined:
            return True, "cots_bearing_or_ball", 6.50
        if "rivet" in joined:
            return True, "cots_fastener_or_pin", 0.45
        if "coil_spring" in joined:
            return True, "cots_spring", 0.60
        if any(k in joined for k in ("bearing", "raceway", "race")):
            if "cage" in joined or "retainer" in joined:
                return True, "cots_bearing_or_ball", 1.20
            return True, "cots_bearing_or_ball", 8.50
        if "nut" in joined and "knurled" not in joined:
            return True, "cots_fastener_or_pin", 0.25
        if any(
            k in joined
            for k in ("fastener", "screw", "shcs", "set_screw", "bolt", "nut", "pin", "knurled_fastener")
        ):
            return True, "cots_fastener_or_pin", 0.45
        if any(k in joined for k in ("washer", "seal", "oring", "o_ring", "retaining_ring", "snap_ring")):
            return True, "cots_seal_or_ring", 0.75
        return True, "cots_fastener_or_pin", 1.20

    # 2. Deterministic external-thread small fastener fallback (e.g., SHCS / set screws even before hint sync).
    has_internal_threads = any(th.is_internal for th in (body.threaded_holes or []))
    # Fasteners are rotational bodies; a block or bracket with a modelled threaded boss is a custom part.
    ext = sorted((float(body.bbox.dx), float(body.bbox.dy), float(body.bbox.dz)))
    is_rotational_body = (
        bool(body.is_rotationally_symmetric)
        or float(body.rotational_symmetry_score or 0.0) >= 0.5
        or ext[1] <= 1.25 * max(1e-6, ext[0])
    )
    if not has_internal_threads and "MODELED_HELICAL_THREADS" in flags_set and is_rotational_body:
        if "KNURLED_EXTERIOR_SURFACE" in flags_set or "EXTERNAL_HELICAL_THREADS" in flags_set:
            return True, "cots_fastener_or_pin", 0.45
        if body.volume_mm3 < 250.0 and len(body.holes) == 0:
            return True, "cots_fastener_or_pin", 0.45

    # 3. Drex multimodal COTS classification (guarded against overriding explicit custom drawing parts).
    drex_cat = (drex.part_category or "").strip().lower()
    drex_cots_p = max(float(drex.cots_probability or 0.0), _noul_prob(drex, "cots_hardware"))
    has_custom_drawing_callouts = bool(
        drex.tolerances_detected or drex.surface_finish_ra_um is not None or drex.thread_callouts
    )
    if drex_cat.startswith("cots_") and drex_cots_p >= COTS_CONFIDENCE_THRESHOLD:
        if not has_custom_drawing_callouts or drex_cots_p >= 0.85:
            if drex_cat == "cots_bearing_or_ball":
                unit_cost = 1.20 if ("ball" in name_low and body.volume_mm3 < 1500.0) else 8.50
                return True, "cots_bearing_or_ball", unit_cost
            if drex_cat == "cots_fastener_or_pin":
                return True, "cots_fastener_or_pin", 0.45
            if drex_cat == "cots_seal_or_ring":
                return True, "cots_seal_or_ring", 0.75
            return True, drex_cat, 1.20

    return False, "custom_machined", 0.0


def _find_question(drex: DrexBodyDecision, question_id: str) -> DrexQuestionResult | None:
    target = question_id.strip().lower()
    for q in drex.questions:
        if q.question_id.strip().lower() == target or q.criterion.strip().lower() == target:
            return q
    return None


def _noul_prob(drex: DrexBodyDecision, question_id: str) -> float:
    q = _find_question(drex, question_id)
    if q is None:
        return 0.0
    if q.probability is not None:
        return float(q.probability)
    if q.verdict and q.verdict.strip().lower() in ("yes", "true") and q.confidence is not None:
        return float(q.confidence)
    return 0.0


def _top_choice(
    probs: dict[str, float],
    fallback_label: str | None = None,
    q_result: DrexQuestionResult | None = None,
) -> tuple[str, float, float | None]:
    """Return `(top_label, top_probability, question_confidence)`."""
    q_conf = q_result.confidence if q_result is not None else None
    if probs:
        top_label = max(probs, key=lambda k: probs[k])
        top_prob = float(probs[top_label])
        return top_label, top_prob, q_conf
    if fallback_label:
        inferred_prob = (
            float(q_result.probability)
            if q_result is not None and q_result.probability is not None
            else (float(q_conf) if q_conf is not None else 1.0)
        )
        return fallback_label, inferred_prob, q_conf
    return "", 0.0, q_conf


def _effective_max_depth_to_radius(body: BodyFeatures) -> float | None:
    candidates: list[float] = []
    if body.max_depth_to_radius_ratio is not None:
        candidates.append(float(body.max_depth_to_radius_ratio))
    for pocket in body.pockets:
        if pocket.depth_to_radius_ratio is not None:
            candidates.append(float(pocket.depth_to_radius_ratio))
        elif pocket.min_corner_radius_mm is not None and pocket.min_corner_radius_mm > 0.0:
            candidates.append(float(pocket.depth_mm) / float(pocket.min_corner_radius_mm))
        elif pocket.depth_to_width_ratio is not None and float(pocket.depth_to_width_ratio) >= DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD:
            candidates.append(2.0 * float(pocket.depth_to_width_ratio))
    return max(candidates) if candidates else None


def _lathe_requires_rear_flip(body: BodyFeatures) -> bool:
    """Return True when turned OD drops >=0.1mm behind an intermediate max-OD flange over >=1.5mm."""
    pts = sorted(
        [(float(z), float(r)) for z, r in (body.lathe_profile_radii_mm or [])],
        key=lambda item: -item[0],
    )
    if len(pts) < 3:
        return False
    max_r = max(r for _, r in pts)
    max_r_zs = [z for z, r in pts if r >= max_r - 0.05]
    if not max_r_zs:
        return False
    z_last_max = min(max_r_zs)
    rear_pts = [(z, r) for z, r in pts if z < z_last_max - 1e-4 and r < max_r - 0.1]
    if not rear_pts:
        return False
    return abs(min(z for z, _ in rear_pts) - z_last_max) >= 1.5


def _resolve_setups(body: BodyFeatures, process: str, is_machinable: bool) -> list[str]:
    if not is_machinable or process.startswith("unmachinable") or process == "cots_purchased":
        return []
    if process in ("3plus2_indexed_5axis", "cnc_3plus2_mill"):
        return ["OP10_3PLUS2"]
    if process in ("cnc_3axis_mill", "3_axis_mill"):
        orientations: list[str] = []
        rec_raw = [
            a for a in (getattr(body, "recommended_setup_orientations", None) or [])
            if a in _AXIS_SETUP_SUFFIX
        ]
        if len(rec_raw) > 1 or (len(rec_raw) == 1 and rec_raw[0] != "+Z"):
            orientations = list(dict.fromkeys(rec_raw))
        else:
            orientations = ["+Z"]
            has_bottom_features = any(
                "-Z" in (h.accessible_from or []) and "+Z" not in (h.accessible_from or [])
                for h in body.holes
            ) or any(
                "-Z" in (p.accessible_from or []) and "+Z" not in (p.accessible_from or [])
                for p in body.pockets
            )
            if body.requires_multi_setup and "-Z" in (body.accessible_setup_axes or []):
                orientations.append("-Z")
            elif has_bottom_features:
                orientations.append("-Z")

            # Greedily cover orthogonal side-only features (+X/-X/+Y/-Y) with minimal cardinal setups.
            uncovered_sets: list[set[str]] = []
            for h in body.holes:
                if getattr(h, "is_angled", False):
                    continue
                axes = {a for a in (h.accessible_from or []) if a in _AXIS_SETUP_SUFFIX}
                if axes and not (axes & set(orientations)):
                    uncovered_sets.append(axes)
            for th in (body.threaded_holes or []):
                if not th.is_internal:
                    continue
                axes = {a for a in (th.accessible_from or []) if a in _AXIS_SETUP_SUFFIX}
                if axes and not (axes & set(orientations)):
                    uncovered_sets.append(axes)
            for p in body.pockets:
                axes = {a for a in (p.accessible_from or []) if a in _AXIS_SETUP_SUFFIX}
                if axes and not (axes & set(orientations)):
                    uncovered_sets.append(axes)

            while uncovered_sets and len(orientations) < 4:
                counts = {
                    ax: sum(1 for s in uncovered_sets if ax in s)
                    for ax in _CARDINAL_AXES
                    if ax not in orientations
                }
                best_ax = max(counts, key=lambda ax: counts[ax])
                if counts[best_ax] <= 0:
                    break
                orientations.append(best_ax)
                uncovered_sets = [s for s in uncovered_sets if best_ax not in s]

        orientations = list(dict.fromkeys(orientations))[:4]
        return [
            f"OP{(idx + 1) * 10}_{_AXIS_SETUP_SUFFIX.get(ax, 'SIDE')}"
            for idx, ax in enumerate(orientations)
        ]
    if process in ("cnc_2axis_lathe", "2_axis_lathe") and _lathe_requires_rear_flip(body):
        return ["OP10_LATHE", "OP20_LATHE_FLIP"]
    return ["OP10_PRIMARY"]


_METRIC_PITCH_DEFAULTS: dict[float, float] = {
    3.0: 0.5,
    4.0: 0.7,
    5.0: 0.8,
    6.0: 1.0,
    8.0: 1.25,
    10.0: 1.5,
    12.0: 1.75,
}


def _extract_canonical_threads(text: str) -> list[str]:
    found: list[str] = []
    for m in _THREAD_RE.finditer(text or ""):
        major = float(m.group(1))
        if major < 2.0 or major > 40.0:
            continue
        pitch = float(m.group(2)) if m.group(2) else _METRIC_PITCH_DEFAULTS.get(round(major, 1))
        if pitch is None:
            continue
        tag = f"M{major:g}x{pitch:g}-6H"
        if tag not in found:
            found.append(tag)
    return found


def _build_thread_specs_metadata(
    thread_callouts: list[str], body: BodyFeatures
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for callout in thread_callouts:
        m = _THREAD_RE.search(callout)
        if not m:
            continue
        major = float(m.group(1))
        pitch = float(m.group(2)) if m.group(2) else _METRIC_PITCH_DEFAULTS.get(round(major, 1), 1.0)
        tap_drill = round(max(0.5, major - pitch), 2)
        matched = sum(
            1
            for h in body.holes
            if h.counterbore_diameter_mm is None
            and min(abs(h.diameter_mm - tap_drill), abs(h.diameter_mm - major)) <= 0.45
        )
        specs.append(
            {
                "callout": callout,
                "major_dia_mm": major,
                "pitch_mm": pitch,
                "tap_drill_mm": tap_drill,
                "matched_hole_count": matched,
            }
        )
    return specs


def _body_needs_auto_3plus2(body: BodyFeatures) -> bool:
    """Return True when B-Rep geometry requires or strongly benefits from 3+2 indexed 5-axis."""
    if body.is_rotationally_symmetric:
        return False
    if body.sheet_metal.is_sheet_metal and body.sheet_metal.bend_count >= 1:
        return False
    if getattr(body, "has_true_internal_undercut", False):
        return False
    true_undercuts = [u for u in (body.undercuts or []) if not getattr(u, "is_reachable_3plus2", False)]
    if true_undercuts:
        return False
    max_dr = _effective_max_depth_to_radius(body)
    if max_dr is not None and max_dr >= DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD:
        return False

    _CARDINAL_LABELS = {"+Z", "-Z", "+X", "-X", "+Y", "-Y"}
    non_cardinal_labels = {
        str(p.get("label", ""))
        for p in (body.indexed_orientations_3plus2 or [])
        if str(p.get("label", "")) and str(p.get("label", "")) not in _CARDINAL_LABELS
    }

    # Flat sheet metal (bend_count == 0): auto-3+2 ONLY for >= 2 distinct non-cardinal bevel/wall orientations
    if body.sheet_metal.is_sheet_metal:
        return len(non_cardinal_labels) >= 2

    if any(h.is_angled for h in (body.holes or [])):
        return True

    if non_cardinal_labels:
        return True

    # Non-cardinal planar faces (single face >= 120 mm^2 OR nz >= -0.42 co-normal sum >= 50 mm^2,
    # excluding small <50mm^2 45-deg edge-break chamfers).
    co_normal_cos = math.cos(math.radians(2.5))
    tilted_groups: list[dict[str, Any]] = []
    for f in (body.planar_faces or []):
        if f.orientation != "other" or not f.normal or len(f.normal) < 3:
            continue
        area = float(f.area_mm2)
        if area >= 120.0:
            return True
        if area < 2.0:
            continue
        rx, ry, rz = float(f.normal[0]), float(f.normal[1]), float(f.normal[2])
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        if norm < 1e-9:
            continue
        nx, ny, nz = rx / norm, ry / norm, rz / norm
        if nz < -0.42:
            continue
        max_abs = max(abs(nx), abs(ny), abs(nz))
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, max_abs))))
        if tilt_deg <= 5.2:
            continue
        if (42.5 - 1e-6) <= tilt_deg <= (47.5 + 1e-6) and area < 50.0:
            continue
        if area >= 50.0:
            return True
        matched_grp = None
        for grp in tilted_groups:
            ux, uy, uz = grp["unit"]
            if (ux * nx + uy * ny + uz * nz) >= co_normal_cos:
                matched_grp = grp
                break
        if matched_grp is None:
            tilted_groups.append(
                {
                    "unit": (nx, ny, nz),
                    "sum_vec": [nx * area, ny * area, nz * area],
                    "sum_area": area,
                }
            )
        else:
            sx = matched_grp["sum_vec"][0] + nx * area
            sy = matched_grp["sum_vec"][1] + ny * area
            sz = matched_grp["sum_vec"][2] + nz * area
            matched_grp["sum_vec"] = [sx, sy, sz]
            matched_grp["sum_area"] += area
            snorm = math.sqrt(sx * sx + sy * sy + sz * sz)
            if snorm >= 1e-9:
                matched_grp["unit"] = (sx / snorm, sy / snorm, sz / snorm)
    if any(grp["sum_area"] >= 50.0 for grp in tilted_groups):
        return True

    return False


def _append_unique(items: list[str], value: str) -> None:
    cleaned = value.strip() if value else ""
    if cleaned and cleaned not in items:
        items.append(cleaned)


def evaluate_part_policy(
    body: BodyFeatures,
    drex: DrexBodyDecision,
    rfq: RfqBundle,
    *,
    assembly_body_count: int = 1,
) -> PartPolicyDecision:
    """Apply deterministic manufacturing policy rules over Drex probabilities + B-Rep geometry."""
    dfm_reasons: list[str] = []
    escalations: list[str] = []
    policy_rules_triggered: list[str] = []
    drawing_callouts_injected: list[str] = []
    injected_cam_modifiers: dict[str, Any] = {}

    rfq_text_low = (rfq.raw_email_text or "").lower()
    rfq_requests_3plus2 = bool(_RFQ_3PLUS2_RE.search(rfq.raw_email_text or ""))

    drex_model_used = (drex.drex_model_used or "").strip()
    if not drex_model_used:
        drex_model_used = next(
            (q.telemetry.model for q in drex.questions if q.telemetry is not None and q.telemetry.model),
            "",
        )
    if drex_model_used:
        injected_cam_modifiers["drex_model_used"] = drex_model_used

    # 0. COTS hardware gate: COTS components are purchased BOM items, NEVER custom DFM rejections.
    #    If the RFQ explicitly requests 3+2 on a single-body part or names this body, treat as custom 3+2.
    bypass_cots_for_3plus2 = rfq_requests_3plus2 and (
        assembly_body_count <= 1 or ((body.name or "").strip().lower() in rfq_text_low)
    )
    is_cots, cots_category, cots_unit_cost = _classify_cots_part(body, drex)
    if is_cots and not bypass_cots_for_3plus2:
        _append_unique(policy_rules_triggered, "COTS_HARDWARE_CLASSIFIED")
        return PartPolicyDecision(
            body_id=body.body_id,
            body_name=body.name,
            process="cots_purchased",
            is_machinable=False,
            material_id="STEEL1018",
            material_name="COTS Standard Hardware",
            finish="as_machined",
            quantity=max(1, int(rfq.requested_quantity)) * max(1, int(getattr(body, "instance_count", 1) or 1)),
            setup_count=0,
            setups=[],
            dfm_reasons=[],
            escalations=[],
            requires_human_review=False,
            escalation_required=False,
            injected_cam_modifiers=injected_cam_modifiers,
            drex_decision=drex,
            policy_rules_triggered=policy_rules_triggered,
            part_category=cots_category,
            is_cots=True,
            cots_unit_cost_usd=round(float(cots_unit_cost), 2),
            matched_drawing_page=drex.matched_drawing_page,
            redesign_recommendations=[],
        )

    escalation_required = False
    is_machinable = True
    bent_sheet_metal = bool(body.sheet_metal.is_sheet_metal and body.sheet_metal.bend_count >= 1)

    # 1. Process selection and confidence gate (< 0.70 triggers escalation).
    q_process = _find_question(drex, "process")
    raw_process, proc_prob, proc_conf = _top_choice(
        drex.process_probabilities,
        fallback_label=drex.recommended_process,
        q_result=q_process,
    )
    process = PROCESS_CANONICAL_MAP.get(raw_process, raw_process or "cnc_3axis_mill")

    if bent_sheet_metal and not rfq_requests_3plus2:
        process = "unsupported_sheet_metal_bending"
        is_machinable = False
        escalation_required = True
        bends = max(1, int(body.sheet_metal.bend_count))
        t_mm = float(body.sheet_metal.thickness_mm or 2.0)
        _append_unique(
            dfm_reasons,
            f"Bent sheet-metal bracket (t={t_mm:.1f}mm, {bends} bend(s)) requires press-brake forming / flat-pattern unfolding (unsupported_sheet_metal_bending)",
        )
        _append_unique(
            escalations,
            f"Unsupported on flat-laser/3-axis CNC: {bends}-bend sheet-metal geometry requires press-brake forming",
        )
        _append_unique(policy_rules_triggered, "UNSUPPORTED_SHEET_METAL_BENDING")
    else:
        effective_proc_conf = proc_prob
        if proc_conf is not None and drex.process_probabilities:
            effective_proc_conf = min(proc_prob, proc_conf)

        if not raw_process or effective_proc_conf < PROCESS_CONFIDENCE_THRESHOLD:
            escalation_required = True
            _append_unique(
                escalations,
                f"Low process classification confidence ({effective_proc_conf:.2f} < {PROCESS_CONFIDENCE_THRESHOLD:.2f})",
            )
            _append_unique(policy_rules_triggered, "LOW_PROCESS_CONFIDENCE")

        if process.startswith("unmachinable"):
            is_machinable = False
            escalation_required = True
            _append_unique(dfm_reasons, "Drex classified geometry as unmachinable on 3-axis/lathe/laser")
            _append_unique(escalations, "Process classified as unmachinable; requires 5-axis, EDM, or DFM redesign")
            _append_unique(policy_rules_triggered, "DREX_UNMACHINABLE_PROCESS")

    # 2. Material resolution & explicit hint / unrecognized escalation.
    q_material = _find_question(drex, "material")
    raw_material, _, _ = _top_choice(
        drex.material_probabilities,
        fallback_label=drex.inferred_material or "unspecified",
        q_result=q_material,
    )
    specific_hints = [
        h.strip()
        for h in (rfq.material_hints or [])
        if h.strip() and h.strip().lower() not in _GENERIC_MATERIAL_HINTS
    ]
    unrecognized_hints = [
        h for h in specific_hints if h.lower() not in _HINT_TO_CANONICAL_MATERIAL
    ]
    mapped_specific = [
        _HINT_TO_CANONICAL_MATERIAL[h.lower()]
        for h in specific_hints
        if h.lower() in _HINT_TO_CANONICAL_MATERIAL
    ]
    if len(set(mapped_specific)) == 1 and not unrecognized_hints:
        only_hint_mat = mapped_specific[0]
        if raw_material in ("", "unspecified") or (
            only_hint_mat == "al_5052" and raw_material == "al_6061"
        ):
            raw_material = only_hint_mat

    unsupported_email_match = None
    if len(specific_hints) <= 1 and not unrecognized_hints:
        unsupported_email_match = _UNSUPPORTED_MATERIAL_RE.search(rfq.raw_email_text or "")

    if raw_material in MATERIAL_ID_MAP and not unrecognized_hints and unsupported_email_match is None:
        material_id, material_name = MATERIAL_ID_MAP[raw_material]
    elif unrecognized_hints or unsupported_email_match is not None:
        unknown_label = ", ".join(unrecognized_hints) if unrecognized_hints else unsupported_email_match.group(0)
        material_id, material_name = (
            MATERIAL_ID_MAP[raw_material]
            if raw_material in MATERIAL_ID_MAP
            else MATERIAL_ID_MAP["al_6061"]
        )
        escalation_required = True
        _append_unique(
            escalations,
            f"Unrecognized or unsupported material '{unknown_label}' in RFQ; human review required before quoting/cutting",
        )
        _append_unique(policy_rules_triggered, "MATERIAL_UNRECOGNIZED_ESCALATION")
    else:
        material_id, material_name = MATERIAL_ID_MAP["al_6061"]
        escalation_required = True
        _append_unique(
            escalations,
            f"Unspecified or ambiguous material ('{raw_material or 'unspecified'}'); defaulted to {material_id} pending human confirmation",
        )
        _append_unique(policy_rules_triggered, "MATERIAL_UNSPECIFIED_FALLBACK")
        if raw_material and raw_material != "unspecified":
            _append_unique(policy_rules_triggered, "MATERIAL_UNRECOGNIZED_ESCALATION")

    # 3. Surface finish resolution.
    q_finish = _find_question(drex, "surface_finish")
    raw_finish, _, _ = _top_choice(
        drex.finish_probabilities,
        fallback_label=drex.inferred_finish or "as_machined",
        q_result=q_finish,
    )
    if not raw_finish or raw_finish == "unspecified":
        finish = "as_machined"
        _append_unique(policy_rules_triggered, "FINISH_UNSPECIFIED_DEFAULT")
    else:
        finish = raw_finish

    # 4. Noul escalation gates (>= 0.65).
    p_tight_tol = _noul_prob(drex, "has_image_tight_tolerance")
    p_thread_tap = _noul_prob(drex, "has_thread_or_tap_callout")
    p_surface_ra = _noul_prob(drex, "has_surface_roughness_callout")
    p_deep_pocket = _noul_prob(drex, "has_deep_narrow_pocket_risk")
    p_conflict = _noul_prob(drex, "has_conflicting_rfq_requirements")
    p_human_dfm = _noul_prob(drex, "requires_human_dfm_escalation")

    if p_conflict >= NOUL_ESCALATION_THRESHOLD:
        escalation_required = True
        _append_unique(
            escalations,
            f"Conflicting or ambiguous RFQ requirements detected (p={p_conflict:.2f} >= {NOUL_ESCALATION_THRESHOLD:.2f})",
        )
        _append_unique(policy_rules_triggered, "DREX_CONFLICTING_RFQ_REQUIREMENTS")

    if p_human_dfm >= NOUL_ESCALATION_THRESHOLD:
        escalation_required = True
        _append_unique(
            escalations,
            f"Drex flagged part for human DFM escalation (p={p_human_dfm:.2f} >= {NOUL_ESCALATION_THRESHOLD:.2f})",
        )
        _append_unique(policy_rules_triggered, "DREX_HUMAN_DFM_ESCALATION")

    if p_deep_pocket >= NOUL_ESCALATION_THRESHOLD:
        _append_unique(
            dfm_reasons,
            f"Deep/narrow pocket deflection risk flagged by Drex (p={p_deep_pocket:.2f})",
        )
        _append_unique(policy_rules_triggered, "DREX_DEEP_NARROW_POCKET_RISK")

    # 5. Deterministic B-Rep invariant overrides (code owns hard physics/geometry gates!).
    max_d_to_r = _effective_max_depth_to_radius(body)
    true_undercuts = [u for u in body.undercuts if not getattr(u, "is_reachable_3plus2", False)]
    angled_holes = [h for h in body.holes if h.is_angled]
    all_angled_reachable = bool(angled_holes) and all(
        getattr(u, "is_reachable_3plus2", False)
        for u in body.undercuts
        if "angled" in (u.description or "").lower()
    )

    if true_undercuts and (not bent_sheet_metal or rfq_requests_3plus2):
        is_machinable = False
        process = "unmachinable_requires_5axis_or_edm"
        escalation_required = True
        uc_descs = list(
            dict.fromkeys(
                (u.description or u.undercut_id or "internal undercut").strip()
                for u in true_undercuts
                if (u.description or u.undercut_id or "internal undercut").strip()
            )
        )
        uc_desc = "; ".join(uc_descs) or "internal undercut"
        _append_unique(dfm_reasons, f"B-Rep internal undercut detected: {uc_desc}")
        _append_unique(
            escalations,
            f"Unmachinable on 3-axis and 3+2 indexed 5-axis CNC: {len(true_undercuts)} internal undercut(s) detected ({uc_desc})",
        )
        _append_unique(policy_rules_triggered, "BREP_UNDERCUT_VIOLATION")

    auto_3plus2 = _body_needs_auto_3plus2(body)
    if (
        not true_undercuts
        and (
            rfq_requests_3plus2
            or auto_3plus2
            or (
                (angled_holes or "ANGLED_5AXIS_FEATURE" in (body.dfm_geometric_flags or []))
                and all_angled_reachable
                and not bent_sheet_metal
                and process not in ("cnc_2axis_lathe", "laser_sheet_metal")
            )
        )
        and (max_d_to_r is None or max_d_to_r < DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD)
    ):
        is_machinable = True
        process = "3plus2_indexed_5axis"
        if "DREX_UNMACHINABLE_PROCESS" in policy_rules_triggered:
            policy_rules_triggered = [r for r in policy_rules_triggered if r != "DREX_UNMACHINABLE_PROCESS"]
            dfm_reasons = [
                r for r in dfm_reasons if r != "Drex classified geometry as unmachinable on 3-axis/lathe/laser"
            ]
            escalations = [
                e
                for e in escalations
                if e != "Process classified as unmachinable; requires 5-axis, EDM, or DFM redesign"
            ]
            escalation_required = bool(escalations)
        if rfq_requests_3plus2:
            _append_unique(policy_rules_triggered, "EXPLICIT_RFQ_3PLUS2_OVERRIDE")
        elif auto_3plus2:
            _append_unique(policy_rules_triggered, "AUTO_BREP_3PLUS2_ROUTED")
        else:
            _append_unique(policy_rules_triggered, "BREP_ANGLED_3PLUS2_ROUTED")
    elif angled_holes or "ANGLED_5AXIS_FEATURE" in (body.dfm_geometric_flags or []):
        is_machinable = False
        process = "unmachinable_requires_5axis_or_edm"
        escalation_required = True
        _append_unique(dfm_reasons, "angled_feature")
        if angled_holes:
            max_tilt = max(float(h.tilt_from_cardinal_deg) for h in angled_holes)
            _append_unique(
                dfm_reasons,
                f"B-Rep angled 5-axis feature detected ({len(angled_holes)} hole(s), max tilt {max_tilt:.1f} deg)",
            )
            _append_unique(
                escalations,
                f"Unmachinable on 3-axis CNC: {len(angled_holes)} angled 5-axis hole(s) detected (max tilt {max_tilt:.1f} deg)",
            )
        else:
            _append_unique(
                escalations,
                "Unmachinable on 3-axis CNC: ANGLED_5AXIS_FEATURE geometric flag detected",
            )
        _append_unique(policy_rules_triggered, "BREP_ANGLED_5AXIS_FEATURE")

    # Internal modeled threads promoted by thread_detector are tapped on 3-axis; only reject unextracted/external threads.
    internal_brep_threads = [th for th in (body.threaded_holes or []) if th.is_internal]
    has_internal_thread_flag = "INTERNAL_TAPPED_THREADS_DETECTED" in (body.dfm_geometric_flags or [])
    if "MODELED_HELICAL_THREADS" in (body.dfm_geometric_flags or []):
        if internal_brep_threads or has_internal_thread_flag:
            _append_unique(policy_rules_triggered, "BREP_INTERNAL_THREADS_PROMOTED_TO_TAP")
        else:
            is_machinable = False
            process = "unmachinable_requires_5axis_or_edm"
            escalation_required = True
            _append_unique(
                dfm_reasons,
                "B-Rep modeled helical screw threads detected; requires thread-callout simplification or manual CNC planning",
            )
            _append_unique(
                escalations,
                "Unmachinable directly from modeled helical thread geometry: replace 3D threads with pilot hole + drawing callout",
            )
            _append_unique(policy_rules_triggered, "BREP_MODELED_THREADS_UNMACHINABLE")

    if max_d_to_r is not None and max_d_to_r >= DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD:
        is_machinable = False
        process = "unmachinable_requires_5axis_or_edm"
        escalation_required = True
        _append_unique(
            dfm_reasons,
            f"B-Rep pocket depth-to-radius ratio {max_d_to_r:.2f}:1 >= {DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD:.1f}:1 hard limit",
        )
        _append_unique(
            escalations,
            f"Unmachinable on 3-axis CNC: pocket depth-to-radius ratio {max_d_to_r:.2f}:1 exceeds {DEPTH_TO_RADIUS_UNMACHINABLE_THRESHOLD:.1f}:1",
        )
        _append_unique(policy_rules_triggered, "BREP_DEPTH_TO_RADIUS_GE_10")
    elif max_d_to_r is not None and max_d_to_r > DEPTH_TO_RADIUS_WARNING_THRESHOLD:
        _append_unique(
            dfm_reasons,
            f"DFM Warning: pocket depth-to-radius ratio {max_d_to_r:.2f}:1 exceeds {DEPTH_TO_RADIUS_WARNING_THRESHOLD:.1f}:1 recommended limit",
        )
        _append_unique(policy_rules_triggered, "BREP_DEPTH_TO_RADIUS_GT_6_WARNING")

    # 6. Drawing callout injection (tight tolerance, threads/taps, surface roughness Ra).
    drex_request_id = next(
        (
            q.telemetry.request_id
            for q in drex.questions
            if q.telemetry is not None and q.telemetry.request_id
        ),
        None,
    )
    injected_cam_modifiers.update(
        {
            "drex_request_id": drex_request_id,
            "p_tight_tolerance": round(p_tight_tol, 6),
            "p_thread_tap": round(p_thread_tap, 6),
            "p_surface_roughness": round(p_surface_ra, 6),
        }
    )

    tight_tolerance_active = False
    tightest_tolerance_mm: float | None = None
    thread_tap_active = False
    thread_callouts: list[str] = []
    surface_roughness_active = False
    surface_finish_ra_um: float | None = None

    if p_tight_tol >= NOUL_ESCALATION_THRESHOLD:
        tight_tolerance_active = True
        parsed_tol: float | None = None
        for tok in (drex.tolerances_detected or []):
            m = _TIGHT_TOL_VALUE_RE.search(tok)
            if m:
                try:
                    val = float(m.group(1))
                    if 0.001 <= val <= 0.05:
                        parsed_tol = val if parsed_tol is None else min(parsed_tol, val)
                except ValueError:
                    pass
        tightest_tolerance_mm = parsed_tol if parsed_tol is not None else 0.015
        injected_cam_modifiers.update(
            {
                "finish_spring_passes": 2,
                "spring_pass": True,
                "stock_to_leave_mm": 0.15,
                "tight_tolerance_deflection_limit_mm": TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM,
                "stepover_scale": 0.6,
                "finish_stepover_scale": 0.6,
                "inspection_cost_multiplier": 1.35,
                "tightest_tolerance_mm": tightest_tolerance_mm,
            }
        )
        _append_unique(
            drawing_callouts_injected,
            f"Tight tolerance ±{tightest_tolerance_mm:.3f}mm: injected 0.15mm stock-to-leave, finishing + spring passes, <=0.008mm deflection cap, and 1.35x inspection cost multiplier",
        )
        _append_unique(policy_rules_triggered, "DRAWING_TIGHT_TOLERANCE_INJECTED")

    if p_thread_tap >= NOUL_ESCALATION_THRESHOLD or internal_brep_threads:
        thread_tap_active = True
        hole_threads = [h.thread_callout for h in body.holes if h.thread_callout]
        brep_thread_tags = [
            th.standard_guess or f"M{th.major_diameter_mm:g}x{th.pitch_mm:g}"
            for th in internal_brep_threads
        ]
        if hole_threads:
            thread_callouts = list(dict.fromkeys(hole_threads + brep_thread_tags))
        elif drex.thread_callouts:
            thread_callouts = list(dict.fromkeys(list(drex.thread_callouts) + brep_thread_tags))
        elif brep_thread_tags:
            thread_callouts = list(dict.fromkeys(brep_thread_tags))
        else:
            extracted_threads: list[str] = []
            for callout in drex.drawing_callouts or []:
                for tag in _extract_canonical_threads(callout):
                    if tag not in extracted_threads:
                        extracted_threads.append(tag)
            if not extracted_threads:
                extracted_threads = _extract_canonical_threads(rfq.raw_email_text or "")
            thread_callouts = list(dict.fromkeys(extracted_threads))

        thread_specs = _build_thread_specs_metadata(thread_callouts, body)
        injected_cam_modifiers.update(
            {
                "tapping_enabled": True,
                "thread_milling_enabled": True,
                "tap_cycle": "G03_helical_thread_mill",
                "thread_callouts": list(thread_callouts),
                "thread_specs": thread_specs,
            }
        )
        spec_label = ", ".join(thread_callouts) if thread_callouts else "drawing thread callout"
        _append_unique(
            drawing_callouts_injected,
            f"Thread/tap callout ({spec_label}): injected tap-drill + G03 helical thread-milling cycle modifiers",
        )
        _append_unique(policy_rules_triggered, "DRAWING_THREAD_TAP_INJECTED")

    if p_surface_ra >= NOUL_ESCALATION_THRESHOLD:
        surface_roughness_active = True
        surface_finish_ra_um = (
            float(drex.surface_finish_ra_um)
            if drex.surface_finish_ra_um is not None
            else 0.8
        )
        injected_cam_modifiers.update(
            {
                "floor_skim_doc_mm": 0.10,
                "pocket_floor_finish_stepover_factor": 0.15,
                "finishing_stepover_scale": 0.5,
                "finishing_feed_scale": 0.75,
                "surface_finish_ra_um": surface_finish_ra_um,
            }
        )
        if "inspection_cost_multiplier" not in injected_cam_modifiers:
            injected_cam_modifiers["inspection_cost_multiplier"] = 1.15
        _append_unique(
            drawing_callouts_injected,
            f"Surface roughness Ra {surface_finish_ra_um:g} µm: injected 0.10mm floor skim pass, <=0.15D pocket floor stepover, and 0.75x finish feed scale",
        )
        _append_unique(policy_rules_triggered, "DRAWING_SURFACE_ROUGHNESS_INJECTED")

    setups = _resolve_setups(body, process, is_machinable)
    if len(setups) > 1 and process in ("cnc_3axis_mill", "3_axis_mill"):
        _append_unique(policy_rules_triggered, "MULTI_FACE_3AXIS_INDEXED_SETUPS")

    dfm_reasons = list(dict.fromkeys(r.strip() for r in dfm_reasons if r and r.strip()))
    escalations = list(dict.fromkeys(e.strip() for e in escalations if e and e.strip()))
    part_category = "custom_machined" if is_machinable else "custom_unmachinable"

    decision = PartPolicyDecision(
        body_id=body.body_id,
        body_name=body.name,
        process=process,
        is_machinable=is_machinable,
        material_id=material_id,
        material_name=material_name,
        finish=finish,
        quantity=max(1, int(rfq.requested_quantity)) * max(1, int(getattr(body, "instance_count", 1) or 1)),
        setup_count=len(setups),
        setups=setups,
        tightest_tolerance_mm=tightest_tolerance_mm,
        surface_finish_ra_um=surface_finish_ra_um,
        thread_callouts=thread_callouts,
        drawing_callouts_injected=drawing_callouts_injected,
        dfm_reasons=dfm_reasons,
        escalations=escalations,
        requires_human_review=escalation_required,
        escalation_required=escalation_required,
        tight_tolerance_active=tight_tolerance_active,
        thread_tap_active=thread_tap_active,
        surface_roughness_active=surface_roughness_active,
        injected_cam_modifiers=injected_cam_modifiers,
        drex_decision=drex,
        policy_rules_triggered=policy_rules_triggered,
        part_category=part_category,
        is_cots=False,
        cots_unit_cost_usd=0.0,
        matched_drawing_page=drex.matched_drawing_page,
        redesign_recommendations=[],
    )
    if not is_machinable:
        decision.redesign_recommendations = generate_dfm_redesign_recommendations(body, decision)
    return decision


def evaluate_assembly_policy(
    assembly: AssemblyAnalysis,
    drex_decisions: list[DrexBodyDecision],
    rfq: RfqBundle,
) -> list[PartPolicyDecision]:
    """Evaluate deterministic policy rules across every body in an assembly."""
    by_id = {d.body_id: d for d in drex_decisions}
    by_name = {d.body_name: d for d in drex_decisions}
    results: list[PartPolicyDecision] = []
    for body in assembly.bodies:
        drex = by_id.get(body.body_id) or by_name.get(body.name)
        if drex is None:
            raise KeyError(
                f"Missing DrexBodyDecision for body_id={body.body_id!r}, name={body.name!r}"
            )
        results.append(evaluate_part_policy(body, drex, rfq, assembly_body_count=len(assembly.bodies)))
    return results
