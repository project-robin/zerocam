"""AS9102-RevC First Article Inspection (FAI) plan generator."""

from __future__ import annotations

import re
from pathlib import Path

from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    FaiCharacteristic,
    FaiPlan,
    PartPolicyDecision,
)
from zerocam.quote.nesting import normalize_process_name

STANDARD_LINEAR_TOL_MM = 0.125
STANDARD_HOLE_TOL_MM = 0.050
STANDARD_POCKET_DEPTH_TOL_MM = 0.100

_PM_TOL_RE = re.compile(r"(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)")
_ISO_H7_UPPER_MM: tuple[tuple[float, float], ...] = (
    (3.0, 0.010),
    (6.0, 0.012),
    (10.0, 0.015),
    (18.0, 0.018),
    (30.0, 0.021),
    (50.0, 0.025),
    (80.0, 0.030),
    (120.0, 0.035),
)
_RA_RE = re.compile(r"\bRa\s*[:=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


def _drawing_provenance(decision: PartPolicyDecision) -> str:
    page = decision.matched_drawing_page
    if page is None and decision.drex_decision is not None:
        page = decision.drex_decision.matched_drawing_page
    if page is not None and page >= 1:
        return f"drex_drawing_page_{page}"
    if decision.drex_decision is not None and decision.drex_decision.image_2_drawing_path:
        return "drex_drawing_page_1"
    if (
        decision.drawing_callouts_injected
        or decision.tight_tolerance_active
        or decision.surface_roughness_active
        or decision.thread_callouts
    ):
        return "drex_drawing_page_1"
    return "cad_brep"


def _parse_tolerance_callout(
    callout: str | None,
    nominal_mm: float,
) -> tuple[str, float, float] | None:
    """Return `(tol_label, upper_delta_mm, lower_delta_mm)` if callout parses."""
    if not callout:
        return None
    text = callout.strip()
    m = _PM_TOL_RE.search(text)
    if m:
        val = float(m.group(1))
        return f"±{val:.3f} mm", val, -val
    if "h7" in text.lower():
        upper = 0.040
        for limit_d, u_val in _ISO_H7_UPPER_MM:
            if nominal_mm <= limit_d:
                upper = u_val
                break
        return f"H7 (+{upper:.3f} / -0.000 mm)", upper, 0.0
    return None


def _is_custom_machined(decision: PartPolicyDecision) -> bool:
    if (
        decision.is_cots
        or (decision.part_category or "").lower().startswith("cots_")
        or (decision.process or "").strip().lower() == "cots_purchased"
    ):
        return False
    if not decision.is_machinable or normalize_process_name(decision.process) == "unmachinable":
        return False
    return True


def _extract_body_characteristics(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    counter: list[int],
) -> list[FaiCharacteristic]:
    chars: list[FaiCharacteristic] = []
    draw_prov = _drawing_provenance(decision)

    def _add(
        feature_type: str,
        description: str,
        nominal: str,
        tolerance: str,
        upper_limit: str | None,
        lower_limit: str | None,
        inspection_method: str,
        source_provenance: str,
    ) -> None:
        counter[0] += 1
        chars.append(
            FaiCharacteristic(
                char_id=f"FAI-{counter[0]:03d}",
                body_id=body.body_id,
                body_name=body.name,
                feature_type=feature_type,
                description=description,
                nominal=nominal,
                tolerance=tolerance,
                upper_limit=upper_limit,
                lower_limit=lower_limit,
                inspection_method=inspection_method,
                source_provenance=source_provenance,
            )
        )

    bbox = body.mcs_bbox or body.bbox
    tight_tol = decision.tightest_tolerance_mm
    has_tight_tol = bool(
        decision.tight_tolerance_active and tight_tol is not None and 0.0 < tight_tol < STANDARD_LINEAR_TOL_MM
    )

    # 1. Overall bounding dimensions (X / Y / Z)
    # Apply tight tolerance to overall envelope if no internal bores/pockets exist, else standard ±0.125 mm
    use_tight_on_bbox = has_tight_tol and not body.holes and not body.pockets
    lin_tol = float(tight_tol) if use_tight_on_bbox and tight_tol is not None else STANDARD_LINEAR_TOL_MM
    bbox_prov = draw_prov if use_tight_on_bbox else "cad_brep"
    bbox_method = "Micrometer / CMM" if lin_tol <= 0.05 else "Digital Caliper / CMM"

    for axis_label, dim_val in (("X", bbox.dx), ("Y", bbox.dy), ("Z", bbox.dz)):
        if dim_val <= 0.0:
            continue
        _add(
            feature_type="overall_dimension",
            description=f"Overall {axis_label} dimension",
            nominal=f"{dim_val:.3f} mm",
            tolerance=f"±{lin_tol:.3f} mm",
            upper_limit=f"{dim_val + lin_tol:.3f} mm",
            lower_limit=f"{max(0.0, dim_val - lin_tol):.3f} mm",
            inspection_method=bbox_method,
            source_provenance=bbox_prov,
        )

    # 2. Threaded holes from 3D B-Rep geometry
    seen_thread_keys: set[str] = set()
    threaded_centers: list[tuple[float, float, float]] = []
    for idx, th in enumerate(body.threaded_holes, start=1):
        label = th.standard_guess or f"M{th.major_diameter_mm:g}x{th.pitch_mm:g}"
        seen_thread_keys.add(label.upper().replace(" ", ""))
        threaded_centers.append(th.center)
        kind = "Internal" if th.is_internal else "External"
        _add(
            feature_type="threaded_hole",
            description=f"{kind} thread {label} ({th.thread_id or f'TH{idx}'}, depth {th.depth_mm:.1f} mm)",
            nominal=label,
            tolerance="6H Go/No-Go" if th.is_internal else "6g Go/No-Go",
            upper_limit=f"Major Ø{th.major_diameter_mm:.3f} mm",
            lower_limit=f"Minor Ø{th.minor_diameter_mm:.3f} mm",
            inspection_method="Thread Plug Gauge" if th.is_internal else "Thread Ring Gauge",
            source_provenance="cad_brep",
        )

    # 3. Bores / cylindrical holes (with tight-tolerance & thread detection)
    for idx, hole in enumerate(body.holes, start=1):
        hid = hole.hole_id or f"H{idx}"
        # Skip if co-located with an already-extracted 3D threaded hole
        if any(
            abs(hole.center[0] - tc[0]) < 0.5
            and abs(hole.center[1] - tc[1]) < 0.5
            and abs(hole.center[2] - tc[2]) < 0.5
            for tc in threaded_centers
        ):
            continue

        if hole.thread_callout:
            tkey = hole.thread_callout.upper().replace(" ", "")
            if tkey not in seen_thread_keys:
                seen_thread_keys.add(tkey)
                _add(
                    feature_type="threaded_hole",
                    description=f"Threaded hole {hid}: {hole.thread_callout} (depth {hole.depth_mm:.1f} mm)",
                    nominal=hole.thread_callout,
                    tolerance="6H / 2B Go/No-Go",
                    upper_limit="No-Go Gauge",
                    lower_limit="Go Gauge",
                    inspection_method="Thread Plug Gauge",
                    source_provenance=draw_prov,
                )
            continue

        parsed = _parse_tolerance_callout(hole.tolerance_callout, hole.diameter_mm)
        if parsed is not None:
            tol_str, u_delta, l_delta = parsed
            is_tight = True
            prov = draw_prov
        elif has_tight_tol and tight_tol is not None:
            tol_str = f"±{tight_tol:.3f} mm"
            u_delta, l_delta = float(tight_tol), -float(tight_tol)
            is_tight = True
            prov = draw_prov
        else:
            tol_val = STANDARD_HOLE_TOL_MM if hole.diameter_mm >= 6.0 else STANDARD_LINEAR_TOL_MM
            tol_str = f"±{tol_val:.3f} mm"
            u_delta, l_delta = tol_val, -tol_val
            is_tight = False
            prov = "cad_brep"

        depth_tag = "THRU" if hole.is_through else f"depth {hole.depth_mm:.1f} mm"
        _add(
            feature_type="tight_tolerance_bore" if is_tight else "hole_diameter",
            description=f"{'Precision bore' if is_tight else 'Hole'} {hid} ({hole.hole_type}, {depth_tag})",
            nominal=f"Ø{hole.diameter_mm:.3f} mm",
            tolerance=tol_str,
            upper_limit=f"Ø{hole.diameter_mm + u_delta:.3f} mm",
            lower_limit=f"Ø{max(0.0, hole.diameter_mm + l_delta):.3f} mm",
            inspection_method="CMM / Bore Gauge" if is_tight else "Pin Gauge / Bore Gauge",
            source_provenance=prov,
        )

    # 4. Drawing-injected thread callouts not already covered by B-Rep geometry
    for callout in decision.thread_callouts:
        clean = (callout or "").strip()
        if not clean:
            continue
        tkey = clean.upper().replace(" ", "")
        if tkey in seen_thread_keys:
            continue
        seen_thread_keys.add(tkey)
        _add(
            feature_type="threaded_hole",
            description=f"Drawing thread callout: {clean}",
            nominal=clean,
            tolerance="6H / 2B Go/No-Go",
            upper_limit="No-Go Gauge",
            lower_limit="Go Gauge",
            inspection_method="Thread Plug Gauge",
            source_provenance=draw_prov,
        )

    # 5. Pockets (depths + tight-tolerance cavity width/length when active)
    for idx, pocket in enumerate(body.pockets, start=1):
        pid = pocket.pocket_id or f"P{idx}"
        p_tol = float(tight_tol) if has_tight_tol and tight_tol is not None else STANDARD_POCKET_DEPTH_TOL_MM
        p_prov = draw_prov if has_tight_tol else "cad_brep"

        if pocket.depth_mm > 0.0:
            _add(
                feature_type="pocket_depth",
                description=f"Pocket {pid} depth",
                nominal=f"{pocket.depth_mm:.3f} mm",
                tolerance=f"±{p_tol:.3f} mm",
                upper_limit=f"{pocket.depth_mm + p_tol:.3f} mm",
                lower_limit=f"{max(0.0, pocket.depth_mm - p_tol):.3f} mm",
                inspection_method="Depth Micrometer / CMM",
                source_provenance=p_prov,
            )

        if has_tight_tol and tight_tol is not None and pocket.width_mm > 0.0:
            w_tol = float(tight_tol)
            _add(
                feature_type="tight_tolerance_pocket",
                description=f"Precision pocket {pid} width",
                nominal=f"{pocket.width_mm:.3f} mm",
                tolerance=f"±{w_tol:.3f} mm",
                upper_limit=f"{pocket.width_mm + w_tol:.3f} mm",
                lower_limit=f"{max(0.0, pocket.width_mm - w_tol):.3f} mm",
                inspection_method="CMM / Bore Gauge",
                source_provenance=draw_prov,
            )

    # 6. Surface roughness (Ra) callouts
    ra_val = decision.surface_finish_ra_um
    if ra_val is None and decision.drex_decision is not None:
        ra_val = decision.drex_decision.surface_finish_ra_um
    if ra_val is None:
        for txt in decision.drawing_callouts_injected:
            m = _RA_RE.search(txt or "")
            if m:
                ra_val = float(m.group(1))
                break
    if ra_val is None and decision.surface_roughness_active:
        ra_val = 1.6

    if ra_val is not None and ra_val > 0.0:
        _add(
            feature_type="surface_finish",
            description=f"Machined surface roughness requirement (Ra <= {ra_val:g} µm)",
            nominal=f"Ra {ra_val:g} µm",
            tolerance=f"Max {ra_val:g} µm",
            upper_limit=f"{ra_val:g} µm",
            lower_limit="0.0 µm",
            inspection_method="Surface Profilometer",
            source_provenance=draw_prov,
        )

    return chars


def generate_fai_plan(
    job_id: str,
    assembly: AssemblyAnalysis,
    decisions: list[PartPolicyDecision],
    output_dir: Path,
) -> FaiPlan:
    """Generate an AS9102-RevC FAI plan across all custom machined bodies and write `fai_plan.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "fai_plan.json"

    dec_by_id = {d.body_id: d for d in decisions}
    dec_by_name = {d.body_name: d for d in decisions}
    characteristics: list[FaiCharacteristic] = []
    counter = [0]

    for body in assembly.bodies:
        dec = dec_by_id.get(body.body_id) or dec_by_name.get(body.name)
        if dec is None:
            dec = PartPolicyDecision(
                body_id=body.body_id,
                body_name=body.name,
                process="3_axis_mill",
            )
        if not _is_custom_machined(dec):
            continue
        characteristics.extend(_extract_body_characteristics(body, dec, counter))

    plan = FaiPlan(
        job_id=job_id,
        standard="AS9102-RevC",
        characteristics=characteristics,
        report_path=str(json_path),
    )
    json_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return plan
