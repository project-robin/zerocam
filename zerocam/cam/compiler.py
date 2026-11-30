"""Top-level deterministic CAM compiler routing by manufacturing process."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from zerocam.cam import resolve_material_spec, sanitize_filename
from zerocam.cam.lathe_2axis import compile_2axis_lathe
from zerocam.cam.mill_3axis import compile_3axis_mill
from zerocam.cam.posts import get_post_processor
from zerocam.cam.sheet_metal import compile_sheet_metal
from zerocam.config import DEFAULT_POST_PROCESSOR
from zerocam.models import (
    BodyFeatures,
    CamResult,
    DfmRejection,
    PartPolicyDecision,
    ProcessType,
    SetupProgram,
)
from zerocam.quote.quoting import estimate_setup_cycle_time_sec


def _bind_cycle_times(setups: list[SetupProgram]) -> list[SetupProgram]:
    """Every setup carries the same G-code kinematic cycle time the quote bills."""
    for s in setups:
        s.estimated_cycle_time_sec = estimate_setup_cycle_time_sec(s)
    return setups


def _is_cots_decision(decision: PartPolicyDecision) -> bool:
    if decision.is_cots:
        return True
    cat = (decision.part_category or "").strip().lower()
    if cat.startswith("cots_") or cat == "cots":
        return True
    proc = (decision.process or "").strip().lower()
    return proc == ProcessType.COTS_PURCHASED.value or proc.startswith("cots_")


def _normalize_process(process: str, is_machinable: bool) -> str:
    if not is_machinable:
        return ProcessType.UNMACHINABLE.value
    p = (process or "").strip().lower()
    if "3plus2" in p or "3_plus_2" in p or "indexed_5axis" in p:
        return ProcessType.MILL_3PLUS2.value
    if "unsupported" in p or "bending" in p or "unmachinable" in p or "5axis" in p or "5_axis" in p or "edm" in p:
        return ProcessType.UNMACHINABLE.value
    if "lathe" in p or "turn" in p:
        return ProcessType.LATHE_2_AXIS.value
    if "sheet" in p or "laser" in p:
        return ProcessType.SHEET_METAL_LASER.value
    return ProcessType.MILL_3_AXIS.value


def _build_dfm_rejection(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: Path,
) -> DfmRejection:
    reasons: list[str] = list(decision.dfm_reasons)
    failed_features: list[str] = []
    recommendations: list[str] = []

    for flag in body.dfm_geometric_flags:
        if flag not in reasons:
            reasons.append(flag)

    for uc in body.undercuts:
        failed_features.append(uc.undercut_id or uc.description or "internal_undercut")
        desc = uc.description or "3-axis inaccessible internal undercut"
        if desc not in reasons:
            reasons.append(desc)

    for pkt in body.pockets:
        if pkt.depth_to_radius_ratio is not None and pkt.depth_to_radius_ratio >= 10.0:
            pid = pkt.pocket_id or f"pocket_{pkt.depth_mm:.1f}mm"
            failed_features.append(f"{pid} (D:R={pkt.depth_to_radius_ratio:.1f}:1)")
            msg = (
                f"Extreme depth-to-radius pocket {pid}: "
                f"depth={pkt.depth_mm:.1f}mm, corner R={pkt.min_corner_radius_mm}mm "
                f"(ratio {pkt.depth_to_radius_ratio:.1f}:1 >= 10:1)"
            )
            if msg not in reasons:
                reasons.append(msg)

    if not reasons:
        reasons.append(
            f"Body '{body.name}' classified as unmachinable by policy ({decision.process})."
        )

    if body.undercuts:
        recommendations.append(
            "Eliminate overhanging internal undercut or split housing / route to 5-axis CNC or sinker EDM."
        )
    if body.max_depth_to_radius_ratio is not None and body.max_depth_to_radius_ratio >= 10.0:
        recommendations.append(
            "Increase internal vertical fillet radius (keep pocket depth-to-radius ratio <= 6:1) or reduce slot depth."
        )
    if not recommendations:
        recommendations.append("Review DFM geometry constraints and select an alternative manufacturing process.")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_filename(body.name)
    rejection_path = output_dir / f"{stem}_dfm_rejection.json"

    rejection = DfmRejection(
        body_id=body.body_id,
        body_name=body.name,
        rejected=True,
        reasons=reasons,
        failed_features=failed_features,
        recommendations=recommendations,
        max_depth_to_radius_ratio=body.max_depth_to_radius_ratio,
        has_undercuts=bool(body.undercuts),
        report_path=str(rejection_path),
    )
    rejection_path.write_text(rejection.model_dump_json(indent=2), encoding="utf-8")
    return rejection


def compile_body_cam(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: Path | str,
    repair_params: dict[str, Any] | None = None,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> CamResult:
    """Compile deterministic CAM toolpaths / DXF / DFM rejection for a single CAD body."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dialect = get_post_processor(post_processor or DEFAULT_POST_PROCESSOR).name
    material = resolve_material_spec(decision.material_id)

    if _is_cots_decision(decision):
        return CamResult(
            body_id=body.body_id,
            body_name=body.name,
            process=ProcessType.COTS_PURCHASED.value,
            material_id=material.material_id,
            status="cots_purchased",
            setups=[],
            dfm_rejection=None,
            total_cycle_time_sec=0.0,
            post_processor=dialect,
        )

    norm_process = _normalize_process(decision.process, decision.is_machinable)

    if norm_process == ProcessType.UNMACHINABLE.value:
        rejection = _build_dfm_rejection(body, decision, out_dir)
        return CamResult(
            body_id=body.body_id,
            body_name=body.name,
            process=ProcessType.UNMACHINABLE.value,
            material_id=material.material_id,
            status="rejected",
            setups=[],
            dfm_rejection=rejection,
            total_cycle_time_sec=0.0,
            warnings=list(rejection.reasons),
            post_processor=dialect,
        )

    if norm_process == ProcessType.LATHE_2_AXIS.value:
        setups = _bind_cycle_times(
            compile_2axis_lathe(
                body, decision, out_dir, repair_params=repair_params, post_processor=dialect
            )
        )
        total_time = round(sum(s.estimated_cycle_time_sec for s in setups), 2)
        mutations = [m for s in setups for m in s.cam_mutations]
        return CamResult(
            body_id=body.body_id,
            body_name=body.name,
            process=ProcessType.LATHE_2_AXIS.value,
            material_id=material.material_id,
            status="compiled",
            setups=setups,
            total_cycle_time_sec=total_time,
            multimodal_cam_mutations=mutations,
            post_processor=dialect,
        )

    if norm_process == ProcessType.SHEET_METAL_LASER.value:
        setups, dxf_path = compile_sheet_metal(
            body, decision, out_dir, repair_params=repair_params, post_processor=dialect
        )
        setups = _bind_cycle_times(setups)
        total_time = round(sum(s.estimated_cycle_time_sec for s in setups), 2)
        mutations = [m for s in setups for m in s.cam_mutations]
        return CamResult(
            body_id=body.body_id,
            body_name=body.name,
            process=ProcessType.SHEET_METAL_LASER.value,
            material_id=material.material_id,
            status="compiled",
            setups=setups,
            dxf_path=dxf_path,
            total_cycle_time_sec=total_time,
            multimodal_cam_mutations=mutations,
            post_processor=dialect,
        )

    if norm_process == ProcessType.MILL_3PLUS2.value:
        from zerocam.cam.mill_3plus2 import compile_3plus2_mill

        setups = _bind_cycle_times(
            compile_3plus2_mill(
                body, decision, out_dir, repair_params=repair_params, post_processor=dialect
            )
        )
        total_time = round(sum(s.estimated_cycle_time_sec for s in setups), 2)
        mutations = [m for s in setups for m in s.cam_mutations]
        return CamResult(
            body_id=body.body_id,
            body_name=body.name,
            process=ProcessType.MILL_3PLUS2.value,
            material_id=material.material_id,
            status="compiled",
            setups=setups,
            total_cycle_time_sec=total_time,
            multimodal_cam_mutations=mutations,
            post_processor=dialect,
        )

    # Default: 3-axis CNC milling
    setups = _bind_cycle_times(
        compile_3axis_mill(
            body, decision, out_dir, repair_params=repair_params, post_processor=dialect
        )
    )
    total_time = round(sum(s.estimated_cycle_time_sec for s in setups), 2)
    mutations = [m for s in setups for m in s.cam_mutations]
    return CamResult(
        body_id=body.body_id,
        body_name=body.name,
        process=ProcessType.MILL_3_AXIS.value,
        material_id=material.material_id,
        status="compiled",
        setups=setups,
        total_cycle_time_sec=total_time,
        multimodal_cam_mutations=mutations,
        post_processor=dialect,
    )
