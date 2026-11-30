"""Closed-loop auto-repair orchestrator for Module D verification.

Checks ALL THREE independent verification engines on every pass:
1. 3D Voxel Stock-Removal & Physics Verifier (`voxel_sim.py` + `physics.py`)
2. Independent 3D Swept-Tool Geometric Verifier (`independent_3d_verifier.py`)
3. Third-Party RS-274 Validator (`third_party_validator.py`, incl. plunge-feed & threading depth)
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Callable

from zerocam.config import MACHINE_MAX_POWER_KW, MACHINE_MAX_RPM
from zerocam.models import (
    BodyFeatures,
    CamResult,
    PartPolicyDecision,
    RepairAttempt,
    VerificationErrorCode,
    VerificationReport,
)
from zerocam.verify.verifier import verify_body_cam

REPAIRABLE_CODES = frozenset(
    {
        VerificationErrorCode.SPINDLE_OVERLOAD,
        VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED,
        VerificationErrorCode.RPM_EXCEEDED,
        VerificationErrorCode.RAPID_COLLISION,
    }
)


def _has_repairable_third_party_feed_error(reports: list[VerificationReport]) -> bool:
    """Return True if any report failed third-party validation on excessive plunge feedrate."""
    for rep in reports:
        tp = rep.third_party_validation or {}
        for err in tp.get("feed_errors", ()):
            if str(err.get("category", "")) == "unsafe_plunge_feed":
                return True
        for iss in rep.issues:
            if iss.severity == "error" and "[3P:unsafe_plunge_feed]" in (iss.message or ""):
                return True
    return False


def _default_recompile(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    output_dir: Path,
    repair_params: dict[str, Any],
    *,
    post_processor: str | None = None,
) -> CamResult:
    """Lazy import CAM compiler so verify/ remains decoupled unless auto-repair recompiles."""
    from zerocam.cam.compiler import compile_body_cam

    kwargs: dict[str, Any] = {"repair_params": repair_params}
    if post_processor is not None:
        sig = inspect.signature(compile_body_cam)
        if "post_processor" in sig.parameters:
            kwargs["post_processor"] = post_processor
    return compile_body_cam(body, decision, output_dir, **kwargs)


def _verify_cam_setups(
    cam_result: CamResult,
    body: BodyFeatures,
    decision: PartPolicyDecision,
    step_or_stl_path: str | Path | None,
    *,
    resolution_mm: float = 0.5,
    output_dir: Path | None = None,
) -> list[VerificationReport]:
    """Verify every compiled setup `.nc` file via voxel + independent 3D + third-party checks."""
    return verify_body_cam(
        cam_result=cam_result,
        body=body,
        decision=decision,
        step_or_stl_path=step_or_stl_path,
        resolution_mm=resolution_mm,
        output_dir=output_dir,
        run_independent_3d=True,
        run_third_party=True,
    )


def _compute_repair_update(
    reports: list[VerificationReport],
    current_params: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Compute targeted parameter adjustments based on measured verification violations."""
    next_params = dict(current_params)
    actions: list[str] = []

    failing_issues = [
        iss
        for rep in reports
        for iss in rep.issues
        if iss.severity == "error"
    ]
    codes = {iss.code for iss in failing_issues}

    feed_scale = float(next_params.get("feed_scale", 1.0))
    doc_scale = float(next_params.get("doc_scale", 1.0))
    woc_scale = float(next_params.get("woc_scale", 1.0))
    rpm_cap = int(next_params.get("rpm_cap", MACHINE_MAX_RPM))
    safe_z_offset = float(next_params.get("safe_z_offset", 0.0))

    if VerificationErrorCode.SPINDLE_OVERLOAD in codes:
        max_p = max(
            [iss.measured_value or 0.0 for iss in failing_issues if iss.code == VerificationErrorCode.SPINDLE_OVERLOAD]
            + [rep.max_spindle_power_kw for rep in reports]
        )
        ratio = (MACHINE_MAX_POWER_KW * 0.72) / max(max_p, MACHINE_MAX_POWER_KW + 0.1)
        doc_factor = max(0.30, min(0.65, math.sqrt(ratio)))
        feed_factor = max(0.40, min(0.75, math.sqrt(ratio)))
        doc_scale = round(max(0.15, doc_scale * doc_factor), 4)
        feed_scale = round(max(0.15, feed_scale * feed_factor), 4)
        next_params["doc_scale"] = doc_scale
        next_params["feed_scale"] = feed_scale
        actions.append(
            f"Reduced doc_scale->{doc_scale:.3f} and feed_scale->{feed_scale:.3f} (power {max_p:.2f}kW > {MACHINE_MAX_POWER_KW:.1f}kW)"
        )

    if VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED in codes:
        ratios = [
            (iss.limit_value or 0.05) / max(iss.measured_value or 0.1, 1e-4)
            for iss in failing_issues
            if iss.code == VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED
        ]
        worst_ratio = min(ratios) if ratios else 0.5
        doc_factor = max(0.30, min(0.65, 0.75 * worst_ratio))
        feed_factor = max(0.45, min(0.80, math.sqrt(worst_ratio)))
        woc_factor = 0.75
        doc_scale = round(max(0.12, doc_scale * doc_factor), 4)
        feed_scale = round(max(0.15, feed_scale * feed_factor), 4)
        woc_scale = round(max(0.25, woc_scale * woc_factor), 4)
        next_params["doc_scale"] = doc_scale
        next_params["feed_scale"] = feed_scale
        next_params["woc_scale"] = woc_scale
        actions.append(
            f"Reduced doc_scale->{doc_scale:.3f}, woc_scale->{woc_scale:.3f}, feed_scale->{feed_scale:.3f} to cut tool deflection"
        )

    if VerificationErrorCode.RPM_EXCEEDED in codes:
        rpm_cap = min(rpm_cap, int(0.95 * MACHINE_MAX_RPM))
        next_params["rpm_cap"] = rpm_cap
        actions.append(f"Capped spindle speed rpm_cap={rpm_cap} RPM (<= {MACHINE_MAX_RPM})")

    if VerificationErrorCode.RAPID_COLLISION in codes:
        safe_z_offset = round(safe_z_offset + 12.0, 2)
        next_params["safe_z_offset"] = safe_z_offset
        actions.append(f"Raised retract clearance safe_z_offset=+{safe_z_offset:.1f}mm to eliminate G00 collision")

    if _has_repairable_third_party_feed_error(reports):
        plunge_limits = [
            float((rep.third_party_validation or {}).get("plunge_feed_limit_mm_min") or 0.0)
            for rep in reports
            if (rep.third_party_validation or {}).get("plunge_feed_limit_mm_min")
        ]
        target_cap = min(plunge_limits) if plunge_limits else 600.0
        feed_scale = round(max(0.15, min(feed_scale, feed_scale * 0.65)), 4)
        next_params["feed_scale"] = feed_scale
        next_params["plunge_feed_cap"] = round(target_cap * 0.85, 1)
        actions.append(
            f"Reduced feed_scale->{feed_scale:.3f} and capped plunge_feed_cap={next_params['plunge_feed_cap']:.1f} mm/min for third-party plunge safety"
        )

    # Disable aggressive_preset after initial failed pass if present, while retaining computed scales
    if next_params.get("aggressive_preset"):
        next_params["aggressive_preset"] = False
        actions.append("Disabled aggressive_preset in favor of bounded cutting parameters")

    return next_params, actions


def verify_and_repair_body(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    cam_result: CamResult,
    output_dir: str | Path,
    *,
    step_or_stl_path: str | Path | None = None,
    max_iterations: int = 3,
    initial_repair_params: dict[str, Any] | None = None,
    recompile_fn: Callable[[BodyFeatures, PartPolicyDecision, Path, dict[str, Any]], CamResult] | None = None,
    resolution_mm: float = 0.5,
    post_processor: str | None = None,
) -> tuple[CamResult, list[VerificationReport]]:
    """Run multi-stage independent verification and closed-loop auto-repair (up to `max_iterations`).

    Checks ALL THREE independent engines (`voxel_sim`, `independent_3d_verifier`,
    `third_party_validator`). If verification fails on repairable physics, rapid collision,
    or plunge-feedrate issues, adjusts cutting parameters, recompiles CAM, and re-verifies
    independently from raw `.nc` files on disk.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eff_post = post_processor or cam_result.post_processor

    def _recompiler(b: BodyFeatures, d: PartPolicyDecision, d_out: Path, rp: dict[str, Any]) -> CamResult:
        if recompile_fn is not None:
            return recompile_fn(b, d, d_out, rp)
        return _default_recompile(b, d, d_out, rp, post_processor=eff_post)

    current_cam = cam_result
    reports = _verify_cam_setups(
        current_cam,
        body,
        decision,
        step_or_stl_path,
        resolution_mm=resolution_mm,
        output_dir=out_dir,
    )

    # Skipped (e.g. COTS purchased hardware or DFM rejected) -> no repair loop
    if all(r.status == "SKIPPED" for r in reports):
        _persist_reports(reports, out_dir, body.name)
        return current_cam, reports

    repair_history: list[RepairAttempt] = []
    repair_params: dict[str, Any] = dict(initial_repair_params or {})

    for iteration in range(1, max(0, int(max_iterations)) + 1):
        failing_reports = [r for r in reports if not r.passed]
        if not failing_reports:
            break

        error_issues = [
            iss for r in failing_reports for iss in r.issues if iss.severity == "error"
        ]
        error_codes = {iss.code for iss in error_issues}
        has_repairable = bool(error_codes & REPAIRABLE_CODES) or _has_repairable_third_party_feed_error(
            failing_reports
        )
        if not has_repairable:
            # Non-repairable geometric/3D-gouge/syntax defects cannot be fixed by feed/DOC/Z scaling
            break

        issues_before_strs = [f"{iss.code.value}: {iss.message}" for iss in error_issues[:10]]
        next_params, actions = _compute_repair_update(failing_reports, repair_params)
        if not actions:
            break

        repair_params = next_params
        current_cam = _recompiler(body, decision, out_dir, repair_params)
        reports = _verify_cam_setups(
            current_cam,
            body,
            decision,
            step_or_stl_path,
            resolution_mm=resolution_mm,
            output_dir=out_dir,
        )

        after_errors = [
            iss for r in reports for iss in r.issues if iss.severity == "error"
        ]
        passed_after = all(r.passed for r in reports)
        repair_history.append(
            RepairAttempt(
                iteration=iteration,
                setup_id=",".join(r.setup_id for r in failing_reports),
                issues_before=issues_before_strs,
                actions_taken=actions,
                feed_scale_factor=repair_params.get("feed_scale"),
                doc_scale_factor=repair_params.get("doc_scale"),
                rpm_capped_to=repair_params.get("rpm_cap"),
                clearance_z_adjusted_to=(
                    10.0 + float(repair_params["safe_z_offset"])
                    if "safe_z_offset" in repair_params
                    else None
                ),
                passed_after=passed_after,
                issues_after=[f"{iss.code.value}: {iss.message}" for iss in after_errors[:10]],
            )
        )
        if passed_after:
            break

    # Attach repair log to final verification reports and save JSON artifacts
    for rep in reports:
        rep.repair_attempts = list(repair_history)
        rep.repair_iterations_used = len(repair_history)
        if rep.passed and repair_history:
            for iss in rep.issues:
                iss.repaired = True

    _persist_reports(reports, out_dir, body.name)
    return current_cam, reports


def _persist_reports(reports: list[VerificationReport], out_dir: Path, body_name: str) -> None:
    """Write individual setup verification reports and body summary JSON to `out_dir`."""
    safe_body = body_name or "part"
    for rep in reports:
        setup_tag = rep.setup_id or "SETUP"
        rep_file = out_dir / f"{safe_body}_{setup_tag}_verification_report.json"
        rep.report_path = str(rep_file)
        rep_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
