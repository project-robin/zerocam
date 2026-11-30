"""End-to-end Zero-CAM manufacturing compiler pipeline (Stages A through E)."""

from __future__ import annotations

import html
import inspect
import json
import mimetypes
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from zerocam.cad import analyze_step_file
from zerocam.cad.analyzer import deduplicate_assembly_bodies
from zerocam.cam.compiler import compile_body_cam
from zerocam.config import (
    DEFAULT_POST_PROCESSOR,
    DREX_MODEL,
    PROJECT_ROOT,
    SUPPORTED_POST_PROCESSORS,
)
from zerocam.decision import DrexClient, evaluate_assembly_policy
from zerocam.docs import generate_fai_plan, generate_setup_sheet
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    CamResult,
    CompileManifest,
    DrexBodyDecision,
    PartPolicyDecision,
    ProcessType,
    RfqBundle,
    VerificationReport,
)
from zerocam.quote import quote_assembly
from zerocam.rfq_parser import parse_rfq_directory
from zerocam.verify.repair import verify_and_repair_body
from zerocam.verify.third_party_validator import validate_gcode_third_party
from zerocam.verify.verifier import compute_certificate_hash


def _normalize_post_processor(post_processor: str | None) -> str:
    """Validate and normalize post-processor dialect against SUPPORTED_POST_PROCESSORS."""
    dialect = (post_processor or DEFAULT_POST_PROCESSOR).strip().lower()
    if dialect not in SUPPORTED_POST_PROCESSORS:
        raise ValueError(
            f"Unsupported post_processor {post_processor!r}; "
            f"expected one of {', '.join(SUPPORTED_POST_PROCESSORS)}."
        )
    return dialect


def _is_cots_decision(decision: PartPolicyDecision | None) -> bool:
    """Return True if the policy decision marks this body as purchased COTS hardware."""
    if decision is None:
        return False
    return bool(
        decision.is_cots
        or (decision.part_category or "").strip().lower().startswith("cots_")
        or (decision.process or "").strip().lower() == ProcessType.COTS_PURCHASED.value
    )


def _call_with_supported_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn(*args, **filtered_kwargs)` passing only kwargs accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _resolve_drex_model_used(decisions: list[PartPolicyDecision], use_drex: bool) -> str:
    """Extract the actual Drex model identifier reported by Drex decisions/telemetry."""
    for dec in decisions:
        dd = dec.drex_decision
        if dd is None:
            continue
        if dd.drex_model_used:
            return dd.drex_model_used
        for q in dd.questions:
            if q.telemetry and q.telemetry.model:
                return q.telemetry.model
    return DREX_MODEL if use_drex else "offline"


def _make_cots_verification_report(
    body: BodyFeatures,
    verify_dir: Path,
    voxel_resolution_mm: float,
) -> VerificationReport:
    """Create and persist a clean SKIPPED (passed=True) verification record for COTS hardware."""
    verify_dir.mkdir(parents=True, exist_ok=True)
    cert = compute_certificate_hash(
        "",
        {
            "body_id": body.body_id,
            "body_name": body.name,
            "setup_id": "SKIPPED",
            "passed": True,
            "status": "SKIPPED",
            "reason": "cots_purchased",
        },
    )
    safe_body = re.sub(r"[^A-Za-z0-9._-]+", "_", (body.name or body.body_id or "part")).strip("_") or "part"
    rep_file = verify_dir / f"{safe_body}_SKIPPED_verification_report.json"
    report = VerificationReport(
        body_id=body.body_id,
        body_name=body.name,
        setup_id="SKIPPED",
        passed=True,
        status="SKIPPED",
        voxel_resolution_mm=voxel_resolution_mm,
        certificate_hash=cert,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        report_path=str(rep_file),
        issues=[],
    )
    rep_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


_RFQ_EXPLICIT_3AXIS_RE = re.compile(r"(?i)\b3[\s-]*axis\b")
_RFQ_3PLUS2_TEXT_RE = re.compile(
    r"(?i)\b(?:3\s*\+\s*2|indexed\s+5[\s-]*axis|5[\s-]*axis\s+indexed|single\s+(?:vise\s+)?clamping|trunnion)\b"
)
_RFQ_EXPLICIT_LATHE_RE = re.compile(r"(?i)\b(?:lathe|turned|turning)\b")
AUTO_ESCALATE_3PLUS2_RULE = "AUTO_3AXIS_VERIFY_FAIL_ESCALATED_3PLUS2"
AUTO_ESCALATE_LATHE_3PLUS2_RULE = "AUTO_LATHE_VERIFY_FAIL_ESCALATED_3PLUS2"
# Auto-routed process -> (rule added on escalation, label for messages, RFQ text that pins that process)
_ESCALATABLE_PROCESSES: dict[str, tuple[str, str, re.Pattern[str]]] = {
    "cnc_3axis_mill": (AUTO_ESCALATE_3PLUS2_RULE, "3-axis", _RFQ_EXPLICIT_3AXIS_RE),
    ProcessType.MILL_3_AXIS.value: (AUTO_ESCALATE_3PLUS2_RULE, "3-axis", _RFQ_EXPLICIT_3AXIS_RE),
    "cnc_2axis_lathe": (AUTO_ESCALATE_LATHE_3PLUS2_RULE, "2-axis lathe", _RFQ_EXPLICIT_LATHE_RE),
    ProcessType.LATHE_2_AXIS.value: (AUTO_ESCALATE_LATHE_3PLUS2_RULE, "2-axis lathe", _RFQ_EXPLICIT_LATHE_RE),
}


def _try_escalate_failed_3axis_to_3plus2(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    cam_res: CamResult,
    body_verifs: list[VerificationReport],
    rfq: RfqBundle,
    drex_decisions: list[DrexBodyDecision],
    assembly: AssemblyAnalysis,
    *,
    snapshot_fn: Any,
    compile_fn: Any,
    verify_fn: Any,
) -> tuple[PartPolicyDecision, CamResult, list[VerificationReport], set[Path]] | None:
    """Re-plan an auto-routed 3-axis or lathe body as 3+2 when its program fails verification.

    Geometry heuristics cannot see every feature a vertical spindle or a lathe misses (small tooth
    flanks, side bosses, cross features on a mostly-round part). The verifier can. If the program
    fails and the customer did not ask for that process, compile the same body as 3+2 and keep it
    only when every report passes.
    Returns (decision, cam_result, verifications, files_before_escalation) or None.
    """
    from zerocam.decision.policy import evaluate_part_policy

    spec = _ESCALATABLE_PROCESSES.get(decision.process)
    if spec is None or not decision.is_machinable:
        return None
    rule, label, explicit_re = spec
    if not body_verifs or all(rep.passed for rep in body_verifs):
        return None
    raw = rfq.raw_email_text or ""
    if explicit_re.search(raw) and not _RFQ_3PLUS2_TEXT_RE.search(raw):
        return None
    if not assembly.step_path:
        return None

    drex = next(
        (d for d in drex_decisions if d.body_id == body.body_id),
        next((d for d in drex_decisions if d.body_name == body.name), None),
    )
    if drex is None:
        return None
    rfq_3plus2 = rfq.model_copy(
        update={"raw_email_text": raw + f"\nProcess: 3+2 indexed 5-axis (auto-escalated after {label} verification failure)."}
    )
    try:
        new_decision = evaluate_part_policy(body, drex, rfq_3plus2, assembly_body_count=len(assembly.bodies))
    except Exception:
        return None
    if new_decision.process != ProcessType.MILL_3PLUS2.value or not new_decision.is_machinable:
        return None
    new_decision.injected_cam_modifiers.setdefault("step_path", assembly.step_path)
    new_decision.policy_rules_triggered = [
        r for r in new_decision.policy_rules_triggered if r != "EXPLICIT_RFQ_3PLUS2_OVERRIDE"
    ] + [rule]
    failed_codes = sorted({iss.code.value for rep in body_verifs if not rep.passed for iss in rep.issues})
    new_decision.escalations = list(new_decision.escalations) + [
        f"{label} program failed verification ("
        + (", ".join(failed_codes[:4]) or "FAIL")
        + "); re-planned as 3+2 indexed 5-axis"
    ]

    files_before = snapshot_fn()
    try:
        new_cam = compile_fn(body, new_decision)
        if new_cam.status != "compiled" or not new_cam.setups:
            raise RuntimeError("3+2 escalation did not compile")
        new_cam, new_verifs = verify_fn(body, new_decision, new_cam)
    except Exception:
        for p in snapshot_fn() - files_before:
            p.unlink(missing_ok=True)
        return None
    if not new_verifs or not all(rep.passed for rep in new_verifs):
        for p in snapshot_fn() - files_before:
            p.unlink(missing_ok=True)
        return None
    return new_decision, new_cam, new_verifs, files_before


def _make_job_id(rfq_name: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", rfq_name).strip("_") or "rfq"
    return f"{safe}_{ts}"


def _build_offline_drex_decisions(
    assembly: AssemblyAnalysis,
    rfq: RfqBundle,
) -> list[DrexBodyDecision]:
    """Build deterministic geometry-based DrexBodyDecision stubs when offline mode is requested."""
    raw_lower = (rfq.raw_email_text or "").lower()
    default_mat = "al_6061"
    if "304" in raw_lower and "6061" not in raw_lower:
        default_mat = "ss_304"
    elif "316" in raw_lower and "6061" not in raw_lower:
        default_mat = "ss_316"
    elif "7075" in raw_lower:
        default_mat = "al_7075"
    # Same material vocabulary as DrexClient.offline_fallback (an RFQ for "1018 Mild Steel" was quoted as 6061).
    elif re.search(r"\b1018\b", raw_lower) or "mild steel" in raw_lower:
        default_mat = "mild_steel_1018"
    elif re.search(r"\b5052\b", raw_lower):
        default_mat = "al_5052"
    elif "brass" in raw_lower:
        default_mat = "brass_360"
    elif "delrin" in raw_lower or "acetal" in raw_lower or re.search(r"\bpom\b", raw_lower):
        default_mat = "delrin_pom"

    default_finish = "as_machined"
    if "clear anodize" in raw_lower:
        default_finish = "anodize_clear"
    elif "black anodize" in raw_lower:
        default_finish = "anodize_black"
    elif "bead blast" in raw_lower:
        default_finish = "bead_blast"

    from zerocam.decision.policy import _body_needs_auto_3plus2, _effective_max_depth_to_radius

    wants_3plus2 = bool(
        re.search(
            r"(?i)\b(?:3\s*\+\s*2|indexed\s+5[\s-]*axis|5[\s-]*axis\s+indexed|single\s+(?:vise\s+)?clamping|trunnion)\b",
            rfq.raw_email_text or "",
        )
    )
    decisions: list[DrexBodyDecision] = []
    for body in assembly.bodies:
        true_undercuts = [u for u in body.undercuts if not getattr(u, "is_reachable_3plus2", False)]
        has_true_int_uc = bool(getattr(body, "has_true_internal_undercut", False))
        max_dr = _effective_max_depth_to_radius(body)
        has_reachable_angled = bool(body.undercuts) and not true_undercuts and not has_true_int_uc
        if true_undercuts or has_true_int_uc or (max_dr is not None and max_dr >= 10.0):
            proc_key = "unmachinable_requires_5axis_or_edm"
            proc_probs = {proc_key: 0.95, "cnc_3axis_mill": 0.05}
        elif wants_3plus2:
            proc_key = "3plus2_indexed_5axis"
            proc_probs = {proc_key: 0.95, "cnc_3axis_mill": 0.05}
        elif has_reachable_angled or _body_needs_auto_3plus2(body):
            proc_key = "3plus2_indexed_5axis"
            proc_probs = {proc_key: 0.95, "cnc_3axis_mill": 0.05}
        elif body.sheet_metal.is_sheet_metal:
            proc_key = "laser_sheet_metal"
            proc_probs = {proc_key: 0.94, "cnc_3axis_mill": 0.06}
        elif body.is_rotationally_symmetric and body.rotational_symmetry_score >= 0.85:
            proc_key = "cnc_2axis_lathe"
            proc_probs = {proc_key: 0.94, "cnc_3axis_mill": 0.06}
        else:
            proc_key = "cnc_3axis_mill"
            proc_probs = {proc_key: 0.95, "cnc_2axis_lathe": 0.03}

        mat_key = default_mat
        if proc_key == "cnc_2axis_lathe" and "304" in raw_lower and "6061" in raw_lower:
            mat_key = "ss_304"

        decisions.append(
            DrexBodyDecision(
                body_id=body.body_id,
                body_name=body.name,
                process_probabilities=proc_probs,
                material_probabilities={mat_key: 0.85},
                finish_probabilities={default_finish: 0.85},
                recommended_process=proc_key,
                inferred_material=mat_key,
                inferred_finish=default_finish,
                image_1_cad_multiview_path=body.multiview_png_path
                or body.render_views.get("multiview"),
                image_2_drawing_path=rfq.drawing_png_files[0] if rfq.drawing_png_files else None,
            )
        )
    return decisions


def _collect_artifact_entries(
    out_dir: Path,
    job_id: str,
    assembly: AssemblyAnalysis,
    cam_results: list[CamResult],
    verifications: list[VerificationReport],
    rfq: RfqBundle,
) -> list[dict[str, Any]]:
    """Index all generated CAD/CAM/Verify/Quote files for manifest and web UI downloads."""
    body_lookup_paths: dict[Path, tuple[str, str]] = {}

    for b in assembly.bodies:
        if b.stl_path:
            body_lookup_paths[Path(b.stl_path).resolve()] = ("stl", b.name)
        mv = b.multiview_png_path or b.render_views.get("multiview")
        if mv:
            body_lookup_paths[Path(mv).resolve()] = ("multiview", b.name)

    for drw in rfq.drawing_png_files:
        p = Path(drw).resolve()
        if p.is_file():
            body_lookup_paths[p] = ("drawing", "")

    for cam in cam_results:
        for setup in cam.setups:
            if setup.nc_path:
                body_lookup_paths[Path(setup.nc_path).resolve()] = ("nc", cam.body_name)
            if setup.dxf_path:
                body_lookup_paths[Path(setup.dxf_path).resolve()] = ("dxf", cam.body_name)
        if cam.dxf_path:
            body_lookup_paths[Path(cam.dxf_path).resolve()] = ("dxf", cam.body_name)
        if cam.setup_sheet_html_path:
            body_lookup_paths[Path(cam.setup_sheet_html_path).resolve()] = (
                "setup_sheet_html",
                cam.body_name,
            )
        if cam.setup_sheet_json_path:
            body_lookup_paths[Path(cam.setup_sheet_json_path).resolve()] = (
                "setup_sheet_json",
                cam.body_name,
            )
        if cam.dfm_rejection and cam.dfm_rejection.report_path:
            body_lookup_paths[Path(cam.dfm_rejection.report_path).resolve()] = (
                "dfm_rejection",
                cam.body_name,
            )

    for v in verifications:
        if v.report_path:
            body_lookup_paths[Path(v.report_path).resolve()] = (
                "verification_report",
                v.body_name,
            )
        hm = v.deviation_heatmap_path or (v.independent_3d.heatmap_path if v.independent_3d else None)
        if hm:
            body_lookup_paths[Path(hm).resolve()] = (
                "deviation_heatmap",
                v.body_name,
            )

    entries: list[dict[str, Any]] = []
    seen_rel: set[str] = set()

    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(out_dir).as_posix()
        if rel.startswith("_uploaded_rfq/") or rel in seen_rel:
            continue
        seen_rel.add(rel)

        resolved = path.resolve()
        kind, body_name = body_lookup_paths.get(resolved, ("", ""))
        if not kind:
            lname = path.name.lower()
            if rel.startswith("third_party/"):
                kind = "third_party_validation" if lname.endswith(".json") else "third_party_camotics"
            elif lname == "quote.json":
                kind = "quote_json"
            elif lname == "quote.md":
                kind = "quote_md"
            elif lname == "fai_plan.json":
                kind = "fai_plan"
            elif lname.endswith("_setup_sheet.html"):
                kind = "setup_sheet_html"
            elif lname.endswith("_setup_sheet.json"):
                kind = "setup_sheet_json"
            elif lname == "deviation_heatmap.json" or lname.endswith("_deviation_heatmap.json"):
                kind = "deviation_heatmap"
            elif lname == "verification_report.json" or lname.endswith("_verification_report.json"):
                kind = "verification_report"
            elif lname.endswith("_dfm_rejection.json"):
                kind = "dfm_rejection"
            elif lname == "manifest.json":
                kind = "manifest"
            elif lname.endswith(".stl"):
                kind = "stl"
            elif lname.endswith(".nc"):
                kind = "nc"
            elif lname.endswith(".dxf"):
                kind = "dxf"
            elif lname.endswith(".html"):
                kind = "html"
            elif lname.endswith(".png"):
                kind = "drawing" if "drawing" in rel.lower() else "multiview"
            else:
                kind = mimetypes.guess_type(path.name)[0] or "artifact"

        entry: dict[str, Any] = {
            "name": path.name,
            "path": rel,
            "url": f"/api/artifacts/{job_id}/{rel}",
            "kind": kind,
            "size_bytes": path.stat().st_size,
        }
        if body_name:
            entry["body_name"] = body_name
        entries.append(entry)

    return entries


def compile_rfq(
    rfq_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    job_id: str | None = None,
    use_drex: bool = True,
    drex_client: DrexClient | None = None,
    initial_repair_params: dict[str, Any] | None = None,
    max_repair_iterations: int = 3,
    voxel_resolution_mm: float = 0.5,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> CompileManifest:
    """Execute the full Zero-CAM pipeline from an RFQ directory to verified NC + binding quote."""
    t0 = time.perf_counter()
    post = _normalize_post_processor(post_processor)
    rfq_path = Path(rfq_dir).resolve()

    resolved_job_id = job_id or (
        Path(output_dir).name if output_dir is not None else _make_job_id(rfq_path.name)
    )
    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (PROJECT_ROOT / "out" / resolved_job_id).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    drawings_dir = out_dir / "drawings"
    cad_dir = out_dir / "cad"
    cam_dir = out_dir / "cam"
    verify_dir = out_dir / "verify"

    # 1. Parse RFQ directory (STEP + email text + <=1024px normalized 2D drawing PNGs)
    rfq = parse_rfq_directory(rfq_path, rendered_dir=drawings_dir)
    if not rfq.primary_step_file:
        raise FileNotFoundError(f"No .step/.stp CAD file found in RFQ directory: {rfq_path}")

    # 2. Module A — STEP XCAF B-Rep analysis + canonical MCS STL + multi-view PNGs + BOM deduplication
    assembly = analyze_step_file(rfq.primary_step_file, output_dir=cad_dir)
    assembly = deduplicate_assembly_bodies(assembly)

    # 3. Module B — Multimodal Drex Max v1.1 evaluation + deterministic policy engine
    if use_drex:
        client = drex_client or DrexClient()
        drex_decisions = client.evaluate_assembly(assembly, rfq)
    else:
        drex_decisions = _build_offline_drex_decisions(assembly, rfq)

    decisions: list[PartPolicyDecision] = evaluate_assembly_policy(assembly, drex_decisions, rfq)

    # 3b. Tie drawing callouts (tight tolerance, thread, Ra) to the specific holes/faces they name (live Drex only).
    if use_drex and os.environ.get("ZEROCAM_FEATURE_BINDING", "1").strip() != "0":
        from zerocam.decision.feature_binding import bind_assembly_callouts

        bind_assembly_callouts(client, assembly, decisions)

    # 4. Module C & D — Deterministic CAM compilation + independent verification & closed-loop repair
    cam_results: list[CamResult] = []
    verifications: list[VerificationReport] = []
    errors: list[str] = []

    def _recompile_in_cam(
        b: BodyFeatures,
        d: PartPolicyDecision,
        _ignored_dir: Path,
        rp: dict[str, Any],
    ) -> CamResult:
        return _call_with_supported_kwargs(
            compile_body_cam,
            b,
            d,
            cam_dir,
            repair_params=rp,
            post_processor=post,
        )

    def _snapshot_files() -> set[Path]:
        return {p for d in (cam_dir, verify_dir) if d.is_dir() for p in d.rglob("*") if p.is_file()}

    for body_idx, (body, decision) in enumerate(zip(assembly.bodies, decisions)):
        if assembly.step_path and "step_path" not in decision.injected_cam_modifiers:
            decision.injected_cam_modifiers["step_path"] = assembly.step_path
        is_cots = _is_cots_decision(decision)
        if is_cots:
            # Let compile_body_cam return status="cots_purchased"; guard cleanly if older compiler lacks COTS branch
            cam_res = _call_with_supported_kwargs(
                compile_body_cam,
                body,
                decision,
                cam_dir,
                repair_params=initial_repair_params,
                post_processor=post,
            )
            if cam_res.status != "cots_purchased":
                if cam_res.dfm_rejection and cam_res.dfm_rejection.report_path:
                    Path(cam_res.dfm_rejection.report_path).unlink(missing_ok=True)
                cam_res = CamResult(
                    body_id=body.body_id,
                    body_name=body.name,
                    process=ProcessType.COTS_PURCHASED.value,
                    material_id=decision.material_id,
                    status="cots_purchased",
                    setups=[],
                    total_cycle_time_sec=0.0,
                    post_processor=post,
                )
            else:
                cam_res.post_processor = cam_res.post_processor or post
            cots_verif = _make_cots_verification_report(body, verify_dir, voxel_resolution_mm)
            cam_results.append(cam_res)
            verifications.append(cots_verif)
            continue

        files_before = _snapshot_files()
        cam_res = _call_with_supported_kwargs(
            compile_body_cam,
            body,
            decision,
            cam_dir,
            repair_params=initial_repair_params,
            post_processor=post,
        )
        if cam_res.status == "cots_purchased":
            cam_res.post_processor = cam_res.post_processor or post
            cots_verif = _make_cots_verification_report(body, verify_dir, voxel_resolution_mm)
            cam_results.append(cam_res)
            verifications.append(cots_verif)
            continue

        geom_for_verify = (
            assembly.step_path
            if (decision.process == ProcessType.MILL_3PLUS2.value and assembly.step_path)
            else (body.stl_path or assembly.step_path)
        )
        repaired_cam, body_verifs = _call_with_supported_kwargs(
            verify_and_repair_body,
            body,
            decision,
            cam_res,
            verify_dir,
            step_or_stl_path=geom_for_verify,
            max_iterations=max_repair_iterations,
            initial_repair_params=initial_repair_params,
            recompile_fn=_recompile_in_cam,
            resolution_mm=voxel_resolution_mm,
            post_processor=post,
        )
        repaired_cam.post_processor = repaired_cam.post_processor or post

        escalated = _try_escalate_failed_3axis_to_3plus2(
            body,
            decision,
            repaired_cam,
            body_verifs,
            rfq,
            drex_decisions,
            assembly,
            snapshot_fn=_snapshot_files,
            compile_fn=lambda b, d: _call_with_supported_kwargs(
                compile_body_cam, b, d, cam_dir, repair_params=initial_repair_params, post_processor=post
            ),
            verify_fn=lambda b, d, c: _call_with_supported_kwargs(
                verify_and_repair_body,
                b,
                d,
                c,
                verify_dir,
                step_or_stl_path=assembly.step_path,
                max_iterations=max_repair_iterations,
                initial_repair_params=initial_repair_params,
                recompile_fn=_recompile_in_cam,
                resolution_mm=voxel_resolution_mm,
                post_processor=post,
            ),
        )
        if escalated is not None:
            decision, repaired_cam, body_verifs, files_before_escalation = escalated
            new_files = _snapshot_files() - files_before_escalation
            for stale in files_before_escalation - files_before - new_files:
                stale.unlink(missing_ok=True)
            decisions[body_idx] = decision
            repaired_cam.post_processor = repaired_cam.post_processor or post

        cam_results.append(repaired_cam)
        verifications.extend(body_verifs)
        for rep in body_verifs:
            if not rep.passed and rep.status == "FAIL":
                errors.append(
                    f"{body.name} ({rep.setup_id}) failed verification: "
                    + "; ".join(f"{iss.code.value}: {iss.message}" for iss in rep.issues[:3])
                )

    # 4b. Independent third-party RS-274 validation (pygcode / optional CAMotics)
    tp_results: list[dict[str, Any]] = []
    verif_by_key: dict[tuple[str, str], VerificationReport] = {
        (rep.body_id or rep.body_name, rep.setup_id): rep for rep in verifications
    }
    verif_by_name_key: dict[tuple[str, str], VerificationReport] = {
        (rep.body_name, rep.setup_id): rep for rep in verifications
    }

    for cam_res in cam_results:
        for setup in cam_res.setups:
            if not setup.nc_path:
                continue
            nc_file = Path(setup.nc_path)
            if not nc_file.is_file():
                continue
            tp_res = _call_with_supported_kwargs(
                validate_gcode_third_party,
                nc_file,
                process=setup.process or cam_res.process,
                material=cam_res.material_id,
                artifacts_dir=out_dir,
            )
            rep = verif_by_key.get((cam_res.body_id, setup.setup_id)) or verif_by_name_key.get(
                (cam_res.body_name, setup.setup_id)
            )
            if rep is not None:
                rep.third_party_validation = tp_res
                if rep.report_path:
                    Path(rep.report_path).write_text(rep.model_dump_json(indent=2), encoding="utf-8")

            tp_entry = dict(tp_res)
            tp_entry["body_id"] = cam_res.body_id
            tp_entry["body_name"] = cam_res.body_name
            tp_entry["setup_id"] = setup.setup_id
            tp_results.append(tp_entry)

            if not tp_res.get("passed", False):
                err_msgs = "; ".join(
                    str(iss.get("message", "")) for iss in tp_res.get("issues", [])[:3]
                )
                errors.append(
                    f"{cam_res.body_name} ({setup.setup_id}) failed third-party validation "
                    f"({tp_res.get('engine', 'pygcode')}): {err_msgs}"
                )

    tp_nc_count = len(tp_results)
    tp_passed_count = sum(1 for r in tp_results if r.get("passed"))
    tp_failed_count = tp_nc_count - tp_passed_count
    tp_camotics_avail = any(bool(r.get("camotics_available")) for r in tp_results)
    tp_pygcode_ver = next((str(r.get("pygcode_version")) for r in tp_results if r.get("pygcode_version")), "")
    tp_max_arc_err = max((float(r.get("max_arc_radius_error_mm", 0.0)) for r in tp_results), default=0.0)
    third_party_summary: dict[str, Any] = {
        "passed": tp_failed_count == 0,
        "engine": "camotics+pygcode" if tp_camotics_avail else "pygcode",
        "nc_count": tp_nc_count,
        "passed_count": tp_passed_count,
        "failed_count": tp_failed_count,
        "pygcode_version": tp_pygcode_ver,
        "camotics_available": tp_camotics_avail,
        "max_arc_radius_error_mm": round(tp_max_arc_err, 6),
        "results": tp_results,
    }
    third_party_dir = out_dir / "third_party"
    third_party_dir.mkdir(parents=True, exist_ok=True)
    third_party_json_path = third_party_dir / "third_party_validation.json"
    third_party_json_path.write_text(json.dumps(third_party_summary, indent=2), encoding="utf-8")

    # 4c. Machinist Setup Sheets (HTML + JSON) & AS9102 FAI Plan
    setup_sheet_paths: dict[str, str] = {}
    for body, decision, cam_res in zip(assembly.bodies, decisions, cam_results):
        if _is_cots_decision(decision) or cam_res.status != "compiled" or not cam_res.setups:
            continue
        body_verifs = [
            v
            for v in verifications
            if v.body_id == body.body_id or (not v.body_id and v.body_name == body.name)
        ]
        html_path, json_path = generate_setup_sheet(body, decision, cam_res, body_verifs, cam_dir)
        cam_res.setup_sheet_html_path = html_path
        cam_res.setup_sheet_json_path = json_path
        setup_sheet_paths[body.body_id] = html_path

    fai_plan = generate_fai_plan(resolved_job_id, assembly, decisions, out_dir)

    # Collect multimodal CAM mutations across all setups/bodies
    multimodal_cam_mutations: list[dict[str, Any]] = []
    for cam_res in cam_results:
        setup_muts_found = False
        for setup in cam_res.setups:
            for mut in setup.cam_mutations:
                setup_muts_found = True
                multimodal_cam_mutations.append(
                    {
                        **mut,
                        "body_id": cam_res.body_id,
                        "body_name": cam_res.body_name,
                        "setup_id": mut.get("setup_id") or setup.setup_id,
                    }
                )
        if not setup_muts_found and cam_res.multimodal_cam_mutations:
            for mut in cam_res.multimodal_cam_mutations:
                multimodal_cam_mutations.append(
                    {
                        **mut,
                        "body_id": cam_res.body_id,
                        "body_name": cam_res.body_name,
                        "setup_id": mut.get("setup_id") or "",
                    }
                )

    # Write combined verification_report.json at job root for unified export
    combined_verif_path = out_dir / "verification_report.json"
    combined_verif_path.write_text(
        "[\n" + ",\n".join(v.model_dump_json(indent=2) for v in verifications) + "\n]\n",
        encoding="utf-8",
    )

    # 5. Module E — Commercial bar nesting + binding quote (quote.json & quote.md)
    quote = quote_assembly(
        rfq=rfq,
        assembly=assembly,
        decisions=decisions,
        cam_results=cam_results,
        verifications=verifications,
        output_dir=out_dir,
    )

    total_duration_sec = round(time.perf_counter() - t0, 3)
    total_drex_cost = round(
        sum(
            d.drex_decision.total_cost_usd
            for d in decisions
            if d.drex_decision is not None
        ),
        8,
    )
    drex_model_used = _resolve_drex_model_used(decisions, use_drex)
    compiled_at = datetime.now(timezone.utc).isoformat()
    status = "completed" if not errors else "partial"

    manifest = CompileManifest(
        job_id=resolved_job_id,
        rfq_name=rfq.rfq_name,
        compiled_at=compiled_at,
        total_duration_sec=total_duration_sec,
        total_drex_cost_usd=total_drex_cost,
        rfq_bundle=rfq,
        output_dir=str(out_dir),
        status=status,
        assembly=assembly,
        decisions=decisions,
        cam_results=cam_results,
        verifications=verifications,
        quote=quote,
        multimodal_cam_mutations=multimodal_cam_mutations,
        third_party_validation=third_party_summary,
        artifacts={},
        errors=errors,
        post_processor=post,
        drex_model_used=drex_model_used,
        fai_plan_path=fai_plan.report_path,
        setup_sheet_paths=setup_sheet_paths,
    )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    files_index = _collect_artifact_entries(
        out_dir=out_dir,
        job_id=resolved_job_id,
        assembly=assembly,
        cam_results=cam_results,
        verifications=verifications,
        rfq=rfq,
    )
    manifest.artifacts = {
        "files": files_index,
        "manifest_json": str(manifest_path),
        "quote_json": quote.quote_json_path or str(out_dir / "quote.json"),
        "quote_md": quote.quote_md_path or str(out_dir / "quote.md"),
        "verification_report_json": str(combined_verif_path),
        "third_party_validation_json": str(third_party_json_path),
        "fai_plan_json": fai_plan.report_path,
        "setup_sheets": setup_sheet_paths,
    }
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


_STEP_EXTS = {".step", ".stp"}
_TEXT_EXTS = {".txt", ".md"}
_DRAWING_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}


def _discover_external_step_files(ext_root: Path) -> list[Path]:
    """Find STEP files directly in `ext_root`, or recursively if none sit at top level."""
    top_level = sorted(
        p
        for p in ext_root.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _STEP_EXTS
    )
    if top_level:
        return top_level
    return sorted(
        p
        for p in ext_root.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(ext_root).parts)
        and p.suffix.lower() in _STEP_EXTS
    )


def _stage_external_step_rfq(
    step_path: Path,
    ext_root: Path,
    staged_dir: Path,
    total_steps: int,
) -> None:
    """Stage a single STEP file along with matching RFQ email/drawing context if present."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, staged_dir / step_path.name)

    stem_lower = step_path.stem.lower()
    search_dirs: list[Path] = [step_path.parent]
    if ext_root not in search_dirs:
        search_dirs.append(ext_root)

    copied_names: set[str] = {step_path.name}

    def _copy_once(src: Path, dest_name: str | None = None) -> None:
        name = dest_name or src.name
        if name in copied_names:
            return
        shutil.copy2(src, staged_dir / name)
        copied_names.add(name)

    # Match per-part RFQ text/drawings by stem prefix
    found_part_rfq = False
    found_part_drawing = False
    for sdir in search_dirs:
        for cand in sorted(sdir.iterdir()):
            if not cand.is_file() or cand.name.startswith("."):
                continue
            cand_lower = cand.stem.lower()
            suf_lower = cand.suffix.lower()
            if suf_lower in _TEXT_EXTS and (
                cand_lower == f"{stem_lower}_rfq"
                or cand_lower == stem_lower
                or cand_lower.startswith(f"{stem_lower}_")
            ):
                _copy_once(cand)
                found_part_rfq = True
            elif suf_lower in _DRAWING_EXTS and (
                cand_lower == f"{stem_lower}_drawing"
                or cand_lower == stem_lower
                or cand_lower.startswith(f"{stem_lower}_")
            ):
                _copy_once(cand)
                found_part_drawing = True

    if not found_part_rfq:
        for sdir in search_dirs:
            for cand in sorted(sdir.iterdir()):
                if (
                    cand.is_file()
                    and cand.suffix.lower() in _TEXT_EXTS
                    and cand.name.lower() in ("rfq_email.txt", "rfq.txt", "email.txt", "rfq_email.md")
                ):
                    _copy_once(cand)
                    found_part_rfq = True
                    break
            if found_part_rfq:
                break

    if total_steps == 1:
        for cand in sorted(step_path.parent.iterdir()):
            if not cand.is_file() or cand.name.startswith("."):
                continue
            suf = cand.suffix.lower()
            if (not found_part_rfq and suf in _TEXT_EXTS and cand.name.lower() != "readme.md") or (
                not found_part_drawing and suf in _DRAWING_EXTS
            ):
                _copy_once(cand)


def _render_eval_external_html(summary: dict[str, Any]) -> str:
    """Render a standalone HTML report for `evaluate_external_directory`."""
    rows_html: list[str] = []
    for part in summary.get("parts", []):
        is_cots = bool(part.get("is_cots"))
        is_rejected = bool(part.get("dfm_rejected"))
        if is_cots:
            dfm_badge = '<span class="badge cots">COTS</span>'
        elif is_rejected:
            dfm_badge = '<span class="badge warn">DFM_REJECTED</span>'
        elif part.get("passed"):
            dfm_badge = '<span class="badge ok">PASS</span>'
        else:
            dfm_badge = '<span class="badge err">FAIL</span>'

        tp_badge = (
            '<span class="badge muted">N/A</span>'
            if (is_cots or is_rejected)
            else (
                '<span class="badge ok">PASS</span>'
                if part.get("third_party_passed")
                else '<span class="badge err">FAIL</span>'
            )
        )
        setups_str = ", ".join(part.get("setups") or []) or "-"
        rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(part.get('step_file', '')))}</td>"
            f"<td>{html.escape(str(part.get('body_name', '')))}</td>"
            f"<td>{html.escape(str(part.get('process', '')))}</td>"
            f"<td>{html.escape(str(part.get('material_id', '')))}</td>"
            f"<td>{html.escape(setups_str)}</td>"
            f"<td class=\"num\">{float(part.get('cycle_time_sec', 0.0)):.2f}s</td>"
            f"<td class=\"num\">{float(part.get('completeness_pct', 0.0)):.2f}%</td>"
            f"<td class=\"num\">{int(part.get('gouge_voxel_count', 0))} / {int(part.get('rapid_collision_count', 0))}</td>"
            f"<td>{dfm_badge}</td>"
            f"<td>{tp_badge}</td>"
            f"<td class=\"num\">${float(part.get('unit_price_usd', 0.0)):,.2f}</td>"
            "</tr>"
        )

    errors_html = ""
    if summary.get("errors"):
        items = "".join(f"<li>{html.escape(str(err))}</li>" for err in summary["errors"])
        errors_html = f"<section class=\"errors\"><h2>Errors</h2><ul>{items}</ul></section>"

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Zero-CAM External Evaluation Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
    .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 18px; }}
    .cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px 16px; min-width: 130px; }}
    .card .k {{ color: #94a3b8; font-size: 12px; }}
    .card .v {{ font-size: 20px; font-weight: 600; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .badge.ok {{ background: #14532d; color: #86efac; }}
    .badge.cots {{ background: #1e3a8a; color: #93c5fd; }}
    .badge.warn {{ background: #78350f; color: #fde68a; }}
    .badge.err {{ background: #7f1d1d; color: #fca5a5; }}
    .badge.muted {{ background: #334155; color: #cbd5e1; }}
    .errors {{ margin-top: 18px; padding: 12px 16px; background: #450a0a; border: 1px solid #991b1b; border-radius: 8px; }}
  </style>
</head>
<body>
  <h1>Zero-CAM External STEP Evaluation Report</h1>
  <div class="meta">Source: {html.escape(str(summary.get('external_dir', '')))} | Generated: {html.escape(str(summary.get('generated_at_utc', '')))} | Mode: {html.escape('Drex live' if summary.get('use_drex') else 'Offline fallback')} | Post: {html.escape(str(summary.get('post_processor', DEFAULT_POST_PROCESSOR)))}</div>
  <div class="cards">
    <div class="card"><div class="k">STEP Files</div><div class="v">{int(summary.get('step_count', 0))}</div></div>
    <div class="card"><div class="k">Total Bodies</div><div class="v">{int(summary.get('body_count', 0))}</div></div>
    <div class="card"><div class="k">Verify Passed</div><div class="v">{int(summary.get('passed_count', 0))} / {int(summary.get('machinable_count', 0))}</div></div>
    <div class="card"><div class="k">COTS Hardware</div><div class="v">{int(summary.get('cots_count', 0))}</div></div>
    <div class="card"><div class="k">DFM Rejected</div><div class="v">{int(summary.get('dfm_rejected_count', 0))}</div></div>
    <div class="card"><div class="k">3rd-Party pygcode</div><div class="v">{int(summary.get('third_party_passed_count', 0))} / {int(summary.get('third_party_nc_count', 0))}</div></div>
    <div class="card"><div class="k">Failures / Errors</div><div class="v">{int(summary.get('failed_count', 0)) + int(summary.get('error_count', 0))}</div></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>STEP File</th><th>Body</th><th>Process</th><th>Material</th><th>Setups</th>
        <th>Cycle Time</th><th>Completeness</th><th>Gouge / Rapid</th>
        <th>Verify / DFM</th><th>pygcode</th><th>Unit Price</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {errors_html}
</body>
</html>
"""


def evaluate_external_directory(
    external_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    use_drex: bool = True,
    voxel_resolution_mm: float = 0.5,
    post_processor: str = DEFAULT_POST_PROCESSOR,
) -> dict[str, Any]:
    """Compile and evaluate every `.step`/`.stp` model in `external_dir`, writing JSON & HTML reports."""
    post = _normalize_post_processor(post_processor)
    ext_root = Path(external_dir).resolve()
    if not ext_root.exists():
        raise FileNotFoundError(f"External directory does not exist: {ext_root}")
    if not ext_root.is_dir():
        raise NotADirectoryError(f"External path is not a directory: {ext_root}")

    step_files = _discover_external_step_files(ext_root)
    if not step_files:
        raise FileNotFoundError(f"No .step/.stp files found in {ext_root}")

    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (PROJECT_ROOT / "out" / f"eval_external_{_make_job_id(ext_root.name)}").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    parts_summary: list[dict[str, Any]] = []
    files_summary: list[dict[str, Any]] = []
    errors: list[str] = []
    used_slugs: set[str] = set()

    total_tp_nc = 0
    total_tp_passed = 0

    for idx, step_path in enumerate(step_files):
        base_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", step_path.stem).strip("_") or f"part_{idx}"
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{suffix}"
            suffix += 1
        used_slugs.add(slug)

        staged_dir = out_dir / "staged" / slug
        job_out = out_dir / "jobs" / slug
        _stage_external_step_rfq(step_path, ext_root, staged_dir, len(step_files))

        try:
            manifest = compile_rfq(
                staged_dir,
                output_dir=job_out,
                job_id=f"eval_{slug}",
                use_drex=use_drex,
                voxel_resolution_mm=voxel_resolution_mm,
                post_processor=post,
            )
        except Exception as exc:
            err_msg = f"{step_path.name}: {type(exc).__name__}: {exc}"
            errors.append(err_msg)
            files_summary.append({"step_file": step_path.name, "status": "error", "error": err_msg})
            continue

        tp_info = manifest.third_party_validation or {}
        total_tp_nc += int(tp_info.get("nc_count", 0))
        total_tp_passed += int(tp_info.get("passed_count", 0))
        if manifest.errors:
            errors.extend(f"{step_path.name}: {e}" for e in manifest.errors)

        dec_by_id = {d.body_id: d for d in manifest.decisions}
        cam_by_id = {c.body_id: c for c in manifest.cam_results}
        quote_by_id = {
            pq.body_id: pq for pq in (manifest.quote.part_quotes if manifest.quote else [])
        }
        cots_by_id = {
            item.body_id: item for item in (manifest.quote.cots_bom if manifest.quote else [])
        }
        verifs_by_id: dict[str, list[VerificationReport]] = {}
        for v in manifest.verifications:
            verifs_by_id.setdefault(v.body_id or v.body_name, []).append(v)

        bodies = manifest.assembly.bodies if manifest.assembly else []
        for body in bodies:
            dec = dec_by_id.get(body.body_id)
            cam = cam_by_id.get(body.body_id)
            pq = quote_by_id.get(body.body_id)
            cots_item = cots_by_id.get(body.body_id)
            reps = verifs_by_id.get(body.body_id) or verifs_by_id.get(body.name) or []

            is_cots = _is_cots_decision(dec) or (cam is not None and cam.status == "cots_purchased")
            is_dfm_rejected = (not is_cots) and (
                (dec is not None and not dec.is_machinable)
                or (cam is not None and cam.status == "rejected")
            )
            exec_reps = [r for r in reps if r.status != "SKIPPED"]
            chained_reps = [r for r in exec_reps if r.is_chained_multisetup]
            primary_rep = chained_reps[-1] if chained_reps else (exec_reps[-1] if exec_reps else (reps[0] if reps else None))

            verify_passed = (
                True
                if (is_cots or is_dfm_rejected)
                else (bool(exec_reps) and all(r.passed for r in exec_reps))
            )
            tp_passed = (
                True
                if (is_cots or is_dfm_rejected)
                else all(bool(r.third_party_validation.get("passed", False)) for r in exec_reps)
            )
            tp_engine = (
                primary_rep.third_party_validation.get("engine", "pygcode")
                if primary_rep and primary_rep.third_party_validation
                else "pygcode"
            )
            indep_3d_vals = [
                r.independent_3d.max_gouge_depth_mm
                for r in exec_reps
                if r.independent_3d is not None
            ]
            indep_3d_max_gouge = round(max(indep_3d_vals), 4) if indep_3d_vals else None
            indep_3d_p95_vals = [
                r.independent_3d.p95_surface_deviation_mm
                for r in exec_reps
                if r.independent_3d is not None
            ]
            indep_3d_p95_dev = round(max(indep_3d_p95_vals), 4) if indep_3d_p95_vals else None
            indep_3d_uc_vals = [
                r.independent_3d.max_undercut_excess_mm
                for r in exec_reps
                if r.independent_3d is not None
            ]
            indep_3d_max_uc = round(max(indep_3d_uc_vals), 4) if indep_3d_uc_vals else None
            inst_count = max(1, int(getattr(body, "instance_count", 1) or 1))
            nc_count = len(cam.setups) if (cam is not None and cam.setups) else 0
            redesign_recs = [r.model_dump() for r in dec.redesign_recommendations] if dec else []

            if is_cots:
                verify_status = "COTS"
                unit_price = round(
                    cots_item.unit_cost_usd if cots_item else (dec.cots_unit_cost_usd if dec else 0.0),
                    2,
                )
                total_price = round(cots_item.total_cost_usd if cots_item else unit_price * inst_count, 2)
            else:
                verify_status = "DFM_REJECTED" if is_dfm_rejected else ("PASS" if verify_passed else "FAIL")
                unit_price = round(pq.unit_price_usd, 2) if pq else 0.0
                total_price = round(pq.total_price_usd, 2) if pq else 0.0

            parts_summary.append(
                {
                    "step_file": step_path.name,
                    "body_id": body.body_id,
                    "body_name": body.name,
                    "instance_count": inst_count,
                    "process": dec.process if dec else (cam.process if cam else ""),
                    "part_category": dec.part_category if dec else ("cots_hardware" if is_cots else "custom_machined"),
                    "is_cots": is_cots,
                    "material_id": dec.material_id if dec else (cam.material_id if cam else ""),
                    "setups": [s.setup_id for s in cam.setups] if cam else [],
                    "nc_count": nc_count,
                    "cycle_time_sec": round(
                        pq.cycle_time_sec if pq else (cam.total_cycle_time_sec if cam else 0.0), 2
                    ),
                    "completeness_pct": round(primary_rep.target_completeness_pct, 2) if primary_rep else 0.0,
                    "gouge_voxel_count": sum(r.gouge_voxel_count for r in exec_reps),
                    "rapid_collision_count": sum(r.rapid_collision_count for r in exec_reps),
                    "fixture_collision_count": sum(r.fixture_collision_count for r in exec_reps),
                    "physics_violation_count": sum(r.physics_violation_count for r in exec_reps),
                    "independent_3d_max_gouge_mm": indep_3d_max_gouge,
                    "independent_3d_p95_dev_mm": indep_3d_p95_dev,
                    "independent_3d_max_undercut_mm": indep_3d_max_uc,
                    "passed": verify_passed,
                    "verify_status": verify_status,
                    "third_party_passed": tp_passed if nc_count > 0 else None,
                    "third_party_engine": tp_engine if nc_count > 0 else None,
                    "dfm_rejected": is_dfm_rejected,
                    "dfm_reasons": [] if is_cots else (
                        list(cam.dfm_rejection.reasons)
                        if (cam and cam.dfm_rejection)
                        else (list(dec.dfm_reasons) if dec else [])
                    ),
                    "redesign_recommendations": redesign_recs,
                    "unit_price_usd": unit_price,
                    "total_price_usd": total_price,
                    "setup_sheet_html_path": cam.setup_sheet_html_path if cam else None,
                    "fai_plan_path": manifest.fai_plan_path,
                    "manifest_path": str(job_out / "manifest.json"),
                }
            )

        # If an all-COTS bearing assembly collapsed into a single SKU in quote.cots_bom, reflect 1 SKU row cleanly.
        if (
            manifest.quote is not None
            and not manifest.quote.part_quotes
            and len(manifest.quote.cots_bom) == 1
            and manifest.quote.cots_bom[0].category == "cots_bearing_assembly"
            and len(bodies) > 1
        ):
            sku = manifest.quote.cots_bom[0]
            parts_summary = [p for p in parts_summary if p["step_file"] != step_path.name]
            parts_summary.append(
                {
                    "step_file": step_path.name,
                    "body_id": sku.body_id,
                    "body_name": sku.body_name,
                    "instance_count": sku.instance_count,
                    "process": "cots_purchased",
                    "part_category": sku.category,
                    "is_cots": True,
                    "material_id": "STEEL1018",
                    "setups": [],
                    "nc_count": 0,
                    "cycle_time_sec": 0.0,
                    "completeness_pct": 0.0,
                    "gouge_voxel_count": 0,
                    "rapid_collision_count": 0,
                    "fixture_collision_count": 0,
                    "physics_violation_count": 0,
                    "independent_3d_max_gouge_mm": None,
                    "independent_3d_p95_dev_mm": None,
                    "independent_3d_max_undercut_mm": None,
                    "passed": True,
                    "verify_status": "COTS",
                    "third_party_passed": None,
                    "third_party_engine": None,
                    "dfm_rejected": False,
                    "dfm_reasons": [],
                    "redesign_recommendations": [],
                    "unit_price_usd": sku.unit_cost_usd,
                    "total_price_usd": sku.total_cost_usd,
                    "setup_sheet_html_path": None,
                    "fai_plan_path": manifest.fai_plan_path,
                    "manifest_path": str(job_out / "manifest.json"),
                }
            )

        files_summary.append(
            {
                "step_file": step_path.name,
                "status": manifest.status,
                "body_count": len(bodies),
                "post_processor": manifest.post_processor,
                "manifest_path": str(job_out / "manifest.json"),
                "fai_plan_path": manifest.fai_plan_path,
                "third_party_passed": bool(tp_info.get("passed", True)),
            }
        )

    cots_count = sum(1 for p in parts_summary if p["is_cots"])
    dfm_rejected_count = sum(1 for p in parts_summary if p["dfm_rejected"])
    machinable_parts = [p for p in parts_summary if not p["dfm_rejected"] and not p["is_cots"]]
    multi_setup_count = sum(1 for p in machinable_parts if len(p.get("setups") or []) > 1)
    max_indep_3d_gouge = max(
        (float(p["independent_3d_max_gouge_mm"]) for p in machinable_parts if p.get("independent_3d_max_gouge_mm") is not None),
        default=0.0,
    )
    passed_count = sum(1 for p in machinable_parts if p["passed"])
    failed_count = len(machinable_parts) - passed_count
    error_count = sum(1 for f in files_summary if f.get("status") == "error")
    tp_failed_parts = sum(1 for p in machinable_parts if not p["third_party_passed"])

    summary_json_path = out_dir / "eval_external_summary.json"
    report_html_path = out_dir / "eval_external_report.html"

    summary: dict[str, Any] = {
        "external_dir": str(ext_root),
        "output_dir": str(out_dir),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "use_drex": bool(use_drex),
        "post_processor": post,
        "voxel_resolution_mm": float(voxel_resolution_mm),
        "step_count": len(step_files),
        "body_count": len(parts_summary),
        "machinable_count": len(machinable_parts),
        "cots_count": cots_count,
        "multi_setup_count": multi_setup_count,
        "dfm_rejected_count": dfm_rejected_count,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "error_count": error_count,
        "independent_3d_max_gouge_mm": round(max_indep_3d_gouge, 4),
        "third_party_nc_count": total_tp_nc,
        "third_party_passed_count": total_tp_passed,
        "third_party_failed_count": total_tp_nc - total_tp_passed + tp_failed_parts,
        "all_passed": (
            error_count == 0
            and failed_count == 0
            and (total_tp_nc - total_tp_passed) == 0
            and tp_failed_parts == 0
        ),
        "summary_json_path": str(summary_json_path),
        "report_html_path": str(report_html_path),
        "files": files_summary,
        "parts": parts_summary,
        "errors": errors,
    }

    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_html_path.write_text(_render_eval_external_html(summary), encoding="utf-8")
    return summary


run_pipeline = compile_rfq
