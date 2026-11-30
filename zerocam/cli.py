"""Zero-CAM CLI entrypoints (`zerocam compile`, `zerocam verify`, `zerocam serve`, `zerocam eval-external`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from zerocam.config import DEFAULT_POST_PROCESSOR, SUPPORTED_POST_PROCESSORS


def _is_cots_decision(dec: object) -> bool:
    return bool(
        getattr(dec, "is_cots", False)
        or str(getattr(dec, "part_category", "") or "").lower().startswith("cots_")
        or str(getattr(dec, "process", "") or "").lower() == "cots_purchased"
    )


def _cmd_compile(args: argparse.Namespace) -> int:
    from zerocam.pipeline import compile_rfq

    manifest = compile_rfq(
        rfq_dir=args.rfq_dir,
        output_dir=args.out,
        job_id=args.job_id,
        use_drex=not args.offline,
        voxel_resolution_mm=args.resolution,
        post_processor=args.post,
    )

    if args.json:
        print(manifest.model_dump_json(indent=2))
    else:
        asm = manifest.assembly
        body_count = asm.body_count if asm else 0
        cots_count = sum(1 for d in manifest.decisions if _is_cots_decision(d))
        multi_setup_count = sum(1 for c in manifest.cam_results if len(c.setups) > 1)
        indep_gouges = [
            v.independent_3d.max_gouge_depth_mm
            for v in manifest.verifications
            if v.independent_3d is not None
        ]
        max_indep_gouge = max(indep_gouges) if indep_gouges else None

        print(f"Zero-CAM Compile [{manifest.status.upper()}] job_id={manifest.job_id}")
        print(
            f"  RFQ: {manifest.rfq_name} | Bodies: {body_count} | "
            f"Post: {manifest.post_processor} | Duration: {manifest.total_duration_sec:.2f}s"
        )
        summary_bits = [
            f"Drex: {manifest.drex_model_used or 'n/a'} (${manifest.total_drex_cost_usd:.6f})",
            f"COTS: {cots_count}",
            f"Multi-setup: {multi_setup_count}",
        ]
        if max_indep_gouge is not None:
            summary_bits.append(f"Indep-3D max gouge: {max_indep_gouge:.4f}mm")
        print("  " + " | ".join(summary_bits))

        for dec in manifest.decisions:
            tag = "COTS" if _is_cots_decision(dec) else ("OK" if dec.is_machinable else "DFM_REJECTED")
            esc = " [ESCALATED]" if dec.escalation_required else ""
            print(f"  - {dec.body_name}: {dec.process} ({dec.material_id}) [{tag}]{esc}")
        for ver in manifest.verifications:
            indep_str = (
                f", 3d_gouge={ver.independent_3d.max_gouge_depth_mm:.4f}mm"
                if ver.independent_3d is not None
                else ""
            )
            print(
                f"  - Verify {ver.body_name} [{ver.setup_id}]: {ver.status} "
                f"(completeness={ver.target_completeness_pct:.1f}%, repairs={ver.repair_iterations_used}"
                f"{indep_str}, cert={ver.certificate_hash[:12]})"
            )
        if manifest.setup_sheet_paths:
            print(f"  Setup Sheets ({len(manifest.setup_sheet_paths)}):")
            for bid, spath in manifest.setup_sheet_paths.items():
                print(f"    - {bid}: {spath}")
        if manifest.fai_plan_path:
            print(f"  FAI Plan: {manifest.fai_plan_path}")
        if manifest.quote:
            cots_note = (
                f" (+ {len(manifest.quote.cots_bom)} COTS BOM ${manifest.quote.cots_total_usd:,.2f})"
                if manifest.quote.cots_bom
                else ""
            )
            print(f"  Quote Total: ${manifest.quote.total_price_usd:,.2f}{cots_note} -> {manifest.quote.quote_md_path}")
        print(f"  Manifest: {Path(manifest.output_dir) / 'manifest.json'}")

    failed_executable = any(v.status == "FAIL" for v in manifest.verifications)
    return 1 if failed_executable else 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from zerocam.cad import analyze_step_file
    from zerocam.models import BodyFeatures
    from zerocam.verify.verifier import verify_nc_program

    geom_path = Path(args.step).resolve()
    body_obj: BodyFeatures | None = None

    if geom_path.suffix.lower() in (".step", ".stp"):
        asm = analyze_step_file(geom_path)
        if args.body:
            target_lower = args.body.strip().lower()
            body_obj = next(
                (b for b in asm.bodies if b.name.lower() == target_lower or b.body_id.lower() == target_lower),
                None,
            )
            if body_obj is None:
                available = ", ".join(b.name for b in asm.bodies)
                raise SystemExit(f"Body {args.body!r} not found in {geom_path.name} (available: {available})")
        elif len(asm.bodies) == 1:
            body_obj = asm.bodies[0]
        elif asm.bodies:
            body_obj = asm.bodies[0]

    target_arg: BodyFeatures | Path = (
        Path(body_obj.stl_path) if (body_obj and body_obj.stl_path and Path(body_obj.stl_path).is_file()) else geom_path
    )

    report = verify_nc_program(
        gcode_path=args.gcode,
        body_or_step_path=target_arg,
        material_id=args.material,
        process=args.process,
        body=body_obj,
        setup_id=args.setup_id,
        resolution_mm=args.resolution,
        dxf_path=args.dxf,
        output_dir=args.out,
        report_path=args.report,
    )

    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(
            f"Zero-CAM Verify [{report.status}] {report.body_name} ({report.setup_id}) "
            f"| completeness={report.target_completeness_pct:.1f}% "
            f"| gouges={report.gouge_voxel_count} | rapids={report.rapid_collision_count} "
            f"| fixtures={report.fixture_collision_count} | physics={report.physics_violation_count}"
        )
        print(
            f"  max_P={report.max_spindle_power_kw:.2f}kW | max_defl={report.max_deflection_mm:.4f}mm "
            f"| max_rpm={report.max_rpm_observed} | cert={report.certificate_hash}"
        )
        for iss in report.issues:
            loc = f" line {iss.line_number}" if iss.line_number else ""
            print(f"  [{iss.severity.upper()}] {iss.code.value}{loc}: {iss.message}")

    return 0 if report.passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from zerocam.server import run_server

    run_server(host=args.host, port=args.port)
    return 0


def _cmd_eval_external(args: argparse.Namespace) -> int:
    from zerocam.pipeline import evaluate_external_directory

    summary = evaluate_external_directory(
        external_dir=args.external_dir,
        output_dir=args.out,
        use_drex=not args.offline,
        voxel_resolution_mm=args.resolution,
        post_processor=args.post,
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Zero-CAM External Eval [post={summary.get('post_processor', args.post)}]: "
            f"{summary['step_count']} STEP(s), {summary['body_count']} body/bodies | "
            f"Verify {summary['passed_count']}/{summary['machinable_count']} PASS "
            f"({summary['dfm_rejected_count']} DFM rejected, {summary.get('cots_count', 0)} COTS, "
            f"{summary.get('multi_setup_count', 0)} multi-setup) | "
            f"pygcode {summary['third_party_passed_count']}/{summary['third_party_nc_count']} PASS | "
            f"Indep-3D max gouge: {float(summary.get('independent_3d_max_gouge_mm', 0.0)):.4f}mm"
        )
        for p in summary["parts"]:
            setups = ",".join(p["setups"]) or "-"
            tp_tag = (
                "N/A"
                if (p["dfm_rejected"] or p.get("is_cots"))
                else ("PASS" if p["third_party_passed"] else "FAIL")
            )
            gouge_3d = p.get("independent_3d_max_gouge_mm")
            gouge_str = f" 3d_gouge={float(gouge_3d):.4f}mm" if gouge_3d is not None else ""
            print(
                f"  - {p['step_file']} [{p['body_name']}]: {p['process']} ({p['material_id']}) "
                f"setups=[{setups}] t={p['cycle_time_sec']:.1f}s "
                f"comp={p['completeness_pct']:.1f}%{gouge_str} verify={p['verify_status']} "
                f"pygcode={tp_tag} price=${p['unit_price_usd']:,.2f}"
            )
        for err in summary.get("errors", []):
            print(f"  [ERROR] {err}")
        print(f"  Summary JSON: {summary['summary_json_path']}")
        print(f"  HTML Report:  {summary['report_html_path']}")

    return 0 if summary.get("all_passed") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zerocam",
        description="Zero-CAM — Autonomous Multi-Body Manufacturing Compiler",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_compile = sub.add_parser("compile", help="Compile an RFQ directory end-to-end.")
    p_compile.add_argument("rfq_dir", help="Path to RFQ directory containing STEP, email, and drawings.")
    p_compile.add_argument("--out", "-o", default=None, help="Output directory for generated artifacts.")
    p_compile.add_argument("--job-id", default=None, help="Explicit job identifier.")
    p_compile.add_argument("--offline", action="store_true", help="Skip live Drex API calls (deterministic fallback).")
    p_compile.add_argument("--resolution", type=float, default=0.5, help="Voxel grid resolution in mm (default: 0.5).")
    p_compile.add_argument(
        "--post",
        choices=list(SUPPORTED_POST_PROCESSORS),
        default=DEFAULT_POST_PROCESSOR,
        help=f"NC post-processor dialect ({'/'.join(SUPPORTED_POST_PROCESSORS)}; default: {DEFAULT_POST_PROCESSOR}).",
    )
    p_compile.add_argument("--json", action="store_true", help="Print full CompileManifest JSON to stdout.")
    p_compile.set_defaults(func=_cmd_compile)

    p_verify = sub.add_parser("verify", help="Independently verify a G-code program against CAD geometry.")
    p_verify.add_argument("gcode", help="Path to RS-274 G-code (.nc) file.")
    p_verify.add_argument("--step", required=True, help="Path to target STEP or STL file.")
    p_verify.add_argument("--material", default="AL6061-T6", help="Material ID (e.g. AL6061-T6, SS304).")
    p_verify.add_argument("--process", default="3_axis_mill", help="Process type (3_axis_mill, 3plus2_indexed_5axis, 2_axis_lathe, sheet_metal_laser).")
    p_verify.add_argument("--body", default=None, help="Optional body name when verifying against multi-body STEP.")
    p_verify.add_argument("--setup-id", default="OP10_TOP", help="Setup ID label.")
    p_verify.add_argument("--dxf", default=None, help="Optional DXF contour path for sheet-metal laser verification.")
    p_verify.add_argument("--out", "-o", default=None, help="Optional directory to write verification_report.json.")
    p_verify.add_argument("--report", default=None, help="Optional explicit verification report JSON path.")
    p_verify.add_argument("--resolution", type=float, default=0.5, help="Voxel grid resolution in mm (default: 0.5).")
    p_verify.add_argument("--json", action="store_true", help="Print VerificationReport JSON to stdout.")
    p_verify.set_defaults(func=_cmd_verify)

    p_serve = sub.add_parser("serve", help="Run the Zero-CAM FastAPI server and web workbench.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_serve.set_defaults(func=_cmd_serve)

    p_eval = sub.add_parser(
        "eval-external",
        help="Compile and verify all STEP files in a directory and write an HTML/JSON report.",
    )
    p_eval.add_argument("external_dir", help="Directory containing .step/.stp models (and optional RFQ/drawings).")
    p_eval.add_argument("--out", "-o", default=None, help="Output directory for staged jobs and reports.")
    p_eval.add_argument("--offline", action="store_true", help="Skip live Drex API calls (deterministic fallback).")
    p_eval.add_argument("--resolution", type=float, default=0.5, help="Voxel grid resolution in mm (default: 0.5).")
    p_eval.add_argument(
        "--post",
        choices=list(SUPPORTED_POST_PROCESSORS),
        default=DEFAULT_POST_PROCESSOR,
        help=f"NC post-processor dialect ({'/'.join(SUPPORTED_POST_PROCESSORS)}; default: {DEFAULT_POST_PROCESSOR}).",
    )
    p_eval.add_argument("--json", action="store_true", help="Print summary JSON to stdout.")
    p_eval.set_defaults(func=_cmd_eval_external)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
