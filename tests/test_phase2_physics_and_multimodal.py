"""Gate 7 — Physics Calibration, Multimodal Drex->CAM Mutation, Quote Reconciliation & Voxel Honesty.

ZERO MOCKS: all Drex evaluations execute live HTTP POST /v1/systemone requests.
"""

from __future__ import annotations

import inspect
import re
import shutil
from pathlib import Path

import pytest

from zerocam.config import SHOP_HOURLY_RATES_USD
from zerocam.models import CompileManifest, VerificationErrorCode
from zerocam.pipeline import compile_rfq
from zerocam.verify import verify_nc_program, voxel_sim
from zerocam.verify.third_party_validator import validate_gcode_third_party

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_SIMPLE = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket"
RFQ_BRUTAL = PROJECT_ROOT / "fixtures" / "rfq_brutal_assembly"
RFQ_GAUNTLET = PROJECT_ROOT / "fixtures" / "rfq_realworld_gauntlet"

GAUNTLET_MACHINABLE_STEMS: tuple[str, ...] = (
    "rotated_l_bracket",
    "dual_setup_valve_body",
    "flanged_pump_shaft",
    "irregular_gusset_plate",
)


def _normalize_proc_rate(process: str) -> float:
    low = (process or "").lower()
    if "lathe" in low or "turn" in low:
        return SHOP_HOURLY_RATES_USD["2_axis_lathe"]
    if "sheet" in low or "laser" in low:
        return SHOP_HOURLY_RATES_USD["sheet_metal_laser"]
    return SHOP_HOURLY_RATES_USD["3_axis_mill"]


def _assert_quote_reconciles(manifest: CompileManifest, label: str) -> None:
    assert manifest.quote is not None, f"{label}: missing quote"
    for pq in manifest.quote.part_quotes:
        if pq.status != "quoted":
            continue
        assert pq.cost_breakdown is not None, f"{label}/{pq.body_name}: missing cost_breakdown"
        part_verifs = [
            v
            for v in manifest.verifications
            if (v.body_id == pq.body_id or v.body_name == pq.body_name) and v.status != "SKIPPED"
        ]
        assert part_verifs, f"{label}/{pq.body_name}: missing executable verification reports"
        verified_cycle_s = sum(v.estimated_cycle_time_sec for v in part_verifs)
        rate = _normalize_proc_rate(pq.process)
        expected_machining_usd = (verified_cycle_s / 3600.0) * rate
        actual_machining_usd = pq.cost_breakdown.machining_cost_usd
        assert abs(actual_machining_usd - expected_machining_usd) <= 0.05, (
            f"{label}/{pq.body_name}: machining_cost_usd=${actual_machining_usd:.2f} != "
            f"({verified_cycle_s:.2f}s / 3600) * ${rate:.2f}/hr = ${expected_machining_usd:.4f}"
        )


def _strip_pocket_operations(nc_text: str) -> str:
    """Remove all pocket-clearing toolpath blocks while keeping valid header/profile/drills."""
    out_lines: list[str] = []
    skipping_pocket = False
    for line in nc_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("(OP: POCKET"):
            skipping_pocket = True
            out_lines.append("(STRIPPED POCKET OP FOR VOXEL HONESTY TEST)")
            continue
        if skipping_pocket:
            if stripped.startswith("(OP:") and not stripped.startswith("(OP: POCKET"):
                skipping_pocket = False
                out_lines.append("G00 Z10.000")
                out_lines.append(line)
            elif stripped in ("M09", "M05", "M30", "%"):
                # Keep trailing program shutdown if pocket was the last OP
                if stripped == "M30":
                    skipping_pocket = False
                    out_lines.append("G00 Z10.000")
                    out_lines.append("M09")
                    out_lines.append("M05")
                    out_lines.append(line)
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


@pytest.fixture(scope="module")
def gate7_suite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run live Drex compilations once per module for ablation, cycle times, and quote math."""
    work = tmp_path_factory.mktemp("gate7_live")

    simple_manifest = compile_rfq(
        RFQ_SIMPLE,
        output_dir=work / "simple",
        job_id="gate7_simple",
        use_drex=True,
    )
    brutal_with = compile_rfq(
        RFQ_BRUTAL,
        output_dir=work / "brutal_with",
        job_id="gate7_brutal_with",
        use_drex=True,
    )

    # Stage brutal_assembly WITHOUT drawing_manifold.png
    without_rfq = work / "brutal_without_rfq"
    without_rfq.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RFQ_BRUTAL / "brutal_assembly.step", without_rfq / "brutal_assembly.step")
    shutil.copy2(RFQ_BRUTAL / "rfq_email.txt", without_rfq / "rfq_email.txt")
    brutal_without = compile_rfq(
        without_rfq,
        output_dir=work / "brutal_without",
        job_id="gate7_brutal_without",
        use_drex=True,
    )

    # Compile machinable gauntlet parts via live Drex
    gauntlet_manifests: dict[str, CompileManifest] = {}
    for stem in GAUNTLET_MACHINABLE_STEMS:
        part_rfq = work / f"gauntlet_rfq_{stem}"
        part_rfq.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RFQ_GAUNTLET / f"{stem}.step", part_rfq / f"{stem}.step")
        shutil.copy2(RFQ_GAUNTLET / f"{stem}_rfq.txt", part_rfq / f"{stem}_rfq.txt")
        for ext in (".png", ".pdf"):
            drw = RFQ_GAUNTLET / f"{stem}_drawing{ext}"
            if drw.is_file():
                shutil.copy2(drw, part_rfq / drw.name)
        gauntlet_manifests[stem] = compile_rfq(
            part_rfq,
            output_dir=work / f"gauntlet_out_{stem}",
            job_id=f"gate7_{stem}",
            use_drex=True,
        )

    return {
        "simple": simple_manifest,
        "brutal_with": brutal_with,
        "brutal_without": brutal_without,
        "gauntlet": gauntlet_manifests,
    }


class TestMultimodalCamMutationAblation:
    """Verify WITH vs WITHOUT drawing_manifold.png visibly mutates emitted G-code and manifest logs."""

    def test_with_vs_without_drawing_nc_diff(self, gate7_suite: dict[str, object]) -> None:
        brutal_with: CompileManifest = gate7_suite["brutal_with"]  # type: ignore[assignment]
        brutal_without: CompileManifest = gate7_suite["brutal_without"]  # type: ignore[assignment]

        cam_with = next(c for c in brutal_with.cam_results if c.body_name == "manifold_block")
        cam_without = next(c for c in brutal_without.cam_results if c.body_name == "manifold_block")
        nc_with = Path(cam_with.setups[0].nc_path).read_text(encoding="utf-8")
        nc_without = Path(cam_without.setups[0].nc_path).read_text(encoding="utf-8")

        assert ("HELICAL THREAD MILL" in nc_with) or ("G84" in nc_with), (
            "WITH drawing_manifold.png must emit helical thread milling or G84 tapping"
        )
        assert "SPRING PASS" in nc_with, "WITH drawing_manifold.png must emit finish SPRING PASS"
        assert "Ra 0.8" in nc_with, "WITH drawing_manifold.png must emit Ra 0.8 skim pass"

        assert "HELICAL THREAD MILL" not in nc_without
        assert "G84" not in nc_without
        assert "SPRING PASS" not in nc_without
        assert "Ra 0.8" not in nc_without

    def test_manifest_logs_drex_mutations_with_request_id_and_prob(
        self, gate7_suite: dict[str, object]
    ) -> None:
        brutal_with: CompileManifest = gate7_suite["brutal_with"]  # type: ignore[assignment]
        brutal_without: CompileManifest = gate7_suite["brutal_without"]  # type: ignore[assignment]

        manifold_muts = [
            m
            for m in brutal_with.multimodal_cam_mutations
            if not m.get("body_name") or m.get("body_name") == "manifold_block"
        ]
        assert len(manifold_muts) >= 3, f"Expected >=3 multimodal mutations logged, got: {manifold_muts}"
        for mut in manifold_muts:
            assert mut.get("drex_request_id"), f"Missing drex_request_id in mutation: {mut}"
            prob = mut.get("probability")
            assert prob is not None and float(prob) >= 0.65, f"Invalid probability in mutation: {mut}"

        without_manifold_muts = [
            m for m in brutal_without.multimodal_cam_mutations if m.get("body_name") == "manifold_block"
        ]
        assert not without_manifold_muts, (
            f"WITHOUT drawing should not log manifold mutations, got: {without_manifold_muts}"
        )


class TestPhysicsCycleTimeAndQuoteReconciliation:
    """Verify realistic cycle times and exact hourly-rate quote reconciliation."""

    def test_manifold_and_drive_shaft_cycle_times_realistic(
        self, gate7_suite: dict[str, object]
    ) -> None:
        brutal_with: CompileManifest = gate7_suite["brutal_with"]  # type: ignore[assignment]
        assert brutal_with.quote is not None

        manifold_pq = next(pq for pq in brutal_with.quote.part_quotes if pq.body_name == "manifold_block")
        manifold_verif = next(v for v in brutal_with.verifications if v.body_name == "manifold_block")
        assert 60.0 <= manifold_pq.cycle_time_sec <= 540.0
        assert 60.0 <= manifold_verif.estimated_cycle_time_sec <= 540.0

        shaft_pq = next(pq for pq in brutal_with.quote.part_quotes if pq.body_name == "drive_shaft")
        shaft_verif = next(v for v in brutal_with.verifications if v.body_name == "drive_shaft")
        assert 60.0 <= shaft_pq.cycle_time_sec <= 360.0
        assert 60.0 <= shaft_verif.estimated_cycle_time_sec <= 360.0

    def test_machining_cost_reconciles_across_all_parts(
        self, gate7_suite: dict[str, object]
    ) -> None:
        _assert_quote_reconciles(gate7_suite["simple"], "simple_bracket")  # type: ignore[arg-type]
        _assert_quote_reconciles(gate7_suite["brutal_with"], "brutal_assembly")  # type: ignore[arg-type]
        gauntlet: dict[str, CompileManifest] = gate7_suite["gauntlet"]  # type: ignore[assignment]
        for stem, manifest in gauntlet.items():
            _assert_quote_reconciles(manifest, f"gauntlet/{stem}")

    def test_laser_sheet_quote_realistic_and_manifold_plunge_and_thread_safe(
        self, gate7_suite: dict[str, object], tmp_path: Path
    ) -> None:
        l_bracket_step = PROJECT_ROOT / "fixtures" / "external_unseen" / "freecad_l_bracket_5hole.step"
        staged = tmp_path / "l_bracket_rfq"
        staged.mkdir(parents=True, exist_ok=True)
        shutil.copy2(l_bracket_step, staged / l_bracket_step.name)
        sheet_manifest = compile_rfq(staged, output_dir=tmp_path / "l_bracket_out", use_drex=False)
        assert sheet_manifest.quote is not None
        pq = sheet_manifest.quote.part_quotes[0]
        assert pq.setup_time_min == pytest.approx(10.0, abs=0.1)
        assert pq.unit_price_usd <= 30.0, f"Expected laser qty-1 unit price <= $30.00, got ${pq.unit_price_usd:.2f}"

        brutal_with: CompileManifest = gate7_suite["brutal_with"]  # type: ignore[assignment]
        manifold_cam = next(c for c in brutal_with.cam_results if c.body_name == "manifold_block")
        op10 = next(sp for sp in manifold_cam.setups if "OP10" in sp.setup_id)
        nc_text = Path(op10.nc_path).read_text(encoding="utf-8")

        tp_res = validate_gcode_third_party(Path(op10.nc_path), process=op10.process, material="AL6061-T6")
        assert tp_res["passed"] is True, f"manifold OP10 failed third-party check: {tp_res['issues']}"
        assert tp_res["feed_errors"] == []

        spring_idx = nc_text.find("PROFILE SPRING PASS")
        assert spring_idx != -1, "Missing PROFILE SPRING PASS marker in manifold_block OP10_TOP"
        spring_block = nc_text[spring_idx : spring_idx + 600]
        plunge_lines = [
            ln.strip()
            for ln in spring_block.splitlines()
            if "G01" in ln and "Z-" in ln
        ]
        assert plunge_lines, f"Expected downward G01 Z in PROFILE SPRING PASS block:\n{spring_block}"
        for ln in plunge_lines:
            f_match = re.search(r"F([0-9]+(?:\.[0-9]+)?)", ln)
            assert f_match is not None, f"Downward G01 Z lacks explicit F word: {ln}"
            assert float(f_match.group(1)) <= 1500.0, f"Plunge feed too fast: {ln}"

        thread_idx = nc_text.find("HELICAL THREAD MILL")
        assert thread_idx != -1, "Missing HELICAL THREAD MILL marker in manifold_block OP10_TOP"
        flute_matches = [float(x) for x in re.findall(r"FLUTE_LENGTH=([0-9]+(?:\.[0-9]+)?)", nc_text[:thread_idx])]
        assert flute_matches and max(flute_matches) >= 22.5, (
            f"Expected thread mill FLUTE_LENGTH >= 22.5mm for M6 THRU, got {flute_matches}"
        )
        thread_z_vals = [float(z) for z in re.findall(r"Z(-[0-9]+(?:\.[0-9]+)?)", nc_text[thread_idx:])]
        assert thread_z_vals and min(thread_z_vals) <= -22.5, (
            f"Expected full-depth M6 THRU threading <= -22.5mm, got min Z={min(thread_z_vals) if thread_z_vals else None}"
        )


class TestVoxelCompletenessHonesty:
    """Verify voxel_sim uses direct boolean (stock_mask & ~target_mask) and catches undercut NCs."""

    def test_voxel_sim_uses_boolean_stock_minus_target(self) -> None:
        src = inspect.getsource(voxel_sim.voxelize_mesh_to_mcs_masks)
        assert "stock_mask & (~target_mask)" in src or "stock_mask & ~target_mask" in src

    def test_deliberate_undercut_nc_scores_below_90_pct_and_fails(
        self, gate7_suite: dict[str, object], tmp_path: Path
    ) -> None:
        simple: CompileManifest = gate7_suite["simple"]  # type: ignore[assignment]
        orig_nc = Path(simple.cam_results[0].setups[0].nc_path)
        stripped_nc = tmp_path / "simple_bracket_undercut.nc"
        stripped_text = _strip_pocket_operations(orig_nc.read_text(encoding="utf-8"))
        stripped_nc.write_text(stripped_text, encoding="utf-8")

        body = simple.assembly.bodies[0]  # type: ignore[union-attr]
        report = verify_nc_program(
            gcode_path=stripped_nc,
            body_or_step_path=body.stl_path or (RFQ_SIMPLE / "simple_bracket.step"),
            material_id="AL6061-T6",
            process="3_axis_mill",
            body=body,
            setup_id="OP10_TOP",
            output_dir=tmp_path / "undercut_verify",
        )
        assert report.target_completeness_pct < 90.0, (
            f"Undercut NC without pocket clearing must score <90%, got {report.target_completeness_pct:.2f}%"
        )
        assert not report.passed and report.status == "FAIL"
        error_codes = {i.code for i in report.issues if i.severity == "error"}
        assert VerificationErrorCode.INCOMPLETE_MACHINING in error_codes, (
            f"Expected INCOMPLETE_MACHINING in {error_codes}"
        )
