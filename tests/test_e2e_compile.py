"""Gate 4 — End-to-End Compile Pipeline Tests.

Verifies the full `compile_rfq()` pipeline for both single-body (simple_bracket)
and multi-body (brutal_assembly) RFQ directories: CAD → Drex → CAM → Verify → Quote,
plus CLI entrypoints (`zerocam compile`, `zerocam verify`).

Covers:
- simple_bracket: 1 body, .nc generated, verification PASS, ≥90% completeness
- brutal_assembly: 4 bodies (manifold→mill, shaft→lathe, plate→laser DXF+NC, trap→DFM rejection with zero .nc)
- Closed-loop repair: aggressive_preset triggers auto-repair and converges to PASS within 3 iterations
- CompileManifest completeness & disk JSON/MD persistence
- CLI `zerocam verify` PASS/FAIL exit codes & `zerocam compile` exit 0
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from zerocam.models import CompileManifest
from zerocam.pipeline import compile_rfq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_SIMPLE = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket"
RFQ_BRUTAL = PROJECT_ROOT / "fixtures" / "rfq_brutal_assembly"
ADVERSARIAL_DIR = PROJECT_ROOT / "fixtures" / "adversarial_gcode"
ZEROCAM_BIN = PROJECT_ROOT / ".venv" / "bin" / "zerocam"


# ---------------------------------------------------------------------------
# Module-Scoped Pipeline Compilation Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def simple_manifest(tmp_path_factory: pytest.TempPathFactory) -> CompileManifest:
    out = tmp_path_factory.mktemp("simple_e2e")
    return compile_rfq(
        RFQ_SIMPLE,
        output_dir=out,
        job_id="gate4_simple",
    )


@pytest.fixture(scope="module")
def brutal_manifest(tmp_path_factory: pytest.TempPathFactory) -> CompileManifest:
    out = tmp_path_factory.mktemp("brutal_e2e")
    return compile_rfq(
        RFQ_BRUTAL,
        output_dir=out,
        job_id="gate4_brutal",
    )


@pytest.fixture(scope="module")
def repair_manifest(tmp_path_factory: pytest.TempPathFactory) -> CompileManifest:
    out = tmp_path_factory.mktemp("repair_e2e")
    return compile_rfq(
        RFQ_SIMPLE,
        output_dir=out,
        job_id="gate4_repair",
        initial_repair_params={"aggressive_preset": True},
    )


# ---------------------------------------------------------------------------
# simple_bracket end-to-end
# ---------------------------------------------------------------------------

class TestSimpleBracketE2E:
    """Full pipeline on rfq_simple_bracket: 1 body, 3-axis mill, verification PASS."""

    def test_manifest_status_completed(self, simple_manifest: CompileManifest) -> None:
        assert simple_manifest.status == "completed"
        assert not simple_manifest.errors

    def test_assembly_has_one_body(self, simple_manifest: CompileManifest) -> None:
        assert simple_manifest.assembly is not None
        assert simple_manifest.assembly.body_count == 1
        assert simple_manifest.assembly.bodies[0].name == "simple_bracket"

    def test_decision_is_3axis_mill(self, simple_manifest: CompileManifest) -> None:
        assert len(simple_manifest.decisions) == 1
        d = simple_manifest.decisions[0]
        assert d.is_machinable
        assert "mill" in d.process.lower() or "3_axis" in d.process.lower()
        assert d.material_id.upper().startswith("AL")

    def test_nc_file_generated(self, simple_manifest: CompileManifest) -> None:
        assert len(simple_manifest.cam_results) == 1
        cam = simple_manifest.cam_results[0]
        assert cam.status == "compiled"
        assert len(cam.setups) >= 1
        for setup in cam.setups:
            nc = Path(setup.nc_path)
            assert nc.is_file(), f"NC file missing: {nc}"
            assert nc.stat().st_size > 100, f"NC file too small: {nc}"

    def test_verification_passes(self, simple_manifest: CompileManifest) -> None:
        passed_reports = [v for v in simple_manifest.verifications if v.status != "SKIPPED"]
        assert len(passed_reports) >= 1
        for v in passed_reports:
            assert v.passed, (
                f"{v.body_name} ({v.setup_id}) failed: "
                f"{[i.code.value for i in v.issues if i.severity == 'error']}"
            )
            assert v.target_completeness_pct >= 90.0
            assert v.gouge_voxel_count == 0
            assert v.rapid_collision_count == 0
            assert v.fixture_collision_count == 0
            assert v.physics_violation_count == 0
            assert v.certificate_hash and len(v.certificate_hash) == 64

    def test_quote_generated(self, simple_manifest: CompileManifest) -> None:
        assert simple_manifest.quote is not None
        assert simple_manifest.quote.total_price_usd > 0.0
        assert len(simple_manifest.quote.part_quotes) == 1

    def test_artifacts_and_manifest_on_disk(self, simple_manifest: CompileManifest) -> None:
        assert simple_manifest.artifacts
        files = simple_manifest.artifacts.get("files", [])
        assert len(files) >= 5, f"Expected ≥5 artifact files, got {len(files)}"
        mj = Path(simple_manifest.output_dir) / "manifest.json"
        assert mj.is_file()
        assert (Path(simple_manifest.output_dir) / "verification_report.json").is_file()


# ---------------------------------------------------------------------------
# brutal_assembly end-to-end
# ---------------------------------------------------------------------------

class TestBrutalAssemblyE2E:
    """Full pipeline on rfq_brutal_assembly: 4 bodies, mixed processes + DFM rejection."""

    def test_manifest_status(self, brutal_manifest: CompileManifest) -> None:
        assert brutal_manifest.status == "completed", (
            f"Expected completed status (trap is SKIPPED, not FAIL); errors={brutal_manifest.errors}"
        )

    def test_assembly_has_four_bodies(self, brutal_manifest: CompileManifest) -> None:
        assert brutal_manifest.assembly is not None
        assert brutal_manifest.assembly.body_count == 4
        names = {b.name for b in brutal_manifest.assembly.bodies}
        assert names == {"manifold_block", "drive_shaft", "mounting_plate", "dfm_trap_housing"}

    def test_manifold_block_is_mill_with_nc(self, brutal_manifest: CompileManifest) -> None:
        d = next(d for d in brutal_manifest.decisions if d.body_name == "manifold_block")
        assert d.is_machinable
        assert "mill" in d.process.lower() or "3_axis" in d.process.lower()
        assert d.tight_tolerance_active
        assert d.surface_roughness_active
        assert d.thread_tap_active
        cam = next(c for c in brutal_manifest.cam_results if c.body_name == "manifold_block")
        assert cam.status == "compiled"
        assert any(Path(s.nc_path).is_file() for s in cam.setups)

    def test_drive_shaft_is_lathe_with_nc(self, brutal_manifest: CompileManifest) -> None:
        d = next(d for d in brutal_manifest.decisions if d.body_name == "drive_shaft")
        assert d.is_machinable
        assert "lathe" in d.process.lower() or "turn" in d.process.lower()
        cam = next(c for c in brutal_manifest.cam_results if c.body_name == "drive_shaft")
        assert cam.status == "compiled"
        assert any(Path(s.nc_path).is_file() for s in cam.setups)

    def test_mounting_plate_is_laser_with_dxf_and_nc(self, brutal_manifest: CompileManifest) -> None:
        d = next(d for d in brutal_manifest.decisions if d.body_name == "mounting_plate")
        assert d.is_machinable
        assert "sheet" in d.process.lower() or "laser" in d.process.lower()
        cam = next(c for c in brutal_manifest.cam_results if c.body_name == "mounting_plate")
        assert cam.status == "compiled"
        assert cam.dxf_path and Path(cam.dxf_path).is_file(), "Sheet metal DXF missing"
        assert any(Path(s.nc_path).is_file() for s in cam.setups), "Sheet metal NC missing"

    def test_dfm_trap_is_rejected_with_no_fake_nc(self, brutal_manifest: CompileManifest) -> None:
        d = next(d for d in brutal_manifest.decisions if d.body_name == "dfm_trap_housing")
        assert not d.is_machinable
        cam = next(c for c in brutal_manifest.cam_results if c.body_name == "dfm_trap_housing")
        assert cam.status == "rejected"
        assert cam.dfm_rejection is not None
        assert cam.dfm_rejection.rejected
        assert len(cam.setups) == 0, "Rejected part MUST NOT emit any CAM setups or .nc files"
        assert cam.dfm_rejection.report_path
        assert Path(cam.dfm_rejection.report_path).is_file()
        # Verify no dfm_trap_housing*.nc exists anywhere in cam/
        cam_dir = Path(brutal_manifest.output_dir) / "cam"
        fake_ncs = list(cam_dir.glob("*dfm_trap*.nc"))
        assert not fake_ncs, f"Found unexpected .nc files for rejected body: {fake_ncs}"

    def test_machinable_verifications_pass(self, brutal_manifest: CompileManifest) -> None:
        """All executable (non-SKIPPED) verifications must PASS cleanly."""
        exec_verifs = [v for v in brutal_manifest.verifications if v.status != "SKIPPED"]
        assert len(exec_verifs) >= 3, f"Expected ≥3 executable verifications, got {len(exec_verifs)}"
        for v in exec_verifs:
            assert v.passed, (
                f"{v.body_name} ({v.setup_id}) failed: "
                + "; ".join(f"{i.code.value}: {i.message}" for i in v.issues if i.severity == "error")
            )
            assert v.target_completeness_pct >= 90.0
            assert v.certificate_hash and len(v.certificate_hash) == 64

    def test_dfm_trap_verification_skipped(self, brutal_manifest: CompileManifest) -> None:
        trap_verifs = [v for v in brutal_manifest.verifications if v.body_name == "dfm_trap_housing"]
        assert len(trap_verifs) >= 1
        assert all(v.status == "SKIPPED" for v in trap_verifs)

    def test_complete_manifest_artifacts(self, brutal_manifest: CompileManifest) -> None:
        files = brutal_manifest.artifacts.get("files", [])
        kinds = {f["kind"] for f in files}
        assert "nc" in kinds, f"No .nc artifacts in manifest, got kinds: {kinds}"
        assert "dxf" in kinds, f"No .dxf artifacts in manifest, got kinds: {kinds}"
        assert "dfm_rejection" in kinds, f"No dfm_rejection artifact, got kinds: {kinds}"
        assert "verification_report" in kinds, f"No verification_report artifact, got kinds: {kinds}"
        assert "quote_json" in kinds and "quote_md" in kinds


# ---------------------------------------------------------------------------
# Aggressive-preset closed-loop repair
# ---------------------------------------------------------------------------

class TestAggressivePresetRepair:
    """Verify that aggressive_preset initial params trigger repair and pass within 3 iterations."""

    def test_repair_converges_to_pass(self, repair_manifest: CompileManifest) -> None:
        exec_verifs = [v for v in repair_manifest.verifications if v.status != "SKIPPED"]
        assert len(exec_verifs) >= 1
        for v in exec_verifs:
            assert v.passed, f"Repair failed to converge: {v.body_name} ({v.setup_id})"
            assert v.target_completeness_pct >= 90.0

    def test_repair_actually_triggered_within_three_iterations(self, repair_manifest: CompileManifest) -> None:
        exec_verifs = [v for v in repair_manifest.verifications if v.status != "SKIPPED"]
        assert any(v.repair_iterations_used >= 1 for v in exec_verifs), (
            "Expected aggressive_preset=True to trigger >= 1 closed-loop repair iteration"
        )
        for v in exec_verifs:
            assert 0 <= v.repair_iterations_used <= 3, (
                f"{v.body_name}: repair took {v.repair_iterations_used} iterations (max 3)"
            )
            if v.repair_iterations_used >= 1:
                assert len(v.repair_attempts) == v.repair_iterations_used
                assert v.repair_attempts[-1].passed_after


# ---------------------------------------------------------------------------
# CLI Entrypoints Smoke Tests
# ---------------------------------------------------------------------------

class TestCliEntrypoints:
    """Verify `.venv/bin/zerocam compile` and `.venv/bin/zerocam verify`."""

    def test_zerocam_binary_exists(self) -> None:
        assert ZEROCAM_BIN.is_file(), f"zerocam CLI binary missing at {ZEROCAM_BIN}"

    def test_cli_verify_passes_compiled_nc(self, simple_manifest: CompileManifest) -> None:
        nc_path = simple_manifest.cam_results[0].setups[0].nc_path
        res = subprocess.run(
            [
                str(ZEROCAM_BIN),
                "verify",
                nc_path,
                "--step",
                str(RFQ_SIMPLE / "simple_bracket.step"),
                "--material",
                "AL6061-T6",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, f"zerocam verify failed: {res.stdout}\n{res.stderr}"
        assert "PASS" in res.stdout

    def test_cli_verify_fails_adversarial_nc(self) -> None:
        res = subprocess.run(
            [
                str(ZEROCAM_BIN),
                "verify",
                str(ADVERSARIAL_DIR / "rapid_crash.nc"),
                "--step",
                str(RFQ_SIMPLE / "simple_bracket.step"),
                "--material",
                "AL6061-T6",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 1, f"Expected exit 1 on rapid_crash.nc, got {res.returncode}"
        assert "RAPID_COLLISION" in res.stdout

    def test_cli_compile_exits_zero(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "cli_compile_out"
        res = subprocess.run(
            [
                str(ZEROCAM_BIN),
                "compile",
                str(RFQ_SIMPLE),
                "--out",
                str(out_dir),
                "--offline",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert res.returncode == 0, f"zerocam compile failed: {res.stdout}\n{res.stderr}"
        assert (out_dir / "manifest.json").is_file()
        assert (out_dir / "quote.json").is_file()
