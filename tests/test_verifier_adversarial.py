"""Gate 2 — Adversarial Verifier Tests.

Verifies that Module D's independent physics & voxel verifier correctly detects
each class of CNC machining defect from hand-crafted adversarial G-code programs
run against the simple_bracket.step geometry.

Fixture paths:
  - fixtures/adversarial_gcode/rapid_crash.nc
  - fixtures/adversarial_gcode/part_gouge.nc
  - fixtures/adversarial_gcode/physics_overload.nc
  - fixtures/adversarial_gcode/empty_noop.nc
  - fixtures/rfq_simple_bracket/simple_bracket.step
"""

from __future__ import annotations

from pathlib import Path

import pytest

from zerocam.models import VerificationErrorCode, VerificationReport
from zerocam.verify import verify_nc_program

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADVERSARIAL_DIR = PROJECT_ROOT / "fixtures" / "adversarial_gcode"
SIMPLE_BRACKET_STEP = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket" / "simple_bracket.step"


# ---------------------------------------------------------------------------
# Helpers & Module-Scoped Fixtures
# ---------------------------------------------------------------------------

def _error_codes(report: VerificationReport) -> set[str]:
    """Extract the set of error-severity issue code values from a report."""
    return {
        issue.code.value
        for issue in report.issues
        if issue.severity == "error"
    }


@pytest.fixture(scope="module")
def rapid_crash_report(tmp_path_factory: pytest.TempPathFactory) -> VerificationReport:
    return verify_nc_program(
        gcode_path=ADVERSARIAL_DIR / "rapid_crash.nc",
        body_or_step_path=SIMPLE_BRACKET_STEP,
        material_id="AL6061-T6",
        process="3_axis_mill",
        setup_id="OP10_TOP",
        output_dir=tmp_path_factory.mktemp("rapid_crash"),
    )


@pytest.fixture(scope="module")
def part_gouge_report(tmp_path_factory: pytest.TempPathFactory) -> VerificationReport:
    return verify_nc_program(
        gcode_path=ADVERSARIAL_DIR / "part_gouge.nc",
        body_or_step_path=SIMPLE_BRACKET_STEP,
        material_id="AL6061-T6",
        process="3_axis_mill",
        setup_id="OP10_TOP",
        output_dir=tmp_path_factory.mktemp("part_gouge"),
    )


@pytest.fixture(scope="module")
def physics_overload_report(tmp_path_factory: pytest.TempPathFactory) -> VerificationReport:
    return verify_nc_program(
        gcode_path=ADVERSARIAL_DIR / "physics_overload.nc",
        body_or_step_path=SIMPLE_BRACKET_STEP,
        material_id="SS304",
        process="3_axis_mill",
        setup_id="OP10_TOP",
        output_dir=tmp_path_factory.mktemp("physics_overload"),
    )


@pytest.fixture(scope="module")
def empty_noop_report(tmp_path_factory: pytest.TempPathFactory) -> VerificationReport:
    return verify_nc_program(
        gcode_path=ADVERSARIAL_DIR / "empty_noop.nc",
        body_or_step_path=SIMPLE_BRACKET_STEP,
        material_id="AL6061-T6",
        process="3_axis_mill",
        setup_id="OP10_TOP",
        output_dir=tmp_path_factory.mktemp("empty_noop"),
    )


@pytest.fixture(scope="module")
def all_adversarial_reports(
    rapid_crash_report: VerificationReport,
    part_gouge_report: VerificationReport,
    physics_overload_report: VerificationReport,
    empty_noop_report: VerificationReport,
) -> dict[str, VerificationReport]:
    return {
        "rapid_crash": rapid_crash_report,
        "part_gouge": part_gouge_report,
        "physics_overload": physics_overload_report,
        "empty_noop": empty_noop_report,
    }


# ---------------------------------------------------------------------------
# Test: rapid_crash.nc → RAPID_COLLISION
# ---------------------------------------------------------------------------

class TestRapidCrash:
    """rapid_crash.nc: G00 Z-10 through solid stock/part → must detect RAPID_COLLISION."""

    def test_report_fails(self, rapid_crash_report: VerificationReport) -> None:
        assert not rapid_crash_report.passed, "rapid_crash.nc must FAIL verification"
        assert rapid_crash_report.status == "FAIL"

    def test_rapid_collision_detected(self, rapid_crash_report: VerificationReport) -> None:
        codes = _error_codes(rapid_crash_report)
        assert VerificationErrorCode.RAPID_COLLISION.value in codes, (
            f"Expected RAPID_COLLISION in error codes, got {codes}"
        )

    def test_rapid_collision_count_nonzero(self, rapid_crash_report: VerificationReport) -> None:
        assert rapid_crash_report.rapid_collision_count >= 1

    def test_certificate_hash_nonzero(self, rapid_crash_report: VerificationReport) -> None:
        assert rapid_crash_report.certificate_hash
        assert len(rapid_crash_report.certificate_hash) == 64, "SHA-256 hex digest must be 64 chars"


# ---------------------------------------------------------------------------
# Test: part_gouge.nc → PART_GOUGE
# ---------------------------------------------------------------------------

class TestPartGouge:
    """part_gouge.nc: G01 Z-19 into floor below pocket + X45 into wall → PART_GOUGE."""

    def test_report_fails(self, part_gouge_report: VerificationReport) -> None:
        assert not part_gouge_report.passed, "part_gouge.nc must FAIL verification"
        assert part_gouge_report.status == "FAIL"

    def test_part_gouge_detected(self, part_gouge_report: VerificationReport) -> None:
        codes = _error_codes(part_gouge_report)
        assert VerificationErrorCode.PART_GOUGE.value in codes, (
            f"Expected PART_GOUGE in error codes, got {codes}"
        )

    def test_gouge_volume_significant(self, part_gouge_report: VerificationReport) -> None:
        assert part_gouge_report.gouge_voxel_count > 0, "Gouge voxel count must be > 0"
        assert part_gouge_report.gouge_volume_mm3 > 100.0, (
            f"Gouge volume {part_gouge_report.gouge_volume_mm3:.1f} mm³ should be > 100 mm³"
        )

    def test_certificate_hash_nonzero(self, part_gouge_report: VerificationReport) -> None:
        assert part_gouge_report.certificate_hash
        assert len(part_gouge_report.certificate_hash) == 64


# ---------------------------------------------------------------------------
# Test: physics_overload.nc → SPINDLE_OVERLOAD + TOOL_DEFLECTION_EXCEEDED
# ---------------------------------------------------------------------------

class TestPhysicsOverload:
    """physics_overload.nc: 15mm DOC F8000 in 304SS with Ø10mm endmill → overload."""

    def test_report_fails(self, physics_overload_report: VerificationReport) -> None:
        assert not physics_overload_report.passed, "physics_overload.nc must FAIL verification"
        assert physics_overload_report.status == "FAIL"

    def test_spindle_overload_and_deflection_detected(self, physics_overload_report: VerificationReport) -> None:
        codes = _error_codes(physics_overload_report)
        physics_codes = {
            VerificationErrorCode.SPINDLE_OVERLOAD.value,
            VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED.value,
        }
        detected = codes & physics_codes
        assert detected, (
            f"Expected SPINDLE_OVERLOAD or TOOL_DEFLECTION_EXCEEDED, got {codes}"
        )

    def test_physics_violation_count_nonzero(self, physics_overload_report: VerificationReport) -> None:
        assert physics_overload_report.physics_violation_count >= 1

    def test_max_spindle_power_exceeds_machine_limit(self, physics_overload_report: VerificationReport) -> None:
        assert physics_overload_report.max_spindle_power_kw > 11.0, (
            f"Max spindle power {physics_overload_report.max_spindle_power_kw:.2f} kW should exceed 11.0 kW"
        )

    def test_certificate_hash_nonzero(self, physics_overload_report: VerificationReport) -> None:
        assert physics_overload_report.certificate_hash
        assert len(physics_overload_report.certificate_hash) == 64


# ---------------------------------------------------------------------------
# Test: empty_noop.nc → INCOMPLETE_MACHINING
# ---------------------------------------------------------------------------

class TestEmptyNoop:
    """empty_noop.nc: rapids only at Z50, no cutting → INCOMPLETE_MACHINING (<90%)."""

    def test_report_fails(self, empty_noop_report: VerificationReport) -> None:
        assert not empty_noop_report.passed, "empty_noop.nc must FAIL verification"
        assert empty_noop_report.status == "FAIL"

    def test_incomplete_machining_detected(self, empty_noop_report: VerificationReport) -> None:
        codes = _error_codes(empty_noop_report)
        assert VerificationErrorCode.INCOMPLETE_MACHINING.value in codes, (
            f"Expected INCOMPLETE_MACHINING in error codes, got {codes}"
        )

    def test_target_completeness_below_threshold(self, empty_noop_report: VerificationReport) -> None:
        assert empty_noop_report.target_completeness_pct < 90.0, (
            f"Target completeness {empty_noop_report.target_completeness_pct:.1f}% should be < 90%"
        )

    def test_certificate_hash_nonzero(self, empty_noop_report: VerificationReport) -> None:
        assert empty_noop_report.certificate_hash
        assert len(empty_noop_report.certificate_hash) == 64


# ---------------------------------------------------------------------------
# Test: Cross-cutting verification properties across all 4 adversarial files
# ---------------------------------------------------------------------------

class TestAllAdversarialCrossChecks:
    """Ensure all 4 adversarial programs produce distinct defect classes and valid reports."""

    def test_all_four_fail(self, all_adversarial_reports: dict[str, VerificationReport]) -> None:
        for name, report in all_adversarial_reports.items():
            assert not report.passed, f"{name}.nc should FAIL"

    def test_all_certificate_hashes_unique(self, all_adversarial_reports: dict[str, VerificationReport]) -> None:
        hashes = [r.certificate_hash for r in all_adversarial_reports.values()]
        assert all(h and len(h) == 64 for h in hashes), "All certificate hashes must be valid SHA-256"
        assert len(set(hashes)) == 4, "All 4 adversarial programs must produce distinct hashes"

    def test_all_verification_reports_have_issues(self, all_adversarial_reports: dict[str, VerificationReport]) -> None:
        for name, report in all_adversarial_reports.items():
            error_issues = [i for i in report.issues if i.severity == "error"]
            assert len(error_issues) >= 1, f"{name}.nc must have at least 1 error issue"

    def test_distinct_primary_error_codes(self, all_adversarial_reports: dict[str, VerificationReport]) -> None:
        """Each adversarial file must trigger its targeted primary defect class."""
        primary = {
            "rapid_crash": VerificationErrorCode.RAPID_COLLISION.value,
            "part_gouge": VerificationErrorCode.PART_GOUGE.value,
            "empty_noop": VerificationErrorCode.INCOMPLETE_MACHINING.value,
        }
        for name, expected_code in primary.items():
            codes = _error_codes(all_adversarial_reports[name])
            assert expected_code in codes, (
                f"{name}.nc: expected {expected_code} in {codes}"
            )
        phys_codes = _error_codes(all_adversarial_reports["physics_overload"])
        assert phys_codes & {
            VerificationErrorCode.SPINDLE_OVERLOAD.value,
            VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED.value,
        }, f"physics_overload.nc: expected physics violation in {phys_codes}"
