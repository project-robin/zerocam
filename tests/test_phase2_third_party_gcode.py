"""Gate 8 — Independent Third-Party RS-274 G-Code Validation (`pygcode`).

Validates every `.nc` file emitted across `rfq_simple_bracket`, `rfq_brutal_assembly`,
and `rfq_realworld_gauntlet` through `zerocam.verify.third_party_validator.validate_gcode_third_party`
using the third-party `pygcode` RS-274 parser & modal machine simulator, plus negative tests.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from zerocam.models import CompileManifest
from zerocam.pipeline import compile_rfq
from zerocam.verify.third_party_validator import validate_all_nc_files, validate_gcode_third_party

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_SIMPLE = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket"
RFQ_BRUTAL = PROJECT_ROOT / "fixtures" / "rfq_brutal_assembly"
RFQ_GAUNTLET = PROJECT_ROOT / "fixtures" / "rfq_realworld_gauntlet"

GAUNTLET_STEMS: tuple[str, ...] = (
    "rotated_l_bracket",
    "dual_setup_valve_body",
    "flanged_pump_shaft",
    "irregular_gusset_plate",
    "trapped_5axis_impeller_hub",
)


@pytest.fixture(scope="module")
def all_compiled_manifests(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, CompileManifest]]:
    """Compile simple_bracket, brutal_assembly, and all gauntlet parts once per module."""
    work = tmp_path_factory.mktemp("gate8_live")
    out: list[tuple[str, CompileManifest]] = [
        ("rfq_simple_bracket", compile_rfq(RFQ_SIMPLE, output_dir=work / "simple", use_drex=True)),
        ("rfq_brutal_assembly", compile_rfq(RFQ_BRUTAL, output_dir=work / "brutal", use_drex=True)),
    ]
    for stem in GAUNTLET_STEMS:
        rfq_dir = work / f"staged_{stem}"
        rfq_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RFQ_GAUNTLET / f"{stem}.step", rfq_dir / f"{stem}.step")
        shutil.copy2(RFQ_GAUNTLET / f"{stem}_rfq.txt", rfq_dir / f"{stem}_rfq.txt")
        for ext in (".png", ".pdf"):
            drw = RFQ_GAUNTLET / f"{stem}_drawing{ext}"
            if drw.is_file():
                shutil.copy2(drw, rfq_dir / drw.name)
        out.append(
            (
                f"gauntlet/{stem}",
                compile_rfq(rfq_dir, output_dir=work / f"out_{stem}", use_drex=True),
            )
        )
    return out


class TestThirdPartyGcodePositive:
    """Every emitted `.nc` across all 3 suites must pass independent pygcode validation."""

    def test_every_emitted_nc_passes_pygcode(
        self, all_compiled_manifests: list[tuple[str, CompileManifest]]
    ) -> None:
        all_nc_paths: list[Path] = []
        proc_map: dict[str, str] = {}

        for label, manifest in all_compiled_manifests:
            assert manifest.status == "completed", f"{label} status={manifest.status} errors={manifest.errors}"
            assert manifest.third_party_validation.get("passed") is True, (
                f"{label} manifest.third_party_validation failed: {manifest.third_party_validation}"
            )
            for cam in manifest.cam_results:
                for setup in cam.setups:
                    nc = Path(setup.nc_path)
                    assert nc.is_file(), f"{label}/{cam.body_name}: missing {nc}"
                    res = validate_gcode_third_party(nc, process=setup.process)
                    assert res["passed"] is True, f"{nc} failed pygcode: {res['issues']}"
                    assert res["blocks_parsed"] > 0
                    assert res["parse_errors"] == []
                    assert res["arc_errors"] == []
                    assert res["modal_errors"] == []
                    assert res["safety_errors"] == []
                    assert res["feed_errors"] == []
                    assert res["max_arc_radius_error_mm"] <= 0.01
                    all_nc_paths.append(nc)
                    proc_map[str(nc)] = setup.process

            for v in manifest.verifications:
                if v.status != "SKIPPED":
                    assert v.third_party_validation.get("passed") is True, (
                        f"{label}/{v.body_name}/{v.setup_id} missing passing third_party_validation"
                    )

        assert len(all_nc_paths) >= 8, f"Expected >=8 NC files across all suites, got {len(all_nc_paths)}"
        agg = validate_all_nc_files(all_nc_paths, processes=proc_map)
        assert agg["passed"] is True
        assert agg["failed_count"] == 0
        assert agg["max_arc_radius_error_mm"] <= 0.01

    @pytest.mark.parametrize("post", ["fanuc", "haas", "grbl"])
    def test_all_post_processors_pass_third_party_with_arc_leadin(
        self, post: str, tmp_path: Path
    ) -> None:
        manifest = compile_rfq(
            RFQ_SIMPLE,
            output_dir=tmp_path / f"post_{post}",
            use_drex=False,
            post_processor=post,
        )
        assert manifest.status == "completed", manifest.errors
        assert manifest.post_processor == post
        for cam in manifest.cam_results:
            for sp in cam.setups:
                res = validate_gcode_third_party(
                    Path(sp.nc_path),
                    process=sp.process,
                    require_finish_arc_leadin=True,
                )
                assert res["passed"] is True, f"{post} failed third-party validation: {res['issues']}"
                assert res["arc_errors"] == []
                assert res["feed_errors"] == []
                assert res["safety_errors"] == []


class TestThirdPartyGcodeNegative:
    """Ensure pygcode validator catches malformed arcs, bad feeds, nested parens, and safety bugs."""

    def test_broken_ij_arc_caught(self, tmp_path: Path) -> None:
        p = tmp_path / "broken_arc.nc"
        p.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 X0 Y0 Z10\n"
            "G01 Z-2 F300\nG03 X10 Y0 I3 J0\nG00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res = validate_gcode_third_party(p, process="3_axis_mill")
        assert res["passed"] is False
        assert len(res["arc_errors"]) >= 1

    def test_zero_and_negative_feedrate_caught(self, tmp_path: Path) -> None:
        p_zero = tmp_path / "f0.nc"
        p_zero.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 X0 Y0 Z10\n"
            "G01 X10 F0\nG00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res_zero = validate_gcode_third_party(p_zero, process="3_axis_mill")
        assert res_zero["passed"] is False
        assert len(res_zero["feed_errors"]) >= 1

        p_neg = tmp_path / "fneg.nc"
        p_neg.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 X0 Y0 Z10\n"
            "G01 X10 F-200\nG00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res_neg = validate_gcode_third_party(p_neg, process="3_axis_mill")
        assert res_neg["passed"] is False
        assert len(res_neg["feed_errors"]) >= 1

    def test_nested_comment_parens_caught(self, tmp_path: Path) -> None:
        p = tmp_path / "nested_parens.nc"
        p.write_text(
            "%\n(TOOL: T16 CNMG OD Tool (R0.4))\nG90 G21 G17 G54\n"
            "T1 M06\nS6000 M03\nG00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res = validate_gcode_third_party(p, process="3_axis_mill")
        assert res["passed"] is False
        assert len(res["parse_errors"]) >= 1

    def test_missing_retract_before_m06_caught(self, tmp_path: Path) -> None:
        p = tmp_path / "missing_retract.nc"
        p.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 X0 Y0 Z10\n"
            "G01 Z-5 F300\nT2 M06\nS6000 M03\nG00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res = validate_gcode_third_party(p, process="3_axis_mill")
        assert res["passed"] is False
        assert len(res["safety_errors"]) >= 1

    def test_modal_conflict_and_spindle_end_safety_caught(self, tmp_path: Path) -> None:
        p_mod = tmp_path / "modal_conflict.nc"
        p_mod.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 G01 X10 F300\n"
            "G00 Z10\nM05\nM30\n%\n",
            encoding="utf-8",
        )
        res_mod = validate_gcode_third_party(p_mod, process="3_axis_mill")
        assert res_mod["passed"] is False
        assert len(res_mod["modal_errors"]) >= 1

        p_end = tmp_path / "missing_m05.nc"
        p_end.write_text(
            "%\nG90 G21 G17 G54\nT1 M06\nS6000 M03\nG00 X0 Y0 Z10\n"
            "G01 Z-1 F300\nG00 Z10\nM30\n%\n",
            encoding="utf-8",
        )
        res_end = validate_gcode_third_party(p_end, process="3_axis_mill")
        assert res_end["passed"] is False
        assert len(res_end["safety_errors"]) >= 1
