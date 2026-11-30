"""Gate 6 — Phase-2 Real-World Gauntlet & External Unseen STEP End-to-End Tests.

Compiles all 5 adversarial real-world CAD fixtures in `fixtures/rfq_realworld_gauntlet/`
using live Drex Max v1.1 (zero mocks) and tests `zerocam eval-external` on the unseen
open-source FreeCAD CC-BY-3.0 STEP fixtures in `fixtures/external_unseen/`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import ezdxf
import pytest

from zerocam.models import CompileManifest
from zerocam.pipeline import compile_rfq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAUNTLET_DIR = PROJECT_ROOT / "fixtures" / "rfq_realworld_gauntlet"
EXTERNAL_UNSEEN_DIR = PROJECT_ROOT / "fixtures" / "external_unseen"
ZEROCAM_BIN = PROJECT_ROOT / ".venv" / "bin" / "zerocam"

GAUNTLET_STEMS: tuple[str, ...] = (
    "rotated_l_bracket",
    "dual_setup_valve_body",
    "flanged_pump_shaft",
    "irregular_gusset_plate",
    "trapped_5axis_impeller_hub",
)


def _stage_gauntlet_rfq(stem: str, staging_root: Path) -> Path:
    """Copy one gauntlet part's STEP, RFQ text, and 2D drawing into an isolated RFQ dir."""
    part_dir = staging_root / stem
    part_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(GAUNTLET_DIR / f"{stem}.step", part_dir / f"{stem}.step")
    shutil.copy2(GAUNTLET_DIR / f"{stem}_rfq.txt", part_dir / f"{stem}_rfq.txt")
    for ext in (".png", ".pdf"):
        drawing = GAUNTLET_DIR / f"{stem}_drawing{ext}"
        if drawing.is_file():
            shutil.copy2(drawing, part_dir / drawing.name)
    return part_dir


@pytest.fixture(scope="module")
def gauntlet_manifests(tmp_path_factory: pytest.TempPathFactory) -> dict[str, CompileManifest]:
    """Compile all 5 real-world gauntlet parts once per module using live Drex."""
    staging_root = tmp_path_factory.mktemp("gauntlet_staged")
    out_root = tmp_path_factory.mktemp("gauntlet_out")
    manifests: dict[str, CompileManifest] = {}
    for stem in GAUNTLET_STEMS:
        rfq_dir = _stage_gauntlet_rfq(stem, staging_root)
        manifests[stem] = compile_rfq(
            rfq_dir,
            output_dir=out_root / stem,
            job_id=f"gate6_{stem}",
            use_drex=True,
        )
    return manifests


class TestGauntletRotatedLBracket:
    """rotated_l_bracket.step: exported rotated (33°, -24°, 47°) & translated (412, -188, 95)."""

    def test_auto_reorients_to_canonical_mcs(self, gauntlet_manifests: dict[str, CompileManifest]) -> None:
        m = gauntlet_manifests["rotated_l_bracket"]
        assert m.status == "completed", f"errors={m.errors}"
        assert m.assembly is not None and len(m.assembly.bodies) == 1
        body = m.assembly.bodies[0]

        assert body.mcs_rotation_matrix is not None, "Rotated STEP must populate mcs_rotation_matrix"
        raw_dims = sorted([body.bbox.dx, body.bbox.dy, body.bbox.dz])
        mcs_bbox = body.mcs_bbox or body.bbox
        mcs_dims = sorted([mcs_bbox.dx, mcs_bbox.dy, mcs_bbox.dz])
        # Raw rotated bbox (~66x87x114) vs canonical (~18x80x110)
        assert abs(raw_dims[0] - mcs_dims[0]) > 10.0, (
            f"Expected canonical OBB alignment to shrink min dim from raw {raw_dims} to {mcs_dims}"
        )
        assert 17.0 <= mcs_dims[0] <= 19.0
        assert 78.5 <= mcs_dims[1] <= 81.5
        assert 108.5 <= mcs_dims[2] <= 111.5

    def test_non_rectangular_contour_holes_and_voxel_pass(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["rotated_l_bracket"]
        body = m.assembly.bodies[0]  # type: ignore[union-attr]
        assert len(body.outer_contour_2d) > 8, "Expected non-rectangular curved outer contour polygon"
        assert len(body.holes) >= 5

        verifs = [v for v in m.verifications if v.status != "SKIPPED"]
        assert len(verifs) >= 1
        for v in verifs:
            assert v.passed, f"rotated_l_bracket failed: {[i.message for i in v.issues]}"
            assert v.rapid_collision_count == 0
            assert v.gouge_voxel_count == 0
            assert v.target_completeness_pct >= 90.0


class TestGauntletDualSetupValveBody:
    """dual_setup_valve_body.step: true +Z and -Z machining with chained 180°-flip verification."""

    def test_detects_both_setups_and_emits_op10_op20(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["dual_setup_valve_body"]
        assert m.status == "completed", f"errors={m.errors}"
        body = m.assembly.bodies[0]  # type: ignore[union-attr]
        assert body.requires_multi_setup is True
        assert {"+Z", "-Z"}.issubset(set(body.accessible_setup_axes))

        cam = m.cam_results[0]
        setup_ids = {s.setup_id for s in cam.setups}
        assert {"OP10_TOP", "OP20_BOTTOM"}.issubset(setup_ids), f"Got setups: {setup_ids}"
        for setup in cam.setups:
            assert setup.nc_path and Path(setup.nc_path).is_file()

    def test_chained_multisetup_voxel_sim_passes(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["dual_setup_valve_body"]
        verifs = [v for v in m.verifications if v.status != "SKIPPED"]
        assert len(verifs) >= 2
        chained = [v for v in verifs if v.is_chained_multisetup]
        assert chained, "Expected OP20 report with is_chained_multisetup=True"
        for v in verifs:
            assert v.passed, f"{v.setup_id} failed: {[i.message for i in v.issues]}"
            assert v.rapid_collision_count == 0
            assert v.gouge_voxel_count == 0
        assert all(v.target_completeness_pct >= 92.0 for v in chained)


class TestGauntletFlangedPumpShaft:
    """flanged_pump_shaft.step: 90° off-axis SS304 stepped shaft compiled to G18/G95 lathe."""

    def test_detects_off_axis_symmetry_and_compiles_g95_lathe(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["flanged_pump_shaft"]
        assert m.status == "completed", f"errors={m.errors}"
        body = m.assembly.bodies[0]  # type: ignore[union-attr]
        assert body.is_rotationally_symmetric is True
        assert body.rotational_symmetry_score >= 0.85
        assert body.mcs_rotation_matrix is not None

        dec = m.decisions[0]
        assert "lathe" in dec.process.lower() or "turn" in dec.process.lower()
        assert dec.material_id == "SS304"

        cam = m.cam_results[0]
        assert cam.status == "compiled" and len(cam.setups) >= 1
        nc_text = Path(cam.setups[0].nc_path).read_text(encoding="utf-8")
        assert "G18" in nc_text
        assert "G95" in nc_text

    def test_realistic_cycle_time_and_lathe_verification_pass(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["flanged_pump_shaft"]
        verifs = [v for v in m.verifications if v.status != "SKIPPED"]
        assert len(verifs) == 1
        v = verifs[0]
        assert v.passed, f"flanged_pump_shaft failed: {[i.message for i in v.issues]}"
        assert v.gouge_voxel_count == 0
        assert v.target_completeness_pct >= 90.0
        assert 60.0 <= v.estimated_cycle_time_sec <= 420.0
        assert m.quote is not None and len(m.quote.part_quotes) == 1
        assert 60.0 <= m.quote.part_quotes[0].cycle_time_sec <= 420.0


class TestGauntletIrregularGussetPlate:
    """irregular_gusset_plate.step: curved/triangular 4mm plate + 5 lightening holes."""

    def test_compiles_non_rect_dxf_and_laser_nc_with_6_contours(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["irregular_gusset_plate"]
        assert m.status == "completed", f"errors={m.errors}"
        body = m.assembly.bodies[0]  # type: ignore[union-attr]
        assert body.sheet_metal.is_sheet_metal is True
        assert len(body.outer_contour_2d) > 8

        cam = m.cam_results[0]
        assert cam.status == "compiled"
        assert cam.dxf_path and Path(cam.dxf_path).is_file()
        doc = ezdxf.readfile(cam.dxf_path)
        msp = doc.modelspace()
        assert len(msp) >= 6, f"Expected >=6 DXF contour entities (1 outer + 5 holes), got {len(msp)}"

        nc_path = Path(cam.setups[0].nc_path)
        nc_text = nc_path.read_text(encoding="utf-8")
        pierce_count = nc_text.count("M03")
        assert pierce_count >= 6, f"Expected >=6 laser pierces (outer + 5 holes), got {pierce_count}"

        verifs = [v for v in m.verifications if v.status != "SKIPPED"]
        assert len(verifs) == 1 and verifs[0].passed
        assert verifs[0].target_completeness_pct >= 90.0


class TestGauntletTrappedImpellerHub:
    """trapped_5axis_impeller_hub.step: 45° side ports + dovetail undercut -> DFM rejection."""

    def test_dfm_rejected_with_zero_nc_emitted(
        self, gauntlet_manifests: dict[str, CompileManifest]
    ) -> None:
        m = gauntlet_manifests["trapped_5axis_impeller_hub"]
        dec = m.decisions[0]
        assert dec.is_machinable is False
        assert dec.escalation_required is True

        cam = m.cam_results[0]
        assert cam.status == "rejected"
        assert cam.dfm_rejection is not None and cam.dfm_rejection.rejected is True
        assert len(cam.setups) == 0, "Rejected part MUST emit zero CAM setups"
        cam_ncs = list((Path(m.output_dir) / "cam").glob("*.nc"))
        assert not cam_ncs, f"Rejected part MUST emit zero .nc files, found: {cam_ncs}"

        combined_reasons = " ".join(
            list(cam.dfm_rejection.reasons)
            + list(dec.dfm_reasons)
            + list(m.assembly.bodies[0].dfm_geometric_flags)  # type: ignore[union-attr]
        ).lower()
        assert "angled" in combined_reasons or "undercut" in combined_reasons, (
            f"Expected angled_feature/undercut DFM reason, got: {combined_reasons}"
        )


class TestExternalUnseenCli:
    """Verify `zerocam eval-external fixtures/external_unseen` compiles unseen CC-BY-3.0 STEPs."""

    def test_eval_external_unseen_cli_exits_zero_and_generates_html_report(
        self, tmp_path: Path
    ) -> None:
        assert (EXTERNAL_UNSEEN_DIR / "freecad_sk08_shaft_support.step").is_file()
        assert (EXTERNAL_UNSEEN_DIR / "freecad_l_bracket_5hole.step").is_file()
        out_dir = tmp_path / "external_unseen_out"
        res = subprocess.run(
            [
                str(ZEROCAM_BIN),
                "eval-external",
                str(EXTERNAL_UNSEEN_DIR),
                "--out",
                str(out_dir),
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=480,
        )
        assert res.returncode == 0, f"eval-external failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        html_reports = list(out_dir.glob("*.html")) + list(out_dir.rglob("eval_external_report.html"))
        assert html_reports, f"Expected HTML report in {out_dir}"
        html_text = html_reports[0].read_text(encoding="utf-8")
        assert "freecad_sk08_shaft_support" in html_text
        assert "freecad_l_bracket_5hole" in html_text

        summary_json = out_dir / "eval_external_summary.json"
        if summary_json.is_file():
            summary = json.loads(summary_json.read_text(encoding="utf-8"))
            serialized = json.dumps(summary)
            assert "freecad_sk08_shaft_support" in serialized
            assert "freecad_l_bracket_5hole" in serialized
