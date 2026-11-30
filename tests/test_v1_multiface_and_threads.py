"""Gate 9 — Multi-Face 3-Axis Indexing, 3D Modeled Threads, COTS BOM & 3D Waterline Finishing."""

from __future__ import annotations

import shutil
from pathlib import Path

from zerocam.pipeline import compile_rfq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_UNSEEN = PROJECT_ROOT / "fixtures" / "external_unseen"
RFQ_GAUNTLET = PROJECT_ROOT / "fixtures" / "rfq_realworld_gauntlet"
RFQ_BRUTAL = PROJECT_ROOT / "fixtures" / "rfq_brutal_assembly"


def _stage_single_step(step_path: Path, work_dir: Path) -> Path:
    rfq_dir = work_dir / step_path.stem
    rfq_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, rfq_dir / step_path.name)
    return rfq_dir


def test_sk08_multiface_3axis_passes(tmp_path: Path) -> None:
    """freecad_sk08_shaft_support.step must compile via indexed multi-face 3-axis setups and pass."""
    rfq_dir = _stage_single_step(EXTERNAL_UNSEEN / "freecad_sk08_shaft_support.step", tmp_path)
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "sk08_out", use_drex=False)

    assert manifest.status == "completed", f"SK08 failed: {manifest.errors}"
    assert len(manifest.cam_results) == 1
    cam = manifest.cam_results[0]
    assert cam.process in ("3_axis_mill", "cnc_3axis_mill")
    assert cam.total_cycle_time_sec <= 420.0, f"SK08 cycle time bloated: {cam.total_cycle_time_sec:.1f}s"
    assert len(cam.setups) >= 2, f"Expected multi-face setups on SK08, got {len(cam.setups)}"
    wcs_codes = [sp.wcs or sp.work_offset for sp in cam.setups]
    assert len(set(wcs_codes)) == len(cam.setups), f"Expected distinct WCS codes, got {wcs_codes}"

    assert manifest.third_party_validation.get("passed") is True
    assert manifest.verifications
    for v in manifest.verifications:
        assert v.passed is True, f"SK08 {v.setup_id} failed: {v.issues}"
        assert v.target_completeness_pct >= 92.0
        assert v.gouge_voxel_count == 0
        assert v.fixture_collision_count == 0
        assert v.independent_3d is not None and v.independent_3d.passed is True


def test_6435k12_threads_and_mixed_cots(tmp_path: Path) -> None:
    """6435K12 collar compiles custom body with 3D helical threads (0 undercut spam) and classifies screw COTS."""
    rfq_dir = _stage_single_step(EXTERNAL_UNSEEN / "6435K12_Clamping_Shaft_Collar.STEP", tmp_path)
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "6435k12_out", use_drex=False)

    assert manifest.status == "completed", f"6435K12 failed: {manifest.errors}"
    assert manifest.assembly is not None
    assert len(manifest.decisions) == 2

    custom_body = next(b for b in manifest.assembly.bodies if b.name == "6435K12_1")
    custom_dec = next(d for d in manifest.decisions if d.body_name == "6435K12_1")
    assert custom_dec.is_cots is False
    assert custom_dec.process == "cnc_3axis_mill"
    assert len(custom_body.threaded_holes) >= 1, "Expected modeled 3D threaded holes extracted on 6435K12_1"
    assert not any("undercut" in r.lower() for r in custom_dec.dfm_reasons), (
        f"False undercut reported for modeled threads: {custom_dec.dfm_reasons}"
    )

    custom_cam = next(c for c in manifest.cam_results if c.body_name == "6435K12_1")
    assert custom_cam.total_cycle_time_sec <= 420.0, f"6435K12_1 cycle time bloated: {custom_cam.total_cycle_time_sec:.1f}s"
    custom_verifs = [v for v in manifest.verifications if v.body_name == "6435K12_1"]
    assert custom_verifs
    for v in custom_verifs:
        assert v.passed is True, f"6435K12_1 {v.setup_id} failed: {v.issues}"
        assert v.independent_3d is not None and v.independent_3d.passed is True
    assert manifest.third_party_validation.get("passed") is True

    screw_dec = next(d for d in manifest.decisions if d.body_name == "6435K12_2")
    screw_cam = next(c for c in manifest.cam_results if c.body_name == "6435K12_2")
    assert screw_dec.is_cots is True
    assert screw_dec.process == "cots_purchased"
    assert screw_dec.dfm_reasons == []
    assert screw_cam.status == "cots_purchased"
    assert manifest.quote is not None
    assert any(item.body_name == "6435K12_2" for item in manifest.quote.cots_bom)


def test_5913k61_all_cots_zero_false_dfm(tmp_path: Path) -> None:
    """5913K61 mounted ball bearing assembly must classify all 6 COTS bodies with zero false DFM errors."""
    rfq_dir = _stage_single_step(
        EXTERNAL_UNSEEN / "5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP",
        tmp_path,
    )
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "5913k61_out", use_drex=False)

    assert manifest.status == "completed", f"5913K61 failed: {manifest.errors}"
    assert len(manifest.decisions) >= 5
    for dec in manifest.decisions:
        assert dec.is_cots is True, f"{dec.body_name} should be COTS, got {dec.process}"
        assert dec.process == "cots_purchased"
        assert dec.dfm_reasons == [], f"{dec.body_name} had false DFM reasons: {dec.dfm_reasons}"
    assert manifest.quote is not None
    assert len(manifest.quote.cots_bom) == 1
    assert manifest.quote.cots_bom[0].category == "cots_bearing_assembly"
    assert manifest.quote.cots_bom[0].unit_cost_usd == 18.50
    assert manifest.quote.cots_bom[0].instance_count == 6


def test_rotated_l_bracket_3d_waterline_and_chamfer(tmp_path: Path) -> None:
    """rotated_l_bracket emits 3D waterline ball-nose finish and manifold_block emits edge-break chamfers."""
    rfq_dir = _stage_single_step(RFQ_GAUNTLET / "rotated_l_bracket.step", tmp_path)
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "rotated_out", use_drex=False)

    assert manifest.status == "completed", manifest.errors
    assert manifest.assembly is not None
    body = manifest.assembly.bodies[0]
    assert body.large_fillet_radius_mm is not None and body.large_fillet_radius_mm >= 2.0
    assert body.has_3d_sloped_surfaces is True

    nc_texts = [Path(sp.nc_path).read_text(encoding="utf-8") for sp in manifest.cam_results[0].setups]
    assert any("3D WATERLINE FINISH" in txt for txt in nc_texts), "Missing 3D WATERLINE FINISH marker"

    for v in manifest.verifications:
        assert v.passed is True, v.issues
        assert v.independent_3d is not None
        assert v.independent_3d.passed is True
        assert v.independent_3d.max_gouge_depth_mm <= 0.05

    brutal = compile_rfq(RFQ_BRUTAL, output_dir=tmp_path / "brutal_out", use_drex=False)
    manifold_cam = next(c for c in brutal.cam_results if c.body_name == "manifold_block")
    op10_text = Path(manifold_cam.setups[0].nc_path).read_text(encoding="utf-8")
    assert "EDGE-BREAK CHAMFER" in op10_text
