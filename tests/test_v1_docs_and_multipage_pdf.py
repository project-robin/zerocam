"""Gate 11 — Multi-Page PDF Drawing Matching (Live Drex), Setup Sheets, FAI Plan & DFM Redesign Advisor."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from zerocam.models import FaiPlan
from zerocam.pipeline import compile_rfq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_MULTIPAGE = PROJECT_ROOT / "fixtures" / "rfq_multipage_pdf"
RFQ_BRUTAL = PROJECT_ROOT / "fixtures" / "rfq_brutal_assembly"
RFQ_GAUNTLET = PROJECT_ROOT / "fixtures" / "rfq_realworld_gauntlet"


def test_multipage_pdf_live_matching_setup_sheets_and_fai(tmp_path: Path) -> None:
    """Live Drex compile of 3-page PDF assembly must match per-page drawings and emit setup sheets & FAI."""
    manifest = compile_rfq(
        RFQ_MULTIPAGE,
        output_dir=tmp_path / "multipage_out",
        job_id="gate11_multipage",
        use_drex=True,
    )
    assert manifest.status == "completed", f"rfq_multipage_pdf failed: {manifest.errors}"
    assert manifest.drex_model_used.startswith("drex-max"), f"Unexpected model: {manifest.drex_model_used}"
    assert manifest.total_drex_cost_usd > 0.0
    assert manifest.rfq_bundle is not None
    assert len(manifest.rfq_bundle.pdf_page_images) == 3

    decs = {d.body_name: d for d in manifest.decisions}
    assert set(decs) >= {"manifold_plate", "precision_bearing_block", "optical_mount_base"}

    plate = decs["manifold_plate"]
    assert plate.matched_drawing_page == 1
    assert any("M8" in t for t in plate.thread_callouts), f"Missing M8 thread on page 1: {plate.thread_callouts}"

    bearing_blk = decs["precision_bearing_block"]
    assert bearing_blk.matched_drawing_page == 2
    tols = list(bearing_blk.drawing_callouts_injected) + (
        bearing_blk.drex_decision.tolerances_detected if bearing_blk.drex_decision else []
    )
    assert bearing_blk.tight_tolerance_active or any("0.01" in t for t in tols), (
        f"Missing ±0.010mm tight tolerance on page 2: active={bearing_blk.tight_tolerance_active}, tols={tols}"
    )

    opt = decs["optical_mount_base"]
    assert opt.matched_drawing_page == 3
    assert opt.surface_finish_ra_um is not None and opt.surface_finish_ra_um <= 0.45
    assert "anodize" in (opt.finish or "").lower()

    # Setup sheets (.html and .json) for every machined body
    assert manifest.cam_results
    for cam in manifest.cam_results:
        assert cam.setup_sheet_html_path and Path(cam.setup_sheet_html_path).is_file()
        assert cam.setup_sheet_json_path and Path(cam.setup_sheet_json_path).is_file()
        html_txt = Path(cam.setup_sheet_html_path).read_text(encoding="utf-8")
        json_obj = json.loads(Path(cam.setup_sheet_json_path).read_text(encoding="utf-8"))
        assert "G54" in html_txt
        assert json_obj.get("setups")
        assert json_obj["setups"][0].get("billet_dimensions_mm", {}).get("dx", 0) > 0

    # AS9102-RevC FAI plan
    assert manifest.fai_plan_path and Path(manifest.fai_plan_path).is_file()
    fai = FaiPlan.model_validate_json(Path(manifest.fai_plan_path).read_text(encoding="utf-8"))
    assert fai.standard == "AS9102-RevC"
    assert len(fai.characteristics) >= 3
    assert manifest.third_party_validation.get("passed") is True


def test_dfm_redesign_recommendations_quantify_savings(tmp_path: Path) -> None:
    """Unmachinable custom traps emit concrete redesign recommendations with $/unit savings > 0."""
    brutal = compile_rfq(RFQ_BRUTAL, output_dir=tmp_path / "brutal_dfm", use_drex=False)
    trap_dec = next(d for d in brutal.decisions if d.body_name == "dfm_trap_housing")
    assert trap_dec.is_machinable is False
    assert trap_dec.redesign_recommendations
    assert any(r.estimated_savings_usd_per_unit > 0.0 for r in trap_dec.redesign_recommendations)

    hub_dir = tmp_path / "hub_rfq"
    hub_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RFQ_GAUNTLET / "trapped_5axis_impeller_hub.step", hub_dir / "trapped_5axis_impeller_hub.step")
    hub = compile_rfq(hub_dir, output_dir=tmp_path / "hub_dfm", use_drex=False)
    hub_dec = hub.decisions[0]
    assert hub_dec.is_machinable is False
    assert hub_dec.redesign_recommendations
    assert any(r.estimated_savings_usd_per_unit > 0.0 for r in hub_dec.redesign_recommendations)
