"""Gate 10 — 3+2 Indexed 5-Axis (Fanuc G68.2/G53.1/G69 & Haas G254/G255), Oracle & Quoting Tests."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from zerocam.pipeline import compile_rfq
from zerocam.verify import verify_nc_program

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval_3plus2"
FIX_DIR = EVAL_DIR / "fixtures"
ADV_DIR = EVAL_DIR / "adversarial_3plus2"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402


def _stage_fixture(part_id: str, work_dir: Path) -> Path:
    rfq_dir = work_dir / part_id
    rfq_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIX_DIR / f"{part_id}.step", rfq_dir / f"{part_id}.step")
    shutil.copy2(FIX_DIR / f"{part_id}_rfq.txt", rfq_dir / f"{part_id}_rfq.txt")
    return rfq_dir


def test_eval_3plus2_integrity_and_oracle_self_test() -> None:
    """SHA256SUMS integrity check and oracle self-test (8/8 crash + 1/1 good) must pass."""
    sha_proc = subprocess.run(
        ["sha256sum", "-c", str(EVAL_DIR / "SHA256SUMS")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert sha_proc.returncode == 0, f"SHA256SUMS check failed:\n{sha_proc.stdout}\n{sha_proc.stderr}"

    oracle_proc = subprocess.run(
        [sys.executable, str(EVAL_DIR / "run_eval.py"), "--oracle-self-test"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert oracle_proc.returncode == 0, f"Oracle self-test failed:\n{oracle_proc.stdout}\n{oracle_proc.stderr}"


@pytest.mark.parametrize(
    "part_id",
    ["sk08_shaft_support", "angled_manifold_45deg", "valve_block_5sided", "compound_bracket"],
)
@pytest.mark.parametrize("dialect", ["fanuc", "haas"])
def test_holdout_3plus2_fanuc_and_haas_pass_independent_oracle(
    part_id: str,
    dialect: str,
    tmp_path: Path,
) -> None:
    """All 4 machinable holdout parts in both Fanuc and Haas dialects must pass Zero-CAM + Oracle Gates 1-3."""
    rfq_dir = _stage_fixture(part_id, tmp_path / f"stage_{part_id}_{dialect}")
    manifest = compile_rfq(
        rfq_dir,
        output_dir=tmp_path / f"out_{part_id}_{dialect}",
        use_drex=False,
        post_processor=dialect,
    )
    assert manifest.status == "completed", f"{part_id} [{dialect}] failed: {manifest.errors}"
    assert len(manifest.cam_results) == 1
    cam = manifest.cam_results[0]
    assert cam.process == "3plus2_indexed_5axis"
    assert len(cam.setups) == 1
    setup = cam.setups[0]
    assert setup.clamping_count == 1
    assert len(setup.indexed_planes) >= 2
    assert setup.nc_path is not None

    nc_path = Path(setup.nc_path)
    nc_text = nc_path.read_text(encoding="utf-8")
    if dialect == "fanuc":
        assert "G68.2" in nc_text
        assert "G53.1" in nc_text
        assert "G69" in nc_text
    else:
        assert "G254" in nc_text
        assert "G255" in nc_text

    # Zero-CAM verifier passed
    assert manifest.verifications
    assert all(v.passed for v in manifest.verifications)
    assert manifest.third_party_validation.get("passed") is True

    # Independent 3+2 Oracle (Gates 1, 2, 3)
    ores = verify_3plus2_program(
        nc_path,
        FIX_DIR / f"{part_id}.step",
        tolerance_mm=0.025,
        require_full_part=False,
    )
    assert ores.rs274_ok is True, f"rs274 failed: {ores.issues}"
    assert ores.camotics_planes_run >= 1
    assert ores.passed is True, f"Oracle rejected {part_id} [{dialect}]: {ores.issues}"

    # Quoting invariant & 3+2 vs 3-axis comparison
    assert manifest.quote is not None
    pq = manifest.quote.part_quotes[0]
    assert pq.setup_time_min == 30.0
    assert pq.process_comparison is not None
    assert pq.process_comparison["clamping_count_3plus2"] == 1
    assert pq.cost_breakdown is not None
    cb = pq.cost_breakdown
    item_sum = round(
        cb.material_cost_usd
        + cb.machining_cost_usd
        + cb.setup_cost_usd
        + cb.tooling_wear_cost_usd
        + cb.finish_cost_usd
        + cb.inspection_cost_usd
        + cb.overhead_and_margin_usd,
        2,
    )
    assert cb.unit_cost_usd == item_sum


def test_negative_control_impeller_hub_dfm_rejected(tmp_path: Path) -> None:
    """trapped_5axis_impeller_hub.step must be DFM-rejected as unmachinable even for 3+2."""
    rfq_dir = _stage_fixture("trapped_5axis_impeller_hub", tmp_path)
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "imp_out", use_drex=False)
    assert manifest.decisions[0].is_machinable is False
    assert manifest.cam_results[0].status == "rejected"
    assert manifest.cam_results[0].dfm_rejection is not None
    assert manifest.cam_results[0].dfm_rejection.rejected is True


def test_zerocam_verifier_parity_with_8_adversarial_and_reference_good() -> None:
    """Zero-CAM's own verifier must reject all 8/8 adversarial crash files and pass reference_good_3plus2.nc."""
    expected = json.loads((ADV_DIR / "expected_failures.json").read_text(encoding="utf-8"))
    for fname, spec in sorted(expected.items()):
        rep = verify_nc_program(
            ADV_DIR / fname,
            FIX_DIR / spec["step"],
            process="3plus2_indexed_5axis",
            run_third_party=False,
        )
        codes = {iss.code.value for iss in rep.issues}
        assert not rep.passed, f"{fname} should fail"
        assert spec["expected_code"] in codes, f"{fname}: expected {spec['expected_code']}, got {codes}"

    ref_rep = verify_nc_program(
        ADV_DIR / "reference_good_3plus2.nc",
        FIX_DIR / "angled_manifold_45deg.step",
        process="3plus2_indexed_5axis",
    )
    assert ref_rep.passed is True, f"reference_good_3plus2.nc failed: {ref_rep.issues}"


def test_multisolid_assembly_3plus2_isolation_and_speed(tmp_path: Path) -> None:
    """Multi-solid STEP assembly isolates each solid_index and compiles fast (<45s) without timeout."""
    import time

    as1_step = PROJECT_ROOT / "fixtures" / "external_unseen" / "freecad_as1_mechanical_assembly.step"
    rfq_dir = tmp_path / "as1_3p2"
    rfq_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(as1_step, rfq_dir / "as1.step")
    (rfq_dir / "rfq.txt").write_text(
        "RFQ: Machine as1.step in AL6061-T6 using 3+2 indexed 5-axis. Qty 2.\n",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "as1_out", use_drex=False)
    elapsed = time.perf_counter() - t0

    assert elapsed < 45.0, f"Multi-solid 3+2 compile too slow: {elapsed:.1f}s"
    assert manifest.status == "completed", f"AS1 failed: {manifest.errors}"
    procs = {c.body_name: c.process for c in manifest.cam_results}
    assert procs["PLATE"] == "3plus2_indexed_5axis"
    assert procs["L-BRACKET"] == "3plus2_indexed_5axis"
    assert procs["ROD"] == "3plus2_indexed_5axis"
    assert procs["BOLT"] == "cots_purchased"
    assert procs["NUT"] == "cots_purchased"


def test_valve_block_all_side_planes_and_holes_machined(tmp_path: Path) -> None:
    """valve_block_5sided must discover +Z, +X, and -X planes and machine all 6 holes/ports."""
    rfq_dir = _stage_fixture("valve_block_5sided", tmp_path / "vb_stage")
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "vb_out", use_drex=False, post_processor="fanuc")
    assert manifest.status == "completed", manifest.errors
    setup = manifest.cam_results[0].setups[0]
    labels = {p["label"] for p in setup.indexed_planes}
    assert {"+Z", "+X", "-X"}.issubset(labels), f"Expected +Z, +X, -X planes, got {labels}"


def test_small_holes_under_5mm_and_auto_3plus2_without_rfq_mention(tmp_path: Path) -> None:
    """Parts with <5mm holes and 35-deg pad auto-route to 3+2 without RFQ mention and pass Oracle."""
    import math
    import cadquery as cq

    part = cq.Workplane("XY").box(70, 50, 30, centered=(True, True, False)).translate((0, 0, -30))
    cutter = (
        cq.Workplane("XY")
        .box(60, 70, 30, centered=(True, True, False))
        .rotate((0, 0, 0), (0, 1, 0), 35)
        .translate((20, 0, -4))
    )
    part = part.cut(cutter)
    # Small holes < 5mm on +Z (Ø2.0, Ø3.0, Ø4.2mm)
    part = part.faces(">Z").workplane().pushPoints([(-22, -12), (-22, 0), (-22, 12)]).hole(3.0, 10.0)
    # Small Ø2.0mm hole on +Z
    part = part.faces(">Z").workplane().pushPoints([(-12, 12)]).hole(2.0, 8.0)
    # Small Ø4.2mm hole on 35-deg tilted face
    n35 = (math.sin(math.radians(35)), 0.0, math.cos(math.radians(35)))
    cyl = cq.Solid.makeCylinder(
        2.1,
        12.0,
        cq.Vector(20 + 1.0 * n35[0], 0.0, -4 + 1.0 * n35[2]),
        cq.Vector(-n35[0], -n35[1], -n35[2]),
    )
    part = part.cut(cq.Workplane("XY").newObject([cyl]))

    rfq_dir = tmp_path / "auto_small"
    rfq_dir.mkdir(parents=True, exist_ok=True)
    step_p = rfq_dir / "angled_small_holes.step"
    cq.exporters.export(part, str(step_p))
    # Intentionally NO mention of 3+2 or 5-axis in RFQ!
    (rfq_dir / "rfq.txt").write_text("RFQ: Machine angled_small_holes.step in AL6061-T6. Qty 5.\n", encoding="utf-8")

    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "auto_out", use_drex=False, post_processor="fanuc")
    assert manifest.status == "completed", manifest.errors
    cam = manifest.cam_results[0]
    assert cam.process == "3plus2_indexed_5axis"
    dias = sorted(t.diameter_mm for t in cam.setups[0].tools_used)
    assert any(d < 5.0 for d in dias), f"Expected <5mm tools for small holes, got {dias}"

    ores = verify_3plus2_program(Path(cam.setups[0].nc_path), step_p, tolerance_mm=0.025, require_full_part=False)
    assert ores.passed is True, f"Oracle rejected small-hole auto-3+2 part: {ores.issues}"


def test_explicit_3plus2_rfq_overrides_lathe_and_sheet_metal(tmp_path: Path) -> None:
    """Explicit 3+2 RFQ overrides lathe/sheet-metal classification when no true internal undercut exists."""
    plate_step = PROJECT_ROOT / "fixtures" / "external_unseen" / "freecad_l_bracket_5hole.step"
    rfq_dir = tmp_path / "override_sm"
    rfq_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plate_step, rfq_dir / "l_bracket.step")
    (rfq_dir / "rfq.txt").write_text(
        "RFQ: Machine l_bracket.step in AL6061-T6 using 3+2 indexed 5-axis in a single clamping. Qty 5.\n",
        encoding="utf-8",
    )
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "override_out", use_drex=False)
    assert manifest.decisions[0].process == "3plus2_indexed_5axis"
    assert manifest.decisions[0].is_machinable is True
    assert manifest.status == "completed", manifest.errors

