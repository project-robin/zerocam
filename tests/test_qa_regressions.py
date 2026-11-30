"""Targeted offline/deterministic QA regression tests for Phase-2 bug fixes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from zerocam.cad import analyze_step_file
from zerocam.cam.lathe_2axis import compile_2axis_lathe
from zerocam.cam.mill_3axis import compile_3axis_mill
from zerocam.decision.policy import evaluate_part_policy
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    BoundingBox,
    DrexBodyDecision,
    PartPolicyDecision,
    RfqBundle,
    SheetMetalInfo,
)
from zerocam.quote.nesting import resolve_material
from zerocam.quote.quoting import quote_part
from zerocam.rfq_parser import extract_material_hints

REPO_ROOT = Path(__file__).resolve().parent.parent
BRUTAL_STEP = REPO_ROOT / "fixtures" / "rfq_brutal_assembly" / "brutal_assembly.step"
BEARING_STEP = (
    REPO_ROOT
    / "fixtures"
    / "external_unseen"
    / "5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP"
)
COLLAR_STEP = (
    REPO_ROOT
    / "fixtures"
    / "external_unseen"
    / "6435K12_Clamping_Shaft_Collar.STEP"
)
ADV_FIXTURES_ROOT = Path("/home/map/project-z/ev/zero-cam-test/fixtures/adversarial_machinable")
ADV_A_STEP = ADV_FIXTURES_ROOT / "adv_a_rotated_housing" / "adv_a_rotated_bracket.step"
ADV_C_STEP = ADV_FIXTURES_ROOT / "adv_c_turned_shaft" / "adv_c_ss304_shaft.step"

_Z_RE = re.compile(r"Z(-?\d+(?:\.\d+)?)")


@pytest.fixture(scope="module")
def bearing_analysis() -> AssemblyAnalysis:
    return analyze_step_file(BEARING_STEP)


@pytest.fixture(scope="module")
def collar_analysis() -> AssemblyAnalysis:
    return analyze_step_file(COLLAR_STEP)


def test_mill_manifold_thread_depth_and_explicit_plunge_feed(tmp_path: Path) -> None:
    """Thread-mill cuts full depth (<= -15mm) and every downward G01 Z has explicit F."""
    asm = analyze_step_file(BRUTAL_STEP)
    manifold = next(b for b in asm.bodies if b.name == "manifold_block")
    decision = PartPolicyDecision(
        body_id=manifold.body_id,
        body_name=manifold.name,
        process="cnc_3axis_mill",
        material_id="AL6061-T6",
        material_name="6061-T6 Aluminum",
        finish="anodize_clear",
        is_machinable=True,
        tight_tolerance_active=True,
        surface_roughness_active=True,
        thread_tap_active=True,
        thread_callouts=["M6x1.0-6H"],
        setups=["OP10_TOP"],
    )

    setups = compile_3axis_mill(manifold, decision, tmp_path)
    assert setups and setups[0].setup_id == "OP10_TOP"
    nc_text = Path(setups[0].nc_path).read_text(encoding="utf-8")

    assert "PROFILE SPRING PASS" in nc_text

    in_thread_mill = False
    thread_mill_zs: list[float] = []
    missing_f_lines: list[str] = []
    cur_z = 50.0

    for line in nc_text.splitlines():
        upper = line.upper()
        if "THREAD MILL" in upper:
            in_thread_mill = True
        elif in_thread_mill and ("(OP:" in upper or "M05" in upper):
            in_thread_mill = False

        mz = _Z_RE.search(upper)
        if mz:
            nz = float(mz.group(1))
            if "G01" in upper and nz < cur_z - 1e-6 and "F" not in upper:
                missing_f_lines.append(line)
            if in_thread_mill and ("G01" in upper or "G02" in upper or "G03" in upper):
                thread_mill_zs.append(nz)
            cur_z = nz

    assert thread_mill_zs, "Expected thread-mill cutting Z moves"
    assert min(thread_mill_zs) <= -15.0, f"Thread-mill too shallow: min Z={min(thread_mill_zs)}"
    assert not missing_f_lines, f"Downward G01 Z missing explicit F word: {missing_f_lines}"


def test_analyzer_rotation_invariant_threads_and_no_undercut_spam(
    bearing_analysis: AssemblyAnalysis,
    collar_analysis: AssemblyAnalysis,
) -> None:
    """5913K61_2 vs _5 rotation invariance, 6435K12 zero undercut spam, 5913K61_3 D:R < 5."""
    by_name_bearing = {b.name: b for b in bearing_analysis.bodies}
    b2 = by_name_bearing["5913K61_2"]
    b5 = by_name_bearing["5913K61_5"]
    b3 = by_name_bearing["5913K61_3"]

    assert "MODELED_HELICAL_THREADS" in b2.dfm_geometric_flags
    assert "MODELED_HELICAL_THREADS" in b5.dfm_geometric_flags
    assert len(b2.undercuts) == 0
    assert len(b5.undercuts) == 0

    b2_box = b2.mcs_bbox or b2.bbox
    b5_box = b5.mcs_bbox or b5.bbox
    dims2 = sorted([b2_box.dx, b2_box.dy, b2_box.dz])
    dims5 = sorted([b5_box.dx, b5_box.dy, b5_box.dz])
    for d2, d5 in zip(dims2, dims5):
        assert abs(d2 - d5) <= 0.05, f"Rotation-variant MCS bbox: {dims2} vs {dims5}"

    pocket_drs = [p.depth_to_radius_ratio for p in b3.pockets if p.depth_to_radius_ratio is not None]
    assert pocket_drs, "Expected pockets with depth_to_radius_ratio on 5913K61_3"
    assert max(pocket_drs) < 5.0
    assert b3.max_depth_to_radius_ratio is None or b3.max_depth_to_radius_ratio < 5.0

    by_name_collar = {b.name: b for b in collar_analysis.bodies}
    for name in ("6435K12_1", "6435K12_2"):
        body = by_name_collar[name]
        assert len(body.undercuts) == 0, f"{name} had spurious undercuts: {body.undercuts}"
        assert "MODELED_HELICAL_THREADS" in body.dfm_geometric_flags
        assert len(body.dfm_geometric_flags) == len(set(body.dfm_geometric_flags))


@pytest.mark.skipif(not ADV_A_STEP.is_file(), reason="adv_a external fixture not present")
def test_analyzer_adv_a_floor_fillet_and_top_chamfer() -> None:
    """adv_a populates PocketFeature.floor_fillet_radius_mm and top_chamfer_mm."""
    asm = analyze_step_file(ADV_A_STEP)
    body = asm.bodies[0]
    assert body.top_chamfer_mm is not None and body.top_chamfer_mm == pytest.approx(1.0, abs=0.15)
    assert body.pockets, "Expected at least one pocket on adv_a"
    assert any(
        p.floor_fillet_radius_mm is not None and abs(p.floor_fillet_radius_mm - 2.0) <= 0.15
        for p in body.pockets
    )
    assert any(
        p.top_chamfer_mm is not None and abs(p.top_chamfer_mm - 1.0) <= 0.15
        for p in body.pockets
    )


def test_al5052_resolution_and_laser_setup_time() -> None:
    """AL5052 resolves to AL5052-H32 and laser_sheet_metal setup time is 10.0 min ($12.50)."""
    hints = extract_material_hints("Material: AL5052 sheet, 3.0mm thick, qty 1")
    assert "5052-H32 Aluminum" in hints
    assert resolve_material("AL5052").material_id == "AL5052-H32"

    plate = BodyFeatures(
        body_id="laser_plate",
        name="laser_plate",
        center_of_mass=(0.0, 0.0, -1.5),
        bbox=BoundingBox(x_min=-50.0, x_max=50.0, y_min=-40.0, y_max=40.0, z_min=-3.0, z_max=0.0),
        volume_mm3=24000.0,
        surface_area_mm2=17080.0,
        sheet_metal=SheetMetalInfo(
            is_sheet_metal=True,
            thickness_mm=3.0,
            flat_area_mm2=8000.0,
            outer_contour_2d=[(-50.0, -40.0), (50.0, -40.0), (50.0, 40.0), (-50.0, 40.0)],
        ),
    )
    rfq = RfqBundle(rfq_dir=".", rfq_name="al5052_laser", raw_email_text="AL5052 sheet", material_hints=hints)
    drex = DrexBodyDecision(
        body_id="laser_plate",
        body_name="laser_plate",
        recommended_process="laser_sheet_metal",
        inferred_material="al_6061",
        inferred_finish="as_machined",
        process_probabilities={"laser_sheet_metal": 0.99},
        material_probabilities={"al_6061": 0.95},
        finish_probabilities={"as_machined": 0.95},
    )
    policy = evaluate_part_policy(plate, drex, rfq)
    assert policy.material_id == "AL5052-H32"

    pq = quote_part(plate, policy, requested_quantity=1)
    assert pq.setup_time_min == pytest.approx(10.0, abs=0.01)
    assert pq.cost_breakdown is not None
    assert pq.cost_breakdown.setup_cost_usd == pytest.approx(12.50, abs=0.01)


def test_lathe_stepped_behind_flange_emits_op10_and_op20(tmp_path: Path) -> None:
    """Stepped-behind-flange shaft (adv_c if present, plus synthetic) emits OP10_LATHE + OP20_LATHE."""
    syn_shaft = BodyFeatures(
        body_id="syn_shaft",
        name="stepped_flange_shaft",
        center_of_mass=(0.0, 0.0, -40.0),
        bbox=BoundingBox(x_min=-21.0, x_max=21.0, y_min=-21.0, y_max=21.0, z_min=-80.0, z_max=0.0),
        volume_mm3=52000.0,
        surface_area_mm2=10500.0,
        is_rotationally_symmetric=True,
        rotational_symmetry_score=0.99,
        rotational_axis=(0.0, 0.0, 1.0),
        lathe_profile_radii_mm=[
            (0.0, 9.0),
            (-16.0, 9.0),
            (-16.0, 13.0),
            (-40.0, 13.0),
            (-40.0, 21.0),
            (-58.0, 21.0),
            (-59.0, 15.0),
            (-79.0, 15.0),
            (-80.0, 14.0),
        ],
    )
    syn_dec = PartPolicyDecision(
        body_id="syn_shaft",
        body_name="stepped_flange_shaft",
        process="cnc_2axis_lathe",
        material_id="SS304",
        material_name="304 Stainless Steel",
        finish="as_machined",
        is_machinable=True,
    )
    syn_setups = compile_2axis_lathe(syn_shaft, syn_dec, tmp_path / "syn")
    assert [s.setup_id for s in syn_setups] == ["OP10_LATHE", "OP20_LATHE"]
    assert syn_setups[1].work_offset == "G55"
    assert syn_setups[1].orientation_axis == "-Z"

    if ADV_C_STEP.is_file():
        adv_c_body = analyze_step_file(ADV_C_STEP).bodies[0]
        adv_c_dec = PartPolicyDecision(
            body_id=adv_c_body.body_id,
            body_name=adv_c_body.name,
            process="cnc_2axis_lathe",
            material_id="SS304",
            material_name="304 Stainless Steel",
            finish="as_machined",
            is_machinable=True,
        )
        adv_c_setups = compile_2axis_lathe(adv_c_body, adv_c_dec, tmp_path / "adv_c")
        assert [s.setup_id for s in adv_c_setups] == ["OP10_LATHE", "OP20_LATHE"]
        assert "COUNTERBORE" in Path(adv_c_setups[0].nc_path).read_text(encoding="utf-8")
