"""Requirement R2 — Mode A Auto-3+2 Routing & CAD Feature/COTS Classification Tests (F1–F5)."""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.GeomAbs import GeomAbs_Plane
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Face
from OCP.gp import gp_Pnt, gp_Vec

from zerocam.cad.analyzer import (
    _FaceRecord,
    _load_xcaf_solids,
    _plan_3plus2_orientations,
    analyze_step_file,
    deduplicate_assembly_bodies,
)
from zerocam.cam.mill_3plus2 import LinearOp, RapidOp, _emit_helical_hole, _rot_bc
from zerocam.decision.drex_client import DrexClient
from zerocam.decision.policy import (
    _body_needs_auto_3plus2,
    _classify_cots_part,
    evaluate_part_policy,
)
from zerocam.models import (
    BodyFeatures,
    BoundingBox,
    DrexBodyDecision,
    PlanarFaceInfo,
    RfqBundle,
    SheetMetalInfo,
)
from zerocam.pipeline import _build_offline_drex_decisions, compile_rfq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval_3plus2"
FIXTURES_DIR = PROJECT_ROOT / "fixtures"
WAVE1_DIR = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps"
WAVE2_DIR = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402


def _stage_mode_a_rfq(step_path: Path, work_dir: Path, *, email_extra: str = "") -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, work_dir / step_path.name)
    (work_dir / "email.txt").write_text(
        f"Please quote and manufacture {step_path.name} in AL6061-T6. Qty 5.{email_extra}\n",
        encoding="utf-8",
    )
    return work_dir


def _export_single_solid(step_path: Path, solid_index: int, out_step: Path) -> Path:
    _, solids, _ = _load_xcaf_solids(step_path)
    writer = STEPControl_Writer()
    writer.Transfer(solids[solid_index][1], STEPControl_AsIs)
    status = writer.Write(str(out_step))
    assert status == 1, f"Failed exporting solid_index={solid_index} from {step_path}"
    return out_step


def _make_synthetic_body(
    *,
    planar_faces: list[PlanarFaceInfo] | None = None,
    indexed_orientations_3plus2: list[dict] | None = None,
    cots_signature_hints: list[str] | None = None,
    sheet_metal: SheetMetalInfo | None = None,
) -> BodyFeatures:
    return BodyFeatures(
        body_id="syn_1",
        name="SyntheticPart",
        volume_mm3=1000.0,
        surface_area_mm2=800.0,
        center_of_mass=(0.0, 0.0, -5.0),
        bbox=BoundingBox(x_min=-10.0, x_max=10.0, y_min=-10.0, y_max=10.0, z_min=-10.0, z_max=0.0),
        planar_faces=planar_faces or [],
        indexed_orientations_3plus2=indexed_orientations_3plus2 or [],
        cots_signature_hints=cots_signature_hints or [],
        sheet_metal=sheet_metal or SheetMetalInfo(),
    )


def test_f1_kp08_routes_to_3plus2_and_preserves_sk08_rotated_2020_impeller(tmp_path: Path) -> None:
    """F1: KP08 Metal case auto-routes to 3+2 & passes isolated oracle; sk08/rotated/2020/impeller preserved."""
    kp08_step = WAVE2_DIR / "freecad_kp08_pillow_block.step"
    rfq_kp08 = _stage_mode_a_rfq(kp08_step, tmp_path / "rfq_kp08")

    manifest = compile_rfq(rfq_kp08, output_dir=tmp_path / "out_kp08", use_drex=False)
    assert manifest.status == "completed"

    by_name = {d.body_name: d for d in manifest.decisions}
    assert by_name["Metal case"].process == "3plus2_indexed_5axis"
    assert by_name["Metal case"].is_machinable is True
    assert "AUTO_BREP_3PLUS2_ROUTED" in by_name["Metal case"].policy_rules_triggered

    for cots_name in ("Ball 001", "Cage 001_1", "Rivet 001", "Seal 001", "Outer Ring001", "Inner Ring001", "Body_1"):
        assert by_name[cots_name].is_cots is True
        assert by_name[cots_name].process == "cots_purchased"
        assert by_name[cots_name].dfm_reasons == []

    metal_body = next(b for b in manifest.assembly.bodies if b.name == "Metal case")
    orient_labels = {p.get("label") for p in metal_body.indexed_orientations_3plus2}
    assert "B11_C90" in orient_labels

    iso_kp08 = _export_single_solid(kp08_step, metal_body.solid_index, tmp_path / "kp08_metal_case.step")
    for dialect in ("fanuc", "haas"):
        m_d = compile_rfq(
            rfq_kp08,
            output_dir=tmp_path / f"out_kp08_{dialect}",
            use_drex=False,
            post_processor=dialect,
        )
        assert m_d.status == "completed"
        cam = next(c for c in m_d.cam_results if c.body_name == "Metal case")
        assert cam.process == "3plus2_indexed_5axis"
        assert cam.status == "compiled"
        ores = verify_3plus2_program(Path(cam.setups[0].nc_path), iso_kp08, tolerance_mm=0.05)
        assert ores.passed is True, f"KP08 ({dialect}) oracle failed: {ores.issues}"
        assert ores.rs274_ok is True
        assert ores.issues == []

    # Non-regression checks under Mode A (no "3+2" in RFQ)
    expected = [
        (FIXTURES_DIR / "external_unseen" / "freecad_sk08_shaft_support.step", "cnc_3axis_mill"),
        (FIXTURES_DIR / "rfq_realworld_gauntlet" / "rotated_l_bracket.step", "cnc_3axis_mill"),
        (FIXTURES_DIR / "external_unseen" / "freecad_2020_corner_bracket.step", "unmachinable_requires_5axis_or_edm"),
        (FIXTURES_DIR / "rfq_realworld_gauntlet" / "trapped_5axis_impeller_hub.step", "unmachinable_requires_5axis_or_edm"),
        (WAVE1_DIR / "mikedh_featuretype.step", "3plus2_indexed_5axis"),
        (WAVE1_DIR / "freecad_shf08_flange_support.step", "3plus2_indexed_5axis"),
    ]
    for step_p, expected_proc in expected:
        rfq_d = _stage_mode_a_rfq(step_p, tmp_path / f"rfq_{step_p.stem}")
        m = compile_rfq(rfq_d, output_dir=tmp_path / f"out_{step_p.stem}", use_drex=False)
        assert m.decisions[0].process == expected_proc, f"{step_p.name} routed to {m.decisions[0].process}"


def test_f1_co_normal_tilted_pad_unit_boundaries() -> None:
    """F1 unit boundaries: co-normal 11-deg sum >= 50 triggers; small 45-deg edge chamfers & underside do not."""
    # Two 28 mm^2 11-deg co-normal faces (nz = +0.982) -> sum 56 >= 50 -> True
    body_tilted = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=(0.0, -0.191, 0.982), area_mm2=28.0, orientation="other"),
            PlanarFaceInfo(face_index=2, normal=(0.0, -0.191, 0.982), area_mm2=28.0, orientation="other"),
        ]
    )
    assert _body_needs_auto_3plus2(body_tilted) is True

    # Two 48 mm^2 45-deg edge chamfers (nz = +0.707) -> excluded -> False
    body_45_chamfers = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=(0.0, -0.7071, 0.7071), area_mm2=48.0, orientation="other"),
            PlanarFaceInfo(face_index=2, normal=(0.0, -0.7071, 0.7071), area_mm2=48.0, orientation="other"),
        ]
    )
    assert _body_needs_auto_3plus2(body_45_chamfers) is False

    # Underside 100 mm^2 face (nz = -0.707 < -0.42, < 120 mm^2) -> False
    body_underside = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=(0.0, -0.7071, -0.7071), area_mm2=100.0, orientation="other"),
        ]
    )
    assert _body_needs_auto_3plus2(body_underside) is False

    # Single large >= 120 mm^2 beveled face even with nz = -0.707 (mikedh_featuretype pattern) -> True
    body_large_bevel = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=(0.7071, 0.0, -0.7071), area_mm2=150.0, orientation="other"),
        ]
    )
    assert _body_needs_auto_3plus2(body_large_bevel) is True


def test_f2_kfl08_bearing_cots_and_isolated_oracle_pass(tmp_path: Path) -> None:
    """F2: KFL08 bearing subcomponents classify as COTS, Case001 passes oracle, linkrods/6435K12 preserved."""
    kfl08_step = WAVE2_DIR / "freecad_kfl08_flange_block.step"
    rfq_kfl08 = _stage_mode_a_rfq(kfl08_step, tmp_path / "rfq_kfl08")
    manifest = compile_rfq(rfq_kfl08, output_dir=tmp_path / "out_kfl08", use_drex=False)
    assert manifest.status == "completed"

    by_name = {d.body_name: d for d in manifest.decisions}
    for cots_name in ("Ball 001", "Cage 001_1", "Rivet 001", "Seal 001", "Outer Ring001", "Inner Ring001", "Body_1"):
        assert by_name[cots_name].is_cots is True
        assert by_name[cots_name].process == "cots_purchased"
        assert by_name[cots_name].dfm_reasons == []

    machined_cams = [c for c in manifest.cam_results if c.status != "cots_purchased"]
    assert len(machined_cams) == 1
    assert machined_cams[0].body_name == "Case001"
    assert machined_cams[0].process == "3plus2_indexed_5axis"
    assert machined_cams[0].status == "compiled"

    case_body = next(b for b in manifest.assembly.bodies if b.name == "Case001")
    iso_kfl08 = _export_single_solid(kfl08_step, case_body.solid_index, tmp_path / "kfl08_case001.step")
    for dialect in ("fanuc", "haas"):
        m_d = compile_rfq(
            rfq_kfl08,
            output_dir=tmp_path / f"out_kfl08_{dialect}",
            use_drex=False,
            post_processor=dialect,
        )
        cam = next(c for c in m_d.cam_results if c.body_name == "Case001")
        ores = verify_3plus2_program(Path(cam.setups[0].nc_path), iso_kfl08, tolerance_mm=0.05)
        assert ores.passed is True, f"KFL08 ({dialect}) oracle failed: {ores.issues}"
        assert ores.rs274_ok is True
        assert ores.issues == []

    # Non-regression: occt_linkrods & 6435K12
    rfq_link = _stage_mode_a_rfq(WAVE2_DIR / "occt_linkrods.step", tmp_path / "rfq_link")
    m_link = compile_rfq(rfq_link, output_dir=tmp_path / "out_link", use_drex=False)
    assert m_link.decisions[0].is_cots is False
    # Machined (not COTS) and the shipped program must pass verification: either the 3-axis plan
    # passes, or it failed and was re-planned as 3+2 by the auto-escalation rule.
    link_dec = m_link.decisions[0]
    assert m_link.verifications and all(v.passed for v in m_link.verifications), [
        (v.setup_id, [i.code.value for i in v.issues]) for v in m_link.verifications
    ]
    assert link_dec.process == "cnc_3axis_mill" or (
        link_dec.process == "3plus2_indexed_5axis"
        and "AUTO_3AXIS_VERIFY_FAIL_ESCALATED_3PLUS2" in link_dec.policy_rules_triggered
    ), (link_dec.process, link_dec.policy_rules_triggered)

    rfq_collar = _stage_mode_a_rfq(
        FIXTURES_DIR / "external_unseen" / "6435K12_Clamping_Shaft_Collar.STEP",
        tmp_path / "rfq_collar",
    )
    m_collar = compile_rfq(rfq_collar, output_dir=tmp_path / "out_collar", use_drex=False)
    collar_by_name = {d.body_name: d for d in m_collar.decisions}
    assert collar_by_name["6435K12_1"].is_cots is False
    assert collar_by_name["6435K12_2"].is_cots is True

    # Unit checks for _classify_cots_part pricing & categories
    dummy_drex = DrexBodyDecision(body_id="syn_1", body_name="SyntheticPart")
    assert _classify_cots_part(_make_synthetic_body(cots_signature_hints=["cots_bearing_rivet"]), dummy_drex) == (
        True,
        "cots_fastener_or_pin",
        0.45,
    )
    assert _classify_cots_part(_make_synthetic_body(cots_signature_hints=["cots_fastener_pin"]), dummy_drex) == (
        True,
        "cots_fastener_or_pin",
        0.45,
    )
    assert _classify_cots_part(_make_synthetic_body(cots_signature_hints=["cots_bearing_cage"]), dummy_drex) == (
        True,
        "cots_bearing_or_ball",
        1.20,
    )
    assert _classify_cots_part(_make_synthetic_body(cots_signature_hints=["cots_bearing_inner_ring"]), dummy_drex) == (
        True,
        "cots_bearing_or_ball",
        8.50,
    )
    assert _classify_cots_part(
        _make_synthetic_body(cots_signature_hints=["cots_fastener_screw", "cots_set_screw"]), dummy_drex
    ) == (True, "cots_fastener_or_pin", 0.45)


def test_f3_t_joining_plate_auto_3plus2_and_sheet_metal_non_regression(tmp_path: Path) -> None:
    """F3: Flat multi-bevel sheet (t_joining_plate) routes to 3+2; single-bevel/bent/flat laser plates preserved."""
    t_plate = WAVE2_DIR / "freecad_t_joining_plate.step"
    rfq_tp = _stage_mode_a_rfq(t_plate, tmp_path / "rfq_tp")
    manifest = compile_rfq(rfq_tp, output_dir=tmp_path / "out_tp", use_drex=False)
    assert manifest.status == "completed"
    assert manifest.decisions[0].process == "3plus2_indexed_5axis"
    assert manifest.decisions[0].is_machinable is True
    assert manifest.cam_results[0].status == "compiled"

    for dialect in ("fanuc", "haas"):
        m_d = compile_rfq(
            rfq_tp,
            output_dir=tmp_path / f"out_tp_{dialect}",
            use_drex=False,
            post_processor=dialect,
        )
        ores = verify_3plus2_program(Path(m_d.cam_results[0].setups[0].nc_path), t_plate, tolerance_mm=0.05)
        assert ores.passed is True, f"t_joining_plate ({dialect}) oracle failed: {ores.issues}"

    sheet_expected = [
        (FIXTURES_DIR / "external_unseen" / "freecad_l_bracket_5hole.step", "laser_sheet_metal"),
        (FIXTURES_DIR / "external_unseen" / "freecad_nema17_sheet_bracket.step", "unsupported_sheet_metal_bending"),
        (FIXTURES_DIR / "rfq_realworld_gauntlet" / "irregular_gusset_plate.step", "laser_sheet_metal"),
        (WAVE2_DIR / "freecad_gantry_plate_20mm.step", "laser_sheet_metal"),
    ]
    for step_p, expected_proc in sheet_expected:
        rfq_s = _stage_mode_a_rfq(step_p, tmp_path / f"rfq_{step_p.stem}")
        m = compile_rfq(rfq_s, output_dir=tmp_path / f"out_{step_p.stem}", use_drex=False)
        assert m.decisions[0].process == expected_proc, f"{step_p.name} routed to {m.decisions[0].process}"


def test_f4_stepcode_io1_cm_mode_a_dfm_rejected_and_5913k61_cots(tmp_path: Path) -> None:
    """F4: stepcode_io1_cm off-axis bolt holes suppress false COTS bearing tag; 5913K61 stays COTS.

    R5 (tightened with the user's approval): io1 is a flanged hub (6 axial bolt holes on a flange, snap-ring groove
    on the OD). Its old 'internal bearing raceway' rejection was a false positive: the raceway rule read the bolt
    holes as a shadowed recess. A 2-axis lathe still cannot make the off-axis holes, so the lathe plan must fail
    verification and the body must end as an auto-escalated 3+2 program that passes our verifier and the oracle
    with every hole machined.
    """
    from out.audit_3plus2_benchmark.run_holdout_audit import _analyze_nc_per_plane_and_holes
    from zerocam.pipeline import AUTO_ESCALATE_LATHE_3PLUS2_RULE

    io1_step = WAVE2_DIR / "stepcode_io1_cm.stp"
    asm_io1 = analyze_step_file(io1_step, output_dir=tmp_path / "cad_io1")
    assert asm_io1.bodies[0].cots_signature_hints == []

    rfq_io1 = _stage_mode_a_rfq(io1_step, tmp_path / "rfq_io1")
    m_io1 = compile_rfq(rfq_io1, output_dir=tmp_path / "out_io1", use_drex=False)
    dec_io1 = m_io1.decisions[0]
    assert dec_io1.is_cots is False
    assert not any("raceway" in r.lower() for r in (dec_io1.dfm_reasons or [])), dec_io1.dfm_reasons
    assert dec_io1.is_machinable is True and dec_io1.process == "3plus2_indexed_5axis", dec_io1.process
    assert AUTO_ESCALATE_LATHE_3PLUS2_RULE in dec_io1.policy_rules_triggered
    assert any(
        "2-axis lathe program failed verification" in e and "INCOMPLETE_MACHINING" in e for e in dec_io1.escalations
    ), dec_io1.escalations
    assert m_io1.verifications and all(v.passed for v in m_io1.verifications), [
        (v.setup_id, v.passed, [(i.code.value, i.message[:120]) for i in v.issues if i.severity == "error"][:3])
        for v in m_io1.verifications
    ]
    nc_paths = [Path(s.nc_path) for c in m_io1.cam_results for s in c.setups]
    assert nc_paths and all("3PLUS2" in p.name for p in nc_paths), nc_paths  # stale lathe program removed
    ores_io1 = verify_3plus2_program(nc_paths[0], io1_step, tolerance_mm=0.05, require_full_part=False)
    assert ores_io1.passed, [i.code for i in ores_io1.issues]
    deep_io1 = _analyze_nc_per_plane_and_holes(nc_paths[0], io1_step)
    assert deep_io1["holes_machined"] == deep_io1["total_holes_in_step"] == 7

    # Non-regression: 5913K61 mounted bearing remains 100% COTS
    b5913_step = FIXTURES_DIR / "external_unseen" / "5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP"
    rfq_5913 = _stage_mode_a_rfq(b5913_step, tmp_path / "rfq_5913")
    m_5913 = compile_rfq(rfq_5913, output_dir=tmp_path / "out_5913", use_drex=False)
    assert all(d.is_cots and d.process == "cots_purchased" for d in m_5913.decisions)
    assert m_5913.quote is not None
    assert len(m_5913.quote.cots_bom) == 1
    assert m_5913.quote.cots_bom[0].unit_cost_usd == pytest.approx(18.50)


def test_f5_drex_offline_parity_and_stale_unmachinable_cleanup(tmp_path: Path) -> None:
    """F5: _build_offline_drex_decisions and DrexClient.offline_fallback agree across Mode A targets."""
    client = DrexClient()
    parity_steps = [
        WAVE2_DIR / "freecad_t_joining_plate.step",
        FIXTURES_DIR / "external_unseen" / "freecad_l_bracket_5hole.step",
        WAVE1_DIR / "mikedh_featuretype.step",
        WAVE1_DIR / "freecad_shf08_flange_support.step",
        FIXTURES_DIR / "rfq_realworld_gauntlet" / "trapped_5axis_impeller_hub.step",
        WAVE2_DIR / "stepcode_io1_cm.stp",
        FIXTURES_DIR / "external_unseen" / "freecad_sk08_shaft_support.step",
        EVAL_DIR / "fixtures" / "angled_manifold_45deg.step",
    ]
    for idx, step_p in enumerate(parity_steps):
        asm = deduplicate_assembly_bodies(analyze_step_file(step_p, output_dir=tmp_path / f"cad_{idx}"))
        rfq = RfqBundle(
            rfq_name=f"parity_{step_p.stem}",
            rfq_dir=str(step_p.parent),
            raw_email_text=f"Please machine {step_p.name} in AL6061-T6. Qty 5.",
            step_files=[str(step_p)],
            material_hints=["AL6061-T6"],
        )
        pipe_decs = _build_offline_drex_decisions(asm, rfq)
        for body, p_dec in zip(asm.bodies, pipe_decs):
            c_dec = client.offline_fallback(body, rfq)
            assert p_dec.recommended_process == c_dec.recommended_process, (
                f"Parity mismatch on {step_p.name} ({body.name}): "
                f"pipeline={p_dec.recommended_process} vs drex_client={c_dec.recommended_process}"
            )

    # Stale DREX_UNMACHINABLE_PROCESS cleanup when auto_3plus2 routes to 3plus2_indexed_5axis
    body_tilted = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=(0.0, -0.191, 0.982), area_mm2=28.0, orientation="other"),
            PlanarFaceInfo(face_index=2, normal=(0.0, -0.191, 0.982), area_mm2=28.0, orientation="other"),
        ],
        indexed_orientations_3plus2=[{"plane_id": "P1_+Z", "label": "+Z"}, {"plane_id": "P2_B11_C90", "label": "B11_C90"}],
    )
    stale_drex = DrexBodyDecision(
        body_id="syn_1",
        body_name="SyntheticPart",
        recommended_process="unmachinable_requires_5axis_or_edm",
        process_probabilities={"unmachinable_requires_5axis_or_edm": 0.92},
        inferred_material="al_6061",
        material_probabilities={"al_6061": 0.95},
        inferred_finish="as_machined",
        finish_probabilities={"as_machined": 0.90},
    )
    rfq_syn = RfqBundle(
        rfq_name="syn_cleanup",
        rfq_dir=str(tmp_path),
        raw_email_text="Machine SyntheticPart in AL6061-T6. Qty 5.",
        material_hints=["AL6061-T6"],
    )
    decision = evaluate_part_policy(body_tilted, stale_drex, rfq_syn)
    assert decision.process == "3plus2_indexed_5axis"
    assert decision.is_machinable is True
    assert decision.escalation_required is False
    assert "DREX_UNMACHINABLE_PROCESS" not in decision.policy_rules_triggered
    assert "AUTO_BREP_3PLUS2_ROUTED" in decision.policy_rules_triggered


def test_f3_real_ocp_flat_sheet_sub120_bevels_route_to_3plus2(tmp_path: Path) -> None:
    """Real OCP 100x100x3 mm flat sheet with two ~90 mm^2 30-deg bevels emits 2 non-cardinal planes & routes 3+2."""
    plate = BRepPrimAPI_MakeBox(gp_Pnt(-50.0, -50.0, -3.0), gp_Pnt(50.0, 50.0, 0.0)).Shape()
    dx = 3.0 / math.tan(math.radians(30.0))
    bevel_len = 15.0
    y0 = -0.5 * bevel_len
    for x_sign in (1.0, -1.0):
        if x_sign > 0:
            pts = [gp_Pnt(50.0 - dx, y0, 0.0), gp_Pnt(55.0, y0, 0.0), gp_Pnt(55.0, y0, -4.0), gp_Pnt(50.0, y0, -3.0)]
        else:
            pts = [gp_Pnt(-50.0 + dx, y0, 0.0), gp_Pnt(-50.0, y0, -3.0), gp_Pnt(-55.0, y0, -4.0), gp_Pnt(-55.0, y0, 0.0)]
        poly = BRepBuilderAPI_MakePolygon()
        for pt in pts:
            poly.Add(pt)
        poly.Close()
        cutter = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(poly.Wire()).Face(), gp_Vec(0.0, bevel_len, 0.0)).Shape()
        plate = BRepAlgoAPI_Cut(plate, cutter).Shape()

    step_path = tmp_path / "flat_sheet_bevels_90mm2.step"
    writer = STEPControl_Writer()
    writer.Transfer(plate, STEPControl_AsIs)
    assert writer.Write(str(step_path)) == 1

    rfq_dir = _stage_mode_a_rfq(step_path, tmp_path / "rfq_sub120_sheet")
    manifest = compile_rfq(rfq_dir, output_dir=tmp_path / "out_sub120_sheet", use_drex=False)
    body = manifest.assembly.bodies[0]
    assert body.sheet_metal.is_sheet_metal is True
    assert body.sheet_metal.bend_count == 0
    labels = {p.get("label") for p in body.indexed_orientations_3plus2}
    assert {"+Z", "B30_C0", "B30_C180"}.issubset(labels)
    assert manifest.decisions[0].process == "3plus2_indexed_5axis"
    assert manifest.decisions[0].is_machinable is True


def test_policy_analyzer_chamfer_47_5_boundary_and_conormal_clustering_parity() -> None:
    """Policy and analyzer agree on 47.5-deg <50mm^2 chamfers, 0.5-deg co-normal grouping, and 2mm^2 floor."""
    bbox = BoundingBox(x_min=-10.0, x_max=10.0, y_min=-10.0, y_max=10.0, z_min=-10.0, z_max=0.0)
    dummy_face = TopoDS_Face()

    # 1. Two 49.9 mm^2 chamfers at exact 47.5 deg from +Z (42.5 deg from +Y)
    n475 = (0.0, math.sin(math.radians(47.5)), math.cos(math.radians(47.5)))
    recs_475 = [
        _FaceRecord(face_index=1, face=dummy_face, surf_type=GeomAbs_Plane, surf_name="Plane", area_mm2=49.9, normal=n475, center=(0.0, 0.0, 0.0), bbox=bbox),
        _FaceRecord(face_index=2, face=dummy_face, surf_type=GeomAbs_Plane, surf_name="Plane", area_mm2=49.9, normal=n475, center=(0.0, 5.0, 0.0), bbox=bbox),
    ]
    assert [p["label"] for p in _plan_3plus2_orientations(recs_475, [], [], is_sheet_metal=False, is_rot_sym=False)] == ["+Z"]
    body_475 = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=n475, area_mm2=49.9, orientation="other"),
            PlanarFaceInfo(face_index=2, normal=n475, area_mm2=49.9, orientation="other"),
        ],
        indexed_orientations_3plus2=[],
    )
    assert _body_needs_auto_3plus2(body_475) is False

    # 2. Two 26.0 mm^2 co-normal pads at 11.0 deg and 11.5 deg (0.5 deg apart < 2.5 deg), empty orientations
    n110 = (math.sin(math.radians(11.0)), 0.0, math.cos(math.radians(11.0)))
    n115 = (math.sin(math.radians(11.5)), 0.0, math.cos(math.radians(11.5)))
    recs_conorm = [
        _FaceRecord(face_index=1, face=dummy_face, surf_type=GeomAbs_Plane, surf_name="Plane", area_mm2=26.0, normal=n110, center=(0.0, 0.0, 0.0), bbox=bbox),
        _FaceRecord(face_index=2, face=dummy_face, surf_type=GeomAbs_Plane, surf_name="Plane", area_mm2=26.0, normal=n115, center=(0.0, 5.0, 0.0), bbox=bbox),
    ]
    orients_conorm = _plan_3plus2_orientations(recs_conorm, [], [], is_sheet_metal=False, is_rot_sym=False)
    assert len(orients_conorm) == 2
    body_conorm = _make_synthetic_body(
        planar_faces=[
            PlanarFaceInfo(face_index=1, normal=n110, area_mm2=26.0, orientation="other"),
            PlanarFaceInfo(face_index=2, normal=n115, area_mm2=26.0, orientation="other"),
        ],
        indexed_orientations_3plus2=[],
    )
    assert _body_needs_auto_3plus2(body_conorm) is True

    # 3. Micro-facet floor (< 2.0 mm^2): 30 x 1.8 mm^2 = 54 mm^2 -> False in both analyzer and policy
    recs_micro = [
        _FaceRecord(face_index=i, face=dummy_face, surf_type=GeomAbs_Plane, surf_name="Plane", area_mm2=1.8, normal=n110, center=(0.0, float(i), 0.0), bbox=bbox)
        for i in range(30)
    ]
    assert [p["label"] for p in _plan_3plus2_orientations(recs_micro, [], [], is_sheet_metal=False, is_rot_sym=False)] == ["+Z"]
    body_micro = _make_synthetic_body(
        planar_faces=[PlanarFaceInfo(face_index=i, normal=n110, area_mm2=1.8, orientation="other") for i in range(30)],
        indexed_orientations_3plus2=[],
    )
    assert _body_needs_auto_3plus2(body_micro) is False


def test_emit_helical_hole_b90_approach_safety() -> None:
    """On B != 0 planes, _emit_helical_hole checks from z_safe_rapid and never blindly rapids to z=0.5."""

    class _MockGuard:
        def __init__(self, *, block_above_half: bool) -> None:
            self.vise_keepout_z = -100.0
            self.block_above_half = block_above_half
            self.checked_segments: list[tuple[float, float]] = []

        def segment_safe(self, p0, p1, rot, tool_r, stickout, flute, is_cutting=True) -> bool:
            z0, z1 = float(p0[2]), float(p1[2])
            self.checked_segments.append((z0, z1))
            if self.block_above_half and max(z0, z1) > 0.5 and min(z0, z1) < 20.0:
                return False
            return True

    rot_b90 = _rot_bc(90.0, 0.0)
    ops_clear: list = []
    guard_clear = _MockGuard(block_above_half=False)
    emitted_clear = _emit_helical_hole(
        ops_clear, 0.0, 0.0, -3.0, -10.0, 6.0, 6.0, 30.0, 500.0, 200.0, rot_b90, guard_clear, 50.0, 20.0, [0.0, 0.0, 30.0]
    )
    assert emitted_clear == 1
    assert not any(isinstance(op, RapidOp) and op.z == 0.5 for op in ops_clear)
    assert any(isinstance(op, LinearOp) and op.z == -1.5 for op in ops_clear)
    assert any(abs(z0 - 30.0) < 1e-6 for z0, _ in guard_clear.checked_segments)

    ops_blocked: list = []
    guard_blocked = _MockGuard(block_above_half=True)
    emitted_blocked = _emit_helical_hole(
        ops_blocked, 0.0, 0.0, -3.0, -10.0, 6.0, 6.0, 30.0, 500.0, 200.0, rot_b90, guard_blocked, 50.0, 20.0, [0.0, 0.0, 30.0]
    )
    assert emitted_blocked == 0
    assert ops_blocked == []
