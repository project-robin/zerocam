"""Requirement R4 — gaps found re-benchmarking 15 internet STEP files after R1–R3.

1. Deep through-holes open at both ends are drilled from both sides (featuretype 9.9 mm x 63.5 mm bore).
2. Auto-routed 3-axis bodies that fail verification are re-planned as 3+2 (hirth joint).
3. Large-radius contour arcs are polygonised by chord tolerance, not a fixed angle (R320 laser plate).
4. Auto-routed lathe bodies that fail verification are re-planned as 3+2 (stepcode sg1_c5).
5. Mill programs home Z in machine coordinates before the first tool, so a part modelled far above
   Z0 (stepcode dm1_id bolt, zmin 57.5 mm) is never approached from an assumed spindle height.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from zerocam.cad.analyzer import CONTOUR_CHORD_TOL_MM, _edge_sample_count, analyze_step_file
from zerocam.cam.mill_3plus2 import _load_raw_step_context
from zerocam.models import (
    AssemblyAnalysis,
    CamResult,
    PartPolicyDecision,
    RfqBundle,
    VerificationReport,
)
from zerocam.pipeline import (
    AUTO_ESCALATE_3PLUS2_RULE,
    AUTO_ESCALATE_LATHE_3PLUS2_RULE,
    _try_escalate_failed_3axis_to_3plus2,
    compile_rfq,
    deduplicate_assembly_bodies,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval_3plus2"
WAVE1_DIR = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps"
FEATURETYPE_STEP = WAVE1_DIR / "mikedh_featuretype.step"
HIRTH_STEP = WAVE1_DIR / "freecad_hirth_joint.step"
BASE_INTERFACE_STEP = WAVE1_DIR / "mikedh_base_interface.step"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402

RFQ_AUTO = "Material: 6061-T6 aluminum. Quantity: 10. Tolerance: +/- 0.05 mm."
RFQ_3PLUS2 = "Material: 6061-T6 aluminum. Quantity: 10. Process: 3+2 indexed 5-axis single clamping."


def _stage(step_path: Path, work_dir: Path, rfq_text: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, work_dir / step_path.name)
    (work_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")
    return work_dir


def _write_step(shape, out_step: Path) -> Path:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    assert writer.Write(str(out_step)) == 1
    return out_step


# ---------------------------------------------------------------- 1. deep through-holes


def test_deep_horizontal_through_hole_split_into_two_opposed_halves(tmp_path: Path) -> None:
    # 30 x 80 x 30 block with a 10 mm bore along Y through the full 80 mm (L/D = 8).
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -40.0, 0.0), 30.0, 80.0, 30.0).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, -41.0, 15.0), gp_Dir(0.0, 1.0, 0.0)), 5.0, 82.0).Shape()
    step = _write_step(BRepAlgoAPI_Cut(block, bore).Shape(), tmp_path / "deep_cross_bore.step")

    ctx = _load_raw_step_context(step)
    bores = [h for h in ctx.holes if abs(h.diameter_mm - 10.0) < 0.05]
    assert len(bores) == 2, [(h.center, h.axis_inward, h.depth_mm) for h in ctx.holes]
    axes = sorted(float(h.axis_inward[1]) for h in bores)
    assert axes[0] == pytest.approx(-1.0, abs=1e-6) and axes[1] == pytest.approx(1.0, abs=1e-6)
    for h in bores:
        assert h.depth_mm == pytest.approx(41.0, abs=0.05)  # 80 / 2 + 1 mm overlap
        assert not h.is_partial


def test_short_and_vertical_through_holes_are_not_split(tmp_path: Path) -> None:
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 0.0), 30.0, 30.0, 60.0).Shape()
    short_bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, -16.0, 30.0), gp_Dir(0.0, 1.0, 0.0)), 5.0, 32.0).Shape()
    vertical_bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(8.0, 8.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 2.0, 62.0).Shape()
    part = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(block, short_bore).Shape(), vertical_bore).Shape()
    ctx = _load_raw_step_context(_write_step(part, tmp_path / "no_split.step"))

    assert len([h for h in ctx.holes if abs(h.diameter_mm - 10.0) < 0.05]) == 1  # 30 mm long: one side
    vert = [h for h in ctx.holes if abs(h.diameter_mm - 4.0) < 0.05]
    assert len(vert) == 1 and vert[0].depth_mm == pytest.approx(60.0, abs=0.05)  # -Z end unreachable


@pytest.mark.skipif(not FEATURETYPE_STEP.is_file(), reason="Wave-1 internet STEP not present")
def test_featuretype_all_21_holes_machined_and_oracle_passes(tmp_path: Path) -> None:
    from out.audit_3plus2_benchmark.run_holdout_audit import _analyze_nc_per_plane_and_holes

    man = compile_rfq(_stage(FEATURETYPE_STEP, tmp_path / "rfq", RFQ_3PLUS2), tmp_path / "out", use_drex=False)
    nc = Path(next(s.nc_path for c in man.cam_results for s in c.setups if s.process == "3plus2_indexed_5axis"))
    deep = _analyze_nc_per_plane_and_holes(nc, FEATURETYPE_STEP)
    assert deep["holes_machined"] == deep["total_holes_in_step"] == 21
    assert {"B90.0_C90.0", "B90.0_C-90.0"} <= set(deep["plane_cuts"])
    res = verify_3plus2_program(nc, FEATURETYPE_STEP, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [i.code for i in res.issues]


# ---------------------------------------------------------------- 2. 3-axis -> 3+2 escalation


def _fake_inputs(process: str, passed: bool, rfq_text: str):
    from zerocam.models import BodyFeatures, BoundingBox, DrexBodyDecision

    body = BodyFeatures(
        body_id="b1",
        name="Part",
        volume_mm3=1000.0,
        surface_area_mm2=800.0,
        center_of_mass=(0.0, 0.0, -5.0),
        bbox=BoundingBox(x_min=-10, x_max=10, y_min=-10, y_max=10, z_min=-10, z_max=0),
    )
    decision = PartPolicyDecision(body_id="b1", body_name="Part", process=process)
    cam = CamResult(body_id="b1", body_name="Part", process=process, material_id="AL6061-T6", status="compiled")
    verifs = [VerificationReport(body_id="b1", body_name="Part", setup_id="OP10_TOP", passed=passed, status="PASS" if passed else "FAIL")]
    rfq = RfqBundle(rfq_dir="/x", rfq_name="x", raw_email_text=rfq_text)
    drex = [DrexBodyDecision(body_id="b1", body_name="Part")]
    asm = AssemblyAnalysis(step_path="/x/part.step", bodies=[body])
    return body, decision, cam, verifs, rfq, drex, asm


@pytest.mark.parametrize(
    "process,passed,rfq_text",
    [
        ("cnc_3axis_mill", True, RFQ_AUTO),  # 3-axis passed: keep it
        ("cnc_3axis_mill", False, RFQ_AUTO + " Machine on a 3-axis mill."),  # customer asked for 3-axis
        ("cnc_2axis_lathe", True, RFQ_AUTO),  # lathe passed: keep it
        ("cnc_2axis_lathe", False, RFQ_AUTO + " Turned part, CNC lathe."),  # customer asked for turning
        ("laser_sheet_metal", False, RFQ_AUTO),
    ],
)
def test_escalation_skipped_when_not_applicable(process: str, passed: bool, rfq_text: str) -> None:
    calls: list[str] = []
    args = _fake_inputs(process, passed, rfq_text)
    out = _try_escalate_failed_3axis_to_3plus2(
        *args,
        snapshot_fn=lambda: set(),
        compile_fn=lambda b, d: calls.append("compile"),
        verify_fn=lambda b, d, c: calls.append("verify"),
    )
    assert out is None and calls == []


@pytest.mark.skipif(not HIRTH_STEP.is_file(), reason="Wave-1 internet STEP not present")
def test_hirth_joint_mode_a_escalates_to_3plus2_and_passes_oracle(tmp_path: Path) -> None:
    man = compile_rfq(_stage(HIRTH_STEP, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    dec = man.decisions[0]
    assert dec.process == "3plus2_indexed_5axis"
    assert AUTO_ESCALATE_3PLUS2_RULE in dec.policy_rules_triggered
    assert "EXPLICIT_RFQ_3PLUS2_OVERRIDE" not in dec.policy_rules_triggered
    assert all(v.passed for v in man.verifications)
    # The failed 3-axis program must not be left behind next to the 3+2 one.
    ncs = sorted((tmp_path / "out").rglob("*.nc"))
    assert [p.name for p in ncs] == [Path(s.nc_path).name for c in man.cam_results for s in c.setups]
    assert all("3PLUS2" in p.name for p in ncs)
    res = verify_3plus2_program(ncs[0], HIRTH_STEP, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [i.code for i in res.issues]


# ---------------------------------------------------------------- 3. chord-tolerance contours


@pytest.mark.parametrize("radius", [3.2, 25.0, 320.0, 2000.0])
def test_circle_sampling_respects_chord_tolerance(radius: float) -> None:
    circ = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), radius)
    curve = BRepAdaptor_Curve(BRepBuilderAPI_MakeEdge(circ, 0.0, math.pi).Edge())
    n = _edge_sample_count(curve, curve.FirstParameter(), curve.LastParameter())
    step = math.pi / (n - 1)
    sagitta = radius * (1.0 - math.cos(0.5 * step))
    assert sagitta <= CONTOUR_CHORD_TOL_MM + 1e-9
    assert n >= 10


@pytest.mark.skipif(not BASE_INTERFACE_STEP.is_file(), reason="Wave-1 internet STEP not present")
def test_base_interface_r320_laser_contour_passes_verifier(tmp_path: Path) -> None:
    man = compile_rfq(_stage(BASE_INTERFACE_STEP, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    assert man.decisions[0].process == "laser_sheet_metal"
    assert man.verifications and all(v.passed for v in man.verifications), [
        (i.code.value, i.message) for v in man.verifications for i in v.issues
    ][:5]
    nc = Path(man.cam_results[0].setups[0].nc_path)
    pts = []
    for line in nc.read_text().splitlines():
        if line.startswith("G01") and "X" in line and "Y" in line:
            x = float(line.split("X")[1].split()[0])
            y = float(line.split("Y")[1].split()[0])
            pts.append(np.array([x, y]))
    big_arc_chords = [
        float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]) if min(np.linalg.norm(a), np.linalg.norm(b)) > 315.0
    ]
    assert big_arc_chords and max(big_arc_chords) < 8.0  # sagitta(8 mm, R320) = 0.025 mm


# ---------------------------------------------------------------- 4. coaxial split + micro holes

KP08_STEP = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2" / "freecad_kp08_pillow_block.step"


def test_coaxial_blind_holes_separated_by_material_are_not_merged(tmp_path: Path) -> None:
    # Two 2 mm blind holes, 5 mm deep, on one X axis from opposite faces; 20 mm of solid between them.
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -10.0, 0.0), 30.0, 20.0, 20.0).Shape()
    left = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-16.0, 0.0, 10.0), gp_Dir(1.0, 0.0, 0.0)), 1.0, 6.0).Shape()
    right = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(16.0, 0.0, 10.0), gp_Dir(-1.0, 0.0, 0.0)), 1.0, 6.0).Shape()
    part = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(block, left).Shape(), right).Shape()
    ctx = _load_raw_step_context(_write_step(part, tmp_path / "coaxial_blind.step"))

    small = [h for h in ctx.holes if abs(h.diameter_mm - 2.0) < 0.05]
    assert len(small) == 2, [(h.center, h.depth_mm) for h in small]
    assert all(h.depth_mm == pytest.approx(5.0, abs=0.05) for h in small)
    assert sorted(float(h.axis_inward[0]) for h in small) == pytest.approx([-1.0, 1.0], abs=1e-6)


def test_micro_full_hole_gets_exact_drill_but_partial_arc_keeps_endmill() -> None:
    from zerocam.cam.mill_3plus2 import _select_hole_tool
    from zerocam.models import ToolSpec

    em = ToolSpec(
        tool_id="em_1", tool_number=45, name="1mm EM", tool_type="endmill", diameter_mm=1.0,
        flute_count=2, flute_length_mm=3.0, stickout_mm=12.0, max_rpm=30000,
    )
    tool, is_drill = _select_hole_tool(1.3, [em], 20.0, 10.0, 12000, {})
    assert is_drill is True and tool.tool_type == "drill" and tool.diameter_mm == pytest.approx(1.3)
    tool_p, is_drill_p = _select_hole_tool(1.3, [em], 20.0, 10.0, 12000, {}, is_partial=True)
    assert is_drill_p is False and tool_p.tool_id == "em_1"
    tool_big, is_drill_big = _select_hole_tool(4.0, [em], 20.0, 10.0, 12000, {})
    assert is_drill_big is False and tool_big.tool_id == "em_1"  # >= 3 mm keeps helical boring


@pytest.mark.skipif(not KP08_STEP.is_file(), reason="Wave-2 internet STEP not present")
def test_kp08_all_5_cylindrical_features_machined_and_oracle_passes(tmp_path: Path) -> None:
    from out.audit_3plus2_benchmark.run_holdout_audit import _analyze_nc_per_plane_and_holes
    from out.audit_3plus2_benchmark.run_wave2_benchmark import _export_single_solid_step

    man = compile_rfq(_stage(KP08_STEP, tmp_path / "rfq", RFQ_3PLUS2), tmp_path / "out", use_drex=False)
    cam = next(c for c in man.cam_results if c.setups and c.setups[0].process == "3plus2_indexed_5axis")
    body = next(b for b in man.assembly.bodies if b.body_id == cam.body_id)
    assert all(v.passed for v in man.verifications if v.body_id == cam.body_id)
    iso = tmp_path / "kp08_case.step"
    assert _export_single_solid_step(KP08_STEP, body.solid_index, iso)
    nc = Path(cam.setups[0].nc_path)
    deep = _analyze_nc_per_plane_and_holes(nc, iso)
    assert deep["holes_machined"] == deep["total_holes_in_step"] == 5
    res = verify_3plus2_program(nc, iso, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [i.code for i in res.issues]


# ---------------------------------------------------------------- 4. first-tool machine-Z home


@pytest.mark.parametrize("dialect,home", [("fanuc", "G53 G00 Z0.0"), ("haas", "G53 G00 Z0.")])
def test_first_tool_change_is_preceded_by_machine_z_home(dialect: str, home: str) -> None:
    from zerocam.cam.posts import get_post_processor

    src = "%\nO1001 (T)\nG90 G21 G17 G40 G49 G80 G54\nT01 M06\nS8000 M03\nG00 X0 Y0 Z10.0\nG01 Z-1.0 F200\nG00 Z10.0\nM30\n%\n"
    out = get_post_processor(dialect).repost(src).splitlines()
    t_idx = out.index("T01 M06")
    assert home in out[:t_idx], out[: t_idx + 1]
    assert out.count(home) >= 1 and sum(1 for ln in out[:t_idx] if ln.startswith("G53")) == 1
    # Lathe programs do not get a mill Z home.
    lathe = get_post_processor(dialect).repost(src.replace("G17", "G18"), is_lathe=True).splitlines()
    assert not any(ln.startswith("G53") for ln in lathe[: lathe.index("T01 M06")])


@pytest.mark.parametrize("dialect", ["fanuc", "haas"])
def test_part_modelled_far_above_z0_passes_oracle(tmp_path: Path, dialect: str) -> None:
    # 30 x 30 x 15 block with a 6 mm through-hole, modelled at Z 60..75 (like the dm1_id bolt).
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 60.0), 30.0, 30.0, 15.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 59.0), gp_Dir(0.0, 0.0, 1.0)), 3.0, 17.0).Shape()
    step = _write_step(BRepAlgoAPI_Cut(block, hole).Shape(), tmp_path / "elevated_block.step")

    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_3PLUS2), tmp_path / "out", use_drex=False, post_processor=dialect)
    nc = Path(next(s.nc_path for c in man.cam_results for s in c.setups if s.process == "3plus2_indexed_5axis"))
    assert man.verifications and all(v.passed for v in man.verifications)
    res = verify_3plus2_program(nc, step, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [(i.code, i.message) for i in res.issues][:5]


# ---------------------------------------------------------------- 5. lathe -> 3+2 escalation


def test_failed_auto_lathe_body_escalates_to_3plus2(monkeypatch: pytest.MonkeyPatch) -> None:
    import zerocam.decision.policy as policy

    def _fake_policy(body, drex, rfq, assembly_body_count=1):
        assert "auto-escalated after 2-axis lathe verification failure" in rfq.raw_email_text
        return PartPolicyDecision(
            body_id=body.body_id, body_name=body.name, process="3plus2_indexed_5axis", is_machinable=True,
            policy_rules_triggered=["EXPLICIT_RFQ_3PLUS2_OVERRIDE"],
        )

    monkeypatch.setattr(policy, "evaluate_part_policy", _fake_policy)
    body, decision, cam, verifs, rfq, drex, asm = _fake_inputs("cnc_2axis_lathe", False, RFQ_AUTO)
    from zerocam.models import SetupProgram

    new_cam = CamResult(
        body_id="b1", body_name="Part", process="3plus2_indexed_5axis", material_id="AL6061-T6", status="compiled",
        setups=[SetupProgram(setup_id="OP10_3PLUS2", process="3plus2_indexed_5axis", nc_path="/x/a.nc")],
    )
    ok = [VerificationReport(body_id="b1", body_name="Part", setup_id="OP10_3PLUS2", passed=True, status="PASS")]
    out = _try_escalate_failed_3axis_to_3plus2(
        body, decision, cam, verifs, rfq, drex, asm,
        snapshot_fn=lambda: set(), compile_fn=lambda b, d: new_cam, verify_fn=lambda b, d, c: (c, ok),
    )
    assert out is not None
    dec, cam_out, verifs_out, _ = out
    assert dec.process == "3plus2_indexed_5axis" and cam_out is new_cam and verifs_out == ok
    assert AUTO_ESCALATE_LATHE_3PLUS2_RULE in dec.policy_rules_triggered
    assert "EXPLICIT_RFQ_3PLUS2_OVERRIDE" not in dec.policy_rules_triggered
    assert any("2-axis lathe program failed verification" in e for e in dec.escalations)

    # A failing 3+2 re-plan is discarded and the lathe result stands.
    bad = [VerificationReport(body_id="b1", body_name="Part", setup_id="OP10_3PLUS2", passed=False, status="FAIL")]
    assert _try_escalate_failed_3axis_to_3plus2(
        body, decision, cam, verifs, rfq, drex, asm,
        snapshot_fn=lambda: set(), compile_fn=lambda b, d: new_cam, verify_fn=lambda b, d, c: (c, bad),
    ) is None


SG1_STEP = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2" / "stepcode_sg1_c5.stp"


@pytest.mark.skipif(not SG1_STEP.is_file(), reason="Wave-2 internet STEP not present")
def test_sg1_c5_mode_a_lathe_failure_escalates_and_passes_oracle(tmp_path: Path) -> None:
    man = compile_rfq(_stage(SG1_STEP, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    dec = man.decisions[0]
    assert dec.process == "3plus2_indexed_5axis", (dec.process, dec.policy_rules_triggered)
    assert AUTO_ESCALATE_LATHE_3PLUS2_RULE in dec.policy_rules_triggered
    assert man.verifications and all(v.passed for v in man.verifications)
    ncs = [Path(s.nc_path) for c in man.cam_results for s in c.setups]
    assert ncs and all("3PLUS2" in p.name for p in ncs), ncs  # stale lathe programs removed
    res = verify_3plus2_program(ncs[0], SG1_STEP, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [i.code for i in res.issues]


# ---------------------------------------------------------------- 6. physical tool reach


def test_tool_reach_limits_follow_shank_size() -> None:
    from zerocam.cam.tool_reach import max_cut_depth_mm, max_stickout_mm, shank_diameter_mm

    assert [shank_diameter_mm(d) for d in (0.44, 2.9, 3.0, 5.0, 6.0, 12.0)] == [3.0, 3.0, 6.0, 6.0, 6.0, 12.0]
    assert max_stickout_mm(1.0) == 45.0 and max_stickout_mm(5.0) == 90.0 and max_stickout_mm(12.0) == 180.0
    assert max_cut_depth_mm(1.3, is_drill=True) == pytest.approx(15.6)
    assert max_cut_depth_mm(4.0, is_drill=False) == pytest.approx(40.0)


def test_hole_tools_never_exceed_physical_reach() -> None:
    from zerocam.cam.mill_3plus2 import _select_hole_tool
    from zerocam.cam.tool_reach import max_stickout_mm
    from zerocam.models import ToolSpec

    em = ToolSpec(tool_id="em_1", tool_number=45, name="1mm EM", tool_type="endmill", diameter_mm=1.0,
                  flute_count=2, flute_length_mm=3.0, stickout_mm=12.0, max_rpm=30000)
    for dia, cat in ((1.3, [em]), (1.3, []), (4.0, [em]), (10.0, [])):
        tool, _ = _select_hole_tool(dia, cat, 249.0, 239.0, 12000, {})
        assert tool.stickout_mm <= max_stickout_mm(tool.diameter_mm) + 1e-6, (dia, tool.stickout_mm)
        assert tool.flute_length_mm < tool.stickout_mm


TALL_RFQ = "Material: 6061-T6 aluminum. Quantity: 10. Process: 3+2 indexed 5-axis single clamping."


def test_tall_part_tools_within_reach_and_impossible_tool_fails_verifier(tmp_path: Path) -> None:
    import re as _re

    from zerocam.cam.tool_reach import max_stickout_mm
    from zerocam.models import VerificationErrorCode
    from zerocam.verify.verify_3plus2 import verify_3plus2_nc

    # 40 x 40 x 150 column (tall-part path) with a 6 mm side hole near the base and a 5 mm top hole.
    block = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -20.0, 0.0), 40.0, 40.0, 150.0).Shape()
    side = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(21.0, 0.0, 30.0), gp_Dir(-1.0, 0.0, 0.0)), 3.0, 12.0).Shape()
    top = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(8.0, 8.0, 151.0), gp_Dir(0.0, 0.0, -1.0)), 2.5, 16.0).Shape()
    step = _write_step(BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(block, side).Shape(), top).Shape(), tmp_path / "column.step")

    man = compile_rfq(_stage(step, tmp_path / "rfq", TALL_RFQ), tmp_path / "out", use_drex=False)
    setup = next(s for c in man.cam_results for s in c.setups if s.process == "3plus2_indexed_5axis")
    for t in setup.tools_used:
        assert t.stickout_mm <= max_stickout_mm(t.diameter_mm) + 1e-6, (t.name, t.diameter_mm, t.stickout_mm)
    assert man.verifications and all(v.passed for v in man.verifications)
    nc = Path(setup.nc_path)
    assert verify_3plus2_program(nc, step, tolerance_mm=0.05, require_full_part=False).passed

    # The same program claiming a 5 mm tool at 249 mm stickout must fail our verifier.
    text = nc.read_text(encoding="utf-8")
    bad_text, n = _re.subn(r"(\(TOOL: T2 D5\.0[^)]*STICKOUT=)[\d.]+", r"\g<1>249.0", text)
    if n == 0:
        bad_text, n = _re.subn(r"(\(TOOL: T1 D[\d.]+[^)]*STICKOUT=)[\d.]+", r"\g<1>999.0", text)
    assert n >= 1
    bad = tmp_path / "impossible_reach.nc"
    bad.write_text(bad_text, encoding="utf-8")
    rep = verify_3plus2_nc(bad, step, run_independent_3d=False)
    assert not rep.passed
    assert VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED in {i.code for i in rep.issues}


# ---------------------------------------------------------------- 7. corpus findings (R5)

CORPUS_DIR = PROJECT_ROOT / "out" / "r5" / "corpus"


@pytest.mark.parametrize("dialect", ["fanuc", "haas"])
def test_part_modelled_high_with_side_hole_passes_oracle(tmp_path: Path, dialect: str) -> None:
    # 30 x 30 x 20 block at Z 60..80 with a 6 mm side hole along X: the B=90 plane's assumed start
    # (local 0,0,50 about the work origin) used to sit at global Z=0, inside the vise keepout.
    block = BRepPrimAPI_MakeBox(gp_Pnt(-15.0, -15.0, 60.0), 30.0, 30.0, 20.0).Shape()
    side = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(16.0, 0.0, 70.0), gp_Dir(-1.0, 0.0, 0.0)), 3.0, 10.0).Shape()
    step = _write_step(BRepAlgoAPI_Cut(block, side).Shape(), tmp_path / "high_side_hole.step")

    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_3PLUS2), tmp_path / "out", use_drex=False, post_processor=dialect)
    assert man.verifications and all(v.passed for v in man.verifications), [
        (i.code, i.message) for v in man.verifications for i in v.issues
    ][:4]
    setup = next(s for c in man.cam_results for s in c.setups if s.process == "3plus2_indexed_5axis")
    text = Path(setup.nc_path).read_text(encoding="utf-8")
    res = verify_3plus2_program(Path(setup.nc_path), step, tolerance_mm=0.05, require_full_part=False)
    assert res.passed, [(i.code, i.message) for i in res.issues][:4]
    if dialect == "fanuc":
        g682 = [ln for ln in text.splitlines() if ln.startswith("G68.2")]
        assert g682 and all(float(ln.split("Z")[1].split()[0]) > 80.0 for ln in g682), g682  # origin above the part
        assert "(PLANE P2_+X" in text or "(PLANE P2_" in text
    else:
        assert "SKIPPED: PART MODELLED" in text  # G254 has no work origin; plane not posted


@pytest.mark.skipif(not (CORPUS_DIR / "c015_KittyCAD_68095k348_flange.step").is_file(), reason="R5 corpus not present")
def test_flange_with_open_groove_is_not_rejected_as_raceway(tmp_path: Path) -> None:
    step = CORPUS_DIR / "c015_KittyCAD_68095k348_flange.step"
    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    dec = man.decisions[0]
    assert dec.is_machinable, dec.dfm_reasons
    assert not any("raceway" in r.lower() for r in dec.dfm_reasons)
    assert man.verifications and all(v.passed for v in man.verifications)


@pytest.mark.skipif(not (CORPUS_DIR / "c000_mathworks_Pin_Housing_A2.step").is_file(), reason="R5 corpus not present")
def test_annular_relief_around_pin_core_is_not_an_inaccessible_hole(tmp_path: Path) -> None:
    step = CORPUS_DIR / "c000_mathworks_Pin_Housing_A2.step"
    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    dec = man.decisions[0]
    assert dec.is_machinable, dec.dfm_reasons
    assert not any("blocked at both ends" in r for r in dec.dfm_reasons)
    assert man.verifications and all(v.passed for v in man.verifications)


@pytest.mark.skipif(
    not (CORPUS_DIR / "c023_DW_Tas_a_orbiter_adapter_o2_xol.step").is_file()
    or not (CORPUS_DIR / "c196_FreeCAD_Screw_M6x16_ISO4762_8_8_A2K.step").is_file(),
    reason="R5 corpus not present",
)
def test_threaded_block_is_not_cots_but_real_screw_is(tmp_path: Path) -> None:
    adapter = compile_rfq(_stage(CORPUS_DIR / "c023_DW_Tas_a_orbiter_adapter_o2_xol.step", tmp_path / "a", RFQ_AUTO),
                          tmp_path / "ao", use_drex=False)
    assert all(d.process != "cots_purchased" for d in adapter.decisions), [d.process for d in adapter.decisions]
    screw = compile_rfq(_stage(CORPUS_DIR / "c196_FreeCAD_Screw_M6x16_ISO4762_8_8_A2K.step", tmp_path / "s", RFQ_AUTO),
                        tmp_path / "so", use_drex=False)
    assert all(d.process == "cots_purchased" for d in screw.decisions), [d.process for d in screw.decisions]


def test_lathe_never_passes_a_part_with_off_axis_holes(tmp_path: Path) -> None:
    # Ø50 x 10 disc, Ø10 centre bore, 4 x Ø4 axial holes on a 30 mm bolt circle. A 2-axis lathe makes the disc and
    # bore but not the bolt circle; volume completeness alone used to pass such programs at ~99%.
    disc = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 25.0, 10.0).Shape()
    part = BRepAlgoAPI_Cut(
        disc, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 12.0).Shape()
    ).Shape()
    for ang in (0.0, 90.0, 180.0, 270.0):
        x, y = 15.0 * math.cos(math.radians(ang)), 15.0 * math.sin(math.radians(ang))
        part = BRepAlgoAPI_Cut(
            part, BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, -1.0), gp_Dir(0.0, 0.0, 1.0)), 2.0, 12.0).Shape()
        ).Shape()
    step = _write_step(part, tmp_path / "bolt_circle_disc.step")

    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    dec = man.decisions[0]
    lathe_reports = [v for v in man.verifications if "LATHE" in (v.setup_id or "").upper()]
    assert not any(v.passed for v in lathe_reports)  # a lathe plan, if kept, must not pass
    if dec.is_machinable:
        assert dec.process == "3plus2_indexed_5axis", dec.process
        assert man.verifications and all(v.passed for v in man.verifications)
        nc = Path(next(s.nc_path for c in man.cam_results for s in c.setups if s.process == "3plus2_indexed_5axis"))
        assert verify_3plus2_program(nc, step, tolerance_mm=0.05, require_full_part=False).passed
        from out.audit_3plus2_benchmark.run_holdout_audit import _analyze_nc_per_plane_and_holes

        deep = _analyze_nc_per_plane_and_holes(nc, step)
        assert deep["holes_machined"] == deep["total_holes_in_step"] == 5


def test_sharp_cornered_thin_wall_tube_is_not_bent_sheet_metal(tmp_path: Path) -> None:
    # 20 x 20 x 20 square tube with 2 mm walls and sharp corners (like a hex wheel spacer): thin walls in two
    # orientations but no bend radius, so it cannot come off a press brake and must be machined instead.
    outer = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, -10.0, 0.0), 20.0, 20.0, 20.0).Shape()
    inner = BRepPrimAPI_MakeBox(gp_Pnt(-8.0, -8.0, -1.0), 16.0, 16.0, 22.0).Shape()
    step = _write_step(BRepAlgoAPI_Cut(outer, inner).Shape(), tmp_path / "square_tube.step")
    man = compile_rfq(_stage(step, tmp_path / "rfq", RFQ_AUTO), tmp_path / "out", use_drex=False)
    body = man.assembly.bodies[0]
    assert not (body.sheet_metal.is_sheet_metal and body.sheet_metal.bend_count >= 1), body.sheet_metal
    dec = man.decisions[0]
    assert dec.process != "unsupported_sheet_metal_bending" and dec.is_machinable, (dec.process, dec.dfm_reasons)
    assert man.verifications and all(v.passed for v in man.verifications)


@pytest.mark.skipif(not (CORPUS_DIR / "c184_FreeCAD_T8_antibacklash_nut.step").is_file(), reason="R5 corpus not present")
def test_coil_spring_is_bought_not_milled(tmp_path: Path) -> None:
    # A wound-wire spring was routed to 3+2 milling; never machine springs (and the oracle misjudges the helix).
    man = compile_rfq(_stage(CORPUS_DIR / "c184_FreeCAD_T8_antibacklash_nut.step", tmp_path / "rfq", RFQ_AUTO),
                      tmp_path / "out", use_drex=False)
    spring = next(d for d in man.decisions if d.body_name == "Spring")
    assert spring.process == "cots_purchased" and spring.is_cots, (spring.process, spring.policy_rules_triggered)
    assert not any(c.body_name == "Spring" and c.setups for c in man.cam_results)


def test_offline_material_follows_rfq_email_for_mild_steel(tmp_path: Path) -> None:
    # The offline Drex stub only knew 304/316/7075, so an RFQ for "1018 Mild Steel" was quoted as 6061 aluminium.
    from zerocam.models import RfqBundle
    from zerocam.pipeline import _build_offline_drex_decisions

    block = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 40.0, 30.0, 10.0).Shape()
    step = _write_step(block, tmp_path / "plate.step")
    asm = deduplicate_assembly_bodies(analyze_step_file(step, output_dir=tmp_path / "cad"))
    for text, want in (
        ("Material: 1018 Mild Steel | Finish: As-machined", "mild_steel_1018"),
        ("Material: 5052 aluminium sheet", "al_5052"),
        ("Material: 6061-T6 Aluminum", "al_6061"),
    ):
        rfq = RfqBundle(rfq_dir=str(tmp_path), rfq_name="x", raw_email_text=text)
        assert _build_offline_drex_decisions(asm, rfq)[0].inferred_material == want, text
