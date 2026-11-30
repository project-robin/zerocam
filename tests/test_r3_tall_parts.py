"""Requirement R3 — Tall-Part (> 70 mm) 3+2 Machining, Extended Stickout, Radial B=90° Clearing & Verifier Parity (F9–F10, M2-Carryover)."""

from __future__ import annotations

import re
import shutil
import sys
import time
from pathlib import Path

import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from zerocam.cad.analyzer import _load_xcaf_solids
from zerocam.cam.mill_3plus2 import (
    _compute_required_stickout,
    _discover_planes,
    _load_raw_step_context,
)
from zerocam.models import CompileManifest, VerificationErrorCode
from zerocam.pipeline import compile_rfq
from zerocam.verify.verify_3plus2 import verify_3plus2_nc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval_3plus2"
FIX_DIR = EVAL_DIR / "fixtures"
W2_DIR = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2"
SG1_STEP = W2_DIR / "stepcode_sg1_c5.stp"
T_PLATE_STEP = W2_DIR / "freecad_t_joining_plate.step"
AS1_STEP = PROJECT_ROOT / "fixtures" / "external_unseen" / "freecad_as1_mechanical_assembly.step"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402
from out.audit_3plus2_benchmark.run_wave2_benchmark import _true_camotics_completeness  # noqa: E402

TOOL_COMMENT_RE = re.compile(
    r"\(TOOL:\s*T(\d+)\s+D([\d.]+)(?:.*?FLUTES?=(\d+))?(?:.*?STICKOUT=([\d.]+))?(?:.*?FLUTE_LENGTH=([\d.]+))?",
    re.IGNORECASE,
)


def _stage_rfq(step_path: Path, work_dir: Path, rfq_text: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, work_dir / step_path.name)
    (work_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")
    return work_dir


def _parse_tool_comments(nc_text: str) -> dict[int, dict[str, float]]:
    parsed: dict[int, dict[str, float]] = {}
    for line in nc_text.splitlines():
        m = TOOL_COMMENT_RE.search(line)
        if m:
            tn = int(m.group(1))
            parsed[tn] = {
                "diameter_mm": float(m.group(2)),
                "flute_count": float(m.group(3)) if m.group(3) else 3.0,
                "stickout_mm": float(m.group(4)) if m.group(4) else 35.0,
                "flute_length_mm": float(m.group(5)) if m.group(5) else 22.0,
            }
    return parsed


def _build_tall_stepped_tower(out_step: Path) -> Path:
    """Build a synthetic 95 mm tall stepped tower (z=-95..0) with undercut neck and Ø16 mm through-bore."""
    base = BRepPrimAPI_MakeBox(gp_Pnt(-30.0, -30.0, -95.0), 60.0, 60.0, 20.0).Shape()
    neck = BRepPrimAPI_MakeBox(gp_Pnt(-16.0, -16.0, -75.0), 32.0, 32.0, 55.0).Shape()
    flange = BRepPrimAPI_MakeBox(gp_Pnt(-25.0, -25.0, -20.0), 50.0, 50.0, 20.0).Shape()
    fused_1 = BRepAlgoAPI_Fuse(base, neck).Shape()
    fused_2 = BRepAlgoAPI_Fuse(fused_1, flange).Shape()
    bore_ax = gp_Ax2(gp_Pnt(0.0, 0.0, -96.0), gp_Dir(0.0, 0.0, 1.0))
    bore = BRepPrimAPI_MakeCylinder(bore_ax, 8.0, 97.0).Shape()
    part = BRepAlgoAPI_Cut(fused_2, bore).Shape()

    writer = STEPControl_Writer()
    writer.Transfer(part, STEPControl_AsIs)
    status = writer.Write(str(out_step))
    assert status == 1, f"Failed writing synthetic tall tower STEP to {out_step}"
    return out_step


@pytest.fixture(scope="module")
def sg1_compiled(tmp_path_factory: pytest.TempPathFactory) -> dict[str, CompileManifest]:
    """Compile `stepcode_sg1_c5.stp` once under Mode B in both `fanuc` and `haas`."""
    work = tmp_path_factory.mktemp("r3_sg1")
    manifests: dict[str, CompileManifest] = {}
    rfq = f"RFQ: Machine {SG1_STEP.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n"
    for dialect in ("fanuc", "haas"):
        stage = _stage_rfq(SG1_STEP, work / f"{dialect}_stage", rfq)
        manifests[dialect] = compile_rfq(
            stage,
            output_dir=work / f"{dialect}_out",
            use_drex=False,
            post_processor=dialect,
        )
    return manifests


def test_f9_sg1_extended_stickout_and_tool_comment_parity(sg1_compiled: dict[str, CompileManifest]) -> None:
    """F9: Tall parts (> 70 mm) lift the 70 mm cap, keep exact (TOOL: ...) parity, and reach deep +Z cuts."""
    for dialect in ("fanuc", "haas"):
        manifest = sg1_compiled[dialect]
        assert manifest.status == "completed"
        setup = manifest.cam_results[0].setups[0]
        nc_text = Path(setup.nc_path).read_text(encoding="utf-8")
        comment_tools = _parse_tool_comments(nc_text)
        assert comment_tools, f"No (TOOL: ...) comments found in {dialect} NC"

        tools_by_num = {t.tool_number: t for t in setup.tools_used}
        assert set(comment_tools.keys()) == set(tools_by_num.keys())

        # Every emitted (TOOL: ...) comment must match SetupProgram.tools_used and every Txx M06
        for tnum, cinfo in comment_tools.items():
            tspec = tools_by_num[tnum]
            assert abs(cinfo["diameter_mm"] - tspec.diameter_mm) <= 0.1
            assert abs(cinfo["stickout_mm"] - tspec.stickout_mm) <= 0.1
            assert abs(cinfo["flute_length_mm"] - tspec.flute_length_mm) <= 0.1
        for m in re.finditer(r"\bT(\d+)\s+M06\b", nc_text):
            assert int(m.group(1)) in comment_tools

        assert any(t.stickout_mm > 70.0 and t.flute_length_mm > 60.0 for t in setup.tools_used)

        # Verify +Z cuts reach well below the old ~15 mm holder collision barrier
        plus_z_section = nc_text.split("(PLANE P2_")[0]
        g01_zs = [
            float(zm.group(1))
            for ln in plus_z_section.splitlines()
            if ln.strip().startswith("G01")
            for zm in [re.search(r"\bZ(-?[\d.]+)", ln)]
            if zm is not None
        ]
        assert g01_zs and min(g01_zs) < 15.0, f"{dialect} +Z cuts did not penetrate below 15 mm: {min(g01_zs) if g01_zs else None}"

    # Direct unit verification of _compute_required_stickout
    sg1_ctx = _load_raw_step_context(SG1_STEP, solid_index=0)
    sg1_planes = _discover_planes(sg1_ctx)
    assert _compute_required_stickout(sg1_ctx, sg1_planes[0], sg1_ctx.bounds[2], max_cap_mm=260.0) > 70.0
    assert _compute_required_stickout(sg1_ctx, sg1_planes[0], sg1_ctx.bounds[2]) <= 70.0

    am_ctx = _load_raw_step_context(FIX_DIR / "angled_manifold_45deg.step", solid_index=0)
    am_planes = _discover_planes(am_ctx)
    assert _compute_required_stickout(am_ctx, am_planes[0], am_ctx.bounds[2], max_cap_mm=260.0) <= 70.0


def test_f10_sg1_radial_b90_and_oracle_completeness_above_baseline(sg1_compiled: dict[str, CompileManifest]) -> None:
    """F10: `stepcode_sg1_c5` discovers radial B=90° planes, passes oracle (fanuc & haas), and beats 29.0% baseline."""
    for dialect in ("fanuc", "haas"):
        manifest = sg1_compiled[dialect]
        assert manifest.status == "completed"
        cam_res = manifest.cam_results[0]
        body_feat = manifest.assembly.bodies[0]
        assert cam_res.process == "3plus2_indexed_5axis"

        setup = cam_res.setups[0]
        assert setup.clamping_count == 1
        assert all(-35.0 <= float(p["b_deg"]) <= 120.0 for p in setup.indexed_planes)

        radial_planes = [p for p in setup.indexed_planes if abs(float(p["b_deg"]) - 90.0) <= 1.0]
        assert len(radial_planes) >= 4, f"Expected radial B=90° planes, got {setup.indexed_planes}"

        nc_path = Path(setup.nc_path)
        nc_text = nc_path.read_text(encoding="utf-8")
        if dialect == "fanuc":
            assert "G68.2" in nc_text and "G53.1" in nc_text and "G69" in nc_text
        else:
            assert "G254" in nc_text and "G255" in nc_text

        rep = verify_3plus2_nc(nc_path, SG1_STEP, body=body_feat, run_independent_3d=True)
        assert rep.passed is True, f"Internal verifier failed ({dialect}): {rep.issues}"
        assert rep.issues == []
        assert rep.independent_3d is not None and rep.independent_3d.camotics_used is True

        oracle = verify_3plus2_program(nc_path, SG1_STEP, tolerance_mm=0.05, require_full_part=False)
        assert oracle.passed is True, f"Oracle failed ({dialect}): {oracle.issues}"
        assert oracle.rs274_ok is True
        assert oracle.camotics_planes_run >= 2
        assert oracle.issues == []

        cam = _true_camotics_completeness(nc_path, SG1_STEP)
        assert cam["comp_1mm_pct"] > 29.0, f"Expected > 29.0% completeness, got {cam}"
        assert cam["p95_mm"] is not None and cam["p95_mm"] < 18.78


def test_f9_f10_synthetic_tall_stepped_tower_passes_oracle(tmp_path: Path) -> None:
    """F9+F10: Synthetic 95 mm tall stepped tower with undercut neck passes verifier & oracle in both dialects."""
    tower_step = _build_tall_stepped_tower(tmp_path / "tall_stepped_tower.step")

    for dialect in ("fanuc", "haas"):
        rfq = f"RFQ: Machine {tower_step.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n"
        stage = _stage_rfq(tower_step, tmp_path / f"{dialect}_stage", rfq)
        manifest = compile_rfq(
            stage,
            output_dir=tmp_path / f"{dialect}_out",
            use_drex=False,
            post_processor=dialect,
        )
        assert manifest.status == "completed"
        cam_res = manifest.cam_results[0]
        body_feat = manifest.assembly.bodies[0]
        setup = cam_res.setups[0]
        assert setup.clamping_count == 1
        assert any(t.stickout_mm > 70.0 for t in setup.tools_used)
        assert any(abs(float(p["b_deg"]) - 90.0) <= 1.0 for p in setup.indexed_planes)

        nc_path = Path(setup.nc_path)
        rep = verify_3plus2_nc(nc_path, tower_step, body=body_feat, run_independent_3d=True)
        assert rep.passed is True, f"Verifier failed ({dialect}): {rep.issues}"

        oracle = verify_3plus2_program(nc_path, tower_step, tolerance_mm=0.025, require_full_part=False)
        assert oracle.passed is True, f"Oracle failed ({dialect}): {oracle.issues}"

        cam = _true_camotics_completeness(nc_path, tower_step)
        assert cam["comp_1mm_pct"] > 50.0, f"Expected > 50% completeness on tower, got {cam}"


def test_f9_verifier_rejects_mismatched_short_stickout_on_tall_cut(
    sg1_compiled: dict[str, CompileManifest],
    tmp_path: Path,
) -> None:
    """F9 negative parity: Rewriting (TOOL: ... STICKOUT=...) to 40.0 mm triggers HOLDER_COLLISION in both verifiers."""
    setup = sg1_compiled["fanuc"].cam_results[0].setups[0]
    body_feat = sg1_compiled["fanuc"].assembly.bodies[0]
    orig_nc = Path(setup.nc_path).read_text(encoding="utf-8")
    tampered_nc = re.sub(r"STICKOUT=[\d.]+", "STICKOUT=40.0", orig_nc)
    assert tampered_nc != orig_nc

    bad_nc_path = tmp_path / "sg1_short_stickout.nc"
    bad_nc_path.write_text(tampered_nc, encoding="utf-8")

    rep = verify_3plus2_nc(bad_nc_path, SG1_STEP, body=body_feat, run_independent_3d=False)
    oracle = verify_3plus2_program(bad_nc_path, SG1_STEP, tolerance_mm=0.05, require_full_part=False)

    assert rep.passed is False
    assert oracle.passed is False
    assert VerificationErrorCode.HOLDER_COLLISION in {iss.code for iss in rep.issues}
    assert "HOLDER_COLLISION" in {iss.code for iss in oracle.issues}


def test_m2_carryover_elevated_zmin_as1_and_standalone_keepout(tmp_path: Path) -> None:
    """M2-Carryover: Multi-solid `as1` passes both dialects while single-solid & standalone enforce `zmin - 2.0`."""
    for dialect in ("fanuc", "haas"):
        rfq = f"RFQ: Machine {AS1_STEP.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n"
        stage = _stage_rfq(AS1_STEP, tmp_path / f"as1_{dialect}_stage", rfq)
        manifest = compile_rfq(
            stage,
            output_dir=tmp_path / f"as1_{dialect}_out",
            use_drex=False,
            post_processor=dialect,
        )
        assert manifest.status == "completed"
        cam_by_name = {c.body_name: c for c in manifest.cam_results}
        feat_by_name = {b.name: b for b in manifest.assembly.bodies}
        for name in ("PLATE", "L-BRACKET", "ROD"):
            assert name in cam_by_name and name in feat_by_name
            nc_path = Path(cam_by_name[name].setups[0].nc_path)
            rep = verify_3plus2_nc(nc_path, AS1_STEP, body=feat_by_name[name], run_independent_3d=False)
            assert rep.passed is True, f"as1 {name} ({dialect}) failed verify_3plus2_nc: {rep.issues}"

    # Export isolated elevated ROD (zmin=+55) as a single-solid STEP and confirm zmin - 2.0 parity
    _, solids, _ = _load_xcaf_solids(AS1_STEP)
    _, rod_shape = next((i, shp) for i, (nm, shp, _) in enumerate(solids) if nm == "ROD")
    iso_rod_step = tmp_path / "iso_rod.step"
    writer = STEPControl_Writer()
    writer.Transfer(rod_shape, STEPControl_AsIs)
    assert writer.Write(str(iso_rod_step)) == 1

    fanuc_stage = tmp_path / "as1_fanuc_stage"
    rod_manifest = compile_rfq(
        fanuc_stage,
        output_dir=tmp_path / "as1_fanuc_check",
        use_drex=False,
        post_processor="fanuc",
    )
    rod_cam = next(c for c in rod_manifest.cam_results if c.body_name == "ROD")
    rod_feat = next(b for b in rod_manifest.assembly.bodies if b.name == "ROD")
    real_rod_nc = Path(rod_cam.setups[0].nc_path)
    iso_body = rod_feat.model_copy(update={"solid_index": 0})

    # R4: the post homes Z in machine coordinates before the first tool, so the real program never
    # approaches the elevated ROD from the assumed start height and both checkers accept it.
    real_lines = real_rod_nc.read_text(encoding="utf-8").splitlines()
    first_tool = next(i for i, ln in enumerate(real_lines) if re.match(r"T\d+ M06", ln))
    assert any(re.match(r"G53 G00 Z0", ln) for ln in real_lines[:first_tool])
    assert verify_3plus2_program(real_rod_nc, iso_rod_step, tolerance_mm=0.025, require_full_part=False).passed is True
    assert verify_3plus2_nc(real_rod_nc, iso_rod_step, body=None, run_independent_3d=False).passed is True
    assert verify_3plus2_nc(real_rod_nc, iso_rod_step, body=iso_body, run_independent_3d=False).passed is True

    # Parity on the zmin - 2.0 keepout: the same program without its first-tool Z home starts from the
    # assumed Z=50, below the ROD (zmin=+55); oracle and verifier must both flag it.
    rod_nc = tmp_path / "rod_no_first_tool_home.nc"
    rod_nc.write_text(
        "\n".join(ln for i, ln in enumerate(real_lines) if not (i < first_tool and ln.startswith("G53"))) + "\n",
        encoding="utf-8",
    )

    # Standalone (body=None) and single-solid (solid_count==1) must match oracle's zmin - 2.0 check
    rep_standalone = verify_3plus2_nc(rod_nc, iso_rod_step, body=None, run_independent_3d=False)
    rep_single_solid = verify_3plus2_nc(rod_nc, iso_rod_step, body=iso_body, run_independent_3d=False)
    oracle_rod = verify_3plus2_program(rod_nc, iso_rod_step, tolerance_mm=0.025, require_full_part=False)

    assert oracle_rod.passed is False
    assert "FIXTURE_COLLISION" in {iss.code for iss in oracle_rod.issues}
    assert rep_standalone.passed is False
    assert VerificationErrorCode.FIXTURE_COLLISION in {iss.code for iss in rep_standalone.issues}
    assert rep_single_solid.passed is False
    assert VerificationErrorCode.FIXTURE_COLLISION in {iss.code for iss in rep_single_solid.issues}


def test_r3_non_regression_short_holdout_and_t_joining_plate(tmp_path: Path) -> None:
    """Non-regression: `dz <= 70 mm` holdout (`angled_manifold_45deg`) and Wave-2 `freecad_t_joining_plate` stay untouched."""
    am_step = FIX_DIR / "angled_manifold_45deg.step"
    am_stage = _stage_rfq(
        am_step,
        tmp_path / "am_stage",
        f"RFQ: Machine {am_step.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n",
    )
    am_manifest = compile_rfq(am_stage, output_dir=tmp_path / "am_out", use_drex=False, post_processor="fanuc")
    assert am_manifest.status == "completed"
    am_setup = am_manifest.cam_results[0].setups[0]
    assert [p["plane_id"] for p in am_setup.indexed_planes] == ["P1_+Z", "P2_B45_C0"]
    assert all(t.stickout_mm <= 70.0 for t in am_setup.tools_used)
    am_oracle = verify_3plus2_program(Path(am_setup.nc_path), am_step, tolerance_mm=0.025, require_full_part=False)
    assert am_oracle.passed is True, f"angled_manifold_45deg oracle failed: {am_oracle.issues}"

    tp_stage = _stage_rfq(
        T_PLATE_STEP,
        tmp_path / "tp_stage",
        f"RFQ: Machine {T_PLATE_STEP.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n",
    )
    t0 = time.perf_counter()
    tp_manifest = compile_rfq(tp_stage, output_dir=tmp_path / "tp_out", use_drex=False, post_processor="fanuc")
    elapsed = time.perf_counter() - t0
    assert tp_manifest.status == "completed"
    assert elapsed < 25.0, f"freecad_t_joining_plate took too long: {elapsed:.2f}s"
    tp_setup = tp_manifest.cam_results[0].setups[0]
    assert all(t.tool_number != 30 for t in tp_setup.tools_used)
    tp_oracle = verify_3plus2_program(Path(tp_setup.nc_path), T_PLATE_STEP, tolerance_mm=0.025, require_full_part=False)
    assert tp_oracle.passed is True, f"freecad_t_joining_plate oracle failed: {tp_oracle.issues}"
    tp_cam = _true_camotics_completeness(Path(tp_setup.nc_path), T_PLATE_STEP)
    assert tp_cam["comp_1mm_pct"] >= 95.0, f"Expected >= 95% on t_joining_plate, got {tp_cam}"
