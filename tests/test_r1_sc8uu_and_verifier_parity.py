"""Requirement R1 — `freecad_sc8uu_bearing_block` NC Generation, Lathe RS-274 & Verifier Parity Tests (F6–F8)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from zerocam.cad.analyzer import _load_xcaf_solids
from zerocam.cam.posts.ir import repost_gcode
from zerocam.models import CompileManifest, VerificationErrorCode
from zerocam.pipeline import compile_rfq
from zerocam.verify import verify_nc_program
from zerocam.verify.third_party_validator import validate_gcode_third_party
from zerocam.verify.verify_3plus2 import verify_3plus2_nc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval_3plus2"
FIX_DIR = EVAL_DIR / "fixtures"
ADV_DIR = EVAL_DIR / "adversarial_3plus2"
SC8UU_STEP = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps" / "freecad_sc8uu_bearing_block.step"
SG1_STEP = PROJECT_ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2" / "stepcode_sg1_c5.stp"

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402


def _stage_rfq(step_path: Path, work_dir: Path, rfq_text: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(step_path, work_dir / step_path.name)
    (work_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")
    return work_dir


def _run_rs274_raw(nc_path: Path, *, is_lathe: bool = False) -> subprocess.CompletedProcess[str]:
    rs274_bin = shutil.which("rs274")
    assert rs274_bin is not None, "rs274 binary must be available on PATH"
    text = nc_path.read_text(encoding="utf-8")
    tools: dict[int, float] = {}
    for m in re.finditer(r"\(TOOL:\s*T(\d+)\s+D([\d.]+)", text, re.IGNORECASE):
        tools[int(m.group(1))] = float(m.group(2))
    for tm in re.finditer(r"\bT(\d+)\b", text.upper()):
        tn = int(tm.group(1))
        if is_lathe and tn >= 100:
            tn = tn // 100
        if tn > 0:
            tools.setdefault(tn, 6.0)
    if not tools:
        tools[1] = 6.0

    tmp_dir = Path("/tmp") / f"zcam_test_rs274_{nc_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        ngc = tmp_dir / "prog.ngc"
        tbl = tmp_dir / "tool.tbl"
        canon = tmp_dir / "canon.out"
        cleaned = [ln for ln in text.splitlines() if ln.strip() and ln.strip() != "%"]
        ngc.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        tbl.write_text(
            "\n".join(f"T{tn} P{tn} Z0.0 D{dia:.4f} ;" for tn, dia in sorted(tools.items())) + "\n",
            encoding="utf-8",
        )
        return subprocess.run(
            [rs274_bin, "-t", str(tbl), "-n", "2", "-g", str(ngc), str(canon)],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def sc8uu_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, object]:
    """Compile sc8uu Mode A & B in fanuc/haas and export isolated solid STEPs once per module."""
    work = tmp_path_factory.mktemp("r1_sc8uu")
    _, solids, _ = _load_xcaf_solids(SC8UU_STEP)
    iso_steps: dict[int, Path] = {}
    for idx, (name, shp, _) in enumerate(solids):
        out_step = work / f"solid_{idx}_{name}.step"
        writer = STEPControl_Writer()
        writer.Transfer(shp, STEPControl_AsIs)
        status = writer.Write(str(out_step))
        assert status == 1, f"Failed writing isolated STEP for solid_index={idx}"
        iso_steps[idx] = out_step

    manifests: dict[tuple[str, str], CompileManifest] = {}
    for mode, rfq_text in (
        ("mode_a", f"RFQ: Machine {SC8UU_STEP.name} in AL6061-T6. Qty 2.\n"),
        ("mode_b", f"RFQ: Machine {SC8UU_STEP.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 2.\n"),
    ):
        for dialect in ("fanuc", "haas"):
            stage = _stage_rfq(SC8UU_STEP, work / f"{mode}_{dialect}_stage", rfq_text)
            manifests[(mode, dialect)] = compile_rfq(
                stage,
                output_dir=work / f"{mode}_{dialect}_out",
                use_drex=False,
                post_processor=dialect,
            )

    return {"iso_steps": iso_steps, "manifests": manifests}


def test_verify_3plus2_catches_post_g43_rapid_collision(tmp_path: Path) -> None:
    """F8: Removing twp_first_xy_pending & G43 skip catches post-G43 rapid crash and G43 plunge crash."""
    step_path = FIX_DIR / "angled_manifold_45deg.step"

    # 1) Post-G43 horizontal rapid crossing stock at Z=-2.0
    rapid_nc = tmp_path / "bypass_g43.nc"
    rapid_nc.write_text(
        "\n".join(
            [
                "%",
                "O9001 (POST G43 RAPID CRASH)",
                "G90 G21 G17 G40 G49 G80 G54",
                "(TOOL: T1 D8.0 FLUTES=3 STICKOUT=35.0 FLUTE_LENGTH=22.0)",
                "T01 M06",
                "S8000 M03",
                "G53 G00 Z0.0",
                "G68.2 X150.0 Y0.0 Z0.0 I0.0 J0.0 K0.0",
                "G53.1",
                "G00 G43 H01 Z-2.0",
                "G00 X-300.0 Y0.0",
                "G01 Z-3.0 F300.0",
                "G01 X-295.0 Y0.0 F500.0",
                "G00 Z50.0",
                "G69",
                "M05",
                "M30",
                "%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_rapid = verify_nc_program(
        rapid_nc,
        step_path,
        process="3plus2_indexed_5axis",
        run_independent_3d=False,
        run_third_party=False,
    )
    oracle_rapid = verify_3plus2_program(rapid_nc, step_path, tolerance_mm=0.025, require_full_part=False)
    rapid_codes = {iss.code for iss in rep_rapid.issues}
    oracle_rapid_codes = {iss.code for iss in oracle_rapid.issues}
    assert rep_rapid.passed is False
    assert oracle_rapid.passed is False
    assert VerificationErrorCode.RAPID_COLLISION in rapid_codes
    assert "RAPID_COLLISION" in oracle_rapid_codes

    # 2) Plunging G00 G43 H01 Z-50.0 below zmin - 2.0 (FIXTURE_COLLISION)
    plunge_nc = tmp_path / "plunge_g43.nc"
    plunge_nc.write_text(
        "\n".join(
            [
                "%",
                "O9002 (G43 PLUNGE FIXTURE CRASH)",
                "G90 G21 G17 G40 G49 G80 G54",
                "(TOOL: T1 D8.0 FLUTES=3 STICKOUT=35.0 FLUTE_LENGTH=22.0)",
                "T01 M06",
                "S8000 M03",
                "G53 G00 Z0.0",
                "G68.2 X150.0 Y0.0 Z0.0 I0.0 J0.0 K0.0",
                "G53.1",
                "G00 G43 H01 Z-50.0",
                "G01 Z-51.0 F300.0",
                "G00 Z50.0",
                "G69",
                "M05",
                "M30",
                "%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_plunge = verify_3plus2_nc(
        plunge_nc,
        step_path,
        run_independent_3d=False,
        run_third_party=False,
    )
    oracle_plunge = verify_3plus2_program(plunge_nc, step_path, tolerance_mm=0.025, require_full_part=False)
    assert rep_plunge.passed is False
    assert oracle_plunge.passed is False
    assert VerificationErrorCode.FIXTURE_COLLISION in {iss.code for iss in rep_plunge.issues}
    assert "FIXTURE_COLLISION" in {iss.code for iss in oracle_plunge.issues}


def test_verify_3plus2_fails_when_rs274_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """F8: Missing rs274 binary on PATH must fail with SYNTAX_ERROR (matching oracle)."""
    real_which = shutil.which

    def _fake_which(cmd: str, *args, **kwargs):
        if cmd == "rs274":
            return None
        return real_which(cmd, *args, **kwargs)

    monkeypatch.setattr("zerocam.verify.verify_3plus2.shutil.which", _fake_which)
    rep = verify_3plus2_nc(
        ADV_DIR / "reference_good_3plus2.nc",
        FIX_DIR / "angled_manifold_45deg.step",
        run_independent_3d=False,
        run_third_party=False,
    )
    assert rep.passed is False
    syntax_issues = [iss for iss in rep.issues if iss.code == VerificationErrorCode.SYNTAX_ERROR]
    assert syntax_issues, f"Expected SYNTAX_ERROR when rs274 missing, got {rep.issues}"
    assert "not found" in syntax_issues[0].message.lower()


def test_verify_3plus2_multisolid_full_vs_isolated_parity(sc8uu_artifacts: dict[str, object]) -> None:
    """F8: body=None uses full STEP (oracle parity); body=<BodyFeatures> isolates solid_index."""
    manifests = sc8uu_artifacts["manifests"]  # type: ignore[index]
    m_b: CompileManifest = manifests[("mode_b", "fanuc")]

    center_cam = next(c for c in m_b.cam_results if c.body_name == "Center")
    case_cam = next(c for c in m_b.cam_results if c.body_name == "Case")
    center_body = next(b for b in m_b.assembly.bodies if b.name == "Center")
    center_nc = Path(center_cam.setups[0].nc_path)
    case_nc = Path(case_cam.setups[0].nc_path)

    # Full-STEP body=None on Center must detect PART_GOUGE against nested Case, matching oracle
    rep_center_full = verify_3plus2_nc(center_nc, SC8UU_STEP, body=None, run_independent_3d=False)
    oracle_center_full = verify_3plus2_program(center_nc, SC8UU_STEP, tolerance_mm=0.025, require_full_part=False)
    assert rep_center_full.passed is False
    assert oracle_center_full.passed is False
    assert VerificationErrorCode.PART_GOUGE in {iss.code for iss in rep_center_full.issues}
    assert "PART_GOUGE" in {iss.code for iss in oracle_center_full.issues}

    # Full-STEP body=None on Case must PASS (no false FIXTURE_COLLISION against Center's zmin), matching oracle
    rep_case_full = verify_3plus2_nc(case_nc, SC8UU_STEP, body=None, run_independent_3d=False)
    oracle_case_full = verify_3plus2_program(case_nc, SC8UU_STEP, tolerance_mm=0.025, require_full_part=False)
    assert rep_case_full.passed is True, f"Case body=None failed: {rep_case_full.issues}"
    assert oracle_case_full.passed is True, f"Oracle Case full failed: {oracle_case_full.issues}"

    # Passing body=center_body isolates solid_index=0 and passes
    rep_center_iso = verify_3plus2_nc(center_nc, SC8UU_STEP, body=center_body, run_independent_3d=False)
    assert rep_center_iso.passed is True, f"Center isolated failed: {rep_center_iso.issues}"


def test_verify_3plus2_adversarial_and_tall_part_lz_parity(tmp_path: Path) -> None:
    """F8: 8/8 adversarial crash files rejected, reference_good passes, and lz=50.0 works on tall parts."""
    expected = json.loads((ADV_DIR / "expected_failures.json").read_text(encoding="utf-8"))
    for fname, spec in sorted(expected.items()):
        rep = verify_3plus2_nc(
            ADV_DIR / fname,
            FIX_DIR / spec["step"],
            run_independent_3d=False,
            run_third_party=False,
        )
        codes = {iss.code.value for iss in rep.issues}
        assert rep.passed is False, f"{fname} unexpectedly passed"
        assert spec["expected_code"] in codes, f"{fname}: expected {spec['expected_code']}, got {codes}"

    ref_rep = verify_3plus2_nc(
        ADV_DIR / "reference_good_3plus2.nc",
        FIX_DIR / "angled_manifold_45deg.step",
        run_independent_3d=True,
    )
    assert ref_rep.passed is True, f"reference_good_3plus2.nc failed: {ref_rep.issues}"

    # Tall part stepcode_sg1_c5 (zmax ~ 84mm > 50mm) must not false-crash under lz=50.0
    stage = _stage_rfq(
        SG1_STEP,
        tmp_path / "sg1_stage",
        f"RFQ: Machine {SG1_STEP.name} in AL6061-T6 using 3+2 indexed 5-axis. Qty 1.\n",
    )
    m_sg1 = compile_rfq(stage, output_dir=tmp_path / "sg1_out", use_drex=False, post_processor="fanuc")
    assert m_sg1.status == "completed", m_sg1.errors
    sg1_nc = Path(m_sg1.cam_results[0].setups[0].nc_path)
    sg1_body = m_sg1.assembly.bodies[0]
    assert sg1_body.bbox.z_max > 50.0
    rep_sg1 = verify_3plus2_nc(sg1_nc, SG1_STEP, body=sg1_body, run_independent_3d=False)
    oracle_sg1 = verify_3plus2_program(sg1_nc, SG1_STEP, tolerance_mm=0.025, require_full_part=False)
    assert rep_sg1.passed is True, f"stepcode_sg1_c5 failed verify_3plus2_nc: {rep_sg1.issues}"
    assert oracle_sg1.passed is True, f"stepcode_sg1_c5 failed oracle: {oracle_sg1.issues}"


def test_lathe_g83_passes_rs274_and_verifier_catches_rs274_syntax_error(
    sc8uu_artifacts: dict[str, object],
    tmp_path: Path,
) -> None:
    """F6: Lathe NCs pass rs274 (no G83 in G18 without Y), and verifiers reject raw G18+G83."""
    manifests = sc8uu_artifacts["manifests"]  # type: ignore[index]

    for dialect in ("fanuc", "haas"):
        m_a: CompileManifest = manifests[("mode_a", dialect)]
        lathe_ncs = [
            Path(sp.nc_path)
            for cam in m_a.cam_results
            for sp in cam.setups
            if sp.process == "2_axis_lathe"
        ]
        assert len(lathe_ncs) == 2, f"Expected 2 lathe NCs in Mode A [{dialect}], got {lathe_ncs}"
        for nc in lathe_ncs:
            txt = nc.read_text(encoding="utf-8")
            assert "G83" not in txt, f"{nc.name} [{dialect}] still emits G83 in G18"
            proc = _run_rs274_raw(nc, is_lathe=True)
            assert proc.returncode == 0 and "error" not in proc.stderr.lower(), (
                f"rs274 rejected {nc.name} [{dialect}]: {proc.stderr}"
            )
            tp = validate_gcode_third_party(nc, process="2_axis_lathe")
            assert tp["passed"] is True, f"third_party failed {nc.name} [{dialect}]: {tp['issues']}"
            rep = verify_nc_program(
                nc,
                SC8UU_STEP,
                process="2_axis_lathe",
                body=next(b for b in m_a.assembly.bodies if nc.name.startswith(b.name)),
            )
            assert rep.passed is True, f"verify_nc_program failed {nc.name} [{dialect}]: {rep.issues}"

    # Verify repost_gcode hardens G18 + G83/G81 across fanuc, haas, grbl without F600 in G95
    raw_g83 = "\n".join(
        [
            "%",
            "O2001 (SYNTHETIC LATHE BORE)",
            "G18 G21 G90 G95",
            "G54",
            "(TOOL: T13 D8.0 8mm Drill)",
            "T13 M06",
            "S1200 M03",
            "M08",
            "G00 X0.000 Z3.000",
            "G83 X0.000 Z-15.000 R3.000 Q4.000 F0.120",
            "G80",
            "G00 X30.000 Z50.000",
            "M09",
            "M05",
            "M30",
            "%",
        ]
    )
    for dialect in ("fanuc", "haas", "grbl"):
        reposted = repost_gcode(raw_g83, dialect=dialect, program_number=2001, wcs="G54", is_lathe=True)
        assert "G83" not in reposted, f"repost_gcode({dialect}, is_lathe=True) still emitted G83"
        assert "F600.000" not in reposted, f"repost_gcode({dialect}, is_lathe=True) emitted F600.000 in G95"
        nc_re = tmp_path / f"repost_{dialect}.nc"
        nc_re.write_text(reposted, encoding="utf-8")
        proc = _run_rs274_raw(nc_re, is_lathe=True)
        assert proc.returncode == 0 and "error" not in proc.stderr.lower(), (
            f"rs274 rejected reposted {dialect}: {proc.stderr}"
        )

    # Negative test: deliberately invalid G18 + G83 without Y must be caught by both validators
    bad_lathe_nc = tmp_path / "bad_g18_g83.nc"
    bad_lathe_nc.write_text(
        "\n".join(
            [
                "%",
                "O2099 (BAD G18 G83)",
                "G18 G21 G90 G95",
                "G54",
                "(TOOL: T13 D8.0 8mm Drill)",
                "T13 M06",
                "S1200 M03",
                "M08",
                "G00 X0.000 Z3.000",
                "G83 X0.000 Z-20.000 R3.000 Q5.000 F0.120",
                "G80",
                "G00 X30.000 Z50.000",
                "M09",
                "M05",
                "M30",
                "%",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tp_bad = validate_gcode_third_party(bad_lathe_nc, process="2_axis_lathe")
    assert tp_bad["passed"] is False
    assert any(iss["category"] == "rs274_syntax_error" for iss in tp_bad["issues"])

    center_body = next(b for b in manifests[("mode_a", "fanuc")].assembly.bodies if b.name == "Center")
    rep_bad = verify_nc_program(bad_lathe_nc, SC8UU_STEP, process="2_axis_lathe", body=center_body)
    assert rep_bad.passed is False
    assert VerificationErrorCode.SYNTAX_ERROR in {iss.code for iss in rep_bad.issues}


@pytest.mark.parametrize("dialect", ["fanuc", "haas"])
def test_sc8uu_mode_a_and_mode_b_oracle_parity(
    dialect: str,
    sc8uu_artifacts: dict[str, object],
) -> None:
    """F7: sc8uu passes Mode A (rs274 + third_party) & Mode B (isolated oracle + CAMotics > 16.7%)."""
    iso_steps: dict[int, Path] = sc8uu_artifacts["iso_steps"]  # type: ignore[index]
    manifests: dict[tuple[str, str], CompileManifest] = sc8uu_artifacts["manifests"]  # type: ignore[index]

    m_a = manifests[("mode_a", dialect)]
    assert m_a.status == "completed", m_a.errors
    assert m_a.third_party_validation.get("passed") is True
    procs_a = {c.body_name: c.process for c in m_a.cam_results}
    assert procs_a == {"Center": "2_axis_lathe", "Metal": "2_axis_lathe", "Case": "3plus2_indexed_5axis"}
    for cam in m_a.cam_results:
        for sp in cam.setups:
            tp = validate_gcode_third_party(Path(sp.nc_path), process=sp.process)
            assert tp["passed"] is True, f"Mode A {dialect} {cam.body_name} failed: {tp['issues']}"

    m_b = manifests[("mode_b", dialect)]
    assert m_b.status == "completed", m_b.errors
    assert m_b.third_party_validation.get("passed") is True
    for cam in m_b.cam_results:
        assert cam.process == "3plus2_indexed_5axis"
        b = next(bd for bd in m_b.assembly.bodies if bd.name == cam.body_name)
        nc = Path(cam.setups[0].nc_path)

        rep = verify_3plus2_nc(nc, SC8UU_STEP, body=b, run_independent_3d=True)
        assert rep.passed is True, f"Mode B {dialect} {cam.body_name} verify_3plus2_nc failed: {rep.issues}"
        assert rep.independent_3d is not None and rep.independent_3d.camotics_used is True
        assert rep.target_completeness_pct > 16.7, (
            f"Mode B {dialect} {cam.body_name} CAMotics completeness {rep.target_completeness_pct}% <= 16.7%"
        )

        ores = verify_3plus2_program(
            nc,
            iso_steps[b.solid_index],
            tolerance_mm=0.025,
            require_full_part=False,
        )
        assert ores.rs274_ok is True, f"Oracle rs274 failed {cam.body_name} [{dialect}]: {ores.issues}"
        assert ores.camotics_planes_run >= 1
        assert ores.issues == [], f"Oracle issues for {cam.body_name} [{dialect}]: {ores.issues}"
        assert ores.passed is True
