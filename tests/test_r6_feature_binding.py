"""Per-feature binding of drawing callouts (tight tolerance, thread, Ra) to specific holes and faces.

Drex is replaced by a scripted client: these tests check the code around the model (candidates, checks,
fallbacks, CAM and verifier wiring), not the model. The live measurement is out/r6/live_binding.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from zerocam.cad import analyze_step_file
from zerocam.cam.mill_3axis import compile_3axis_mill
from zerocam.decision.feature_binding import (
    apply_feature_binding,
    bind_assembly_callouts,
    bind_body_callouts,
)
from zerocam.models import (
    AssemblyAnalysis,
    BodyFeatures,
    BoundingBox,
    CamResult,
    DrexBodyDecision,
    FeatureBinding,
    HoleFeature,
    PartPolicyDecision,
    PlanarFaceInfo,
    PocketFeature,
    SetupProgram,
)
from zerocam.verify.verifier import check_bound_callouts

REPO_ROOT = Path(__file__).resolve().parent.parent
VALVE_STEP = REPO_ROOT / "fixtures" / "rfq_realworld_gauntlet" / "dual_setup_valve_body.step"


class ScriptedDrex:
    """Answers hole Nouls from a {hole_index_1based: {prop: p}} table and Ra Choices from a list of picks."""

    def __init__(self, hole_p: dict[int, dict[str, float]] | None = None, ra_picks: list[tuple[str, float]] | None = None, fail: bool = False):
        self.hole_p = hole_p or {}
        self.ra_picks = list(ra_picks or [])
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def evaluate_raw(self, *, state: Any, questions: dict[str, dict[str, Any]], images: Any = None) -> tuple[dict[str, Any], None]:
        self.calls.append({"state": state, "questions": questions, "images": images})
        if self.fail:
            raise RuntimeError("drex down")
        answers: dict[str, Any] = {}
        for qid in questions:
            if qid == "ra_face":
                pick, p = self.ra_picks.pop(0) if self.ra_picks else ("none", 0.99)
                answers[qid] = {"choice": pick, "probabilities": {pick: p}, "confidence": p}
            else:
                hid, prop = qid.split("__")
                answers[qid] = {"noul": self.hole_p.get(int(hid[1:]), {}).get(prop, 0.02)}
        return {"answers": answers, "model": "scripted"}, None


def _plate(tmp_path: Path) -> BodyFeatures:
    """80x80x25 block: 4x Ø6.5 corner holes, Ø10 clearance, Ø6.0 dowel, one top pocket."""
    holes = [
        HoleFeature(hole_id=f"hole_{i + 1}", center=(x, y, -12.5), diameter_mm=d, depth_mm=25.0, is_through=True)
        for i, (x, y, d) in enumerate([(-28, -28, 6.5), (-28, 28, 6.5), (28, -28, 6.5), (28, 28, 6.5), (0, -20, 10.0), (0, 20, 6.0)])
    ]
    faces = [
        PlanarFaceInfo(face_index=1, normal=(0, 0, 1), center=(0, 0, 0), area_mm2=5000.0),
        PlanarFaceInfo(face_index=2, normal=(0, 0, -1), center=(0, 0, -25), area_mm2=6000.0),
        PlanarFaceInfo(face_index=3, normal=(1, 0, 0), center=(40, 0, -12.5), area_mm2=2000.0),
        PlanarFaceInfo(face_index=4, normal=(0, 0, 1), center=(0, 0, -6), area_mm2=900.0),
    ]
    pockets = [PocketFeature(pocket_id="pocket_1", center=(0, 0, -3), width_mm=30, length_mm=30, depth_mm=6, z_top=0, z_bottom=-6)]
    drawing = tmp_path / "drawing.png"
    drawing.write_bytes(b"\x89PNG\r\n\x1a\n")
    bb = BoundingBox(x_min=-40, y_min=-40, z_min=-25, x_max=40, y_max=40, z_max=0)
    return BodyFeatures(
        body_id="b1", name="plate", volume_mm3=1.0, surface_area_mm2=1.0, center_of_mass=(0, 0, -12.5),
        bbox=bb, mcs_bbox=bb, holes=holes, planar_faces=faces, pockets=pockets,
    )


def _decision(body: BodyFeatures, *, tight: bool = False, ra: bool = False, thread: str | None = None) -> PartPolicyDecision:
    drawing = None
    return PartPolicyDecision(
        body_id=body.body_id, body_name=body.name, process="cnc_3axis_mill",
        tight_tolerance_active=tight, tightest_tolerance_mm=0.010 if tight else None,
        surface_roughness_active=ra, surface_finish_ra_um=0.8 if ra else None,
        thread_tap_active=bool(thread), thread_callouts=[thread] if thread else [],
        drex_decision=DrexBodyDecision(body_id=body.body_id, body_name=body.name, image_2_drawing_path=drawing),
    )


@pytest.fixture()
def plate(tmp_path: Path) -> BodyFeatures:
    return _plate(tmp_path)


def _with_drawing(dec: PartPolicyDecision, tmp_path: Path) -> PartPolicyDecision:
    assert dec.drex_decision is not None
    dec.drex_decision.image_2_drawing_path = str(tmp_path / "drawing.png")
    return dec


def test_tight_tolerance_bound_to_the_dowel_only(plate: BodyFeatures, tmp_path: Path) -> None:
    """The heuristic would bore the Ø10 clearance hole and skip the Ø6 dowel; binding reaches only the dowel."""
    dec = _with_drawing(_decision(plate, tight=True), tmp_path)
    client = ScriptedDrex(hole_p={6: {"tight": 0.97}})
    fb = bind_body_callouts(client, plate, dec)
    assert fb is not None and fb.tight_hole_ids == ["hole_6"] and not fb.fallbacks
    apply_feature_binding(plate, dec, fb)
    assert plate.holes[5].tolerance_callout and "±0.010" in plate.holes[5].tolerance_callout
    assert all(h.tolerance_callout is None for h in plate.holes[:5])
    assert "DRAWING_CALLOUTS_BOUND_PER_FEATURE" in dec.policy_rules_triggered
    # one request carrying the drawing image and only the active property
    assert len(client.calls) == 1 and client.calls[0]["images"] == [str(tmp_path / "drawing.png")]
    assert all(q.endswith("__tight") for q in client.calls[0]["questions"])


def test_undecided_hole_answer_keeps_tolerance_part_level(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, tight=True), tmp_path)
    fb = bind_body_callouts(ScriptedDrex(hole_p={6: {"tight": 0.97}, 5: {"tight": 0.5}}), plate, dec)
    assert fb is not None and fb.tight_hole_ids is None
    assert any("not decisive" in f and "hole_5" in f for f in fb.fallbacks)


def test_no_hole_matched_keeps_tolerance_part_level(plate: BodyFeatures, tmp_path: Path) -> None:
    """A tight callout that fits no hole may sit on a step or wall: keep the part-level rule."""
    dec = _with_drawing(_decision(plate, tight=True), tmp_path)
    fb = bind_body_callouts(ScriptedDrex(), plate, dec)
    assert fb is not None and fb.tight_hole_ids is None and any("matched no hole" in f for f in fb.fallbacks)


def test_tapped_hole_must_fit_the_called_out_thread(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, thread="M8x1.25-6H"), tmp_path)
    # Ø10 hole cannot carry an M8 thread (tap drill 6.75, major 8.0): code rejects the answer
    fb = bind_body_callouts(ScriptedDrex(hole_p={5: {"tapped": 0.99}}), plate, dec)
    assert fb is not None and fb.tapped_hole_ids is None and any("tap-drill" in f for f in fb.fallbacks)
    # Ø6.5 holes do fit M8 (within 0.4 mm of the tap drill)
    fb2 = bind_body_callouts(ScriptedDrex(hole_p={i: {"tapped": 0.99} for i in (1, 2, 3, 4)}), plate, dec)
    assert fb2 is not None and fb2.tapped_hole_ids == ["hole_1", "hole_2", "hole_3", "hole_4"]
    apply_feature_binding(plate, dec, fb2)
    assert [h.thread_callout for h in plate.holes] == ["M8x1.25-6H"] * 4 + [None, None]


def test_tight_on_holes_that_may_be_threads_stays_part_level(plate: BodyFeatures, tmp_path: Path) -> None:
    """Brutal manifold case: 'BORE TOLERANCE ±0.015' with no leader, the only holes are the M6 taps.

    Drex put the tolerance on the tapped holes and was split on one of them being tapped. Boring a tapped hole
    would cut its thread away, so the tolerance must stay part-level and the holes must stay thread candidates.
    """
    dec = _with_drawing(_decision(plate, tight=True, thread="M8x1.25-6H"), tmp_path)
    hp = {i: {"tight": 0.92, "tapped": 0.85} for i in (1, 2, 3, 4)}
    hp[3]["tapped"] = 0.53
    fb = bind_body_callouts(ScriptedDrex(hole_p=hp), plate, dec)
    assert fb is not None and fb.tight_hole_ids is None and fb.tapped_hole_ids is None and not fb.any_bound
    assert any(f.startswith("tight:") and "may be tapped" in f for f in fb.fallbacks)
    apply_feature_binding(plate, dec, fb)
    assert all(h.tolerance_callout is None for h in plate.holes)  # the old thread rule still sees the holes


def test_ra_faces_found_by_shrinking_choice_loop(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, ra=True), tmp_path)
    # candidates by area: F1 bottom (6000), F2 top (5000), F3 side wall (2000), F4 pocket floor (900)
    client = ScriptedDrex(ra_picks=[("F2", 0.93), ("F4", 0.99), ("none", 0.99)])
    fb = bind_body_callouts(client, plate, dec)
    assert fb is not None and fb.ra_face_indices == [1, 4]
    assert fb.ra_top_face and not fb.ra_bottom_face and fb.ra_pocket_ids == ["pocket_1"]
    assert len(client.calls) == 3
    second = client.calls[1]["questions"]["ra_face"]
    assert "F2" not in second["criteria"] and "already" in second["instructions"]


def test_ra_on_face_without_finishing_operation_stays_part_level(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, ra=True), tmp_path)
    fb = bind_body_callouts(ScriptedDrex(ra_picks=[("F3", 0.95), ("none", 0.99)]), plate, dec)
    assert fb is not None and fb.ra_face_indices is None and any("no finishing operation" in f for f in fb.fallbacks)


def test_ra_low_confidence_choice_stays_part_level(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, ra=True), tmp_path)
    fb = bind_body_callouts(ScriptedDrex(ra_picks=[("F2", 0.41)]), plate, dec)
    assert fb is not None and fb.ra_face_indices is None and any("not decisive" in f for f in fb.fallbacks)


def test_no_drawing_or_offline_means_no_binding(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _decision(plate, tight=True)  # no drawing image
    client = ScriptedDrex(hole_p={6: {"tight": 0.97}})
    assert bind_body_callouts(client, plate, dec) is None and not client.calls


def test_failed_drex_call_leaves_part_level_and_says_so(plate: BodyFeatures, tmp_path: Path) -> None:
    dec = _with_drawing(_decision(plate, tight=True), tmp_path)
    asm = AssemblyAnalysis(step_path=str(tmp_path / "x.step"), bodies=[plate], body_count=1)
    bind_assembly_callouts(ScriptedDrex(fail=True), asm, [dec])
    assert dec.feature_binding is None and "FEATURE_BINDING_UNAVAILABLE" in dec.policy_rules_triggered


def _cam(mutations: list[dict[str, Any]]) -> CamResult:
    return CamResult(
        body_id="b1", body_name="plate", process="cnc_3axis_mill", material_id="AL6061-T6",
        setups=[SetupProgram(setup_id="OP10_TOP", cam_mutations=mutations)],
    )


def test_verifier_flags_each_bound_callout_that_was_not_machined(plate: BodyFeatures) -> None:
    dec = _decision(plate, tight=True, ra=True, thread="M8x1.25-6H")
    dec.feature_binding = FeatureBinding(
        tight_hole_ids=["hole_6"], tapped_hole_ids=["hole_1"], ra_face_indices=[1, 4], ra_top_face=True, ra_pocket_ids=["pocket_1"]
    )
    rec = {"rule": "per_feature_callouts", "precision_hole_ids": [], "tapped_hole_ids": ["hole_1"], "ra_top_skim": True, "ra_pocket_ids": []}
    issues = check_bound_callouts(_cam([rec]), dec)
    msgs = sorted(i.message for i in issues)
    assert len(issues) == 2 and all(i.severity == "error" for i in issues)
    assert any("hole_6" in m and "precision bored" in m for m in msgs) and any("pocket_1" in m for m in msgs)
    rec_ok = dict(rec, precision_hole_ids=["hole_6"], ra_pocket_ids=["pocket_1"])
    assert check_bound_callouts(_cam([rec_ok]), dec) == []
    # a CAM path that wrote no per-feature record (3+2) is reported as a warning, not silently passed
    warn = check_bound_callouts(_cam([]), dec)
    assert len(warn) == 1 and warn[0].severity == "warning"


# ---------------------------------------------------------------------------
# CAM: real valve body (two setups, M6 taps on top, Ø8 dowels and the O-ring recess on the bottom)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def valve_body() -> BodyFeatures:
    asm = analyze_step_file(VALVE_STEP)
    return asm.bodies[0]


def _valve_decision(body: BodyFeatures, fb: FeatureBinding | None) -> PartPolicyDecision:
    dec = PartPolicyDecision(
        body_id=body.body_id, body_name=body.name, process="cnc_3axis_mill",
        material_id="AL6061-T6", material_name="6061-T6 Aluminum", is_machinable=True,
        tight_tolerance_active=True, tightest_tolerance_mm=0.015,
        surface_roughness_active=True, surface_finish_ra_um=0.8,
        thread_tap_active=True, thread_callouts=["M6x1.0-6H"],
        setups=["OP10_TOP", "OP20_BOTTOM"],
    )
    if fb is not None:
        apply_feature_binding(body, dec, fb)
    return dec


def _records(setups: list[SetupProgram]) -> list[dict[str, Any]]:
    return [m for s in setups for m in s.cam_mutations if m.get("rule") == "per_feature_callouts"]


def test_valve_binding_finishes_only_the_named_features(valve_body: BodyFeatures, tmp_path: Path) -> None:
    body = valve_body.model_copy(deep=True)
    hole = {h.hole_id: h for h in body.holes}
    assert {hole[f"hole_{i}"].diameter_mm for i in (1, 2, 3, 4)} == {5.0} and hole["hole_5"].diameter_mm == 8.0
    assert {p.pocket_id for p in body.pockets} >= {"pocket_1", "pocket_2"}
    # what Drex answered live for this drawing (out/r6/live): taps on the 4 top holes, dowels H7 on the
    # two bottom Ø8 holes, Ra 0.8 on the O-ring recess floor only. Here only one dowel is bound, to show the
    # CAM follows the binding rather than its own diameter heuristic.
    fb = FeatureBinding(
        tapped_hole_ids=["hole_1", "hole_2", "hole_3", "hole_4"], tight_hole_ids=["hole_5"],
        ra_face_indices=[34], ra_pocket_ids=["pocket_2"],
    )
    dec = _valve_decision(body, fb)
    setups = compile_3axis_mill(body, dec, tmp_path / "bound")
    recs = _records(setups)
    assert len(recs) == len(setups) >= 2
    assert all(r["probability"] >= 0.65 for r in recs)  # weakest decisive answer behind the binding
    tapped = {h for r in recs for h in r["tapped_hole_ids"]}
    precision = {h for r in recs for h in r["precision_hole_ids"]}
    assert tapped == {"hole_1", "hole_2", "hole_3", "hole_4"}
    assert precision == {"hole_5"}, precision
    assert {p for r in recs for p in r["ra_pocket_ids"]} == {"pocket_2"}
    assert not any(r["ra_top_skim"] or r["ra_bottom_skim"] for r in recs)
    nc = "\n".join(Path(s.nc_path).read_text(encoding="utf-8") for s in setups)
    assert "TOP FACING FINISH SKIM Ra" not in nc
    assert re.search(r"POCKET FINISH FLOOR SKIM Ra 0\.8 pocket_2", nc)
    assert not re.search(r"POCKET FINISH FLOOR SKIM Ra 0\.8 pocket_1", nc)
    cam = CamResult(body_id=body.body_id, body_name=body.name, process=dec.process, material_id=dec.material_id, setups=setups)
    assert check_bound_callouts(cam, dec) == []


def test_valve_without_binding_keeps_part_level_behaviour(valve_body: BodyFeatures, tmp_path: Path) -> None:
    body = valve_body.model_copy(deep=True)
    dec = _valve_decision(body, None)
    setups = compile_3axis_mill(body, dec, tmp_path / "part_level")
    assert _records(setups) == []  # no binding: no per-feature record, nothing for the verifier to check
    nc = "\n".join(Path(s.nc_path).read_text(encoding="utf-8") for s in setups)
    assert "TOP FACING FINISH SKIM Ra" in nc  # Ra applied to the whole part, as before
