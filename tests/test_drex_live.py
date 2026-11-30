"""Gate 3 — Live Multimodal Drex Max v1.1 System One Evaluation & Vision Ablation Proof.

ZERO MOCKS: executes real HTTP POST /v1/systemone requests against Drex Max v1.1
using credentials loaded safely from .env.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zerocam.cad import analyze_step_file
from zerocam.config import DREX_MAX_IMAGE_WIDTH_PX, DREX_MAX_PAYLOAD_BYTES, DREX_MAX_STATE_TOKENS, get_nace_config
from zerocam.decision import DrexClient, build_drex_questions, build_part_state, evaluate_assembly_policy
from zerocam.models import DrexBodyDecision, PartPolicyDecision
from zerocam.rfq_parser import parse_rfq_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
BRUTAL_RFQ_DIR = REPO_ROOT / "fixtures" / "rfq_brutal_assembly"
SIMPLE_RFQ_DIR = REPO_ROOT / "fixtures" / "rfq_simple_bracket"
MANIFOLD_DRAWING = BRUTAL_RFQ_DIR / "drawing_manifold.png"


def _noul_prob(decision: DrexBodyDecision, qid: str) -> float:
    for q in decision.questions:
        if q.question_id == qid:
            assert q.probability is not None
            return float(q.probability)
    raise AssertionError(f"Missing noul question {qid!r} in DrexBodyDecision for {decision.body_name}")


@pytest.fixture(scope="module")
def live_drex_suite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Run real live Drex Max v1.1 calls once for the module and collect all results + total spend."""
    cfg = get_nace_config()
    assert cfg.has_api_key, "NACE_API_KEY must be set in .env for live Gate 3 Drex evaluation"

    client = DrexClient(config=cfg)
    assert client.endpoint_url.endswith("/v1/systemone")
    assert client.drex_config.model == "drex-max-v1.1"

    work_dir = tmp_path_factory.mktemp("drex_live")

    # 1. Brutal assembly: full CAD + messy email + drawing_manifold.png (4 bodies)
    brutal_rfq = parse_rfq_directory(BRUTAL_RFQ_DIR, rendered_dir=work_dir / "brutal_drawings")
    brutal_asm = analyze_step_file(
        BRUTAL_RFQ_DIR / "brutal_assembly.step",
        output_dir=work_dir / "brutal_cad",
    )
    brutal_decisions = client.evaluate_assembly(brutal_asm, brutal_rfq)
    brutal_policies = evaluate_assembly_policy(brutal_asm, brutal_decisions, brutal_rfq)

    # 2. Multimodal vision ablation: manifold_block WITHOUT drawing_manifold.png
    manifold_body = next(b for b in brutal_asm.bodies if b.name == "manifold_block")
    manifold_without_drawing = client.evaluate_body(
        manifold_body,
        brutal_rfq,
        assembly=brutal_asm,
        drawing_image_paths=[],
    )

    # 3. Clean simple_bracket RFQ baseline
    simple_rfq = parse_rfq_directory(SIMPLE_RFQ_DIR, rendered_dir=work_dir / "simple_drawings")
    simple_asm = analyze_step_file(
        SIMPLE_RFQ_DIR / "simple_bracket.step",
        output_dir=work_dir / "simple_cad",
    )
    simple_decisions = client.evaluate_assembly(simple_asm, simple_rfq)
    simple_policies = evaluate_assembly_policy(simple_asm, simple_decisions, simple_rfq)

    all_decisions = list(brutal_decisions) + [manifold_without_drawing] + list(simple_decisions)
    total_cost_usd = sum(d.total_cost_usd for d in all_decisions)

    return {
        "client": client,
        "brutal_rfq": brutal_rfq,
        "brutal_asm": brutal_asm,
        "brutal_decisions": {d.body_name: d for d in brutal_decisions},
        "brutal_policies": {p.body_name: p for p in brutal_policies},
        "manifold_without_drawing": manifold_without_drawing,
        "simple_decision": simple_decisions[0],
        "simple_policy": simple_policies[0],
        "all_decisions": all_decisions,
        "total_cost_usd": total_cost_usd,
    }


def test_brutal_assembly_live_process_classification(live_drex_suite: dict[str, object]) -> None:
    decisions: dict[str, DrexBodyDecision] = live_drex_suite["brutal_decisions"]  # type: ignore[assignment]
    policies: dict[str, PartPolicyDecision] = live_drex_suite["brutal_policies"]  # type: ignore[assignment]

    assert set(decisions.keys()) == {
        "manifold_block",
        "drive_shaft",
        "mounting_plate",
        "dfm_trap_housing",
    }

    # manifold_block -> 3-axis CNC milling
    manifold = decisions["manifold_block"]
    assert manifold.recommended_process == "cnc_3axis_mill"
    assert manifold.process_probabilities.get("cnc_3axis_mill", 0.0) >= 0.70

    # drive_shaft -> 2-axis lathe or mill-turn + SS304 material override from email body
    shaft = decisions["drive_shaft"]
    assert shaft.recommended_process in ("cnc_2axis_lathe", "cnc_mill_turn")
    assert policies["drive_shaft"].material_id == "SS304"

    # mounting_plate -> laser sheet metal + escalated due to ambiguous material/finish
    plate = decisions["mounting_plate"]
    assert plate.recommended_process == "laser_sheet_metal"
    assert policies["mounting_plate"].escalation_required is True

    # dfm_trap_housing -> unmachinable OR high human DFM escalation probability (>= 0.65)
    trap = decisions["dfm_trap_housing"]
    p_dfm_esc = _noul_prob(trap, "requires_human_dfm_escalation")
    assert (
        trap.recommended_process == "unmachinable_requires_5axis_or_edm"
        or p_dfm_esc >= 0.65
    )
    assert policies["dfm_trap_housing"].is_machinable is False
    assert policies["dfm_trap_housing"].process == "unmachinable_requires_5axis_or_edm"
    assert policies["dfm_trap_housing"].escalation_required is True


def test_multimodal_vision_ablation_proof(live_drex_suite: dict[str, object]) -> None:
    decisions: dict[str, DrexBodyDecision] = live_drex_suite["brutal_decisions"]  # type: ignore[assignment]
    policies: dict[str, PartPolicyDecision] = live_drex_suite["brutal_policies"]  # type: ignore[assignment]

    with_drawing = decisions["manifold_block"]
    without_drawing: DrexBodyDecision = live_drex_suite["manifold_without_drawing"]  # type: ignore[assignment]

    # Verify Image 2 was actually attached in the WITH run and omitted in the WITHOUT run
    assert with_drawing.image_1_cad_multiview_path is not None
    assert with_drawing.image_2_drawing_path is not None
    assert Path(with_drawing.image_2_drawing_path).name == MANIFOLD_DRAWING.name
    assert Path(with_drawing.image_2_drawing_path).is_file()
    assert without_drawing.image_1_cad_multiview_path is not None
    assert without_drawing.image_2_drawing_path is None

    # WITH drawing_manifold.png: image-only callouts must activate (>= 0.65)
    with_tight = _noul_prob(with_drawing, "has_image_tight_tolerance")
    with_thread = _noul_prob(with_drawing, "has_thread_or_tap_callout")
    with_ra = _noul_prob(with_drawing, "has_surface_roughness_callout")

    assert with_tight >= 0.65, f"Expected tight tolerance >= 0.65 with drawing, got {with_tight}"
    assert with_thread >= 0.65, f"Expected thread/tap callout >= 0.65 with drawing, got {with_thread}"
    assert with_ra >= 0.65, f"Expected Ra surface roughness >= 0.65 with drawing, got {with_ra}"

    # Verify policy layer injected drawing callouts into CAM modifiers
    manifold_policy = policies["manifold_block"]
    assert manifold_policy.tight_tolerance_active is True
    assert manifold_policy.tightest_tolerance_mm == pytest.approx(0.015)
    assert manifold_policy.thread_tap_active is True
    assert manifold_policy.surface_roughness_active is True
    assert manifold_policy.surface_finish_ra_um == pytest.approx(0.8)

    # WITHOUT drawing_manifold.png: probabilities must drop dramatically (drop >= 0.20 AND < 0.50)
    without_tight = _noul_prob(without_drawing, "has_image_tight_tolerance")
    without_thread = _noul_prob(without_drawing, "has_thread_or_tap_callout")
    without_ra = _noul_prob(without_drawing, "has_surface_roughness_callout")

    assert without_tight < 0.50 and (with_tight - without_tight) >= 0.20, (
        f"Tight tolerance did not ablate cleanly: with={with_tight}, without={without_tight}"
    )
    assert without_thread < 0.50 and (with_thread - without_thread) >= 0.20, (
        f"Thread/tap callout did not ablate cleanly: with={with_thread}, without={without_thread}"
    )
    assert without_ra < 0.50 and (with_ra - without_ra) >= 0.20, (
        f"Surface roughness did not ablate cleanly: with={with_ra}, without={without_ra}"
    )


def test_simple_bracket_clean_rfq_live(live_drex_suite: dict[str, object]) -> None:
    dec: DrexBodyDecision = live_drex_suite["simple_decision"]  # type: ignore[assignment]
    pol: PartPolicyDecision = live_drex_suite["simple_policy"]  # type: ignore[assignment]

    assert dec.recommended_process == "cnc_3axis_mill"
    assert pol.process == "cnc_3axis_mill"
    assert pol.material_id == "AL6061-T6"
    assert pol.finish == "anodize_clear"
    assert pol.is_machinable is True
    assert pol.escalation_required is False
    assert pol.tight_tolerance_active is False


def test_live_drex_telemetry_and_budget_guard(live_drex_suite: dict[str, object]) -> None:
    all_decisions: list[DrexBodyDecision] = live_drex_suite["all_decisions"]  # type: ignore[assignment]
    total_cost_usd: float = live_drex_suite["total_cost_usd"]  # type: ignore[assignment]

    assert len(all_decisions) == 6
    for dec in all_decisions:
        assert dec.total_tokens > 0
        assert dec.total_latency_ms > 0.0
        assert dec.total_cost_usd > 0.0
        assert len(dec.questions) > 0
        tel = dec.questions[0].telemetry
        assert tel is not None
        assert tel.model.startswith("drex-max-v1.")
        assert tel.status_code == 200
        assert tel.fallback_used is False
        assert tel.input_tokens > 0
        assert tel.evaluation_time_ms > 0.0
        assert tel.image_count >= 1
        assert 0 < tel.payload_bytes < DREX_MAX_PAYLOAD_BYTES

    assert 0.0 < total_cost_usd < 0.05, f"Total Gate 3 Drex API spend ${total_cost_usd:.6f} exceeded $0.05"


def test_drex_payload_and_schema_compliance(live_drex_suite: dict[str, object]) -> None:
    client: DrexClient = live_drex_suite["client"]  # type: ignore[assignment]
    brutal_asm = live_drex_suite["brutal_asm"]
    brutal_rfq = live_drex_suite["brutal_rfq"]

    for body in brutal_asm.bodies:
        state = build_part_state(body, brutal_rfq, assembly=brutal_asm)
        state_json = json.dumps(state)
        assert "base64," not in state_json
        assert "boundary_polygon_2d" not in state_json
        assert len(state_json) / 3.2 < DREX_MAX_STATE_TOKENS

        questions = build_drex_questions(body.name)
        for qid, qdef in questions.items():
            if qdef["type"] == "choice":
                for c_key, c_val in qdef["criteria"].items():
                    assert c_val is None or isinstance(c_val, str), (
                        f"Choice criteria {qid}.{c_key} must be plain str or None"
                    )

        images = [p for p in (body.multiview_png_path, str(MANIFOLD_DRAWING)) if p]
        payload, payload_bytes, img_count = client.prepare_payload(
            state=state,
            questions=questions,
            images=images,
        )
        assert payload["model"] == "drex-max-v1.1"
        assert img_count <= 8
        assert payload_bytes < DREX_MAX_PAYLOAD_BYTES
        assert DREX_MAX_IMAGE_WIDTH_PX == 1024
