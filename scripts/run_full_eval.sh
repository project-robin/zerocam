#!/usr/bin/env bash
# Zero-CAM v1.0 Full Evaluation Suite
# Runs Gates 1-11 + regressions, builds Web UI, executes single-run HTML report
# generator (with live Drex & Playwright captures), and enforces Gate 12 integrity.
# Exit 0 <=> ALL 12 GATES PASSED.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "========================================"
echo "  Zero-CAM v1.0 Full Evaluation Suite"
echo "========================================"
echo ""

rm -rf out/v1_eval
mkdir -p out/v1_eval

# Gates 1-11 + QA Regressions
.venv/bin/python -m pytest -v \
    --junitxml=out/v1_eval/pytest_gates_1_11.xml \
    tests/test_cad_analysis.py \
    tests/test_verifier_adversarial.py \
    tests/test_drex_live.py \
    tests/test_e2e_compile.py \
    tests/test_quote_and_ui.py \
    tests/test_phase2_realworld.py \
    tests/test_phase2_physics_and_multimodal.py \
    tests/test_phase2_third_party_gcode.py \
    tests/test_v1_multiface_and_threads.py \
    tests/test_v1_independent_3d_verify.py \
    tests/test_v1_docs_and_multipage_pdf.py \
    tests/test_qa_regressions.py

echo ""
echo "========================================"
echo "  Verifying Web UI Production Build"
echo "========================================"
(cd web && pnpm run build && pnpm exec tsc --noEmit)

echo ""
echo "========================================"
echo "  Single-Run Evaluation Report + UI"
echo "========================================"
.venv/bin/python scripts/generate_evaluation_report.py \
    --out-dir out/v1_eval \
    --junit-xml out/v1_eval/pytest_gates_1_11.xml \
    --html-out ZEROCAM_EVALUATION_REPORT.html

echo ""
echo "========================================"
echo "  Gate 12: Report Integrity Verification"
echo "========================================"
.venv/bin/python -m pytest -v tests/test_v1_report_integrity.py

echo ""
echo "========================================"
echo "  ALL 12 GATES PASSED"
echo "========================================"
