---
title: "CI runs a labelled fast test set; many tests need the live API, rs274 or out/ files"
author: Project-robin
date: 2026-11-30
branch: main
cost: { minutes: 46, tokens: 369994 }
id: l-6e1628e9
scope: repo
status: active
src: agent
touches:
  - README.md
  - ".github/workflows/ci.yml"
  - tests/conftest.py
  - tests/external_tool_tests.txt
  - tests/live_api_tests.txt
  - tests/local_fixture_tests.txt
  - out/audit_3plus2_benchmark/BENCHMARK_REPORT.md
  - out/audit_3plus2_benchmark/SOURCES.md
  - out/audit_3plus2_benchmark/internet_steps/freecad_gt2_pulley_20t.step
  - out/audit_3plus2_benchmark/internet_steps/freecad_hirth_joint.step
---

## Decided
- CI runs `pytest -m "not slow and not external_tools and not live_api and not local_fixtures"` (88 tests, ~2 min). Labels come from tests/conftest.py plus list files, so no test file was changed.
- The 3+2 benchmark helpers and openly licensed STEP files under out/audit_3plus2_benchmark are tracked (gitignore exceptions), because tests import them.

## Watch out
- 42 tests compile with live Drex inside their fixtures and fail without NACE_API_KEY; they are listed in tests/live_api_tests.txt, found by a no-key run.
- A local "CI simulation" with ~/.local/bin removed from PATH still passed six 3+2 tests that need LinuxCNC rs274; only the real GitHub run caught them. Trust the GitHub run.
- The Python job needs Node + pnpm and `pnpm install` in web/, because tests in test_quote_and_ui build the web app.
- Do not ship pythonocc_face_recognition.stp (no license) or the McMaster-Carr models.

In the code: tests/conftest.py, tests/*_tests.txt, .github/workflows/ci.yml, .gitignore, out/audit_3plus2_benchmark/SOURCES.md
