# Zero-CAM v1.0 Progress Tracker

Tracking the 6 v1.0 Pillars and 12 Mandatory Release Gates. All gates verified passing in a single fresh execution of `./scripts/run_full_eval.sh` (exit code 0).

## Pillars

| Pillar | Scope | Status | Verification |
| --- | --- | --- | --- |
| **Pillar 1** | Production G-Code & Multi-Posts (`fanuc`, `haas`, `grbl`, explicit plunge `F`, full-depth threading, `G03` arc lead-in/out, edge-break chamfers) | Done | Gates 7, 8 & QA Regressions (`manifold_block` `SPRING PASS` plunge `F557.2`, `T37 FLUTE_LENGTH=28.0` M6x1 THRU `Z-25.0`, all 3 posts `pygcode` PASS) |
| **Pillar 2** | 3D Threads, Multi-Face OP10–OP60 Indexing, COTS Hardware Filtering, Fastener Grouping, 3D Ball-Endmill Waterline Finishing | Done | Gate 9 (`SK08` 3 setups `283.27s` / `93.94%`, `6435K12_1` `271.48s` / `97.72%` + `6435K12_2` COTS, `5913K61` x6 1 SKU COTS, `as1` 5 deduplicated rows incl. `BOLT x6` / `NUT x8` COTS, `freecad_t8_housing_block` 2 setups `99.43%`) |
| **Pillar 3** | Independent 3D Geometric Verifier (`swept_brep_kdtree`) & Deviation Heatmap JSON | Done | Gate 10 + External Eval (`independent_3d_max_gouge_mm=0.0216mm` across `external_unseen`, catches injected `0.8mm` gouge & stripped pocket) |
| **Pillar 4** | Multi-Page PDF Drawings (`pdftoppm`), HTML/JSON Setup Sheets, AS9102-RevC FAI Plan, DFM Redesign Advisor & Process-Accurate Quoting | Done | Gate 11 + Gate 7 (`rfq_multipage_pdf` 3/3 page match, `setup_sheet.{html,json}`, `fai_plan.json`, `freecad_l_bracket_5hole` `$23.07` / `10.0` min laser setup) |
| **Pillar 5** | 10-Part Industrial Unseen Gauntlet + Multi-Page PDF Fixture (`fixtures/external_unseen/`, `fixtures/rfq_multipage_pdf/`) | Done | `eval-external`: 10/10 STEPs, 15 deduplicated SKUs (`8/8` machinable PASS, `4` COTS, `3` DFM rejected incl. `unsupported_sheet_metal_bending`, `14/14` `pygcode` PASS) |
| **Pillar 6** | Web Workbench v1.0 & Single-Run Programmatic Evaluation Report | Done | `tsc --noEmit && vite build` (`441ms`) + Playwright desktop/mobile screenshots + `ZEROCAM_EVALUATION_REPORT.html` (Gate 12 PASS) |

## Mandatory Gates (1–12)

| Gate | Suite / File | Status | Count |
| --- | --- | --- | --- |
| **Gate 1** | `tests/test_cad_analysis.py` | **PASS** | 6 / 6 |
| **Gate 2** | `tests/test_verifier_adversarial.py` | **PASS** | 21 / 21 |
| **Gate 3** | `tests/test_drex_live.py` | **PASS** | 5 / 5 |
| **Gate 4** | `tests/test_e2e_compile.py` | **PASS** | 22 / 22 |
| **Gate 5** | `tests/test_quote_and_ui.py` | **PASS** | 19 / 19 |
| **Gate 6** | `tests/test_phase2_realworld.py` | **PASS** | 9 / 9 |
| **Gate 7** | `tests/test_phase2_physics_and_multimodal.py` | **PASS** | 7 / 7 |
| **Gate 8** | `tests/test_phase2_third_party_gcode.py` | **PASS** | 9 / 9 |
| **Gate 9** | `tests/test_v1_multiface_and_threads.py` | **PASS** | 4 / 4 |
| **Gate 10** | `tests/test_v1_independent_3d_verify.py` | **PASS** | 3 / 3 |
| **Gate 11** | `tests/test_v1_docs_and_multipage_pdf.py` | **PASS** | 2 / 2 |
| **Regressions** | `tests/test_qa_regressions.py` | **PASS** | 5 / 5 |
| **Gate 12** | `tests/test_v1_report_integrity.py` | **PASS** | 1 / 1 |
| **Total** | `./scripts/run_full_eval.sh` | **PASS (exit 0)** | **113 / 113** |
