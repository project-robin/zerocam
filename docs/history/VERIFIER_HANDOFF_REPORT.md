# Zero-CAM v1.0.1 — Verifier Handoff & Evidence Report

**Repository:** `/home/map/project-z/ev/ZER-CAM`  
**Single-Run Report Artifact:** [`ZEROCAM_EVALUATION_REPORT.html`](file:///home/map/project-z/ev/ZER-CAM/ZEROCAM_EVALUATION_REPORT.html) (generated `2026-11-26T18:19:53.151965+00:00`, indexed in [`out/v1_eval/report_data.json`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/report_data.json))  
**Live Reasoning Model Used:** `drex-max-v1.2` (`544` calls, `512` questions, `4,541,696` tokens, `$0.096135` total cost, `521.1 ms` avg / `895.8 ms` P95 latency across the evaluation report run)

---

## 1. Executive Verdict & Verification Scope

Zero-CAM v1.0.1 is a multi-body STEP/PDF/email manufacturing compiler that parses multi-body B-Rep geometry (OpenCASCADE XCAF), runs live multimodal Drex policy classification (`drex-max-v1.2`), emits CNC toolpaths (`fanuc`, `haas`, `grbl`) and laser DXFs, validates programs via dual independent checks (`voxel_sim` physics + `swept_brep_kdtree` 3D geometry + third-party `pygcode`), generates operator setup sheets (`html`/`json`) and AS9102-RevC FAI plans (`fai_plan.json`), computes DFM redesign savings and shop quotes (`quote.md`/`quote.json`), and serves an interactive React + Three.js Web Workbench.

- **Full Compiler & Gate Suite (`./scripts/run_full_eval.sh`):** Exited `0` with **`112 / 112` passed** in `496.16s` (`tests/test_cad_analysis.py` through `tests/test_qa_regressions.py` recorded in [`out/v1_eval/pytest_gates_1_11.xml`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/pytest_gates_1_11.xml)) plus **`1 / 1` passed** in Gate 12 ([`tests/test_v1_report_integrity.py`](file:///home/map/project-z/ev/ZER-CAM/tests/test_v1_report_integrity.py)) = **`113 / 113 PASS`** (zero failures, zero skips).
- **Web UI Redesign & Live Browser Verification:** After `./scripts/run_full_eval.sh`, the Web UI (`web/`) was redesigned following the `gemini-frontend-design` system (Swiss precision metrology light chrome + optical-bench 3D viewport), mobile HUD/scrubber overlaps and the stale pre-compile `drex-max-v1.1` tooltip string were fixed, and the following were re-run cleanly after the final Web UI edit:
  - `pnpm run build && pnpm exec tsc --noEmit` (`460ms`, 0 errors)
  - `tests/test_quote_and_ui.py` (**`19 passed`** in `19.59s`)
  - [`scripts/generate_evaluation_report.py`](file:///home/map/project-z/ev/ZER-CAM/scripts/generate_evaluation_report.py) (refreshed [`ZEROCAM_EVALUATION_REPORT.html`](file:///home/map/project-z/ev/ZER-CAM/ZEROCAM_EVALUATION_REPORT.html) & [`out/v1_eval/report_data.json`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/report_data.json))
  - Gate 12 [`tests/test_v1_report_integrity.py`](file:///home/map/project-z/ev/ZER-CAM/tests/test_v1_report_integrity.py) (**`1 passed`** in `0.02s`)
  - Interactive live browser QA via `browser` subagent on `http://127.0.0.1:8765` (desktop `1440x900` + mobile `390x844`).

---

## 2. Release Gates (1–12) Proof Table

Source: [`out/v1_eval/pytest_gates_1_11.xml`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/pytest_gates_1_11.xml) (`timestamp=2026-11-26T22:54:03+05:30`) and Gate 12 re-run (`task-1247`).

| Gate | Module | Scope | Passed / Total | Failed / Skipped | Duration |
| --- | --- | --- | --- | --- | --- |
| **Gate 1** | `tests/test_cad_analysis.py` | CAD B-Rep Analysis & MCS Transforms | **6 / 6** | 0 / 0 | 3.19 s |
| **Gate 2** | `tests/test_verifier_adversarial.py` | Adversarial Voxel & Physics Verifier | **21 / 21** | 0 / 0 | 1.67 s |
| **Gate 3** | `tests/test_drex_live.py` | Live Drex Multimodal Reasoning | **5 / 5** | 0 / 0 | 10.95 s |
| **Gate 4** | `tests/test_e2e_compile.py` | End-to-End RFQ Compilation & Repair | **22 / 22** | 0 / 0 | 38.06 s |
| **Gate 5** | `tests/test_quote_and_ui.py` | Bar Nesting, Binding Quotes & API/Web *(also re-run after final Web UI edit: 19/19)* | **19 / 19** | 0 / 0 | 17.36 s *(19.59 s post-UI)* |
| **Gate 6** | `tests/test_phase2_realworld.py` | Real-World 5-Part Gauntlet Benchmark | **9 / 9** | 0 / 0 | 139.65 s |
| **Gate 7** | `tests/test_phase2_physics_and_multimodal.py` | Physics Calibration, Plunge/Thread & Laser Setup | **7 / 7** | 0 / 0 | 51.05 s |
| **Gate 8** | `tests/test_phase2_third_party_gcode.py` | Multi-Post (Fanuc/Haas/GRBL) & `pygcode` Check | **9 / 9** | 0 / 0 | 57.12 s |
| **Gate 9** | `tests/test_v1_multiface_and_threads.py` | Multi-Face Indexing, 3D Threads, COTS & Waterline | **4 / 4** | 0 / 0 | 77.90 s |
| **Gate 10** | `tests/test_v1_independent_3d_verify.py` | Independent 3D Swept-BRep Verifier & Heatmap | **3 / 3** | 0 / 0 | 11.42 s |
| **Gate 11** | `tests/test_v1_docs_and_multipage_pdf.py` | Multi-Page PDF Matching, Setup/FAI & DFM Redesign | **2 / 2** | 0 / 0 | 20.70 s |
| **Regressions** | `tests/test_qa_regressions.py` | v1.0 QA Regressions Guard | **5 / 5** | 0 / 0 | 63.47 s |
| **Gate 12** | `tests/test_v1_report_integrity.py` | Single-Run HTML Report & Screenshot Integrity | **1 / 1** | 0 / 0 | 0.02 s |
| **TOTAL** | — | **All 12 Gates** | **113 / 113 PASS** | **0 / 0** | — |

---

## 3. Pillar-by-Pillar & v1.0.1 Engineering Proofs

### Pillar 1 — Machinist-Safe G-Code & Multi-Post Parity (`zerocam/cam/`)
1. **Explicit Spring-Pass Plunge Feed & Tangential Arc Lead-In (`manifold_block_OP10_TOP.nc`):**
   - `L0865: (OP: PROFILE SPRING PASS Z=0.00 -> Z=-25.00)`
   - `L0868: G01 Z-25.000 F557.2` (explicit `F557.2`, no inherited modal `F5000.0`)
   - `L0869: G03 X-46.000 Y0.000 I0.000 J3.600 F1592.1`
2. **Full-Depth Through-Hole Thread Milling (`T37`, `FLUTE_LENGTH=28.0`):**
   - `L1073: (TOOL: T37 D4.8 Z3 FLUTES=3 STICKOUT=34.0 FLUTE_LENGTH=28.0 4.8mm M6x1.0 Long-Reach Solid Carbide Thread Mill)`
   - `L1076: G00 G43 H37 Z25.000`
   - `L1082: G03 X-31.600 Y-22.000 Z-0.500 I-0.600 J0.000 F120.0` through `L1131: G03 X-30.400 Y-22.000 Z-25.000 I0.600 J0.000 F120.0` (`thread_min_z_mm = -25.0`).
3. **Three Post-Processor Dialects Parsed Cleanly with `pygcode` (`simple_bracket`):**
   - `fanuc`: `693` blocks — `O1001 (simple_bracket | OP10_TOP | AL6061-T6)`, ends `M30`, `third_party_passed: true`
   - `haas`: `692` blocks — `O01001 (simple_bracket | OP10_TOP | AL6061-T6)`, ends `M30`, `third_party_passed: true`
   - `grbl`: `828` blocks — `G90 G21 G17 G54`, ends `M30`, `third_party_passed: true`

### Pillar 2 — Multi-Face Indexing, 3D Threads, Fastener COTS & Micro-Slit Cycle Times
- **`rfq_brutal_assembly` (`v1_brutal_with`, `19.532 s` compile, `$685.20` quote):**
  - `manifold_block` (`cnc_3axis_mill`, `OP10_TOP`): `530.06s`, `99.98%`, `indep3d_max_gouge_mm=0.0`, `indep3d_p95_dev_mm=0.0361`, `$34.72` ea / `$347.20` total
  - `drive_shaft` (`cnc_2axis_lathe`, `SS304`, `OP10_LATHE`): `204.52s`, `99.90%`, `$28.31` ea / `$283.10` total
  - `mounting_plate` (`laser_sheet_metal`, `AL6061-T6`, `OP10_LASER`): `20.48s`, `100.00%`, `$5.49` ea / `$54.90` total
  - `dfm_trap_housing` (`unmachinable_requires_5axis_or_edm`): rejected (`$0.00`), outputs 2 redesign savings items (`-$101.75/unit` deep/narrow pocket `D:R=60:1`, `-$95.68/unit` internal undercut = `-$197.43/unit` combined).
- **Gauntlet Benchmarks (`out/v1_eval/report_data.json`):**
  - `rotated_l_bracket`: `493.36s`, `99.14%`, `indep3d_max_gouge_mm=0.0217`, `p95=0.7626mm`, `$347.80` (`PASS`)
  - `dual_setup_valve_body`: `OP10_TOP` + `OP20_BOTTOM`, `601.43s`, `94.07%`, `indep3d_max_gouge_mm=0.0`, `p95=0.0237mm`, `$430.00` (`PASS`)
  - `flanged_pump_shaft`: `OP10_LATHE`, `338.46s`, `99.97%`, `$412.10` (`PASS`)
  - `irregular_gusset_plate`: `OP10_LASER`, `25.48s`, `100.00%`, `$85.40` (`PASS`)
  - `trapped_5axis_impeller_hub`: rejected (`unmachinable_requires_5axis_or_edm`), 2 redesign savings items (`-$91.57/unit` undercuts, `-$78.38/unit` angled 45° ports).

### Pillar 3 — Independent 3D Geometric Verifier (`swept_brep_kdtree`)
- Across all machined 3D-verified parts in `external_unseen`: `independent_3d_max_gouge_mm = 0.0216mm`, `failed_count = 0`.
- Gate 10 (`tests/test_v1_independent_3d_verify.py`, `3 / 3 PASS`) confirms negative detection on injected gouges (`0.8mm`) and stripped pocket passes, plus deviation heatmap JSON output consumed by the Web UI (`6,708 pts` rendered on `manifold_block`).

### Pillar 4 — Multi-Page PDF Drawings, Setup Sheets, AS9102 FAI & Laser Pricing
- **`rfq_multipage_pdf` (`v1_multipage_pdf`, `12.999 s` compile, `$870.40` quote, `25` assembly FAI rows):**
  - `manifold_plate`: `matched_drawing_page=1`, `209.51s`, `100.0%`, `p95=0.0051mm`, `$18.56` ea / `$185.60` (`PASS`)
  - `precision_bearing_block`: `matched_drawing_page=2`, `672.44s`, `100.0%`, `p95=0.0432mm`, `$35.80` ea / `$358.00` (`PASS`)
  - `optical_mount_base`: `matched_drawing_page=3`, `finish=anodize_black`, `288.25s`, `100.0%`, `p95=0.0145mm`, `$32.68` ea / `$326.80` (`PASS`)
- Laser setup calibration (`config.py`: `LASER_SETUP_TIME_MIN = 10.0`): `freecad_l_bracket_5hole` quotes `$23.07` (`14.73s` cut time).

---

## 4. Complete `external_unseen` 10-STEP / 15-SKU Verification Table

Source: [`out/v1_eval/external_unseen/eval_external_summary.json`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/external_unseen/eval_external_summary.json) & [`out/v1_eval/report_data.json`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/report_data.json) (`use_drex: true`, `post_processor: "fanuc"`, `voxel_resolution_mm: 0.5`).

- **Totals:** `10` STEP files → `15` deduplicated body SKUs (**`8 / 8` machinable PASS**, `4` COTS SKUs, `3` DFM rejected SKUs, `5` multi-setup custom parts, `14 / 14` `.nc` `pygcode` PASS, `0` failures, `0` errors, `independent_3d_max_gouge_mm = 0.0216 mm`, `all_passed = true`).

| STEP File | Body | Qty | Process / Category | Setups (NC) | Cycle (s) | Comp (%) | Indep 3D P95 | Status | `pygcode` | Unit / Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP` | `5913K61` | 6 | `cots_purchased` (`cots_bearing_assembly`) | 0 NC | 0.0 | — | — | `COTS` | — | $18.50 / $18.50 |
| `6435K12_Clamping_Shaft_Collar.STEP` | `6435K12_1` | 1 | `cnc_3axis_mill` (`custom_machined`) | 2 NC | 271.48 | 97.72% | 0.2591 mm | `PASS` | `PASS` | $90.72 / $90.72 |
| `6435K12_Clamping_Shaft_Collar.STEP` | `6435K12_2` | 1 | `cots_purchased` (`cots_fastener_or_pin`) | 0 NC | 0.0 | — | — | `COTS` | — | $0.45 / $0.45 |
| `freecad_2020_corner_bracket.step` | `Corner` | 1 | `unmachinable_requires_5axis_or_edm` | 0 NC | 0.0 | — | — | `DFM_REJECTED` | — | $0.00 *(1 redesign rec)* |
| `freecad_as1_mechanical_assembly.step` | `PLATE` | 1 | `cnc_3axis_mill` (`custom_machined`) | 1 NC | 258.45 | 100.0% | 0.0039 mm | `PASS` | `PASS` | $136.31 / $136.31 |
| `freecad_as1_mechanical_assembly.step` | `L-BRACKET` | 2 | `cnc_3axis_mill` (`custom_machined`) | 2 NC | 521.63 | 99.36% | 0.2655 mm | `PASS` | `PASS` | $110.25 / $220.50 |
| `freecad_as1_mechanical_assembly.step` | `BOLT` | 6 | `cots_purchased` (`cots_fastener_or_pin`) | 0 NC | 0.0 | — | — | `COTS` | — | $0.45 / $2.70 |
| `freecad_as1_mechanical_assembly.step` | `NUT` | 8 | `cots_purchased` (`cots_fastener_or_pin`) | 0 NC | 0.0 | — | — | `COTS` | — | $0.25 / $2.00 |
| `freecad_as1_mechanical_assembly.step` | `ROD` | 1 | `cnc_2axis_lathe` (`custom_machined`) | 1 NC | 61.25 | 99.65% | — | `PASS` | `PASS` | $50.31 / $50.31 |
| `freecad_l_bracket_5hole.step` | `Plate` | 1 | `laser_sheet_metal` (`custom_machined`) | 1 NC | 14.73 | 100.0% | — | `PASS` | `PASS` | $23.07 / $23.07 |
| `freecad_nema17_sheet_bracket.step` | `Nema-17_MountBracket` | 1 | `unsupported_sheet_metal_bending` | 0 NC | 0.0 | — | — | `DFM_REJECTED` | — | $0.00 *(1 redesign rec)* |
| `freecad_schenkel_contoured_bracket.step` | `Schenkel` | 1 | `unmachinable_requires_5axis_or_edm` | 0 NC | 0.0 | — | — | `DFM_REJECTED` | — | $0.00 *(1 redesign rec)* |
| `freecad_sk08_shaft_support.step` | `SK08` | 1 | `cnc_3axis_mill` (`custom_machined`) | 3 NC | 283.27 | 93.94% | 0.541 mm | `PASS` | `PASS` | $130.71 / $130.71 |
| `freecad_t8_housing_block.step` | `Body` | 1 | `cnc_3axis_mill` (`custom_machined`) | 2 NC | 152.45 | 99.43% | 0.1488 mm | `PASS` | `PASS` | $98.67 / $98.67 |
| `occt_screw_stepped_shaft.step` | `the product name` | 1 | `cnc_2axis_lathe` (`custom_machined`) | 2 NC | 57.09 | 99.85% | — | `PASS` | `PASS` | $77.23 / $77.23 |

---

## 5. Rebuilt Web UI (`gemini-frontend-design`) & Live Browser QA Proof

- **Design System & Build:** Upgraded [`web/index.html`](file:///home/map/project-z/ev/ZER-CAM/web/index.html), [`web/src/styles/workbench.css`](file:///home/map/project-z/ev/ZER-CAM/web/src/styles/workbench.css), [`TopBar.tsx`](file:///home/map/project-z/ev/ZER-CAM/web/src/components/TopBar.tsx), [`Viewport3D.tsx`](file:///home/map/project-z/ev/ZER-CAM/web/src/components/Viewport3D.tsx), [`VerifyTab.tsx`](file:///home/map/project-z/ev/ZER-CAM/web/src/components/VerifyTab.tsx), [`SetupSheetTab.tsx`](file:///home/map/project-z/ev/ZER-CAM/web/src/components/SetupSheetTab.tsx), and [`DrexTab.tsx`](file:///home/map/project-z/ev/ZER-CAM/web/src/components/DrexTab.tsx) using Swiss Precision Metrology light chrome (`#f2f4f7` / `#ffffff`, Blueprint Cobalt `#0f52ba`, `Space Grotesk` + `IBM Plex Mono`, 3-size body scale) over the `#10151d` 3D optical bench. `pnpm run build && pnpm exec tsc --noEmit` succeeded in `460ms`.
- **Visual Report Screenshots Inspected:**
  - Desktop Workbench (`rfq_brutal_assembly`): [`desktop_workbench.png`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/screenshots/desktop_workbench.png)
  - Desktop Deviation Heatmap + Verify SVG Physics Charts: [`desktop_verify_heatmap.png`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/screenshots/desktop_verify_heatmap.png)
  - Mobile Quote Stack (`390x844`): [`mobile_quote.png`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/screenshots/mobile_quote.png)
- **Live Browser E2E Checks (`http://127.0.0.1:8765`, host-verified origin):**
  - Pre-compile `api-health-badge` tooltip displays `API ok · Model: Drex Max (live auto-resolve)` (no stale `v1.1` string); post-compile tooltip switches to `drex-max-v1.2`.
  - Earlier full walkthrough tested: launch cards, `rfq_brutal_assembly` (`fanuc`, `$685.20`, all 4 bodies, tabs `1`–`5`, move scrubber, heatmap toggle), custom STEP file upload (`freecad_t8_housing_block.step` with `haas`, `2` setups `OP10_TOP`/`OP40_SIDE_NY`, downloaded `O01001` `.nc`), and `rfq_multipage_pdf` (`$870.40`, `3/3` page matches, `25` FAI rows).
  - Post-fix mobile re-verification (`390x844`, `Deviation Heatmap` ON, host-verified [`final_step_10.png`](file:///home/map/.gemini/antigravity/brain/8e0b1acc-d8f6-49ab-9aa5-0da9f9c90576/browser_evidence/3a217020-1cdb-4f5d-88f0-1df208479e2d/final_step_10.png)) confirmed `0` console errors, `0` failed requests, zero horizontal overflow (`384 <= 390`), `heatmapRect.bottom (307.89) <= legendRect.top (313.89)` (6px gap), `legendRect.right (304) <= trihedron.left (308)` (4px gap), and `scrubberRect.bottom (456.34) <= inspectorRect.top (456.34)` (zero overlap).
  - Stray server check: `pgrep -af 'zerocam [s]erve|[u]vicorn|[p]laywright' || echo ZERO_STRAY_PROCS` returned `ZERO_STRAY_PROCS`.

---

## 6. Honest Known Limitations & Non-Goals

1. **Intentionally Rejected Manufacturing Processes:** 5-axis/EDM geometries (`Corner` `D:R=32.0:1`, `Schenkel` internal undercuts, `dfm_trap_housing`, `trapped_5axis_impeller_hub`) and multi-bend formed sheet metal (`Nema-17_MountBracket`, `unsupported_sheet_metal_bending`) are intentionally blocked from G-code generation and routed to DFM rejection + redesign cost-savings output.
2. **Static Config Default vs. Runtime Live Model:** [`zerocam/config.py`](file:///home/map/project-z/ev/ZER-CAM/zerocam/config.py#L15) keeps `DREX_MODEL = "drex-max-v1.1"` as the config fallback because [`tests/test_drex_live.py`](file:///home/map/project-z/ev/ZER-CAM/tests/test_drex_live.py#L42) and [`tests/test_quote_and_ui.py`](file:///home/map/project-z/ev/ZER-CAM/tests/test_quote_and_ui.py#L266) explicitly assert that constant; live API responses auto-resolve `"drex-max-v1.2"`, which is recorded on all compiled manifests and UI telemetry.
3. **Timing Sequencing Note:** [`out/v1_eval/pytest_gates_1_11.xml`](file:///home/map/project-z/ev/ZER-CAM/out/v1_eval/pytest_gates_1_11.xml) (`112/112`) was produced immediately before the pure frontend Web UI redesign (`web/`). After the final Web UI edit, the TypeScript/Vite build (`460ms`), Gate 5 (`tests/test_quote_and_ui.py`: `19/19`), report generation (`generate_evaluation_report.py`), Gate 12 (`tests/test_v1_report_integrity.py`: `1/1`), and live browser verification all ran and passed. Earlier browser flow logs before the CSS fix had `ResizeObserver` loop notifications; post-fix desktop + mobile re-verification recorded `0` console errors.

---

## 7. Reproducible Verifier Commands

```bash
cd /home/map/project-z/ev/ZER-CAM

# 1. Verify existing XML + refreshed Gate 12 report integrity (fast, <1s)
.venv/bin/python -m pytest -v tests/test_v1_report_integrity.py

# 2. Verify Web UI build + backend/quote tests
(cd web && pnpm run build && pnpm exec tsc --noEmit) && .venv/bin/python -m pytest -v tests/test_quote_and_ui.py

# 3. Verify key v1.0 & QA regression gates (or run full ./scripts/run_full_eval.sh)
.venv/bin/python -m pytest -v tests/test_v1_multiface_and_threads.py tests/test_v1_independent_3d_verify.py tests/test_v1_docs_and_multipage_pdf.py tests/test_qa_regressions.py
```
