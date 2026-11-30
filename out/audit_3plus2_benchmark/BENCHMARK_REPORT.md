# Independent 3+2 Indexed 5-Axis Audit & Internet Benchmark Report (v2 + Wave-2)

**Date:** 2026-11-27  
**Workspace:** `/home/map/project-z/ev/ZER-CAM`  
**Scope:** Independent verification of the builder agent's v2 fixes across (1) sealed `eval_3plus2/` holdouts, (2) Wave-1 anomaly forensics (`freecad_sc8uu_bearing_block`, `stepcode_dm1_id`), and (3) a **brand-new Wave-2 zero-shot benchmark of 7 unseen public internet STEP models**. No source files in `zerocam/`, `web/`, or `eval_3plus2/` were modified.

---

## 1. Executive Verdict

- **Holdout Suite (`eval_3plus2/`):** **100% pass on all 4 machinable parts + 1 negative control.** `valve_block_5sided` improved from **5/6 holes (2 planes)** → **6/6 holes across 3 active planes (`+Z`, `+X`, `-X`)**. All 15 tests in `tests/test_3plus2_indexed_5axis.py` pass (`230.99 s`), `SHA256SUMS` is `26/26 OK`, and `--oracle-self-test` passes (`8/8 + 1/1`).
- **Wave-1 (8 internet STEPs) v1 → v2:** Eliminated all `>120 s` timeouts (`pythonocc_face_recognition`: `>120 s` → `14.64 s`; `stepcode_dm1_id`: `>120 s` → `12.75 s`) and fixed explicit 3+2 overrides (`freecad_sc8uu_bearing_block` and `mikedh_base_interface` now route to 3+2 instead of lathe/laser). **However**, forensic testing on `freecad_sc8uu_bearing_block` proves it still fails `oracle_3plus2_verify.py` (`RS274_SYNTAX_ERROR` + `PART_GOUGE`, `16.7%` CAMotics completeness even against isolated `solid_index=0`), while Zero-CAM's internal verifier reported `PASS` (a false positive).
- **Wave-2 (7 brand-new unseen internet STEPs):** **6 / 6 machinable models passed** Mode B (Explicit 3+2, both Fanuc & Haas) with **0 crashes and 0 timeouts**, and **1 / 7** (`stepcode_io1_cm`) was properly DFM-rejected for an internal bearing-raceway undercut. True feedrate-preserved CAMotics completeness hit **97.7%–100.0%** on 4 models (`freecad_t_joining_plate`, `freecad_kp08_pillow_block`, `freecad_kfl08_flange_block`, `occt_linkrods`).
- **Remaining Gap:** **Mode A (Auto-routing without mentioning "3+2")** still missed 3+2 on `freecad_kp08_pillow_block` (`4` angled faces → `cnc_3axis_mill`), `freecad_kfl08_flange_block` (`4` angled faces → `cnc_3axis_mill`), and `freecad_t_joining_plate` (`2` angled faces → `laser_sheet_metal`), and `stepcode_sg1_c5` (`154 mm` tall) only achieved `29.0%` cut completeness due to the `70 mm` stickout cap.

---

## 2. v1 → v2 Delta (Holdouts & Wave-1)

| Item | v1 Result | v2 Result | Verdict |
| :--- | :--- | :--- | :--- |
| **`valve_block_5sided`** (holdout) | 2 planes, **5/6 holes**, `10.56 s` | **3 planes, 6/6 holes**, `14.81 s` | **Fixed** |
| **`compound_bracket`** (holdout) | `13.32 s` | **`8.20 s`** | **Faster** |
| **`mikedh_featuretype`** (Wave-1) | Mode A: `cnc_3axis_mill` (FAIL), Mode B: `95.3 s` | Mode A: **`3plus2_indexed_5axis` (PASS)**, Mode B: **`25.39 s`** (`oracle=True`) | **Fixed** |
| **`pythonocc_face_recognition`** (Wave-1) | Mode B: **TIMEOUT (`>120 s`)** | Mode B: **`14.64 s`, `oracle=True`, `4/4` holes** | **Fixed** |
| **`freecad_hirth_joint`** (Wave-1) | `50.31 s` | **`9.48 s`**, `oracle=True` | **Faster** |
| **`mikedh_base_interface`** (Wave-1) | Misrouted to `laser_sheet_metal` | Mode B: **`3plus2_indexed_5axis`, `oracle=True`, `9/9` holes**, `12.59 s` | **Fixed** |
| **`stepcode_dm1_id`** (Wave-1) | Mode B: **TIMEOUT (`>120 s`)** | Compiled 3 bodies (`l-bracket`, `bolt`, `nut`) in **`12.75 s`** | **Fixed** |
| **`freecad_sc8uu_bearing_block`** (Wave-1) | Misrouted to `cnc_2axis_lathe` | Mode B routed to 3+2 (`zc_ver=True`), **but fails `oracle(F)` even on isolated `solid_index=0`** (`RS274_SYNTAX_ERROR` + `PART_GOUGE`, `16.7%` CAMotics) | **Partial (Bug remains)** |

---

## 3. Wave-2 Truly Unseen Internet STEP Benchmark (7 Models)

All 7 models were downloaded fresh into `out/audit_3plus2_benchmark/internet_steps_wave2/` and evaluated against the **matching `solid_index`** with **feedrate-preserved CAMotics** (`<= 1.0 mm`).

| Model & Source | BBox (mm) · Solids · Holes · Angled | Mode A (Auto) | Mode B (Explicit 3+2 Fanuc / Haas) | Planes (Active) | Holes | `oracle(F)` | True CAMotics (`<=1 mm` / P95) | Runtime (s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`freecad_gantry_plate_20mm.step`** ([FreeCAD](https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Gantry_plate/Gantry_plate_20mm_v_slot.step)) | `65.5×65.5×3.0` · 2 · 31 · 0 | `laser_sheet_metal` (`PASS`) | **3+2** (`zc_ver=True`) | 1 / **1** | **31 / 31** | **PASS** | **81.7%** / `2.61 mm` | 6.58 s |
| **`freecad_kp08_pillow_block.step`** ([FreeCAD](https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/KP08/KP08.step)) | `15×55×28.5` · 35 · 12 · 4 | `cnc_3axis_mill` (`partial`) | **3+2** (`solid_7`, `zc_ver=True`) | 2 / **2** | **1 / 1** | **PASS** | **100.0%** / `0.08 mm` | 66.35 s |
| **`freecad_kfl08_flange_block.step`** ([FreeCAD](https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/KFL08/KFL08.step)) | `12.6×48×27` · 35 · 14 · 4 | `cnc_3axis_mill` (`PASS`) | **3+2** (`solid_7`, `zc_ver=True`) | 2 / **2** | **1 / 1** | **PASS** | **100.0%** / `0.08 mm` | 41.15 s |
| **`freecad_t_joining_plate.step`** ([FreeCAD](https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Joining_plate/T_shaped_5_holes-Plate.step)) | `55×4×60` · 1 · 5 · 2 | `laser_sheet_metal` (`PASS`) | **3+2** (`zc_ver=True`) | 5 / **5** | **5 / 5** | **PASS** | **97.7%** / `0.71 mm` | 7.59 s |
| **`stepcode_io1_cm.stp`** ([stepcode](https://raw.githubusercontent.com/stepcode/stepcode/develop/data/ap214e3/io1-cm-214.stp)) | `31×88×88` · 1 · 7 · 0 | `cots_purchased` (`PASS`) | **DFM Rejected** (`unmachinable_requires_5axis_or_edm`) | — | — | N/A | Internal raceway undercut | 0.97 s |
| **`stepcode_sg1_c5.stp`** ([stepcode](https://raw.githubusercontent.com/stepcode/stepcode/develop/data/ap214e3/sg1-c5-214.stp)) | `80×80×154` · 1 · 1 · 0 | `cnc_2axis_lathe` (`FAIL`) | **3+2** (`zc_ver=True`) | 1 / **1** | **1 / 1** | **PASS** | **29.0%** / `18.78 mm` | 14.44 s |
| **`occt_linkrods.step`** ([OCCT](https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/data/step/linkrods.step)) | `5.0×1.5×2.0` · 1 · 2 · 0 | `cnc_3axis_mill` (`FAIL`) | **3+2** (`zc_ver=True`) | 1 / **1** | **2 / 2** | **PASS** | **100.0%** / `0.30 mm` | 10.39 s |

---

## 4. Visual Evidence (Wave-2 + Holdouts + Live UI)

### Wave-2 Unseen Models: 3D Toolpath vs. STEP Surface Coverage
![Wave-2 3D Toolpath vs STEP Coverage](file:///home/map/.gemini/antigravity/brain/f152fb8d-0235-49b4-80fc-87de25dd65f9/screenshots/3plus2_wave2_coverage.png)

### Holdout vs. Wave-1 Coverage & CAMotics Cut Solids
![3D Toolpath vs STEP Coverage](file:///home/map/.gemini/antigravity/brain/f152fb8d-0235-49b4-80fc-87de25dd65f9/screenshots/3plus2_coverage_comparison.png)
![CAMotics Cut Solids](file:///home/map/.gemini/antigravity/brain/f152fb8d-0235-49b4-80fc-87de25dd65f9/screenshots/3plus2_camotics_cut_solids.png)

### Live Zero-CAM 3D Trunnion & Quote UI (`angled_manifold_45deg`)
![Zero-CAM 3D Trunnion B45](file:///home/map/.gemini/antigravity/brain/f152fb8d-0235-49b4-80fc-87de25dd65f9/screenshots/3plus2_ui_trunnion_b45.png)
![Zero-CAM Quote Comparison](file:///home/map/.gemini/antigravity/brain/f152fb8d-0235-49b4-80fc-87de25dd65f9/screenshots/3plus2_ui_quote_comparison.png)
