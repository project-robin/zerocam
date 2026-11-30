# Zero-CAM Phase 1 Forensic Self-Audit (`PHASE2_AUDIT.md`)

**Scope & Evidence Basis:** Read-only forensic audit of `zerocam/` against compiled Phase-1 artifacts in `out/rfq_brutal_assembly_20261125_100723_540e8b/` (cross-checked against `out/rfq_brutal_assembly_20261125_095723_ac9dfb/`, `out/rfq_brutal_assembly_20261125_100502_1dd4e3/`, a clean `rfq_simple_bracket` run in `/tmp/zerocam_audit_simple/`, live Drex Max v1.1 runs WITH/WITHOUT `drawing_manifold.png` in `/tmp/zerocam_audit_with/` and `/tmp/zerocam_audit_without/`, and independent `pygcode==0.2.1` RS-274 validation reported by `@tooling-scout`). No files under `zerocam/`, `fixtures/`, or `tests/` were modified.

---

## Executive Summary of Root Causes

| Area | Symptom Observed in Phase 1 | Verified Root Cause |
|---|---|---|
| **1. Voxel Completeness** | `100.0%` completeness (`0` excess, `0` gouge) across all 4 Phase-1 parts (`simple_bracket`, `manifold_block`, `drive_shaft`, `mounting_plate`) | Exact corner-radius fit (`em_8mm` R4 in R5; `em_6mm` R3 in R4), rectangular outer silhouettes (`fill_frac=1.0 >= 0.88`), `+Z`-only features (`OP20_BOTTOM` absent), **1-voxel surface shell unchecked for gouging** (`eroded_target_mask` vs `target_mask`), carrier slab excluded from `removable_mask`, and `mounting_plate` scoring `100.0%` purely via contour count (`6/6`) with zero voxel volume check. |
| **2. Cycle Time & Quoting** | `drive_shaft` quoted at **`1,408.57s`** (`$80.42/unit`) vs CAM `432.34s` / Verifier `430.53s`; `manifold_block` at **`666.98s`** (`$37.37/unit`) | **Unit mismatch bug in `quoting.py`:** `lathe_2axis.py` emits Fanuc `G99` (mm/rev) with `F0.120`/`F0.054`/`F0.056`/`F0.050`; `quoting.py:_estimate_cycle_from_gcode` ignores `G99`/`G95`/`S`, interprets `F` as mm/min, and clamps speed to **`0.5 mm/s` (`30 mm/min`)**, inflating cycle time `3.27x` and adding `+$23.87/unit` machining + `+$5.01/unit` tooling (+40% rush margin = `+$40.44/unit` total inflation). Meanwhile `manifold_block` spends `298.52s` on `D12` profile rough+finish+spring (`F893.9` x `8` full loops), `110.57s` on facing (`F993`/`F744.8`), `159.25s` on `0.60x` stepover pockets (with `em_6mm` `ap` deflection-clamped `2.700 -> 2.409 mm`), and `62.08s` on `208` `G03` thread-mill arcs (`F501.3`). |
| **3. Multimodal CAM Mutation** | Live Drex detects `±0.015mm`, `M6x1.0-6H`, and `Ra 0.8 µm` (`p >= 0.996`) from `drawing_manifold.png`, increasing `.nc` from `926 -> 1,517` lines (`407.04s -> 666.98s`, `$27.40 -> $37.37`) | **Partial/stubbed wiring:** **No `G84` rigid tapping**, **no `G85` boring/reaming**, **12 of 13 `injected_cam_modifiers` keys are unread by `mill_3axis.py`**, and **11 of 13 keys are completely dead codebase-wide** (`mill_3axis.py:903` reads only `stepover_scale` while branching on 3 `PolicyDecision` booleans; `quoting.py:342` reads `inspection_cost_multiplier`). M6 tapping is hardcoded (`4.5 <= D <= 6.2` -> `T11` Ø5.0mm drill + `T18` `G03` helical thread mill). `Ra 0.8` + `±0.015mm` only add an extra `0.2mm` facing finish pass, `0.60x` pocket stepover, and duplicate pocket-wall & outer-profile spring passes at hardcoded `0.72x` chipload (`mill_3axis.py:553`). |
| **4. CAD Robustness** | Cleanly handles Phase-1 axis-aligned prismatic/turned/flat parts, breaks on real-world STEP features | `obb` is metadata-only (`mcs_solid` only translates, never rotates into OBB); angled holes silently default to `["+Z"]`; cardinal side holes (`+X`/`-X`/`+Y`/`-Y`) are ignored by `policy.py`; 3D floor fillets (`GeomAbs_Torus`) collapse pocket depth and lose corner radius; top chamfers truncate pocket `z_top`; curved/rounded outer silhouettes with `fill_frac >= 0.88` snap to a rectangular AABB; submerged bosses are treated as full-height islands; protruding bosses above a deck miss the deck completely; bent sheet metal fails `obb.min_dimension_mm <= 6.5`; inverted lathe axis corrupts `lathe_2axis.py` radius averaging; `pygcode` reports RS-274 syntax errors on nested parens in lathe/laser tool comments. |

---

## 1. Voxel Completeness Audit (`zerocam/verify/voxel_sim.py` & `zerocam/verify/verifier.py`)

### 1.1 Exact Mathematical Formulae

1. **Public Alias (`zerocam/models.py:660-663, 686-689`):**
   `removal_completeness_pct` is a `@computed_field` property returning `self.target_completeness_pct` verbatim.

2. **3-Axis Milling (`zerocam/verify/voxel_sim.py:395-407, 738-752, 936-1090`):**
   - **Grid & Stock (`306-326, 403-406`, `zerocam/config.py:124-132`):**
     Canonical MCS bounds extend the part AABB `(dx, dy, dz)` by `+2.0 mm` on `-X/+X/-Y/+Y`, `+1.0 mm` above top (`Z = +1.0`), and `-4.0 mm` below bottom (`Z = -dz - 4.0`). At `res = 0.5 mm`:
     - `stock_mask`: all `True` across `(nx, ny, nz)`.
     - `target_mask` (`395-397`): closed-mesh Z-column ray-cast parity (`np.logical_xor.accumulate(flip, axis=2)`), clipped to `zs in [-dz - 1e-6, +1e-6]`.
     - `fixture_mask` (`404-405`): `zs <= -dz - 1.5` (`MCS_FIXTURE_KEEPOUT_Z_OFFSET_MM = -1.5`).
     - **`removable_mask` (`406`)**:
       $$\text{removable\_mask} = \text{stock\_mask} \land (\neg \text{target\_mask}) \land (z \ge -dz - 10^{-6})$$
       Crucially, this is **not** simply `raw_stock & ~target_part`: the bottom `4.0 mm` vise carrier (`z < -dz`) is explicitly excluded from `removable_mask` so leaving carrier stock intact does not penalize completeness.
   - **Completeness (`1054-1063`):**
     $$\text{target\_completeness\_pct} = 100.0 \times \frac{\sum (\text{removable\_mask} \land \neg \text{current\_stock})}{\sum \text{removable\_mask}}, \quad \text{pass threshold } \ge 90.0\%$$
     $$\text{stock\_removed\_pct} = 100.0 \times \frac{\sum (\text{stock\_mask} \land \neg \text{current\_stock})}{\sum \text{stock\_mask}}$$
   - **Erosion Shortcut on Gouging (`399-401, 937-939`):**
     `eroded_target_mask` applies a 6-connected 1-voxel binary erosion (`ndimage.generate_binary_structure(3, 1)` -> `0.5 mm` normal / `~0.35 mm` diagonal). **Line 937 checks gouging ONLY against `eroded_target_mask`**, while line 996 subtracts `fp_xy` from `current_stock`. Consequently, **a 1-voxel surface shell (`target_mask & ~eroded_target_mask`) can be completely overcut with `gouge_voxel_count == 0`**.
   - **Cavity Clearance Check (`560-713, 1079-1089`):**
     - When `body` is passed (`573-665`): iterates only features where `setup_axis in accessible_from`.
       - Holes (`574-618`): shrinks check radius to `r_check = max(0.5, 0.5*D - 0.35*res)` (`2.825 mm` for Ø6.0mm) and flags `INCOMPLETE_MACHINING` only if `uncut_frac > 0.40` (passes at >=60% cleared!).
       - Pockets (`620-665`): uses an **axis-aligned box** shrunk by `res` per side (`hx_half = 0.5*length - 0.5`, `hy_half = 0.5*width - 0.5`) rather than the true pocket polygon/corner radii, and flags only if `uncut_frac > 0.25` (passes at >=75% cleared!).
     - When `body is None` (`668-712`): checks `+Z`-accessible interior cavities `>= 30.0 mm^3` with `uncut_frac > 0.50`.

3. **2-Axis Lathe (`zerocam/verify/verifier.py:140-273, 352-475, 480-518`):**
   - Builds a 2D axisymmetric `(nr, nz)` grid (`res = 0.5 mm`) from STEP/STL Z-slices (`141-208`), inflating `r_out = r_max + 0.25*res` (`+0.125 mm`) and shrinking `r_in = r_min - 0.5*res` (`-0.25 mm`).
   - `removable_rz` (`271`): `stock_rz & (~target_rz) & (zs >= z_part_min - 0.5)` (excludes chuck keepout below `z_part_min - 0.5`).
   - Completeness (`481-483`) is cylindrical-volume weighted by `cell_vol = 2 * pi * r * dr * dz`:
     $$\text{target\_completeness\_pct} = 100.0 \times \frac{\sum_{\text{removable\_rz} \land \neg \text{current\_stock\_rz}} 2\pi r\,\Delta r\,\Delta z}{\sum_{\text{removable\_rz}} 2\pi r\,\Delta r\,\Delta z}$$
   - **Envelope & Gouge Shortcuts:** `eroded_target_rz` (`263-267`) uses 2D 4-connected 1-voxel (`0.5 mm`) erosion; `cut_mask` clears `r >= r_interp(z)` out to `r_bar` (`402`), `is_drill_bore` clears `r <= bore_radius` (`370`), and `is_parting` clears a `3.0 mm` blade slice (`375-383`).

4. **Sheet Metal Laser (`zerocam/verify/verifier.py:600-868`):**
   - **No voxel completeness calculation whatsoever.** Line `823`:
     $$\text{target\_completeness\_pct} = \min\left(100.0,\; 100.0 \times \frac{\text{len(cut\_chains)}}{\max(1, \text{expected\_contours})}\right)$$
     where `expected_contours = 1 + len(inner_cutouts_2d) + len(hole_cutouts)` (`669`).
   - `stock_removed_pct` is copied directly from `completeness` (`854`), `expected_removable_volume_mm3` defaults to `0.0` (`857` / model default), and the 2D kerf gouge check (`750-756`) erodes `sheet_2d` inward by **2 voxels (`~1.0 mm`, `iterations=2`)**, ignoring any kerf overcut under `1.0 mm`.

### 1.2 Why Phase 1 Hit Literally `100.0%` on All 4 Machinable Bodies

Verified directly from `out/rfq_brutal_assembly_20261125_100723_540e8b/verify/*.json`, `/tmp/zerocam_audit_simple/`, and voxel mask inspection:

| Part | Grid / Resolution | Removable Mask Count / Vol | Uncut (`excess`) | Gouge (Eroded / Unchecked Raw Shell) | Exact Reasons for `100.0%` |
|---|---|---|---|---|---|
| `simple_bracket` (`OP10_TOP`) | `208 x 128 x 50` @ `0.5 mm` | `303,024` vox (`37,878.0 mm³`) (excludes `212,992` carrier vox below `-20.0`) | `0` | `0` / `0` (`84,492` unchecked surface shell vox) | `pocket_1` (`60x30x8`, **R5**) uses `em_8mm` (**R4.0 <= R5.0**) -> clears corners completely; outer silhouette (`100x60`) has `fill_frac=1.0 >= 0.88` -> `_extract_part_xy_outline` returns exact `box(-50,-30,50,30)` cleared by `em_12mm` down to `Z=-20.0`; `4x Ø6` drilled (`T12`) + `2x Ø10/Ø6` CBORE (`T12` + `T4` `em_6mm` at `r_orb=2.0`, swept Ø10.0). All holes `+Z` or `['+Z','-Z']` -> **no `OP20_BOTTOM` generated** (`mill_3axis.py:1715`). |
| `manifold_block` (`OP10_TOP`) | `168 x 128 x 60` @ `0.5 mm` | `265,040` vox (`33,130.0 mm³`) (excludes `172,032` carrier vox below `-25.0`) | `0` | `0` / `0` (`75,812` unchecked surface shell vox) | `pocket_1` (`44x32x6`, **R5**) uses `em_8mm` (**R4.0 <= R5.0**); `pocket_2` (`24x16x12`, **R4**) uses `em_6mm` (**R3.0 <= R4.0**); outer `80x60` (`fill_frac=1.0 >= 0.88`) swept to `Z=-25.0` by `em_12mm`; `4x Ø6` THRU drilled `Ø5.0` (`T11`) then helically thread-milled (`T18` `D4.8`, `r_orb=0.6`, swept `Ø6.0`!), clearing the entire `Ø5.0->Ø6.0` annulus in the voxel grid! No `-Z`-only features -> **no `OP20_BOTTOM`**. |
| `drive_shaft` (`OP10_LATHE`) | `32 x 197` RZ @ `0.5 mm` (`z=[-96.75..1.75]`, `r=[0.25..15.75]`) | `3,183` cells (`41,713.67 mm³`) (`target_rz`: `2,705` cells, `r_out={6.114, 10.11, 15.108}`, `r_in=2.7507`) | `0` | `0` / `N/A` (`398` eroded margin cells) | Profile finish pass (`X12.0, X20.0, X30.0`, i.e. `r=6.0, 10.0, 15.0`) clears every `rs >= 6.0 / 10.0 / 15.0` (`6.25, 10.25, 15.25` — all removable OD cells!) while leaving `5.75, 9.75, 14.75` inside `target_rz`; `G83` bore (`drill_r=2.7507`) clears `rs <= 2.75`; facing (`Z0.0`) clears `zs >= 0.0` (above `z_part_max=-0.25`); parting (`Z-93.0`, `3mm` blade) clears `[-93.1, -89.95]` (below `z_part_min=-89.75`). |
| `mounting_plate` (`OP10_LASER`) | `N/A` (contour check) | `0.0 mm³` (`expected_removable_volume_mm3=0.0`) | `0` | `0` (2D `1.0mm` eroded sheet) | `len(cut_chains) == 6` (`4` Ø8 holes + `1` `50x30` cutout + `1` `140x90` perimeter) matches `expected_contours == 6` (`1 + 1 + 4`) -> `min(100.0, 100.0 * 6 / 6) = 100.0%`. |

---

## 2. Cycle Time & Feedrate Audit

### 2.1 `drive_shaft_OP10_LATHE.nc` (`124` lines): Numerical Proof of `1,408.57s` Inflation

**Header & Emitted Parameters (`out/rfq_brutal_assembly_20261125_100723_540e8b/cam/drive_shaft_OP10_LATHE.nc`):**
- Line 3: `G18 G21 G90 G99` — Fanuc lathe **mm/rev** feed mode (`G99`), NOT RS-274NGC `G95`.
- Note on stock mismatch: `lathe_2axis.py:334` turns from **`Ø32.0 mm`** bar (`30.0 + 1.5 = 31.5`), whereas `nesting.py:258-259` quotes from **`Ø35.0 mm`** bar (`30.0 + 2*2.0 = 34.0`).
- Tool `T16` (`CNMG 120404`, `D0.8` nose, `tool_library.json:531-564`): `SS304` `Vc=110 m/min`, `f_nom=0.12 mm/rev`, `RPM = round(1000*110 / (pi*32)) = 1094`, `doc_radial = 0.8 mm` (`lathe_2axis.py:343`). Emits `F0.120` (rough, `131.28 mm/min`), `F0.054` (finish `0.12 * 0.45`, `59.08 mm/min`).
- Tool `T12` (`6.0mm` twist drill, `tool_library.json:391-424`): `Vc=42 m/min`, `fz=0.028`, `RPM = 2228`, `f_drill = 2 * 0.028 = F0.056` (`124.77 mm/min`), `G83 X0.000 Y0.000 Z-90.500 R3.000 Q4.800 F0.056` (L107).
- Tool `T17` (`3.0mm` parting blade, `tool_library.json:566-599`): `Vc=65 m/min`, `f=0.05`, `RPM = 647`, `F0.050` (`32.35 mm/min`), `Z=-93.000`.

**Independent RS-274 Confirmation (`@tooling-scout` #8, `pygcode==0.2.1`):**
- `pygcode` hits **1 RS-274 parse error on L6** `(TOOL: T16 ... OD Turning Tool (R0.4))` (`GCodeWordStrError`: nested parentheses illegal in RS-274NGC comments — `lathe_2axis.py:161-162` writes `{tool.name}` via `_emit_raw` bypassing `comment()`'s `[...]` sanitizer, and `gcode_parser.py:136-156` permits nested parens).
- `pygcode.Machine` interprets `G99` (L3) as `GCodeCannedCycleReturnToR` and **remains in `G94` (`mm/min`)** while executing `F0.120` / `F0.054` / `F0.056` / `F0.050`! Also L107 emits `Y0.000` in `G18` (`ZX`) on a 2-axis lathe.

**Why Quoting Computes `1,408.57s` vs Verifier `430.53s` vs CAM `432.34s`:**
- **`gcode_parser.py:533-536` + `verifier.py:309`:** `if plane == "G18" and canned_active is None: feed_mode = "G95"`, and `eff_feed = seg.feed * eff_rpm`. With `initial_position=(100.0, 0.0, 50.0)` (`verifier.py:897`): `3,065.30 mm` rapid (`12.26 s`) + `663.88 mm` cut (`400.86 s` at true `mm/min` — `verifier.py` uses `430.53 s` incl. `18.0 s` tool changes; CAM uses `432.34 s` with `1.4x` drill multiplier at `lathe_2axis.py:272`).
- **`quoting.py:101-202` (`_estimate_cycle_from_gcode`):** Does **NOT** parse `G99`, `G95`, `G94`, or `S` RPM (`130-148`)! It initializes `feed_mm_min = 600.0` (`114`), sets `feed_mm_min = val` (`0.120`, `0.054`, `0.056`, `0.050`) when encountering `F`, and clamps speed at **`max(0.5, feed_mm_min / 60.0)` = `0.5 mm/s` (`30.0 mm/min`)** on lines `183`, `194`, and `196`! Additionally, `G83` (`192`) multiplies `hole_depth = 93.5 mm` by `1.5` (`feed_dist = 140.25 mm`), adding `280.50 s` at `0.5 mm/s`!

| Operation (`drive_shaft_OP10_LATHE.nc`) | Tool / RPM | `F` Word | Cut Len (mm) | Rapid Len (mm) | True `G95` Time (`mm/min`) | `quoting.py` Time (`0.5 mm/s` floor) |
|---|---|---|---:|---:|---:|---:|
| Tool Changes (`3x` M06) | T16, T12, T17 | — | — | — | `18.00 s` | `18.00 s` |
| Facing Rough + Finish (L10-L19) | T16 / S1094 | `0.120` / `0.054` | `43.30` | `94.16` | `30.44 s` | `86.98 s` |
| OD Rough Stepped (`13` passes, L21-L84) | T16 / S1094 | `0.120` | `373.28` | `499.00` | `172.61 s` | `748.57 s` |
| OD Finish Profile (L86-L98) | T16 / S1094 | `0.054` | `104.00` | `131.34` | `106.16 s` | `208.53 s` |
| Central Bore `G83` (L100-L109, `Z=-90.5`, `R=3.0`, `Q=4.8`) | T12 / S2228 | `0.056` | `93.50` (`140.25` in quote `1.5x`) | `93.5 + ...` | `54.10 s` + rapid | `280.50 s` + `0.37 s` rapid |
| Parting Cut `Z=-93.0` (L111-L120) | T17 / S647 | `0.050` / `0.120` | `30.80` | `338.42` | `41.81 s` | `62.95 s` |
| Spindle Settle (`quoting.py:201`) + initial `(0,0,25)` delta | — | — | — | — | `0.00 s` | `+2.00 s` + `0.67 s` |
| **TOTAL** | — | — | **`663.88 mm`** (G95 parser) | **`3,065.30 mm`** | **`430.53 s`** (Verif) / **`432.34 s`** (CAM) | **`1,408.57 s`** (**`quote.json`**) |

Exact `quoting.py` command sum verified line-by-line: `G00=4.9274s + G01=1102.7696s + G83_rapid=0.3740s + G83_feed=280.5000s + M06=18.0000s + settle=2.0000s = 1408.57s`.

---

### 2.2 `manifold_block_OP10_TOP.nc` (`1,517` lines): Numerical Breakdown of `666.98s`

All moves use `G90 G21 G17 G54` (`G94` mm/min). Total path: **`9,675.40 mm` cut + `2,896.58 mm` rapid + `7` tool changes (`42.00 s`)**:
- **Verifier (`voxel_sim.py`):** `667.64 s` (`614.05 s` cut + `11.59 s` rapid + `42.00 s` tool change; `initial_position=(0,0,50)`).
- **CAM Builder (`mill_3axis.py`):** `663.34 s` (`initial_position=(0,0,25)`, `drill_cycle` uses `depth/feed * 1.4` instead of explicit `G83` peck retracts).
- **Quoting (`quoting.py`):** **`666.98 s`** (`initial_position=(0,0,25)`, `+2.0 s` settle, `G83` `1.5x` feed heuristic).

| Operation | Tool | RPM | `F` (mm/min) | Planned `ap` -> Clamped `ap` (mm) | `ae` / Stepover (mm) | Cut Len (mm) | Rapid Len (mm) | Verifier Time (s) |
|---|---|---:|---:|---|---|---:|---:|---:|
| Top Facing Rough (`Z=1.0->0.2`) | `T8` (`fm_25mm`, 4F) | `3310` | `993.0` (`F600` plunge) | `1.000 -> 1.000` (`0.8` rough) | `11.25` (`0.45*D`, 6 lanes) | `736.3` | `116.4` | `51.01 s` (incl. `6s` TC) |
| Top Facing Finish (`Z=0.2->0.0`) | `T8` (`fm_25mm`, 4F) | `3310` | `744.8` (`0.75x`, `F600` plunge) | `0.200` | `11.25` (6 lanes) | `736.8` | `66.8` | `59.56 s` |
| Pocket 1 Rough (`Z=0->-5.75`, 2 lvls) | `T3` (`em_8mm`, 3F) | `9549` | `1375.1` (`F500` helix) | `3.600 -> 3.600` (`2` lvls) | `2.640` (`0.55*8*0.60`) | `917.9` | `92.1` | `50.18 s` (incl. `6s` TC) |
| Pocket 1 Finish Floor (`Z=-6.0`) | `T3` (`em_8mm`, 3F) | `9549` | `990.0` (`0.72x fz`) | `0.250` | `2.640` | `459.1` | `15.1` | `28.59 s` |
| Pocket 1 Wall Finish + Spring (`2` passes) | `T3` (`em_8mm`, 3F) | `9549` | `990.0` | `6.000` | `0.200` | `354.8` | `28.0` | `22.30 s` (`2 x 11.15s`) |
| Pocket 2 Rough (`Z=-6->-11.75`, 3 lvls) | `T4` (`em_6mm`, 3F) | `11671` | `1400.5` (`F500` helix) | **`2.700 -> 2.409`** (`3` lvls) | `1.980` (`0.55*6*0.60`) | `516.1` | `43.9` | `33.19 s` (incl. `6s` TC) |
| Pocket 2 Finish Floor (`Z=-12.0`) | `T4` (`em_6mm`, 3F) | `11671` | `1008.4` (`0.72x fz`) | `0.250` | `1.980` | `176.8` | `14.8` | `11.45 s` |
| Pocket 2 Wall Finish + Spring (`2` passes) | `T4` (`em_6mm`, 3F) | `11671` | `1008.4` | `6.000` | `0.200` | `205.4` | `28.0` | `13.56 s` (`2 x 6.78s`) |
| Profile Rough (`Z=0->-25`, 5 lvls) | `T2` (`em_12mm`, 3F) | `6897` | `1241.5` (`F744.9` plunge) | `5.000 -> 5.000` | `2.000` (1 outer ring) | `1,864.2` | `134.1` | `98.78 s` (incl. `6s` TC) |
| **Profile Finish + Spring (`2x4` lvls)** | `T2` (`em_12mm`, 3F) | `6897` | **`893.9`** (`0.72x fz`) | `24.000 -> 7.000` (`max_doc`) | `0.200` | **`3,001.2`** | `112.2` | **`199.74 s`** (`2 x 99.87s`) |
| Spot Drill (`4x` `G81 Z-1.5`) | `T9` (`spot_6mm`, 2F) | `6366` | `445.6` | `1.500` | `6.000` | `18.0` | `264.0` | `9.48 s` (incl. `6s` TC) |
| Peck Drill `D5.0` (`4x` `G83 Z-25.3 Q2.5`) | `T11` (`drill_5_0mm`, 2F) | `7003` | `630.3` | `2.500` peck | `5.000` | `157.2` | `1,685.3` | `27.71 s` (incl. `6s` TC) |
| **Helical Thread Mill M6x1 (`4x`, 208 `G03`)** | `T18` (`thread_mill_m6x1_0`, 3F) | `9284` | **`501.3`** (`0.72x fz`) | `1.000` pitch | `0.600` orbit | `531.5` | `296.1` | `62.08 s` (incl. `6s` TC) |
| **TOTAL** | `7` tools | — | — | — | — | **`9,675.4`** | **`2,896.6`** | **`667.64 s`** (Quote **`666.98 s`**) |

**Exact Deflection Clamping Verification (`mill_3axis.py:568-608`):**
- `_compute_cutting_params` evaluates deflection at `worst_case_ae = tool.diameter_mm` (full-slot engagement) against `0.55 * ROUGH_DEFLECTION_LIMIT_MM = 0.02750 mm`.
- Only `em_6mm` in `pocket_2` triggers clamping: at `ap_desired = 2.700 mm`, `ae_eval = 6.0 mm`, `RPM = 11671`, `F = 1400.5 mm/min`, `hm = 0.02546 mm`, `kc = 1752.3 MPa`, `MRR = 22.69 cm³/min`, `Ft = 180.7 N` -> `deflection = 0.02774 mm > 0.02750 mm` -> scales `ap` by `(0.02750/0.02774)*0.90 = 0.8922` to **`2.409 mm`** (`defl = 0.02475 mm`). That creates `3` Z-levels (`-8.409, -10.818, -11.750`), same count as `ap=2.700`, so deflection clamping is **not** the main cycle-time bloat—rather, **profile finish+spring passes (`199.74s` at `F893.9`, `8` full loops)**, **top facing (`110.57s` at `F993/F744.8`, `12` lanes)**, **0.60x stepover pockets (`159.25s`)**, and **208 `G03` thread-mill arcs (`62.08s` at `F501.3`)** drive `666.98s`.

---

### 2.3 Quote Math Reconciliation (`quote.json` vs `zerocam/quote/quoting.py:39-46, 308-427`)

At `requested_quantity = 10` (`log_q = log10(10) = 1.0`), `rush_requested = True`:
- **Rates (`quoting.py:39-45`):** 3-axis mill `$85.00/hr`, 2-axis lathe `$95.00/hr`, laser `$110.00/hr`, setup `$110.00/hr`.
- **Multipliers (`323-326, 338, 342-350, 367`):** `mat_discount = 0.945`, `mach_efficiency = 0.925`, `wear_efficiency = 0.945`, `margin_rate = (0.22 - 0.02*1.0) + 0.20 (rush) = 0.40`.

**Naive `hourly_rate * (cycle_time / 3600)` does NOT equal `machining_cost_usd` because `quoting.py:331` multiplies by `mach_efficiency = 0.925`:**
- **`manifold_block` (`cycle = 666.98s`, `rate = $85/hr`, `insp_mult = 1.50`):**
  - Naive `cycle/3600 * 85 = $15.7481`; with `0.925` efficiency: `raw_mach = 15.7481 * 0.925 = $14.5670 -> $14.57`.
  - Material: `5.555 * 0.945 = $5.2495 -> $5.25`; Setup: `(15/60 * 110)/10 = $2.75`; Tooling (`kc=700`): `(666.98/3600)*6.50*1.0*0.945 = $1.1380 -> $1.14`; Inspection: `(1.20 + 0.85*0.925) * 1.50 = $2.9794 -> $2.98`.
  - `direct_sum = 5.25 + 14.57 + 2.75 + 1.14 + 0.00 + 2.98 = $26.69`; `overhead_and_margin = round(26.69 * 0.40, 2) = $10.68`; **`unit_price_usd = $37.37`** (`$373.70` total). Exact match to `quote.json:39-50`.
- **`drive_shaft` (`cycle = 1,408.57s`, `rate = $95/hr`, `insp_mult = 1.0`):**
  - Naive `cycle/3600 * 95 = $37.1706`; with `0.925` efficiency: `raw_mach = 37.1706 * 0.925 = $34.3828 -> $34.38`.
  - Material: `11.7539 * 0.945 = $11.1074 -> $11.11`; Setup: `$2.75`; Tooling (`kc=2100 -> kc_ratio=3.0`): `(1408.57/3600)*6.50*3.0*0.945 = $7.2101 -> $7.21`; Inspection: `(1.20 + 0.85*0.925) * 1.0 = $1.9863 -> $1.99`.
  - `direct_sum = 11.11 + 34.38 + 2.75 + 7.21 + 0.00 + 1.99 = $57.44`; `overhead_and_margin = round(57.44 * 0.40, 2) = $22.98`; **`unit_price_usd = $80.42`** (`$804.20` total). Exact match to `quote.json:171-182`.
  - *(Had true `430.53s` G95 cycle time been used: `machining = $10.51`, `tooling = $2.20`, `direct_sum = $28.56`, `margin = $11.42`, `unit_price = $39.98` — the `G99` bug inflates `drive_shaft` by `+$40.44/unit`, or `+101%`!)*

---

## 3. Multimodal CAM Mutation Audit (`zerocam/decision/policy.py` & `zerocam/cam/mill_3axis.py`)

### 3.1 Line-by-Line Audit of Policy Modifiers vs Actual G-Code Emitted

**What `policy.py:259-327` injects when Drex Image 2 triggers (`manifold_block`):**
```json
{
  "finish_spring_passes": 2,
  "spring_pass": true,
  "stepover_scale": 0.6,
  "finish_stepover_scale": 0.6,
  "inspection_cost_multiplier": 1.35,
  "tightest_tolerance_mm": 0.015,
  "tapping_enabled": true,
  "thread_milling_enabled": true,
  "tap_cycle": "G84",
  "thread_callouts": ["M6x1.0-6H"],
  "finishing_stepover_scale": 0.5,
  "finishing_feed_scale": 0.75,
  "surface_finish_ra_um": 0.8
}
```

**What `mill_3axis.py:800-1751` and `manifold_block_OP10_TOP.nc` ACTUALLY do:**
1. **`G84` Rigid Tapping -> NOT EMITTED.** `G84` does not exist anywhere in `mill_3axis.py` or `manifold_block_OP10_TOP.nc` (confirmed by `pygcode`). Instead, `mill_3axis.py:1267-1276` checks `decision.thread_tap_active and 4.5 <= hole.diameter_mm <= 6.2` (hardcoded to M6 tap drill!), swaps `T12` (`6.0mm` drill) for `T11` (`5.0mm` drill, L1244-1269), and lines `1436-1484` emit `T18` (`4.8mm M6x1.0` thread mill) doing `26` turns (`52` half-turn `G03` arcs, `1.0mm` pitch, `I±0.600`) per hole (L1271-1511). Any non-M6 thread (M4, M8, M10) is silently ignored or mis-tapped as M6x1.0!
2. **Finish Boring / Reaming (`±0.015mm` Bore Tolerance) -> NOT EMITTED.** Neither `tool_library.json` nor `mill_3axis.py` contains a boring bar, reamer, or `G85` cycle. Because `thread_tap_active=True` routes all 4 `Ø6.0mm` holes into `tapped_holes` (`1275`), `_helical_bore_cylinder` (`1302`) is never even called for them.
3. **Ra `0.8 µm` & `±0.015mm` Skim/Spring Passes -> PARTIAL & HARDCODED:**
   - Facing (`818, 836-865`): changes `woc_factor` `0.68 -> 0.45` (`4 -> 6` lanes), adds a `0.20mm` finish facing pass at `Z=0.000` with `0.75x` feed (`F744.8`).
   - Pockets (`902-910, 1025-1054`): reads `mods.get("stepover_scale", 1.0)` (`0.60`), takes `min(0.60, 0.72) = 0.60`, and computes `stepover = 0.55 * tool.diameter_mm * 0.60` = **`2.640 mm`** for `em_8mm` (NC lines 63->68: `Y1.240 -> Y3.880`) and **`1.980 mm`** for `em_6mm` (NC lines 346->351: `Y0.840 -> Y2.820`), vs `4.400 mm` / `3.300 mm` without the drawing. Meanwhile **`finish_spring_passes`, `spring_pass`, `finish_stepover_scale`, `finishing_stepover_scale`, `finishing_feed_scale`, `tightest_tolerance_mm`, `tapping_enabled`, `thread_milling_enabled`, `tap_cycle`, `thread_callouts`, and `surface_finish_ra_um` (`11` of `13` keys across the codebase; `12` of `13` in `mill_3axis.py`, since only `stepover_scale` is read at `903` and `inspection_cost_multiplier` at `quoting.py:342`) are completely dead!** Even `fin_feed` uses hardcoded `fz *= 0.72` (`mill_3axis.py:553`) rather than `finishing_feed_scale = 0.75`.
   - Pocket floor gets NO extra axial skim pass (`floor_allow` is unchanged), and pocket/profile walls get `wall_passes = 2` (`1026, 1182`: exact duplicate pass at `0.72x` chipload).
   - Also note `policy.py:320`: `if "inspection_cost_multiplier" not in injected_cam_modifiers: ... = 1.15` is dead when `tight_tolerance_active` already set `1.35`, and `quoting.py:345-348` overrides both to `1.50` anyway.

### 3.2 Live Drex Comparison: `fixtures/rfq_brutal_assembly` WITH vs WITHOUT `drawing_manifold.png`

Executed via `.venv/bin/python` using live `drex-max-v1.1` (`https://console.nace.ai/v1/systemone`) into `/tmp/zerocam_audit_with` (24,036 tokens) vs `/tmp/zerocam_audit_without` (22,949 tokens):

| Metric (`manifold_block`) | WITHOUT `drawing_manifold.png` | WITH `drawing_manifold.png` |
|---|---|---|
| `has_image_tight_tolerance` | `no` (`p=0.012302`) | `yes` (`p=0.998008`) |
| `has_thread_or_tap_callout` | `no` (`p=0.002280`) | `yes` (`p=0.996655`) |
| `has_surface_roughness_callout` | `no` (`p=0.001992`) | `yes` (`p=0.997389`) |
| `tolerance_tier` | `1 - Standard (±0.1mm)` (`p=0.9306`) | `3 - Tight (<= ±0.025mm)` (`p=0.9973`) |
| `manifold_block_OP10_TOP.nc` lines | `926` lines | `1,517` lines (`+591` lines net) |
| `cycle_time_sec` (Quote) / (Verif) | `407.04 s` / `406.34 s` | `666.98 s` / `667.64 s` |
| `unit_price_usd` (`qty=10`) | `$27.40` (mach `$8.89`, insp `$1.99`) | `$37.37` (mach `$14.57`, insp `$2.98`) |

*(Note: `/tmp/zerocam_audit_with/cam/manifold_block_OP10_TOP.nc` is byte-for-byte identical to `out/rfq_brutal_assembly_20261125_100723_540e8b/cam/manifold_block_OP10_TOP.nc`.)*

**Exact Unified Diff (`without_drawing/manifold_block_OP10_TOP.nc` vs `with_drawing/manifold_block_OP10_TOP.nc`):**

```diff
--- without_drawing/manifold_block_OP10_TOP.nc
+++ with_drawing/manifold_block_OP10_TOP.nc
@@ -9,16 +9,35 @@
 G00 Z10.000
 G00 X-56.500 Y-26.375
 G00 Z3.000
+G01 Z0.200 F600.0
+G01 X56.500 F993.0
+G01 Y-15.825
+G01 X-56.500
+G01 Y-5.275
+G01 X56.500
+G01 Y5.275
+G01 X-56.500
+G01 Y15.825
+G01 X56.500
+G01 Y26.375
+G01 X-56.500
+G01 Z3.000 F1500.0
+G00 Z10.000
+(OP: TOP FACING FINISH PASS Z=0.00)
+G00 X-56.500 Y-26.375
+G00 Z3.000
 G01 Z0.000 F600.0
-G01 X56.500 F993.0
-G01 Y-13.188
+G01 X56.500 F744.8
+G01 Y-15.825
 G01 X-56.500
-G01 Y0.000
+G01 Y-5.275
 G01 X56.500
-G01 Y13.188
+G01 Y5.275
 G01 X-56.500
+G01 Y15.825
+G01 X56.500
 G01 Y26.375
-G01 X56.500
+G01 X-56.500
 G01 Z3.000 F1500.0
 G00 Z10.000
 (OP: POCKET ROUGHING pocket_1 Z=0.00->-6.00 D=8.0)
@@ -28,29 +47,39 @@
 T3 M06
 S9549 M03
 M08
-G00 X2.250 Y0.000
+G00 X0.930 Y0.000
 G00 Z3.000
 G01 Z0.500 F500.0
-G03 X-2.250 Y0.000 Z-0.012 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-0.525 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-1.037 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-1.550 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-2.062 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-2.575 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-3.088 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-3.600 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-3.600 I-2.250 J0.000 F1375.1
-G03 X2.250 Y0.000 Z-3.600 I2.250 J0.000
-G01 X9.000 Y3.000
-G01 X9.000 Y-3.000
-G01 X-9.000 Y-3.000
-G01 X-9.000 Y3.000
-G01 X9.000 Y3.000
-G01 X13.400 Y7.400
-G01 X13.400 Y-7.400
-G01 X-13.400 Y-7.400
-G01 X-13.400 Y7.400
-G01 X13.400 Y7.400
+G03 X-0.930 Y0.000 Z-0.012 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-0.525 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-1.037 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-1.550 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-2.062 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-2.575 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-3.088 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-3.600 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-3.600 I-0.930 J0.000 F1375.1
+G03 X0.930 Y0.000 Z-3.600 I0.930 J0.000
+G01 X7.240 Y1.240
+G01 X7.240 Y-1.240
+G01 X-7.240 Y-1.240
+G01 X-7.240 Y1.240
+G01 X7.240 Y1.240
+G01 X9.880 Y3.880
+G01 X9.880 Y-3.880
+G01 X-9.880 Y-3.880
+G01 X-9.880 Y3.880
+G01 X9.880 Y3.880
+G01 X12.520 Y6.520
+G01 X12.520 Y-6.520
+G01 X-12.520 Y-6.520
+G01 X-12.520 Y6.520
+G01 X12.520 Y6.520
+G01 X15.160 Y9.160
+G01 X15.160 Y-9.160
+G01 X-15.160 Y-9.160
+G01 X-15.160 Y9.160
+G01 X15.160 Y9.160
 G01 X16.764 Y11.800
 G01 X17.172 Y11.754
 G01 X17.336 Y11.697
@@ -87,27 +116,37 @@
 G01 X0.000 Y0.000
 G01 Z3.000 F1500.0
 G00 Z10.000
-G00 X2.250 Y0.000
+G00 X0.930 Y0.000
 G00 Z3.000
 G01 Z-3.100 F500.0
-G03 X-2.250 Y0.000 Z-3.542 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-3.983 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-4.425 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-4.867 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-5.308 I-2.250 J0.000
-G03 X2.250 Y0.000 Z-5.750 I2.250 J0.000
-G03 X-2.250 Y0.000 Z-5.750 I-2.250 J0.000 F1375.1
-G03 X2.250 Y0.000 Z-5.750 I2.250 J0.000
-G01 X9.000 Y3.000
-G01 X9.000 Y-3.000
-G01 X-9.000 Y-3.000
-G01 X-9.000 Y3.000
-G01 X9.000 Y3.000
-G01 X13.400 Y7.400
-G01 X13.400 Y-7.400
-G01 X-13.400 Y-7.400
-G01 X-13.400 Y7.400
-G01 X13.400 Y7.400
+G03 X-0.930 Y0.000 Z-3.542 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-3.983 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-4.425 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-4.867 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-5.308 I-0.930 J0.000
+G03 X0.930 Y0.000 Z-5.750 I0.930 J0.000
+G03 X-0.930 Y0.000 Z-5.750 I-0.930 J0.000 F1375.1
+G03 X0.930 Y0.000 Z-5.750 I0.930 J0.000
+G01 X7.240 Y1.240
+G01 X7.240 Y-1.240
+G01 X-7.240 Y-1.240
+G01 X-7.240 Y1.240
+G01 X7.240 Y1.240
+G01 X9.880 Y3.880
+G01 X9.880 Y-3.880
+G01 X-9.880 Y-3.880
+G01 X-9.880 Y3.880
+G01 X9.880 Y3.880
+G01 X12.520 Y6.520
+G01 X12.520 Y-6.520
+G01 X-12.520 Y-6.520
+G01 X-12.520 Y6.520
+G01 X12.520 Y6.520
+G01 X15.160 Y9.160
+G01 X15.160 Y-9.160
+G01 X-15.160 Y-9.160
+G01 X-15.160 Y9.160
+G01 X15.160 Y9.160
 G01 X16.764 Y11.800
 G01 X17.172 Y11.754
 G01 X17.336 Y11.697
@@ -145,23 +184,33 @@
 G01 Z3.000 F1500.0
 G00 Z10.000
 (OP: POCKET FINISH FLOOR pocket_1 Z=-6.00)
-G00 X2.400 Y0.000
+G00 X1.080 Y0.000
 G00 Z3.000
 G01 Z-5.250 F500.0
-G03 X-2.400 Y0.000 Z-5.625 I-2.400 J0.000
-G03 X2.400 Y0.000 Z-6.000 I2.400 J0.000
-G03 X-2.400 Y0.000 Z-6.000 I-2.400 J0.000 F990.0
-G03 X2.400 Y0.000 Z-6.000 I2.400 J0.000
-G01 X9.200 Y3.200
-G01 X9.200 Y-3.200
-G01 X-9.200 Y-3.200
-G01 X-9.200 Y3.200
-G01 X9.200 Y3.200
-G01 X13.600 Y7.600
-G01 X13.600 Y-7.600
-G01 X-13.600 Y-7.600
-G01 X-13.600 Y7.600
-G01 X13.600 Y7.600
+G03 X-1.080 Y0.000 Z-5.625 I-1.080 J0.000
+G03 X1.080 Y0.000 Z-6.000 I1.080 J0.000
+G03 X-1.080 Y0.000 Z-6.000 I-1.080 J0.000 F990.0
+G03 X1.080 Y0.000 Z-6.000 I1.080 J0.000
+G01 X7.440 Y1.440
+G01 X7.440 Y-1.440
+G01 X-7.440 Y-1.440
+G01 X-7.440 Y1.440
+G01 X7.440 Y1.440
+G01 X10.080 Y4.080
+G01 X10.080 Y-4.080
+G01 X-10.080 Y-4.080
+G01 X-10.080 Y4.080
+G01 X10.080 Y4.080
+G01 X12.720 Y6.720
+G01 X12.720 Y-6.720
+G01 X-12.720 Y-6.720
+G01 X-12.720 Y6.720
+G01 X12.720 Y6.720
+G01 X15.360 Y9.360
+G01 X15.360 Y-9.360
+G01 X-15.360 Y-9.360
+G01 X-15.360 Y9.360
+G01 X15.360 Y9.360
 G01 X16.775 Y12.000
 G01 X17.217 Y11.950
 G01 X17.423 Y11.878
@@ -237,6 +286,45 @@
 G01 X0.000 Y0.000
 G01 Z3.000 F1500.0
 G00 Z10.000
+(OP: POCKET SPRING PASS pocket_1 Z=-6.00)
+G00 Z3.000
+G01 Z-6.000 F500.0
+G01 X-16.775 Y12.000 F990.0
+G01 X16.775 Y12.000
+G01 X17.217 Y11.950
+G01 X17.423 Y11.878
+G01 X17.608 Y11.762
+G01 X17.762 Y11.608
+G01 X17.878 Y11.423
+G01 X17.950 Y11.217
+G01 X18.000 Y10.775
+G01 X18.000 Y-10.775
+G01 X17.950 Y-11.217
+G01 X17.878 Y-11.423
+G01 X17.762 Y-11.608
+G01 X17.608 Y-11.762
+G01 X17.423 Y-11.878
+G01 X17.217 Y-11.950
+G01 X16.775 Y-12.000
+G01 X-16.775 Y-12.000
+G01 X-17.217 Y-11.950
+G01 X-17.423 Y-11.878
+G01 X-17.608 Y-11.762
+G01 X-17.762 Y-11.608
+G01 X-17.878 Y-11.423
+G01 X-17.950 Y-11.217
+G01 X-18.000 Y-10.775
+G01 X-18.000 Y10.775
+G01 X-17.950 Y11.217
+G01 X-17.878 Y11.423
+G01 X-17.762 Y11.608
+G01 X-17.608 Y11.762
+G01 X-17.423 Y11.878
+G01 X-17.217 Y11.950
+G01 X-16.775 Y12.000
+G01 X0.000 Y0.000
+G01 Z3.000 F1500.0
+G00 Z10.000
 (OP: POCKET ROUGHING pocket_2 Z=-6.00->-12.00 D=6.0)
 M09
 M05
@@ -244,22 +332,27 @@
 T4 M06
 S11671 M03
 M08
-G00 X1.125 Y0.000
+G00 X0.630 Y0.000
 G00 Z3.000
 G01 Z-5.500 F500.0
-G03 X-1.125 Y0.000 Z-5.985 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-6.470 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-6.955 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-7.439 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-7.924 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-8.409 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-8.409 I-1.125 J0.000 F1400.5
-G03 X1.125 Y0.000 Z-8.409 I1.125 J0.000
-G01 X5.500 Y1.500
-G01 X5.500 Y-1.500
-G01 X-5.500 Y-1.500
-G01 X-5.500 Y1.500
-G01 X5.500 Y1.500
+G03 X-0.630 Y0.000 Z-5.985 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-6.470 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-6.955 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-7.439 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-7.924 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-8.409 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-8.409 I-0.630 J0.000 F1400.5
+G03 X0.630 Y0.000 Z-8.409 I0.630 J0.000
+G01 X4.840 Y0.840
+G01 X4.840 Y-0.840
+G01 X-4.840 Y-0.840
+G01 X-4.840 Y0.840
+G01 X4.840 Y0.840
+G01 X6.820 Y2.820
+G01 X6.820 Y-2.820
+G01 X-6.820 Y-2.820
+G01 X-6.820 Y2.820
+G01 X6.820 Y2.820
 G01 X8.800 Y3.820
 G01 X8.800 Y-3.820
 G01 X8.760 Y-4.174
@@ -296,22 +389,27 @@
 G01 X0.000 Y0.000
 G01 Z3.000 F1500.0
 G00 Z10.000
-G00 X1.125 Y0.000
+G00 X0.630 Y0.000
 G00 Z3.000
 G01 Z-7.909 F500.0
-G03 X-1.125 Y0.000 Z-8.394 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-8.879 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-9.363 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-9.848 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-10.333 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-10.818 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-10.818 I-1.125 J0.000 F1400.5
-G03 X1.125 Y0.000 Z-10.818 I1.125 J0.000
-G01 X5.500 Y1.500
-G01 X5.500 Y-1.500
-G01 X-5.500 Y-1.500
-G01 X-5.500 Y1.500
-G01 X5.500 Y1.500
+G03 X-0.630 Y0.000 Z-8.394 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-8.879 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-9.363 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-9.848 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-10.333 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-10.818 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-10.818 I-0.630 J0.000 F1400.5
+G03 X0.630 Y0.000 Z-10.818 I0.630 J0.000
+G01 X4.840 Y0.840
+G01 X4.840 Y-0.840
+G01 X-4.840 Y-0.840
+G01 X-4.840 Y0.840
+G01 X4.840 Y0.840
+G01 X6.820 Y2.820
+G01 X6.820 Y-2.820
+G01 X-6.820 Y-2.820
+G01 X-6.820 Y2.820
+G01 X6.820 Y2.820
 G01 X8.800 Y3.820
 G01 X8.800 Y-3.820
 G01 X8.760 Y-4.174
@@ -348,20 +446,25 @@
 G01 X0.000 Y0.000
 G01 Z3.000 F1500.0
 G00 Z10.000
-G00 X1.125 Y0.000
+G00 X0.630 Y0.000
 G00 Z3.000
 G01 Z-10.318 F500.0
-G03 X-1.125 Y0.000 Z-10.676 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-11.034 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-11.392 I-1.125 J0.000
-G03 X1.125 Y0.000 Z-11.750 I1.125 J0.000
-G03 X-1.125 Y0.000 Z-11.750 I-1.125 J0.000 F1400.5
-G03 X1.125 Y0.000 Z-11.750 I1.125 J0.000
-G01 X5.500 Y1.500
-G01 X5.500 Y-1.500
-G01 X-5.500 Y-1.500
-G01 X-5.500 Y1.500
-G01 X5.500 Y1.500
+G03 X-0.630 Y0.000 Z-10.676 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-11.034 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-11.392 I-0.630 J0.000
+G03 X0.630 Y0.000 Z-11.750 I0.630 J0.000
+G03 X-0.630 Y0.000 Z-11.750 I-0.630 J0.000 F1400.5
+G03 X0.630 Y0.000 Z-11.750 I0.630 J0.000
+G01 X4.840 Y0.840
+G01 X4.840 Y-0.840
+G01 X-4.840 Y-0.840
+G01 X-4.840 Y0.840
+G01 X4.840 Y0.840
+G01 X6.820 Y2.820
+G01 X6.820 Y-2.820
+G01 X-6.820 Y-2.820
+G01 X-6.820 Y2.820
+G01 X6.820 Y2.820
 G01 X8.800 Y3.820
 G01 X8.800 Y-3.820
 G01 X8.760 Y-4.174
@@ -399,18 +502,23 @@
 G01 Z3.000 F1500.0
 G00 Z10.000
 (OP: POCKET FINISH FLOOR pocket_2 Z=-12.00)
-G00 X1.275 Y0.000
+G00 X0.780 Y0.000
 G00 Z3.000
 G01 Z-11.250 F500.0
-G03 X-1.275 Y0.000 Z-11.625 I-1.275 J0.000
-G03 X1.275 Y0.000 Z-12.000 I1.275 J0.000
-G03 X-1.275 Y0.000 Z-12.000 I-1.275 J0.000 F1008.4
-G03 X1.275 Y0.000 Z-12.000 I1.275 J0.000
-G01 X5.700 Y1.700
-G01 X5.700 Y-1.700
-G01 X-5.700 Y-1.700
-G01 X-5.700 Y1.700
-G01 X5.700 Y1.700
+G03 X-0.780 Y0.000 Z-11.625 I-0.780 J0.000
+G03 X0.780 Y0.000 Z-12.000 I0.780 J0.000
+G03 X-0.780 Y0.000 Z-12.000 I-0.780 J0.000 F1008.4
+G03 X0.780 Y0.000 Z-12.000 I0.780 J0.000
+G01 X5.040 Y1.040
+G01 X5.040 Y-1.040
+G01 X-5.040 Y-1.040
+G01 X-5.040 Y1.040
+G01 X5.040 Y1.040
+G01 X7.020 Y3.020
+G01 X7.020 Y-3.020
+G01 X-7.020 Y-3.020
+G01 X-7.020 Y3.020
+G01 X7.020 Y3.020
 G01 X9.000 Y3.832
 G01 X9.000 Y-3.832
 G01 X8.956 Y-4.218
@@ -448,6 +556,45 @@
 G01 Z3.000 F1500.0
 G00 Z10.000
 (OP: POCKET FINISH WALL pocket_2 Z=-12.00)
+G00 Z3.000
+G01 Z-12.000 F500.0
+G01 X-7.832 Y5.000 F1008.4
+G01 X7.832 Y5.000
+G01 X8.218 Y4.956
+G01 X8.426 Y4.884
+G01 X8.612 Y4.767
+G01 X8.767 Y4.612
+G01 X8.884 Y4.426
+G01 X8.956 Y4.218
+G01 X9.000 Y3.832
+G01 X9.000 Y-3.832
+G01 X8.956 Y-4.218
+G01 X8.884 Y-4.426
+G01 X8.767 Y-4.612
+G01 X8.612 Y-4.767
+G01 X8.426 Y-4.884
+G01 X8.218 Y-4.956
+G01 X7.832 Y-5.000
+G01 X-7.832 Y-5.000
+G01 X-8.218 Y-4.956
+G01 X-8.426 Y-4.884
+G01 X-8.612 Y-4.767
+G01 X-8.767 Y-4.612
+G01 X-8.884 Y-4.426
+G01 X-8.956 Y-4.218
+G01 X-9.000 Y-3.832
+G01 X-9.000 Y3.832
+G01 X-8.956 Y4.218
+G01 X-8.884 Y4.426
+G01 X-8.767 Y4.612
+G01 X-8.612 Y4.767
+G01 X-8.426 Y4.884
+G01 X-8.218 Y4.956
+G01 X-7.832 Y5.000
+G01 X0.000 Y0.000
+G01 Z3.000 F1500.0
+G00 Z10.000
+(OP: POCKET SPRING PASS pocket_2 Z=-12.00)
 G00 Z3.000
 G01 Z-12.000 F500.0
 G01 X-7.832 Y5.000 F1008.4
@@ -866,6 +1013,207 @@
 G01 X-53.538 Y-34.916
 G01 Z3.000 F1500.0
 G00 Z10.000
+(OP: PROFILE SPRING PASS Z=0.00 -> Z=-25.00)
+G00 Z3.000
+G01 Z-7.000 F744.9
+G01 X-46.000 Y-30.000 F893.9
+G01 X-46.000 Y30.000
+G01 X-45.926 Y30.939
+G01 X-45.706 Y31.854
+G01 X-45.346 Y32.724
+G01 X-44.854 Y33.527
+G01 X-44.243 Y34.243
+G01 X-43.527 Y34.854
+G01 X-42.724 Y35.346
+G01 X-41.854 Y35.706
+G01 X-40.939 Y35.926
+G01 X-40.000 Y36.000
+G01 X40.000 Y36.000
+G01 X40.939 Y35.926
+G01 X41.854 Y35.706
+G01 X42.724 Y35.346
+G01 X43.527 Y34.854
+G01 X44.243 Y34.243
+G01 X44.854 Y33.527
+G01 X45.346 Y32.724
+G01 X45.706 Y31.854
+G01 X45.926 Y30.939
+G01 X46.000 Y30.000
+G01 X46.000 Y-30.000
+G01 X45.926 Y-30.939
+G01 X45.706 Y-31.854
+G01 X45.346 Y-32.724
+G01 X44.854 Y-33.527
+G01 X44.243 Y-34.243
+G01 X43.527 Y-34.854
+G01 X42.724 Y-35.346
+G01 X41.854 Y-35.706
+G01 X40.939 Y-35.926
+G01 X40.000 Y-36.000
+G01 X-40.000 Y-36.000
+G01 X-40.939 Y-35.926
+G01 X-41.854 Y-35.706
+G01 X-42.724 Y-35.346
+G01 X-43.527 Y-34.854
+G01 X-44.243 Y-34.243
+G01 X-44.854 Y-33.527
+G01 X-45.346 Y-32.724
+G01 X-45.706 Y-31.854
+G01 X-45.926 Y-30.939
+G01 X-46.000 Y-30.000
+G01 X-53.538 Y-34.916
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 Z3.000
+G01 Z-14.000 F744.9
+G01 X-46.000 Y-30.000 F893.9
+G01 X-46.000 Y30.000
+G01 X-45.926 Y30.939
+G01 X-45.706 Y31.854
+G01 X-45.346 Y32.724
+G01 X-44.854 Y33.527
+G01 X-44.243 Y34.243
+G01 X-43.527 Y34.854
+G01 X-42.724 Y35.346
+G01 X-41.854 Y35.706
+G01 X-40.939 Y35.926
+G01 X-40.000 Y36.000
+G01 X40.000 Y36.000
+G01 X40.939 Y35.926
+G01 X41.854 Y35.706
+G01 X42.724 Y35.346
+G01 X43.527 Y34.854
+G01 X44.243 Y34.243
+G01 X44.854 Y33.527
+G01 X45.346 Y32.724
+G01 X45.706 Y31.854
+G01 X45.926 Y30.939
+G01 X46.000 Y30.000
+G01 X46.000 Y-30.000
+G01 X45.926 Y-30.939
+G01 X45.706 Y-31.854
+G01 X45.346 Y-32.724
+G01 X44.854 Y-33.527
+G01 X44.243 Y-34.243
+G01 X43.527 Y-34.854
+G01 X42.724 Y-35.346
+G01 X41.854 Y-35.706
+G01 X40.939 Y-35.926
+G01 X40.000 Y-36.000
+G01 X-40.000 Y-36.000
+G01 X-40.939 Y-35.926
+G01 X-41.854 Y-35.706
+G01 X-42.724 Y-35.346
+G01 X-43.527 Y-34.854
+G01 X-44.243 Y-34.243
+G01 X-44.854 Y-33.527
+G01 X-45.346 Y-32.724
+G01 X-45.706 Y-31.854
+G01 X-45.926 Y-30.939
+G01 X-46.000 Y-30.000
+G01 X-53.538 Y-34.916
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 Z3.000
+G01 Z-21.000 F744.9
+G01 X-46.000 Y-30.000 F893.9
+G01 X-46.000 Y30.000
+G01 X-45.926 Y30.939
+G01 X-45.706 Y31.854
+G01 X-45.346 Y32.724
+G01 X-44.854 Y33.527
+G01 X-44.243 Y34.243
+G01 X-43.527 Y34.854
+G01 X-42.724 Y35.346
+G01 X-41.854 Y35.706
+G01 X-40.939 Y35.926
+G01 X-40.000 Y36.000
+G01 X40.000 Y36.000
+G01 X40.939 Y35.926
+G01 X41.854 Y35.706
+G01 X42.724 Y35.346
+G01 X43.527 Y34.854
+G01 X44.243 Y34.243
+G01 X44.854 Y33.527
+G01 X45.346 Y32.724
+G01 X45.706 Y31.854
+G01 X45.926 Y30.939
+G01 X46.000 Y30.000
+G01 X46.000 Y-30.000
+G01 X45.926 Y-30.939
+G01 X45.706 Y-31.854
+G01 X45.346 Y-32.724
+G01 X44.854 Y-33.527
+G01 X44.243 Y-34.243
+G01 X43.527 Y-34.854
+G01 X42.724 Y-35.346
+G01 X41.854 Y-35.706
+G01 X40.939 Y-35.926
+G01 X40.000 Y-36.000
+G01 X-40.000 Y-36.000
+G01 X-40.939 Y-35.926
+G01 X-41.854 Y-35.706
+G01 X-42.724 Y-35.346
+G01 X-43.527 Y-34.854
+G01 X-44.243 Y-34.243
+G01 X-44.854 Y-33.527
+G01 X-45.346 Y-32.724
+G01 X-45.706 Y-31.854
+G01 X-45.926 Y-30.939
+G01 X-46.000 Y-30.000
+G01 X-53.538 Y-34.916
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 Z3.000
+G01 Z-25.000 F744.9
+G01 X-46.000 Y-30.000 F893.9
+G01 X-46.000 Y30.000
+G01 X-45.926 Y30.939
+G01 X-45.706 Y31.854
+G01 X-45.346 Y32.724
+G01 X-44.854 Y33.527
+G01 X-44.243 Y34.243
+G01 X-43.527 Y34.854
+G01 X-42.724 Y35.346
+G01 X-41.854 Y35.706
+G01 X-40.939 Y35.926
+G01 X-40.000 Y36.000
+G01 X40.000 Y36.000
+G01 X40.939 Y35.926
+G01 X41.854 Y35.706
+G01 X42.724 Y35.346
+G01 X43.527 Y34.854
+G01 X44.243 Y34.243
+G01 X44.854 Y33.527
+G01 X45.346 Y32.724
+G01 X45.706 Y31.854
+G01 X45.926 Y30.939
+G01 X46.000 Y30.000
+G01 X46.000 Y-30.000
+G01 X45.926 Y-30.939
+G01 X45.706 Y-31.854
+G01 X45.346 Y-32.724
+G01 X44.854 Y-33.527
+G01 X44.243 Y-34.243
+G01 X43.527 Y-34.854
+G01 X42.724 Y-35.346
+G01 X41.854 Y-35.706
+G01 X40.939 Y-35.926
+G01 X40.000 Y-36.000
+G01 X-40.000 Y-36.000
+G01 X-40.939 Y-35.926
+G01 X-41.854 Y-35.706
+G01 X-42.724 Y-35.346
+G01 X-43.527 Y-34.854
+G01 X-44.243 Y-34.243
+G01 X-44.854 Y-33.527
+G01 X-45.346 Y-32.724
+G01 X-45.706 Y-31.854
+G01 X-45.926 Y-30.939
+G01 X-46.000 Y-30.000
+G01 X-53.538 Y-34.916
+G01 Z3.000 F1500.0
+G00 Z10.000
 (OP: SPOT DRILLING)
 M09
 M05
@@ -893,32 +1241,275 @@
 G81 X31.000 Y22.000 Z-1.500 R3.000 F445.6
 G80
 G00 Z10.000
-(OP: PECK DRILL D6.0)
+(OP: PECK DRILL D5.0)
 M09
 M05
-(TOOL: T12 D6.0 Z2 FLUTES=2 STICKOUT=55.0 FLUTE_LENGTH=45.0 6.0mm Carbide Twist Drill)
-T12 M06
-S6366 M03
+(TOOL: T11 D5.0 Z2 FLUTES=2 STICKOUT=50.0 FLUTE_LENGTH=40.0 5.0mm Carbide Twist Drill)
+T11 M06
+S7003 M03
 M08
 G00 X-31.000 Y-22.000
 G00 Z3.000
-G83 X-31.000 Y-22.000 Z-25.300 R3.000 Q3.000 F636.6
+G83 X-31.000 Y-22.000 Z-25.300 R3.000 Q2.500 F630.3
 G80
 G00 Z10.000
 G00 X-31.000 Y22.000
 G00 Z3.000
-G83 X-31.000 Y22.000 Z-25.300 R3.000 Q3.000 F636.6
+G83 X-31.000 Y22.000 Z-25.300 R3.000 Q2.500 F630.3
 G80
 G00 Z10.000
 G00 X31.000 Y-22.000
 G00 Z3.000
-G83 X31.000 Y-22.000 Z-25.300 R3.000 Q3.000 F636.6
+G83 X31.000 Y-22.000 Z-25.300 R3.000 Q2.500 F630.3
 G80
 G00 Z10.000
 G00 X31.000 Y22.000
 G00 Z3.000
-G83 X31.000 Y22.000 Z-25.300 R3.000 Q3.000 F636.6
+G83 X31.000 Y22.000 Z-25.300 R3.000 Q2.500 F630.3
 G80
+G00 Z10.000
+(OP: HELICAL THREAD MILL FINISH M6x1.0 [4x])
+M09
+M05
+(TOOL: T18 D4.8 Z3 FLUTES=3 STICKOUT=32.0 FLUTE_LENGTH=18.0 4.8mm M6x1.0 Solid Carbide Thread Mill)
+T18 M06
+S9284 M03
+M08
+G00 X-31.000 Y-22.000
+G00 Z3.000
+G01 Z0.500 F400.0
+G01 X-30.400 Y-22.000 Z0.000 F501.3
+G03 X-31.600 Y-22.000 Z-0.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-1.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-1.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-2.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-2.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-3.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-3.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-4.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-4.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-5.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-5.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-6.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-6.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-7.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-7.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-8.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-8.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-9.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-9.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-10.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-10.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-11.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-11.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-12.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-12.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-13.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-13.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-14.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-14.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-15.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-15.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-16.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-16.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-17.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-17.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-18.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-18.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-19.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-19.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-20.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-20.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-21.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-21.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-22.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-22.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-23.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-23.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-24.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-24.500 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-25.000 I0.600 J0.000
+G03 X-31.600 Y-22.000 Z-25.300 I-0.600 J0.000
+G03 X-30.400 Y-22.000 Z-25.300 I0.600 J0.000
+G01 X-31.000 Y-22.000
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 X-31.000 Y22.000
+G00 Z3.000
+G01 Z0.500 F400.0
+G01 X-30.400 Y22.000 Z0.000 F501.3
+G03 X-31.600 Y22.000 Z-0.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-1.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-1.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-2.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-2.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-3.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-3.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-4.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-4.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-5.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-5.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-6.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-6.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-7.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-7.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-8.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-8.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-9.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-9.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-10.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-10.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-11.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-11.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-12.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-12.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-13.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-13.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-14.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-14.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-15.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-15.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-16.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-16.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-17.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-17.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-18.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-18.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-19.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-19.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-20.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-20.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-21.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-21.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-22.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-22.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-23.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-23.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-24.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-24.500 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-25.000 I0.600 J0.000
+G03 X-31.600 Y22.000 Z-25.300 I-0.600 J0.000
+G03 X-30.400 Y22.000 Z-25.300 I0.600 J0.000
+G01 X-31.000 Y22.000
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 X31.000 Y-22.000
+G00 Z3.000
+G01 Z0.500 F400.0
+G01 X31.600 Y-22.000 Z0.000 F501.3
+G03 X30.400 Y-22.000 Z-0.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-1.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-1.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-2.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-2.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-3.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-3.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-4.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-4.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-5.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-5.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-6.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-6.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-7.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-7.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-8.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-8.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-9.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-9.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-10.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-10.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-11.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-11.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-12.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-12.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-13.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-13.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-14.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-14.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-15.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-15.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-16.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-16.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-17.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-17.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-18.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-18.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-19.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-19.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-20.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-20.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-21.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-21.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-22.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-22.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-23.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-23.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-24.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-24.500 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-25.000 I0.600 J0.000
+G03 X30.400 Y-22.000 Z-25.300 I-0.600 J0.000
+G03 X31.600 Y-22.000 Z-25.300 I0.600 J0.000
+G01 X31.000 Y-22.000
+G01 Z3.000 F1500.0
+G00 Z10.000
+G00 X31.000 Y22.000
+G00 Z3.000
+G01 Z0.500 F400.0
+G01 X31.600 Y22.000 Z0.000 F501.3
+G03 X30.400 Y22.000 Z-0.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-1.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-1.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-2.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-2.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-3.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-3.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-4.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-4.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-5.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-5.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-6.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-6.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-7.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-7.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-8.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-8.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-9.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-9.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-10.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-10.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-11.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-11.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-12.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-12.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-13.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-13.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-14.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-14.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-15.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-15.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-16.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-16.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-17.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-17.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-18.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-18.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-19.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-19.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-20.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-20.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-21.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-21.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-22.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-22.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-23.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-23.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-24.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-24.500 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-25.000 I0.600 J0.000
+G03 X30.400 Y22.000 Z-25.300 I-0.600 J0.000
+G03 X31.600 Y22.000 Z-25.300 I0.600 J0.000
+G01 X31.000 Y22.000
+G01 Z3.000 F1500.0
 G00 Z10.000
 M09
 M05
```

---

## 4. CAD Robustness Audit (`zerocam/cad/analyzer.py`, lines 1-1927)

Every assumption below was verified by reading `zerocam/cad/analyzer.py` lines 1-1927 and running CadQuery test solids directly through `analyze_solid_shape()`.

1. **Rotated Coordinate Frames — OBB Is Unused Metadata (`analyzer.py:454-518, 1763-1774`):**
   - `analyze_solid_shape` only applies a pure translation `SetTranslation(-cx, -cy, -raw_bbox.z_max)` (`1768-1770`) to build `mcs_solid`.
   - `_compute_obb` runs *after* `_extract_faces(mcs_solid)` (`1773-1774`), computes `obb.axes` (`(80.0, 20.0, 60.0)` on an `80x60x20` part rotated `(30° Z, 20° X)`), and stores `obb` without ever rotating `mcs_solid` into the OBB frame (`raw_bbox` and `mcs_bbox` remain inflated at `99.28 x 93.26 x 50.25 mm`).
   - Because `_extract_faces` (`631`), `_detect_pockets` (`1265`), and `_detect_undercuts_and_accessibility` (`1493, 1505`) filter strictly on world `abs(normal[2]) >= 0.99` and `_CARDINAL_AXES`, **rotating a prismatic part destroys pocket detection completely (`pockets_detected = 0`)**.
   - **Rotated/Off-Z Lathe Parts (`analyzer.py:1697-1734`, `lathe_2axis.py:61-65`, `verifier.py:150-165`):** `_analyze_rotational_symmetry` handles tilted shafts (`rot_score=1.0`, `rot_axis=(0,1,0)`), **but** when `_canonical_unit_dir` points from small end toward large end (`abs(ax_dir[2]) < 0.99`), line `1728` `sort(key=lambda item: (-item[0], item[1]))` orders the smaller radius before the larger radius at shoulder Z coordinates (`[(0.0, 15.0), (-30.0, 10.0), (-30.0, 15.0), ...]`), causing `lathe_2axis.py:65` (`0.5*(r0+r1)`) to fabricate bogus averaged diameters (`Ø25`, `Ø21`, `Ø16` instead of `Ø30`, `Ø20`, `Ø12`). Furthermore, `verifier.py:152-164` only checks raw `X`/`Y`/`Z` via `argmax(dims)` and assumes the shaft axis passes through `(0, 0)` in canonical MCS.
   - **Bent Sheet Metal (`analyzer.py:1132, 1173`):** `_analyze_sheet_metal` immediately aborts if `obb.min_dimension_mm > 6.5` (`1132`), so any bent L/U-bracket (`obb_min = 31.50 mm` on a `3mm` L-bracket) returns `is_sheet_metal = False` even though `bend_count` logic (`1220-1224`) exists below! Flat tilted sheet metal (`abs(prim_normal[2]) < 0.99`) extracts 2D contours in `(u_ax, v_ax)` (`1190`), but `sheet_metal.py` + `verifier.py:749` (`np.any(target_mask, axis=2)`) project strictly along world Z.

2. **Angled Holes & Cardinal Side Holes (`analyzer.py:209-215, 1009-1020, 1614-1627`, `policy.py:101-108`):**
   - **Silent `+Z` fallback for angled holes (`1018-1019`):** When a hole is angled (e.g. `45°`, `axis_direction=(0.7071, -0.7071, 0.0)`), `_orientation_label` (`209-214`) requires `dot >= 0.99` against `_CARDINAL_AXES` and returns `"other"` for both ends (`1012, 1016`). Because `accessible_from` is empty, lines `1018-1019` execute `if not accessible_from: accessible_from = ["+Z"]` — **silently mislabeling a 5-axis angled hole as `+Z` 3-axis accessible** (`undercuts=0`, `requires_multi_setup=False`)!
   - **Side holes (`+X`, `-X`, `+Y`, `-Y`) dropped downstream (`1619-1623`, `policy.py:101-108`, `mill_3axis.py:1711-1717`, `voxel_sim.py:575`):** `analyzer.py` adds `"+X"` to `accessible_setup_axes` (`requires_multi_setup=True`), but `policy.py` and `mill_3axis.py` only check `"-Z"` (`OP20_BOTTOM`), never emit side setups, and `voxel_sim.py:575` skips checking any hole whose `accessible_from` lacks `setup_axis` — passing at `100.0%` completeness without drilling the side holes.

3. **3D Edge Fillets, Chamfers, Partial Cylinders & Conical/Curved Surfaces (`analyzer.py:659, 693-734, 962, 1283-1389, 1491`):**
   - **Pocket floor fillets (`GeomAbs_Torus` / floor `Cylinder`):** Tested on a `40x24x8mm` R5 pocket with an `R1.5mm` bottom floor fillet (`face_counts={'cylinder': 8, 'plane': 11, 'torus': 4}`): because `_detect_pockets` (`1284-1300`) walks only faces directly adjacent to the floor `OuterWire`, `rising_walls` only captures the `1.5 mm` tall torus/cylinder fillet band (`z_max = -6.5`). Thus `depth_mm` collapses **`8.0 -> 1.5 mm`**, `width x length` shrinks **`24x40 -> 21x37 mm`**, and `min_corner_radius_mm` becomes **`None`** (since torus faces are not `GeomAbs_Cylinder` and the R5 vertical corner cylinders don't touch the shrunk floor wire)!
   - **Pocket top rim chamfers (`GeomAbs_Cone`) & top fillets (`GeomAbs_Torus`):** Tested with a `1mm` top chamfer and `2mm` top fillet on an `8mm` deep pocket: vertical walls end at `z = -1.0` / `-2.0`, so `z_top = min(0.0, max(w.bbox.z_max))` (`1376`) sets `z_top = -1.0` / `-2.0` (`depth_mm = 7.0` / `6.0`), causing `mill_3axis.py` to leave the upper `1–2 mm` of the pocket uncut.
   - **Undercuts blind to non-planar ceilings (`1491`):** `_detect_undercuts_and_accessibility` inspects ONLY `GeomAbs_Plane` faces with `normal[2] < -0.5`. Conical dovetails (`GeomAbs_Cone`), T-slot/curved ceilings (`GeomAbs_Cylinder`/`Torus`/`BSpline`), and side pockets open to `+X`/`+Y` are ignored.
   - **Partial cylinders & split holes (`962, 989`):** Holes with `< 270°` angular span (e.g. half-round side slots, keyways, or holes intersected by large pockets) are dropped (`962`), while stepped bores separated by a conical chamfer/torus gap `> 0.25 mm` (`989`) split into separate holes.
   - **Concavity & normal evaluation (`603-613, 659, 715-734`):** `BRepTools.UVBounds_s` midpoint `(um, vm)` (`597-603`) can evaluate outside the trimmed boundary of complex BSpline/trimmed faces; `Torus`, `Sphere`, `BSplineSurface`, and `SurfaceOfRevolution` do not compute concavity (`is_concave`) or minor radius (`715-733`).

4. **Spline & Curved Outer Silhouettes (`analyzer.py:763`, `mill_3axis.py:116-207`):**
   - `analyzer.py` extracts `outer_contour_2d` ONLY for flat sheet metal (`1194-1195`); 3-axis parts export no 2D silhouette.
   - `mill_3axis.py:188-191` (`if fill_frac >= 0.88: return fallback`) replaces any outer XY silhouette occupying `>= 88%` of its bounding box with `box(-dx/2, -dy/2, dx/2, dy/2)`. Tested on an `80x60x20` block with `R10` outer corner fillets (`fill_frac = 0.982`), `_extract_part_xy_outline` returns the full `4,800 mm²` rectangle (`is_box=True`), **milling off all four R10 outer corners**!
   - When `fill_frac < 0.88` (e.g. L-brackets, curved flanges), `mill_3axis.py:194-206` unions ~`0.5 mm` raster squares (`box(px - half_cell, ...)`) into a jagged staircased `G01` polygon (`no G02/G03`).
   - `_wire_to_polygon_2d` (`analyzer.py:763`) discretizes every spline/ellipse edge (`ctype not in (Line, Circle)`) with a fixed `n_samples = 18` regardless of arc length or curvature.

5. **Bosses Above Pocket Floors & Protruding Bosses Above Decks (`analyzer.py:1260-1361`, `mill_3axis.py:895-1013`):**
   - **Submerged boss inside pocket:** Verified on a `50x36x8` pocket containing a `Ø12` boss rising `5 mm` (`z=-8 -> -3`, below `z=0`): `analyzer.py:1355-1358` extracts the boss into `island_polygons_2d`, **but `PocketFeature` has no per-island height (`island_z_top`) field**. `mill_3axis.py:896-898` subtracts `isl.buffer(r_tool)` across **all** Z-levels from `z=0.0` down to `-8.0`, leaving an unmachined `3 mm` tall stock pillar above the boss (`z=0 -> -3`).
   - **Protruding boss above a main deck:** Verified on an `80x60` block (`z=-20..-5`) with a `Ø14` boss (`z=-5..0`): `mcs_solid` places `Z=0` at the boss top, so the main deck sits at `z=-5` with its outer wire on the part perimeter (open to air) and an inner wire around the boss (`goes_up=True`). Because `_detect_pockets` (`1284-1306`) checks `rising_frac >= 0.25` **only on the outer wire `ow`**, it computes `rising_frac = 0.0 < 0.25` and skips the deck (`pockets = 0 []`), leaving a `5 mm` solid slab unmachined across the entire top deck.

6. **Additional STEP / B-Rep Edge Cases (`analyzer.py:291-339, 942-948, 1522-1608`):**
   - `_load_xcaf_solids` (`302-335`) does not resolve multi-level XCAF reference chains or negative-determinant/mirrored `gp_Trsf` locations cleanly, and falls back to open `TopAbs_SHELL` (`249-256`) where volume/intersection assumptions fail.
   - `_detect_holes` (`942-948`) measures axial bounds via `TopAbs_VERTEX` projection; curved/non-planar hole entries without aligned vertices can miscompute hole depth.
   - `_detect_undercuts_and_accessibility` (`1526-1532`) pairs a ceiling with a floor purely by 2D bbox midpoint containment (`cand.bbox.x_min <= rec.center[0] <= cand.bbox.x_max`), which mis-pairs L-shaped/offset cavities or nested cavities.
