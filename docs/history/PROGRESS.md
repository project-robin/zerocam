# Zero-CAM — Autonomous Multi-Body Manufacturing Compiler Progress

## Environment & Smoke Checks
- [x] Inspect workspace, OS (`Linux x86_64`), Python (`uv` + Python 3.12), Node/pnpm (`node v26.8.2`, `pnpm 11.1.1`), `.env` keys (`NACE_API_KEY`, `NACE_BASE_URL`)
- [x] Verify `GET https://console.nace.ai/v1/models` returns `200` and includes `drex-max-v1.1`
- [x] Reproducible `.venv` with `cadquery`, `shapely`, `ezdxf`, `numpy`, `fastapi`, `uvicorn`, `httpx`, `pillow`, `reportlab`, `pytest`, `pydantic`

## Milestones
- [x] **Foundation & Contracts**: `pyproject.toml`, `.gitignore`, `zerocam/models.py`, `zerocam/config.py`, `zerocam/rfq_parser.py`, `zerocam/pipeline.py`
- [x] **Fixtures Generator (`scripts/generate_fixtures.py`)**:
  - [x] `fixtures/rfq_simple_bracket/` (STEP + RFQ email + 2D drawing PNG)
  - [x] `fixtures/rfq_brutal_assembly/` (4-body XCAF STEP: `manifold_block`, `drive_shaft`, `mounting_plate`, `dfm_trap_housing` + messy conflicting RFQ + `drawing_manifold.png` with image-only tolerances/taps/Ra)
  - [x] `fixtures/adversarial_gcode/` (`rapid_crash.nc`, `part_gouge.nc`, `physics_overload.nc`, `empty_noop.nc`)
  - [x] Optional real-world STEP samples (`scripts/fetch_sample_cads.py` -> `fixtures/rfq_external_sample/`)
- [x] **Module A — STEP B-Rep Analyzer (`zerocam/cad/`)**:
  - [x] XCAF multi-body reader (`STEPCAFControl_Reader` / `MDTV-XCAF`) preserving names, placements, solids
  - [x] B-Rep volume, area, bbox, COM, OBB, face/surface classification, holes/counterbores, pockets & depth-to-radius ratio, rotational symmetry, sheet-metal detector, multi-setup accessibility & undercuts
  - [x] Per-part STL export + multi-view orthographic/isometric PNG renderer (`Image 1` <= 1024px)
- [x] **Module B — Drex Max v1.1 Client & Policy Engine (`zerocam/decision/`)**:
  - [x] Async/sync `POST /v1/systemone` client for `drex-max-v1.1` with strict payload bounds (<6k tokens, <=8 images <=1024px, <4MiB, plain-string criteria), retries (`429/503/504/529`), fail-fast (`401/402/422`), telemetry
  - [x] Deterministic Policy Layer combining B-Rep invariants + Drex calibrated probabilities, DFM escalations, and 2D drawing callout injection
- [x] **Module C — Deterministic CAM & G-Code Compiler (`zerocam/cam/`)**:
  - [x] `tool_library.json` and `materials.json` engineering databases
  - [x] 3-axis mill compiler (facing, `shapely` island-aware pocket clearing with helical plunge, contouring, drilling/counterboring, multi-setup `OP10_TOP.nc` / `OP20_BOTTOM.nc`)
  - [x] 2-axis lathe compiler (`G18` XZ diameter mode facing, roughing, finishing, bore, parting)
  - [x] Sheet metal compiler (`ezdxf` 2D DXF + laser G-code with lead-ins and kerf compensation)
  - [x] Unmachinable `dfm_rejection.json` output
- [x] **Module D — Independent Physics & Voxel Verifier (`zerocam/verify/`)**:
  - [x] Standalone strict RS-274 G-code parser (decoupled from generator)
  - [x] 3D NumPy voxel stock/target/fixture simulator (`RAPID_COLLISION`, `FIXTURE_COLLISION`, `PART_GOUGE`, `INCOMPLETE_MACHINING`)
  - [x] Cutting physics verifier (MRR, $F_t$, spindle power $P$, torque, cantilevered deflection $\delta$, machine limits)
  - [x] Closed-loop auto-repair loop (max 3 iterations) + `verification_report.json`
- [x] **Module E — Raw-Bar Nesting & Binding Quote Engine (`zerocam/quote/`)**:
  - [x] Commercial stock matching, kerf/facing allowance, multi-part nesting efficiency & scrap %
  - [x] G-code motion-profile cycle time calculation
  - [x] `quote.json` & `quote.md` with qty breaks (`1, 10, 50, 100`), Drex trace, Verification Proof Certificate hash
- [x] **Module F — CLI, FastAPI Backend & 3D Web Workbench (`zerocam/cli.py`, `zerocam/server.py`, `web/`)**:
  - [x] `zerocam compile` and `zerocam verify` CLI entrypoints
  - [x] FastAPI backend (`/api/health`, `/api/fixtures`, `/api/compile`, `/api/artifacts/...`)
  - [x] React/Three.js CAD/CAM workbench (`#0E1116` precision engineering UI, 3D assembly/stock/animated G-code viewer, Drex probability traces, physics charts, quote & `.nc` download)
- [x] **Documentation (`README.md`)**: Run commands, sample output, limitations & assumptions

## Evaluation & Test Gates (Definition of Done)
- [x] **Gate 1 — B-Rep Geometry Extraction** (`tests/test_cad_analysis.py`)
- [x] **Gate 2 — Adversarial Verifier Proof** (`tests/test_verifier_adversarial.py`)
- [x] **Gate 3 — Live Drex Max v1.1 Multimodal Eval** (`tests/test_drex_live.py`)
- [x] **Gate 4 — End-to-End CAM Compilation, Closed-Loop Repair & Verification** (`tests/test_e2e_compile.py`)
- [x] **Gate 5 — Binding Quote & Web UI Smoke Eval** (`tests/test_quote_and_ui.py`)
- [x] **Master Suite (`./scripts/run_full_eval.sh`)** exits `0` from a clean shell with 100% pass rate

## Phase 2 — Real-World Geometry, Physics & Pipeline Hardening
- [x] **Step 1 — Forensic Self-Audit (`PHASE2_AUDIT.md`)**: Root-cause audit of voxel completeness, quoting `G99` vs `G95` feedrate unit bug (`1,408.57s` vs `430.53s`), `manifold_block` cycle-time drivers (`666.98s`), live Drex multimodal WITH/WITHOUT `drawing_manifold.png` diff (12 of 13 `injected_cam_modifiers` unread by `mill_3axis.py`, missing `G84`/boring), and CAD analyzer real-world failure modes + `pygcode` RS-274 checks
- [x] **Step 2 — Real-World Gauntlet Fixtures & External Unseen STEPs**: `fixtures/rfq_realworld_gauntlet/` (`rotated_l_bracket`, 2-setup `+Z/-Z` `dual_setup_valve_body`, 90° off-axis `flanged_pump_shaft`, `irregular_gusset_plate`, 45°+dovetail `trapped_5axis_impeller_hub`) + `fixtures/external_unseen/` (Open-source FreeCAD CC-BY-3.0 `freecad_sk08_shaft_support`, `freecad_l_bracket_5hole`, `5913K61` mounted bearing assembly, `6435K12` shaft collar)
- [x] **Step 3 — CAD B-Rep Robustness Overhaul (`zerocam/cad/`)**: Rigid OBB/axis reorientation (`BodyFeatures.mcs_rotation_matrix`), angled 5-axis hole detection (`HoleFeature.is_angled`, `tilt_from_cardinal_deg`), 3D floor fillet (`Torus`) & chamfer (`Cone`) pocket recovery, conical dovetail & bearing raceway undercut checks, exact `outer_contour_2d`, boss `island_z_tops` / open decks, and monotonic rotated lathe step extraction
- [x] **Step 4 — CAM, Quoting & RS-274 Compliance Fixes (`zerocam/cam/`, `zerocam/decision/`, `zerocam/quote/`)**: Emitted `G95` mm/rev lathe code without `Y` in `G18 G83`, calibrated Machinery's Handbook speeds/feeds in `materials.json`/`tool_library.json`, sanitized `(...)` -> `[...]` comments, wired Drex multimodal CAM mutations (`SPRING PASS` + `0.008mm` deflection limit, `0.10mm` `Ra 0.8` face/floor skims, `M4..M10` tap drill + `G03` helical thread milling, `SetupProgram.cam_mutations`), milled true `outer_contour_2d` + `OP10_TOP`/`OP20_BOTTOM` flip setups, fixed `quoting.py` `G95`/`G99`/`S` parsing, and removed hidden `0.925` `mach_efficiency` (`$85/$95/$120` rates + `$75/hr` setup)
- [x] **Step 5 — Verifier Tightening & Third-Party Validator (`zerocam/verify/`)**: Added adaptive `<=0.4mm` voxel resolution, Shapely polygon cavity floor clearance, true 180° X-flip chained 2-setup simulation (`simulate_2setup_flip_voxel`), off-axis lathe orientation, sheet-metal lead-in stripping with real `expected_removable_volume_mm3`/`removed_volume_mm3`, `0.008mm` tight-tol deflection cap, and independent `pygcode>=0.2.1` validation (`zerocam/verify/third_party_validator.py`)
- [x] **Step 6 — Phase 2 End-to-End Gauntlet, External CLI & Evaluation Report**: Verified Gates 1–8 (`94 / 94` passed in `218.70s` + `411ms` web build via `./scripts/run_full_eval.sh`), `.venv/bin/zerocam eval-external fixtures/rfq_realworld_gauntlet` (exit `0`: 4/4 verified PASS + 1 DFM rejected, 5/5 `pygcode` PASS), `.venv/bin/zerocam eval-external fixtures/external_unseen` (exit `0`: 2/2 verified PASS + 8 DFM rejected across 10 bodies, 2/2 `pygcode` PASS), and updated `ZEROCAM_EVALUATION_REPORT.html` with verified Phase 2 metrics
