# Frozen 3+2 Indexed 5-Axis Evaluation Suite (`eval_3plus2/`)

This directory is a **tamper-evident, independent judge** for Zero-CAM's 3+2 indexed 5-axis implementation.
It has **zero imports from `zerocam/`** and uses external third-party tools (`rs274` from LinuxCNC and `camsim` from CAMotics) plus OpenCASCADE B-Rep collision checks.

## Contents
- `fixtures/`: 5 holdout STEP parts (`sk08_shaft_support`, `angled_manifold_45deg`, `valve_block_5sided`, `compound_bracket`, and negative control `trapped_5axis_impeller_hub`) + `ground_truth.json`.
- `adversarial_3plus2/`: 8 planted 3+2 crash `.nc` files (`UNSAFE_ROTARY_INDEX`, `ROTARY_LIMIT_EXCEEDED`, `TWP_NOT_CANCELLED`, `HOLDER_COLLISION`, `FIXTURE_COLLISION`, `PART_GOUGE`, `RAPID_COLLISION`, `EMPTY_PROGRAM`) + `reference_good_3plus2.nc`.
- `oracle_3plus2_verify.py`: Standalone verifier (LinuxCNC `rs274` + CAMotics `camsim` + 3D swept holder/vise/part collision oracle).
- `run_eval.py`: Integrity-checked evaluation runner (`sha256sum -c eval_3plus2/SHA256SUMS`).
- `GOAL_PROMPT.md`: Ready-to-paste `/goal` prompt for the implementation agent.
