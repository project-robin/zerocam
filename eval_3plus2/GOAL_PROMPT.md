# Ready-to-Use `/goal` Prompt for 3+2 Indexed 5-Axis

```text
/goal Implement full 3+2 Indexed 5-Axis CNC machining (Fanuc 31i-B5 G68.2/G53.1/G69 and Haas UMC-750 G254/G255), machine-envelope simulation, quoting, and 3D trunnion viewport support in Zero-CAM.

HARD RULES (DO NOT VIOLATE):
- Never modify any file under `eval_3plus2/` or weaken any existing test in `tests/`.
- Every run must pass `sha256sum -c eval_3plus2/SHA256SUMS`.
- Do NOT stop until ALL verification gates below pass 100%:

1. Integrity & Oracle Self-Test: `.venv/bin/python eval_3plus2/run_eval.py --oracle-self-test` exits 0 (8/8 adversarial crash rejections + 1/1 reference-good pass).
2. Existing regression suite: `uv run pytest -q` passes 100% with zero skipped or weakened assertions.
3. Independent 3+2 Oracle (`eval_3plus2/oracle_3plus2_verify.py`): All 4 machinable holdout parts (`sk08_shaft_support`, `angled_manifold_45deg`, `valve_block_5sided`, `compound_bracket`) compiled in both `fanuc` (`G68.2`/`G53.1`/`G69`) and `haas` (`G254`/`G255`) dialects pass Gate 1 (LinuxCNC `rs274`), Gate 2 (CAMotics `camsim` multi-plane cut-solid accuracy), and Gate 3 (0 cutter/holder/collet/vise/trunnion collisions, 0 rotary limit violations, 100% Z-retract before index).
4. Negative Control: `trapped_5axis_impeller_hub.step` is DFM-rejected as unmachinable in 3+2.
5. Zero-CAM Verifier Parity: Zero-CAM's own verifier also rejects all 8/8 crash files in `eval_3plus2/adversarial_3plus2/`.
6. UI + Quoting: `cd web && pnpm run typecheck && pnpm run build` exits 0; 3D viewport shows 3+2 trunnion/setup switching and quote prices 3+2 single-clamping vs. multi-setup 3-axis accurately.
```
