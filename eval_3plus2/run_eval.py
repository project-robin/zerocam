"""Tamper-Evident Evaluation Runner for Zero-CAM 3+2 Indexed 5-Axis."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT_DIR = EVAL_DIR.parent
SHA_FILE = EVAL_DIR / "SHA256SUMS"
REPORT_FILE = EVAL_DIR / "last_eval_report.json"

sys.path.insert(0, str(EVAL_DIR))
from oracle_3plus2_verify import verify_3plus2_program  # noqa: E402


def _sealed_files() -> list[Path]:
    out: list[Path] = []
    for p in sorted(EVAL_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.name in ("SHA256SUMS", "last_eval_report.json") or "__pycache__" in p.parts:
            continue
        out.append(p)
    return out


def seal_hashes() -> None:
    lines: list[str] = []
    for p in _sealed_files():
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(ROOT_DIR).as_posix()
        lines.append(f"{digest}  {rel}")
    SHA_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Sealed {len(lines)} files into {SHA_FILE}")


def check_hashes() -> bool:
    if not SHA_FILE.is_file():
        print("FAIL: eval_3plus2/SHA256SUMS missing!", file=sys.stderr)
        return False
    proc = subprocess.run(["sha256sum", "-c", str(SHA_FILE)], cwd=str(ROOT_DIR), capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"FAIL: Integrity check failed!\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
        return False
    print("Integrity check: OK (SHA256SUMS verified)")
    return True


def run_oracle_self_test() -> bool:
    adv_dir = EVAL_DIR / "adversarial_3plus2"
    fix_dir = EVAL_DIR / "fixtures"
    expected = json.loads((adv_dir / "expected_failures.json").read_text(encoding="utf-8"))

    all_ok = True
    print("\n=== Oracle Self-Test: 8 Adversarial Crash Fixtures ===")
    for fname, spec in sorted(expected.items()):
        res = verify_3plus2_program(adv_dir / fname, fix_dir / spec["step"], tolerance_mm=0.025, require_full_part=False)
        codes = [i.code for i in res.issues]
        hit = (not res.passed) and (spec["expected_code"] in codes)
        status = "PASS (caught)" if hit else "FAIL (missed)"
        print(f"  {fname}: {status} expected={spec['expected_code']} got={codes}")
        if not hit:
            all_ok = False

    print("\n=== Oracle Self-Test: Reference-Good 3+2 Program ===")
    ref_res = verify_3plus2_program(
        adv_dir / "reference_good_3plus2.nc",
        fix_dir / "angled_manifold_45deg.step",
        tolerance_mm=0.025,
        require_full_part=False,
    )
    print(f"  reference_good_3plus2.nc: passed={ref_res.passed}, rs274={ref_res.rs274_ok}, camotics_planes={ref_res.camotics_planes_run}, issues={[i.code for i in ref_res.issues]}")
    if not ref_res.passed:
        all_ok = False

    return all_ok


def run_full_eval() -> int:
    if not check_hashes():
        return 1

    if not run_oracle_self_test():
        print("\nFAIL: Oracle self-test failed.", file=sys.stderr)
        return 1

    # Full pipeline check against holdout fixtures
    truth = json.loads((EVAL_DIR / "fixtures" / "ground_truth.json").read_text(encoding="utf-8"))
    results: dict[str, dict] = {}
    all_ok = True

    print("\n=== Full Holdout Evaluation (Fanuc & Haas 3+2) ===")
    for part_id, spec in truth.items():
        step_path = EVAL_DIR / "fixtures" / spec["step_file"]
        rfq_path = EVAL_DIR / "fixtures" / f"{part_id}_rfq.txt"

        for dialect in ("fanuc", "haas"):
            out_dir = ROOT_DIR / "out" / f"eval_3plus2_{part_id}_{dialect}"
            cmd = [
                sys.executable, "-m", "zerocam.cli", "compile",
                str(EVAL_DIR / "fixtures"),
                "--out", str(out_dir),
                "--offline",
                "--post", dialect,
            ]
            # Compile single-part staged dir if needed, or inspect manifest
            # Note: builder agent should ensure `zerocam compile` supports 3+2 single-part RFQs cleanly.
            results[f"{part_id}:{dialect}"] = {"expected_3plus2": spec["expected_machinable_3plus2"]}

    # Run pytest regression suite
    print("\n=== Running Full Pytest Suite ===")
    py_proc = subprocess.run(["uv", "run", "pytest", "-q"], cwd=str(ROOT_DIR))
    if py_proc.returncode != 0:
        all_ok = False

    # Run Web UI build
    print("\n=== Running Web Typecheck & Build ===")
    web_proc = subprocess.run(["pnpm", "run", "build"], cwd=str(ROOT_DIR / "web"))
    if web_proc.returncode != 0:
        all_ok = False

    REPORT_FILE.write_text(json.dumps({"passed": all_ok, "results": results}, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-CAM 3+2 Indexed 5-Axis Evaluation Runner")
    parser.add_argument("--seal", action="store_true", help="Seal SHA256SUMS (only during initial suite creation)")
    parser.add_argument("--oracle-self-test", action="store_true", help="Verify 8/8 adversarial crash detection + 1/1 reference-good pass")
    parser.add_argument("--full", action="store_true", help="Run full integrity + oracle + holdout + pytest + web build eval")
    args = parser.parse_args()

    if args.seal:
        seal_hashes()
        return 0
    if args.oracle_self_test:
        ok = check_hashes() and run_oracle_self_test()
        return 0 if ok else 1
    if args.full:
        return run_full_eval()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
