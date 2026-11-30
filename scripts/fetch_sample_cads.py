"""Download verified public-domain/open-source real-world STEP CAD samples.

Downloads into fixtures/rfq_external_sample/ with a minimal rfq_email.txt.
Graceful and non-fatal if offline or if remote download fails.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = REPO_ROOT / "fixtures" / "rfq_external_sample"

SAMPLE_SOURCES: list[tuple[str, str, str]] = [
    (
        "occt_screw.step",
        "https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/data/step/screw.step",
        "OpenCASCADE Technology (OCCT) sample turned screw STEP model",
    ),
    (
        "freecad_schenkel.step",
        "https://raw.githubusercontent.com/FreeCAD/FreeCAD/main/data/examples/Schenkel.stp",
        "FreeCAD official mechanical lever/bracket example (Schenkel.stp)",
    ),
]


def _is_valid_step(data: bytes) -> bool:
    head = data[:512].decode("utf-8", errors="ignore")
    tail = data[-512:].decode("utf-8", errors="ignore")
    return "ISO-10303-21;" in head and "END-ISO-10303-21;" in tail


def fetch_samples(output_dir: Path = EXTERNAL_DIR, timeout_sec: float = 15.0) -> list[Path]:
    """Download sample STEP files into output_dir gracefully without failing when offline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for filename, url, description in SAMPLE_SOURCES:
        dest = output_dir / filename
        if dest.is_file() and dest.stat().st_size > 1000 and _is_valid_step(dest.read_bytes()):
            print(f"[fetch_sample_cads] Cached valid sample: {dest.name} ({dest.stat().st_size} bytes)")
            downloaded.append(dest)
            continue

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Zero-CAM-Fixture-Fetcher/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status != 200:
                    print(f"[fetch_sample_cads] WARN: {url} returned HTTP {resp.status}; skipping.", file=sys.stderr)
                    continue
                payload = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[fetch_sample_cads] WARN: offline or network error fetching {url}: {exc}; skipping.", file=sys.stderr)
            continue

        if not _is_valid_step(payload):
            print(f"[fetch_sample_cads] WARN: downloaded payload from {url} is not valid ISO-10303-21 STEP; skipping.", file=sys.stderr)
            continue

        dest.write_bytes(payload)
        print(f"[fetch_sample_cads] Downloaded {dest.name} ({len(payload)} bytes) - {description}")
        downloaded.append(dest)

    email_path = output_dir / "rfq_email.txt"
    email_text = """Subject: RFQ: External Reference Parts (Qty 10) - 6061-T6 Aluminum

Hello Estimating Team,

Please review the attached open-source reference CAD sample(s) for preliminary DFM and quoting evaluation.

Requirements:
- Quantity: 10 pcs
- Material: 6061-T6 Aluminum (or 304 Stainless Steel for turned hardware)
- Surface Finish: As-machined
- General Tolerances: ISO 2768-m

Best regards,
External Sample Evaluator
"""
    email_path.write_text(email_text, encoding="utf-8")
    return downloaded


def main() -> int:
    downloaded = fetch_samples()
    if not downloaded:
        print("[fetch_sample_cads] No external STEP samples available (offline or skipped); continuing non-fatally.")
    else:
        print(f"[fetch_sample_cads] Ready with {len(downloaded)} verified external STEP file(s) in {EXTERNAL_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
