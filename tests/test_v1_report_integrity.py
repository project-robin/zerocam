"""Gate 12 — Single-Run Evaluation Report Integrity Audit."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DATA_PATH = PROJECT_ROOT / "out" / "v1_eval" / "report_data.json"
JUNIT_PATH = PROJECT_ROOT / "out" / "v1_eval" / "pytest_gates_1_11.xml"
HTML_PATH = PROJECT_ROOT / "ZEROCAM_EVALUATION_REPORT.html"

EXTERNAL_STEPS: tuple[str, ...] = (
    "5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP",
    "6435K12_Clamping_Shaft_Collar.STEP",
    "freecad_2020_corner_bracket.step",
    "freecad_as1_mechanical_assembly.step",
    "freecad_l_bracket_5hole.step",
    "freecad_nema17_sheet_bracket.step",
    "freecad_schenkel_contoured_bracket.step",
    "freecad_sk08_shaft_support.step",
    "freecad_t8_housing_block.step",
    "occt_screw_stepped_shaft.step",
)


def test_report_generated_from_single_clean_run() -> None:
    assert REPORT_DATA_PATH.is_file(), f"Missing {REPORT_DATA_PATH}"
    assert HTML_PATH.is_file(), f"Missing {HTML_PATH}"

    data = json.loads(REPORT_DATA_PATH.read_text(encoding="utf-8"))
    html_text = HTML_PATH.read_text(encoding="utf-8")

    # 1. Exact JUnit XML test count reconciliation
    if JUNIT_PATH.is_file():
        root = ET.parse(JUNIT_PATH).getroot()
        cases = list(root.iter("testcase"))
        passed = sum(
            1
            for tc in cases
            if tc.find("failure") is None and tc.find("error") is None and tc.find("skipped") is None
        )
        assert data["junit"]["total"] == len(cases)
        assert data["junit"]["passed"] == passed
        assert f"{passed} / {len(cases)} Passed" in html_text

    # 2. Consistent live Drex model ID across telemetry, headers, and UI captions
    primary_model = data["drex_telemetry"]["primary_model"]
    assert primary_model.startswith("drex-max")
    assert primary_model in html_text
    if primary_model != "drex-max-v1.1":
        assert "drex-max-v1.1" not in html_text, "Stale drex-max-v1.1 reference leaked into HTML"

    ui_cap = data["ui_caption"]
    brutal_total = float(data["brutal_with"]["quote_total_usd"])
    rotated_total = float(data["gauntlet"]["rotated_l_bracket"]["quote_total_usd"])
    assert abs(float(ui_cap["quote_total_usd"]) - brutal_total) <= 0.05, (
        f"UI screenshot quote ${ui_cap['quote_total_usd']} mismatches Section 3 brutal quote ${brutal_total}"
    )
    assert f"${brutal_total:.2f}" in html_text
    assert f"${rotated_total:.2f}" in html_text

    laser_part = next(
        p
        for p in data["external_unseen"]["parts"]
        if "freecad_l_bracket_5hole" in p.get("step_file", "")
    )
    assert float(laser_part["unit_price_usd"]) <= 30.0
    assert f"${float(laser_part['unit_price_usd']):.2f}" in html_text

    # 3. Fixed manifold_block G-code proof snippets present & bug-free
    mp = data["manifold_proof"]
    assert mp["spring_plunge_feeds_mm_min"]
    assert all(0.0 < f <= 1500.0 for f in mp["spring_plunge_feeds_mm_min"])
    assert mp["thread_min_z_mm"] is not None and float(mp["thread_min_z_mm"]) <= -22.5
    assert mp["thread_tool_flute_length_mm"] == 28.0, f"Expected T37 flute length 28.0mm, got {mp['thread_tool_flute_length_mm']}"
    assert "PROFILE SPRING PASS" in html_text
    assert "HELICAL THREAD MILL" in html_text
    assert "FLUTE_LENGTH=28.0" in mp["thread_mill_snippet"]
    assert "Z-25.000" in mp["thread_mill_snippet"]
    assert f"Z={mp['thread_min_z_mm']}mm" in html_text

    # 4. Embedded Playwright desktop + mobile PNG screenshots (> 5 KB each)
    assert len(re.findall(r"data:image/png;base64,", html_text)) >= 4
    for key in ("desktop_workbench", "desktop_verify_heatmap", "desktop_setup_sheet", "mobile_quote"):
        info = data["screenshots"][key]
        assert Path(info["path"]).is_file()
        assert int(info["bytes"]) > 5000

    # 5. All 10 unseen external STEP files reported + v1.0.1 regression guards
    for step_name in EXTERNAL_STEPS:
        assert step_name in html_text, f"Missing external_unseen file in report: {step_name}"

    ext_parts = data["external_unseen"]["parts"]
    as1_parts = [p for p in ext_parts if "freecad_as1_mechanical_assembly" in p["step_file"]]
    assert len(as1_parts) == 5, f"Expected 5 deduplicated AS1 parts, got {len(as1_parts)}"
    as1_by_name = {p["body_name"]: p for p in as1_parts}
    assert as1_by_name["L-BRACKET"]["instance_count"] == 2
    assert as1_by_name["BOLT"]["process"] == "cots_purchased" and as1_by_name["BOLT"]["instance_count"] == 6
    assert as1_by_name["NUT"]["process"] == "cots_purchased" and as1_by_name["NUT"]["instance_count"] == 8

    bearing = [p for p in ext_parts if "5913K61" in p["step_file"]]
    assert len(bearing) == 1 and bearing[0]["unit_price_usd"] == 18.50

    nema17 = next(p for p in ext_parts if "freecad_nema17_sheet_bracket" in p["step_file"])
    assert nema17["process"] == "unsupported_sheet_metal_bending"

    t8 = next(p for p in ext_parts if "freecad_t8_housing_block" in p["step_file"])
    assert t8["passed"] is True and t8["dfm_rejected"] is False

    sk08 = next(p for p in ext_parts if "freecad_sk08_shaft_support" in p["step_file"])
    collar = next(p for p in ext_parts if p["body_name"] == "6435K12_1")
    assert sk08["cycle_time_sec"] <= 420.0
    assert collar["cycle_time_sec"] <= 420.0

    assert "Completeness" in html_text
    assert "Indep 3D P95" in html_text
    # Ensure COTS / DFM rows render dash instead of PASS in pygcode column
    cots_row_m = re.search(r"<tr><td class='mono'>freecad_nema17_sheet_bracket\.step</td>.*?</tr>", html_text)
    assert cots_row_m is not None
    assert "<td class='mono'>—</td>" in cots_row_m.group(0)
    assert "<td class='mono'>PASS</td>" not in cots_row_m.group(0)
