"""Gate 10 — Independent 3D Geometric Verifier (`swept_brep_kdtree`) & Heatmap Output."""

from __future__ import annotations

import json
import re
from pathlib import Path

from zerocam.pipeline import compile_rfq
from zerocam.verify.independent_3d_verifier import verify_3d_independent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RFQ_SIMPLE = PROJECT_ROOT / "fixtures" / "rfq_simple_bracket"


def _strip_pocket_operations(gcode_text: str) -> str:
    kept: list[str] = []
    skipping = False
    for line in gcode_text.splitlines():
        upper = line.strip().upper()
        if upper.startswith("(OP: POCKET"):
            skipping = ("CHAMFER" not in upper)
            if skipping:
                continue
        elif upper.startswith("(OP:") and not upper.startswith("(OP: POCKET"):
            if skipping:
                skipping = False
                kept.append("G00 Z10.000")
        elif skipping and upper in ("M09", "M05", "M30"):
            if upper == "M30":
                skipping = False
                kept.extend(["G00 Z10.000", "M09", "M05", line])
            continue
        if not skipping:
            kept.append(line)
    return "\n".join(kept) + "\n"


def _inject_solid_gouge(gcode_text: str, x1: float, y1: float, x2: float, y2: float, z_cut: float) -> str:
    lines = gcode_text.splitlines()
    out: list[str] = []
    injected = False
    for line in lines:
        if not injected and line.strip().startswith("M05"):
            out.extend(
                [
                    "(INJECTED DELIBERATE WALL/FLOOR GOUGE)",
                    f"G00 Z10.000",
                    f"G00 X{x1:.3f} Y{y1:.3f}",
                    f"G01 Z{z_cut:.3f} F250.0",
                    f"G01 X{x2:.3f} Y{y2:.3f} F400.0",
                    "G00 Z15.000",
                ]
            )
            injected = True
        out.append(line)
    assert injected, "Failed to inject gouge before M05"
    return "\n".join(out) + "\n"


def test_independent_3d_passes_and_writes_heatmap(tmp_path: Path) -> None:
    manifest = compile_rfq(RFQ_SIMPLE, output_dir=tmp_path / "simple", use_drex=False)
    assert manifest.status == "completed", manifest.errors
    assert manifest.verifications

    v = manifest.verifications[0]
    assert v.independent_3d is not None
    assert v.independent_3d.passed is True
    assert v.independent_3d.max_gouge_depth_mm <= 0.05

    assert v.deviation_heatmap_path is not None
    heatmap_file = Path(v.deviation_heatmap_path)
    assert heatmap_file.is_file()
    payload = json.loads(heatmap_file.read_text(encoding="utf-8"))
    assert "vertices" in payload
    assert "deviations_mm" in payload


def test_independent_3d_catches_injected_gouge(tmp_path: Path) -> None:
    manifest = compile_rfq(RFQ_SIMPLE, output_dir=tmp_path / "simple_gouge", use_drex=False)
    body = manifest.assembly.bodies[0]  # type: ignore[union-attr]
    orig_nc = Path(manifest.cam_results[0].setups[0].nc_path)

    # Compute an interior point guaranteed to sit inside the solid plate near a corner.
    assert body.mcs_bbox is not None
    x1 = body.mcs_bbox.x_min + 4.0
    x2 = body.mcs_bbox.x_max - 4.0
    y_mid = body.mcs_bbox.y_min + 4.0
    z_cut = body.mcs_bbox.z_min + 2.0

    gouged_nc = tmp_path / "injected_gouge.nc"
    gouged_nc.write_text(
        _inject_solid_gouge(orig_nc.read_text(encoding="utf-8"), x1, y_mid, x2, y_mid, z_cut),
        encoding="utf-8",
    )

    res = verify_3d_independent(
        [gouged_nc],
        stl_path=body.stl_path,
        body=body,
        heatmap_output_path=tmp_path / "gouge_heatmap.json",
    )
    assert res.passed is False, f"Expected injected gouge failure, got {res}"
    assert res.max_gouge_depth_mm >= 0.30, f"Expected max_gouge >= 0.30mm, got {res.max_gouge_depth_mm}"


def test_independent_3d_catches_missing_pocket_pass(tmp_path: Path) -> None:
    manifest = compile_rfq(RFQ_SIMPLE, output_dir=tmp_path / "simple_undercut", use_drex=False)
    body = manifest.assembly.bodies[0]  # type: ignore[union-attr]
    orig_nc = Path(manifest.cam_results[0].setups[0].nc_path)

    stripped_nc = tmp_path / "stripped_pocket.nc"
    stripped_nc.write_text(_strip_pocket_operations(orig_nc.read_text(encoding="utf-8")), encoding="utf-8")

    res = verify_3d_independent(
        [stripped_nc],
        stl_path=body.stl_path,
        body=body,
        heatmap_output_path=tmp_path / "undercut_heatmap.json",
    )
    assert res.passed is False, f"Expected missing pocket pass failure, got {res}"
    assert res.max_undercut_excess_mm >= 1.0, (
        f"Expected max_undercut_excess >= 1.0mm, got {res.max_undercut_excess_mm}"
    )
