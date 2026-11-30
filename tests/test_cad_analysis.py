"""Gate 1 — Deterministic Multi-Body STEP B-Rep Extraction Verification."""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import pytest
from PIL import Image

from zerocam.cad import analyze_step_file

REPO_ROOT = Path(__file__).resolve().parent.parent
SIMPLE_BRACKET_STEP = REPO_ROOT / "fixtures" / "rfq_simple_bracket" / "simple_bracket.step"
BRUTAL_ASSEMBLY_STEP = REPO_ROOT / "fixtures" / "rfq_brutal_assembly" / "brutal_assembly.step"


# ---------------------------------------------------------------------------
# Independent CadQuery Ground Truth Builders
# ---------------------------------------------------------------------------


def _gt_simple_bracket() -> cq.Workplane:
    bracket = (
        cq.Workplane("XY")
        .box(100.0, 60.0, 20.0, centered=(True, True, False))
        .translate((0.0, 0.0, -20.0))
    )
    pocket_tool = (
        cq.Workplane("XY")
        .box(60.0, 30.0, 10.0, centered=(True, True, False))
        .translate((0.0, 0.0, -8.0))
        .edges("|Z")
        .fillet(5.0)
    )
    bracket = bracket.cut(pocket_tool)

    for sx in (-40.0, 40.0):
        for sy in (-20.0, 20.0):
            bracket = bracket.cut(
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.0)
                .extrude(24.0)
                .translate((0.0, 0.0, -22.0))
            )

    for sx in (-38.0, 38.0):
        cbore = (
            cq.Workplane("XY")
            .center(sx, 0.0)
            .circle(5.0)
            .extrude(7.0)
            .translate((0.0, 0.0, -5.0))
        )
        thru = (
            cq.Workplane("XY")
            .center(sx, 0.0)
            .circle(3.0)
            .extrude(24.0)
            .translate((0.0, 0.0, -22.0))
        )
        bracket = bracket.cut(cbore).cut(thru)
    return bracket


def _gt_manifold_block() -> cq.Workplane:
    block = (
        cq.Workplane("XY")
        .box(80.0, 60.0, 25.0, centered=(True, True, False))
        .translate((0.0, 0.0, -25.0))
    )
    outer = (
        cq.Workplane("XY")
        .box(44.0, 32.0, 8.0, centered=(True, True, False))
        .translate((0.0, 0.0, -6.0))
        .edges("|Z")
        .fillet(5.0)
    )
    inner = (
        cq.Workplane("XY")
        .box(24.0, 16.0, 14.0, centered=(True, True, False))
        .translate((0.0, 0.0, -12.0))
        .edges("|Z")
        .fillet(4.0)
    )
    block = block.cut(outer).cut(inner)
    for sx in (-31.0, 31.0):
        for sy in (-22.0, 22.0):
            block = block.cut(
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.0)
                .extrude(29.0)
                .translate((0.0, 0.0, -27.0))
            )
    return block


def _gt_drive_shaft() -> cq.Workplane:
    base = cq.Workplane("XY").circle(15.0).extrude(30.0)
    mid = cq.Workplane("XY").circle(10.0).extrude(35.0).translate((0.0, 0.0, 30.0))
    nose = cq.Workplane("XY").circle(6.0).extrude(25.0).translate((0.0, 0.0, 65.0))
    shaft = base.union(mid).union(nose)
    bore = cq.Workplane("XY").circle(3.0).extrude(94.0).translate((0.0, 0.0, -2.0))
    return shaft.cut(bore)


def _gt_mounting_plate() -> cq.Workplane:
    plate = (
        cq.Workplane("XY")
        .box(140.0, 90.0, 3.0, centered=(True, True, False))
        .translate((0.0, 0.0, -3.0))
    )
    cutout = (
        cq.Workplane("XY")
        .box(50.0, 30.0, 7.0, centered=(True, True, False))
        .translate((0.0, 0.0, -5.0))
    )
    plate = plate.cut(cutout)
    for sx in (-55.0, 55.0):
        for sy in (-30.0, 30.0):
            plate = plate.cut(
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(4.0)
                .extrude(7.0)
                .translate((0.0, 0.0, -5.0))
            )
    return plate


def _gt_dfm_trap_housing() -> cq.Workplane:
    housing = (
        cq.Workplane("XY")
        .box(70.0, 50.0, 40.0, centered=(True, True, False))
        .translate((0.0, 0.0, -40.0))
    )
    slot = (
        cq.Workplane("XY")
        .box(2.0, 24.0, 32.0, centered=(True, True, False))
        .translate((-17.0, 0.0, -30.0))
        .edges("|Z")
        .fillet(0.5)
    )
    neck = (
        cq.Workplane("XY")
        .box(10.0, 10.0, 11.0, centered=(True, True, False))
        .translate((15.0, 0.0, -9.0))
        .edges("|Z")
        .fillet(2.0)
    )
    cavity = (
        cq.Workplane("XY")
        .box(22.0, 22.0, 16.0, centered=(True, True, False))
        .translate((15.0, 0.0, -24.0))
        .edges("|Z")
        .fillet(3.0)
    )
    return housing.cut(slot).cut(neck.union(cavity))


def _assert_close_rel(actual: float, expected: float, rel_tol: float = 0.005, label: str = "") -> None:
    diff = abs(actual - expected)
    allowed = abs(expected) * rel_tol
    assert diff <= allowed, f"{label}: actual={actual}, expected={expected}, rel_diff={diff / max(1e-9, abs(expected)):.6f}"


# ---------------------------------------------------------------------------
# Module-scoped analysis fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def simple_bracket_analysis(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("cad_simple_bracket")
    return analyze_step_file(SIMPLE_BRACKET_STEP, output_dir=out_dir)


@pytest.fixture(scope="module")
def brutal_assembly_analysis(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("cad_brutal_assembly")
    return analyze_step_file(BRUTAL_ASSEMBLY_STEP, output_dir=out_dir)


# ---------------------------------------------------------------------------
# Gate 1 Tests
# ---------------------------------------------------------------------------


def test_brutal_assembly_xcaf_exact_4_named_bodies(brutal_assembly_analysis) -> None:
    expected_names = ["manifold_block", "drive_shaft", "mounting_plate", "dfm_trap_housing"]
    assert brutal_assembly_analysis.body_count == 4
    assert len(brutal_assembly_analysis.bodies) == 4
    actual_names = [b.name for b in brutal_assembly_analysis.bodies]
    assert len(set(actual_names)) == 4
    assert set(actual_names) == set(expected_names)
    body_ids = [b.body_id for b in brutal_assembly_analysis.bodies]
    assert len(set(body_ids)) == 4


def test_simple_bracket_volume_bbox_and_mcs_ground_truth(simple_bracket_analysis) -> None:
    assert simple_bracket_analysis.body_count == 1
    body = simple_bracket_analysis.bodies[0]
    assert body.name == "simple_bracket"

    gt_solid = _gt_simple_bracket().val()
    gt_vol = gt_solid.Volume()
    gt_bb = gt_solid.BoundingBox()

    _assert_close_rel(body.volume_mm3, gt_vol, rel_tol=0.005, label="simple_bracket volume")
    _assert_close_rel(body.bbox.dx, gt_bb.xlen, rel_tol=0.005, label="simple_bracket dx")
    _assert_close_rel(body.bbox.dy, gt_bb.ylen, rel_tol=0.005, label="simple_bracket dy")
    _assert_close_rel(body.bbox.dz, gt_bb.zlen, rel_tol=0.005, label="simple_bracket dz")

    assert body.mcs_bbox is not None
    assert body.mcs_bbox.x_min == pytest.approx(-50.0, abs=0.05)
    assert body.mcs_bbox.x_max == pytest.approx(50.0, abs=0.05)
    assert body.mcs_bbox.y_min == pytest.approx(-30.0, abs=0.05)
    assert body.mcs_bbox.y_max == pytest.approx(30.0, abs=0.05)
    assert body.mcs_bbox.z_max == pytest.approx(0.0, abs=0.01)
    assert body.mcs_bbox.z_min == pytest.approx(-20.0, abs=0.05)


def test_brutal_assembly_volumes_and_bboxes_match_ground_truth(brutal_assembly_analysis) -> None:
    gt_builders = {
        "manifold_block": _gt_manifold_block,
        "drive_shaft": _gt_drive_shaft,
        "mounting_plate": _gt_mounting_plate,
        "dfm_trap_housing": _gt_dfm_trap_housing,
    }
    by_name = {b.name: b for b in brutal_assembly_analysis.bodies}

    for name, builder in gt_builders.items():
        body = by_name[name]
        gt_solid = builder().val()
        gt_vol = gt_solid.Volume()
        gt_bb = gt_solid.BoundingBox()

        _assert_close_rel(body.volume_mm3, gt_vol, rel_tol=0.005, label=f"{name} volume")
        _assert_close_rel(body.bbox.dx, gt_bb.xlen, rel_tol=0.005, label=f"{name} dx")
        _assert_close_rel(body.bbox.dy, gt_bb.ylen, rel_tol=0.005, label=f"{name} dy")
        _assert_close_rel(body.bbox.dz, gt_bb.zlen, rel_tol=0.005, label=f"{name} dz")

        assert body.mcs_bbox is not None
        assert body.mcs_bbox.z_max == pytest.approx(0.0, abs=0.01)
        assert body.mcs_bbox.z_min == pytest.approx(-body.bbox.dz, abs=0.05)
        assert body.mcs_bbox.x_min == pytest.approx(-body.mcs_bbox.x_max, abs=0.05)
        assert body.mcs_bbox.y_min == pytest.approx(-body.mcs_bbox.y_max, abs=0.05)


def test_simple_bracket_exact_holes_counterbores_and_pocket(simple_bracket_analysis) -> None:
    body = simple_bracket_analysis.bodies[0]

    # Exact hole count: 4x Ø6mm simple through + 2x Ø10mm/Ø6mm counterbores
    assert len(body.holes) == 6
    simple_holes = [h for h in body.holes if h.hole_type == "simple"]
    cbore_holes = [h for h in body.holes if h.hole_type == "counterbore"]

    assert len(simple_holes) == 4
    for h in simple_holes:
        assert h.is_through is True
        assert h.diameter_mm == pytest.approx(6.0, abs=0.05)
        assert h.depth_mm == pytest.approx(20.0, abs=0.1)

    assert len(cbore_holes) == 2
    for h in cbore_holes:
        assert h.is_through is True
        assert h.diameter_mm == pytest.approx(6.0, abs=0.05)
        assert h.counterbore_diameter_mm == pytest.approx(10.0, abs=0.05)
        assert h.counterbore_depth_mm == pytest.approx(5.0, abs=0.1)
        assert h.depth_mm == pytest.approx(20.0, abs=0.1)

    # Exact pocket: 60x30x8.0mm deep, R5
    assert len(body.pockets) == 1
    pocket = body.pockets[0]
    assert pocket.depth_mm == pytest.approx(8.0, abs=0.1)
    assert sorted([pocket.width_mm, pocket.length_mm]) == pytest.approx([30.0, 60.0], abs=0.2)
    assert pocket.min_corner_radius_mm == pytest.approx(5.0, abs=0.1)
    assert body.undercuts == []
    assert body.requires_multi_setup is False


def test_brutal_assembly_feature_detection(brutal_assembly_analysis) -> None:
    by_name = {b.name: b for b in brutal_assembly_analysis.bodies}

    # 1. manifold_block: 4x Ø6mm through holes + stepped pocket (6mm & 12mm levels)
    manifold = by_name["manifold_block"]
    assert len(manifold.holes) == 4
    assert all(h.is_through and h.diameter_mm == pytest.approx(6.0, abs=0.05) for h in manifold.holes)
    assert len(manifold.pockets) == 2
    assert all(p.is_stepped for p in manifold.pockets)
    assert min(p.z_bottom for p in manifold.pockets) == pytest.approx(-12.0, abs=0.1)
    assert manifold.undercuts == []

    # 2. drive_shaft: high rotational symmetry >= 0.85, stepped lathe profile, central bore
    shaft = by_name["drive_shaft"]
    assert shaft.rotational_symmetry_score >= 0.85
    assert shaft.is_rotationally_symmetric is True
    assert shaft.rotational_axis is not None
    assert abs(shaft.rotational_axis[2]) >= 0.99
    assert len(shaft.lathe_profile_radii_mm) >= 3
    radii_present = {round(r, 1) for _, r in shaft.lathe_profile_radii_mm}
    assert {6.0, 10.0, 15.0}.issubset(radii_present)
    assert any(h.is_through and h.diameter_mm == pytest.approx(6.0, abs=0.05) for h in shaft.holes)

    # 3. mounting_plate: sheet metal 3.0mm, 4x Ø8 holes, 1 inner cutout
    plate = by_name["mounting_plate"]
    assert plate.sheet_metal.is_sheet_metal is True
    assert plate.sheet_metal.thickness_mm == pytest.approx(3.0, abs=0.05)
    assert len(plate.sheet_metal.hole_cutouts) == 4
    assert all(h.diameter_mm == pytest.approx(8.0, abs=0.05) for h in plate.sheet_metal.hole_cutouts)
    assert len(plate.sheet_metal.inner_cutouts_2d) == 1
    assert len(plate.sheet_metal.outer_contour_2d) >= 4

    # 4. dfm_trap_housing: extreme depth-to-radius (>6:1, ~60:1) AND undercut
    trap = by_name["dfm_trap_housing"]
    assert trap.max_depth_to_radius_ratio is not None
    assert trap.max_depth_to_radius_ratio > 6.0
    assert trap.max_depth_to_radius_ratio == pytest.approx(60.0, rel=0.05)
    assert len(trap.undercuts) >= 1
    assert any(u.is_unmachinable_3_axis for u in trap.undercuts)
    assert any("UNDERCUT" in f for f in trap.dfm_geometric_flags)
    assert any("DEPTH_TO_RADIUS" in f for f in trap.dfm_geometric_flags)


def test_cad_artifacts_stl_and_multiview_png(simple_bracket_analysis, brutal_assembly_analysis) -> None:
    all_bodies = list(simple_bracket_analysis.bodies) + list(brutal_assembly_analysis.bodies)
    for body in all_bodies:
        assert body.stl_path is not None
        stl_file = Path(body.stl_path)
        assert stl_file.is_file() and stl_file.stat().st_size > 100

        assert body.multiview_png_path is not None
        assert body.render_views.get("multiview") == body.multiview_png_path
        png_file = Path(body.multiview_png_path)
        assert png_file.is_file() and png_file.stat().st_size > 1000
        with Image.open(png_file) as im:
            assert im.width <= 1024
            assert im.height >= 400
