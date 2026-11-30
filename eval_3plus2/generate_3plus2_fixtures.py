"""Independent 3+2 Indexed 5-Axis Holdout Fixture Generator.

Strictly isolated from `zerocam/` internals (imports only cadquery, OCP, math, json, shutil, pathlib).

Generates 5 holdout STEP fixtures under `eval_3plus2/fixtures/`:
1. sk08_shaft_support.step          (orthogonal 3-face +Z, +X, +Y; 1-clamping 3+2)
2. angled_manifold_45deg.step       (+Z pocket/holes + 45-deg tilted port face)
3. valve_block_5sided.step          (5-sided +Z, +X, -X, +Y, -Y valve block)
4. compound_bracket.step            (30-deg tilted pad + compound B=35/C=45 pad)
5. trapped_5axis_impeller_hub.step  (negative control: internal undercut -> DFM reject)
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

ROOT = Path(__file__).resolve().parent.parent
FIX_DIR = Path(__file__).resolve().parent / "fixtures"


def _solid_metrics(wp: cq.Workplane) -> dict:
    shape = wp.val().wrapped
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol = float(props.Mass())
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return {
        "volume_mm3": round(vol, 3),
        "bbox": {
            "xmin": round(xmin, 3),
            "xmax": round(xmax, 3),
            "ymin": round(ymin, 3),
            "ymax": round(ymax, 3),
            "zmin": round(zmin, 3),
            "zmax": round(zmax, 3),
            "dx": round(xmax - xmin, 3),
            "dy": round(ymax - ymin, 3),
            "dz": round(zmax - zmin, 3),
        },
    }


def _build_angled_manifold_45deg() -> cq.Workplane:
    # 80x60x35 mm block centered XY, Z in [-35, 0]
    blk = cq.Workplane("XY").box(80, 60, 35, centered=(True, True, False)).translate((0, 0, -35))

    # Cut 45-deg chamfered/tilted face on +X/+Z edge: plane passes through (18, 0, 0) with normal (1, 0, 1)/sqrt(2)
    # Using a rotated box cutter above the 45-deg plane
    cutter_45 = (
        cq.Workplane("XY")
        .box(60, 80, 40, centered=(True, True, False))
        .translate((0, 0, 0))
        .rotate((0, 0, 0), (0, 1, 0), 45)
        .translate((22, 0, -6))
    )
    part = blk.cut(cutter_45)

    # Top +Z pocket (40x26x8mm R5) shifted to -X so it doesn't collide with 45-deg face
    part = (
        part.faces(">Z")
        .workplane()
        .center(-16, 0)
        .rect(32, 26)
        .cutBlind(-8)
    )
    # Fillet vertical pocket corners? Keep clean or fillet inner edges if simple; also 2 top holes Ø6x12mm
    part = (
        part.faces(">Z")
        .workplane()
        .pushPoints([(-30, -20), (-30, 20)])
        .hole(6.0, 12.0)
    )

    # 2 perpendicular drilled ports (Ø6x14mm) + Ø14x3mm counterbore on the 45-deg plane
    plane_45 = cq.Plane(origin=(22, 0, -6), xDir=(math.cos(math.radians(45)), 0, -math.sin(math.radians(45))), normal=(math.sin(math.radians(45)), 0, math.cos(math.radians(45))))
    part = (
        part.workplane(offset=0)
    )
    wp45 = cq.Workplane(plane_45)
    cbore = wp45.pushPoints([(0, -10), (0, 10)]).circle(7.0).extrude(-3.0)
    # Re-create clean cylinders and cut
    c1 = cq.Solid.makeCylinder(3.0, 16.0, cq.Vector(22, -10, -6), cq.Vector(-math.sin(math.radians(45)), 0, -math.cos(math.radians(45))))
    c2 = cq.Solid.makeCylinder(3.0, 16.0, cq.Vector(22, 10, -6), cq.Vector(-math.sin(math.radians(45)), 0, -math.cos(math.radians(45))))
    cb1 = cq.Solid.makeCylinder(7.0, 5.0, cq.Vector(22 + 2.0 * math.sin(math.radians(45)), -10, -6 + 2.0 * math.cos(math.radians(45))), cq.Vector(-math.sin(math.radians(45)), 0, -math.cos(math.radians(45))))
    cb2 = cq.Solid.makeCylinder(7.0, 5.0, cq.Vector(22 + 2.0 * math.sin(math.radians(45)), 10, -6 + 2.0 * math.cos(math.radians(45))), cq.Vector(-math.sin(math.radians(45)), 0, -math.cos(math.radians(45))))
    for s in (c1, c2, cb1, cb2):
        part = part.cut(cq.Workplane("XY").newObject([s]))
    return part


def _build_valve_block_5sided() -> cq.Workplane:
    # 70x70x45 mm block, Z in [-45, 0]
    part = cq.Workplane("XY").box(70, 70, 45, centered=(True, True, False)).translate((0, 0, -45))
    # +Z pocket 36x36x8 mm + 4 corner holes Ø5x12 mm
    part = part.faces(">Z").workplane().rect(36, 36).cutBlind(-8)
    part = part.faces(">Z").workplane().pushPoints([(-26, -26), (26, -26), (26, 26), (-26, 26)]).hole(5.0, 12.0)
    # 4 side ports (+X, -X, +Y, -Y) Ø10x14 mm with Ø18x2 mm spotface
    for face_sel in (">X", "<X", ">Y", "<Y"):
        part = part.faces(face_sel).workplane().center(0, 4).cboreHole(10.0, 18.0, 2.0, 14.0)
    return part


def _build_compound_bracket() -> cq.Workplane:
    # 90x65x40 mm block, Z in [-40, 0]
    part = cq.Workplane("XY").box(90, 65, 40, centered=(True, True, False)).translate((0, 0, -40))

    # 30-deg tilted pad on +X/+Z
    n30 = (math.sin(math.radians(30)), 0.0, math.cos(math.radians(30)))
    c30 = (
        cq.Workplane("XY")
        .box(70, 80, 40, centered=(True, True, False))
        .rotate((0, 0, 0), (0, 1, 0), 30)
        .translate((26, 0, -4))
    )
    part = part.cut(c30)
    for y_off in (-14.0, 14.0):
        cyl = cq.Solid.makeCylinder(
            3.0, 14.0,
            cq.Vector(26 + 1.0 * n30[0], y_off, -4 + 1.0 * n30[2]),
            cq.Vector(-n30[0], -n30[1], -n30[2]),
        )
        part = part.cut(cq.Workplane("XY").newObject([cyl]))

    # Compound-angle pad on -X/+Y/+Z (B=35 deg, C=45 deg -> normal)
    b_rad, c_rad = math.radians(35), math.radians(45)
    nc = (-math.sin(b_rad) * math.cos(c_rad), math.sin(b_rad) * math.sin(c_rad), math.cos(b_rad))
    cc = (
        cq.Workplane("XY")
        .box(60, 60, 40, centered=(True, True, False))
        .rotate((0, 0, 0), (0, 1, 0), -35)
        .rotate((0, 0, 0), (0, 0, 1), -45)
        .translate((-26, 18, -5))
    )
    part = part.cut(cc)
    bore = cq.Solid.makeCylinder(
        4.0, 14.0,
        cq.Vector(-26 + 1.0 * nc[0], 18 + 1.0 * nc[1], -5 + 1.0 * nc[2]),
        cq.Vector(-nc[0], -nc[1], -nc[2]),
    )
    part = part.cut(cq.Workplane("XY").newObject([bore]))
    return part


def main() -> None:
    FIX_DIR.mkdir(parents=True, exist_ok=True)

    sk08_src = ROOT / "fixtures" / "external_unseen" / "freecad_sk08_shaft_support.step"
    impeller_src = ROOT / "fixtures" / "rfq_realworld_gauntlet" / "trapped_5axis_impeller_hub.step"

    shutil.copy2(sk08_src, FIX_DIR / "sk08_shaft_support.step")
    shutil.copy2(impeller_src, FIX_DIR / "trapped_5axis_impeller_hub.step")

    angled = _build_angled_manifold_45deg()
    cq.exporters.export(angled, str(FIX_DIR / "angled_manifold_45deg.step"))

    valve = _build_valve_block_5sided()
    cq.exporters.export(valve, str(FIX_DIR / "valve_block_5sided.step"))

    comp = _build_compound_bracket()
    cq.exporters.export(comp, str(FIX_DIR / "compound_bracket.step"))

    specs = [
        {
            "id": "sk08_shaft_support",
            "step_file": "sk08_shaft_support.step",
            "expected_machinable_3plus2": True,
            "expected_orientations": ["+Z", "+X", "+Y"],
            "tolerance_mm": 0.025,
            "rfq_text": "RFQ: Machine sk08_shaft_support.step in AL6061-T6 using 3+2 indexed 5-axis in a single vise clamping. Qty 10. General tolerance +/-0.025mm.\n",
        },
        {
            "id": "angled_manifold_45deg",
            "step_file": "angled_manifold_45deg.step",
            "expected_machinable_3plus2": True,
            "expected_orientations": ["+Z", "B45_C0"],
            "tolerance_mm": 0.025,
            "rfq_text": "RFQ: Machine angled_manifold_45deg.step in AL6061-T6 using 3+2 indexed 5-axis in a single clamping. Qty 10. Tolerance +/-0.025mm.\n",
        },
        {
            "id": "valve_block_5sided",
            "step_file": "valve_block_5sided.step",
            "expected_machinable_3plus2": True,
            "expected_orientations": ["+Z", "+X", "-X", "+Y", "-Y"],
            "tolerance_mm": 0.025,
            "rfq_text": "RFQ: Machine valve_block_5sided.step in AL6061-T6 using 3+2 indexed 5-axis in a single clamping. Qty 10. Tolerance +/-0.025mm.\n",
        },
        {
            "id": "compound_bracket",
            "step_file": "compound_bracket.step",
            "expected_machinable_3plus2": True,
            "expected_orientations": ["+Z", "B30_C0", "B35_C45"],
            "tolerance_mm": 0.025,
            "rfq_text": "RFQ: Machine compound_bracket.step in AL6061-T6 using 3+2 indexed 5-axis in a single clamping. Qty 10. Tolerance +/-0.025mm.\n",
        },
        {
            "id": "trapped_5axis_impeller_hub",
            "step_file": "trapped_5axis_impeller_hub.step",
            "expected_machinable_3plus2": False,
            "expected_orientations": [],
            "tolerance_mm": 0.025,
            "rfq_text": "RFQ: Evaluate trapped_5axis_impeller_hub.step in AL6061-T6 for 3+2 indexed 5-axis machining. Qty 10. Reject if internal undercut cannot be reached.\n",
        },
    ]

    truth = {}
    for spec in specs:
        step_p = FIX_DIR / spec["step_file"]
        loaded = cq.importers.importStep(str(step_p))
        metrics = _solid_metrics(loaded)
        assert metrics["volume_mm3"] > 100.0, f"Invalid solid volume for {spec['step_file']}"
        (FIX_DIR / f"{spec['id']}_rfq.txt").write_text(spec["rfq_text"], encoding="utf-8")
        truth[spec["id"]] = {**spec, **metrics}

    (FIX_DIR / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(f"Generated 5 holdout STEP fixtures in {FIX_DIR}:")
    for k, v in truth.items():
        print(f"  {k}: vol={v['volume_mm3']} mm3, bbox={v['bbox']['dx']}x{v['bbox']['dy']}x{v['bbox']['dz']} mm, 3+2={v['expected_machinable_3plus2']}")


if __name__ == "__main__":
    main()
