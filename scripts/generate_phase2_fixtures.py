"""Deterministic Phase-2 Real-World Gauntlet fixture generator for Zero-CAM.

Strictly isolated from `zerocam/` internals (imports only cadquery, OCP, math, pathlib, PIL).

Generates under `fixtures/rfq_realworld_gauntlet/`:
1. rotated_l_bracket.step
   - L-shaped curved-flange mounting bracket (~110x80x18mm), 3mm 3D edge fillets,
     1mm chamfers, 3x counterbored holes + 2x alignment holes, rotated (33, -24, 47) deg
     and translated to (412, -188, 95).
2. dual_setup_valve_body.step
   - True 2-sided (+Z and -Z) 6061-T6 hydraulic valve block (90x70x30mm) with top pocket
     (46x30x8mm R5) + 4x top M6-tap blind holes (Ø5.0mm x 14mm) AND bottom O-ring recess
     pocket (36x24x4mm R5 on -Z) + 2x bottom dowel bores (Ø8.0mm x 10mm on -Z).
3. flanged_pump_shaft.step
   - Stepped 304 stainless lathe shaft (Ø42 flange -> Ø26 mid -> Ø16 nose, L=96mm),
     1mm OD chamfers, R1.5mm shoulder fillets, central blind bore (Ø8mm x 30mm from nose),
     exported rotated 90 deg off-axis (along +X) and shifted off origin.
4. irregular_gusset_plate.step
   - 4.0mm mild steel triangular/curved sheet-metal gusset (~150x110x4mm) with rounded
     filleted outer corners and 5 lightening holes (Ø10, Ø12, Ø16, Ø20, Ø24 mm).
5. trapped_5axis_impeller_hub.step
   - Impeller hub with 4x 45-degree angled side holes (Ø8mm) AND an internal dovetail
     undercut cavity (18mm top neck flaring to 34mm internal cavity) triggering 3-axis DFM rejection.

Also generates:
- rfq_email.txt (unambiguous master RFQ email referencing all 5 filenames & specs)
- <stem>_rfq.txt (per-part standalone RFQ specs)
- <stem>_drawing.png (<=1024px wide 2D blueprints for bracket, valve body, gusset, impeller hub)
- flanged_pump_shaft_drawing.pdf (engineering blueprint PDF for lathe shaft)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.gp import gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.XSControl import XSControl_WorkSession
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
GAUNTLET_DIR = REPO_ROOT / "fixtures" / "rfq_realworld_gauntlet"

FONT_REGULAR_CANDIDATES = [
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/open-sans/OpenSans-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
]
FONT_BOLD_CANDIDATES = [
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/open-sans/OpenSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
]
FONT_MONO_BOLD_CANDIDATES = [
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
]


def _load_font(candidates: Iterable[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in candidates:
        path = Path(candidate)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# OCP XCAF STEP Export & Independent Verification
# ---------------------------------------------------------------------------


def _set_label_name(label: TDF_Label, name: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))


def _get_label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def export_single_xcaf_step(
    name: str,
    wp: cq.Workplane,
    output_path: Path,
) -> None:
    """Export a single named solid to STEP via OCP XCAF preserving exact name & MM units."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape_tool.SetAutoNaming_s(False)

    solid = wp.val()
    label = shape_tool.AddShape(solid.wrapped, False)
    _set_label_name(label, name)

    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    Interface_Static.SetCVal_s("write.step.unit", "MM")

    session = XSControl_WorkSession()
    writer = STEPCAFControl_Writer(session, False)
    writer.SetNameMode(True)
    writer.SetColorMode(False)
    writer.SetLayerMode(False)
    writer.SetPropsMode(False)

    ok = writer.Transfer(doc, STEPControl_AsIs)
    if not ok:
        raise RuntimeError(f"STEPCAFControl_Writer.Transfer failed for {output_path}")
    status = writer.Write(str(output_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAFControl_Writer.Write failed for {output_path}: {status}")


def validate_step_file(step_path: Path, expected_name: str) -> dict[str, object]:
    """Verify STEP file loads cleanly in both OCP XCAF and CadQuery as a valid closed solid."""
    raw_head = step_path.read_bytes()[:512].decode("utf-8", errors="ignore")
    if "ISO-10303-21;" not in raw_head:
        raise RuntimeError(f"{step_path.name} missing ISO-10303-21 header")

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAFControl_Reader.ReadFile failed for {step_path}: {status}")
    if not reader.Transfer(doc):
        raise RuntimeError(f"STEPCAFControl_Reader.Transfer failed for {step_path}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free_shapes = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_shapes)
    if free_shapes.Length() != 1:
        raise RuntimeError(f"{step_path.name}: expected 1 free shape, got {free_shapes.Length()}")

    label = free_shapes.Value(1)
    loaded_name = _get_label_name(label)
    if loaded_name != expected_name:
        raise RuntimeError(f"{step_path.name}: expected XCAF name {expected_name!r}, got {loaded_name!r}")

    shape = shape_tool.GetShape_s(label)
    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(exp.Current())
        exp.Next()
    if len(solids) != 1:
        raise RuntimeError(f"{step_path.name}: expected 1 closed solid, got {len(solids)}")

    solid_shape = solids[0]
    checker = BRepCheck_Analyzer(solid_shape)
    if not checker.IsValid():
        raise RuntimeError(f"{step_path.name}: OCP BRepCheck_Analyzer reported invalid solid")

    vprops = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid_shape, vprops)
    volume_mm3 = float(vprops.Mass())
    if volume_mm3 <= 1.0:
        raise RuntimeError(f"{step_path.name}: invalid solid volume {volume_mm3}")

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid_shape, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()

    # Cross-check with CadQuery STEP importer
    cq_loaded = cq.importers.importStep(str(step_path))
    cq_solids = cq_loaded.solids().vals()
    if len(cq_solids) != 1 or not cq_solids[0].isValid():
        raise RuntimeError(f"{step_path.name}: CadQuery importStep solid check failed")

    return {
        "name": loaded_name,
        "volume_mm3": round(volume_mm3, 2),
        "bbox": (
            round(xmax - xmin, 3),
            round(ymax - ymin, 3),
            round(zmax - zmin, 3),
        ),
        "bounds": (
            (round(xmin, 2), round(xmax, 2)),
            (round(ymin, 2), round(ymax, 2)),
            (round(zmin, 2), round(zmax, 2)),
        ),
    }


# ---------------------------------------------------------------------------
# 5 Real-World Gauntlet CAD Body Builders
# ---------------------------------------------------------------------------


def build_rotated_l_bracket() -> cq.Workplane:
    """L-shaped curved-flange mounting bracket (~110x80x18mm), 3mm top fillets,
    1mm bottom chamfers, 3x counterbored holes + 2x alignment holes,
    rotated (33°, -24°, 47°) and translated to (412, -188, 95).
    """
    s2 = math.sqrt(0.5)
    # Tangent-continuous L contour spanning X in [-55, +55], Y in [-40, +40]
    # - Heel corner R22 at (-33, -18)
    # - Right curved flange R21 semicircle centered at (+34, -19)
    # - Inner L concave corner R10 centered at (+1, +12)
    # - Top curved flange R23 semicircle centered at (-32, +17)
    heel_mid = (-33.0 - 22.0 * s2, -18.0 - 22.0 * s2)
    inner_mid = (1.0 - 10.0 * s2, 12.0 - 10.0 * s2)

    bracket = (
        cq.Workplane("XY")
        .moveTo(-55.0, -18.0)
        .threePointArc(heel_mid, (-33.0, -40.0))
        .lineTo(34.0, -40.0)
        .threePointArc((55.0, -19.0), (34.0, 2.0))
        .lineTo(1.0, 2.0)
        .threePointArc(inner_mid, (-9.0, 12.0))
        .lineTo(-9.0, 17.0)
        .threePointArc((-32.0, 40.0), (-55.0, 17.0))
        .close()
        .extrude(18.0)
        .translate((0.0, 0.0, -18.0))
    )

    # 3mm 3D external edge fillets around top perimeter, 1mm chamfers around bottom perimeter
    bracket = bracket.edges(">Z").fillet(3.0)
    bracket = bracket.edges("<Z").chamfer(1.0)

    # 3x Counterbored mounting holes accessible from primary top face (+Z_local):
    # Ø10.0mm CBORE x 4.5mm deep, Ø6.0mm THRU
    for hx, hy in [(-32.0, 17.0), (-32.0, -19.0), (34.0, -19.0)]:
        cbore = (
            cq.Workplane("XY")
            .center(hx, hy)
            .circle(5.0)
            .extrude(6.5)
            .translate((0.0, 0.0, -4.5))
        )
        thru = (
            cq.Workplane("XY")
            .center(hx, hy)
            .circle(3.0)
            .extrude(22.0)
            .translate((0.0, 0.0, -20.0))
        )
        bracket = bracket.cut(cbore).cut(thru)

    # 2x Ø5.0mm dowel alignment through holes
    for hx, hy in [(-32.0, -1.0), (8.0, -19.0)]:
        dowel = (
            cq.Workplane("XY")
            .center(hx, hy)
            .circle(2.5)
            .extrude(22.0)
            .translate((0.0, 0.0, -20.0))
        )
        bracket = bracket.cut(dowel)

    # Rotate (33°, -24°, 47°) and translate far from origin (412, -188, 95)
    bracket = (
        bracket.rotate((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 33.0)
        .rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), -24.0)
        .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 47.0)
        .translate((412.0, -188.0, 95.0))
    )
    return bracket


def build_dual_setup_valve_body() -> cq.Workplane:
    """True 2-sided (+Z and -Z) 90x70x30mm 6061-T6 hydraulic valve block:
    - Top (+Z): 46x30x8mm R5 pocket + 4x Ø5.0mm blind M6-tap holes (depth 14mm) at (±34, ±24)
    - Bottom (-Z): 36x24x4mm R5 O-ring recess pocket + 2x Ø8.0mm dowel bores (depth 10mm) at (±28, 0)
    """
    block = (
        cq.Workplane("XY")
        .box(90.0, 70.0, 30.0, centered=(True, True, False))
        .translate((0.0, 0.0, -30.0))
    )

    # Top pocket (+Z): 46x30x8mm R5
    top_pocket = (
        cq.Workplane("XY")
        .box(46.0, 30.0, 10.0, centered=(True, True, False))
        .translate((0.0, 0.0, -8.0))
        .edges("|Z")
        .fillet(5.0)
    )
    block = block.cut(top_pocket)

    # 4x top blind holes Ø5.0mm (M6x1.0 tap drill), depth 14mm
    for sx in (-34.0, 34.0):
        for sy in (-24.0, 24.0):
            tap_hole = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(2.5)
                .extrude(16.0)
                .translate((0.0, 0.0, -14.0))
            )
            block = block.cut(tap_hole)

    # Bottom O-ring recess pocket (-Z): 36x24x4mm R5 (Z from -30 up to -26)
    bot_pocket = (
        cq.Workplane("XY")
        .box(36.0, 24.0, 6.0, centered=(True, True, False))
        .translate((0.0, 0.0, -32.0))
        .edges("|Z")
        .fillet(5.0)
    )
    block = block.cut(bot_pocket)

    # 2x bottom dowel bores (-Z): Ø8.0mm depth 10mm (Z from -30 up to -20)
    for sx in (-28.0, 28.0):
        dowel_bore = (
            cq.Workplane("XY")
            .center(sx, 0.0)
            .circle(4.0)
            .extrude(12.0)
            .translate((0.0, 0.0, -32.0))
        )
        block = block.cut(dowel_bore)

    return block


def build_flanged_pump_shaft() -> cq.Workplane:
    """Stepped 304 stainless lathe shaft (total length 96mm):
    - Ø42mm flange (20mm: Z=0..20)
    - Ø26mm mid journal (42mm: Z=20..62)
    - Ø16mm nose journal (34mm: Z=62..96)
    - R1.5mm concave shoulder fillets at Z=20 and Z=62
    - 1.0mm x 45° OD chamfers at Z=0, Z=20 (OD 42), Z=62 (OD 26), Z=96 (OD 16)
    - Central blind bore Ø8.0mm x 30.0mm deep from nose (Z=66..96)
    Exported rotated 90° off-axis (around Y -> shaft axis along +X) and shifted to (145, -65, 35).
    """
    r_flange = 21.0
    r_mid = 13.0
    r_nose = 8.0
    r_bore = 4.0
    r_fillet = 1.5
    chamfer = 1.0
    s2 = math.sqrt(0.5)

    # Revolve half cross-section in XZ plane around Z axis for seamless analytic surfaces
    shaft = (
        cq.Workplane("XZ")
        .moveTo(0.0, 0.0)
        .lineTo(r_flange - chamfer, 0.0)
        .lineTo(r_flange, chamfer)
        .lineTo(r_flange, 20.0 - chamfer)
        .lineTo(r_flange - chamfer, 20.0)
        .lineTo(r_mid + r_fillet, 20.0)
        .threePointArc(
            (r_mid + r_fillet * (1.0 - s2), 20.0 + r_fillet * (1.0 - s2)),
            (r_mid, 20.0 + r_fillet),
        )
        .lineTo(r_mid, 62.0 - chamfer)
        .lineTo(r_mid - chamfer, 62.0)
        .lineTo(r_nose + r_fillet, 62.0)
        .threePointArc(
            (r_nose + r_fillet * (1.0 - s2), 62.0 + r_fillet * (1.0 - s2)),
            (r_nose, 62.0 + r_fillet),
        )
        .lineTo(r_nose, 96.0 - chamfer)
        .lineTo(r_nose - chamfer, 96.0)
        .lineTo(r_bore, 96.0)
        .lineTo(r_bore, 66.0)
        .lineTo(0.0, 66.0)
        .close()
        .revolve(360.0, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    )

    # Rotate 90° off-axis (along +X) and shift off origin
    shaft = shaft.rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 90.0).translate((145.0, -65.0, 35.0))
    return shaft


def build_irregular_gusset_plate() -> cq.Workplane:
    """4.0mm mild steel triangular/curved sheet-metal gusset (~150x110x4mm):
    - Non-rectangular curved outer silhouette with R10-R12 filleted outer corners
    - 5 lightening holes: Ø10, Ø12, Ø16, Ø20, Ø24 mm through 4mm thickness.
    """
    plate = (
        cq.Workplane("XY")
        .moveTo(-75.0, -55.0)
        .lineTo(75.0, -55.0)
        .lineTo(75.0, -15.0)
        .threePointArc((18.0, 12.0), (-25.0, 55.0))
        .lineTo(-75.0, 55.0)
        .close()
        .extrude(4.0)
        .translate((0.0, 0.0, -4.0))
    )
    plate = plate.edges("|Z").fillet(10.0)

    holes_spec = [
        (-45.0, -24.0, 12.0),  # Ø24 mm
        (-45.0, 16.0, 10.0),   # Ø20 mm
        (-8.0, -28.0, 8.0),    # Ø16 mm
        (28.0, -32.0, 6.0),    # Ø12 mm
        (-12.0, 8.0, 5.0),     # Ø10 mm
    ]
    for hx, hy, rad in holes_spec:
        hole = (
            cq.Workplane("XY")
            .center(hx, hy)
            .circle(rad)
            .extrude(8.0)
            .translate((0.0, 0.0, -6.0))
        )
        plate = plate.cut(hole)

    return plate


def build_trapped_5axis_impeller_hub() -> cq.Workplane:
    """5-axis trapped impeller hub (80x80x44mm octagonal housing):
    - 4x 45° angled side ports (Ø8.0mm blind bores perpendicular to 45° side bevel pads)
    - Internal dovetail undercut cavity: 18x18mm R3 top neck (Z=0..-8) flaring at 45°
      outward to a 34x34mm R4 internal cavity (Z=-16..-26), unmachinable on 3-axis.
    """
    hub = (
        cq.Workplane("XY")
        .box(80.0, 80.0, 44.0, centered=(True, True, False))
        .translate((0.0, 0.0, -44.0))
    )
    # 16mm corner chamfers to form octagonal hub footprint & keep low rotational symmetry
    hub = hub.edges("|Z").chamfer(16.0)

    # Cut 4x 45-degree beveled pads on top cardinal edges (from |x|=26,z=0 to |x|=40,z=-14)
    for angle_deg in (0.0, 90.0, 180.0, 270.0):
        wedge = (
            cq.Workplane("XZ")
            .moveTo(26.0, 2.0)
            .lineTo(42.0, 2.0)
            .lineTo(42.0, -16.0)
            .lineTo(26.0, 0.0)
            .close()
            .extrude(60.0, both=True)
            .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), angle_deg)
        )
        hub = hub.cut(wedge)

    # Drill 4x Ø8.0mm angled holes at 45° normal to those 4 beveled pads
    for angle_deg in (0.0, 90.0, 180.0, 270.0):
        # Local workplane tilted 45° around Y, shifted to pad center (33, 0, -7)
        angled_hole = (
            cq.Workplane("XY")
            .circle(4.0)
            .extrude(20.0)
            .translate((0.0, 0.0, -17.0))
            .rotate((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 45.0)
            .translate((33.0, 0.0, -7.0))
            .rotate((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), angle_deg)
        )
        hub = hub.cut(angled_hole)

    # Internal dovetail undercut cavity:
    # 18x18mm top neck (Z=0..-8) -> 45° dovetail flare (Z=-8..-16) -> 34x34mm lower cavity (Z=-16..-26)
    dovetail_cavity = (
        cq.Workplane("XY")
        .box(18.0, 18.0, 10.0, centered=(True, True, False))
        .translate((0.0, 0.0, -8.0))
        .union(
            cq.Workplane("XY")
            .workplane(offset=-8.0)
            .rect(18.0, 18.0)
            .extrude(-8.0, taper=-45.0)
        )
        .union(
            cq.Workplane("XY")
            .box(34.0, 34.0, 10.0, centered=(True, True, False))
            .translate((0.0, 0.0, -26.0))
        )
    )

    hub = hub.cut(dovetail_cavity)
    return hub


# ---------------------------------------------------------------------------
# 2D Blueprint Drawing Generators (<= 1024px wide PNG & PDF)
# ---------------------------------------------------------------------------


def _draw_centerline(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: str = "#DC2626",
    width: int = 1,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    pattern = [16.0, 4.0, 4.0, 4.0]
    dist = 0.0
    idx = 0
    while dist < length:
        seg = pattern[idx % len(pattern)]
        end = min(dist + seg, length)
        if idx % 2 == 0:
            draw.line(
                [(x1 + ux * dist, y1 + uy * dist), (x1 + ux * end, y1 + uy * end)],
                fill=fill,
                width=width,
            )
        dist += seg
        idx += 1


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: str = "#4B5563",
    width: int = 1,
    dash: float = 8.0,
    gap: float = 5.0,
) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    dist = 0.0
    while dist < length:
        end = min(dist + dash, length)
        draw.line(
            [(x1 + ux * dist, y1 + uy * dist), (x1 + ux * end, y1 + uy * end)],
            fill=fill,
            width=width,
        )
        dist += dash + gap


def _draw_dim_h(
    draw: ImageDraw.ImageDraw,
    x1: float,
    x2: float,
    y_ref: float,
    y_dim: float,
    label: str,
    font,
    color: str = "#1D4ED8",
) -> None:
    if x1 > x2:
        x1, x2 = x2, x1
    draw.line([(x1, y_ref), (x1, y_dim + (-6 if y_dim < y_ref else 6))], fill=color, width=1)
    draw.line([(x2, y_ref), (x2, y_dim + (-6 if y_dim < y_ref else 6))], fill=color, width=1)
    draw.line([(x1, y_dim), (x2, y_dim)], fill=color, width=2)
    draw.polygon([(x1, y_dim), (x1 + 8, y_dim - 4), (x1 + 8, y_dim + 4)], fill=color)
    draw.polygon([(x2, y_dim), (x2 - 8, y_dim - 4), (x2 - 8, y_dim + 4)], fill=color)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    mx = (x1 + x2) / 2.0
    my = y_dim - th - 5 if y_dim < y_ref else y_dim + 4
    draw.rectangle([mx - tw / 2 - 4, my - 1, mx + tw / 2 + 4, my + th + 3], fill="#FFFFFF")
    draw.text((mx - tw / 2, my), label, fill=color, font=font)


def _draw_dim_v(
    draw: ImageDraw.ImageDraw,
    y1: float,
    y2: float,
    x_ref: float,
    x_dim: float,
    label: str,
    font,
    color: str = "#1D4ED8",
) -> None:
    if y1 > y2:
        y1, y2 = y2, y1
    draw.line([(x_ref, y1), (x_dim + (-6 if x_dim < x_ref else 6), y1)], fill=color, width=1)
    draw.line([(x_ref, y2), (x_dim + (-6 if x_dim < x_ref else 6), y2)], fill=color, width=1)
    draw.line([(x_dim, y1), (x_dim, y2)], fill=color, width=2)
    draw.polygon([(x_dim, y1), (x_dim - 4, y1 + 8), (x_dim + 4, y1 + 8)], fill=color)
    draw.polygon([(x_dim, y2), (x_dim - 4, y2 - 8), (x_dim + 4, y2 - 8)], fill=color)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    my = (y1 + y2) / 2.0 - th / 2.0
    tx = x_dim - tw - 8 if x_dim < x_ref else x_dim + 8
    draw.rectangle([tx - 3, my - 2, tx + tw + 3, my + th + 3], fill="#FFFFFF")
    draw.text((tx, my), label, fill=color, font=font)


def _draw_leader(
    draw: ImageDraw.ImageDraw,
    target: tuple[float, float],
    elbow: tuple[float, float],
    text_end_x: float,
    label: str,
    font,
    color: str = "#1D4ED8",
) -> None:
    draw.line([target, elbow, (text_end_x, elbow[1])], fill=color, width=2)
    draw.ellipse([target[0] - 3, target[1] - 3, target[0] + 3, target[1] + 3], fill=color)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = text_end_x + 6 if text_end_x >= elbow[0] else text_end_x - tw - 6
    draw.text((tx, elbow[1] - th / 2 - 2), label, fill=color, font=font)


def _draw_frame_and_title_block(
    part_name: str,
    subtitle: str,
    title_rows: list[tuple[str, str]],
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    W, H = 1024, 720
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_callout = _load_font(FONT_BOLD_CANDIDATES, 18)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)
    f_small = _load_font(FONT_REGULAR_CANDIDATES, 13)

    draw.rectangle([16, 16, W - 16, H - 16], outline="#111827", width=3)
    draw.rectangle([24, 24, W - 24, H - 24], outline="#111827", width=1)
    draw.text(
        (38, 32),
        f"THIRD ANGLE PROJECTION  |  UNITS: mm  |  PART: {part_name}  |  {subtitle}",
        fill="#111827",
        font=f_small,
    )

    tb_x0, tb_y0, tb_x1, tb_y1 = 560, 355, W - 28, H - 28
    draw.rectangle([tb_x0, tb_y0, tb_x1, tb_y1], outline="#111827", width=3, fill="#FAFAFA")
    draw.rectangle([tb_x0, tb_y0, tb_x1, tb_y0 + 42], fill="#111827")
    draw.text((tb_x0 + 14, tb_y0 + 11), f"SPECIFICATIONS — {part_name}", fill="#FFFFFF", font=f_title)

    yc = tb_y0 + 56
    for text, color in title_rows:
        draw.text((tb_x0 + 14, yc), text, fill=color, font=f_callout if color == "#B91C1C" else f_dim)
        yc += 36 if color == "#B91C1C" else 30

    return img, draw


def generate_rotated_l_bracket_drawing(output_path: Path) -> None:
    img, draw = _draw_frame_and_title_block(
        "ROTATED_L_BRACKET",
        "DATUMS ALIGNED TO LOCAL BRACKET FRAME",
        [
            ("PART: ROTATED_L_BRACKET", "#111827"),
            ("ENVELOPE: 110.0 x 80.0 x 18.0 mm", "#111827"),
            ("MATERIAL: AL 6061-T6", "#111827"),
            ("FINISH: CLEAR ANODIZE", "#111827"),
            ("3X Ø10 CBORE x 4.5 / Ø6 THRU", "#111827"),
            ("2X Ø5.0 H7 DOWEL THRU", "#111827"),
            ("TOP EDGE FILLETS: R3.0 mm", "#111827"),
            ("BOTTOM CHAMFER: 1.0 x 45°", "#111827"),
            ("TOLERANCE: ISO 2768-m", "#111827"),
        ],
    )
    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)

    # Top view at S=3.6 px/mm centered around (275, 235)
    S = 3.6
    cx, cy = 275.0, 235.0
    x_min, x_max = cx - 55.0 * S, cx + 55.0 * S
    y_min, y_max = cy - 40.0 * S, cy + 40.0 * S
    draw.text((x_min, y_min - 50), "LOCAL TOP VIEW (+Z)", fill="#111827", font=f_title)

    # Draw simplified L-contour with curved ends
    poly = [
        (cx - 55 * S, cy + 18 * S),
        (cx - 55 * S, cy - 17 * S),
        (cx - 32 * S, cy - 40 * S),
        (cx - 9 * S, cy - 17 * S),
        (cx - 9 * S, cy - 2 * S),
        (cx + 34 * S, cy - 2 * S),
        (cx + 55 * S, cy + 19 * S),
        (cx + 34 * S, cy + 40 * S),
        (cx - 33 * S, cy + 40 * S),
    ]
    draw.polygon(poly, outline="#111827", width=3)

    for hx, hy in [(-32.0, 17.0), (-32.0, -19.0), (34.0, -19.0)]:
        px, py = cx + hx * S, cy - hy * S
        draw.ellipse([px - 5 * S, py - 5 * S, px + 5 * S, py + 5 * S], outline="#111827", width=2)
        draw.ellipse([px - 3 * S, py - 3 * S, px + 3 * S, py + 3 * S], outline="#111827", width=2)
    for hx, hy in [(-32.0, -1.0), (8.0, -19.0)]:
        px, py = cx + hx * S, cy - hy * S
        draw.ellipse([px - 2.5 * S, py - 2.5 * S, px + 2.5 * S, py + 2.5 * S], outline="#111827", width=2)

    _draw_dim_h(draw, x_min, x_max, y_max, y_max + 24, "110.0", f_dim)
    _draw_dim_v(draw, y_min, y_max, x_min, x_min - 24, "80.0", f_dim)
    _draw_leader(draw, (cx + 34 * S, cy + 19 * S), (500, 145), 540, "3X Ø10 CBORE / Ø6 THRU", f_dim)
    _draw_leader(draw, (cx - 9 * S, cy - 4 * S), (500, 225), 540, "R10 INNER / R3 TOP FILLETS", f_dim)

    # Front elevation (110 x 18)
    fy0, fy1 = 505.0, 505.0 + 18.0 * S
    draw.text((x_min, fy0 - 30), "LOCAL FRONT ELEVATION", fill="#111827", font=f_title)
    draw.rectangle([x_min, fy0, x_max, fy1], outline="#111827", width=3)
    _draw_dim_v(draw, fy0, fy1, x_min, x_min - 24, "18.0", f_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def generate_valve_body_drawing(output_path: Path) -> None:
    """Crisp 1024x720 2D engineering drawing for dual_setup_valve_body with image-only callouts."""
    img, draw = _draw_frame_and_title_block(
        "DUAL_SETUP_VALVE_BODY",
        "2-SETUP (+Z / -Z) HYDRAULIC MANIFOLD",
        [
            ("4X M6x1.0-6H TAP x 14 DEEP (+Z)", "#B91C1C"),
            ("2X Ø8.0 H7 (±0.015mm) DOWEL (-Z)", "#B91C1C"),
            ("O-RING RECESS FINISH Ra 0.8 µm", "#B91C1C"),
            ("BLOCK: 90.0 x 70.0 x 30.0 mm", "#111827"),
            ("MATERIAL: AL 6061-T6", "#111827"),
            ("TOP POCKET: 46x30x8 DEEP R5", "#111827"),
            ("BOT O-RING POCKET: 36x24x4 R5", "#111827"),
            ("GENERAL TOL: ISO 2768-m", "#111827"),
        ],
    )
    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_callout = _load_font(FONT_BOLD_CANDIDATES, 18)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)

    S = 3.8
    cx, cy = 265.0, 235.0
    bx0, by0 = cx - 45.0 * S, cy - 35.0 * S
    bx1, by1 = cx + 45.0 * S, cy + 35.0 * S

    draw.text((bx0, by0 - 50), "TOP VIEW (+Z) / HIDDEN BOTTOM (-Z)", fill="#111827", font=f_title)
    draw.rectangle([bx0, by0, bx1, by1], outline="#111827", width=3)

    # Top pocket 46x30 R5
    draw.rounded_rectangle(
        [cx - 23 * S, cy - 15 * S, cx + 23 * S, cy + 15 * S],
        radius=5 * S,
        outline="#111827",
        width=2,
    )
    # Bottom O-ring recess 36x24 R5 (dashed)
    _draw_dashed_line(draw, (cx - 18 * S, cy - 12 * S), (cx + 18 * S, cy - 12 * S))
    _draw_dashed_line(draw, (cx - 18 * S, cy + 12 * S), (cx + 18 * S, cy + 12 * S))
    _draw_dashed_line(draw, (cx - 18 * S, cy - 12 * S), (cx - 18 * S, cy + 12 * S))
    _draw_dashed_line(draw, (cx + 18 * S, cy - 12 * S), (cx + 18 * S, cy + 12 * S))

    _draw_centerline(draw, (bx0 - 12, cy), (bx1 + 12, cy))
    _draw_centerline(draw, (cx, by0 - 12), (cx, by1 + 12))

    # 4x M6 blind tapped holes at (±34, ±24)
    for sx in (-34.0, 34.0):
        for sy in (-24.0, 24.0):
            hx, hy = cx + sx * S, cy - sy * S
            draw.ellipse([hx - 2.5 * S, hy - 2.5 * S, hx + 2.5 * S, hy + 2.5 * S], outline="#111827", width=2)
            draw.arc([hx - 3.5 * S, hy - 3.5 * S, hx + 3.5 * S, hy + 3.5 * S], 30, 300, fill="#B91C1C", width=2)

    # 2x bottom Ø8mm dowels at (±28, 0)
    for sx in (-28.0, 28.0):
        hx, hy = cx + sx * S, cy
        draw.ellipse([hx - 4 * S, hy - 4 * S, hx + 4 * S, hy + 4 * S], outline="#4B5563", width=2)

    _draw_dim_h(draw, bx0, bx1, by0, by0 - 22, "90.0", f_dim)
    _draw_dim_v(draw, by0, by1, bx0, bx0 - 22, "70.0", f_dim)
    _draw_leader(draw, (cx + 34 * S, cy - 24 * S), (490, 120), 535, "4X M6x1.0-6H TAP x 14 DEEP", f_callout, "#B91C1C")
    _draw_leader(draw, (cx + 23 * S, cy - 6 * S), (490, 185), 535, "TOP POCKET 46x30x8 R5", f_dim)
    _draw_leader(draw, (cx + 28 * S, cy), (490, 265), 535, "2X Ø8.0 ±0.015 DOWEL (-Z)", f_callout, "#B91C1C")

    # Section XZ view
    fx0, fy0 = bx0, 495.0
    fx1, fy1 = bx1, fy0 + 30.0 * S
    draw.text((fx0, fy0 - 30), "SECTION A-A (OP10 +Z / OP20 -Z)", fill="#111827", font=f_title)
    draw.rectangle([fx0, fy0, fx1, fy1], outline="#111827", width=3)
    draw.rectangle([cx - 23 * S, fy0, cx + 23 * S, fy0 + 8 * S], fill="#F3F4F6", outline="#111827", width=2)
    draw.rectangle([cx - 18 * S, fy1 - 4 * S, cx + 18 * S, fy1], fill="#F3F4F6", outline="#111827", width=2)
    _draw_dim_v(draw, fy0, fy1, fx0, fx0 - 22, "30.0", f_dim)
    _draw_dim_v(draw, fy0, fy0 + 8 * S, fx1, fx1 + 18, "8.0", f_dim)
    _draw_dim_v(draw, fy1 - 4 * S, fy1, fx1, fx1 + 18, "4.0", f_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def generate_pump_shaft_pdf(output_path: Path) -> None:
    """1024x720 engineering blueprint PDF for flanged_pump_shaft (rasterized by rfq_parser)."""
    img, draw = _draw_frame_and_title_block(
        "FLANGED_PUMP_SHAFT",
        "2-AXIS TURNED STEPPED SHAFT",
        [
            ("PART: FLANGED_PUMP_SHAFT", "#111827"),
            ("MATERIAL: SS 304 (304 STAINLESS)", "#111827"),
            ("FINISH: AS-MACHINED", "#111827"),
            ("OVERALL LENGTH: 96.0 mm", "#111827"),
            ("STEPS: Ø42x20 / Ø26x42 / Ø16x34", "#111827"),
            ("BORE: Ø8.0 x 30.0 DEEP (NOSE)", "#111827"),
            ("FILLETS: R1.5 SHOULDER", "#111827"),
            ("CHAMFERS: 1.0 x 45° OD", "#111827"),
            ("TOLERANCE: ISO 2768-m", "#111827"),
        ],
    )
    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)

    S = 4.5
    x0, cy = 85.0, 250.0
    draw.text((x0, 95), "AXIAL ELEVATION & BORE SECTION", fill="#111827", font=f_title)
    _draw_centerline(draw, (x0 - 20, cy), (x0 + 96 * S + 25, cy))

    # Flange Ø42 x 20
    draw.rectangle([x0, cy - 21 * S, x0 + 20 * S, cy + 21 * S], outline="#111827", width=3)
    # Mid Ø26 x 42
    draw.rectangle([x0 + 20 * S, cy - 13 * S, x0 + 62 * S, cy + 13 * S], outline="#111827", width=3)
    # Nose Ø16 x 34
    draw.rectangle([x0 + 62 * S, cy - 8 * S, x0 + 96 * S, cy + 8 * S], outline="#111827", width=3)
    # Blind bore Ø8 x 30 from nose
    _draw_dashed_line(draw, (x0 + 66 * S, cy - 4 * S), (x0 + 96 * S, cy - 4 * S))
    _draw_dashed_line(draw, (x0 + 66 * S, cy + 4 * S), (x0 + 96 * S, cy + 4 * S))
    _draw_dashed_line(draw, (x0 + 66 * S, cy - 4 * S), (x0 + 66 * S, cy + 4 * S))

    _draw_dim_h(draw, x0, x0 + 96 * S, cy + 21 * S, cy + 21 * S + 36, "96.0 TOTAL", f_dim)
    _draw_dim_h(draw, x0, x0 + 20 * S, cy - 21 * S, cy - 21 * S - 24, "20.0", f_dim)
    _draw_dim_h(draw, x0 + 20 * S, x0 + 62 * S, cy - 13 * S, cy - 21 * S - 24, "42.0", f_dim)
    _draw_dim_h(draw, x0 + 62 * S, x0 + 96 * S, cy - 8 * S, cy - 21 * S - 24, "34.0", f_dim)
    _draw_dim_v(draw, cy - 21 * S, cy + 21 * S, x0, x0 - 24, "Ø42", f_dim)
    _draw_dim_v(draw, cy - 8 * S, cy + 8 * S, x0 + 96 * S, x0 + 96 * S + 22, "Ø16", f_dim)
    _draw_leader(draw, (x0 + 82 * S, cy - 4 * S), (465, 130), 535, "Ø8.0 x 30.0 BLIND BORE", f_dim)
    _draw_leader(draw, (x0 + 20 * S, cy - 13 * S), (320, 440), 360, "R1.5 SHOULDER FILLETS", f_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PDF", resolution=150.0)


def generate_gusset_plate_drawing(output_path: Path) -> None:
    img, draw = _draw_frame_and_title_block(
        "IRREGULAR_GUSSET_PLATE",
        "2D LASER SHEET METAL GUSSET",
        [
            ("PART: IRREGULAR_GUSSET_PLATE", "#111827"),
            ("MATERIAL: 1018 MILD STEEL", "#111827"),
            ("THICKNESS: 4.0 mm SHEET", "#111827"),
            ("ENVELOPE: 150.0 x 110.0 x 4.0 mm", "#111827"),
            ("FINISH: AS-MACHINED", "#111827"),
            ("HOLES: Ø24, Ø20, Ø16, Ø12, Ø10", "#111827"),
            ("CORNERS: R10.0 FILLETED", "#111827"),
            ("TOLERANCE: ISO 2768-m", "#111827"),
        ],
    )
    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)

    S = 2.8
    cx, cy = 275.0, 275.0
    draw.text((cx - 75 * S, cy - 55 * S - 52), "FLAT PATTERN (4.0mm THICK)", fill="#111827", font=f_title)
    poly = [
        (cx - 75 * S, cy + 55 * S),
        (cx + 75 * S, cy + 55 * S),
        (cx + 75 * S, cy + 15 * S),
        (cx + 18 * S, cy - 12 * S),
        (cx - 25 * S, cy - 55 * S),
        (cx - 75 * S, cy - 55 * S),
    ]
    draw.polygon(poly, outline="#111827", width=3)

    for hx, hy, rad in [(-45, -24, 12), (-45, 16, 10), (-8, -28, 8), (28, -32, 6), (-12, 8, 5)]:
        px, py = cx + hx * S, cy - hy * S
        draw.ellipse([px - rad * S, py - rad * S, px + rad * S, py + rad * S], outline="#111827", width=2)

    _draw_dim_h(draw, cx - 75 * S, cx + 75 * S, cy + 55 * S, cy + 55 * S + 28, "150.0", f_dim)
    _draw_dim_v(draw, cy - 55 * S, cy + 55 * S, cx - 75 * S, cx - 75 * S - 24, "110.0", f_dim)
    _draw_leader(draw, (cx - 45 * S, cy + 24 * S), (470, 155), 535, "5X LIGHTENING HOLES Ø10..Ø24", f_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def generate_impeller_hub_drawing(output_path: Path) -> None:
    img, draw = _draw_frame_and_title_block(
        "TRAPPED_5AXIS_IMPELLER_HUB",
        "5-AXIS DFM TRAP REFERENCE",
        [
            ("4X Ø8.0 AT 45° COMPOUND ANGLE", "#B91C1C"),
            ("INTERNAL DOVETAIL UNDERCUT", "#B91C1C"),
            ("NECK 18mm -> CAVITY 34mm", "#B91C1C"),
            ("PART: TRAPPED_5AXIS_IMPELLER_HUB", "#111827"),
            ("MATERIAL: AL 7075-T6", "#111827"),
            ("ENVELOPE: 80.0 x 80.0 x 44.0 mm", "#111827"),
            ("FINISH: CLEAR ANODIZE", "#111827"),
            ("REQUIRES 5-AXIS / DFM REDESIGN", "#B91C1C"),
        ],
    )
    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_callout = _load_font(FONT_BOLD_CANDIDATES, 18)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)

    S = 3.8
    cx, cy = 265.0, 225.0
    draw.text((cx - 40 * S, cy - 40 * S - 48), "TOP VIEW (OCTAGONAL HUB)", fill="#111827", font=f_title)
    oct_pts = [
        (cx - 24 * S, cy - 40 * S),
        (cx + 24 * S, cy - 40 * S),
        (cx + 40 * S, cy - 24 * S),
        (cx + 40 * S, cy + 24 * S),
        (cx + 24 * S, cy + 40 * S),
        (cx - 24 * S, cy + 40 * S),
        (cx - 40 * S, cy + 24 * S),
        (cx - 40 * S, cy - 24 * S),
    ]
    draw.polygon(oct_pts, outline="#111827", width=3)
    draw.rounded_rectangle([cx - 9 * S, cy - 9 * S, cx + 9 * S, cy + 9 * S], radius=3 * S, outline="#111827", width=2)
    _draw_dashed_line(draw, (cx - 17 * S, cy - 17 * S), (cx + 17 * S, cy - 17 * S))
    _draw_dashed_line(draw, (cx - 17 * S, cy + 17 * S), (cx + 17 * S, cy + 17 * S))
    _draw_dashed_line(draw, (cx - 17 * S, cy - 17 * S), (cx - 17 * S, cy + 17 * S))
    _draw_dashed_line(draw, (cx + 17 * S, cy - 17 * S), (cx + 17 * S, cy + 17 * S))

    _draw_dim_h(draw, cx - 40 * S, cx + 40 * S, cy - 40 * S, cy - 40 * S - 22, "80.0", f_dim)
    _draw_leader(draw, (cx + 33 * S, cy), (490, 140), 535, "4X Ø8.0 AT 45° ANGLE", f_callout, "#B91C1C")
    _draw_leader(draw, (cx + 17 * S, cy + 12 * S), (490, 230), 535, "34mm DOVETAIL UNDERCUT", f_callout, "#B91C1C")

    # Section view
    fx0, fy0 = cx - 40 * S, 465.0
    draw.text((fx0, fy0 - 30), "SECTION A-A (DOVETAIL + 45° PORTS)", fill="#111827", font=f_title)
    sec_pts = [
        (cx - 26 * S, fy0),
        (cx + 26 * S, fy0),
        (cx + 40 * S, fy0 + 14 * S),
        (cx + 40 * S, fy0 + 44 * S),
        (cx - 40 * S, fy0 + 44 * S),
        (cx - 40 * S, fy0 + 14 * S),
    ]
    draw.polygon(sec_pts, outline="#111827", width=3)
    cav_pts = [
        (cx - 9 * S, fy0),
        (cx + 9 * S, fy0),
        (cx + 9 * S, fy0 + 8 * S),
        (cx + 17 * S, fy0 + 16 * S),
        (cx + 17 * S, fy0 + 26 * S),
        (cx - 17 * S, fy0 + 26 * S),
        (cx - 17 * S, fy0 + 16 * S),
        (cx - 9 * S, fy0 + 8 * S),
    ]
    draw.polygon(cav_pts, fill="#F3F4F6", outline="#B91C1C", width=2)
    _draw_dim_v(draw, fy0, fy0 + 44 * S, cx - 40 * S, cx - 40 * S - 24, "44.0", f_dim)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


# ---------------------------------------------------------------------------
# RFQ Email & Per-Part RFQ Text Writers
# ---------------------------------------------------------------------------


def write_gauntlet_rfq_texts() -> None:
    master_email = """Subject: RFQ: 5-Part Multi-Material Prototype Package (Qty 10) - Per-Part BOM Below

Hi Estimating Team,

Please quote Qty 10 sets of the 5 individual STEP parts attached in this RFQ package. Note each part uses a different shop stock alloy and has its own drawing attached:

1. rotated_l_bracket.step (drawing: rotated_l_bracket_drawing.png)
   - Material: 6061-T6 Aluminum (AL6061-T6)
   - Finish: Clear Anodize
   - Tolerance: ISO 2768-m (part exported in vehicle-frame coordinates)

2. dual_setup_valve_body.step (drawing: dual_setup_valve_body_drawing.png)
   - Material: 6061-T6 Aluminum (AL6061-T6)
   - Finish: Clear Anodize
   - Notes: Two-sided machining (+Z and -Z); see drawing for tap, dowel bore, and Ra callouts.

3. flanged_pump_shaft.step (drawing: flanged_pump_shaft_drawing.pdf)
   - Material: 304 Stainless Steel (SS304)
   - Finish: As-machined
   - Tolerance: ISO 2768-m

4. irregular_gusset_plate.step (drawing: irregular_gusset_plate_drawing.png)
   - Material: 1018 Mild Steel (AISI 1018)
   - Finish: As-machined
   - Tolerance: ISO 2768-m (4.0mm sheet thickness)

5. trapped_5axis_impeller_hub.step (drawing: trapped_5axis_impeller_hub_drawing.png)
   - Material: 7075-T6 Aluminum (AL7075-T6)
   - Finish: Clear Anodize
   - Notes: Please review DFM feasibility for internal dovetail pocket and 45-deg side ports.

Thanks,
Priya Nair
Lead Manufacturing Buyer
"""
    (GAUNTLET_DIR / "rfq_email.txt").write_text(master_email, encoding="utf-8")

    per_part = {
        "rotated_l_bracket_rfq.txt": (
            "Subject: RFQ: rotated_l_bracket (Qty 10) - 6061-T6 Aluminum\n\n"
            "Part: rotated_l_bracket.step | Quantity: 10 pcs\n"
            "Material: 6061-T6 Aluminum (AL6061-T6) | Finish: Clear Anodize | Tolerance: ISO 2768-m\n"
        ),
        "dual_setup_valve_body_rfq.txt": (
            "Subject: RFQ: dual_setup_valve_body (Qty 10) - 6061-T6 Aluminum\n\n"
            "Part: dual_setup_valve_body.step | Quantity: 10 pcs\n"
            "Material: 6061-T6 Aluminum (AL6061-T6) | Finish: Clear Anodize\n"
            "Notes: Inspect dual_setup_valve_body_drawing.png for tap, dowel tolerance, and Ra finish.\n"
        ),
        "flanged_pump_shaft_rfq.txt": (
            "Subject: RFQ: flanged_pump_shaft (Qty 10) - 304 Stainless Steel\n\n"
            "Part: flanged_pump_shaft.step | Quantity: 10 pcs\n"
            "Material: 304 Stainless Steel (SS304) | Finish: As-machined | Tolerance: ISO 2768-m\n"
        ),
        "irregular_gusset_plate_rfq.txt": (
            "Subject: RFQ: irregular_gusset_plate (Qty 10) - 1018 Mild Steel\n\n"
            "Part: irregular_gusset_plate.step | Quantity: 10 pcs\n"
            "Material: 1018 Mild Steel | Finish: As-machined | Tolerance: ISO 2768-m\n"
        ),
        "trapped_5axis_impeller_hub_rfq.txt": (
            "Subject: RFQ: trapped_5axis_impeller_hub (Qty 10) - 7075-T6 Aluminum\n\n"
            "Part: trapped_5axis_impeller_hub.step | Quantity: 10 pcs\n"
            "Material: 7075-T6 Aluminum (AL7075-T6) | Finish: Clear Anodize | Tolerance: ISO 2768-m\n"
        ),
    }
    for fname, content in per_part.items():
        (GAUNTLET_DIR / fname).write_text(content, encoding="utf-8")


def main() -> None:
    GAUNTLET_DIR.mkdir(parents=True, exist_ok=True)

    builders: list[tuple[str, cq.Workplane]] = [
        ("rotated_l_bracket", build_rotated_l_bracket()),
        ("dual_setup_valve_body", build_dual_setup_valve_body()),
        ("flanged_pump_shaft", build_flanged_pump_shaft()),
        ("irregular_gusset_plate", build_irregular_gusset_plate()),
        ("trapped_5axis_impeller_hub", build_trapped_5axis_impeller_hub()),
    ]

    for stem, wp in builders:
        step_path = GAUNTLET_DIR / f"{stem}.step"
        export_single_xcaf_step(stem, wp, step_path)
        summary = validate_step_file(step_path, expected_name=stem)
        print(f"[generate_phase2_fixtures] Verified {step_path.name}: {summary}")

    png_specs = [
        ("rotated_l_bracket_drawing.png", generate_rotated_l_bracket_drawing),
        ("dual_setup_valve_body_drawing.png", generate_valve_body_drawing),
        ("irregular_gusset_plate_drawing.png", generate_gusset_plate_drawing),
        ("trapped_5axis_impeller_hub_drawing.png", generate_impeller_hub_drawing),
    ]
    for png_name, fn in png_specs:
        out_png = GAUNTLET_DIR / png_name
        fn(out_png)
        with Image.open(out_png) as im:
            assert im.width <= 1024, f"{png_name} width {im.width} > 1024"
            assert im.height >= 400, f"{png_name} height {im.height} < 400"
        print(f"[generate_phase2_fixtures] Verified {png_name}: {im.size}")

    pdf_path = GAUNTLET_DIR / "flanged_pump_shaft_drawing.pdf"
    generate_pump_shaft_pdf(pdf_path)
    assert pdf_path.read_bytes()[:5] == b"%PDF-", f"{pdf_path.name} invalid PDF header"
    print(f"[generate_phase2_fixtures] Verified {pdf_path.name}: {pdf_path.stat().st_size} bytes")

    write_gauntlet_rfq_texts()
    print("[generate_phase2_fixtures] All Phase-2 gauntlet fixtures generated & verified.")


if __name__ == "__main__":
    main()
