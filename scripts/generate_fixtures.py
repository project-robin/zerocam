"""Deterministic fixture generator for Zero-CAM.

Generates:
1. fixtures/rfq_simple_bracket/
   - simple_bracket.step
   - rfq_email.txt
   - drawing_bracket.png (<=1024px wide)
2. fixtures/rfq_brutal_assembly/
   - brutal_assembly.step (4 exact XCAF-named bodies)
   - rfq_email.txt
   - drawing_manifold.png (<=1024px wide, image-only callouts)
3. fixtures/adversarial_gcode/
   - rapid_crash.nc
   - part_gouge.nc
   - physics_overload.nc
   - empty_noop.nc
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.gp import gp_Trsf, gp_Vec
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
FIXTURES_DIR = REPO_ROOT / "fixtures"

# Font search paths on Linux (with fallback to Pillow default)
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
FONT_MONO_CANDIDATES = [
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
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
# OCP XCAF STEP Export & Verification
# ---------------------------------------------------------------------------

def _set_label_name(label: TDF_Label, name: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))


def _get_label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def export_xcaf_step(
    bodies: list[tuple[str, cq.Workplane, tuple[float, float, float]]],
    output_path: Path,
    assembly_name: str | None = None,
) -> None:
    """Export one or more named solids to STEP via OCP XCAF preserving exact names."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape_tool.SetAutoNaming_s(False)

    if len(bodies) == 1 and assembly_name is None:
        name, wp, offset = bodies[0]
        solid = wp.val().translate(cq.Vector(*offset))
        label = shape_tool.AddShape(solid.wrapped, False)
        _set_label_name(label, name)
    else:
        root_name = assembly_name or "assembly"
        root_label = shape_tool.NewShape()
        _set_label_name(root_label, root_name)

        for name, wp, offset in bodies:
            proto_shape = wp.val().wrapped
            proto_label = shape_tool.AddShape(proto_shape, False)
            _set_label_name(proto_label, name)

            trsf = gp_Trsf()
            trsf.SetTranslation(gp_Vec(float(offset[0]), float(offset[1]), float(offset[2])))
            loc = TopLoc_Location(trsf)

            comp_label = shape_tool.AddComponent(root_label, proto_label, loc)
            _set_label_name(comp_label, name)

        shape_tool.UpdateAssemblies()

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


def read_xcaf_summary(step_path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Read back an XCAF STEP file and return [(body_name, (dx, dy, dz)), ...]."""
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
    results: list[tuple[str, tuple[float, float, float]]] = []

    def _collect(label: TDF_Label, parent_loc: TopLoc_Location) -> None:
        if shape_tool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            shape_tool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                comp_loc = shape_tool.GetLocation_s(comp)
                combined_loc = parent_loc.Multiplied(comp_loc)
                ref = TDF_Label()
                if not shape_tool.GetReferredShape_s(comp, ref):
                    ref = comp
                if shape_tool.IsAssembly_s(ref):
                    _collect(ref, combined_loc)
                else:
                    name = _get_label_name(comp) or _get_label_name(ref)
                    shape = shape_tool.GetShape_s(ref).Located(combined_loc)
                    exp = TopExp_Explorer(shape, TopAbs_SOLID)
                    if not exp.More():
                        raise RuntimeError(f"Component {name} in {step_path} has no solid")
                    box = Bnd_Box()
                    BRepBndLib.AddOptimal_s(shape, box, False, False)
                    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
                    results.append((name, (xmax - xmin, ymax - ymin, zmax - zmin)))
        else:
            name = _get_label_name(label)
            shape = shape_tool.GetShape_s(label).Located(parent_loc)
            exp = TopExp_Explorer(shape, TopAbs_SOLID)
            if not exp.More():
                raise RuntimeError(f"Label {name} in {step_path} has no solid")
            box = Bnd_Box()
            BRepBndLib.AddOptimal_s(shape, box, False, False)
            xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
            results.append((name, (xmax - xmin, ymax - ymin, zmax - zmin)))

    free_shapes = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free_shapes)
    for i in range(1, free_shapes.Length() + 1):
        _collect(free_shapes.Value(i), TopLoc_Location())

    return results


# ---------------------------------------------------------------------------
# CAD Body Builders
# ---------------------------------------------------------------------------

def build_simple_bracket() -> cq.Workplane:
    """100x60x20mm bracket, XY centered, top Z=0.0, bottom Z=-20.0.

    - Centered pocket: 60x30x8mm deep (Z from 0 down to -8), R5 corner fillets.
    - 4 through-holes Ø6.0mm at (±40, ±20).
    - 2 counterbored holes at (±38, 0): Ø10.0mm CBORE 5.0mm deep, Ø6.0mm THRU.
    """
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
            hole_tool = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.0)
                .extrude(24.0)
                .translate((0.0, 0.0, -22.0))
            )
            bracket = bracket.cut(hole_tool)

    for sx in (-38.0, 38.0):
        cbore_tool = (
            cq.Workplane("XY")
            .center(sx, 0.0)
            .circle(5.0)
            .extrude(7.0)
            .translate((0.0, 0.0, -5.0))
        )
        thru_tool = (
            cq.Workplane("XY")
            .center(sx, 0.0)
            .circle(3.0)
            .extrude(24.0)
            .translate((0.0, 0.0, -22.0))
        )
        bracket = bracket.cut(cbore_tool).cut(thru_tool)

    return bracket


def build_manifold_block() -> cq.Workplane:
    """80x60x25mm 3-axis block with stepped pocket (outer 44x32x6 R5 + inner 24x16x12 R4) + 4x Ø6 THRU."""
    block = (
        cq.Workplane("XY")
        .box(80.0, 60.0, 25.0, centered=(True, True, False))
        .translate((0.0, 0.0, -25.0))
    )

    outer_pocket = (
        cq.Workplane("XY")
        .box(44.0, 32.0, 8.0, centered=(True, True, False))
        .translate((0.0, 0.0, -6.0))
        .edges("|Z")
        .fillet(5.0)
    )
    inner_pocket = (
        cq.Workplane("XY")
        .box(24.0, 16.0, 14.0, centered=(True, True, False))
        .translate((0.0, 0.0, -12.0))
        .edges("|Z")
        .fillet(4.0)
    )
    block = block.cut(outer_pocket).cut(inner_pocket)

    for sx in (-31.0, 31.0):
        for sy in (-22.0, 22.0):
            hole_tool = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.0)
                .extrude(29.0)
                .translate((0.0, 0.0, -27.0))
            )
            block = block.cut(hole_tool)

    return block


def build_drive_shaft() -> cq.Workplane:
    """2-axis lathe stepped shaft along Z, total length 90mm:
    - Ø30mm base (30mm: Z=0..30)
    - Ø20mm mid (35mm: Z=30..65)
    - Ø12mm nose (25mm: Z=65..90)
    - Central Ø6.0mm through-bore
    """
    base = cq.Workplane("XY").circle(15.0).extrude(30.0)
    mid = cq.Workplane("XY").circle(10.0).extrude(35.0).translate((0.0, 0.0, 30.0))
    nose = cq.Workplane("XY").circle(6.0).extrude(25.0).translate((0.0, 0.0, 65.0))
    shaft = base.union(mid).union(nose)

    bore = cq.Workplane("XY").circle(3.0).extrude(94.0).translate((0.0, 0.0, -2.0))
    shaft = shaft.cut(bore)
    return shaft


def build_mounting_plate() -> cq.Workplane:
    """3.0mm uniform thickness sheet metal plate 140x90x3mm:
    - 4 corner holes Ø8mm at (±55, ±30)
    - 1 center rectangular cutout 50x30mm
    """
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
            hole = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(4.0)
                .extrude(7.0)
                .translate((0.0, 0.0, -5.0))
            )
            plate = plate.cut(hole)

    return plate


def build_dfm_trap_housing() -> cq.Workplane:
    """70x50x40mm block with two DFM traps:
    1) Extreme deep narrow slot: 2.0mm wide, 24.0mm long, 30.0mm deep, R0.5 corner radius (60:1 depth-to-radius!).
    2) Internal undercut pocket: narrow 10mm top neck opening into wider 22mm internal cavity below.
    """
    housing = (
        cq.Workplane("XY")
        .box(70.0, 50.0, 40.0, centered=(True, True, False))
        .translate((0.0, 0.0, -40.0))
    )

    slot_tool = (
        cq.Workplane("XY")
        .box(2.0, 24.0, 32.0, centered=(True, True, False))
        .translate((-17.0, 0.0, -30.0))
        .edges("|Z")
        .fillet(0.5)
    )
    housing = housing.cut(slot_tool)

    neck_tool = (
        cq.Workplane("XY")
        .box(10.0, 10.0, 11.0, centered=(True, True, False))
        .translate((15.0, 0.0, -9.0))
        .edges("|Z")
        .fillet(2.0)
    )
    cavity_tool = (
        cq.Workplane("XY")
        .box(22.0, 22.0, 16.0, centered=(True, True, False))
        .translate((15.0, 0.0, -24.0))
        .edges("|Z")
        .fillet(3.0)
    )
    undercut_tool = neck_tool.union(cavity_tool)
    housing = housing.cut(undercut_tool)

    return housing


# ---------------------------------------------------------------------------
# 2D Blueprint Drawing Helpers (Pillow <= 1024px wide)
# ---------------------------------------------------------------------------

def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill: str,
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


def generate_bracket_drawing(output_path: Path) -> None:
    """Crisp 1024x720 2D blueprint for simple_bracket."""
    W, H = 1024, 720
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_note = _load_font(FONT_BOLD_CANDIDATES, 15)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)
    f_small = _load_font(FONT_REGULAR_CANDIDATES, 13)

    draw.rectangle([16, 16, W - 16, H - 16], outline="#111827", width=3)
    draw.rectangle([24, 24, W - 24, H - 24], outline="#111827", width=1)
    draw.text(
        (38, 32),
        "THIRD ANGLE PROJECTION  |  ALL DIMENSIONS IN mm  |  PART: SIMPLE_BRACKET",
        fill="#111827",
        font=f_small,
    )

    # TOP VIEW: scale 3.8 px/mm -> 100x60 = 380x228 px, centered at (296, 235)
    S = 3.8
    cx, cy = 296.0, 235.0
    bx0, by0 = cx - 50.0 * S, cy - 30.0 * S
    bx1, by1 = cx + 50.0 * S, cy + 30.0 * S

    draw.text((bx0, by0 - 54), "TOP VIEW (XY)", fill="#111827", font=f_title)
    draw.rectangle([bx0, by0, bx1, by1], outline="#111827", width=3)

    px0, py0 = cx - 30.0 * S, cy - 15.0 * S
    px1, py1 = cx + 30.0 * S, cy + 15.0 * S
    draw.rounded_rectangle([px0, py0, px1, py1], radius=5.0 * S, outline="#111827", width=2)

    _draw_centerline(draw, (bx0 - 14, cy), (bx1 + 14, cy))
    _draw_centerline(draw, (cx, by0 - 14), (cx, by1 + 14))

    for sx in (-40.0, 40.0):
        for sy in (-20.0, 20.0):
            hx, hy = cx + sx * S, cy - sy * S
            r = 3.0 * S
            draw.ellipse([hx - r, hy - r, hx + r, hy + r], outline="#111827", width=2)
            _draw_centerline(draw, (hx - r - 5, hy), (hx + r + 5, hy))
            _draw_centerline(draw, (hx, hy - r - 5), (hx, hy + r + 5))

    for sx in (-38.0, 38.0):
        hx, hy = cx + sx * S, cy
        r_thru = 3.0 * S
        r_cb = 5.0 * S
        draw.ellipse([hx - r_thru, hy - r_thru, hx + r_thru, hy + r_thru], outline="#111827", width=2)
        draw.ellipse([hx - r_cb, hy - r_cb, hx + r_cb, hy + r_cb], outline="#111827", width=2)

    _draw_dim_h(draw, bx0, bx1, by0, by0 - 22, "100.0", f_dim)
    _draw_dim_v(draw, by0, by1, bx0, bx0 - 22, "60.0", f_dim)
    _draw_dim_h(draw, px0, px1, by1, by1 + 22, "60.0 (POCKET)", f_dim)
    _draw_dim_v(draw, py0, py1, bx1, bx1 + 20, "30.0", f_dim)

    # Clear callout leaders on upper-right free area
    _draw_leader(draw, (cx + 40.0 * S, cy - 20.0 * S), (545, 115), 570, "4X Ø6.0 THRU", f_dim)
    _draw_leader(draw, (px1 - 2, py0 + 8), (545, 175), 570, "POCKET 60x30x8mm DEEP, R5", f_dim)
    _draw_leader(draw, (cx + 38.0 * S, cy), (545, 305), 570, "2X Ø10 CBORE x 5 / Ø6 THRU", f_dim)

    # FRONT SECTION VIEW (XZ): 100 x 20 = 380 x 76 px, top at y=475
    fx0, fy0 = bx0, 475.0
    fx1, fy1 = bx1, fy0 + 20.0 * S
    draw.text((fx0, fy0 - 30), "FRONT SECTION VIEW (XZ)", fill="#111827", font=f_title)
    draw.rectangle([fx0, fy0, fx1, fy1], outline="#111827", width=3)

    draw.rectangle([px0, fy0, px1, fy0 + 8.0 * S], fill="#F3F4F6", outline="#111827", width=2)
    draw.line([(px0, fy0), (px1, fy0)], fill="#FFFFFF", width=3)

    for sx in (-38.0, 38.0):
        hx = cx + sx * S
        r_cb = 5.0 * S
        r_th = 3.0 * S
        cb_bot = fy0 + 5.0 * S
        draw.rectangle([hx - r_cb, fy0, hx + r_cb, cb_bot], fill="#F3F4F6", outline="#111827", width=2)
        draw.rectangle([hx - r_th, cb_bot, hx + r_th, fy1], fill="#F3F4F6", outline="#111827", width=2)
        draw.line([(hx - r_cb, fy0), (hx + r_cb, fy0)], fill="#FFFFFF", width=3)
        draw.line([(hx - r_th, fy1), (hx + r_th, fy1)], fill="#FFFFFF", width=3)
        _draw_centerline(draw, (hx, fy0 - 8), (hx, fy1 + 8))

    for sx in (-40.0, 40.0):
        hx = cx + sx * S
        r_th = 3.0 * S
        _draw_dashed_line(draw, (hx - r_th, fy0), (hx - r_th, fy1), "#4B5563", width=1)
        _draw_dashed_line(draw, (hx + r_th, fy0), (hx + r_th, fy1), "#4B5563", width=1)

    _draw_dim_v(draw, fy0, fy1, fx0, fx0 - 22, "20.0", f_dim)
    _draw_dim_v(draw, fy0, fy0 + 8.0 * S, fx1, fx1 + 20, "8.0", f_dim)
    _draw_dim_h(draw, cx - 40.0 * S, cx + 40.0 * S, fy1, fy1 + 24, "80.0 (HOLE CTR-CTR)", f_dim)

    # Title Block on lower right
    tb_x0, tb_y0, tb_x1, tb_y1 = 570, 365, W - 28, H - 28
    draw.rectangle([tb_x0, tb_y0, tb_x1, tb_y1], outline="#111827", width=2, fill="#FAFAFA")
    draw.rectangle([tb_x0, tb_y0, tb_x1, tb_y0 + 42], fill="#111827")
    draw.text((tb_x0 + 14, tb_y0 + 11), "TITLE BLOCK & SPECIFICATIONS", fill="#FFFFFF", font=f_title)

    specs = [
        "PART NAME:    SIMPLE BRACKET",
        "DIMENSIONS:   100 x 60 x 20 mm",
        "MATERIAL:     AL 6061-T6",
        "FINISH:       CLEAR ANODIZE",
        "TOLERANCES:   ISO 2768-m",
        "POCKET:       60 x 30 x 8mm, R5",
        "HOLES:        4x Ø6 THRU",
        "CBORE HOLES:  2x Ø10 CBORE x 5 / Ø6 THRU",
    ]
    y_cursor = tb_y0 + 56
    for line in specs:
        draw.text((tb_x0 + 14, y_cursor), line, fill="#111827", font=f_note)
        y_cursor += 30

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def generate_manifold_drawing(output_path: Path) -> None:
    """Crisp 1024x720 orthographic blueprint for manifold_block with image-only callouts."""
    W, H = 1024, 720
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(FONT_BOLD_CANDIDATES, 17)
    f_callout = _load_font(FONT_BOLD_CANDIDATES, 19)
    f_dim = _load_font(FONT_MONO_BOLD_CANDIDATES, 15)
    f_small = _load_font(FONT_REGULAR_CANDIDATES, 13)

    draw.rectangle([16, 16, W - 16, H - 16], outline="#111827", width=3)
    draw.rectangle([24, 24, W - 24, H - 24], outline="#111827", width=1)
    draw.text(
        (38, 32),
        "ORTHOGRAPHIC ENGINEERING BLUEPRINT  |  PART: MANIFOLD_BLOCK  |  UNITS: mm",
        fill="#111827",
        font=f_small,
    )

    # TOP VIEW: 80 x 60 mm at S = 4.2 px/mm -> 336 x 252 px, centered at (278, 240)
    S = 4.2
    cx, cy = 278.0, 240.0
    bx0, by0 = cx - 40.0 * S, cy - 30.0 * S
    bx1, by1 = cx + 40.0 * S, cy + 30.0 * S

    draw.text((bx0, by0 - 52), "TOP VIEW (XY)", fill="#111827", font=f_title)
    draw.rectangle([bx0, by0, bx1, by1], outline="#111827", width=3)

    ox0, oy0 = cx - 22.0 * S, cy - 16.0 * S
    ox1, oy1 = cx + 22.0 * S, cy + 16.0 * S
    ix0, iy0 = cx - 12.0 * S, cy - 8.0 * S
    ix1, iy1 = cx + 12.0 * S, cy + 8.0 * S
    draw.rounded_rectangle([ox0, oy0, ox1, oy1], radius=5.0 * S, outline="#111827", width=2)
    draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=4.0 * S, outline="#111827", width=2)

    _draw_centerline(draw, (bx0 - 14, cy), (bx1 + 14, cy))
    _draw_centerline(draw, (cx, by0 - 14), (cx, by1 + 14))

    for sx in (-31.0, 31.0):
        for sy in (-22.0, 22.0):
            hx, hy = cx + sx * S, cy - sy * S
            r_in = 2.5 * S
            r_out = 3.5 * S
            draw.ellipse([hx - r_in, hy - r_in, hx + r_in, hy + r_in], outline="#111827", width=2)
            draw.arc([hx - r_out, hy - r_out, hx + r_out, hy + r_out], start=30, end=300, fill="#111827", width=2)
            _draw_centerline(draw, (hx - r_out - 5, hy), (hx + r_out + 5, hy))
            _draw_centerline(draw, (hx, hy - r_out - 5), (hx, hy + r_out + 5))

    _draw_dim_h(draw, bx0, bx1, by0, by0 - 22, "80.0", f_dim)
    _draw_dim_v(draw, by0, by1, bx0, bx0 - 22, "60.0", f_dim)
    _draw_dim_h(draw, ox0, ox1, by1, by1 + 20, "44.0 OUTER", f_dim)
    _draw_dim_v(draw, oy0, oy1, bx1, bx1 + 18, "32.0", f_dim)

    _draw_leader(
        draw,
        (cx + 31.0 * S, cy - 22.0 * S),
        (505, 115),
        530,
        "4X M6x1.0-6H TAP THRU",
        f_callout,
        color="#B91C1C",
    )
    _draw_leader(
        draw,
        (ix1, iy0 + 10),
        (505, 180),
        530,
        "INNER POCKET: 24x16x12 DEEP R4",
        f_dim,
    )
    _draw_leader(
        draw,
        (ox1, oy1 - 10),
        (505, 290),
        530,
        "OUTER POCKET: 44x32x6 DEEP R5",
        f_dim,
    )

    # FRONT SECTION VIEW (XZ): 80 x 25 mm -> 336 x 105 px, top at y=490
    fx0, fy0 = bx0, 490.0
    fx1, fy1 = bx1, fy0 + 25.0 * S
    draw.text((fx0, fy0 - 30), "SECTION A-A (XZ)", fill="#111827", font=f_title)
    draw.rectangle([fx0, fy0, fx1, fy1], outline="#111827", width=3)

    draw.rectangle([ox0, fy0, ox1, fy0 + 6.0 * S], fill="#F3F4F6", outline="#111827", width=2)
    draw.rectangle([ix0, fy0 + 6.0 * S, ix1, fy0 + 12.0 * S], fill="#F3F4F6", outline="#111827", width=2)
    draw.line([(ox0, fy0), (ox1, fy0)], fill="#FFFFFF", width=3)
    draw.line([(ix0, fy0 + 6.0 * S), (ix1, fy0 + 6.0 * S)], fill="#F3F4F6", width=3)

    for sx in (-31.0, 31.0):
        hx = cx + sx * S
        r_th = 3.0 * S
        _draw_dashed_line(draw, (hx - r_th, fy0), (hx - r_th, fy1), "#4B5563", width=1)
        _draw_dashed_line(draw, (hx + r_th, fy0), (hx + r_th, fy1), "#4B5563", width=1)

    _draw_dim_v(draw, fy0, fy1, fx0, fx0 - 22, "25.0", f_dim)
    _draw_dim_v(draw, fy0, fy0 + 6.0 * S, fx1, fx1 + 18, "6.0", f_dim)
    _draw_dim_v(draw, fy0, fy0 + 12.0 * S, fx1, fx1 + 60, "12.0", f_dim)

    # CRITICAL ENGINEERING CALLOUTS BOX (High visibility for OCR/VLM)
    box_x0, box_y0, box_x1, box_y1 = 555, 330, W - 28, H - 28
    draw.rectangle([box_x0, box_y0, box_x1, box_y1], outline="#111827", width=3, fill="#FAFAFA")
    draw.rectangle([box_x0, box_y0, box_x1, box_y0 + 42], fill="#111827")
    draw.text((box_x0 + 14, box_y0 + 11), "CRITICAL CALLOUTS — MANIFOLD_BLOCK", fill="#FFFFFF", font=f_title)

    callouts = [
        ("BORE TOLERANCE: ±0.015mm", "#B91C1C"),
        ("4X M6x1.0-6H TAP THRU", "#B91C1C"),
        ("SURFACE FINISH Ra 0.8 µm", "#B91C1C"),
        ("SIZE: 80.0 x 60.0 x 25.0 mm", "#111827"),
        ("OUTER: 44.0 x 32.0 x 6.0 DEEP R5.0", "#111827"),
        ("INNER: 24.0 x 16.0 x 12.0 DEEP R4.0", "#111827"),
        ("GENERAL TOLERANCE: ISO 2768-m", "#111827"),
    ]
    yc = box_y0 + 58
    for text, color in callouts:
        draw.text((box_x0 + 16, yc), text, fill=color, font=f_callout if color == "#B91C1C" else f_dim)
        yc += 40 if color == "#B91C1C" else 32

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


# ---------------------------------------------------------------------------
# Text & Adversarial G-Code Generators
# ---------------------------------------------------------------------------

def write_rfq_emails() -> None:
    simple_email = """Subject: RFQ: Simple Mounting Bracket (Qty 25) - 6061-T6 Aluminum

Hello Estimating Team,

Please provide a manufacturing quote for the attached bracket (simple_bracket.step and drawing_bracket.png).

Requirements:
- Part Name: simple_bracket
- Quantity: 25 pcs
- Material: 6061-T6 Aluminum
- Surface Finish: Clear Anodize
- General Tolerances: ISO 2768-m
- Lead Time: Standard

Attached files:
- simple_bracket.step
- drawing_bracket.png

Best regards,
Alex Mercer
Mechanical Sourcing Engineer
"""
    (FIXTURES_DIR / "rfq_simple_bracket" / "rfq_email.txt").write_text(simple_email, encoding="utf-8")

    brutal_email = """Subject: URGENT RUSH RFQ: Valve Manifold Assembly (Qty 10) - 6061-T6 Aluminum

Hi Team,

Need a rush expedite quote on 10 complete assemblies from the attached multi-body STEP file (brutal_assembly.step). Customer is pushing for ASAP rush delivery by end of next week!

Sorry for the messy notes, engineering hasn't cleaned up the BOM yet:
- Quantity: 10 assemblies (4 parts per assembly)
- Material: Subject lists 6061-T6 Aluminum for the assembly, HOWEVER the drive_shaft must be 304 Stainless Steel for shaft wear resistance (mounting_plate can be 6061 aluminum or sheet steel depending on fastest shop stock).
- Finish: Standard clean shop finish (anodize or passivate or as-machined — advise fastest option for rush delivery).
- Please inspect drawing_manifold.png directly for the manifold_block specs not written in this email.

Thanks,
Jordan Vance
Senior Buyer
"""
    (FIXTURES_DIR / "rfq_brutal_assembly" / "rfq_email.txt").write_text(brutal_email, encoding="utf-8")


def write_adversarial_gcode() -> None:
    """Write 4 adversarial RS-274 G-code files calibrated to simple_bracket.step canonical MCS:
    XY centered [-50..50, -30..30], part top Z=0.0, part bottom Z=-20.0,
    raw stock Z in [-24.0, +1.0], vise keep-out Z <= -21.5.
    """
    adv_dir = FIXTURES_DIR / "adversarial_gcode"
    adv_dir.mkdir(parents=True, exist_ok=True)

    rapid_crash = """%
O9001 (ADVERSARIAL: RAPID_COLLISION THROUGH SOLID STOCK AND PART)
(TOOL: T1 D10.0 Z3 FLUTES=3 STICKOUT=35.0)
(MATERIAL: 6061-T6)
G90 G21 G17 G54
T1 M06
S8000 M03
G00 X-60.0 Y0.0 Z25.0
G00 Z-10.0
G00 X60.0 Y0.0
G00 Z25.0
M05
M30
%
"""
    (adv_dir / "rapid_crash.nc").write_text(rapid_crash, encoding="utf-8")

    part_gouge = """%
O9002 (ADVERSARIAL: PART_GOUGE DEEP INTO FLOOR BELOW POCKET AND SOLID WALL)
(TOOL: T1 D10.0 Z3 FLUTES=3 STICKOUT=35.0)
(MATERIAL: 6061-T6)
G90 G21 G17 G54
T1 M06
S8000 M03
G00 X0.0 Y0.0 Z25.0
G00 Z5.0
G01 Z-8.0 F300.0
G01 Z-19.0 F200.0
G01 X20.0 Y0.0 F400.0
G00 Z5.0
G00 X45.0 Y-20.0
G01 Z-15.0 F200.0
G01 X45.0 Y20.0 F400.0
G00 Z25.0
M05
M30
%
"""
    (adv_dir / "part_gouge.nc").write_text(part_gouge, encoding="utf-8")

    physics_overload = """%
O9003 (ADVERSARIAL: SPINDLE_OVERLOAD / TOOL_DEFLECTION IN 304 STAINLESS)
(TOOL: T1 D10.0 Z4 FLUTES=4 STICKOUT=35.0)
(MATERIAL: 304_STAINLESS)
G90 G21 G17 G54
T1 M06
S3000 M03
G00 X-60.0 Y0.0 Z25.0
G00 Z5.0
G01 Z-15.0 F400.0
G01 X60.0 Y0.0 F8000.0
G00 Z25.0
M05
M30
%
"""
    (adv_dir / "physics_overload.nc").write_text(physics_overload, encoding="utf-8")

    empty_noop = """%
O9004 (ADVERSARIAL: EMPTY NO-OP / INCOMPLETE_MACHINING)
(TOOL: T1 D10.0 Z3 FLUTES=3 STICKOUT=35.0)
(MATERIAL: 6061-T6)
G90 G21 G17 G54
T1 M06
S6000 M03
G00 X0.0 Y0.0 Z50.0
G00 X10.0 Y10.0 Z50.0
G00 Z50.0
M05
M30
%
"""
    (adv_dir / "empty_noop.nc").write_text(empty_noop, encoding="utf-8")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_all() -> None:
    sb_step = FIXTURES_DIR / "rfq_simple_bracket" / "simple_bracket.step"
    sb_bodies = read_xcaf_summary(sb_step)
    assert len(sb_bodies) == 1, f"Expected 1 body in simple_bracket.step, got {sb_bodies}"
    sb_name, (dx, dy, dz) = sb_bodies[0]
    assert sb_name == "simple_bracket", f"Unexpected body name: {sb_name}"
    assert abs(dx - 100.0) < 0.1 and abs(dy - 60.0) < 0.1 and abs(dz - 20.0) < 0.1, (
        f"Unexpected simple_bracket dims: {(dx, dy, dz)}"
    )

    ba_step = FIXTURES_DIR / "rfq_brutal_assembly" / "brutal_assembly.step"
    ba_bodies = read_xcaf_summary(ba_step)
    expected = {
        "manifold_block": (80.0, 60.0, 25.0),
        "drive_shaft": (30.0, 30.0, 90.0),
        "mounting_plate": (140.0, 90.0, 3.0),
        "dfm_trap_housing": (70.0, 50.0, 40.0),
    }
    assert len(ba_bodies) == 4, f"Expected 4 bodies in brutal_assembly.step, got {ba_bodies}"
    seen = {name: dims for name, dims in ba_bodies}
    assert set(seen.keys()) == set(expected.keys()), f"Name mismatch: {seen.keys()} vs {expected.keys()}"
    for name, exp_dims in expected.items():
        actual = seen[name]
        for a, e in zip(actual, exp_dims):
            assert abs(a - e) < 0.1, f"{name} dimension mismatch: actual={actual}, expected={exp_dims}"

    for png_path in [
        FIXTURES_DIR / "rfq_simple_bracket" / "drawing_bracket.png",
        FIXTURES_DIR / "rfq_brutal_assembly" / "drawing_manifold.png",
    ]:
        with Image.open(png_path) as im:
            assert im.width <= 1024, f"{png_path} width {im.width} > 1024"
            assert im.height > 200, f"{png_path} height {im.height} too small"

    brutal_email_text = (FIXTURES_DIR / "rfq_brutal_assembly" / "rfq_email.txt").read_text(encoding="utf-8")
    for forbidden in ["0.015", "M6", "6H", "Ra 0.8", "0.8 µm", "0.8 um"]:
        assert forbidden not in brutal_email_text, f"Forbidden image-only string '{forbidden}' found in brutal email"

    for nc_name in ["rapid_crash.nc", "part_gouge.nc", "physics_overload.nc", "empty_noop.nc"]:
        p = FIXTURES_DIR / "adversarial_gcode" / nc_name
        assert p.is_file() and p.stat().st_size > 40, f"Missing or empty {p}"

    print("[generate_fixtures] Verified simple_bracket.step:", sb_bodies)
    print("[generate_fixtures] Verified brutal_assembly.step:", ba_bodies)
    print("[generate_fixtures] All fixtures generated and verified successfully.")


def main() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    bracket = build_simple_bracket()
    export_xcaf_step(
        [("simple_bracket", bracket, (0.0, 0.0, 0.0))],
        FIXTURES_DIR / "rfq_simple_bracket" / "simple_bracket.step",
    )
    generate_bracket_drawing(FIXTURES_DIR / "rfq_simple_bracket" / "drawing_bracket.png")

    manifold = build_manifold_block()
    shaft = build_drive_shaft()
    plate = build_mounting_plate()
    trap = build_dfm_trap_housing()
    export_xcaf_step(
        [
            ("manifold_block", manifold, (0.0, 0.0, 0.0)),
            ("drive_shaft", shaft, (-80.0, 0.0, -45.0)),
            ("mounting_plate", plate, (0.0, -95.0, 0.0)),
            ("dfm_trap_housing", trap, (95.0, 0.0, 0.0)),
        ],
        FIXTURES_DIR / "rfq_brutal_assembly" / "brutal_assembly.step",
        assembly_name="brutal_assembly",
    )
    generate_manifold_drawing(FIXTURES_DIR / "rfq_brutal_assembly" / "drawing_manifold.png")

    write_rfq_emails()
    write_adversarial_gcode()
    verify_all()


if __name__ == "__main__":
    main()
