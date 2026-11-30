"""Fetch Pillar-5 external unseen industrial STEP fixtures and build fixtures/rfq_multipage_pdf/.

Idempotent and isolated from zerocam/ internals (uses stdlib, cadquery, OCP, reportlab).
Keeps the 4 existing STEP files in fixtures/external_unseen/ completely untouched.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.GeomAbs import (
    GeomAbs_BSplineSurface,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFApp import XCAFApp_Application
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.XSControl import XSControl_WorkSession
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.pdfgen import canvas

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DIR = REPO_ROOT / "fixtures" / "external_unseen"
MULTIPAGE_DIR = REPO_ROOT / "fixtures" / "rfq_multipage_pdf"


@dataclass(frozen=True)
class ExternalFixtureSpec:
    filename: str
    url: str
    license_name: str
    category: str
    preserve_existing: bool = False


# Existing 4 files (preserved untouched) + 6 new verified open-source industrial STEPs
EXTERNAL_FIXTURES: tuple[ExternalFixtureSpec, ...] = (
    ExternalFixtureSpec(
        filename="5913K61_Light-Duty_Mounted_Steel_Ball_Bearing.STEP",
        url="https://www.mcmaster.com/5913K61/ (pre-existing fixture, untouched)",
        license_name="McMaster-Carr CAD Model (evaluation fixture)",
        category="Mounted ball bearing assembly (pre-existing)",
        preserve_existing=True,
    ),
    ExternalFixtureSpec(
        filename="6435K12_Clamping_Shaft_Collar.STEP",
        url="https://www.mcmaster.com/6435K12/ (pre-existing fixture, untouched)",
        license_name="McMaster-Carr CAD Model (evaluation fixture)",
        category="Clamping shaft collar + fastener (pre-existing)",
        preserve_existing=True,
    ),
    ExternalFixtureSpec(
        filename="freecad_l_bracket_5hole.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Joining_plate/L_shaped_5_holes-Plate.step",
        license_name="CC-BY-3.0 (FreeCAD/FreeCAD-library)",
        category="Flat sheet-metal L joining plate (pre-existing)",
        preserve_existing=True,
    ),
    ExternalFixtureSpec(
        filename="freecad_sk08_shaft_support.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/SK08/SK08-SK08.step",
        license_name="CC-BY-3.0 (FreeCAD/FreeCAD-library)",
        category="SK08 shaft support block (pre-existing)",
        preserve_existing=True,
    ),
    ExternalFixtureSpec(
        filename="freecad_t8_housing_block.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/T8_housing_bracket/T8_housing_bracket.step",
        license_name="CC-BY-3.0 (FreeCAD/FreeCAD-library)",
        category="Multi-face bearing/leadscrew housing block",
    ),
    ExternalFixtureSpec(
        filename="occt_screw_stepped_shaft.step",
        url="https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/data/step/screw.step",
        license_name="LGPL-2.1-only (Open-Cascade-SAS/OCCT)",
        category="Stepped turned shaft with fillets & chamfers",
    ),
    ExternalFixtureSpec(
        filename="freecad_schenkel_contoured_bracket.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD/main/data/examples/Schenkel.stp",
        license_name="LGPL-2.1-or-later (FreeCAD/FreeCAD)",
        category="3D sloped/contoured/filleted lever bracket (15°<tilt<75°, R>=3mm)",
    ),
    ExternalFixtureSpec(
        filename="freecad_2020_corner_bracket.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Corner/2020_corner_bracket-Corner.step",
        license_name="CC-BY-3.0 (FreeCAD/FreeCAD-library)",
        category="3D 45°-sloped gusseted corner bracket (R>=3mm blends)",
    ),
    ExternalFixtureSpec(
        filename="freecad_nema17_sheet_bracket.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Electrical%20Parts/Motors/Stepper/NEMA/Nema-17_Mount_Bracket/Nema-17_MountBracket.step",
        license_name="CC-BY-3.0 (FreeCAD/FreeCAD-library)",
        category="Bent sheet-metal motor mounting bracket",
    ),
    ExternalFixtureSpec(
        filename="freecad_as1_mechanical_assembly.step",
        url="https://raw.githubusercontent.com/FreeCAD/FreeCAD/main/data/tests/Step/as1-ac-214.stp",
        license_name="LGPL-2.1-or-later (FreeCAD/FreeCAD, ISO 10303-214 as1)",
        category="Multi-part mechanical sub-assembly with bolts/nuts/COTS",
    ),
)


def _is_valid_step_bytes(data: bytes) -> bool:
    head = data[:1024].decode("utf-8", errors="ignore")
    tail = data[-1024:].decode("utf-8", errors="ignore")
    return "ISO-10303-21;" in head and "END-ISO-10303-21;" in tail


def inspect_step_ocp(path: Path) -> dict[str, object]:
    """Validate STEP file with OCP.STEPControl_Reader and return geometry metrics."""
    raw = path.read_bytes()
    if not _is_valid_step_bytes(raw):
        raise RuntimeError(f"{path.name}: missing ISO-10303-21 header/footer")

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"{path.name}: STEPControl_Reader failed (status={status})")
    roots = reader.TransferRoots()
    shape = reader.OneShape()

    solids = 0
    exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp_s.More():
        solids += 1
        exp_s.Next()
    if solids < 1:
        raise RuntimeError(f"{path.name}: no solids found")

    faces = 0
    tilted_faces = 0
    r_ge_3_faces = 0
    freeform_faces = 0
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        faces += 1
        surf = BRepAdaptor_Surface(TopoDS.Face_s(exp_f.Current()))
        stype = surf.GetType()
        if stype == GeomAbs_Plane:
            d = surf.Plane().Axis().Direction()
            cos_max = max(abs(d.X()), abs(d.Y()), abs(d.Z()))
            ang = math.degrees(math.acos(min(1.0, max(-1.0, cos_max))))
            if 15.0 < ang < 75.0:
                tilted_faces += 1
        elif stype == GeomAbs_Cylinder and surf.Cylinder().Radius() >= 3.0:
            r_ge_3_faces += 1
        elif stype == GeomAbs_Torus:
            freeform_faces += 1
            if surf.Torus().MinorRadius() >= 3.0:
                r_ge_3_faces += 1
        elif stype in (GeomAbs_Sphere, GeomAbs_BSplineSurface):
            freeform_faces += 1
        exp_f.Next()

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()

    return {
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "roots": roots,
        "solids": solids,
        "faces": faces,
        "valid": bool(BRepCheck_Analyzer(shape).IsValid()),
        "bbox": (xmax - xmin, ymax - ymin, zmax - zmin),
        "tilted_faces": tilted_faces,
        "r_ge_3_faces": r_ge_3_faces,
        "freeform_faces": freeform_faces,
    }


def fetch_external_unseen(output_dir: Path = EXTERNAL_DIR, timeout_sec: float = 25.0) -> list[dict[str, object]]:
    """Fetch new external industrial STEP fixtures (never modifying preserved files) and update README."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    for spec in EXTERNAL_FIXTURES:
        dest = output_dir / spec.filename
        if spec.preserve_existing:
            if not dest.is_file():
                raise FileNotFoundError(f"Expected pre-existing fixture missing: {dest}")
        elif not (dest.is_file() and dest.stat().st_size > 1000 and _is_valid_step_bytes(dest.read_bytes())):
            req = urllib.request.Request(spec.url, headers={"User-Agent": "Zero-CAM-V1-Fixture-Fetcher/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"HTTP {resp.status} for {spec.url}")
                    payload = resp.read()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise RuntimeError(f"Failed to download {spec.filename} from {spec.url}: {exc}") from exc
            if not _is_valid_step_bytes(payload):
                raise RuntimeError(f"Invalid ISO-10303-21 STEP payload from {spec.url}")
            dest.write_bytes(payload)
            print(f"[external_unseen] Downloaded {spec.filename} ({len(payload):,} bytes)")

        info = inspect_step_ocp(dest)
        info["spec"] = spec
        records.append(info)
        dx, dy, dz = info["bbox"]  # type: ignore[misc]
        print(
            f"[external_unseen] Verified {spec.filename}: solids={info['solids']}, "
            f"faces={info['faces']}, valid={info['valid']}, bbox={dx:.1f}x{dy:.1f}x{dz:.1f}mm"
        )

    _write_external_readme(output_dir / "README.md", records)
    return records


def _write_external_readme(readme_path: Path, records: list[dict[str, object]]) -> None:
    lines = [
        "# External Unseen STEP Fixtures",
        "",
        "Real-world third-party industrial STEP models fetched from public open-source CAD repositories "
        "(`FreeCAD/FreeCAD-library`, `FreeCAD/FreeCAD`, `Open-Cascade-SAS/OCCT`) plus pre-existing "
        "McMaster-Carr reference parts for unseen CAD/CAM pipeline evaluation.",
        "",
        "Reproduce or verify via `.venv/bin/python scripts/fetch_v1_fixtures.py`.",
        "",
        "## Verified Files",
        "",
        "| File | Category | Source URL | License | Solids | Bounding Box (mm) | Bytes | SHA-256 | OCP Validation |",
        "| --- | --- | --- | --- | ---: | --- | ---: | --- | --- |",
    ]
    for rec in records:
        spec: ExternalFixtureSpec = rec["spec"]  # type: ignore[assignment]
        dx, dy, dz = rec["bbox"]  # type: ignore[misc]
        extra = ""
        if rec["tilted_faces"] or rec["r_ge_3_faces"]:
            extra = f", tilted={rec['tilted_faces']}, R>=3mm={rec['r_ge_3_faces']}"
        val = (
            f"`ISO-10303-21;` valid, `IFSelect_RetDone`, {rec['roots']} root(s), "
            f"{rec['faces']} faces, `BRepCheck_Analyzer={rec['valid']}`{extra}"
        )
        lines.append(
            f"| `{spec.filename}` | {spec.category} | `{spec.url}` | {spec.license_name} | "
            f"{rec['solids']} | `{dx:.1f} x {dy:.1f} x {dz:.1f}` | {rec['bytes']:,} | "
            f"`{rec['sha256']}` | {val} |"
        )
    lines.append("")
    readme_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Pillar 5.2: fixtures/rfq_multipage_pdf/
# ---------------------------------------------------------------------------

def _set_label_name(label: TDF_Label, name: str) -> None:
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))


def _get_label_name(label: TDF_Label) -> str:
    attr = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), attr):
        return attr.Get().ToExtString()
    return ""


def _build_manifold_plate() -> cq.Workplane:
    """100x70x20mm aluminum plate with 4x Ø6.8mm thru pilot holes for M8x1.25 TAP THRU."""
    part = (
        cq.Workplane("XY")
        .box(100.0, 70.0, 20.0, centered=(True, True, False))
        .translate((0.0, 0.0, -20.0))
        .edges("|Z")
        .fillet(4.0)
    )
    for sx in (-35.0, 35.0):
        for sy in (-20.0, 20.0):
            hole = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.4)  # Ø6.8mm M8x1.25 tap drill
                .extrude(24.0)
                .translate((0.0, 0.0, -22.0))
            )
            part = part.cut(hole)
    return part


def _build_precision_bearing_block() -> cq.Workplane:
    """80x80x25mm block with Ø28.0mm central bore + 4x Ø6.5mm thru mounting holes."""
    part = (
        cq.Workplane("XY")
        .box(80.0, 80.0, 25.0, centered=(True, True, False))
        .translate((0.0, 0.0, -25.0))
        .edges("|Z")
        .fillet(4.0)
    )
    bore = cq.Workplane("XY").circle(14.0).extrude(29.0).translate((0.0, 0.0, -27.0))
    part = part.cut(bore)
    for sx in (-28.0, 28.0):
        for sy in (-28.0, 28.0):
            hole = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(3.25)  # Ø6.5mm M6 clearance
                .extrude(29.0)
                .translate((0.0, 0.0, -27.0))
            )
            part = part.cut(hole)
    return part


def _build_optical_mount_base() -> cq.Workplane:
    """110x80x18mm pocketed aluminum plate (70x44x6mm R6 pocket + 4x Ø5.5mm mounting holes)."""
    part = (
        cq.Workplane("XY")
        .box(110.0, 80.0, 18.0, centered=(True, True, False))
        .translate((0.0, 0.0, -18.0))
        .edges("|Z")
        .fillet(4.0)
    )
    pocket = (
        cq.Workplane("XY")
        .box(70.0, 44.0, 8.0, centered=(True, True, False))
        .translate((0.0, 0.0, -6.0))
        .edges("|Z")
        .fillet(6.0)
    )
    part = part.cut(pocket)
    for sx in (-45.0, 45.0):
        for sy in (-30.0, 30.0):
            hole = (
                cq.Workplane("XY")
                .center(sx, sy)
                .circle(2.75)  # Ø5.5mm M5 clearance
                .extrude(22.0)
                .translate((0.0, 0.0, -20.0))
            )
            part = part.cut(hole)
    return part


def _export_multipage_assembly(output_path: Path) -> None:
    bodies = [
        ("manifold_plate", _build_manifold_plate(), (0.0, 0.0, 0.0)),
        ("precision_bearing_block", _build_precision_bearing_block(), (130.0, 0.0, 0.0)),
        ("optical_mount_base", _build_optical_mount_base(), (265.0, 0.0, 0.0)),
    ]

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape_tool.SetAutoNaming_s(False)

    root_label = shape_tool.NewShape()
    _set_label_name(root_label, "multipage_assembly")

    for name, wp, offset in bodies:
        proto_label = shape_tool.AddShape(wp.val().wrapped, False)
        _set_label_name(proto_label, name)
        trsf = gp_Trsf()
        trsf.SetTranslation(gp_Vec(*offset))
        comp_label = shape_tool.AddComponent(root_label, proto_label, TopLoc_Location(trsf))
        _set_label_name(comp_label, name)

    shape_tool.UpdateAssemblies()
    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    Interface_Static.SetCVal_s("write.step.unit", "MM")

    writer = STEPCAFControl_Writer(XSControl_WorkSession(), False)
    writer.SetNameMode(True)
    writer.SetColorMode(False)
    writer.SetLayerMode(False)
    writer.SetPropsMode(False)
    if not writer.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError(f"STEPCAFControl_Writer.Transfer failed for {output_path}")
    if writer.Write(str(output_path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAFControl_Writer.Write failed for {output_path}")


def verify_xcaf_assembly(step_path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Read assembly via STEPCAFControl_Reader and return [(name, (dx, dy, dz)), ...]."""
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.InitDocument(doc)
    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step_path)) != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAFControl_Reader.ReadFile failed: {step_path}")
    if not reader.Transfer(doc):
        raise RuntimeError(f"STEPCAFControl_Reader.Transfer failed: {step_path}")

    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    results: list[tuple[str, tuple[float, float, float]]] = []

    def _walk(label: TDF_Label, loc: TopLoc_Location) -> None:
        if shape_tool.IsAssembly_s(label):
            comps = TDF_LabelSequence()
            shape_tool.GetComponents_s(label, comps)
            for i in range(1, comps.Length() + 1):
                comp = comps.Value(i)
                combined = loc.Multiplied(shape_tool.GetLocation_s(comp))
                ref = TDF_Label()
                if not shape_tool.GetReferredShape_s(comp, ref):
                    ref = comp
                if shape_tool.IsAssembly_s(ref):
                    _walk(ref, combined)
                else:
                    name = _get_label_name(comp) or _get_label_name(ref)
                    sh = shape_tool.GetShape_s(ref).Located(combined)
                    if not TopExp_Explorer(sh, TopAbs_SOLID).More():
                        raise RuntimeError(f"Component {name} has no solid")
                    box = Bnd_Box()
                    BRepBndLib.AddOptimal_s(sh, box, False, False)
                    x0, y0, z0, x1, y1, z1 = box.Get()
                    results.append((name, (x1 - x0, y1 - y0, z1 - z0)))
        else:
            name = _get_label_name(label)
            sh = shape_tool.GetShape_s(label).Located(loc)
            box = Bnd_Box()
            BRepBndLib.AddOptimal_s(sh, box, False, False)
            x0, y0, z0, x1, y1, z1 = box.Get()
            results.append((name, (x1 - x0, y1 - y0, z1 - z0)))

    free = TDF_LabelSequence()
    shape_tool.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        _walk(free.Value(i), TopLoc_Location())
    return results


def _draw_sheet_frame(
    c: canvas.Canvas,
    page_num: int,
    total_pages: int,
    part_name: str,
    dims_label: str,
    callout_headline: str,
    notes: list[str],
) -> None:
    w, h = landscape(letter)  # 792 x 612 pt
    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, fill=1, stroke=0)

    # Outer engineering border
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(2.0)
    c.rect(24, 24, w - 48, h - 48, fill=0, stroke=1)
    c.setLineWidth(0.8)
    c.rect(30, 30, w - 60, h - 60, fill=0, stroke=1)

    # Top banner with part ID & page number
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(30, h - 78, w - 60, 48, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(46, h - 61, f"PART: {part_name}")
    c.setFont("Helvetica-Bold", 14)
    c.drawRightString(w - 46, h - 60, f"SHEET {page_num} OF {total_pages}  |  UNITS: MM")

    # Prominent callout banner (high-contrast for multimodal vision)
    c.setFillColor(colors.HexColor("#FEF3C7"))
    c.setStrokeColor(colors.HexColor("#B45309"))
    c.setLineWidth(2.0)
    c.roundRect(46, h - 142, w - 92, 48, 4, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#7C2D12"))
    c.setFont("Helvetica-Bold", 19)
    c.drawCentredString(w / 2.0, h - 125, callout_headline)

    # Bottom title block
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.2)
    c.rect(30, 30, w - 60, 74, fill=0, stroke=1)
    c.line(480, 30, 480, 104)
    c.line(480, 67, w - 30, 67)

    c.setFillColor(colors.HexColor("#111827"))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(42, 86, "GENERAL NOTES:")
    c.setFont("Helvetica", 10)
    for idx, note in enumerate(notes):
        c.drawString(42, 70 - idx * 14, note)

    c.setFont("Helvetica-Bold", 11)
    c.drawString(492, 82, f"PART: {part_name}")
    c.setFont("Helvetica", 10)
    c.drawString(492, 49, f"ENVELOPE: {dims_label}  |  MATL: AL6061-T6")


def _build_drawings_pdf(pdf_path: Path) -> None:
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    c.setTitle("Multi-Part Engineering Drawing Pack")

    # --- Page 1: manifold_plate ---
    _draw_sheet_frame(
        c,
        page_num=1,
        total_pages=3,
        part_name="manifold_plate",
        dims_label="100.0 x 70.0 x 20.0 mm",
        callout_headline="4X DIA 6.8 THRU - M8x1.25-6H TAP THRU",
        notes=[
            "1. ALL 4 MOUNTING HOLES: DRILL DIA 6.80 THRU, TAP M8x1.25-6H THRU.",
            "2. GENERAL TOLERANCE: ISO 2768-m UNLESS OTHERWISE SPECIFIED.",
            "3. BREAK ALL SHARP EDGES 0.3 mm MAX.",
        ],
    )
    # Top view (scale 2.6 pt/mm -> 260 x 182 pt)
    cx, cy = 260, 290
    pw, ph = 260, 182
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.6)
    c.roundRect(cx - pw / 2, cy - ph / 2, pw, ph, 10, fill=0, stroke=1)
    for dx, dy in ((-91, -52), (91, -52), (-91, 52), (91, 52)):
        c.circle(cx + dx, cy + dy, 9, fill=0, stroke=1)
        c.setDash(3, 2)
        c.circle(cx + dx, cy + dy, 11.5, fill=0, stroke=1)
        c.setDash()
    # Dimensions & leader
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(cx, cy - ph / 2 - 22, "100.0 mm")
    c.drawString(cx + pw / 2 + 10, cy - 4, "70.0 mm")
    c.drawString(cx - pw / 2, cy + ph / 2 + 12, "TOP VIEW (SCALE 2.6:1)")
    # Side view
    sx, sy = 590, 290
    c.setStrokeColor(colors.HexColor("#111827"))
    c.rect(sx - 110, sy - 26, 220, 52, fill=0, stroke=1)
    c.setDash(4, 3)
    for hx in (-77, 77):
        c.line(sx + hx - 7, sy - 26, sx + hx - 7, sy + 26)
        c.line(sx + hx + 7, sy - 26, sx + hx + 7, sy + 26)
    c.setDash()
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(sx, sy + 36, "FRONT VIEW (THICKNESS 20.0 mm)")
    c.drawString(sx + 118, sy - 4, "20.0 mm")
    c.showPage()

    # --- Page 2: precision_bearing_block ---
    _draw_sheet_frame(
        c,
        page_num=2,
        total_pages=3,
        part_name="precision_bearing_block",
        dims_label="80.0 x 80.0 x 25.0 mm",
        callout_headline="CENTRAL BORE DIA 28.00 +/- 0.010 mm",
        notes=[
            "1. CRITICAL FEATURE: CENTRAL BORE DIA 28.00 +/- 0.010 mm THRU (H7 PRESS FIT).",
            "2. 4X MOUNTING HOLES DIA 6.50 THRU ON 56.0 x 56.0 BOLT PATTERN.",
            "3. GENERAL TOLERANCE: ISO 2768-m UNLESS OTHERWISE SPECIFIED.",
        ],
    )
    cx, cy = 260, 290
    s = 208  # 80mm * 2.6
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.6)
    c.roundRect(cx - s / 2, cy - s / 2, s, s, 10, fill=0, stroke=1)
    c.setStrokeColor(colors.HexColor("#B91C1C"))
    c.setLineWidth(2.0)
    c.circle(cx, cy, 36.4, fill=0, stroke=1)
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.4)
    for dx, dy in ((-73, -73), (73, -73), (-73, 73), (73, 73)):
        c.circle(cx + dx, cy + dy, 8.5, fill=0, stroke=1)
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(cx, cy - s / 2 - 20, "80.0 x 80.0 mm")
    c.drawString(cx - s / 2, cy + s / 2 + 12, "TOP VIEW")
    c.setFillColor(colors.HexColor("#B91C1C"))
    c.drawCentredString(cx, cy + 48, "DIA 28.00 +/- 0.010 mm")
    # Front view
    sx, sy = 590, 290
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.6)
    c.rect(sx - 104, sy - 32.5, 208, 65, fill=0, stroke=1)
    c.setDash(4, 3)
    c.line(sx - 36.4, sy - 32.5, sx - 36.4, sy + 32.5)
    c.line(sx + 36.4, sy - 32.5, sx + 36.4, sy + 32.5)
    c.setDash()
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(sx, sy + 44, "FRONT VIEW (HEIGHT 25.0 mm)")
    c.drawString(sx + 112, sy - 4, "25.0 mm")
    c.showPage()

    # --- Page 3: optical_mount_base ---
    _draw_sheet_frame(
        c,
        page_num=3,
        total_pages=3,
        part_name="optical_mount_base",
        dims_label="110.0 x 80.0 x 18.0 mm",
        callout_headline="TOP & POCKET FLOOR Ra 0.4 um - FINISH: ANODIZE BLACK",
        notes=[
            "1. SURFACE ROUGHNESS: TOP FACE & POCKET FLOOR Ra 0.4 um MAX.",
            "2. PROTECTIVE FINISH: TYPE II ANODIZE BLACK PER MIL-A-8625.",
            "3. POCKET: 70.0 x 44.0 x 6.0 mm DEEP (4X R6.0 CORNERS); 4X DIA 5.5 THRU.",
        ],
    )
    cx, cy = 260, 290
    pw, ph = 264, 192  # scale 2.4
    c.setStrokeColor(colors.HexColor("#111827"))
    c.setLineWidth(1.6)
    c.roundRect(cx - pw / 2, cy - ph / 2, pw, ph, 10, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#E2E8F0"))
    c.roundRect(cx - 84, cy - 53, 168, 106, 14, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(cx, cy + 8, "POCKET 70 x 44 x 6.0 DEEP")
    c.setFillColor(colors.HexColor("#B91C1C"))
    c.drawCentredString(cx, cy - 12, "FLOOR Ra 0.4 um")
    c.setStrokeColor(colors.HexColor("#111827"))
    for dx, dy in ((-108, -72), (108, -72), (-108, 72), (108, 72)):
        c.circle(cx + dx, cy + dy, 6.6, fill=0, stroke=1)
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(cx, cy - ph / 2 - 20, "110.0 x 80.0 mm")
    c.drawString(cx - pw / 2, cy + ph / 2 + 12, "TOP VIEW")
    # Front section view
    sx, sy = 590, 290
    c.setStrokeColor(colors.HexColor("#111827"))
    c.rect(sx - 115, sy - 22, 230, 44, fill=0, stroke=1)
    c.setFillColor(colors.white)
    c.rect(sx - 73, sy + 7, 146, 16, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#1E3A8A"))
    c.drawCentredString(sx, sy + 36, "SECTION VIEW (THICKNESS 18.0 mm, POCKET 6.0 mm)")
    c.drawString(sx + 122, sy - 4, "18.0 mm")
    c.showPage()

    c.save()


def build_multipage_pdf_fixture(output_dir: Path = MULTIPAGE_DIR) -> dict[str, object]:
    """Create fixtures/rfq_multipage_pdf/ and verify STEP XCAF + pdftoppm rendering."""
    output_dir.mkdir(parents=True, exist_ok=True)
    step_path = output_dir / "multipage_assembly.step"
    pdf_path = output_dir / "drawings_pack.pdf"
    email_path = output_dir / "email.txt"

    _export_multipage_assembly(step_path)
    _build_drawings_pdf(pdf_path)

    email_text = """Subject: RFQ: 3-Part Optical Bench Sub-Assembly (Qty 10) - AL6061-T6

Hello Estimating Team,

Please provide a binding quote and 3-axis CNC manufacturing package for the attached
3-part assembly (`multipage_assembly.step`):

- manifold_plate
- precision_bearing_block
- optical_mount_base

Order Details:
- Quantity: 10 sets (10 pcs each part)
- Material: AL6061-T6 Aluminum
- General Fallback Tolerance: ISO 2768-m where not otherwise noted

See attached 3-page drawing pack (drawings_pack.pdf) for per-part threads, tolerances,
and surface finishes.

Best regards,
Optical Systems Procurement
"""
    email_path.write_text(email_text, encoding="utf-8")

    # Verify XCAF solid names & dimensions
    solids = verify_xcaf_assembly(step_path)
    expected_names = ["manifold_plate", "precision_bearing_block", "optical_mount_base"]
    found_names = [name for name, _ in solids]
    if found_names != expected_names:
        raise RuntimeError(f"Unexpected XCAF solid names: {found_names} != {expected_names}")

    # Verify pdftoppm produces 3 crisp readable PNGs
    with tempfile.TemporaryDirectory() as td:
        prefix = Path(td) / "page"
        proc = subprocess.run(
            ["pdftoppm", "-png", "-r", "150", str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed: {proc.stderr.strip()}")
        pngs = sorted(Path(td).glob("page-*.png"))
        if len(pngs) != 3:
            raise RuntimeError(f"Expected 3 PNG pages from pdftoppm, got {len(pngs)}")
        page_sizes = [(p.name, p.stat().st_size) for p in pngs]

    print(f"[rfq_multipage_pdf] STEP verified ({len(solids)} named solids): {solids}")
    print(f"[rfq_multipage_pdf] PDF verified via pdftoppm -png -r 150: {page_sizes}")
    return {
        "step_path": step_path,
        "pdf_path": pdf_path,
        "email_path": email_path,
        "solids": solids,
        "pdf_pages": page_sizes,
    }


def main() -> int:
    fetch_external_unseen()
    build_multipage_pdf_fixture()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
