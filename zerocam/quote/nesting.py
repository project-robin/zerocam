"""Commercial stock matching and nesting engine for mill bar, round bar, and sheet plate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from zerocam.config import (
    MCS_BOTTOM_CARRIER_HEIGHT_MM,
    MCS_TOP_FACING_ALLOWANCE_MM,
    MCS_XY_STOCK_MARGIN_MM,
    PROJECT_ROOT,
)
from zerocam.models import BarNestingResult, BodyFeatures, MaterialSpec, PartPolicyDecision

DEFAULT_MATERIALS_JSON_PATH = PROJECT_ROOT / "zerocam" / "cam" / "materials.json"

COMMERCIAL_BAR_LENGTH_MM = 3000.0
COMMERCIAL_SHEET_WIDTH_MM = 1220.0
COMMERCIAL_SHEET_LENGTH_MM = 2440.0
SHEET_EDGE_MARGIN_MM = 10.0
DEFAULT_KERF_MM = 3.0

_DEFAULT_RECT_BAR_WIDTHS_MM = [
    25.4, 38.1, 50.8, 63.5, 76.2, 80.0, 101.6, 110.0, 120.0, 127.0, 152.4, 180.0, 203.2, 254.0, 304.8
]
_DEFAULT_RECT_BAR_HEIGHTS_MM = [
    12.7, 19.05, 25.4, 30.0, 38.1, 45.0, 50.8, 63.5, 76.2, 101.6, 127.0
]
_DEFAULT_ROUND_DIAMETERS_MM = [
    12.7, 16.0, 20.0, 25.4, 30.0, 32.0, 35.0, 38.1, 40.0, 45.0, 50.8, 60.0, 63.5, 76.2, 80.0, 101.6, 127.0, 152.4
]
_DEFAULT_SHEET_THICKNESSES_MM = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]

_DEFAULT_MATERIALS: dict[str, dict[str, Any]] = {
    "AL6061-T6": {
        "material_id": "AL6061-T6",
        "name": "6061-T6 Aluminum",
        "aliases": ["al_6061", "6061", "6061-t6", "aluminum", "al6061"],
        "category": "aluminum",
        "density_g_cm3": 2.70,
        "specific_cutting_force_kc1_1_mpa": 700.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 280.0,
        "recommended_fz_mm": 0.06,
        "machinability_factor": 1.0,
        "raw_stock_cost_per_kg_usd": 7.50,
    },
    "AL7075-T6": {
        "material_id": "AL7075-T6",
        "name": "7075-T6 Aluminum",
        "aliases": ["al_7075", "7075", "7075-t6", "al7075"],
        "category": "aluminum",
        "density_g_cm3": 2.81,
        "specific_cutting_force_kc1_1_mpa": 780.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 250.0,
        "recommended_fz_mm": 0.055,
        "machinability_factor": 1.05,
        "raw_stock_cost_per_kg_usd": 11.50,
    },
    "SS304": {
        "material_id": "SS304",
        "name": "304 Stainless Steel",
        "aliases": ["ss_304", "304", "304ss", "304 stainless", "stainless steel"],
        "category": "stainless_steel",
        "density_g_cm3": 8.00,
        "specific_cutting_force_kc1_1_mpa": 2100.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 100.0,
        "recommended_fz_mm": 0.035,
        "machinability_factor": 2.1,
        "raw_stock_cost_per_kg_usd": 12.00,
    },
    "SS316": {
        "material_id": "SS316",
        "name": "316 Stainless Steel",
        "aliases": ["ss_316", "316", "316ss", "316 stainless"],
        "category": "stainless_steel",
        "density_g_cm3": 8.00,
        "specific_cutting_force_kc1_1_mpa": 2250.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 85.0,
        "recommended_fz_mm": 0.030,
        "machinability_factor": 2.25,
        "raw_stock_cost_per_kg_usd": 14.50,
    },
    "STEEL1018": {
        "material_id": "STEEL1018",
        "name": "1018 Mild Steel",
        "aliases": ["mild_steel_1018", "1018", "steel1018", "mild steel", "steel"],
        "category": "steel",
        "density_g_cm3": 7.87,
        "specific_cutting_force_kc1_1_mpa": 1700.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 150.0,
        "recommended_fz_mm": 0.045,
        "machinability_factor": 1.6,
        "raw_stock_cost_per_kg_usd": 5.50,
    },
    "BRASS360": {
        "material_id": "BRASS360",
        "name": "360 Free-Machining Brass",
        "aliases": ["brass_360", "360", "brass360", "brass"],
        "category": "brass",
        "density_g_cm3": 8.50,
        "specific_cutting_force_kc1_1_mpa": 650.0,
        "kc_exponent_mc": 0.22,
        "recommended_vc_m_min": 300.0,
        "recommended_fz_mm": 0.065,
        "machinability_factor": 0.85,
        "raw_stock_cost_per_kg_usd": 15.00,
    },
    "DELRIN_POM": {
        "material_id": "DELRIN_POM",
        "name": "Delrin Acetal (POM)",
        "aliases": ["delrin_pom", "delrin", "pom", "acetal"],
        "category": "polymer",
        "density_g_cm3": 1.41,
        "specific_cutting_force_kc1_1_mpa": 280.0,
        "kc_exponent_mc": 0.20,
        "recommended_vc_m_min": 340.0,
        "recommended_fz_mm": 0.080,
        "machinability_factor": 0.65,
        "raw_stock_cost_per_kg_usd": 11.00,
    },
}


def _enrich_material_defaults(spec: MaterialSpec) -> MaterialSpec:
    """Populate commercial bar/round/sheet standard sizes if omitted in JSON."""
    updates: dict[str, Any] = {}
    if not spec.available_bar_widths_mm:
        updates["available_bar_widths_mm"] = list(_DEFAULT_RECT_BAR_WIDTHS_MM)
    if not spec.available_bar_heights_mm:
        updates["available_bar_heights_mm"] = list(_DEFAULT_RECT_BAR_HEIGHTS_MM)
    if not spec.available_round_diameters_mm:
        updates["available_round_diameters_mm"] = list(_DEFAULT_ROUND_DIAMETERS_MM)
    if not spec.available_sheet_thicknesses_mm:
        updates["available_sheet_thicknesses_mm"] = list(_DEFAULT_SHEET_THICKNESSES_MM)
    return spec.model_copy(update=updates) if updates else spec


def load_materials_db(materials_path: str | Path | None = None) -> dict[str, MaterialSpec]:
    """Load material specs dynamically from zerocam/cam/materials.json with safe defaults."""
    db: dict[str, MaterialSpec] = {
        mat_id: _enrich_material_defaults(MaterialSpec.model_validate(payload))
        for mat_id, payload in _DEFAULT_MATERIALS.items()
    }

    candidate = Path(materials_path) if materials_path is not None else DEFAULT_MATERIALS_JSON_PATH
    if not candidate.is_file():
        return db

    try:
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except Exception:
        return db

    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        entries = [item for item in raw if isinstance(item, dict)]
    elif isinstance(raw, dict):
        inner = raw.get("materials") if "materials" in raw else raw
        if isinstance(inner, list):
            entries = [item for item in inner if isinstance(item, dict)]
        elif isinstance(inner, dict):
            for key, item in inner.items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("material_id", str(key))
                    entries.append(merged)

    for entry in entries:
        if "material_id" not in entry:
            continue
        try:
            spec = _enrich_material_defaults(MaterialSpec.model_validate(entry))
            db[spec.material_id.upper()] = spec
        except Exception:
            continue
    return db


def resolve_material(
    material_id_or_name: str | None,
    materials_db: dict[str, MaterialSpec] | None = None,
    materials_path: str | Path | None = None,
) -> MaterialSpec:
    """Resolve a material ID, Drex choice token, or human name to a MaterialSpec."""
    db = materials_db if materials_db is not None else load_materials_db(materials_path)
    if not material_id_or_name:
        return db["AL6061-T6"]

    token = material_id_or_name.strip().lower()
    for key, spec in db.items():
        if key.lower() == token or spec.material_id.lower() == token or spec.name.lower() == token:
            return spec
        if any(alias.lower() == token for alias in spec.aliases):
            return spec

    for spec in db.values():
        if token in spec.name.lower() or any(alias.lower() in token for alias in spec.aliases):
            return spec
    return db["AL6061-T6"]


def normalize_process_name(process: str) -> str:
    """Normalize process labels across CAD/Decision/CAM conventions."""
    p = (process or "").strip().lower()
    if "3plus2" in p or "3_plus_2" in p or "indexed_5axis" in p:
        return "3plus2_indexed_5axis"
    if "unsupported" in p or "bending" in p or "unmachinable" in p or "5axis" in p or "edm" in p:
        return "unmachinable"
    if "lathe" in p or "turn" in p:
        return "2_axis_lathe"
    if "sheet" in p or "laser" in p:
        return "sheet_metal_laser"
    return "3_axis_mill"


def _pick_at_least(candidates: list[float], required: float, step_mm: float = 5.0) -> float:
    ordered = sorted(float(c) for c in candidates if c > 0)
    for c in ordered:
        if c >= required - 1e-6:
            return c
    return round(math.ceil(required / step_mm) * step_mm, 2)


def _nest_round_bar(
    body: BodyFeatures,
    material: MaterialSpec,
    quantity: int,
    kerf_mm: float,
    facing_allowance_mm: float,
    xy_stock_margin: float,
) -> BarNestingResult:
    bbox = body.mcs_bbox or body.bbox
    dims = [bbox.dx, bbox.dy, bbox.dz]
    axis = body.rotational_axis

    if axis is not None:
        ax = [abs(float(v)) for v in axis]
        axis_idx = max(range(3), key=lambda idx: ax[idx])
        part_len = dims[axis_idx]
        radial_dims = [dims[i] for i in range(3) if i != axis_idx]
        part_od = max(radial_dims)
    else:
        sorted_dims = sorted(dims)
        part_od = sorted_dims[1]
        part_len = sorted_dims[2]

    if body.lathe_profile_radii_mm:
        zs_prof = [float(z) for z, _ in body.lathe_profile_radii_mm]
        max_r = max(float(r) for _, r in body.lathe_profile_radii_mm)
        if max_r > 0.0:
            part_od = max(part_od, 2.0 * max_r)
        if len(zs_prof) >= 2 and (axis is None or max(abs(float(v)) for v in axis) < 0.99):
            prof_len = max(zs_prof) - min(zs_prof)
            if prof_len > 1.0:
                part_len = prof_len

    # Align round bar selection with lathe CAM + verifier (>= max_od + 1.5mm)
    required_od = part_od + min(2.0 * xy_stock_margin, 1.5)
    bar_od = _pick_at_least(material.available_round_diameters_mm, required_od, step_mm=5.0)

    # Account for facing allowance on both ends plus parting kerf
    part_pitch = part_len + 2.0 * facing_allowance_mm + kerf_mm
    bar_length = max(COMMERCIAL_BAR_LENGTH_MM, part_pitch)
    usable_len = max(part_pitch, bar_length - 40.0)  # chuck jaw grip allowance at bar end
    parts_per_bar = max(1, int(math.floor((usable_len + kerf_mm) / part_pitch)))
    bars_required = max(1, int(math.ceil(quantity / parts_per_bar)))

    bar_area_mm2 = math.pi * (bar_od / 2.0) ** 2
    bar_volume_mm3 = bar_area_mm2 * bar_length
    finished_total_vol = parts_per_bar * max(1.0, body.volume_mm3)
    utilization_pct = round(min(99.9, max(0.01, 100.0 * finished_total_vol / bar_volume_mm3)), 2)
    scrap_pct = round(100.0 - utilization_pct, 2)

    density = material.density_g_cm3
    bar_weight_kg = (bar_volume_mm3 * density) / 1_000_000.0
    raw_stock_weight_kg = round(bar_weight_kg / parts_per_bar, 4)
    finished_part_weight_kg = round((body.volume_mm3 * density) / 1_000_000.0, 4)

    bar_cost_usd = bar_weight_kg * material.raw_stock_cost_per_kg_usd
    allocated_part_cost = bar_cost_usd / parts_per_bar
    remnant_frac = ((bars_required * parts_per_bar) - quantity) / float(parts_per_bar)
    remnant_handling_usd = (remnant_frac * bar_cost_usd * 0.15) / float(quantity)
    raw_cost_per_part = round(allocated_part_cost + remnant_handling_usd, 4)
    raw_cost_total = round(raw_cost_per_part * quantity, 2)

    return BarNestingResult(
        material_id=material.material_id,
        stock_form="round_bar",
        stock_spec_label=f"{material.material_id} Round Ø{bar_od:g} x {bar_length:g}mm",
        part_stock_dx_mm=round(bar_od, 2),
        part_stock_dy_mm=round(bar_od, 2),
        part_stock_dz_mm=round(part_len + 2.0 * facing_allowance_mm, 2),
        commercial_bar_length_mm=bar_length,
        commercial_bar_width_mm=bar_od,
        commercial_bar_height_mm=bar_od,
        commercial_bar_diameter_mm=bar_od,
        kerf_mm=kerf_mm,
        facing_allowance_mm=facing_allowance_mm,
        parts_per_bar=parts_per_bar,
        bars_required=bars_required,
        utilization_pct=utilization_pct,
        scrap_pct=scrap_pct,
        raw_stock_weight_kg=raw_stock_weight_kg,
        finished_part_weight_kg=finished_part_weight_kg,
        raw_material_cost_total_usd=raw_cost_total,
        raw_material_cost_per_part_usd=raw_cost_per_part,
    )


def _nest_sheet_plate(
    body: BodyFeatures,
    material: MaterialSpec,
    quantity: int,
    kerf_mm: float,
    facing_allowance_mm: float,
    xy_stock_margin: float,
) -> BarNestingResult:
    bbox = body.mcs_bbox or body.bbox
    sorted_dims = sorted([bbox.dx, bbox.dy, bbox.dz])
    part_thickness = body.sheet_metal.thickness_mm or sorted_dims[0]
    sheet_dx = sorted_dims[2]
    sheet_dy = sorted_dims[1]

    sheet_t = _pick_at_least(material.available_sheet_thicknesses_mm, part_thickness, step_mm=0.5)
    usable_w = COMMERCIAL_SHEET_WIDTH_MM - 2.0 * SHEET_EDGE_MARGIN_MM
    usable_l = COMMERCIAL_SHEET_LENGTH_MM - 2.0 * SHEET_EDGE_MARGIN_MM
    spacing = max(kerf_mm, xy_stock_margin)

    def _fit_count(a: float, b: float) -> int:
        nx = max(0, int(math.floor((usable_w + spacing) / (a + spacing))))
        ny = max(0, int(math.floor((usable_l + spacing) / (b + spacing))))
        return nx * ny

    parts_per_sheet = max(1, _fit_count(sheet_dx, sheet_dy), _fit_count(sheet_dy, sheet_dx))
    sheets_required = max(1, int(math.ceil(quantity / parts_per_sheet)))

    sheet_volume_mm3 = COMMERCIAL_SHEET_WIDTH_MM * COMMERCIAL_SHEET_LENGTH_MM * sheet_t
    finished_total_vol = parts_per_sheet * max(1.0, body.volume_mm3)
    utilization_pct = round(min(99.9, max(0.01, 100.0 * finished_total_vol / sheet_volume_mm3)), 2)
    scrap_pct = round(100.0 - utilization_pct, 2)

    density = material.density_g_cm3
    sheet_weight_kg = (sheet_volume_mm3 * density) / 1_000_000.0
    raw_stock_weight_kg = round(sheet_weight_kg / parts_per_sheet, 4)
    finished_part_weight_kg = round((body.volume_mm3 * density) / 1_000_000.0, 4)

    sheet_cost_usd = sheet_weight_kg * material.raw_stock_cost_per_kg_usd
    allocated_part_cost = sheet_cost_usd / parts_per_sheet
    remnant_frac = ((sheets_required * parts_per_sheet) - quantity) / float(parts_per_sheet)
    remnant_handling_usd = (remnant_frac * sheet_cost_usd * 0.12) / float(quantity)
    raw_cost_per_part = round(allocated_part_cost + remnant_handling_usd, 4)
    raw_cost_total = round(raw_cost_per_part * quantity, 2)

    return BarNestingResult(
        material_id=material.material_id,
        stock_form="sheet_plate",
        stock_spec_label=(
            f"{material.material_id} Sheet {COMMERCIAL_SHEET_WIDTH_MM:g}x"
            f"{COMMERCIAL_SHEET_LENGTH_MM:g}x{sheet_t:g}mm"
        ),
        part_stock_dx_mm=round(sheet_dx + 2.0 * xy_stock_margin, 2),
        part_stock_dy_mm=round(sheet_dy + 2.0 * xy_stock_margin, 2),
        part_stock_dz_mm=round(sheet_t, 2),
        commercial_bar_length_mm=COMMERCIAL_SHEET_LENGTH_MM,
        commercial_bar_width_mm=COMMERCIAL_SHEET_WIDTH_MM,
        commercial_bar_height_mm=sheet_t,
        kerf_mm=kerf_mm,
        facing_allowance_mm=facing_allowance_mm,
        parts_per_bar=parts_per_sheet,
        bars_required=sheets_required,
        utilization_pct=utilization_pct,
        scrap_pct=scrap_pct,
        raw_stock_weight_kg=raw_stock_weight_kg,
        finished_part_weight_kg=finished_part_weight_kg,
        raw_material_cost_total_usd=raw_cost_total,
        raw_material_cost_per_part_usd=raw_cost_per_part,
    )


def _nest_rectangular_bar(
    body: BodyFeatures,
    material: MaterialSpec,
    quantity: int,
    kerf_mm: float,
    facing_allowance_mm: float,
    xy_stock_margin: float,
    bottom_carrier_height: float,
) -> BarNestingResult:
    bbox = body.mcs_bbox or body.bbox
    stock_dx = bbox.dx + 2.0 * xy_stock_margin
    stock_dy = bbox.dy + 2.0 * xy_stock_margin
    stock_dz = bbox.dz + facing_allowance_mm + bottom_carrier_height

    bar_h = _pick_at_least(material.available_bar_heights_mm, stock_dz, step_mm=5.0)

    best_choice: tuple[float, float, float, int, float] | None = None
    # Evaluate both XY orientations along the 3000mm commercial bar
    for cut_len, cross_w in ((stock_dx, stock_dy), (stock_dy, stock_dx)):
        bar_w = _pick_at_least(material.available_bar_widths_mm, cross_w, step_mm=10.0)
        pitch = cut_len + kerf_mm
        bar_len = max(COMMERCIAL_BAR_LENGTH_MM, pitch)
        parts_per_bar = max(1, int(math.floor((bar_len + kerf_mm) / pitch)))
        bar_vol = bar_w * bar_h * bar_len
        alloc_vol = bar_vol / parts_per_bar
        if best_choice is None or alloc_vol < best_choice[0]:
            best_choice = (alloc_vol, bar_w, bar_len, parts_per_bar, bar_vol)

    assert best_choice is not None
    _, bar_w, bar_len, parts_per_bar, bar_vol = best_choice
    bars_required = max(1, int(math.ceil(quantity / parts_per_bar)))

    finished_total_vol = parts_per_bar * max(1.0, body.volume_mm3)
    utilization_pct = round(min(99.9, max(0.01, 100.0 * finished_total_vol / bar_vol)), 2)
    scrap_pct = round(100.0 - utilization_pct, 2)

    density = material.density_g_cm3
    bar_weight_kg = (bar_vol * density) / 1_000_000.0
    raw_stock_weight_kg = round(bar_weight_kg / parts_per_bar, 4)
    finished_part_weight_kg = round((body.volume_mm3 * density) / 1_000_000.0, 4)

    bar_cost_usd = bar_weight_kg * material.raw_stock_cost_per_kg_usd
    allocated_part_cost = bar_cost_usd / parts_per_bar
    remnant_frac = ((bars_required * parts_per_bar) - quantity) / float(parts_per_bar)
    remnant_handling_usd = (remnant_frac * bar_cost_usd * 0.15) / float(quantity)
    raw_cost_per_part = round(allocated_part_cost + remnant_handling_usd, 4)
    raw_cost_total = round(raw_cost_per_part * quantity, 2)

    return BarNestingResult(
        material_id=material.material_id,
        stock_form="rectangular_bar",
        stock_spec_label=f"{material.material_id} Bar {bar_w:g}x{bar_h:g}x{bar_len:g}mm",
        part_stock_dx_mm=round(stock_dx, 2),
        part_stock_dy_mm=round(stock_dy, 2),
        part_stock_dz_mm=round(stock_dz, 2),
        commercial_bar_length_mm=bar_len,
        commercial_bar_width_mm=bar_w,
        commercial_bar_height_mm=bar_h,
        kerf_mm=kerf_mm,
        facing_allowance_mm=facing_allowance_mm,
        parts_per_bar=parts_per_bar,
        bars_required=bars_required,
        utilization_pct=utilization_pct,
        scrap_pct=scrap_pct,
        raw_stock_weight_kg=raw_stock_weight_kg,
        finished_part_weight_kg=finished_part_weight_kg,
        raw_material_cost_total_usd=raw_cost_total,
        raw_material_cost_per_part_usd=raw_cost_per_part,
    )


def nest_body_stock(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    quantity: int = 1,
    materials_path: str | Path | None = None,
    kerf_mm: float = DEFAULT_KERF_MM,
    facing_allowance_mm: float = MCS_TOP_FACING_ALLOWANCE_MM,
    xy_stock_margin: float = MCS_XY_STOCK_MARGIN_MM,
    bottom_carrier_height: float = MCS_BOTTOM_CARRIER_HEIGHT_MM,
) -> BarNestingResult:
    """Match a machinable CAD body + policy decision to commercial bar, round, or sheet stock."""
    qty = max(1, int(quantity))
    materials_db = load_materials_db(materials_path)
    material = resolve_material(decision.material_id, materials_db=materials_db)
    proc = normalize_process_name(decision.process)

    if proc == "2_axis_lathe":
        return _nest_round_bar(
            body=body,
            material=material,
            quantity=qty,
            kerf_mm=kerf_mm,
            facing_allowance_mm=facing_allowance_mm,
            xy_stock_margin=xy_stock_margin,
        )
    if proc == "sheet_metal_laser":
        return _nest_sheet_plate(
            body=body,
            material=material,
            quantity=qty,
            kerf_mm=kerf_mm,
            facing_allowance_mm=facing_allowance_mm,
            xy_stock_margin=xy_stock_margin,
        )
    return _nest_rectangular_bar(
        body=body,
        material=material,
        quantity=qty,
        kerf_mm=kerf_mm,
        facing_allowance_mm=facing_allowance_mm,
        xy_stock_margin=xy_stock_margin,
        bottom_carrier_height=bottom_carrier_height,
    )
