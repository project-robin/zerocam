"""Cutting physics engine and engineering catalog loader for Module D verification."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from zerocam.config import (
    FINISH_DEFLECTION_LIMIT_MM,
    MACHINE_MAX_POWER_KW,
    MACHINE_MAX_RPM,
    PROJECT_ROOT,
    ROUGH_DEFLECTION_LIMIT_MM,
    TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM,
)
from zerocam.models import (
    MaterialSpec,
    PhysicsSample,
    ToolSpec,
    VerificationErrorCode,
    VerificationIssue,
)
from zerocam.verify.gcode_parser import ToolAnnotation

DEFAULT_MATERIALS_PATH = PROJECT_ROOT / "zerocam" / "cam" / "materials.json"
DEFAULT_TOOL_LIBRARY_PATH = PROJECT_ROOT / "zerocam" / "cam" / "tool_library.json"

SPINDLE_EFFICIENCY = 0.85

# Embedded fallback material constants when standalone verify is invoked without cam/ DB
_FALLBACK_MATERIALS: dict[str, dict[str, Any]] = {
    "AL6061-T6": {
        "material_id": "AL6061-T6",
        "name": "6061-T6 Aluminum",
        "aliases": ["al_6061", "6061", "6061-t6", "aluminum", "al6061", "al6061-t6"],
        "category": "aluminum",
        "density_g_cm3": 2.70,
        "specific_cutting_force_kc1_1_mpa": 700.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 280.0,
        "recommended_fz_mm": 0.06,
    },
    "AL7075-T6": {
        "material_id": "AL7075-T6",
        "name": "7075-T6 Aluminum",
        "aliases": ["al_7075", "7075", "7075-t6", "al7075"],
        "category": "aluminum",
        "density_g_cm3": 2.81,
        "specific_cutting_force_kc1_1_mpa": 800.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 240.0,
        "recommended_fz_mm": 0.055,
    },
    "SS304": {
        "material_id": "SS304",
        "name": "304 Stainless Steel",
        "aliases": ["ss_304", "304", "304ss", "304_stainless", "304 stainless", "stainless steel"],
        "category": "stainless_steel",
        "density_g_cm3": 8.00,
        "specific_cutting_force_kc1_1_mpa": 2100.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 90.0,
        "recommended_fz_mm": 0.035,
    },
    "SS316": {
        "material_id": "SS316",
        "name": "316 Stainless Steel",
        "aliases": ["ss_316", "316", "316ss", "316_stainless", "316 stainless"],
        "category": "stainless_steel",
        "density_g_cm3": 8.00,
        "specific_cutting_force_kc1_1_mpa": 2250.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 80.0,
        "recommended_fz_mm": 0.030,
    },
    "STEEL1018": {
        "material_id": "STEEL1018",
        "name": "1018 Mild Steel",
        "aliases": ["mild_steel_1018", "1018", "steel_1018", "mild_steel", "steel"],
        "category": "steel",
        "density_g_cm3": 7.87,
        "specific_cutting_force_kc1_1_mpa": 1800.0,
        "kc_exponent_mc": 0.25,
        "recommended_vc_m_min": 140.0,
        "recommended_fz_mm": 0.045,
    },
    "BRASS360": {
        "material_id": "BRASS360",
        "name": "360 Free-Machining Brass",
        "aliases": ["brass_360", "360_brass", "brass"],
        "category": "brass",
        "density_g_cm3": 8.50,
        "specific_cutting_force_kc1_1_mpa": 550.0,
        "kc_exponent_mc": 0.22,
        "recommended_vc_m_min": 250.0,
        "recommended_fz_mm": 0.06,
    },
    "DELRIN_POM": {
        "material_id": "DELRIN_POM",
        "name": "Delrin Acetal (POM)",
        "aliases": ["delrin", "pom", "acetal", "delrin_pom"],
        "category": "plastic",
        "density_g_cm3": 1.41,
        "specific_cutting_force_kc1_1_mpa": 220.0,
        "kc_exponent_mc": 0.20,
        "recommended_vc_m_min": 350.0,
        "recommended_fz_mm": 0.08,
    },
}


@dataclass
class CutEngagement:
    """Measured local engagement and kinematics for a single toolpath segment."""

    line_number: int
    gcode_line: str
    setup_id: str
    t_sec: float
    x: float
    y: float
    z: float
    operation: str
    tool_id: str
    tool_diameter_mm: float
    flute_count: int
    stickout_mm: float
    youngs_modulus_gpa: float
    spindle_rpm: int
    feed_mm_min: float
    axial_doc_mm: float
    radial_woc_mm: float
    engaged_area_mm2: float
    is_plunge_or_drill: bool = False
    is_finishing: bool = False
    is_lathe: bool = False
    lathe_work_dia_mm: float = 0.0


@dataclass
class PhysicsEvaluationResult:
    """Aggregated physics trace and violations from evaluating cutting moves."""

    samples: list[PhysicsSample]
    issues: list[VerificationIssue]
    max_cutting_force_n: float = 0.0
    max_spindle_power_kw: float = 0.0
    max_torque_nm: float = 0.0
    max_deflection_mm: float = 0.0
    max_rpm_observed: int = 0
    physics_violation_count: int = 0


def load_materials_catalog(materials_path: Path | None = None) -> dict[str, MaterialSpec]:
    """Load material catalog read-only from `zerocam/cam/materials.json` with fallback."""
    path = materials_path or DEFAULT_MATERIALS_PATH
    catalog: dict[str, MaterialSpec] = {
        mid: MaterialSpec.model_validate(data) for mid, data in _FALLBACK_MATERIALS.items()
    }
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("materials", raw) if isinstance(raw, dict) else raw
            if isinstance(items, dict):
                iter_items = list(items.values())
            elif isinstance(items, list):
                iter_items = items
            else:
                iter_items = []
            for entry in iter_items:
                if isinstance(entry, dict) and entry.get("material_id"):
                    spec = MaterialSpec.model_validate(entry)
                    catalog[spec.material_id] = spec
        except Exception:
            pass
    return catalog


def resolve_material_spec(
    material_id: str | None,
    materials_path: Path | None = None,
) -> MaterialSpec:
    """Resolve a material ID or alias (e.g. `304_STAINLESS` -> `SS304`)."""
    catalog = load_materials_catalog(materials_path)
    if not material_id:
        return catalog["AL6061-T6"]

    query = material_id.strip()
    if query in catalog:
        return catalog[query]

    norm = query.lower().replace("-", "_").replace(" ", "_")
    for spec in catalog.values():
        if spec.material_id.lower().replace("-", "_") == norm:
            return spec
        if spec.name.lower().replace("-", "_").replace(" ", "_") == norm:
            return spec
        for alias in spec.aliases:
            if alias.lower().replace("-", "_").replace(" ", "_") == norm:
                return spec

    # Substring match fallback
    for spec in catalog.values():
        tokens = [spec.material_id.lower(), spec.name.lower(), *[a.lower() for a in spec.aliases]]
        if any(norm in tok.replace("-", "_").replace(" ", "_") or tok.replace("-", "_").replace(" ", "_") in norm for tok in tokens if tok):
            return spec

    if "304" in norm or "stainless" in norm:
        return catalog["SS304"]
    if "316" in norm:
        return catalog["SS316"]
    if "7075" in norm:
        return catalog["AL7075-T6"]
    if "1018" in norm or "steel" in norm:
        return catalog["STEEL1018"]
    if "brass" in norm:
        return catalog["BRASS360"]
    if "delrin" in norm or "pom" in norm or "acetal" in norm:
        return catalog["DELRIN_POM"]

    return catalog["AL6061-T6"]


def load_tool_catalog(tool_library_path: Path | None = None) -> dict[int, ToolSpec]:
    """Load tool library read-only from `zerocam/cam/tool_library.json` indexed by tool_number."""
    path = tool_library_path or DEFAULT_TOOL_LIBRARY_PATH
    tools_by_num: dict[int, ToolSpec] = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("tools", raw) if isinstance(raw, dict) else raw
            if isinstance(items, dict):
                iter_items = list(items.values())
            elif isinstance(items, list):
                iter_items = items
            else:
                iter_items = []
            for entry in iter_items:
                if isinstance(entry, dict) and "diameter_mm" in entry:
                    spec = ToolSpec.model_validate(entry)
                    tools_by_num[spec.tool_number] = spec
        except Exception:
            pass
    return tools_by_num


def resolve_tool_spec(
    tool_number: int,
    annotations: dict[int, ToolAnnotation],
    tool_catalog: dict[int, ToolSpec],
    *,
    default_diameter_mm: float = 10.0,
) -> ToolSpec:
    """Resolve effective ToolSpec giving priority to explicit NC file tool comments."""
    ann = annotations.get(tool_number)
    base = tool_catalog.get(tool_number)

    if ann is not None:
        dia = ann.diameter_mm or (base.diameter_mm if base else default_diameter_mm)
        flutes = ann.flute_count or (base.flute_count if base else (2 if ann.tool_type == "drill" else 3))
        stickout = ann.stickout_mm or (base.stickout_mm if base else max(35.0, dia * 3.0))
        flute_len = ann.flute_length_mm or (base.flute_length_mm if base else max(24.0, dia * 2.5))
        return ToolSpec(
            tool_id=base.tool_id if base else f"T{tool_number}",
            tool_number=tool_number,
            name=base.name if base else (ann.raw_comment or f"Tool T{tool_number} D{dia:.1f}mm"),
            tool_type=ann.tool_type or (base.tool_type if base else "endmill"),
            diameter_mm=float(dia),
            flute_count=int(flutes),
            flute_length_mm=float(flute_len),
            stickout_mm=float(stickout),
            youngs_modulus_gpa=base.youngs_modulus_gpa if base else 600.0,
            max_rpm=base.max_rpm if base else MACHINE_MAX_RPM,
        )

    if base is not None:
        return base

    return ToolSpec(
        tool_id=f"T{tool_number}",
        tool_number=tool_number,
        name=f"Default Endmill T{tool_number} D{default_diameter_mm:.1f}mm",
        tool_type="endmill",
        diameter_mm=default_diameter_mm,
        flute_count=3,
        flute_length_mm=max(24.0, default_diameter_mm * 2.5),
        stickout_mm=35.0,
        youngs_modulus_gpa=600.0,
        max_rpm=MACHINE_MAX_RPM,
    )


def evaluate_cutting_physics(
    engagements: list[CutEngagement],
    material: MaterialSpec,
    *,
    max_power_kw: float = MACHINE_MAX_POWER_KW,
    max_rpm: int = MACHINE_MAX_RPM,
    rough_deflection_limit_mm: float = ROUGH_DEFLECTION_LIMIT_MM,
    finish_deflection_limit_mm: float = FINISH_DEFLECTION_LIMIT_MM,
    tight_tolerance: bool = False,
    tight_deflection_limit_mm: float = TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM,
    max_samples: int = 1500,
) -> PhysicsEvaluationResult:
    """Compute Kienzle cutting forces, MRR, spindle power, torque, and deflection."""
    kc1_1 = float(material.specific_cutting_force_kc1_1_mpa)
    mc = float(material.kc_exponent_mc)
    eff_finish_defl_limit = (
        min(finish_deflection_limit_mm, tight_deflection_limit_mm)
        if tight_tolerance
        else finish_deflection_limit_mm
    )

    all_samples: list[PhysicsSample] = []
    issues: list[VerificationIssue] = []
    seen_issue_keys: set[tuple[str, int]] = set()

    max_force = 0.0
    max_power = 0.0
    max_torque = 0.0
    max_deflection = 0.0
    max_rpm_seen = 0

    for eng in engagements:
        rpm = max(0, int(eng.spindle_rpm))
        max_rpm_seen = max(max_rpm_seen, rpm)

        if rpm > max_rpm:
            key = (VerificationErrorCode.RPM_EXCEEDED.value, eng.line_number)
            if key not in seen_issue_keys:
                seen_issue_keys.add(key)
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.RPM_EXCEEDED,
                        severity="error",
                        message=f"Spindle speed {rpm} RPM exceeds machine limit {max_rpm} RPM",
                        setup_id=eng.setup_id,
                        line_number=eng.line_number,
                        gcode_line=eng.gcode_line,
                        position=(round(eng.x, 3), round(eng.y, 3), round(eng.z, 3)),
                        measured_value=float(rpm),
                        limit_value=float(max_rpm),
                        unit="RPM",
                    )
                )

        vf = max(0.0, float(eng.feed_mm_min))
        dia = max(0.5, float(eng.tool_diameter_mm))
        ap = max(0.0, float(eng.axial_doc_mm))
        ae = min(dia, max(0.0, float(eng.radial_woc_mm)))
        defl_limit = eff_finish_defl_limit if eng.is_finishing else rough_deflection_limit_mm

        # Skip zero-engagement moves from overload checks (but keep trace zero or cut-only)
        has_cut = (eng.engaged_area_mm2 > 1e-6 or (ap > 1e-6 and ae > 1e-6)) and vf > 1e-6
        if not has_cut:
            continue

        eff_rpm = max(1, rpm)
        flutes = max(1, int(eng.flute_count))
        fz = vf / (eff_rpm * flutes)

        if eng.is_lathe:
            # Lathe turning: work diameter drives surface speed, ap * fr * vc drives MRR
            work_d = max(1.0, float(eng.lathe_work_dia_mm))
            vc_m_min = math.pi * work_d * eff_rpm / 1000.0
            f_rev = vf / eff_rpm
            hm = max(0.01, f_rev)
            mrr = (ap * f_rev * vc_m_min)  # cm3/min since mm * mm * m/min = 1000 mm3/min = 1 cm3/min
            if eng.is_plunge_or_drill:
                area = min(math.pi * (0.5 * dia) ** 2, max(0.1, eng.engaged_area_mm2))
                mrr = (area * vf) / 1000.0
            kc = kc1_1 * (hm ** (-mc))
            power_kw = (kc * mrr) / (60000.0 * SPINDLE_EFFICIENCY)
            cut_power_w = power_kw * SPINDLE_EFFICIENCY * 1000.0
            omega = 2.0 * math.pi * eff_rpm / 60.0
            torque_nm = cut_power_w / max(omega, 1e-6)
            vc_m_s = max(vc_m_min / 60.0, 0.05)
            ft_n = cut_power_w / vc_m_s
            # Rigid lathe turning holder shank (~16mm equivalent square section)
            shank_d = max(12.0, dia)
            inertia = (shank_d**4) / 12.0
            e_mpa = float(eng.youngs_modulus_gpa) * 1000.0
            stickout = min(float(eng.stickout_mm), 40.0)
            deflection_mm = (ft_n * (stickout**3)) / (3.0 * e_mpa * inertia)
        elif eng.is_plunge_or_drill:
            area = min(math.pi * (0.5 * dia) ** 2, max(0.1, eng.engaged_area_mm2))
            mrr = (area * vf) / 1000.0
            hm = max(0.005, fz * 0.87)
            kc = kc1_1 * (hm ** (-mc))
            power_kw = (kc * mrr) / (60000.0 * SPINDLE_EFFICIENCY)
            cut_power_w = power_kw * SPINDLE_EFFICIENCY * 1000.0
            omega = 2.0 * math.pi * eff_rpm / 60.0
            torque_nm = cut_power_w / max(omega, 1e-6)
            # Axial thrust / cutting torque force at radius ~0.35*D; pure axial drill has minimal lateral deflection
            ft_n = (2000.0 * torque_nm) / dia
            deflection_mm = 0.0
        else:
            mrr = (ae * ap * vf) / 1000.0
            ratio = max(0.02, min(1.0, ae / dia))
            phi_s = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * ratio)))
            hm = max(0.005, fz * (2.0 * ratio) / max(phi_s, 1e-4))
            kc = kc1_1 * (hm ** (-mc))
            power_kw = (kc * mrr) / (60000.0 * SPINDLE_EFFICIENCY)
            cut_power_w = power_kw * SPINDLE_EFFICIENCY * 1000.0
            omega = 2.0 * math.pi * eff_rpm / 60.0
            torque_nm = cut_power_w / max(omega, 1e-6)
            ft_n = (2000.0 * torque_nm) / dia
            inertia = (math.pi * (dia**4)) / 64.0
            e_mpa = float(eng.youngs_modulus_gpa) * 1000.0
            stickout = float(eng.stickout_mm)
            deflection_mm = (ft_n * (stickout**3)) / (3.0 * e_mpa * inertia)

        max_force = max(max_force, ft_n)
        max_power = max(max_power, power_kw)
        max_torque = max(max_torque, torque_nm)
        max_deflection = max(max_deflection, deflection_mm)

        if power_kw > max_power_kw:
            key = (VerificationErrorCode.SPINDLE_OVERLOAD.value, eng.line_number)
            if key not in seen_issue_keys:
                seen_issue_keys.add(key)
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.SPINDLE_OVERLOAD,
                        severity="error",
                        message=(
                            f"Spindle power {power_kw:.2f} kW exceeds {max_power_kw:.1f} kW limit "
                            f"(MRR={mrr:.1f} cm³/min, ap={ap:.2f}mm, ae={ae:.2f}mm, F={vf:.0f})"
                        ),
                        setup_id=eng.setup_id,
                        line_number=eng.line_number,
                        gcode_line=eng.gcode_line,
                        position=(round(eng.x, 3), round(eng.y, 3), round(eng.z, 3)),
                        measured_value=round(power_kw, 4),
                        limit_value=max_power_kw,
                        unit="kW",
                    )
                )

        if deflection_mm > defl_limit:
            key = (VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED.value, eng.line_number)
            if key not in seen_issue_keys:
                seen_issue_keys.add(key)
                mode_lbl = "finish" if eng.is_finishing else "rough"
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED,
                        severity="error",
                        message=(
                            f"Endmill deflection {deflection_mm:.4f} mm exceeds {mode_lbl} limit "
                            f"{defl_limit:.3f} mm (Ft={ft_n:.1f} N, D={dia:.1f}mm, L={eng.stickout_mm:.1f}mm)"
                        ),
                        setup_id=eng.setup_id,
                        line_number=eng.line_number,
                        gcode_line=eng.gcode_line,
                        position=(round(eng.x, 3), round(eng.y, 3), round(eng.z, 3)),
                        measured_value=round(deflection_mm, 5),
                        limit_value=defl_limit,
                        unit="mm",
                    )
                )

        all_samples.append(
            PhysicsSample(
                line_number=eng.line_number,
                setup_id=eng.setup_id,
                t_sec=round(eng.t_sec, 3),
                x=round(eng.x, 3),
                y=round(eng.y, 3),
                z=round(eng.z, 3),
                operation=eng.operation,
                tool_id=eng.tool_id,
                tool_diameter_mm=round(dia, 3),
                spindle_rpm=rpm,
                feed_mm_min=round(vf, 2),
                axial_doc_mm=round(ap, 3),
                radial_woc_mm=round(ae, 3),
                mrr_cm3_min=round(mrr, 3),
                cutting_force_n=round(ft_n, 2),
                spindle_power_kw=round(power_kw, 4),
                torque_nm=round(torque_nm, 3),
                deflection_mm=round(deflection_mm, 5),
                deflection_limit_mm=defl_limit,
                is_finishing=eng.is_finishing,
            )
        )

    # Downsample chart trace cleanly if needed while retaining peak/violation points
    if len(all_samples) > max_samples:
        step = max(1, len(all_samples) // max_samples)
        keep_indices = set(range(0, len(all_samples), step))
        keep_indices.add(len(all_samples) - 1)
        for idx, s in enumerate(all_samples):
            if s.spindle_power_kw > max_power_kw or s.deflection_mm > s.deflection_limit_mm:
                keep_indices.add(idx)
        all_samples = [all_samples[i] for i in sorted(keep_indices)]

    physics_violation_count = sum(
        1
        for iss in issues
        if iss.code
        in (
            VerificationErrorCode.SPINDLE_OVERLOAD,
            VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED,
            VerificationErrorCode.RPM_EXCEEDED,
        )
    )

    return PhysicsEvaluationResult(
        samples=all_samples,
        issues=issues,
        max_cutting_force_n=round(max_force, 2),
        max_spindle_power_kw=round(max_power, 4),
        max_torque_nm=round(max_torque, 3),
        max_deflection_mm=round(max_deflection, 5),
        max_rpm_observed=max_rpm_seen,
        physics_violation_count=physics_violation_count,
    )
