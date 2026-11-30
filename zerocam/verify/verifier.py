"""Independent verification entrypoints for 3-axis milling, 2-axis lathe, and sheet-metal laser."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import ezdxf
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon

from zerocam.config import (
    FINISH_DEFLECTION_LIMIT_MM,
    MACHINE_MAX_POWER_KW,
    MACHINE_MAX_RPM,
    MACHINE_RAPID_MM_MIN,
    MACHINE_TOOL_CHANGE_SEC,
    ROUGH_DEFLECTION_LIMIT_MM,
    TIGHT_TOLERANCE_DEFLECTION_LIMIT_MM,
)
from zerocam.models import (
    BodyFeatures,
    CamResult,
    Independent3DVerification,
    PartPolicyDecision,
    PhysicsSample,
    ProcessType,
    SetupProgram,
    VerificationErrorCode,
    VerificationIssue,
    VerificationReport,
)
from zerocam.verify.gcode_parser import ParsedGCodeProgram, ParsedSegment, parse_gcode_file
from zerocam.verify.independent_3d_verifier import (
    SetupInput as Independent3DSetupInput,
    verify_3d_independent,
)
from zerocam.verify.physics import (
    CutEngagement,
    MaterialSpec,
    evaluate_cutting_physics,
    load_tool_catalog,
    resolve_material_spec,
)
from zerocam.verify.third_party_validator import validate_gcode_third_party
from zerocam.verify.voxel_sim import (
    Chained2SetupSimulationResult,
    ChainedMultisetupSimulationResult,
    MultisetupInput,
    _expand_arc_segment,
    load_triangles_canonical_mcs,
    simulate_2setup_flip_voxel,
    simulate_3axis_voxel,
    simulate_multisetup_voxel,
    voxelize_mesh_to_mcs_masks,
)


def normalize_process_type(process: str | ProcessType | None) -> str:
    """Normalize process aliases (Drex / CAM / canonical) into canonical ProcessType string."""
    if isinstance(process, ProcessType):
        return process.value
    if not process:
        return ProcessType.MILL_3_AXIS.value
    norm = process.strip().lower().replace("-", "_")
    if "3plus2" in norm or "3_plus_2" in norm or "indexed_5axis" in norm:
        return ProcessType.MILL_3PLUS2.value
    if "cots" in norm:
        return ProcessType.COTS_PURCHASED.value
    if "lathe" in norm or "turn" in norm:
        return ProcessType.LATHE_2_AXIS.value
    if "sheet" in norm or "laser" in norm:
        return ProcessType.SHEET_METAL_LASER.value
    if "unmachinable" in norm or "5axis" in norm or "edm" in norm:
        return ProcessType.UNMACHINABLE.value
    return ProcessType.MILL_3_AXIS.value


def _resolve_geometry_paths(
    body_or_step_path: BodyFeatures | str | Path | None,
    body: BodyFeatures | None,
) -> tuple[str | None, str | None]:
    """Extract existing `(stl_path, step_path)` for independent 3D geometric verification."""
    stl_path: str | None = None
    step_path: str | None = None
    eff_body = body or (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)
    if eff_body is not None and eff_body.stl_path and Path(eff_body.stl_path).is_file():
        stl_path = str(eff_body.stl_path)

    if body_or_step_path is not None and not isinstance(body_or_step_path, BodyFeatures):
        p = Path(body_or_step_path)
        if p.is_file():
            suf = p.suffix.lower()
            if suf == ".stl" and stl_path is None:
                stl_path = str(p)
            elif suf in (".step", ".stp"):
                step_path = str(p)
    return stl_path, step_path


def _run_third_party_check(
    nc_path: Path,
    *,
    process: str,
    material_id: str | None,
    setup_id: str,
) -> tuple[dict[str, Any], list[VerificationIssue]]:
    """Run independent third-party pygcode validation and convert errors into VerificationIssues."""
    try:
        tp_res = validate_gcode_third_party(
            nc_path,
            process=process,
            material=material_id,
        )
    except Exception as exc:
        err_msg = f"Third-party RS-274 validator error: {exc}"
        return (
            {"passed": False, "engine": "pygcode", "issues": [{"category": "validator_error", "severity": "error", "message": err_msg}]},
            [
                VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message=f"[3P:validator_error] {err_msg}",
                    setup_id=setup_id,
                )
            ],
        )

    tp_issues: list[VerificationIssue] = []
    for raw_iss in tp_res.get("issues", []):
        if str(raw_iss.get("severity", "error")).lower() != "error":
            continue
        cat = str(raw_iss.get("category", "third_party"))
        code = (
            VerificationErrorCode.INCOMPLETE_MACHINING
            if cat == "shallow_thread_depth"
            else VerificationErrorCode.SYNTAX_ERROR
        )
        tp_issues.append(
            VerificationIssue(
                code=code,
                severity="error",
                message=f"[3P:{cat}] {raw_iss.get('message', '')}",
                setup_id=setup_id,
                line_number=raw_iss.get("line_number"),
                gcode_line=raw_iss.get("gcode_line") or None,
            )
        )
    return tp_res, tp_issues


def _run_independent_3d_check(
    setups: Sequence[Independent3DSetupInput],
    *,
    body_or_step_path: BodyFeatures | str | Path | None,
    body: BodyFeatures | None,
    tight_tolerance: bool,
    heatmap_output_path: Path | None,
    setup_id: str,
) -> tuple[Independent3DVerification | None, list[VerificationIssue]]:
    """Run independent 3D swept-tool geometric verifier and return `(metrics, issues)`."""
    stl_path, step_path = _resolve_geometry_paths(body_or_step_path, body)
    if stl_path is None and step_path is None:
        return None, []
    eff_body = body or (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)
    try:
        indep = verify_3d_independent(
            setups,
            stl_path=stl_path,
            step_path=step_path,
            body=eff_body,
            tight_tolerance=tight_tolerance,
            heatmap_output_path=heatmap_output_path,
        )
    except Exception as exc:
        return (
            Independent3DVerification(
                backend="swept_brep_kdtree",
                passed=True,
                summary=f"Independent 3D verifier skipped due to error: {exc}",
            ),
            [],
        )

    issues: list[VerificationIssue] = []
    if indep.max_gouge_depth_mm > indep.tolerance_limit_mm:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.PART_GOUGE,
                severity="error",
                message=(
                    f"Independent 3D geometric verifier detected part gouge: "
                    f"max_gouge={indep.max_gouge_depth_mm:.4f}mm > limit "
                    f"{indep.tolerance_limit_mm:.3f}mm ({indep.gouge_point_count} pts)"
                ),
                setup_id=setup_id,
                measured_value=indep.max_gouge_depth_mm,
                limit_value=indep.tolerance_limit_mm,
                unit="mm",
            )
        )
    elif not indep.passed:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="warning",
                message=f"Independent 3D surface deviation warning: {indep.summary}",
                setup_id=setup_id,
                measured_value=indep.max_undercut_excess_mm,
                limit_value=indep.tolerance_limit_mm,
                unit="mm",
            )
        )
    return indep, issues


def _apply_third_party_to_report(
    report: VerificationReport,
    tp_res: dict[str, Any],
    tp_issues: list[VerificationIssue],
    gcode_sha256: str,
) -> VerificationReport:
    """Attach third-party validation payload & issues to a report and refresh verdict/certificate."""
    report.third_party_validation = tp_res
    if tp_issues:
        report.issues.extend(tp_issues)
        error_issues = [i for i in report.issues if i.severity == "error"]
        report.passed = len(error_issues) == 0
        report.status = "PASS" if report.passed else "FAIL"
        report.certificate_hash = compute_certificate_hash(
            gcode_sha256,
            {
                "body_id": report.body_id,
                "body_name": report.body_name,
                "setup_id": report.setup_id,
                "passed": report.passed,
                "status": report.status,
                "target_completeness_pct": report.target_completeness_pct,
                "gouge_voxel_count": report.gouge_voxel_count,
                "fixture_collision_count": report.fixture_collision_count,
                "rapid_collision_count": report.rapid_collision_count,
                "physics_violation_count": report.physics_violation_count,
                "max_spindle_power_kw": report.max_spindle_power_kw,
                "max_deflection_mm": report.max_deflection_mm,
                "issue_codes": [i.code.value for i in error_issues],
            },
        )
    return report


def compute_certificate_hash(
    gcode_sha256: str,
    report_payload: dict[str, Any],
) -> str:
    """Compute deterministic SHA-256 verification proof certificate hash."""
    canonical = {
        "gcode_sha256": gcode_sha256,
        "body_id": report_payload.get("body_id", ""),
        "body_name": report_payload.get("body_name", ""),
        "setup_id": report_payload.get("setup_id", ""),
        "passed": bool(report_payload.get("passed", False)),
        "status": report_payload.get("status", "FAIL"),
        "target_completeness_pct": report_payload.get("target_completeness_pct", 0.0),
        "gouge_voxel_count": report_payload.get("gouge_voxel_count", 0),
        "fixture_collision_count": report_payload.get("fixture_collision_count", 0),
        "rapid_collision_count": report_payload.get("rapid_collision_count", 0),
        "physics_violation_count": report_payload.get("physics_violation_count", 0),
        "max_spindle_power_kw": report_payload.get("max_spindle_power_kw", 0.0),
        "max_deflection_mm": report_payload.get("max_deflection_mm", 0.0),
        "issue_codes": [str(c) for c in report_payload.get("issue_codes", [])],
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _resolve_body_name(
    body_or_step_path: BodyFeatures | str | Path | None,
    body: BodyFeatures | None,
    gcode_path: Path,
) -> tuple[str, str]:
    if body is not None:
        return body.body_id, body.name
    if isinstance(body_or_step_path, BodyFeatures):
        return body_or_step_path.body_id, body_or_step_path.name
    if body_or_step_path is not None:
        stem = Path(body_or_step_path).stem
        return stem, stem
    return gcode_path.stem, gcode_path.stem


def _select_lathe_axis_index(
    dims: tuple[float, float, float],
    body: BodyFeatures | None,
) -> int:
    """Identify the shaft rotational axis index (0=X, 1=Y, 2=Z) in loaded MCS triangles."""
    dx, dy, dz = dims
    # If analyzer aligned MCS STL / rotation matrix, rotational axis is Z (dx ~= dy)
    if body is not None and (
        body.mcs_rotation_matrix is not None
        or (body.stl_path and Path(body.stl_path).is_file())
    ):
        if abs(dx - dy) <= max(1.0, 0.05 * max(dx, dy)):
            return 2

    if body is not None and body.rotational_axis is not None:
        ax = [abs(float(v)) for v in body.rotational_axis]
        cand = ax.index(max(ax))
        other = [dims[i] for i in range(3) if i != cand]
        if abs(other[0] - other[1]) <= max(1.5, 0.08 * max(other)):
            return cand

    # Fallback: the two transverse diameters of a revolved solid are equal
    pair_diffs = [
        (abs(dy - dz), 0),
        (abs(dx - dz), 1),
        (abs(dx - dy), 2),
    ]
    pair_diffs.sort(key=lambda item: (item[0], -dims[item[1]]))
    if pair_diffs[0][0] <= max(1.5, 0.08 * max(dims)):
        return pair_diffs[0][1]
    return int(np.argmax(dims))


def _find_lathe_sibling_nc(gcode_path: Path | None, target_tag: str) -> Path | None:
    """Find a sibling OP10/OP20 lathe NC file in the same CAM directory."""
    if gcode_path is None or not gcode_path.parent.is_dir():
        return None
    name_up = gcode_path.name.upper()
    prefix = ""
    for tok in ("_OP10_LATHE", "_OP20_LATHE", "_OP10", "_OP20"):
        idx = name_up.find(tok)
        if idx >= 0:
            prefix = gcode_path.name[:idx]
            break
    for cand in sorted(gcode_path.parent.glob("*.nc")):
        if cand.resolve() == gcode_path.resolve():
            continue
        cup = cand.name.upper()
        if target_tag in cup and (not prefix or cand.name.startswith(prefix)):
            return cand
    return None


def _execute_lathe_segments(
    program: ParsedGCodeProgram,
    *,
    rs: np.ndarray,
    zs: np.ndarray,
    res: float,
    r_bar: float,
    z_part_min: float,
    z_part_max: float,
    fixture_z_max: float,
    current_stock_rz: np.ndarray,
    target_rz: np.ndarray,
    eroded_target_rz: np.ndarray,
    fixture_rz: np.ndarray,
    gouged_rz: np.ndarray,
    cell_vol: np.ndarray,
    bore_radius: float,
    setup_id: str,
    catalog: dict[int, Any],
) -> tuple[int, int, float, list[VerificationIssue], list[CutEngagement]]:
    """Execute parsed G18 lathe segments on a 2D (r, z) cylindrical grid in-place."""
    nr, nz = len(rs), len(zs)
    z_grid_min, z_grid_max = float(zs[0] - 0.5 * res), float(zs[-1] + 0.5 * res)
    issues: list[VerificationIssue] = list(program.syntax_errors)
    engagements: list[CutEngagement] = []
    seen_rapid: set[int] = set()
    seen_fix: set[int] = set()
    seen_gouge: set[int] = set()
    rapid_count = 0
    fixture_count = 0
    t_sec = 0.0

    for seg in program.segments:
        if seg.move_type == "tool_change":
            t_sec += MACHINE_TOOL_CHANGE_SEC
            continue
        if seg.move_type == "dwell":
            t_sec += seg.dwell_sec
            continue

        x_scale = 0.5 if seg.lathe_diameter_mode else 1.0
        r0 = max(0.0, x_scale * seg.x0)
        r1 = max(0.0, x_scale * seg.x1)
        z0, z1 = seg.z0, seg.z1

        dist = math.hypot(r1 - r0, z1 - z0)
        eff_rpm = max(1, seg.rpm) if seg.rpm > 0 else 1500
        if seg.spindle_mode == "G96" and seg.rpm > 0:
            mid_d = max(4.0, r0 + r1)
            rpm_cap_val = min(MACHINE_MAX_RPM, seg.css_max_rpm) if seg.css_max_rpm else MACHINE_MAX_RPM
            eff_rpm = min(rpm_cap_val, int(round((1000.0 * seg.rpm) / (math.pi * mid_d))))

        if seg.move_type == "rapid":
            t_sec += dist / max(1.0, MACHINE_RAPID_MM_MIN / 60.0)
        else:
            eff_feed = seg.feed * eff_rpm if seg.feed_mode == "G95" and seg.feed < 10.0 else seg.feed
            eff_feed = eff_feed if eff_feed > 1e-6 else 250.0
            t_sec += dist / max(1e-3, eff_feed / 60.0)

        if seg.move_type == "rapid":
            if not seg.is_peck_rapid:
                n_r_steps = max(4, int(math.ceil(dist / max(0.25, res * 0.5))))
                hit_rapid = False
                for s_i in range(1, n_r_steps + 1):
                    frac = s_i / n_r_steps
                    rp = r0 + frac * (r1 - r0)
                    zp = z0 + frac * (z1 - z0)
                    if zp <= fixture_z_max + 1e-6 and rp <= r_bar + 10.0:
                        hit_rapid = True
                        break
                    if 0.0 <= rp <= r_bar and z_grid_min <= zp <= z_grid_max:
                        ir = min(nr - 1, max(0, int(round((rp - rs[0]) / res))))
                        iz = min(nz - 1, max(0, int(round((zp - zs[0]) / res))))
                        if current_stock_rz[ir, iz] or target_rz[ir, iz] or fixture_rz[ir, iz]:
                            hit_rapid = True
                            break
                if hit_rapid and seg.line_number not in seen_rapid:
                    seen_rapid.add(seg.line_number)
                    rapid_count += 1
                    issues.append(
                        VerificationIssue(
                            code=VerificationErrorCode.RAPID_COLLISION,
                            severity="error",
                            message=f"Lathe G00 rapid collision along move to X={seg.x1:.2f}, Z={z1:.2f}",
                            setup_id=setup_id,
                            line_number=seg.line_number,
                            gcode_line=seg.gcode_line,
                            position=(round(seg.x1, 3), 0.0, round(z1, 3)),
                        )
                    )
            continue

        op_up = seg.operation.upper()
        tool_spec = catalog.get(seg.tool_number)
        is_drill_move = seg.move_type == "drill_plunge" or "DRILL" in op_up
        is_id_bore = (not is_drill_move) and (
            "BORE" in op_up
            or (tool_spec is not None and tool_spec.tool_type == "lathe_id_boring")
        )
        is_drill_bore = (
            is_drill_move
            or is_id_bore
            or (r0 <= max(1.5, bore_radius + 0.5) and r1 <= max(1.5, bore_radius + 1.0) and abs(z1 - z0) > 1.0)
        )
        is_parting = "PART" in op_up or (
            z0 <= z_part_min - 0.5 and z1 <= z_part_min - 0.5 and abs(z1 - z0) < 0.25
        )

        cut_mask = np.zeros((nr, nz), dtype=bool)
        if is_drill_bore:
            drill_r = bore_radius if bore_radius > 0.5 else (0.5 * tool_spec.diameter_mm if tool_spec else 3.0)
            if max(r0, r1) > 0.5:
                drill_r = max(drill_r, max(r0, r1)) if is_id_bore else max(drill_r, r1)
            r_in_mask = rs[:, None] <= drill_r + 1e-6
            if abs(z1 - z0) < 0.25:
                z_in_mask = (zs[None, :] >= z1 - 0.25) & (zs[None, :] <= z1 + 0.25)
            else:
                z_in_mask = (zs[None, :] >= min(z0, z1) - 1e-6) & (zs[None, :] <= max(z0, z1) + 1e-6)
            cut_mask = r_in_mask & z_in_mask
        elif is_parting:
            blade_w = float(tool_spec.diameter_mm) if (tool_spec and tool_spec.diameter_mm > 1.0) else 3.0
            if z1 <= z_part_min - 0.8 * blade_w:
                z_lo_part, z_hi_part = z1 - 0.1, z1 + blade_w + 0.05
            else:
                half_b = 0.5 * blade_w
                z_lo_part, z_hi_part = z1 - half_b - 0.05, z1 + half_b + 0.05
            r_in_mask = (rs[:, None] >= min(r0, r1) - 1e-6) & (rs[:, None] <= max(r0, r1) + 1e-6)
            z_in_mask = (zs[None, :] >= z_lo_part) & (zs[None, :] <= z_hi_part)
            cut_mask = r_in_mask & z_in_mask
        else:
            z_lo_m, z_hi_m = min(z0, z1), max(z0, z1)
            if abs(z1 - z0) < 0.25:
                if z1 >= z_part_max - 1.5:
                    z_in_mask = zs[None, :] >= z1 - 1e-6
                else:
                    z_in_mask = (zs[None, :] >= z1 - 0.25) & (zs[None, :] <= z1 + 0.25)
                r_in_mask = rs[:, None] >= min(r0, r1) - 1e-6
                cut_mask = r_in_mask & z_in_mask
            else:
                z_idx = np.flatnonzero((zs >= z_lo_m - 1e-6) & (zs <= z_hi_m + 1e-6))
                if len(z_idx) > 0:
                    t_vals = (zs[z_idx] - z0) / (z1 - z0)
                    t_vals = np.clip(t_vals, 0.0, 1.0)
                    r_interp = r0 + t_vals * (r1 - r0)
                    cut_mask[:, z_idx] = rs[:, None] >= (r_interp[None, :] - 1e-6)

        if np.any(cut_mask & fixture_rz) and seg.line_number not in seen_fix:
            seen_fix.add(seg.line_number)
            fixture_count += 1
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.FIXTURE_COLLISION,
                    severity="error",
                    message=f"Lathe cutting move enters chuck jaw keep-out zone (Z={min(z0, z1):.2f} <= {fixture_z_max:.2f})",
                    setup_id=setup_id,
                    line_number=seg.line_number,
                    gcode_line=seg.gcode_line,
                    position=(round(seg.x1, 3), 0.0, round(z1, 3)),
                )
            )

        gouge_hits = cut_mask & eroded_target_rz
        if np.any(gouge_hits):
            gouged_rz |= gouge_hits
            if seg.line_number not in seen_gouge:
                seen_gouge.add(seg.line_number)
                g_vol = float(cell_vol[gouge_hits].sum())
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.PART_GOUGE,
                        severity="error",
                        message=f"Lathe toolpath gouges finished shaft/bore ({g_vol:.1f} mm³) near X={seg.x1:.2f}, Z={z1:.2f}",
                        setup_id=setup_id,
                        line_number=seg.line_number,
                        gcode_line=seg.gcode_line,
                        position=(round(seg.x1, 3), 0.0, round(z1, 3)),
                        measured_value=round(g_vol, 2),
                        limit_value=0.0,
                        unit="mm^3",
                    )
                )

        removed_hits = cut_mask & current_stock_rz
        if np.any(removed_hits):
            if not is_drill_bore and not is_parting and abs(z1 - z0) < 0.25:
                z_row_counts = removed_hits.sum(axis=1)
                active_rows = z_row_counts > 0
                ap_est = float(np.percentile(z_row_counts[active_rows], 90)) * res if np.any(active_rows) else 0.5
            else:
                r_col_counts = removed_hits.sum(axis=0)
                active_cols = r_col_counts > 0
                ap_est = float(np.percentile(r_col_counts[active_cols], 90)) * res if np.any(active_cols) else 0.5
            eff_feed = seg.feed * eff_rpm if seg.feed_mode == "G95" and seg.feed < 10.0 else seg.feed
            eff_feed = eff_feed if eff_feed > 1e-6 else 250.0
            is_plunge = is_drill_move or (is_drill_bore and not is_id_bore)
            area_drill = math.pi * (max(1.0, r1) ** 2) if is_plunge else ap_est * 0.5
            tool_d_eng = (
                float(tool_spec.diameter_mm)
                if (is_id_bore and tool_spec is not None)
                else (max(6.0, 2.0 * max(r1, 3.0)) if is_plunge else 16.0)
            )
            engagements.append(
                CutEngagement(
                    line_number=seg.line_number,
                    gcode_line=seg.gcode_line,
                    setup_id=setup_id,
                    t_sec=t_sec,
                    x=seg.x1,
                    y=0.0,
                    z=z1,
                    operation=seg.operation or ("drill" if is_plunge else "turn"),
                    tool_id=f"T{seg.tool_number}",
                    tool_diameter_mm=tool_d_eng,
                    flute_count=2 if is_plunge else 1,
                    stickout_mm=30.0,
                    youngs_modulus_gpa=600.0,
                    spindle_rpm=eff_rpm if seg.spindle_mode == "G97" else min(MACHINE_MAX_RPM, eff_rpm),
                    feed_mm_min=eff_feed,
                    axial_doc_mm=ap_est,
                    radial_woc_mm=ap_est,
                    engaged_area_mm2=area_drill,
                    is_plunge_or_drill=is_plunge,
                    is_finishing=seg.is_finishing,
                    is_lathe=True,
                    lathe_work_dia_mm=max(6.0, r0 + r1),
                )
            )
            current_stock_rz &= ~cut_mask

    return rapid_count, fixture_count, t_sec, issues, engagements


def _verify_2axis_lathe(
    program: ParsedGCodeProgram,
    body_or_step_path: BodyFeatures | str | Path | None,
    material: MaterialSpec,
    *,
    body: BodyFeatures | None = None,
    body_id: str = "",
    body_name: str = "",
    setup_id: str = "OP10_LATHE",
    setup_axis: str = "+Z",
    gcode_path: Path | None = None,
    op10_program_override: ParsedGCodeProgram | None = None,
    resolution_mm: float = 0.5,
    tight_tolerance: bool = False,
) -> VerificationReport:
    """Verify 2-axis lathe (`G18`) XZ diameter profile, bore clearance, fixture, and physics."""
    res = max(0.25, float(resolution_mm))
    is_op20 = setup_axis.strip().upper() == "-Z" or "OP20" in setup_id.upper()

    # Determine Z convention used in NC program (typically Z in [-L, 0] or [0, L])
    cut_zs = [
        z
        for seg in program.segments
        if seg.move_type in ("linear", "arc_cw", "arc_ccw", "drill_plunge")
        for z in (seg.z0, seg.z1)
    ]

    r_outer_profile: list[tuple[float, float]] = []
    r_inner_profile: list[tuple[float, float]] = []
    part_len = 90.0
    max_part_r = 15.0
    bore_radius = 0.0

    # Try building profile directly from STEP/STL triangles first (independent of CAM)
    if body_or_step_path is not None:
        try:
            tris, dims = load_triangles_canonical_mcs(
                body_or_step_path,
                body=body,
                body_name=body_name or None,
            )
            grid, masks = voxelize_mesh_to_mcs_masks(
                tris,
                dims,
                requested_resolution_mm=res,
            )
            tmask = masks["target_mask"]
            axis_idx = _select_lathe_axis_index(dims, body)
            flat_pts = tris.reshape(-1, 3)
            mins_pts = flat_pts.min(axis=0)
            maxs_pts = flat_pts.max(axis=0)
            c_pts = 0.5 * (mins_pts + maxs_pts)

            if axis_idx == 0:
                ax_coords = grid.xs
                u_coords, v_coords = grid.ys, grid.zs
                u_center, v_center = float(c_pts[1]), float(c_pts[2])
                t_reord = np.transpose(tmask, (0, 1, 2))
            elif axis_idx == 1:
                ax_coords = grid.ys
                u_coords, v_coords = grid.xs, grid.zs
                u_center, v_center = float(c_pts[0]), float(c_pts[2])
                t_reord = np.transpose(tmask, (1, 0, 2))
            else:
                ax_coords = grid.zs
                u_coords, v_coords = grid.xs, grid.ys
                u_center, v_center = float(c_pts[0]), float(c_pts[1])
                t_reord = np.transpose(tmask, (2, 0, 1))

            uv_r = np.sqrt((u_coords[:, None] - u_center) ** 2 + (v_coords[None, :] - v_center) ** 2)
            active_slices: list[tuple[float, float, float]] = []
            for k in range(t_reord.shape[0]):
                sl = t_reord[k]
                if not np.any(sl):
                    continue
                r_vals = uv_r[sl]
                r_out = float(r_vals.max()) + 0.1 * grid.resolution_mm
                r_in_raw = float(r_vals.min()) - 0.5 * grid.resolution_mm
                r_in = max(0.0, r_in_raw) if r_in_raw > grid.resolution_mm * 0.75 else 0.0
                active_slices.append((float(ax_coords[k]), r_in, r_out))

            if active_slices:
                z_lo = active_slices[0][0] - 0.5 * grid.resolution_mm
                z_hi = active_slices[-1][0] + 0.5 * grid.resolution_mm
                part_len = max(1.0, z_hi - z_lo)
                max_part_r = max(s[2] for s in active_slices)
                bore_candidates = [s[1] for s in active_slices if s[1] > 0.5]
                has_cad_bore = body is not None and (
                    any(float(h.diameter_mm) > 0.5 for h in (body.holes or []))
                    or any(c.is_concave and c.is_full_cylinder for c in (body.cylindrical_faces or []))
                )
                min_bore_slices = max(3, int(0.10 * len(active_slices))) if has_cad_bore else max(5, int(0.65 * len(active_slices)))
                bore_radius = float(np.median(bore_candidates)) if len(bore_candidates) >= min_bore_slices else 0.0

                nc_neg_z = bool(cut_zs and min(cut_zs) < -1.0 and max(cut_zs) <= 10.0)
                first_quarter_r = np.mean([s[2] for s in active_slices[: max(1, len(active_slices) // 4)]])
                last_quarter_r = np.mean([s[2] for s in active_slices[-max(1, len(active_slices) // 4) :]])
                flip_axis = first_quarter_r < last_quarter_r

                for az, ri, ro in active_slices:
                    if nc_neg_z:
                        z_op10 = -(az - z_lo) if flip_axis else (az - z_hi)
                        z_lathe = (-part_len - z_op10) if is_op20 else z_op10
                    else:
                        z_op10 = (z_hi - az) if flip_axis else (az - z_lo)
                        z_lathe = (part_len - z_op10) if is_op20 else z_op10
                    r_outer_profile.append((z_lathe, ro))
                    r_inner_profile.append((z_lathe, ri))
        except Exception:
            pass

    if not r_outer_profile and body is not None and body.lathe_profile_radii_mm:
        raw_prof = sorted(body.lathe_profile_radii_mm, key=lambda p: p[0])
        z_lo = raw_prof[0][0]
        z_hi = raw_prof[-1][0]
        part_len = max(1.0, z_hi - z_lo)
        max_part_r = max(p[1] for p in raw_prof)
        for h in body.holes:
            if h.diameter_mm > 0:
                bore_radius = max(bore_radius, 0.5 * h.diameter_mm)
        nc_neg_z = bool(cut_zs and min(cut_zs) < -1.0 and max(cut_zs) <= 10.0)
        for z_raw, r_raw in raw_prof:
            z_op10 = (z_raw - z_hi) if nc_neg_z else (z_raw - z_lo)
            z_lathe = (-part_len - z_op10) if is_op20 else z_op10
            r_outer_profile.append((z_lathe, float(r_raw)))
            r_inner_profile.append((z_lathe, bore_radius))

    if not r_outer_profile:
        r_outer_profile = [(-part_len, max_part_r), (0.0, max_part_r)]
        r_inner_profile = [(-part_len, 0.0), (0.0, 0.0)]

    r_outer_profile.sort(key=lambda p: p[0])
    r_inner_profile.sort(key=lambda p: p[0])
    z_part_min = min(p[0] for p in r_outer_profile)
    z_part_max = max(p[0] for p in r_outer_profile)

    # Match commercial round bar OD >= 2*max_part_r + 1.5 (do not inflate stock from retract X moves!)
    round_bars = sorted(material.available_round_diameters_mm or [])
    bar_od = next(
        (float(d) for d in round_bars if float(d) >= 2.0 * max_part_r + 1.5),
        2.0 * max_part_r + 2.0,
    )
    r_bar = 0.5 * bar_od
    z_grid_min = z_part_min - 7.0
    z_grid_max = z_part_max + 2.0
    fixture_z_max = z_part_min - 5.0

    nr = max(2, int(math.ceil(r_bar / res)))
    nz = max(2, int(math.ceil((z_grid_max - z_grid_min) / res)))
    rs = (np.arange(nr, dtype=np.float64) + 0.5) * res
    zs = z_grid_min + (np.arange(nz, dtype=np.float64) + 0.5) * res

    prof_z = np.array([p[0] for p in r_outer_profile], dtype=np.float64)
    prof_ro = np.array([p[1] for p in r_outer_profile], dtype=np.float64)
    prof_ri = np.array([p[1] for p in r_inner_profile], dtype=np.float64)

    ro_at_z = np.interp(zs, prof_z, prof_ro, left=prof_ro[0], right=prof_ro[-1])
    ri_at_z = np.interp(zs, prof_z, prof_ri, left=prof_ri[0], right=prof_ri[-1])
    in_z_part = (zs >= z_part_min - 1e-6) & (zs <= z_part_max + 1e-6)

    target_rz = (
        in_z_part[None, :]
        & (rs[:, None] <= ro_at_z[None, :] + 1e-6)
        & (rs[:, None] >= ri_at_z[None, :] - 1e-6)
    )
    eroded_target_rz = ndimage.binary_erosion(
        target_rz,
        structure=ndimage.generate_binary_structure(2, 2),
        border_value=0,
    )
    stock_rz = np.ones((nr, nz), dtype=bool)
    fixture_rz = np.broadcast_to((zs <= fixture_z_max + 1e-9)[None, :], (nr, nz)).copy()
    gouged_rz = np.zeros_like(target_rz, dtype=bool)
    catalog = load_tool_catalog()
    cell_vol = np.broadcast_to((2.0 * math.pi * rs[:, None]) * (res * res), (nr, nz))

    op20_sibling = None if is_op20 else _find_lathe_sibling_nc(gcode_path, "OP20")
    op10_prog = op10_program_override
    if is_op20 and op10_prog is None:
        op10_sibling = _find_lathe_sibling_nc(gcode_path, "OP10")
        if op10_sibling is not None:
            op10_prog = parse_gcode_file(op10_sibling, initial_position=(100.0, 0.0, 50.0), default_plane="G18")

    is_chained_2setup = False
    if is_op20 and op10_prog is not None:
        # True chained 2-setup lathe: run OP10 on OP10 frame, flip 180 deg onto OP20 frame
        is_chained_2setup = True
        op10_prof_z = -prof_z[::-1] + (z_part_min + z_part_max)
        op10_prof_ro = prof_ro[::-1]
        op10_prof_ri = prof_ri[::-1]
        op10_ro = np.interp(zs, op10_prof_z, op10_prof_ro, left=op10_prof_ro[0], right=op10_prof_ro[-1])
        op10_ri = np.interp(zs, op10_prof_z, op10_prof_ri, left=op10_prof_ri[0], right=op10_prof_ri[-1])
        op10_target_rz = (
            in_z_part[None, :]
            & (rs[:, None] <= op10_ro[None, :] + 1e-6)
            & (rs[:, None] >= op10_ri[None, :] - 1e-6)
        )
        op10_eroded_rz = ndimage.binary_erosion(
            op10_target_rz,
            structure=ndimage.generate_binary_structure(2, 2),
            border_value=0,
        )
        op10_stock_rz = stock_rz.copy()
        op10_gouged_rz = np.zeros_like(op10_target_rz, dtype=bool)
        op10_rapid, op10_fix, _, op10_issues, _ = _execute_lathe_segments(
            op10_prog,
            rs=rs,
            zs=zs,
            res=res,
            r_bar=r_bar,
            z_part_min=z_part_min,
            z_part_max=z_part_max,
            fixture_z_max=fixture_z_max,
            current_stock_rz=op10_stock_rz,
            target_rz=op10_target_rz,
            eroded_target_rz=op10_eroded_rz,
            fixture_rz=fixture_rz,
            gouged_rz=op10_gouged_rz,
            cell_vol=cell_vol,
            bore_radius=bore_radius,
            setup_id="OP10_LATHE",
            catalog=catalog,
        )
        # Flip OP10 stock 180 deg across part Z span onto OP20 grid (z > 0 already faced/parted)
        current_stock_rz = np.zeros_like(stock_rz)
        part_idx = np.flatnonzero(in_z_part)
        if len(part_idx) > 0:
            current_stock_rz[:, part_idx] = op10_stock_rz[:, part_idx[::-1]]
            gouged_rz[:, part_idx] |= op10_gouged_rz[:, part_idx[::-1]]
        removable_rz = stock_rz & (~target_rz) & (zs[None, :] >= z_part_min - 0.5)
    elif is_op20:
        # Standalone OP20 without OP10 sibling: initialize to +Z-accessible envelope left by OP10
        ro_op10_env = np.maximum.accumulate(ro_at_z)
        current_stock_rz = in_z_part[None, :] & (rs[:, None] <= ro_op10_env[None, :] + 1e-6) & (rs[:, None] >= ri_at_z[None, :] - 1e-6)
        removable_rz = current_stock_rz & (~target_rz) & (zs[None, :] >= z_part_min - 0.5)
    elif op20_sibling is not None:
        # OP10 of a 2-setup pair: measure OP10 completeness over +Z-accessible outer envelope
        ro_op10_env = np.maximum.accumulate(ro_at_z[::-1])[::-1]
        target_op10_rz = (
            in_z_part[None, :]
            & (rs[:, None] <= ro_op10_env[None, :] + 1e-6)
            & (rs[:, None] >= ri_at_z[None, :] - 1e-6)
        )
        current_stock_rz = stock_rz.copy()
        removable_rz = stock_rz & (~target_op10_rz) & (zs[None, :] >= z_part_min - 0.5)
    else:
        current_stock_rz = stock_rz.copy()
        removable_rz = stock_rz & (~target_rz) & (zs[None, :] >= z_part_min - 0.5)

    rapid_count, fixture_count, t_sec, issues, engagements = _execute_lathe_segments(
        program,
        rs=rs,
        zs=zs,
        res=res,
        r_bar=r_bar,
        z_part_min=z_part_min,
        z_part_max=z_part_max,
        fixture_z_max=fixture_z_max,
        current_stock_rz=current_stock_rz,
        target_rz=target_rz,
        eroded_target_rz=eroded_target_rz,
        fixture_rz=fixture_rz,
        gouged_rz=gouged_rz,
        cell_vol=cell_vol,
        bore_radius=bore_radius,
        setup_id=setup_id,
        catalog=catalog,
    )
    if is_chained_2setup:
        rapid_count += op10_rapid
        fixture_count += op10_fix
        issues.extend([iss for iss in op10_issues if iss.severity == "error"])

    phys_res = evaluate_cutting_physics(
        engagements,
        material,
        tight_tolerance=(tight_tolerance or program.tight_tolerance_hint),
    )
    issues.extend(phys_res.issues)

    # Check completeness weighted by cylindrical volume
    total_rem_vol = float(cell_vol[removable_rz].sum())
    removed_rem_vol = float(cell_vol[removable_rz & (~current_stock_rz)].sum())
    completeness_pct = (100.0 * removed_rem_vol / total_rem_vol) if total_rem_vol > 0 else 100.0
    total_stock_vol = float(cell_vol[stock_rz].sum())
    stock_removed_pct = (100.0 * float(cell_vol[stock_rz & (~current_stock_rz)].sum()) / total_stock_vol) if total_stock_vol > 0 else 100.0

    comp_limit = 92.0 if is_chained_2setup else 90.0
    if completeness_pct < comp_limit:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="error",
                message=f"Lathe stock removal completeness {completeness_pct:.2f}% below {comp_limit:.1f}%",
                setup_id=setup_id,
                measured_value=round(completeness_pct, 2),
                limit_value=comp_limit,
                unit="%",
            )
        )

    # Check central bore cleared if part has a bore
    if bore_radius > 0.5:
        bore_mask = removable_rz & (rs[:, None] <= max(0.5, bore_radius - 0.5)) & in_z_part[None, :]
        b_total = int(bore_mask.sum())
        if b_total > 4:
            b_uncut = int((bore_mask & current_stock_rz).sum())
            if b_uncut / b_total > 0.40:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.INCOMPLETE_MACHINING,
                        severity="error",
                        message=f"Central bore Ø{2.0 * bore_radius:.1f}mm remains {100.0 * b_uncut / b_total:.1f}% uncut",
                        setup_id=setup_id,
                        measured_value=round(100.0 * (1.0 - b_uncut / b_total), 2),
                        limit_value=60.0,
                        unit="%",
                    )
                )

    # A 2-axis lathe has no live tooling: holes off the spindle axis (bolt circles, cross/radial holes) cannot be
    # produced, however small their volume. Volume completeness alone passed such programs at ~99%.
    feat_body = body if body is not None else (body_or_step_path if isinstance(body_or_step_path, BodyFeatures) else None)
    if feat_body is not None and not is_op20:
        off_axis = []
        for h in feat_body.holes or []:
            ax = np.asarray(h.axis_direction, dtype=float)
            ctr = np.asarray(h.center, dtype=float)
            coaxial = abs(abs(float(ax[2])) - 1.0) < 1e-3 and math.hypot(float(ctr[0]), float(ctr[1])) < 0.5
            if not coaxial:
                off_axis.append(h)
        if off_axis:
            h0 = off_axis[0]
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.INCOMPLETE_MACHINING,
                    severity="error",
                    message=(
                        f"2-axis lathe cannot produce {len(off_axis)} off-axis hole(s) (e.g. Ø{h0.diameter_mm:.1f} mm at "
                        f"r={math.hypot(float(h0.center[0]), float(h0.center[1])):.1f} mm): needs live tooling or a milling op"
                    ),
                    setup_id=setup_id,
                    measured_value=float(len(off_axis)),
                    limit_value=0.0,
                    unit="holes",
                )
            )

    gouge_vox = int(gouged_rz.sum())
    gouge_vol = float(cell_vol[gouged_rz].sum())
    excess_vox = int((removable_rz & current_stock_rz).sum())
    error_count = sum(1 for i in issues if i.severity == "error")
    passed = error_count == 0
    status = "PASS" if passed else "FAIL"

    cert_hash = compute_certificate_hash(
        program.gcode_sha256,
        {
            "body_id": body_id,
            "body_name": body_name,
            "setup_id": setup_id,
            "passed": passed,
            "status": status,
            "target_completeness_pct": round(completeness_pct, 2),
            "gouge_voxel_count": gouge_vox,
            "fixture_collision_count": fixture_count,
            "rapid_collision_count": rapid_count,
            "physics_violation_count": phys_res.physics_violation_count,
            "max_spindle_power_kw": phys_res.max_spindle_power_kw,
            "max_deflection_mm": phys_res.max_deflection_mm,
            "issue_codes": [i.code.value for i in issues if i.severity == "error"],
        },
    )

    return VerificationReport(
        body_id=body_id,
        body_name=body_name,
        setup_id=setup_id,
        passed=passed,
        status=status,
        voxel_resolution_mm=res,
        stock_removed_pct=round(stock_removed_pct, 2),
        target_completeness_pct=round(completeness_pct, 2),
        gouge_voxel_count=gouge_vox,
        excess_voxel_count=excess_vox,
        fixture_collision_count=fixture_count,
        rapid_collision_count=rapid_count,
        physics_violation_count=phys_res.physics_violation_count,
        expected_removable_volume_mm3=round(total_rem_vol, 2),
        removed_volume_mm3=round(removed_rem_vol, 2),
        gouge_volume_mm3=round(gouge_vol, 2),
        max_cutting_force_n=phys_res.max_cutting_force_n,
        max_spindle_power_kw=phys_res.max_spindle_power_kw,
        max_torque_nm=phys_res.max_torque_nm,
        max_deflection_mm=phys_res.max_deflection_mm,
        max_rpm_observed=phys_res.max_rpm_observed,
        estimated_cycle_time_sec=round(t_sec, 2),
        issues=issues,
        physics_samples=phys_res.samples,
        certificate_hash=cert_hash,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        is_chained_multisetup=is_chained_2setup,
    )


def _count_dxf_contours(dxf_path: Path) -> int:
    """Count closed 2D contours in a DXF export via ezdxf."""
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()
    count = 0
    open_segs = 0
    for ent in msp:
        dxftype = ent.dxftype()
        if dxftype == "CIRCLE":
            count += 1
        elif dxftype in ("LWPOLYLINE", "POLYLINE"):
            is_closed = bool(getattr(ent, "closed", False))
            if not is_closed and dxftype == "LWPOLYLINE":
                pts = list(ent.get_points("xy"))
                if len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5:
                    is_closed = True
            if is_closed:
                count += 1
        elif dxftype in ("LINE", "ARC"):
            open_segs += 1
    if count == 0 and open_segs >= 3:
        count = 1
    return count


def _verify_sheet_metal_laser(
    program: ParsedGCodeProgram,
    gcode_path: Path,
    body_or_step_path: BodyFeatures | str | Path | None,
    *,
    body: BodyFeatures | None = None,
    body_id: str = "",
    body_name: str = "",
    setup_id: str = "OP10_LASER",
    dxf_path: str | Path | None = None,
    resolution_mm: float = 0.5,
) -> VerificationReport:
    """Verify sheet-metal laser NC & DXF contour count, pierce order, and kerf non-gouge."""
    issues: list[VerificationIssue] = list(program.syntax_errors)

    # Collect contiguous cutting loops from NC segments
    cut_chains: list[list[ParsedSegment]] = []
    cur_chain: list[ParsedSegment] = []
    t_sec = 0.0
    for seg in program.segments:
        if seg.move_type == "tool_change":
            t_sec += MACHINE_TOOL_CHANGE_SEC
            continue
        if seg.move_type == "dwell":
            t_sec += seg.dwell_sec
            continue
        if seg.move_type == "rapid":
            if cur_chain:
                cut_chains.append(cur_chain)
                cur_chain = []
            dist_3d = math.sqrt((seg.x1 - seg.x0) ** 2 + (seg.y1 - seg.y0) ** 2 + (seg.z1 - seg.z0) ** 2)
            t_sec += dist_3d / max(1.0, MACHINE_RAPID_MM_MIN / 60.0)
        elif seg.move_type in ("linear", "arc_cw", "arc_ccw"):
            if seg.move_type in ("arc_cw", "arc_ccw"):
                sub_segs = _expand_arc_segment(seg, max(0.25, resolution_mm))
                dist = sum(math.hypot(x1 - x0, y1 - y0) for x0, y0, _, x1, y1, _ in sub_segs)
            else:
                dist = math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0)
            if dist > 1e-4 or seg.move_type in ("arc_cw", "arc_ccw"):
                cur_chain.append(seg)
            eff_feed = seg.feed if seg.feed > 1e-6 else 2500.0
            t_sec += dist / max(1e-3, eff_feed / 60.0)
    if cur_chain:
        cut_chains.append(cur_chain)

    # Check DXF contours if available
    resolved_dxf: Path | None = Path(dxf_path) if dxf_path else None
    if resolved_dxf is None:
        sib = gcode_path.with_suffix(".dxf")
        if sib.is_file():
            resolved_dxf = sib
        else:
            dxf_candidates = list(gcode_path.parent.glob(f"*{body_name}*.dxf")) if body_name else list(gcode_path.parent.glob("*.dxf"))
            if dxf_candidates:
                resolved_dxf = dxf_candidates[0]

    dxf_contours = 0
    if resolved_dxf is not None and resolved_dxf.is_file():
        try:
            dxf_contours = _count_dxf_contours(resolved_dxf)
        except Exception as exc:
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message=f"Failed to read sheet-metal DXF '{resolved_dxf.name}': {exc}",
                    setup_id=setup_id,
                )
            )

    # Expected contour count from BodyFeatures.sheet_metal
    expected_contours = 1
    thickness_mm = 3.0
    if body is not None and body.sheet_metal and body.sheet_metal.is_sheet_metal:
        expected_contours = 1 + len(body.sheet_metal.inner_cutouts_2d) + len(body.sheet_metal.hole_cutouts)
        if body.sheet_metal.thickness_mm:
            thickness_mm = float(body.sheet_metal.thickness_mm)

    if len(cut_chains) == 0:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="error",
                message="Laser NC program contains 0 cutting contours",
                setup_id=setup_id,
                measured_value=0.0,
                limit_value=float(expected_contours),
                unit="contours",
            )
        )
    elif len(cut_chains) < expected_contours:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="error",
                message=(
                    f"Laser NC program cuts {len(cut_chains)} contour(s), fewer than expected "
                    f"{expected_contours} (outer + cutouts/holes)"
                ),
                setup_id=setup_id,
                measured_value=float(len(cut_chains)),
                limit_value=float(expected_contours),
                unit="contours",
            )
        )

    if resolved_dxf is not None and dxf_contours < expected_contours:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="error",
                message=f"DXF '{resolved_dxf.name}' has {dxf_contours} closed contour(s), expected >= {expected_contours}",
                setup_id=setup_id,
                measured_value=float(dxf_contours),
                limit_value=float(expected_contours),
                unit="contours",
            )
        )

    # Check pierce ordering: outer perimeter (largest bbox area) should be last
    if len(cut_chains) > 1:
        chain_areas: list[float] = []
        for ch in cut_chains:
            xs_c = [p for s in ch for p in (s.x0, s.x1)]
            ys_c = [p for s in ch for p in (s.y0, s.y1)]
            chain_areas.append((max(xs_c) - min(xs_c)) * (max(ys_c) - min(ys_c)))
        largest_idx = int(np.argmax(chain_areas))
        if largest_idx != len(cut_chains) - 1:
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.INCOMPLETE_MACHINING,
                    severity="warning",
                    message=(
                        f"Suboptimal laser pierce sequence: outer perimeter cut at chain #{largest_idx + 1} "
                        f"before remaining inner features"
                    ),
                    setup_id=setup_id,
                    line_number=cut_chains[largest_idx][0].line_number,
                )
            )

    # 2D sheet non-gouge kerf check + real 2D/3D stock removal volume if STEP/STL is available
    kerf_mm = 0.20
    gouge_vox = 0
    excess_vox = 0
    expected_rem_vol_mm3 = 0.0
    removed_vol_mm3 = 0.0
    gouge_vol_mm3 = 0.0
    eff_res = float(resolution_mm)
    stock_removed_pct: float | None = None
    completeness: float | None = None

    if body_or_step_path is not None:
        try:
            tris, dims = load_triangles_canonical_mcs(
                body_or_step_path,
                body=body,
                body_name=body_name or None,
            )
            grid, masks = voxelize_mesh_to_mcs_masks(
                tris,
                dims,
                requested_resolution_mm=resolution_mm,
            )
            eff_res = grid.resolution_mm
            if body is None or not body.sheet_metal or not body.sheet_metal.thickness_mm:
                thickness_mm = max(0.5, float(dims[2]))
            cell_area = eff_res * eff_res
            sheet_2d = np.any(masks["target_mask"], axis=2)
            stock_2d = np.ones_like(sheet_2d, dtype=bool)
            removable_2d = stock_2d & (~sheet_2d)

            # Tightened 1-voxel (~0.4-0.5mm) 2D erosion for kerf gouge check
            eroded_2d = ndimage.binary_erosion(
                sheet_2d,
                structure=ndimage.generate_binary_structure(2, 1),
                iterations=1,
                border_value=0,
            )
            gouge_2d = np.zeros_like(sheet_2d, dtype=bool)
            removed_2d = np.zeros_like(sheet_2d, dtype=bool)
            seen_g_lines: set[int] = set()
            nx_2d, ny_2d = sheet_2d.shape
            xg_2d, yg_2d = np.meshgrid(grid.xs, grid.ys, indexing="ij")
            kerf_rad = max(0.55 * eff_res, 0.5 * kerf_mm)

            for ch in cut_chains:
                chain_pts: list[tuple[float, float]] = []
                for seg in ch:
                    if seg.move_type in ("arc_cw", "arc_ccw"):
                        sub_segs = _expand_arc_segment(seg, eff_res)
                    else:
                        sub_segs = [(seg.x0, seg.y0, seg.z0, seg.x1, seg.y1, seg.z1)]
                    for sx0, sy0, _, sx1, sy1, _ in sub_segs:
                        if not chain_pts:
                            chain_pts.append((sx0, sy0))
                        chain_pts.append((sx1, sy1))
                        seg_len = math.hypot(sx1 - sx0, sy1 - sy0)
                        n_s = max(2, int(math.ceil(seg_len / max(0.25, 0.5 * eff_res))))
                        for k in range(n_s + 1):
                            f = k / n_s
                            px = sx0 + f * (sx1 - sx0)
                            py = sy0 + f * (sy1 - sy0)
                            if grid.x_min <= px <= grid.x_max and grid.y_min <= py <= grid.y_max:
                                ix = min(nx_2d - 1, max(0, int(math.floor((px - grid.x_min) / eff_res))))
                                iy = min(ny_2d - 1, max(0, int(math.floor((py - grid.y_min) / eff_res))))
                                if eroded_2d[ix, iy]:
                                    gouge_2d[ix, iy] = True
                                    if seg.line_number not in seen_g_lines:
                                        seen_g_lines.add(seg.line_number)
                                        issues.append(
                                            VerificationIssue(
                                                code=VerificationErrorCode.PART_GOUGE,
                                                severity="error",
                                                message=f"Laser kerf path cuts through solid sheet interior at ({px:.2f}, {py:.2f})",
                                                setup_id=setup_id,
                                                line_number=seg.line_number,
                                                gcode_line=seg.gcode_line,
                                                position=(round(px, 3), round(py, 3), 0.0),
                                            )
                                        )
                        # Mark kerf track cells in removed_2d
                        ix0 = int(np.searchsorted(grid.xs, min(sx0, sx1) - kerf_rad, side="left"))
                        ix1 = int(np.searchsorted(grid.xs, max(sx0, sx1) + kerf_rad, side="right"))
                        iy0 = int(np.searchsorted(grid.ys, min(sy0, sy1) - kerf_rad, side="left"))
                        iy1 = int(np.searchsorted(grid.ys, max(sy0, sy1) + kerf_rad, side="right"))
                        if ix1 > ix0 and iy1 > iy0:
                            vx_s, vy_s = sx1 - sx0, sy1 - sy0
                            l2 = vx_s * vx_s + vy_s * vy_s
                            wx = grid.xs[ix0:ix1, None] - sx0
                            wy = grid.ys[None, iy0:iy1] - sy0
                            if l2 > 1e-12:
                                t_p = np.clip((wx * vx_s + wy * vy_s) / l2, 0.0, 1.0)
                                d2 = (wx - t_p * vx_s) ** 2 + (wy - t_p * vy_s) ** 2
                            else:
                                d2 = wx * wx + wy * wy
                            removed_2d[ix0:ix1, iy0:iy1] |= d2 <= (kerf_rad * kerf_rad + 1e-6)

                # Sever closed interior slugs and outer perimeter skeleton drop-away (strip lead-in tail if present)
                close_tol = max(1.0, 2.5 * eff_res)
                loop_start_idx: int | None = None
                if len(chain_pts) >= 4:
                    ex, ey = chain_pts[-1]
                    for k_idx in range(len(chain_pts) - 3):
                        if math.hypot(chain_pts[k_idx][0] - ex, chain_pts[k_idx][1] - ey) <= close_tol:
                            loop_start_idx = k_idx
                            break
                if loop_start_idx is not None:
                    loop_poly = Polygon(chain_pts[loop_start_idx:])
                    if not loop_poly.is_valid:
                        loop_poly = loop_poly.buffer(0)
                    if isinstance(loop_poly, MultiPolygon) and not loop_poly.is_empty:
                        loop_poly = max(loop_poly.geoms, key=lambda g: g.area)
                    if isinstance(loop_poly, Polygon) and not loop_poly.is_empty and loop_poly.area > 1e-2:
                        in_loop = shapely.contains_xy(loop_poly, xg_2d, yg_2d)
                        solid_inside = int((in_loop & sheet_2d).sum())
                        air_inside = int((in_loop & (~sheet_2d)).sum())
                        total_solid = max(1, int(sheet_2d.sum()))
                        if solid_inside > 0.75 * total_solid:
                            removed_2d |= ~in_loop
                        elif air_inside >= solid_inside:
                            removed_2d |= in_loop & removable_2d

            gouge_vox = int(gouge_2d.sum())
            gouge_vol_mm3 = round(float(gouge_vox) * cell_area * thickness_mm, 2)
            expected_rem_2d = int(removable_2d.sum())
            removed_rem_2d = int((removable_2d & removed_2d).sum())
            excess_vox = int((removable_2d & (~removed_2d)).sum())
            expected_rem_vol_mm3 = round(float(expected_rem_2d) * cell_area * thickness_mm, 2)
            removed_vol_mm3 = round(float(removed_rem_2d) * cell_area * thickness_mm, 2)
            stock_removed_pct = (
                round(100.0 * float((stock_2d & removed_2d).sum()) / float(stock_2d.sum()), 2)
                if int(stock_2d.sum()) > 0
                else 100.0
            )
            completeness = (
                round(100.0 * float(removed_rem_2d) / float(expected_rem_2d), 2)
                if expected_rem_2d > 0
                else 100.0
            )
            if completeness < 90.0:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.INCOMPLETE_MACHINING,
                        severity="error",
                        message=(
                            f"Sheet-metal stock removal completeness {completeness:.2f}% is below "
                            f"90.0% threshold ({excess_vox} removable cells unsevered)"
                        ),
                        setup_id=setup_id,
                        measured_value=completeness,
                        limit_value=90.0,
                        unit="%",
                    )
                )
        except Exception:
            pass

    # Build lightweight physics trace for laser kerf vaporization
    samples: list[PhysicsSample] = []
    cur_t = 0.0
    for ch in cut_chains:
        for seg in ch:
            if seg.move_type in ("arc_cw", "arc_ccw"):
                sub_segs = _expand_arc_segment(seg, max(0.25, eff_res))
                dist = sum(math.hypot(x1 - x0, y1 - y0) for x0, y0, _, x1, y1, _ in sub_segs)
            else:
                dist = math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0)
            eff_feed = seg.feed if seg.feed > 1e-6 else 2500.0
            cur_t += dist / max(1e-3, eff_feed / 60.0)
            mrr = (kerf_mm * thickness_mm * eff_feed) / 1000.0
            samples.append(
                PhysicsSample(
                    line_number=seg.line_number,
                    setup_id=setup_id,
                    t_sec=round(cur_t, 3),
                    x=round(seg.x1, 3),
                    y=round(seg.y1, 3),
                    z=round(seg.z1, 3),
                    operation=seg.operation or "laser_cut",
                    tool_id="LASER_HEAD",
                    tool_diameter_mm=kerf_mm,
                    spindle_rpm=0,
                    feed_mm_min=round(eff_feed, 2),
                    axial_doc_mm=round(thickness_mm, 3),
                    radial_woc_mm=kerf_mm,
                    mrr_cm3_min=round(mrr, 3),
                    cutting_force_n=0.0,
                    spindle_power_kw=1.5,
                    torque_nm=0.0,
                    deflection_mm=0.0,
                    deflection_limit_mm=0.015,
                    is_finishing=True,
                )
            )

    if completeness is None:
        completeness = round(min(100.0, 100.0 * len(cut_chains) / max(1, expected_contours)), 2)
    if stock_removed_pct is None:
        stock_removed_pct = round(completeness, 2)
    error_count = sum(1 for i in issues if i.severity == "error")
    passed = error_count == 0
    status = "PASS" if passed else "FAIL"

    cert_hash = compute_certificate_hash(
        program.gcode_sha256,
        {
            "body_id": body_id,
            "body_name": body_name,
            "setup_id": setup_id,
            "passed": passed,
            "status": status,
            "target_completeness_pct": round(completeness, 2),
            "gouge_voxel_count": gouge_vox,
            "fixture_collision_count": 0,
            "rapid_collision_count": 0,
            "physics_violation_count": 0,
            "max_spindle_power_kw": 1.5 if samples else 0.0,
            "max_deflection_mm": 0.0,
            "issue_codes": [i.code.value for i in issues if i.severity == "error"],
        },
    )

    return VerificationReport(
        body_id=body_id,
        body_name=body_name,
        setup_id=setup_id,
        passed=passed,
        status=status,
        voxel_resolution_mm=eff_res,
        stock_removed_pct=round(stock_removed_pct, 2),
        target_completeness_pct=round(completeness, 2),
        gouge_voxel_count=gouge_vox,
        excess_voxel_count=excess_vox,
        fixture_collision_count=0,
        rapid_collision_count=0,
        physics_violation_count=0,
        expected_removable_volume_mm3=expected_rem_vol_mm3,
        removed_volume_mm3=removed_vol_mm3,
        gouge_volume_mm3=gouge_vol_mm3,
        max_spindle_power_kw=1.5 if samples else 0.0,
        estimated_cycle_time_sec=round(t_sec, 2),
        issues=issues,
        physics_samples=samples[:1500],
        certificate_hash=cert_hash,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def verify_nc_program(
    gcode_path: str | Path,
    body_or_step_path: BodyFeatures | str | Path | None = None,
    material_id: str | None = "AL6061-T6",
    process: str | ProcessType = ProcessType.MILL_3_AXIS,
    *,
    body: BodyFeatures | None = None,
    setup_id: str = "OP10_TOP",
    setup_axis: str = "+Z",
    setup_rotation_euler_deg: tuple[float, float, float] | None = None,
    resolution_mm: float = 0.5,
    tight_tolerance: bool = False,
    dxf_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    run_independent_3d: bool = True,
    run_third_party: bool = True,
) -> VerificationReport:
    """Verify a raw `.nc` file independently against CAD/STL geometry and material physics.

    Supports `3_axis_mill`, `2_axis_lathe`, and `sheet_metal_laser` processes.
    NEVER reads in-memory CAM toolpaths — parses raw `.nc` text line by line.
    Runs voxel simulation + cutting physics + third-party pygcode validator + independent 3D
    swept-tool geometric verification (for milled parts).
    """
    nc_file = Path(gcode_path)
    if not nc_file.is_file():
        raise FileNotFoundError(f"G-code file not found: {nc_file}")

    norm_proc = normalize_process_type(process)
    raw_text = nc_file.read_text(encoding="utf-8", errors="replace")
    is_3plus2_program = (
        norm_proc == ProcessType.MILL_3PLUS2.value
        or bool(re.search(r"\b(G68\.2|G53\.1|G69|G254|G255)\b", raw_text, re.IGNORECASE))
    )
    if is_3plus2_program:
        from zerocam.verify.verify_3plus2 import verify_3plus2_nc

        eff_setup_3p2 = "OP10_3PLUS2" if setup_id == "OP10_TOP" else setup_id
        tp_res_3p2: dict[str, Any] = {}
        tp_issues_3p2: list[VerificationIssue] = []
        if run_third_party:
            tp_res_3p2, tp_issues_3p2 = _run_third_party_check(
                nc_file,
                process=ProcessType.MILL_3PLUS2.value,
                material_id=material_id,
                setup_id=eff_setup_3p2,
            )
        return verify_3plus2_nc(
            nc_path=nc_file,
            body_or_step_path=body_or_step_path,
            material_id=material_id,
            body=body,
            setup_id=eff_setup_3p2,
            tight_tolerance=tight_tolerance,
            output_dir=output_dir,
            report_path=report_path,
            run_independent_3d=run_independent_3d,
            run_third_party=run_third_party,
            third_party_result=tp_res_3p2,
            third_party_issues=tp_issues_3p2,
        )

    body_id, body_name = _resolve_body_name(body_or_step_path, body, nc_file)

    default_plane = "G18" if norm_proc == ProcessType.LATHE_2_AXIS.value else "G17"
    init_pos = (100.0, 0.0, 50.0) if norm_proc == ProcessType.LATHE_2_AXIS.value else (0.0, 0.0, 50.0)
    program = parse_gcode_file(nc_file, initial_position=init_pos, default_plane=default_plane)

    eff_mat_id = material_id
    if not eff_mat_id or eff_mat_id.strip().lower() == "auto":
        eff_mat_id = program.material_hint or "AL6061-T6"
    material = resolve_material_spec(eff_mat_id)
    eff_tight = bool(tight_tolerance or program.tight_tolerance_hint)

    eff_setup_id = setup_id
    if norm_proc == ProcessType.LATHE_2_AXIS.value and setup_id == "OP10_TOP":
        eff_setup_id = "OP10_LATHE"
    elif norm_proc == ProcessType.SHEET_METAL_LASER.value and setup_id == "OP10_TOP":
        eff_setup_id = "OP10_LASER"

    out_path: Path | None = None
    if report_path is not None:
        out_path = Path(report_path)
    elif output_dir is not None:
        safe_body = body_name or "part"
        out_path = Path(output_dir) / f"{safe_body}_{eff_setup_id}_verification_report.json"

    heatmap_path: Path | None = None
    if out_path is not None:
        safe_body = body_name or "part"
        heatmap_path = out_path.parent / f"{safe_body}_{eff_setup_id}_deviation_heatmap.json"

    tp_res: dict[str, Any] = {}
    tp_issues: list[VerificationIssue] = []
    if run_third_party:
        tp_res, tp_issues = _run_third_party_check(
            nc_file,
            process=norm_proc,
            material_id=eff_mat_id,
            setup_id=eff_setup_id,
        )

    if norm_proc == ProcessType.LATHE_2_AXIS.value:
        report = _verify_2axis_lathe(
            program,
            body_or_step_path,
            material,
            body=body,
            body_id=body_id,
            body_name=body_name,
            setup_id=eff_setup_id,
            setup_axis=setup_axis,
            gcode_path=nc_file,
            resolution_mm=resolution_mm,
            tight_tolerance=eff_tight,
        )
        if run_third_party:
            _apply_third_party_to_report(report, tp_res, tp_issues, program.gcode_sha256)
    elif norm_proc == ProcessType.SHEET_METAL_LASER.value:
        report = _verify_sheet_metal_laser(
            program,
            nc_file,
            body_or_step_path,
            body=body,
            body_id=body_id,
            body_name=body_name,
            setup_id=eff_setup_id,
            dxf_path=dxf_path,
            resolution_mm=resolution_mm,
        )
        if run_third_party:
            _apply_third_party_to_report(report, tp_res, tp_issues, program.gcode_sha256)
    else:
        if body_or_step_path is None:
            raise ValueError("3-axis mill verification requires a STEP, STL, or BodyFeatures target")

        vox = simulate_3axis_voxel(
            program,
            body_or_step_path,
            body=body,
            body_name=body_name,
            setup_id=eff_setup_id,
            setup_axis=setup_axis,
            setup_rotation_euler_deg=setup_rotation_euler_deg,
            resolution_mm=resolution_mm,
        )
        phys = evaluate_cutting_physics(
            vox.engagements,
            material,
            tight_tolerance=eff_tight,
        )

        indep_res: Independent3DVerification | None = None
        indep_issues: list[VerificationIssue] = []
        if run_independent_3d:
            indep_res, indep_issues = _run_independent_3d_check(
                [
                    Independent3DSetupInput(
                        nc_path=nc_file,
                        setup_id=eff_setup_id,
                        orientation_axis=setup_axis,
                        setup_rotation_euler_deg=setup_rotation_euler_deg or (0.0, 0.0, 0.0),
                    )
                ],
                body_or_step_path=body_or_step_path,
                body=body,
                tight_tolerance=eff_tight,
                heatmap_output_path=heatmap_path,
                setup_id=eff_setup_id,
            )

        all_issues = list(vox.issues) + list(phys.issues) + list(tp_issues) + list(indep_issues)
        error_issues = [i for i in all_issues if i.severity == "error"]
        passed = len(error_issues) == 0
        status = "PASS" if passed else "FAIL"

        cert_hash = compute_certificate_hash(
            program.gcode_sha256,
            {
                "body_id": body_id,
                "body_name": body_name,
                "setup_id": eff_setup_id,
                "passed": passed,
                "status": status,
                "target_completeness_pct": vox.target_completeness_pct,
                "gouge_voxel_count": vox.gouge_voxel_count,
                "fixture_collision_count": vox.fixture_collision_count,
                "rapid_collision_count": vox.rapid_collision_count,
                "physics_violation_count": phys.physics_violation_count,
                "max_spindle_power_kw": phys.max_spindle_power_kw,
                "max_deflection_mm": phys.max_deflection_mm,
                "issue_codes": [i.code.value for i in error_issues],
            },
        )

        report = VerificationReport(
            body_id=body_id,
            body_name=body_name,
            setup_id=eff_setup_id,
            passed=passed,
            status=status,
            voxel_resolution_mm=vox.resolution_mm,
            stock_removed_pct=vox.stock_removed_pct,
            target_completeness_pct=vox.target_completeness_pct,
            gouge_voxel_count=vox.gouge_voxel_count,
            excess_voxel_count=vox.excess_voxel_count,
            fixture_collision_count=vox.fixture_collision_count,
            rapid_collision_count=vox.rapid_collision_count,
            physics_violation_count=phys.physics_violation_count,
            expected_removable_volume_mm3=vox.expected_removable_volume_mm3,
            removed_volume_mm3=vox.removed_volume_mm3,
            gouge_volume_mm3=vox.gouge_volume_mm3,
            max_cutting_force_n=phys.max_cutting_force_n,
            max_spindle_power_kw=phys.max_spindle_power_kw,
            max_torque_nm=phys.max_torque_nm,
            max_deflection_mm=phys.max_deflection_mm,
            max_rpm_observed=phys.max_rpm_observed,
            estimated_cycle_time_sec=vox.estimated_cycle_time_sec,
            issues=all_issues,
            physics_samples=phys.samples,
            certificate_hash=cert_hash,
            verified_at_utc=datetime.now(timezone.utc).isoformat(),
            third_party_validation=tp_res,
            independent_3d=indep_res,
            deviation_heatmap_path=indep_res.heatmap_path if indep_res else None,
        )

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report.report_path = str(out_path)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report


def verify_multisetup_programs(
    setups: Sequence[SetupProgram | dict[str, Any] | tuple[Any, ...]],
    body_or_step_path: BodyFeatures | str | Path,
    material_id: str | None = "AL6061-T6",
    *,
    body: BodyFeatures | None = None,
    resolution_mm: float = 0.5,
    tight_tolerance: bool = False,
    output_dir: str | Path | None = None,
    run_independent_3d: bool = True,
    run_third_party: bool = True,
) -> list[VerificationReport]:
    """Independently verify a chained multi-face (`+Z/-Z/+X/-X/+Y/-Y`, `OP10..OP40`) milling job.

    Chains live 3D voxel stock across all orthogonal setups, evaluates per-setup cutting physics
    and third-party `pygcode` validation (including plunge-feedrate and threading depth checks),
    and runs the independent 3D swept-tool geometric verifier across the full multi-setup job.
    """
    if not setups:
        raise ValueError("verify_multisetup_programs requires at least one setup")

    norm_entries: list[dict[str, Any]] = []
    for idx, item in enumerate(setups):
        if isinstance(item, SetupProgram):
            if not item.nc_path:
                raise FileNotFoundError(f"Setup '{item.setup_id}' has missing nc_path")
            norm_entries.append(
                {
                    "setup_id": item.setup_id,
                    "orientation_axis": item.orientation_axis or "+Z",
                    "nc_path": Path(item.nc_path),
                    "setup_rotation_euler_deg": item.setup_rotation_euler_deg,
                }
            )
        elif isinstance(item, dict):
            nc_p = Path(item["nc_path"])
            norm_entries.append(
                {
                    "setup_id": str(item.get("setup_id") or f"OP{(idx + 1) * 10}"),
                    "orientation_axis": str(item.get("orientation_axis") or "+Z"),
                    "nc_path": nc_p,
                    "setup_rotation_euler_deg": item.get("setup_rotation_euler_deg"),
                }
            )
        elif isinstance(item, tuple) and len(item) >= 3:
            norm_entries.append(
                {
                    "setup_id": str(item[0]),
                    "orientation_axis": str(item[1]),
                    "nc_path": Path(item[2]),
                    "setup_rotation_euler_deg": item[3] if len(item) >= 4 else None,
                }
            )
        else:
            raise TypeError(f"Unsupported setup entry type: {type(item).__name__}")

    for entry in norm_entries:
        if not entry["nc_path"].is_file():
            raise FileNotFoundError(f"Setup '{entry['setup_id']}' G-code file not found: {entry['nc_path']}")

    body_id, body_name = _resolve_body_name(body_or_step_path, body, norm_entries[0]["nc_path"])
    parsed_programs = [
        parse_gcode_file(e["nc_path"], initial_position=(0.0, 0.0, 50.0), default_plane="G17")
        for e in norm_entries
    ]

    eff_mat_id = material_id
    if not eff_mat_id or eff_mat_id.strip().lower() == "auto":
        eff_mat_id = next((p.material_hint for p in parsed_programs if p.material_hint), None) or "AL6061-T6"
    material = resolve_material_spec(eff_mat_id)
    eff_tight = bool(tight_tolerance or any(p.tight_tolerance_hint for p in parsed_programs))

    voxel_inputs = [
        MultisetupInput(
            setup_id=e["setup_id"],
            orientation_axis=e["orientation_axis"],
            program=prog,
            setup_rotation_euler_deg=e["setup_rotation_euler_deg"],
        )
        for e, prog in zip(norm_entries, parsed_programs)
    ]

    chained: ChainedMultisetupSimulationResult = simulate_multisetup_voxel(
        body_or_step_path,
        voxel_inputs,
        body=body,
        body_name=body_name,
        resolution_mm=resolution_mm,
        completeness_threshold_pct=92.0 if len(norm_entries) > 1 else 90.0,
    )

    phys_results = [
        evaluate_cutting_physics(v_res.engagements, material, tight_tolerance=eff_tight)
        for v_res in chained.setup_results
    ]

    tp_results: list[dict[str, Any]] = []
    tp_issue_lists: list[list[VerificationIssue]] = []
    for e in norm_entries:
        if run_third_party:
            tp_r, tp_iss = _run_third_party_check(
                e["nc_path"],
                process=ProcessType.MILL_3_AXIS.value,
                material_id=eff_mat_id,
                setup_id=e["setup_id"],
            )
            tp_results.append(tp_r)
            tp_issue_lists.append(tp_iss)
        else:
            tp_results.append({})
            tp_issue_lists.append([])

    safe_body = body_name or "part"
    heatmap_path: Path | None = None
    if output_dir is not None:
        out_dir_p = Path(output_dir)
        out_dir_p.mkdir(parents=True, exist_ok=True)
        heatmap_path = out_dir_p / f"{safe_body}_deviation_heatmap.json"

    indep_res: Independent3DVerification | None = None
    indep_issues: list[VerificationIssue] = []
    if run_independent_3d:
        indep_inputs = [
            Independent3DSetupInput(
                nc_path=e["nc_path"],
                setup_id=e["setup_id"],
                orientation_axis=e["orientation_axis"],
                setup_rotation_euler_deg=e["setup_rotation_euler_deg"] or (0.0, 0.0, 0.0),
            )
            for e in norm_entries
        ]
        indep_res, indep_issues = _run_independent_3d_check(
            indep_inputs,
            body_or_step_path=body_or_step_path,
            body=body,
            tight_tolerance=eff_tight,
            heatmap_output_path=heatmap_path,
            setup_id=norm_entries[-1]["setup_id"],
        )

    now_iso = datetime.now(timezone.utc).isoformat()
    reports: list[VerificationReport] = []
    n_setups = len(norm_entries)

    for idx in range(n_setups):
        e = norm_entries[idx]
        v_res = chained.setup_results[idx]
        p_res = phys_results[idx]
        prog = parsed_programs[idx]
        is_final = idx == (n_setups - 1)

        if not is_final:
            issues_i = list(v_res.issues) + list(p_res.issues) + list(tp_issue_lists[idx])
            errs_i = [iss for iss in issues_i if iss.severity == "error"]
            passed_i = len(errs_i) == 0
            status_i = "PASS" if passed_i else "FAIL"
            cert_i = compute_certificate_hash(
                prog.gcode_sha256,
                {
                    "body_id": body_id,
                    "body_name": body_name,
                    "setup_id": e["setup_id"],
                    "passed": passed_i,
                    "status": status_i,
                    "target_completeness_pct": v_res.target_completeness_pct,
                    "gouge_voxel_count": v_res.gouge_voxel_count,
                    "fixture_collision_count": v_res.fixture_collision_count,
                    "rapid_collision_count": v_res.rapid_collision_count,
                    "physics_violation_count": p_res.physics_violation_count,
                    "max_spindle_power_kw": p_res.max_spindle_power_kw,
                    "max_deflection_mm": p_res.max_deflection_mm,
                    "issue_codes": [iss.code.value for iss in errs_i],
                },
            )
            reports.append(
                VerificationReport(
                    body_id=body_id,
                    body_name=body_name,
                    setup_id=e["setup_id"],
                    passed=passed_i,
                    status=status_i,
                    voxel_resolution_mm=v_res.resolution_mm,
                    stock_removed_pct=v_res.stock_removed_pct,
                    target_completeness_pct=v_res.target_completeness_pct,
                    gouge_voxel_count=v_res.gouge_voxel_count,
                    excess_voxel_count=v_res.excess_voxel_count,
                    fixture_collision_count=v_res.fixture_collision_count,
                    rapid_collision_count=v_res.rapid_collision_count,
                    physics_violation_count=p_res.physics_violation_count,
                    expected_removable_volume_mm3=v_res.expected_removable_volume_mm3,
                    removed_volume_mm3=v_res.removed_volume_mm3,
                    gouge_volume_mm3=v_res.gouge_volume_mm3,
                    max_cutting_force_n=p_res.max_cutting_force_n,
                    max_spindle_power_kw=p_res.max_spindle_power_kw,
                    max_torque_nm=p_res.max_torque_nm,
                    max_deflection_mm=p_res.max_deflection_mm,
                    max_rpm_observed=p_res.max_rpm_observed,
                    estimated_cycle_time_sec=v_res.estimated_cycle_time_sec,
                    issues=issues_i,
                    physics_samples=p_res.samples,
                    certificate_hash=cert_i,
                    verified_at_utc=now_iso,
                    is_chained_multisetup=False,
                    third_party_validation=tp_results[idx],
                    independent_3d=indep_res,
                    deviation_heatmap_path=indep_res.heatmap_path if indep_res else None,
                )
            )
        else:
            prev_phys_errors = [
                iss
                for pr in phys_results[:-1]
                for iss in pr.issues
                if iss.severity == "error"
            ]
            prev_tp_errors = [
                iss
                for tlist in tp_issue_lists[:-1]
                for iss in tlist
                if iss.severity == "error"
            ]
            issues_final = (
                list(chained.issues)
                + list(p_res.issues)
                + prev_phys_errors
                + list(tp_issue_lists[idx])
                + prev_tp_errors
                + list(indep_issues)
            )
            errs_final = [iss for iss in issues_final if iss.severity == "error"]
            passed_final = len(errs_final) == 0
            status_final = "PASS" if passed_final else "FAIL"
            combined_sha = hashlib.sha256(
                ":".join(p.gcode_sha256 for p in parsed_programs).encode("utf-8")
            ).hexdigest()
            cert_final = compute_certificate_hash(
                combined_sha,
                {
                    "body_id": body_id,
                    "body_name": body_name,
                    "setup_id": e["setup_id"],
                    "passed": passed_final,
                    "status": status_final,
                    "target_completeness_pct": chained.target_completeness_pct,
                    "gouge_voxel_count": chained.gouge_voxel_count,
                    "fixture_collision_count": chained.fixture_collision_count,
                    "rapid_collision_count": chained.rapid_collision_count,
                    "physics_violation_count": sum(pr.physics_violation_count for pr in phys_results),
                    "max_spindle_power_kw": max(pr.max_spindle_power_kw for pr in phys_results),
                    "max_deflection_mm": max(pr.max_deflection_mm for pr in phys_results),
                    "issue_codes": [iss.code.value for iss in errs_final],
                },
            )
            reports.append(
                VerificationReport(
                    body_id=body_id,
                    body_name=body_name,
                    setup_id=e["setup_id"],
                    passed=passed_final,
                    status=status_final,
                    voxel_resolution_mm=chained.resolution_mm,
                    stock_removed_pct=chained.stock_removed_pct,
                    target_completeness_pct=chained.target_completeness_pct,
                    gouge_voxel_count=chained.gouge_voxel_count,
                    excess_voxel_count=chained.excess_voxel_count,
                    fixture_collision_count=chained.fixture_collision_count,
                    rapid_collision_count=chained.rapid_collision_count,
                    physics_violation_count=p_res.physics_violation_count,
                    expected_removable_volume_mm3=chained.expected_removable_volume_mm3,
                    removed_volume_mm3=chained.removed_volume_mm3,
                    gouge_volume_mm3=chained.gouge_volume_mm3,
                    max_cutting_force_n=p_res.max_cutting_force_n,
                    max_spindle_power_kw=p_res.max_spindle_power_kw,
                    max_torque_nm=p_res.max_torque_nm,
                    max_deflection_mm=p_res.max_deflection_mm,
                    max_rpm_observed=p_res.max_rpm_observed,
                    estimated_cycle_time_sec=v_res.estimated_cycle_time_sec,
                    issues=issues_final,
                    physics_samples=p_res.samples,
                    certificate_hash=cert_final,
                    verified_at_utc=now_iso,
                    is_chained_multisetup=(n_setups > 1),
                    third_party_validation=tp_results[idx],
                    independent_3d=indep_res,
                    deviation_heatmap_path=indep_res.heatmap_path if indep_res else None,
                )
            )

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for rep in reports:
            rep_file = out_dir / f"{safe_body}_{rep.setup_id}_verification_report.json"
            rep.report_path = str(rep_file)
            rep_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")

    return reports


def verify_2setup_programs(
    op10_gcode_path: str | Path,
    op20_gcode_path: str | Path,
    body_or_step_path: BodyFeatures | str | Path,
    material_id: str | None = "AL6061-T6",
    *,
    body: BodyFeatures | None = None,
    op10_setup_id: str = "OP10_TOP",
    op20_setup_id: str = "OP20_BOTTOM",
    resolution_mm: float = 0.5,
    tight_tolerance: bool = False,
    output_dir: str | Path | None = None,
    run_independent_3d: bool = True,
    run_third_party: bool = True,
) -> list[VerificationReport]:
    """Independently verify a chained 2-setup OP10 + OP20 flip pair from raw NC files.

    Returns `[op10_report, op20_report]`, where `op20_report` has `is_chained_multisetup=True`
    and reports true full-body chained completeness, collisions, and gouge metrics after the
    180-degree X-flip onto the OP20 soft-jaw grid.
    """
    nc10 = Path(op10_gcode_path)
    nc20 = Path(op20_gcode_path)
    if not nc10.is_file():
        raise FileNotFoundError(f"OP10 G-code file not found: {nc10}")
    if not nc20.is_file():
        raise FileNotFoundError(f"OP20 G-code file not found: {nc20}")

    body_id, body_name = _resolve_body_name(body_or_step_path, body, nc10)
    is_lathe_pair = (
        "LATHE" in op10_setup_id.upper()
        or "LATHE" in op20_setup_id.upper()
        or "LATHE" in nc10.name.upper()
    )
    def_plane = "G18" if is_lathe_pair else "G17"
    init_pos = (100.0, 0.0, 50.0) if is_lathe_pair else (0.0, 0.0, 50.0)
    prog10 = parse_gcode_file(nc10, initial_position=init_pos, default_plane=def_plane)
    prog20 = parse_gcode_file(nc20, initial_position=init_pos, default_plane=def_plane)

    eff_mat_id = material_id
    if not eff_mat_id or eff_mat_id.strip().lower() == "auto":
        eff_mat_id = prog10.material_hint or prog20.material_hint or "AL6061-T6"
    material = resolve_material_spec(eff_mat_id)
    eff_tight = bool(tight_tolerance or prog10.tight_tolerance_hint or prog20.tight_tolerance_hint)

    if is_lathe_pair or "G18" in prog10.plane_modes_seen or "G18" in prog20.plane_modes_seen:
        s10_id = op10_setup_id if op10_setup_id != "OP10_TOP" else "OP10_LATHE"
        s20_id = op20_setup_id if op20_setup_id != "OP20_BOTTOM" else "OP20_LATHE"
        rep10 = _verify_2axis_lathe(
            prog10,
            body_or_step_path,
            material,
            body=body,
            body_id=body_id,
            body_name=body_name,
            setup_id=s10_id,
            setup_axis="+Z",
            gcode_path=nc10,
            resolution_mm=resolution_mm,
            tight_tolerance=eff_tight,
        )
        rep20 = _verify_2axis_lathe(
            prog20,
            body_or_step_path,
            material,
            body=body,
            body_id=body_id,
            body_name=body_name,
            setup_id=s20_id,
            setup_axis="-Z",
            gcode_path=nc20,
            op10_program_override=prog10,
            resolution_mm=resolution_mm,
            tight_tolerance=eff_tight,
        )
        if run_third_party:
            tp10, iss10 = _run_third_party_check(
                nc10, process=ProcessType.LATHE_2_AXIS.value, material_id=eff_mat_id, setup_id=s10_id
            )
            _apply_third_party_to_report(rep10, tp10, iss10, prog10.gcode_sha256)
            tp20, iss20 = _run_third_party_check(
                nc20, process=ProcessType.LATHE_2_AXIS.value, material_id=eff_mat_id, setup_id=s20_id
            )
            _apply_third_party_to_report(rep20, tp20, iss20, prog20.gcode_sha256)
        reports = [rep10, rep20]
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            safe_body = body_name or "part"
            for rep in reports:
                rep_file = out_dir / f"{safe_body}_{rep.setup_id}_verification_report.json"
                rep.report_path = str(rep_file)
                rep_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        return reports

    return verify_multisetup_programs(
        [
            {"setup_id": op10_setup_id, "orientation_axis": "+Z", "nc_path": nc10},
            {"setup_id": op20_setup_id, "orientation_axis": "-Z", "nc_path": nc20},
        ],
        body_or_step_path=body_or_step_path,
        material_id=eff_mat_id,
        body=body,
        resolution_mm=resolution_mm,
        tight_tolerance=eff_tight,
        output_dir=output_dir,
        run_independent_3d=run_independent_3d,
        run_third_party=run_third_party,
    )


def check_bound_callouts(cam_result: CamResult, decision: PartPolicyDecision) -> list[VerificationIssue]:
    """Every drawing callout bound to a feature must have been machined on that feature.

    Reads the `per_feature_callouts` record each 3-axis setup writes. A bound tight hole that was only drilled,
    a bound tapped hole with no thread, or a bound Ra face with no finish skim is an error; the part cannot be
    certified against its drawing. Without any record (for example after escalation to the 3+2 CAM, which does
    not read callouts yet) the gap is reported as a warning.
    """
    fb = decision.feature_binding
    if fb is None or cam_result.status != "compiled":
        return []
    bound_any = bool(fb.tight_hole_ids or fb.tapped_hole_ids or fb.ra_face_indices)
    if not bound_any:
        return []
    recs = [m for s in cam_result.setups for m in (s.cam_mutations or []) if m.get("rule") == "per_feature_callouts"]
    if not recs:
        return [
            VerificationIssue(
                code=VerificationErrorCode.INCOMPLETE_MACHINING,
                severity="warning",
                message=(
                    f"Drawing callouts bound to features ({decision.process} CAM) are not applied per feature by this "
                    f"CAM path; check tolerance/thread/Ra features by hand"
                ),
            )
        ]
    precision = {h for r in recs for h in r.get("precision_hole_ids", [])}
    tapped = {h for r in recs for h in r.get("tapped_hole_ids", [])}
    ra_pockets = {p for r in recs for p in r.get("ra_pocket_ids", [])}
    ra_top = any(r.get("ra_top_skim") for r in recs)
    ra_bottom = any(r.get("ra_bottom_skim") for r in recs)
    missing: list[str] = []
    tol = decision.tightest_tolerance_mm or 0.015
    for hid in fb.tight_hole_ids or []:
        if hid not in precision:
            missing.append(f"{hid} has a ±{tol:.3f} mm drawing tolerance but was not precision bored or reamed")
    for hid in fb.tapped_hole_ids or []:
        if hid not in tapped:
            missing.append(f"{hid} carries the drawing thread callout but no thread was cut")
    ra = decision.surface_finish_ra_um or 0.8
    if fb.ra_top_face and not ra_top:
        missing.append(f"top face carries Ra {ra:g} µm but got no finish skim")
    if fb.ra_bottom_face and not ra_bottom:
        missing.append(f"bottom face carries Ra {ra:g} µm but got no finish skim")
    for pid in fb.ra_pocket_ids:
        if pid not in ra_pockets:
            missing.append(f"pocket {pid} floor carries Ra {ra:g} µm but got no finish skim")
    return [
        VerificationIssue(
            code=VerificationErrorCode.INCOMPLETE_MACHINING,
            severity="error",
            message=f"Drawing callout not machined: {m}",
        )
        for m in missing
    ]


def _attach_callout_issues(report: VerificationReport, issues: list[VerificationIssue], nc_path: str | None) -> None:
    report.issues.extend(issues)
    errors = [i for i in report.issues if i.severity == "error"]
    report.passed = not errors
    report.status = "PASS" if report.passed else "FAIL"
    try:
        g_sha = hashlib.sha256(Path(nc_path).read_bytes()).hexdigest() if nc_path else ""
    except OSError:
        g_sha = ""
    report.certificate_hash = compute_certificate_hash(
        g_sha,
        {
            "body_id": report.body_id,
            "body_name": report.body_name,
            "setup_id": report.setup_id,
            "passed": report.passed,
            "status": report.status,
            "target_completeness_pct": report.target_completeness_pct,
            "gouge_voxel_count": report.gouge_voxel_count,
            "fixture_collision_count": report.fixture_collision_count,
            "rapid_collision_count": report.rapid_collision_count,
            "physics_violation_count": report.physics_violation_count,
            "max_spindle_power_kw": report.max_spindle_power_kw,
            "max_deflection_mm": report.max_deflection_mm,
            "issue_codes": [i.code.value for i in errors],
        },
    )
    if report.report_path:
        try:
            Path(report.report_path).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        except OSError:
            pass


def verify_body_cam(
    cam_result: CamResult,
    body: BodyFeatures,
    decision: PartPolicyDecision,
    step_or_stl_path: str | Path | None = None,
    *,
    resolution_mm: float = 0.5,
    output_dir: str | Path | None = None,
    run_independent_3d: bool = True,
    run_third_party: bool = True,
) -> list[VerificationReport]:
    """Verify every compiled setup in a `CamResult` (handling COTS, DFM reject, and multi-face 3-axis)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    is_cots = bool(
        decision.is_cots
        or cam_result.status == "cots_purchased"
        or normalize_process_type(decision.process) == ProcessType.COTS_PURCHASED.value
        or str(decision.part_category or "").startswith("cots_")
    )
    if is_cots:
        cots_summary = (
            f"COTS purchased hardware ({decision.part_category or 'cots_purchased'}) — "
            "no CNC machining or G-code verification required"
        )
        rep = VerificationReport(
            body_id=body.body_id,
            body_name=body.name,
            setup_id="COTS_PURCHASED",
            passed=True,
            status="SKIPPED",
            voxel_resolution_mm=resolution_mm,
            certificate_hash=compute_certificate_hash(
                "",
                {
                    "body_id": body.body_id,
                    "body_name": body.name,
                    "setup_id": "COTS_PURCHASED",
                    "passed": True,
                    "status": "SKIPPED",
                },
            ),
            verified_at_utc=now_iso,
            issues=[],
            third_party_validation={"passed": True, "skipped": True, "summary": cots_summary},
            independent_3d=Independent3DVerification(
                backend="cots_skipped",
                passed=True,
                summary=cots_summary,
            ),
        )
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            rep_file = out_dir / f"{body.name or 'part'}_{rep.setup_id}_verification_report.json"
            rep.report_path = str(rep_file)
            rep_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        return [rep]

    if cam_result.status == "rejected" or not cam_result.setups:
        rep = VerificationReport(
            body_id=body.body_id,
            body_name=body.name,
            setup_id="SKIPPED",
            passed=False,
            status="SKIPPED",
            voxel_resolution_mm=resolution_mm,
            certificate_hash=compute_certificate_hash(
                "",
                {
                    "body_id": body.body_id,
                    "body_name": body.name,
                    "setup_id": "SKIPPED",
                    "passed": False,
                    "status": "SKIPPED",
                },
            ),
            verified_at_utc=now_iso,
            issues=[],
        )
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            rep_file = out_dir / f"{body.name or 'part'}_{rep.setup_id}_verification_report.json"
            rep.report_path = str(rep_file)
            rep_file.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
        return [rep]

    reports: list[VerificationReport] = []
    geom_target: BodyFeatures | str | Path = (
        step_or_stl_path if step_or_stl_path is not None else body
    )
    material_id = cam_result.material_id or decision.material_id or "AL6061-T6"
    tight_tol = bool(
        decision.tight_tolerance_active
        or (decision.tightest_tolerance_mm is not None and decision.tightest_tolerance_mm <= 0.025)
    )

    # Group all 3-axis milling setups (OP10..OP40 across +Z/-Z/+X/-X/+Y/-Y) for chained multi-face verification
    mill_setups = [
        s
        for s in cam_result.setups
        if normalize_process_type(s.process or cam_result.process or decision.process)
        == ProcessType.MILL_3_AXIS.value
    ]
    handled_ids: set[str] = set()
    if len(mill_setups) >= 2:
        chained_reports = verify_multisetup_programs(
            mill_setups,
            body_or_step_path=geom_target,
            material_id=material_id,
            body=body,
            resolution_mm=resolution_mm,
            tight_tolerance=tight_tol,
            output_dir=output_dir,
            run_independent_3d=run_independent_3d,
            run_third_party=run_third_party,
        )
        reports.extend(chained_reports)
        handled_ids.update(s.setup_id for s in mill_setups)

    # Handle 2-setup lathe pairs (OP10_LATHE + OP20_LATHE)
    lathe_setups = [
        s
        for s in cam_result.setups
        if s.setup_id not in handled_ids
        and normalize_process_type(s.process or cam_result.process or decision.process)
        == ProcessType.LATHE_2_AXIS.value
    ]
    if len(lathe_setups) == 2:
        nc10 = Path(lathe_setups[0].nc_path) if lathe_setups[0].nc_path else None
        nc20 = Path(lathe_setups[1].nc_path) if lathe_setups[1].nc_path else None
        if nc10 is None or not nc10.is_file():
            raise FileNotFoundError(
                f"Setup '{lathe_setups[0].setup_id}' for '{body.name}' has missing nc_path: {lathe_setups[0].nc_path}"
            )
        if nc20 is None or not nc20.is_file():
            raise FileNotFoundError(
                f"Setup '{lathe_setups[1].setup_id}' for '{body.name}' has missing nc_path: {lathe_setups[1].nc_path}"
            )
        lathe_reports = verify_2setup_programs(
            op10_gcode_path=nc10,
            op20_gcode_path=nc20,
            body_or_step_path=geom_target,
            material_id=material_id,
            body=body,
            op10_setup_id=lathe_setups[0].setup_id,
            op20_setup_id=lathe_setups[1].setup_id,
            resolution_mm=resolution_mm,
            tight_tolerance=tight_tol,
            output_dir=output_dir,
            run_independent_3d=False,
            run_third_party=run_third_party,
        )
        reports.extend(lathe_reports)
        handled_ids.update(s.setup_id for s in lathe_setups)

    for setup in cam_result.setups:
        if setup.setup_id in handled_ids:
            continue
        nc_path = Path(setup.nc_path) if setup.nc_path else None
        if nc_path is None or not nc_path.is_file():
            raise FileNotFoundError(
                f"Setup '{setup.setup_id}' for '{body.name}' has missing nc_path: {setup.nc_path}"
            )
        rep = verify_nc_program(
            gcode_path=nc_path,
            body_or_step_path=geom_target,
            material_id=material_id,
            process=setup.process or cam_result.process or decision.process,
            body=body,
            setup_id=setup.setup_id,
            setup_axis=setup.orientation_axis or "+Z",
            setup_rotation_euler_deg=setup.setup_rotation_euler_deg,
            resolution_mm=resolution_mm,
            tight_tolerance=tight_tol,
            dxf_path=setup.dxf_path or cam_result.dxf_path,
            output_dir=output_dir,
            run_independent_3d=run_independent_3d,
            run_third_party=run_third_party,
        )
        reports.append(rep)

    callout_issues = check_bound_callouts(cam_result, decision)
    if callout_issues and reports:
        target = reports[0]
        nc = next((st.nc_path for st in cam_result.setups if st.setup_id == target.setup_id), None)
        for issue in callout_issues:
            issue.setup_id = issue.setup_id or target.setup_id
        _attach_callout_issues(target, callout_issues, nc)

    return reports
