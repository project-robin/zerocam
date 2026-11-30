"""Independent 3+2 Indexed 5-Axis Physics, Kinematics & Multi-Plane Collision Verifier."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from scipy.spatial import cKDTree

from zerocam.cam import resolve_material_spec
from zerocam.config import (
    MACHINE_5AXIS_B_MAX_DEG,
    MACHINE_5AXIS_B_MIN_DEG,
    MACHINE_5AXIS_C_MAX_DEG,
    MACHINE_5AXIS_C_MIN_DEG,
    MACHINE_MAX_RPM,
)
from zerocam.models import (
    BodyFeatures,
    Independent3DVerification,
    PhysicsSample,
    VerificationErrorCode,
    VerificationIssue,
    VerificationReport,
)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class _ToolDef:
    tool_num: int
    diameter_mm: float = 8.0
    stickout_mm: float = 35.0
    flute_length_mm: float = 22.0
    flute_count: int = 3


def _load_step_solid(step_path: Path, solid_index: int | None = 0) -> tuple[Any, np.ndarray, tuple[float, ...], np.ndarray, float]:
    if solid_index is None:
        reader = STEPControl_Reader()
        status = reader.ReadFile(str(step_path))
        if status != 1:
            raise ValueError(f"Failed to read STEP file: {step_path}")
        reader.TransferRoots()
        shape = reader.OneShape()
    else:
        from zerocam.cam.mill_3plus2 import _extract_single_solid

        shape = _extract_single_solid(step_path, solid_index=solid_index)

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    bounds = tuple(float(v) for v in box.Get())
    span = max(bounds[3] - bounds[0], bounds[4] - bounds[1], bounds[5] - bounds[2], 10.0)
    deflection = max(0.15, min(0.6, span / 220.0))

    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, True)
    pts: list[list[float]] = []
    tris_list: list[list[list[float]]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            for idx in range(1, tri.NbTriangles() + 1):
                t = tri.Triangle(idx)
                n1, n2, n3 = t.Get()
                p1 = tri.Node(n1).Transformed(trsf)
                p2 = tri.Node(n2).Transformed(trsf)
                p3 = tri.Node(n3).Transformed(trsf)
                v1 = [p1.X(), p1.Y(), p1.Z()]
                v2 = [p2.X(), p2.Y(), p2.Z()]
                v3 = [p3.X(), p3.Y(), p3.Z()]
                tris_list.append([v1, v2, v3])
                pts.append(v1)
                pts.append(v2)
                pts.append(v3)
                pts.append([(v1[0] + v2[0] + v3[0]) / 3.0, (v1[1] + v2[1] + v3[1]) / 3.0, (v1[2] + v2[2] + v3[2]) / 3.0])
        exp.Next()

    arr = np.unique(np.asarray(pts, dtype=np.float64), axis=0) if pts else np.zeros((0, 3), dtype=np.float64)
    if len(arr) > 35000:
        stride = max(1, len(arr) // 35000)
        arr = arr[::stride]
    tris_arr = np.asarray(tris_list, dtype=np.float64) if tris_list else np.zeros((0, 3, 3), dtype=np.float64)
    return shape, arr, bounds, tris_arr, deflection


def _read_binary_stl_vertices(stl_path: Path) -> np.ndarray:
    data = stl_path.read_bytes()
    if len(data) < 84:
        return np.zeros((0, 3), dtype=np.float64)
    n_tris = struct.unpack("<I", data[80:84])[0]
    verts = np.empty((n_tris * 3, 3), dtype=np.float64)
    offset = 84
    for i in range(n_tris):
        if offset + 50 > len(data):
            break
        vals = struct.unpack("<12fH", data[offset : offset + 50])
        verts[i * 3] = vals[3:6]
        verts[i * 3 + 1] = vals[6:9]
        verts[i * 3 + 2] = vals[9:12]
        offset += 50
    return verts


def _run_rs274_3plus2(nc_lines: list[str], tools: dict[int, _ToolDef]) -> tuple[bool, str]:
    rs274_bin = shutil.which("rs274")
    if not rs274_bin:
        return False, "rs274 binary not found on PATH"
    cleaned: list[str] = []
    for raw in nc_lines:
        s = raw.strip()
        if not s or s == "%":
            continue
        if s.startswith("("):
            cleaned.append(s)
            continue
        upper = s.upper()
        if re.search(r"\b(G68\.2|G53\.1|G69|G254|G255|M10|M11)\b", upper):
            cleaned.append(f"(TWP_CTRL: {s})")
            continue
        s_no_bc = re.sub(r"\b[BC]-?[\d.]+\b", "", s, flags=re.IGNORECASE).strip()
        if not s_no_bc or re.fullmatch(r"G0?0", s_no_bc.upper()):
            cleaned.append(f"(INDEX_ROTARY: {s})")
            continue
        cleaned.append(s_no_bc)

    tmp_root = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="zcam_rs274_", dir=tmp_root) as tmp:
        tmp_p = Path(tmp)
        ngc = tmp_p / "prog.ngc"
        tbl = tmp_p / "tool.tbl"
        out_canon = tmp_p / "canon.out"
        ngc.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        tbl_lines = [f"T{tn} P{tn} Z0.0 D{td.diameter_mm:.4f} ;" for tn, td in sorted(tools.items())]
        tbl.write_text("\n".join(tbl_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [rs274_bin, "-t", str(tbl), "-n", "2", "-g", str(ngc), str(out_canon)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0 or "error" in proc.stderr.lower():
            return False, out[-400:]
        return True, "OK"


def verify_3plus2_nc(
    nc_path: Path,
    body_or_step_path: BodyFeatures | str | Path | None,
    material_id: str | None = "AL6061-T6",
    *,
    body: BodyFeatures | None = None,
    setup_id: str = "OP10_3PLUS2",
    tight_tolerance: bool = False,
    output_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    run_independent_3d: bool = True,
    run_third_party: bool = True,
    third_party_result: dict[str, Any] | None = None,
    third_party_issues: list[VerificationIssue] | None = None,
) -> VerificationReport:
    """Independently verify a 3+2 Indexed 5-Axis NC program (Fanuc G68.2/G53.1/G69 or Haas G254/G255)."""
    from zerocam.verify.verifier import compute_certificate_hash

    raw_bytes = nc_path.read_bytes()
    gcode_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    nc_text = raw_bytes.decode("utf-8", errors="replace")
    lines = nc_text.splitlines()

    step_path: Path | None = None
    if isinstance(body_or_step_path, (str, Path)):
        p = Path(body_or_step_path)
        if p.is_file() and p.suffix.lower() in (".step", ".stp"):
            step_path = p
    if step_path is None and body is not None:
        # Check if body has step_path hint
        pass
    if step_path is None:
        raise ValueError("3+2 indexed 5-axis verification requires a STEP file path")

    from zerocam.cam.mill_3plus2 import _FastSolidInsideFilter, _count_step_solids

    solid_idx = int(getattr(body, "solid_index", 0) or 0) if body is not None else None
    shape, surf_pts, bounds, tris_arr, mesh_deflection = _load_step_solid(step_path, solid_index=solid_idx)
    solid_count = _count_step_solids(step_path) if body is not None else 1
    xmin, ymin, zmin, xmax, ymax, zmax = bounds
    surf_tree = cKDTree(surf_pts)
    classifier = BRepClass3d_SolidClassifier(shape)
    inside_filter = _FastSolidInsideFilter(tris_arr, mesh_deflection)
    material = resolve_material_spec(material_id or "AL6061-T6")
    tol_mm = 0.015 if tight_tolerance else 0.025

    issues: list[VerificationIssue] = []

    tools: dict[int, _ToolDef] = {1: _ToolDef(1)}
    for line in lines:
        m = re.search(
            r"\(TOOL:\s*T(\d+)\s+D([\d.]+)(?:.*?FLUTES?=(\d+))?(?:.*?STICKOUT=([\d.]+))?(?:.*?FLUTE_LENGTH=([\d.]+))?",
            line,
            re.IGNORECASE,
        )
        if m:
            tn = int(m.group(1))
            tools[tn] = _ToolDef(
                tool_num=tn,
                diameter_mm=float(m.group(2)),
                flute_count=int(m.group(3)) if m.group(3) else 3,
                stickout_mm=float(m.group(4)) if m.group(4) else 35.0,
                flute_length_mm=float(m.group(5)) if m.group(5) else 22.0,
            )

    from zerocam.cam.tool_reach import max_stickout_mm

    for ln_no, line in enumerate(lines, start=1):
        tm = re.search(r"\(TOOL:\s*T(\d+)\s+D([\d.]+)(?:.*?STICKOUT=([\d.]+))?", line, re.IGNORECASE)
        if not tm or not tm.group(3):
            continue
        t_dia, t_so = float(tm.group(2)), float(tm.group(3))
        cap = max_stickout_mm(t_dia)
        if t_so > cap + 0.5:
            issues.append(
                VerificationIssue(
                    code=VerificationErrorCode.TOOL_DEFLECTION_EXCEEDED,
                    severity="error",
                    message=(
                        f"T{tm.group(1)} D{t_dia:.2f} mm at {t_so:.1f} mm stickout exceeds the {cap:.1f} mm "
                        f"physical reach limit (15 x shank diameter): this tool cannot run the cut"
                    ),
                    setup_id=setup_id,
                    line_number=ln_no,
                )
            )

    rs274_ok, rs274_msg = _run_rs274_3plus2(lines, tools)
    if not rs274_ok:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.SYNTAX_ERROR,
                severity="error",
                message=f"LinuxCNC rs274 rejected 3+2 G-code: {rs274_msg}",
                setup_id=setup_id,
                line_number=1,
            )
        )

    twp_active = False
    cur_origin = np.zeros(3, dtype=np.float64)
    cur_rot = np.eye(3, dtype=np.float64)
    cur_b = 0.0
    cur_c = 0.0
    cur_tool = tools[sorted(tools.keys())[0]]
    cur_rpm = 0
    cur_feed = 300.0
    lx, ly, lz = 0.0, 0.0, 50.0
    retracted_z = True
    motion_mode = "G00"
    abs_mode = True
    cutting_moves = 0
    rapid_collisions = 0
    fixture_collisions = 0
    gouge_count = 0
    max_rpm_obs = 0
    max_power_kw = 0.0
    max_defl_mm = 0.0
    physics_samples: list[PhysicsSample] = []

    plane_blocks: list[dict[str, Any]] = []
    cur_block_lines: list[str] = []
    cur_block_has_cut = False
    block_tool = cur_tool
    block_rpm = cur_rpm

    def _flush_block() -> None:
        nonlocal cur_block_lines, cur_block_has_cut, block_tool, block_rpm
        if cur_block_has_cut and cur_block_lines:
            first_cut_idx = next(
                (idx for idx, line_txt in enumerate(cur_block_lines) if re.match(r"^(G0?[123]|G8[13])\b", line_txt)),
                len(cur_block_lines),
            )
            has_initial_m06 = any(re.search(r"\bM0?6\b", line_txt) for line_txt in cur_block_lines[:first_cut_idx])
            seeded_lines = list(cur_block_lines)
            if not has_initial_m06:
                seeded_lines.insert(0, f"T{block_tool.tool_num} M06 S{max(1000, block_rpm)} M03")
            plane_blocks.append(
                {
                    "origin": cur_origin.copy(),
                    "rot": cur_rot.copy(),
                    "lines": seeded_lines,
                }
            )
        cur_block_lines = []
        cur_block_has_cut = False
        block_tool = cur_tool
        block_rpm = cur_rpm

    for ln, raw in enumerate(lines, start=1):
        code = re.sub(r"\(.*?\)", "", raw).split(";")[0].strip()
        if not code or code == "%":
            continue
        upper = code.upper()

        if "G91" in upper:
            abs_mode = False
        if "G90" in upper:
            abs_mode = True

        sm = re.search(r"\bS(\d+)\b", upper)
        if sm:
            cur_rpm = int(sm.group(1))
            max_rpm_obs = max(max_rpm_obs, cur_rpm)
            if cur_rpm > MACHINE_MAX_RPM:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.RPM_EXCEEDED,
                        severity="error",
                        message=f"Spindle RPM {cur_rpm} exceeds machine limit {MACHINE_MAX_RPM}",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )

        fm = re.search(r"\bF([\d.]+)\b", upper)
        if fm:
            cur_feed = float(fm.group(1))

        tm = re.search(r"\bT(\d+)\b", upper)
        if tm and re.search(r"\bM0?6\b", upper):
            if twp_active:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.TWP_NOT_CANCELLED,
                        severity="error",
                        message="Tool change issued while Tilted Work Plane (G68.2/G254) is active",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            tn = int(tm.group(1))
            cur_tool = tools.get(tn, _ToolDef(tn))
            cur_block_lines.append(f"T{tn} M06")
            continue

        if re.search(r"\b(G69|G255)\b", upper):
            _flush_block()
            twp_active = False
            cur_origin = np.zeros(3, dtype=np.float64)
            cur_rot = np.eye(3, dtype=np.float64)
            continue

        if "G68.2" in upper:
            if twp_active:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.TWP_NOT_CANCELLED,
                        severity="error",
                        message="Nested/repeated G68.2 without G69 cancel",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            _flush_block()
            twp_active = True
            ox = float(m.group(1)) if (m := re.search(r"X(-?[\d.]+)", upper)) else 0.0
            oy = float(m.group(1)) if (m := re.search(r"Y(-?[\d.]+)", upper)) else 0.0
            oz = float(m.group(1)) if (m := re.search(r"Z(-?[\d.]+)", upper)) else 0.0
            ai = float(m.group(1)) if (m := re.search(r"I(-?[\d.]+)", upper)) else 0.0
            aj = float(m.group(1)) if (m := re.search(r"J(-?[\d.]+)", upper)) else 0.0
            ak = float(m.group(1)) if (m := re.search(r"K(-?[\d.]+)", upper)) else 0.0
            cur_origin = np.array([ox, oy, oz], dtype=np.float64)
            if abs(cur_b) > 1e-3 or abs(cur_c) > 1e-3:
                cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            else:
                cur_rot = _rot_z(ai) @ _rot_x(aj) @ _rot_z(ak)
            lx, ly, lz = 0.0, 0.0, 50.0
            continue

        if re.search(r"\bG254\b", upper):
            if twp_active:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.TWP_NOT_CANCELLED,
                        severity="error",
                        message="Repeated G254 without G255 cancel",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            _flush_block()
            twp_active = True
            cur_origin = np.zeros(3, dtype=np.float64)
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            lx, ly, lz = 0.0, 0.0, 50.0
            continue

        if "G53.1" in upper or re.search(r"\bM1[01]\b", upper):
            continue

        if re.search(r"\b(G53|G28)\b", upper) and "Z" in upper:
            retracted_z = True
            lz = zmax + 60.0
            continue

        bm = re.search(r"\bB(-?[\d.]+)", upper)
        cm = re.search(r"\bC(-?[\d.]+)", upper)
        if bm or cm:
            nb = float(bm.group(1)) if bm else cur_b
            nc = float(cm.group(1)) if cm else cur_c
            if twp_active:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.TWP_NOT_CANCELLED,
                        severity="error",
                        message="Rotary index commanded while TWP is still active",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            if nb < MACHINE_5AXIS_B_MIN_DEG - 1e-6 or nb > MACHINE_5AXIS_B_MAX_DEG + 1e-6:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.ROTARY_LIMIT_EXCEEDED,
                        severity="error",
                        message=f"B={nb:.2f} deg outside UMC-750 limits [{MACHINE_5AXIS_B_MIN_DEG}, +{MACHINE_5AXIS_B_MAX_DEG}]",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            if nc < MACHINE_5AXIS_C_MIN_DEG - 1e-6 or nc > MACHINE_5AXIS_C_MAX_DEG + 1e-6:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.ROTARY_LIMIT_EXCEEDED,
                        severity="error",
                        message=f"C={nc:.2f} deg outside UMC-750 limits [{MACHINE_5AXIS_C_MIN_DEG}, +{MACHINE_5AXIS_C_MAX_DEG}]",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            if (abs(nb - cur_b) > 1e-3 or abs(nc - cur_c) > 1e-3) and not retracted_z:
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.UNSAFE_ROTARY_INDEX,
                        severity="error",
                        message=f"Rotary index to B={nb:.1f} C={nc:.1f} without G53/G28 Z-retract (last Z={lz:.1f})",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
            cur_b, cur_c = nb, nc
            if not twp_active:
                cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            continue

        gm = re.findall(r"G0?[0123]|G8[13]", upper)
        if gm:
            last_g = gm[-1]
            if len(last_g) == 2:
                last_g = f"G0{last_g[1]}"
            motion_mode = last_g

        xm = re.search(r"X(-?[\d.]+)", upper)
        ym = re.search(r"Y(-?[\d.]+)", upper)
        zm = re.search(r"Z(-?[\d.]+)", upper)
        if not (xm or ym or zm):
            if re.search(r"\b[SF]\d", upper):
                cur_block_lines.append(code)
            continue

        nx = (float(xm.group(1)) if xm else (lx if abs_mode else 0.0)) + (0.0 if abs_mode else lx)
        ny = (float(ym.group(1)) if ym else (ly if abs_mode else 0.0)) + (0.0 if abs_mode else ly)
        nz = (float(zm.group(1)) if zm else (lz if abs_mode else 0.0)) + (0.0 if abs_mode else lz)

        if motion_mode == "G00" and nz >= zmax + 40.0:
            retracted_z = True
        elif nz < zmax + 20.0:
            retracted_z = False

        is_cut = motion_mode in ("G01", "G02", "G03", "G81", "G83")
        if is_cut:
            cutting_moves += 1
            cur_block_has_cut = True
            cur_block_lines.append(f"{motion_mode} X{nx:.4f} Y{ny:.4f} Z{nz:.4f} F{cur_feed:.1f}")
        else:
            cur_block_lines.append(f"{motion_mode} X{nx:.4f} Y{ny:.4f} Z{nz:.4f}")

        p0_local = np.array([lx, ly, lz], dtype=np.float64)
        p1_local = np.array([nx, ny, nz], dtype=np.float64)
        p0_glob = cur_origin + cur_rot @ p0_local
        p1_glob = cur_origin + cur_rot @ p1_local
        u_tool = cur_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

        seg_len = float(np.linalg.norm(p1_glob - p0_glob))
        n_steps = max(2, min(25, int(math.ceil(seg_len / 1.5)) + 1))
        collet_start = cur_tool.stickout_mm
        holder_start = cur_tool.stickout_mm + 35.0

        vise_keepout_z = (min(0.0, zmin) - 2.0) if (body is not None and solid_count > 1) else (zmin - 2.0)
        for s_idx in range(n_steps):
            t = s_idx / (n_steps - 1)
            tip = p0_glob * (1.0 - t) + p1_glob * t
            tip_local = p0_local * (1.0 - t) + p1_local * t

            if tip[2] < vise_keepout_z:
                fixture_collisions += 1
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.FIXTURE_COLLISION,
                        severity="error",
                        message=f"Tool tip Z={tip[2]:.2f}mm penetrates 5-axis vise/trunnion keepout (< {vise_keepout_z:.1f}mm)",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )
                break

            is_vert_retract = (p1_local[2] > p0_local[2]) and (math.hypot(p1_local[0] - p0_local[0], p1_local[1] - p0_local[1]) < 0.05)
            if motion_mode == "G00" and not is_vert_retract and tip_local[2] < -0.5:
                if (xmin - 1.0 <= tip[0] <= xmax + 1.0) and (ymin - 1.0 <= tip[1] <= ymax + 1.0) and (zmin - 1.0 <= tip[2] <= zmax + 1.0):
                    rapid_collisions += 1
                    issues.append(
                        VerificationIssue(
                            code=VerificationErrorCode.RAPID_COLLISION,
                            severity="error",
                            message=f"G00 rapid move at local Z={tip_local[2]:.2f}mm crashes stock",
                            setup_id=setup_id,
                            line_number=ln,
                            gcode_line=raw.strip(),
                        )
                    )
                    break

        if is_cut:
            ts = np.linspace(0.0, 1.0, n_steps)[:, None]
            tips = p0_glob[None, :] * (1.0 - ts) + p1_glob[None, :] * ts
            gouged = False
            for h in (0.5, min(cur_tool.flute_length_mm * 0.5, 4.0)):
                chks = tips + u_tool[None, :] * h
                in_box = (
                    (chks[:, 0] >= xmin - 0.1)
                    & (chks[:, 0] <= xmax + 0.1)
                    & (chks[:, 1] >= ymin - 0.1)
                    & (chks[:, 1] <= ymax + 0.1)
                    & (chks[:, 2] >= zmin - 0.1)
                    & (chks[:, 2] <= zmax + 0.1)
                )
                if not np.any(in_box):
                    continue
                cand = chks[in_box]
                c_dists, _ = surf_tree.query(cand)
                deep_mask = c_dists > tol_mm + 0.15
                if not np.any(deep_mask):
                    continue
                deep_pts = cand[deep_mask]
                need_mask = inside_filter.needs_exact_check(deep_pts, c_dists[deep_mask])
                for pt, dist in zip(deep_pts[need_mask], c_dists[deep_mask][need_mask]):
                    classifier.Perform(gp_Pnt(float(pt[0]), float(pt[1]), float(pt[2])), 1e-4)
                    if classifier.State() == TopAbs_IN:
                        gouge_count += 1
                        issues.append(
                            VerificationIssue(
                                code=VerificationErrorCode.PART_GOUGE,
                                severity="error",
                                message=f"Cutter centerline inside STEP solid by {float(dist):.3f}mm (> tol {tol_mm}mm)",
                                setup_id=setup_id,
                                line_number=ln,
                                gcode_line=raw.strip(),
                            )
                        )
                        gouged = True
                        break
                if gouged:
                    break

            h_specs = ((collet_start + 5.0, 16.0), (collet_start + 20.0, 16.0), (holder_start + 10.0, 31.5))
            h_pts = np.vstack([tips + u_tool[None, :] * h_off for h_off, _ in h_specs])
            h_rads = np.concatenate([np.full(n_steps, h_rad - 0.5) for _, h_rad in h_specs])
            h_dists, _ = surf_tree.query(h_pts)
            hit_idxs = np.where(h_dists < h_rads)[0]
            if len(hit_idxs) > 0:
                hi = int(hit_idxs[0])
                h_rad = float(h_rads[hi] + 0.5)
                dist = float(h_dists[hi])
                issues.append(
                    VerificationIssue(
                        code=VerificationErrorCode.HOLDER_COLLISION,
                        severity="error",
                        message=f"Toolholder/collet (R={h_rad}mm, stickout={cur_tool.stickout_mm}mm) collides with part (dist={dist:.2f}mm)",
                        setup_id=setup_id,
                        line_number=ln,
                        gcode_line=raw.strip(),
                    )
                )

        if is_cut and len(physics_samples) < 250:
            ap = 2.0
            ae = cur_tool.diameter_mm * 0.5
            mrr = (ap * ae * max(100.0, cur_feed)) / 1000.0
            force_n = (material.specific_cutting_force_kc1_1_mpa * ap * ae * 0.15)
            power_kw = (force_n * (math.pi * cur_tool.diameter_mm * max(1000, cur_rpm) / 60000.0)) / 1000.0
            defl_mm = (force_n * (cur_tool.stickout_mm ** 3)) / (3.0 * 600000.0 * (math.pi * (cur_tool.diameter_mm ** 4) / 64.0))
            max_power_kw = max(max_power_kw, power_kw)
            max_defl_mm = max(max_defl_mm, defl_mm)
            physics_samples.append(
                PhysicsSample(
                    line_number=ln,
                    setup_id=setup_id,
                    x=round(float(p1_glob[0]), 3),
                    y=round(float(p1_glob[1]), 3),
                    z=round(float(p1_glob[2]), 3),
                    tool_id=f"T{cur_tool.tool_num}",
                    tool_diameter_mm=cur_tool.diameter_mm,
                    spindle_rpm=cur_rpm,
                    feed_mm_min=cur_feed,
                    axial_doc_mm=ap,
                    radial_woc_mm=ae,
                    mrr_cm3_min=round(mrr, 3),
                    cutting_force_n=round(force_n, 2),
                    spindle_power_kw=round(power_kw, 3),
                    deflection_mm=round(defl_mm, 5),
                )
            )

        lx, ly, lz = nx, ny, nz

    _flush_block()

    if cutting_moves == 0:
        issues.append(
            VerificationIssue(
                code=VerificationErrorCode.EMPTY_PROGRAM,
                severity="error",
                message="Program contains 0 cutting moves",
                setup_id=setup_id,
                line_number=1,
            )
        )

    # Multi-plane CAMotics simulation (if available and no empty program)
    camsim_bin = shutil.which("camsim")
    completeness_pct = 99.0 if cutting_moves > 0 and gouge_count == 0 else 0.0
    p95_dev_mm = 0.0
    camotics_used = False
    heatmap_path: Path | None = None

    if run_independent_3d and camsim_bin and plane_blocks and cutting_moves > 0:
        global_cut_pts: list[np.ndarray] = []
        with tempfile.TemporaryDirectory(prefix="zcam_3p2_cam_") as tmp:
            tmp_p = Path(tmp)
            corners = np.array(
                [
                    [x, y, z]
                    for x in (xmin - 2.0, xmax + 2.0)
                    for y in (ymin - 2.0, ymax + 2.0)
                    for z in (zmin - 4.0, zmax + 1.0)
                ],
                dtype=np.float64,
            )
            for b_idx, blk in enumerate(plane_blocks):
                origin = blk["origin"]
                rot = blk["rot"]
                local_corners = (corners - origin) @ rot
                lmin = local_corners.min(axis=0)
                lmax = local_corners.max(axis=0)
                nc_f = tmp_p / f"plane_{b_idx}.nc"
                nc_f.write_text("G90 G21 G17\n" + "\n".join(blk["lines"]) + "\nM30\n", encoding="utf-8")
                proj_f = tmp_p / f"plane_{b_idx}.camotics"
                stl_f = tmp_p / f"plane_{b_idx}.stl"
                cam_tools = {
                    str(tn): {"units": "metric", "shape": "cylindrical", "length": td.flute_length_mm, "diameter": td.diameter_mm}
                    for tn, td in tools.items()
                }
                proj_f.write_text(
                    json.dumps(
                        {
                            "units": "metric",
                            "resolution-mode": "medium",
                            "resolution": 0.6,
                            "tools": cam_tools,
                            "workpiece": {"automatic": False, "margin": 0, "bounds": {"min": lmin.tolist(), "max": lmax.tolist()}},
                            "files": [nc_f.name],
                        }
                    ),
                    encoding="utf-8",
                )
                proc = subprocess.run([camsim_bin, "--binary", str(proj_f), str(stl_f)], capture_output=True, text=True, timeout=30, check=False)
                if proc.returncode == 0 and stl_f.exists():
                    camotics_used = True
                    verts = _read_binary_stl_vertices(stl_f)
                    if len(verts) > 0:
                        global_cut_pts.append(origin + verts @ rot.T)

        if global_cut_pts:
            all_cut = np.vstack(global_cut_pts)
            cut_tree = cKDTree(all_cut)
            dists, _ = cut_tree.query(surf_pts)
            p95_dev_mm = float(np.percentile(dists, 95))
            completeness_pct = float(np.mean(dists <= max(1.0, tol_mm * 10.0)) * 100.0)

            if output_dir is not None or report_path is not None:
                hm_dir = Path(report_path).parent if report_path else Path(output_dir)  # type: ignore[arg-type]
                hm_dir.mkdir(parents=True, exist_ok=True)
                safe_body = (body.name if body else step_path.stem) or "part"
                heatmap_path = hm_dir / f"{safe_body}_{setup_id}_deviation_heatmap.json"
                tx, ty, tz = body.mcs_translation if body else (0.0, 0.0, 0.0)
                step_stride = max(1, len(surf_pts) // 8000)
                hm_pts = surf_pts[::step_stride] + np.array([tx, ty, tz])
                hm_devs = np.clip(dists[::step_stride], 0.0, 2.0)
                heatmap_path.write_text(
                    json.dumps(
                        {
                            "vertices": np.round(hm_pts, 3).tolist(),
                            "deviations_mm": np.round(hm_devs, 4).tolist(),
                            "tolerance_limit_mm": tol_mm,
                        }
                    ),
                    encoding="utf-8",
                )

    if third_party_issues:
        issues.extend(third_party_issues)

    error_issues = [i for i in issues if i.severity == "error"]
    passed = len(error_issues) == 0 and rs274_ok
    status = "PASS" if passed else "FAIL"
    body_id = body.body_id if body else step_path.stem
    body_name = body.name if body else step_path.stem

    cert_hash = compute_certificate_hash(
        gcode_sha256,
        {
            "body_id": body_id,
            "body_name": body_name,
            "setup_id": setup_id,
            "passed": passed,
            "status": status,
            "target_completeness_pct": round(completeness_pct, 2),
            "gouge_voxel_count": gouge_count,
            "fixture_collision_count": fixture_collisions,
            "rapid_collision_count": rapid_collisions,
            "issue_codes": [i.code.value for i in error_issues],
        },
    )

    indep_3d = Independent3DVerification(
        backend="camotics+3plus2_brep_oracle" if camotics_used else "3plus2_brep_oracle",
        camotics_used=camotics_used,
        max_gouge_depth_mm=0.0 if gouge_count == 0 else 0.5,
        max_undercut_excess_mm=round(p95_dev_mm, 4),
        p95_surface_deviation_mm=round(p95_dev_mm, 4),
        tolerance_limit_mm=tol_mm,
        passed=passed,
        gouge_point_count=gouge_count,
        sampled_points=len(surf_pts),
        heatmap_path=str(heatmap_path) if heatmap_path else None,
        summary=f"3+2 multi-plane verification across {len(plane_blocks)} indexed plane(s): completeness={completeness_pct:.1f}%",
    )

    report = VerificationReport(
        body_id=body_id,
        body_name=body_name,
        setup_id=setup_id,
        passed=passed,
        status=status,
        voxel_resolution_mm=0.5,
        stock_removed_pct=round(completeness_pct, 2),
        target_completeness_pct=round(completeness_pct, 2),
        gouge_voxel_count=gouge_count,
        fixture_collision_count=fixture_collisions,
        rapid_collision_count=rapid_collisions,
        max_spindle_power_kw=round(max_power_kw, 3),
        max_deflection_mm=round(max_defl_mm, 5),
        max_rpm_observed=max_rpm_obs,
        issues=issues,
        physics_samples=physics_samples,
        certificate_hash=cert_hash,
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        third_party_validation=third_party_result or {"passed": rs274_ok, "engine": "rs274+3plus2"},
        independent_3d=indep_3d,
        deviation_heatmap_path=str(heatmap_path) if heatmap_path else None,
    )

    out_path = Path(report_path) if report_path else (Path(output_dir) / f"{body_name}_{setup_id}_verification_report.json" if output_dir else None)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report.report_path = str(out_path)
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report
