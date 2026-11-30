"""Independent 3+2 Indexed 5-Axis Verification Oracle.

STRICT ISOLATION: Zero imports from `zerocam/`. Uses only stdlib, numpy, scipy,
OCP (OpenCASCADE), and external binaries `rs274` (LinuxCNC) + `camsim` (CAMotics).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopAbs import TopAbs_FACE
from scipy.spatial import cKDTree


@dataclass
class ToolDef:
    tool_num: int
    diameter_mm: float = 8.0
    stickout_mm: float = 35.0
    flute_length_mm: float = 22.0


@dataclass
class OracleIssue:
    code: str
    line_no: int
    message: str


@dataclass
class OracleResult:
    passed: bool
    issues: list[OracleIssue] = field(default_factory=list)
    rs274_ok: bool = False
    camotics_planes_run: int = 0
    max_gouge_mm: float = 0.0
    p95_deviation_mm: float = 0.0
    completeness_pct: float = 0.0
    cutting_move_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": [{"code": i.code, "line": i.line_no, "message": i.message} for i in self.issues],
            "rs274_ok": self.rs274_ok,
            "camotics_planes_run": self.camotics_planes_run,
            "max_gouge_mm": round(self.max_gouge_mm, 4),
            "p95_deviation_mm": round(self.p95_deviation_mm, 4),
            "completeness_pct": round(self.completeness_pct, 2),
            "cutting_move_count": self.cutting_move_count,
        }


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _load_step_solid_and_points(step_path: Path, deflection: float = 0.15) -> tuple[Any, np.ndarray, tuple[float, ...]]:
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != 1:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    bounds = box.Get()  # xmin, ymin, zmin, xmax, ymax, zmax

    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, True)
    pts: list[list[float]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            nb_tris = tri.NbTriangles()
            for idx in range(1, nb_tris + 1):
                t = tri.Triangle(idx)
                n1, n2, n3 = t.Get()
                p1 = tri.Node(n1).Transformed(trsf)
                p2 = tri.Node(n2).Transformed(trsf)
                p3 = tri.Node(n3).Transformed(trsf)
                pts.append([p1.X(), p1.Y(), p1.Z()])
                pts.append([p2.X(), p2.Y(), p2.Z()])
                pts.append([p3.X(), p3.Y(), p3.Z()])
                pts.append([(p1.X() + p2.X() + p3.X()) / 3.0, (p1.Y() + p2.Y() + p3.Y()) / 3.0, (p1.Z() + p2.Z() + p3.Z()) / 3.0])
        exp.Next()

    arr = np.unique(np.asarray(pts, dtype=np.float64), axis=0)
    return shape, arr, bounds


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


def _run_rs274_check(nc_lines: list[str], tools: dict[int, ToolDef]) -> tuple[bool, str]:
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
        # Strip controller-specific TWP / rotary / brake words into comments so rs274 validates RS-274 syntax & modals
        upper = s.upper()
        if re.search(r"\b(G68\.2|G53\.1|G69|G254|G255|M10|M11)\b", upper):
            cleaned.append(f"(TWP_CTRL: {s})")
            continue
        # Strip B/C rotary axis words if on a positioning line
        s_no_bc = re.sub(r"\b[BC]-?[\d.]+\b", "", s, flags=re.IGNORECASE).strip()
        if not s_no_bc or re.fullmatch(r"G0?0", s_no_bc.upper()):
            cleaned.append(f"(INDEX_ROTARY: {s})")
            continue
        cleaned.append(s_no_bc)

    with tempfile.TemporaryDirectory(prefix="rs274_chk_") as tmp:
        tmp_p = Path(tmp)
        ngc = tmp_p / "prog.ngc"
        tbl = tmp_p / "tool.tbl"
        out_canon = tmp_p / "canon.out"
        ngc.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        tbl_lines = [
            f"T{tn} P{tn} Z0.0 D{td.diameter_mm:.4f} ;"
            for tn, td in sorted(tools.items())
        ]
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


def verify_3plus2_program(
    nc_path: Path,
    step_path: Path,
    tolerance_mm: float = 0.025,
    require_full_part: bool = False,
) -> OracleResult:
    nc_text = nc_path.read_text(encoding="utf-8", errors="replace")
    lines = nc_text.splitlines()

    shape, surf_pts, bounds = _load_step_solid_and_points(step_path)
    xmin, ymin, zmin, xmax, ymax, zmax = bounds
    surf_tree = cKDTree(surf_pts)
    classifier = BRepClass3d_SolidClassifier(shape)

    issues: list[OracleIssue] = []

    # Parse tools
    tools: dict[int, ToolDef] = {1: ToolDef(1)}
    for line in lines:
        m = re.search(r"\(TOOL:\s*T(\d+)\s+D([\d.]+)(?:.*?STICKOUT=([\d.]+))?(?:.*?FLUTE_LENGTH=([\d.]+))?", line, re.IGNORECASE)
        if m:
            tn = int(m.group(1))
            tools[tn] = ToolDef(
                tool_num=tn,
                diameter_mm=float(m.group(2)),
                stickout_mm=float(m.group(3)) if m.group(3) else 35.0,
                flute_length_mm=float(m.group(4)) if m.group(4) else 22.0,
            )

    # Gate 1: LinuxCNC rs274 syntax check
    rs274_ok, rs274_msg = _run_rs274_check(lines, tools)
    if not rs274_ok:
        issues.append(OracleIssue("RS274_SYNTAX_ERROR", 1, f"LinuxCNC rs274 rejected G-code: {rs274_msg}"))

    # Parse 3+2 kinematics & motion
    twp_active = False
    cur_origin = np.zeros(3, dtype=np.float64)
    cur_rot = np.eye(3, dtype=np.float64)
    cur_b = 0.0
    cur_c = 0.0
    cur_tool = tools[sorted(tools.keys())[0]]

    lx, ly, lz = 0.0, 0.0, 50.0
    retracted_z = True
    motion_mode = "G00"
    abs_mode = True
    cutting_moves = 0

    # Store plane blocks for CAMotics Gate 2: (origin, rot, list_of_local_nc_lines)
    plane_blocks: list[dict[str, Any]] = []
    cur_block_lines: list[str] = []
    cur_block_has_cut = False

    def _flush_block() -> None:
        nonlocal cur_block_lines, cur_block_has_cut
        if cur_block_has_cut and cur_block_lines:
            plane_blocks.append({
                "origin": cur_origin.copy(),
                "rot": cur_rot.copy(),
                "lines": list(cur_block_lines),
            })
        cur_block_lines = []
        cur_block_has_cut = False

    for ln, raw in enumerate(lines, start=1):
        code = re.sub(r"\(.*?\)", "", raw).split(";")[0].strip()
        if not code or code == "%":
            continue
        upper = code.upper()

        if "G91" in upper:
            abs_mode = False
        if "G90" in upper:
            abs_mode = True

        # Tool change
        tm = re.search(r"\bT(\d+)\b", upper)
        if tm and "M06" in upper or re.search(r"\bM0?6\b", upper) and tm:
            if twp_active:
                issues.append(OracleIssue("TWP_NOT_CANCELLED", ln, "Tool change issued while Tilted Work Plane (G68.2/G254) is active"))
            tn = int(tm.group(1))
            cur_tool = tools.get(tn, ToolDef(tn))
            cur_block_lines.append(f"T{tn} M06")
            continue

        # TWP Cancel
        if re.search(r"\b(G69|G255)\b", upper):
            _flush_block()
            twp_active = False
            cur_origin = np.zeros(3, dtype=np.float64)
            cur_rot = np.eye(3, dtype=np.float64)
            continue

        # Fanuc G68.2
        if "G68.2" in upper:
            if twp_active:
                issues.append(OracleIssue("TWP_NOT_CANCELLED", ln, "Nested/repeated G68.2 without G69 cancel"))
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

        # Haas G254
        if re.search(r"\bG254\b", upper):
            if twp_active:
                issues.append(OracleIssue("TWP_NOT_CANCELLED", ln, "Repeated G254 without G255 cancel"))
            _flush_block()
            twp_active = True
            cur_origin = np.zeros(3, dtype=np.float64)
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            lx, ly, lz = 0.0, 0.0, 50.0
            continue

        if "G53.1" in upper or re.search(r"\bM1[01]\b", upper):
            continue

        # Retract check (G53 Z0 or G28 Z0)
        if re.search(r"\b(G53|G28)\b", upper) and "Z" in upper:
            retracted_z = True
            lz = zmax + 60.0
            continue

        # Rotary axis move (B / C)
        bm = re.search(r"\bB(-?[\d.]+)", upper)
        cm = re.search(r"\bC(-?[\d.]+)", upper)
        if bm or cm:
            nb = float(bm.group(1)) if bm else cur_b
            nc = float(cm.group(1)) if cm else cur_c
            if twp_active:
                issues.append(OracleIssue("TWP_NOT_CANCELLED", ln, "Rotary index commanded while TWP is still active"))
            if nb < -35.0 - 1e-6 or nb > 120.0 + 1e-6:
                issues.append(OracleIssue("ROTARY_LIMIT_EXCEEDED", ln, f"B={nb:.2f} deg outside Haas UMC-750 limits [-35, +120]"))
            if (abs(nb - cur_b) > 1e-3 or abs(nc - cur_c) > 1e-3) and not retracted_z:
                issues.append(OracleIssue("UNSAFE_ROTARY_INDEX", ln, f"Rotary index to B={nb:.1f} C={nc:.1f} without G53/G28 Z-retract (last Z={lz:.1f})"))
            cur_b, cur_c = nb, nc
            if not twp_active:
                cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            continue

        # Motion mode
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

        # Record local motion for CAMotics
        cur_block_lines.append(f"{motion_mode} X{nx:.4f} Y{ny:.4f} Z{nz:.4f}" + (f" T{cur_tool.tool_num}" if False else ""))

        # Gate 3: Global 3D collision & gouge sampling
        p0_local = np.array([lx, ly, lz], dtype=np.float64)
        p1_local = np.array([nx, ny, nz], dtype=np.float64)
        p0_glob = cur_origin + cur_rot @ p0_local
        p1_glob = cur_origin + cur_rot @ p1_local
        u_tool = cur_rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

        seg_len = float(np.linalg.norm(p1_glob - p0_glob))
        n_steps = max(2, min(25, int(math.ceil(seg_len / 1.5)) + 1))
        tool_r = cur_tool.diameter_mm * 0.5
        collet_start = cur_tool.stickout_mm
        holder_start = cur_tool.stickout_mm + 35.0

        for s_idx in range(n_steps):
            t = s_idx / (n_steps - 1)
            tip = p0_glob * (1.0 - t) + p1_glob * t
            tip_local = p0_local * (1.0 - t) + p1_local * t

            # 1) 5-axis vise / trunnion platter collision (below global part zmin - 2.0 mm)
            if tip[2] < zmin - 2.0:
                issues.append(OracleIssue("FIXTURE_COLLISION", ln, f"Tool tip Z={tip[2]:.2f}mm penetrates 5-axis vise/trunnion keepout (< {zmin - 2.0:.1f}mm)"))
                break

            # 2) Rapid collision through solid stock (G00 plunging or moving sideways below local Z=-0.5; allow pure vertical Z+ retract)
            is_vert_retract = (p1_local[2] > p0_local[2]) and (math.hypot(p1_local[0] - p0_local[0], p1_local[1] - p0_local[1]) < 0.05)
            if motion_mode == "G00" and not is_vert_retract and tip_local[2] < -0.5:
                if (xmin - 1.0 <= tip[0] <= xmax + 1.0) and (ymin - 1.0 <= tip[1] <= ymax + 1.0) and (zmin - 1.0 <= tip[2] <= zmax + 1.0):
                    issues.append(OracleIssue("RAPID_COLLISION", ln, f"G00 rapid move at local Z={tip_local[2]:.2f}mm (global {tip.round(1).tolist()}) crashes stock"))
                    break

            # 3) Part gouge check: sample flute interior along centerline (tip + 0.5mm .. flute_length)
            if is_cut:
                for h in (0.5, min(cur_tool.flute_length_mm * 0.5, 4.0)):
                    chk = tip + u_tool * h
                    classifier.Perform(gp_Pnt(float(chk[0]), float(chk[1]), float(chk[2])), 1e-4)
                    if classifier.State() == TopAbs_IN:
                        dist, _ = surf_tree.query(chk)
                        if dist > tolerance_mm + 0.15:
                            issues.append(OracleIssue("PART_GOUGE", ln, f"Cutter centerline inside STEP solid by {dist:.3f}mm (> tol {tolerance_mm}mm) at {chk.round(2).tolist()}"))
                            break

                # 4) Holder / ER32 collet collision against STEP surface
                holder_hit = False
                for h_off, h_rad in ((collet_start + 5.0, 16.0), (collet_start + 20.0, 16.0), (holder_start + 10.0, 31.5)):
                    h_pt = tip + u_tool * h_off
                    dist, _ = surf_tree.query(h_pt)
                    if dist < h_rad - 0.5:
                        issues.append(OracleIssue("HOLDER_COLLISION", ln, f"Toolholder/collet (R={h_rad}mm, stickout={cur_tool.stickout_mm}mm) collides with part (dist={dist:.2f}mm)"))
                        holder_hit = True
                        break
                if holder_hit:
                    break

        lx, ly, lz = nx, ny, nz

    _flush_block()

    if cutting_moves == 0:
        issues.append(OracleIssue("EMPTY_PROGRAM", 1, "Program contains 0 cutting moves"))

    # Gate 2: Independent CAMotics multi-plane simulation
    camsim_bin = shutil.which("camsim")
    camotics_planes_run = 0
    max_gouge_mm = 0.0
    p95_dev_mm = 0.0
    completeness_pct = 0.0

    if camsim_bin and plane_blocks and not any(i.code in ("EMPTY_PROGRAM",) for i in issues):
        global_cut_pts: list[np.ndarray] = []
        with tempfile.TemporaryDirectory(prefix="oracle_cam_") as tmp:
            tmp_p = Path(tmp)
            # Compute global stock corners to transform into each local plane
            corners = np.array([
                [x, y, z]
                for x in (xmin - 2.0, xmax + 2.0)
                for y in (ymin - 2.0, ymax + 2.0)
                for z in (zmin - 4.0, zmax + 1.0)
            ], dtype=np.float64)

            for b_idx, blk in enumerate(plane_blocks):
                origin = blk["origin"]
                rot = blk["rot"]
                local_corners = (corners - origin) @ rot  # rot.T @ (c - origin)
                lmin = local_corners.min(axis=0)
                lmax = local_corners.max(axis=0)

                nc_file = tmp_p / f"plane_{b_idx}.nc"
                nc_file.write_text("G90 G21 G17\n" + "\n".join(blk["lines"]) + "\nM30\n", encoding="utf-8")

                proj_file = tmp_p / f"plane_{b_idx}.camotics"
                stl_file = tmp_p / f"plane_{b_idx}.stl"
                cam_tools = {
                    str(tn): {
                        "units": "metric",
                        "shape": "cylindrical",
                        "length": td.flute_length_mm,
                        "diameter": td.diameter_mm,
                    }
                    for tn, td in tools.items()
                }
                proj_cfg = {
                    "units": "metric",
                    "resolution-mode": "medium",
                    "resolution": 0.6,
                    "tools": cam_tools,
                    "workpiece": {
                        "automatic": False,
                        "margin": 0,
                        "bounds": {"min": lmin.tolist(), "max": lmax.tolist()},
                    },
                    "files": [nc_file.name],
                }
                proj_file.write_text(json.dumps(proj_cfg), encoding="utf-8")
                proc = subprocess.run(
                    [camsim_bin, "--binary", str(proj_file), str(stl_file)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if proc.returncode == 0 and stl_file.exists():
                    camotics_planes_run += 1
                    verts = _read_binary_stl_vertices(stl_file)
                    if len(verts) > 0:
                        g_verts = origin + verts @ rot.T
                        global_cut_pts.append(g_verts)

        if global_cut_pts:
            all_cut = np.vstack(global_cut_pts)
            cut_tree = cKDTree(all_cut)
            dists, _ = cut_tree.query(surf_pts)
            p95_dev_mm = float(np.percentile(dists, 95))
            completeness_pct = float(np.mean(dists <= max(1.0, tolerance_mm * 10.0)) * 100.0)
            if require_full_part and completeness_pct < 98.0:
                issues.append(OracleIssue("INCOMPLETE_CUT", 1, f"CAMotics cut completeness {completeness_pct:.1f}% < 98.0%"))

    passed = len(issues) == 0 and rs274_ok and (camotics_planes_run > 0 if plane_blocks else False)
    return OracleResult(
        passed=passed,
        issues=issues,
        rs274_ok=rs274_ok,
        camotics_planes_run=camotics_planes_run,
        max_gouge_mm=max_gouge_mm,
        p95_deviation_mm=p95_dev_mm,
        completeness_pct=completeness_pct,
        cutting_move_count=cutting_moves,
    )
