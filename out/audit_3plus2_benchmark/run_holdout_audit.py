"""Independent deep audit of the 5 eval_3plus2 holdout fixtures."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_3plus2.oracle_3plus2_verify import verify_3plus2_program
from zerocam.pipeline import compile_rfq


def _extract_step_holes(step_path: Path) -> list[dict[str, Any]]:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        return []
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.2, False, 0.3, True)

    cyls: list[tuple[np.ndarray, np.ndarray, float, float, float]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(face)
        is_rev = face.Orientation() == TopAbs_REVERSED
        if surf.GetType() == GeomAbs_Cylinder and is_rev:
            u0, u1 = surf.FirstUParameter(), surf.LastUParameter()
            if math.degrees(abs(u1 - u0)) >= 40.0:
                cyl = surf.Cylinder()
                ax = cyl.Axis()
                loc_p = ax.Location()
                d = ax.Direction()
                c_orig = np.array([loc_p.X(), loc_p.Y(), loc_p.Z()], dtype=np.float64)
                c_dir = np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)
                c_dir /= max(1e-12, float(np.linalg.norm(c_dir)))

                loc = TopLoc_Location()
                tri = BRep_Tool.Triangulation_s(face, loc)
                if tri is not None and tri.NbNodes() > 0:
                    trsf = loc.Transformation()
                    pts = np.array(
                        [[tri.Node(i).Transformed(trsf).X(), tri.Node(i).Transformed(trsf).Y(), tri.Node(i).Transformed(trsf).Z()]
                         for i in range(1, tri.NbNodes() + 1)],
                        dtype=np.float64,
                    )
                    proj = (pts - c_orig) @ c_dir
                    cyls.append((c_orig, c_dir, float(cyl.Radius()), float(proj.min()), float(proj.max())))
        exp.Next()

    # Group coaxial cylinders
    groups: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float, float]]]] = []
    for c_orig, c_dir, rad, s0, s1 in cyls:
        placed = False
        for g_orig, g_dir, items in groups:
            if abs(float(np.dot(c_dir, g_dir))) >= 0.995:
                diff = c_orig - g_orig
                perp = float(np.linalg.norm(diff - np.dot(diff, g_dir) * g_dir))
                if perp <= 0.25:
                    p0 = c_orig + s0 * c_dir
                    p1 = c_orig + s1 * c_dir
                    gs0 = float(np.dot(p0 - g_orig, g_dir))
                    gs1 = float(np.dot(p1 - g_orig, g_dir))
                    items.append((rad, min(gs0, gs1), max(gs0, gs1)))
                    placed = True
                    break
        if not placed:
            groups.append((c_orig, c_dir, [(rad, s0, s1)]))

    out: list[dict[str, Any]] = []
    for g_orig, g_dir, items in groups:
        s_min = min(it[1] for it in items)
        s_max = max(it[2] for it in items)
        min_dia = round(2.0 * min(it[0] for it in items), 3)
        max_dia = round(2.0 * max(it[0] for it in items), 3)
        out.append({
            "origin": g_orig.tolist(),
            "axis": g_dir.tolist(),
            "s_min": s_min,
            "s_max": s_max,
            "min_dia_mm": min_dia,
            "max_dia_mm": max_dia,
        })
    return out


def _analyze_nc_per_plane_and_holes(nc_path: Path, step_path: Path) -> dict[str, Any]:
    lines = nc_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cur_b, cur_c = 0.0, 0.0
    twp_active = False
    cur_rot = np.eye(3, dtype=np.float64)
    lx, ly, lz = 0.0, 0.0, 50.0
    mode = "G00"
    plane_label = "P1_+Z"
    plane_cuts: dict[str, int] = {"P1_+Z": 0}
    cut_pts_global: list[np.ndarray] = []
    twp_blocks = 0
    bc_angles: list[tuple[float, float]] = [(0.0, 0.0)]

    def _rot_y(deg: float) -> np.ndarray:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    def _rot_z(deg: float) -> np.ndarray:
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    for raw in lines:
        code = re.sub(r"\(.*?\)", "", raw).split(";")[0].strip().upper()
        if not code or code == "%":
            continue
        if re.search(r"\b(G69|G255)\b", code):
            twp_active = False
            cur_rot = np.eye(3, dtype=np.float64)
            plane_label = "P1_+Z"
            continue
        if "G68.2" in code or re.search(r"\bG254\b", code):
            twp_active = True
            twp_blocks += 1
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            plane_label = f"B{cur_b:.1f}_C{cur_c:.1f}"
            plane_cuts.setdefault(plane_label, 0)
            lx, ly, lz = 0.0, 0.0, 50.0
            continue
        bm = re.search(r"\bB(-?[\d.]+)", code)
        cm = re.search(r"\bC(-?[\d.]+)", code)
        if bm or cm:
            cur_b = float(bm.group(1)) if bm else cur_b
            cur_c = float(cm.group(1)) if cm else cur_c
            bc_angles.append((cur_b, cur_c))
            continue
        if re.search(r"\b(G53|G28)\b", code):
            continue
        gm = re.findall(r"G0?[0123]", code)
        if gm:
            g = gm[-1]
            mode = f"G0{g[1]}" if len(g) == 2 else g
        xm = re.search(r"X(-?[\d.]+)", code)
        ym = re.search(r"Y(-?[\d.]+)", code)
        zm = re.search(r"Z(-?[\d.]+)", code)
        if not (xm or ym or zm):
            continue
        nx = float(xm.group(1)) if xm else lx
        ny = float(ym.group(1)) if ym else ly
        nz = float(zm.group(1)) if zm else lz
        if mode in ("G01", "G02", "G03"):
            plane_cuts[plane_label] = plane_cuts.get(plane_label, 0) + 1
            p0 = cur_rot @ np.array([lx, ly, lz])
            p1 = cur_rot @ np.array([nx, ny, nz])
            cut_pts_global.append(p0)
            cut_pts_global.append(0.5 * (p0 + p1))
            cut_pts_global.append(p1)
        lx, ly, lz = nx, ny, nz

    holes = _extract_step_holes(step_path)
    cut_arr = np.vstack(cut_pts_global) if cut_pts_global else np.zeros((0, 3), dtype=np.float64)
    holes_machined = 0
    hole_details: list[dict[str, Any]] = []
    for h in holes:
        orig = np.array(h["origin"])
        ax = np.array(h["axis"])
        rad_max = 0.5 * h["max_dia_mm"] + 0.5
        hit = False
        if len(cut_arr) > 0:
            rel = cut_arr - orig
            proj = rel @ ax
            perp = np.linalg.norm(rel - np.outer(proj, ax), axis=1)
            in_cyl = (proj >= h["s_min"] - 1.0) & (proj <= h["s_max"] + 1.0) & (perp <= rad_max)
            hit = bool(np.any(in_cyl))
        if hit:
            holes_machined += 1
        hole_details.append({"min_dia_mm": h["min_dia_mm"], "max_dia_mm": h["max_dia_mm"], "machined": hit})

    return {
        "line_count": len(lines),
        "twp_blocks": twp_blocks,
        "bc_angles": sorted({(round(b, 2), round(c, 2)) for b, c in bc_angles}),
        "plane_cuts": plane_cuts,
        "planes_with_cuts": sum(1 for v in plane_cuts.values() if v > 0),
        "total_holes_in_step": len(holes),
        "holes_machined": holes_machined,
        "hole_details": hole_details,
    }


def main() -> None:
    fix_dir = ROOT / "eval_3plus2" / "fixtures"
    out_root = ROOT / "out" / "audit_3plus2_benchmark" / "holdout"
    out_root.mkdir(parents=True, exist_ok=True)

    parts = [
        "sk08_shaft_support",
        "angled_manifold_45deg",
        "valve_block_5sided",
        "compound_bracket",
        "trapped_5axis_impeller_hub",
    ]
    results: list[dict[str, Any]] = []

    for part_id in parts:
        step_path = fix_dir / f"{part_id}.step"
        rfq_text = (fix_dir / f"{part_id}_rfq.txt").read_text(encoding="utf-8")

        if part_id == "trapped_5axis_impeller_hub":
            rfq_dir = out_root / f"{part_id}_rfq"
            rfq_dir.mkdir(parents=True, exist_ok=True)
            (rfq_dir / step_path.name).write_bytes(step_path.read_bytes())
            (rfq_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")
            t0 = time.perf_counter()
            man = compile_rfq(rfq_dir, out_root / part_id, use_drex=False, post_processor="fanuc")
            dt = round(time.perf_counter() - t0, 2)
            results.append({
                "part_id": part_id,
                "dialect": "fanuc",
                "status": man.status,
                "is_machinable": man.decisions[0].is_machinable if man.decisions else None,
                "rejection_reasons": man.decisions[0].dfm_reasons if man.decisions else [],
                "elapsed_sec": dt,
            })
            continue

        for dialect in ("fanuc", "haas"):
            rfq_dir = out_root / f"{part_id}_{dialect}_rfq"
            rfq_dir.mkdir(parents=True, exist_ok=True)
            (rfq_dir / step_path.name).write_bytes(step_path.read_bytes())
            (rfq_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")

            t0 = time.perf_counter()
            man = compile_rfq(rfq_dir, out_root / f"{part_id}_{dialect}", use_drex=False, post_processor=dialect)
            dt = round(time.perf_counter() - t0, 2)

            setup = man.cam_results[0].setups[0]
            nc_path = Path(setup.nc_path)
            ores_false = verify_3plus2_program(nc_path, step_path, tolerance_mm=0.025, require_full_part=False)
            ores_true = verify_3plus2_program(nc_path, step_path, tolerance_mm=0.025, require_full_part=True)
            deep = _analyze_nc_per_plane_and_holes(nc_path, step_path)

            ver = man.verifications[0]
            q_body = man.quote.part_quotes[0] if man.quote and man.quote.part_quotes else None

            row = {
                "part_id": part_id,
                "dialect": dialect,
                "elapsed_sec": dt,
                "status": man.status,
                "process": setup.process,
                "discovered_planes": [p.get("plane_id") for p in setup.indexed_planes],
                "zerocam_verify_passed": ver.passed,
                "zerocam_verify_issues": [i.code for i in ver.issues],
                "oracle_req_full_false": ores_false.to_dict(),
                "oracle_req_full_true": ores_true.to_dict(),
                "deep_nc_analysis": deep,
                "cycle_time_sec": round(setup.estimated_cycle_time_sec, 2),
                "unit_price_usd": round(q_body.unit_price_usd, 2) if q_body else None,
                "process_comparison": q_body.process_comparison if q_body else None,
            }
            results.append(row)
            print(
                f"{part_id} [{dialect}]: oracle(full=F)={ores_false.passed} oracle(full=T)={ores_true.passed} "
                f"comp={ores_true.completeness_pct:.1f}% p95={ores_true.p95_deviation_mm:.2f}mm "
                f"planes={len(setup.indexed_planes)} active={deep['planes_with_cuts']} "
                f"holes={deep['holes_machined']}/{deep['total_holes_in_step']} dt={dt}s"
            )

    (ROOT / "out" / "audit_3plus2_benchmark" / "holdout_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
