"""Wave-2 zero-shot benchmark on 7 brand-new unseen internet STEP models."""

from __future__ import annotations

import json
import math
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_3plus2.oracle_3plus2_verify import (
    _load_step_solid_and_points,
    _read_binary_stl_vertices,
    verify_3plus2_program,
)
from out.audit_3plus2_benchmark.run_holdout_audit import _analyze_nc_per_plane_and_holes
from zerocam.pipeline import compile_rfq


class _TimeoutErr(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _TimeoutErr("Timed out (>120s)")


def _export_single_solid_step(step_path: Path, solid_index: int, out_step: Path) -> bool:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        return False
    reader.TransferRoots()
    shape = reader.OneShape()
    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    if not solids or solid_index >= len(solids):
        return False
    writer = STEPControl_Writer()
    writer.Transfer(solids[solid_index], STEPControl_AsIs)
    status = writer.Write(str(out_step))
    return status == 1


def _inspect_step_geometry(step_path: Path) -> dict[str, Any]:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_path)) != 1:
        return {"readable": False}
    reader.TransferRoots()
    shape = reader.OneShape()

    solids = 0
    exp_s = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp_s.More():
        solids += 1
        exp_s.Next()

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box)
    xmin, ymin, zmin, xmax, ymax, zmax = (float(v) for v in box.Get())

    faces = 0
    angled_planes = 0
    exp_f = TopExp_Explorer(shape, TopAbs_FACE)
    while exp_f.More():
        faces += 1
        face = TopoDS.Face_s(exp_f.Current())
        surf = BRepAdaptor_Surface(face)
        if surf.GetType() == GeomAbs_Plane:
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = abs(float(props.Mass()))
            d = surf.Plane().Axis().Direction()
            if area >= 20.0 and max(abs(d.X()), abs(d.Y()), abs(d.Z())) < 0.995:
                angled_planes += 1
        exp_f.Next()

    from out.audit_3plus2_benchmark.run_holdout_audit import _extract_step_holes
    holes = _extract_step_holes(step_path)
    hole_dias = [h["min_dia_mm"] for h in holes]
    return {
        "readable": True,
        "solids": solids,
        "faces": faces,
        "angled_planar_faces_ge20mm2": angled_planes,
        "bbox_size_mm": [round(xmax - xmin, 2), round(ymax - ymin, 2), round(zmax - zmin, 2)],
        "holes_count": len(holes),
        "hole_min_dia_mm": min(hole_dias) if hole_dias else None,
        "hole_max_dia_mm": max(hole_dias) if hole_dias else None,
    }


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _true_camotics_completeness(nc_p: Path, step_p: Path) -> dict[str, Any]:
    """Run CAMotics with feedrates preserved and proper per-block rotation."""
    _, surf_pts, bounds = _load_step_solid_and_points(step_p)
    xmin, ymin, zmin, xmax, ymax, zmax = bounds
    lines = nc_p.read_text(encoding="utf-8", errors="replace").splitlines()

    tools: dict[str, dict[str, Any]] = {}
    for ln in lines:
        m = re.search(r"\(TOOL:\s*T(\d+)\s+D([\d.]+)(?:.*?FLUTE_LENGTH=([\d.]+))?", ln, re.I)
        if m:
            tools[m.group(1)] = {
                "units": "metric",
                "shape": "cylindrical",
                "length": float(m.group(3)) if m.group(3) else 30.0,
                "diameter": float(m.group(2)),
            }
    if not tools:
        tools["1"] = {"units": "metric", "shape": "cylindrical", "length": 30.0, "diameter": 8.0}

    cur_b = cur_c = 0.0
    cur_rot = np.eye(3)
    lx = ly = 0.0
    lz = 50.0
    mode = "G00"
    cur_tool = int(sorted(tools.keys())[0])
    cur_feed = 500.0
    blocks: list[tuple[np.ndarray, list[str]]] = []
    cur_lines = [f"T{cur_tool} M06 S10000 M03"]
    has_cut = False

    for raw in lines:
        code = re.sub(r"\(.*?\)", "", raw).split(";")[0].strip().upper()
        if not code or code == "%":
            continue
        fm = re.search(r"\bF([\d.]+)", code)
        if fm:
            cur_feed = float(fm.group(1))
        if re.search(r"\b(G69|G255)\b", code):
            if has_cut and cur_lines:
                blocks.append((cur_rot.copy(), list(cur_lines)))
            cur_lines = [f"T{cur_tool} M06 S10000 M03"]
            has_cut = False
            cur_rot = np.eye(3)
            continue
        if "G68.2" in code or re.search(r"\bG254\b", code):
            if has_cut and cur_lines:
                blocks.append((cur_rot.copy(), list(cur_lines)))
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            cur_lines = [f"T{cur_tool} M06 S10000 M03"]
            has_cut = False
            lx, ly, lz = 0.0, 0.0, 50.0
            continue
        bm = re.search(r"\bB(-?[\d.]+)", code)
        cm = re.search(r"\bC(-?[\d.]+)", code)
        if bm or cm:
            if has_cut and cur_lines:
                blocks.append((cur_rot.copy(), list(cur_lines)))
            cur_lines = [f"T{cur_tool} M06 S10000 M03"]
            has_cut = False
            cur_b = float(bm.group(1)) if bm else cur_b
            cur_c = float(cm.group(1)) if cm else cur_c
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            continue
        tm = re.search(r"\bT(\d+)\b", code)
        if tm and "M06" in code:
            cur_tool = int(tm.group(1))
            cur_lines.append(f"T{cur_tool} M06 S10000 M03")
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
            has_cut = True
            cur_lines.append(f"{mode} X{nx:.4f} Y{ny:.4f} Z{nz:.4f} F{cur_feed:.1f}")
        else:
            cur_lines.append(f"{mode} X{nx:.4f} Y{ny:.4f} Z{nz:.4f}")
        lx, ly, lz = nx, ny, nz
    if has_cut and cur_lines:
        blocks.append((cur_rot.copy(), list(cur_lines)))

    if not blocks:
        return {"planes_sim": 0, "comp_1mm_pct": 0.0, "p95_mm": None}

    corners = np.array([[x, y, z] for x in (xmin - 2, xmax + 2) for y in (ymin - 2, ymax + 2) for z in (zmin - 4, zmax + 1)])
    all_gverts = []
    with tempfile.TemporaryDirectory(prefix="w2_cam_") as tmp:
        tp = Path(tmp)
        for i, (rot, blines) in enumerate(blocks):
            lc = corners @ rot
            lmin, lmax = lc.min(axis=0), lc.max(axis=0)
            ncf = tp / f"p{i}.nc"
            ncf.write_text("G90 G21 G17\n" + "\n".join(blines) + "\nM30\n", encoding="utf-8")
            cfg = {
                "units": "metric",
                "resolution-mode": "medium",
                "resolution": 0.6,
                "tools": tools,
                "workpiece": {"automatic": False, "margin": 0, "bounds": {"min": lmin.tolist(), "max": lmax.tolist()}},
                "files": [ncf.name],
            }
            pf = tp / f"p{i}.camotics"
            sf = tp / f"p{i}.stl"
            pf.write_text(json.dumps(cfg), encoding="utf-8")
            proc = subprocess.run(["camsim", "--binary", str(pf), str(sf)], capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and sf.exists():
                verts = _read_binary_stl_vertices(sf)
                if len(verts):
                    all_gverts.append(verts @ rot.T)
    if not all_gverts:
        return {"planes_sim": 0, "comp_1mm_pct": 0.0, "p95_mm": None}
    merged = np.vstack(all_gverts)
    d, _ = cKDTree(merged).query(surf_pts)
    return {
        "planes_sim": len(all_gverts),
        "comp_1mm_pct": round(float(np.mean(d <= 1.0) * 100.0), 1),
        "p95_mm": round(float(np.percentile(d, 95)), 2),
    }


SOURCES = {
    "freecad_gantry_plate_20mm.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Gantry_plate/Gantry_plate_20mm_v_slot.step",
    "freecad_kp08_pillow_block.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/KP08/KP08.step",
    "freecad_kfl08_flange_block.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/KFL08/KFL08.step",
    "freecad_t_joining_plate.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/Joining_plate/T_shaped_5_holes-Plate.step",
    "stepcode_io1_cm.stp": "https://raw.githubusercontent.com/stepcode/stepcode/develop/data/ap214e3/io1-cm-214.stp",
    "stepcode_sg1_c5.stp": "https://raw.githubusercontent.com/stepcode/stepcode/develop/data/ap214e3/sg1-c5-214.stp",
    "occt_linkrods.step": "https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/data/step/linkrods.step",
}


def _run_one(step_path: Path, rfq_text: str, out_dir: Path, dialect: str, run_oracle: bool, solids_count: int) -> dict[str, Any]:
    rfq_dir = out_dir.parent / f"{out_dir.name}_rfq"
    rfq_dir.mkdir(parents=True, exist_ok=True)
    (rfq_dir / step_path.name).write_bytes(step_path.read_bytes())
    (rfq_dir / "rfq.txt").write_text(rfq_text, encoding="utf-8")

    signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(120)
    t0 = time.perf_counter()
    try:
        man = compile_rfq(rfq_dir, out_dir, use_drex=False, post_processor=dialect)
        dt = round(time.perf_counter() - t0, 2)
        signal.alarm(0)
    except Exception as exc:
        signal.alarm(0)
        return {"crashed": True, "error": f"{type(exc).__name__}: {exc}", "elapsed_sec": round(time.perf_counter() - t0, 2)}

    # Find first machinable 3+2 setup (or first setup)
    cam_res = next((c for c in man.cam_results if c.setups), None)
    setup = cam_res.setups[0] if cam_res else None
    body_id = cam_res.body_id if cam_res else (man.decisions[0].body_id if man.decisions else None)
    body_policy = next((d for d in man.decisions if d.body_id == body_id), man.decisions[0] if man.decisions else None)
    ver = next((v for v in man.verifications if v.body_id == body_id), man.verifications[0] if man.verifications else None)
    solid_idx = 0
    if man.assembly and body_id:
        bobj = next((b for b in man.assembly.bodies if b.body_id == body_id), None)
        if bobj:
            solid_idx = bobj.solid_index

    res: dict[str, Any] = {
        "crashed": False,
        "elapsed_sec": dt,
        "status": man.status,
        "bodies_count": len(man.assembly.bodies) if man.assembly else 0,
        "solid_index_evaluated": solid_idx,
        "is_machinable": body_policy.is_machinable if body_policy else None,
        "policy_process": body_policy.process if body_policy else None,
        "dfm_reasons": body_policy.dfm_reasons if body_policy else [],
        "setup_process": setup.process if setup else None,
        "discovered_planes": [p.get("plane_id") for p in setup.indexed_planes] if setup else [],
        "zerocam_verify_passed": ver.passed if ver else None,
        "zerocam_verify_issues": [i.code for i in ver.issues] if ver else [],
        "nc_path": setup.nc_path if setup else None,
    }

    if run_oracle and setup is not None and setup.process == "3plus2_indexed_5axis" and Path(setup.nc_path).is_file():
        nc_path = Path(setup.nc_path)
        eval_step = step_path
        tmp_dir = None
        if solids_count > 1:
            tmp_dir = tempfile.TemporaryDirectory(prefix="w2_solid_")
            cand = Path(tmp_dir.name) / f"solid_{solid_idx}.step"
            if _export_single_solid_step(step_path, solid_idx, cand):
                eval_step = cand
        try:
            signal.alarm(120)
            ores_f = verify_3plus2_program(nc_path, eval_step, tolerance_mm=0.05, require_full_part=False)
            deep = _analyze_nc_per_plane_and_holes(nc_path, eval_step)
            true_cam = _true_camotics_completeness(nc_path, eval_step)
            signal.alarm(0)
            res["oracle_req_full_false"] = ores_f.to_dict()
            res["deep_nc_analysis"] = deep
            res["true_camotics"] = true_cam
        except Exception as exc:
            signal.alarm(0)
            res["oracle_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if tmp_dir is not None:
                tmp_dir.cleanup()
    return res


def main() -> None:
    steps_dir = ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps_wave2"
    out_root = ROOT / "out" / "audit_3plus2_benchmark" / "internet_wave2"
    out_root.mkdir(parents=True, exist_ok=True)

    rfq_auto = "Material: 6061-T6 aluminum. Quantity: 10. Tolerance: +/- 0.05 mm."
    rfq_3plus2 = "Material: 6061-T6 aluminum. Quantity: 10. Process: 3+2 indexed 5-axis single clamping. Tolerance: +/- 0.05 mm."

    report: list[dict[str, Any]] = []
    for fname, url in SOURCES.items():
        step_path = steps_dir / fname
        part_id = step_path.stem
        geom = _inspect_step_geometry(step_path)
        solids_n = geom.get("solids", 1)
        print(f"\n=== {part_id} (solids={solids_n}, size={geom.get('bbox_size_mm')}, holes={geom.get('holes_count')}, angled={geom.get('angled_planar_faces_ge20mm2')}) ===", flush=True)

        mode_a = _run_one(step_path, rfq_auto, out_root / f"{part_id}_auto", "fanuc", run_oracle=False, solids_count=solids_n)
        print(f"  Mode A (auto): status={mode_a.get('status')} pol={mode_a.get('policy_process')} zc_ver={mode_a.get('zerocam_verify_passed')} dt={mode_a.get('elapsed_sec')}s", flush=True)

        mode_b_fanuc = _run_one(step_path, rfq_3plus2, out_root / f"{part_id}_fanuc", "fanuc", run_oracle=True, solids_count=solids_n)
        of_f = mode_b_fanuc.get("oracle_req_full_false", {})
        dp_f = mode_b_fanuc.get("deep_nc_analysis", {})
        tc_f = mode_b_fanuc.get("true_camotics", {})
        print(
            f"  Mode B (fanuc): crashed={mode_b_fanuc.get('crashed')} pol={mode_b_fanuc.get('policy_process')} "
            f"zc_ver={mode_b_fanuc.get('zerocam_verify_passed')} oracle(F)={of_f.get('passed')} "
            f"true_comp={tc_f.get('comp_1mm_pct')}% p95={tc_f.get('p95_mm')}mm "
            f"planes={len(mode_b_fanuc.get('discovered_planes', []))}/{dp_f.get('planes_with_cuts')} "
            f"holes={dp_f.get('holes_machined')}/{dp_f.get('total_holes_in_step')} "
            f"issues={[i.get('code') for i in of_f.get('issues', [])][:4]} dt={mode_b_fanuc.get('elapsed_sec')}s",
            flush=True,
        )

        mode_b_haas = _run_one(step_path, rfq_3plus2, out_root / f"{part_id}_haas", "haas", run_oracle=True, solids_count=solids_n)
        of_h = mode_b_haas.get("oracle_req_full_false", {})
        print(
            f"  Mode B (haas):  crashed={mode_b_haas.get('crashed')} zc_ver={mode_b_haas.get('zerocam_verify_passed')} "
            f"oracle(F)={of_h.get('passed')} issues={[i.get('code') for i in of_h.get('issues', [])][:4]} dt={mode_b_haas.get('elapsed_sec')}s",
            flush=True,
        )

        report.append({
            "part_id": part_id,
            "filename": fname,
            "source_url": url,
            "geometry": geom,
            "mode_a_auto": mode_a,
            "mode_b_fanuc": mode_b_fanuc,
            "mode_b_haas": mode_b_haas,
        })

    (ROOT / "out" / "audit_3plus2_benchmark" / "wave2_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
