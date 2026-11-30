"""Zero-shot internet STEP benchmark for Zero-CAM 3+2 Indexed 5-Axis."""

from __future__ import annotations

import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.GeomAbs import GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_3plus2.oracle_3plus2_verify import verify_3plus2_program
from out.audit_3plus2_benchmark.run_holdout_audit import (
    _analyze_nc_per_plane_and_holes,
    _extract_step_holes,
)
from zerocam.pipeline import compile_rfq


class _TimeoutErr(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise _TimeoutErr("Timed out (>120s)")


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
            nz = abs(float(d.Z()))
            nx = abs(float(d.X()))
            ny = abs(float(d.Y()))
            if area >= 20.0 and max(nx, ny, nz) < 0.995:
                angled_planes += 1
        exp_f.Next()

    holes = _extract_step_holes(step_path)
    hole_dias = [h["min_dia_mm"] for h in holes]
    return {
        "readable": True,
        "solids": solids,
        "faces": faces,
        "angled_planar_faces_ge20mm2": angled_planes,
        "bbox": {
            "x": [round(xmin, 2), round(xmax, 2)],
            "y": [round(ymin, 2), round(ymax, 2)],
            "z": [round(zmin, 2), round(zmax, 2)],
            "size_mm": [round(xmax - xmin, 2), round(ymax - ymin, 2), round(zmax - zmin, 2)],
        },
        "holes_count": len(holes),
        "hole_min_dia_mm": min(hole_dias) if hole_dias else None,
        "hole_max_dia_mm": max(hole_dias) if hole_dias else None,
    }


SOURCES = {
    "mikedh_featuretype.step": "https://raw.githubusercontent.com/mikedh/trimesh/main/models/featuretype.STEP",
    "pythonocc_face_recognition.stp": "https://raw.githubusercontent.com/tpaviot/pythonocc-demos/master/assets/models/face_recognition_sample_part.stp",
    "freecad_sc8uu_bearing_block.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/SC8UU/SC8UU.step",
    "freecad_shf08_flange_support.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Mountings/SHF08/SHF08.step",
    "freecad_hirth_joint.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Coupling/Hirth-joint/Hirth-joint-sample_D20x8_T16x60.step",
    "mikedh_base_interface.step": "https://raw.githubusercontent.com/mikedh/trimesh/main/models/BREP/base_interface_AP214.STEP",
    "stepcode_dm1_id.stp": "https://raw.githubusercontent.com/stepcode/stepcode/develop/data/ap214e3/dm1-id-214.stp",
    "freecad_gt2_pulley_20t.step": "https://raw.githubusercontent.com/FreeCAD/FreeCAD-library/master/Mechanical%20Parts/Pulleys/GT2_20T_Smooth_5mm_Bore.step",
}


def _run_one(step_path: Path, rfq_text: str, out_dir: Path, dialect: str, run_oracle: bool) -> dict[str, Any]:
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
        return {
            "crashed": True,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    body_policy = man.decisions[0] if man.decisions else None
    setup = man.cam_results[0].setups[0] if (man.cam_results and man.cam_results[0].setups) else None
    ver = man.verifications[0] if man.verifications else None
    q_body = man.quote.part_quotes[0] if (man.quote and man.quote.part_quotes) else None

    res: dict[str, Any] = {
        "crashed": False,
        "elapsed_sec": dt,
        "status": man.status,
        "bodies_count": len(man.assembly.bodies) if man.assembly else 0,
        "is_machinable": body_policy.is_machinable if body_policy else None,
        "policy_process": body_policy.process if body_policy else None,
        "rejection_reasons": body_policy.dfm_reasons if body_policy else [],
        "setup_process": setup.process if setup else None,
        "discovered_planes": [p.get("plane_id") for p in setup.indexed_planes] if setup else [],
        "zerocam_verify_passed": ver.passed if ver else None,
        "zerocam_verify_issues": [i.code for i in ver.issues] if ver else [],
        "cycle_time_sec": round(setup.estimated_cycle_time_sec, 2) if setup else None,
        "unit_price_usd": round(q_body.unit_price_usd, 2) if q_body else None,
        "process_comparison": q_body.process_comparison if q_body else None,
    }

    if run_oracle and setup is not None and setup.process == "3plus2_indexed_5axis" and Path(setup.nc_path).is_file():
        nc_path = Path(setup.nc_path)
        signal.alarm(120)
        try:
            ores_f = verify_3plus2_program(nc_path, step_path, tolerance_mm=0.05, require_full_part=False)
            ores_t = verify_3plus2_program(nc_path, step_path, tolerance_mm=0.05, require_full_part=True)
            deep = _analyze_nc_per_plane_and_holes(nc_path, step_path)
            signal.alarm(0)
            res["oracle_req_full_false"] = ores_f.to_dict()
            res["oracle_req_full_true"] = ores_t.to_dict()
            res["deep_nc_analysis"] = deep
        except Exception as exc:
            signal.alarm(0)
            res["oracle_error"] = f"{type(exc).__name__}: {exc}"
    return res


def main() -> None:
    steps_dir = ROOT / "out" / "audit_3plus2_benchmark" / "internet_steps"
    out_root = ROOT / "out" / "audit_3plus2_benchmark" / "internet"
    out_root.mkdir(parents=True, exist_ok=True)

    rfq_auto = "Material: 6061-T6 aluminum. Quantity: 10. Tolerance: +/- 0.05 mm."
    rfq_3plus2 = "Material: 6061-T6 aluminum. Quantity: 10. Process: 3+2 indexed 5-axis single clamping. Tolerance: +/- 0.05 mm."

    report: list[dict[str, Any]] = []
    for fname, url in SOURCES.items():
        step_path = steps_dir / fname
        part_id = step_path.stem
        geom = _inspect_step_geometry(step_path)
        print(f"\n=== {part_id} (solids={geom.get('solids')}, size={geom.get('bbox', {}).get('size_mm')}, holes={geom.get('holes_count')}, angled={geom.get('angled_planar_faces_ge20mm2')}) ===")

        mode_a = _run_one(step_path, rfq_auto, out_root / f"{part_id}_auto", "fanuc", run_oracle=False)
        print(f"  Mode A (auto): status={mode_a.get('status')} process={mode_a.get('policy_process')} verify={mode_a.get('zerocam_verify_passed')}")

        mode_b_fanuc = _run_one(step_path, rfq_3plus2, out_root / f"{part_id}_fanuc", "fanuc", run_oracle=True)
        of_f = mode_b_fanuc.get("oracle_req_full_false", {})
        ot_f = mode_b_fanuc.get("oracle_req_full_true", {})
        dp_f = mode_b_fanuc.get("deep_nc_analysis", {})
        print(
            f"  Mode B (fanuc): crashed={mode_b_fanuc.get('crashed')} status={mode_b_fanuc.get('status')} "
            f"zc_ver={mode_b_fanuc.get('zerocam_verify_passed')} "
            f"oracle(F)={of_f.get('passed')} oracle(T)={ot_f.get('passed')} "
            f"comp={ot_f.get('completeness_pct')}% p95={ot_f.get('p95_deviation_mm')}mm "
            f"planes={len(mode_b_fanuc.get('discovered_planes', []))} active={dp_f.get('planes_with_cuts')} "
            f"holes={dp_f.get('holes_machined')}/{dp_f.get('total_holes_in_step')} issues={[i.get('code') for i in of_f.get('issues', [])]}"
        )

        mode_b_haas = _run_one(step_path, rfq_3plus2, out_root / f"{part_id}_haas", "haas", run_oracle=True)
        of_h = mode_b_haas.get("oracle_req_full_false", {})
        print(
            f"  Mode B (haas):  crashed={mode_b_haas.get('crashed')} status={mode_b_haas.get('status')} "
            f"zc_ver={mode_b_haas.get('zerocam_verify_passed')} oracle(F)={of_h.get('passed')} "
            f"issues={[i.get('code') for i in of_h.get('issues', [])]}"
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

    (ROOT / "out" / "audit_3plus2_benchmark" / "internet_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
