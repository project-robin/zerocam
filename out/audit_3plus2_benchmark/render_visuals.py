"""Render 3D STEP-vs-toolpath coverage plots for holdout and internet parts."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_3plus2.oracle_3plus2_verify import _load_step_solid_and_points


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _parse_nc_segments_by_plane(nc_path: Path) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    lines = nc_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cur_b, cur_c = 0.0, 0.0
    cur_rot = np.eye(3, dtype=np.float64)
    lx, ly, lz = 0.0, 0.0, 50.0
    mode = "G00"
    plane_label = "P1_+Z (B0 C0)"
    segs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for raw in lines:
        code = re.sub(r"\(.*?\)", "", raw).split(";")[0].strip().upper()
        if not code or code == "%":
            continue
        if re.search(r"\b(G69|G255)\b", code):
            cur_rot = np.eye(3, dtype=np.float64)
            plane_label = "P1_+Z (B0 C0)"
            continue
        if "G68.2" in code or re.search(r"\bG254\b", code):
            cur_rot = _rot_z(-cur_c) @ _rot_y(cur_b)
            plane_label = f"B{cur_b:.0f} C{cur_c:.0f}"
            lx, ly, lz = 0.0, 0.0, 50.0
            continue
        bm = re.search(r"\bB(-?[\d.]+)", code)
        cm = re.search(r"\bC(-?[\d.]+)", code)
        if bm or cm:
            cur_b = float(bm.group(1)) if bm else cur_b
            cur_c = float(cm.group(1)) if cm else cur_c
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
            p0 = cur_rot @ np.array([lx, ly, lz])
            p1 = cur_rot @ np.array([nx, ny, nz])
            segs.setdefault(plane_label, []).append((p0, p1))
        lx, ly, lz = nx, ny, nz
    return segs


def plot_panels(items: list[tuple[str, Path, Path]], out_png: Path) -> None:
    n = len(items)
    cols = 2
    rows = max(1, (n + 1) // 2)
    fig = plt.figure(figsize=(13, 5.5 * rows), dpi=150)
    palette = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626"]

    for idx, (title, step_p, nc_p) in enumerate(items, start=1):
        ax = fig.add_subplot(rows, cols, idx, projection="3d")
        _, surf_pts, bounds = _load_step_solid_and_points(step_p, deflection=0.25)
        if len(surf_pts) > 2500:
            step = max(1, len(surf_pts) // 2500)
            pts = surf_pts[::step]
        else:
            pts = surf_pts
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1.5, c="#94a3b8", alpha=0.35, label="STEP Surface")

        segs_by_plane = _parse_nc_segments_by_plane(nc_p)
        for p_idx, (plbl, seg_list) in enumerate(segs_by_plane.items()):
            col = palette[p_idx % len(palette)]
            stride = max(1, len(seg_list) // 450)
            for j, (p0, p1) in enumerate(seg_list[::stride]):
                ax.plot(
                    [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                    color=col, linewidth=0.85, alpha=0.85,
                    label=f"{plbl} ({len(seg_list)} cuts)" if j == 0 else None,
                )

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("X (mm)", fontsize=8)
        ax.set_ylabel("Y (mm)", fontsize=8)
        ax.set_zlabel("Z (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(loc="upper right", fontsize=7)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    # Default: holdouts; can pass internet parts via CLI later
    items = [
        (
            "Holdout: angled_manifold_45deg (Fanuc)",
            ROOT / "eval_3plus2/fixtures/angled_manifold_45deg.step",
            next((ROOT / "out/audit_3plus2_benchmark/holdout/angled_manifold_45deg_fanuc/cam").glob("*.nc")),
        ),
        (
            "Holdout: valve_block_5sided (Fanuc)",
            ROOT / "eval_3plus2/fixtures/valve_block_5sided.step",
            next((ROOT / "out/audit_3plus2_benchmark/holdout/valve_block_5sided_fanuc/cam").glob("*.nc")),
        ),
    ]
    for dir_name, label, step_name in [
        ("mikedh_featuretype_fanuc", "Internet: mikedh_featuretype (Fanuc, 2 planes)", "mikedh_featuretype.step"),
        ("freecad_shf08_flange_support_fanuc", "Internet: freecad_shf08_flange_support (Fanuc, 5 planes)", "freecad_shf08_flange_support.step"),
    ]:
        cam_dir = ROOT / "out/audit_3plus2_benchmark/internet" / dir_name / "cam"
        ncs = list(cam_dir.glob("*.nc")) if cam_dir.exists() else []
        if ncs:
            items.append((label, ROOT / "out/audit_3plus2_benchmark/internet_steps" / step_name, ncs[0]))
    plot_panels(items, ROOT / "out/audit_3plus2_benchmark/coverage_comparison.png")
