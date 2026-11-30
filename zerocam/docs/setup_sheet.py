"""Machinist Setup Sheet generator producing standalone HTML and structured JSON."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from zerocam.config import DEFAULT_POST_PROCESSOR, MCS_CONFIG
from zerocam.models import (
    BodyFeatures,
    BoundingBox,
    CamResult,
    PartPolicyDecision,
    PhysicsSample,
    SetupProgram,
    ToolSpec,
    VerificationReport,
)
from zerocam.quote.nesting import normalize_process_name
from zerocam.quote.quoting import estimate_setup_cycle_time_sec


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_") or "part"


def _fmt_mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    mins, rem = divmod(sec, 60)
    return f"{mins:02d}:{rem:02d}"


def _default_wcs_for_index(idx: int) -> str:
    codes = ("G54", "G55", "G56", "G57", "G58", "G59")
    return codes[idx] if idx < len(codes) else f"G54.1 P{idx - 5}"


def _resolve_billet_dims(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    setup: SetupProgram | None = None,
) -> tuple[float, float, float]:
    """Return raw stock billet dimensions (dx, dy, dz) in mm."""
    if setup is not None and setup.stock_bbox is not None:
        sb = setup.stock_bbox
        if sb.dx > 0 and sb.dy > 0 and sb.dz > 0:
            return round(sb.dx, 2), round(sb.dy, 2), round(sb.dz, 2)

    bbox: BoundingBox = (setup.part_bbox if setup and setup.part_bbox else None) or body.mcs_bbox or body.bbox
    proc = normalize_process_name(setup.process if setup else decision.process)
    if proc == "sheet_metal_laser":
        sorted_dims = sorted((bbox.dx, bbox.dy, bbox.dz))
        t = body.sheet_metal.thickness_mm or sorted_dims[0]
        return (
            round(sorted_dims[2] + 2.0 * MCS_CONFIG.xy_stock_margin, 2),
            round(sorted_dims[1] + 2.0 * MCS_CONFIG.xy_stock_margin, 2),
            round(t, 2),
        )
    if proc == "2_axis_lathe":
        od = max(bbox.dx, bbox.dy) + 1.5
        length = bbox.dz + 2.0 * MCS_CONFIG.top_facing_allowance
        return round(od, 2), round(od, 2), round(length, 2)

    x_min, x_max, y_min, y_max, z_min, z_max = MCS_CONFIG.stock_bounds(bbox.dx, bbox.dy, bbox.dz)
    return round(x_max - x_min, 2), round(y_max - y_min, 2), round(z_max - z_min, 2)


def _clamping_notes(setup: SetupProgram, proc: str, billet: tuple[float, float, float]) -> str:
    axis = setup.orientation_axis or "+Z"
    jaw = setup.jaw_orientation or f"Face {axis} up"
    if proc == "sheet_metal_laser":
        return f"{jaw}. Flat on fiber-laser slat bed; hold-down tabs or skeleton weight, kerf lead-in active."
    if proc == "2_axis_lathe":
        grip = min(25.0, max(12.0, round(billet[2] * 0.25, 1)))
        return f"{jaw}. 3-jaw self-centering chuck gripping Ø{billet[0]:.1f}mm bar (~{grip:.1f}mm jaw engagement)."
    keepout = (
        f" Keepout zone Z <= {setup.fixture_keepout_max_z:.2f} mm."
        if setup.fixture_keepout_max_z is not None
        else " Maintain >= 1.5 mm clearance above vise parallels/step jaws."
    )
    return f"{jaw}. Clamp billet ({billet[0]:.1f} x {billet[1]:.1f} x {billet[2]:.1f} mm) on parallels in precision vise; probe {setup.wcs or setup.work_offset} at top-center (X0 Y0 Z0).{keepout}"


def _build_ascii_diagram(
    setup_id: str,
    wcs: str,
    axis: str,
    proc: str,
    billet: tuple[float, float, float],
) -> str:
    dx, dy, dz = billet
    if proc == "sheet_metal_laser":
        return "\n".join(
            [
                f"        LASER HEAD ({axis})  WCS={wcs}",
                "              |",
                "              v",
                f"   +------------------------+  t={dz:.1f}mm",
                f"   |  SHEET {dx:.1f}x{dy:.1f}mm  |",
                "   +------------------------+",
                "   /\\  /\\  /\\  /\\  /\\  /\\  /\\  (Slat Bed)",
            ]
        )
    if proc == "2_axis_lathe":
        return "\n".join(
            [
                f"   [CHUCK]===+------------------+  WCS={wcs} ({axis})",
                f"   [JAWS ]   | Ø{dx:.1f} x L{dz:.1f}mm | <-- Z0 Face",
                "   [CHUCK]===+------------------+",
            ]
        )
    return "\n".join(
        [
            f"           SPINDLE ({axis})  WCS={wcs} @ X0 Y0 Z0",
            "                 |",
            "                 v",
            f"       +-------------------+  dz={dz:.1f}mm",
            f"  [FIX]|  {setup_id:^15s}  |[MOV]",
            f"  [JAW]|  {dx:.1f}x{dy:.1f}mm  |[JAW]",
            "  +====+===================+====+",
            "  |      PRECISION VISE BED     |",
            "  +-----------------------------+",
        ]
    )


def _render_vise_svg(
    setup_id: str,
    wcs: str,
    axis: str,
    jaw_orientation: str,
    proc: str,
    billet: tuple[float, float, float],
    part_dims: tuple[float, float, float],
    keepout_z: float | None,
) -> str:
    """Render an inline orthographic SVG diagram of the vise/chuck/laser setup."""
    dx, dy, dz = billet
    pdx, pdy, pdz = part_dims
    e_setup = html.escape(setup_id)
    e_wcs = html.escape(wcs)
    e_axis = html.escape(axis)
    e_jaw = html.escape(jaw_orientation)

    if proc == "sheet_metal_laser":
        return f"""<svg viewBox="0 0 420 170" width="420" height="170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Laser bed setup {e_setup}">
  <rect x="0" y="0" width="420" height="170" rx="6" fill="#0d1117" stroke="#30363d"/>
  <text x="14" y="20" fill="#8b949e" font-size="11" font-family="monospace">{e_setup} · {e_wcs} · Laser Approach {e_axis}</text>
  <polygon points="200,28 220,28 214,52 206,52" fill="#38bdf8" stroke="#7dd3fc"/>
  <line x1="210" y1="52" x2="210" y2="92" stroke="#f97316" stroke-width="2" stroke-dasharray="4 2"/>
  <rect x="70" y="92" width="280" height="18" fill="#1f6feb" fill-opacity="0.3" stroke="#58a6ff" stroke-width="1.5"/>
  <text x="210" y="105" text-anchor="middle" fill="#e6edf3" font-size="10" font-family="monospace">Sheet {dx:.1f} × {dy:.1f} × {dz:.1f} mm</text>
  <path d="M55,126 L75,110 L95,126 L115,110 L135,126 L155,110 L175,126 L195,110 L215,126 L235,110 L255,126 L275,110 L295,126 L315,110 L335,126 L355,110 L365,126" fill="none" stroke="#6e7681" stroke-width="1.5"/>
  <line x1="45" y1="126" x2="375" y2="126" stroke="#6e7681" stroke-width="2"/>
  <circle cx="70" cy="92" r="4" fill="#f85149"/>
  <text x="78" y="86" fill="#f85149" font-size="10" font-family="monospace">{e_wcs} (X0,Y0)</text>
  <text x="210" y="152" text-anchor="middle" fill="#8b949e" font-size="10" font-family="sans-serif">{e_jaw}</text>
</svg>"""

    if proc == "2_axis_lathe":
        return f"""<svg viewBox="0 0 420 170" width="420" height="170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Lathe chuck setup {e_setup}">
  <rect x="0" y="0" width="420" height="170" rx="6" fill="#0d1117" stroke="#30363d"/>
  <text x="14" y="20" fill="#8b949e" font-size="11" font-family="monospace">{e_setup} · {e_wcs} · Spindle Axis {e_axis}</text>
  <rect x="35" y="42" width="54" height="86" fill="#21262d" stroke="#6e7681" stroke-width="1.5"/>
  <rect x="89" y="48" width="26" height="18" fill="#30363d" stroke="#8b949e"/>
  <rect x="89" y="104" width="26" height="18" fill="#30363d" stroke="#8b949e"/>
  <rect x="115" y="62" width="185" height="46" fill="#1f6feb" fill-opacity="0.25" stroke="#58a6ff" stroke-dasharray="4 2"/>
  <rect x="130" y="68" width="166" height="34" fill="#238636" fill-opacity="0.35" stroke="#3fb950" stroke-width="1.5"/>
  <line x1="25" y1="85" x2="355" y2="85" stroke="#d29922" stroke-width="1" stroke-dasharray="6 3"/>
  <circle cx="300" cy="85" r="4" fill="#f85149"/>
  <text x="308" y="80" fill="#f85149" font-size="10" font-family="monospace">{e_wcs} Z0</text>
  <text x="210" y="132" text-anchor="middle" fill="#c9d1d9" font-size="10" font-family="monospace">Bar Ø{dx:.1f} × L{dz:.1f} mm (Part Ø{max(pdx, pdy):.1f} × {pdz:.1f} mm)</text>
  <text x="210" y="152" text-anchor="middle" fill="#8b949e" font-size="10" font-family="sans-serif">{e_jaw}</text>
</svg>"""

    keepout_html = ""
    if keepout_z is not None:
        keepout_html = (
            '<line x1="115" y1="114" x2="305" y2="114" stroke="#f85149" stroke-width="1.2" stroke-dasharray="3 2"/>'
            f'<text x="310" y="117" fill="#f85149" font-size="9" font-family="monospace">Keepout Z={keepout_z:.1f}</text>'
        )

    return f"""<svg viewBox="0 0 420 185" width="420" height="185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Vise setup {e_setup}">
  <rect x="0" y="0" width="420" height="185" rx="6" fill="#0d1117" stroke="#30363d"/>
  <text x="14" y="20" fill="#8b949e" font-size="11" font-family="monospace">{e_setup} · {e_wcs} · Tool Axis {e_axis}</text>
  <line x1="210" y1="26" x2="210" y2="54" stroke="#38bdf8" stroke-width="2"/>
  <polygon points="205,48 215,48 210,58" fill="#38bdf8"/>
  <text x="220" y="42" fill="#38bdf8" font-size="10" font-family="monospace">Spindle {e_axis}</text>
  <rect x="74" y="78" width="41" height="60" fill="#21262d" stroke="#8b949e" stroke-width="1.5"/>
  <text x="94" y="111" text-anchor="middle" fill="#c9d1d9" font-size="9" font-family="monospace">FIXED</text>
  <rect x="305" y="78" width="41" height="60" fill="#21262d" stroke="#8b949e" stroke-width="1.5"/>
  <text x="325" y="111" text-anchor="middle" fill="#c9d1d9" font-size="9" font-family="monospace">MOV</text>
  <rect x="115" y="64" width="190" height="66" fill="#1f6feb" fill-opacity="0.22" stroke="#58a6ff" stroke-dasharray="4 2"/>
  <rect x="125" y="70" width="170" height="44" fill="#238636" fill-opacity="0.35" stroke="#3fb950" stroke-width="1.5"/>
  <rect x="115" y="130" width="190" height="8" fill="#30363d" stroke="#6e7681"/>
  <rect x="64" y="138" width="292" height="14" fill="#161b22" stroke="#6e7681"/>
  {keepout_html}
  <circle cx="210" cy="70" r="4" fill="#f85149"/>
  <text x="218" y="68" fill="#f85149" font-size="10" font-family="monospace">{e_wcs} (0,0,0)</text>
  <text x="210" y="96" text-anchor="middle" fill="#e6edf3" font-size="10" font-family="monospace">Stock {dx:.1f} × {dy:.1f} × {dz:.1f} mm</text>
  <text x="210" y="170" text-anchor="middle" fill="#8b949e" font-size="10" font-family="sans-serif">{e_jaw} · Part {pdx:.1f} × {pdy:.1f} × {pdz:.1f} mm</text>
</svg>"""


def _match_verification(
    setup: SetupProgram,
    body: BodyFeatures,
    verifications: Sequence[VerificationReport],
) -> VerificationReport | None:
    for v in verifications:
        if (v.body_id == body.body_id or v.body_name == body.name) and v.setup_id == setup.setup_id:
            return v
    for v in verifications:
        if v.setup_id == setup.setup_id:
            return v
    for v in verifications:
        if v.body_id == body.body_id or v.body_name == body.name:
            return v
    return None


def _build_tool_rows(
    setup: SetupProgram,
    verif: VerificationReport | None,
    proc: str,
) -> list[dict[str, Any]]:
    samples: list[PhysicsSample] = list(verif.physics_samples) if verif is not None else []
    setup_samples = [s for s in samples if not s.setup_id or s.setup_id == setup.setup_id] or samples

    # Map observed RPM from moves by tool_id or tool_number
    move_rpm_by_id: dict[str, int] = {}
    move_rpm_by_num: dict[int, int] = {}
    for mv in setup.moves:
        rpm = int(mv.spindle_rpm or 0)
        if rpm <= 0:
            continue
        if mv.tool_id:
            move_rpm_by_id[mv.tool_id] = max(move_rpm_by_id.get(mv.tool_id, 0), rpm)
        if mv.tool_number is not None:
            move_rpm_by_num[mv.tool_number] = max(move_rpm_by_num.get(mv.tool_number, 0), rpm)

    tools: list[ToolSpec] = list(setup.tools_used)
    rows: list[dict[str, Any]] = []

    for idx, tool in enumerate(tools, start=1):
        t_num = tool.tool_number if tool.tool_number > 0 else idx
        matched = [
            s
            for s in setup_samples
            if (s.tool_id and s.tool_id == tool.tool_id)
            or (s.tool_diameter_mm > 0 and abs(s.tool_diameter_mm - tool.diameter_mm) < 0.05)
        ]
        if not matched and len(tools) == 1:
            matched = setup_samples

        peak_rpm = max(
            [int(s.spindle_rpm) for s in matched if s.spindle_rpm > 0]
            + [move_rpm_by_id.get(tool.tool_id, 0), move_rpm_by_num.get(t_num, 0)],
            default=0,
        )
        if peak_rpm <= 0:
            peak_rpm = tool.max_rpm

        peak_power_kw = max((float(s.spindle_power_kw) for s in matched), default=0.0)
        peak_deflection_mm = max((float(s.deflection_mm) for s in matched), default=0.0)
        peak_force_n = max((float(s.cutting_force_n) for s in matched), default=0.0)
        if verif is not None and not matched and len(tools) == 1:
            peak_power_kw = max(peak_power_kw, float(verif.max_spindle_power_kw))
            peak_deflection_mm = max(peak_deflection_mm, float(verif.max_deflection_mm))
            peak_force_n = max(peak_force_n, float(verif.max_cutting_force_n))

        desc = tool.name
        if tool.tool_type and tool.tool_type.replace("_", " ").lower() not in desc.lower():
            desc = f"{desc} ({tool.tool_type.replace('_', ' ')})"
        if tool.flute_count and tool.tool_material:
            desc = f"{desc} · {tool.flute_count}F {tool.tool_material}"

        rows.append(
            {
                "tool_number": t_num,
                "tool_code": f"T{t_num}",
                "tool_id": tool.tool_id,
                "description": desc,
                "tool_type": tool.tool_type,
                "diameter_mm": round(tool.diameter_mm, 3),
                "flute_length_mm": round(tool.flute_length_mm, 2),
                "min_stickout_mm": round(tool.stickout_mm, 2),
                "max_rpm": int(peak_rpm),
                "peak_spindle_power_kw": round(peak_power_kw, 3),
                "peak_deflection_mm": round(peak_deflection_mm, 4),
                "peak_cutting_force_n": round(peak_force_n, 2),
            }
        )

    if not rows and proc == "sheet_metal_laser":
        rows.append(
            {
                "tool_number": 1,
                "tool_code": "T1",
                "tool_id": "FIBER_LASER_HEAD",
                "description": "Fiber Laser Cutting Head (0.15mm kerf nozzle)",
                "tool_type": "fiber_laser",
                "diameter_mm": 0.15,
                "flute_length_mm": 0.0,
                "min_stickout_mm": 1.0,
                "max_rpm": 0,
                "peak_spindle_power_kw": 2.0,
                "peak_deflection_mm": 0.0,
                "peak_cutting_force_n": 0.0,
            }
        )

    return rows


def _render_setup_sheet_html(payload: dict[str, Any], setup_svgs: dict[str, str]) -> str:
    body_name = html.escape(str(payload["body_name"]))
    mat_label = html.escape(f"{payload['material_id']} — {payload['material_name']}")
    proc_label = html.escape(str(payload["process"]))
    post_label = html.escape(str(payload["post_processor"]).upper())
    finish_label = html.escape(str(payload["finish"]))
    billet_label = html.escape(str(payload["billet_dimensions_mm"]["label"]))
    pdims = payload["part_dimensions_mm"]
    part_label = f"{pdims['dx']:.2f} × {pdims['dy']:.2f} × {pdims['dz']:.2f} mm"
    total_time = float(payload["total_cycle_time_sec"])

    callouts_items: list[str] = []
    if payload.get("tightest_tolerance_mm") is not None:
        callouts_items.append(f"Tightest Tol: ±{float(payload['tightest_tolerance_mm']):.3f} mm")
    if payload.get("surface_finish_ra_um") is not None:
        callouts_items.append(f"Surface Finish: Ra {float(payload['surface_finish_ra_um']):g} µm")
    if payload.get("thread_callouts"):
        callouts_items.append("Threads: " + ", ".join(str(t) for t in payload["thread_callouts"]))
    callouts_html = (
        "<div class='callout-bar'>"
        + "".join(f"<span class='pill'>{html.escape(item)}</span>" for item in callouts_items)
        + "</div>"
        if callouts_items
        else ""
    )

    setups_html_parts: list[str] = []
    for s in payload["setups"]:
        sid = str(s["setup_id"])
        svg = setup_svgs.get(sid, "")
        tool_rows_html: list[str] = []
        for t in s["tools"]:
            tool_rows_html.append(
                "<tr>"
                f"<td class='mono'><strong>{html.escape(str(t['tool_code']))}</strong></td>"
                f"<td>{html.escape(str(t['description']))}</td>"
                f"<td class='num'>{float(t['diameter_mm']):.2f}</td>"
                f"<td class='num'>{float(t['flute_length_mm']):.1f} / {float(t['min_stickout_mm']):.1f}</td>"
                f"<td class='num'>{int(t['max_rpm']):,}</td>"
                f"<td class='num'>{float(t['peak_spindle_power_kw']):.3f}</td>"
                f"<td class='num'>{float(t['peak_deflection_mm']):.4f}</td>"
                "</tr>"
            )
        if not tool_rows_html:
            tool_rows_html.append("<tr><td colspan='7' class='muted'>No tools recorded for this setup.</td></tr>")

        v_status = str(s.get("verification_status") or "N/A")
        badge_cls = "ok" if v_status == "PASS" else ("err" if v_status == "FAIL" else "muted")
        cert = str(s.get("certificate_hash") or "")
        cert_short = f" · Cert {cert[:12]}…" if cert else ""
        euler = s.get("setup_rotation_euler_deg") or [0.0, 0.0, 0.0]

        setups_html_parts.append(
            f"""<section class="setup-card">
  <div class="setup-head">
    <div>
      <h2>{html.escape(sid)} <span class="wcs-badge">{html.escape(str(s['wcs']))}</span></h2>
      <div class="sub">Orientation: <strong>{html.escape(str(s['orientation_axis']))}</strong> · Euler ({euler[0]:.0f}°, {euler[1]:.0f}°, {euler[2]:.0f}°) · Post: <strong>{html.escape(str(s['post_processor']).upper())}</strong> · Cycle: <strong>{float(s['estimated_cycle_time_sec']):.1f}s ({_fmt_mm_ss(float(s['estimated_cycle_time_sec']))})</strong></div>
    </div>
    <div><span class="badge {badge_cls}">{html.escape(v_status)}{html.escape(cert_short)}</span></div>
  </div>
  <div class="setup-grid">
    <div class="diagram-box">{svg}</div>
    <div class="notes-box">
      <div class="kv"><span>WCS Offset</span><strong>{html.escape(str(s['wcs']))}</strong></div>
      <div class="kv"><span>Jaw Orientation</span><strong>{html.escape(str(s['jaw_orientation']))}</strong></div>
      <div class="kv"><span>Raw Billet Cut</span><strong class="mono">{html.escape(str(s['billet_dimensions_mm']['label']))}</strong></div>
      <div class="kv"><span>NC Program</span><strong class="mono">{html.escape(str(s.get('nc_filename') or 'N/A'))}</strong></div>
      <p class="clamp-note">{html.escape(str(s['clamping_notes']))}</p>
    </div>
  </div>
  <table>
    <thead>
      <tr>
        <th>T#</th>
        <th>Tool Description</th>
        <th class="num">Dia (mm)</th>
        <th class="num">FL / Min Stickout (mm)</th>
        <th class="num">Max RPM</th>
        <th class="num">Peak Power (kW)</th>
        <th class="num">Peak Deflection (mm)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(tool_rows_html)}
    </tbody>
  </table>
</section>"""
        )

    if not setups_html_parts:
        setups_html_parts.append("<section class='setup-card'><p class='muted'>No machining setups compiled for this body.</p></section>")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Setup Sheet — {body_name}</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0e1116; color: #e6edf3; margin: 24px; line-height: 1.45; }}
    header {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid #30363d; padding-bottom: 14px; margin-bottom: 18px; gap: 16px; flex-wrap: wrap; }}
    h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
    h2 {{ margin: 0 0 4px 0; font-size: 16px; display: flex; align-items: center; gap: 8px; }}
    .sub {{ color: #8b949e; font-size: 12.5px; }}
    .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .meta-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px 12px; }}
    .meta-card .k {{ font-size: 11px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.04em; }}
    .meta-card .v {{ font-size: 14px; font-weight: 600; margin-top: 3px; }}
    .callout-bar {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }}
    .pill {{ background: #1f2937; border: 1px solid #374151; color: #93c5fd; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-family: monospace; }}
    .setup-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 18px; }}
    .setup-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
    .wcs-badge {{ background: #1f6feb; color: #fff; font-family: monospace; font-size: 12px; padding: 2px 7px; border-radius: 4px; }}
    .badge {{ display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; font-family: monospace; }}
    .badge.ok {{ background: #14532d; color: #86efac; }}
    .badge.err {{ background: #7f1d1d; color: #fca5a5; }}
    .badge.muted {{ background: #30363d; color: #c9d1d9; }}
    .setup-grid {{ display: grid; grid-template-columns: minmax(280px, 420px) 1fr; gap: 16px; margin-bottom: 14px; align-items: start; }}
    .diagram-box svg {{ max-width: 100%; height: auto; display: block; }}
    .notes-box {{ background: #0d1117; border: 1px solid #21262d; border-radius: 6px; padding: 12px; font-size: 13px; }}
    .kv {{ display: flex; justify-content: space-between; gap: 12px; padding: 4px 0; border-bottom: 1px solid #21262d; }}
    .kv span {{ color: #8b949e; }}
    .clamp-note {{ margin: 10px 0 0 0; color: #c9d1d9; font-size: 12.5px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #21262d; text-align: left; }}
    th {{ background: #0d1117; color: #8b949e; font-weight: 600; font-size: 11.5px; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: monospace; }}
    .mono {{ font-family: monospace; }}
    .muted {{ color: #8b949e; }}
    @media (max-width: 780px) {{ .setup-grid {{ grid-template-columns: 1fr; }} }}
    @media print {{
      body {{ background: #fff; color: #111; margin: 12px; }}
      .meta-card, .setup-card, .notes-box {{ background: #fff; border-color: #cbd5e1; color: #111; }}
      th {{ background: #f1f5f9; color: #334155; }}
      .sub, .kv span, .meta-card .k {{ color: #475569; }}
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Machinist Setup Sheet — {body_name}</h1>
      <div class="sub">Zero-CAM Shop-Floor Package · Generated {html.escape(str(payload['generated_at_utc']))}</div>
    </div>
    <div class="sub mono">Post: {post_label} · Setups: {int(payload['setup_count'])} · Total Cycle: {total_time:.1f}s ({_fmt_mm_ss(total_time)})</div>
  </header>

  <div class="meta-grid">
    <div class="meta-card"><div class="k">Material</div><div class="v">{mat_label}</div></div>
    <div class="meta-card"><div class="k">Process</div><div class="v">{proc_label}</div></div>
    <div class="meta-card"><div class="k">Raw Stock Billet</div><div class="v mono">{billet_label}</div></div>
    <div class="meta-card"><div class="k">Finished Envelope</div><div class="v mono">{part_label}</div></div>
    <div class="meta-card"><div class="k">Finish / Qty</div><div class="v">{finish_label} · Qty {int(payload['quantity'])}</div></div>
    <div class="meta-card"><div class="k">Post-Processor</div><div class="v mono">{post_label}</div></div>
  </div>

  {callouts_html}
  {"".join(setups_html_parts)}
</body>
</html>
"""


def generate_setup_sheet(
    body: BodyFeatures,
    decision: PartPolicyDecision,
    cam_result: CamResult,
    verifications: list[VerificationReport],
    output_dir: Path,
) -> tuple[str, str]:
    """Generate standalone HTML and JSON machinist setup sheets for a compiled CAD body.

    Returns `(html_path, json_path)` as strings.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(body.name or body.body_id)
    html_path = out / f"{stem}_setup_sheet.html"
    json_path = out / f"{stem}_setup_sheet.json"

    proc = normalize_process_name(cam_result.process or decision.process)
    post = (cam_result.post_processor or DEFAULT_POST_PROCESSOR).strip().lower()
    part_bbox = body.mcs_bbox or body.bbox
    part_dims = (round(part_bbox.dx, 2), round(part_bbox.dy, 2), round(part_bbox.dz, 2))
    first_setup = cam_result.setups[0] if cam_result.setups else None
    top_billet = _resolve_billet_dims(body, decision, first_setup)

    setup_entries: list[dict[str, Any]] = []
    setup_svgs: dict[str, str] = {}
    total_cycle_sec = 0.0

    for idx, setup in enumerate(cam_result.setups):
        s_proc = normalize_process_name(setup.process or proc)
        wcs = (setup.wcs or setup.work_offset or _default_wcs_for_index(idx)).strip()
        axis = (setup.orientation_axis or "+Z").strip()
        jaw = (setup.jaw_orientation or f"Face {axis} up").strip()
        s_post = (setup.post_processor or post).strip().lower()
        billet = _resolve_billet_dims(body, decision, setup)
        verif = _match_verification(setup, body, verifications)

        cycle_sec = float(setup.estimated_cycle_time_sec or 0.0)
        if cycle_sec <= 0.0:
            cycle_sec = estimate_setup_cycle_time_sec(setup)
        if cycle_sec <= 0.0 and verif is not None:
            cycle_sec = float(verif.estimated_cycle_time_sec or 0.0)
        cycle_sec = round(cycle_sec, 2)
        total_cycle_sec += cycle_sec

        tools = _build_tool_rows(setup, verif, s_proc)
        ascii_diag = _build_ascii_diagram(setup.setup_id, wcs, axis, s_proc, billet)
        setup_svgs[setup.setup_id] = _render_vise_svg(
            setup_id=setup.setup_id,
            wcs=wcs,
            axis=axis,
            jaw_orientation=jaw,
            proc=s_proc,
            billet=billet,
            part_dims=part_dims,
            keepout_z=setup.fixture_keepout_max_z,
        )

        setup_entries.append(
            {
                "setup_id": setup.setup_id,
                "process": s_proc,
                "wcs": wcs,
                "work_offset": wcs,
                "orientation_axis": axis,
                "jaw_orientation": jaw,
                "clamping_notes": _clamping_notes(setup, s_proc, billet),
                "setup_rotation_euler_deg": [round(float(v), 2) for v in setup.setup_rotation_euler_deg],
                "post_processor": s_post,
                "estimated_cycle_time_sec": cycle_sec,
                "estimated_cycle_time_mmss": _fmt_mm_ss(cycle_sec),
                "billet_dimensions_mm": {
                    "dx": billet[0],
                    "dy": billet[1],
                    "dz": billet[2],
                    "label": f"{billet[0]:.1f} x {billet[1]:.1f} x {billet[2]:.1f} mm",
                },
                "fixture_keepout_max_z_mm": (
                    round(float(setup.fixture_keepout_max_z), 2)
                    if setup.fixture_keepout_max_z is not None
                    else None
                ),
                "nc_filename": Path(setup.nc_path).name if setup.nc_path else None,
                "dxf_filename": Path(setup.dxf_path).name if setup.dxf_path else None,
                "verification_status": verif.status if verif is not None else "N/A",
                "certificate_hash": verif.certificate_hash if verif is not None else "",
                "indexed_planes": list(getattr(setup, "indexed_planes", None) or []),
                "clamping_count": int(getattr(setup, "clamping_count", 1) or 1),
                "machine_envelope": getattr(setup, "machine_envelope", None),
                "ascii_diagram": ascii_diag,
                "tools": tools,
            }
        )

    if total_cycle_sec <= 0.0 and cam_result.total_cycle_time_sec > 0.0:
        total_cycle_sec = round(float(cam_result.total_cycle_time_sec), 2)

    payload: dict[str, Any] = {
        "body_id": body.body_id,
        "body_name": body.name,
        "material_id": decision.material_id,
        "material_name": decision.material_name,
        "process": proc,
        "finish": decision.finish,
        "quantity": decision.quantity,
        "post_processor": post,
        "setup_count": len(setup_entries),
        "total_cycle_time_sec": round(total_cycle_sec, 2),
        "part_dimensions_mm": {
            "dx": part_dims[0],
            "dy": part_dims[1],
            "dz": part_dims[2],
        },
        "billet_dimensions_mm": {
            "dx": top_billet[0],
            "dy": top_billet[1],
            "dz": top_billet[2],
            "label": f"{top_billet[0]:.1f} x {top_billet[1]:.1f} x {top_billet[2]:.1f} mm",
        },
        "tightest_tolerance_mm": decision.tightest_tolerance_mm,
        "surface_finish_ra_um": decision.surface_finish_ra_um,
        "thread_callouts": list(decision.thread_callouts),
        "drawing_callouts": list(decision.drawing_callouts_injected),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "html_path": str(html_path),
        "json_path": str(json_path),
        "setups": setup_entries,
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    html_path.write_text(_render_setup_sheet_html(payload, setup_svgs), encoding="utf-8")
    return str(html_path), str(json_path)
