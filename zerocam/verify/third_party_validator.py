"""Independent third-party RS-274 G-code validation via pygcode (and optional CAMotics)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pygcode
from pydantic import BaseModel, ConfigDict, Field
from pygcode import Line, Machine, gcodes

_CUTTING_MOTION_TYPES = (
    gcodes.GCodeLinearMove,
    gcodes.GCodeArcMove,
    gcodes.GCodeCannedCycle,
    gcodes.GCodeSpindleSyncMotion,
    gcodes.GCodeRigidTapping,
    gcodes.GCodeCublcSpline,
    gcodes.GCodeQuadraticSpline,
    gcodes.GCodeNURBS,
)

_HOME_RETRACT_TYPES = (
    gcodes.GCodeGotoPredefinedPosition,
    gcodes.GCodeMoveInMachineCoords,
)

_STOPPING_TYPES = (
    gcodes.GCodeEndProgram,
    gcodes.GCodeEndProgramPalletShuttle,
)

_ARC_TOLERANCE_MM = 0.01
_MILL_SAFE_Z_MM = 5.0
_LATHE_SAFE_Z_MM = 2.0
_PLUNGE_LIMIT_SOFT_MM_MIN = 1500.0
_PLUNGE_LIMIT_HARD_MM_MIN = 600.0

_HARD_METAL_RE = re.compile(
    r"(?i)\b(?:steel|stainless|ss\s*304|ss\s*316|304l?|316l?|1018|4140|17-?4|aisi|titanium|ti-?6al|inconel|hardened)\b"
)
_OP_COMMENT_RE = re.compile(r"\(\s*OP:\s*([^)]+)\)", re.IGNORECASE)
_TOOL_FLUTE_LEN_RE = re.compile(r"FLUTE_LENGTH\s*=\s*([\d.]+)", re.IGNORECASE)
_THREAD_METRIC_RE = re.compile(r"\bM(\d+(?:\.\d+)?)\s*(?:[xX×]\s*(\d+(?:\.\d+)?))?")
_THREAD_DEPTH_RE = re.compile(r"(?:DEPTH\s*=\s*([\d.]+)|Z\s*=\s*[+-]?[\d.]+\s*->\s*-([\d.]+))", re.IGNORECASE)
_FINISH_WALL_OP_RE = re.compile(
    r"(?i)\b(?:POCKET\s+FINISH\s+WALL|WALL\s+FINISH|PROFILE\s+FINISH|PROFILE\s+SPRING|OUTER\s+PROFILE\s+FINISH|CONTOUR\s+FINISH)\b"
)


class ThirdPartyValidationIssue(BaseModel):
    """Single validation issue flagged by third-party RS-274 inspection."""

    model_config = ConfigDict(extra="ignore")

    category: str
    severity: str = "error"
    line_number: int | None = None
    gcode_line: str = ""
    message: str
    nc_path: str = ""


class ThirdPartyValidationResult(BaseModel):
    """Structured result returned by independent third-party NC validation."""

    model_config = ConfigDict(extra="ignore")

    passed: bool
    engine: str = "pygcode"
    pygcode_version: str = ""
    camotics_available: bool = False
    camotics_artifact_path: str | None = None
    process: str = "3_axis_mill"
    material_class: str = "aluminum_plastic"
    plunge_feed_limit_mm_min: float = _PLUNGE_LIMIT_SOFT_MM_MIN
    nc_path: str = ""
    sha256: str = ""
    blocks_parsed: int = 0
    arc_count: int = 0
    max_arc_radius_error_mm: float = 0.0
    parse_errors: list[dict[str, Any]] = Field(default_factory=list)
    modal_errors: list[dict[str, Any]] = Field(default_factory=list)
    arc_errors: list[dict[str, Any]] = Field(default_factory=list)
    safety_errors: list[dict[str, Any]] = Field(default_factory=list)
    feed_errors: list[dict[str, Any]] = Field(default_factory=list)
    finish_arc_leadin: dict[str, Any] = Field(default_factory=dict)
    issues: list[dict[str, Any]] = Field(default_factory=list)


def _normalize_process(nc_path: Path, text: str, process: str | None) -> str:
    if process:
        norm = process.strip().lower().replace("-", "_")
        if "3plus2" in norm or "3_plus_2" in norm or "indexed_5axis" in norm:
            return "3plus2_indexed_5axis"
        if "lathe" in norm or "turn" in norm:
            return "2_axis_lathe"
        if "sheet" in norm or "laser" in norm:
            return "sheet_metal_laser"
        return "3_axis_mill"

    upper_name = nc_path.name.upper()
    upper_head = "\n".join(text.splitlines()[:40]).upper()
    if "3PLUS2" in upper_name or bool(re.search(r"\b(G68\.2|G53\.1|G254)\b", text.upper())):
        return "3plus2_indexed_5axis"
    if (
        "LATHE" in upper_name
        or "OP10_LATHE" in upper_head
        or bool(re.search(r"\bG18\b", upper_head))
        or "TURNING" in upper_head
    ):
        return "2_axis_lathe"
    if (
        "LASER" in upper_name
        or "OP10_LASER" in upper_head
        or "KERF=" in upper_head
        or "BEAM ON" in upper_head
    ):
        return "sheet_metal_laser"
    return "3_axis_mill"


def _resolve_plunge_limit(text: str, material: str | None) -> tuple[float, str]:
    """Return (max_plunge_feed_mm_min, material_class) for milling safety checks."""
    probe = material or ""
    if not probe:
        probe = "\n".join(text.splitlines()[:40])
    if _HARD_METAL_RE.search(probe):
        return _PLUNGE_LIMIT_HARD_MM_MIN, "steel_stainless_titanium"
    return _PLUNGE_LIMIT_SOFT_MM_MIN, "aluminum_plastic"


def _make_issue(
    category: str,
    message: str,
    *,
    line_number: int | None = None,
    gcode_line: str = "",
    nc_path: str = "",
    severity: str = "error",
) -> dict[str, Any]:
    return ThirdPartyValidationIssue(
        category=category,
        severity=severity,
        line_number=line_number,
        gcode_line=gcode_line,
        message=message,
        nc_path=nc_path,
    ).model_dump()


def _detect_camotics() -> str | None:
    return shutil.which("camotics-cli") or shutil.which("camotics")


def _run_rs274_syntax_check(text: str, norm_process: str) -> str | None:
    """Run LinuxCNC `rs274` syntax check when available; returns error detail or None."""
    rs274_bin = shutil.which("rs274")
    if not rs274_bin:
        return None

    is_lathe = norm_process == "2_axis_lathe"
    is_3plus2 = norm_process == "3plus2_indexed_5axis"
    tools: dict[int, float] = {}

    for m in re.finditer(r"\(TOOL:\s*T(\d+)\s+D([\d.]+)", text, re.IGNORECASE):
        tn = int(m.group(1))
        if tn > 0:
            tools[tn] = float(m.group(2))

    cleaned: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s == "%":
            continue
        if s.startswith("("):
            cleaned.append(s)
            continue

        code_part = re.sub(r"\([^)]*\)", "", s).split(";")[0].strip()
        upper = code_part.upper()

        for tm in re.finditer(r"\bT(\d+)\b", upper):
            tn = int(tm.group(1))
            if is_lathe and tn >= 100:
                tn = tn // 100
            if tn > 0:
                tools.setdefault(tn, 6.0)

        if re.search(r"\bM0?29\b", upper):
            cleaned.append(f"(FANUC_TAP_PREP: {s})")
            continue

        if re.search(r"\b(G68\.2|G53\.1|G69|G254|G255|M10|M11)\b", upper):
            cleaned.append(f"(TWP_CTRL: {s})")
            continue

        if is_3plus2 or re.search(r"\b(G68\.2|G53\.1|G254)\b", text.upper()):
            s_no_bc = re.sub(r"\b[BC]-?[\d.]+\b", "", code_part, flags=re.IGNORECASE).strip()
            if not s_no_bc or re.fullmatch(r"G0?0", s_no_bc.upper()):
                cleaned.append(f"(INDEX_ROTARY: {s})")
                continue
            cleaned.append(s_no_bc)
        else:
            cleaned.append(s)

    if not tools:
        tools[1] = 6.0

    tmp_root = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="zcam_rs274_", dir=tmp_root) as tmp:
        tmp_p = Path(tmp)
        ngc = tmp_p / "prog.ngc"
        tbl = tmp_p / "tool.tbl"
        out_canon = tmp_p / "canon.out"
        ngc.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        tbl_lines = [f"T{tn} P{tn} Z0.0 D{dia:.4f} ;" for tn, dia in sorted(tools.items())]
        tbl.write_text("\n".join(tbl_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [rs274_bin, "-t", str(tbl), "-n", "2", "-g", str(ngc), str(out_canon)],
            cwd=str(tmp_p),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        stderr_low = proc.stderr.lower()
        if proc.returncode != 0 or "error" in stderr_low:
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return out[-400:] if out else f"rs274 exited with code {proc.returncode}"
    return None


def _run_camotics_headless(
    camotics_bin: str,
    nc_file: Path,
    artifacts_dir: str | Path | None,
) -> tuple[str | None, str | None]:
    """Run CAMotics CLI headlessly when installed; returns (artifact_path, warning)."""
    target_dir = (
        Path(artifacts_dir) / "third_party"
        if artifacts_dir is not None
        else Path(tempfile.mkdtemp(prefix="zerocam_camotics_"))
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    proj_path = target_dir / f"{nc_file.stem}.camotics"
    stl_out = target_dir / f"{nc_file.stem}_camotics.stl"
    project_cfg = {
        "units": "metric",
        "resolution-mode": "medium",
        "tools": {},
        "workpiece": {"automatic": True, "margin": 2.0},
        "files": [str(nc_file.resolve())],
    }
    proj_path.write_text(json.dumps(project_cfg, indent=2), encoding="utf-8")

    try:
        proc = subprocess.run(
            [camotics_bin, str(proj_path), f"--export-stl={stl_out}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except Exception as exc:
        return str(proj_path), f"CAMotics invocation failed: {exc}"

    log_path = target_dir / f"{nc_file.stem}_camotics.log"
    log_path.write_text(
        f"returncode={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        return str(log_path), f"CAMotics exited with code {proc.returncode}"
    return str(stl_out if stl_out.is_file() else log_path), None


def _validate_arc_move(
    gcode: gcodes.GCodeArcMove,
    machine: Machine,
    pos_before: dict[str, float],
) -> tuple[float | None, str | None]:
    """Validate arc parameters and center-to-endpoint radius match in active plane."""
    params = gcode.get_param_dict()
    param_keys = set(params.keys())
    has_ijk = bool(param_keys & {"I", "J", "K"})
    has_r = "R" in param_keys

    if has_ijk and has_r:
        return None, f"{gcode.word}: both IJK offsets and R radius specified"
    if not has_ijk and not has_r:
        return None, f"{gcode.word}: missing I/J/K center offsets or R radius"

    plane = machine.mode.plane_selection
    if isinstance(plane, gcodes.GCodeSelectZXPlane):
        a1, a2, o1, o2 = "Z", "X", "K", "I"
    elif isinstance(plane, gcodes.GCodeSelectYZPlane):
        a1, a2, o1, o2 = "Y", "Z", "J", "K"
    else:
        a1, a2, o1, o2 = "X", "Y", "I", "J"

    s1 = float(pos_before.get(a1, 0.0))
    s2 = float(pos_before.get(a2, 0.0))
    is_incremental = isinstance(machine.mode.distance, gcodes.GCodeIncrementalDistanceMode)
    if is_incremental:
        e1 = s1 + float(params.get(a1, 0.0))
        e2 = s2 + float(params.get(a2, 0.0))
    else:
        e1 = float(params.get(a1, s1))
        e2 = float(params.get(a2, s2))

    if has_r:
        r_val = float(params["R"])
        if abs(r_val) < 1e-6:
            return None, f"{gcode.word}: zero R radius"
        chord = math.hypot(e1 - s1, e2 - s2)
        if chord < 1e-6:
            return None, f"{gcode.word}: R-format arc cannot have identical start and end ({a1}={e1:.3f}, {a2}={e2:.3f})"
        if chord > 2.0 * abs(r_val) + _ARC_TOLERANCE_MM:
            return None, f"{gcode.word}: arc chord {chord:.4f}mm exceeds 2*|R| ({2.0 * abs(r_val):.4f}mm)"
        return 0.0, None

    abs_ijk = isinstance(machine.mode.arc_ijk_distance, gcodes.GCodeAbsoluteArcDistanceMode)
    if abs_ijk:
        c1 = float(params.get(o1, s1))
        c2 = float(params.get(o2, s2))
    else:
        c1 = s1 + float(params.get(o1, 0.0))
        c2 = s2 + float(params.get(o2, 0.0))

    r_start = math.hypot(s1 - c1, s2 - c2)
    r_end = math.hypot(e1 - c1, e2 - c2)
    if r_start < 1e-6 or r_end < 1e-6:
        return None, f"{gcode.word}: degenerate zero-radius arc (r_start={r_start:.4f}, r_end={r_end:.4f})"

    radius_err = abs(r_start - r_end)
    if radius_err > _ARC_TOLERANCE_MM:
        return radius_err, (
            f"{gcode.word}: arc radius mismatch r_start={r_start:.4f}mm vs r_end={r_end:.4f}mm "
            f"(delta={radius_err:.4f}mm > {_ARC_TOLERANCE_MM:.2f}mm)"
        )
    return radius_err, None


def _is_retract_safe(
    machine: Machine,
    *,
    is_lathe: bool,
    home_retracted: bool,
    max_cut_x: float,
) -> tuple[bool, str]:
    if home_retracted:
        return True, ""
    cur_z = float(machine.pos.Z)
    cur_x = float(machine.pos.X)
    is_zx = is_lathe or isinstance(machine.mode.plane_selection, gcodes.GCodeSelectZXPlane)
    if is_zx:
        if cur_z >= _LATHE_SAFE_Z_MM:
            return True, ""
        if max_cut_x > 0.0 and cur_x >= max_cut_x + _LATHE_SAFE_Z_MM:
            return True, ""
        return False, f"lathe tool not retracted clear before tool change/end (X={cur_x:.3f}, Z={cur_z:.3f})"
    if cur_z >= _MILL_SAFE_Z_MM:
        return True, ""
    return False, f"Z={cur_z:.3f}mm below safe clearance {_MILL_SAFE_Z_MM:.1f}mm"


def _extract_dialect_extension(block: Any) -> tuple[bool, bool, dict[str, float]]:
    """Detect Fanuc/Haas M29 rigid-tap prep or G84/G74 rigid-tapping cycle words not modeled in pygcode.Machine."""
    has_m29 = False
    has_tap_cycle = False
    word_map: dict[str, float] = {}
    for w in getattr(block, "words", ()):
        if w.letter == "M" and int(round(float(w.value))) == 29:
            has_m29 = True
        elif w.letter == "G" and int(round(float(w.value))) in (74, 84) and abs(float(w.value) - round(float(w.value))) < 1e-6:
            has_tap_cycle = True
        elif w.letter in ("X", "Y", "Z", "R", "Q", "P", "F", "S"):
            word_map[w.letter] = float(w.value)
    return has_m29, has_tap_cycle, word_map


def check_finish_arc_leadin_leadout(nc_source: str | Path) -> dict[str, Any]:
    """Check finish wall / finish outer profile operations for tangential G02/G03 lead-in and lead-out arcs."""
    if isinstance(nc_source, Path) or (isinstance(nc_source, str) and "\n" not in nc_source and Path(nc_source).is_file()):
        text = Path(nc_source).read_text(encoding="utf-8", errors="replace")
    else:
        text = str(nc_source)

    details: list[dict[str, Any]] = []
    cur_op: str | None = None
    cur_op_line: int = 0
    cur_moves: list[str] = []  # sequence of "ARC" / "LIN" for XY cutting moves at cutting depth
    cur_z = 50.0
    motion = "G00"

    def _flush() -> None:
        if cur_op is None:
            return
        has_in = bool(cur_moves) and ("ARC" in cur_moves[:2])
        has_out = bool(cur_moves) and ("ARC" in cur_moves[-2:])
        details.append(
            {
                "operation": cur_op,
                "line_number": cur_op_line,
                "xy_cut_moves": len(cur_moves),
                "has_arc_leadin": has_in,
                "has_arc_leadout": has_out,
                "passed": has_in and has_out,
            }
        )

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped == "%":
            continue

        m_op = _OP_COMMENT_RE.search(stripped)
        if m_op:
            _flush()
            op_name = m_op.group(1).strip()
            if _FINISH_WALL_OP_RE.search(op_name):
                cur_op = op_name
                cur_op_line = lineno
                cur_moves = []
            else:
                cur_op = None
            continue

        if cur_op is None:
            continue

        try:
            parsed = Line(stripped)
        except Exception:
            continue
        block = parsed.block
        if block is None:
            continue

        words = {w.letter: float(w.value) for w in block.words if w.letter not in ("G", "M")}
        for w in block.words:
            if w.letter == "G":
                gv = int(round(float(w.value)))
                if gv in (0, 1, 2, 3):
                    motion = f"G0{gv}"
            elif w.letter == "M" and int(round(float(w.value))) in (5, 6, 30, 2):
                _flush()
                cur_op = None
                break

        if cur_op is None:
            continue

        new_z = words.get("Z", cur_z)
        has_xy = ("X" in words) or ("Y" in words)
        if motion in ("G02", "G03") and has_xy and new_z <= 0.5:
            cur_moves.append("ARC")
        elif motion == "G01" and has_xy and new_z <= 0.5:
            cur_moves.append("LIN")
        cur_z = new_z

    _flush()
    missing = [d for d in details if not d["passed"]]
    return {
        "passed": len(missing) == 0,
        "operations_checked": len(details),
        "operations_with_arc_leadin": sum(1 for d in details if d["has_arc_leadin"]),
        "operations_with_arc_leadout": sum(1 for d in details if d["has_arc_leadout"]),
        "missing_operations": [d["operation"] for d in missing],
        "details": details,
    }


def _evaluate_threading_depths(
    thread_events: list[dict[str, Any]],
    drilled_holes: list[tuple[float, float, float]],
    target_thread_depth_mm: float | None,
) -> list[tuple[int | None, str, str]]:
    """Return list of (line_number, gcode_line, error_message) for shallow thread cuts."""
    errors: list[tuple[int | None, str, str]] = []
    for ev in thread_events:
        actual_depth = float(ev["max_depth_mm"])
        hx = float(ev["x"])
        hy = float(ev["y"])
        is_tap = bool(ev["is_tap"])
        is_thru = bool(ev["is_thru"])
        major_dia = float(ev.get("major_dia_mm") or 0.0)
        flute_len = float(ev.get("flute_length_mm") or 0.0)
        comment_depth = float(ev.get("comment_depth_mm") or 0.0)

        pilot_depth = 0.0
        for dx_h, dy_h, d_depth in drilled_holes:
            if math.hypot(hx - dx_h, hy - dy_h) <= 2.5:
                pilot_depth = max(pilot_depth, d_depth)

        req_depth = 0.0
        if target_thread_depth_mm is not None and target_thread_depth_mm > 0.0:
            req_depth = float(target_thread_depth_mm)
            min_allowed = req_depth - 1.0 if req_depth >= 5.0 else req_depth * 0.85
        elif comment_depth > 0.0:
            req_depth = comment_depth
            min_allowed = req_depth * 0.85
        elif is_thru and pilot_depth > 0.0:
            req_depth = min(pilot_depth, flute_len) if (not is_tap and flute_len > 0.0) else pilot_depth
            min_allowed = req_depth * 0.80
        elif pilot_depth >= 8.0:
            if is_tap:
                req_depth = pilot_depth
                min_allowed = min(pilot_depth * 0.75, max(2.0 * major_dia, pilot_depth * 0.60))
            else:
                cap = min(pilot_depth, flute_len) if flute_len > 0.0 else pilot_depth
                req_depth = min(cap, 2.5 * major_dia) if major_dia > 0.0 else cap
                min_allowed = min(req_depth * 0.80, cap - 1.0)
        elif is_thru:
            req_depth = max(8.0, 2.0 * major_dia)
            min_allowed = max(5.0, 1.5 * major_dia)
        else:
            continue

        if actual_depth + 1e-6 < min_allowed:
            kind = "G84 rigid tap" if is_tap else "Thread-mill"
            errors.append(
                (
                    ev.get("line_number"),
                    str(ev.get("gcode_line", "")),
                    (
                        f"{kind} at ({hx:.2f}, {hy:.2f}) stopped shallow at Z=-{actual_depth:.3f}mm "
                        f"(required >= {min_allowed:.2f}mm for target depth {req_depth:.2f}mm)"
                    ),
                )
            )
    return errors


def validate_gcode_third_party(
    nc_path: str | Path,
    *,
    process: str | None = None,
    material: str | None = None,
    target_thread_depth_mm: float | None = None,
    require_finish_arc_leadin: bool = False,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Independently parse and validate an `.nc` file using pygcode (plus CAMotics if installed)."""
    nc_file = Path(nc_path)
    if not nc_file.is_file():
        raise FileNotFoundError(f"G-code file not found: {nc_file}")

    raw_bytes = nc_file.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    norm_process = _normalize_process(nc_file, text, process)
    is_lathe = norm_process == "2_axis_lathe"
    is_laser = norm_process == "sheet_metal_laser"
    is_mill = norm_process == "3_axis_mill"
    plunge_limit, material_class = _resolve_plunge_limit(text, material)

    machine = Machine()
    blocks_parsed = 0
    arc_count = 0
    max_arc_err = 0.0

    parse_errors: list[dict[str, Any]] = []
    modal_errors: list[dict[str, Any]] = []
    arc_errors: list[dict[str, Any]] = []
    safety_errors: list[dict[str, Any]] = []
    feed_errors: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    def _record(bucket: list[dict[str, Any]], category: str, msg: str, lineno: int | None, raw: str) -> None:
        item = _make_issue(
            category,
            msg,
            line_number=lineno,
            gcode_line=raw,
            nc_path=str(nc_file),
        )
        bucket.append(item)
        issues.append(item)

    tool_changes_seen = 0
    any_motion_seen = False
    home_retracted = False
    max_cut_x = 0.0
    saw_program_end = False
    saw_g99_in_lathe = False
    lathe_g99_reported = False

    # Plunge safety state
    track_x = 0.0
    track_y = 0.0
    track_z = 50.0
    high_feed_retract_val = 0.0
    modal_g84_active = False
    g84_r_plane = 3.0
    g84_z_bot = 0.0
    m29_spindle_ready = False

    # Thread depth verification state
    drilled_holes: list[tuple[float, float, float]] = []
    thread_events: list[dict[str, Any]] = []
    cur_tool_flute_len = 0.0
    in_thread_op = False
    thread_op_is_thru = False
    thread_op_major_dia = 0.0
    thread_op_comment_depth = 0.0
    cur_thread_hole: dict[str, Any] | None = None

    def _flush_thread_hole() -> None:
        nonlocal cur_thread_hole
        if cur_thread_hole is not None and cur_thread_hole["max_depth_mm"] > 0.0:
            thread_events.append(cur_thread_hole)
        cur_thread_hole = None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        raw_clean = raw_line.rstrip("\r\n")
        stripped = raw_clean.strip()
        if not stripped or stripped == "%":
            continue

        # Track tool/op comments for threading verification
        m_flute = _TOOL_FLUTE_LEN_RE.search(stripped)
        if m_flute:
            cur_tool_flute_len = float(m_flute.group(1))
        m_op = _OP_COMMENT_RE.search(stripped)
        if m_op:
            _flush_thread_hole()
            op_txt = m_op.group(1)
            op_up = op_txt.upper()
            in_thread_op = ("THREAD" in op_up) or ("RIGID TAP" in op_up) or ("TAPPING" in op_up) or bool(re.search(r"\bTAP\b", op_up))
            thread_op_is_thru = ("THRU" in op_up) or ("THROUGH" in op_up)
            m_dia = _THREAD_METRIC_RE.search(op_txt)
            thread_op_major_dia = float(m_dia.group(1)) if m_dia else 0.0
            m_dep = _THREAD_DEPTH_RE.search(op_txt)
            thread_op_comment_depth = float(m_dep.group(1) or m_dep.group(2)) if m_dep else 0.0

        # Handle Fanuc/Haas 3+2 TWP / rotary brake / B,C index lines cleanly for pygcode
        if norm_process == "3plus2_indexed_5axis" or re.search(r"\b(G68\.2|G53\.1|G69|G254|G255|M10|M11)\b", stripped.upper()):
            up_line = stripped.upper()
            if re.search(r"\b(G68\.2|G53\.1|G69|G254|G255|M10|M11)\b", up_line):
                blocks_parsed += 1
                continue
            stripped_no_bc = re.sub(r"\b[BC][+-]?[\d.]+\b", "", stripped, flags=re.IGNORECASE).strip()
            if not stripped_no_bc or re.fullmatch(r"G0?0", stripped_no_bc.upper()):
                blocks_parsed += 1
                continue
            raw_clean = stripped_no_bc

        try:
            parsed_line = Line(raw_clean)
        except AssertionError as exc:
            msg = str(exc)
            if "cannot be in the same block" in msg:
                _record(modal_errors, "modal_conflict", msg, lineno, raw_clean)
            else:
                _record(parse_errors, "parse_error", f"{type(exc).__name__}: {msg}", lineno, raw_clean)
            continue
        except Exception as exc:
            _record(parse_errors, "parse_error", f"{type(exc).__name__}: {exc}", lineno, raw_clean)
            continue

        block = parsed_line.block
        if block is None or (not block.gcodes and not block.modal_params):
            continue

        blocks_parsed += 1
        has_explicit_f = any(w.letter == "F" for w in block.words)
        has_m29, has_g84, ext_words = _extract_dialect_extension(block)

        # Cancel modal G84 if G80 or another motion G-code is present
        has_other_motion = any(
            isinstance(g, (gcodes.GCodeMotion, gcodes.GCodeCancelCannedCycle))
            for g in block.gcodes
        )
        if has_other_motion and not has_g84:
            modal_g84_active = False

        # Handle Fanuc M29 rigid-tap prep block cleanly
        if has_m29:
            for g in block.gcodes:
                try:
                    g.process(machine)
                except Exception as exc:
                    _record(modal_errors, "modal_error", f"{type(exc).__name__}: {exc}", lineno, raw_clean)
            m29_spindle_ready = True
            continue

        # Handle Fanuc/Haas G84 rigid-tapping block (and modal G84 repetitions) cleanly
        if has_g84 or (modal_g84_active and any(k in ext_words for k in ("X", "Y", "Z"))):
            modal_g84_active = True
            for g in block.gcodes:
                try:
                    g.process(machine)
                except Exception as exc:
                    _record(modal_errors, "modal_error", f"{type(exc).__name__}: {exc}", lineno, raw_clean)
            feed_val = float(machine.mode.feed_rate.word.value) if machine.mode.feed_rate else ext_words.get("F", 0.0)
            if feed_val <= 0.0:
                _record(feed_errors, "invalid_feedrate", f"Rigid tapping G84 has non-positive feedrate F={feed_val}", lineno, raw_clean)
            spindle_active = m29_spindle_ready or isinstance(machine.mode.spindle, gcodes.GCodeStartSpindle)
            if not is_laser and not spindle_active:
                _record(safety_errors, "spindle_off_cut", "Rigid tapping G84 executed while spindle is off (missing M03/M04/M29)", lineno, raw_clean)
            if "R" in ext_words:
                g84_r_plane = ext_words["R"]
            if "Z" in ext_words:
                g84_z_bot = ext_words["Z"]
            is_inc = isinstance(machine.mode.distance, gcodes.GCodeIncrementalDistanceMode)
            tx = (track_x + ext_words["X"]) if (is_inc and "X" in ext_words) else ext_words.get("X", track_x)
            ty = (track_y + ext_words["Y"]) if (is_inc and "Y" in ext_words) else ext_words.get("Y", track_y)
            tz_bot = (track_z + g84_z_bot) if (is_inc and "Z" in ext_words) else g84_z_bot
            any_motion_seen = True
            track_x, track_y, track_z = tx, ty, g84_r_plane
            machine.pos.values["X"] = tx
            machine.pos.values["Y"] = ty
            machine.pos.values["Z"] = g84_r_plane
            if g84_r_plane < _MILL_SAFE_Z_MM:
                home_retracted = False
            if tz_bot < 0.0:
                line_up = raw_clean.upper()
                m_dia_ln = _THREAD_METRIC_RE.search(raw_clean)
                thread_events.append(
                    {
                        "line_number": lineno,
                        "gcode_line": raw_clean,
                        "x": tx,
                        "y": ty,
                        "max_depth_mm": abs(tz_bot),
                        "is_tap": True,
                        "is_thru": thread_op_is_thru or ("THRU" in line_up) or ("THROUGH" in line_up),
                        "major_dia_mm": float(m_dia_ln.group(1)) if m_dia_ln else thread_op_major_dia,
                        "flute_length_mm": cur_tool_flute_len,
                        "comment_depth_mm": thread_op_comment_depth,
                    }
                )
            continue

        try:
            eff_gcodes = machine.block_modal_gcodes(block)
        except Exception as exc:
            _record(modal_errors, "modal_error", f"{type(exc).__name__}: {exc}", lineno, raw_clean)
            continue

        block_is_home_retract = any(isinstance(g, _HOME_RETRACT_TYPES) for g in eff_gcodes)

        for gcode in eff_gcodes:
            if isinstance(gcode, gcodes.GCodeCannedCycleReturnToR) and (
                is_lathe or isinstance(machine.mode.plane_selection, gcodes.GCodeSelectZXPlane)
            ):
                saw_g99_in_lathe = True
            if isinstance(gcode, gcodes.GCodeUnitsPerRevolution):
                saw_g99_in_lathe = False

            if isinstance(gcode, gcodes.GCodeFeedRate):
                f_set = float(gcode.word.value)
                if f_set <= plunge_limit:
                    high_feed_retract_val = 0.0

            if isinstance(gcode, gcodes.GCodeToolChange):
                _flush_thread_hole()
                high_feed_retract_val = 0.0
                m29_spindle_ready = False
                if tool_changes_seen >= 1 or any_motion_seen:
                    safe, reason = _is_retract_safe(
                        machine,
                        is_lathe=is_lathe,
                        home_retracted=home_retracted,
                        max_cut_x=max_cut_x,
                    )
                    if not safe:
                        _record(
                            safety_errors,
                            "unsafe_tool_change",
                            f"M06 tool change without safe retract: {reason}",
                            lineno,
                            raw_clean,
                        )
                tool_changes_seen += 1

            elif isinstance(gcode, _CUTTING_MOTION_TYPES):
                feed_val = float(machine.mode.feed_rate.word.value) if machine.mode.feed_rate else 0.0
                if feed_val <= 0.0:
                    _record(
                        feed_errors,
                        "invalid_feedrate",
                        f"Cutting move {gcode.word} has non-positive feedrate F={feed_val}",
                        lineno,
                        raw_clean,
                    )
                elif (
                    is_lathe
                    and saw_g99_in_lathe
                    and not lathe_g99_reported
                    and isinstance(machine.mode.feed_rate_mode, gcodes.GCodeUnitsPerMinuteMode)
                    and feed_val < 1.0
                ):
                    lathe_g99_reported = True
                    _record(
                        modal_errors,
                        "modal_feed_mismatch",
                        (
                            f"Fanuc G99 used in G18 lathe without RS-274NGC G95 (feed-per-rev); "
                            f"machine remains in G94 mm/min with F={feed_val}"
                        ),
                        lineno,
                        raw_clean,
                    )

                spindle_active = isinstance(machine.mode.spindle, gcodes.GCodeStartSpindle)
                if not is_laser and not spindle_active:
                    _record(
                        safety_errors,
                        "spindle_off_cut",
                        f"Cutting move {gcode.word} executed while spindle is off (missing M03/M04)",
                        lineno,
                        raw_clean,
                    )

                if isinstance(gcode, gcodes.GCodeArcMove):
                    arc_count += 1
                    pos_before = dict(machine.pos.values)
                    rad_err, arc_err_msg = _validate_arc_move(gcode, machine, pos_before)
                    if rad_err is not None:
                        max_arc_err = max(max_arc_err, rad_err)
                    if arc_err_msg is not None:
                        _record(arc_errors, "arc_error", arc_err_msg, lineno, raw_clean)

            elif isinstance(gcode, _STOPPING_TYPES):
                _flush_thread_hole()
                saw_program_end = True
                spindle_stopped = machine.mode.spindle is None or isinstance(
                    machine.mode.spindle, gcodes.GCodeStopSpindle
                )
                if not spindle_stopped:
                    _record(
                        safety_errors,
                        "spindle_on_at_end",
                        f"Program end {gcode.word} reached with spindle/beam still on (missing M05)",
                        lineno,
                        raw_clean,
                    )
                coolant_off = machine.mode.coolant is None or isinstance(
                    machine.mode.coolant, gcodes.GCodeCoolantOff
                )
                if not coolant_off:
                    _record(
                        safety_errors,
                        "coolant_on_at_end",
                        f"Program end {gcode.word} reached with coolant still on (missing M09)",
                        lineno,
                        raw_clean,
                    )
                if any_motion_seen:
                    safe, reason = _is_retract_safe(
                        machine,
                        is_lathe=is_lathe,
                        home_retracted=home_retracted,
                        max_cut_x=max_cut_x,
                    )
                    if not safe:
                        _record(
                            safety_errors,
                            "unsafe_program_end",
                            f"Program end {gcode.word} reached without safe retract: {reason}",
                            lineno,
                            raw_clean,
                        )

            prev_x, prev_y, prev_z = track_x, track_y, track_z
            try:
                gcode.process(machine)
            except Exception as exc:
                _record(modal_errors, "modal_error", f"{type(exc).__name__}: {exc}", lineno, raw_clean)
                break

            if isinstance(gcode, _HOME_RETRACT_TYPES):
                home_retracted = True
                track_z = 50.0
            elif isinstance(gcode, gcodes.GCodeMotion) and not isinstance(
                gcode, (gcodes.GCodeDwell, gcodes.GCodeCancelCannedCycle)
            ):
                any_motion_seen = True
                new_x = float(machine.pos.X)
                new_y = float(machine.pos.Y)
                new_z = float(machine.pos.Z)

                if block_is_home_retract:
                    home_retracted = True
                    track_z = 50.0
                else:
                    # Plunge-feedrate safety check on milling G01 moves
                    if is_mill and isinstance(gcode, gcodes.GCodeLinearMove):
                        feed_now = float(machine.mode.feed_rate.word.value) if machine.mode.feed_rate else 0.0
                        dz = new_z - prev_z
                        dxy = math.hypot(new_x - prev_x, new_y - prev_y)
                        if dz > 1e-6:
                            if feed_now > plunge_limit:
                                high_feed_retract_val = feed_now
                        elif dz < -1e-6 and new_z <= 0.5:
                            is_vert = dxy < 1e-3
                            eff_z_feed = feed_now if is_vert else feed_now * (abs(dz) / math.hypot(dxy, abs(dz)))
                            if not has_explicit_f and high_feed_retract_val > plunge_limit and (is_vert or eff_z_feed > plunge_limit):
                                _record(
                                    feed_errors,
                                    "unsafe_plunge_feed",
                                    (
                                        f"Downward G01 plunge to Z={new_z:.3f} omits explicit F after high-feed retract "
                                        f"(inherited modal F={feed_now:.1f} > {plunge_limit:.1f} mm/min for {material_class})"
                                    ),
                                    lineno,
                                    raw_clean,
                                )
                            elif eff_z_feed > plunge_limit:
                                _record(
                                    feed_errors,
                                    "unsafe_plunge_feed",
                                    (
                                        f"Downward G01 plunge to Z={new_z:.3f} effective Z feed {eff_z_feed:.1f} mm/min "
                                        f"(F={feed_now:.1f}) exceeds {plunge_limit:.1f} mm/min limit for {material_class}"
                                    ),
                                    lineno,
                                    raw_clean,
                                )

                    # Track drilled holes (G81/G83) and helical thread-milling depth
                    if is_mill and isinstance(gcode, gcodes.GCodeCannedCycle):
                        c_params = gcode.get_param_dict()
                        z_cycle = float(c_params.get("Z", new_z))
                        if z_cycle < 0.0:
                            drilled_holes.append((new_x, new_y, abs(z_cycle)))
                    if is_mill and in_thread_op:
                        if isinstance(gcode, gcodes.GCodeRapidMove) and new_z >= _MILL_SAFE_Z_MM:
                            _flush_thread_hole()
                        elif isinstance(gcode, (gcodes.GCodeLinearMove, gcodes.GCodeArcMove)) and new_z < 0.0:
                            if cur_thread_hole is None:
                                cx_h, cy_h = new_x, new_y
                                if isinstance(gcode, gcodes.GCodeArcMove):
                                    ap = gcode.get_param_dict()
                                    cx_h = prev_x + float(ap.get("I", 0.0))
                                    cy_h = prev_y + float(ap.get("J", 0.0))
                                cur_thread_hole = {
                                    "line_number": lineno,
                                    "gcode_line": raw_clean,
                                    "x": cx_h,
                                    "y": cy_h,
                                    "max_depth_mm": abs(new_z),
                                    "is_tap": False,
                                    "is_thru": thread_op_is_thru,
                                    "major_dia_mm": thread_op_major_dia,
                                    "flute_length_mm": cur_tool_flute_len,
                                    "comment_depth_mm": thread_op_comment_depth,
                                }
                            else:
                                cur_thread_hole["max_depth_mm"] = max(cur_thread_hole["max_depth_mm"], abs(new_z))

                    track_x, track_y, track_z = new_x, new_y, new_z
                    is_zx = is_lathe or isinstance(machine.mode.plane_selection, gcodes.GCodeSelectZXPlane)
                    safe_threshold = _LATHE_SAFE_Z_MM if is_zx else _MILL_SAFE_Z_MM
                    if new_z < safe_threshold:
                        home_retracted = False
                    if is_zx and isinstance(gcode, _CUTTING_MOTION_TYPES):
                        max_cut_x = max(max_cut_x, new_x)

    _flush_thread_hole()

    if is_mill and thread_events:
        for t_line, t_raw, t_msg in _evaluate_threading_depths(
            thread_events, drilled_holes, target_thread_depth_mm
        ):
            _record(safety_errors, "shallow_thread_depth", t_msg, t_line, t_raw)

    finish_arc_summary = check_finish_arc_leadin_leadout(text) if is_mill else {
        "passed": True,
        "operations_checked": 0,
        "operations_with_arc_leadin": 0,
        "operations_with_arc_leadout": 0,
        "missing_operations": [],
        "details": [],
    }
    if is_mill and require_finish_arc_leadin and not finish_arc_summary["passed"]:
        for det in finish_arc_summary["details"]:
            if not det["passed"]:
                _record(
                    arc_errors,
                    "missing_finish_arc_leadin",
                    (
                        f"Finish operation '{det['operation']}' missing tangential G02/G03 "
                        f"lead-in ({det['has_arc_leadin']}) or lead-out ({det['has_arc_leadout']})"
                    ),
                    det["line_number"],
                    f"(OP: {det['operation']})",
                )

    if not saw_program_end:
        _record(
            safety_errors,
            "missing_program_end",
            "Program does not terminate with M30 or M02",
            None,
            "",
        )

    rs274_err = _run_rs274_syntax_check(text, norm_process)
    if rs274_err is not None:
        _record(
            parse_errors,
            "rs274_syntax_error",
            f"LinuxCNC rs274 rejected G-code: {rs274_err}",
            None,
            "",
        )

    camotics_bin = _detect_camotics()
    camotics_available = camotics_bin is not None
    camotics_artifact_path: str | None = None
    if camotics_bin is not None:
        camotics_artifact_path, camotics_warn = _run_camotics_headless(
            camotics_bin, nc_file, artifacts_dir
        )
        if camotics_warn:
            issues.append(
                _make_issue(
                    "camotics_warning",
                    camotics_warn,
                    nc_path=str(nc_file),
                    severity="warning",
                )
            )

    error_count = (
        len(parse_errors)
        + len(modal_errors)
        + len(arc_errors)
        + len(safety_errors)
        + len(feed_errors)
    )
    engine = "camotics+pygcode" if camotics_available else "pygcode"

    return ThirdPartyValidationResult(
        passed=(error_count == 0),
        engine=engine,
        pygcode_version=str(getattr(pygcode, "__version__", "unknown")),
        camotics_available=camotics_available,
        camotics_artifact_path=camotics_artifact_path,
        process=norm_process,
        material_class=material_class,
        plunge_feed_limit_mm_min=plunge_limit,
        nc_path=str(nc_file),
        sha256=sha256,
        blocks_parsed=blocks_parsed,
        arc_count=arc_count,
        max_arc_radius_error_mm=round(max_arc_err, 6),
        parse_errors=parse_errors,
        modal_errors=modal_errors,
        arc_errors=arc_errors,
        safety_errors=safety_errors,
        feed_errors=feed_errors,
        finish_arc_leadin=finish_arc_summary,
        issues=issues,
    ).model_dump()


def validate_all_nc_files(
    nc_paths: Sequence[str | Path],
    *,
    process: str | None = None,
    processes: Mapping[str | Path, str] | None = None,
    material: str | None = None,
    target_thread_depth_mm: float | None = None,
    require_finish_arc_leadin: bool = False,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a sequence of `.nc` files via third-party parser and aggregate summary."""
    results: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []

    for raw_path in nc_paths:
        p = Path(raw_path)
        proc_hint = process
        if processes is not None:
            proc_hint = (
                processes.get(raw_path)
                or processes.get(p)
                or processes.get(str(p))
                or processes.get(p.name)
                or process
            )
        res = validate_gcode_third_party(
            p,
            process=proc_hint,
            material=material,
            target_thread_depth_mm=target_thread_depth_mm,
            require_finish_arc_leadin=require_finish_arc_leadin,
            artifacts_dir=artifacts_dir,
        )
        results.append(res)
        all_issues.extend(res["issues"])

    camotics_available = _detect_camotics() is not None
    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    max_arc_err = max((float(r["max_arc_radius_error_mm"]) for r in results), default=0.0)

    return {
        "passed": failed_count == 0,
        "engine": "camotics+pygcode" if camotics_available else "pygcode",
        "pygcode_version": str(getattr(pygcode, "__version__", "unknown")),
        "camotics_available": camotics_available,
        "file_count": len(results),
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_blocks_parsed": sum(int(r["blocks_parsed"]) for r in results),
        "total_arcs": sum(int(r["arc_count"]) for r in results),
        "max_arc_radius_error_mm": round(max_arc_err, 6),
        "files": results,
        "issues": all_issues,
    }


__all__ = [
    "ThirdPartyValidationIssue",
    "ThirdPartyValidationResult",
    "check_finish_arc_leadin_leadout",
    "validate_all_nc_files",
    "validate_gcode_third_party",
]
