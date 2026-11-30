"""Strict independent RS-274 G-code parser for Zero-CAM Module D verification."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from zerocam.models import VerificationErrorCode, VerificationIssue

VALID_WORD_LETTERS = frozenset("ABCDFGHIJKLMNOPQRSTUVWXYZ")
VALID_G_CODES = frozenset(
    {
        0, 1, 2, 3, 4, 7, 8, 10, 17, 18, 19, 20, 21, 28, 30, 33,
        40, 41, 42, 43, 44, 49, 50, 53, 54, 55, 56, 57, 58, 59,
        69, 70, 71, 72, 73, 74, 76, 80, 81, 82, 83, 84, 85,
        90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 254, 255,
    }
)
VALID_FRACTIONAL_G_CODES = frozenset({33.1, 53.1, 68.2})
VALID_M_CODES = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 19, 29, 30, 98, 99})

MOTION_G_CODES = frozenset({0, 1, 2, 3, 33, 73, 74, 80, 81, 82, 83, 84, 85})
PLANE_G_CODES = frozenset({17, 18, 19})
DISTANCE_G_CODES = frozenset({90, 91})
UNITS_G_CODES = frozenset({20, 21})

_WORD_TOKEN_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+(?:\.\d*)?|\.\d+))")
_TOOL_COMMENT_RE = re.compile(r"(?i)\bT(\d+)\b")
_DIA_COMMENT_RE = re.compile(r"(?i)(?:D(?:IA)?\s*=?\s*|DIAMETER\s*=?\s*)(\d+(?:\.\d+)?)")
_MM_DIA_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*mm\b")
_FLUTES_COMMENT_RE = re.compile(r"(?i)(?:FLUTES?\s*=\s*|(?<=[\s:])Z)(\d+)\b")
_STICKOUT_COMMENT_RE = re.compile(r"(?i)STICKOUT\s*=?\s*(\d+(?:\.\d+)?)")
_FLUTE_LEN_COMMENT_RE = re.compile(r"(?i)FLUTE_LEN(?:GTH)?\s*=?\s*(\d+(?:\.\d+)?)")
_MAT_COMMENT_RE = re.compile(r"(?i)MATERIAL\s*:\s*([A-Za-z0-9_.-]+)")
_OP_COMMENT_RE = re.compile(r"(?i)(?:OP|OPERATION)\s*:\s*([A-Za-z0-9_.\- ]+)")


class GCodeSyntaxError(ValueError):
    """Raised when strict parsing encounters an unparseable RS-274 line."""

    def __init__(self, issue: VerificationIssue) -> None:
        super().__init__(issue.message)
        self.issue = issue


@dataclass
class ToolAnnotation:
    """Tool metadata inferred from G-code comments (e.g. `(TOOL: T1 D10.0 ...)`)."""

    tool_number: int
    diameter_mm: float | None = None
    flute_count: int | None = None
    stickout_mm: float | None = None
    flute_length_mm: float | None = None
    tool_type: str | None = None
    raw_comment: str = ""


@dataclass
class ParsedSegment:
    """Single expanded kinematic segment parsed from raw RS-274 G-code."""

    line_number: int
    gcode_line: str
    command: str
    move_type: Literal[
        "rapid",
        "linear",
        "arc_cw",
        "arc_ccw",
        "drill_plunge",
        "dwell",
        "tool_change",
    ]
    plane: str
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    i: float | None = None
    j: float | None = None
    k: float | None = None
    r: float | None = None
    feed: float = 0.0
    feed_mode: str = "G94"
    rpm: int = 0
    spindle_on: bool = False
    spindle_mode: str = "G97"
    tool_number: int = 1
    operation: str = ""
    is_finishing: bool = False
    is_canned_cycle: bool = False
    is_peck_rapid: bool = False
    dwell_sec: float = 0.0
    css_max_rpm: int | None = None
    lathe_diameter_mode: bool = True


@dataclass
class ParsedGCodeProgram:
    """Full result of strictly parsing an RS-274 NC file."""

    segments: list[ParsedSegment] = field(default_factory=list)
    syntax_errors: list[VerificationIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tool_annotations: dict[int, ToolAnnotation] = field(default_factory=dict)
    material_hint: str | None = None
    plane_modes_seen: set[str] = field(default_factory=set)
    line_count: int = 0
    gcode_sha256: str = ""
    max_rpm_commanded: int = 0
    tight_tolerance_hint: bool = False


def _extract_comments_and_code(
    raw_line: str,
    line_number: int,
) -> tuple[str, list[str], VerificationIssue | None]:
    """Split an NC line into stripped code and comments, rejecting nested parens per RS-274NGC."""
    comments: list[str] = []
    code_chars: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(raw_line)

    while i < n:
        ch = raw_line[i]
        if ch == ";" and depth == 0:
            rem = raw_line[i + 1 :].strip()
            if rem:
                comments.append(rem)
            break
        if ch == "(":
            if depth == 0:
                buf = []
                depth = 1
            else:
                issue = VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message="Nested parenthesis '(' inside G-code comment is invalid in RS-274NGC",
                    line_number=line_number,
                    gcode_line=raw_line.rstrip("\r\n"),
                )
                return "", comments, issue
        elif ch == ")":
            if depth == 0:
                issue = VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message="Unmatched closing parenthesis ')' in G-code line",
                    line_number=line_number,
                    gcode_line=raw_line.rstrip("\r\n"),
                )
                return "", comments, issue
            depth = 0
            comments.append("".join(buf).strip())
        else:
            if depth > 0:
                buf.append(ch)
            else:
                code_chars.append(ch)
        i += 1

    if depth != 0:
        issue = VerificationIssue(
            code=VerificationErrorCode.SYNTAX_ERROR,
            severity="error",
            message="Unclosed comment parenthesis '(' in G-code line",
            line_number=line_number,
            gcode_line=raw_line.rstrip("\r\n"),
        )
        return "", comments, issue

    return "".join(code_chars).strip(), comments, None


def _parse_comment_metadata(
    comment: str,
    active_tool: int,
    tool_annotations: dict[int, ToolAnnotation],
    material_hint: str | None,
    operation: str,
    is_finishing: bool,
) -> tuple[str | None, str, bool]:
    """Extract optional tool/material/operation hints from G-code comments."""
    if material_hint is None:
        m_mat = _MAT_COMMENT_RE.search(comment)
        if m_mat:
            material_hint = m_mat.group(1).strip()

    m_op = _OP_COMMENT_RE.search(comment)
    if m_op:
        operation = m_op.group(1).strip()
        op_upper = operation.upper()
        is_finishing = any(tok in op_upper for tok in ("FINISH", "SPRING", "SEMI_FINISH"))
    else:
        c_upper = comment.upper()
        if any(tok in c_upper for tok in ("FINISHING", "FINISH PASS", "SPRING PASS", "FINISH_WALL", "FINISH_FLOOR")):
            is_finishing = True
            if not operation:
                operation = comment.strip()
        elif any(tok in c_upper for tok in ("ROUGHING", "ROUGH PASS", "FACING", "POCKET", "CONTOUR", "DRILL", "CBORE")):
            if "ROUGH" in c_upper:
                is_finishing = False
            if not operation:
                operation = comment.strip()

    # Check explicit tool specs inside comment (e.g. "(TOOL: T1 D10.0 Z4 FLUTES=4 STICKOUT=35.0)")
    # Ignore operation header comments "(OP: ... D=12.0)" which appear before the next T# M06!
    if m_op is None:
        m_t = _TOOL_COMMENT_RE.search(comment)
        c_up = comment.upper()
        has_tool_keyword = c_up.startswith("TOOL") or (
            m_t is not None
            and any(kw in c_up for kw in ("TOOL", "ENDMILL", "DRILL", "FACE", "TAP", "STICKOUT", "FLUTE", "D=", "DIA"))
        ) or (
            m_t is not None and (_DIA_COMMENT_RE.search(comment) is not None or _MM_DIA_RE.search(comment) is not None)
        )

        if has_tool_keyword:
            t_num = int(m_t.group(1)) if m_t else active_tool
            ann = tool_annotations.get(t_num, ToolAnnotation(tool_number=t_num))
            m_d = _DIA_COMMENT_RE.search(comment)
            if m_d:
                ann.diameter_mm = float(m_d.group(1))
            elif ann.diameter_mm is None:
                m_mm = _MM_DIA_RE.search(comment)
                if m_mm:
                    ann.diameter_mm = float(m_mm.group(1))
            m_f = _FLUTES_COMMENT_RE.search(comment)
            if m_f:
                ann.flute_count = int(m_f.group(1))
            m_s = _STICKOUT_COMMENT_RE.search(comment)
            if m_s:
                ann.stickout_mm = float(m_s.group(1))
            m_fl = _FLUTE_LEN_COMMENT_RE.search(comment)
            if m_fl:
                ann.flute_length_mm = float(m_fl.group(1))
            if "DRILL" in c_up:
                ann.tool_type = "drill"
            elif "FACE" in c_up:
                ann.tool_type = "face_mill"
            elif "TAP" in c_up:
                ann.tool_type = "tap"
            elif "ENDMILL" in c_up or "MILL" in c_up:
                ann.tool_type = "endmill"
            ann.raw_comment = comment
            tool_annotations[t_num] = ann

    return material_hint, operation, is_finishing


def _tokenize_rs274_words(
    code: str,
    line_number: int,
    raw_line: str,
) -> tuple[list[tuple[str, float, str]], VerificationIssue | None]:
    """Strictly tokenize an RS-274 block into `(LETTER, float_value, raw_value)` tuples."""
    compact = re.sub(r"\s+", "", code)
    if not compact:
        return [], None

    # Allow leading O-word program identifier (e.g. O9001)
    words: list[tuple[str, float, str]] = []
    pos = 0
    n = len(compact)
    while pos < n:
        match = _WORD_TOKEN_RE.match(compact, pos)
        if not match:
            snippet = compact[pos : pos + 16]
            return [], VerificationIssue(
                code=VerificationErrorCode.SYNTAX_ERROR,
                severity="error",
                message=f"Invalid or unparseable RS-274 token near '{snippet}'",
                line_number=line_number,
                gcode_line=raw_line,
            )
        letter = match.group(1).upper()
        raw_val = match.group(2)
        if letter not in VALID_WORD_LETTERS:
            return [], VerificationIssue(
                code=VerificationErrorCode.SYNTAX_ERROR,
                severity="error",
                message=f"Unsupported RS-274 word address '{letter}'",
                line_number=line_number,
                gcode_line=raw_line,
            )
        try:
            fval = float(raw_val)
        except ValueError:
            return [], VerificationIssue(
                code=VerificationErrorCode.SYNTAX_ERROR,
                severity="error",
                message=f"Non-numeric value '{raw_val}' for word '{letter}'",
                line_number=line_number,
                gcode_line=raw_line,
            )
        words.append((letter, fval, raw_val))
        pos = match.end()

    return words, None


def _is_integer_code(val: float) -> bool:
    return abs(val - round(val)) < 1e-6


def parse_gcode_text(
    gcode_text: str,
    *,
    raise_on_error: bool = False,
    initial_position: tuple[float, float, float] = (0.0, 0.0, 50.0),
    default_plane: str = "G17",
) -> ParsedGCodeProgram:
    """Strictly parse raw RS-274 NC program text line by line.

    Maintains modal state (`G00`-`G03`, `G81`/`G83`/`G80`, `G90`/`G91`, `G17`/`G18`/`G19`,
    `G20`/`G21`, `G94`/`G95`/`G99`, `T#`, `M06`, `S#`, `F#`) and records `SYNTAX_ERROR`
    for malformed commands, unknown G/M codes, unclosed comments, or invalid arcs.
    """
    program = ParsedGCodeProgram(
        gcode_sha256=hashlib.sha256(gcode_text.encode("utf-8")).hexdigest(),
    )

    cx, cy, cz = initial_position
    modal_motion: str | None = "G00"
    abs_mode = True
    plane = default_plane
    unit_scale = 1.0  # 1.0 for G21 (mm), 25.4 for G20 (inch)
    feed_mode = "G94"
    spindle_mode = "G97"
    canned_return_mode = "G98"
    lathe_diameter_mode = True
    css_max_rpm: int | None = None
    spindle_rpm = 0
    spindle_on = False
    feed_val = 0.0
    selected_tool = 1
    active_tool = 1
    operation = ""
    is_finishing = False

    # Canned cycle modal memory
    canned_active: str | None = None
    canned_initial_z = cz
    canned_r = 2.0
    canned_z = 0.0
    canned_q = 0.0

    lines = gcode_text.splitlines()
    program.line_count = len(lines)

    def _record_syntax(issue: VerificationIssue) -> None:
        program.syntax_errors.append(issue)
        if raise_on_error:
            raise GCodeSyntaxError(issue)

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped == "%":
            continue

        code_part, comments, paren_err = _extract_comments_and_code(raw_line, idx)
        if paren_err is not None:
            _record_syntax(paren_err)
            continue

        for comment in comments:
            c_up = comment.upper()
            if (
                "TIGHT_TOLERANCE" in c_up
                or "TIGHT TOLERANCE" in c_up
                or "DEFLECTION_LIMIT=0.008" in c_up
            ):
                program.tight_tolerance_hint = True
            program.material_hint, operation, is_finishing = _parse_comment_metadata(
                comment,
                active_tool,
                program.tool_annotations,
                program.material_hint,
                operation,
                is_finishing,
            )

        if not code_part:
            continue

        words, tok_err = _tokenize_rs274_words(code_part, idx, stripped)
        if tok_err is not None:
            _record_syntax(tok_err)
            continue

        g_codes_line: list[int | float] = []
        m_codes_line: list[int] = []
        motion_seen_line: list[int | float] = []
        plane_seen_line: list[int] = []
        dist_seen_line: list[int] = []
        unit_seen_line: list[int] = []
        params: dict[str, float] = {}
        line_err: VerificationIssue | None = None

        for letter, val, raw_val in words:
            if letter == "O":
                continue
            if letter == "N":
                continue
            if letter == "G":
                frac_g = round(val, 1)
                if not _is_integer_code(val):
                    if frac_g in VALID_FRACTIONAL_G_CODES and abs(val - frac_g) < 1e-6:
                        g_codes_line.append(frac_g)
                        motion_seen_line.append(frac_g)
                        continue
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Unsupported fractional G-code 'G{raw_val}'",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                gcode_num = int(round(val))
                if gcode_num not in VALID_G_CODES:
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Unknown or unsupported G-code 'G{gcode_num:02d}'",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                g_codes_line.append(gcode_num)
                if gcode_num in MOTION_G_CODES:
                    motion_seen_line.append(gcode_num)
                elif gcode_num in PLANE_G_CODES:
                    plane_seen_line.append(gcode_num)
                elif gcode_num in DISTANCE_G_CODES:
                    dist_seen_line.append(gcode_num)
                elif gcode_num in UNITS_G_CODES:
                    unit_seen_line.append(gcode_num)
            elif letter == "M":
                if not _is_integer_code(val):
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Invalid M-code 'M{raw_val}'",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                mcode_num = int(round(val))
                if mcode_num not in VALID_M_CODES:
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Unknown or unsupported M-code 'M{mcode_num:02d}'",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                m_codes_line.append(mcode_num)
            elif letter == "F":
                if val < 0.0:
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Negative feedrate 'F{raw_val}' is invalid",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                params["F"] = val
            elif letter == "S":
                if val < 0.0:
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Negative spindle speed 'S{raw_val}' is invalid",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                params["S"] = val
            elif letter == "T":
                if val < 0.0 or not _is_integer_code(val):
                    line_err = VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Invalid tool number 'T{raw_val}'",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                    break
                params["T"] = val
            else:
                params[letter] = val

        if line_err is not None:
            _record_syntax(line_err)
            continue

        if len(motion_seen_line) > 1:
            _record_syntax(
                VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message=f"Conflicting motion G-codes on same line: {motion_seen_line}",
                    line_number=idx,
                    gcode_line=stripped,
                )
            )
            continue
        if len(plane_seen_line) > 1 or len(dist_seen_line) > 1 or len(unit_seen_line) > 1:
            _record_syntax(
                VerificationIssue(
                    code=VerificationErrorCode.SYNTAX_ERROR,
                    severity="error",
                    message="Conflicting modal G-codes in same group on same line",
                    line_number=idx,
                    gcode_line=stripped,
                )
            )
            continue

        # Update non-motion modals first
        is_home_return = False
        is_machine_coords = False
        is_dwell = False
        is_g50_clamp = 50 in g_codes_line
        is_rigid_tap = 33.1 in g_codes_line
        line_has_canned = any(g in (73, 74, 81, 82, 83, 84, 85) for g in g_codes_line)
        line_abs_override: bool | None = None

        for g in g_codes_line:
            if g == 20:
                unit_scale = 25.4
            elif g == 21:
                unit_scale = 1.0
            elif g == 7:
                lathe_diameter_mode = True
            elif g == 8:
                lathe_diameter_mode = False
            elif g in (17, 18, 19):
                plane = f"G{g}"
                program.plane_modes_seen.add(plane)
            elif g == 90:
                abs_mode = True
                line_abs_override = True
            elif g == 91:
                abs_mode = False
                line_abs_override = False
            elif g in (94, 95):
                feed_mode = f"G{g}"
            elif g == 99:
                # G99 is retract-to-R in mill canned cycles, or mm/rev in G18 lathe when not in canned cycle
                if plane == "G18" and canned_active is None and not line_has_canned:
                    feed_mode = "G95"
                else:
                    canned_return_mode = "G99"
            elif g == 98:
                canned_return_mode = "G98"
            elif g == 96:
                spindle_mode = "G96"
            elif g == 97:
                spindle_mode = "G97"
            elif g in (28, 30):
                is_home_return = True
            elif g == 53:
                is_machine_coords = True
            elif g == 4:
                is_dwell = True
            elif g == 80:
                canned_active = None
                modal_motion = "G00"
            elif g in (73, 74, 81, 82, 83, 84, 85):
                if canned_active is None:
                    canned_initial_z = cz
                canned_active = f"G{g:02d}"
                modal_motion = canned_active
            elif g == 33.1:
                canned_active = None
                modal_motion = "G33.1"
            elif g in (0, 1, 2, 3, 33):
                canned_active = None
                modal_motion = f"G{g:02d}"

        if "T" in params:
            selected_tool = int(round(params["T"]))
            # Fanuc lathes often emit T0101 (tool 1, offset 1)
            if plane == "G18" and selected_tool >= 100:
                selected_tool = selected_tool // 100
        if is_g50_clamp:
            if "S" in params:
                css_max_rpm = int(round(params["S"]))
            continue
        if 96 in g_codes_line and "D" in params:
            css_max_rpm = int(round(params["D"]))
        if "S" in params:
            spindle_rpm = int(round(params["S"]))
            if spindle_mode == "G97":
                program.max_rpm_commanded = max(program.max_rpm_commanded, spindle_rpm)
            elif css_max_rpm is not None:
                program.max_rpm_commanded = max(program.max_rpm_commanded, css_max_rpm)
        if "F" in params:
            feed_val = float(params["F"]) * unit_scale

        for m in m_codes_line:
            if m == 6:
                active_tool = selected_tool
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command="M06",
                        move_type="tool_change",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=cx,
                        y1=cy,
                        z1=cz,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=operation,
                        is_finishing=is_finishing,
                    )
                )
            elif m in (3, 4, 29):
                spindle_on = True
            elif m in (5, 30, 2):
                spindle_on = False

        if is_dwell:
            p_val = params.get("P", params.get("X", 0.0))
            dwell_s = p_val / 1000.0 if p_val > 25.0 else p_val
            program.segments.append(
                ParsedSegment(
                    line_number=idx,
                    gcode_line=stripped,
                    command="G04",
                    move_type="dwell",
                    plane=plane,
                    x0=cx,
                    y0=cy,
                    z0=cz,
                    x1=cx,
                    y1=cy,
                    z1=cz,
                    feed=feed_val,
                    feed_mode=feed_mode,
                    rpm=spindle_rpm,
                    spindle_on=spindle_on,
                    spindle_mode=spindle_mode,
                    tool_number=active_tool,
                    operation=operation,
                    is_finishing=is_finishing,
                    dwell_sec=max(0.0, dwell_s),
                )
            )
            continue

        if is_home_return or is_machine_coords:
            # Safe retract to spindle home rather than plunging to part Z=0
            nx = cx
            ny = cy
            nz = max(cz, 50.0) if "Z" in params else cz
            if (nx, ny, nz) != (cx, cy, cz):
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command="G28" if is_home_return else "G53",
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=nx,
                        y1=ny,
                        z1=nz,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=operation,
                        is_finishing=is_finishing,
                    )
                )
                cx, cy, cz = nx, ny, nz
            continue

        has_axis = any(k in params for k in ("X", "Y", "Z", "I", "J", "K", "R"))
        if not has_axis:
            continue

        use_abs = abs_mode if line_abs_override is None else line_abs_override
        tx = (params["X"] * unit_scale if use_abs else cx + params["X"] * unit_scale) if "X" in params else cx
        ty = (params["Y"] * unit_scale if use_abs else cy + params["Y"] * unit_scale) if "Y" in params else cy
        tz = (params["Z"] * unit_scale if use_abs else cz + params["Z"] * unit_scale) if "Z" in params else cz

        # Handle G33.1 rigid tapping cycle (one-shot plunge to Z at K pitch and retract to start Z)
        if is_rigid_tap:
            if abs(tx - cx) > 1e-6 or abs(ty - cy) > 1e-6:
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command="G33.1",
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=tx,
                        y1=ty,
                        z1=cz,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=operation or "rigid_tap",
                        is_finishing=False,
                        is_canned_cycle=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
                cx, cy = tx, ty
            pitch_k = abs(params["K"] * unit_scale) if "K" in params else None
            tap_feed = (
                (pitch_k if feed_mode == "G95" else pitch_k * max(1, spindle_rpm))
                if pitch_k is not None
                else feed_val
            )
            program.segments.append(
                ParsedSegment(
                    line_number=idx,
                    gcode_line=stripped,
                    command="G33.1",
                    move_type="drill_plunge",
                    plane=plane,
                    x0=cx,
                    y0=cy,
                    z0=cz,
                    x1=cx,
                    y1=cy,
                    z1=tz,
                    feed=tap_feed,
                    feed_mode=feed_mode,
                    rpm=spindle_rpm,
                    spindle_on=spindle_on,
                    spindle_mode=spindle_mode,
                    tool_number=active_tool,
                    operation=operation or "rigid_tap",
                    is_finishing=False,
                    is_canned_cycle=True,
                    css_max_rpm=css_max_rpm,
                    lathe_diameter_mode=lathe_diameter_mode,
                )
            )
            if abs(tz - cz) > 1e-6:
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command="G33.1",
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=tz,
                        x1=cx,
                        y1=cy,
                        z1=cz,
                        feed=tap_feed,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=operation or "rigid_tap",
                        is_finishing=False,
                        is_canned_cycle=True,
                        is_peck_rapid=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
            modal_motion = "G00"
            continue

        # Handle canned drilling / tapping / boring cycles
        if canned_active is not None:
            if "Z" in params:
                canned_z = params["Z"] * unit_scale if use_abs else cz + params["Z"] * unit_scale
            if "R" in params:
                canned_r = params["R"] * unit_scale if use_abs else cz + params["R"] * unit_scale
            if "Q" in params:
                canned_q = abs(params["Q"] * unit_scale)

            default_canned_op = (
                "tap"
                if canned_active in ("G84", "G74")
                else ("bore" if canned_active == "G85" else "drill")
            )
            canned_op = operation or default_canned_op
            retract_z = max(canned_initial_z, canned_r) if canned_return_mode == "G98" else canned_r
            # 1. Rapid XY to hole center at safe Z
            if abs(tx - cx) > 1e-6 or abs(ty - cy) > 1e-6:
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command=canned_active,
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=tx,
                        y1=ty,
                        z1=cz,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=canned_op,
                        is_finishing=False,
                        is_canned_cycle=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
                cx, cy = tx, ty

            # 2. Rapid down to R-plane
            if abs(canned_r - cz) > 1e-6:
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command=canned_active,
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=cx,
                        y1=cy,
                        z1=canned_r,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=canned_op,
                        is_finishing=False,
                        is_canned_cycle=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
                cz = canned_r

            # 3. Expand pecks or single plunge from R down to canned_z
            if canned_active in ("G83", "G73") and canned_q > 1e-4 and canned_z < canned_r:
                cur_depth = canned_r
                prev_peck_z = canned_r
                while cur_depth > canned_z + 1e-6:
                    next_depth = max(canned_z, cur_depth - canned_q)
                    if prev_peck_z < canned_r - 1e-6:
                        reentry_z = min(canned_r, prev_peck_z + min(1.0, 0.5 * canned_q))
                        if abs(reentry_z - cz) > 1e-6:
                            program.segments.append(
                                ParsedSegment(
                                    line_number=idx,
                                    gcode_line=stripped,
                                    command=canned_active,
                                    move_type="rapid",
                                    plane=plane,
                                    x0=cx,
                                    y0=cy,
                                    z0=cz,
                                    x1=cx,
                                    y1=cy,
                                    z1=reentry_z,
                                    feed=feed_val,
                                    feed_mode=feed_mode,
                                    rpm=spindle_rpm,
                                    spindle_on=spindle_on,
                                    spindle_mode=spindle_mode,
                                    tool_number=active_tool,
                                    operation=canned_op,
                                    is_finishing=False,
                                    is_canned_cycle=True,
                                    is_peck_rapid=True,
                                    css_max_rpm=css_max_rpm,
                                    lathe_diameter_mode=lathe_diameter_mode,
                                )
                            )
                            cz = reentry_z
                    program.segments.append(
                        ParsedSegment(
                            line_number=idx,
                            gcode_line=stripped,
                            command=canned_active,
                            move_type="drill_plunge",
                            plane=plane,
                            x0=cx,
                            y0=cy,
                            z0=cz,
                            x1=cx,
                            y1=cy,
                            z1=next_depth,
                            feed=feed_val,
                            feed_mode=feed_mode,
                            rpm=spindle_rpm,
                            spindle_on=spindle_on,
                            spindle_mode=spindle_mode,
                            tool_number=active_tool,
                            operation=canned_op,
                            is_finishing=False,
                            is_canned_cycle=True,
                            css_max_rpm=css_max_rpm,
                            lathe_diameter_mode=lathe_diameter_mode,
                        )
                    )
                    cz = next_depth
                    prev_peck_z = next_depth
                    # Retract between pecks (full retract to R for G83, chip-break for G73)
                    if next_depth > canned_z + 1e-6:
                        inter_retract = (
                            canned_r if canned_active == "G83" else min(canned_r, next_depth + 1.0)
                        )
                        program.segments.append(
                            ParsedSegment(
                                line_number=idx,
                                gcode_line=stripped,
                                command=canned_active,
                                move_type="rapid",
                                plane=plane,
                                x0=cx,
                                y0=cy,
                                z0=cz,
                                x1=cx,
                                y1=cy,
                                z1=inter_retract,
                                feed=feed_val,
                                feed_mode=feed_mode,
                                rpm=spindle_rpm,
                                spindle_on=spindle_on,
                                spindle_mode=spindle_mode,
                                tool_number=active_tool,
                                operation=canned_op,
                                is_finishing=False,
                                is_canned_cycle=True,
                                is_peck_rapid=True,
                                css_max_rpm=css_max_rpm,
                                lathe_diameter_mode=lathe_diameter_mode,
                            )
                        )
                        cz = inter_retract
                    cur_depth = next_depth
            else:
                plunge_feed = feed_val
                if canned_active in ("G84", "G74") and "K" in params:
                    pitch_k = abs(params["K"] * unit_scale)
                    plunge_feed = (
                        pitch_k if feed_mode == "G95" else pitch_k * max(1, spindle_rpm)
                    )
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command=canned_active,
                        move_type="drill_plunge",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=cx,
                        y1=cy,
                        z1=canned_z,
                        feed=plunge_feed,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=canned_op,
                        is_finishing=False,
                        is_canned_cycle=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
                cz = canned_z

            # 4. Final retract to R or initial Z
            if abs(retract_z - cz) > 1e-6:
                program.segments.append(
                    ParsedSegment(
                        line_number=idx,
                        gcode_line=stripped,
                        command=canned_active,
                        move_type="rapid",
                        plane=plane,
                        x0=cx,
                        y0=cy,
                        z0=cz,
                        x1=cx,
                        y1=cy,
                        z1=retract_z,
                        feed=feed_val,
                        feed_mode=feed_mode,
                        rpm=spindle_rpm,
                        spindle_on=spindle_on,
                        spindle_mode=spindle_mode,
                        tool_number=active_tool,
                        operation=canned_op,
                        is_finishing=False,
                        is_canned_cycle=True,
                        is_peck_rapid=True,
                        css_max_rpm=css_max_rpm,
                        lathe_diameter_mode=lathe_diameter_mode,
                    )
                )
                cz = retract_z
            continue

        cmd = modal_motion or "G00"
        if cmd == "G00":
            move_type: Literal["rapid", "linear", "arc_cw", "arc_ccw"] = "rapid"
        elif cmd == "G01":
            move_type = "linear"
        elif cmd == "G02":
            move_type = "arc_cw"
        elif cmd == "G03":
            move_type = "arc_ccw"
        else:
            move_type = "linear"

        i_val = params["I"] * unit_scale if "I" in params else None
        j_val = params["J"] * unit_scale if "J" in params else None
        k_val = params["K"] * unit_scale if "K" in params else None
        r_val = params["R"] * unit_scale if "R" in params else None

        if cmd in ("G02", "G03"):
            has_ijk = any(v is not None for v in (i_val, j_val, k_val))
            if not has_ijk and r_val is None:
                _record_syntax(
                    VerificationIssue(
                        code=VerificationErrorCode.SYNTAX_ERROR,
                        severity="error",
                        message=f"Arc command {cmd} missing center offset (I/J/K) or radius (R)",
                        line_number=idx,
                        gcode_line=stripped,
                    )
                )
                continue
            if r_val is not None:
                if plane == "G17":
                    chord = math.hypot(tx - cx, ty - cy)
                elif plane == "G18":
                    chord = math.hypot((tx - cx) / 2.0, tz - cz)
                else:
                    chord = math.hypot(ty - cy, tz - cz)
                if 2.0 * abs(r_val) + 0.05 < chord:
                    _record_syntax(
                        VerificationIssue(
                            code=VerificationErrorCode.SYNTAX_ERROR,
                            severity="error",
                            message=f"Impossible arc radius R={r_val:.3f} for chord={chord:.3f}",
                            line_number=idx,
                            gcode_line=stripped,
                        )
                    )
                    continue

        program.segments.append(
            ParsedSegment(
                line_number=idx,
                gcode_line=stripped,
                command=cmd,
                move_type=move_type,
                plane=plane,
                x0=cx,
                y0=cy,
                z0=cz,
                x1=tx,
                y1=ty,
                z1=tz,
                i=i_val,
                j=j_val,
                k=k_val,
                r=r_val,
                feed=feed_val,
                feed_mode=feed_mode,
                rpm=spindle_rpm,
                spindle_on=spindle_on,
                spindle_mode=spindle_mode,
                tool_number=active_tool,
                operation=operation,
                is_finishing=is_finishing,
                css_max_rpm=css_max_rpm,
                lathe_diameter_mode=lathe_diameter_mode,
            )
        )
        cx, cy, cz = tx, ty, tz

    if not program.plane_modes_seen:
        program.plane_modes_seen.add(default_plane)

    return program


def parse_gcode_file(
    gcode_path: str | Path,
    *,
    raise_on_error: bool = False,
    initial_position: tuple[float, float, float] = (0.0, 0.0, 50.0),
    default_plane: str = "G17",
) -> ParsedGCodeProgram:
    """Read an `.nc` file from disk and strictly parse it into RS-274 segments."""
    path = Path(gcode_path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_gcode_text(
        text,
        raise_on_error=raise_on_error,
        initial_position=initial_position,
        default_plane=default_plane,
    )
