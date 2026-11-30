"""Lightweight Toolpath IR and shared post-processor infrastructure."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Union

DEFAULT_SAFE_PLUNGE_FEED_MM_MIN = 300.0
MAX_MODAL_PLUNGE_FEED_MM_MIN = 500.0
DEFAULT_LATHE_FEED_MM_REV = 0.150
DEFAULT_LASER_FEED_MM_MIN = 1500.0

_WORD_RE = re.compile(r"([A-Za-z])\s*([+-]?(?:\d+\.?\d*|\.\d+))")
_WCS_CODES = frozenset({"G54", "G55", "G56", "G57", "G58", "G59"})
_SKIP_HEADER_CODES = frozenset({"G17", "G18", "G19", "G20", "G21", "G40", "G49", "G80", "G90", "G91"})


def sanitize_comment(text: str) -> str:
    """Replace parentheses inside comment bodies so RS-274 never sees nested parens."""
    cleaned = (text or "").replace("\r", " ").replace("\n", " ")
    return cleaned.replace("(", "[").replace(")", "]").strip()


def format_comment(text: str) -> str:
    """Wrap sanitized comment text in RS-274 parentheses."""
    return f"({sanitize_comment(text)})"


@dataclass
class ProgramHeader:
    """Program-level setup metadata shared across all CNC dialects."""

    program_number: int = 1001
    title: str = "ZEROCAM PROGRAM"
    wcs: str = "G54"
    units: str = "mm"  # "mm" (G21) or "inch" (G20)
    plane: str = "G17"  # "G17" (XY mill), "G18" (XZ lathe), "G19" (YZ)
    feed_mode: str = "G94"  # "G94" (mm/min) or "G95" (mm/rev)
    is_lathe: bool = False
    is_laser: bool = False
    safe_z: float = 25.0
    plunge_clear_z: float = 3.0
    comments: list[str] = field(default_factory=list)


@dataclass
class ToolChangeOp:
    """Tool change, spindle start, length offset, and coolant activation."""

    tool_number: int
    spindle_rpm: int = 0
    tool_name: str = ""
    diameter_mm: float | None = None
    flute_count: int | None = None
    stickout_mm: float | None = None
    flute_length_mm: float | None = None
    coolant: bool = True
    spindle_dir: str = "M03"
    length_offset: int | None = None
    raw_comment: str | None = None


@dataclass
class RapidOp:
    """Rapid positioning move (G00)."""

    x: float | None = None
    y: float | None = None
    z: float | None = None
    comment: str | None = None


@dataclass
class LinearOp:
    """Linear feed move (G01)."""

    x: float | None = None
    y: float | None = None
    z: float | None = None
    feed: float | None = None
    comment: str | None = None


@dataclass
class ArcOp:
    """Circular or helical interpolation move (G02 CW / G03 CCW)."""

    clockwise: bool
    x: float | None = None
    y: float | None = None
    z: float | None = None
    i: float | None = None
    j: float | None = None
    k: float | None = None
    r: float | None = None
    feed: float | None = None
    comment: str | None = None


@dataclass
class DrillCycleOp:
    """Hole-making canned cycle (G81 drill, G83 peck drill, G85 bore/ream)."""

    x: float
    y: float | None = None
    z_bottom: float = -10.0
    r_plane: float = 3.0
    feed: float = 150.0
    cycle: str = "G81"  # "G81", "G83", "G85"
    peck_q: float | None = None
    dwell_p: float | None = None
    retract_z: float | None = None
    comment: str | None = None


@dataclass
class RigidTapOp:
    """Synchronized rigid tapping cycle (G84 / G74)."""

    x: float
    y: float
    z_bottom: float
    r_plane: float = 3.0
    pitch_mm: float = 1.0
    spindle_rpm: int = 500
    feed: float | None = None
    retract_z: float | None = None
    left_hand: bool = False
    comment: str | None = None

    def effective_feed(self) -> float:
        if self.feed is not None and self.feed > 0.0:
            return float(self.feed)
        return max(10.0, float(self.spindle_rpm) * float(self.pitch_mm))


@dataclass
class CommentOp:
    """Standalone RS-274 comment line."""

    text: str


@dataclass
class ModalOp:
    """Pass-through auxiliary modal block (dwell, spindle/beam/coolant toggle, CSS/RPM)."""

    code: str
    comment: str | None = None


@dataclass
class TiltedWorkPlaneOp:
    """3+2 indexed rotary positioning + Tilted Work Plane (G68.2/G53.1 or G254) activation."""

    plane_id: str
    b_deg: float = 0.0
    c_deg: float = 0.0
    origin_x: float = 0.0
    origin_y: float = 0.0
    origin_z: float = 0.0
    euler_i: float = 0.0
    euler_j: float = 0.0
    euler_k: float = 0.0
    safe_z: float = 25.0
    comment: str | None = None


@dataclass
class CancelTiltedWorkPlaneOp:
    """Cancel Tilted Work Plane (G69 / G255) and retract Z safely before index/tool-change."""

    return_home_bc: bool = False
    safe_z: float | None = None
    comment: str | None = None


ToolpathOp = Union[
    ToolChangeOp,
    RapidOp,
    LinearOp,
    ArcOp,
    DrillCycleOp,
    RigidTapOp,
    CommentOp,
    ModalOp,
    TiltedWorkPlaneOp,
    CancelTiltedWorkPlaneOp,
]


@dataclass
class ProgramIR:
    """Complete dialect-neutral CNC program representation."""

    header: ProgramHeader = field(default_factory=ProgramHeader)
    ops: list[ToolpathOp] = field(default_factory=list)


ToolpathIR = ProgramIR


@dataclass
class _EmitState:
    cur_x: float = 0.0
    cur_y: float = 0.0
    cur_z: float = 25.0
    active_tool: int | None = None
    active_rpm: int = 0
    active_feed: float = 0.0
    last_safe_plunge_feed: float = DEFAULT_SAFE_PLUNGE_FEED_MM_MIN
    feed_mode: str = "G94"
    spindle_on: bool = False
    coolant_on: bool = False
    any_motion: bool = False
    twp_active: bool = False
    cur_b: float = 0.0
    cur_c: float = 0.0
    retracted_z: bool = True


class BasePostProcessor:
    """Base post-processor enforcing RS-274 syntax and plunge-feed safety invariants."""

    name: str = "base"

    def emit(self, program: ProgramIR) -> str:
        header = program.header
        state = _EmitState(
            cur_z=float(header.safe_z),
            feed_mode=header.feed_mode.upper(),
            last_safe_plunge_feed=(
                DEFAULT_LATHE_FEED_MM_REV
                if header.is_lathe and header.feed_mode.upper() == "G95"
                else DEFAULT_SAFE_PLUNGE_FEED_MM_MIN
            ),
        )
        lines: list[str] = []
        self.emit_header(header, lines)

        for op in program.ops:
            if isinstance(op, CommentOp):
                lines.append(format_comment(op.text))
            elif isinstance(op, ToolChangeOp):
                self.emit_tool_change(op, header, state, lines)
            elif isinstance(op, RapidOp):
                self._emit_rapid(op, state, lines)
            elif isinstance(op, LinearOp):
                self._emit_linear(op, header, state, lines)
            elif isinstance(op, ArcOp):
                self._emit_arc(op, header, state, lines)
            elif isinstance(op, DrillCycleOp):
                self.emit_drill_cycle(op, header, state, lines)
            elif isinstance(op, RigidTapOp):
                self.emit_rigid_tap(op, header, state, lines)
            elif isinstance(op, ModalOp):
                self._emit_modal(op, state, lines)
            elif isinstance(op, TiltedWorkPlaneOp):
                self.emit_twp_activate(op, header, state, lines)
            elif isinstance(op, CancelTiltedWorkPlaneOp):
                self.emit_twp_cancel(op, header, state, lines)

        self.emit_footer(header, state, lines)
        return "\n".join(lines) + "\n"

    def repost(
        self,
        gcode_text: str,
        *,
        program_number: int = 1001,
        wcs: str = "G54",
        is_lathe: bool = False,
    ) -> str:
        ir = parse_gcode_to_ir(
            gcode_text,
            program_number=program_number,
            wcs=wcs,
            is_lathe=is_lathe,
        )
        return self.emit(ir)

    # --- Shared helpers ---

    @staticmethod
    def _units_code(header: ProgramHeader) -> str:
        u = (header.units or "mm").strip().lower()
        return "G20" if u in ("in", "inch", "inches", "g20") else "G21"

    @staticmethod
    def _plane_code(header: ProgramHeader) -> str:
        if header.is_lathe:
            return "G18"
        p = (header.plane or "G17").strip().upper()
        return p if p in ("G17", "G18", "G19") else "G17"

    @staticmethod
    def _fmt_feed(feed: float, state: _EmitState) -> str:
        if state.feed_mode == "G95":
            return f"F{feed:.3f}"
        return f"F{feed:.1f}"

    @staticmethod
    def _tool_comment(op: ToolChangeOp) -> str:
        if op.raw_comment:
            return format_comment(op.raw_comment)
        parts = [f"TOOL: T{op.tool_number}"]
        if op.diameter_mm is not None:
            parts.append(f"D{op.diameter_mm:.1f}")
        if op.flute_count is not None:
            parts.append(f"Z{op.flute_count}")
            parts.append(f"FLUTES={op.flute_count}")
        if op.stickout_mm is not None:
            parts.append(f"STICKOUT={op.stickout_mm:.1f}")
        if op.flute_length_mm is not None:
            parts.append(f"FLUTE_LENGTH={op.flute_length_mm:.1f}")
        if op.tool_name:
            parts.append(op.tool_name)
        return format_comment(" ".join(parts))

    def _safe_retract(self, header: ProgramHeader, state: _EmitState, lines: list[str]) -> None:
        if not state.any_motion:
            return
        if header.is_lathe:
            if state.cur_z < max(2.0, header.safe_z):
                lines.append(f"G00 Z{max(2.0, header.safe_z):.3f}")
                state.cur_z = max(2.0, header.safe_z)
            return
        if state.spindle_on and not header.is_laser and state.cur_z < header.plunge_clear_z - 1e-4:
            retract_f = 1500.0
            lines.append(f"G01 Z{header.plunge_clear_z:.3f} {self._fmt_feed(retract_f, state)}")
            state.cur_z = float(header.plunge_clear_z)
            state.active_feed = retract_f
        if state.cur_z < header.safe_z - 1e-4:
            lines.append(f"G00 Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)

    def _emit_rapid(self, op: RapidOp, state: _EmitState, lines: list[str]) -> None:
        if (
            op.x is None
            and op.y is None
            and op.z is not None
            and not op.comment
            and state.any_motion
            and abs(float(op.z) - state.cur_z) < 1e-4
        ):
            return
        words = ["G00"]
        if op.x is not None:
            words.append(f"X{op.x:.3f}")
            state.cur_x = float(op.x)
        if op.y is not None:
            words.append(f"Y{op.y:.3f}")
            state.cur_y = float(op.y)
        if op.z is not None:
            words.append(f"Z{op.z:.3f}")
            state.cur_z = float(op.z)
        if len(words) == 1:
            return
        if op.comment:
            words.append(format_comment(op.comment))
        lines.append(" ".join(words))
        state.any_motion = True

    def _resolve_downward_feed(
        self,
        explicit_feed: float | None,
        header: ProgramHeader,
        state: _EmitState,
    ) -> float:
        if explicit_feed is not None and explicit_feed > 0.0:
            eff = float(explicit_feed)
            if not header.is_lathe and not header.is_laser and eff <= MAX_MODAL_PLUNGE_FEED_MM_MIN:
                state.last_safe_plunge_feed = eff
            return eff
        if header.is_lathe and state.feed_mode == "G95":
            return state.active_feed if state.active_feed > 0.0 else DEFAULT_LATHE_FEED_MM_REV
        if header.is_laser:
            return state.active_feed if state.active_feed > 0.0 else DEFAULT_LASER_FEED_MM_MIN
        # Never inherit a high retract/rapid feed onto a downward plunge without explicit F
        if 0.0 < state.active_feed <= MAX_MODAL_PLUNGE_FEED_MM_MIN:
            return state.active_feed
        return min(state.last_safe_plunge_feed, MAX_MODAL_PLUNGE_FEED_MM_MIN)

    def _emit_linear(
        self,
        op: LinearOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        nz = float(op.z) if op.z is not None else state.cur_z
        is_downward_z = op.z is not None and nz < state.cur_z - 1e-6

        if is_downward_z:
            eff_feed = self._resolve_downward_feed(op.feed, header, state)
        elif op.feed is not None and op.feed > 0.0:
            eff_feed = float(op.feed)
        elif state.active_feed > 0.0:
            eff_feed = state.active_feed
        else:
            eff_feed = (
                DEFAULT_LATHE_FEED_MM_REV
                if header.is_lathe and state.feed_mode == "G95"
                else (DEFAULT_LASER_FEED_MM_MIN if header.is_laser else DEFAULT_SAFE_PLUNGE_FEED_MM_MIN)
            )

        words = ["G01"]
        if op.x is not None:
            words.append(f"X{op.x:.3f}")
            state.cur_x = float(op.x)
        if op.y is not None:
            words.append(f"Y{op.y:.3f}")
            state.cur_y = float(op.y)
        if op.z is not None:
            words.append(f"Z{nz:.3f}")
            state.cur_z = nz
        if len(words) == 1:
            return

        need_feed = (
            is_downward_z
            or state.active_feed <= 0.0
            or (op.feed is not None and abs(eff_feed - state.active_feed) > 1e-4)
        )
        if need_feed:
            words.append(self._fmt_feed(eff_feed, state))
        state.active_feed = eff_feed

        if op.comment:
            words.append(format_comment(op.comment))
        lines.append(" ".join(words))
        state.any_motion = True

    def _emit_arc(
        self,
        op: ArcOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        nz = float(op.z) if op.z is not None else state.cur_z
        is_downward_z = op.z is not None and nz < state.cur_z - 1e-6

        if is_downward_z:
            eff_feed = self._resolve_downward_feed(op.feed, header, state)
        elif op.feed is not None and op.feed > 0.0:
            eff_feed = float(op.feed)
        elif state.active_feed > 0.0:
            eff_feed = state.active_feed
        else:
            eff_feed = (
                DEFAULT_LATHE_FEED_MM_REV
                if header.is_lathe and state.feed_mode == "G95"
                else DEFAULT_SAFE_PLUNGE_FEED_MM_MIN
            )

        words = ["G02" if op.clockwise else "G03"]
        if op.x is not None:
            words.append(f"X{op.x:.3f}")
            state.cur_x = float(op.x)
        if op.y is not None:
            words.append(f"Y{op.y:.3f}")
            state.cur_y = float(op.y)
        if op.z is not None:
            words.append(f"Z{nz:.3f}")
            state.cur_z = nz
        if op.r is not None:
            words.append(f"R{op.r:.3f}")
        else:
            if op.i is not None:
                words.append(f"I{op.i:.3f}")
            if op.j is not None:
                words.append(f"J{op.j:.3f}")
            if op.k is not None:
                words.append(f"K{op.k:.3f}")

        need_feed = (
            is_downward_z
            or state.active_feed <= 0.0
            or (op.feed is not None and abs(eff_feed - state.active_feed) > 1e-4)
        )
        if need_feed:
            words.append(self._fmt_feed(eff_feed, state))
        state.active_feed = eff_feed

        if op.comment:
            words.append(format_comment(op.comment))
        lines.append(" ".join(words))
        state.any_motion = True

    def _emit_modal(self, op: ModalOp, state: _EmitState, lines: list[str]) -> None:
        code = op.code.strip()
        if not code:
            return
        upper = code.upper()
        if re.search(r"\bM0?[34]\b", upper):
            state.spindle_on = True
            m = re.search(r"\bS(\d+(?:\.\d+)?)", upper)
            if m:
                state.active_rpm = int(round(float(m.group(1))))
        if re.search(r"\bM0?5\b", upper):
            state.spindle_on = False
        if re.search(r"\bM0?[78]\b", upper):
            state.coolant_on = True
        if re.search(r"\bM0?9\b", upper):
            state.coolant_on = False
        if re.search(r"\bG95\b", upper):
            state.feed_mode = "G95"
        elif re.search(r"\bG94\b", upper):
            state.feed_mode = "G94"
        if op.comment:
            lines.append(f"{code} {format_comment(op.comment)}")
        else:
            lines.append(code)

    # --- Dialect hooks ---

    def emit_header(self, header: ProgramHeader, lines: list[str]) -> None:
        raise NotImplementedError

    def emit_tool_change(
        self, op: ToolChangeOp, header: ProgramHeader, state: _EmitState, lines: list[str]
    ) -> None:
        raise NotImplementedError

    def emit_drill_cycle(
        self, op: DrillCycleOp, header: ProgramHeader, state: _EmitState, lines: list[str]
    ) -> None:
        raise NotImplementedError

    def emit_rigid_tap(
        self, op: RigidTapOp, header: ProgramHeader, state: _EmitState, lines: list[str]
    ) -> None:
        raise NotImplementedError

    def emit_twp_activate(
        self, op: TiltedWorkPlaneOp, header: ProgramHeader, state: _EmitState, lines: list[str]
    ) -> None:
        if op.comment:
            lines.append(format_comment(op.comment))

    def emit_twp_cancel(
        self, op: CancelTiltedWorkPlaneOp, header: ProgramHeader, state: _EmitState, lines: list[str]
    ) -> None:
        if op.comment:
            lines.append(format_comment(op.comment))

    def emit_footer(self, header: ProgramHeader, state: _EmitState, lines: list[str]) -> None:
        raise NotImplementedError


def _split_code_and_comments(raw_line: str) -> tuple[str, list[str]]:
    """Split a G-code line into code outside parens and sanitized comment strings (handles nesting)."""
    code_chars: list[str] = []
    comments: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw_line:
        if ch == "(":
            if depth > 0:
                buf.append("[")
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    comments.append("".join(buf).strip())
                    buf = []
                else:
                    buf.append("]")
            # ignore stray ')' outside comment
        elif depth > 0:
            buf.append(ch)
        else:
            code_chars.append(ch)
    if depth > 0 and buf:
        comments.append("".join(buf).strip())
    code = "".join(code_chars)
    if ";" in code:
        code_part, semi_comment = code.split(";", 1)
        code = code_part
        if semi_comment.strip():
            comments.append(sanitize_comment(semi_comment))
    return code.strip(), [sanitize_comment(c) for c in comments if c.strip()]


def _parse_words(code: str) -> list[tuple[str, float, str]]:
    """Return list of (LETTER, float_value, canonical_token) from a code string."""
    out: list[tuple[str, float, str]] = []
    for m in _WORD_RE.finditer(code):
        letter = m.group(1).upper()
        raw_val = m.group(2)
        val = float(raw_val)
        if letter in ("G", "M"):
            if abs(val - round(val)) < 1e-6:
                tok = f"{letter}{int(round(val)):02d}"
            else:
                tok = f"{letter}{raw_val}"
        else:
            tok = f"{letter}{raw_val}"
        out.append((letter, val, tok))
    return out


def parse_gcode_to_ir(
    gcode_text: str,
    *,
    program_number: int = 1001,
    wcs: str = "G54",
    is_lathe: bool = False,
) -> ProgramIR:
    """Parse RS-274 G-code text (mill, lathe, laser, canned/tap cycles) into ProgramIR."""
    raw_lines = gcode_text.splitlines()
    upper_head = "\n".join(raw_lines[:40]).upper()

    detected_lathe = is_lathe or bool(re.search(r"\bG18\b", upper_head)) or "OP10_LATHE" in upper_head
    detected_laser = (
        not detected_lathe
        and ("KERF=" in upper_head or "OP10_LASER" in upper_head or "BEAM ON" in upper_head)
    )
    units = "inch" if re.search(r"\bG20\b", upper_head) else "mm"
    plane = "G18" if detected_lathe else ("G19" if re.search(r"\bG19\b", upper_head) else "G17")
    feed_mode = "G95" if (detected_lathe and re.search(r"\bG95\b", upper_head)) else "G94"
    safe_z = 50.0 if detected_lathe else (15.0 if detected_laser else 25.0)

    header = ProgramHeader(
        program_number=int(program_number),
        title="ZEROCAM PROGRAM",
        wcs=wcs.strip().upper() or "G54",
        units=units,
        plane=plane,
        feed_mode=feed_mode,
        is_lathe=detected_lathe,
        is_laser=detected_laser,
        safe_z=safe_z,
        plunge_clear_z=2.0 if detected_lathe else 3.0,
    )

    ops: list[ToolpathOp] = []
    title_captured = False
    modal_motion = "G00"
    active_cycle: str | None = None
    cycle_params: dict[str, float] = {}
    pending_tool_comment: str | None = None
    pending_tap_rpm: int | None = None
    active_rpm = 0
    active_x = 0.0
    active_y = 0.0
    in_header = True
    skip_next_g90_after_home = False

    # Pre-clean lines into (code, comments)
    parsed_lines: list[tuple[str, list[str]]] = []
    for raw in raw_lines:
        s = raw.strip()
        if not s or s == "%":
            continue
        parsed_lines.append(_split_code_and_comments(s))

    idx = 0
    n_lines = len(parsed_lines)
    while idx < n_lines:
        code, comments = parsed_lines[idx]
        idx += 1

        # Comment-only line
        if not code:
            for c in comments:
                if not title_captured and in_header and not c.upper().startswith("TOOL:"):
                    header.title = c
                    title_captured = True
                    continue
                if c.upper().startswith("TOOL:"):
                    pending_tool_comment = c
                    continue
                ops.append(CommentOp(text=c))
            continue

        words = _parse_words(code)
        if not words:
            for c in comments:
                ops.append(CommentOp(text=c))
            continue

        tokens = {tok for _, _, tok in words}
        by_letter: dict[str, float] = {}
        g_tokens: list[str] = []
        m_tokens: list[str] = []
        for letter, val, tok in words:
            if letter == "G":
                g_tokens.append(tok)
            elif letter == "M":
                m_tokens.append(tok)
            else:
                by_letter[letter] = val

        # Program number block O#### (TITLE)
        if "O" in by_letter and not g_tokens and not m_tokens:
            if comments and not title_captured:
                header.title = comments[0]
                title_captured = True
            continue

        # Program end M30 / M02
        if "M30" in m_tokens or "M02" in m_tokens:
            break

        # Machine-home blocks (dialect-specific, re-emitted by target footer)
        if "G28" in g_tokens or "G53" in g_tokens:
            if "G28" in g_tokens and "G91" in g_tokens:
                skip_next_g90_after_home = True
            continue

        if skip_next_g90_after_home and g_tokens == ["G90"] and not by_letter and not m_tokens:
            skip_next_g90_after_home = False
            continue
        skip_next_g90_after_home = False

        # Cancel canned cycle
        if "G80" in g_tokens and not by_letter and not m_tokens:
            active_cycle = None
            cycle_params = {}
            continue

        # Pure header modal setup block (G90 G21 G17 G40 G49 G80 G54, G18 G21 G90 G95, G54, etc.)
        if in_header and g_tokens and not m_tokens and not any(k in by_letter for k in "XYZIJKRFS"):
            allowed_header = _SKIP_HEADER_CODES | _WCS_CODES | {"G94", "G95", "G98", "G99"}
            if all(gt in allowed_header for gt in g_tokens):
                if "G95" in g_tokens:
                    header.feed_mode = "G95"
                elif "G94" in g_tokens:
                    header.feed_mode = "G94"
                continue

        # Standalone G43 H## [Z...] (dialect-specific tool length offset)
        if "G43" in g_tokens:
            if "Z" in by_letter:
                ops.append(RapidOp(z=by_letter["Z"]))
            continue

        # Fanuc rigid-tap sync preamble M29 S####
        if "M29" in m_tokens:
            if "S" in by_letter:
                pending_tap_rpm = int(round(by_letter["S"]))
                active_rpm = pending_tap_rpm
            continue

        # Tool change T## M06 (peek ahead to fold S#### M03, G43 H##, M08 into ToolChangeOp)
        if "M06" in m_tokens and "T" in by_letter:
            in_header = False
            tool_num = int(round(by_letter["T"]))
            rpm = int(round(by_letter["S"])) if "S" in by_letter else 0
            spindle_dir = "M04" if "M04" in m_tokens else "M03"
            coolant = "M08" in m_tokens
            length_offset: int | None = None

            # Fold immediate post-toolchange setup lines (S... M03, G43 H..., M08)
            while idx < n_lines:
                ncode, ncomments = parsed_lines[idx]
                if not ncode:
                    break
                nwords = _parse_words(ncode)
                ng = [t for l, _, t in nwords if l == "G"]
                nm = [t for l, _, t in nwords if l == "M"]
                nlet = {l: v for l, v, _ in nwords if l not in ("G", "M")}
                if not ng and set(nm).issubset({"M03", "M04"}) and nm and "S" in nlet:
                    rpm = int(round(nlet["S"]))
                    spindle_dir = nm[0]
                    active_rpm = rpm
                    idx += 1
                    continue
                if not ng and nm == ["M08"] and not nlet:
                    coolant = True
                    idx += 1
                    continue
                if "G43" in ng and not nm:
                    if "H" in nlet:
                        length_offset = int(round(nlet["H"]))
                    if "Z" in nlet and nlet["Z"] > header.safe_z:
                        header.safe_z = float(nlet["Z"])
                    idx += 1
                    continue
                break

            raw_c = pending_tool_comment
            pending_tool_comment = None
            if rpm > 0:
                active_rpm = rpm
            ops.append(
                ToolChangeOp(
                    tool_number=tool_num,
                    spindle_rpm=rpm,
                    coolant=coolant,
                    spindle_dir=spindle_dir,
                    length_offset=length_offset,
                    raw_comment=raw_c,
                )
            )
            continue

        in_header = False

        # Flush pending tool comment if not followed by M06
        if pending_tool_comment is not None:
            ops.append(CommentOp(text=pending_tool_comment))
            pending_tool_comment = None

        inline_comment = " | ".join(comments) if comments else None

        # Canned drilling / tapping cycles
        cycle_code = next((g for g in g_tokens if g in ("G81", "G83", "G84", "G74", "G85")), None)
        if cycle_code is not None:
            active_cycle = cycle_code
            for k in ("X", "Y", "Z", "R", "Q", "P", "F"):
                if k in by_letter:
                    cycle_params[k] = by_letter[k]
            hx = cycle_params.get("X", active_x)
            hy = cycle_params.get("Y", None if header.is_lathe else active_y)
            active_x = hx
            if hy is not None:
                active_y = hy
            hz = cycle_params.get("Z", -10.0)
            hr = cycle_params.get("R", header.plunge_clear_z)
            hf = cycle_params.get("F", 150.0)
            if cycle_code in ("G84", "G74"):
                tap_rpm = pending_tap_rpm or active_rpm or 500
                pending_tap_rpm = None
                pitch = hf / max(1.0, float(tap_rpm))
                ops.append(
                    RigidTapOp(
                        x=hx,
                        y=hy if hy is not None else 0.0,
                        z_bottom=hz,
                        r_plane=hr,
                        pitch_mm=round(pitch, 4),
                        spindle_rpm=tap_rpm,
                        feed=hf,
                        left_hand=(cycle_code == "G74"),
                        comment=inline_comment,
                    )
                )
            else:
                ops.append(
                    DrillCycleOp(
                        x=hx,
                        y=hy,
                        z_bottom=hz,
                        r_plane=hr,
                        feed=hf,
                        cycle=cycle_code,
                        peck_q=cycle_params.get("Q"),
                        dwell_p=cycle_params.get("P"),
                        comment=inline_comment,
                    )
                )
            continue

        # Motion codes G00 / G01 / G02 / G03
        motion_code = next((g for g in g_tokens if g in ("G00", "G01", "G02", "G03")), None)
        if motion_code is not None:
            active_cycle = None
            modal_motion = motion_code

        # Modal canned cycle repeat (bare X/Y while canned cycle active)
        if active_cycle is not None and not motion_code and any(k in by_letter for k in ("X", "Y")):
            hx = by_letter.get("X", active_x)
            hy = by_letter.get("Y", None if header.is_lathe else active_y)
            active_x = hx
            if hy is not None:
                active_y = hy
            hz = by_letter.get("Z", cycle_params.get("Z", -10.0))
            hr = by_letter.get("R", cycle_params.get("R", header.plunge_clear_z))
            hf = by_letter.get("F", cycle_params.get("F", 150.0))
            if active_cycle in ("G84", "G74"):
                tap_rpm = active_rpm or 500
                ops.append(
                    RigidTapOp(
                        x=hx,
                        y=hy if hy is not None else 0.0,
                        z_bottom=hz,
                        r_plane=hr,
                        pitch_mm=round(hf / max(1.0, float(tap_rpm)), 4),
                        spindle_rpm=tap_rpm,
                        feed=hf,
                        left_hand=(active_cycle == "G74"),
                        comment=inline_comment,
                    )
                )
            else:
                ops.append(
                    DrillCycleOp(
                        x=hx,
                        y=hy,
                        z_bottom=hz,
                        r_plane=hr,
                        feed=hf,
                        cycle=active_cycle,
                        peck_q=by_letter.get("Q", cycle_params.get("Q")),
                        dwell_p=by_letter.get("P", cycle_params.get("P")),
                        comment=inline_comment,
                    )
                )
            continue

        has_axis = any(k in by_letter for k in ("X", "Y", "Z", "I", "J", "K", "R"))
        if motion_code is not None or (has_axis and not g_tokens and not m_tokens):
            if "X" in by_letter:
                active_x = by_letter["X"]
            if "Y" in by_letter:
                active_y = by_letter["Y"]
            eff_m = motion_code or modal_motion
            if eff_m == "G00":
                ops.append(
                    RapidOp(
                        x=by_letter.get("X"),
                        y=by_letter.get("Y"),
                        z=by_letter.get("Z"),
                        comment=inline_comment,
                    )
                )
            elif eff_m == "G01":
                if (
                    active_rpm <= 0
                    and not header.is_laser
                    and not header.is_lathe
                    and "X" not in by_letter
                    and "Y" not in by_letter
                    and "Z" in by_letter
                    and by_letter["Z"] >= header.plunge_clear_z - 1e-4
                ):
                    ops.append(RapidOp(z=by_letter["Z"], comment=inline_comment))
                else:
                    ops.append(
                        LinearOp(
                            x=by_letter.get("X"),
                            y=by_letter.get("Y"),
                            z=by_letter.get("Z"),
                            feed=by_letter.get("F"),
                            comment=inline_comment,
                        )
                    )
            elif eff_m in ("G02", "G03"):
                ops.append(
                    ArcOp(
                        clockwise=(eff_m == "G02"),
                        x=by_letter.get("X"),
                        y=by_letter.get("Y"),
                        z=by_letter.get("Z"),
                        i=by_letter.get("I"),
                        j=by_letter.get("J"),
                        k=by_letter.get("K"),
                        r=by_letter.get("R"),
                        feed=by_letter.get("F"),
                        comment=inline_comment,
                    )
                )
            continue

        # Auxiliary modal commands (M03/M04/M05/M08/M09/G04/G94/G95/G96/G97/S...)
        if "S" in by_letter:
            active_rpm = int(round(by_letter["S"]))
        ops.append(ModalOp(code=code, comment=inline_comment))

    # Strip trailing M05/M09 already handled by dialect footer
    while ops and isinstance(ops[-1], ModalOp) and ops[-1].code.strip().upper() in ("M05", "M5", "M09", "M9"):
        ops.pop()

    return ProgramIR(header=header, ops=ops)


def emit_ir(program: ProgramIR, dialect: str) -> str:
    """Emit a ProgramIR to RS-274 G-code in the requested controller dialect."""
    from zerocam.cam.posts import get_post_processor

    return get_post_processor(dialect).emit(program)


def repost_gcode(
    gcode_text: str,
    dialect: str,
    program_number: int = 1001,
    wcs: str = "G54",
    is_lathe: bool = False,
) -> str:
    """Re-post existing RS-274 G-code into the requested industrial controller dialect."""
    from zerocam.cam.posts import get_post_processor

    return get_post_processor(dialect).repost(
        gcode_text,
        program_number=program_number,
        wcs=wcs,
        is_lathe=is_lathe,
    )
