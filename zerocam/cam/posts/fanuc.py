"""Fanuc 0i-MF / 31i industrial CNC post-processor."""

from __future__ import annotations

from zerocam.cam.posts.ir import (
    BasePostProcessor,
    CancelTiltedWorkPlaneOp,
    DrillCycleOp,
    ProgramHeader,
    RigidTapOp,
    TiltedWorkPlaneOp,
    ToolChangeOp,
    _EmitState,
    format_comment,
    sanitize_comment,
)


class FanucPostProcessor(BasePostProcessor):
    """Fanuc 0i-MF / 31i dialect: 4-digit O-number, G43 H##, M29+G84 rigid tap, G28 G91 Z0 home."""

    name = "fanuc"

    def emit_header(self, header: ProgramHeader, lines: list[str]) -> None:
        prog_num = max(1, min(9999, int(header.program_number) % 10000 or 1))
        units = self._units_code(header)
        plane = self._plane_code(header)
        wcs = header.wcs.strip().upper() or "G54"

        lines.append("%")
        lines.append(f"O{prog_num:04d} ({sanitize_comment(header.title)})")
        if header.is_lathe:
            lines.append(f"G90 {units} {plane} G40 G80 {wcs}")
            if header.feed_mode.upper() == "G95":
                lines.append("G95")
        elif header.is_laser:
            lines.append(f"G90 {units} {plane} G40 G80 {wcs}")
        else:
            lines.append(f"G90 {units} {plane} G40 G49 G80 {wcs}")

        for note in header.comments:
            lines.append(format_comment(note))

    def emit_tool_change(
        self,
        op: ToolChangeOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if state.active_tool is not None and state.active_tool == op.tool_number:
            if op.spindle_rpm > 0 and op.spindle_rpm != state.active_rpm:
                state.active_rpm = int(op.spindle_rpm)
                lines.append(f"S{state.active_rpm} {op.spindle_dir}")
                state.spindle_on = True
            return

        if state.active_tool is not None:
            self._safe_retract(header, state, lines)
            if state.coolant_on:
                lines.append("M09")
                state.coolant_on = False
            if state.spindle_on:
                lines.append("M05")
                state.spindle_on = False
            if state.twp_active:
                lines.append("G69")
                state.twp_active = False
            lines.append("G53 G00 Z0.0")
            state.retracted_z = True
        elif not header.is_lathe and not header.is_laser:
            # First tool: home Z in machine coordinates before the first motion so the
            # program never assumes where the spindle starts (parts posted far above Z0
            # would otherwise be approached from an unknown height).
            lines.append("G53 G00 Z0.0")
            state.retracted_z = True

        lines.append(self._tool_comment(op))
        lines.append(f"T{op.tool_number:02d} M06")
        state.active_tool = op.tool_number

        if op.spindle_rpm > 0 and not header.is_laser:
            state.active_rpm = int(op.spindle_rpm)
            lines.append(f"S{state.active_rpm} {op.spindle_dir}")
            state.spindle_on = True

        if not header.is_lathe and not header.is_laser:
            h_num = op.length_offset if op.length_offset is not None else op.tool_number
            lines.append(f"G00 G43 H{h_num:02d} Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)
            state.any_motion = True

        if op.coolant and not header.is_laser:
            lines.append("M08")
            state.coolant_on = True

    def emit_drill_cycle(
        self,
        op: DrillCycleOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if not header.is_lathe and state.cur_z < header.safe_z - 1e-4:
            lines.append(f"G00 Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)

        if op.y is not None:
            lines.append(f"G00 X{op.x:.3f} Y{op.y:.3f}")
            state.cur_y = float(op.y)
        else:
            lines.append(f"G00 X{op.x:.3f}")
        state.cur_x = float(op.x)

        code = op.cycle.upper()
        if code not in ("G81", "G83", "G85"):
            code = "G83" if (op.peck_q is not None and op.peck_q > 0.0) else "G81"

        if (header.is_lathe or self._plane_code(header) == "G18") and code in ("G81", "G83") and op.y is None:
            if op.comment:
                lines.append(format_comment(op.comment))
            lines.append(f"G00 Z{op.r_plane:.3f}")
            state.cur_z = float(op.r_plane)
            feed_word = self._fmt_feed(op.feed, state)
            if code == "G83":
                peck = op.peck_q if (op.peck_q is not None and op.peck_q > 0.0) else 3.0
                cur_depth = float(op.r_plane)
                prev_bottom = float(op.r_plane)
                while cur_depth > op.z_bottom + 1e-6:
                    next_z = max(float(op.z_bottom), cur_depth - peck)
                    if prev_bottom < op.r_plane - 1e-4:
                        reentry_z = min(float(op.r_plane), prev_bottom + 0.5)
                        lines.append(f"G00 Z{reentry_z:.3f}")
                    lines.append(f"G01 Z{next_z:.3f} {feed_word}")
                    lines.append(f"G00 Z{op.r_plane:.3f}")
                    prev_bottom = next_z
                    cur_depth = next_z
            else:
                lines.append(f"G01 Z{op.z_bottom:.3f} {feed_word}")
                if op.dwell_p is not None and op.dwell_p > 0.0:
                    lines.append(f"G04 P{op.dwell_p:.3f}")
                lines.append(f"G00 Z{op.r_plane:.3f}")
            retract_z = op.retract_z if op.retract_z is not None else header.safe_z
            if retract_z > op.r_plane + 1e-4:
                lines.append(f"G00 Z{retract_z:.3f}")
                state.cur_z = float(retract_z)
            else:
                state.cur_z = float(op.r_plane)
            state.active_feed = float(op.feed)
            state.any_motion = True
            return

        words = [code, f"X{op.x:.3f}"]
        if op.y is not None:
            words.append(f"Y{op.y:.3f}")
        words.extend([f"Z{op.z_bottom:.3f}", f"R{op.r_plane:.3f}"])
        if code == "G83":
            peck = op.peck_q if (op.peck_q is not None and op.peck_q > 0.0) else 3.0
            words.append(f"Q{peck:.3f}")
        if op.dwell_p is not None and op.dwell_p > 0.0:
            words.append(f"P{op.dwell_p:.3f}")
        words.append(self._fmt_feed(op.feed, state))
        if op.comment:
            words.append(format_comment(op.comment))
        lines.append(" ".join(words))
        lines.append("G80")

        retract_z = op.retract_z if op.retract_z is not None else header.safe_z
        lines.append(f"G00 Z{retract_z:.3f}")
        state.cur_z = float(retract_z)
        state.active_feed = float(op.feed)
        state.any_motion = True

    def emit_rigid_tap(
        self,
        op: RigidTapOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if state.cur_z < header.safe_z - 1e-4:
            lines.append(f"G00 Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)

        lines.append(f"G00 X{op.x:.3f} Y{op.y:.3f}")
        state.cur_x = float(op.x)
        state.cur_y = float(op.y)

        rpm = max(50, int(op.spindle_rpm or state.active_rpm or 500))
        feed = op.effective_feed()
        tap_code = "G74" if op.left_hand else "G84"

        lines.append(f"M29 S{rpm}")
        words = [
            tap_code,
            f"X{op.x:.3f}",
            f"Y{op.y:.3f}",
            f"Z{op.z_bottom:.3f}",
            f"R{op.r_plane:.3f}",
            self._fmt_feed(feed, state),
        ]
        if op.comment:
            words.append(format_comment(op.comment))
        lines.append(" ".join(words))
        lines.append("G80")

        retract_z = op.retract_z if op.retract_z is not None else header.safe_z
        lines.append(f"G00 Z{retract_z:.3f}")
        state.cur_z = float(retract_z)
        state.active_rpm = rpm
        state.active_feed = feed
        state.any_motion = True

    def emit_twp_activate(
        self,
        op: TiltedWorkPlaneOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if op.comment:
            lines.append(format_comment(op.comment))
        if state.twp_active:
            lines.append("G69")
            state.twp_active = False
        if not state.retracted_z or state.any_motion:
            lines.append("G53 G00 Z0.0")
            state.retracted_z = True

        is_tilted = (
            abs(op.b_deg) > 1e-3
            or abs(op.c_deg) > 1e-3
            or abs(op.origin_x) > 1e-4
            or abs(op.origin_y) > 1e-4
            or abs(op.origin_z) > 1e-4
        )
        if abs(op.b_deg - state.cur_b) > 1e-3 or abs(op.c_deg - state.cur_c) > 1e-3:
            lines.append("M11")
            lines.append(f"G00 B{op.b_deg:.3f} C{op.c_deg:.3f}")
            lines.append("M10")
            state.cur_b = float(op.b_deg)
            state.cur_c = float(op.c_deg)

        if is_tilted:
            lines.append(
                f"G68.2 X{op.origin_x:.4f} Y{op.origin_y:.4f} Z{op.origin_z:.4f} "
                f"I{op.euler_i:.3f} J{op.euler_j:.3f} K{op.euler_k:.3f}"
            )
            lines.append("G53.1")
            state.twp_active = True

        h_num = state.active_tool if state.active_tool is not None else 1
        if not state.spindle_on and state.active_rpm > 0:
            lines.append(f"S{state.active_rpm} M03")
            state.spindle_on = True
        lines.append(f"G00 G43 H{h_num:02d} Z{op.safe_z:.3f}")
        if not state.coolant_on:
            lines.append("M08")
            state.coolant_on = True
        state.cur_x = 0.0
        state.cur_y = 0.0
        state.cur_z = float(op.safe_z)
        state.any_motion = True
        state.retracted_z = False

    def emit_twp_cancel(
        self,
        op: CancelTiltedWorkPlaneOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if op.comment:
            lines.append(format_comment(op.comment))
        z_ret = op.safe_z if op.safe_z is not None else header.safe_z
        if state.cur_z < z_ret - 1e-4:
            lines.append(f"G00 Z{z_ret:.3f}")
            state.cur_z = float(z_ret)
        if state.coolant_on:
            lines.append("M09")
            state.coolant_on = False
        if state.spindle_on:
            lines.append("M05")
            state.spindle_on = False
        if state.twp_active:
            lines.append("G69")
            state.twp_active = False
        lines.append("G53 G00 Z0.0")
        state.retracted_z = True
        if op.return_home_bc and (abs(state.cur_b) > 1e-3 or abs(state.cur_c) > 1e-3):
            lines.append("M11")
            lines.append("G00 B0.0 C0.0")
            lines.append("M10")
            state.cur_b = 0.0
            state.cur_c = 0.0

    def emit_footer(self, header: ProgramHeader, state: _EmitState, lines: list[str]) -> None:
        self._safe_retract(header, state, lines)
        if state.coolant_on:
            lines.append("M09")
            state.coolant_on = False
        if state.spindle_on or not header.is_laser:
            lines.append("M05")
            state.spindle_on = False
        if state.twp_active:
            lines.append("G69")
            state.twp_active = False
        if abs(state.cur_b) > 1e-3 or abs(state.cur_c) > 1e-3:
            lines.append("G53 G00 Z0.0")
            lines.append("M11")
            lines.append("G00 B0.0 C0.0")
            lines.append("M10")
            state.cur_b = 0.0
            state.cur_c = 0.0
        else:
            home_cmd = "G28 G91 Z0." if state.any_motion else "G00 G28 G91 Z0."
            lines.append(home_cmd)
            lines.append("G90")
        lines.append("M30")
        lines.append("%")
