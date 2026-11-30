"""GRBL / LinuxCNC post-processor with full canned-cycle expansion."""

from __future__ import annotations

from zerocam.cam.posts.ir import (
    BasePostProcessor,
    DrillCycleOp,
    ProgramHeader,
    RigidTapOp,
    ToolChangeOp,
    _EmitState,
    format_comment,
)


class GrblPostProcessor(BasePostProcessor):
    """GRBL / LinuxCNC dialect: no O-block/G43/G49/G28 G91, expands G81/G83/G84/G85."""

    name = "grbl"

    def emit_header(self, header: ProgramHeader, lines: list[str]) -> None:
        units = self._units_code(header)
        plane = self._plane_code(header)
        wcs = header.wcs.strip().upper() or "G54"

        lines.append(format_comment(header.title))
        lines.append(f"G90 {units} {plane} {wcs}")
        if header.is_lathe and header.feed_mode.upper() == "G95":
            lines.append("G95")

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
            if state.spindle_on:
                lines.append("M05")
                state.spindle_on = False
            if state.coolant_on:
                lines.append("M09")
                state.coolant_on = False

        lines.append(self._tool_comment(op))
        lines.append(f"T{op.tool_number:02d} M06")
        state.active_tool = op.tool_number

        if op.spindle_rpm > 0 and not header.is_laser:
            state.active_rpm = int(op.spindle_rpm)
            lines.append(f"S{state.active_rpm} {op.spindle_dir}")
            state.spindle_on = True

        if op.coolant and not header.is_laser:
            lines.append("M08")
            state.coolant_on = True

        if not header.is_lathe:
            lines.append(f"G00 Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)
            state.any_motion = True

    def emit_drill_cycle(
        self,
        op: DrillCycleOp,
        header: ProgramHeader,
        state: _EmitState,
        lines: list[str],
    ) -> None:
        if op.comment:
            lines.append(format_comment(op.comment))

        if not header.is_lathe and state.cur_z < header.safe_z - 1e-4:
            lines.append(f"G00 Z{header.safe_z:.3f}")
            state.cur_z = float(header.safe_z)

        if op.y is not None:
            lines.append(f"G00 X{op.x:.3f} Y{op.y:.3f}")
            state.cur_y = float(op.y)
        else:
            lines.append(f"G00 X{op.x:.3f}")
        state.cur_x = float(op.x)

        lines.append(f"G00 Z{op.r_plane:.3f}")
        state.cur_z = float(op.r_plane)

        code = op.cycle.upper()
        feed_word = self._fmt_feed(op.feed, state)
        if code == "G83":
            peck = op.peck_q if (op.peck_q is not None and op.peck_q > 0.0) else 3.0
            is_g95 = state.feed_mode == "G95"
            retract_f = min(1500.0, max(float(op.feed) * 3.0, 600.0))
            cur_depth = float(op.r_plane)
            prev_bottom = float(op.r_plane)
            while cur_depth > op.z_bottom + 1e-6:
                next_z = max(float(op.z_bottom), cur_depth - peck)
                if prev_bottom < op.r_plane - 1e-4:
                    approach_z = min(float(op.r_plane), prev_bottom + 0.5)
                    if is_g95:
                        lines.append(f"G00 Z{approach_z:.3f}")
                    else:
                        approach_f = min(600.0, max(float(op.feed), float(op.feed) * 2.0))
                        lines.append(f"G01 Z{approach_z:.3f} {self._fmt_feed(approach_f, state)}")
                        state.active_feed = approach_f
                lines.append(f"G01 Z{next_z:.3f} {feed_word}")
                if is_g95:
                    lines.append(f"G00 Z{op.r_plane:.3f}")
                else:
                    lines.append(f"G01 Z{op.r_plane:.3f} {self._fmt_feed(retract_f, state)}")
                prev_bottom = next_z
                cur_depth = next_z
        elif code == "G85":
            lines.append(f"G01 Z{op.z_bottom:.3f} {feed_word}")
            if op.dwell_p is not None and op.dwell_p > 0.0:
                lines.append(f"G04 P{op.dwell_p:.3f}")
            lines.append(f"G01 Z{op.r_plane:.3f} {feed_word}")
        else:
            retract_f = min(1500.0, max(float(op.feed) * 3.0, 600.0))
            lines.append(f"G01 Z{op.z_bottom:.3f} {feed_word}")
            if op.dwell_p is not None and op.dwell_p > 0.0:
                lines.append(f"G04 P{op.dwell_p:.3f}")
            if state.feed_mode == "G95":
                lines.append(f"G00 Z{op.r_plane:.3f}")
            else:
                lines.append(f"G01 Z{op.r_plane:.3f} {self._fmt_feed(retract_f, state)}")

        retract_z = op.retract_z if op.retract_z is not None else header.safe_z
        if retract_z > op.r_plane + 1e-4:
            lines.append(f"G00 Z{retract_z:.3f}")
        state.cur_z = float(retract_z)
        state.active_feed = float(op.feed)
        if not header.is_lathe and op.feed <= 500.0:
            state.last_safe_plunge_feed = float(op.feed)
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

        rpm = max(50, int(op.spindle_rpm or state.active_rpm or 500))
        feed = op.effective_feed()
        feed_word = self._fmt_feed(feed, state)
        fwd_dir = "M04" if op.left_hand else "M03"
        rev_dir = "M03" if op.left_hand else "M04"

        note = op.comment or f"GRBL EXPANDED TAP PITCH={op.pitch_mm:.3f}mm RPM={rpm}"
        lines.append(format_comment(note))
        lines.append(f"G00 X{op.x:.3f} Y{op.y:.3f}")
        state.cur_x = float(op.x)
        state.cur_y = float(op.y)

        lines.append(f"G00 Z{op.r_plane:.3f}")
        lines.append(f"S{rpm} {fwd_dir}")
        lines.append(f"G01 Z{op.z_bottom:.3f} {feed_word}")
        lines.append(f"S{rpm} {rev_dir}")
        lines.append(f"G01 Z{op.r_plane:.3f} {feed_word}")
        lines.append(f"S{rpm} {fwd_dir}")

        retract_z = op.retract_z if op.retract_z is not None else header.safe_z
        if retract_z > op.r_plane + 1e-4:
            lines.append(f"G00 Z{retract_z:.3f}")
        state.cur_z = float(retract_z)
        state.active_rpm = rpm
        state.active_feed = feed
        state.spindle_on = True
        state.any_motion = True

    def emit_footer(self, header: ProgramHeader, state: _EmitState, lines: list[str]) -> None:
        self._safe_retract(header, state, lines)
        lines.append("M05")
        state.spindle_on = False
        lines.append("M09")
        state.coolant_on = False
        lines.append("M30")
