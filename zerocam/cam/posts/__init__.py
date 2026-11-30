"""Industrial CNC post-processors (Fanuc 0i/31i, Haas NGC, GRBL/LinuxCNC)."""

from __future__ import annotations

from zerocam.cam.posts.fanuc import FanucPostProcessor
from zerocam.cam.posts.grbl import GrblPostProcessor
from zerocam.cam.posts.haas import HaasPostProcessor
from zerocam.cam.posts.ir import (
    ArcOp,
    BasePostProcessor,
    CommentOp,
    DrillCycleOp,
    LinearOp,
    ModalOp,
    ProgramHeader,
    ProgramIR,
    RapidOp,
    RigidTapOp,
    ToolChangeOp,
    ToolpathIR,
    ToolpathOp,
    emit_ir,
    format_comment,
    parse_gcode_to_ir,
    repost_gcode,
    sanitize_comment,
)

SUPPORTED_DIALECTS: tuple[str, ...] = ("fanuc", "haas", "grbl")

_REGISTRY: dict[str, type[BasePostProcessor]] = {
    "fanuc": FanucPostProcessor,
    "fanuc_0i": FanucPostProcessor,
    "fanuc_31i": FanucPostProcessor,
    "haas": HaasPostProcessor,
    "haas_ngc": HaasPostProcessor,
    "grbl": GrblPostProcessor,
    "linuxcnc": GrblPostProcessor,
}


def get_post_processor(dialect: str) -> BasePostProcessor:
    """Return a post-processor instance for 'fanuc', 'haas', or 'grbl'."""
    key = (dialect or "fanuc").strip().lower().replace("-", "_").replace(" ", "_")
    cls = _REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            f"Unsupported CNC post-processor dialect {dialect!r}; "
            f"expected one of {SUPPORTED_DIALECTS}"
        )
    return cls()


__all__ = [
    "ArcOp",
    "BasePostProcessor",
    "CommentOp",
    "DrillCycleOp",
    "FanucPostProcessor",
    "GrblPostProcessor",
    "HaasPostProcessor",
    "LinearOp",
    "ModalOp",
    "ProgramHeader",
    "ProgramIR",
    "RapidOp",
    "RigidTapOp",
    "SUPPORTED_DIALECTS",
    "ToolChangeOp",
    "ToolpathIR",
    "ToolpathOp",
    "emit_ir",
    "format_comment",
    "get_post_processor",
    "parse_gcode_to_ir",
    "repost_gcode",
    "sanitize_comment",
]
