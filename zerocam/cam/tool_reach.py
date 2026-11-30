"""Physical tool-reach limits shared by the 3+2 compiler and its verifier.

Real cutters are a short cutting length on a shank: small tools ride on a 3 mm or 6 mm shank, tools of
6 mm and up have a shank of their own diameter. Stiffness is set by the shank, so overhang (stickout from
the holder) is limited per shank diameter, and the depth a tool can cut below its entry is limited per
cutting diameter (beyond it the shank, not the flutes, would be inside the hole).

Limits are deliberately at the long end of catalogue tooling (extra-long-reach / long-series drills run at
reduced feeds), so they only reject tools that cannot exist or would not survive the cut.
"""
from __future__ import annotations

MAX_STICKOUT_PER_SHANK_DIA = 15.0
DRILL_MAX_DEPTH_PER_DIA = 12.0
ENDMILL_MAX_DEPTH_PER_DIA = 10.0


def shank_diameter_mm(cut_dia_mm: float) -> float:
    """Shank of a standard carbide tool with this cutting diameter."""
    d = float(cut_dia_mm)
    if d < 3.0:
        return 3.0
    if d < 6.0:
        return 6.0
    return d


def max_stickout_mm(cut_dia_mm: float) -> float:
    """Longest overhang from the holder a tool of this diameter can run at."""
    return round(MAX_STICKOUT_PER_SHANK_DIA * shank_diameter_mm(cut_dia_mm), 1)


def max_cut_depth_mm(cut_dia_mm: float, is_drill: bool) -> float:
    """Deepest hole/feature below the entry that this tool's cutting length can reach."""
    k = DRILL_MAX_DEPTH_PER_DIA if is_drill else ENDMILL_MAX_DEPTH_PER_DIA
    return round(k * float(cut_dia_mm), 3)
