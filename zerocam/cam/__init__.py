"""Deterministic CAM & G-Code Compiler subpackage (Module C)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from zerocam.models import MaterialSpec, ToolSpec

CAM_DIR = Path(__file__).resolve().parent
TOOL_LIBRARY_PATH = CAM_DIR / "tool_library.json"
MATERIALS_DB_PATH = CAM_DIR / "materials.json"


def sanitize_filename(name: str) -> str:
    """Return a filesystem-safe body stem preserving readable identifiers."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "part").strip())
    return cleaned.strip("._") or "part"


def load_tool_library(path: str | Path | None = None) -> list[ToolSpec]:
    """Load cutting tools from zerocam/cam/tool_library.json."""
    target = Path(path) if path is not None else TOOL_LIBRARY_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    items = raw["tools"] if isinstance(raw, dict) and "tools" in raw else raw
    return [ToolSpec.model_validate(item) for item in items]


def load_materials_db(path: str | Path | None = None) -> dict[str, MaterialSpec]:
    """Load engineering material specs keyed by canonical material_id."""
    target = Path(path) if path is not None else MATERIALS_DB_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    items = raw["materials"] if isinstance(raw, dict) and "materials" in raw else raw
    return {spec.material_id.upper(): spec for spec in (MaterialSpec.model_validate(i) for i in items)}


def resolve_material_spec(material_id_or_name: str | None) -> MaterialSpec:
    """Resolve a canonical material ID, alias, or human name to MaterialSpec."""
    db = load_materials_db()
    if not material_id_or_name:
        return db["AL6061-T6"]
    token = material_id_or_name.strip().lower()
    for key, spec in db.items():
        if key.lower() == token or spec.material_id.lower() == token or spec.name.lower() == token:
            return spec
        if any(alias.lower() == token for alias in spec.aliases):
            return spec
    for spec in db.values():
        if token in spec.name.lower() or any(alias.lower() in token for alias in spec.aliases):
            return spec
    return db["AL6061-T6"]


def lookup_tool_speed_and_chipload(tool: ToolSpec, material: MaterialSpec) -> tuple[float, float]:
    """Look up surface speed (m/min) and chipload (mm/tooth) for a tool/material pair."""
    cat = (material.category or "aluminum").strip().lower()
    aliases = [cat]
    if cat in ("steel", "mild_steel"):
        aliases.extend(["mild_steel", "steel"])
    elif cat in ("polymer", "plastic"):
        aliases.extend(["polymer", "plastic"])

    vc = None
    for key in aliases:
        if key in tool.surface_speed_m_min:
            vc = float(tool.surface_speed_m_min[key])
            break
    if vc is None:
        vc = float(material.recommended_vc_m_min)

    fz = None
    for key in aliases:
        if key in tool.chipload_mm_tooth:
            fz = float(tool.chipload_mm_tooth[key])
            break
    if fz is None:
        fz = float(material.recommended_fz_mm)
    return vc, fz


from zerocam.cam.compiler import compile_body_cam  # noqa: E402
from zerocam.cam.lathe_2axis import compile_2axis_lathe  # noqa: E402
from zerocam.cam.mill_3axis import compile_3axis_mill  # noqa: E402
from zerocam.cam.sheet_metal import compile_sheet_metal  # noqa: E402

__all__ = [
    "CAM_DIR",
    "MATERIALS_DB_PATH",
    "TOOL_LIBRARY_PATH",
    "compile_2axis_lathe",
    "compile_3axis_mill",
    "compile_body_cam",
    "compile_sheet_metal",
    "load_materials_db",
    "load_tool_library",
    "lookup_tool_speed_and_chipload",
    "resolve_material_spec",
    "sanitize_filename",
]
