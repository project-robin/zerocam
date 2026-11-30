"""Module E — Commercial Raw-Bar Nesting and Binding Quoting Engine."""

from zerocam.quote.nesting import (
    load_materials_db,
    nest_body_stock,
    resolve_material,
)
from zerocam.quote.quoting import (
    estimate_setup_cycle_time_sec,
    quote_assembly,
    quote_part,
    render_quote_markdown,
    write_quote_artifacts,
)

__all__ = [
    "estimate_setup_cycle_time_sec",
    "load_materials_db",
    "nest_body_stock",
    "quote_assembly",
    "quote_part",
    "render_quote_markdown",
    "resolve_material",
    "write_quote_artifacts",
]
