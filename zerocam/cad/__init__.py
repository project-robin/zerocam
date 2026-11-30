"""Module A — Deterministic Multi-Body STEP B-Rep Analyzer and Renderer."""

from zerocam.cad.analyzer import analyze_solid_shape, analyze_step_file
from zerocam.cad.renderer import (
    export_stl,
    extract_feature_edges,
    render_body_artifacts,
    render_multiview_png,
    triangulate_shape,
)

__all__ = [
    "analyze_solid_shape",
    "analyze_step_file",
    "export_stl",
    "extract_feature_edges",
    "render_body_artifacts",
    "render_multiview_png",
    "triangulate_shape",
]
