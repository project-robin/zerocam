"""Module D — Independent Physics & Voxel Stock-Removal Verifier."""

from zerocam.verify.gcode_parser import (
    GCodeSyntaxError,
    ParsedGCodeProgram,
    ParsedSegment,
    ToolAnnotation,
    parse_gcode_file,
    parse_gcode_text,
)
from zerocam.verify.physics import (
    CutEngagement,
    PhysicsEvaluationResult,
    evaluate_cutting_physics,
    load_materials_catalog,
    load_tool_catalog,
    resolve_material_spec,
    resolve_tool_spec,
)
from zerocam.verify.repair import verify_and_repair_body
from zerocam.verify.verifier import (
    compute_certificate_hash,
    normalize_process_type,
    verify_2setup_programs,
    verify_nc_program,
)
from zerocam.verify.voxel_sim import (
    Chained2SetupSimulationResult,
    VoxelGridSpec,
    VoxelSimulationResult,
    load_triangles_canonical_mcs,
    simulate_2setup_flip_voxel,
    simulate_3axis_voxel,
    voxelize_mesh_to_mcs_masks,
)

__all__ = [
    "Chained2SetupSimulationResult",
    "CutEngagement",
    "GCodeSyntaxError",
    "ParsedGCodeProgram",
    "ParsedSegment",
    "PhysicsEvaluationResult",
    "ToolAnnotation",
    "VoxelGridSpec",
    "VoxelSimulationResult",
    "compute_certificate_hash",
    "evaluate_cutting_physics",
    "load_materials_catalog",
    "load_tool_catalog",
    "load_triangles_canonical_mcs",
    "normalize_process_type",
    "parse_gcode_file",
    "parse_gcode_text",
    "resolve_material_spec",
    "resolve_tool_spec",
    "simulate_2setup_flip_voxel",
    "simulate_3axis_voxel",
    "verify_2setup_programs",
    "verify_and_repair_body",
    "verify_nc_program",
    "voxelize_mesh_to_mcs_masks",
]
