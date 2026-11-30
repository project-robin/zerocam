"""Comprehensive Pydantic v2 schemas for Zero-CAM Modules A through F."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, computed_field, model_validator

Vector3 = tuple[float, float, float]
Point2D = tuple[float, float]


class ProcessType(str, Enum):
    """Canonical manufacturing process classifications."""

    MILL_3_AXIS = "3_axis_mill"
    MILL_3PLUS2 = "3plus2_indexed_5axis"
    LATHE_2_AXIS = "2_axis_lathe"
    SHEET_METAL_LASER = "sheet_metal_laser"
    UNMACHINABLE = "unmachinable"
    UNSUPPORTED_SHEET_METAL_BENDING = "unsupported_sheet_metal_bending"
    COTS_PURCHASED = "cots_purchased"


class VerificationErrorCode(str, Enum):
    """Canonical error codes produced by the independent physics and voxel verifier."""

    RAPID_COLLISION = "RAPID_COLLISION"
    FIXTURE_COLLISION = "FIXTURE_COLLISION"
    PART_GOUGE = "PART_GOUGE"
    INCOMPLETE_MACHINING = "INCOMPLETE_MACHINING"
    SPINDLE_OVERLOAD = "SPINDLE_OVERLOAD"
    TOOL_DEFLECTION_EXCEEDED = "TOOL_DEFLECTION_EXCEEDED"
    RPM_EXCEEDED = "RPM_EXCEEDED"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    UNSAFE_ROTARY_INDEX = "UNSAFE_ROTARY_INDEX"
    ROTARY_LIMIT_EXCEEDED = "ROTARY_LIMIT_EXCEEDED"
    TWP_NOT_CANCELLED = "TWP_NOT_CANCELLED"
    HOLDER_COLLISION = "HOLDER_COLLISION"
    EMPTY_PROGRAM = "EMPTY_PROGRAM"


# ---------------------------------------------------------------------------
# Module A — CAD / B-Rep Analysis Models
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    """Axis-aligned 3D bounding box in millimeters."""

    model_config = ConfigDict(extra="ignore")

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def dx(self) -> float:
        return round(self.x_max - self.x_min, 6)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def dy(self) -> float:
        return round(self.y_max - self.y_min, 6)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def dz(self) -> float:
        return round(self.z_max - self.z_min, 6)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def center(self) -> Vector3:
        return (
            round((self.x_min + self.x_max) / 2.0, 6),
            round((self.y_min + self.y_max) / 2.0, 6),
            round((self.z_min + self.z_max) / 2.0, 6),
        )


class OrientedBoundingBox(BaseModel):
    """Minimum-volume or PCA-aligned oriented bounding box in millimeters."""

    model_config = ConfigDict(extra="ignore")

    center: Vector3
    extents: Vector3
    axes: list[Vector3] = Field(
        default_factory=lambda: [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    )
    volume_mm3: float = 0.0
    min_dimension_mm: float = 0.0
    mid_dimension_mm: float = 0.0
    max_dimension_mm: float = 0.0

    @model_validator(mode="after")
    def _populate_derived(self) -> "OrientedBoundingBox":
        sorted_dims = sorted(abs(float(v)) for v in self.extents)
        if self.min_dimension_mm == 0.0 and sorted_dims[0] > 0.0:
            self.min_dimension_mm = sorted_dims[0]
        if self.mid_dimension_mm == 0.0 and sorted_dims[1] > 0.0:
            self.mid_dimension_mm = sorted_dims[1]
        if self.max_dimension_mm == 0.0 and sorted_dims[2] > 0.0:
            self.max_dimension_mm = sorted_dims[2]
        if self.volume_mm3 == 0.0:
            self.volume_mm3 = sorted_dims[0] * sorted_dims[1] * sorted_dims[2]
        return self


class PlanarFaceInfo(BaseModel):
    """Extracted planar B-Rep face summary."""

    model_config = ConfigDict(extra="ignore")

    face_index: int = 0
    normal: Vector3
    center: Vector3 = (0.0, 0.0, 0.0)
    area_mm2: float
    z_level: Optional[float] = None
    is_horizontal: bool = False
    is_vertical: bool = False
    orientation: str = "other"
    outer_wire_bbox: Optional[BoundingBox] = None


class CylindricalFaceInfo(BaseModel):
    """Extracted cylindrical B-Rep face summary."""

    model_config = ConfigDict(extra="ignore")

    face_index: int = 0
    axis_origin: Vector3 = (0.0, 0.0, 0.0)
    axis_direction: Vector3 = (0.0, 0.0, 1.0)
    radius_mm: float
    diameter_mm: float = 0.0
    height_mm: float = 0.0
    area_mm2: float = 0.0
    is_concave: bool = True
    angular_span_deg: float = 360.0
    is_full_cylinder: bool = True

    @model_validator(mode="after")
    def _populate_diameter(self) -> "CylindricalFaceInfo":
        if self.diameter_mm == 0.0 and self.radius_mm > 0.0:
            self.diameter_mm = round(2.0 * self.radius_mm, 6)
        return self


class HoleFeature(BaseModel):
    """Detected cylindrical hole, counterbore, or tapped feature."""

    model_config = ConfigDict(extra="ignore")

    hole_id: str = ""
    center: Vector3
    axis_direction: Vector3 = (0.0, 0.0, -1.0)
    diameter_mm: float
    depth_mm: float
    is_through: bool = False
    hole_type: str = "simple"
    counterbore_diameter_mm: Optional[float] = None
    counterbore_depth_mm: Optional[float] = None
    countersink_angle_deg: Optional[float] = None
    thread_callout: Optional[str] = None
    tolerance_callout: Optional[str] = None
    z_top: Optional[float] = None
    z_bottom: Optional[float] = None
    accessible_from: list[str] = Field(default_factory=lambda: ["+Z"])
    is_angled: bool = False
    tilt_from_cardinal_deg: float = 0.0


class ThreadedHoleFeature(BaseModel):
    """Detected 3D modeled helical/threaded hole or external thread feature."""

    model_config = ConfigDict(extra="ignore")

    thread_id: str = ""
    center: Vector3
    axis_direction: Vector3 = (0.0, 0.0, -1.0)
    major_diameter_mm: float
    minor_diameter_mm: float
    pitch_mm: float
    depth_mm: float
    is_internal: bool = True
    is_through: bool = False
    standard_guess: Optional[str] = None
    face_indices: list[int] = Field(default_factory=list)
    accessible_from: list[str] = Field(default_factory=lambda: ["+Z"])


class PocketFeature(BaseModel):
    """Detected prismatic pocket or slot cavity."""

    model_config = ConfigDict(extra="ignore")

    pocket_id: str = ""
    center: Vector3 = (0.0, 0.0, 0.0)
    width_mm: float = 0.0
    length_mm: float = 0.0
    depth_mm: float
    min_corner_radius_mm: Optional[float] = None
    depth_to_radius_ratio: Optional[float] = None
    depth_to_width_ratio: Optional[float] = None
    z_top: float = 0.0
    z_bottom: float = 0.0
    floor_area_mm2: float = 0.0
    is_open: bool = False
    is_stepped: bool = False
    has_islands: bool = False
    boundary_polygon_2d: list[Point2D] = Field(default_factory=list)
    island_polygons_2d: list[list[Point2D]] = Field(default_factory=list)
    island_z_tops: list[float] = Field(default_factory=list)
    floor_fillet_radius_mm: Optional[float] = None
    top_chamfer_mm: Optional[float] = None
    accessible_from: list[str] = Field(default_factory=lambda: ["+Z"])

    @model_validator(mode="after")
    def _populate_ratios(self) -> "PocketFeature":
        if (
            self.depth_to_radius_ratio is None
            and self.min_corner_radius_mm is not None
            and self.min_corner_radius_mm > 0.0
        ):
            self.depth_to_radius_ratio = round(self.depth_mm / self.min_corner_radius_mm, 4)
        if self.depth_to_width_ratio is None and self.width_mm > 0.0:
            self.depth_to_width_ratio = round(self.depth_mm / self.width_mm, 4)
        return self


class UndercutFeature(BaseModel):
    """Detected undercut or 3-axis inaccessible internal cavity."""

    model_config = ConfigDict(extra="ignore")

    undercut_id: str = ""
    description: str = ""
    region_bbox: Optional[BoundingBox] = None
    center: Vector3 = (0.0, 0.0, 0.0)
    neck_width_mm: Optional[float] = None
    cavity_width_mm: Optional[float] = None
    overhang_depth_mm: Optional[float] = None
    blocked_axes: list[str] = Field(default_factory=list)
    requires_5_axis: bool = False
    is_unmachinable_3_axis: bool = True
    is_reachable_3plus2: bool = False


class SheetMetalInfo(BaseModel):
    """Uniform-thickness plate / sheet-metal classification and 2D profile."""

    model_config = ConfigDict(extra="ignore")

    is_sheet_metal: bool = False
    thickness_mm: Optional[float] = None
    thickness_uniformity_ratio: float = 0.0
    flat_area_mm2: float = 0.0
    bend_count: int = 0
    outer_contour_2d: list[Point2D] = Field(default_factory=list)
    inner_cutouts_2d: list[list[Point2D]] = Field(default_factory=list)
    hole_cutouts: list[HoleFeature] = Field(default_factory=list)
    primary_normal: Vector3 = (0.0, 0.0, 1.0)


class BodyFeatures(BaseModel):
    """Complete B-Rep geometric and manufacturability analysis for a single solid body."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    name: str
    solid_index: int = 0
    volume_mm3: float
    surface_area_mm2: float
    center_of_mass: Vector3
    bbox: BoundingBox
    mcs_bbox: Optional[BoundingBox] = None
    mcs_translation: Vector3 = (0.0, 0.0, 0.0)
    mcs_rotation_matrix: Optional[list[list[float]]] = None
    obb: Optional[OrientedBoundingBox] = None
    outer_contour_2d: list[Point2D] = Field(default_factory=list)
    planar_faces: list[PlanarFaceInfo] = Field(default_factory=list)
    cylindrical_faces: list[CylindricalFaceInfo] = Field(default_factory=list)
    face_counts: dict[str, int] = Field(default_factory=dict)
    holes: list[HoleFeature] = Field(default_factory=list)
    pockets: list[PocketFeature] = Field(default_factory=list)
    undercuts: list[UndercutFeature] = Field(default_factory=list)
    sheet_metal: SheetMetalInfo = Field(default_factory=SheetMetalInfo)
    is_rotationally_symmetric: bool = False
    rotational_symmetry_score: float = 0.0
    rotational_axis: Optional[Vector3] = None
    lathe_profile_radii_mm: list[Point2D] = Field(default_factory=list)
    requires_multi_setup: bool = False
    accessible_setup_axes: list[str] = Field(default_factory=lambda: ["+Z"])
    min_internal_corner_radius_mm: Optional[float] = None
    max_depth_to_radius_ratio: Optional[float] = None
    dfm_geometric_flags: list[str] = Field(default_factory=list)
    stl_path: Optional[str] = None
    multiview_png_path: Optional[str] = None
    render_views: dict[str, str] = Field(default_factory=dict)
    step_transform_matrix: Optional[list[list[float]]] = None
    top_chamfer_mm: Optional[float] = None
    threaded_holes: list[ThreadedHoleFeature] = Field(default_factory=list)
    has_3d_sloped_surfaces: bool = False
    sloped_face_count: int = 0
    large_fillet_radius_mm: Optional[float] = None
    cots_signature_hints: list[str] = Field(default_factory=list)
    recommended_setup_orientations: list[str] = Field(default_factory=lambda: ["+Z"])
    has_true_internal_undercut: bool = False
    indexed_orientations_3plus2: list[dict[str, Any]] = Field(default_factory=list)
    instance_count: int = Field(default=1, ge=1)
    instance_body_ids: list[str] = Field(default_factory=list)
    process_comparison: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def _sync_multiview_png(self) -> "BodyFeatures":
        if not self.multiview_png_path and self.render_views.get("multiview"):
            self.multiview_png_path = self.render_views["multiview"]
        elif self.multiview_png_path and not self.render_views.get("multiview"):
            self.render_views["multiview"] = self.multiview_png_path
        return self


class AssemblyAnalysis(BaseModel):
    """Multi-body XCAF STEP analysis across all solid bodies in an assembly."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    step_path: str = Field(
        default="",
        validation_alias=AliasChoices("step_path", "source_step"),
    )
    assembly_name: str = ""
    units: str = "mm"
    body_count: int = 0
    raw_body_count: int = 0
    bodies: list[BodyFeatures] = Field(default_factory=list)
    assembly_bbox: Optional[BoundingBox] = None
    warnings: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def source_step(self) -> str:
        return self.step_path

    @model_validator(mode="after")
    def _sync_body_count(self) -> "AssemblyAnalysis":
        if self.body_count == 0 and self.bodies:
            self.body_count = len(self.bodies)
        return self


# ---------------------------------------------------------------------------
# Module B — Drex Max v1.1 & Policy Decision Models
# ---------------------------------------------------------------------------


class DrexTelemetry(BaseModel):
    """Per-request telemetry and cost tracking for Drex Max v1.1 calls."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    model: str = "drex-max-v1.1"
    endpoint: str = "/v1/systemone"
    request_id: Optional[str] = None
    latency_ms: float = Field(
        default=0.0,
        validation_alias=AliasChoices("latency_ms", "evaluation_time_ms"),
    )
    prompt_tokens: int = Field(
        default=0,
        validation_alias=AliasChoices("prompt_tokens", "input_tokens"),
    )
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    image_count: int = 0
    payload_bytes: int = 0
    retry_count: int = 0
    status_code: Optional[int] = None
    fallback_used: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def input_tokens(self) -> int:
        return self.prompt_tokens

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evaluation_time_ms(self) -> float:
        return self.latency_ms


class DrexQuestionResult(BaseModel):
    """Single multimodal criterion evaluation returned by Drex Max v1.1."""

    model_config = ConfigDict(extra="ignore")

    question_id: str = ""
    question: str
    criterion: str = ""
    verdict: Optional[str] = None
    answer: Optional[str] = None
    probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    raw_response: Optional[dict[str, Any]] = None
    rationale: str = ""
    telemetry: Optional[DrexTelemetry] = None


class DrexBodyDecision(BaseModel):
    """Aggregated Drex multimodal inference output for a single CAD body."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    process_probabilities: dict[str, float] = Field(default_factory=dict)
    material_probabilities: dict[str, float] = Field(default_factory=dict)
    finish_probabilities: dict[str, float] = Field(default_factory=dict)
    tolerance_probabilities: dict[str, float] = Field(default_factory=dict)
    risk_probabilities: dict[str, float] = Field(default_factory=dict)
    recommended_process: str = ""
    inferred_material: Optional[str] = None
    inferred_finish: Optional[str] = None
    drawing_callouts: list[str] = Field(default_factory=list)
    tolerances_detected: list[str] = Field(default_factory=list)
    thread_callouts: list[str] = Field(default_factory=list)
    surface_finish_ra_um: Optional[float] = None
    dfm_risk_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    dfm_flags: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    image_1_cad_multiview_path: Optional[str] = None
    image_2_drawing_path: Optional[str] = None
    questions: list[DrexQuestionResult] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    part_category: str = "custom_machined"
    cots_probability: float = 0.0
    matched_drawing_page: Optional[int] = None
    drex_model_used: str = ""


class DfmRedesignRecommendation(BaseModel):
    """Actionable DFM redesign recommendation with estimated unit-cost savings."""

    model_config = ConfigDict(extra="ignore")

    feature_id: str = ""
    issue: str
    recommended_change: str
    current_process: str = "5_axis_or_edm"
    target_process: str = "cnc_3axis_mill"
    current_unit_cost_usd: float = 0.0
    redesigned_unit_cost_usd: float = 0.0
    estimated_savings_usd_per_unit: float = 0.0


class FeatureBinding(BaseModel):
    """Drawing callouts tied to specific B-Rep features (holes, planar faces) instead of the whole part.

    A property set to None is not bound: the part-level rule applies to it (today's behaviour).
    An empty list means "bound, and no feature carries this callout".
    """

    model_config = ConfigDict(extra="ignore")

    source: str = "drex_per_feature"
    drex_model: str = ""
    tight_hole_ids: Optional[list[str]] = None
    tapped_hole_ids: Optional[list[str]] = None
    ra_face_indices: Optional[list[int]] = None
    ra_top_face: bool = False
    ra_bottom_face: bool = False
    ra_pocket_ids: list[str] = Field(default_factory=list)
    hole_probabilities: dict[str, dict[str, float]] = Field(default_factory=dict)
    ra_rounds: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = 1.0  # weakest decisive answer behind the bound properties (p for yes, 1-p for no)
    fallbacks: list[str] = Field(default_factory=list)

    @property
    def any_bound(self) -> bool:
        return self.tight_hole_ids is not None or self.tapped_hole_ids is not None or self.ra_face_indices is not None
    notes: list[str] = Field(default_factory=list)


class PartPolicyDecision(BaseModel):
    """Deterministic manufacturing policy combining B-Rep invariants and Drex reasoning."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    process: str
    is_machinable: bool = True
    material_id: str = "AL6061-T6"
    material_name: str = "6061-T6 Aluminum"
    finish: str = "as_machined"
    quantity: int = Field(default=1, ge=1)
    setup_count: int = Field(default=1, ge=0)
    setups: list[str] = Field(default_factory=lambda: ["OP10_TOP"])
    tightest_tolerance_mm: Optional[float] = None
    surface_finish_ra_um: Optional[float] = None
    thread_callouts: list[str] = Field(default_factory=list)
    drawing_callouts_injected: list[str] = Field(default_factory=list)
    dfm_reasons: list[str] = Field(default_factory=list)
    escalations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False
    escalation_required: bool = False
    tight_tolerance_active: bool = False
    thread_tap_active: bool = False
    surface_roughness_active: bool = False
    injected_cam_modifiers: dict[str, Any] = Field(default_factory=dict)
    drex_decision: Optional[DrexBodyDecision] = None
    policy_rules_triggered: list[str] = Field(default_factory=list)
    part_category: str = "custom_machined"
    is_cots: bool = False
    cots_unit_cost_usd: float = 0.0
    matched_drawing_page: Optional[int] = None
    redesign_recommendations: list[DfmRedesignRecommendation] = Field(default_factory=list)
    feature_binding: Optional[FeatureBinding] = None

    @model_validator(mode="after")
    def _sync_escalation_flags(self) -> "PartPolicyDecision":
        has_review = "requires_human_review" in self.model_fields_set
        has_esc = "escalation_required" in self.model_fields_set
        if has_esc and not has_review:
            self.requires_human_review = self.escalation_required
        elif has_review and not has_esc:
            self.escalation_required = self.requires_human_review
        elif self.requires_human_review or self.escalation_required:
            self.requires_human_review = True
            self.escalation_required = True
        return self


# ---------------------------------------------------------------------------
# Module C — CAM & G-Code Compiler Models
# ---------------------------------------------------------------------------


class ToolSpec(BaseModel):
    """Cutting tool specification from the CAM tool library."""

    model_config = ConfigDict(extra="ignore")

    tool_id: str
    tool_number: int = 1
    name: str
    tool_type: str
    diameter_mm: float = Field(gt=0.0)
    flute_count: int = Field(default=3, ge=1)
    flute_length_mm: float = 20.0
    stickout_mm: float = 35.0
    shank_diameter_mm: Optional[float] = None
    corner_radius_mm: float = 0.0
    youngs_modulus_gpa: float = 600.0
    tool_material: str = "carbide"
    max_rpm: int = 12000
    max_doc_mm: Optional[float] = None
    max_woc_mm: Optional[float] = None
    surface_speed_m_min: dict[str, float] = Field(default_factory=dict)
    chipload_mm_tooth: dict[str, float] = Field(default_factory=dict)


class MaterialSpec(BaseModel):
    """Engineering workpiece material and commercial stock specification."""

    model_config = ConfigDict(extra="ignore")

    material_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    category: str = "aluminum"
    density_g_cm3: float = 2.70
    specific_cutting_force_kc1_1_mpa: float
    kc_exponent_mc: float = 0.25
    recommended_vc_m_min: float = 250.0
    recommended_fz_mm: float = 0.05
    machinability_factor: float = 1.0
    raw_stock_cost_per_kg_usd: float = 8.0
    available_bar_widths_mm: list[float] = Field(default_factory=list)
    available_bar_heights_mm: list[float] = Field(default_factory=list)
    available_round_diameters_mm: list[float] = Field(default_factory=list)
    available_sheet_thicknesses_mm: list[float] = Field(default_factory=list)


class ToolpathMove(BaseModel):
    """Structured toolpath motion segment emitted by CAM compilers."""

    model_config = ConfigDict(extra="ignore")

    move_type: Literal[
        "rapid",
        "linear",
        "arc_cw",
        "arc_ccw",
        "drill_cycle",
        "dwell",
        "tool_change",
    ] = "linear"
    g_code: str = "G01"
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    i: Optional[float] = None
    j: Optional[float] = None
    k: Optional[float] = None
    r: Optional[float] = None
    feed_mm_min: Optional[float] = None
    spindle_rpm: Optional[int] = None
    tool_id: Optional[str] = None
    tool_number: Optional[int] = None
    tool_diameter_mm: Optional[float] = None
    operation: str = ""
    is_finishing: bool = False
    line_number: Optional[int] = None
    comment: Optional[str] = None


class SetupProgram(BaseModel):
    """Single-setup NC/DXF program and associated toolpath metadata."""

    model_config = ConfigDict(extra="ignore")

    setup_id: str
    process: str = ProcessType.MILL_3_AXIS.value
    work_offset: str = "G54"
    orientation_axis: str = "+Z"
    plane_mode: str = "G17"
    nc_path: Optional[str] = None
    gcode_text: str = ""
    dxf_path: Optional[str] = None
    tools_used: list[ToolSpec] = Field(default_factory=list)
    moves: list[ToolpathMove] = Field(default_factory=list)
    estimated_cycle_time_sec: float = 0.0
    tool_change_count: int = 0
    stock_bbox: Optional[BoundingBox] = None
    part_bbox: Optional[BoundingBox] = None
    fixture_keepout_max_z: Optional[float] = None
    cam_mutations: list[dict[str, Any]] = Field(default_factory=list)
    post_processor: str = "fanuc"
    wcs: str = "G54"
    jaw_orientation: str = "Top face up (+Z)"
    setup_rotation_euler_deg: Vector3 = (0.0, 0.0, 0.0)
    indexed_planes: list[dict[str, Any]] = Field(default_factory=list)
    rotary_b_deg: float = 0.0
    rotary_c_deg: float = 0.0
    clamping_count: int = 1
    machine_envelope: Optional[dict[str, Any]] = None
    coordinate_frame: str = "mcs"

    @model_validator(mode="after")
    def _sync_wcs(self) -> "SetupProgram":
        has_wcs = "wcs" in self.model_fields_set
        has_wo = "work_offset" in self.model_fields_set
        if has_wcs and not has_wo:
            self.work_offset = self.wcs
        elif has_wo and not has_wcs:
            self.wcs = self.work_offset
        return self


class DfmRejection(BaseModel):
    """Structured DFM rejection record for unmachinable bodies."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    rejected: bool = True
    reasons: list[str] = Field(default_factory=list)
    failed_features: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    max_depth_to_radius_ratio: Optional[float] = None
    has_undercuts: bool = False
    report_path: Optional[str] = None


class CamResult(BaseModel):
    """Output of deterministic CAM compilation for one solid body."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    process: str
    material_id: str
    status: Literal["compiled", "rejected", "failed", "cots_purchased"] = "compiled"
    setups: list[SetupProgram] = Field(default_factory=list)
    dfm_rejection: Optional[DfmRejection] = None
    dxf_path: Optional[str] = None
    total_cycle_time_sec: float = 0.0
    multimodal_cam_mutations: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    post_processor: str = "fanuc"
    setup_sheet_html_path: Optional[str] = None
    setup_sheet_json_path: Optional[str] = None

    @model_validator(mode="after")
    def _sync_cam_mutations(self) -> "CamResult":
        if "multimodal_cam_mutations" not in self.model_fields_set and not self.multimodal_cam_mutations:
            collected: list[dict[str, Any]] = []
            for setup in self.setups:
                if setup.cam_mutations:
                    collected.extend(setup.cam_mutations)
            if collected:
                self.multimodal_cam_mutations = collected
        return self


# ---------------------------------------------------------------------------
# Module D — Independent Physics & Voxel Verifier Models
# ---------------------------------------------------------------------------


class VerificationIssue(BaseModel):
    """Single geometry, collision, physics, or syntax failure identified during verification."""

    model_config = ConfigDict(extra="ignore")

    code: VerificationErrorCode
    severity: Literal["error", "warning"] = "error"
    message: str
    setup_id: Optional[str] = None
    line_number: Optional[int] = None
    gcode_line: Optional[str] = None
    position: Optional[Vector3] = None
    measured_value: Optional[float] = None
    limit_value: Optional[float] = None
    unit: Optional[str] = None
    repaired: bool = False


class PhysicsSample(BaseModel):
    """Sampled cutting physics point along a verified NC program."""

    model_config = ConfigDict(extra="ignore")

    line_number: int = 0
    setup_id: str = ""
    t_sec: float = 0.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    operation: str = ""
    tool_id: Optional[str] = None
    tool_diameter_mm: float = 0.0
    spindle_rpm: int = 0
    feed_mm_min: float = 0.0
    axial_doc_mm: float = 0.0
    radial_woc_mm: float = 0.0
    mrr_cm3_min: float = 0.0
    cutting_force_n: float = 0.0
    spindle_power_kw: float = 0.0
    torque_nm: float = 0.0
    deflection_mm: float = 0.0
    deflection_limit_mm: float = 0.05
    is_finishing: bool = False


class RepairAttempt(BaseModel):
    """Closed-loop auto-repair iteration trace."""

    model_config = ConfigDict(extra="ignore")

    iteration: int = Field(ge=1)
    setup_id: Optional[str] = None
    issues_before: list[str] = Field(default_factory=list)
    actions_taken: list[str] = Field(default_factory=list)
    feed_scale_factor: Optional[float] = None
    doc_scale_factor: Optional[float] = None
    rpm_capped_to: Optional[int] = None
    clearance_z_adjusted_to: Optional[float] = None
    passed_after: bool = False
    issues_after: list[str] = Field(default_factory=list)


class Independent3DVerification(BaseModel):
    """Independent 3D swept-tool geometric verification metrics and heatmap reference."""

    model_config = ConfigDict(extra="ignore")

    backend: str = "swept_brep_kdtree"
    camotics_used: bool = False
    max_gouge_depth_mm: float = 0.0
    max_undercut_excess_mm: float = 0.0
    p95_surface_deviation_mm: float = 0.0
    tolerance_limit_mm: float = 0.05
    passed: bool = True
    gouge_point_count: int = 0
    sampled_points: int = 0
    heatmap_path: Optional[str] = None
    summary: str = ""


class VerificationReport(BaseModel):
    """Complete geometry voxel + physics verification report with proof certificate hash."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    body_id: str = ""
    body_name: str = ""
    setup_id: str = ""
    passed: bool
    status: Literal["PASS", "FAIL", "SKIPPED"] = "PASS"
    voxel_resolution_mm: float = 0.5
    stock_removed_pct: float = 0.0
    target_completeness_pct: float = Field(
        default=0.0,
        validation_alias=AliasChoices("target_completeness_pct", "removal_completeness_pct"),
    )
    gouge_voxel_count: int = 0
    excess_voxel_count: int = 0
    fixture_collision_count: int = 0
    rapid_collision_count: int = 0
    physics_violation_count: int = 0
    expected_removable_volume_mm3: float = 0.0
    removed_volume_mm3: float = 0.0
    gouge_volume_mm3: float = 0.0
    max_cutting_force_n: float = 0.0
    max_spindle_power_kw: float = 0.0
    max_torque_nm: float = 0.0
    max_deflection_mm: float = 0.0
    max_rpm_observed: int = 0
    estimated_cycle_time_sec: float = 0.0
    issues: list[VerificationIssue] = Field(default_factory=list)
    physics_samples: list[PhysicsSample] = Field(default_factory=list)
    repair_attempts: list[RepairAttempt] = Field(default_factory=list)
    repair_iterations_used: int = 0
    certificate_hash: str = ""
    verified_at_utc: Optional[str] = None
    report_path: Optional[str] = None
    is_chained_multisetup: bool = False
    third_party_validation: dict[str, Any] = Field(default_factory=dict)
    independent_3d: Optional[Independent3DVerification] = None
    deviation_heatmap_path: Optional[str] = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def removal_completeness_pct(self) -> float:
        return self.target_completeness_pct

    @model_validator(mode="after")
    def _sync_status_default(self) -> "VerificationReport":
        if "status" not in self.model_fields_set:
            self.status = "PASS" if self.passed else "FAIL"
        return self


# ---------------------------------------------------------------------------
# Module E & F — Quoting & End-to-End Pipeline Models
# ---------------------------------------------------------------------------


class BarNestingResult(BaseModel):
    """Commercial stock selection, kerf/facing nesting, and scrap metrics."""

    model_config = ConfigDict(extra="ignore")

    material_id: str
    stock_form: Literal["rectangular_bar", "round_bar", "sheet_plate"] = "rectangular_bar"
    stock_spec_label: str = ""
    part_stock_dx_mm: float = 0.0
    part_stock_dy_mm: float = 0.0
    part_stock_dz_mm: float = 0.0
    commercial_bar_length_mm: float = 3000.0
    commercial_bar_width_mm: float = 0.0
    commercial_bar_height_mm: float = 0.0
    commercial_bar_diameter_mm: Optional[float] = None
    kerf_mm: float = 3.0
    facing_allowance_mm: float = 1.0
    parts_per_bar: int = Field(default=1, ge=1)
    bars_required: int = Field(default=1, ge=1)
    utilization_pct: float = 0.0
    scrap_pct: float = 0.0
    raw_stock_weight_kg: float = 0.0
    finished_part_weight_kg: float = 0.0
    raw_material_cost_total_usd: float = 0.0
    raw_material_cost_per_part_usd: float = 0.0


class CostBreakdown(BaseModel):
    """Itemized manufacturing cost breakdown."""

    model_config = ConfigDict(extra="ignore")

    material_cost_usd: float = 0.0
    machining_cost_usd: float = 0.0
    setup_cost_usd: float = 0.0
    tooling_wear_cost_usd: float = 0.0
    finish_cost_usd: float = 0.0
    inspection_cost_usd: float = 0.0
    overhead_and_margin_usd: float = 0.0
    unit_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class QuantityBreak(BaseModel):
    """Pricing tier at a specific order quantity."""

    model_config = ConfigDict(extra="ignore")

    quantity: int = Field(ge=1)
    unit_price_usd: float
    total_price_usd: float
    lead_time_days: int = 5
    bars_required: int = 1
    scrap_pct: float = 0.0
    cost_breakdown: Optional[CostBreakdown] = None


class PartQuote(BaseModel):
    """Binding manufacturing quote for a single CAD body."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    process: str
    material_id: str
    finish: str = "as_machined"
    status: Literal["quoted", "dfm_rejected", "failed"] = "quoted"
    requested_quantity: int = Field(default=1, ge=1)
    cycle_time_sec: float = 0.0
    setup_time_min: float = 15.0
    nesting: Optional[BarNestingResult] = None
    unit_price_usd: float = 0.0
    total_price_usd: float = 0.0
    cost_breakdown: Optional[CostBreakdown] = None
    quantity_breaks: list[QuantityBreak] = Field(default_factory=list)
    verification_certificate_hash: Optional[str] = None
    verification_passed: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    instance_count: int = Field(default=1, ge=1)
    instance_body_ids: list[str] = Field(default_factory=list)
    process_comparison: Optional[dict[str, Any]] = None


class FaiCharacteristic(BaseModel):
    """Single First Article Inspection (AS9102) dimensional/callout characteristic."""

    model_config = ConfigDict(extra="ignore")

    char_id: str
    body_id: str
    body_name: str
    feature_type: str
    description: str
    nominal: str
    tolerance: str
    upper_limit: Optional[str] = None
    lower_limit: Optional[str] = None
    inspection_method: str
    source_provenance: str = "cad_brep"


class FaiPlan(BaseModel):
    """First Article Inspection plan across an RFQ job."""

    model_config = ConfigDict(extra="ignore")

    job_id: str = ""
    standard: str = "AS9102-RevC"
    characteristics: list[FaiCharacteristic] = Field(default_factory=list)
    report_path: Optional[str] = None


class CotsBomItem(BaseModel):
    """Commercial off-the-shelf (COTS) hardware line item excluded from custom machining."""

    model_config = ConfigDict(extra="ignore")

    body_id: str
    body_name: str
    category: str
    description: str
    quantity: int = 1
    unit_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    vendor_hint: str = "McMaster-Carr / COTS"
    instance_count: int = Field(default=1, ge=1)
    instance_body_ids: list[str] = Field(default_factory=list)
    process_comparison: Optional[dict[str, Any]] = None


class AssemblyQuote(BaseModel):
    """Assembly-level binding quote aggregating all constituent parts."""

    model_config = ConfigDict(extra="ignore")

    rfq_id: str = ""
    assembly_name: str = ""
    requested_quantity: int = Field(default=1, ge=1)
    currency: str = "USD"
    part_quotes: list[PartQuote] = Field(default_factory=list)
    quantity_breaks: list[QuantityBreak] = Field(default_factory=list)
    subtotal_machinable_usd: float = 0.0
    total_price_usd: float = 0.0
    estimated_lead_time_days: int = 7
    rush_requested: bool = False
    drex_total_tokens: int = 0
    drex_total_cost_usd: float = 0.0
    verification_summary: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    escalations: list[str] = Field(default_factory=list)
    quote_json_path: Optional[str] = None
    quote_md_path: Optional[str] = None
    cots_bom: list[CotsBomItem] = Field(default_factory=list)
    cots_total_usd: float = 0.0


class RfqBundle(BaseModel):
    """Parsed contents of an incoming RFQ directory."""

    model_config = ConfigDict(extra="ignore")

    rfq_dir: str
    rfq_name: str
    step_files: list[str] = Field(default_factory=list)
    primary_step_file: Optional[str] = None
    email_files: list[str] = Field(default_factory=list)
    raw_email_text: str = ""
    drawing_source_files: list[str] = Field(default_factory=list)
    drawing_png_files: list[str] = Field(default_factory=list)
    requested_quantity: int = Field(default=1, ge=1)
    extracted_quantities: list[int] = Field(default_factory=list)
    material_hints: list[str] = Field(default_factory=list)
    finish_hints: list[str] = Field(default_factory=list)
    tolerance_hints: list[str] = Field(default_factory=list)
    rush_requested: bool = False
    warnings: list[str] = Field(default_factory=list)
    pdf_page_images: dict[int, str] = Field(default_factory=dict)
    pdf_page_texts: dict[int, str] = Field(default_factory=dict)


class CompileManifest(BaseModel):
    """Top-level pipeline compilation manifest linking all stages A-F."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    job_id: str = Field(
        default="",
        validation_alias=AliasChoices("job_id", "run_id"),
    )
    rfq_name: str = ""
    compiled_at: str = Field(
        default="",
        validation_alias=AliasChoices("compiled_at", "created_at_utc"),
    )
    total_duration_sec: float = 0.0
    total_drex_cost_usd: float = 0.0
    rfq_bundle: Optional[RfqBundle] = None
    output_dir: str = ""
    status: Literal["completed", "partial", "failed"] = "completed"
    assembly: Optional[AssemblyAnalysis] = Field(
        default=None,
        validation_alias=AliasChoices("assembly", "assembly_analysis"),
    )
    decisions: list[PartPolicyDecision] = Field(
        default_factory=list,
        validation_alias=AliasChoices("decisions", "policy_decisions"),
    )
    cam_results: list[CamResult] = Field(default_factory=list)
    verifications: list[VerificationReport] = Field(
        default_factory=list,
        validation_alias=AliasChoices("verifications", "verification_reports"),
    )
    quote: Optional[AssemblyQuote] = Field(
        default=None,
        validation_alias=AliasChoices("quote", "assembly_quote"),
    )
    multimodal_cam_mutations: list[dict[str, Any]] = Field(default_factory=list)
    third_party_validation: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    post_processor: str = "fanuc"
    drex_model_used: str = ""
    fai_plan_path: Optional[str] = None
    setup_sheet_paths: dict[str, str] = Field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.job_id

    @property
    def created_at_utc(self) -> str:
        return self.compiled_at

    @property
    def assembly_analysis(self) -> Optional[AssemblyAnalysis]:
        return self.assembly

    @property
    def policy_decisions(self) -> list[PartPolicyDecision]:
        return self.decisions

    @property
    def verification_reports(self) -> list[VerificationReport]:
        return self.verifications

    @property
    def assembly_quote(self) -> Optional[AssemblyQuote]:
        return self.quote

    @model_validator(mode="after")
    def _populate_defaults(self) -> "CompileManifest":
        if not self.rfq_name and self.rfq_bundle is not None:
            self.rfq_name = self.rfq_bundle.rfq_name
        if self.total_drex_cost_usd == 0.0 and self.quote is not None:
            self.total_drex_cost_usd = self.quote.drex_total_cost_usd
        if "multimodal_cam_mutations" not in self.model_fields_set and not self.multimodal_cam_mutations and self.cam_results:
            collected: list[dict[str, Any]] = []
            for cam in self.cam_results:
                if cam.multimodal_cam_mutations:
                    collected.extend(cam.multimodal_cam_mutations)
                else:
                    for setup in cam.setups:
                        if setup.cam_mutations:
                            collected.extend(setup.cam_mutations)
            if collected:
                self.multimodal_cam_mutations = collected
        return self
