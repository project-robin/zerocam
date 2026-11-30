export type PostProcessorId = 'fanuc' | 'haas' | 'grbl';

export interface HealthResponse {
  status: string;
  drex_model?: string;
  nace_configured?: boolean;
  fixtures?: number | string[] | FixtureEntry[];
}

export interface FixtureEntry {
  id: string;
  name: string;
  path?: string;
  files?: string[];
}

export interface FixturesResponse {
  fixtures: FixtureEntry[];
}

export interface BoundingBox {
  x_min?: number;
  x_max?: number;
  y_min?: number;
  y_max?: number;
  z_min?: number;
  z_max?: number;
  xmin?: number;
  xmax?: number;
  ymin?: number;
  ymax?: number;
  zmin?: number;
  zmax?: number;
  dx?: number;
  dy?: number;
  dz?: number;
  center?: [number, number, number];
}

export interface OrientedBoundingBox {
  center: [number, number, number];
  extents: [number, number, number];
  axes?: [number, number, number][];
  volume_mm3?: number;
  min_dimension_mm?: number;
  mid_dimension_mm?: number;
  max_dimension_mm?: number;
}

export interface PlanarFaceInfo {
  face_index?: number;
  normal: [number, number, number];
  center?: [number, number, number];
  area_mm2: number;
  z_level?: number | null;
  is_horizontal?: boolean;
  is_vertical?: boolean;
  orientation?: string;
}

export interface CylindricalFaceInfo {
  face_index?: number;
  radius_mm: number;
  diameter_mm?: number;
  height_mm?: number;
  area_mm2?: number;
  is_concave?: boolean;
  angular_span_deg?: number;
  is_full_cylinder?: boolean;
}

export interface HoleFeature {
  hole_id?: string;
  center?: [number, number, number];
  axis_direction?: [number, number, number];
  diameter_mm: number;
  depth_mm: number;
  is_through?: boolean;
  hole_type?: string;
  counterbore_diameter_mm?: number | null;
  counterbore_depth_mm?: number | null;
  countersink_angle_deg?: number | null;
  thread_callout?: string | null;
  tolerance_callout?: string | null;
  accessible_from?: string[];
  is_angled?: boolean;
  tilt_from_cardinal_deg?: number;
}

export interface ThreadedHoleFeature {
  thread_id?: string;
  center: [number, number, number];
  axis_direction?: [number, number, number];
  major_diameter_mm: number;
  minor_diameter_mm: number;
  pitch_mm: number;
  depth_mm: number;
  is_internal?: boolean;
  is_through?: boolean;
  standard_guess?: string | null;
  face_indices?: number[];
  accessible_from?: string[];
}

export interface PocketFeature {
  pocket_id?: string;
  center?: [number, number, number];
  width_mm?: number;
  length_mm?: number;
  depth_mm: number;
  min_corner_radius_mm?: number | null;
  depth_to_radius_ratio?: number | null;
  depth_to_width_ratio?: number | null;
  is_open?: boolean;
  is_stepped?: boolean;
  has_islands?: boolean;
  accessible_from?: string[];
}

export interface UndercutFeature {
  undercut_id?: string;
  description?: string;
  region_bbox?: BoundingBox | null;
  blocked_axes?: string[];
  requires_5_axis?: boolean;
  is_unmachinable_3_axis?: boolean;
}

export interface SheetMetalInfo {
  is_sheet_metal: boolean;
  thickness_mm?: number | null;
  thickness_uniformity_ratio?: number;
  flat_area_mm2?: number;
  bend_count?: number;
}

export interface BodyFeatures {
  body_id: string;
  name: string;
  solid_index?: number;
  volume_mm3: number;
  surface_area_mm2: number;
  center_of_mass: [number, number, number];
  bbox: BoundingBox;
  mcs_bbox?: BoundingBox | null;
  mcs_translation?: [number, number, number];
  obb?: OrientedBoundingBox | null;
  planar_faces?: PlanarFaceInfo[];
  cylindrical_faces?: CylindricalFaceInfo[];
  face_counts?: Record<string, number>;
  holes?: HoleFeature[];
  threaded_holes?: ThreadedHoleFeature[];
  pockets?: PocketFeature[];
  undercuts?: UndercutFeature[];
  sheet_metal?: SheetMetalInfo | null;
  is_rotationally_symmetric?: boolean;
  rotational_symmetry_score?: number;
  rotational_axis?: [number, number, number] | null;
  requires_multi_setup?: boolean;
  accessible_setup_axes?: string[];
  recommended_setup_orientations?: string[];
  min_internal_corner_radius_mm?: number | null;
  max_depth_to_radius_ratio?: number | null;
  has_3d_sloped_surfaces?: boolean;
  sloped_face_count?: number;
  large_fillet_radius_mm?: number | null;
  cots_signature_hints?: string[];
  dfm_geometric_flags?: string[];
  stl_path?: string | null;
  stl_filename?: string;
  stl_url?: string;
  multiview_png_path?: string | null;
  render_views?: Record<string, string>;
}

export interface AssemblyAnalysis {
  step_path?: string;
  source_step?: string;
  assembly_name?: string;
  units?: string;
  body_count: number;
  bodies: BodyFeatures[];
  assembly_bbox?: BoundingBox | null;
  warnings?: string[];
}

export interface DrexTelemetry {
  model?: string;
  endpoint?: string;
  request_id?: string | null;
  latency_ms?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  estimated_cost_usd?: number;
  cost_usd?: number;
  image_count?: number;
  payload_bytes?: number;
  retry_count?: number;
  status_code?: number | null;
  fallback_used?: boolean;
}

export interface DrexQuestionResult {
  question_id?: string;
  question: string;
  criterion?: string;
  verdict?: string | null;
  answer?: string | null;
  probability?: number | null;
  confidence?: number | null;
  rationale?: string;
  telemetry?: DrexTelemetry | null;
}

export interface DrexBodyDecision {
  body_id?: string;
  body_name?: string;
  process_probabilities?: Record<string, number>;
  material_probabilities?: Record<string, number>;
  finish_probabilities?: Record<string, number>;
  tolerance_probabilities?: Record<string, number>;
  risk_probabilities?: Record<string, number>;
  recommended_process?: string;
  inferred_material?: string | null;
  inferred_finish?: string | null;
  drawing_callouts?: string[];
  tolerances_detected?: string[];
  thread_callouts?: string[];
  surface_finish_ra_um?: number | null;
  dfm_risk_probability?: number;
  dfm_flags?: string[];
  ambiguities?: string[];
  image_1_cad_multiview_path?: string | null;
  image_2_drawing_path?: string | null;
  questions?: DrexQuestionResult[];
  total_tokens?: number;
  total_cost_usd?: number;
  total_latency_ms?: number;
  part_category?: string;
  cots_probability?: number;
  matched_drawing_page?: number | null;
  drex_model_used?: string;
}

export interface DfmRedesignRecommendation {
  feature_id?: string;
  issue: string;
  recommended_change: string;
  current_process?: string;
  target_process?: string;
  current_unit_cost_usd?: number;
  redesigned_unit_cost_usd?: number;
  estimated_savings_usd_per_unit?: number;
}

export interface PartPolicyDecision {
  body_id?: string;
  body_name: string;
  process: string;
  is_machinable?: boolean;
  material_id?: string;
  material_name?: string;
  finish?: string;
  quantity?: number;
  setup_count?: number;
  setups?: string[];
  tightest_tolerance_mm?: number | null;
  surface_finish_ra_um?: number | null;
  thread_callouts?: string[];
  drawing_callouts_injected?: string[];
  dfm_reasons?: string[];
  escalations?: string[];
  requires_human_review?: boolean;
  escalation_required?: boolean;
  tight_tolerance_active?: boolean;
  thread_tap_active?: boolean;
  surface_roughness_active?: boolean;
  injected_cam_modifiers?: Record<string, unknown>;
  drex_decision?: DrexBodyDecision | null;
  policy_rules_triggered?: string[];
  part_category?: string;
  is_cots?: boolean;
  cots_unit_cost_usd?: number;
  matched_drawing_page?: number | null;
  redesign_recommendations?: DfmRedesignRecommendation[];
}

export interface ToolSpec {
  tool_id: string;
  tool_number?: number;
  name: string;
  tool_type?: string;
  diameter_mm: number;
  flute_count?: number;
  flute_length_mm?: number;
  stickout_mm?: number;
  max_rpm?: number;
  tool_material?: string;
}

export interface ToolpathMove {
  move_type?:
    | 'rapid'
    | 'linear'
    | 'arc_cw'
    | 'arc_ccw'
    | 'drill_cycle'
    | 'dwell'
    | 'tool_change'
    | string;
  g_code?: string;
  x?: number | null;
  y?: number | null;
  z?: number | null;
  i?: number | null;
  j?: number | null;
  k?: number | null;
  r?: number | null;
  feed_mm_min?: number | null;
  spindle_rpm?: number | null;
  tool_id?: string | null;
  tool_number?: number | null;
  tool_diameter_mm?: number | null;
  operation?: string;
  is_finishing?: boolean;
  line_number?: number | null;
  comment?: string | null;
}

export interface IndexedPlaneInfo {
  plane_id: string;
  label?: string;
  b_deg: number;
  c_deg: number;
  euler_zxz_deg?: [number, number, number];
  origin_mm?: [number, number, number];
  normal?: [number, number, number];
  twp_code?: string;
}

export interface MachineEnvelopeInfo {
  machine_name?: string;
  b_min_deg?: number;
  b_max_deg?: number;
  c_min_deg?: number;
  c_max_deg?: number;
  vise_keepout_z_mm?: number;
}

export interface ProcessComparisonInfo {
  selected_process?: string;
  clamping_count_3plus2?: number;
  indexed_plane_count?: number;
  setup_time_3plus2_min?: number;
  setup_cost_3plus2_usd?: number;
  hourly_rate_3plus2_usd?: number;
  equivalent_3axis_setups?: number;
  setup_time_3axis_min?: number;
  setup_cost_3axis_usd?: number;
  hourly_rate_3axis_usd?: number;
  machining_cost_3axis_usd?: number;
  three_axis_feasible?: boolean;
  summary?: string;
}

export interface SetupProgram {
  setup_id: string;
  process?: string;
  work_offset?: string;
  wcs?: string;
  orientation_axis?: string;
  jaw_orientation?: string;
  setup_rotation_euler_deg?: [number, number, number];
  post_processor?: PostProcessorId | string;
  plane_mode?: string;
  nc_path?: string | null;
  gcode_text?: string;
  dxf_path?: string | null;
  tools_used?: ToolSpec[];
  moves?: ToolpathMove[];
  estimated_cycle_time_sec?: number;
  tool_change_count?: number;
  stock_bbox?: BoundingBox | null;
  part_bbox?: BoundingBox | null;
  fixture_keepout_max_z?: number | null;
  indexed_planes?: IndexedPlaneInfo[];
  rotary_b_deg?: number;
  rotary_c_deg?: number;
  clamping_count?: number;
  machine_envelope?: MachineEnvelopeInfo | null;
}

export interface DfmRejection {
  body_id?: string;
  body_name?: string;
  rejected: boolean;
  reasons?: string[];
  failed_features?: string[];
  recommendations?: string[];
  max_depth_to_radius_ratio?: number | null;
  has_undercuts?: boolean;
  report_path?: string | null;
}

export interface CamResult {
  body_id?: string;
  body_name: string;
  process: string;
  material_id?: string;
  status?: 'compiled' | 'rejected' | 'failed' | string;
  setups?: SetupProgram[];
  dfm_rejection?: DfmRejection | null;
  dxf_path?: string | null;
  total_cycle_time_sec?: number;
  warnings?: string[];
  post_processor?: PostProcessorId | string;
  setup_sheet_html_path?: string | null;
  setup_sheet_json_path?: string | null;
}

export interface VerificationIssue {
  code: string;
  severity?: 'error' | 'warning' | string;
  message: string;
  setup_id?: string | null;
  line_number?: number | null;
  gcode_line?: string | null;
  position?: [number, number, number] | null;
  measured_value?: number | null;
  limit_value?: number | null;
  unit?: string | null;
  repaired?: boolean;
}

export interface PhysicsSample {
  line_number?: number;
  setup_id?: string;
  t_sec?: number;
  x?: number;
  y?: number;
  z?: number;
  operation?: string;
  tool_id?: string | null;
  tool_diameter_mm?: number;
  spindle_rpm?: number;
  feed_mm_min?: number;
  axial_doc_mm?: number;
  radial_woc_mm?: number;
  mrr_cm3_min?: number;
  cutting_force_n?: number;
  spindle_power_kw?: number;
  torque_nm?: number;
  deflection_mm?: number;
  deflection_limit_mm?: number;
  is_finishing?: boolean;
}

export interface RepairAttempt {
  iteration: number;
  setup_id?: string | null;
  issues_before?: string[];
  actions_taken?: string[];
  feed_scale_factor?: number | null;
  doc_scale_factor?: number | null;
  rpm_capped_to?: number | null;
  clearance_z_adjusted_to?: number | null;
  passed_after?: boolean;
  issues_after?: string[];
}

export interface Independent3DVerification {
  backend?: string;
  camotics_used?: boolean;
  max_gouge_depth_mm: number;
  max_undercut_excess_mm: number;
  p95_surface_deviation_mm: number;
  tolerance_limit_mm?: number;
  passed: boolean;
  gouge_point_count?: number;
  sampled_points?: number;
  heatmap_path?: string | null;
  summary?: string;
}

export interface DeviationHeatmapData {
  vertices: Array<[number, number, number]> | number[][];
  deviations_mm: number[];
  tolerance_limit_mm?: number;
  body_id?: string;
  body_name?: string;
  setup_id?: string;
  max_gouge_depth_mm?: number;
  max_undercut_excess_mm?: number;
  p95_surface_deviation_mm?: number;
}

export interface VerificationReport {
  body_id?: string;
  body_name: string;
  setup_id?: string;
  passed: boolean;
  status?: 'PASS' | 'FAIL' | 'SKIPPED' | string;
  voxel_resolution_mm?: number;
  stock_removed_pct?: number;
  target_completeness_pct?: number;
  removal_completeness_pct?: number;
  gouge_voxel_count?: number;
  excess_voxel_count?: number;
  fixture_collision_count?: number;
  rapid_collision_count?: number;
  physics_violation_count?: number;
  expected_removable_volume_mm3?: number;
  removed_volume_mm3?: number;
  gouge_volume_mm3?: number;
  max_cutting_force_n?: number;
  max_spindle_power_kw?: number;
  max_torque_nm?: number;
  max_deflection_mm?: number;
  max_rpm_observed?: number;
  estimated_cycle_time_sec?: number;
  issues?: VerificationIssue[];
  physics_samples?: PhysicsSample[];
  repair_attempts?: RepairAttempt[];
  repair_iterations_used?: number;
  certificate_hash?: string;
  verified_at_utc?: string | null;
  report_path?: string | null;
  independent_3d?: Independent3DVerification | null;
  deviation_heatmap_path?: string | null;
}

export interface BarNestingResult {
  material_id?: string;
  stock_form?: 'rectangular_bar' | 'round_bar' | 'sheet_plate' | string;
  stock_spec_label?: string;
  part_stock_dx_mm?: number;
  part_stock_dy_mm?: number;
  part_stock_dz_mm?: number;
  commercial_bar_length_mm?: number;
  commercial_bar_width_mm?: number;
  commercial_bar_height_mm?: number;
  commercial_bar_diameter_mm?: number | null;
  kerf_mm?: number;
  facing_allowance_mm?: number;
  parts_per_bar?: number;
  bars_required?: number;
  utilization_pct?: number;
  scrap_pct?: number;
  raw_stock_weight_kg?: number;
  finished_part_weight_kg?: number;
  raw_material_cost_total_usd?: number;
  raw_material_cost_per_part_usd?: number;
}

export interface CostBreakdown {
  material_cost_usd?: number;
  machining_cost_usd?: number;
  setup_cost_usd?: number;
  finish_cost_usd?: number;
  inspection_cost_usd?: number;
  tooling_wear_cost_usd?: number;
  overhead_and_margin_usd?: number;
  unit_cost_usd?: number;
  total_cost_usd?: number;
}

export interface QuantityBreak {
  quantity: number;
  unit_price_usd: number;
  total_price_usd: number;
  lead_time_days?: number;
  bars_required?: number;
  scrap_pct?: number;
  cost_breakdown?: CostBreakdown | null;
}

export interface PartQuote {
  body_id?: string;
  body_name: string;
  process?: string;
  material_id?: string;
  finish?: string;
  status?: 'quoted' | 'dfm_rejected' | 'failed' | 'cots' | string;
  requested_quantity?: number;
  cycle_time_sec?: number;
  setup_time_min?: number;
  nesting?: BarNestingResult | null;
  unit_price_usd?: number;
  total_price_usd?: number;
  cost_breakdown?: CostBreakdown | null;
  quantity_breaks?: QuantityBreak[];
  verification_certificate_hash?: string | null;
  verification_passed?: boolean;
  rejection_reasons?: string[];
  notes?: string[];
  process_comparison?: ProcessComparisonInfo | null;
}

export interface FaiCharacteristic {
  char_id: string;
  body_id: string;
  body_name: string;
  feature_type: string;
  description: string;
  nominal: string;
  tolerance: string;
  upper_limit?: string | null;
  lower_limit?: string | null;
  inspection_method: string;
  source_provenance?: string;
}

export interface FaiPlan {
  job_id?: string;
  standard?: string;
  characteristics: FaiCharacteristic[];
  report_path?: string | null;
}

export interface CotsBomItem {
  body_id: string;
  body_name: string;
  category: string;
  description: string;
  quantity: number;
  unit_cost_usd: number;
  total_cost_usd: number;
  vendor_hint?: string;
}

export interface SetupSheetToolEntry {
  tool_number?: number;
  tool_code?: string;
  tool_id?: string;
  name?: string;
  description?: string;
  diameter_mm?: number;
  flute_length_mm?: number;
  min_stickout_mm?: number;
  stickout_mm?: number;
  max_rpm?: number;
  peak_power_kw?: number;
  peak_spindle_power_kw?: number;
  peak_deflection_mm?: number;
}

export interface SetupSheetBilletDims {
  dx?: number;
  dy?: number;
  dz?: number;
  label?: string;
}

export interface SetupSheetSetupEntry {
  setup_id: string;
  wcs?: string;
  work_offset?: string;
  orientation_axis?: string;
  jaw_orientation?: string;
  post_processor?: string;
  estimated_cycle_time_sec?: number;
  cycle_time_sec?: number;
  billet_dimensions_mm?: SetupSheetBilletDims;
  billet_mm?: SetupSheetBilletDims | [number, number, number] | string;
  stock_size_mm?: SetupSheetBilletDims | [number, number, number] | string;
  stock_bbox?: BoundingBox | null;
  nc_filename?: string | null;
  tools?: SetupSheetToolEntry[];
  tool_table?: SetupSheetToolEntry[];
}

export interface SetupSheetData {
  body_id?: string;
  body_name?: string;
  material_id?: string;
  material_name?: string;
  process?: string;
  post_processor?: string;
  total_cycle_time_sec?: number;
  billet_dimensions_mm?: SetupSheetBilletDims;
  billet_mm?: SetupSheetBilletDims | [number, number, number] | string;
  stock_size_mm?: SetupSheetBilletDims | [number, number, number] | string;
  setups?: SetupSheetSetupEntry[];
  html_path?: string | null;
  json_path?: string | null;
}

export interface AssemblyQuote {
  rfq_id?: string;
  assembly_name?: string;
  requested_quantity?: number;
  currency?: string;
  part_quotes?: PartQuote[];
  quantity_breaks?: QuantityBreak[];
  subtotal_machinable_usd?: number;
  total_price_usd?: number;
  estimated_lead_time_days?: number;
  rush_requested?: boolean;
  drex_total_tokens?: number;
  drex_total_cost_usd?: number;
  verification_summary?: Record<string, unknown>;
  assumptions?: string[];
  escalations?: string[];
  quote_json_path?: string | null;
  quote_md_path?: string | null;
  cots_bom?: CotsBomItem[];
  cots_total_usd?: number;
}

export interface ArtifactFile {
  name: string;
  url: string;
  kind?: string;
  body_name?: string;
  size_bytes?: number;
}

export interface CompileManifest {
  job_id: string;
  rfq_name: string;
  compiled_at: string;
  total_duration_sec: number;
  total_drex_cost_usd: number;
  status?: string;
  post_processor?: PostProcessorId | string;
  drex_model_used?: string;
  fai_plan_path?: string | null;
  setup_sheet_paths?: Record<string, string>;
  assembly: AssemblyAnalysis;
  decisions: PartPolicyDecision[];
  cam_results: CamResult[];
  verifications: VerificationReport[];
  quote?: AssemblyQuote | null;
  artifacts: {
    files?: ArtifactFile[];
    [key: string]: unknown;
  };
  errors?: string[];
}
