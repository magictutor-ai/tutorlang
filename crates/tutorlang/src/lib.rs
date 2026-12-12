pub use tutorlang_dragology::{
    D2ChainRequest, D2DragFrame, DragSession, lerp_scene_tree, node_world_bounds,
};
pub use tutorlang_dsl::{
    CompiledScenePlan, SceneProgram, StateControl, StateControlKind, StateDriver, StateLoopMode,
    TutorLangSession,
};
pub use tutorlang_geom::spatial;
pub use tutorlang_geom::{
    CanvasAxisSideOptions, CanvasCardAxisOptions, CanvasRect, ColorRgba, CompiledExpr, CueOp,
    DecodedCommand, DocNode, DocNodeKind, DocNodeStore, GateKind, LOGICAL_BOARD_SIZE,
    LatexPartSlice, SayBeatCue, SpatialProjection, SpatialViewOptions, TimelineEvaluation,
    TimelineGate, TutorDoc, TutorTimelineRuntime, TweenEasing, TweenPose, WorldTargetRef,
    estimate_speech_duration_ms, eval_math_expr, measure_latex_part_offset, resolve_color,
    strip_part_macros,
};
pub use tutorlang_ir::{
    BlockLocator, BodyCouplingRef, BodyDeclSpec, BodyStateSpec, BodyStaticSolidSpec,
    BodyTelemetryReading, ChannelKindSpec, ChannelWritePolicy, CompiledFormula, ContactTargetSpec,
    DEFAULT_PRIMARY_HEX, DomainDeclSpec, DragSpec, EnergyEndpointSpec, ExchangeLocateSpec,
    ExchangeOobMode, FieldBodyStressCouplingSpec, FieldEdgeSpec, FieldPostOpSpec,
    FieldProjectionKind, FieldRegionSpec, FieldSolidSpec, FieldStateSpec, FluidBoundarySpec,
    FluidPredictOpSpec, ForceRuleKind, GraphEdgeSpec, GraphNodeSpec, GraphStateSpec, GridKind,
    InputDeclSpec, JointDeclSpec, JointKindSpec, LineStyleKind, MeasureReduceKind, MeasureSpec,
    ModelState, NodeGeom, PALETTE_CYCLE, ParsedSpeechMarkdown, ParticleEnsembleSpec,
    ParticleStateSpec, PlanEdgeMode, PlanIntegrator, PlanMeasureSource, PlanMeasureSpec,
    PlanNodeSpec, PointStyleKind, PolylineFadeKind, RuleDeclSpec, SceneColor, SceneNode,
    SceneParamCouplingSpec, ScenePlanSpec, SceneTelemetry, SceneTree, ScriptCommand,
    ScriptDiagnostic, ScriptEvalResult, SimMatterFill, SimMatterMembrane, SimMatterSpecies,
    SimMediumSpec, SimObstacleSpec, SimSliceSpec, SimStateDeclSpec, SpeechSpanMap,
    StateChannelDecl, SystemStateSpec, SystemStateVarSpec, SystemStepMode, TelemetryReading,
    TexLayoutItem, TexLayoutResult, TexPartBox, TexPathCmd, TractionModelSpec, Transform2D,
    VaryConstraint, VaryParam, ViewBounds, VolumeField3D, colormap_is_diverging,
    node_to_world_obstacle, parse_speech_markdown, resolve_node_world_port, sample_scalar_colormap,
};
pub use tutorlang_starlark::{
    ActiveTraceGuard, BlockSplitter, CompiledSymRule, CompiledWgslRule, EdgeMode, FieldGridCtx,
    GraphCsr, GraphDir, GraphReduceOp, GraphStepCtx, NoExtProvider, PartNbProp, PartProp,
    PartReduceOp, ParticleCpuState, ParticleSpeciesMeta, ParticleStepCtx, RuleIntegrator,
    SourceBlock, SymExtFieldVal, SymExtProvider, SymExtResource, SymInputVal, SymParamBinding,
    SymRuleMode, SymVecVal, compile_expr_str_to_sym_rule, compile_sym_graph_to_wgsl,
    compile_sym_particle_to_wgsl, compile_sym_rule_to_wgsl, eval_sym_field_rates_f32_ext,
    eval_sym_init_field_f32, eval_sym_scalar_f64, eval_sym_scalar_f64_ext, eval_sym_system_f64,
    eval_sym_system_f64_ext, is_tracing_sandbox, step_sym_field_f32, step_sym_graph_f32,
    step_sym_particle_f64, step_sym_particle_f64_ext, step_sym_system_f64, trace_graph_rule,
    trace_particle_rule, trace_plan_field_init_fn, trace_plan_graph_rule,
    trace_plan_particle_force, trace_plan_particle_rule, trace_plan_sym_rule, trace_sym_scalar_obs,
    tutor_dialect,
};
pub use tutorlang_tex::{
    TutorTex, compile_formula, convert_span_markup_for_tex, layout_tex, strip_span_markup,
    tex_to_scene_nodes,
};
