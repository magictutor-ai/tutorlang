pub mod camera;
pub mod color;
pub mod doc;
pub mod expr;
pub mod layout;
pub mod spatial;
pub mod timeline;

pub use camera::SpatialProjection;
pub use color::{ColorRgba, parse_color_json, resolve_color};
pub use doc::{
    DEFAULT_WORLD_BOUNDS, LatexPartSlice, TutorDoc, extract_latex_part_strings,
    measure_latex_part_offset, strip_part_macros,
};
pub use expr::{CompiledExpr, eval_math_expr};
pub use layout::{
    CanvasAxisSideOptions, CanvasCardAxisOptions, CanvasRect, DecodedCommand, DocNode, DocNodeKind,
    DocNodeStore, LOGICAL_BOARD_SIZE, SayCommandSpec, SpatialViewOptions, WorldTargetRef,
    parse_say_command_spec,
};
pub use timeline::{
    ActiveEnclose, ActiveHighlight, ActiveLink, ActiveSpotlight, CueOp, GateKind, SayBeatCue,
    TimelineEvaluation, TimelineGate, TimelineVisualCue, TutorTimelineRuntime, TweenEasing,
    TweenPose, estimate_speech_duration_ms,
};

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
