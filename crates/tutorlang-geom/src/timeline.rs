use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use tutorlang_ir::ScriptCommand;

use crate::layout::{
    DecodedCommand, WorldTargetRef, extract_entity_ref, extract_target_ref, parse_say_command_spec,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TweenEasing {
    Linear,
    InQuad,
    OutQuad,
    #[default]
    InOut,
}

fn parse_easing(val: Option<&JsonValue>) -> TweenEasing {
    match val.and_then(|v| v.as_str()) {
        Some("linear") => TweenEasing::Linear,
        Some("inQuad") => TweenEasing::InQuad,
        Some("outQuad") => TweenEasing::OutQuad,
        _ => TweenEasing::InOut,
    }
}

fn parse_hex_color(val: Option<&JsonValue>) -> Option<u32> {
    let raw = val.and_then(|v| v.as_str())?.trim();
    let inner = raw
        .strip_prefix("Color(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(raw)
        .trim();
    let hex = inner.strip_prefix('#').unwrap_or(inner);
    if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn apply_easing(t: f64, easing: TweenEasing) -> f64 {
    let x = t.clamp(0.0, 1.0);
    match easing {
        TweenEasing::Linear => x,
        TweenEasing::InQuad => x * x,
        TweenEasing::OutQuad => 1.0 - (1.0 - x) * (1.0 - x),
        TweenEasing::InOut => {
            if x < 0.5 {
                2.0 * x * x
            } else {
                1.0 - (-2.0 * x + 2.0).powi(2) / 2.0
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueOp {
    Spotlight,
    Highlight,
    Link,
    Enclose,
    Write,
    Tween,
    To,
    CameraFocus,
    CameraFit,
    Show,
    Hide,
}

impl CueOp {
    pub fn from_str(s: &str) -> Option<Self> {
        Some(match s {
            "spotlight" => Self::Spotlight,
            "highlight" => Self::Highlight,
            "link" => Self::Link,
            "enclose" => Self::Enclose,
            "write" => Self::Write,
            "tween" => Self::Tween,
            "to" => Self::To,
            "camera_focus" => Self::CameraFocus,
            "camera_fit" => Self::CameraFit,
            "show" => Self::Show,
            "hide" => Self::Hide,
            _ => return None,
        })
    }
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineVisualCue {
    pub seq: u32,
    pub op: CueOp,
    pub at: String,
    pub start_offset_ms: f64,
    pub duration_ms: f64,
    #[serde(default)]
    pub auto_duration: bool,
    pub target_ids: Vec<String>,
    pub target_refs: Vec<WorldTargetRef>,
    pub label: Option<String>,
    #[serde(default = "default_true")]
    pub arc: bool,
    pub link_from: Option<WorldTargetRef>,
    pub link_to: Option<WorldTargetRef>,
    pub tween_props: HashMap<String, f64>,
    #[serde(default)]
    pub state_patch: serde_json::Map<String, serde_json::Value>,
    pub easing: TweenEasing,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_hex: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GateKind {
    Drag,
    Choice,
    Input,
    Expect,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineGate {
    pub seq: u32,
    pub kind: GateKind,
    pub card_id: String,
    pub target_id: String,
    pub prompt: String,
    pub options: Vec<String>,
    pub expected: Option<String>,
    #[serde(default)]
    pub expected_state: serde_json::Map<String, serde_json::Value>,
    pub unlocked: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SayBeatCue {
    pub beat_id: String,
    pub seq: u32,
    pub card_id: String,
    pub text: String,
    pub speech_text: String,
    pub caption_text: String,
    pub keywords: Vec<String>,
    pub speech_duration_ms: f64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub wait_after_ms: f64,
    pub total_duration_ms: f64,
    pub start_ms: f64,
    pub keyword_times_ms: HashMap<String, f64>,
    pub cues: Vec<TimelineVisualCue>,
    pub gate_after: Option<TimelineGate>,
    pub tts_aligned: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_markdown: Option<String>,
}

fn is_zero(value: &f64) -> bool {
    *value == 0.0
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TweenPose {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub value: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveLink {
    pub seq: u32,
    pub progress: f64,
    pub label: String,
    pub arc: bool,
    pub from: WorldTargetRef,
    pub to: WorldTargetRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_hex: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveHighlight {
    pub target: WorldTargetRef,
    pub progress: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_hex: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveEnclose {
    pub seq: u32,
    pub targets: Vec<WorldTargetRef>,
    pub label: String,
    pub progress: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_hex: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveSpotlight {
    pub view_id: String,
    pub target_nodes: HashSet<String>,
    /// 柔和淡入/淡出后的聚光强度 `0.0..=1.0`。
    pub strength: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimelineEvaluation {
    pub time_ms: f64,
    pub active_beat_index: Option<usize>,
    pub active_beat: Option<SayBeatCue>,
    pub focused_card_id: Option<String>,
    pub camera_fit_card_ids: Vec<String>,
    pub active_caption: String,
    pub blocked_by_gate: Option<TimelineGate>,
    pub active_links: Vec<ActiveLink>,
    pub write_progresses: HashMap<String, f64>,
    pub card_reveals: HashMap<String, f64>,
    #[serde(default)]
    pub card_start_ms: HashMap<String, f64>,
    pub element_reveals: HashMap<String, f64>,
    pub active_spotlights: HashMap<String, ActiveSpotlight>,
    pub active_highlights: Vec<ActiveHighlight>,
    pub active_encloses: Vec<ActiveEnclose>,
    pub tween_poses: HashMap<String, TweenPose>,
    /// V2 D2 视口时间线状态跃迁列表：`view_id -> [(patch, eased_progress)]`。
    pub d2_transitions: HashMap<String, Vec<(serde_json::Map<String, serde_json::Value>, f64)>>,
    pub ended: bool,
}

/// 按 UTF-16 码元 4 字/秒估算旁白时长，下限 500ms（对齐原 TS `estimateSpeechDurationMs`）。
pub fn estimate_speech_duration_ms(text: &str) -> f64 {
    let utf16_len = text.encode_utf16().count() as f64;
    ((utf16_len / 4.0) * 1000.0).round().max(500.0)
}

fn estimate_keyword_times_ms(
    speech_text: &str,
    caption_text: &str,
    raw_markdown: Option<&str>,
    duration_ms: f64,
    keywords: &[String],
) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    let haystack = if !speech_text.is_empty() {
        speech_text
    } else {
        caption_text
    };
    let parsed_raw = raw_markdown.map(tutorlang_ir::parse_speech_markdown);
    let total_chars = haystack.chars().count().max(1) as f64;
    for kw in keywords {
        if let Some(byte_idx) = haystack.find(kw.as_str()) {
            let char_idx = haystack[..byte_idx].chars().count() as f64;
            let t = ((char_idx / total_chars) * duration_ms).clamp(0.0, duration_ms);
            out.insert(kw.clone(), t);
        } else if let Some(parsed) = parsed_raw.as_ref()
            && let Some(byte_idx) = parsed.display_plain.find(kw.as_str())
        {
            let disp_char = parsed.display_plain[..byte_idx].chars().count();
            let frac = parsed.display_char_to_speech_fraction(disp_char);
            let t = (frac * duration_ms).clamp(0.0, duration_ms);
            out.insert(kw.clone(), t);
        } else {
            out.insert(kw.clone(), 0.0);
        }
    }
    out
}

fn resolve_cue_offset_ms(
    at: &str,
    speech_duration_ms: f64,
    keyword_times: &HashMap<String, f64>,
) -> f64 {
    if at.is_empty() || at == "start" {
        return 0.0;
    }
    if at == "end" {
        return (speech_duration_ms - 200.0).max(0.0);
    }
    keyword_times.get(at).copied().unwrap_or(0.0)
}

fn extract_tween_numeric_props(
    kwargs: &serde_json::Map<String, JsonValue>,
) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    for (k, v) in kwargs {
        if (k == "x" || k == "y" || k == "value")
            && let Some(num) = v.as_f64().filter(|x| x.is_finite())
        {
            out.insert(k.clone(), num);
        } else if k == "to" {
            if let Some(arr) = v.as_array() {
                if let Some(x) = arr
                    .first()
                    .and_then(|n| n.as_f64())
                    .filter(|n| n.is_finite())
                {
                    out.insert("x".to_owned(), x);
                }
                if let Some(y) = arr
                    .get(1)
                    .and_then(|n| n.as_f64())
                    .filter(|n| n.is_finite())
                {
                    out.insert("y".to_owned(), y);
                }
            } else if let Some(num) = v.as_f64().filter(|n| n.is_finite()) {
                out.insert("value".to_owned(), num);
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
struct EntityScheduleRecord {
    id: String,
    card_id: String,
    order_in_card: usize,
    explicit_beat_index: Option<usize>,
}

fn is_entity_creation_op(op: &str) -> bool {
    matches!(
        op,
        "point"
            | "circle"
            | "segment"
            | "line"
            | "ray"
            | "vector"
            | "polygon"
            | "polyline"
            | "angle"
            | "arc"
            | "function"
            | "integral"
            | "integral_between"
            | "upper_sum"
            | "lower_sum"
            | "left_sum"
            | "rectangle_sum"
            | "trapezoidal_sum"
            | "parametric"
            | "implicit"
            | "inequality"
            | "tangent"
            | "intersection"
            | "midpoint"
            | "perpendicular"
            | "perpendicular_bisector"
            | "locus"
            | "parallel"
            | "trace"
            | "text"
            | "tex"
            | "box"
            | "arrow"
            | "image"
            | "table"
            | "video"
            | "audio"
            | "slider"
            | "point_3d"
            | "segment_3d"
            | "line_3d"
            | "ray_3d"
            | "vector_3d"
            | "plane_3d"
            | "polygon_3d"
            | "tetrahedron_3d"
            | "prism_3d"
            | "pyramid_3d"
            | "sphere_3d"
            | "cube_3d"
            | "cylinder_3d"
            | "cone_3d"
            | "surface_3d"
            | "parametric_surface_3d"
            | "curve_3d"
            | "path_3d"
            | "circle_3d"
            | "ellipse_3d"
            | "intersect_conic_3d"
            | "locus_3d"
            | "text_3d"
            | "angle_3d"
    )
}

/// 流式微节拍时间轴控制器。
#[derive(Clone, Debug, Default)]
pub struct TutorTimelineRuntime {
    beats: Vec<SayBeatCue>,
    open_beat: Option<SayBeatCue>,
    active_card_id: String,
    base_poses: HashMap<String, TweenPose>,
    gates_by_seq: HashMap<u32, TimelineGate>,
    entity_schedules: Vec<EntityScheduleRecord>,
    card_entity_counts: HashMap<String, usize>,
    explicit_write_or_show_targets: HashSet<String>,
    total_duration_ms: f64,
}

impl TutorTimelineRuntime {
    pub fn reset(&mut self) {
        self.beats.clear();
        self.open_beat = None;
        self.active_card_id.clear();
        self.base_poses.clear();
        self.gates_by_seq.clear();
        self.entity_schedules.clear();
        self.card_entity_counts.clear();
        self.explicit_write_or_show_targets.clear();
        self.total_duration_ms = 0.0;
    }

    pub fn ingest_ir_commands(&mut self, commands: &[ScriptCommand]) -> Vec<SayBeatCue> {
        let decoded: Vec<DecodedCommand> = commands.iter().map(DecodedCommand::from_ir).collect();
        self.ingest_commands(&decoded)
    }

    pub fn ingest_commands(&mut self, commands: &[DecodedCommand]) -> Vec<SayBeatCue> {
        let mut newly_sealed = Vec::new();

        for cmd in commands {
            if is_entity_creation_op(&cmd.op) {
                let owner_card = if !cmd.container_id.is_empty() {
                    cmd.container_id.clone()
                } else {
                    self.active_card_id.clone()
                };
                if !owner_card.is_empty() && !cmd.id.is_empty() {
                    let count = self
                        .card_entity_counts
                        .entry(owner_card.clone())
                        .or_insert(0);
                    let order_in_card = *count;
                    *count += 1;
                    self.entity_schedules.push(EntityScheduleRecord {
                        id: cmd.id.clone(),
                        card_id: owner_card,
                        order_in_card,
                        explicit_beat_index: self.open_beat.as_ref().map(|_| self.beats.len()),
                    });
                }
            }

            if cmd.op == "point" {
                if let Some(arr) = cmd.args.first().and_then(|v| v.as_array()) {
                    if let (Some(x), Some(y)) = (
                        arr.first().and_then(|v| v.as_f64()),
                        arr.get(1).and_then(|v| v.as_f64()),
                    ) {
                        self.base_poses.insert(
                            cmd.id.clone(),
                            TweenPose {
                                x: Some(x),
                                y: Some(y),
                                value: None,
                            },
                        );
                    }
                } else if let (Some(x), Some(y)) = (
                    cmd.args.first().and_then(|v| v.as_f64()),
                    cmd.args.get(1).and_then(|v| v.as_f64()),
                ) {
                    self.base_poses.insert(
                        cmd.id.clone(),
                        TweenPose {
                            x: Some(x),
                            y: Some(y),
                            value: None,
                        },
                    );
                }
                continue;
            }

            if cmd.op == "box" {
                if let Some(arr) = cmd.args.first().and_then(|v| v.as_array())
                    && let (Some(x), Some(y)) = (
                        arr.first().and_then(|v| v.as_f64()),
                        arr.get(1).and_then(|v| v.as_f64()),
                    )
                {
                    self.base_poses.insert(
                        cmd.id.clone(),
                        TweenPose {
                            x: Some(x),
                            y: Some(y),
                            value: None,
                        },
                    );
                }
                continue;
            }

            if cmd.op == "slider" {
                let val = cmd
                    .kwargs
                    .get("value")
                    .or_else(|| cmd.kwargs.get("default"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                self.base_poses.insert(
                    cmd.id.clone(),
                    TweenPose {
                        x: None,
                        y: None,
                        value: Some(val),
                    },
                );
                continue;
            }

            if matches!(
                cmd.op.as_str(),
                "topic" | "card" | "h1" | "h2" | "h3" | "h4" | "scene" | "view"
            ) {
                if let Some(sealed) = self.seal_open_beat(None) {
                    newly_sealed.push(sealed);
                }
                if !cmd.id.is_empty() {
                    self.active_card_id = cmd.id.clone();
                }
                continue;
            }

            if cmd.op == "say" {
                if let Some(sealed) = self.seal_open_beat(None) {
                    newly_sealed.push(sealed);
                }
                let spec = parse_say_command_spec(&cmd.args, &cmd.kwargs);
                let display_text = if !spec.caption_text.is_empty() {
                    spec.caption_text.clone()
                } else {
                    spec.speech_text.clone()
                };
                let card_id = if !cmd.container_id.is_empty() {
                    cmd.container_id.clone()
                } else {
                    self.active_card_id.clone()
                };
                let fallback_src = if !spec.speech_text.is_empty() {
                    &spec.speech_text
                } else {
                    &spec.caption_text
                };
                let speech_duration_ms = spec
                    .duration_ms
                    .unwrap_or_else(|| estimate_speech_duration_ms(fallback_src));
                self.open_beat = Some(SayBeatCue {
                    beat_id: format!("beat_{}", cmd.seq),
                    seq: cmd.seq,
                    card_id,
                    text: display_text,
                    speech_text: spec.speech_text,
                    caption_text: spec.caption_text,
                    keywords: Vec::new(),
                    speech_duration_ms,
                    wait_after_ms: 0.0,
                    total_duration_ms: speech_duration_ms,
                    start_ms: self.total_duration_ms,
                    keyword_times_ms: HashMap::new(),
                    cues: Vec::new(),
                    gate_after: None,
                    tts_aligned: false,
                    raw_markdown: spec.raw_markdown,
                });
                continue;
            }

            if matches!(
                cmd.op.as_str(),
                "predict_drag" | "predict_choice" | "predict_input" | "expect"
            ) {
                let target_id = extract_entity_ref(cmd.args.first())
                    .map(|(id, _)| id)
                    .unwrap_or_default();
                let kind = match cmd.op.as_str() {
                    "predict_drag" => GateKind::Drag,
                    "predict_choice" => GateKind::Choice,
                    "expect" => GateKind::Expect,
                    _ => GateKind::Input,
                };
                let card_id = if kind == GateKind::Expect && !target_id.is_empty() {
                    target_id.clone()
                } else if !cmd.container_id.is_empty() {
                    cmd.container_id.clone()
                } else {
                    self.active_card_id.clone()
                };
                let prompt = cmd
                    .kwargs
                    .get("prompt")
                    .or_else(|| cmd.args.get(1))
                    .and_then(|v| v.as_str())
                    .unwrap_or(if kind == GateKind::Expect {
                        "请亲手拖动图形完成目标状态"
                    } else {
                        "请先完成交互操作"
                    })
                    .to_owned();
                let options = cmd
                    .kwargs
                    .get("options")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                let expected = cmd
                    .kwargs
                    .get("expected")
                    .or_else(|| cmd.kwargs.get("answer"))
                    .and_then(|v| v.as_str())
                    .map(str::to_owned);
                let mut expected_state = serde_json::Map::new();
                if kind == GateKind::Expect {
                    for (k, v) in &cmd.kwargs {
                        if !matches!(k.as_str(), "at" | "prompt" | "duration" | "easing") {
                            expected_state.insert(k.clone(), v.clone());
                        }
                    }
                }

                let gate = TimelineGate {
                    seq: cmd.seq,
                    kind,
                    card_id: card_id.clone(),
                    target_id,
                    prompt: prompt.clone(),
                    options,
                    expected,
                    expected_state,
                    unlocked: false,
                };
                self.gates_by_seq.insert(gate.seq, gate.clone());
                if let Some(sealed) = self.seal_open_beat(Some(gate.clone())) {
                    newly_sealed.push(sealed);
                } else {
                    let orphan = SayBeatCue {
                        beat_id: format!("gate_{}", cmd.seq),
                        seq: cmd.seq,
                        card_id,
                        text: prompt.clone(),
                        speech_text: String::new(),
                        caption_text: prompt,
                        keywords: Vec::new(),
                        speech_duration_ms: 300.0,
                        wait_after_ms: 0.0,
                        total_duration_ms: 300.0,
                        start_ms: self.total_duration_ms,
                        keyword_times_ms: HashMap::new(),
                        cues: Vec::new(),
                        gate_after: Some(gate),
                        tts_aligned: true,
                        raw_markdown: None,
                    };
                    self.total_duration_ms += orphan.total_duration_ms;
                    self.beats.push(orphan.clone());
                    newly_sealed.push(orphan);
                }
                continue;
            }

            if cmd.op == "wait" {
                let extra = cmd
                    .args
                    .first()
                    .or_else(|| cmd.kwargs.get("duration"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(600.0)
                    .max(0.0);
                if let Some(open) = self.open_beat.as_mut() {
                    open.wait_after_ms += extra;
                }
                if let Some(sealed) = self.seal_open_beat(None) {
                    newly_sealed.push(sealed);
                }
                continue;
            }

            if let Some(cue_op) = CueOp::from_str(&cmd.op) {
                if matches!(cue_op, CueOp::Write | CueOp::Show) {
                    for arg in &cmd.args {
                        if let Some((id, _)) = extract_entity_ref(Some(arg)) {
                            self.explicit_write_or_show_targets.insert(id);
                        }
                    }
                }
                self.attach_visual_cue(cmd, cue_op);
            }
        }

        newly_sealed
    }

    pub fn finish_stream(&mut self) -> Vec<SayBeatCue> {
        self.seal_open_beat(None).into_iter().collect()
    }

    fn attach_visual_cue(&mut self, cmd: &DecodedCommand, cue_op: CueOp) {
        let card_id = if !cmd.container_id.is_empty() {
            cmd.container_id.clone()
        } else {
            self.active_card_id.clone()
        };
        if self.open_beat.is_none() {
            self.open_beat = Some(SayBeatCue {
                beat_id: format!("beat_auto_{}", cmd.seq),
                seq: cmd.seq,
                card_id,
                text: String::new(),
                speech_text: String::new(),
                caption_text: String::new(),
                keywords: Vec::new(),
                speech_duration_ms: 400.0,
                wait_after_ms: 0.0,
                total_duration_ms: 400.0,
                start_ms: self.total_duration_ms,
                keyword_times_ms: HashMap::new(),
                cues: Vec::new(),
                gate_after: None,
                tts_aligned: false,
                raw_markdown: None,
            });
        }

        let at = cmd
            .kwargs
            .get("at")
            .and_then(|v| v.as_str())
            .unwrap_or("start")
            .to_owned();
        let is_attention_op = matches!(
            cue_op,
            CueOp::Spotlight | CueOp::Highlight | CueOp::Link | CueOp::Enclose
        );
        let explicit_duration = cmd
            .kwargs
            .get("duration")
            .and_then(|v| v.as_f64())
            .filter(|d| d.is_finite() && *d > 0.0);
        let default_dur = if matches!(cue_op, CueOp::CameraFocus | CueOp::CameraFit) {
            560.0
        } else if is_attention_op {
            1400.0
        } else {
            1000.0
        };
        let duration_ms = explicit_duration.unwrap_or(default_dur);
        let auto_duration = is_attention_op && explicit_duration.is_none();
        let target_refs: Vec<WorldTargetRef> = cmd
            .args
            .iter()
            .filter_map(|a| extract_target_ref(Some(a)))
            .collect();
        let target_ids: Vec<String> = target_refs
            .iter()
            .map(|r| match r {
                WorldTargetRef::Entity { entity_id } | WorldTargetRef::Part { entity_id, .. } => {
                    entity_id.clone()
                }
            })
            .collect();
        let arc = cmd
            .kwargs
            .get("arc")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let cue = TimelineVisualCue {
            seq: cmd.seq,
            op: cue_op,
            at: at.clone(),
            start_offset_ms: 0.0,
            duration_ms,
            auto_duration,
            target_ids,
            target_refs,
            label: cmd
                .kwargs
                .get("label")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            arc,
            link_from: (cue_op == CueOp::Link)
                .then(|| extract_target_ref(cmd.args.first()))
                .flatten(),
            link_to: (cue_op == CueOp::Link)
                .then(|| extract_target_ref(cmd.args.get(1)))
                .flatten(),
            tween_props: if cue_op == CueOp::Tween {
                extract_tween_numeric_props(&cmd.kwargs)
            } else {
                HashMap::new()
            },
            state_patch: if cue_op == CueOp::To {
                cmd.kwargs
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "at" | "duration" | "easing"))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            } else {
                serde_json::Map::new()
            },
            easing: if matches!(cue_op, CueOp::Tween | CueOp::To) {
                parse_easing(cmd.kwargs.get("easing"))
            } else {
                TweenEasing::InOut
            },
            color_hex: parse_hex_color(cmd.kwargs.get("color")),
        };

        if let Some(open) = self.open_beat.as_mut() {
            if at != "start" && at != "end" && !open.keywords.contains(&at) {
                open.keywords.push(at);
            }
            open.cues.push(cue);
        }
    }

    fn seal_open_beat(&mut self, gate_after: Option<TimelineGate>) -> Option<SayBeatCue> {
        let mut raw = self.open_beat.take()?;
        let kw_times = if !raw.keywords.is_empty() {
            estimate_keyword_times_ms(
                &raw.speech_text,
                &raw.caption_text,
                raw.raw_markdown.as_deref(),
                raw.speech_duration_ms,
                &raw.keywords,
            )
        } else {
            raw.keyword_times_ms.clone()
        };
        raw.start_ms = self.total_duration_ms;
        raw.keyword_times_ms = kw_times;
        raw.gate_after = gate_after;
        Self::recompute_beat_durations(&mut raw);
        self.total_duration_ms += raw.total_duration_ms;
        self.beats.push(raw.clone());
        Some(raw)
    }

    fn recompute_beat_durations(beat: &mut SayBeatCue) {
        let mut max_end_ms = beat.speech_duration_ms;
        for cue in &mut beat.cues {
            let offset =
                resolve_cue_offset_ms(&cue.at, beat.speech_duration_ms, &beat.keyword_times_ms);
            cue.start_offset_ms = offset;
            if cue.auto_duration {
                cue.duration_ms = (beat.speech_duration_ms - offset).clamp(1100.0, 2800.0);
            }
            if matches!(
                cue.op,
                CueOp::Spotlight
                    | CueOp::Highlight
                    | CueOp::Link
                    | CueOp::Enclose
                    | CueOp::Write
                    | CueOp::Tween
            ) {
                max_end_ms = max_end_ms.max(offset + cue.duration_ms);
            }
        }
        beat.total_duration_ms = (beat.speech_duration_ms + beat.wait_after_ms).max(max_end_ms);
    }

    pub fn apply_tts_timing(
        &mut self,
        beat_id: &str,
        speech_duration_ms: f64,
        keyword_times_ms: HashMap<String, f64>,
    ) -> bool {
        let Some(beat) = self.beats.iter_mut().find(|b| b.beat_id == beat_id) else {
            return false;
        };
        beat.speech_duration_ms = speech_duration_ms.max(300.0);
        for (k, v) in keyword_times_ms {
            beat.keyword_times_ms.insert(k, v);
        }
        beat.tts_aligned = true;
        Self::recompute_beat_durations(beat);
        self.repack_timeline_offsets();
        true
    }

    /// 同一次连续合成里的动作可以自然延续到下一句。
    pub fn apply_stream_timing(
        &mut self,
        index: usize,
        duration_ms: f64,
        keywords: &HashMap<String, f64>,
        played_ms: Option<f64>,
        continues: bool,
    ) {
        let Some(beat) = self.beats.get_mut(index) else {
            return;
        };
        beat.speech_duration_ms = duration_ms.max(1.0);
        for (keyword, offset) in keywords {
            if played_ms.is_none_or(|played| {
                *offset > played
                    && beat
                        .keyword_times_ms
                        .get(keyword)
                        .is_none_or(|old| *old > played)
            }) {
                beat.keyword_times_ms.insert(keyword.clone(), *offset);
            }
        }
        let committed_end = beat
            .cues
            .iter()
            .find(|cue| cue.at == "end")
            .map(|cue| cue.start_offset_ms)
            .filter(|end| played_ms.is_some_and(|played| *end <= played));
        Self::recompute_beat_durations(beat);
        if let Some(end) = committed_end {
            for cue in beat.cues.iter_mut().filter(|cue| cue.at == "end") {
                cue.start_offset_ms = end;
                beat.total_duration_ms = beat.total_duration_ms.max(end + cue.duration_ms);
            }
        }
        if continues {
            beat.total_duration_ms = beat.speech_duration_ms + beat.wait_after_ms;
        }
        self.repack_timeline_offsets();
    }

    fn repack_timeline_offsets(&mut self) {
        let mut cursor = 0.0;
        for beat in &mut self.beats {
            beat.start_ms = cursor;
            cursor += beat.total_duration_ms;
        }
        self.total_duration_ms = cursor;
    }

    pub fn unlock_gate(&mut self, seq: u32) -> bool {
        let Some(gate) = self.gates_by_seq.get_mut(&seq) else {
            return false;
        };
        if gate.unlocked {
            return false;
        }
        gate.unlocked = true;
        for beat in &mut self.beats {
            if let Some(g) = beat.gate_after.as_mut()
                && g.seq == seq
            {
                g.unlocked = true;
            }
        }
        true
    }

    pub fn card_seek_time_ms(&self, card_id: &str) -> Option<f64> {
        self.beats
            .iter()
            .find(|b| b.card_id == card_id)
            .map(|b| b.start_ms)
    }

    pub fn beats(&self) -> &[SayBeatCue] {
        &self.beats
    }

    pub fn total_duration_ms(&self) -> f64 {
        self.total_duration_ms
    }

    pub fn evaluate_at(&self, requested_time_ms: f64) -> TimelineEvaluation {
        if self.beats.is_empty() {
            let mut card_reveals = HashMap::new();
            let mut camera_fit_card_ids = Vec::new();
            let focused_card_id = if !self.active_card_id.is_empty() {
                card_reveals.insert(self.active_card_id.clone(), 1.0);
                camera_fit_card_ids.push(self.active_card_id.clone());
                Some(self.active_card_id.clone())
            } else {
                None
            };
            return TimelineEvaluation {
                focused_card_id,
                camera_fit_card_ids,
                card_reveals,
                ..Default::default()
            };
        }

        let mut blocked_by_gate: Option<TimelineGate> = None;
        let mut blocked_beat_index: Option<usize> = None;
        let mut clamped_time_ms = requested_time_ms.max(0.0);
        for (i, beat) in self.beats.iter().enumerate() {
            let end_ms = beat.start_ms + beat.total_duration_ms;
            if let Some(gate) = &beat.gate_after
                && !gate.unlocked
                && clamped_time_ms >= end_ms
            {
                clamped_time_ms = end_ms;
                blocked_by_gate = Some(gate.clone());
                blocked_beat_index = Some(i);
                break;
            }
        }

        let ended = blocked_by_gate.is_none() && clamped_time_ms >= self.total_duration_ms;
        let safe_time_ms = clamped_time_ms.min(self.total_duration_ms);

        let active_beat_index = if let Some(bi) = blocked_beat_index {
            bi
        } else {
            let mut found = self.beats.len() - 1;
            for (i, b) in self.beats.iter().enumerate() {
                if safe_time_ms < b.start_ms + b.total_duration_ms || i == self.beats.len() - 1 {
                    found = i;
                    break;
                }
            }
            found
        };

        let active_beat = self.beats.get(active_beat_index).cloned();
        let mut focused_card_id = active_beat
            .as_ref()
            .filter(|b| !b.card_id.is_empty())
            .map(|b| b.card_id.clone());
        let mut camera_fit_card_ids: Vec<String> = focused_card_id.iter().cloned().collect();

        let mut active_links = Vec::new();
        let mut write_progresses = HashMap::new();
        let mut card_reveals = HashMap::new();
        let mut element_reveals = HashMap::new();
        let mut active_spotlights: HashMap<String, ActiveSpotlight> = HashMap::new();
        let mut active_highlights = Vec::new();
        let mut active_encloses = Vec::new();
        let mut tween_poses = self.base_poses.clone();
        let mut d2_transitions: HashMap<
            String,
            Vec<(serde_json::Map<String, serde_json::Value>, f64)>,
        > = HashMap::new();

        for target_id in &self.explicit_write_or_show_targets {
            element_reveals.insert(target_id.clone(), 0.0);
        }

        let mut first_beat_by_card: HashMap<String, usize> = HashMap::new();
        for (i, b) in self.beats.iter().enumerate() {
            if !b.card_id.is_empty() && !first_beat_by_card.contains_key(&b.card_id) {
                first_beat_by_card.insert(b.card_id.clone(), i);
            }
        }
        let card_start_ms = first_beat_by_card
            .iter()
            .map(|(cid, &first)| (cid.clone(), self.beats[first].start_ms))
            .collect();
        for (cid, first_bi) in &first_beat_by_card {
            card_reveals.insert(
                cid.clone(),
                if active_beat_index >= *first_bi {
                    1.0
                } else {
                    0.0
                },
            );
        }

        for beat in self.beats.iter().take(active_beat_index + 1) {
            let local_ms = safe_time_ms - beat.start_ms;
            if local_ms < 0.0 {
                break;
            }
            if !beat.card_id.is_empty() {
                focused_card_id = Some(beat.card_id.clone());
                camera_fit_card_ids = vec![beat.card_id.clone()];
                card_reveals.insert(beat.card_id.clone(), 1.0);
            }

            for cue in &beat.cues {
                if local_ms < cue.start_offset_ms {
                    continue;
                }
                let elapsed = local_ms - cue.start_offset_ms;
                let progress = if cue.duration_ms > 0.0 {
                    (elapsed / cue.duration_ms).min(1.0)
                } else {
                    1.0
                };

                match cue.op {
                    CueOp::CameraFocus => {
                        if let Some(id) = cue.target_ids.first() {
                            focused_card_id = Some(id.clone());
                            camera_fit_card_ids = vec![id.clone()];
                            card_reveals.insert(id.clone(), 1.0);
                        }
                    }
                    CueOp::CameraFit => {
                        if !cue.target_ids.is_empty() {
                            camera_fit_card_ids = cue.target_ids.clone();
                            for id in &cue.target_ids {
                                card_reveals.insert(id.clone(), 1.0);
                            }
                        }
                    }
                    CueOp::Write | CueOp::Show => {
                        for id in &cue.target_ids {
                            write_progresses.insert(id.clone(), progress);
                            element_reveals.insert(id.clone(), progress);
                        }
                    }
                    CueOp::Hide => {
                        for id in &cue.target_ids {
                            element_reveals.insert(id.clone(), (1.0 - progress).max(0.0));
                        }
                    }
                    CueOp::Spotlight if progress > 0.0 && progress < 1.0 => {
                        // 200ms 柔和淡入淡出包络；同视口仅保留最新生效的主聚光灯（单一注意力预算）
                        let fade_ms = 200.0_f64.min(cue.duration_ms * 0.25).max(1.0);
                        let rem_ms = (cue.duration_ms - elapsed).max(0.0);
                        let strength = (elapsed / fade_ms).min(rem_ms / fade_ms).clamp(0.0, 1.0);
                        let mut by_view: HashMap<String, HashSet<String>> = HashMap::new();
                        for r in &cue.target_refs {
                            match r {
                                WorldTargetRef::Part { entity_id, part } => {
                                    by_view
                                        .entry(entity_id.clone())
                                        .or_default()
                                        .insert(part.clone());
                                }
                                WorldTargetRef::Entity { entity_id } => {
                                    by_view.entry(entity_id.clone()).or_default();
                                }
                            }
                        }
                        for (view_id, target_nodes) in by_view {
                            active_spotlights.insert(
                                view_id.clone(),
                                ActiveSpotlight {
                                    view_id,
                                    target_nodes,
                                    strength,
                                },
                            );
                        }
                    }
                    CueOp::Highlight if progress > 0.0 && progress < 1.0 => {
                        for r in &cue.target_refs {
                            active_highlights.push(ActiveHighlight {
                                target: r.clone(),
                                progress,
                                color_hex: cue.color_hex,
                            });
                        }
                    }
                    CueOp::Enclose if progress > 0.0 && progress < 1.0 => {
                        if !cue.target_refs.is_empty() {
                            active_encloses.push(ActiveEnclose {
                                seq: cue.seq,
                                targets: cue.target_refs.clone(),
                                label: cue.label.clone().unwrap_or_default(),
                                progress,
                                color_hex: cue.color_hex,
                            });
                        }
                    }
                    CueOp::Link if progress > 0.0 && progress < 1.0 => {
                        if let (Some(from), Some(to)) = (&cue.link_from, &cue.link_to) {
                            active_links.push(ActiveLink {
                                seq: cue.seq,
                                progress,
                                label: cue.label.clone().unwrap_or_default(),
                                arc: cue.arc,
                                from: from.clone(),
                                to: to.clone(),
                                color_hex: cue.color_hex,
                            });
                        }
                    }
                    CueOp::To => {
                        if let Some(id) = cue.target_ids.first()
                            && !cue.state_patch.is_empty()
                        {
                            let eased = apply_easing(progress, cue.easing);
                            d2_transitions
                                .entry(id.clone())
                                .or_default()
                                .push((cue.state_patch.clone(), eased));
                        }
                    }
                    CueOp::Tween => {
                        let eased = apply_easing(progress, cue.easing);
                        for id in &cue.target_ids {
                            let mut next = tween_poses.get(id).copied().unwrap_or_default();
                            if let Some(&tx) = cue.tween_props.get("x") {
                                let sx = next.x.unwrap_or(0.0);
                                next.x = Some(sx + (tx - sx) * eased);
                            }
                            if let Some(&ty) = cue.tween_props.get("y") {
                                let sy = next.y.unwrap_or(0.0);
                                next.y = Some(sy + (ty - sy) * eased);
                            }
                            if let Some(&tv) = cue.tween_props.get("value") {
                                let sv = next.value.unwrap_or(0.0);
                                next.value = Some(sv + (tv - sv) * eased);
                            }
                            tween_poses.insert(id.clone(), next);
                        }
                    }
                    _ => {}
                }
            }
        }

        for rec in &self.entity_schedules {
            if self.explicit_write_or_show_targets.contains(&rec.id) {
                continue;
            }
            let target_bi = rec
                .explicit_beat_index
                .or_else(|| first_beat_by_card.get(&rec.card_id).copied())
                .unwrap_or(0);
            if active_beat_index < target_bi {
                element_reveals.insert(rec.id.clone(), 0.0);
            } else if active_beat_index > target_bi {
                element_reveals.insert(rec.id.clone(), 1.0);
            } else if rec.order_in_card == 0 {
                element_reveals.insert(rec.id.clone(), 1.0);
            } else {
                let beat_start = self.beats.get(target_bi).map(|b| b.start_ms).unwrap_or(0.0);
                let stagger_ms = (rec.order_in_card.min(7) as f64) * 140.0;
                let elapsed = safe_time_ms - beat_start - stagger_ms;
                element_reveals.insert(rec.id.clone(), (elapsed / 350.0).clamp(0.0, 1.0));
            }
        }

        let active_caption = if ended {
            String::new()
        } else {
            active_beat
                .as_ref()
                .map(|b| {
                    if !b.caption_text.is_empty() {
                        b.caption_text.clone()
                    } else {
                        b.text.clone()
                    }
                })
                .unwrap_or_default()
        };

        TimelineEvaluation {
            time_ms: safe_time_ms,
            active_beat_index: Some(active_beat_index),
            active_beat,
            focused_card_id,
            camera_fit_card_ids,
            active_caption,
            blocked_by_gate,
            active_links,
            write_progresses,
            card_reveals,
            card_start_ms,
            element_reveals,
            active_spotlights,
            active_highlights,
            active_encloses,
            tween_poses,
            d2_transitions,
            ended,
        }
    }
}
