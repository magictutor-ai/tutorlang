use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use tutorlang_ir::ScriptCommand;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DocNodeKind {
    Topic,
    Card,
    Section,
    Scene,
    View,
}

/// 画板逻辑尺寸，用于等比投影、图元字号与采样。
pub const LOGICAL_BOARD_SIZE: [f64; 2] = [1200.0, 675.0];

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CanvasRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CanvasAxisSideOptions {
    pub visible: Option<bool>,
    pub label: Option<String>,
    pub unit_label: Option<String>,
    pub step: Option<f64>,
    pub show_numbers: Option<bool>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CanvasCardAxisOptions {
    pub grid: Option<bool>,
    pub x: Option<CanvasAxisSideOptions>,
    pub y: Option<CanvasAxisSideOptions>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodedCommand {
    pub seq: u32,
    pub op: String,
    pub id: String,
    pub bound_name: String,
    pub container_id: String,
    pub line: u32,
    pub column: u32,
    pub args: Vec<JsonValue>,
    pub kwargs: serde_json::Map<String, JsonValue>,
}

impl DecodedCommand {
    pub fn from_ir(cmd: &ScriptCommand) -> Self {
        let args = serde_json::from_str::<Vec<JsonValue>>(&cmd.args_json).unwrap_or_default();
        let kwargs = serde_json::from_str::<serde_json::Map<String, JsonValue>>(&cmd.kwargs_json)
            .unwrap_or_default();
        Self {
            seq: cmd.seq,
            op: cmd.op.clone(),
            id: cmd.id.clone(),
            bound_name: cmd.bound_name.clone(),
            container_id: cmd.container_id.clone(),
            line: cmd.line,
            column: cmd.column,
            args,
            kwargs,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum WorldTargetRef {
    Entity { entity_id: String },
    Part { entity_id: String, part: String },
}

pub fn extract_entity_ref(val: Option<&JsonValue>) -> Option<(String, String)> {
    let obj = val?.as_object()?;
    let id = obj.get("$ref")?.as_str()?;
    let kind = obj.get("$kind").and_then(|v| v.as_str()).unwrap_or("");
    Some((id.to_owned(), kind.to_owned()))
}

pub fn extract_part_ref(val: Option<&JsonValue>) -> Option<(String, String)> {
    let part_obj = val?.as_object()?.get("$part")?.as_object()?;
    let target = part_obj.get("target")?.as_str()?;
    let part = part_obj.get("part")?.as_str()?;
    Some((target.to_owned(), part.to_owned()))
}

pub fn extract_target_ref(val: Option<&JsonValue>) -> Option<WorldTargetRef> {
    if let Some((id, _)) = extract_entity_ref(val) {
        return Some(WorldTargetRef::Entity { entity_id: id });
    }
    if let Some((target, part)) = extract_part_ref(val) {
        return Some(WorldTargetRef::Part {
            entity_id: target,
            part,
        });
    }
    None
}

#[derive(Clone, Debug, PartialEq)]
pub struct SayCommandSpec {
    pub speech_text: String,
    pub caption_text: String,
    pub duration_ms: Option<f64>,
    pub raw_markdown: Option<String>,
}

pub fn parse_say_command_spec(
    args: &[JsonValue],
    kwargs: &serde_json::Map<String, JsonValue>,
) -> SayCommandSpec {
    let first = args.first();
    let dict = first.and_then(|v| {
        let obj = v.as_object()?;
        if obj.contains_key("$ref") || obj.contains_key("$part") || obj.contains_key("$prop") {
            None
        } else {
            Some(obj)
        }
    });

    let pos0 = args.first().and_then(|v| v.as_str());
    let pos1 = args.get(1).and_then(|v| v.as_str());
    let kw_speech = kwargs.get("speech").and_then(|v| v.as_str());
    let kw_caption = kwargs.get("caption").and_then(|v| v.as_str());
    let kw_text = kwargs.get("text").and_then(|v| v.as_str());
    let dict_speech = dict.and_then(|d| d.get("speech")).and_then(|v| v.as_str());
    let dict_caption = dict.and_then(|d| d.get("caption")).and_then(|v| v.as_str());
    let dict_text = dict.and_then(|d| d.get("text")).and_then(|v| v.as_str());

    let raw_speech = kw_speech.or(dict_speech).or(pos0).or(kw_text).or(dict_text);
    let raw_caption = kw_caption
        .or(dict_caption)
        .or(pos1)
        .or(kw_text)
        .or(dict_text);
    let speech_text = raw_speech.or(raw_caption).unwrap_or("").to_owned();
    let caption_text = raw_caption.or(raw_speech).unwrap_or("").to_owned();

    let kw_dur = kwargs
        .get("duration")
        .and_then(|v| v.as_f64())
        .filter(|d| d.is_finite());
    let dict_dur = dict
        .and_then(|d| d.get("duration"))
        .and_then(|v| v.as_f64())
        .filter(|d| d.is_finite());

    let raw_markdown = kwargs
        .get("raw_md")
        .and_then(|v| v.as_str())
        .map(str::to_owned);

    SayCommandSpec {
        speech_text,
        caption_text,
        duration_ms: kw_dur.or(dict_dur),
        raw_markdown,
    }
}

/// 3D 画板声明的观察方向、取景范围及参考平面设置。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpatialViewOptions {
    pub direction: Option<[f64; 3]>,
    pub bounds: Option<[f64; 6]>,
    pub show_plate: Option<bool>,
}

impl SpatialViewOptions {
    fn from_command(kwargs: &serde_json::Map<String, JsonValue>) -> Self {
        fn numbers<const N: usize>(value: Option<&JsonValue>) -> Option<[f64; N]> {
            let values: &[JsonValue; N] = value?.as_array()?.as_slice().try_into().ok()?;
            let mut result = [0.0; N];
            for (slot, value) in result.iter_mut().zip(values) {
                *slot = value.as_f64().filter(|n| n.is_finite())?;
            }
            Some(result)
        }
        let axis_pair = |key: &str| -> Option<[f64; 2]> {
            let [a, b] = numbers::<2>(kwargs.get(key))?;
            (a < b).then_some([a, b])
        };
        let bounds_from_xyz = match (axis_pair("x"), axis_pair("y"), axis_pair("z")) {
            (Some([x0, x1]), Some([y0, y1]), Some([z0, z1])) => Some([x0, x1, y0, y1, z0, z1]),
            (x, y, Some([z0, z1])) => {
                let [x0, x1] = x.unwrap_or([-5.0, 5.0]);
                let [y0, y1] = y.unwrap_or([-5.0, 5.0]);
                Some([x0, x1, y0, y1, z0, z1])
            }
            _ => None,
        };
        Self {
            direction: numbers(kwargs.get("view_direction"))
                .filter(|d| d.iter().any(|x| *x != 0.0)),
            bounds: bounds_from_xyz,
            show_plate: kwargs.get("show_plate").and_then(JsonValue::as_bool),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocNode {
    pub id: String,
    pub kind: DocNodeKind,
    pub heading_level: Option<u8>,
    pub parent_id: Option<String>,
    pub children: Vec<String>,
    pub title: String,
    pub summary: String,
    pub root_prompt: String,
    pub bounds: Option<[f64; 4]>,
    pub has_board: bool,
    pub axes: bool,
    pub axis_options: Option<CanvasCardAxisOptions>,
    pub is_3d: bool,
    #[serde(default)]
    pub spatial_options: SpatialViewOptions,
    pub cols: usize,
    pub sizes: Option<Vec<f64>>,
    pub depth: u32,
    pub frame: CanvasRect,
    pub commands: Vec<DecodedCommand>,
    pub draft_ids: HashSet<String>,
    pub main_ids: HashSet<String>,
}

const TOPIC_DEFAULT_SIZE: (f64, f64) = (520.0, 140.0);
const BOARD_CARD_DEFAULT_SIZE: (f64, f64) = (560.0, 420.0);
const COMPACT_CARD_DEFAULT_SIZE: (f64, f64) = (420.0, 220.0);

fn is_geometry_op(op: &str) -> bool {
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
            | "image"
            | "video"
            | "audio"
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

fn heading_level_for_op(op: &str) -> Option<u8> {
    match op {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        _ => None,
    }
}

fn as_pos_num(v: Option<&JsonValue>) -> Option<f64> {
    v.and_then(|x| x.as_f64())
        .filter(|n| n.is_finite() && *n > 0.0)
}

fn parse_card_axis_options(
    kwargs: &serde_json::Map<String, JsonValue>,
) -> Option<CanvasCardAxisOptions> {
    let grid = kwargs.get("grid").and_then(|v| v.as_bool());
    let common_unit = kwargs
        .get("unit")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let common_step = as_pos_num(kwargs.get("step")).or_else(|| as_pos_num(kwargs.get("tick")));
    let show_numbers = kwargs.get("show_numbers").and_then(|v| v.as_bool());

    let x_label = kwargs
        .get("x_label")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let y_label = kwargs
        .get("y_label")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let x_unit = kwargs
        .get("x_unit")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| common_unit.clone());
    let y_unit = kwargs
        .get("y_unit")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(common_unit);
    let x_step = as_pos_num(kwargs.get("x_step")).or(common_step);
    let y_step = as_pos_num(kwargs.get("y_step")).or(common_step);
    let x_visible = kwargs.get("x_visible").and_then(|v| v.as_bool());
    let y_visible = kwargs.get("y_visible").and_then(|v| v.as_bool());

    let has_x = x_visible.is_some()
        || x_label.is_some()
        || x_unit.is_some()
        || x_step.is_some()
        || show_numbers.is_some();
    let has_y = y_visible.is_some()
        || y_label.is_some()
        || y_unit.is_some()
        || y_step.is_some()
        || show_numbers.is_some();

    if grid.is_none() && !has_x && !has_y {
        return None;
    }

    Some(CanvasCardAxisOptions {
        grid,
        x: has_x.then_some(CanvasAxisSideOptions {
            visible: x_visible,
            label: x_label,
            unit_label: x_unit,
            step: x_step,
            show_numbers,
        }),
        y: has_y.then_some(CanvasAxisSideOptions {
            visible: y_visible,
            label: y_label,
            unit_label: y_unit,
            step: y_step,
            show_numbers,
        }),
    })
}

fn parse_axis_pair(v: Option<&JsonValue>) -> Option<[f64; 2]> {
    let arr = v?.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let a = arr[0].as_f64().filter(|x| x.is_finite())?;
    let b = arr[1].as_f64().filter(|x| x.is_finite())?;
    Some([a, b])
}

fn parse_bounds_from_kwargs(kwargs: &serde_json::Map<String, JsonValue>) -> Option<[f64; 4]> {
    let x = parse_axis_pair(kwargs.get("x"));
    let y = parse_axis_pair(kwargs.get("y"));
    if x.is_some() || y.is_some() {
        let [x0, x1] = x.unwrap_or([-5.0, 5.0]);
        let [y0, y1] = y.unwrap_or([-4.0, 4.0]);
        return Some([x0, x1, y0, y1]);
    }
    let arr = kwargs.get("bounds")?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let a = arr[0].as_f64().filter(|x| x.is_finite())?;
    let b = arr[1].as_f64().filter(|x| x.is_finite())?;
    let c = arr[2].as_f64().filter(|x| x.is_finite())?;
    let d = arr[3].as_f64().filter(|x| x.is_finite())?;
    Some([a, b, c, d])
}

/// 增量维护容器树、活跃写入节点及草稿标记。
#[derive(Clone, Debug, Default)]
pub struct DocNodeStore {
    nodes: HashMap<String, DocNode>,
    node_order: Vec<String>,
    roots: Vec<String>,
    active_node_id: Option<String>,
    all_commands: Vec<DecodedCommand>,
}

impl DocNodeStore {
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.node_order.clear();
        self.roots.clear();
        self.active_node_id = None;
        self.all_commands.clear();
    }

    pub fn apply_ir_commands(&mut self, commands: &[ScriptCommand]) {
        let decoded: Vec<DecodedCommand> = commands.iter().map(DecodedCommand::from_ir).collect();
        self.apply_commands(&decoded);
    }

    pub fn apply_commands(&mut self, commands: &[DecodedCommand]) {
        for cmd in commands {
            self.all_commands.push(cmd.clone());

            let h_level = heading_level_for_op(&cmd.op);
            if cmd.op == "topic"
                || cmd.op == "card"
                || h_level.is_some()
                || cmd.op == "scene"
                || cmd.op == "view"
            {
                let kind = if h_level.is_some() {
                    DocNodeKind::Section
                } else if cmd.op == "scene" {
                    DocNodeKind::Scene
                } else if cmd.op == "view" {
                    DocNodeKind::View
                } else if cmd.op == "topic" {
                    DocNodeKind::Topic
                } else {
                    DocNodeKind::Card
                };

                let parent_id = extract_entity_ref(cmd.kwargs.get("parent")).map(|(id, _)| id);
                let parent_depth = parent_id
                    .as_deref()
                    .and_then(|pid| self.nodes.get(pid))
                    .map(|p| p.depth + 1);
                let depth = parent_depth.unwrap_or(0);
                let effective_parent = parent_id.filter(|pid| self.nodes.contains_key(pid));

                let bounds = parse_bounds_from_kwargs(&cmd.kwargs);
                let default_axes = if kind == DocNodeKind::View {
                    bounds.is_some()
                } else {
                    false
                };
                let axes = cmd
                    .kwargs
                    .get("axes")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(default_axes);
                let axis_options = if matches!(
                    kind,
                    DocNodeKind::Card | DocNodeKind::View | DocNodeKind::Section
                ) {
                    parse_card_axis_options(&cmd.kwargs)
                } else {
                    None
                };
                let is_3d = parse_axis_pair(cmd.kwargs.get("z")).is_some()
                    || cmd.kwargs.get("mode").and_then(|v| v.as_str()) == Some("3d")
                    || cmd
                        .kwargs
                        .get("is3d")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                let has_board = kind == DocNodeKind::View
                    || ((kind == DocNodeKind::Card
                        || (kind == DocNodeKind::Section && h_level != Some(1)))
                        && (bounds.is_some() || axes || is_3d));
                let defaults = if kind == DocNodeKind::Topic || h_level == Some(1) {
                    TOPIC_DEFAULT_SIZE
                } else if has_board {
                    BOARD_CARD_DEFAULT_SIZE
                } else {
                    COMPACT_CARD_DEFAULT_SIZE
                };

                let title = cmd
                    .kwargs
                    .get("title")
                    .and_then(|v| v.as_str())
                    .or_else(|| cmd.args.first().and_then(|v| v.as_str()))
                    .unwrap_or(&cmd.id)
                    .to_owned();
                let summary = cmd
                    .kwargs
                    .get("summary")
                    .and_then(|v| v.as_str())
                    .or_else(|| cmd.kwargs.get("subtitle").and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_owned();
                let root_prompt = cmd
                    .kwargs
                    .get("root")
                    .and_then(|v| v.as_str())
                    .or_else(|| cmd.kwargs.get("subtitle").and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_owned();
                let width = cmd
                    .kwargs
                    .get("width")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(defaults.0);
                let height = cmd
                    .kwargs
                    .get("height")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(defaults.1);

                let cols = cmd
                    .kwargs
                    .get("cols")
                    .and_then(|v| v.as_u64())
                    .map(|n| (n as usize).max(1))
                    .unwrap_or(1);
                let sizes = cmd
                    .kwargs
                    .get("sizes")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|item| item.as_f64().filter(|f| f.is_finite() && *f > 0.0))
                            .collect::<Vec<f64>>()
                    });

                let node = DocNode {
                    id: cmd.id.clone(),
                    kind,
                    heading_level: h_level,
                    parent_id: effective_parent.clone(),
                    children: Vec::new(),
                    title,
                    summary,
                    root_prompt,
                    bounds,
                    has_board,
                    axes,
                    axis_options,
                    is_3d,
                    spatial_options: if is_3d {
                        SpatialViewOptions::from_command(&cmd.kwargs)
                    } else {
                        SpatialViewOptions::default()
                    },
                    cols,
                    sizes,
                    depth,
                    frame: CanvasRect {
                        x: 0.0,
                        y: 0.0,
                        width,
                        height,
                    },
                    commands: Vec::new(),
                    draft_ids: HashSet::new(),
                    main_ids: HashSet::new(),
                };

                if !self.nodes.contains_key(&node.id) {
                    self.node_order.push(node.id.clone());
                }
                self.nodes.insert(node.id.clone(), node);
                if let Some(pid) = effective_parent {
                    if let Some(p) = self.nodes.get_mut(&pid) {
                        p.children.push(cmd.id.clone());
                    }
                } else {
                    self.roots.push(cmd.id.clone());
                }
                if cmd.op == "card" || cmd.op == "view" || h_level.is_some_and(|l| l >= 2) {
                    self.active_node_id = Some(cmd.id.clone());
                }
                continue;
            }

            let owner_id = if !cmd.container_id.is_empty() {
                cmd.container_id.clone()
            } else {
                self.active_node_id.clone().unwrap_or_default()
            };
            if let Some(owner) = self.nodes.get_mut(&owner_id) {
                let qualifies_board = owner.kind == DocNodeKind::Card
                    || owner.kind == DocNodeKind::View
                    || (owner.kind == DocNodeKind::Section
                        && owner.heading_level.unwrap_or(2) >= 2);
                if qualifies_board && !owner.has_board && is_geometry_op(&cmd.op) {
                    owner.has_board = true;
                    owner.frame.width = BOARD_CARD_DEFAULT_SIZE.0;
                    owner.frame.height = BOARD_CARD_DEFAULT_SIZE.1;
                }
                owner.commands.push(cmd.clone());
                if !cmd.id.is_empty() {
                    if cmd.kwargs.get("draft").and_then(|v| v.as_bool()) == Some(true) {
                        owner.draft_ids.insert(cmd.id.clone());
                    } else {
                        owner.main_ids.insert(cmd.id.clone());
                    }
                }
            }
        }
    }

    pub fn get_node(&self, id: &str) -> Option<&DocNode> {
        self.nodes.get(id)
    }

    pub fn active_node(&self) -> Option<&DocNode> {
        self.active_node_id
            .as_deref()
            .and_then(|id| self.nodes.get(id))
    }

    pub fn roots(&self) -> Vec<&DocNode> {
        self.roots
            .iter()
            .filter_map(|id| self.nodes.get(id))
            .collect()
    }

    pub fn all_nodes(&self) -> Vec<&DocNode> {
        self.node_order
            .iter()
            .filter_map(|id| self.nodes.get(id))
            .collect()
    }

    pub fn commands(&self) -> &[DecodedCommand] {
        &self.all_commands
    }
}
