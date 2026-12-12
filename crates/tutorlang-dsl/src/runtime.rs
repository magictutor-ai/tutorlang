use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde_json::{Value as JsonValue, json};
use starlark::any::ProvidesStaticType;
use starlark::codemap::Span;
use starlark::environment::Module;
use starlark::eval::Evaluator;
use starlark::values::{Value, ValueLike};
use starlark_syntax::codemap::CodeMap;
use starlark_syntax::syntax::AstModule;
use starlark_syntax::syntax::ast::{AssignP, AssignTargetP, AstExpr, AstStmt, ExprP, StmtP};
use starlark_syntax::syntax::module::AstModuleFields;
use tutorlang_ir::{GridKind, ModelState, ScriptCommand};

use crate::dragology::{
    SceneProgram, StateControl, StateControlKind, StateDriver, StateLoopMode,
    starlark_dict_to_model_state,
};
use crate::values::{
    AnimationCue, ContainerMembers, EntityRef, MdHandle, SayHandle, starlark_to_json,
};

#[derive(Clone, Debug)]
pub struct PendingD2View {
    pub view_id: String,
    pub scene_id: String,
    pub hidden_key: String,
    pub title: String,
    pub bounds: [f64; 4],
    pub view_bounds: tutorlang_ir::ViewBounds,
    pub axes: bool,
    pub grid: tutorlang_ir::GridKind,
    pub x_step_pi: bool,
    pub show_box: bool,
    pub show_xy_plane: bool,
    pub default_camera: Option<[f64; 2]>,
    pub bg: Option<tutorlang_ir::SceneColor>,
    pub initial_state: ModelState,
    pub shared_state_keys: std::collections::HashSet<String>,
    pub state_drivers: Vec<StateDriver>,
    pub state_controls: Vec<StateControl>,
    pub uses_telemetry: bool,
}

pub const MAX_EMITTED_COMMANDS: usize = 20_000;

/// 语句级元数据（由 AST 预扫描填充，通过 `before_stmt` 在执行前精确绑定）。
#[derive(Clone, Debug, Default)]
pub struct StmtHint {
    pub assign_ident: Option<String>,
    pub top_level_assign: Option<String>,
    pub is_expr_stmt: bool,
    pub line: u32,
    pub column: u32,
}

#[derive(Clone, Debug)]
pub struct PendingCueMeta {
    pub op: String,
    pub line: u32,
}

#[derive(Clone, Debug, Default)]
pub struct ActiveStmtTracker {
    pub top_level_assign: Option<(String, String)>,
    pub is_expr_stmt: bool,
    pub created_cue_ids: Vec<u64>,
}

/// 跨流式分块持久化的 TutorLang 会话状态（通过 `Evaluator::extra_mut` 注入）。
#[derive(Debug, Default, ProvidesStaticType)]
pub struct DslContext {
    pub commands: Vec<ScriptCommand>,
    pub seq: u32,
    pub next_cue_id: u64,
    pub active_container: String,
    pub active_container_kind: String,
    pub active_heading: String,
    pub heading_stack: Vec<(u8, String, String)>,
    pub active_say_seq: Option<u32>,
    pub active_md_seq: Option<u32>,
    pub used_ids: HashSet<String>,
    pub containers: HashMap<String, ContainerMembers>,
    pub stmt_hints: HashMap<Span, StmtHint>,
    pub current_bind_hint: Option<String>,
    pub current_line: u32,
    pub current_column: u32,
    pub active_tracker: ActiveStmtTracker,
    pub unconsumed_cues: HashMap<u64, PendingCueMeta>,
    pub pending_d2_views: Vec<PendingD2View>,
    pub d2_views: HashMap<String, SceneProgram>,
    pub scene_plan_builders: HashMap<String, crate::plan_dsl::ScenePlanBuilder>,
    pub scene_plans: HashMap<String, crate::plan_dsl::CompiledScenePlan>,
}

impl DslContext {
    pub fn clear_chunk_ephemera(&mut self) {
        self.stmt_hints.clear();
        self.current_bind_hint = None;
        self.active_tracker = ActiveStmtTracker::default();
        self.unconsumed_cues.clear();
        self.active_md_seq = None;
    }

    pub fn index_ast(&mut self, ast: &AstModule, base_line: u32) {
        self.stmt_hints.clear();
        let codemap = ast.codemap();
        self.visit_stmt(ast.statement(), codemap, base_line, true);
    }

    fn visit_stmt(&mut self, stmt: &AstStmt, codemap: &CodeMap, base_line: u32, top_level: bool) {
        let resolved = codemap.resolve_span(stmt.span);
        let line = base_line + resolved.begin.line as u32;
        let column = resolved.begin.column as u32 + 1;

        match &stmt.node {
            StmtP::Statements(list) => {
                for item in list {
                    self.visit_stmt(item, codemap, base_line, top_level);
                }
            }
            StmtP::Assign(AssignP { lhs, rhs, .. }) => {
                let ident = match &lhs.node {
                    AssignTargetP::Identifier(id) => Some(id.node.ident.clone()),
                    _ => None,
                };
                let assign_ident = ident.as_ref().filter(|_| expr_binds_entity(rhs)).cloned();
                let top_level_assign = if top_level { ident } else { None };
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        assign_ident,
                        top_level_assign,
                        is_expr_stmt: false,
                        line,
                        column,
                    },
                );
            }
            StmtP::Expression(_) => {
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        assign_ident: None,
                        top_level_assign: None,
                        is_expr_stmt: true,
                        line,
                        column,
                    },
                );
            }
            StmtP::If(cond, body) => {
                let _ = cond;
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        line,
                        column,
                        ..Default::default()
                    },
                );
                self.visit_stmt(body, codemap, base_line, false);
            }
            StmtP::IfElse(cond, branches) => {
                let _ = cond;
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        line,
                        column,
                        ..Default::default()
                    },
                );
                self.visit_stmt(&branches.0, codemap, base_line, false);
                self.visit_stmt(&branches.1, codemap, base_line, false);
            }
            StmtP::For(for_stmt) => {
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        line,
                        column,
                        ..Default::default()
                    },
                );
                self.visit_stmt(&for_stmt.body, codemap, base_line, false);
            }
            StmtP::Def(def_stmt) => {
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        line,
                        column,
                        ..Default::default()
                    },
                );
                self.visit_stmt(&def_stmt.body, codemap, base_line, false);
            }
            _ => {
                self.stmt_hints.insert(
                    stmt.span,
                    StmtHint {
                        line,
                        column,
                        ..Default::default()
                    },
                );
            }
        }
    }

    pub fn flush_active_statement<'v>(&mut self, module: &Module<'v>) -> anyhow::Result<()> {
        self.active_md_seq = None;
        if self.active_tracker.is_expr_stmt {
            for cue_id in self.active_tracker.created_cue_ids.drain(..) {
                if let Some(meta) = self.unconsumed_cues.remove(&cue_id) {
                    anyhow::bail!(
                        "动画描述 '{}(...)' 不能独立调用，请放入 'md(...).say().at(\"关键词\", [...])' 中调度（第 {} 行）",
                        meta.op,
                        meta.line
                    );
                }
            }
        } else {
            self.active_tracker.created_cue_ids.clear();
        }

        if let Some((name, container_id)) = self.active_tracker.top_level_assign.take()
            && !container_id.is_empty()
            && let Some(val) = module.get(&name)
            && val.get_type() != "function"
            && let Ok(json_val) = starlark_to_json(val)
            && let Some(members) = self.containers.get(&container_id)
            && let Ok(mut guard) = members.lock()
        {
            if let Some(entry) = guard.iter_mut().find(|(k, _)| k == &name) {
                entry.1 = json_val;
            } else {
                guard.push((name, json_val));
            }
        }
        Ok(())
    }

    pub fn allocate_id(&mut self, hint: Option<&str>) -> String {
        if let Some(raw) = hint
            && !raw.is_empty()
            && self.used_ids.insert(raw.to_owned())
        {
            return raw.to_owned();
        }
        let prefix = hint.filter(|s| !s.is_empty()).unwrap_or("e");
        let mut suffix = self.seq;
        loop {
            let candidate = if prefix == "e" {
                format!("e{suffix}")
            } else {
                format!("{prefix}_{suffix}")
            };
            if self.used_ids.insert(candidate.clone()) {
                return candidate;
            }
            suffix += 1;
        }
    }
}

fn expr_binds_entity(expr: &AstExpr) -> bool {
    match &expr.node {
        ExprP::Call(callee, _) => match &callee.node {
            ExprP::Identifier(id) => is_tutor_entity_builtin(&id.node.ident),
            ExprP::Dot(receiver, attr) => {
                let m = attr.node.as_str();
                m == "view"
                    || matches!(m, "input" | "state" | "contact" | "measure")
                    || is_view_primitive_op(m)
                    || expr_binds_entity(receiver)
            }
            _ => false,
        },
        _ => false,
    }
}

pub fn is_view_primitive_op(name: &str) -> bool {
    matches!(
        name,
        "point"
            | "circle"
            | "segment"
            | "line"
            | "ray"
            | "vector"
            | "polygon"
            | "polyline"
            | "list"
            | "point_objects"
            | "matrix"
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
            | "field"
            | "tangent"
            | "intersection"
            | "midpoint"
            | "perpendicular"
            | "perpendicular_bisector"
            | "locus"
            | "parallel"
            | "text"
            | "tex"
            | "box"
            | "arrow"
            | "image"
            | "table"
            | "inline_text"
            | "inline_table"
            | "video"
            | "audio"
            | "bar_chart"
            | "box_plot"
            | "pie_chart"
            | "dot_plot"
            | "slope"
            | "ellipse"
            | "parabola"
            | "hyperbola"
            | "trace"
            | "turtle"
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
            | "checkbox"
            | "input_box"
            | "button"
    )
}

pub fn is_tutor_entity_builtin(name: &str) -> bool {
    matches!(
        name,
        "topic"
            | "card"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "scene"
            | "view"
            | "wait"
            | "predict_drag"
            | "predict_choice"
            | "predict_input"
            | "body"
    ) || (name != "list" && is_view_primitive_op(name))
}

pub fn is_animation_cue_op(op: &str) -> bool {
    matches!(
        op,
        "write"
            | "show"
            | "hide"
            | "spotlight"
            | "highlight"
            | "link"
            | "enclose"
            | "to"
            | "expect"
    )
}

pub fn heading_level_of(name: &str) -> Option<u8> {
    match name {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        _ => None,
    }
}

pub fn ctx_mut<'a, 'v, 'b>(
    eval: &'b mut Evaluator<'v, 'a, '_>,
) -> anyhow::Result<&'b mut DslContext> {
    let extra = eval
        .extra_mut
        .as_mut()
        .ok_or_else(|| anyhow::anyhow!("TutorLang 内部状态未挂载到 Evaluator"))?;
    extra
        .downcast_mut::<DslContext>()
        .ok_or_else(|| anyhow::anyhow!("Evaluator::extra_mut 类型不匹配 DslContext"))
}

pub fn current_call_loc(eval: &Evaluator<'_, '_, '_>) -> (u32, u32) {
    if let Ok(ctx_ref) = eval
        .extra_mut
        .as_deref()
        .and_then(|e| e.downcast_ref::<DslContext>())
        .ok_or(())
    {
        return (ctx_ref.current_line.max(1), ctx_ref.current_column.max(1));
    }
    (1, 1)
}

/// 强类型文档流块发射器（`h1`/`h2`/`h3`/`h4`/`text`/`tex`）。
pub fn emit_doc_block<'v>(
    op: &str,
    content: &str,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }

    let mut kw_obj = serde_json::Map::new();

    let maybe_h_level = heading_level_of(op);
    if let Some(level) = maybe_h_level {
        while ctx
            .heading_stack
            .last()
            .is_some_and(|(l, _, _)| *l >= level)
        {
            ctx.heading_stack.pop();
        }
        if let Some((_, parent_id, parent_kind)) = ctx.heading_stack.last() {
            kw_obj.insert(
                "parent".to_owned(),
                json!({ "$ref": parent_id, "$kind": parent_kind }),
            );
        }
    }

    let bind_hint = ctx.current_bind_hint.take();
    ctx.seq += 1;
    let entity_id = ctx.allocate_id(bind_hint.as_deref());
    let bound_name = bind_hint.unwrap_or_default();
    let is_container = maybe_h_level.is_some();

    let members = if is_container {
        Some(
            ctx.containers
                .entry(entity_id.clone())
                .or_insert_with(|| Arc::new(Mutex::new(Vec::new())))
                .clone(),
        )
    } else {
        None
    };

    ctx.active_md_seq = None;
    if maybe_h_level.is_some_and(|l| l >= 2) {
        ctx.active_say_seq = None;
    }

    if let Some(level) = maybe_h_level {
        ctx.heading_stack
            .push((level, entity_id.clone(), op.to_owned()));
        ctx.active_heading = entity_id.clone();
        ctx.active_container = entity_id.clone();
        ctx.active_container_kind = op.to_owned();
    }

    let cmd_container = if matches!(op, "text" | "tex") && !ctx.active_heading.is_empty() {
        ctx.active_heading.clone()
    } else {
        ctx.active_container.clone()
    };

    ctx.commands.push(ScriptCommand {
        seq: ctx.seq,
        op: op.to_owned(),
        id: entity_id.clone(),
        bound_name,
        container_id: cmd_container.clone(),
        line,
        column,
        args_json: JsonValue::Array(vec![JsonValue::String(content.to_owned())]).to_string(),
        kwargs_json: JsonValue::Object(kw_obj).to_string(),
    });

    Ok(eval.heap().alloc(EntityRef {
        id: entity_id,
        kind: op.to_owned(),
        container_id: cmd_container,
        is_container,
        members,
    }))
}

/// 独立思考题块发射器：`think(question, answer)`，默认折叠展示，answer 支持 Markdown。
pub fn emit_think<'v>(
    question: &str,
    answer: &str,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }

    let bind_hint = ctx.current_bind_hint.take();
    ctx.active_md_seq = None;
    ctx.seq += 1;
    let entity_id = ctx.allocate_id(bind_hint.as_deref());
    let bound_name = bind_hint.unwrap_or_default();
    let cmd_container = if !ctx.active_heading.is_empty() {
        ctx.active_heading.clone()
    } else {
        ctx.active_container.clone()
    };

    ctx.commands.push(ScriptCommand {
        seq: ctx.seq,
        op: "think".to_owned(),
        id: entity_id.clone(),
        bound_name,
        container_id: cmd_container.clone(),
        line,
        column,
        args_json: JsonValue::Array(vec![
            JsonValue::String(question.to_owned()),
            JsonValue::String(answer.to_owned()),
        ])
        .to_string(),
        kwargs_json: "{}".to_owned(),
    });

    Ok(eval.heap().alloc(EntityRef {
        id: entity_id,
        kind: "think".to_owned(),
        container_id: cmd_container,
        is_container: false,
        members: None,
    }))
}

/// 强类型 `scene(title=None, frameless=False)` 发射器（多视图列数由 Reader 按容器宽度自适应）。
pub fn emit_scene<'v>(
    title: Option<&str>,
    frameless: Option<bool>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }

    let mut pos_json = Vec::new();
    if let Some(t) = title {
        pos_json.push(JsonValue::String(t.to_owned()));
    }
    let mut kw_obj = serde_json::Map::new();
    if frameless.unwrap_or(false) {
        kw_obj.insert("frameless".to_owned(), json!(true));
    }
    if let Some((_, parent_id, parent_kind)) = ctx.heading_stack.last() {
        kw_obj.insert(
            "parent".to_owned(),
            json!({ "$ref": parent_id, "$kind": parent_kind }),
        );
    }

    let bind_hint = ctx.current_bind_hint.take();
    ctx.seq += 1;
    let entity_id = ctx.allocate_id(bind_hint.as_deref());
    let bound_name = bind_hint.unwrap_or_default();
    let members = Some(
        ctx.containers
            .entry(entity_id.clone())
            .or_insert_with(|| Arc::new(Mutex::new(Vec::new())))
            .clone(),
    );

    ctx.active_say_seq = None;
    ctx.active_md_seq = None;
    ctx.active_container = entity_id.clone();
    ctx.active_container_kind = "scene".to_owned();

    ctx.commands.push(ScriptCommand {
        seq: ctx.seq,
        op: "scene".to_owned(),
        id: entity_id.clone(),
        bound_name,
        container_id: entity_id.clone(),
        line,
        column,
        args_json: JsonValue::Array(pos_json).to_string(),
        kwargs_json: JsonValue::Object(kw_obj).to_string(),
    });

    Ok(eval.heap().alloc(EntityRef {
        id: entity_id.clone(),
        kind: "scene".to_owned(),
        container_id: entity_id,
        is_container: true,
        members,
    }))
}

/// 强类型声明式动效描述符发射器（由 `md(...).say().at(...)` 消费）。
pub fn emit_animation_cue<'v>(
    op: &str,
    args: Vec<JsonValue>,
    kwargs: Vec<(String, JsonValue)>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }
    ctx.next_cue_id += 1;
    let cue_id = ctx.next_cue_id;
    ctx.active_tracker.created_cue_ids.push(cue_id);
    ctx.unconsumed_cues.insert(
        cue_id,
        PendingCueMeta {
            op: op.to_owned(),
            line,
        },
    );
    Ok(eval.heap().alloc(AnimationCue {
        cue_id,
        op: op.to_owned(),
        args,
        kwargs,
        line,
        column,
    }))
}

/// 强类型交互预测与节拍等待命令发射器（`wait`/`predict_drag`/`predict_choice`/`predict_input`）。
pub fn emit_step_command<'v>(
    op: &str,
    args: Vec<JsonValue>,
    kwargs: Vec<(String, JsonValue)>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }
    let bind_hint = ctx.current_bind_hint.take();
    ctx.active_md_seq = None;
    ctx.seq += 1;
    let entity_id = ctx.allocate_id(bind_hint.as_deref());
    let bound_name = bind_hint.unwrap_or_default();
    if matches!(op, "predict_drag" | "predict_choice" | "predict_input") {
        ctx.active_say_seq = None;
    }
    let container_id = ctx.active_container.clone();
    let mut kw_obj = serde_json::Map::with_capacity(kwargs.len());
    for (k, v) in kwargs {
        kw_obj.insert(k, v);
    }
    ctx.commands.push(ScriptCommand {
        seq: ctx.seq,
        op: op.to_owned(),
        id: entity_id.clone(),
        bound_name,
        container_id: container_id.clone(),
        line,
        column,
        args_json: JsonValue::Array(args).to_string(),
        kwargs_json: JsonValue::Object(kw_obj).to_string(),
    });
    Ok(eval.heap().alloc(EntityRef {
        id: entity_id,
        kind: op.to_owned(),
        container_id,
        is_container: false,
        members: None,
    }))
}

/// 去除三引号多行 Markdown 的公共前导缩进与首尾空行。
fn dedent_markdown(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    let start = lines
        .iter()
        .position(|l| !l.trim().is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|l| !l.trim().is_empty())
        .map(|i| i + 1)
        .unwrap_or(start);
    let slice = &lines[start..end];
    let min_indent = slice
        .iter()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.bytes().take_while(|b| *b == b' ' || *b == b'\t').count())
        .min()
        .unwrap_or(0);
    slice
        .iter()
        .map(|l| {
            if l.len() >= min_indent && l.is_char_boundary(min_indent) {
                &l[min_indent..]
            } else {
                l.trim_start()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// 提取字符串中所有 `\span{name}{...}` 的名称。
fn collect_span_names(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(idx) = rest.find("\\span{") {
        let after = &rest[idx + 6..];
        if let Some(end) = after.find('}') {
            let name = after[..end].trim();
            if !name.is_empty() {
                out.push(name.to_owned());
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    out
}

/// 统一 Markdown 文档块发射器：`md(content)` 默认静默，可链式 `.say()` 升级为播讲节拍。
/// 1 个 `md()` = 1 条完整原子块，由 `nsh_base::text_view` 整块原生渲染标题/正文/列表/行内与块级公式；
/// 仅当首行为 `# 封面标题` 时抽出顶部通栏封面 `h1`，其余正文保持单块。
pub fn emit_md<'v>(content: &str, eval: &mut Evaluator<'v, '_, '_>) -> anyhow::Result<Value<'v>> {
    let dedented = dedent_markdown(content);
    let mut h1_span_owners: Vec<(String, String)> = Vec::new();
    let mut span_owners: Vec<(String, String)> = Vec::new();
    let mut doc_seq: Option<u32> = None;
    let mut body_spans: Vec<String> = Vec::new();

    {
        let ctx = ctx_mut(eval)?;
        ctx.active_say_seq = None;
        ctx.active_md_seq = None;
    }

    // 仅抽出首行 `# 封面标题` 作为通栏封面横幅，其余整段保持单一原子 Markdown 块
    let mut lines_iter = dedented.lines();
    let raw_body_md = if let Some(first) = lines_iter.next()
        && let Some(h1_title) = first.trim().strip_prefix("# ")
    {
        let h1_clean = tutorlang_ir::parse_speech_markdown(h1_title.trim()).display_markdown;
        let val = emit_doc_block("h1", &h1_clean, eval)?;
        if let Some(ent) = val.downcast_ref::<EntityRef>() {
            for sp in collect_span_names(&h1_clean) {
                h1_span_owners.push((sp.clone(), ent.id.clone()));
                span_owners.push((sp, ent.id.clone()));
            }
        }
        lines_iter.collect::<Vec<_>>().join("\n").trim().to_owned()
    } else {
        dedented
    };

    let parsed = tutorlang_ir::parse_speech_markdown(&raw_body_md);
    let body_md = parsed.display_markdown;

    if !body_md.is_empty() {
        let val = emit_doc_block("text", &body_md, eval)?;
        let ctx = ctx_mut(eval)?;
        let seq = ctx.seq;
        doc_seq = Some(seq);
        ctx.active_md_seq = Some(seq);
        ctx.active_say_seq = None;
        body_spans = collect_span_names(&body_md);
        if let Some(ent) = val.downcast_ref::<EntityRef>() {
            for sp in &body_spans {
                span_owners.push((sp.clone(), ent.id.clone()));
            }
        }
    }

    Ok(eval.heap().alloc(MdHandle {
        doc_seq,
        raw_body_md,
        body_md,
        h1_span_owners,
        body_spans,
        span_owners,
    }))
}

/// 链式 `.say()`：将紧邻 `md(...)` 产出的静默 `text` 命令原地升级为播讲 `say` 节拍。
pub fn emit_md_say<'v>(
    md: &MdHandle,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    let Some(doc_seq) = md.doc_seq else {
        anyhow::bail!(
            "纯 `# 封面标题` 的 `md(...)` 不支持直接 `.say()`，请在标题后补充正文或另起一行 `md(...).say()`"
        );
    };
    let parsed = tutorlang_ir::parse_speech_markdown(&md.raw_body_md);
    let sp_text = parsed.speech_text.clone();

    let say_id = format!("say-{doc_seq}");
    let ctx = ctx_mut(eval)?;
    if ctx.active_md_seq != Some(doc_seq) {
        anyhow::bail!("`.say(...)` 必须紧接在当前 `md(...)` 后链式调用（如 `md(...).say()`）");
    }
    let Some(cmd) = ctx
        .commands
        .last_mut()
        .filter(|c| c.seq == doc_seq && c.op == "text")
    else {
        anyhow::bail!("`.say(...)` 必须紧接在当前 `md(...)` 后链式调用（如 `md(...).say()`）");
    };
    let mut kw_obj = serde_json::Map::new();
    kw_obj.insert("speech".to_owned(), JsonValue::String(sp_text.clone()));
    kw_obj.insert("caption".to_owned(), JsonValue::String(md.body_md.clone()));
    if parsed.has_inline_speech {
        kw_obj.insert(
            "raw_md".to_owned(),
            JsonValue::String(md.raw_body_md.clone()),
        );
    }
    cmd.op = "say".to_owned();
    cmd.id = say_id.clone();
    cmd.bound_name = String::new();
    cmd.container_id = ctx.active_container.clone();
    cmd.args_json = "[]".to_owned();
    cmd.kwargs_json = JsonValue::Object(kw_obj).to_string();
    ctx.active_md_seq = None;
    ctx.active_say_seq = Some(doc_seq);

    let mut span_owners = md.h1_span_owners.clone();
    for sp in &md.body_spans {
        span_owners.push((sp.clone(), say_id.clone()));
    }

    Ok(eval.heap().alloc(SayHandle {
        seq: doc_seq,
        text: format!("{sp_text}\n{}\n{}", md.body_md, parsed.display_plain),
        span_owners,
    }))
}

/// 强类型 `say.at(keyword, action)` 发射器。
pub fn emit_say_at_keyword<'v>(
    say: &SayHandle,
    keyword: &str,
    action: Value<'v>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    if keyword.is_empty() {
        anyhow::bail!("`.at` 的关键词不能为空");
    }
    if keyword != "start" && keyword != "end" && !say.text.contains(keyword) {
        anyhow::bail!("`.at('{keyword}', ...)` 中的关键词 '{keyword}' 未出现在该句旁白中");
    }

    let mut cues = Vec::new();
    collect_animation_cues(action, &mut cues)?;

    let ctx = ctx_mut(eval)?;
    if ctx.active_say_seq != Some(say.seq) {
        anyhow::bail!(
            "`.at(...)` 必须紧接在当前 `md(...).say(...)` 句末链式调用，不可跨越新的 `md`、`scene` 或门控语句"
        );
    }

    for mut cue in cues {
        if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
            anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
        }
        ctx.unconsumed_cues.remove(&cue.cue_id);
        cue.kwargs
            .push(("at".to_owned(), JsonValue::String(keyword.to_owned())));
        ctx.seq += 1;
        let entity_id = ctx.allocate_id(None);
        let args_str = JsonValue::Array(cue.args).to_string();
        let mut kw_obj = serde_json::Map::with_capacity(cue.kwargs.len());
        for (k, v) in cue.kwargs {
            kw_obj.insert(k, v);
        }
        ctx.commands.push(ScriptCommand {
            seq: ctx.seq,
            op: cue.op,
            id: entity_id,
            bound_name: String::new(),
            container_id: ctx.active_container.clone(),
            line: cue.line,
            column: cue.column,
            args_json: args_str,
            kwargs_json: JsonValue::Object(kw_obj).to_string(),
        });
    }

    Ok(eval.heap().alloc(say.clone()))
}

fn collect_animation_cues<'v>(val: Value<'v>, out: &mut Vec<AnimationCue>) -> anyhow::Result<()> {
    if val.is_none() {
        return Ok(());
    }
    if let Some(cue) = val.downcast_ref::<AnimationCue>() {
        out.push(cue.clone());
        return Ok(());
    }
    if let Some(list) = tutorlang_starlark::starlark::values::list::ListRef::from_value(val) {
        for item in list.iter() {
            collect_animation_cues(item, out)?;
        }
        return Ok(());
    }
    if let Some(tuple) = tutorlang_starlark::starlark::values::tuple::TupleRef::from_value(val) {
        for item in tuple.iter() {
            collect_animation_cues(item, out)?;
        }
        return Ok(());
    }
    anyhow::bail!(
        "`.at(...)` 的动作列表仅支持 write/show/hide/spotlight/highlight/link/enclose/v.to/v.expect 返回的动画对象，收到 {val}"
    )
}

/// 强类型 `sc.view(...)` 入参包。
pub struct ViewCallParams<'v> {
    pub title: Option<&'v str>,
    pub x: Option<[f64; 2]>,
    pub y: Option<[f64; 2]>,
    pub z: Option<[f64; 2]>,
    pub r: Option<f64>,
    pub axes: Option<bool>,
    pub grid: Option<GridKind>,
    pub x_step: Option<f64>,
    pub step: Option<f64>,
    pub unit: Option<&'v str>,
    pub x_label: Option<&'v str>,
    pub y_label: Option<&'v str>,
    pub z_label: Option<&'v str>,
    pub box3d: Option<bool>,
    pub xy_plane3d: Option<bool>,
    pub camera: Option<Value<'v>>,
    pub bg: Option<tutorlang_ir::SceneColor>,
    pub state: Option<Value<'v>>,
    pub compiled_render: Option<Value<'v>>,
    pub shared_keys: Option<Value<'v>>,
    pub state_drivers: Option<Value<'v>>,
    pub uses_telemetry: bool,
}

/// 在 `scene(...)` 容器内创建一个强类型视口 `view(...)`。
pub fn emit_scene_view<'v>(
    scene_entity: &EntityRef,
    params: ViewCallParams<'v>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<Value<'v>> {
    if scene_entity.kind != "scene" {
        anyhow::bail!(
            "只有 'scene(...)' 对象支持调用 '.view(...)'，收到 '{}'",
            scene_entity.kind
        );
    }

    let parsed_x_step_pi = match params.x_step {
        None => false,
        Some(num) => {
            if !num.is_finite() || num <= 0.0 {
                anyhow::bail!(
                    "sc.view(..., x_step=...) 必须传入正数步长（如 x_step=pi 或 x_step=pi/2）"
                );
            }
            let ratio = num / std::f64::consts::PI;
            [1.0_f64, 2.0, 3.0, 4.0, 6.0].iter().any(|&den| {
                let k = (ratio * den).round();
                k >= 1.0 && (ratio - k / den).abs() < 1e-3
            })
        }
    };
    let r_opt = match params.r {
        None => None,
        Some(v) if v.is_finite() && v > 0.0 => Some(v),
        Some(_) => anyhow::bail!("sc.view(..., r=...) 必须传入有限正数半径"),
    };
    let parsed_camera_deg: Option<[f64; 2]> = match params.camera {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => {
            let items: Vec<Value<'v>> = v
                .iterate(eval.heap())
                .map_err(|_| {
                    anyhow::anyhow!("sc.view(..., camera=...) 必须是 (yaw_deg, pitch_deg) 二元组")
                })?
                .collect();
            if items.len() != 2 {
                anyhow::bail!(
                    "sc.view(..., camera=...) 需要恰好 2 个角度值 (yaw_deg, pitch_deg)，收到 {} 个",
                    items.len()
                );
            }
            let unpack_num = |x: Value<'v>| -> anyhow::Result<f64> {
                if let Some(i) = x.unpack_i32() {
                    Ok(f64::from(i))
                } else if let Some(f) = x.downcast_ref::<starlark::values::float::StarlarkFloat>() {
                    Ok(f.0)
                } else {
                    anyhow::bail!("sc.view(..., camera=...) 元素必须是数值角度（单位：度）")
                }
            };
            let yaw = unpack_num(items[0])?;
            let pitch = unpack_num(items[1])?;
            if !yaw.is_finite() || !pitch.is_finite() {
                anyhow::bail!("sc.view(..., camera=...) 角度必须为有限数");
            }
            Some([yaw, pitch.clamp(-85.0, 85.0)])
        }
    };
    let default_camera =
        parsed_camera_deg.map(|[yaw_d, pitch_d]| [yaw_d.to_radians(), pitch_d.to_radians()]);

    let (line, column) = current_call_loc(eval);
    let ctx = ctx_mut(eval)?;
    if ctx.commands.len() >= MAX_EMITTED_COMMANDS {
        anyhow::bail!("单脚本产出的指令数量超过上限 ({MAX_EMITTED_COMMANDS})");
    }

    let bind_hint = ctx.current_bind_hint.take();
    ctx.seq += 1;
    let entity_id = ctx.allocate_id(bind_hint.as_deref());
    let bound_name = bind_hint.unwrap_or_default();

    let title_str = params.title.unwrap_or(&entity_id).to_owned();
    let grid_base = params.grid.unwrap_or(GridKind::Cartesian);
    let is_3d_grid = matches!(grid_base, GridKind::Cylindrical | GridKind::Spherical);
    let mut x_opt = params.x;
    let mut y_opt = params.y;
    let mut z_opt = params.z;
    if let Some(r) = r_opt {
        if x_opt.is_none() {
            x_opt = Some([-r, r]);
        }
        if y_opt.is_none() {
            y_opt = Some([-r, r]);
        }
        if z_opt.is_none() && grid_base == GridKind::Spherical {
            z_opt = Some([-r, r]);
        }
    }
    let is_3d = z_opt.is_some() || is_3d_grid;
    if is_3d && grid_base == GridKind::Polar {
        anyhow::bail!(
            "3D 视口不能使用 2D 极坐标 Grid.polar；请改用 Grid.cylindrical 或 Grid.spherical"
        );
    }
    if !is_3d && is_3d_grid {
        anyhow::bail!(
            "Grid.{:?} 需要 3D 视口，请指定 z=(z0, z1) 或半径 r=...",
            grid_base
        );
    }

    if let Some(render_val) = params.compiled_render {
        let initial_state = match params.state {
            Some(st_val) => starlark_dict_to_model_state(st_val)?,
            None => ModelState::new(),
        };
        let view_bounds = tutorlang_ir::ViewBounds {
            x: x_opt,
            y: y_opt,
            z: z_opt,
            is_3d,
        };
        let bounds = view_bounds.as_2d_fallback();
        let grid = if params.axes == Some(false) && params.grid.is_none() {
            GridKind::None
        } else {
            grid_base
        };
        let axes = match grid {
            GridKind::None => false,
            GridKind::Polar => true,
            _ => params.axes.unwrap_or(view_bounds.is_3d),
        };
        let show_box = params.box3d.unwrap_or(true);
        let show_xy_plane = params.xy_plane3d.unwrap_or(true);
        let shared_state_keys: HashSet<String> = match params.shared_keys {
            Some(v) => starlark_to_json(v)?
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|it| it.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default(),
            None => HashSet::new(),
        };
        let mut state_drivers: Vec<StateDriver> = Vec::new();
        let mut state_controls: Vec<StateControl> = Vec::new();
        if let Some(v) = params.state_drivers
            && let Some(arr) = starlark_to_json(v)?.as_array()
        {
            for item in arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let Some(key) = obj.get("key").and_then(|v| v.as_str()).map(str::to_owned) else {
                    continue;
                };
                for legacy_kw in ["label", "options", "unit"] {
                    if obj.contains_key(legacy_kw) {
                        anyhow::bail!(
                            "sc.input(...) 不再接受顶层 `{legacy_kw}=...`，请使用 `ui=slider(...)/toggle(...)/choice(...)` 显式声明外置控件"
                        );
                    }
                }
                let playing = obj.get("play").and_then(|v| v.as_bool()).unwrap_or(false);
                let mut ui_min_max: Option<(f64, f64)> = None;
                let mut has_ui = false;

                // 严格显式控件契约：仅当声明了 `ui=slider/toggle/choice(...)` 才生成外置控件
                if let Some(ui_val) = obj.get("ui")
                    && !ui_val.is_null()
                {
                    let ui_obj = ui_val.as_object().ok_or_else(|| {
                        anyhow::anyhow!(
                            "sc.input(..., ui=...) 须传入 slider(...)/toggle(...)/choice(...)"
                        )
                    })?;
                    let ui_kind = ui_obj.get("$ui").and_then(|v| v.as_str()).ok_or_else(|| {
                        anyhow::anyhow!(
                            "sc.input(..., ui=...) 须传入 slider(...)/toggle(...)/choice(...)"
                        )
                    })?;
                    has_ui = true;
                    match ui_kind {
                        "slider" => {
                            let min = obj.get("min").and_then(|v| v.as_f64()).ok_or_else(|| {
                                anyhow::anyhow!(
                                    "sc.input(..., ui=slider(...)) 必须在 sc.input 上提供有限数值 min"
                                )
                            })?;
                            let max = obj.get("max").and_then(|v| v.as_f64()).ok_or_else(|| {
                                anyhow::anyhow!(
                                    "sc.input(..., ui=slider(...)) 必须在 sc.input 上提供有限数值 max"
                                )
                            })?;
                            if min >= max {
                                anyhow::bail!(
                                    "sc.input(..., ui=slider(...)) 要求 min < max，收到 min={min}, max={max}"
                                );
                            }
                            let step = obj.get("step").and_then(|v| v.as_f64());
                            let unit = ui_obj
                                .get("unit")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned();
                            let label = ui_obj
                                .get("label")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or(&key)
                                .to_owned();
                            ui_min_max = Some((min, max));
                            state_controls.push(StateControl {
                                key: key.clone(),
                                label,
                                kind: StateControlKind::Slider {
                                    min,
                                    max,
                                    step,
                                    unit,
                                },
                            });
                        }
                        "toggle" => {
                            let label = ui_obj
                                .get("label")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .unwrap_or(&key)
                                .to_owned();
                            state_controls.push(StateControl {
                                key: key.clone(),
                                label,
                                kind: StateControlKind::Toggle,
                            });
                        }
                        "choice" => {
                            let opts_arr = ui_obj
                                .get("options")
                                .and_then(|v| v.as_array())
                                .ok_or_else(|| anyhow::anyhow!("choice(...) 缺少 options 列表"))?;
                            let mut parsed_opts = Vec::with_capacity(opts_arr.len());
                            for opt in opts_arr {
                                if let Some(pair) = opt.as_array()
                                    && pair.len() >= 2
                                {
                                    let val = pair[0].clone();
                                    let text = pair[1]
                                        .as_str()
                                        .map(str::to_owned)
                                        .unwrap_or_else(|| pair[1].to_string());
                                    parsed_opts.push((val, text));
                                } else {
                                    let text = opt
                                        .as_str()
                                        .map(str::to_owned)
                                        .unwrap_or_else(|| opt.to_string());
                                    parsed_opts.push((opt.clone(), text));
                                }
                            }
                            if parsed_opts.is_empty() {
                                anyhow::bail!("choice(options, ...) 至少需要 1 个选项");
                            }
                            let label = ui_obj
                                .get("label")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned();
                            state_controls.push(StateControl {
                                key: key.clone(),
                                label,
                                kind: StateControlKind::Choice {
                                    options: parsed_opts,
                                },
                            });
                        }
                        other => anyhow::bail!("未知的 ui 控件类型 `{other}`"),
                    }
                }
                // 仅当存在时间驱动参数或隐藏数值范围时注册 StateDriver
                if playing
                    || obj.contains_key("period")
                    || obj.contains_key("speed")
                    || obj.contains_key("loop")
                    || !has_ui
                {
                    let (def_min, def_max) = ui_min_max.unwrap_or((0.0, std::f64::consts::TAU));
                    let min = obj.get("min").and_then(|v| v.as_f64()).unwrap_or(def_min);
                    let max = obj.get("max").and_then(|v| v.as_f64()).unwrap_or(def_max);
                    let period_ms = obj
                        .get("period")
                        .and_then(|v| v.as_f64())
                        .filter(|p| p.is_finite() && *p > 0.0)
                        .or_else(|| {
                            obj.get("speed")
                                .and_then(|v| v.as_f64())
                                .filter(|s| s.is_finite() && *s > 0.0)
                                .map(|s| ((max - min).abs().max(1e-9) / s) * 1000.0)
                        })
                        .unwrap_or(4000.0);
                    let loop_mode = match obj.get("loop").and_then(|v| v.as_str()) {
                        Some("bounce") | Some("reverse") => StateLoopMode::Bounce,
                        Some("forever") | Some("indefinite") => StateLoopMode::Forever,
                        _ => StateLoopMode::Forward,
                    };
                    state_drivers.push(StateDriver {
                        key,
                        min,
                        max,
                        period_ms,
                        loop_mode,
                        playing,
                    });
                }
            }
        }
        let hidden_key = format!("__tutor_d2_render_{entity_id}");
        eval.module().set(&hidden_key, render_val);
        let ctx_again = ctx_mut(eval)?;
        ctx_again.pending_d2_views.push(PendingD2View {
            view_id: entity_id.clone(),
            scene_id: scene_entity.id.clone(),
            hidden_key,
            title: title_str.clone(),
            bounds,
            view_bounds,
            axes,
            grid,
            x_step_pi: parsed_x_step_pi,
            show_box,
            show_xy_plane,
            default_camera,
            bg: params.bg,
            initial_state,
            shared_state_keys,
            state_drivers,
            state_controls,
            uses_telemetry: params.uses_telemetry,
        });
    }

    let ctx = ctx_mut(eval)?;
    let members = Some(
        ctx.containers
            .entry(entity_id.clone())
            .or_insert_with(|| Arc::new(Mutex::new(Vec::new())))
            .clone(),
    );

    if !bound_name.is_empty()
        && let Some(scene_members) = &scene_entity.members
        && let Ok(mut guard) = scene_members.lock()
    {
        guard.push((
            bound_name.clone(),
            json!({ "$ref": entity_id, "$kind": "view" }),
        ));
    }

    ctx.active_say_seq = None;
    ctx.active_md_seq = None;
    ctx.active_container = entity_id.clone();
    ctx.active_container_kind = "view".to_owned();

    let mut pos_json = Vec::new();
    if let Some(t) = params.title {
        pos_json.push(JsonValue::String(t.to_owned()));
    }
    let mut kw_obj = serde_json::Map::new();
    kw_obj.insert(
        "parent".to_owned(),
        json!({ "$ref": scene_entity.id, "$kind": "scene" }),
    );
    if let Some(x) = params.x {
        kw_obj.insert("x".to_owned(), json!(x));
    }
    if let Some(y) = params.y {
        kw_obj.insert("y".to_owned(), json!(y));
    }
    if let Some(z) = params.z {
        kw_obj.insert("z".to_owned(), json!(z));
    }
    if let Some(r) = r_opt {
        kw_obj.insert("r".to_owned(), json!(r));
    }
    if let Some(ax) = params.axes {
        kw_obj.insert("axes".to_owned(), JsonValue::Bool(ax));
    }
    if let Some(st) = params.step {
        kw_obj.insert("step".to_owned(), json!(st));
    }
    if let Some(u) = params.unit {
        kw_obj.insert("unit".to_owned(), JsonValue::String(u.to_owned()));
    }
    if let Some(xl) = params.x_label {
        kw_obj.insert("x_label".to_owned(), JsonValue::String(xl.to_owned()));
    }
    if let Some(yl) = params.y_label {
        kw_obj.insert("y_label".to_owned(), JsonValue::String(yl.to_owned()));
    }
    if let Some(zl) = params.z_label {
        kw_obj.insert("z_label".to_owned(), JsonValue::String(zl.to_owned()));
    }
    if let Some(b) = params.box3d {
        kw_obj.insert("box3d".to_owned(), JsonValue::Bool(b));
    }
    if let Some(xy) = params.xy_plane3d {
        kw_obj.insert("xy_plane3d".to_owned(), JsonValue::Bool(xy));
    }
    if let Some(cam) = parsed_camera_deg {
        kw_obj.insert("camera".to_owned(), json!(cam));
    }

    ctx.commands.push(ScriptCommand {
        seq: ctx.seq,
        op: "view".to_owned(),
        id: entity_id.clone(),
        bound_name,
        container_id: scene_entity.id.clone(),
        line,
        column,
        args_json: JsonValue::Array(pos_json).to_string(),
        kwargs_json: JsonValue::Object(kw_obj).to_string(),
    });

    Ok(eval.heap().alloc(EntityRef {
        id: entity_id,
        kind: "view".to_owned(),
        container_id: scene_entity.id.clone(),
        is_container: true,
        members,
    }))
}
