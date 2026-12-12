pub mod body_dsl;
mod builtins;
pub mod dragology;
pub mod field_dsl;
pub mod geom_builtins;
pub mod graph_dsl;
pub mod lowering;
pub mod particle_dsl;
pub mod plan_dsl;
mod runtime;
pub mod scene_typed;
pub mod style_types;
mod values;

pub use dragology::{SceneProgram, StateControl, StateControlKind, StateDriver, StateLoopMode};
pub use plan_dsl::CompiledScenePlan;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tutorlang_ir::{ScriptCommand, ScriptDiagnostic, ScriptEvalResult};
use tutorlang_starlark::starlark::codemap::FileSpanRef;
use tutorlang_starlark::starlark::environment::{FrozenModule, Globals, Module};
use tutorlang_starlark::starlark::eval::{BeforeStmtFunc, BeforeStmtFuncDyn, Evaluator};
use tutorlang_starlark::starlark_syntax::syntax::AstModule;
use tutorlang_starlark::{
    BlockSplitter, FrozenRenderHandle, SourceBlock, load_frozen_history, tutor_dialect,
};

use crate::builtins::dsl_globals;
use crate::runtime::{ActiveStmtTracker, DslContext, ctx_mut, is_tutor_entity_builtin};

const MAX_CALL_DEPTH: usize = 64;
const MAX_TICK_COUNT: u64 = 5_000_000;

struct StmtTrackerHook;

impl<'e> BeforeStmtFuncDyn<'e> for StmtTrackerHook {
    fn call<'v>(
        &mut self,
        span_ref: FileSpanRef,
        continued: bool,
        eval: &mut Evaluator<'v, '_, 'e>,
    ) -> tutorlang_starlark::starlark::Result<()> {
        if continued {
            return Ok(());
        }
        let mut flush_err: Option<anyhow::Error> = None;
        if let Ok(ctx) = ctx_mut(eval) {
            // 先结算上一条顶层表达式/赋值，检查是否有未消费的独立动画描述
            // 注意：此处先借出 span hint 所需信息，再统一触发 flush
            let _ = &ctx.active_container;
        }
        // 分两步避开同时可变借用 `eval` 与 `ctx`
        let prev_is_expr = eval
            .extra_mut
            .as_deref()
            .and_then(|e| e.downcast_ref::<DslContext>())
            .is_some_and(|c| c.active_tracker.is_expr_stmt);
        let prev_top_bind = eval
            .extra_mut
            .as_deref()
            .and_then(|e| e.downcast_ref::<DslContext>())
            .and_then(|c| c.active_tracker.top_level_assign.clone());

        if let Some((name, container_id)) = prev_top_bind
            && !container_id.is_empty()
            && let Some(val) = eval.module().get(&name)
            && val.get_type() != "function"
            && let Ok(json_val) = values::starlark_to_json(val)
            && let Ok(ctx) = ctx_mut(eval)
            && let Some(members) = ctx.containers.get(&container_id)
            && let Ok(mut guard) = members.lock()
        {
            if let Some(entry) = guard.iter_mut().find(|(k, _)| k == &name) {
                entry.1 = json_val;
            } else {
                guard.push((name, json_val));
            }
        }

        if let Ok(ctx) = ctx_mut(eval) {
            if prev_is_expr {
                for cue_id in ctx.active_tracker.created_cue_ids.drain(..) {
                    if let Some(meta) = ctx.unconsumed_cues.remove(&cue_id) {
                        flush_err = Some(anyhow::anyhow!(
                            "动画描述 '{}(...)' 不能独立调用，请放入 'md(...).say().at(\"关键词\", [...])' 中调度（第 {} 行）",
                            meta.op,
                            meta.line
                        ));
                        break;
                    }
                }
            } else {
                ctx.active_tracker.created_cue_ids.clear();
            }

            ctx.active_md_seq = None;
            if let Some(hint) = ctx.stmt_hints.get(&span_ref.span).cloned() {
                ctx.current_bind_hint = hint.assign_ident;
                ctx.current_line = hint.line;
                ctx.current_column = hint.column;
                ctx.active_tracker = ActiveStmtTracker {
                    top_level_assign: hint
                        .top_level_assign
                        .map(|n| (n, ctx.active_container.clone())),
                    is_expr_stmt: hint.is_expr_stmt,
                    created_cue_ids: Vec::new(),
                };
            } else {
                ctx.current_bind_hint = None;
                ctx.active_tracker = ActiveStmtTracker::default();
            }
        }

        if let Some(err) = flush_err {
            return Err(tutorlang_starlark::starlark::Error::new_other(err));
        }
        Ok(())
    }
}

/// 纯 Rust TutorLang 流式解析与 Starlark 超集求值会话。
pub struct TutorLangSession {
    globals: Globals,
    splitter: BlockSplitter,
    history: Vec<FrozenModule>,
    ctx: DslContext,
}

impl Default for TutorLangSession {
    fn default() -> Self {
        Self::new()
    }
}

impl TutorLangSession {
    pub fn new() -> Self {
        Self {
            globals: dsl_globals(),
            splitter: BlockSplitter::default(),
            history: Vec::new(),
            ctx: DslContext::default(),
        }
    }

    pub fn reset(&mut self) {
        self.splitter = BlockSplitter::default();
        self.history.clear();
        self.ctx = DslContext::default();
    }

    /// 增量推入一段源码分片，立即求值已就绪顶层块并返回新增指令与诊断。
    pub fn push_chunk(&mut self, chunk: &str) -> ScriptEvalResult {
        let blocks = self.splitter.push(chunk);
        self.run_blocks(blocks)
    }

    /// 结束当前输入流，刷出末尾残余语句块并求值，原子校验场景计划。
    pub fn finish(&mut self) -> ScriptEvalResult {
        let blocks = self.splitter.finish();
        let mut res = self.run_blocks(blocks);
        if let Err(err) = plan_dsl::finalize_scene_plans(&mut self.ctx) {
            res.diagnostics.push(ScriptDiagnostic {
                line: 1,
                column: 1,
                message: err.to_string(),
            });
            res.ok = false;
        }
        res
    }

    /// 一次性重置并执行完整 `.tutor` 脚本源码（在单个可变 Starlark `Module` 内执行，支持全量 `list.append` 与同作用域直写降归）。
    pub fn eval_all(&mut self, source: &str) -> ScriptEvalResult {
        self.reset();
        let lowered = lowering::lower_direct_d2_views(source);
        let mut res = self.run_blocks(vec![SourceBlock {
            source: lowered,
            start_line: 1,
        }]);
        if res.diagnostics.is_empty()
            && let Err(err) = plan_dsl::finalize_scene_plans(&mut self.ctx)
        {
            res.diagnostics.push(ScriptDiagnostic {
                line: 1,
                column: 1,
                message: err.to_string(),
            });
        }
        ScriptEvalResult {
            ok: res.diagnostics.is_empty(),
            commands: res.commands,
            diagnostics: res.diagnostics,
            pending_lines: 0,
        }
    }

    /// 仅做 Starlark 超集方言语法校验，不修改会话状态。
    pub fn validate(&self, source: &str) -> Vec<ScriptDiagnostic> {
        let normalized = lowering::normalize_raw_fstrings(source);
        match AstModule::parse("<tutorlang>", normalized, &tutor_dialect()) {
            Ok(_) => Vec::new(),
            Err(err) => vec![diagnostic_from_starlark(&err, 1)],
        }
    }

    pub fn active_container(&self) -> &str {
        &self.ctx.active_container
    }

    pub fn total_commands(&self) -> u32 {
        self.ctx.commands.len() as u32
    }

    pub fn commands(&self) -> &[ScriptCommand] {
        &self.ctx.commands
    }

    pub fn d2_views(&self) -> &HashMap<String, SceneProgram> {
        &self.ctx.d2_views
    }

    pub fn scene_plans(&self) -> &HashMap<String, CompiledScenePlan> {
        &self.ctx.scene_plans
    }

    fn run_blocks(&mut self, blocks: Vec<SourceBlock>) -> ScriptEvalResult {
        let dialect = tutor_dialect();
        let before_cmds = self.ctx.commands.len();
        let mut diagnostics = Vec::new();
        let prelude = plan_dsl::plan_prelude_module(&self.globals);

        for block in blocks {
            let normalized = lowering::normalize_raw_fstrings(&block.source);
            let ast = match AstModule::parse("<tutorlang>", normalized, &dialect) {
                Ok(m) => m,
                Err(err) => {
                    diagnostics.push(diagnostic_from_starlark(&err, block.start_line));
                    continue;
                }
            };

            let eval_res = Module::with_temp_heap(|module| {
                // 先挂载全局冻结的只读教学菜谱 prelude（如 fluid_2d），再覆盖用户历史块
                module.import_public_symbols(prelude);
                load_frozen_history(&module, &self.history);
                // 若前一历史块定义了容器成员，确保容器中 `Arc<Mutex<...>>` 已与当前最新绑定保持一致
                sync_reloaded_containers(&module, &self.ctx.containers);

                self.ctx.clear_chunk_ephemera();
                self.ctx.index_ast(&ast, block.start_line);

                let eval_out = {
                    let mut eval = Evaluator::new(&module);
                    let _ = eval.set_max_callstack_size(MAX_CALL_DEPTH);
                    let _ = eval.set_max_tick_count(MAX_TICK_COUNT);
                    eval.before_stmt_for_dap(BeforeStmtFunc::from_dyn(Box::new(StmtTrackerHook)));
                    eval.extra_mut = Some(&mut self.ctx);
                    eval.eval_module(ast, &self.globals)
                };

                eval_out?;
                if let Err(err) = self.ctx.flush_active_statement(&module) {
                    return Err(tutorlang_starlark::starlark::Error::new_other(err));
                }
                let frozen = module.freeze()?;
                let mut probe_kinds_map: HashMap<String, String> = HashMap::new();
                for builder in self.ctx.scene_plan_builders.values() {
                    for m in &builder.measures {
                        let kind = match m.reduce {
                            tutorlang_ir::MeasureReduceKind::Profile => "intensity",
                            tutorlang_ir::MeasureReduceKind::SurfaceWrench => "force",
                            _ => "series",
                        };
                        probe_kinds_map.insert(m.measure_id.clone(), kind.to_owned());
                    }
                }
                let probe_kinds: std::sync::Arc<std::collections::HashMap<String, String>> =
                    std::sync::Arc::new(probe_kinds_map);
                let mut evaluated_trees: Vec<(String, tutorlang_ir::SceneTree)> = Vec::new();
                for pending in self.ctx.pending_d2_views.drain(..) {
                    if let Ok((owned_fn, _)) = frozen.get_any_visibility(&pending.hidden_key) {
                        let prog = SceneProgram {
                            view_id: pending.view_id.clone(),
                            scene_id: pending.scene_id,
                            title: pending.title,
                            bounds: pending.bounds,
                            view_bounds: pending.view_bounds,
                            axes: pending.axes,
                            grid: pending.grid,
                            x_step_pi: pending.x_step_pi,
                            show_box: pending.show_box,
                            show_xy_plane: pending.show_xy_plane,
                            default_camera: pending.default_camera,
                            bg: pending.bg,
                            initial_state: pending.initial_state,
                            shared_state_keys: pending.shared_state_keys,
                            state_drivers: pending.state_drivers,
                            state_controls: pending.state_controls,
                            uses_telemetry: pending.uses_telemetry,
                            probe_kinds: std::sync::Arc::clone(&probe_kinds),
                            render_fn: FrozenRenderHandle::new(owned_fn),
                            dep_cache: std::sync::Arc::new(std::sync::Mutex::new(
                                std::collections::HashMap::new(),
                            )),
                            vol_cache: std::sync::Arc::new(std::sync::Mutex::new(
                                std::collections::HashMap::new(),
                            )),
                        };
                        match prog.eval_tree(&prog.initial_state) {
                            Ok(tree) => evaluated_trees.push((pending.view_id.clone(), tree)),
                            Err(err) => {
                                return Err(tutorlang_starlark::starlark::Error::new_other(err));
                            }
                        }
                        self.ctx.d2_views.insert(pending.view_id, prog);
                    }
                }
                self.history.push(frozen);
                Ok::<(), tutorlang_starlark::starlark::Error>(())
            });

            if let Err(err) = eval_res {
                diagnostics.push(diagnostic_from_starlark(&err, block.start_line));
            }
        }

        let commands = self.ctx.commands[before_cmds..].to_vec();
        ScriptEvalResult {
            ok: diagnostics.is_empty(),
            commands,
            diagnostics,
            pending_lines: self.splitter.pending_line_count(),
        }
    }
}

fn sync_reloaded_containers<'v>(
    _module: &Module<'v>,
    _containers: &HashMap<String, Arc<Mutex<Vec<(String, serde_json::Value)>>>>,
) {
    // 历史 `EntityRef` 在冻结与跨块重载后保留同一个 `Arc<Mutex<...>>` 句柄，直接可访问成员
}

fn diagnostic_from_starlark(
    err: &tutorlang_starlark::starlark::Error,
    base_line: u32,
) -> ScriptDiagnostic {
    let raw_msg = err.without_diagnostic().to_string();
    let message = enrich_error_message(&raw_msg);
    if let Some(span) = err.span() {
        let resolved = span.resolve_span();
        ScriptDiagnostic {
            line: base_line + resolved.begin.line as u32,
            column: resolved.begin.column as u32 + 1,
            message,
        }
    } else {
        ScriptDiagnostic {
            line: base_line,
            column: 1,
            message,
        }
    }
}

fn enrich_error_message(raw: &str) -> String {
    if raw.contains("`load` statements are not allowed") {
        return "TutorLang 禁止使用 load/import（零导入内置环境）".to_owned();
    }
    if raw.contains("Object of type `tutor_probe_reading` has no attribute `vec`") {
        return format!(
            "{raw}\n提示：标量/曲线探针不提供物理矢量 .vec（仅 force / velocity 探针提供 .vec）；取标量请用 .val，取曲线当前/峰值单点 (x, y) 请用 .point，取折线点集请用 .pts"
        );
    }
    for (ty, hint) in [
        (
            "ColorEnum",
            "blue / red / green / purple / orange / yellow / amber / teal / cyan / pink / magenta / brown / slate / gray / black / white",
        ),
        ("FillEnum", "none / light / solid"),
        ("SizeEnum", "sm / md / lg"),
        ("WeightEnum", "thin / normal / bold"),
        ("LineStyleEnum", "solid / dashed / dotted"),
        ("PointStyleEnum", "point / open / cross"),
        (
            "GridEnum",
            "cartesian / polar / cylindrical / spherical / none",
        ),
    ] {
        let marker = format!("Object of type `{ty}` has no attribute ");
        if raw.contains(&marker) {
            return format!("{raw}\n提示：{ty} 合法成员：{hint}");
        }
    }
    if let Some(name) = extract_backtick_between(raw, "Variable `", "` not found")
        && let Some(snake) = camel_to_snake_builtin(name)
    {
        return format!("未知命令 '{name}'，请使用全小写 snake_case 命令 '{snake}'");
    }
    if let Some(method) = extract_between_after_no_attr(raw)
        && let Some(suggestion) = suggest_snake_entity_method(method)
    {
        return format!("请使用全小写 snake_case 方法 '.{suggestion}'，不支持 '.{method}'");
    }
    if raw.contains("has no attribute `atKeyword`") {
        return "请使用全小写方法 '.at(关键词, [...])'，不支持 '.atKeyword'".to_owned();
    }
    raw.to_owned()
}

fn extract_backtick_between<'a>(text: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    let rest = text.strip_prefix(prefix)?;
    rest.strip_suffix(suffix)
}

fn extract_between_after_no_attr(text: &str) -> Option<&str> {
    let marker = "has no attribute `";
    let idx = text.find(marker)?;
    let rest = &text[idx + marker.len()..];
    rest.strip_suffix('`')
}

fn suggest_snake_builtin(name: &str) -> Option<&'static str> {
    match name {
        "Map" | "map" => Some("topic"),
        "Scene" => Some("scene"),
        "Note" | "note" => Some("card"),
        "Point3D" => Some("point"),
        "Segment3D" => Some("segment"),
        "Plane3D" => Some("plane"),
        "Sphere3D" => Some("sphere"),
        "Cube3D" => Some("box"),
        "Cylinder3D" => Some("cylinder"),
        "Cone3D" => Some("cone"),
        "Surface3D" => Some("surface"),
        _ => None,
    }
}

fn camel_to_snake_builtin(name: &str) -> Option<String> {
    if let Some(mapped) = suggest_snake_builtin(name) {
        return Some(mapped.to_owned());
    }
    let mut out = String::new();
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    (is_tutor_entity_builtin(&out) || crate::runtime::is_animation_cue_op(&out)).then_some(out)
}

fn suggest_snake_entity_method(method: &str) -> Option<&'static str> {
    match method {
        "setColor" => Some("set_color"),
        "setVisible" => Some("set_visible"),
        "setFixed" => Some("set_fixed"),
        "setFilling" => Some("set_filling"),
        "setLineThickness" => Some("set_line_thickness"),
        "setLineStyle" => Some("set_line_style"),
        "setDecorationType" => Some("set_decoration_type"),
        "setCaption" => Some("set_caption"),
        "showLabel" => Some("show_label"),
        "setLabelMode" => Some("set_label_mode"),
        "setPointSize" => Some("set_point_size"),
        "setFont" => Some("set_font"),
        "setCoords" => Some("set_coords"),
        "setValue" => Some("set_value"),
        "setTextValue" => Some("set_text_value"),
        "setDynamicCaption" => Some("set_dynamic_caption"),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
