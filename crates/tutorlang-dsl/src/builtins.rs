use serde_json::{Value as JsonValue, json};
use starlark::collections::SmallMap;
use starlark::environment::{Globals, GlobalsBuilder, MethodsBuilder};
use starlark::eval::Evaluator;
use starlark::starlark_module;
use starlark::values::tuple::UnpackTuple;
use starlark::values::{Value, ValueLike};

use crate::runtime::{
    ViewCallParams, emit_animation_cue, emit_md, emit_md_say, emit_say_at_keyword, emit_scene,
    emit_scene_view, emit_step_command, emit_think,
};
use crate::style_types::{ColorVal, GridVal, NumArg};
use crate::values::{
    AxisRangeArg, BroadcastTargetArg, EntityRef, GeomTargetRef, MdHandle, PartRef, SayHandle,
    TargetArg, UiControlSpec, UiControlVal, starlark_to_json,
};

#[starlark_module]
pub fn entity_methods(methods: &mut MethodsBuilder) {
    fn write<'v>(
        this: &EntityRef,
        duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue(
            "write",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            kw,
            eval,
        )
    }

    fn show<'v>(
        this: &EntityRef,
        duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue(
            "show",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            kw,
            eval,
        )
    }

    fn hide<'v>(
        this: &EntityRef,
        duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue(
            "hide",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            kw,
            eval,
        )
    }

    fn to<'v>(
        this: &EntityRef,
        #[starlark(require = named)] duration: Option<NumArg>,
        #[starlark(kwargs)] state: SmallMap<String, Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let mut kw = Vec::with_capacity(state.len() + 1);
        for (k, v) in state {
            if k == "at" {
                anyhow::bail!(
                    "已移除独立的 'at=' 参数，请使用 'md(...).say().at(\"关键词\", [v.to(...)])' 绑定"
                );
            }
            kw.push((k, starlark_to_json(v)?));
        }
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue(
            "to",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            kw,
            eval,
        )
    }

    fn expect<'v>(
        this: &EntityRef,
        #[starlark(require = named)] prompt: Option<&str>,
        #[starlark(kwargs)] state: SmallMap<String, Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let mut kw = Vec::with_capacity(state.len() + 1);
        for (k, v) in state {
            if k == "at" {
                anyhow::bail!(
                    "已移除独立的 'at=' 参数，请使用 'md(...).say().at(\"关键词\", [v.expect(...)])' 绑定"
                );
            }
            kw.push((k, starlark_to_json(v)?));
        }
        if let Some(p) = prompt {
            kw.push(("prompt".to_owned(), JsonValue::String(p.to_owned())));
        }
        emit_animation_cue(
            "expect",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            kw,
            eval,
        )
    }

    fn predict_drag<'v>(
        this: &EntityRef,
        #[starlark(require = named)] prompt: &str,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_step_command(
            "predict_drag",
            vec![json!({ "$ref": this.id, "$kind": this.kind })],
            vec![("prompt".to_owned(), JsonValue::String(prompt.to_owned()))],
            eval,
        )
    }

    fn __node<'v>(this: &EntityRef, name: &str) -> anyhow::Result<PartRef> {
        Ok(PartRef {
            target_id: this.id.clone(),
            part: name.to_owned(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn view<'v>(
        this: &EntityRef,
        #[starlark(require = named)] title: Option<&'v str>,
        #[starlark(require = named)] x: Option<AxisRangeArg>,
        #[starlark(require = named)] y: Option<AxisRangeArg>,
        #[starlark(require = named)] z: Option<AxisRangeArg>,
        #[starlark(require = named)] r: Option<NumArg>,
        #[starlark(require = named)] axes: Option<bool>,
        #[starlark(require = named)] grid: Option<&GridVal>,
        #[starlark(require = named)] x_step: Option<NumArg>,
        #[starlark(require = named)] step: Option<NumArg>,
        #[starlark(require = named)] unit: Option<&'v str>,
        #[starlark(require = named)] x_label: Option<&'v str>,
        #[starlark(require = named)] y_label: Option<&'v str>,
        #[starlark(require = named)] z_label: Option<&'v str>,
        #[starlark(require = named)] box3d: Option<bool>,
        #[starlark(require = named)] xy_plane3d: Option<bool>,
        #[starlark(require = named)] camera: Option<Value<'v>>,
        #[starlark(require = named)] bg: Option<&ColorVal>,
        #[starlark(require = named)] state: Option<Value<'v>>,
        #[starlark(require = named)] __compiled_render: Option<Value<'v>>,
        #[starlark(require = named)] __shared_keys: Option<Value<'v>>,
        #[starlark(require = named)] __state_drivers: Option<Value<'v>>,
        #[starlark(require = named)] __uses_telemetry: Option<bool>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_scene_view(
            this,
            ViewCallParams {
                title,
                x: x.map(|a| a.0),
                y: y.map(|a| a.0),
                z: z.map(|a| a.0),
                r: r.map(|n| n.0),
                axes,
                grid: grid.map(|g| g.0),
                x_step: x_step.map(|n| n.0),
                step: step.map(|n| n.0),
                unit,
                x_label,
                y_label,
                z_label,
                box3d,
                xy_plane3d,
                camera,
                bg: bg.map(|c| c.0),
                state,
                compiled_render: __compiled_render,
                shared_keys: __shared_keys,
                state_drivers: __state_drivers,
                uses_telemetry: __uses_telemetry.unwrap_or(false),
            },
            eval,
        )
    }

    /// Phase 3 外生输入声明：`sc.input(init, min=..., max=..., step=..., ui=slider(...)/toggle(...)/choice(...), play=..., period=..., speed=..., loop=...)`。
    /// 单一真相源：定义域 `min/max/step` 归 `sc.input`，外置控件展示由 `ui=...` 显式声明（无 `ui=` 必隐藏）。
    #[allow(clippy::too_many_arguments)]
    fn input<'v>(
        this: &EntityRef,
        init: Value<'v>,
        #[starlark(require = named)] min: Option<NumArg>,
        #[starlark(require = named)] max: Option<NumArg>,
        #[starlark(require = named)] step: Option<NumArg>,
        #[starlark(require = named)] ui: Option<Value<'v>>,
        #[starlark(require = named)] play: Option<bool>,
        #[starlark(require = named)] period: Option<NumArg>,
        #[starlark(require = named)] speed: Option<NumArg>,
        #[starlark(require = named)] r#loop: Option<&str>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<tutorlang_starlark::SymInputVal> {
        if let (Some(lo), Some(hi)) = (min, max)
            && (!lo.0.is_finite() || !hi.0.is_finite() || lo.0 >= hi.0)
        {
            anyhow::bail!(
                "sc.input(...) 要求有限数值且 min < max，收到 min={}, max={}",
                lo.0,
                hi.0
            );
        }
        if let Some(st) = step
            && (!st.0.is_finite() || st.0 <= 0.0)
        {
            anyhow::bail!("sc.input(..., step=...) 必须为正有限数，收到 {}", st.0);
        }
        if let Some(per) = period
            && (!per.0.is_finite() || per.0 <= 0.0)
        {
            anyhow::bail!("sc.input(..., period=...) 必须为正有限数，收到 {}", per.0);
        }
        if let Some(sp) = speed
            && (!sp.0.is_finite() || sp.0 <= 0.0)
        {
            anyhow::bail!("sc.input(..., speed=...) 必须为正有限数，收到 {}", sp.0);
        }
        let mut eff_label: Option<String> = None;
        if let Some(ui_val) = ui
            && !ui_val.is_none()
        {
            let ctrl = ui_val.downcast_ref::<UiControlVal>().ok_or_else(|| {
                anyhow::anyhow!(
                    "sc.input(..., ui=...) 须传入 slider(...)/toggle(...)/choice(...)，收到 {}",
                    ui_val.get_type()
                )
            })?;
            match &ctrl.0 {
                UiControlSpec::Slider { label, .. } => {
                    if init.unpack_bool().is_some()
                        || starlark_to_json(init)?
                            .as_f64()
                            .is_none_or(|v| !v.is_finite())
                    {
                        anyhow::bail!(
                            "sc.input(..., ui=slider(...)) 的初值必须为有限数值，收到 {}",
                            init.get_type()
                        );
                    }
                    if min.is_none() || max.is_none() {
                        anyhow::bail!(
                            "sc.input(..., ui=slider(...)) 必须在 sc.input 上提供 min 和 max"
                        );
                    }
                    eff_label = label.clone();
                }
                UiControlSpec::Toggle { label } => {
                    if init.unpack_bool().is_none() {
                        anyhow::bail!(
                            "sc.input(..., ui=toggle(...)) 的初值必须为布尔值 True/False，收到 {}",
                            init.get_type()
                        );
                    }
                    eff_label = label.clone();
                }
                UiControlSpec::Choice { label, .. } => {
                    eff_label = label.clone();
                }
            }
        }
        let _ = (play, period, speed, r#loop);
        crate::plan_dsl::emit_plan_input(this, init, min, max, step, eff_label.as_deref(), eval)
    }

    /// Phase 3 内生自由度状态声明：`sc.state(domain.*, **channels)`（纯数据，零演化逻辑）。
    fn state<'v>(
        this: &EntityRef,
        args: &starlark::eval::Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<crate::plan_dsl::PlanStateVal> {
        let heap = eval.heap();
        let mut pos = args.positions(heap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let first = pos.next().ok_or_else(|| {
            anyhow::anyhow!("sc.state(domain.*, **channels) 必须传入 domain.scalar/grid/points/bodies/graph 作为第 1 个参数")
        })?;
        if pos.next().is_some() {
            anyhow::bail!("sc.state(domain.*, **channels) 只接受 1 个位置参数（domain）");
        }
        let dom = first.downcast_ref::<crate::plan_dsl::DomainSpecVal>().ok_or_else(|| {
            anyhow::anyhow!(
                "sc.state 第 1 个参数须为 domain.scalar/grid/points/bodies/graph，收到 {}（外生输入请改用 sc.input）",
                first.get_type()
            )
        })?;
        let named = args.names_map().map_err(|e| anyhow::anyhow!("{e}"))?;
        let channels: Vec<(String, Value<'v>)> = named
            .into_iter()
            .map(|(k, v)| (k.as_str().to_owned(), v))
            .collect();
        crate::plan_dsl::emit_plan_state(this, dom, channels, eval)
    }

    /// Phase 3 唯一推进计划原子安装入口：`sc.evolve(plan_or_rule, dt=1/60)`。
    fn evolve<'v>(
        this: &EntityRef,
        plan_or_rule: Value<'v>,
        #[starlark(require = named)] dt: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::none::NoneType> {
        crate::plan_dsl::emit_plan_evolve(this, plan_or_rule, dt, eval)?;
        Ok(starlark::values::none::NoneType)
    }
}

#[starlark_module]
pub fn md_methods(methods: &mut MethodsBuilder) {
    fn say<'v>(this: &MdHandle, eval: &mut Evaluator<'v, '_, '_>) -> anyhow::Result<Value<'v>> {
        emit_md_say(this, eval)
    }

    fn span<'v>(this: &MdHandle, name: &str) -> anyhow::Result<PartRef> {
        if let Some((_, owner_id)) = this
            .span_owners
            .iter()
            .find(|(n, _)| n == name || n.split_once(':').is_some_and(|(k, _)| k == name))
        {
            return Ok(PartRef {
                target_id: owner_id.clone(),
                part: name.to_owned(),
            });
        }
        anyhow::bail!("在 md 块中找不到 key=\"{name}\" 的 span 标记")
    }

    fn at<'v>(this: &MdHandle, _keyword: &str, _action: Value<'v>) -> anyhow::Result<Value<'v>> {
        let _ = this;
        anyhow::bail!(
            "静默 `md(...)` 不能直接调用 `.at(...)`，请先调用 `.say()`，例如 `md(\"...\").say().at(\"关键词\", [...])`"
        )
    }
}

#[starlark_module]
pub fn say_methods(methods: &mut MethodsBuilder) {
    fn at<'v>(
        this: &SayHandle,
        keyword: &str,
        action: Value<'v>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_say_at_keyword(this, keyword, action, eval)
    }

    fn span<'v>(this: &SayHandle, name: &str) -> anyhow::Result<PartRef> {
        if let Some((_, owner_id)) = this
            .span_owners
            .iter()
            .find(|(n, _)| n == name || n.split_once(':').is_some_and(|(k, _)| k == name))
        {
            return Ok(PartRef {
                target_id: owner_id.clone(),
                part: name.to_owned(),
            });
        }
        anyhow::bail!("在 md 块中找不到 key=\"{name}\" 的 span 标记")
    }
}

#[starlark_module]
fn register_doc_module(builder: &mut GlobalsBuilder) {
    /// 统一 Markdown 文档块：`md(content)` 默认静默，链式 `.say()` 进入播讲时间轴，`.at(keyword, action)` 同步动效。
    fn md<'v>(content: &str, eval: &mut Evaluator<'v, '_, '_>) -> anyhow::Result<Value<'v>> {
        emit_md(content, eval)
    }

    /// 独立思考题块：`think(question, answer)`，answer 支持 Markdown 与 `$$...$$` 公式。
    fn think<'v>(
        question: &str,
        answer: &str,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_think(question, answer, eval)
    }
}

#[starlark_module]
fn register_dsl_module(builder: &mut GlobalsBuilder) {
    /// 在正文或公式中生成带同色语义染色与可选锚点 `key`、可选口播替身 `say` 的片段，兼容 `eq.span(key)` 与 `link(...)`。
    fn span(
        text: &str,
        color: Option<&ColorVal>,
        #[starlark(require = named)] key: Option<&str>,
        #[starlark(require = named)] say: Option<&str>,
    ) -> anyhow::Result<String> {
        let hex = color.map(|c| c.to_hex_string());
        let key_clean = key.map(str::trim).filter(|k| !k.is_empty());
        let tag = match (key_clean, hex) {
            (Some(k), Some(h)) => format!("{k}:{h}"),
            (None, Some(h)) => h,
            (Some(k), None) => k.to_owned(),
            (None, None) => String::new(),
        };
        let inner = if tag.is_empty() {
            text.to_owned()
        } else {
            format!("\\span{{{tag}}}{{{text}}}")
        };
        match say {
            Some(sp) => Ok(format!("[{inner}|{sp}]")),
            None => Ok(inner),
        }
    }

    fn scene<'v>(
        #[starlark(require = named)] title: Option<&str>,
        #[starlark(require = named)] frameless: Option<bool>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_scene(title, frameless, eval)
    }

    fn write<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue("write", args, kw, eval)
    }

    fn show<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue("show", args, kw, eval)
    }

    fn hide<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue("hide", args, kw, eval)
    }

    fn spotlight<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] duration: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        emit_animation_cue("spotlight", args, kw, eval)
    }

    fn highlight<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] duration: Option<NumArg>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        if let Some(c) = color {
            kw.push(("color".to_owned(), JsonValue::String(c.to_hex_string())));
        }
        emit_animation_cue("highlight", args, kw, eval)
    }

    fn enclose<'v>(
        #[starlark(args)] targets: UnpackTuple<BroadcastTargetArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] duration: Option<NumArg>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let args = targets.items.into_iter().flat_map(|t| t.0).collect();
        let mut kw = Vec::new();
        if let Some(l) = label {
            kw.push(("label".to_owned(), JsonValue::String(l.to_owned())));
        }
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        if let Some(c) = color {
            kw.push(("color".to_owned(), JsonValue::String(c.to_hex_string())));
        }
        emit_animation_cue("enclose", args, kw, eval)
    }

    fn link<'v>(
        from: Value<'v>,
        to: Value<'v>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] duration: Option<NumArg>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let from_arg = <TargetArg as starlark::values::UnpackValue<'v>>::unpack_value_impl(from)?
            .ok_or_else(|| {
            anyhow::anyhow!("link 第 1 参数必须是实体、Span、单屏句柄或单视图几何引用")
        })?;
        let to_arg = <TargetArg as starlark::values::UnpackValue<'v>>::unpack_value_impl(to)?
            .ok_or_else(|| {
                anyhow::anyhow!("link 第 2 参数必须是实体、Span、单屏句柄或单视图几何引用")
            })?;
        let mut kw = Vec::new();
        if let Some(l) = label {
            kw.push(("label".to_owned(), JsonValue::String(l.to_owned())));
        }
        if let Some(d) = duration {
            kw.push(("duration".to_owned(), json!(d.0)));
        }
        if let Some(c) = color {
            kw.push(("color".to_owned(), JsonValue::String(c.to_hex_string())));
        }
        emit_animation_cue("link", vec![from_arg.0, to_arg.0], kw, eval)
    }

    fn wait<'v>(duration: NumArg, eval: &mut Evaluator<'v, '_, '_>) -> anyhow::Result<Value<'v>> {
        emit_step_command("wait", vec![json!(duration.0)], Vec::new(), eval)
    }

    fn predict_drag<'v>(
        target: TargetArg,
        #[starlark(require = named)] prompt: &str,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_step_command(
            "predict_drag",
            vec![target.0],
            vec![("prompt".to_owned(), JsonValue::String(prompt.to_owned()))],
            eval,
        )
    }

    fn predict_choice<'v>(
        #[starlark(require = named)] prompt: &str,
        #[starlark(require = named)] options: Value<'v>,
        #[starlark(require = named)] answer: Value<'v>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let opts_json = starlark_to_json(options)?;
        if !opts_json.is_array() {
            anyhow::bail!("`predict_choice(..., options=...)` 必须是选项列表");
        }
        let ans_json = starlark_to_json(answer)?;
        emit_step_command(
            "predict_choice",
            Vec::new(),
            vec![
                ("prompt".to_owned(), JsonValue::String(prompt.to_owned())),
                ("options".to_owned(), opts_json),
                ("answer".to_owned(), ans_json),
            ],
            eval,
        )
    }

    fn predict_input<'v>(
        #[starlark(require = named)] prompt: &str,
        #[starlark(require = named)] answer: &str,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        emit_step_command(
            "predict_input",
            Vec::new(),
            vec![
                ("prompt".to_owned(), JsonValue::String(prompt.to_owned())),
                ("answer".to_owned(), JsonValue::String(answer.to_owned())),
            ],
            eval,
        )
    }

    fn wavelength<'v>(nm: NumArg, heap: starlark::values::Heap<'v>) -> anyhow::Result<Value<'v>> {
        Ok(heap.alloc(ColorVal::from_wavelength_nm(nm.0)))
    }

    fn rgb<'v>(
        r: NumArg,
        g: NumArg,
        b: NumArg,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let clamp_u8 = |v: f64| v.round().clamp(0.0, 255.0) as u8;
        Ok(heap.alloc(ColorVal::from_rgb_u8(
            clamp_u8(r.0),
            clamp_u8(g.0),
            clamp_u8(b.0),
        )))
    }

    fn mix<'v>(
        c1: &ColorVal,
        c2: &ColorVal,
        t: NumArg,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let u = t.0.clamp(0.0, 1.0);
        let a = c1.0;
        let b = c2.0;
        Ok(heap.alloc(ColorVal(tutorlang_ir::SceneColor {
            r: a.r + (b.r - a.r) * u,
            g: a.g + (b.g - a.g) * u,
            b: a.b + (b.b - a.b) * u,
            a: a.a + (b.a - a.a) * u,
        })))
    }

    /// 显式滑块展示：`slider(label=..., unit=...)`，定义域 `min/max/step` 统一声明在 `sc.input(...)` 上。
    fn slider<'v>(
        label: Option<&str>,
        #[starlark(require = named)] unit: Option<&str>,
    ) -> anyhow::Result<UiControlVal> {
        Ok(UiControlVal(UiControlSpec::Slider {
            label: label.filter(|s| !s.is_empty()).map(str::to_owned),
            unit: unit.unwrap_or("").to_owned(),
        }))
    }

    /// 显式开关控件：`toggle(label=...)`，搭配 `sc.input(True/False, ui=toggle(...))` 使用。
    fn toggle<'v>(label: Option<&str>) -> anyhow::Result<UiControlVal> {
        Ok(UiControlVal(UiControlSpec::Toggle {
            label: label.filter(|s| !s.is_empty()).map(str::to_owned),
        }))
    }

    /// 显式选项组控件：`choice(options, label=...)`，搭配 `sc.input(init, ui=choice(...))` 使用。
    fn choice<'v>(
        options: Value<'v>,
        #[starlark(require = named)] label: Option<&str>,
    ) -> anyhow::Result<UiControlVal> {
        let opts_json = starlark_to_json(options)?;
        let arr = opts_json
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("choice(options, ...) 第 1 个参数必须为非空列表"))?;
        let mut parsed = Vec::with_capacity(arr.len());
        for opt in arr {
            if let Some(pair) = opt.as_array()
                && pair.len() >= 2
            {
                let text = pair[1]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| pair[1].to_string());
                parsed.push((pair[0].clone(), text));
            } else {
                let text = opt
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| opt.to_string());
                parsed.push((opt.clone(), text));
            }
        }
        if parsed.is_empty() {
            anyhow::bail!("choice(options, ...) 至少需要 1 个选项");
        }
        Ok(UiControlVal(UiControlSpec::Choice {
            options: parsed,
            label: label.filter(|s| !s.is_empty()).map(str::to_owned),
        }))
    }

    /// 内部编译器入口：绑定跨视图纯几何广播引用 `GeomId -> Vec<PartRef>`（D4）。
    fn __geom_ref<'v>(
        geom_id: &str,
        #[starlark(args)] parts: UnpackTuple<&PartRef>,
    ) -> anyhow::Result<GeomTargetRef> {
        Ok(GeomTargetRef {
            geom_id: geom_id.to_owned(),
            targets: parts.items.into_iter().cloned().collect(),
        })
    }
}

/// 构建完整 TutorLang 全局环境（标准 Starlark 扩展 + 数学超集 + 100% 强类型教学 DSL、纯几何值构造器、Dragology 与纯数学几何标准库）。
pub fn dsl_globals() -> Globals {
    tutorlang_starlark::base_globals_builder()
        .with(register_doc_module)
        .with(register_dsl_module)
        .with(crate::dragology::register_d2_globals)
        .with(crate::scene_typed::register_geom_constructors)
        .with(crate::field_dsl::register_field_globals)
        .with(crate::particle_dsl::register_particle_globals)
        .with(crate::body_dsl::register_body_globals)
        .with(crate::graph_dsl::register_graph_globals)
        .with(crate::plan_dsl::register_plan_globals)
        .with(crate::geom_builtins::register_geom_globals)
        .with(crate::style_types::register_style_globals)
        .build()
}
