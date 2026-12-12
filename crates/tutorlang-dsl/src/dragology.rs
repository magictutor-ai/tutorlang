use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use allocative::Allocative;
use serde_json::Value as JsonValue;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::eval::Arguments;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use starlark::{methods_static, starlark_module, starlark_simple_value};
use tutorlang_ir::{
    DragSpec, ModelState, NodeGeom, SceneColor, SceneNode, SceneTree, VaryConstraint, VaryParam,
};
use tutorlang_starlark::FrozenRenderHandle;

use crate::values::{json_to_starlark, starlark_to_json, unpack_args_json};

/// Starlark 中 `between(...)` / `closest(...)` / `vary(...)` 返回的拖拽声明值对象。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DragSpecVal {
    #[allocative(skip)]
    pub spec: DragSpec,
}

impl fmt::Display for DragSpecVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<DragSpec>")
    }
}

starlark_simple_value!(DragSpecVal);
methods_static!(DRAG_SPEC_METHODS = drag_spec_methods);

#[starlark_value(type = "tutor_drag_spec")]
impl<'v> StarlarkValue<'v> for DragSpecVal {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(DRAG_SPEC_METHODS.methods())
    }
}

fn value_to_drag_spec<'v>(val: Value<'v>) -> anyhow::Result<DragSpec> {
    if let Some(ds) = val.downcast_ref::<DragSpecVal>() {
        return Ok(ds.spec.clone());
    }
    let state = starlark_dict_to_model_state(val)?;
    Ok(DragSpec::fixed(state))
}

fn fill_vary_base_state(spec: &mut DragSpec, state: &ModelState) {
    match spec {
        DragSpec::Vary { base_state, .. } => {
            if base_state.is_empty() {
                *base_state = state.clone();
            }
        }
        DragSpec::Between { specs, .. } | DragSpec::Closest { specs, .. } => {
            for s in specs {
                fill_vary_base_state(s, state);
            }
        }
        DragSpec::WithFloating { inner, .. }
        | DragSpec::WithSnapRadius { inner, .. }
        | DragSpec::WithDropTransition { inner, .. }
        | DragSpec::WithBranchTransition { inner, .. }
        | DragSpec::OnDrop { inner, .. }
        | DragSpec::During { inner, .. }
        | DragSpec::WithChaining { inner, .. }
        | DragSpec::ChangeGap { inner, .. }
        | DragSpec::WhenPointer { inner, .. } => fill_vary_base_state(inner, state),
        DragSpec::WhenFar {
            foreground,
            background,
            ..
        } => {
            fill_vary_base_state(foreground, state);
            fill_vary_base_state(background, state);
        }
        DragSpec::Fixed { .. }
        | DragSpec::DropTarget { .. }
        | DragSpec::SwitchToStateAndFollow { .. } => {}
    }
}

fn duration_sec_to_ms(val: Option<f64>) -> Option<f64> {
    val.map(|sec| if sec > 20.0 { sec } else { sec * 1000.0 })
}

#[starlark_module]
fn drag_spec_methods(methods: &mut MethodsBuilder) {
    fn floating<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (_pos, kw) = unpack_args_json(args, heap)?;
        let ghost_opacity = kw.iter().find(|(k, _)| k == "ghost").and_then(|(_, v)| {
            if v.as_bool() == Some(true) {
                Some(0.45)
            } else {
                v.as_f64()
            }
        });
        let tether_max = kw_f64(&kw, "tether");
        let while_missing = kw_bool(&kw, "while_missing").unwrap_or(false);
        Ok(heap.alloc(DragSpecVal {
            spec: base.with_floating_opts(ghost_opacity, tether_max, while_missing),
        }))
    }

    fn snap_radius<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, kw) = unpack_args_json(args, heap)?;
        let radius = pos
            .first()
            .and_then(|v| v.as_f64())
            .or_else(|| kw_f64(&kw, "radius"))
            .ok_or_else(|| anyhow::anyhow!("snap_radius(radius) 需要数值半径"))?;
        let transition_ms = duration_sec_to_ms(kw_f64(&kw, "transition"));
        let chain = kw_bool(&kw, "chain").unwrap_or(false);
        Ok(heap.alloc(DragSpecVal {
            spec: base.with_snap_radius(radius, transition_ms, chain),
        }))
    }

    fn drop_transition<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, kw) = unpack_args_json(args, heap)?;
        let dur = pos
            .first()
            .and_then(|v| v.as_f64())
            .or_else(|| kw_f64(&kw, "duration"))
            .unwrap_or(0.2);
        let ms = duration_sec_to_ms(Some(dur)).unwrap_or(200.0);
        Ok(heap.alloc(DragSpecVal {
            spec: base.with_drop_transition(ms),
        }))
    }

    fn branch_transition<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, kw) = unpack_args_json(args, heap)?;
        let dur = pos
            .first()
            .and_then(|v| v.as_f64())
            .or_else(|| kw_f64(&kw, "duration"))
            .unwrap_or(0.15);
        let ms = duration_sec_to_ms(Some(dur)).unwrap_or(150.0);
        Ok(heap.alloc(DragSpecVal {
            spec: base.with_branch_transition(ms),
        }))
    }

    fn on_drop<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, kw) = unpack_args_json(args, heap)?;
        let st = pos
            .first()
            .and_then(|v| v.as_object().cloned())
            .ok_or_else(|| anyhow::anyhow!("on_drop(state) 需要传入状态字典"))?;
        let merge = kw_bool(&kw, "merge").unwrap_or(false);
        Ok(heap.alloc(DragSpecVal {
            spec: base.on_drop(st, merge),
        }))
    }

    fn during<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, _kw) = unpack_args_json(args, heap)?;
        let patch = pos
            .first()
            .and_then(|v| v.as_object().cloned())
            .ok_or_else(|| anyhow::anyhow!("during(patch) 需要传入状态补丁字典"))?;
        Ok(heap.alloc(DragSpecVal {
            spec: base.during(patch),
        }))
    }

    fn when_far<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let pos_vals: Vec<Value<'v>> = args
            .positions(heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .collect();
        let bg_val = pos_vals.first().copied().ok_or_else(|| {
            anyhow::anyhow!("when_far(background, gap=...) 需要传入背景状态或 DragSpec")
        })?;
        let background = value_to_drag_spec(bg_val)?;
        let mut gap = 1.5_f64;
        let mut gap_in: Option<f64> = None;
        let mut gap_out: Option<f64> = None;
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            if let Ok(jv) = starlark_to_json(v)
                && let Some(num) = jv.as_f64()
            {
                match k.as_str() {
                    "gap" => gap = num,
                    "gap_in" => gap_in = Some(num),
                    "gap_out" => gap_out = Some(num),
                    _ => {}
                }
            }
        }
        let gi = gap_in.unwrap_or(gap);
        let go = gap_out.unwrap_or(gap);
        if gi > go {
            anyhow::bail!("when_far: gap_in ({gi}) 必须 <= gap_out ({go})");
        }
        Ok(heap.alloc(DragSpecVal {
            spec: base.when_far(background, gi, go),
        }))
    }

    fn chaining<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (_pos, kw) = unpack_args_json(args, heap)?;
        let dragged_id = kw_str(&kw, "dragged_id").map(str::to_owned);
        let transition_ms = duration_sec_to_ms(kw_f64(&kw, "transition"));
        Ok(heap.alloc(DragSpecVal {
            spec: base.with_chaining(dragged_id, transition_ms),
        }))
    }

    fn change_gap<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (pos, kw) = unpack_args_json(args, heap)?;
        let scale = kw_f64(&kw, "scale")
            .or_else(|| pos.first().and_then(|v| v.as_f64()))
            .unwrap_or(1.0);
        let offset = kw_f64(&kw, "offset")
            .or_else(|| pos.get(1).and_then(|v| v.as_f64()))
            .unwrap_or(0.0);
        Ok(heap.alloc(DragSpecVal {
            spec: base.change_gap(scale, offset),
        }))
    }

    fn when_pointer<'v>(
        this: Value<'v>,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let base = this
            .downcast_ref::<DragSpecVal>()
            .ok_or_else(|| anyhow::anyhow!("期望 DragSpec"))?
            .spec
            .clone();
        let (_pos, kw) = unpack_args_json(args, heap)?;
        let min_x = kw_f64(&kw, "min_x");
        let max_x = kw_f64(&kw, "max_x");
        let min_y = kw_f64(&kw, "min_y");
        let max_y = kw_f64(&kw, "max_y");
        Ok(heap.alloc(DragSpecVal {
            spec: base.when_pointer(min_x, max_x, min_y, max_y),
        }))
    }
}

static NEXT_GEOM_UID: AtomicU64 = AtomicU64::new(1);

/// 纯几何值维度约束（供 `v.draw(...)` 显式校验 2D/3D 维度不匹配报错）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Allocative)]
pub enum GeomDim {
    /// 2D 与 3D 视图通用（`point` / `segment` / `vector` / `polyline` / `polygon` / `curve` / `circle` / `rect` / `arc` / `line` / `ray` / `angle` / `text` / `tex` / 空 `group`）
    Any,
    /// 仅 2D 视图可用（`plot` / `polar_curve` / `fill_between` / `implicit` / `inequality`）
    Only2D,
    /// 仅 3D 视图可用（`sphere` / `box` / `cylinder` / `cone` / `plane` / `mesh` / `surface`）
    Only3D,
}

impl GeomDim {
    pub fn combine(self, other: Self) -> anyhow::Result<Self> {
        match (self, other) {
            (Self::Any, x) | (x, Self::Any) => Ok(x),
            (Self::Only2D, Self::Only2D) => Ok(Self::Only2D),
            (Self::Only3D, Self::Only3D) => Ok(Self::Only3D),
            (Self::Only2D, Self::Only3D) | (Self::Only3D, Self::Only2D) => {
                anyhow::bail!(
                    "group(...) 不能混装纯 2D 图元（plot/polar_curve/implicit）与 3D 几何体（sphere/box/surface）"
                )
            }
        }
    }
}

/// 场景级纯几何值（无副作用、不可变；由顶级构造器 `rect(...)` / `circle(...)` / `group(...)` 创建）。
///
/// - `.on_drag(...)`、`.emerge_from(...)`、`.style(...)` 均克隆并返回新 `GeomVal`；
/// - 经 `v.draw(...)` 投影到视图时按 `(view_id, call_site, list_path, group_path, key)` 分配唯一 `DrawInstanceId`。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct GeomVal {
    /// 唯一 `GeomId`（显式 `__id` / `key`，或单调递增匿名标识 `__geom_<uid>`）
    pub geom_id: String,
    /// 作者或降归层显式提供的逻辑名（用于人类可读 `DrawInstanceId` 与 `__hidden_<id>` 匹配）
    pub explicit_id: Option<String>,
    /// 图元默认前缀（如 `"pt"` / `"rect"` / `"grp"`）
    pub prefix: String,
    pub dim: GeomDim,
    /// 未指定颜色时由 `v.draw(...)` 按绘制顺序套用教学调色板
    pub auto_color: bool,
    /// 若指定了 `Fill.light` 等需依托自动描边色推导的填充，记录原样式参数供 `v.draw` 延迟解析
    #[allocative(skip)]
    pub pending_fill: Option<crate::style_types::FillArg>,
    /// `None` 表示退化空几何（如不存在的交点 `point(at=None)`），`v.draw(...)` 静默跳过
    #[allocative(skip)]
    pub node: Option<SceneNode>,
    /// `group(...)` 的子几何值树（在 `v.draw(...)` 时递归展开并建立 `GeomId -> DrawInstanceId` 索引）
    pub children: Vec<GeomVal>,
}

impl GeomVal {
    pub fn empty(dim: GeomDim) -> Self {
        let uid = NEXT_GEOM_UID.fetch_add(1, Ordering::Relaxed);
        Self {
            geom_id: format!("__geom_empty_{uid}"),
            explicit_id: None,
            prefix: "empty".to_owned(),
            dim,
            auto_color: false,
            pending_fill: None,
            node: None,
            children: Vec::new(),
        }
    }

    pub fn next_anon_id() -> String {
        format!("__geom_{}", NEXT_GEOM_UID.fetch_add(1, Ordering::Relaxed))
    }

    pub fn current_xyz(&self) -> Option<[f64; 3]> {
        let n = self.node.as_ref()?;
        Some([n.transform.x, n.transform.y, n.transform.z])
    }
}

impl fmt::Display for GeomVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Geom {} ({})>", self.prefix, self.geom_id)
    }
}

starlark_simple_value!(GeomVal);
methods_static!(GEOM_VAL_METHODS = geom_val_methods);

#[starlark_value(type = "tutor_geom")]
impl<'v> StarlarkValue<'v> for GeomVal {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(GEOM_VAL_METHODS.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "id" => Some(heap.alloc(self.geom_id.as_str())),
            "x" => self.node.as_ref().map(|n| heap.alloc(n.transform.x)),
            "y" => self.node.as_ref().map(|n| heap.alloc(n.transform.y)),
            "z" => self.node.as_ref().map(|n| heap.alloc(n.transform.z)),
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "x" | "y" | "z" | "id")
    }
}

#[starlark_module]
fn geom_val_methods(methods: &mut MethodsBuilder) {
    /// 纯值不可变克隆并挂载拖拽声明（支持单规格或多 `vary(...)` 合并）。
    fn on_drag<'v>(
        this: &GeomVal,
        #[starlark(args)] specs: starlark::values::tuple::UnpackTuple<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if specs.items.is_empty() {
            // 允许对刚体投影 `bodies(mech).on_drag()` 无参调用，开启鼠标弹簧/运动学直接拖拽
            if let Some(node) = &this.node
                && matches!(node.geom, tutorlang_ir::NodeGeom::BodyProjection { .. })
            {
                let mut cloned = this.clone();
                if let Some(ref mut n) = cloned.node
                    && let tutorlang_ir::NodeGeom::BodyProjection {
                        ref mut draggable, ..
                    } = n.geom
                {
                    *draggable = true;
                }
                return Ok(heap.alloc(cloned));
            }
            anyhow::bail!(
                "'.on_drag(...)' 至少需要传入 1 个拖拽规格（vary / along / between / closest）"
            );
        }
        let merged_spec = if specs.items.len() == 1 {
            specs.items[0]
                .downcast_ref::<DragSpecVal>()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "'.on_drag(...)' 需要传入 between(...)、closest(...)、along(...) 或 vary(...) 返回的对象"
                    )
                })?
                .spec
                .clone()
        } else {
            let mut params = Vec::new();
            let mut constraint = None;
            let mut base_state = serde_json::Map::new();
            for item in &specs.items {
                let drag_val = item.downcast_ref::<DragSpecVal>().ok_or_else(|| {
                    anyhow::anyhow!("'.on_drag(...)' 多参数模式仅支持传入多个 vary(...) 对象")
                })?;
                match &drag_val.spec {
                    DragSpec::Vary {
                        params: ps,
                        constraint: c,
                        base_state: bs,
                    } => {
                        params.extend(ps.iter().cloned());
                        if c.is_some() {
                            constraint = c.clone();
                        }
                        for (k, v) in bs {
                            base_state.insert(k.clone(), v.clone());
                        }
                    }
                    _ => anyhow::bail!("'.on_drag(...)' 多参数合并仅支持 vary(...) 规格"),
                }
            }
            DragSpec::Vary {
                params,
                constraint,
                base_state,
            }
        };
        let mut next = this.clone();
        if let Some(ref mut node) = next.node {
            node.drag = Some(merged_spec);
        }
        Ok(heap.alloc(next))
    }

    /// 纯值不可变克隆并声明展开来源（接受 `GeomVal`、`DrawHandle` 或 id 字符串）。
    fn emerge_from<'v>(
        this: &GeomVal,
        source: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let src_id = if let Some(g) = source.downcast_ref::<GeomVal>() {
            Some(g.geom_id.clone())
        } else if let Some(h) = source.downcast_ref::<DrawHandle>() {
            h.primary_id().map(str::to_owned)
        } else {
            source.unpack_str().map(str::to_owned)
        }
        .ok_or_else(|| {
            anyhow::anyhow!("'.emerge_from(src)' 需要传入源几何值、DrawHandle 或 id 字符串")
        })?;
        let mut next = this.clone();
        if let Some(ref mut node) = next.node {
            node.emerge_from = Some(src_id);
        }
        Ok(heap.alloc(next))
    }

    /// 纯值不可变克隆并覆写样式字段（`color` / `stroke` / `fill` / `opacity` / `label` / `weight` / `line_style` / `size` / `point_style`）。
    #[allow(clippy::too_many_arguments)]
    fn style<'v>(
        this: &GeomVal,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] size: Option<&crate::style_types::SizeVal>,
        #[starlark(require = named)] point_style: Option<&crate::style_types::PointStyleVal>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let mut next = this.clone();
        if let Some(iid) = __id {
            next.explicit_id = Some(iid.to_owned());
            next.geom_id = iid.to_owned();
        } else {
            next.explicit_id = None;
            next.geom_id = GeomVal::next_anon_id();
        }
        if let Some(ref mut node) = next.node {
            let is_3d_geom = matches!(
                node.geom,
                NodeGeom::Plane { .. }
                    | NodeGeom::Sphere { .. }
                    | NodeGeom::Cylinder { .. }
                    | NodeGeom::Cone { .. }
                    | NodeGeom::Box3D { .. }
                    | NodeGeom::Surface { .. }
                    | NodeGeom::Mesh { .. }
            );
            if let Some(c) = stroke.or(color) {
                node.stroke = Some(c.0);
                next.auto_color = false;
            }
            if let Some(f) = fill {
                next.auto_color = false;
                next.pending_fill = None;
                node.fill = f.resolve(node.stroke, is_3d_geom);
            } else if let Some(c) = color {
                node.fill = Some(c.0);
            }
            if let Some(op) = opacity {
                node.opacity = op.0.clamp(0.0, 1.0);
            }
            if let Some(lbl) = label {
                node.label = Some(lbl.to_owned());
            }
            if let Some(w) = weight {
                let sw = w.0.as_px(2.4);
                match &mut node.geom {
                    NodeGeom::Rect { stroke_width, .. }
                    | NodeGeom::Polygon { stroke_width, .. }
                    | NodeGeom::Polyline { stroke_width, .. }
                    | NodeGeom::Circle { stroke_width, .. }
                    | NodeGeom::Arc { stroke_width, .. }
                    | NodeGeom::Mesh { stroke_width, .. } => *stroke_width = sw,
                    NodeGeom::Segment { width, .. }
                    | NodeGeom::Line { width, .. }
                    | NodeGeom::Ray { width, .. } => *width = sw,
                    _ => {}
                }
            }
            if let Some(ls) = line_style {
                match &mut node.geom {
                    NodeGeom::Rect { line_style, .. }
                    | NodeGeom::Polygon { line_style, .. }
                    | NodeGeom::Polyline { line_style, .. }
                    | NodeGeom::Circle { line_style, .. }
                    | NodeGeom::Segment { line_style, .. }
                    | NodeGeom::Line { line_style, .. }
                    | NodeGeom::Ray { line_style, .. } => *line_style = ls.0,
                    _ => {}
                }
            }
            if let Some(sz) = size {
                match &mut node.geom {
                    NodeGeom::Point { radius, .. } => *radius = sz.0.point_radius(),
                    NodeGeom::Text { font_size, .. } => *font_size = sz.0.font_px(14.0),
                    NodeGeom::TexGroup { font_size, .. } => *font_size = sz.0.font_px(16.0),
                    _ => {}
                }
            }
            if let Some(ps) = point_style
                && let NodeGeom::Point { point_style: p, .. } = &mut node.geom
            {
                *p = ps.0;
            }
        }
        Ok(heap.alloc(next))
    }
}

/// `v.draw(...)` 返回的单屏绘制实例句柄（携带 `view_id` 与该次调用产生的全部 `DrawInstanceId`）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DrawHandle {
    pub view_id: String,
    pub instance_ids: Vec<String>,
    pub primary_path: Vec<usize>,
    #[allocative(skip)]
    pub nodes: Arc<Mutex<Vec<SceneNode>>>,
}

impl DrawHandle {
    pub fn primary_id(&self) -> Option<&str> {
        self.instance_ids.first().map(String::as_str)
    }

    pub fn current_xyz(&self) -> Option<[f64; 3]> {
        let nodes = self.nodes.lock().ok()?;
        let node = node_by_path(&nodes, &self.primary_path)?;
        Some([node.transform.x, node.transform.y, node.transform.z])
    }
}

impl fmt::Display for DrawHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<DrawHandle {} {:?}>", self.view_id, self.instance_ids)
    }
}

starlark_simple_value!(DrawHandle);

#[starlark_value(type = "tutor_draw_handle")]
impl<'v> StarlarkValue<'v> for DrawHandle {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "id" => self.primary_id().map(|s| heap.alloc(s)),
            "ids" => Some(heap.alloc(self.instance_ids.clone())),
            "view_id" => Some(heap.alloc(self.view_id.as_str())),
            "x" | "y" | "z" => {
                let xyz = self.current_xyz()?;
                let v = match attribute {
                    "x" => xyz[0],
                    "y" => xyz[1],
                    _ => xyz[2],
                };
                Some(heap.alloc(v))
            }
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "id" | "ids" | "view_id" | "x" | "y" | "z")
    }
}

/// 可写状态通道引用 `StateRef(state_id, channel, entity, component)`（D4：供 `vary(ckt.q)` / `along(...)` 反写状态）。
#[derive(Clone, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct StateRefVal {
    pub state_id: String,
    pub channel: String,
    pub entity: Option<String>,
    pub component: Option<String>,
}

impl StateRefVal {
    pub fn new(
        state_id: impl Into<String>,
        channel: impl Into<String>,
        entity: Option<String>,
        component: Option<String>,
    ) -> Self {
        Self {
            state_id: state_id.into(),
            channel: channel.into(),
            entity,
            component,
        }
    }

    /// 序列化为 Dragology `VaryParam.key` 规范路径。
    pub fn state_key(&self) -> String {
        let mut out = String::new();
        if !self.state_id.is_empty() {
            out.push_str(&self.state_id);
            out.push('.');
        }
        out.push_str(&self.channel);
        if let Some(ref e) = self.entity {
            out.push('.');
            out.push_str(e);
        }
        if let Some(ref c) = self.component {
            out.push('.');
            out.push_str(c);
        }
        out
    }
}

impl fmt::Display for StateRefVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<StateRef {}>", self.state_key())
    }
}

starlark_simple_value!(StateRefVal);

#[starlark_value(type = "tutor_state_ref")]
impl<'v> StarlarkValue<'v> for StateRefVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "state_id" => Some(heap.alloc(self.state_id.as_str())),
            "channel" => Some(heap.alloc(self.channel.as_str())),
            "key" => Some(heap.alloc(self.state_key())),
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "state_id" | "channel" | "key")
    }
}

fn node_by_path<'a>(nodes: &'a [SceneNode], path: &[usize]) -> Option<&'a SceneNode> {
    let (&first, rest) = path.split_first()?;
    let mut cur = nodes.get(first)?;
    for &idx in rest {
        match &cur.geom {
            NodeGeom::Group { children } => cur = children.get(idx)?,
            _ => return None,
        }
    }
    Some(cur)
}

/// D2 语句级按依赖状态键缓存条目（依赖值未变时直接复放，跳过 Starlark 重算与曲线采样）。
#[derive(Clone, Debug)]
pub struct DepCacheEntry {
    pub dep_values: Vec<Option<JsonValue>>,
    pub nodes: Vec<SceneNode>,
    pub geom_instances: Vec<(String, String)>,
}

/// 3D 体素级细粒度缓存项（供 Batch 3 `volume(...)` 投影零拷贝复用）。
#[derive(Clone, Debug)]
pub struct CachedVolume3D {
    pub fn_dep_values: Vec<Option<JsonValue>>,
    pub bounds: [f64; 6],
    pub steps: (usize, usize, usize),
    pub explicit_range: Option<(f64, f64)>,
    pub cmap: String,
    pub vol: tutorlang_ir::VolumeField3D,
}

std::thread_local! {
    static ACTIVE_VOL_CACHE: std::cell::RefCell<Option<Arc<Mutex<HashMap<String, CachedVolume3D>>>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn current_vol_cache() -> Option<Arc<Mutex<HashMap<String, CachedVolume3D>>>> {
    ACTIVE_VOL_CACHE.with(|c| c.borrow().clone())
}

struct VolCacheGuard(Option<Arc<Mutex<HashMap<String, CachedVolume3D>>>>);

impl VolCacheGuard {
    fn enter(cache: Arc<Mutex<HashMap<String, CachedVolume3D>>>) -> Self {
        let prev = ACTIVE_VOL_CACHE.with(|c| c.borrow_mut().replace(cache));
        Self(prev)
    }
}

impl Drop for VolCacheGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        ACTIVE_VOL_CACHE.with(|c| *c.borrow_mut() = prev);
    }
}

/// 传入 `render(v, s)` 的纯函数构建视口（唯一绘制动词 `v.draw(...)`，产出 `SceneTree` 与 `GeomId -> DrawInstanceId[]` 索引）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ScratchView {
    pub view_id: String,
    #[allocative(skip)]
    pub nodes: Arc<Mutex<Vec<SceneNode>>>,
    #[allocative(skip)]
    pub current_state: ModelState,
    #[allocative(skip)]
    pub view_bounds: tutorlang_ir::ViewBounds,
    #[allocative(skip)]
    pub dep_cache: Arc<Mutex<HashMap<String, DepCacheEntry>>>,
    #[allocative(skip)]
    pub vol_cache: Arc<Mutex<HashMap<String, CachedVolume3D>>>,
    #[allocative(skip)]
    pub pending_cache: Arc<Mutex<Vec<(String, usize, usize, Vec<Option<JsonValue>>)>>>,
    #[allocative(skip)]
    pub seen_ids: Arc<Mutex<HashSet<String>>>,
    #[allocative(skip)]
    pub geom_to_instances: Arc<Mutex<HashMap<String, Vec<String>>>>,
    #[allocative(skip)]
    pub geom_instance_log: Arc<Mutex<Vec<(String, String)>>>,
    #[allocative(skip)]
    pub draw_seq: Arc<Mutex<usize>>,
}

impl fmt::Display for ScratchView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ScratchView {}>", self.view_id)
    }
}

starlark_simple_value!(ScratchView);
methods_static!(SCRATCH_VIEW_METHODS = scratch_view_methods);

#[starlark_value(type = "tutor_scratch_view")]
impl<'v> StarlarkValue<'v> for ScratchView {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(SCRATCH_VIEW_METHODS.methods())
    }
}

impl ScratchView {
    fn materialize_geom(
        &self,
        geom: &GeomVal,
        call_tag: &str,
        list_path: &str,
        parent_id: Option<&str>,
        draw_index: usize,
        seen_ids: &mut HashSet<String>,
        geom_map: &mut HashMap<String, Vec<String>>,
        geom_log: &mut Vec<(String, String)>,
    ) -> anyhow::Result<Option<SceneNode>> {
        let is_view_3d = self.view_bounds.is_3d;
        match (is_view_3d, geom.dim) {
            (false, GeomDim::Only3D) => {
                anyhow::bail!(
                    "v.draw: 2D 视图 `{}` 不能绘制 3D 几何体 `{}`（请改用带 z=(...) 的 3D 视图）",
                    self.view_id,
                    geom.prefix
                );
            }
            (true, GeomDim::Only2D) => {
                anyhow::bail!(
                    "v.draw: 3D 视图 `{}` 不能绘制纯 2D 曲线/隐函数图元 `{}`（请绘制到 2D 视图）",
                    self.view_id,
                    geom.prefix
                );
            }
            _ => {}
        }

        let Some(mut node) = geom.node.clone() else {
            return Ok(None);
        };

        // 计算唯一 DrawInstanceId：包含显式名/key、父 group 路径、调用位点与列表下标，重名时自动追加 #2/#3
        let base_local = match &geom.explicit_id {
            Some(eid) => eid.clone(),
            None => {
                if list_path.is_empty() {
                    format!("{}_{call_tag}_{draw_index}", geom.prefix)
                } else {
                    format!("{}_{call_tag}_{list_path}", geom.prefix)
                }
            }
        };
        let candidate = match parent_id {
            Some(pid) => format!("{pid}__{base_local}"),
            None => base_local,
        };
        let instance_id = if seen_ids.insert(candidate.clone()) {
            candidate
        } else {
            let mut suffix = 2usize;
            loop {
                let next_id = format!("{candidate}#{suffix}");
                if seen_ids.insert(next_id.clone()) {
                    break next_id;
                }
                suffix += 1;
            }
        };
        node.id = instance_id.clone();

        // 记录 GeomId -> DrawInstanceId 映射（同时索引显式逻辑名）
        geom_map
            .entry(geom.geom_id.clone())
            .or_default()
            .push(instance_id.clone());
        geom_log.push((geom.geom_id.clone(), instance_id.clone()));
        if let Some(ref eid) = geom.explicit_id
            && eid != &geom.geom_id
        {
            geom_map
                .entry(eid.clone())
                .or_default()
                .push(instance_id.clone());
            geom_log.push((eid.clone(), instance_id.clone()));
        }

        // 若构造时未显式指定颜色，按视口绘制顺序套用教学调色板
        if geom.auto_color && node.stroke.is_none() {
            let pal = crate::style_types::teaching_palette_color(draw_index);
            node.stroke = Some(pal);
            if let Some(ref pf) = geom.pending_fill {
                let is_3d_geom = matches!(
                    node.geom,
                    NodeGeom::Plane { .. }
                        | NodeGeom::Sphere { .. }
                        | NodeGeom::Cylinder { .. }
                        | NodeGeom::Cone { .. }
                        | NodeGeom::Box3D { .. }
                        | NodeGeom::Surface { .. }
                        | NodeGeom::Mesh { .. }
                );
                node.fill = pf.resolve(node.stroke, is_3d_geom);
            }
        }

        // 递归展开用户 `group(...)` 的 `GeomVal` 子树；若为 `fill_between`/`implicit`/`inequality` 等
        // 内建复合图元（`geom.children` 为空但 `node.geom` 已有内部子图元），则保留并加前缀避免 ID 碰撞。
        if let NodeGeom::Group { ref mut children } = node.geom {
            if !geom.children.is_empty() {
                children.clear();
                for (ci, child_geom) in geom.children.iter().enumerate() {
                    let child_path = if list_path.is_empty() {
                        format!("g{ci}")
                    } else {
                        format!("{list_path}_g{ci}")
                    };
                    if let Some(child_node) = self.materialize_geom(
                        child_geom,
                        call_tag,
                        &child_path,
                        Some(&instance_id),
                        ci,
                        seen_ids,
                        geom_map,
                        geom_log,
                    )? {
                        children.push(child_node);
                    }
                }
            } else {
                for child in children.iter_mut() {
                    child.id = format!("{instance_id}__{}", child.id);
                }
            }
        }

        Ok(Some(node))
    }

    fn collect_draw_items<'v>(
        &self,
        val: Value<'v>,
        call_tag: &str,
        path_prefix: &str,
        out_nodes: &mut Vec<SceneNode>,
        out_ids: &mut Vec<String>,
        seen_ids: &mut HashSet<String>,
        geom_map: &mut HashMap<String, Vec<String>>,
        geom_log: &mut Vec<(String, String)>,
        base_len: usize,
    ) -> anyhow::Result<()> {
        if val.is_none() {
            return Ok(());
        }
        if let Some(geom) = val.downcast_ref::<GeomVal>() {
            let draw_index = base_len + out_nodes.len();
            if let Some(node) = self.materialize_geom(
                geom,
                call_tag,
                path_prefix,
                None,
                draw_index,
                seen_ids,
                geom_map,
                geom_log,
            )? {
                out_ids.push(node.id.clone());
                out_nodes.push(node);
            }
            return Ok(());
        }
        if let Some(list) = starlark::values::list::ListRef::from_value(val) {
            for (i, item) in list.iter().enumerate() {
                let sub = if path_prefix.is_empty() {
                    format!("{i}")
                } else {
                    format!("{path_prefix}_{i}")
                };
                self.collect_draw_items(
                    item, call_tag, &sub, out_nodes, out_ids, seen_ids, geom_map, geom_log,
                    base_len,
                )?;
            }
            return Ok(());
        }
        if let Some(tup) = starlark::values::tuple::TupleRef::from_value(val) {
            for (i, item) in tup.iter().enumerate() {
                let sub = if path_prefix.is_empty() {
                    format!("{i}")
                } else {
                    format!("{path_prefix}_{i}")
                };
                self.collect_draw_items(
                    item, call_tag, &sub, out_nodes, out_ids, seen_ids, geom_map, geom_log,
                    base_len,
                )?;
            }
            return Ok(());
        }
        anyhow::bail!(
            "v.draw(...) 仅接受纯几何值（point/rect/circle/group/...）、列表或 None，收到 {}",
            val.get_type()
        )
    }
}

#[starlark_module]
fn scratch_view_methods(methods: &mut MethodsBuilder) {
    /// 视图的唯一绘制动词：递归展开几何值、嵌套列表与 `group`，按顺序投射至当前视图并返回 `DrawHandle`。
    fn draw<'v>(
        this: &ScratchView,
        #[starlark(args)] items: starlark::values::tuple::UnpackTuple<Value<'v>>,
        #[starlark(require = named)] __call: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let seq = {
            let mut g = this
                .draw_seq
                .lock()
                .map_err(|_| anyhow::anyhow!("ScratchView draw_seq 锁损坏"))?;
            let s = *g;
            *g += 1;
            s
        };
        let call_tag = match __call {
            Some(c) if !c.is_empty() => c.to_owned(),
            _ => format!("c{seq}"),
        };

        let mut nodes = this
            .nodes
            .lock()
            .map_err(|_| anyhow::anyhow!("ScratchView nodes 锁损坏"))?;
        let mut seen_ids = this
            .seen_ids
            .lock()
            .map_err(|_| anyhow::anyhow!("ScratchView seen_ids 锁损坏"))?;
        let mut geom_map = this
            .geom_to_instances
            .lock()
            .map_err(|_| anyhow::anyhow!("ScratchView geom_to_instances 锁损坏"))?;
        let mut geom_log = this
            .geom_instance_log
            .lock()
            .map_err(|_| anyhow::anyhow!("ScratchView geom_instance_log 锁损坏"))?;

        let start_len = nodes.len();
        let mut added_nodes = Vec::new();
        let mut added_ids = Vec::new();
        let item_count = items.items.len();
        for (arg_i, item) in items.items.into_iter().enumerate() {
            let path = if item_count == 1 {
                String::new()
            } else {
                format!("{arg_i}")
            };
            this.collect_draw_items(
                item,
                &call_tag,
                &path,
                &mut added_nodes,
                &mut added_ids,
                &mut seen_ids,
                &mut geom_map,
                &mut geom_log,
                start_len,
            )?;
        }
        let primary_path = if added_nodes.is_empty() {
            Vec::new()
        } else {
            vec![start_len]
        };
        nodes.extend(added_nodes);

        Ok(heap.alloc(DrawHandle {
            view_id: this.view_id.clone(),
            instance_ids: added_ids,
            primary_path,
            nodes: Arc::clone(&this.nodes),
        }))
    }

    fn __replay_cached(this: &ScratchView, slot: &str, deps_csv: &str) -> anyhow::Result<bool> {
        let dep_values: Vec<Option<JsonValue>> = if deps_csv.is_empty() {
            Vec::new()
        } else {
            deps_csv
                .split(',')
                .map(|k| this.current_state.get(k).cloned())
                .collect()
        };
        if let Ok(cache) = this.dep_cache.lock()
            && let Some(entry) = cache.get(slot)
            && entry.dep_values == dep_values
        {
            if let Ok(mut nodes) = this.nodes.lock() {
                nodes.extend(entry.nodes.iter().cloned());
            }
            if let Ok(mut seen) = this.seen_ids.lock() {
                fn mark_seen(ns: &[SceneNode], seen: &mut HashSet<String>) {
                    for n in ns {
                        seen.insert(n.id.clone());
                        if let NodeGeom::Group { children } = &n.geom {
                            mark_seen(children, seen);
                        }
                    }
                }
                mark_seen(&entry.nodes, &mut seen);
            }
            if let Ok(mut gm) = this.geom_to_instances.lock() {
                for (gid, iid) in &entry.geom_instances {
                    gm.entry(gid.clone()).or_default().push(iid.clone());
                }
            }
            return Ok(true);
        }
        let start_idx = this.nodes.lock().map(|n| n.len()).unwrap_or(0);
        let log_start = this.geom_instance_log.lock().map(|l| l.len()).unwrap_or(0);
        if let Ok(mut pending) = this.pending_cache.lock() {
            pending.push((slot.to_owned(), start_idx, log_start, dep_values));
        }
        Ok(false)
    }

    fn __commit_cached(
        this: &ScratchView,
        slot: &str,
    ) -> anyhow::Result<starlark::values::none::NoneType> {
        let popped = this.pending_cache.lock().ok().and_then(|mut pending| {
            let pos = pending.iter().rposition(|(k, _, _, _)| k == slot)?;
            Some(pending.remove(pos))
        });
        if let Some((_, start, log_start, dep_values)) = popped
            && let Ok(nodes) = this.nodes.lock()
            && start <= nodes.len()
            && let Ok(log) = this.geom_instance_log.lock()
            && log_start <= log.len()
            && let Ok(mut cache) = this.dep_cache.lock()
        {
            cache.insert(
                slot.to_owned(),
                DepCacheEntry {
                    dep_values,
                    nodes: nodes[start..].to_vec(),
                    geom_instances: log[log_start..].to_vec(),
                },
            );
        }
        Ok(starlark::values::none::NoneType)
    }
}

/// `v.state(..., play=True)` 的循环模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateLoopMode {
    /// 到达 `max` 后回到 `min` 连续循环（适合相位/角度 `0..2π`）。
    Forward,
    /// 在 `[min, max]` 之间往复摆动。
    Bounce,
    /// 无上限持续累加（按 `period_ms` 每周期增量 `max - min`）。
    Forever,
}

/// 绑定在 `SceneProgram` 上的声明式状态自动驱动器（由 `v.state(init, min=..., max=..., play=True, period=..., loop=...)` 编译生成）。
#[derive(Clone, Debug, PartialEq)]
pub struct StateDriver {
    pub key: String,
    pub min: f64,
    pub max: f64,
    pub period_ms: f64,
    pub loop_mode: StateLoopMode,
    pub playing: bool,
}

impl StateDriver {
    /// 给定初值与累计运行毫秒数，纯函数计算当前状态值。
    pub fn value_at(&self, initial: f64, elapsed_ms: f64) -> f64 {
        let period = self.period_ms.max(50.0);
        let span = (self.max - self.min).abs().max(1e-9);
        match self.loop_mode {
            StateLoopMode::Forward => {
                let u0 = (initial - self.min) / span;
                let u = (u0 + elapsed_ms / period).rem_euclid(1.0);
                self.min + u * span
            }
            StateLoopMode::Bounce => {
                let u0 = ((initial - self.min) / span).clamp(0.0, 1.0);
                let phase = (u0 + elapsed_ms / period).rem_euclid(2.0);
                let u = if phase <= 1.0 { phase } else { 2.0 - phase };
                self.min + u * span
            }
            StateLoopMode::Forever => initial + (elapsed_ms / period) * span,
        }
    }

    /// 拖拽松手后反算与当前值对应的 `elapsed_ms`，确保自动播放从松手位置无缝继续、零回跳。
    pub fn elapsed_for_value(&self, initial: f64, value: f64) -> f64 {
        let period = self.period_ms.max(50.0);
        let span = (self.max - self.min).abs().max(1e-9);
        match self.loop_mode {
            StateLoopMode::Forward => {
                let u0 = (initial - self.min) / span;
                let u = ((value - self.min) / span).rem_euclid(1.0);
                (u - u0).rem_euclid(1.0) * period
            }
            StateLoopMode::Bounce => {
                let u0 = ((initial - self.min) / span).clamp(0.0, 1.0);
                let u = ((value - self.min) / span).clamp(0.0, 1.0);
                (u - u0).rem_euclid(2.0) * period
            }
            StateLoopMode::Forever => ((value - initial) / span) * period,
        }
    }
}

/// 绑定在 `SceneProgram` 上的声明式外置控件种类（由 `v.state` / `sc.state` 的 `label`/`min`/`max`/`options` 生成）。
#[derive(Clone, Debug, PartialEq)]
pub enum StateControlKind {
    Slider {
        min: f64,
        max: f64,
        step: Option<f64>,
        unit: String,
    },
    Toggle,
    Choice {
        options: Vec<(JsonValue, String)>,
    },
}

/// 绑定在 `SceneProgram` 上的声明式外置控件元数据。
#[derive(Clone, Debug, PartialEq)]
pub struct StateControl {
    pub key: String,
    pub label: String,
    pub kind: StateControlKind,
}

/// 只读探针读数 Starlark 对象（暴露 `.val` / `.vec` / `.pts`，严禁写回 `state` 或作为 `vary` 目标）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ProbeReadingVal {
    pub kind: String,
    #[allocative(skip)]
    pub reading: tutorlang_ir::TelemetryReading,
}

impl ProbeReadingVal {
    fn allows_vec(&self) -> bool {
        matches!(self.kind.as_str(), "force" | "velocity")
    }

    fn current_point(&self) -> [f64; 2] {
        if self.kind == "intensity" {
            self.reading.vec
        } else {
            self.reading.pts.last().copied().unwrap_or(self.reading.vec)
        }
    }
}

impl fmt::Display for ProbeReadingVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<ProbeReading kind={} val={:.3}>",
            self.kind, self.reading.val
        )
    }
}

starlark_simple_value!(ProbeReadingVal);

#[starlark_value(type = "tutor_probe_reading")]
impl<'v> StarlarkValue<'v> for ProbeReadingVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "val" => Some(heap.alloc(self.reading.val)),
            "point" => {
                let pt = self.current_point();
                Some(heap.alloc((pt[0], pt[1])))
            }
            "vec" if self.allows_vec() => {
                Some(heap.alloc((self.reading.vec[0], self.reading.vec[1])))
            }
            "pts" => {
                let items: Vec<Value<'v>> = self
                    .reading
                    .pts
                    .iter()
                    .map(|p| heap.alloc((p[0], p[1])))
                    .collect();
                Some(heap.alloc(items))
            }
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        match attribute {
            "val" | "point" | "pts" => true,
            "vec" => self.allows_vec(),
            _ => false,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        if self.allows_vec() {
            vec!["val".into(), "point".into(), "vec".into(), "pts".into()]
        } else {
            vec!["val".into(), "point".into(), "pts".into()]
        }
    }
}

/// 传入 `__render_<v>(v, __s, __tel)` 的只读遥测容器。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct TelemetryViewVal {
    #[allocative(skip)]
    pub telemetry: tutorlang_ir::SceneTelemetry,
    #[allocative(skip)]
    pub probe_kinds: Arc<std::collections::HashMap<String, String>>,
}

impl fmt::Display for TelemetryViewVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<TelemetryView probes={}>", self.telemetry.probes.len())
    }
}

starlark_simple_value!(TelemetryViewVal);
methods_static!(TELEMETRY_VIEW_METHODS = telemetry_view_methods);

#[starlark_value(type = "tutor_telemetry_view")]
impl<'v> StarlarkValue<'v> for TelemetryViewVal {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(TELEMETRY_VIEW_METHODS.methods())
    }
}

#[starlark_module]
fn telemetry_view_methods(methods: &mut MethodsBuilder) {
    fn probe<'v>(this: &TelemetryViewVal, id: &str, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let reading = this.telemetry.probes.get(id).cloned().unwrap_or_default();
        let kind = this
            .probe_kinds
            .get(id)
            .cloned()
            .unwrap_or_else(|| "series".to_owned());
        Ok(heap.alloc(ProbeReadingVal { kind, reading }))
    }

    fn body<'v>(
        this: &TelemetryViewVal,
        state_id: &str,
        fallback: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let readings = this
            .telemetry
            .bodies
            .get(state_id)
            .cloned()
            .unwrap_or_default();
        let (is_3d, fb_map) = if let Some(fb) = fallback
            && let Some(ps) = fb.downcast_ref::<crate::plan_dsl::PlanStateVal>()
            && let tutorlang_ir::DomainDeclSpec::Bodies { bodies, is_3d, .. } = &ps.domain
        {
            let mut m = std::collections::HashMap::new();
            for b in bodies {
                m.insert(
                    b.id.clone(),
                    tutorlang_ir::BodyTelemetryReading {
                        x: b.at[0],
                        y: b.at[1],
                        z: b.at[2],
                        rot: b.rot,
                        ..Default::default()
                    },
                );
            }
            (*is_3d, m)
        } else {
            (false, std::collections::HashMap::new())
        };
        Ok(heap.alloc(crate::body_dsl::BodyStateReadingVal {
            state_id: state_id.to_owned(),
            is_3d,
            readings,
            fallback: fb_map,
        }))
    }

    fn scalar<'v>(
        this: &TelemetryViewVal,
        state_id: &str,
        fallback: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let mut values = std::collections::HashMap::new();
        let mut scene_id = String::new();
        let mut channels = Vec::new();
        if let Some(fb) = fallback
            && let Some(ps) = fb.downcast_ref::<crate::plan_dsl::PlanStateVal>()
        {
            scene_id = ps.scene_id.clone();
            for ch in &ps.channels {
                channels.push(ch.name.clone());
                if let Some(&v) = ch.init_values.first() {
                    values.insert(ch.name.clone(), v);
                }
            }
        }
        if let Some(live) = this.telemetry.scalars.get(state_id) {
            for (k, &v) in live {
                values.insert(k.clone(), v);
            }
        }
        Ok(heap.alloc(PlanScalarReadingVal {
            scene_id,
            state_id: state_id.to_owned(),
            channels,
            values,
        }))
    }
}

/// 视图渲染闭包内的 0D 标量状态活体读数句柄（由 `__tel.scalar(state_id, fallback)` 返回）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanScalarReadingVal {
    pub scene_id: String,
    pub state_id: String,
    pub channels: Vec<String>,
    pub values: std::collections::HashMap<String, f64>,
}

starlark_simple_value!(PlanScalarReadingVal);

impl std::fmt::Display for PlanScalarReadingVal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<ScalarReading {}>", self.state_id)
    }
}

#[starlark_value(type = "plan_scalar_reading")]
impl<'v> StarlarkValue<'v> for PlanScalarReadingVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let &v = self.values.get(attribute)?;
        let ch_idx = self
            .channels
            .iter()
            .position(|c| c == attribute)
            .unwrap_or(0) as u32;
        Some(heap.alloc(tutorlang_starlark::SymExtFieldVal {
            state_id: self.state_id.clone(),
            scene_id: self.scene_id.clone(),
            channel_name: attribute.to_owned(),
            channel_idx: ch_idx,
            arity: 1,
            component: None,
            edge_mode: tutorlang_starlark::EdgeMode::Clamp,
            is_grid: false,
            is_unknown: false,
            is_scalar_domain: true,
            snapshot_val: Some(v),
            bounds: [0.0; 4],
            bounds_z: None,
        }))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        self.values.contains_key(attribute)
    }
}

/// 绑定在 `view` 上的统一 2D/3D 响应式程序（持有初始 `ModelState`、所属 `scene_id` 与冻结 Starlark `render(v, s, tel)` 闭包）。
#[derive(Clone, Debug)]
pub struct SceneProgram {
    pub view_id: String,
    pub scene_id: String,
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
    pub probe_kinds: Arc<std::collections::HashMap<String, String>>,
    pub render_fn: FrozenRenderHandle,
    /// 语句级按依赖状态键求值缓存（0 依赖静态图元或部分状态依赖图元在依赖值未变时直接 O(1) 复放）。
    pub dep_cache: Arc<Mutex<std::collections::HashMap<String, DepCacheEntry>>>,
    /// 3D `v.field` 体素场细粒度缓存（解耦 `fn` 依赖与 `opacity`，拖拽光学厚度零重算、零 GPU 重传）。
    pub vol_cache: Arc<Mutex<std::collections::HashMap<String, CachedVolume3D>>>,
}

impl SceneProgram {
    /// 用任意候选 `ModelState` 零 FFI 推测求值 `render(v, s)`（默认空遥测快照），直接返回 `SceneTree`。
    pub fn eval_tree(&self, state: &ModelState) -> anyhow::Result<SceneTree> {
        self.eval_tree_with_telemetry(state, &tutorlang_ir::SceneTelemetry::default())
    }

    /// 用任意候选 `ModelState` 与 1 帧延迟只读遥测快照 `SceneTelemetry` 求值 `render(v, s, tel)`。
    pub fn eval_tree_with_telemetry(
        &self,
        state: &ModelState,
        telemetry: &tutorlang_ir::SceneTelemetry,
    ) -> anyhow::Result<SceneTree> {
        let (tree, _) = self.eval_tree_with_instances(state, telemetry)?;
        Ok(tree)
    }

    /// 求值 `render(v, s, tel)` 并同时返回本帧的 `GeomId -> Vec<DrawInstanceId>` 索引映射（供 D4 验收与跨屏索引查询）。
    pub fn eval_tree_with_instances(
        &self,
        state: &ModelState,
        telemetry: &tutorlang_ir::SceneTelemetry,
    ) -> anyhow::Result<(SceneTree, HashMap<String, Vec<String>>)> {
        let state_json = JsonValue::Object(state.clone());
        let state_clone = state.clone();
        let view_id_clone = self.view_id.clone();
        let view_bounds_clone = self.view_bounds.clone();
        let dep_cache = self.dep_cache.clone();
        let vol_cache = self.vol_cache.clone();
        let tel_clone = telemetry.clone();
        let probe_kinds = Arc::clone(&self.probe_kinds);
        self.render_fn.invoke(50_000, move |func_val, eval| {
            let heap = eval.heap();
            let nodes_arc = Arc::new(Mutex::new(Vec::new()));
            let geom_map_arc = Arc::new(Mutex::new(HashMap::new()));
            let _vol_guard = VolCacheGuard::enter(vol_cache.clone());
            let scratch = heap.alloc(ScratchView {
                view_id: view_id_clone,
                nodes: nodes_arc.clone(),
                current_state: state_clone,
                view_bounds: view_bounds_clone,
                dep_cache,
                vol_cache,
                pending_cache: Arc::new(Mutex::new(Vec::new())),
                seen_ids: Arc::new(Mutex::new(HashSet::new())),
                geom_to_instances: geom_map_arc.clone(),
                geom_instance_log: Arc::new(Mutex::new(Vec::new())),
                draw_seq: Arc::new(Mutex::new(0)),
            });
            let state_val = json_to_starlark(&state_json, heap, None);
            let tel_val = heap.alloc(TelemetryViewVal {
                telemetry: tel_clone,
                probe_kinds,
            });
            eval.eval_function(func_val, &[scratch, state_val, tel_val], &[])
                .map_err(|e| anyhow::anyhow!("D2 render(v, s) 求值失败: {e}"))?;
            let mut nodes = nodes_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("ScratchView 锁异常"))?
                .clone();
            let geom_map = geom_map_arc
                .lock()
                .map_err(|_| anyhow::anyhow!("ScratchView geom_to_instances 锁异常"))?
                .clone();

            fn resolve_drag_geom_refs(spec: &mut DragSpec, gm: &HashMap<String, Vec<String>>) {
                match spec {
                    DragSpec::DropTarget { target_id, .. } => {
                        if let Some(first) = gm.get(target_id).and_then(|v| v.first()) {
                            *target_id = first.clone();
                        }
                    }
                    DragSpec::SwitchToStateAndFollow { dragged_id, .. } => {
                        if let Some(id) = dragged_id
                            && let Some(first) = gm.get(id).and_then(|v| v.first())
                        {
                            *id = first.clone();
                        }
                    }
                    DragSpec::Between { specs, .. } | DragSpec::Closest { specs, .. } => {
                        for s in specs {
                            resolve_drag_geom_refs(s, gm);
                        }
                    }
                    DragSpec::WithFloating { inner, .. }
                    | DragSpec::WithSnapRadius { inner, .. }
                    | DragSpec::WithDropTransition { inner, .. }
                    | DragSpec::WithBranchTransition { inner, .. }
                    | DragSpec::OnDrop { inner, .. }
                    | DragSpec::During { inner, .. }
                    | DragSpec::WithChaining { inner, .. }
                    | DragSpec::ChangeGap { inner, .. }
                    | DragSpec::WhenPointer { inner, .. } => resolve_drag_geom_refs(inner, gm),
                    DragSpec::WhenFar {
                        foreground,
                        background,
                        ..
                    } => {
                        resolve_drag_geom_refs(foreground, gm);
                        resolve_drag_geom_refs(background, gm);
                    }
                    DragSpec::Fixed { .. } | DragSpec::Vary { .. } => {}
                }
            }

            // 按 state 中的 `__hidden_<id>` 递归过滤隐藏节点，解析 `GeomId -> DrawInstanceId`，并填充 vary base_state
            fn postprocess_nodes(
                nodes: &mut Vec<SceneNode>,
                state: &ModelState,
                gm: &HashMap<String, Vec<String>>,
            ) {
                nodes.retain(|node| {
                    state.get(&format!("__hidden_{}", node.id)) != Some(&JsonValue::Bool(true))
                });
                for node in nodes {
                    if let Some(ref mut src) = node.emerge_from
                        && let Some(first) = gm.get(src).and_then(|v| v.first())
                    {
                        *src = first.clone();
                    }
                    if let Some(spec) = &mut node.drag {
                        resolve_drag_geom_refs(spec, gm);
                        fill_vary_base_state(spec, state);
                    }
                    if let NodeGeom::Group { children } = &mut node.geom {
                        postprocess_nodes(children, state, gm);
                    }
                }
            }
            postprocess_nodes(&mut nodes, state, &geom_map);
            Ok((SceneTree { nodes }, geom_map))
        })
    }
}

fn extract_spec_list<'v>(
    args: &Arguments<'v, '_>,
    heap: Heap<'v>,
) -> anyhow::Result<Vec<DragSpec>> {
    let pos_vals: Vec<Value<'v>> = args
        .positions(heap)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .collect();
    let first = pos_vals.first().copied().ok_or_else(|| {
        anyhow::anyhow!("between/closest 需要传入候选状态或子 DragSpec 列表 [...]")
    })?;
    let iter = first
        .iterate(heap)
        .map_err(|_| anyhow::anyhow!("between/closest 第 1 个参数必须是列表"))?;
    let mut out = Vec::new();
    for item in iter {
        out.push(value_to_drag_spec(item)?);
    }
    Ok(out)
}

/// 注册 V2 D2 全局原语：`fixed`、`between`、`closest`、`vary`、`drop_target`。
#[starlark_module]
pub fn register_d2_globals(builder: &mut GlobalsBuilder) {
    fn fixed<'v>(state: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let st = starlark_dict_to_model_state(state)?;
        Ok(heap.alloc(DragSpecVal {
            spec: DragSpec::fixed(st),
        }))
    }

    fn between<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let specs = extract_spec_list(args, heap)?;
        let mut floating = false;
        let mut sharpness = 1.0_f64;
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            if let Ok(jv) = starlark_to_json(v) {
                match k.as_str() {
                    "floating" => floating = jv.as_bool().unwrap_or(false),
                    "sharpness" => {
                        if let Some(s) = jv.as_f64() {
                            sharpness = s;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut spec = DragSpec::Between { specs, sharpness };
        if floating {
            spec = spec.with_floating(None, None);
        }
        Ok(heap.alloc(DragSpecVal { spec }))
    }

    fn closest<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let specs = extract_spec_list(args, heap)?;
        let mut floating = false;
        let mut snap_radius: Option<f64> = None;
        let mut stickiness = 0.0_f64;
        let mut lock_past: Option<f64> = None;
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            if let Ok(jv) = starlark_to_json(v) {
                match k.as_str() {
                    "floating" => floating = jv.as_bool().unwrap_or(false),
                    "snap_radius" => snap_radius = jv.as_f64(),
                    "stickiness" => {
                        if let Some(s) = jv.as_f64() {
                            stickiness = s;
                        }
                    }
                    "lock_past" => lock_past = jv.as_f64(),
                    _ => {}
                }
            }
        }
        let mut spec = DragSpec::Closest {
            specs,
            stickiness,
            lock_past,
        };
        if let Some(r) = snap_radius {
            spec = spec.with_snap_radius(r, None, false);
        }
        if floating {
            spec = spec.with_floating(None, None);
        }
        Ok(heap.alloc(DragSpecVal { spec }))
    }

    fn drop_target<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let pos_vals: Vec<Value<'v>> = args
            .positions(heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .collect();
        let target_id = pos_vals
            .first()
            .copied()
            .and_then(|v| {
                if let Some(g) = v.downcast_ref::<GeomVal>() {
                    Some(g.geom_id.clone())
                } else if let Some(h) = v.downcast_ref::<DrawHandle>() {
                    h.primary_id().map(str::to_owned)
                } else {
                    v.unpack_str().map(str::to_owned)
                }
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "drop_target(target, state) 需要目标几何值、DrawHandle 或 id 字符串"
                )
            })?;
        let state_val = pos_vals
            .get(1)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("drop_target(target, state) 第 2 参数必须是状态字典"))?;
        let state = starlark_dict_to_model_state(state_val)?;
        let mut bounds_state = None;
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            if k.as_str() == "bounds_state"
                && let Ok(st) = starlark_dict_to_model_state(v)
            {
                bounds_state = Some(st);
            }
        }
        Ok(heap.alloc(DragSpecVal {
            spec: DragSpec::DropTarget {
                target_id,
                state,
                bounds_state,
            },
        }))
    }

    fn switch_to_state_and_follow<'v>(
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let pos_vals: Vec<Value<'v>> = args
            .positions(heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .collect();
        let state_val = pos_vals.first().copied().ok_or_else(|| {
            anyhow::anyhow!(
                "switch_to_state_and_follow(state, dragged_id=...) 第 1 参数必须是状态字典"
            )
        })?;
        let state = starlark_dict_to_model_state(state_val)?;
        let extract_id = |v: Value<'v>| -> Option<String> {
            if let Some(g) = v.downcast_ref::<GeomVal>() {
                Some(g.geom_id.clone())
            } else if let Some(h) = v.downcast_ref::<DrawHandle>() {
                h.primary_id().map(str::to_owned)
            } else {
                v.unpack_str().map(str::to_owned)
            }
        };
        let mut dragged_id: Option<String> = pos_vals.get(1).copied().and_then(extract_id);
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            if k.as_str() == "dragged_id" {
                dragged_id = extract_id(v);
            }
        }
        Ok(heap.alloc(DragSpecVal {
            spec: DragSpec::switch_to_state_and_follow(state, dragged_id),
        }))
    }

    /// 内部/测试用构造可写状态引用 `StateRef`（批 3–5 载体属性如 `ckt.q` 直接返回同类型 `StateRefVal`）。
    fn __state_ref<'v>(
        state_id: &str,
        channel: &str,
        #[starlark(require = named)] entity: Option<&str>,
        #[starlark(require = named)] component: Option<&str>,
    ) -> anyhow::Result<StateRefVal> {
        Ok(StateRefVal::new(
            state_id,
            channel,
            entity.map(str::to_owned),
            component.map(str::to_owned),
        ))
    }

    fn vary<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let pos_vals: Vec<Value<'v>> = args
            .positions(heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .collect();
        if pos_vals.len() > 1 {
            anyhow::bail!(
                "vary(key, min=..., max=...) 仅接受 1 个位置参数（状态键/StateRef 或其列表），上下界请使用 min=... / max=... 显式命名"
            );
        }
        let first = pos_vals.first().copied().ok_or_else(|| {
            anyhow::anyhow!("vary(key, min=..., max=...) 需要传入状态键、StateRef 或列表")
        })?;

        let named_map = args.names_map().map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut kw = Vec::with_capacity(named_map.len());
        for (k, v) in named_map {
            kw.push((k.as_str().to_owned(), starlark_to_json(v)?));
        }
        let min = kw_f64(&kw, "min");
        let max = kw_f64(&kw, "max");

        let extract_key = |v: Value<'v>| -> Option<String> {
            if let Some(sr) = v.downcast_ref::<StateRefVal>() {
                Some(sr.state_key())
            } else if let Some(inp) = v.downcast_ref::<tutorlang_starlark::SymInputVal>() {
                Some(inp.input_id.clone())
            } else if let Some(ef) = v.downcast_ref::<tutorlang_starlark::SymExtFieldVal>() {
                if ef.is_scalar_domain {
                    Some(format!("{}.{}", ef.state_id, ef.channel_name))
                } else {
                    None
                }
            } else {
                v.unpack_str().map(str::to_owned)
            }
        };

        let params: Vec<VaryParam> = if let Some(k) = extract_key(first) {
            vec![VaryParam { key: k, min, max }]
        } else if let Some(list) = starlark::values::list::ListRef::from_value(first) {
            let mut out = Vec::with_capacity(list.len());
            for item in list.iter() {
                let k = extract_key(item).ok_or_else(|| {
                    anyhow::anyhow!("vary([...]) 列表元素必须是字符串键或 StateRef")
                })?;
                out.push(VaryParam { key: k, min, max });
            }
            out
        } else {
            anyhow::bail!("vary 第 1 个参数必须是字符串键、StateRef 或其列表");
        };

        if kw.iter().any(|(k, _)| k == "on_circle") {
            anyhow::bail!(
                "vary(..., on_circle=...) 已移除，请改用统一的 along(circle, \"x\", \"y\")"
            );
        }
        let base_state = kw
            .iter()
            .find(|(k, _)| k == "base")
            .and_then(|(_, v)| v.as_object().cloned())
            .unwrap_or_default();
        Ok(heap.alloc(DragSpecVal {
            spec: DragSpec::Vary {
                params,
                base_state,
                constraint: None,
            },
        }))
    }

    /// 沿任意几何对象拖拽约束：
    /// - `along(circle_geom, "px", "py")` 或 `along(circumcircle(...), "px", "py")`
    /// - `along(segment_or_line_geom, "px", "py")` 或 `along(perp_bisector(...), "px", "py")`
    /// - `along("t", min=0, max=2*pi)` / `along(state_ref, min=..., max=...)`（1D 参数沿任意曲线滑行）
    fn along<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let pos: Vec<Value<'v>> = args
            .positions(heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .collect();
        let named_map = args.names_map().map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut kw = Vec::with_capacity(named_map.len());
        for (k, v) in named_map {
            kw.push((k.as_str().to_owned(), starlark_to_json(v)?));
        }
        let min = kw_f64(&kw, "min");
        let max = kw_f64(&kw, "max");
        let first = pos.first().copied().ok_or_else(|| {
            anyhow::anyhow!("along(...) 需要传入几何对象（圆/线段/直线）或状态键/StateRef")
        })?;

        let extract_key = |v: Value<'v>| -> Option<String> {
            if let Some(sr) = v.downcast_ref::<StateRefVal>() {
                Some(sr.state_key())
            } else if let Some(inp) = v.downcast_ref::<tutorlang_starlark::SymInputVal>() {
                Some(inp.input_id.clone())
            } else if let Some(ef) = v.downcast_ref::<tutorlang_starlark::SymExtFieldVal>() {
                if ef.is_scalar_domain {
                    Some(format!("{}.{}", ef.state_id, ef.channel_name))
                } else {
                    None
                }
            } else {
                v.unpack_str().map(str::to_owned)
            }
        };

        // 1D 参数模式：along("t", min=..., max=...) 或 along(state_ref, ...)
        if let Some(key) = extract_key(first) {
            return Ok(heap.alloc(DragSpecVal {
                spec: DragSpec::Vary {
                    params: vec![VaryParam { key, min, max }],
                    base_state: ModelState::new(),
                    constraint: None,
                },
            }));
        }

        // 解析待反求的 2D 参数名（支持 along(obj, "x", "y") 或 along(obj, [ref_x, ref_y])）
        let mut params: Vec<VaryParam> = Vec::new();
        for &arg in pos.iter().skip(1) {
            if let Some(s) = extract_key(arg) {
                params.push(VaryParam { key: s, min, max });
            } else if let Some(list) =
                tutorlang_starlark::starlark::values::list::ListRef::from_value(arg)
            {
                for item in list.iter() {
                    if let Some(s) = extract_key(item) {
                        params.push(VaryParam { key: s, min, max });
                    }
                }
            }
        }
        if params.is_empty() {
            anyhow::bail!("along(obj, \"x\", \"y\") 需要指定要绑定的状态参数名或 StateRef");
        }

        fn constraint_from_node(node: &SceneNode) -> Option<VaryConstraint> {
            let xf = &node.transform;
            match &node.geom {
                tutorlang_ir::NodeGeom::Circle { radius, .. } => Some(VaryConstraint::OnCircle {
                    cx: xf.x,
                    cy: xf.y,
                    radius: *radius,
                }),
                tutorlang_ir::NodeGeom::Segment { p1, p2, .. } => {
                    let a = xf.local_to_global_3d(*p1);
                    let b = xf.local_to_global_3d(*p2);
                    Some(VaryConstraint::OnSegment {
                        p1: [a[0], a[1]],
                        p2: [b[0], b[1]],
                    })
                }
                tutorlang_ir::NodeGeom::Line { p1, p2, .. }
                | tutorlang_ir::NodeGeom::Ray {
                    origin: p1,
                    through: p2,
                    ..
                } => {
                    let a = xf.local_to_global_3d(*p1);
                    let b = xf.local_to_global_3d(*p2);
                    Some(VaryConstraint::OnLine {
                        p1: [a[0], a[1]],
                        p2: [b[0], b[1]],
                    })
                }
                _ => None,
            }
        }

        // 从纯几何值、DrawHandle 或纯几何元组提取约束几何体
        let mut constraint: Option<VaryConstraint> = None;
        if let Some(geom) = first.downcast_ref::<GeomVal>() {
            if let Some(ref node) = geom.node {
                constraint = constraint_from_node(node);
            }
        } else if let Some(handle) = first.downcast_ref::<DrawHandle>() {
            if let Ok(guard) = handle.nodes.lock()
                && let Some(node) = node_by_path(&guard, &handle.primary_path)
            {
                constraint = constraint_from_node(node);
            }
        } else if let Ok(json_obj) = starlark_to_json(first)
            && let Some(arr) = json_obj.as_array()
            && arr.len() == 2
        {
            // 支持 ((cx, cy), r) 或 (p1, p2) 纯几何元组
            if let (Some(c), Some(r)) = (arr[0].as_array(), arr[1].as_f64())
                && c.len() >= 2
                && let (Some(cx), Some(cy)) = (c[0].as_f64(), c[1].as_f64())
            {
                constraint = Some(VaryConstraint::OnCircle { cx, cy, radius: r });
            } else if let (Some(a), Some(b)) = (arr[0].as_array(), arr[1].as_array())
                && a.len() >= 2
                && b.len() >= 2
                && let (Some(ax), Some(ay), Some(bx), Some(by)) =
                    (a[0].as_f64(), a[1].as_f64(), b[0].as_f64(), b[1].as_f64())
            {
                constraint = Some(VaryConstraint::OnLine {
                    p1: [ax, ay],
                    p2: [bx, by],
                });
            }
        }

        Ok(heap.alloc(DragSpecVal {
            spec: DragSpec::Vary {
                params,
                base_state: ModelState::new(),
                constraint,
            },
        }))
    }
}

pub fn starlark_dict_to_model_state<'v>(val: Value<'v>) -> anyhow::Result<ModelState> {
    let json_val = starlark_to_json(val)?;
    json_val
        .as_object()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("state=... 必须是字典（例如 {{\"layout\": \"c2\"}}）"))
}

fn kw_str<'a>(kw: &'a [(String, JsonValue)], key: &str) -> Option<&'a str> {
    kw.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.as_str())
}

fn kw_f64(kw: &[(String, JsonValue)], key: &str) -> Option<f64> {
    kw.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.as_f64())
}

fn kw_bool(kw: &[(String, JsonValue)], key: &str) -> Option<bool> {
    kw.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.as_bool())
}

/// 物理可见光波长（380–780 nm）转换为标准光谱 `#rrggbb`（含浅色背景黄绿段可读性校准）。
pub fn wavelength_nm_to_hex(nm: f64) -> String {
    let wl = nm.clamp(380.0, 780.0);
    let (r0, g0, b0) = if wl < 440.0 {
        (-(wl - 440.0) / (440.0 - 380.0), 0.0, 1.0)
    } else if wl < 490.0 {
        (0.0, (wl - 440.0) / (490.0 - 440.0), 1.0)
    } else if wl < 510.0 {
        (0.0, 1.0, -(wl - 510.0) / (510.0 - 490.0))
    } else if wl < 580.0 {
        ((wl - 510.0) / (580.0 - 510.0), 1.0, 0.0)
    } else if wl < 645.0 {
        (1.0, -(wl - 645.0) / (645.0 - 580.0), 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };
    let factor = if wl < 420.0 {
        0.3 + 0.7 * (wl - 380.0) / (420.0 - 380.0)
    } else if wl > 700.0 {
        0.3 + 0.7 * (780.0 - wl) / (780.0 - 700.0)
    } else {
        1.0
    };
    let gamma = 0.8;
    let mut r = if r0 > 0.0 {
        (r0 * factor).powf(gamma)
    } else {
        0.0
    };
    let mut g = if g0 > 0.0 {
        (g0 * factor).powf(gamma)
    } else {
        0.0
    };
    let mut b = if b0 > 0.0 {
        (b0 * factor).powf(gamma)
    } else {
        0.0
    };
    // 浅色画板护栏：对亮度过高的纯黄/黄绿段轻微压暗，确保白底清晰可见
    let luma = 0.299 * r + 0.587 * g + 0.114 * b;
    if luma > 0.76 {
        let scale = 0.76 / luma;
        r *= scale;
        g *= scale;
        b *= scale;
    }
    format!(
        "#{:02x}{:02x}{:02x}",
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

/// 科学 RGB 转 `#rrggbb`：支持 `0..=255` 与 `0.0..=1.0` 两种数值口径。
pub fn rgb_to_hex(r: f64, g: f64, b: f64) -> String {
    let normalized = r <= 1.0 && g <= 1.0 && b <= 1.0 && r >= 0.0 && g >= 0.0 && b >= 0.0;
    let to_u8 = |v: f64| -> u8 {
        if normalized {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            v.clamp(0.0, 255.0).round() as u8
        }
    };
    format!("#{:02x}{:02x}{:02x}", to_u8(r), to_u8(g), to_u8(b))
}

/// 轻量颜色解析（支持教学语义色名与 `#rrggbb`）。
pub fn parse_scene_color(raw: &str) -> Option<SceneColor> {
    let raw = raw.trim();
    let value = tutorlang_ir::named_color_hex(raw)
        .unwrap_or(raw)
        .strip_prefix('#')?;
    let hex = u32::from_str_radix(value, 16).ok()?;
    Some(SceneColor::rgba(
        ((hex >> 16) & 0xff) as f64 / 255.0,
        ((hex >> 8) & 0xff) as f64 / 255.0,
        (hex & 0xff) as f64 / 255.0,
        1.0,
    ))
}
