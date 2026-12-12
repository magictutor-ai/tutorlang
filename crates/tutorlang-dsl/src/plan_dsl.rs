use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::OnceLock;

use allocative::Allocative;
use anyhow::{Result, bail};
use starlark::any::ProvidesStaticType;
use starlark::environment::{
    FrozenModule, Globals, GlobalsBuilder, Methods, MethodsBuilder, MethodsStatic, Module,
};
use starlark::eval::{Arguments, Evaluator};
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::dict::DictRef;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use tutorlang_ir::{
    BodyDeclSpec, BodyTelemetryReading, ChannelKindSpec, ChannelWritePolicy, ContactTargetSpec,
    DomainDeclSpec, EnergyEndpointSpec, ExchangeLocateSpec, ExchangeOobMode, FieldRegionSpec,
    FieldSolidSpec, FluidBoundarySpec, FluidPredictOpSpec, ForceRuleKind, GraphEdgeSpec,
    GraphNodeSpec, InputDeclSpec, JointDeclSpec, MeasureReduceKind, PlanEdgeMode, PlanIntegrator,
    PlanMeasureSource, PlanMeasureSpec, PlanNodeSpec, RuleDeclSpec, ScenePlanSpec, SimMatterFill,
    SimMatterMembrane, SimMatterSpecies, SimStateDeclSpec, StateChannelDecl, TractionModelSpec,
};
use tutorlang_starlark::starlark::syntax::AstModule;
use tutorlang_starlark::{
    CompiledSymRule, CompiledWgslRule, EdgeMode, RuleIntegrator, SymExtFieldVal, SymInputVal,
    SymOp, SymRuleMode, compile_sym_rule_to_wgsl, is_tracing_sandbox, trace_plan_field_init_fn,
    trace_plan_graph_rule, trace_plan_particle_force, trace_plan_particle_rule,
    trace_plan_sym_rule, tutor_dialect, unpack_numeric_or_input,
};

use crate::body_dsl::{BodyDeclVal, BodyRefVal, JointDeclVal};
use crate::dragology::GeomVal;
use crate::field_dsl::{FieldRegionVal, FieldSolidVal, geom_to_obstacle};
use crate::graph_dsl::{GraphEdgeVal, GraphNodeVal};
use crate::particle_dsl::{
    ForceLawSpec, ForceLawVal, ParticleMembraneVal, ParticleSeedVal, SpeciesVal,
};
use crate::runtime::ctx_mut;
use crate::style_types::NumArg;
use crate::values::{EntityRef, starlark_to_json};

// =============================================================================
// 1. 场景级编译产物（可序列化 ScenePlanSpec + 编译 SSA/WGSL 分离存放）
// =============================================================================

/// 单个场景在声明期收集的构建状态（定案安装后冻结为 `CompiledScenePlan`）。
#[derive(Clone, Debug, Default)]
pub struct ScenePlanBuilder {
    pub scene_id: String,
    pub inputs: Vec<InputDeclSpec>,
    pub states: Vec<SimStateDeclSpec>,
    pub init_ssas: HashMap<(String, String), CompiledSymRule>,
    pub measure_ssas: HashMap<String, CompiledSymRule>,
    pub measure_vs_ssas: HashMap<String, CompiledSymRule>,
    pub measures: Vec<PlanMeasureSpec>,
    pub next_rule_seq: u32,
    pub next_event_seq: u32,
    pub next_measure_seq: u32,
}

/// 场景定案原子安装后的完整编译计划（供 `tutorlang-reader` 单一执行器直接消费）。
#[derive(Clone, Debug)]
pub struct CompiledScenePlan {
    pub spec: ScenePlanSpec,
    pub rule_ssas: HashMap<String, CompiledSymRule>,
    pub init_ssas: HashMap<(String, String), CompiledSymRule>,
    pub measure_ssas: HashMap<String, CompiledSymRule>,
    pub measure_vs_ssas: HashMap<String, CompiledSymRule>,
    pub wgsl_rules: HashMap<String, CompiledWgslRule>,
}

fn forbid_in_trace_sandbox(what: &str) -> Result<()> {
    if is_tracing_sandbox() {
        bail!("规则追踪沙箱内禁止副作用注册：{what} 必须在规则函数外部调用");
    }
    Ok(())
}

fn parse_edge_mode(s: &str) -> Result<PlanEdgeMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "clamp" | "neumann" | "zero_flux" => Ok(PlanEdgeMode::Clamp),
        "periodic" | "wrap" => Ok(PlanEdgeMode::Periodic),
        other => bail!("不支持的边界模式 `{other}`，可选 clamp / periodic"),
    }
}

fn plan_edge_to_sym(m: PlanEdgeMode) -> EdgeMode {
    match m {
        PlanEdgeMode::Clamp => EdgeMode::Clamp,
        PlanEdgeMode::Periodic => EdgeMode::Periodic,
        PlanEdgeMode::Dirichlet { value } => EdgeMode::Dirichlet(value),
    }
}

fn parse_integrator(s: &str) -> Result<PlanIntegrator> {
    match s.trim().to_ascii_lowercase().as_str() {
        "step" => Ok(PlanIntegrator::Step),
        "euler" => Ok(PlanIntegrator::Euler),
        "rk2" | "midpoint" => Ok(PlanIntegrator::Rk2),
        "rk45" => Ok(PlanIntegrator::Rk45),
        other => bail!("不支持的积分器 `{other}`，可选 step / euler / rk2 / rk45"),
    }
}

fn parse_measure_reduce(s: Option<&str>, is_contact: bool) -> Result<MeasureReduceKind> {
    match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None if is_contact => Ok(MeasureReduceKind::ImpulsePressure),
        None | Some("value") => Ok(MeasureReduceKind::Value),
        Some("mean") => Ok(MeasureReduceKind::Mean),
        Some("sum") => Ok(MeasureReduceKind::Sum),
        Some("max") => Ok(MeasureReduceKind::Max),
        Some("min") => Ok(MeasureReduceKind::Min),
        Some("profile") => Ok(MeasureReduceKind::Profile),
        Some("flux") => Ok(MeasureReduceKind::Flux),
        Some("surface_wrench") => Ok(MeasureReduceKind::SurfaceWrench),
        Some("impulse_pressure") | Some("pressure") => Ok(MeasureReduceKind::ImpulsePressure),
        Some("phase_order") => Ok(MeasureReduceKind::PhaseOrder),
        Some(other) => bail!("不支持的测量归约 `{other}`"),
    }
}

fn unpack_range2(val: Value<'_>, name: &str) -> Result<[f64; 2]> {
    let tup = TupleRef::from_value(val)
        .ok_or_else(|| anyhow::anyhow!("{name} 必须是 2 元组 (min, max)"))?;
    let c = tup.content();
    if c.len() != 2 {
        bail!("{name} 长度必须为 2");
    }
    let a = unpack_numeric_or_input(c[0]).ok_or_else(|| anyhow::anyhow!("{name}[0] 必须是数字"))?;
    let b = unpack_numeric_or_input(c[1]).ok_or_else(|| anyhow::anyhow!("{name}[1] 必须是数字"))?;
    if !a.is_finite() || !b.is_finite() || b <= a {
        bail!("{name}=({a}, {b}) 必须满足有限且 max > min");
    }
    Ok([a, b])
}

fn unpack_vec3_with_inputs(val: Value<'_>, name: &str) -> Result<([f64; 3], [Option<String>; 3])> {
    let tup = TupleRef::from_value(val)
        .ok_or_else(|| anyhow::anyhow!("{name} 必须是 2 元组或 3 元组"))?;
    let c = tup.content();
    if c.len() < 2 || c.len() > 3 {
        bail!("{name} 长度必须为 2 或 3");
    }
    let mut vals = [0.0_f64; 3];
    let mut inps: [Option<String>; 3] = [None, None, None];
    for (idx, &v) in c.iter().enumerate() {
        if let Some(iv) = v.downcast_ref::<SymInputVal>() {
            let num = iv.numeric_init.ok_or_else(|| {
                anyhow::anyhow!("{name}[{idx}] 引用的输入 `{}` 非数值", iv.input_id)
            })?;
            vals[idx] = num;
            inps[idx] = Some(iv.input_id.clone());
        } else if let Some(num) = unpack_numeric_or_input(v) {
            vals[idx] = num;
        } else {
            bail!("{name}[{idx}] 必须是数值或数值 sc.input");
        }
    }
    Ok((vals, inps))
}

fn unpack_scalar_or_input(val: Value<'_>, name: &str) -> Result<(f64, Option<String>)> {
    if let Some(iv) = val.downcast_ref::<SymInputVal>() {
        let num = iv
            .numeric_init
            .ok_or_else(|| anyhow::anyhow!("{name} 引用的输入 `{}` 非数值", iv.input_id))?;
        return Ok((num, Some(iv.input_id.clone())));
    }
    let num = unpack_numeric_or_input(val).ok_or_else(|| {
        anyhow::anyhow!("{name} 期望数值或数值 sc.input，收到 {}", val.get_type())
    })?;
    if !num.is_finite() {
        bail!("{name} 必须是有限数值");
    }
    Ok((num, None))
}

// =============================================================================
// 2. 纯值载体类型：Domain / Unknown / Cells / State / Endpoint / Locate / Rule / Plan
// =============================================================================

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DomainSpecVal {
    #[allocative(skip)]
    pub spec: DomainDeclSpec,
    pub species_ids: Vec<u64>,
}
starlark_simple_value!(DomainSpecVal);
impl fmt::Display for DomainSpecVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Domain {:?}>", self.spec)
    }
}
#[starlark_value(type = "domain_spec")]
impl<'v> StarlarkValue<'v> for DomainSpecVal {}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct UnknownInitVal {
    pub init: f64,
}
starlark_simple_value!(UnknownInitVal);
impl fmt::Display for UnknownInitVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown({})", self.init)
    }
}
#[starlark_value(type = "unknown_init")]
impl<'v> StarlarkValue<'v> for UnknownInitVal {}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct CellsOffsetVal {
    pub cells: f64,
}
starlark_simple_value!(CellsOffsetVal);
impl fmt::Display for CellsOffsetVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cells({})", self.cells)
    }
}
#[starlark_value(type = "cells_offset")]
impl<'v> StarlarkValue<'v> for CellsOffsetVal {}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanMeasureHandleVal {
    pub measure_id: String,
    pub scene_id: String,
}
starlark_simple_value!(PlanMeasureHandleVal);
impl fmt::Display for PlanMeasureHandleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PlanMeasure {}>", self.measure_id)
    }
}
#[starlark_value(type = "plan_measure")]
impl<'v> StarlarkValue<'v> for PlanMeasureHandleVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "val" | "value" | "fx" | "fy" | "fz" | "tau" => Some(heap.alloc(0.0_f64)),
            "count" => Some(heap.alloc(0_i32)),
            "point" | "vec" => Some(heap.alloc((0.0_f64, 0.0_f64))),
            "pts" | "xs" | "ys" | "zs" => Some(heap.alloc(Vec::<Value<'v>>::new())),
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(
            attribute,
            "val"
                | "value"
                | "fx"
                | "fy"
                | "fz"
                | "tau"
                | "count"
                | "point"
                | "vec"
                | "pts"
                | "xs"
                | "ys"
                | "zs"
        )
    }
}

/// `sc.state(domain.*, **channels)` 返回的纯数据状态句柄。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanStateVal {
    pub state_id: String,
    pub scene_id: String,
    #[allocative(skip)]
    pub domain: DomainDeclSpec,
    #[allocative(skip)]
    pub channels: Vec<StateChannelDecl>,
    pub species_ids: Vec<u64>,
}
starlark_simple_value!(PlanStateVal);
impl fmt::Display for PlanStateVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<State {} ({})>", self.state_id, self.scene_id)
    }
}

fn trace_body_measure_lambda<'v>(
    bodies: &[BodyDeclSpec],
    scene_id: &str,
    func: Value<'v>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<CompiledSymRule> {
    let body_ids: Vec<String> = bodies.iter().map(|b| b.id.clone()).collect();
    let fields = [
        "x", "y", "z", "rot", "vx", "vy", "vz", "omega", "fx", "fy", "fz", "tau",
    ];
    let mut chs = Vec::with_capacity(body_ids.len() * fields.len());
    for bid in &body_ids {
        for f in fields {
            chs.push(format!("{bid}.{f}"));
        }
    }
    let shared = std::sync::Arc::new(std::sync::Mutex::new(
        tutorlang_starlark::SymArena::with_mode_physical(SymRuleMode::SystemRate),
    ));
    let mut ch_ids = Vec::with_capacity(chs.len());
    {
        let mut g = shared
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        for idx in 0..chs.len() {
            ch_ids.push(g.push_node(SymOp::Channel(idx as u32)));
        }
    }
    #[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
    struct BodyFieldMeasureProxy {
        #[allocative(skip)]
        arena: std::sync::Arc<std::sync::Mutex<tutorlang_starlark::SymArena>>,
        base: usize,
        ch_ids: Vec<u32>,
    }
    starlark_simple_value!(BodyFieldMeasureProxy);
    impl fmt::Display for BodyFieldMeasureProxy {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "<BodyMeasureItem>")
        }
    }
    #[starlark_value(type = "body_measure_item")]
    impl<'v> StarlarkValue<'v> for BodyFieldMeasureProxy {
        fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
            let off = match attribute {
                "x" => 0,
                "y" => 1,
                "z" => 2,
                "rot" => 3,
                "vx" => 4,
                "vy" => 5,
                "vz" => 6,
                "omega" => 7,
                "fx" => 8,
                "fy" => 9,
                "fz" => 10,
                "tau" => 11,
                _ => return None,
            };
            Some(heap.alloc(tutorlang_starlark::SymFieldVal {
                arena: std::sync::Arc::clone(&self.arena),
                id: self.ch_ids[self.base + off],
            }))
        }
    }
    #[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
    struct BodyDictMeasureProxy {
        #[allocative(skip)]
        arena: std::sync::Arc<std::sync::Mutex<tutorlang_starlark::SymArena>>,
        body_ids: Vec<String>,
        ch_ids: Vec<u32>,
    }
    starlark_simple_value!(BodyDictMeasureProxy);
    impl fmt::Display for BodyDictMeasureProxy {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "<BodyMeasureDict>")
        }
    }
    #[starlark_value(type = "body_measure_dict")]
    impl<'v> StarlarkValue<'v> for BodyDictMeasureProxy {
        fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
            let bid = if let Some(bd) = index.downcast_ref::<BodyDeclVal>() {
                bd.spec.id.as_str()
            } else if let Some(br) = index.downcast_ref::<BodyRefVal>() {
                br.body_id.as_str()
            } else if let Some(s) = index.unpack_str() {
                s
            } else {
                return Err(anyhow::anyhow!(
                    "刚体测量索引须为 body(...) 句柄或刚体 id，收到 {}",
                    index.get_type()
                )
                .into());
            };
            let pos = self
                .body_ids
                .iter()
                .position(|id| id == bid)
                .ok_or_else(|| anyhow::anyhow!("刚体测量中找不到刚体 `{bid}`"))?;
            Ok(heap.alloc(BodyFieldMeasureProxy {
                arena: std::sync::Arc::clone(&self.arena),
                base: pos * 12,
                ch_ids: self.ch_ids.clone(),
            }))
        }
    }
    let proxy = eval.heap().alloc(BodyDictMeasureProxy {
        arena: std::sync::Arc::clone(&shared),
        body_ids,
        ch_ids,
    });
    let _guard = tutorlang_starlark::ActiveTraceGuard::enter(
        std::sync::Arc::clone(&shared),
        scene_id.to_owned(),
        0,
    );
    let ret = eval
        .eval_function(func, &[proxy], &[])
        .map_err(|e| anyhow::anyhow!("刚体测量函数追踪失败: {e}"))?;
    let out_id = if let Some(sf) = ret.downcast_ref::<tutorlang_starlark::SymFieldVal>() {
        sf.id
    } else if let Some(res) = tutorlang_starlark::resolve_handle_to_sym_id(ret, &shared) {
        res?
    } else if let Some(num) = unpack_numeric_or_input(ret) {
        shared
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(num)
    } else {
        bail!(
            "刚体测量函数必须返回标量表达式，实际返回 {}",
            ret.get_type()
        );
    };
    let g = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = g.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode: SymRuleMode::SystemRate,
        channel_names: chs,
        param_names: Vec::new(),
        nodes: g.nodes.clone(),
        consts_f64: g.consts_f64.clone(),
        consts: g.consts.clone(),
        update_ids: vec![Some(out_id)],
        ext_resources: g.ext_resources.clone(),
        param_bindings: g.param_bindings.clone(),
    })
}

#[starlark_module]
fn plan_state_methods(methods: &mut MethodsBuilder) {
    /// 声明绑定到该状态的只读物理测量（与 `sc.evolve` 解耦，可多 probe 共读）。
    #[allow(clippy::too_many_arguments)]
    fn measure<'v>(
        this: &PlanStateVal,
        expr: Value<'v>,
        #[starlark(require = named)] reduce: Option<&str>,
        #[starlark(require = named)] side: Option<&str>,
        #[starlark(require = named)] window: Option<NumArg>,
        #[starlark(require = named)] at: Option<Value<'v>>,
        #[starlark(require = named)] on: Option<Value<'v>>,
        #[starlark(require = named)] samples: Option<i32>,
        #[starlark(require = named)] swap_xy: Option<bool>,
        #[starlark(require = named)] history: Option<i32>,
        #[starlark(require = named)] vs: Option<Value<'v>>,
        #[starlark(require = named)] ema: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanMeasureHandleVal> {
        forbid_in_trace_sandbox("state.measure(...)")?;
        let hint = ctx_mut(eval)?.current_bind_hint.clone();
        let trace_lambda = |func: Value<'v>,
                            eval: &mut Evaluator<'v, '_, '_>|
         -> Result<CompiledSymRule> {
            if let DomainDeclSpec::Bodies { ref bodies, .. } = this.domain {
                return trace_body_measure_lambda(bodies, &this.scene_id, func, eval);
            }
            let mut chs: Vec<String> = this.channels.iter().map(|c| c.name.clone()).collect();
            if matches!(this.domain, DomainDeclSpec::Points { .. }) {
                for builtin in ["x", "y", "z", "vx", "vy", "vz", "mass", "q", "speed", "ke"] {
                    if !chs.iter().any(|c| c == builtin) {
                        chs.push(builtin.to_owned());
                    }
                }
            }
            let mode = match &this.domain {
                DomainDeclSpec::Scalar => SymRuleMode::SystemRate,
                DomainDeclSpec::Grid { .. } => SymRuleMode::FieldRate,
                _ => SymRuleMode::SystemRate,
            };
            let shared = std::sync::Arc::new(std::sync::Mutex::new(
                tutorlang_starlark::SymArena::with_mode_physical(mode),
            ));
            let mut ch_ids = Vec::with_capacity(chs.len());
            {
                let mut g = shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
                for idx in 0..chs.len() {
                    ch_ids.push(g.push_node(SymOp::Channel(idx as u32)));
                }
            }
            #[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
            struct MeasureStateProxy {
                #[allocative(skip)]
                arena: std::sync::Arc<std::sync::Mutex<tutorlang_starlark::SymArena>>,
                channel_names: Vec<String>,
                ch_ids: Vec<u32>,
            }
            starlark_simple_value!(MeasureStateProxy);
            impl fmt::Display for MeasureStateProxy {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "<MeasureState>")
                }
            }
            #[starlark_value(type = "measure_state")]
            impl<'v> StarlarkValue<'v> for MeasureStateProxy {
                fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
                    let pos = self.channel_names.iter().position(|c| c == attribute)?;
                    Some(heap.alloc(tutorlang_starlark::SymFieldVal {
                        arena: std::sync::Arc::clone(&self.arena),
                        id: self.ch_ids[pos],
                    }))
                }
            }
            let s_proxy = eval.heap().alloc(MeasureStateProxy {
                arena: std::sync::Arc::clone(&shared),
                channel_names: chs.clone(),
                ch_ids,
            });
            let _guard = tutorlang_starlark::ActiveTraceGuard::enter(
                std::sync::Arc::clone(&shared),
                this.scene_id.clone(),
                0,
            );
            let ret = eval
                .eval_function(func, &[s_proxy], &[])
                .map_err(|e| anyhow::anyhow!("state.measure 观测函数追踪失败: {e}"))?;
            let out_id = if let Some(sf) = ret.downcast_ref::<tutorlang_starlark::SymFieldVal>() {
                sf.id
            } else if let Some(res) = tutorlang_starlark::resolve_handle_to_sym_id(ret, &shared) {
                res?
            } else if let Some(num) = unpack_numeric_or_input(ret) {
                shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_const(num)
            } else {
                bail!(
                    "state.measure 函数必须返回标量表达式，实际返回 {}",
                    ret.get_type()
                );
            };
            let g = shared
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            if let Some(ref msg) = g.poisoned_bool {
                bail!("{msg}");
            }
            Ok(CompiledSymRule {
                mode,
                channel_names: chs,
                param_names: Vec::new(),
                nodes: g.nodes.clone(),
                consts_f64: g.consts_f64.clone(),
                consts: g.consts.clone(),
                update_ids: vec![Some(out_id)],
                ext_resources: g.ext_resources.clone(),
                param_bindings: g.param_bindings.clone(),
            })
        };
        let mut traced_ssa: Option<CompiledSymRule> = None;
        let expr_str = if let Some(s) = expr.unpack_str() {
            s.to_owned()
        } else if let Some(ef) = expr.downcast_ref::<SymExtFieldVal>() {
            ef.channel_name.clone()
        } else {
            traced_ssa = Some(trace_lambda(expr, eval)?);
            "__ssa".to_owned()
        };
        let mut traced_vs_ssa: Option<CompiledSymRule> = None;
        let vs_expr = if let Some(vv) = vs
            && !vv.is_none()
        {
            if let Some(s) = vv.unpack_str() {
                Some(s.to_owned())
            } else if let Some(ef) = vv.downcast_ref::<SymExtFieldVal>() {
                Some(ef.channel_name.clone())
            } else if vv.get_type() == "function" {
                traced_vs_ssa = Some(trace_lambda(vv, eval)?);
                Some("__ssa".to_owned())
            } else {
                bail!("state.measure(..., vs=...) 须为字符串、通道句柄或观测函数");
            }
        } else {
            None
        };
        let at_pt = if let Some(av) = at {
            let (v, _) = unpack_vec3_with_inputs(av, "at")?;
            Some(v)
        } else {
            None
        };
        let (on_obstacle, on_node_id) = if let Some(ov) = on
            && !ov.is_none()
        {
            let nid = ov
                .downcast_ref::<crate::dragology::GeomVal>()
                .and_then(|g| g.node.as_ref())
                .map(|n| n.id.clone());
            (
                Some(geom_to_obstacle(ov, "state.measure(..., on=...)")?),
                nid,
            )
        } else {
            (None, None)
        };
        let ctx = ctx_mut(eval)?;
        let builder = ctx
            .scene_plan_builders
            .entry(this.scene_id.clone())
            .or_insert_with(|| ScenePlanBuilder {
                scene_id: this.scene_id.clone(),
                ..ScenePlanBuilder::default()
            });
        builder.next_measure_seq += 1;
        let measure_id =
            hint.unwrap_or_else(|| format!("{}_m{}", this.state_id, builder.next_measure_seq));
        if let Some(ssa) = traced_ssa {
            builder.measure_ssas.insert(measure_id.clone(), ssa);
        }
        if let Some(vs_ssa) = traced_vs_ssa {
            builder.measure_vs_ssas.insert(measure_id.clone(), vs_ssa);
        }
        builder.measures.push(PlanMeasureSpec {
            measure_id: measure_id.clone(),
            scene_id: this.scene_id.clone(),
            source: PlanMeasureSource::State {
                state_id: this.state_id.clone(),
            },
            expr: expr_str,
            reduce: parse_measure_reduce(reduce, false)?,
            side: side.map(str::to_owned),
            window: window.map(|n| n.0),
            at: at_pt,
            history: history.unwrap_or(0).max(0) as u32,
            vs_expr,
            ema: ema.map(|n| n.0),
            on_obstacle,
            on_node_id,
            samples: samples.unwrap_or(64).clamp(4, 512) as u32,
            swap_xy: swap_xy.unwrap_or(false),
        });
        Ok(PlanMeasureHandleVal {
            measure_id,
            scene_id: this.scene_id.clone(),
        })
    }
}

#[starlark_value(type = "scene_state_handle")]
impl<'v> StarlarkValue<'v> for PlanStateVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("scene_state_handle", plan_state_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let (bounds, bounds_z) = match &self.domain {
            DomainDeclSpec::Grid {
                dims,
                bounds_min,
                bounds_max,
                ..
            } => (
                [bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]],
                if dims[2] > 1 {
                    Some([bounds_min[2], bounds_max[2]])
                } else {
                    None
                },
            ),
            DomainDeclSpec::Points {
                bounds_min,
                bounds_max,
                is_3d,
                ..
            } => (
                [bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]],
                if *is_3d {
                    Some([bounds_min[2], bounds_max[2]])
                } else {
                    None
                },
            ),
            _ => ([0.0; 4], None),
        };
        // 粒子域提供 `gas.pos` 作为 `cell_at(heat, gas.pos)` 的位置句柄
        if matches!(self.domain, DomainDeclSpec::Points { .. }) && attribute == "pos" {
            return Some(heap.alloc(SymExtFieldVal {
                state_id: self.state_id.clone(),
                scene_id: self.scene_id.clone(),
                channel_name: "__pos".to_owned(),
                channel_idx: 0,
                arity: 3,
                component: None,
                edge_mode: EdgeMode::Clamp,
                is_grid: false,
                is_scalar_domain: false,
                is_unknown: false,
                snapshot_val: None,
                bounds,
                bounds_z,
            }));
        }
        // 网格流体域支持虚拟通道 `flow.speed` / `flow.vorticity` 用于热图/测量投影
        if matches!(self.domain, DomainDeclSpec::Grid { .. })
            && matches!(attribute, "speed" | "vorticity")
            && (self.channels.iter().any(|c| c.name == "vel")
                || (self.channels.iter().any(|c| c.name == "vx")
                    && self.channels.iter().any(|c| c.name == "vy")))
        {
            return Some(heap.alloc(SymExtFieldVal {
                state_id: self.state_id.clone(),
                scene_id: self.scene_id.clone(),
                channel_name: attribute.to_owned(),
                channel_idx: 0,
                arity: 1,
                component: None,
                edge_mode: EdgeMode::Clamp,
                is_grid: true,
                is_scalar_domain: false,
                is_unknown: false,
                snapshot_val: None,
                bounds,
                bounds_z,
            }));
        }
        let pos = self.channels.iter().position(|c| c.name == attribute)?;
        let ch = &self.channels[pos];
        let default_edge = match &self.domain {
            DomainDeclSpec::Grid { default_edge, .. } => *default_edge,
            _ => PlanEdgeMode::Clamp,
        };
        let eff_edge = plan_edge_to_sym(ch.edge_mode.unwrap_or(default_edge));
        Some(heap.alloc(SymExtFieldVal {
            state_id: self.state_id.clone(),
            scene_id: self.scene_id.clone(),
            channel_name: ch.name.clone(),
            channel_idx: pos as u32,
            arity: ch.kind.arity() as u8,
            component: None,
            edge_mode: eff_edge,
            is_grid: matches!(self.domain, DomainDeclSpec::Grid { .. }),
            is_scalar_domain: matches!(self.domain, DomainDeclSpec::Scalar),
            is_unknown: ch.write_policy == ChannelWritePolicy::SolverUnknown,
            snapshot_val: if ch.kind == ChannelKindSpec::Scalar {
                ch.init_values.first().copied()
            } else {
                None
            },
            bounds,
            bounds_z,
        }))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        (matches!(self.domain, DomainDeclSpec::Points { .. }) && attribute == "pos")
            || (matches!(self.domain, DomainDeclSpec::Grid { .. })
                && attribute == "speed"
                && (self.channels.iter().any(|c| c.name == "vel")
                    || (self.channels.iter().any(|c| c.name == "vx")
                        && self.channels.iter().any(|c| c.name == "vy"))))
            || self.channels.iter().any(|c| c.name == attribute)
    }

    fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let DomainDeclSpec::Bodies { bodies, .. } = &self.domain else {
            return Err(
                anyhow::anyhow!("只有 `domain.bodies` 状态支持 `mech[body]` 下标索引").into(),
            );
        };
        let body_id = if let Some(b) = index.downcast_ref::<BodyDeclVal>() {
            b.spec.id.clone()
        } else if let Some(s) = index.unpack_str() {
            s.to_owned()
        } else {
            return Err(anyhow::anyhow!("`mech[...]` 索引必须是 `body(...)` 句柄或刚体 ID").into());
        };
        let decl = bodies
            .iter()
            .find(|b| b.id == body_id)
            .ok_or_else(|| anyhow::anyhow!("状态 `{}` 中找不到刚体 `{body_id}`", self.state_id))?;
        Ok(heap.alloc(BodyRefVal {
            state_id: self.state_id.clone(),
            body_id,
            reading: BodyTelemetryReading {
                x: decl.at[0],
                y: decl.at[1],
                z: decl.at[2],
                rot: decl.rot,
                ..BodyTelemetryReading::default()
            },
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct EnergyEndpointVal {
    #[allocative(skip)]
    pub spec: EnergyEndpointSpec,
    pub scene_id: String,
}
starlark_simple_value!(EnergyEndpointVal);
impl fmt::Display for EnergyEndpointVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<EnergyEndpoint {:?}>", self.spec)
    }
}
#[starlark_value(type = "energy_endpoint")]
impl<'v> StarlarkValue<'v> for EnergyEndpointVal {}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ExchangeLocateVal {
    #[allocative(skip)]
    pub spec: ExchangeLocateSpec,
    pub scene_id: String,
}
starlark_simple_value!(ExchangeLocateVal);
impl fmt::Display for ExchangeLocateVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ExchangeLocate {:?}>", self.spec)
    }
}
#[starlark_value(type = "exchange_locate")]
impl<'v> StarlarkValue<'v> for ExchangeLocateVal {}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct TractionModelVal {
    #[allocative(skip)]
    pub spec: TractionModelSpec,
}
starlark_simple_value!(TractionModelVal);
impl fmt::Display for TractionModelVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Traction {:?}>", self.spec)
    }
}
#[starlark_value(type = "traction_model")]
impl<'v> StarlarkValue<'v> for TractionModelVal {}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct FluidBoundaryVal {
    #[allocative(skip)]
    pub spec: FluidBoundarySpec,
}
starlark_simple_value!(FluidBoundaryVal);
impl fmt::Display for FluidBoundaryVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<FluidBoundary {:?}>", self.spec)
    }
}
#[starlark_value(type = "fluid_boundary")]
impl<'v> StarlarkValue<'v> for FluidBoundaryVal {}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct FluidPredictOpVal {
    #[allocative(skip)]
    pub ops: Vec<FluidPredictOpSpec>,
}
starlark_simple_value!(FluidPredictOpVal);
impl fmt::Display for FluidPredictOpVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<FluidPredict ({} ops)>", self.ops.len())
    }
}
#[starlark_value(type = "fluid_predict")]
impl<'v> StarlarkValue<'v> for FluidPredictOpVal {}

/// 纯规则值（构造无副作用；`Contact` 规则支持 `.measure(...)` 绑定具名接触事件账本）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanRuleVal {
    #[allocative(skip)]
    pub rule: RuleDeclSpec,
    pub scene_id: String,
    #[allocative(skip)]
    pub ssa: Option<CompiledSymRule>,
    /// 本规则读取的 `(state_id, channel_name)` 集合（供 `plan.group` 混合交叉读校验）。
    #[allocative(skip)]
    pub read_fields: Vec<(String, String)>,
    /// 本规则写入的 `(state_id, channel_name)` 集合（供重复写与 `unknown` 写校验）。
    #[allocative(skip)]
    pub write_fields: Vec<(String, String)>,
}
starlark_simple_value!(PlanRuleVal);
impl fmt::Display for PlanRuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Rule {}>", self.rule.rule_id())
    }
}

#[starlark_module]
fn plan_rule_methods(methods: &mut MethodsBuilder) {
    /// 具名接触事件只读观测：`hit.measure("pressure", side="-y", window=0.25, vs=lambda b: ...)`。
    fn measure<'v>(
        this: &PlanRuleVal,
        expr: &str,
        #[starlark(require = named)] reduce: Option<&str>,
        #[starlark(require = named)] side: Option<&str>,
        #[starlark(require = named)] window: Option<NumArg>,
        #[starlark(require = named)] history: Option<i32>,
        #[starlark(require = named)] vs: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanMeasureHandleVal> {
        forbid_in_trace_sandbox("contact.measure(...)")?;
        let hint = ctx_mut(eval)?.current_bind_hint.clone();
        let RuleDeclSpec::Contact {
            event_id, b_target, ..
        } = &this.rule
        else {
            bail!("只有 `rule.contact(...)` 具名接触事件支持 `.measure(...)`");
        };
        let mut traced_vs_ssa: Option<CompiledSymRule> = None;
        let vs_expr = if let Some(vv) = vs
            && !vv.is_none()
        {
            if let Some(s) = vv.unpack_str() {
                Some(s.to_owned())
            } else if vv.get_type() == "function" {
                let ContactTargetSpec::Body(br) = b_target else {
                    bail!("接触事件的 `vs=lambda b: ...` 仅支持目标为刚体的接触规则");
                };
                let bodies = {
                    let ctx = ctx_mut(eval)?;
                    ctx.scene_plan_builders
                        .get(&this.scene_id)
                        .and_then(|b| {
                            b.states.iter().find_map(|st| {
                                if st.state_id == br.body_state_id
                                    && let DomainDeclSpec::Bodies { ref bodies, .. } = st.domain
                                {
                                    Some(bodies.clone())
                                } else {
                                    None
                                }
                            })
                        })
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "找不到刚体状态 `{}` 以追踪 contact.measure(vs=...)",
                                br.body_state_id
                            )
                        })?
                };
                traced_vs_ssa = Some(trace_body_measure_lambda(
                    &bodies,
                    &this.scene_id,
                    vv,
                    eval,
                )?);
                Some("__ssa".to_owned())
            } else {
                bail!("contact.measure(..., vs=...) 须为字符串或观测函数");
            }
        } else {
            None
        };
        let ctx = ctx_mut(eval)?;
        let builder = ctx
            .scene_plan_builders
            .entry(this.scene_id.clone())
            .or_insert_with(|| ScenePlanBuilder {
                scene_id: this.scene_id.clone(),
                ..ScenePlanBuilder::default()
            });
        builder.next_measure_seq += 1;
        let measure_id =
            hint.unwrap_or_else(|| format!("{event_id}_m{}", builder.next_measure_seq));
        if let Some(vs_ssa) = traced_vs_ssa {
            builder.measure_vs_ssas.insert(measure_id.clone(), vs_ssa);
        }
        builder.measures.push(PlanMeasureSpec {
            measure_id: measure_id.clone(),
            scene_id: this.scene_id.clone(),
            source: PlanMeasureSource::ContactEvent {
                event_id: event_id.clone(),
            },
            expr: expr.to_owned(),
            reduce: parse_measure_reduce(reduce, true)?,
            side: side.map(str::to_owned),
            window: window.map(|n| n.0),
            at: None,
            history: history.unwrap_or(0).max(0) as u32,
            vs_expr,
            ema: None,
            on_obstacle: None,
            on_node_id: None,
            samples: 0,
            swap_xy: false,
        });
        Ok(PlanMeasureHandleVal {
            measure_id,
            scene_id: this.scene_id.clone(),
        })
    }
}

#[starlark_value(type = "plan_rule")]
impl<'v> StarlarkValue<'v> for PlanRuleVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("plan_rule", plan_rule_methods);
        Some(RES.methods())
    }
}

/// 推进计划树节点值（`plan.group(...)` / `plan.split(...)` / `plan.substep(...)`）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanNodeVal {
    #[allocative(skip)]
    pub node: PlanNodeSpec,
    #[allocative(skip)]
    pub rules: Vec<PlanRuleVal>,
}
starlark_simple_value!(PlanNodeVal);
impl fmt::Display for PlanNodeVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PlanNode ({} rules)>", self.rules.len())
    }
}
#[starlark_value(type = "plan_node")]
impl<'v> StarlarkValue<'v> for PlanNodeVal {}

fn unpack_plan_item(v: Value<'_>) -> Result<(PlanNodeSpec, Vec<PlanRuleVal>)> {
    if let Some(r) = v.downcast_ref::<PlanRuleVal>() {
        return Ok((
            PlanNodeSpec::Rule {
                rule_id: r.rule.rule_id().to_owned(),
            },
            vec![r.clone()],
        ));
    }
    if let Some(p) = v.downcast_ref::<PlanNodeVal>() {
        return Ok((p.node.clone(), p.rules.clone()));
    }
    bail!(
        "plan 节点参数必须是 `rule.*` 或 `plan.*` 返回值，收到 {}",
        v.get_type()
    )
}

// =============================================================================
// 3. 模块命名空间：domain.* / rule.* / plan.* + 全局纯值辅助函数
// =============================================================================

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DomainModuleVal;
starlark_simple_value!(DomainModuleVal);
impl fmt::Display for DomainModuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module domain>")
    }
}

#[starlark_module]
fn domain_module_methods(methods: &mut MethodsBuilder) {
    fn scalar(this: &DomainModuleVal) -> anyhow::Result<DomainSpecVal> {
        let _ = this;
        Ok(DomainSpecVal {
            spec: DomainDeclSpec::Scalar,
            species_ids: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn grid<'v>(
        #[starlark(this)] _this: &DomainModuleVal,
        dims: Value<'v>,
        #[starlark(require = named)] x: Value<'v>,
        #[starlark(require = named)] y: Value<'v>,
        #[starlark(require = named)] z: Option<Value<'v>>,
        #[starlark(require = named)] edges: Option<&str>,
        #[starlark(require = named)] regions: Option<Value<'v>>,
        #[starlark(require = named)] solids: Option<Value<'v>>,
    ) -> anyhow::Result<DomainSpecVal> {
        let tup = TupleRef::from_value(dims).ok_or_else(|| {
            anyhow::anyhow!("domain.grid 第 1 个参数须为 (nx, ny) 或 (nx, ny, nz) 元组")
        })?;
        let c = tup.content();
        if c.len() < 2 || c.len() > 3 {
            bail!("domain.grid 维数必须为 2 或 3");
        }
        let nx = c[0]
            .unpack_i32()
            .ok_or_else(|| anyhow::anyhow!("nx 必须为正整数"))?;
        let ny = c[1]
            .unpack_i32()
            .ok_or_else(|| anyhow::anyhow!("ny 必须为正整数"))?;
        let nz = if c.len() == 3 {
            c[2].unpack_i32()
                .ok_or_else(|| anyhow::anyhow!("nz 必须为正整数"))?
        } else {
            1
        };
        if nx < 2 || ny < 2 || nz < 1 {
            bail!("domain.grid 网格尺寸非法: ({nx}, {ny}, {nz})");
        }
        let xr = unpack_range2(x, "x")?;
        let yr = unpack_range2(y, "y")?;
        let zr = match z {
            Some(zv) => unpack_range2(zv, "z")?,
            None => [-0.5, 0.5],
        };
        let default_edge = match edges {
            Some(e) => parse_edge_mode(e)?,
            None => PlanEdgeMode::Clamp,
        };
        let mut region_specs: Vec<FieldRegionSpec> = Vec::new();
        if let Some(rv) = regions
            && !rv.is_none()
        {
            let list = ListRef::from_value(rv)
                .ok_or_else(|| anyhow::anyhow!("domain.grid 的 regions 须为 region(...) 列表"))?;
            for item in list.iter() {
                let r = item
                    .downcast_ref::<FieldRegionVal>()
                    .ok_or_else(|| anyhow::anyhow!("regions 列表元素必须由 region(...) 创建"))?;
                region_specs.push(r.spec.clone());
            }
        }
        let mut solid_specs: Vec<FieldSolidSpec> = Vec::new();
        if let Some(sv) = solids
            && !sv.is_none()
        {
            let list = ListRef::from_value(sv).ok_or_else(|| {
                anyhow::anyhow!("domain.grid 的 solids 须为 solid(...) 或几何列表")
            })?;
            for item in list.iter() {
                if let Some(fs) = item.downcast_ref::<FieldSolidVal>() {
                    solid_specs.push(fs.spec.clone());
                } else {
                    let obs = geom_to_obstacle(item, "domain.grid.solids")?;
                    solid_specs.push(FieldSolidSpec {
                        obstacle: obs,
                        values: Vec::new(),
                    });
                }
            }
        }
        Ok(DomainSpecVal {
            spec: DomainDeclSpec::Grid {
                dims: [nx as u32, ny as u32, nz as u32],
                bounds_min: [xr[0], yr[0], zr[0]],
                bounds_max: [xr[1], yr[1], zr[1]],
                default_edge,
                regions: region_specs,
                solids: solid_specs,
            },
            species_ids: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments, non_snake_case)]
    fn points<'v>(
        #[starlark(this)] _this: &DomainModuleVal,
        count: i32,
        #[starlark(require = named)] x: Value<'v>,
        #[starlark(require = named)] y: Value<'v>,
        #[starlark(require = named)] z: Option<Value<'v>>,
        #[starlark(require = named)] spawn_x: Option<Value<'v>>,
        #[starlark(require = named)] spawn_y: Option<Value<'v>>,
        #[starlark(require = named)] spawn_z: Option<Value<'v>>,
        #[starlark(require = named)] species: Option<Value<'v>>,
        #[starlark(require = named)] init: Option<Value<'v>>,
        #[starlark(require = named)] solids: Option<Value<'v>>,
        #[starlark(require = named)] membranes: Option<Value<'v>>,
        #[starlark(require = named)] restitution: Option<NumArg>,
        #[starlark(require = named)] init_T: Option<NumArg>,
        #[starlark(require = named)] seed: Option<i32>,
    ) -> anyhow::Result<DomainSpecVal> {
        if count <= 0 {
            bail!("domain.points 的 count 必须为正整数");
        }
        let xr = unpack_range2(x, "x")?;
        let yr = unpack_range2(y, "y")?;
        let is_3d = z.is_some();
        let zr = match z {
            Some(zv) => unpack_range2(zv, "z")?,
            None => [-0.5, 0.5],
        };
        let has_spawn = spawn_x.is_some() || spawn_y.is_some() || spawn_z.is_some();
        let sx = match spawn_x {
            Some(v) => unpack_range2(v, "spawn_x")?,
            None => xr,
        };
        let sy = match spawn_y {
            Some(v) => unpack_range2(v, "spawn_y")?,
            None => yr,
        };
        let sz = match spawn_z {
            Some(v) => unpack_range2(v, "spawn_z")?,
            None => zr,
        };
        let mut sp_list: Vec<SimMatterSpecies> = Vec::new();
        let mut sp_ids: Vec<u64> = Vec::new();
        if let Some(sv) = species {
            if let Some(one) = sv.downcast_ref::<SpeciesVal>() {
                sp_ids.push(one.id);
                sp_list.push(SimMatterSpecies {
                    name: one.name.clone(),
                    sigma: one.sigma,
                    eps: one.eps,
                    mass: one.mass,
                    charge: one.charge,
                    color: one.color,
                });
            } else if let Some(list) = ListRef::from_value(sv) {
                for item in list.iter() {
                    let s = item.downcast_ref::<SpeciesVal>().ok_or_else(|| {
                        anyhow::anyhow!("species 列表元素必须由 species(...) 创建")
                    })?;
                    sp_ids.push(s.id);
                    sp_list.push(SimMatterSpecies {
                        name: s.name.clone(),
                        sigma: s.sigma,
                        eps: s.eps,
                        mass: s.mass,
                        charge: s.charge,
                        color: s.color,
                    });
                }
            } else {
                bail!("domain.points 的 species 参数须为 species(...) 或其列表");
            }
        } else {
            sp_ids.push(0);
            sp_list.push(SimMatterSpecies {
                name: "default".to_owned(),
                sigma: 0.1,
                eps: 0.0,
                mass: 1.0,
                charge: 0.0,
                color: tutorlang_ir::SceneColor::rgba(0.22, 0.74, 0.97, 1.0),
            });
        }
        let mut fills: Vec<SimMatterFill> = Vec::new();
        if let Some(iv) = init
            && !iv.is_none()
        {
            let list = ListRef::from_value(iv)
                .ok_or_else(|| anyhow::anyhow!("domain.points 的 init 须为 seed(...) 列表"))?;
            for item in list.iter() {
                let sd = item
                    .downcast_ref::<ParticleSeedVal>()
                    .ok_or_else(|| anyhow::anyhow!("init 列表元素必须由 seed(...) 创建"))?;
                let sp_idx = sp_ids
                    .iter()
                    .position(|&id| id == sd.species_id)
                    .unwrap_or(0);
                fills.push(SimMatterFill {
                    obstacle: sd.obstacle.clone(),
                    species_idx: sp_idx as u32,
                    phase: sd.phase.clone(),
                });
            }
        }
        let mut solid_specs: Vec<FieldSolidSpec> = Vec::new();
        if let Some(sv) = solids
            && !sv.is_none()
        {
            let list = ListRef::from_value(sv).ok_or_else(|| {
                anyhow::anyhow!("domain.points 的 solids 须为 solid(...) 或几何列表")
            })?;
            for item in list.iter() {
                if let Some(fs) = item.downcast_ref::<FieldSolidVal>() {
                    solid_specs.push(fs.spec.clone());
                } else {
                    let obs = geom_to_obstacle(item, "domain.points.solids")?;
                    solid_specs.push(FieldSolidSpec {
                        obstacle: obs,
                        values: Vec::new(),
                    });
                }
            }
        }
        let mut mem_specs: Vec<SimMatterMembrane> = Vec::new();
        if let Some(mv) = membranes
            && !mv.is_none()
        {
            let list = ListRef::from_value(mv).ok_or_else(|| {
                anyhow::anyhow!("domain.points 的 membranes 须为 membrane(...) 列表")
            })?;
            for item in list.iter() {
                let m = item.downcast_ref::<ParticleMembraneVal>().ok_or_else(|| {
                    anyhow::anyhow!("membranes 列表元素必须由 membrane(...) 创建")
                })?;
                let mut allow_species = Vec::new();
                for &aid in &m.allow_ids {
                    if let Some(idx) = sp_ids.iter().position(|&id| id == aid) {
                        allow_species.push(idx as u32);
                    }
                }
                mem_specs.push(SimMatterMembrane {
                    obstacle: m.obstacle.clone(),
                    allow_species,
                });
            }
        }
        Ok(DomainSpecVal {
            spec: DomainDeclSpec::Points {
                count: count as u32,
                bounds_min: [xr[0], yr[0], zr[0]],
                bounds_max: [xr[1], yr[1], zr[1]],
                spawn_min: if has_spawn {
                    Some([sx[0], sy[0], sz[0]])
                } else {
                    None
                },
                spawn_max: if has_spawn {
                    Some([sx[1], sy[1], sz[1]])
                } else {
                    None
                },
                is_3d,
                species: sp_list,
                init_temp: init_T.map(|n| n.0),
                seed: seed.map(|s| s as u64).unwrap_or(0x517C_C1B7_2722_0A95),
                fills,
                solids: solid_specs,
                membranes: mem_specs,
                restitution: restitution.map(|n| n.0).unwrap_or(1.0).clamp(0.0, 1.0),
            },
            species_ids: sp_ids,
        })
    }

    fn bodies<'v>(
        #[starlark(this)] _this: &DomainModuleVal,
        items: Value<'v>,
        #[starlark(require = named)] solids: Option<Value<'v>>,
        #[starlark(require = named)] is_3d: Option<bool>,
    ) -> anyhow::Result<DomainSpecVal> {
        let list = ListRef::from_value(items)
            .ok_or_else(|| anyhow::anyhow!("domain.bodies([...]) 必须传入 body(...) 列表"))?;
        let mut out: Vec<BodyDeclSpec> = Vec::with_capacity(list.len());
        for item in list.iter() {
            let b = item
                .downcast_ref::<BodyDeclVal>()
                .ok_or_else(|| anyhow::anyhow!("domain.bodies 列表元素必须由 body(...) 创建"))?;
            out.push(b.spec.clone());
        }
        let solid_specs = match solids {
            Some(sv) if !sv.is_none() => crate::body_dsl::parse_body_solids_list(sv)?,
            _ => Vec::new(),
        };
        Ok(DomainSpecVal {
            spec: DomainDeclSpec::Bodies {
                bodies: out,
                solids: solid_specs,
                is_3d: is_3d.unwrap_or(false),
            },
            species_ids: Vec::new(),
        })
    }

    fn graph<'v>(
        #[starlark(this)] _this: &DomainModuleVal,
        nodes: Value<'v>,
        edges: Value<'v>,
        #[starlark(require = named)] directed: Option<bool>,
        #[starlark(require = named)] is_3d: Option<bool>,
    ) -> anyhow::Result<DomainSpecVal> {
        let nlist = ListRef::from_value(nodes)
            .ok_or_else(|| anyhow::anyhow!("domain.graph 的 nodes 必须是 node(...) 列表"))?;
        let mut node_specs: Vec<GraphNodeSpec> = Vec::with_capacity(nlist.len());
        let mut id_to_idx: HashMap<u64, usize> = HashMap::new();
        for (idx, item) in nlist.iter().enumerate() {
            let nv = item
                .downcast_ref::<GraphNodeVal>()
                .ok_or_else(|| anyhow::anyhow!("nodes 列表元素必须由 node(...) 创建"))?;
            id_to_idx.insert(nv.node_id, idx);
            node_specs.push(nv.spec.clone());
        }
        let elist = ListRef::from_value(edges)
            .ok_or_else(|| anyhow::anyhow!("domain.graph 的 edges 必须是 edge(...) 列表"))?;
        let mut edge_specs: Vec<GraphEdgeSpec> = Vec::with_capacity(elist.len());
        for item in elist.iter() {
            let ev = item
                .downcast_ref::<GraphEdgeVal>()
                .ok_or_else(|| anyhow::anyhow!("edges 列表元素必须由 edge(...) 创建"))?;
            let &a = id_to_idx
                .get(&ev.a_node_id)
                .ok_or_else(|| anyhow::anyhow!("edge 端点 a 不在当前 domain.graph 的 nodes 中"))?;
            let &b = id_to_idx
                .get(&ev.b_node_id)
                .ok_or_else(|| anyhow::anyhow!("edge 端点 b 不在当前 domain.graph 的 nodes 中"))?;
            edge_specs.push(GraphEdgeSpec {
                a,
                b,
                color: ev.color.clone(),
                attrs: ev.attrs.clone(),
            });
        }
        Ok(DomainSpecVal {
            spec: DomainDeclSpec::Graph {
                nodes: node_specs,
                edges: edge_specs,
                directed: directed.unwrap_or(false),
                is_3d: is_3d.unwrap_or(false),
            },
            species_ids: Vec::new(),
        })
    }
}

#[starlark_value(type = "domain_module")]
impl<'v> StarlarkValue<'v> for DomainModuleVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("domain_module", domain_module_methods);
        Some(RES.methods())
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PlanModuleVal;
starlark_simple_value!(PlanModuleVal);
impl fmt::Display for PlanModuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module plan>")
    }
}

#[starlark_module]
fn plan_module_methods(methods: &mut MethodsBuilder) {
    /// 并发求和组：同组连续 `rule.rate` 在同一 RK 阶段快照上求和后统一积分。
    fn group<'v>(
        #[starlark(this)] _this: &PlanModuleVal,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<PlanNodeVal> {
        let mut children = Vec::new();
        let mut rules = Vec::new();
        for v in args.positions(heap).map_err(|e| anyhow::anyhow!("{e}"))? {
            let (n, rs) = unpack_plan_item(v)?;
            children.push(n);
            rules.extend(rs);
        }
        let named = args.names_map().map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut integrator = None;
        for (k, v) in named {
            if k.as_str() == "integrator" {
                let s = v
                    .unpack_str()
                    .ok_or_else(|| anyhow::anyhow!("plan.group(..., integrator=...) 须为字符串"))?;
                integrator = Some(parse_integrator(s)?);
            } else {
                bail!("plan.group 不支持命名参数 `{}`", k.as_str());
            }
        }
        Ok(PlanNodeVal {
            node: PlanNodeSpec::Group {
                children,
                integrator,
            },
            rules,
        })
    }

    /// 显式一阶 Lie 算子分裂：按序对同一区间 `dt` 提交各子计划，公共时钟只增 `dt`。
    fn split<'v>(
        #[starlark(this)] _this: &PlanModuleVal,
        args: &Arguments<'v, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let mut items: Vec<Value<'v>> = Vec::new();
        for v in args.positions(heap).map_err(|e| anyhow::anyhow!("{e}"))? {
            items.push(v);
        }
        if !items.is_empty()
            && items
                .iter()
                .all(|v| v.downcast_ref::<FluidPredictOpVal>().is_some())
        {
            let mut ops = Vec::new();
            for v in items {
                ops.extend(v.downcast_ref::<FluidPredictOpVal>().unwrap().ops.clone());
            }
            return Ok(heap.alloc(FluidPredictOpVal { ops }));
        }
        let mut children = Vec::new();
        let mut rules = Vec::new();
        for v in items {
            let (n, rs) = unpack_plan_item(v)?;
            children.push(n);
            rules.extend(rs);
        }
        Ok(heap.alloc(PlanNodeVal {
            node: PlanNodeSpec::Split { children },
            rules,
        }))
    }

    /// 将单个子计划在公共区间 `[t, t+dt]` 内细分为 `count` 个等长子步。
    fn substep<'v>(
        #[starlark(this)] _this: &PlanModuleVal,
        count: i32,
        child: Value<'v>,
    ) -> anyhow::Result<PlanNodeVal> {
        if count < 1 || count > 128 {
            bail!("plan.substep(count, child) 的 count 必须在 1..=128 之间");
        }
        let (node, rules) = unpack_plan_item(child)?;
        Ok(PlanNodeVal {
            node: PlanNodeSpec::Substep {
                count: count as u32,
                child: Box::new(node),
            },
            rules,
        })
    }
}

#[starlark_value(type = "plan_module")]
impl<'v> StarlarkValue<'v> for PlanModuleVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("plan_module", plan_module_methods);
        Some(RES.methods())
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct RuleModuleVal;
starlark_simple_value!(RuleModuleVal);
impl fmt::Display for RuleModuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module rule>")
    }
}

fn next_rule_id(eval: &mut Evaluator<'_, '_, '_>, scene_id: &str, prefix: &str) -> Result<String> {
    let ctx = ctx_mut(eval)?;
    let builder = ctx
        .scene_plan_builders
        .entry(scene_id.to_owned())
        .or_insert_with(|| ScenePlanBuilder {
            scene_id: scene_id.to_owned(),
            ..ScenePlanBuilder::default()
        });
    builder.next_rule_seq += 1;
    Ok(format!("{prefix}_{}", builder.next_rule_seq))
}

fn collect_rule_reads(target_state_id: &str, rule: &CompiledSymRule) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for op in &rule.nodes {
        match *op {
            SymOp::Channel(k)
            | SymOp::ChannelAt { ch: k, .. }
            | SymOp::Neighbor(_, k)
            | SymOp::SampleWorld { ch: k, .. } => {
                if let Some(ch) = rule.channel_names.get(k as usize) {
                    let pair = (target_state_id.to_owned(), ch.clone());
                    if !out.contains(&pair) {
                        out.push(pair);
                    }
                }
            }
            SymOp::ReadExt { resource_slot, .. } | SymOp::SampleExt { resource_slot, .. } => {
                if let Some(res) = rule.ext_resources.get(resource_slot as usize) {
                    let pair = (res.state_id.clone(), res.channel_name.clone());
                    if !out.contains(&pair) {
                        out.push(pair);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_rule_writes(target_state_id: &str, rule: &CompiledSymRule) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (idx, uid) in rule.update_ids.iter().enumerate() {
        if uid.is_some()
            && let Some(ch) = rule.channel_names.get(idx)
        {
            out.push((target_state_id.to_owned(), ch.clone()));
        }
    }
    out
}

fn grid_scalar_channel_names(channels: &[StateChannelDecl]) -> Vec<String> {
    let mut out = Vec::new();
    for c in channels {
        match c.kind {
            ChannelKindSpec::Scalar => out.push(c.name.clone()),
            ChannelKindSpec::Vec2 => {
                if c.name == "vel" {
                    out.push("vx".to_owned());
                    out.push("vy".to_owned());
                } else {
                    out.push(format!("{}_x", c.name));
                    out.push(format!("{}_y", c.name));
                }
            }
            ChannelKindSpec::Vec3 => {
                if c.name == "vel" {
                    out.push("vx".to_owned());
                    out.push("vy".to_owned());
                    out.push("vz".to_owned());
                } else {
                    out.push(format!("{}_x", c.name));
                    out.push(format!("{}_y", c.name));
                    out.push(format!("{}_z", c.name));
                }
            }
        }
    }
    out
}

#[starlark_module]
fn rule_module_methods(methods: &mut MethodsBuilder) {
    /// 连续变化率规则：`rule.rate(target_state, lambda s: {...}, integrator="rk2", substeps=1)`。
    fn rate<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        target: Value<'v>,
        func: Value<'v>,
        #[starlark(require = named)] integrator: Option<&str>,
        #[starlark(require = named)] substeps: Option<i32>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.rate(...)")?;
        let st = target.downcast_ref::<PlanStateVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.rate 第 1 个参数必须是 sc.state(domain.*, ...) 状态句柄")
        })?;
        let (ssa, default_int) = match &st.domain {
            DomainDeclSpec::Scalar => {
                let chs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
                let r =
                    trace_plan_sym_rule(eval, func, SymRuleMode::SystemRate, &st.scene_id, &chs)?;
                (r, PlanIntegrator::Rk2)
            }
            DomainDeclSpec::Grid { .. } => {
                let chs = grid_scalar_channel_names(&st.channels);
                let r =
                    trace_plan_sym_rule(eval, func, SymRuleMode::FieldRate, &st.scene_id, &chs)?;
                (r, PlanIntegrator::Rk2)
            }
            DomainDeclSpec::Points { .. } => {
                let attrs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
                let r = trace_plan_particle_rule(
                    func,
                    &st.scene_id,
                    &attrs,
                    SymRuleMode::ParticleRate,
                    eval,
                )?;
                (r, PlanIntegrator::Euler)
            }
            DomainDeclSpec::Graph { .. } => {
                let nch: Vec<String> = st
                    .channels
                    .iter()
                    .filter(|c| !c.is_edge_channel)
                    .map(|c| c.name.clone())
                    .collect();
                let ech: Vec<String> = st
                    .channels
                    .iter()
                    .filter(|c| c.is_edge_channel)
                    .map(|c| c.name.clone())
                    .collect();
                let r = trace_plan_graph_rule(
                    eval,
                    func,
                    &st.scene_id,
                    SymRuleMode::GraphNodeRate,
                    &nch,
                    &ech,
                )?;
                (r, PlanIntegrator::Rk2)
            }
            DomainDeclSpec::Bodies { .. } => {
                let chs = vec![
                    "vx".to_owned(),
                    "vy".to_owned(),
                    "vz".to_owned(),
                    "omega".to_owned(),
                ];
                let r =
                    trace_plan_sym_rule(eval, func, SymRuleMode::SystemRate, &st.scene_id, &chs)?;
                (r, PlanIntegrator::Euler)
            }
        };
        let int_kind = match integrator {
            Some(s) => parse_integrator(s)?,
            None => default_int,
        };
        let read_fields = collect_rule_reads(&st.state_id, &ssa);
        let write_fields = collect_rule_writes(&st.state_id, &ssa);
        let target_channels: Vec<String> = write_fields.iter().map(|(_, c)| c.clone()).collect();
        let rule_id = next_rule_id(eval, &st.scene_id, "rate")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Rate {
                rule_id,
                target_state_id: st.state_id.clone(),
                target_channels,
                integrator: int_kind,
                substeps: substeps.unwrap_or(1).clamp(1, 64) as u32,
            },
            scene_id: st.scene_id.clone(),
            ssa: Some(ssa),
            read_fields,
            write_fields,
        })
    }

    /// 离散一步状态转移规则：`rule.step(target_state, lambda s: {...}, substeps=1)`。
    fn step<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        target: Value<'v>,
        func: Value<'v>,
        #[starlark(require = named)] substeps: Option<i32>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.step(...)")?;
        let st = target.downcast_ref::<PlanStateVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.step 第 1 个参数必须是 sc.state(domain.*, ...) 状态句柄")
        })?;
        let ssa = match &st.domain {
            DomainDeclSpec::Scalar => {
                let chs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
                trace_plan_sym_rule(eval, func, SymRuleMode::SystemStep, &st.scene_id, &chs)?
            }
            DomainDeclSpec::Grid { .. } => {
                let chs = grid_scalar_channel_names(&st.channels);
                trace_plan_sym_rule(eval, func, SymRuleMode::FieldStep, &st.scene_id, &chs)?
            }
            DomainDeclSpec::Points { .. } => {
                let attrs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
                trace_plan_particle_rule(
                    func,
                    &st.scene_id,
                    &attrs,
                    SymRuleMode::ParticleStep,
                    eval,
                )?
            }
            DomainDeclSpec::Graph { .. } => {
                let nch: Vec<String> = st
                    .channels
                    .iter()
                    .filter(|c| !c.is_edge_channel)
                    .map(|c| c.name.clone())
                    .collect();
                let ech: Vec<String> = st
                    .channels
                    .iter()
                    .filter(|c| c.is_edge_channel)
                    .map(|c| c.name.clone())
                    .collect();
                trace_plan_graph_rule(
                    eval,
                    func,
                    &st.scene_id,
                    SymRuleMode::GraphNodeStep,
                    &nch,
                    &ech,
                )?
            }
            DomainDeclSpec::Bodies { .. } => {
                bail!("Bodies 域不支持 rule.step，请使用 rule.rigid_dynamics / rule.force")
            }
        };
        let read_fields = collect_rule_reads(&st.state_id, &ssa);
        let write_fields = collect_rule_writes(&st.state_id, &ssa);
        let target_channels: Vec<String> = write_fields.iter().map(|(_, c)| c.clone()).collect();
        let rule_id = next_rule_id(eval, &st.scene_id, "step")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Step {
                rule_id,
                target_state_id: st.state_id.clone(),
                target_channels,
                substeps: substeps.unwrap_or(1).clamp(1, 64) as u32,
            },
            scene_id: st.scene_id.clone(),
            ssa: Some(ssa),
            read_fields,
            write_fields,
        })
    }

    /// 物理力规则：`rule.force(target, fn | gravity=(...) | mie_eps=... | mie=[force.mie(...)] | coulomb=... | grav_const=...)`。
    #[allow(clippy::too_many_arguments)]
    fn force<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        target: Value<'v>,
        func: Option<Value<'v>>,
        #[starlark(require = named)] gravity: Option<Value<'v>>,
        #[starlark(require = named)] mie_eps: Option<NumArg>,
        #[starlark(require = named)] mie: Option<Value<'v>>,
        #[starlark(require = named)] coulomb: Option<Value<'v>>,
        #[starlark(require = named)] grav_const: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.force(...)")?;
        let st = target.downcast_ref::<PlanStateVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.force 第 1 个参数必须是 sc.state(domain.*, ...) 状态句柄")
        })?;
        let rule_id = next_rule_id(eval, &st.scene_id, "force")?;
        if let Some(gv) = gravity {
            let (g, input_g) = unpack_vec3_with_inputs(gv, "gravity")?;
            return Ok(PlanRuleVal {
                rule: RuleDeclSpec::Force {
                    rule_id,
                    target_state_id: st.state_id.clone(),
                    force: ForceRuleKind::Gravity { g, input_g },
                },
                scene_id: st.scene_id.clone(),
                ssa: None,
                read_fields: Vec::new(),
                write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
            });
        }
        if let Some(mv) = mie {
            let n_sp = match &st.domain {
                DomainDeclSpec::Points { species, .. } => species.len().max(1),
                _ => bail!("mie 仅支持 domain.points 粒子状态"),
            };
            let mut eps_mat = vec![0.0_f64; n_sp * n_sp];
            let items: Vec<Value<'v>> = if let Some(list) = ListRef::from_value(mv) {
                list.iter().collect()
            } else {
                vec![mv]
            };
            for item in items {
                let fl = item
                    .downcast_ref::<ForceLawVal>()
                    .ok_or_else(|| anyhow::anyhow!("mie 列表元素须由 force.mie(...) 创建"))?;
                if let ForceLawSpec::Mie { a_id, b_id, eps } = fl.spec {
                    let ia = st
                        .species_ids
                        .iter()
                        .position(|&id| id == a_id)
                        .unwrap_or(0);
                    let ib = st
                        .species_ids
                        .iter()
                        .position(|&id| id == b_id)
                        .unwrap_or(0);
                    if ia < n_sp && ib < n_sp {
                        eps_mat[ia * n_sp + ib] = eps;
                        eps_mat[ib * n_sp + ia] = eps;
                    }
                }
            }
            return Ok(PlanRuleVal {
                rule: RuleDeclSpec::Force {
                    rule_id,
                    target_state_id: st.state_id.clone(),
                    force: ForceRuleKind::Mie { eps_mat },
                },
                scene_id: st.scene_id.clone(),
                ssa: None,
                read_fields: Vec::new(),
                write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
            });
        }
        if let Some(eps) = mie_eps {
            let n_sp = match &st.domain {
                DomainDeclSpec::Points { species, .. } => species.len().max(1),
                _ => bail!("mie_eps 仅支持 domain.points 粒子状态"),
            };
            return Ok(PlanRuleVal {
                rule: RuleDeclSpec::Force {
                    rule_id,
                    target_state_id: st.state_id.clone(),
                    force: ForceRuleKind::Mie {
                        eps_mat: vec![eps.0; n_sp * n_sp],
                    },
                },
                scene_id: st.scene_id.clone(),
                ssa: None,
                read_fields: Vec::new(),
                write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
            });
        }
        if let Some(kv) = coulomb {
            let (k, k_input) = unpack_scalar_or_input(kv, "coulomb")?;
            return Ok(PlanRuleVal {
                rule: RuleDeclSpec::Force {
                    rule_id,
                    target_state_id: st.state_id.clone(),
                    force: ForceRuleKind::Coulomb { k, k_input },
                },
                scene_id: st.scene_id.clone(),
                ssa: None,
                read_fields: Vec::new(),
                write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
            });
        }
        if let Some(gv) = grav_const {
            let (g, g_input) = unpack_scalar_or_input(gv, "grav_const")?;
            return Ok(PlanRuleVal {
                rule: RuleDeclSpec::Force {
                    rule_id,
                    target_state_id: st.state_id.clone(),
                    force: ForceRuleKind::GravConst { g, g_input },
                },
                scene_id: st.scene_id.clone(),
                ssa: None,
                read_fields: Vec::new(),
                write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
            });
        }
        let fn_val = func.ok_or_else(|| {
            anyhow::anyhow!("rule.force 需要提供力函数 `lambda i: ...` 或 gravity=/mie_eps=/coulomb=/grav_const=")
        })?;
        let attrs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
        let ssa = trace_plan_particle_force(fn_val, &st.scene_id, &attrs, eval)?;
        let read_fields = collect_rule_reads(&st.state_id, &ssa);
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Force {
                rule_id,
                target_state_id: st.state_id.clone(),
                force: ForceRuleKind::SymForce,
            },
            scene_id: st.scene_id.clone(),
            ssa: Some(ssa),
            read_fields,
            write_fields: vec![(st.state_id.clone(), "__force".to_owned())],
        })
    }

    /// 显式热浴规则：`rule.thermostat(gas, T=temp, rate=6.0)`（不挂此规则即绝热 NVE）。
    #[allow(non_snake_case)]
    fn thermostat<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        target: Value<'v>,
        #[starlark(require = named)] T: Value<'v>,
        #[starlark(require = named)] rate: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.thermostat(...)")?;
        let st = target
            .downcast_ref::<PlanStateVal>()
            .ok_or_else(|| anyhow::anyhow!("rule.thermostat 第 1 个参数须为 domain.points 状态"))?;
        let (temp, temp_input) = unpack_scalar_or_input(T, "T")?;
        let rule_id = next_rule_id(eval, &st.scene_id, "thermostat")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Thermostat {
                rule_id,
                target_state_id: st.state_id.clone(),
                temp,
                temp_input,
                rate: rate.map(|n| n.0).unwrap_or(6.0),
            },
            scene_id: st.scene_id.clone(),
            ssa: None,
            read_fields: Vec::new(),
            write_fields: vec![(st.state_id.clone(), "__thermostat".to_owned())],
        })
    }

    /// 双边守恒交换律（全阶段快照结算）：`rule.exchange(src, dst, at=..., coeff=...|power=...)`。
    fn exchange<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        src: Value<'v>,
        dst: Value<'v>,
        #[starlark(require = named)] at: Option<Value<'v>>,
        #[starlark(require = named)] coeff: Option<Value<'v>>,
        #[starlark(require = named)] power: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.exchange(...)")?;
        let s = src.downcast_ref::<EnergyEndpointVal>().ok_or_else(|| {
            anyhow::anyhow!(
                "rule.exchange 第 1 个参数须为 kinetic_energy / thermal_energy / scalar_energy"
            )
        })?;
        let d = dst.downcast_ref::<EnergyEndpointVal>().ok_or_else(|| {
            anyhow::anyhow!(
                "rule.exchange 第 2 个参数须为 kinetic_energy / thermal_energy / scalar_energy"
            )
        })?;
        if s.scene_id != d.scene_id {
            bail!(
                "跨场景禁止：rule.exchange 两端分属场景 `{}` 与 `{}`",
                s.scene_id,
                d.scene_id
            );
        }
        let locate = if let Some(av) = at {
            let lv = av
                .downcast_ref::<ExchangeLocateVal>()
                .ok_or_else(|| anyhow::anyhow!("rule.exchange(..., at=...) 须为 cell_at(...)"))?;
            if lv.scene_id != s.scene_id {
                bail!("跨场景禁止：cell_at 属于场景 `{}`", lv.scene_id);
            }
            lv.spec.clone()
        } else {
            ExchangeLocateSpec::Identity
        };
        let (coeff_val, coeff_input) = if let Some(cv) = coeff {
            unpack_scalar_or_input(cv, "coeff")?
        } else {
            (1.0, None)
        };
        // 若提供 `power=lambda a, b: ...`，追踪 2 变量 SSA 功率公式（通道 [0]=a_T, [1]=b_T）
        let ssa = if let Some(pf) = power {
            let chs = vec!["a_T".to_owned(), "b_T".to_owned()];
            let shared = std::sync::Arc::new(std::sync::Mutex::new(
                tutorlang_starlark::SymArena::with_mode_physical(SymRuleMode::SystemRate),
            ));
            let (id_a, id_b) = {
                let mut g = shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
                (
                    g.push_node(SymOp::Channel(0)),
                    g.push_node(SymOp::Channel(1)),
                )
            };
            #[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
            struct ExchSideProxy {
                #[allocative(skip)]
                arena: std::sync::Arc<std::sync::Mutex<tutorlang_starlark::SymArena>>,
                id: u32,
            }
            starlark_simple_value!(ExchSideProxy);
            impl fmt::Display for ExchSideProxy {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "<ExchangeSide>")
                }
            }
            #[starlark_value(type = "exchange_side_proxy")]
            impl<'v> StarlarkValue<'v> for ExchSideProxy {
                fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
                    if attribute == "T" || attribute == "val" {
                        Some(heap.alloc(tutorlang_starlark::SymFieldVal {
                            arena: std::sync::Arc::clone(&self.arena),
                            id: self.id,
                        }))
                    } else {
                        None
                    }
                }
            }
            let pa = eval.heap().alloc(ExchSideProxy {
                arena: std::sync::Arc::clone(&shared),
                id: id_a,
            });
            let pb = eval.heap().alloc(ExchSideProxy {
                arena: std::sync::Arc::clone(&shared),
                id: id_b,
            });
            let _guard = tutorlang_starlark::ActiveTraceGuard::enter(
                std::sync::Arc::clone(&shared),
                s.scene_id.clone(),
                0,
            );
            let out_v = eval
                .eval_function(pf, &[pa, pb], &[])
                .map_err(|e| anyhow::anyhow!("rule.exchange power 函数追踪失败: {e}"))?;
            let out_id = if let Some(sf) = out_v.downcast_ref::<tutorlang_starlark::SymFieldVal>() {
                sf.id
            } else if let Some(res) = tutorlang_starlark::resolve_handle_to_sym_id(out_v, &shared) {
                res?
            } else if let Some(num) = unpack_numeric_or_input(out_v) {
                shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_const(num)
            } else {
                bail!("power 函数必须返回标量表达式，收到 {}", out_v.get_type());
            };
            let g = shared
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            if let Some(ref msg) = g.poisoned_bool {
                bail!("{msg}");
            }
            Some(CompiledSymRule {
                mode: SymRuleMode::SystemRate,
                channel_names: chs,
                param_names: Vec::new(),
                nodes: g.nodes.clone(),
                consts_f64: g.consts_f64.clone(),
                consts: g.consts.clone(),
                update_ids: vec![Some(out_id)],
                ext_resources: g.ext_resources.clone(),
                param_bindings: g.param_bindings.clone(),
            })
        } else {
            None
        };
        let rule_id = next_rule_id(eval, &s.scene_id, "exchange")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Exchange {
                rule_id,
                src: s.spec.clone(),
                dst: d.spec.clone(),
                locate,
                coeff: coeff_val,
                coeff_input,
                has_power_expr: ssa.is_some(),
            },
            scene_id: s.scene_id.clone(),
            ssa,
            read_fields: Vec::new(),
            write_fields: Vec::new(),
        })
    }

    /// 具名接触事件：`hit = rule.contact(gas, mech[piston], restitution=1.0)`。
    fn contact<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        a: Value<'v>,
        b: Value<'v>,
        #[starlark(require = named)] restitution: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.contact(...)")?;
        let st_a = a.downcast_ref::<PlanStateVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.contact 第 1 个参数须为 sc.state(...) 状态句柄")
        })?;
        let b_target = if let Some(br) = b.downcast_ref::<BodyRefVal>() {
            ContactTargetSpec::Body(br.coupling_ref())
        } else if let Some(gv) = b.downcast_ref::<GeomVal>() {
            let node = gv
                .node
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("静态几何缺少可转换的 SceneNode"))?;
            let obs =
                tutorlang_ir::node_to_world_obstacle(node, tutorlang_ir::Transform2D::default())
                    .ok_or_else(|| anyhow::anyhow!("rule.contact 静态几何不支持转换为碰撞障碍"))?;
            ContactTargetSpec::StaticObstacle(obs)
        } else {
            bail!("rule.contact 第 2 个参数须为 mech[body] 或静态几何图元");
        };
        let ctx = ctx_mut(eval)?;
        let hint = ctx.current_bind_hint.clone();
        let builder = ctx
            .scene_plan_builders
            .entry(st_a.scene_id.clone())
            .or_insert_with(|| ScenePlanBuilder {
                scene_id: st_a.scene_id.clone(),
                ..ScenePlanBuilder::default()
            });
        builder.next_rule_seq += 1;
        builder.next_event_seq += 1;
        let rule_id = format!("contact_{}", builder.next_rule_seq);
        let event_id = hint.unwrap_or_else(|| format!("contact_ev_{}", builder.next_event_seq));
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Contact {
                rule_id,
                event_id,
                a_state_id: st_a.state_id.clone(),
                b_target,
                restitution: restitution.map(|n| n.0).unwrap_or(1.0).clamp(0.0, 1.0),
            },
            scene_id: st_a.scene_id.clone(),
            ssa: None,
            read_fields: Vec::new(),
            write_fields: Vec::new(),
        })
    }

    /// 连续场 ↔ 刚体表面载荷界面：`rule.surface_load(wave, mech[bead], pin={...}, sample_offset=cells(1.45), pressure=lambda s: ..., scale=26.0)`。
    #[allow(clippy::too_many_arguments)]
    fn surface_load<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        field: Value<'v>,
        body: Value<'v>,
        #[starlark(require = named)] pin: Option<Value<'v>>,
        #[starlark(require = named)] sample_offset: Option<Value<'v>>,
        #[starlark(require = named)] pressure: Value<'v>,
        #[starlark(require = named)] scale: Option<NumArg>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.surface_load(...)")?;
        let st = field
            .downcast_ref::<PlanStateVal>()
            .ok_or_else(|| anyhow::anyhow!("rule.surface_load 第 1 个参数须为网格场状态句柄"))?;
        let br = body
            .downcast_ref::<BodyRefVal>()
            .ok_or_else(|| anyhow::anyhow!("rule.surface_load 第 2 个参数须为 mech[body]"))?;
        let mut pin_values = Vec::new();
        if let Some(pv) = pin {
            let dict = DictRef::from_value(pv)
                .ok_or_else(|| anyhow::anyhow!("pin 必须是 dict（通道名 → 钉死值）"))?;
            for (k, v) in dict.iter() {
                let ks = k
                    .unpack_str()
                    .ok_or_else(|| anyhow::anyhow!("pin 键须为字符串"))?;
                let nv = unpack_numeric_or_input(v)
                    .ok_or_else(|| anyhow::anyhow!("pin[{ks}] 须为数值"))?;
                pin_values.push((ks.to_owned(), nv));
            }
        }
        let sample_offset_cells = match sample_offset {
            None => 1.45,
            Some(ov) => {
                if let Some(c) = ov.downcast_ref::<CellsOffsetVal>() {
                    c.cells
                } else {
                    bail!("sample_offset 必须使用显式单位 `cells(1.45)`")
                }
            }
        };
        let chs: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
        let ssa = if let Some(s) = pressure.unpack_str() {
            tutorlang_starlark::compile_expr_str_to_sym_rule(s, &chs, SymRuleMode::FieldRate)?
        } else {
            // 单标量 lambda s: ...
            let shared = std::sync::Arc::new(std::sync::Mutex::new(
                tutorlang_starlark::SymArena::with_mode_physical(SymRuleMode::FieldRate),
            ));
            let mut ch_ids = Vec::with_capacity(chs.len());
            {
                let mut g = shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
                for idx in 0..chs.len() {
                    ch_ids.push(g.push_node(SymOp::Channel(idx as u32)));
                }
            }
            #[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
            struct LoadStateProxy {
                #[allocative(skip)]
                arena: std::sync::Arc<std::sync::Mutex<tutorlang_starlark::SymArena>>,
                channel_names: Vec<String>,
                ch_ids: Vec<u32>,
            }
            starlark_simple_value!(LoadStateProxy);
            impl fmt::Display for LoadStateProxy {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "<SurfaceLoadState>")
                }
            }
            #[starlark_value(type = "surface_load_state")]
            impl<'v> StarlarkValue<'v> for LoadStateProxy {
                fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
                    let pos = self.channel_names.iter().position(|c| c == attribute)?;
                    Some(heap.alloc(tutorlang_starlark::SymFieldVal {
                        arena: std::sync::Arc::clone(&self.arena),
                        id: self.ch_ids[pos],
                    }))
                }
            }
            let s_proxy = eval.heap().alloc(LoadStateProxy {
                arena: std::sync::Arc::clone(&shared),
                channel_names: chs.clone(),
                ch_ids,
            });
            let _guard = tutorlang_starlark::ActiveTraceGuard::enter(
                std::sync::Arc::clone(&shared),
                st.scene_id.clone(),
                0,
            );
            let ret = eval
                .eval_function(pressure, &[s_proxy], &[])
                .map_err(|e| anyhow::anyhow!("surface_load pressure 函数追踪失败: {e}"))?;
            let out_id = if let Some(sf) = ret.downcast_ref::<tutorlang_starlark::SymFieldVal>() {
                sf.id
            } else if let Some(res) = tutorlang_starlark::resolve_handle_to_sym_id(ret, &shared) {
                res?
            } else if let Some(num) = unpack_numeric_or_input(ret) {
                shared
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_const(num)
            } else {
                bail!("surface_load load 函数必须返回标量表达式");
            };
            let g = shared
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            if let Some(ref msg) = g.poisoned_bool {
                bail!("{msg}");
            }
            CompiledSymRule {
                mode: SymRuleMode::FieldRate,
                channel_names: chs,
                param_names: Vec::new(),
                nodes: g.nodes.clone(),
                consts_f64: g.consts_f64.clone(),
                consts: g.consts.clone(),
                update_ids: vec![Some(out_id)],
                ext_resources: g.ext_resources.clone(),
                param_bindings: g.param_bindings.clone(),
            }
        };
        let rule_id = next_rule_id(eval, &st.scene_id, "surface_load")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::SurfaceLoad {
                rule_id,
                field_state_id: st.state_id.clone(),
                body: br.coupling_ref(),
                pin_values,
                sample_offset_cells,
                scale: scale.map(|n| n.0).unwrap_or(1.0),
            },
            scene_id: st.scene_id.clone(),
            ssa: Some(ssa),
            read_fields: Vec::new(),
            write_fields: Vec::new(),
        })
    }

    /// 不可压流体复合约束求解器（边界同时驱动投影前壁速掩码与投影后应力归约）。
    #[allow(clippy::too_many_arguments)]
    fn incompressible<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        vel: Value<'v>,
        #[starlark(require = named)] pressure: Value<'v>,
        #[starlark(require = named)] density: Option<NumArg>,
        #[starlark(require = named)] iters: Option<i32>,
        #[starlark(require = named)] predict: Option<Value<'v>>,
        #[starlark(require = named)] boundaries: Option<Value<'v>>,
        #[starlark(require = named)] scalars: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.incompressible(...)")?;
        let vf = vel.downcast_ref::<SymExtFieldVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.incompressible 第 1 个参数须为速度矢量通道（如 flow.vel）")
        })?;
        let pf = pressure
            .downcast_ref::<SymExtFieldVal>()
            .ok_or_else(|| anyhow::anyhow!("pressure 参数须为压力通道（如 flow.p）"))?;
        if vf.state_id != pf.state_id || vf.scene_id != pf.scene_id {
            bail!("incompressible 的速度通道与压力通道必须属于同一网格场状态");
        }
        let rho = density.map(|n| n.0).unwrap_or(1.0);
        if !rho.is_finite() || rho <= 0.0 {
            bail!("incompressible 的 density 必须为有限正数");
        }
        let predict_ops = if let Some(pv) = predict {
            let po = pv.downcast_ref::<FluidPredictOpVal>().ok_or_else(|| {
                anyhow::anyhow!("predict 须由 diffuse/advect/vorticity_confinement/plan.split 组合")
            })?;
            po.ops.clone()
        } else {
            Vec::new()
        };
        let mut b_specs = Vec::new();
        if let Some(bv) = boundaries {
            let list = ListRef::from_value(bv)
                .ok_or_else(|| anyhow::anyhow!("boundaries 须为 inlet/no_slip 列表"))?;
            for item in list.iter() {
                let fb = item.downcast_ref::<FluidBoundaryVal>().ok_or_else(|| {
                    anyhow::anyhow!("boundaries 元素须为 inlet(...) 或 no_slip(...)")
                })?;
                b_specs.push(fb.spec.clone());
            }
        }
        let mut advect_scalars: Vec<(String, f64)> = Vec::new();
        if let Some(sv) = scalars
            && !sv.is_none()
        {
            let list = ListRef::from_value(sv)
                .ok_or_else(|| anyhow::anyhow!("scalars 须为通道名或 (通道名, damping) 列表"))?;
            for item in list.iter() {
                if let Some(s) = item.unpack_str() {
                    advect_scalars.push((s.to_owned(), 1.0));
                } else if let Some(tup) = TupleRef::from_value(item) {
                    let c = tup.content();
                    if c.len() == 2
                        && let Some(s) = c[0].unpack_str()
                        && let Some(d) = unpack_numeric_or_input(c[1])
                    {
                        advect_scalars.push((s.to_owned(), d.clamp(0.0, 1.0)));
                    } else {
                        bail!("scalars 元组须为 (通道名, damping)");
                    }
                } else {
                    bail!("scalars 元素须为字符串或 (通道名, damping) 元组");
                }
            }
        }
        let rule_id = next_rule_id(eval, &vf.scene_id, "incompressible")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::Incompressible {
                rule_id,
                field_state_id: vf.state_id.clone(),
                vel_channel: vf.channel_name.clone(),
                pressure_channel: pf.channel_name.clone(),
                density: rho,
                iters: iters.unwrap_or(32).clamp(4, 256) as u32,
                predict_ops,
                boundaries: b_specs,
                advect_scalars,
            },
            scene_id: vf.scene_id.clone(),
            ssa: None,
            read_fields: vec![(vf.state_id.clone(), vf.channel_name.clone())],
            write_fields: vec![
                (vf.state_id.clone(), vf.channel_name.clone()),
                (pf.state_id.clone(), pf.channel_name.clone()),
            ],
        })
    }

    /// 刚体动力学与关节约束求解器：`rule.rigid_dynamics(mech, joints=[...], substeps=1)`。
    fn rigid_dynamics<'v>(
        #[starlark(this)] _this: &RuleModuleVal,
        target: Value<'v>,
        #[starlark(require = named)] joints: Option<Value<'v>>,
        #[starlark(require = named)] substeps: Option<i32>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<PlanRuleVal> {
        forbid_in_trace_sandbox("rule.rigid_dynamics(...)")?;
        let st = target.downcast_ref::<PlanStateVal>().ok_or_else(|| {
            anyhow::anyhow!("rule.rigid_dynamics 第 1 个参数须为 domain.bodies 状态")
        })?;
        let mut j_specs: Vec<JointDeclSpec> = Vec::new();
        if let Some(jv) = joints {
            let list = ListRef::from_value(jv)
                .ok_or_else(|| anyhow::anyhow!("joints 须为 joint.* 列表"))?;
            for item in list.iter() {
                let j = item
                    .downcast_ref::<JointDeclVal>()
                    .ok_or_else(|| anyhow::anyhow!("joints 列表元素必须由 joint.* 创建"))?;
                j_specs.push(j.spec.clone());
            }
        }
        let rule_id = next_rule_id(eval, &st.scene_id, "rigid")?;
        Ok(PlanRuleVal {
            rule: RuleDeclSpec::RigidDynamics {
                rule_id,
                body_state_id: st.state_id.clone(),
                joints: j_specs,
                substeps: substeps.unwrap_or(1).clamp(1, 32) as u32,
            },
            scene_id: st.scene_id.clone(),
            ssa: None,
            read_fields: Vec::new(),
            write_fields: vec![(st.state_id.clone(), "__bodies".to_owned())],
        })
    }
}

#[starlark_value(type = "rule_module")]
impl<'v> StarlarkValue<'v> for RuleModuleVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("rule_module", rule_module_methods);
        Some(RES.methods())
    }
}

// =============================================================================
// 4. 场景入口：sc.input / sc.state(domain.*) / sc.evolve + 静态校验器
// =============================================================================

/// `sc.input(init, min=..., max=..., step=..., label=...)`：声明外生输入（同时支持数值热更与非数值 UI）。
pub fn emit_plan_input<'v>(
    scene_ref: &EntityRef,
    init: Value<'v>,
    min: Option<NumArg>,
    max: Option<NumArg>,
    step: Option<NumArg>,
    label: Option<&str>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<SymInputVal> {
    forbid_in_trace_sandbox("sc.input(...)")?;
    if scene_ref.kind != "scene" {
        bail!("sc.input(...) 只能在 scene 容器上调用");
    }
    let json_val = starlark_to_json(init)?;
    let numeric_init = json_val.as_f64().filter(|v| v.is_finite());
    let ctx = ctx_mut(eval)?;
    let hint = ctx.current_bind_hint.clone();
    let builder = ctx
        .scene_plan_builders
        .entry(scene_ref.id.clone())
        .or_insert_with(|| ScenePlanBuilder {
            scene_id: scene_ref.id.clone(),
            ..ScenePlanBuilder::default()
        });
    let input_id = hint.unwrap_or_else(|| format!("input_{}", builder.inputs.len() + 1));
    if builder.inputs.iter().any(|i| i.input_id == input_id) {
        bail!(
            "场景 `{}` 重复声明了同名 sc.input `{input_id}`",
            scene_ref.id
        );
    }
    let display_val = json_val.to_string();
    builder.inputs.push(InputDeclSpec {
        input_id: input_id.clone(),
        scene_id: scene_ref.id.clone(),
        init: json_val,
        numeric_init,
        min: min.map(|n| n.0),
        max: max.map(|n| n.0),
        step: step.map(|n| n.0),
        label: label.map(str::to_owned),
    });
    Ok(SymInputVal {
        input_id,
        scene_id: scene_ref.id.clone(),
        numeric_init,
        display_val,
    })
}

/// `sc.state(domain.*, **channels)`：声明纯内生自由度状态（零演化逻辑）。
pub fn emit_plan_state<'v>(
    scene_ref: &EntityRef,
    domain: &DomainSpecVal,
    named_channels: Vec<(String, Value<'v>)>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<PlanStateVal> {
    forbid_in_trace_sandbox("sc.state(domain.*, ...)")?;
    if scene_ref.kind != "scene" {
        bail!("sc.state(...) 只能在 scene 容器上调用");
    }
    let scene_id = scene_ref.id.clone();
    let state_id = {
        let ctx = ctx_mut(eval)?;
        let hint = ctx.current_bind_hint.clone();
        let builder = ctx
            .scene_plan_builders
            .entry(scene_id.clone())
            .or_insert_with(|| ScenePlanBuilder {
                scene_id: scene_id.clone(),
                ..ScenePlanBuilder::default()
            });
        let id = hint.unwrap_or_else(|| format!("state_{}", builder.states.len() + 1));
        if builder.states.iter().any(|s| s.state_id == id) {
            bail!("场景 `{scene_id}` 重复声明了同名 sc.state `{id}`");
        }
        id
    };

    let mut domain_spec = domain.spec.clone();
    let mut channels = Vec::new();
    let mut init_ssas: Vec<(String, CompiledSymRule)> = Vec::new();
    let mut channel_bounds: HashMap<String, [Option<f64>; 2]> = HashMap::new();
    let mut channel_edges: HashMap<String, PlanEdgeMode> = HashMap::new();

    for (k, v) in named_channels {
        if k == "bounds" {
            let dict = DictRef::from_value(v).ok_or_else(|| {
                anyhow::anyhow!("sc.state(..., bounds=...) 须为 {{channel: (lo, hi)}} 字典")
            })?;
            for (bk, bv) in dict.iter() {
                let bname = bk
                    .unpack_str()
                    .ok_or_else(|| anyhow::anyhow!("bounds 键须为通道名字符串"))?;
                let tup = TupleRef::from_value(bv)
                    .ok_or_else(|| anyhow::anyhow!("bounds[\"{bname}\"] 须为 (lo, hi) 二元组"))?;
                let c = tup.content();
                if c.len() != 2 {
                    bail!("bounds[\"{bname}\"] 须为 (lo, hi) 二元组");
                }
                let lo =
                    if c[0].is_none() {
                        None
                    } else {
                        Some(unpack_numeric_or_input(c[0]).ok_or_else(|| {
                            anyhow::anyhow!("bounds[\"{bname}\"][0] 须为数值或 None")
                        })?)
                    };
                let hi =
                    if c[1].is_none() {
                        None
                    } else {
                        Some(unpack_numeric_or_input(c[1]).ok_or_else(|| {
                            anyhow::anyhow!("bounds[\"{bname}\"][1] 须为数值或 None")
                        })?)
                    };
                channel_bounds.insert(bname.to_owned(), [lo, hi]);
            }
            continue;
        }
        if k == "edges" {
            if let Some(es) = v.unpack_str()
                && let DomainDeclSpec::Grid {
                    ref mut default_edge,
                    ..
                } = domain_spec
            {
                *default_edge = parse_edge_mode(es)?;
                continue;
            }
            if let Some(dict) = DictRef::from_value(v) {
                for (ek, ev) in dict.iter() {
                    let ename = ek
                        .unpack_str()
                        .ok_or_else(|| anyhow::anyhow!("edges 字典键须为通道名字符串"))?;
                    let mode = if let Some(es) = ev.unpack_str() {
                        parse_edge_mode(es)?
                    } else if let Some(num) = unpack_numeric_or_input(ev) {
                        PlanEdgeMode::Dirichlet { value: num }
                    } else {
                        bail!("edges[\"{ename}\"] 须为 \"clamp\" / \"periodic\" 或固定边界数值");
                    };
                    channel_edges.insert(ename.to_owned(), mode);
                }
                continue;
            }
            bail!("edges 参数须为边界字符串或 {{channel: mode_or_value}} 字典");
        }
        let is_edge_channel =
            matches!(domain_spec, DomainDeclSpec::Graph { .. }) && k.starts_with("edge_");
        if let Some(uk) = v.downcast_ref::<UnknownInitVal>() {
            channels.push(StateChannelDecl {
                name: k,
                kind: ChannelKindSpec::Scalar,
                write_policy: ChannelWritePolicy::SolverUnknown,
                init_values: vec![uk.init],
                edge_mode: None,
                has_init_fn: false,
                bounds: None,
                is_edge_channel,
            });
        } else if let Some(tup) = TupleRef::from_value(v) {
            let c = tup.content();
            let kind = match c.len() {
                2 => ChannelKindSpec::Vec2,
                3 => ChannelKindSpec::Vec3,
                _ => bail!("通道 `{k}` 元组长度必须为 2 (Vec2) 或 3 (Vec3)"),
            };
            let mut vals = Vec::with_capacity(c.len());
            for item in c {
                let nv = unpack_numeric_or_input(*item)
                    .ok_or_else(|| anyhow::anyhow!("通道 `{k}` 向量初值必须为有限数值"))?;
                vals.push(nv);
            }
            channels.push(StateChannelDecl {
                name: k,
                kind,
                write_policy: ChannelWritePolicy::Normal,
                init_values: vals,
                edge_mode: None,
                has_init_fn: false,
                bounds: None,
                is_edge_channel,
            });
        } else if let Some(num) = unpack_numeric_or_input(v) {
            channels.push(StateChannelDecl {
                name: k,
                kind: ChannelKindSpec::Scalar,
                write_policy: ChannelWritePolicy::Normal,
                init_values: vec![num],
                edge_mode: None,
                has_init_fn: false,
                bounds: None,
                is_edge_channel,
            });
        } else if v.get_type() == "function" {
            let ssa = trace_plan_field_init_fn(eval, v, &scene_id, &k)?;
            init_ssas.push((k.clone(), ssa));
            channels.push(StateChannelDecl {
                name: k,
                kind: ChannelKindSpec::Scalar,
                write_policy: ChannelWritePolicy::Normal,
                init_values: vec![0.0],
                edge_mode: None,
                has_init_fn: true,
                bounds: None,
                is_edge_channel,
            });
        } else {
            bail!(
                "sc.state 通道 `{k}` 的初值必须是数值、2/3 元组、unknown(...) 或 `lambda g: ...`，收到 {}",
                v.get_type()
            );
        }
    }

    // Graph 域自动补齐内建节点/边通道（x, y, z, fixed, rest_len 以及 node/edge 上声明的全部属性键）
    if let DomainDeclSpec::Graph { nodes, edges, .. } = &domain_spec {
        let mut ensure_ch = |name: &str, is_edge: bool, default_val: f64| {
            if !channels
                .iter()
                .any(|c| c.name == name && c.is_edge_channel == is_edge)
            {
                channels.push(StateChannelDecl {
                    name: name.to_owned(),
                    kind: ChannelKindSpec::Scalar,
                    write_policy: ChannelWritePolicy::Normal,
                    init_values: vec![default_val],
                    edge_mode: None,
                    has_init_fn: false,
                    bounds: None,
                    is_edge_channel: is_edge,
                });
            }
        };
        for builtin in ["x", "y", "z", "fixed"] {
            ensure_ch(builtin, false, 0.0);
        }
        for n in nodes {
            for k in n.attrs.keys() {
                ensure_ch(k, false, 0.0);
            }
        }
        ensure_ch("rest_len", true, 1.0);
        for e in edges {
            for k in e.attrs.keys() {
                ensure_ch(k, true, 1.0);
            }
        }
    }
    for ch in &mut channels {
        if let Some(&br) = channel_bounds.get(&ch.name) {
            ch.bounds = Some(br);
        }
        if let Some(&em) = channel_edges.get(&ch.name) {
            ch.edge_mode = Some(em);
        }
    }

    let decl = SimStateDeclSpec {
        state_id: state_id.clone(),
        scene_id: scene_id.clone(),
        domain: domain_spec.clone(),
        channels: channels.clone(),
    };
    let ctx = ctx_mut(eval)?;
    let builder = ctx
        .scene_plan_builders
        .entry(scene_id.clone())
        .or_insert_with(|| ScenePlanBuilder {
            scene_id: scene_id.clone(),
            ..ScenePlanBuilder::default()
        });
    builder.states.push(decl);
    for (ch_name, ssa) in init_ssas {
        builder.init_ssas.insert((state_id.clone(), ch_name), ssa);
    }
    Ok(PlanStateVal {
        state_id,
        scene_id,
        domain: domain_spec,
        channels,
        species_ids: domain.species_ids.clone(),
    })
}

/// `sc.evolve(plan_or_rule, dt=1/60)`：唯一静态校验与原子安装入口。
pub fn emit_plan_evolve<'v>(
    scene_ref: &EntityRef,
    plan_val: Value<'v>,
    dt: Option<NumArg>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<()> {
    forbid_in_trace_sandbox("sc.evolve(...)")?;
    if scene_ref.kind != "scene" {
        bail!("sc.evolve(...) 只能在 scene 容器上调用");
    }
    let dt_val = dt.map(|n| n.0).unwrap_or(1.0 / 60.0);
    if !dt_val.is_finite() || dt_val <= 0.0 {
        bail!("sc.evolve(..., dt={dt_val}) 的 dt 必须为有限正数");
    }
    let (plan_root, raw_rules) = unpack_plan_item(plan_val)?;
    let scene_id = scene_ref.id.clone();

    let ctx = ctx_mut(eval)?;
    if ctx.scene_plans.contains_key(&scene_id) {
        bail!("场景 `{scene_id}` 禁止重复调用 `sc.evolve(...)` 安装多份推进计划");
    }
    let builder = ctx
        .scene_plan_builders
        .entry(scene_id.clone())
        .or_insert_with(|| ScenePlanBuilder {
            scene_id: scene_id.clone(),
            ..ScenePlanBuilder::default()
        })
        .clone();

    // 1. 规则去重、接触事件去重、跨场景拦截
    let mut seen_rule_ids = HashSet::new();
    let mut seen_contact_events = HashSet::new();
    let mut rule_map: HashMap<String, PlanRuleVal> = HashMap::new();
    let mut rule_specs: Vec<RuleDeclSpec> = Vec::new();
    let mut rule_ssas: HashMap<String, CompiledSymRule> = HashMap::new();

    for r in raw_rules {
        if r.scene_id != scene_id {
            bail!(
                "跨场景禁止：规则 `{}` 属于场景 `{}`，不能安装到场景 `{scene_id}`",
                r.rule.rule_id(),
                r.scene_id
            );
        }
        let rid = r.rule.rule_id().to_owned();
        if !seen_rule_ids.insert(rid.clone()) {
            bail!("禁止重复安装同一规则实例 `{rid}`");
        }
        if let RuleDeclSpec::Contact { ref event_id, .. } = r.rule
            && !seen_contact_events.insert(event_id.clone())
        {
            bail!("禁止重复安装同一接触事件实例 `{event_id}`");
        }
        if let Some(ref ssa) = r.ssa {
            rule_ssas.insert(rid.clone(), ssa.clone());
        }
        rule_specs.push(r.rule.clone());
        rule_map.insert(rid, r);
    }

    // 2. 校验 unknown 通道写保护（只有 Incompressible 求解器自身可写 pressure unknown 通道）
    let mut unknown_channels: HashSet<(String, String)> = HashSet::new();
    let mut state_map: HashMap<String, &SimStateDeclSpec> = HashMap::new();
    for st in &builder.states {
        state_map.insert(st.state_id.clone(), st);
        for ch in &st.channels {
            if ch.write_policy == ChannelWritePolicy::SolverUnknown {
                unknown_channels.insert((st.state_id.clone(), ch.name.clone()));
            }
        }
    }
    for r in rule_map.values() {
        if matches!(r.rule, RuleDeclSpec::Incompressible { .. }) {
            continue;
        }
        for wf in &r.write_fields {
            if unknown_channels.contains(wf) {
                bail!(
                    "外部规则 `{}` 禁止写入约束求解器独占通道 `unknown` (`{}.{}`)",
                    r.rule.rule_id(),
                    wf.0,
                    wf.1
                );
            }
        }
    }

    // 3. 递归校验 `plan.group` 内的合法双写与禁止混合 step/rate 交叉读写
    fn validate_plan_node(
        node: &PlanNodeSpec,
        rule_map: &HashMap<String, PlanRuleVal>,
    ) -> Result<()> {
        match node {
            PlanNodeSpec::Rule { .. } => Ok(()),
            PlanNodeSpec::Substep { child, .. } => validate_plan_node(child, rule_map),
            PlanNodeSpec::Split { children } => {
                for c in children {
                    validate_plan_node(c, rule_map)?;
                }
                Ok(())
            }
            PlanNodeSpec::Group { children, .. } => {
                let mut rate_writes: HashSet<(String, String)> = HashSet::new();
                let mut rate_reads: HashSet<(String, String)> = HashSet::new();
                let mut step_writes: HashSet<(String, String)> = HashSet::new();
                let mut step_reads: HashSet<(String, String)> = HashSet::new();
                let mut exclusive_writes: HashSet<(String, String)> = HashSet::new();

                for c in children {
                    validate_plan_node(c, rule_map)?;
                    if let PlanNodeSpec::Rule { rule_id } = c
                        && let Some(rv) = rule_map.get(rule_id)
                    {
                        match &rv.rule {
                            RuleDeclSpec::Rate { .. } => {
                                for wf in &rv.write_fields {
                                    rate_writes.insert(wf.clone());
                                }
                                for rf in &rv.read_fields {
                                    rate_reads.insert(rf.clone());
                                }
                            }
                            RuleDeclSpec::Step { .. } => {
                                for wf in &rv.write_fields {
                                    if !step_writes.insert(wf.clone()) {
                                        bail!(
                                            "plan.group 内禁止多条 rule.step 同时写通道 `{}.{}`，请改用 plan.split",
                                            wf.0,
                                            wf.1
                                        );
                                    }
                                }
                                for rf in &rv.read_fields {
                                    step_reads.insert(rf.clone());
                                }
                            }
                            RuleDeclSpec::Incompressible { .. }
                            | RuleDeclSpec::RigidDynamics { .. } => {
                                for wf in &rv.write_fields {
                                    if !exclusive_writes.insert(wf.clone()) {
                                        bail!(
                                            "plan.group 内禁止多条独占求解器同时写 `{}.{}`",
                                            wf.0,
                                            wf.1
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // 禁止 step 与 rate 写同一通道，且禁止 step 与 rate 在同一 group 内交叉读写
                for sw in &step_writes {
                    if rate_writes.contains(sw) {
                        bail!(
                            "plan.group 内禁止 rule.step 与 rule.rate 同时写通道 `{}.{}`，请显式使用 plan.split",
                            sw.0,
                            sw.1
                        );
                    }
                    if rate_reads.contains(sw) {
                        bail!(
                            "plan.group 内禁止混合交叉读写：rule.step 写 `{}.{}` 且同组 rule.rate 读取它，请显式使用 plan.split",
                            sw.0,
                            sw.1
                        );
                    }
                }
                for rw in &rate_writes {
                    if step_reads.contains(rw) {
                        bail!(
                            "plan.group 内禁止混合交叉读写：rule.rate 写 `{}.{}` 且同组 rule.step 读取它，请显式使用 plan.split",
                            rw.0,
                            rw.1
                        );
                    }
                }
                Ok(())
            }
        }
    }
    validate_plan_node(&plan_root, &rule_map)?;

    // 4. 为符合条件的 Grid 规则预编译 WGSL（无 ReadExt/SampleExt）
    let mut wgsl_rules = HashMap::new();
    for (rid, rv) in &rule_map {
        if let RuleDeclSpec::Rate {
            target_state_id, ..
        }
        | RuleDeclSpec::Step {
            target_state_id, ..
        } = &rv.rule
            && let Some(st) = state_map.get(target_state_id)
            && let DomainDeclSpec::Grid {
                dims, default_edge, ..
            } = st.domain
            && let Some(ssa) = rv.ssa.as_ref()
            && ssa.ext_resources.is_empty()
        {
            let is_3d = dims[2] > 1;
            let sym_int = match &rv.rule {
                RuleDeclSpec::Step { .. } => RuleIntegrator::Step,
                RuleDeclSpec::Rate { integrator, .. } => match integrator {
                    PlanIntegrator::Step => RuleIntegrator::Step,
                    PlanIntegrator::Euler => RuleIntegrator::Euler,
                    PlanIntegrator::Rk2 | PlanIntegrator::Rk45 => RuleIntegrator::Rk2,
                },
                _ => RuleIntegrator::Rk2,
            };
            let edges: Vec<EdgeMode> = st
                .channels
                .iter()
                .map(|c| plan_edge_to_sym(c.edge_mode.unwrap_or(default_edge)))
                .collect();
            let bounds: Vec<Option<[f32; 2]>> = st
                .channels
                .iter()
                .map(|c| {
                    c.bounds.map(|[lo, hi]| {
                        [
                            lo.map(|v| v as f32).unwrap_or(f32::NEG_INFINITY),
                            hi.map(|v| v as f32).unwrap_or(f32::INFINITY),
                        ]
                    })
                })
                .collect();
            if let Ok(wgsl) = compile_sym_rule_to_wgsl(ssa, is_3d, sym_int, &edges, &bounds) {
                wgsl_rules.insert(rid.clone(), wgsl);
            }
        }
    }

    let spec = ScenePlanSpec {
        scene_id: scene_id.clone(),
        dt: dt_val,
        inputs: builder.inputs,
        states: builder.states,
        rules: rule_specs,
        plan: Some(plan_root),
        measures: builder.measures,
    };
    ctx.scene_plans.insert(
        scene_id,
        CompiledScenePlan {
            spec,
            rule_ssas,
            init_ssas: builder.init_ssas,
            measure_ssas: builder.measure_ssas,
            measure_vs_ssas: builder.measure_vs_ssas,
            wgsl_rules,
        },
    );
    Ok(())
}

/// 会话定案校验（供 `eval_all` 与流式 `finish` 共同调用）：
/// - 将在 `sc.evolve(...)` 之后才声明的 `measure(...)` 合并进 `CompiledScenePlan`；
/// - 校验所有引用 `ContactEvent` 的测量都对应已安装的 `rule.contact` 事件（观测未安装事件立即报错）。
pub fn finalize_scene_plans(ctx: &mut crate::runtime::DslContext) -> Result<()> {
    for (scene_id, builder) in &ctx.scene_plan_builders {
        if let Some(compiled) = ctx.scene_plans.get_mut(scene_id) {
            // 同步 evolve 之后追加的 inputs / states / measures / measure_ssas
            for m in &builder.measures {
                if !compiled
                    .spec
                    .measures
                    .iter()
                    .any(|x| x.measure_id == m.measure_id)
                {
                    compiled.spec.measures.push(m.clone());
                }
            }
            for (k, v) in &builder.measure_ssas {
                compiled
                    .measure_ssas
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            for (k, v) in &builder.measure_vs_ssas {
                compiled
                    .measure_vs_ssas
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
            let installed_events: HashSet<&str> = compiled
                .spec
                .rules
                .iter()
                .filter_map(|r| match r {
                    RuleDeclSpec::Contact { event_id, .. } => Some(event_id.as_str()),
                    _ => None,
                })
                .collect();
            for m in &compiled.spec.measures {
                if let PlanMeasureSource::ContactEvent { ref event_id } = m.source
                    && !installed_events.contains(event_id.as_str())
                {
                    bail!(
                        "测量 `{}` 引用了未安装到 `sc.evolve(...)` 的接触事件 `{event_id}`",
                        m.measure_id
                    );
                }
            }
        } else {
            // 未调用 sc.evolve 的场景，仍禁止观测未安装接触事件
            for m in &builder.measures {
                if let PlanMeasureSource::ContactEvent { ref event_id } = m.source {
                    bail!(
                        "测量 `{}` 引用了未安装到 `sc.evolve(...)` 的接触事件 `{event_id}`",
                        m.measure_id
                    );
                }
            }
        }
    }
    Ok(())
}

// =============================================================================
// 5. 全局纯值构造辅助注册 & OnceLock<FrozenModule> 内嵌教学菜谱 prelude
// =============================================================================

#[starlark_module]
pub fn register_plan_globals(builder: &mut GlobalsBuilder) {
    const domain: DomainModuleVal = DomainModuleVal;
    const rule: RuleModuleVal = RuleModuleVal;
    const plan: PlanModuleVal = PlanModuleVal;

    fn unknown(init: NumArg) -> anyhow::Result<UnknownInitVal> {
        Ok(UnknownInitVal { init: init.0 })
    }

    fn cells(n: NumArg) -> anyhow::Result<CellsOffsetVal> {
        if !n.0.is_finite() || n.0 <= 0.0 {
            bail!("cells(n) 必须为有限正数");
        }
        Ok(CellsOffsetVal { cells: n.0 })
    }

    fn kinetic_energy<'v>(target: Value<'v>) -> anyhow::Result<EnergyEndpointVal> {
        let st = target
            .downcast_ref::<PlanStateVal>()
            .ok_or_else(|| anyhow::anyhow!("kinetic_energy(gas) 需要传入 domain.points 状态"))?;
        if !matches!(st.domain, DomainDeclSpec::Points { .. }) {
            bail!("kinetic_energy(...) 仅支持 domain.points 粒子状态");
        }
        Ok(EnergyEndpointVal {
            spec: EnergyEndpointSpec::KineticEnergy {
                state_id: st.state_id.clone(),
            },
            scene_id: st.scene_id.clone(),
        })
    }

    fn thermal_energy<'v>(
        field: Value<'v>,
        #[starlark(require = named)] cv_density: NumArg,
    ) -> anyhow::Result<EnergyEndpointVal> {
        let ef = field.downcast_ref::<SymExtFieldVal>().ok_or_else(|| {
            anyhow::anyhow!("thermal_energy(heat.T, cv_density=...) 须传入网格场通道")
        })?;
        if !ef.is_grid {
            bail!("thermal_energy(...) 仅支持 domain.grid 场通道");
        }
        if !cv_density.0.is_finite() || cv_density.0 <= 0.0 {
            bail!("thermal_energy 的 cv_density 必须为有限正数");
        }
        Ok(EnergyEndpointVal {
            spec: EnergyEndpointSpec::ThermalEnergy {
                state_id: ef.state_id.clone(),
                channel: ef.channel_name.clone(),
                cv_density: cv_density.0,
            },
            scene_id: ef.scene_id.clone(),
        })
    }

    fn scalar_energy<'v>(
        field: Value<'v>,
        #[starlark(require = named)] capacity: Option<NumArg>,
    ) -> anyhow::Result<EnergyEndpointVal> {
        let ef = field
            .downcast_ref::<SymExtFieldVal>()
            .ok_or_else(|| anyhow::anyhow!("scalar_energy(state.ch) 须传入状态通道"))?;
        let cap = capacity.map(|n| n.0).unwrap_or(1.0);
        if !cap.is_finite() || cap <= 0.0 {
            bail!("scalar_energy 的 capacity 必须为有限正数");
        }
        Ok(EnergyEndpointVal {
            spec: EnergyEndpointSpec::ScalarChannel {
                state_id: ef.state_id.clone(),
                channel: ef.channel_name.clone(),
                capacity: cap,
            },
            scene_id: ef.scene_id.clone(),
        })
    }

    fn cell_at<'v>(
        grid: Value<'v>,
        pos: Value<'v>,
        #[starlark(require = named)] oob: Option<&str>,
    ) -> anyhow::Result<ExchangeLocateVal> {
        let g = grid
            .downcast_ref::<PlanStateVal>()
            .ok_or_else(|| anyhow::anyhow!("cell_at 第 1 个参数须为 domain.grid 状态"))?;
        let p = pos
            .downcast_ref::<SymExtFieldVal>()
            .ok_or_else(|| anyhow::anyhow!("cell_at 第 2 个参数须为 gas.pos"))?;
        if g.scene_id != p.scene_id {
            bail!("跨场景禁止：cell_at 的网格与粒子分属不同场景");
        }
        let oob_mode = match oob.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("none") => ExchangeOobMode::None,
            Some("clamp") => ExchangeOobMode::Clamp,
            Some("periodic") => ExchangeOobMode::Periodic,
            Some(other) => {
                bail!("cell_at(..., oob=...) 仅支持 none / clamp / periodic，收到 `{other}`")
            }
        };
        Ok(ExchangeLocateVal {
            spec: ExchangeLocateSpec::CellAt {
                grid_state_id: g.state_id.clone(),
                points_state_id: p.state_id.clone(),
                oob_mode,
            },
            scene_id: g.scene_id.clone(),
        })
    }

    fn pressure_load() -> anyhow::Result<TractionModelVal> {
        Ok(TractionModelVal {
            spec: TractionModelSpec::PressureLoad,
        })
    }

    fn newtonian<'v>(
        #[starlark(require = named)] mu: Value<'v>,
    ) -> anyhow::Result<TractionModelVal> {
        let (val, mu_input) = unpack_scalar_or_input(mu, "mu")?;
        if val < 0.0 {
            bail!("newtonian(mu=...) 的黏度系数不能为负");
        }
        Ok(TractionModelVal {
            spec: TractionModelSpec::Newtonian { mu: val, mu_input },
        })
    }

    fn inlet<'v>(
        side: &str,
        #[starlark(require = named)] velocity: Option<Value<'v>>,
    ) -> anyhow::Result<FluidBoundaryVal> {
        let (vel, input_vel) = match velocity {
            Some(v) if !v.is_none() => unpack_vec3_with_inputs(v, "velocity")?,
            _ => ([0.0; 3], [None, None, None]),
        };
        Ok(FluidBoundaryVal {
            spec: FluidBoundarySpec::Inlet {
                side: side.to_owned(),
                velocity: vel,
                input_vel,
            },
        })
    }

    fn no_slip<'v>(
        target: Value<'v>,
        #[starlark(require = named)] traction: Option<Value<'v>>,
    ) -> anyhow::Result<FluidBoundaryVal> {
        if let Some(br) = target.downcast_ref::<BodyRefVal>() {
            let tm = match traction {
                Some(tv) => tv
                    .downcast_ref::<TractionModelVal>()
                    .ok_or_else(|| {
                        anyhow::anyhow!("traction 须为 pressure_load() 或 newtonian(mu=...)")
                    })?
                    .spec
                    .clone(),
                None => TractionModelSpec::PressureLoad,
            };
            return Ok(FluidBoundaryVal {
                spec: FluidBoundarySpec::NoSlipBody {
                    body: br.coupling_ref(),
                    traction: tm,
                },
            });
        }
        if let Some(gv) = target.downcast_ref::<GeomVal>() {
            let node = gv
                .node
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("静态几何缺少可转换的 SceneNode"))?;
            let obs =
                tutorlang_ir::node_to_world_obstacle(node, tutorlang_ir::Transform2D::default())
                    .ok_or_else(|| anyhow::anyhow!("no_slip 静态几何无法转换为障碍体"))?;
            return Ok(FluidBoundaryVal {
                spec: FluidBoundarySpec::NoSlipStatic { obstacle: obs },
            });
        }
        bail!("no_slip 目标须为静态几何图元或 mech[body]")
    }

    fn diffuse<'v>(
        _vel: Value<'v>,
        #[starlark(require = named)] nu: Value<'v>,
    ) -> anyhow::Result<FluidPredictOpVal> {
        let (val, nu_input) = unpack_scalar_or_input(nu, "nu")?;
        Ok(FluidPredictOpVal {
            ops: vec![FluidPredictOpSpec::Diffuse { nu: val, nu_input }],
        })
    }

    fn advect<'v>(
        _vel: Value<'v>,
        #[starlark(require = named)] damping: Option<NumArg>,
    ) -> anyhow::Result<FluidPredictOpVal> {
        Ok(FluidPredictOpVal {
            ops: vec![FluidPredictOpSpec::Advect {
                damping: damping.map(|n| n.0).unwrap_or(1.0),
            }],
        })
    }

    fn vorticity_confinement<'v>(
        _vel: Value<'v>,
        #[starlark(require = named)] strength: NumArg,
    ) -> anyhow::Result<FluidPredictOpVal> {
        Ok(FluidPredictOpVal {
            ops: vec![FluidPredictOpSpec::VorticityConfinement {
                strength: strength.0,
            }],
        })
    }
}

/// 随版本内嵌的纯 `.star` 教学菜谱源码（经 `OnceLock<FrozenModule>` 全局编译一次，只读挂底，零 `load` 依赖）。
const PLAN_PRELUDE_STAR: &str = r#"
def fluid_2d(flow, nu=0.0025, density=1.0, inflow=None, vorticity=0.0, iters=32, boundaries=None, scalars=None):
    ops = [diffuse(flow.vel, nu=nu), advect(flow.vel)]
    if vorticity > 0.0:
        ops.append(vorticity_confinement(flow.vel, strength=vorticity))
    pred = ops[0]
    for op in ops[1:]:
        pred = plan.split(pred, op)
    bnds = []
    if inflow != None:
        bnds.append(inlet("xmin", velocity=inflow))
    if boundaries != None:
        for b in boundaries:
            bnds.append(b)
    return rule.incompressible(
        flow.vel,
        pressure=flow.p,
        density=density,
        iters=iters,
        predict=pred,
        boundaries=bnds,
        scalars=scalars,
    )

fluid_3d = fluid_2d
"#;

static PLAN_PRELUDE: OnceLock<FrozenModule> = OnceLock::new();

/// 获取全局冻结的只读 `.star` 教学菜谱 prelude（仅编译一次，不污染会话命令与用户行号）。
pub fn plan_prelude_module(globals: &Globals) -> &'static FrozenModule {
    PLAN_PRELUDE.get_or_init(|| {
        let ast = AstModule::parse(
            "<tutorlang-prelude>",
            PLAN_PRELUDE_STAR.to_owned(),
            &tutor_dialect(),
        )
        .expect("builtin plan prelude must parse");
        Module::with_temp_heap(|module| {
            {
                let mut eval = Evaluator::new(&module);
                eval.eval_module(ast, globals)
                    .expect("builtin plan prelude must evaluate");
            }
            module.freeze().expect("builtin plan prelude must freeze")
        })
    })
}
