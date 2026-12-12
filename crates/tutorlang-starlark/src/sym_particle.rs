use std::collections::hash_map::DefaultHasher;
use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use allocative::Allocative;
use anyhow::{Result, bail};
use starlark::any::ProvidesStaticType;
use starlark::environment::{Methods, MethodsBuilder, MethodsStatic};
use starlark::eval::Evaluator;
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::dict::DictRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};

use crate::sym_field::{
    CompiledSymRule, CompiledWgslRule, PartNbProp, PartProp, PartReduceOp, SymArena, SymBinaryOp,
    SymCmpOp, SymFieldVal, SymOp, SymRuleMode, SymUnaryOp, unpack_sym_scalar,
};
use crate::sym_rule_cpu::{eval_binary_f64, eval_cmp_f64, eval_unary_f64, powi_f64};

/// 粒子物种的轻量只读物理元数据（供 SSA 求值读取 `mass`/`charge`/`sigma`）。
#[derive(Clone, Copy, Debug)]
pub struct ParticleSpeciesMeta {
    pub sigma: f64,
    pub mass: f64,
    pub charge: f64,
}

/// 粒子规则步进上下文。
#[derive(Clone, Copy, Debug)]
pub struct ParticleStepCtx {
    pub is_3d: bool,
    pub t: f64,
    pub dt: f64,
    pub step_seq: u64,
}

/// CPU 侧粒子状态借用视图（支持同步 Jacobi 更新 `pos` / `vel` / `sp_id` / 自定义 `attrs`）。
pub struct ParticleCpuState<'a> {
    pub pos: &'a mut [[f64; 3]],
    pub vel: &'a mut [[f64; 3]],
    pub sp_id: &'a mut [usize],
    /// 按属性通道主序存储：`attrs[a][i]` 为第 `i` 个粒子的第 `a` 个自定义标量属性。
    pub attrs: &'a mut [Vec<f64>],
    pub species: &'a [ParticleSpeciesMeta],
}

// =============================================================================
// 1. Starlark 粒子规则符号代理（`i`、`i.neighbors(r_cut)`、`j`、`p`）
// =============================================================================

fn value_to_sym_id(val: Value<'_>, arena: &Arc<Mutex<SymArena>>, ctx: &str) -> Result<u32> {
    if let Some(sf) = val.downcast_ref::<SymFieldVal>() {
        if !Arc::ptr_eq(&sf.arena, arena) {
            bail!("{ctx}: 禁止混用来自不同追踪上下文的符号表达式");
        }
        return Ok(sf.id);
    }
    if let Some(res) = crate::sym_handles::resolve_handle_to_sym_id(val, arena) {
        return res;
    }
    if let Some(num) = unpack_sym_scalar(val) {
        if !num.is_finite() {
            bail!("{ctx}: 常量必须有限");
        }
        let mut g = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        return Ok(g.push_const(num));
    }
    bail!("{ctx}: 期望数值或符号表达式，收到 {}", val.get_type())
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct PartNbProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    attr_names: Vec<String>,
}

starlark_simple_value!(PartNbProxy);

impl fmt::Display for PartNbProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PartNbProxy>")
    }
}

#[starlark_value(type = "particle_neighbor")]
impl<'v> StarlarkValue<'v> for PartNbProxy {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let prop = match attribute {
            "dx" => PartNbProp::Dx,
            "dy" => PartNbProp::Dy,
            "dz" => PartNbProp::Dz,
            "dist" | "r" => PartNbProp::Dist,
            "x" => PartNbProp::X,
            "y" => PartNbProp::Y,
            "z" => PartNbProp::Z,
            "vx" => PartNbProp::Vx,
            "vy" => PartNbProp::Vy,
            "vz" => PartNbProp::Vz,
            "dvx" => PartNbProp::Dvx,
            "dvy" => PartNbProp::Dvy,
            "dvz" => PartNbProp::Dvz,
            "mass" => PartNbProp::Mass,
            "charge" | "q" => PartNbProp::Charge,
            "sigma" => PartNbProp::Sigma,
            "species" => PartNbProp::Species,
            other => {
                let idx = self.attr_names.iter().position(|a| a == other)?;
                PartNbProp::Attr(idx as u32)
            }
        };
        let id = self.arena.lock().ok()?.push_node(SymOp::PartNb(prop));
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct PartNeighborsProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    r_cut_id: u32,
    attr_names: Vec<String>,
}

starlark_simple_value!(PartNeighborsProxy);

impl fmt::Display for PartNeighborsProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PartNeighborsProxy>")
    }
}

fn trace_part_reduce<'v>(
    this: &PartNeighborsProxy,
    op: PartReduceOp,
    func: Option<Value<'v>>,
    default: Option<Value<'v>>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<Value<'v>> {
    let default_id = match default {
        Some(dv) => value_to_sym_id(dv, &this.arena, "PartReduce(default=)")?,
        None => this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(0.0),
    };
    let body_start = this
        .arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .nodes
        .len() as u32;
    let body_out = if let Some(f) = func {
        let nb = eval.heap().alloc(PartNbProxy {
            arena: Arc::clone(&this.arena),
            attr_names: this.attr_names.clone(),
        });
        let res = eval
            .eval_function(f, &[nb], &[])
            .map_err(|e| anyhow::anyhow!("粒子邻域归约体 `lambda j: ...` 求值失败: {e}"))?;
        value_to_sym_id(res, &this.arena, "PartReduce")?
    } else {
        this.arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(1.0)
    };
    let mut g = this
        .arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    let body_end = g.nodes.len() as u32;
    let body_len = body_end.saturating_sub(body_start);
    let id = g.push_node(SymOp::PartReduce {
        op,
        r_cut: this.r_cut_id,
        default: default_id,
        body_start,
        body_len,
        body_out,
    });
    Ok(eval.heap().alloc(SymFieldVal {
        arena: Arc::clone(&this.arena),
        id,
    }))
}

#[starlark_module]
fn part_neighbors_methods(builder: &mut MethodsBuilder) {
    fn sum<'v>(
        this: &PartNeighborsProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Sum, Some(func), default, eval)
    }

    fn mean<'v>(
        this: &PartNeighborsProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Mean, Some(func), default, eval)
    }

    fn max<'v>(
        this: &PartNeighborsProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Max, Some(func), default, eval)
    }

    fn min<'v>(
        this: &PartNeighborsProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Min, Some(func), default, eval)
    }

    fn any<'v>(
        this: &PartNeighborsProxy,
        func: Value<'v>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Any, Some(func), None, eval)
    }

    fn count<'v>(
        this: &PartNeighborsProxy,
        func: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_part_reduce(this, PartReduceOp::Count, func, None, eval)
    }
}

#[starlark_value(type = "particle_neighbors")]
impl<'v> StarlarkValue<'v> for PartNeighborsProxy {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic =
            MethodsStatic::new("particle_neighbors", part_neighbors_methods);
        Some(RES.methods())
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct PartSelfProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    attr_names: Vec<String>,
}

starlark_simple_value!(PartSelfProxy);

impl fmt::Display for PartSelfProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PartSelfProxy>")
    }
}

#[starlark_module]
fn part_self_methods(builder: &mut MethodsBuilder) {
    fn neighbors<'v>(
        this: &PartSelfProxy,
        r_cut: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let r_cut_id = value_to_sym_id(r_cut, &this.arena, "i.neighbors(r_cut)")?;
        Ok(heap.alloc(PartNeighborsProxy {
            arena: Arc::clone(&this.arena),
            r_cut_id,
            attr_names: this.attr_names.clone(),
        }))
    }

    fn rand<'v>(this: &PartSelfProxy, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let mut g = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let slot = g.next_rand_slot;
        g.next_rand_slot = g.next_rand_slot.wrapping_add(1);
        let id = g.push_node(SymOp::Rand(slot));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }
}

#[starlark_value(type = "particle_self")]
impl<'v> StarlarkValue<'v> for PartSelfProxy {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("particle_self", part_self_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        if attribute == "pos" {
            let mut g = self.arena.lock().ok()?;
            let ix = g.push_node(SymOp::PartSelf(PartProp::X));
            let iy = g.push_node(SymOp::PartSelf(PartProp::Y));
            let iz = g.push_node(SymOp::PartSelf(PartProp::Z));
            return Some(heap.alloc(crate::sym_handles::SymVecVal::new(
                Arc::clone(&self.arena),
                [ix, iy, iz],
                3,
            )));
        }
        if attribute == "vel" {
            let mut g = self.arena.lock().ok()?;
            let vx = g.push_node(SymOp::PartSelf(PartProp::Vx));
            let vy = g.push_node(SymOp::PartSelf(PartProp::Vy));
            let vz = g.push_node(SymOp::PartSelf(PartProp::Vz));
            return Some(heap.alloc(crate::sym_handles::SymVecVal::new(
                Arc::clone(&self.arena),
                [vx, vy, vz],
                3,
            )));
        }
        let op = match attribute {
            "x" => SymOp::PartSelf(PartProp::X),
            "y" => SymOp::PartSelf(PartProp::Y),
            "z" => SymOp::PartSelf(PartProp::Z),
            "vx" => SymOp::PartSelf(PartProp::Vx),
            "vy" => SymOp::PartSelf(PartProp::Vy),
            "vz" => SymOp::PartSelf(PartProp::Vz),
            "mass" => SymOp::PartSelf(PartProp::Mass),
            "charge" | "q" => SymOp::PartSelf(PartProp::Charge),
            "sigma" => SymOp::PartSelf(PartProp::Sigma),
            "species" => SymOp::PartSelf(PartProp::Species),
            "t" => SymOp::Time,
            "dt" => SymOp::Dt,
            other => {
                let idx = self.attr_names.iter().position(|a| a == other)?;
                SymOp::PartSelf(PartProp::Attr(idx as u32))
            }
        };
        let id = self.arena.lock().ok()?.push_node(op);
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct PartParamProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    param_names: Vec<String>,
    species_names: Vec<String>,
}

starlark_simple_value!(PartParamProxy);

impl fmt::Display for PartParamProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<PartParamProxy>")
    }
}

#[starlark_value(type = "particle_params")]
impl<'v> StarlarkValue<'v> for PartParamProxy {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        if let Some(idx) = self.param_names.iter().position(|p| p == attribute) {
            let id = self.arena.lock().ok()?.push_node(SymOp::Const(idx as u32));
            return Some(heap.alloc(SymFieldVal {
                arena: Arc::clone(&self.arena),
                id,
            }));
        }
        if attribute == "dt" {
            let id = self.arena.lock().ok()?.push_node(SymOp::Dt);
            return Some(heap.alloc(SymFieldVal {
                arena: Arc::clone(&self.arena),
                id,
            }));
        }
        if attribute == "t" {
            let id = self.arena.lock().ok()?.push_node(SymOp::Time);
            return Some(heap.alloc(SymFieldVal {
                arena: Arc::clone(&self.arena),
                id,
            }));
        }
        if let Some(sp_idx) = self.species_names.iter().position(|s| s == attribute) {
            let id = self.arena.lock().ok()?.push_const(sp_idx as f64);
            return Some(heap.alloc(SymFieldVal {
                arena: Arc::clone(&self.arena),
                id,
            }));
        }
        None
    }
}

// =============================================================================
// 2. 粒子规则追踪入口（返回统一 CompiledSymRule）
// =============================================================================

/// 追踪 `sc.particle_state(..., rate=fn(i, p) | step=fn(i, p))`，输出通道按固定顺序排列：
/// `[0]=vx, [1]=vy, [2]=vz, [3]=x, [4]=y, [5]=z, [6]=species, [7..]=attr_names`。
pub fn trace_particle_rule<'v>(
    func: Value<'v>,
    attr_names: &[String],
    species_names: &[String],
    param_names: &[String],
    param_defaults: &[f64],
    mode: SymRuleMode,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<CompiledSymRule> {
    if !matches!(mode, SymRuleMode::ParticleRate | SymRuleMode::ParticleStep) {
        bail!("trace_particle_rule 仅支持 ParticleRate / ParticleStep 模式");
    }
    if param_names.len() != param_defaults.len() {
        bail!(
            "trace_particle_rule: param_names({}) 与 param_defaults({}) 长度不一致",
            param_names.len(),
            param_defaults.len()
        );
    }
    let mut arena_raw = SymArena::with_mode(mode);
    for &pv in param_defaults {
        arena_raw.consts_f64.push(pv);
        arena_raw.consts.push(pv as f32);
    }
    let arena = Arc::new(Mutex::new(arena_raw));
    let i_proxy = eval.heap().alloc(PartSelfProxy {
        arena: Arc::clone(&arena),
        attr_names: attr_names.to_vec(),
    });
    let p_proxy = eval.heap().alloc(PartParamProxy {
        arena: Arc::clone(&arena),
        param_names: param_names.to_vec(),
        species_names: species_names.to_vec(),
    });
    let ret = eval
        .eval_function(func, &[i_proxy, p_proxy], &[])
        .map_err(|e| anyhow::anyhow!("particle_state 规则函数追踪失败: {e}"))?;
    let dict = DictRef::from_value(ret).ok_or_else(|| {
        anyhow::anyhow!("particle_state 规则函数必须返回 dict（如 {{\"vx\": ..., \"vy\": ...}}）")
    })?;

    let mut channel_names = vec![
        "vx".to_owned(),
        "vy".to_owned(),
        "vz".to_owned(),
        "x".to_owned(),
        "y".to_owned(),
        "z".to_owned(),
        "species".to_owned(),
    ];
    for a in attr_names {
        channel_names.push(a.clone());
    }
    let mut update_ids: Vec<Option<u32>> = vec![None; channel_names.len()];

    for (k, v) in dict.iter() {
        let Some(ks) = k.unpack_str() else {
            bail!("particle_state 规则返回 dict 的键必须是字符串");
        };
        let Some(slot) = channel_names.iter().position(|c| c == ks) else {
            bail!(
                "particle_state 规则返回未知输出通道 \"{ks}\"（允许: vx, vy, vz, x, y, z, species 或 attrs 中声明的属性）"
            );
        };
        let nid = value_to_sym_id(v, &arena, &format!("particle_rule[\"{ks}\"]"))?;
        update_ids[slot] = Some(nid);
    }

    let guard = arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = guard.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode,
        channel_names,
        param_names: param_names.to_vec(),
        nodes: guard.nodes.clone(),
        consts: guard.consts.clone(),
        consts_f64: guard.consts_f64.clone(),
        update_ids,
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// Phase 3 沙箱单参数粒子规则追踪：`rule.rate(gas, lambda i: {...})` / `rule.step(gas, lambda i: {...})`。
pub fn trace_plan_particle_rule<'v>(
    func: Value<'v>,
    scene_id: &str,
    attr_names: &[String],
    mode: SymRuleMode,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<CompiledSymRule> {
    if !matches!(mode, SymRuleMode::ParticleRate | SymRuleMode::ParticleStep) {
        bail!("trace_plan_particle_rule 仅支持 ParticleRate / ParticleStep 模式");
    }
    let arena = Arc::new(Mutex::new(SymArena::with_mode_physical(mode)));
    let i_proxy = eval.heap().alloc(PartSelfProxy {
        arena: Arc::clone(&arena),
        attr_names: attr_names.to_vec(),
    });
    let _guard =
        crate::sym_handles::ActiveTraceGuard::enter(Arc::clone(&arena), scene_id.to_owned(), 0);
    let ret = eval
        .eval_function(func, &[i_proxy], &[])
        .map_err(|e| anyhow::anyhow!("粒子规则追踪失败（期望单参数 `lambda i: {{...}}`）: {e}"))?;
    let dict = DictRef::from_value(ret).ok_or_else(|| {
        anyhow::anyhow!("粒子规则函数必须返回 dict（如 {{\"vx\": ..., \"vy\": ...}}）")
    })?;
    let mut channel_names = vec![
        "vx".to_owned(),
        "vy".to_owned(),
        "vz".to_owned(),
        "x".to_owned(),
        "y".to_owned(),
        "z".to_owned(),
        "species".to_owned(),
    ];
    for a in attr_names {
        channel_names.push(a.clone());
    }
    let mut update_ids: Vec<Option<u32>> = vec![None; channel_names.len()];
    for (k, v) in dict.iter() {
        let Some(ks) = k.unpack_str() else {
            bail!("粒子规则返回 dict 的键必须是字符串");
        };
        if ks == "vel" {
            if let Some(vec) = v.downcast_ref::<crate::sym_handles::SymVecVal>() {
                update_ids[0] = Some(vec.ids[0]);
                update_ids[1] = Some(vec.ids[1]);
                update_ids[2] = Some(vec.ids[2]);
                continue;
            }
        }
        let Some(pos) = channel_names.iter().position(|c| c == ks) else {
            bail!("粒子规则返回了未知通道 `{ks}`");
        };
        update_ids[pos] = Some(value_to_sym_id(v, &arena, ks)?);
    }
    let guard = arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = guard.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode,
        channel_names,
        param_names: Vec::new(),
        nodes: guard.nodes.clone(),
        consts: guard.consts.clone(),
        consts_f64: guard.consts_f64.clone(),
        update_ids,
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// Phase 3 沙箱可编程物理力追踪：`rule.force(ions, lambda i: i.charge * (em.E.sample(i.pos) + cross(i.vel, em.B.sample(i.pos))))`。
///
/// 输出 3 通道 `[fx, fy, fz]`，粒子适配器统一执行一次 `a = F / m` 与一次位置推进。
pub fn trace_plan_particle_force<'v>(
    func: Value<'v>,
    scene_id: &str,
    attr_names: &[String],
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<CompiledSymRule> {
    let arena = Arc::new(Mutex::new(SymArena::with_mode_physical(
        SymRuleMode::ParticleRate,
    )));
    let i_proxy = eval.heap().alloc(PartSelfProxy {
        arena: Arc::clone(&arena),
        attr_names: attr_names.to_vec(),
    });
    let _guard =
        crate::sym_handles::ActiveTraceGuard::enter(Arc::clone(&arena), scene_id.to_owned(), 0);
    let ret = eval
        .eval_function(func, &[i_proxy], &[])
        .map_err(|e| anyhow::anyhow!("粒子力规则追踪失败: {e}"))?;
    let (fx, fy, fz) = if let Some(vec) = ret.downcast_ref::<crate::sym_handles::SymVecVal>() {
        if !Arc::ptr_eq(&vec.arena, &arena) {
            bail!("粒子力规则返回的 SymVec 不属于当前追踪上下文");
        }
        (vec.ids[0], vec.ids[1], vec.ids[2])
    } else if let Some(tup) = starlark::values::tuple::TupleRef::from_value(ret) {
        let c = tup.content();
        if c.len() < 2 || c.len() > 3 {
            bail!("粒子力规则返回元组长度必须为 2 或 3");
        }
        let x = value_to_sym_id(c[0], &arena, "fx")?;
        let y = value_to_sym_id(c[1], &arena, "fy")?;
        let z = if c.len() == 3 {
            value_to_sym_id(c[2], &arena, "fz")?
        } else {
            arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_const(0.0)
        };
        (x, y, z)
    } else if let Some(dict) = DictRef::from_value(ret) {
        let zero = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(0.0);
        let (mut fx, mut fy, mut fz) = (zero, zero, zero);
        for (k, v) in dict.iter() {
            match k.unpack_str() {
                Some("fx") => fx = value_to_sym_id(v, &arena, "fx")?,
                Some("fy") => fy = value_to_sym_id(v, &arena, "fy")?,
                Some("fz") => fz = value_to_sym_id(v, &arena, "fz")?,
                other => bail!("粒子力规则字典仅支持 fx/fy/fz，收到 {other:?}"),
            }
        }
        (fx, fy, fz)
    } else {
        bail!(
            "粒子力规则必须返回 SymVec、(fx, fy[, fz]) 元组或 {{\"fx\", \"fy\"[, \"fz\"]}} 字典，实际返回 {}",
            ret.get_type()
        );
    };
    let guard = arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = guard.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode: SymRuleMode::ParticleRate,
        channel_names: vec!["fx".to_owned(), "fy".to_owned(), "fz".to_owned()],
        param_names: Vec::new(),
        nodes: guard.nodes.clone(),
        consts: guard.consts.clone(),
        consts_f64: guard.consts_f64.clone(),
        update_ids: vec![Some(fx), Some(fy), Some(fz)],
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

// =============================================================================
// 3. CPU 同步 Jacobi O(N) 空间哈希粒子步进
// =============================================================================

#[inline]
fn hash01_u32(a: u32, b: u32, c: u32) -> f64 {
    let mut x =
        a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    f64::from(x) * (1.0 / 4294967296.0)
}

fn eval_const(rule: &CompiledSymRule, params: &[f64], ci: u32) -> f64 {
    rule.resolve_const_f64(params, ci)
}

fn eval_self_prop(
    prop: PartProp,
    i: usize,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    sp_id: &[usize],
    attrs: &[Vec<f64>],
    species: &[ParticleSpeciesMeta],
) -> f64 {
    let sp = species
        .get(sp_id[i])
        .copied()
        .unwrap_or(ParticleSpeciesMeta {
            sigma: 0.14,
            mass: 1.0,
            charge: 0.0,
        });
    match prop {
        PartProp::X => pos[i][0],
        PartProp::Y => pos[i][1],
        PartProp::Z => pos[i][2],
        PartProp::Vx => vel[i][0],
        PartProp::Vy => vel[i][1],
        PartProp::Vz => vel[i][2],
        PartProp::Mass => sp.mass,
        PartProp::Charge => sp.charge,
        PartProp::Sigma => sp.sigma,
        PartProp::Species => sp_id[i] as f64,
        PartProp::Attr(a) => attrs
            .get(a as usize)
            .and_then(|v| v.get(i).copied())
            .unwrap_or(0.0),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_nb_prop(
    prop: PartNbProp,
    j: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    dist: f64,
    i: usize,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    sp_id: &[usize],
    attrs: &[Vec<f64>],
    species: &[ParticleSpeciesMeta],
) -> f64 {
    let sp = species
        .get(sp_id[j])
        .copied()
        .unwrap_or(ParticleSpeciesMeta {
            sigma: 0.14,
            mass: 1.0,
            charge: 0.0,
        });
    match prop {
        PartNbProp::Dx => dx,
        PartNbProp::Dy => dy,
        PartNbProp::Dz => dz,
        PartNbProp::Dist => dist,
        PartNbProp::X => pos[j][0],
        PartNbProp::Y => pos[j][1],
        PartNbProp::Z => pos[j][2],
        PartNbProp::Vx => vel[j][0],
        PartNbProp::Vy => vel[j][1],
        PartNbProp::Vz => vel[j][2],
        PartNbProp::Dvx => vel[j][0] - vel[i][0],
        PartNbProp::Dvy => vel[j][1] - vel[i][1],
        PartNbProp::Dvz => vel[j][2] - vel[i][2],
        PartNbProp::Mass => sp.mass,
        PartNbProp::Charge => sp.charge,
        PartNbProp::Sigma => sp.sigma,
        PartNbProp::Species => sp_id[j] as f64,
        PartNbProp::Attr(a) => attrs
            .get(a as usize)
            .and_then(|v| v.get(j).copied())
            .unwrap_or(0.0),
    }
}

/// 在 CPU 侧执行一步可编程粒子规则（O(N) 空间哈希邻域 + 同步 Jacobi 更新，绝不因遍历顺序引入偏置）。
pub fn step_sym_particle_f64(
    rule: &CompiledSymRule,
    params: &[f64],
    state: &mut ParticleCpuState<'_>,
    ctx: ParticleStepCtx,
) -> Result<()> {
    step_sym_particle_f64_ext(
        rule,
        params,
        state,
        ctx,
        &crate::sym_rule_cpu::NoExtProvider,
    )
}

/// 在 CPU 侧执行一步可编程粒子规则（带跨状态外部提供器 `SymExtProvider`，支持 `em.E.sample(i.pos)` 跨场采样）。
pub fn step_sym_particle_f64_ext(
    rule: &CompiledSymRule,
    params: &[f64],
    state: &mut ParticleCpuState<'_>,
    ctx: ParticleStepCtx,
    ext: &dyn crate::sym_rule_cpu::SymExtProvider,
) -> Result<()> {
    let n = state.pos.len();
    if n == 0 {
        return Ok(());
    }
    let n_nodes = rule.nodes.len();
    let mut in_body = vec![false; n_nodes];
    let mut max_rcut = 0.25_f64;
    for op in &rule.nodes {
        if let SymOp::PartReduce {
            r_cut,
            body_start,
            body_len,
            ..
        } = *op
        {
            for k in (body_start as usize)..((body_start + body_len) as usize).min(n_nodes) {
                in_body[k] = true;
            }
            if let Some(SymOp::Const(ci)) = rule.nodes.get(r_cut as usize) {
                let rc = eval_const(rule, params, *ci);
                if rc.is_finite() && rc > max_rcut {
                    max_rcut = rc;
                }
            } else if let Some(SymOp::Param(pi)) = rule.nodes.get(r_cut as usize) {
                let rc = rule.resolve_param_f64(params, *pi);
                if rc.is_finite() && rc > max_rcut {
                    max_rcut = rc;
                }
            }
        }
    }

    // 预估空间哈希网格步长：动态 r_cut 无法在编译期知晓时，先用粗扫首粒子估算最大 r_cut
    if max_rcut <= 0.25 {
        for op in &rule.nodes {
            if let SymOp::PartReduce { r_cut, .. } = *op {
                let rc = eval_simple_node(rule, params, r_cut as usize, ctx, 0, state, ext);
                if rc.is_finite() && rc > max_rcut {
                    max_rcut = rc;
                }
            }
        }
    }
    let cell_w = max_rcut.clamp(0.08, 6.0);
    let inv_cell = 1.0 / cell_w;
    let table_size = (n * 4).max(64);
    let hash_cell = |xi: isize, yi: isize, zi: isize| -> usize {
        let h = xi.wrapping_mul(92_837_111)
            ^ yi.wrapping_mul(689_287_499)
            ^ zi.wrapping_mul(283_923_481);
        h.unsigned_abs() % table_size
    };
    let mut starts = vec![0usize; table_size + 1];
    for p in state.pos.iter() {
        let xi = (p[0] * inv_cell).floor() as isize;
        let yi = (p[1] * inv_cell).floor() as isize;
        let zi = if ctx.is_3d {
            (p[2] * inv_cell).floor() as isize
        } else {
            0
        };
        starts[hash_cell(xi, yi, zi)] += 1;
    }
    let mut acc = 0usize;
    for slot in &mut starts[..table_size] {
        acc += *slot;
        *slot = acc;
    }
    starts[table_size] = acc;
    let mut entries = vec![0usize; n];
    for (i, p) in state.pos.iter().enumerate() {
        let xi = (p[0] * inv_cell).floor() as isize;
        let yi = (p[1] * inv_cell).floor() as isize;
        let zi = if ctx.is_3d {
            (p[2] * inv_cell).floor() as isize
        } else {
            0
        };
        let b = hash_cell(xi, yi, zi);
        starts[b] -= 1;
        entries[starts[b]] = i;
    }

    // 同步快照：所有粒子读取同一时刻的 (pos, vel, sp_id, attrs)
    let pos_snap: Vec<[f64; 3]> = state.pos.to_vec();
    let vel_snap: Vec<[f64; 3]> = state.vel.to_vec();
    let sp_snap: Vec<usize> = state.sp_id.to_vec();
    let attrs_snap: Vec<Vec<f64>> = state.attrs.to_vec();
    let species = state.species;
    let n_species = species.len().max(1);
    let is_rate = rule.mode == SymRuleMode::ParticleRate;
    let dz_range = if ctx.is_3d { -1..=1 } else { 0..=0 };

    let mut vals = vec![0.0_f64; n_nodes];
    for i in 0..n {
        let pi = pos_snap[i];
        let xi = (pi[0] * inv_cell).floor() as isize;
        let yi = (pi[1] * inv_cell).floor() as isize;
        let zi = if ctx.is_3d {
            (pi[2] * inv_cell).floor() as isize
        } else {
            0
        };

        for idx in 0..n_nodes {
            if in_body[idx] {
                continue;
            }
            let op = rule.nodes[idx];
            vals[idx] = match op {
                SymOp::PartReduce {
                    op: rop,
                    r_cut,
                    default,
                    body_start,
                    body_len,
                    body_out,
                } => {
                    let rc = vals[r_cut as usize].max(0.0);
                    let rc2 = rc * rc;
                    let span = ((rc * inv_cell).ceil() as isize).clamp(1, 3);
                    let mut acc_v = match rop {
                        PartReduceOp::Sum | PartReduceOp::Mean | PartReduceOp::Count => 0.0,
                        PartReduceOp::Max => f64::NEG_INFINITY,
                        PartReduceOp::Min => f64::INFINITY,
                        PartReduceOp::Any => 0.0,
                    };
                    let mut cnt = 0usize;
                    let mut seen = Vec::with_capacity(27);
                    let dz_lo = if ctx.is_3d { -span } else { 0 };
                    let dz_hi = if ctx.is_3d { span } else { 0 };
                    'cell_loop: for dz in dz_lo..=dz_hi {
                        for dy in -span..=span {
                            for dx_c in -span..=span {
                                let b = hash_cell(xi + dx_c, yi + dy, zi + dz);
                                if seen.contains(&b) {
                                    continue;
                                }
                                seen.push(b);
                                for &j in &entries[starts[b]..starts[b + 1]] {
                                    if j == i {
                                        continue;
                                    }
                                    let ddx = pos_snap[j][0] - pi[0];
                                    let ddy = pos_snap[j][1] - pi[1];
                                    let ddz = if ctx.is_3d {
                                        pos_snap[j][2] - pi[2]
                                    } else {
                                        0.0
                                    };
                                    let r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                                    if r2 >= rc2 || r2 <= 1e-18 {
                                        continue;
                                    }
                                    let dist = r2.sqrt();
                                    let b_end = ((body_start + body_len) as usize).min(n_nodes);
                                    for bk in (body_start as usize)..b_end {
                                        vals[bk] = eval_node_scalar(
                                            rule,
                                            params,
                                            rule.nodes[bk],
                                            &vals,
                                            i,
                                            Some((j, ddx, ddy, ddz, dist)),
                                            &pos_snap,
                                            &vel_snap,
                                            &sp_snap,
                                            &attrs_snap,
                                            species,
                                            ctx,
                                            ext,
                                        )?;
                                    }
                                    let term = vals[body_out as usize];
                                    match rop {
                                        PartReduceOp::Sum | PartReduceOp::Mean => {
                                            acc_v += term;
                                            cnt += 1;
                                        }
                                        PartReduceOp::Max => {
                                            if term > acc_v {
                                                acc_v = term;
                                            }
                                            cnt += 1;
                                        }
                                        PartReduceOp::Min => {
                                            if term < acc_v {
                                                acc_v = term;
                                            }
                                            cnt += 1;
                                        }
                                        PartReduceOp::Any => {
                                            if term != 0.0 {
                                                acc_v = 1.0;
                                                cnt = 1;
                                                break 'cell_loop;
                                            }
                                        }
                                        PartReduceOp::Count => {
                                            if term != 0.0 {
                                                acc_v += 1.0;
                                            }
                                            cnt += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let _ = &dz_range;
                    match rop {
                        PartReduceOp::Any | PartReduceOp::Count => acc_v,
                        PartReduceOp::Sum => {
                            if cnt == 0 {
                                vals[default as usize]
                            } else {
                                acc_v
                            }
                        }
                        PartReduceOp::Mean => {
                            if cnt == 0 {
                                vals[default as usize]
                            } else {
                                acc_v / (cnt as f64)
                            }
                        }
                        PartReduceOp::Max | PartReduceOp::Min => {
                            if cnt == 0 {
                                vals[default as usize]
                            } else {
                                acc_v
                            }
                        }
                    }
                }
                other => eval_node_scalar(
                    rule,
                    params,
                    other,
                    &vals,
                    i,
                    None,
                    &pos_snap,
                    &vel_snap,
                    &sp_snap,
                    &attrs_snap,
                    species,
                    ctx,
                    ext,
                )?,
            };
        }

        // 写回输出通道：[0..3]=vx,vy,vz, [3..6]=x,y,z, [6]=species, [7..]=attrs
        let apply_val = |cur: f64, uid: Option<u32>| -> f64 {
            let Some(id) = uid else {
                return cur;
            };
            let v = vals[id as usize];
            if !v.is_finite() {
                return cur;
            }
            if is_rate { cur + v * ctx.dt } else { v }
        };
        state.vel[i][0] = apply_val(vel_snap[i][0], rule.update_ids[0]);
        state.vel[i][1] = apply_val(vel_snap[i][1], rule.update_ids[1]);
        if ctx.is_3d {
            state.vel[i][2] = apply_val(vel_snap[i][2], rule.update_ids[2]);
        }
        state.pos[i][0] = apply_val(pos_snap[i][0], rule.update_ids[3]);
        state.pos[i][1] = apply_val(pos_snap[i][1], rule.update_ids[4]);
        if ctx.is_3d {
            state.pos[i][2] = apply_val(pos_snap[i][2], rule.update_ids[5]);
        }
        if let Some(sp_uid) = rule.update_ids[6] {
            let v = vals[sp_uid as usize];
            if v.is_finite() {
                state.sp_id[i] = (v.round() as isize).clamp(0, (n_species - 1) as isize) as usize;
            }
        }
        for (a_idx, attr_vec) in state.attrs.iter_mut().enumerate() {
            if let Some(Some(uid)) = rule.update_ids.get(7 + a_idx) {
                let v = vals[*uid as usize];
                if v.is_finite() {
                    attr_vec[i] = if is_rate {
                        attrs_snap[a_idx][i] + v * ctx.dt
                    } else {
                        v
                    };
                }
            }
        }
    }
    Ok(())
}

fn eval_simple_node(
    rule: &CompiledSymRule,
    params: &[f64],
    target: usize,
    ctx: ParticleStepCtx,
    i: usize,
    state: &ParticleCpuState<'_>,
    ext: &dyn crate::sym_rule_cpu::SymExtProvider,
) -> f64 {
    let mut vals = vec![0.0_f64; target + 1];
    for idx in 0..=target {
        vals[idx] = eval_node_scalar(
            rule,
            params,
            rule.nodes[idx],
            &vals,
            i,
            None,
            state.pos,
            state.vel,
            state.sp_id,
            state.attrs,
            state.species,
            ctx,
            ext,
        )
        .unwrap_or(0.0);
    }
    vals[target]
}

#[allow(clippy::too_many_arguments)]
fn eval_node_scalar(
    rule: &CompiledSymRule,
    params: &[f64],
    op: SymOp,
    vals: &[f64],
    i: usize,
    nb: Option<(usize, f64, f64, f64, f64)>,
    pos: &[[f64; 3]],
    vel: &[[f64; 3]],
    sp_id: &[usize],
    attrs: &[Vec<f64>],
    species: &[ParticleSpeciesMeta],
    ctx: ParticleStepCtx,
    ext: &dyn crate::sym_rule_cpu::SymExtProvider,
) -> Result<f64> {
    Ok(match op {
        SymOp::CoordX => pos[i][0],
        SymOp::CoordY => pos[i][1],
        SymOp::CoordZ => pos[i][2],
        SymOp::Const(ci) => eval_const(rule, params, ci),
        SymOp::Param(pi) => rule.resolve_param_f64(params, pi),
        SymOp::ReadExt {
            resource_slot,
            layer,
        } => {
            let res = rule
                .ext_resources
                .get(resource_slot as usize)
                .ok_or_else(|| anyhow::anyhow!("粒子规则 ReadExt 资源槽 {resource_slot} 越界"))?;
            ext.read_ext(res, layer)?
        }
        SymOp::SampleExt {
            resource_slot,
            wx,
            wy,
            wz,
            layer,
        } => {
            let res = rule
                .ext_resources
                .get(resource_slot as usize)
                .ok_or_else(|| anyhow::anyhow!("粒子规则 SampleExt 资源槽 {resource_slot} 越界"))?;
            let xv = vals[wx as usize];
            let yv = vals[wy as usize];
            let zv = wz.map(|z| vals[z as usize]).unwrap_or(pos[i][2]);
            ext.sample_ext(res, xv, yv, zv, layer)?
        }
        SymOp::Time => ctx.t,
        SymOp::Dt => ctx.dt,
        SymOp::Rand(slot) => hash01_u32(
            (i as u32) ^ (ctx.step_seq as u32).wrapping_mul(1664525),
            slot,
            0x517C_C1B7,
        ),
        SymOp::PartSelf(prop) => eval_self_prop(prop, i, pos, vel, sp_id, attrs, species),
        SymOp::PartNb(prop) => {
            let Some((j, dx, dy, dz, dist)) = nb else {
                bail!("邻居属性 j.<prop> 仅允许在 i.neighbors(r_cut) 归约体内部访问");
            };
            eval_nb_prop(
                prop, j, dx, dy, dz, dist, i, pos, vel, sp_id, attrs, species,
            )
        }
        SymOp::PowI(a, n) => powi_f64(vals[a as usize], n),
        SymOp::Unary(uop, a) => eval_unary_f64(uop, vals[a as usize]),
        SymOp::Binary(bop, a, b) => eval_binary_f64(bop, vals[a as usize], vals[b as usize]),
        SymOp::Cmp(cop, a, b) => eval_cmp_f64(cop, vals[a as usize], vals[b as usize]),
        SymOp::Clip(a, lo, hi) => vals[a as usize]
            .max(vals[lo as usize])
            .min(vals[hi as usize]),
        SymOp::Where(c, x, y) => {
            if vals[c as usize] != 0.0 {
                vals[x as usize]
            } else {
                vals[y as usize]
            }
        }
        SymOp::PartReduce { .. } => {
            bail!("粒子规则暂不支持嵌套邻域归约，请拆分为单层归约")
        }
        other => bail!("粒子 CPU 规则不支持节点 {other:?}"),
    })
}

// =============================================================================
// 4. 可编程粒子规则 WGSL Compute Shader 编译器（2D/3D 空间哈希通用）
// =============================================================================

fn emit_wgsl_op(op: SymOp, idx: usize, body: &mut String, indent: &str, in_nb: bool) -> Result<()> {
    match op {
        SymOp::CoordX => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = pi.x;");
        }
        SymOp::CoordY => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = pi.y;");
        }
        SymOp::CoordZ => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = pi.z;");
        }
        SymOp::Const(ci) => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = consts[{ci}u];");
        }
        SymOp::Time => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = uni.time_dt.x;");
        }
        SymOp::Dt => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = uni.time_dt.y;");
        }
        SymOp::Rand(slot) => {
            let _ = writeln!(
                body,
                "{indent}let v{idx}: f32 = hash01_u32(i ^ (uni.dims.w * 1664525u), {slot}u, 0x517CC1B7u);"
            );
        }
        SymOp::PartSelf(prop) => {
            let expr = match prop {
                PartProp::X => "pi.x".to_owned(),
                PartProp::Y => "pi.y".to_owned(),
                PartProp::Z => "pi.z".to_owned(),
                PartProp::Vx => "vi.x".to_owned(),
                PartProp::Vy => "vi.y".to_owned(),
                PartProp::Vz => "vi.z".to_owned(),
                PartProp::Mass => "sp_i.params.z".to_owned(),
                PartProp::Charge => "sp_i.extra.x".to_owned(),
                PartProp::Sigma => "sp_i.params.x".to_owned(),
                PartProp::Species => "f32(si)".to_owned(),
                PartProp::Attr(a) => format!("attrs_in[{a}u * n + i]"),
            };
            let _ = writeln!(body, "{indent}let v{idx}: f32 = {expr};");
        }
        SymOp::PartNb(prop) => {
            if !in_nb {
                bail!("PartNb 仅允许出现在 PartReduce 归约体内部");
            }
            let expr = match prop {
                PartNbProp::Dx => "dd.x".to_owned(),
                PartNbProp::Dy => "dd.y".to_owned(),
                PartNbProp::Dz => "dd.z".to_owned(),
                PartNbProp::Dist => "dist".to_owned(),
                PartNbProp::X => "pj.x".to_owned(),
                PartNbProp::Y => "pj.y".to_owned(),
                PartNbProp::Z => "pj.z".to_owned(),
                PartNbProp::Vx => "vj.x".to_owned(),
                PartNbProp::Vy => "vj.y".to_owned(),
                PartNbProp::Vz => "vj.z".to_owned(),
                PartNbProp::Dvx => "(vj.x - vi.x)".to_owned(),
                PartNbProp::Dvy => "(vj.y - vi.y)".to_owned(),
                PartNbProp::Dvz => "(vj.z - vi.z)".to_owned(),
                PartNbProp::Mass => "sp_j.params.z".to_owned(),
                PartNbProp::Charge => "sp_j.extra.x".to_owned(),
                PartNbProp::Sigma => "sp_j.params.x".to_owned(),
                PartNbProp::Species => "f32(sj)".to_owned(),
                PartNbProp::Attr(a) => format!("attrs_in[{a}u * n + j]"),
            };
            let _ = writeln!(body, "{indent}let v{idx}: f32 = {expr};");
        }
        SymOp::PowI(a, n) => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = powi_f32(v{a}, {n}i);");
        }
        SymOp::Unary(uop, a) => {
            let expr = match uop {
                SymUnaryOp::Neg => format!("-v{a}"),
                SymUnaryOp::Not => format!("select(0.0, 1.0, v{a} == 0.0)"),
                SymUnaryOp::Sin => format!("sin(v{a})"),
                SymUnaryOp::Cos => format!("cos(v{a})"),
                SymUnaryOp::Tan => format!("tan(v{a})"),
                SymUnaryOp::Asin => format!("asin(v{a})"),
                SymUnaryOp::Acos => format!("acos(v{a})"),
                SymUnaryOp::Atan => format!("atan(v{a})"),
                SymUnaryOp::Sinh => format!("sinh(v{a})"),
                SymUnaryOp::Cosh => format!("cosh(v{a})"),
                SymUnaryOp::Tanh => format!("tanh(v{a})"),
                SymUnaryOp::Exp => format!("exp(v{a})"),
                SymUnaryOp::Ln => format!("log(v{a})"),
                SymUnaryOp::Log10 => format!("(log(v{a}) * 0.43429448)"),
                SymUnaryOp::Sqrt => format!("sqrt(v{a})"),
                SymUnaryOp::Abs => format!("abs(v{a})"),
                SymUnaryOp::Sign => format!("sign(v{a})"),
                SymUnaryOp::Floor => format!("floor(v{a})"),
                SymUnaryOp::Ceil => format!("ceil(v{a})"),
                SymUnaryOp::Round => format!("round(v{a})"),
                SymUnaryOp::Sq => format!("(v{a} * v{a})"),
                SymUnaryOp::Cube => format!("(v{a} * v{a} * v{a})"),
                SymUnaryOp::Recip => format!("(1.0 / v{a})"),
            };
            let _ = writeln!(body, "{indent}let v{idx}: f32 = {expr};");
        }
        SymOp::Binary(bop, a, b) => {
            let expr = match bop {
                SymBinaryOp::Add => format!("(v{a} + v{b})"),
                SymBinaryOp::Sub => format!("(v{a} - v{b})"),
                SymBinaryOp::Mul => format!("(v{a} * v{b})"),
                SymBinaryOp::Div => format!("(v{a} / v{b})"),
                SymBinaryOp::Pow => format!("dyn_pow_f32(v{a}, v{b})"),
                SymBinaryOp::Max => format!("max(v{a}, v{b})"),
                SymBinaryOp::Min => format!("min(v{a}, v{b})"),
                SymBinaryOp::Hypot => format!("hypot(v{a}, v{b})"),
                SymBinaryOp::Atan2 => format!("atan2(v{a}, v{b})"),
                SymBinaryOp::And => format!("select(0.0, 1.0, (v{a} != 0.0) && (v{b} != 0.0))"),
                SymBinaryOp::Or => format!("select(0.0, 1.0, (v{a} != 0.0) || (v{b} != 0.0))"),
                SymBinaryOp::Xor => format!("select(0.0, 1.0, (v{a} != 0.0) != (v{b} != 0.0))"),
            };
            let _ = writeln!(body, "{indent}let v{idx}: f32 = {expr};");
        }
        SymOp::Cmp(cop, a, b) => {
            let sym = match cop {
                SymCmpOp::Lt => "<",
                SymCmpOp::Le => "<=",
                SymCmpOp::Gt => ">",
                SymCmpOp::Ge => ">=",
                SymCmpOp::Eq => "==",
                SymCmpOp::Ne => "!=",
            };
            let _ = writeln!(
                body,
                "{indent}let v{idx}: f32 = select(0.0, 1.0, v{a} {sym} v{b});"
            );
        }
        SymOp::Clip(a, lo, hi) => {
            let _ = writeln!(body, "{indent}let v{idx}: f32 = clamp(v{a}, v{lo}, v{hi});");
        }
        SymOp::Where(c, x, y) => {
            let _ = writeln!(
                body,
                "{indent}let v{idx}: f32 = select(v{y}, v{x}, v{c} != 0.0);"
            );
        }
        other => {
            bail!("粒子 WGSL 编译器不支持节点 {other:?}");
        }
    }
    Ok(())
}

/// 将可编程粒子 SSA 规则编译为 WGSL Compute Shader（含 2D/3D 统一空间哈希 27 格邻域归约）。
pub fn compile_sym_particle_to_wgsl(rule: &CompiledSymRule) -> Result<CompiledWgslRule> {
    let n_nodes = rule.nodes.len();
    let mut in_body = vec![false; n_nodes];
    for op in &rule.nodes {
        if let SymOp::PartReduce {
            body_start,
            body_len,
            ..
        } = *op
        {
            for k in (body_start as usize)..((body_start + body_len) as usize).min(n_nodes) {
                in_body[k] = true;
            }
        }
    }

    let mut body = String::with_capacity(n_nodes * 64 + 1024);
    for idx in 0..n_nodes {
        if in_body[idx] {
            continue;
        }
        if let SymOp::PartReduce {
            op: rop,
            r_cut,
            default,
            body_start,
            body_len,
            body_out,
        } = rule.nodes[idx]
        {
            let init_acc = match rop {
                PartReduceOp::Sum
                | PartReduceOp::Mean
                | PartReduceOp::Any
                | PartReduceOp::Count => "0.0",
                PartReduceOp::Max => "-3.402823e38",
                PartReduceOp::Min => "3.402823e38",
            };
            let _ = writeln!(body, "    var acc_{idx}: f32 = {init_acc};");
            let _ = writeln!(body, "    var cnt_{idx}: u32 = 0u;");
            let _ = writeln!(body, "    let rc_{idx}: f32 = max(v{r_cut}, 0.0);");
            let _ = writeln!(body, "    let rc2_{idx}: f32 = rc_{idx} * rc_{idx};");
            let _ = writeln!(body, "    for (var j: u32 = 0u; j < n; j = j + 1u) {{");
            let _ = writeln!(body, "        if (j == i) {{ continue; }}");
            let _ = writeln!(body, "        let pj4 = pos_in[j];");
            let _ = writeln!(body, "        let pj = pj4.xyz;");
            let _ = writeln!(body, "        let dd = pj - pi;");
            let _ = writeln!(body, "        let r2 = dot(dd, dd);");
            let _ = writeln!(
                body,
                "        if (r2 >= rc2_{idx} || r2 <= 1e-12) {{ continue; }}"
            );
            let _ = writeln!(body, "        let dist = sqrt(r2);");
            let _ = writeln!(body, "        let vj = vel_in[j].xyz;");
            let _ = writeln!(
                body,
                "        let sj = min(u32(max(pj4.w, 0.0) + 0.5), n_sp - 1u);"
            );
            let _ = writeln!(body, "        let sp_j = species_buf[sj];");
            let b_end = ((body_start + body_len) as usize).min(n_nodes);
            for bk in (body_start as usize)..b_end {
                emit_wgsl_op(rule.nodes[bk], bk, &mut body, "        ", true)?;
            }
            match rop {
                PartReduceOp::Sum | PartReduceOp::Mean => {
                    let _ = writeln!(body, "        acc_{idx} += v{body_out};");
                    let _ = writeln!(body, "        cnt_{idx} += 1u;");
                }
                PartReduceOp::Max => {
                    let _ = writeln!(body, "        acc_{idx} = max(acc_{idx}, v{body_out});");
                    let _ = writeln!(body, "        cnt_{idx} += 1u;");
                }
                PartReduceOp::Min => {
                    let _ = writeln!(body, "        acc_{idx} = min(acc_{idx}, v{body_out});");
                    let _ = writeln!(body, "        cnt_{idx} += 1u;");
                }
                PartReduceOp::Any => {
                    let _ = writeln!(
                        body,
                        "        if (v{body_out} != 0.0) {{ acc_{idx} = 1.0; cnt_{idx} = 1u; break; }}"
                    );
                }
                PartReduceOp::Count => {
                    let _ = writeln!(
                        body,
                        "        if (v{body_out} != 0.0) {{ acc_{idx} += 1.0; }}"
                    );
                    let _ = writeln!(body, "        cnt_{idx} += 1u;");
                }
            }
            let _ = writeln!(body, "    }}");
            let final_expr = match rop {
                PartReduceOp::Any | PartReduceOp::Count => format!("acc_{idx}"),
                PartReduceOp::Sum | PartReduceOp::Max | PartReduceOp::Min => {
                    format!("select(acc_{idx}, v{default}, cnt_{idx} == 0u)")
                }
                PartReduceOp::Mean => {
                    format!(
                        "select(acc_{idx} / f32(max(cnt_{idx}, 1u)), v{default}, cnt_{idx} == 0u)"
                    )
                }
            };
            let _ = writeln!(body, "    let v{idx}: f32 = {final_expr};");
        } else {
            emit_wgsl_op(rule.nodes[idx], idx, &mut body, "    ", false)?;
        }
    }

    let is_rate = rule.mode == SymRuleMode::ParticleRate;
    let mut writeback = String::new();
    let emit_wb = |buf: &mut String, lhs: &str, uid: Option<u32>, is_r: bool| {
        if let Some(id) = uid {
            if is_r {
                let _ = writeln!(buf, "    {lhs} = {lhs} + v{id} * uni.time_dt.y;");
            } else {
                let _ = writeln!(buf, "    {lhs} = v{id};");
            }
        }
    };
    emit_wb(&mut writeback, "out_v.x", rule.update_ids[0], is_rate);
    emit_wb(&mut writeback, "out_v.y", rule.update_ids[1], is_rate);
    emit_wb(&mut writeback, "out_v.z", rule.update_ids[2], is_rate);
    emit_wb(&mut writeback, "out_p.x", rule.update_ids[3], is_rate);
    emit_wb(&mut writeback, "out_p.y", rule.update_ids[4], is_rate);
    emit_wb(&mut writeback, "out_p.z", rule.update_ids[5], is_rate);
    if let Some(sp_uid) = rule.update_ids[6] {
        let _ = writeln!(
            writeback,
            "    out_sp = clamp(round(v{sp_uid}), 0.0, f32(n_sp - 1u));"
        );
    }
    for (a_idx, uid) in rule.update_ids.iter().skip(7).enumerate() {
        if let Some(id) = uid {
            if is_rate {
                let _ = writeln!(
                    writeback,
                    "    attrs_out[{a_idx}u * n + i] = attrs_in[{a_idx}u * n + i] + v{id} * uni.time_dt.y;"
                );
            } else {
                let _ = writeln!(writeback, "    attrs_out[{a_idx}u * n + i] = v{id};");
            }
        } else {
            let _ = writeln!(
                writeback,
                "    attrs_out[{a_idx}u * n + i] = attrs_in[{a_idx}u * n + i];"
            );
        }
    }

    let wgsl = format!(
        r#"struct PartRuleUni {{
    dims: vec4<u32>,    // n, n_sp, n_attrs, step_seq
    time_dt: vec4<f32>, // t, dt, 0, 0
}};

struct GpuSpecies {{
    params: vec4<f32>,
    color: vec4<f32>,
    extra: vec4<f32>,
}};

@group(0) @binding(0) var<uniform> uni: PartRuleUni;
@group(0) @binding(1) var<storage, read> consts: array<f32>;
@group(0) @binding(2) var<storage, read> pos_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> vel_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> species_buf: array<GpuSpecies>;
@group(0) @binding(7) var<storage, read> attrs_in: array<f32>;
@group(0) @binding(8) var<storage, read_write> attrs_out: array<f32>;

fn hash01_u32(a: u32, b: u32, c: u32) -> f32 {{
    var x = a * 2654435769u ^ b * 2246822519u ^ c * 3266489917u;
    x ^= x >> 16u;
    x *= 2146121005u;
    x ^= x >> 15u;
    x *= 2221713035u;
    x ^= x >> 16u;
    return f32(x) * (1.0 / 4294967296.0);
}}

fn powi_f32(base: f32, exp_in: i32) -> f32 {{
    var b = base;
    var e = exp_in;
    if (e < 0) {{ b = 1.0 / b; e = -e; }}
    var r = 1.0;
    var k = u32(e);
    loop {{
        if (k == 0u) {{ break; }}
        if ((k & 1u) != 0u) {{ r *= b; }}
        b *= b;
        k >>= 1u;
    }}
    return r;
}}

fn dyn_pow_f32(a: f32, b: f32) -> f32 {{
    if (a == 0.0 && b == 0.0) {{ return 1.0; }}
    return pow(max(a, 0.0), b);
}}

@compute @workgroup_size(128, 1, 1)
fn particle_ssa_step(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    let n = uni.dims.x;
    if (i >= n) {{ return; }}
    let n_sp = max(uni.dims.y, 1u);
    let p4 = pos_in[i];
    let pi = p4.xyz;
    let vi = vel_in[i].xyz;
    let si = min(u32(max(p4.w, 0.0) + 0.5), n_sp - 1u);
    let sp_i = species_buf[si];

{body}
    var out_p = pi;
    var out_v = vi;
    var out_sp = f32(si);
{writeback}
    pos_out[i] = vec4<f32>(out_p, out_sp);
    vel_out[i] = vec4<f32>(out_v, 0.0);
}}
"#
    );

    let mut hasher = DefaultHasher::new();
    wgsl.hash(&mut hasher);
    Ok(CompiledWgslRule {
        wgsl,
        wgsl_hash: hasher.finish(),
        consts: rule.consts.clone(),
    })
}
