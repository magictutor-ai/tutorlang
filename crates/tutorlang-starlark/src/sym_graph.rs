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
    CompiledSymRule, CompiledWgslRule, GraphDir, GraphReduceOp, RuleIntegrator, SymArena,
    SymBinaryOp, SymCmpOp, SymFieldVal, SymOp, SymRuleMode, SymUnaryOp, unpack_sym_scalar,
};
use crate::sym_rule_cpu::{eval_binary_f32, eval_cmp_f32, eval_unary_f32, powi_f32};

// =============================================================================
// 1. CSR 邻接表（静态拓扑：无向 / 入邻 / 出邻）
// =============================================================================

/// 压缩稀疏行（CSR）邻接索引，同时供 CPU 同步 Jacobi 求值与 WGSL Storage Buffer 绑定。
#[derive(Clone, Debug, Default)]
pub struct GraphCsr {
    pub n_nodes: usize,
    /// 长度为 `n_nodes + 1`；节点 `u` 的邻接范围为 `offsets[u]..offsets[u + 1]`
    pub offsets: Vec<u32>,
    /// 每条邻接项对应的邻居节点编号
    pub neighbors: Vec<u32>,
    /// 每条邻接项对应的原始边编号（用于索引 `edge_buf[e_ch * n_edges + edge_idx]`）
    pub edges: Vec<u32>,
}

impl GraphCsr {
    /// 从边列表 `(a, b)` 构建三组 CSR：`(undirected, in_adj, out_adj)`。
    pub fn build_all(
        n_nodes: usize,
        edge_pairs: &[(usize, usize)],
        directed: bool,
    ) -> (Self, Self, Self) {
        let mut undir_lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
        let mut in_lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
        let mut out_lists: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];

        for (ei, &(a, b)) in edge_pairs.iter().enumerate() {
            if a >= n_nodes || b >= n_nodes {
                continue;
            }
            let e = ei as u32;
            out_lists[a].push((b as u32, e));
            in_lists[b].push((a as u32, e));
            undir_lists[a].push((b as u32, e));
            if a != b {
                undir_lists[b].push((a as u32, e));
                if !directed {
                    out_lists[b].push((a as u32, e));
                    in_lists[a].push((b as u32, e));
                }
            }
        }
        (
            Self::from_lists(n_nodes, undir_lists),
            Self::from_lists(n_nodes, in_lists),
            Self::from_lists(n_nodes, out_lists),
        )
    }

    fn from_lists(n_nodes: usize, lists: Vec<Vec<(u32, u32)>>) -> Self {
        let mut offsets = Vec::with_capacity(n_nodes + 1);
        let mut neighbors = Vec::new();
        let mut edges = Vec::new();
        offsets.push(0);
        for list in lists {
            for (nb, e) in list {
                neighbors.push(nb);
                edges.push(e);
            }
            offsets.push(neighbors.len() as u32);
        }
        // WGSL 存储缓冲不允许 0 字节绑定：空图保底 1 个占位元素（offsets 区间仍为空）
        if neighbors.is_empty() {
            neighbors.push(0);
            edges.push(0);
        }
        Self {
            n_nodes,
            offsets,
            neighbors,
            edges,
        }
    }
}

// =============================================================================
// 2. Starlark 图规则符号代理（`n`、`nb`、`e`、`p`）
// =============================================================================

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct GraphNeighborProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    node_channels: Vec<String>,
}

starlark_simple_value!(GraphNeighborProxy);

impl fmt::Display for GraphNeighborProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<GraphNeighborProxy>")
    }
}

#[starlark_value(type = "graph_neighbor")]
impl<'v> StarlarkValue<'v> for GraphNeighborProxy {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let idx = self.node_channels.iter().position(|c| c == attribute)?;
        let id = self
            .arena
            .lock()
            .ok()?
            .push_node(SymOp::GraphNeighborChannel(idx as u32));
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct GraphEdgeProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    edge_channels: Vec<String>,
}

starlark_simple_value!(GraphEdgeProxy);

impl fmt::Display for GraphEdgeProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<GraphEdgeProxy>")
    }
}

#[starlark_value(type = "graph_edge")]
impl<'v> StarlarkValue<'v> for GraphEdgeProxy {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let idx = self.edge_channels.iter().position(|c| c == attribute)?;
        let id = self
            .arena
            .lock()
            .ok()?
            .push_node(SymOp::GraphEdgeChannel(idx as u32));
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct GraphParamProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    param_names: Vec<String>,
}

starlark_simple_value!(GraphParamProxy);

impl fmt::Display for GraphParamProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<GraphParamProxy>")
    }
}

#[starlark_value(type = "graph_params")]
impl<'v> StarlarkValue<'v> for GraphParamProxy {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let idx = self.param_names.iter().position(|p| p == attribute)?;
        let id = self.arena.lock().ok()?.push_node(SymOp::Const(idx as u32));
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct GraphNodeProxy {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    node_channels: Vec<String>,
    edge_channels: Vec<String>,
}

starlark_simple_value!(GraphNodeProxy);

impl fmt::Display for GraphNodeProxy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<GraphNodeProxy>")
    }
}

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

fn trace_reduce_call<'v>(
    this: &GraphNodeProxy,
    op: GraphReduceOp,
    dir: GraphDir,
    func: Value<'v>,
    default: Option<Value<'v>>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> Result<Value<'v>> {
    let default_id = match default {
        Some(dv) => value_to_sym_id(dv, &this.arena, "GraphReduce(default=)")?,
        None => this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(0.0),
    };
    let nb = eval.heap().alloc(GraphNeighborProxy {
        arena: Arc::clone(&this.arena),
        node_channels: this.node_channels.clone(),
    });
    let ed = eval.heap().alloc(GraphEdgeProxy {
        arena: Arc::clone(&this.arena),
        edge_channels: this.edge_channels.clone(),
    });
    let body_start = this
        .arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .nodes
        .len() as u32;
    // 兼容 2 参 `lambda nb, e:` 与 1 参 `lambda nb:`
    let res = match eval.eval_function(func, &[nb, ed], &[]) {
        Ok(v) => v,
        Err(e2) => match eval.eval_function(func, &[nb], &[]) {
            Ok(v) => v,
            Err(_) => {
                bail!("图归约体求值失败（需要 `lambda nb, e: ...` 或 `lambda nb: ...`）: {e2}")
            }
        },
    };
    let body_out = value_to_sym_id(res, &this.arena, "GraphReduce")?;
    let mut g = this
        .arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    let body_end = g.nodes.len() as u32;
    let body_len = body_end.saturating_sub(body_start);
    let id = g.push_node(SymOp::GraphReduce {
        op,
        dir,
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
fn graph_node_proxy_methods(builder: &mut MethodsBuilder) {
    fn sum<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(
            this,
            GraphReduceOp::Sum,
            GraphDir::Undirected,
            func,
            default,
            eval,
        )
    }

    fn mean<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(
            this,
            GraphReduceOp::Mean,
            GraphDir::Undirected,
            func,
            default,
            eval,
        )
    }

    fn max<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(
            this,
            GraphReduceOp::Max,
            GraphDir::Undirected,
            func,
            default,
            eval,
        )
    }

    fn min<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(
            this,
            GraphReduceOp::Min,
            GraphDir::Undirected,
            func,
            default,
            eval,
        )
    }

    fn in_sum<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Sum, GraphDir::In, func, default, eval)
    }

    fn in_mean<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Mean, GraphDir::In, func, default, eval)
    }

    fn in_max<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Max, GraphDir::In, func, default, eval)
    }

    fn in_min<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Min, GraphDir::In, func, default, eval)
    }

    fn out_sum<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Sum, GraphDir::Out, func, default, eval)
    }

    fn out_mean<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(
            this,
            GraphReduceOp::Mean,
            GraphDir::Out,
            func,
            default,
            eval,
        )
    }

    fn out_max<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Max, GraphDir::Out, func, default, eval)
    }

    fn out_min<'v>(
        this: &GraphNodeProxy,
        func: Value<'v>,
        #[starlark(require = named)] default: Option<Value<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        trace_reduce_call(this, GraphReduceOp::Min, GraphDir::Out, func, default, eval)
    }

    fn rand<'v>(this: &GraphNodeProxy, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let mut g = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        if g.mode != SymRuleMode::GraphNodeStep {
            bail!("n.rand() 仅允许在离散 `step=` 规则中使用");
        }
        let slot = g.next_rand_slot;
        g.next_rand_slot = g.next_rand_slot.wrapping_add(1);
        let id = g.push_node(SymOp::Rand(slot));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }
}

#[starlark_value(type = "graph_node")]
impl<'v> StarlarkValue<'v> for GraphNodeProxy {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("graph_node", graph_node_proxy_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let op = match attribute {
            "deg" => Some(SymOp::GraphDegree(GraphDir::Undirected)),
            "in_deg" => Some(SymOp::GraphDegree(GraphDir::In)),
            "out_deg" => Some(SymOp::GraphDegree(GraphDir::Out)),
            "t" => Some(SymOp::Time),
            "dt" => Some(SymOp::Dt),
            _ => self
                .node_channels
                .iter()
                .position(|c| c == attribute)
                .map(|i| SymOp::Channel(i as u32)),
        }?;
        let id = self.arena.lock().ok()?.push_node(op);
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

/// 追踪图/网络节点更新规则 `def rule(n, p): return {...}` 为统一 `CompiledSymRule`。
pub fn trace_graph_rule<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    mode: SymRuleMode,
    node_channels: &[String],
    edge_channels: &[String],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<CompiledSymRule> {
    if !matches!(
        mode,
        SymRuleMode::GraphNodeRate | SymRuleMode::GraphNodeStep
    ) {
        bail!("trace_graph_rule 仅支持 GraphNodeRate / GraphNodeStep 模式");
    }
    if param_names.len() != param_defaults.len() {
        bail!(
            "trace_graph_rule: param_names({}) 与 param_defaults({}) 长度不一致",
            param_names.len(),
            param_defaults.len()
        );
    }
    let mut arena = SymArena::with_mode(mode);
    // 前 P 个常量槽严格对应动态 params，确保滑块修改时 WGSL 与 Pipeline 100% 复用
    for &pv in param_defaults {
        arena.consts_f64.push(pv);
        arena.consts.push(pv as f32);
    }
    let shared = Arc::new(Mutex::new(arena));
    let n_proxy = eval.heap().alloc(GraphNodeProxy {
        arena: Arc::clone(&shared),
        node_channels: node_channels.to_vec(),
        edge_channels: edge_channels.to_vec(),
    });
    let p_proxy = eval.heap().alloc(GraphParamProxy {
        arena: Arc::clone(&shared),
        param_names: param_names.to_vec(),
    });

    let out = match eval.eval_function(func, &[n_proxy, p_proxy], &[]) {
        Ok(v) => v,
        Err(e2) => match eval.eval_function(func, &[n_proxy], &[]) {
            Ok(v) => v,
            Err(_) => bail!("图更新规则求值失败: {e2}"),
        },
    };
    let Some(dict) = DictRef::from_value(out) else {
        bail!(
            "图更新规则必须返回 dict（通道名 → 表达式），收到 {}",
            out.get_type()
        );
    };
    let mut update_ids: Vec<Option<u32>> = vec![None; node_channels.len()];
    for (k, v) in dict.iter() {
        let Some(key) = k.unpack_str() else {
            bail!("图更新规则返回 dict 的键必须是通道名字符串");
        };
        let Some(ch_idx) = node_channels.iter().position(|c| c == key) else {
            bail!("图更新规则返回了未声明的节点通道 `{key}`");
        };
        let node_id = value_to_sym_id(v, &shared, &format!("graph_rule[{key}]"))?;
        update_ids[ch_idx] = Some(node_id);
    }

    let g = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = g.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode,
        channel_names: node_channels.to_vec(),
        param_names: param_names.to_vec(),
        nodes: g.nodes.clone(),
        consts_f64: g.consts_f64.clone(),
        consts: g.consts.clone(),
        update_ids,
        ext_resources: g.ext_resources.clone(),
        param_bindings: g.param_bindings.clone(),
    })
}

/// Phase 3 沙箱单参数图规则追踪：`rule.rate(net, lambda n: {...})` / `rule.step(net, lambda n: {...})`。
pub fn trace_plan_graph_rule<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    scene_id: &str,
    mode: SymRuleMode,
    node_channels: &[String],
    edge_channels: &[String],
) -> Result<CompiledSymRule> {
    if !matches!(
        mode,
        SymRuleMode::GraphNodeRate | SymRuleMode::GraphNodeStep
    ) {
        bail!("trace_plan_graph_rule 仅支持 GraphNodeRate / GraphNodeStep 模式");
    }
    let shared = Arc::new(Mutex::new(SymArena::with_mode_physical(mode)));
    let n_proxy = eval.heap().alloc(GraphNodeProxy {
        arena: Arc::clone(&shared),
        node_channels: node_channels.to_vec(),
        edge_channels: edge_channels.to_vec(),
    });
    let _guard =
        crate::sym_handles::ActiveTraceGuard::enter(Arc::clone(&shared), scene_id.to_owned(), 0);
    let out = eval
        .eval_function(func, &[n_proxy], &[])
        .map_err(|e| anyhow::anyhow!("图规则追踪失败（期望单参数 `lambda n: {{...}}`）: {e}"))?;
    let Some(dict) = DictRef::from_value(out) else {
        bail!(
            "图规则必须返回 dict（节点通道名 → 表达式），收到 {}",
            out.get_type()
        );
    };
    let mut update_ids: Vec<Option<u32>> = vec![None; node_channels.len()];
    for (k, v) in dict.iter() {
        let Some(key) = k.unpack_str() else {
            bail!("图规则返回 dict 的键必须是节点通道名字符串");
        };
        let Some(ch_idx) = node_channels.iter().position(|c| c == key) else {
            bail!("图规则返回了未声明的节点通道 `{key}`");
        };
        update_ids[ch_idx] = Some(value_to_sym_id(v, &shared, &format!("graph_rule[{key}]"))?);
    }
    let g = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(ref msg) = g.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode,
        channel_names: node_channels.to_vec(),
        param_names: Vec::new(),
        nodes: g.nodes.clone(),
        consts_f64: g.consts_f64.clone(),
        consts: g.consts.clone(),
        update_ids,
        ext_resources: g.ext_resources.clone(),
        param_bindings: g.param_bindings.clone(),
    })
}

// =============================================================================
// 3. CPU 同步 Jacobi 步进（与 WGSL 逐位一致的 hash01_u32 & GraphReduce 语义）
// =============================================================================

#[inline]
fn hash01_u32(a: u32, b: u32, c: u32) -> f32 {
    let mut h =
        a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    ((h >> 8) as f32) * (1.0 / 16_777_216.0_f32)
}

#[derive(Clone, Copy, Debug)]
pub struct GraphStepCtx {
    pub n_nodes: usize,
    pub n_edges: usize,
    pub t: f32,
    pub dt: f32,
    pub step_seq: u32,
}

fn mark_inner_body_nodes(nodes: &[SymOp]) -> Vec<bool> {
    let mut inner = vec![false; nodes.len()];
    for op in nodes {
        if let SymOp::GraphReduce {
            body_start,
            body_len,
            ..
        } = *op
        {
            let start = body_start as usize;
            let end = (start + body_len as usize).min(nodes.len());
            for slot in &mut inner[start..end] {
                *slot = true;
            }
        }
    }
    inner
}

#[allow(clippy::too_many_arguments)]
fn eval_node_op_f32(
    op: &SymOp,
    vals: &[f32],
    rule: &CompiledSymRule,
    params: &[f32],
    u: usize,
    nb: Option<usize>,
    edge: Option<usize>,
    n_nodes: usize,
    n_edges: usize,
    cur_nodes: &[f32],
    cur_edges: &[f32],
    csr_undir: &GraphCsr,
    csr_in: &GraphCsr,
    csr_out: &GraphCsr,
    ctx: GraphStepCtx,
) -> Result<f32> {
    let v = match *op {
        SymOp::CoordX => cur_nodes.get(u).copied().unwrap_or(0.0),
        SymOp::CoordY => cur_nodes.get(n_nodes + u).copied().unwrap_or(0.0),
        SymOp::CoordZ => cur_nodes.get(2 * n_nodes + u).copied().unwrap_or(0.0),
        SymOp::Time => ctx.t,
        SymOp::Dt => ctx.dt,
        SymOp::Const(idx) => rule.resolve_const_f32(params, idx),
        SymOp::Param(pi) => rule.resolve_param_f32(params, pi),
        SymOp::Channel(k) => cur_nodes
            .get(k as usize * n_nodes + u)
            .copied()
            .unwrap_or(0.0),
        SymOp::GraphDegree(dir) => {
            let csr = match dir {
                GraphDir::Undirected => csr_undir,
                GraphDir::In => csr_in,
                GraphDir::Out => csr_out,
            };
            let s = csr.offsets[u];
            let e = csr.offsets[u + 1];
            (e - s) as f32
        }
        SymOp::GraphNeighborChannel(k) => {
            let nb_idx = nb.unwrap_or(u);
            cur_nodes
                .get(k as usize * n_nodes + nb_idx)
                .copied()
                .unwrap_or(0.0)
        }
        SymOp::GraphEdgeChannel(k) => {
            let e_idx = edge.unwrap_or(0);
            cur_edges
                .get(k as usize * n_edges.max(1) + e_idx)
                .copied()
                .unwrap_or(0.0)
        }
        SymOp::Rand(slot) => hash01_u32((u as u32) ^ ctx.step_seq, slot, 0x517C_C1B7),
        SymOp::PowI(a, n) => powi_f32(vals[a as usize], n),
        SymOp::Unary(uop, a) => eval_unary_f32(uop, vals[a as usize]),
        SymOp::Binary(bop, a, b) => eval_binary_f32(bop, vals[a as usize], vals[b as usize]),
        SymOp::Cmp(cop, a, b) => eval_cmp_f32(cop, vals[a as usize], vals[b as usize]),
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
        SymOp::GraphReduce { .. } => {
            bail!("图规则不支持嵌套邻居归约（GraphReduce），请拆分为独立通道或单层归约");
        }
        ref other => {
            bail!("图规则遇到不支持的算子: {other:?}");
        }
    };
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
fn step_sym_graph_pass_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    csr_undir: &GraphCsr,
    csr_in: &GraphCsr,
    csr_out: &GraphCsr,
    base_nodes: &[f32],
    eval_nodes: &[f32],
    cur_edges: &[f32],
    next_nodes: &mut [f32],
    ctx: GraphStepCtx,
    add_dt: bool,
    dt_mul: f32,
    bounds: &[Option<[f32; 2]>],
) -> Result<()> {
    let n_nodes = ctx.n_nodes;
    let n_ch = rule.channel_names.len();
    let inner_mask = mark_inner_body_nodes(&rule.nodes);
    let mut vals = vec![0.0_f32; rule.nodes.len()];

    for u in 0..n_nodes {
        for (idx, op) in rule.nodes.iter().enumerate() {
            if inner_mask[idx] {
                continue;
            }
            if let SymOp::GraphReduce {
                op: rop,
                dir,
                default,
                body_start,
                body_len,
                body_out,
            } = *op
            {
                let csr = match dir {
                    GraphDir::Undirected => csr_undir,
                    GraphDir::In => csr_in,
                    GraphDir::Out => csr_out,
                };
                let s = csr.offsets[u] as usize;
                let e = csr.offsets[u + 1] as usize;
                let deg = e.saturating_sub(s);
                if deg == 0 {
                    vals[idx] = vals[default as usize];
                    continue;
                }
                let mut acc = match rop {
                    GraphReduceOp::Sum | GraphReduceOp::Mean => 0.0_f32,
                    GraphReduceOp::Max => f32::NEG_INFINITY,
                    GraphReduceOp::Min => f32::INFINITY,
                };
                let b_start = body_start as usize;
                let b_end = (b_start + body_len as usize).min(rule.nodes.len());
                for k in s..e {
                    let nb_idx = csr.neighbors[k] as usize;
                    let e_idx = csr.edges[k] as usize;
                    for bi in b_start..b_end {
                        vals[bi] = eval_node_op_f32(
                            &rule.nodes[bi],
                            &vals,
                            rule,
                            params,
                            u,
                            Some(nb_idx),
                            Some(e_idx),
                            n_nodes,
                            ctx.n_edges,
                            eval_nodes,
                            cur_edges,
                            csr_undir,
                            csr_in,
                            csr_out,
                            ctx,
                        )?;
                    }
                    let term = vals[body_out as usize];
                    match rop {
                        GraphReduceOp::Sum | GraphReduceOp::Mean => acc += term,
                        GraphReduceOp::Max => {
                            if term > acc {
                                acc = term;
                            }
                        }
                        GraphReduceOp::Min => {
                            if term < acc {
                                acc = term;
                            }
                        }
                    }
                }
                vals[idx] = match rop {
                    GraphReduceOp::Mean => acc / (deg as f32),
                    _ => acc,
                };
            } else {
                vals[idx] = eval_node_op_f32(
                    op,
                    &vals,
                    rule,
                    params,
                    u,
                    None,
                    None,
                    n_nodes,
                    ctx.n_edges,
                    eval_nodes,
                    cur_edges,
                    csr_undir,
                    csr_in,
                    csr_out,
                    ctx,
                )?;
            }
        }

        for c in 0..n_ch {
            let slot = c * n_nodes + u;
            let base_v = base_nodes[slot];
            let mut next_v = match rule.update_ids.get(c).copied().flatten() {
                Some(out_id) => {
                    let v = vals[out_id as usize];
                    if add_dt { base_v + dt_mul * v } else { v }
                }
                None => base_v,
            };
            if let Some(Some([lo, hi])) = bounds.get(c) {
                next_v = next_v.clamp(*lo, *hi);
            }
            next_nodes[slot] = next_v;
        }
    }
    Ok(())
}

/// CPU 同步 Jacobi 图步进：统一支持 `Step` / `Euler` / `Rk2`。
#[allow(clippy::too_many_arguments)]
pub fn step_sym_graph_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    csr_undir: &GraphCsr,
    csr_in: &GraphCsr,
    csr_out: &GraphCsr,
    cur_nodes: &[f32],
    cur_edges: &[f32],
    next_nodes: &mut [f32],
    ctx: GraphStepCtx,
    integrator: RuleIntegrator,
    bounds: &[Option<[f32; 2]>],
) -> Result<()> {
    let n_nodes = ctx.n_nodes;
    let n_ch = rule.channel_names.len();
    if cur_nodes.len() < n_nodes * n_ch || next_nodes.len() < n_nodes * n_ch {
        bail!("step_sym_graph_f32: 节点状态缓冲长度不足");
    }
    match integrator {
        RuleIntegrator::Step => step_sym_graph_pass_f32(
            rule, params, csr_undir, csr_in, csr_out, cur_nodes, cur_nodes, cur_edges, next_nodes,
            ctx, false, ctx.dt, bounds,
        ),
        RuleIntegrator::Euler => step_sym_graph_pass_f32(
            rule, params, csr_undir, csr_in, csr_out, cur_nodes, cur_nodes, cur_edges, next_nodes,
            ctx, true, ctx.dt, bounds,
        ),
        RuleIntegrator::Rk2 => {
            let mut mid = cur_nodes.to_vec();
            step_sym_graph_pass_f32(
                rule,
                params,
                csr_undir,
                csr_in,
                csr_out,
                cur_nodes,
                cur_nodes,
                cur_edges,
                &mut mid,
                ctx,
                true,
                0.5 * ctx.dt,
                bounds,
            )?;
            let mut mid_ctx = ctx;
            mid_ctx.t += 0.5 * ctx.dt;
            step_sym_graph_pass_f32(
                rule, params, csr_undir, csr_in, csr_out, cur_nodes, &mid, cur_edges, next_nodes,
                mid_ctx, true, ctx.dt, bounds,
            )
        }
        RuleIntegrator::Rk45 => bail!("sc.graph_state 不支持 Rk45，请使用 Euler / Rk2 / Step"),
    }
}

// =============================================================================
// 4. 图规则 WGSL Compute Shader 编译（CSR 邻接缓冲 + 100% CPU 一致）
// =============================================================================

fn emit_wgsl_op_expr(
    op: &SymOp,
    indent: &str,
    idx: usize,
    in_loop: bool,
    out: &mut String,
) -> Result<()> {
    match *op {
        SymOp::CoordX => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = nodes_cur[u];");
        }
        SymOp::CoordY => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = nodes_cur[n_nodes + u];");
        }
        SymOp::CoordZ => {
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = nodes_cur[2u * n_nodes + u];"
            );
        }
        SymOp::Time => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = uni.time_dt.x;");
        }
        SymOp::Dt => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = uni.time_dt.y;");
        }
        SymOp::Const(c) => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = consts[{c}u];");
        }
        SymOp::Channel(k) => {
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = nodes_cur[{k}u * n_nodes + u];"
            );
        }
        SymOp::GraphDegree(dir) => {
            let off_base = match dir {
                GraphDir::Undirected => "0u",
                GraphDir::In => "uni.csr_bases.x",
                GraphDir::Out => "(2u * uni.csr_bases.x)",
            };
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = f32(csr_off[{off_base} + u + 1u] - csr_off[{off_base} + u]);"
            );
        }
        SymOp::GraphNeighborChannel(k) => {
            if !in_loop {
                bail!("GraphNeighborChannel 只能出现在 GraphReduce 循环体内部");
            }
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = nodes_cur[{k}u * n_nodes + nb_u];"
            );
        }
        SymOp::GraphEdgeChannel(k) => {
            if !in_loop {
                bail!("GraphEdgeChannel 只能出现在 GraphReduce 循环体内部");
            }
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = edges_cur[{k}u * n_edges + e_u];"
            );
        }
        SymOp::Rand(slot) => {
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = hash01_u32(u ^ uni.dims.z, {slot}u, 0x517CC1B7u);"
            );
        }
        SymOp::PowI(a, n) => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = powi_f32(v{a}, {n}i);");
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
                SymUnaryOp::Log10 => format!("(log(v{a}) * 0.4342944819)"),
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
            let _ = writeln!(out, "{indent}let v{idx}: f32 = {expr};");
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
                SymBinaryOp::Hypot => format!("length(vec2<f32>(v{a}, v{b}))"),
                SymBinaryOp::Atan2 => format!("atan2(v{a}, v{b})"),
                SymBinaryOp::And => format!("select(0.0, 1.0, (v{a} != 0.0) && (v{b} != 0.0))"),
                SymBinaryOp::Or => format!("select(0.0, 1.0, (v{a} != 0.0) || (v{b} != 0.0))"),
                SymBinaryOp::Xor => format!("select(0.0, 1.0, (v{a} != 0.0) != (v{b} != 0.0))"),
            };
            let _ = writeln!(out, "{indent}let v{idx}: f32 = {expr};");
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
                out,
                "{indent}let v{idx}: f32 = select(0.0, 1.0, v{a} {sym} v{b});"
            );
        }
        SymOp::Clip(a, lo, hi) => {
            let _ = writeln!(out, "{indent}let v{idx}: f32 = clamp(v{a}, v{lo}, v{hi});");
        }
        SymOp::Where(c, x, y) => {
            let _ = writeln!(
                out,
                "{indent}let v{idx}: f32 = select(v{y}, v{x}, v{c} != 0.0);"
            );
        }
        SymOp::GraphReduce { .. } => {
            bail!("图规则 WGSL 编译器不支持嵌套邻居归约（GraphReduce），请拆分为单层归约");
        }
        ref other => {
            bail!("图规则 WGSL 编译器遇到不支持的算子: {other:?}");
        }
    }
    Ok(())
}

/// 将图更新规则编译为 WGSL Compute Shader（CSR 同步 Jacobi 步进，统一支持 `Step` / `Euler` / `Rk2`）。
pub fn compile_sym_graph_to_wgsl(
    rule: &CompiledSymRule,
    integrator: RuleIntegrator,
    bounds: &[Option<[f32; 2]>],
) -> Result<CompiledWgslRule> {
    if matches!(integrator, RuleIntegrator::Rk45) {
        bail!("sc.graph_state WGSL 编译器不支持 Rk45，请使用 Euler / Rk2 / Step");
    }
    for (i, &c) in rule.consts_f64.iter().enumerate() {
        let cf = c as f32;
        if !c.is_finite() || !cf.is_finite() {
            bail!("图规则第 {i} 号常量 ({c}) 超出 WGSL f32 有限范围");
        }
    }
    for (c, b) in bounds.iter().enumerate() {
        if let Some([lo, hi]) = b {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                bail!("图规则通道 {c} 的 bounds ([{lo}, {hi}]) 无效");
            }
        }
    }
    let inner_mask = mark_inner_body_nodes(&rule.nodes);
    let mut body = String::with_capacity(2048);

    for (idx, op) in rule.nodes.iter().enumerate() {
        if inner_mask[idx] {
            continue;
        }
        if let SymOp::GraphReduce {
            op: rop,
            dir,
            default,
            body_start,
            body_len,
            body_out,
        } = *op
        {
            let (off_base, nb_base) = match dir {
                GraphDir::Undirected => ("0u", "0u"),
                GraphDir::In => ("uni.csr_bases.x", "uni.csr_bases.y"),
                GraphDir::Out => ("(2u * uni.csr_bases.x)", "uni.csr_bases.z"),
            };
            let _ = writeln!(body, "    var v{idx}: f32 = v{default};");
            let _ = writeln!(body, "    {{");
            let _ = writeln!(body, "        let s_{idx}: u32 = csr_off[{off_base} + u];");
            let _ = writeln!(
                body,
                "        let e_{idx}: u32 = csr_off[{off_base} + u + 1u];"
            );
            let _ = writeln!(body, "        if (e_{idx} > s_{idx}) {{");
            let init_val = match rop {
                GraphReduceOp::Sum | GraphReduceOp::Mean => "0.0",
                GraphReduceOp::Max => "-3.402823e38",
                GraphReduceOp::Min => "3.402823e38",
            };
            let _ = writeln!(body, "            var acc_{idx}: f32 = {init_val};");
            let _ = writeln!(
                body,
                "            for (var k_{idx}: u32 = s_{idx}; k_{idx} < e_{idx}; k_{idx} = k_{idx} + 1u) {{"
            );
            let _ = writeln!(
                body,
                "                let nb_u: u32 = csr_nb[{nb_base} + k_{idx}];"
            );
            let _ = writeln!(
                body,
                "                let e_u: u32 = csr_e[{nb_base} + k_{idx}];"
            );
            let b_start = body_start as usize;
            let b_end = (b_start + body_len as usize).min(rule.nodes.len());
            for bi in b_start..b_end {
                emit_wgsl_op_expr(&rule.nodes[bi], "                ", bi, true, &mut body)?;
            }
            match rop {
                GraphReduceOp::Sum | GraphReduceOp::Mean => {
                    let _ = writeln!(body, "                acc_{idx} = acc_{idx} + v{body_out};");
                }
                GraphReduceOp::Max => {
                    let _ = writeln!(
                        body,
                        "                acc_{idx} = max(acc_{idx}, v{body_out});"
                    );
                }
                GraphReduceOp::Min => {
                    let _ = writeln!(
                        body,
                        "                acc_{idx} = min(acc_{idx}, v{body_out});"
                    );
                }
            }
            let _ = writeln!(body, "            }}");
            match rop {
                GraphReduceOp::Mean => {
                    let _ = writeln!(
                        body,
                        "            v{idx} = acc_{idx} / f32(e_{idx} - s_{idx});"
                    );
                }
                _ => {
                    let _ = writeln!(body, "            v{idx} = acc_{idx};");
                }
            }
            let _ = writeln!(body, "        }}");
            let _ = writeln!(body, "    }}");
        } else {
            emit_wgsl_op_expr(op, "    ", idx, false, &mut body)?;
        }
    }

    let mut writes = String::new();
    for (c, out_opt) in rule.update_ids.iter().enumerate() {
        let base_expr = match *out_opt {
            Some(oid) => match integrator {
                RuleIntegrator::Step => format!("v{oid}"),
                RuleIntegrator::Euler => {
                    format!("(nodes_cur[{c}u * n_nodes + u] + uni.time_dt.y * v{oid})")
                }
                RuleIntegrator::Rk2 => {
                    format!(
                        "(nodes_base[{c}u * n_nodes + u] + select(uni.time_dt.y, 0.5 * uni.time_dt.y, uni.dims.w == 0u) * v{oid})"
                    )
                }
                RuleIntegrator::Rk45 => unreachable!("已前置校验"),
            },
            None => match integrator {
                RuleIntegrator::Rk2 => format!("nodes_base[{c}u * n_nodes + u]"),
                _ => format!("nodes_cur[{c}u * n_nodes + u]"),
            },
        };
        let clamped = match bounds.get(c).copied().flatten() {
            Some([lo, hi]) => match (lo.is_finite(), hi.is_finite()) {
                (true, true) => format!("clamp({base_expr}, {lo:?}, {hi:?})"),
                (true, false) => format!("max({base_expr}, {lo:?})"),
                (false, true) => format!("min({base_expr}, {hi:?})"),
                (false, false) => base_expr,
            },
            None => base_expr,
        };
        let _ = writeln!(writes, "    nodes_next[{c}u * n_nodes + u] = {clamped};");
    }

    let rk2_binding = if integrator == RuleIntegrator::Rk2 {
        "@group(0) @binding(8) var<storage, read> nodes_base: array<f32>;\n"
    } else {
        ""
    };

    let wgsl = format!(
        r#"struct GraphUniform {{
    dims: vec4<u32>,      // n_nodes, n_edges, step_seq, rk2_stage
    csr_bases: vec4<u32>, // off_stride (n_nodes+1), in_nb_base, out_nb_base, 0
    time_dt: vec4<f32>,   // t, dt, 0, 0
}};

@group(0) @binding(0) var<uniform> uni: GraphUniform;
@group(0) @binding(1) var<storage, read> consts: array<f32>;
@group(0) @binding(2) var<storage, read> nodes_cur: array<f32>;
@group(0) @binding(3) var<storage, read> edges_cur: array<f32>;
@group(0) @binding(4) var<storage, read_write> nodes_next: array<f32>;
@group(0) @binding(5) var<storage, read> csr_off: array<u32>;
@group(0) @binding(6) var<storage, read> csr_nb: array<u32>;
@group(0) @binding(7) var<storage, read> csr_e: array<u32>;
{rk2_binding}
fn hash01_u32(a: u32, b: u32, c: u32) -> f32 {{
    var h: u32 = (a * 0x9E3779B9u) ^ (b * 0x85EBCA6Bu) ^ (c * 0xC2B2AE35u);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}}

fn powi_f32(base_in: f32, exp_in: i32) -> f32 {{
    if (exp_in == 0i) {{ return 1.0; }}
    var b: f32 = base_in;
    var neg: bool = exp_in < 0i;
    var e: u32 = u32(select(exp_in, -exp_in, neg));
    var acc: f32 = 1.0;
    loop {{
        if (e == 0u) {{ break; }}
        if ((e & 1u) == 1u) {{ acc = acc * b; }}
        e = e >> 1u;
        if (e > 0u) {{ b = b * b; }}
    }}
    return select(acc, 1.0 / acc, neg);
}}

fn dyn_pow_f32(base_in: f32, exp_in: f32) -> f32 {{
    if (base_in == 0.0 && exp_in == 0.0) {{ return 1.0; }}
    if (base_in >= 0.0) {{ return pow(base_in, exp_in); }}
    let r = round(exp_in);
    if (abs(exp_in - r) < 1e-6 && abs(r) <= 1024.0) {{
        return powi_f32(base_in, i32(r));
    }}
    return bitcast<f32>(0x7FC00000u);
}}

@compute @workgroup_size(64, 1, 1)
fn cs_graph_step(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let u: u32 = gid.x;
    let n_nodes: u32 = uni.dims.x;
    let n_edges: u32 = max(uni.dims.y, 1u);
    if (u >= n_nodes) {{
        return;
    }}
{body}{writes}}}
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{base_globals_builder, tutor_dialect};
    use starlark::environment::Module;
    use starlark::syntax::AstModule;

    fn trace_fn(
        src: &str,
        fn_name: &str,
        mode: SymRuleMode,
        n_ch: &[&str],
        e_ch: &[&str],
        params: &[(&str, f64)],
    ) -> CompiledSymRule {
        let globals = base_globals_builder().build();
        let ast = AstModule::parse("graph.star", src.to_owned(), &tutor_dialect()).unwrap();
        let nc: Vec<String> = n_ch.iter().map(|s| (*s).to_owned()).collect();
        let ec: Vec<String> = e_ch.iter().map(|s| (*s).to_owned()).collect();
        let pn: Vec<String> = params.iter().map(|(k, _)| (*k).to_owned()).collect();
        let pv: Vec<f64> = params.iter().map(|(_, v)| *v).collect();
        Module::with_temp_heap(|m| {
            let mut eval = Evaluator::new(&m);
            eval.eval_module(ast, &globals).unwrap();
            let f = m.get(fn_name).unwrap();
            trace_graph_rule(&mut eval, f, mode, &nc, &ec, &pn, &pv).unwrap()
        })
    }

    #[test]
    fn graph_reduce_kuramoto_isolated_defaults_and_directed_in_out() {
        // 1. Kuramoto: 节点 0,1,2 连成三角形，节点 3 为孤立节点（默认归约 0.0）
        let rule = trace_fn(
            r#"
def kuramoto(n, p):
    return {
        "theta": n.omega + p.K * n.sum(lambda nb, e: e.w * np.sin(nb.theta - n.theta)),
        "avg_nb": n.mean(lambda nb, e: nb.theta, default=-7.5),
    }
"#,
            "kuramoto",
            SymRuleMode::GraphNodeRate,
            &["x", "y", "z", "theta", "omega", "avg_nb"],
            &["w"],
            &[("K", 2.0)],
        );
        let (u_csr, i_csr, o_csr) = GraphCsr::build_all(4, &[(0, 1), (1, 2), (2, 0)], false);
        let mut cur = vec![0.0_f32; 6 * 4];
        // theta = [0.0, 1.0, 2.0, 0.5], omega = [0.1, 0.2, 0.3, 0.4]
        cur[3 * 4..4 * 4].copy_from_slice(&[0.0, 1.0, 2.0, 0.5]);
        cur[4 * 4..5 * 4].copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
        let edges = vec![1.0_f32, 1.0, 1.0];
        let mut nxt = vec![0.0_f32; 6 * 4];
        let ctx = GraphStepCtx {
            n_nodes: 4,
            n_edges: 3,
            t: 0.0,
            dt: 0.1,
            step_seq: 0,
        };
        step_sym_graph_f32(
            &rule,
            &[2.0],
            &u_csr,
            &i_csr,
            &o_csr,
            &cur,
            &edges,
            &mut nxt,
            ctx,
            RuleIntegrator::Euler,
            &[None; 6],
        )
        .unwrap();
        // 节点 0 期望 dtheta/dt = 0.1 + 2.0 * (sin(1.0) + sin(2.0))
        let exp0 = 0.0 + 0.1 * (0.1 + 2.0 * (1.0_f32.sin() + 2.0_f32.sin()));
        assert!(
            (nxt[3 * 4] - exp0).abs() < 1e-5,
            "got {}, exp {exp0}",
            nxt[3 * 4]
        );
        // 孤立节点 3：sum 返回默认 0.0 -> dtheta/dt = omega = 0.4；mean 返回显式 default=-7.5
        assert!((nxt[3 * 4 + 3] - (0.5 + 0.1 * 0.4)).abs() < 1e-5);
        assert!((nxt[5 * 4 + 3] - (0.0 + 0.1 * -7.5)).abs() < 1e-5);

        // 2. 有向图 in_deg / out_deg / in_sum / out_sum 严格区分方向
        let dir_rule = trace_fn(
            r#"
def step(n, p):
    return {
        "in_s": n.in_sum(lambda nb, e: nb.val),
        "out_s": n.out_sum(lambda nb, e: nb.val),
        "deg_diff": n.in_deg - n.out_deg,
    }
"#,
            "step",
            SymRuleMode::GraphNodeStep,
            &["x", "y", "z", "val", "in_s", "out_s", "deg_diff"],
            &["w"],
            &[],
        );
        // 有向边 0 -> 1, 0 -> 2
        let (du, di, do_) = GraphCsr::build_all(3, &[(0, 1), (0, 2)], true);
        let mut dcur = vec![0.0_f32; 7 * 3];
        dcur[3 * 3..4 * 3].copy_from_slice(&[10.0, 20.0, 30.0]);
        let mut dnxt = vec![0.0_f32; 7 * 3];
        step_sym_graph_f32(
            &dir_rule,
            &[],
            &du,
            &di,
            &do_,
            &dcur,
            &[1.0, 1.0],
            &mut dnxt,
            GraphStepCtx {
                n_nodes: 3,
                n_edges: 2,
                t: 0.0,
                dt: 1.0,
                step_seq: 0,
            },
            RuleIntegrator::Step,
            &[None; 7],
        )
        .unwrap();
        // 节点 0：in_sum=0, out_sum=20+30=50, in_deg-out_deg=-2
        assert_eq!(dnxt[4 * 3], 0.0);
        assert_eq!(dnxt[5 * 3], 50.0);
        assert_eq!(dnxt[6 * 3], -2.0);
        // 节点 1：in_sum=10, out_sum=0, in_deg-out_deg=+1
        assert_eq!(dnxt[4 * 3 + 1], 10.0);
        assert_eq!(dnxt[5 * 3 + 1], 0.0);
        assert_eq!(dnxt[6 * 3 + 1], 1.0);

        // 3. WGSL 代码生成通过（单 7 槽紧凑 CSR 布局，满足 WebGPU 8 Storage Buffer 硬限）
        let wgsl = compile_sym_graph_to_wgsl(&rule, RuleIntegrator::Euler, &[None; 6]).unwrap();
        assert!(wgsl.wgsl.contains("fn cs_graph_step"));
        assert!(wgsl.wgsl.contains("csr_off"));
    }
}
