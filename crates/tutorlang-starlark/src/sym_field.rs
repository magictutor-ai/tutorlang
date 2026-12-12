use std::collections::hash_map::DefaultHasher;
use std::fmt::{self, Write as _};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use allocative::Allocative;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use starlark::any::ProvidesStaticType;
use starlark::environment::{Methods, MethodsBuilder, MethodsStatic};
use starlark::eval::Evaluator;
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::dict::DictRef;
use starlark::values::float::StarlarkFloat;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};

/// 符号一元运算（1:1 映射至 WGSL 与 CPU 求值器）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymUnaryOp {
    Neg,
    Not,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Exp,
    Ln,
    Log10,
    Sqrt,
    Abs,
    Sign,
    Floor,
    Ceil,
    Round,
    Sq,
    Cube,
    Recip,
}

/// 符号二元运算。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Max,
    Min,
    Hypot,
    Atan2,
    And,
    Or,
    Xor,
}

/// 符号逐元素比较运算（输出 `0.0` 或 `1.0`，供 `np.where` 使用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymCmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

/// 网格场离散邻域算子（含遗留格点单位变体与 Phase 3 物理格距 `Phys*` 变体）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymNeighborOp {
    /// 2D 5 点 / 3D 7 点拉普拉斯（格点单位）
    Lap,
    LapX,
    LapY,
    LapZ,
    /// 中心差分梯度 `0.5 * (f(i+1) - f(i-1))`（格点单位）
    GradX,
    GradY,
    GradZ,
    /// 物理世界坐标拉普拉斯（按各轴分别除以 `dx²` / `dy²` / `dz²`）
    PhysLap,
    PhysLapX,
    PhysLapY,
    PhysLapZ,
    /// 物理世界坐标中心差分梯度（分别除以 `2*dx` / `2*dy` / `2*dz`）
    PhysGradX,
    PhysGradY,
    PhysGradZ,
}

impl SymNeighborOp {
    /// 将格点单位算子提升为物理格距算子。
    #[inline]
    pub const fn to_physical(self) -> Self {
        match self {
            Self::Lap | Self::PhysLap => Self::PhysLap,
            Self::LapX | Self::PhysLapX => Self::PhysLapX,
            Self::LapY | Self::PhysLapY => Self::PhysLapY,
            Self::LapZ | Self::PhysLapZ => Self::PhysLapZ,
            Self::GradX | Self::PhysGradX => Self::PhysGradX,
            Self::GradY | Self::PhysGradY => Self::PhysGradY,
            Self::GradZ | Self::PhysGradZ => Self::PhysGradZ,
        }
    }
}

/// 图邻接归约算子（独立于固定网格 `Neighbor` 算子）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GraphReduceOp {
    Sum,
    Mean,
    Max,
    Min,
}

/// 图邻接遍历方向（有向图区分入邻与出邻，无向图统一用 `Undirected`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GraphDir {
    Undirected,
    In,
    Out,
}

/// 粒子空间邻域归约算子（`i.neighbors(r_cut).sum/mean/max/min/any/count(...)`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Any,
    Count,
}

/// 粒子自身可读属性（`i.x/y/z/vx/vy/vz/mass/charge/sigma/species/<attr>`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartProp {
    X,
    Y,
    Z,
    Vx,
    Vy,
    Vz,
    Mass,
    Charge,
    Sigma,
    Species,
    Attr(u32),
}

/// 粒子邻域归约体内邻居可读属性（`j.dx/dy/dz/dist/x/y/z/vx/vy/vz/dvx/dvy/dvz/mass/charge/sigma/species/<attr>`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PartNbProp {
    Dx,
    Dy,
    Dz,
    Dist,
    X,
    Y,
    Z,
    Vx,
    Vy,
    Vz,
    Dvx,
    Dvy,
    Dvz,
    Mass,
    Charge,
    Sigma,
    Species,
    Attr(u32),
}

/// 规则追踪模式（编译期隔离初值 / 0D / 网格 / 图 / 粒子连续与离散的合法算子）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Allocative)]
pub enum SymRuleMode {
    #[default]
    StaticField,
    FieldInit,
    FieldRate,
    FieldStep,
    SystemRate,
    SystemStep,
    GraphNodeRate,
    GraphNodeStep,
    ParticleRate,
    ParticleStep,
}

/// 时间积分格式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuleIntegrator {
    Step,
    Euler,
    Rk2,
    Rk45,
}

/// 网格场外边界规则。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum EdgeMode {
    /// 越界取边界值（零通量 Neumann）
    #[default]
    Clamp,
    /// 周期边界
    Periodic,
    /// 外边界钉为常数（Dirichlet）
    Dirichlet(f64),
}

/// SSA 计算图节点（每个节点对应一条求值指令）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SymOp {
    CoordX,
    CoordY,
    CoordZ,
    /// 不可变字面常量槽索引（`consts_f64[idx]` / `consts[idx]`）。
    Const(u32),
    /// 独立热更新参数槽索引（指向 `param_bindings[idx] -> InputId`，与 `Const` 严格物理隔离）。
    Param(u32),
    /// 读取外部状态（0D / 标量通道）在指定时间层（`0=Stage, 1=StepStart, 2=Committed`）的值。
    ReadExt {
        resource_slot: u32,
        layer: u8,
    },
    /// 在连续世界坐标 `(wx, wy[, wz])` 处采样外部网格场资源（`resource_slot` 指向 `ext_resources`，保持 `SymOp: Copy + Eq + Hash`）。
    SampleExt {
        resource_slot: u32,
        wx: u32,
        wy: u32,
        wz: Option<u32>,
        layer: u8,
    },
    Unary(SymUnaryOp, u32),
    Binary(SymBinaryOp, u32, u32),
    /// 严格整数幂（展开为快速幂连乘，保留负底数符号，支持负指数）。
    PowI(u32, i32),
    Cmp(SymCmpOp, u32, u32),
    Clip(u32, u32, u32),
    Where(u32, u32, u32),
    // --- 动态场 / 0D 系统扩展节点 ---
    GridI,
    GridJ,
    GridK,
    GridNx,
    GridNy,
    GridNz,
    /// 物理网格步长 `dx = (x1 - x0) / nx`、`dy = (y1 - y0) / ny`、`dz = (z1 - z0) / nz`。
    GridDx,
    GridDy,
    GridDz,
    Time,
    Dt,
    Edge,
    Edist,
    /// 读取第 k 个状态/静态通道在当前格点（或 0D 系统）的值。
    Channel(u32),
    /// 读取第 k 个通道在相对格点偏移 `(ix + di, iy + dj, iz + dk)` 处的值（支撑交错 Yee 网格、高阶模板与复合通量求导）。
    ChannelAt {
        ch: u32,
        di: i8,
        dj: i8,
        dk: i8,
    },
    /// 在连续世界坐标 `(wx, wy[, wz])` 处对第 k 个通道做双线性/三线性插值采样（支撑半拉格朗日平流等）。
    SampleWorld {
        ch: u32,
        wx: u32,
        wy: u32,
        wz: Option<u32>,
    },
    /// 读取第 k 个通道的离散邻域算子（仅网格场更新图允许）。
    Neighbor(SymNeighborOp, u32),
    /// 初值确定性格点噪声（仅初值图允许）。
    Noise(u32),
    /// 每步确定性伪随机数 `[0, 1)`（仅离散 `step=` 模式允许）。
    Rand(u32),
    // --- 图/网络专用邻接归约节点（独立于固定网格 `Neighbor`）---
    /// 当前节点度数（`deg` / `in_deg` / `out_deg`）。
    GraphDegree(GraphDir),
    /// 归约体内读取邻居节点的第 k 个通道（`nb.<ch>`）。
    GraphNeighborChannel(u32),
    /// 归约体内读取连接边的第 k 个通道（`e.<ch>`）。
    GraphEdgeChannel(u32),
    /// 邻接归约算子：`body_start..body_start+body_len` 为共享 Arena 中的内联子图，孤立节点返回 `default`。
    GraphReduce {
        op: GraphReduceOp,
        dir: GraphDir,
        default: u32,
        body_start: u32,
        body_len: u32,
        body_out: u32,
    },
    // --- 可编程粒子规则与空间邻域归约节点（支撑 `sc.particle_state(..., rate=/step=)`）---
    /// 当前粒子自身属性。
    PartSelf(PartProp),
    /// 邻域归约体内邻居粒子属性。
    PartNb(PartNbProp),
    /// 粒子空间邻域归约：`body_start..body_start+body_len` 为共享 Arena 内联子图，无邻居时返回 `default`。
    PartReduce {
        op: PartReduceOp,
        r_cut: u32,
        default: u32,
        body_start: u32,
        body_len: u32,
        body_out: u32,
    },
}

/// 外部状态读取/采样资源描述符（使 `SymOp` 保持 `Copy + Eq + Hash`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymExtResource {
    pub state_id: String,
    pub channel_name: String,
    pub channel_idx: u32,
    /// 矢量分量索引（标量通道为 `None`，向量通道 `0=x, 1=y, 2=z`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<u8>,
    #[serde(default)]
    pub edge_mode: EdgeMode,
}

/// 规则独立参数槽绑定（`input_slot -> InputId`），确保字面量与动态参数严格隔离。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymParamBinding {
    pub input_id: String,
    pub default_val: f64,
}

/// 单次符号追踪的共享 SSA 节点池与双精度/单精度常量缓冲。
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SymArena {
    pub nodes: Vec<SymOp>,
    pub consts: Vec<f32>,
    pub consts_f64: Vec<f64>,
    pub mode: SymRuleMode,
    /// 若为 `true`，`.lap()`/`.grad_*()` 均生成带物理格距 `1/h_i²` / `1/(2 h_i)` 的算子（Phase 3 规则默认启用）。
    #[serde(default)]
    pub physical_metric: bool,
    /// 外部状态读取/采样资源表（由 `SymOp::ReadExt`/`SampleExt` 按索引引用）。
    #[serde(default)]
    pub ext_resources: Vec<SymExtResource>,
    /// 独立热更新参数绑定表（由 `SymOp::Param(slot)` 按索引引用）。
    #[serde(default)]
    pub param_bindings: Vec<SymParamBinding>,
    /// 若规则函数中对符号值执行了 `if` / `and` / `or` 布尔转换，记录污染标记供追踪结束后报错。
    pub poisoned_bool: Option<String>,
    pub next_rand_slot: u32,
}

impl SymArena {
    pub fn with_mode(mode: SymRuleMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    pub fn with_mode_physical(mode: SymRuleMode) -> Self {
        Self {
            mode,
            physical_metric: true,
            ..Self::default()
        }
    }

    pub fn push_node(&mut self, op: SymOp) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(op);
        id
    }

    pub fn push_const(&mut self, val: f64) -> u32 {
        let idx = self.consts_f64.len() as u32;
        self.consts_f64.push(val);
        self.consts.push(val as f32);
        self.push_node(SymOp::Const(idx))
    }

    /// 绑定一个外部 `sc.input` 为独立 `SymOp::Param(slot)`（同一 `input_id` 自动去重复用槽位）。
    pub fn push_param(&mut self, input_id: &str, default_val: f64) -> u32 {
        let slot = if let Some(pos) = self
            .param_bindings
            .iter()
            .position(|b| b.input_id == input_id)
        {
            pos as u32
        } else {
            let s = self.param_bindings.len() as u32;
            self.param_bindings.push(SymParamBinding {
                input_id: input_id.to_owned(),
                default_val,
            });
            s
        };
        self.push_node(SymOp::Param(slot))
    }

    /// 登记外部状态资源描述符并返回 `resource_slot`（相同资源去重复用）。
    pub fn register_ext_resource(&mut self, res: SymExtResource) -> u32 {
        if let Some(pos) = self.ext_resources.iter().position(|r| r == &res) {
            return pos as u32;
        }
        let slot = self.ext_resources.len() as u32;
        self.ext_resources.push(res);
        slot
    }
}

/// 编译完成的可序列化规则（同时支持 f64 0D 求值、f32 网格 CPU 求值与 WGSL 生成）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledSymRule {
    pub mode: SymRuleMode,
    pub channel_names: Vec<String>,
    pub param_names: Vec<String>,
    pub nodes: Vec<SymOp>,
    pub consts_f64: Vec<f64>,
    pub consts: Vec<f32>,
    /// 每个通道对应的输出 SSA 节点 ID；`None` 表示该通道在本规则中保持不变（静态通道或变化率为 0）。
    pub update_ids: Vec<Option<u32>>,
    /// 外部状态读取/采样资源表（由 `SymOp::ReadExt`/`SampleExt` 索引）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ext_resources: Vec<SymExtResource>,
    /// 独立热更新参数槽绑定表（由 `SymOp::Param(slot)` 索引）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_bindings: Vec<SymParamBinding>,
}

impl CompiledSymRule {
    /// 读取 `SymOp::Const(ci)` 的 `f64` 真实值：当启用独立 `param_bindings` 时恒读字面量，否则仅 `0..param_names.len()` 为动态参数槽。
    #[inline]
    pub fn resolve_const_f64(&self, params: &[f64], ci: u32) -> f64 {
        let c = ci as usize;
        if !self.param_bindings.is_empty() {
            return self.consts_f64.get(c).copied().unwrap_or(0.0);
        }
        let n_params = self.param_names.len().min(params.len());
        if c < n_params {
            params[c]
        } else {
            self.consts_f64.get(c).copied().unwrap_or(0.0)
        }
    }

    /// 读取 `SymOp::Const(ci)` 的 `f32` 真实值。
    #[inline]
    pub fn resolve_const_f32(&self, params: &[f32], ci: u32) -> f32 {
        let c = ci as usize;
        if !self.param_bindings.is_empty() {
            return self.consts.get(c).copied().unwrap_or(0.0);
        }
        let n_params = self.param_names.len().min(params.len());
        if c < n_params {
            params[c]
        } else {
            self.consts.get(c).copied().unwrap_or(0.0)
        }
    }

    /// 读取 `SymOp::Param(pi)` 的 `f64` 热更新参数值。
    #[inline]
    pub fn resolve_param_f64(&self, params: &[f64], pi: u32) -> f64 {
        let idx = pi as usize;
        params
            .get(idx)
            .copied()
            .or_else(|| self.param_bindings.get(idx).map(|b| b.default_val))
            .unwrap_or(0.0)
    }

    /// 读取 `SymOp::Param(pi)` 的 `f32` 热更新参数值。
    #[inline]
    pub fn resolve_param_f32(&self, params: &[f32], pi: u32) -> f32 {
        let idx = pi as usize;
        params
            .get(idx)
            .copied()
            .or_else(|| self.param_bindings.get(idx).map(|b| b.default_val as f32))
            .unwrap_or(0.0)
    }
}

/// 编译后的动态场 WGSL 着色器及结构哈希。
#[derive(Clone, Debug)]
pub struct CompiledWgslRule {
    pub wgsl: String,
    pub wgsl_hash: u64,
    pub consts: Vec<f32>,
}

/// Starlark 符号追踪值：透传 `X, Y, Z` 给用户 `fn(X, Y, Z)`，零分配记录完整 SSA 计算图。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SymFieldVal {
    #[allocative(skip)]
    pub arena: Arc<Mutex<SymArena>>,
    pub id: u32,
}

starlark_simple_value!(SymFieldVal);

impl fmt::Display for SymFieldVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SymField(v{})", self.id)
    }
}

impl SymFieldVal {
    /// 创建共享追踪池与 `(X, Y, Z)` 三个 Starlark 符号输入值。
    pub fn new_xyz<'v>(heap: Heap<'v>) -> (Arc<Mutex<SymArena>>, Value<'v>, Value<'v>, Value<'v>) {
        let mut arena = SymArena::default();
        let ix = arena.push_node(SymOp::CoordX);
        let iy = arena.push_node(SymOp::CoordY);
        let iz = arena.push_node(SymOp::CoordZ);
        let shared = Arc::new(Mutex::new(arena));
        let vx = heap.alloc(Self {
            arena: Arc::clone(&shared),
            id: ix,
        });
        let vy = heap.alloc(Self {
            arena: Arc::clone(&shared),
            id: iy,
        });
        let vz = heap.alloc(Self {
            arena: Arc::clone(&shared),
            id: iz,
        });
        (shared, vx, vy, vz)
    }

    pub fn unary<'v>(&self, op: SymUnaryOp, heap: Heap<'v>) -> Result<Value<'v>> {
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Unary(op, self.id));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

pub(crate) fn unpack_sym_scalar(val: Value<'_>) -> Option<f64> {
    if let Some(i) = val.unpack_i32() {
        Some(f64::from(i))
    } else if let Some(f) = val.downcast_ref::<StarlarkFloat>() {
        Some(f.0)
    } else {
        val.unpack_bool().map(|b| if b { 1.0 } else { 0.0 })
    }
}

fn resolve_sym_arg(val: Value<'_>, arena: &Arc<Mutex<SymArena>>) -> Result<u32> {
    if let Some(s) = val.downcast_ref::<SymFieldVal>() {
        if !Arc::ptr_eq(&s.arena, arena) {
            bail!("SymField 跨 arena 混用不支持");
        }
        return Ok(s.id);
    }
    if let Some(res) = crate::sym_handles::resolve_handle_to_sym_id(val, arena) {
        return res;
    }
    if let Some(num) = unpack_sym_scalar(val) {
        let mut guard = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        return Ok(guard.push_const(num));
    }
    bail!("SymField 不支持的操作数类型: {}", val.get_type())
}

/// 若参数包含 `SymFieldVal`（或在规则追踪沙箱内传入 `SymInputVal`/`SymExtFieldVal`），记录一元运算；否则返回 `None` 交由常规数值路径处理。
pub(crate) fn try_sym_unary<'v>(
    val: Value<'v>,
    op: SymUnaryOp,
    heap: Heap<'v>,
) -> Option<Result<Value<'v>>> {
    if let Some(s) = val.downcast_ref::<SymFieldVal>() {
        return Some(s.unary(op, heap));
    }
    if let Some((arena, _, _)) = crate::sym_handles::active_trace_arena()
        && let Some(id_res) = crate::sym_handles::resolve_handle_to_sym_id(val, &arena)
    {
        return Some(id_res.and_then(|aid| {
            let id = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_node(SymOp::Unary(op, aid));
            Ok(heap.alloc(SymFieldVal { arena, id }))
        }));
    }
    None
}

/// 若任一参数为 `SymFieldVal`（或在规则追踪沙箱内含句柄），记录二元运算；否则返回 `None`。
pub(crate) fn try_sym_binary<'v>(
    a: Value<'v>,
    b: Value<'v>,
    op: SymBinaryOp,
    heap: Heap<'v>,
) -> Option<Result<Value<'v>>> {
    let arena = a
        .downcast_ref::<SymFieldVal>()
        .map(|s| Arc::clone(&s.arena))
        .or_else(|| {
            b.downcast_ref::<SymFieldVal>()
                .map(|s| Arc::clone(&s.arena))
        })
        .or_else(|| {
            let (ar, _, _) = crate::sym_handles::active_trace_arena()?;
            let has_handle = a
                .downcast_ref::<crate::sym_handles::SymInputVal>()
                .is_some()
                || b.downcast_ref::<crate::sym_handles::SymInputVal>()
                    .is_some()
                || a.downcast_ref::<crate::sym_handles::SymExtFieldVal>()
                    .is_some()
                || b.downcast_ref::<crate::sym_handles::SymExtFieldVal>()
                    .is_some();
            if has_handle { Some(ar) } else { None }
        })?;
    Some((|| {
        let aid = resolve_sym_arg(a, &arena)?;
        let bid = resolve_sym_arg(b, &arena)?;
        let id = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Binary(op, aid, bid));
        Ok(heap.alloc(SymFieldVal { arena, id }))
    })())
}

/// 统一幂运算归一化（`**` 与 `np.power` 共用）：
/// - 整数指数 `[-16, 16]` 一律降归为 `Sq` / `Cube` / `Recip` / `PowI`，严格保留负底数符号；
/// - `0.5` 降归为 `Sqrt`；
/// - 其余指数走 `SymBinaryOp::Pow`（动力学模式在负底数处显式返回 NaN，不静默取绝对值）。
fn lower_sym_power<'v>(
    base: Value<'v>,
    exp: Value<'v>,
    arena: &Arc<Mutex<SymArena>>,
    heap: Heap<'v>,
) -> Result<Value<'v>> {
    if let (Some(sb), Some(e)) = (base.downcast_ref::<SymFieldVal>(), unpack_sym_scalar(exp)) {
        if e == 2.0 {
            return sb.unary(SymUnaryOp::Sq, heap);
        }
        if e == 3.0 {
            return sb.unary(SymUnaryOp::Cube, heap);
        }
        if e == 0.5 {
            return sb.unary(SymUnaryOp::Sqrt, heap);
        }
        if e == 1.0 {
            return Ok(base);
        }
        if e == -1.0 {
            return sb.unary(SymUnaryOp::Recip, heap);
        }
        if e.fract() == 0.0 && (-16.0..=16.0).contains(&e) {
            let id = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_node(SymOp::PowI(sb.id, e as i32));
            return Ok(heap.alloc(SymFieldVal {
                arena: Arc::clone(arena),
                id,
            }));
        }
    }
    let aid = resolve_sym_arg(base, arena)?;
    let bid = resolve_sym_arg(exp, arena)?;
    let id = arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .push_node(SymOp::Binary(SymBinaryOp::Pow, aid, bid));
    Ok(heap.alloc(SymFieldVal {
        arena: Arc::clone(arena),
        id,
    }))
}

/// 幂运算特化：常数整数指数统一保留负底数符号。
pub(crate) fn try_sym_power<'v>(
    base: Value<'v>,
    exp: Value<'v>,
    heap: Heap<'v>,
) -> Option<Result<Value<'v>>> {
    let arena = base
        .downcast_ref::<SymFieldVal>()
        .map(|s| &s.arena)
        .or_else(|| exp.downcast_ref::<SymFieldVal>().map(|s| &s.arena))?;
    Some(lower_sym_power(base, exp, arena, heap))
}

/// 若任一参数为 `SymFieldVal`，记录 `clip(x, lo, hi)`。
pub(crate) fn try_sym_clip<'v>(
    a: Value<'v>,
    lo: Value<'v>,
    hi: Value<'v>,
    heap: Heap<'v>,
) -> Option<Result<Value<'v>>> {
    let arena = a
        .downcast_ref::<SymFieldVal>()
        .map(|s| &s.arena)
        .or_else(|| lo.downcast_ref::<SymFieldVal>().map(|s| &s.arena))
        .or_else(|| hi.downcast_ref::<SymFieldVal>().map(|s| &s.arena))?;
    Some((|| {
        let aid = resolve_sym_arg(a, arena)?;
        let lid = resolve_sym_arg(lo, arena)?;
        let hid = resolve_sym_arg(hi, arena)?;
        let id = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Clip(aid, lid, hid));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(arena),
            id,
        }))
    })())
}

/// 若任一参数为 `SymFieldVal`，记录 `np.where(cond, x, y)`。
pub(crate) fn try_sym_where<'v>(
    cond: Value<'v>,
    x: Value<'v>,
    y: Value<'v>,
    heap: Heap<'v>,
) -> Option<Result<Value<'v>>> {
    let arena = cond
        .downcast_ref::<SymFieldVal>()
        .map(|s| &s.arena)
        .or_else(|| x.downcast_ref::<SymFieldVal>().map(|s| &s.arena))
        .or_else(|| y.downcast_ref::<SymFieldVal>().map(|s| &s.arena))?;
    Some((|| {
        let cid = resolve_sym_arg(cond, arena)?;
        let xid = resolve_sym_arg(x, arena)?;
        let yid = resolve_sym_arg(y, arena)?;
        let id = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Where(cid, xid, yid));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(arena),
            id,
        }))
    })())
}

/// 将 `arena` 中以 `root` 为根的任意 SSA 子图整体平移 `(di, dj, dk)` 格点（带 DAG 记忆化，零指数膨胀）。
///
/// 由此，任意复合表达式（如 `(s.rho * s.vx).shift(1, 0)`、`(s.c * s.u.grad_x()).grad_x()`）
/// 都能直接参与交错网格差分、通量守恒格式与高阶偏导，而无需限制于单通道。
fn clone_shifted_node(
    arena: &mut SymArena,
    root: u32,
    di: i8,
    dj: i8,
    dk: i8,
    memo: &mut std::collections::HashMap<u32, u32>,
) -> Result<u32> {
    if di == 0 && dj == 0 && dk == 0 {
        return Ok(root);
    }
    if let Some(&mapped) = memo.get(&root) {
        return Ok(mapped);
    }
    let op = arena
        .nodes
        .get(root as usize)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("SymArena 节点越界 v{root}"))?;

    let new_id = match op {
        SymOp::Channel(ch) => arena.push_node(SymOp::ChannelAt { ch, di, dj, dk }),
        SymOp::ChannelAt {
            ch,
            di: d0,
            dj: d1,
            dk: d2,
        } => arena.push_node(SymOp::ChannelAt {
            ch,
            di: d0.saturating_add(di),
            dj: d1.saturating_add(dj),
            dk: d2.saturating_add(dk),
        }),
        SymOp::Neighbor(nop, ch) => {
            let at = |ar: &mut SymArena, ox: i8, oy: i8, oz: i8| -> u32 {
                ar.push_node(SymOp::ChannelAt {
                    ch,
                    di: di.saturating_add(ox),
                    dj: dj.saturating_add(oy),
                    dk: dk.saturating_add(oz),
                })
            };
            match nop {
                SymNeighborOp::GradX | SymNeighborOp::PhysGradX => {
                    let rp = at(arena, 1, 0, 0);
                    let rm = at(arena, -1, 0, 0);
                    let diff = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
                    let half = arena.push_const(0.5);
                    let g = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
                    if matches!(nop, SymNeighborOp::PhysGradX) {
                        let dx = arena.push_node(SymOp::GridDx);
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, g, dx))
                    } else {
                        g
                    }
                }
                SymNeighborOp::GradY | SymNeighborOp::PhysGradY => {
                    let rp = at(arena, 0, 1, 0);
                    let rm = at(arena, 0, -1, 0);
                    let diff = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
                    let half = arena.push_const(0.5);
                    let g = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
                    if matches!(nop, SymNeighborOp::PhysGradY) {
                        let dy = arena.push_node(SymOp::GridDy);
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, g, dy))
                    } else {
                        g
                    }
                }
                SymNeighborOp::GradZ | SymNeighborOp::PhysGradZ => {
                    let rp = at(arena, 0, 0, 1);
                    let rm = at(arena, 0, 0, -1);
                    let diff = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
                    let half = arena.push_const(0.5);
                    let gz_raw = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
                    let gz = if matches!(nop, SymNeighborOp::PhysGradZ) {
                        let dz = arena.push_node(SymOp::GridDz);
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, gz_raw, dz))
                    } else {
                        gz_raw
                    };
                    let nz = arena.push_node(SymOp::GridNz);
                    let one = arena.push_const(1.0);
                    let is3d = arena.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
                    let zero = arena.push_const(0.0);
                    arena.push_node(SymOp::Where(is3d, gz, zero))
                }
                SymNeighborOp::LapX | SymNeighborOp::PhysLapX => {
                    let c = at(arena, 0, 0, 0);
                    let rp = at(arena, 1, 0, 0);
                    let rm = at(arena, -1, 0, 0);
                    let s = arena.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
                    let two = arena.push_const(2.0);
                    let c2 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, two, c));
                    let lx = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
                    if matches!(nop, SymNeighborOp::PhysLapX) {
                        let dx = arena.push_node(SymOp::GridDx);
                        let dx2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dx));
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, lx, dx2))
                    } else {
                        lx
                    }
                }
                SymNeighborOp::LapY | SymNeighborOp::PhysLapY => {
                    let c = at(arena, 0, 0, 0);
                    let rp = at(arena, 0, 1, 0);
                    let rm = at(arena, 0, -1, 0);
                    let s = arena.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
                    let two = arena.push_const(2.0);
                    let c2 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, two, c));
                    let ly = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
                    if matches!(nop, SymNeighborOp::PhysLapY) {
                        let dy = arena.push_node(SymOp::GridDy);
                        let dy2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dy));
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, ly, dy2))
                    } else {
                        ly
                    }
                }
                SymNeighborOp::LapZ | SymNeighborOp::PhysLapZ => {
                    let c = at(arena, 0, 0, 0);
                    let rp = at(arena, 0, 0, 1);
                    let rm = at(arena, 0, 0, -1);
                    let s = arena.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
                    let two = arena.push_const(2.0);
                    let c2 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, two, c));
                    let lz_raw = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
                    let lz = if matches!(nop, SymNeighborOp::PhysLapZ) {
                        let dz = arena.push_node(SymOp::GridDz);
                        let dz2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dz));
                        arena.push_node(SymOp::Binary(SymBinaryOp::Div, lz_raw, dz2))
                    } else {
                        lz_raw
                    };
                    let nz = arena.push_node(SymOp::GridNz);
                    let one = arena.push_const(1.0);
                    let is3d = arena.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
                    let zero = arena.push_const(0.0);
                    arena.push_node(SymOp::Where(is3d, lz, zero))
                }
                SymNeighborOp::Lap => {
                    let c = at(arena, 0, 0, 0);
                    let xm = at(arena, -1, 0, 0);
                    let xp = at(arena, 1, 0, 0);
                    let ym = at(arena, 0, -1, 0);
                    let yp = at(arena, 0, 1, 0);
                    let sx = arena.push_node(SymOp::Binary(SymBinaryOp::Add, xm, xp));
                    let sy = arena.push_node(SymOp::Binary(SymBinaryOp::Add, ym, yp));
                    let s2 = arena.push_node(SymOp::Binary(SymBinaryOp::Add, sx, sy));
                    let four = arena.push_const(4.0);
                    let c4 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, four, c));
                    let lap2 = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, s2, c4));
                    let zm = at(arena, 0, 0, -1);
                    let zp = at(arena, 0, 0, 1);
                    let sz = arena.push_node(SymOp::Binary(SymBinaryOp::Add, zm, zp));
                    let two = arena.push_const(2.0);
                    let c2 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, two, c));
                    let lz = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, sz, c2));
                    let lap3 = arena.push_node(SymOp::Binary(SymBinaryOp::Add, lap2, lz));
                    let nz = arena.push_node(SymOp::GridNz);
                    let one = arena.push_const(1.0);
                    let is3d = arena.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
                    arena.push_node(SymOp::Where(is3d, lap3, lap2))
                }
                SymNeighborOp::PhysLap => {
                    let c = at(arena, 0, 0, 0);
                    let two = arena.push_const(2.0);
                    let c2 = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, two, c));
                    let xm = at(arena, -1, 0, 0);
                    let xp = at(arena, 1, 0, 0);
                    let sx = arena.push_node(SymOp::Binary(SymBinaryOp::Add, xm, xp));
                    let lx_raw = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, sx, c2));
                    let dx = arena.push_node(SymOp::GridDx);
                    let dx2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dx));
                    let lx = arena.push_node(SymOp::Binary(SymBinaryOp::Div, lx_raw, dx2));
                    let ym = at(arena, 0, -1, 0);
                    let yp = at(arena, 0, 1, 0);
                    let sy = arena.push_node(SymOp::Binary(SymBinaryOp::Add, ym, yp));
                    let ly_raw = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, sy, c2));
                    let dy = arena.push_node(SymOp::GridDy);
                    let dy2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dy));
                    let ly = arena.push_node(SymOp::Binary(SymBinaryOp::Div, ly_raw, dy2));
                    let lap2 = arena.push_node(SymOp::Binary(SymBinaryOp::Add, lx, ly));
                    let zm = at(arena, 0, 0, -1);
                    let zp = at(arena, 0, 0, 1);
                    let sz = arena.push_node(SymOp::Binary(SymBinaryOp::Add, zm, zp));
                    let lz_raw = arena.push_node(SymOp::Binary(SymBinaryOp::Sub, sz, c2));
                    let dz = arena.push_node(SymOp::GridDz);
                    let dz2 = arena.push_node(SymOp::Unary(SymUnaryOp::Sq, dz));
                    let lz = arena.push_node(SymOp::Binary(SymBinaryOp::Div, lz_raw, dz2));
                    let lap3 = arena.push_node(SymOp::Binary(SymBinaryOp::Add, lap2, lz));
                    let nz = arena.push_node(SymOp::GridNz);
                    let one = arena.push_const(1.0);
                    let is3d = arena.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
                    arena.push_node(SymOp::Where(is3d, lap3, lap2))
                }
            }
        }
        SymOp::CoordX if di != 0 => {
            let x = arena.push_node(SymOp::CoordX);
            let d = arena.push_const(f64::from(di));
            let dx = arena.push_node(SymOp::GridDx);
            let off = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, d, dx));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, x, off))
        }
        SymOp::CoordY if dj != 0 => {
            let y = arena.push_node(SymOp::CoordY);
            let d = arena.push_const(f64::from(dj));
            let dy = arena.push_node(SymOp::GridDy);
            let off = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, d, dy));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, y, off))
        }
        SymOp::CoordZ if dk != 0 => {
            let z = arena.push_node(SymOp::CoordZ);
            let d = arena.push_const(f64::from(dk));
            let dz = arena.push_node(SymOp::GridDz);
            let off = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, d, dz));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, z, off))
        }
        SymOp::GridI if di != 0 => {
            let gi = arena.push_node(SymOp::GridI);
            let d = arena.push_const(f64::from(di));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, gi, d))
        }
        SymOp::GridJ if dj != 0 => {
            let gj = arena.push_node(SymOp::GridJ);
            let d = arena.push_const(f64::from(dj));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, gj, d))
        }
        SymOp::GridK if dk != 0 => {
            let gk = arena.push_node(SymOp::GridK);
            let d = arena.push_const(f64::from(dk));
            arena.push_node(SymOp::Binary(SymBinaryOp::Add, gk, d))
        }
        SymOp::Unary(uop, a) => {
            let na = clone_shifted_node(arena, a, di, dj, dk, memo)?;
            arena.push_node(SymOp::Unary(uop, na))
        }
        SymOp::Binary(bop, a, b) => {
            let na = clone_shifted_node(arena, a, di, dj, dk, memo)?;
            let nb = clone_shifted_node(arena, b, di, dj, dk, memo)?;
            arena.push_node(SymOp::Binary(bop, na, nb))
        }
        SymOp::PowI(a, e) => {
            let na = clone_shifted_node(arena, a, di, dj, dk, memo)?;
            arena.push_node(SymOp::PowI(na, e))
        }
        SymOp::Cmp(cop, a, b) => {
            let na = clone_shifted_node(arena, a, di, dj, dk, memo)?;
            let nb = clone_shifted_node(arena, b, di, dj, dk, memo)?;
            arena.push_node(SymOp::Cmp(cop, na, nb))
        }
        SymOp::Clip(a, lo, hi) => {
            let na = clone_shifted_node(arena, a, di, dj, dk, memo)?;
            let nlo = clone_shifted_node(arena, lo, di, dj, dk, memo)?;
            let nhi = clone_shifted_node(arena, hi, di, dj, dk, memo)?;
            arena.push_node(SymOp::Clip(na, nlo, nhi))
        }
        SymOp::Where(c, x, y) => {
            let nc = clone_shifted_node(arena, c, di, dj, dk, memo)?;
            let nx = clone_shifted_node(arena, x, di, dj, dk, memo)?;
            let ny = clone_shifted_node(arena, y, di, dj, dk, memo)?;
            arena.push_node(SymOp::Where(nc, nx, ny))
        }
        SymOp::SampleWorld { ch, wx, wy, wz } => {
            let nwx = clone_shifted_node(arena, wx, di, dj, dk, memo)?;
            let nwy = clone_shifted_node(arena, wy, di, dj, dk, memo)?;
            let nwz = match wz {
                Some(z_id) => Some(clone_shifted_node(arena, z_id, di, dj, dk, memo)?),
                None => None,
            };
            arena.push_node(SymOp::SampleWorld {
                ch,
                wx: nwx,
                wy: nwy,
                wz: nwz,
            })
        }
        SymOp::SampleExt {
            resource_slot,
            wx,
            wy,
            wz,
            layer,
        } => {
            let nwx = clone_shifted_node(arena, wx, di, dj, dk, memo)?;
            let nwy = clone_shifted_node(arena, wy, di, dj, dk, memo)?;
            let nwz = match wz {
                Some(z_id) => Some(clone_shifted_node(arena, z_id, di, dj, dk, memo)?),
                None => None,
            };
            arena.push_node(SymOp::SampleExt {
                resource_slot,
                wx: nwx,
                wy: nwy,
                wz: nwz,
                layer,
            })
        }
        SymOp::CoordX
        | SymOp::CoordY
        | SymOp::CoordZ
        | SymOp::GridI
        | SymOp::GridJ
        | SymOp::GridK
        | SymOp::GridNx
        | SymOp::GridNy
        | SymOp::GridNz
        | SymOp::GridDx
        | SymOp::GridDy
        | SymOp::GridDz
        | SymOp::Time
        | SymOp::Dt
        | SymOp::Edge
        | SymOp::Edist
        | SymOp::Const(_)
        | SymOp::Param(_)
        | SymOp::ReadExt { .. }
        | SymOp::Noise(_)
        | SymOp::Rand(_) => root,
        SymOp::GraphDegree(_)
        | SymOp::GraphNeighborChannel(_)
        | SymOp::GraphEdgeChannel(_)
        | SymOp::GraphReduce { .. }
        | SymOp::PartSelf(_)
        | SymOp::PartNb(_)
        | SymOp::PartReduce { .. } => {
            bail!("图/粒子归约表达式不支持网格平移算子 `.shift(...)`")
        }
    };
    memo.insert(root, new_id);
    Ok(new_id)
}

fn push_neighbor<'v>(
    this: &SymFieldVal,
    op: SymNeighborOp,
    method_name: &str,
    heap: Heap<'v>,
) -> Result<Value<'v>> {
    let mut guard = this
        .arena
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if !matches!(guard.mode, SymRuleMode::FieldRate | SymRuleMode::FieldStep) {
        bail!("`.{method_name}()` 只能在网格场更新规则中使用（0D 系统与初值公式不支持邻域算子）");
    }
    let eff_op = if guard.physical_metric {
        op.to_physical()
    } else {
        op
    };
    if let Some(SymOp::Channel(k)) = guard.nodes.get(this.id as usize).copied() {
        let id = guard.push_node(SymOp::Neighbor(eff_op, k));
        return Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }));
    }
    // 复合表达式自动通过平移子图展开差分算子（如 `(s.rho * s.vx).grad_x()`）
    let shift = |ar: &mut SymArena, di: i8, dj: i8, dk: i8| -> Result<u32> {
        let mut memo = std::collections::HashMap::new();
        clone_shifted_node(ar, this.id, di, dj, dk, &mut memo)
    };
    let id = match eff_op {
        SymNeighborOp::GradX | SymNeighborOp::PhysGradX => {
            let rp = shift(&mut guard, 1, 0, 0)?;
            let rm = shift(&mut guard, -1, 0, 0)?;
            let diff = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
            let half = guard.push_const(0.5);
            let g = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
            if matches!(eff_op, SymNeighborOp::PhysGradX) {
                let dx = guard.push_node(SymOp::GridDx);
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, g, dx))
            } else {
                g
            }
        }
        SymNeighborOp::GradY | SymNeighborOp::PhysGradY => {
            let rp = shift(&mut guard, 0, 1, 0)?;
            let rm = shift(&mut guard, 0, -1, 0)?;
            let diff = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
            let half = guard.push_const(0.5);
            let g = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
            if matches!(eff_op, SymNeighborOp::PhysGradY) {
                let dy = guard.push_node(SymOp::GridDy);
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, g, dy))
            } else {
                g
            }
        }
        SymNeighborOp::GradZ | SymNeighborOp::PhysGradZ => {
            let rp = shift(&mut guard, 0, 0, 1)?;
            let rm = shift(&mut guard, 0, 0, -1)?;
            let diff = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, rp, rm));
            let half = guard.push_const(0.5);
            let gz_raw = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, half, diff));
            let gz = if matches!(eff_op, SymNeighborOp::PhysGradZ) {
                let dz = guard.push_node(SymOp::GridDz);
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, gz_raw, dz))
            } else {
                gz_raw
            };
            let nz = guard.push_node(SymOp::GridNz);
            let one = guard.push_const(1.0);
            let is3d = guard.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
            let zero = guard.push_const(0.0);
            guard.push_node(SymOp::Where(is3d, gz, zero))
        }
        SymNeighborOp::LapX | SymNeighborOp::PhysLapX => {
            let rp = shift(&mut guard, 1, 0, 0)?;
            let rm = shift(&mut guard, -1, 0, 0)?;
            let s = guard.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
            let two = guard.push_const(2.0);
            let c2 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, two, this.id));
            let lx = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
            if matches!(eff_op, SymNeighborOp::PhysLapX) {
                let dx = guard.push_node(SymOp::GridDx);
                let dx2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dx));
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, lx, dx2))
            } else {
                lx
            }
        }
        SymNeighborOp::LapY | SymNeighborOp::PhysLapY => {
            let rp = shift(&mut guard, 0, 1, 0)?;
            let rm = shift(&mut guard, 0, -1, 0)?;
            let s = guard.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
            let two = guard.push_const(2.0);
            let c2 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, two, this.id));
            let ly = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
            if matches!(eff_op, SymNeighborOp::PhysLapY) {
                let dy = guard.push_node(SymOp::GridDy);
                let dy2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dy));
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, ly, dy2))
            } else {
                ly
            }
        }
        SymNeighborOp::LapZ | SymNeighborOp::PhysLapZ => {
            let rp = shift(&mut guard, 0, 0, 1)?;
            let rm = shift(&mut guard, 0, 0, -1)?;
            let s = guard.push_node(SymOp::Binary(SymBinaryOp::Add, rp, rm));
            let two = guard.push_const(2.0);
            let c2 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, two, this.id));
            let lz_raw = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, s, c2));
            let lz = if matches!(eff_op, SymNeighborOp::PhysLapZ) {
                let dz = guard.push_node(SymOp::GridDz);
                let dz2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dz));
                guard.push_node(SymOp::Binary(SymBinaryOp::Div, lz_raw, dz2))
            } else {
                lz_raw
            };
            let nz = guard.push_node(SymOp::GridNz);
            let one = guard.push_const(1.0);
            let is3d = guard.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
            let zero = guard.push_const(0.0);
            guard.push_node(SymOp::Where(is3d, lz, zero))
        }
        SymNeighborOp::Lap => {
            let xm = shift(&mut guard, -1, 0, 0)?;
            let xp = shift(&mut guard, 1, 0, 0)?;
            let ym = shift(&mut guard, 0, -1, 0)?;
            let yp = shift(&mut guard, 0, 1, 0)?;
            let sx = guard.push_node(SymOp::Binary(SymBinaryOp::Add, xm, xp));
            let sy = guard.push_node(SymOp::Binary(SymBinaryOp::Add, ym, yp));
            let s2 = guard.push_node(SymOp::Binary(SymBinaryOp::Add, sx, sy));
            let four = guard.push_const(4.0);
            let c4 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, four, this.id));
            let lap2 = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, s2, c4));
            let zm = shift(&mut guard, 0, 0, -1)?;
            let zp = shift(&mut guard, 0, 0, 1)?;
            let sz = guard.push_node(SymOp::Binary(SymBinaryOp::Add, zm, zp));
            let two = guard.push_const(2.0);
            let c2 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, two, this.id));
            let lz = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, sz, c2));
            let lap3 = guard.push_node(SymOp::Binary(SymBinaryOp::Add, lap2, lz));
            let nz = guard.push_node(SymOp::GridNz);
            let one = guard.push_const(1.0);
            let is3d = guard.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
            guard.push_node(SymOp::Where(is3d, lap3, lap2))
        }
        SymNeighborOp::PhysLap => {
            let two = guard.push_const(2.0);
            let c2 = guard.push_node(SymOp::Binary(SymBinaryOp::Mul, two, this.id));
            let xm = shift(&mut guard, -1, 0, 0)?;
            let xp = shift(&mut guard, 1, 0, 0)?;
            let sx = guard.push_node(SymOp::Binary(SymBinaryOp::Add, xm, xp));
            let lx_raw = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, sx, c2));
            let dx = guard.push_node(SymOp::GridDx);
            let dx2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dx));
            let lx = guard.push_node(SymOp::Binary(SymBinaryOp::Div, lx_raw, dx2));
            let ym = shift(&mut guard, 0, -1, 0)?;
            let yp = shift(&mut guard, 0, 1, 0)?;
            let sy = guard.push_node(SymOp::Binary(SymBinaryOp::Add, ym, yp));
            let ly_raw = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, sy, c2));
            let dy = guard.push_node(SymOp::GridDy);
            let dy2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dy));
            let ly = guard.push_node(SymOp::Binary(SymBinaryOp::Div, ly_raw, dy2));
            let lap2 = guard.push_node(SymOp::Binary(SymBinaryOp::Add, lx, ly));
            let zm = shift(&mut guard, 0, 0, -1)?;
            let zp = shift(&mut guard, 0, 0, 1)?;
            let sz = guard.push_node(SymOp::Binary(SymBinaryOp::Add, zm, zp));
            let lz_raw = guard.push_node(SymOp::Binary(SymBinaryOp::Sub, sz, c2));
            let dz = guard.push_node(SymOp::GridDz);
            let dz2 = guard.push_node(SymOp::Unary(SymUnaryOp::Sq, dz));
            let lz = guard.push_node(SymOp::Binary(SymBinaryOp::Div, lz_raw, dz2));
            let lap3 = guard.push_node(SymOp::Binary(SymBinaryOp::Add, lap2, lz));
            let nz = guard.push_node(SymOp::GridNz);
            let one = guard.push_const(1.0);
            let is3d = guard.push_node(SymOp::Cmp(SymCmpOp::Gt, nz, one));
            guard.push_node(SymOp::Where(is3d, lap3, lap2))
        }
    };
    Ok(heap.alloc(SymFieldVal {
        arena: Arc::clone(&this.arena),
        id,
    }))
}

#[starlark_module]
fn register_sym_field_methods(methods: &mut MethodsBuilder) {
    fn lap<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::Lap, "lap", heap)
    }
    fn lap_x<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::LapX, "lap_x", heap)
    }
    fn lap_y<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::LapY, "lap_y", heap)
    }
    fn lap_z<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::LapZ, "lap_z", heap)
    }
    fn grad_x<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::GradX, "grad_x", heap)
    }
    fn grad_y<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::GradY, "grad_y", heap)
    }
    fn grad_z<'v>(this: &SymFieldVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        push_neighbor(this, SymNeighborOp::GradZ, "grad_z", heap)
    }

    /// 通用整数格点模板平移：`expr.shift(di, dj, dk=0)`（支持单通道及任意复合表达式）。
    fn shift<'v>(
        this: &SymFieldVal,
        di: i32,
        dj: i32,
        #[starlark(default = 0)] dk: i32,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if di.abs() > 16 || dj.abs() > 16 || dk.abs() > 16 {
            bail!("`.shift({di}, {dj}, {dk})` 偏移量绝对值不能超过 16");
        }
        let mut guard = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        if !matches!(guard.mode, SymRuleMode::FieldRate | SymRuleMode::FieldStep) {
            bail!("`.shift(...)` 只能在网格场更新规则中使用");
        }
        let mut memo = std::collections::HashMap::new();
        let id = clone_shifted_node(&mut guard, this.id, di as i8, dj as i8, dk as i8, &mut memo)?;
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }

    /// 世界坐标双线性/三线性插值采样：`s.u.sample(wx, wy, wz=None)`（支撑半拉格朗日平流等非局部采样）。
    fn sample<'v>(
        this: &SymFieldVal,
        wx: Value<'v>,
        wy: Value<'v>,
        wz: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let ch = {
            let guard = this
                .arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            if !matches!(guard.mode, SymRuleMode::FieldRate | SymRuleMode::FieldStep) {
                bail!("`.sample(...)` 只能在网格场更新规则中使用");
            }
            match guard.nodes.get(this.id as usize).copied() {
                Some(SymOp::Channel(k)) => k,
                _ => bail!("`.sample(wx, wy[, wz])` 必须调用在场通道上（如 `s.u.sample(...)`）"),
            }
        };
        let wx_id = resolve_sym_arg(wx, &this.arena)?;
        let wy_id = resolve_sym_arg(wy, &this.arena)?;
        let wz_id = match wz {
            Some(v) if !v.is_none() => Some(resolve_sym_arg(v, &this.arena)?),
            _ => None,
        };
        let id = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::SampleWorld {
                ch,
                wx: wx_id,
                wy: wy_id,
                wz: wz_id,
            });
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }
}

#[starlark_value(type = "sym_field")]
impl<'v> StarlarkValue<'v> for SymFieldVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("sym_field", register_sym_field_methods);
        Some(RES.methods())
    }

    fn to_bool(&self) -> bool {
        if let Ok(mut guard) = self.arena.lock()
            && guard.poisoned_bool.is_none()
        {
            guard.poisoned_bool = Some(format!(
                "规则函数中不能用 if / and / or / not 判断符号量（节点 v{}），请改用 np.where / np.logical_and / np.logical_or / np.logical_not",
                self.id
            ));
        }
        true
    }

    fn plus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        Ok(heap.alloc(self.clone()))
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.unary(SymUnaryOp::Neg, heap).map_err(Into::into)
    }

    fn add(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let aid = self.id;
        let res = resolve_sym_arg(other, &self.arena)
            .and_then(|bid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Add, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn radd(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Add, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn sub(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let bid = resolve_sym_arg(other, &self.arena)?;
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Binary(SymBinaryOp::Sub, self.id, bid));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }

    fn rsub(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Sub, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn mul(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let aid = self.id;
        let res = resolve_sym_arg(other, &self.arena)
            .and_then(|bid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Mul, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Mul, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn div(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let bid = resolve_sym_arg(other, &self.arena)?;
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Binary(SymBinaryOp::Div, self.id, bid));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }

    fn rdiv(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Div, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn power(&self, rhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let base_val = heap.alloc(self.clone());
        Some(lower_sym_power(base_val, rhs, &self.arena, heap).map_err(Into::into))
    }

    fn rpower(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(SymBinaryOp::Pow, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn compare_value(
        &self,
        op: i8,
        other: Value<'v>,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        // 与 starlark-rust / np.rs 保持严格一致：0:<, 1:>, 2:<=, 3:>=, 4:==, 5:!=
        let cmp = match op {
            0 => SymCmpOp::Lt,
            1 => SymCmpOp::Gt,
            2 => SymCmpOp::Le,
            3 => SymCmpOp::Ge,
            4 => SymCmpOp::Eq,
            5 => SymCmpOp::Ne,
            _ => return None,
        };
        let aid = self.id;
        let res = resolve_sym_arg(other, &self.arena)
            .and_then(|bid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Cmp(cmp, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn rcompare_value(
        &self,
        op: i8,
        lhs: Value<'v>,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        let cmp = match op {
            0 => SymCmpOp::Lt,
            1 => SymCmpOp::Gt,
            2 => SymCmpOp::Le,
            3 => SymCmpOp::Ge,
            4 => SymCmpOp::Eq,
            5 => SymCmpOp::Ne,
            _ => return None,
        };
        let bid = self.id;
        let res = resolve_sym_arg(lhs, &self.arena)
            .and_then(|aid| {
                let id = self
                    .arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Cmp(cmp, aid, bid));
                Ok(heap.alloc(Self {
                    arena: Arc::clone(&self.arena),
                    id,
                }))
            })
            .map_err(Into::into);
        Some(res)
    }

    fn bit_and(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let bid = resolve_sym_arg(other, &self.arena)?;
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Binary(SymBinaryOp::And, self.id, bid));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }

    fn bit_or(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let bid = resolve_sym_arg(other, &self.arena)?;
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Binary(SymBinaryOp::Or, self.id, bid));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }

    fn bit_not(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let id = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Unary(SymUnaryOp::Not, self.id));
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }
}

/// 将已追踪的 SSA 计算图编译为完整 WGSL Compute Shader（Pass 1：逐体素求值 + Workgroup 并行归约极值）。
///
/// 返回 `(wgsl_source, wgsl_hash, consts)`：
/// - `wgsl_source` 不内嵌浮点字面量，全部标量参数经 `consts[i]` 存储缓冲传入；
/// - 因此仅改变滑块数值时 `wgsl_hash` 100% 恒定，GPU ComputePipeline 零重编译。
pub fn compile_sym_field_to_wgsl(
    arena: &SymArena,
    density_id: u32,
    emission_id: Option<u32>,
) -> Result<(String, u64, Vec<f32>)> {
    let mut body = String::with_capacity(arena.nodes.len() * 48 + 1024);

    for (idx, op) in arena.nodes.iter().enumerate() {
        match *op {
            SymOp::CoordX => {
                let _ = writeln!(body, "    let v{idx}: f32 = px;");
            }
            SymOp::CoordY => {
                let _ = writeln!(body, "    let v{idx}: f32 = py;");
            }
            SymOp::CoordZ => {
                let _ = writeln!(body, "    let v{idx}: f32 = pz;");
            }
            SymOp::Const(ci) => {
                let _ = writeln!(body, "    let v{idx}: f32 = consts[{ci}u];");
            }
            SymOp::Unary(uop, a) => {
                let expr = match uop {
                    SymUnaryOp::Neg => format!("-v{a}"),
                    SymUnaryOp::Not => format!("select(0.0, 1.0, v{a} == 0.0)"),
                    SymUnaryOp::Sin => format!("sin(v{a})"),
                    SymUnaryOp::Cos => format!("cos(v{a})"),
                    SymUnaryOp::Tan => format!("tan(v{a})"),
                    SymUnaryOp::Asin => format!("asin(clamp(v{a}, -1.0, 1.0))"),
                    SymUnaryOp::Acos => format!("acos(clamp(v{a}, -1.0, 1.0))"),
                    SymUnaryOp::Atan => format!("atan(v{a})"),
                    SymUnaryOp::Sinh => format!("sinh(v{a})"),
                    SymUnaryOp::Cosh => format!("cosh(v{a})"),
                    SymUnaryOp::Tanh => format!("tanh(v{a})"),
                    SymUnaryOp::Exp => format!("exp(clamp(v{a}, -80.0, 80.0))"),
                    SymUnaryOp::Ln => format!("log(max(v{a}, 1e-30))"),
                    SymUnaryOp::Log10 => format!("(log(max(v{a}, 1e-30)) * 0.43429448)"),
                    SymUnaryOp::Sqrt => format!("sqrt(max(v{a}, 0.0))"),
                    SymUnaryOp::Abs => format!("abs(v{a})"),
                    SymUnaryOp::Sign => format!("sign(v{a})"),
                    SymUnaryOp::Floor => format!("floor(v{a})"),
                    SymUnaryOp::Ceil => format!("ceil(v{a})"),
                    SymUnaryOp::Round => format!("round(v{a})"),
                    SymUnaryOp::Sq => format!("(v{a} * v{a})"),
                    SymUnaryOp::Cube => format!("(v{a} * v{a} * v{a})"),
                    SymUnaryOp::Recip => format!("(1.0 / v{a})"),
                };
                let _ = writeln!(body, "    let v{idx}: f32 = {expr};");
            }
            SymOp::Binary(bop, a, b) => {
                let expr = match bop {
                    SymBinaryOp::Add => format!("(v{a} + v{b})"),
                    SymBinaryOp::Sub => format!("(v{a} - v{b})"),
                    SymBinaryOp::Mul => format!("(v{a} * v{b})"),
                    SymBinaryOp::Div => format!("(v{a} / v{b})"),
                    SymBinaryOp::Pow => format!("dyn_pow(v{a}, v{b})"),
                    SymBinaryOp::Max => format!("max(v{a}, v{b})"),
                    SymBinaryOp::Min => format!("min(v{a}, v{b})"),
                    SymBinaryOp::Hypot => format!("length(vec2<f32>(v{a}, v{b}))"),
                    SymBinaryOp::Atan2 => format!("atan2(v{a}, v{b})"),
                    SymBinaryOp::And => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) && (v{b} != 0.0))")
                    }
                    SymBinaryOp::Or => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) || (v{b} != 0.0))")
                    }
                    SymBinaryOp::Xor => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) != (v{b} != 0.0))")
                    }
                };
                let _ = writeln!(body, "    let v{idx}: f32 = {expr};");
            }
            SymOp::PowI(a, n) => {
                let _ = writeln!(body, "    let v{idx}: f32 = powi_f32(v{a}, {n}i);");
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
                    "    let v{idx}: f32 = select(0.0, 1.0, v{a} {sym} v{b});"
                );
            }
            SymOp::Clip(a, lo, hi) => {
                let _ = writeln!(body, "    let v{idx}: f32 = clamp(v{a}, v{lo}, v{hi});");
            }
            SymOp::Where(c, x, y) => {
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = select(v{y}, v{x}, v{c} != 0.0);"
                );
            }
            SymOp::GridI => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.x);");
            }
            SymOp::GridJ => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.y);");
            }
            SymOp::GridK => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.z);");
            }
            SymOp::GridNx => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(nx);");
            }
            SymOp::GridNy => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(ny);");
            }
            SymOp::GridNz => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(nz);");
            }
            SymOp::GridDx => {
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = (u.bmax.x - u.bmin.x) / f32(max(nx, 1u));"
                );
            }
            SymOp::GridDy => {
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = (u.bmax.y - u.bmin.y) / f32(max(ny, 1u));"
                );
            }
            SymOp::GridDz => {
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = (u.bmax.z - u.bmin.z) / f32(max(nz, 1u));"
                );
            }
            SymOp::Param(_)
            | SymOp::ReadExt { .. }
            | SymOp::SampleExt { .. }
            | SymOp::Time
            | SymOp::Dt
            | SymOp::Edge
            | SymOp::Edist
            | SymOp::Channel(_)
            | SymOp::ChannelAt { .. }
            | SymOp::SampleWorld { .. }
            | SymOp::Neighbor(_, _)
            | SymOp::Noise(_)
            | SymOp::Rand(_)
            | SymOp::GraphDegree(_)
            | SymOp::GraphNeighborChannel(_)
            | SymOp::GraphEdgeChannel(_)
            | SymOp::GraphReduce { .. }
            | SymOp::PartSelf(_)
            | SymOp::PartNb(_)
            | SymOp::PartReduce { .. } => {
                bail!("静态 3D 场 WGSL 编译器不支持动态/跨场/归约节点: {op:?}");
            }
        }
    }

    let d_expr = format!("v{density_id}");
    let e_expr = match emission_id {
        Some(eid) => format!("v{eid}"),
        None => "0.0".to_owned(),
    };

    let wgsl = format!(
        r#"struct EvalUniforms {{
    dims: vec4<u32>,
    bmin: vec4<f32>,
    bmax: vec4<f32>,
}};

@group(0) @binding(0) var<uniform> u: EvalUniforms;
@group(0) @binding(1) var<storage, read> consts: array<f32>;
@group(0) @binding(2) var<storage, read_write> raw_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>, 4>;

var<workgroup> wg_min_d: array<f32, 64>;
var<workgroup> wg_max_d: array<f32, 64>;
var<workgroup> wg_max_abs: array<f32, 64>;
var<workgroup> wg_max_e: array<f32, 64>;

fn powi_f32(base_in: f32, exp_in: i32) -> f32 {{
    if (exp_in == 0i) {{
        return 1.0;
    }}
    var base: f32 = base_in;
    let neg: bool = exp_in < 0i;
    var e: u32 = select(u32(exp_in), u32(-exp_in), neg);
    var acc: f32 = 1.0;
    loop {{
        if (e == 0u) {{
            break;
        }}
        if ((e & 1u) == 1u) {{
            acc = acc * base;
        }}
        e = e >> 1u;
        if (e > 0u) {{
            base = base * base;
        }}
    }}
    return select(acc, 1.0 / acc, neg);
}}

fn dyn_pow(a: f32, b: f32) -> f32 {{
    if (a < 0.0) {{
        let bi = round(b);
        if (abs(b - bi) > 1e-6) {{
            return bitcast<f32>(0x7FC00000u);
        }}
        let mag = pow(-a, bi);
        let is_odd = (i32(bi) & 1i) != 0i;
        return select(mag, -mag, is_odd);
    }}
    if (a == 0.0 && b == 0.0) {{
        return 1.0;
    }}
    return pow(a, b);
}}

fn f32_to_ord(v: f32) -> u32 {{
    let b = bitcast<u32>(v);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (b & 0x80000000u) != 0u);
    return b ^ mask;
}}

@compute @workgroup_size(4, 4, 4)
fn cs_eval(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {{
    let nx = u.dims.x;
    let ny = u.dims.y;
    let nz = u.dims.z;
    let in_bounds = gid.x < nx && gid.y < ny && gid.z < nz;

    var local_min_d: f32 = 1e30;
    var local_max_d: f32 = -1e30;
    var local_max_abs: f32 = 0.0;
    var local_max_e: f32 = 0.0;

    if (in_bounds) {{
        let px = u.bmin.x + (u.bmax.x - u.bmin.x) * ((f32(gid.x) + 0.5) / f32(nx));
        let py = u.bmin.y + (u.bmax.y - u.bmin.y) * ((f32(gid.y) + 0.5) / f32(ny));
        let pz = u.bmin.z + (u.bmax.z - u.bmin.z) * ((f32(gid.z) + 0.5) / f32(nz));
{body}
        let d_raw: f32 = {d_expr};
        let e_raw: f32 = {e_expr};
        let d_ok = abs(d_raw) < 1e30 && d_raw == d_raw;
        let e_ok = abs(e_raw) < 1e30 && e_raw == e_raw;
        let d_val = select(0.0, d_raw, d_ok);
        let e_val = select(0.0, e_raw, e_ok);

        let idx = (gid.z * ny + gid.y) * nx + gid.x;
        raw_out[idx] = vec2<f32>(d_val, e_val);

        if (d_ok) {{
            local_min_d = d_val;
            local_max_d = d_val;
            local_max_abs = abs(d_val);
        }}
        if (e_ok) {{
            local_max_e = max(e_val, 0.0);
        }}
    }}

    wg_min_d[lidx] = local_min_d;
    wg_max_d[lidx] = local_max_d;
    wg_max_abs[lidx] = local_max_abs;
    wg_max_e[lidx] = local_max_e;
    workgroupBarrier();

    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {{
        if (lidx < stride) {{
            wg_min_d[lidx] = min(wg_min_d[lidx], wg_min_d[lidx + stride]);
            wg_max_d[lidx] = max(wg_max_d[lidx], wg_max_d[lidx + stride]);
            wg_max_abs[lidx] = max(wg_max_abs[lidx], wg_max_abs[lidx + stride]);
            wg_max_e[lidx] = max(wg_max_e[lidx], wg_max_e[lidx + stride]);
        }}
        workgroupBarrier();
    }}

    if (lidx == 0u) {{
        atomicMin(&stats[0], f32_to_ord(wg_min_d[0]));
        atomicMax(&stats[1], f32_to_ord(wg_max_d[0]));
        atomicMax(&stats[2], f32_to_ord(wg_max_abs[0]));
        atomicMax(&stats[3], f32_to_ord(wg_max_e[0]));
    }}
}}
"#
    );

    let mut h = DefaultHasher::new();
    wgsl.hash(&mut h);
    let wgsl_hash = h.finish();
    let mut consts = arena.consts.clone();
    if consts.is_empty() {
        consts.push(0.0);
    }
    Ok((wgsl, wgsl_hash, consts))
}

// =============================================================================
// 统一规则内核：SymStateObj / SymParamsObj / trace_sym_rule / compile_sym_rule_to_wgsl
// =============================================================================

/// 规则追踪中的只读状态代理 `s`（暴露通道、坐标、网格尺寸、时间步与受限噪声/随机方法）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct SymStateObj {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    mode: SymRuleMode,
    channel_names: Vec<String>,
    channel_node_ids: Vec<u32>,
}

starlark_simple_value!(SymStateObj);

impl fmt::Display for SymStateObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SymState({:?})", self.mode)
    }
}

#[starlark_module]
fn register_sym_state_methods(methods: &mut MethodsBuilder) {
    /// 离散 `step=` 规则专用确定性 `[0, 1)` 伪随机数（每次调用分配独立槽位）。
    fn rand<'v>(this: &SymStateObj, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if !matches!(this.mode, SymRuleMode::SystemStep | SymRuleMode::FieldStep) {
            bail!(
                "`s.rand()` 只能在离散 `step=` 规则中使用，连续 `rate=` 规则与初值公式禁止随机采样"
            );
        }
        let mut guard = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let slot = guard.next_rand_slot;
        guard.next_rand_slot = slot
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("单条规则中 `s.rand()` 调用次数溢出"))?;
        let id = guard.push_node(SymOp::Rand(slot));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }

    /// 网格初值专用确定性格点噪声 `[0, 1)`。
    fn noise<'v>(this: &SymStateObj, seed: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if this.mode != SymRuleMode::FieldInit {
            bail!(
                "`s.noise(seed)` 只能在初值公式中使用，演化更新规则请改用离散 `step=` + `s.rand()`"
            );
        }
        let seed_id = resolve_sym_arg(seed, &this.arena)?;
        let id = this
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_node(SymOp::Noise(seed_id));
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&this.arena),
            id,
        }))
    }
}

#[starlark_value(type = "sym_state")]
impl<'v> StarlarkValue<'v> for SymStateObj {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("sym_state", register_sym_state_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        if self.mode != SymRuleMode::FieldInit
            && let Some(pos) = self.channel_names.iter().position(|n| n == attribute)
        {
            return Some(heap.alloc(SymFieldVal {
                arena: Arc::clone(&self.arena),
                id: self.channel_node_ids[pos],
            }));
        }

        let is_grid = matches!(
            self.mode,
            SymRuleMode::FieldInit | SymRuleMode::FieldRate | SymRuleMode::FieldStep
        );
        let is_dynamic = matches!(
            self.mode,
            SymRuleMode::FieldRate
                | SymRuleMode::FieldStep
                | SymRuleMode::SystemRate
                | SymRuleMode::SystemStep
        );

        let op = match attribute {
            "x" if is_grid => SymOp::CoordX,
            "y" if is_grid => SymOp::CoordY,
            "z" if is_grid => SymOp::CoordZ,
            "i" if is_grid => SymOp::GridI,
            "j" if is_grid => SymOp::GridJ,
            "k" if is_grid => SymOp::GridK,
            "nx" if is_grid => SymOp::GridNx,
            "ny" if is_grid => SymOp::GridNy,
            "nz" if is_grid => SymOp::GridNz,
            "dx" if is_grid => SymOp::GridDx,
            "dy" if is_grid => SymOp::GridDy,
            "dz" if is_grid => SymOp::GridDz,
            "edge" if is_grid => SymOp::Edge,
            "edist" if is_grid => SymOp::Edist,
            "t" if is_dynamic => SymOp::Time,
            "dt" if is_dynamic => SymOp::Dt,
            _ => return None,
        };

        let id = self.arena.lock().ok()?.push_node(op);
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id,
        }))
    }

    fn dir_attr(&self) -> Vec<String> {
        let mut attrs = Vec::new();
        if self.mode != SymRuleMode::FieldInit {
            attrs.extend(self.channel_names.iter().cloned());
        }
        if matches!(
            self.mode,
            SymRuleMode::FieldInit | SymRuleMode::FieldRate | SymRuleMode::FieldStep
        ) {
            attrs.extend(
                [
                    "x", "y", "z", "i", "j", "k", "nx", "ny", "nz", "dx", "dy", "dz", "edge",
                    "edist",
                ]
                .into_iter()
                .map(str::to_owned),
            );
        }
        if matches!(
            self.mode,
            SymRuleMode::FieldRate
                | SymRuleMode::FieldStep
                | SymRuleMode::SystemRate
                | SymRuleMode::SystemStep
        ) {
            attrs.push("t".to_owned());
            attrs.push("dt".to_owned());
        }
        attrs
    }
}

/// 规则追踪中的参数代理 `p`（所有参数预占 `consts[0..param_names.len()]`，确保滑块调参零重编译）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct SymParamsObj {
    #[allocative(skip)]
    arena: Arc<Mutex<SymArena>>,
    param_names: Vec<String>,
    param_node_ids: Vec<u32>,
}

starlark_simple_value!(SymParamsObj);

impl fmt::Display for SymParamsObj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SymParams({:?})", self.param_names)
    }
}

#[starlark_value(type = "sym_params")]
impl<'v> StarlarkValue<'v> for SymParamsObj {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let pos = self.param_names.iter().position(|n| n == attribute)?;
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id: self.param_node_ids[pos],
        }))
    }

    fn dir_attr(&self) -> Vec<String> {
        self.param_names.clone()
    }

    fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let key = index
            .unpack_str()
            .ok_or_else(|| anyhow::anyhow!("参数索引必须是字符串，收到 {}", index.get_type()))?;
        let pos = self
            .param_names
            .iter()
            .position(|n| n == key)
            .ok_or_else(|| anyhow::anyhow!("未知参数 `{key}`，可用参数: {:?}", self.param_names))?;
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id: self.param_node_ids[pos],
        }))
    }
}

fn validate_rule_schema(
    mode: SymRuleMode,
    channel_names: &[String],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<()> {
    if param_names.len() != param_defaults.len() {
        bail!(
            "参数名数量 ({}) 与默认值数量 ({}) 不一致",
            param_names.len(),
            param_defaults.len()
        );
    }
    for (name, &val) in param_names.iter().zip(param_defaults.iter()) {
        if !val.is_finite() {
            bail!("参数 `{name}` 的默认值必须为有限实数，收到 {val}");
        }
    }
    let is_grid = matches!(
        mode,
        SymRuleMode::FieldInit | SymRuleMode::FieldRate | SymRuleMode::FieldStep
    );
    for (idx, name) in channel_names.iter().enumerate() {
        if channel_names[..idx].iter().any(|prev| prev == name) {
            bail!("重复的通道名 `{name}`");
        }
        let reserved = matches!(name.as_str(), "t" | "dt" | "rand" | "noise")
            || (is_grid
                && matches!(
                    name.as_str(),
                    "x" | "y" | "z" | "i" | "j" | "k" | "nx" | "ny" | "nz" | "edge" | "edist"
                ));
        if reserved {
            bail!("通道名 `{name}` 与系统保留属性冲突，请改用其他名称");
        }
    }
    for (idx, name) in param_names.iter().enumerate() {
        if param_names[..idx].iter().any(|prev| prev == name) {
            bail!("重复的参数名 `{name}`");
        }
    }
    Ok(())
}

fn build_rule_trace_env<'v>(
    heap: Heap<'v>,
    mode: SymRuleMode,
    channel_names: &[String],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<(Arc<Mutex<SymArena>>, Value<'v>, Value<'v>, usize)> {
    validate_rule_schema(mode, channel_names, param_names, param_defaults)?;
    let mut arena = SymArena::with_mode(mode);

    // 参数槽固定占据 consts[0..param_names.len()]，滑块改值时直接覆写前段缓冲，WGSL 零重编译。
    let mut param_node_ids = Vec::with_capacity(param_names.len());
    for &val in param_defaults {
        param_node_ids.push(arena.push_const(val));
    }

    let mut channel_node_ids = Vec::with_capacity(channel_names.len());
    if mode != SymRuleMode::FieldInit {
        for idx in 0..channel_names.len() {
            channel_node_ids.push(arena.push_node(SymOp::Channel(idx as u32)));
        }
    }

    let initial_nodes = arena.nodes.len();
    let shared = Arc::new(Mutex::new(arena));
    let s_val = heap.alloc(SymStateObj {
        arena: Arc::clone(&shared),
        mode,
        channel_names: channel_names.to_vec(),
        channel_node_ids,
    });
    let p_val = heap.alloc(SymParamsObj {
        arena: Arc::clone(&shared),
        param_names: param_names.to_vec(),
        param_node_ids,
    });
    Ok((shared, s_val, p_val, initial_nodes))
}

fn invoke_sym_callable<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    s_val: Value<'v>,
    p_val: Value<'v>,
    shared: &Arc<Mutex<SymArena>>,
    initial_nodes: usize,
) -> Result<Value<'v>> {
    match eval.eval_function(func, &[s_val, p_val], &[]) {
        Ok(v) => Ok(v),
        Err(err_two) => {
            // 若函数签名只接受 1 个位置参数 `fn(s)`，在未触发任何追踪副作用前自动降级为单参调用。
            let untouched = shared
                .lock()
                .map(|g| g.nodes.len() == initial_nodes && g.poisoned_bool.is_none())
                .unwrap_or(false);
            if untouched {
                eval.eval_function(func, &[s_val], &[])
                    .map_err(|_| anyhow::anyhow!("{err_two}"))
            } else {
                Err(anyhow::anyhow!("{err_two}"))
            }
        }
    }
}

/// 追踪返回 `dict[channel_name -> expr]` 的 Starlark 规则函数 `fn(s, p)`（或 `fn(s)`），
/// 编译为可序列化的 `CompiledSymRule`。
pub fn trace_sym_rule<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    mode: SymRuleMode,
    channel_names: &[String],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<CompiledSymRule> {
    let (shared, s_val, p_val, initial_nodes) = build_rule_trace_env(
        eval.heap(),
        mode,
        channel_names,
        param_names,
        param_defaults,
    )?;

    let ret_val = invoke_sym_callable(eval, func, s_val, p_val, &shared, initial_nodes)?;

    if let Some(msg) = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .poisoned_bool
        .clone()
    {
        bail!("{msg}");
    }

    let dict = DictRef::from_value(ret_val).ok_or_else(|| {
        anyhow::anyhow!(
            "规则函数必须返回 `dict[通道名 -> 表达式]`，收到 {}",
            ret_val.get_type()
        )
    })?;

    let mut update_ids = vec![None; channel_names.len()];
    for (k_val, v_val) in dict.iter() {
        let key = k_val.unpack_str().ok_or_else(|| {
            anyhow::anyhow!(
                "规则返回字典的键必须是通道名字符串，收到 {}",
                k_val.get_type()
            )
        })?;
        let Some(ch_idx) = channel_names.iter().position(|n| n == key) else {
            bail!("规则返回了未知通道 `{key}`，可用通道: {:?}", channel_names);
        };
        let node_id = resolve_sym_arg(v_val, &shared)?;
        update_ids[ch_idx] = Some(node_id);
    }

    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    for (idx, &v) in guard.consts_f64.iter().enumerate() {
        if !v.is_finite() {
            bail!("规则中包含非有限常量 consts[{idx}]={v}");
        }
    }

    Ok(CompiledSymRule {
        mode,
        channel_names: channel_names.to_vec(),
        param_names: param_names.to_vec(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids,
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// 追踪单通道表达式函数 `fn(s, p) -> expr`（或 `fn(s) -> expr`），返回单通道 `CompiledSymRule`。
pub fn trace_sym_expr<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    mode: SymRuleMode,
    output_name: &str,
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<CompiledSymRule> {
    let channels = vec![output_name.to_owned()];
    let (shared, s_val, p_val, initial_nodes) =
        build_rule_trace_env(eval.heap(), mode, &channels, param_names, param_defaults)?;

    let ret_val = invoke_sym_callable(eval, func, s_val, p_val, &shared, initial_nodes)?;

    if let Some(msg) = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .poisoned_bool
        .clone()
    {
        bail!("{msg}");
    }

    let node_id = resolve_sym_arg(ret_val, &shared)?;
    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    for (idx, &v) in guard.consts_f64.iter().enumerate() {
        if !v.is_finite() {
            bail!("规则中包含非有限常量 consts[{idx}]={v}");
        }
    }

    Ok(CompiledSymRule {
        mode,
        channel_names: channels,
        param_names: param_names.to_vec(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids: vec![Some(node_id)],
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// 追踪在完整状态变量集 `channel_names` 上求值的单标量观测函数 `fn(s, p)`（供 `system_state.measure(...)` f64 求值）。
pub fn trace_sym_scalar_obs<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    mode: SymRuleMode,
    channel_names: &[String],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<CompiledSymRule> {
    let (shared, s_val, p_val, initial_nodes) = build_rule_trace_env(
        eval.heap(),
        mode,
        channel_names,
        param_names,
        param_defaults,
    )?;

    let ret_val = invoke_sym_callable(eval, func, s_val, p_val, &shared, initial_nodes)?;

    if let Some(msg) = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
        .poisoned_bool
        .clone()
    {
        bail!("{msg}");
    }

    let node_id = resolve_sym_arg(ret_val, &shared)?;
    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    for (idx, &v) in guard.consts_f64.iter().enumerate() {
        if !v.is_finite() {
            bail!("观测规则中包含非有限常量 consts[{idx}]={v}");
        }
    }

    Ok(CompiledSymRule {
        mode,
        channel_names: channel_names.to_vec(),
        param_names: param_names.to_vec(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids: vec![Some(node_id)],
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// 将数学表达式字符串直接编译为统一 `CompiledSymRule` SSA 图（彻底替代遗留 `CompiledExpr`）。
///
/// 标识符解析优先级：
/// 1. `channel_names` 中已声明的通道名（生成 `SymOp::Channel(k)`）；
/// 2. 若未命中且为 `"speed"` 且存在 `"vx"`/`"vy"`，自动展开为 `sqrt(vx² + vy² [+ vz²])`；
/// 3. 空间坐标 `x` / `y` / `z`、时间 `t` 及常量 `pi` / `e`；
/// 4. 未识别标识符立即返回编译期错误（零静默吞错）。
pub fn compile_expr_str_to_sym_rule(
    expr: &str,
    channel_names: &[String],
    mode: SymRuleMode,
) -> Result<CompiledSymRule> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        bail!("表达式不能为空");
    }
    let mut parser = SymExprStrParser {
        src: trimmed.as_bytes(),
        pos: 0,
        channels: channel_names,
        arena: SymArena::with_mode(mode),
    };
    let out_id = parser.parse_cmp()?;
    parser.skip_ws();
    if parser.pos < parser.src.len() {
        let rest = std::str::from_utf8(&parser.src[parser.pos..]).unwrap_or("");
        bail!("表达式 `{trimmed}` 存在多余尾部字符: `{rest}`");
    }
    Ok(CompiledSymRule {
        mode,
        channel_names: channel_names.to_vec(),
        param_names: Vec::new(),
        nodes: parser.arena.nodes,
        consts_f64: parser.arena.consts_f64,
        consts: parser.arena.consts,
        update_ids: vec![Some(out_id)],
        ext_resources: parser.arena.ext_resources,
        param_bindings: parser.arena.param_bindings,
    })
}

struct SymExprStrParser<'a> {
    src: &'a [u8],
    pos: usize,
    channels: &'a [String],
    arena: SymArena,
}

impl<'a> SymExprStrParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn starts_with(&mut self, s: &str) -> bool {
        self.skip_ws();
        self.src[self.pos..].starts_with(s.as_bytes())
    }

    fn parse_cmp(&mut self) -> Result<u32> {
        let mut lhs = self.parse_add()?;
        loop {
            let cop = if self.starts_with("<=") {
                self.pos += 2;
                SymCmpOp::Le
            } else if self.starts_with(">=") {
                self.pos += 2;
                SymCmpOp::Ge
            } else if self.starts_with("==") {
                self.pos += 2;
                SymCmpOp::Eq
            } else if self.starts_with("!=") {
                self.pos += 2;
                SymCmpOp::Ne
            } else if self.peek() == Some(b'<') {
                self.pos += 1;
                SymCmpOp::Lt
            } else if self.peek() == Some(b'>') {
                self.pos += 1;
                SymCmpOp::Gt
            } else {
                break;
            };
            let rhs = self.parse_add()?;
            lhs = self.arena.push_node(SymOp::Cmp(cop, lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<u32> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = self
                        .arena
                        .push_node(SymOp::Binary(SymBinaryOp::Add, lhs, rhs));
                }
                Some(b'-') => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    lhs = self
                        .arena
                        .push_node(SymOp::Binary(SymBinaryOp::Sub, lhs, rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<u32> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.starts_with("**") {
                break;
            }
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = self
                        .arena
                        .push_node(SymOp::Binary(SymBinaryOp::Mul, lhs, rhs));
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = self
                        .arena
                        .push_node(SymOp::Binary(SymBinaryOp::Div, lhs, rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<u32> {
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(self.arena.push_node(SymOp::Unary(SymUnaryOp::Neg, inner)))
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<u32> {
        let base = self.parse_primary()?;
        if self.starts_with("**") {
            self.pos += 2;
            let exp = self.parse_unary()?;
            return Ok(self
                .arena
                .push_node(SymOp::Binary(SymBinaryOp::Pow, base, exp)));
        }
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_unary()?;
            return Ok(self
                .arena
                .push_node(SymOp::Binary(SymBinaryOp::Pow, base, exp)));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<u32> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let inner = self.parse_cmp()?;
                if self.peek() != Some(b')') {
                    bail!("表达式缺少右括号 `)`");
                }
                self.pos += 1;
                Ok(inner)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_digit() || self.src[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                if self.pos < self.src.len()
                    && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
                {
                    self.pos += 1;
                    if self.pos < self.src.len()
                        && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-')
                    {
                        self.pos += 1;
                    }
                    while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                }
                let s = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| anyhow::anyhow!("表达式包含非法数字"))?;
                let val: f64 = s
                    .parse()
                    .map_err(|_| anyhow::anyhow!("无法解析数字字面量 `{s}`"))?;
                if !val.is_finite() {
                    bail!("数字字面量 `{s}` 超出有限实数范围");
                }
                Ok(self.arena.push_const(val))
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.src.len()
                    && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = std::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| anyhow::anyhow!("表达式包含非法标识符"))?;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        loop {
                            args.push(self.parse_cmp()?);
                            if self.peek() == Some(b',') {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if self.peek() != Some(b')') {
                        bail!("函数调用 `{ident}(...)` 缺少右括号 `)`");
                    }
                    self.pos += 1;
                    return self.emit_call(ident, &args);
                }
                if let Some(ci) = self.channels.iter().position(|ch| ch == ident) {
                    return Ok(self.arena.push_node(SymOp::Channel(ci as u32)));
                }
                if ident == "speed" {
                    if let (Some(vxc), Some(vyc)) = (
                        self.channels.iter().position(|ch| ch == "vx"),
                        self.channels.iter().position(|ch| ch == "vy"),
                    ) {
                        let vx = self.arena.push_node(SymOp::Channel(vxc as u32));
                        let vy = self.arena.push_node(SymOp::Channel(vyc as u32));
                        let vx2 = self
                            .arena
                            .push_node(SymOp::Binary(SymBinaryOp::Mul, vx, vx));
                        let vy2 = self
                            .arena
                            .push_node(SymOp::Binary(SymBinaryOp::Mul, vy, vy));
                        let mut sum =
                            self.arena
                                .push_node(SymOp::Binary(SymBinaryOp::Add, vx2, vy2));
                        if let Some(vzc) = self.channels.iter().position(|ch| ch == "vz") {
                            let vz = self.arena.push_node(SymOp::Channel(vzc as u32));
                            let vz2 = self
                                .arena
                                .push_node(SymOp::Binary(SymBinaryOp::Mul, vz, vz));
                            sum = self
                                .arena
                                .push_node(SymOp::Binary(SymBinaryOp::Add, sum, vz2));
                        }
                        return Ok(self.arena.push_node(SymOp::Unary(SymUnaryOp::Sqrt, sum)));
                    }
                }
                match ident {
                    "x" => Ok(self.arena.push_node(SymOp::CoordX)),
                    "y" => Ok(self.arena.push_node(SymOp::CoordY)),
                    "z" => Ok(self.arena.push_node(SymOp::CoordZ)),
                    "t" => Ok(self.arena.push_node(SymOp::Time)),
                    "pi" => Ok(self.arena.push_const(std::f64::consts::PI)),
                    "e" => Ok(self.arena.push_const(std::f64::consts::E)),
                    other => bail!(
                        "表达式引用了未知变量或通道 `{other}`（可用通道：{:?}）",
                        self.channels
                    ),
                }
            }
            Some(ch) => bail!("表达式遇到意外字符 `{}`", ch as char),
            None => bail!("表达式意外结束"),
        }
    }

    fn emit_call(&mut self, name: &str, args: &[u32]) -> Result<u32> {
        let unary = |arena: &mut SymArena, uop: SymUnaryOp| -> Result<u32> {
            if args.len() != 1 {
                bail!("函数 `{name}` 需要 1 个参数，实际收到 {}", args.len());
            }
            Ok(arena.push_node(SymOp::Unary(uop, args[0])))
        };
        let binary = |arena: &mut SymArena, bop: SymBinaryOp| -> Result<u32> {
            if args.len() != 2 {
                bail!("函数 `{name}` 需要 2 个参数，实际收到 {}", args.len());
            }
            Ok(arena.push_node(SymOp::Binary(bop, args[0], args[1])))
        };
        match name {
            "sin" => unary(&mut self.arena, SymUnaryOp::Sin),
            "cos" => unary(&mut self.arena, SymUnaryOp::Cos),
            "tan" => unary(&mut self.arena, SymUnaryOp::Tan),
            "asin" => unary(&mut self.arena, SymUnaryOp::Asin),
            "acos" => unary(&mut self.arena, SymUnaryOp::Acos),
            "atan" => unary(&mut self.arena, SymUnaryOp::Atan),
            "sinh" => unary(&mut self.arena, SymUnaryOp::Sinh),
            "cosh" => unary(&mut self.arena, SymUnaryOp::Cosh),
            "tanh" => unary(&mut self.arena, SymUnaryOp::Tanh),
            "exp" => unary(&mut self.arena, SymUnaryOp::Exp),
            "log" | "ln" => unary(&mut self.arena, SymUnaryOp::Ln),
            "sqrt" => unary(&mut self.arena, SymUnaryOp::Sqrt),
            "abs" => unary(&mut self.arena, SymUnaryOp::Abs),
            "floor" => unary(&mut self.arena, SymUnaryOp::Floor),
            "ceil" => unary(&mut self.arena, SymUnaryOp::Ceil),
            "atan2" => binary(&mut self.arena, SymBinaryOp::Atan2),
            "min" => binary(&mut self.arena, SymBinaryOp::Min),
            "max" => binary(&mut self.arena, SymBinaryOp::Max),
            "pow" => binary(&mut self.arena, SymBinaryOp::Pow),
            "hypot" => {
                if args.len() != 2 {
                    bail!("函数 `hypot` 需要 2 个参数，实际收到 {}", args.len());
                }
                let a2 = self
                    .arena
                    .push_node(SymOp::Binary(SymBinaryOp::Mul, args[0], args[0]));
                let b2 = self
                    .arena
                    .push_node(SymOp::Binary(SymBinaryOp::Mul, args[1], args[1]));
                let s = self
                    .arena
                    .push_node(SymOp::Binary(SymBinaryOp::Add, a2, b2));
                Ok(self.arena.push_node(SymOp::Unary(SymUnaryOp::Sqrt, s)))
            }
            "clamp" | "clip" => {
                if args.len() != 3 {
                    bail!("函数 `{name}` 需要 3 个参数，实际收到 {}", args.len());
                }
                Ok(self.arena.push_node(SymOp::Clip(args[0], args[1], args[2])))
            }
            "where" => {
                if args.len() != 3 {
                    bail!("函数 `where` 需要 3 个参数，实际收到 {}", args.len());
                }
                Ok(self
                    .arena
                    .push_node(SymOp::Where(args[0], args[1], args[2])))
            }
            other => bail!("表达式不支持函数 `{other}`"),
        }
    }
}

/// 追踪 `sc.field_state(init={ch: const | fn(c), ...}, static={ch: const, ...})` 初值字典为单一 `FieldInit` 规则图。
pub fn trace_field_init_map<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    channel_names: &[String],
    init_values: &[Value<'v>],
    param_names: &[String],
    param_defaults: &[f64],
) -> Result<CompiledSymRule> {
    if channel_names.len() != init_values.len() {
        bail!("trace_field_init_map: 通道数与初值数不匹配");
    }
    let (shared, s_val, p_val, initial_nodes) = build_rule_trace_env(
        eval.heap(),
        SymRuleMode::FieldInit,
        channel_names,
        param_names,
        param_defaults,
    )?;

    let mut update_ids = Vec::with_capacity(channel_names.len());
    for (ch_name, &v_val) in channel_names.iter().zip(init_values.iter()) {
        let resolved_val = if let Some(n) = v_val
            .unpack_i32()
            .map(f64::from)
            .or_else(|| v_val.downcast_ref::<StarlarkFloat>().map(|f| f.0))
        {
            eval.heap().alloc(n)
        } else if v_val.downcast_ref::<SymFieldVal>().is_some() {
            v_val
        } else {
            let nodes_before = shared
                .lock()
                .map(|g| g.nodes.len())
                .unwrap_or(initial_nodes);
            invoke_sym_callable(eval, v_val, s_val, p_val, &shared, nodes_before).map_err(|e| {
                anyhow::anyhow!("field_state init[\"{ch_name}\"] 初值函数追踪失败: {e}")
            })?
        };
        if let Some(msg) = shared
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .poisoned_bool
            .clone()
        {
            bail!("{msg}");
        }
        let node_id = resolve_sym_arg(resolved_val, &shared)?;
        update_ids.push(Some(node_id));
    }

    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    for (idx, &v) in guard.consts_f64.iter().enumerate() {
        if !v.is_finite() {
            bail!("field_state init 中包含非有限常量 consts[{idx}]={v}");
        }
    }

    Ok(CompiledSymRule {
        mode: SymRuleMode::FieldInit,
        channel_names: channel_names.to_vec(),
        param_names: param_names.to_vec(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids,
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// Phase 3 沙箱单次规则追踪：`rule.rate(target, lambda s: {...})` / `rule.step(target, lambda s: {...})`。
///
/// 特点：
/// - 启用 `physical_metric = true`（`.lap()` / `.grad_*()` 自动除以各轴物理格距 `h_i²` / `h_i`）；
/// - 激活 `ActiveTraceGuard`：自动词法捕获 `sc.input` 为 `SymOp::Param(slot)`、捕获跨状态读取/采样为 `ReadExt`/`SampleExt`，并禁止沙箱内副作用注册；
/// - 严格单次调用，绝不在失败后换参数个数重试。
pub fn trace_plan_sym_rule<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    mode: SymRuleMode,
    scene_id: &str,
    channel_names: &[String],
) -> Result<CompiledSymRule> {
    if channel_names.is_empty() {
        bail!("规则目标状态至少需要声明 1 个通道");
    }
    let mut arena = SymArena::with_mode_physical(mode);
    let mut channel_node_ids = Vec::with_capacity(channel_names.len());
    if mode != SymRuleMode::FieldInit {
        for idx in 0..channel_names.len() {
            channel_node_ids.push(arena.push_node(SymOp::Channel(idx as u32)));
        }
    }
    let shared = Arc::new(Mutex::new(arena));
    let s_val = eval.heap().alloc(SymStateObj {
        arena: Arc::clone(&shared),
        mode,
        channel_names: channel_names.to_vec(),
        channel_node_ids,
    });
    let _guard =
        crate::sym_handles::ActiveTraceGuard::enter(Arc::clone(&shared), scene_id.to_owned(), 0);
    let ret_val = eval
        .eval_function(func, &[s_val], &[])
        .map_err(|e| anyhow::anyhow!("规则函数追踪失败（期望单参数 `lambda s: {{...}}`）: {e}"))?;
    let Some(dict) = DictRef::from_value(ret_val) else {
        bail!(
            "规则函数必须返回 dict（通道名 → 表达式），实际返回 {}",
            ret_val.get_type()
        );
    };
    let mut update_ids: Vec<Option<u32>> = vec![None; channel_names.len()];
    for (k, v) in dict.iter() {
        let Some(key) = k.unpack_str() else {
            bail!("规则返回字典的键必须是通道名字符串");
        };
        let Some(pos) = channel_names.iter().position(|c| c == key) else {
            bail!("规则返回了未声明的通道 `{key}`（已声明：{channel_names:?}）");
        };
        let nid = resolve_sym_arg(v, &shared)?;
        update_ids[pos] = Some(nid);
    }
    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    for (idx, &v) in guard.consts_f64.iter().enumerate() {
        if !v.is_finite() {
            bail!("规则中包含非有限字面常量 consts[{idx}]={v}");
        }
    }
    Ok(CompiledSymRule {
        mode,
        channel_names: channel_names.to_vec(),
        param_names: Vec::new(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids,
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

/// Phase 3 网格空间初值单通道追踪：`T=lambda g: exp(-(g.x**2 + g.y**2))`。
pub fn trace_plan_field_init_fn<'v>(
    eval: &mut Evaluator<'v, '_, '_>,
    func: Value<'v>,
    scene_id: &str,
    channel_name: &str,
) -> Result<CompiledSymRule> {
    let shared = Arc::new(Mutex::new(SymArena::with_mode_physical(
        SymRuleMode::FieldInit,
    )));
    let g_val = eval.heap().alloc(SymStateObj {
        arena: Arc::clone(&shared),
        mode: SymRuleMode::FieldInit,
        channel_names: vec![channel_name.to_owned()],
        channel_node_ids: Vec::new(),
    });
    let _guard =
        crate::sym_handles::ActiveTraceGuard::enter(Arc::clone(&shared), scene_id.to_owned(), 0);
    let ret_val = eval
        .eval_function(func, &[g_val], &[])
        .map_err(|e| anyhow::anyhow!("通道 `{channel_name}` 初值函数追踪失败: {e}"))?;
    let nid = resolve_sym_arg(ret_val, &shared)?;
    let guard = shared
        .lock()
        .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
    if let Some(msg) = &guard.poisoned_bool {
        bail!("{msg}");
    }
    Ok(CompiledSymRule {
        mode: SymRuleMode::FieldInit,
        channel_names: vec![channel_name.to_owned()],
        param_names: Vec::new(),
        nodes: guard.nodes.clone(),
        consts_f64: guard.consts_f64.clone(),
        consts: guard.consts.clone(),
        update_ids: vec![Some(nid)],
        ext_resources: guard.ext_resources.clone(),
        param_bindings: guard.param_bindings.clone(),
    })
}

fn fmt_wgsl_f32(v: f32) -> Result<String> {
    if !v.is_finite() {
        bail!("WGSL 字面量必须为有限 f32，收到 {v}");
    }
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        Ok(s)
    } else {
        Ok(format!("{s}.0"))
    }
}

/// 将 2D/3D 动态场规则（`FieldInit` / `FieldRate` / `FieldStep`）编译为 WGSL Compute Shader。
///
/// 布局与语义契约：
/// - 通道主序连续存储：`cur[c * cells + idx]`、`nxt[c * cells + idx]`；
/// - 严格动力学数学：`PowI` 保号快速幂、`Pow` 负底数非整数指数返回 NaN，不对 `ln/log10/sqrt/asin/acos/exp` 静默 clamp；
/// - 编译期校验所有 `consts_f64` 均可安全转为有限 `f32`（拒绝 `1e100` 等溢出常量）；
/// - 全部标量与参数通过 `consts[i]` 传入，仅改滑块参数值时 `wgsl_hash` 100% 恒定。
pub fn compile_sym_rule_to_wgsl(
    rule: &CompiledSymRule,
    is_3d: bool,
    integrator: RuleIntegrator,
    edges: &[EdgeMode],
    bounds: &[Option<[f32; 2]>],
) -> Result<CompiledWgslRule> {
    match rule.mode {
        SymRuleMode::FieldInit => {}
        SymRuleMode::FieldRate => {
            if !matches!(integrator, RuleIntegrator::Euler | RuleIntegrator::Rk2) {
                bail!("网格场 `rate=` 规则的 WGSL 编译仅支持 Euler 或 Rk2，收到 {integrator:?}");
            }
        }
        SymRuleMode::FieldStep => {
            if integrator != RuleIntegrator::Step {
                bail!("网格场 `step=` 规则必须使用 RuleIntegrator::Step，收到 {integrator:?}");
            }
        }
        SymRuleMode::SystemRate
        | SymRuleMode::SystemStep
        | SymRuleMode::StaticField
        | SymRuleMode::GraphNodeRate
        | SymRuleMode::GraphNodeStep
        | SymRuleMode::ParticleRate
        | SymRuleMode::ParticleStep => {
            bail!("规则模式 {:?} 不适用于动态网格场 WGSL 编译", rule.mode);
        }
    }

    // 分区布局：若启用独立 param_bindings，则 WGSL consts 缓冲为 [params[0..P] | literals[0..L]]，彻底隔离字面量与参数。
    let param_prefix = rule.param_bindings.len();
    let mut consts = Vec::with_capacity((param_prefix + rule.consts_f64.len()).max(1));
    for (idx, pb) in rule.param_bindings.iter().enumerate() {
        let f = pb.default_val as f32;
        if !pb.default_val.is_finite() || !f.is_finite() {
            bail!(
                "规则参数 param_bindings[{idx}]({})={} 无法表示为有限 f32",
                pb.input_id,
                pb.default_val
            );
        }
        consts.push(f);
    }
    for (idx, &v) in rule.consts_f64.iter().enumerate() {
        let f = v as f32;
        if !v.is_finite() || !f.is_finite() {
            bail!("规则常量 consts[{idx}]={v} 无法表示为有限 f32（WGSL 编译拒绝）");
        }
        consts.push(f);
    }
    if consts.is_empty() {
        consts.push(0.0);
    }

    let nc = rule.channel_names.len();
    for (c, edge) in edges.iter().enumerate() {
        if let EdgeMode::Dirichlet(dv) = edge {
            let f = *dv as f32;
            if !dv.is_finite() || !f.is_finite() {
                bail!("通道 {c} 的 Dirichlet 边界值 {dv} 不是有限 f32");
            }
        }
    }
    for (c, b) in bounds.iter().enumerate() {
        if let Some([lo, hi]) = b {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                bail!("通道 {c} 的 bounds=[{lo}, {hi}] 非法");
            }
        }
    }

    // 为使用到邻域算子、模板平移或世界坐标采样的通道生成零分支采样函数。
    let mut sample_helpers = String::new();
    let mut used_neighbor_channels = vec![false; nc];
    let mut used_world_sample_channels = vec![false; nc];
    for op in &rule.nodes {
        match *op {
            SymOp::Neighbor(_, ch) | SymOp::ChannelAt { ch, .. } => {
                let cu = ch as usize;
                if cu >= nc {
                    bail!("网格采样算子引用了越界通道索引 {cu}（总通道数 {nc}）");
                }
                used_neighbor_channels[cu] = true;
            }
            SymOp::SampleWorld { ch, .. } => {
                let cu = ch as usize;
                if cu >= nc {
                    bail!("SampleWorld 引用了越界通道索引 {cu}（总通道数 {nc}）");
                }
                used_neighbor_channels[cu] = true;
                used_world_sample_channels[cu] = true;
            }
            _ => {}
        }
    }
    for (c, &used) in used_neighbor_channels.iter().enumerate() {
        if !used {
            continue;
        }
        let edge_mode = edges.get(c).copied().unwrap_or(EdgeMode::Clamp);
        let (wx, wy, wz) = match edge_mode {
            EdgeMode::Periodic => (
                "((xi % nx_i) + nx_i) % nx_i",
                "((yi % ny_i) + ny_i) % ny_i",
                "((zi % nz_i) + nz_i) % nz_i",
            ),
            EdgeMode::Clamp | EdgeMode::Dirichlet(_) => (
                "clamp(xi, 0i, nx_i - 1i)",
                "clamp(yi, 0i, ny_i - 1i)",
                "clamp(zi, 0i, nz_i - 1i)",
            ),
        };
        let _ = writeln!(
            sample_helpers,
            "fn sample_ch{c}(xi: i32, yi: i32, zi: i32, nx_i: i32, ny_i: i32, nz_i: i32, cells: u32) -> f32 {{\n    let cx = u32({wx});\n    let cy = u32({wy});\n    let cz = u32({wz});\n    let n_idx = (cz * u32(ny_i) + cy) * u32(nx_i) + cx;\n    return cur[{c}u * cells + n_idx];\n}}\n"
        );
        if used_world_sample_channels[c] {
            let _ = writeln!(
                sample_helpers,
                "fn sample_world_ch{c}(wx: f32, wy: f32, wz: f32, nx_i: i32, ny_i: i32, nz_i: i32, cells: u32) -> f32 {{\n    let fx = (wx - uni.bmin.x) / max(uni.bmax.x - uni.bmin.x, 1e-6) * f32(nx_i) - 0.5;\n    let fy = (wy - uni.bmin.y) / max(uni.bmax.y - uni.bmin.y, 1e-6) * f32(ny_i) - 0.5;\n    let x0 = i32(floor(fx));\n    let y0 = i32(floor(fy));\n    let tx = fx - f32(x0);\n    let ty = fy - f32(y0);\n    if (nz_i <= 1i) {{\n        let c00 = sample_ch{c}(x0, y0, 0i, nx_i, ny_i, nz_i, cells);\n        let c10 = sample_ch{c}(x0 + 1i, y0, 0i, nx_i, ny_i, nz_i, cells);\n        let c01 = sample_ch{c}(x0, y0 + 1i, 0i, nx_i, ny_i, nz_i, cells);\n        let c11 = sample_ch{c}(x0 + 1i, y0 + 1i, 0i, nx_i, ny_i, nz_i, cells);\n        return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);\n    }}\n    let fz = (wz - uni.bmin.z) / max(uni.bmax.z - uni.bmin.z, 1e-6) * f32(nz_i) - 0.5;\n    let z0 = i32(floor(fz));\n    let tz = fz - f32(z0);\n    let c000 = sample_ch{c}(x0, y0, z0, nx_i, ny_i, nz_i, cells);\n    let c100 = sample_ch{c}(x0 + 1i, y0, z0, nx_i, ny_i, nz_i, cells);\n    let c010 = sample_ch{c}(x0, y0 + 1i, z0, nx_i, ny_i, nz_i, cells);\n    let c110 = sample_ch{c}(x0 + 1i, y0 + 1i, z0, nx_i, ny_i, nz_i, cells);\n    let c001 = sample_ch{c}(x0, y0, z0 + 1i, nx_i, ny_i, nz_i, cells);\n    let c101 = sample_ch{c}(x0 + 1i, y0, z0 + 1i, nx_i, ny_i, nz_i, cells);\n    let c011 = sample_ch{c}(x0, y0 + 1i, z0 + 1i, nx_i, ny_i, nz_i, cells);\n    let c111 = sample_ch{c}(x0 + 1i, y0 + 1i, z0 + 1i, nx_i, ny_i, nz_i, cells);\n    let m0 = mix(mix(c000, c100, tx), mix(c010, c110, tx), ty);\n    let m1 = mix(mix(c001, c101, tx), mix(c011, c111, tx), ty);\n    return mix(m0, m1, tz);\n}}\n"
            );
        }
    }

    let mut body = String::with_capacity(rule.nodes.len() * 56 + 1024);
    for (idx, op) in rule.nodes.iter().enumerate() {
        match *op {
            SymOp::CoordX => {
                let _ = writeln!(body, "    let v{idx}: f32 = px;");
            }
            SymOp::CoordY => {
                let _ = writeln!(body, "    let v{idx}: f32 = py;");
            }
            SymOp::CoordZ => {
                let _ = writeln!(body, "    let v{idx}: f32 = pz;");
            }
            SymOp::GridI => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.x);");
            }
            SymOp::GridJ => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.y);");
            }
            SymOp::GridK => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(gid.z);");
            }
            SymOp::GridNx => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(nx);");
            }
            SymOp::GridNy => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(ny);");
            }
            SymOp::GridNz => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(nz);");
            }
            SymOp::GridDx => {
                let _ = writeln!(body, "    let v{idx}: f32 = dx_f;");
            }
            SymOp::GridDy => {
                let _ = writeln!(body, "    let v{idx}: f32 = dy_f;");
            }
            SymOp::GridDz => {
                let _ = writeln!(body, "    let v{idx}: f32 = dz_f;");
            }
            SymOp::Time => {
                let _ = writeln!(body, "    let v{idx}: f32 = uni.time_dt.x;");
            }
            SymOp::Dt => {
                let _ = writeln!(body, "    let v{idx}: f32 = uni.time_dt.y;");
            }
            SymOp::Edist => {
                let _ = writeln!(body, "    let v{idx}: f32 = f32(ed);");
            }
            SymOp::Edge => {
                let _ = writeln!(body, "    let v{idx}: f32 = select(0.0, 1.0, ed == 0u);");
            }
            SymOp::Const(ci) => {
                let slot = param_prefix as u32 + ci;
                let _ = writeln!(body, "    let v{idx}: f32 = consts[{slot}u];");
            }
            SymOp::Param(pi) => {
                if pi as usize >= param_prefix {
                    bail!("SymOp::Param({pi}) 越界（param_bindings 长度 {param_prefix}）");
                }
                let _ = writeln!(body, "    let v{idx}: f32 = consts[{pi}u];");
            }
            SymOp::ReadExt { .. } | SymOp::SampleExt { .. } => {
                bail!(
                    "单场 WGSL 规则编译器暂不支持外部状态 ReadExt/SampleExt，请走跨场同步执行路径"
                );
            }
            SymOp::Channel(k) => {
                if rule.mode == SymRuleMode::FieldInit {
                    bail!("FieldInit 规则不允许读取通道 s[ch{k}]");
                }
                if k as usize >= nc {
                    bail!("Channel 索引 {k} 越界（总通道数 {nc}）");
                }
                let _ = writeln!(body, "    let v{idx}: f32 = cur[{k}u * cells + idx];");
            }
            SymOp::ChannelAt { ch, di, dj, dk } => {
                if rule.mode == SymRuleMode::FieldInit {
                    bail!("FieldInit 规则不允许使用模板平移算子");
                }
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = sample_ch{ch}(ix + ({di}i), iy + ({dj}i), iz + ({dk}i), nx_i, ny_i, nz_i, cells);"
                );
            }
            SymOp::SampleWorld { ch, wx, wy, wz } => {
                if rule.mode == SymRuleMode::FieldInit {
                    bail!("FieldInit 规则不允许使用世界坐标采样算子");
                }
                let wz_expr = match wz {
                    Some(zid) => format!("v{zid}"),
                    None => "pz".to_owned(),
                };
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = sample_world_ch{ch}(v{wx}, v{wy}, {wz_expr}, nx_i, ny_i, nz_i, cells);"
                );
            }
            SymOp::Neighbor(nop, k) => {
                if rule.mode == SymRuleMode::FieldInit {
                    bail!("FieldInit 规则不允许使用邻域算子");
                }
                let expr = match nop {
                    SymNeighborOp::Lap => {
                        if is_3d {
                            format!(
                                "(sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - 6.0 * cur[{k}u * cells + idx])"
                            )
                        } else {
                            format!(
                                "(sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - 4.0 * cur[{k}u * cells + idx])"
                            )
                        }
                    }
                    SymNeighborOp::LapX => format!(
                        "(sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx])"
                    ),
                    SymNeighborOp::LapY => format!(
                        "(sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx])"
                    ),
                    SymNeighborOp::LapZ => {
                        if is_3d {
                            format!(
                                "(sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx])"
                            )
                        } else {
                            "0.0".to_owned()
                        }
                    }
                    SymNeighborOp::GradX => format!(
                        "(0.5 * (sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells)))"
                    ),
                    SymNeighborOp::GradY => format!(
                        "(0.5 * (sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells)))"
                    ),
                    SymNeighborOp::GradZ => {
                        if is_3d {
                            format!(
                                "(0.5 * (sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells)))"
                            )
                        } else {
                            "0.0".to_owned()
                        }
                    }
                    SymNeighborOp::PhysLap => {
                        let lx = format!(
                            "((sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dx_f * dx_f))"
                        );
                        let ly = format!(
                            "((sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dy_f * dy_f))"
                        );
                        if is_3d {
                            let lz = format!(
                                "((sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dz_f * dz_f))"
                            );
                            format!("({lx} + {ly} + {lz})")
                        } else {
                            format!("({lx} + {ly})")
                        }
                    }
                    SymNeighborOp::PhysLapX => format!(
                        "((sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dx_f * dx_f))"
                    ),
                    SymNeighborOp::PhysLapY => format!(
                        "((sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dy_f * dy_f))"
                    ),
                    SymNeighborOp::PhysLapZ => {
                        if is_3d {
                            format!(
                                "((sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells) + sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - 2.0 * cur[{k}u * cells + idx]) / (dz_f * dz_f))"
                            )
                        } else {
                            "0.0".to_owned()
                        }
                    }
                    SymNeighborOp::PhysGradX => format!(
                        "(0.5 * (sample_ch{k}(ix + 1i, iy, iz, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix - 1i, iy, iz, nx_i, ny_i, nz_i, cells)) / dx_f)"
                    ),
                    SymNeighborOp::PhysGradY => format!(
                        "(0.5 * (sample_ch{k}(ix, iy + 1i, iz, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix, iy - 1i, iz, nx_i, ny_i, nz_i, cells)) / dy_f)"
                    ),
                    SymNeighborOp::PhysGradZ => {
                        if is_3d {
                            format!(
                                "(0.5 * (sample_ch{k}(ix, iy, iz + 1i, nx_i, ny_i, nz_i, cells) - sample_ch{k}(ix, iy, iz - 1i, nx_i, ny_i, nz_i, cells)) / dz_f)"
                            )
                        } else {
                            "0.0".to_owned()
                        }
                    }
                };
                let _ = writeln!(body, "    let v{idx}: f32 = {expr};");
            }
            SymOp::Noise(seed_id) => {
                if rule.mode != SymRuleMode::FieldInit {
                    bail!("更新规则不允许使用 s.noise");
                }
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = hash01_u32(idx, bitcast<u32>(i32(v{seed_id})), 0x9E3779B9u);"
                );
            }
            SymOp::Rand(slot) => {
                if rule.mode != SymRuleMode::FieldStep {
                    bail!("只有离散 FieldStep 规则允许使用 s.rand()");
                }
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = hash01_u32(idx ^ uni.seq_stage.x, {slot}u, uni.seq_stage.y ^ 0x517CC1B7u);"
                );
            }
            SymOp::GraphDegree(_)
            | SymOp::GraphNeighborChannel(_)
            | SymOp::GraphEdgeChannel(_)
            | SymOp::GraphReduce { .. }
            | SymOp::PartSelf(_)
            | SymOp::PartNb(_)
            | SymOp::PartReduce { .. } => {
                bail!("网格场 WGSL 编译器不接受图/粒子归约节点");
            }
            SymOp::PowI(a, n) => {
                let _ = writeln!(body, "    let v{idx}: f32 = powi_f32(v{a}, {n}i);");
            }
            SymOp::Unary(uop, a) => {
                // 严格动力学数学语义：不对 log / sqrt / asin / acos / exp 静默 clamp！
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
                    SymUnaryOp::Log10 => format!("(log(v{a}) * 0.4342944819032518)"),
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
                let _ = writeln!(body, "    let v{idx}: f32 = {expr};");
            }
            SymOp::Binary(bop, a, b) => {
                let expr = match bop {
                    SymBinaryOp::Add => format!("(v{a} + v{b})"),
                    SymBinaryOp::Sub => format!("(v{a} - v{b})"),
                    SymBinaryOp::Mul => format!("(v{a} * v{b})"),
                    SymBinaryOp::Div => format!("(v{a} / v{b})"),
                    SymBinaryOp::Pow => format!("dyn_pow(v{a}, v{b})"),
                    SymBinaryOp::Max => format!("max(v{a}, v{b})"),
                    SymBinaryOp::Min => format!("min(v{a}, v{b})"),
                    SymBinaryOp::Hypot => format!("length(vec2<f32>(v{a}, v{b}))"),
                    SymBinaryOp::Atan2 => format!("atan2(v{a}, v{b})"),
                    SymBinaryOp::And => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) && (v{b} != 0.0))")
                    }
                    SymBinaryOp::Or => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) || (v{b} != 0.0))")
                    }
                    SymBinaryOp::Xor => {
                        format!("select(0.0, 1.0, (v{a} != 0.0) != (v{b} != 0.0))")
                    }
                };
                let _ = writeln!(body, "    let v{idx}: f32 = {expr};");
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
                    "    let v{idx}: f32 = select(0.0, 1.0, v{a} {sym} v{b});"
                );
            }
            SymOp::Clip(a, lo, hi) => {
                let _ = writeln!(body, "    let v{idx}: f32 = clamp(v{a}, v{lo}, v{hi});");
            }
            SymOp::Where(c, x, y) => {
                let _ = writeln!(
                    body,
                    "    let v{idx}: f32 = select(v{y}, v{x}, v{c} != 0.0);"
                );
            }
        }
    }

    // 为每个通道生成写出逻辑（含 Euler / Rk2 / Step / Init、bounds 与 Dirichlet 边界）
    let mut writes = String::with_capacity(nc * 160);
    for c in 0..nc {
        let edge_mode = edges.get(c).copied().unwrap_or(EdgeMode::Clamp);
        let bound = bounds.get(c).copied().flatten();
        match rule.update_ids[c] {
            None => {
                if rule.mode == SymRuleMode::FieldInit {
                    let _ = writeln!(writes, "    nxt[{c}u * cells + idx] = 0.0;");
                } else if integrator == RuleIntegrator::Rk2 {
                    let _ = writeln!(
                        writes,
                        "    nxt[{c}u * cells + idx] = base_cur[{c}u * cells + idx];"
                    );
                } else {
                    let _ = writeln!(
                        writes,
                        "    nxt[{c}u * cells + idx] = cur[{c}u * cells + idx];"
                    );
                }
            }
            Some(uid) => {
                let raw_expr = match (rule.mode, integrator) {
                    (SymRuleMode::FieldInit, _) | (SymRuleMode::FieldStep, _) => {
                        format!("v{uid}")
                    }
                    (SymRuleMode::FieldRate, RuleIntegrator::Euler) => {
                        format!("cur[{c}u * cells + idx] + uni.time_dt.y * v{uid}")
                    }
                    (SymRuleMode::FieldRate, RuleIntegrator::Rk2) => {
                        format!(
                            "base_cur[{c}u * cells + idx] + select(uni.time_dt.y, 0.5 * uni.time_dt.y, uni.seq_stage.z == 0u) * v{uid}"
                        )
                    }
                    _ => unreachable!(),
                };
                let _ = writeln!(writes, "    var out_{c}: f32 = {raw_expr};");
                if let Some([lo, hi]) = bound {
                    match (lo.is_finite(), hi.is_finite()) {
                        (true, true) => {
                            let lo_s = fmt_wgsl_f32(lo)?;
                            let hi_s = fmt_wgsl_f32(hi)?;
                            let _ =
                                writeln!(writes, "    out_{c} = clamp(out_{c}, {lo_s}, {hi_s});");
                        }
                        (true, false) => {
                            let lo_s = fmt_wgsl_f32(lo)?;
                            let _ = writeln!(writes, "    out_{c} = max(out_{c}, {lo_s});");
                        }
                        (false, true) => {
                            let hi_s = fmt_wgsl_f32(hi)?;
                            let _ = writeln!(writes, "    out_{c} = min(out_{c}, {hi_s});");
                        }
                        (false, false) => {}
                    }
                }
                if let EdgeMode::Dirichlet(dv) = edge_mode {
                    let dv_s = fmt_wgsl_f32(dv as f32)?;
                    let _ = writeln!(writes, "    if (ed == 0u) {{ out_{c} = {dv_s}; }}");
                }
                let _ = writeln!(writes, "    nxt[{c}u * cells + idx] = out_{c};");
            }
        }
    }

    let wg_attr = if is_3d {
        "@workgroup_size(4, 4, 4)"
    } else {
        "@workgroup_size(8, 8, 1)"
    };
    let ed_expr = if is_3d {
        "min(min(min(gid.x, nx - 1u - gid.x), min(gid.y, ny - 1u - gid.y)), min(gid.z, nz - 1u - gid.z))"
    } else {
        "min(min(gid.x, nx - 1u - gid.x), min(gid.y, ny - 1u - gid.y))"
    };
    let rk2_binding = if integrator == RuleIntegrator::Rk2 {
        "@group(0) @binding(4) var<storage, read> base_cur: array<f32>;\n"
    } else {
        ""
    };

    let wgsl = format!(
        r#"struct RuleUni {{
    dims: vec4<u32>,
    bmin: vec4<f32>,
    bmax: vec4<f32>,
    time_dt: vec4<f32>,
    seq_stage: vec4<u32>,
}};

@group(0) @binding(0) var<uniform> uni: RuleUni;
@group(0) @binding(1) var<storage, read> consts: array<f32>;
@group(0) @binding(2) var<storage, read> cur: array<f32>;
@group(0) @binding(3) var<storage, read_write> nxt: array<f32>;
{rk2_binding}
fn powi_f32(base_in: f32, exp_in: i32) -> f32 {{
    if (exp_in == 0i) {{
        return 1.0;
    }}
    var base: f32 = base_in;
    let neg: bool = exp_in < 0i;
    var e: u32 = select(u32(exp_in), u32(-exp_in), neg);
    var acc: f32 = 1.0;
    loop {{
        if (e == 0u) {{
            break;
        }}
        if ((e & 1u) == 1u) {{
            acc = acc * base;
        }}
        e = e >> 1u;
        if (e > 0u) {{
            base = base * base;
        }}
    }}
    return select(acc, 1.0 / acc, neg);
}}

fn dyn_pow(a: f32, b: f32) -> f32 {{
    if (a < 0.0) {{
        let bi = round(b);
        if (abs(b - bi) > 1e-6) {{
            return bitcast<f32>(0x7FC00000u);
        }}
        let mag = pow(-a, bi);
        let is_odd = (i32(bi) & 1i) != 0i;
        return select(mag, -mag, is_odd);
    }}
    if (a == 0.0 && b == 0.0) {{
        return 1.0;
    }}
    return pow(a, b);
}}

fn hash01_u32(a: u32, b: u32, c: u32) -> f32 {{
    var h: u32 = a * 0x9E3779B9u ^ b * 0x85EBCA6Bu ^ c * 0xC2B2AE35u;
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}}

{sample_helpers}@compute {wg_attr}
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let nx = uni.dims.x;
    let ny = uni.dims.y;
    let nz = uni.dims.z;
    let cells = uni.dims.w;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {{
        return;
    }}
    let idx = (gid.z * ny + gid.y) * nx + gid.x;
    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let iz = i32(gid.z);
    let nx_i = i32(nx);
    let ny_i = i32(ny);
    let nz_i = i32(nz);
    let ed = {ed_expr};
    let dx_f = (uni.bmax.x - uni.bmin.x) / f32(max(nx, 1u));
    let dy_f = (uni.bmax.y - uni.bmin.y) / f32(max(ny, 1u));
    let dz_f = (uni.bmax.z - uni.bmin.z) / f32(max(nz, 1u));
    let px = uni.bmin.x + (f32(gid.x) + 0.5) * dx_f;
    let py = uni.bmin.y + (f32(gid.y) + 0.5) * dy_f;
    let pz = uni.bmin.z + (f32(gid.z) + 0.5) * dz_f;
{body}
{writes}}}
"#
    );

    let mut h = DefaultHasher::new();
    wgsl.hash(&mut h);
    let wgsl_hash = h.finish();

    Ok(CompiledWgslRule {
        wgsl,
        wgsl_hash,
        consts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym_rule_cpu::{
        FieldGridCtx, eval_sym_init_field_f32, eval_sym_system_f64, step_sym_field_f32,
        step_sym_system_f64,
    };
    use crate::{base_globals_builder, tutor_dialect};
    use starlark::environment::Module;
    use starlark::syntax::AstModule;

    fn trace_starlark_rule(
        src: &str,
        fn_name: &str,
        mode: SymRuleMode,
        channels: &[&str],
        params: &[(&str, f64)],
    ) -> Result<CompiledSymRule> {
        let globals = base_globals_builder().build();
        let ast = AstModule::parse("rule_test.star", src.to_owned(), &tutor_dialect())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ch: Vec<String> = channels.iter().map(|s| (*s).to_owned()).collect();
        let pn: Vec<String> = params.iter().map(|(k, _)| (*k).to_owned()).collect();
        let pv: Vec<f64> = params.iter().map(|(_, v)| *v).collect();
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            eval.eval_module(ast, &globals)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let func = module
                .get(fn_name)
                .ok_or_else(|| anyhow::anyhow!("未找到函数 `{fn_name}`"))?;
            trace_sym_rule(&mut eval, func, mode, &ch, &pn, &pv)
        })
    }

    #[test]
    fn wgsl_hash_is_invariant_to_scalar_parameter_changes() {
        let build = |k: f64| {
            let mut a = SymArena::default();
            let x = a.push_node(SymOp::CoordX);
            let y = a.push_node(SymOp::CoordY);
            let z = a.push_node(SymOp::CoordZ);
            let xx = a.push_node(SymOp::Unary(SymUnaryOp::Sq, x));
            let yy = a.push_node(SymOp::Unary(SymUnaryOp::Sq, y));
            let zz = a.push_node(SymOp::Unary(SymUnaryOp::Sq, z));
            let xy = a.push_node(SymOp::Binary(SymBinaryOp::Add, xx, yy));
            let r2 = a.push_node(SymOp::Binary(SymBinaryOp::Add, xy, zz));
            let kc = a.push_const(-k);
            let arg = a.push_node(SymOp::Binary(SymBinaryOp::Mul, kc, r2));
            let out = a.push_node(SymOp::Unary(SymUnaryOp::Exp, arg));
            compile_sym_field_to_wgsl(&a, out, None).expect("static wgsl compile")
        };
        let (wgsl1, h1, c1) = build(0.8);
        let (wgsl2, h2, c2) = build(3.5);
        assert_eq!(
            h1, h2,
            "structural WGSL hash must not change when scalar consts change"
        );
        assert_eq!(wgsl1, wgsl2);
        assert_ne!(c1, c2);
        assert!(wgsl1.contains("consts[0u]"));
    }

    #[test]
    fn negative_odd_powers_preserve_sign_in_both_op_and_np_power() {
        let src = r#"
def rate(s, p):
    return {
        "a": s.u ** 3,
        "b": s.u ** 5,
        "c": np.power(s.u, 5),
        "d": pow(s.u, -3),
        "u": 0.0,
    }
"#;
        let rule = trace_starlark_rule(
            src,
            "rate",
            SymRuleMode::SystemRate,
            &["u", "a", "b", "c", "d"],
            &[],
        )
        .expect("trace odd powers");

        let mut out = [0.0_f64; 5];
        eval_sym_system_f64(
            &rule,
            &[-2.0, 0.0, 0.0, 0.0, 0.0],
            &[],
            0.0,
            0.01,
            0,
            &mut out,
        )
        .expect("eval odd powers");
        assert!(
            (out[1] - (-8.0)).abs() < 1e-12,
            "(-2)**3 = -8, got {}",
            out[1]
        );
        assert!(
            (out[2] - (-32.0)).abs() < 1e-12,
            "(-2)**5 = -32, got {}",
            out[2]
        );
        assert!(
            (out[3] - (-32.0)).abs() < 1e-12,
            "np.power(-2, 5) = -32, got {}",
            out[3]
        );
        assert!(
            (out[4] - (-0.125)).abs() < 1e-12,
            "pow(-2, -3) = -0.125, got {}",
            out[4]
        );

        // 网格场版本同样生成保号 powi_f32 而非 safe_pow(abs)
        let field_rule = trace_starlark_rule(
            src,
            "rate",
            SymRuleMode::FieldRate,
            &["u", "a", "b", "c", "d"],
            &[],
        )
        .expect("trace field odd powers");
        let wgsl = compile_sym_rule_to_wgsl(&field_rule, false, RuleIntegrator::Euler, &[], &[])
            .expect("compile field odd powers");
        assert!(wgsl.wgsl.contains("powi_f32("));
        assert!(!wgsl.wgsl.contains("safe_pow("));
    }

    #[test]
    fn strict_domain_violations_fail_instead_of_clamping() {
        for expr in [
            "ln(s.u)",
            "sqrt(s.u)",
            "s.u ** 0.5",
            "s.u ** 1.5",
            "asin(s.u * 2.0)",
        ] {
            let src = format!("def rate(s, p):\n    return {{\"u\": {expr}}}\n");
            let rule = trace_starlark_rule(&src, "rate", SymRuleMode::SystemRate, &["u"], &[])
                .expect("trace domain expr");
            let mut out = [0.0_f64; 1];
            let res = eval_sym_system_f64(&rule, &[-1.0], &[], 0.0, 0.01, 0, &mut out);
            assert!(
                res.is_err(),
                "表达式 `{expr}` 在 u=-1 必须显式报错，不应静默 clamp"
            );
        }

        // WGSL 动力学模式中绝不对 log / sqrt / asin / exp 静默 clamp
        let src = r#"
def rate(s, p):
    return {"u": ln(s.u) + sqrt(s.u) + exp(s.u) + asin(s.u)}
"#;
        let rule = trace_starlark_rule(src, "rate", SymRuleMode::FieldRate, &["u"], &[])
            .expect("trace strict wgsl");
        let wgsl = compile_sym_rule_to_wgsl(&rule, false, RuleIntegrator::Euler, &[], &[])
            .expect("compile strict wgsl");
        assert!(!wgsl.wgsl.contains("max(v"));
        assert!(!wgsl.wgsl.contains("clamp(v"));
        assert!(wgsl.wgsl.contains("log("));
        assert!(wgsl.wgsl.contains("sqrt("));
        assert!(wgsl.wgsl.contains("exp("));
        assert!(wgsl.wgsl.contains("asin("));
    }

    #[test]
    fn sym_bool_branching_triggers_poisoned_bool_error() {
        let src_if = r#"
def rate(s, p):
    if s.u > 0.5:
        return {"u": 1.0}
    return {"u": 0.0}
"#;
        let err = trace_starlark_rule(src_if, "rate", SymRuleMode::FieldRate, &["u"], &[])
            .expect_err("if on sym value must fail");
        assert!(
            err.to_string().contains("np.where"),
            "错误应引导使用 np.where，实际: {err}"
        );

        let src_and = r#"
def rate(s, p):
    return {"u": (s.u > 0.0) and (s.u < 1.0)}
"#;
        let err2 = trace_starlark_rule(src_and, "rate", SymRuleMode::FieldRate, &["u"], &[])
            .expect_err("`and` on sym value must fail");
        assert!(err2.to_string().contains("np.logical_and"));

        // 正确写法：np.where + np.logical_and
        let src_ok = r#"
def rate(s, p):
    mask = np.logical_and(s.u > 0.0, s.u < 1.0)
    return {"u": np.where(mask, -s.u, 0.0)}
"#;
        let rule = trace_starlark_rule(src_ok, "rate", SymRuleMode::FieldRate, &["u"], &[])
            .expect("np.where + np.logical_and must succeed");
        let wgsl = compile_sym_rule_to_wgsl(&rule, false, RuleIntegrator::Euler, &[], &[])
            .expect("compile logical_and wgsl");
        assert!(wgsl.wgsl.contains("&&"));
        assert!(wgsl.wgsl.contains("select("));
    }

    #[test]
    fn wgsl_rejects_f32_overflow_constant() {
        let src = r#"
def rate(s, p):
    return {"u": s.u * 1e100}
"#;
        let rule = trace_starlark_rule(src, "rate", SymRuleMode::FieldRate, &["u"], &[])
            .expect("f64 trace allows 1e100");
        let err = compile_sym_rule_to_wgsl(&rule, false, RuleIntegrator::Euler, &[], &[])
            .expect_err("f32 WGSL must reject 1e100");
        assert!(err.to_string().contains("有限 f32"));
    }

    #[test]
    fn slider_param_change_keeps_rule_wgsl_hash_invariant() {
        let src = r#"
def rate(s, p):
    uvv = s.u * s.v * s.v
    return {
        "u": p.Du * s.u.lap() - uvv + p.F * (1.0 - s.u),
        "v": p.Dv * s.v.lap() + uvv - (p.F + p.k) * s.v,
    }
"#;
        let r1 = trace_starlark_rule(
            src,
            "rate",
            SymRuleMode::FieldRate,
            &["u", "v"],
            &[("Du", 0.2), ("Dv", 0.1), ("F", 0.037), ("k", 0.060)],
        )
        .expect("trace gs 1");
        let r2 = trace_starlark_rule(
            src,
            "rate",
            SymRuleMode::FieldRate,
            &["u", "v"],
            &[("Du", 0.25), ("Dv", 0.12), ("F", 0.055), ("k", 0.062)],
        )
        .expect("trace gs 2");

        let w1 = compile_sym_rule_to_wgsl(
            &r1,
            false,
            RuleIntegrator::Euler,
            &[EdgeMode::Periodic, EdgeMode::Periodic],
            &[Some([0.0, 1.0]), Some([0.0, 1.0])],
        )
        .expect("wgsl 1");
        let w2 = compile_sym_rule_to_wgsl(
            &r2,
            false,
            RuleIntegrator::Euler,
            &[EdgeMode::Periodic, EdgeMode::Periodic],
            &[Some([0.0, 1.0]), Some([0.0, 1.0])],
        )
        .expect("wgsl 2");

        assert_eq!(w1.wgsl_hash, w2.wgsl_hash);
        assert_eq!(w1.wgsl, w2.wgsl);
        assert_ne!(w1.consts, w2.consts);
        assert!((w1.consts[2] - 0.037).abs() < 1e-6);
        assert!((w2.consts[2] - 0.055).abs() < 1e-6);
    }

    #[test]
    fn system_state_f64_rk45_harmonic_oscillator_accuracy() {
        // 0D 系统允许通道命名为 x、v（不与网格坐标冲突）
        let src = r#"
def rate(s, p):
    return {
        "x": s.v,
        "v": -(p.omega ** 2) * s.x,
    }
"#;
        let rule = trace_starlark_rule(
            src,
            "rate",
            SymRuleMode::SystemRate,
            &["x", "v"],
            &[("omega", 2.0)],
        )
        .expect("trace oscillator");

        let mut state = [1.0_f64, 0.0_f64];
        let mut t = 0.0_f64;
        let mut seq = 0_u64;
        let dt = 0.05_f64;
        for _ in 0..200 {
            step_sym_system_f64(
                &rule,
                &mut state,
                &[2.0],
                &mut t,
                dt,
                &mut seq,
                RuleIntegrator::Rk45,
                &[None, None],
            )
            .expect("rk45 step");
        }
        let exact_x = (2.0 * t).cos();
        let exact_v = -2.0 * (2.0 * t).sin();
        assert!(
            (state[0] - exact_x).abs() < 1e-6,
            "t={t}: x={}, exact={exact_x}",
            state[0]
        );
        assert!(
            (state[1] - exact_v).abs() < 1e-6,
            "t={t}: v={}, exact={exact_v}",
            state[1]
        );
    }

    #[test]
    fn system_state_discrete_step_with_rand_and_mode_gating() {
        // 连续 rate= 禁止 s.rand()
        let bad = "def rate(s, p):\n    return {\"x\": s.rand()}\n";
        assert!(trace_starlark_rule(bad, "rate", SymRuleMode::SystemRate, &["x"], &[]).is_err());

        // 离散 step= 允许 s.rand()，且同种子可复现
        let good = r#"
def step(s, p):
    jump = np.where(s.rand() > 0.5, 1.0, -1.0)
    return {"x": s.x + jump}
"#;
        let rule = trace_starlark_rule(good, "step", SymRuleMode::SystemStep, &["x"], &[])
            .expect("trace discrete walk");

        let mut s1 = [0.0_f64];
        let mut t1 = 0.0;
        let mut seq1 = 0;
        for _ in 0..50 {
            step_sym_system_f64(
                &rule,
                &mut s1,
                &[],
                &mut t1,
                1.0,
                &mut seq1,
                RuleIntegrator::Step,
                &[],
            )
            .expect("step 1");
        }
        let mut s2 = [0.0_f64];
        let mut t2 = 0.0;
        let mut seq2 = 0;
        for _ in 0..50 {
            step_sym_system_f64(
                &rule,
                &mut s2,
                &[],
                &mut t2,
                1.0,
                &mut seq2,
                RuleIntegrator::Step,
                &[],
            )
            .expect("step 2");
        }
        assert_eq!(s1[0], s2[0], "同 step_seq 序列必须完全可复现");
        assert!(s1[0].abs() <= 50.0);
    }

    #[test]
    fn field_state_init_and_heat_conservation_cpu_and_rk2_wgsl() {
        let init_src = r#"
def init(s):
    return {"u": np.exp(-(s.x ** 2 + s.y ** 2) * 8.0) + 0.01 * s.noise(42)}
"#;
        let init_rule = trace_starlark_rule(init_src, "init", SymRuleMode::FieldInit, &["u"], &[])
            .expect("trace init");

        let rate_src = r#"
def rate(s, p):
    return {"u": p.alpha * s.u.lap()}
"#;
        let rate_rule = trace_starlark_rule(
            rate_src,
            "rate",
            SymRuleMode::FieldRate,
            &["u"],
            &[("alpha", 0.2)],
        )
        .expect("trace heat");

        let ctx = FieldGridCtx {
            dims: [24, 24, 1],
            bmin: [-1.0, -1.0, 0.0],
            bmax: [1.0, 1.0, 1.0],
            t: 0.0,
            dt: 0.25,
            step_seq: 0,
        };
        let mut cur = eval_sym_init_field_f32(&init_rule, &[], ctx).expect("eval init");
        let mut nxt = vec![0.0_f32; ctx.cells()];
        let sum0: f32 = cur.iter().sum();

        for step in 0..20 {
            let mut c = ctx;
            c.t = step as f64 * ctx.dt;
            c.step_seq = step;
            step_sym_field_f32(
                &rate_rule,
                &[0.2],
                &cur,
                &mut nxt,
                c,
                RuleIntegrator::Rk2,
                &[EdgeMode::Periodic],
                &[None],
            )
            .expect("heat rk2 step");
            std::mem::swap(&mut cur, &mut nxt);
        }
        let sum1: f32 = cur.iter().sum();
        assert!(
            (sum1 - sum0).abs() < 1e-3,
            "周期边界热扩散总量守恒: sum0={sum0}, sum1={sum1}"
        );

        let wgsl = compile_sym_rule_to_wgsl(
            &rate_rule,
            false,
            RuleIntegrator::Rk2,
            &[EdgeMode::Periodic],
            &[None],
        )
        .expect("compile rk2 wgsl");
        assert!(
            wgsl.wgsl
                .contains("@binding(4) var<storage, read> base_cur")
        );
        assert!(wgsl.wgsl.contains("sample_ch0("));
    }

    #[test]
    fn sym_compare_ops_match_all_four_orderings_and_reverse() {
        let src = r#"
def step(s, p):
    return {
        "lt": np.where(s.x < 2.0, 1.0, 0.0),
        "gt": np.where(s.x > 2.0, 1.0, 0.0),
        "le": np.where(s.x <= 2.0, 1.0, 0.0),
        "ge": np.where(s.x >= 2.0, 1.0, 0.0),
        "rlt": np.where(2.0 < s.x, 1.0, 0.0),
        "rle": np.where(2.0 <= s.x, 1.0, 0.0),
    }
"#;
        let rule = trace_starlark_rule(
            src,
            "step",
            SymRuleMode::SystemStep,
            &["x", "lt", "gt", "le", "ge", "rlt", "rle"],
            &[],
        )
        .expect("trace compare ops");
        let eval_at = |x: f64| {
            let mut st = vec![x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let mut t = 0.0_f64;
            let mut seq = 0_u64;
            let bounds = vec![None; 7];
            step_sym_system_f64(
                &rule,
                &mut st,
                &[],
                &mut t,
                1.0,
                &mut seq,
                RuleIntegrator::Step,
                &bounds,
            )
            .expect("step");
            st
        };
        // x = 1.0: lt=1, gt=0, le=1, ge=0, rlt(2<1)=0, rle(2<=1)=0
        assert_eq!(&eval_at(1.0)[1..], &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // x = 2.0: lt=0, gt=0, le=1, ge=1, rlt(2<2)=0, rle(2<=2)=1
        assert_eq!(&eval_at(2.0)[1..], &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        // x = 3.0: lt=0, gt=1, le=0, ge=1, rlt(2<3)=1, rle(2<=3)=1
        assert_eq!(&eval_at(3.0)[1..], &[0.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
    }
}
