use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt;
use std::sync::{Arc, Mutex};

use allocative::Allocative;
use anyhow::{Result, bail};
use starlark::any::ProvidesStaticType;
use starlark::environment::{Methods, MethodsBuilder, MethodsStatic};
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::float::StarlarkFloat;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};

use crate::sym_field::{
    EdgeMode, SymArena, SymBinaryOp, SymExtResource, SymFieldVal, SymOp, SymUnaryOp,
    unpack_sym_scalar,
};

#[derive(Clone)]
struct ActiveTraceCtx {
    arena: Arc<Mutex<SymArena>>,
    scene_id: String,
    default_layer: u8,
}

thread_local! {
    static ACTIVE_TRACE: RefCell<Option<ActiveTraceCtx>> = const { RefCell::new(None) };
}

/// RAII 追踪沙箱守卫：在规则函数求值期间激活词法 `InputId`/`StateId` 自动提升并禁止副作用注册。
pub struct ActiveTraceGuard {
    prev: Option<ActiveTraceCtx>,
}

impl ActiveTraceGuard {
    pub fn enter(arena: Arc<Mutex<SymArena>>, scene_id: String, default_layer: u8) -> Self {
        let prev = ACTIVE_TRACE.with(|cell| {
            cell.replace(Some(ActiveTraceCtx {
                arena,
                scene_id,
                default_layer,
            }))
        });
        Self { prev }
    }
}

impl Drop for ActiveTraceGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        ACTIVE_TRACE.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// 是否正处于纯规则追踪沙箱内（沙箱内禁止注册场景对象或修改场景表）。
pub fn is_tracing_sandbox() -> bool {
    ACTIVE_TRACE.with(|cell| cell.borrow().is_some())
}

/// 读取当前活动追踪上下文的 `SymArena` 与所属 `scene_id`。
pub fn active_trace_arena() -> Option<(Arc<Mutex<SymArena>>, String, u8)> {
    ACTIVE_TRACE.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|c| (Arc::clone(&c.arena), c.scene_id.clone(), c.default_layer))
    })
}

fn check_same_scene(handle_scene: &str, expected_scene: &str, what: &str) -> Result<()> {
    if !expected_scene.is_empty() && !handle_scene.is_empty() && handle_scene != expected_scene {
        bail!(
            "跨场景引用禁止：{what} 属于场景 `{handle_scene}`，不能在场景 `{expected_scene}` 的规则中使用"
        );
    }
    Ok(())
}

// =============================================================================
// 1. 外生输入句柄 SymInputVal（sc.input(...)）
// =============================================================================

/// 场景外生输入句柄（`sc.input(init, ...)`）：
/// - 规则追踪上下文中自动生成独立 `SymOp::Param(slot)`，按稳定 `input_id` 区分（不受字面值相同影响）；
/// - 常规绘制/脚本算术中按当前快照值 `numeric_init` 运算；
/// - 非数值输入（`str`/`bool`/`list`）不进入数值参数槽。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SymInputVal {
    pub input_id: String,
    pub scene_id: String,
    pub numeric_init: Option<f64>,
    pub display_val: String,
}

starlark_simple_value!(SymInputVal);

impl fmt::Display for SymInputVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(v) = self.numeric_init {
            write!(f, "{v}")
        } else {
            write!(f, "{}", self.display_val)
        }
    }
}

impl SymInputVal {
    /// 将当前数值输入提升为指定 `SymArena` 内的 `SymFieldVal(SymOp::Param(slot))`。
    pub fn lift_to_sym<'v>(
        &self,
        arena: &Arc<Mutex<SymArena>>,
        heap: Heap<'v>,
    ) -> Result<Value<'v>> {
        let Some(v) = self.numeric_init else {
            bail!(
                "非数值输入 `{}` ({}) 不能进入数值物理规则表达式",
                self.input_id,
                self.display_val
            );
        };
        if let Some((_, ref expected_scene, _)) = active_trace_arena() {
            check_same_scene(
                &self.scene_id,
                expected_scene,
                &format!("sc.input `{}`", self.input_id),
            )?;
        }
        let id = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_param(&self.input_id, v);
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(arena),
            id,
        }))
    }

    fn bin_op<'v>(
        &self,
        other: Value<'v>,
        op: SymBinaryOp,
        rev: bool,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        // 1. 另一侧是 SymFieldVal，或处于活动追踪沙箱中：提升为符号参数运算
        let arena_opt = other
            .downcast_ref::<SymFieldVal>()
            .map(|sf| Arc::clone(&sf.arena))
            .or_else(|| active_trace_arena().map(|(a, _, _)| a));
        if let Some(arena) = arena_opt {
            let res = (|| -> Result<Value<'v>> {
                let lhs_sym = self.lift_to_sym(&arena, heap)?;
                let aid = lhs_sym
                    .downcast_ref::<SymFieldVal>()
                    .expect("lift_to_sym returns SymFieldVal")
                    .id;
                let bid = resolve_value_for_arena(other, &arena)?;
                let (x, y) = if rev { (bid, aid) } else { (aid, bid) };
                let id = arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(op, x, y));
                Ok(heap.alloc(SymFieldVal { arena, id }))
            })();
            return Some(res.map_err(Into::into));
        }

        // 2. 常规绘制/脚本上下文：按快照数值计算
        let a = self.numeric_init?;
        let b = unpack_numeric_or_input(other)?;
        let (x, y) = if rev { (b, a) } else { (a, b) };
        let out = match op {
            SymBinaryOp::Add => x + y,
            SymBinaryOp::Sub => x - y,
            SymBinaryOp::Mul => x * y,
            SymBinaryOp::Div => {
                if y == 0.0 {
                    return Some(Err(anyhow::anyhow!(
                        "SymInput `{}` 运算除零",
                        self.input_id
                    )
                    .into()));
                }
                x / y
            }
            _ => return None,
        };
        Some(Ok(heap.alloc(out)))
    }
}

#[starlark_value(type = "scene_input")]
impl<'v> StarlarkValue<'v> for SymInputVal {
    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        if let Some((arena, _, _)) = active_trace_arena() {
            let lifted = self.lift_to_sym(&arena, heap)?;
            let sf = lifted.downcast_ref::<SymFieldVal>().unwrap();
            let id = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_node(SymOp::Unary(SymUnaryOp::Neg, sf.id));
            return Ok(heap.alloc(SymFieldVal { arena, id }));
        }
        let v = self
            .numeric_init
            .ok_or_else(|| anyhow::anyhow!("非数值输入 `{}` 不支持取负", self.input_id))?;
        Ok(heap.alloc(-v))
    }

    fn plus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        if let Some((arena, _, _)) = active_trace_arena() {
            return self.lift_to_sym(&arena, heap).map_err(Into::into);
        }
        let v = self
            .numeric_init
            .ok_or_else(|| anyhow::anyhow!("非数值输入 `{}` 不支持一元正号", self.input_id))?;
        Ok(heap.alloc(v))
    }

    fn add(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(other, SymBinaryOp::Add, false, heap)
    }
    fn radd(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Add, true, heap)
    }
    fn sub(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.bin_op(other, SymBinaryOp::Sub, false, heap)
            .unwrap_or_else(|| {
                Err(anyhow::anyhow!("SymInput 减法不支持操作数 {}", other.get_type()).into())
            })
    }
    fn rsub(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Sub, true, heap)
    }
    fn mul(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(other, SymBinaryOp::Mul, false, heap)
    }
    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Mul, true, heap)
    }
    fn div(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.bin_op(other, SymBinaryOp::Div, false, heap)
            .unwrap_or_else(|| {
                Err(anyhow::anyhow!("SymInput 除法不支持操作数 {}", other.get_type()).into())
            })
    }
    fn rdiv(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Div, true, heap)
    }

    fn compare(&self, other: Value<'v>) -> starlark::Result<Ordering> {
        let a = self
            .numeric_init
            .ok_or_else(|| anyhow::anyhow!("非数值输入 `{}` 不支持大小比较", self.input_id))?;
        let b = unpack_numeric_or_input(other)
            .ok_or_else(|| anyhow::anyhow!("SymInput 不能与 {} 比较", other.get_type()))?;
        a.partial_cmp(&b)
            .ok_or_else(|| anyhow::anyhow!("NaN 无法比较").into())
    }
}

// =============================================================================
// 2. 符号 2D/3D 向量值 SymVecVal（i.pos / i.vel / em.E.sample(i.pos)）
// =============================================================================

/// 规则追踪中的 2D/3D 符号向量（保持底层全部为 `SymOp` SSA 节点）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SymVecVal {
    #[allocative(skip)]
    pub arena: Arc<Mutex<SymArena>>,
    pub ids: [u32; 3],
    pub dim: u8,
}

starlark_simple_value!(SymVecVal);

impl fmt::Display for SymVecVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SymVec{}(v{}, v{}, v{})",
            self.dim, self.ids[0], self.ids[1], self.ids[2]
        )
    }
}

impl SymVecVal {
    pub fn new(arena: Arc<Mutex<SymArena>>, ids: [u32; 3], dim: u8) -> Self {
        Self { arena, ids, dim }
    }

    fn map_vec_bin<'v>(
        &self,
        other: &SymVecVal,
        op: SymBinaryOp,
        heap: Heap<'v>,
    ) -> starlark::Result<Value<'v>> {
        if !Arc::ptr_eq(&self.arena, &other.arena) {
            return Err(anyhow::anyhow!("SymVec 跨 arena 运算不支持").into());
        }
        let mut g = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let mut out = [0u32; 3];
        let dim = self.dim.max(other.dim);
        for k in 0..3 {
            out[k] = g.push_node(SymOp::Binary(op, self.ids[k], other.ids[k]));
        }
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            ids: out,
            dim,
        }))
    }

    fn map_scalar_bin<'v>(
        &self,
        scalar: Value<'v>,
        op: SymBinaryOp,
        rev: bool,
        heap: Heap<'v>,
    ) -> starlark::Result<Value<'v>> {
        let sid = resolve_value_for_arena(scalar, &self.arena)?;
        let mut g = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let mut out = [0u32; 3];
        for k in 0..3 {
            let (a, b) = if rev {
                (sid, self.ids[k])
            } else {
                (self.ids[k], sid)
            };
            out[k] = g.push_node(SymOp::Binary(op, a, b));
        }
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            ids: out,
            dim: self.dim,
        }))
    }
}

#[starlark_value(type = "sym_vec")]
impl<'v> StarlarkValue<'v> for SymVecVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let idx = match attribute {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return None,
        };
        Some(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id: self.ids[idx],
        }))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "x" | "y" | "z")
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["x".to_owned(), "y".to_owned(), "z".to_owned()]
    }

    fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let i = index
            .unpack_i32()
            .ok_or_else(|| anyhow::anyhow!("SymVec 下标必须为整数 0/1/2"))?;
        if !(0..=2).contains(&i) {
            return Err(anyhow::anyhow!("SymVec 下标 {i} 越界").into());
        }
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(&self.arena),
            id: self.ids[i as usize],
        }))
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let mut g = self
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let ids = [
            g.push_node(SymOp::Unary(SymUnaryOp::Neg, self.ids[0])),
            g.push_node(SymOp::Unary(SymUnaryOp::Neg, self.ids[1])),
            g.push_node(SymOp::Unary(SymUnaryOp::Neg, self.ids[2])),
        ];
        Ok(heap.alloc(Self {
            arena: Arc::clone(&self.arena),
            ids,
            dim: self.dim,
        }))
    }

    fn add(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let rhs = other.downcast_ref::<SymVecVal>()?;
        Some(self.map_vec_bin(rhs, SymBinaryOp::Add, heap))
    }

    fn sub(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let rhs = other
            .downcast_ref::<SymVecVal>()
            .ok_or_else(|| anyhow::anyhow!("SymVec 减法只支持 SymVec"))?;
        self.map_vec_bin(rhs, SymBinaryOp::Sub, heap)
    }

    fn mul(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        Some(self.map_scalar_bin(other, SymBinaryOp::Mul, false, heap))
    }

    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        Some(self.map_scalar_bin(lhs, SymBinaryOp::Mul, true, heap))
    }

    fn div(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.map_scalar_bin(other, SymBinaryOp::Div, false, heap)
    }
}

/// 3D 叉积 `cross(a, b)`（支持 `SymVecVal` 或 2D/3D 数值元组，2D 自动补 `z=0`）。
pub fn sym_cross<'v>(a: Value<'v>, b: Value<'v>, heap: Heap<'v>) -> Result<Value<'v>> {
    if let (Some(va), Some(vb)) = (a.downcast_ref::<SymVecVal>(), b.downcast_ref::<SymVecVal>()) {
        if !Arc::ptr_eq(&va.arena, &vb.arena) {
            bail!("cross(a, b) 两个符号向量不属于同一个追踪上下文");
        }
        let mut g = va
            .arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let sub_mul = |g: &mut SymArena, p1: u32, q1: u32, p2: u32, q2: u32| -> u32 {
            let m1 = g.push_node(SymOp::Binary(SymBinaryOp::Mul, p1, q1));
            let m2 = g.push_node(SymOp::Binary(SymBinaryOp::Mul, p2, q2));
            g.push_node(SymOp::Binary(SymBinaryOp::Sub, m1, m2))
        };
        let cx = sub_mul(&mut g, va.ids[1], vb.ids[2], va.ids[2], vb.ids[1]);
        let cy = sub_mul(&mut g, va.ids[2], vb.ids[0], va.ids[0], vb.ids[2]);
        let cz = sub_mul(&mut g, va.ids[0], vb.ids[1], va.ids[1], vb.ids[0]);
        return Ok(heap.alloc(SymVecVal {
            arena: Arc::clone(&va.arena),
            ids: [cx, cy, cz],
            dim: 3,
        }));
    }
    let unpack3 = |v: Value<'v>| -> Option<[f64; 3]> {
        let t = TupleRef::from_value(v)?;
        let c = t.content();
        if c.len() == 2 {
            Some([
                unpack_numeric_or_input(c[0])?,
                unpack_numeric_or_input(c[1])?,
                0.0,
            ])
        } else if c.len() == 3 {
            Some([
                unpack_numeric_or_input(c[0])?,
                unpack_numeric_or_input(c[1])?,
                unpack_numeric_or_input(c[2])?,
            ])
        } else {
            None
        }
    };
    if let (Some(u), Some(w)) = (unpack3(a), unpack3(b)) {
        return Ok(heap.alloc((
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        )));
    }
    bail!(
        "cross(a, b) 仅支持 SymVec 或 2D/3D 数值元组，收到 ({}, {})",
        a.get_type(),
        b.get_type()
    )
}

// =============================================================================
// 3. 外部状态字段句柄 SymExtFieldVal（state.ch / em.E / pend.theta）
// =============================================================================

/// 指向某 `sc.state` 通道的强身份句柄：
/// - 0D/标量跨状态引用：在规则追踪中生成 `SymOp::ReadExt`；
/// - 网格场跨状态采样：`.sample(pos_or_x[, y, z])` 在消费者 arena 中生成 `SymOp::SampleExt`；
/// - 矢量通道支持 `.x` / `.y` / `.z` 切片；
/// - 0D 通道传入 `vary(pend.theta)` 时返回可写通道键 `state_id.channel`。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SymExtFieldVal {
    pub state_id: String,
    pub scene_id: String,
    pub channel_name: String,
    pub channel_idx: u32,
    pub arity: u8,
    pub component: Option<u8>,
    #[allocative(skip)]
    pub edge_mode: EdgeMode,
    pub is_grid: bool,
    pub is_scalar_domain: bool,
    pub is_unknown: bool,
    pub snapshot_val: Option<f64>,
    pub bounds: [f64; 4],
    pub bounds_z: Option<[f64; 2]>,
}

starlark_simple_value!(SymExtFieldVal);

impl fmt::Display for SymExtFieldVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(c) = self.component {
            let suffix = match c {
                0 => "x",
                1 => "y",
                _ => "z",
            };
            write!(
                f,
                "<Field {}.{}.{suffix}>",
                self.state_id, self.channel_name
            )
        } else {
            write!(f, "<Field {}.{}>", self.state_id, self.channel_name)
        }
    }
}

impl SymExtFieldVal {
    pub fn to_resource(&self, comp_override: Option<u8>) -> SymExtResource {
        SymExtResource {
            state_id: self.state_id.clone(),
            channel_name: self.channel_name.clone(),
            channel_idx: self.channel_idx,
            component: comp_override.or(self.component),
            edge_mode: self.edge_mode,
        }
    }

    pub fn lift_read<'v>(&self, arena: &Arc<Mutex<SymArena>>, heap: Heap<'v>) -> Result<Value<'v>> {
        if self.arity > 1 && self.component.is_none() {
            bail!(
                "矢量字段 `{}.{}` 不能直接作为标量读取，请使用 `.x`/`.y`/`.z` 或 `.sample(...)`",
                self.state_id,
                self.channel_name
            );
        }
        let layer = if let Some((_, ref expected_scene, l)) = active_trace_arena() {
            check_same_scene(
                &self.scene_id,
                expected_scene,
                &format!("状态字段 `{}.{}`", self.state_id, self.channel_name),
            )?;
            l
        } else {
            0
        };
        let mut g = arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
        let slot = g.register_ext_resource(self.to_resource(None));
        let id = g.push_node(SymOp::ReadExt {
            resource_slot: slot,
            layer,
        });
        Ok(heap.alloc(SymFieldVal {
            arena: Arc::clone(arena),
            id,
        }))
    }

    fn bin_op<'v>(
        &self,
        other: Value<'v>,
        op: SymBinaryOp,
        rev: bool,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        let arena_opt = other
            .downcast_ref::<SymFieldVal>()
            .map(|sf| Arc::clone(&sf.arena))
            .or_else(|| active_trace_arena().map(|(a, _, _)| a));
        if let Some(arena) = arena_opt {
            let res = (|| -> Result<Value<'v>> {
                let lhs_sym = self.lift_read(&arena, heap)?;
                let aid = lhs_sym.downcast_ref::<SymFieldVal>().unwrap().id;
                let bid = resolve_value_for_arena(other, &arena)?;
                let (x, y) = if rev { (bid, aid) } else { (aid, bid) };
                let id = arena
                    .lock()
                    .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                    .push_node(SymOp::Binary(op, x, y));
                Ok(heap.alloc(SymFieldVal { arena, id }))
            })();
            return Some(res.map_err(Into::into));
        }
        let a = self.snapshot_val?;
        let b = unpack_numeric_or_input(other)?;
        let (x, y) = if rev { (b, a) } else { (a, b) };
        let out = match op {
            SymBinaryOp::Add => x + y,
            SymBinaryOp::Sub => x - y,
            SymBinaryOp::Mul => x * y,
            SymBinaryOp::Div => {
                if y == 0.0 {
                    return Some(Err(anyhow::anyhow!(
                        "字段 `{}.{}` 除零",
                        self.state_id,
                        self.channel_name
                    )
                    .into()));
                }
                x / y
            }
            _ => return None,
        };
        Some(Ok(heap.alloc(out)))
    }
}

#[starlark_module]
fn sym_ext_field_methods(methods: &mut MethodsBuilder) {
    /// 跨状态世界坐标采样：`em.E.sample(i.pos)` 或 `em.Ex.sample(i.x, i.y[, i.z])`。
    fn sample<'v>(
        this: &SymExtFieldVal,
        pos_or_x: Value<'v>,
        y: Option<Value<'v>>,
        z: Option<Value<'v>>,
        #[starlark(require = named)] layer: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if !this.is_grid {
            bail!(
                "`.sample(...)` 只能用于网格场状态，但 `{}.{}` 不属于 Grid 域",
                this.state_id,
                this.channel_name
            );
        }
        let (arena, expected_scene, default_layer) = active_trace_arena().ok_or_else(|| {
            anyhow::anyhow!(
                "`{}.{}.sample(...)` 必须在规则追踪函数（如 rule.rate / rule.force）内部调用",
                this.state_id,
                this.channel_name
            )
        })?;
        check_same_scene(
            &this.scene_id,
            &expected_scene,
            &format!("网格场 `{}.{}`", this.state_id, this.channel_name),
        )?;
        let eff_layer: u8 = match layer {
            None => default_layer,
            Some("stage") => 0,
            Some("step_start") => 1,
            Some("committed") => 2,
            Some(other) => {
                bail!("不支持的采样时间层 `{other}`，可选 stage / step_start / committed")
            }
        };

        let (wx, wy, wz) = if let Some(vec) = pos_or_x.downcast_ref::<SymVecVal>() {
            if !Arc::ptr_eq(&vec.arena, &arena) {
                bail!("`.sample(pos)` 的坐标向量不属于当前规则追踪上下文");
            }
            (
                vec.ids[0],
                vec.ids[1],
                if vec.dim >= 3 { Some(vec.ids[2]) } else { None },
            )
        } else if let Some(tup) = TupleRef::from_value(pos_or_x) {
            let c = tup.content();
            if c.len() < 2 || c.len() > 3 {
                bail!("`.sample(pos)` 坐标元组长度必须为 2 或 3");
            }
            let x_id = resolve_value_for_arena(c[0], &arena)?;
            let y_id = resolve_value_for_arena(c[1], &arena)?;
            let z_id = if c.len() == 3 {
                Some(resolve_value_for_arena(c[2], &arena)?)
            } else {
                None
            };
            (x_id, y_id, z_id)
        } else {
            let yv = y.ok_or_else(|| {
                anyhow::anyhow!(
                    "`.sample(x, y[, z])` 至少需要提供 x 与 y 坐标（或传入 i.pos 向量）"
                )
            })?;
            let x_id = resolve_value_for_arena(pos_or_x, &arena)?;
            let y_id = resolve_value_for_arena(yv, &arena)?;
            let z_id = match z {
                Some(zv) => Some(resolve_value_for_arena(zv, &arena)?),
                None => None,
            };
            (x_id, y_id, z_id)
        };

        if this.arity > 1 && this.component.is_none() {
            let mut g = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            let mut ids = [0u32; 3];
            for comp in 0..(this.arity as usize).min(3) {
                let slot = g.register_ext_resource(this.to_resource(Some(comp as u8)));
                ids[comp] = g.push_node(SymOp::SampleExt {
                    resource_slot: slot,
                    wx,
                    wy,
                    wz,
                    layer: eff_layer,
                });
            }
            if this.arity == 2 {
                ids[2] = g.push_const(0.0);
            }
            return Ok(heap.alloc(SymVecVal {
                arena: Arc::clone(&arena),
                ids,
                dim: this.arity,
            }));
        }

        let id = {
            let mut g = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            let slot = g.register_ext_resource(this.to_resource(None));
            g.push_node(SymOp::SampleExt {
                resource_slot: slot,
                wx,
                wy,
                wz,
                layer: eff_layer,
            })
        };
        Ok(heap.alloc(SymFieldVal { arena, id }))
    }
}

#[starlark_value(type = "scene_field_ref")]
impl<'v> StarlarkValue<'v> for SymExtFieldVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("scene_field_ref", sym_ext_field_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        if self.arity <= 1 || self.component.is_some() {
            return None;
        }
        let comp = match attribute {
            "x" => 0,
            "y" => 1,
            "z" if self.arity >= 3 => 2,
            _ => return None,
        };
        let mut sub = self.clone();
        sub.arity = 1;
        sub.component = Some(comp);
        Some(heap.alloc(sub))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        if self.arity <= 1 || self.component.is_some() {
            return false;
        }
        matches!(attribute, "x" | "y") || (self.arity >= 3 && attribute == "z")
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        if let Some((arena, _, _)) = active_trace_arena() {
            let lifted = self.lift_read(&arena, heap)?;
            let sf = lifted.downcast_ref::<SymFieldVal>().unwrap();
            let id = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_node(SymOp::Unary(SymUnaryOp::Neg, sf.id));
            return Ok(heap.alloc(SymFieldVal { arena, id }));
        }
        let v = self.snapshot_val.ok_or_else(|| {
            anyhow::anyhow!(
                "字段 `{}.{}` 不支持标量取负",
                self.state_id,
                self.channel_name
            )
        })?;
        Ok(heap.alloc(-v))
    }

    fn add(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(other, SymBinaryOp::Add, false, heap)
    }
    fn radd(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Add, true, heap)
    }
    fn sub(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.bin_op(other, SymBinaryOp::Sub, false, heap)
            .unwrap_or_else(|| {
                Err(anyhow::anyhow!("字段减法不支持操作数 {}", other.get_type()).into())
            })
    }
    fn rsub(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Sub, true, heap)
    }
    fn mul(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(other, SymBinaryOp::Mul, false, heap)
    }
    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Mul, true, heap)
    }
    fn div(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        self.bin_op(other, SymBinaryOp::Div, false, heap)
            .unwrap_or_else(|| {
                Err(anyhow::anyhow!("字段除法不支持操作数 {}", other.get_type()).into())
            })
    }
    fn plus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        if let Some((arena, _, _)) = active_trace_arena() {
            return self.lift_read(&arena, heap).map_err(Into::into);
        }
        let v = self.snapshot_val.ok_or_else(|| {
            anyhow::anyhow!(
                "字段 `{}.{}` 不支持标量正号",
                self.state_id,
                self.channel_name
            )
        })?;
        Ok(heap.alloc(v))
    }

    fn rdiv(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        self.bin_op(lhs, SymBinaryOp::Div, true, heap)
    }

    fn compare(&self, other: Value<'v>) -> starlark::Result<Ordering> {
        let a = self.snapshot_val.ok_or_else(|| {
            anyhow::anyhow!(
                "字段 `{}.{}` 不支持大小比较",
                self.state_id,
                self.channel_name
            )
        })?;
        let b = unpack_numeric_or_input(other).ok_or_else(|| {
            anyhow::anyhow!(
                "字段 `{}.{}` 不能与 {} 比较",
                self.state_id,
                self.channel_name,
                other.get_type()
            )
        })?;
        a.partial_cmp(&b)
            .ok_or_else(|| anyhow::anyhow!("NaN 无法比较").into())
    }
}

// =============================================================================
// 4. 统一解包与句柄提升辅助（供 sym_field / sym_particle / sym_graph 共享）
// =============================================================================

pub fn unpack_numeric_or_input(val: Value<'_>) -> Option<f64> {
    if let Some(n) = unpack_sym_scalar(val) {
        return Some(n);
    }
    if let Some(inp) = val.downcast_ref::<SymInputVal>() {
        return inp.numeric_init;
    }
    if let Some(ef) = val.downcast_ref::<SymExtFieldVal>() {
        return ef.snapshot_val;
    }
    if let Some(f) = val.downcast_ref::<StarlarkFloat>() {
        return Some(f.0);
    }
    None
}

/// 将 `SymInputVal` / `SymExtFieldVal` 提升到目标 `SymArena` 并返回节点 ID（非句柄返回 `None`）。
pub fn resolve_handle_to_sym_id(
    val: Value<'_>,
    arena: &Arc<Mutex<SymArena>>,
) -> Option<Result<u32>> {
    if let Some(inp) = val.downcast_ref::<SymInputVal>() {
        let res = (|| -> Result<u32> {
            let Some(v) = inp.numeric_init else {
                bail!(
                    "非数值输入 `{}` ({}) 不能进入数值物理规则表达式",
                    inp.input_id,
                    inp.display_val
                );
            };
            if let Some((_, ref expected_scene, _)) = active_trace_arena() {
                check_same_scene(
                    &inp.scene_id,
                    expected_scene,
                    &format!("sc.input `{}`", inp.input_id),
                )?;
            }
            Ok(arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
                .push_param(&inp.input_id, v))
        })();
        return Some(res);
    }
    if let Some(ef) = val.downcast_ref::<SymExtFieldVal>() {
        let res = (|| -> Result<u32> {
            if ef.arity > 1 && ef.component.is_none() {
                bail!(
                    "矢量字段 `{}.{}` 不能直接作为标量使用，请访问 `.x`/`.y`/`.z` 或调用 `.sample(...)`",
                    ef.state_id,
                    ef.channel_name
                );
            }
            let layer = if let Some((_, ref expected_scene, l)) = active_trace_arena() {
                check_same_scene(
                    &ef.scene_id,
                    expected_scene,
                    &format!("状态字段 `{}.{}`", ef.state_id, ef.channel_name),
                )?;
                l
            } else {
                0
            };
            let mut g = arena
                .lock()
                .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?;
            let slot = g.register_ext_resource(ef.to_resource(None));
            Ok(g.push_node(SymOp::ReadExt {
                resource_slot: slot,
                layer,
            }))
        })();
        return Some(res);
    }
    None
}

fn resolve_value_for_arena(val: Value<'_>, arena: &Arc<Mutex<SymArena>>) -> Result<u32> {
    if let Some(sf) = val.downcast_ref::<SymFieldVal>() {
        if !Arc::ptr_eq(&sf.arena, arena) {
            bail!("SymField 跨 arena 混用不支持");
        }
        return Ok(sf.id);
    }
    if let Some(res) = resolve_handle_to_sym_id(val, arena) {
        return res;
    }
    if let Some(num) = unpack_sym_scalar(val) {
        return Ok(arena
            .lock()
            .map_err(|_| anyhow::anyhow!("SymArena 锁损坏"))?
            .push_const(num));
    }
    bail!("符号表达式不支持的操作数类型: {}", val.get_type())
}
