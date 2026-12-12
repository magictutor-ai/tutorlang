pub mod np;
mod np_fft;
mod np_linalg;
pub mod stream;
pub mod sym_field;
pub mod sym_graph;
pub mod sym_handles;
pub mod sym_particle;
pub mod sym_rule_cpu;

pub use np::NdArrayVal;
pub use starlark;
pub use starlark_syntax;
pub use stream::{BlockSplitter, SourceBlock};
pub use sym_field::{
    CompiledSymRule, CompiledWgslRule, EdgeMode, GraphDir, GraphReduceOp, PartNbProp, PartProp,
    PartReduceOp, RuleIntegrator, SymArena, SymBinaryOp, SymCmpOp, SymExtResource, SymFieldVal,
    SymNeighborOp, SymOp, SymParamBinding, SymRuleMode, SymUnaryOp, compile_expr_str_to_sym_rule,
    compile_sym_field_to_wgsl, compile_sym_rule_to_wgsl, trace_field_init_map,
    trace_plan_field_init_fn, trace_plan_sym_rule, trace_sym_expr, trace_sym_rule,
    trace_sym_scalar_obs,
};
pub use sym_graph::{
    GraphCsr, GraphStepCtx, compile_sym_graph_to_wgsl, step_sym_graph_f32, trace_graph_rule,
    trace_plan_graph_rule,
};
pub use sym_handles::{
    ActiveTraceGuard, SymExtFieldVal, SymInputVal, SymVecVal, active_trace_arena,
    is_tracing_sandbox, resolve_handle_to_sym_id, sym_cross, unpack_numeric_or_input,
};
pub use sym_particle::{
    ParticleCpuState, ParticleSpeciesMeta, ParticleStepCtx, compile_sym_particle_to_wgsl,
    step_sym_particle_f64, step_sym_particle_f64_ext, trace_particle_rule,
    trace_plan_particle_force, trace_plan_particle_rule,
};
pub use sym_rule_cpu::{
    FieldGridCtx, NoExtProvider, SymExtProvider, eval_sym_field_rates_f32_ext,
    eval_sym_init_field_f32, eval_sym_scalar_f64, eval_sym_scalar_f64_ext, eval_sym_system_f64,
    eval_sym_system_f64_ext, step_sym_field_f32, step_sym_system_f64,
};

use starlark::environment::{FrozenModule, Globals, GlobalsBuilder, LibraryExtension, Module};
use starlark::eval::{Arguments, Evaluator};
use starlark::starlark_module;
use starlark::syntax::{AstModule, Dialect, DialectTypes};
use starlark::values::dict::{AllocDict, DictRef};
use starlark::values::float::UnpackFloat;
use starlark::values::{Heap, OwnedFrozenValue, Value};

/// 构建 TutorLang 方言：完整 Starlark 表达式与闭包能力 + 顶层语句 + `f-string`，禁用 `load`。
pub fn tutor_dialect() -> Dialect {
    Dialect {
        enable_def: true,
        enable_lambda: true,
        enable_load: false,
        enable_keyword_only_arguments: true,
        enable_positional_only_arguments: true,
        enable_types: DialectTypes::Disable,
        enable_load_reexport: false,
        enable_top_level_stmt: true,
        enable_f_strings: true,
        _non_exhaustive: (),
    }
}

fn unpack_f64_math(x: Value<'_>, name: &str) -> anyhow::Result<f64> {
    sym_handles::unpack_numeric_or_input(x)
        .ok_or_else(|| anyhow::anyhow!("{name} 期望数字或符号表达式，收到 {}", x.get_type()))
}

#[starlark_module]
fn register_math_globals(builder: &mut GlobalsBuilder) {
    const pi: f64 = std::f64::consts::PI;
    const e: f64 = std::f64::consts::E;

    fn sin<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Sin, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "sin")?;
        Ok(heap.alloc(v.sin()))
    }

    fn cos<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Cos, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "cos")?;
        Ok(heap.alloc(v.cos()))
    }

    fn tan<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Tan, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "tan")?;
        Ok(heap.alloc(v.tan()))
    }

    fn asin<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Asin, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "asin")?;
        Ok(heap.alloc(v.asin()))
    }

    fn acos<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Acos, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "acos")?;
        Ok(heap.alloc(v.acos()))
    }

    fn atan<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Atan, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "atan")?;
        Ok(heap.alloc(v.atan()))
    }

    fn atan2<'v>(y: Value<'v>, x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_binary(y, x, SymBinaryOp::Atan2, heap) {
            return res;
        }
        let yv = unpack_f64_math(y, "atan2")?;
        let xv = unpack_f64_math(x, "atan2")?;
        Ok(heap.alloc(yv.atan2(xv)))
    }

    fn sqrt<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Sqrt, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "sqrt")?;
        Ok(heap.alloc(v.sqrt()))
    }

    fn exp<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Exp, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "exp")?;
        Ok(heap.alloc(v.exp()))
    }

    fn ln<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Ln, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "ln")?;
        Ok(heap.alloc(v.ln()))
    }

    fn log<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Ln, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "log")?;
        Ok(heap.alloc(v.ln()))
    }

    fn log10<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Log10, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "log10")?;
        Ok(heap.alloc(v.log10()))
    }

    fn pow<'v>(x: Value<'v>, y: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_power(x, y, heap) {
            return res;
        }
        let xv = unpack_f64_math(x, "pow")?;
        let yv = unpack_f64_math(y, "pow")?;
        Ok(heap.alloc(xv.powf(yv)))
    }

    fn hypot<'v>(x: Value<'v>, y: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_binary(x, y, SymBinaryOp::Hypot, heap) {
            return res;
        }
        let xv = unpack_f64_math(x, "hypot")?;
        let yv = unpack_f64_math(y, "hypot")?;
        Ok(heap.alloc(xv.hypot(yv)))
    }

    fn abs<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Abs, heap) {
            return res;
        }
        if let Some(i) = x.unpack_i32() {
            return Ok(heap.alloc(i.abs()));
        }
        let v = unpack_f64_math(x, "abs")?;
        Ok(heap.alloc(v.abs()))
    }

    fn sign<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Sign, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "sign")?;
        Ok(heap.alloc(if v.is_nan() {
            f64::NAN
        } else if v > 0.0 {
            1.0
        } else if v < 0.0 {
            -1.0
        } else {
            0.0
        }))
    }

    fn clamp<'v>(
        x: Value<'v>,
        lo: Value<'v>,
        hi: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_clip(x, lo, hi, heap) {
            return res;
        }
        let xv = unpack_f64_math(x, "clamp")?;
        let lov = unpack_f64_math(lo, "clamp")?;
        let hiv = unpack_f64_math(hi, "clamp")?;
        Ok(heap.alloc(xv.clamp(lov, hiv)))
    }

    fn lerp(a: UnpackFloat, b: UnpackFloat, t: UnpackFloat) -> anyhow::Result<f64> {
        Ok(a.0 + (b.0 - a.0) * t.0)
    }

    fn smoothstep(edge0: UnpackFloat, edge1: UnpackFloat, x: UnpackFloat) -> anyhow::Result<f64> {
        let span = edge1.0 - edge0.0;
        let t = if span.abs() < 1e-12 {
            if x.0 < edge0.0 { 0.0 } else { 1.0 }
        } else {
            ((x.0 - edge0.0) / span).clamp(0.0, 1.0)
        };
        Ok(t * t * (3.0 - 2.0 * t))
    }

    fn floor<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Floor, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "floor")?;
        Ok(heap.alloc(v.floor() as i64))
    }

    fn ceil<'v>(x: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        if let Some(res) = sym_field::try_sym_unary(x, SymUnaryOp::Ceil, heap) {
            return res;
        }
        let v = unpack_f64_math(x, "ceil")?;
        Ok(heap.alloc(v.ceil() as i64))
    }

    fn round<'v>(x: Value<'v>, ndigits: Option<i32>) -> anyhow::Result<f64> {
        let v = unpack_f64_math(x, "round")?;
        let factor = match ndigits {
            Some(n) => 10_f64.powi(n.clamp(-12, 12)),
            None => 1.0,
        };
        Ok((v * factor).round() / factor)
    }

    /// 3D 矢量叉积：`cross(a, b)`（支持 `SymVecVal` 与 2D/3D 数值元组，供洛伦兹力等规则使用）。
    fn cross<'v>(a: Value<'v>, b: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        sym_handles::sym_cross(a, b, heap)
    }

    /// 不可变字典浅合并辅助：`patch(s, layout="a2_b2")` 或 `patch(s, {"layout": "a2_b2"})`。
    fn patch<'v>(args: &Arguments<'v, '_>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let mut pos = args.positions(heap).map_err(|e| anyhow::anyhow!("{e}"))?;
        let base_val = pos
            .next()
            .ok_or_else(|| anyhow::anyhow!("patch(base, ...) 至少需要传入 1 个基础字典"))?;
        let base_dict = DictRef::from_value(base_val)
            .ok_or_else(|| anyhow::anyhow!("patch 第 1 个参数必须是字典"))?;
        let mut entries: Vec<(Value<'v>, Value<'v>)> = base_dict.iter().collect();

        for extra_val in pos {
            let extra_dict = DictRef::from_value(extra_val)
                .ok_or_else(|| anyhow::anyhow!("patch 额外位置参数必须是字典"))?;
            for (k, v) in extra_dict.iter() {
                if let Some(slot) = entries.iter_mut().find(|(ek, _)| *ek == k) {
                    slot.1 = v;
                } else {
                    entries.push((k, v));
                }
            }
        }
        for (k, v) in args.names_map().map_err(|e| anyhow::anyhow!("{e}"))? {
            let k_val = k.to_value();
            if let Some(slot) = entries.iter_mut().find(|(ek, _)| *ek == k_val) {
                slot.1 = v;
            } else {
                entries.push((k_val, v));
            }
        }
        Ok(heap.alloc(AllocDict(entries)))
    }
}

/// 跨帧持久化的冻结 Starlark 函数闭包句柄（供 V2 D2 引擎以零 FFI 开销推测调用 `render(v, s)`）。
#[derive(Clone, Debug)]
pub struct FrozenRenderHandle {
    func: OwnedFrozenValue,
}

impl FrozenRenderHandle {
    pub fn new(func: OwnedFrozenValue) -> Self {
        Self { func }
    }

    pub fn value(&self) -> &OwnedFrozenValue {
        &self.func
    }

    /// 在独立临时 `Module` 中调用冻结闭包（带 tick 上限与调用栈保护）。
    pub fn invoke<R, F>(&self, max_ticks: u64, call: F) -> anyhow::Result<R>
    where
        F: for<'v> FnOnce(Value<'v>, &mut Evaluator<'v, '_, '_>) -> anyhow::Result<R>,
    {
        Module::with_temp_heap(|module| {
            let func_val = module.heap().access_owned_frozen_value(&self.func);
            let mut eval = Evaluator::new(&module);
            let _ = eval.set_max_tick_count(max_ticks);
            call(func_val, &mut eval)
        })
    }
}

/// 返回预置标准 Starlark 扩展与零导入数学超集的 `GlobalsBuilder`，供领域层追加自定义 builtins。
pub fn base_globals_builder() -> GlobalsBuilder {
    GlobalsBuilder::extended_by(&[
        LibraryExtension::StructType,
        LibraryExtension::RecordType,
        LibraryExtension::EnumType,
        LibraryExtension::NamespaceType,
        LibraryExtension::Map,
        LibraryExtension::Filter,
        LibraryExtension::Partial,
        LibraryExtension::Print,
        LibraryExtension::Pprint,
        LibraryExtension::Pstr,
        LibraryExtension::Prepr,
        LibraryExtension::Json,
    ])
    .with(register_math_globals)
    .with(np::register_np_globals)
}

/// 构建纯语言内核的默认全局符号表。
pub fn base_globals() -> Globals {
    base_globals_builder().build()
}

/// 流式跨块求值辅助：将历史冻结符号重载入当前 `Module` 并执行新块。
pub fn eval_chunk_with_history(
    history: &mut Vec<FrozenModule>,
    globals: &Globals,
    filename: &str,
    code: &str,
) -> starlark::Result<Option<String>> {
    Module::with_temp_heap(|module| {
        load_frozen_history(&module, history);
        let ast = AstModule::parse(filename, code.to_owned(), &tutor_dialect())?;
        let val: Value<'_> = {
            let mut eval = Evaluator::new(&module);
            eval.eval_module(ast, globals)?
        };
        let out = val.unpack_str().map(str::to_owned);
        let frozen = module.freeze()?;
        history.push(frozen);
        Ok(out)
    })
}

/// 将先前冻结的符号表导入当前活跃 `Module`（仅保留后续块最后定义的同名绑定）。
pub fn load_frozen_history<'v>(module: &Module<'v>, history: &[FrozenModule]) {
    for prev in history {
        for name in prev.names() {
            if let Ok((val, _vis)) = prev.get_any_visibility(name.as_str()) {
                let v = module.heap().access_owned_frozen_value(&val);
                module.set(name.as_str(), v);
            }
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
