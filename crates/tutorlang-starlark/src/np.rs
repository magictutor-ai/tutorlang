use std::fmt;

use allocative::Allocative;
use anyhow::{Result, bail};
use ndarray::{ArrayD, Axis, IxDyn};
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder, MethodsStatic};
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::float::StarlarkFloat;
use starlark::values::list::{AllocList, ListRef};
use starlark::values::none::NoneOr;
use starlark::values::tuple::{AllocTuple, TupleRef, UnpackTuple};
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};

use crate::np_fft::{fft_fftfreq, fft_irfft, fft_rfft, fft_rfftfreq};
use crate::np_linalg::{
    linalg_cholesky, linalg_det, linalg_eigh, linalg_eigvalsh, linalg_inv, linalg_norm,
    linalg_pinv, linalg_qr, linalg_solve, linalg_svd, np_cross, np_diagonal, np_dot, np_matmul,
    np_outer, np_polyfit, np_trace,
};

/// 强类型 N 维浮点数组（对齐 NumPy `ndarray`，底层由 `ndarray::ArrayD<f64>` 承载）。
#[derive(Clone, Debug, PartialEq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct NdArrayVal {
    #[allocative(skip)]
    pub data: ArrayD<f64>,
}

impl NdArrayVal {
    /// 从给定维度形状与扁平数据构造 `NdArrayVal`（供上游 DSL 广播采样无需直连 `ndarray`）。
    pub fn from_shape_vec(shape: &[usize], vals: Vec<f64>) -> anyhow::Result<Self> {
        Ok(Self {
            data: ArrayD::from_shape_vec(IxDyn(shape), vals)?,
        })
    }
}

starlark_simple_value!(NdArrayVal);

impl fmt::Display for NdArrayVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "array(shape={:?})", self.data.shape())
    }
}

/// 递归提取 Starlark 标量 / 列表 / 元组 / `NdArrayVal` 为 `ArrayD<f64>`。
pub fn value_to_array(val: Value<'_>) -> Result<ArrayD<f64>> {
    if let Some(arr) = val.downcast_ref::<NdArrayVal>() {
        return Ok(arr.data.clone());
    }
    if let Some(f) = unpack_scalar_opt(val) {
        return Ok(ArrayD::from_elem(IxDyn(&[]), f));
    }
    let items: Vec<Value<'_>> = if let Some(list) = ListRef::from_value(val) {
        list.iter().collect()
    } else if let Some(tup) = TupleRef::from_value(val) {
        tup.iter().collect()
    } else {
        bail!("期望数字、列表、元组或 ndarray，收到 {}", val.get_type());
    };
    if items.is_empty() {
        return Ok(ArrayD::zeros(IxDyn(&[0])));
    }
    let subs: Vec<ArrayD<f64>> = items
        .into_iter()
        .map(value_to_array)
        .collect::<Result<_>>()?;
    let sub_shape = subs[0].shape().to_vec();
    for (idx, s) in subs.iter().enumerate().skip(1) {
        if s.shape() != sub_shape.as_slice() {
            bail!(
                "不规则嵌套数组：第 0 项形状 {:?}，第 {idx} 项形状 {:?}",
                sub_shape,
                s.shape()
            );
        }
    }
    let mut full_shape = Vec::with_capacity(1 + sub_shape.len());
    full_shape.push(subs.len());
    full_shape.extend_from_slice(&sub_shape);
    let mut flat = Vec::with_capacity(subs.len() * subs[0].len());
    for s in subs {
        flat.extend(s.iter().copied());
    }
    Ok(ArrayD::from_shape_vec(IxDyn(&full_shape), flat)?)
}

fn unpack_scalar_opt(val: Value<'_>) -> Option<f64> {
    if let Some(i) = val.unpack_i32() {
        Some(f64::from(i))
    } else if let Some(f) = val.downcast_ref::<StarlarkFloat>() {
        Some(f.0)
    } else if let Some(n) = crate::unpack_numeric_or_input(val) {
        Some(n)
    } else {
        val.unpack_bool().map(|b| if b { 1.0 } else { 0.0 })
    }
}

fn unpack_scalar(val: Value<'_>, name: &str) -> Result<f64> {
    unpack_scalar_opt(val)
        .ok_or_else(|| anyhow::anyhow!("{name} 必须是数字，收到 {}", val.get_type()))
}

fn unpack_shape_arg(val: Value<'_>) -> Result<Vec<usize>> {
    if let Some(i) = val.unpack_i32() {
        if i < 0 {
            bail!("shape 维度不能为负: {i}");
        }
        return Ok(vec![i as usize]);
    }
    let iter: Vec<Value<'_>> = if let Some(t) = TupleRef::from_value(val) {
        t.iter().collect()
    } else if let Some(l) = ListRef::from_value(val) {
        l.iter().collect()
    } else {
        bail!("shape 必须是整数或整数元组/列表，收到 {}", val.get_type());
    };
    let mut dims = Vec::with_capacity(iter.len());
    for v in iter {
        let d = v
            .unpack_i32()
            .ok_or_else(|| anyhow::anyhow!("shape 元素必须是整数"))?;
        if d < 0 {
            bail!("shape 维度不能为负: {d}");
        }
        dims.push(d as usize);
    }
    Ok(dims)
}

fn unpack_reshape_arg(val: Value<'_>, total: usize) -> Result<Vec<usize>> {
    let raw: Vec<i32> = if let Some(i) = val.unpack_i32() {
        vec![i]
    } else if let Some(t) = TupleRef::from_value(val) {
        t.iter()
            .map(|v| {
                v.unpack_i32()
                    .ok_or_else(|| anyhow::anyhow!("reshape 维度必须是整数"))
            })
            .collect::<Result<_>>()?
    } else if let Some(l) = ListRef::from_value(val) {
        l.iter()
            .map(|v| {
                v.unpack_i32()
                    .ok_or_else(|| anyhow::anyhow!("reshape 维度必须是整数"))
            })
            .collect::<Result<_>>()?
    } else {
        bail!("reshape 形状必须是整数或元组/列表");
    };
    let mut neg_idx: Option<usize> = None;
    let mut known_prod: usize = 1;
    let mut dims = Vec::with_capacity(raw.len());
    for (idx, d) in raw.into_iter().enumerate() {
        if d == -1 {
            if neg_idx.is_some() {
                bail!("reshape 最多只能包含一个 -1");
            }
            neg_idx = Some(idx);
            dims.push(0);
        } else if d < -1 {
            bail!("reshape 非法维度: {d}");
        } else {
            let du = d as usize;
            known_prod = known_prod.saturating_mul(du);
            dims.push(du);
        }
    }
    if let Some(ni) = neg_idx {
        if known_prod == 0 || !total.is_multiple_of(known_prod) {
            bail!("无法将长度为 {total} 的数组 reshape 为包含 -1 的目标形状");
        }
        dims[ni] = total / known_prod;
    } else if known_prod != total {
        bail!("无法将长度为 {total} 的数组 reshape 为 {:?}", dims);
    }
    Ok(dims)
}

/// NumPy 风格双数组广播（返回共同广播形状并计算逐元素二元运算）。
fn broadcast_shape(sa: &[usize], sb: &[usize]) -> Result<Vec<usize>> {
    let ndim = sa.len().max(sb.len());
    let mut out = vec![1usize; ndim];
    for i in 0..ndim {
        let da = if i < sa.len() {
            sa[sa.len() - 1 - i]
        } else {
            1
        };
        let db = if i < sb.len() {
            sb[sb.len() - 1 - i]
        } else {
            1
        };
        if da == db {
            out[ndim - 1 - i] = da;
        } else if da == 1 {
            out[ndim - 1 - i] = db;
        } else if db == 1 {
            out[ndim - 1 - i] = da;
        } else {
            bail!("数组形状无法广播: {:?} vs {:?}", sa, sb);
        }
    }
    Ok(out)
}

fn broadcast_binary(
    a: &ArrayD<f64>,
    b: &ArrayD<f64>,
    f: impl Fn(f64, f64) -> f64,
) -> Result<ArrayD<f64>> {
    let target = broadcast_shape(a.shape(), b.shape())?;
    let av = a
        .broadcast(IxDyn(&target))
        .ok_or_else(|| anyhow::anyhow!("无法广播 {:?} 至 {:?}", a.shape(), target))?;
    let bv = b
        .broadcast(IxDyn(&target))
        .ok_or_else(|| anyhow::anyhow!("无法广播 {:?} 至 {:?}", b.shape(), target))?;
    let mut out = ArrayD::zeros(IxDyn(&target));
    ndarray::Zip::from(&mut out)
        .and(&av)
        .and(&bv)
        .for_each(|o, &x, &y| *o = f(x, y));
    Ok(out)
}

fn array_to_starlark_list<'v>(arr: &ArrayD<f64>, heap: Heap<'v>) -> Value<'v> {
    if arr.ndim() == 0 {
        return heap.alloc(arr[IxDyn(&[])]);
    }
    if arr.ndim() == 1 {
        let vals: Vec<Value<'v>> = arr.iter().map(|&v| heap.alloc(v)).collect();
        return heap.alloc(AllocList(vals));
    }
    let sub: Vec<Value<'v>> = arr
        .outer_iter()
        .map(|view| array_to_starlark_list(&view.to_owned().into_dyn(), heap))
        .collect();
    heap.alloc(AllocList(sub))
}

fn normalize_axis(axis: i32, ndim: usize) -> Result<usize> {
    let nd = ndim as i32;
    let norm = if axis < 0 { axis + nd } else { axis };
    if norm < 0 || norm >= nd {
        bail!("axis {axis} 超出 {ndim}D 数组边界");
    }
    Ok(norm as usize)
}

fn alloc_array_or_scalar<'v>(arr: ArrayD<f64>, was_scalar: bool, heap: Heap<'v>) -> Value<'v> {
    if was_scalar && arr.ndim() == 0 {
        heap.alloc(arr[IxDyn(&[])])
    } else {
        heap.alloc(NdArrayVal { data: arr })
    }
}

fn apply_unary<'v>(val: Value<'v>, f: impl Fn(f64) -> f64, heap: Heap<'v>) -> Result<Value<'v>> {
    if let Some(s) = unpack_scalar_opt(val) {
        return Ok(heap.alloc(f(s)));
    }
    let arr = value_to_array(val)?;
    Ok(heap.alloc(NdArrayVal { data: arr.mapv(f) }))
}

fn apply_binary<'v>(
    a: Value<'v>,
    b: Value<'v>,
    f: impl Fn(f64, f64) -> f64,
    heap: Heap<'v>,
) -> Result<Value<'v>> {
    if let (Some(sa), Some(sb)) = (unpack_scalar_opt(a), unpack_scalar_opt(b)) {
        return Ok(heap.alloc(f(sa, sb)));
    }
    let aa = value_to_array(a)?;
    let bb = value_to_array(b)?;
    let out = broadcast_binary(&aa, &bb, f)?;
    Ok(heap.alloc(NdArrayVal { data: out }))
}

fn reduce_array<'v>(
    val: Value<'v>,
    axis: Option<i32>,
    reduce_slice: impl Fn(&[f64]) -> Result<f64>,
    heap: Heap<'v>,
) -> Result<Value<'v>> {
    let arr = value_to_array(val)?;
    match axis {
        None => {
            let flat: Vec<f64> = arr.iter().copied().collect();
            Ok(heap.alloc(reduce_slice(&flat)?))
        }
        Some(ax) => {
            let ax_u = normalize_axis(ax, arr.ndim())?;
            let mut out_shape: Vec<usize> = arr.shape().to_vec();
            out_shape.remove(ax_u);
            let mut results = Vec::new();
            for lane in arr.lanes(Axis(ax_u)) {
                let slice: Vec<f64> = lane.iter().copied().collect();
                results.push(reduce_slice(&slice)?);
            }
            let out = ArrayD::from_shape_vec(IxDyn(&out_shape), results)?;
            Ok(alloc_array_or_scalar(out, false, heap))
        }
    }
}

#[starlark_module]
fn ndarray_methods(methods: &mut MethodsBuilder) {
    fn tolist<'v>(this: &NdArrayVal, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        Ok(array_to_starlark_list(&this.data, heap))
    }

    fn copy(this: &NdArrayVal) -> anyhow::Result<NdArrayVal> {
        Ok(this.clone())
    }

    fn flatten(this: &NdArrayVal) -> anyhow::Result<NdArrayVal> {
        let flat: Vec<f64> = this.data.iter().copied().collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&[flat.len()]), flat)?,
        })
    }

    fn reshape<'v>(this: &NdArrayVal, shape: Value<'v>) -> anyhow::Result<NdArrayVal> {
        let dims = unpack_reshape_arg(shape, this.data.len())?;
        let flat: Vec<f64> = this.data.iter().copied().collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&dims), flat)?,
        })
    }

    fn sum<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(this, axis, |s| Ok(s.iter().sum()), heap)
    }

    fn mean<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(
            this,
            axis,
            |s| {
                if s.is_empty() {
                    Ok(f64::NAN)
                } else {
                    Ok(s.iter().sum::<f64>() / s.len() as f64)
                }
            },
            heap,
        )
    }

    fn std<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(
            this,
            axis,
            |s| {
                if s.is_empty() {
                    return Ok(f64::NAN);
                }
                let m = s.iter().sum::<f64>() / s.len() as f64;
                let v = s.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / s.len() as f64;
                Ok(v.sqrt())
            },
            heap,
        )
    }

    fn var<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(
            this,
            axis,
            |s| {
                if s.is_empty() {
                    return Ok(f64::NAN);
                }
                let m = s.iter().sum::<f64>() / s.len() as f64;
                Ok(s.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / s.len() as f64)
            },
            heap,
        )
    }

    fn min<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(
            this,
            axis,
            |s| {
                if s.is_empty() {
                    bail!("min: 空数组无最小值");
                }
                Ok(s.iter().copied().fold(f64::INFINITY, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                }))
            },
            heap,
        )
    }

    fn max<'v>(this: Value<'v>, axis: Option<i32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        reduce_array(
            this,
            axis,
            |s| {
                if s.is_empty() {
                    bail!("max: 空数组无最大值");
                }
                Ok(s.iter().copied().fold(f64::NEG_INFINITY, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                }))
            },
            heap,
        )
    }
}

#[starlark_value(type = "ndarray")]
impl<'v> StarlarkValue<'v> for NdArrayVal {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("ndarray", ndarray_methods);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "shape" => {
                let dims: Vec<Value<'v>> = self
                    .data
                    .shape()
                    .iter()
                    .map(|&d| heap.alloc(d as i32))
                    .collect();
                Some(heap.alloc(AllocTuple(dims)))
            }
            "ndim" => Some(heap.alloc(self.data.ndim() as i32)),
            "size" => Some(heap.alloc(self.data.len() as i32)),
            "T" => Some(heap.alloc(NdArrayVal {
                data: self.data.t().to_owned(),
            })),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["shape".into(), "ndim".into(), "size".into(), "T".into()]
    }

    fn length(&self) -> starlark::Result<i32> {
        if self.data.ndim() == 0 {
            return Err(anyhow::anyhow!("len() 不可用于 0D 数组").into());
        }
        Ok(self.data.shape()[0] as i32)
    }

    fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        if self.data.ndim() == 0 {
            return Err(anyhow::anyhow!("0D 数组不可索引").into());
        }
        if let Some(i) = index.unpack_i32() {
            let n = self.data.shape()[0] as i32;
            let idx = if i < 0 { i + n } else { i };
            if idx < 0 || idx >= n {
                return Err(anyhow::anyhow!("索引 {i} 超出长度 {n}").into());
            }
            let sub = self.data.index_axis(Axis(0), idx as usize).to_owned();
            return Ok(alloc_array_or_scalar(sub, true, heap));
        }
        if let Some(sl) = index.downcast_ref::<SliceVal>() {
            let idxs = resolve_slice_indices(self.data.shape()[0], sl.start, sl.stop, sl.step)?;
            let out = slice_along_axis(&self.data, 0, &idxs)?;
            return Ok(heap.alloc(NdArrayVal { data: out }));
        }
        if let Some(mask) = index.downcast_ref::<NdArrayVal>() {
            if mask.data.shape() != self.data.shape() {
                return Err(anyhow::anyhow!(
                    "布尔掩码形状 {:?} 与数组形状 {:?} 不匹配",
                    mask.data.shape(),
                    self.data.shape()
                )
                .into());
            }
            let picked: Vec<f64> = self
                .data
                .iter()
                .zip(mask.data.iter())
                .filter_map(|(&v, &m)| if m != 0.0 { Some(v) } else { None })
                .collect();
            let out = ArrayD::from_shape_vec(IxDyn(&[picked.len()]), picked)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            return Ok(heap.alloc(NdArrayVal { data: out }));
        }
        if let Some(tup) = TupleRef::from_value(index) {
            if tup.len() > self.data.ndim() {
                return Err(anyhow::anyhow!("索引维数超出数组维数").into());
            }
            let mut cur = self.data.clone();
            let mut axis = 0usize;
            for item in tup.iter() {
                if let Some(raw_i) = item.unpack_i32() {
                    let n = cur.shape()[axis] as i32;
                    let norm = if raw_i < 0 { raw_i + n } else { raw_i };
                    if norm < 0 || norm >= n {
                        return Err(anyhow::anyhow!("索引 {raw_i} 超出长度 {n}").into());
                    }
                    cur = cur.index_axis(Axis(axis), norm as usize).to_owned();
                } else if let Some(sl) = item.downcast_ref::<SliceVal>() {
                    let idxs =
                        resolve_slice_indices(cur.shape()[axis], sl.start, sl.stop, sl.step)?;
                    cur = slice_along_axis(&cur, axis, &idxs)?;
                    axis += 1;
                } else {
                    return Err(anyhow::anyhow!("多维索引元素必须是整数或切片").into());
                }
            }
            return Ok(alloc_array_or_scalar(cur, true, heap));
        }
        Err(anyhow::anyhow!("ndarray 索引必须是整数、切片、布尔掩码或元组").into())
    }

    fn slice(
        &self,
        start: Option<Value<'v>>,
        stop: Option<Value<'v>>,
        stride: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> starlark::Result<Value<'v>> {
        if self.data.ndim() == 0 {
            return Err(anyhow::anyhow!("0D 数组不可切片").into());
        }
        let s = unpack_opt_i32(start, "start")?;
        let e = unpack_opt_i32(stop, "stop")?;
        let st = unpack_opt_i32(stride, "step")?;
        let idxs = resolve_slice_indices(self.data.shape()[0], s, e, st)?;
        let out = slice_along_axis(&self.data, 0, &idxs)?;
        Ok(heap.alloc(NdArrayVal { data: out }))
    }

    fn iterate_collect(&self, heap: Heap<'v>) -> starlark::Result<Vec<Value<'v>>> {
        if self.data.ndim() == 0 {
            return Err(anyhow::anyhow!("0D 数组不可迭代").into());
        }
        Ok(self
            .data
            .outer_iter()
            .map(|v| alloc_array_or_scalar(v.to_owned().into_dyn(), true, heap))
            .collect())
    }

    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        if let Some(o) = other.downcast_ref::<NdArrayVal>() {
            Ok(self.data == o.data)
        } else {
            Ok(false)
        }
    }

    fn plus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        Ok(heap.alloc(self.clone()))
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        Ok(heap.alloc(NdArrayVal {
            data: self.data.mapv(|x| -x),
        }))
    }

    fn add(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(other)
            .and_then(|b| broadcast_binary(&self.data, &b, |x, y| x + y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn radd(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| x + y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn rsub(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| x - y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn sub(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let b = value_to_array(other)?;
        let data = broadcast_binary(&self.data, &b, |x, y| x - y)?;
        Ok(heap.alloc(NdArrayVal { data }))
    }

    fn mul(&self, other: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(other)
            .and_then(|b| broadcast_binary(&self.data, &b, |x, y| x * y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| x * y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn rdiv(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| x / y))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn div(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let b = value_to_array(other)?;
        let data = broadcast_binary(&self.data, &b, |x, y| x / y)?;
        Ok(heap.alloc(NdArrayVal { data }))
    }

    fn power(&self, rhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let scalar_exp = rhs
            .unpack_i32()
            .map(f64::from)
            .or_else(|| rhs.downcast_ref::<StarlarkFloat>().map(|f| f.0));
        if let Some(exp) = scalar_exp {
            let data = if exp == 2.0 {
                self.data.mapv(|x| x * x)
            } else if exp == 0.5 {
                self.data.mapv(f64::sqrt)
            } else if exp == 3.0 {
                self.data.mapv(|x| x * x * x)
            } else if exp == 1.0 {
                self.data.clone()
            } else if exp == -1.0 {
                self.data.mapv(|x| 1.0 / x)
            } else {
                self.data.mapv(|x| x.powf(exp))
            };
            return Some(Ok(heap.alloc(NdArrayVal { data })));
        }
        let res = value_to_array(rhs)
            .and_then(|b| broadcast_binary(&self.data, &b, |x, y| x.powf(y)))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn rpower(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| x.powf(y)))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn matmul(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let b = value_to_array(other)?;
        let out = np_matmul(&self.data, &b)?;
        Ok(alloc_array_or_scalar(out, true, heap))
    }

    fn compare_value(
        &self,
        op: i8,
        other: Value<'v>,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(other)
            .and_then(|b| broadcast_binary(&self.data, &b, |x, y| eval_compare_op(op, x, y)))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }

    fn rcompare_value(
        &self,
        op: i8,
        lhs: Value<'v>,
        heap: Heap<'v>,
    ) -> Option<starlark::Result<Value<'v>>> {
        let res = value_to_array(lhs)
            .and_then(|a| broadcast_binary(&a, &self.data, |x, y| eval_compare_op(op, x, y)))
            .map(|data| heap.alloc(NdArrayVal { data }))
            .map_err(Into::into);
        Some(res)
    }
}

/// Python / NumPy 切片对象（供多维切片 `a[:, 1]`、`a[0:3:2, 1:]` 与显式 `slice(...)` 使用）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SliceVal {
    pub start: Option<i32>,
    pub stop: Option<i32>,
    pub step: Option<i32>,
}
starlark_simple_value!(SliceVal);

impl fmt::Display for SliceVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "slice({:?}, {:?}, {:?})",
            self.start, self.stop, self.step
        )
    }
}

#[starlark_value(type = "slice")]
impl<'v> StarlarkValue<'v> for SliceVal {}

fn unpack_opt_i32(val: Option<Value<'_>>, name: &str) -> Result<Option<i32>> {
    match val {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => v
            .unpack_i32()
            .map(Some)
            .ok_or_else(|| anyhow::anyhow!("slice {name} 必须是整数或 None")),
    }
}

/// 按 Python / NumPy 语义将 `(start, stop, step)` 解析为轴上的下标序列。
fn resolve_slice_indices(
    len: usize,
    start: Option<i32>,
    stop: Option<i32>,
    step: Option<i32>,
) -> Result<Vec<usize>> {
    let st = step.unwrap_or(1);
    if st == 0 {
        bail!("切片步长 step 不能为 0");
    }
    let n = len as i32;
    let mut out = Vec::new();
    if st > 0 {
        let mut s = start.unwrap_or(0);
        if s < 0 {
            s += n;
        }
        s = s.clamp(0, n);
        let mut e = stop.unwrap_or(n);
        if e < 0 {
            e += n;
        }
        e = e.clamp(0, n);
        let mut cur = s;
        while cur < e {
            out.push(cur as usize);
            cur += st;
        }
    } else {
        let mut s = start.unwrap_or(n - 1);
        if s < 0 {
            s += n;
        }
        if s >= n {
            s = n - 1;
        }
        let mut e = stop.unwrap_or(-n - 1);
        if stop.is_some() && e < 0 {
            e += n;
        }
        if e < -1 {
            e = -1;
        }
        let mut cur = s;
        while cur > e && cur >= 0 {
            out.push(cur as usize);
            cur += st;
        }
    }
    Ok(out)
}

fn slice_along_axis(arr: &ArrayD<f64>, axis: usize, indices: &[usize]) -> Result<ArrayD<f64>> {
    let mut out_shape = arr.shape().to_vec();
    out_shape[axis] = indices.len();
    if indices.is_empty() || arr.is_empty() {
        return Ok(ArrayD::zeros(IxDyn(&out_shape)));
    }
    let views: Vec<_> = indices
        .iter()
        .map(|&i| arr.index_axis(Axis(axis), i))
        .collect();
    let stacked = ndarray::stack(Axis(axis), &views)?;
    Ok(stacked.into_dyn())
}

fn eval_compare_op(op: i8, x: f64, y: f64) -> f64 {
    let hit = match op {
        0 => x < y,
        1 => x > y,
        2 => x <= y,
        3 => x >= y,
        _ => false,
    };
    if hit { 1.0 } else { 0.0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
struct NpLinalgModule;
starlark_simple_value!(NpLinalgModule);

impl fmt::Display for NpLinalgModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module 'np.linalg'>")
    }
}

#[starlark_value(type = "np_linalg")]
impl<'v> StarlarkValue<'v> for NpLinalgModule {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("np_linalg", register_np_linalg);
        Some(RES.methods())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
struct NpFftModule;
starlark_simple_value!(NpFftModule);

impl fmt::Display for NpFftModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module 'np.fft'>")
    }
}

#[starlark_value(type = "np_fft")]
impl<'v> StarlarkValue<'v> for NpFftModule {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("np_fft", register_np_fft);
        Some(RES.methods())
    }
}

#[starlark_module]
fn register_np_fft(methods: &mut MethodsBuilder) {
    fn rfft<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        let (re, im) = fft_rfft(&arr)?;
        Ok(heap.alloc((NdArrayVal { data: re }, NdArrayVal { data: im })))
    }

    fn irfft<'v>(
        #[starlark(this)] _this: Value<'v>,
        re: Value<'v>,
        im: Option<Value<'v>>,
        n: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let (re_arr, im_arr, n_raw) = if let Some(tup) = TupleRef::from_value(re) {
            if tup.len() != 2 {
                bail!("fft.irfft: 元组输入必须是 (real, imag)");
            }
            let r = value_to_array(tup.content()[0])?;
            let i = value_to_array(tup.content()[1])?;
            let n_v = match (im, n) {
                (_, Some(nv)) => Some(nv),
                (Some(v), None) if !v.is_none() => Some(
                    v.unpack_i32()
                        .ok_or_else(|| anyhow::anyhow!("fft.irfft: n 必须是整数"))?,
                ),
                _ => None,
            };
            (r, i, n_v)
        } else {
            let r = value_to_array(re)?;
            let i = match im {
                Some(v) if !v.is_none() => value_to_array(v)?,
                _ => ArrayD::zeros(IxDyn(r.shape())),
            };
            (r, i, n)
        };
        let n_opt = match n_raw {
            Some(v) if v < 0 => bail!("fft.irfft: n 不能为负数"),
            Some(v) => Some(v as usize),
            None => None,
        };
        Ok(NdArrayVal {
            data: fft_irfft(&re_arr, &im_arr, n_opt)?,
        })
    }

    fn fftfreq<'v>(
        #[starlark(this)] _this: Value<'v>,
        n: i32,
        d: Option<Value<'v>>,
    ) -> anyhow::Result<NdArrayVal> {
        if n <= 0 {
            bail!("fft.fftfreq: n 必须 > 0");
        }
        let dv = match d {
            Some(v) if !v.is_none() => unpack_scalar(v, "d")?,
            _ => 1.0,
        };
        Ok(NdArrayVal {
            data: fft_fftfreq(n as usize, dv)?,
        })
    }

    fn rfftfreq<'v>(
        #[starlark(this)] _this: Value<'v>,
        n: i32,
        d: Option<Value<'v>>,
    ) -> anyhow::Result<NdArrayVal> {
        if n <= 0 {
            bail!("fft.rfftfreq: n 必须 > 0");
        }
        let dv = match d {
            Some(v) if !v.is_none() => unpack_scalar(v, "d")?,
            _ => 1.0,
        };
        Ok(NdArrayVal {
            data: fft_rfftfreq(n as usize, dv)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
struct NpModule;
starlark_simple_value!(NpModule);

impl fmt::Display for NpModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module 'np'>")
    }
}

#[starlark_value(type = "np")]
impl<'v> StarlarkValue<'v> for NpModule {
    fn get_methods() -> Option<&'static Methods> {
        static RES: MethodsStatic = MethodsStatic::new("np", register_np_functions);
        Some(RES.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "pi" => Some(heap.alloc(std::f64::consts::PI)),
            "e" => Some(heap.alloc(std::f64::consts::E)),
            "inf" => Some(heap.alloc(f64::INFINITY)),
            "nan" => Some(heap.alloc(f64::NAN)),
            "linalg" => Some(heap.alloc(NpLinalgModule)),
            "fft" => Some(heap.alloc(NpFftModule)),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "pi".into(),
            "e".into(),
            "inf".into(),
            "nan".into(),
            "linalg".into(),
            "fft".into(),
        ]
    }
}

#[starlark_module]
fn register_np_linalg(methods: &mut MethodsBuilder) {
    fn norm<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        ord: Option<Value<'v>>,
    ) -> anyhow::Result<f64> {
        let arr = value_to_array(x)?;
        let ord_f = match ord {
            Some(v) if !v.is_none() => Some(unpack_scalar(v, "ord")?),
            _ => None,
        };
        linalg_norm(&arr, ord_f)
    }

    fn det<'v>(#[starlark(this)] _this: Value<'v>, a: Value<'v>) -> anyhow::Result<f64> {
        let arr = value_to_array(a)?;
        linalg_det(&arr)
    }

    fn inv<'v>(#[starlark(this)] _this: Value<'v>, a: Value<'v>) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: linalg_inv(&arr)?,
        })
    }

    fn solve<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let aa = value_to_array(a)?;
        let bb = value_to_array(b)?;
        Ok(NdArrayVal {
            data: linalg_solve(&aa, &bb)?,
        })
    }

    fn cholesky<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: linalg_cholesky(&arr)?,
        })
    }

    fn eigh<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        let (w, v) = linalg_eigh(&arr)?;
        Ok(heap.alloc((NdArrayVal { data: w }, NdArrayVal { data: v })))
    }

    fn eigvalsh<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: linalg_eigvalsh(&arr)?,
        })
    }

    fn qr<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        let (q, r) = linalg_qr(&arr)?;
        Ok(heap.alloc((NdArrayVal { data: q }, NdArrayVal { data: r })))
    }

    fn svd<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = true)] full_matrices: bool,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        let (u, s, vt) = linalg_svd(&arr, full_matrices)?;
        Ok(heap.alloc((
            NdArrayVal { data: u },
            NdArrayVal { data: s },
            NdArrayVal { data: vt },
        )))
    }

    fn pinv<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        rcond: Option<Value<'v>>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let rc = match rcond {
            Some(v) if !v.is_none() => Some(unpack_scalar(v, "rcond")?),
            _ => None,
        };
        Ok(NdArrayVal {
            data: linalg_pinv(&arr, rc)?,
        })
    }
}

#[starlark_module]
fn register_np_functions(methods: &mut MethodsBuilder) {
    // --- 1. 创建 ---
    fn array<'v>(#[starlark(this)] _this: Value<'v>, x: Value<'v>) -> anyhow::Result<NdArrayVal> {
        Ok(NdArrayVal {
            data: value_to_array(x)?,
        })
    }

    fn zeros<'v>(
        #[starlark(this)] _this: Value<'v>,
        shape: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let dims = unpack_shape_arg(shape)?;
        Ok(NdArrayVal {
            data: ArrayD::zeros(IxDyn(&dims)),
        })
    }

    fn ones<'v>(
        #[starlark(this)] _this: Value<'v>,
        shape: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let dims = unpack_shape_arg(shape)?;
        Ok(NdArrayVal {
            data: ArrayD::ones(IxDyn(&dims)),
        })
    }

    fn full<'v>(
        #[starlark(this)] _this: Value<'v>,
        shape: Value<'v>,
        fill_value: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let dims = unpack_shape_arg(shape)?;
        let fill = unpack_scalar(fill_value, "fill_value")?;
        Ok(NdArrayVal {
            data: ArrayD::from_elem(IxDyn(&dims), fill),
        })
    }

    fn eye<'v>(
        #[starlark(this)] _this: Value<'v>,
        n: i32,
        m: Option<i32>,
        k: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        if n < 0 {
            bail!("eye: n 不能为负");
        }
        let rows = n as usize;
        let cols = m.unwrap_or(n).max(0) as usize;
        let offset = k.unwrap_or(0);
        let mut out = ArrayD::zeros(IxDyn(&[rows, cols]));
        for i in 0..rows {
            let j = i as i32 + offset;
            if j >= 0 && (j as usize) < cols {
                out[[i, j as usize]] = 1.0;
            }
        }
        Ok(NdArrayVal { data: out })
    }

    fn arange<'v>(
        #[starlark(this)] _this: Value<'v>,
        start: Value<'v>,
        stop: Option<Value<'v>>,
        step: Option<Value<'v>>,
    ) -> anyhow::Result<NdArrayVal> {
        let (s0, s1) = match stop {
            Some(st) if !st.is_none() => {
                (unpack_scalar(start, "start")?, unpack_scalar(st, "stop")?)
            }
            _ => (0.0, unpack_scalar(start, "stop")?),
        };
        let dt = match step {
            Some(st) if !st.is_none() => unpack_scalar(st, "step")?,
            _ => 1.0,
        };
        if dt == 0.0 || !dt.is_finite() {
            bail!("arange: step 必须是非零有限数");
        }
        let count = ((s1 - s0) / dt).ceil();
        if count <= 0.0 || !count.is_finite() {
            return Ok(NdArrayVal {
                data: ArrayD::zeros(IxDyn(&[0])),
            });
        }
        let n = (count as usize).min(1_000_000);
        let vals: Vec<f64> = (0..n).map(|i| s0 + i as f64 * dt).collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&[n]), vals)?,
        })
    }

    fn linspace<'v>(
        #[starlark(this)] _this: Value<'v>,
        start: Value<'v>,
        stop: Value<'v>,
        num: Option<i32>,
        endpoint: Option<bool>,
    ) -> anyhow::Result<NdArrayVal> {
        let a = unpack_scalar(start, "start")?;
        let b = unpack_scalar(stop, "stop")?;
        let n_i32 = num.unwrap_or(50);
        if n_i32 < 0 {
            bail!("linspace: num 不能为负 ({n_i32})");
        }
        let n = n_i32 as usize;
        let ep = endpoint.unwrap_or(true);
        if n == 0 {
            return Ok(NdArrayVal {
                data: ArrayD::zeros(IxDyn(&[0])),
            });
        }
        if n == 1 {
            return Ok(NdArrayVal {
                data: ArrayD::from_shape_vec(IxDyn(&[1]), vec![a])?,
            });
        }
        let denom = if ep { (n - 1) as f64 } else { n as f64 };
        let vals: Vec<f64> = (0..n)
            .map(|i| {
                if ep && i == n - 1 {
                    b
                } else {
                    a + (b - a) * (i as f64 / denom)
                }
            })
            .collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&[n]), vals)?,
        })
    }

    fn meshgrid<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        y: Value<'v>,
        #[starlark(default = NoneOr::None)] z: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let xa = value_to_array(x)?;
        let ya = value_to_array(y)?;
        let nx = xa.len();
        let ny = ya.len();
        let xf: Vec<f64> = xa.iter().copied().collect();
        let yf: Vec<f64> = ya.iter().copied().collect();
        if let NoneOr::Other(zv) = z {
            let za = value_to_array(zv)?;
            let nz = za.len();
            let zf: Vec<f64> = za.iter().copied().collect();
            let mut gx = ArrayD::zeros(IxDyn(&[nz, ny, nx]));
            let mut gy = ArrayD::zeros(IxDyn(&[nz, ny, nx]));
            let mut gz = ArrayD::zeros(IxDyn(&[nz, ny, nx]));
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        gx[[iz, iy, ix]] = xf[ix];
                        gy[[iz, iy, ix]] = yf[iy];
                        gz[[iz, iy, ix]] = zf[iz];
                    }
                }
            }
            return Ok(heap.alloc(AllocTuple([
                heap.alloc(NdArrayVal { data: gx }),
                heap.alloc(NdArrayVal { data: gy }),
                heap.alloc(NdArrayVal { data: gz }),
            ])));
        }
        let mut gx = ArrayD::zeros(IxDyn(&[ny, nx]));
        let mut gy = ArrayD::zeros(IxDyn(&[ny, nx]));
        for iy in 0..ny {
            for ix in 0..nx {
                gx[[iy, ix]] = xf[ix];
                gy[[iy, ix]] = yf[iy];
            }
        }
        Ok(heap.alloc(AllocTuple([
            heap.alloc(NdArrayVal { data: gx }),
            heap.alloc(NdArrayVal { data: gy }),
        ])))
    }

    // --- 2. 形状与拼接 ---
    fn reshape<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        newshape: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let dims = unpack_reshape_arg(newshape, arr.len())?;
        let flat: Vec<f64> = arr.iter().copied().collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&dims), flat)?,
        })
    }

    fn transpose<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: arr.t().to_owned(),
        })
    }

    fn concatenate<'v>(
        #[starlark(this)] _this: Value<'v>,
        arrays: Value<'v>,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let items: Vec<Value<'_>> = if let Some(l) = ListRef::from_value(arrays) {
            l.iter().collect()
        } else if let Some(t) = TupleRef::from_value(arrays) {
            t.iter().collect()
        } else {
            bail!("concatenate: 第 1 个参数必须是数组列表/元组");
        };
        if items.is_empty() {
            bail!("concatenate: 至少需要 1 个数组");
        }
        let owned: Vec<ArrayD<f64>> = items
            .into_iter()
            .map(value_to_array)
            .collect::<Result<_>>()?;
        let ax = normalize_axis(axis.unwrap_or(0), owned[0].ndim())?;
        let views: Vec<_> = owned.iter().map(|a| a.view()).collect();
        let out = ndarray::concatenate(Axis(ax), &views)
            .map_err(|e| anyhow::anyhow!("concatenate 失败: {e}"))?;
        Ok(NdArrayVal { data: out })
    }

    fn stack<'v>(
        #[starlark(this)] _this: Value<'v>,
        arrays: Value<'v>,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let items: Vec<Value<'_>> = if let Some(l) = ListRef::from_value(arrays) {
            l.iter().collect()
        } else if let Some(t) = TupleRef::from_value(arrays) {
            t.iter().collect()
        } else {
            bail!("stack: 第 1 个参数必须是数组列表/元组");
        };
        if items.is_empty() {
            bail!("stack: 至少需要 1 个数组");
        }
        let owned: Vec<ArrayD<f64>> = items
            .into_iter()
            .map(value_to_array)
            .collect::<Result<_>>()?;
        let ax = normalize_axis(axis.unwrap_or(0), owned[0].ndim() + 1)?;
        let views: Vec<_> = owned.iter().map(|a| a.view()).collect();
        let out =
            ndarray::stack(Axis(ax), &views).map_err(|e| anyhow::anyhow!("stack 失败: {e}"))?;
        Ok(NdArrayVal { data: out })
    }

    #[starlark(speculative_exec_safe)]
    fn r#where<'v>(
        #[starlark(this)] _this: Value<'v>,
        condition: Value<'v>,
        x: Value<'v>,
        y: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(res) = crate::sym_field::try_sym_where(condition, x, y, heap) {
            return res;
        }
        let ca = value_to_array(condition)?;
        let xa = value_to_array(x)?;
        let ya = value_to_array(y)?;
        let s1 = broadcast_shape(ca.shape(), xa.shape())?;
        let target = broadcast_shape(&s1, ya.shape())?;
        let cv = ca
            .broadcast(IxDyn(&target))
            .ok_or_else(|| anyhow::anyhow!("where: 广播失败"))?;
        let xv = xa
            .broadcast(IxDyn(&target))
            .ok_or_else(|| anyhow::anyhow!("where: 广播失败"))?;
        let yv = ya
            .broadcast(IxDyn(&target))
            .ok_or_else(|| anyhow::anyhow!("where: 广播失败"))?;
        let mut out = ArrayD::zeros(IxDyn(&target));
        ndarray::Zip::from(&mut out)
            .and(&cv)
            .and(&xv)
            .and(&yv)
            .for_each(|o, &c, &a, &b| *o = if c != 0.0 { a } else { b });
        Ok(alloc_array_or_scalar(out, false, heap))
    }

    // --- 3. 逐元素数学 ufunc（标量、数组与 GPU 符号追踪三兼容）---
    fn sin<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Sin, heap)
        {
            return r;
        }
        apply_unary(x, f64::sin, heap)
    }
    fn cos<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Cos, heap)
        {
            return r;
        }
        apply_unary(x, f64::cos, heap)
    }
    fn tan<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Tan, heap)
        {
            return r;
        }
        apply_unary(x, f64::tan, heap)
    }
    fn arcsin<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Asin, heap)
        {
            return r;
        }
        apply_unary(x, f64::asin, heap)
    }
    fn arccos<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Acos, heap)
        {
            return r;
        }
        apply_unary(x, f64::acos, heap)
    }
    fn arctan<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Atan, heap)
        {
            return r;
        }
        apply_unary(x, f64::atan, heap)
    }
    fn arctan2<'v>(
        #[starlark(this)] _this: Value<'v>,
        y: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(y, x, crate::sym_field::SymBinaryOp::Atan2, heap)
        {
            return r;
        }
        apply_binary(y, x, f64::atan2, heap)
    }
    fn sinh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Sinh, heap)
        {
            return r;
        }
        apply_unary(x, f64::sinh, heap)
    }
    fn cosh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Cosh, heap)
        {
            return r;
        }
        apply_unary(x, f64::cosh, heap)
    }
    fn tanh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Tanh, heap)
        {
            return r;
        }
        apply_unary(x, f64::tanh, heap)
    }
    fn exp<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Exp, heap)
        {
            return r;
        }
        apply_unary(x, f64::exp, heap)
    }
    fn log<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Ln, heap)
        {
            return r;
        }
        apply_unary(x, f64::ln, heap)
    }
    fn log10<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Log10, heap)
        {
            return r;
        }
        apply_unary(x, f64::log10, heap)
    }
    fn sqrt<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Sqrt, heap)
        {
            return r;
        }
        apply_unary(x, f64::sqrt, heap)
    }
    fn power<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_power(x1, x2, heap) {
            return r;
        }
        apply_binary(x1, x2, f64::powf, heap)
    }
    fn abs<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Abs, heap)
        {
            return r;
        }
        apply_unary(x, f64::abs, heap)
    }
    fn sign<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Sign, heap)
        {
            return r;
        }
        apply_unary(
            x,
            |v| {
                if v.is_nan() {
                    f64::NAN
                } else if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            },
            heap,
        )
    }
    fn floor<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Floor, heap)
        {
            return r;
        }
        apply_unary(x, f64::floor, heap)
    }
    fn ceil<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Ceil, heap)
        {
            return r;
        }
        apply_unary(x, f64::ceil, heap)
    }
    fn round<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        decimals: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if decimals.unwrap_or(0) == 0
            && let Some(r) =
                crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Round, heap)
        {
            return r;
        }
        let factor = 10_f64.powi(decimals.unwrap_or(0).clamp(-12, 12));
        apply_unary(x, |v| (v * factor).round_ties_even() / factor, heap)
    }
    fn clip<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        a_min: Value<'v>,
        a_max: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_clip(a, a_min, a_max, heap) {
            return r;
        }
        let lo = unpack_scalar(a_min, "a_min")?;
        let hi = unpack_scalar(a_max, "a_max")?;
        apply_unary(
            a,
            |v| {
                if v.is_nan() {
                    f64::NAN
                } else if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                }
            },
            heap,
        )
    }
    fn maximum<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::Max, heap)
        {
            return r;
        }
        apply_binary(
            x1,
            x2,
            |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.max(b)
                }
            },
            heap,
        )
    }
    fn minimum<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::Min, heap)
        {
            return r;
        }
        apply_binary(
            x1,
            x2,
            |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.min(b)
                }
            },
            heap,
        )
    }
    fn hypot<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::Hypot, heap)
        {
            return r;
        }
        apply_binary(x1, x2, f64::hypot, heap)
    }

    // --- 4. 插值与多项式 ---
    fn interp<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        xp: Value<'v>,
        fp: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let xpa = value_to_array(xp)?;
        let fpa = value_to_array(fp)?;
        if xpa.ndim() != 1 || fpa.ndim() != 1 || xpa.len() != fpa.len() || xpa.is_empty() {
            bail!("interp: xp 与 fp 必须是非空等长 1D 数组");
        }
        let xs: Vec<f64> = xpa.iter().copied().collect();
        let fs: Vec<f64> = fpa.iter().copied().collect();
        let eval_one = |v: f64| -> f64 {
            if v.is_nan() {
                return f64::NAN;
            }
            if v <= xs[0] {
                return fs[0];
            }
            if v >= xs[xs.len() - 1] {
                return fs[fs.len() - 1];
            }
            let pos = xs.partition_point(|&t| t <= v).saturating_sub(1);
            let x0 = xs[pos];
            let x1 = xs[pos + 1];
            let t = (v - x0) / (x1 - x0);
            fs[pos] + (fs[pos + 1] - fs[pos]) * t
        };
        apply_unary(x, eval_one, heap)
    }

    fn polyval<'v>(
        #[starlark(this)] _this: Value<'v>,
        p: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let pa = value_to_array(p)?;
        if pa.ndim() != 1 {
            bail!("polyval: 系数 p 必须是 1D 数组");
        }
        let coeffs: Vec<f64> = pa.iter().copied().collect();
        apply_unary(x, |v| coeffs.iter().fold(0.0, |acc, &c| acc * v + c), heap)
    }

    // --- 5. 归约统计 ---
    fn sum<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(a, axis, |s| Ok(s.iter().sum()), heap)
    }
    fn mean<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                if s.is_empty() {
                    Ok(f64::NAN)
                } else {
                    Ok(s.iter().sum::<f64>() / s.len() as f64)
                }
            },
            heap,
        )
    }
    fn std<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                if s.is_empty() {
                    return Ok(f64::NAN);
                }
                let m = s.iter().sum::<f64>() / s.len() as f64;
                let v = s.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / s.len() as f64;
                Ok(v.sqrt())
            },
            heap,
        )
    }
    fn var<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                if s.is_empty() {
                    return Ok(f64::NAN);
                }
                let m = s.iter().sum::<f64>() / s.len() as f64;
                Ok(s.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / s.len() as f64)
            },
            heap,
        )
    }
    fn min<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                if s.is_empty() {
                    bail!("min: 空数组无最小值");
                }
                Ok(s.iter().copied().fold(f64::INFINITY, |x, y| {
                    if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.min(y)
                    }
                }))
            },
            heap,
        )
    }
    fn max<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                if s.is_empty() {
                    bail!("max: 空数组无最大值");
                }
                Ok(s.iter().copied().fold(f64::NEG_INFINITY, |x, y| {
                    if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.max(y)
                    }
                }))
            },
            heap,
        )
    }
    fn argmin<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let find_min = |s: &[f64]| -> Result<f64> {
            if s.is_empty() {
                bail!("argmin: 空数组无索引");
            }
            let mut best_i = 0usize;
            let mut best_v = f64::INFINITY;
            for (i, &v) in s.iter().enumerate() {
                if v.is_nan() {
                    return Ok(i as f64);
                }
                if v < best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            Ok(best_i as f64)
        };
        if axis.is_none() {
            let arr = value_to_array(a)?;
            let flat: Vec<f64> = arr.iter().copied().collect();
            return Ok(heap.alloc(find_min(&flat)? as i32));
        }
        reduce_array(a, axis, find_min, heap)
    }
    fn argmax<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let find_max = |s: &[f64]| -> Result<f64> {
            if s.is_empty() {
                bail!("argmax: 空数组无索引");
            }
            let mut best_i = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for (i, &v) in s.iter().enumerate() {
                if v.is_nan() {
                    return Ok(i as f64);
                }
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            Ok(best_i as f64)
        };
        if axis.is_none() {
            let arr = value_to_array(a)?;
            let flat: Vec<f64> = arr.iter().copied().collect();
            return Ok(heap.alloc(find_max(&flat)? as i32));
        }
        reduce_array(a, axis, find_max, heap)
    }
    fn prod<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(a, axis, |s| Ok(s.iter().product()), heap)
    }
    fn cumsum<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        match axis {
            None => {
                let mut acc = 0.0;
                let vals: Vec<f64> = arr
                    .iter()
                    .map(|&v| {
                        acc += v;
                        acc
                    })
                    .collect();
                Ok(NdArrayVal {
                    data: ArrayD::from_shape_vec(IxDyn(&[vals.len()]), vals)?,
                })
            }
            Some(ax) => {
                let ax_u = normalize_axis(ax, arr.ndim())?;
                let mut out = arr;
                for mut lane in out.lanes_mut(Axis(ax_u)) {
                    let mut acc = 0.0;
                    for x in lane.iter_mut() {
                        acc += *x;
                        *x = acc;
                    }
                }
                Ok(NdArrayVal { data: out })
            }
        }
    }

    // --- 6. 线性代数顶层快捷 ---
    fn dot<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let aa = value_to_array(a)?;
        let bb = value_to_array(b)?;
        let out = np_dot(&aa, &bb)?;
        Ok(alloc_array_or_scalar(out, true, heap))
    }
    fn matmul<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let aa = value_to_array(a)?;
        let bb = value_to_array(b)?;
        let out = np_matmul(&aa, &bb)?;
        Ok(alloc_array_or_scalar(out, true, heap))
    }
    fn cross<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let aa = value_to_array(a)?;
        let bb = value_to_array(b)?;
        let out = np_cross(&aa, &bb)?;
        Ok(alloc_array_or_scalar(out, true, heap))
    }

    fn outer<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let aa = value_to_array(a)?;
        let bb = value_to_array(b)?;
        Ok(NdArrayVal {
            data: np_outer(&aa, &bb),
        })
    }

    fn diagonal<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = 0)] offset: i32,
    ) -> anyhow::Result<NdArrayVal> {
        let aa = value_to_array(a)?;
        Ok(NdArrayVal {
            data: np_diagonal(&aa, offset)?,
        })
    }

    fn trace<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = 0)] offset: i32,
    ) -> anyhow::Result<f64> {
        let aa = value_to_array(a)?;
        np_trace(&aa, offset)
    }

    // --- 7. 扩展创建 (*_like / empty) ---
    fn empty<'v>(
        #[starlark(this)] _this: Value<'v>,
        shape: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let dims = unpack_shape_arg(shape)?;
        Ok(NdArrayVal {
            data: ArrayD::zeros(IxDyn(&dims)),
        })
    }

    fn empty_like<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: ArrayD::zeros(IxDyn(arr.shape())),
        })
    }

    fn zeros_like<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: ArrayD::zeros(IxDyn(arr.shape())),
        })
    }

    fn ones_like<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        Ok(NdArrayVal {
            data: ArrayD::ones(IxDyn(arr.shape())),
        })
    }

    fn full_like<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        fill_value: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let v = unpack_scalar(fill_value, "fill_value")?;
        Ok(NdArrayVal {
            data: ArrayD::from_elem(IxDyn(arr.shape()), v),
        })
    }

    // --- 8. 扩展逐元素数学、算术、比较与逻辑 ---
    fn arccosh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::acosh, heap)
    }
    fn arcsinh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::asinh, heap)
    }
    fn arctanh<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::atanh, heap)
    }
    fn expm1<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::exp_m1, heap)
    }
    fn log1p<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::ln_1p, heap)
    }
    fn log2<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::log2, heap)
    }
    fn logaddexp<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(
            x1,
            x2,
            |a, b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else if a == b && a.is_infinite() {
                    a
                } else {
                    let m = a.max(b);
                    if m.is_infinite() {
                        m
                    } else {
                        m + ((a - m).exp() + (b - m).exp()).ln()
                    }
                }
            },
            heap,
        )
    }
    fn square<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| v * v, heap)
    }
    fn trunc<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, f64::trunc, heap)
    }
    fn positive<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| v, heap)
    }
    fn negative<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| -v, heap)
    }
    fn copysign<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, f64::copysign, heap)
    }
    fn isnan<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| if v.is_nan() { 1.0 } else { 0.0 }, heap)
    }
    fn isinf<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| if v.is_infinite() { 1.0 } else { 0.0 }, heap)
    }
    fn isfinite<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_unary(x, |v| if v.is_finite() { 1.0 } else { 0.0 }, heap)
    }
    fn add<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| a + b, heap)
    }
    fn subtract<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| a - b, heap)
    }
    fn multiply<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| a * b, heap)
    }
    fn divide<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| a / b, heap)
    }
    fn floor_divide<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| (a / b).floor(), heap)
    }
    fn remainder<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(
            x1,
            x2,
            |a, b| {
                if b == 0.0 || a.is_nan() || b.is_nan() || a.is_infinite() {
                    f64::NAN
                } else {
                    let r = a - (a / b).floor() * b;
                    if r == b { 0.0 } else { r }
                }
            },
            heap,
        )
    }
    fn equal<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a == b { 1.0 } else { 0.0 }, heap)
    }
    fn not_equal<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a != b { 1.0 } else { 0.0 }, heap)
    }
    fn less<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a < b { 1.0 } else { 0.0 }, heap)
    }
    fn less_equal<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a <= b { 1.0 } else { 0.0 }, heap)
    }
    fn greater<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a > b { 1.0 } else { 0.0 }, heap)
    }
    fn greater_equal<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        apply_binary(x1, x2, |a, b| if a >= b { 1.0 } else { 0.0 }, heap)
    }
    fn logical_and<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::And, heap)
        {
            return r;
        }
        apply_binary(
            x1,
            x2,
            |a, b| if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 },
            heap,
        )
    }
    fn logical_or<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::Or, heap)
        {
            return r;
        }
        apply_binary(
            x1,
            x2,
            |a, b| if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 },
            heap,
        )
    }
    fn logical_xor<'v>(
        #[starlark(this)] _this: Value<'v>,
        x1: Value<'v>,
        x2: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) =
            crate::sym_field::try_sym_binary(x1, x2, crate::sym_field::SymBinaryOp::Xor, heap)
        {
            return r;
        }
        apply_binary(
            x1,
            x2,
            |a, b| if (a != 0.0) ^ (b != 0.0) { 1.0 } else { 0.0 },
            heap,
        )
    }
    fn logical_not<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if let Some(r) = crate::sym_field::try_sym_unary(x, crate::sym_field::SymUnaryOp::Not, heap)
        {
            return r;
        }
        apply_unary(x, |a| if a == 0.0 { 1.0 } else { 0.0 }, heap)
    }

    // --- 9. 扩展形状变换、广播、排序与搜索 ---
    fn broadcast_to<'v>(
        #[starlark(this)] _this: Value<'v>,
        array: Value<'v>,
        shape: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(array)?;
        let target = unpack_shape_arg(shape)?;
        let view = arr.broadcast(IxDyn(&target)).ok_or_else(|| {
            anyhow::anyhow!("broadcast_to: 无法将 {:?} 广播至 {:?}", arr.shape(), target)
        })?;
        Ok(NdArrayVal {
            data: view.to_owned(),
        })
    }

    fn broadcast_arrays<'v>(
        #[starlark(this)] _this: Value<'v>,
        #[starlark(args)] args: UnpackTuple<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if args.items.is_empty() {
            return Ok(heap.alloc(AllocTuple(Vec::<Value<'v>>::new())));
        }
        let arrs: Vec<ArrayD<f64>> = args
            .items
            .iter()
            .map(|&v| value_to_array(v))
            .collect::<Result<_>>()?;
        let mut target = arrs[0].shape().to_vec();
        for a in arrs.iter().skip(1) {
            target = broadcast_shape(&target, a.shape())?;
        }
        let outs: Vec<Value<'v>> = arrs
            .into_iter()
            .map(|a| {
                let view = a
                    .broadcast(IxDyn(&target))
                    .ok_or_else(|| anyhow::anyhow!("broadcast_arrays: 广播失败"))?;
                Ok(heap.alloc(NdArrayVal {
                    data: view.to_owned(),
                }))
            })
            .collect::<Result<_>>()?;
        Ok(heap.alloc(AllocTuple(outs)))
    }

    fn expand_dims<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: i32,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let ax = normalize_axis(axis, arr.ndim() + 1)?;
        Ok(NdArrayVal {
            data: arr.insert_axis(Axis(ax)),
        })
    }

    fn squeeze<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let new_shape: Vec<usize> = match axis {
            None => arr.shape().iter().copied().filter(|&d| d != 1).collect(),
            Some(ax) => {
                let ax_u = normalize_axis(ax, arr.ndim())?;
                if arr.shape()[ax_u] != 1 {
                    bail!("squeeze: axis {ax} 长度为 {}，不为 1", arr.shape()[ax_u]);
                }
                let mut sh = arr.shape().to_vec();
                sh.remove(ax_u);
                sh
            }
        };
        let flat: Vec<f64> = arr.iter().copied().collect();
        Ok(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(&new_shape), flat)?,
        })
    }

    fn flip<'v>(
        #[starlark(this)] _this: Value<'v>,
        m: Value<'v>,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let mut arr = value_to_array(m)?;
        match axis {
            None => {
                for ax in 0..arr.ndim() {
                    arr.invert_axis(Axis(ax));
                }
            }
            Some(ax) => {
                let ax_u = normalize_axis(ax, arr.ndim())?;
                arr.invert_axis(Axis(ax_u));
            }
        }
        Ok(NdArrayVal {
            data: arr.as_standard_layout().to_owned(),
        })
    }

    fn roll<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        shift: i32,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        if arr.is_empty() {
            return Ok(NdArrayVal { data: arr });
        }
        match axis {
            None => {
                let mut flat: Vec<f64> = arr.iter().copied().collect();
                let n = flat.len() as isize;
                let k = (shift as isize).rem_euclid(n) as usize;
                flat.rotate_right(k);
                Ok(NdArrayVal {
                    data: ArrayD::from_shape_vec(IxDyn(arr.shape()), flat)?,
                })
            }
            Some(ax) => {
                let ax_u = normalize_axis(ax, arr.ndim())?;
                let len = arr.shape()[ax_u];
                if len == 0 {
                    return Ok(NdArrayVal { data: arr });
                }
                let k = (shift as isize).rem_euclid(len as isize) as usize;
                let mut out = arr.clone();
                for mut lane in out.lanes_mut(Axis(ax_u)) {
                    let mut tmp: Vec<f64> = lane.iter().copied().collect();
                    tmp.rotate_right(k);
                    for (dst, src) in lane.iter_mut().zip(tmp) {
                        *dst = src;
                    }
                }
                Ok(NdArrayVal { data: out })
            }
        }
    }

    fn moveaxis<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        source: i32,
        destination: i32,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let nd = arr.ndim();
        let src = normalize_axis(source, nd)?;
        let dst = normalize_axis(destination, nd)?;
        let mut perm: Vec<usize> = (0..nd).filter(|&i| i != src).collect();
        perm.insert(dst, src);
        Ok(NdArrayVal {
            data: arr
                .permuted_axes(IxDyn(&perm))
                .as_standard_layout()
                .to_owned(),
        })
    }

    fn repeat<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        repeats: i32,
        axis: Option<i32>,
    ) -> anyhow::Result<NdArrayVal> {
        if repeats < 0 {
            bail!("repeat: repeats 不能为负数");
        }
        let r = repeats as usize;
        let arr = value_to_array(a)?;
        match axis {
            None => {
                let mut flat = Vec::with_capacity(arr.len() * r);
                for &v in arr.iter() {
                    for _ in 0..r {
                        flat.push(v);
                    }
                }
                Ok(NdArrayVal {
                    data: ArrayD::from_shape_vec(IxDyn(&[flat.len()]), flat)?,
                })
            }
            Some(ax) => {
                let ax_u = normalize_axis(ax, arr.ndim())?;
                let len = arr.shape()[ax_u];
                let mut idxs = Vec::with_capacity(len * r);
                for i in 0..len {
                    for _ in 0..r {
                        idxs.push(i);
                    }
                }
                Ok(NdArrayVal {
                    data: slice_along_axis(&arr, ax_u, &idxs)?,
                })
            }
        }
    }

    fn tile<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        reps: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        let rep_dims = unpack_shape_arg(reps)?;
        let nd = arr.ndim().max(rep_dims.len());
        let mut padded_shape = vec![1usize; nd - arr.ndim()];
        padded_shape.extend_from_slice(arr.shape());
        let mut padded_reps = vec![1usize; nd - rep_dims.len()];
        padded_reps.extend_from_slice(&rep_dims);

        let flat: Vec<f64> = arr.iter().copied().collect();
        let mut cur = ArrayD::from_shape_vec(IxDyn(&padded_shape), flat)?;
        for (ax, &rep) in padded_reps.iter().enumerate() {
            if rep == 1 {
                continue;
            }
            let len = cur.shape()[ax];
            let mut idxs = Vec::with_capacity(len * rep);
            for _ in 0..rep {
                for i in 0..len {
                    idxs.push(i);
                }
            }
            cur = slice_along_axis(&cur, ax, &idxs)?;
        }
        Ok(NdArrayVal { data: cur })
    }

    fn unstack<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        #[starlark(default = 0)] axis: i32,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(x)?;
        let ax_u = normalize_axis(axis, arr.ndim())?;
        let items: Vec<Value<'v>> = arr
            .axis_iter(Axis(ax_u))
            .map(|view| {
                heap.alloc(NdArrayVal {
                    data: view.to_owned().into_dyn(),
                })
            })
            .collect();
        Ok(heap.alloc(AllocTuple(items)))
    }

    fn all<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                Ok(if s.iter().all(|&v| v != 0.0) {
                    1.0
                } else {
                    0.0
                })
            },
            heap,
        )
    }

    fn any<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        axis: Option<i32>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        reduce_array(
            a,
            axis,
            |s| {
                Ok(if s.iter().any(|&v| v != 0.0) {
                    1.0
                } else {
                    0.0
                })
            },
            heap,
        )
    }

    fn sort<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = -1)] axis: i32,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        if arr.ndim() == 0 {
            bail!("sort: 0D 数组不可排序");
        }
        let ax_u = normalize_axis(axis, arr.ndim())?;
        let mut out = arr;
        for mut lane in out.lanes_mut(Axis(ax_u)) {
            let mut vals: Vec<f64> = lane.iter().copied().collect();
            vals.sort_by(|x, y| match (x.is_nan(), y.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Greater,
                (false, true) => std::cmp::Ordering::Less,
                (false, false) => x.total_cmp(y),
            });
            for (dst, src) in lane.iter_mut().zip(vals) {
                *dst = src;
            }
        }
        Ok(NdArrayVal { data: out })
    }

    fn argsort<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = -1)] axis: i32,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(a)?;
        if arr.ndim() == 0 {
            bail!("argsort: 0D 数组不可排序");
        }
        let ax_u = normalize_axis(axis, arr.ndim())?;
        let mut out = ArrayD::zeros(IxDyn(arr.shape()));
        for (lane_in, mut lane_out) in arr
            .lanes(Axis(ax_u))
            .into_iter()
            .zip(out.lanes_mut(Axis(ax_u)))
        {
            let vals: Vec<f64> = lane_in.iter().copied().collect();
            let mut idxs: Vec<usize> = (0..vals.len()).collect();
            idxs.sort_by(|&i, &j| {
                let (x, y) = (vals[i], vals[j]);
                match (x.is_nan(), y.is_nan()) {
                    (true, true) => std::cmp::Ordering::Equal,
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    (false, false) => x.total_cmp(&y),
                }
            });
            for (dst, idx) in lane_out.iter_mut().zip(idxs) {
                *dst = idx as f64;
            }
        }
        Ok(NdArrayVal { data: out })
    }

    fn nonzero<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        if arr.ndim() == 0 {
            bail!("nonzero: 需要至少 1D 数组");
        }
        let nd = arr.ndim();
        let mut cols: Vec<Vec<f64>> = vec![Vec::new(); nd];
        for (idx, &v) in arr.indexed_iter() {
            if v != 0.0 {
                for (d, c) in cols.iter_mut().enumerate() {
                    c.push(idx[d] as f64);
                }
            }
        }
        let items: Vec<Value<'v>> = cols
            .into_iter()
            .map(|c| {
                let n = c.len();
                let d = ArrayD::from_shape_vec(IxDyn(&[n]), c).unwrap();
                heap.alloc(NdArrayVal { data: d })
            })
            .collect();
        Ok(heap.alloc(AllocTuple(items)))
    }

    // --- 10. 集合去重 (Array API unique_*) ---
    fn unique_values<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
    ) -> anyhow::Result<NdArrayVal> {
        let arr = value_to_array(x)?;
        let (vals, _, _, _) = compute_unique(&arr)?;
        Ok(NdArrayVal { data: vals })
    }

    fn unique_counts<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(x)?;
        let (vals, _, _, counts) = compute_unique(&arr)?;
        Ok(heap.alloc((NdArrayVal { data: vals }, NdArrayVal { data: counts })))
    }

    fn unique_inverse<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(x)?;
        let (vals, _, inv, _) = compute_unique(&arr)?;
        Ok(heap.alloc((NdArrayVal { data: vals }, NdArrayVal { data: inv })))
    }

    fn unique_all<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(x)?;
        let (vals, idx, inv, counts) = compute_unique(&arr)?;
        Ok(heap.alloc(AllocTuple(vec![
            heap.alloc(NdArrayVal { data: vals }),
            heap.alloc(NdArrayVal { data: idx }),
            heap.alloc(NdArrayVal { data: inv }),
            heap.alloc(NdArrayVal { data: counts }),
        ])))
    }

    // --- 11. 高频物理/统计教学函数 (diff / gradient / polyfit / histogram / percentile) ---
    fn diff<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = 1)] n: i32,
        #[starlark(default = -1)] axis: i32,
    ) -> anyhow::Result<NdArrayVal> {
        if n < 0 {
            bail!("diff: 阶数 n 不能为负数");
        }
        let mut cur = value_to_array(a)?;
        if n == 0 {
            return Ok(NdArrayVal { data: cur });
        }
        let ax_u = normalize_axis(axis, cur.ndim())?;
        for _ in 0..(n as usize) {
            let len = cur.shape()[ax_u];
            let mut out_shape = cur.shape().to_vec();
            if len <= 1 {
                out_shape[ax_u] = 0;
                cur = ArrayD::zeros(IxDyn(&out_shape));
                break;
            }
            out_shape[ax_u] = len - 1;
            let mut next = ArrayD::zeros(IxDyn(&out_shape));
            for (lin, mut lout) in cur
                .lanes(Axis(ax_u))
                .into_iter()
                .zip(next.lanes_mut(Axis(ax_u)))
            {
                let s: Vec<f64> = lin.iter().copied().collect();
                for i in 0..(len - 1) {
                    lout[i] = s[i + 1] - s[i];
                }
            }
            cur = next;
        }
        Ok(NdArrayVal { data: cur })
    }

    fn gradient<'v>(
        #[starlark(this)] _this: Value<'v>,
        f: Value<'v>,
        dx: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let dx_v = match dx {
            Some(v) if !v.is_none() => unpack_scalar(v, "dx")?,
            _ => 1.0,
        };
        let arr = value_to_array(f)?;
        let grad_1d = |s: &[f64]| -> Result<Vec<f64>> {
            let n = s.len();
            if n < 2 {
                bail!("gradient: 沿求导轴长度必须至少为 2");
            }
            let mut out = vec![0.0; n];
            out[0] = (s[1] - s[0]) / dx_v;
            out[n - 1] = (s[n - 1] - s[n - 2]) / dx_v;
            for i in 1..(n - 1) {
                out[i] = (s[i + 1] - s[i - 1]) / (2.0 * dx_v);
            }
            Ok(out)
        };
        match arr.ndim() {
            1 => {
                let s: Vec<f64> = arr.iter().copied().collect();
                let g = grad_1d(&s)?;
                Ok(heap.alloc(NdArrayVal {
                    data: ArrayD::from_shape_vec(IxDyn(&[g.len()]), g)?,
                }))
            }
            2 => {
                let mut gy = ArrayD::zeros(IxDyn(arr.shape()));
                for (lin, mut lout) in arr.lanes(Axis(0)).into_iter().zip(gy.lanes_mut(Axis(0))) {
                    let s: Vec<f64> = lin.iter().copied().collect();
                    let g = grad_1d(&s)?;
                    for (dst, src) in lout.iter_mut().zip(g) {
                        *dst = src;
                    }
                }
                let mut gx = ArrayD::zeros(IxDyn(arr.shape()));
                for (lin, mut lout) in arr.lanes(Axis(1)).into_iter().zip(gx.lanes_mut(Axis(1))) {
                    let s: Vec<f64> = lin.iter().copied().collect();
                    let g = grad_1d(&s)?;
                    for (dst, src) in lout.iter_mut().zip(g) {
                        *dst = src;
                    }
                }
                Ok(heap.alloc((NdArrayVal { data: gy }, NdArrayVal { data: gx })))
            }
            d => bail!("gradient: 目前支持 1D 或 2D 数组，当前 {d}D"),
        }
    }

    fn polyfit<'v>(
        #[starlark(this)] _this: Value<'v>,
        x: Value<'v>,
        y: Value<'v>,
        deg: i32,
    ) -> anyhow::Result<NdArrayVal> {
        if deg < 0 {
            bail!("polyfit: 多项式阶数 deg 不能为负数");
        }
        let xa = value_to_array(x)?;
        let ya = value_to_array(y)?;
        Ok(NdArrayVal {
            data: np_polyfit(&xa, &ya, deg as usize)?,
        })
    }

    fn histogram<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        #[starlark(default = 10)] bins: i32,
        range: Option<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if bins <= 0 {
            bail!("histogram: bins 必须 > 0");
        }
        let nb = bins as usize;
        let arr = value_to_array(a)?;
        let flat: Vec<f64> = arr.iter().copied().collect();
        let (lo, hi) = match range {
            Some(v) if !v.is_none() => {
                if let Some(t) = TupleRef::from_value(v) {
                    if t.len() != 2 {
                        bail!("histogram: range 必须是二元组 (min, max)");
                    }
                    (
                        unpack_scalar(t.content()[0], "range[0]")?,
                        unpack_scalar(t.content()[1], "range[1]")?,
                    )
                } else if let Some(l) = ListRef::from_value(v) {
                    if l.len() != 2 {
                        bail!("histogram: range 必须是二元列表 [min, max]");
                    }
                    (
                        unpack_scalar(l.content()[0], "range[0]")?,
                        unpack_scalar(l.content()[1], "range[1]")?,
                    )
                } else {
                    bail!("histogram: range 必须是 (min, max)");
                }
            }
            _ => {
                if flat.is_empty() {
                    (0.0, 1.0)
                } else {
                    let mn = flat.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = flat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    if (mx - mn).abs() == 0.0 {
                        (mn - 0.5, mx + 0.5)
                    } else {
                        (mn, mx)
                    }
                }
            }
        };
        if hi < lo {
            bail!("histogram: range 最大值不能小于最小值");
        }
        let step = (hi - lo) / nb as f64;
        let edges: Vec<f64> = (0..=nb).map(|i| lo + step * i as f64).collect();
        let mut counts = vec![0.0; nb];
        if step > 0.0 {
            for &v in &flat {
                if v < lo || v > hi || v.is_nan() {
                    continue;
                }
                let mut idx = ((v - lo) / step).floor() as usize;
                if idx >= nb {
                    idx = nb - 1;
                }
                counts[idx] += 1.0;
            }
        }
        Ok(heap.alloc((
            NdArrayVal {
                data: ArrayD::from_shape_vec(IxDyn(&[nb]), counts)?,
            },
            NdArrayVal {
                data: ArrayD::from_shape_vec(IxDyn(&[nb + 1]), edges)?,
            },
        )))
    }

    fn percentile<'v>(
        #[starlark(this)] _this: Value<'v>,
        a: Value<'v>,
        q: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let arr = value_to_array(a)?;
        if arr.is_empty() {
            bail!("percentile: 空数组无法计算分位数");
        }
        let mut sorted: Vec<f64> = arr.iter().copied().collect();
        if sorted.iter().any(|x| x.is_nan()) {
            if let Some(_) = unpack_scalar_opt(q) {
                return Ok(heap.alloc(f64::NAN));
            }
            let qa = value_to_array(q)?;
            return Ok(heap.alloc(NdArrayVal {
                data: ArrayD::from_elem(IxDyn(qa.shape()), f64::NAN),
            }));
        }
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let eval_q = |qv: f64| -> Result<f64> {
            if !(0.0..=100.0).contains(&qv) {
                bail!("percentile: q 必须在 [0, 100] 内，当前 {qv}");
            }
            if n == 1 {
                return Ok(sorted[0]);
            }
            let pos = (qv / 100.0) * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            let frac = pos - lo as f64;
            Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
        };
        if let Some(qs) = unpack_scalar_opt(q) {
            return Ok(heap.alloc(eval_q(qs)?));
        }
        let qa = value_to_array(q)?;
        let out_vals: Vec<f64> = qa.iter().map(|&qv| eval_q(qv)).collect::<Result<_>>()?;
        Ok(heap.alloc(NdArrayVal {
            data: ArrayD::from_shape_vec(IxDyn(qa.shape()), out_vals)?,
        }))
    }
}

/// 计算排序后的唯一值、首次出现下标、逆映射数组与频次（对齐 `np.unique_*`）。
fn compute_unique(
    arr: &ArrayD<f64>,
) -> Result<(ArrayD<f64>, ArrayD<f64>, ArrayD<f64>, ArrayD<f64>)> {
    let flat: Vec<f64> = arr.iter().copied().collect();
    let mut order: Vec<usize> = (0..flat.len()).collect();
    order.sort_by(|&i, &j| {
        let (x, y) = (flat[i], flat[j]);
        match (x.is_nan(), y.is_nan()) {
            (true, true) => i.cmp(&j),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => x.total_cmp(&y).then_with(|| i.cmp(&j)),
        }
    });
    let mut values: Vec<f64> = Vec::new();
    let mut first_idx = Vec::new();
    let mut counts = Vec::new();
    let mut inv_flat = vec![0.0; flat.len()];
    for orig_i in order {
        let v = flat[orig_i];
        let is_same = match values.last() {
            Some(&prev) if prev.is_nan() && v.is_nan() => true,
            Some(&prev) if prev == v => true,
            _ => false,
        };
        if is_same {
            let k = values.len() - 1;
            counts[k] += 1.0;
            inv_flat[orig_i] = k as f64;
        } else {
            let k = values.len();
            values.push(v);
            first_idx.push(orig_i as f64);
            counts.push(1.0);
            inv_flat[orig_i] = k as f64;
        }
    }
    let m = values.len();
    Ok((
        ArrayD::from_shape_vec(IxDyn(&[m]), values)?,
        ArrayD::from_shape_vec(IxDyn(&[m]), first_idx)?,
        ArrayD::from_shape_vec(IxDyn(arr.shape()), inv_flat)?,
        ArrayD::from_shape_vec(IxDyn(&[m]), counts)?,
    ))
}

#[starlark_module]
fn register_slice_global(builder: &mut GlobalsBuilder) {
    fn slice<'v>(
        start: Option<Value<'v>>,
        stop: Option<Value<'v>>,
        step: Option<Value<'v>>,
    ) -> anyhow::Result<SliceVal> {
        let (s, e, st) = if stop.is_none() && step.is_none() && start.is_some() {
            // Python `slice(stop)` 单参数形式
            (None, unpack_opt_i32(start, "stop")?, None)
        } else {
            (
                unpack_opt_i32(start, "start")?,
                unpack_opt_i32(stop, "stop")?,
                unpack_opt_i32(step, "step")?,
            )
        };
        Ok(SliceVal {
            start: s,
            stop: e,
            step: st,
        })
    }
}

/// 将 `np`（含 `np.linalg`）与 `slice` 注册进 Starlark 全局命名空间。
pub fn register_np_globals(builder: &mut GlobalsBuilder) {
    builder.set("np", NpModule);
    register_slice_global(builder);
}
