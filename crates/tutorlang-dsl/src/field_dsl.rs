use std::fmt;
use std::hash::{Hash, Hasher};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::eval::Evaluator;
use starlark::values::float::StarlarkFloat;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use starlark::{starlark_module, starlark_simple_value};
use tutorlang_ir::{
    FieldProjectionKind, FieldRegionSpec, FieldSolidSpec, NodeGeom, SimObstacleSpec, SimSliceSpec,
    VolumeField3D,
};
use tutorlang_starlark::{CompiledSymRule, SymFieldVal, SymRuleMode};

use crate::dragology::{GeomDim, GeomVal};
use crate::scene_typed::{TypedNodeMeta, make_geom_val, unpack_range_arg, unpack_steps_2d};
use crate::style_types::{KeyArg, NumArg};

// =============================================================================
// 1. Starlark 值对象：FieldState / FieldChannelRef / FieldRegion / FieldSolid
// =============================================================================

/// `region(geom, **vals)` 返回的空间区域参数覆盖值。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct FieldRegionVal {
    #[allocative(skip)]
    pub spec: FieldRegionSpec,
}

impl fmt::Display for FieldRegionVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<FieldRegion vals={}>", self.spec.values.len())
    }
}

starlark_simple_value!(FieldRegionVal);

#[starlark_value(type = "tutor_field_region")]
impl<'v> StarlarkValue<'v> for FieldRegionVal {}

/// `solid(geom, **vals)` 返回的固壁边界值。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct FieldSolidVal {
    #[allocative(skip)]
    pub spec: FieldSolidSpec,
}

impl fmt::Display for FieldSolidVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<FieldSolid vals={}>", self.spec.values.len())
    }
}

starlark_simple_value!(FieldSolidVal);

#[starlark_value(type = "tutor_field_solid")]
impl<'v> StarlarkValue<'v> for FieldSolidVal {}

fn unpack_slice_spec<'v>(val: Value<'v>, heap: Heap<'v>) -> anyhow::Result<SimSliceSpec> {
    let items: Vec<Value<'v>> = val
        .iterate(heap)
        .map_err(|_| anyhow::anyhow!("heatmap: slice 必须是 (\"x\"|\"y\"|\"z\", offset) 二元组"))?
        .collect();
    if items.len() != 2 {
        anyhow::bail!("heatmap: slice 必须恰好包含 2 个元素 (axis, offset)");
    }
    let axis = items[0]
        .unpack_str()
        .ok_or_else(|| anyhow::anyhow!("heatmap: slice 轴必须是 \"x\" / \"y\" / \"z\""))?;
    let offset =
        value_as_f64(items[1]).ok_or_else(|| anyhow::anyhow!("heatmap: slice 偏移量必须是实数"))?;
    let normal = match axis {
        "x" | "X" => [1.0, 0.0, 0.0],
        "y" | "Y" => [0.0, 1.0, 0.0],
        "z" | "Z" => [0.0, 0.0, 1.0],
        other => anyhow::bail!("heatmap: 不支持的 slice 轴 \"{other}\""),
    };
    Ok(SimSliceSpec { normal, offset })
}
// 3. 参数解包辅助函数
// =============================================================================

fn value_as_f64<'v>(v: Value<'v>) -> Option<f64> {
    v.unpack_i32()
        .map(f64::from)
        .or_else(|| v.downcast_ref::<StarlarkFloat>().map(|f| f.0))
        .or_else(|| tutorlang_starlark::unpack_numeric_or_input(v))
}

pub(crate) fn geom_to_obstacle(val: Value<'_>, caller: &str) -> anyhow::Result<SimObstacleSpec> {
    let g = val.downcast_ref::<GeomVal>().ok_or_else(|| {
        anyhow::anyhow!("{caller}: 第一个参数必须是纯几何值（如 circle/rect/polygon/box/sphere）")
    })?;
    let node = g
        .node
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("{caller}: 传入了空/退化几何值"))?;
    tutorlang_ir::node_to_world_obstacle(node, tutorlang_ir::Transform2D::default())
        .ok_or_else(|| anyhow::anyhow!("{caller}: 该几何类型暂不支持作为区域或固壁边界"))
}

fn unpack_steps_3d<'v>(
    val: Option<Value<'v>>,
    default: (usize, usize, usize),
    heap: Heap<'v>,
) -> anyhow::Result<(usize, usize, usize)> {
    let Some(v) = val else {
        return Ok(default);
    };
    if v.is_none() {
        return Ok(default);
    }
    if let Some(n) = v.unpack_i32() {
        let s = n.clamp(4, 96) as usize;
        return Ok((s, s, s));
    }
    let items: Vec<Value<'v>> = v
        .iterate(heap)
        .map_err(|_| anyhow::anyhow!("volume: steps 必须是整数或 (nx, ny, nz) 三元组"))?
        .collect();
    if items.len() == 3
        && let (Some(a), Some(b), Some(c)) = (
            items[0].unpack_i32(),
            items[1].unpack_i32(),
            items[2].unpack_i32(),
        )
    {
        return Ok((
            a.clamp(4, 96) as usize,
            b.clamp(4, 96) as usize,
            c.clamp(4, 96) as usize,
        ));
    }
    anyhow::bail!("volume: steps 必须是整数或 (nx, ny, nz) 三元组")
}

fn unpack_opt_range<'v>(
    val: Option<Value<'v>>,
    name: &str,
    heap: Heap<'v>,
) -> anyhow::Result<Option<[f64; 2]>> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_none() {
        return Ok(None);
    }
    let (a, b) = unpack_range_arg(Some(v), (0.0, 1.0), name, heap)?;
    Ok(Some([a, b]))
}

// =============================================================================
// 5. 静态 3D `volume(fn=...)` 求值（保留完整 GPU 符号追踪编译与 4 级回退）
// =============================================================================

fn unpack_volume_opacity<'v>(val: Option<Value<'v>>) -> anyhow::Result<(f64, f64)> {
    let Some(v) = val else {
        return Ok((0.75, 1.0));
    };
    if v.is_none() {
        return Ok((0.75, 1.0));
    }
    if let Some(n) = value_as_f64(v) {
        return Ok((n, 1.0));
    }
    if let Some(tup) = TupleRef::from_value(v)
        && tup.len() == 2
        && let (Some(a), Some(b)) = (
            value_as_f64(tup.content()[0]),
            value_as_f64(tup.content()[1]),
        )
    {
        return Ok((a, b.clamp(0.0, 4.0)));
    }
    if let Some(list) = ListRef::from_value(v)
        && list.len() == 2
        && let (Some(a), Some(b)) = (
            value_as_f64(list.content()[0]),
            value_as_f64(list.content()[1]),
        )
    {
        return Ok((a, b.clamp(0.0, 4.0)));
    }
    anyhow::bail!("volume: opacity 必须是标量数值或 (opacity, emission_scale) 二元组")
}

fn flatten_ndarray_3d(
    arr: &tutorlang_starlark::NdArrayVal,
) -> anyhow::Result<(usize, usize, usize, Vec<f64>)> {
    if arr.data.ndim() != 3 {
        anyhow::bail!(
            "volume: ndarray 输入必须是 3D 数组 (nz, ny, nx)，当前 {}D",
            arr.data.ndim()
        );
    }
    let sh = arr.data.shape();
    let (nz, ny, nx) = (sh[0], sh[1], sh[2]);
    let mut out = Vec::with_capacity(nz * ny * nx);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                out.push(arr.data[[iz, iy, ix]]);
            }
        }
    }
    Ok((nx, ny, nz, out))
}

#[allow(clippy::too_many_arguments)]
fn pack_volume_field_3d(
    nx: usize,
    ny: usize,
    nz: usize,
    density: &[f64],
    emission: Option<&[f64]>,
    explicit_range: Option<(f64, f64)>,
    cmap: &str,
    opacity: f64,
    emission_scale: f64,
) -> VolumeField3D {
    let total = nx * ny * nz;
    let dual_channel = emission.is_some();
    let diverging = !dual_channel && tutorlang_ir::colormap_is_diverging(cmap);

    let (d_min, d_max, abs_max) = if let Some((a, b)) = explicit_range {
        (a.min(b), a.max(b), a.abs().max(b.abs()).max(1e-6))
    } else {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut amax = 0.0_f64;
        for &v in density.iter().take(total) {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                amax = amax.max(v.abs());
            }
        }
        if !lo.is_finite() {
            (0.0, 1.0, 1.0)
        } else {
            (lo, hi, amax.max(1e-6))
        }
    };
    let d_span = (d_max - d_min).abs().max(1e-6);

    let (e_min, e_span) = if let Some(em) = emission {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in em.iter().take(total) {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if !lo.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, (hi - lo).abs().max(1e-6))
        }
    } else {
        (0.0, 1.0)
    };

    let mut voxels = vec![0u8; total * 4];
    for i in 0..total {
        let raw_d = density.get(i).copied().unwrap_or(0.0);
        let o = i * 4;
        if !raw_d.is_finite() {
            voxels[o + 3] = 255;
            continue;
        }
        if diverging {
            let norm = (raw_d / abs_max).clamp(-1.0, 1.0);
            let mag = (norm.abs() * 255.0).round() as u8;
            let signed_u8 = ((norm * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            voxels[o] = mag;
            voxels[o + 1] = mag;
            voxels[o + 2] = signed_u8;
            voxels[o + 3] = 255;
        } else if let Some(em) = emission {
            let dn = ((raw_d - d_min) / d_span).clamp(0.0, 1.0);
            let raw_e = em.get(i).copied().unwrap_or(0.0);
            let en = if raw_e.is_finite() {
                ((raw_e - e_min) / e_span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            voxels[o] = (dn * 255.0).round() as u8;
            voxels[o + 1] = (en * 255.0).round() as u8;
            voxels[o + 2] = 255;
            voxels[o + 3] = 255;
        } else {
            let dn = ((raw_d - d_min) / d_span).clamp(0.0, 1.0);
            let u = (dn * 255.0).round() as u8;
            voxels[o] = u;
            voxels[o + 1] = u;
            voxels[o + 2] = 255;
            voxels[o + 3] = 255;
        }
    }

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    nx.hash(&mut hasher);
    ny.hash(&mut hasher);
    nz.hash(&mut hasher);
    diverging.hash(&mut hasher);
    dual_channel.hash(&mut hasher);
    voxels.hash(&mut hasher);
    let content_hash = hasher.finish();

    VolumeField3D {
        nx: nx as u32,
        ny: ny as u32,
        nz: nz as u32,
        cmap: cmap.to_owned(),
        opacity: opacity.clamp(0.0, 2.0),
        emission_scale,
        diverging,
        dual_channel,
        content_hash,
        voxels: std::sync::Arc::from(voxels),
        gpu_program: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_volume_field_3d<'v>(
    fn_val: Value<'v>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_range: (f64, f64),
    req_steps: (usize, usize, usize),
    explicit_range: Option<(f64, f64)>,
    cmap: &str,
    opacity: f64,
    emission_scale: f64,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<VolumeField3D> {
    if let Some(arr) = fn_val.downcast_ref::<tutorlang_starlark::NdArrayVal>() {
        let (nx, ny, nz, data) = flatten_ndarray_3d(arr)?;
        return Ok(pack_volume_field_3d(
            nx,
            ny,
            nz,
            &data,
            None,
            explicit_range,
            cmap,
            opacity,
            emission_scale,
        ));
    }
    if let Some(tup) = TupleRef::from_value(fn_val)
        && tup.len() == 2
        && let (Some(a0), Some(a1)) = (
            tup.content()[0].downcast_ref::<tutorlang_starlark::NdArrayVal>(),
            tup.content()[1].downcast_ref::<tutorlang_starlark::NdArrayVal>(),
        )
    {
        let (nx, ny, nz, d0) = flatten_ndarray_3d(a0)?;
        let (nx1, ny1, nz1, d1) = flatten_ndarray_3d(a1)?;
        if (nx, ny, nz) != (nx1, ny1, nz1) {
            anyhow::bail!("volume: 双通道 (density, emission) 数组形状必须一致");
        }
        return Ok(pack_volume_field_3d(
            nx,
            ny,
            nz,
            &d0,
            Some(&d1),
            explicit_range,
            cmap,
            opacity,
            emission_scale,
        ));
    }

    let nx = req_steps.0.clamp(4, 96);
    let ny = req_steps.1.clamp(4, 96);
    let nz = req_steps.2.clamp(4, 96);
    let (x0, x1) = x_range;
    let (y0, y1) = y_range;
    let (z0, z1) = z_range;

    // 路径 1：Native GPU 符号追踪直出 WGSL（零 CPU 体素循环与零 3D 纹理上传）
    #[cfg(not(target_arch = "wasm32"))]
    if fn_val.unpack_str().is_none() {
        let (sym_arena, sx, sy, sz) = tutorlang_starlark::SymFieldVal::new_xyz(eval.heap());
        if let Ok(res) = eval.eval_function(fn_val, &[sx, sy, sz], &[]) {
            let traced = if let Some(sf) = res.downcast_ref::<tutorlang_starlark::SymFieldVal>() {
                Some((sf.id, None))
            } else if let Some(tup) = TupleRef::from_value(res)
                && tup.len() == 2
            {
                let c0 = tup.content()[0];
                let c1 = tup.content()[1];
                let s0 = c0.downcast_ref::<tutorlang_starlark::SymFieldVal>();
                let s1 = c1.downcast_ref::<tutorlang_starlark::SymFieldVal>();
                match (s0, s1) {
                    (Some(a), Some(b)) => Some((a.id, Some(b.id))),
                    (Some(a), None) => value_as_f64(c1).and_then(|v| {
                        sym_arena
                            .lock()
                            .ok()
                            .map(|mut g| (a.id, Some(g.push_const(v))))
                    }),
                    (None, Some(b)) => value_as_f64(c0).and_then(|v| {
                        sym_arena
                            .lock()
                            .ok()
                            .map(|mut g| (g.push_const(v), Some(b.id)))
                    }),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((d_id, e_id)) = traced
                && let Ok(guard) = sym_arena.lock()
            {
                let dual_channel = e_id.is_some();
                let diverging = !dual_channel && tutorlang_ir::colormap_is_diverging(cmap);
                let (wgsl_source, wgsl_hash, consts) =
                    match tutorlang_starlark::compile_sym_field_to_wgsl(&guard, d_id, e_id) {
                        Ok(res) => res,
                        Err(err) => anyhow::bail!("{err}"),
                    };
                let bounds = [x0, x1, y0, y1, z0, z1];
                let exp_rng = explicit_range.map(|(a, b)| [a, b]);
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (nx as u32).hash(&mut h);
                (ny as u32).hash(&mut h);
                (nz as u32).hash(&mut h);
                for b in bounds {
                    b.to_bits().hash(&mut h);
                }
                if let Some([ra, rb]) = exp_rng {
                    1u8.hash(&mut h);
                    ra.to_bits().hash(&mut h);
                    rb.to_bits().hash(&mut h);
                }
                diverging.hash(&mut h);
                dual_channel.hash(&mut h);
                wgsl_hash.hash(&mut h);
                for &c in &consts {
                    c.to_bits().hash(&mut h);
                }
                let content_hash = h.finish();
                return Ok(VolumeField3D {
                    nx: nx as u32,
                    ny: ny as u32,
                    nz: nz as u32,
                    cmap: cmap.to_owned(),
                    opacity: opacity.clamp(0.0, 2.0),
                    emission_scale,
                    diverging,
                    dual_channel,
                    content_hash,
                    voxels: std::sync::Arc::from([]),
                    gpu_program: Some(tutorlang_ir::GpuVolumeProgram {
                        wgsl_source,
                        wgsl_hash,
                        bounds,
                        explicit_range: exp_rng,
                        consts,
                    }),
                });
            }
        }
    }

    let xs: Vec<f64> = (0..nx)
        .map(|i| x0 + (x1 - x0) * ((i as f64 + 0.5) / nx as f64))
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|i| y0 + (y1 - y0) * ((i as f64 + 0.5) / ny as f64))
        .collect();
    let zs: Vec<f64> = (0..nz)
        .map(|i| z0 + (z1 - z0) * ((i as f64 + 0.5) / nz as f64))
        .collect();

    if let Some(expr_str) = fn_val.unpack_str() {
        let compiled = tutorlang_starlark::compile_expr_str_to_sym_rule(
            expr_str,
            &[],
            SymRuleMode::StaticField,
        )
        .map_err(|e| anyhow::anyhow!("volume 表达式编译失败: {e}"))?;
        let mut buf = Vec::with_capacity(nx * ny * nz);
        let mut vals = Vec::with_capacity(compiled.nodes.len());
        for &zv in &zs {
            for &yv in &ys {
                for &xv in &xs {
                    buf.push(tutorlang_starlark::eval_sym_scalar_f64(
                        &compiled,
                        &[],
                        &[],
                        [xv, yv, zv],
                        0.0,
                        &mut vals,
                    ));
                }
            }
        }
        return Ok(pack_volume_field_3d(
            nx,
            ny,
            nz,
            &buf,
            None,
            explicit_range,
            cmap,
            opacity,
            emission_scale,
        ));
    }

    let x_nd = tutorlang_starlark::NdArrayVal::from_shape_vec(&[1, 1, nx], xs.clone())?;
    let y_nd = tutorlang_starlark::NdArrayVal::from_shape_vec(&[1, ny, 1], ys.clone())?;
    let z_nd = tutorlang_starlark::NdArrayVal::from_shape_vec(&[nz, 1, 1], zs.clone())?;
    let x_v = eval.heap().alloc(x_nd);
    let y_v = eval.heap().alloc(y_nd);
    let z_v = eval.heap().alloc(z_nd);
    if let Ok(res) = eval.eval_function(fn_val, &[x_v, y_v, z_v], &[]) {
        if let Some(arr) = res.downcast_ref::<tutorlang_starlark::NdArrayVal>()
            && arr.data.ndim() == 3
            && arr.data.shape() == [nz, ny, nx]
        {
            let (_, _, _, data) = flatten_ndarray_3d(arr)?;
            return Ok(pack_volume_field_3d(
                nx,
                ny,
                nz,
                &data,
                None,
                explicit_range,
                cmap,
                opacity,
                emission_scale,
            ));
        }
        if let Some(tup) = TupleRef::from_value(res)
            && tup.len() == 2
            && let (Some(a0), Some(a1)) = (
                tup.content()[0].downcast_ref::<tutorlang_starlark::NdArrayVal>(),
                tup.content()[1].downcast_ref::<tutorlang_starlark::NdArrayVal>(),
            )
            && a0.data.ndim() == 3
            && a1.data.ndim() == 3
            && a0.data.shape() == [nz, ny, nx]
            && a1.data.shape() == [nz, ny, nx]
        {
            let (_, _, _, d0) = flatten_ndarray_3d(a0)?;
            let (_, _, _, d1) = flatten_ndarray_3d(a1)?;
            return Ok(pack_volume_field_3d(
                nx,
                ny,
                nz,
                &d0,
                Some(&d1),
                explicit_range,
                cmap,
                opacity,
                emission_scale,
            ));
        }
    }

    let snx = nx.min(24);
    let sny = ny.min(24);
    let snz = nz.min(24);
    let mut d_buf = Vec::with_capacity(snx * sny * snz);
    let mut e_buf: Option<Vec<f64>> = None;
    for iz in 0..snz {
        let zv = z0 + (z1 - z0) * ((iz as f64 + 0.5) / snz as f64);
        for iy in 0..sny {
            let yv = y0 + (y1 - y0) * ((iy as f64 + 0.5) / sny as f64);
            for ix in 0..snx {
                let xv = x0 + (x1 - x0) * ((ix as f64 + 0.5) / snx as f64);
                let xa = eval.heap().alloc(xv);
                let ya = eval.heap().alloc(yv);
                let za = eval.heap().alloc(zv);
                match eval.eval_function(fn_val, &[xa, ya, za], &[]) {
                    Ok(v) => {
                        if let Some(tup) = TupleRef::from_value(v)
                            && tup.len() == 2
                        {
                            let dv = value_as_f64(tup.content()[0]).unwrap_or(0.0);
                            let ev = value_as_f64(tup.content()[1]).unwrap_or(0.0);
                            if e_buf.is_none() {
                                e_buf = Some(vec![0.0; d_buf.len()]);
                            }
                            d_buf.push(dv);
                            if let Some(eb) = e_buf.as_mut() {
                                eb.push(ev);
                            }
                        } else {
                            let dv = value_as_f64(v).unwrap_or(0.0);
                            d_buf.push(dv);
                            if let Some(eb) = e_buf.as_mut() {
                                eb.push(dv);
                            }
                        }
                    }
                    Err(_) => {
                        d_buf.push(0.0);
                        if let Some(eb) = e_buf.as_mut() {
                            eb.push(0.0);
                        }
                    }
                }
            }
        }
    }
    Ok(pack_volume_field_3d(
        snx,
        sny,
        snz,
        &d_buf,
        e_buf.as_deref(),
        explicit_range,
        cmap,
        opacity,
        emission_scale,
    ))
}

// =============================================================================
// 6. 顶级全小写纯值构造器：`region` / `solid` / `heatmap` / `volume`
// =============================================================================

#[starlark_module]
pub fn register_field_globals(builder: &mut GlobalsBuilder) {
    /// 声明连续网格场的空间区域参数覆盖：`region(geom, inv_n2=...)`。
    fn region<'v>(
        geom: Value<'v>,
        #[starlark(kwargs)] kwargs: starlark::values::dict::UnpackDictEntries<&str, Value<'v>>,
    ) -> anyhow::Result<FieldRegionVal> {
        let obstacle = geom_to_obstacle(geom, "region")?;
        let mut values = Vec::with_capacity(kwargs.entries.len());
        for (k, v) in kwargs.entries {
            let num = value_as_f64(v)
                .ok_or_else(|| anyhow::anyhow!("region: 参数 {k} 必须是有限数值"))?;
            values.push((k.to_owned(), num));
        }
        Ok(FieldRegionVal {
            spec: FieldRegionSpec { obstacle, values },
        })
    }

    /// 声明连续网格场的固壁边界：`solid(geom, u=0.0, v=0.0)`。
    fn solid<'v>(
        geom: Value<'v>,
        #[starlark(kwargs)] kwargs: starlark::values::dict::UnpackDictEntries<&str, Value<'v>>,
    ) -> anyhow::Result<FieldSolidVal> {
        let obstacle = geom_to_obstacle(geom, "solid")?;
        let mut values = Vec::with_capacity(kwargs.entries.len());
        for (k, v) in kwargs.entries {
            let num =
                value_as_f64(v).ok_or_else(|| anyhow::anyhow!("solid: 参数 {k} 必须是有限数值"))?;
            values.push((k.to_owned(), num));
        }
        Ok(FieldSolidVal {
            spec: FieldSolidSpec { obstacle, values },
        })
    }

    /// 二维热图纯值构造器：`heatmap(field.v, cmap="magma", range=(0, 1))` 或静态 `heatmap(fn=..., x=..., y=...)`。
    #[allow(clippy::too_many_arguments)]
    fn heatmap<'v>(
        source: Option<Value<'v>>,
        #[starlark(require = named)] r#fn: Option<Value<'v>>,
        #[starlark(require = named)] x: Option<Value<'v>>,
        #[starlark(require = named)] y: Option<Value<'v>>,
        #[starlark(require = named)] steps: Option<Value<'v>>,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] range: Option<Value<'v>>,
        #[starlark(require = named)] slice: Option<Value<'v>>,
        #[starlark(require = named)] portal_label: Option<&str>,
        #[starlark(require = named)] opacity: Option<NumArg>,
        #[starlark(require = named)] key: Option<KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let cm = cmap.unwrap_or("magma");
        if !tutorlang_ir::is_valid_colormap(cm) {
            anyhow::bail!(
                "heatmap: 不支持的 cmap=\"{cm}\"（合法值：{}）",
                tutorlang_ir::VALID_COLORMAPS.join(" / ")
            );
        }
        let heap = eval.heap();
        let range_opt = unpack_opt_range(range, "range", heap)?;
        let slice_opt = match slice {
            Some(sv) if !sv.is_none() => Some(unpack_slice_spec(sv, heap)?),
            _ => None,
        };
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };

        if let Some(src) = source
            && let Some(ef) = src.downcast_ref::<tutorlang_starlark::SymExtFieldVal>()
            && ef.is_grid
        {
            return make_geom_val(
                GeomDim::Only2D,
                "heatmap",
                [0.0, 0.0, 0.0],
                meta,
                NodeGeom::FieldProjection {
                    state_id: ef.state_id.clone(),
                    channel: ef.channel_name.clone(),
                    vec_channels: None,
                    projection: FieldProjectionKind::Heatmap,
                    bounds: ef.bounds,
                    bounds_z: ef.bounds_z,
                    cmap: cm.to_owned(),
                    range: range_opt,
                    slice: slice_opt,
                    portal_label: portal_label.map(str::to_owned),
                },
                Vec::new(),
                heap,
            );
        }
        if let Some(src) = source
            && let Some(ps) = src.downcast_ref::<crate::plan_dsl::PlanStateVal>()
            && let tutorlang_ir::DomainDeclSpec::Grid {
                dims,
                bounds_min,
                bounds_max,
                ..
            } = &ps.domain
        {
            let ch_name = if ps.channels.iter().any(|c| c.name == "vel")
                || (ps.channels.iter().any(|c| c.name == "vx")
                    && ps.channels.iter().any(|c| c.name == "vy"))
            {
                "speed".to_owned()
            } else {
                ps.channels
                    .first()
                    .map(|c| c.name.clone())
                    .unwrap_or_else(|| "u".to_owned())
            };
            let bounds = [bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]];
            let bounds_z = if dims[2] > 1 {
                Some([bounds_min[2], bounds_max[2]])
            } else {
                None
            };
            return make_geom_val(
                GeomDim::Only2D,
                "heatmap",
                [0.0, 0.0, 0.0],
                meta,
                NodeGeom::FieldProjection {
                    state_id: ps.state_id.clone(),
                    channel: ch_name,
                    vec_channels: None,
                    projection: FieldProjectionKind::Heatmap,
                    bounds,
                    bounds_z,
                    cmap: cm.to_owned(),
                    range: range_opt,
                    slice: slice_opt,
                    portal_label: portal_label.map(str::to_owned),
                },
                Vec::new(),
                heap,
            );
        }

        let fn_val = r#fn.or(source).ok_or_else(|| {
            anyhow::anyhow!("heatmap: 必须传入场通道引用（如 chem.v）或 fn= 函数/二维数组")
        })?;
        let (x0, x1) = unpack_range_arg(x, (-3.0, 3.0), "x", heap)?;
        let (y0, y1) = unpack_range_arg(y, (-3.0, 3.0), "y", heap)?;
        let (nx, ny, vals, vmin, vmax) =
            if let Some(arr) = fn_val.downcast_ref::<tutorlang_starlark::NdArrayVal>() {
                let shape = arr.data.shape();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    anyhow::bail!("heatmap: 传入的 ndarray 必须是二维非空网格 (ny, nx)");
                }
                let ny = shape[0];
                let nx = shape[1];
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                let mut vals = Vec::with_capacity(nx * ny);
                for &v in arr.data.iter() {
                    if v.is_finite() {
                        vmin = vmin.min(v);
                        vmax = vmax.max(v);
                    }
                    vals.push(v);
                }
                (nx, ny, vals, vmin, vmax)
            } else {
                let (nx, ny) = unpack_steps_2d(steps, (96, 96), heap)?;
                // 优先走统一 SSA 路径（字符串表达式或可符号追踪的 lambda），避免逐像素进入 Starlark VM
                let ssa_rule: Option<CompiledSymRule> = if let Some(expr_s) = fn_val.unpack_str() {
                    Some(
                        tutorlang_starlark::compile_expr_str_to_sym_rule(
                            expr_s,
                            &[],
                            SymRuleMode::StaticField,
                        )
                        .map_err(|e| anyhow::anyhow!("heatmap 表达式编译失败: {e}"))?,
                    )
                } else {
                    let (arena, sx, sy, _) = SymFieldVal::new_xyz(eval.heap());
                    eval.eval_function(fn_val, &[sx, sy], &[])
                        .ok()
                        .and_then(|out| {
                            let guard = arena.lock().ok()?;
                            if guard.poisoned_bool.is_some() {
                                return None;
                            }
                            let uid = if let Some(sf) = out.downcast_ref::<SymFieldVal>() {
                                sf.id
                            } else {
                                return None;
                            };
                            Some(CompiledSymRule {
                                mode: SymRuleMode::StaticField,
                                channel_names: Vec::new(),
                                param_names: Vec::new(),
                                nodes: guard.nodes.clone(),
                                consts_f64: guard.consts_f64.clone(),
                                consts: guard.consts.clone(),
                                update_ids: vec![Some(uid)],
                                ext_resources: guard.ext_resources.clone(),
                                param_bindings: guard.param_bindings.clone(),
                            })
                        })
                };
                let mut vals = Vec::with_capacity(nx * ny);
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                if let Some(ref rule) = ssa_rule {
                    let mut scratch = Vec::with_capacity(rule.nodes.len());
                    for iy in 0..ny {
                        let yv = y1 - (y1 - y0) * ((iy as f64 + 0.5) / ny as f64);
                        for ix in 0..nx {
                            let xv = x0 + (x1 - x0) * ((ix as f64 + 0.5) / nx as f64);
                            let v = tutorlang_starlark::eval_sym_scalar_f64(
                                rule,
                                &[],
                                &[],
                                [xv, yv, 0.0],
                                0.0,
                                &mut scratch,
                            );
                            if v.is_finite() {
                                vmin = vmin.min(v);
                                vmax = vmax.max(v);
                            }
                            vals.push(v);
                        }
                    }
                } else {
                    for iy in 0..ny {
                        let yv = y1 - (y1 - y0) * ((iy as f64 + 0.5) / ny as f64);
                        for ix in 0..nx {
                            let xv = x0 + (x1 - x0) * ((ix as f64 + 0.5) / nx as f64);
                            let xa = eval.heap().alloc(xv);
                            let ya = eval.heap().alloc(yv);
                            let out = eval
                                .eval_function(fn_val, &[xa, ya], &[])
                                .map_err(|e| anyhow::anyhow!("heatmap(fn=...) 求值失败: {e}"))?;
                            let v = value_as_f64(out).unwrap_or(0.0);
                            if v.is_finite() {
                                vmin = vmin.min(v);
                                vmax = vmax.max(v);
                            }
                            vals.push(v);
                        }
                    }
                }
                (nx, ny, vals, vmin, vmax)
            };
        let (r0, r1) = range_opt.map(|r| (r[0], r[1])).unwrap_or_else(|| {
            if vmin.is_finite() && vmax.is_finite() {
                (vmin, vmax)
            } else {
                (0.0, 1.0)
            }
        });
        let span = (r1 - r0).abs().max(1e-6);
        let op = opacity.map(|o| o.0).unwrap_or(1.0).clamp(0.0, 1.0);
        let mut rgba = Vec::with_capacity(nx * ny * 4);
        for v in vals {
            let t = ((v - r0) / span).clamp(0.0, 1.0);
            let c = tutorlang_ir::sample_scalar_colormap(cm, t, op);
            rgba.extend_from_slice(&c);
        }
        make_geom_val(
            GeomDim::Only2D,
            "heatmap",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::Field {
                bounds: [x0, x1, y0, y1],
                bounds_z: None,
                width: nx as u32,
                height: ny as u32,
                rgba,
                volume: None,
            },
            Vec::new(),
            eval.heap(),
        )
    }

    /// 三维体渲染纯值构造器：`volume(field.rho, cmap=..., opacity=...)` 或静态 `volume(fn=..., x=..., y=..., z=..., steps=...)`。
    #[allow(clippy::too_many_arguments)]
    fn volume<'v>(
        source: Option<Value<'v>>,
        #[starlark(require = named)] r#fn: Option<Value<'v>>,
        #[starlark(require = named)] x: Option<Value<'v>>,
        #[starlark(require = named)] y: Option<Value<'v>>,
        #[starlark(require = named)] z: Option<Value<'v>>,
        #[starlark(require = named)] steps: Option<Value<'v>>,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] range: Option<Value<'v>>,
        #[starlark(require = named)] opacity: Option<Value<'v>>,
        #[starlark(require = named)] key: Option<KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Value<'v>> {
        let cm = cmap.unwrap_or("inferno");
        if !tutorlang_ir::is_valid_colormap(cm) {
            anyhow::bail!(
                "volume: 不支持的 cmap=\"{cm}\"（合法值：{}）",
                tutorlang_ir::VALID_COLORMAPS.join(" / ")
            );
        }
        let (op_val, em_scale) = unpack_volume_opacity(opacity)?;
        let heap = eval.heap();
        let range_opt = unpack_opt_range(range, "range", heap)?;
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity: Some(NumArg(op_val)),
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };

        if let Some(src) = source
            && let Some(ef) = src.downcast_ref::<tutorlang_starlark::SymExtFieldVal>()
            && ef.is_grid
        {
            return make_geom_val(
                GeomDim::Only3D,
                "volume",
                [0.0, 0.0, 0.0],
                meta,
                NodeGeom::FieldProjection {
                    state_id: ef.state_id.clone(),
                    channel: ef.channel_name.clone(),
                    vec_channels: None,
                    projection: FieldProjectionKind::Volume {
                        emission_scale: em_scale,
                    },
                    bounds: ef.bounds,
                    bounds_z: ef.bounds_z,
                    cmap: cm.to_owned(),
                    range: range_opt,
                    slice: None,
                    portal_label: None,
                },
                Vec::new(),
                heap,
            );
        }

        let fn_val = r#fn
            .or(source)
            .ok_or_else(|| anyhow::anyhow!("volume: 必须传入 3D 场通道引用或 fn= 函数"))?;
        let (x0, x1) = unpack_range_arg(x, (-3.0, 3.0), "x", heap)?;
        let (y0, y1) = unpack_range_arg(y, (-3.0, 3.0), "y", heap)?;
        let (z0, z1) = unpack_range_arg(z, (-3.0, 3.0), "z", heap)?;
        let req_steps = unpack_steps_3d(steps, (48, 48, 48), heap)?;
        let exp_range = range_opt.map(|r| (r[0], r[1]));
        let mut vol = eval_volume_field_3d(
            fn_val,
            (x0, x1),
            (y0, y1),
            (z0, z1),
            req_steps,
            exp_range,
            cm,
            op_val,
            em_scale,
            eval,
        )?;
        if let Some(cache_arc) = crate::dragology::current_vol_cache()
            && let Ok(mut cache) = cache_arc.lock()
        {
            let bounds6 = [x0, x1, y0, y1, z0, z1];
            let cache_key = meta
                .internal_id
                .map(str::to_owned)
                .unwrap_or_else(|| format!("vol::{}", fn_val.to_repr()));
            if let Some(hit) = cache.get(&cache_key)
                && hit.bounds == bounds6
                && hit.steps == req_steps
                && hit.explicit_range == exp_range
                && hit.cmap == cm
                && hit.vol.content_hash == vol.content_hash
            {
                let mut reused = hit.vol.clone();
                reused.opacity = op_val.clamp(0.0, 2.0);
                reused.emission_scale = em_scale;
                vol = reused;
            } else {
                cache.insert(
                    cache_key,
                    crate::dragology::CachedVolume3D {
                        fn_dep_values: Vec::new(),
                        bounds: bounds6,
                        steps: req_steps,
                        explicit_range: exp_range,
                        cmap: cm.to_owned(),
                        vol: vol.clone(),
                    },
                );
            }
        }
        make_geom_val(
            GeomDim::Only3D,
            "volume",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::Field {
                bounds: [x0, x1, y0, y1],
                bounds_z: Some([z0, z1]),
                width: 0,
                height: 0,
                rgba: Vec::new(),
                volume: Some(vol),
            },
            Vec::new(),
            eval.heap(),
        )
    }

    /// 2D/3D 矢量箭头场投影：`arrows(flow, ...)` 或任意分量元组 `arrows((em.Ex, em.Ey[, em.Ez]), ...)`。
    #[allow(clippy::too_many_arguments)]
    fn arrows<'v>(
        #[starlark(require = pos)] source: Value<'v>,
        #[starlark(require = named, default = 8)] step: i32,
        #[starlark(require = named)] scale: Option<NumArg>,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] opacity: Option<NumArg>,
        #[starlark(require = named)] key: Option<KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (state_id, bounds, bounds_z, vec_channels) =
            unpack_vector_field_source(source, "arrows", heap)?;
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        make_geom_val(
            GeomDim::Any,
            "arrows",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::FieldProjection {
                state_id,
                channel: "speed".to_owned(),
                vec_channels,
                projection: FieldProjectionKind::Arrows {
                    step: step.clamp(2, 32) as u32,
                    scale: scale.map(|n| n.0).unwrap_or(1.0).clamp(0.1, 5.0),
                },
                bounds,
                bounds_z,
                cmap: cmap.unwrap_or("magma").to_owned(),
                range: None,
                slice: None,
                portal_label: None,
            },
            Vec::new(),
            heap,
        )
    }

    /// 2D/3D 流线投影：`streamlines(flow, ...)` 或任意分量元组 `streamlines((em.Ex, em.Ey[, em.Ez]), ...)`。
    #[allow(clippy::too_many_arguments)]
    fn streamlines<'v>(
        #[starlark(require = pos)] source: Value<'v>,
        #[starlark(require = named, default = 48)] count: i32,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] opacity: Option<NumArg>,
        #[starlark(require = named)] key: Option<KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (state_id, bounds, bounds_z, vec_channels) =
            unpack_vector_field_source(source, "streamlines", heap)?;
        let cm = cmap.unwrap_or("magma");
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        make_geom_val(
            GeomDim::Any,
            "streamlines",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::FieldProjection {
                state_id,
                channel: "speed".to_owned(),
                vec_channels,
                projection: FieldProjectionKind::Streamlines {
                    count: count.clamp(8, 256) as u32,
                },
                bounds,
                bounds_z,
                cmap: cm.to_owned(),
                range: None,
                slice: None,
                portal_label: None,
            },
            Vec::new(),
            heap,
        )
    }
}

/// 解析 `arrows(...)` / `streamlines(...)` 矢量源：支持 `FieldStateVal`（默认 `vx/vy[/vz]`）或 2/3 元组 `(f.Ex, f.Ey[, f.Ez])`。
#[allow(clippy::type_complexity)]
fn unpack_vector_field_source<'v>(
    source: Value<'v>,
    caller: &str,
    heap: Heap<'v>,
) -> anyhow::Result<(String, [f64; 4], Option<[f64; 2]>, Option<Vec<String>>)> {
    if let Some(ef) = source.downcast_ref::<tutorlang_starlark::SymExtFieldVal>()
        && ef.is_grid
        && ef.arity >= 2
    {
        let mut chs = vec![
            format!("{}.x", ef.channel_name),
            format!("{}.y", ef.channel_name),
        ];
        if ef.arity >= 3 {
            chs.push(format!("{}.z", ef.channel_name));
        }
        return Ok((ef.state_id.clone(), ef.bounds, ef.bounds_z, Some(chs)));
    }
    if let Some(ps) = source.downcast_ref::<crate::plan_dsl::PlanStateVal>()
        && let tutorlang_ir::DomainDeclSpec::Grid {
            dims,
            bounds_min,
            bounds_max,
            ..
        } = &ps.domain
    {
        let bounds = [bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]];
        let bounds_z = if dims[2] > 1 {
            Some([bounds_min[2], bounds_max[2]])
        } else {
            None
        };
        if let Some(vc) = ps
            .channels
            .iter()
            .find(|c| c.name == "vel" && c.kind.arity() >= 2)
        {
            let mut chs = vec!["vel.x".to_owned(), "vel.y".to_owned()];
            if vc.kind.arity() >= 3 {
                chs.push("vel.z".to_owned());
            }
            return Ok((ps.state_id.clone(), bounds, bounds_z, Some(chs)));
        }
        if ps.channels.iter().any(|c| c.name == "vx") && ps.channels.iter().any(|c| c.name == "vy")
        {
            let mut chs = vec!["vx".to_owned(), "vy".to_owned()];
            if ps.channels.iter().any(|c| c.name == "vz") {
                chs.push("vz".to_owned());
            }
            return Ok((ps.state_id.clone(), bounds, bounds_z, Some(chs)));
        }
        anyhow::bail!(
            "{caller}: 传入场 `{}` 缺少速度通道 `vel` 或 `vx`/`vy`；请改传显式通道元组",
            ps.state_id
        );
    }

    let items: Vec<Value<'v>> = source
        .iterate(heap)
        .map_err(|_| {
            anyhow::anyhow!(
                "{caller}: 首参必须是 domain.grid 句柄或 2/3 个同场通道引用元组如 (em.Ex, em.Ey)"
            )
        })?
        .collect();
    if items.len() != 2 && items.len() != 3 {
        anyhow::bail!(
            "{caller}: 矢量通道元组长度必须为 2 或 3，实际为 {}",
            items.len()
        );
    }
    let mut state_id = String::new();
    let mut bounds = [0.0_f64; 4];
    let mut bounds_z = None;
    let mut chs = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let (sid, b, bz, cname) = if let Some(ef) =
            item.downcast_ref::<tutorlang_starlark::SymExtFieldVal>()
            && ef.is_grid
        {
            let name = match ef.component {
                Some(0) => format!("{}.x", ef.channel_name),
                Some(1) => format!("{}.y", ef.channel_name),
                Some(2) => format!("{}.z", ef.channel_name),
                _ => ef.channel_name.clone(),
            };
            (ef.state_id.clone(), ef.bounds, ef.bounds_z, name)
        } else {
            anyhow::bail!(
                "{caller}: 第 {} 个分量必须是场通道引用（如 em.Ex），实际为 {}",
                idx + 1,
                item.get_type()
            );
        };
        if idx == 0 {
            state_id = sid;
            bounds = b;
            bounds_z = bz;
        } else if sid != state_id {
            anyhow::bail!("{caller}: 矢量分量必须来自同一场状态（收到 `{state_id}` 与 `{sid}`）");
        }
        chs.push(cname);
    }
    Ok((state_id, bounds, bounds_z, Some(chs)))
}
