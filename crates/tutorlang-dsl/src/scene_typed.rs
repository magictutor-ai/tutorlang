use starlark::environment::GlobalsBuilder;
use starlark::values::{Heap, UnpackValue, Value, ValueLike};
use tutorlang_ir::{NodeGeom, SceneColor, SceneNode, Transform2D};

use crate::dragology::{DrawHandle, GeomDim, GeomVal};
use crate::style_types::{ColorVal, FillArg, KeyArg, NumArg, Point3Arg};

/// 统一 `PointLike` 端点参数：接受 `None`、2D/3D 坐标元组 `(x, y)` / `(x, y, z)` 或 `ScratchNodeHandle`（含退化空句柄）。
/// 任意坐标含 `NaN`/无穷大或收到 `None` 时均归一为 `OptPointArg(None)`，由图元静默跳过发射节点。
#[derive(Clone, Copy, Debug)]
pub struct OptPointArg(pub Option<[f64; 3]>);

impl<'v> UnpackValue<'v> for OptPointArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if value.is_none() {
            return Ok(Some(Self(None)));
        }
        if let Some(g) = value.downcast_ref::<GeomVal>() {
            let xyz = g
                .current_xyz()
                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            return Ok(Some(Self(xyz)));
        }
        if let Some(h) = value.downcast_ref::<DrawHandle>() {
            let xyz = h
                .current_xyz()
                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
            return Ok(Some(Self(xyz)));
        }
        // 拓扑端口锚定：`(geom_or_draw_handle, "top" | "bottom" | "left" | "right" | "center" | ...)`
        if let Some(tup) = starlark::values::tuple::TupleRef::from_value(value)
            && tup.len() == 2
            && let Some(port) = tup.content()[1].unpack_str()
        {
            if let Some(g) = tup.content()[0].downcast_ref::<GeomVal>() {
                let Some(ref node) = g.node else {
                    return Ok(Some(Self(None)));
                };
                let slice = std::slice::from_ref(node);
                let Some(xyz) = tutorlang_ir::resolve_node_world_port(slice, &[0], port) else {
                    anyhow::bail!(
                        "不支持的拓扑端口 \"{port}\"（支持 center/top/bottom/left/right/top_left/top_right/bottom_left/bottom_right）"
                    );
                };
                let finite =
                    (xyz[0].is_finite() && xyz[1].is_finite() && xyz[2].is_finite()).then_some(xyz);
                return Ok(Some(Self(finite)));
            }
            if let Some(h) = tup.content()[0].downcast_ref::<DrawHandle>() {
                if h.primary_path.is_empty() {
                    return Ok(Some(Self(None)));
                }
                let nodes = h
                    .nodes
                    .lock()
                    .map_err(|_| anyhow::anyhow!("解析拓扑端口时锁异常"))?;
                let Some(xyz) =
                    tutorlang_ir::resolve_node_world_port(&nodes, &h.primary_path, port)
                else {
                    anyhow::bail!(
                        "不支持的拓扑端口 \"{port}\"（支持 center/top/bottom/left/right/top_left/top_right/bottom_left/bottom_right）"
                    );
                };
                let finite =
                    (xyz[0].is_finite() && xyz[1].is_finite() && xyz[2].is_finite()).then_some(xyz);
                return Ok(Some(Self(finite)));
            }
        }
        if let Some(p) = Point3Arg::unpack_value_impl(value)? {
            let xyz =
                (p.0[0].is_finite() && p.0[1].is_finite() && p.0[2].is_finite()).then_some(p.0);
            return Ok(Some(Self(xyz)));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for OptPointArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(
            Point3Arg::starlark_type_repr(),
            starlark::typing::Ty::none(),
        )
    }
}

/// 统一 `PointLike` 列表参数（供 `polygon` 使用）：支持坐标元组与点句柄混写；任一顶点退化为 `None` 时整体返回 `None`。
#[derive(Clone, Debug)]
pub struct OptPointsArg(pub Option<Vec<[f64; 3]>>);

impl<'v> UnpackValue<'v> for OptPointsArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if value.is_none() {
            return Ok(Some(Self(None)));
        }
        let Some(items) = starlark::values::list::ListRef::from_value(value) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items.iter() {
            let Some(OptPointArg(opt)) = OptPointArg::unpack_value_impl(item)? else {
                return Ok(None);
            };
            let Some(pt) = opt else {
                return Ok(Some(Self(None)));
            };
            out.push(pt);
        }
        Ok(Some(Self(Some(out))))
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for OptPointsArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::list(OptPointArg::starlark_type_repr())
    }
}

/// 返回退化空几何值（如不存在的交点 `point(at=None)`），`v.draw(...)` 静默跳过，保留 `.on_drag()` / `.style()` 安全空操作。
pub fn empty_geom_val<'v>(dim: GeomDim, heap: Heap<'v>) -> Value<'v> {
    heap.alloc(GeomVal::empty(dim))
}

/// 解包圆参数：支持 `v.circle(at=..., r=...)` 或 `v.circle(spec=circumcircle/incircle(...))`。
pub fn unpack_circle_spec<'v>(
    at: Option<OptPointArg>,
    r_arg: Option<NumArg>,
    spec: Option<Value<'v>>,
) -> anyhow::Result<Option<([f64; 3], f64)>> {
    if let Some(sv) = spec {
        if at.is_some() || r_arg.is_some() {
            anyhow::bail!("circle: `spec=` 与 `at=` / `r=` 互斥，请二选一");
        }
        if sv.is_none() {
            return Ok(None);
        }
        if let Some(tup) = starlark::values::tuple::TupleRef::from_value(sv)
            && tup.len() == 2
            && let Ok(Some(OptPointArg(Some(c)))) = OptPointArg::unpack_value_impl(tup.content()[0])
            && let Ok(Some(NumArg(rad))) = NumArg::unpack_value_impl(tup.content()[1])
        {
            return Ok((rad.is_finite() && rad > 1e-9).then_some((c, rad)));
        }
        anyhow::bail!("circle(spec=...) 需要传入 (center, r) 元组或 None");
    }
    let c = match at {
        Some(at_arg) => match at_arg.0 {
            Some(c) => c,
            None => return Ok(None),
        },
        None => {
            if r_arg.is_none() {
                anyhow::bail!("circle 需要传入 `r=...`（可选 `at=...`）或 `spec=...`");
            }
            [0.0, 0.0, 0.0]
        }
    };
    let Some(rad) = r_arg.map(|n| n.0).filter(|v| v.is_finite() && *v > 1e-9) else {
        return Ok(None);
    };
    Ok(Some((c, rad)))
}

/// 解包直线端点：支持 `v.line(a=..., b=...)` 或 `v.line(spec=perp_bisector/intersect_planes(...))`。
pub fn unpack_line_pair<'v>(
    a: Option<OptPointArg>,
    b: Option<OptPointArg>,
    spec: Option<Value<'v>>,
) -> anyhow::Result<Option<([f64; 3], [f64; 3])>> {
    if let Some(sv) = spec {
        if a.is_some() || b.is_some() {
            anyhow::bail!("line: `spec=` 与 `a=` / `b=` 互斥，请二选一");
        }
        if sv.is_none() {
            return Ok(None);
        }
        if let Some(tup) = starlark::values::tuple::TupleRef::from_value(sv)
            && tup.len() == 2
            && let Ok(Some(OptPointArg(p1))) = OptPointArg::unpack_value_impl(tup.content()[0])
            && let Ok(Some(OptPointArg(p2))) = OptPointArg::unpack_value_impl(tup.content()[1])
        {
            return Ok(p1.zip(p2));
        }
        anyhow::bail!("line(spec=...) 需要传入 (a, b) 元组或 None");
    }
    let (Some(pa), Some(pb)) = (a, b) else {
        anyhow::bail!("line 需要传入 `a=..., b=...` 或 `spec=...`");
    };
    Ok(pa.0.zip(pb.0))
}

/// 强类型长方体尺寸参数：接受标量边长 `NumArg` 或三轴尺寸 `Point3Arg`。
#[derive(Clone, Copy, Debug)]
pub struct BoxSizeArg(pub [f64; 3]);

impl<'v> UnpackValue<'v> for BoxSizeArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(n) = NumArg::unpack_value_impl(value)? {
            return Ok(Some(Self([n.0, n.0, n.0])));
        }
        Ok(Point3Arg::unpack_value_impl(value)?.map(|p| Self(p.0)))
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for BoxSizeArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(
            NumArg::starlark_type_repr(),
            Point3Arg::starlark_type_repr(),
        )
    }
}

/// 所有强类型图元共用的元数据与样式负载（全部经 Starlark 参数签名强类型解包）。
pub struct TypedNodeMeta<'a> {
    pub pos: Option<Point3Arg>,
    pub rot: Option<NumArg>,
    pub scale: Option<NumArg>,
    pub opacity: Option<NumArg>,
    pub color: Option<&'a ColorVal>,
    pub stroke: Option<&'a ColorVal>,
    pub fill: Option<FillArg>,
    pub label: Option<&'a str>,
    pub key: Option<KeyArg>,
    pub internal_id: Option<&'a str>,
}

/// 构造不可变纯几何值 `GeomVal`（零视图副作用，颜色缺省时标记 `auto_color` 供 `v.draw(...)` 按顺序套用教学调色板）。
pub fn make_geom_val<'v>(
    dim: GeomDim,
    default_prefix: &str,
    default_pos: [f64; 3],
    meta: TypedNodeMeta<'_>,
    geom: NodeGeom,
    children: Vec<GeomVal>,
    heap: Heap<'v>,
) -> anyhow::Result<Value<'v>> {
    let explicit_id: Option<String> = match (meta.internal_id, meta.key) {
        (Some(iid), Some(k)) if !iid.contains("__k_") => Some(format!("{iid}__k_{}", k.0)),
        (Some(iid), _) => Some(iid.to_owned()),
        (None, Some(k)) => Some(format!("{default_prefix}__k_{}", k.0)),
        (None, None) => None,
    };
    let geom_id = explicit_id.clone().unwrap_or_else(GeomVal::next_anon_id);
    let pos = meta.pos.map(|p| p.0).unwrap_or(default_pos);
    let rot = meta.rot.map(|n| n.0).unwrap_or(0.0);
    let scale = meta.scale.map(|n| n.0).unwrap_or(1.0);
    let opacity = meta.opacity.map(|n| n.0).unwrap_or(1.0).clamp(0.0, 1.0);
    let is_3d_geom = matches!(
        geom,
        NodeGeom::Plane { .. }
            | NodeGeom::Sphere { .. }
            | NodeGeom::Cylinder { .. }
            | NodeGeom::Cone { .. }
            | NodeGeom::Box3D { .. }
            | NodeGeom::Surface { .. }
            | NodeGeom::Mesh { .. }
    );
    let is_auto_colored = !matches!(
        geom,
        NodeGeom::Group { .. } | NodeGeom::Text { .. } | NodeGeom::TexGroup { .. }
    );
    let has_explicit_fill_color = matches!(meta.fill, Some(crate::style_types::FillArg::Color(_)));
    let explicit_stroke: Option<SceneColor> = meta.stroke.or(meta.color).map(|c| c.0);
    let auto_color = is_auto_colored && explicit_stroke.is_none() && !has_explicit_fill_color;
    let pending_fill = if auto_color { meta.fill } else { None };
    let fill = if auto_color {
        None
    } else {
        match meta.fill {
            Some(arg) => arg.resolve(explicit_stroke, is_3d_geom),
            None => meta.color.map(|c| c.0),
        }
    };

    let node = SceneNode {
        id: geom_id.clone(),
        transform: Transform2D::translate_3d(pos[0], pos[1], pos[2])
            .with_rot(rot)
            .with_scale(scale, scale),
        opacity,
        stroke: explicit_stroke,
        fill,
        label: meta.label.map(str::to_owned),
        geom,
        drag: None,
        emerge_from: None,
    };

    Ok(heap.alloc(GeomVal {
        geom_id,
        explicit_id,
        prefix: default_prefix.to_owned(),
        dim,
        auto_color,
        pending_fill,
        node: Some(node),
        children,
    }))
}

fn collect_group_children<'v>(
    val: Value<'v>,
    out: &mut Vec<GeomVal>,
    dim: &mut GeomDim,
) -> anyhow::Result<()> {
    if val.is_none() {
        return Ok(());
    }
    if let Some(g) = val.downcast_ref::<GeomVal>() {
        *dim = dim.combine(g.dim)?;
        out.push(g.clone());
        return Ok(());
    }
    if let Some(list) = starlark::values::list::ListRef::from_value(val) {
        for item in list.iter() {
            collect_group_children(item, out, dim)?;
        }
        return Ok(());
    }
    if let Some(tup) = starlark::values::tuple::TupleRef::from_value(val) {
        for item in tup.iter() {
            collect_group_children(item, out, dim)?;
        }
        return Ok(());
    }
    anyhow::bail!(
        "group(...) 子元素必须是纯几何值、列表或 None，收到 {}",
        val.get_type()
    )
}

fn eval_fn_or_const<'v>(
    fval: Value<'v>,
    xv: f64,
    ev: &mut starlark::eval::Evaluator<'v, '_, '_>,
) -> f64 {
    if let Some(i) = fval.unpack_i32() {
        return f64::from(i);
    }
    if let Some(fl) = fval.downcast_ref::<starlark::values::float::StarlarkFloat>() {
        return fl.0;
    }
    let x_arg = ev.heap().alloc(xv);
    ev.eval_function(fval, &[x_arg], &[])
        .ok()
        .and_then(|v| {
            v.unpack_i32().map(f64::from).or_else(|| {
                v.downcast_ref::<starlark::values::float::StarlarkFloat>()
                    .map(|f| f.0)
            })
        })
        .unwrap_or(f64::NAN)
}

fn value_as_f64<'v>(v: Value<'v>) -> Option<f64> {
    if let Some(i) = v.unpack_i32() {
        Some(f64::from(i))
    } else if let Some(f) = v.downcast_ref::<starlark::values::float::StarlarkFloat>() {
        Some(f.0)
    } else {
        None
    }
}

pub fn unpack_range_arg<'v>(
    val: Option<Value<'v>>,
    default: (f64, f64),
    name: &str,
    heap: Heap<'v>,
) -> anyhow::Result<(f64, f64)> {
    let Some(v) = val else {
        return Ok(default);
    };
    let items: Vec<Value<'v>> = v
        .iterate(heap)
        .map_err(|e| anyhow::anyhow!("{name} 必须是二元组 (min, max): {e}"))?
        .collect();
    if items.len() != 2 {
        anyhow::bail!("{name} 必须是长度为 2 的区间 (min, max)");
    }
    let lo = value_as_f64(items[0]).ok_or_else(|| anyhow::anyhow!("{name}[0] 必须是数值"))?;
    let hi = value_as_f64(items[1]).ok_or_else(|| anyhow::anyhow!("{name}[1] 必须是数值"))?;
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() < 1e-12 {
        anyhow::bail!("{name} 区间无效: ({lo}, {hi})");
    }
    Ok((lo, hi))
}

pub fn unpack_steps_2d<'v>(
    val: Option<Value<'v>>,
    default: (usize, usize),
    heap: Heap<'v>,
) -> anyhow::Result<(usize, usize)> {
    let Some(v) = val else {
        return Ok(default);
    };
    if let Some(n) = v.unpack_i32() {
        let s = (n.max(2) as usize).min(120);
        return Ok((s, s));
    }
    let items: Vec<Value<'v>> = v
        .iterate(heap)
        .map_err(|e| anyhow::anyhow!("steps 必须是整数或 (nx, ny) 二元组: {e}"))?
        .collect();
    if items.len() != 2 {
        anyhow::bail!("steps 二元组长度必须为 2");
    }
    let nx = items[0]
        .unpack_i32()
        .ok_or_else(|| anyhow::anyhow!("steps[0] 必须是整数"))?
        .clamp(2, 120) as usize;
    let ny = items[1]
        .unpack_i32()
        .ok_or_else(|| anyhow::anyhow!("steps[1] 必须是整数"))?
        .clamp(2, 120) as usize;
    Ok((nx, ny))
}

pub fn unpack_faces_arg<'v>(val: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Vec<Vec<usize>>> {
    let mut faces = Vec::new();
    for face_val in val
        .iterate(heap)
        .map_err(|e| anyhow::anyhow!("faces 必须是面索引列表 [[i0, i1, i2], ...]: {e}"))?
    {
        let mut face = Vec::new();
        for idx_val in face_val
            .iterate(heap)
            .map_err(|e| anyhow::anyhow!("每个 face 必须是顶点索引列表: {e}"))?
        {
            let i = idx_val
                .unpack_i32()
                .ok_or_else(|| anyhow::anyhow!("面顶点索引必须是非负整数"))?;
            if i < 0 {
                anyhow::bail!("面顶点索引不能为负数: {i}");
            }
            face.push(i as usize);
        }
        if face.len() >= 3 {
            faces.push(face);
        }
    }
    Ok(faces)
}

pub fn unpack_point3_value<'v>(v: Value<'v>, heap: Heap<'v>) -> anyhow::Result<[f64; 3]> {
    let items: Vec<Value<'v>> = v
        .iterate(heap)
        .map_err(|e| anyhow::anyhow!("返回值必须是 (x, y) 或 (x, y, z) 坐标: {e}"))?
        .collect();
    if items.len() < 2 || items.len() > 3 {
        anyhow::bail!("坐标返回值长度必须为 2 或 3");
    }
    let x = value_as_f64(items[0]).ok_or_else(|| anyhow::anyhow!("x 必须是数值"))?;
    let y = value_as_f64(items[1]).ok_or_else(|| anyhow::anyhow!("y 必须是数值"))?;
    let z = items
        .get(2)
        .copied()
        .map(|zv| value_as_f64(zv).ok_or_else(|| anyhow::anyhow!("z 必须是数值")))
        .transpose()?
        .unwrap_or(0.0);
    Ok([x, y, z])
}

pub fn unpack_steps_1d(v: Option<Value<'_>>, default: usize) -> anyhow::Result<usize> {
    let Some(val) = v else { return Ok(default) };
    let n = value_as_f64(val)
        .ok_or_else(|| anyhow::anyhow!("steps 必须是正整数"))?
        .round() as i64;
    Ok(n.clamp(8, 1200) as usize)
}

/// 沿采样网格用 Marching Squares 提取 `f(x, y) = 0` 等值线段，并首尾拼接为连续折线列表。
pub fn marching_squares_contours(
    vals: &[Vec<f64>],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> Vec<Vec<[f64; 3]>> {
    let ny = vals.len().saturating_sub(1);
    if ny == 0 {
        return Vec::new();
    }
    let nx = vals[0].len().saturating_sub(1);
    if nx == 0 {
        return Vec::new();
    }
    let dx = (x1 - x0) / nx as f64;
    let dy = (y1 - y0) / ny as f64;
    let interp = |p0: [f64; 2], p1: [f64; 2], v0: f64, v1: f64| -> [f64; 3] {
        let denom = v1 - v0;
        let t = if denom.abs() > 1e-12 {
            (-v0 / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        [
            p0[0] + (p1[0] - p0[0]) * t,
            p0[1] + (p1[1] - p0[1]) * t,
            0.0,
        ]
    };

    let mut segs: Vec<([f64; 3], [f64; 3])> = Vec::new();
    for iy in 0..ny {
        let ya = y0 + iy as f64 * dy;
        let yb = y0 + (iy + 1) as f64 * dy;
        for ix in 0..nx {
            let xa = x0 + ix as f64 * dx;
            let xb = x0 + (ix + 1) as f64 * dx;
            let v00 = vals[iy][ix];
            let v10 = vals[iy][ix + 1];
            let v11 = vals[iy + 1][ix + 1];
            let v01 = vals[iy + 1][ix];
            if !(v00.is_finite() && v10.is_finite() && v11.is_finite() && v01.is_finite()) {
                continue;
            }
            let mask = (usize::from(v00 > 0.0))
                | (usize::from(v10 > 0.0) << 1)
                | (usize::from(v11 > 0.0) << 2)
                | (usize::from(v01 > 0.0) << 3);
            if mask == 0 || mask == 15 {
                continue;
            }
            let e0 = interp([xa, ya], [xb, ya], v00, v10); // bottom
            let e1 = interp([xb, ya], [xb, yb], v10, v11); // right
            let e2 = interp([xb, yb], [xa, yb], v11, v01); // top
            let e3 = interp([xa, yb], [xa, ya], v01, v00); // left
            match mask {
                1 | 14 => segs.push((e3, e0)),
                2 | 13 => segs.push((e0, e1)),
                3 | 12 => segs.push((e3, e1)),
                4 | 11 => segs.push((e1, e2)),
                6 | 9 => segs.push((e0, e2)),
                7 | 8 => segs.push((e2, e3)),
                5 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center > 0.0 {
                        segs.push((e3, e2));
                        segs.push((e0, e1));
                    } else {
                        segs.push((e3, e0));
                        segs.push((e1, e2));
                    }
                }
                10 => {
                    let center = 0.25 * (v00 + v10 + v11 + v01);
                    if center > 0.0 {
                        segs.push((e0, e3));
                        segs.push((e2, e1));
                    } else {
                        segs.push((e0, e1));
                        segs.push((e2, e3));
                    }
                }
                _ => {}
            }
        }
    }

    // 首尾相接拼接为连续折线（支持闭合环与双曲线等多分支）
    let near = |a: [f64; 3], b: [f64; 3]| {
        (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-5 * (dx.hypot(dy)).max(1.0)
    };
    let mut used = vec![false; segs.len()];
    let mut chains: Vec<Vec<[f64; 3]>> = Vec::new();
    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![segs[i].0, segs[i].1];
        loop {
            let mut extended = false;
            let tail = *chain.last().unwrap();
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                if near(tail, segs[j].0) {
                    used[j] = true;
                    chain.push(segs[j].1);
                    extended = true;
                    break;
                } else if near(tail, segs[j].1) {
                    used[j] = true;
                    chain.push(segs[j].0);
                    extended = true;
                    break;
                }
            }
            if !extended {
                break;
            }
        }
        loop {
            let mut extended = false;
            let head = chain[0];
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                if near(head, segs[j].1) {
                    used[j] = true;
                    chain.insert(0, segs[j].0);
                    extended = true;
                    break;
                } else if near(head, segs[j].0) {
                    used[j] = true;
                    chain.insert(0, segs[j].1);
                    extended = true;
                    break;
                }
            }
            if !extended {
                break;
            }
        }
        chains.push(chain);
    }
    chains
}

pub fn marching_squares_region_polys(
    vals: &[Vec<f64>],
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> Vec<Vec<[f64; 3]>> {
    let ny = vals.len().saturating_sub(1);
    if ny == 0 {
        return Vec::new();
    }
    let nx = vals[0].len().saturating_sub(1);
    if nx == 0 {
        return Vec::new();
    }
    let dx = (x1 - x0) / nx as f64;
    let dy = (y1 - y0) / ny as f64;
    let mut polys = Vec::new();
    for iy in 0..ny {
        let ya = y0 + iy as f64 * dy;
        let yb = y0 + (iy + 1) as f64 * dy;
        for ix in 0..nx {
            let xa = x0 + ix as f64 * dx;
            let xb = x0 + (ix + 1) as f64 * dx;
            let corners = [
                ([xa, ya, 0.0], vals[iy][ix]),
                ([xb, ya, 0.0], vals[iy][ix + 1]),
                ([xb, yb, 0.0], vals[iy + 1][ix + 1]),
                ([xa, yb, 0.0], vals[iy + 1][ix]),
            ];
            if !corners.iter().all(|(_, v)| v.is_finite()) {
                continue;
            }
            if corners.iter().all(|(_, v)| *v > 0.0) {
                continue;
            }
            let mut poly = Vec::with_capacity(6);
            for k in 0..4 {
                let (pa, va) = corners[k];
                let (pb, vb) = corners[(k + 1) % 4];
                let in_a = va <= 0.0;
                let in_b = vb <= 0.0;
                if in_a {
                    poly.push(pa);
                }
                if in_a != in_b {
                    let t = (-va / (vb - va)).clamp(0.0, 1.0);
                    poly.push([
                        pa[0] + (pb[0] - pa[0]) * t,
                        pa[1] + (pb[1] - pa[1]) * t,
                        0.0,
                    ]);
                }
            }
            if poly.len() >= 3 {
                polys.push(poly);
            }
        }
    }
    polys
}

/// 注册全部 27 个顶级纯几何值构造器（全小写命名：`point` / `rect` / `circle` / `polar_curve` / `box` / `group` ...）。
pub fn register_geom_constructors(builder: &mut GlobalsBuilder) {
    geom_constructors(builder);
}

#[starlark::starlark_module]
fn geom_constructors(builder: &mut GlobalsBuilder) {
    #[allow(clippy::too_many_arguments)]
    fn group<'v>(
        #[starlark(args)] items: starlark::values::tuple::UnpackTuple<starlark::values::Value<'v>>,
        #[starlark(require = named)] children: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] at: Option<crate::style_types::Point3Arg>,
        #[starlark(require = named)] rot: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] scale: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let mut flat_children = Vec::new();
        let mut dim = crate::dragology::GeomDim::Any;
        for item in items.items {
            crate::scene_typed::collect_group_children(item, &mut flat_children, &mut dim)?;
        }
        if let Some(ch) = children {
            crate::scene_typed::collect_group_children(ch, &mut flat_children, &mut dim)?;
        }
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot,
            scale,
            opacity,
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            dim,
            "grp",
            at.map(|p| p.0).unwrap_or([0.0, 0.0, 0.0]),
            meta,
            tutorlang_ir::NodeGeom::Group {
                children: Vec::new(),
            },
            flat_children,
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn point<'v>(
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] size: Option<&crate::style_types::SizeVal>,
        #[starlark(require = named)] point_style: Option<&crate::style_types::PointStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] trail: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(pt) = at.0 else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let radius = size.map(|s| s.0.point_radius()).unwrap_or(0.16);
        let ps = point_style
            .map(|s| s.0)
            .unwrap_or(tutorlang_ir::PointStyleKind::Point);
        let trail_len: u16 = match trail {
            None => 0,
            Some(v) if v.is_none() => 0,
            Some(v) => {
                if let Some(b) = v.unpack_bool() {
                    if b { 64 } else { 0 }
                } else if let Some(n) = v.unpack_i32() {
                    n.clamp(0, 240) as u16
                } else {
                    anyhow::bail!("v.point(..., trail=...) 仅接受 bool 或整数点数");
                }
            }
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "pt",
            pt,
            meta,
            tutorlang_ir::NodeGeom::Point {
                radius,
                point_style: ps,
                trail: trail_len,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rect<'v>(
        #[starlark(require = named)] at: Option<crate::scene_typed::OptPointArg>,
        #[starlark(require = named)] w: crate::style_types::NumArg,
        #[starlark(require = named)] h: crate::style_types::NumArg,
        #[starlark(require = named)] from_corner: Option<bool>,
        #[starlark(require = named)] rx: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] normal: Option<crate::style_types::Point3Arg>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] rot: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] scale: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let mut c = match at {
            Some(at_arg) => match at_arg.0 {
                Some(pt) => pt,
                None => {
                    return Ok(crate::scene_typed::empty_geom_val(
                        crate::dragology::GeomDim::Any,
                        heap,
                    ));
                }
            },
            None => [0.0, 0.0, 0.0],
        };
        if from_corner.unwrap_or(false) {
            c[0] += w.0 * 0.5;
            c[1] += h.0 * 0.5;
        }
        let stroke_width = weight.map(|wv| wv.0.as_px(2.0)).unwrap_or(2.0);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot,
            scale,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "rect",
            c,
            meta,
            tutorlang_ir::NodeGeom::Rect {
                width: w.0,
                height: h.0,
                rx: rx.map(|n| n.0).unwrap_or(0.0),
                stroke_width,
                line_style: ls,
                normal: normal.map(|p| p.0).unwrap_or([0.0, 0.0, 1.0]),
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn polygon<'v>(
        #[starlark(require = named)] pts: crate::scene_typed::OptPointsArg,
        #[starlark(require = named)] at: Option<crate::style_types::Point3Arg>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] rot: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] scale: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(pts) = pts.0.filter(|v| v.len() >= 3) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let stroke_width = weight.map(|w| w.0.as_px(2.0)).unwrap_or(2.0);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: at,
            rot,
            scale,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "poly",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Polygon {
                points: pts,
                stroke_width,
                line_style: ls,
                is_data_band: false,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn polyline<'v>(
        #[starlark(require = named)] pts: crate::scene_typed::OptPointsArg,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] fade: Option<&str>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(pts) = pts.0.filter(|v| v.len() >= 2) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let fade_kind = match fade.unwrap_or("none") {
            "none" | "" => tutorlang_ir::PolylineFadeKind::None,
            "tail" => tutorlang_ir::PolylineFadeKind::Tail,
            "head" => tutorlang_ir::PolylineFadeKind::Head,
            "both" => tutorlang_ir::PolylineFadeKind::Both,
            other => anyhow::bail!(
                "v.polyline: 不支持的 fade=\"{other}\"，仅支持 \"none\" / \"tail\" / \"head\" / \"both\""
            ),
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "pline",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Polyline {
                points: pts,
                stroke_width,
                line_style: ls,
                fade: fade_kind,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn circle<'v>(
        #[starlark(require = named)] at: Option<crate::scene_typed::OptPointArg>,
        #[starlark(require = named)] r: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] spec: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] normal: Option<crate::style_types::Point3Arg>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some((c, rad)) = crate::scene_typed::unpack_circle_spec(at, r, spec)? else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "circle",
            c,
            meta,
            tutorlang_ir::NodeGeom::Circle {
                radius: rad,
                stroke_width,
                line_style: ls,
                normal: normal.map(|p| p.0).unwrap_or([0.0, 0.0, 1.0]),
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn arc<'v>(
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] r: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] start: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] end: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] sector: Option<bool>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] rot: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] scale: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(c), Some(rad)) = (at.0, r.map(|n| n.0).filter(|v| v.is_finite() && *v > 1e-9))
        else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let stroke_width = weight.map(|w| w.0.as_px(2.0)).unwrap_or(2.0);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot,
            scale,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "arc",
            c,
            meta,
            tutorlang_ir::NodeGeom::Arc {
                radius: rad,
                start_rad: start.map(|n| n.0).unwrap_or(0.0),
                end_rad: end.map(|n| n.0).unwrap_or(std::f64::consts::FRAC_PI_2),
                sector: sector.unwrap_or(false),
                stroke_width,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn segment<'v>(
        #[starlark(require = named)] a: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] b: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] ticks: Option<i32>,
        #[starlark(require = named)] chevrons: Option<i32>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(pa), Some(pb)) = (a.0, b.0) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "seg",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Segment {
                p1: pa,
                p2: pb,
                width,
                arrow: false,
                line_style: ls,
                ticks: ticks.unwrap_or(0).clamp(0, 3) as u8,
                chevrons: chevrons.unwrap_or(0).clamp(0, 3) as u8,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn vector<'v>(
        #[starlark(require = named)] a: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] b: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(pa), Some(pb)) = (a.0, b.0) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let width = weight.map(|w| w.0.as_px(2.8)).unwrap_or(2.8);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "vec",
            pa,
            meta,
            tutorlang_ir::NodeGeom::Segment {
                p1: [0.0, 0.0, 0.0],
                p2: [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]],
                width,
                arrow: true,
                line_style: ls,
                ticks: 0,
                chevrons: 0,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn text<'v>(
        #[starlark(require = named)] text: &str,
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] size: Option<&crate::style_types::SizeVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(pt) = at.0 else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let font_size = size.map(|s| s.0.font_px(14.0)).unwrap_or(14.0);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "txt",
            pt,
            meta,
            tutorlang_ir::NodeGeom::Text {
                content: text.to_owned(),
                font_size,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn tex<'v>(
        #[starlark(require = named)] tex: &str,
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] size: Option<&crate::style_types::SizeVal>,
        #[starlark(require = named)] part: Option<&str>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(pt) = at.0 else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let font_size = size.map(|s| s.0.font_px(16.0)).unwrap_or(16.0);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "tex",
            pt,
            meta,
            tutorlang_ir::NodeGeom::TexGroup {
                part: part.map(str::to_owned),
                tex: tex.to_owned(),
                font_size,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plane<'v>(
        #[starlark(require = named)] pts: crate::scene_typed::OptPointsArg,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(plist) = pts.0 else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Only3D,
                heap,
            ));
        };
        if plist.len() != 3 {
            anyhow::bail!(
                "plane(pts=...) 需要恰好 3 个不共线点，当前收到 {} 个",
                plist.len()
            );
        }
        let (a, b, c) = (plist[0], plist[1], plist[2]);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "plane",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Plane {
                p1: a,
                p2: b,
                p3: c,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn sphere<'v>(
        #[starlark(require = named)] at: Option<crate::scene_typed::OptPointArg>,
        #[starlark(require = named)] r: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let c = match at {
            Some(at_arg) => match at_arg.0 {
                Some(pt) => pt,
                None => {
                    return Ok(crate::scene_typed::empty_geom_val(
                        crate::dragology::GeomDim::Only3D,
                        heap,
                    ));
                }
            },
            None => [0.0, 0.0, 0.0],
        };
        let Some(rad) = r.map(|n| n.0).filter(|v| v.is_finite() && *v > 1e-9) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Only3D,
                heap,
            ));
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "sphere",
            c,
            meta,
            tutorlang_ir::NodeGeom::Sphere { radius: rad },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cylinder<'v>(
        #[starlark(require = named)] a: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] b: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] r: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(b1), Some(b2), Some(rad)) = (
            a.0,
            b.0,
            r.map(|n| n.0).filter(|v| v.is_finite() && *v > 1e-9),
        ) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Only3D,
                heap,
            ));
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "cyl",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Cylinder {
                base1: b1,
                base2: b2,
                radius: rad,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn cone<'v>(
        #[starlark(require = named)] base: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] apex: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] r: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(b), Some(v), Some(rad)) = (
            base.0,
            apex.0,
            r.map(|n| n.0).filter(|x| x.is_finite() && *x > 1e-9),
        ) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Only3D,
                heap,
            ));
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "cone",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Cone {
                base: b,
                vertex: v,
                radius: rad,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn r#box<'v>(
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] size: crate::scene_typed::BoxSizeArg,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some(c) = at.0 else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Only3D,
                heap,
            ));
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "box3d",
            c,
            meta,
            tutorlang_ir::NodeGeom::Box3D { size: size.0 },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn angle<'v>(
        #[starlark(require = named)] a: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] at: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] b: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] marks: Option<i32>,
        #[starlark(require = named)] right_angle: Option<bool>,
        #[starlark(require = named)] reflex: Option<bool>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(pa), Some(pv), Some(pb)) = (a.0, at.0, b.0) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "ang",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Angle {
                points: [pa, pv, pb],
                marks: marks.unwrap_or(1).clamp(1, 3) as u8,
                right_angle,
                reflex: reflex.unwrap_or(false),
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn line<'v>(
        #[starlark(require = named)] a: Option<crate::scene_typed::OptPointArg>,
        #[starlark(require = named)] b: Option<crate::scene_typed::OptPointArg>,
        #[starlark(require = named)] spec: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let Some((pa, pb)) = crate::scene_typed::unpack_line_pair(a, b, spec)? else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|s| s.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "line",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Line {
                p1: pa,
                p2: pb,
                width,
                line_style: ls,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ray<'v>(
        #[starlark(require = named)] a: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] b: crate::scene_typed::OptPointArg,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let (Some(pa), Some(pb)) = (a.0, b.0) else {
            return Ok(crate::scene_typed::empty_geom_val(
                crate::dragology::GeomDim::Any,
                heap,
            ));
        };
        let width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|s| s.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "ray",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Ray {
                origin: pa,
                through: pb,
                width,
                line_style: ls,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn surface<'v>(
        source: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] r#fn: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] x: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] y: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] u: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] v: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] scale: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] range: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        if let Some(src) = source
            && let Some(ef) = src.downcast_ref::<tutorlang_starlark::SymExtFieldVal>()
            && ef.is_grid
        {
            let cm = cmap.unwrap_or("magma");
            if !tutorlang_ir::is_valid_colormap(cm) {
                anyhow::bail!(
                    "surface: 不支持的 cmap=\"{cm}\"（合法值：{}）",
                    tutorlang_ir::VALID_COLORMAPS.join(" / ")
                );
            }
            let range_opt = if let Some(rv) = range
                && !rv.is_none()
            {
                let (a, b) =
                    crate::scene_typed::unpack_range_arg(Some(rv), (0.0, 1.0), "range", heap)?;
                Some([a, b])
            } else {
                None
            };
            let meta = crate::scene_typed::TypedNodeMeta {
                pos: None,
                rot: None,
                scale: None,
                opacity,
                color,
                stroke: None,
                fill,
                label,
                key,
                internal_id: __id,
            };
            return crate::scene_typed::make_geom_val(
                crate::dragology::GeomDim::Only3D,
                "surf",
                [0.0, 0.0, 0.0],
                meta,
                tutorlang_ir::NodeGeom::FieldProjection {
                    state_id: ef.state_id.clone(),
                    channel: ef.channel_name.clone(),
                    vec_channels: None,
                    projection: tutorlang_ir::FieldProjectionKind::Surface {
                        scale: scale.map(|s| s.0).unwrap_or(1.0),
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
        let r#fn = r#fn.or(source).ok_or_else(|| {
            anyhow::anyhow!("surface: 必须传入场通道引用（如 chem.v）或 fn= 函数")
        })?;
        if x.is_some() && u.is_some() {
            anyhow::bail!("surface 不能同时传入 `x=` 与 `u=`，高度场请用 x/y，参数曲面请用 u/v");
        }
        if y.is_some() && v.is_some() {
            anyhow::bail!("surface 不能同时传入 `y=` 与 `v=`，高度场请用 x/y，参数曲面请用 u/v");
        }
        if let Some(cm) = cmap
            && !tutorlang_ir::is_valid_colormap(cm)
        {
            anyhow::bail!(
                "surface: 不支持的 cmap=\"{cm}\"（合法值：{}）",
                tutorlang_ir::VALID_COLORMAPS.join(" / ")
            );
        }
        let is_parametric_args = u.is_some() || v.is_some();
        let (first_arg, first_name) = if u.is_some() { (u, "u") } else { (x, "x") };
        let (second_arg, second_name) = if v.is_some() { (v, "v") } else { (y, "y") };
        let (x0, x1) =
            crate::scene_typed::unpack_range_arg(first_arg, (-3.0, 3.0), first_name, heap)?;
        let (y0, y1) =
            crate::scene_typed::unpack_range_arg(second_arg, (-3.0, 3.0), second_name, heap)?;
        let (nx, ny) = crate::scene_typed::unpack_steps_2d(steps, (28, 28), heap)?;
        let mut grid = Vec::with_capacity(ny + 1);
        let mut scalar_grid = cmap.map(|_| Vec::with_capacity(ny + 1));
        let mut saw_scalar_return = false;
        let mut saw_tuple_return = false;
        for iy in 0..=ny {
            let ty = iy as f64 / ny as f64;
            let yv = y0 + (y1 - y0) * ty;
            let mut row = Vec::with_capacity(nx + 1);
            let mut srow = cmap.map(|_| Vec::with_capacity(nx + 1));
            for ix in 0..=nx {
                let tx = ix as f64 / nx as f64;
                let xv = x0 + (x1 - x0) * tx;
                let x_arg = eval.heap().alloc(xv);
                let y_arg = eval.heap().alloc(yv);
                let out_val = eval
                    .eval_function(r#fn, &[x_arg, y_arg], &[])
                    .map_err(|e| anyhow::anyhow!("surface(fn=...) 求值失败: {e}"))?;
                let (pt, sval) = if let Some(zv) =
                    out_val.unpack_i32().map(f64::from).or_else(|| {
                        out_val
                            .downcast_ref::<starlark::values::float::StarlarkFloat>()
                            .map(|f| f.0)
                    }) {
                    saw_scalar_return = true;
                    ([xv, yv, zv], zv)
                } else if let Ok(p3) = crate::scene_typed::unpack_point3_value(out_val, eval.heap())
                {
                    saw_tuple_return = true;
                    (p3, p3[2])
                } else if let Ok(items) = out_val.iterate(eval.heap()) {
                    let vals: Vec<f64> = items
                        .filter_map(|it| {
                            it.unpack_i32().map(f64::from).or_else(|| {
                                it.downcast_ref::<starlark::values::float::StarlarkFloat>()
                                    .map(|f| f.0)
                            })
                        })
                        .collect();
                    if vals.len() == 4 {
                        saw_tuple_return = true;
                        ([vals[0], vals[1], vals[2]], vals[3])
                    } else {
                        anyhow::bail!(
                            "surface(fn) 必须返回数值 z（高度场）、(x, y, z) 或带标量着色的 (x, y, z, val)"
                        );
                    }
                } else {
                    anyhow::bail!(
                        "surface(fn) 必须返回数值 z（高度场）、(x, y, z) 或带标量着色的 (x, y, z, val)"
                    );
                };
                row.push(pt);
                if let Some(sr) = srow.as_mut() {
                    sr.push(sval);
                }
            }
            grid.push(row);
            if let (Some(sg), Some(sr)) = (scalar_grid.as_mut(), srow) {
                sg.push(sr);
            }
        }
        let is_heightfield = !is_parametric_args && saw_scalar_return && !saw_tuple_return;
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke: None,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "surf",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Surface {
                grid,
                is_heightfield,
                scalars: scalar_grid,
                cmap: cmap.map(str::to_owned),
            },
            Vec::new(),
            eval.heap(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mesh<'v>(
        #[starlark(require = named)] pts: crate::style_types::PointsArg,
        #[starlark(require = named)] faces: starlark::values::Value<'v>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: starlark::values::Heap<'v>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let stroke_width = weight.map(|w| w.0.as_px(1.6)).unwrap_or(1.6);
        let faces = crate::scene_typed::unpack_faces_arg(faces, heap)?;
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only3D,
            "mesh",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Mesh {
                vertices: pts.0,
                faces,
                stroke_width,
            },
            Vec::new(),
            heap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plot<'v>(
        #[starlark(require = named)] r#fn: starlark::values::Value<'v>,
        #[starlark(require = named)] x: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (x0, x1) = crate::scene_typed::unpack_range_arg(x, (-5.0, 5.0), "x", heap)?;
        let n = crate::scene_typed::unpack_steps_1d(steps, 180)?;
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let mut pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let xv = x0 + (x1 - x0) * (i as f64 / n as f64);
            let x_arg = eval.heap().alloc(xv);
            match eval.eval_function(r#fn, &[x_arg], &[]) {
                Ok(y_val) => {
                    let yv = y_val
                        .unpack_i32()
                        .map(f64::from)
                        .or_else(|| {
                            y_val
                                .downcast_ref::<starlark::values::float::StarlarkFloat>()
                                .map(|f| f.0)
                        })
                        .unwrap_or(f64::NAN);
                    if yv.is_finite() && yv.abs() < 1e5 {
                        pts.push([xv, yv, 0.0]);
                    } else {
                        pts.push([f64::NAN, f64::NAN, 0.0]);
                    }
                }
                // 奇点（如 1/x 在 x=0 除零）自动断笔，不中止整条曲线渲染
                Err(_) => pts.push([f64::NAN, f64::NAN, 0.0]),
            }
        }
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only2D,
            "plot",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Polyline {
                points: pts,
                stroke_width,
                line_style: ls,
                fade: tutorlang_ir::PolylineFadeKind::None,
            },
            Vec::new(),
            eval.heap(),
        )
    }

    /// 2D 极坐标曲线 `r = f(theta)`（默认 `theta=(0, 2*pi)`，底层采样为标准欧氏 `Polyline`，支持负半径）。
    #[allow(clippy::too_many_arguments)]
    fn polar_curve<'v>(
        #[starlark(require = named)] r#fn: starlark::values::Value<'v>,
        #[starlark(require = named)] theta: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (t0, t1) = crate::scene_typed::unpack_range_arg(
            theta,
            (0.0, std::f64::consts::TAU),
            "theta",
            heap,
        )?;
        let n = crate::scene_typed::unpack_steps_1d(steps, 240)?;
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let mut pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let th = t0 + (t1 - t0) * (i as f64 / n as f64);
            let arg = eval.heap().alloc(th);
            match eval.eval_function(r#fn, &[arg], &[]) {
                Ok(r_val) => {
                    let rv = r_val
                        .unpack_i32()
                        .map(f64::from)
                        .or_else(|| {
                            r_val
                                .downcast_ref::<starlark::values::float::StarlarkFloat>()
                                .map(|f| f.0)
                        })
                        .unwrap_or(f64::NAN);
                    if rv.is_finite() && rv.abs() < 1e5 {
                        let (s, c) = th.sin_cos();
                        pts.push([rv * c, rv * s, 0.0]);
                    } else {
                        pts.push([f64::NAN, f64::NAN, 0.0]);
                    }
                }
                Err(_) => pts.push([f64::NAN, f64::NAN, 0.0]),
            }
        }
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only2D,
            "polar",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Polyline {
                points: pts,
                stroke_width,
                line_style: ls,
                fade: tutorlang_ir::PolylineFadeKind::None,
            },
            Vec::new(),
            eval.heap(),
        )
    }

    /// 两曲线中间涂色 `v.fill_between(upper, lower, x=(a, b), fill=..., neg_fill=...)`（定积分/围成面积专用）。
    #[allow(clippy::too_many_arguments)]
    fn fill_between<'v>(
        #[starlark(require = named)] upper: starlark::values::Value<'v>,
        #[starlark(require = named)] lower: starlark::values::Value<'v>,
        #[starlark(require = named)] x: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] neg_fill: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (raw_x0, raw_x1) = crate::scene_typed::unpack_range_arg(x, (-2.0, 2.0), "x", heap)?;
        let (x0, x1) = if raw_x0 <= raw_x1 {
            (raw_x0, raw_x1)
        } else {
            (raw_x1, raw_x0)
        };
        let n = crate::scene_typed::unpack_steps_1d(steps, 120)?;

        let pos_col = match fill {
            Some(crate::style_types::FillArg::Color(c)) => c,
            _ => color
                .map(|c| c.0)
                .unwrap_or(tutorlang_ir::SceneColor::rgba(0.15, 0.39, 0.92, 1.0)),
        };
        let neg_col = neg_fill.map(|c| c.0).unwrap_or(pos_col);
        let op = opacity.map(|o| o.0.clamp(0.0, 1.0)).unwrap_or(0.24);

        // 按符号段（f >= g 与 f < g）分段生成闭合多边形，避免交叉区自交并支持正负面积双色
        let mut children: Vec<tutorlang_ir::SceneNode> = Vec::new();
        let mut cur_sign: Option<bool> = None;
        let mut top_pts: Vec<[f64; 3]> = Vec::new();
        let mut bot_pts: Vec<[f64; 3]> = Vec::new();
        let flush_segment = |children: &mut Vec<tutorlang_ir::SceneNode>,
                             top: &mut Vec<[f64; 3]>,
                             bot: &mut Vec<[f64; 3]>,
                             is_pos: bool| {
            if top.len() >= 2 {
                let mut poly = Vec::with_capacity(top.len() + bot.len());
                poly.extend_from_slice(top);
                poly.extend(bot.iter().rev().copied());
                let idx = children.len();
                children.push(tutorlang_ir::SceneNode {
                    id: format!("fb_{idx}"),
                    transform: tutorlang_ir::Transform2D::default(),
                    opacity: op,
                    stroke: None,
                    fill: Some(if is_pos { pos_col } else { neg_col }),
                    label: None,
                    geom: tutorlang_ir::NodeGeom::Polygon {
                        points: poly,
                        stroke_width: 0.0,
                        line_style: tutorlang_ir::LineStyleKind::Solid,
                        is_data_band: true,
                    },
                    drag: None,
                    emerge_from: None,
                });
            }
            top.clear();
            bot.clear();
        };

        for i in 0..=n {
            let xv = x0 + (x1 - x0) * (i as f64 / n as f64);
            let yu = eval_fn_or_const(upper, xv, eval);
            let yl = eval_fn_or_const(lower, xv, eval);
            if !yu.is_finite() || !yl.is_finite() {
                if let Some(s) = cur_sign.take() {
                    flush_segment(&mut children, &mut top_pts, &mut bot_pts, s);
                }
                continue;
            }
            let is_pos = yu >= yl;
            if let Some(prev_pos) = cur_sign
                && prev_pos != is_pos
            {
                // 插入交点平滑衔接正负两段
                if let (Some(&pt_u), Some(&pt_l)) = (top_pts.last(), bot_pts.last()) {
                    let d0 = pt_u[1] - pt_l[1];
                    let d1 = yu - yl;
                    let frac = if (d0 - d1).abs() > 1e-12 {
                        (d0 / (d0 - d1)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let xc = pt_u[0] + (xv - pt_u[0]) * frac;
                    let yc = pt_u[1] + (yu - pt_u[1]) * frac;
                    top_pts.push([xc, yc, 0.0]);
                    bot_pts.push([xc, yc, 0.0]);
                    flush_segment(&mut children, &mut top_pts, &mut bot_pts, prev_pos);
                    top_pts.push([xc, yc, 0.0]);
                    bot_pts.push([xc, yc, 0.0]);
                } else {
                    flush_segment(&mut children, &mut top_pts, &mut bot_pts, prev_pos);
                }
            }
            cur_sign = Some(is_pos);
            top_pts.push([xv, yu, 0.0]);
            bot_pts.push([xv, yl, 0.0]);
        }
        if let Some(s) = cur_sign {
            flush_segment(&mut children, &mut top_pts, &mut bot_pts, s);
        }

        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity: None,
            color: None,
            stroke: None,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only2D,
            "fill_between",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Group { children },
            Vec::new(),
            eval.heap(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn curve<'v>(
        #[starlark(require = named)] r#fn: starlark::values::Value<'v>,
        #[starlark(require = named)] t: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (t0, t1) =
            crate::scene_typed::unpack_range_arg(t, (0.0, std::f64::consts::TAU), "t", heap)?;
        let n = crate::scene_typed::unpack_steps_1d(steps, 160)?;
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let mut pts = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let tv = t0 + (t1 - t0) * (i as f64 / n as f64);
            let t_arg = eval.heap().alloc(tv);
            let pt_val = eval
                .eval_function(r#fn, &[t_arg], &[])
                .map_err(|e| anyhow::anyhow!("curve(fn=...) 求值失败: {e}"))?;
            let pt = crate::scene_typed::unpack_point3_value(pt_val, eval.heap())?;
            pts.push(pt);
        }
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color,
            stroke,
            fill: None,
            label,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Any,
            "curve",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Polyline {
                points: pts,
                stroke_width,
                line_style: ls,
                fade: tutorlang_ir::PolylineFadeKind::None,
            },
            Vec::new(),
            eval.heap(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn implicit<'v>(
        #[starlark(require = named)] r#fn: starlark::values::Value<'v>,
        #[starlark(require = named)] x: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] y: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (x0, x1) = crate::scene_typed::unpack_range_arg(x, (-5.0, 5.0), "x", heap)?;
        let (y0, y1) = crate::scene_typed::unpack_range_arg(y, (-5.0, 5.0), "y", heap)?;
        let (nx, ny) = crate::scene_typed::unpack_steps_2d(steps, (48, 48), heap)?;
        let stroke_width = weight.map(|w| w.0.as_px(2.5)).unwrap_or(2.5);
        let ls = line_style
            .map(|l| l.0)
            .unwrap_or(tutorlang_ir::LineStyleKind::Solid);
        let mut vals = Vec::with_capacity(ny + 1);
        for iy in 0..=ny {
            let yv = y0 + (y1 - y0) * (iy as f64 / ny as f64);
            let mut row = Vec::with_capacity(nx + 1);
            for ix in 0..=nx {
                let xv = x0 + (x1 - x0) * (ix as f64 / nx as f64);
                let x_arg = eval.heap().alloc(xv);
                let y_arg = eval.heap().alloc(yv);
                let zv = eval
                    .eval_function(r#fn, &[x_arg, y_arg], &[])
                    .ok()
                    .and_then(|v| {
                        v.unpack_i32().map(f64::from).or_else(|| {
                            v.downcast_ref::<starlark::values::float::StarlarkFloat>()
                                .map(|f| f.0)
                        })
                    })
                    .unwrap_or(f64::NAN);
                row.push(zv);
            }
            vals.push(row);
        }
        let chains = crate::scene_typed::marching_squares_contours(&vals, x0, x1, y0, y1);
        let stroke_col = stroke.or(color).map(|c| c.0);
        let op = opacity.map(|n| n.0).unwrap_or(1.0);
        let children: Vec<tutorlang_ir::SceneNode> = chains
            .into_iter()
            .enumerate()
            .map(|(idx, pts)| tutorlang_ir::SceneNode {
                id: format!("__imp_branch_{idx}"),
                transform: tutorlang_ir::Transform2D::default(),
                opacity: 1.0,
                stroke: stroke_col,
                fill: None,
                label: if idx == 0 {
                    label.map(str::to_owned)
                } else {
                    None
                },
                geom: tutorlang_ir::NodeGeom::Polyline {
                    points: pts,
                    stroke_width,
                    line_style: ls,
                    fade: tutorlang_ir::PolylineFadeKind::None,
                },
                drag: None,
                emerge_from: None,
            })
            .collect();
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity: Some(crate::style_types::NumArg(op)),
            color,
            stroke,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only2D,
            "implicit",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Group { children },
            Vec::new(),
            eval.heap(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inequality<'v>(
        #[starlark(require = named)] r#fn: starlark::values::Value<'v>,
        #[starlark(require = named)] x: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] y: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] steps: Option<starlark::values::Value<'v>>,
        #[starlark(require = named)] strict: Option<bool>,
        #[starlark(require = named)] weight: Option<&crate::style_types::WeightVal>,
        #[starlark(require = named)] line_style: Option<&crate::style_types::LineStyleVal>,
        #[starlark(require = named)] color: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] stroke: Option<&crate::style_types::ColorVal>,
        #[starlark(require = named)] fill: Option<crate::style_types::FillArg>,
        #[starlark(require = named)] label: Option<&str>,
        #[starlark(require = named)] opacity: Option<crate::style_types::NumArg>,
        #[starlark(require = named)] key: Option<crate::style_types::KeyArg>,
        #[starlark(require = named)] __id: Option<&str>,
        eval: &mut starlark::eval::Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<starlark::values::Value<'v>> {
        let heap = eval.heap();
        let (x0, x1) = crate::scene_typed::unpack_range_arg(x, (-5.0, 5.0), "x", heap)?;
        let (y0, y1) = crate::scene_typed::unpack_range_arg(y, (-5.0, 5.0), "y", heap)?;
        let (nx, ny) = crate::scene_typed::unpack_steps_2d(steps, (36, 36), heap)?;
        let stroke_width = weight.map(|w| w.0.as_px(2.2)).unwrap_or(2.2);
        let is_strict = strict.unwrap_or(false);
        let ls = line_style.map(|l| l.0).unwrap_or(if is_strict {
            tutorlang_ir::LineStyleKind::Dashed
        } else {
            tutorlang_ir::LineStyleKind::Solid
        });
        let mut vals = Vec::with_capacity(ny + 1);
        for iy in 0..=ny {
            let yv = y0 + (y1 - y0) * (iy as f64 / ny as f64);
            let mut row = Vec::with_capacity(nx + 1);
            for ix in 0..=nx {
                let xv = x0 + (x1 - x0) * (ix as f64 / nx as f64);
                let x_arg = eval.heap().alloc(xv);
                let y_arg = eval.heap().alloc(yv);
                let zv = eval
                    .eval_function(r#fn, &[x_arg, y_arg], &[])
                    .ok()
                    .and_then(|v| {
                        v.unpack_i32().map(f64::from).or_else(|| {
                            v.downcast_ref::<starlark::values::float::StarlarkFloat>()
                                .map(|f| f.0)
                        })
                    })
                    .unwrap_or(f64::NAN);
                row.push(zv);
            }
            vals.push(row);
        }
        let base_col = color
            .or(stroke)
            .map(|c| c.0)
            .unwrap_or_else(|| tutorlang_ir::SceneColor::rgba(0.18, 0.44, 0.70, 1.0));
        let fill_col = match fill {
            Some(f) => f.resolve(Some(base_col), false),
            None => Some(tutorlang_ir::SceneColor::rgba(
                base_col.r, base_col.g, base_col.b, 0.22,
            )),
        };
        let stroke_col = Some(stroke.map(|s| s.0).unwrap_or(base_col));
        let op = opacity.map(|n| n.0).unwrap_or(1.0);

        let mut children = Vec::new();
        if let Some(fc) = fill_col {
            let polys = crate::scene_typed::marching_squares_region_polys(&vals, x0, x1, y0, y1);
            for (idx, pts) in polys.into_iter().enumerate() {
                children.push(tutorlang_ir::SceneNode {
                    id: format!("__ineq_cell_{idx}"),
                    transform: tutorlang_ir::Transform2D::default(),
                    opacity: 1.0,
                    stroke: None,
                    fill: Some(fc),
                    label: None,
                    geom: tutorlang_ir::NodeGeom::Polygon {
                        points: pts,
                        stroke_width: 0.0,
                        line_style: tutorlang_ir::LineStyleKind::Solid,
                        is_data_band: true,
                    },
                    drag: None,
                    emerge_from: None,
                });
            }
        }
        let chains = crate::scene_typed::marching_squares_contours(&vals, x0, x1, y0, y1);
        for (idx, pts) in chains.into_iter().enumerate() {
            children.push(tutorlang_ir::SceneNode {
                id: format!("__ineq_edge_{idx}"),
                transform: tutorlang_ir::Transform2D::default(),
                opacity: 1.0,
                stroke: stroke_col,
                fill: None,
                label: if idx == 0 {
                    label.map(str::to_owned)
                } else {
                    None
                },
                geom: tutorlang_ir::NodeGeom::Polyline {
                    points: pts,
                    stroke_width,
                    line_style: ls,
                    fade: tutorlang_ir::PolylineFadeKind::None,
                },
                drag: None,
                emerge_from: None,
            });
        }
        let meta = crate::scene_typed::TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity: Some(crate::style_types::NumArg(op)),
            color,
            stroke,
            fill: None,
            label: None,
            key,
            internal_id: __id,
        };
        crate::scene_typed::make_geom_val(
            crate::dragology::GeomDim::Only2D,
            "ineq",
            [0.0, 0.0, 0.0],
            meta,
            tutorlang_ir::NodeGeom::Group { children },
            Vec::new(),
            eval.heap(),
        )
    }
}
