use starlark::environment::GlobalsBuilder;
use starlark::starlark_module;
use starlark::values::{Heap, UnpackValue, Value, ValueLike};

use crate::scene_typed::OptPointArg;
use crate::style_types::{NumArg, Point3Arg};

/// 可选标量参数：接受数值或 `None`（退化/非有限数归一为 `None`），可安全放在位置参数列表中。
#[derive(Clone, Copy, Debug)]
struct OptNumArg(Option<f64>);

impl<'v> UnpackValue<'v> for OptNumArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if value.is_none() {
            return Ok(Some(Self(None)));
        }
        if let Some(n) = NumArg::unpack_value_impl(value)? {
            return Ok(Some(Self(n.0.is_finite().then_some(n.0))));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for OptNumArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(NumArg::starlark_type_repr(), starlark::typing::Ty::none())
    }
}

/// 带维度标记的可选点参数：用于 2D/3D 保维多态（全 2D 输入返回 `(x, y)`，任一 3D 输入返回 `(x, y, z)`）。
#[derive(Clone, Copy, Debug)]
struct DimPoint {
    xyz: [f64; 3],
    is_3d: bool,
}

#[derive(Clone, Copy, Debug)]
struct OptDimPoint(Option<DimPoint>);

impl<'v> UnpackValue<'v> for OptDimPoint {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if value.is_none() {
            return Ok(Some(Self(None)));
        }
        if let Some(g) = value.downcast_ref::<crate::dragology::GeomVal>() {
            let opt = g
                .current_xyz()
                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
                .map(|xyz| DimPoint {
                    xyz,
                    is_3d: xyz[2].abs() > 1e-12,
                });
            return Ok(Some(Self(opt)));
        }
        if let Some(h) = value.downcast_ref::<crate::dragology::DrawHandle>() {
            let opt = h
                .current_xyz()
                .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
                .map(|xyz| DimPoint {
                    xyz,
                    is_3d: xyz[2].abs() > 1e-12,
                });
            return Ok(Some(Self(opt)));
        }
        let is_len3 = starlark::values::tuple::TupleRef::from_value(value)
            .map(|t| t.len() == 3)
            .or_else(|| starlark::values::list::ListRef::from_value(value).map(|l| l.len() == 3))
            .unwrap_or(false);
        if let Some(p) = Point3Arg::unpack_value_impl(value)? {
            let opt = (p.0[0].is_finite() && p.0[1].is_finite() && p.0[2].is_finite()).then_some(
                DimPoint {
                    xyz: p.0,
                    is_3d: is_len3 || p.0[2].abs() > 1e-12,
                },
            );
            return Ok(Some(Self(opt)));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for OptDimPoint {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        OptPointArg::starlark_type_repr()
    }
}

fn alloc_pt<'v>(xyz: [f64; 3], is_3d: bool, heap: Heap<'v>) -> Value<'v> {
    if !xyz[0].is_finite() || !xyz[1].is_finite() || !xyz[2].is_finite() {
        return Value::new_none();
    }
    if is_3d {
        heap.alloc((xyz[0], xyz[1], xyz[2]))
    } else {
        heap.alloc((xyz[0], xyz[1]))
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

fn select_multi_roots<'v>(
    mut roots: Vec<[f64; 3]>,
    is_3d: bool,
    near: Option<OptDimPoint>,
    heap: Heap<'v>,
) -> Value<'v> {
    // 确定性有向序：按 x 主序、y 次序排列
    roots.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    if let Some(OptDimPoint(Some(ref_pt))) = near {
        let best = roots.into_iter().min_by(|a, b| {
            dist3(*a, ref_pt.xyz)
                .partial_cmp(&dist3(*b, ref_pt.xyz))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        return match best {
            Some(pt) => alloc_pt(pt, is_3d, heap),
            None => Value::new_none(),
        };
    }
    let vals: Vec<Value<'v>> = roots
        .into_iter()
        .map(|pt| alloc_pt(pt, is_3d, heap))
        .collect();
    heap.alloc(vals)
}

#[starlark_module]
fn geom_module(builder: &mut GlobalsBuilder) {
    /// 判断几何计算结果是否有效（非 `None`），便于条件标注。
    fn is_defined<'v>(x: Value<'v>) -> anyhow::Result<bool> {
        Ok(!x.is_none())
    }

    /// 两点中点（2D/3D 保维）。
    fn midpoint<'v>(a: OptDimPoint, b: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b)) = (a.0, b.0) else {
            return Ok(Value::new_none());
        };
        Ok(alloc_pt(
            scale3(add3(a.xyz, b.xyz), 0.5),
            a.is_3d || b.is_3d,
            heap,
        ))
    }

    /// 线性插值 `a + (b - a) * t`（2D/3D 保维）。
    fn lerp<'v>(
        a: Value<'v>,
        b: Value<'v>,
        t: OptNumArg,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let Some(t) = t.0 else {
            return Ok(Value::new_none());
        };
        if a.is_none() || b.is_none() {
            return Ok(Value::new_none());
        }
        // 标量线性插值：`lerp(a, b, t)`
        if let (Ok(Some(na)), Ok(Some(nb))) = (
            OptNumArg::unpack_value_impl(a),
            OptNumArg::unpack_value_impl(b),
        ) && let (Some(fa), Some(fb)) = (na.0, nb.0)
        {
            return Ok(heap.alloc(fa + (fb - fa) * t));
        }
        // 2D / 3D 点线性插值：`lerp(P, Q, t)`
        let Some(pa) = OptDimPoint::unpack_value_impl(a)?.and_then(|p| p.0) else {
            anyhow::bail!("lerp: 参数 a 必须是数值或 2D/3D 点");
        };
        let Some(pb) = OptDimPoint::unpack_value_impl(b)?.and_then(|p| p.0) else {
            anyhow::bail!("lerp: 参数 b 必须是数值或 2D/3D 点");
        };
        Ok(alloc_pt(
            add3(pa.xyz, scale3(sub3(pb.xyz, pa.xyz), t)),
            pa.is_3d || pb.is_3d,
            heap,
        ))
    }

    /// 两点欧氏距离（2D/3D）。
    fn dist<'v>(a: OptDimPoint, b: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b)) = (a.0, b.0) else {
            return Ok(Value::new_none());
        };
        let d = dist3(a.xyz, b.xyz);
        if d.is_finite() {
            Ok(heap.alloc(d))
        } else {
            Ok(Value::new_none())
        }
    }

    /// 2D 逆时针 90° 法向量 `(-y, x)`。
    fn perp<'v>(v: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(v) = v.0 else {
            return Ok(Value::new_none());
        };
        Ok(alloc_pt([-v.xyz[1], v.xyz[0], 0.0], false, heap))
    }

    /// 单位向量（2D/3D 保维，零向量返回 `None`）。
    fn unit<'v>(v: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(v) = v.0 else {
            return Ok(Value::new_none());
        };
        let l = len3(v.xyz);
        if l <= 1e-12 {
            return Ok(Value::new_none());
        }
        Ok(alloc_pt(scale3(v.xyz, 1.0 / l), v.is_3d, heap))
    }

    /// 点积（2D/3D）。
    fn dot<'v>(u: OptDimPoint, v: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let (Some(u), Some(v)) = (u.0, v.0) else {
            return Ok(Value::new_none());
        };
        Ok(heap.alloc(dot3(u.xyz, v.xyz)))
    }

    /// 叉积：全 2D 返回标量 `ux*vy - uy*vx`，含 3D 返回三维向量 `(cx, cy, cz)`。
    fn cross<'v>(u: OptDimPoint, v: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let (Some(u), Some(v)) = (u.0, v.0) else {
            return Ok(Value::new_none());
        };
        let c = cross3(u.xyz, v.xyz);
        if u.is_3d || v.is_3d {
            Ok(alloc_pt(c, true, heap))
        } else {
            Ok(heap.alloc(c[2]))
        }
    }

    /// 点 `p` 到直线 `ab` 的垂足（2D/3D 保维；`a == b` 返回 `None`）。
    fn foot<'v>(
        p: OptDimPoint,
        a: OptDimPoint,
        b: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(a), Some(b)) = (p.0, a.0, b.0) else {
            return Ok(Value::new_none());
        };
        let ab = sub3(b.xyz, a.xyz);
        let denom = dot3(ab, ab);
        if denom <= 1e-12 {
            return Ok(Value::new_none());
        }
        let t = dot3(sub3(p.xyz, a.xyz), ab) / denom;
        Ok(alloc_pt(
            add3(a.xyz, scale3(ab, t)),
            p.is_3d || a.is_3d || b.is_3d,
            heap,
        ))
    }

    /// 线段 `ab` 的 2D 垂直平分线，返回 `(中点 M, M + 法向单位向量)`，可直接传给 `v.line(*perp_bisector(A, B))`。
    fn perp_bisector<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b)) = (a.0, b.0) else {
            return Ok(Value::new_none());
        };
        let d = sub3(b.xyz, a.xyz);
        let l = d[0].hypot(d[1]);
        if l <= 1e-12 {
            return Ok(Value::new_none());
        }
        let m = scale3(add3(a.xyz, b.xyz), 0.5);
        let p2 = [m[0] - d[1] / l, m[1] + d[0] / l, 0.0];
        Ok(heap.alloc((alloc_pt(m, false, heap), alloc_pt(p2, false, heap))))
    }

    /// 角 `∠AVB` 的内角平分线上距顶点 `V` 单位长度的一点（2D/3D 保维），可直接用于 `v.ray(V, angle_bisector(A, V, B))`。
    fn angle_bisector<'v>(
        a: OptDimPoint,
        v: OptDimPoint,
        b: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(v), Some(b)) = (a.0, v.0, b.0) else {
            return Ok(Value::new_none());
        };
        let va = sub3(a.xyz, v.xyz);
        let vb = sub3(b.xyz, v.xyz);
        let la = len3(va);
        let lb = len3(vb);
        if la <= 1e-12 || lb <= 1e-12 {
            return Ok(Value::new_none());
        }
        let bis = add3(scale3(va, 1.0 / la), scale3(vb, 1.0 / lb));
        let lbis = len3(bis);
        let dir = if lbis > 1e-9 {
            scale3(bis, 1.0 / lbis)
        } else {
            // 平角 180°：取 2D 法向
            [-va[1] / la, va[0] / la, 0.0]
        };
        Ok(alloc_pt(
            add3(v.xyz, dir),
            a.is_3d || v.is_3d || b.is_3d,
            heap,
        ))
    }

    /// 三角形重心（2D/3D 保维）。
    fn centroid<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let g = [
            (a.xyz[0] + b.xyz[0] + c.xyz[0]) / 3.0,
            (a.xyz[1] + b.xyz[1] + c.xyz[1]) / 3.0,
            (a.xyz[2] + b.xyz[2] + c.xyz[2]) / 3.0,
        ];
        Ok(alloc_pt(g, a.is_3d || b.is_3d || c.is_3d, heap))
    }

    /// 三角形外心（2D/3D 保维；三点共线返回 `None`）。
    fn circumcenter<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let ab = sub3(b.xyz, a.xyz);
        let ac = sub3(c.xyz, a.xyz);
        let n = cross3(ab, ac);
        let n2 = dot3(n, n);
        if n2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let ab2 = dot3(ab, ab);
        let ac2 = dot3(ac, ac);
        let term1 = scale3(cross3(n, ab), ac2);
        let term2 = scale3(cross3(ac, n), ab2);
        let o = add3(a.xyz, scale3(add3(term1, term2), 0.5 / n2));
        Ok(alloc_pt(o, a.is_3d || b.is_3d || c.is_3d, heap))
    }

    /// 三角形外接圆，返回 `(外心, 半径)`；三点共线返回 `None`。
    fn circumcircle<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let ab = sub3(b.xyz, a.xyz);
        let ac = sub3(c.xyz, a.xyz);
        let n = cross3(ab, ac);
        let n2 = dot3(n, n);
        if n2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let ab2 = dot3(ab, ab);
        let ac2 = dot3(ac, ac);
        let o = add3(
            a.xyz,
            scale3(
                add3(scale3(cross3(n, ab), ac2), scale3(cross3(ac, n), ab2)),
                0.5 / n2,
            ),
        );
        let r = dist3(o, a.xyz);
        Ok(heap.alloc((alloc_pt(o, a.is_3d || b.is_3d || c.is_3d, heap), r)))
    }

    /// 三角形内心（2D/3D 保维；退化返回 `None`）。
    fn incenter<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let la = dist3(b.xyz, c.xyz);
        let lb = dist3(c.xyz, a.xyz);
        let lc = dist3(a.xyz, b.xyz);
        let perim = la + lb + lc;
        if perim <= 1e-12 {
            return Ok(Value::new_none());
        }
        let i_pt = scale3(
            add3(
                add3(scale3(a.xyz, la), scale3(b.xyz, lb)),
                scale3(c.xyz, lc),
            ),
            1.0 / perim,
        );
        Ok(alloc_pt(i_pt, a.is_3d || b.is_3d || c.is_3d, heap))
    }

    /// 三角形内切圆，返回 `(内心, 内切半径)`；退化返回 `None`。
    fn incircle<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let la = dist3(b.xyz, c.xyz);
        let lb = dist3(c.xyz, a.xyz);
        let lc = dist3(a.xyz, b.xyz);
        let perim = la + lb + lc;
        let area2 = len3(cross3(sub3(b.xyz, a.xyz), sub3(c.xyz, a.xyz)));
        if perim <= 1e-12 || area2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let i_pt = scale3(
            add3(
                add3(scale3(a.xyz, la), scale3(b.xyz, lb)),
                scale3(c.xyz, lc),
            ),
            1.0 / perim,
        );
        let r = area2 / perim;
        Ok(heap.alloc((alloc_pt(i_pt, a.is_3d || b.is_3d || c.is_3d, heap), r)))
    }

    /// 三角形垂心（2D/3D 保维，利用欧拉线恒等式 `H = A + B + C - 2*O`；三点共线返回 `None`）。
    fn orthocenter<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c)) = (a.0, b.0, c.0) else {
            return Ok(Value::new_none());
        };
        let ab = sub3(b.xyz, a.xyz);
        let ac = sub3(c.xyz, a.xyz);
        let n = cross3(ab, ac);
        let n2 = dot3(n, n);
        if n2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let ab2 = dot3(ab, ab);
        let ac2 = dot3(ac, ac);
        let o = add3(
            a.xyz,
            scale3(
                add3(scale3(cross3(n, ab), ac2), scale3(cross3(ac, n), ab2)),
                0.5 / n2,
            ),
        );
        let h = sub3(add3(add3(a.xyz, b.xyz), c.xyz), scale3(o, 2.0));
        Ok(alloc_pt(h, a.is_3d || b.is_3d || c.is_3d, heap))
    }

    /// 2D 两直线 `ab` 与 `cd` 交点；平行或重合返回 `None`。
    fn intersect_lines<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        c: OptDimPoint,
        d: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c), Some(d)) = (a.0, b.0, c.0, d.0) else {
            return Ok(Value::new_none());
        };
        let r = [b.xyz[0] - a.xyz[0], b.xyz[1] - a.xyz[1]];
        let s = [d.xyz[0] - c.xyz[0], d.xyz[1] - c.xyz[1]];
        let denom = r[0] * s[1] - r[1] * s[0];
        if denom.abs() <= 1e-10 {
            return Ok(Value::new_none());
        }
        let qp = [c.xyz[0] - a.xyz[0], c.xyz[1] - a.xyz[1]];
        let t = (qp[0] * s[1] - qp[1] * s[0]) / denom;
        Ok(alloc_pt(
            [a.xyz[0] + t * r[0], a.xyz[1] + t * r[1], 0.0],
            false,
            heap,
        ))
    }

    /// 2D 直线 `ab` 与圆 `(center, r)` 交点：传 `near=ref` 时返回离 `ref` 最近的单支解（防拖拽分支跳变），否则返回有序列表（0/1/2 个点）。
    fn intersect_line_circle<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        center: OptDimPoint,
        r: OptNumArg,
        #[starlark(require = named)] near: Option<OptDimPoint>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(c), Some(r)) = (a.0, b.0, center.0, r.0.filter(|v| *v > 1e-9))
        else {
            return Ok(select_multi_roots(Vec::new(), false, near, heap));
        };
        let dx = b.xyz[0] - a.xyz[0];
        let dy = b.xyz[1] - a.xyz[1];
        let l2 = dx * dx + dy * dy;
        if l2 <= 1e-12 {
            return Ok(select_multi_roots(Vec::new(), false, near, heap));
        }
        let fx = a.xyz[0] - c.xyz[0];
        let fy = a.xyz[1] - c.xyz[1];
        let b_coef = 2.0 * (fx * dx + fy * dy);
        let c_coef = fx * fx + fy * fy - r * r;
        let disc = b_coef * b_coef - 4.0 * l2 * c_coef;
        let mut roots = Vec::new();
        if disc >= -1e-9 {
            let sd = disc.max(0.0).sqrt();
            let t1 = (-b_coef - sd) / (2.0 * l2);
            let t2 = (-b_coef + sd) / (2.0 * l2);
            roots.push([a.xyz[0] + t1 * dx, a.xyz[1] + t1 * dy, 0.0]);
            if sd > 1e-7 {
                roots.push([a.xyz[0] + t2 * dx, a.xyz[1] + t2 * dy, 0.0]);
            }
        }
        Ok(select_multi_roots(roots, false, near, heap))
    }

    /// 2D 两圆交点：传 `near=ref` 时返回离 `ref` 最近的单支解，否则返回有序列表（0/1/2 个点）。
    fn intersect_circles<'v>(
        c1: OptDimPoint,
        r1: OptNumArg,
        c2: OptDimPoint,
        r2: OptNumArg,
        #[starlark(require = named)] near: Option<OptDimPoint>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(c1), Some(r1), Some(c2), Some(r2)) = (
            c1.0,
            r1.0.filter(|v| *v > 1e-9),
            c2.0,
            r2.0.filter(|v| *v > 1e-9),
        ) else {
            return Ok(select_multi_roots(Vec::new(), false, near, heap));
        };
        let dx = c2.xyz[0] - c1.xyz[0];
        let dy = c2.xyz[1] - c1.xyz[1];
        let d = dx.hypot(dy);
        let mut roots = Vec::new();
        if d > 1e-9 && d <= r1 + r2 + 1e-9 && d >= (r1 - r2).abs() - 1e-9 {
            let a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
            let h2 = (r1 * r1 - a * a).max(0.0);
            let h = h2.sqrt();
            let xm = c1.xyz[0] + a * dx / d;
            let ym = c1.xyz[1] + a * dy / d;
            let rx = -dy * (h / d);
            let ry = dx * (h / d);
            roots.push([xm + rx, ym + ry, 0.0]);
            if h > 1e-7 {
                roots.push([xm - rx, ym - ry, 0.0]);
            }
        }
        Ok(select_multi_roots(roots, false, near, heap))
    }

    /// 圆外点 `p` 到圆 `(center, r)` 的切点：点在圆内返回空列表/`None`，传 `near=ref` 锁定单支切点。
    fn tangent_points<'v>(
        p: OptDimPoint,
        center: OptDimPoint,
        r: OptNumArg,
        #[starlark(require = named)] near: Option<OptDimPoint>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(c), Some(r)) = (p.0, center.0, r.0.filter(|v| *v > 1e-9)) else {
            return Ok(select_multi_roots(Vec::new(), false, near, heap));
        };
        let dx = p.xyz[0] - c.xyz[0];
        let dy = p.xyz[1] - c.xyz[1];
        let d2 = dx * dx + dy * dy;
        let r2 = r * r;
        let mut roots = Vec::new();
        if d2 >= r2 - 1e-9 && d2 > 1e-12 {
            let l = (d2 - r2).max(0.0).sqrt();
            let base_x = c.xyz[0] + r2 * dx / d2;
            let base_y = c.xyz[1] + r2 * dy / d2;
            let off_x = -dy * r * l / d2;
            let off_y = dx * r * l / d2;
            roots.push([base_x + off_x, base_y + off_y, 0.0]);
            if l > 1e-7 {
                roots.push([base_x - off_x, base_y - off_y, 0.0]);
            }
        }
        Ok(select_multi_roots(roots, false, near, heap))
    }

    /// 点 `p` 关于直线 `ab` 的轴对称点（2D/3D 保维）。
    fn reflect<'v>(
        p: OptDimPoint,
        a: OptDimPoint,
        b: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(a), Some(b)) = (p.0, a.0, b.0) else {
            return Ok(Value::new_none());
        };
        let ab = sub3(b.xyz, a.xyz);
        let denom = dot3(ab, ab);
        if denom <= 1e-12 {
            return Ok(Value::new_none());
        }
        let t = dot3(sub3(p.xyz, a.xyz), ab) / denom;
        let f = add3(a.xyz, scale3(ab, t));
        let sym = sub3(scale3(f, 2.0), p.xyz);
        Ok(alloc_pt(sym, p.is_3d || a.is_3d || b.is_3d, heap))
    }

    /// 2D 点 `p` 绕 `center` 逆时针旋转 `angle_rad` 弧度。
    fn rotate<'v>(
        p: OptDimPoint,
        center: OptDimPoint,
        angle_rad: OptNumArg,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(c), Some(ang)) = (p.0, center.0, angle_rad.0) else {
            return Ok(Value::new_none());
        };
        let dx = p.xyz[0] - c.xyz[0];
        let dy = p.xyz[1] - c.xyz[1];
        let (s, cs) = ang.sin_cos();
        Ok(alloc_pt(
            [
                c.xyz[0] + dx * cs - dy * s,
                c.xyz[1] + dx * s + dy * cs,
                0.0,
            ],
            false,
            heap,
        ))
    }

    /// 位似变换：以 `center` 为位似中心将 `p` 缩放 `factor` 倍（2D/3D 保维）。
    fn dilate<'v>(
        p: OptDimPoint,
        center: OptDimPoint,
        factor: OptNumArg,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(c), Some(k)) = (p.0, center.0, factor.0) else {
            return Ok(Value::new_none());
        };
        Ok(alloc_pt(
            add3(c.xyz, scale3(sub3(p.xyz, c.xyz), k)),
            p.is_3d || c.is_3d,
            heap,
        ))
    }

    /// 3D 点 `p` 到平面 `(plane_pt, normal)` 的垂足。
    fn foot_plane<'v>(
        p: OptDimPoint,
        plane_pt: OptDimPoint,
        normal: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p), Some(q), Some(n)) = (p.0, plane_pt.0, normal.0) else {
            return Ok(Value::new_none());
        };
        let n2 = dot3(n.xyz, n.xyz);
        if n2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let t = dot3(sub3(p.xyz, q.xyz), n.xyz) / n2;
        Ok(alloc_pt(sub3(p.xyz, scale3(n.xyz, t)), true, heap))
    }

    /// 3D 直线 `ab` 与平面 `(plane_pt, normal)` 的交点；平行返回 `None`。
    fn intersect_line_plane<'v>(
        a: OptDimPoint,
        b: OptDimPoint,
        plane_pt: OptDimPoint,
        normal: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(a), Some(b), Some(q), Some(n)) = (a.0, b.0, plane_pt.0, normal.0) else {
            return Ok(Value::new_none());
        };
        let dir = sub3(b.xyz, a.xyz);
        let denom = dot3(dir, n.xyz);
        if denom.abs() <= 1e-10 {
            return Ok(Value::new_none());
        }
        let t = dot3(sub3(q.xyz, a.xyz), n.xyz) / denom;
        Ok(alloc_pt(add3(a.xyz, scale3(dir, t)), true, heap))
    }

    /// 3D 两平面 `(p1, n1)` 与 `(p2, n2)` 的交线，返回 `(线上一点, 线上另一点)`；平行返回 `None`。
    fn intersect_planes<'v>(
        p1: OptDimPoint,
        n1: OptDimPoint,
        p2: OptDimPoint,
        n2: OptDimPoint,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(p1), Some(n1), Some(p2), Some(n2)) = (p1.0, n1.0, p2.0, n2.0) else {
            return Ok(Value::new_none());
        };
        let dir = cross3(n1.xyz, n2.xyz);
        let dir2 = dot3(dir, dir);
        if dir2 <= 1e-12 {
            return Ok(Value::new_none());
        }
        let d1 = dot3(n1.xyz, p1.xyz);
        let d2 = dot3(n2.xyz, p2.xyz);
        let pt = scale3(
            add3(
                scale3(cross3(dir, n2.xyz), d1),
                scale3(cross3(n1.xyz, dir), d2),
            ),
            1.0 / dir2,
        );
        let l = dir2.sqrt();
        let pt2 = add3(pt, scale3(dir, 1.0 / l));
        Ok(heap.alloc((alloc_pt(pt, true, heap), alloc_pt(pt2, true, heap))))
    }

    /// 角度转弧度：`deg(60) -> pi / 3`。
    fn deg<'v>(angle_deg: OptNumArg, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(d) = angle_deg.0 else {
            return Ok(Value::new_none());
        };
        Ok(heap.alloc(d.to_radians()))
    }

    /// 弧度转角度：`rad(pi / 3) -> 60.0`。
    fn rad<'v>(angle_rad: OptNumArg, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(r) = angle_rad.0 else {
            return Ok(Value::new_none());
        };
        Ok(heap.alloc(r.to_degrees()))
    }

    /// 2D 极坐标 `(r, theta)` 转欧氏坐标 `(x, y)`（`theta` 为弧度；允许负半径 `r < 0`）。
    fn polar<'v>(r: OptNumArg, theta: OptNumArg, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let (Some(r), Some(th)) = (r.0, theta.0) else {
            return Ok(Value::new_none());
        };
        let (s, c) = th.sin_cos();
        Ok(alloc_pt([r * c, r * s, 0.0], false, heap))
    }

    /// 2D 欧氏点转极坐标 `(r, theta)`，`theta ∈ [0, 2π)`。
    fn to_polar<'v>(p: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(p) = p.0 else {
            return Ok(Value::new_none());
        };
        let r = p.xyz[0].hypot(p.xyz[1]);
        let th = p.xyz[1].atan2(p.xyz[0]).rem_euclid(std::f64::consts::TAU);
        Ok(heap.alloc((r, th)))
    }

    /// 3D 柱坐标 `(r, theta, z)` 转欧氏坐标 `(x, y, z)`。
    fn cylindrical<'v>(
        r: OptNumArg,
        theta: OptNumArg,
        z: OptNumArg,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(r), Some(th), Some(z)) = (r.0, theta.0, z.0) else {
            return Ok(Value::new_none());
        };
        let (s, c) = th.sin_cos();
        Ok(alloc_pt([r * c, r * s, z], true, heap))
    }

    /// 3D 欧氏点转柱坐标 `(r, theta, z)`，`theta ∈ [0, 2π)`。
    fn to_cylindrical<'v>(p: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(p) = p.0 else {
            return Ok(Value::new_none());
        };
        let r = p.xyz[0].hypot(p.xyz[1]);
        let th = p.xyz[1].atan2(p.xyz[0]).rem_euclid(std::f64::consts::TAU);
        Ok(heap.alloc((r, th, p.xyz[2])))
    }

    /// 3D 球坐标 `(r, azim, elev)` 转欧氏坐标 `(x, y, z)`（`azim` 为方位角、`elev` 为仰角，均为弧度）。
    fn spherical<'v>(
        r: OptNumArg,
        azim: OptNumArg,
        elev: OptNumArg,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (Some(r), Some(az), Some(el)) = (r.0, azim.0, elev.0) else {
            return Ok(Value::new_none());
        };
        let (se, ce) = el.sin_cos();
        let (sa, ca) = az.sin_cos();
        Ok(alloc_pt([r * ce * ca, r * ce * sa, r * se], true, heap))
    }

    /// 3D 欧氏点转球坐标 `(r, azim, elev)`（`azim ∈ [0, 2π)`、`elev ∈ [-π/2, π/2]`）。
    fn to_spherical<'v>(p: OptDimPoint, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let Some(p) = p.0 else {
            return Ok(Value::new_none());
        };
        let r = (p.xyz[0] * p.xyz[0] + p.xyz[1] * p.xyz[1] + p.xyz[2] * p.xyz[2]).sqrt();
        let az = p.xyz[1].atan2(p.xyz[0]).rem_euclid(std::f64::consts::TAU);
        let el = if r > 1e-12 {
            (p.xyz[2] / r).clamp(-1.0, 1.0).asin()
        } else {
            0.0
        };
        Ok(heap.alloc((r, az, el)))
    }
}

pub fn register_geom_globals(builder: &mut GlobalsBuilder) {
    geom_module(builder);
}
