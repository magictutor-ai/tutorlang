use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::eval::Evaluator;
use starlark::values::float::StarlarkFloat;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use starlark::{methods_static, starlark_module, starlark_simple_value};
use tutorlang_ir::{
    BodyCouplingRef, BodyDeclSpec, BodyStaticSolidSpec, BodyTelemetryReading, JointDeclSpec,
    JointKindSpec, NodeGeom, SceneColor, SimObstacleSpec,
};

use crate::dragology::{GeomDim, GeomVal};
use crate::field_dsl::{FieldSolidVal, geom_to_obstacle};
use crate::runtime::ctx_mut;
use crate::scene_typed::{TypedNodeMeta, make_geom_val};
use crate::style_types::{ColorVal, FillArg, NumArg};

static NEXT_BODY_ID: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// 1. Starlark 值对象：BodyDecl / JointDecl / JointModule / BodyRef / BodyState
// =============================================================================

/// `body(...)` 返回的刚体声明句柄（携带唯一稳定 `id` 供 `mech[block]` 与 `joint.*` 引用）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct BodyDeclVal {
    #[allocative(skip)]
    pub spec: BodyDeclSpec,
}

impl fmt::Display for BodyDeclVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Body id={} at=({:.2},{:.2},{:.2}) m={:.2}>",
            self.spec.id, self.spec.at[0], self.spec.at[1], self.spec.at[2], self.spec.mass
        )
    }
}

starlark_simple_value!(BodyDeclVal);

#[starlark_value(type = "tutor_body_decl")]
impl<'v> StarlarkValue<'v> for BodyDeclVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "id" => Some(heap.alloc_str(&self.spec.id).to_value()),
            "x" => Some(heap.alloc(self.spec.at[0])),
            "y" => Some(heap.alloc(self.spec.at[1])),
            "z" => Some(heap.alloc(self.spec.at[2])),
            "rot" => Some(heap.alloc(self.spec.rot)),
            "mass" => Some(heap.alloc(self.spec.mass)),
            _ => None,
        }
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "id" | "x" | "y" | "z" | "rot" | "mass")
    }
}

/// `joint.*(...)` 返回的单条关节声明。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct JointDeclVal {
    #[allocative(skip)]
    pub spec: JointDeclSpec,
}

impl fmt::Display for JointDeclVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Joint a={} b={:?} {:?}>",
            self.spec.body_a, self.spec.body_b, self.spec.kind
        )
    }
}

starlark_simple_value!(JointDeclVal);

#[starlark_value(type = "tutor_joint_decl")]
impl<'v> StarlarkValue<'v> for JointDeclVal {}

/// 指向某 `sc.body_state` 内单个刚体的活体引用（由 `mech[block]` 返回）。
///
/// 兼具三重身份：
/// 1. 视图表达式里通过 `.x/.y/.z/.rot/.vx/.vy/.vz/.omega/.fx/.fy/.fz/.tau` 读取当前帧数值（`f64`）；
/// 2. 传给 `sc.particle_state(solids=[mech[piston]])` / `sc.field_state(solids=[mech[wheel]])` 声明跨载体双向耦合；
/// 3. 传给 `.measure(..., on=mech[piston])` 指定受力/冲量测量目标。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct BodyRefVal {
    pub state_id: String,
    pub body_id: String,
    #[allocative(skip)]
    pub reading: BodyTelemetryReading,
}

impl BodyRefVal {
    pub fn coupling_ref(&self) -> BodyCouplingRef {
        BodyCouplingRef {
            body_state_id: self.state_id.clone(),
            body_id: self.body_id.clone(),
        }
    }
}

impl fmt::Display for BodyRefVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<BodyRef {}[{}] pos=({:.2},{:.2})>",
            self.state_id, self.body_id, self.reading.x, self.reading.y
        )
    }
}

starlark_simple_value!(BodyRefVal);

#[starlark_value(type = "tutor_body_ref")]
impl<'v> StarlarkValue<'v> for BodyRefVal {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let v = match attribute {
            "x" => self.reading.x,
            "y" => self.reading.y,
            "z" => self.reading.z,
            "rot" => self.reading.rot,
            "vx" => self.reading.vx,
            "vy" => self.reading.vy,
            "vz" => self.reading.vz,
            "omega" => self.reading.omega,
            "fx" => self.reading.fx,
            "fy" => self.reading.fy,
            "fz" => self.reading.fz,
            "tau" => self.reading.tau,
            _ => return None,
        };
        Some(heap.alloc(v))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(
            attribute,
            "x" | "y" | "z" | "rot" | "vx" | "vy" | "vz" | "omega" | "fx" | "fy" | "fz" | "tau"
        )
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "x".into(),
            "y".into(),
            "z".into(),
            "rot".into(),
            "vx".into(),
            "vy".into(),
            "vz".into(),
            "omega".into(),
            "fx".into(),
            "fy".into(),
            "fz".into(),
            "tau".into(),
        ]
    }
}

fn extract_body_key(index: Value<'_>) -> anyhow::Result<String> {
    if let Some(bd) = index.downcast_ref::<BodyDeclVal>() {
        return Ok(bd.spec.id.clone());
    }
    if let Some(br) = index.downcast_ref::<BodyRefVal>() {
        return Ok(br.body_id.clone());
    }
    anyhow::bail!(
        "刚体索引必须是 body(...) 句柄（不再支持字符串 id），实际为 {}",
        index.get_type()
    );
}

/// 视图 `render(__s, __tel)` 内读取实时刚体遥测的代理对象（通过 `__tel.body("mech", mech)` 注入）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct BodyStateReadingVal {
    pub state_id: String,
    pub is_3d: bool,
    #[allocative(skip)]
    pub readings: HashMap<String, BodyTelemetryReading>,
    #[allocative(skip)]
    pub fallback: HashMap<String, BodyTelemetryReading>,
}

impl fmt::Display for BodyStateReadingVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<BodyStateReading id={}>", self.state_id)
    }
}

starlark_simple_value!(BodyStateReadingVal);

#[starlark_value(type = "tutor_body_state_reading")]
impl<'v> StarlarkValue<'v> for BodyStateReadingVal {
    fn at(&self, index: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let bid = extract_body_key(index).map_err(starlark::Error::new_other)?;
        let reading = self
            .readings
            .get(&bid)
            .or_else(|| self.fallback.get(&bid))
            .copied()
            .unwrap_or_default();
        Ok(heap.alloc(BodyRefVal {
            state_id: self.state_id.clone(),
            body_id: bid,
            reading,
        }))
    }
}

// =============================================================================
// 2. `joint` 模块（joint.pin / slider / rope / gear / spring）
// =============================================================================

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct JointModuleVal;

impl fmt::Display for JointModuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<module joint>")
    }
}

starlark_simple_value!(JointModuleVal);

methods_static!(JOINT_MODULE_METHODS = joint_module_methods);

#[starlark_value(type = "tutor_joint_module")]
impl<'v> StarlarkValue<'v> for JointModuleVal {
    fn get_methods() -> Option<&'static Methods> {
        Some(JOINT_MODULE_METHODS.methods())
    }
}

fn unpack_body_id_arg(val: Value<'_>, name: &str) -> anyhow::Result<(String, [f64; 3])> {
    if let Some(bd) = val.downcast_ref::<BodyDeclVal>() {
        return Ok((bd.spec.id.clone(), bd.spec.at));
    }
    if let Some(br) = val.downcast_ref::<BodyRefVal>() {
        return Ok((
            br.body_id.clone(),
            [br.reading.x, br.reading.y, br.reading.z],
        ));
    }
    anyhow::bail!(
        "joint: 参数 `{name}` 必须是 body(...) 句柄，实际为 {}",
        val.get_type()
    );
}

fn unpack_vec3_opt(val: Option<Value<'_>>, default: [f64; 3]) -> anyhow::Result<[f64; 3]> {
    let Some(v) = val else {
        return Ok(default);
    };
    if v.is_none() {
        return Ok(default);
    }
    unpack_vec3(v)
}

fn unpack_vec3(v: Value<'_>) -> anyhow::Result<[f64; 3]> {
    let elems: Vec<Value<'_>> = if let Some(t) = TupleRef::from_value(v) {
        t.content().to_vec()
    } else if let Some(l) = ListRef::from_value(v) {
        l.content().to_vec()
    } else {
        anyhow::bail!(
            "坐标/向量参数必须是 (x, y) 或 (x, y, z) 元组，实际为 {}",
            v.get_type()
        );
    };
    let get_f = |i: usize| -> anyhow::Result<f64> {
        let Some(x) = elems.get(i) else {
            return Ok(0.0);
        };
        if let Some(n) = x.unpack_i32() {
            return Ok(f64::from(n));
        }
        if let Some(f) = x.downcast_ref::<StarlarkFloat>() {
            return Ok(f.0);
        }
        anyhow::bail!("坐标分量必须是数值，实际为 {}", x.get_type());
    };
    if elems.len() < 2 || elems.len() > 3 {
        anyhow::bail!("坐标/向量长度必须为 2 或 3，实际为 {}", elems.len());
    }
    Ok([
        get_f(0)?,
        get_f(1)?,
        if elems.len() == 3 { get_f(2)? } else { 0.0 },
    ])
}

fn unpack_limits_opt(val: Option<Value<'_>>) -> anyhow::Result<Option<[f64; 2]>> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_none() {
        return Ok(None);
    }
    let elems: Vec<Value<'_>> = if let Some(t) = TupleRef::from_value(v) {
        t.content().to_vec()
    } else if let Some(l) = ListRef::from_value(v) {
        l.content().to_vec()
    } else {
        anyhow::bail!("limits 必须是 (lo, hi) 二元组");
    };
    if elems.len() != 2 {
        anyhow::bail!("limits 长度必须为 2");
    }
    let to_f = |x: Value<'_>| -> anyhow::Result<f64> {
        if let Some(n) = x.unpack_i32() {
            return Ok(f64::from(n));
        }
        if let Some(f) = x.downcast_ref::<StarlarkFloat>() {
            return Ok(f.0);
        }
        anyhow::bail!("limits 边界必须是数值");
    };
    let a = to_f(elems[0])?;
    let b = to_f(elems[1])?;
    Ok(Some([a.min(b), a.max(b)]))
}

#[starlark_module]
fn joint_module_methods(methods: &mut MethodsBuilder) {
    /// 旋转铰链关节：`joint.pin(a, b=None, at=(x, y[, z]), motor=None, max_torque=500.0)`
    fn pin<'v>(
        this: Value<'v>,
        a: Value<'v>,
        b: Option<Value<'v>>,
        at: Option<Value<'v>>,
        motor: Option<NumArg>,
        max_torque: Option<NumArg>,
    ) -> anyhow::Result<JointDeclVal> {
        let _ = this;
        let (body_a, pos_a) = unpack_body_id_arg(a, "a")?;
        let body_b = match b {
            Some(bv) if !bv.is_none() => Some(unpack_body_id_arg(bv, "b")?.0),
            _ => None,
        };
        let anchor = unpack_vec3_opt(at, pos_a)?;
        Ok(JointDeclVal {
            spec: JointDeclSpec {
                body_a,
                body_b,
                kind: JointKindSpec::Pin {
                    at: anchor,
                    motor: motor.map(|m| m.0),
                    max_torque: max_torque.map(|m| m.0).unwrap_or(500.0),
                },
            },
        })
    }

    /// 滑块移动副：`joint.slider(a, b=None, axis=(1.0, 0.0), at=None, limits=None)`
    fn slider<'v>(
        this: Value<'v>,
        a: Value<'v>,
        b: Option<Value<'v>>,
        axis: Option<Value<'v>>,
        at: Option<Value<'v>>,
        limits: Option<Value<'v>>,
    ) -> anyhow::Result<JointDeclVal> {
        let _ = this;
        let (body_a, _) = unpack_body_id_arg(a, "a")?;
        let body_b = match b {
            Some(bv) if !bv.is_none() => Some(unpack_body_id_arg(bv, "b")?.0),
            _ => None,
        };
        let ax = unpack_vec3_opt(axis, [1.0, 0.0, 0.0])?;
        let anchor = match at {
            Some(v) if !v.is_none() => Some(unpack_vec3(v)?),
            _ => None,
        };
        let lim = unpack_limits_opt(limits)?;
        Ok(JointDeclVal {
            spec: JointDeclSpec {
                body_a,
                body_b,
                kind: JointKindSpec::Slider {
                    axis: ax,
                    at: anchor,
                    limits: lim,
                },
            },
        })
    }

    /// 绳索约束：`joint.rope(a, b, at_a=None, at_b=None, length=None)`
    fn rope<'v>(
        this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
        at_a: Option<Value<'v>>,
        at_b: Option<Value<'v>>,
        length: Option<NumArg>,
    ) -> anyhow::Result<JointDeclVal> {
        let _ = this;
        let (body_a, pos_a) = unpack_body_id_arg(a, "a")?;
        let (body_b, pos_b) = unpack_body_id_arg(b, "b")?;
        let pa = unpack_vec3_opt(at_a, pos_a)?;
        let pb = unpack_vec3_opt(at_b, pos_b)?;
        let dist =
            ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
        let max_len = length.map(|l| l.0).unwrap_or(dist.max(0.05));
        Ok(JointDeclVal {
            spec: JointDeclSpec {
                body_a,
                body_b: Some(body_b),
                kind: JointKindSpec::Rope {
                    at_a: pa,
                    at_b: pb,
                    max_len,
                },
            },
        })
    }

    /// 齿轮传动副：`joint.gear(a, b, ratio=1.0)`
    fn gear<'v>(
        this: Value<'v>,
        a: Value<'v>,
        b: Value<'v>,
        ratio: Option<NumArg>,
    ) -> anyhow::Result<JointDeclVal> {
        let _ = this;
        let (body_a, _) = unpack_body_id_arg(a, "a")?;
        let (body_b, _) = unpack_body_id_arg(b, "b")?;
        Ok(JointDeclVal {
            spec: JointDeclSpec {
                body_a,
                body_b: Some(body_b),
                kind: JointKindSpec::Gear {
                    ratio: ratio.map(|r| r.0).unwrap_or(1.0),
                },
            },
        })
    }

    /// 线性弹簧阻尼器：`joint.spring(a, b=None, at_a=None, at_b=None, k=20.0, length=None, damping=0.5)`
    fn spring<'v>(
        this: Value<'v>,
        a: Value<'v>,
        b: Option<Value<'v>>,
        at_a: Option<Value<'v>>,
        at_b: Option<Value<'v>>,
        k: Option<NumArg>,
        length: Option<NumArg>,
        damping: Option<NumArg>,
    ) -> anyhow::Result<JointDeclVal> {
        let _ = this;
        let (body_a, pos_a) = unpack_body_id_arg(a, "a")?;
        let (body_b, pos_b) = match b {
            Some(bv) if !bv.is_none() => {
                let (id, pos) = unpack_body_id_arg(bv, "b")?;
                (Some(id), pos)
            }
            _ => (None, [0.0, 0.0, 0.0]),
        };
        let pa = unpack_vec3_opt(at_a, pos_a)?;
        let pb = unpack_vec3_opt(at_b, pos_b)?;
        let dist =
            ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
        Ok(JointDeclVal {
            spec: JointDeclSpec {
                body_a,
                body_b,
                kind: JointKindSpec::Spring {
                    at_a: pa,
                    at_b: pb,
                    stiffness: k.map(|x| x.0).unwrap_or(20.0),
                    rest_len: length.map(|x| x.0).unwrap_or(dist),
                    damping: damping.map(|x| x.0).unwrap_or(0.5),
                },
            },
        })
    }
}

pub(crate) fn parse_body_solids_list(val: Value<'_>) -> anyhow::Result<Vec<BodyStaticSolidSpec>> {
    let mut out = Vec::new();
    let Some(list) = ListRef::from_value(val) else {
        anyhow::bail!("body_state: solids 必须是列表");
    };
    for item in list.iter() {
        if item.is_none() {
            continue;
        }
        if let Some(fs) = item.downcast_ref::<FieldSolidVal>() {
            let mut friction = 0.35_f64;
            let mut restitution = 0.15_f64;
            for (k, v) in &fs.spec.values {
                if k == "friction" || k == "mu" {
                    friction = (*v).max(0.0);
                } else if k == "restitution" || k == "e" {
                    restitution = v.clamp(0.0, 1.0);
                }
            }
            out.push(BodyStaticSolidSpec {
                obstacle: fs.spec.obstacle.clone(),
                friction,
                restitution,
            });
        } else if item.downcast_ref::<GeomVal>().is_some() {
            let obs = geom_to_obstacle(item, "body_state.solids")?;
            out.push(BodyStaticSolidSpec {
                obstacle: obs,
                friction: 0.35,
                restitution: 0.15,
            });
        } else {
            anyhow::bail!(
                "body_state: solids 元素必须是 solid(geom, friction=...) 或纯几何图元，实际为 {}",
                item.get_type()
            );
        }
    }
    Ok(out)
}

fn collect_body_shapes(
    geom: Value<'_>,
) -> anyhow::Result<(
    Vec<SimObstacleSpec>,
    Option<SceneColor>,
    Option<SceneColor>,
    Option<String>,
)> {
    let mut shapes = Vec::new();
    let mut fill = None;
    let mut stroke = None;
    let mut label = None;

    let mut push_geom = |item: Value<'_>, gv: &GeomVal| -> anyhow::Result<()> {
        if let Some(ref node) = gv.node {
            if fill.is_none() {
                fill = node.fill;
            }
            if stroke.is_none() {
                stroke = node.stroke;
            }
            if label.is_none() {
                label = node.label.clone();
            }
        }
        let obs = geom_to_obstacle(item, "body")?;
        shapes.push(obs);
        Ok(())
    };

    if let Some(gv) = geom.downcast_ref::<GeomVal>() {
        push_geom(geom, gv)?;
    } else if let Some(list) = ListRef::from_value(geom) {
        for item in list.iter() {
            if item.is_none() {
                continue;
            }
            let Some(gv) = item.downcast_ref::<GeomVal>() else {
                anyhow::bail!(
                    "body: 复合形状列表元素必须是纯几何图元，实际为 {}",
                    item.get_type()
                );
            };
            push_geom(item, gv)?;
        }
    } else if let Some(tup) = TupleRef::from_value(geom) {
        for &item in tup.content() {
            if item.is_none() {
                continue;
            }
            let Some(gv) = item.downcast_ref::<GeomVal>() else {
                anyhow::bail!(
                    "body: 复合形状元组元素必须是纯几何图元，实际为 {}",
                    item.get_type()
                );
            };
            push_geom(item, gv)?;
        }
    } else {
        anyhow::bail!(
            "body: 第一个参数必须是纯几何图元或图元列表，实际为 {}",
            geom.get_type()
        );
    }
    if shapes.is_empty() {
        anyhow::bail!("body: 刚体至少需要一个有效碰撞形状");
    }
    Ok((shapes, fill, stroke, label))
}

pub fn register_body_globals(globals: &mut GlobalsBuilder) {
    globals.set("joint", JointModuleVal);
    register_body_fns(globals);
}

#[starlark_module]
fn register_body_fns(globals: &mut GlobalsBuilder) {
    /// 刚体声明构造器：`body(geom_or_list, at=(x, y[, z]), rot=0.0, mass=1.0, inertia=None, friction=0.3, restitution=0.2, damping=0.05, fixed=False, ...)`
    #[allow(clippy::too_many_arguments)]
    fn body<'v>(
        geom: Value<'v>,
        at: Option<Value<'v>>,
        rot: Option<NumArg>,
        mass: Option<NumArg>,
        inertia: Option<NumArg>,
        friction: Option<NumArg>,
        restitution: Option<NumArg>,
        damping: Option<NumArg>,
        fixed: Option<bool>,
        lock_x: Option<bool>,
        lock_y: Option<bool>,
        lock_z: Option<bool>,
        lock_rot: Option<bool>,
        fill: Option<&ColorVal>,
        stroke: Option<&ColorVal>,
        label: Option<&str>,
        __id: Option<&str>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<BodyDeclVal> {
        let (shapes, g_fill, g_stroke, g_label) = collect_body_shapes(geom)?;
        let pos = unpack_vec3_opt(at, [0.0, 0.0, 0.0])?;
        let hint_id = if __id.is_none() {
            ctx_mut(eval).ok().and_then(|c| c.current_bind_hint.take())
        } else {
            None
        };
        let bid = __id
            .map(str::to_owned)
            .or(hint_id)
            .unwrap_or_else(|| format!("body_{}", NEXT_BODY_ID.fetch_add(1, Ordering::Relaxed)));
        Ok(BodyDeclVal {
            spec: BodyDeclSpec {
                id: bid,
                label: label.map(str::to_owned).or(g_label),
                shapes,
                at: pos,
                rot: rot.map(|r| r.0).unwrap_or(0.0),
                mass: mass.map(|m| m.0).unwrap_or(1.0).max(1e-4),
                inertia: inertia.map(|i| i.0.max(1e-4)),
                friction: friction.map(|f| f.0).unwrap_or(0.3).max(0.0),
                restitution: restitution.map(|e| e.0).unwrap_or(0.15).clamp(0.0, 1.0),
                damping: damping.map(|d| d.0).unwrap_or(0.05).max(0.0),
                fixed: fixed.unwrap_or(false),
                lock_x: lock_x.unwrap_or(false),
                lock_y: lock_y.unwrap_or(false),
                lock_z: lock_z.unwrap_or(false),
                lock_rot: lock_rot.unwrap_or(false),
                fill: fill.map(|c| c.0).or(g_fill),
                stroke: stroke.map(|c| c.0).or(g_stroke),
            },
        })
    }

    /// 刚体视觉投影构造器：`bodies(mech, fill=Color.blue, stroke=Color.white, opacity=1.0, show_contacts=False)`
    fn bodies<'v>(
        mech: Value<'v>,
        fill: Option<FillArg>,
        stroke: Option<&ColorVal>,
        opacity: Option<NumArg>,
        show_contacts: Option<bool>,
        __id: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (state_id, is_3d) = if let Some(br) = mech.downcast_ref::<BodyStateReadingVal>() {
            (br.state_id.clone(), br.is_3d)
        } else if let Some(ps) = mech.downcast_ref::<crate::plan_dsl::PlanStateVal>()
            && let tutorlang_ir::DomainDeclSpec::Bodies { is_3d, .. } = &ps.domain
        {
            (ps.state_id.clone(), *is_3d)
        } else {
            anyhow::bail!(
                "bodies(...) 第一个参数必须是 domain.bodies 状态句柄，实际为 {}",
                mech.get_type()
            );
        };
        let dim = if is_3d {
            GeomDim::Only3D
        } else {
            GeomDim::Only2D
        };
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color: None,
            stroke,
            fill,
            label: None,
            key: None,
            internal_id: __id,
        };
        make_geom_val(
            dim,
            "bodies",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::BodyProjection {
                state_id,
                draggable: false,
                show_contacts: show_contacts.unwrap_or(false),
            },
            Vec::new(),
            heap,
        )
    }
}
