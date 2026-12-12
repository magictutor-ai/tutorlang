use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::values::float::StarlarkFloat;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use starlark::{methods_static, starlark_module, starlark_simple_value};
use tutorlang_ir::{NodeGeom, SceneColor, SimObstacleSpec, SimSliceSpec};

use crate::dragology::GeomDim;
use crate::field_dsl::geom_to_obstacle;
use crate::scene_typed::{TypedNodeMeta, make_geom_val};
use crate::style_types::{ColorVal, NumArg};

static NEXT_SPECIES_ID: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// 1. Starlark 值对象：Species / ForceLaw / ForceModule / Seed / Membrane / ParticleState
// =============================================================================

/// `species(...)` 返回的粒子物种值句柄（带唯一 `id` 供 `force.mie` / `seed` / `membrane` 精确引用）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SpeciesVal {
    pub id: u64,
    pub name: String,
    pub sigma: f64,
    pub eps: f64,
    pub mass: f64,
    pub charge: f64,
    #[allocative(skip)]
    pub color: SceneColor,
}

impl fmt::Display for SpeciesVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Species {} sigma={} mass={} q={}>",
            self.name, self.sigma, self.mass, self.charge
        )
    }
}

starlark_simple_value!(SpeciesVal);

#[starlark_value(type = "tutor_species")]
impl<'v> StarlarkValue<'v> for SpeciesVal {}

/// `force.*(...)` 返回的单条粒子相互作用力律项。
#[derive(Clone, Debug)]
pub enum ForceLawSpec {
    Mie { a_id: u64, b_id: u64, eps: f64 },
    Gravity { g: f64, uniform: Option<[f64; 3]> },
    Coulomb { k: f64 },
    Field { accel: [f64; 3] },
    Drift { vel: [f64; 3] },
}

#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ForceLawVal {
    #[allocative(skip)]
    pub spec: ForceLawSpec,
}

impl fmt::Display for ForceLawVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ForceLaw {:?}>", self.spec)
    }
}

starlark_simple_value!(ForceLawVal);

#[starlark_value(type = "tutor_force_law")]
impl<'v> StarlarkValue<'v> for ForceLawVal {}

/// 顶层小写 `force` 命名空间：`force.mie` / `force.gravity` / `force.coulomb` / `force.field` / `force.drift`。
#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ForceModuleVal;

impl fmt::Display for ForceModuleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<module force>")
    }
}

starlark_simple_value!(ForceModuleVal);
methods_static!(FORCE_MODULE_METHODS = register_force_methods);

#[starlark_value(type = "tutor_force_module")]
impl<'v> StarlarkValue<'v> for ForceModuleVal {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(FORCE_MODULE_METHODS.methods())
    }
}

#[starlark_module]
fn register_force_methods(builder: &mut MethodsBuilder) {
    /// 短程软球 + Mie(8,4) 相互作用：`force.mie(sp, eps)`（同物种）或 `force.mie(sp_a, sp_b, eps)`（跨物种）。
    fn mie<'v>(
        this: &ForceModuleVal,
        #[starlark(require = pos)] a: Value<'v>,
        #[starlark(require = pos)] b_or_eps: Value<'v>,
        eps: Option<NumArg>,
    ) -> anyhow::Result<ForceLawVal> {
        let _ = this;
        let sp_a = a
            .downcast_ref::<SpeciesVal>()
            .ok_or_else(|| anyhow::anyhow!("force.mie: 第一参数必须是 species(...) 返回值"))?;
        if let Some(e) = eps {
            let sp_b = b_or_eps.downcast_ref::<SpeciesVal>().ok_or_else(|| {
                anyhow::anyhow!("force.mie(a, b, eps): 第二参数必须是 species(...) 返回值")
            })?;
            return Ok(ForceLawVal {
                spec: ForceLawSpec::Mie {
                    a_id: sp_a.id,
                    b_id: sp_b.id,
                    eps: e.0.max(0.0),
                },
            });
        }
        if let Some(n) = value_as_f64(b_or_eps) {
            Ok(ForceLawVal {
                spec: ForceLawSpec::Mie {
                    a_id: sp_a.id,
                    b_id: sp_a.id,
                    eps: n.max(0.0),
                },
            })
        } else {
            anyhow::bail!(
                "force.mie: 传 2 参时应为 force.mie(species, eps)，传 3 参时应为 force.mie(sp_a, sp_b, eps)"
            )
        }
    }

    /// 万有引力（标量 G）或匀强重力场（二/三元组 `(gx, gy)` / `(gx, gy, gz)`）。
    fn gravity<'v>(
        this: &ForceModuleVal,
        #[starlark(require = pos)] g: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<ForceLawVal> {
        let _ = this;
        if let Some(n) = value_as_f64(g) {
            Ok(ForceLawVal {
                spec: ForceLawSpec::Gravity {
                    g: n.max(0.0),
                    uniform: None,
                },
            })
        } else if let Ok(v) = unpack_vec3(g, heap, "force.gravity") {
            Ok(ForceLawVal {
                spec: ForceLawSpec::Gravity {
                    g: 0.0,
                    uniform: Some(v),
                },
            })
        } else {
            anyhow::bail!(
                "force.gravity: 参数必须是引力常数 G（实数）或匀强重力向量 (gx, gy[, gz])"
            )
        }
    }

    /// 库仑静电力：`force.coulomb(k_e)`。
    fn coulomb<'v>(
        this: &ForceModuleVal,
        #[starlark(require = pos)] k: NumArg,
    ) -> anyhow::Result<ForceLawVal> {
        let _ = this;
        Ok(ForceLawVal {
            spec: ForceLawSpec::Coulomb { k: k.0.max(0.0) },
        })
    }

    /// 均匀外力场加速度：`force.field((ax, ay[, az]))`。
    fn field<'v>(
        this: &ForceModuleVal,
        #[starlark(require = pos)] accel: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<ForceLawVal> {
        let _ = this;
        let a = unpack_vec3(accel, heap, "force.field")?;
        Ok(ForceLawVal {
            spec: ForceLawSpec::Field { accel: a },
        })
    }

    /// 背景漂移外力项：`force.drift((vx, vy[, vz]))`。
    fn drift<'v>(
        this: &ForceModuleVal,
        #[starlark(require = pos)] vel: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<ForceLawVal> {
        let _ = this;
        let v = unpack_vec3(vel, heap, "force.drift")?;
        Ok(ForceLawVal {
            spec: ForceLawSpec::Drift { vel: v },
        })
    }
}

/// `seed(zone, sp, phase=...)` 返回的区域粒子播种声明。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ParticleSeedVal {
    #[allocative(skip)]
    pub obstacle: SimObstacleSpec,
    pub species_id: u64,
    pub species_name: String,
    pub phase: String,
}

impl fmt::Display for ParticleSeedVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<ParticleSeed species={} phase={}>",
            self.species_name, self.phase
        )
    }
}

starlark_simple_value!(ParticleSeedVal);

#[starlark_value(type = "tutor_particle_seed")]
impl<'v> StarlarkValue<'v> for ParticleSeedVal {}

/// `membrane(geom, allow=[...])` 返回的选择透过半透膜声明。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ParticleMembraneVal {
    #[allocative(skip)]
    pub obstacle: SimObstacleSpec,
    pub allow_ids: Vec<u64>,
}

impl fmt::Display for ParticleMembraneVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ParticleMembrane allow={}>", self.allow_ids.len())
    }
}

starlark_simple_value!(ParticleMembraneVal);

#[starlark_value(type = "tutor_particle_membrane")]
impl<'v> StarlarkValue<'v> for ParticleMembraneVal {}

/// `sc.particle_state(...)` 返回的场景级粒子世界句柄（传给 `points(gas, ...)` 与 `gas.measure(...)`）。
// =============================================================================
// 3. 参数解包辅助函数
// =============================================================================

fn value_as_f64(v: Value<'_>) -> Option<f64> {
    v.unpack_i32()
        .map(f64::from)
        .or_else(|| v.downcast_ref::<StarlarkFloat>().map(|f| f.0))
}

fn unpack_vec3<'v>(val: Value<'v>, heap: Heap<'v>, caller: &str) -> anyhow::Result<[f64; 3]> {
    let items: Vec<Value<'v>> = if let Some(t) = TupleRef::from_value(val) {
        t.content().to_vec()
    } else if let Some(l) = ListRef::from_value(val) {
        l.content().to_vec()
    } else {
        val.iterate(heap)
            .map_err(|_| anyhow::anyhow!("{caller}: 需要 2 元组 (x, y) 或 3 元组 (x, y, z)"))?
            .collect()
    };
    match items.len() {
        2 => {
            let x = value_as_f64(items[0])
                .ok_or_else(|| anyhow::anyhow!("{caller}: x 分量必须是数字"))?;
            let y = value_as_f64(items[1])
                .ok_or_else(|| anyhow::anyhow!("{caller}: y 分量必须是数字"))?;
            Ok([x, y, 0.0])
        }
        3 => {
            let x = value_as_f64(items[0])
                .ok_or_else(|| anyhow::anyhow!("{caller}: x 分量必须是数字"))?;
            let y = value_as_f64(items[1])
                .ok_or_else(|| anyhow::anyhow!("{caller}: y 分量必须是数字"))?;
            let z = value_as_f64(items[2])
                .ok_or_else(|| anyhow::anyhow!("{caller}: z 分量必须是数字"))?;
            Ok([x, y, z])
        }
        _ => anyhow::bail!("{caller}: 需要 2 元组 (x, y) 或 3 元组 (x, y, z)"),
    }
}

fn unpack_slice_spec<'v>(val: Value<'v>, heap: Heap<'v>) -> anyhow::Result<SimSliceSpec> {
    let items: Vec<Value<'v>> = val
        .iterate(heap)
        .map_err(|_| anyhow::anyhow!("points: slice 必须是 (\"x\"|\"y\"|\"z\", offset) 二元组"))?
        .collect();
    if items.len() != 2 {
        anyhow::bail!("points: slice 必须恰好包含 2 个元素 (axis, offset)");
    }
    let axis = items[0].unpack_str().ok_or_else(|| {
        anyhow::anyhow!("points: slice 第一元素必须是坐标轴 \"x\" / \"y\" / \"z\"")
    })?;
    let offset =
        value_as_f64(items[1]).ok_or_else(|| anyhow::anyhow!("points: slice 偏移量必须是实数"))?;
    let normal = match axis {
        "x" | "X" => [1.0, 0.0, 0.0],
        "y" | "Y" => [0.0, 1.0, 0.0],
        "z" | "Z" => [0.0, 0.0, 1.0],
        other => {
            anyhow::bail!("points: 不支持的 slice 轴 \"{other}\"（支持 \"x\" / \"y\" / \"z\"）")
        }
    };
    Ok(SimSliceSpec { normal, offset })
}

// =============================================================================
// 5. 顶层小写全局原语：`species` / `force` / `seed` / `membrane` / `points`
// =============================================================================

#[starlark_module]
pub fn register_particle_globals(builder: &mut GlobalsBuilder) {
    /// 顶层 `force` 命名空间：`force.mie` / `force.gravity` / `force.coulomb` / `force.field` / `force.drift`。
    const force: ForceModuleVal = ForceModuleVal;

    /// 粒子物种构造器：`species(sigma=0.14, mass=1.0, q=0.0, color=Color.blue, label="")`。
    fn species<'v>(
        #[starlark(require = named)] sigma: Option<NumArg>,
        #[starlark(require = named)] r: Option<NumArg>,
        #[starlark(require = named)] eps: Option<NumArg>,
        #[starlark(require = named)] mass: Option<NumArg>,
        #[starlark(require = named)] q: Option<NumArg>,
        #[starlark(require = named)] charge: Option<NumArg>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        #[starlark(require = named)] label: Option<&str>,
    ) -> anyhow::Result<SpeciesVal> {
        let id = NEXT_SPECIES_ID.fetch_add(1, Ordering::Relaxed);
        let eff_sigma = sigma
            .map(|n| n.0)
            .or_else(|| r.map(|n| 2.0 * n.0))
            .unwrap_or(0.14)
            .clamp(0.015, 2.0);
        let eff_mass = mass.map(|n| n.0).unwrap_or(1.0).clamp(0.05, 100.0);
        let eff_charge = q.or(charge).map(|n| n.0).unwrap_or(0.0);
        let eff_eps = eps.map(|n| n.0).unwrap_or(0.0).max(0.0);
        let eff_color = color
            .map(|c| c.0)
            .unwrap_or_else(|| SceneColor::rgba(0.22, 0.56, 0.94, 1.0));
        let name = label
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("sp_{id}"));
        Ok(SpeciesVal {
            id,
            name,
            sigma: eff_sigma,
            eps: eff_eps,
            mass: eff_mass,
            charge: eff_charge,
            color: eff_color,
        })
    }

    /// 区域粒子播种：`seed(zone, sp, phase="gas"|"liquid"|"crystal")`。
    fn seed<'v>(
        #[starlark(require = pos)] zone: Value<'v>,
        #[starlark(require = pos)] sp: Value<'v>,
        #[starlark(require = named, default = "gas")] phase: &str,
    ) -> anyhow::Result<ParticleSeedVal> {
        let obstacle = geom_to_obstacle(zone, "seed")?;
        let sv = sp
            .downcast_ref::<SpeciesVal>()
            .ok_or_else(|| anyhow::anyhow!("seed: 第二参数必须是 species(...) 返回值"))?;
        match phase {
            "gas" | "liquid" | "crystal" => {}
            other => anyhow::bail!(
                "seed: 不支持的 phase=\"{other}\"（支持 \"gas\" / \"liquid\" / \"crystal\"）"
            ),
        }
        Ok(ParticleSeedVal {
            obstacle,
            species_id: sv.id,
            species_name: sv.name.clone(),
            phase: phase.to_owned(),
        })
    }

    /// 选择透过半透膜：`membrane(geom, allow=[water])`。
    fn membrane<'v>(
        #[starlark(require = pos)] geom: Value<'v>,
        #[starlark(require = named)] allow: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<ParticleMembraneVal> {
        let obstacle = geom_to_obstacle(geom, "membrane")?;
        let mut allow_ids = Vec::new();
        for item in allow
            .iterate(heap)
            .map_err(|_| anyhow::anyhow!("membrane: allow 必须是 species(...) 列表"))?
        {
            let sv = item.downcast_ref::<SpeciesVal>().ok_or_else(|| {
                anyhow::anyhow!("membrane: allow 列表元素必须是 species(...) 返回值")
            })?;
            allow_ids.push(sv.id);
        }
        Ok(ParticleMembraneVal {
            obstacle,
            allow_ids,
        })
    }

    /// 只读粒子投影视觉值：`points(particles, trails=0, bonds=None, lattice=False, track_first=False, slice=None, focus=None, radius=None, portal_label=None, opacity=1.0)`。
    #[allow(clippy::too_many_arguments)]
    fn points<'v>(
        #[starlark(require = pos)] particles: Value<'v>,
        #[starlark(require = named, default = 0)] trails: i32,
        #[starlark(require = named)] bonds: Option<bool>,
        #[starlark(require = named, default = false)] lattice: bool,
        #[starlark(require = named, default = false)] track_first: bool,
        #[starlark(require = named, default = false)] wall_marks: bool,
        #[starlark(require = named)] focus: Option<Value<'v>>,
        #[starlark(require = named)] radius: Option<NumArg>,
        #[starlark(require = named)] slice: Option<Value<'v>>,
        #[starlark(require = named)] portal_label: Option<&str>,
        #[starlark(require = named)] opacity: Option<NumArg>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (state_id, bounds, bounds_z, default_bonds) = if let Some(ps) =
            particles.downcast_ref::<crate::plan_dsl::PlanStateVal>()
            && let tutorlang_ir::DomainDeclSpec::Points {
                bounds_min,
                bounds_max,
                is_3d,
                ..
            } = &ps.domain
        {
            let b = [bounds_min[0], bounds_max[0], bounds_min[1], bounds_max[1]];
            let bz = if *is_3d {
                Some([bounds_min[2], bounds_max[2]])
            } else {
                None
            };
            (ps.state_id.clone(), b, bz, *is_3d)
        } else {
            anyhow::bail!("points: 首参必须是 domain.points 状态句柄");
        };
        let focus_val = match focus {
            Some(fv) if !fv.is_none() => Some(unpack_vec3(fv, heap, "points.focus")?),
            _ => None,
        };
        let slice_val = match slice {
            Some(sv) if !sv.is_none() => Some(unpack_slice_spec(sv, heap)?),
            _ => None,
        };
        let is_3d_proj = bounds_z.is_some() && slice_val.is_none();
        let draw_bonds = bonds.unwrap_or(is_3d_proj && default_bonds);
        let geom = NodeGeom::ParticleProjection {
            state_id,
            bounds,
            bounds_z,
            trails: trails.clamp(0, 128) as u16,
            bonds: draw_bonds,
            lattice,
            track_first,
            wall_marks,
            focus: focus_val,
            radius: radius.map(|r| r.0.max(0.05)),
            slice: slice_val,
            portal_label: portal_label.map(str::to_owned),
        };
        let dim = if is_3d_proj {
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
            stroke: None,
            fill: None,
            label: None,
            key: None,
            internal_id: None,
        };
        make_geom_val(dim, "points", [0.0, 0.0, 0.0], meta, geom, Vec::new(), heap)
    }
}
