use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};
use rapier2d::na as nalgebra;
use rapier2d::prelude as r2;
use tutorlang::{
    BodyDeclSpec, BodyStaticSolidSpec, CompiledScenePlan, CompiledSymRule, ContactTargetSpec,
    DomainDeclSpec, EdgeMode, EnergyEndpointSpec, ExchangeLocateSpec, ExchangeOobMode,
    FieldGridCtx, FieldRegionSpec, FieldSolidSpec, FluidBoundarySpec, FluidPredictOpSpec,
    ForceRuleKind, GraphCsr, GraphStepCtx, JointDeclSpec, JointKindSpec, MeasureReduceKind,
    ParticleCpuState, ParticleSpeciesMeta, ParticleStepCtx, PlanEdgeMode, PlanIntegrator,
    PlanMeasureSource, PlanNodeSpec, RuleDeclSpec, RuleIntegrator, SimMatterSpecies,
    SimObstacleSpec, SimStateDeclSpec, SymExtProvider, SymExtResource, TractionModelSpec,
    eval_sym_field_rates_f32_ext, eval_sym_init_field_f32, eval_sym_scalar_f64,
    eval_sym_system_f64_ext, step_sym_graph_f32, step_sym_particle_f64_ext, step_sym_system_f64,
};

static NEXT_PLAN_GPU_OWNER: AtomicU64 = AtomicU64::new(900_000);

// =============================================================================
// 1. 公共账本、后端调度记录与运行时状态容器
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchBackend {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct DispatchEntry {
    pub tick: u64,
    pub rule_id: String,
    pub backend: DispatchBackend,
}

#[derive(Clone, Debug, Default)]
pub struct ExchangeEdgeLedger {
    pub last_tick_delivered: f64,
    pub total_delivered: f64,
}

#[derive(Clone, Debug)]
pub struct ContactCommitRecord {
    pub epoch: u64,
    pub tick: u64,
    pub substep: u32,
    pub sim_time: f64,
    pub dt_sub: f64,
    pub impulse: [f64; 3],
    pub torque_z: f64,
    /// `[+x, -x, +y, -y]` 四面法向冲量大小（绝对值累加，保证 `P * A * W = sum(|J_n|)`）。
    pub side_normal_imp: [f64; 4],
}

#[derive(Clone, Debug, Default)]
pub struct ContactLedger {
    pub records: Vec<ContactCommitRecord>,
    pub last_committed_seq: u64,
    pub total_commits: u64,
}

impl ContactLedger {
    pub fn record(&mut self, rec: ContactCommitRecord) {
        self.last_committed_seq = self.last_committed_seq.wrapping_add(1);
        self.total_commits += 1;
        self.records.push(rec);
    }

    pub fn clear_for_epoch(&mut self, epoch: u64) {
        self.records.retain(|r| r.epoch == epoch);
    }

    fn side_idx(side: Option<&str>) -> Option<usize> {
        match side.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("+x") => Some(0),
            Some("-x") => Some(1),
            Some("+y") => Some(2),
            Some("-y") => Some(3),
            _ => None,
        }
    }

    /// 计算 `[now - window, now]` 时间窗内指定面的累计法向冲量之和 `sum(|J_n|)`。
    pub fn total_impulse_in_window(
        &self,
        epoch: u64,
        side: Option<&str>,
        window: f64,
        now: f64,
    ) -> f64 {
        let t_lo = now - window - 1e-9;
        let s_idx = Self::side_idx(side);
        let mut sum = 0.0_f64;
        for r in &self.records {
            if r.epoch != epoch || r.sim_time < t_lo || r.sim_time > now + 1e-9 {
                continue;
            }
            if let Some(si) = s_idx {
                sum += r.side_normal_imp[si];
            } else {
                sum += r.side_normal_imp.iter().sum::<f64>();
            }
        }
        sum
    }

    /// 精确窗口压强 `P = sum(|J_n|) / (area * eff_window)`（满窗 `eff_window = window`，未满窗 `eff_window = now.max(dt)`）。
    pub fn window_pressure(
        &self,
        epoch: u64,
        side: Option<&str>,
        area: f64,
        window: f64,
        now: f64,
    ) -> f64 {
        let imp = self.total_impulse_in_window(epoch, side, window, now);
        let eff_w = if now >= window - 1e-9 {
            window
        } else {
            now.max(1e-6)
        };
        imp / (area.max(1e-6) * eff_w)
    }
}

#[derive(Clone, Debug)]
pub struct ScalarStateRt {
    pub channels: Vec<String>,
    pub values: Vec<f64>,
    pub bounds: Vec<Option<[f64; 2]>>,
}

#[derive(Clone, Debug)]
pub struct GridStateRt {
    pub dims: [usize; 3],
    pub bmin: [f64; 3],
    pub bmax: [f64; 3],
    pub hx: f64,
    pub hy: f64,
    pub hz: f64,
    pub channels: Vec<String>,
    pub channel_arities: Vec<usize>,
    pub channel_offsets: Vec<usize>,
    pub n_scalars: usize,
    pub edges: Vec<EdgeMode>,
    pub bounds: Vec<Option<[f32; 2]>>,
    pub regions: Vec<FieldRegionSpec>,
    pub solids: Vec<FieldSolidSpec>,
    /// 通道主序存储：`slot * cells + (kz * ny + jy) * nx + ix`。
    pub buf: Vec<f32>,
    /// 最近一次投影前后的最大离散散度（供水车/流体契约验收）。
    pub last_div_before_proj: f64,
    pub last_div_after_proj: f64,
}

impl GridStateRt {
    pub fn cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    pub fn cell_volume(&self) -> f64 {
        self.hx * self.hy * self.hz
    }

    pub fn scalar_slot(&self, ch_name: &str, comp: Option<u8>) -> Option<usize> {
        let pos = self.channels.iter().position(|c| c == ch_name)?;
        let base = self.channel_offsets[pos];
        let arity = self.channel_arities[pos];
        let c = comp.unwrap_or(0) as usize;
        if c < arity { Some(base + c) } else { None }
    }

    #[inline]
    pub fn sample_idx(&self, slot: usize, xi: isize, yi: isize, zi: isize, edge: EdgeMode) -> f64 {
        let [nx, ny, nz] = self.dims;
        let wrap = |c: isize, len: usize| -> usize {
            match edge {
                EdgeMode::Periodic => c.rem_euclid(len as isize) as usize,
                EdgeMode::Clamp | EdgeMode::Dirichlet(_) => c.clamp(0, len as isize - 1) as usize,
            }
        };
        let cx = wrap(xi, nx);
        let cy = wrap(yi, ny);
        let cz = wrap(zi, nz);
        let idx = (cz * ny + cy) * nx + cx;
        f64::from(self.buf[slot * self.cells() + idx])
    }

    /// 统一格心布局（`u = (w - bmin) / L * N - 0.5`）双线性/三线性世界坐标插值采样。
    pub fn sample_world(&self, slot: usize, wx: f64, wy: f64, wz: f64, edge: EdgeMode) -> f64 {
        let [nx, ny, nz] = self.dims;
        let fx = (wx - self.bmin[0]) / (self.bmax[0] - self.bmin[0]).max(1e-9) * (nx as f64) - 0.5;
        let fy = (wy - self.bmin[1]) / (self.bmax[1] - self.bmin[1]).max(1e-9) * (ny as f64) - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        if nz <= 1 {
            let c00 = self.sample_idx(slot, x0, y0, 0, edge);
            let c10 = self.sample_idx(slot, x0 + 1, y0, 0, edge);
            let c01 = self.sample_idx(slot, x0, y0 + 1, 0, edge);
            let c11 = self.sample_idx(slot, x0 + 1, y0 + 1, 0, edge);
            let a = c00 + (c10 - c00) * tx;
            let b = c01 + (c11 - c01) * tx;
            return a + (b - a) * ty;
        }
        let fz = (wz - self.bmin[2]) / (self.bmax[2] - self.bmin[2]).max(1e-9) * (nz as f64) - 0.5;
        let z0 = fz.floor() as isize;
        let tz = fz - z0 as f64;
        let c000 = self.sample_idx(slot, x0, y0, z0, edge);
        let c100 = self.sample_idx(slot, x0 + 1, y0, z0, edge);
        let c010 = self.sample_idx(slot, x0, y0 + 1, z0, edge);
        let c110 = self.sample_idx(slot, x0 + 1, y0 + 1, z0, edge);
        let c001 = self.sample_idx(slot, x0, y0, z0 + 1, edge);
        let c101 = self.sample_idx(slot, x0 + 1, y0, z0 + 1, edge);
        let c011 = self.sample_idx(slot, x0, y0 + 1, z0 + 1, edge);
        let c111 = self.sample_idx(slot, x0 + 1, y0 + 1, z0 + 1, edge);
        let m0 = (c000 + (c100 - c000) * tx) * (1.0 - ty) + (c010 + (c110 - c010) * tx) * ty;
        let m1 = (c001 + (c101 - c001) * tx) * (1.0 - ty) + (c011 + (c111 - c011) * tx) * ty;
        m0 + (m1 - m0) * tz
    }

    /// 粒子世界坐标 `(wx, wy, wz)` 映射到格心索引（遵循 `ExchangeOobMode`）。
    pub fn locate_cell(&self, wx: f64, wy: f64, wz: f64, oob: ExchangeOobMode) -> Option<usize> {
        let [nx, ny, nz] = self.dims;
        let map_axis = |w: f64, lo: f64, hi: f64, n: usize| -> Option<usize> {
            if n <= 1 {
                return Some(0);
            }
            let u = (w - lo) / (hi - lo).max(1e-12) * (n as f64);
            match oob {
                ExchangeOobMode::None => {
                    if !(0.0..n as f64).contains(&u) {
                        None
                    } else {
                        Some((u.floor() as usize).min(n - 1))
                    }
                }
                ExchangeOobMode::Clamp => {
                    Some((u.floor() as isize).clamp(0, n as isize - 1) as usize)
                }
                ExchangeOobMode::Periodic => {
                    Some((u.floor() as isize).rem_euclid(n as isize) as usize)
                }
            }
        };
        let ix = map_axis(wx, self.bmin[0], self.bmax[0], nx)?;
        let iy = map_axis(wy, self.bmin[1], self.bmax[1], ny)?;
        let iz = if nz > 1 {
            map_axis(wz, self.bmin[2], self.bmax[2], nz)?
        } else {
            0
        };
        Some((iz * ny + iy) * nx + ix)
    }

    /// 场通道热能总量 `sum(cv_density * dV * T_c)`（独立按真实 `f32` 缓冲求和）。
    pub fn thermal_energy_sum(&self, slot: usize, cv_density: f64) -> f64 {
        let c_cell = cv_density * self.cell_volume();
        let cells = self.cells();
        let off = slot * cells;
        let mut sum = 0.0_f64;
        for i in 0..cells {
            sum += c_cell * f64::from(self.buf[off + i]);
        }
        sum
    }

    /// 场通道空间均值。
    pub fn channel_mean(&self, slot: usize) -> f64 {
        let cells = self.cells();
        if cells == 0 {
            return 0.0;
        }
        let off = slot * cells;
        let sum: f64 = self.buf[off..off + cells]
            .iter()
            .map(|&v| f64::from(v))
            .sum();
        sum / cells as f64
    }
}

#[derive(Clone, Debug)]
pub struct PointsStateRt {
    pub count: usize,
    pub bmin: [f64; 3],
    pub bmax: [f64; 3],
    pub spawn_min: Option<[f64; 3]>,
    pub spawn_max: Option<[f64; 3]>,
    pub is_3d: bool,
    pub species: Vec<SimMatterSpecies>,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub sp_id: Vec<usize>,
    pub attr_names: Vec<String>,
    pub attrs: Vec<Vec<f64>>,
    pub init_temp: Option<f64>,
    pub seed: u64,
    /// 当该 2D 粒子群由原生 Metal GPU（`MatterGpuEngine`）驱动时，记录最近一次同步回读温度、压强与已提交序号。
    pub gpu_temperature: Option<f64>,
    pub gpu_pressure: Option<f64>,
    pub last_gpu_seq: u64,
}

impl PointsStateRt {
    pub fn dof_per_particle(&self) -> f64 {
        if self.is_3d { 3.0 } else { 2.0 }
    }

    /// 总动能 `K = sum(0.5 * m_i * |v_i|^2)`。
    pub fn total_kinetic_energy(&self) -> f64 {
        let mut k = 0.0_f64;
        for i in 0..self.count {
            let m = self.species[self.sp_id[i]].mass;
            let v = self.vel[i];
            let v2 = v[0] * v[0] + v[1] * v[1] + if self.is_3d { v[2] * v[2] } else { 0.0 };
            k += 0.5 * m * v2;
        }
        k
    }

    /// 粒子群平均动能温度 `T = 2 K / (N * d)`（`kB = 1`；GPU 驱动时优先返回 GPU 实测动能温度）。
    pub fn mean_temperature(&self) -> f64 {
        if let Some(gt) = self.gpu_temperature {
            return gt;
        }
        if self.count == 0 {
            return 0.0;
        }
        2.0 * self.total_kinetic_energy() / (self.count as f64 * self.dof_per_particle())
    }
}

#[derive(Clone, Debug)]
pub struct RigidBodyRt {
    pub decl: BodyDeclSpec,
    pub pos: [f64; 3],
    pub rot: f64,
    pub vel: [f64; 3],
    pub omega: f64,
    pub pending_force: [f64; 3],
    pub pending_torque: f64,
    pub last_net_force: [f64; 3],
    pub last_net_torque: f64,
}

impl RigidBodyRt {
    pub fn inv_mass(&self) -> f64 {
        if self.decl.fixed || self.decl.mass <= 0.0 {
            0.0
        } else {
            1.0 / self.decl.mass
        }
    }

    pub fn inv_inertia(&self) -> f64 {
        if self.decl.fixed || self.decl.lock_rot {
            return 0.0;
        }
        let i_val = self.decl.inertia.unwrap_or_else(|| {
            let r = self.bounding_radius();
            0.5 * self.decl.mass * r * r
        });
        if i_val <= 0.0 { 0.0 } else { 1.0 / i_val }
    }

    pub fn bounding_radius(&self) -> f64 {
        let mut r_max = 0.2_f64;
        for shape in &self.decl.shapes {
            let r = match shape {
                SimObstacleSpec::Circle { center, radius } => center[0].hypot(center[1]) + radius,
                SimObstacleSpec::Rect {
                    center,
                    width,
                    height,
                    ..
                } => center[0].hypot(center[1]) + (0.5 * width).hypot(0.5 * height),
                SimObstacleSpec::Sphere { center, radius } => center[0].hypot(center[1]) + radius,
                _ => 0.3,
            };
            r_max = r_max.max(r);
        }
        r_max
    }

    /// 将局部子形状变换到当前世界坐标系。
    pub fn world_shapes(&self) -> Vec<SimObstacleSpec> {
        let (sr, cr) = self.rot.sin_cos();
        let xform = |lx: f64, ly: f64| -> [f64; 2] {
            [
                self.pos[0] + lx * cr - ly * sr,
                self.pos[1] + lx * sr + ly * cr,
            ]
        };
        self.decl
            .shapes
            .iter()
            .map(|sh| match sh {
                SimObstacleSpec::Circle { center, radius } => SimObstacleSpec::Circle {
                    center: xform(center[0], center[1]),
                    radius: *radius,
                },
                SimObstacleSpec::Rect {
                    center,
                    width,
                    height,
                    rot,
                } => SimObstacleSpec::Rect {
                    center: xform(center[0], center[1]),
                    width: *width,
                    height: *height,
                    rot: self.rot + *rot,
                },
                other => other.clone(),
            })
            .collect()
    }

    /// 复合刚体内点判定：若 `(wx, wy)` 落入该刚体任一子形状内部（可排除 `skip_shape_idx`），返回 `true`。
    pub fn point_inside_any_shape(&self, wx: f64, wy: f64, skip_shape_idx: Option<usize>) -> bool {
        let shapes = self.world_shapes();
        for (idx, sh) in shapes.iter().enumerate() {
            if skip_shape_idx == Some(idx) {
                continue;
            }
            if point_in_obstacle_2d(sh, wx, wy) {
                return true;
            }
        }
        false
    }

    /// 刚体指定外法向面（`"+x"`/`"-x"`/`"+y"`/`"-y"`）在 2D 下的有效面积（长度）。
    pub fn side_area_2d(&self, side: Option<&str>) -> f64 {
        let mut w_max = 0.0_f64;
        let mut h_max = 0.0_f64;
        for sh in &self.decl.shapes {
            match sh {
                SimObstacleSpec::Rect { width, height, .. } => {
                    w_max = w_max.max(*width);
                    h_max = h_max.max(*height);
                }
                SimObstacleSpec::Circle { radius, .. } => {
                    w_max = w_max.max(2.0 * radius);
                    h_max = h_max.max(2.0 * radius);
                }
                _ => {}
            }
        }
        match side.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("+x") | Some("-x") => h_max.max(1e-4),
            Some("+y") | Some("-y") => w_max.max(1e-4),
            _ => (2.0 * (w_max + h_max)).max(1e-4),
        }
    }
}

struct PlanRapier2D {
    pipeline: r2::PhysicsPipeline,
    integration: r2::IntegrationParameters,
    islands: r2::IslandManager,
    broad_phase: r2::DefaultBroadPhase,
    narrow_phase: r2::NarrowPhase,
    bodies: r2::RigidBodySet,
    colliders: r2::ColliderSet,
    impulse_joints: r2::ImpulseJointSet,
    multibody_joints: r2::MultibodyJointSet,
    ccd: r2::CCDSolver,
    body_handles: HashMap<String, r2::RigidBodyHandle>,
    last_synced_vel: HashMap<String, [f64; 2]>,
}

fn plan_collider_2d(
    obs: &SimObstacleSpec,
    friction: f32,
    restitution: f32,
) -> Option<r2::ColliderBuilder> {
    let cb = match obs {
        SimObstacleSpec::Circle { center, radius } => {
            r2::ColliderBuilder::ball((*radius).max(0.02) as f32)
                .translation(r2::vector![center[0] as f32, center[1] as f32])
        }
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => r2::ColliderBuilder::cuboid(
            (width.abs() * 0.5).max(0.02) as f32,
            (height.abs() * 0.5).max(0.02) as f32,
        )
        .position(r2::Isometry::new(
            r2::vector![center[0] as f32, center[1] as f32],
            *rot as f32,
        )),
        SimObstacleSpec::Polygon { points } => {
            if points.len() < 3 {
                return None;
            }
            let pts: Vec<r2::Point<f32>> = points
                .iter()
                .map(|p| r2::point![p[0] as f32, p[1] as f32])
                .collect();
            r2::ColliderBuilder::convex_hull(&pts)
                .unwrap_or_else(|| r2::ColliderBuilder::polyline(pts, None))
        }
        SimObstacleSpec::Segment { a, b, thickness } => {
            r2::ColliderBuilder::capsule_from_endpoints(
                r2::point![a[0] as f32, a[1] as f32],
                r2::point![b[0] as f32, b[1] as f32],
                (thickness.abs() * 0.5).max(0.02) as f32,
            )
        }
        SimObstacleSpec::Sphere { center, radius } => {
            r2::ColliderBuilder::ball((*radius).max(0.02) as f32)
                .translation(r2::vector![center[0] as f32, center[1] as f32])
        }
        SimObstacleSpec::Box3D { center, size } => r2::ColliderBuilder::cuboid(
            (size[0].abs() * 0.5).max(0.02) as f32,
            (size[1].abs() * 0.5).max(0.02) as f32,
        )
        .translation(r2::vector![center[0] as f32, center[1] as f32]),
        SimObstacleSpec::Cylinder {
            base1,
            base2,
            radius,
        } => r2::ColliderBuilder::ball((*radius).max(0.02) as f32).translation(r2::vector![
            (0.5 * (base1[0] + base2[0])) as f32,
            (0.5 * (base1[1] + base2[1])) as f32
        ]),
        SimObstacleSpec::Plane {
            origin,
            normal,
            thickness,
        } => {
            let ang = normal[1].atan2(normal[0]) - std::f64::consts::FRAC_PI_2;
            r2::ColliderBuilder::cuboid(50.0, (thickness.abs() * 0.5).max(0.05) as f32).position(
                r2::Isometry::new(r2::vector![origin[0] as f32, origin[1] as f32], ang as f32),
            )
        }
    };
    Some(
        cb.friction(friction.max(0.0))
            .friction_combine_rule(r2::CoefficientCombineRule::Average)
            .restitution(restitution.clamp(0.0, 1.0))
            .density(0.0),
    )
}

fn build_plan_rapier_2d(
    body_rts: &[RigidBodyRt],
    solids: &[BodyStaticSolidSpec],
    joints: &[JointDeclSpec],
    dt_sub: f64,
) -> PlanRapier2D {
    let mut bodies = r2::RigidBodySet::new();
    let mut colliders = r2::ColliderSet::new();
    let mut impulse_joints = r2::ImpulseJointSet::new();
    let ground = bodies.insert(r2::RigidBodyBuilder::fixed().build());
    let mut body_handles = HashMap::new();
    let mut body_poses = HashMap::new();
    let mut last_synced_vel = HashMap::new();

    for br in body_rts {
        let b = &br.decl;
        let mut rb = if b.fixed {
            r2::RigidBodyBuilder::fixed()
        } else {
            r2::RigidBodyBuilder::dynamic()
        };
        let iso = r2::Isometry::new(
            r2::vector![br.pos[0] as f32, br.pos[1] as f32],
            br.rot as f32,
        );
        rb = rb
            .position(iso)
            .linvel(r2::vector![br.vel[0] as f32, br.vel[1] as f32])
            .angvel(br.omega as f32)
            .linear_damping(b.damping as f32)
            .angular_damping(b.damping as f32)
            .can_sleep(false);
        if !b.fixed {
            let inertia = (1.0 / br.inv_inertia().max(1e-6)) as f32;
            rb = rb.additional_mass_properties(r2::MassProperties::new(
                r2::point![0.0, 0.0],
                b.mass.max(1e-4) as f32,
                inertia.max(1e-4),
            ));
            let mut locked = r2::LockedAxes::empty();
            if b.lock_x {
                locked |= r2::LockedAxes::TRANSLATION_LOCKED_X;
            }
            if b.lock_y {
                locked |= r2::LockedAxes::TRANSLATION_LOCKED_Y;
            }
            if b.lock_rot {
                locked |= r2::LockedAxes::ROTATION_LOCKED;
            }
            if !locked.is_empty() {
                rb = rb.locked_axes(locked);
            }
        }
        let h = bodies.insert(rb.build());
        body_handles.insert(b.id.clone(), h);
        body_poses.insert(b.id.clone(), iso);
        last_synced_vel.insert(b.id.clone(), [br.vel[0], br.vel[1]]);
        for sh in &b.shapes {
            if let Some(cb) = plan_collider_2d(sh, b.friction as f32, b.restitution as f32) {
                colliders.insert_with_parent(cb.build(), h, &mut bodies);
            }
        }
    }
    for s in solids {
        if let Some(cb) = plan_collider_2d(&s.obstacle, s.friction as f32, s.restitution as f32) {
            colliders.insert_with_parent(cb.build(), ground, &mut bodies);
        }
    }
    for j in joints {
        let Some(&ha) = body_handles.get(&j.body_a) else {
            continue;
        };
        let pose_a = body_poses.get(&j.body_a).copied().unwrap_or_default();
        let (hb, pose_b) = match &j.body_b {
            Some(bid) => match body_handles.get(bid) {
                Some(&h) => (h, body_poses.get(bid).copied().unwrap_or_default()),
                None => continue,
            },
            None => (ground, r2::Isometry::identity()),
        };
        match &j.kind {
            JointKindSpec::Pin {
                at,
                motor,
                max_torque,
            } => {
                let wp = r2::point![at[0] as f32, at[1] as f32];
                let mut jb = r2::RevoluteJointBuilder::new()
                    .local_anchor1(pose_a.inverse_transform_point(&wp))
                    .local_anchor2(pose_b.inverse_transform_point(&wp));
                if let Some(vel) = motor {
                    let tw = if j.body_b.is_none() {
                        -(*vel as f32)
                    } else {
                        *vel as f32
                    };
                    jb = jb
                        .motor_velocity(tw, 45.0)
                        .motor_max_force((*max_torque).max(1.0) as f32);
                }
                impulse_joints.insert(ha, hb, jb.build(), true);
            }
            JointKindSpec::Slider { axis, at, limits } => {
                let len = axis[0].hypot(axis[1]).max(1e-6);
                let wax = r2::vector![(axis[0] / len) as f32, (axis[1] / len) as f32];
                let la1 =
                    r2::UnitVector::new_normalize(pose_a.rotation.inverse_transform_vector(&wax));
                let la2 =
                    r2::UnitVector::new_normalize(pose_b.rotation.inverse_transform_vector(&wax));
                let aw = match at {
                    Some(p) => r2::point![p[0] as f32, p[1] as f32],
                    None => r2::point![pose_a.translation.x, pose_a.translation.y],
                };
                let mut jb = r2::PrismaticJointBuilder::new(la1)
                    .local_axis2(la2)
                    .local_anchor1(pose_a.inverse_transform_point(&aw))
                    .local_anchor2(pose_b.inverse_transform_point(&aw));
                if let Some([lo, hi]) = limits {
                    if j.body_b.is_none() {
                        jb = jb.limits([-(*hi as f32), -(*lo as f32)]);
                    } else {
                        jb = jb.limits([*lo as f32, *hi as f32]);
                    }
                }
                impulse_joints.insert(ha, hb, jb.build(), true);
            }
            JointKindSpec::Rope {
                at_a,
                at_b,
                max_len,
            } => {
                let pa = r2::point![at_a[0] as f32, at_a[1] as f32];
                let pb = r2::point![at_b[0] as f32, at_b[1] as f32];
                let jb = r2::RopeJointBuilder::new((*max_len).max(0.02) as f32)
                    .local_anchor1(pose_a.inverse_transform_point(&pa))
                    .local_anchor2(pose_b.inverse_transform_point(&pb));
                impulse_joints.insert(ha, hb, jb.build(), true);
            }
            _ => {}
        }
    }
    let mut integration = r2::IntegrationParameters::default();
    integration.dt = dt_sub.clamp(1e-4, 0.02) as f32;
    PlanRapier2D {
        pipeline: r2::PhysicsPipeline::new(),
        integration,
        islands: r2::IslandManager::new(),
        broad_phase: r2::DefaultBroadPhase::new(),
        narrow_phase: r2::NarrowPhase::new(),
        bodies,
        colliders,
        impulse_joints,
        multibody_joints: r2::MultibodyJointSet::new(),
        ccd: r2::CCDSolver::new(),
        body_handles,
        last_synced_vel,
    }
}

pub struct BodiesStateRt {
    pub bodies: Vec<RigidBodyRt>,
    pub id_to_idx: HashMap<String, usize>,
    pub joints: Vec<JointDeclSpec>,
    pub solids: Vec<BodyStaticSolidSpec>,
    pub active_drag: Option<(usize, [f64; 3])>,
    rapier2d: Option<Box<PlanRapier2D>>,
}

impl std::fmt::Debug for BodiesStateRt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BodiesStateRt")
            .field("bodies", &self.bodies.len())
            .field("solids", &self.solids.len())
            .field("joints", &self.joints.len())
            .finish()
    }
}

impl Clone for BodiesStateRt {
    fn clone(&self) -> Self {
        Self {
            bodies: self.bodies.clone(),
            id_to_idx: self.id_to_idx.clone(),
            joints: self.joints.clone(),
            solids: self.solids.clone(),
            active_drag: self.active_drag,
            rapier2d: None,
        }
    }
}

impl BodiesStateRt {
    pub fn hit_test_2d(&self, wx: f64, wy: f64) -> Option<String> {
        for b in &self.bodies {
            if b.decl.fixed {
                continue;
            }
            for sh in b.world_shapes() {
                if point_in_obstacle_2d(&sh, wx, wy) {
                    return Some(b.decl.id.clone());
                }
            }
        }
        None
    }

    pub fn begin_drag(&mut self, body_id: &str, target: [f64; 3]) {
        if let Some(&idx) = self.id_to_idx.get(body_id) {
            self.active_drag = Some((idx, target));
        }
    }

    pub fn update_drag(&mut self, target: [f64; 3]) {
        if let Some((idx, _)) = self.active_drag {
            self.active_drag = Some((idx, target));
        }
    }

    pub fn end_drag(&mut self) {
        self.active_drag = None;
    }

    pub fn pack_measure_channels(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.bodies.len() * 12);
        for b in &self.bodies {
            out.extend_from_slice(&[
                b.pos[0],
                b.pos[1],
                b.pos[2],
                b.rot,
                b.vel[0],
                b.vel[1],
                b.vel[2],
                b.omega,
                b.last_net_force[0],
                b.last_net_force[1],
                b.last_net_force[2],
                b.last_net_torque,
            ]);
        }
        out
    }

    pub fn get(&self, body_id: &str) -> Option<&RigidBodyRt> {
        self.id_to_idx.get(body_id).map(|&i| &self.bodies[i])
    }

    pub fn get_mut(&mut self, body_id: &str) -> Option<&mut RigidBodyRt> {
        self.id_to_idx.get(body_id).map(|&i| &mut self.bodies[i])
    }
}

#[derive(Clone, Debug)]
pub struct GraphStateRt {
    pub n_nodes: usize,
    pub n_edges: usize,
    pub node_pos: Vec<[f64; 3]>,
    pub edges_ab: Vec<(usize, usize)>,
    pub csr_undir: GraphCsr,
    pub csr_in: GraphCsr,
    pub csr_out: GraphCsr,
    pub node_channels: Vec<String>,
    pub edge_channels: Vec<String>,
    pub cur_nodes: Vec<f32>,
    pub cur_edges: Vec<f32>,
}

// =============================================================================
// 2. 跨状态冻结快照与 SymExtProvider 实现（零静默归零）
// =============================================================================

#[derive(Clone)]
struct WorldSnapshot {
    scalars: HashMap<String, ScalarStateRt>,
    grids: HashMap<String, GridStateRt>,
}

struct SnapshotExtProvider<'a> {
    stage: &'a WorldSnapshot,
    step_start: &'a WorldSnapshot,
    committed: &'a WorldSnapshot,
}

impl<'a> SnapshotExtProvider<'a> {
    fn pick(&self, layer: u8) -> &WorldSnapshot {
        match layer {
            1 => self.step_start,
            2 => self.committed,
            _ => self.stage,
        }
    }
}

impl<'a> SymExtProvider for SnapshotExtProvider<'a> {
    fn read_ext(&self, res: &SymExtResource, layer: u8) -> Result<f64> {
        let snap = self.pick(layer);
        if let Some(sc) = snap.scalars.get(&res.state_id) {
            let pos = sc
                .channels
                .iter()
                .position(|c| c == &res.channel_name)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "ReadExt 找不到 0D 通道 `{}.{}`",
                        res.state_id,
                        res.channel_name
                    )
                })?;
            return Ok(sc.values[pos]);
        }
        bail!(
            "ReadExt 找不到标量状态 `{}.{}` (layer={layer})",
            res.state_id,
            res.channel_name
        )
    }

    fn sample_ext(
        &self,
        res: &SymExtResource,
        wx: f64,
        wy: f64,
        wz: f64,
        layer: u8,
    ) -> Result<f64> {
        let snap = self.pick(layer);
        let grid = snap.grids.get(&res.state_id).ok_or_else(|| {
            anyhow::anyhow!(
                "SampleExt 找不到网格场 `{}.{}` (layer={layer})",
                res.state_id,
                res.channel_name
            )
        })?;
        let slot = grid
            .scalar_slot(&res.channel_name, res.component)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "SampleExt 找不到通道 `{}.{}` comp={:?}",
                    res.state_id,
                    res.channel_name,
                    res.component
                )
            })?;
        Ok(grid.sample_world(slot, wx, wy, wz, res.edge_mode))
    }
}

// =============================================================================
// 3. 场景级唯一执行器 ScenePlanRuntime
// =============================================================================

pub struct ScenePlanRuntime {
    pub compiled: CompiledScenePlan,
    pub epoch: u64,
    pub tick: u64,
    pub sim_time: f64,
    pub dt: f64,
    pub input_version: u64,
    pub inputs: HashMap<String, f64>,
    pub scalars: HashMap<String, ScalarStateRt>,
    pub grids: HashMap<String, GridStateRt>,
    pub points: HashMap<String, PointsStateRt>,
    pub bodies: HashMap<String, BodiesStateRt>,
    pub graphs: HashMap<String, GraphStateRt>,
    pub contact_ledgers: HashMap<String, ContactLedger>,
    pub exchange_ledgers: HashMap<String, ExchangeEdgeLedger>,
    pub dispatch_log: Vec<DispatchEntry>,
    pub pipeline_compile_count: u32,
    pub allow_gpu: bool,
    pub(crate) gpu_owner_id: u64,
    gpu_stepped_points: HashSet<String>,
    #[cfg(not(target_arch = "wasm32"))]
    field_gpu_pipelines: HashMap<(u64, bool), wgpu::ComputePipeline>,
}

impl std::fmt::Debug for ScenePlanRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScenePlanRuntime")
            .field("scene_id", &self.compiled.spec.scene_id)
            .field("epoch", &self.epoch)
            .field("tick", &self.tick)
            .field("sim_time", &self.sim_time)
            .field("dt", &self.dt)
            .finish()
    }
}

impl Clone for ScenePlanRuntime {
    fn clone(&self) -> Self {
        Self {
            compiled: self.compiled.clone(),
            epoch: self.epoch,
            tick: self.tick,
            sim_time: self.sim_time,
            dt: self.dt,
            input_version: self.input_version,
            inputs: self.inputs.clone(),
            scalars: self.scalars.clone(),
            grids: self.grids.clone(),
            points: self.points.clone(),
            bodies: self.bodies.clone(),
            graphs: self.graphs.clone(),
            contact_ledgers: self.contact_ledgers.clone(),
            exchange_ledgers: self.exchange_ledgers.clone(),
            dispatch_log: self.dispatch_log.clone(),
            pipeline_compile_count: 0,
            allow_gpu: self.allow_gpu,
            gpu_owner_id: NEXT_PLAN_GPU_OWNER.fetch_add(1, Ordering::Relaxed),
            gpu_stepped_points: HashSet::new(),
            #[cfg(not(target_arch = "wasm32"))]
            field_gpu_pipelines: HashMap::new(),
        }
    }
}

impl ScenePlanRuntime {
    /// 从视口 `ModelState` 热同步全部 `sc.input(...)` 滑块值。
    pub fn sync_inputs_from_model_state(&mut self, state: &tutorlang::ModelState) {
        let input_ids: Vec<String> = self
            .compiled
            .spec
            .inputs
            .iter()
            .filter(|i| i.numeric_init.is_some())
            .map(|i| i.input_id.clone())
            .collect();
        for iid in input_ids {
            if let Some(v) = state.get(&iid).and_then(|j| j.as_f64())
                && v.is_finite()
                && self.inputs.get(&iid).copied() != Some(v)
            {
                self.set_input(&iid, v);
            }
        }
    }

    /// 将当前 0D 标量、刚体位姿与全部 `.measure(...)` 读数写入共享 `SceneTelemetry`（供视图闭包消费）。
    pub fn write_telemetry(
        &self,
        telemetry: &mut tutorlang::SceneTelemetry,
        histories: &mut HashMap<String, Vec<[f64; 2]>>,
        live_obstacles: &HashMap<String, SimObstacleSpec>,
    ) {
        for (sid, sc) in &self.scalars {
            let entry = telemetry.scalars.entry(sid.clone()).or_default();
            for (i, ch) in sc.channels.iter().enumerate() {
                if let Some(&v) = sc.values.get(i) {
                    entry.insert(ch.clone(), v);
                }
            }
        }
        for (sid, bs) in &self.bodies {
            let entry = telemetry.bodies.entry(sid.clone()).or_default();
            for b in &bs.bodies {
                entry.insert(
                    b.decl.id.clone(),
                    tutorlang::BodyTelemetryReading {
                        x: b.pos[0],
                        y: b.pos[1],
                        z: b.pos[2],
                        rot: b.rot,
                        vx: b.vel[0],
                        vy: b.vel[1],
                        vz: b.vel[2],
                        omega: b.omega,
                        fx: b.last_net_force[0],
                        fy: b.last_net_force[1],
                        fz: b.last_net_force[2],
                        tau: b.last_net_torque,
                    },
                );
            }
        }
        for m in &self.compiled.spec.measures {
            let eff_obs = m
                .on_node_id
                .as_deref()
                .and_then(|nid| live_obstacles.get(nid))
                .or(m.on_obstacle.as_ref());

            if m.reduce == MeasureReduceKind::Profile
                && let PlanMeasureSource::State { state_id } = &m.source
                && let Some(gr) = self.grids.get(state_id)
                && let Some(obs) = eff_obs
            {
                let (a, b) = match obs {
                    SimObstacleSpec::Segment { a, b, .. } => (*a, *b),
                    SimObstacleSpec::Rect {
                        center,
                        width,
                        height,
                        ..
                    } => {
                        if *height >= *width {
                            (
                                [center[0], center[1] - 0.5 * height],
                                [center[0], center[1] + 0.5 * height],
                            )
                        } else {
                            (
                                [center[0] - 0.5 * width, center[1]],
                                [center[0] + 0.5 * width, center[1]],
                            )
                        }
                    }
                    SimObstacleSpec::Circle { center, radius } => (
                        [center[0], center[1] - radius],
                        [center[0], center[1] + radius],
                    ),
                    _ => ([gr.bmin[0], gr.bmin[1]], [gr.bmax[0], gr.bmax[1]]),
                };
                let n = (m.samples as usize).clamp(4, 512);
                let compiled_expr = self
                    .compiled
                    .measure_ssas
                    .get(&m.measure_id)
                    .cloned()
                    .or_else(|| {
                        tutorlang::compile_expr_str_to_sym_rule(
                            &m.expr,
                            &gr.channels,
                            tutorlang::SymRuleMode::FieldRate,
                        )
                        .ok()
                    });
                let params = compiled_expr
                    .as_ref()
                    .map(|r| self.collect_rule_params_f64(r))
                    .unwrap_or_default();
                let mut ch_vals = vec![0.0_f64; gr.n_scalars];
                let mut scratch = Vec::new();
                let prev = histories.get(&m.measure_id);
                let alpha = m.ema.unwrap_or(1.0).clamp(0.01, 1.0);
                let mut pts = Vec::with_capacity(n);
                let mut max_v = 0.0_f64;
                for k in 0..n {
                    let t = k as f64 / (n - 1).max(1) as f64;
                    let wx = a[0] + (b[0] - a[0]) * t;
                    let wy = a[1] + (b[1] - a[1]) * t;
                    let raw_v = if let Some(ref rule) = compiled_expr {
                        for c in 0..gr.n_scalars {
                            ch_vals[c] = gr.sample_world(c, wx, wy, 0.0, gr.edges[c]);
                        }
                        eval_sym_scalar_f64(
                            rule,
                            &ch_vals,
                            &params,
                            [wx, wy, 0.0],
                            self.sim_time,
                            &mut scratch,
                        )
                    } else if let Some(slot) = gr.scalar_slot(&m.expr, None) {
                        gr.sample_world(slot, wx, wy, 0.0, gr.edges[slot])
                    } else {
                        0.0
                    };
                    let raw_v = if raw_v.is_finite() { raw_v } else { 0.0 };
                    let smooth_v = if let Some(p_vec) = prev
                        && p_vec.len() == n
                    {
                        let old = if m.swap_xy { p_vec[k][0] } else { p_vec[k][1] };
                        old * (1.0 - alpha) + raw_v * alpha
                    } else {
                        raw_v
                    };
                    max_v = max_v.max(smooth_v);
                    let pt = if m.swap_xy {
                        [smooth_v, wy]
                    } else {
                        [wx, smooth_v]
                    };
                    pts.push(pt);
                }
                histories.insert(m.measure_id.clone(), pts.clone());
                telemetry.probes.insert(
                    m.measure_id.clone(),
                    tutorlang::TelemetryReading {
                        val: max_v,
                        vec: [max_v, 0.0],
                        pts,
                        frame_seq: self.tick,
                        sim_epoch: self.epoch,
                        sim_time: self.sim_time,
                    },
                );
                continue;
            }

            if m.reduce == MeasureReduceKind::SurfaceWrench
                && let PlanMeasureSource::State { state_id } = &m.source
                && let Some(gr) = self.grids.get(state_id)
                && let Some(obs) = eff_obs
                && let Some(p_slot) = gr.scalar_slot("p", None)
            {
                let (mut fx, mut fy) = (0.0_f64, 0.0_f64);
                let eps_n = gr.hx.max(gr.hy) * 1.2;
                match obs {
                    SimObstacleSpec::Sphere { center, radius } => {
                        let n_th = 12usize;
                        let n_ph = 24usize;
                        let dth = std::f64::consts::PI / n_th as f64;
                        let dph = std::f64::consts::TAU / n_ph as f64;
                        for it in 0..n_th {
                            let th = (it as f64 + 0.5) * dth;
                            let (sth, cth) = th.sin_cos();
                            let da = radius * radius * sth * dth * dph;
                            for ip in 0..n_ph {
                                let ph = (ip as f64 + 0.5) * dph;
                                let (sph, cph) = ph.sin_cos();
                                let nx = sth * cph;
                                let ny = sth * sph;
                                let nz = cth;
                                let wx = center[0] + (radius + eps_n) * nx;
                                let wy = center[1] + (radius + eps_n) * ny;
                                let wz = center[2] + (radius + eps_n) * nz;
                                let p_val = gr.sample_world(p_slot, wx, wy, wz, gr.edges[p_slot]);
                                fx -= p_val * nx * da;
                                fy -= p_val * ny * da;
                            }
                        }
                    }
                    _ => {
                        for (wx, wy, nx, ny, ds) in sample_contour_2d(obs, eps_n) {
                            let p_val = gr.sample_world(p_slot, wx, wy, 0.0, gr.edges[p_slot]);
                            fx -= p_val * nx * ds;
                            fy -= p_val * ny * ds;
                        }
                    }
                }
                let scalar_val = if m.expr == "lift" || m.expr == "fy" {
                    fy
                } else {
                    fx
                };
                let pts = if m.history > 0 {
                    let hist = histories.entry(m.measure_id.clone()).or_default();
                    let pt = [self.sim_time, scalar_val];
                    if hist.last().copied() != Some(pt) {
                        hist.push(pt);
                        let cap = m.history as usize;
                        if hist.len() > cap {
                            let drop_n = hist.len() - cap;
                            hist.drain(0..drop_n);
                        }
                    }
                    hist.clone()
                } else {
                    Vec::new()
                };
                telemetry.probes.insert(
                    m.measure_id.clone(),
                    tutorlang::TelemetryReading {
                        val: scalar_val,
                        vec: [fx, fy],
                        pts,
                        frame_seq: self.tick,
                        sim_epoch: self.epoch,
                        sim_time: self.sim_time,
                    },
                );
                continue;
            }

            let val = self
                .evaluate_measure_with_obstacle(&m.measure_id, eff_obs)
                .unwrap_or(0.0);
            let x_coord = if let Some(ref vs) = m.vs_expr {
                match &m.source {
                    PlanMeasureSource::State { state_id } => {
                        if vs == "__ssa"
                            && let Some(vs_ssa) = self.compiled.measure_vs_ssas.get(&m.measure_id)
                        {
                            let params = self.collect_rule_params_f64(vs_ssa);
                            let mut scratch = Vec::new();
                            if let Some(sc) = self.scalars.get(state_id) {
                                eval_sym_scalar_f64(
                                    vs_ssa,
                                    &sc.values,
                                    &params,
                                    [0.0, 0.0, 0.0],
                                    self.sim_time,
                                    &mut scratch,
                                )
                            } else if let Some(bs) = self.bodies.get(state_id) {
                                let chs = bs.pack_measure_channels();
                                eval_sym_scalar_f64(
                                    vs_ssa,
                                    &chs,
                                    &params,
                                    [0.0, 0.0, 0.0],
                                    self.sim_time,
                                    &mut scratch,
                                )
                            } else {
                                self.sim_time
                            }
                        } else {
                            self.scalars
                                .get(state_id)
                                .and_then(|sc| {
                                    sc.channels
                                        .iter()
                                        .position(|c| c == vs)
                                        .map(|idx| sc.values[idx])
                                })
                                .unwrap_or(self.sim_time)
                        }
                    }
                    PlanMeasureSource::ContactEvent { event_id } => {
                        if vs == "__ssa"
                            && let Some(vs_ssa) = self.compiled.measure_vs_ssas.get(&m.measure_id)
                            && let Some(bs) =
                                self.compiled.spec.rules.iter().find_map(|r| match r {
                                    RuleDeclSpec::Contact {
                                        event_id: eid,
                                        b_target: ContactTargetSpec::Body(br),
                                        ..
                                    } if eid == event_id => self.bodies.get(&br.body_state_id),
                                    _ => None,
                                })
                        {
                            let params = self.collect_rule_params_f64(vs_ssa);
                            let chs = bs.pack_measure_channels();
                            let mut scratch = Vec::new();
                            eval_sym_scalar_f64(
                                vs_ssa,
                                &chs,
                                &params,
                                [0.0, 0.0, 0.0],
                                self.sim_time,
                                &mut scratch,
                            )
                        } else {
                            self.sim_time
                        }
                    }
                }
            } else {
                self.sim_time
            };
            let pts = if m.history > 0 {
                let hist = histories.entry(m.measure_id.clone()).or_default();
                let pt = [x_coord, val];
                if hist.last().copied() != Some(pt) {
                    hist.push(pt);
                    let cap = m.history as usize;
                    if hist.len() > cap {
                        let drop_n = hist.len() - cap;
                        hist.drain(0..drop_n);
                    }
                }
                hist.clone()
            } else {
                Vec::new()
            };
            telemetry.probes.insert(
                m.measure_id.clone(),
                tutorlang::TelemetryReading {
                    val,
                    vec: [val, 0.0],
                    pts,
                    frame_seq: self.tick,
                    sim_epoch: self.epoch,
                    sim_time: self.sim_time,
                },
            );
        }
    }

    /// 将网格场指定通道（或虚拟 `"speed"` 通道）渲染为 2D RGBA 热图缓冲（供 `SimWorld::render_backdrop_fields` 消费）。
    pub fn render_grid_rgba_2d(
        &self,
        state_id: &str,
        channel: &str,
        slice: Option<tutorlang::SimSliceSpec>,
        cmap: &str,
        range: Option<[f64; 2]>,
        opacity: f64,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let gr = self.grids.get(state_id)?;
        let [nx, ny, nz] = gr.dims;
        let cells = gr.cells();
        let is_speed = channel == "speed";
        let is_vort = channel == "vorticity";
        let vx_slot = gr
            .scalar_slot("vel", Some(0))
            .or_else(|| gr.scalar_slot("vx", None));
        let vy_slot = gr
            .scalar_slot("vel", Some(1))
            .or_else(|| gr.scalar_slot("vy", None));
        let vz_slot = gr
            .scalar_slot("vel", Some(2))
            .or_else(|| gr.scalar_slot("vz", None));
        let direct_slot = if is_speed || is_vort {
            None
        } else {
            gr.scalar_slot(channel, None).or(Some(0))
        };
        let eval_cell = |idx: usize| -> f64 {
            if is_speed {
                let vx = vx_slot.map_or(0.0, |s| f64::from(gr.buf[s * cells + idx]));
                let vy = vy_slot.map_or(0.0, |s| f64::from(gr.buf[s * cells + idx]));
                let vz = vz_slot.map_or(0.0, |s| f64::from(gr.buf[s * cells + idx]));
                (vx * vx + vy * vy + vz * vz).sqrt()
            } else if is_vort {
                let ix = idx % nx;
                let iy = (idx / nx) % ny;
                let iz = idx / (nx * ny);
                let xm = ix.saturating_sub(1);
                let xp = (ix + 1).min(nx - 1);
                let ym = iy.saturating_sub(1);
                let yp = (iy + 1).min(ny - 1);
                let base = iz * ny * nx;
                let dvydx = vy_slot.map_or(0.0, |s| {
                    (f64::from(gr.buf[s * cells + base + iy * nx + xp])
                        - f64::from(gr.buf[s * cells + base + iy * nx + xm]))
                        / (2.0 * gr.hx.max(1e-6))
                });
                let dvxdy = vx_slot.map_or(0.0, |s| {
                    (f64::from(gr.buf[s * cells + base + yp * nx + ix])
                        - f64::from(gr.buf[s * cells + base + ym * nx + ix]))
                        / (2.0 * gr.hy.max(1e-6))
                });
                dvydx - dvxdy
            } else {
                let s = direct_slot.unwrap_or(0);
                f64::from(gr.buf[s * cells + idx])
            }
        };

        let (img_w, img_h, vals, vmin, vmax) = if nz > 1
            && let Some(sl) = slice
            && sl.normal[1].abs() > 0.5
        {
            // y = offset 纵剖面（x-z 平面）
            let t =
                ((sl.offset - gr.bmin[1]) / (gr.bmax[1] - gr.bmin[1]).max(1e-6)).clamp(0.0, 1.0);
            let ky = ((t * (ny - 1) as f64).round() as usize).min(ny - 1);
            let mut vals = vec![0.0_f64; nx * nz];
            let mut vmin = f64::INFINITY;
            let mut vmax = f64::NEG_INFINITY;
            for iz in 0..nz {
                for ix in 0..nx {
                    let v = eval_cell((iz * ny + ky) * nx + ix);
                    vals[iz * nx + ix] = v;
                    if v.is_finite() {
                        vmin = vmin.min(v);
                        vmax = vmax.max(v);
                    }
                }
            }
            (nx, nz, vals, vmin, vmax)
        } else if nz > 1
            && let Some(sl) = slice
            && sl.normal[0].abs() > 0.5
        {
            // x = offset 纵剖面（y-z 平面）
            let t =
                ((sl.offset - gr.bmin[0]) / (gr.bmax[0] - gr.bmin[0]).max(1e-6)).clamp(0.0, 1.0);
            let kx = ((t * (nx - 1) as f64).round() as usize).min(nx - 1);
            let mut vals = vec![0.0_f64; ny * nz];
            let mut vmin = f64::INFINITY;
            let mut vmax = f64::NEG_INFINITY;
            for iz in 0..nz {
                for iy in 0..ny {
                    let v = eval_cell((iz * ny + iy) * nx + kx);
                    vals[iz * ny + iy] = v;
                    if v.is_finite() {
                        vmin = vmin.min(v);
                        vmax = vmax.max(v);
                    }
                }
            }
            (ny, nz, vals, vmin, vmax)
        } else {
            let kz = if nz <= 1 {
                0
            } else if let Some(sl) = slice {
                let t = ((sl.offset - gr.bmin[2]) / (gr.bmax[2] - gr.bmin[2]).max(1e-6))
                    .clamp(0.0, 1.0);
                ((t * (nz - 1) as f64).round() as usize).min(nz - 1)
            } else {
                nz / 2
            };
            let mut vals = vec![0.0_f64; nx * ny];
            let mut vmin = f64::INFINITY;
            let mut vmax = f64::NEG_INFINITY;
            for iy in 0..ny {
                for ix in 0..nx {
                    let v = eval_cell((kz * ny + iy) * nx + ix);
                    vals[iy * nx + ix] = v;
                    if v.is_finite() {
                        vmin = vmin.min(v);
                        vmax = vmax.max(v);
                    }
                }
            }
            (nx, ny, vals, vmin, vmax)
        };
        let (lo, hi) = match range {
            Some([a, b]) if (b - a).abs() > 1e-12 => (a, b),
            _ => {
                if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin).abs() < 1e-12 {
                    (0.0, 1.0)
                } else {
                    (vmin, vmax)
                }
            }
        };
        let inv = 1.0 / (hi - lo).max(1e-12);
        let alpha_u8 = (opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
        let mut rgba = vec![0u8; img_w * img_h * 4];
        for iy in 0..img_h {
            // 屏幕坐标系纵轴向下翻转（世界 y / z 大在上方）
            let src_y = img_h - 1 - iy;
            for ix in 0..img_w {
                let v = vals[src_y * img_w + ix];
                let t = ((v - lo) * inv).clamp(0.0, 1.0);
                let c = tutorlang::sample_scalar_colormap(cmap, t, opacity);
                let p = (iy * img_w + ix) * 4;
                rgba[p] = c[0];
                rgba[p + 1] = c[1];
                rgba[p + 2] = c[2];
                rgba[p + 3] = alpha_u8.min(c[3]);
            }
        }
        Some((img_w as u32, img_h as u32, rgba))
    }

    pub fn from_compiled(compiled: CompiledScenePlan) -> Result<Self> {
        let mut inputs = HashMap::new();
        for inp in &compiled.spec.inputs {
            if let Some(v) = inp.numeric_init {
                inputs.insert(inp.input_id.clone(), v);
            }
        }
        let dt = compiled.spec.dt;
        let mut rt = Self {
            compiled,
            epoch: 0,
            tick: 0,
            sim_time: 0.0,
            dt,
            input_version: 0,
            inputs,
            scalars: HashMap::new(),
            grids: HashMap::new(),
            points: HashMap::new(),
            bodies: HashMap::new(),
            graphs: HashMap::new(),
            contact_ledgers: HashMap::new(),
            exchange_ledgers: HashMap::new(),
            dispatch_log: Vec::new(),
            pipeline_compile_count: 0,
            allow_gpu: true,
            gpu_owner_id: NEXT_PLAN_GPU_OWNER.fetch_add(1, Ordering::Relaxed),
            gpu_stepped_points: HashSet::new(),
            #[cfg(not(target_arch = "wasm32"))]
            field_gpu_pipelines: HashMap::new(),
        };
        rt.init_all_states()?;
        Ok(rt)
    }

    pub fn set_allow_gpu(&mut self, allow: bool) {
        self.allow_gpu = allow;
    }

    pub fn reset(&mut self) -> Result<()> {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let Some(mgpu) = crate::sim_matter::matter_gpu() {
            for sid in self.points.keys() {
                mgpu.drop_world(self.gpu_owner_id, &self.compiled.spec.scene_id, sid);
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.tick = 0;
        self.sim_time = 0.0;
        self.scalars.clear();
        self.grids.clear();
        self.points.clear();
        self.bodies.clear();
        self.graphs.clear();
        self.gpu_stepped_points.clear();
        for ledger in self.contact_ledgers.values_mut() {
            ledger.clear_for_epoch(self.epoch);
        }
        self.exchange_ledgers.clear();
        self.init_all_states()
    }

    /// 热更新外生输入值（仅更新参数值与 `input_version`，绝不触发管线重编译）。
    pub fn set_input(&mut self, input_id: &str, val: f64) {
        self.inputs.insert(input_id.to_owned(), val);
        self.input_version = self.input_version.wrapping_add(1);
    }

    /// 步边界拖拽注入 0D 内生状态通道（`vary(pend.theta)`）。
    pub fn inject_scalar_channel(&mut self, state_id: &str, ch: &str, val: f64) -> Result<()> {
        let sc = self
            .scalars
            .get_mut(state_id)
            .ok_or_else(|| anyhow::anyhow!("找不到 0D 状态 `{state_id}`"))?;
        let pos = sc
            .channels
            .iter()
            .position(|c| c == ch)
            .ok_or_else(|| anyhow::anyhow!("0D 状态 `{state_id}` 中找不到通道 `{ch}`"))?;
        sc.values[pos] = val;
        Ok(())
    }

    fn init_all_states(&mut self) -> Result<()> {
        let states = self.compiled.spec.states.clone();
        for st in &states {
            match &st.domain {
                DomainDeclSpec::Scalar => {
                    let channels: Vec<String> =
                        st.channels.iter().map(|c| c.name.clone()).collect();
                    let values: Vec<f64> = st
                        .channels
                        .iter()
                        .map(|c| c.init_values.first().copied().unwrap_or(0.0))
                        .collect();
                    let bounds: Vec<Option<[f64; 2]>> = st
                        .channels
                        .iter()
                        .map(|c| {
                            c.bounds.map(|[lo, hi]| {
                                [lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY)]
                            })
                        })
                        .collect();
                    self.scalars.insert(
                        st.state_id.clone(),
                        ScalarStateRt {
                            channels,
                            values,
                            bounds,
                        },
                    );
                }
                DomainDeclSpec::Grid {
                    dims,
                    bounds_min,
                    bounds_max,
                    default_edge,
                    regions,
                    solids,
                } => {
                    let mut grid =
                        self.build_grid_state(st, *dims, *bounds_min, *bounds_max, *default_edge)?;
                    grid.regions = regions.clone();
                    grid.solids = solids.clone();
                    apply_grid_regions_and_solids(&mut grid);
                    self.grids.insert(st.state_id.clone(), grid);
                }
                DomainDeclSpec::Points {
                    count,
                    bounds_min,
                    bounds_max,
                    spawn_min,
                    spawn_max,
                    is_3d,
                    species,
                    init_temp,
                    seed,
                    ..
                } => {
                    let pts = build_points_state(
                        st,
                        *count as usize,
                        *bounds_min,
                        *bounds_max,
                        *spawn_min,
                        *spawn_max,
                        *is_3d,
                        species,
                        *init_temp,
                        *seed,
                    );
                    self.points.insert(st.state_id.clone(), pts);
                }
                DomainDeclSpec::Bodies { bodies, solids, .. } => {
                    let mut list = Vec::with_capacity(bodies.len());
                    let mut id_to_idx = HashMap::new();
                    for (idx, b) in bodies.iter().enumerate() {
                        id_to_idx.insert(b.id.clone(), idx);
                        list.push(RigidBodyRt {
                            decl: b.clone(),
                            pos: b.at,
                            rot: b.rot,
                            vel: [0.0; 3],
                            omega: 0.0,
                            pending_force: [0.0; 3],
                            pending_torque: 0.0,
                            last_net_force: [0.0; 3],
                            last_net_torque: 0.0,
                        });
                    }
                    // 收集安装到该刚体状态的关节约束
                    let mut joints = Vec::new();
                    for r in &self.compiled.spec.rules {
                        if let RuleDeclSpec::RigidDynamics {
                            body_state_id,
                            joints: js,
                            ..
                        } = r
                            && body_state_id == &st.state_id
                        {
                            joints.extend(js.iter().cloned());
                        }
                    }
                    self.bodies.insert(
                        st.state_id.clone(),
                        BodiesStateRt {
                            bodies: list,
                            id_to_idx,
                            joints,
                            solids: solids.clone(),
                            active_drag: None,
                            rapier2d: None,
                        },
                    );
                }
                DomainDeclSpec::Graph {
                    nodes,
                    edges,
                    directed,
                    ..
                } => {
                    let gr = build_graph_state(st, nodes, edges, *directed);
                    self.graphs.insert(st.state_id.clone(), gr);
                }
            }
        }
        Ok(())
    }

    fn build_grid_state(
        &self,
        st: &SimStateDeclSpec,
        dims: [u32; 3],
        bmin: [f64; 3],
        bmax: [f64; 3],
        default_edge: PlanEdgeMode,
    ) -> Result<GridStateRt> {
        let nx = dims[0] as usize;
        let ny = dims[1] as usize;
        let nz = dims[2].max(1) as usize;
        let cells = nx * ny * nz;
        let [hx, hy, hz] = st.domain.grid_spacings();
        let mut channels = Vec::new();
        let mut channel_arities = Vec::new();
        let mut channel_offsets = Vec::new();
        let mut edges = Vec::new();
        let mut bounds = Vec::new();
        let mut offset = 0usize;
        for ch in &st.channels {
            let arity = ch.kind.arity();
            channels.push(ch.name.clone());
            channel_arities.push(arity);
            channel_offsets.push(offset);
            let em = plan_edge_to_sym(ch.edge_mode.unwrap_or(default_edge));
            let br = ch.bounds.map(|[lo, hi]| {
                [
                    lo.unwrap_or(f64::NEG_INFINITY) as f32,
                    hi.unwrap_or(f64::INFINITY) as f32,
                ]
            });
            for _ in 0..arity {
                edges.push(em);
                bounds.push(br);
            }
            offset += arity;
        }
        let mut buf = vec![0.0_f32; offset * cells];
        for (ci, ch) in st.channels.iter().enumerate() {
            let base = channel_offsets[ci];
            if ch.has_init_fn
                && let Some(init_ssa) = self
                    .compiled
                    .init_ssas
                    .get(&(st.state_id.clone(), ch.name.clone()))
            {
                let params = self.collect_rule_params_f64(init_ssa);
                let single = eval_sym_init_field_f32(
                    init_ssa,
                    &params,
                    FieldGridCtx {
                        dims: [nx, ny, nz],
                        bmin,
                        bmax,
                        t: 0.0,
                        dt: self.dt,
                        step_seq: 0,
                    },
                )?;
                buf[base * cells..(base + 1) * cells].copy_from_slice(&single[..cells]);
            } else {
                for comp in 0..channel_arities[ci] {
                    let v = ch.init_values.get(comp).copied().unwrap_or(0.0) as f32;
                    let off = (base + comp) * cells;
                    buf[off..off + cells].fill(v);
                }
            }
        }
        Ok(GridStateRt {
            dims: [nx, ny, nz],
            bmin,
            bmax,
            hx,
            hy,
            hz,
            channels,
            channel_arities,
            channel_offsets,
            n_scalars: offset,
            edges,
            bounds,
            regions: Vec::new(),
            solids: Vec::new(),
            buf,
            last_div_before_proj: 0.0,
            last_div_after_proj: 0.0,
        })
    }

    fn collect_rule_params_f64(&self, rule: &CompiledSymRule) -> Vec<f64> {
        rule.param_bindings
            .iter()
            .map(|b| {
                self.inputs
                    .get(&b.input_id)
                    .copied()
                    .unwrap_or(b.default_val)
            })
            .collect()
    }

    fn collect_rule_params_f32(&self, rule: &CompiledSymRule) -> Vec<f32> {
        rule.param_bindings
            .iter()
            .map(|b| {
                self.inputs
                    .get(&b.input_id)
                    .copied()
                    .unwrap_or(b.default_val) as f32
            })
            .collect()
    }

    fn resolve_input(&self, id: &Option<String>, fallback: f64) -> f64 {
        match id {
            Some(k) => self.inputs.get(k).copied().unwrap_or(fallback),
            None => fallback,
        }
    }

    fn take_snapshot(&self) -> WorldSnapshot {
        WorldSnapshot {
            scalars: self.scalars.clone(),
            grids: self.grids.clone(),
        }
    }

    /// 推进一个公共逻辑 tick（输入在区间开始冻结，速度倍率只应用一次，提交成功后场景时钟前进）。
    pub fn step_tick(&mut self, speed_scale: f64) -> Result<()> {
        let Some(plan) = self.compiled.spec.plan.clone() else {
            return Ok(());
        };
        let eff_dt = self.dt * speed_scale.max(0.0);
        if eff_dt <= 0.0 {
            return Ok(());
        }
        self.gpu_stepped_points.clear();
        let step_start_snap = self.take_snapshot();
        self.exec_plan_node(&plan, eff_dt, self.sim_time, 0, &step_start_snap)?;
        self.sim_time += eff_dt;
        self.tick = self.tick.wrapping_add(1);
        Ok(())
    }

    /// 确定性推进 `n` 个逻辑 tick。
    pub fn step_ticks(&mut self, n: usize, speed_scale: f64) -> Result<()> {
        for _ in 0..n {
            self.step_tick(speed_scale)?;
        }
        Ok(())
    }

    fn find_rule(&self, rule_id: &str) -> Result<RuleDeclSpec> {
        self.compiled
            .spec
            .rules
            .iter()
            .find(|r| r.rule_id() == rule_id)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("计划引用了未知规则 `{rule_id}`"))
    }

    fn exec_plan_node(
        &mut self,
        node: &PlanNodeSpec,
        dt: f64,
        t: f64,
        substep_idx: u32,
        step_start_snap: &WorldSnapshot,
    ) -> Result<()> {
        match node {
            PlanNodeSpec::Rule { rule_id } => {
                let r = self.find_rule(rule_id)?;
                self.exec_group_rules(&[r], None, dt, t, substep_idx, step_start_snap)
            }
            PlanNodeSpec::Substep { count, child } => {
                let n = (*count).max(1);
                let sub_dt = dt / f64::from(n);
                for s in 0..n {
                    self.exec_plan_node(
                        child,
                        sub_dt,
                        t + f64::from(s) * sub_dt,
                        s,
                        step_start_snap,
                    )?;
                }
                Ok(())
            }
            PlanNodeSpec::Split { children } => {
                // 首版一阶 Lie 分裂：每个子算子作用完整区间 dt，前一项提交后供后一项读取，公共时钟只增一次 dt
                for c in children {
                    self.exec_plan_node(c, dt, t, substep_idx, step_start_snap)?;
                }
                Ok(())
            }
            PlanNodeSpec::Group {
                children,
                integrator,
            } => {
                let mut leaf_rules = Vec::new();
                let mut nested_nodes = Vec::new();
                for c in children {
                    match c {
                        PlanNodeSpec::Rule { rule_id } => leaf_rules.push(self.find_rule(rule_id)?),
                        other => nested_nodes.push(other.clone()),
                    }
                }
                if !leaf_rules.is_empty() {
                    self.exec_group_rules(
                        &leaf_rules,
                        *integrator,
                        dt,
                        t,
                        substep_idx,
                        step_start_snap,
                    )?;
                }
                for n in &nested_nodes {
                    self.exec_plan_node(n, dt, t, substep_idx, step_start_snap)?;
                }
                Ok(())
            }
        }
    }

    fn exec_group_rules(
        &mut self,
        rules: &[RuleDeclSpec],
        group_integrator: Option<PlanIntegrator>,
        dt: f64,
        t: f64,
        substep_idx: u32,
        step_start_snap: &WorldSnapshot,
    ) -> Result<()> {
        let mut rate_rules = Vec::new();
        let mut step_rules = Vec::new();
        let mut force_rules = Vec::new();
        let mut exchange_rules = Vec::new();
        let mut other_rules = Vec::new();

        for r in rules {
            match r {
                RuleDeclSpec::Rate { .. } => rate_rules.push(r.clone()),
                RuleDeclSpec::Step { .. } => step_rules.push(r.clone()),
                RuleDeclSpec::Force { .. } => force_rules.push(r.clone()),
                RuleDeclSpec::Exchange { .. } => exchange_rules.push(r.clone()),
                _ => other_rules.push(r.clone()),
            }
        }

        // 1. 同组连续 Rate 规则：共享同一积分器与全部 RK 阶段快照，同阶段求导数和后统一更新
        if !rate_rules.is_empty() {
            let eff_int = group_integrator.unwrap_or_else(|| match &rate_rules[0] {
                RuleDeclSpec::Rate { integrator, .. } => *integrator,
                _ => PlanIntegrator::Rk2,
            });
            self.exec_rate_group(&rate_rules, eff_int, dt, t, step_start_snap)?;
        }

        // 2. 同组 Force 规则：按目标聚合所有力，只做一次 F/m 与一次位置推进
        if !force_rules.is_empty() {
            self.exec_force_group(&force_rules, dt, t, step_start_snap)?;
        }

        // 3. 同组 Exchange 规则：全阶段冻结快照生成全部申请，按实际供体聚合同比限幅，一次写回
        if !exchange_rules.is_empty() {
            self.exec_exchange_stage(&exchange_rules, dt, t)?;
        }

        // 4. 离散 Step 规则：从冻结快照计算并一次提交
        if !step_rules.is_empty() {
            self.exec_step_group(&step_rules, dt, t, step_start_snap)?;
        }

        // 5. 其余单算子（Thermostat / Contact / SurfaceLoad / Incompressible / RigidDynamics）
        for r in &other_rules {
            match r {
                RuleDeclSpec::Thermostat {
                    target_state_id,
                    temp,
                    temp_input,
                    rate,
                    ..
                } => {
                    let target_t = self.resolve_input(temp_input, *temp);
                    self.exec_thermostat(target_state_id, target_t, *rate, dt)?;
                }
                RuleDeclSpec::Contact {
                    rule_id,
                    event_id,
                    a_state_id,
                    b_target,
                    restitution,
                } => {
                    self.exec_contact(
                        rule_id,
                        event_id,
                        a_state_id,
                        b_target,
                        *restitution,
                        dt,
                        t,
                        substep_idx,
                    )?;
                }
                RuleDeclSpec::SurfaceLoad {
                    rule_id,
                    field_state_id,
                    body,
                    pin_values,
                    sample_offset_cells,
                    scale,
                } => {
                    self.exec_surface_load(
                        rule_id,
                        field_state_id,
                        body,
                        pin_values,
                        *sample_offset_cells,
                        *scale,
                        t,
                    )?;
                }
                RuleDeclSpec::Incompressible {
                    rule_id,
                    field_state_id,
                    vel_channel,
                    pressure_channel,
                    density,
                    iters,
                    predict_ops,
                    boundaries,
                    advect_scalars,
                } => {
                    self.exec_incompressible(
                        rule_id,
                        field_state_id,
                        vel_channel,
                        pressure_channel,
                        *density,
                        *iters,
                        predict_ops,
                        boundaries,
                        advect_scalars,
                        dt,
                    )?;
                }
                RuleDeclSpec::RigidDynamics {
                    body_state_id,
                    joints,
                    substeps,
                    ..
                } => {
                    self.exec_rigid_dynamics(body_state_id, joints, *substeps, dt)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.1 连续 Rate 组积分（Euler / 显式中点 RK2，严禁改变数学结果的静默融合）
    // -------------------------------------------------------------------------

    fn eval_rate_group_derivs(
        &self,
        rules: &[RuleDeclSpec],
        stage_snap: &WorldSnapshot,
        step_start_snap: &WorldSnapshot,
        committed_snap: &WorldSnapshot,
        t: f64,
        dt: f64,
    ) -> Result<(HashMap<String, Vec<f64>>, HashMap<String, Vec<f32>>)> {
        let mut scalar_derivs: HashMap<String, Vec<f64>> = HashMap::new();
        let mut grid_derivs: HashMap<String, Vec<f32>> = HashMap::new();
        let ext = SnapshotExtProvider {
            stage: stage_snap,
            step_start: step_start_snap,
            committed: committed_snap,
        };

        for r in rules {
            let RuleDeclSpec::Rate {
                rule_id,
                target_state_id,
                ..
            } = r
            else {
                continue;
            };
            let ssa = self
                .compiled
                .rule_ssas
                .get(rule_id)
                .ok_or_else(|| anyhow::anyhow!("找不到规则 `{rule_id}` 编译 SSA"))?;
            if let Some(sc) = stage_snap.scalars.get(target_state_id) {
                let params = self.collect_rule_params_f64(ssa);
                let mut out = vec![0.0_f64; sc.values.len()];
                eval_sym_system_f64_ext(
                    ssa, &sc.values, &params, t, dt, self.tick, &ext, &mut out,
                )?;
                let acc = scalar_derivs
                    .entry(target_state_id.clone())
                    .or_insert_with(|| vec![0.0_f64; sc.values.len()]);
                for k in 0..acc.len() {
                    if ssa.update_ids.get(k).and_then(|u| *u).is_some() {
                        acc[k] += out[k];
                    }
                }
            } else if let Some(gr) = stage_snap.grids.get(target_state_id) {
                let params = self.collect_rule_params_f32(ssa);
                let mut rates = vec![0.0_f32; gr.buf.len()];
                let ctx = FieldGridCtx {
                    dims: gr.dims,
                    bmin: gr.bmin,
                    bmax: gr.bmax,
                    t,
                    dt,
                    step_seq: self.tick,
                };
                eval_sym_field_rates_f32_ext(
                    ssa, &params, &gr.buf, ctx, &gr.edges, &ext, &mut rates,
                )?;
                let acc = grid_derivs
                    .entry(target_state_id.clone())
                    .or_insert_with(|| vec![0.0_f32; gr.buf.len()]);
                for i in 0..acc.len() {
                    acc[i] += rates[i];
                }
            }
        }
        Ok((scalar_derivs, grid_derivs))
    }

    fn exec_rate_group(
        &mut self,
        rules: &[RuleDeclSpec],
        integrator: PlanIntegrator,
        dt: f64,
        t: f64,
        step_start_snap: &WorldSnapshot,
    ) -> Result<()> {
        // 先处理非 0D/Grid 的单独载体（Graph / Points / Bodies）
        let mut scalar_or_grid_rules = Vec::new();
        for r in rules {
            let RuleDeclSpec::Rate {
                rule_id,
                target_state_id,
                substeps,
                ..
            } = r
            else {
                continue;
            };
            if self.scalars.contains_key(target_state_id)
                || self.grids.contains_key(target_state_id)
            {
                scalar_or_grid_rules.push(r.clone());
                continue;
            }
            let ssa = self
                .compiled
                .rule_ssas
                .get(rule_id)
                .ok_or_else(|| anyhow::anyhow!("找不到规则 `{rule_id}` 编译 SSA"))?
                .clone();
            if self.graphs.contains_key(target_state_id) {
                let params = self.collect_rule_params_f32(&ssa);
                let gr = self.graphs.get_mut(target_state_id).unwrap();
                let sub = (*substeps).max(1);
                let dt_sub = (dt / f64::from(sub)) as f32;
                let sym_int = match integrator {
                    PlanIntegrator::Euler => RuleIntegrator::Euler,
                    _ => RuleIntegrator::Rk2,
                };
                for s in 0..sub {
                    let mut next = gr.cur_nodes.clone();
                    let ctx = GraphStepCtx {
                        n_nodes: gr.n_nodes,
                        n_edges: gr.n_edges,
                        t: (t + f64::from(s) * f64::from(dt_sub)) as f32,
                        dt: dt_sub,
                        step_seq: (self.tick as u32).wrapping_add(s),
                    };
                    step_sym_graph_f32(
                        &ssa,
                        &params,
                        &gr.csr_undir,
                        &gr.csr_in,
                        &gr.csr_out,
                        &gr.cur_nodes,
                        &gr.cur_edges,
                        &mut next,
                        ctx,
                        sym_int,
                        &vec![None; gr.node_channels.len()],
                    )?;
                    gr.cur_nodes = next;
                }
                self.dispatch_log.push(DispatchEntry {
                    tick: self.tick,
                    rule_id: rule_id.clone(),
                    backend: DispatchBackend::Cpu,
                });
            } else if self.points.contains_key(target_state_id) {
                let snap = self.take_snapshot();
                let ext = SnapshotExtProvider {
                    stage: &snap,
                    step_start: step_start_snap,
                    committed: &snap,
                };
                let params = self.collect_rule_params_f64(&ssa);
                let pts = self.points.get_mut(target_state_id).unwrap();
                let meta: Vec<ParticleSpeciesMeta> = pts
                    .species
                    .iter()
                    .map(|sp| ParticleSpeciesMeta {
                        mass: sp.mass,
                        charge: sp.charge,
                        sigma: sp.sigma,
                    })
                    .collect();
                let mut cpu = ParticleCpuState {
                    pos: &mut pts.pos,
                    vel: &mut pts.vel,
                    sp_id: &mut pts.sp_id,
                    attrs: &mut pts.attrs,
                    species: &meta,
                };
                step_sym_particle_f64_ext(
                    &ssa,
                    &params,
                    &mut cpu,
                    ParticleStepCtx {
                        t,
                        dt,
                        step_seq: self.tick,
                        is_3d: pts.is_3d,
                    },
                    &ext,
                )?;
                self.dispatch_log.push(DispatchEntry {
                    tick: self.tick,
                    rule_id: rule_id.clone(),
                    backend: DispatchBackend::Cpu,
                });
            } else if self.bodies.contains_key(target_state_id) {
                let snap = self.take_snapshot();
                let ext = SnapshotExtProvider {
                    stage: &snap,
                    step_start: step_start_snap,
                    committed: &snap,
                };
                let params = self.collect_rule_params_f64(&ssa);
                let tick = self.tick;
                let b_rt = self.bodies.get_mut(target_state_id).unwrap();
                for b in &mut b_rt.bodies {
                    if b.decl.fixed {
                        continue;
                    }
                    let mut out = [0.0_f64; 4];
                    let st = [b.vel[0], b.vel[1], b.vel[2], b.omega];
                    eval_sym_system_f64_ext(&ssa, &st, &params, t, dt, tick, &ext, &mut out)?;
                    b.pending_force[0] += b.decl.mass * out[0];
                    b.pending_force[1] += b.decl.mass * out[1];
                    b.pending_force[2] += b.decl.mass * out[2];
                    if !b.decl.lock_rot {
                        let inv_i = b.inv_inertia();
                        if inv_i > 0.0 {
                            b.pending_torque += out[3] / inv_i;
                        }
                    }
                }
            }
        }

        if scalar_or_grid_rules.is_empty() {
            return Ok(());
        }

        // 原生 Metal WGSL 网格场计算加速路径：纯单场规则优先走 GPU，滑块改参零重编译。
        if self.allow_gpu
            && scalar_or_grid_rules.len() == 1
            && let RuleDeclSpec::Rate {
                rule_id,
                target_state_id,
                substeps,
                ..
            } = &scalar_or_grid_rules[0]
            && self.grids.contains_key(target_state_id)
            && self.try_dispatch_grid_rule_gpu(
                rule_id,
                target_state_id,
                integrator,
                *substeps,
                dt,
                t,
            )?
        {
            return Ok(());
        }

        // 0D 标量系统 Rk45 专属高精度路径（如 Hodgkin-Huxley 刚性/多尺度方程）
        if scalar_or_grid_rules.len() == 1
            && integrator == PlanIntegrator::Rk45
            && let RuleDeclSpec::Rate {
                rule_id,
                target_state_id,
                substeps,
                ..
            } = &scalar_or_grid_rules[0]
            && self.scalars.contains_key(target_state_id)
            && let Some(ssa) = self.compiled.rule_ssas.get(rule_id).cloned()
            && ssa.ext_resources.is_empty()
        {
            let params = self.collect_rule_params_f64(&ssa);
            let sub = (*substeps).max(1);
            let sub_dt = dt / f64::from(sub);
            let mut t_cur = t;
            let mut seq = self.tick;
            if let Some(sc) = self.scalars.get_mut(target_state_id) {
                for _ in 0..sub {
                    step_sym_system_f64(
                        &ssa,
                        &mut sc.values,
                        &params,
                        &mut t_cur,
                        sub_dt,
                        &mut seq,
                        RuleIntegrator::Rk45,
                        &sc.bounds,
                    )?;
                }
            }
            self.dispatch_log.push(DispatchEntry {
                tick: self.tick,
                rule_id: rule_id.clone(),
                backend: DispatchBackend::Cpu,
            });
            return Ok(());
        }

        let max_sub = scalar_or_grid_rules
            .iter()
            .filter_map(|r| match r {
                RuleDeclSpec::Rate { substeps, .. } => Some(*substeps),
                _ => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        let sub_dt = dt / f64::from(max_sub);
        let committed_snap = self.take_snapshot();

        for s in 0..max_sub {
            let t_sub = t + f64::from(s) * sub_dt;
            let y0 = self.take_snapshot();
            let (k1_sc, k1_gr) = self.eval_rate_group_derivs(
                &scalar_or_grid_rules,
                &y0,
                step_start_snap,
                &committed_snap,
                t_sub,
                sub_dt,
            )?;

            match integrator {
                PlanIntegrator::Euler | PlanIntegrator::Step => {
                    for (sid, d) in k1_sc {
                        let sc = self.scalars.get_mut(&sid).unwrap();
                        for i in 0..sc.values.len() {
                            let mut nv = sc.values[i] + sub_dt * d[i];
                            if let Some([lo, hi]) = sc.bounds.get(i).copied().flatten() {
                                nv = nv.clamp(lo, hi);
                            }
                            sc.values[i] = nv;
                        }
                    }
                    for (sid, d) in k1_gr {
                        let gr = self.grids.get_mut(&sid).unwrap();
                        let h = sub_dt as f32;
                        let cells = gr.cells();
                        for slot in 0..gr.n_scalars {
                            let off = slot * cells;
                            let br = gr.bounds.get(slot).copied().flatten();
                            for i in 0..cells {
                                let mut nv = gr.buf[off + i] + h * d[off + i];
                                if let Some([lo, hi]) = br {
                                    nv = nv.clamp(lo, hi);
                                }
                                gr.buf[off + i] = nv;
                            }
                        }
                    }
                }
                PlanIntegrator::Rk2 | PlanIntegrator::Rk45 => {
                    // 显式中点 RK2：Y_mid = Y_0 + 0.5*dt*k1，在 Y_mid 上求全部导数和 k2，Y_1 = Y_0 + dt*k2
                    let mut y_mid = y0.clone();
                    for (sid, d) in &k1_sc {
                        let sc = y_mid.scalars.get_mut(sid).unwrap();
                        for i in 0..sc.values.len() {
                            let mut nv = sc.values[i] + 0.5 * sub_dt * d[i];
                            if let Some([lo, hi]) = sc.bounds.get(i).copied().flatten() {
                                nv = nv.clamp(lo, hi);
                            }
                            sc.values[i] = nv;
                        }
                    }
                    for (sid, d) in &k1_gr {
                        let gr = y_mid.grids.get_mut(sid).unwrap();
                        let half = (0.5 * sub_dt) as f32;
                        for i in 0..gr.buf.len() {
                            gr.buf[i] += half * d[i];
                        }
                    }
                    let (k2_sc, k2_gr) = self.eval_rate_group_derivs(
                        &scalar_or_grid_rules,
                        &y_mid,
                        step_start_snap,
                        &committed_snap,
                        t_sub + 0.5 * sub_dt,
                        sub_dt,
                    )?;
                    for (sid, d) in k2_sc {
                        let sc = self.scalars.get_mut(&sid).unwrap();
                        for i in 0..sc.values.len() {
                            let mut nv = y0.scalars[&sid].values[i] + sub_dt * d[i];
                            if let Some([lo, hi]) = sc.bounds.get(i).copied().flatten() {
                                nv = nv.clamp(lo, hi);
                            }
                            sc.values[i] = nv;
                        }
                    }
                    for (sid, d) in k2_gr {
                        let gr = self.grids.get_mut(&sid).unwrap();
                        let h = sub_dt as f32;
                        let cells = gr.cells();
                        for slot in 0..gr.n_scalars {
                            let off = slot * cells;
                            let br = gr.bounds.get(slot).copied().flatten();
                            for i in 0..cells {
                                let mut nv = y0.grids[&sid].buf[off + i] + h * d[off + i];
                                if let Some([lo, hi]) = br {
                                    nv = nv.clamp(lo, hi);
                                }
                                gr.buf[off + i] = nv;
                            }
                        }
                    }
                }
            }
        }
        for r in &scalar_or_grid_rules {
            self.dispatch_log.push(DispatchEntry {
                tick: self.tick,
                rule_id: r.rule_id().to_owned(),
                backend: DispatchBackend::Cpu,
            });
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.2 离散 Step 组（从冻结快照计算，按已提交步编号）
    // -------------------------------------------------------------------------

    fn exec_step_group(
        &mut self,
        rules: &[RuleDeclSpec],
        dt: f64,
        t: f64,
        step_start_snap: &WorldSnapshot,
    ) -> Result<()> {
        let snap = self.take_snapshot();
        let ext = SnapshotExtProvider {
            stage: &snap,
            step_start: step_start_snap,
            committed: &snap,
        };
        let mut next_scalars: HashMap<String, Vec<f64>> = HashMap::new();
        let mut next_grids: HashMap<String, Vec<f32>> = HashMap::new();
        let mut next_graphs: HashMap<String, Vec<f32>> = HashMap::new();
        let frozen_graphs: HashMap<String, Vec<f32>> = self
            .graphs
            .iter()
            .map(|(k, g)| (k.clone(), g.cur_nodes.clone()))
            .collect();
        for r in rules {
            let RuleDeclSpec::Step {
                rule_id,
                target_state_id,
                substeps,
                ..
            } = r
            else {
                continue;
            };
            let n_sub = (*substeps).max(1);
            let sub_dt = dt / f64::from(n_sub);
            let ssa = self
                .compiled
                .rule_ssas
                .get(rule_id)
                .ok_or_else(|| anyhow::anyhow!("找不到规则 `{rule_id}` 编译 SSA"))?
                .clone();
            if let Some(sc) = snap.scalars.get(target_state_id) {
                let params = self.collect_rule_params_f64(&ssa);
                let mut cur = sc.values.clone();
                let mut out = cur.clone();
                for s in 0..n_sub {
                    eval_sym_system_f64_ext(
                        &ssa,
                        &cur,
                        &params,
                        t + f64::from(s) * sub_dt,
                        sub_dt,
                        self.tick + u64::from(s),
                        &ext,
                        &mut out,
                    )?;
                    for k in 0..cur.len() {
                        if ssa.update_ids.get(k).and_then(|u| *u).is_some() {
                            cur[k] = out[k];
                        }
                    }
                }
                let entry = next_scalars
                    .entry(target_state_id.clone())
                    .or_insert_with(|| sc.values.clone());
                for k in 0..cur.len() {
                    if ssa.update_ids.get(k).and_then(|u| *u).is_some() {
                        entry[k] = cur[k];
                    }
                }
            } else if let Some(gr) = snap.grids.get(target_state_id) {
                let params = self.collect_rule_params_f32(&ssa);
                let mut cur = gr.buf.clone();
                let mut out = cur.clone();
                let cells = gr.cells();
                for s in 0..n_sub {
                    eval_sym_field_rates_f32_ext(
                        &ssa,
                        &params,
                        &cur,
                        FieldGridCtx {
                            dims: gr.dims,
                            bmin: gr.bmin,
                            bmax: gr.bmax,
                            t: t + f64::from(s) * sub_dt,
                            dt: sub_dt,
                            step_seq: self.tick + u64::from(s),
                        },
                        &gr.edges,
                        &ext,
                        &mut out,
                    )?;
                    for (c, uid) in ssa.update_ids.iter().enumerate() {
                        if uid.is_some() {
                            let off = c * cells;
                            let br = gr.bounds.get(c).copied().flatten();
                            for i in 0..cells {
                                let mut nv = out[off + i];
                                if let Some([lo, hi]) = br {
                                    nv = nv.clamp(lo, hi);
                                }
                                cur[off + i] = nv;
                            }
                        }
                    }
                    if !gr.regions.is_empty() || !gr.solids.is_empty() {
                        let mut tmp_gr = gr.clone();
                        tmp_gr.buf = cur;
                        apply_grid_regions_and_solids(&mut tmp_gr);
                        cur = tmp_gr.buf;
                    }
                }
                let entry = next_grids
                    .entry(target_state_id.clone())
                    .or_insert_with(|| gr.buf.clone());
                for (c, uid) in ssa.update_ids.iter().enumerate() {
                    if uid.is_some() {
                        let off = c * cells;
                        entry[off..off + cells].copy_from_slice(&cur[off..off + cells]);
                    }
                }
            } else if self.points.contains_key(target_state_id) {
                let params = self.collect_rule_params_f64(&ssa);
                let pts = self.points.get_mut(target_state_id).unwrap();
                let meta: Vec<ParticleSpeciesMeta> = pts
                    .species
                    .iter()
                    .map(|sp| ParticleSpeciesMeta {
                        mass: sp.mass,
                        charge: sp.charge,
                        sigma: sp.sigma,
                    })
                    .collect();
                for s in 0..n_sub {
                    let mut cpu = ParticleCpuState {
                        pos: &mut pts.pos,
                        vel: &mut pts.vel,
                        sp_id: &mut pts.sp_id,
                        attrs: &mut pts.attrs,
                        species: &meta,
                    };
                    step_sym_particle_f64_ext(
                        &ssa,
                        &params,
                        &mut cpu,
                        ParticleStepCtx {
                            t: t + f64::from(s) * sub_dt,
                            dt: sub_dt,
                            step_seq: self.tick + u64::from(s),
                            is_3d: pts.is_3d,
                        },
                        &ext,
                    )?;
                }
            } else if let Some(gr) = self.graphs.get(target_state_id)
                && let Some(frozen_nodes) = frozen_graphs.get(target_state_id)
            {
                let params = self.collect_rule_params_f32(&ssa);
                let mut next = frozen_nodes.clone();
                let ctx = GraphStepCtx {
                    n_nodes: gr.n_nodes,
                    n_edges: gr.n_edges,
                    t: t as f32,
                    dt: dt as f32,
                    step_seq: self.tick as u32,
                };
                step_sym_graph_f32(
                    &ssa,
                    &params,
                    &gr.csr_undir,
                    &gr.csr_in,
                    &gr.csr_out,
                    frozen_nodes,
                    &gr.cur_edges,
                    &mut next,
                    ctx,
                    RuleIntegrator::Step,
                    &vec![None; gr.node_channels.len()],
                )?;
                let entry = next_graphs
                    .entry(target_state_id.clone())
                    .or_insert_with(|| frozen_nodes.clone());
                for (c, uid) in ssa.update_ids.iter().enumerate() {
                    if uid.is_some() {
                        let off = c * gr.n_nodes;
                        if off + gr.n_nodes <= entry.len() && off + gr.n_nodes <= next.len() {
                            entry[off..off + gr.n_nodes]
                                .copy_from_slice(&next[off..off + gr.n_nodes]);
                        }
                    }
                }
            }
        }
        for (sid, vals) in next_scalars {
            if let Some(sc) = self.scalars.get_mut(&sid) {
                sc.values = vals;
            }
        }
        for (sid, buf) in next_grids {
            if let Some(gr) = self.grids.get_mut(&sid) {
                gr.buf = buf;
                apply_grid_regions_and_solids(gr);
            }
        }
        for (sid, nodes) in next_graphs {
            if let Some(gr) = self.graphs.get_mut(&sid) {
                gr.cur_nodes = nodes;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.3 物理力组（统一 F/m + 显式中点 RK2 推进，支持跨场 em.E.sample(i.pos)）
    // -------------------------------------------------------------------------

    fn eval_particle_forces(
        &self,
        rules: &[&RuleDeclSpec],
        pts: &PointsStateRt,
        pos: &[[f64; 3]],
        vel: &[[f64; 3]],
        snap: &WorldSnapshot,
        step_start_snap: &WorldSnapshot,
        t: f64,
        dt: f64,
    ) -> Result<Vec<[f64; 3]>> {
        let n = pts.count;
        let mut forces = vec![[0.0_f64; 3]; n];
        let ext = SnapshotExtProvider {
            stage: snap,
            step_start: step_start_snap,
            committed: snap,
        };
        for r in rules {
            let RuleDeclSpec::Force { rule_id, force, .. } = r else {
                continue;
            };
            match force {
                ForceRuleKind::Gravity { g, input_g } => {
                    let gx = self.resolve_input(&input_g[0], g[0]);
                    let gy = self.resolve_input(&input_g[1], g[1]);
                    let gz = self.resolve_input(&input_g[2], g[2]);
                    for i in 0..n {
                        let m = pts.species[pts.sp_id[i]].mass;
                        forces[i][0] += m * gx;
                        forces[i][1] += m * gy;
                        if pts.is_3d {
                            forces[i][2] += m * gz;
                        }
                    }
                }
                ForceRuleKind::Mie { eps_mat } => {
                    let n_sp = pts.species.len().max(1);
                    for i in 0..n {
                        let si = pts.sp_id[i];
                        for j in (i + 1)..n {
                            let sj = pts.sp_id[j];
                            let dx = pos[j][0] - pos[i][0];
                            let dy = pos[j][1] - pos[i][1];
                            let dz = if pts.is_3d {
                                pos[j][2] - pos[i][2]
                            } else {
                                0.0
                            };
                            let r2 = dx * dx + dy * dy + dz * dz;
                            let sig = 0.5 * (pts.species[si].sigma + pts.species[sj].sigma);
                            let rcut = 2.5 * sig;
                            if r2 >= rcut * rcut || r2 < 1e-12 {
                                continue;
                            }
                            let eps = eps_mat.get(si * n_sp + sj).copied().unwrap_or(0.0);
                            let r = r2.sqrt();
                            let inv_r = 1.0 / r;
                            // 短程软核排斥 + Mie 吸引
                            let f_mag = if r < sig {
                                18.0 * (sig - r) / sig.max(1e-4)
                            } else if eps > 0.0 {
                                let sr = sig * inv_r;
                                let sr4 = sr * sr * sr * sr;
                                let sr8 = sr4 * sr4;
                                (4.0 * eps * (8.0 * sr8 - 4.0 * sr4) * inv_r).clamp(-80.0, 80.0)
                            } else {
                                0.0
                            };
                            let fx = -f_mag * dx * inv_r;
                            let fy = -f_mag * dy * inv_r;
                            let fz = -f_mag * dz * inv_r;
                            forces[i][0] += fx;
                            forces[i][1] += fy;
                            forces[i][2] += fz;
                            forces[j][0] -= fx;
                            forces[j][1] -= fy;
                            forces[j][2] -= fz;
                        }
                    }
                }
                ForceRuleKind::Coulomb { k, k_input } => {
                    let k_eff = self.resolve_input(k_input, *k);
                    for i in 0..n {
                        let qi = pts.species[pts.sp_id[i]].charge;
                        if qi == 0.0 {
                            continue;
                        }
                        for j in (i + 1)..n {
                            let qj = pts.species[pts.sp_id[j]].charge;
                            if qj == 0.0 {
                                continue;
                            }
                            let dx = pos[j][0] - pos[i][0];
                            let dy = pos[j][1] - pos[i][1];
                            let dz = if pts.is_3d {
                                pos[j][2] - pos[i][2]
                            } else {
                                0.0
                            };
                            let r2 = dx * dx + dy * dy + dz * dz + 0.01;
                            let r = r2.sqrt();
                            let f = k_eff * qi * qj / (r2 * r);
                            forces[i][0] -= f * dx;
                            forces[i][1] -= f * dy;
                            forces[i][2] -= f * dz;
                            forces[j][0] += f * dx;
                            forces[j][1] += f * dy;
                            forces[j][2] += f * dz;
                        }
                    }
                }
                ForceRuleKind::GravConst { g, g_input } => {
                    let g_eff = self.resolve_input(g_input, *g);
                    for i in 0..n {
                        let mi = pts.species[pts.sp_id[i]].mass;
                        for j in (i + 1)..n {
                            let mj = pts.species[pts.sp_id[j]].mass;
                            let dx = pos[j][0] - pos[i][0];
                            let dy = pos[j][1] - pos[i][1];
                            let dz = if pts.is_3d {
                                pos[j][2] - pos[i][2]
                            } else {
                                0.0
                            };
                            let r2 = dx * dx + dy * dy + dz * dz + 0.01;
                            let r = r2.sqrt();
                            let f = g_eff * mi * mj / (r2 * r);
                            forces[i][0] += f * dx;
                            forces[i][1] += f * dy;
                            forces[i][2] += f * dz;
                            forces[j][0] -= f * dx;
                            forces[j][1] -= f * dy;
                            forces[j][2] -= f * dz;
                        }
                    }
                }
                ForceRuleKind::SymForce => {
                    let ssa = self
                        .compiled
                        .rule_ssas
                        .get(rule_id)
                        .ok_or_else(|| anyhow::anyhow!("找不到力规则 `{rule_id}` SSA"))?;
                    let params = self.collect_rule_params_f64(ssa);
                    let mut tmp_pos = pos.to_vec();
                    let mut tmp_vel = vec![[0.0_f64; 3]; n];
                    let mut tmp_sp = pts.sp_id.clone();
                    let mut tmp_attrs = pts.attrs.clone();
                    let meta: Vec<ParticleSpeciesMeta> = pts
                        .species
                        .iter()
                        .map(|sp| ParticleSpeciesMeta {
                            mass: sp.mass,
                            charge: sp.charge,
                            sigma: sp.sigma,
                        })
                        .collect();
                    // 构造临时 3 通道输出规则：ParticleStep 直接把 [fx, fy, fz] 写入 tmp_vel[i]！
                    let mut step_ssa = ssa.clone();
                    step_ssa.mode = tutorlang::SymRuleMode::ParticleStep;
                    step_ssa.channel_names = vec![
                        "vx".to_owned(),
                        "vy".to_owned(),
                        "vz".to_owned(),
                        "x".to_owned(),
                        "y".to_owned(),
                        "z".to_owned(),
                        "species".to_owned(),
                    ];
                    let mut uids = vec![None; 7 + pts.attr_names.len()];
                    uids[0] = ssa.update_ids.first().copied().flatten();
                    uids[1] = ssa.update_ids.get(1).copied().flatten();
                    uids[2] = ssa.update_ids.get(2).copied().flatten();
                    step_ssa.update_ids = uids;
                    // 输入速度采用真实 vel
                    tmp_vel.copy_from_slice(vel);
                    let mut cpu = ParticleCpuState {
                        pos: &mut tmp_pos,
                        vel: &mut tmp_vel,
                        sp_id: &mut tmp_sp,
                        attrs: &mut tmp_attrs,
                        species: &meta,
                    };
                    step_sym_particle_f64_ext(
                        &step_ssa,
                        &params,
                        &mut cpu,
                        ParticleStepCtx {
                            t,
                            dt,
                            step_seq: self.tick,
                            is_3d: pts.is_3d,
                        },
                        &ext,
                    )?;
                    for i in 0..n {
                        forces[i][0] += tmp_vel[i][0];
                        forces[i][1] += tmp_vel[i][1];
                        if pts.is_3d {
                            forces[i][2] += tmp_vel[i][2];
                        }
                    }
                }
            }
        }
        Ok(forces)
    }

    fn exec_force_group(
        &mut self,
        rules: &[RuleDeclSpec],
        dt: f64,
        t: f64,
        step_start_snap: &WorldSnapshot,
    ) -> Result<()> {
        let mut by_target: HashMap<String, Vec<&RuleDeclSpec>> = HashMap::new();
        for r in rules {
            if let RuleDeclSpec::Force {
                target_state_id, ..
            } = r
            {
                by_target
                    .entry(target_state_id.clone())
                    .or_default()
                    .push(r);
            }
        }
        let snap = self.take_snapshot();
        for (target_id, group_rules) in by_target {
            if let Some(b_rt) = self.bodies.get_mut(&target_id) {
                for r in &group_rules {
                    if let RuleDeclSpec::Force {
                        force: ForceRuleKind::Gravity { g, input_g },
                        ..
                    } = r
                    {
                        let gx = match &input_g[0] {
                            Some(k) => self.inputs.get(k).copied().unwrap_or(g[0]),
                            None => g[0],
                        };
                        let gy = match &input_g[1] {
                            Some(k) => self.inputs.get(k).copied().unwrap_or(g[1]),
                            None => g[1],
                        };
                        let gz = match &input_g[2] {
                            Some(k) => self.inputs.get(k).copied().unwrap_or(g[2]),
                            None => g[2],
                        };
                        for b in &mut b_rt.bodies {
                            if !b.decl.fixed {
                                b.pending_force[0] += b.decl.mass * gx;
                                b.pending_force[1] += b.decl.mass * gy;
                                b.pending_force[2] += b.decl.mass * gz;
                            }
                        }
                    }
                }
                continue;
            }
            if !self.points.contains_key(&target_id) {
                continue;
            }
            if self.gpu_stepped_points.contains(&target_id) {
                continue;
            }
            if self.is_points_gpu_2d_eligible(&target_id)
                && self.try_dispatch_points_gpu_2d(&target_id, dt, t)?
            {
                continue;
            }
            let Some(pts_snap) = self.points.get(&target_id).cloned() else {
                continue;
            };
            // 显式中点 RK2（同时推进 v 与 x，洛伦兹纯磁场回旋步长减半呈二阶收敛！）
            let f1 = self.eval_particle_forces(
                &group_rules,
                &pts_snap,
                &pts_snap.pos,
                &pts_snap.vel,
                &snap,
                step_start_snap,
                t,
                dt,
            )?;
            let n = pts_snap.count;
            let mut pos_mid = pts_snap.pos.clone();
            let mut vel_mid = pts_snap.vel.clone();
            for i in 0..n {
                let inv_m = 1.0 / pts_snap.species[pts_snap.sp_id[i]].mass.max(1e-9);
                for k in 0..3 {
                    if k == 2 && !pts_snap.is_3d {
                        continue;
                    }
                    pos_mid[i][k] += 0.5 * dt * pts_snap.vel[i][k];
                    vel_mid[i][k] += 0.5 * dt * f1[i][k] * inv_m;
                }
            }
            let f2 = self.eval_particle_forces(
                &group_rules,
                &pts_snap,
                &pos_mid,
                &vel_mid,
                &snap,
                step_start_snap,
                t + 0.5 * dt,
                dt,
            )?;
            let pts = self.points.get_mut(&target_id).unwrap();
            for i in 0..n {
                let inv_m = 1.0 / pts.species[pts.sp_id[i]].mass.max(1e-9);
                for k in 0..3 {
                    if k == 2 && !pts.is_3d {
                        continue;
                    }
                    pts.pos[i][k] += dt * vel_mid[i][k];
                    pts.vel[i][k] += dt * f2[i][k] * inv_m;
                }
                // 容器壁弹性反射（严格守恒动能）
                let rad = 0.5 * pts.species[pts.sp_id[i]].sigma;
                let max_k = if pts.is_3d { 3 } else { 2 };
                for k in 0..max_k {
                    let lo = pts.bmin[k] + rad;
                    let hi = pts.bmax[k] - rad;
                    if pts.pos[i][k] < lo {
                        pts.pos[i][k] = lo;
                        if pts.vel[i][k] < 0.0 {
                            pts.vel[i][k] = -pts.vel[i][k];
                        }
                    } else if pts.pos[i][k] > hi {
                        pts.pos[i][k] = hi;
                        if pts.vel[i][k] > 0.0 {
                            pts.vel[i][k] = -pts.vel[i][k];
                        }
                    }
                }
            }
            for r in &group_rules {
                self.dispatch_log.push(DispatchEntry {
                    tick: self.tick,
                    rule_id: r.rule_id().to_owned(),
                    backend: DispatchBackend::Cpu,
                });
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.4 全阶段快照守恒交换（彻底消除多边顺序依赖，结构保证 ΔE_total = 0）
    // -------------------------------------------------------------------------

    fn exec_exchange_stage(&mut self, rules: &[RuleDeclSpec], dt: f64, t: f64) -> Result<()> {
        // 统一冻结快照：所有边同时从同一快照生成全部申请
        let points_snap = self.points.clone();
        let grids_snap = self.grids.clone();

        #[derive(Clone)]
        struct PendingTransfer {
            edge_idx: usize,
            pts_state: String,
            p_idx: usize,
            grid_state: String,
            grid_slot: usize,
            cell_idx: usize,
            /// 正值表示从粒子向网格输能，负值表示从网格向粒子输能。
            req_de_p_to_g: f64,
        }

        let mut transfers: Vec<PendingTransfer> = Vec::new();
        let mut edge_ids: Vec<String> = Vec::new();
        let mut scratch = Vec::new();

        for (edge_idx, r) in rules.iter().enumerate() {
            let RuleDeclSpec::Exchange {
                rule_id,
                src,
                dst,
                locate,
                coeff,
                coeff_input,
                has_power_expr,
            } = r
            else {
                continue;
            };
            edge_ids.push(rule_id.clone());

            // 规范化为 (pts_state, grid_state, grid_channel, cv_density, sign)
            let (pts_id, grid_id, grid_ch, _cv_density, sign) = match (src, dst) {
                (
                    EnergyEndpointSpec::KineticEnergy { state_id: pid },
                    EnergyEndpointSpec::ThermalEnergy {
                        state_id: gid,
                        channel,
                        cv_density,
                    },
                ) => (pid.clone(), gid.clone(), channel.clone(), *cv_density, 1.0),
                (
                    EnergyEndpointSpec::ThermalEnergy {
                        state_id: gid,
                        channel,
                        cv_density,
                    },
                    EnergyEndpointSpec::KineticEnergy { state_id: pid },
                ) => (pid.clone(), gid.clone(), channel.clone(), *cv_density, -1.0),
                _ => bail!("当前执行器暂仅支持 KineticEnergy <-> ThermalEnergy 交换"),
            };

            let oob = match locate {
                ExchangeLocateSpec::CellAt { oob_mode, .. } => *oob_mode,
                ExchangeLocateSpec::Identity => ExchangeOobMode::None,
            };
            let pts = points_snap
                .get(&pts_id)
                .ok_or_else(|| anyhow::anyhow!("exchange 找不到粒子状态 `{pts_id}`"))?;
            let gr = grids_snap
                .get(&grid_id)
                .ok_or_else(|| anyhow::anyhow!("exchange 找不到网格状态 `{grid_id}`"))?;
            let slot = gr
                .scalar_slot(&grid_ch, None)
                .ok_or_else(|| anyhow::anyhow!("exchange 找不到网格通道 `{grid_id}.{grid_ch}`"))?;
            let cells = gr.cells();
            let d = pts.dof_per_particle();
            let eff_coeff = self.resolve_input(coeff_input, *coeff);
            let power_ssa = if *has_power_expr {
                self.compiled.rule_ssas.get(rule_id)
            } else {
                None
            };
            let params_f64 = power_ssa
                .map(|s| self.collect_rule_params_f64(s))
                .unwrap_or_default();

            for i in 0..pts.count {
                let p = pts.pos[i];
                let Some(c_idx) = gr.locate_cell(p[0], p[1], p[2], oob) else {
                    continue;
                };
                let m = pts.species[pts.sp_id[i]].mass;
                let v = pts.vel[i];
                let v2 = v[0] * v[0] + v[1] * v[1] + if pts.is_3d { v[2] * v[2] } else { 0.0 };
                let k_i = 0.5 * m * v2;
                let t_p = 2.0 * k_i / d;
                let t_g = f64::from(gr.buf[slot * cells + c_idx]);
                let power_val = if let Some(ssa) = power_ssa {
                    let (a_t, b_t) = if sign > 0.0 { (t_p, t_g) } else { (t_g, t_p) };
                    sign * eval_sym_scalar_f64(ssa, &[a_t, b_t], &params_f64, p, t, &mut scratch)
                } else {
                    // 与旧律对齐：`gamma * (K - d*T/2) = gamma * (d/2) * (T_p - T_cell)`
                    eff_coeff * (0.5 * d) * (t_p - t_g)
                };
                let req = power_val * dt;
                if req.is_finite() && req.abs() > 1e-15 {
                    transfers.push(PendingTransfer {
                        edge_idx,
                        pts_state: pts_id.clone(),
                        p_idx: i,
                        grid_state: grid_id.clone(),
                        grid_slot: slot,
                        cell_idx: c_idx,
                        req_de_p_to_g: req,
                    });
                }
            }
        }

        // 2. 按实际供体聚合同比限幅（本阶段收入不提前用于支出 -> 100% 顺序无关）
        let mut p_out_demand: HashMap<(String, usize), f64> = HashMap::new();
        let mut g_out_demand: HashMap<(String, usize, usize), f64> = HashMap::new();
        for tr in &transfers {
            if tr.req_de_p_to_g > 0.0 {
                *p_out_demand
                    .entry((tr.pts_state.clone(), tr.p_idx))
                    .or_insert(0.0) += tr.req_de_p_to_g;
            } else {
                *g_out_demand
                    .entry((tr.grid_state.clone(), tr.grid_slot, tr.cell_idx))
                    .or_insert(0.0) += -tr.req_de_p_to_g;
            }
        }

        // 计算每个供体的统一缩放系数 `scale in [0, 1]`
        let mut p_scale: HashMap<(String, usize), f64> = HashMap::new();
        for ((pid, i), dem) in &p_out_demand {
            let pts = &points_snap[pid];
            let m = pts.species[pts.sp_id[*i]].mass;
            let v = pts.vel[*i];
            let v2 = v[0] * v[0] + v[1] * v[1] + if pts.is_3d { v[2] * v[2] } else { 0.0 };
            let avail = (0.5 * m * v2 * 0.98).max(0.0);
            let sc = if *dem > avail && *dem > 0.0 {
                avail / *dem
            } else {
                1.0
            };
            p_scale.insert((pid.clone(), *i), sc);
        }

        let mut g_cv_map: HashMap<(String, usize), f64> = HashMap::new();
        for r in rules {
            if let RuleDeclSpec::Exchange { src, dst, .. } = r {
                for ep in [src, dst] {
                    if let EnergyEndpointSpec::ThermalEnergy {
                        state_id,
                        channel,
                        cv_density,
                    } = ep
                        && let Some(gr) = grids_snap.get(state_id)
                        && let Some(slot) = gr.scalar_slot(channel, None)
                    {
                        g_cv_map.insert((state_id.clone(), slot), *cv_density);
                    }
                }
            }
        }

        let mut g_scale: HashMap<(String, usize, usize), f64> = HashMap::new();
        for ((gid, slot, c_idx), dem) in &g_out_demand {
            let gr = &grids_snap[gid];
            let cv = g_cv_map.get(&(gid.clone(), *slot)).copied().unwrap_or(1.0);
            let c_cell = cv * gr.cell_volume();
            let t_c = f64::from(gr.buf[*slot * gr.cells() + *c_idx]);
            let avail = (c_cell * t_c * 0.98).max(0.0);
            let sc = if *dem > avail && *dem > 0.0 {
                avail / *dem
            } else {
                1.0
            };
            g_scale.insert((gid.clone(), *slot, *c_idx), sc);
        }

        // 3. 汇总每个粒子与每个场格的净能量变化，并按实际写回速度复算动能差确保严格守恒
        let mut p_net_de: HashMap<(String, usize), f64> = HashMap::new();
        let mut edge_delivered = vec![0.0_f64; edge_ids.len()];
        let mut scaled_transfers: Vec<(PendingTransfer, f64)> = Vec::with_capacity(transfers.len());

        for tr in transfers {
            let sc = if tr.req_de_p_to_g > 0.0 {
                p_scale
                    .get(&(tr.pts_state.clone(), tr.p_idx))
                    .copied()
                    .unwrap_or(1.0)
            } else {
                g_scale
                    .get(&(tr.grid_state.clone(), tr.grid_slot, tr.cell_idx))
                    .copied()
                    .unwrap_or(1.0)
            };
            let de = tr.req_de_p_to_g * sc;
            *p_net_de
                .entry((tr.pts_state.clone(), tr.p_idx))
                .or_insert(0.0) -= de;
            scaled_transfers.push((tr, de));
        }

        // 写回粒子速度，并记录每粒子实际动能差与申请值的精确比值（防数值舍入偏差）
        let mut p_actual_ratio: HashMap<(String, usize), f64> = HashMap::new();
        for ((pid, i), net_de_on_p) in &p_net_de {
            let pts = self.points.get_mut(pid).unwrap();
            let m = pts.species[pts.sp_id[*i]].mass;
            let v = pts.vel[*i];
            let v2_old = v[0] * v[0] + v[1] * v[1] + if pts.is_3d { v[2] * v[2] } else { 0.0 };
            let k_old = 0.5 * m * v2_old;
            let k_target = (k_old + *net_de_on_p).max(0.0);
            if v2_old > 1e-18 {
                let v_scale = (k_target / k_old).sqrt();
                pts.vel[*i][0] *= v_scale;
                pts.vel[*i][1] *= v_scale;
                if pts.is_3d {
                    pts.vel[*i][2] *= v_scale;
                }
            } else if k_target > 1e-15 {
                // 零速粒子吸热：确定性各向同性方向（由粒子索引与 tick 唯一确定）
                let speed = (2.0 * k_target / m.max(1e-9)).sqrt();
                let ang = ((*i as f64) * 2.399_963_229_728_653
                    + (self.tick as f64) * 0.618_033_988)
                    .rem_euclid(std::f64::consts::TAU);
                pts.vel[*i][0] = speed * ang.cos();
                pts.vel[*i][1] = speed * ang.sin();
                if pts.is_3d {
                    pts.vel[*i][2] = 0.0;
                }
            }
            let vn = pts.vel[*i];
            let k_new = 0.5
                * m
                * (vn[0] * vn[0] + vn[1] * vn[1] + if pts.is_3d { vn[2] * vn[2] } else { 0.0 });
            let actual_de_on_p = k_new - k_old;
            let ratio = if net_de_on_p.abs() > 1e-15 {
                actual_de_on_p / *net_de_on_p
            } else {
                1.0
            };
            p_actual_ratio.insert((pid.clone(), *i), ratio);
        }

        // 写回网格温度缓冲（一次累加后写入 f32）
        let mut g_net_de: HashMap<(String, usize, usize), f64> = HashMap::new();
        for (tr, de) in scaled_transfers {
            let ratio = p_actual_ratio
                .get(&(tr.pts_state, tr.p_idx))
                .copied()
                .unwrap_or(1.0);
            let actual_de = de * ratio;
            *g_net_de
                .entry((tr.grid_state, tr.grid_slot, tr.cell_idx))
                .or_insert(0.0) += actual_de;
            edge_delivered[tr.edge_idx] += actual_de;
        }
        for ((gid, slot, c_idx), de_grid) in g_net_de {
            let gr = self.grids.get_mut(&gid).unwrap();
            let cv = g_cv_map.get(&(gid.clone(), slot)).copied().unwrap_or(1.0);
            let c_cell = cv * gr.cell_volume();
            let cells = gr.cells();
            let off = slot * cells + c_idx;
            let t_new = f64::from(gr.buf[off]) + de_grid / c_cell.max(1e-12);
            gr.buf[off] = t_new as f32;
        }

        for (idx, rid) in edge_ids.into_iter().enumerate() {
            let led = self.exchange_ledgers.entry(rid.clone()).or_default();
            led.last_tick_delivered = edge_delivered[idx];
            led.total_delivered += edge_delivered[idx];
            self.dispatch_log.push(DispatchEntry {
                tick: self.tick,
                rule_id: rid,
                backend: DispatchBackend::Cpu,
            });
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.5 热浴 Thermostat
    // -------------------------------------------------------------------------

    fn exec_thermostat(&mut self, state_id: &str, target_t: f64, rate: f64, dt: f64) -> Result<()> {
        if self.gpu_stepped_points.contains(state_id) {
            return Ok(());
        }
        if self.is_points_gpu_2d_eligible(state_id)
            && self.try_dispatch_points_gpu_2d(state_id, dt, self.sim_time)?
        {
            return Ok(());
        }
        let pts = self
            .points
            .get_mut(state_id)
            .ok_or_else(|| anyhow::anyhow!("thermostat 找不到粒子状态 `{state_id}`"))?;
        let cur_t = pts.mean_temperature();
        if cur_t <= 1e-12 || target_t <= 0.0 {
            return Ok(());
        }
        let blend = (rate * dt).clamp(0.0, 1.0);
        let t_next = cur_t + blend * (target_t - cur_t);
        let scale = (t_next / cur_t).max(0.0).sqrt();
        for v in &mut pts.vel {
            v[0] *= scale;
            v[1] *= scale;
            if pts.is_3d {
                v[2] *= scale;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.6 有限质量多命中接触求解 Contact（刷新中间速度，杜绝动能翻倍，提交唯一事件账本）
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn exec_contact(
        &mut self,
        rule_id: &str,
        event_id: &str,
        a_state_id: &str,
        b_target: &ContactTargetSpec,
        restitution: f64,
        dt: f64,
        t: f64,
        substep: u32,
    ) -> Result<()> {
        // 情形 1：刚体 ↔ 静态障碍（如声学课地板碰撞）
        if let Some(b_rt) = self.bodies.get_mut(a_state_id) {
            if let ContactTargetSpec::StaticObstacle(obs) = b_target {
                for b in &mut b_rt.bodies {
                    if b.decl.fixed {
                        continue;
                    }
                    let rad = b.bounding_radius();
                    if let SimObstacleSpec::Rect {
                        center,
                        width,
                        height,
                        ..
                    } = obs
                    {
                        let half_w = 0.5 * width;
                        let half_h = 0.5 * height;
                        if b.pos[0] >= center[0] - half_w - rad
                            && b.pos[0] <= center[0] + half_w + rad
                            && b.pos[1] - rad < center[1] + half_h
                            && b.pos[1] >= center[1]
                        {
                            b.pos[1] = center[1] + half_h + rad;
                            if b.vel[1] < 0.0 {
                                b.vel[1] = -restitution * b.vel[1];
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        // 情形 2：粒子群 ↔ 有限质量动态刚体（逐粒子确定序刷新刚体中间速度 + 提交唯一冲量账本）
        if self.gpu_stepped_points.contains(a_state_id) {
            return Ok(());
        }
        if self.is_points_gpu_2d_eligible(a_state_id)
            && self.try_dispatch_points_gpu_2d(a_state_id, dt, t)?
        {
            return Ok(());
        }
        let ContactTargetSpec::Body(body_ref) = b_target else {
            return Ok(());
        };
        let Some(mut body_copy) = self
            .bodies
            .get(&body_ref.body_state_id)
            .and_then(|bs| bs.get(&body_ref.body_id))
            .cloned()
        else {
            bail!(
                "contact `{event_id}` 找不到目标刚体 `{}.{}`",
                body_ref.body_state_id,
                body_ref.body_id
            );
        };
        let joints = self
            .bodies
            .get(&body_ref.body_state_id)
            .map(|bs| bs.joints.clone())
            .unwrap_or_default();
        let slider_axis = joints.iter().find_map(|j| match &j.kind {
            JointKindSpec::Slider { axis, .. } if j.body_a == body_ref.body_id => Some(*axis),
            _ => None,
        });
        let is_pinned = joints
            .iter()
            .any(|j| matches!(j.kind, JointKindSpec::Pin { .. }) && j.body_a == body_ref.body_id);

        let pts = self
            .points
            .get_mut(a_state_id)
            .ok_or_else(|| anyhow::anyhow!("contact `{event_id}` 找不到粒子状态 `{a_state_id}`"))?;

        let shapes = body_copy.world_shapes();
        let mut total_imp = [0.0_f64; 3];
        let mut total_tau_z = 0.0_f64;
        let mut side_imp = [0.0_f64; 4];

        for i in 0..pts.count {
            let m_p = pts.species[pts.sp_id[i]].mass.max(1e-9);
            let rad_p = 0.5 * pts.species[pts.sp_id[i]].sigma;
            for sh in &shapes {
                let Some((nx, ny, pen, side_idx)) =
                    circle_vs_obstacle_contact(pts.pos[i][0], pts.pos[i][1], rad_p, sh)
                else {
                    continue;
                };
                // 位置推出（仅沿法向分离粒子）
                pts.pos[i][0] += nx * pen;
                pts.pos[i][1] += ny * pen;

                let rx = pts.pos[i][0] - body_copy.pos[0];
                let ry = pts.pos[i][1] - body_copy.pos[1];
                // 刚体在接触点的即时速度 v_b + omega × r
                let vb_x = body_copy.vel[0] - body_copy.omega * ry;
                let vb_y = body_copy.vel[1] + body_copy.omega * rx;
                let vrel_n = (pts.vel[i][0] - vb_x) * nx + (pts.vel[i][1] - vb_y) * ny;
                if vrel_n >= 0.0 {
                    continue;
                }

                // 计算受关节约束的刚体沿法向有效逆质量（尊重 slider / pin / lock_x / lock_y / lock_rot）
                let inv_m_b = if body_copy.decl.fixed || is_pinned {
                    0.0
                } else if let Some(ax) = slider_axis {
                    let len = ax[0].hypot(ax[1]).max(1e-9);
                    let ux = ax[0] / len;
                    let uy = ax[1] / len;
                    let proj = nx * ux + ny * uy;
                    body_copy.inv_mass() * proj * proj
                } else {
                    let eff_x = if body_copy.decl.lock_x { 0.0 } else { nx * nx };
                    let eff_y = if body_copy.decl.lock_y { 0.0 } else { ny * ny };
                    body_copy.inv_mass() * (eff_x + eff_y)
                };
                let r_cross_n = rx * ny - ry * nx;
                let inv_i_b = if slider_axis.is_some() {
                    0.0
                } else {
                    body_copy.inv_inertia()
                };
                let denom = (1.0 / m_p) + inv_m_b + r_cross_n * r_cross_n * inv_i_b;
                let j_mag = -(1.0 + restitution) * vrel_n / denom.max(1e-12);

                // 1. 更新粒子速度
                pts.vel[i][0] += (j_mag / m_p) * nx;
                pts.vel[i][1] += (j_mag / m_p) * ny;

                // 2. 立即刷新刚体中间速度（保证同子步下一粒子看到真实更新后的刚体速度！）
                let jx_on_b = -j_mag * nx;
                let jy_on_b = -j_mag * ny;
                let tau_on_b = rx * jy_on_b - ry * jx_on_b;
                if !body_copy.decl.fixed && !is_pinned {
                    if let Some(ax) = slider_axis {
                        let len = ax[0].hypot(ax[1]).max(1e-9);
                        let ux = ax[0] / len;
                        let uy = ax[1] / len;
                        let j_along = jx_on_b * ux + jy_on_b * uy;
                        body_copy.vel[0] += j_along * body_copy.inv_mass() * ux;
                        body_copy.vel[1] += j_along * body_copy.inv_mass() * uy;
                    } else {
                        if !body_copy.decl.lock_x {
                            body_copy.vel[0] += jx_on_b * body_copy.inv_mass();
                        }
                        if !body_copy.decl.lock_y {
                            body_copy.vel[1] += jy_on_b * body_copy.inv_mass();
                        }
                    }
                }
                if inv_i_b > 0.0 {
                    body_copy.omega += tau_on_b * inv_i_b;
                }

                // 3. 累加本子步唯一冲量包
                total_imp[0] += jx_on_b;
                total_imp[1] += jy_on_b;
                total_tau_z += tau_on_b;
                if let Some(si) = side_idx {
                    side_imp[si] += j_mag.abs();
                }
            }
        }

        // 将刷新后的刚体速度提交回刚体世界（唯一一次提交，不再额外施加等效平均力避免双推！）
        if let Some(b_live) = self
            .bodies
            .get_mut(&body_ref.body_state_id)
            .and_then(|bs| bs.get_mut(&body_ref.body_id))
        {
            b_live.vel = body_copy.vel;
            b_live.omega = body_copy.omega;
        }

        self.contact_ledgers
            .entry(event_id.to_owned())
            .or_default()
            .record(ContactCommitRecord {
                epoch: self.epoch,
                tick: self.tick,
                substep,
                sim_time: t + dt,
                dt_sub: dt,
                impulse: total_imp,
                torque_z: total_tau_z,
                side_normal_imp: side_imp,
            });
        self.dispatch_log.push(DispatchEntry {
            tick: self.tick,
            rule_id: rule_id.to_owned(),
            backend: DispatchBackend::Cpu,
        });
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.7 连续场 ↔ 刚体表面载荷（先更新移动 pin，外侧 cells(offset) 真轮廓采样积分）
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn exec_surface_load(
        &mut self,
        rule_id: &str,
        field_state_id: &str,
        body_ref: &tutorlang::BodyCouplingRef,
        pin_values: &[(String, f64)],
        sample_offset_cells: f64,
        scale: f64,
        t: f64,
    ) -> Result<()> {
        let ssa = self
            .compiled
            .rule_ssas
            .get(rule_id)
            .ok_or_else(|| anyhow::anyhow!("surface_load `{rule_id}` 缺少编译 SSA"))?
            .clone();
        let params_f64 = self.collect_rule_params_f64(&ssa);
        let body = self
            .bodies
            .get(&body_ref.body_state_id)
            .and_then(|bs| bs.get(&body_ref.body_id))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("surface_load 找不到刚体 `{}`", body_ref.body_id))?;

        let gr = self
            .grids
            .get_mut(field_state_id)
            .ok_or_else(|| anyhow::anyhow!("surface_load 找不到场 `{field_state_id}`"))?;

        // 1. 更新移动刚体占据格点的 pin 掩码
        let [nx, ny, nz] = gr.dims;
        let cells = gr.cells();
        let shapes = body.world_shapes();
        if !pin_values.is_empty() {
            let pin_slots: Vec<(usize, f32)> = pin_values
                .iter()
                .filter_map(|(name, val)| gr.scalar_slot(name, None).map(|s| (s, *val as f32)))
                .collect();
            for iz in 0..nz {
                for iy in 0..ny {
                    let wy = gr.bmin[1] + (iy as f64 + 0.5) * gr.hy;
                    for ix in 0..nx {
                        let wx = gr.bmin[0] + (ix as f64 + 0.5) * gr.hx;
                        if shapes.iter().any(|sh| point_in_obstacle_2d(sh, wx, wy)) {
                            let idx = (iz * ny + iy) * nx + ix;
                            for &(slot, pval) in &pin_slots {
                                gr.buf[slot * cells + idx] = pval;
                            }
                        }
                    }
                }
            }
        }

        // 2. 沿真实几何外轮廓外偏 `sample_offset_cells * min(hx, hy)` 采样（剔除复合刚体内部重合点）
        let eps_n = sample_offset_cells * gr.hx.min(gr.hy);
        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        let mut tau_z = 0.0_f64;
        let mut ch_vals = vec![0.0_f64; gr.n_scalars];
        let mut scratch = Vec::with_capacity(ssa.nodes.len());

        for (sh_idx, sh) in shapes.iter().enumerate() {
            let samples = sample_contour_2d(sh, eps_n);
            for (wx, wy, nx_v, ny_v, ds) in samples {
                if body.point_inside_any_shape(wx, wy, Some(sh_idx)) {
                    continue;
                }
                for s_slot in 0..gr.n_scalars {
                    ch_vals[s_slot] = gr.sample_world(s_slot, wx, wy, 0.0, gr.edges[s_slot]);
                }
                let sig = eval_sym_scalar_f64(
                    &ssa,
                    &ch_vals,
                    &params_f64,
                    [wx, wy, 0.0],
                    t,
                    &mut scratch,
                );
                let dfx = -scale * sig * nx_v * ds;
                let dfy = -scale * sig * ny_v * ds;
                fx += dfx;
                fy += dfy;
                tau_z += (wx - body.pos[0]) * dfy - (wy - body.pos[1]) * dfx;
            }
        }

        if let Some(b_live) = self
            .bodies
            .get_mut(&body_ref.body_state_id)
            .and_then(|bs| bs.get_mut(&body_ref.body_id))
        {
            b_live.pending_force[0] += fx;
            b_live.pending_force[1] += fy;
            b_live.pending_torque += tau_z;
            b_live.last_net_force = [fx, fy, 0.0];
            b_live.last_net_torque = tau_z;
        }
        self.dispatch_log.push(DispatchEntry {
            tick: self.tick,
            rule_id: rule_id.to_owned(),
            backend: DispatchBackend::Cpu,
        });
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.8 不可压流体（投影前壁速掩码 + 相容面交错投影 + 复合刚体真实矩形牛顿牵引）
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn exec_incompressible(
        &mut self,
        rule_id: &str,
        field_state_id: &str,
        vel_channel: &str,
        pressure_channel: &str,
        density: f64,
        iters: u32,
        predict_ops: &[FluidPredictOpSpec],
        boundaries: &[FluidBoundarySpec],
        advect_scalars: &[(String, f64)],
        dt: f64,
    ) -> Result<()> {
        // 先快照参与边界的动刚体
        let mut dyn_bodies: Vec<(tutorlang::BodyCouplingRef, RigidBodyRt, TractionModelSpec)> =
            Vec::new();
        let mut static_obs: Vec<SimObstacleSpec> = Vec::new();
        let mut inlets: Vec<(String, [f64; 3])> = Vec::new();

        for b in boundaries {
            match b {
                FluidBoundarySpec::Inlet {
                    side,
                    velocity,
                    input_vel,
                } => {
                    let vx = self.resolve_input(&input_vel[0], velocity[0]);
                    let vy = self.resolve_input(&input_vel[1], velocity[1]);
                    let vz = self.resolve_input(&input_vel[2], velocity[2]);
                    inlets.push((side.clone(), [vx, vy, vz]));
                }
                FluidBoundarySpec::NoSlipStatic { obstacle } => {
                    static_obs.push(obstacle.clone());
                }
                FluidBoundarySpec::NoSlipBody { body, traction } => {
                    if let Some(brt) = self
                        .bodies
                        .get(&body.body_state_id)
                        .and_then(|bs| bs.get(&body.body_id))
                        .cloned()
                    {
                        dyn_bodies.push((body.clone(), brt, traction.clone()));
                    }
                }
            }
        }

        // 解析预测阶段输入参数（先提取避免可变借用冲突）
        let resolved_predict: Vec<FluidPredictOpSpec> = predict_ops
            .iter()
            .map(|op| match op {
                FluidPredictOpSpec::Diffuse { nu, nu_input } => FluidPredictOpSpec::Diffuse {
                    nu: self.resolve_input(nu_input, *nu),
                    nu_input: None,
                },
                other => other.clone(),
            })
            .collect();
        let resolved_tractions: Vec<f64> = dyn_bodies
            .iter()
            .map(|(_, _, tr)| match tr {
                TractionModelSpec::PressureLoad => 0.0,
                TractionModelSpec::Newtonian { mu, mu_input } => self.resolve_input(mu_input, *mu),
            })
            .collect();

        let gr = self
            .grids
            .get_mut(field_state_id)
            .ok_or_else(|| anyhow::anyhow!("incompressible 找不到场 `{field_state_id}`"))?;
        let vx_slot = gr
            .scalar_slot(vel_channel, Some(0))
            .ok_or_else(|| anyhow::anyhow!("找不到速度 x 分量 `{vel_channel}`"))?;
        let vy_slot = gr
            .scalar_slot(vel_channel, Some(1))
            .ok_or_else(|| anyhow::anyhow!("找不到速度 y 分量 `{vel_channel}`"))?;
        let p_slot = gr
            .scalar_slot(pressure_channel, None)
            .ok_or_else(|| anyhow::anyhow!("找不到压力通道 `{pressure_channel}`"))?;

        let [nx, ny, nz] = gr.dims;
        if nz > 1 {
            let vz_slot = gr
                .scalar_slot(vel_channel, Some(2))
                .or_else(|| gr.scalar_slot("vz", None));
            let cells = nx * ny * nz;
            let hx = gr.hx;
            let hy = gr.hy;
            let hz = gr.hz;
            let vx_off = vx_slot * cells;
            let vy_off = vy_slot * cells;
            let vz_off = vz_slot.map(|s| s * cells);
            let p_off = p_slot * cells;

            let mut solid_mask = vec![0u8; cells];
            for iz in 0..nz {
                let wz = gr.bmin[2] + (iz as f64 + 0.5) * hz;
                for iy in 0..ny {
                    let wy = gr.bmin[1] + (iy as f64 + 0.5) * hy;
                    for ix in 0..nx {
                        let wx = gr.bmin[0] + (ix as f64 + 0.5) * hx;
                        let idx = (iz * ny + iy) * nx + ix;
                        if static_obs
                            .iter()
                            .any(|o| point_in_obstacle_3d(o, wx, wy, wz))
                        {
                            solid_mask[idx] = 1;
                        }
                    }
                }
            }

            let apply_bcs_3d = |buf: &mut [f32]| {
                for (side, vel) in &inlets {
                    if side == "xmin" {
                        for iz in 0..nz {
                            for iy in 0..ny {
                                let i = (iz * ny + iy) * nx;
                                if solid_mask[i] == 0 {
                                    buf[vx_off + i] = vel[0] as f32;
                                    buf[vy_off + i] = vel[1] as f32;
                                    if let Some(vo) = vz_off {
                                        buf[vo + i] = vel[2] as f32;
                                    }
                                }
                            }
                        }
                    }
                }
                for i in 0..cells {
                    if solid_mask[i] != 0 {
                        buf[vx_off + i] = 0.0;
                        buf[vy_off + i] = 0.0;
                        if let Some(vo) = vz_off {
                            buf[vo + i] = 0.0;
                        }
                    }
                }
            };
            apply_bcs_3d(&mut gr.buf);

            // 3D 半拉格朗日平流
            for op in &resolved_predict {
                if let FluidPredictOpSpec::Advect { damping } = op {
                    let snap_gr = gr.clone();
                    for iz in 0..nz {
                        let wz = gr.bmin[2] + (iz as f64 + 0.5) * hz;
                        for iy in 0..ny {
                            let wy = gr.bmin[1] + (iy as f64 + 0.5) * hy;
                            for ix in 0..nx {
                                let i = (iz * ny + iy) * nx + ix;
                                if solid_mask[i] != 0 {
                                    continue;
                                }
                                let wx = gr.bmin[0] + (ix as f64 + 0.5) * hx;
                                let ux = f64::from(snap_gr.buf[vx_off + i]);
                                let uy = f64::from(snap_gr.buf[vy_off + i]);
                                let uz = vz_off
                                    .map(|vo| f64::from(snap_gr.buf[vo + i]))
                                    .unwrap_or(0.0);
                                let bx = wx - dt * ux;
                                let by = wy - dt * uy;
                                let bz = wz - dt * uz;
                                gr.buf[vx_off + i] =
                                    (snap_gr.sample_world(vx_slot, bx, by, bz, EdgeMode::Clamp)
                                        * damping) as f32;
                                gr.buf[vy_off + i] =
                                    (snap_gr.sample_world(vy_slot, bx, by, bz, EdgeMode::Clamp)
                                        * damping) as f32;
                                if let (Some(vs), Some(vo)) = (vz_slot, vz_off) {
                                    gr.buf[vo + i] =
                                        (snap_gr.sample_world(vs, bx, by, bz, EdgeMode::Clamp)
                                            * damping)
                                            as f32;
                                }
                            }
                        }
                    }
                    apply_bcs_3d(&mut gr.buf);
                }
            }

            // 3D 散度 + 红黑 SOR 压力泊松求解
            let mut div = vec![0.0_f64; cells];
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let i = (iz * ny + iy) * nx + ix;
                        if solid_mask[i] != 0 {
                            continue;
                        }
                        let xm = if ix > 0 { i - 1 } else { i };
                        let xp = if ix + 1 < nx { i + 1 } else { i };
                        let ym = if iy > 0 { i - nx } else { i };
                        let yp = if iy + 1 < ny { i + nx } else { i };
                        let zm = if iz > 0 { i - nx * ny } else { i };
                        let zp = if iz + 1 < nz { i + nx * ny } else { i };
                        let du = (f64::from(gr.buf[vx_off + xp]) - f64::from(gr.buf[vx_off + xm]))
                            / (2.0 * hx);
                        let dv = (f64::from(gr.buf[vy_off + yp]) - f64::from(gr.buf[vy_off + ym]))
                            / (2.0 * hy);
                        let dw = vz_off
                            .map(|vo| {
                                (f64::from(gr.buf[vo + zp]) - f64::from(gr.buf[vo + zm]))
                                    / (2.0 * hz)
                            })
                            .unwrap_or(0.0);
                        div[i] = (du + dv + dw) / dt;
                    }
                }
            }
            let mut pi: Vec<f64> = (0..cells)
                .map(|i| f64::from(gr.buf[p_off + i]) / density)
                .collect();
            let inv_hx2 = 1.0 / (hx * hx);
            let inv_hy2 = 1.0 / (hy * hy);
            let inv_hz2 = 1.0 / (hz * hz);
            let open_xmax = inlets.iter().any(|(s, _)| s == "xmin");
            let n_sor = iters.clamp(12, 48);
            for _ in 0..n_sor {
                for color in 0..2 {
                    for iz in 0..nz {
                        for iy in 0..ny {
                            for ix in 0..nx {
                                if (ix + iy + iz) & 1 != color {
                                    continue;
                                }
                                let i = (iz * ny + iy) * nx + ix;
                                if solid_mask[i] != 0 || (open_xmax && ix == nx - 1) {
                                    pi[i] = 0.0;
                                    continue;
                                }
                                let mut sum = 0.0_f64;
                                let mut diag = 0.0_f64;
                                if ix > 0 && solid_mask[i - 1] == 0 {
                                    sum += pi[i - 1] * inv_hx2;
                                    diag += inv_hx2;
                                }
                                if ix + 1 < nx && solid_mask[i + 1] == 0 {
                                    sum += pi[i + 1] * inv_hx2;
                                    diag += inv_hx2;
                                }
                                if iy > 0 && solid_mask[i - nx] == 0 {
                                    sum += pi[i - nx] * inv_hy2;
                                    diag += inv_hy2;
                                }
                                if iy + 1 < ny && solid_mask[i + nx] == 0 {
                                    sum += pi[i + nx] * inv_hy2;
                                    diag += inv_hy2;
                                }
                                if iz > 0 && solid_mask[i - nx * ny] == 0 {
                                    sum += pi[i - nx * ny] * inv_hz2;
                                    diag += inv_hz2;
                                }
                                if iz + 1 < nz && solid_mask[i + nx * ny] == 0 {
                                    sum += pi[i + nx * ny] * inv_hz2;
                                    diag += inv_hz2;
                                }
                                if diag > 1e-12 {
                                    let target = (sum - div[i]) / diag;
                                    pi[i] += 1.45 * (target - pi[i]);
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..cells {
                gr.buf[p_off + i] = (pi[i] * density) as f32;
            }
            // 3D 压力梯度速度投影
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        let i = (iz * ny + iy) * nx + ix;
                        if solid_mask[i] != 0 {
                            continue;
                        }
                        let pl = if ix > 0 && solid_mask[i - 1] == 0 {
                            pi[i - 1]
                        } else {
                            pi[i]
                        };
                        let pr = if ix + 1 < nx && solid_mask[i + 1] == 0 {
                            pi[i + 1]
                        } else {
                            pi[i]
                        };
                        let pb = if iy > 0 && solid_mask[i - nx] == 0 {
                            pi[i - nx]
                        } else {
                            pi[i]
                        };
                        let pt = if iy + 1 < ny && solid_mask[i + nx] == 0 {
                            pi[i + nx]
                        } else {
                            pi[i]
                        };
                        let pd = if iz > 0 && solid_mask[i - nx * ny] == 0 {
                            pi[i - nx * ny]
                        } else {
                            pi[i]
                        };
                        let pu = if iz + 1 < nz && solid_mask[i + nx * ny] == 0 {
                            pi[i + nx * ny]
                        } else {
                            pi[i]
                        };
                        gr.buf[vx_off + i] -= (dt * (pr - pl) / (2.0 * hx)) as f32;
                        gr.buf[vy_off + i] -= (dt * (pt - pb) / (2.0 * hy)) as f32;
                        if let Some(vo) = vz_off {
                            gr.buf[vo + i] -= (dt * (pu - pd) / (2.0 * hz)) as f32;
                        }
                    }
                }
            }
            apply_bcs_3d(&mut gr.buf);

            if !advect_scalars.is_empty() {
                let snap_gr = gr.clone();
                for (sc_name, damp) in advect_scalars {
                    if let Some(sc_slot) = gr.scalar_slot(sc_name, None) {
                        let sc_off = sc_slot * cells;
                        for iz in 0..nz {
                            let wz = gr.bmin[2] + (iz as f64 + 0.5) * hz;
                            for iy in 0..ny {
                                let wy = gr.bmin[1] + (iy as f64 + 0.5) * hy;
                                for ix in 0..nx {
                                    let i = (iz * ny + iy) * nx + ix;
                                    if solid_mask[i] != 0 {
                                        continue;
                                    }
                                    let wx = gr.bmin[0] + (ix as f64 + 0.5) * hx;
                                    let ux = f64::from(snap_gr.buf[vx_off + i]);
                                    let uy = f64::from(snap_gr.buf[vy_off + i]);
                                    let uz = vz_off
                                        .map(|vo| f64::from(snap_gr.buf[vo + i]))
                                        .unwrap_or(0.0);
                                    gr.buf[sc_off + i] = (snap_gr.sample_world(
                                        sc_slot,
                                        wx - dt * ux,
                                        wy - dt * uy,
                                        wz - dt * uz,
                                        EdgeMode::Clamp,
                                    ) * damp)
                                        as f32;
                                }
                            }
                        }
                    }
                }
            }
            return Ok(());
        }

        let cells = nx * ny;
        let hx = gr.hx;
        let hy = gr.hy;
        let vx_off = vx_slot * cells;
        let vy_off = vy_slot * cells;
        let p_off = p_slot * cells;

        // 1. 投影前构建固壁掩码与动壁速度 V + omega × r
        let mut solid_mask = vec![0u8; cells];
        let mut wall_vx = vec![0.0_f64; cells];
        let mut wall_vy = vec![0.0_f64; cells];
        for iy in 0..ny {
            let wy = gr.bmin[1] + (iy as f64 + 0.5) * hy;
            for ix in 0..nx {
                let wx = gr.bmin[0] + (ix as f64 + 0.5) * hx;
                let idx = iy * nx + ix;
                if static_obs.iter().any(|o| point_in_obstacle_2d(o, wx, wy)) {
                    solid_mask[idx] = 1;
                    continue;
                }
                for (_, brt, _) in &dyn_bodies {
                    if brt.point_inside_any_shape(wx, wy, None) {
                        solid_mask[idx] = 1;
                        let rx = wx - brt.pos[0];
                        let ry = wy - brt.pos[1];
                        wall_vx[idx] = brt.vel[0] - brt.omega * ry;
                        wall_vy[idx] = brt.vel[1] + brt.omega * rx;
                        break;
                    }
                }
            }
        }

        let apply_bcs = |buf: &mut [f32]| {
            for (side, vel) in &inlets {
                match side.as_str() {
                    "xmin" => {
                        for iy in 0..ny {
                            let i = iy * nx;
                            if solid_mask[i] == 0 {
                                buf[vx_off + i] = vel[0] as f32;
                                buf[vy_off + i] = vel[1] as f32;
                            }
                        }
                    }
                    "xmax" => {
                        for iy in 0..ny {
                            let i = iy * nx + (nx - 1);
                            if solid_mask[i] == 0 {
                                buf[vx_off + i] = vel[0] as f32;
                                buf[vy_off + i] = vel[1] as f32;
                            }
                        }
                    }
                    _ => {}
                }
            }
            for i in 0..cells {
                if solid_mask[i] != 0 {
                    buf[vx_off + i] = wall_vx[i] as f32;
                    buf[vy_off + i] = wall_vy[i] as f32;
                }
            }
        };

        apply_bcs(&mut gr.buf);

        // 2. 预测阶段（严格按声明顺序：Diffuse / Advect / VorticityConfinement）
        for op in &resolved_predict {
            match op {
                FluidPredictOpSpec::Diffuse { nu, .. } => {
                    if *nu > 0.0 {
                        // 隐式 Gauss-Seidel 扩散（物理格距 1/hx², 1/hy²，无条件稳定）
                        let ax = dt * nu / (hx * hx);
                        let ay = dt * nu / (hy * hy);
                        let denom = 1.0 + 2.0 * (ax + ay);
                        let u0 = gr.buf[vx_off..vx_off + cells].to_vec();
                        let v0 = gr.buf[vy_off..vy_off + cells].to_vec();
                        for _ in 0..10 {
                            for iy in 0..ny {
                                for ix in 0..nx {
                                    let i = iy * nx + ix;
                                    if solid_mask[i] != 0 {
                                        continue;
                                    }
                                    let xm = iy * nx + ix.saturating_sub(1);
                                    let xp = iy * nx + (ix + 1).min(nx - 1);
                                    let ym = iy.saturating_sub(1) * nx + ix;
                                    let yp = (iy + 1).min(ny - 1) * nx + ix;
                                    let su = ax
                                        * (f64::from(gr.buf[vx_off + xm])
                                            + f64::from(gr.buf[vx_off + xp]))
                                        + ay * (f64::from(gr.buf[vx_off + ym])
                                            + f64::from(gr.buf[vx_off + yp]));
                                    let sv = ax
                                        * (f64::from(gr.buf[vy_off + xm])
                                            + f64::from(gr.buf[vy_off + xp]))
                                        + ay * (f64::from(gr.buf[vy_off + ym])
                                            + f64::from(gr.buf[vy_off + yp]));
                                    gr.buf[vx_off + i] = ((f64::from(u0[i]) + su) / denom) as f32;
                                    gr.buf[vy_off + i] = ((f64::from(v0[i]) + sv) / denom) as f32;
                                }
                            }
                            apply_bcs(&mut gr.buf);
                        }
                    }
                }
                FluidPredictOpSpec::Advect { damping } => {
                    let snap_gr = gr.clone();
                    for iy in 0..ny {
                        let wy = gr.bmin[1] + (iy as f64 + 0.5) * hy;
                        for ix in 0..nx {
                            let i = iy * nx + ix;
                            if solid_mask[i] != 0 {
                                continue;
                            }
                            let wx = gr.bmin[0] + (ix as f64 + 0.5) * hx;
                            let ux = f64::from(snap_gr.buf[vx_off + i]);
                            let uy = f64::from(snap_gr.buf[vy_off + i]);
                            let bx = wx - dt * ux;
                            let by = wy - dt * uy;
                            gr.buf[vx_off + i] =
                                (snap_gr.sample_world(vx_slot, bx, by, 0.0, EdgeMode::Clamp)
                                    * damping) as f32;
                            gr.buf[vy_off + i] =
                                (snap_gr.sample_world(vy_slot, bx, by, 0.0, EdgeMode::Clamp)
                                    * damping) as f32;
                        }
                    }
                    apply_bcs(&mut gr.buf);
                }
                FluidPredictOpSpec::VorticityConfinement { strength } => {
                    if *strength > 0.0 {
                        let mut curl = vec![0.0_f64; cells];
                        for iy in 1..(ny - 1) {
                            for ix in 1..(nx - 1) {
                                let i = iy * nx + ix;
                                let dvydx = (f64::from(gr.buf[vy_off + i + 1])
                                    - f64::from(gr.buf[vy_off + i - 1]))
                                    / (2.0 * hx);
                                let dvxdy = (f64::from(gr.buf[vx_off + i + nx])
                                    - f64::from(gr.buf[vx_off + i - nx]))
                                    / (2.0 * hy);
                                curl[i] = dvydx - dvxdy;
                            }
                        }
                        let eps_h = hx.min(hy);
                        for iy in 1..(ny - 1) {
                            for ix in 1..(nx - 1) {
                                let i = iy * nx + ix;
                                if solid_mask[i] != 0 {
                                    continue;
                                }
                                let gx = (curl[i + 1].abs() - curl[i - 1].abs()) / (2.0 * hx);
                                let gy = (curl[i + nx].abs() - curl[i - nx].abs()) / (2.0 * hy);
                                let len = gx.hypot(gy);
                                if len > 1e-6 {
                                    let nx_c = gx / len;
                                    let ny_c = gy / len;
                                    let w = curl[i];
                                    gr.buf[vx_off + i] +=
                                        (dt * strength * eps_h * (ny_c * w)) as f32;
                                    gr.buf[vy_off + i] +=
                                        (dt * strength * eps_h * (-nx_c * w)) as f32;
                                }
                            }
                        }
                        apply_bcs(&mut gr.buf);
                    }
                }
            }
        }

        // 3. 相容面交错投影（消除中心差分对 4h 模态的残余半数散度）：
        //    - X 面速度 u_face[iy*(nx+1) + ix] 位于格 (ix-1, iy) 与 (ix, iy) 之间
        //    - Y 面速度 v_face[iy*nx + ix] 位于格 (ix, iy-1) 与 (ix, iy) 之间
        let mut u_face = vec![0.0_f64; ny * (nx + 1)];
        let mut v_face = vec![0.0_f64; (ny + 1) * nx];
        let has_inlet_xmin = inlets.iter().any(|(s, _)| s == "xmin");
        let open_xmax = has_inlet_xmin;

        for iy in 0..ny {
            for ix in 0..=nx {
                let uf = if ix == 0 {
                    f64::from(gr.buf[vx_off + iy * nx])
                } else if ix == nx {
                    f64::from(gr.buf[vx_off + iy * nx + (nx - 1)])
                } else {
                    let l = iy * nx + (ix - 1);
                    let r = iy * nx + ix;
                    if solid_mask[l] != 0 && solid_mask[r] == 0 {
                        wall_vx[l]
                    } else if solid_mask[r] != 0 && solid_mask[l] == 0 {
                        wall_vx[r]
                    } else if solid_mask[l] != 0 && solid_mask[r] != 0 {
                        0.5 * (wall_vx[l] + wall_vx[r])
                    } else {
                        0.5 * (f64::from(gr.buf[vx_off + l]) + f64::from(gr.buf[vx_off + r]))
                    }
                };
                u_face[iy * (nx + 1) + ix] = uf;
            }
        }
        for iy in 0..=ny {
            for ix in 0..nx {
                let vf = if iy == 0 {
                    0.0
                } else if iy == ny {
                    0.0
                } else {
                    let b = (iy - 1) * nx + ix;
                    let t_c = iy * nx + ix;
                    if solid_mask[b] != 0 && solid_mask[t_c] == 0 {
                        wall_vy[b]
                    } else if solid_mask[t_c] != 0 && solid_mask[b] == 0 {
                        wall_vy[t_c]
                    } else if solid_mask[b] != 0 && solid_mask[t_c] != 0 {
                        0.5 * (wall_vy[b] + wall_vy[t_c])
                    } else {
                        0.5 * (f64::from(gr.buf[vy_off + b]) + f64::from(gr.buf[vy_off + t_c]))
                    }
                };
                v_face[iy * nx + ix] = vf;
            }
        }

        // 计算投影前精确面散度
        let mut div = vec![0.0_f64; cells];
        let mut max_div_before = 0.0_f64;
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iy * nx + ix;
                if solid_mask[i] != 0 {
                    continue;
                }
                let d_val = (u_face[iy * (nx + 1) + ix + 1] - u_face[iy * (nx + 1) + ix]) / hx
                    + (v_face[(iy + 1) * nx + ix] - v_face[iy * nx + ix]) / hy;
                div[i] = d_val / dt;
                max_div_before = max_div_before.max(d_val.abs());
            }
        }
        gr.last_div_before_proj = max_div_before;

        // 兼容最近邻泊松求解 ∇_h² π = div / dt（内部运动压力 π = p/ρ；无开放出口时钉死零点 π[ref]=0）
        let mut pi = vec![0.0_f64; cells];
        for i in 0..cells {
            pi[i] = f64::from(gr.buf[p_off + i]) / density;
        }
        let inv_hx2 = 1.0 / (hx * hx);
        let inv_hy2 = 1.0 / (hy * hy);
        let ref_pin = if open_xmax {
            None
        } else {
            (0..cells).find(|&i| solid_mask[i] == 0)
        };
        let omega = 1.65_f64;
        let n_sor = iters.max(32);
        for _ in 0..n_sor {
            for color in 0..2 {
                for iy in 0..ny {
                    for ix in 0..nx {
                        if (ix + iy) & 1 != color {
                            continue;
                        }
                        let i = iy * nx + ix;
                        if solid_mask[i] != 0 {
                            pi[i] = 0.0;
                            continue;
                        }
                        if (open_xmax && ix == nx - 1) || ref_pin == Some(i) {
                            pi[i] = 0.0;
                            continue;
                        }
                        let mut sum = 0.0_f64;
                        let mut diag = 0.0_f64;
                        if ix > 0 && solid_mask[i - 1] == 0 {
                            sum += pi[i - 1] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if ix + 1 < nx && solid_mask[i + 1] == 0 {
                            sum += pi[i + 1] * inv_hx2;
                            diag += inv_hx2;
                        }
                        if iy > 0 && solid_mask[i - nx] == 0 {
                            sum += pi[i - nx] * inv_hy2;
                            diag += inv_hy2;
                        }
                        if iy + 1 < ny && solid_mask[i + nx] == 0 {
                            sum += pi[i + nx] * inv_hy2;
                            diag += inv_hy2;
                        }
                        if diag > 1e-12 {
                            let target = (sum - div[i]) / diag;
                            pi[i] = (1.0 - omega) * pi[i] + omega * target;
                        }
                    }
                }
            }
        }

        // 用精确面梯度校正全部内部流体面速度 -> 保证投影后散度严格收敛！
        for iy in 0..ny {
            for ix in 1..nx {
                let l = iy * nx + (ix - 1);
                let r = iy * nx + ix;
                if solid_mask[l] == 0 && solid_mask[r] == 0 {
                    u_face[iy * (nx + 1) + ix] -= dt * (pi[r] - pi[l]) / hx;
                }
            }
        }
        for iy in 1..ny {
            for ix in 0..nx {
                let b = (iy - 1) * nx + ix;
                let t_c = iy * nx + ix;
                if solid_mask[b] == 0 && solid_mask[t_c] == 0 {
                    v_face[iy * nx + ix] -= dt * (pi[t_c] - pi[b]) / hy;
                }
            }
        }

        // 记录投影后真实面散度，并重构格心速度与对外物理压力 p = rho * pi
        let mut max_div_after = 0.0_f64;
        for iy in 0..ny {
            for ix in 0..nx {
                let i = iy * nx + ix;
                gr.buf[p_off + i] = (density * pi[i]) as f32;
                if solid_mask[i] != 0 {
                    gr.buf[vx_off + i] = wall_vx[i] as f32;
                    gr.buf[vy_off + i] = wall_vy[i] as f32;
                } else {
                    let d_after = (u_face[iy * (nx + 1) + ix + 1] - u_face[iy * (nx + 1) + ix])
                        / hx
                        + (v_face[(iy + 1) * nx + ix] - v_face[iy * nx + ix]) / hy;
                    max_div_after = max_div_after.max(d_after.abs());
                    gr.buf[vx_off + i] = (0.5
                        * (u_face[iy * (nx + 1) + ix] + u_face[iy * (nx + 1) + ix + 1]))
                        as f32;
                    gr.buf[vy_off + i] =
                        (0.5 * (v_face[iy * nx + ix] + v_face[(iy + 1) * nx + ix])) as f32;
                }
            }
        }
        gr.last_div_after_proj = max_div_after;

        // 4. 投影后对每个动刚体按真实矩形/圆轮廓积分牵引（剔除复合刚体内部重合采样点！）
        let eps_n = 1.25 * hx.min(hy);
        let mut wrenches: Vec<(tutorlang::BodyCouplingRef, [f64; 3], f64)> = Vec::new();
        for (bi, (bref, brt, tr_spec)) in dyn_bodies.iter().enumerate() {
            let mu = resolved_tractions[bi];
            let shapes = brt.world_shapes();
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            let mut tau_z = 0.0_f64;
            for (sh_idx, sh) in shapes.iter().enumerate() {
                for (wx, wy, nx_v, ny_v, ds) in sample_contour_2d(sh, eps_n) {
                    // 剔除落入同刚体其他子形状内部或固壁掩码内部的伪采样点
                    if brt.point_inside_any_shape(wx, wy, Some(sh_idx)) {
                        continue;
                    }
                    let p_phys = gr.sample_world(p_slot, wx, wy, 0.0, EdgeMode::Clamp);
                    let (tx, ty) = match tr_spec {
                        TractionModelSpec::PressureLoad => {
                            (-p_phys * nx_v * ds, -p_phys * ny_v * ds)
                        }
                        TractionModelSpec::Newtonian { .. } => {
                            let u_xp = gr.sample_world(vx_slot, wx + hx, wy, 0.0, EdgeMode::Clamp);
                            let u_xm = gr.sample_world(vx_slot, wx - hx, wy, 0.0, EdgeMode::Clamp);
                            let u_yp = gr.sample_world(vx_slot, wx, wy + hy, 0.0, EdgeMode::Clamp);
                            let u_ym = gr.sample_world(vx_slot, wx, wy - hy, 0.0, EdgeMode::Clamp);
                            let v_xp = gr.sample_world(vy_slot, wx + hx, wy, 0.0, EdgeMode::Clamp);
                            let v_xm = gr.sample_world(vy_slot, wx - hx, wy, 0.0, EdgeMode::Clamp);
                            let v_yp = gr.sample_world(vy_slot, wx, wy + hy, 0.0, EdgeMode::Clamp);
                            let v_ym = gr.sample_world(vy_slot, wx, wy - hy, 0.0, EdgeMode::Clamp);
                            let dudx = (u_xp - u_xm) / (2.0 * hx);
                            let dudy = (u_yp - u_ym) / (2.0 * hy);
                            let dvdx = (v_xp - v_xm) / (2.0 * hx);
                            let dvdy = (v_yp - v_ym) / (2.0 * hy);
                            let sxx = -p_phys + 2.0 * mu * dudx;
                            let syy = -p_phys + 2.0 * mu * dvdy;
                            let sxy = mu * (dudy + dvdx);
                            (
                                (sxx * nx_v + sxy * ny_v) * ds,
                                (sxy * nx_v + syy * ny_v) * ds,
                            )
                        }
                    };
                    fx += tx;
                    fy += ty;
                    tau_z += (wx - brt.pos[0]) * ty - (wy - brt.pos[1]) * tx;
                }
            }
            wrenches.push((bref.clone(), [fx, fy, 0.0], tau_z));
        }

        // 投影后顺带执行声明的被动标量平流（如 dye / heat）与区域/固壁钉住
        if !advect_scalars.is_empty()
            && let Some(gr) = self.grids.get_mut(field_state_id)
        {
            let [nx, ny, nz] = gr.dims;
            let cells = gr.cells();
            let vz_slot = gr
                .scalar_slot(vel_channel, Some(2))
                .or_else(|| gr.scalar_slot("vz", None));
            let snap = gr.clone();
            for (sc_name, damp) in advect_scalars {
                if let Some(slot) = gr.scalar_slot(sc_name, None) {
                    let br = gr.bounds.get(slot).copied().flatten();
                    let em = gr.edges.get(slot).copied().unwrap_or(EdgeMode::Clamp);
                    let off = slot * cells;
                    for iz in 0..nz {
                        let wz = gr.bmin[2] + (iz as f64 + 0.5) * gr.hz;
                        for iy in 0..ny {
                            let wy = gr.bmin[1] + (iy as f64 + 0.5) * gr.hy;
                            for ix in 0..nx {
                                let idx = (iz * ny + iy) * nx + ix;
                                let wx = gr.bmin[0] + (ix as f64 + 0.5) * gr.hx;
                                let vx = f64::from(snap.buf[vx_slot * cells + idx]);
                                let vy = f64::from(snap.buf[vy_slot * cells + idx]);
                                let vz = vz_slot
                                    .map(|s| f64::from(snap.buf[s * cells + idx]))
                                    .unwrap_or(0.0);
                                let mut v = (snap.sample_world(
                                    slot,
                                    wx - dt * vx,
                                    wy - dt * vy,
                                    wz - dt * vz,
                                    em,
                                ) * *damp) as f32;
                                if let Some([lo, hi]) = br {
                                    v = v.clamp(lo, hi);
                                }
                                gr.buf[off + idx] = v;
                            }
                        }
                    }
                }
            }
            apply_grid_regions_and_solids(gr);
        }

        for (bref, f, tau) in wrenches {
            if let Some(b_live) = self
                .bodies
                .get_mut(&bref.body_state_id)
                .and_then(|bs| bs.get_mut(&bref.body_id))
            {
                b_live.pending_force[0] += f[0];
                b_live.pending_force[1] += f[1];
                b_live.pending_torque += tau;
                b_live.last_net_force = f;
                b_live.last_net_torque = tau;
            }
        }

        self.dispatch_log.push(DispatchEntry {
            tick: self.tick,
            rule_id: rule_id.to_owned(),
            backend: DispatchBackend::Cpu,
        });
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.9 刚体动力学与铰链/滑槽约束求解
    // -------------------------------------------------------------------------

    fn exec_rigid_dynamics(
        &mut self,
        body_state_id: &str,
        joints: &[JointDeclSpec],
        substeps: u32,
        dt: f64,
    ) -> Result<()> {
        let bs = self
            .bodies
            .get_mut(body_state_id)
            .ok_or_else(|| anyhow::anyhow!("rigid_dynamics 找不到刚体状态 `{body_state_id}`"))?;
        let n_sub = substeps.max(1);
        let h = dt / f64::from(n_sub);

        if let Some((drag_idx, target)) = bs.active_drag
            && let Some(b) = bs.bodies.get_mut(drag_idx)
            && !b.decl.fixed
        {
            let m = b.decl.mass.max(1e-4);
            let k_spring = 80.0 * m;
            let c_damp = 14.0 * m;
            b.pending_force[0] += k_spring * (target[0] - b.pos[0]) - c_damp * b.vel[0];
            b.pending_force[1] += k_spring * (target[1] - b.pos[1]) - c_damp * b.vel[1];
            b.pending_force[2] += k_spring * (target[2] - b.pos[2]) - c_damp * b.vel[2];
        }

        let needs_rapier = !bs.solids.is_empty()
            || bs.bodies.len() > 1
            || joints.iter().any(|j| {
                j.body_b.is_some() || matches!(j.kind, JointKindSpec::Pin { motor: Some(_), .. })
            });
        if needs_rapier {
            if bs.rapier2d.is_none() {
                bs.rapier2d = Some(Box::new(build_plan_rapier_2d(
                    &bs.bodies, &bs.solids, joints, h,
                )));
            }
            let w = bs.rapier2d.as_mut().unwrap();
            w.integration.dt = h.clamp(1e-4, 0.02) as f32;
            let mut ext_forces = Vec::with_capacity(bs.bodies.len());
            let mut prev_vels = Vec::with_capacity(bs.bodies.len());
            for b in &mut bs.bodies {
                let f = b.pending_force;
                let tau = b.pending_torque;
                b.pending_force = [0.0; 3];
                b.pending_torque = 0.0;
                ext_forces.push((f, tau));
                if let Some(&rh) = w.body_handles.get(&b.decl.id)
                    && let Some(rb) = w.bodies.get_mut(rh)
                {
                    if let Some(&lv) = w.last_synced_vel.get(&b.decl.id)
                        && ((b.vel[0] - lv[0]).abs() > 1e-9 || (b.vel[1] - lv[1]).abs() > 1e-9)
                    {
                        rb.set_linvel(r2::vector![b.vel[0] as f32, b.vel[1] as f32], true);
                    }
                    let v0 = rb.linvel();
                    prev_vels.push([f64::from(v0.x), f64::from(v0.y), f64::from(rb.angvel())]);
                } else {
                    prev_vels.push([b.vel[0], b.vel[1], b.omega]);
                }
            }
            let zero_g = r2::vector![0.0_f32, 0.0_f32];
            for _ in 0..n_sub {
                for (bi, b) in bs.bodies.iter().enumerate() {
                    let (f, tau) = ext_forces[bi];
                    if let Some(&rh) = w.body_handles.get(&b.decl.id)
                        && let Some(rb) = w.bodies.get_mut(rh)
                    {
                        rb.reset_forces(true);
                        rb.reset_torques(true);
                        if f[0] != 0.0 || f[1] != 0.0 {
                            rb.add_force(r2::vector![f[0] as f32, f[1] as f32], true);
                        }
                        if tau != 0.0 {
                            rb.add_torque(tau as f32, true);
                        }
                    }
                }
                w.pipeline.step(
                    &zero_g,
                    &w.integration,
                    &mut w.islands,
                    &mut w.broad_phase,
                    &mut w.narrow_phase,
                    &mut w.bodies,
                    &mut w.colliders,
                    &mut w.impulse_joints,
                    &mut w.multibody_joints,
                    &mut w.ccd,
                    None,
                    &(),
                    &(),
                );
            }
            for (bi, b) in bs.bodies.iter_mut().enumerate() {
                if let Some(&rh) = w.body_handles.get(&b.decl.id)
                    && let Some(rb) = w.bodies.get(rh)
                {
                    let tr = rb.translation();
                    let lv = rb.linvel();
                    let av = rb.angvel();
                    b.pos[0] = f64::from(tr.x);
                    b.pos[1] = f64::from(tr.y);
                    b.rot = f64::from(rb.rotation().angle());
                    b.vel[0] = f64::from(lv.x);
                    b.vel[1] = f64::from(lv.y);
                    b.omega = f64::from(av);
                    w.last_synced_vel
                        .insert(b.decl.id.clone(), [b.vel[0], b.vel[1]]);
                    let m = b.decl.mass.max(1e-4);
                    let (ef, etau) = ext_forces[bi];
                    let pv = prev_vels[bi];
                    let inv_dt = 1.0 / dt.max(1e-5);
                    b.last_net_force = [
                        m * (b.vel[0] - pv[0]) * inv_dt - ef[0],
                        m * (b.vel[1] - pv[1]) * inv_dt - ef[1],
                        0.0,
                    ];
                    b.last_net_torque =
                        (1.0 / b.inv_inertia().max(1e-6)) * (b.omega - pv[2]) * inv_dt - etau;
                }
            }
            return Ok(());
        }

        for b in &mut bs.bodies {
            let f = b.pending_force;
            let tau = b.pending_torque;
            b.pending_force = [0.0; 3];
            b.pending_torque = 0.0;
            if b.decl.fixed {
                continue;
            }
            let pin_at = joints.iter().find_map(|j| match j.kind {
                JointKindSpec::Pin { at, .. } if j.body_a == b.decl.id => Some(at),
                _ => None,
            });
            let slider = joints.iter().find_map(|j| match j.kind {
                JointKindSpec::Slider { axis, limits, .. } if j.body_a == b.decl.id => {
                    Some((axis, limits))
                }
                _ => None,
            });
            let inv_m = b.inv_mass();
            let inv_i = b.inv_inertia();
            let damp = b.decl.damping.max(0.0);

            for _ in 0..n_sub {
                if let Some(anchor) = pin_at {
                    b.pos = [anchor[0], anchor[1], b.pos[2]];
                    b.vel = [0.0; 3];
                    b.omega = (b.omega + h * tau * inv_i) * (-damp * h).exp();
                    b.rot += h * b.omega;
                } else if let Some((axis, limits)) = slider {
                    let len = axis[0].hypot(axis[1]).max(1e-9);
                    let ux = axis[0] / len;
                    let uy = axis[1] / len;
                    let f_along = f[0] * ux + f[1] * uy;
                    let v_along =
                        (b.vel[0] * ux + b.vel[1] * uy + h * f_along * inv_m) * (-damp * h).exp();
                    b.vel = [v_along * ux, v_along * uy, 0.0];
                    b.pos[0] += h * b.vel[0];
                    b.pos[1] += h * b.vel[1];
                    b.omega = 0.0;
                    if let Some([lo, hi]) = limits {
                        let d_cur = (b.pos[0] - b.decl.at[0]) * ux + (b.pos[1] - b.decl.at[1]) * uy;
                        if d_cur < lo {
                            b.pos[0] = b.decl.at[0] + lo * ux;
                            b.pos[1] = b.decl.at[1] + lo * uy;
                            if v_along < 0.0 {
                                b.vel = [0.0; 3];
                            }
                        } else if d_cur > hi {
                            b.pos[0] = b.decl.at[0] + hi * ux;
                            b.pos[1] = b.decl.at[1] + hi * uy;
                            if v_along > 0.0 {
                                b.vel = [0.0; 3];
                            }
                        }
                    }
                } else {
                    let decay = (-damp * h).exp();
                    if !b.decl.lock_x {
                        b.vel[0] = (b.vel[0] + h * f[0] * inv_m) * decay;
                        b.pos[0] += h * b.vel[0];
                    }
                    if !b.decl.lock_y {
                        b.vel[1] = (b.vel[1] + h * f[1] * inv_m) * decay;
                        b.pos[1] += h * b.vel[1];
                    }
                    if !b.decl.lock_z {
                        b.vel[2] = (b.vel[2] + h * f[2] * inv_m) * decay;
                        b.pos[2] += h * b.vel[2];
                    }
                    if !b.decl.lock_rot {
                        b.omega = (b.omega + h * tau * inv_i) * decay;
                        b.rot += h * b.omega;
                    }
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3.11 原生 GPU 调度（Metal Field WGSL 计算管线 + 2D 粒子可靠同步围栏冲量队列）
    // -------------------------------------------------------------------------

    #[cfg(not(target_arch = "wasm32"))]
    fn try_dispatch_grid_rule_gpu(
        &mut self,
        rule_id: &str,
        state_id: &str,
        integrator: PlanIntegrator,
        substeps: u32,
        dt: f64,
        t: f64,
    ) -> Result<bool> {
        let Some(ssa) = self.compiled.rule_ssas.get(rule_id) else {
            return Ok(false);
        };
        if !ssa.ext_resources.is_empty() {
            return Ok(false);
        }
        let Some(wgsl_rule) = self.compiled.wgsl_rules.get(rule_id) else {
            return Ok(false);
        };
        let Some(core) = crate::gpu_surface::gpu_core() else {
            return Ok(false);
        };
        let is_rk2 = matches!(integrator, PlanIntegrator::Rk2 | PlanIntegrator::Rk45);
        // 核对预编译 WGSL 是否与请求积分器一致（RK2 含 @binding(4) base_cur）
        let wgsl_is_rk2 = wgsl_rule.wgsl.contains("base_cur");
        if is_rk2 != wgsl_is_rk2 {
            return Ok(false);
        }

        let mk_bgl_entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let mut bgl_entries = vec![
            mk_bgl_entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            mk_bgl_entry(
                1,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            mk_bgl_entry(
                2,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            mk_bgl_entry(
                3,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ];
        if is_rk2 {
            bgl_entries.push(mk_bgl_entry(
                4,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ));
        }
        let explicit_bgl = core
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("plan-field-rule-bgl"),
                entries: &bgl_entries,
            });

        let pipe_key = (wgsl_rule.wgsl_hash, is_rk2);
        if !self.field_gpu_pipelines.contains_key(&pipe_key) {
            let sm = core
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("plan-field-rule-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(wgsl_rule.wgsl.as_str().into()),
                });
            let pl = core
                .device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("plan-field-rule-pl"),
                    bind_group_layouts: &[Some(&explicit_bgl)],
                    immediate_size: 0,
                });
            let pipeline = core
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("plan-field-rule-pipe"),
                    layout: Some(&pl),
                    module: &sm,
                    entry_point: Some("cs_step"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            self.field_gpu_pipelines.insert(pipe_key, pipeline);
            self.pipeline_compile_count = self.pipeline_compile_count.wrapping_add(1);
        }

        // 组装分区常量缓冲：[live_params[0..P] | literals[0..L]]
        let mut consts = wgsl_rule.consts.clone();
        for (pi, pb) in ssa.param_bindings.iter().enumerate() {
            if pi < consts.len() {
                consts[pi] = self
                    .inputs
                    .get(&pb.input_id)
                    .copied()
                    .unwrap_or(pb.default_val) as f32;
            }
        }

        let Some(gr) = self.grids.get_mut(state_id) else {
            return Ok(false);
        };
        let [nx, ny, nz] = gr.dims;
        let cells = gr.cells();
        let buf_bytes = (gr.buf.len() * 4) as u64;
        let const_bytes = (consts.len().max(1) * 4) as u64;

        #[repr(C)]
        #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
        struct RuleUniPod {
            dims: [u32; 4],
            bmin: [f32; 4],
            bmax: [f32; 4],
            time_dt: [f32; 4],
            seq_stage: [u32; 4],
        }

        let uni_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan-field-uni"),
            size: std::mem::size_of::<RuleUniPod>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let consts_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan-field-consts"),
            size: const_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mk_stor = |lbl: &str| {
            core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: buf_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let buf_a = mk_stor("plan-field-a");
        let buf_b = mk_stor("plan-field-b");
        let buf_mid = mk_stor("plan-field-mid");
        let staging = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan-field-staging"),
            size: buf_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        core.queue
            .write_buffer(&consts_buf, 0, bytemuck::cast_slice(&consts));
        core.queue
            .write_buffer(&buf_a, 0, bytemuck::cast_slice(&gr.buf));

        let pipeline = self.field_gpu_pipelines.get(&pipe_key).unwrap();
        let bgl = &explicit_bgl;
        let mk_bg = |cur_b: &wgpu::Buffer, nxt_b: &wgpu::Buffer, base_b: Option<&wgpu::Buffer>| {
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uni_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: consts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cur_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: nxt_b.as_entire_binding(),
                },
            ];
            if let Some(bb) = base_b {
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bb.as_entire_binding(),
                });
            }
            core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plan-field-bg"),
                layout: &bgl,
                entries: &entries,
            })
        };

        let is_3d = nz > 1;
        let (wgx, wgy, wgz) = if is_3d {
            (
                (nx as u32).div_ceil(4),
                (ny as u32).div_ceil(4),
                (nz as u32).div_ceil(4),
            )
        } else {
            ((nx as u32).div_ceil(8), (ny as u32).div_ceil(8), 1u32)
        };

        let n_sub = substeps.max(1);
        let sub_dt = dt / f64::from(n_sub);
        let mut ping = false; // false: src=buf_a, dst=buf_b; true: src=buf_b, dst=buf_a

        for s in 0..n_sub {
            let t_sub = t + f64::from(s) * sub_dt;
            let (src, dst) = if !ping {
                (&buf_a, &buf_b)
            } else {
                (&buf_b, &buf_a)
            };
            if !is_rk2 {
                let uni = RuleUniPod {
                    dims: [nx as u32, ny as u32, nz as u32, cells as u32],
                    bmin: [gr.bmin[0] as f32, gr.bmin[1] as f32, gr.bmin[2] as f32, 0.0],
                    bmax: [gr.bmax[0] as f32, gr.bmax[1] as f32, gr.bmax[2] as f32, 0.0],
                    time_dt: [t_sub as f32, sub_dt as f32, 0.0, 0.0],
                    seq_stage: [(self.tick as u32).wrapping_add(s), 0, 0, 0],
                };
                core.queue
                    .write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni));
                let bg = mk_bg(src, dst, None);
                let mut enc = core
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("plan-field-enc-euler"),
                    });
                {
                    let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &bg, &[]);
                    cp.dispatch_workgroups(wgx, wgy, wgz);
                }
                core.queue.submit(Some(enc.finish()));
            } else {
                // RK2 阶段 0: mid = src + 0.5 * sub_dt * f(src)
                let uni0 = RuleUniPod {
                    dims: [nx as u32, ny as u32, nz as u32, cells as u32],
                    bmin: [gr.bmin[0] as f32, gr.bmin[1] as f32, gr.bmin[2] as f32, 0.0],
                    bmax: [gr.bmax[0] as f32, gr.bmax[1] as f32, gr.bmax[2] as f32, 0.0],
                    time_dt: [t_sub as f32, sub_dt as f32, 0.0, 0.0],
                    seq_stage: [(self.tick as u32).wrapping_add(s), 0, 0, 0],
                };
                core.queue
                    .write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni0));
                let bg0 = mk_bg(src, &buf_mid, Some(src));
                let mut enc0 =
                    core.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("plan-field-enc-rk2-0"),
                        });
                {
                    let mut cp = enc0.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &bg0, &[]);
                    cp.dispatch_workgroups(wgx, wgy, wgz);
                }
                core.queue.submit(Some(enc0.finish()));

                // RK2 阶段 1: dst = src + sub_dt * f(mid)
                let uni1 = RuleUniPod {
                    dims: [nx as u32, ny as u32, nz as u32, cells as u32],
                    bmin: [gr.bmin[0] as f32, gr.bmin[1] as f32, gr.bmin[2] as f32, 0.0],
                    bmax: [gr.bmax[0] as f32, gr.bmax[1] as f32, gr.bmax[2] as f32, 0.0],
                    time_dt: [(t_sub + 0.5 * sub_dt) as f32, sub_dt as f32, 0.0, 0.0],
                    seq_stage: [(self.tick as u32).wrapping_add(s), 0, 1, 0],
                };
                core.queue
                    .write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni1));
                let bg1 = mk_bg(&buf_mid, dst, Some(src));
                let mut enc1 =
                    core.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("plan-field-enc-rk2-1"),
                        });
                {
                    let mut cp = enc1.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &bg1, &[]);
                    cp.dispatch_workgroups(wgx, wgy, wgz);
                }
                core.queue.submit(Some(enc1.finish()));
            }
            ping = !ping;
        }

        let final_buf = if ping { &buf_b } else { &buf_a };
        let mut copy_enc = core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("plan-field-readback"),
            });
        copy_enc.copy_buffer_to_buffer(final_buf, 0, &staging, 0, buf_bytes);
        core.queue.submit(Some(copy_enc.finish()));

        let slice = staging.slice(..);
        let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ready_cb = ready.clone();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                ready_cb.store(true, Ordering::Release);
            }
        });
        let _ = core.device.poll(wgpu::PollType::wait_indefinitely());
        if !ready.load(Ordering::Acquire) {
            return Ok(false);
        }
        {
            let mapped = slice.get_mapped_range();
            let out_f32: &[f32] = bytemuck::cast_slice(&mapped);
            if out_f32.len() == gr.buf.len() {
                gr.buf.copy_from_slice(out_f32);
            }
        }
        staging.unmap();

        self.dispatch_log.push(DispatchEntry {
            tick: self.tick,
            rule_id: rule_id.to_owned(),
            backend: DispatchBackend::Gpu,
        });
        Ok(true)
    }

    #[cfg(target_arch = "wasm32")]
    fn try_dispatch_grid_rule_gpu(
        &mut self,
        _rule_id: &str,
        _state_id: &str,
        _integrator: PlanIntegrator,
        _substeps: u32,
        _dt: f64,
        _t: f64,
    ) -> Result<bool> {
        Ok(false)
    }

    fn is_points_gpu_2d_eligible(&self, state_id: &str) -> bool {
        if !self.allow_gpu {
            return false;
        }
        let Some(pts) = self.points.get(state_id) else {
            return false;
        };
        if pts.is_3d || pts.count < 256 {
            return false;
        }
        // 含自定义符号力、粒子自规则或热交换边时走 CPU 锁步，确保精确守恒
        for r in &self.compiled.spec.rules {
            match r {
                RuleDeclSpec::Force {
                    target_state_id,
                    force: ForceRuleKind::SymForce,
                    ..
                } if target_state_id == state_id => return false,
                RuleDeclSpec::Rate {
                    target_state_id, ..
                }
                | RuleDeclSpec::Step {
                    target_state_id, ..
                } if target_state_id == state_id => return false,
                RuleDeclSpec::Exchange { src, dst, .. } => {
                    if matches!(src, EnergyEndpointSpec::KineticEnergy { state_id: s } if s == state_id)
                        || matches!(dst, EnergyEndpointSpec::KineticEnergy { state_id: s } if s == state_id)
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn try_dispatch_points_gpu_2d(&mut self, state_id: &str, dt: f64, t: f64) -> Result<bool> {
        let Some(mgpu) = crate::sim_matter::matter_gpu() else {
            return Ok(false);
        };
        let Some(pts) = self.points.get(state_id).cloned() else {
            return Ok(false);
        };

        let mut gravity = [0.0_f64; 2];
        let mut grav_const = 0.0_f64;
        let mut coulomb_const = 0.0_f64;
        let mut restitution = 0.95_f64;
        let mut temperature = pts.init_temp.unwrap_or(1.0).max(0.05);
        let mut ensemble = crate::sim_matter_law::EnsembleMode::Nve;
        let mut consumed_rules: Vec<String> = Vec::new();
        let mut coupled_bodies: Vec<crate::sim_matter::MatterCoupledBody> = Vec::new();
        let mut body_vels: Vec<[f64; 2]> = Vec::new();
        let mut contact_bindings: Vec<(String, tutorlang::BodyCouplingRef)> = Vec::new();

        for r in &self.compiled.spec.rules {
            match r {
                RuleDeclSpec::Force {
                    rule_id,
                    target_state_id,
                    force,
                } if target_state_id == state_id => {
                    consumed_rules.push(rule_id.clone());
                    match force {
                        ForceRuleKind::Gravity { g, input_g } => {
                            gravity[0] += self.resolve_input(&input_g[0], g[0]);
                            gravity[1] += self.resolve_input(&input_g[1], g[1]);
                        }
                        ForceRuleKind::GravConst { g, g_input } => {
                            grav_const += self.resolve_input(g_input, *g);
                        }
                        ForceRuleKind::Coulomb { k, k_input } => {
                            coulomb_const += self.resolve_input(k_input, *k);
                        }
                        ForceRuleKind::Mie { .. } => {}
                        ForceRuleKind::SymForce => return Ok(false),
                    }
                }
                RuleDeclSpec::Thermostat {
                    rule_id,
                    target_state_id,
                    temp,
                    temp_input,
                    ..
                } if target_state_id == state_id => {
                    consumed_rules.push(rule_id.clone());
                    temperature = self.resolve_input(temp_input, *temp).max(0.05);
                    ensemble = crate::sim_matter_law::EnsembleMode::Nvt;
                }
                RuleDeclSpec::Contact {
                    rule_id,
                    event_id,
                    a_state_id,
                    b_target,
                    restitution: rest,
                } if a_state_id == state_id => {
                    consumed_rules.push(rule_id.clone());
                    restitution = *rest;
                    if let ContactTargetSpec::Body(br) = b_target
                        && let Some(b_rt) = self
                            .bodies
                            .get(&br.body_state_id)
                            .and_then(|bs| bs.get(&br.body_id))
                    {
                        coupled_bodies.push(crate::sim_matter::MatterCoupledBody {
                            obstacles: b_rt.world_shapes(),
                            center: b_rt.pos,
                            mass: b_rt.decl.mass,
                        });
                        body_vels.push([b_rt.vel[0], b_rt.vel[1]]);
                        contact_bindings.push((event_id.clone(), br.clone()));
                    }
                }
                _ => {}
            }
        }

        let bounds = [pts.bmin[0], pts.bmax[0], pts.bmin[1], pts.bmax[1]];
        let gpu_fills: Vec<tutorlang::SimMatterFill> = match (pts.spawn_min, pts.spawn_max) {
            (Some(smin), Some(smax)) => vec![tutorlang::SimMatterFill {
                obstacle: SimObstacleSpec::Rect {
                    center: [0.5 * (smin[0] + smax[0]), 0.5 * (smin[1] + smax[1])],
                    width: (smax[0] - smin[0]).abs().max(0.1),
                    height: (smax[1] - smin[1]).abs().max(0.1),
                    rot: 0.0,
                },
                phase: "gas".to_owned(),
                species_idx: 0,
            }],
            _ => Vec::new(),
        };
        let Some(batch) = mgpu.step_matter_and_readback_sync(
            self.gpu_owner_id,
            &self.compiled.spec.scene_id,
            state_id,
            bounds,
            pts.count as u32,
            temperature,
            gravity,
            grav_const,
            coulomb_const,
            restitution,
            ensemble,
            &pts.species,
            &[],
            &[],
            &[],
            &gpu_fills,
            &[],
            &coupled_bodies,
            &body_vels,
            1.0,
            self.epoch as i64,
            dt,
        ) else {
            return Ok(false);
        };

        // 严格核对 `(epoch, seq)` 单次提交不变量：杜绝跨 epoch 残留与同 seq 重复注入
        if batch.epoch != self.epoch || batch.seq <= pts.last_gpu_seq {
            return Ok(true);
        }

        if let Some(p_live) = self.points.get_mut(state_id) {
            p_live.gpu_temperature = Some(batch.temperature);
            p_live.gpu_pressure = Some(batch.pressure);
            p_live.last_gpu_seq = batch.seq;
            if let Some((g_pos, g_vel, g_sp)) =
                mgpu.readback_state_sync(self.gpu_owner_id, &self.compiled.spec.scene_id, state_id)
            {
                let n = p_live.count.min(g_pos.len()).min(g_vel.len());
                let max_sp = p_live.species.len().saturating_sub(1);
                for i in 0..n {
                    p_live.pos[i] = [g_pos[i][0], g_pos[i][1], 0.0];
                    p_live.vel[i] = [g_vel[i][0], g_vel[i][1], 0.0];
                    if let Some(&sp) = g_sp.get(i) {
                        p_live.sp_id[i] = (sp as usize).min(max_sp);
                    }
                }
            }
        }

        let eff_dt = dt.max(1e-9);
        for (bi, (event_id, br)) in contact_bindings.iter().enumerate() {
            let Some(imp) = batch.body_impulses.get(bi) else {
                continue;
            };
            let ledger = self.contact_ledgers.entry(event_id.clone()).or_default();
            if imp[3] > 1e-9 || imp[4] > 1e-9 || imp[5] > 1e-9 || imp[6] > 1e-9 || imp[7] > 1e-9 {
                ledger.record(ContactCommitRecord {
                    epoch: self.epoch,
                    tick: self.tick,
                    substep: 0,
                    sim_time: t,
                    dt_sub: dt,
                    impulse: [imp[0], imp[1], 0.0],
                    torque_z: imp[2],
                    side_normal_imp: [imp[4], imp[5], imp[6], imp[7]],
                });
            }
            if let Some(b_live) = self
                .bodies
                .get_mut(&br.body_state_id)
                .and_then(|bs| bs.get_mut(&br.body_id))
            {
                b_live.pending_force[0] += imp[0] / eff_dt;
                b_live.pending_force[1] += imp[1] / eff_dt;
                b_live.pending_torque += imp[2] / eff_dt;
            }
        }

        self.gpu_stepped_points.insert(state_id.to_owned());
        for rid in consumed_rules {
            self.dispatch_log.push(DispatchEntry {
                tick: self.tick,
                rule_id: rid,
                backend: DispatchBackend::Gpu,
            });
        }
        Ok(true)
    }

    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn try_dispatch_points_gpu_2d(&mut self, _state_id: &str, _dt: f64, _t: f64) -> Result<bool> {
        Ok(false)
    }

    // -------------------------------------------------------------------------
    // 3.10 统一测量求值（支持 State 与具名 ContactEvent，携带严格快照版本）
    // -------------------------------------------------------------------------

    pub fn evaluate_measure(&self, measure_id: &str) -> Result<f64> {
        self.evaluate_measure_with_obstacle(measure_id, None)
    }

    pub fn evaluate_measure_with_obstacle(
        &self,
        measure_id: &str,
        live_obs: Option<&SimObstacleSpec>,
    ) -> Result<f64> {
        let m = self
            .compiled
            .spec
            .measures
            .iter()
            .find(|x| x.measure_id == measure_id)
            .ok_or_else(|| anyhow::anyhow!("找不到测量声明 `{measure_id}`"))?;
        match &m.source {
            PlanMeasureSource::ContactEvent { event_id } => {
                let Some(ledger) = self.contact_ledgers.get(event_id) else {
                    return Ok(0.0);
                };
                // 从对应 contact 规则查找刚体面积
                let area = self
                    .compiled
                    .spec
                    .rules
                    .iter()
                    .find_map(|r| match r {
                        RuleDeclSpec::Contact {
                            event_id: eid,
                            b_target: ContactTargetSpec::Body(br),
                            ..
                        } if eid == event_id => self
                            .bodies
                            .get(&br.body_state_id)
                            .and_then(|bs| bs.get(&br.body_id))
                            .map(|b| b.side_area_2d(m.side.as_deref())),
                        _ => None,
                    })
                    .unwrap_or(1.0);
                let win = m.window.unwrap_or(0.25);
                Ok(ledger.window_pressure(self.epoch, m.side.as_deref(), area, win, self.sim_time))
            }
            PlanMeasureSource::State { state_id } => {
                if let Some(sc) = self.scalars.get(state_id) {
                    if let Some(ssa) = self.compiled.measure_ssas.get(measure_id) {
                        let params = self.collect_rule_params_f64(ssa);
                        let mut scratch = Vec::new();
                        return Ok(eval_sym_scalar_f64(
                            ssa,
                            &sc.values,
                            &params,
                            [0.0; 3],
                            self.sim_time,
                            &mut scratch,
                        ));
                    }
                    if let Some(pos) = sc.channels.iter().position(|c| c == &m.expr) {
                        return Ok(sc.values[pos]);
                    }
                    let rule = tutorlang::compile_expr_str_to_sym_rule(
                        &m.expr,
                        &sc.channels,
                        tutorlang::SymRuleMode::SystemRate,
                    )?;
                    let mut scratch = Vec::new();
                    return Ok(eval_sym_scalar_f64(
                        &rule,
                        &sc.values,
                        &[],
                        [0.0; 3],
                        self.sim_time,
                        &mut scratch,
                    ));
                }
                if let Some(gr_net) = self.graphs.get(state_id) {
                    let ch_idx = gr_net
                        .node_channels
                        .iter()
                        .position(|c| c == &m.expr)
                        .unwrap_or(0);
                    let n = gr_net.n_nodes.max(1);
                    let off = ch_idx * gr_net.n_nodes;
                    let slice =
                        &gr_net.cur_nodes[off..(off + gr_net.n_nodes).min(gr_net.cur_nodes.len())];
                    return Ok(match m.reduce {
                        MeasureReduceKind::PhaseOrder => {
                            let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
                            for &th in slice {
                                let (s, c) = f64::from(th).sin_cos();
                                sx += c;
                                sy += s;
                            }
                            sx.hypot(sy) / n as f64
                        }
                        MeasureReduceKind::Sum => slice.iter().map(|&v| f64::from(v)).sum(),
                        MeasureReduceKind::Max => slice
                            .iter()
                            .copied()
                            .map(f64::from)
                            .fold(f64::NEG_INFINITY, f64::max),
                        MeasureReduceKind::Min => slice
                            .iter()
                            .copied()
                            .map(f64::from)
                            .fold(f64::INFINITY, f64::min),
                        _ => slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64,
                    });
                }
                if let Some(pts) = self.points.get(state_id) {
                    return Ok(match m.expr.as_str() {
                        "temperature" => pts.mean_temperature(),
                        "kinetic_energy" => pts.total_kinetic_energy(),
                        "pressure" => pts.gpu_pressure.unwrap_or_else(|| {
                            let vol = if pts.is_3d {
                                ((pts.bmax[0] - pts.bmin[0])
                                    * (pts.bmax[1] - pts.bmin[1])
                                    * (pts.bmax[2] - pts.bmin[2]))
                                    .max(1e-6)
                            } else {
                                ((pts.bmax[0] - pts.bmin[0]) * (pts.bmax[1] - pts.bmin[1]))
                                    .max(1e-6)
                            };
                            let dof = if pts.is_3d { 3.0 } else { 2.0 };
                            2.0 * pts.total_kinetic_energy() / (dof * vol)
                        }),
                        _ => 0.0,
                    });
                }
                if let Some(bs) = self.bodies.get(state_id) {
                    if let Some(ssa) = self.compiled.measure_ssas.get(measure_id) {
                        let params = self.collect_rule_params_f64(ssa);
                        let chs = bs.pack_measure_channels();
                        let mut scratch = Vec::new();
                        return Ok(eval_sym_scalar_f64(
                            ssa,
                            &chs,
                            &params,
                            [0.0; 3],
                            self.sim_time,
                            &mut scratch,
                        ));
                    }
                    return Ok(0.0);
                }
                if let Some(gr) = self.grids.get(state_id) {
                    if let Some(ssa) = self.compiled.measure_ssas.get(measure_id) {
                        let params = self.collect_rule_params_f64(ssa);
                        let cells = gr.cells();
                        let mut ch = vec![0.0_f64; gr.n_scalars];
                        let mut scratch = Vec::new();
                        let mut acc = match m.reduce {
                            MeasureReduceKind::Max => f64::NEG_INFINITY,
                            MeasureReduceKind::Min => f64::INFINITY,
                            _ => 0.0,
                        };
                        for i in 0..cells {
                            for c in 0..gr.n_scalars {
                                ch[c] = f64::from(gr.buf[c * cells + i]);
                            }
                            let v = eval_sym_scalar_f64(
                                ssa,
                                &ch,
                                &params,
                                [0.0; 3],
                                self.sim_time,
                                &mut scratch,
                            );
                            match m.reduce {
                                MeasureReduceKind::Max => acc = acc.max(v),
                                MeasureReduceKind::Min => acc = acc.min(v),
                                _ => acc += v,
                            }
                        }
                        return Ok(match m.reduce {
                            MeasureReduceKind::Sum
                            | MeasureReduceKind::Max
                            | MeasureReduceKind::Min => acc,
                            _ => acc / cells.max(1) as f64,
                        });
                    }
                    let sample_point = || -> [f64; 3] {
                        if let Some(pt) = m.at {
                            return pt;
                        }
                        if let Some(obs) = live_obs.or(m.on_obstacle.as_ref()) {
                            match obs {
                                SimObstacleSpec::Circle { center, .. }
                                | SimObstacleSpec::Rect { center, .. } => {
                                    return [center[0], center[1], 0.0];
                                }
                                SimObstacleSpec::Sphere { center, .. }
                                | SimObstacleSpec::Box3D { center, .. } => return *center,
                                SimObstacleSpec::Segment { a, b, .. } => {
                                    return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.0];
                                }
                                _ => {}
                            }
                        }
                        [0.0; 3]
                    };
                    if m.expr == "speed" {
                        let vx_s = gr
                            .scalar_slot("vel", Some(0))
                            .or_else(|| gr.scalar_slot("vx", None));
                        let vy_s = gr
                            .scalar_slot("vel", Some(1))
                            .or_else(|| gr.scalar_slot("vy", None));
                        let vz_s = gr
                            .scalar_slot("vel", Some(2))
                            .or_else(|| gr.scalar_slot("vz", None));
                        if let (Some(sx), Some(sy)) = (vx_s, vy_s) {
                            if m.reduce == MeasureReduceKind::Value {
                                let p = sample_point();
                                let vx = gr.sample_world(sx, p[0], p[1], p[2], gr.edges[sx]);
                                let vy = gr.sample_world(sy, p[0], p[1], p[2], gr.edges[sy]);
                                let vz = vz_s
                                    .map(|sz| gr.sample_world(sz, p[0], p[1], p[2], gr.edges[sz]))
                                    .unwrap_or(0.0);
                                return Ok((vx * vx + vy * vy + vz * vz).sqrt());
                            }
                            let cells = gr.cells();
                            let mut sum = 0.0_f64;
                            let mut vmax = 0.0_f64;
                            for i in 0..cells {
                                let vx = f64::from(gr.buf[sx * cells + i]);
                                let vy = f64::from(gr.buf[sy * cells + i]);
                                let vz = vz_s
                                    .map(|sz| f64::from(gr.buf[sz * cells + i]))
                                    .unwrap_or(0.0);
                                let spd = (vx * vx + vy * vy + vz * vz).sqrt();
                                sum += spd;
                                vmax = vmax.max(spd);
                            }
                            return Ok(match m.reduce {
                                MeasureReduceKind::Max => vmax,
                                MeasureReduceKind::Sum => sum,
                                _ => sum / cells.max(1) as f64,
                            });
                        }
                    }
                    if let Some(slot) = gr.scalar_slot(&m.expr, None) {
                        return match m.reduce {
                            MeasureReduceKind::Mean => Ok(gr.channel_mean(slot)),
                            MeasureReduceKind::Sum => {
                                let cells = gr.cells();
                                let off = slot * cells;
                                Ok(gr.buf[off..off + cells].iter().map(|&v| f64::from(v)).sum())
                            }
                            MeasureReduceKind::Max => {
                                let cells = gr.cells();
                                let off = slot * cells;
                                Ok(gr.buf[off..off + cells]
                                    .iter()
                                    .copied()
                                    .map(f64::from)
                                    .fold(f64::NEG_INFINITY, f64::max))
                            }
                            MeasureReduceKind::Min => {
                                let cells = gr.cells();
                                let off = slot * cells;
                                Ok(gr.buf[off..off + cells]
                                    .iter()
                                    .copied()
                                    .map(f64::from)
                                    .fold(f64::INFINITY, f64::min))
                            }
                            MeasureReduceKind::Value => {
                                let p = sample_point();
                                Ok(gr.sample_world(slot, p[0], p[1], p[2], gr.edges[slot]))
                            }
                            _ => Ok(gr.channel_mean(slot)),
                        };
                    }
                    let rule = tutorlang::compile_expr_str_to_sym_rule(
                        &m.expr,
                        &gr.channels,
                        tutorlang::SymRuleMode::FieldRate,
                    )?;
                    let cells = gr.cells();
                    let mut ch = vec![0.0_f64; gr.n_scalars];
                    let mut scratch = Vec::new();
                    let mut sum = 0.0_f64;
                    for i in 0..cells {
                        for c in 0..gr.n_scalars {
                            ch[c] = f64::from(gr.buf[c * cells + i]);
                        }
                        sum += eval_sym_scalar_f64(
                            &rule,
                            &ch,
                            &[],
                            [0.0; 3],
                            self.sim_time,
                            &mut scratch,
                        );
                    }
                    return Ok(sum / cells.max(1) as f64);
                }
                bail!("measure `{measure_id}` 找不到状态 `{state_id}`")
            }
        }
    }
}

// =============================================================================
// 4. 几何辅助：真实矩形轮廓采样、圆-障碍接触与确定性初始化
// =============================================================================

fn plan_edge_to_sym(m: PlanEdgeMode) -> EdgeMode {
    match m {
        PlanEdgeMode::Clamp => EdgeMode::Clamp,
        PlanEdgeMode::Periodic => EdgeMode::Periodic,
        PlanEdgeMode::Dirichlet { value } => EdgeMode::Dirichlet(value),
    }
}

fn point_in_obstacle_2d(obs: &SimObstacleSpec, wx: f64, wy: f64) -> bool {
    match obs {
        SimObstacleSpec::Circle { center, radius } => {
            (wx - center[0]).hypot(wy - center[1]) <= *radius
        }
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => {
            let dx = wx - center[0];
            let dy = wy - center[1];
            let (sr, cr) = (-rot).sin_cos();
            let lx = dx * cr - dy * sr;
            let ly = dx * sr + dy * cr;
            lx.abs() <= 0.5 * width && ly.abs() <= 0.5 * height
        }
        SimObstacleSpec::Polygon { points } => {
            if points.len() < 3 {
                return false;
            }
            let mut inside = false;
            let n = points.len();
            let mut j = n - 1;
            for i in 0..n {
                let (xi, yi) = (points[i][0], points[i][1]);
                let (xj, yj) = (points[j][0], points[j][1]);
                let intersects = ((yi > wy) != (yj > wy))
                    && (wx < (xj - xi) * (wy - yi) / (yj - yi + 1e-18) + xi);
                if intersects {
                    inside = !inside;
                }
                j = i;
            }
            inside
        }
        _ => false,
    }
}

/// 真实几何轮廓采样：对 `Rect` 沿四条真边均匀采样（零椭圆近似），对 `Circle` 沿圆周均匀采样。
/// 返回 `(wx, wy, nx, ny, ds)`。
fn sample_contour_2d(obs: &SimObstacleSpec, eps_n: f64) -> Vec<(f64, f64, f64, f64, f64)> {
    let mut out = Vec::new();
    match obs {
        SimObstacleSpec::Circle { center, radius } => {
            let n = 64usize;
            let dth = std::f64::consts::TAU / n as f64;
            let ds = radius * dth;
            for k in 0..n {
                let th = (k as f64 + 0.5) * dth;
                let (st, ct) = th.sin_cos();
                out.push((
                    center[0] + (radius + eps_n) * ct,
                    center[1] + (radius + eps_n) * st,
                    ct,
                    st,
                    ds,
                ));
            }
        }
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => {
            let hw = 0.5 * width;
            let hh = 0.5 * height;
            let (sr, cr) = rot.sin_cos();
            let emit_edge = |out: &mut Vec<(f64, f64, f64, f64, f64)>,
                             p0: [f64; 2],
                             p1: [f64; 2],
                             ln: [f64; 2],
                             segs: usize| {
                let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                let ds = len / segs as f64;
                let nx = ln[0] * cr - ln[1] * sr;
                let ny = ln[0] * sr + ln[1] * cr;
                for k in 0..segs {
                    let u = (k as f64 + 0.5) / segs as f64;
                    let lx = p0[0] + (p1[0] - p0[0]) * u + ln[0] * eps_n;
                    let ly = p0[1] + (p1[1] - p0[1]) * u + ln[1] * eps_n;
                    let wx = center[0] + lx * cr - ly * sr;
                    let wy = center[1] + lx * sr + ly * cr;
                    out.push((wx, wy, nx, ny, ds));
                }
            };
            let nx_s = ((width / 0.12).ceil() as usize).clamp(8, 32);
            let ny_s = ((height / 0.12).ceil() as usize).clamp(8, 32);
            emit_edge(&mut out, [-hw, hh], [hw, hh], [0.0, 1.0], nx_s); // +y
            emit_edge(&mut out, [-hw, -hh], [hw, -hh], [0.0, -1.0], nx_s); // -y
            emit_edge(&mut out, [hw, -hh], [hw, hh], [1.0, 0.0], ny_s); // +x
            emit_edge(&mut out, [-hw, -hh], [-hw, hh], [-1.0, 0.0], ny_s); // -x
        }
        _ => {}
    }
    out
}

/// 2D 圆粒子 vs 障碍物精确接触检测，返回 `(nx, ny, penetration, side_idx)`，法向从障碍指向粒子。
fn circle_vs_obstacle_contact(
    px: f64,
    py: f64,
    rad: f64,
    obs: &SimObstacleSpec,
) -> Option<(f64, f64, f64, Option<usize>)> {
    match obs {
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => {
            let dx = px - center[0];
            let dy = py - center[1];
            let (sr, cr) = (-rot).sin_cos();
            let lx = dx * cr - dy * sr;
            let ly = dx * sr + dy * cr;
            let hw = 0.5 * width;
            let hh = 0.5 * height;
            let cx = lx.clamp(-hw, hw);
            let cy = ly.clamp(-hh, hh);
            let rx = lx - cx;
            let ry = ly - cy;
            let dist = rx.hypot(ry);
            let (lnx, lny, pen, side) = if dist > 1e-9 {
                if dist >= rad {
                    return None;
                }
                let nx = rx / dist;
                let ny = ry / dist;
                let side = if nx.abs() >= ny.abs() {
                    if nx > 0.0 { Some(0) } else { Some(1) }
                } else if ny > 0.0 {
                    Some(2)
                } else {
                    Some(3)
                };
                (nx, ny, rad - dist, side)
            } else {
                // 粒子中心已落入矩形内部：沿最近边推出
                let pen_x = hw - lx.abs();
                let pen_y = hh - ly.abs();
                if pen_x < pen_y {
                    let s = if lx >= 0.0 { 1.0 } else { -1.0 };
                    (s, 0.0, pen_x + rad, if s > 0.0 { Some(0) } else { Some(1) })
                } else {
                    let s = if ly >= 0.0 { 1.0 } else { -1.0 };
                    (0.0, s, pen_y + rad, if s > 0.0 { Some(2) } else { Some(3) })
                }
            };
            let (sr_f, cr_f) = rot.sin_cos();
            let wnx = lnx * cr_f - lny * sr_f;
            let wny = lnx * sr_f + lny * cr_f;
            Some((wnx, wny, pen, side))
        }
        SimObstacleSpec::Circle { center, radius } => {
            let dx = px - center[0];
            let dy = py - center[1];
            let dist = dx.hypot(dy);
            let min_d = radius + rad;
            if dist >= min_d {
                return None;
            }
            let (nx, ny) = if dist > 1e-9 {
                (dx / dist, dy / dist)
            } else {
                (0.0, 1.0)
            };
            let side = if nx.abs() >= ny.abs() {
                if nx > 0.0 { Some(0) } else { Some(1) }
            } else if ny > 0.0 {
                Some(2)
            } else {
                Some(3)
            };
            Some((nx, ny, min_d - dist, side))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_points_state(
    st: &SimStateDeclSpec,
    count: usize,
    bmin: [f64; 3],
    bmax: [f64; 3],
    spawn_min: Option<[f64; 3]>,
    spawn_max: Option<[f64; 3]>,
    is_3d: bool,
    species: &[SimMatterSpecies],
    init_temp: Option<f64>,
    seed: u64,
) -> PointsStateRt {
    let smin = spawn_min.unwrap_or(bmin);
    let smax = spawn_max.unwrap_or(bmax);
    let sp_list = if species.is_empty() {
        vec![SimMatterSpecies {
            name: "default".to_owned(),
            sigma: 0.1,
            eps: 0.0,
            mass: 1.0,
            charge: 0.0,
            color: tutorlang::SceneColor::rgba(0.22, 0.74, 0.97, 1.0),
        }]
    } else {
        species.to_vec()
    };
    let mut rng = seed.max(1);
    let mut next_u01 = || -> f64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut pos = Vec::with_capacity(count);
    let mut vel = Vec::with_capacity(count);
    let mut sp_id = Vec::with_capacity(count);
    let temp = init_temp.unwrap_or(0.0).max(0.0);
    let dof = if is_3d { 3.0 } else { 2.0 };
    for i in 0..count {
        let s_idx = i % sp_list.len();
        sp_id.push(s_idx);
        let pad = 0.5 * sp_list[s_idx].sigma;
        let px = smin[0] + pad + (smax[0] - smin[0] - 2.0 * pad).max(1e-4) * next_u01();
        let py = smin[1] + pad + (smax[1] - smin[1] - 2.0 * pad).max(1e-4) * next_u01();
        let pz = if is_3d {
            smin[2] + pad + (smax[2] - smin[2] - 2.0 * pad).max(1e-4) * next_u01()
        } else {
            0.0
        };
        pos.push([px, py, pz]);
        if temp > 0.0 {
            let m = sp_list[s_idx].mass.max(1e-9);
            let speed = (dof * temp / m).sqrt();
            let ang = next_u01() * std::f64::consts::TAU;
            if is_3d {
                let cz = 2.0 * next_u01() - 1.0;
                let sz = (1.0 - cz * cz).max(0.0).sqrt();
                vel.push([speed * sz * ang.cos(), speed * sz * ang.sin(), speed * cz]);
            } else {
                vel.push([speed * ang.cos(), speed * ang.sin(), 0.0]);
            }
        } else {
            vel.push([0.0, 0.0, 0.0]);
        }
    }
    let attr_names: Vec<String> = st.channels.iter().map(|c| c.name.clone()).collect();
    let attrs: Vec<Vec<f64>> = st
        .channels
        .iter()
        .map(|c| vec![c.init_values.first().copied().unwrap_or(0.0); count])
        .collect();
    PointsStateRt {
        count,
        bmin,
        bmax,
        spawn_min,
        spawn_max,
        is_3d,
        species: sp_list,
        pos,
        vel,
        sp_id,
        attr_names,
        attrs,
        init_temp,
        seed,
        gpu_temperature: None,
        gpu_pressure: None,
        last_gpu_seq: 0,
    }
}

fn point_in_obstacle_3d(obs: &SimObstacleSpec, wx: f64, wy: f64, wz: f64) -> bool {
    match obs {
        SimObstacleSpec::Sphere { center, radius } => {
            let dx = wx - center[0];
            let dy = wy - center[1];
            let dz = wz - center[2];
            dx * dx + dy * dy + dz * dz <= radius * radius
        }
        SimObstacleSpec::Box3D { center, size } => {
            (wx - center[0]).abs() <= 0.5 * size[0]
                && (wy - center[1]).abs() <= 0.5 * size[1]
                && (wz - center[2]).abs() <= 0.5 * size[2]
        }
        SimObstacleSpec::Cylinder {
            base1,
            base2,
            radius,
        } => {
            let ab = [
                base2[0] - base1[0],
                base2[1] - base1[1],
                base2[2] - base1[2],
            ];
            let ap = [wx - base1[0], wy - base1[1], wz - base1[2]];
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if ab2 <= 1e-12 {
                return false;
            }
            let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2;
            if !(0.0..=1.0).contains(&t) {
                return false;
            }
            let dx = ap[0] - t * ab[0];
            let dy = ap[1] - t * ab[1];
            let dz = ap[2] - t * ab[2];
            dx * dx + dy * dy + dz * dz <= radius * radius
        }
        _ => point_in_obstacle_2d(obs, wx, wy),
    }
}

fn apply_grid_regions_and_solids(gr: &mut GridStateRt) {
    if gr.regions.is_empty() && gr.solids.is_empty() {
        return;
    }
    let regions = gr.regions.clone();
    let solids = gr.solids.clone();
    let [nx, ny, nz] = gr.dims;
    let cells = gr.cells();
    let is_3d = nz > 1;
    let mut apply_one = |obs: &SimObstacleSpec, values: &[(String, f64)]| {
        let mut slot_vals: Vec<(usize, f32)> = Vec::new();
        for (k, v) in values {
            let slot = gr.scalar_slot(k, None).or_else(|| match k.as_str() {
                "vx" => gr.scalar_slot("vel", Some(0)),
                "vy" => gr.scalar_slot("vel", Some(1)),
                "vz" => gr.scalar_slot("vel", Some(2)),
                _ => None,
            });
            if let Some(s) = slot {
                slot_vals.push((s, *v as f32));
            }
        }
        if slot_vals.is_empty() {
            return;
        }
        for iz in 0..nz {
            let wz = if is_3d {
                gr.bmin[2] + (iz as f64 + 0.5) * gr.hz
            } else {
                0.0
            };
            for iy in 0..ny {
                let wy = gr.bmin[1] + (iy as f64 + 0.5) * gr.hy;
                for ix in 0..nx {
                    let wx = gr.bmin[0] + (ix as f64 + 0.5) * gr.hx;
                    let inside = if is_3d {
                        point_in_obstacle_3d(obs, wx, wy, wz)
                    } else {
                        point_in_obstacle_2d(obs, wx, wy)
                    };
                    if inside {
                        let idx = (iz * ny + iy) * nx + ix;
                        for &(s, val) in &slot_vals {
                            gr.buf[s * cells + idx] = val;
                        }
                    }
                }
            }
        }
    };
    for r in &regions {
        apply_one(&r.obstacle, &r.values);
    }
    for s in &solids {
        apply_one(&s.obstacle, &s.values);
    }
}

fn build_graph_state(
    st: &SimStateDeclSpec,
    nodes: &[tutorlang::GraphNodeSpec],
    edges: &[tutorlang::GraphEdgeSpec],
    directed: bool,
) -> GraphStateRt {
    let n_nodes = nodes.len();
    let n_edges = edges.len();
    let mut adj_u: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
    let mut adj_in: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
    let mut adj_out: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_nodes];
    for (ei, e) in edges.iter().enumerate() {
        let a = e.a;
        let b = e.b;
        if a < n_nodes && b < n_nodes {
            adj_out[a].push((b as u32, ei as u32));
            adj_in[b].push((a as u32, ei as u32));
            adj_u[a].push((b as u32, ei as u32));
            if !directed && a != b {
                adj_u[b].push((a as u32, ei as u32));
            }
        }
    }
    let to_csr = |adj: Vec<Vec<(u32, u32)>>| -> GraphCsr {
        let mut offsets = Vec::with_capacity(adj.len() + 1);
        let mut neighbors = Vec::new();
        let mut edge_ids = Vec::new();
        offsets.push(0u32);
        for list in adj {
            for (nb, eid) in list {
                neighbors.push(nb);
                edge_ids.push(eid);
            }
            offsets.push(neighbors.len() as u32);
        }
        GraphCsr {
            n_nodes,
            offsets,
            neighbors,
            edges: edge_ids,
        }
    };
    let node_channels: Vec<String> = st
        .channels
        .iter()
        .filter(|c| !c.is_edge_channel)
        .map(|c| c.name.clone())
        .collect();
    let edge_channels: Vec<String> = st
        .channels
        .iter()
        .filter(|c| c.is_edge_channel)
        .map(|c| c.name.clone())
        .collect();
    let mut cur_nodes = vec![0.0_f32; node_channels.len() * n_nodes];
    for (ci, cname) in node_channels.iter().enumerate() {
        let default_v = st
            .channels
            .iter()
            .find(|c| !c.is_edge_channel && c.name == *cname)
            .and_then(|c| c.init_values.first().copied())
            .unwrap_or(0.0);
        for (u, n) in nodes.iter().enumerate() {
            let v = match cname.as_str() {
                "x" => n.attrs.get("x").copied().unwrap_or(n.at[0]),
                "y" => n.attrs.get("y").copied().unwrap_or(n.at[1]),
                "z" => n.attrs.get("z").copied().unwrap_or(n.at[2]),
                "fixed" => n
                    .attrs
                    .get("fixed")
                    .copied()
                    .unwrap_or(if n.fixed { 1.0 } else { 0.0 }),
                _ => n.attrs.get(cname).copied().unwrap_or(default_v),
            };
            cur_nodes[ci * n_nodes + u] = v as f32;
        }
    }
    let mut cur_edges = vec![0.0_f32; edge_channels.len() * n_edges.max(1)];
    for (ci, cname) in edge_channels.iter().enumerate() {
        let default_v = st
            .channels
            .iter()
            .find(|c| c.is_edge_channel && c.name == *cname)
            .and_then(|c| c.init_values.first().copied())
            .unwrap_or(1.0);
        for (ei, e) in edges.iter().enumerate() {
            let v = if cname == "rest_len" {
                e.attrs.get("rest_len").copied().unwrap_or_else(|| {
                    if e.a < n_nodes && e.b < n_nodes {
                        let pa = nodes[e.a].at;
                        let pb = nodes[e.b].at;
                        ((pb[0] - pa[0]).powi(2)
                            + (pb[1] - pa[1]).powi(2)
                            + (pb[2] - pa[2]).powi(2))
                        .sqrt()
                    } else {
                        default_v
                    }
                })
            } else {
                e.attrs.get(cname).copied().unwrap_or(default_v)
            };
            cur_edges[ci * n_edges.max(1) + ei] = v as f32;
        }
    }
    let node_pos: Vec<[f64; 3]> = nodes.iter().map(|n| n.at).collect();
    let edges_ab: Vec<(usize, usize)> = edges.iter().map(|e| (e.a, e.b)).collect();
    GraphStateRt {
        n_nodes,
        n_edges,
        node_pos,
        edges_ab,
        csr_undir: to_csr(adj_u),
        csr_in: to_csr(adj_in),
        csr_out: to_csr(adj_out),
        node_channels,
        edge_channels,
        cur_nodes,
        cur_edges,
    }
}
