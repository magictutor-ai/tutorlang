#![allow(dead_code)]

#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

#[cfg(not(target_arch = "wasm32"))]
static NEXT_MATTER3D_WORLD_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(not(target_arch = "wasm32"))]
use bytemuck::{Pod, Zeroable};
#[cfg(not(target_arch = "wasm32"))]
use tutorlang::{SimMatterSpecies, SimObstacleSpec};
#[cfg(not(target_arch = "wasm32"))]
use wgpu::util::DeviceExt;

#[cfg(not(target_arch = "wasm32"))]
const M3D_GRID_BUF_U32S: usize = 49216 + 32768;

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Matter3DUniforms {
    dims: [u32; 4],
    grid_dims: [u32; 4],
    bmin_dt: [f32; 4],
    bmax_temp: [f32; 4],
    grav_alpha: [f32; 4],
    phys: [f32; 4],
    display_scale: [f32; 4],
    cell_size: [f32; 4],
    eps_mat: [[f32; 4]; 16],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSpecies3D {
    params: [f32; 4],
    color: [f32; 4],
    extra: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuAttractor3D {
    info: [u32; 4],
    a: [f32; 4],
    b: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuSprite3D {
    pub(crate) pos_rad: [f32; 4],
    pub(crate) color_speed: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
struct Matter3DWorldGpu {
    world_id: u64,
    count: u32,
    n_species: usize,
    bounds: [f64; 4],
    bounds_z: [f64; 2],
    reset_token: i64,
    grav_const_seed: bool,
    step_seq: u64,
    #[allow(dead_code)]
    pos_a: wgpu::Buffer,
    #[allow(dead_code)]
    pos_b: wgpu::Buffer,
    #[allow(dead_code)]
    vel_a: wgpu::Buffer,
    #[allow(dead_code)]
    vel_b: wgpu::Buffer,
    species_buf: wgpu::Buffer,
    _grid_buf: wgpu::Buffer,
    obs_buf: wgpu::Buffer,
    uni_buf: wgpu::Buffer,
    sprite_buf: Arc<wgpu::Buffer>,
    bg_a_to_b: wgpu::BindGroup,
    bg_b_to_a: wgpu::BindGroup,
    ping: bool,
    /// 持久化异步遥测回读缓冲（每 2 帧异步更新一次 `(p_3d, t_meas, mean_speed, total_ke)`，消除每帧新建 staging buffer 与同步阻塞）。
    rb_pos: Arc<wgpu::Buffer>,
    rb_vel: Arc<wgpu::Buffer>,
    rb_in_flight: Arc<AtomicBool>,
    rb_latest: Arc<Mutex<Option<(f64, f64, f64, f64)>>>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct Matter3DGpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    clear_grid_pipe: wgpu::ComputePipeline,
    count_cells_pipe: wgpu::ComputePipeline,
    prefix_blocks_pipe: wgpu::ComputePipeline,
    prefix_top_pipe: wgpu::ComputePipeline,
    add_offsets_pipe: wgpu::ComputePipeline,
    scatter_pipe: wgpu::ComputePipeline,
    pipeline: wgpu::ComputePipeline,
    worlds: Mutex<HashMap<(u64, String, String), Matter3DWorldGpu>>,
}

#[cfg(not(target_arch = "wasm32"))]
static MATTER3D_GPU: OnceLock<Option<Matter3DGpuEngine>> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn matter3d_gpu() -> Option<&'static Matter3DGpuEngine> {
    MATTER3D_GPU.get_or_init(Matter3DGpuEngine::init).as_ref()
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn matter3d_gpu_if_initialized() -> Option<&'static Matter3DGpuEngine> {
    MATTER3D_GPU.get().and_then(|o| o.as_ref())
}

#[cfg(not(target_arch = "wasm32"))]
fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_species_3d(species: &[SimMatterSpecies]) -> Vec<GpuSpecies3D> {
    if species.is_empty() {
        return vec![GpuSpecies3D {
            params: [0.08, 0.2, 1.0, 1.0],
            color: [0.35, 0.72, 1.0, 1.0],
            extra: [0.0; 4],
        }];
    }
    species
        .iter()
        .map(|s| {
            let m = s.mass.max(0.05) as f32;
            GpuSpecies3D {
                params: [s.sigma.max(0.02) as f32, s.eps as f32, m, 1.0 / m],
                color: [
                    s.color.r as f32,
                    s.color.g as f32,
                    s.color.b as f32,
                    s.color.a as f32,
                ],
                extra: [s.charge as f32, 0.0, 0.0, 0.0],
            }
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_attractors_3d(
    obs: &[SimObstacleSpec],
    obs_masses: &[f64],
    default_z: [f64; 2],
) -> ([GpuAttractor3D; 64], u32) {
    let mut out = [GpuAttractor3D::zeroed(); 64];
    let z_mid = (0.5 * (default_z[0] + default_z[1])) as f32;
    let mut cnt = 0u32;
    for (idx, o) in obs.iter().enumerate() {
        if cnt >= 64 {
            break;
        }
        let mass = obs_masses.get(idx).copied().unwrap_or(0.0).max(0.0) as f32;
        match o {
            SimObstacleSpec::Sphere { center, radius } => {
                out[cnt as usize] = GpuAttractor3D {
                    info: [0, 0, 0, 0],
                    a: [
                        center[0] as f32,
                        center[1] as f32,
                        center[2] as f32,
                        *radius as f32,
                    ],
                    b: [0.0, 0.0, 0.0, mass],
                };
                cnt += 1;
            }
            SimObstacleSpec::Circle { center, radius } => {
                out[cnt as usize] = GpuAttractor3D {
                    info: [0, 0, 0, 0],
                    a: [center[0] as f32, center[1] as f32, z_mid, *radius as f32],
                    b: [0.0, 0.0, 0.0, mass],
                };
                cnt += 1;
            }
            SimObstacleSpec::Box3D { center, size } => {
                out[cnt as usize] = GpuAttractor3D {
                    info: [1, 0, 0, 0],
                    a: [center[0] as f32, center[1] as f32, center[2] as f32, 0.0],
                    b: [
                        (0.5 * size[0]) as f32,
                        (0.5 * size[1]) as f32,
                        (0.5 * size[2]) as f32,
                        0.0,
                    ],
                };
                cnt += 1;
            }
            SimObstacleSpec::Cylinder {
                base1,
                base2,
                radius,
            } => {
                out[cnt as usize] = GpuAttractor3D {
                    info: [2, 0, 0, 0],
                    a: [
                        base1[0] as f32,
                        base1[1] as f32,
                        base1[2] as f32,
                        *radius as f32,
                    ],
                    b: [base2[0] as f32, base2[1] as f32, base2[2] as f32, 0.0],
                };
                cnt += 1;
            }
            SimObstacleSpec::Plane {
                origin,
                normal,
                thickness,
            } => {
                let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                    .sqrt()
                    .max(1e-9);
                out[cnt as usize] = GpuAttractor3D {
                    info: [3, 0, 0, 0],
                    a: [
                        origin[0] as f32,
                        origin[1] as f32,
                        origin[2] as f32,
                        (*thickness * 0.5) as f32,
                    ],
                    b: [
                        (normal[0] / nlen) as f32,
                        (normal[1] / nlen) as f32,
                        (normal[2] / nlen) as f32,
                        0.0,
                    ],
                };
                cnt += 1;
            }
            _ => {}
        }
    }
    (out, cnt)
}

#[cfg(not(target_arch = "wasm32"))]
fn seed_particles_3d(
    count: usize,
    bounds: [f64; 4],
    bounds_z: [f64; 2],
    species: &[GpuSpecies3D],
    obstacles: &[SimObstacleSpec],
    obs_masses: &[f64],
    grav_const: f64,
    temperature: f64,
    reset_token: i64,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<GpuSprite3D>) {
    let mut rng = (reset_token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    let cz = 0.5 * (bounds_z[0] + bounds_z[1]);
    let rx_max = 0.44 * (bounds[1] - bounds[0]).abs().max(1.0);
    let ry_max = 0.44 * (bounds[3] - bounds[2]).abs().max(1.0);
    let rz_max = 0.44 * (bounds_z[1] - bounds_z[0]).abs().max(1.0);
    let r_disk = rx_max.min(ry_max);

    // 仅收集显式声明 `solid(geom, mass=M)` 且 M > 0 的引力源（消除隐式把任意球体变黑洞的魔术）
    let mut attractors: Vec<([f64; 3], f64, f64)> = obstacles
        .iter()
        .enumerate()
        .filter_map(|(idx, o)| {
            let m = obs_masses.get(idx).copied().unwrap_or(0.0);
            if !(m > 0.0 && m.is_finite()) {
                return None;
            }
            match o {
                SimObstacleSpec::Sphere { center, radius } => Some((*center, *radius, m)),
                SimObstacleSpec::Circle { center, radius } => {
                    Some(([center[0], center[1], cz], *radius, m))
                }
                _ => None,
            }
        })
        .collect();
    attractors.sort_by(|a, b| b.2.total_cmp(&a.2));

    let n_sp = species.len().max(1);
    let mut pos = Vec::with_capacity(count);
    let mut vel = Vec::with_capacity(count);
    let mut sprites = Vec::with_capacity(count);

    for i in 0..count {
        let u1 = lcg_next(&mut rng).clamp(1e-6, 0.999999);
        let u2 = lcg_next(&mut rng);
        let u3 = lcg_next(&mut rng).clamp(1e-6, 0.999999);
        let u4 = lcg_next(&mut rng);
        let u5 = lcg_next(&mut rng).clamp(1e-6, 0.999999);
        let u6 = lcg_next(&mut rng);
        let sp_idx = i % n_sp;

        let (mut px, mut py, mut pz, vx, vy, vz) = if grav_const > 0.0 && !attractors.is_empty() {
            // 诚实轴对称开普勒圆盘初态（不手画任何预设旋臂或按半径强染色；潮汐旋臂完全由伴星/自引力涌现）
            let (center, primary_rad, primary_mass) = attractors[0];
            let r_in = (primary_rad * 1.9).max(0.65);
            let r_out = r_disk.max(r_in + 0.6);
            let frac = u1.sqrt();
            let r = r_in + frac * (r_out - r_in);
            let theta = u2 * std::f64::consts::TAU;
            let gauss_z = (-2.0 * u3.ln()).sqrt() * (std::f64::consts::TAU * u4).cos();
            let gauss_r = (-2.0 * u3.ln()).sqrt() * (std::f64::consts::TAU * u4).sin();
            let scale_h = (0.06 + 0.08 * frac) * rz_max.min(1.0);
            let px = (center[0] + r * theta.cos()).clamp(bounds[0] + 0.12, bounds[1] - 0.12);
            let py = (center[1] + r * theta.sin()).clamp(bounds[2] + 0.12, bounds[3] - 0.12);
            let pz = (center[2] + gauss_z * scale_h).clamp(bounds_z[0] + 0.12, bounds_z[1] - 0.12);

            let a_mu = primary_mass * grav_const;
            let soft_c = (0.55 * primary_rad).max(crate::sim_matter_law::ATTRACTOR_SOFT_MIN);
            let v_circ = (a_mu * r * r / (r * r + soft_c * soft_c).powf(1.5)).sqrt();
            let disp = (temperature.max(0.01) * 0.15).sqrt();
            let vx = -v_circ * theta.sin() + gauss_r * disp * theta.cos();
            let vy = v_circ * theta.cos() + gauss_r * disp * theta.sin();
            let vz = gauss_z * disp * 0.45;
            (px, py, pz, vx, vy, vz)
        } else {
            // 精确 3D 麦克斯韦-玻尔兹曼高斯速度分布（严格满足 E[0.5*m*v^2] = 1.5*T，消除均匀分布 1/3 温度偏低）
            let px = bounds[0] + (bounds[1] - bounds[0]) * (0.08 + 0.84 * u1);
            let py = bounds[2] + (bounds[3] - bounds[2]) * (0.08 + 0.84 * u2);
            let pz = bounds_z[0] + (bounds_z[1] - bounds_z[0]) * (0.08 + 0.84 * u3);
            let inv_m = species[sp_idx].params[3] as f64;
            let std_v = (temperature.max(crate::sim_matter_law::MIN_TEMPERATURE) * inv_m).sqrt();
            let g1 = (-2.0 * u3.ln()).sqrt() * (std::f64::consts::TAU * u4).cos();
            let g2 = (-2.0 * u3.ln()).sqrt() * (std::f64::consts::TAU * u4).sin();
            let g3 = (-2.0 * u5.ln()).sqrt() * (std::f64::consts::TAU * u6).cos();
            (px, py, pz, g1 * std_v, g2 * std_v, g3 * std_v)
        };

        // 避障：将落入实心球障碍内部的粒子推到表面外
        let rad = crate::sim_matter_law::COLLISION_RADIUS_MULT * species[sp_idx].params[0] as f64;
        for o in obstacles {
            if let SimObstacleSpec::Sphere { center, radius } = o {
                let dx = px - center[0];
                let dy = py - center[1];
                let dz = pz - center[2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let safe = radius + rad + 0.05;
                if d < safe {
                    let (nx, ny, nz) = if d > 1e-5 {
                        (dx / d, dy / d, dz / d)
                    } else {
                        (1.0, 0.0, 0.0)
                    };
                    px = (center[0] + nx * safe).clamp(bounds[0] + rad, bounds[1] - rad);
                    py = (center[1] + ny * safe).clamp(bounds[2] + rad, bounds[3] - rad);
                    pz = (center[2] + nz * safe).clamp(bounds_z[0] + rad, bounds_z[1] - rad);
                }
            }
        }

        let sp = species[sp_idx];
        pos.push([px as f32, py as f32, pz as f32, sp_idx as f32]);
        vel.push([vx as f32, vy as f32, vz as f32, 0.0]);
        let spd = ((vx * vx + vy * vy + vz * vz).sqrt() / 5.5).clamp(0.0, 1.0) as f32;
        sprites.push(GpuSprite3D {
            pos_rad: [px as f32, py as f32, pz as f32, sp.params[0] * 0.95],
            color_speed: [sp.color[0], sp.color[1], sp.color[2], spd],
        });
    }
    (pos, vel, sprites)
}

#[cfg(not(target_arch = "wasm32"))]
impl Matter3DGpuEngine {
    fn init() -> Option<Self> {
        let core = crate::gpu_surface::gpu_core()?;
        let device = core.device.clone();
        let queue = core.queue.clone();

        let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim_matter_3d_compute.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sim_matter_3d_compute.wgsl").into()),
        });
        let stor = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matter3d-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                stor(1, true),
                stor(2, false),
                stor(3, true),
                stor(4, false),
                stor(5, true),
                stor(6, true),
                stor(7, false),
                stor(8, false),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matter3d-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mk_p = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let clear_grid_pipe = mk_p("m3d_clear_grid");
        let count_cells_pipe = mk_p("m3d_count_cells");
        let prefix_blocks_pipe = mk_p("m3d_prefix_sum_blocks");
        let prefix_top_pipe = mk_p("m3d_prefix_sum_top");
        let add_offsets_pipe = mk_p("m3d_add_block_offsets");
        let scatter_pipe = mk_p("m3d_scatter");
        let pipeline = mk_p("matter_3d_step");

        Some(Self {
            device,
            queue,
            bgl,
            clear_grid_pipe,
            count_cells_pipe,
            prefix_blocks_pipe,
            prefix_top_pipe,
            add_offsets_pipe,
            scatter_pipe,
            pipeline,
            worlds: Mutex::new(HashMap::new()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_world(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
        bounds: [f64; 4],
        bounds_z: [f64; 2],
        count: u32,
        temperature: f64,
        gravity: [f64; 3],
        grav_const: f64,
        coulomb_const: f64,
        restitution: f64,
        ensemble: crate::sim_matter_law::EnsembleMode,
        species: &[SimMatterSpecies],
        eps_mat: &[f64],
        obstacles: &[SimObstacleSpec],
        obstacle_masses: &[f64],
        reset_token: i64,
        dt_sec: f64,
    ) -> Option<(Arc<wgpu::Buffer>, u32, u64, u64)> {
        let count = count.clamp(1, 32768);
        let key = (owner_id, view_id.to_owned(), node_id.to_owned());
        let sp_list = crate::sim_matter::default_species_list(species);
        let eps_full = crate::sim_matter::default_eps_mat(&sp_list, eps_mat);
        let gpu_eps: Vec<f32> = eps_full.iter().map(|&v| v as f32).collect();
        let sp_vec = pack_species_3d(&sp_list);
        let n_sp = sp_vec.len().max(1);
        let (obs_arr, obs_cnt) = pack_attractors_3d(obstacles, obstacle_masses, bounds_z);
        let has_g = grav_const > 0.0;

        let mut guard = self.worlds.lock().ok()?;
        let need_init = guard.get(&key).is_none_or(|w| {
            w.count != count
                || w.n_species != n_sp
                || w.bounds != bounds
                || w.bounds_z != bounds_z
                || w.reset_token != reset_token
                || w.grav_const_seed != has_g
        });

        if need_init {
            let (pos_init, vel_init, sprite_init) = seed_particles_3d(
                count as usize,
                bounds,
                bounds_z,
                &sp_vec,
                obstacles,
                obstacle_masses,
                grav_const,
                temperature,
                reset_token,
            );
            let pos_a = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-pos-a"),
                    contents: bytemuck::cast_slice(&pos_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let pos_b = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-pos-b"),
                    contents: bytemuck::cast_slice(&pos_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let vel_a = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-vel-a"),
                    contents: bytemuck::cast_slice(&vel_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let vel_b = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-vel-b"),
                    contents: bytemuck::cast_slice(&vel_init),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
            let species_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-species"),
                    contents: bytemuck::cast_slice(&sp_vec),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let grid_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m3d-grid-buf"),
                size: (M3D_GRID_BUF_U32S * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let obs_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-obs"),
                    contents: bytemuck::cast_slice(&obs_arr),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            let sprite_buf = Arc::new(self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("m3d-sprites"),
                    contents: bytemuck::cast_slice(&sprite_init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                },
            ));
            let uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m3d-uni"),
                size: std::mem::size_of::<Matter3DUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mk_bg =
                |pi: &wgpu::Buffer, po: &wgpu::Buffer, vi: &wgpu::Buffer, vo: &wgpu::Buffer| {
                    self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("m3d-bg"),
                        layout: &self.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: uni_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: pi.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: po.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: vi.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: vo.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: species_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: obs_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: sprite_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: grid_buf.as_entire_binding(),
                            },
                        ],
                    })
                };
            let bg_a_to_b = mk_bg(&pos_a, &pos_b, &vel_a, &vel_b);
            let bg_b_to_a = mk_bg(&pos_b, &pos_a, &vel_b, &vel_a);

            let rb_bytes = (count as u64) * 16;
            let rb_pos = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m3d-rb-pos"),
                size: rb_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            let rb_vel = Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m3d-rb-vel"),
                size: rb_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));

            guard.insert(
                key.clone(),
                Matter3DWorldGpu {
                    world_id: NEXT_MATTER3D_WORLD_ID.fetch_add(1, Ordering::Relaxed),
                    count,
                    n_species: n_sp,
                    bounds,
                    bounds_z,
                    reset_token,
                    grav_const_seed: has_g,
                    step_seq: 1,
                    pos_a,
                    pos_b,
                    vel_a,
                    vel_b,
                    species_buf,
                    _grid_buf: grid_buf,
                    obs_buf,
                    uni_buf,
                    sprite_buf,
                    bg_a_to_b,
                    bg_b_to_a,
                    ping: false,
                    rb_pos,
                    rb_vel,
                    rb_in_flight: Arc::new(AtomicBool::new(false)),
                    rb_latest: Arc::new(Mutex::new(None)),
                },
            );
        }

        let w = guard.get_mut(&key)?;
        self.queue
            .write_buffer(&w.obs_buf, 0, bytemuck::cast_slice(&obs_arr));
        if sp_vec.len() * std::mem::size_of::<GpuSpecies3D>() <= w.species_buf.size() as usize {
            self.queue
                .write_buffer(&w.species_buf, 0, bytemuck::cast_slice(&sp_vec));
        }

        let (substeps, sub_dt_f64, _) = crate::sim_matter_law::substeps_and_dt(dt_sec, 1.0);
        if substeps > 0 {
            let sub_dt = sub_dt_f64 as f32;
            let alpha = crate::sim_matter_law::thermostat_alpha(ensemble, sub_dt_f64) as f32;
            let wall_rest = crate::sim_matter_law::wall_restitution(restitution) as f32;
            let max_sig = sp_list.iter().fold(0.06_f64, |a, s| a.max(s.sigma));
            let soft = crate::sim_matter_law::long_range_softening(max_sig) as f32;
            let rc_max = (2.55 * max_sig).max(0.08);
            let span_x = (bounds[1] - bounds[0]).abs().max(0.5);
            let span_y = (bounds[3] - bounds[2]).abs().max(0.5);
            let span_z = (bounds_z[1] - bounds_z[0]).abs().max(0.5);
            let gx = ((span_x / rc_max).floor() as u32).clamp(4, 32);
            let gy = ((span_y / rc_max).floor() as u32).clamp(4, 32);
            let gz = ((span_z / rc_max).floor() as u32).clamp(4, 16);
            let n_cells = gx * gy * gz;
            let n_blocks = n_cells.div_ceil(256).clamp(1, 64);
            let mut eps_packed = [[0.0_f32; 4]; 16];
            for (idx, &v) in gpu_eps.iter().take(64).enumerate() {
                eps_packed[idx >> 2][idx & 3] = v;
            }
            let uni = Matter3DUniforms {
                dims: [
                    count,
                    sp_vec.len() as u32,
                    obs_cnt,
                    (w.step_seq & 0xFFFF) as u32,
                ],
                grid_dims: [gx, gy, gz, n_blocks],
                bmin_dt: [
                    bounds[0].min(bounds[1]) as f32,
                    bounds[2].min(bounds[3]) as f32,
                    bounds_z[0].min(bounds_z[1]) as f32,
                    sub_dt,
                ],
                bmax_temp: [
                    bounds[0].max(bounds[1]) as f32,
                    bounds[2].max(bounds[3]) as f32,
                    bounds_z[0].max(bounds_z[1]) as f32,
                    temperature.max(crate::sim_matter_law::MIN_TEMPERATURE) as f32,
                ],
                grav_alpha: [
                    gravity[0] as f32,
                    gravity[1] as f32,
                    gravity[2] as f32,
                    alpha,
                ],
                phys: [
                    grav_const as f32,
                    coulomb_const as f32,
                    wall_rest,
                    soft * soft,
                ],
                display_scale: [1.0, 1.0, 1.0, 1.0],
                cell_size: [
                    (span_x / f64::from(gx)) as f32,
                    (span_y / f64::from(gy)) as f32,
                    (span_z / f64::from(gz)) as f32,
                    0.0,
                ],
                eps_mat: eps_packed,
            };
            self.queue
                .write_buffer(&w.uni_buf, 0, bytemuck::bytes_of(&uni));

            let wg = count.div_ceil(256);
            let do_long = grav_const > 0.0 || coulomb_const > 0.0;
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("matter3d-step"),
                });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("matter3d-pass"),
                    timestamp_writes: None,
                });
                for _ in 0..substeps {
                    let bg = if !w.ping { &w.bg_a_to_b } else { &w.bg_b_to_a };
                    cp.set_bind_group(0, bg, &[]);
                    if !do_long {
                        cp.set_pipeline(&self.clear_grid_pipe);
                        cp.dispatch_workgroups(n_blocks, 1, 1);
                        cp.set_pipeline(&self.count_cells_pipe);
                        cp.dispatch_workgroups(wg, 1, 1);
                        cp.set_pipeline(&self.prefix_blocks_pipe);
                        cp.dispatch_workgroups(n_blocks, 1, 1);
                        cp.set_pipeline(&self.prefix_top_pipe);
                        cp.dispatch_workgroups(1, 1, 1);
                        cp.set_pipeline(&self.add_offsets_pipe);
                        cp.dispatch_workgroups(n_blocks, 1, 1);
                        cp.set_pipeline(&self.scatter_pipe);
                        cp.dispatch_workgroups(wg, 1, 1);
                    }
                    cp.set_pipeline(&self.pipeline);
                    cp.dispatch_workgroups(wg, 1, 1);
                    w.ping = !w.ping;
                }
            }
            // 每 2 帧异步触发一次非阻塞遥测回读，供 `.measure(...)` 零停顿读取
            let do_rb = (w.step_seq % 2 == 0) && !w.rb_in_flight.load(Ordering::Acquire);
            if do_rb {
                w.rb_in_flight.store(true, Ordering::Release);
                let bytes = (count as u64) * 16;
                let pos_src = if !w.ping { &w.pos_a } else { &w.pos_b };
                let vel_src = if !w.ping { &w.vel_a } else { &w.vel_b };
                enc.copy_buffer_to_buffer(pos_src, 0, &w.rb_pos, 0, bytes);
                enc.copy_buffer_to_buffer(vel_src, 0, &w.rb_vel, 0, bytes);
            }
            self.queue.submit(Some(enc.finish()));
            if do_rb {
                let rb_pos = Arc::clone(&w.rb_pos);
                let rb_vel = Arc::clone(&w.rb_vel);
                let rb_pos_cb = Arc::clone(&rb_pos);
                let rb_vel_cb = Arc::clone(&rb_vel);
                let infl = Arc::clone(&w.rb_in_flight);
                let latest = Arc::clone(&w.rb_latest);
                let sp_masses: Vec<f64> = sp_list.iter().map(|s| s.mass.max(0.05)).collect();
                let vol = ((bounds[1] - bounds[0]).abs()
                    * (bounds[3] - bounds[2]).abs()
                    * (bounds_z[1] - bounds_z[0]).abs())
                .max(1e-3);
                let done_pos = Arc::new(AtomicBool::new(false));
                let done_pos_v = Arc::clone(&done_pos);
                let rb_vel_for_pos = Arc::clone(&rb_vel);
                let infl_p = Arc::clone(&infl);
                rb_pos.slice(..).map_async(wgpu::MapMode::Read, move |rp| {
                    if rp.is_ok() {
                        done_pos.store(true, Ordering::Release);
                    } else {
                        infl_p.store(false, Ordering::Release);
                    }
                    let _ = rb_vel_for_pos;
                });
                rb_vel.slice(..).map_async(wgpu::MapMode::Read, move |rv| {
                    if rv.is_ok() && done_pos_v.load(Ordering::Acquire) {
                        let mp = rb_pos_cb.slice(..).get_mapped_range();
                        let mv = rb_vel_cb.slice(..).get_mapped_range();
                        let p4: &[[f32; 4]] = bytemuck::cast_slice(&mp);
                        let v4: &[[f32; 4]] = bytemuck::cast_slice(&mv);
                        let n = v4.len().max(1) as f64;
                        let mut ke = 0.0_f64;
                        let mut spd_sum = 0.0_f64;
                        for (p, v) in p4.iter().zip(v4.iter()) {
                            let si = p[3].max(0.0).round() as usize;
                            let m = sp_masses.get(si).copied().unwrap_or(1.0);
                            let v2 = f64::from(v[0]) * f64::from(v[0])
                                + f64::from(v[1]) * f64::from(v[1])
                                + f64::from(v[2]) * f64::from(v[2]);
                            ke += 0.5 * m * v2;
                            spd_sum += v2.sqrt();
                        }
                        let t_meas = (2.0 * ke) / (3.0 * n);
                        let p_3d = (2.0 * ke) / (3.0 * vol);
                        if let Ok(mut g) = latest.lock() {
                            *g = Some((p_3d, t_meas, spd_sum / n, ke));
                        }
                        drop(mp);
                        drop(mv);
                        rb_pos_cb.unmap();
                        rb_vel_cb.unmap();
                    } else {
                        if done_pos_v.load(Ordering::Acquire) {
                            rb_pos_cb.unmap();
                        }
                        if rv.is_ok() {
                            rb_vel_cb.unmap();
                        }
                    }
                    infl.store(false, Ordering::Release);
                });
                let _ = self.device.poll(wgpu::PollType::Poll);
            }
            w.step_seq = w.step_seq.wrapping_add(1);
        }

        let hash = w.step_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ w.world_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (count as u64);
        Some((Arc::clone(&w.sprite_buf), count, w.world_id, hash))
    }

    pub(crate) fn get_sprites(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(Arc<wgpu::Buffer>, u32, u64, u64)> {
        let guard = self.worlds.lock().ok()?;
        let w = guard.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        let hash = w.step_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ w.world_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (w.count as u64);
        Some((Arc::clone(&w.sprite_buf), w.count, w.world_id, hash))
    }

    pub(crate) fn clear_owner(&self, owner_id: u64) {
        if let Ok(mut guard) = self.worlds.lock() {
            guard.retain(|(oid, _, _), _| *oid != owner_id);
        }
    }

    pub(crate) fn reset_view(&self, owner_id: u64, view_id: &str) {
        if let Ok(mut guard) = self.worlds.lock() {
            guard.retain(|(oid, vid, _), _| !(*oid == owner_id && vid == view_id));
        }
    }

    /// 非阻塞轮询最近一次 3D GPU 异步回读的实测遥测 `(p_3d, t_meas, mean_speed, total_ke)`。
    pub(crate) fn sample_telemetry_async(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(f64, f64, f64, f64)> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let guard = self.worlds.lock().ok()?;
        let w = guard.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        *w.rb_latest.lock().ok()?
    }

    /// 同步回读（供单元测试与首帧兜底使用）。
    pub(crate) fn readback_state_sync(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> {
        let guard = self.worlds.lock().ok()?;
        let w = guard.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        let n = w.count as usize;
        let bytes = (n * 16) as u64;
        let pos_src = if !w.ping { &w.pos_a } else { &w.pos_b };
        let vel_src = if !w.ping { &w.vel_a } else { &w.vel_b };
        let st_pos = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("m3d-test-st-pos"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_vel = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("m3d-test-st-vel"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("m3d-test-readback"),
            });
        enc.copy_buffer_to_buffer(pos_src, 0, &st_pos, 0, bytes);
        enc.copy_buffer_to_buffer(vel_src, 0, &st_vel, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        drop(guard);

        let (tx1, rx1) = std::sync::mpsc::channel();
        st_pos.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        let (tx2, rx2) = std::sync::mpsc::channel();
        st_vel.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx1.recv().ok()?.ok()?;
        rx2.recv().ok()?.ok()?;

        let mp = st_pos.slice(..).get_mapped_range();
        let mv = st_vel.slice(..).get_mapped_range();
        let p4: &[[f32; 4]] = bytemuck::cast_slice(&mp);
        let v4: &[[f32; 4]] = bytemuck::cast_slice(&mv);
        let pos: Vec<[f32; 3]> = p4.iter().map(|q| [q[0], q[1], q[2]]).collect();
        let sp: Vec<u32> = p4.iter().map(|q| q[3].max(0.0).round() as u32).collect();
        let vel: Vec<[f32; 3]> = v4.iter().map(|q| [q[0], q[1], q[2]]).collect();
        drop(mp);
        drop(mv);
        st_pos.unmap();
        st_vel.unmap();
        Some((pos, vel, sp))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn matter3d_gpu_steps_5000_particles_zero_copy_cleanly() {
        let Some(gpu) = matter3d_gpu() else {
            return;
        };
        let sp = vec![SimMatterSpecies {
            name: "star".to_owned(),
            sigma: 0.06,
            eps: 0.05,
            mass: 1.0,
            charge: 0.0,
            color: tutorlang::SceneColor::rgba(0.4, 0.75, 1.0, 1.0),
        }];
        let obs = vec![SimObstacleSpec::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.45,
        }];
        let res = gpu.step_world(
            8881,
            "v3",
            "gal",
            [-4.0, 4.0, -4.0, 4.0],
            [-2.5, 2.5],
            5000,
            0.15,
            [0.0, 0.0, 0.0],
            1.2,
            0.0,
            1.0,
            crate::sim_matter_law::EnsembleMode::default_for(1.2),
            &sp,
            &[0.05],
            &obs,
            &[4.5],
            0,
            0.016,
        );
        assert!(res.is_some());
        let (_, cnt, wid1, _) = res.unwrap();
        assert_eq!(cnt, 5000);
        gpu.reset_view(8881, "v3");
        let res2 = gpu.step_world(
            8881,
            "v3",
            "gal",
            [-4.0, 4.0, -4.0, 4.0],
            [-2.5, 2.5],
            5000,
            0.15,
            [0.0, 0.0, 0.0],
            1.2,
            0.0,
            1.0,
            crate::sim_matter_law::EnsembleMode::default_for(1.2),
            &sp,
            &[0.05],
            &obs,
            &[4.5],
            0,
            0.016,
        );
        let (_, _, wid2, _) = res2.expect("world should recreate after reset_view");
        assert_ne!(
            wid1, wid2,
            "world_id must advance monotonically to prevent BindGroup ABA"
        );
        gpu.clear_owner(8881);
    }

    #[test]
    fn batch2b_3d_gpu_substep_timing_has_no_2ms_floor_bug() {
        let (sub1, dt1, tot1) = crate::sim_matter_law::substeps_and_dt(0.001, 1.0);
        assert_eq!(sub1, 1);
        assert!((dt1 - 0.001).abs() < 1e-9);
        assert!((tot1 - 0.001).abs() < 1e-9);

        let (sub60, dt60, _) = crate::sim_matter_law::substeps_and_dt(1.0 / 60.0, 1.0);
        let (sub120, dt120, _) = crate::sim_matter_law::substeps_and_dt(1.0 / 120.0, 1.0);
        assert_eq!(sub60, 6);
        assert_eq!(sub120, 3);
        assert!((dt60 - dt120).abs() < 1e-9);
    }

    #[test]
    fn batch2b_3d_gpu_two_species_eps_cross_phase_separation_vs_mixing() {
        let Some(gpu) = matter3d_gpu() else {
            return;
        };
        let bounds = [-1.4, 1.4, -1.4, 1.4];
        let bounds_z = [-1.4, 1.4];
        let sp = vec![
            SimMatterSpecies {
                name: "Oil".to_owned(),
                sigma: 0.28,
                eps: 1.6,
                mass: 1.0,
                charge: 0.0,
                color: tutorlang::SceneColor::rgba(0.95, 0.65, 0.15, 1.0),
            },
            SimMatterSpecies {
                name: "Water".to_owned(),
                sigma: 0.28,
                eps: 1.6,
                mass: 1.0,
                charge: 0.0,
                color: tutorlang::SceneColor::rgba(0.20, 0.55, 0.95, 1.0),
            },
        ];

        // Case A: eps_cross = 0.1（强同种吸引、弱异种吸引）-> 自发相分离
        let eps_sep = [1.8, 0.1, 0.1, 1.8];
        for _ in 0..320 {
            let res = gpu.step_world(
                8882,
                "v3",
                "sep",
                bounds,
                bounds_z,
                512,
                0.55,
                [0.0, 0.0, 0.0],
                0.0,
                0.0,
                1.0,
                crate::sim_matter_law::EnsembleMode::Nvt,
                &sp,
                &eps_sep,
                &[],
                &[],
                13,
                1.0 / 60.0,
            );
            assert!(res.is_some());
        }
        let (pos_sep, _, sp_sep) = gpu
            .readback_state_sync(8882, "v3", "sep")
            .expect("3D GPU sep readback");
        let frac_sep = crate::sim_matter_law::same_species_neighbor_fraction_3d(
            &pos_sep,
            &sp_sep,
            0.28 * 1.65,
        );

        // Case B: eps_cross = 2.0（强异种吸引）-> 均匀/互配混合
        let eps_mix = [0.6, 2.0, 2.0, 0.6];
        for _ in 0..320 {
            let res = gpu.step_world(
                8882,
                "v3",
                "mix",
                bounds,
                bounds_z,
                512,
                0.55,
                [0.0, 0.0, 0.0],
                0.0,
                0.0,
                1.0,
                crate::sim_matter_law::EnsembleMode::Nvt,
                &sp,
                &eps_mix,
                &[],
                &[],
                13,
                1.0 / 60.0,
            );
            assert!(res.is_some());
        }
        let (pos_mix, _, sp_mix) = gpu
            .readback_state_sync(8882, "v3", "mix")
            .expect("3D GPU mix readback");
        let frac_mix = crate::sim_matter_law::same_species_neighbor_fraction_3d(
            &pos_mix,
            &sp_mix,
            0.28 * 1.65,
        );
        gpu.clear_owner(8882);

        assert!(
            frac_sep > 0.60,
            "eps_cross=0.1 must phase separate (same-species fraction > 0.60), got {frac_sep:.4}"
        );
        assert!(
            frac_mix < 0.48,
            "eps_cross=2.0 must mix (same-species fraction < 0.48), got {frac_mix:.4}"
        );
        assert!(
            frac_sep - frac_mix > 0.18,
            "expected clear separation vs mixing contrast, got sep={frac_sep:.4}, mix={frac_mix:.4}"
        );
    }
}
