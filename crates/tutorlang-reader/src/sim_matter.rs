use std::collections::{HashMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
static NEXT_MATTER_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(not(target_arch = "wasm32"))]
use bytemuck::{Pod, Zeroable};
use nsh_core::element::Painter;
use nsh_core::prelude::*;
use tutorlang::{SceneColor, SimMatterFill, SimMatterMembrane, SimMatterSpecies, SimObstacleSpec};

/// 供 `MatterSimState` 与 `MatterGpuEngine` 消费的轻量耦合刚体快照（由 `BodyStateWorld` 每帧实时导出）。
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct MatterCoupledBody {
    pub center: [f64; 3],
    pub obstacles: Vec<SimObstacleSpec>,
    pub mass: f64,
}

use crate::color::rgba_hex;
#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::gpu_surface::ring::IosurfaceRing;
use crate::scene_2d::MathViewport;

const MAX_MATTER_PARTICLES: usize = 8192;
const MAX_GRID_CELLS: usize = 4096; // 64 x 64 = 16 * 256 (2-level Blelloch scan)
const SCAN_WG: usize = 256;

pub(crate) fn default_species_list(species: &[SimMatterSpecies]) -> Vec<SimMatterSpecies> {
    if !species.is_empty() {
        return species.to_vec();
    }
    vec![SimMatterSpecies {
        name: "A".to_owned(),
        sigma: 0.14,
        eps: 1.0,
        mass: 1.0,
        charge: 0.0,
        color: SceneColor::rgba(0.22, 0.56, 0.94, 1.0),
    }]
}

pub(crate) fn default_eps_mat(species: &[SimMatterSpecies], eps_mat: &[f64]) -> Vec<f64> {
    let s = species.len().max(1);
    if eps_mat.len() == s * s {
        return eps_mat.to_vec();
    }
    let mut out = vec![0.0; s * s];
    for i in 0..s {
        for j in 0..s {
            out[i * s + j] = (species[i].eps.max(0.0) * species[j].eps.max(0.0)).sqrt();
        }
    }
    out
}

fn point_in_poly_2d(px: f64, py: f64, pts: &[[f64; 2]]) -> bool {
    if pts.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = pts.len() - 1;
    for i in 0..pts.len() {
        let (xi, yi) = (pts[i][0], pts[i][1]);
        let (xj, yj) = (pts[j][0], pts[j][1]);
        let intersect =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-18) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn dist_to_segment_sq(px: f64, py: f64, a: [f64; 2], b: [f64; 2]) -> (f64, f64, f64) {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    let t = if len2 <= 1e-18 {
        0.0
    } else {
        (((px - a[0]) * abx + (py - a[1]) * aby) / len2).clamp(0.0, 1.0)
    };
    let cx = a[0] + abx * t;
    let cy = a[1] + aby * t;
    let dx = px - cx;
    let dy = py - cy;
    (dx * dx + dy * dy, cx, cy)
}

fn point_in_obstacle(wx: f64, wy: f64, obs: &SimObstacleSpec) -> bool {
    match obs {
        SimObstacleSpec::Circle { center, radius } => {
            let dx = wx - center[0];
            let dy = wy - center[1];
            dx * dx + dy * dy <= radius * radius
        }
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => {
            let dx = wx - center[0];
            let dy = wy - center[1];
            let (sr, cr) = rot.sin_cos();
            let lx = dx * cr + dy * sr;
            let ly = -dx * sr + dy * cr;
            lx.abs() <= width * 0.5 && ly.abs() <= height * 0.5
        }
        SimObstacleSpec::Polygon { points } => point_in_poly_2d(wx, wy, points),
        SimObstacleSpec::Segment { a, b, thickness } => {
            let (d2, _, _) = dist_to_segment_sq(wx, wy, *a, *b);
            let hr = thickness * 0.5;
            d2 <= hr * hr
        }
        SimObstacleSpec::Sphere { center, radius } => {
            let dx = wx - center[0];
            let dy = wy - center[1];
            dx * dx + dy * dy <= radius * radius
        }
        SimObstacleSpec::Box3D { center, size } => {
            (wx - center[0]).abs() <= size[0] * 0.5 && (wy - center[1]).abs() <= size[1] * 0.5
        }
        SimObstacleSpec::Cylinder {
            base1,
            base2,
            radius,
        } => {
            let dx = wx - 0.5 * (base1[0] + base2[0]);
            let dy = wy - 0.5 * (base1[1] + base2[1]);
            dx * dx + dy * dy <= radius * radius
        }
        SimObstacleSpec::Plane { .. } => false,
    }
}

fn obstacle_aabb(obs: &SimObstacleSpec) -> [f64; 4] {
    match obs {
        SimObstacleSpec::Circle { center, radius } => [
            center[0] - radius,
            center[0] + radius,
            center[1] - radius,
            center[1] + radius,
        ],
        SimObstacleSpec::Rect {
            center,
            width,
            height,
            rot,
        } => {
            let (sr, cr) = rot.sin_cos();
            let hx = 0.5 * (width.abs() * cr.abs() + height.abs() * sr.abs());
            let hy = 0.5 * (width.abs() * sr.abs() + height.abs() * cr.abs());
            [
                center[0] - hx,
                center[0] + hx,
                center[1] - hy,
                center[1] + hy,
            ]
        }
        SimObstacleSpec::Polygon { points } if !points.is_empty() => {
            let mut x0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y0 = f64::INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            for p in points {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                y0 = y0.min(p[1]);
                y1 = y1.max(p[1]);
            }
            [x0, x1, y0, y1]
        }
        SimObstacleSpec::Segment { a, b, thickness } => {
            let hr = thickness * 0.5;
            [
                a[0].min(b[0]) - hr,
                a[0].max(b[0]) + hr,
                a[1].min(b[1]) - hr,
                a[1].max(b[1]) + hr,
            ]
        }
        SimObstacleSpec::Sphere { center, radius } => [
            center[0] - radius,
            center[0] + radius,
            center[1] - radius,
            center[1] + radius,
        ],
        SimObstacleSpec::Box3D { center, size } => [
            center[0] - size[0] * 0.5,
            center[0] + size[0] * 0.5,
            center[1] - size[1] * 0.5,
            center[1] + size[1] * 0.5,
        ],
        SimObstacleSpec::Cylinder {
            base1,
            base2,
            radius,
        } => [
            base1[0].min(base2[0]) - radius,
            base1[0].max(base2[0]) + radius,
            base1[1].min(base2[1]) - radius,
            base1[1].max(base2[1]) + radius,
        ],
        _ => [-1.0, 1.0, -1.0, 1.0],
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn next_gauss_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = std::f64::consts::TAU * u2;
        (r * th.cos(), r * th.sin())
    }
}

/// 统一初始分子排布生成器（CPU 与 GPU 共用同一初态，支持 crystal/liquid/gas 区域填充，零阈值分叉）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_initial_matter_soa(
    bounds: [f64; 4],
    _grav_const: f64,
    _coulomb_const: f64,
    count: u32,
    temperature: f64,
    species: &[SimMatterSpecies],
    obstacles: &[SimObstacleSpec],
    fills: &[SimMatterFill],
    membranes: &[SimMatterMembrane],
    reset_token: i64,
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>, Vec<u32>) {
    let sp_list = default_species_list(species);
    let max_n = count.clamp(1, MAX_MATTER_PARTICLES as u32) as usize;
    let mut pos = Vec::with_capacity(max_n);
    let mut vel = Vec::with_capacity(max_n);
    let mut sp_id = Vec::with_capacity(max_n);
    let mut rng = XorShift64::new(
        (max_n as u64)
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            .wrapping_add(reset_token as u64),
    );
    let temp = temperature.max(0.02);

    let blocked = |x: f64, y: f64, sp: usize| -> bool {
        if obstacles.iter().any(|o| point_in_obstacle(x, y, o)) {
            return true;
        }
        membranes.iter().any(|m| {
            !m.allow_species.contains(&(sp as u32)) && point_in_obstacle(x, y, &m.obstacle)
        })
    };

    if !fills.is_empty() {
        let per_fill = (max_n / fills.len()).max(1);
        for (fi, fill) in fills.iter().enumerate() {
            let quota = if fi + 1 == fills.len() {
                max_n.saturating_sub(pos.len())
            } else {
                per_fill.min(max_n.saturating_sub(pos.len()))
            };
            if quota == 0 {
                break;
            }
            let sp_idx = (fill.species_idx as usize).min(sp_list.len() - 1);
            let sp = &sp_list[sp_idx];
            let aabb = obstacle_aabb(&fill.obstacle);
            let fx0 = aabb[0].max(bounds[0] + sp.sigma * 0.5);
            let fx1 = aabb[1].min(bounds[1] - sp.sigma * 0.5);
            let fy0 = aabb[2].max(bounds[2] + sp.sigma * 0.5);
            let fy1 = aabb[3].min(bounds[3] - sp.sigma * 0.5);
            if fx1 <= fx0 || fy1 <= fy0 {
                continue;
            }
            let mass = sp.mass.max(0.05);
            let v_th = (temp / mass).sqrt();
            match fill.phase.as_str() {
                "crystal" | "solid" => {
                    // 对齐 Mie(8,4) 平衡间距 2^(1/4) * sigma ≈ 1.189 * sigma，消除初态压缩冲击波
                    let spacing = (sp.sigma * 1.18).max(0.03);
                    let row_h = spacing * 0.8660254;
                    let mut placed = 0usize;
                    let mut row = 0usize;
                    let mut y = fy0 + spacing * 0.5;
                    while y <= fy1 - spacing * 0.3 && placed < quota {
                        let x_off = if row % 2 == 1 { spacing * 0.5 } else { 0.0 };
                        let mut x = fx0 + spacing * 0.5 + x_off;
                        while x <= fx1 - spacing * 0.3 && placed < quota {
                            if point_in_obstacle(x, y, &fill.obstacle) && !blocked(x, y, sp_idx) {
                                let (gx, gy) = rng.next_gauss_pair();
                                pos.push([x as f32, y as f32]);
                                vel.push([(gx * v_th * 0.25) as f32, (gy * v_th * 0.25) as f32]);
                                sp_id.push(sp_idx as u32);
                                placed += 1;
                            }
                            x += spacing;
                        }
                        y += row_h;
                        row += 1;
                    }
                }
                "liquid" => {
                    let area = ((fx1 - fx0) * (fy1 - fy0)).max(1e-4);
                    let spacing = ((area / quota as f64).sqrt()).max(sp.sigma * 1.12);
                    let mut placed = 0usize;
                    let mut y = fy0 + spacing * 0.5;
                    while y <= fy1 && placed < quota {
                        let mut x = fx0 + spacing * 0.5;
                        while x <= fx1 && placed < quota {
                            let jx = x + (rng.next_f64() - 0.5) * spacing * 0.25;
                            let jy = y + (rng.next_f64() - 0.5) * spacing * 0.25;
                            if point_in_obstacle(jx, jy, &fill.obstacle) && !blocked(jx, jy, sp_idx)
                            {
                                let (gx, gy) = rng.next_gauss_pair();
                                pos.push([jx as f32, jy as f32]);
                                vel.push([(gx * v_th * 0.85) as f32, (gy * v_th * 0.85) as f32]);
                                sp_id.push(sp_idx as u32);
                                placed += 1;
                            }
                            x += spacing;
                        }
                        y += spacing;
                    }
                }
                _ => {
                    // gas
                    let mut placed = 0usize;
                    let mut attempts = 0usize;
                    while placed < quota && attempts < quota * 24 {
                        attempts += 1;
                        let x = fx0 + rng.next_f64() * (fx1 - fx0);
                        let y = fy0 + rng.next_f64() * (fy1 - fy0);
                        if point_in_obstacle(x, y, &fill.obstacle) && !blocked(x, y, sp_idx) {
                            let (gx, gy) = rng.next_gauss_pair();
                            pos.push([x as f32, y as f32]);
                            vel.push([(gx * v_th) as f32, (gy * v_th) as f32]);
                            sp_id.push(sp_idx as u32);
                            placed += 1;
                        }
                    }
                }
            }
        }
    } else {
        // 默认均匀分布 + 精确 2D 麦克斯韦-玻尔兹曼均分定标 (<0.5*m*v^2> == T)；凝聚/晶格初态统一通过显式 fills 指定
        let [bx0, bx1, by0, by1] = bounds;
        for i in 0..max_n {
            let si = i % sp_list.len();
            let sp = &sp_list[si];
            let pad = sp.sigma * 0.6;
            let mut px = 0.5 * (bx0 + bx1);
            let mut py = 0.5 * (by0 + by1);
            for _ in 0..40 {
                let cx = (bx0 + pad) + rng.next_f64() * (bx1 - bx0 - 2.0 * pad).max(0.05);
                let cy = (by0 + pad) + rng.next_f64() * (by1 - by0 - 2.0 * pad).max(0.05);
                if !blocked(cx, cy, si) {
                    px = cx;
                    py = cy;
                    break;
                }
            }
            let mass = sp.mass.max(0.05);
            let v_th = (temp / mass).sqrt();
            let (gx, gy) = rng.next_gauss_pair();
            pos.push([px as f32, py as f32]);
            vel.push([(gx * v_th) as f32, (gy * v_th) as f32]);
            sp_id.push(si as u32);
        }
        // 移除质心漂移并精确缩放动能至 2D 均分定理 <0.5*m*v^2> = T（确保理想气体 PV/(NkT) 初值零偏差）
        if !pos.is_empty() {
            let mut tot_m = 0.0;
            let mut px_sum = 0.0;
            let mut py_sum = 0.0;
            for i in 0..pos.len() {
                let m = sp_list[sp_id[i] as usize].mass.max(0.05);
                tot_m += m;
                px_sum += m * vel[i][0] as f64;
                py_sum += m * vel[i][1] as f64;
            }
            let vcm_x = px_sum / tot_m;
            let vcm_y = py_sum / tot_m;
            let mut ke_sum = 0.0;
            for i in 0..pos.len() {
                let m = sp_list[sp_id[i] as usize].mass.max(0.05);
                let vx = vel[i][0] as f64 - vcm_x;
                let vy = vel[i][1] as f64 - vcm_y;
                vel[i] = [vx as f32, vy as f32];
                ke_sum += 0.5 * m * (vx * vx + vy * vy);
            }
            let mean_ke = ke_sum / pos.len() as f64;
            if mean_ke > 1e-9 {
                let scale = (temp / mean_ke).sqrt() as f32;
                for v in &mut vel {
                    v[0] *= scale;
                    v[1] *= scale;
                }
            }
        }
    }

    (pos, vel, sp_id)
}

#[allow(dead_code)]
fn point_in_obstacle_3d(wx: f64, wy: f64, wz: f64, obs: &SimObstacleSpec) -> bool {
    match obs {
        SimObstacleSpec::Sphere { center, radius } => {
            (wx - center[0]).powi(2) + (wy - center[1]).powi(2) + (wz - center[2]).powi(2)
                <= radius * radius
        }
        SimObstacleSpec::Box3D { center, size } => {
            (wx - center[0]).abs() <= size[0] * 0.5
                && (wy - center[1]).abs() <= size[1] * 0.5
                && (wz - center[2]).abs() <= size[2] * 0.5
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
            let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if ab2 <= 1e-12 {
                return false;
            }
            let t =
                ((wx - base1[0]) * ab[0] + (wy - base1[1]) * ab[1] + (wz - base1[2]) * ab[2]) / ab2;
            if !(0.0..=1.0).contains(&t) {
                return false;
            }
            let cx = base1[0] + ab[0] * t;
            let cy = base1[1] + ab[1] * t;
            let cz = base1[2] + ab[2] * t;
            (wx - cx).powi(2) + (wy - cy).powi(2) + (wz - cz).powi(2) <= radius * radius
        }
        SimObstacleSpec::Plane {
            origin,
            normal,
            thickness,
        } => {
            let d = (wx - origin[0]) * normal[0]
                + (wy - origin[1]) * normal[1]
                + (wz - origin[2]) * normal[2];
            d.abs() <= thickness * 0.5
        }
        _ => point_in_obstacle(wx, wy, obs),
    }
}

#[allow(dead_code)]
fn obstacle_aabb_3d(obs: &SimObstacleSpec, default_z: [f64; 2]) -> [[f64; 2]; 3] {
    match obs {
        SimObstacleSpec::Sphere { center, radius } => [
            [center[0] - radius, center[0] + radius],
            [center[1] - radius, center[1] + radius],
            [center[2] - radius, center[2] + radius],
        ],
        SimObstacleSpec::Box3D { center, size } => [
            [center[0] - size[0] * 0.5, center[0] + size[0] * 0.5],
            [center[1] - size[1] * 0.5, center[1] + size[1] * 0.5],
            [center[2] - size[2] * 0.5, center[2] + size[2] * 0.5],
        ],
        SimObstacleSpec::Cylinder {
            base1,
            base2,
            radius,
        } => [
            [
                base1[0].min(base2[0]) - radius,
                base1[0].max(base2[0]) + radius,
            ],
            [
                base1[1].min(base2[1]) - radius,
                base1[1].max(base2[1]) + radius,
            ],
            [
                base1[2].min(base2[2]) - radius,
                base1[2].max(base2[2]) + radius,
            ],
        ],
        _ => {
            let a = obstacle_aabb(obs);
            [[a[0], a[1]], [a[2], a[3]], default_z]
        }
    }
}

/// 统一 3D 初始分子排布生成器（2D `bounds_z=None` 自动退化为 `z=0` 精确特化）。
#[allow(dead_code, clippy::too_many_arguments)]
fn build_initial_matter_soa_3d(
    bounds: [f64; 4],
    bounds_z: [f64; 2],
    _grav_const: f64,
    _coulomb_const: f64,
    count: u32,
    temperature: f64,
    species: &[SimMatterSpecies],
    obstacles: &[SimObstacleSpec],
    fills: &[SimMatterFill],
    membranes: &[SimMatterMembrane],
    reset_token: i64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<usize>) {
    let sp_list = default_species_list(species);
    let max_n = count.clamp(1, 2048) as usize;
    let mut pos = Vec::with_capacity(max_n);
    let mut vel = Vec::with_capacity(max_n);
    let mut sp_id = Vec::with_capacity(max_n);
    let mut rng = XorShift64::new(
        (max_n as u64)
            .wrapping_mul(0x517C_C1B7_2722_0A95)
            .wrapping_add(reset_token as u64)
            ^ 0x3D3D_3D3D,
    );
    let temp = temperature.max(0.02);

    let blocked = |x: f64, y: f64, z: f64, sp: usize| -> bool {
        if obstacles.iter().any(|o| point_in_obstacle_3d(x, y, z, o)) {
            return true;
        }
        membranes.iter().any(|m| {
            !m.allow_species.contains(&(sp as u32)) && point_in_obstacle_3d(x, y, z, &m.obstacle)
        })
    };

    if !fills.is_empty() {
        let per_fill = (max_n / fills.len()).max(1);
        for (fi, fill) in fills.iter().enumerate() {
            let quota = if fi + 1 == fills.len() {
                max_n.saturating_sub(pos.len())
            } else {
                per_fill.min(max_n.saturating_sub(pos.len()))
            };
            if quota == 0 {
                break;
            }
            let sp_idx = (fill.species_idx as usize).min(sp_list.len() - 1);
            let sp = &sp_list[sp_idx];
            let aabb = obstacle_aabb_3d(&fill.obstacle, bounds_z);
            let fx0 = aabb[0][0].max(bounds[0] + sp.sigma * 0.5);
            let fx1 = aabb[0][1].min(bounds[1] - sp.sigma * 0.5);
            let fy0 = aabb[1][0].max(bounds[2] + sp.sigma * 0.5);
            let fy1 = aabb[1][1].min(bounds[3] - sp.sigma * 0.5);
            let fz0 = aabb[2][0].max(bounds_z[0] + sp.sigma * 0.5);
            let fz1 = aabb[2][1].min(bounds_z[1] - sp.sigma * 0.5);
            if fx1 <= fx0 || fy1 <= fy0 || fz1 <= fz0 {
                continue;
            }
            let mass = sp.mass.max(0.05);
            let v_th = (temp / mass).sqrt();
            match fill.phase.as_str() {
                "crystal" | "solid" => {
                    let spacing = (sp.sigma * 1.12).max(0.05);
                    let mut placed = 0usize;
                    let mut iz = 0usize;
                    let mut z = fz0 + spacing * 0.5;
                    while z <= fz1 - spacing * 0.3 && placed < quota {
                        let mut iy = 0usize;
                        let mut y = fy0 + spacing * 0.5;
                        while y <= fy1 - spacing * 0.3 && placed < quota {
                            let mut ix = 0usize;
                            let mut x = fx0 + spacing * 0.5;
                            while x <= fx1 - spacing * 0.3 && placed < quota {
                                if point_in_obstacle_3d(x, y, z, &fill.obstacle)
                                    && !blocked(x, y, z, sp_idx)
                                {
                                    let si = if fills.len() == 1 && sp_list.len() >= 2 {
                                        (ix + iy + iz) % sp_list.len()
                                    } else {
                                        sp_idx
                                    };
                                    let (gx, gy) = rng.next_gauss_pair();
                                    let (gz, _) = rng.next_gauss_pair();
                                    pos.push([x, y, z]);
                                    vel.push([
                                        gx * v_th * 0.25,
                                        gy * v_th * 0.25,
                                        gz * v_th * 0.25,
                                    ]);
                                    sp_id.push(si);
                                    placed += 1;
                                }
                                x += spacing;
                                ix += 1;
                            }
                            y += spacing;
                            iy += 1;
                        }
                        z += spacing;
                        iz += 1;
                    }
                }
                "liquid" => {
                    let vol = ((fx1 - fx0) * (fy1 - fy0) * (fz1 - fz0)).max(1e-4);
                    let spacing = (vol / quota as f64).cbrt().max(sp.sigma * 1.15);
                    let mut placed = 0usize;
                    let mut z = fz0 + spacing * 0.5;
                    while z <= fz1 && placed < quota {
                        let mut y = fy0 + spacing * 0.5;
                        while y <= fy1 && placed < quota {
                            let mut x = fx0 + spacing * 0.5;
                            while x <= fx1 && placed < quota {
                                let jx = x + (rng.next_f64() - 0.5) * spacing * 0.25;
                                let jy = y + (rng.next_f64() - 0.5) * spacing * 0.25;
                                let jz = z + (rng.next_f64() - 0.5) * spacing * 0.25;
                                if point_in_obstacle_3d(jx, jy, jz, &fill.obstacle)
                                    && !blocked(jx, jy, jz, sp_idx)
                                {
                                    let (gx, gy) = rng.next_gauss_pair();
                                    let (gz, _) = rng.next_gauss_pair();
                                    pos.push([jx, jy, jz]);
                                    vel.push([
                                        gx * v_th * 0.85,
                                        gy * v_th * 0.85,
                                        gz * v_th * 0.85,
                                    ]);
                                    sp_id.push(sp_idx);
                                    placed += 1;
                                }
                                x += spacing;
                            }
                            y += spacing;
                        }
                        z += spacing;
                    }
                }
                _ => {
                    let mut placed = 0usize;
                    let mut attempts = 0usize;
                    while placed < quota && attempts < quota * 24 {
                        attempts += 1;
                        let x = fx0 + rng.next_f64() * (fx1 - fx0);
                        let y = fy0 + rng.next_f64() * (fy1 - fy0);
                        let z = fz0 + rng.next_f64() * (fz1 - fz0);
                        if point_in_obstacle_3d(x, y, z, &fill.obstacle)
                            && !blocked(x, y, z, sp_idx)
                        {
                            let (gx, gy) = rng.next_gauss_pair();
                            let (gz, _) = rng.next_gauss_pair();
                            pos.push([x, y, z]);
                            vel.push([gx * v_th, gy * v_th, gz * v_th]);
                            sp_id.push(sp_idx);
                            placed += 1;
                        }
                    }
                }
            }
        }
    } else {
        // 3D 默认均匀分布 + 精确 3D 麦克斯韦-玻尔兹曼均分定标 (<0.5*m*v^2> == 1.5*T)；凝聚/晶格初态统一通过显式 fills 指定
        let [bx0, bx1, by0, by1] = bounds;
        let [bz0, bz1] = bounds_z;
        for i in 0..max_n {
            let si = i % sp_list.len();
            let sp = &sp_list[si];
            let pad = sp.sigma * 0.6;
            let mut px = 0.5 * (bx0 + bx1);
            let mut py = 0.5 * (by0 + by1);
            let mut pz = 0.5 * (bz0 + bz1);
            for _ in 0..40 {
                let cx = (bx0 + pad) + rng.next_f64() * (bx1 - bx0 - 2.0 * pad).max(0.05);
                let cy = (by0 + pad) + rng.next_f64() * (by1 - by0 - 2.0 * pad).max(0.05);
                let cz = (bz0 + pad) + rng.next_f64() * (bz1 - bz0 - 2.0 * pad).max(0.05);
                if !blocked(cx, cy, cz, si) {
                    px = cx;
                    py = cy;
                    pz = cz;
                    break;
                }
            }
            let mass = sp.mass.max(0.05);
            let v_th = (temp / mass).sqrt();
            let (gx, gy) = rng.next_gauss_pair();
            let (gz, _) = rng.next_gauss_pair();
            pos.push([px, py, pz]);
            vel.push([gx * v_th, gy * v_th, gz * v_th]);
            sp_id.push(si);
        }
        if !pos.is_empty() {
            let mut tot_m = 0.0;
            let mut p_sum = [0.0; 3];
            for i in 0..pos.len() {
                let m = sp_list[sp_id[i]].mass.max(0.05);
                tot_m += m;
                p_sum[0] += m * vel[i][0];
                p_sum[1] += m * vel[i][1];
                p_sum[2] += m * vel[i][2];
            }
            let vcm = [p_sum[0] / tot_m, p_sum[1] / tot_m, p_sum[2] / tot_m];
            let mut ke_sum = 0.0;
            for i in 0..pos.len() {
                let m = sp_list[sp_id[i]].mass.max(0.05);
                vel[i][0] -= vcm[0];
                vel[i][1] -= vcm[1];
                vel[i][2] -= vcm[2];
                ke_sum += 0.5 * m * (vel[i][0].powi(2) + vel[i][1].powi(2) + vel[i][2].powi(2));
            }
            let mean_ke = ke_sum / pos.len() as f64;
            if mean_ke > 1e-9 {
                let scale = ((1.5 * temp) / mean_ke).sqrt();
                for v in &mut vel {
                    v[0] *= scale;
                    v[1] *= scale;
                    v[2] *= scale;
                }
            }
        }
    }

    (pos, vel, sp_id)
}

// =============================================================================
// 1. CPU 统一 2D/3D 分子求解器 (`MatterSimState`: 2D `z=0` 特化与真 3D 共用一套物理)
// =============================================================================

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct ImpulseBucket {
    dt: f64,
    impulse: f64,
}

fn central_attractor_mu(obs: &SimObstacleSpec, mass: f64) -> Option<([f64; 3], f64, f64)> {
    if !(mass > 0.0 && mass.is_finite()) {
        return None;
    }
    match obs {
        SimObstacleSpec::Sphere { center, radius } if *radius > 1e-4 => {
            Some((*center, *radius, mass))
        }
        SimObstacleSpec::Circle { center, radius } if *radius > 1e-4 => {
            Some(([center[0], center[1], 0.0], *radius, mass))
        }
        _ => None,
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct MatterSimState {
    pub bounds: [f64; 4],
    pub bounds_z: Option<[f64; 2]>,
    pub grav_const: f64,
    pub coulomb_const: f64,
    pub ensemble: crate::sim_matter_law::EnsembleMode,
    pub restitution: f64,
    /// `force.drift((vx, vy[, vz]))` 目标漂移速度（速度弛豫项 $\gamma(\mathbf{v}_{\text{drift}}-\mathbf{v})$，全零时关闭）。
    pub drift_vel: [f64; 3],
    /// 与 `obstacles` 等长的显式引力质量（来自 `solid(geom, mass=...)`，`0.0` 表示无中心引力）。
    pub obstacle_masses: Vec<f64>,
    pub species: Vec<SimMatterSpecies>,
    pub eps_mat: Vec<f64>,
    pub pos: Vec<[f64; 3]>,
    pub vel: Vec<[f64; 3]>,
    pub sp_id: Vec<usize>,
    /// 自定义每粒子标量属性缓冲（`attrs[a][i]`，供可编程粒子 SSA 规则与 `.measure(...)` 读写）。
    pub attrs: Vec<Vec<f64>>,
    pub last_temperature: f64,
    pub tracked_trail: VecDeque<[f64; 3]>,
    pub trails_history: Vec<VecDeque<[f64; 3]>>,
    pub trail_cap: usize,
    trail_accum: f64,
    rng_state: u64,
    /// 滑动窗口壁面冲量累计（支撑 2D/3D 理想气体 PV/(NkT) 稳定压强读数）
    pressure_buckets: VecDeque<ImpulseBucket>,
    pressure_window_dt: f64,
    pressure_window_imp: f64,
    /// 单调步进序列号（供 3D 渲染层准确检测演化变化，杜绝动态哈希误判静止）
    pub step_seq: u64,
    /// M3 最近一帧各受控刚体收到的 (imp_x, imp_y, imp_z, torque, normal_imp) 与对应时间步长
    /// 本帧粒子与耦合刚体碰撞产生的冲量 `[jx, jy, jz, tau_z, normal_impulse_abs]`。
    pub last_body_impulses: Vec<[f64; 5]>,
    /// 本帧粒子与耦合刚体 6 个轴向面 `[+x, -x, +y, -y, +z, -z]` 的独立法向冲量大小。
    pub last_body_side_impulses: Vec<[f64; 6]>,
    pub last_body_dt: f64,
    /// NVT 恒温器热浴累计净输入功 $W_{\text{bath}} = \sum \Delta E_k^{\text{thermostat}}$（用于阶段 6 能量账本审计）。
    pub bath_work_accum: f64,
    hash_starts: Vec<usize>,
    hash_entries: Vec<usize>,
}

#[allow(dead_code)]
impl MatterSimState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bounds: [f64; 4],
        bounds_z: Option<[f64; 2]>,
        grav_const: f64,
        coulomb_const: f64,
        count: u32,
        temperature: f64,
        species: &[SimMatterSpecies],
        eps_mat: &[f64],
        obstacles: &[SimObstacleSpec],
        fills: &[SimMatterFill],
        membranes: &[SimMatterMembrane],
        reset_token: i64,
    ) -> Self {
        let sp_list = default_species_list(species);
        let eps = default_eps_mat(&sp_list, eps_mat);
        let (pos, vel, sp_id) = if let Some(bz) = bounds_z {
            build_initial_matter_soa_3d(
                bounds,
                bz,
                grav_const,
                coulomb_const,
                count,
                temperature,
                &sp_list,
                obstacles,
                fills,
                membranes,
                reset_token,
            )
        } else {
            let (p32, v32, s32) = build_initial_matter_soa(
                bounds,
                grav_const,
                coulomb_const,
                count,
                temperature,
                &sp_list,
                obstacles,
                fills,
                membranes,
                reset_token,
            );
            (
                p32.into_iter()
                    .map(|p| [p[0] as f64, p[1] as f64, 0.0])
                    .collect(),
                v32.into_iter()
                    .map(|v| [v[0] as f64, v[1] as f64, 0.0])
                    .collect(),
                s32.into_iter().map(|s| s as usize).collect(),
            )
        };
        let mut sim = Self {
            bounds,
            bounds_z,
            grav_const,
            coulomb_const,
            ensemble: crate::sim_matter_law::EnsembleMode::default_for(grav_const),
            restitution: 1.0,
            drift_vel: [0.0; 3],
            obstacle_masses: Vec::new(),
            species: sp_list,
            eps_mat: eps,
            pos,
            vel,
            sp_id,
            attrs: Vec::new(),
            last_temperature: temperature.max(crate::sim_matter_law::MIN_TEMPERATURE),
            tracked_trail: VecDeque::new(),
            trails_history: Vec::new(),
            trail_cap: 0,
            trail_accum: 0.0,
            rng_state: (count as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(reset_token as u64 ^ 0xA076_1D64_78BD_642F),
            pressure_buckets: VecDeque::new(),
            pressure_window_dt: 0.0,
            pressure_window_imp: 0.0,
            step_seq: 0,
            last_body_impulses: Vec::new(),
            last_body_side_impulses: Vec::new(),
            last_body_dt: 0.0,
            bath_work_accum: 0.0,
            hash_starts: Vec::new(),
            hash_entries: Vec::new(),
        };
        if grav_const > 0.0 {
            for v in &mut sim.vel {
                v[0] *= 0.35;
                v[1] *= 0.35;
                v[2] *= 0.35;
            }
        }
        sim
    }

    /// 绑定显式引力质量列表；若开启万有引力且存在显式 `mass > 0` 主天体，按精确开普勒圆轨道速度初始化。
    pub fn set_obstacle_masses_and_init_kepler(
        &mut self,
        obstacles: &[SimObstacleSpec],
        masses: &[f64],
    ) {
        self.obstacle_masses = masses.to_vec();
        if self.grav_const <= 0.0 {
            return;
        }
        let primary = obstacles
            .iter()
            .enumerate()
            .filter_map(|(idx, o)| central_attractor_mu(o, masses.get(idx).copied().unwrap_or(0.0)))
            .max_by(|a, b| a.2.total_cmp(&b.2));
        if let Some((ac, a_rad, a_mass)) = primary {
            let a_mu = a_mass * self.grav_const;
            let soft_c = (0.55 * a_rad).max(crate::sim_matter_law::ATTRACTOR_SOFT_MIN);
            for i in 0..self.pos.len() {
                let dx = self.pos[i][0] - ac[0];
                let dy = self.pos[i][1] - ac[1];
                let dz = self.pos[i][2] - ac[2];
                let r_xy = dx.hypot(dy).max(1e-4);
                let r3 = (dx * dx + dy * dy + dz * dz).sqrt().max(a_rad * 1.15);
                let v_kep = (a_mu * r3 * r3 / (r3 * r3 + soft_c * soft_c).powf(1.5)).sqrt() * 0.96;
                let tx = -dy / r_xy;
                let ty = dx / r_xy;
                self.vel[i][0] = tx * v_kep + self.vel[i][0] * 0.16;
                self.vel[i][1] = ty * v_kep + self.vel[i][1] * 0.16;
                self.vel[i][2] *= 0.18;
            }
        }
    }

    /// 计算当前全部粒子的总平动动能 $E_k = \sum \frac{1}{2} m_i |\mathbf{v}_i|^2$。
    #[allow(dead_code)]
    pub fn total_kinetic_energy(&self) -> f64 {
        let is_3d = self.bounds_z.is_some();
        let mut ek = 0.0_f64;
        for (i, v) in self.vel.iter().enumerate() {
            let m = self.species[self.sp_id[i]].mass.max(0.05);
            let v2 = v[0] * v[0] + v[1] * v[1] + if is_3d { v[2] * v[2] } else { 0.0 };
            ek += 0.5 * m * v2;
        }
        ek
    }

    /// 计算当前所有短程粒子对的总势能（用于连续 `eps` 扫描验证，复用 `sim_matter_law` 唯一势能公式）。
    #[allow(dead_code)]
    pub fn sample_potential_energy(&self) -> f64 {
        let n = self.pos.len();
        let n_sp = self.species.len().max(1);
        let is_3d = self.bounds_z.is_some();
        let mut total_u = 0.0;
        for i in 0..n {
            let pi = self.pos[i];
            let si = self.sp_id[i];
            let sig_i = self.species[si].sigma;
            for j in (i + 1)..n {
                let dx = pi[0] - self.pos[j][0];
                let dy = pi[1] - self.pos[j][1];
                let dz = if is_3d { pi[2] - self.pos[j][2] } else { 0.0 };
                let sj = self.sp_id[j];
                let sig_ij = 0.5 * (sig_i + self.species[sj].sigma);
                let rc =
                    crate::sim_matter_law::RC_MULT * sig_ij.max(crate::sim_matter_law::MIN_SIGMA);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 < rc * rc && r2 > 1e-12 {
                    let eps_ij = self.eps_mat[si * n_sp + sj];
                    let (_, u) = crate::sim_matter_law::short_range_force_and_potential(
                        r2.sqrt(),
                        sig_ij,
                        eps_ij,
                    );
                    total_u += u;
                }
            }
        }
        total_u
    }

    /// 实时同步物种可变参数（`eps`、`mass`、`color`、`eps_mat`），支持滑块动态调节相互作用强弱而不重置粒子位置。
    pub fn sync_species_params(&mut self, species: &[SimMatterSpecies], eps_mat: &[f64]) {
        let sp_list = default_species_list(species);
        if sp_list.len() == self.species.len() {
            for (dst, src) in self.species.iter_mut().zip(sp_list.iter()) {
                dst.eps = src.eps;
                dst.mass = src.mass;
                dst.color = src.color;
                dst.sigma = src.sigma;
            }
            self.eps_mat = default_eps_mat(&self.species, eps_mat);
        }
    }

    pub fn sample_pressure(&self) -> f64 {
        let w = (self.bounds[1] - self.bounds[0]).abs().max(1e-4);
        let h = (self.bounds[3] - self.bounds[2]).abs().max(1e-4);
        if let Some(bz) = self.bounds_z {
            let d = (bz[1] - bz[0]).abs().max(1e-4);
            let surface_area = 2.0 * (w * h + w * d + h * d);
            if self.pressure_window_dt > 1e-4 {
                self.pressure_window_imp / (surface_area * self.pressure_window_dt)
            } else {
                let vol = (w * h * d).max(1e-4);
                (self.pos.len() as f64 * self.last_temperature) / vol
            }
        } else {
            let perim = 2.0 * (w + h);
            if self.pressure_window_dt > 1e-4 {
                self.pressure_window_imp / (perim * self.pressure_window_dt)
            } else {
                // 尚未积累够壁面碰撞的首帧返回理想气体理论压强初值 NkT/A
                let area = (w * h).max(1e-4);
                (self.pos.len() as f64 * self.last_temperature) / area
            }
        }
    }

    pub fn sample_temperature(&self) -> f64 {
        if self.pos.is_empty() {
            return 0.0;
        }
        let mut ke = 0.0;
        for i in 0..self.pos.len() {
            let m = self.species[self.sp_id[i]].mass.max(0.05);
            let v = self.vel[i];
            ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        let dof_half = if self.bounds_z.is_some() { 1.5 } else { 1.0 };
        ke / (dof_half * self.pos.len() as f64)
    }

    fn collide_obs(
        p: &mut [f64; 3],
        v: &mut [f64; 3],
        rad: f64,
        obs: &SimObstacleSpec,
        obs_vel: [f64; 3],
        wall_rest: f64,
    ) {
        let bounce = 1.0 + wall_rest;
        match obs {
            SimObstacleSpec::Circle { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dist = dx.hypot(dy);
                let min_d = radius + rad;
                if dist < min_d {
                    let (nx, ny) = if dist > 1e-9 {
                        (dx / dist, dy / dist)
                    } else {
                        (1.0, 0.0)
                    };
                    p[0] = center[0] + nx * min_d;
                    p[1] = center[1] + ny * min_d;
                    let vn = (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny;
                    if vn < 0.0 {
                        v[0] -= bounce * vn * nx;
                        v[1] -= bounce * vn * ny;
                    }
                }
            }
            SimObstacleSpec::Rect {
                center,
                width,
                height,
                rot,
            } => {
                let (sr, cr) = rot.sin_cos();
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let lx = dx * cr + dy * sr;
                let ly = -dx * sr + dy * cr;
                let hx = width * 0.5;
                let hy = height * 0.5;
                let cx = lx.clamp(-hx, hx);
                let cy = ly.clamp(-hy, hy);
                let dlx = lx - cx;
                let dly = ly - cy;
                let d2 = dlx * dlx + dly * dly;
                if d2 >= rad * rad {
                    return;
                }
                let (lnx, lny, px, py) = if d2 > 1e-12 {
                    let d = d2.sqrt();
                    let nx = dlx / d;
                    let ny = dly / d;
                    (nx, ny, cx + nx * rad, cy + ny * rad)
                } else if hx - lx.abs() < hy - ly.abs() {
                    let sgn = if lx >= 0.0 { 1.0 } else { -1.0 };
                    (sgn, 0.0, sgn * (hx + rad), ly)
                } else {
                    let sgn = if ly >= 0.0 { 1.0 } else { -1.0 };
                    (0.0, sgn, lx, sgn * (hy + rad))
                };
                p[0] = center[0] + px * cr - py * sr;
                p[1] = center[1] + px * sr + py * cr;
                let nx = lnx * cr - lny * sr;
                let ny = lnx * sr + lny * cr;
                let vn = (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny;
                if vn < 0.0 {
                    v[0] -= bounce * vn * nx;
                    v[1] -= bounce * vn * ny;
                }
            }
            SimObstacleSpec::Segment { a, b, thickness } => {
                let (d2, cx, cy) = dist_to_segment_sq(p[0], p[1], *a, *b);
                let min_d = rad + thickness * 0.5;
                if d2 < min_d * min_d {
                    let d = d2.sqrt();
                    let (nx, ny) = if d > 1e-9 {
                        ((p[0] - cx) / d, (p[1] - cy) / d)
                    } else {
                        (0.0, 1.0)
                    };
                    p[0] = cx + nx * min_d;
                    p[1] = cy + ny * min_d;
                    let vn = (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny;
                    if vn < 0.0 {
                        v[0] -= bounce * vn * nx;
                        v[1] -= bounce * vn * ny;
                    }
                }
            }
            SimObstacleSpec::Polygon { points } if points.len() >= 3 => {
                let inside = point_in_poly_2d(p[0], p[1], points);
                let mut best_d2 = f64::INFINITY;
                let mut best_c = [p[0], p[1]];
                for i in 0..points.len() {
                    let (d2, cx, cy) =
                        dist_to_segment_sq(p[0], p[1], points[i], points[(i + 1) % points.len()]);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_c = [cx, cy];
                    }
                }
                if !inside && best_d2 >= rad * rad {
                    return;
                }
                let d = best_d2.sqrt().max(1e-9);
                let sgn = if inside { -1.0 } else { 1.0 };
                let nx = sgn * (p[0] - best_c[0]) / d;
                let ny = sgn * (p[1] - best_c[1]) / d;
                p[0] = best_c[0] + nx * rad;
                p[1] = best_c[1] + ny * rad;
                let vn = (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny;
                if vn < 0.0 {
                    v[0] -= bounce * vn * nx;
                    v[1] -= bounce * vn * ny;
                }
            }
            SimObstacleSpec::Sphere { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dz = p[2] - center[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let min_d = radius + rad;
                if dist < min_d {
                    let (nx, ny, nz) = if dist > 1e-9 {
                        (dx / dist, dy / dist, dz / dist)
                    } else {
                        (1.0, 0.0, 0.0)
                    };
                    p[0] = center[0] + nx * min_d;
                    p[1] = center[1] + ny * min_d;
                    p[2] = center[2] + nz * min_d;
                    let vn = (v[0] - obs_vel[0]) * nx
                        + (v[1] - obs_vel[1]) * ny
                        + (v[2] - obs_vel[2]) * nz;
                    if vn < 0.0 {
                        v[0] -= bounce * vn * nx;
                        v[1] -= bounce * vn * ny;
                        v[2] -= bounce * vn * nz;
                    }
                }
            }
            SimObstacleSpec::Box3D { center, size } => {
                let lx = p[0] - center[0];
                let ly = p[1] - center[1];
                let lz = p[2] - center[2];
                let hx = size[0] * 0.5;
                let hy = size[1] * 0.5;
                let hz = size[2] * 0.5;
                let cx = lx.clamp(-hx, hx);
                let cy = ly.clamp(-hy, hy);
                let cz = lz.clamp(-hz, hz);
                let dlx = lx - cx;
                let dly = ly - cy;
                let dlz = lz - cz;
                let d2 = dlx * dlx + dly * dly + dlz * dlz;
                if d2 >= rad * rad {
                    return;
                }
                let (nx, ny, nz, px, py, pz) = if d2 > 1e-12 {
                    let d = d2.sqrt();
                    let nx = dlx / d;
                    let ny = dly / d;
                    let nz = dlz / d;
                    (nx, ny, nz, cx + nx * rad, cy + ny * rad, cz + nz * rad)
                } else {
                    let px_m = hx - lx.abs();
                    let py_m = hy - ly.abs();
                    let pz_m = hz - lz.abs();
                    if px_m <= py_m && px_m <= pz_m {
                        let s = if lx >= 0.0 { 1.0 } else { -1.0 };
                        (s, 0.0, 0.0, s * (hx + rad), ly, lz)
                    } else if py_m <= pz_m {
                        let s = if ly >= 0.0 { 1.0 } else { -1.0 };
                        (0.0, s, 0.0, lx, s * (hy + rad), lz)
                    } else {
                        let s = if lz >= 0.0 { 1.0 } else { -1.0 };
                        (0.0, 0.0, s, lx, ly, s * (hz + rad))
                    }
                };
                p[0] = center[0] + px;
                p[1] = center[1] + py;
                p[2] = center[2] + pz;
                let vn =
                    (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny + (v[2] - obs_vel[2]) * nz;
                if vn < 0.0 {
                    v[0] -= bounce * vn * nx;
                    v[1] -= bounce * vn * ny;
                    v[2] -= bounce * vn * nz;
                }
            }
            SimObstacleSpec::Cylinder {
                base1,
                base2,
                radius,
            } => {
                // 精确平底盖有限圆柱 SDF 碰撞（与 point_in_obstacle_3d 一致，消除胶囊端盖伪碰撞）
                let ab = [
                    base2[0] - base1[0],
                    base2[1] - base1[1],
                    base2[2] - base1[2],
                ];
                let len = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).sqrt();
                if len <= 1e-9 {
                    return;
                }
                let u = [ab[0] / len, ab[1] / len, ab[2] / len];
                let rel = [p[0] - base1[0], p[1] - base1[1], p[2] - base1[2]];
                let s = rel[0] * u[0] + rel[1] * u[1] + rel[2] * u[2];
                if s < -rad || s > len + rad {
                    return;
                }
                let ax = [
                    base1[0] + u[0] * s,
                    base1[1] + u[1] * s,
                    base1[2] + u[2] * s,
                ];
                let rvec = [p[0] - ax[0], p[1] - ax[1], p[2] - ax[2]];
                let rho = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                if rho >= radius + rad {
                    return;
                }
                let s_clamped = s.clamp(0.0, len);
                let rho_clamped = rho.min(*radius);
                let (nx, ny, nz, push) = if s >= 0.0 && s <= len && rho <= *radius {
                    // 粒子中心落入圆柱内部：沿最近面推出（侧壁或端盖）
                    let d_side = radius - rho;
                    let d_b1 = s;
                    let d_b2 = len - s;
                    if d_side <= d_b1 && d_side <= d_b2 {
                        let (rx, ry, rz) = if rho > 1e-9 {
                            (rvec[0] / rho, rvec[1] / rho, rvec[2] / rho)
                        } else {
                            let alt = if u[0].abs() < 0.9 {
                                [1.0, 0.0, 0.0]
                            } else {
                                [0.0, 1.0, 0.0]
                            };
                            let c = [
                                u[1] * alt[2] - u[2] * alt[1],
                                u[2] * alt[0] - u[0] * alt[2],
                                u[0] * alt[1] - u[1] * alt[0],
                            ];
                            let cl = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt().max(1e-9);
                            (c[0] / cl, c[1] / cl, c[2] / cl)
                        };
                        (rx, ry, rz, d_side + rad)
                    } else if d_b1 <= d_b2 {
                        (-u[0], -u[1], -u[2], d_b1 + rad)
                    } else {
                        (u[0], u[1], u[2], d_b2 + rad)
                    }
                } else {
                    // 粒子中心在圆柱外部：求表面最近点并按外法向推出
                    let (rx, ry, rz) = if rho > 1e-9 {
                        (rvec[0] / rho, rvec[1] / rho, rvec[2] / rho)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let closest = [
                        base1[0] + u[0] * s_clamped + rx * rho_clamped,
                        base1[1] + u[1] * s_clamped + ry * rho_clamped,
                        base1[2] + u[2] * s_clamped + rz * rho_clamped,
                    ];
                    let dv = [p[0] - closest[0], p[1] - closest[1], p[2] - closest[2]];
                    let d = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                    if d >= rad || d <= 1e-12 {
                        return;
                    }
                    (dv[0] / d, dv[1] / d, dv[2] / d, rad - d)
                };
                p[0] += nx * push;
                p[1] += ny * push;
                p[2] += nz * push;
                let vn =
                    (v[0] - obs_vel[0]) * nx + (v[1] - obs_vel[1]) * ny + (v[2] - obs_vel[2]) * nz;
                if vn < 0.0 {
                    v[0] -= bounce * vn * nx;
                    v[1] -= bounce * vn * ny;
                    v[2] -= bounce * vn * nz;
                }
            }
            SimObstacleSpec::Plane {
                origin,
                normal,
                thickness,
            } => {
                let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                    .sqrt()
                    .max(1e-9);
                let (nx, ny, nz) = (normal[0] / nlen, normal[1] / nlen, normal[2] / nlen);
                let d = (p[0] - origin[0]) * nx + (p[1] - origin[1]) * ny + (p[2] - origin[2]) * nz;
                let min_d = thickness * 0.5 + rad;
                if d.abs() < min_d {
                    let s = if d >= 0.0 { 1.0 } else { -1.0 };
                    let push = min_d - d.abs();
                    p[0] += s * nx * push;
                    p[1] += s * ny * push;
                    p[2] += s * nz * push;
                    let vn = ((v[0] - obs_vel[0]) * nx
                        + (v[1] - obs_vel[1]) * ny
                        + (v[2] - obs_vel[2]) * nz)
                        * s;
                    if vn < 0.0 {
                        v[0] -= bounce * vn * s * nx;
                        v[1] -= bounce * vn * s * ny;
                        v[2] -= bounce * vn * s * nz;
                    }
                }
            }
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        dt_sec: f64,
        obstacles: &[SimObstacleSpec],
        membranes: &[SimMatterMembrane],
        bodies: &[MatterCoupledBody],
        body_vels: &[[f64; 3]],
        temperature: f64,
        gravity: [f64; 3],
        speed_scale: f64,
        track_first: bool,
    ) {
        self.step_with_rule(
            dt_sec,
            obstacles,
            membranes,
            bodies,
            body_vels,
            temperature,
            gravity,
            speed_scale,
            track_first,
            None,
            &[],
            0.0,
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_with_rule(
        &mut self,
        dt_sec: f64,
        obstacles: &[SimObstacleSpec],
        membranes: &[SimMatterMembrane],
        bodies: &[MatterCoupledBody],
        body_vels: &[[f64; 3]],
        temperature: f64,
        gravity: [f64; 3],
        speed_scale: f64,
        track_first: bool,
        update_rule: Option<&tutorlang::CompiledSymRule>,
        rule_params: &[f64],
        sim_time: f64,
        rule_dt_override: Option<f64>,
        rule_substeps_override: Option<u32>,
    ) {
        let (substeps, dt, dt_total) = if update_rule.is_some() {
            let ss = rule_substeps_override.unwrap_or(2).clamp(1, 32);
            let base_dt = rule_dt_override.unwrap_or(0.016).clamp(1e-4, 0.25);
            let eff_speed = speed_scale.clamp(0.0, 4.0);
            if eff_speed <= 1e-6 {
                (0u32, 0.0, 0.0)
            } else {
                let step_dt = base_dt * eff_speed / f64::from(ss);
                (ss, step_dt, base_dt * eff_speed)
            }
        } else {
            crate::sim_matter_law::substeps_and_dt(dt_sec, speed_scale)
        };
        self.last_body_impulses.clear();
        self.last_body_impulses.resize(bodies.len(), [0.0; 5]);
        self.last_body_side_impulses.clear();
        self.last_body_side_impulses.resize(bodies.len(), [0.0; 6]);
        self.last_body_dt = dt_total;
        if substeps == 0 || self.pos.is_empty() {
            return;
        }
        self.step_seq = self.step_seq.wrapping_add(1);
        let is_3d = self.bounds_z.is_some();
        let target_t = temperature.max(crate::sim_matter_law::MIN_TEMPERATURE);
        self.last_temperature = target_t;

        let n = self.pos.len();
        let has_grav = self.grav_const > 0.0;
        let has_coulomb = self.coulomb_const > 0.0;
        let [x0, x1, y0, y1] = self.bounds;
        let n_sp = self.species.len().max(1);
        let max_sigma = self
            .species
            .iter()
            .fold(0.06_f64, |acc, s| acc.max(s.sigma));
        let cell_w = (max_sigma * 2.55).max(0.08);
        let inv_cell = 1.0 / cell_w;
        let table_size = (n * 4).max(64);
        let mut frame_imp = 0.0_f64;
        let thermo_alpha = crate::sim_matter_law::thermostat_alpha(self.ensemble, dt);
        let wall_rest = crate::sim_matter_law::wall_restitution(self.restitution);
        let mut rng = XorShift64::new(self.rng_state);
        let run_builtin_short = update_rule.is_none() || self.eps_mat.iter().any(|&e| e > 1e-9);
        let sp_metas: Vec<tutorlang::ParticleSpeciesMeta> = self
            .species
            .iter()
            .map(|s| tutorlang::ParticleSpeciesMeta {
                sigma: s.sigma,
                mass: s.mass.max(0.05),
                charge: s.charge,
            })
            .collect();
        let rule_writes_pos = update_rule.is_some_and(|r| {
            r.mode == tutorlang::SymRuleMode::ParticleStep
                && (r.update_ids[3].is_some()
                    || r.update_ids[4].is_some()
                    || r.update_ids[5].is_some())
        });

        let mut fx = vec![0.0_f64; n];
        let mut fy = vec![0.0_f64; n];
        let mut fz = vec![0.0_f64; n];
        let dz_range = if is_3d { -1..=1 } else { 0..=0 };

        let attractors: Vec<([f64; 3], f64, f64)> = if has_grav {
            let mut list: Vec<_> = obstacles
                .iter()
                .enumerate()
                .filter_map(|(idx, o)| {
                    central_attractor_mu(o, self.obstacle_masses.get(idx).copied().unwrap_or(0.0))
                })
                .map(|(c, r, mass)| (c, r, mass * self.grav_const))
                .collect();
            for body in bodies {
                for bo in &body.obstacles {
                    if let Some((c, rad, _)) = central_attractor_mu(bo, body.mass) {
                        list.push((c, rad, body.mass * self.grav_const));
                    }
                }
            }
            list
        } else {
            Vec::new()
        };

        for sub_i in 0..substeps {
            // 0. 可编程粒子 SSA 规则步进（`rate=fn(i, p)` / `step=fn(i, p)`，与内建力律在唯一循环内组合）
            if let Some(rule) = update_rule {
                let mut cpu_view = tutorlang::ParticleCpuState {
                    pos: &mut self.pos,
                    vel: &mut self.vel,
                    sp_id: &mut self.sp_id,
                    attrs: &mut self.attrs,
                    species: &sp_metas,
                };
                let pctx = tutorlang::ParticleStepCtx {
                    is_3d,
                    t: sim_time + (sub_i as f64) * dt,
                    dt,
                    step_seq: self.step_seq.wrapping_mul(32).wrapping_add(sub_i as u64),
                };
                let _ = tutorlang::step_sym_particle_f64(rule, rule_params, &mut cpu_view, pctx);
            }

            // 1. 统一 2D/3D 空间哈希 O(N) 构建（删除 is_ideal_gas 突变分支，全参数域走唯一力律）
            fx.fill(0.0);
            fy.fill(0.0);
            fz.fill(0.0);

            if run_builtin_short {
                self.hash_starts.resize(table_size + 1, 0);
                self.hash_starts.fill(0);
                self.hash_entries.resize(n, 0);
                let hash_cell = |xi: isize, yi: isize, zi: isize| -> usize {
                    let h = xi.wrapping_mul(92_837_111)
                        ^ yi.wrapping_mul(689_287_499)
                        ^ zi.wrapping_mul(283_923_481);
                    h.unsigned_abs() % table_size
                };
                for p in &self.pos {
                    let xi = (p[0] * inv_cell).floor() as isize;
                    let yi = (p[1] * inv_cell).floor() as isize;
                    let zi = if is_3d {
                        (p[2] * inv_cell).floor() as isize
                    } else {
                        0
                    };
                    self.hash_starts[hash_cell(xi, yi, zi)] += 1;
                }
                let mut acc = 0usize;
                for slot in &mut self.hash_starts[..table_size] {
                    acc += *slot;
                    *slot = acc;
                }
                self.hash_starts[table_size] = acc;
                for (i, p) in self.pos.iter().enumerate() {
                    let xi = (p[0] * inv_cell).floor() as isize;
                    let yi = (p[1] * inv_cell).floor() as isize;
                    let zi = if is_3d {
                        (p[2] * inv_cell).floor() as isize
                    } else {
                        0
                    };
                    let b = hash_cell(xi, yi, zi);
                    self.hash_starts[b] -= 1;
                    self.hash_entries[self.hash_starts[b]] = i;
                }

                // (a) 短程力：唯一软球排斥核 + 位移截断 Mie(8,4)
                for i in 0..n {
                    let pi = self.pos[i];
                    let si = self.sp_id[i];
                    let sig_i = self.species[si].sigma;
                    let xi = (pi[0] * inv_cell).floor() as isize;
                    let yi = (pi[1] * inv_cell).floor() as isize;
                    let zi = if is_3d {
                        (pi[2] * inv_cell).floor() as isize
                    } else {
                        0
                    };
                    let mut seen = [usize::MAX; 27];
                    let mut seen_len = 0usize;
                    for dz in dz_range.clone() {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let b = hash_cell(xi + dx, yi + dy, zi + dz);
                                if seen[..seen_len].contains(&b) {
                                    continue;
                                }
                                seen[seen_len] = b;
                                seen_len += 1;
                                for idx in self.hash_starts[b]..self.hash_starts[b + 1] {
                                    let j = self.hash_entries[idx];
                                    if j <= i {
                                        continue;
                                    }
                                    let dxp = pi[0] - self.pos[j][0];
                                    let dyp = pi[1] - self.pos[j][1];
                                    let dzp = if is_3d { pi[2] - self.pos[j][2] } else { 0.0 };
                                    let r2 = dxp * dxp + dyp * dyp + dzp * dzp;
                                    let sj = self.sp_id[j];
                                    let sig_ij = 0.5 * (sig_i + self.species[sj].sigma);
                                    let rc = crate::sim_matter_law::RC_MULT
                                        * sig_ij.max(crate::sim_matter_law::MIN_SIGMA);
                                    if r2 >= rc * rc || r2 < 1e-12 {
                                        continue;
                                    }
                                    let eps_ij = self.eps_mat[si * n_sp + sj];
                                    let r = r2.sqrt();
                                    let (f_mag, _) =
                                        crate::sim_matter_law::short_range_force_and_potential(
                                            r, sig_ij, eps_ij,
                                        );
                                    let ux = dxp / r;
                                    let uy = dyp / r;
                                    let uz = dzp / r;
                                    fx[i] += ux * f_mag;
                                    fy[i] += uy * f_mag;
                                    fz[i] += uz * f_mag;
                                    fx[j] -= ux * f_mag;
                                    fy[j] -= uy * f_mag;
                                    fz[j] -= uz * f_mag;
                                }
                            }
                        }
                    }
                }
            }

            // (b) 长程力叠加：牛顿万有引力 (0.055*G) + 库仑静电力 (k_e)
            if has_grav || has_coulomb {
                let g_eff = crate::sim_matter_law::GRAV_EFF_SCALE * self.grav_const;
                let ke_eff = self.coulomb_const;
                let f_clamp = crate::sim_matter_law::LONG_RANGE_F_CLAMP;
                for i in 0..n {
                    let pi = self.pos[i];
                    let si = self.sp_id[i];
                    let mi = self.species[si].mass.max(0.05);
                    let qi = self.species[si].charge;
                    let sig_i = self.species[si].sigma;
                    for j in (i + 1)..n {
                        let pj = self.pos[j];
                        let sj = self.sp_id[j];
                        let mj = self.species[sj].mass.max(0.05);
                        let qj = self.species[sj].charge;
                        let dx = pj[0] - pi[0];
                        let dy = pj[1] - pi[1];
                        let dz = if is_3d { pj[2] - pi[2] } else { 0.0 };
                        let sig_ij = 0.5 * (sig_i + self.species[sj].sigma);
                        let soft = crate::sim_matter_law::long_range_softening(sig_ij);
                        let r2_soft = dx * dx + dy * dy + dz * dz + soft * soft;
                        let inv_r3 = 1.0 / (r2_soft * r2_soft.sqrt());
                        let f_along = (g_eff * mi * mj - ke_eff * qi * qj) * inv_r3;
                        let fx_ij = (f_along * dx).clamp(-f_clamp, f_clamp);
                        let fy_ij = (f_along * dy).clamp(-f_clamp, f_clamp);
                        let fz_ij = if is_3d {
                            (f_along * dz).clamp(-f_clamp, f_clamp)
                        } else {
                            0.0
                        };
                        fx[i] += fx_ij;
                        fy[i] += fy_ij;
                        fz[i] += fz_ij;
                        fx[j] -= fx_ij;
                        fy[j] -= fy_ij;
                        fz[j] -= fz_ij;
                    }
                    if has_grav {
                        for &(ac, a_rad, a_mu) in &attractors {
                            let dx = ac[0] - pi[0];
                            let dy = ac[1] - pi[1];
                            let dz = if is_3d { ac[2] - pi[2] } else { 0.0 };
                            let soft_c = (0.55 * a_rad).max(0.12);
                            let r2 = dx * dx + dy * dy + dz * dz + soft_c * soft_c;
                            let inv_r3 = 1.0 / (r2 * r2.sqrt());
                            let a_coef = a_mu * inv_r3;
                            fx[i] += mi * a_coef * dx;
                            fy[i] += mi * a_coef * dy;
                            if is_3d {
                                fz[i] += mi * a_coef * dz;
                            }
                        }
                    }
                }
            }

            // (c) 速度推进 + 漂移速度弛豫 + 统一朗之万恒温器（与 2D/3D GPU 完全一致的 Box-Muller 更新）
            let damp = (1.0 - thermo_alpha).max(0.0).sqrt();
            let v_max = crate::sim_matter_law::V_MAX;
            let has_drift = self.drift_vel[0].abs() > 1e-9
                || self.drift_vel[1].abs() > 1e-9
                || (is_3d && self.drift_vel[2].abs() > 1e-9);
            let drift_gamma = 2.0_f64;
            for i in 0..n {
                let inv_m = 1.0 / self.species[self.sp_id[i]].mass.max(0.05);
                self.vel[i][0] += (fx[i] * inv_m + gravity[0]) * dt;
                self.vel[i][1] += (fy[i] * inv_m + gravity[1]) * dt;
                if is_3d {
                    self.vel[i][2] += (fz[i] * inv_m + gravity[2]) * dt;
                }
                if has_drift {
                    self.vel[i][0] += drift_gamma * (self.drift_vel[0] - self.vel[i][0]) * dt;
                    self.vel[i][1] += drift_gamma * (self.drift_vel[1] - self.vel[i][1]) * dt;
                    if is_3d {
                        self.vel[i][2] += drift_gamma * (self.drift_vel[2] - self.vel[i][2]) * dt;
                    }
                }
                if thermo_alpha > 0.0 {
                    let m = self.species[self.sp_id[i]].mass.max(0.05);
                    let v2_before = self.vel[i][0] * self.vel[i][0]
                        + self.vel[i][1] * self.vel[i][1]
                        + if is_3d {
                            self.vel[i][2] * self.vel[i][2]
                        } else {
                            0.0
                        };
                    let sigma_v = (target_t * inv_m * thermo_alpha).sqrt();
                    let (gx, gy) = rng.next_gauss_pair();
                    self.vel[i][0] = self.vel[i][0] * damp + gx * sigma_v;
                    self.vel[i][1] = self.vel[i][1] * damp + gy * sigma_v;
                    if is_3d {
                        let (gz, _) = rng.next_gauss_pair();
                        self.vel[i][2] = self.vel[i][2] * damp + gz * sigma_v;
                    }
                    let v2_after = self.vel[i][0] * self.vel[i][0]
                        + self.vel[i][1] * self.vel[i][1]
                        + if is_3d {
                            self.vel[i][2] * self.vel[i][2]
                        } else {
                            0.0
                        };
                    self.bath_work_accum += 0.5 * m * (v2_after - v2_before);
                }
                let v2 = self.vel[i][0] * self.vel[i][0]
                    + self.vel[i][1] * self.vel[i][1]
                    + self.vel[i][2] * self.vel[i][2];
                if v2 > v_max * v_max {
                    let sc = v_max / v2.sqrt();
                    self.vel[i][0] *= sc;
                    self.vel[i][1] *= sc;
                    self.vel[i][2] *= sc;
                }
            }
            // 2. 位置更新 + 容器壁面冲量统计 + 障碍物与半透膜
            for i in 0..n {
                let si = self.sp_id[i];
                let rad = 0.45 * self.species[si].sigma;
                let m = self.species[si].mass.max(0.05);
                if !rule_writes_pos {
                    self.pos[i][0] += self.vel[i][0] * dt;
                    self.pos[i][1] += self.vel[i][1] * dt;
                    if is_3d {
                        self.pos[i][2] += self.vel[i][2] * dt;
                    }
                }

                if self.pos[i][0] - rad < x0 {
                    let lo = x0 + rad;
                    let hi = (x1 - rad).max(lo);
                    self.pos[i][0] = (lo + (lo - self.pos[i][0]) * wall_rest).clamp(lo, hi);
                    if self.vel[i][0] < 0.0 {
                        frame_imp += (1.0 + wall_rest) * m * self.vel[i][0].abs();
                        self.vel[i][0] = -self.vel[i][0] * wall_rest;
                        if wall_rest < 0.99 {
                            self.vel[i][1] *= wall_rest;
                        }
                    }
                } else if self.pos[i][0] + rad > x1 {
                    let lo = x0 + rad;
                    let hi = (x1 - rad).max(lo);
                    self.pos[i][0] = (hi - (self.pos[i][0] - hi) * wall_rest).clamp(lo, hi);
                    if self.vel[i][0] > 0.0 {
                        frame_imp += (1.0 + wall_rest) * m * self.vel[i][0].abs();
                        self.vel[i][0] = -self.vel[i][0] * wall_rest;
                        if wall_rest < 0.99 {
                            self.vel[i][1] *= wall_rest;
                        }
                    }
                }
                if self.pos[i][1] - rad < y0 {
                    let lo = y0 + rad;
                    let hi = (y1 - rad).max(lo);
                    self.pos[i][1] = (lo + (lo - self.pos[i][1]) * wall_rest).clamp(lo, hi);
                    if self.vel[i][1] < 0.0 {
                        frame_imp += (1.0 + wall_rest) * m * self.vel[i][1].abs();
                        self.vel[i][1] = -self.vel[i][1] * wall_rest;
                        if wall_rest < 0.99 {
                            self.vel[i][0] *= wall_rest;
                        }
                    }
                } else if self.pos[i][1] + rad > y1 {
                    let lo = y0 + rad;
                    let hi = (y1 - rad).max(lo);
                    self.pos[i][1] = (hi - (self.pos[i][1] - hi) * wall_rest).clamp(lo, hi);
                    if self.vel[i][1] > 0.0 {
                        frame_imp += (1.0 + wall_rest) * m * self.vel[i][1].abs();
                        self.vel[i][1] = -self.vel[i][1] * wall_rest;
                        if wall_rest < 0.99 {
                            self.vel[i][0] *= wall_rest;
                        }
                    }
                }
                if let Some([z0, z1]) = self.bounds_z {
                    if self.pos[i][2] - rad < z0 {
                        let lo = z0 + rad;
                        let hi = (z1 - rad).max(lo);
                        self.pos[i][2] = (lo + (lo - self.pos[i][2]) * wall_rest).clamp(lo, hi);
                        if self.vel[i][2] < 0.0 {
                            frame_imp += (1.0 + wall_rest) * m * self.vel[i][2].abs();
                            self.vel[i][2] = -self.vel[i][2] * wall_rest;
                        }
                    } else if self.pos[i][2] + rad > z1 {
                        let lo = z0 + rad;
                        let hi = (z1 - rad).max(lo);
                        self.pos[i][2] = (hi - (self.pos[i][2] - hi) * wall_rest).clamp(lo, hi);
                        if self.vel[i][2] > 0.0 {
                            frame_imp += (1.0 + wall_rest) * m * self.vel[i][2].abs();
                            self.vel[i][2] = -self.vel[i][2] * wall_rest;
                        }
                    }
                }

                for obs in obstacles {
                    Self::collide_obs(
                        &mut self.pos[i],
                        &mut self.vel[i],
                        rad,
                        obs,
                        [0.0, 0.0, 0.0],
                        wall_rest,
                    );
                }
                for mem in membranes {
                    if !mem.allow_species.contains(&(si as u32)) {
                        Self::collide_obs(
                            &mut self.pos[i],
                            &mut self.vel[i],
                            rad,
                            &mem.obstacle,
                            [0.0, 0.0, 0.0],
                            wall_rest,
                        );
                    }
                }
                for (bi, body) in bodies.iter().enumerate() {
                    let b_vel = body_vels.get(bi).copied().unwrap_or([0.0, 0.0, 0.0]);
                    for bo in &body.obstacles {
                        let v_before = self.vel[i];
                        Self::collide_obs(
                            &mut self.pos[i],
                            &mut self.vel[i],
                            rad,
                            bo,
                            b_vel,
                            wall_rest,
                        );
                        let dpx = (v_before[0] - self.vel[i][0]) * m;
                        let dpy = (v_before[1] - self.vel[i][1]) * m;
                        let dpz = (v_before[2] - self.vel[i][2]) * m;
                        let mag = (dpx * dpx + dpy * dpy + dpz * dpz).sqrt();
                        if mag > 1e-9 {
                            let rx = self.pos[i][0] - body.center[0];
                            let ry = self.pos[i][1] - body.center[1];
                            let tau = rx * dpy - ry * dpx;
                            self.last_body_impulses[bi][0] += dpx;
                            self.last_body_impulses[bi][1] += dpy;
                            self.last_body_impulses[bi][2] += dpz;
                            self.last_body_impulses[bi][3] += tau;
                            self.last_body_impulses[bi][4] += mag;
                            // 刚体被撞面的外法向与粒子传给刚体的冲量反向：n = -dp / |dp|
                            let (nx, ny, nz) = (-dpx, -dpy, -dpz);
                            let (ax, ay, az) = (nx.abs(), ny.abs(), nz.abs());
                            let s_idx = if ax >= ay && ax >= az {
                                if nx >= 0.0 { 0 } else { 1 }
                            } else if ay >= ax && ay >= az {
                                if ny >= 0.0 { 2 } else { 3 }
                            } else if nz >= 0.0 {
                                4
                            } else {
                                5
                            };
                            self.last_body_side_impulses[bi][s_idx] += mag;
                        }
                    }
                }
            }
        }

        self.rng_state = rng.0;

        // 3. 更新 1.2s 滑动压强窗口（兼顾响应与平稳度）
        self.pressure_buckets.push_back(ImpulseBucket {
            dt: dt_total,
            impulse: frame_imp,
        });
        self.pressure_window_dt += dt_total;
        self.pressure_window_imp += frame_imp;
        while self.pressure_window_dt > 1.2 && self.pressure_buckets.len() > 1 {
            if let Some(old) = self.pressure_buckets.pop_front() {
                self.pressure_window_dt -= old.dt;
                self.pressure_window_imp -= old.impulse;
            }
        }

        // 4. 教学档追踪单分子轨迹与多粒子纯观察尾迹（不影响任何物理状态）
        if track_first && !self.pos.is_empty() {
            let max_trail = if has_grav || has_coulomb { 160 } else { 72 };
            self.trail_accum += dt_total;
            if self.trail_accum >= 0.018 {
                self.trail_accum = 0.0;
                self.tracked_trail.push_back(self.pos[0]);
                while self.tracked_trail.len() > max_trail {
                    self.tracked_trail.pop_front();
                }
            }
        }
        if self.trail_cap > 0 {
            if self.trails_history.len() != self.pos.len() {
                self.trails_history =
                    vec![VecDeque::with_capacity(self.trail_cap + 1); self.pos.len()];
            }
            for (i, &p) in self.pos.iter().enumerate() {
                let q = &mut self.trails_history[i];
                q.push_back(p);
                while q.len() > self.trail_cap {
                    q.pop_front();
                }
            }
        } else if !self.trails_history.is_empty() {
            self.trails_history.clear();
        }
    }

    pub fn render(
        &self,
        mut p: Painter,
        vp: MathViewport,
        opacity: f64,
        is_light: bool,
        stroke_mul: f32,
        track_first: bool,
    ) -> Painter {
        let rim = if is_light {
            rgba_hex(0xffffff, 0.9)
        } else {
            rgba_hex(0x0f172a, 0.9)
        };
        if !self.trails_history.is_empty() {
            for (i, trail) in self.trails_history.iter().enumerate() {
                let tn = trail.len();
                if tn < 2 || i >= self.sp_id.len() {
                    continue;
                }
                let sp = &self.species[self.sp_id[i]];
                for k in 0..tn - 1 {
                    let u = (k + 1) as f32 / tn as f32;
                    let (ax, ay) = vp.to_screen(trail[k][0], trail[k][1]);
                    let (bx, by) = vp.to_screen(trail[k + 1][0], trail[k + 1][1]);
                    let col = Hsla::from(Rgba {
                        r: sp.color.r as f32,
                        g: sp.color.g as f32,
                        b: sp.color.b as f32,
                        a: (u * 0.45 * opacity as f32).clamp(0.0, 1.0),
                    });
                    p = p
                        .stroke_color(col)
                        .line_width((1.6 * u + 0.5) * stroke_mul)
                        .begin_path()
                        .move_to(ax, ay)
                        .line_to(bx, by)
                        .stroke();
                }
            }
        }
        if track_first && self.tracked_trail.len() >= 2 {
            let tn = self.tracked_trail.len();
            for k in 0..tn - 1 {
                let u = (k + 1) as f32 / tn as f32;
                let (ax, ay) = vp.to_screen(self.tracked_trail[k][0], self.tracked_trail[k][1]);
                let (bx, by) =
                    vp.to_screen(self.tracked_trail[k + 1][0], self.tracked_trail[k + 1][1]);
                p = p
                    .stroke_color(rgba_hex(0xf59e0b, u * 0.72 * opacity as f32))
                    .line_width((2.2 * u + 0.8) * stroke_mul)
                    .begin_path()
                    .move_to(ax, ay)
                    .line_to(bx, by)
                    .stroke();
            }
        }
        for i in 0..self.pos.len() {
            let sp = &self.species[self.sp_id[i]];
            let (sx, sy) = vp.to_screen(self.pos[i][0], self.pos[i][1]);
            let sr = (sp.sigma * 0.48 * vp.scale).max(2.2) as f32;
            let fill_col = Hsla::from(Rgba {
                r: sp.color.r as f32,
                g: sp.color.g as f32,
                b: sp.color.b as f32,
                a: (sp.color.a * opacity).clamp(0.0, 1.0) as f32,
            });
            p = p
                .fill_color(fill_col)
                .begin_path()
                .arc(sx, sy, sr, 0.0, std::f32::consts::TAU)
                .fill()
                .stroke_color(if track_first && i == 0 {
                    rgba_hex(0xf59e0b, 0.98)
                } else {
                    rim
                })
                .line_width(if track_first && i == 0 {
                    2.6 * stroke_mul
                } else {
                    1.0 * stroke_mul
                })
                .begin_path()
                .arc(sx, sy, sr, 0.0, std::f32::consts::TAU)
                .stroke();
        }
        p
    }
}

// =============================================================================
// 2. macOS Metal GPU SoA 相变引擎 (`MatterGpuEngine`, Blelloch 空间哈希, up to 8192)
// =============================================================================

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatterUniforms {
    dims: [u32; 4],
    counts: [u32; 4],
    bounds: [f32; 4],
    phys0: [f32; 4],
    phys1: [f32; 4],
    phys2: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatterRenderUniforms {
    bounds: [f32; 4],
    uv_rect: [f32; 4],
    style: [f32; 4],
    grid_info: [f32; 4],
    bond_cfg: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSpecies {
    params: [f32; 4],
    color: [f32; 4],
    extra: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuObstacle {
    meta: [u32; 4],
    a: [f32; 4],
    b: [f32; 4],
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, PartialEq)]
struct MatterConfigKey {
    count: u32,
    bounds_bits: [u64; 4],
    n_species: usize,
    n_fills: usize,
    reset_token: i64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub(crate) struct MatterImpulseBatch {
    pub epoch: u64,
    pub seq: u64,
    pub pressure: f64,
    pub temperature: f64,
    /// 最多 16 刚体 × `[dp.x, dp.y, tau, mag, side_+x, side_-x, side_+y, side_-y]`
    pub body_impulses: [[f64; 8]; 16],
    #[allow(dead_code)]
    pub dt_window: f64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, Default)]
struct MatterTelemetryLatest {
    pressure: f64,
    temperature: f64,
    /// 最多 16 刚体 × `[dp.x, dp.y, tau, mag, side_+x, side_-x, side_+y, side_-y]`
    body_impulses: [[f64; 8]; 16],
    dt_window: f64,
    frame_seq: u64,
    epoch: u64,
    /// 可靠 `(epoch, seq)` 冲量提交队列：防止高帧率丢批或同批次被重复消费。
    impulse_queue: std::collections::VecDeque<MatterImpulseBatch>,
}

#[cfg(not(target_arch = "wasm32"))]
const GRID_BUF_U32_LEN: usize = 12436;
#[cfg(not(target_arch = "wasm32"))]
const GRID_STATS_BYTE_OFFSET: u64 = 12304 * 4;
#[cfg(not(target_arch = "wasm32"))]
const MATTER_READBACK_BYTES: u64 = 528; // 16B stats + 16 * 32B body impulses/sides (f32)

#[cfg(not(target_arch = "wasm32"))]
struct MatterViewportGpu {
    render_uni_buf: wgpu::Buffer,
    bound_src: (u64, String, String, u64),
    render_bg: Option<wgpu::BindGroup>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    iosurface_ring: Option<IosurfaceRing>,
    last_surface_id: Option<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
struct MatterWorldGpu {
    cfg: MatterConfigKey,
    gen_id: u64,
    n_particles: u32,
    grid_nx: u32,
    grid_ny: u32,
    cell_w: f32,
    cell_h: f32,
    max_sigma: f32,
    bounds: [f32; 4],
    frame_seed: u32,
    uniform_buf: wgpu::Buffer,
    render_uni_buf: wgpu::Buffer,
    part_a: wgpu::Buffer,
    #[allow(dead_code)]
    part_b: wgpu::Buffer,
    sp_ab: wgpu::Buffer,
    grid_buf: wgpu::Buffer,
    species_buf: wgpu::Buffer,
    eps_mat_buf: wgpu::Buffer,
    obs_mem_buf: wgpu::Buffer,
    obs_mem_cap: usize,
    bg0: wgpu::BindGroup,
    render_bg: wgpu::BindGroup,
    staging: [Arc<wgpu::Buffer>; 2],
    in_flight: [Arc<AtomicBool>; 2],
    next_slot: usize,
    seq: u64,
    latest: Arc<Mutex<MatterTelemetryLatest>>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    iosurface_ring: Option<IosurfaceRing>,
    last_surface_id: Option<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
struct MatterPipelines {
    clear_grid: wgpu::ComputePipeline,
    clear_stats: wgpu::ComputePipeline,
    count_cells: wgpu::ComputePipeline,
    prefix_sum_blocks: wgpu::ComputePipeline,
    prefix_sum_top: wgpu::ComputePipeline,
    add_block_offsets: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    integrate: wgpu::ComputePipeline,
    render: wgpu::RenderPipeline,
    render_bonds: wgpu::RenderPipeline,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct MatterGpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl0: wgpu::BindGroupLayout,
    render_bgl: wgpu::BindGroupLayout,
    pipes: MatterPipelines,
    worlds: Mutex<HashMap<(u64, String, String), MatterWorldGpu>>,
    viewports: Mutex<HashMap<(u64, String, String), MatterViewportGpu>>,
}

#[cfg(not(target_arch = "wasm32"))]
static MATTER_GPU: OnceLock<Option<MatterGpuEngine>> = OnceLock::new();

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn matter_gpu() -> Option<&'static MatterGpuEngine> {
    MATTER_GPU.get_or_init(MatterGpuEngine::init).as_ref()
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn matter_gpu_if_initialized() -> Option<&'static MatterGpuEngine> {
    MATTER_GPU.get().and_then(|o| o.as_ref())
}

#[cfg(not(target_arch = "wasm32"))]
fn bgl_uni(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn bgl_stor(binding: u32, vis: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_obs_list(list: &[(SimObstacleSpec, u32, [f32; 2], f32)]) -> Vec<GpuObstacle> {
    let mut out = Vec::with_capacity(list.len());
    for (obs, mask, vel, mass) in list {
        match obs {
            SimObstacleSpec::Circle { center, radius } => {
                out.push(GpuObstacle {
                    meta: [0, 0, 0, *mask],
                    a: [center[0] as f32, center[1] as f32, *radius as f32, *mass],
                    b: [0.0, 0.0, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Rect {
                center,
                width,
                height,
                rot,
            } => {
                out.push(GpuObstacle {
                    meta: [1, 0, 0, *mask],
                    a: [
                        center[0] as f32,
                        center[1] as f32,
                        (*width * 0.5) as f32,
                        (*height * 0.5) as f32,
                    ],
                    b: [rot.cos() as f32, rot.sin() as f32, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Segment { a, b, thickness } => {
                out.push(GpuObstacle {
                    meta: [2, 0, 0, *mask],
                    a: [a[0] as f32, a[1] as f32, b[0] as f32, b[1] as f32],
                    b: [(*thickness * 0.5) as f32, 0.0, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Polygon { points } if points.len() >= 3 => {
                // 2D 多边形精确分解为边界线段参与 GPU 碰撞（保持 WebGPU <= 8 storage buffers 约束）
                for idx in 0..points.len() {
                    let pa = points[idx];
                    let pb = points[(idx + 1) % points.len()];
                    out.push(GpuObstacle {
                        meta: [2, 0, 0, *mask],
                        a: [pa[0] as f32, pa[1] as f32, pb[0] as f32, pb[1] as f32],
                        b: [0.02, 0.0, vel[0], vel[1]],
                    });
                }
            }
            SimObstacleSpec::Polygon { .. } => {}
            SimObstacleSpec::Sphere { center, radius } => {
                out.push(GpuObstacle {
                    meta: [0, 0, 0, *mask],
                    a: [center[0] as f32, center[1] as f32, *radius as f32, *mass],
                    b: [0.0, 0.0, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Box3D { center, size } => {
                out.push(GpuObstacle {
                    meta: [1, 0, 0, *mask],
                    a: [
                        center[0] as f32,
                        center[1] as f32,
                        (size[0] * 0.5) as f32,
                        (size[1] * 0.5) as f32,
                    ],
                    b: [1.0, 0.0, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Cylinder {
                base1,
                base2,
                radius,
            } => {
                out.push(GpuObstacle {
                    meta: [0, 0, 0, *mask],
                    a: [
                        (0.5 * (base1[0] + base2[0])) as f32,
                        (0.5 * (base1[1] + base2[1])) as f32,
                        *radius as f32,
                        *mass,
                    ],
                    b: [0.0, 0.0, vel[0], vel[1]],
                });
            }
            SimObstacleSpec::Plane { .. } => {}
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
impl MatterGpuEngine {
    fn init() -> Option<Self> {
        let core = crate::gpu_surface::gpu_core()?;
        let device = core.device.clone();
        let queue = core.queue.clone();

        let compute_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim_matter_compute.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sim_matter_compute.wgsl").into()),
        });
        let render_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sim_matter_render.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sim_matter_render.wgsl").into()),
        });

        let bgl0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matter-bgl0"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::COMPUTE),
                bgl_stor(1, wgpu::ShaderStages::COMPUTE, false),
                bgl_stor(2, wgpu::ShaderStages::COMPUTE, false),
                bgl_stor(3, wgpu::ShaderStages::COMPUTE, false),
                bgl_stor(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_stor(5, wgpu::ShaderStages::COMPUTE, true),
                bgl_stor(6, wgpu::ShaderStages::COMPUTE, true),
                bgl_stor(7, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matter-render-bgl"),
            entries: &[
                bgl_uni(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_stor(1, wgpu::ShaderStages::VERTEX, true),
                bgl_stor(2, wgpu::ShaderStages::VERTEX, true),
                bgl_stor(3, wgpu::ShaderStages::VERTEX, true),
                bgl_stor(4, wgpu::ShaderStages::VERTEX, true),
            ],
        });

        let compute_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matter-compute-pl"),
            bind_group_layouts: &[Some(&bgl0)],
            immediate_size: 0,
        });
        let render_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matter-render-pl"),
            bind_group_layouts: &[Some(&render_bgl)],
            immediate_size: 0,
        });
        let mk_c = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&compute_pl),
                module: &compute_sm,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        let target_format = wgpu::TextureFormat::Bgra8Unorm;
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let target_format = wgpu::TextureFormat::Rgba8Unorm;

        let render = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("matter-render"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_sm,
                entry_point: Some("vs_matter"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_sm,
                entry_point: Some("fs_matter"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let render_bonds = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("matter-render-bonds"),
            layout: Some(&render_pl),
            vertex: wgpu::VertexState {
                module: &render_sm,
                entry_point: Some("vs_bond"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &render_sm,
                entry_point: Some("fs_bond"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let pipes = MatterPipelines {
            clear_grid: mk_c("matter_clear_grid"),
            clear_stats: mk_c("matter_clear_stats"),
            count_cells: mk_c("matter_count_cells"),
            prefix_sum_blocks: mk_c("matter_prefix_sum_blocks"),
            prefix_sum_top: mk_c("matter_prefix_sum_top"),
            add_block_offsets: mk_c("matter_add_block_offsets"),
            scatter: mk_c("matter_scatter"),
            integrate: mk_c("matter_integrate"),
            render,
            render_bonds,
        };

        Some(Self {
            device,
            queue,
            bgl0,
            render_bgl,
            pipes,
            worlds: Mutex::new(HashMap::new()),
            viewports: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn poll_async_readbacks(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    pub(crate) fn release_owner(&self, owner_id: u64) {
        if let Ok(mut map) = self.worlds.lock() {
            map.retain(|(oid, _, _), _| *oid != owner_id);
        }
        if let Ok(mut map) = self.viewports.lock() {
            map.retain(|(oid, _, _), _| *oid != owner_id);
        }
    }

    pub(crate) fn reset_view(&self, owner_id: u64, view_id: &str) {
        if let Ok(mut map) = self.worlds.lock() {
            map.retain(|(oid, vid, _), _| *oid != owner_id || vid != view_id);
        }
        if let Ok(mut map) = self.viewports.lock() {
            map.retain(|(oid, vid, _), _| *oid != owner_id || vid != view_id);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn retain_view(&self, owner_id: u64, view_id: &str, active_node_ids: &[String]) {
        if let Ok(mut map) = self.worlds.lock() {
            map.retain(|(oid, vid, nid), _| {
                *oid != owner_id || vid != view_id || active_node_ids.iter().any(|a| a == nid)
            });
        }
        if let Ok(mut map) = self.viewports.lock() {
            map.retain(|(oid, vid, nid), _| {
                *oid != owner_id || vid != view_id || active_node_ids.iter().any(|a| a == nid)
            });
        }
    }

    /// M4 同源多视口零拷贝投影：复用主世界 GPU 粒子与空间哈希缓冲，按副视口 `uv_rect` 直出至独立 IOSurfaceRing，
    /// 并支持在微观视窗中开启 120fps GPU 空间哈希近邻键合（`draw_bonds=true`）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_world_for_viewport(
        &self,
        owner_id: u64,
        src_view_id: &str,
        src_node_id: &str,
        dst_view_id: &str,
        dst_node_id: &str,
        draw_bonds: bool,
        radius_scale: f32,
        opacity: f64,
        is_light: bool,
        uv_rect: [f32; 4],
        out_w: u32,
        out_h: u32,
    ) -> Option<u32> {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (
                owner_id,
                src_view_id,
                src_node_id,
                dst_view_id,
                dst_node_id,
                draw_bonds,
                radius_scale,
                opacity,
                is_light,
                uv_rect,
                out_w,
                out_h,
            );
            return None;
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            if out_w < 8 || out_h < 8 {
                return None;
            }
            let worlds = self.worlds.lock().ok()?;
            let src_key = (owner_id, src_view_id.to_owned(), src_node_id.to_owned());
            let world = worlds.get(&src_key)?;
            let mut vps = self.viewports.lock().ok()?;
            let dst_key = (owner_id, dst_view_id.to_owned(), dst_node_id.to_owned());
            let vp = vps.entry(dst_key).or_insert_with(|| {
                let render_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matter-vp-render-uni"),
                    size: std::mem::size_of::<MatterRenderUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                MatterViewportGpu {
                    render_uni_buf,
                    bound_src: (0, String::new(), String::new(), 0),
                    render_bg: None,
                    iosurface_ring: None,
                    last_surface_id: None,
                }
            });
            let src_sig = (
                owner_id,
                src_view_id.to_owned(),
                src_node_id.to_owned(),
                world.gen_id,
            );
            if vp.render_bg.is_none() || vp.bound_src != src_sig {
                vp.render_bg = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("matter-vp-render-bg"),
                    layout: &self.render_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: vp.render_uni_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: world.part_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: world.sp_ab.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: world.species_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: world.grid_buf.as_entire_binding(),
                        },
                    ],
                }));
                vp.bound_src = src_sig;
            }

            let r_uni = MatterRenderUniforms {
                bounds: world.bounds,
                uv_rect,
                style: [
                    opacity.clamp(0.0, 1.0) as f32,
                    radius_scale.clamp(0.4, 2.2),
                    if is_light { 1.0 } else { 0.0 },
                    out_w as f32 / out_h.max(1) as f32,
                ],
                grid_info: [
                    world.grid_nx as f32,
                    world.grid_ny as f32,
                    world.cell_w,
                    world.cell_h,
                ],
                bond_cfg: [
                    if draw_bonds { 1.0 } else { 0.0 },
                    crate::sim_matter_law::BOND_DIST_MULT as f32,
                    world.max_sigma * 0.16,
                    world.n_particles as f32,
                ],
            };
            self.queue
                .write_buffer(&vp.render_uni_buf, 0, bytemuck::bytes_of(&r_uni));

            let ring = vp
                .iosurface_ring
                .get_or_insert_with(|| IosurfaceRing::new(out_w, out_h));
            if ring.width != out_w || ring.height != out_h {
                *ring = IosurfaceRing::new(out_w, out_h);
            }
            let slot_idx = ring.acquire(&self.device)?;
            let target_view = &ring.slots[slot_idx].view;
            let surface_id = ring.slots[slot_idx].id;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sim-matter-vp-project"),
                });
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sim-matter-vp-render"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    ..Default::default()
                });
                if world.n_particles > 0
                    && let Some(ref rbg) = vp.render_bg
                {
                    rp.set_bind_group(0, rbg, &[]);
                    if draw_bonds {
                        rp.set_pipeline(&self.pipes.render_bonds);
                        rp.draw(0..36, 0..world.n_particles);
                    }
                    rp.set_pipeline(&self.pipes.render);
                    rp.draw(0..6, 0..world.n_particles);
                }
            }
            self.queue.submit(Some(encoder.finish()));
            ring.last_id = Some(surface_id);
            vp.last_surface_id = Some(surface_id);
            Some(surface_id)
        }
    }

    #[allow(dead_code)]
    pub(crate) fn sample_pressure_async(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(u64, f64, f64)> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let map = self.worlds.lock().ok()?;
        let state = map.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        let guard = state.latest.lock().ok()?;
        Some((guard.frame_seq, guard.pressure, guard.temperature))
    }

    #[allow(dead_code)]
    pub(crate) fn sample_body_impulses_async(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(u64, [[f64; 8]; 16], f64)> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let map = self.worlds.lock().ok()?;
        let state = map.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        let guard = state.latest.lock().ok()?;
        Some((guard.frame_seq, guard.body_impulses, guard.dt_window))
    }

    /// 排空并一次性消费全部已回读的 `(epoch, seq)` 刚体冲量批次（保证零丢批、零重复提交）。
    pub(crate) fn drain_body_impulse_batches(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Vec<MatterImpulseBatch> {
        let _ = self.device.poll(wgpu::PollType::Poll);
        let Ok(map) = self.worlds.lock() else {
            return Vec::new();
        };
        let Some(state) = map.get(&(owner_id, view_id.to_owned(), node_id.to_owned())) else {
            return Vec::new();
        };
        let Ok(mut guard) = state.latest.lock() else {
            return Vec::new();
        };
        guard.impulse_queue.drain(..).collect()
    }

    /// 释放指定 GPU 粒子世界状态（供 epoch 重置与测试隔离调用）。
    pub(crate) fn drop_world(&self, owner_id: u64, view_id: &str, node_id: &str) {
        if let Ok(mut map) = self.worlds.lock() {
            map.remove(&(owner_id, view_id.to_owned(), node_id.to_owned()));
        }
    }

    /// 推进 1 个无头 GPU 步并通过显式同步围栏回读本次提交的精确 `(epoch, seq)` 刚体冲量批次。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_matter_and_readback_sync(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
        bounds: [f64; 4],
        count: u32,
        temperature: f64,
        gravity: [f64; 2],
        grav_const: f64,
        coulomb_const: f64,
        restitution: f64,
        ensemble: crate::sim_matter_law::EnsembleMode,
        species: &[SimMatterSpecies],
        eps_mat: &[f64],
        obstacles: &[SimObstacleSpec],
        obstacle_masses: &[f64],
        fills: &[SimMatterFill],
        membranes: &[SimMatterMembrane],
        bodies: &[MatterCoupledBody],
        body_vels: &[[f64; 2]],
        speed_scale: f64,
        reset_token: i64,
        dt_sec: f64,
    ) -> Option<MatterImpulseBatch> {
        self.step_matter(
            owner_id,
            view_id,
            node_id,
            bounds,
            count,
            temperature,
            gravity,
            grav_const,
            coulomb_const,
            restitution,
            ensemble,
            species,
            eps_mat,
            obstacles,
            obstacle_masses,
            fills,
            membranes,
            bodies,
            body_vels,
            speed_scale,
            reset_token,
            dt_sec,
            1.0,
            false,
            false,
            [0.0, 0.0, 1.0, 1.0],
            0,
            0,
        )?;
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let mut batches = self.drain_body_impulse_batches(owner_id, view_id, node_id);
        batches.pop()
    }

    #[cfg(test)]
    pub(crate) fn last_surface_for_node(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<u32> {
        self.worlds
            .lock()
            .ok()?
            .get(&(owner_id, view_id.to_owned(), node_id.to_owned()))
            .and_then(|s| s.last_surface_id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_matter(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
        bounds: [f64; 4],
        count: u32,
        temperature: f64,
        gravity: [f64; 2],
        grav_const: f64,
        coulomb_const: f64,
        restitution: f64,
        ensemble: crate::sim_matter_law::EnsembleMode,
        species: &[SimMatterSpecies],
        eps_mat: &[f64],
        obstacles: &[SimObstacleSpec],
        obstacle_masses: &[f64],
        fills: &[SimMatterFill],
        membranes: &[SimMatterMembrane],
        bodies: &[MatterCoupledBody],
        body_vels: &[[f64; 2]],
        speed_scale: f64,
        reset_token: i64,
        dt_sec: f64,
        opacity: f64,
        is_light: bool,
        draw_bonds: bool,
        uv_rect: [f32; 4],
        out_w: u32,
        out_h: u32,
    ) -> Option<u32> {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (
                owner_id,
                view_id,
                node_id,
                bounds,
                count,
                temperature,
                gravity,
                grav_const,
                coulomb_const,
                restitution,
                ensemble,
                species,
                eps_mat,
                obstacles,
                obstacle_masses,
                fills,
                membranes,
                bodies,
                body_vels,
                speed_scale,
                reset_token,
                dt_sec,
                opacity,
                is_light,
                draw_bonds,
                uv_rect,
                out_w,
                out_h,
            );
            return None;
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let do_render = out_w >= 8 && out_h >= 8;
            let sp_list = default_species_list(species);
            let eps_full = default_eps_mat(&sp_list, eps_mat);
            let n_sp = sp_list.len().max(1);
            let max_sigma = sp_list.iter().fold(0.05_f64, |a, s| a.max(s.sigma));
            let w_world = (bounds[1] - bounds[0]).abs().max(0.1);
            let h_world = (bounds[3] - bounds[2]).abs().max(0.1);
            let min_cell = (max_sigma * 2.55).max(0.05);
            let mut grid_nx = ((w_world / min_cell).floor() as u32).clamp(4, 64);
            let mut grid_ny = ((h_world / min_cell).floor() as u32).clamp(4, 64);
            while (grid_nx as usize) * (grid_ny as usize) > MAX_GRID_CELLS {
                if grid_nx >= grid_ny {
                    grid_nx = (grid_nx - 1).max(4);
                } else {
                    grid_ny = (grid_ny - 1).max(4);
                }
            }
            let cell_w = (w_world / grid_nx as f64) as f32;
            let cell_h = (h_world / grid_ny as f64) as f32;

            let cfg = MatterConfigKey {
                count: count.clamp(1, MAX_MATTER_PARTICLES as u32),
                bounds_bits: bounds.map(f64::to_bits),
                n_species: n_sp,
                n_fills: fills.len(),
                reset_token,
            };

            let obs_pairs: Vec<(SimObstacleSpec, u32, [f32; 2], f32)> = obstacles
                .iter()
                .enumerate()
                .map(|(idx, o)| {
                    (
                        o.clone(),
                        0_u32,
                        [0.0, 0.0],
                        obstacle_masses.get(idx).copied().unwrap_or(0.0) as f32,
                    )
                })
                .collect();
            let mut gpu_obs_mem = pack_obs_list(&obs_pairs);
            let n_obs_u32 = gpu_obs_mem.len() as u32;

            let mut mem_pairs = Vec::with_capacity(membranes.len());
            for m in membranes {
                let mut mask = 0_u32;
                for &s in &m.allow_species {
                    if s < 31 {
                        mask |= 1_u32 << s;
                    }
                }
                mem_pairs.push((m.obstacle.clone(), mask, [0.0, 0.0], 0.0_f32));
            }
            let gpu_mems = pack_obs_list(&mem_pairs);
            let n_mem_u32 = gpu_mems.len() as u32;
            gpu_obs_mem.extend(gpu_mems);

            let mut body_pairs = Vec::new();
            for (bi, body) in bodies.iter().take(16).enumerate() {
                let bv = body_vels.get(bi).copied().unwrap_or([0.0, 0.0]);
                let bv32 = [bv[0] as f32, bv[1] as f32];
                for bo in &body.obstacles {
                    body_pairs.push((bo.clone(), 0x8000_0000 | (bi as u32), bv32, 0.0_f32));
                }
            }
            let gpu_bodies = pack_obs_list(&body_pairs);
            let n_body_obs_u32 = gpu_bodies.len() as u32;
            gpu_obs_mem.extend(gpu_bodies);

            let gpu_sp: Vec<GpuSpecies> = sp_list
                .iter()
                .map(|s| GpuSpecies {
                    params: [
                        s.sigma as f32,
                        s.eps as f32,
                        s.mass.max(0.05) as f32,
                        (1.0 / s.mass.max(0.05)) as f32,
                    ],
                    color: [
                        s.color.r as f32,
                        s.color.g as f32,
                        s.color.b as f32,
                        s.color.a as f32,
                    ],
                    extra: [s.charge as f32, 0.0, 0.0, 0.0],
                })
                .collect();
            let gpu_eps: Vec<f32> = eps_full.iter().map(|&v| v as f32).collect();

            let mut map = self.worlds.lock().ok()?;
            let key = (owner_id, view_id.to_owned(), node_id.to_owned());
            let need_rebuild = match map.get(&key) {
                Some(s) => s.cfg != cfg || s.obs_mem_cap < gpu_obs_mem.len().max(4),
                None => true,
            };

            if need_rebuild {
                let mut init_obs = obstacles.to_vec();
                for body in bodies {
                    init_obs.extend(body.obstacles.iter().cloned());
                }
                let (init_pos, mut init_vel, init_sp) = build_initial_matter_soa(
                    bounds,
                    grav_const,
                    coulomb_const,
                    cfg.count,
                    temperature,
                    &sp_list,
                    &init_obs,
                    fills,
                    membranes,
                    reset_token,
                );
                // 若开启万有引力且存在显式 mass > 0 主天体，赋予精确 2D 开普勒切向初速度（与 CPU / 3D GPU 严格同源）
                if grav_const > 0.0 {
                    let primary = obstacles
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, o)| {
                            central_attractor_mu(
                                o,
                                obstacle_masses.get(idx).copied().unwrap_or(0.0),
                            )
                        })
                        .max_by(|a, b| a.2.total_cmp(&b.2));
                    if let Some((ac, a_rad, a_mass)) = primary {
                        let a_mu = a_mass * grav_const;
                        let soft_c = (0.55 * a_rad).max(crate::sim_matter_law::ATTRACTOR_SOFT_MIN);
                        for (p, v) in init_pos.iter().zip(init_vel.iter_mut()) {
                            let dx = p[0] as f64 - ac[0];
                            let dy = p[1] as f64 - ac[1];
                            let r = dx.hypot(dy).max(a_rad * 1.15);
                            let v_kep =
                                (a_mu * r * r / (r * r + soft_c * soft_c).powf(1.5)).sqrt() * 0.96;
                            let tx = -dy / r.max(1e-4);
                            let ty = dx / r.max(1e-4);
                            v[0] = (tx * v_kep + v[0] as f64 * 0.16) as f32;
                            v[1] = (ty * v_kep + v[1] as f64 * 0.16) as f32;
                        }
                    }
                }
                let n_p = init_pos.len().max(1);
                let obs_mem_cap = gpu_obs_mem.len().max(4);
                let part_bytes = (n_p * 16) as u64;
                let sp_ab_bytes = (n_p * 2 * 4) as u64;
                let mk_rw = |lbl: &str, size: u64| {
                    self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(lbl),
                        size: size.max(16),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    })
                };
                let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matter-uni"),
                    size: std::mem::size_of::<MatterUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let render_uni_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matter-render-uni"),
                    size: std::mem::size_of::<MatterRenderUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let part_a = mk_rw("matter-part-a", part_bytes);
                let part_b = mk_rw("matter-part-b", part_bytes);
                let sp_ab = mk_rw("matter-sp-ab", sp_ab_bytes);
                let grid_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matter-grid-stats"),
                    size: (GRID_BUF_U32_LEN * 4) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let species_buf = mk_rw(
                    "matter-species",
                    (n_sp.max(1) * std::mem::size_of::<GpuSpecies>()) as u64,
                );
                let eps_mat_buf = mk_rw("matter-eps-mat", ((n_sp * n_sp).max(4) * 4) as u64);
                let obs_mem_buf = mk_rw(
                    "matter-obs-mem",
                    (obs_mem_cap * std::mem::size_of::<GpuObstacle>()) as u64,
                );

                if !init_pos.is_empty() {
                    let packed_pv: Vec<[f32; 4]> = init_pos
                        .iter()
                        .zip(init_vel.iter())
                        .map(|(p, v)| [p[0], p[1], v[0], v[1]])
                        .collect();
                    let mut packed_sp = vec![0_u32; init_sp.len() * 2];
                    packed_sp[..init_sp.len()].copy_from_slice(&init_sp);
                    self.queue
                        .write_buffer(&part_a, 0, bytemuck::cast_slice(&packed_pv));
                    self.queue
                        .write_buffer(&sp_ab, 0, bytemuck::cast_slice(&packed_sp));
                }

                let bg0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("matter-bg0"),
                    layout: &self.bgl0,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: part_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: part_b.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: sp_ab.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: grid_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: species_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: eps_mat_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: obs_mem_buf.as_entire_binding(),
                        },
                    ],
                });
                let render_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("matter-render-bg"),
                    layout: &self.render_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: render_uni_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: part_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sp_ab.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: species_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: grid_buf.as_entire_binding(),
                        },
                    ],
                });
                let mk_st = |lbl: &str| {
                    Arc::new(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(lbl),
                        size: MATTER_READBACK_BYTES,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }))
                };
                map.insert(
                    key.clone(),
                    MatterWorldGpu {
                        cfg,
                        gen_id: NEXT_MATTER_SEQ.fetch_add(1, Ordering::Relaxed),
                        n_particles: init_pos.len() as u32,
                        grid_nx,
                        grid_ny,
                        cell_w,
                        cell_h,
                        max_sigma: max_sigma as f32,
                        bounds: [
                            bounds[0] as f32,
                            bounds[1] as f32,
                            bounds[2] as f32,
                            bounds[3] as f32,
                        ],
                        frame_seed: 1,
                        uniform_buf,
                        render_uni_buf,
                        part_a,
                        part_b,
                        sp_ab,
                        grid_buf,
                        species_buf,
                        eps_mat_buf,
                        obs_mem_buf,
                        obs_mem_cap,
                        bg0,
                        render_bg,
                        staging: [mk_st("matter-st-0"), mk_st("matter-st-1")],
                        in_flight: [
                            Arc::new(AtomicBool::new(false)),
                            Arc::new(AtomicBool::new(false)),
                        ],
                        next_slot: 0,
                        seq: 0,
                        latest: Arc::new(Mutex::new(MatterTelemetryLatest::default())),
                        iosurface_ring: None,
                        last_surface_id: None,
                    },
                );
            }

            let state = map.get_mut(&key)?;
            state.grid_nx = grid_nx;
            state.grid_ny = grid_ny;
            state.cell_w = cell_w;
            state.cell_h = cell_h;
            state.max_sigma = max_sigma as f32;
            state.bounds = [
                bounds[0] as f32,
                bounds[1] as f32,
                bounds[2] as f32,
                bounds[3] as f32,
            ];
            state.frame_seed = state.frame_seed.wrapping_add(1);
            let n_p = state.n_particles;
            let n_cells = grid_nx * grid_ny;
            let n_blocks = (n_cells + SCAN_WG as u32 - 1) / SCAN_WG as u32;
            let (substeps_u32, sub_dt_f64, dt_total) =
                crate::sim_matter_law::substeps_and_dt(dt_sec, speed_scale);
            let substeps = substeps_u32 as usize;
            let sub_dt = sub_dt_f64 as f32;

            let n_bodies_u32 = bodies.len().min(16) as u32;
            let soft_len = crate::sim_matter_law::long_range_softening(max_sigma) as f32;
            let wall_rest = crate::sim_matter_law::wall_restitution(restitution) as f32;
            let thermo_alpha = crate::sim_matter_law::thermostat_alpha(ensemble, sub_dt_f64) as f32;
            let uni = MatterUniforms {
                dims: [n_p, grid_nx, grid_ny, n_sp as u32],
                counts: [
                    (n_obs_u32 & 0xFFFF) | ((n_body_obs_u32 & 0xFFFF) << 16),
                    (n_mem_u32 & 0xFFFF) | ((n_bodies_u32 & 0xFFFF) << 16),
                    n_blocks,
                    state.frame_seed,
                ],
                bounds: [
                    bounds[0] as f32,
                    bounds[1] as f32,
                    bounds[2] as f32,
                    bounds[3] as f32,
                ],
                phys0: [
                    sub_dt,
                    temperature.max(crate::sim_matter_law::MIN_TEMPERATURE) as f32,
                    gravity[0] as f32,
                    gravity[1] as f32,
                ],
                phys1: [cell_w, cell_h, max_sigma as f32, thermo_alpha],
                phys2: [
                    grav_const as f32,
                    coulomb_const as f32,
                    wall_rest,
                    soft_len * soft_len,
                ],
            };
            self.queue
                .write_buffer(&state.uniform_buf, 0, bytemuck::bytes_of(&uni));
            if do_render {
                let r_uni = MatterRenderUniforms {
                    bounds: [
                        bounds[0] as f32,
                        bounds[1] as f32,
                        bounds[2] as f32,
                        bounds[3] as f32,
                    ],
                    uv_rect,
                    style: [
                        opacity.clamp(0.0, 1.0) as f32,
                        1.0,
                        if is_light { 1.0 } else { 0.0 },
                        (out_w as f32 / out_h.max(1) as f32),
                    ],
                    grid_info: [grid_nx as f32, grid_ny as f32, cell_w, cell_h],
                    bond_cfg: [
                        if draw_bonds { 1.0 } else { 0.0 },
                        crate::sim_matter_law::BOND_DIST_MULT as f32,
                        max_sigma as f32 * 0.16,
                        n_p as f32,
                    ],
                };
                self.queue
                    .write_buffer(&state.render_uni_buf, 0, bytemuck::bytes_of(&r_uni));
            }
            self.queue
                .write_buffer(&state.species_buf, 0, bytemuck::cast_slice(&gpu_sp));
            self.queue
                .write_buffer(&state.eps_mat_buf, 0, bytemuck::cast_slice(&gpu_eps));
            if !gpu_obs_mem.is_empty() {
                self.queue
                    .write_buffer(&state.obs_mem_buf, 0, bytemuck::cast_slice(&gpu_obs_mem));
            }

            let wg_p = (n_p + SCAN_WG as u32 - 1) / SCAN_WG as u32;
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("sim-matter-gpu"),
                });
            if substeps > 0 && n_p > 0 {
                let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sim-matter-compute"),
                    timestamp_writes: None,
                });
                cp.set_bind_group(0, &state.bg0, &[]);
                cp.set_pipeline(&self.pipes.clear_stats);
                cp.dispatch_workgroups(1, 1, 1);

                for _ in 0..substeps {
                    cp.set_pipeline(&self.pipes.clear_grid);
                    cp.dispatch_workgroups(n_blocks, 1, 1);
                    cp.set_pipeline(&self.pipes.count_cells);
                    cp.dispatch_workgroups(wg_p, 1, 1);
                    cp.set_pipeline(&self.pipes.prefix_sum_blocks);
                    cp.dispatch_workgroups(n_blocks, 1, 1);
                    cp.set_pipeline(&self.pipes.prefix_sum_top);
                    cp.dispatch_workgroups(1, 1, 1);
                    cp.set_pipeline(&self.pipes.add_block_offsets);
                    cp.dispatch_workgroups(n_blocks, 1, 1);
                    cp.set_pipeline(&self.pipes.scatter);
                    cp.dispatch_workgroups(wg_p, 1, 1);
                    cp.set_pipeline(&self.pipes.integrate);
                    cp.dispatch_workgroups(wg_p, 1, 1);
                }
            }

            // 可靠 2-Slot 528B 压强 + 16 刚体 4 面法向冲量/力矩统计回读：
            // 当两枚 staging 槽均在飞时先显式等待 1 次设备轮询（背压），严禁静默丢弃含刚体冲量的批次。
            let st_slot = state.next_slot & 1;
            if substeps > 0 && state.in_flight[st_slot].load(Ordering::Acquire) {
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            }
            let do_readback = substeps > 0 && !state.in_flight[st_slot].load(Ordering::Acquire);
            let cur_epoch = reset_token.max(0) as u64;
            if do_readback {
                state.in_flight[st_slot].store(true, Ordering::Release);
                state.next_slot = (st_slot + 1) & 1;
                state.seq = NEXT_MATTER_SEQ.fetch_add(1, Ordering::Relaxed);
                encoder.copy_buffer_to_buffer(
                    &state.grid_buf,
                    GRID_STATS_BYTE_OFFSET,
                    &state.staging[st_slot],
                    0,
                    MATTER_READBACK_BYTES,
                );
            }

            let surface_id = if do_render {
                let ring = state
                    .iosurface_ring
                    .get_or_insert_with(|| IosurfaceRing::new(out_w, out_h));
                if ring.width != out_w || ring.height != out_h {
                    *ring = IosurfaceRing::new(out_w, out_h);
                }
                let slot_idx = ring.acquire(&self.device)?;
                let target_view = &ring.slots[slot_idx].view;
                let sid = ring.slots[slot_idx].id;
                {
                    let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sim-matter-render"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    });
                    if n_p > 0 {
                        rp.set_bind_group(0, &state.render_bg, &[]);
                        if draw_bonds {
                            rp.set_pipeline(&self.pipes.render_bonds);
                            rp.draw(0..36, 0..n_p);
                        }
                        rp.set_pipeline(&self.pipes.render);
                        rp.draw(0..6, 0..n_p);
                    }
                }
                ring.last_id = Some(sid);
                state.last_surface_id = Some(sid);
                sid
            } else {
                0
            };

            self.queue.submit(Some(encoder.finish()));

            if do_readback {
                let staging = state.staging[st_slot].clone();
                let staging_cb = staging.clone();
                let in_flight = state.in_flight[st_slot].clone();
                let latest = state.latest.clone();
                let seq = state.seq;
                let perim = 2.0 * (w_world + h_world);
                let dt_win = dt_total.max(1e-4);
                let n_tot = (n_p as f64 * substeps as f64).max(1.0);
                staging.slice(0..MATTER_READBACK_BYTES).map_async(
                    wgpu::MapMode::Read,
                    move |res| {
                        if res.is_ok() {
                            let mapped = staging_cb
                                .slice(0..MATTER_READBACK_BYTES)
                                .get_mapped_range();
                            let vals: &[u32] = bytemuck::cast_slice(&mapped);
                            let imp = vals[0] as f64 / 1000.0;
                            let ke_sum = vals[1] as f64 / 1000.0;
                            let p_inst = imp / (perim * dt_win);
                            let t_inst = ke_sum / n_tot;
                            let mut b_imps = [[0.0_f64; 8]; 16];
                            for b in 0..16 {
                                let base = 4 + b * 8;
                                if base + 7 < vals.len() {
                                    for c in 0..8 {
                                        b_imps[b][c] = f32::from_bits(vals[base + c]) as f64;
                                    }
                                }
                            }
                            if let Ok(mut g) = latest.lock() {
                                if g.epoch != cur_epoch {
                                    g.impulse_queue.clear();
                                    g.epoch = cur_epoch;
                                }
                                g.frame_seq = seq;
                                g.pressure = if g.pressure == 0.0 {
                                    p_inst
                                } else {
                                    g.pressure * 0.85 + p_inst * 0.15
                                };
                                g.temperature = t_inst;
                                g.body_impulses = b_imps;
                                g.dt_window = dt_win;
                                if g.impulse_queue.len() >= 64 {
                                    g.impulse_queue.pop_front();
                                }
                                g.impulse_queue.push_back(MatterImpulseBatch {
                                    epoch: cur_epoch,
                                    seq,
                                    pressure: p_inst,
                                    temperature: t_inst,
                                    body_impulses: b_imps,
                                    dt_window: dt_win,
                                });
                            }
                            drop(mapped);
                            staging_cb.unmap();
                        }
                        in_flight.store(false, Ordering::Release);
                    },
                );
                let _ = self.device.poll(wgpu::PollType::Poll);
            }

            Some(surface_id)
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub(crate) fn readback_state_sync(
        &self,
        owner_id: u64,
        view_id: &str,
        node_id: &str,
    ) -> Option<(Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<u32>)> {
        let map = self.worlds.lock().ok()?;
        let state = map.get(&(owner_id, view_id.to_owned(), node_id.to_owned()))?;
        let n = state.n_particles as usize;
        let part_bytes = (n * 16) as u64;
        let sp_bytes = (n * 4) as u64;
        let st_part = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matter-test-st-part"),
            size: part_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_sp = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("matter-test-st-sp"),
            size: sp_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("matter-test-readback"),
            });
        enc.copy_buffer_to_buffer(&state.part_a, 0, &st_part, 0, part_bytes);
        enc.copy_buffer_to_buffer(&state.sp_ab, 0, &st_sp, 0, sp_bytes);
        self.queue.submit(Some(enc.finish()));
        drop(map);

        let (tx1, rx1) = std::sync::mpsc::channel();
        st_part.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        let (tx2, rx2) = std::sync::mpsc::channel();
        st_sp.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx1.recv().ok()?.ok()?;
        rx2.recv().ok()?.ok()?;

        let mp = st_part.slice(..).get_mapped_range();
        let ms = st_sp.slice(..).get_mapped_range();
        let pv: &[[f32; 4]] = bytemuck::cast_slice(&mp);
        let sp: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&ms).to_vec();
        let pos: Vec<[f64; 2]> = pv.iter().map(|q| [q[0] as f64, q[1] as f64]).collect();
        let vel: Vec<[f64; 2]> = pv.iter().map(|q| [q[2] as f64, q[3] as f64]).collect();
        drop(mp);
        drop(ms);
        st_part.unmap();
        st_sp.unmap();
        Some((pos, vel, sp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinetic_ideal_gas_pressure_matches_pv_equals_nkt_within_5_percent() {
        let bounds = [-3.0, 3.0, -2.0, 2.0];
        let area = 6.0 * 4.0;
        let n_particles = 140_u32;
        let temperature = 2.5_f64;
        // 极小分子直径近似点粒子理想气体（排除体积修正 < 1%）
        let species = vec![SimMatterSpecies {
            name: "He".to_owned(),
            sigma: 0.04,
            eps: 0.1,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.2, 0.6, 0.9, 1.0),
        }];
        let mut sim = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            n_particles,
            temperature,
            &species,
            &[0.1],
            &[],
            &[],
            &[],
            0,
        );
        // 孤立容器微正则系综（NVE），检验理想气体状态方程 PV/(NkT) 与能量守恒
        sim.ensemble = crate::sim_matter_law::EnsembleMode::Nve;
        // 演化 12.0s（720 帧，后 10s 采样）消除 N=140 有限样本壁撞泊松涨落
        let mut p_accum = 0.0;
        let mut t_accum = 0.0;
        let mut p_samples = 0;
        for step_i in 0..720 {
            sim.step(
                1.0 / 60.0,
                &[],
                &[],
                &[],
                &[],
                temperature,
                [0.0, 0.0, 0.0],
                1.0,
                false,
            );
            if step_i >= 120 {
                p_accum += sim.sample_pressure();
                t_accum += sim.sample_temperature();
                p_samples += 1;
            }
        }
        let p_mean = p_accum / p_samples as f64;
        let t_mean = t_accum / p_samples as f64;
        let ideal_p = (n_particles as f64 * t_mean) / area;
        let ratio = p_mean / ideal_p;
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "expected PV/(NkT) within 5% of 1.0, got ratio={ratio:.4} (p_mean={p_mean:.4}, ideal={ideal_p:.4})"
        );
    }

    #[test]
    fn kinetic_3d_ideal_gas_pressure_matches_pv_equals_nkt_within_8_percent() {
        let bounds = [-2.0, 2.0, -2.0, 2.0];
        let bounds_z = [-2.0, 2.0];
        let vol = 4.0 * 4.0 * 4.0;
        let n_particles = 180_u32;
        let temperature = 2.4_f64;
        let species = vec![SimMatterSpecies {
            name: "He".to_owned(),
            sigma: 0.05,
            eps: 0.1,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.2, 0.6, 0.9, 1.0),
        }];
        let mut sim = MatterSimState::new(
            bounds,
            Some(bounds_z),
            0.0,
            0.0,
            n_particles,
            temperature,
            &species,
            &[0.1],
            &[],
            &[],
            &[],
            7,
        );
        let mut p_accum = 0.0;
        let mut p_samples = 0;
        for step_i in 0..360 {
            sim.step(
                1.0 / 60.0,
                &[],
                &[],
                &[],
                &[],
                temperature,
                [0.0, 0.0, 0.0],
                1.0,
                false,
            );
            if step_i >= 120 {
                p_accum += sim.sample_pressure();
                p_samples += 1;
            }
        }
        let p_mean = p_accum / p_samples as f64;
        let ideal_p = (n_particles as f64 * temperature) / vol;
        let ratio = p_mean / ideal_p;
        assert!(
            (ratio - 1.0).abs() < 0.08,
            "expected 3D PV/(NkT) within 8% of 1.0, got ratio={ratio:.4} (p_mean={p_mean:.4}, ideal={ideal_p:.4})"
        );
    }

    #[test]
    fn selective_membrane_passes_allowed_species_and_blocks_others() {
        let bounds = [-2.0, 2.0, -1.5, 1.5];
        let species = vec![
            SimMatterSpecies {
                name: "Water".to_owned(),
                sigma: 0.10,
                eps: 0.5,
                mass: 1.0,
                charge: 0.0,
                color: SceneColor::rgba(0.2, 0.6, 0.95, 1.0),
            },
            SimMatterSpecies {
                name: "Solute".to_owned(),
                sigma: 0.16,
                eps: 0.5,
                mass: 2.0,
                charge: 0.0,
                color: SceneColor::rgba(0.9, 0.35, 0.25, 1.0),
            },
        ];
        let mem = SimMatterMembrane {
            obstacle: SimObstacleSpec::Rect {
                center: [0.0, 0.0],
                width: 0.12,
                height: 3.0,
                rot: 0.0,
            },
            allow_species: vec![0],
        };
        let mut sim = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            2,
            1.0,
            &species,
            &[0.5, 0.5, 0.5, 0.5],
            &[],
            &[],
            &[mem.clone()],
            0,
        );
        // 手动放置 2 个向右撞向半透膜的分子：物种 0 应穿过到 x > 0，物种 1 应留在 x < 0
        sim.pos = vec![[-0.4, 0.0, 0.0], [-0.4, 0.5, 0.0]];
        sim.vel = vec![[2.5, 0.0, 0.0], [2.5, 0.0, 0.0]];
        sim.sp_id = vec![0, 1];
        for _ in 0..45 {
            sim.step(
                1.0 / 60.0,
                &[],
                &[mem.clone()],
                &[],
                &[],
                1.0,
                [0.0, 0.0, 0.0],
                1.0,
                false,
            );
        }
        assert!(
            sim.pos[0][0] > 0.2,
            "allowed species 0 must cross membrane, x={}",
            sim.pos[0][0]
        );
        assert!(
            sim.pos[1][0] < 0.0,
            "blocked species 1 must stay on left, x={}",
            sim.pos[1][0]
        );
    }

    #[test]
    fn gravity_3d_central_attractor_maintains_bounded_kepler_orbits_and_tracks_trail() {
        let bounds = [-3.5, 3.5, -3.5, 3.5];
        let bounds_z = [-2.0, 2.0];
        let bh = SimObstacleSpec::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.65,
        };
        let species = vec![SimMatterSpecies {
            name: "Plasma".to_owned(),
            sigma: 0.14,
            eps: 0.1,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.95, 0.55, 0.15, 1.0),
        }];
        let mut sim = MatterSimState::new(
            bounds,
            Some(bounds_z),
            1.0,
            0.0,
            48,
            0.35,
            &species,
            &[0.1],
            &[bh.clone()],
            &[],
            &[],
            42,
        );
        sim.set_obstacle_masses_and_init_kepler(&[bh.clone()], &[9.3]);
        // 初态必须具备非零切向角动量（开普勒较差自转）
        let l_z0: f64 = sim
            .pos
            .iter()
            .zip(sim.vel.iter())
            .map(|(p, v)| p[0] * v[1] - p[1] * v[0])
            .sum();
        assert!(
            l_z0 > 20.0,
            "gravity mode must seed Keplerian angular momentum, got Lz={l_z0}"
        );

        for _ in 0..90 {
            sim.step(
                1.0 / 60.0,
                &[bh.clone()],
                &[],
                &[],
                &[],
                0.35,
                [0.0, 0.0, 0.0],
                1.0,
                true,
            );
        }
        assert!(
            sim.tracked_trail.len() > 20,
            "tracked_trail must record orbital path"
        );
        assert!(
            sim.pos
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()),
            "all gravity particles must remain finite"
        );
        let l_z1: f64 = sim
            .pos
            .iter()
            .zip(sim.vel.iter())
            .map(|(p, v)| p[0] * v[1] - p[1] * v[0])
            .sum();
        assert!(
            l_z1 > 10.0,
            "orbital circulation must persist after 90 steps, got Lz={l_z1}"
        );
    }

    #[test]
    fn coulomb_3d_opposite_species_attract_and_like_species_repel() {
        let bounds = [-3.0, 3.0, -3.0, 3.0];
        let bounds_z = [-2.0, 2.0];
        let species = vec![
            SimMatterSpecies {
                name: "Pos".to_owned(),
                sigma: 0.12,
                eps: 0.1,
                mass: 1.0,
                charge: 1.0,
                color: SceneColor::rgba(0.9, 0.2, 0.2, 1.0),
            },
            SimMatterSpecies {
                name: "Neg".to_owned(),
                sigma: 0.12,
                eps: 0.1,
                mass: 1.0,
                charge: -1.0,
                color: SceneColor::rgba(0.2, 0.4, 0.9, 1.0),
            },
        ];
        // 异号电荷（物种 0 与物种 1）应相互吸引
        let mut sim_opp = MatterSimState::new(
            bounds,
            Some(bounds_z),
            0.0,
            1.6,
            2,
            0.02,
            &species,
            &[0.1; 4],
            &[],
            &[],
            &[],
            0,
        );
        sim_opp.ensemble = crate::sim_matter_law::EnsembleMode::Nve;
        sim_opp.pos = vec![[-0.8, 0.0, 0.0], [0.8, 0.0, 0.0]];
        sim_opp.vel = vec![[0.0; 3], [0.0; 3]];
        sim_opp.sp_id = vec![0, 1];
        for _ in 0..20 {
            sim_opp.step(1.0 / 60.0, &[], &[], &[], &[], 0.02, [0.0; 3], 1.0, false);
        }
        let d_opp = sim_opp.pos[1][0] - sim_opp.pos[0][0];
        assert!(
            d_opp < 1.55,
            "opposite charges must attract, got dist={d_opp}"
        );

        // 同号电荷（物种 0 与物种 0）应相互排斥
        let mut sim_like = sim_opp;
        sim_like.pos = vec![[-0.8, 0.0, 0.0], [0.8, 0.0, 0.0]];
        sim_like.vel = vec![[0.0; 3], [0.0; 3]];
        sim_like.sp_id = vec![0, 0];
        for _ in 0..20 {
            sim_like.step(1.0 / 60.0, &[], &[], &[], &[], 0.02, [0.0; 3], 1.0, false);
        }
        let d_like = sim_like.pos[1][0] - sim_like.pos[0][0];
        assert!(d_like > 1.65, "like charges must repel, got dist={d_like}");
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn gpu_matter_8000_particles_step_and_release_owner_cleanly() {
        let Some(gpu) = matter_gpu() else {
            return;
        };
        let owner = 901_001;
        let vid = "__test_matter_gpu__";
        gpu.release_owner(owner);
        let species = vec![
            SimMatterSpecies {
                name: "Water".to_owned(),
                sigma: 0.075,
                eps: 1.0,
                mass: 1.0,
                charge: 0.0,
                color: SceneColor::rgba(0.22, 0.56, 0.94, 1.0),
            },
            SimMatterSpecies {
                name: "Salt".to_owned(),
                sigma: 0.09,
                eps: 2.2,
                mass: 1.8,
                charge: 0.0,
                color: SceneColor::rgba(0.95, 0.55, 0.2, 1.0),
            },
        ];
        let eps_mat = vec![1.0, 1.4, 1.4, 2.2];
        for _ in 0..6 {
            let sid = gpu
                .step_matter(
                    owner,
                    vid,
                    "matter_8k",
                    [-4.0, 4.0, -2.5, 2.5],
                    8000,
                    1.2,
                    [0.0, -1.5],
                    0.0,
                    0.0,
                    1.0,
                    crate::sim_matter_law::EnsembleMode::Nvt,
                    &species,
                    &eps_mat,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    1.0,
                    0,
                    1.0 / 120.0,
                    1.0,
                    true,
                    false,
                    [0.0, 0.0, 1.0, 1.0],
                    640,
                    400,
                )
                .expect("8000-particle GPU step must produce IOSurfaceID");
            assert_ne!(sid, 0);
        }
        assert!(gpu.last_surface_for_node(owner, vid, "matter_8k").is_some());
        gpu.release_owner(owner);
        assert!(gpu.last_surface_for_node(owner, vid, "matter_8k").is_none());
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn gpu_matter_tiled_coulomb_and_gravity_step_cleanly() {
        let Some(gpu) = matter_gpu() else {
            return;
        };
        let owner = 901_003;
        let vid = "__test_matter_gpu_longrange__";
        gpu.release_owner(owner);
        let ions = vec![
            SimMatterSpecies {
                name: "Na+".to_owned(),
                sigma: 0.14,
                eps: 0.25,
                mass: 1.0,
                charge: 1.0,
                color: SceneColor::rgba(0.55, 0.25, 0.90, 1.0),
            },
            SimMatterSpecies {
                name: "Cl-".to_owned(),
                sigma: 0.16,
                eps: 0.25,
                mass: 1.5,
                charge: -1.0,
                color: SceneColor::rgba(0.15, 0.75, 0.45, 1.0),
            },
        ];
        for _ in 0..8 {
            let sid = gpu
                .step_matter(
                    owner,
                    vid,
                    "ionic_gpu",
                    [-3.5, 3.5, -2.5, 2.5],
                    600,
                    0.4,
                    [0.0, 0.0],
                    0.15, // 同时叠加微弱引力 + 强库仑静电力 + 短程排斥！
                    2.0,
                    1.0,
                    crate::sim_matter_law::EnsembleMode::default_for(0.15),
                    &ions,
                    &[0.25; 4],
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    1.0,
                    0,
                    1.0 / 60.0,
                    1.0,
                    true,
                    true,
                    [0.0, 0.0, 1.0, 1.0],
                    512,
                    384,
                )
                .expect("GPU tiled Coulomb+Gravity step must produce IOSurfaceID");
            assert_ne!(sid, 0);
        }
        gpu.release_owner(owner);
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn gpu_matter_body_f32_cas_impulse_readback_is_nonzero_and_finite() {
        let Some(gpu) = matter_gpu() else {
            return;
        };
        let owner = 901_002;
        let vid = "__test_matter_body_cas__";
        gpu.release_owner(owner);
        let species = vec![SimMatterSpecies {
            name: "Gas".to_owned(),
            sigma: 0.12,
            eps: 0.5,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.22, 0.56, 0.94, 1.0),
        }];
        let piston = MatterCoupledBody {
            center: [3.0, 2.0, 0.0],
            obstacles: vec![SimObstacleSpec::Rect {
                center: [3.0, 2.0],
                width: 5.6,
                height: 0.28,
                rot: 0.0,
            }],
            mass: 2.0,
        };
        let fill = SimMatterFill {
            obstacle: SimObstacleSpec::Rect {
                center: [3.0, 1.0],
                width: 5.2,
                height: 1.4,
                rot: 0.0,
            },
            phase: "gas".to_owned(),
            species_idx: 0,
        };
        let mut saw_impulse = false;
        for _ in 0..16 {
            let sid = gpu
                .step_matter(
                    owner,
                    vid,
                    "chamber",
                    [0.1, 5.9, 0.1, 4.1],
                    1500,
                    2.5,
                    [0.0, 0.0],
                    0.0,
                    0.0,
                    1.0,
                    crate::sim_matter_law::EnsembleMode::Nvt,
                    &species,
                    &[0.5],
                    &[],
                    &[],
                    &[fill.clone()],
                    &[],
                    &[piston.clone()],
                    &[[0.0, 0.0]],
                    1.0,
                    0,
                    1.0 / 60.0,
                    1.0,
                    true,
                    false,
                    [0.0, 0.0, 1.0, 1.0],
                    480,
                    320,
                )
                .expect("GPU matter body step must yield IOSurfaceID");
            assert_ne!(sid, 0);
            let _ = gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if let Some((_, imps, dt_w)) = gpu.sample_body_impulses_async(owner, vid, "chamber")
                && dt_w > 0.0
                && imps[0][1] > 0.0
                && imps[0][1].is_finite()
            {
                saw_impulse = true;
                break;
            }
        }
        assert!(
            saw_impulse,
            "expected positive upward f32 CAS impulse on piston from GPU"
        );
        gpu.release_owner(owner);
    }

    #[test]
    fn batch2b_trails_zero_vs_16_have_identical_physics_and_under_3_percent_diff() {
        let bounds = [-3.0, 3.0, -2.0, 2.0];
        let species = vec![SimMatterSpecies {
            name: "Ar".to_owned(),
            sigma: 0.12,
            eps: 0.8,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.25, 0.6, 0.95, 1.0),
        }];
        let mut s0 = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            160,
            1.1,
            &species,
            &[0.8],
            &[],
            &[],
            &[],
            11,
        );
        let mut s16 = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            160,
            1.1,
            &species,
            &[0.8],
            &[],
            &[],
            &[],
            11,
        );
        s0.trail_cap = 0;
        s16.trail_cap = 16;

        let (mut t0, mut p0, mut t16, mut p16) = (0.0, 0.0, 0.0, 0.0);
        let mut samples = 0;
        for step in 0..240 {
            s0.step(1.0 / 60.0, &[], &[], &[], &[], 1.1, [0.0; 3], 1.0, false);
            s16.step(1.0 / 60.0, &[], &[], &[], &[], 1.1, [0.0; 3], 1.0, false);
            if step >= 120 {
                t0 += s0.sample_temperature();
                p0 += s0.sample_pressure();
                t16 += s16.sample_temperature();
                p16 += s16.sample_pressure();
                samples += 1;
            }
        }
        t0 /= samples as f64;
        p0 /= samples as f64;
        t16 /= samples as f64;
        p16 /= samples as f64;
        assert!((t0 - t16).abs() / t0.max(1e-6) < 0.03);
        assert!((p0 - p16).abs() / p0.max(1e-6) < 0.03);
        assert_eq!(s16.trails_history.len(), 160);
        assert_eq!(s16.trails_history[0].len(), 16);
    }

    #[test]
    fn batch2b_eps_sweep_is_smooth_across_former_045_boundary() {
        let bounds = [-2.5, 2.5, -2.0, 2.0];
        let eps_grid = [0.0, 0.20, 0.40, 0.44, 0.46, 0.50, 0.75, 1.00];
        let mut pressures = Vec::new();
        let mut potentials = Vec::new();
        for &eps in &eps_grid {
            let species = vec![SimMatterSpecies {
                name: "LJ".to_owned(),
                sigma: 0.14,
                eps,
                mass: 1.0,
                charge: 0.0,
                color: SceneColor::rgba(0.3, 0.65, 0.95, 1.0),
            }];
            let mut sim = MatterSimState::new(
                bounds,
                None,
                0.0,
                0.0,
                180,
                1.0,
                &species,
                &[eps],
                &[],
                &[],
                &[],
                7,
            );
            let mut p_acc = 0.0;
            let mut u_acc = 0.0;
            let mut cnt = 0;
            for step in 0..300 {
                sim.step(1.0 / 60.0, &[], &[], &[], &[], 1.0, [0.0; 3], 1.0, false);
                if step >= 150 {
                    p_acc += sim.sample_pressure();
                    u_acc += sim.sample_potential_energy();
                    cnt += 1;
                }
            }
            pressures.push(p_acc / cnt as f64);
            potentials.push(u_acc / cnt as f64);
        }
        // 索引 3 为 eps=0.44，索引 4 为 eps=0.46；不应存在旧版 0.45 阶跃突变
        let dp_45 = (pressures[4] - pressures[3]).abs() / pressures[0].max(1e-6);
        assert!(
            dp_45 < 0.15,
            "unexpected pressure jump across eps=0.44..0.46: P={pressures:?} (dp_rel={dp_45:.4})"
        );
        // 势能随吸引强度 eps 增大总体明显降低（更负），且 0.44..0.46 之间连续平滑
        let u_span = (potentials[0] - potentials[7]).abs().max(1.0);
        let du_45 = (potentials[4] - potentials[3]).abs() / u_span;
        assert!(
            potentials[7] < potentials[0] - 5.0,
            "potential energy must decrease with stronger eps: U={potentials:?}"
        );
        assert!(
            du_45 < 0.15,
            "unexpected potential jump across eps=0.44..0.46: U={potentials:?} (du_rel={du_45:.4})"
        );
    }

    #[test]
    fn batch2b_crystal_melts_spontaneously_when_heating_015_to_180() {
        let bounds = [-2.8, 2.8, -2.1, 2.1];
        let species = vec![SimMatterSpecies {
            name: "Crystal".to_owned(),
            sigma: 0.16,
            eps: 2.2,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.25, 0.58, 0.94, 1.0),
        }];
        let fill = SimMatterFill {
            obstacle: SimObstacleSpec::Rect {
                center: [0.0, 0.0],
                width: 2.8,
                height: 2.1,
                rot: 0.0,
            },
            phase: "crystal".to_owned(),
            species_idx: 0,
        };
        let mut sim = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            200,
            0.15,
            &species,
            &[2.2],
            &[],
            &[fill],
            &[],
            3,
        );
        for _ in 0..120 {
            sim.step(1.0 / 60.0, &[], &[], &[], &[], 0.15, [0.0; 3], 1.0, false);
        }
        let pos_cold: Vec<[f64; 2]> = sim.pos.iter().map(|p| [p[0], p[1]]).collect();
        let cold_stats = crate::sim_matter_law::analyze_structure_2d(&pos_cold, 0.16);
        assert!(
            cold_stats.crystal_frac > 0.70,
            "cold crystal must retain crystal_frac > 0.70, got {:.3}",
            cold_stats.crystal_frac
        );

        // 仅升温 T: 0.15 -> 1.8，不改变其他任何参数
        for _ in 0..360 {
            sim.step(1.0 / 60.0, &[], &[], &[], &[], 1.8, [0.0; 3], 1.0, false);
        }
        let pos_hot: Vec<[f64; 2]> = sim.pos.iter().map(|p| [p[0], p[1]]).collect();
        let hot_stats = crate::sim_matter_law::analyze_structure_2d(&pos_hot, 0.16);
        assert!(
            hot_stats.crystal_frac < 0.25,
            "heated crystal must melt to crystal_frac < 0.25, got {:.3} (T={:.3})",
            hot_stats.crystal_frac,
            sim.sample_temperature()
        );
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn batch2b_dilute_ideal_gas_cpu_and_gpu_match_pv_nkt_within_8_percent() {
        let Some(gpu) = matter_gpu() else {
            return;
        };
        let bounds = [-3.5, 3.5, -2.5, 2.5];
        let area = 35.0_f64;
        let n = 256_u32;
        let sigma = 0.04_f64;
        // 占空比 phi = N * pi * (sigma/2)^2 / A = 0.0092 < 0.03（维里修正 ~1.8%）
        let phi = (n as f64) * std::f64::consts::PI * (0.5 * sigma).powi(2) / area;
        assert!(phi < 0.03, "packing fraction must be < 0.03, got {phi:.4}");
        let temp = 1.0_f64;
        let species = vec![SimMatterSpecies {
            name: "He".to_owned(),
            sigma,
            eps: 0.0,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.2, 0.7, 0.95, 1.0),
        }];

        // 1. CPU 稀薄极限
        let mut cpu = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            n,
            temp,
            &species,
            &[0.0],
            &[],
            &[],
            &[],
            21,
        );
        let mut cpu_p_acc = 0.0;
        let mut cpu_t_acc = 0.0;
        let mut cpu_samples = 0;
        for step in 0..720 {
            cpu.step(1.0 / 60.0, &[], &[], &[], &[], temp, [0.0; 3], 1.0, false);
            if step >= 180 {
                cpu_p_acc += cpu.sample_pressure();
                cpu_t_acc += cpu.sample_temperature();
                cpu_samples += 1;
            }
        }
        let cpu_p = cpu_p_acc / cpu_samples as f64;
        let cpu_t = cpu_t_acc / cpu_samples as f64;
        let cpu_ratio = (cpu_p * area) / (n as f64 * cpu_t);
        let cpu_pos2: Vec<[f64; 2]> = cpu.pos.iter().map(|p| [p[0], p[1]]).collect();
        let cpu_struct = crate::sim_matter_law::analyze_structure_2d(&cpu_pos2, sigma);
        assert!(
            (cpu_ratio - 1.0).abs() < 0.08,
            "CPU dilute PV/(NkT) expected within 8% of 1.0, got {cpu_ratio:.4}"
        );
        assert!(
            cpu_struct.min_dist_over_sigma >= 0.45,
            "CPU dilute tail soft-sphere pass-through: r_min/sigma={:.3}",
            cpu_struct.min_dist_over_sigma
        );

        // 1b. 常温均方根相对速度对心碰撞（T=1.0, sigma=0.12）：验证标定刚度 K_REP=540 满足 r_min >= 0.82*sigma
        let headon_sp = vec![SimMatterSpecies {
            name: "He".to_owned(),
            sigma: 0.12,
            eps: 0.0,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.2, 0.7, 0.95, 1.0),
        }];
        let mut headon = MatterSimState::new(
            [-2.0, 2.0, -2.0, 2.0],
            None,
            0.0,
            0.0,
            2,
            1.0,
            &headon_sp,
            &[0.0],
            &[],
            &[],
            &[],
            0,
        );
        headon.ensemble = crate::sim_matter_law::EnsembleMode::Nve;
        headon.pos = vec![[-0.20, 0.0, 0.0], [0.20, 0.0, 0.0]];
        // 常温 T=1.0 沿连心线一维均方根法向速度 v_n = ±sqrt(T/2)（相对法向动能 0.5*T）
        let v_n = (0.5_f64).sqrt();
        headon.vel = vec![[v_n, 0.0, 0.0], [-v_n, 0.0, 0.0]];
        headon.sp_id = vec![0, 0];
        let mut headon_min_r = f64::INFINITY;
        for _ in 0..40 {
            headon.step(1.0 / 60.0, &[], &[], &[], &[], 1.0, [0.0; 3], 1.0, false);
            let d = (headon.pos[1][0] - headon.pos[0][0]).abs();
            headon_min_r = headon_min_r.min(d);
        }
        assert!(
            headon_min_r / 0.12 >= 0.82,
            "RMS head-on soft-sphere r_min/sigma must be >= 0.82, got {:.4}",
            headon_min_r / 0.12
        );

        // 2. GPU 稀薄极限
        let owner = 902_101;
        let vid = "__batch2b_dilute__";
        gpu.release_owner(owner);
        let mut gpu_p_acc = 0.0;
        let mut gpu_t_acc = 0.0;
        let mut gpu_samples = 0;
        for step in 0..720 {
            let sid = gpu.step_matter(
                owner,
                vid,
                "gas",
                bounds,
                n,
                temp,
                [0.0, 0.0],
                0.0,
                0.0,
                1.0,
                crate::sim_matter_law::EnsembleMode::Nvt,
                &species,
                &[0.0],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                1.0,
                21,
                1.0 / 60.0,
                1.0,
                true,
                false,
                [0.0, 0.0, 1.0, 1.0],
                128,
                96,
            );
            assert!(sid.is_some());
            let _ = gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if step >= 180
                && let Some((_, p, t)) = gpu.sample_pressure_async(owner, vid, "gas")
            {
                gpu_p_acc += p;
                gpu_t_acc += t;
                gpu_samples += 1;
            }
        }
        let gpu_p = gpu_p_acc / gpu_samples.max(1) as f64;
        let gpu_t = gpu_t_acc / gpu_samples.max(1) as f64;
        let gpu_ratio = (gpu_p * area) / (n as f64 * gpu_t);
        let (gpu_pos, _, _) = gpu
            .readback_state_sync(owner, vid, "gas")
            .expect("GPU state readback");
        let gpu_struct = crate::sim_matter_law::analyze_structure_2d(&gpu_pos, sigma);
        gpu.release_owner(owner);
        assert!(
            (gpu_ratio - 1.0).abs() < 0.08,
            "GPU dilute PV/(NkT) expected within 8% of 1.0, got {gpu_ratio:.4} (P={gpu_p:.4}, T={gpu_t:.4})"
        );
        assert!(
            gpu_struct.min_dist_over_sigma >= 0.45,
            "GPU dilute tail soft-sphere pass-through: r_min/sigma={:.3}",
            gpu_struct.min_dist_over_sigma
        );
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn batch2b_cpu_vs_gpu_forced_same_count_512_parity_within_5_percent() {
        let Some(gpu) = matter_gpu() else {
            return;
        };
        let bounds = [-3.0, 3.0, -2.0, 2.0];
        let n = 512_u32;
        let sigma = 0.14_f64;
        let eps = 0.9_f64;
        let temp = 1.0_f64;
        let species = vec![SimMatterSpecies {
            name: "Fluid".to_owned(),
            sigma,
            eps,
            mass: 1.0,
            charge: 0.0,
            color: SceneColor::rgba(0.25, 0.58, 0.94, 1.0),
        }];

        // 同粒子数 N=512、同初态 reset_token=19、同总时长 10.0s（600 帧，后 420 帧稳态统计）分别强跑 CPU 与 GPU
        let mut cpu = MatterSimState::new(
            bounds,
            None,
            0.0,
            0.0,
            n,
            temp,
            &species,
            &[eps],
            &[],
            &[],
            &[],
            19,
        );
        let (mut cpu_t, mut cpu_p, mut cpu_coord, mut cpu_peak) = (0.0, 0.0, 0.0, 0.0);
        let mut cpu_sc = 0;
        let mut cpu_st = 0;
        for step in 0..720 {
            cpu.step(1.0 / 60.0, &[], &[], &[], &[], temp, [0.0; 3], 1.0, false);
            if step >= 180 {
                cpu_t += cpu.sample_temperature();
                cpu_p += cpu.sample_pressure();
                cpu_sc += 1;
                if step % 30 == 0 {
                    let pos2: Vec<[f64; 2]> = cpu.pos.iter().map(|p| [p[0], p[1]]).collect();
                    let st = crate::sim_matter_law::analyze_structure_2d(&pos2, sigma);
                    cpu_coord += st.mean_coordination;
                    cpu_peak += st.gr_peak_r_over_sigma;
                    cpu_st += 1;
                }
            }
        }
        cpu_t /= cpu_sc as f64;
        cpu_p /= cpu_sc as f64;
        cpu_coord /= cpu_st as f64;
        cpu_peak /= cpu_st as f64;

        let owner = 902_102;
        let vid = "__batch2b_parity__";
        gpu.release_owner(owner);
        let (mut gpu_t, mut gpu_p, mut gpu_coord, mut gpu_peak) = (0.0, 0.0, 0.0, 0.0);
        let mut gpu_sc = 0;
        let mut gpu_vel_t = 0.0;
        let mut gpu_st = 0;
        for step in 0..720 {
            let sid = gpu.step_matter(
                owner,
                vid,
                "fluid",
                bounds,
                n,
                temp,
                [0.0, 0.0],
                0.0,
                0.0,
                1.0,
                crate::sim_matter_law::EnsembleMode::Nvt,
                &species,
                &[eps],
                &[],
                &[],
                &[],
                &[],
                &[],
                &[],
                1.0,
                19,
                1.0 / 60.0,
                1.0,
                true,
                false,
                [0.0, 0.0, 1.0, 1.0],
                128,
                96,
            );
            assert!(sid.is_some());
            let _ = gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if step >= 180 {
                if let Some((_, p, t)) = gpu.sample_pressure_async(owner, vid, "fluid") {
                    gpu_p += p;
                    gpu_t += t;
                    gpu_sc += 1;
                }
                if step % 30 == 0
                    && let Some((pos, vel, _)) = gpu.readback_state_sync(owner, vid, "fluid")
                {
                    let st = crate::sim_matter_law::analyze_structure_2d(&pos, sigma);
                    gpu_coord += st.mean_coordination;
                    gpu_peak += st.gr_peak_r_over_sigma;
                    let ke: f64 = vel.iter().map(|v| 0.5 * (v[0] * v[0] + v[1] * v[1])).sum();
                    gpu_vel_t += ke / vel.len() as f64;
                    gpu_st += 1;
                }
            }
        }
        gpu.release_owner(owner);
        gpu_t /= gpu_sc.max(1) as f64;
        gpu_p /= gpu_sc.max(1) as f64;
        gpu_coord /= gpu_st.max(1) as f64;
        gpu_peak /= gpu_st.max(1) as f64;
        let _ = gpu_vel_t;

        let rel = |a: f64, b: f64| (a - b).abs() / a.abs().max(b.abs()).max(1e-6);
        assert!(
            rel(cpu_t, gpu_t) < 0.05,
            "CPU vs GPU mean T diverged: cpu={cpu_t:.4}, gpu={gpu_t:.4}"
        );
        assert!(
            rel(cpu_p, gpu_p) < 0.05,
            "CPU vs GPU mean P diverged: cpu={cpu_p:.4}, gpu={gpu_p:.4}"
        );
        assert!(
            rel(cpu_peak, gpu_peak) < 0.05,
            "CPU vs GPU g(r) peak diverged: cpu={cpu_peak:.4}, gpu={gpu_peak:.4}"
        );
        assert!(
            rel(cpu_coord, gpu_coord) < 0.05,
            "CPU vs GPU coordination diverged: cpu={cpu_coord:.4}, gpu={gpu_coord:.4}"
        );
    }
}
