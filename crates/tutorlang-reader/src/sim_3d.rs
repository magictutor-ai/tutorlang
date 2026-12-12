use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use nsh_core::element::Painter;
use nsh_core::prelude::*;
use tutorlang::{SimSliceSpec, colormap_is_diverging, sample_scalar_colormap};

use crate::color::rgba_hex;
use crate::scene_2d::MathViewport;
use crate::scene_3d::mesh_builder::{GpuMesh, Math3DVertex, SimCylInstance, SimSphereInstance};
use crate::sim_matter::MatterSimState;

// =============================================================================
// 1. 3D PBR 波动高度场波面（`sim_wave` 在 3D 视图中默认呈现，或由 3D `sim_view(wave)` 跨维联动）
// =============================================================================

fn build_cmap_lut_rgb(cmap: &str) -> [[f32; 3]; 256] {
    std::array::from_fn(|i| {
        let [r, g, b, _] = sample_scalar_colormap(cmap, i as f64 / 255.0, 1.0);
        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0]
    })
}

fn inclusive_sample_indices(n: usize, max_out: usize) -> Vec<usize> {
    if n <= max_out {
        (0..n).collect()
    } else {
        (0..max_out)
            .map(|i| (i * (n - 1)) / (max_out - 1))
            .collect()
    }
}

/// 将二维连续标量场渲染为 `z = z_mid` 的 3D PBR 浮雕/高度曲面。
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_scalar_relief_mesh(
    bounds: [f64; 4],
    nx: usize,
    ny: usize,
    values: &[f32],
    solid: &[u8],
    z_range: [f64; 2],
    relief_scale: f64,
    cmap: &str,
    range: Option<[f64; 2]>,
    opacity: f64,
    out: &mut GpuMesh,
) {
    if nx < 2 || ny < 2 || values.len() < nx * ny {
        return;
    }
    let cols = inclusive_sample_indices(nx, 80);
    let rows = inclusive_sample_indices(ny, 56);
    let nu = cols.len();
    let nv = rows.len();
    if nu < 2 || nv < 2 {
        return;
    }

    let [x0, x1, y0, y1] = bounds;
    let z_lo = z_range[0].min(z_range[1]);
    let z_hi = z_range[0].max(z_range[1]);
    let z_mid = 0.5 * (z_lo + z_hi);
    let z_half = ((z_hi - z_lo) * 0.36 * relief_scale).clamp(0.0, (z_hi - z_lo) * 0.45);
    let z_clamp_lo = z_lo + (z_hi - z_lo) * 0.005;
    let z_clamp_hi = z_hi - (z_hi - z_lo) * 0.005;
    let (vmin, vmax) = if let Some(r) = range {
        (r[0], r[1])
    } else if colormap_is_diverging(cmap) {
        let mut amax = 0.25_f64;
        for &v in values {
            amax = amax.max(f64::from(v.abs()));
        }
        (-amax, amax)
    } else {
        let mut vmax = 0.5_f64;
        for &v in values {
            vmax = vmax.max(f64::from(v));
        }
        (0.0, vmax)
    };
    let span = (vmax - vmin).abs().max(1e-4);
    let alpha = opacity.clamp(0.05, 1.0) as f32;
    let lut = build_cmap_lut_rgb(cmap);

    let xs: Vec<f64> = cols
        .iter()
        .map(|&ix| x0 + (ix as f64 / (nx - 1) as f64) * (x1 - x0))
        .collect();
    let ys: Vec<f64> = rows
        .iter()
        .map(|&iy| y0 + (iy as f64 / (ny - 1) as f64) * (y1 - y0))
        .collect();
    let mut heights = vec![z_mid; nu * nv];
    for (ry, &iy) in rows.iter().enumerate() {
        for (rx, &ix) in cols.iter().enumerate() {
            let idx = iy * nx + ix;
            let hz = if solid.get(idx).copied().unwrap_or(0) != 0 {
                z_mid
            } else {
                let t = ((f64::from(values[idx]) - vmin) / span).clamp(0.0, 1.0);
                (z_mid + (t - 0.5) * 2.0 * z_half).clamp(z_clamp_lo, z_clamp_hi)
            };
            heights[ry * nu + rx] = hz;
        }
    }

    let base = out.vertices.len() as u32;
    out.vertices.reserve(nu * nv);
    out.indices.reserve((nu - 1) * (nv - 1) * 6);
    for (ry, &iy) in rows.iter().enumerate() {
        let wy = ys[ry];
        let r0 = ry.saturating_sub(1);
        let r1 = (ry + 1).min(nv - 1);
        let dy_span = (ys[r1] - ys[r0]).abs().max(1e-5);
        for (rx, &ix) in cols.iter().enumerate() {
            let wx = xs[rx];
            let c0 = rx.saturating_sub(1);
            let c1 = (rx + 1).min(nu - 1);
            let dx_span = (xs[c1] - xs[c0]).abs().max(1e-5);
            let hz = heights[ry * nu + rx];
            let dhdx = (heights[ry * nu + c1] - heights[ry * nu + c0]) / dx_span;
            let dhdy = (heights[r1 * nu + rx] - heights[r0 * nu + rx]) / dy_span;
            let mut n = [-dhdx as f32, -dhdy as f32, 1.0_f32];
            let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            n[0] /= nlen;
            n[1] /= nlen;
            n[2] /= nlen;
            let idx = iy * nx + ix;
            let col = if solid.get(idx).copied().unwrap_or(0) != 0 {
                [0.28_f32, 0.34, 0.42, (alpha * 0.85).clamp(0.1, 1.0)]
            } else {
                let t = ((f64::from(values[idx]) - vmin) / span).clamp(0.0, 1.0);
                let rgb = lut[(t * 255.0).round() as usize];
                [rgb[0], rgb[1], rgb[2], alpha]
            };
            out.vertices.push(Math3DVertex {
                position: [wx as f32, wy as f32, hz as f32],
                normal: n,
                color: col,
            });
        }
    }

    let stride = nu as u32;
    for ry in 0..(nv - 1) as u32 {
        for rx in 0..(nu - 1) as u32 {
            let a = base + ry * stride + rx;
            let b = a + stride;
            out.indices
                .extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
}

// =============================================================================
// 2. 3D 分子/晶体硬件实例发射（PBR 球体 + 3D 晶格化学键 + 追踪布朗轨迹）与 3D→2D 剖面切片
// =============================================================================

/// 将 `MatterSimState`（真 3D 或 z=0 2D 特化）发射为硬件实例化 3D PBR 球体与 3D 化学键圆柱。
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn emit_matter_3d_instances(
    sim: &MatterSimState,
    clip_box: Option<[[f64; 2]; 3]>,
    focus_clip: Option<([f64; 3], f64)>,
    draw_atoms: bool,
    draw_bonds: bool,
    track_first: bool,
    opacity: f64,
    is_light: bool,
    spheres: &mut Vec<SimSphereInstance>,
    cylinders: &mut Vec<SimCylInstance>,
) {
    let alpha = opacity.clamp(0.05, 1.0) as f32;
    let in_view = |p: [f64; 3]| -> bool {
        if let Some(b) = clip_box {
            let pad = 0.25;
            if p[0] < b[0][0] - pad
                || p[0] > b[0][1] + pad
                || p[1] < b[1][0] - pad
                || p[1] > b[1][1] + pad
                || p[2] < b[2][0] - pad
                || p[2] > b[2][1] + pad
            {
                return false;
            }
        }
        if let Some((fc, rad)) = focus_clip {
            let d2 = (p[0] - fc[0]).powi(2) + (p[1] - fc[1]).powi(2) + (p[2] - fc[2]).powi(2);
            if d2 > rad * rad {
                return false;
            }
        }
        true
    };

    let mut visible_indices: Vec<usize> = Vec::with_capacity(sim.pos.len());
    if draw_atoms {
        spheres.reserve(sim.pos.len());
    }
    for (i, &p) in sim.pos.iter().enumerate() {
        if !in_view(p) {
            continue;
        }
        visible_indices.push(i);
        if draw_atoms {
            let sp = &sim.species[sim.sp_id[i]];
            let r = (sp.sigma * 0.44).clamp(0.025, 0.35) as f32;
            let col = if track_first && i == 0 {
                [0.98_f32, 0.72, 0.14, 1.0]
            } else {
                [
                    sp.color.r as f32,
                    sp.color.g as f32,
                    sp.color.b as f32,
                    (sp.color.a as f32 * alpha).clamp(0.05, 1.0),
                ]
            };
            let eff_r = if track_first && i == 0 {
                (sp.sigma * 0.49).clamp(0.028, 0.35) as f32
            } else {
                r
            };
            spheres.push(SimSphereInstance {
                pos_radius: [p[0] as f32, p[1] as f32, p[2] as f32, eff_r],
                color: col,
            });
        }
    }

    // 追踪分子 3D 布朗轨迹（金色渐变细管）
    if track_first && sim.tracked_trail.len() >= 2 {
        let tn = sim.tracked_trail.len();
        let base_r = sim
            .species
            .first()
            .map(|s| (s.sigma * 0.13).clamp(0.012, 0.05))
            .unwrap_or(0.025) as f32;
        for k in 0..tn - 1 {
            let a = sim.tracked_trail[k];
            let b = sim.tracked_trail[k + 1];
            let u = (k + 1) as f32 / tn as f32;
            cylinders.push(SimCylInstance {
                a_radius: [
                    a[0] as f32,
                    a[1] as f32,
                    a[2] as f32,
                    base_r * (0.4 + 0.7 * u),
                ],
                b_pad: [b[0] as f32, b[1] as f32, b[2] as f32, 0.0],
                color: [0.96, 0.65, 0.12, (0.18 + 0.74 * u) * alpha],
            });
        }
    }

    // 3D 晶格化学键（基于 2 的幂 3D 空间哈希 O(N) 近邻查找 r < 1.32 * sigma_ij）
    if draw_bonds && visible_indices.len() >= 2 {
        let max_sigma = sim.species.iter().fold(0.08_f64, |a, s| a.max(s.sigma));
        let cell = (max_sigma * (crate::sim_matter_law::BOND_DIST_MULT + 0.1)).max(0.06);
        let inv_cell = 1.0 / cell;
        let table = (visible_indices.len() * 4).max(64).next_power_of_two();
        let mask = table - 1;
        let mut starts = vec![0usize; table + 1];
        let mut entries = vec![0usize; visible_indices.len()];
        let h_cell = |xi: isize, yi: isize, zi: isize| -> usize {
            let h = xi.wrapping_mul(92_837_111)
                ^ yi.wrapping_mul(689_287_499)
                ^ zi.wrapping_mul(283_923_481);
            (h as usize) & mask
        };
        for &i in &visible_indices {
            let p = sim.pos[i];
            let b = h_cell(
                (p[0] * inv_cell).floor() as isize,
                (p[1] * inv_cell).floor() as isize,
                (p[2] * inv_cell).floor() as isize,
            );
            starts[b] += 1;
        }
        let mut acc = 0usize;
        for s in &mut starts[..table] {
            acc += *s;
            *s = acc;
        }
        starts[table] = acc;
        for &i in &visible_indices {
            let p = sim.pos[i];
            let b = h_cell(
                (p[0] * inv_cell).floor() as isize,
                (p[1] * inv_cell).floor() as isize,
                (p[2] * inv_cell).floor() as isize,
            );
            starts[b] -= 1;
            entries[starts[b]] = i;
        }

        let bond_rgb = if is_light {
            [0.32_f32, 0.42, 0.56]
        } else {
            [0.74_f32, 0.85, 0.96]
        };
        let mut bond_count = 0usize;
        const MAX_BONDS_3D: usize = 4500;
        let dz_range = if sim.bounds_z.is_some() {
            -1..=1
        } else {
            0..=0
        };

        'outer: for &i in &visible_indices {
            let pi = sim.pos[i];
            let si = sim.sp_id[i];
            let sig_i = sim.species[si].sigma;
            let xi = (pi[0] * inv_cell).floor() as isize;
            let yi = (pi[1] * inv_cell).floor() as isize;
            let zi = (pi[2] * inv_cell).floor() as isize;
            let mut seen = [usize::MAX; 27];
            let mut seen_len = 0usize;
            for dz in dz_range.clone() {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let b = h_cell(xi + dx, yi + dy, zi + dz);
                        if starts[b] == starts[b + 1] || seen[..seen_len].contains(&b) {
                            continue;
                        }
                        seen[seen_len] = b;
                        seen_len += 1;
                        for idx in starts[b]..starts[b + 1] {
                            let j = entries[idx];
                            if j <= i {
                                continue;
                            }
                            let pj = sim.pos[j];
                            let d2 = (pi[0] - pj[0]).powi(2)
                                + (pi[1] - pj[1]).powi(2)
                                + (pi[2] - pj[2]).powi(2);
                            let sj = sim.sp_id[j];
                            let sig_ij = 0.5 * (sig_i + sim.species[sj].sigma);
                            let cut = crate::sim_matter_law::BOND_DIST_MULT * sig_ij;
                            if d2 > 1e-10 && d2 < cut * cut {
                                let d = d2.sqrt();
                                let strength =
                                    ((cut - d) / (0.45 * sig_ij)).clamp(0.15, 1.0) as f32;
                                let bond_r = (sig_ij * 0.105).clamp(0.01, 0.055) as f32;
                                cylinders.push(SimCylInstance {
                                    a_radius: [pi[0] as f32, pi[1] as f32, pi[2] as f32, bond_r],
                                    b_pad: [pj[0] as f32, pj[1] as f32, pj[2] as f32, 0.0],
                                    color: [
                                        bond_rgb[0],
                                        bond_rgb[1],
                                        bond_rgb[2],
                                        (0.28 + 0.52 * strength) * alpha,
                                    ],
                                });
                                bond_count += 1;
                                if bond_count >= MAX_BONDS_3D {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// 跨维 3D → 2D 剖面切片渲染（`v2.sim_view(chamber_3d, slice=("z", 0.0))` 或任意法向切片）：
/// 将距离切片平面 `|dot(p, n) - offset| < r_slab` 的 3D 原子按真实截圆半径 $\sqrt{r^2 - d^2}$ 与 O(M) 近邻键合投影到 2D 画板。
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn render_matter_3d_slice_2d(
    mut p: Painter,
    sim: &MatterSimState,
    slice: SimSliceSpec,
    vp: MathViewport,
    draw_atoms: bool,
    draw_bonds: bool,
    opacity: f64,
    is_light: bool,
    stroke_mul: f32,
) -> Painter {
    let n_len = (slice.normal[0].powi(2) + slice.normal[1].powi(2) + slice.normal[2].powi(2))
        .sqrt()
        .max(1e-9);
    let n = [
        slice.normal[0] / n_len,
        slice.normal[1] / n_len,
        slice.normal[2] / n_len,
    ];
    // 构造切片平面标准正交基 (u, v)：轴对齐时保持零旋转，斜切片采用 Gram-Schmidt 精确正交化
    let (u, v) = if n[2].abs() > 0.999 {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    } else if n[0].abs() > 0.999 {
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    } else if n[1].abs() > 0.999 {
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    } else {
        let up = if n[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let ux_raw = [
            up[1] * n[2] - up[2] * n[1],
            up[2] * n[0] - up[0] * n[2],
            up[0] * n[1] - up[1] * n[0],
        ];
        let ulen = (ux_raw[0].powi(2) + ux_raw[1].powi(2) + ux_raw[2].powi(2))
            .sqrt()
            .max(1e-9);
        let u_vec = [ux_raw[0] / ulen, ux_raw[1] / ulen, ux_raw[2] / ulen];
        let v_vec = [
            n[1] * u_vec[2] - n[2] * u_vec[1],
            n[2] * u_vec[0] - n[0] * u_vec[2],
            n[0] * u_vec[1] - n[1] * u_vec[0],
        ];
        (u_vec, v_vec)
    };

    let mut sliced: Vec<(usize, [f64; 2], f64, f64)> = Vec::new();
    for (i, &pos) in sim.pos.iter().enumerate() {
        let sp = &sim.species[sim.sp_id[i]];
        let r = sp.sigma * 0.48;
        let dist = pos[0] * n[0] + pos[1] * n[1] + pos[2] * n[2] - slice.offset;
        let slab = r * 1.45;
        if dist.abs() <= slab {
            let su = pos[0] * u[0] + pos[1] * u[1] + pos[2] * u[2];
            let sv = pos[0] * v[0] + pos[1] * v[1] + pos[2] * v[2];
            let frac = (1.0 - (dist / slab).powi(2)).clamp(0.18, 1.0).sqrt();
            sliced.push((i, [su, sv], r * frac, dist.abs() / slab));
        }
    }

    if draw_bonds && sliced.len() >= 2 {
        let bond_col = if is_light {
            rgba_hex(0x334155, 0.48 * opacity as f32)
        } else {
            rgba_hex(0xcbd5e1, 0.55 * opacity as f32)
        };
        let max_sigma = sim.species.iter().fold(0.08_f64, |a, s| a.max(s.sigma));
        let inv_cell = 1.0 / (max_sigma * 1.48).max(0.06);
        let table = (sliced.len() * 4).max(64).next_power_of_two();
        let mask = table - 1;
        let mut starts = vec![0usize; table + 1];
        let mut entries = vec![0usize; sliced.len()];
        let h_cell = |xi: isize, yi: isize| -> usize {
            ((xi.wrapping_mul(92_837_111) ^ yi.wrapping_mul(689_287_499)) as usize) & mask
        };
        for &(_, pa, _, _) in &sliced {
            starts[h_cell(
                (pa[0] * inv_cell).floor() as isize,
                (pa[1] * inv_cell).floor() as isize,
            )] += 1;
        }
        let mut acc = 0usize;
        for s in &mut starts[..table] {
            acc += *s;
            *s = acc;
        }
        starts[table] = acc;
        for (a, &(_, pa, _, _)) in sliced.iter().enumerate() {
            let b = h_cell(
                (pa[0] * inv_cell).floor() as isize,
                (pa[1] * inv_cell).floor() as isize,
            );
            starts[b] -= 1;
            entries[starts[b]] = a;
        }
        for a in 0..sliced.len() {
            let (ia, pa, _, _) = sliced[a];
            let sig_a = sim.species[sim.sp_id[ia]].sigma;
            let xi = (pa[0] * inv_cell).floor() as isize;
            let yi = (pa[1] * inv_cell).floor() as isize;
            let mut seen = [usize::MAX; 9];
            let mut seen_len = 0usize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let bucket = h_cell(xi + dx, yi + dy);
                    if starts[bucket] == starts[bucket + 1] || seen[..seen_len].contains(&bucket) {
                        continue;
                    }
                    seen[seen_len] = bucket;
                    seen_len += 1;
                    for idx in starts[bucket]..starts[bucket + 1] {
                        let b = entries[idx];
                        if b <= a {
                            continue;
                        }
                        let (ib, pb, _, _) = sliced[b];
                        let sig_b = sim.species[sim.sp_id[ib]].sigma;
                        let cut = crate::sim_matter_law::BOND_DIST_MULT * 0.5 * (sig_a + sig_b);
                        let d2 = (sim.pos[ia][0] - sim.pos[ib][0]).powi(2)
                            + (sim.pos[ia][1] - sim.pos[ib][1]).powi(2)
                            + (sim.pos[ia][2] - sim.pos[ib][2]).powi(2);
                        if d2 < cut * cut {
                            let (x0, y0) = vp.to_screen(pa[0], pa[1]);
                            let (x1, y1) = vp.to_screen(pb[0], pb[1]);
                            p = p
                                .stroke_color(bond_col)
                                .line_width(1.6 * stroke_mul)
                                .begin_path()
                                .move_to(x0, y0)
                                .line_to(x1, y1)
                                .stroke();
                        }
                    }
                }
            }
        }
    }

    if !draw_atoms {
        return p;
    }

    // 按切片距离由远及近绘制，避免相邻晶面重叠跳变
    sliced.sort_by(|a, b| b.3.total_cmp(&a.3));

    let rim = if is_light {
        rgba_hex(0xffffff, 0.88)
    } else {
        rgba_hex(0x0f172a, 0.88)
    };
    for (i, pt, r_eff, depth_norm) in sliced {
        let sp = &sim.species[sim.sp_id[i]];
        let (sx, sy) = vp.to_screen(pt[0], pt[1]);
        let sr = (r_eff * vp.scale).max(2.2) as f32;
        let alpha = (sp.color.a * opacity * (1.0 - 0.35 * depth_norm)).clamp(0.15, 1.0) as f32;
        let fill_col = Hsla::from(Rgba {
            r: sp.color.r as f32,
            g: sp.color.g as f32,
            b: sp.color.b as f32,
            a: alpha,
        });
        p = p
            .fill_color(fill_col)
            .begin_path()
            .arc(sx, sy, sr, 0.0, std::f32::consts::TAU)
            .fill()
            .stroke_color(rim)
            .line_width(1.0 * stroke_mul)
            .begin_path()
            .arc(sx, sy, sr, 0.0, std::f32::consts::TAU)
            .stroke();
    }
    p
}

/// 为 `DynamicSim3D` 计算完整内容指纹（覆盖动态网格位置/色带、球体位置/色彩、圆柱起止点/色彩及尾项）。
pub(crate) fn compute_dynamic_sim_hash(
    mesh: &GpuMesh,
    spheres: &[SimSphereInstance],
    cylinders: &[SimCylInstance],
    salt: u64,
) -> u64 {
    let mut h = DefaultHasher::new();
    salt.hash(&mut h);
    mesh.vertices.len().hash(&mut h);
    mesh.indices.len().hash(&mut h);
    if !mesh.vertices.is_empty() {
        let step = (mesh.vertices.len() / 16).max(1);
        for v in mesh.vertices.iter().step_by(step) {
            for f in v.position {
                f.to_bits().hash(&mut h);
            }
            for f in v.color {
                f.to_bits().hash(&mut h);
            }
        }
        if let Some(last) = mesh.vertices.last() {
            for f in last.position {
                f.to_bits().hash(&mut h);
            }
            for f in last.color {
                f.to_bits().hash(&mut h);
            }
        }
    }
    spheres.len().hash(&mut h);
    if !spheres.is_empty() {
        let step = (spheres.len() / 16).max(1);
        for s in spheres.iter().step_by(step) {
            for f in s.pos_radius {
                f.to_bits().hash(&mut h);
            }
            for f in s.color {
                f.to_bits().hash(&mut h);
            }
        }
        if let Some(last) = spheres.last() {
            for f in last.pos_radius {
                f.to_bits().hash(&mut h);
            }
            for f in last.color {
                f.to_bits().hash(&mut h);
            }
        }
    }
    cylinders.len().hash(&mut h);
    if !cylinders.is_empty() {
        let step = (cylinders.len() / 16).max(1);
        for c in cylinders.iter().step_by(step) {
            for f in c.a_radius {
                f.to_bits().hash(&mut h);
            }
            for f in c.b_pad {
                f.to_bits().hash(&mut h);
            }
            for f in c.color {
                f.to_bits().hash(&mut h);
            }
        }
        if let Some(last) = cylinders.last() {
            for f in last.a_radius {
                f.to_bits().hash(&mut h);
            }
            for f in last.b_pad {
                f.to_bits().hash(&mut h);
            }
            for f in last.color {
                f.to_bits().hash(&mut h);
            }
        }
    }
    h.finish()
}
