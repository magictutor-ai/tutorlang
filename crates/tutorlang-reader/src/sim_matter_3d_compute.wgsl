struct Matter3DUniforms {
    // x: n_particles, y: n_species, z: n_obs, w: frame_seed
    dims: vec4<u32>,
    // x: grid_nx, y: grid_ny, z: grid_nz, w: n_blocks (<= 64)
    grid_dims: vec4<u32>,
    // xyz = bmin, w = dt
    bmin_dt: vec4<f32>,
    // xyz = bmax, w = temperature
    bmax_temp: vec4<f32>,
    // xyz = external gravity, w = thermostat_alpha
    grav_alpha: vec4<f32>,
    // x: G, y: k_e, z: wall_restitution, w: softening_sq
    phys: vec4<f32>,
    // xyz = camera/display axis_scale (for zero-copy sprite radius/pos), w = opacity
    display_scale: vec4<f32>,
    // xyz = 3D spatial-hash cell size (cx, cy, cz), w = reserved
    cell_size: vec4<f32>,
    // 最多 8x8=64 物种交互矩阵 eps_mat（内嵌于 Uniform 以严格遵守 8 Storage Buffer 上限）
    eps_mat: array<vec4<f32>, 16>,
};

struct GpuSpecies3D {
    // x: sigma, y: eps, z: mass, w: inv_mass
    params: vec4<f32>,
    // rgba (sRGB)
    color: vec4<f32>,
    // x: charge, yzw: reserved
    extra: vec4<f32>,
};

struct GpuAttractor3D {
    // x: kind (0=sphere/circle, 1=box, 2=cyl, 3=plane), yzw: reserved
    info: vec4<u32>,
    // kind 0: xyz=center, w=radius; kind 1: xyz=center; kind 2: xyz=base1, w=radius; kind 3: xyz=origin, w=half_thickness
    a: vec4<f32>,
    // kind 0: w=explicit_mass; kind 1: xyz=half_size; kind 2: xyz=base2; kind 3: xyz=unit_normal
    b: vec4<f32>,
};

struct GpuSprite3D {
    // xyz = world position, w = world radius
    pos_rad: vec4<f32>,
    // rgb = linear/srgb color, w = speed_norm
    color_speed: vec4<f32>,
};

// 3D 空间哈希统一网格分区布局（最多 16384 格 = 64×256 块，支持 32768 粒子 O(N) 27 邻域）：
//   [0 .. 16384)       cell_counts
//   [16384 .. 32768)   cell_offsets
//   [32768 .. 49152)   cell_cursors
//   [49152 .. 49216)   block_sums (max 64 blocks)
//   [49216 .. 81984)   sorted_indices (max 32768 particles)
const OFF_COUNTS: u32 = 0u;
const OFF_OFFSETS: u32 = 16384u;
const OFF_CURSORS: u32 = 32768u;
const OFF_BLOCKS: u32 = 49152u;
const OFF_SORTED: u32 = 49216u;

@group(0) @binding(0) var<uniform> uni: Matter3DUniforms;
@group(0) @binding(1) var<storage, read> pos_in: array<vec4<f32>>;    // (px, py, pz, species_u32_as_f32)
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vel_in: array<vec4<f32>>;    // (vx, vy, vz, 0)
@group(0) @binding(4) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> species_buf: array<GpuSpecies3D>;
@group(0) @binding(6) var<storage, read> obs_buf: array<GpuAttractor3D>;
@group(0) @binding(7) var<storage, read_write> sprite_out: array<GpuSprite3D>;
@group(0) @binding(8) var<storage, read_write> grid_buf: array<atomic<u32>>;

const WG: u32 = 256u;
// 256 宽共享内存瓦片（共 6 KB，远低于 16 KB WebGPU / 32 KB Metal 限额）
var<workgroup> tile_pos_m: array<vec4<f32>, 256>;   // (px, py, pz, mass)
var<workgroup> tile_qs_eps: array<vec4<f32>, 256>;  // (charge, sigma, eps, species_idx)
var<workgroup> scan_ws: array<u32, 256>;

fn get_eps(si: u32, sj: u32, n_species: u32) -> f32 {
    let idx = min(si * n_species + sj, 63u);
    let v = uni.eps_mat[idx >> 2u];
    let lane = idx & 3u;
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn cell_coord_3d(p: vec3<f32>) -> vec3<u32> {
    let gx = max(uni.grid_dims.x, 1u);
    let gy = max(uni.grid_dims.y, 1u);
    let gz = max(uni.grid_dims.z, 1u);
    let cx = clamp(i32(floor((p.x - uni.bmin_dt.x) / max(uni.cell_size.x, 1e-4))), 0, i32(gx) - 1);
    let cy = clamp(i32(floor((p.y - uni.bmin_dt.y) / max(uni.cell_size.y, 1e-4))), 0, i32(gy) - 1);
    let cz = clamp(i32(floor((p.z - uni.bmin_dt.z) / max(uni.cell_size.z, 1e-4))), 0, i32(gz) - 1);
    return vec3<u32>(u32(cx), u32(cy), u32(cz));
}

fn cell_idx_3d(c: vec3<u32>) -> u32 {
    return (c.z * uni.grid_dims.y + c.y) * uni.grid_dims.x + c.x;
}

@compute @workgroup_size(256, 1, 1)
fn m3d_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_cells = uni.grid_dims.x * uni.grid_dims.y * uni.grid_dims.z;
    if (gid.x < n_cells) {
        atomicStore(&grid_buf[OFF_COUNTS + gid.x], 0u);
        atomicStore(&grid_buf[OFF_OFFSETS + gid.x], 0u);
        atomicStore(&grid_buf[OFF_CURSORS + gid.x], 0u);
    }
    if (gid.x < uni.grid_dims.w) {
        atomicStore(&grid_buf[OFF_BLOCKS + gid.x], 0u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn m3d_count_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uni.dims.x) {
        return;
    }
    let cid = cell_idx_3d(cell_coord_3d(pos_in[i].xyz));
    atomicAdd(&grid_buf[OFF_COUNTS + cid], 1u);
}

@compute @workgroup_size(256, 1, 1)
fn m3d_prefix_sum_blocks(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let bid = wid.x;
    let n_cells = uni.grid_dims.x * uni.grid_dims.y * uni.grid_dims.z;
    let elt = bid * WG + tid;
    scan_ws[tid] = select(0u, atomicLoad(&grid_buf[OFF_COUNTS + elt]), elt < n_cells);
    var d = WG >> 1u;
    var offset = 1u;
    while (d > 0u) {
        workgroupBarrier();
        if (tid < d) {
            let ia = tid * 2u * offset + offset - 1u;
            let ib = (tid * 2u + 1u) * offset + offset - 1u;
            scan_ws[ib] = scan_ws[ia] + scan_ws[ib];
        }
        d = d >> 1u;
        offset = offset << 1u;
    }
    if (tid == 0u) {
        atomicStore(&grid_buf[OFF_BLOCKS + bid], scan_ws[WG - 1u]);
        scan_ws[WG - 1u] = 0u;
    }
    var dd = 1u;
    var off2 = WG >> 1u;
    while (dd < WG) {
        workgroupBarrier();
        if (tid < dd) {
            let ia = tid * 2u * off2 + off2 - 1u;
            let ib = (tid * 2u + 1u) * off2 + off2 - 1u;
            let a = scan_ws[ia];
            let b = scan_ws[ib];
            scan_ws[ia] = b;
            scan_ws[ib] = a + b;
        }
        dd = dd << 1u;
        off2 = off2 >> 1u;
    }
    workgroupBarrier();
    if (elt < n_cells) {
        atomicStore(&grid_buf[OFF_OFFSETS + elt], scan_ws[tid]);
    }
}

@compute @workgroup_size(64, 1, 1)
fn m3d_prefix_sum_top(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let nb = uni.grid_dims.w;
    scan_ws[tid] = select(0u, atomicLoad(&grid_buf[OFF_BLOCKS + tid]), tid < nb);
    var d = 32u;
    var offset = 1u;
    while (d > 0u) {
        workgroupBarrier();
        if (tid < d) {
            let ia = tid * 2u * offset + offset - 1u;
            let ib = (tid * 2u + 1u) * offset + offset - 1u;
            scan_ws[ib] = scan_ws[ia] + scan_ws[ib];
        }
        d = d >> 1u;
        offset = offset << 1u;
    }
    if (tid == 0u) {
        scan_ws[63u] = 0u;
    }
    var dd = 1u;
    var off2 = 32u;
    while (dd < 64u) {
        workgroupBarrier();
        if (tid < dd) {
            let ia = tid * 2u * off2 + off2 - 1u;
            let ib = (tid * 2u + 1u) * off2 + off2 - 1u;
            let a = scan_ws[ia];
            let b = scan_ws[ib];
            scan_ws[ia] = b;
            scan_ws[ib] = a + b;
        }
        dd = dd << 1u;
        off2 = off2 >> 1u;
    }
    workgroupBarrier();
    if (tid < nb) {
        atomicStore(&grid_buf[OFF_BLOCKS + tid], scan_ws[tid]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn m3d_add_block_offsets(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let bid = wid.x;
    let elt = bid * WG + lid.x;
    let n_cells = uni.grid_dims.x * uni.grid_dims.y * uni.grid_dims.z;
    if (elt < n_cells) {
        let base = atomicLoad(&grid_buf[OFF_OFFSETS + elt]) + atomicLoad(&grid_buf[OFF_BLOCKS + bid]);
        atomicStore(&grid_buf[OFF_OFFSETS + elt], base);
        atomicStore(&grid_buf[OFF_CURSORS + elt], base);
    }
}

@compute @workgroup_size(256, 1, 1)
fn m3d_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uni.dims.x) {
        return;
    }
    let cid = cell_idx_3d(cell_coord_3d(pos_in[i].xyz));
    let dst = atomicAdd(&grid_buf[OFF_CURSORS + cid], 1u);
    if (dst < 32768u) {
        atomicStore(&grid_buf[OFF_SORTED + dst], i);
    }
}

fn pcg_u01(seed_in: u32) -> f32 {
    var state = seed_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let h = (word >> 22u) ^ word;
    return (f32(h) + 0.5) * (1.0 / 4294967296.0);
}

@compute @workgroup_size(256, 1, 1)
fn matter_3d_step(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;
    let n = uni.dims.x;
    let i_valid = i < n;

    var pi = vec3<f32>(0.0);
    var vi = vec3<f32>(0.0);
    var si = 0u;
    var sigma_i = 0.06;
    var eps_i = 0.05;
    var mass_i = 1.0;
    var inv_mass_i = 1.0;
    var charge_i = 0.0;
    var col_i = vec4<f32>(1.0);

    if (i_valid) {
        let p4 = pos_in[i];
        pi = p4.xyz;
        si = min(u32(max(p4.w, 0.0) + 0.5), max(uni.dims.y, 1u) - 1u);
        vi = vel_in[i].xyz;
        let sp = species_buf[si];
        sigma_i = max(sp.params.x, 0.02);
        eps_i = sp.params.y;
        mass_i = max(sp.params.z, 0.05);
        inv_mass_i = sp.params.w;
        charge_i = sp.extra.x;
        col_i = sp.color;
    }

    let g_const = uni.phys.x;
    let ke_const = uni.phys.y;
    let wall_rest = uni.phys.z;
    let n_species = max(uni.dims.y, 1u);
    let do_long = (g_const > 0.0) || (ke_const > 0.0);
    var force = vec3<f32>(0.0);

    // 1. 短程纯局域场走 3D 空间哈希 27 格 O(N) 邻域（支撑 32768 粒子）；长程引力/库仑走 256 宽共享内存瓦片全对叠加
    if (!do_long) {
        if (i_valid) {
            let c0 = cell_coord_3d(pi);
            let gx = i32(uni.grid_dims.x);
            let gy = i32(uni.grid_dims.y);
            let gz = i32(uni.grid_dims.z);
            let cx0 = max(i32(c0.x) - 1, 0);
            let cx1 = min(i32(c0.x) + 1, gx - 1);
            let cy0 = max(i32(c0.y) - 1, 0);
            let cy1 = min(i32(c0.y) + 1, gy - 1);
            let cz0 = max(i32(c0.z) - 1, 0);
            let cz1 = min(i32(c0.z) + 1, gz - 1);
            for (var cz = cz0; cz <= cz1; cz = cz + 1) {
                for (var cy = cy0; cy <= cy1; cy = cy + 1) {
                    for (var cx = cx0; cx <= cx1; cx = cx + 1) {
                        let cid = cell_idx_3d(vec3<u32>(u32(cx), u32(cy), u32(cz)));
                        let start = atomicLoad(&grid_buf[OFF_OFFSETS + cid]);
                        let cnt = atomicLoad(&grid_buf[OFF_COUNTS + cid]);
                        let end = min(start + cnt, 32768u);
                        for (var s = start; s < end; s = s + 1u) {
                            let j = atomicLoad(&grid_buf[OFF_SORTED + s]);
                            if (j == i || j >= n) {
                                continue;
                            }
                            let p4j = pos_in[j];
                            let d_vec = pi - p4j.xyz;
                            let r2_raw = dot(d_vec, d_vec);
                            let sj = min(u32(max(p4j.w, 0.0) + 0.5), n_species - 1u);
                            let spj = species_buf[sj];
                            let sigma_ij = max(0.5 * (sigma_i + max(spj.params.x, 0.02)), 0.02);
                            let rc = 2.5 * sigma_ij;
                            if (r2_raw < rc * rc && r2_raw > 1e-10) {
                                let r = sqrt(r2_raw);
                                let eps_ij = get_eps(si, sj, n_species);
                                var f_mag = 0.0;
                                if (r < sigma_ij) {
                                    let pen = (sigma_ij - r) / sigma_ij;
                                    f_mag = f_mag + (380.0 / sigma_ij) * pen * pen;
                                }
                                if (eps_ij > 1e-5) {
                                    let r_soft = max(r, 0.78 * sigma_ij);
                                    let inv_r = 1.0 / r_soft;
                                    let sr = sigma_ij * inv_r;
                                    let sr2 = sr * sr;
                                    let sr4 = sr2 * sr2;
                                    let sr8 = sr4 * sr4;
                                    let f_raw = 4.0 * eps_ij * (8.0 * sr8 - 4.0 * sr4) * inv_r;
                                    let sc = 0.4;
                                    let sc4 = sc * sc * sc * sc;
                                    let sc8 = sc4 * sc4;
                                    let f_rc = 4.0 * eps_ij * (8.0 * sc8 - 4.0 * sc4) / rc;
                                    f_mag = f_mag + (f_raw - f_rc);
                                }
                                f_mag = clamp(f_mag, -220.0, 220.0);
                                force = force + (d_vec / r) * f_mag;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let num_tiles = (n + WG - 1u) / WG;
        for (var tile = 0u; tile < num_tiles; tile = tile + 1u) {
            let j_idx = tile * WG + tid;
            if (j_idx < n) {
                let p4j = pos_in[j_idx];
                let sj = min(u32(max(p4j.w, 0.0) + 0.5), n_species - 1u);
                let spj = species_buf[sj];
                tile_pos_m[tid] = vec4<f32>(p4j.xyz, spj.params.z);
                tile_qs_eps[tid] = vec4<f32>(spj.extra.x, spj.params.x, spj.params.y, f32(sj));
            } else {
                tile_pos_m[tid] = vec4<f32>(0.0);
                tile_qs_eps[tid] = vec4<f32>(0.0);
            }
            workgroupBarrier();

            if (i_valid) {
                let tile_end = min(WG, n - tile * WG);
                let g_mi = 0.055 * g_const * mass_i;
                let ke_qi = ke_const * charge_i;
                for (var k = 0u; k < tile_end; k = k + 1u) {
                    let j_global = tile * WG + k;
                    if (j_global == i) {
                        continue;
                    }
                    let pm = tile_pos_m[k];
                    let qse = tile_qs_eps[k];
                    let d_vec = pi - pm.xyz; // 从 j 指向 i
                    let r2_raw = dot(d_vec, d_vec);
                    let sigma_ij = max(0.5 * (sigma_i + max(qse.y, 0.02)), 0.02);

                    let soft = max(0.45 * sigma_ij, 0.04);
                    let r2 = r2_raw + soft * soft;
                    let inv_r = inverseSqrt(r2);
                    let inv_r3 = inv_r * inv_r * inv_r;
                    let coef = (-g_mi * pm.w + ke_qi * qse.x) * inv_r3;
                    force = force + clamp(d_vec * coef, vec3<f32>(-140.0), vec3<f32>(140.0));

                    let rc = 2.5 * sigma_ij;
                    if (r2_raw < rc * rc && r2_raw > 1e-10) {
                        let r = sqrt(r2_raw);
                        let sj = min(u32(max(qse.w, 0.0) + 0.5), n_species - 1u);
                        let eps_ij = get_eps(si, sj, n_species);
                        var f_mag = 0.0;
                        if (r < sigma_ij) {
                            let pen = (sigma_ij - r) / sigma_ij;
                            f_mag = f_mag + (380.0 / sigma_ij) * pen * pen;
                        }
                        if (eps_ij > 1e-5) {
                            let r_soft = max(r, 0.78 * sigma_ij);
                            let inv_r_s = 1.0 / r_soft;
                            let sr = sigma_ij * inv_r_s;
                            let sr2 = sr * sr;
                            let sr4 = sr2 * sr2;
                            let sr8 = sr4 * sr4;
                            let f_raw = 4.0 * eps_ij * (8.0 * sr8 - 4.0 * sr4) * inv_r_s;
                            let sc = 0.4;
                            let sc4 = sc * sc * sc * sc;
                            let sc8 = sc4 * sc4;
                            let f_rc = 4.0 * eps_ij * (8.0 * sc8 - 4.0 * sc4) / rc;
                            f_mag = f_mag + (f_raw - f_rc);
                        }
                        f_mag = clamp(f_mag, -220.0, 220.0);
                        force = force + (d_vec / r) * f_mag;
                    }
                }
            }
            workgroupBarrier();
        }
    }

    if (!i_valid) {
        return;
    }

    // 2. 显式引力质量中心（仅当 solid(geom, mass=M) 声明 mass > 0 且 G > 0 时产生引力，与 CPU / 2D GPU 严格一致）
    let n_obs = min(uni.dims.z, 64u);
    if (g_const > 0.0) {
        for (var k = 0u; k < n_obs; k = k + 1u) {
            let obs = obs_buf[k];
            if (obs.info.x == 0u && obs.b.w > 0.0) {
                let c = obs.a.xyz;
                let a_rad = max(obs.a.w, 0.12);
                let d_vec = c - pi;
                let r2_raw = dot(d_vec, d_vec);
                let a_mu = obs.b.w * g_const;
                let soft_c = max(0.55 * a_rad, 0.12);
                let r2 = r2_raw + soft_c * soft_c;
                let inv_r = inverseSqrt(r2);
                let inv_r3 = inv_r * inv_r * inv_r;
                force = force + d_vec * (mass_i * a_mu * inv_r3);
            }
        }
    }

    let dt = uni.bmin_dt.w;
    let grav = uni.grav_alpha.xyz;
    vi = vi + (force * inv_mass_i + grav) * dt;

    // 3. 3D Box-Muller 朗之万恒温器（NVE 时 alpha == 0 严格守恒角动量，NVT 精确控温）
    let alpha = clamp(uni.grav_alpha.w, 0.0, 0.25);
    if (alpha > 1e-5) {
        let target_t = max(uni.bmax_temp.w, 0.02);
        let base_seed = i * 1973u ^ (uni.dims.w * 9277u) ^ bitcast<u32>(pi.x) ^ (bitcast<u32>(pi.y) * 2654435761u) ^ (bitcast<u32>(pi.z) * 2246822519u);
        let u1 = clamp(pcg_u01(base_seed), 1e-6, 0.999999);
        let u2 = pcg_u01(base_seed ^ 0x9e3779b9u);
        let u3 = clamp(pcg_u01(base_seed ^ 0x85ebca6bu), 1e-6, 0.999999);
        let u4 = pcg_u01(base_seed ^ 0xc2b2ae35u);
        let r1 = sqrt(-2.0 * log(u1));
        let r2 = sqrt(-2.0 * log(u3));
        let gauss = vec3<f32>(
            r1 * cos(6.2831853 * u2),
            r1 * sin(6.2831853 * u2),
            r2 * cos(6.2831853 * u4),
        );
        let sigma_v = sqrt(target_t * inv_mass_i * alpha);
        let damp = sqrt(max(1.0 - alpha, 0.0));
        vi = vi * damp + gauss * sigma_v;
    }

    let v_max = 18.0;
    let spd2 = dot(vi, vi);
    if (spd2 > v_max * v_max) {
        vi = vi * (v_max / sqrt(spd2));
    }

    var p = pi + vi * dt;
    let bmin = uni.bmin_dt.xyz;
    let bmax = uni.bmax_temp.xyz;
    let rad = 0.45 * sigma_i;

    // 4. 3D 包围盒镜像弹性边界反射
    let lo_x = bmin.x + rad; let hi_x = max(bmax.x - rad, lo_x);
    let lo_y = bmin.y + rad; let hi_y = max(bmax.y - rad, lo_y);
    let lo_z = bmin.z + rad; let hi_z = max(bmax.z - rad, lo_z);
    if (p.x < lo_x) { p.x = clamp(lo_x + (lo_x - p.x) * wall_rest, lo_x, hi_x); if (vi.x < 0.0) { vi.x = -vi.x * wall_rest; } }
    if (p.x > hi_x) { p.x = clamp(hi_x - (p.x - hi_x) * wall_rest, lo_x, hi_x); if (vi.x > 0.0) { vi.x = -vi.x * wall_rest; } }
    if (p.y < lo_y) { p.y = clamp(lo_y + (lo_y - p.y) * wall_rest, lo_y, hi_y); if (vi.y < 0.0) { vi.y = -vi.y * wall_rest; } }
    if (p.y > hi_y) { p.y = clamp(hi_y - (p.y - hi_y) * wall_rest, lo_y, hi_y); if (vi.y > 0.0) { vi.y = -vi.y * wall_rest; } }
    if (p.z < lo_z) { p.z = clamp(lo_z + (lo_z - p.z) * wall_rest, lo_z, hi_z); if (vi.z < 0.0) { vi.z = -vi.z * wall_rest; } }
    if (p.z > hi_z) { p.z = clamp(hi_z - (p.z - hi_z) * wall_rest, lo_z, hi_z); if (vi.z > 0.0) { vi.z = -vi.z * wall_rest; } }

    // 5. 位置更新后执行 3D 障碍物碰撞（统一碰撞半径 0.45*sigma 与恢复系数 1 + wall_rest，含 Sphere / Box3D / 平底盖 Cylinder / Plane）
    let bounce = 1.0 + wall_rest;
    for (var k = 0u; k < n_obs; k = k + 1u) {
        let obs = obs_buf[k];
        if (obs.info.x == 0u) {
            let c = obs.a.xyz;
            let min_d = obs.a.w + rad;
            let d_vec = p - c;
            let r2_raw = dot(d_vec, d_vec);
            if (r2_raw < min_d * min_d) {
                let r = sqrt(max(r2_raw, 1e-10));
                let n_out = select(vec3<f32>(1.0, 0.0, 0.0), d_vec / r, r2_raw > 1e-10);
                p = c + n_out * min_d;
                let vn = dot(vi, n_out);
                if (vn < 0.0) {
                    vi = vi - bounce * vn * n_out;
                }
            }
        } else if (obs.info.x == 1u) {
            let c = obs.a.xyz;
            let half = obs.b.xyz;
            let rel = p - c;
            let cl = clamp(rel, -half, half);
            let dl = rel - cl;
            let d2 = dot(dl, dl);
            if (d2 < rad * rad) {
                var n_out = vec3<f32>(0.0, 0.0, 1.0);
                if (d2 > 1e-10) {
                    let d = sqrt(d2);
                    n_out = dl / d;
                    p = c + cl + n_out * rad;
                } else {
                    let px_pen = half.x - abs(rel.x);
                    let py_pen = half.y - abs(rel.y);
                    let pz_pen = half.z - abs(rel.z);
                    if (px_pen <= py_pen && px_pen <= pz_pen) {
                        let s = select(-1.0, 1.0, rel.x >= 0.0);
                        p.x = c.x + s * (half.x + rad);
                        n_out = vec3<f32>(s, 0.0, 0.0);
                    } else if (py_pen <= pz_pen) {
                        let s = select(-1.0, 1.0, rel.y >= 0.0);
                        p.y = c.y + s * (half.y + rad);
                        n_out = vec3<f32>(0.0, s, 0.0);
                    } else {
                        let s = select(-1.0, 1.0, rel.z >= 0.0);
                        p.z = c.z + s * (half.z + rad);
                        n_out = vec3<f32>(0.0, 0.0, s);
                    }
                }
                let vn = dot(vi, n_out);
                if (vn < 0.0) {
                    vi = vi - bounce * vn * n_out;
                }
            }
        } else if (obs.info.x == 2u) {
            // 精确平底盖有限圆柱 SDF 碰撞（与 CPU MatterSimState::collide_obs 严格一致）
            let b1 = obs.a.xyz;
            let b2 = obs.b.xyz;
            let cyl_r = obs.a.w;
            let ab = b2 - b1;
            let ax_len = length(ab);
            if (ax_len > 1e-6) {
                let u = ab / ax_len;
                let rel = p - b1;
                let s = dot(rel, u);
                if (s >= -rad && s <= ax_len + rad) {
                    let rvec = rel - u * s;
                    let rho = length(rvec);
                    if (rho < cyl_r + rad) {
                        var n_out = vec3<f32>(0.0, 0.0, 1.0);
                        var push = 0.0;
                        if (s >= 0.0 && s <= ax_len && rho <= cyl_r) {
                            let d_side = cyl_r - rho;
                            let d_b1 = s;
                            let d_b2 = ax_len - s;
                            if (d_side <= d_b1 && d_side <= d_b2) {
                                n_out = select(vec3<f32>(1.0, 0.0, 0.0), rvec / rho, rho > 1e-6);
                                push = d_side + rad;
                            } else if (d_b1 <= d_b2) {
                                n_out = -u;
                                push = d_b1 + rad;
                            } else {
                                n_out = u;
                                push = d_b2 + rad;
                            }
                        } else {
                            let rdir = select(vec3<f32>(0.0), rvec / rho, rho > 1e-6);
                            let closest = b1 + u * clamp(s, 0.0, ax_len) + rdir * min(rho, cyl_r);
                            let dv = p - closest;
                            let d = length(dv);
                            if (d < rad && d > 1e-6) {
                                n_out = dv / d;
                                push = rad - d;
                            }
                        }
                        if (push > 0.0) {
                            p = p + n_out * push;
                            let vn = dot(vi, n_out);
                            if (vn < 0.0) {
                                vi = vi - bounce * vn * n_out;
                            }
                        }
                    }
                }
            }
        } else if (obs.info.x == 3u) {
            // 3D 无限平面障碍物（a.xyz = origin, a.w = half_thickness, b.xyz = unit_normal）
            let n_dir = obs.b.xyz;
            let d = dot(p - obs.a.xyz, n_dir);
            let min_d = obs.a.w + rad;
            if (abs(d) < min_d) {
                let s = select(-1.0, 1.0, d >= 0.0);
                let n_out = n_dir * s;
                p = p + n_out * (min_d - abs(d));
                let vn = dot(vi, n_out);
                if (vn < 0.0) {
                    vi = vi - bounce * vn * n_out;
                }
            }
        }
    }

    pos_out[i] = vec4<f32>(p, f32(si));
    vel_out[i] = vec4<f32>(vi, 0.0);

    // 零拷贝直接写入供 Math3DGpu 软光斑渲染管线消费的 3D 精灵缓冲
    let spd_norm = clamp(sqrt(dot(vi, vi)) / 5.5, 0.0, 1.0);
    let disp_p = p * uni.display_scale.xyz;
    sprite_out[i] = GpuSprite3D(
        vec4<f32>(disp_p, sigma_i * 0.95),
        vec4<f32>(col_i.rgb, spd_norm),
    );
}
