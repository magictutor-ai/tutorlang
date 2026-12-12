struct MatterUniforms {
    dims: vec4<u32>,    // x: n_particles, y: grid_nx, z: grid_ny, w: n_species
    counts: vec4<u32>,  // x: n_obstacles, y: n_membranes, z: n_blocks, w: frame_seed
    bounds: vec4<f32>,  // (x0, x1, y0, y1)
    phys0: vec4<f32>,   // x: dt, y: temperature, z: gravity_x, w: gravity_y
    phys1: vec4<f32>,   // x: cell_w, y: cell_h, z: max_sigma, w: thermostat_alpha
    phys2: vec4<f32>,   // x: G (grav_const), y: k_e (coulomb_const), z: wall_restitution, w: softening_sq
};

struct GpuSpecies {
    params: vec4<f32>,  // x: sigma, y: eps, z: mass, w: inv_mass
    color: vec4<f32>,   // rgba
    extra: vec4<f32>,   // x: charge, yzw: reserved
};

struct GpuObstacle {
    kind_info: vec4<u32>, // x: kind(0=circle,1=rect,2=seg,3=poly), y: p_start, z: p_count, w: allow_mask (membranes)
    a: vec4<f32>,
    b: vec4<f32>,
};

// 严格遵守 WebGPU 默认 max_storage_buffers_per_shader_stage == 8（仅使用 7 个存储缓冲）：
// grid_buf 分区布局（共 12436 u32）：
//   [0 .. 4096)       cell_counts
//   [4096 .. 8192)    cell_offsets
//   [8192 .. 12288)   cell_cursors
//   [12288 .. 12304)  block_sums (max 16 blocks)
//   [12304 .. 12308)  stats [wall_impulse_milli, ke_milli, 0, 0]
//   [12308 .. 12436)  body_imp[16] (每刚体 8 个 bitcast<u32>(f32): imp_x, imp_y, torque, mag, side_+x, side_-x, side_+y, side_-y)
const OFF_COUNTS: u32 = 0u;
const OFF_OFFSETS: u32 = 4096u;
const OFF_CURSORS: u32 = 8192u;
const OFF_BLOCKS: u32 = 12288u;
const OFF_STATS: u32 = 12304u;
const OFF_BODY_IMP: u32 = 12308u;
const MAX_BODIES: u32 = 16u;
const BODY_STRIDE: u32 = 8u;

@group(0) @binding(0) var<uniform> uni: MatterUniforms;
@group(0) @binding(1) var<storage, read_write> part_a: array<vec4<f32>>;    // (px, py, vx, vy)
@group(0) @binding(2) var<storage, read_write> part_b: array<vec4<f32>>;    // sorted (px, py, vx, vy)
@group(0) @binding(3) var<storage, read_write> sp_ab: array<u32>;           // [0..N) sp_a, [N..2N) sp_b
@group(0) @binding(4) var<storage, read_write> grid_buf: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> species_buf: array<GpuSpecies>;
@group(0) @binding(6) var<storage, read> eps_mat: array<f32>;
@group(0) @binding(7) var<storage, read> obs_mem_buf: array<GpuObstacle>;   // [0..n_obs) obs, [n_obs..n_obs+n_mem) mem, [..+n_body_obs) bodies

const WG_SCAN: u32 = 256u;
var<workgroup> scan_ws: array<u32, 256>;
/// 256 宽共享内存瓦片，用于长程万有引力与库仑静电力 Tiled O(N^2) 并行累加：(px, py, mass, charge) + 逐对 sigma
var<workgroup> tile_pmq: array<vec4<f32>, 256>;
var<workgroup> tile_sigma: array<f32, 256>;

fn pcg_u01(seed_in: u32) -> f32 {
    var state = seed_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let h = (word >> 22u) ^ word;
    return (f32(h) + 0.5) * (1.0 / 4294967296.0);
}

fn atomic_add_f32(slot: u32, delta: f32) {
    if (!(abs(delta) >= 1e-9)) {
        return;
    }
    var old_bits = atomicLoad(&grid_buf[slot]);
    loop {
        let new_val = bitcast<f32>(old_bits) + delta;
        let new_bits = bitcast<u32>(new_val);
        let res = atomicCompareExchangeWeak(&grid_buf[slot], old_bits, new_bits);
        if (res.exchanged) {
            break;
        }
        old_bits = res.old_value;
    }
}

fn cell_coord(p: vec2<f32>) -> vec2<u32> {
    let gx = uni.dims.y;
    let gy = uni.dims.z;
    let cx = clamp(i32(floor((p.x - uni.bounds.x) / max(uni.phys1.x, 1e-4))), 0, i32(gx) - 1);
    let cy = clamp(i32(floor((p.y - uni.bounds.z) / max(uni.phys1.y, 1e-4))), 0, i32(gy) - 1);
    return vec2<u32>(u32(cx), u32(cy));
}

fn cell_idx(c: vec2<u32>) -> u32 {
    return c.y * uni.dims.y + c.x;
}

// ---------- 1. CLEAR GRID & STATS ----------

@compute @workgroup_size(256, 1, 1)
fn matter_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_cells = uni.dims.y * uni.dims.z;
    if (gid.x < n_cells) {
        atomicStore(&grid_buf[OFF_COUNTS + gid.x], 0u);
        atomicStore(&grid_buf[OFF_OFFSETS + gid.x], 0u);
        atomicStore(&grid_buf[OFF_CURSORS + gid.x], 0u);
    }
    if (gid.x < uni.counts.z) {
        atomicStore(&grid_buf[OFF_BLOCKS + gid.x], 0u);
    }
}

@compute @workgroup_size(1, 1, 1)
fn matter_clear_stats() {
    atomicStore(&grid_buf[OFF_STATS + 0u], 0u);
    atomicStore(&grid_buf[OFF_STATS + 1u], 0u);
    atomicStore(&grid_buf[OFF_STATS + 2u], 0u);
    atomicStore(&grid_buf[OFF_STATS + 3u], 0u);
    for (var k = 0u; k < MAX_BODIES * BODY_STRIDE; k = k + 1u) {
        atomicStore(&grid_buf[OFF_BODY_IMP + k], 0u);
    }
}

// ---------- 2. COUNT PARTICLES PER CELL ----------

@compute @workgroup_size(256, 1, 1)
fn matter_count_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= uni.dims.x) {
        return;
    }
    let cid = cell_idx(cell_coord(part_a[i].xy));
    atomicAdd(&grid_buf[OFF_COUNTS + cid], 1u);
}

// ---------- 3. BLELLOCH PARALLEL PREFIX SUM ----------

@compute @workgroup_size(256, 1, 1)
fn matter_prefix_sum_blocks(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let bid = wid.x;
    let n_cells = uni.dims.y * uni.dims.z;
    let elt = bid * WG_SCAN + tid;
    if (elt < n_cells) {
        scan_ws[tid] = atomicLoad(&grid_buf[OFF_COUNTS + elt]);
    } else {
        scan_ws[tid] = 0u;
    }
    var d = WG_SCAN >> 1u;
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
        atomicStore(&grid_buf[OFF_BLOCKS + bid], scan_ws[WG_SCAN - 1u]);
        scan_ws[WG_SCAN - 1u] = 0u;
    }
    var dd = 1u;
    var off2 = WG_SCAN >> 1u;
    while (dd < WG_SCAN) {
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

@compute @workgroup_size(256, 1, 1)
fn matter_prefix_sum_top(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_blocks = uni.counts.z;
    if (tid < n_blocks) {
        scan_ws[tid] = atomicLoad(&grid_buf[OFF_BLOCKS + tid]);
    } else {
        scan_ws[tid] = 0u;
    }
    var d = WG_SCAN >> 1u;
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
        scan_ws[WG_SCAN - 1u] = 0u;
    }
    var dd = 1u;
    var off2 = WG_SCAN >> 1u;
    while (dd < WG_SCAN) {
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
    if (tid < n_blocks) {
        atomicStore(&grid_buf[OFF_BLOCKS + tid], scan_ws[tid]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn matter_add_block_offsets(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let n_cells = uni.dims.y * uni.dims.z;
    if (gid.x < n_cells) {
        let off = atomicLoad(&grid_buf[OFF_OFFSETS + gid.x]) + atomicLoad(&grid_buf[OFF_BLOCKS + wid.x]);
        atomicStore(&grid_buf[OFF_OFFSETS + gid.x], off);
        atomicStore(&grid_buf[OFF_CURSORS + gid.x], off);
    }
}

// ---------- 4. SCATTER PARTICLES INTO SPATIALLY COHERENT SOA ----------

@compute @workgroup_size(256, 1, 1)
fn matter_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = uni.dims.x;
    if (i >= n) {
        return;
    }
    let pv = part_a[i];
    let cid = cell_idx(cell_coord(pv.xy));
    let dst = atomicAdd(&grid_buf[OFF_CURSORS + cid], 1u);
    if (dst < n) {
        part_b[dst] = pv;
        sp_ab[n + dst] = sp_ab[i];
    }
}

// ---------- 5. OBSTACLE / MEMBRANE COLLISION HELPER ----------

fn collide_obstacle_vel(
    p_in: vec2<f32>,
    v_in: vec2<f32>,
    rad: f32,
    obs: GpuObstacle,
    b_vel: vec2<f32>,
    wall_rest: f32,
) -> vec4<f32> {
    var p = p_in;
    var v = v_in;
    let bounce = 1.0 + wall_rest;
    let kind = obs.kind_info.x;
    if (kind == 0u) {
        let c = obs.a.xy;
        let min_d = obs.a.z + rad;
        let d_vec = p - c;
        let dist = length(d_vec);
        if (dist < min_d) {
            let n = select(vec2<f32>(1.0, 0.0), d_vec / dist, dist > 1e-5);
            p = c + n * min_d;
            let vn = dot(v - b_vel, n);
            if (vn < 0.0) {
                v = v - bounce * vn * n;
            }
        }
    } else if (kind == 1u) {
        let c = obs.a.xy;
        let hx = obs.a.z;
        let hy = obs.a.w;
        let cr = obs.b.x;
        let sr = obs.b.y;
        let rel = p - c;
        let lx = rel.x * cr + rel.y * sr;
        let ly = -rel.x * sr + rel.y * cr;
        let cx = clamp(lx, -hx, hx);
        let cy = clamp(ly, -hy, hy);
        let dl = vec2<f32>(lx - cx, ly - cy);
        let d2 = dot(dl, dl);
        if (d2 < rad * rad) {
            var lnx = 0.0;
            var lny = 1.0;
            var px = cx;
            var py = cy;
            if (d2 > 1e-8) {
                let d = sqrt(d2);
                lnx = dl.x / d;
                lny = dl.y / d;
                px = cx + lnx * rad;
                py = cy + lny * rad;
            } else {
                let pen_x = hx - abs(lx);
                let pen_y = hy - abs(ly);
                if (pen_x < pen_y) {
                    lnx = select(-1.0, 1.0, lx >= 0.0);
                    lny = 0.0;
                    px = lnx * (hx + rad);
                    py = ly;
                } else {
                    lnx = 0.0;
                    lny = select(-1.0, 1.0, ly >= 0.0);
                    px = lx;
                    py = lny * (hy + rad);
                }
            }
            p = vec2<f32>(c.x + px * cr - py * sr, c.y + px * sr + py * cr);
            let n = vec2<f32>(lnx * cr - lny * sr, lnx * sr + lny * cr);
            let vn = dot(v - b_vel, n);
            if (vn < 0.0) {
                v = v - bounce * vn * n;
            }
        }
    } else if (kind == 2u) {
        let a = obs.a.xy;
        let b = obs.a.zw;
        let min_d = obs.b.x + rad;
        let ab = b - a;
        let len2 = max(dot(ab, ab), 1e-8);
        let t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
        let q = a + ab * t;
        let d_vec = p - q;
        let dist = length(d_vec);
        if (dist < min_d) {
            let n = select(vec2<f32>(0.0, 1.0), d_vec / dist, dist > 1e-5);
            p = q + n * min_d;
            let vn = dot(v - b_vel, n);
            if (vn < 0.0) {
                v = v - bounce * vn * n;
            }
        }
    }
    return vec4<f32>(p.x, p.y, v.x, v.y);
}

// ---------- 6. 3x3 SHORT-RANGE + WORKGROUP-TILED LONG-RANGE (GRAVITY + COULOMB) + THERMOSTAT ----------

@compute @workgroup_size(256, 1, 1)
fn matter_integrate(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = gid.x;
    let tid = lid.x;
    let n = uni.dims.x;
    let n_obs = uni.counts.x & 0xFFFFu;
    let n_body_obs = uni.counts.x >> 16u;
    let n_mem = uni.counts.y & 0xFFFFu;
    let n_bodies = min(uni.counts.y >> 16u, MAX_BODIES);
    let g_const = uni.phys2.x;
    let ke_const = uni.phys2.y;
    let wall_rest = uni.phys2.z;
    let _soft_sq_unused = uni.phys2.w;

    let i_valid = i < n;
    var pi = vec2<f32>(0.0, 0.0);
    var vi = vec2<f32>(0.0, 0.0);
    var si = 0u;
    var sigma_i = 0.1;
    var mass_i = 1.0;
    var inv_mass_i = 1.0;
    var charge_i = 0.0;
    var force = vec2<f32>(0.0, 0.0);

    if (i_valid) {
        let pv_i = part_b[i];
        pi = pv_i.xy;
        vi = pv_i.zw;
        si = sp_ab[n + i];
        let sp_i = species_buf[si];
        sigma_i = sp_i.params.x;
        mass_i = sp_i.params.z;
        inv_mass_i = sp_i.params.w;
        charge_i = sp_i.extra.x;
        let n_species = max(uni.dims.w, 1u);

        // 1. O(N) 3x3 邻域短程力（Mie(8,4) 范德华吸引/排斥 + 软核防重叠）
        let c0 = cell_coord(pi);
        let gx = i32(uni.dims.y);
        let gy = i32(uni.dims.z);
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            let ny_i = i32(c0.y) + dy;
            if (ny_i < 0 || ny_i >= gy) {
                continue;
            }
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let nx_i = i32(c0.x) + dx;
                if (nx_i < 0 || nx_i >= gx) {
                    continue;
                }
                let cid = u32(ny_i) * uni.dims.y + u32(nx_i);
                let start = atomicLoad(&grid_buf[OFF_OFFSETS + cid]);
                let cnt = atomicLoad(&grid_buf[OFF_COUNTS + cid]);
                let end = min(start + cnt, n);
                for (var j = start; j < end; j = j + 1u) {
                    if (j == i) {
                        continue;
                    }
                    let pj = part_b[j].xy;
                    let d_vec = pi - pj;
                    let r2 = dot(d_vec, d_vec);
                    let sj = sp_ab[n + j];
                    let sigma_ij = max(0.5 * (sigma_i + species_buf[sj].params.x), 0.02);
                    let rc = 2.5 * sigma_ij;
                    if (r2 >= rc * rc || r2 < 1e-10) {
                        continue;
                    }
                    let eps_ij = eps_mat[si * n_species + sj];
                    let r = sqrt(r2);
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

    // 2. Workgroup Shared-Memory Tiled O(N^2) 长程力叠加（万有引力 G + 库仑静电力 k_e；严格统一控制流以符合 WebGPU workgroupBarrier 规范）
    if (g_const > 0.0 || ke_const > 0.0) {
        let num_tiles = (n + WG_SCAN - 1u) / WG_SCAN;
        for (var tile = 0u; tile < num_tiles; tile = tile + 1u) {
            let j_idx = tile * WG_SCAN + tid;
            if (j_idx < n) {
                let pj = part_b[j_idx].xy;
                let sp_j = species_buf[sp_ab[n + j_idx]];
                tile_pmq[tid] = vec4<f32>(pj.x, pj.y, sp_j.params.z, sp_j.extra.x);
                tile_sigma[tid] = sp_j.params.x;
            } else {
                tile_pmq[tid] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                tile_sigma[tid] = 0.02;
            }
            workgroupBarrier();
            if (i_valid) {
                let tile_end = min(WG_SCAN, n - tile * WG_SCAN);
                let g_mi = 0.055 * g_const * mass_i;
                let ke_qi = ke_const * charge_i;
                for (var k = 0u; k < tile_end; k = k + 1u) {
                    let j_global = tile * WG_SCAN + k;
                    if (j_global == i) {
                        continue;
                    }
                    let pmq = tile_pmq[k];
                    let d_vec = pi - pmq.xy; // 从 j 指向 i
                    let sigma_ij = max(0.5 * (sigma_i + tile_sigma[k]), 0.02);
                    let soft_ij = max(0.45 * sigma_ij, 0.04);
                    let r2 = dot(d_vec, d_vec) + soft_ij * soft_ij;
                    let inv_r = inverseSqrt(r2);
                    let inv_r3 = inv_r * inv_r * inv_r;
                    // 引力吸引（沿 -d_vec 指向 j）+ 库仑同号相斥/异号相吸（沿 +q_i*q_j*d_vec）
                    let coef = (-g_mi * pmq.z + ke_qi * pmq.w) * inv_r3;
                    let f_pair = clamp(d_vec * coef, vec2<f32>(-140.0), vec2<f32>(140.0));
                    force = force + f_pair;
                }
            }
            workgroupBarrier();
        }
    }

    if (i_valid) {
        // 3. 显式引力质量中心（仅当 solid(geom, mass=M) 声明 mass > 0 且 G > 0 时产生中心引力，与 CPU/3D GPU 严格一致）
        if (g_const > 0.0) {
            for (var k = 0u; k < n_obs; k = k + 1u) {
                let obs = obs_mem_buf[k];
                if (obs.kind_info.x == 0u && obs.a.w > 0.0) {
                    let c = obs.a.xy;
                    let a_rad = obs.a.z;
                    let a_mu = obs.a.w * g_const;
                    let d_vec = c - pi;
                    let soft_c = max(0.55 * a_rad, 0.12);
                    let r2 = dot(d_vec, d_vec) + soft_c * soft_c;
                    let inv_r = inverseSqrt(r2);
                    let inv_r3 = inv_r * inv_r * inv_r;
                    force = force + d_vec * (mass_i * a_mu * inv_r3);
                }
            }
        }

        let dt = uni.phys0.x;
        let grav = uni.phys0.zw;
        vi = vi + (force * inv_mass_i + grav) * dt;

        // 精确 2D Box-Muller 高斯朗之万恒温器（严格满足 E[0.5*m*v^2] = T，消除均匀分布 20% 偏低）
        let target_t = max(uni.phys0.y, 0.02);
        let alpha = clamp(uni.phys1.w, 0.0, 0.25);
        if (alpha > 0.0) {
            let px_bits = bitcast<u32>(pi.x);
            let py_bits = bitcast<u32>(pi.y);
            let base_seed = i * 1973u ^ (uni.counts.w * 9277u) ^ px_bits ^ (py_bits * 2654435761u);
            let u1 = clamp(pcg_u01(base_seed), 1e-6, 0.999999);
            let u2 = pcg_u01(base_seed ^ 0x9e3779b9u);
            let r_bm = sqrt(-2.0 * log(u1));
            let th_bm = 6.2831853 * u2;
            let gauss = vec2<f32>(r_bm * cos(th_bm), r_bm * sin(th_bm));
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
        let rad = 0.45 * sigma_i;
        var wall_imp = 0.0;

        let lo_x = uni.bounds.x + rad;
        let hi_x = max(uni.bounds.y - rad, lo_x);
        if (p.x < lo_x) {
            p.x = clamp(lo_x + (lo_x - p.x) * wall_rest, lo_x, hi_x);
            if (vi.x < 0.0) {
                wall_imp = wall_imp + (1.0 + wall_rest) * mass_i * abs(vi.x);
                vi.x = -vi.x * wall_rest;
            }
        } else if (p.x > hi_x) {
            p.x = clamp(hi_x - (p.x - hi_x) * wall_rest, lo_x, hi_x);
            if (vi.x > 0.0) {
                wall_imp = wall_imp + (1.0 + wall_rest) * mass_i * abs(vi.x);
                vi.x = -vi.x * wall_rest;
            }
        }
        let lo_y = uni.bounds.z + rad;
        let hi_y = max(uni.bounds.w - rad, lo_y);
        if (p.y < lo_y) {
            p.y = clamp(lo_y + (lo_y - p.y) * wall_rest, lo_y, hi_y);
            if (vi.y < 0.0) {
                wall_imp = wall_imp + (1.0 + wall_rest) * mass_i * abs(vi.y);
                vi.y = -vi.y * wall_rest;
            }
        } else if (p.y > hi_y) {
            p.y = clamp(hi_y - (p.y - hi_y) * wall_rest, lo_y, hi_y);
            if (vi.y > 0.0) {
                wall_imp = wall_imp + (1.0 + wall_rest) * mass_i * abs(vi.y);
                vi.y = -vi.y * wall_rest;
            }
        }

        for (var k = 0u; k < n_obs; k = k + 1u) {
            let res = collide_obstacle_vel(p, vi, rad, obs_mem_buf[k], vec2<f32>(0.0), wall_rest);
            p = res.xy;
            vi = res.zw;
        }

        let sp_bit = 1u << min(si, 30u);
        for (var k = 0u; k < n_mem; k = k + 1u) {
            let m = obs_mem_buf[n_obs + k];
            if ((m.kind_info.w & sp_bit) == 0u) {
                let res = collide_obstacle_vel(p, vi, rad, m, vec2<f32>(0.0), wall_rest);
                p = res.xy;
                vi = res.zw;
            }
        }

        // 受控刚体碰撞与反作用冲量/力矩/4 面法向分面冲量统计（支持最多 16 刚体，直接 f32 CAS 累加）
        for (var k = 0u; k < n_body_obs; k = k + 1u) {
            let bo = obs_mem_buf[n_obs + n_mem + k];
            let b_idx = bo.kind_info.w & 0xFu;
            let b_vel = bo.b.zw;
            let v_before = vi;
            let res = collide_obstacle_vel(p, vi, rad, bo, b_vel, wall_rest);
            p = res.xy;
            vi = res.zw;
            let dp = (v_before - vi) * mass_i;
            let mag = length(dp);
            if (mag > 1e-7 && b_idx < n_bodies) {
                let b_center = select(bo.a.xy, 0.5 * (bo.a.xy + bo.a.zw), bo.kind_info.x == 2u);
                let r_arm = p - b_center;
                let tau = r_arm.x * dp.y - r_arm.y * dp.x;
                let base = OFF_BODY_IMP + b_idx * BODY_STRIDE;
                atomic_add_f32(base + 0u, dp.x);
                atomic_add_f32(base + 1u, dp.y);
                atomic_add_f32(base + 2u, tau);
                atomic_add_f32(base + 3u, mag);
                // 按被撞面外法向 n = -dp / |dp| 归入 +x(4) / -x(5) / +y(6) / -y(7) 分面冲量
                let nx = -dp.x;
                let ny = -dp.y;
                if (abs(nx) >= abs(ny)) {
                    let s_off = select(5u, 4u, nx >= 0.0);
                    atomic_add_f32(base + s_off, mag);
                } else {
                    let s_off = select(7u, 6u, ny >= 0.0);
                    atomic_add_f32(base + s_off, mag);
                }
            }
        }

        part_a[i] = vec4<f32>(p.x, p.y, vi.x, vi.y);
        sp_ab[i] = si;

        if (wall_imp > 0.0) {
            atomicAdd(&grid_buf[OFF_STATS + 0u], u32(min(wall_imp * 1000.0, 5000000.0)));
        }
        let ke = 0.5 * mass_i * dot(vi, vi);
        atomicAdd(&grid_buf[OFF_STATS + 1u], u32(min(ke * 1000.0, 5000000.0)));
    }
}
