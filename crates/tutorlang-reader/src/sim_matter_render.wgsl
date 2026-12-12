struct RenderUniforms {
    bounds: vec4<f32>,    // (x0, x1, y0, y1)
    uv_rect: vec4<f32>,   // (u0, v0, u1, v1)
    style: vec4<f32>,     // x: opacity, y: radius_scale, z: is_light, w: aspect_x_over_y
    grid_info: vec4<f32>, // x: grid_nx, y: grid_ny, z: cell_w, w: cell_h
    bond_cfg: vec4<f32>,  // x: draw_bonds(0/1), y: cutoff_mult, z: bond_half_w_world, w: n_particles
};

struct GpuSpecies {
    params: vec4<f32>,  // x: sigma, y: eps, z: mass, w: inv_mass
    color: vec4<f32>,   // rgba
    extra: vec4<f32>,   // x: charge, yzw: reserved
};

@group(0) @binding(0) var<uniform> r_uni: RenderUniforms;
@group(0) @binding(1) var<storage, read> part_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sp_buf: array<u32>;
@group(0) @binding(3) var<storage, read> species_buf: array<GpuSpecies>;
@group(0) @binding(4) var<storage, read> grid_buf: array<u32>;

const OFF_COUNT: u32 = 0u;
const OFF_OFFSET: u32 = 4096u;
const OFF_SORTED: u32 = 8192u;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) speed_norm: f32,
};

@vertex
fn vs_matter(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = quad[vid];
    let pv = part_buf[iid];
    let wp = pv.xy;
    let wv = pv.zw;
    let sp = species_buf[sp_buf[iid]];
    let rad_world = sp.params.x * 0.52 * r_uni.style.y;

    let bx0 = r_uni.bounds.x;
    let bx1 = r_uni.bounds.y;
    let by0 = r_uni.bounds.z;
    let by1 = r_uni.bounds.w;
    let vx0 = mix(bx0, bx1, r_uni.uv_rect.x);
    let vx1 = mix(bx0, bx1, r_uni.uv_rect.z);
    let vy0 = mix(by0, by1, r_uni.uv_rect.y);
    let vy1 = mix(by0, by1, r_uni.uv_rect.w);

    let cx = ((wp.x - vx0) / max(vx1 - vx0, 1e-5)) * 2.0 - 1.0;
    let cy = ((wp.y - vy0) / max(vy1 - vy0, 1e-5)) * 2.0 - 1.0;
    let rx_ndc = (rad_world / max(vx1 - vx0, 1e-5)) * 2.0;
    let ry_ndc = (rad_world / max(vy1 - vy0, 1e-5)) * 2.0;

    var out: VsOut;
    out.pos = vec4<f32>(cx + corner.x * rx_ndc, cy + corner.y * ry_ndc, 0.0, 1.0);
    out.local = corner;
    out.color = sp.color;
    out.speed_norm = clamp(length(wv) / 6.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_matter(in: VsOut) -> @location(0) vec4<f32> {
    let r = length(in.local);
    if (r > 1.0) {
        discard;
    }
    let aa = 1.0 - smoothstep(0.76, 1.0, r);
    let light_dir = normalize(vec2<f32>(-0.35, 0.45));
    let spec = pow(max(0.0, 1.0 - length(in.local - light_dir * 0.45)), 3.0) * 0.34;
    let rim = smoothstep(0.68, 0.94, r);
    let rim_col = select(vec3<f32>(0.06, 0.09, 0.16), vec3<f32>(1.0, 1.0, 1.0), r_uni.style.z > 0.5);
    let hot_tint = vec3<f32>(1.0, 0.95, 0.85);
    var rgb = mix(in.color.rgb, hot_tint, in.speed_norm * 0.14) + vec3<f32>(spec);
    rgb = mix(rgb, rim_col, rim * 0.38);
    let alpha = clamp(in.color.a * r_uni.style.x * aa, 0.0, 1.0);
    return vec4<f32>(rgb * alpha, alpha);
}

// ---------- M4 GPU MICRO-VIEW NEAREST-NEIGHBOR CRYSTAL/LIQUID BONDS (6 slots × 6 verts = 36 verts / particle) ----------

struct BondOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) edge: f32,
};

@vertex
fn vs_bond(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> BondOut {
    var out: BondOut;
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.color = vec4<f32>(0.0);
    out.edge = 0.0;

    if (r_uni.bond_cfg.x < 0.5) {
        return out;
    }
    let slot = vid / 6u;
    let v_in = vid % 6u;

    let pv = part_buf[iid];
    let pi = pv.xy;
    let spi = species_buf[sp_buf[iid]];
    let sig_i = spi.params.x;

    let bx0 = r_uni.bounds.x;
    let bx1 = r_uni.bounds.y;
    let by0 = r_uni.bounds.z;
    let by1 = r_uni.bounds.w;
    let vx0 = mix(bx0, bx1, r_uni.uv_rect.x);
    let vx1 = mix(bx0, bx1, r_uni.uv_rect.z);
    let vy0 = mix(by0, by1, r_uni.uv_rect.y);
    let vy1 = mix(by0, by1, r_uni.uv_rect.w);

    // 视野外粒子零成本早退（微观窗口通常仅覆盖 10~25% 区域）
    let margin = sig_i * 2.2;
    if (pi.x < vx0 - margin || pi.x > vx1 + margin || pi.y < vy0 - margin || pi.y > vy1 + margin) {
        return out;
    }

    let gnx = i32(r_uni.grid_info.x);
    let gny = i32(r_uni.grid_info.y);
    let cw = max(r_uni.grid_info.z, 1e-4);
    let ch = max(r_uni.grid_info.w, 1e-4);
    let cx = clamp(i32(floor((pi.x - bx0) / cw)), 0, gnx - 1);
    let cy = clamp(i32(floor((pi.y - by0) / ch)), 0, gny - 1);

    var found: u32 = 0u;
    var pj = vec2<f32>(0.0);
    var col_j = spi.color.rgb;
    var strength: f32 = 0.0;
    var hit = false;

    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let ny = cy + dy;
        if (ny < 0 || ny >= gny) { continue; }
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let nx = cx + dx;
            if (nx < 0 || nx >= gnx) { continue; }
            let cid = u32(ny * gnx + nx);
            let start = grid_buf[OFF_OFFSET + cid];
            let cnt = grid_buf[OFF_COUNT + cid];
            let n_total = u32(r_uni.bond_cfg.w);
            let end_j = min(min(start + cnt, start + 32u), n_total);
            // part_buf 在 matter_integrate 落盘后已按空间哈希桶连续排序，直接按 [start, end_j) 遍历（与 compute 内核完全一致）
            for (var j = start; j < end_j; j = j + 1u) {
                if (j <= iid) { continue; }
                let q = part_buf[j].xy;
                let spj = species_buf[sp_buf[j]];
                let sig_ij = 0.5 * (sig_i + spj.params.x);
                let cut = sig_ij * r_uni.bond_cfg.y;
                let dvec = q - pi;
                let d2 = dot(dvec, dvec);
                if (d2 > 1e-6 && d2 < cut * cut) {
                    if (found == slot) {
                        pj = q;
                        col_j = spj.color.rgb;
                        let dist = sqrt(d2);
                        strength = clamp((cut - dist) / max(cut - 0.96 * sig_ij, 1e-4), 0.18, 1.0);
                        hit = true;
                        break;
                    }
                    found = found + 1u;
                }
            }
            if (hit) { break; }
        }
        if (hit) { break; }
    }
    if (!hit) {
        return out;
    }

    let p0_ndc = vec2<f32>(
        ((pi.x - vx0) / max(vx1 - vx0, 1e-5)) * 2.0 - 1.0,
        ((pi.y - vy0) / max(vy1 - vy0, 1e-5)) * 2.0 - 1.0,
    );
    let p1_ndc = vec2<f32>(
        ((pj.x - vx0) / max(vx1 - vx0, 1e-5)) * 2.0 - 1.0,
        ((pj.y - vy0) / max(vy1 - vy0, 1e-5)) * 2.0 - 1.0,
    );
    let dir = p1_ndc - p0_ndc;
    let dlen = max(length(dir), 1e-5);
    let tang = dir / dlen;
    let perp = vec2<f32>(-tang.y, tang.x);
    let hw_ndc = clamp((r_uni.bond_cfg.z / max(vx1 - vx0, 1e-5)) * 2.0, 0.005, 0.028);

    // 2 triangles forming a quad along p0 -> p1
    var along = 0.0;
    var side = -1.0;
    if (v_in == 0u) { along = 0.0; side = -1.0; }
    else if (v_in == 1u) { along = 1.0; side = -1.0; }
    else if (v_in == 2u) { along = 1.0; side =  1.0; }
    else if (v_in == 3u) { along = 0.0; side = -1.0; }
    else if (v_in == 4u) { along = 1.0; side =  1.0; }
    else { along = 0.0; side =  1.0; }

    let pos_ndc = mix(p0_ndc, p1_ndc, along) + perp * (side * hw_ndc);
    let base_rgb = mix(spi.color.rgb, col_j, 0.5);
    let bond_rgb = select(
        mix(base_rgb, vec3<f32>(0.94, 0.97, 1.0), 0.48),
        mix(base_rgb, vec3<f32>(0.10, 0.16, 0.28), 0.45),
        r_uni.style.z > 0.5,
    );
    let alpha = clamp(strength * 0.86 * r_uni.style.x, 0.0, 0.90);

    out.pos = vec4<f32>(pos_ndc, 0.0, 1.0);
    out.color = vec4<f32>(bond_rgb, alpha);
    out.edge = side;
    return out;
}

@fragment
fn fs_bond(in: BondOut) -> @location(0) vec4<f32> {
    let aa = 1.0 - smoothstep(0.55, 1.0, abs(in.edge));
    let a = in.color.a * aa;
    return vec4<f32>(in.color.rgb * a, a);
}
