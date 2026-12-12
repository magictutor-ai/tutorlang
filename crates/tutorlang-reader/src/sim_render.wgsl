struct SimUniforms {
    dims: vec4<u32>,
    flags: vec4<u32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
    params2: vec4<f32>,
    params3: vec4<f32>,
    arrow_cfg: vec4<u32>,
};

struct ViewportUniforms {
    uv_rect: vec4<f32>, // (u0, v0, u1, v1) 当前视口裁剪后的物理场 UV 子区间
    style0: vec4<f32>,  // (vmin, vmax, opacity, zoom_scale)
    flags: vec4<u32>,   // (cmap_id, draw_arrows, arrow_nx, arrow_ny)
    extra: vec4<u32>,   // (is_light, layer_mask, 0, 0)
};

@group(0) @binding(0) var<uniform> uni: SimUniforms;
@group(0) @binding(1) var<storage, read> vel_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> fields: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dye_solid: array<vec4<f32>>;

@group(1) @binding(0) var<uniform> vp_uni: ViewportUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32((vid >> 1u) & 1u) * 4 - 1);
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    // 屏幕 UV: 左下(0,0) -> 右上(1,1) 映射到当前视口裁剪的物理场子区间 uv_rect
    let raw_uv = vec2<f32>((x + 1.0) * 0.5, (y + 1.0) * 0.5);
    out.uv = mix(vp_uni.uv_rect.xy, vp_uni.uv_rect.zw, raw_uv);
    return out;
}

fn read_scalar(ix: i32, iy: i32) -> f32 {
    let cx = clamp(ix, 0, i32(uni.dims.x) - 1);
    let cy = clamp(iy, 0, i32(uni.dims.y) - 1);
    return fields[u32(cy) * uni.dims.x + u32(cx)].w;
}

fn read_solid(ix: i32, iy: i32) -> f32 {
    let cx = clamp(ix, 0, i32(uni.dims.x) - 1);
    let cy = clamp(iy, 0, i32(uni.dims.y) - 1);
    return dye_solid[u32(cy) * uni.dims.x + u32(cx)].z;
}

fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
}

fn catmull_rom_deriv(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    return 0.5 * ((-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2);
}

// 单次 16-tap Catmull-Rom 同步返回 (val, df/dgx, df/dgy)，将原先 5×16=80-tap 带宽降至 1/5 且零额外显存
fn sample_bicubic_val_grad(uv: vec2<f32>) -> vec3<f32> {
    let gx = uv.x * f32(uni.dims.x) - 0.5;
    let gy = uv.y * f32(uni.dims.y) - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let tx = gx - floor(gx);
    let ty = gy - floor(gy);

    var rows: array<f32, 4>;
    var drows: array<f32, 4>;
    for (var j = 0; j < 4; j = j + 1) {
        let yy = iy + j - 1;
        let s0 = read_scalar(ix - 1, yy);
        let s1 = read_scalar(ix, yy);
        let s2 = read_scalar(ix + 1, yy);
        let s3 = read_scalar(ix + 2, yy);
        rows[j] = catmull_rom(s0, s1, s2, s3, tx);
        drows[j] = catmull_rom_deriv(s0, s1, s2, s3, tx);
    }
    let val = catmull_rom(rows[0], rows[1], rows[2], rows[3], ty);
    let df_dx = catmull_rom(drows[0], drows[1], drows[2], drows[3], ty);
    let df_dy = catmull_rom_deriv(rows[0], rows[1], rows[2], rows[3], ty);
    return vec3<f32>(val, df_dx, df_dy);
}

fn sample_solid_cov(uv: vec2<f32>) -> f32 {
    let gx = uv.x * f32(uni.dims.x) - 0.5;
    let gy = uv.y * f32(uni.dims.y) - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let tx = clamp(gx - floor(gx), 0.0, 1.0);
    let ty = clamp(gy - floor(gy), 0.0, 1.0);
    let s00 = read_solid(ix, iy);
    let s10 = read_solid(ix + 1, iy);
    let s01 = read_solid(ix, iy + 1);
    let s11 = read_solid(ix + 1, iy + 1);
    return mix(mix(s00, s10, tx), mix(s01, s11, tx), ty);
}

fn stop_lerp3(t: f32, t0: f32, c0: vec3<f32>, t1: f32, c1: vec3<f32>) -> vec3<f32> {
    let f = clamp((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0);
    return mix(c0, c1, f) / 255.0;
}

// 严格对齐 tutorlang_ir::palette::sample_scalar_colormap:
// cmap_id: 0=magma, 1=coolwarm/pressure, 2=viridis, 3=thermal/inferno, 4=electric
fn colormap_rgba(cmap_id: u32, t_in: f32, opacity: f32) -> vec4<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (cmap_id == 4u) {
        let s = clamp(t * 2.0 - 1.0, -1.0, 1.0);
        let mag = pow(abs(s), 0.82);
        let rgb = select(
            stop_lerp3(mag, 0.0, vec3<f32>(244.0, 114.0, 132.0), 1.0, vec3<f32>(214.0, 48.0, 78.0)),
            stop_lerp3(mag, 0.0, vec3<f32>(96.0, 148.0, 250.0), 1.0, vec3<f32>(48.0, 86.0, 218.0)),
            s < 0.0,
        );
        return vec4<f32>(rgb, mag * opacity);
    } else if (cmap_id == 1u) {
        let s = clamp(t * 2.0 - 1.0, -1.0, 1.0);
        let mag = pow(abs(s), 0.80);
        let rgb = select(
            stop_lerp3(mag, 0.0, vec3<f32>(246.0, 148.0, 72.0), 1.0, vec3<f32>(218.0, 76.0, 52.0)),
            stop_lerp3(mag, 0.0, vec3<f32>(92.0, 164.0, 252.0), 1.0, vec3<f32>(34.0, 104.0, 209.0)),
            s < 0.0,
        );
        return vec4<f32>(rgb, mag * opacity);
    } else if (cmap_id == 2u) {
        var rgb: vec3<f32>;
        if (t <= 0.25) {
            rgb = stop_lerp3(t, 0.0, vec3<f32>(68.0, 1.0, 84.0), 0.25, vec3<f32>(59.0, 82.0, 139.0));
        } else if (t <= 0.5) {
            rgb = stop_lerp3(t, 0.25, vec3<f32>(59.0, 82.0, 139.0), 0.5, vec3<f32>(33.0, 145.0, 140.0));
        } else if (t <= 0.75) {
            rgb = stop_lerp3(t, 0.5, vec3<f32>(33.0, 145.0, 140.0), 0.75, vec3<f32>(94.0, 201.0, 98.0));
        } else {
            rgb = stop_lerp3(t, 0.75, vec3<f32>(94.0, 201.0, 98.0), 1.0, vec3<f32>(253.0, 231.0, 37.0));
        }
        return vec4<f32>(rgb, opacity);
    } else if (cmap_id == 3u) {
        var rgb: vec3<f32>;
        if (t <= 0.25) {
            rgb = stop_lerp3(t, 0.0, vec3<f32>(18.0, 12.0, 38.0), 0.25, vec3<f32>(120.0, 28.0, 109.0));
        } else if (t <= 0.5) {
            rgb = stop_lerp3(t, 0.25, vec3<f32>(120.0, 28.0, 109.0), 0.5, vec3<f32>(207.0, 68.0, 70.0));
        } else if (t <= 0.75) {
            rgb = stop_lerp3(t, 0.5, vec3<f32>(207.0, 68.0, 70.0), 0.75, vec3<f32>(251.0, 155.0, 6.0));
        } else {
            rgb = stop_lerp3(t, 0.75, vec3<f32>(251.0, 155.0, 6.0), 1.0, vec3<f32>(252.0, 255.0, 164.0));
        }
        return vec4<f32>(rgb, opacity);
    }
    // 0 = magma
    var rgb: vec3<f32>;
    if (t <= 0.28) {
        rgb = stop_lerp3(t, 0.0, vec3<f32>(10.0, 8.0, 22.0), 0.28, vec3<f32>(122.0, 24.0, 92.0));
    } else if (t <= 0.55) {
        rgb = stop_lerp3(t, 0.28, vec3<f32>(122.0, 24.0, 92.0), 0.55, vec3<f32>(198.0, 48.0, 92.0));
    } else if (t <= 0.80) {
        rgb = stop_lerp3(t, 0.55, vec3<f32>(198.0, 48.0, 92.0), 0.80, vec3<f32>(246.0, 128.0, 72.0));
    } else {
        rgb = stop_lerp3(t, 0.80, vec3<f32>(246.0, 128.0, 72.0), 1.0, vec3<f32>(254.0, 246.0, 226.0));
    }
    return vec4<f32>(rgb, opacity);
}

@fragment
fn fs_sim_shade(in: VsOut) -> @location(0) vec4<f32> {
    let solid_cov = sample_solid_cov(in.uv);
    let edge_alpha = 1.0 - clamp((solid_cov - 0.52) / 0.24, 0.0, 1.0);
    if (edge_alpha <= 0.005) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let vg = sample_bicubic_val_grad(in.uv);
    let val = vg.x;
    let span = max(vp_uni.style0.y - vp_uni.style0.x, 1e-5);
    let dx = vg.y * 0.8;
    let dy = vg.z * 0.8;
    // WebGL-Fluid-Simulation 法线微浮雕斜坡高光（由解析偏导零额外采样直出）
    let shade = clamp(1.0 + (dy * 0.72 - dx * 0.48) / span * 0.32, 0.84, 1.12);

    let t = (val - vp_uni.style0.x) / span;
    let col = colormap_rgba(vp_uni.flags.x, t, vp_uni.style0.z * edge_alpha);
    let a = col.a;
    return vec4<f32>(clamp(col.rgb * shade, vec3<f32>(0.0), vec3<f32>(1.0)) * a, a);
}

// ---------- GPU INSTANCED VELOCITY ARROWS (9 verts = 3 tris per arrow: 2 shaft + 1 head) ----------

struct ArrowOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_arrow(
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vidx: u32,
) -> ArrowOut {
    var out: ArrowOut;
    out.pos = vec4<f32>(2.0, 2.0, 0.0, 1.0);
    out.color = vec4<f32>(0.0);

    if (vp_uni.flags.y == 0u) {
        return out;
    }
    let anx = vp_uni.flags.z;
    let any = vp_uni.flags.w;
    if (inst >= anx * any) {
        return out;
    }
    let ix_a = inst % anx;
    let iy_a = inst / anx;
    let u_frac = 0.04 + 0.92 * (f32(ix_a) / max(f32(anx) - 1.0, 1.0));
    let v_frac = 0.06 + 0.88 * (f32(iy_a) / max(f32(any) - 1.0, 1.0));

    let gx = u_frac * f32(uni.dims.x) - 0.5;
    let gy = v_frac * f32(uni.dims.y) - 0.5;
    let cx = clamp(u32(round(gx)), 0u, uni.dims.x - 1u);
    let cy = clamp(u32(round(gy)), 0u, uni.dims.y - 1u);
    let cidx = cy * uni.dims.x + cx;
    if (dye_solid[cidx].z > 0.5) {
        return out;
    }
    let vel = vel_a[cidx];
    let mag = length(vel);
    if (mag < 0.06) {
        return out;
    }
    let dir = vel / mag;

    // 箭头中心按视口裁剪区间 uv_rect 映射至 NDC (-1..1)，双指放大时精准跟随
    let u_span = max(vp_uni.uv_rect.z - vp_uni.uv_rect.x, 1e-4);
    let v_span = max(vp_uni.uv_rect.w - vp_uni.uv_rect.y, 1e-4);
    let loc_u = (u_frac - vp_uni.uv_rect.x) / u_span;
    let loc_v = (v_frac - vp_uni.uv_rect.y) / v_span;
    if (loc_u < -0.1 || loc_u > 1.1 || loc_v < -0.1 || loc_v > 1.1) {
        return out;
    }
    let center = vec2<f32>(loc_u * 2.0 - 1.0, loc_v * 2.0 - 1.0);
    let span_x = max(uni.params0.y - uni.params0.x, 1e-4) * u_span;
    let span_y = max(uni.params0.w - uni.params0.z, 1e-4) * v_span;
    let len_w = min(0.14 + 0.14 * mag, 0.38);
    let dir_ndc = vec2<f32>((dir.x * len_w / span_x) * 2.0, (dir.y * len_w / span_y) * 2.0);
    let len_ndc = max(length(dir_ndc), 1e-4);
    let fwd = dir_ndc / len_ndc;
    let right = vec2<f32>(-fwd.y, fwd.x);

    let half_w = 0.0024;
    let head_len = min(len_ndc * 0.42, 0.022);
    let head_w = 0.0082;
    let tail = center - fwd * (len_ndc * 0.5);
    let neck = center + fwd * (len_ndc * 0.5 - head_len);
    let tip = center + fwd * (len_ndc * 0.5);

    var p = vec2<f32>(2.0, 2.0);
    if (vidx == 0u) { p = tail - right * half_w; }
    else if (vidx == 1u) { p = tail + right * half_w; }
    else if (vidx == 2u) { p = neck + right * half_w; }
    else if (vidx == 3u) { p = tail - right * half_w; }
    else if (vidx == 4u) { p = neck + right * half_w; }
    else if (vidx == 5u) { p = neck - right * half_w; }
    else if (vidx == 6u) { p = tip; }
    else if (vidx == 7u) { p = neck - right * head_w; }
    else if (vidx == 8u) { p = neck + right * head_w; }

    let cmap = vp_uni.flags.x;
    var col: vec4<f32>;
    if (cmap == 0u || cmap == 2u || cmap == 3u) {
        col = vec4<f32>(1.0, 1.0, 1.0, 0.84);
    } else if (vp_uni.extra.x == 1u) {
        col = vec4<f32>(0.118, 0.161, 0.231, 0.72);
    } else {
        col = vec4<f32>(0.886, 0.910, 0.941, 0.78);
    }
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.color = vec4<f32>(col.rgb * col.a, col.a);
    return out;
}

@fragment
fn fs_arrow(in: ArrowOut) -> @location(0) vec4<f32> {
    return in.color;
}

// ---------- CHANNEL-CONTIGUOUS FIELD_STATE RENDER (FieldRenderBinding: buf[channel_offset + idx]) ----------

struct FieldRenderUniforms {
    dims: vec4<u32>,   // x: nx, y: ny, z: nz, w: channel_offset
    stride: vec4<u32>, // x: stride (nx*ny*nz), y: has_solid_mask, z: mode, w: epoch_lo
};

@group(0) @binding(4) var<uniform> f_uni: FieldRenderUniforms;
@group(0) @binding(5) var<storage, read> field_buf: array<f32>;
@group(0) @binding(6) var<storage, read> field_solid: array<u32>;

fn read_field_scalar(ix: i32, iy: i32) -> f32 {
    let cx = clamp(ix, 0, i32(f_uni.dims.x) - 1);
    let cy = clamp(iy, 0, i32(f_uni.dims.y) - 1);
    let idx = f_uni.dims.w + u32(cy) * f_uni.dims.x + u32(cx);
    return field_buf[idx];
}

fn read_field_solid(ix: i32, iy: i32) -> f32 {
    if (f_uni.stride.y == 0u) {
        return 0.0;
    }
    let cx = clamp(ix, 0, i32(f_uni.dims.x) - 1);
    let cy = clamp(iy, 0, i32(f_uni.dims.y) - 1);
    return select(0.0, 1.0, field_solid[u32(cy) * f_uni.dims.x + u32(cx)] != 0u);
}

fn sample_field_bicubic_val_grad(uv: vec2<f32>) -> vec3<f32> {
    let gx = uv.x * f32(f_uni.dims.x) - 0.5;
    let gy = uv.y * f32(f_uni.dims.y) - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let tx = gx - floor(gx);
    let ty = gy - floor(gy);

    var rows: array<f32, 4>;
    var drows: array<f32, 4>;
    for (var j = 0; j < 4; j = j + 1) {
        let yy = iy + j - 1;
        let s0 = read_field_scalar(ix - 1, yy);
        let s1 = read_field_scalar(ix, yy);
        let s2 = read_field_scalar(ix + 1, yy);
        let s3 = read_field_scalar(ix + 2, yy);
        rows[j] = catmull_rom(s0, s1, s2, s3, tx);
        drows[j] = catmull_rom_deriv(s0, s1, s2, s3, tx);
    }
    let val = catmull_rom(rows[0], rows[1], rows[2], rows[3], ty);
    let df_dx = catmull_rom(drows[0], drows[1], drows[2], drows[3], ty);
    let df_dy = catmull_rom_deriv(rows[0], rows[1], rows[2], rows[3], ty);
    return vec3<f32>(val, df_dx, df_dy);
}

fn sample_field_solid_cov(uv: vec2<f32>) -> f32 {
    if (f_uni.stride.y == 0u) {
        return 0.0;
    }
    let gx = uv.x * f32(f_uni.dims.x) - 0.5;
    let gy = uv.y * f32(f_uni.dims.y) - 0.5;
    let ix = i32(floor(gx));
    let iy = i32(floor(gy));
    let tx = clamp(gx - floor(gx), 0.0, 1.0);
    let ty = clamp(gy - floor(gy), 0.0, 1.0);
    let s00 = read_field_solid(ix, iy);
    let s10 = read_field_solid(ix + 1, iy);
    let s01 = read_field_solid(ix, iy + 1);
    let s11 = read_field_solid(ix + 1, iy + 1);
    return mix(mix(s00, s10, tx), mix(s01, s11, tx), ty);
}

@fragment
fn fs_field_shade(in: VsOut) -> @location(0) vec4<f32> {
    let solid_cov = sample_field_solid_cov(in.uv);
    let edge_alpha = 1.0 - clamp((solid_cov - 0.52) / 0.24, 0.0, 1.0);
    if (edge_alpha <= 0.005) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let vg = sample_field_bicubic_val_grad(in.uv);
    let val = vg.x;
    let span = max(vp_uni.style0.y - vp_uni.style0.x, 1e-5);
    let dx = vg.y * 0.8;
    let dy = vg.z * 0.8;
    let shade = clamp(1.0 + (dy * 0.72 - dx * 0.48) / span * 0.32, 0.84, 1.12);

    let t = (val - vp_uni.style0.x) / span;
    let col = colormap_rgba(vp_uni.flags.x, t, vp_uni.style0.z * edge_alpha);
    let a = col.a;
    return vec4<f32>(clamp(col.rgb * shade, vec3<f32>(0.0), vec3<f32>(1.0)) * a, a);
}
