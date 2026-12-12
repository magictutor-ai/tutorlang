struct VolumeUniforms {
    // 正交相机逆映射基：p(ndc_x, ndc_y, z) = cam_origin + cam_right * ndc_x + cam_up * ndc_y + cam_fwd * z
    cam_origin: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    // 体积显示空间 AABB（vol_min.w 复用为双通道发光强度增益 emission_scale）
    vol_min: vec4<f32>,
    vol_max: vec4<f32>,
    // x: opacity (Beer-Lambert 消光系数), y: cmap_id, z: flags (bit0=diverging, bit1=dual_channel, bit2=has_vol, bit3=darkfield), w: pass_idx
    opt: vec4<f32>,
    // 方向光单位向量（显示空间，指向光源）+ w: bloom_strength
    light_dir: vec4<f32>,
    // 暗场/自定义背板线性 RGB + w: has_bg (1.0=不透明合成背板, 0.0=保持透明)
    bg_lin: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> vu: VolumeUniforms;

@group(0) @binding(1)
var peel_tex: texture_2d<f32>;

@group(0) @binding(2)
var depth_prev: texture_depth_2d;

@group(0) @binding(3)
var depth_curr: texture_depth_2d;

@group(0) @binding(4)
var vol_tex: texture_3d<f32>;

@group(0) @binding(5)
var vol_sampler: sampler;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var out: FullscreenOut;
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(idx & 2u) * 2.0 - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    // NDC (-1..1, +Y 向上) 映射为纹理 UV (0..1, +Y 向下)，独立于输出分辨率支持 2× SSAA Resolve
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn lin_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

fn sample_cmap_lin(cmap_id: u32, t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    // 0: viridis
    if (cmap_id == 0u) {
        let c0 = vec3<f32>(0.267, 0.004, 0.329);
        let c1 = vec3<f32>(0.191, 0.407, 0.556);
        let c2 = vec3<f32>(0.208, 0.718, 0.472);
        let c3 = vec3<f32>(0.993, 0.906, 0.144);
        let s = select(
            select(mix(c0, c1, t * 3.0), mix(c1, c2, (t - 0.3333) * 3.0), t > 0.3333),
            mix(c2, c3, (t - 0.6667) * 3.0),
            t > 0.6667,
        );
        return srgb_to_lin(s);
    }
    // 1: coolwarm / pressure（正负双向色带，适配暗场高能核更亮）
    if (cmap_id == 1u) {
        let s = t * 2.0 - 1.0;
        let a = abs(s);
        let neg = mix(vec3<f32>(0.12, 0.48, 0.96), vec3<f32>(0.68, 0.94, 1.00), pow(a, 0.8));
        let pos = mix(vec3<f32>(0.96, 0.34, 0.14), vec3<f32>(1.00, 0.88, 0.58), pow(a, 0.8));
        return srgb_to_lin(select(neg, pos, s >= 0.0));
    }
    // 2: magma
    if (cmap_id == 2u) {
        let c0 = vec3<f32>(0.04, 0.03, 0.10);
        let c1 = vec3<f32>(0.45, 0.12, 0.48);
        let c2 = vec3<f32>(0.95, 0.42, 0.28);
        let c3 = vec3<f32>(0.99, 0.95, 0.78);
        let s = select(
            select(mix(c0, c1, t * 3.0), mix(c1, c2, (t - 0.3333) * 3.0), t > 0.3333),
            mix(c2, c3, (t - 0.6667) * 3.0),
            t > 0.6667,
        );
        return srgb_to_lin(s);
    }
    // 4: electric（量子态高对比青紫-电蓝 / 金红）
    if (cmap_id == 4u) {
        let s = t * 2.0 - 1.0;
        let a = abs(s);
        let neg = mix(vec3<f32>(0.22, 0.38, 0.98), vec3<f32>(0.52, 0.95, 1.00), pow(a, 0.75));
        let pos = mix(vec3<f32>(0.92, 0.20, 0.56), vec3<f32>(1.00, 0.82, 0.42), pow(a, 0.75));
        return srgb_to_lin(select(neg, pos, s >= 0.0));
    }
    // 默认 3: inferno / thermal（星云、等离子体、热液羽流）
    let c0 = vec3<f32>(0.06, 0.03, 0.14);
    let c1 = vec3<f32>(0.54, 0.13, 0.36);
    let c2 = vec3<f32>(0.95, 0.48, 0.12);
    let c3 = vec3<f32>(1.00, 0.96, 0.66);
    let s = select(
        select(mix(c0, c1, t * 3.0), mix(c1, c2, (t - 0.3333) * 3.0), t > 0.3333),
        mix(c2, c3, (t - 0.6667) * 3.0),
        t > 0.6667,
    );
    return srgb_to_lin(s);
}

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(tmin.x, tmin.y), tmin.z);
    let t_exit = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(t_enter, t_exit);
}

fn sample_vol(pos: vec3<f32>, bmin: vec3<f32>, inv_extent: vec3<f32>) -> vec4<f32> {
    let uvw = (pos - bmin) * inv_extent;
    if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(vol_tex, vol_sampler, uvw, 0.0);
}

// 确定性蓝噪抖动（消除体渲染等距步进层纹，静态画面稳定无闪烁）
fn ign_jitter(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_under_volume(in: FullscreenOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy);
    let dims = vec2<f32>(textureDimensions(peel_tex));

    // 读取当前 peel 轮次的几何片元（sRGB 预乘 -> 线性 HDR 预乘，供暗场与体积光统一在线性空间合成）
    let surf_srgb = textureLoad(peel_tex, coord, 0);
    let surf_a = clamp(surf_srgb.a, 0.0, 1.0);
    var surf_lin_rgb = vec3<f32>(0.0);
    if (surf_a > 1e-4) {
        let straight = surf_srgb.rgb / surf_a;
        var lin = srgb_to_lin(straight);
        // 暗场下高亮度几何（恒星、原恒星、喷流）自动获得温和 HDR 自发光增益，触发平滑星芒
        let flags_u = u32(vu.opt.z + 0.5);
        let is_darkfield = (flags_u & 8u) != 0u;
        if (is_darkfield) {
            let luma = dot(lin, vec3<f32>(0.2126, 0.7152, 0.0722));
            let boost = 1.0 + 0.85 * smoothstep(0.42, 0.92, luma);
            lin = lin * boost;
        }
        surf_lin_rgb = lin * surf_a;
    }

    let flags = u32(vu.opt.z + 0.5);
    let has_vol = (flags & 4u) != 0u;
    if (!has_vol) {
        return vec4<f32>(surf_lin_rgb, surf_a);
    }

    let z_prev = textureLoad(depth_prev, coord, 0);
    let z_curr = textureLoad(depth_curr, coord, 0);

    // 由屏幕像素位置直接重构正交世界光线（t 精确等于 NDC z ∈ [0, 1]）
    let ndc_x = (in.pos.x / max(dims.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / max(dims.y, 1.0)) * 2.0;
    let ro = vu.cam_origin.xyz + vu.cam_right.xyz * ndc_x + vu.cam_up.xyz * ndc_y;
    let rd = vu.cam_fwd.xyz;

    let bmin = vu.vol_min.xyz;
    let bmax = vu.vol_max.xyz;
    let extent = max(bmax - bmin, vec3<f32>(1e-5));
    let inv_extent = 1.0 / extent;
    let hit = intersect_aabb(ro, rd, bmin, bmax);

    let t0 = max(max(hit.x, 0.0), z_prev);
    let t1 = min(min(hit.y, 1.0), z_curr);

    var slab_rgb = vec3<f32>(0.0);
    var slab_trans = 1.0;

    if (t1 > t0 + 1e-5) {
        let diverging = (flags & 1u) != 0u;
        let dual_channel = (flags & 2u) != 0u;
        let cmap_id = u32(vu.opt.y + 0.5);
        let opacity = max(vu.opt.x, 0.0);
        let light_dir = normalize(vu.light_dir.xyz);
        let world_ray_len = length(rd);
        let base_step_w = length(extent) / 88.0;
        let dt_ndc = max(base_step_w / max(world_ray_len, 1e-5), 0.0025);
        let steps_f = ceil((t1 - t0) / dt_ndc);
        let steps = i32(clamp(steps_f, 1.0, 96.0));
        let dt = (t1 - t0) / f32(steps);
        let ds_world = dt * world_ray_len;
        let norm_ds = ds_world / max(length(extent) * 0.45, 1e-4);
        let jitter = ign_jitter(in.pos.xy + vec2<f32>(vu.opt.w * 17.0, 0.0));
        let shadow_step = length(extent) * 0.055;

        for (var i = 0; i < steps; i = i + 1) {
            if (slab_trans < 0.01) {
                break;
            }
            let t = t0 + (f32(i) + jitter) * dt;
            let pos = ro + rd * t;
            let sv = sample_vol(pos, bmin, inv_extent);
            let rho = sv.r;
            let emit_gain = max(vu.vol_min.w, 0.0);
            let emit = sv.g * emit_gain;
            if (rho < 0.006 && emit < 0.006) {
                continue;
            }

            if (diverging) {
                // 发散场（量子波函数 ψ_nlm）：纯发光 + 温和自吸收，正负瓣分明且核区最亮
                let mag = pow(rho, 1.25);
                let col = sample_cmap_lin(cmap_id, sv.b);
                let sigma = opacity * 2.6 * mag;
                let alpha = 1.0 - exp(-sigma * norm_ds);
                let rad = col * (mag * (2.6 + 1.8 * opacity));
                slab_rgb = slab_rgb + slab_trans * rad * norm_ds * 1.15;
                slab_trans = slab_trans * (1.0 - alpha * 0.65);
            } else if (dual_channel) {
                // 双通道物理介质（r=冷暗尘埃消光密度, g=电离气体与边界发光）
                // 3 步指数方向自阴影（指向光源，雕出深棕暗尘埃本体 + 锐利迎光面电离亮边）
                let s1 = sample_vol(pos + light_dir * shadow_step, bmin, inv_extent).r;
                let s2 = sample_vol(pos + light_dir * (shadow_step * 2.5), bmin, inv_extent).r;
                let s3 = sample_vol(pos + light_dir * (shadow_step * 5.5), bmin, inv_extent).r;
                let tau_l = opacity * 13.5 * (0.25 * s1 + 0.45 * s2 + 0.90 * s3);
                let sun_trans = exp(-tau_l);
                // 迎光面法向梯度亮边（密度沿光源方向骤降处即光蒸发前锋）
                let rim = pow(clamp((rho - s1) * 4.5, 0.0, 1.0), 1.35) * sun_trans;

                // 真实深空尘埃反照率：高密度冷核呈深靛棕吸光剪影，迎光面暖铜金，光蒸发前锋泛青绿 [O III] 辉光
                let shadow_tint = vec3<f32>(0.010, 0.006, 0.015);
                let warm_dust = vec3<f32>(0.24, 0.082, 0.020);
                let ion_teal = vec3<f32>(0.04, 0.34, 0.48);
                let dust_col = mix(shadow_tint, warm_dust, pow(sun_trans, 1.05)) + ion_teal * (rim * 0.95 * emit_gain);

                // 高动态范围 Beer-Lambert 消光：
                // - 哈勃可见光（opacity ≈ 1.1+）：前层尘埃即达高光学深度，真正遮蔽柱内原恒星
                // - 韦布近红外（opacity ≈ 0.14）：尘埃呈半透明红褐薄纱，柱内原恒星与喷流清晰透出
                let sigma_t = opacity * 24.0 * pow(rho, 1.25);
                let step_a = 1.0 - exp(-sigma_t * norm_ds);

                // 独立电离/高温自发光通道：压制过曝奶白，低密度背景星云发幽邃电青光，热电离前锋泛饱和琥珀金红
                let bg_nebula_w = clamp(1.0 - rho * 2.2, 0.0, 1.0);
                let bg_ion_col = vec3<f32>(0.028, 0.18, 0.30);
                let emit_c = clamp(emit, 0.0, 1.0);
                let hot_rim_col = sample_cmap_lin(cmap_id, clamp(0.24 + 0.56 * emit_c, 0.0, 0.82));
                let emit_col = mix(hot_rim_col, bg_ion_col, bg_nebula_w * 0.82);
                let emit_rad = emit_col * (pow(min(emit, 1.35), 1.65) * (0.52 + 2.1 * rim));

                slab_rgb = slab_rgb + slab_trans * (dust_col * step_a * 1.10 + emit_rad * norm_ds);
                slab_trans = slab_trans * (1.0 - step_a);
            } else {
                // 单通道非负标量场（积雨云、热液羽流、CT 断层、等离子体）
                let s1 = sample_vol(pos + light_dir * shadow_step, bmin, inv_extent).r;
                let s2 = sample_vol(pos + light_dir * (shadow_step * 2.8), bmin, inv_extent).r;
                let tau_l = opacity * 5.2 * (0.40 * s1 + 0.75 * s2);
                let sun_trans = exp(-tau_l);
                let col = sample_cmap_lin(cmap_id, rho);
                let sigma_t = opacity * 6.8 * pow(rho, 1.15);
                let step_a = 1.0 - exp(-sigma_t * norm_ds);
                let lit = col * (0.28 + 1.25 * sun_trans);
                slab_rgb = slab_rgb + slab_trans * lit * step_a;
                slab_trans = slab_trans * (1.0 - step_a);
            }
        }
    }

    let slab_a = clamp(1.0 - slab_trans, 0.0, 1.0);
    // 将当前层体积 slab 合成在当前层几何 surf 之前，再交由硬件 Under 混合累加进 accum_hdr
    let out_rgb = slab_rgb + (1.0 - slab_a) * surf_lin_rgb;
    let out_a = slab_a + (1.0 - slab_a) * surf_a;
    return vec4<f32>(out_rgb, out_a);
}

// =============================================================================
// HDR Resolve Pass：合成暗场/自定义背板 + 轻量 9-tap HDR 柔光 Bloom + ACES 色调映射
// =============================================================================

@group(0) @binding(0)
var<uniform> ru: VolumeUniforms;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var hdr_sampler: sampler;

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn bright_extract(c: vec3<f32>) -> vec3<f32> {
    let m = max(max(c.r, c.g), c.b);
    let w = smoothstep(0.95, 1.75, m);
    return c * w;
}

@fragment
fn fs_resolve_hdr(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hdr_tex));
    let uv = in.uv;
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    // ru.opt.x > 1.2 表示内部启用 2× SSAA，采用 4-tap 旋转网格亚像素滤波实现矢量级边缘平滑
    var center = textureSampleLevel(hdr_tex, hdr_sampler, uv, 0.0);
    if (ru.opt.x > 1.2) {
        let o1 = vec2<f32>(0.55 * texel.x, 0.22 * texel.y);
        let o2 = vec2<f32>(-0.22 * texel.x, 0.55 * texel.y);
        center = (
            textureSampleLevel(hdr_tex, hdr_sampler, uv + o1, 0.0)
            + textureSampleLevel(hdr_tex, hdr_sampler, uv - o1, 0.0)
            + textureSampleLevel(hdr_tex, hdr_sampler, uv + o2, 0.0)
            + textureSampleLevel(hdr_tex, hdr_sampler, uv - o2, 0.0)
        ) * 0.25;
    }

    var lin_rgb = center.rgb;
    let bloom_k = ru.light_dir.w;
    if (bloom_k > 0.001) {
        // 紧凑连续 13-tap 高斯帐篷柔光核（无稀疏点阵星芒伪影，细轴线不重影）
        var glow = bright_extract(center.rgb) * 0.24;
        let t1 = texel * 0.9;
        let t2 = texel * 1.9;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(t1.x, 0.0), 0.0).rgb) * 0.11;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv - vec2<f32>(t1.x, 0.0), 0.0).rgb) * 0.11;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(0.0, t1.y), 0.0).rgb) * 0.11;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv - vec2<f32>(0.0, t1.y), 0.0).rgb) * 0.11;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(t1.x, t1.y), 0.0).rgb) * 0.06;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(-t1.x, t1.y), 0.0).rgb) * 0.06;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(t1.x, -t1.y), 0.0).rgb) * 0.06;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(-t1.x, -t1.y), 0.0).rgb) * 0.06;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(t2.x, 0.0), 0.0).rgb) * 0.02;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv - vec2<f32>(t2.x, 0.0), 0.0).rgb) * 0.02;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv + vec2<f32>(0.0, t2.y), 0.0).rgb) * 0.02;
        glow = glow + bright_extract(textureSampleLevel(hdr_tex, hdr_sampler, uv - vec2<f32>(0.0, t2.y), 0.0).rgb) * 0.02;
        lin_rgb = lin_rgb + glow * (bloom_k * 0.65);
    }

    let has_bg = ru.bg_lin.w > 0.5;
    if (has_bg) {
        // 暗场/自定义背板不透明合成：先在线性 HDR 空间与背板叠加，再 ACES 色调映射 + sRGB 编码
        let comp = lin_rgb + (1.0 - clamp(center.a, 0.0, 1.0)) * ru.bg_lin.rgb;
        let mapped = aces_filmic(comp);
        return vec4<f32>(lin_to_srgb(mapped), 1.0);
    }

    // 亮场/透明模式（白底上的 3D 体积场）：保留正确预乘 Alpha 供上层画布合成
    let a = clamp(center.a, 0.0, 1.0);
    if (a <= 1e-4) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let mapped_straight = aces_filmic(lin_rgb / a);
    let srgb_straight = lin_to_srgb(mapped_straight);
    return vec4<f32>(srgb_straight * a, a);
}

// =============================================================================
// Phase 3：零拷贝 3D GPU 粒子软光斑精灵管线（直读 sim_matter_3d_compute.wgsl 输出缓冲）
// =============================================================================

struct GpuSprite3D {
    pos_rad: vec4<f32>,
    color_speed: vec4<f32>,
};

struct SpriteUniforms {
    view_proj: mat4x4<f32>,
    // xyz = 显示空间屏幕单位右向量, w = 精灵半径倍率
    cam_right_scale: vec4<f32>,
    // xyz = 显示空间屏幕单位上向量, w = 节点不透明度
    cam_up_opacity: vec4<f32>,
    // xyz = world_center, w = is_darkfield (1.0=暗场发光, 0.0=亮场)
    world_center_dark: vec4<f32>,
    // xyz = axis_scale, w = 0.0
    axis_scale_pad: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> su: SpriteUniforms;

@group(0) @binding(1)
var<storage, read> sprites_3d: array<GpuSprite3D>;

@group(0) @binding(2)
var sprite_depth_first: texture_depth_2d;

struct SpriteOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color_spd: vec4<f32>,
};

@vertex
fn vs_sprite_3d(
    @builtin(vertex_index) v_idx: u32,
    @builtin(instance_index) inst_idx: u32,
) -> SpriteOut {
    let sp = sprites_3d[inst_idx];
    var corner = vec2<f32>(0.0);
    switch (v_idx) {
        case 0u: { corner = vec2<f32>(-1.0, -1.0); }
        case 1u: { corner = vec2<f32>(1.0, -1.0); }
        case 2u: { corner = vec2<f32>(1.0, 1.0); }
        case 3u: { corner = vec2<f32>(-1.0, -1.0); }
        case 4u: { corner = vec2<f32>(1.0, 1.0); }
        default: { corner = vec2<f32>(-1.0, 1.0); }
    }
    let disp_pos = su.world_center_dark.xyz
        + (sp.pos_rad.xyz - su.world_center_dark.xyz) * su.axis_scale_pad.xyz;
    let r = clamp(sp.pos_rad.w, 0.028, 0.36) * su.cam_right_scale.w;
    let world_corner = disp_pos
        + su.cam_right_scale.xyz * (corner.x * r)
        + su.cam_up_opacity.xyz * (corner.y * r);

    var out: SpriteOut;
    out.pos = su.view_proj * vec4<f32>(world_corner, 1.0);
    out.uv = corner;
    out.color_spd = sp.color_speed;
    return out;
}

@fragment
fn fs_sprite_3d(in: SpriteOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) {
        discard;
    }
    // 使用 pass 0 最近不透明表面深度进行精确遮挡（例如中央黑洞球体遮挡其背后恒星）
    let coord = vec2<i32>(in.pos.xy);
    let z_occ = textureLoad(sprite_depth_first, coord, 0);
    if (in.pos.z > z_occ + 1e-4) {
        discard;
    }

    let core = exp(-18.0 * r2);
    let halo = exp(-3.8 * r2) * 0.24;
    let base_lin = srgb_to_lin(in.color_spd.rgb);
    let hot_white = vec3<f32>(0.96, 0.98, 1.0);
    let spd = clamp(in.color_spd.w, 0.0, 1.0);
    let col = mix(base_lin, hot_white, clamp(spd * 0.22 + core * 0.34, 0.0, 1.0));
    let is_dark = su.world_center_dark.w > 0.5;
    let gain = select(0.55, 0.44, is_dark);
    let lum = (core * 1.15 + halo * 0.50) * gain * su.cam_up_opacity.w;
    let alpha = clamp((core * 0.72 + halo * 0.22) * su.cam_up_opacity.w, 0.0, 1.0);
    return vec4<f32>(col * lum, alpha);
}

// =============================================================================
// 出版级矢量质感：2× 旋转网格超采样 Resolve（RGSS）+ 立体几何自动被遮挡虚线
// =============================================================================

@group(0) @binding(0)
var ssaa_tex: texture_2d<f32>;

@group(0) @binding(1)
var ssaa_sampler: sampler;

@fragment
fn fs_resolve_ssaa(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(ssaa_tex));
    let t = 1.0 / max(dims, vec2<f32>(1.0));
    // 4-tap 26.6° 旋转网格双线性采样：覆盖 16 个超采样亚像素，消除 1px 斜线台阶且保持矢量锐度
    let o1 = vec2<f32>(0.55 * t.x, 0.22 * t.y);
    let o2 = vec2<f32>(-0.22 * t.x, 0.55 * t.y);
    let c0 = textureSampleLevel(ssaa_tex, ssaa_sampler, in.uv + o1, 0.0);
    let c1 = textureSampleLevel(ssaa_tex, ssaa_sampler, in.uv - o1, 0.0);
    let c2 = textureSampleLevel(ssaa_tex, ssaa_sampler, in.uv + o2, 0.0);
    let c3 = textureSampleLevel(ssaa_tex, ssaa_sampler, in.uv - o2, 0.0);
    return (c0 + c1 + c2 + c3) * 0.25;
}

struct HiddenEdgeUniforms {
    view_proj: mat4x4<f32>,
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    camera_and_pass: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> hu: HiddenEdgeUniforms;

struct HiddenEdgeIn {
    @location(0) position: vec3<f32>,
    // x = 世界弧长, y = 虚线周期, z = 预留
    @location(1) dash_meta: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct HiddenEdgeOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) dash_meta: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_hidden_edge(in: HiddenEdgeIn) -> HiddenEdgeOut {
    var out: HiddenEdgeOut;
    out.clip_pos = hu.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.dash_meta = in.dash_meta;
    out.color = in.color;
    return out;
}

@fragment
fn fs_hidden_edge(in: HiddenEdgeOut) -> @location(0) vec4<f32> {
    let eps = 1e-4;
    if (in.world_pos.x < hu.box_min.x - eps || in.world_pos.x > hu.box_max.x + eps ||
        in.world_pos.y < hu.box_min.y - eps || in.world_pos.y > hu.box_max.y + eps ||
        in.world_pos.z < hu.box_min.z - eps || in.world_pos.z > hu.box_max.z + eps) {
        discard;
    }
    let period = max(in.dash_meta.y, 1e-4);
    let phase = fract(in.dash_meta.x / period);
    // 数学教材标准虚线占空比（56% 实段 + 44% 空段），端点微羽化防止旋转闪烁
    if (phase > 0.56) {
        discard;
    }
    let soft = smoothstep(0.0, 0.05, phase) * (1.0 - smoothstep(0.51, 0.56, phase));
    let a = clamp(in.color.a * soft, 0.0, 1.0);
    return vec4<f32>(in.color.rgb * a, a);
}

@fragment
fn fs_hidden_edge_hdr(in: HiddenEdgeOut) -> @location(0) vec4<f32> {
    let eps = 1e-4;
    if (in.world_pos.x < hu.box_min.x - eps || in.world_pos.x > hu.box_max.x + eps ||
        in.world_pos.y < hu.box_min.y - eps || in.world_pos.y > hu.box_max.y + eps ||
        in.world_pos.z < hu.box_min.z - eps || in.world_pos.z > hu.box_max.z + eps) {
        discard;
    }
    let period = max(in.dash_meta.y, 1e-4);
    let phase = fract(in.dash_meta.x / period);
    if (phase > 0.56) {
        discard;
    }
    let soft = smoothstep(0.0, 0.05, phase) * (1.0 - smoothstep(0.51, 0.56, phase));
    let a = clamp(in.color.a * soft, 0.0, 1.0);
    let lin = srgb_to_lin(in.color.rgb);
    return vec4<f32>(lin * a, a);
}
