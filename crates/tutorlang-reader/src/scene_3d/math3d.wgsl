struct Uniforms {
    view_proj: mat4x4<f32>,
    box_min: vec4<f32>,
    box_max: vec4<f32>,
    // xyz = 单位视线方向（指向观察者），w = 当前 peel 轮次（0..3）
    camera_and_pass: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

@group(0) @binding(1)
var prev_depth: texture_depth_2d;

@group(0) @binding(2)
var prev_depth_sampler: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.position, 1.0);
    out.world_pos = in.position;
    out.world_normal = in.normal;
    out.color = in.color;
    return out;
}

struct SphereInstIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) pos_radius: vec4<f32>,
    @location(4) color: vec4<f32>,
};

@vertex
fn vs_instanced_sphere(in: SphereInstIn) -> VertexOut {
    var out: VertexOut;
    let wp = in.pos_radius.xyz + in.position * in.pos_radius.w;
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = in.normal;
    out.color = in.color;
    return out;
}

struct CylInstIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) a_radius: vec4<f32>,
    @location(4) b_pad: vec4<f32>,
    @location(5) color: vec4<f32>,
};

@vertex
fn vs_instanced_cyl(in: CylInstIn) -> VertexOut {
    var out: VertexOut;
    let a = in.a_radius.xyz;
    let b = in.b_pad.xyz;
    let r = in.a_radius.w;
    let axis = b - a;
    let len = length(axis);
    let dir = select(vec3<f32>(0.0, 0.0, 1.0), axis / max(len, 1e-6), len > 1e-6);
    let ref_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.z) > 0.92);
    let basis_u = normalize(cross(ref_up, dir));
    let basis_v = cross(dir, basis_u);
    let wp = a
        + basis_u * (in.position.x * r)
        + basis_v * (in.position.y * r)
        + dir * (in.position.z * len);
    let wn = normalize(basis_u * in.normal.x + basis_v * in.normal.y + dir * in.normal.z);
    out.clip_pos = u.view_proj * vec4<f32>(wp, 1.0);
    out.world_pos = wp;
    out.world_normal = wn;
    out.color = in.color;
    return out;
}

fn eval_ggx_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    radiance: f32,
    a2: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(l + v);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    // Trowbridge-Reitz GGX NDF
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / (3.14159265 * denom * denom);

    // Height-Correlated Smith-GGX Visibility
    let ggx_v = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let ggx_l = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    let vis = 0.5 / max(ggx_v + ggx_l, 1e-5);

    // Schlick Fresnel（绝缘体 F0 = 0.04，metalness=0）
    let f0 = vec3<f32>(0.04);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);

    let spec = d * vis * f;
    let kd = vec3<f32>(1.0) - f;
    let diff = kd * albedo * (1.0 / 3.14159265);
    return (diff + spec) * (radiance * ndotl);
}

@fragment
fn fs_peel(in: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // 在统一控制流中采样上一轮深度图与法向屏幕导数（几何粗糙度，同时兼容 wgpu 与 WebGL 2 GLSL ES 300）
    let dims = vec2<f32>(textureDimensions(prev_depth));
    let uv = in.clip_pos.xy / max(dims, vec2<f32>(1.0));
    let prev_z = textureSample(prev_depth, prev_depth_sampler, uv);
    let dndx = dpdx(in.world_normal);
    let dndy = dpdy(in.world_normal);
    let geo_roughness = pow(clamp(max(dot(dndx, dndx), dot(dndy, dndy)), 0.0, 1.0), 0.3333);

    // 1. 包围盒裁剪（保留微米级容差以防边界平面闪烁）
    let eps = 1e-4;
    if (in.world_pos.x < u.box_min.x - eps || in.world_pos.x > u.box_max.x + eps ||
        in.world_pos.y < u.box_min.y - eps || in.world_pos.y > u.box_max.y + eps ||
        in.world_pos.z < u.box_min.z - eps || in.world_pos.z > u.box_max.z + eps) {
        discard;
    }

    // 2. 4-Pass Depth Peeling：第 k>0 轮丢弃深度不大于上一轮最近深度的片元
    if (u.camera_and_pass.w > 0.5 && in.clip_pos.z <= prev_z + 1e-5) {
        discard;
    }

    // 3. 3D 物理线性空间 GGX PBR（roughness=0.40, metalness=0.0, F0=0.04）
    //    零法向标记为无阴影平面材质 axis-material（坐标轴、包围盒、XY 网格底板）
    let n_len = length(in.world_normal);
    let base_a = clamp(in.color.a, 0.0, 1.0);
    if (n_len < 0.01) {
        return vec4<f32>(in.color.rgb * base_a, base_a);
    }

    let raw_n = in.world_normal / n_len;
    let v = normalize(u.camera_and_pass.xyz);
    let n = select(-raw_n, raw_n, dot(raw_n, v) >= 0.0);
    let world_up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), abs(v.z) > 0.98);
    let cam_right = normalize(cross(world_up, v));
    let cam_up = normalize(cross(v, cam_right));

    // 3D 光照：低环境光（0x404040）+ 两盏白色定向光（左上主光 + 右下补光）
    let l1 = normalize(v * 0.58 - cam_right * 0.52 + cam_up * 0.62);
    let l2 = normalize(v * 0.35 + cam_right * 0.78 - cam_up * 0.32);

    // 材质表面：基础 roughness=0.42 + dFdx/dFdy 几何粗糙度抑制细管/曲面尖端高光闪烁
    let roughness = clamp(max(0.42, geo_roughness), 0.42, 1.0);
    let alpha = roughness * roughness;
    let a2 = alpha * alpha;

    // sRGB -> Linear 物理光照 -> sRGB 输出编码
    let lin_c = pow(max(in.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    // 低环境光保留立体明暗对比（0x404040 线性值 ~0.051，辅以微弱天穹渐变防止背光死黑）
    let hemi = mix(0.06, 0.13, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    let lin_lit = lin_c * hemi
        + eval_ggx_light(n, v, l1, lin_c, 2.70, a2)
        + eval_ggx_light(n, v, l2, lin_c, 1.10, a2);

    let lit_rgb = pow(clamp(lin_lit, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    let ndotv = max(dot(n, v), 0.0);
    let fresnel_edge = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.5);
    let a = clamp(base_a + fresnel_edge * 0.10 * (1.0 - base_a), 0.0, 1.0);
    // 输出预乘 Alpha RGBA，供前到后 Under 合成及 CoreGraphics PremultipliedLast 直接消费
    return vec4<f32>(lit_rgb * a, a);
}

@group(0) @binding(0)
var peel_tex: texture_2d<f32>;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var out: FullscreenOut;
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(idx & 2u) * 2.0 - 1.0;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_under_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(in.pos.xy);
    return textureLoad(peel_tex, coord, 0);
}
