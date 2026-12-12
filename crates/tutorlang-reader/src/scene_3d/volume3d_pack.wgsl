struct PackUniforms {
    // x=nx, y=ny, z=nz, w=flags (bit0=diverging, bit1=dual_channel, bit2=has_explicit_range)
    dims_flags: vec4<u32>,
    // x=exp_min, y=exp_max
    explicit_rng: vec4<f32>,
};

@group(0) @binding(0) var<uniform> pu: PackUniforms;
@group(0) @binding(1) var<storage, read> raw_in: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> stats: array<u32, 4>;
@group(0) @binding(3) var vol_out: texture_storage_3d<rgba8unorm, write>;

fn ord_to_f32(o: u32) -> f32 {
    let mask = select(0x80000000u, 0xFFFFFFFFu, (o & 0x80000000u) == 0u);
    return bitcast<f32>(o ^ mask);
}

@compute @workgroup_size(4, 4, 4)
fn cs_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = pu.dims_flags.x;
    let ny = pu.dims_flags.y;
    let nz = pu.dims_flags.z;
    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
        return;
    }

    let flags = pu.dims_flags.w;
    let diverging = (flags & 1u) != 0u;
    let dual_channel = (flags & 2u) != 0u;
    let has_explicit = (flags & 4u) != 0u;

    let mn = ord_to_f32(stats[0]);
    let mx = ord_to_f32(stats[1]);
    let max_abs = ord_to_f32(stats[2]);
    let e_max = ord_to_f32(stats[3]);

    var d_min: f32 = 0.0;
    var d_max: f32 = 1.0;
    if (has_explicit && abs(pu.explicit_rng.y - pu.explicit_rng.x) > 1e-12) {
        d_min = pu.explicit_rng.x;
        d_max = pu.explicit_rng.y;
    } else if (mn > 1e29 || mx < -1e29 || abs(mx - mn) < 1e-12) {
        d_min = select(0.0, -1.0, diverging);
        d_max = 1.0;
    } else if (diverging) {
        let m = max(max_abs, 1e-6);
        d_min = -m;
        d_max = m;
    } else {
        d_min = min(mn, 0.0);
        d_max = max(mx, 1e-6);
    }

    let d_span = max(d_max - d_min, 1e-12);
    let e_span = max(e_max, 1e-6);

    let idx = (gid.z * ny + gid.y) * nx + gid.x;
    let raw = raw_in[idx];
    let raw_d = raw.x;
    let raw_e = raw.y;

    var rgba: vec4<f32>;
    if (diverging) {
        let m = max(max(abs(d_max), abs(d_min)), 1e-12);
        let s = clamp(raw_d / m, -1.0, 1.0);
        let mag = abs(s);
        let signed_ch = clamp(s * 0.5 + 0.5, 0.0, 1.0);
        rgba = vec4<f32>(mag, mag, signed_ch, 1.0);
    } else if (dual_channel) {
        let dn = clamp((raw_d - d_min) / d_span, 0.0, 1.0);
        let en = clamp(raw_e / e_span, 0.0, 1.0);
        rgba = vec4<f32>(dn, en, 1.0, 1.0);
    } else {
        let dn = clamp((raw_d - d_min) / d_span, 0.0, 1.0);
        rgba = vec4<f32>(dn, dn, 1.0, 1.0);
    }

    textureStore(vol_out, vec3<u32>(gid.x, gid.y, gid.z), rgba);
}
