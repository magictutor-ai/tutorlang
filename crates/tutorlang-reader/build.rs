use std::{env, fs, path::PathBuf};

fn compile_math3d_wgsl_to_glsl_es300(out: &PathBuf) {
    let wgsl_path = "src/scene_3d/math3d.wgsl";
    println!("cargo:rerun-if-changed={wgsl_path}");
    let src = fs::read_to_string(wgsl_path).expect("读取 math3d.wgsl 失败");
    let module = naga::front::wgsl::parse_str(&src).expect("解析 math3d.wgsl 失败");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator.validate(&module).expect("校验 math3d.wgsl 失败");

    let emit_stage = |stage: naga::ShaderStage, entry_point: &str| -> String {
        let mut glsl = String::new();
        let options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            writer_flags: naga::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..Default::default()
        };
        let pipeline = naga::back::glsl::PipelineOptions {
            shader_stage: stage,
            entry_point: entry_point.to_string(),
            multiview: None,
        };
        let mut writer = naga::back::glsl::Writer::new(
            &mut glsl,
            &module,
            &info,
            &options,
            &pipeline,
            naga::proc::BoundsCheckPolicies::default(),
        )
        .expect("创建 naga GLSL ES 300 Writer 失败");
        writer.write().expect("转译 WGSL -> GLSL ES 300 失败");
        glsl
    };

    let vs_main = emit_stage(naga::ShaderStage::Vertex, "vs_main");
    // naga 29 对非比较采样的 texture_depth_2d 会发射 sampler2DShadow + texture(vec2)，
    // WebGL 2 GLSL ES 300 需规范化为 sampler2D + texture(vec2).x 以读取原始深度值。
    let fs_peel = emit_stage(naga::ShaderStage::Fragment, "fs_peel")
        .replace("sampler2DShadow", "sampler2D")
        .replace(
            "float prev_z = texture(_group_0_binding_1_fs, vec2(uv));",
            "float prev_z = texture(_group_0_binding_1_fs, vec2(uv)).x;",
        );
    let vs_fullscreen = emit_stage(naga::ShaderStage::Vertex, "vs_fullscreen");
    let fs_under = emit_stage(naga::ShaderStage::Fragment, "fs_under_composite");

    let generated = format!(
        "pub const MATH3D_VS_GLSL: &str = {vs_main:?};\n\
         pub const MATH3D_FS_PEEL_GLSL: &str = {fs_peel:?};\n\
         pub const MATH3D_VS_FULLSCREEN_GLSL: &str = {vs_fullscreen:?};\n\
         pub const MATH3D_FS_UNDER_GLSL: &str = {fs_under:?};\n"
    );
    fs::write(out.join("math3d_glsl.rs"), generated).expect("写入 math3d_glsl.rs 失败");
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    compile_math3d_wgsl_to_glsl_es300(&out);

    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("wasm32") {
        return;
    }
    let asset = |path: &str| {
        println!("cargo:rerun-if-changed={path}");
        fs::read_to_string(path).expect("读取浏览器公式资源")
    };
    let spatial = asset("web/spatial.js");
    fs::write(
        out.join("spatial_bindings.rs"),
        format!(
            "#[wasm_bindgen::prelude::wasm_bindgen(inline_js = {spatial:?})]\n\
             extern \"C\" {{\n\
                fn rasterize_math3d_webgl2(vs_src: &str, fs_peel_src: &str, vs_full_src: &str, fs_under_src: &str, vertices: &[f32], indices: &[u32], view_proj: &[f32], box_min: &[f32], box_max: &[f32], cam_dir: &[f32], width: u32, height: u32, mesh_hash: f64) -> u32;\n\
             }}\n"
        ),
    ).expect("写入浏览器空间画板绑定");
}
