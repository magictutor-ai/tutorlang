use tutorlang::SpatialProjection;

include!(concat!(env!("OUT_DIR"), "/spatial_bindings.rs"));

/// WASM 端经 WebGL 2 + TypedArray 渲染统一 `GpuMesh`，返回零拷贝 GPU Surface 句柄（无 `toDataURL` 回读）。
pub(super) fn rasterize_math3d_mesh(
    mesh: &super::mesh_builder::GpuMesh,
    camera: SpatialProjection,
    logical_w: f32,
    logical_h: f32,
    width: u32,
    height: u32,
) -> Option<u32> {
    if mesh.is_empty() || width == 0 || height == 0 {
        return None;
    }
    let mut verts = Vec::with_capacity(mesh.vertices.len() * 10);
    for v in &mesh.vertices {
        verts.extend_from_slice(&v.position);
        verts.extend_from_slice(&v.normal);
        verts.extend_from_slice(&v.color);
    }
    let vp_mat = camera.view_proj_col_major(logical_w, logical_h);
    let vp_flat: Vec<f32> = vp_mat.iter().flat_map(|c| c.iter().copied()).collect();
    let db = camera.display_bounds();
    let box_min = [db[0][0] as f32, db[1][0] as f32, db[2][0] as f32, 0.0];
    let box_max = [db[0][1] as f32, db[1][1] as f32, db[2][1] as f32, 0.0];
    let dd = camera.depth_direction();
    let cam_dir = [-dd[0] as f32, -dd[1] as f32, -dd[2] as f32];
    let surface_id = rasterize_math3d_webgl2(
        super::math3d_glsl::MATH3D_VS_GLSL,
        super::math3d_glsl::MATH3D_FS_PEEL_GLSL,
        super::math3d_glsl::MATH3D_VS_FULLSCREEN_GLSL,
        super::math3d_glsl::MATH3D_FS_UNDER_GLSL,
        &verts,
        &mesh.indices,
        &vp_flat,
        &box_min,
        &box_max,
        &cam_dir,
        width,
        height,
        mesh.hash as f64,
    );
    (surface_id != 0).then_some(surface_id)
}
