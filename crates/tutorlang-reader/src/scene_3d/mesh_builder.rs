use std::f64::consts::{PI, TAU};

use tutorlang::{
    CanvasCardAxisOptions, LineStyleKind, NodeGeom, PointStyleKind, SceneColor, SceneNode,
    SceneTree, SpatialProjection, Transform2D,
};

/// 传给 `math3d.wgsl` 的紧凑顶点格式（40 bytes）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "wasm32"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Math3DVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// 单帧 3D 渲染网格与内容指纹。
#[derive(Clone, Debug, Default)]
pub struct GpuMesh {
    pub vertices: Vec<Math3DVertex>,
    pub indices: Vec<u32>,
    /// 立体几何被遮挡棱线网格（`normal.x = 弧长, normal.y = 虚线周期`，由 GPU `depth_compare: Greater` 仅在实体背面渲染为教材虚线）。
    pub hidden_vertices: Vec<Math3DVertex>,
    pub hidden_indices: Vec<u32>,
    pub hash: u64,
}

impl GpuMesh {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty() && self.hidden_indices.is_empty()
    }
}

/// 硬件实例化 3D PBR 球体（用于 `sim_matter` 3D 分子/晶体/气体与 `sim_flow` 3D 示踪粒子）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "wasm32"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SimSphereInstance {
    pub pos_radius: [f32; 4],
    pub color: [f32; 4],
}

/// 硬件实例化 3D PBR 圆柱（用于 3D 晶格化学键、分子轨迹与 3D 流体流线管）。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(target_arch = "wasm32"), derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct SimCylInstance {
    pub a_radius: [f32; 4],
    pub b_pad: [f32; 4],
    pub color: [f32; 4],
}

/// 单帧动态 3D 仿真几何负载（共享 `Math3DGpu` 6-Pass Depth Peeling PBR 管线与深度缓冲）。
#[derive(Clone, Debug, Default)]
pub struct DynamicSim3D {
    pub mesh: GpuMesh,
    pub spheres: Vec<SimSphereInstance>,
    pub cylinders: Vec<SimCylInstance>,
    pub hash: u64,
}

impl DynamicSim3D {
    pub fn is_empty(&self) -> bool {
        self.mesh.is_empty() && self.spheres.is_empty() && self.cylinders.is_empty()
    }
}

/// 判断 `SceneTree` 是否包含显式三维图元或非 XY 平面法向图元。
pub fn scene_tree_has_3d(tree: &SceneTree) -> bool {
    fn walk(nodes: &[SceneNode]) -> bool {
        for n in nodes {
            if n.transform.z.abs() > 1e-6 {
                return true;
            }
            match &n.geom {
                NodeGeom::Sphere { .. }
                | NodeGeom::Cylinder { .. }
                | NodeGeom::Cone { .. }
                | NodeGeom::Box3D { .. }
                | NodeGeom::Plane { .. }
                | NodeGeom::Surface { .. }
                | NodeGeom::Mesh { .. } => return true,
                NodeGeom::Circle { normal, .. } | NodeGeom::Rect { normal, .. } => {
                    if normal[0].abs() > 1e-6 || normal[1].abs() > 1e-6 {
                        return true;
                    }
                }
                NodeGeom::Segment { p1, p2, .. } if p1[2].abs() > 1e-6 || p2[2].abs() > 1e-6 => {
                    return true;
                }
                NodeGeom::Line { p1, p2, .. } if p1[2].abs() > 1e-6 || p2[2].abs() > 1e-6 => {
                    return true;
                }
                NodeGeom::Ray {
                    origin, through, ..
                } if origin[2].abs() > 1e-6 || through[2].abs() > 1e-6 => {
                    return true;
                }
                NodeGeom::Polygon { points, .. } | NodeGeom::Polyline { points, .. } => {
                    if points.iter().any(|p| p[2].abs() > 1e-6) {
                        return true;
                    }
                }
                NodeGeom::Field {
                    bounds_z: Some(_), ..
                }
                | NodeGeom::FieldProjection {
                    bounds_z: Some(_),
                    slice: None,
                    ..
                }
                | NodeGeom::FieldProjection {
                    projection:
                        tutorlang::FieldProjectionKind::Surface { .. }
                        | tutorlang::FieldProjectionKind::Volume { .. }
                        | tutorlang::FieldProjectionKind::Streamlines { .. },
                    slice: None,
                    ..
                }
                | NodeGeom::ParticleProjection {
                    bounds_z: Some(_),
                    slice: None,
                    ..
                } => return true,
                NodeGeom::Group { children } if walk(children) => return true,
                // 显式列出其余纯 2D / 平面变体，禁止 `_ => {}` 确保新增 NodeGeom 由编译器强制检查
                NodeGeom::Group { .. }
                | NodeGeom::Point { .. }
                | NodeGeom::Text { .. }
                | NodeGeom::TexGroup { .. }
                | NodeGeom::Angle { .. }
                | NodeGeom::Arc { .. }
                | NodeGeom::Segment { .. }
                | NodeGeom::Line { .. }
                | NodeGeom::Ray { .. }
                | NodeGeom::Field { .. }
                | NodeGeom::FieldProjection { .. }
                | NodeGeom::ParticleProjection { .. }
                | NodeGeom::BodyProjection { .. }
                | NodeGeom::GraphProjection { .. } => {}
            }
        }
        false
    }
    walk(&tree.nodes)
}

/// 计算任意 `SceneTree` 的三维世界包围盒（供 3D Auto-Fit 相机使用）。
pub fn compute_scene_tree_aabb(tree: &SceneTree) -> Option<([f64; 3], [f64; 3])> {
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    let mut any = false;
    let mut expand = |p: [f64; 3]| {
        if p.iter().all(|v| v.is_finite()) {
            any = true;
            for i in 0..3 {
                mn[i] = mn[i].min(p[i]);
                mx[i] = mx[i].max(p[i]);
            }
        }
    };
    fn walk(nodes: &[SceneNode], parent: &Transform2D, expand: &mut impl FnMut([f64; 3])) {
        for node in nodes {
            if node.opacity <= 0.001 {
                continue;
            }
            let xf = parent.compose(&node.transform);
            let origin = xf.local_to_global_3d([0.0, 0.0, 0.0]);
            match &node.geom {
                NodeGeom::Group { children } => walk(children, &xf, expand),
                NodeGeom::Point { .. } | NodeGeom::Text { .. } | NodeGeom::TexGroup { .. } => {
                    expand(origin);
                }
                NodeGeom::Segment { p1, p2, .. } => {
                    expand(xf.local_to_global_3d(*p1));
                    expand(xf.local_to_global_3d(*p2));
                }
                NodeGeom::Line { p1, p2, .. } => {
                    expand(xf.local_to_global_3d(*p1));
                    expand(xf.local_to_global_3d(*p2));
                }
                NodeGeom::Ray {
                    origin, through, ..
                } => {
                    expand(xf.local_to_global_3d(*origin));
                    expand(xf.local_to_global_3d(*through));
                }
                NodeGeom::Circle { radius, normal, .. } => {
                    let (u, v, _) = orthonormal_basis(*normal);
                    let r = radius.abs();
                    for (su, sv) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
                        expand(xf.local_to_global_3d([
                            u[0] * su + v[0] * sv,
                            u[1] * su + v[1] * sv,
                            u[2] * su + v[2] * sv,
                        ]));
                    }
                }
                NodeGeom::Sphere { radius } => {
                    let r = radius.abs();
                    for sx in [-r, r] {
                        for sy in [-r, r] {
                            for sz in [-r, r] {
                                expand(xf.local_to_global_3d([sx, sy, sz]));
                            }
                        }
                    }
                }
                NodeGeom::Rect {
                    width,
                    height,
                    normal,
                    ..
                } => {
                    let (u, v, _) = orthonormal_basis(*normal);
                    let (hw, hh) = (width.abs() * 0.5, height.abs() * 0.5);
                    for (su, sv) in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)] {
                        expand(xf.local_to_global_3d([
                            u[0] * su + v[0] * sv,
                            u[1] * su + v[1] * sv,
                            u[2] * su + v[2] * sv,
                        ]));
                    }
                }
                NodeGeom::Box3D { size: [w, h, d] } => {
                    let (hx, hy, hz) = (w.abs() * 0.5, h.abs() * 0.5, d.abs() * 0.5);
                    for sx in [-hx, hx] {
                        for sy in [-hy, hy] {
                            for sz in [-hz, hz] {
                                expand(xf.local_to_global_3d([sx, sy, sz]));
                            }
                        }
                    }
                }
                NodeGeom::Cylinder {
                    base1,
                    base2,
                    radius,
                } => {
                    let r = radius.abs();
                    for p in [base1, base2] {
                        let w = xf.local_to_global_3d(*p);
                        expand([w[0] - r, w[1] - r, w[2] - r]);
                        expand([w[0] + r, w[1] + r, w[2] + r]);
                    }
                }
                NodeGeom::Cone {
                    base,
                    vertex,
                    radius,
                } => {
                    let r = radius.abs();
                    let wb = xf.local_to_global_3d(*base);
                    let wv = xf.local_to_global_3d(*vertex);
                    expand([wb[0] - r, wb[1] - r, wb[2] - r]);
                    expand([wb[0] + r, wb[1] + r, wb[2] + r]);
                    expand(wv);
                }
                NodeGeom::Plane { p1, p2, p3 } => {
                    for p in [p1, p2, p3] {
                        expand(xf.local_to_global_3d(*p));
                    }
                }
                NodeGeom::Polygon { points, .. } | NodeGeom::Polyline { points, .. } => {
                    for &p in points {
                        expand(xf.local_to_global_3d(p));
                    }
                }
                NodeGeom::Surface { grid, .. } => {
                    for row in grid {
                        for &p in row {
                            expand(xf.local_to_global_3d(p));
                        }
                    }
                }
                NodeGeom::Mesh { vertices, .. } => {
                    for &p in vertices {
                        expand(xf.local_to_global_3d(p));
                    }
                }
                NodeGeom::Angle { points, .. } => {
                    for &p in points {
                        expand(xf.local_to_global_3d(p));
                    }
                }
                NodeGeom::Arc { radius, .. } => {
                    let r = radius.abs();
                    expand([origin[0] - r, origin[1] - r, origin[2]]);
                    expand([origin[0] + r, origin[1] + r, origin[2]]);
                }
                NodeGeom::Field {
                    bounds, bounds_z, ..
                } => {
                    let [z0, z1] = bounds_z.unwrap_or([origin[2], origin[2]]);
                    expand([bounds[0], bounds[2], z0]);
                    expand([bounds[1], bounds[3], z1]);
                }
                NodeGeom::FieldProjection {
                    bounds, bounds_z, ..
                }
                | NodeGeom::ParticleProjection {
                    bounds, bounds_z, ..
                } => {
                    let [z0, z1] = bounds_z.unwrap_or([origin[2], origin[2]]);
                    expand([bounds[0], bounds[2], z0]);
                    expand([bounds[1], bounds[3], z1]);
                }
                NodeGeom::BodyProjection { .. } | NodeGeom::GraphProjection { .. } => {}
            }
        }
    }
    walk(&tree.nodes, &Transform2D::default(), &mut expand);
    any.then_some((mn, mx))
}

/// 将统一 `SceneTree` 中的全部 3D 几何体（实体、曲面、平面、过原点坐标轴、3D 线元/虚线/点线/箭头、3D 点、轮廓边、空间角）
/// 统一三角化为世界空间 `GpuMesh`（旋转不变量），供 Native wgpu 29 / Web WebGL 2 4-Pass Depth Peeling 管线渲染。
///
/// 关键不变量：虚线/点线按 3D 世界空间弧长切段，且网格尺度仅依赖 `camera.bounds` 与 `camera.scale`，
/// 不依赖旋转角 `(yaw, pitch)`，因此拖拽旋转视角时 `mesh.hash` 与所有虚线物理位置完全不变、零漂移。
#[allow(clippy::too_many_arguments)]
pub fn build_scene_tree_mesh(
    tree: &SceneTree,
    camera: SpatialProjection,
    axes_default: bool,
    show_box: bool,
    show_xy_plane: bool,
    axis_options: Option<&CanvasCardAxisOptions>,
    is_light: bool,
    is_classroom: bool,
    hovered_id: Option<&str>,
    active_id: Option<&str>,
) -> GpuMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut hidden_vertices = Vec::new();
    let mut hidden_indices = Vec::new();

    // 1. 3D 立方体包围盒（12 棱）+ 极淡半透明 XY 参考底板与网格 + 过原点坐标轴杆（全进同一 Depth Peeling 深度缓冲）
    append_bounding_box_and_xy_plate(
        &mut vertices,
        &mut indices,
        camera,
        show_box,
        show_xy_plane,
        is_light,
    );
    append_origin_axes_rods(
        &mut vertices,
        &mut indices,
        camera,
        axes_default,
        axis_options,
        is_light,
    );

    // 2. 全部 3D 几何图元统一在等距显示空间三角化（虚线/点线锚定显示弧长，旋转零滑动；含同色拖拽外环/外鞘）
    let db = camera.display_bounds();
    let span_x = (db[0][1] - db[0][0]).abs();
    let span_y = (db[1][1] - db[1][0]).abs();
    let span_z = (db[2][1] - db[2][0]).abs();
    let world_span = ((span_x + span_y + span_z) / 3.0).max(1.0);
    let stroke_scale = if is_classroom { 1.35 } else { 1.0 };
    let px_to_world = (1.0 / camera.scale.max(1.0)) * stroke_scale;
    let ctx = World3DBuildCtx {
        camera,
        world_unit: world_span * 0.008,
        px_to_world,
        is_light,
        hovered_id,
        active_id,
    };
    emit_scene_tree_primitives(
        &tree.nodes,
        &ctx,
        &mut vertices,
        &mut indices,
        &mut hidden_vertices,
        &mut hidden_indices,
    );

    // 轻量 FxHash 采样指纹（避免 debug 下对整块 420KB 缓冲跑 SipHash 消耗数毫秒）
    let mut h: u64 = (vertices.len() as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ (indices.len() as u64)
        ^ ((hidden_indices.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let step = (vertices.len() / 256).max(1);
    for v in vertices.iter().step_by(step) {
        for f in v.position.iter().chain(&v.normal).chain(&v.color) {
            h = h.rotate_left(5) ^ u64::from(f.to_bits());
            h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    if let Some(last) = vertices.last() {
        for f in last.position.iter().chain(&last.color) {
            h = h.rotate_left(5) ^ u64::from(f.to_bits());
            h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    GpuMesh {
        vertices,
        indices,
        hidden_vertices,
        hidden_indices,
        hash: h,
    }
}

#[derive(Clone, Copy)]
struct World3DBuildCtx<'a> {
    camera: SpatialProjection,
    /// 纯世界空间长度单位（仅由 `camera.bounds` 决定，不随旋转角变化）
    world_unit: f64,
    /// 逻辑像素到世界半径的换算系数（`1 / camera.scale`，旋转视角时恒定）
    px_to_world: f64,
    is_light: bool,
    hovered_id: Option<&'a str>,
    active_id: Option<&'a str>,
}

impl<'a> World3DBuildCtx<'a> {
    fn tube_radius(&self, width_px: f64) -> f64 {
        (width_px.max(1.2) * 0.68 * self.px_to_world)
            .clamp(self.world_unit * 0.16, self.world_unit * 2.2)
    }

    fn default_fg(&self, opacity: f64) -> [f32; 4] {
        if self.is_light {
            [15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0, opacity as f32]
        } else {
            [226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0, opacity as f32]
        }
    }
}

fn push_cylinder_unlit(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    p1: [f64; 3],
    p2: [f64; 3],
    radius: f64,
    segs: usize,
    col: [f32; 4],
) {
    let axis = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len <= 1e-6 || segs < 3 {
        return;
    }
    let (u, v, _) = orthonormal_basis(axis);
    let r = radius.abs().max(1e-4);
    let zero_n = [0.0f32, 0.0, 0.0];
    let base = vertices.len() as u32;
    let s = segs as u32;
    for i in 0..segs {
        let (sa, ca) = (TAU * (i as f64 / segs as f64)).sin_cos();
        let dx = r * (u[0] * ca + v[0] * sa);
        let dy = r * (u[1] * ca + v[1] * sa);
        let dz = r * (u[2] * ca + v[2] * sa);
        vertices.push(Math3DVertex {
            position: [
                (p1[0] + dx) as f32,
                (p1[1] + dy) as f32,
                (p1[2] + dz) as f32,
            ],
            normal: zero_n,
            color: col,
        });
        vertices.push(Math3DVertex {
            position: [
                (p2[0] + dx) as f32,
                (p2[1] + dy) as f32,
                (p2[2] + dz) as f32,
            ],
            normal: zero_n,
            color: col,
        });
    }
    for i in 0..s {
        let next = (i + 1) % s;
        let b0 = base + i * 2;
        let t0 = b0 + 1;
        let b1 = base + next * 2;
        let t1 = b1 + 1;
        indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }
}

fn push_cone_unlit(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    pb: [f64; 3],
    pv: [f64; 3],
    radius: f64,
    segs: usize,
    col: [f32; 4],
) {
    let axis = [pv[0] - pb[0], pv[1] - pb[1], pv[2] - pb[2]];
    let h = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if h <= 1e-6 {
        return;
    }
    let (u, v, _) = orthonormal_basis(axis);
    let r = radius.abs().max(1e-4);
    let zero_n = [0.0, 0.0, 0.0];
    for i in 0..segs {
        let a0 = TAU * (i as f64 / segs as f64);
        let a1 = TAU * ((i + 1) as f64 / segs as f64);
        let dir = |a: f64| {
            [
                u[0] * a.cos() + v[0] * a.sin(),
                u[1] * a.cos() + v[1] * a.sin(),
                u[2] * a.cos() + v[2] * a.sin(),
            ]
        };
        let d0 = dir(a0);
        let d1 = dir(a1);
        let p0 = [pb[0] + r * d0[0], pb[1] + r * d0[1], pb[2] + r * d0[2]];
        let p1 = [pb[0] + r * d1[0], pb[1] + r * d1[1], pb[2] + r * d1[2]];
        push_tri(vertices, indices, p0, p1, pv, zero_n, zero_n, zero_n, col);
        push_tri(vertices, indices, pb, p1, p0, zero_n, zero_n, zero_n, col);
    }
}

fn append_bounding_box_and_xy_plate(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    camera: SpatialProjection,
    show_box: bool,
    show_xy_plane: bool,
    is_light: bool,
) {
    let [bx, by, bz] = camera.bounds;
    let [dbx, dby, dbz] = camera.display_bounds();
    let corners = [
        [dbx[0], dby[0], dbz[0]],
        [dbx[1], dby[0], dbz[0]],
        [dbx[1], dby[1], dbz[0]],
        [dbx[0], dby[1], dbz[0]],
        [dbx[0], dby[0], dbz[1]],
        [dbx[1], dby[0], dbz[1]],
        [dbx[1], dby[1], dbz[1]],
        [dbx[0], dby[1], dbz[1]],
    ];
    const BOX_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    let edge_r = (0.55 / camera.scale.max(1.0)).clamp(0.008, 0.036);
    if show_box {
        let box_col = if is_light {
            [170.0 / 255.0, 170.0 / 255.0, 170.0 / 255.0, 0.45]
        } else {
            [203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0, 0.34]
        };
        for (i0, i1) in BOX_EDGES {
            push_cylinder_unlit(
                vertices,
                indices,
                corners[i0],
                corners[i1],
                edge_r,
                6,
                box_col,
            );
        }
    }

    // 3D 极淡半透明 XY 参考底板 + 无光照细网格（轻微下移防 z=0 共面 Z-fighting）
    if show_xy_plane && bz[0] <= 0.0 && bz[1] >= 0.0 {
        let z0_disp = camera.to_display([0.0, 0.0, 0.0])[2];
        let z_span = (dbz[1] - dbz[0]).abs().max(1.0);
        let z_plate = z0_disp - 1.8e-3 * z_span;
        let plate_col = if is_light {
            [148.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0, 0.13]
        } else {
            [148.0 / 255.0, 163.0 / 255.0, 184.0 / 255.0, 0.10]
        };
        push_quad(
            vertices,
            indices,
            [
                [dbx[0], dby[0], z_plate],
                [dbx[1], dby[0], z_plate],
                [dbx[1], dby[1], z_plate],
                [dbx[0], dby[1], z_plate],
            ],
            [0.0, 0.0, 0.0],
            plate_col,
        );

        let span = ((bx[1] - bx[0]).abs() + (by[1] - by[0]).abs()) * 0.5;
        let raw_step = (span / 8.0).max(1e-6);
        let exp = raw_step.log10().floor();
        let base = 10_f64.powf(exp);
        let m = raw_step / base;
        let step = if m < 1.5 {
            1.0 * base
        } else if m < 3.5 {
            2.0 * base
        } else if m < 7.5 {
            5.0 * base
        } else {
            10.0 * base
        };
        let grid_col = if is_light {
            [170.0 / 255.0, 170.0 / 255.0, 170.0 / 255.0, 0.28]
        } else {
            [203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0, 0.20]
        };
        let grid_r = edge_r * 0.65;
        let kx0 = (bx[0] / step).ceil() as i64;
        let kx1 = (bx[1] / step).floor() as i64;
        for k in kx0..=kx1 {
            let vx = k as f64 * step;
            if (vx - bx[0]).abs() < 1e-4 || (vx - bx[1]).abs() < 1e-4 || vx.abs() < 1e-6 {
                continue;
            }
            let dvx = camera.to_display([vx, 0.0, 0.0])[0];
            push_cylinder_unlit(
                vertices,
                indices,
                [dvx, dby[0], z_plate],
                [dvx, dby[1], z_plate],
                grid_r,
                4,
                grid_col,
            );
        }
        let ky0 = (by[0] / step).ceil() as i64;
        let ky1 = (by[1] / step).floor() as i64;
        for k in ky0..=ky1 {
            let vy = k as f64 * step;
            if (vy - by[0]).abs() < 1e-4 || (vy - by[1]).abs() < 1e-4 || vy.abs() < 1e-6 {
                continue;
            }
            let dvy = camera.to_display([0.0, vy, 0.0])[1];
            push_cylinder_unlit(
                vertices,
                indices,
                [dbx[0], dvy, z_plate],
                [dbx[1], dvy, z_plate],
                grid_r,
                4,
                grid_col,
            );
        }
    }
}

fn append_origin_axes_rods(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    camera: SpatialProjection,
    axes_default: bool,
    axis_options: Option<&CanvasCardAxisOptions>,
    is_light: bool,
) {
    let sides = [
        axis_options.and_then(|o| o.x.as_ref()),
        axis_options.and_then(|o| o.y.as_ref()),
        None,
    ];
    // 3D 坐标轴灰阶色值 #AAAAAA，无光照平面材质（永不发黑）
    let axis_col = if is_light {
        [170.0 / 255.0, 170.0 / 255.0, 170.0 / 255.0, 1.0]
    } else {
        [203.0 / 255.0, 213.0 / 255.0, 225.0 / 255.0, 0.96]
    };
    let db = camera.display_bounds();
    let span =
        ((db[0][1] - db[0][0]).abs() + (db[1][1] - db[1][0]).abs() + (db[2][1] - db[2][0]).abs())
            / 3.0;
    let rod_r = (span * 0.0028)
        .max(0.75 / camera.scale.max(1.0))
        .clamp(0.012, 0.08);
    let cone_r = rod_r * 2.5;
    let cone_len = rod_r * 8.75;
    let origin_disp = camera.to_display([0.0, 0.0, 0.0]);
    for (axis, side) in sides.into_iter().enumerate() {
        if !side.and_then(|o| o.visible).unwrap_or(axes_default) {
            continue;
        }
        let ax_min = db[axis][0];
        let ax_max = db[axis][1];
        let margin = (ax_max - ax_min).abs() * 0.02;
        let min = ax_min + margin;
        let max = ax_max - margin;
        if max - min < cone_len * 2.0 {
            continue;
        }
        let mut p0 = origin_disp;
        let mut p_base = origin_disp;
        let mut p1 = origin_disp;
        p0[axis] = min;
        p_base[axis] = max - cone_len;
        p1[axis] = max;
        push_cylinder_unlit(vertices, indices, p0, p_base, rod_r, 10, axis_col);
        push_cone_unlit(vertices, indices, p_base, p1, cone_r, 16, axis_col);
    }
}

fn push_sphere_lod(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    center: [f64; 3],
    radius: f64,
    stacks: usize,
    slices: usize,
    col: [f32; 4],
) {
    let r = radius.abs().max(1e-4);
    let base = vertices.len() as u32;
    for i in 0..=stacks {
        let phi = PI * (i as f64 / stacks as f64);
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let theta = TAU * (j as f64 / slices as f64);
            let (st, ct) = theta.sin_cos();
            let n = [sp * ct, sp * st, cp];
            vertices.push(Math3DVertex {
                position: [
                    (center[0] + r * n[0]) as f32,
                    (center[1] + r * n[1]) as f32,
                    (center[2] + r * n[2]) as f32,
                ],
                normal: [n[0] as f32, n[1] as f32, n[2] as f32],
                color: col,
            });
        }
    }
    let stride = (slices + 1) as u32;
    for i in 0..stacks as u32 {
        for j in 0..slices as u32 {
            let a = base + i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}

/// 按 3D 世界空间累计弧长将任意空间折线/轮廓边三角化为实线管段、世界锚定虚线管段或世界锚定点线球珠。
/// 3D 光滑曲线曲率自适应 Catmull-Rom 细分：在弯折处自动加密插值，保留 >70° 刻意折角，
/// 让洛伦兹吸引子、空间轨迹等参数曲线放大 5×–10× 依然顺滑无棱角。
fn smooth_curve_3d_adaptive(pts: &[[f64; 3]], closed: bool) -> Vec<[f64; 3]> {
    let n = pts.len();
    if n < 6 {
        return pts.to_vec();
    }
    let seg_count = if closed { n } else { n - 1 };
    let dir_of = |a: [f64; 3], b: [f64; 3]| -> Option<[f64; 3]> {
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        (l > 1e-9).then_some([d[0] / l, d[1] / l, d[2] / l])
    };
    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let pt_at = |idx: isize| -> [f64; 3] {
        if closed {
            pts[idx.rem_euclid(n as isize) as usize]
        } else {
            pts[idx.clamp(0, (n - 1) as isize) as usize]
        }
    };
    let catmull = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3], t: f64| -> [f64; 3] {
        let t2 = t * t;
        let t3 = t2 * t;
        let eval = |a: f64, b: f64, c: f64, d: f64| {
            0.5 * ((2.0 * b)
                + (-a + c) * t
                + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                + (-a + 3.0 * b - 3.0 * c + d) * t3)
        };
        [
            eval(p0[0], p1[0], p2[0], p3[0]),
            eval(p0[1], p1[1], p2[1], p3[1]),
            eval(p0[2], p1[2], p2[2], p3[2]),
        ]
    };

    const MAX_OUT_PTS: usize = 4500;
    let mut out = Vec::with_capacity((n * 2).min(MAX_OUT_PTS));
    for i in 0..seg_count {
        let p0 = pt_at(i as isize - 1);
        let p1 = pt_at(i as isize);
        let p2 = pt_at(i as isize + 1);
        let p3 = pt_at(i as isize + 2);
        out.push(p1);
        let budget_left = MAX_OUT_PTS.saturating_sub(out.len() + (seg_count - i));
        let subs = if budget_left == 0 {
            1usize
        } else if let Some(d_cur) = dir_of(p1, p2) {
            let c1 = dir_of(p0, p1).map(|d| dot3(d, d_cur)).unwrap_or(1.0);
            let c2 = dir_of(p2, p3).map(|d| dot3(d_cur, d)).unwrap_or(1.0);
            let min_c = c1.min(c2);
            if min_c < 0.35 {
                // 刻意锐折角（>70°）保持折线不圆化
                1
            } else {
                let bend = 1.0 - min_c;
                if bend < 0.004 {
                    1
                } else if bend < 0.02 {
                    2
                } else if bend < 0.08 {
                    3
                } else {
                    4
                }
            }
        } else {
            1
        };
        if subs > 1 {
            for k in 1..subs {
                let t = k as f64 / subs as f64;
                out.push(catmull(p0, p1, p2, p3, t));
            }
        }
    }
    if !closed {
        out.push(pts[n - 1]);
    }
    out
}

/// 沿立体几何结构棱线生成被遮挡虚线网格（`normal.x = 世界弧长, normal.y = 虚线周期`）。
fn push_hidden_edge_strip(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    pts: &[[f64; 3]],
    width_px: f64,
    col: [f32; 4],
    ctx: &World3DBuildCtx<'_>,
    closed: bool,
) {
    if pts.len() < 2 {
        return;
    }
    let r = ctx.tube_radius((width_px * 0.85).max(1.0)) as f64;
    let period = (ctx.world_unit * 6.5).max(r * 6.5) as f32;
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    let hidden_col = [col[0], col[1], col[2], (col[3] * 0.48).clamp(0.24, 0.50)];
    let radial_segs = 6usize;
    let mut ring_sc = [(0.0_f64, 0.0_f64); 6];
    for (i, slot) in ring_sc.iter_mut().enumerate() {
        *slot = (TAU * (i as f64 / radial_segs as f64)).sin_cos();
    }
    let mut arc = 0.0_f64;
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let axis = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if len <= 1e-7 {
            continue;
        }
        let (u, v, _) = orthonormal_basis(axis);
        let arc0 = arc as f32;
        let arc1 = (arc + len) as f32;
        arc += len;
        let base = vertices.len() as u32;
        for &(s, c) in &ring_sc {
            let off = [
                (u[0] * c + v[0] * s) * r,
                (u[1] * c + v[1] * s) * r,
                (u[2] * c + v[2] * s) * r,
            ];
            vertices.push(Math3DVertex {
                position: [
                    (a[0] + off[0]) as f32,
                    (a[1] + off[1]) as f32,
                    (a[2] + off[2]) as f32,
                ],
                normal: [arc0, period, 0.0],
                color: hidden_col,
            });
            vertices.push(Math3DVertex {
                position: [
                    (b[0] + off[0]) as f32,
                    (b[1] + off[1]) as f32,
                    (b[2] + off[2]) as f32,
                ],
                normal: [arc1, period, 0.0],
                color: hidden_col,
            });
        }
        let s_u32 = radial_segs as u32;
        for j in 0..s_u32 {
            let jn = (j + 1) % s_u32;
            let a0 = base + j * 2;
            let b0 = a0 + 1;
            let a1 = base + jn * 2;
            let b1 = a1 + 1;
            indices.extend_from_slice(&[a0, b0, a1, a1, b0, b1]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_styled_polyline_3d(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    pts: &[[f64; 3]],
    width_px: f64,
    line_style: LineStyleKind,
    col: [f32; 4],
    ctx: &World3DBuildCtx,
    closed: bool,
) {
    if pts.len() < 2 || col[3] <= 0.001 {
        return;
    }
    let r = ctx.tube_radius(width_px);
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    let seg_endpoints = |i: usize| (pts[i], pts[(i + 1) % pts.len()]);

    match line_style {
        LineStyleKind::Solid => {
            // 连续索引管道（Bishop 平行移动标架）：顶点数较逐段独立圆柱减少 8~12 倍且相邻段无缝衔接
            let radial_segs = if width_px <= 1.25 { 6 } else { 10 };
            if pts.len() >= 6 {
                let smooth = smooth_curve_3d_adaptive(pts, closed);
                push_tube_strip(vertices, indices, &smooth, r, radial_segs, col, closed);
            } else {
                push_tube_strip(vertices, indices, pts, r, radial_segs, col, closed);
            }
        }
        LineStyleKind::Dashed => {
            // 世界空间固定实段/空段周期（旋转视角时严格锚定在 3D 空间物理位置，零滑动）
            let dash_len = (ctx.world_unit * 4.2).max(r * 4.5);
            let gap_len = (ctx.world_unit * 2.8).max(r * 3.0);
            let period = dash_len + gap_len;
            let mut acc = 0.0_f64;
            for i in 0..seg_count {
                let (a, b) = seg_endpoints(i);
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let dz = b[2] - a[2];
                let seg_len = (dx * dx + dy * dy + dz * dz).sqrt();
                if seg_len <= 1e-7 {
                    continue;
                }
                let mut local = 0.0_f64;
                let eps = (seg_len * 1e-9).max(1e-7);
                while local + eps < seg_len {
                    let phase = (acc + local).rem_euclid(period);
                    if phase + eps < dash_len {
                        let step = (dash_len - phase).min(seg_len - local).max(eps);
                        let t0 = local / seg_len;
                        let t1 = ((local + step) / seg_len).min(1.0);
                        let p0 = [a[0] + dx * t0, a[1] + dy * t0, a[2] + dz * t0];
                        let p1 = [a[0] + dx * t1, a[1] + dy * t1, a[2] + dz * t1];
                        push_cylinder_prim(vertices, indices, p0, p1, r, 8, col, true);
                        local += step;
                    } else {
                        let skip = (period - phase).min(seg_len - local).max(eps);
                        local += skip;
                    }
                }
                acc += seg_len;
            }
        }
        LineStyleKind::Dotted => {
            let dot_step = (ctx.world_unit * 3.0).max(r * 4.2);
            let dot_r = r * 1.38;
            let mut next_s = 0.0_f64;
            let mut acc = 0.0_f64;
            for i in 0..seg_count {
                let (a, b) = seg_endpoints(i);
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let dz = b[2] - a[2];
                let seg_len = (dx * dx + dy * dy + dz * dz).sqrt();
                if seg_len <= 1e-7 {
                    continue;
                }
                while next_s <= acc + seg_len + 1e-7 {
                    let t = ((next_s - acc) / seg_len).clamp(0.0, 1.0);
                    let pt = [a[0] + dx * t, a[1] + dy * t, a[2] + dz * t];
                    push_sphere_lod(vertices, indices, pt, dot_r, 6, 8, col);
                    next_s += dot_step;
                }
                acc += seg_len;
            }
        }
    }
}

fn color_rgba(c: Option<&SceneColor>, opacity: f64, default_alpha: f32) -> [f32; 4] {
    let base = c
        .map(|s| [s.r as f32, s.g as f32, s.b as f32, s.a as f32])
        .unwrap_or([45.0 / 255.0, 112.0 / 255.0, 179.0 / 255.0, default_alpha]);
    [
        base[0],
        base[1],
        base[2],
        (base[3] * opacity as f32).clamp(0.0, 1.0),
    ]
}

/// 使用 `Transform2D` 的线性部分（旋转 + 非均匀缩放）的逆转置变换三维法向并归一化。
fn transform_normal_3d(xf: &Transform2D, n: [f64; 3]) -> [f64; 3] {
    let sx = if xf.scale_x.abs() > 1e-6 {
        1.0 / xf.scale_x
    } else {
        1.0
    };
    let sy = if xf.scale_y.abs() > 1e-6 {
        1.0 / xf.scale_y
    } else {
        1.0
    };
    let rad = xf.rot_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let nx = n[0] * sx;
    let ny = n[1] * sy;
    let rx = nx * c - ny * s;
    let ry = nx * s + ny * c;
    let rz = n[2];
    let len = (rx * rx + ry * ry + rz * rz).sqrt();
    if len > 1e-9 {
        [rx / len, ry / len, rz / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn orthonormal_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let n = if len > 1e-9 {
        [normal[0] / len, normal[1] / len, normal[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let ref_v = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let ux = ref_v[1] * n[2] - ref_v[2] * n[1];
    let uy = ref_v[2] * n[0] - ref_v[0] * n[2];
    let uz = ref_v[0] * n[1] - ref_v[1] * n[0];
    let ulen = (ux * ux + uy * uy + uz * uz).sqrt().max(1e-9);
    let u = [ux / ulen, uy / ulen, uz / ulen];
    let v = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    ];
    (u, v, n)
}

fn push_tri(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    n0: [f64; 3],
    n1: [f64; 3],
    n2: [f64; 3],
    color: [f32; 4],
) {
    let base = vertices.len() as u32;
    for (p, n) in [(p0, n0), (p1, n1), (p2, n2)] {
        vertices.push(Math3DVertex {
            position: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal: [n[0] as f32, n[1] as f32, n[2] as f32],
            color,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn push_quad(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    p: [[f64; 3]; 4],
    n: [f64; 3],
    color: [f32; 4],
) {
    let base = vertices.len() as u32;
    let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
    for pt in p {
        vertices.push(Math3DVertex {
            position: [pt[0] as f32, pt[1] as f32, pt[2] as f32],
            normal: nf,
            color,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// 通过 `scene_lowering::visit_scene_primitives` 消费 6 种原子原语生成 3D GPU 网格。
/// 仅在 `MESH_CACHE` 未命中时调用，严格保持轨道旋转零网格重建与零分配不变性。
fn emit_scene_tree_primitives(
    nodes: &[SceneNode],
    ctx: &World3DBuildCtx<'_>,
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    hidden_vertices: &mut Vec<Math3DVertex>,
    hidden_indices: &mut Vec<u32>,
) {
    use crate::scene_lowering::{
        AnnotationKind, ClipRegion, DragVis, LowerCtx, RenderPrim, Solid3DKind,
        visit_scene_primitives,
    };
    let default_stroke = if ctx.is_light {
        SceneColor::rgba(15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0, 1.0)
    } else {
        SceneColor::rgba(226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0, 1.0)
    };
    let lower_ctx = LowerCtx {
        clip: ClipRegion::Box3D(ctx.camera.bounds),
        default_stroke,
        hovered_id: ctx.hovered_id,
        active_id: ctx.active_id,
        arc_steps: 36,
        emit_labels: false,
        spotlight: None,
    };
    let emit_stroke_halo = |vertices: &mut Vec<Math3DVertex>,
                            indices: &mut Vec<u32>,
                            vis: DragVis,
                            stroke_col: [f32; 4],
                            pts: &[[f64; 3]],
                            base_w: f64,
                            closed: bool| {
        if let Some((extra, alpha)) = vis.stroke_halo() {
            let hcol = [
                stroke_col[0],
                stroke_col[1],
                stroke_col[2],
                (stroke_col[3] * alpha as f32).clamp(0.0, 1.0),
            ];
            push_styled_polyline_3d(
                vertices,
                indices,
                pts,
                base_w + extra,
                LineStyleKind::Solid,
                hcol,
                ctx,
                closed,
            );
        }
    };

    visit_scene_primitives(nodes, lower_ctx, &mut |prim| match prim {
        RenderPrim::Point {
            pos: raw_c,
            radius,
            style,
            fill,
            stroke,
            opacity,
            drag_vis,
            ..
        } => {
            let c = ctx.camera.to_display(raw_c);
            let col = color_rgba(Some(&fill), opacity, 1.0);
            let _ = stroke;
            let pt_r = ((radius * 1.85).clamp(5.5, 14.0) * ctx.px_to_world)
                .clamp(ctx.world_unit * 0.95, ctx.world_unit * 4.2);
            if let Some((mul, alpha)) = drag_vis.point_halo() {
                let hcol = [
                    col[0],
                    col[1],
                    col[2],
                    (col[3] * alpha as f32).clamp(0.0, 1.0),
                ];
                push_sphere_lod(vertices, indices, c, pt_r * mul, 12, 18, hcol);
            }
            match style {
                PointStyleKind::Point => {
                    push_sphere_lod(vertices, indices, c, pt_r, 12, 18, col);
                }
                PointStyleKind::Open => {
                    let bg = if ctx.is_light {
                        [1.0, 1.0, 1.0, opacity as f32]
                    } else {
                        [0.07, 0.09, 0.13, opacity as f32]
                    };
                    push_sphere_lod(vertices, indices, c, pt_r * 0.72, 10, 14, bg);
                    for normal in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
                        let (u, v, _) = orthonormal_basis(normal);
                        let ring: Vec<[f64; 3]> = (0..18)
                            .map(|i| {
                                let a = TAU * (i as f64 / 18.0);
                                [
                                    c[0] + pt_r * (u[0] * a.cos() + v[0] * a.sin()),
                                    c[1] + pt_r * (u[1] * a.cos() + v[1] * a.sin()),
                                    c[2] + pt_r * (u[2] * a.cos() + v[2] * a.sin()),
                                ]
                            })
                            .collect();
                        push_styled_polyline_3d(
                            vertices,
                            indices,
                            &ring,
                            1.6,
                            LineStyleKind::Solid,
                            col,
                            ctx,
                            true,
                        );
                    }
                }
                PointStyleKind::Cross => {
                    let d = pt_r * 1.15;
                    let r_bar = pt_r * 0.28;
                    push_cylinder_prim(
                        vertices,
                        indices,
                        [c[0] - d, c[1] - d, c[2]],
                        [c[0] + d, c[1] + d, c[2]],
                        r_bar,
                        8,
                        col,
                        true,
                    );
                    push_cylinder_prim(
                        vertices,
                        indices,
                        [c[0] - d, c[1] + d, c[2]],
                        [c[0] + d, c[1] - d, c[2]],
                        r_bar,
                        8,
                        col,
                        true,
                    );
                    push_cylinder_prim(
                        vertices,
                        indices,
                        [c[0], c[1], c[2] - d],
                        [c[0], c[1], c[2] + d],
                        r_bar,
                        8,
                        col,
                        true,
                    );
                }
            }
        }
        RenderPrim::Circle {
            center: c,
            normal,
            transform: xf,
            radius,
            fill,
            stroke,
            stroke_width,
            line_style,
            opacity,
            drag_vis,
            ..
        } => {
            let (u, v, n) = orthonormal_basis(normal);
            let wn = transform_normal_3d(&xf, n);
            let r = radius.abs().max(1e-4);
            let segs = 64usize;
            let ring: Vec<[f64; 3]> = (0..segs)
                .map(|i| {
                    let a = TAU * (i as f64 / segs as f64);
                    xf.local_to_global_3d([
                        r * (u[0] * a.cos() + v[0] * a.sin()),
                        r * (u[1] * a.cos() + v[1] * a.sin()),
                        r * (u[2] * a.cos() + v[2] * a.sin()),
                    ])
                })
                .collect();
            if let Some(fill) = fill.as_ref() {
                let col = color_rgba(Some(fill), opacity, 0.45);
                for i in 0..segs {
                    push_tri(
                        vertices,
                        indices,
                        c,
                        ring[i],
                        ring[(i + 1) % segs],
                        wn,
                        wn,
                        wn,
                        col,
                    );
                }
            }
            if stroke.is_some() || fill.is_none() {
                let stroke_col = stroke
                    .as_ref()
                    .map(|s| color_rgba(Some(s), opacity, 1.0))
                    .unwrap_or_else(|| ctx.default_fg(opacity));
                emit_stroke_halo(
                    vertices,
                    indices,
                    drag_vis,
                    stroke_col,
                    &ring,
                    stroke_width,
                    true,
                );
                push_styled_polyline_3d(
                    vertices,
                    indices,
                    &ring,
                    stroke_width,
                    line_style,
                    stroke_col,
                    ctx,
                    true,
                );
            }
        }
        RenderPrim::Polyline {
            pts: raw_pts,
            closed,
            fill,
            stroke,
            width,
            line_style,
            arrow_end,
            opacity,
            drag_vis,
            ..
        } => {
            if raw_pts.len() < 2 {
                return;
            }
            let pts: Vec<[f64; 3]> = raw_pts.iter().map(|&p| ctx.camera.to_display(p)).collect();
            if closed && pts.len() >= 3 {
                if let Some(fill) = fill.as_ref() {
                    let col = color_rgba(Some(fill), opacity, 0.45);
                    let e1 = [
                        pts[1][0] - pts[0][0],
                        pts[1][1] - pts[0][1],
                        pts[1][2] - pts[0][2],
                    ];
                    let e2 = [
                        pts[2][0] - pts[0][0],
                        pts[2][1] - pts[0][1],
                        pts[2][2] - pts[0][2],
                    ];
                    let n_raw = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let (_, _, n) = orthonormal_basis(n_raw);
                    for i in 1..pts.len() - 1 {
                        push_tri(vertices, indices, pts[0], pts[i], pts[i + 1], n, n, n, col);
                    }
                }
            }
            if stroke.is_some() || fill.is_none() {
                let stroke_col = stroke
                    .as_ref()
                    .map(|s| color_rgba(Some(s), opacity, 1.0))
                    .unwrap_or_else(|| ctx.default_fg(opacity));
                emit_stroke_halo(vertices, indices, drag_vis, stroke_col, &pts, width, closed);
                if arrow_end && !closed && pts.len() == 2 {
                    let (w1, w2) = (pts[0], pts[1]);
                    let (dx, dy, dz) = (w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2]);
                    let len = (dx * dx + dy * dy + dz * dz).sqrt();
                    if len > 1e-6 {
                        let r = ctx.tube_radius(width);
                        let cone_len = (r * 6.5).min(len * 0.45);
                        let cone_r = r * 2.8;
                        let t_base = ((len - cone_len) / len).clamp(0.0, 1.0);
                        let base = [
                            w1[0] + dx * t_base,
                            w1[1] + dy * t_base,
                            w1[2] + dz * t_base,
                        ];
                        push_styled_polyline_3d(
                            vertices,
                            indices,
                            &[w1, base],
                            width,
                            line_style,
                            stroke_col,
                            ctx,
                            false,
                        );
                        push_cone_prim(vertices, indices, base, w2, cone_r, 12, stroke_col);
                    }
                } else {
                    push_styled_polyline_3d(
                        vertices, indices, &pts, width, line_style, stroke_col, ctx, closed,
                    );
                }
            }
        }
        RenderPrim::Annotation {
            kind: AnnotationKind::Angle { a, v, b, .. },
            color,
            opacity,
            ..
        } => {
            let v1 = [a[0] - v[0], a[1] - v[1], a[2] - v[2]];
            let v2 = [b[0] - v[0], b[1] - v[1], b[2] - v[2]];
            let l1 = (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]).sqrt();
            let l2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
            if l1 > 1e-6 && l2 > 1e-6 {
                let u1 = [v1[0] / l1, v1[1] / l1, v1[2] / l1];
                let u2 = [v2[0] / l2, v2[1] / l2, v2[2] / l2];
                let dot = (u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]).clamp(-1.0, 1.0);
                let ang = dot.acos();
                let arc_r = (l1.min(l2) * 0.28).clamp(ctx.world_unit * 3.0, ctx.world_unit * 14.0);
                let col = color_rgba(Some(&color), opacity, 1.0);
                let fill_col = [col[0], col[1], col[2], (col[3] * 0.24).clamp(0.0, 1.0)];
                let n_raw = [
                    u1[1] * u2[2] - u1[2] * u2[1],
                    u1[2] * u2[0] - u1[0] * u2[2],
                    u1[0] * u2[1] - u1[1] * u2[0],
                ];
                let (_, _, n) = orthonormal_basis(n_raw);
                let ortho = [
                    n[1] * u1[2] - n[2] * u1[1],
                    n[2] * u1[0] - n[0] * u1[2],
                    n[0] * u1[1] - n[1] * u1[0],
                ];
                if (ang - PI * 0.5).abs() < 0.035 {
                    let p1 = [
                        v[0] + u1[0] * arc_r,
                        v[1] + u1[1] * arc_r,
                        v[2] + u1[2] * arc_r,
                    ];
                    let p2 = [
                        v[0] + u2[0] * arc_r,
                        v[1] + u2[1] * arc_r,
                        v[2] + u2[2] * arc_r,
                    ];
                    let pm = [
                        p1[0] + u2[0] * arc_r,
                        p1[1] + u2[1] * arc_r,
                        p1[2] + u2[2] * arc_r,
                    ];
                    push_quad(vertices, indices, [v, p1, pm, p2], n, fill_col);
                    push_styled_polyline_3d(
                        vertices,
                        indices,
                        &[p1, pm, p2],
                        2.0,
                        LineStyleKind::Solid,
                        col,
                        ctx,
                        false,
                    );
                } else if ang > 1e-4 {
                    let steps = 20usize;
                    let mut arc_pts = Vec::with_capacity(steps + 1);
                    for i in 0..=steps {
                        let t = ang * (i as f64 / steps as f64);
                        let (st, ct) = t.sin_cos();
                        arc_pts.push([
                            v[0] + arc_r * (u1[0] * ct + ortho[0] * st),
                            v[1] + arc_r * (u1[1] * ct + ortho[1] * st),
                            v[2] + arc_r * (u1[2] * ct + ortho[2] * st),
                        ]);
                    }
                    for i in 0..steps {
                        push_tri(
                            vertices,
                            indices,
                            v,
                            arc_pts[i],
                            arc_pts[i + 1],
                            n,
                            n,
                            n,
                            fill_col,
                        );
                    }
                    push_styled_polyline_3d(
                        vertices,
                        indices,
                        &arc_pts,
                        2.0,
                        LineStyleKind::Solid,
                        col,
                        ctx,
                        false,
                    );
                }
            }
        }
        RenderPrim::Solid3D {
            kind,
            transform: xf,
            fill,
            stroke,
            stroke_width,
            opacity,
            ..
        } => {
            let stroke_col = stroke
                .as_ref()
                .map(|s| color_rgba(Some(s), opacity, 1.0))
                .unwrap_or_else(|| ctx.default_fg(opacity));
            match kind {
                Solid3DKind::Sphere { radius } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.90);
                    let r = radius.abs().max(1e-4);
                    let center = ctx
                        .camera
                        .to_display(xf.local_to_global_3d([0.0, 0.0, 0.0]));
                    let r_disp = r * (ctx.camera.axis_scale[0] * ctx.camera.axis_scale[1]).sqrt();
                    let stacks = 32usize;
                    let slices = 48usize;
                    let base = vertices.len() as u32;
                    for i in 0..=stacks {
                        let phi = PI * (i as f64 / stacks as f64);
                        let (sp, cp) = phi.sin_cos();
                        for j in 0..=slices {
                            let theta = TAU * (j as f64 / slices as f64);
                            let nx = sp * theta.cos();
                            let ny = sp * theta.sin();
                            let nz = cp;
                            let wp = [
                                center[0] + r_disp * nx,
                                center[1] + r_disp * ny,
                                center[2] + r_disp * nz,
                            ];
                            vertices.push(Math3DVertex {
                                position: [wp[0] as f32, wp[1] as f32, wp[2] as f32],
                                normal: [nx as f32, ny as f32, nz as f32],
                                color: col,
                            });
                        }
                    }
                    let stride = (slices + 1) as u32;
                    for i in 0..stacks as u32 {
                        for j in 0..slices as u32 {
                            let a = base + i * stride + j;
                            let b = a + stride;
                            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
                        }
                    }
                }
                Solid3DKind::Box3D { size: [w, h, d] } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.82);
                    let (hx, hy, hz) = (w.abs() * 0.5, h.abs() * 0.5, d.abs() * 0.5);
                    let faces: [([[f64; 3]; 4], [f64; 3]); 6] = [
                        (
                            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
                            [0.0, 0.0, 1.0],
                        ),
                        (
                            [
                                [-hx, hy, -hz],
                                [hx, hy, -hz],
                                [hx, -hy, -hz],
                                [-hx, -hy, -hz],
                            ],
                            [0.0, 0.0, -1.0],
                        ),
                        (
                            [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
                            [1.0, 0.0, 0.0],
                        ),
                        (
                            [
                                [-hx, hy, -hz],
                                [-hx, -hy, -hz],
                                [-hx, -hy, hz],
                                [-hx, hy, hz],
                            ],
                            [-1.0, 0.0, 0.0],
                        ),
                        (
                            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
                            [0.0, 1.0, 0.0],
                        ),
                        (
                            [
                                [-hx, -hy, -hz],
                                [hx, -hy, -hz],
                                [hx, -hy, hz],
                                [-hx, -hy, hz],
                            ],
                            [0.0, -1.0, 0.0],
                        ),
                    ];
                    for (pts, n) in faces {
                        let wpts = pts.map(|p| xf.local_to_global_3d(p));
                        let wn = transform_normal_3d(&xf, n);
                        push_quad(vertices, indices, wpts, wn, col);
                    }
                    let edge_col = if stroke.is_some() {
                        stroke_col
                    } else {
                        [
                            col[0] * 0.78,
                            col[1] * 0.78,
                            col[2] * 0.78,
                            (col[3] * 0.92).clamp(0.0, 1.0),
                        ]
                    };
                    let edge_w = if stroke.is_some() { 1.8 } else { 1.25 };
                    let corners = [
                        [-hx, -hy, -hz],
                        [hx, -hy, -hz],
                        [hx, hy, -hz],
                        [-hx, hy, -hz],
                        [-hx, -hy, hz],
                        [hx, -hy, hz],
                        [hx, hy, hz],
                        [-hx, hy, hz],
                    ]
                    .map(|p| xf.local_to_global_3d(p));
                    const EDGES: [(usize, usize); 12] = [
                        (0, 1),
                        (1, 2),
                        (2, 3),
                        (3, 0),
                        (4, 5),
                        (5, 6),
                        (6, 7),
                        (7, 4),
                        (0, 4),
                        (1, 5),
                        (2, 6),
                        (3, 7),
                    ];
                    let emit_hidden = col[3] >= 0.50;
                    for (i0, i1) in EDGES {
                        let seg = [corners[i0], corners[i1]];
                        push_styled_polyline_3d(
                            vertices,
                            indices,
                            &seg,
                            edge_w,
                            LineStyleKind::Solid,
                            edge_col,
                            ctx,
                            false,
                        );
                        if emit_hidden {
                            push_hidden_edge_strip(
                                hidden_vertices,
                                hidden_indices,
                                &seg,
                                edge_w,
                                edge_col,
                                ctx,
                                false,
                            );
                        }
                    }
                }
                Solid3DKind::Cylinder {
                    base1,
                    base2,
                    radius,
                } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.86);
                    let p1 = xf.local_to_global_3d(base1);
                    let p2 = xf.local_to_global_3d(base2);
                    push_cylinder_prim(vertices, indices, p1, p2, radius, 40, col, true);
                    if col[3] >= 0.50 {
                        let axis = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
                        let (u, v, _) = orthonormal_basis(axis);
                        let rim_col = if stroke.is_some() {
                            stroke_col
                        } else {
                            [col[0] * 0.72, col[1] * 0.72, col[2] * 0.72, col[3]]
                        };
                        let r_abs = radius.abs().max(1e-4);
                        for center in [p1, p2] {
                            let ring: Vec<[f64; 3]> = (0..40)
                                .map(|i| {
                                    let (s, c) = (TAU * (i as f64 / 40.0)).sin_cos();
                                    [
                                        center[0] + (u[0] * c + v[0] * s) * r_abs,
                                        center[1] + (u[1] * c + v[1] * s) * r_abs,
                                        center[2] + (u[2] * c + v[2] * s) * r_abs,
                                    ]
                                })
                                .collect();
                            push_hidden_edge_strip(
                                hidden_vertices,
                                hidden_indices,
                                &ring,
                                1.25,
                                rim_col,
                                ctx,
                                true,
                            );
                        }
                    }
                }
                Solid3DKind::Cone {
                    base,
                    vertex,
                    radius,
                } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.88);
                    let pb = xf.local_to_global_3d(base);
                    let pv = xf.local_to_global_3d(vertex);
                    push_cone_prim(vertices, indices, pb, pv, radius, 40, col);
                    if col[3] >= 0.50 {
                        let axis = [pv[0] - pb[0], pv[1] - pb[1], pv[2] - pb[2]];
                        let (u, v, _) = orthonormal_basis(axis);
                        let rim_col = if stroke.is_some() {
                            stroke_col
                        } else {
                            [col[0] * 0.72, col[1] * 0.72, col[2] * 0.72, col[3]]
                        };
                        let r_abs = radius.abs().max(1e-4);
                        let ring: Vec<[f64; 3]> = (0..40)
                            .map(|i| {
                                let (s, c) = (TAU * (i as f64 / 40.0)).sin_cos();
                                [
                                    pb[0] + (u[0] * c + v[0] * s) * r_abs,
                                    pb[1] + (u[1] * c + v[1] * s) * r_abs,
                                    pb[2] + (u[2] * c + v[2] * s) * r_abs,
                                ]
                            })
                            .collect();
                        push_hidden_edge_strip(
                            hidden_vertices,
                            hidden_indices,
                            &ring,
                            1.25,
                            rim_col,
                            ctx,
                            true,
                        );
                    }
                }
                Solid3DKind::Plane { p1, p2, p3 } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.48);
                    let w1 = xf.local_to_global_3d(p1);
                    let w2 = xf.local_to_global_3d(p2);
                    let w3 = xf.local_to_global_3d(p3);
                    let e1 = [w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2]];
                    let e2 = [w3[0] - w1[0], w3[1] - w1[1], w3[2] - w1[2]];
                    let n_raw = [
                        e1[1] * e2[2] - e1[2] * e2[1],
                        e1[2] * e2[0] - e1[0] * e2[2],
                        e1[0] * e2[1] - e1[1] * e2[0],
                    ];
                    let (u, v, n) = orthonormal_basis(n_raw);
                    if let Some(corners) = ctx.camera.plane_patch([w1, w2, w3]) {
                        for i in 1..corners.len().saturating_sub(1) {
                            push_tri(
                                vertices,
                                indices,
                                corners[0],
                                corners[i],
                                corners[i + 1],
                                n,
                                n,
                                n,
                                col,
                            );
                        }
                    } else {
                        let hs = 12.0;
                        let pt = |su: f64, sv: f64| {
                            [
                                w1[0] + u[0] * su + v[0] * sv,
                                w1[1] + u[1] * su + v[1] * sv,
                                w1[2] + u[2] * su + v[2] * sv,
                            ]
                        };
                        push_quad(
                            vertices,
                            indices,
                            [pt(-hs, -hs), pt(hs, -hs), pt(hs, hs), pt(-hs, hs)],
                            n,
                            col,
                        );
                    }
                }
                Solid3DKind::Surface {
                    grid,
                    scalars,
                    cmap,
                } => {
                    let col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.88);
                    let nu = grid.len();
                    let nv = grid[0].len();
                    let at = |iu: usize, iv: usize| {
                        let p = grid[iu][iv.min(grid[iu].len() - 1)];
                        ctx.camera.to_display(xf.local_to_global_3d(p))
                    };
                    // 若启用 cmap 色带，统计标量域 [s_min, s_max] 并逐顶点按统一科学色带着色
                    let (s_min, s_inv_span) = if let Some(cm) = cmap {
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for iu in 0..nu {
                            for iv in 0..nv {
                                let v = scalars
                                    .and_then(|sg| sg.get(iu))
                                    .and_then(|sr| sr.get(iv))
                                    .copied()
                                    .unwrap_or_else(|| grid[iu][iv.min(grid[iu].len() - 1)][2]);
                                if v.is_finite() {
                                    lo = lo.min(v);
                                    hi = hi.max(v);
                                }
                            }
                        }
                        if tutorlang::colormap_is_diverging(cm) && lo < 0.0 && hi > 0.0 {
                            let m = lo.abs().max(hi.abs()).max(1e-6);
                            (-m, 0.5 / m)
                        } else if hi > lo + 1e-9 {
                            (lo, 1.0 / (hi - lo))
                        } else {
                            (lo, 0.0)
                        }
                    } else {
                        (0.0, 0.0)
                    };
                    let alpha_u8 = (opacity.clamp(0.0, 1.0) * 0.90).clamp(0.0, 1.0);
                    let base = vertices.len() as u32;
                    for iu in 0..nu {
                        for iv in 0..nv {
                            let p = at(iu, iv);
                            let pu0 = at(iu.saturating_sub(1), iv);
                            let pu1 = at((iu + 1).min(nu - 1), iv);
                            let pv0 = at(iu, iv.saturating_sub(1));
                            let pv1 = at(iu, (iv + 1).min(nv - 1));
                            let du = [pu1[0] - pu0[0], pu1[1] - pu0[1], pu1[2] - pu0[2]];
                            let dv = [pv1[0] - pv0[0], pv1[1] - pv0[1], pv1[2] - pv0[2]];
                            let n_raw = [
                                du[1] * dv[2] - du[2] * dv[1],
                                du[2] * dv[0] - du[0] * dv[2],
                                du[0] * dv[1] - du[1] * dv[0],
                            ];
                            let (_, _, n) = orthonormal_basis(n_raw);
                            let v_col = if let Some(cm) = cmap {
                                let sv = scalars
                                    .and_then(|sg| sg.get(iu))
                                    .and_then(|sr| sr.get(iv))
                                    .copied()
                                    .unwrap_or_else(|| grid[iu][iv.min(grid[iu].len() - 1)][2]);
                                let t_norm = if s_inv_span > 0.0 && sv.is_finite() {
                                    ((sv - s_min) * s_inv_span).clamp(0.0, 1.0)
                                } else {
                                    0.5
                                };
                                // 发散色带（coolwarm/pressure/electric）在零点通过 alpha 淡出，
                                // 3D 实体曲面按 alpha 权重向中性底色平滑混合，消除 z=0 处的蓝橙硬跳变。
                                let rgba = tutorlang::sample_scalar_colormap(cm, t_norm, 1.0);
                                let w = rgba[3] as f32 / 255.0;
                                let neutral = if ctx.is_light {
                                    [0.94_f32, 0.95_f32, 0.97_f32]
                                } else {
                                    [0.24_f32, 0.28_f32, 0.36_f32]
                                };
                                [
                                    neutral[0] + (rgba[0] as f32 / 255.0 - neutral[0]) * w,
                                    neutral[1] + (rgba[1] as f32 / 255.0 - neutral[1]) * w,
                                    neutral[2] + (rgba[2] as f32 / 255.0 - neutral[2]) * w,
                                    alpha_u8 as f32,
                                ]
                            } else {
                                col
                            };
                            vertices.push(Math3DVertex {
                                position: [p[0] as f32, p[1] as f32, p[2] as f32],
                                normal: [n[0] as f32, n[1] as f32, n[2] as f32],
                                color: v_col,
                            });
                        }
                    }
                    let stride = nv as u32;
                    for iu in 0..(nu - 1) as u32 {
                        for iv in 0..(nv - 1) as u32 {
                            let a = base + iu * stride + iv;
                            let b = a + stride;
                            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
                        }
                    }
                    let border_col = if cmap.is_some() {
                        [0.22, 0.26, 0.34, (alpha_u8 * 0.55) as f32]
                    } else {
                        [
                            col[0] * 0.72,
                            col[1] * 0.72,
                            col[2] * 0.72,
                            (col[3] * 0.78).clamp(0.0, 1.0),
                        ]
                    };
                    let top_edge: Vec<[f64; 3]> = (0..nv).map(|iv| at(0, iv)).collect();
                    let bot_edge: Vec<[f64; 3]> = (0..nv).map(|iv| at(nu - 1, iv)).collect();
                    let left_edge: Vec<[f64; 3]> = (0..nu).map(|iu| at(iu, 0)).collect();
                    let right_edge: Vec<[f64; 3]> = (0..nu).map(|iu| at(iu, nv - 1)).collect();
                    for edge in [&top_edge, &bot_edge, &left_edge, &right_edge] {
                        push_styled_polyline_3d(
                            vertices,
                            indices,
                            edge,
                            1.05,
                            LineStyleKind::Solid,
                            border_col,
                            ctx,
                            false,
                        );
                    }
                }
                Solid3DKind::Mesh {
                    vertices: mesh_verts,
                    faces,
                } => {
                    let fill_col = color_rgba(fill.as_ref().or(stroke.as_ref()), opacity, 0.84);
                    let world_verts: Vec<[f64; 3]> = mesh_verts
                        .iter()
                        .map(|&p| ctx.camera.to_display(xf.local_to_global_3d(p)))
                        .collect();
                    let mut seen_edges = std::collections::HashSet::<(usize, usize)>::new();
                    let hidden_edge_col = if stroke.is_some() {
                        stroke_col
                    } else {
                        [
                            fill_col[0] * 0.75,
                            fill_col[1] * 0.75,
                            fill_col[2] * 0.75,
                            fill_col[3],
                        ]
                    };
                    let hidden_edge_w = if stroke.is_some() && stroke_width > 0.0 {
                        stroke_width
                    } else {
                        1.25
                    };
                    for face in faces {
                        if face.len() < 3 || face.iter().any(|&idx| idx >= world_verts.len()) {
                            continue;
                        }
                        let v0 = world_verts[face[0]];
                        let v1 = world_verts[face[1]];
                        let v2 = world_verts[face[2]];
                        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                        let n_raw = [
                            e1[1] * e2[2] - e1[2] * e2[1],
                            e1[2] * e2[0] - e1[0] * e2[2],
                            e1[0] * e2[1] - e1[1] * e2[0],
                        ];
                        let (_, _, n) = orthonormal_basis(n_raw);
                        let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
                        let base = vertices.len() as u32;
                        for &idx in face {
                            let p = world_verts[idx];
                            vertices.push(Math3DVertex {
                                position: [p[0] as f32, p[1] as f32, p[2] as f32],
                                normal: nf,
                                color: fill_col,
                            });
                        }
                        for k in 1..(face.len() as u32 - 1) {
                            indices.extend_from_slice(&[base, base + k, base + k + 1]);
                        }
                        if stroke.is_some() && stroke_width > 0.0 {
                            let ring: Vec<[f64; 3]> =
                                face.iter().map(|&idx| world_verts[idx]).collect();
                            push_styled_polyline_3d(
                                vertices,
                                indices,
                                &ring,
                                stroke_width,
                                LineStyleKind::Solid,
                                stroke_col,
                                ctx,
                                true,
                            );
                        }
                        if fill_col[3] >= 0.50 {
                            for k in 0..face.len() {
                                let a = face[k];
                                let b = face[(k + 1) % face.len()];
                                let pair = if a < b { (a, b) } else { (b, a) };
                                if seen_edges.insert(pair) {
                                    push_hidden_edge_strip(
                                        hidden_vertices,
                                        hidden_indices,
                                        &[world_verts[a], world_verts[b]],
                                        hidden_edge_w,
                                        hidden_edge_col,
                                        ctx,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        RenderPrim::Annotation { .. }
        | RenderPrim::RasterField { .. }
        | RenderPrim::Label { .. } => {}
    });
}

/// 沿空间折线生成连续共享顶点的索引管道（Bishop 平行移动标架，相邻环共享顶点且无扭曲缝隙）。
fn push_tube_strip(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    pts: &[[f64; 3]],
    radius: f64,
    segs: usize,
    col: [f32; 4],
    closed: bool,
) {
    // 过滤极近重复点，避免退化切线
    let mut clean: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&last) = clean.last() {
            let d2 = (p[0] - last[0]).powi(2) + (p[1] - last[1]).powi(2) + (p[2] - last[2]).powi(2);
            if d2 <= 1e-12 {
                continue;
            }
        }
        clean.push(p);
    }
    if closed && clean.len() > 2 {
        let first = clean[0];
        let last = *clean.last().unwrap();
        let d2 = (first[0] - last[0]).powi(2)
            + (first[1] - last[1]).powi(2)
            + (first[2] - last[2]).powi(2);
        if d2 <= 1e-12 {
            clean.pop();
        }
    }
    let n_pts = clean.len();
    if n_pts < 2 || segs < 3 {
        return;
    }
    if n_pts == 2 {
        push_cylinder_prim(
            vertices, indices, clean[0], clean[1], radius, segs, col, !closed,
        );
        return;
    }

    let r = radius.abs().max(1e-4);
    let normalize = |v: [f64; 3]| -> [f64; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 1e-9 {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            [0.0, 0.0, 1.0]
        }
    };
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };

    // 预计算径向圆周 (cos, sin)
    let mut ring_sc: [(f64, f64); 16] = [(0.0, 0.0); 16];
    let segs = segs.min(16);
    for (i, slot) in ring_sc.iter_mut().take(segs).enumerate() {
        *slot = (TAU * (i as f64 / segs as f64)).sin_cos();
    }

    // 计算各节点切线
    let tangent_at = |i: usize| -> [f64; 3] {
        let (p_prev, p_next) = if closed {
            (clean[(i + n_pts - 1) % n_pts], clean[(i + 1) % n_pts])
        } else if i == 0 {
            (clean[0], clean[1])
        } else if i + 1 == n_pts {
            (clean[n_pts - 2], clean[n_pts - 1])
        } else {
            (clean[i - 1], clean[i + 1])
        };
        normalize([
            p_next[0] - p_prev[0],
            p_next[1] - p_prev[1],
            p_next[2] - p_prev[2],
        ])
    };

    let t0 = tangent_at(0);
    let (mut u, mut v, mut prev_t) = orthonormal_basis(t0);
    let base = vertices.len() as u32;
    let s = segs as u32;

    vertices.reserve(n_pts * segs);
    indices.reserve((if closed { n_pts } else { n_pts - 1 }) * segs * 6);

    for (i, &pt) in clean.iter().enumerate() {
        let t = if i == 0 { t0 } else { tangent_at(i) };
        if i > 0 {
            // 平行移动 u 到与新切线 t 正交
            let dot_ut = u[0] * t[0] + u[1] * t[1] + u[2] * t[2];
            let proj = [
                u[0] - dot_ut * t[0],
                u[1] - dot_ut * t[1],
                u[2] - dot_ut * t[2],
            ];
            let plen = (proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]).sqrt();
            if plen > 1e-6 {
                u = [proj[0] / plen, proj[1] / plen, proj[2] / plen];
                v = cross(t, u);
            } else {
                let (nu, nv, _) = orthonormal_basis(t);
                u = nu;
                v = nv;
            }
            prev_t = t;
        }
        for &(sa, ca) in &ring_sc[..segs] {
            let nx = u[0] * ca + v[0] * sa;
            let ny = u[1] * ca + v[1] * sa;
            let nz = u[2] * ca + v[2] * sa;
            vertices.push(Math3DVertex {
                position: [
                    (pt[0] + r * nx) as f32,
                    (pt[1] + r * ny) as f32,
                    (pt[2] + r * nz) as f32,
                ],
                normal: [nx as f32, ny as f32, nz as f32],
                color: col,
            });
        }
    }

    let ring_count = if closed { n_pts } else { n_pts - 1 };
    for i in 0..ring_count {
        let r0 = base + (i as u32) * s;
        let r1 = base + (((i + 1) % n_pts) as u32) * s;
        for j in 0..s {
            let jn = (j + 1) % s;
            indices.extend_from_slice(&[r0 + j, r0 + jn, r1 + jn, r0 + j, r1 + jn, r1 + j]);
        }
    }

    if !closed {
        // 起止端盖（各 1 中心点 + segs 扇形三角形）
        let start_center = vertices.len() as u32;
        let neg_t0 = [-t0[0] as f32, -t0[1] as f32, -t0[2] as f32];
        vertices.push(Math3DVertex {
            position: [clean[0][0] as f32, clean[0][1] as f32, clean[0][2] as f32],
            normal: neg_t0,
            color: col,
        });
        for j in 0..s {
            let jn = (j + 1) % s;
            indices.extend_from_slice(&[start_center, base + jn, base + j]);
        }
        let end_ring = base + ((n_pts - 1) as u32) * s;
        let end_center = vertices.len() as u32;
        let pos_tn = [prev_t[0] as f32, prev_t[1] as f32, prev_t[2] as f32];
        let p_end = clean[n_pts - 1];
        vertices.push(Math3DVertex {
            position: [p_end[0] as f32, p_end[1] as f32, p_end[2] as f32],
            normal: pos_tn,
            color: col,
        });
        for j in 0..s {
            let jn = (j + 1) % s;
            indices.extend_from_slice(&[end_center, end_ring + j, end_ring + jn]);
        }
    }
}

fn push_cylinder_prim(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    p1: [f64; 3],
    p2: [f64; 3],
    radius: f64,
    segs: usize,
    col: [f32; 4],
    caps: bool,
) {
    let axis = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if len <= 1e-6 || segs < 3 {
        return;
    }
    let (u, v, n_axis) = orthonormal_basis(axis);
    let r = radius.abs().max(1e-4);
    let base = vertices.len() as u32;
    let s = segs as u32;
    for i in 0..segs {
        let (sa, ca) = (TAU * (i as f64 / segs as f64)).sin_cos();
        let nx = u[0] * ca + v[0] * sa;
        let ny = u[1] * ca + v[1] * sa;
        let nz = u[2] * ca + v[2] * sa;
        let nf = [nx as f32, ny as f32, nz as f32];
        vertices.push(Math3DVertex {
            position: [
                (p1[0] + r * nx) as f32,
                (p1[1] + r * ny) as f32,
                (p1[2] + r * nz) as f32,
            ],
            normal: nf,
            color: col,
        });
        vertices.push(Math3DVertex {
            position: [
                (p2[0] + r * nx) as f32,
                (p2[1] + r * ny) as f32,
                (p2[2] + r * nz) as f32,
            ],
            normal: nf,
            color: col,
        });
    }
    for i in 0..s {
        let next = (i + 1) % s;
        let b0 = base + i * 2;
        let t0 = b0 + 1;
        let b1 = base + next * 2;
        let t1 = b1 + 1;
        indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }
    if caps {
        let c1 = vertices.len() as u32;
        vertices.push(Math3DVertex {
            position: [p1[0] as f32, p1[1] as f32, p1[2] as f32],
            normal: [-n_axis[0] as f32, -n_axis[1] as f32, -n_axis[2] as f32],
            color: col,
        });
        let c2 = vertices.len() as u32;
        vertices.push(Math3DVertex {
            position: [p2[0] as f32, p2[1] as f32, p2[2] as f32],
            normal: [n_axis[0] as f32, n_axis[1] as f32, n_axis[2] as f32],
            color: col,
        });
        for i in 0..s {
            let next = (i + 1) % s;
            let b0 = base + i * 2;
            let t0 = b0 + 1;
            let b1 = base + next * 2;
            let t1 = b1 + 1;
            indices.extend_from_slice(&[c2, t0, t1, c1, b1, b0]);
        }
    }
}

fn push_cone_prim(
    vertices: &mut Vec<Math3DVertex>,
    indices: &mut Vec<u32>,
    pb: [f64; 3],
    pv: [f64; 3],
    radius: f64,
    segs: usize,
    col: [f32; 4],
) {
    let axis = [pv[0] - pb[0], pv[1] - pb[1], pv[2] - pb[2]];
    let h = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if h <= 1e-6 {
        return;
    }
    let (u, v, n_axis) = orthonormal_basis(axis);
    let r = radius.abs().max(1e-4);
    let slope = r / h;
    let nl = (1.0 + slope * slope).sqrt();
    let neg_n = [-n_axis[0], -n_axis[1], -n_axis[2]];
    for i in 0..segs {
        let a0 = TAU * (i as f64 / segs as f64);
        let a1 = TAU * ((i + 1) as f64 / segs as f64);
        let dir = |a: f64| {
            [
                u[0] * a.cos() + v[0] * a.sin(),
                u[1] * a.cos() + v[1] * a.sin(),
                u[2] * a.cos() + v[2] * a.sin(),
            ]
        };
        let d0 = dir(a0);
        let d1 = dir(a1);
        let p0 = [pb[0] + r * d0[0], pb[1] + r * d0[1], pb[2] + r * d0[2]];
        let p1 = [pb[0] + r * d1[0], pb[1] + r * d1[1], pb[2] + r * d1[2]];
        let n0 = [
            (d0[0] + n_axis[0] * slope) / nl,
            (d0[1] + n_axis[1] * slope) / nl,
            (d0[2] + n_axis[2] * slope) / nl,
        ];
        let n1 = [
            (d1[0] + n_axis[0] * slope) / nl,
            (d1[1] + n_axis[1] * slope) / nl,
            (d1[2] + n_axis[2] * slope) / nl,
        ];
        let na = [
            (n0[0] + n1[0]) * 0.5,
            (n0[1] + n1[1]) * 0.5,
            (n0[2] + n1[2]) * 0.5,
        ];
        push_tri(vertices, indices, p0, p1, pv, n0, n1, na, col);
        push_tri(vertices, indices, pb, p1, p0, neg_n, neg_n, neg_n, col);
    }
}
