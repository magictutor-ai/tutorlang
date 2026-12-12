//! 3D 画板的坐标轴、空间标注、GPU 4-Pass Depth Peeling 与统一 SceneTree 渲染。

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod gpu;
pub(crate) mod mesh_builder;
#[cfg(target_arch = "wasm32")]
mod web;

/// `build.rs` 经 `naga` 静态转译出的 GLSL ES 300 着色器源码（WebGL 2 与测试共用）。
#[allow(dead_code)]
pub(crate) mod math3d_glsl {
    include!(concat!(env!("OUT_DIR"), "/math3d_glsl.rs"));
}

use nsh_core::{
    canvas::{CanvasTextAlign, CanvasTextBaseline, LineCap, LineJoin},
    prelude::*,
};
use tutorlang::{CanvasRect, ColorRgba, SpatialProjection};

use crate::color::hsla_from_rgba;
use crate::fonts::BOARD_AXIS_FONT;
use crate::scene_2d::{MathViewport, label_parts, measure_board_label, ticks};

/// Canvas 按视线深度绘制实体，在单个实体内部继续对可见面排序。
fn draw_spatial_axes_inner(
    mut painter: Painter,
    axes_default: bool,
    options: Option<&tutorlang::CanvasCardAxisOptions>,
    camera: SpatialProjection,
    viewport: MathViewport,
    light: bool,
    draw_rods: bool,
) -> Painter {
    let sides = [
        options.and_then(|options| options.x.as_ref()),
        options.and_then(|options| options.y.as_ref()),
        None,
    ];
    let axis_rgb = if light {
        ColorRgba::new(71, 85, 105, 255)
    } else {
        ColorRgba::new(226, 232, 240, 255)
    };
    let axis_color = hsla_from_rgba(axis_rgb, 0.88);
    let label_color = hsla_from_rgba(
        if light {
            ColorRgba::new(51, 51, 51, 255)
        } else {
            axis_rgb
        },
        0.92,
    );
    let axis_name_color = hsla_from_rgba(
        if light {
            ColorRgba::new(153, 153, 153, 255)
        } else {
            axis_rgb
        },
        0.98,
    );
    let unit = viewport.style_scale();
    let unit_f = unit as f32;
    let label_size = 22.0_f64;
    let number_size = 15.0_f64;
    let mut placed_labels: Vec<(f32, f32)> = Vec::new();

    for (axis, (side, default_name)) in sides.into_iter().zip(["x", "y", "z"]).enumerate() {
        if !side
            .and_then(|options| options.visible)
            .unwrap_or(axes_default)
        {
            continue;
        }
        let ax_min = camera.bounds[axis][0];
        let ax_max = camera.bounds[axis][1];
        let margin = (ax_max - ax_min).abs() * 0.02;
        let min = ax_min + margin;
        let max = ax_max - margin;
        if (max - min).abs() < 1e-6 {
            continue;
        }
        // 3D 坐标轴：按当前轴真实跨度自适应选择稀疏主刻度（如 [-3.2,2.2] 标 2，[-10,10] 标 5）
        let automatic_step = {
            let raw = ((max - min).abs() / 3.2).max(1e-6);
            let exp = raw.log10().floor();
            let base = 10_f64.powf(exp);
            let m = raw / base;
            if m < 1.5 {
                1.0 * base
            } else if m < 3.5 {
                2.0 * base
            } else if m < 7.5 {
                5.0 * base
            } else {
                10.0 * base
            }
        };
        let mut p0 = [0.0; 3];
        let mut p1 = [0.0; 3];
        p0[axis] = min;
        p1[axis] = max;
        let (x0, y0, _) = camera.project(p0);
        let (x1, y1, _) = camera.project(p1);
        let dx = x1 - x0;
        let dy = y1 - y0;
        let length = dx.hypot(dy);
        if length < 1.0 {
            continue;
        }
        let (ux, uy) = (dx / length, dy / length);
        // 屏幕法向用于放置刻度数字，优先朝向屏幕下方/左侧
        let (nx, ny) = if uy.abs() > ux.abs() {
            (-1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        };

        let axis_width = (1.6 * unit_f).max(1.2);
        painter = painter.save();
        if draw_rods {
            let arrow_len = 8.0 * unit_f;
            let arrow_half = 3.2 * unit_f;
            let px = -uy;
            let py = ux;
            let base_x = x1 - ux * arrow_len;
            let base_y = y1 - uy * arrow_len;
            painter = painter
                .stroke_color(axis_color)
                .line_width(axis_width)
                .begin_path()
                .move_to(x0, y0)
                .line_to(base_x, base_y)
                .stroke()
                .fill_color(axis_color)
                .begin_path()
                .move_to(x1, y1)
                .line_to(base_x + px * arrow_half, base_y + py * arrow_half)
                .line_to(base_x - px * arrow_half, base_y - py * arrow_half)
                .close_path()
                .fill();
        }

        let step = side
            .and_then(|options| options.step)
            .unwrap_or(automatic_step);
        let decimals = (-step.log10().floor()).clamp(0.0, 6.0) as usize;
        let suffix = side
            .and_then(|options| options.unit_label.as_deref())
            .unwrap_or("");
        let show_numbers = side
            .and_then(|options| options.show_numbers)
            .unwrap_or(true);
        let label_gap = 12.0 * unit_f;

        if show_numbers {
            for (_, value) in ticks(min, max, step) {
                if value.abs() < 1e-9 {
                    continue;
                }
                let mut world = [0.0; 3];
                world[axis] = value;
                let (tx, ty, _) = camera.project(world);
                let lx = tx + nx * label_gap;
                let ly = ty + ny * label_gap;
                if placed_labels
                    .iter()
                    .any(|&(px, py)| (px - lx).hypot(py - ly) < 18.0 * unit_f)
                {
                    continue;
                }
                placed_labels.push((lx, ly));
                let number = {
                    let s = format!("{value:.decimals$}");
                    if s.contains('.') {
                        s.trim_end_matches('0').trim_end_matches('.').to_string()
                    } else {
                        s
                    }
                };
                let text = format!("{number}{suffix}");
                let tw = measure_board_label(&text, number_size) * unit_f;
                painter = draw_spatial_caption_themed(
                    painter,
                    &text,
                    (lx - tw * 0.5, ly + (number_size as f32 * unit_f) * 0.35),
                    number_size,
                    unit_f,
                    label_color,
                    light,
                );
            }
        }

        let name = side
            .and_then(|options| options.label.as_deref())
            .unwrap_or(default_name);
        if !name.is_empty() {
            let ex = x1 + ux * (14.0 * unit_f);
            let ey = y1 + uy * (14.0 * unit_f);
            let tw = measure_board_label(name, label_size) * unit_f;
            painter = draw_spatial_caption_themed(
                painter,
                name,
                (ex - tw * 0.5, ey + (label_size as f32 * unit_f) * 0.35),
                label_size * 1.15,
                unit_f,
                axis_name_color,
                light,
            );
        }
        painter = painter.restore();
    }
    painter
}

fn draw_spatial_caption_themed(
    mut painter: Painter,
    text: &str,
    (mut x, y): (f32, f32),
    size: f64,
    unit: f32,
    color: Hsla,
    light: bool,
) -> Painter {
    let halo = if light {
        Hsla::from(Rgba {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 0.92,
        })
    } else {
        Hsla::from(Rgba {
            r: 0.07,
            g: 0.09,
            b: 0.13,
            a: 0.92,
        })
    };
    painter = painter
        .save()
        .text_align(CanvasTextAlign::Left)
        .text_baseline(CanvasTextBaseline::Alphabetic)
        .line_join(LineJoin::Round)
        .line_cap(LineCap::Round)
        .stroke_color(halo)
        .line_width((3.0 * unit).max(2.5))
        .fill_color(color);
    for (part, indexed) in label_parts(text) {
        let base_scaled = (size as f32 * unit).max(crate::fonts::BOARD_MIN_FONT_PT as f32);
        let scaled = if indexed {
            (base_scaled * 0.78).max(8.5)
        } else {
            base_scaled
        };
        let eff_logical = f64::from(scaled) / f64::from(unit.max(1e-4));
        let offset = if indexed { scaled * 0.35 } else { 0.0 };
        let font = format!("500 {scaled:.3}px {BOARD_AXIS_FONT}");
        painter = painter
            .font(&font)
            .stroke_text(part, x, y + offset)
            .fill_text(part, x, y + offset);
        x += measure_board_label(part, eff_logical) * unit;
    }
    painter.restore()
}

pub(crate) fn hit_test_3d_axis_label(
    tree: &tutorlang::SceneTree,
    body: CanvasRect,
    view_bounds: &tutorlang::ViewBounds,
    orbit_angles: [f64; 2],
    view_cam: &crate::reader_state::ViewCameraState,
    axes_default: bool,
    axis_opts: Option<&tutorlang::CanvasCardAxisOptions>,
    sx: f64,
    sy: f64,
) -> Option<usize> {
    let camera = scene_3d_camera(tree, body, view_bounds, orbit_angles, view_cam);
    let viewport = MathViewport::from_body(
        body,
        [
            camera.bounds[0][0],
            camera.bounds[0][1],
            camera.bounds[1][0],
            camera.bounds[1][1],
        ],
    );
    let unit_f = viewport.style_scale() as f32;
    let label_gap = 12.0 * unit_f;
    let sides = [
        axis_opts.and_then(|o| o.x.as_ref()),
        axis_opts.and_then(|o| o.y.as_ref()),
        None,
    ];
    for (axis, side) in sides.into_iter().enumerate() {
        if !side.and_then(|o| o.visible).unwrap_or(axes_default) {
            continue;
        }
        let ax_min = camera.bounds[axis][0];
        let ax_max = camera.bounds[axis][1];
        let margin = (ax_max - ax_min).abs() * 0.02;
        let min = ax_min + margin;
        let max = ax_max - margin;
        if (max - min).abs() < 1e-6 {
            continue;
        }
        let mut p0 = [0.0; 3];
        let mut p1 = [0.0; 3];
        p0[axis] = min;
        p1[axis] = max;
        let (x0, y0, _) = camera.project(p0);
        let (x1, y1, _) = camera.project(p1);
        let length = (x1 - x0).hypot(y1 - y0);
        if length < 1.0 {
            continue;
        }
        let (ux, uy) = ((x1 - x0) / length, (y1 - y0) / length);
        let lx = f64::from(x1 + ux * label_gap);
        let ly = f64::from(y1 + uy * label_gap);
        if (lx - sx).hypot(ly - sy) <= 18.0 {
            return Some(axis);
        }
    }
    None
}

fn hash_scene_nodes(nodes: &[tutorlang::SceneNode], h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    nodes.len().hash(h);
    for n in nodes {
        n.id.hash(h);
        n.transform.x.to_bits().hash(h);
        n.transform.y.to_bits().hash(h);
        n.transform.z.to_bits().hash(h);
        n.transform.rot_deg.to_bits().hash(h);
        n.transform.scale_x.to_bits().hash(h);
        n.transform.scale_y.to_bits().hash(h);
        n.opacity.to_bits().hash(h);
        if let Some(c) = n.stroke {
            c.r.to_bits().hash(h);
            c.g.to_bits().hash(h);
            c.b.to_bits().hash(h);
            c.a.to_bits().hash(h);
        }
        if let Some(c) = n.fill {
            c.r.to_bits().hash(h);
            c.g.to_bits().hash(h);
            c.b.to_bits().hash(h);
            c.a.to_bits().hash(h);
        }
        match &n.geom {
            tutorlang::NodeGeom::Group { children } => hash_scene_nodes(children, h),
            tutorlang::NodeGeom::Point { radius, .. } => radius.to_bits().hash(h),
            tutorlang::NodeGeom::Segment { p1, p2, .. } => {
                for v in p1.iter().chain(p2.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Line { p1, p2, .. } => {
                for v in p1.iter().chain(p2.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Ray {
                origin, through, ..
            } => {
                for v in origin.iter().chain(through.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Polyline { points, .. }
            | tutorlang::NodeGeom::Polygon { points, .. } => {
                points.len().hash(h);
                for p in points.iter().step_by((points.len() / 8).max(1)) {
                    for v in p {
                        v.to_bits().hash(h);
                    }
                }
                if let Some(last) = points.last() {
                    for v in last {
                        v.to_bits().hash(h);
                    }
                }
            }
            tutorlang::NodeGeom::Surface {
                grid,
                is_heightfield,
                scalars,
                cmap,
            } => {
                is_heightfield.hash(h);
                cmap.hash(h);
                grid.len().hash(h);
                for row in grid.iter().step_by((grid.len() / 6).max(1)) {
                    row.len().hash(h);
                    for p in row.iter().step_by((row.len() / 6).max(1)) {
                        for v in p {
                            v.to_bits().hash(h);
                        }
                    }
                }
                if let Some(sgrid) = scalars {
                    sgrid.len().hash(h);
                    for row in sgrid.iter().step_by((sgrid.len() / 6).max(1)) {
                        row.len().hash(h);
                        for v in row.iter().step_by((row.len() / 6).max(1)) {
                            v.to_bits().hash(h);
                        }
                    }
                }
            }
            tutorlang::NodeGeom::Mesh {
                vertices, faces, ..
            } => {
                vertices.len().hash(h);
                faces.len().hash(h);
                for p in vertices.iter().step_by((vertices.len() / 8).max(1)) {
                    for v in p {
                        v.to_bits().hash(h);
                    }
                }
            }
            tutorlang::NodeGeom::Sphere { radius }
            | tutorlang::NodeGeom::Circle { radius, .. }
            | tutorlang::NodeGeom::Arc { radius, .. } => radius.to_bits().hash(h),
            tutorlang::NodeGeom::Box3D { size } => {
                for v in size {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Cylinder {
                base1,
                base2,
                radius,
            } => {
                radius.to_bits().hash(h);
                for v in base1.iter().chain(base2.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Cone {
                base,
                vertex,
                radius,
            } => {
                radius.to_bits().hash(h);
                for v in base.iter().chain(vertex.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Plane { p1, p2, p3 } => {
                for v in p1.iter().chain(p2.iter()).chain(p3.iter()) {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Angle { points, .. } => {
                for v in points.iter().flatten() {
                    v.to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::Field {
                bounds,
                bounds_z,
                width,
                height,
                rgba,
                volume,
            } => {
                for v in bounds {
                    v.to_bits().hash(h);
                }
                if let Some(bz) = bounds_z {
                    bz[0].to_bits().hash(h);
                    bz[1].to_bits().hash(h);
                }
                width.hash(h);
                height.hash(h);
                rgba.len().hash(h);
                if let Some(vol) = volume {
                    vol.content_hash.hash(h);
                    vol.cmap.hash(h);
                    vol.opacity.to_bits().hash(h);
                    vol.diverging.hash(h);
                    vol.dual_channel.hash(h);
                }
            }
            tutorlang::NodeGeom::FieldProjection {
                bounds, bounds_z, ..
            }
            | tutorlang::NodeGeom::ParticleProjection {
                bounds, bounds_z, ..
            } => {
                for v in bounds {
                    v.to_bits().hash(h);
                }
                if let Some(bz) = bounds_z {
                    bz[0].to_bits().hash(h);
                    bz[1].to_bits().hash(h);
                }
            }
            tutorlang::NodeGeom::BodyProjection { state_id, .. }
            | tutorlang::NodeGeom::GraphProjection { state_id, .. } => {
                state_id.hash(h);
            }
            tutorlang::NodeGeom::Rect { width, height, .. } => {
                width.to_bits().hash(h);
                height.to_bits().hash(h);
            }
            tutorlang::NodeGeom::Text { content, .. }
            | tutorlang::NodeGeom::TexGroup { tex: content, .. } => content.hash(h),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_scene_tree_mesh_cached(
    tree: &tutorlang::SceneTree,
    camera: SpatialProjection,
    axes: bool,
    show_box: bool,
    show_xy_plane: bool,
    axis_opts: Option<&tutorlang::CanvasCardAxisOptions>,
    is_light: bool,
    is_classroom: bool,
    hovered_id: Option<&str>,
    active_id: Option<&str>,
) -> std::sync::Arc<mesh_builder::GpuMesh> {
    use std::cell::RefCell;
    use std::hash::{Hash, Hasher};

    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_scene_nodes(&tree.nodes, &mut h);
    for b in camera.bounds.iter().flatten() {
        b.to_bits().hash(&mut h);
    }
    (camera.scale * 100.0).round().to_bits().hash(&mut h);
    axes.hash(&mut h);
    show_box.hash(&mut h);
    show_xy_plane.hash(&mut h);
    is_light.hash(&mut h);
    is_classroom.hash(&mut h);
    hovered_id.hash(&mut h);
    active_id.hash(&mut h);
    let key = h.finish();

    thread_local! {
        static MESH_CACHE: RefCell<Option<(u64, std::sync::Arc<mesh_builder::GpuMesh>)>> = const { RefCell::new(None) };
    }
    if let Some(hit) = MESH_CACHE.with(|c| {
        c.borrow()
            .as_ref()
            .filter(|(k, _)| *k == key)
            .map(|(_, m)| m.clone())
    }) {
        return hit;
    }
    let built = std::sync::Arc::new(mesh_builder::build_scene_tree_mesh(
        tree,
        camera,
        axes,
        show_box,
        show_xy_plane,
        axis_opts,
        is_light,
        is_classroom,
        hovered_id,
        active_id,
    ));
    MESH_CACHE.with(|c| *c.borrow_mut() = Some((key, built.clone())));
    built
}

/// 统一 3D 空间语义判定：与 2D `from_body_for_view` 同源，
/// 仅当显式声明 `x/y/z`、包含高度场函数曲面 `surface(x=, y=)`、且不含任何欧氏空间物体/物理场时进入 3D 函数图自适应显示比例。
pub(crate) fn scene_tree_is_3d_graph(
    tree: &tutorlang::SceneTree,
    view_bounds: &tutorlang::ViewBounds,
) -> bool {
    if view_bounds.x.is_none() || view_bounds.y.is_none() || view_bounds.z.is_none() {
        return false;
    }
    fn scan(nodes: &[tutorlang::SceneNode], has_hf: &mut bool, has_euclid: &mut bool) {
        use tutorlang::NodeGeom;
        for n in nodes {
            if n.opacity <= 0.001 {
                continue;
            }
            match &n.geom {
                NodeGeom::Surface {
                    is_heightfield: true,
                    ..
                } => *has_hf = true,
                NodeGeom::Surface {
                    is_heightfield: false,
                    ..
                }
                | NodeGeom::BodyProjection { .. }
                | NodeGeom::GraphProjection { .. }
                | NodeGeom::FieldProjection { .. }
                | NodeGeom::ParticleProjection { .. }
                | NodeGeom::Box3D { .. }
                | NodeGeom::Cylinder { .. }
                | NodeGeom::Cone { .. }
                | NodeGeom::Circle { .. }
                | NodeGeom::Plane { .. } => *has_euclid = true,
                NodeGeom::Group { children } => scan(children, has_hf, has_euclid),
                _ => {}
            }
        }
    }
    let mut has_hf = false;
    let mut has_euclid = false;
    scan(&tree.nodes, &mut has_hf, &mut has_euclid);
    has_hf && !has_euclid
}

/// 统一构建 3D 场景相机（供渲染、轴标签拾取、3D 可拖节点拾取与拖拽反投影共享唯一真相源）。
pub(crate) fn scene_3d_camera(
    tree: &tutorlang::SceneTree,
    body: CanvasRect,
    view_bounds: &tutorlang::ViewBounds,
    orbit_angles: [f64; 2],
    view_cam: &crate::reader_state::ViewCameraState,
) -> SpatialProjection {
    let aabb = if view_bounds.x.is_some() && view_bounds.y.is_some() && view_bounds.z.is_some() {
        None
    } else {
        mesh_builder::compute_scene_tree_aabb(tree)
    };
    let [yaw, pitch] = view_cam.snapped_3d_angles(orbit_angles[0], orbit_angles[1]);
    let mut cam = SpatialProjection::from_scene_bounds(
        body,
        view_bounds.x,
        view_bounds.y,
        view_bounds.z,
        aabb,
        [yaw, pitch],
    );
    if scene_tree_is_3d_graph(tree, view_bounds) {
        cam = cam.with_graph_aspect(body);
    }
    cam.with_angles_and_zoom(yaw, pitch, view_cam.zoom_3d * 1.28)
}

/// 3D 视图中按屏幕坐标 `(sx, sy)` 拾取最近的可拖拽图元，返回 `(node_id, [wx, wy, wz])`。
pub(crate) fn hit_test_3d_draggable(
    tree: &tutorlang::SceneTree,
    camera: SpatialProjection,
    sx: f64,
    sy: f64,
) -> Option<(String, [f64; 3])> {
    fn walk(
        nodes: &[tutorlang::SceneNode],
        parent_tf: &tutorlang::Transform2D,
        parent_op: f64,
        inherited_drag_id: Option<&str>,
        camera: SpatialProjection,
        sx: f64,
        sy: f64,
        best: &mut Option<(f64, f64, String, [f64; 3])>,
    ) {
        for node in nodes {
            let op = parent_op * node.opacity;
            if op <= 0.05 {
                continue;
            }
            let xf = parent_tf.compose(&node.transform);
            let drag_id = node
                .drag
                .as_ref()
                .map(|_| node.id.as_str())
                .or(inherited_drag_id);
            match &node.geom {
                tutorlang::NodeGeom::Group { children } => {
                    walk(children, &xf, op, drag_id, camera, sx, sy, best);
                }
                _ => {
                    let Some(id) = drag_id else { continue };
                    let world = [xf.x, xf.y, xf.z];
                    let (px, py, pz) = camera.project(world);
                    let dist = (sx - f64::from(px)).hypot(sy - f64::from(py));
                    let hit_r = match &node.geom {
                        tutorlang::NodeGeom::Sphere { radius } => {
                            let (qx, qy, _) =
                                camera.project([world[0] + radius, world[1], world[2]]);
                            let (rx, ry, _) =
                                camera.project([world[0], world[1] + radius, world[2]]);
                            let sr = (f64::from(qx) - f64::from(px))
                                .hypot(f64::from(qy) - f64::from(py))
                                .max(
                                    (f64::from(rx) - f64::from(px))
                                        .hypot(f64::from(ry) - f64::from(py)),
                                );
                            (sr + 8.0).max(24.0)
                        }
                        tutorlang::NodeGeom::Box3D { size } => {
                            let hr = 0.5 * size[0].max(size[1]).max(size[2]);
                            let (qx, qy, _) = camera.project([world[0] + hr, world[1], world[2]]);
                            let sr = (f64::from(qx) - f64::from(px))
                                .hypot(f64::from(qy) - f64::from(py));
                            (sr + 6.0).max(24.0)
                        }
                        _ => 24.0,
                    };
                    if dist <= hit_r
                        && best.as_ref().is_none_or(|(best_d, best_z, _, _)| {
                            // 优先更靠前的图元；深度接近时取屏幕中心更近者
                            (pz < *best_z - 1e-3)
                                || ((pz - *best_z).abs() <= 1e-3 && dist < *best_d)
                        })
                    {
                        *best = Some((dist, pz, id.to_owned(), world));
                    }
                }
            }
        }
    }
    let mut best = None;
    walk(
        &tree.nodes,
        &tutorlang::Transform2D::default(),
        1.0,
        None,
        camera,
        sx,
        sy,
        &mut best,
    );
    best.map(|(_, _, id, world)| (id, world))
}

/// 从 `SceneTree` 中提取 3D 连续体积场（`v3.field(...)`）并映射到相机显示空间包围盒。
#[cfg(not(target_arch = "wasm32"))]
fn extract_volume_3d<'a>(
    tree: &'a tutorlang::SceneTree,
    camera: SpatialProjection,
) -> Option<gpu::VolumeRenderInput<'a>> {
    fn walk<'a>(
        nodes: &'a [tutorlang::SceneNode],
        camera: SpatialProjection,
    ) -> Option<gpu::VolumeRenderInput<'a>> {
        for n in nodes {
            match &n.geom {
                tutorlang::NodeGeom::Field {
                    bounds,
                    bounds_z: Some([z0, z1]),
                    volume: Some(vol),
                    ..
                } => {
                    let p0 = camera.to_display([
                        bounds[0].min(bounds[1]),
                        bounds[2].min(bounds[3]),
                        z0.min(*z1),
                    ]);
                    let p1 = camera.to_display([
                        bounds[0].max(bounds[1]),
                        bounds[2].max(bounds[3]),
                        z0.max(*z1),
                    ]);
                    return Some(gpu::VolumeRenderInput {
                        source: gpu::VolumeSource::Cpu(vol),
                        display_min: [p0[0] as f32, p0[1] as f32, p0[2] as f32],
                        display_max: [p1[0] as f32, p1[1] as f32, p1[2] as f32],
                        light_dir: [0.46, 0.28, 0.84],
                    });
                }
                tutorlang::NodeGeom::Group { children } => {
                    if let Some(found) = walk(children, camera) {
                        return Some(found);
                    }
                }
                _ => {}
            }
        }
        None
    }
    walk(&tree.nodes, camera)
}

/// 统一 `SceneTree` 的 3D 渲染管线（统一风格）：
/// 1. 3D 包围盒 + XY 网格（2D 底层）
/// 2. Native `wgpu 29` 4-Pass Depth Peeling 真 GPU 离屏渲染 → `Painter::draw_rgba` 零闪烁同步合成
/// 3. 2D 顶层清晰矢量叠加（3D 线段/箭头/折线/点型/角度/带碰撞避让与 3px 白色光晕的标注 + 动态边缘坐标轴）
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_scene_tree_3d(
    mut painter: Painter,
    view_id: &str,
    tree: &tutorlang::SceneTree,
    body: CanvasRect,
    view_bounds: &tutorlang::ViewBounds,
    orbit_angles: [f64; 2],
    view_cam: &crate::reader_state::ViewCameraState,
    axes: bool,
    show_box: bool,
    show_xy_plane: bool,
    bg: Option<tutorlang::SceneColor>,
    axis_opts: Option<&tutorlang::CanvasCardAxisOptions>,
    is_light: bool,
    is_classroom: bool,
    hovered_id: Option<&str>,
    active_id: Option<&str>,
    sims: Option<&crate::sim_engine::SimWorld>,
    target: crate::scene_renderer::RenderBackendTarget,
) -> Painter {
    let camera = scene_3d_camera(tree, body, view_bounds, orbit_angles, view_cam);
    let viewport = MathViewport::from_body(
        body,
        [
            camera.bounds[0][0],
            camera.bounds[0][1],
            camera.bounds[1][0],
            camera.bounds[1][1],
        ],
    );

    // 1. Native wgpu 29 / WASM WebGL 2 3D 离屏渲染并同步绘制
    //    （12 棱立方体包围盒、XY 半透明参考底板与网格、过原点坐标轴杆、全部 3D 几何体、3D 体积场与动态 3D 仿真体统一进 Depth Peeling）
    {
        let mesh = build_scene_tree_mesh_cached(
            tree,
            camera,
            axes,
            show_box,
            show_xy_plane,
            axis_opts,
            is_light,
            is_classroom,
            hovered_id,
            active_id,
        );
        let sim_3d = sims.and_then(|s| s.build_3d_sim_overlay(view_id, tree, camera, is_light));
        let has_sim = sim_3d.as_ref().is_some_and(|s| !s.is_empty());
        #[cfg(not(target_arch = "wasm32"))]
        let vol_3d = extract_volume_3d(tree, camera)
            .or_else(|| sims.and_then(|s| s.extract_3d_sim_volume(view_id, tree, camera)));
        #[cfg(not(target_arch = "wasm32"))]
        let sprites_3d = sims.and_then(|s| s.extract_3d_sim_sprites(view_id, tree));
        #[cfg(not(target_arch = "wasm32"))]
        let has_vol_or_bg = vol_3d.is_some() || sprites_3d.is_some() || bg.is_some();
        #[cfg(target_arch = "wasm32")]
        let has_vol_or_bg = false;
        if !mesh.is_empty() || has_sim || has_vol_or_bg {
            let dest = bounds(
                point(px(body.x as f32), px(body.y as f32)),
                size(px(body.width as f32), px(body.height as f32)),
            );
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let ssaa = if target == crate::scene_renderer::RenderBackendTarget::LiveSurface {
                    (nsh_core::prelude::pixel_ratio() as f64).clamp(2.0, 2.5)
                } else {
                    2.0
                };
                let w_px = (body.width * ssaa).round().clamp(1.0, 2400.0) as u32;
                let h_px = (body.height * ssaa).round().clamp(1.0, 2400.0) as u32;
                let surface_id =
                    if target == crate::scene_renderer::RenderBackendTarget::LiveSurface {
                        gpu::render_math3d_iosurface_with_sim(
                            view_id,
                            &mesh,
                            sim_3d.as_deref(),
                            vol_3d.clone(),
                            sprites_3d.clone(),
                            bg,
                            camera,
                            body.width as f32,
                            body.height as f32,
                            w_px,
                            h_px,
                        )
                    } else {
                        None
                    };
                if let Some(surface_id) = surface_id {
                    painter = painter.draw_gpu_surface(surface_id, dest);
                } else if let Some(pixels) = gpu::render_math3d_offscreen_with_sim(
                    &mesh,
                    sim_3d.as_deref(),
                    vol_3d,
                    sprites_3d,
                    bg,
                    camera,
                    body.width as f32,
                    body.height as f32,
                    w_px,
                    h_px,
                ) {
                    painter = painter.draw_rgba(w_px, h_px, pixels, dest);
                }
            }
            #[cfg(all(
                not(target_arch = "wasm32"),
                not(any(target_os = "macos", target_os = "ios"))
            ))]
            {
                let _ = target;
                let ssaa = (nsh_core::prelude::pixel_ratio() as f64).clamp(1.5, 2.0);
                let w_px = (body.width * ssaa).round().clamp(1.0, 1152.0) as u32;
                let h_px = (body.height * ssaa).round().clamp(1.0, 1152.0) as u32;
                if let Some(pixels) = gpu::render_math3d_offscreen_with_sim(
                    &mesh,
                    sim_3d.as_deref(),
                    vol_3d,
                    sprites_3d,
                    bg,
                    camera,
                    body.width as f32,
                    body.height as f32,
                    w_px,
                    h_px,
                ) {
                    painter = painter.draw_rgba(w_px, h_px, pixels, dest);
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = target;
                // Web 走 WebGL2 零拷贝 GPU-to-GPU blit（无 toDataURL 回读，全高清 120fps）
                let ssaa = (nsh_core::prelude::pixel_ratio() as f64).clamp(2.0, 2.5);
                let w_px = (body.width * ssaa).round().clamp(1.0, 2400.0) as u32;
                let h_px = (body.height * ssaa).round().clamp(1.0, 2400.0) as u32;
                if let Some(surface_id) = web::rasterize_math3d_mesh(
                    &mesh,
                    camera,
                    body.width as f32,
                    body.height as f32,
                    w_px,
                    h_px,
                ) {
                    painter = painter.draw_gpu_surface(surface_id, dest);
                }
            }
        }
    }

    // 3. 顶层 2D 纯标注层（消费 scene_lowering 统一原语 + 时序连贯避让 + 向量法向锁定 + 深度淡出）
    painter = draw_scene_tree_3d_overlay(
        painter,
        &tree.nodes,
        camera,
        viewport,
        is_light,
        is_classroom,
    );

    // 4. 顶层坐标轴端字母与刻度文字（轴杆本身已进入 GPU 3D Depth Peeling 管线，draw_rods = false）
    draw_spatial_axes_inner(painter, axes, axis_opts, camera, viewport, is_light, false)
}

/// 场景 2 3D 科学显微镜目镜渲染器：复用主 3D 视口同一缓存网格与 `DynamicSim3D`，
/// 使用 `SpatialProjection::zoomed_loupe` 在独立 `"{view_id}::__loupe"` IOSurface 上零拷贝渲染高倍 3D PBR 局部放大画面。
#[allow(clippy::too_many_arguments)]
pub(super) fn render_scene_tree_3d_loupe(
    mut painter: Painter,
    view_id: &str,
    tree: &tutorlang::SceneTree,
    main_body: CanvasRect,
    view_bounds: &tutorlang::ViewBounds,
    orbit_angles: [f64; 2],
    view_cam: &crate::reader_state::ViewCameraState,
    show_box: bool,
    show_xy_plane: bool,
    focus_norm: [f64; 2],
    zoom: f64,
    ep_size: f64,
    is_light: bool,
    sims: Option<&crate::sim_engine::SimWorld>,
    target: crate::scene_renderer::RenderBackendTarget,
) -> (Painter, f64) {
    let main_cam = scene_3d_camera(tree, main_body, view_bounds, orbit_angles, view_cam);
    let rx = main_body.x + focus_norm[0].clamp(0.0, 1.0) * main_body.width;
    let ry = main_body.y + focus_norm[1].clamp(0.0, 1.0) * main_body.height;
    let main_cx = main_body.x + main_body.width * 0.5;
    let main_cy = main_body.y + main_body.height * 0.5;
    let loupe_cam = main_cam.zoomed_loupe(rx - main_cx, ry - main_cy, zoom, ep_size);

    let mesh = build_scene_tree_mesh_cached(
        tree,
        main_cam,
        false,
        show_box,
        show_xy_plane,
        None,
        is_light,
        false,
        None,
        None,
    );
    let sim_3d = sims.and_then(|s| s.build_3d_sim_overlay(view_id, tree, main_cam, is_light));
    let has_sim = sim_3d.as_ref().is_some_and(|s| !s.is_empty());
    #[cfg(not(target_arch = "wasm32"))]
    let vol_loupe = extract_volume_3d(tree, loupe_cam)
        .or_else(|| sims.and_then(|s| s.extract_3d_sim_volume(view_id, tree, loupe_cam)));
    #[cfg(not(target_arch = "wasm32"))]
    let sprites_loupe = sims.and_then(|s| s.extract_3d_sim_sprites(view_id, tree));
    #[cfg(not(target_arch = "wasm32"))]
    let has_vol_loupe = vol_loupe.is_some() || sprites_loupe.is_some();
    #[cfg(target_arch = "wasm32")]
    let has_vol_loupe = false;
    if !mesh.is_empty() || has_sim || has_vol_loupe {
        let s = ep_size.max(64.0);
        let dest = bounds(point(px(0.0), px(0.0)), size(px(s as f32), px(s as f32)));
        let loupe_vid = format!("{view_id}::__loupe");
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let ssaa = if target == crate::scene_renderer::RenderBackendTarget::LiveSurface {
                (nsh_core::prelude::pixel_ratio() as f64).clamp(2.0, 2.5)
            } else {
                2.0
            };
            let px_dim = (s * ssaa).round().clamp(128.0, 1024.0) as u32;
            let surface_id = if target == crate::scene_renderer::RenderBackendTarget::LiveSurface {
                gpu::render_math3d_iosurface_with_sim(
                    &loupe_vid,
                    &mesh,
                    sim_3d.as_deref(),
                    vol_loupe.clone(),
                    sprites_loupe.clone(),
                    None,
                    loupe_cam,
                    s as f32,
                    s as f32,
                    px_dim,
                    px_dim,
                )
            } else {
                None
            };
            if let Some(surface_id) = surface_id {
                painter = painter.draw_gpu_surface(surface_id, dest);
            } else if let Some(pixels) = gpu::render_math3d_offscreen_with_sim(
                &mesh,
                sim_3d.as_deref(),
                vol_loupe,
                sprites_loupe,
                None,
                loupe_cam,
                s as f32,
                s as f32,
                px_dim,
                px_dim,
            ) {
                painter = painter.draw_rgba(px_dim, px_dim, pixels, dest);
            }
        }
        #[cfg(all(
            not(target_arch = "wasm32"),
            not(any(target_os = "macos", target_os = "ios"))
        ))]
        {
            let _ = (loupe_vid, target);
            let px_dim = (s * 2.0).round().clamp(128.0, 640.0) as u32;
            if let Some(pixels) = gpu::render_math3d_offscreen_with_sim(
                &mesh,
                sim_3d.as_deref(),
                vol_loupe,
                sprites_loupe,
                None,
                loupe_cam,
                s as f32,
                s as f32,
                px_dim,
                px_dim,
            ) {
                painter = painter.draw_rgba(px_dim, px_dim, pixels, dest);
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (loupe_vid, dest, target);
        }
    }
    (painter, loupe_cam.scale)
}

#[allow(clippy::too_many_arguments)]
fn draw_scene_tree_3d_overlay(
    painter: Painter,
    nodes: &[tutorlang::SceneNode],
    camera: SpatialProjection,
    viewport: MathViewport,
    is_light: bool,
    is_classroom: bool,
) -> Painter {
    use crate::scene_2d::{GeometryLabels, LabelRect};
    use crate::scene_lowering::{
        AnnotationKind, ClipRegion, LowerCtx, RenderPrim, visit_scene_primitives,
    };
    let unit = viewport.style_scale() as f32;
    let unit_f64 = viewport.style_scale().max(1e-4);
    let font_scale = if is_classroom { 1.25_f64 } else { 1.0_f64 };
    let default_stroke = if is_light {
        tutorlang::SceneColor::rgba(15.0 / 255.0, 23.0 / 255.0, 42.0 / 255.0, 1.0)
    } else {
        tutorlang::SceneColor::rgba(226.0 / 255.0, 232.0 / 255.0, 240.0 / 255.0, 1.0)
    };
    let center_depth = camera.project(camera.world_center()).2;
    let db = camera.display_bounds();
    let depth_span =
        ((db[0][1] - db[0][0]).abs() + (db[1][1] - db[1][0]).abs() + (db[2][1] - db[2][0]).abs())
            / 3.0;
    let ctx = LowerCtx {
        clip: ClipRegion::Box3D(camera.bounds),
        default_stroke,
        hovered_id: None,
        active_id: None,
        arc_steps: 12,
        emit_labels: true,
        spotlight: None,
    };

    let mut labels = GeometryLabels::new(viewport, false, None);
    labels.set_depth_gate((depth_span * 0.18).max(0.45));
    let mut pending_labels: Vec<(
        usize,
        [f64; 3],
        Option<[f64; 3]>,
        &str,
        tutorlang::SceneColor,
        f64,
    )> = Vec::new();
    let mut painter_slot = Some(painter);

    visit_scene_primitives(nodes, ctx, &mut |prim| match prim {
        RenderPrim::Annotation {
            kind: AnnotationKind::Text { content, font_size },
            pos,
            color,
            opacity,
            ..
        } => {
            let (sx, sy, _) = camera.project(pos);
            let col = Hsla::from(Rgba {
                r: color.r as f32,
                g: color.g as f32,
                b: color.b as f32,
                a: (color.a * opacity) as f32,
            });
            let p = painter_slot.take().unwrap();
            painter_slot = Some(draw_spatial_caption_themed(
                p,
                content,
                (sx, sy),
                font_size * font_scale,
                unit,
                col,
                is_light,
            ));
        }
        RenderPrim::Point {
            pos,
            radius,
            opacity,
            ..
        } => {
            if opacity >= 0.55 {
                let (sx, sy, depth) = camera.project(pos);
                let sr_screen = (radius * 30.0).clamp(4.0, 10.0);
                labels.add_point_3d((sx, sy), sr_screen / unit_f64 + 4.0, depth);
            }
        }
        RenderPrim::Polyline {
            pts,
            width,
            opacity,
            arrow_end,
            ..
        } => {
            // 同深度门控的 3D 前景向量/短线段障碍（跨深度不推挤，彻底消除穿行吸附感）
            if opacity >= 0.55 && (arrow_end || pts.len() == 2) && pts.len() >= 2 {
                let (x0, y0, d0) = camera.project(pts[0]);
                let (x1, y1, d1) = camera.project(pts[pts.len() - 1]);
                labels.add_line_3d((x0, y0), (x1, y1), width / unit_f64 + 3.0, (d0 + d1) * 0.5);
            }
        }
        RenderPrim::Label {
            world,
            dir_world,
            text,
            primary_color,
            opacity,
            ..
        } => {
            let idx = pending_labels.len();
            pending_labels.push((idx, world, dir_world, text, primary_color, opacity));
        }
        RenderPrim::Circle { .. }
        | RenderPrim::Solid3D { .. }
        | RenderPrim::RasterField { .. }
        | RenderPrim::Annotation { .. } => {}
    });

    let mut painter = painter_slot.unwrap();
    let view_prefix = nodes.first().map(|n| n.id.as_str()).unwrap_or("v3");
    let now_wall = nsh_core::time::unix_ms();
    let font_sz = crate::fonts::clamp_logical_font_size(
        18.0 * font_scale,
        f64::from(unit),
        crate::fonts::BOARD_MIN_FONT_PT * font_scale,
    );
    let label_h = (font_sz * 1.15).max(16.0).round();

    // 按相机深度从近到远排序落位（前景优先权最高，永不躲让后景；跨深度遮挡走柔顺淡出）
    let mut projected: Vec<(
        usize,
        [f64; 3],
        Option<[f64; 3]>,
        &str,
        tutorlang::SceneColor,
        f64,
        f32,
        f32,
        f64,
    )> = pending_labels
        .into_iter()
        .filter(|(_, _, _, text, _, _)| !text.is_empty())
        .map(|(idx, world, dir_world, text, col, op)| {
            let (sx, sy, depth) = camera.project(world);
            (idx, world, dir_world, text, col, op, sx, sy, depth)
        })
        .collect();
    projected.sort_by(|a, b| a.8.partial_cmp(&b.8).unwrap_or(std::cmp::Ordering::Equal));

    let mut draw_list: Vec<(&str, (f32, f32), Hsla)> = Vec::with_capacity(projected.len());
    for (lbl_idx, world, dir_world, text, primary_color, opacity, sx, sy, depth) in projected {
        let dir_screen = dir_world.map(|d| {
            let (ex, ey, _) = camera.project([world[0] + d[0], world[1] + d[1], world[2] + d[2]]);
            (f64::from(ex - sx), f64::from(ey - sy))
        });
        let depth_fade = if depth_span > 1e-4 {
            (1.0 - ((depth - center_depth) / (depth_span * 1.6)).clamp(0.0, 0.38)) as f32
        } else {
            1.0
        };
        let width_logical = f64::from(measure_board_label(text, font_sz))
            .max(24.0)
            .round();
        let (lx, ly) = labels.logical((sx, sy));
        let tkey = format!("3d:{view_prefix}:{lbl_idx}:{text}");
        let (rect, occlusion_vis) = labels.place_temporal_3d(
            LabelRect {
                left: lx.round(),
                top: ly.round() - font_sz,
                width: width_logical,
                height: label_h,
            },
            Some(&tkey),
            dir_screen,
            depth,
            now_wall,
        );
        let chosen = labels.screen(rect.left, rect.top + font_sz);
        let mut faded_col = Hsla::from(Rgba {
            r: primary_color.r as f32,
            g: primary_color.g as f32,
            b: primary_color.b as f32,
            a: (primary_color.a * opacity) as f32,
        });
        faded_col.a *= depth_fade * occlusion_vis;
        draw_list.push((text, chosen, faded_col));
    }
    // 从远到近绘制，保证前景文字始终盖在后景淡出文字之上
    for (text, chosen, faded_col) in draw_list.into_iter().rev() {
        painter =
            draw_spatial_caption_themed(painter, text, chosen, font_sz, unit, faded_col, is_light);
    }
    painter
}

#[cfg(test)]
mod math3d_tests {
    use super::*;
    use std::sync::Arc;
    use tutorlang::{NodeGeom, SceneColor, SceneNode, SceneTree, Transform2D};

    #[test]
    fn naga_wgsl_translates_to_valid_webgl2_glsl_es300() {
        for (name, src) in [
            ("vs_main", math3d_glsl::MATH3D_VS_GLSL),
            ("fs_peel", math3d_glsl::MATH3D_FS_PEEL_GLSL),
            ("vs_fullscreen", math3d_glsl::MATH3D_VS_FULLSCREEN_GLSL),
            ("fs_under", math3d_glsl::MATH3D_FS_UNDER_GLSL),
        ] {
            assert!(
                src.starts_with("#version 300 es"),
                "{name} must emit GLSL ES 300 header, got: {}",
                &src[..src.len().min(60)]
            );
            assert!(src.contains("void main()"), "{name} missing main()");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wgpu_4_pass_depth_peeling_renders_overlapping_3d_primitives_and_caches_frame() {
        let tree = SceneTree {
            nodes: vec![
                SceneNode {
                    id: "s1".into(),
                    transform: Transform2D::translate_3d(0.0, 0.0, 0.0),
                    opacity: 1.0,
                    stroke: None,
                    fill: Some(SceneColor::rgba(
                        45.0 / 255.0,
                        112.0 / 255.0,
                        179.0 / 255.0,
                        0.55,
                    )),
                    label: None,
                    geom: NodeGeom::Sphere { radius: 1.6 },
                    drag: None,
                    emerge_from: None,
                },
                SceneNode {
                    id: "disk".into(),
                    transform: Transform2D::translate_3d(0.4, 0.0, 0.0),
                    opacity: 1.0,
                    stroke: Some(SceneColor::rgba(
                        199.0 / 255.0,
                        68.0 / 255.0,
                        64.0 / 255.0,
                        1.0,
                    )),
                    fill: Some(SceneColor::rgba(
                        199.0 / 255.0,
                        68.0 / 255.0,
                        64.0 / 255.0,
                        0.50,
                    )),
                    label: None,
                    geom: NodeGeom::Circle {
                        radius: 1.5,
                        stroke_width: 2.5,
                        line_style: tutorlang::LineStyleKind::Solid,
                        normal: [1.0, 0.0, 0.0],
                    },
                    drag: None,
                    emerge_from: None,
                },
            ],
        };
        assert!(mesh_builder::scene_tree_has_3d(&tree));
        let aabb = mesh_builder::compute_scene_tree_aabb(&tree);
        let body = CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 128.0,
            height: 128.0,
        };
        let camera =
            SpatialProjection::from_scene_bounds(body, None, None, None, aabb, [-0.62, 0.42]);
        let mesh = mesh_builder::build_scene_tree_mesh(
            &tree, camera, true, true, true, None, true, false, None, None,
        );
        assert!(!mesh.is_empty());

        // 验证视角旋转不变量：旋转 (yaw, pitch) 后 3D 世界空间虚线/几何网格的 hash 与顶点完全一致（零虚线滑动）
        let rotated_cam =
            SpatialProjection::from_scene_bounds(body, None, None, None, aabb, [1.15, -0.35]);
        let dash_tree = SceneTree {
            nodes: vec![SceneNode {
                id: "dash_seg".into(),
                transform: Transform2D::default(),
                opacity: 1.0,
                stroke: Some(SceneColor::rgba(0.2, 0.4, 0.8, 1.0)),
                fill: None,
                label: None,
                geom: NodeGeom::Segment {
                    p1: [-2.0, 0.0, -1.0],
                    p2: [2.0, 1.5, 2.0],
                    width: 2.5,
                    arrow: false,
                    line_style: tutorlang::LineStyleKind::Dashed,
                    ticks: 0,
                    chevrons: 0,
                },
                drag: None,
                emerge_from: None,
            }],
        };
        let m1 = mesh_builder::build_scene_tree_mesh(
            &dash_tree, camera, false, false, false, None, true, false, None, None,
        );
        let m2 = mesh_builder::build_scene_tree_mesh(
            &dash_tree,
            rotated_cam,
            false,
            false,
            false,
            None,
            true,
            false,
            None,
            None,
        );
        assert!(!m1.is_empty());
        assert_eq!(
            m1.hash, m2.hash,
            "3D dashed mesh must be rotation-invariant in world space"
        );

        let Some(frame1) = gpu::render_math3d_offscreen(&mesh, camera, 128.0, 128.0, 256, 256)
        else {
            // 无 GPU 适配器的纯无头环境优雅跳过
            return;
        };
        assert_eq!(frame1.len(), 256 * 256 * 4);
        let non_empty_pixels = frame1.chunks_exact(4).filter(|px| px[3] > 0).count();
        assert!(
            non_empty_pixels > 2000,
            "expected substantial HiDPI 2x lit 3D coverage, got only {non_empty_pixels} non-transparent pixels"
        );
        // 验证 PremultipliedLast 不变量（R,G,B <= A）
        assert!(
            frame1
                .chunks_exact(4)
                .all(|px| px[0] <= px[3] && px[1] <= px[3] && px[2] <= px[3]),
            "Rgba8Unorm premultiplied output must satisfy RGB <= A"
        );

        let frame2 =
            gpu::render_math3d_offscreen(&mesh, camera, 128.0, 128.0, 256, 256).expect("cache hit");
        assert!(
            Arc::ptr_eq(&frame1, &frame2),
            "identical camera+mesh must hit GPU frame cache"
        );

        #[cfg(target_os = "macos")]
        {
            let surf_id = gpu::render_math3d_iosurface(&mesh, camera, 128.0, 128.0, 256, 256)
                .expect("macOS Metal IOSurface zero-copy render");
            assert!(surf_id > 0, "expected valid non-zero IOSurfaceID");
            let surf_id2 = gpu::render_math3d_iosurface(&mesh, camera, 128.0, 128.0, 256, 256)
                .expect("macOS IOSurface cache hit");
            assert_eq!(
                surf_id, surf_id2,
                "identical camera+mesh must reuse same IOSurfaceID"
            );
        }
    }

    /// Agent 友好的 3D 标签 360 帧轨迹回放工具（覆盖螺旋运动 + 视角慢旋），验证 3D 标签同样零翻面。
    #[test]
    fn trace_lesson_3d_label_trajectories() {
        use crate::reader_state::PlayerState;
        use crate::scene_2d::{GeometryLabels, LabelRect, clear_label_temporal_cache};
        use crate::scene_lowering::{ClipRegion, LowerCtx, RenderPrim, visit_scene_primitives};
        use unicode_width::UnicodeWidthStr;

        let rel = std::env::var("TUTORLANG_TRACE_LESSON")
            .unwrap_or_else(|_| "lessons/demos/magnetic-field-lorentz.tutor".to_owned());
        let frames: u64 = std::env::var("TUTORLANG_TRACE_FRAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(360);
        let out_path = std::env::var("TUTORLANG_TRACE_OUT_3D")
            .unwrap_or_else(|_| "/tmp/tutorlang_label_3d_trace.jsonl".to_owned());

        let lesson_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(&rel);
        let src = std::fs::read_to_string(&lesson_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", lesson_path.display()));
        let mut st = PlayerState::from_source(&src);

        let view_id = st
            .d2_views
            .iter()
            .find(|(_, v)| crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree))
            .map(|(k, _)| k.clone())
            .expect("lesson must contain at least one 3D view");

        let body = CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 420.0,
            height: 420.0,
        };
        let dt_ms = 1000.0 / 60.0;
        let default_stroke = tutorlang::SceneColor::rgba(0.15, 0.2, 0.28, 1.0);
        clear_label_temporal_cache();

        let mut style_scale = 1.0_f64;
        let (_, events) = tutorlang_trace::with_capture(|| {
            for frame in 0..frames {
                let now_ms = 1000.0 + frame as f64 * dt_ms;
                tutorlang_trace::set_frame(frame);
                let _ = st.advance_d2_transitions_dirty(now_ms);
                let Some(view_rt) = st.d2_views.get(&view_id) else {
                    continue;
                };
                let tree = &view_rt.tree;
                let b = view_rt.program.bounds;
                let camera = SpatialProjection::from_scene_bounds(
                    body,
                    Some([b[0], b[1]]),
                    Some([b[2], b[3]]),
                    Some([-3.2, 3.2]),
                    None,
                    [0.62 + frame as f64 * 0.004, 0.42],
                );
                let viewport = MathViewport::from_body(body, b);
                style_scale = viewport.style_scale();
                let unit_f64 = style_scale.max(1e-4);

                let depth_span = ((camera.bounds[0][1] - camera.bounds[0][0]).abs()
                    + (camera.bounds[1][1] - camera.bounds[1][0]).abs()
                    + (camera.bounds[2][1] - camera.bounds[2][0]).abs())
                    / 3.0;
                let mut labels = GeometryLabels::new(viewport, false, None);
                labels.set_depth_gate((depth_span * 0.18).max(0.45));
                let ctx = LowerCtx {
                    clip: ClipRegion::Box3D(camera.bounds),
                    default_stroke,
                    hovered_id: None,
                    active_id: None,
                    arc_steps: 12,
                    emit_labels: true,
                    spotlight: None,
                };
                let mut pending: Vec<(usize, [f64; 3], Option<[f64; 3]>, &str)> = Vec::new();
                visit_scene_primitives(&tree.nodes, ctx, &mut |prim| match prim {
                    RenderPrim::Point {
                        pos,
                        radius,
                        opacity,
                        ..
                    } if opacity >= 0.55 => {
                        let (sx, sy, depth) = camera.project(pos);
                        let sr_screen = (radius * 30.0).clamp(4.0, 10.0);
                        labels.add_point_3d((sx, sy), sr_screen / unit_f64 + 4.0, depth);
                    }
                    RenderPrim::Polyline {
                        pts,
                        width,
                        opacity,
                        arrow_end,
                        ..
                    } if opacity >= 0.55 && (arrow_end || pts.len() == 2) && pts.len() >= 2 => {
                        let (x0, y0, d0) = camera.project(pts[0]);
                        let (x1, y1, d1) = camera.project(pts[pts.len() - 1]);
                        labels.add_line_3d(
                            (x0, y0),
                            (x1, y1),
                            width / unit_f64 + 3.0,
                            (d0 + d1) * 0.5,
                        );
                    }
                    RenderPrim::Label {
                        world,
                        dir_world,
                        text,
                        ..
                    } => {
                        let idx = pending.len();
                        pending.push((idx, world, dir_world, text));
                    }
                    _ => {}
                });

                let view_prefix = tree
                    .nodes
                    .first()
                    .map(|n| n.id.as_str())
                    .unwrap_or(&view_id);
                let font_sz = crate::fonts::clamp_logical_font_size(
                    18.0,
                    viewport.style_scale(),
                    crate::fonts::BOARD_MIN_FONT_PT,
                );
                let label_h = (font_sz * 1.15).max(16.0).round();
                let mut projected: Vec<(usize, [f64; 3], Option<[f64; 3]>, &str, f32, f32, f64)> =
                    pending
                        .into_iter()
                        .filter(|(_, _, _, text)| !text.is_empty())
                        .map(|(idx, world, dir_world, text)| {
                            let (sx, sy, depth) = camera.project(world);
                            (idx, world, dir_world, text, sx, sy, depth)
                        })
                        .collect();
                projected
                    .sort_by(|a, b| a.6.partial_cmp(&b.6).unwrap_or(std::cmp::Ordering::Equal));
                for (lbl_idx, world, dir_world, text, sx, sy, depth) in projected {
                    let dir_screen = dir_world.map(|d| {
                        let (ex, ey, _) =
                            camera.project([world[0] + d[0], world[1] + d[1], world[2] + d[2]]);
                        (f64::from(ex - sx), f64::from(ey - sy))
                    });
                    let width_logical = (UnicodeWidthStr::width(text) as f64 * font_sz * 0.56)
                        .max(24.0)
                        .round();
                    let (lx, ly) = labels.logical((sx, sy));
                    let tkey = format!("3d:{view_prefix}:{lbl_idx}:{text}");
                    let _ = labels.place_temporal_3d(
                        LabelRect {
                            left: lx.round(),
                            top: ly.round() - font_sz,
                            width: width_logical,
                            height: label_h,
                        },
                        Some(&tkey),
                        dir_screen,
                        depth,
                        now_ms,
                    );
                }
            }
        });

        let meta = tutorlang_trace::TraceMeta {
            lesson: format!("{rel} [3D]"),
            viewport_px: [body.width, body.height],
            style_scale,
            frames,
            dt_ms,
            unit: "px".to_owned(),
        };
        tutorlang_trace::write_jsonl(&out_path, Some(&meta), &events)
            .expect("write 3d trace jsonl");
        let report = tutorlang_trace::analyze_offset_trajectories(&events, Some(meta), 15);
        println!("\n{}", report.to_agent_markdown());
        println!("L2 JSONL: {out_path} ({} events)", events.len());
        assert!(!events.is_empty(), "must record 3D label trajectory events");
    }

    #[test]
    fn auto_detects_3d_graph_vs_equal_aspect_from_scene_primitives() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let body = CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 640.0,
            height: 480.0,
        };
        let load_first_3d_cam = |rel: &str| {
            let src = std::fs::read_to_string(root.join(rel)).expect("read lesson");
            let st = crate::reader_state::PlayerState::from_source(&src);
            assert!(st.diagnostics.is_empty(), "{rel}: {:?}", st.diagnostics);
            let (view_id, view) = st
                .d2_views
                .iter()
                .find(|(_, v)| super::mesh_builder::scene_tree_has_3d(&v.tree))
                .expect("lesson must have a 3D view");
            let is_graph = super::scene_tree_is_3d_graph(&view.tree, &view.program.view_bounds);
            let cam_state = st.view_camera(view_id);
            let cam = super::scene_3d_camera(
                &view.tree,
                body,
                &view.program.view_bounds,
                view.orbit_angles,
                &cam_state,
            );
            (is_graph, cam)
        };

        // 统计二元正态曲面：纯高度场 + 显式 x/y/z=[0, 0.32] -> 自动进入 3D Graph 模式，Z 轴展示比例大幅拉高且真实 bounds 不变
        let (stats_graph, stats_cam) =
            load_first_3d_cam("lessons/3d2d/statistics-bivariate-normal-3d.tutor");
        assert!(
            stats_graph,
            "bivariate normal surface must auto-enter 3D Graph mode"
        );
        assert!(
            stats_cam.axis_scale[2] > 5.0,
            "expected Z display amplification > 5x, got {:?}",
            stats_cam.axis_scale
        );
        assert!(
            (stats_cam.bounds[2][1] - 0.32).abs() < 1e-6,
            "true world Z bounds must remain 0.32 for truthful ticks, got {:?}",
            stats_cam.bounds[2]
        );

        // 圆锥曲线（含 Cone/Plane 欧氏体）与黑洞测地线（含参数曲面+事件视界球）-> 保持严格 1:1:1 欧氏空间
        for rel in [
            "lessons/3d2d/geometry-conic-sections-3d.tutor",
            "lessons/3d2d/relativity-schwarzschild-blackhole-3d.tutor",
        ] {
            let (is_graph, cam) = load_first_3d_cam(rel);
            assert!(!is_graph, "{rel} must stay in 1:1:1 Euclidean Equal mode");
            assert_eq!(
                cam.axis_scale,
                [1.0, 1.0, 1.0],
                "{rel} must not distort axes"
            );
        }
    }
}
