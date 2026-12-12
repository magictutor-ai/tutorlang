use tutorlang_ir::{NodeGeom, SceneNode, Transform2D};

/// 提取节点在世界坐标系中的平移锚点。
pub fn node_anchor(node: &SceneNode) -> [f64; 2] {
    [node.transform.x, node.transform.y]
}

/// 计算节点局部抓点 `local_anchor` 在世界坐标系中的精确位置（含旋转与缩放）。
pub fn node_grab_pos(node: &SceneNode, local_anchor: [f64; 2]) -> [f64; 2] {
    node.transform.local_to_global(local_anchor)
}

/// 计算节点在给定累积世界变换 `world_tf` 下的包围盒 `[min_x, min_y, max_x, max_y]`（递归支持 `Group`）。
pub fn node_world_bounds_with_transform(
    node: &SceneNode,
    world_tf: Transform2D,
) -> Option<[f64; 4]> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut include_world = |wx: f64, wy: f64| {
        min_x = min_x.min(wx);
        min_y = min_y.min(wy);
        max_x = max_x.max(wx);
        max_y = max_y.max(wy);
    };
    let mut include_local = |lx: f64, ly: f64| {
        let g = world_tf.local_to_global([lx, ly]);
        include_world(g[0], g[1]);
    };

    match &node.geom {
        NodeGeom::Point { radius, .. } => {
            let r = radius.abs().max(0.15);
            include_local(-r, -r);
            include_local(r, r);
        }
        NodeGeom::Circle { radius, .. }
        | NodeGeom::Arc { radius, .. }
        | NodeGeom::Sphere { radius } => {
            let r = radius.abs().max(0.05);
            include_local(-r, -r);
            include_local(r, -r);
            include_local(r, r);
            include_local(-r, r);
        }
        NodeGeom::Rect { width, height, .. } => {
            let (hw, hh) = (width.abs() * 0.5, height.abs() * 0.5);
            include_local(-hw, -hh);
            include_local(hw, -hh);
            include_local(hw, hh);
            include_local(-hw, hh);
        }
        NodeGeom::Box3D { size } => {
            let hx = size[0].abs() * 0.5;
            let hy = size[1].abs() * 0.5;
            include_local(-hx, -hy);
            include_local(hx, hy);
        }
        NodeGeom::Polygon { points, .. } | NodeGeom::Polyline { points, .. } => {
            if points.is_empty() {
                return None;
            }
            for pt in points {
                include_local(pt[0], pt[1]);
            }
        }
        NodeGeom::Segment { p1, p2, .. } => {
            include_local(p1[0], p1[1]);
            include_local(p2[0], p2[1]);
        }
        NodeGeom::Cylinder {
            base1,
            base2,
            radius,
        } => {
            let r = radius.abs();
            for c in [base1, base2] {
                include_local(c[0] - r, c[1] - r);
                include_local(c[0] + r, c[1] + r);
            }
        }
        NodeGeom::Cone {
            base,
            vertex,
            radius,
        } => {
            let r = radius.abs();
            include_local(base[0] - r, base[1] - r);
            include_local(base[0] + r, base[1] + r);
            include_local(vertex[0], vertex[1]);
        }
        NodeGeom::Plane { p1, p2, p3 } => {
            for p in [p1, p2, p3] {
                include_local(p[0], p[1]);
            }
        }
        NodeGeom::Line { p1, p2, .. } => {
            include_local(p1[0], p1[1]);
            include_local(p2[0], p2[1]);
        }
        NodeGeom::Ray {
            origin, through, ..
        } => {
            include_local(origin[0], origin[1]);
            include_local(through[0], through[1]);
        }
        NodeGeom::Surface { grid, .. } => {
            for row in grid {
                for p in row {
                    include_local(p[0], p[1]);
                }
            }
        }
        NodeGeom::Mesh { vertices, .. } => {
            for p in vertices {
                include_local(p[0], p[1]);
            }
        }
        NodeGeom::Angle { points, .. } => {
            for p in points {
                include_local(p[0], p[1]);
            }
        }
        NodeGeom::Text { content, font_size }
        | NodeGeom::TexGroup {
            tex: content,
            font_size,
            ..
        } => {
            let half_w = (content.chars().count().max(1) as f64 * font_size * 0.015).max(0.4);
            let half_h = (font_size * 0.025).max(0.3);
            include_local(-half_w, -half_h);
            include_local(half_w, half_h);
        }
        NodeGeom::Field { bounds, .. }
        | NodeGeom::FieldProjection { bounds, .. }
        | NodeGeom::ParticleProjection { bounds, .. } => {
            include_world(bounds[0], bounds[2]);
            include_world(bounds[1], bounds[3]);
        }
        NodeGeom::BodyProjection { .. } | NodeGeom::GraphProjection { .. } => {}
        NodeGeom::Group { children } => {
            for child in children {
                let child_tf = world_tf.compose(&child.transform);
                if let Some(cb) = node_world_bounds_with_transform(child, child_tf) {
                    include_world(cb[0], cb[1]);
                    include_world(cb[2], cb[3]);
                }
            }
        }
    }

    if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
        Some([min_x, min_y, max_x, max_y])
    } else {
        None
    }
}

/// 计算顶层节点在世界坐标系下的包围盒 `[min_x, min_y, max_x, max_y]`（供 `DropTarget` 判定使用）。
pub fn node_world_bounds(node: &SceneNode) -> Option<[f64; 4]> {
    node_world_bounds_with_transform(node, node.transform)
}

pub(crate) fn point_in_bounds(p: [f64; 2], bounds: [f64; 4]) -> bool {
    p[0] >= bounds[0] && p[0] <= bounds[2] && p[1] >= bounds[1] && p[1] <= bounds[3]
}

pub(crate) fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

pub(crate) fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    dist2(a, b).sqrt()
}

pub(crate) fn project_point_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> (f64, f64) {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-12 {
        return (0.0, dist2(p, a));
    }
    let u = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let proj = [a[0] + vx * u, a[1] + vy * u];
    (u, dist2(p, proj))
}

pub(crate) fn apply_sharpness(u: f64, sharpness: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    let s = sharpness.max(1.0);
    if (s - 1.0).abs() <= 1e-9 {
        return u;
    }
    let a = u.powf(s);
    let b = (1.0 - u).powf(s);
    if (a + b) <= 1e-12 { u } else { a / (a + b) }
}
