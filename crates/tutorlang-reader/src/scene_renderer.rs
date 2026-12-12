use std::collections::HashMap;
use std::f32::consts::TAU;

use nsh_core::{
    canvas::{CanvasTextAlign, CanvasTextBaseline, LineCap, LineJoin},
    prelude::*,
};
use tutorlang::{
    CanvasCardAxisOptions, CanvasRect, NodeGeom, SceneColor, SceneNode, SceneTree,
    TimelineEvaluation, Transform2D, TutorDoc, TutorTex, WorldTargetRef,
};

use crate::color::{rgba_hex, scene_color_to_hsla};
use crate::scene_2d::{
    GeometryLabels, MathViewport, draw_board_2d_axes, draw_d2_avoided_label, format_exact_number,
};
use crate::tex::draw_latex_formula_fitted;

#[derive(Clone, Debug)]
pub struct D2DragHit {
    pub card_id: String,
    pub node_id: String,
    pub body_rect: CanvasRect,
    pub bounds: [f64; 4],
    pub world_pos: [f64; 2],
    /// 3D 场景拖拽时的水平反投影平面高度 `z`（2D 场景为 `None`）。
    pub drag_3d_plane_z: Option<f64>,
}

pub fn screen_to_d2_world(hit: &D2DragHit, sx: f64, sy: f64) -> [f64; 2] {
    let (wx, wy) = MathViewport::from_body(hit.body_rect, hit.bounds).to_world(sx, sy);
    [wx, wy]
}

fn transform_local_point(t: Transform2D, lx: f64, ly: f64) -> [f64; 2] {
    let rad = t.rot_deg.to_radians();
    let (sin_r, cos_r) = rad.sin_cos();
    let sx = lx * t.scale_x;
    let sy = ly * t.scale_y;
    [t.x + sx * cos_r - sy * sin_r, t.y + sx * sin_r + sy * cos_r]
}

fn point_in_polygon(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = poly.len() - 1;
    for i in 0..poly.len() {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        let intersects =
            ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// 当前画布的 D2 交互悬停/激活/选中状态与关键点/曲线追踪反馈。
#[derive(Clone, Copy, Debug, Default)]
pub struct D2InteractionOverlay<'a> {
    pub hovered_id: Option<&'a str>,
    pub active_id: Option<&'a str>,
    pub selected_id: Option<&'a str>,
    pub selected_curve_id: Option<&'a str>,
    pub trace_point: Option<[f64; 2]>,
    pub hovered_poi: Option<[f64; 2]>,
    pub cached_pois: Option<&'a [[f64; 2]]>,
    pub pinned_pois: &'a [[f64; 2]],
}

/// 统一风格拖拽轻磁吸：在屏幕 6px 阈值内轻吸坐标轴与半格/整格点（按住 Alt 临时关闭）。
pub fn soft_snap_d2_world(
    world_pos: [f64; 2],
    bounds: [f64; 4],
    width: f64,
    height: f64,
    alt_held: bool,
) -> [f64; 2] {
    if alt_held {
        return world_pos;
    }
    let body = inline_board_bounds(width.max(1.0), height.max(1.0));
    let vp = MathViewport::from_body(body, bounds);
    let tol_world = 6.0 / vp.scale.max(1.0);
    let raw = 40.0 / vp.scale.max(1.0);
    let exp = raw.max(1e-9).log10().floor();
    let base = 10_f64.powf(exp);
    let m = raw / base;
    let step = if m < 1.5 {
        0.5 * base
    } else if m < 3.5 {
        1.0 * base
    } else if m < 7.5 {
        2.5 * base
    } else {
        5.0 * base
    };
    let snap_axis = |v: f64| -> f64 {
        if v.abs() <= tol_world {
            return 0.0;
        }
        let nearest = (v / step).round() * step;
        if (v - nearest).abs() <= tol_world {
            if nearest.abs() < 1e-12 { 0.0 } else { nearest }
        } else {
            v
        }
    };
    [snap_axis(world_pos[0]), snap_axis(world_pos[1])]
}

thread_local! {
    static POINT_TRAILS: std::cell::RefCell<HashMap<String, std::collections::VecDeque<[f64; 2]>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// 清空指定视口内所有动点的历史留痕（点击「还原」或切换课例时调用）。
pub(super) fn clear_point_trails_for_view(view_id: &str) {
    let prefix = format!("{view_id}:");
    POINT_TRAILS.with(|cell| {
        cell.borrow_mut().retain(|k, _| !k.starts_with(&prefix));
    });
}

fn draw_coord_bubble(
    p: Painter,
    body: CanvasRect,
    sx: f32,
    sy: f32,
    wx: f64,
    wy: f64,
    grid: tutorlang::GridKind,
    is_light: bool,
) -> Painter {
    let text = if grid == tutorlang::GridKind::Polar {
        let r = wx.hypot(wy);
        let th = wy.atan2(wx).rem_euclid(std::f64::consts::TAU);
        format!(
            "(r={}, θ={})",
            format_exact_number(r),
            format_exact_number(th)
        )
    } else {
        format!("({}, {})", format_exact_number(wx), format_exact_number(wy))
    };
    let font_str = format!("500 12px {}", crate::fonts::BOARD_AXIS_FONT);
    let text_w = (text.chars().count() as f32 * 7.2 + 16.0).max(48.0);
    let pill_h = 22.0_f32;
    let min_x = body.x as f32 + 4.0;
    let max_x = (body.x + body.width) as f32 - text_w - 4.0;
    let min_y = body.y as f32 + 4.0;
    let max_y = (body.y + body.height) as f32 - pill_h - 4.0;
    let bx = (sx - text_w * 0.5).clamp(min_x, max_x.max(min_x));
    let by = (sy - pill_h - 12.0).clamp(min_y, max_y.max(min_y));
    let rect = Bounds {
        origin: point(px(bx), px(by)),
        size: size(px(text_w), px(pill_h)),
    };
    let (bg, border, fg) = if is_light {
        (
            rgba_hex(0xffffff, 0.96),
            rgba_hex(0xcbd5e1, 1.0),
            rgba_hex(0x0f172a, 1.0),
        )
    } else {
        (
            rgba_hex(0x1e293b, 0.96),
            rgba_hex(0x475569, 1.0),
            rgba_hex(0xf8fafc, 1.0),
        )
    };
    p.save()
        .fill_color(bg)
        .begin_path()
        .round_rect(rect, px(4.0))
        .fill()
        .stroke_color(border)
        .line_width(1.0)
        .begin_path()
        .round_rect(rect, px(4.0))
        .stroke()
        .font(&font_str)
        .fill_color(fg)
        .text_align(CanvasTextAlign::Center)
        .text_baseline(CanvasTextBaseline::Middle)
        .fill_text(&text, bx + text_w * 0.5, by + pill_h * 0.5 + 0.5)
        .restore()
}

/// 收集 2D 场景中可参与 POI 与曲线追踪的曲线段，并按顶层节点 `node_id` 归组
/// （同组 `implicit`/`inequality` 分支共享同一 `curve_id`，不会自相交；跳过填充多边形）。
fn collect_d2_curves(tree: &SceneTree) -> Vec<(String, Vec<[f64; 2]>)> {
    fn walk(
        nodes: &[SceneNode],
        parent: Transform2D,
        root_id: Option<&str>,
        out: &mut Vec<(String, Vec<[f64; 2]>)>,
    ) {
        for node in nodes {
            if node.opacity <= 0.05 {
                continue;
            }
            let xf = parent.compose(&node.transform);
            let cid = root_id.unwrap_or(node.id.as_str());
            match &node.geom {
                NodeGeom::Group { children } => walk(children, xf, Some(cid), out),
                NodeGeom::Polyline { points, .. } if points.len() >= 2 => {
                    // 按 NaN 奇点拆分为连续分支，避免跨断笔产生假交点
                    let mut seg: Vec<[f64; 2]> = Vec::new();
                    for p in points {
                        if p[0].is_finite() && p[1].is_finite() {
                            seg.push(transform_local_point(xf, p[0], p[1]));
                        } else if seg.len() >= 2 {
                            out.push((cid.to_owned(), std::mem::take(&mut seg)));
                        } else {
                            seg.clear();
                        }
                    }
                    if seg.len() >= 2 {
                        out.push((cid.to_owned(), seg));
                    }
                }
                NodeGeom::Segment { p1, p2, .. } => {
                    let a = transform_local_point(xf, p1[0], p1[1]);
                    let b = transform_local_point(xf, p2[0], p2[1]);
                    if a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite()
                    {
                        out.push((cid.to_owned(), vec![a, b]));
                    }
                }
                NodeGeom::Circle { radius, .. } if *radius > 1e-6 => {
                    let n = 64usize;
                    let mut pts = Vec::with_capacity(n + 1);
                    for i in 0..=n {
                        let ang = (i as f64 / n as f64) * std::f64::consts::TAU;
                        pts.push(transform_local_point(
                            xf,
                            radius * ang.cos(),
                            radius * ang.sin(),
                        ));
                    }
                    out.push((cid.to_owned(), pts));
                }
                _ => {}
            }
        }
    }
    let mut curves = Vec::new();
    walk(&tree.nodes, Transform2D::default(), None, &mut curves);
    curves
}

/// 点到线段的最短距离与最近投影点（屏幕空间像素距离 + 世界坐标最近点）。
fn nearest_on_segment_screen(
    vp: MathViewport,
    a: [f64; 2],
    b: [f64; 2],
    sx: f64,
    sy: f64,
) -> (f64, [f64; 2]) {
    let (ax, ay) = vp.to_screen(a[0], a[1]);
    let (bx, by) = vp.to_screen(b[0], b[1]);
    let dx = f64::from(bx - ax);
    let dy = f64::from(by - ay);
    let len2 = dx * dx + dy * dy;
    let t = if len2 <= 1e-9 {
        0.0
    } else {
        (((sx - f64::from(ax)) * dx + (sy - f64::from(ay)) * dy) / len2).clamp(0.0, 1.0)
    };
    let px = f64::from(ax) + dx * t;
    let py = f64::from(ay) + dy * t;
    let dist = (px - sx).hypot(py - sy);
    let world = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    (dist, world)
}

/// 统一风格曲线拾取：命中距离指针 ≤ 10px 内的最近曲线，返回 `(curve_id, 曲线上最近世界坐标)`。
pub(super) fn hit_test_d2_curve(
    tree: &SceneTree,
    bounds: [f64; 4],
    view_w: f64,
    view_h: f64,
    sx: f64,
    sy: f64,
) -> Option<(String, [f64; 2])> {
    let body = inline_board_bounds(view_w.max(1.0), view_h.max(1.0));
    let vp = MathViewport::from_body(body, bounds);
    let curves = collect_d2_curves(tree);
    let mut best: Option<(f64, String, [f64; 2])> = None;
    for (cid, pts) in &curves {
        for w in pts.windows(2) {
            if (w[1][1] - w[0][1]).abs() > 25.0 {
                continue;
            }
            let (dist, world) = nearest_on_segment_screen(vp, w[0], w[1], sx, sy);
            if dist <= 10.0 && best.as_ref().is_none_or(|b| dist < b.0) {
                best = Some((dist, cid.clone(), world));
            }
        }
    }
    best.map(|(_, cid, world)| (cid, world))
}

/// 统一风格沿曲线追踪：将指针投影到选中曲线的最近点，并在 8px 阈值内磁吸至该曲线的 POI。
pub(super) fn trace_d2_curve_point(
    tree: &SceneTree,
    curve_id: &str,
    pois: &[[f64; 2]],
    bounds: [f64; 4],
    view_w: f64,
    view_h: f64,
    sx: f64,
    sy: f64,
) -> Option<[f64; 2]> {
    let body = inline_board_bounds(view_w.max(1.0), view_h.max(1.0));
    let vp = MathViewport::from_body(body, bounds);
    // 优先磁吸至 8px 内的关键点
    for &[wx, wy] in pois {
        let (px, py) = vp.to_screen(wx, wy);
        if (f64::from(px) - sx).hypot(f64::from(py) - sy) <= 8.0 {
            return Some([wx, wy]);
        }
    }
    let curves = collect_d2_curves(tree);
    let mut best: Option<(f64, [f64; 2])> = None;
    for (cid, pts) in &curves {
        if cid != curve_id {
            continue;
        }
        for w in pts.windows(2) {
            if (w[1][1] - w[0][1]).abs() > 25.0 {
                continue;
            }
            let (dist, world) = nearest_on_segment_screen(vp, w[0], w[1], sx, sy);
            if best.as_ref().is_none_or(|b| dist < b.0) {
                best = Some((dist, world));
            }
        }
    }
    best.map(|(_, world)| world)
}

/// 曲线关键点（POI）计算规则：
/// 1. 仅在选中某条曲线（`selected_curve_id`）时计算该曲线的零点/截距、局部极值及与其他曲线的横截交点；
/// 2. 过滤近平行擦边交点（`|sin θ| < 0.14`）与重合曲线对（单对曲线交点 > 12 直接抑制，根治等值线重叠珍珠链）；
/// 3. 按「截距 → 交点 → 极值」优先级做 14px 屏幕空间最小间距去重，单曲线最多展示 32 个灰点。
pub(crate) fn compute_d2_pois_for_curve(
    tree: &SceneTree,
    selected_curve_id: Option<&str>,
    bounds: [f64; 4],
    view_w: f64,
    view_h: f64,
) -> Vec<[f64; 2]> {
    let Some(sel_id) = selected_curve_id else {
        return Vec::new();
    };
    let body = inline_board_bounds(view_w.max(1.0), view_h.max(1.0));
    let vp = MathViewport::from_body(body, bounds);
    let curves = collect_d2_curves(tree);
    let selected_branches: Vec<&Vec<[f64; 2]>> = curves
        .iter()
        .filter(|(cid, _)| cid == sel_id)
        .map(|(_, pts)| pts)
        .collect();
    if selected_branches.is_empty() {
        return Vec::new();
    }

    let mut intercepts: Vec<[f64; 2]> = Vec::new();
    let mut extrema: Vec<[f64; 2]> = Vec::new();
    for c in &selected_branches {
        for w in c.windows(2) {
            let ([x0, y0], [x1, y1]) = (w[0], w[1]);
            if (y1 - y0).abs() > 25.0 {
                continue;
            }
            if y0 * y1 <= 0.0 && (y1 - y0).abs() > 1e-9 {
                let t = -y0 / (y1 - y0);
                intercepts.push([x0 + (x1 - x0) * t, 0.0]);
            }
            if x0 * x1 <= 0.0 && (x1 - x0).abs() > 1e-9 {
                let t = -x0 / (x1 - x0);
                intercepts.push([0.0, y0 + (y1 - y0) * t]);
            }
        }
        for w in c.windows(3) {
            let (dx0, dx1) = (w[1][0] - w[0][0], w[2][0] - w[1][0]);
            let (dy0, dy1) = (w[1][1] - w[0][1], w[2][1] - w[1][1]);
            if dx0 * dx1 > 0.0
                && dy0.abs() > 1e-4
                && dy1.abs() > 1e-4
                && dy0.abs() < 8.0
                && dy1.abs() < 8.0
                && dy0 * dy1 < 0.0
            {
                extrema.push(w[1]);
            }
        }
    }

    // 与其他曲线求横截交点：按对方 curve_id 聚合，若单对曲线产生 > 12 个交点（重合等值线）则整对抑制
    let mut other_groups: HashMap<&str, Vec<&Vec<[f64; 2]>>> = HashMap::new();
    for (cid, pts) in &curves {
        if cid != sel_id {
            other_groups.entry(cid.as_str()).or_default().push(pts);
        }
    }
    let mut intersections: Vec<[f64; 2]> = Vec::new();
    for (_, other_branches) in other_groups {
        let mut pair_hits: Vec<[f64; 2]> = Vec::new();
        let mut coincident = false;
        'pair_search: for a_pts in &selected_branches {
            for a in a_pts.windows(2) {
                let (ax0, ay0, ax1, ay1) = (a[0][0], a[0][1], a[1][0], a[1][1]);
                let adx = ax1 - ax0;
                let ady = ay1 - ay0;
                if ady.abs() > 25.0 {
                    continue;
                }
                let a_len = adx.hypot(ady);
                if a_len <= 1e-9 {
                    continue;
                }
                for b_pts in &other_branches {
                    for b in b_pts.windows(2) {
                        let (bx0, by0, bx1, by1) = (b[0][0], b[0][1], b[1][0], b[1][1]);
                        let bdx = bx1 - bx0;
                        let bdy = by1 - by0;
                        if bdy.abs() > 25.0 {
                            continue;
                        }
                        let b_len = bdx.hypot(bdy);
                        if b_len <= 1e-9 {
                            continue;
                        }
                        let denom = adx * bdy - ady * bdx;
                        // 过滤近平行/擦边重合段（|sin θ| < 0.14 ≈ 8°）
                        if denom.abs() < 0.14 * a_len * b_len {
                            continue;
                        }
                        let t = ((bx0 - ax0) * bdy - (by0 - ay0) * bdx) / denom;
                        let u = ((bx0 - ax0) * ady - (by0 - ay0) * adx) / denom;
                        if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                            pair_hits.push([ax0 + adx * t, ay0 + ady * t]);
                            if pair_hits.len() > 12 {
                                coincident = true;
                                break 'pair_search;
                            }
                        }
                    }
                }
            }
        }
        if !coincident {
            intersections.extend(pair_hits);
        }
    }

    // 视口内裁剪 + 14px 屏幕最小间距去重 + 32 点上限（截距 > 交点 > 极值）
    const MIN_SCREEN_DIST_PX: f64 = 14.0;
    const MAX_POIS: usize = 32;
    let mut pois: Vec<[f64; 2]> = Vec::new();
    let mut pois_screen: Vec<(f64, f64)> = Vec::new();
    for pt in intercepts.into_iter().chain(intersections).chain(extrema) {
        if pois.len() >= MAX_POIS {
            break;
        }
        if !pt[0].is_finite() || !pt[1].is_finite() {
            continue;
        }
        let (sx, sy) = vp.to_screen(pt[0], pt[1]);
        let (sx, sy) = (f64::from(sx), f64::from(sy));
        if sx < body.x || sx > body.x + body.width || sy < body.y || sy > body.y + body.height {
            continue;
        }
        if pois_screen
            .iter()
            .any(|&(qx, qy)| (qx - sx).hypot(qy - sy) < MIN_SCREEN_DIST_PX)
        {
            continue;
        }
        pois.push(pt);
        pois_screen.push((sx, sy));
    }
    pois
}

pub(super) fn hit_test_cached_d2_poi(
    pois: &[[f64; 2]],
    pinned_pois: &[[f64; 2]],
    bounds: [f64; 4],
    view_w: f64,
    view_h: f64,
    sx: f64,
    sy: f64,
) -> Option<[f64; 2]> {
    if pois.is_empty() && pinned_pois.is_empty() {
        return None;
    }
    let body = inline_board_bounds(view_w.max(1.0), view_h.max(1.0));
    let vp = MathViewport::from_body(body, bounds);
    pinned_pois
        .iter()
        .chain(pois.iter())
        .copied()
        .find(|&[wx, wy]| {
            let (px_x, px_y) = vp.to_screen(wx, wy);
            (f64::from(px_x) - sx).hypot(f64::from(px_y) - sy) <= 10.0
        })
}

fn find_d2_node_world_pos(
    nodes: &[SceneNode],
    parent: Transform2D,
    target_id: &str,
) -> Option<[f64; 2]> {
    for node in nodes {
        let xf = parent.compose(&node.transform);
        if node.id == target_id {
            return Some([xf.x, xf.y]);
        }
        if let NodeGeom::Group { children } = &node.geom
            && let Some(pos) = find_d2_node_world_pos(children, xf, target_id)
        {
            return Some(pos);
        }
    }
    None
}

fn stroke_drag_halo(
    p: Painter,
    vis: crate::scene_lowering::DragVis,
    color: SceneColor,
    base_width: f32,
    op: f64,
) -> Painter {
    let Some((extra, alpha)) = vis.stroke_halo() else {
        return p;
    };
    p.stroke_color(scene_color_to_hsla(color, op * alpha))
        .line_width(base_width + extra as f32)
        .stroke()
}

fn hit_test_d2_geom(node: &SceneNode, world_tf: Transform2D, wx: f64, wy: f64, tol: f64) -> bool {
    let near_segment = |a: [f64; 2], b: [f64; 2]| {
        let [ax, ay] = transform_local_point(world_tf, a[0], a[1]);
        let [bx, by] = transform_local_point(world_tf, b[0], b[1]);
        let (dx, dy) = (bx - ax, by - ay);
        let length = dx * dx + dy * dy;
        let u = if length > 1e-12 {
            (((wx - ax) * dx + (wy - ay) * dy) / length).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (wx - ax - dx * u).hypot(wy - ay - dy * u) <= tol * 1.4
    };
    match &node.geom {
        NodeGeom::Point { radius, .. } => {
            let r = radius.max(tol);
            (wx - world_tf.x).hypot(wy - world_tf.y) <= r * 1.4
        }
        NodeGeom::Circle { radius, .. } | NodeGeom::Sphere { radius } => {
            let r = radius * world_tf.scale_x.abs().max(world_tf.scale_y.abs());
            (wx - world_tf.x).hypot(wy - world_tf.y) <= r + tol
        }
        NodeGeom::Rect { width, height, .. } => {
            let (hw, hh) = (
                width.abs() * 0.5 + tol * 0.35,
                height.abs() * 0.5 + tol * 0.35,
            );
            let corners = [
                transform_local_point(world_tf, -hw, -hh),
                transform_local_point(world_tf, hw, -hh),
                transform_local_point(world_tf, hw, hh),
                transform_local_point(world_tf, -hw, hh),
            ];
            point_in_polygon(wx, wy, &corners)
        }
        NodeGeom::Box3D { size } => {
            let hx = size[0].abs() * 0.5;
            let hy = size[1].abs() * 0.5;
            (wx - world_tf.x).abs() <= hx + tol && (wy - world_tf.y).abs() <= hy + tol
        }
        NodeGeom::Polygon { points, .. } => {
            let world_pts: Vec<[f64; 2]> = points
                .iter()
                .map(|p| transform_local_point(world_tf, p[0], p[1]))
                .collect();
            point_in_polygon(wx, wy, &world_pts)
        }
        NodeGeom::Arc { radius, .. } => {
            let r = radius * world_tf.scale_x.abs().max(world_tf.scale_y.abs());
            (wx - world_tf.x).hypot(wy - world_tf.y) <= r + tol
        }
        NodeGeom::Segment { p1, p2, .. } => near_segment([p1[0], p1[1]], [p2[0], p2[1]]),
        NodeGeom::Line { p1, p2, .. } => {
            let a = transform_local_point(world_tf, p1[0], p1[1]);
            let b = transform_local_point(world_tf, p2[0], p2[1]);
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            len > 1e-12 && ((wx - a[0]) * dy - (wy - a[1]) * dx).abs() / len <= tol
        }
        NodeGeom::Ray {
            origin, through, ..
        } => {
            let a = transform_local_point(world_tf, origin[0], origin[1]);
            let b = transform_local_point(world_tf, through[0], through[1]);
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len2 = dx * dx + dy * dy;
            if len2 <= 1e-12 {
                (wx - a[0]).hypot(wy - a[1]) <= tol
            } else {
                let t = (((wx - a[0]) * dx + (wy - a[1]) * dy) / len2).max(0.0);
                (wx - (a[0] + dx * t)).hypot(wy - (a[1] + dy * t)) <= tol
            }
        }
        NodeGeom::Polyline { points, .. } => points
            .windows(2)
            .any(|pair| near_segment([pair[0][0], pair[0][1]], [pair[1][0], pair[1][1]])),
        NodeGeom::Group { .. }
        | NodeGeom::Plane { .. }
        | NodeGeom::Cylinder { .. }
        | NodeGeom::Cone { .. }
        | NodeGeom::Surface { .. }
        | NodeGeom::Mesh { .. }
        | NodeGeom::Angle { .. }
        | NodeGeom::Field { .. }
        | NodeGeom::BodyProjection { .. }
        | NodeGeom::GraphProjection { .. }
        | NodeGeom::FieldProjection { .. }
        | NodeGeom::ParticleProjection { .. } => false,
        NodeGeom::Text { .. } | NodeGeom::TexGroup { .. } => {
            (wx - world_tf.x).hypot(wy - world_tf.y) <= tol * 2.5
        }
    }
}

/// 递归命中测试：深层自带 `drag` 的子节点优先命中，否则冒泡归属给外层带 `drag` 的 `Group`。
fn hit_test_d2_nodes_recursive(
    nodes: &[SceneNode],
    parent_tf: Transform2D,
    parent_op: f64,
    inherited_drag_id: Option<&str>,
    wx: f64,
    wy: f64,
    tol: f64,
) -> Option<String> {
    for node in nodes.iter().rev() {
        let op = parent_op * node.opacity;
        if op <= 0.05 {
            continue;
        }
        let world_tf = parent_tf.compose(&node.transform);
        let active_drag_id = if node.drag.is_some() {
            Some(node.id.as_str())
        } else {
            inherited_drag_id
        };
        if let NodeGeom::Group { children } = &node.geom {
            if let Some(hit_id) =
                hit_test_d2_nodes_recursive(children, world_tf, op, active_drag_id, wx, wy, tol)
            {
                return Some(hit_id);
            }
        } else if let Some(drag_id) = active_drag_id
            && hit_test_d2_geom(node, world_tf, wx, wy, tol)
        {
            return Some(drag_id.to_owned());
        }
    }
    None
}

fn clamp_label_screen_pos(
    body: CanvasRect,
    sx: f32,
    sy: f32,
    text: &str,
    font_size: f32,
) -> (f32, f32) {
    let char_units: f32 = text
        .chars()
        .map(|c| if c.is_ascii() { 0.58 } else { 1.0 })
        .sum();
    let half_w = (char_units * font_size * 0.5).max(8.0);
    let min_x = body.x as f32 + half_w + 10.0;
    let max_x = (body.x + body.width) as f32 - half_w - 10.0;
    let cx = if min_x <= max_x {
        sx.clamp(min_x, max_x)
    } else {
        (body.x + body.width * 0.5) as f32
    };
    let pad_y = (font_size * 0.65).max(8.0) + 4.0;
    let min_y = body.y as f32 + pad_y;
    let max_y = (body.y + body.height) as f32 - pad_y;
    let cy = if min_y <= max_y {
        sy.clamp(min_y, max_y)
    } else {
        (body.y + body.height * 0.5) as f32
    };
    (cx, cy)
}

/// 2D 前景动/静分层过滤器（拖拽时将未变化图元冻结在静态前景层，动态层仅重绘变化图元与紧凑 `CALayer` 脏区）。
#[derive(Clone, Copy, Debug, Default)]
pub(super) enum D2LayerFilter<'a> {
    #[default]
    All,
    StaticOnly(&'a [bool]),
    DynamicOnly(&'a [bool]),
}

/// 统一渲染通道目标：实时屏幕走零拷贝硬件表面，离屏 Inspect / PNG 导出走确定性 RGBA 合成。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RenderBackendTarget {
    #[default]
    LiveSurface,
    OffscreenRgba,
}

/// 统一 2D/3D `SceneTree` 视图渲染上下文（贯通 `ViewBounds`、3D 轨道角、统一交互相机与渲染通道目标）。
#[derive(Clone, Copy)]
pub(super) struct D2RenderView<'a> {
    pub view_id: &'a str,
    pub tree: &'a SceneTree,
    pub bounds: [f64; 4],
    pub view_bounds: &'a tutorlang::ViewBounds,
    pub orbit_angles: [f64; 2],
    pub camera: &'a crate::reader_state::ViewCameraState,
    pub axes: bool,
    pub grid: tutorlang::GridKind,
    pub x_step_pi: bool,
    pub draw_2d_axes: bool,
    pub layer_filter: D2LayerFilter<'a>,
    pub show_box: bool,
    pub show_xy_plane: bool,
    pub bg: Option<tutorlang::SceneColor>,
    pub is_classroom: bool,
    pub sims: Option<&'a crate::sim_engine::SimWorld>,
    pub target: RenderBackendTarget,
}

/// 根据 `ViewBounds` 与场景树 2D 包围盒计算 2D 视口范围（未指定 `x`/`y` 轴时自动 fit + 15% 留白）。
pub(super) fn resolve_2d_bounds(
    tree: &SceneTree,
    fallback: [f64; 4],
    vb: &tutorlang::ViewBounds,
) -> [f64; 4] {
    if vb.x.is_some() && vb.y.is_some() {
        let x = vb.x.unwrap();
        let y = vb.y.unwrap();
        return [
            x[0].min(x[1]),
            x[0].max(x[1]),
            y[0].min(y[1]),
            y[0].max(y[1]),
        ];
    }
    let aabb = crate::scene_3d::mesh_builder::compute_scene_tree_aabb(tree);
    let fit = |explicit: Option<[f64; 2]>, idx: usize, fb0: f64, fb1: f64| -> [f64; 2] {
        if let Some([a, b]) = explicit {
            let lo = a.min(b);
            let hi = a.max(b);
            return if (hi - lo).abs() < 1e-6 {
                [lo - 1.0, hi + 1.0]
            } else {
                [lo, hi]
            };
        }
        if let Some((mn, mx)) = aabb {
            let span = (mx[idx] - mn[idx]).max(2.0);
            let pad = span * 0.15;
            [mn[idx] - pad, mx[idx] + pad]
        } else {
            [fb0, fb1]
        }
    };
    let bx = fit(vb.x, 0, fallback[0], fallback[1]);
    let by = fit(vb.y, 1, fallback[2], fallback[3]);
    [bx[0], bx[1], by[0], by[1]]
}

/// 2D 虚线/点线样式：`Dashed = [9, 5]`，`Dotted = [0.1, 6]` + `LineCap::Round` 绘真圆点。
fn apply_line_style(p: Painter, line_style: tutorlang::LineStyleKind) -> Painter {
    match line_style {
        tutorlang::LineStyleKind::Dashed => p.line_dash(&[px(9.0), px(5.0)]),
        tutorlang::LineStyleKind::Dotted => {
            p.line_cap(LineCap::Round).line_dash(&[px(0.1), px(6.0)])
        }
        tutorlang::LineStyleKind::Solid => p,
    }
}

/// 通过 `scene_lowering::visit_scene_primitives` 消费 6 种原子原语注册 2D 标签障碍集，
/// 彻底解耦 `NodeGeom`：今后新增任意图元只需在 `scene_lowering.rs` 写 1 处降维，避让自动生效。
fn register_d2_label_obstacles(
    labels: &mut GeometryLabels,
    nodes: &[tutorlang::SceneNode],
    vp: MathViewport,
    default_stroke: SceneColor,
) {
    use crate::scene_lowering::{
        AnnotationKind, ClipRegion, LowerCtx, RenderPrim, visit_scene_primitives,
    };
    let (x_min, y_max) = vp.to_world(vp.body.x, vp.body.y);
    let (x_max, y_min) = vp.to_world(vp.body.x + vp.body.width, vp.body.y + vp.body.height);
    let ctx = LowerCtx {
        clip: ClipRegion::Rect2D {
            x_min,
            x_max,
            y_min,
            y_max,
        },
        default_stroke,
        hovered_id: None,
        active_id: None,
        arc_steps: 12,
        emit_labels: false,
        spotlight: None,
    };
    let unit = vp.style_scale().max(1e-4);
    visit_scene_primitives(nodes, ctx, &mut |prim| match prim {
        RenderPrim::Point { pos, radius, .. } => {
            // 渲染半径 sr 为屏幕像素，须除以 style_scale() 转到 GeometryLabels 的逻辑坐标系，
            // 再加 4.0 逻辑余量，避免大粒子标签（如 q+）紧贴或压入圆点边缘。
            let sr_screen = (radius * 30.0).clamp(3.8, 9.5);
            labels.add_point(vp.to_screen(pos[0], pos[1]), sr_screen / unit + 4.0);
        }
        RenderPrim::Circle {
            center,
            radius,
            fill,
            stroke_width,
            ..
        } => {
            let (sx, sy) = vp.to_screen(center[0], center[1]);
            let (rx, _) = vp.to_screen(center[0] + radius, center[1]);
            let r_screen = f64::from((rx - sx).abs()).max(4.0);
            let filled = fill.is_some_and(|f| f.a > 0.05);
            if r_screen <= 12.0 {
                labels.add_point((sx, sy), r_screen / unit + 3.0);
            } else {
                // 空心大圆（如回旋圆）只把圆环描边登记为 24 边形障碍，不封死圆内空间
                let ring: Vec<(f32, f32)> = (0..24)
                    .map(|i| {
                        let a = (i as f64 / 24.0) * std::f64::consts::TAU;
                        (
                            sx + (r_screen * a.cos()) as f32,
                            sy + (r_screen * a.sin()) as f32,
                        )
                    })
                    .collect();
                labels.add_polygon(ring, stroke_width / unit + 3.0, filled);
            }
        }
        RenderPrim::Polyline {
            pts,
            closed,
            fill,
            stroke,
            width,
            opacity,
            ..
        } => {
            // 视觉语义分层：
            // 1. 无描边的半透明背景填充瓦片（如 v.inequality 的 Marching Squares 子网格）；
            // 2. 低不透明度参考背景线（opacity < 0.55，如磁感线、辅助等值线）——
            // 前景标签自带白边光晕，不应为了弱背景线产生 180° 翻跳。
            if opacity < 0.55 {
                return;
            }
            if closed && stroke.is_none() && (opacity < 0.75 || fill.is_none_or(|f| f.a < 0.75)) {
                return;
            }
            let screen: Vec<(f32, f32)> = pts
                .iter()
                .filter(|p| p[0].is_finite() && p[1].is_finite())
                .map(|p| vp.to_screen(p[0], p[1]))
                .collect();
            let logical_width = width / unit + 3.0;
            if closed && screen.len() >= 3 {
                labels.add_polygon(screen, logical_width, fill.is_some_and(|f| f.a > 0.05));
            } else if screen.len() >= 2 {
                // 长折线按步长抽稀为 ≤24 段粗障碍弦，避免 80～200 段折线拖慢标签碰撞检测
                let step = (screen.len() / 24).max(1);
                let mut prev = screen[0];
                let mut idx = step;
                while idx < screen.len() {
                    let cur = screen[idx];
                    labels.add_line(prev, cur, logical_width);
                    prev = cur;
                    idx += step;
                }
                if let Some(&last) = screen.last()
                    && (last.0 != prev.0 || last.1 != prev.1)
                {
                    labels.add_line(prev, last, logical_width);
                }
            }
        }
        RenderPrim::Annotation {
            kind: AnnotationKind::Angle { v, .. },
            ..
        } => {
            labels.add_point(vp.to_screen(v[0], v[1]), 18.0 / unit);
        }
        RenderPrim::Annotation { .. }
        | RenderPrim::Solid3D { .. }
        | RenderPrim::RasterField { .. }
        | RenderPrim::Label { .. } => {}
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_d2_scene_tree(
    mut p: Painter,
    view: D2RenderView<'_>,
    body: CanvasRect,
    axis_opts: Option<&CanvasCardAxisOptions>,
    tex_engine: &mut TutorTex,
    is_light: bool,
    interaction: D2InteractionOverlay<'_>,
    attention: Option<(&str, &TimelineEvaluation)>,
) -> Painter {
    let tree = view.tree;
    let eff_light = view
        .bg
        .map(crate::color::scene_color_is_light)
        .unwrap_or(is_light);
    if view.view_bounds.is_3d || crate::scene_3d::mesh_builder::scene_tree_has_3d(tree) {
        return crate::scene_3d::draw_scene_tree_3d(
            p,
            view.view_id,
            tree,
            body,
            view.view_bounds,
            view.orbit_angles,
            view.camera,
            view.axes,
            view.show_box,
            view.show_xy_plane,
            view.bg,
            axis_opts,
            eff_light,
            view.is_classroom,
            interaction.hovered_id,
            interaction.active_id,
            view.sims,
            view.target,
        );
    }
    let resolved_bounds =
        view.camera
            .apply_2d_bounds(resolve_2d_bounds(tree, view.bounds, view.view_bounds));
    let vp = MathViewport::from_body_for_view(body, resolved_bounds, tree, view.view_bounds);
    let stroke_mul: f32 = if view.is_classroom { 1.35 } else { 1.0 };
    let jump_tol = (body.height as f32 * 0.85).max(120.0);
    if view.draw_2d_axes {
        p = draw_board_2d_axes(
            p,
            vp,
            view.axes,
            view.grid,
            view.x_step_pi,
            axis_opts,
            eff_light,
        );
    }
    let default_stroke = if eff_light {
        SceneColor::rgba(0.15, 0.2, 0.28, 1.0)
    } else {
        SceneColor::rgba(0.85, 0.9, 0.96, 1.0)
    };
    // 物理模拟背景场（sim_fluid / sim_wave 热力图）在所有几何体（障碍物/波源）之下渲染
    if !matches!(view.layer_filter, D2LayerFilter::StaticOnly(_))
        && let Some(sims) = view.sims
    {
        p = sims.render_backdrop_fields(p, view.view_id, tree, vp, view.target);
    }
    // 动点轨迹留痕（v.point(..., trail=True)）：渲染渐隐平滑尾迹，零入侵 D2 状态
    if !matches!(view.layer_filter, D2LayerFilter::StaticOnly(_)) {
        let trail_vid = attention.map(|(vid, _)| vid).unwrap_or("view");
        p = draw_d2_point_trails(p, &tree.nodes, vp, trail_vid, default_stroke, stroke_mul);
    }
    let mut labels = GeometryLabels::new(vp, view.axes, axis_opts);
    register_d2_label_obstacles(&mut labels, &tree.nodes, vp, default_stroke);

    // 交互优先铁律：学生拖拽期间自动退隐瞬态旁白注意力引导
    let active_attention = if interaction.active_id.is_none() {
        attention
    } else {
        None
    };
    let spotlight_ctx = active_attention.and_then(|(vid, ev)| {
        ev.active_spotlights.get(vid).map(|sp| {
            let dim_mul = (1.0 - 0.78 * sp.strength).clamp(0.20, 1.0);
            (&sp.target_nodes, dim_mul)
        })
    });

    let (x_min, y_max) = vp.to_world(vp.body.x, vp.body.y);
    let (x_max, y_min) = vp.to_world(vp.body.x + vp.body.width, vp.body.y + vp.body.height);
    let lower_ctx = crate::scene_lowering::LowerCtx {
        clip: crate::scene_lowering::ClipRegion::Rect2D {
            x_min,
            x_max,
            y_min,
            y_max,
        },
        default_stroke,
        hovered_id: interaction.hovered_id,
        active_id: interaction.active_id,
        arc_steps: 24,
        emit_labels: true,
        spotlight: spotlight_ctx,
    };
    let mut pending_labels: Vec<(&str, [f64; 2], Option<[f64; 3]>, bool, Hsla, f32)> = Vec::new();
    let mut explicit_points: Vec<(f32, f32)> = Vec::new();
    let mut p_slot = Some(p);

    let filtered_nodes: Vec<SceneNode>;
    let active_nodes: &[SceneNode] = match view.layer_filter {
        D2LayerFilter::All => &tree.nodes,
        D2LayerFilter::StaticOnly(mask) => {
            filtered_nodes = tree
                .nodes
                .iter()
                .enumerate()
                .filter(|(i, _)| !mask.get(*i).copied().unwrap_or(true))
                .map(|(_, n)| n.clone())
                .collect();
            &filtered_nodes
        }
        D2LayerFilter::DynamicOnly(mask) => {
            filtered_nodes = tree
                .nodes
                .iter()
                .enumerate()
                .filter(|(i, _)| mask.get(*i).copied().unwrap_or(true))
                .map(|(_, n)| n.clone())
                .collect();
            &filtered_nodes
        }
    };

    crate::scene_lowering::visit_scene_primitives(active_nodes, lower_ctx, &mut |prim| {
        use crate::scene_lowering::{AnnotationKind, RenderPrim, Solid3DKind};
        let mut p = p_slot.take().unwrap();
        match prim {
            RenderPrim::RasterField {
                bounds,
                width,
                height,
                rgba,
                opacity: op,
            } => {
                if op > 0.005 && width > 0 && height > 0 {
                    let (sx0, sy0) = vp.to_screen(bounds[0], bounds[3]);
                    let (sx1, sy1) = vp.to_screen(bounds[1], bounds[2]);
                    let left = sx0.min(sx1);
                    let top = sy0.min(sy1);
                    let rw = (sx1 - sx0).abs();
                    let rh = (sy1 - sy0).abs();
                    if rw > 1.0 && rh > 1.0 {
                        let dest = Bounds {
                            origin: point(px(left), px(top)),
                            size: size(px(rw), px(rh)),
                        };
                        // `nsh` 的 `draw_rgba` 使用 `CGImageAlphaInfo::PremultipliedLast`，
                        // 必须对半透明像素做预乘 Alpha，避免浅底色上 RGB 过曝发青/发黄。
                        let mut premul = Vec::with_capacity(rgba.len());
                        for px_chunk in rgba.chunks_exact(4) {
                            let a_f = (px_chunk[3] as f64 * op).clamp(0.0, 255.0);
                            let a_u8 = a_f.round() as u8;
                            let scale = a_f / 255.0;
                            premul
                                .push((px_chunk[0] as f64 * scale).round().clamp(0.0, 255.0) as u8);
                            premul
                                .push((px_chunk[1] as f64 * scale).round().clamp(0.0, 255.0) as u8);
                            premul
                                .push((px_chunk[2] as f64 * scale).round().clamp(0.0, 255.0) as u8);
                            premul.push(a_u8);
                        }
                        let pixels: std::sync::Arc<[u8]> = std::sync::Arc::from(premul);
                        p = p.draw_rgba(width, height, pixels, dest);
                    }
                }
            }
            RenderPrim::Point {
                pos,
                radius,
                style,
                fill,
                stroke,
                opacity: op,
                drag_vis,
            } => {
                let (sx, sy) = vp.to_screen(pos[0], pos[1]);
                if op > 0.05 {
                    explicit_points.push((sx, sy));
                }
                let sr = (radius * 30.0 * f64::from(stroke_mul)).clamp(3.8, 9.5) as f32;
                p = p.save();
                if let Some((mul, alpha)) = drag_vis.point_halo() {
                    let halo_r = (sr * mul as f32).max(8.5);
                    p = p
                        .begin_path()
                        .arc(sx, sy, halo_r, 0.0, TAU)
                        .fill_color(scene_color_to_hsla(fill, op * alpha))
                        .fill();
                }
                match style {
                    tutorlang::PointStyleKind::Cross => {
                        let d = sr * 0.9;
                        p = p
                            .stroke_color(scene_color_to_hsla(fill, op))
                            .line_width(2.0)
                            .line_cap(LineCap::Round)
                            .begin_path()
                            .move_to(sx - d, sy - d)
                            .line_to(sx + d, sy + d)
                            .move_to(sx + d, sy - d)
                            .line_to(sx - d, sy + d)
                            .stroke();
                    }
                    tutorlang::PointStyleKind::Open => {
                        p = p
                            .begin_path()
                            .arc(sx, sy, sr, 0.0, TAU)
                            .fill_color(if is_light {
                                white()
                            } else {
                                rgba_hex(0x0f172a, 1.0)
                            })
                            .fill()
                            .stroke_color(scene_color_to_hsla(fill, op))
                            .line_width(2.2)
                            .stroke();
                    }
                    tutorlang::PointStyleKind::Point => {
                        p = p.begin_path().arc(sx, sy, sr, 0.0, TAU);
                        p = p.fill_color(scene_color_to_hsla(fill, op)).fill();
                        if let Some(stroke) = stroke {
                            p = p
                                .stroke_color(scene_color_to_hsla(stroke, op))
                                .line_width(2.0)
                                .stroke();
                        }
                    }
                }
                p = p.restore();
            }
            RenderPrim::Circle {
                center,
                radius,
                fill,
                stroke,
                stroke_width,
                line_style,
                opacity: op,
                drag_vis,
                ..
            } => {
                let (sx, sy) = vp.to_screen(center[0], center[1]);
                let sr = (radius * vp.scale).max(2.0) as f32;
                let lw = (stroke_width as f32) * stroke_mul;
                let stroke_c = stroke.unwrap_or(default_stroke);
                p = p
                    .save()
                    .line_cap(LineCap::Round)
                    .begin_path()
                    .arc(sx, sy, sr, 0.0, TAU);
                p = stroke_drag_halo(p, drag_vis, stroke_c, lw, op);
                if let Some(fill) = fill {
                    p = p.fill_color(scene_color_to_hsla(fill, op)).fill();
                }
                p = apply_line_style(p, line_style);
                p = p
                    .stroke_color(scene_color_to_hsla(stroke_c, op * 0.90))
                    .line_width(lw)
                    .stroke()
                    .restore();
            }
            RenderPrim::Polyline {
                pts,
                closed,
                fill,
                stroke,
                width,
                line_style,
                arrow_end,
                ticks,
                chevrons,
                smooth_2d,
                break_asymptotes,
                fade,
                opacity: op,
                drag_vis,
            } => {
                if pts.len() < 2 {
                    p_slot = Some(p);
                    return;
                }
                let lw = (width as f32) * stroke_mul;
                if arrow_end && !closed && pts.len() == 2 {
                    let (ax, ay) = vp.to_screen(pts[0][0], pts[0][1]);
                    let (bx, by) = vp.to_screen(pts[1][0], pts[1][1]);
                    let stroke_c = stroke.unwrap_or(default_stroke);
                    let hsla = scene_color_to_hsla(stroke_c, op * 0.90);
                    let len = (bx - ax).hypot(by - ay);
                    // 短向量按自身长度等比缩放箭头（上限 0.65*len），彻底避免箭头底边越过起点形成“反向喇叭”
                    let head_len = (lw * 3.8).clamp(8.5, 15.0).min(len * 0.65);
                    let (end_x, end_y) = if len > 1e-3 {
                        let trim = head_len * 0.72;
                        let ux = (bx - ax) / len;
                        let uy = (by - ay) / len;
                        (bx - ux * trim, by - uy * trim)
                    } else {
                        (bx, by)
                    };
                    p = p.save().line_cap(LineCap::Butt);
                    if drag_vis.stroke_halo().is_some() {
                        p = p.begin_path().move_to(ax, ay).line_to(end_x, end_y);
                        p = stroke_drag_halo(p, drag_vis, stroke_c, lw, op);
                    }
                    p = apply_line_style(p.stroke_color(hsla).line_width(lw), line_style);
                    if len > head_len * 0.8 {
                        p = p
                            .begin_path()
                            .move_to(ax, ay)
                            .line_to(end_x, end_y)
                            .stroke();
                    }
                    if len > 2.5 {
                        p = draw_arrowhead(p, ax, ay, bx, by, hsla, head_len);
                    }
                    p = p.restore();
                } else if break_asymptotes {
                    let screen_pts: Vec<Option<(f32, f32)>> = pts
                        .iter()
                        .map(|pt| {
                            (pt[0].is_finite() && pt[1].is_finite())
                                .then(|| vp.to_screen(pt[0], pt[1]))
                        })
                        .collect();
                    let asym_jump = (body.height as f32 * 0.48).max(90.0);
                    let mid_y = (body.y + body.height * 0.5) as f32;
                    let mut segments: Vec<Vec<(f32, f32)>> = Vec::new();
                    let mut cur: Vec<(f32, f32)> = Vec::new();
                    for spt in screen_pts {
                        let Some((sx, sy)) = spt else {
                            if cur.len() >= 2 {
                                segments.push(std::mem::take(&mut cur));
                            } else {
                                cur.clear();
                            }
                            continue;
                        };
                        if let Some(&(px_p, py_p)) = cur.last() {
                            let dy = (sy - py_p).abs();
                            let dx = (sx - px_p).abs();
                            let flipped = (py_p - mid_y) * (sy - mid_y) < 0.0
                                && dy > asym_jump
                                && dx < dy * 0.25;
                            if dy > jump_tol || flipped {
                                if cur.len() >= 2 {
                                    segments.push(std::mem::take(&mut cur));
                                } else {
                                    cur.clear();
                                }
                            }
                        }
                        cur.push((sx, sy));
                    }
                    if cur.len() >= 2 {
                        segments.push(cur);
                    }
                    let stroke_c = stroke.unwrap_or(default_stroke);
                    if fade != tutorlang::PolylineFadeKind::None && !closed {
                        // 彗星拖尾逐段渐变透明：单图元平滑渐隐，避免多段硬拼的阶梯感
                        p = p.save().line_cap(LineCap::Round).line_join(LineJoin::Round);
                        p = apply_line_style(p.line_width(lw), line_style);
                        for seg in &segments {
                            let seg_n = seg.len().saturating_sub(1);
                            if seg_n == 0 {
                                continue;
                            }
                            for i in 0..seg_n {
                                let u = (i as f64 + 0.5) / seg_n as f64;
                                let fade_mul = match fade {
                                    tutorlang::PolylineFadeKind::Tail => 0.04 + 0.96 * u * u,
                                    tutorlang::PolylineFadeKind::Head => {
                                        let r = 1.0 - u;
                                        0.04 + 0.96 * r * r
                                    }
                                    tutorlang::PolylineFadeKind::Both => {
                                        (std::f64::consts::PI * u).sin().max(0.06)
                                    }
                                    tutorlang::PolylineFadeKind::None => 1.0,
                                };
                                p = p
                                    .stroke_color(scene_color_to_hsla(
                                        stroke_c,
                                        op * 0.90 * fade_mul,
                                    ))
                                    .begin_path()
                                    .move_to(seg[i].0, seg[i].1)
                                    .line_to(seg[i + 1].0, seg[i + 1].1)
                                    .stroke();
                            }
                        }
                        p = p.restore();
                    } else {
                        let smooth_curve = smooth_2d && pts.len() >= 12;
                        p = p
                            .save()
                            .line_cap(LineCap::Round)
                            .line_join(LineJoin::Round)
                            .begin_path();
                        for seg in &segments {
                            p = p.move_to(seg[0].0, seg[0].1);
                            if !smooth_curve || seg.len() < 4 {
                                for &(sx, sy) in &seg[1..] {
                                    p = p.line_to(sx, sy);
                                }
                                continue;
                            }
                            for i in 0..seg.len() - 1 {
                                let p0 = seg[i.saturating_sub(1)];
                                let p1 = seg[i];
                                let p2 = seg[i + 1];
                                let p3 = seg[(i + 2).min(seg.len() - 1)];
                                let v1 = (p1.0 - p0.0, p1.1 - p0.1);
                                let v2 = (p2.0 - p1.0, p2.1 - p1.1);
                                let l1 = v1.0.hypot(v1.1);
                                let l2 = v2.0.hypot(v2.1);
                                let high_curv = l1 > 1.0
                                    && l2 > 4.0
                                    && ((v1.0 * v2.0 + v1.1 * v2.1) / (l1 * l2)) < 0.985;
                                if high_curv {
                                    for step in 1..=3 {
                                        let t = step as f32 / 3.0;
                                        let t2 = t * t;
                                        let t3 = t2 * t;
                                        let cx = 0.5
                                            * ((2.0 * p1.0)
                                                + (-p0.0 + p2.0) * t
                                                + (2.0 * p0.0 - 5.0 * p1.0 + 4.0 * p2.0 - p3.0)
                                                    * t2
                                                + (-p0.0 + 3.0 * p1.0 - 3.0 * p2.0 + p3.0) * t3);
                                        let cy = 0.5
                                            * ((2.0 * p1.1)
                                                + (-p0.1 + p2.1) * t
                                                + (2.0 * p0.1 - 5.0 * p1.1 + 4.0 * p2.1 - p3.1)
                                                    * t2
                                                + (-p0.1 + 3.0 * p1.1 - 3.0 * p2.1 + p3.1) * t3);
                                        p = p.line_to(cx, cy);
                                    }
                                } else {
                                    p = p.line_to(p2.0, p2.1);
                                }
                            }
                        }
                        p = stroke_drag_halo(p, drag_vis, stroke_c, lw, op);
                        p = apply_line_style(p, line_style);
                        p = p
                            .stroke_color(scene_color_to_hsla(stroke_c, op * 0.90))
                            .line_width(lw)
                            .stroke()
                            .restore();
                    }
                } else {
                    let screen_pts: Vec<(f32, f32)> =
                        pts.iter().map(|pt| vp.to_screen(pt[0], pt[1])).collect();
                    p = p
                        .save()
                        .line_cap(LineCap::Round)
                        .begin_path()
                        .move_to(screen_pts[0].0, screen_pts[0].1);
                    for &(sx, sy) in &screen_pts[1..] {
                        p = p.line_to(sx, sy);
                    }
                    if closed {
                        p = p.close_path();
                    }
                    let halo_col = stroke.or(fill).unwrap_or(default_stroke);
                    p = stroke_drag_halo(p, drag_vis, halo_col, lw, op);
                    if let Some(fill) = fill {
                        p = p.fill_color(scene_color_to_hsla(fill, op)).fill();
                    }
                    if let Some(stroke_c) = stroke {
                        p = apply_line_style(p, line_style);
                        p = p
                            .stroke_color(scene_color_to_hsla(stroke_c, op * 0.90))
                            .line_width(lw)
                            .stroke();
                    }
                    // K12 证明符号（屏幕像素恒定尺寸）：等长短杠 `/`, `//`, `///` 与平行箭头 `>`, `>>`
                    if (ticks > 0 || chevrons > 0) && screen_pts.len() == 2 {
                        let (ax, ay) = screen_pts[0];
                        let (bx, by) = screen_pts[1];
                        let dx = bx - ax;
                        let dy = by - ay;
                        let slen = dx.hypot(dy);
                        if slen > 14.0 {
                            let ux = dx / slen;
                            let uy = dy / slen;
                            let nx = -uy;
                            let ny = ux;
                            let mx = (ax + bx) * 0.5;
                            let my = (ay + by) * 0.5;
                            let mark_col =
                                scene_color_to_hsla(stroke.or(fill).unwrap_or(default_stroke), op);
                            p = p
                                .line_dash(&[])
                                .stroke_color(mark_col)
                                .line_width((1.7 * stroke_mul).max(1.5));
                            if ticks > 0 {
                                let count = ticks.min(3) as i32;
                                let gap = 4.5 * stroke_mul;
                                let half_h = 5.5 * stroke_mul;
                                for i in 0..count {
                                    let shift = (i as f32 - (count - 1) as f32 * 0.5) * gap;
                                    let cx = mx + ux * shift;
                                    let cy = my + uy * shift;
                                    p = p
                                        .begin_path()
                                        .move_to(cx - nx * half_h, cy - ny * half_h)
                                        .line_to(cx + nx * half_h, cy + ny * half_h)
                                        .stroke();
                                }
                            }
                            if chevrons > 0 {
                                let count = chevrons.min(3) as i32;
                                let gap = 5.5 * stroke_mul;
                                let wing = 5.5 * stroke_mul;
                                for i in 0..count {
                                    let shift = (i as f32 - (count - 1) as f32 * 0.5) * gap;
                                    let tip_x = mx + ux * (shift + wing * 0.5);
                                    let tip_y = my + uy * (shift + wing * 0.5);
                                    let back_x = tip_x - ux * wing;
                                    let back_y = tip_y - uy * wing;
                                    p = p
                                        .begin_path()
                                        .move_to(
                                            back_x + nx * wing * 0.72,
                                            back_y + ny * wing * 0.72,
                                        )
                                        .line_to(tip_x, tip_y)
                                        .line_to(
                                            back_x - nx * wing * 0.72,
                                            back_y - ny * wing * 0.72,
                                        )
                                        .stroke();
                                }
                            }
                        }
                    }
                    p = p.restore();
                }
            }
            RenderPrim::Annotation {
                kind,
                pos,
                color,
                opacity: op,
            } => match kind {
                AnnotationKind::Text { content, font_size } => {
                    let eff_font = crate::fonts::responsive_board_font_pt(font_size, body.width);
                    let (raw_x, raw_y) = vp.to_screen(pos[0], pos[1]);
                    let (sx, sy) =
                        clamp_label_screen_pos(body, raw_x, raw_y, content, eff_font as f32);
                    let halo_bg = if is_light {
                        white()
                    } else {
                        rgba_hex(0x0f172a, 1.0)
                    };
                    let font_str = format!(
                        "600 {}px {}",
                        eff_font.round() as i32,
                        crate::fonts::BOARD_AXIS_FONT
                    );
                    p = p
                        .save()
                        .font(&font_str)
                        .text_align(CanvasTextAlign::Center)
                        .text_baseline(CanvasTextBaseline::Middle)
                        .line_join(LineJoin::Round)
                        .line_width(3.6)
                        .stroke_color(halo_bg)
                        .stroke_text(content, sx, sy)
                        .fill_color(scene_color_to_hsla(color, op))
                        .fill_text(content, sx, sy)
                        .restore();
                }
                AnnotationKind::Tex {
                    tex,
                    font_size,
                    draggable,
                } => {
                    let eff_font = crate::fonts::responsive_board_font_pt(font_size, body.width);
                    let (sx, sy) = vp.to_screen(pos[0], pos[1]);
                    if draggable {
                        let pill_w = (tex.chars().count().max(2) as f32 * (eff_font as f32) * 0.55)
                            .clamp(32.0, 220.0);
                        let pill_h = (eff_font as f32 * 1.65).max(28.0);
                        let pill_bounds = Bounds {
                            origin: point(px(sx - pill_w * 0.5), px(sy - pill_h * 0.5)),
                            size: size(px(pill_w), px(pill_h)),
                        };
                        let pill_fill = if is_light {
                            rgba_hex(0xe0f2fe, (0.85 * op) as f32)
                        } else {
                            rgba_hex(0x0c4a6e, (0.75 * op) as f32)
                        };
                        p = p
                            .save()
                            .fill_color(pill_fill)
                            .begin_path()
                            .round_rect(pill_bounds, px(8.0))
                            .fill()
                            .stroke_color(rgba_hex(0x38bdf8, (0.9 * op) as f32))
                            .line_width(1.5)
                            .begin_path()
                            .round_rect(pill_bounds, px(8.0))
                            .stroke()
                            .restore();
                    }
                    p = p.save();
                    p = draw_latex_formula_fitted(
                        p,
                        tex_engine,
                        tex,
                        sx,
                        sy,
                        eff_font as f32,
                        scene_color_to_hsla(color, op),
                        is_light,
                        body,
                    );
                    p = p.restore();
                }
                AnnotationKind::Angle {
                    a,
                    v,
                    b,
                    marks,
                    right_angle,
                    reflex,
                } => {
                    let (vx, vy) = vp.to_screen(v[0], v[1]);
                    let a1 = (a[1] - v[1]).atan2(a[0] - v[0]);
                    let a2 = (b[1] - v[1]).atan2(b[0] - v[0]);
                    let mut diff = a2 - a1;
                    while diff <= -std::f64::consts::PI {
                        diff += std::f64::consts::TAU;
                    }
                    while diff > std::f64::consts::PI {
                        diff -= std::f64::consts::TAU;
                    }
                    if reflex && diff.abs() > 1e-6 {
                        diff = if diff > 0.0 {
                            diff - std::f64::consts::TAU
                        } else {
                            diff + std::f64::consts::TAU
                        };
                    }
                    let is_right = right_angle.unwrap_or_else(|| {
                        !reflex && (diff.abs() - std::f64::consts::FRAC_PI_2).abs() < 0.035
                    });
                    let r_px = (22.0 * stroke_mul).clamp(14.0, 32.0);
                    let stroke_col = scene_color_to_hsla(color, op);
                    let fill_col = scene_color_to_hsla(color, op * 0.24);
                    if is_right {
                        // 屏幕像素恒定尺寸的 90° 直角方框 ┐（对齐 3D mesh_builder）
                        let sq = (13.0 * stroke_mul).clamp(10.0, 18.0);
                        let u1 = (a1.cos() as f32, -(a1.sin() as f32));
                        let u2 = (a2.cos() as f32, -(a2.sin() as f32));
                        let p1 = (vx + u1.0 * sq, vy + u1.1 * sq);
                        let p2 = (vx + u2.0 * sq, vy + u2.1 * sq);
                        let pc = (p1.0 + u2.0 * sq, p1.1 + u2.1 * sq);
                        p = p
                            .save()
                            .begin_path()
                            .move_to(vx, vy)
                            .line_to(p1.0, p1.1)
                            .line_to(pc.0, pc.1)
                            .line_to(p2.0, p2.1)
                            .close_path()
                            .fill_color(fill_col)
                            .fill()
                            .begin_path()
                            .move_to(p1.0, p1.1)
                            .line_to(pc.0, pc.1)
                            .line_to(p2.0, p2.1)
                            .stroke_color(stroke_col)
                            .line_width(1.8 * stroke_mul)
                            .stroke()
                            .restore();
                    } else {
                        let arc_count = marks.clamp(1, 3);
                        let segs = if reflex { 36 } else { 20 };
                        // 扇形底色填充
                        p = p.save().begin_path().move_to(vx, vy);
                        for i in 0..=segs {
                            let ang = a1 + diff * (i as f64 / segs as f64);
                            p = p.line_to(
                                vx + r_px * ang.cos() as f32,
                                vy - r_px * ang.sin() as f32,
                            );
                        }
                        p = p.close_path().fill_color(fill_col).fill();
                        // 1~3 道等角弧（像素恒定间距）
                        for m in 0..arc_count {
                            let rm = r_px - (m as f32) * (3.8 * stroke_mul);
                            if rm < 6.0 {
                                break;
                            }
                            let start_x = vx + rm * a1.cos() as f32;
                            let start_y = vy - rm * a1.sin() as f32;
                            p = p.begin_path().move_to(start_x, start_y);
                            for i in 1..=segs {
                                let ang = a1 + diff * (i as f64 / segs as f64);
                                p = p.line_to(
                                    vx + rm * ang.cos() as f32,
                                    vy - rm * ang.sin() as f32,
                                );
                            }
                            p = p
                                .stroke_color(stroke_col)
                                .line_width(1.7 * stroke_mul)
                                .stroke();
                        }
                        p = p.restore();
                    }
                }
            },
            RenderPrim::Solid3D {
                kind,
                transform: xf,
                fill,
                stroke,
                stroke_width,
                opacity: op,
            } => {
                let col = fill.or(stroke).unwrap_or(default_stroke);
                match kind {
                    Solid3DKind::Sphere { radius } => {
                        let (sx, sy) = vp.to_screen(xf.x, xf.y);
                        let sr = (radius * vp.scale).max(2.0) as f32;
                        p = p
                            .save()
                            .begin_path()
                            .arc(sx, sy, sr, 0.0, TAU)
                            .fill_color(scene_color_to_hsla(col, op * 0.36))
                            .fill()
                            .stroke_color(scene_color_to_hsla(col, op))
                            .line_width(2.0)
                            .stroke()
                            .restore();
                    }
                    Solid3DKind::Box3D { size: [w, h, _] } => {
                        let (hx, hy) = (w * 0.5, h * 0.5);
                        let pts = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]].map(|[x, y]| {
                            let [wx, wy] = transform_local_point(xf, x, y);
                            vp.to_screen(wx, wy)
                        });
                        p = p.save().begin_path().move_to(pts[0].0, pts[0].1);
                        for &(sx, sy) in &pts[1..] {
                            p = p.line_to(sx, sy);
                        }
                        p = p
                            .close_path()
                            .fill_color(scene_color_to_hsla(col, op * 0.36))
                            .fill()
                            .stroke_color(scene_color_to_hsla(col, op))
                            .line_width(2.0)
                            .stroke()
                            .restore();
                    }
                    Solid3DKind::Cylinder { base1, radius, .. }
                    | Solid3DKind::Cone {
                        base: base1,
                        radius,
                        ..
                    } => {
                        let (sx, sy) = vp.to_screen(xf.x + base1[0], xf.y + base1[1]);
                        let sr = (radius * vp.scale).max(2.0) as f32;
                        p = p
                            .save()
                            .begin_path()
                            .arc(sx, sy, sr, 0.0, TAU)
                            .fill_color(scene_color_to_hsla(col, op * 0.36))
                            .fill()
                            .stroke_color(scene_color_to_hsla(col, op))
                            .line_width(2.0)
                            .stroke()
                            .restore();
                    }
                    Solid3DKind::Plane { p1, p2, p3 } => {
                        let pts = [p1, p2, p3].map(|pt| {
                            let [x, y] = transform_local_point(xf, pt[0], pt[1]);
                            vp.to_screen(x, y)
                        });
                        p = p
                            .save()
                            .begin_path()
                            .move_to(pts[0].0, pts[0].1)
                            .line_to(pts[1].0, pts[1].1)
                            .line_to(pts[2].0, pts[2].1)
                            .close_path()
                            .fill_color(scene_color_to_hsla(col, op * 0.24))
                            .fill()
                            .stroke_color(scene_color_to_hsla(col, op * 0.65))
                            .line_width(1.5 * stroke_mul)
                            .stroke()
                            .restore();
                    }
                    Solid3DKind::Surface { grid, .. } => {
                        p = p
                            .save()
                            .stroke_color(scene_color_to_hsla(col, op * 0.55))
                            .line_width(1.2 * stroke_mul);
                        for row in grid {
                            if let Some((first, rest)) = row.split_first() {
                                let [x0, y0] = transform_local_point(xf, first[0], first[1]);
                                let (sx0, sy0) = vp.to_screen(x0, y0);
                                p = p.begin_path().move_to(sx0, sy0);
                                for pt in rest {
                                    let [x, y] = transform_local_point(xf, pt[0], pt[1]);
                                    let (sx, sy) = vp.to_screen(x, y);
                                    p = p.line_to(sx, sy);
                                }
                                p = p.stroke();
                            }
                        }
                        p = p.restore();
                    }
                    Solid3DKind::Mesh { vertices, faces } => {
                        p = p
                            .save()
                            .stroke_color(scene_color_to_hsla(col, op * 0.65))
                            .line_width((stroke_width as f32).max(1.0) * stroke_mul);
                        for face in faces {
                            if face.len() < 3 || face.iter().any(|&idx| idx >= vertices.len()) {
                                continue;
                            }
                            let first = transform_local_point(
                                xf,
                                vertices[face[0]][0],
                                vertices[face[0]][1],
                            );
                            let (sx0, sy0) = vp.to_screen(first[0], first[1]);
                            p = p.begin_path().move_to(sx0, sy0);
                            for &idx in &face[1..] {
                                let pt =
                                    transform_local_point(xf, vertices[idx][0], vertices[idx][1]);
                                let (sx, sy) = vp.to_screen(pt[0], pt[1]);
                                p = p.line_to(sx, sy);
                            }
                            p = p.close_path().stroke();
                        }
                        p = p.restore();
                    }
                }
            }
            RenderPrim::Label {
                world,
                dir_world,
                text,
                fill,
                interior_solid,
                opacity: op,
                ..
            } => {
                let col = if interior_solid {
                    let f = fill.unwrap_or(default_stroke);
                    let luma = 0.299 * f.r + 0.587 * f.g + 0.114 * f.b;
                    if luma < 0.55 {
                        rgba_hex(0xffffff, op as f32)
                    } else {
                        rgba_hex(0x0f172a, op as f32)
                    }
                } else if is_light {
                    rgba_hex(0x0f172a, op as f32)
                } else {
                    rgba_hex(0xf8fafc, op as f32)
                };
                pending_labels.push((
                    text,
                    [world[0], world[1]],
                    dir_world,
                    interior_solid,
                    col,
                    op as f32,
                ));
            }
        }
        p_slot = Some(p);
    });
    p = p_slot.unwrap();
    // 物理模拟前景元素（sim_fluid 速度箭头 / sim_particles 粒子、尾迹与器壁闪光）在几何体之上、标签之下渲染
    if !matches!(view.layer_filter, D2LayerFilter::StaticOnly(_))
        && let Some(sims) = view.sims
    {
        p = sims.render_foreground_sims(
            p,
            view.view_id,
            tree,
            vp,
            default_stroke,
            is_light,
            stroke_mul,
        );
    }

    // 2D 多曲线自动角落图例：当存在 >=2 条具名折线/函数曲线时，自动收敛为清爽角落图例，避免中点标签与刻度打架
    let mut legend_entries: Vec<(&str, SceneColor, tutorlang::LineStyleKind)> = Vec::new();
    let mut has_top_tex = false;
    fn collect_2d_legend_and_tex<'a>(
        nodes: &'a [SceneNode],
        default_stroke: SceneColor,
        vp: MathViewport,
        body: CanvasRect,
        entries: &mut Vec<(&'a str, SceneColor, tutorlang::LineStyleKind)>,
        has_top_tex: &mut bool,
    ) {
        for n in nodes {
            if n.opacity <= 0.01 {
                continue;
            }
            match &n.geom {
                NodeGeom::Polyline {
                    points, line_style, ..
                } if points.len() >= 2 => {
                    if let Some(lbl) = n.label.as_deref()
                        && !lbl.trim().is_empty()
                        && !entries.iter().any(|(existing, _, _)| *existing == lbl)
                    {
                        entries.push((lbl, n.stroke.unwrap_or(default_stroke), *line_style));
                    }
                }
                NodeGeom::TexGroup { .. } => {
                    let (_, sy) = vp.to_screen(n.transform.x, n.transform.y);
                    if (sy as f64) < body.y + body.height * 0.34 {
                        *has_top_tex = true;
                    }
                }
                NodeGeom::Group { children } => {
                    collect_2d_legend_and_tex(
                        children,
                        default_stroke,
                        vp,
                        body,
                        entries,
                        has_top_tex,
                    );
                }
                _ => {}
            }
        }
    }
    collect_2d_legend_and_tex(
        active_nodes,
        default_stroke,
        vp,
        body,
        &mut legend_entries,
        &mut has_top_tex,
    );
    let use_corner_legend = legend_entries.len() >= 2;
    let legend_label_set: std::collections::HashSet<&str> = if use_corner_legend {
        legend_entries.iter().map(|(lbl, _, _)| *lbl).collect()
    } else {
        std::collections::HashSet::new()
    };

    // 统一在所有图元顶层绘制标签：非实心内部标签走时间连贯避让（向量法向锁定 + 粘性记忆 + 65ms 平滑）+ 白边光晕
    let view_prefix = tree.nodes.first().map(|n| n.id.as_str()).unwrap_or("view");
    for (lbl_idx, (lbl, [lx, ly], dir_world, is_interior_solid, col, op)) in
        pending_labels.into_iter().enumerate()
    {
        if !is_interior_solid && legend_label_set.contains(lbl) {
            continue;
        }
        let (raw_x, raw_y) = vp.to_screen(lx, ly);
        if is_interior_solid {
            let (sx, sy) = clamp_label_screen_pos(body, raw_x, raw_y, lbl, 14.0);
            let font_str = format!("600 14px {}", crate::fonts::BOARD_AXIS_FONT);
            p = p
                .save()
                .font(&font_str)
                .fill_color(col)
                .text_align(CanvasTextAlign::Center)
                .text_baseline(CanvasTextBaseline::Middle)
                .fill_text(lbl, sx, sy)
                .restore();
        } else {
            let tkey = format!("{view_prefix}:{lbl_idx}:{lbl}");
            let dir_screen = dir_world.map(|[dx, dy, _]| (dx, -dy));
            p = draw_d2_avoided_label(
                p,
                &mut labels,
                lbl,
                (raw_x, raw_y),
                col,
                op,
                is_light,
                Some(&tkey),
                dir_screen,
            );
        }
    }

    if use_corner_legend {
        let font_px = 11.5_f32;
        let row_h = 18.0_f32;
        let swatch_w = 18.0_f32;
        let pad_x = 9.0_f32;
        let pad_y = 6.0_f32;
        let max_text_w = legend_entries
            .iter()
            .map(|(lbl, _, _)| crate::scene_2d::measure_board_label(lbl, f64::from(font_px)) as f32)
            .fold(28.0_f32, f32::max)
            .min((body.width as f32 * 0.48).max(60.0));
        let card_w =
            (pad_x * 2.0 + swatch_w + 7.0 + max_text_w).min((body.width as f32 - 16.0).max(80.0));
        let card_h = pad_y * 2.0 + row_h * legend_entries.len() as f32;
        let lx = (body.x + body.width) as f32 - card_w - 10.0;
        let ly = if has_top_tex {
            (body.y + body.height) as f32 - card_h - 10.0
        } else {
            body.y as f32 + 10.0
        };
        let card_bounds = Bounds {
            origin: point(px(lx), px(ly)),
            size: size(px(card_w), px(card_h)),
        };
        let card_bg = if is_light {
            rgba_hex(0xffffff, 0.88)
        } else {
            rgba_hex(0x0f172a, 0.84)
        };
        let card_border = if is_light {
            rgba_hex(0xcbd5e1, 0.9)
        } else {
            rgba_hex(0x334155, 0.9)
        };
        let txt_col = if is_light {
            rgba_hex(0x1e293b, 0.96)
        } else {
            rgba_hex(0xf1f5f9, 0.96)
        };
        let font_str = format!("600 11px {}", crate::fonts::BOARD_AXIS_FONT);
        p = p
            .save()
            .fill_color(card_bg)
            .begin_path()
            .round_rect(card_bounds, px(7.0))
            .fill()
            .stroke_color(card_border)
            .line_width(1.0)
            .begin_path()
            .round_rect(card_bounds, px(7.0))
            .stroke()
            .font(&font_str)
            .text_align(CanvasTextAlign::Left)
            .text_baseline(CanvasTextBaseline::Middle);
        for (idx, (lbl, col, ls)) in legend_entries.iter().enumerate() {
            let cy = ly + pad_y + row_h * (idx as f32 + 0.5);
            let sx0 = lx + pad_x;
            let sx1 = sx0 + swatch_w;
            p = p
                .save()
                .stroke_color(scene_color_to_hsla(*col, 1.0))
                .line_width(2.4);
            match ls {
                tutorlang::LineStyleKind::Dashed => {
                    p = p.line_dash(&[px(5.0), px(3.0)]);
                }
                tutorlang::LineStyleKind::Dotted => {
                    p = p.line_dash(&[px(2.0), px(3.0)]);
                }
                tutorlang::LineStyleKind::Solid => {}
            }
            p = p
                .begin_path()
                .move_to(sx0, cy)
                .line_to(sx1, cy)
                .stroke()
                .restore()
                .fill_color(txt_col)
                .fill_text(lbl, sx1 + 7.0, cy);
        }
        p = p.restore();
    }

    if matches!(view.layer_filter, D2LayerFilter::StaticOnly(_)) {
        return p;
    }

    // 关键点（POI）灰点：仅选中曲线的未钉住灰点 + 所有已钉住灰点
    let has_selected_pois = interaction.selected_curve_id.is_some();
    if has_selected_pois || !interaction.pinned_pois.is_empty() {
        let selected_pois: &[[f64; 2]] = if has_selected_pois {
            interaction.cached_pois.unwrap_or(&[])
        } else {
            &[]
        };
        // 先画选中曲线的未钉住灰点，再画已钉住的深灰点与常驻坐标气泡
        for &[wx, wy] in selected_pois {
            let is_pinned = interaction
                .pinned_pois
                .iter()
                .any(|q| (q[0] - wx).hypot(q[1] - wy) < 2e-2);
            if is_pinned {
                continue;
            }
            let (sx, sy) = vp.to_screen(wx, wy);
            if f64::from(sx) < body.x
                || f64::from(sx) > body.x + body.width
                || f64::from(sy) < body.y
                || f64::from(sy) > body.y + body.height
            {
                continue;
            }
            let overlaps_explicit_point = explicit_points
                .iter()
                .any(|&(ptx, pty)| (ptx - sx).hypot(pty - sy) <= 10.0);
            if overlaps_explicit_point {
                continue;
            }
            let is_hovered = interaction
                .hovered_poi
                .is_some_and(|hp| (hp[0] - wx).hypot(hp[1] - wy) < 1e-6);
            let (r, fill_col) = if is_hovered {
                (4.6_f32, rgba_hex(0x475569, 0.96))
            } else {
                (3.6_f32, rgba_hex(0x94a3b8, 0.85))
            };
            p = p
                .save()
                .begin_path()
                .arc(sx, sy, r, 0.0, TAU)
                .fill_color(fill_col)
                .fill()
                .stroke_color(if is_light {
                    white()
                } else {
                    rgba_hex(0x0f172a, 1.0)
                })
                .line_width(1.5)
                .stroke()
                .restore();
            if is_hovered {
                p = draw_coord_bubble(p, body, sx, sy, wx, wy, view.grid, is_light);
            }
        }
        for &[wx, wy] in interaction.pinned_pois {
            let (sx, sy) = vp.to_screen(wx, wy);
            if f64::from(sx) < body.x
                || f64::from(sx) > body.x + body.width
                || f64::from(sy) < body.y
                || f64::from(sy) > body.y + body.height
            {
                continue;
            }
            p = p
                .save()
                .begin_path()
                .arc(sx, sy, 4.6, 0.0, TAU)
                .fill_color(rgba_hex(0x475569, 0.96))
                .fill()
                .stroke_color(if is_light {
                    white()
                } else {
                    rgba_hex(0x0f172a, 1.0)
                })
                .line_width(1.5)
                .stroke()
                .restore();
            p = draw_coord_bubble(p, body, sx, sy, wx, wy, view.grid, is_light);
        }
    }

    // 沿曲线按住拖拽追踪点与实时坐标气泡
    if let Some([wx, wy]) = interaction.trace_point {
        let (sx, sy) = vp.to_screen(wx, wy);
        if f64::from(sx) >= body.x
            && f64::from(sx) <= body.x + body.width
            && f64::from(sy) >= body.y
            && f64::from(sy) <= body.y + body.height
        {
            p = p
                .save()
                .begin_path()
                .arc(sx, sy, 8.5, 0.0, TAU)
                .fill_color(rgba_hex(0x475569, 0.20))
                .fill()
                .begin_path()
                .arc(sx, sy, 4.8, 0.0, TAU)
                .fill_color(rgba_hex(0x334155, 0.96))
                .fill()
                .stroke_color(if is_light {
                    white()
                } else {
                    rgba_hex(0x0f172a, 1.0)
                })
                .line_width(1.8)
                .stroke()
                .restore();
            p = draw_coord_bubble(p, body, sx, sy, wx, wy, view.grid, is_light);
        }
    }

    // 拖拽中节点的实时坐标气泡 + 键盘选中节点的细虚线焦点圈
    if let Some(id) = interaction.active_id.or(interaction.selected_id)
        && let Some([wx, wy]) = find_d2_node_world_pos(&tree.nodes, Transform2D::default(), id)
    {
        let is_active = interaction.active_id == Some(id);
        let (sx, sy) = vp.to_screen(wx, wy);
        if !is_active {
            p = p
                .save()
                .begin_path()
                .arc(sx, sy, 13.0, 0.0, TAU)
                .stroke_color(rgba_hex(0x64748b, 0.65))
                .line_width(1.2)
                .line_dash(&[px(3.0), px(3.0)])
                .stroke()
                .restore();
        } else {
            p = draw_coord_bubble(p, body, sx, sy, wx, wy, view.grid, is_light);
        }
    }
    if let Some((view_id, eval)) = active_attention {
        p = draw_d2_attention_overlay_2d(p, &tree.nodes, vp, view_id, eval, is_light);
    }
    p
}

/// 主绘制入口：将所有可见画板、2D/3D 图元、V2 D2 场景树、公式、跨卡连线与动效记录为原生 `Painter`。

pub(super) fn draw_inline_view_background(
    world: &TutorDoc,
    view_id: &str,
    axes_2d: Option<([f64; 4], bool, tutorlang::GridKind, bool, bool)>,
    width: f64,
    height: f64,
    is_light: bool,
    frameless: bool,
    custom_bg: Option<tutorlang::SceneColor>,
) -> Painter {
    let body = inline_board_bounds(width.max(1.0), height.max(1.0));
    let eff_light = custom_bg
        .map(crate::color::scene_color_is_light)
        .unwrap_or(is_light);
    let fill_col = if let Some(c) = custom_bg {
        crate::color::scene_color_to_hsla(c, 1.0)
    } else {
        let background = match (frameless, is_light) {
            (true, true) => 0xf8f8f8,
            (true, false) => 0x181a20,
            (false, true) => 0xffffff,
            (false, false) => 0x0f172a,
        };
        rgba_hex(background, 1.0)
    };
    let mut p = Painter::new().fill_color(fill_col).fill_rect(
        0.0,
        0.0,
        body.width as f32,
        body.height as f32,
    );
    if let Some((resolved_bounds, show_axes, grid, x_step_pi, allow_aniso)) = axes_2d {
        let vp = MathViewport::from_body_with_anisotropic(body, resolved_bounds, allow_aniso);
        let axis_opts = world
            .store
            .get_node(view_id)
            .and_then(|n| n.axis_options.as_ref());
        p = draw_board_2d_axes(p, vp, show_axes, grid, x_step_pi, axis_opts, eff_light);
    }
    p
}

/// 渲染 `v.point(..., trail=True)` 的动点渐隐历史轨迹（按 `(view_id, node_id)` 有界记录，零入侵 D2 状态）。

pub(super) fn draw_arrowhead(
    p: Painter,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: Hsla,
    head_len: f32,
) -> Painter {
    let angle = (y2 - y1).atan2(x2 - x1);
    let spread = 0.33_f32;
    let lx = x2 - head_len * (angle - spread).cos();
    let ly = y2 - head_len * (angle - spread).sin();
    let rx = x2 - head_len * (angle + spread).cos();
    let ry = y2 - head_len * (angle + spread).sin();
    p.fill_color(color)
        .begin_path()
        .move_to(x2, y2)
        .line_to(lx, ly)
        .line_to(rx, ry)
        .close_path()
        .fill()
}

fn draw_d2_point_trails(
    mut p: Painter,
    nodes: &[SceneNode],
    vp: MathViewport,
    view_id: &str,
    default_stroke: SceneColor,
    stroke_mul: f32,
) -> Painter {
    fn collect_trails<'a>(
        nodes: &'a [SceneNode],
        parent: Transform2D,
        out: &mut Vec<(&'a str, [f64; 2], u16, SceneColor, f64)>,
    ) {
        for n in nodes {
            let xf = parent.compose(&n.transform);
            match &n.geom {
                NodeGeom::Point { trail, .. } if *trail > 0 && n.opacity > 0.05 => {
                    let [gx, gy] = transform_local_point(xf, 0.0, 0.0);
                    if gx.is_finite() && gy.is_finite() {
                        let col = n
                            .fill
                            .or(n.stroke)
                            .unwrap_or(SceneColor::rgba(0.15, 0.39, 0.92, 1.0));
                        out.push((n.id.as_str(), [gx, gy], *trail, col, n.opacity));
                    }
                }
                NodeGeom::Group { children } => collect_trails(children, xf, out),
                _ => {}
            }
        }
    }
    let mut active = Vec::new();
    collect_trails(nodes, Transform2D::default(), &mut active);
    if active.is_empty() {
        return p;
    }
    let _ = default_stroke;
    POINT_TRAILS.with(|cell| {
        let mut map = cell.borrow_mut();
        for (nid, pos, max_len, col, op) in active {
            let key = format!("{view_id}:{nid}");
            let buf = map.entry(key).or_default();
            let should_push = buf
                .back()
                .is_none_or(|prev| (prev[0] - pos[0]).hypot(prev[1] - pos[1]) > 1e-3);
            if should_push {
                buf.push_back(pos);
                while buf.len() > usize::from(max_len) {
                    buf.pop_front();
                }
            }
            if buf.len() < 2 {
                continue;
            }
            let total = (buf.len() - 1) as f64;
            for i in 0..buf.len() - 1 {
                let frac = (i + 1) as f64 / total;
                let (x0, y0) = vp.to_screen(buf[i][0], buf[i][1]);
                let (x1, y1) = vp.to_screen(buf[i + 1][0], buf[i + 1][1]);
                let seg_alpha = op * (0.08 + 0.58 * frac * frac);
                p = p
                    .save()
                    .line_cap(LineCap::Round)
                    .stroke_color(scene_color_to_hsla(col, seg_alpha))
                    .line_width((1.4 + 1.6 * frac as f32) * stroke_mul)
                    .begin_path()
                    .move_to(x0, y0)
                    .line_to(x1, y1)
                    .stroke()
                    .restore();
            }
        }
        p
    })
}

/// 组合两层画板，供需要单画布输出的调用者使用。
pub fn draw_inline_view_painter(
    world: &TutorDoc,
    d2_tree: Option<(&SceneTree, [f64; 4], bool)>,
    view_id: &str,
    eval: &TimelineEvaluation,
    width: f64,
    height: f64,
    is_light: bool,
) -> Painter {
    let default_cam = crate::reader_state::ViewCameraState::default();
    let background =
        draw_inline_view_background(world, view_id, None, width, height, is_light, false, None);
    let default_vb = d2_tree
        .map(|(_, b, _)| tutorlang::ViewBounds::ortho_2d(b))
        .unwrap_or_default();
    let d2_view = d2_tree.map(|(tree, bounds, axes)| D2RenderView {
        view_id,
        tree,
        bounds,
        view_bounds: &default_vb,
        orbit_angles: [-0.62, 0.42],
        camera: &default_cam,
        axes,
        grid: if axes {
            tutorlang::GridKind::Cartesian
        } else {
            tutorlang::GridKind::None
        },
        x_step_pi: false,
        draw_2d_axes: true,
        layer_filter: D2LayerFilter::All,
        show_box: true,
        show_xy_plane: true,
        bg: None,
        is_classroom: false,
        sims: None,
        target: RenderBackendTarget::LiveSurface,
    });
    draw_inline_view_foreground(
        background,
        world,
        d2_view,
        view_id,
        eval,
        width,
        height,
        is_light,
        &default_cam,
        D2InteractionOverlay::default(),
        false,
    )
}

/// 文档画板的几何图元、标签及三维内容绘制在透明前景层。
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_inline_view_foreground(
    mut p: Painter,
    world: &TutorDoc,
    d2_view: Option<D2RenderView<'_>>,
    view_id: &str,
    eval: &TimelineEvaluation,
    width: f64,
    height: f64,
    is_light: bool,
    view_cam: &crate::reader_state::ViewCameraState,
    interaction: D2InteractionOverlay<'_>,
    with_video_windows: bool,
) -> Painter {
    let w = width.max(1.0);
    let h = height.max(1.0);
    let body = inline_board_bounds(w, h);
    let mut tex_engine = TutorTex::new();
    if let Some(view) = d2_view {
        let axis_opts = world
            .store
            .get_node(view_id)
            .and_then(|n| n.axis_options.as_ref());
        p = draw_d2_scene_tree(
            p,
            view,
            body,
            axis_opts,
            &mut tex_engine,
            is_light,
            interaction,
            Some((view_id, eval)),
        );
    }
    let _ = (view_cam, with_video_windows);
    p
}

/// 场景 2 科学显微镜目镜 GPU 零拷贝层（独立透明画布，避免被 CoreGraphics 底色遮盖 IOSurface）。
pub(super) fn render_board_loupe_gpu_layer(
    mut p: Painter,
    gpu_surface: Option<(u32, [f64; 4])>,
    loupe_bounds: [f64; 4],
    size_px: f64,
) -> Painter {
    let Some((surface_id, clipped_bounds)) = gpu_surface else {
        return p;
    };
    if surface_id == 0 {
        return p;
    }
    let s = size_px.max(64.0);
    let body = CanvasRect {
        x: 0.0,
        y: 0.0,
        width: s,
        height: s,
    };
    let vp = MathViewport::from_body(body, loupe_bounds);
    let (sx0, sy0) = vp.to_screen(clipped_bounds[0], clipped_bounds[3]);
    let (sx1, sy1) = vp.to_screen(clipped_bounds[1], clipped_bounds[2]);
    let dest = Bounds {
        origin: point(px(sx0.min(sx1)), px(sy0.min(sy1))),
        size: size(px((sx1 - sx0).abs()), px((sy1 - sy0).abs())),
    };
    if dest.size.width.0 > 1.0 && dest.size.height.0 > 1.0 {
        p = p.draw_gpu_surface(surface_id, dest);
    }
    p
}

/// 场景 2 科学显微镜目镜透明前景层：精确按 `loupe_bounds` 缩放的 2D 矢量场景 + 晶格键合/Micro-Lens/表层晶格 + 中心准星 + 动态比例尺。
#[allow(clippy::too_many_arguments)]
pub(super) fn render_board_loupe_eyepiece(
    mut p: Painter,
    view_id: &str,
    tree: &SceneTree,
    sims: &crate::sim_engine::SimWorld,
    loupe_bounds: [f64; 4],
    zoom: f64,
    size_px: f64,
    is_light: bool,
) -> Painter {
    let s = size_px.max(64.0);
    let body = CanvasRect {
        x: 0.0,
        y: 0.0,
        width: s,
        height: s,
    };
    let vp = MathViewport::from_body(body, loupe_bounds);

    // 1. 2D 矢量场景 + CPU 物理回退层：显式锁定 x/y 范围为 loupe_bounds，严禁 auto-fit 导致失焦错位
    let mut tex_engine = TutorTex::new();
    let default_cam = crate::reader_state::ViewCameraState::default();
    let locked_vb = tutorlang::ViewBounds {
        x: Some([loupe_bounds[0], loupe_bounds[1]]),
        y: Some([loupe_bounds[2], loupe_bounds[3]]),
        z: None,
        is_3d: false,
    };
    let d2_view = D2RenderView {
        view_id,
        tree,
        bounds: loupe_bounds,
        view_bounds: &locked_vb,
        orbit_angles: [0.0, 0.0],
        camera: &default_cam,
        axes: false,
        grid: tutorlang::GridKind::None,
        x_step_pi: false,
        draw_2d_axes: false,
        layer_filter: D2LayerFilter::All,
        show_box: false,
        show_xy_plane: false,
        bg: None,
        is_classroom: false,
        // 物理模拟前景（GPU 表面、CPU 粒子/键合、Micro-Lens、表层晶格）均由独立目镜通道渲染，防止双重绘制
        sims: None,
        target: RenderBackendTarget::LiveSurface,
    };
    p = draw_d2_scene_tree(
        p,
        d2_view,
        body,
        None,
        &mut tex_engine,
        is_light,
        D2InteractionOverlay::default(),
        None,
    );

    // 2. 显微镜专属微观增强层（CPU 粒子键合放大渲染）
    p = sims.render_loupe_micro_details(p, view_id, tree, vp, zoom, is_light, 1.0);

    // 3. 正圆形光学目镜细微内环、四方位刻度线与中心微十字准星
    let cx = (s * 0.5) as f32;
    let cy = (s * 0.5) as f32;
    let lens_r = (s * 0.5) as f32;
    let cross_col = if is_light {
        rgba_hex(0x2563eb, 0.36)
    } else {
        rgba_hex(0x60a5fa, 0.42)
    };
    let bezel_shadow = if is_light {
        rgba_hex(0x0f172a, 0.11)
    } else {
        rgba_hex(0x000000, 0.34)
    };
    let tick_col = if is_light {
        rgba_hex(0x334155, 0.32)
    } else {
        rgba_hex(0xcbd5e1, 0.35)
    };
    p = p
        .save()
        // 柔和光学镜筒内壁暗圈
        .stroke_color(bezel_shadow)
        .line_width(4.0)
        .begin_path()
        .arc(cx, cy, (lens_r - 2.0).max(8.0), 0.0, std::f32::consts::TAU)
        .stroke()
        // 四方位极短光学刻度线（上/下/左/右各 5px）
        .stroke_color(tick_col)
        .line_width(1.0)
        .begin_path()
        .move_to(cx, 3.0)
        .line_to(cx, 8.0)
        .move_to(cx, s as f32 - 8.0)
        .line_to(cx, s as f32 - 3.0)
        .move_to(3.0, cy)
        .line_to(8.0, cy)
        .move_to(s as f32 - 8.0, cy)
        .line_to(s as f32 - 3.0, cy)
        .stroke()
        // 光学中心微十字准星
        .stroke_color(cross_col)
        .line_width(1.0)
        .begin_path()
        .move_to(cx - 8.0, cy)
        .line_to(cx - 2.5, cy)
        .move_to(cx + 2.5, cy)
        .line_to(cx + 8.0, cy)
        .move_to(cx, cy - 8.0)
        .line_to(cx, cy - 2.5)
        .move_to(cx, cy + 2.5)
        .line_to(cx, cy + 8.0)
        .stroke()
        .restore();

    // 4. 正圆目镜底缘居中科学诚实动态比例尺（沿圆弧安全弦长居中，永不裁切）
    let bar_rect = Bounds {
        origin: point(px(0.0), px(0.0)),
        size: size(px(s as f32), px(s as f32 - 4.0)),
    };
    p = crate::sim_engine::draw_microscope_scale_bar(p, vp, bar_rect, None, is_light, true);
    p
}

/// 场景 2 3D 科学显微镜目镜光学叠加层（镜筒暗圈 + 四方位刻度线 + 中心微十字准星 + 3D 等距比例尺）。
pub(super) fn render_board_loupe_eyepiece_3d_overlay(
    mut p: Painter,
    scale_px_per_world: f64,
    size_px: f64,
    is_light: bool,
) -> Painter {
    let s = size_px.max(64.0);
    let cx = (s * 0.5) as f32;
    let cy = (s * 0.5) as f32;
    let lens_r = (s * 0.5) as f32;
    let cross_col = if is_light {
        rgba_hex(0x2563eb, 0.36)
    } else {
        rgba_hex(0x60a5fa, 0.42)
    };
    let bezel_shadow = if is_light {
        rgba_hex(0x0f172a, 0.11)
    } else {
        rgba_hex(0x000000, 0.34)
    };
    let tick_col = if is_light {
        rgba_hex(0x334155, 0.32)
    } else {
        rgba_hex(0xcbd5e1, 0.35)
    };
    p = p
        .save()
        .stroke_color(bezel_shadow)
        .line_width(4.0)
        .begin_path()
        .arc(cx, cy, (lens_r - 2.0).max(8.0), 0.0, std::f32::consts::TAU)
        .stroke()
        .stroke_color(tick_col)
        .line_width(1.0)
        .begin_path()
        .move_to(cx, 3.0)
        .line_to(cx, 8.0)
        .move_to(cx, s as f32 - 8.0)
        .line_to(cx, s as f32 - 3.0)
        .move_to(3.0, cy)
        .line_to(8.0, cy)
        .move_to(s as f32 - 8.0, cy)
        .line_to(s as f32 - 3.0, cy)
        .stroke()
        .stroke_color(cross_col)
        .line_width(1.0)
        .begin_path()
        .move_to(cx - 8.0, cy)
        .line_to(cx - 2.5, cy)
        .move_to(cx + 2.5, cy)
        .line_to(cx + 8.0, cy)
        .move_to(cx, cy - 8.0)
        .line_to(cx, cy - 2.5)
        .move_to(cx, cy + 2.5)
        .line_to(cx, cy + 8.0)
        .stroke()
        .restore();

    let half_w = (s * 0.5) / scale_px_per_world.max(1.0);
    let vp = MathViewport::from_body(
        CanvasRect {
            x: 0.0,
            y: 0.0,
            width: s,
            height: s,
        },
        [-half_w, half_w, -half_w, half_w],
    );
    let bar_rect = Bounds {
        origin: point(px(0.0), px(0.0)),
        size: size(px(s as f32), px(s as f32 - 4.0)),
    };
    crate::sim_engine::draw_microscope_scale_bar(p, vp, bar_rect, Some("3D PBR"), is_light, true)
}

/// 在主画板上绘制显微镜取景圆环与中心轻十字准星（跨边界光学引线由无裁剪外层 `draw_loupe_leader_line` 绘制）。
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_loupe_reticle_overlay(
    mut p: Painter,
    rx: f32,
    ry: f32,
    reticle_r: f32,
    pinned: bool,
    is_light: bool,
) -> Painter {
    let accent = if is_light {
        rgba_hex(0x2563eb, if pinned { 0.92 } else { 0.82 })
    } else {
        rgba_hex(0x60a5fa, if pinned { 0.95 } else { 0.85 })
    };
    let halo = if is_light {
        rgba_hex(0xffffff, 0.86)
    } else {
        rgba_hex(0x0f172a, 0.84)
    };

    // 外圈双描边取景圆（白/暗柔光底 + 蓝主环；扫视态虚线，钉住态实线 + 顶部定位点）
    p = p
        .save()
        .stroke_color(halo)
        .line_width(3.4)
        .begin_path()
        .arc(rx, ry, reticle_r, 0.0, std::f32::consts::TAU)
        .stroke()
        .restore();

    let mut ring = p.save().stroke_color(accent).line_width(1.8);
    if !pinned {
        ring = ring.line_dash(&[px(5.0), px(3.5)]);
    }
    p = ring
        .begin_path()
        .arc(rx, ry, reticle_r, 0.0, std::f32::consts::TAU)
        .stroke()
        .restore();

    // 中心轻十字准星
    p = p
        .save()
        .stroke_color(accent)
        .line_width(1.0)
        .begin_path()
        .move_to(rx - 5.0, ry)
        .line_to(rx + 5.0, ry)
        .move_to(rx, ry - 5.0)
        .line_to(rx, ry + 5.0)
        .stroke()
        .restore();

    if pinned {
        p = p
            .save()
            .fill_color(accent)
            .begin_path()
            .arc(rx, ry - reticle_r, 3.2, 0.0, std::f32::consts::TAU)
            .fill()
            .restore();
    }
    p
}

/// 计算取景小圆 `(rx, ry, r1)` 与正圆目镜 `(lens_cx, lens_cy, r2)` 的两条外公切线段 `[sx, sy, ex, ey]`。
/// 当小圆完全落入大圆内部（不存在外公切线）时返回 `None`。
pub(super) fn loupe_outer_tangents(
    rx: f32,
    ry: f32,
    r1: f32,
    lens_cx: f32,
    lens_cy: f32,
    r2: f32,
) -> Option<[[f32; 4]; 2]> {
    let dx = lens_cx - rx;
    let dy = lens_cy - ry;
    let dist = dx.hypot(dy);
    if dist <= (r2 - r1).abs() + 2.0 {
        return None;
    }
    let ux = dx / dist;
    let uy = dy / dist;
    let vx = -uy;
    let vy = ux;
    let cos_a = ((r1 - r2) / dist).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let seg = |sign: f32| -> [f32; 4] {
        let nx = cos_a * ux + sign * sin_a * vx;
        let ny = cos_a * uy + sign * sin_a * vy;
        [
            rx + nx * r1,
            ry + ny * r1,
            lens_cx + nx * r2,
            lens_cy + ny * r2,
        ]
    };
    Some([seg(1.0), seg(-1.0)])
}

/// 在无裁剪外层绘制跨画板边框的光学虚线视锥：精准连接取景圆与正圆目镜的两条外公切线。
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_loupe_leader_line(
    mut p: Painter,
    rx: f32,
    ry: f32,
    reticle_r: f32,
    lens_cx: f32,
    lens_cy: f32,
    lens_r: f32,
    is_light: bool,
) -> Painter {
    let halo = if is_light {
        rgba_hex(0xffffff, 0.88)
    } else {
        rgba_hex(0x0f172a, 0.84)
    };
    let leader_col = if is_light {
        rgba_hex(0x2563eb, 0.72)
    } else {
        rgba_hex(0x60a5fa, 0.76)
    };
    if let Some(tangents) = loupe_outer_tangents(rx, ry, reticle_r, lens_cx, lens_cy, lens_r + 1.0)
    {
        p = p.save().line_dash(&[px(4.5), px(4.0)]);
        for [sx, sy, ex, ey] in tangents {
            p = p
                .stroke_color(halo)
                .line_width(2.6)
                .begin_path()
                .move_to(sx, sy)
                .line_to(ex, ey)
                .stroke()
                .stroke_color(leader_col)
                .line_width(1.3)
                .begin_path()
                .move_to(sx, sy)
                .line_to(ex, ey)
                .stroke();
        }
        p = p.restore();
    }
    p
}

/// 统一离屏/Inspect 单视图完整画板绘制（2D 与 3D 共用同一渲染链路：底色卡片 + 完整场景树 + 可选显微镜取景环/双外公切视锥/圆窗目镜）。
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_view_for_inspect(
    mut p: Painter,
    state: &crate::reader_state::PlayerState,
    view_id: &str,
    width: f64,
    height: f64,
    is_light: bool,
    target: RenderBackendTarget,
) -> Painter {
    let w = width.max(1.0);
    let h = height.max(1.0);
    let custom_bg = state.d2_views.get(view_id).and_then(|v| v.program.bg);
    let eff_light = custom_bg
        .map(crate::color::scene_color_is_light)
        .unwrap_or(is_light);
    let bg = if let Some(c) = custom_bg {
        crate::color::scene_color_to_hsla(c, 1.0)
    } else if is_light {
        rgba_hex(0xf8fafc, 1.0)
    } else {
        rgba_hex(0x181b22, 1.0)
    };
    let border = if eff_light {
        rgba_hex(0xe2e8f0, 1.0)
    } else {
        rgba_hex(0x334155, 1.0)
    };
    p = p
        .save()
        .fill_color(bg)
        .stroke_color(border)
        .line_width(1.0)
        .begin_path()
        .rect(bounds(
            point(px(0.0), px(0.0)),
            size(px(w as f32), px(h as f32)),
        ))
        .fill()
        .stroke()
        .restore();

    let Some(v) = state.d2_views.get(view_id) else {
        return p;
    };
    let body = inline_board_bounds(w, h);
    let view_cam = state.view_camera(view_id);
    let mut tex_engine = TutorTex::new();
    let axis_opts = state
        .world
        .store
        .get_node(view_id)
        .and_then(|n| n.axis_options.as_ref());
    let d2_view = D2RenderView {
        view_id,
        tree: &v.tree,
        bounds: v.program.bounds,
        view_bounds: &v.program.view_bounds,
        orbit_angles: v.orbit_angles,
        camera: &view_cam,
        axes: v.program.axes,
        grid: v.program.grid,
        x_step_pi: v.program.x_step_pi,
        draw_2d_axes: true,
        layer_filter: D2LayerFilter::All,
        show_box: v.program.show_box,
        show_xy_plane: v.program.show_xy_plane,
        bg: v.program.bg,
        is_classroom: false,
        sims: Some(&state.sims),
        target,
    };
    p = draw_d2_scene_tree(
        p,
        d2_view,
        body,
        axis_opts,
        &mut tex_engine,
        is_light,
        D2InteractionOverlay::default(),
        None,
    );

    // 若启用显微镜，同帧绘制取景圆环、双外公切虚线视锥与正圆目镜放大内容（2D 与 3D 统一支持）
    if let Some(loupe) = state.view_loupes.get(view_id)
        && loupe.active
        && let Some((rx, ry, reticle_r)) = state.resolve_view_reticle(view_id, body)
    {
        let ep_size = (w.min(h) * 0.42).clamp(116.0, 210.0) as f32;
        let lens_r = ep_size * 0.5;
        let place_right = rx < (w as f32) * 0.5;
        let lens_cx = if place_right {
            (w as f32) - lens_r - 14.0
        } else {
            lens_r + 14.0
        };
        let lens_cy = if ry < (h as f32) * 0.5 {
            (h as f32) - lens_r - 14.0
        } else {
            lens_r + 14.0
        };
        p = draw_loupe_reticle_overlay(p, rx, ry, reticle_r, loupe.pinned, is_light);
        p = draw_loupe_leader_line(p, rx, ry, reticle_r, lens_cx, lens_cy, lens_r, is_light);

        let ep_x = lens_cx - lens_r;
        let ep_y = lens_cy - lens_r;
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        p = p
            .save()
            .begin_path()
            .arc(lens_cx, lens_cy, lens_r, 0.0, std::f32::consts::TAU)
            .clip()
            .translate(ep_x, ep_y)
            .fill_color(bg)
            .begin_path()
            .rect(bounds(
                point(px(0.0), px(0.0)),
                size(px(ep_size), px(ep_size)),
            ))
            .fill();
        if is_3d {
            let fnm = loupe.focus_screen_norm.unwrap_or([0.5, 0.5]);
            let (next_p, _) = crate::scene_3d::render_scene_tree_3d_loupe(
                p,
                view_id,
                &v.tree,
                body,
                &v.program.view_bounds,
                v.orbit_angles,
                &view_cam,
                v.program.show_box,
                v.program.show_xy_plane,
                fnm,
                loupe.zoom,
                ep_size as f64,
                is_light,
                Some(&state.sims),
                target,
            );
            p = next_p;
        } else {
            let eff = view_cam.apply_2d_bounds(resolve_2d_bounds(
                &v.tree,
                v.program.bounds,
                &v.program.view_bounds,
            ));
            let focus = loupe
                .focus_world
                .unwrap_or([0.5 * (eff[0] + eff[1]), 0.5 * (eff[2] + eff[3])]);
            let half = ((eff[1] - eff[0]).abs().min((eff[3] - eff[2]).abs()) * 0.5
                / loupe.zoom.max(1.0))
            .max(0.05);
            let loupe_bounds = [
                focus[0] - half,
                focus[0] + half,
                focus[1] - half,
                focus[1] + half,
            ];
            let loupe_body = inline_board_bounds(ep_size as f64, ep_size as f64);
            let loupe_vp = MathViewport::from_body(loupe_body, loupe_bounds);
            p = state
                .sims
                .render_backdrop_fields(p, view_id, &v.tree, loupe_vp, target);
            p = render_board_loupe_eyepiece(
                p,
                view_id,
                &v.tree,
                &state.sims,
                loupe_bounds,
                loupe.zoom,
                ep_size as f64,
                is_light,
            );
        }
        p = p.restore();
        // 目镜外环描边
        let rim = if is_light {
            rgba_hex(0x2563eb, 0.92)
        } else {
            rgba_hex(0x60a5fa, 0.95)
        };
        p = p
            .save()
            .stroke_color(rim)
            .line_width(2.2)
            .begin_path()
            .arc(lens_cx, lens_cy, lens_r, 0.0, std::f32::consts::TAU)
            .stroke()
            .restore();
    }
    p
}

pub(super) fn inline_board_bounds(width: f64, height: f64) -> CanvasRect {
    CanvasRect {
        x: 0.0,
        y: 0.0,
        width: width.max(1.0),
        height: height.max(1.0),
    }
}

/// 方案 B 文档流内嵌 D2 `View` 块的局部指针命中查询。
pub fn hit_test_inline_d2_view(
    card_id: &str,
    tree: &SceneTree,
    bounds: [f64; 4],
    width: f64,
    height: f64,
    sx: f64,
    sy: f64,
) -> Option<D2DragHit> {
    let body = inline_board_bounds(width, height);
    let vp = MathViewport::from_body(body, bounds);
    let (wx, wy) = vp.to_world(sx, sy);
    let tol = 18.0 / vp.scale.max(1e-3);
    if let Some(hit_id) =
        hit_test_d2_nodes_recursive(&tree.nodes, Transform2D::default(), 1.0, None, wx, wy, tol)
    {
        return Some(D2DragHit {
            card_id: card_id.to_owned(),
            node_id: hit_id,
            body_rect: body,
            bounds,
            world_pos: [wx, wy],
            drag_3d_plane_z: None,
        });
    }
    None
}

fn draw_d2_attention_overlay_2d(
    mut p: Painter,
    nodes: &[SceneNode],
    vp: MathViewport,
    view_id: &str,
    eval: &TimelineEvaluation,
    is_light: bool,
) -> Painter {
    let has_hl = eval.active_highlights.iter().any(
        |h| matches!(&h.target, WorldTargetRef::Part { entity_id, .. } if entity_id == view_id),
    );
    let has_enc = eval.active_encloses.iter().any(|e| {
        e.targets
            .iter()
            .any(|t| matches!(t, WorldTargetRef::Part { entity_id, .. } if entity_id == view_id))
    });
    let has_lnk = eval.active_links.iter().any(|l| {
        matches!(&l.from, WorldTargetRef::Part { entity_id, .. } if entity_id == view_id)
            && matches!(&l.to, WorldTargetRef::Part { entity_id, .. } if entity_id == view_id)
    });
    if !has_hl && !has_enc && !has_lnk {
        return p;
    }

    fn find_node<'a>(
        nodes: &'a [SceneNode],
        parent: Transform2D,
        target_id: &str,
    ) -> Option<(&'a SceneNode, Transform2D)> {
        for n in nodes {
            let xf = parent.compose(&n.transform);
            if n.id == target_id {
                return Some((n, xf));
            }
            if let NodeGeom::Group { children } = &n.geom
                && let Some(hit) = find_node(children, xf, target_id)
            {
                return Some(hit);
            }
        }
        None
    }

    fn node_screen_bounds(node: &SceneNode, xf: Transform2D, vp: MathViewport) -> Option<[f32; 4]> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        let mut push_w = |wx: f64, wy: f64, pad: f32| {
            let [gx, gy] = transform_local_point(xf, wx, wy);
            let (sx, sy) = vp.to_screen(gx, gy);
            if sx.is_finite() && sy.is_finite() {
                min_x = min_x.min(sx - pad);
                min_y = min_y.min(sy - pad);
                max_x = max_x.max(sx + pad);
                max_y = max_y.max(sy + pad);
            }
        };
        match &node.geom {
            NodeGeom::Point { .. } => push_w(0.0, 0.0, 14.0),
            NodeGeom::Segment { p1, p2, .. } | NodeGeom::Line { p1, p2, .. } => {
                push_w(p1[0], p1[1], 8.0);
                push_w(p2[0], p2[1], 8.0);
            }
            NodeGeom::Ray {
                origin, through, ..
            } => {
                push_w(origin[0], origin[1], 8.0);
                push_w(through[0], through[1], 8.0);
            }
            NodeGeom::Circle { radius, .. } => {
                let [gx, gy] = transform_local_point(xf, 0.0, 0.0);
                let (cx, cy) = vp.to_screen(gx, gy);
                let sr = (radius * vp.scale) as f32;
                min_x = cx - sr - 6.0;
                min_y = cy - sr - 6.0;
                max_x = cx + sr + 6.0;
                max_y = cy + sr + 6.0;
            }
            NodeGeom::Rect { width, height, .. } => {
                push_w(-width * 0.5, -height * 0.5, 6.0);
                push_w(width * 0.5, height * 0.5, 6.0);
            }
            NodeGeom::Polygon { points, .. } | NodeGeom::Polyline { points, .. } => {
                for pt in points {
                    push_w(pt[0], pt[1], 6.0);
                }
            }
            NodeGeom::Text { content, .. } | NodeGeom::TexGroup { tex: content, .. } => {
                let half_w = (content.chars().count().max(2) as f32 * 5.0).clamp(16.0, 80.0);
                let [gx, gy] = transform_local_point(xf, 0.0, 0.0);
                let (sx, sy) = vp.to_screen(gx, gy);
                min_x = sx - half_w;
                max_x = sx + half_w;
                min_y = sy - 14.0;
                max_y = sy + 14.0;
            }
            _ => push_w(0.0, 0.0, 14.0),
        }
        min_x.is_finite().then_some([min_x, min_y, max_x, max_y])
    }

    let default_hl_hex = if is_light { 0xf59e0b } else { 0xfbbf24 };
    for hl in &eval.active_highlights {
        let hl_hex = hl.color_hex.unwrap_or(default_hl_hex);
        let WorldTargetRef::Part { entity_id, part } = &hl.target else {
            continue;
        };
        if entity_id != view_id {
            continue;
        }
        let Some((node, xf)) = find_node(nodes, Transform2D::default(), part) else {
            continue;
        };
        let prog = hl.progress.clamp(0.0, 1.0) as f32;
        let env = (prog * std::f32::consts::PI).sin().clamp(0.0, 1.0);
        if env <= 0.01 {
            continue;
        }
        match &node.geom {
            NodeGeom::Point { .. } => {
                let [gx, gy] = transform_local_point(xf, 0.0, 0.0);
                let (sx, sy) = vp.to_screen(gx, gy);
                let r1 = 8.0 + prog * 16.0;
                let r2 = 6.0 + ((prog + 0.35) % 1.0) * 14.0;
                p = p
                    .save()
                    .stroke_color(rgba_hex(hl_hex, 0.85 * env))
                    .line_width(2.4)
                    .begin_path()
                    .arc(sx, sy, r1, 0.0, TAU)
                    .stroke()
                    .stroke_color(rgba_hex(hl_hex, 0.42 * env))
                    .line_width(1.6)
                    .begin_path()
                    .arc(sx, sy, r2, 0.0, TAU)
                    .stroke()
                    .restore();
            }
            NodeGeom::Segment { p1, p2, .. } => {
                let [x1, y1] = transform_local_point(xf, p1[0], p1[1]);
                let [x2, y2] = transform_local_point(xf, p2[0], p2[1]);
                let (sx1, sy1) = vp.to_screen(x1, y1);
                let (sx2, sy2) = vp.to_screen(x2, y2);
                let bx = sx1 + (sx2 - sx1) * prog;
                let by = sy1 + (sy2 - sy1) * prog;
                p = p
                    .save()
                    .line_cap(LineCap::Round)
                    .stroke_color(rgba_hex(hl_hex, 0.36 * env))
                    .line_width(9.0)
                    .begin_path()
                    .move_to(sx1, sy1)
                    .line_to(sx2, sy2)
                    .stroke()
                    .stroke_color(rgba_hex(hl_hex, 0.88 * env))
                    .line_width(3.0)
                    .begin_path()
                    .move_to(sx1, sy1)
                    .line_to(sx2, sy2)
                    .stroke()
                    .fill_color(rgba_hex(hl_hex, 0.95 * env))
                    .begin_path()
                    .arc(bx, by, 4.2, 0.0, TAU)
                    .fill()
                    .restore();
            }
            NodeGeom::Line { p1, p2, .. } => {
                let (x_min, y_max) = vp.to_world(vp.body.x, vp.body.y);
                let (x_max, y_min) =
                    vp.to_world(vp.body.x + vp.body.width, vp.body.y + vp.body.height);
                let a = xf.local_to_global_3d(*p1);
                let b = xf.local_to_global_3d(*p2);
                if let Some((q0, q1)) = crate::scene_lowering::clip_line_or_ray_2d(
                    [a[0], a[1]],
                    [b[0], b[1]],
                    false,
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                ) {
                    let (sx1, sy1) = vp.to_screen(q0[0], q0[1]);
                    let (sx2, sy2) = vp.to_screen(q1[0], q1[1]);
                    let bx = sx1 + (sx2 - sx1) * prog;
                    let by = sy1 + (sy2 - sy1) * prog;
                    p = p
                        .save()
                        .line_cap(LineCap::Round)
                        .stroke_color(rgba_hex(hl_hex, 0.34 * env))
                        .line_width(8.5)
                        .begin_path()
                        .move_to(sx1, sy1)
                        .line_to(sx2, sy2)
                        .stroke()
                        .stroke_color(rgba_hex(hl_hex, 0.85 * env))
                        .line_width(2.6)
                        .begin_path()
                        .move_to(sx1, sy1)
                        .line_to(sx2, sy2)
                        .stroke()
                        .fill_color(rgba_hex(hl_hex, 0.95 * env))
                        .begin_path()
                        .arc(bx, by, 4.0, 0.0, TAU)
                        .fill()
                        .restore();
                }
            }
            NodeGeom::Circle { radius, .. } => {
                let [gx, gy] = transform_local_point(xf, 0.0, 0.0);
                let (cx, cy) = vp.to_screen(gx, gy);
                let sr = (radius * vp.scale) as f32;
                let ang = prog * TAU;
                let bx = cx + sr * ang.cos();
                let by = cy + sr * ang.sin();
                p = p
                    .save()
                    .stroke_color(rgba_hex(hl_hex, 0.32 * env))
                    .line_width(8.5)
                    .begin_path()
                    .arc(cx, cy, sr, 0.0, TAU)
                    .stroke()
                    .stroke_color(rgba_hex(hl_hex, 0.85 * env))
                    .line_width(2.6)
                    .begin_path()
                    .arc(cx, cy, sr, 0.0, TAU)
                    .stroke()
                    .fill_color(rgba_hex(hl_hex, 0.95 * env))
                    .begin_path()
                    .arc(bx, by, 4.2, 0.0, TAU)
                    .fill()
                    .restore();
            }
            NodeGeom::Polygon { points, .. } if points.len() >= 3 => {
                let spts: Vec<(f32, f32)> = points
                    .iter()
                    .map(|pt| {
                        let [gx, gy] = transform_local_point(xf, pt[0], pt[1]);
                        vp.to_screen(gx, gy)
                    })
                    .collect();
                p = p.save().begin_path().move_to(spts[0].0, spts[0].1);
                for &(sx, sy) in &spts[1..] {
                    p = p.line_to(sx, sy);
                }
                p = p
                    .close_path()
                    .fill_color(rgba_hex(hl_hex, 0.18 * env))
                    .fill()
                    .stroke_color(rgba_hex(hl_hex, 0.85 * env))
                    .line_width(2.8)
                    .stroke()
                    .restore();
            }
            _ => {
                if let Some([x0, y0, x1, y1]) = node_screen_bounds(node, xf, vp) {
                    let rb = bounds(
                        point(px(x0), px(y0)),
                        size(px((x1 - x0).max(16.0)), px((y1 - y0).max(16.0))),
                    );
                    p = p
                        .save()
                        .fill_color(rgba_hex(hl_hex, 0.22 * env))
                        .begin_path()
                        .round_rect(rb, px(6.0))
                        .fill()
                        .restore();
                }
            }
        }
    }

    let default_enc_hex = if is_light { 0x0284c7 } else { 0x38bdf8 };
    for enc in &eval.active_encloses {
        let enc_hex = enc.color_hex.unwrap_or(default_enc_hex);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for tref in &enc.targets {
            let WorldTargetRef::Part { entity_id, part } = tref else {
                continue;
            };
            if entity_id != view_id {
                continue;
            }
            if let Some((node, xf)) = find_node(nodes, Transform2D::default(), part)
                && let Some([x0, y0, x1, y1]) = node_screen_bounds(node, xf, vp)
            {
                min_x = min_x.min(x0);
                min_y = min_y.min(y0);
                max_x = max_x.max(x1);
                max_y = max_y.max(y1);
            }
        }
        if !min_x.is_finite() {
            continue;
        }
        let env = (enc.progress as f32 * std::f32::consts::PI)
            .sin()
            .clamp(0.0, 1.0);
        let pad = 10.0;
        let rb = bounds(
            point(px(min_x - pad), px(min_y - pad)),
            size(
                px((max_x - min_x + pad * 2.0).max(28.0)),
                px((max_y - min_y + pad * 2.0).max(24.0)),
            ),
        );
        p = p
            .save()
            .fill_color(rgba_hex(enc_hex, 0.07 * env))
            .stroke_color(rgba_hex(enc_hex, 0.88 * env.max(0.25)))
            .line_width(2.2)
            .begin_path()
            .round_rect(rb, px(10.0))
            .fill()
            .stroke();
        if !enc.label.is_empty() {
            let enc_font = format!("600 12px {}", crate::fonts::BOARD_AXIS_FONT);
            p = p
                .font(&enc_font)
                .fill_color(rgba_hex(enc_hex, 0.92 * env.max(0.3)))
                .text_align(CanvasTextAlign::Center)
                .text_baseline(CanvasTextBaseline::Bottom)
                .fill_text(&enc.label, (min_x + max_x) * 0.5, min_y - pad - 4.0);
        }
        p = p.restore();
    }

    for lnk in &eval.active_links {
        let (
            WorldTargetRef::Part {
                entity_id: vid1,
                part: p1,
            },
            WorldTargetRef::Part {
                entity_id: vid2,
                part: p2,
            },
        ) = (&lnk.from, &lnk.to)
        else {
            continue;
        };
        if vid1 != view_id || vid2 != view_id {
            continue;
        }
        let Some((n1, xf1)) = find_node(nodes, Transform2D::default(), p1) else {
            continue;
        };
        let Some((n2, xf2)) = find_node(nodes, Transform2D::default(), p2) else {
            continue;
        };
        let Some(b1) = node_screen_bounds(n1, xf1, vp) else {
            continue;
        };
        let Some(b2) = node_screen_bounds(n2, xf2, vp) else {
            continue;
        };
        let sx = (b1[0] + b1[2]) * 0.5;
        let sy = (b1[1] + b1[3]) * 0.5;
        let tx = (b2[0] + b2[2]) * 0.5;
        let ty = (b2[1] + b2[3]) * 0.5;
        let prog = lnk.progress.clamp(0.0, 1.0) as f32;
        let env = (prog * std::f32::consts::PI).sin().clamp(0.0, 1.0);
        let lnk_hex = lnk.color_hex.unwrap_or(default_enc_hex);
        let col = rgba_hex(lnk_hex, 0.88 * env.max(0.3));
        for &(ax, ay) in &[(sx, sy), (tx, ty)] {
            p = p
                .save()
                .stroke_color(col)
                .line_width(2.2)
                .begin_path()
                .arc(ax, ay, 9.0 + 4.0 * env, 0.0, TAU)
                .stroke()
                .restore();
        }
        if !lnk.arc {
            continue;
        }
        let draw_t = (prog / 0.65).min(1.0);
        let ex = sx + (tx - sx) * draw_t;
        let ey = sy + (ty - sy) * draw_t;
        let cx = (sx + ex) * 0.5;
        let cy = (sy + ey) * 0.5 - ((ex - sx).hypot(ey - sy) * 0.22).clamp(22.0, 56.0);
        p = p
            .save()
            .stroke_color(col)
            .line_width(2.0)
            .line_dash(&[px(5.0), px(4.0)])
            .begin_path()
            .move_to(sx, sy)
            .quadratic_curve_to(point(px(cx), px(cy)), point(px(ex), px(ey)))
            .stroke()
            .line_dash(&[]);
        if draw_t > 0.35 {
            p = draw_arrowhead(p, cx, cy, ex, ey, col, 7.5);
        }
        if !lnk.label.is_empty() && draw_t > 0.45 {
            let lnk_font = format!("600 11px {}", crate::fonts::BOARD_AXIS_FONT);
            p = p
                .font(&lnk_font)
                .fill_color(col)
                .text_align(CanvasTextAlign::Center)
                .text_baseline(CanvasTextBaseline::Bottom)
                .fill_text(&lnk.label, cx, cy - 4.0);
        }
        p = p.restore();
    }

    p
}

#[cfg(test)]
mod label_trace_tests {
    use super::*;
    use crate::reader_state::PlayerState;
    use crate::scene_2d::{LabelRect, clear_label_temporal_cache, label_parts};
    use crate::scene_lowering::{ClipRegion, LowerCtx, RenderPrim, visit_scene_primitives};
    use unicode_width::UnicodeWidthStr;

    /// Agent 友好的任意 `.tutor` 课例 2D 标签 360 帧轨迹回放工具：
    /// 可通过 `TUTORLANG_TRACE_LESSON` / `TUTORLANG_TRACE_FRAMES` / `TUTORLANG_TRACE_OUT` 环境变量指定课例与输出路径。
    #[test]
    fn trace_lesson_2d_label_trajectories() {
        let rel = std::env::var("TUTORLANG_TRACE_LESSON")
            .unwrap_or_else(|_| "lessons/demos/magnetic-field-lorentz.tutor".to_owned());
        let frames: u64 = std::env::var("TUTORLANG_TRACE_FRAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(360);
        let out_path = std::env::var("TUTORLANG_TRACE_OUT")
            .unwrap_or_else(|_| "/tmp/tutorlang_label_trace.jsonl".to_owned());

        let lesson_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(&rel);
        let src = std::fs::read_to_string(&lesson_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", lesson_path.display()));
        let mut st = PlayerState::from_source(&src);

        // 选取第一个非 3D 的 2D 视图
        let view_id = st
            .d2_views
            .iter()
            .find(|(_, v)| !crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree))
            .map(|(k, _)| k.clone())
            .expect("lesson must contain at least one 2D view");

        let body = CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 420.0,
            height: 420.0,
        };
        let dt_ms = 1000.0 / 60.0;
        let default_stroke = SceneColor::rgba(0.15, 0.2, 0.28, 1.0);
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
                let resolved_bounds = resolve_2d_bounds(
                    tree,
                    view_rt.program.bounds,
                    &tutorlang::ViewBounds::default(),
                );
                let vp = MathViewport::from_body(body, resolved_bounds);
                style_scale = vp.style_scale();

                let mut labels = GeometryLabels::new(vp, true, None);
                register_d2_label_obstacles(&mut labels, &tree.nodes, vp, default_stroke);

                let (x_min, y_max) = vp.to_world(body.x, body.y);
                let (x_max, y_min) = vp.to_world(body.x + body.width, body.y + body.height);
                let ctx = LowerCtx {
                    clip: ClipRegion::Rect2D {
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                    },
                    default_stroke,
                    hovered_id: None,
                    active_id: None,
                    arc_steps: 12,
                    emit_labels: true,
                    spotlight: None,
                };
                let mut pending: Vec<(&str, [f64; 2], Option<[f64; 3]>, bool)> = Vec::new();
                visit_scene_primitives(&tree.nodes, ctx, &mut |prim| {
                    if let RenderPrim::Label {
                        world,
                        dir_world,
                        text,
                        interior_solid,
                        ..
                    } = prim
                    {
                        pending.push((text, [world[0], world[1]], dir_world, interior_solid));
                    }
                });

                let view_prefix = tree
                    .nodes
                    .first()
                    .map(|n| n.id.as_str())
                    .unwrap_or(&view_id);
                let label_size = 22.0_f64;
                let index_size = (label_size * 0.78).trunc().max(8.0);
                for (lbl_idx, (lbl, [lx, ly], dir_world, is_interior_solid)) in
                    pending.into_iter().enumerate()
                {
                    if is_interior_solid || lbl.is_empty() {
                        continue;
                    }
                    let (raw_x, raw_y) = vp.to_screen(lx, ly);
                    let width: f64 = label_parts(lbl)
                        .map(|(part, indexed)| {
                            let sz = if indexed { index_size } else { label_size };
                            UnicodeWidthStr::width(part) as f64 * sz * 0.56
                        })
                        .sum::<f64>()
                        .max(12.0)
                        .round();
                    let height = (label_size
                        + if label_parts(lbl).any(|(_, indexed)| indexed) {
                            index_size * 0.5
                        } else {
                            0.0
                        })
                    .round();
                    let unit = vp.style_scale();
                    let x = (f64::from(raw_x) - body.x) / unit;
                    let y = (f64::from(raw_y) - body.y) / unit;
                    let tkey = format!("{view_prefix}:{lbl_idx}:{lbl}");
                    let dir_screen = dir_world.map(|[dx, dy, _]| (dx, -dy));
                    let _ = labels.place_temporal(
                        LabelRect {
                            left: x.round(),
                            top: y.round() - label_size,
                            width,
                            height,
                        },
                        Some(&tkey),
                        dir_screen,
                        now_ms,
                    );
                }
            }
        });

        let meta = tutorlang_trace::TraceMeta {
            lesson: rel.clone(),
            viewport_px: [body.width, body.height],
            style_scale,
            frames,
            dt_ms,
            unit: "px".to_owned(),
        };
        tutorlang_trace::write_jsonl(&out_path, Some(&meta), &events).expect("write trace jsonl");
        let report = tutorlang_trace::analyze_offset_trajectories(&events, Some(meta), 15);
        println!("\n{}", report.to_agent_markdown());
        println!("L2 JSONL: {out_path} ({} events)", events.len());
        assert!(!events.is_empty(), "must record label trajectory events");
    }
}
