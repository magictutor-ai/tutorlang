use std::borrow::Cow;
use std::f64::consts::FRAC_1_SQRT_2;

use tutorlang::{LineStyleKind, NodeGeom, PointStyleKind, SceneColor, SceneNode, Transform2D};

/// 2D / 3D 共享的 统一风格拖拽高亮态（单源真相，消除 `stage.rs` 与 `mesh_builder.rs` 重复定义）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DragVis {
    Static,
    Idle,
    Hovered,
    Active,
}

impl DragVis {
    /// 统一风格可拖拽点外环：`(半径倍率, 透明度)`，跟随图元自身颜色。
    pub(crate) fn point_halo(self) -> Option<(f64, f64)> {
        match self {
            Self::Static => None,
            Self::Idle => Some((2.15, 0.24)),
            Self::Hovered => Some((2.50, 0.34)),
            Self::Active => Some((2.80, 0.44)),
        }
    }

    /// 几何风格线/面轮廓拖拽外描边：`(外扩线宽 px, 透明度)`。
    pub(crate) fn stroke_halo(self) -> Option<(f64, f64)> {
        match self {
            Self::Static | Self::Idle => None,
            Self::Hovered => Some((7.0, 0.24)),
            Self::Active => Some((9.5, 0.36)),
        }
    }
}

/// 无限直线 / 射线降维裁剪边界（2D 视口矩形或 3D 包围盒）。
#[derive(Clone, Copy, Debug)]
pub(crate) enum ClipRegion {
    Rect2D {
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    },
    Box3D([[f64; 2]; 3]),
}

/// `visit_scene_primitives` 降维上下文（不含任何相机旋转角，保证 3D 网格旋转不变性）。
#[derive(Clone, Copy)]
pub(crate) struct LowerCtx<'a> {
    pub(crate) clip: ClipRegion,
    pub(crate) default_stroke: SceneColor,
    pub(crate) hovered_id: Option<&'a str>,
    pub(crate) active_id: Option<&'a str>,
    pub(crate) arc_steps: usize,
    pub(crate) emit_labels: bool,
    /// 可选 `spotlight(*targets)` 聚光上下文：`(目标 node_id 集合, 非目标衰减系数)`。
    pub(crate) spotlight: Option<(&'a std::collections::HashSet<String>, f64)>,
}

/// 延迟三角化的 3D 解析实体与曲面描述（避免在 2D 模式提前三角化浪费算力）。
#[derive(Clone, Copy, Debug)]
pub(crate) enum Solid3DKind<'a> {
    Sphere {
        radius: f64,
    },
    Box3D {
        size: [f64; 3],
    },
    Cylinder {
        base1: [f64; 3],
        base2: [f64; 3],
        radius: f64,
    },
    Cone {
        base: [f64; 3],
        vertex: [f64; 3],
        radius: f64,
    },
    Plane {
        p1: [f64; 3],
        p2: [f64; 3],
        p3: [f64; 3],
    },
    Surface {
        grid: &'a [Vec<[f64; 3]>],
        scalars: Option<&'a [Vec<f64>]>,
        cmap: Option<&'a str>,
    },
    Mesh {
        vertices: &'a [[f64; 3]],
        faces: &'a [Vec<usize>],
    },
}

/// 屏幕/空间混合标注原语（保留 `Angle` 三点语义，2D 绘固定 22px 屏幕弧，3D 绘世界空间扇面/直角框）。
#[derive(Clone, Copy, Debug)]
pub(crate) enum AnnotationKind<'a> {
    Text {
        content: &'a str,
        font_size: f64,
    },
    Tex {
        tex: &'a str,
        font_size: f64,
        draggable: bool,
    },
    Angle {
        a: [f64; 3],
        v: [f64; 3],
        b: [f64; 3],
        marks: u8,
        right_angle: Option<bool>,
        reflex: bool,
    },
}

/// 6 种无损零拷贝原子渲染原语（由 `visit_scene_primitives` 通过回调流式产出）。
pub(crate) enum RenderPrim<'a> {
    Point {
        pos: [f64; 3],
        radius: f64,
        style: PointStyleKind,
        fill: SceneColor,
        stroke: Option<SceneColor>,
        opacity: f64,
        drag_vis: DragVis,
    },
    Circle {
        center: [f64; 3],
        normal: [f64; 3],
        transform: Transform2D,
        radius: f64,
        fill: Option<SceneColor>,
        stroke: Option<SceneColor>,
        stroke_width: f64,
        line_style: LineStyleKind,
        opacity: f64,
        drag_vis: DragVis,
    },
    Polyline {
        pts: Cow<'a, [[f64; 3]]>,
        closed: bool,
        fill: Option<SceneColor>,
        stroke: Option<SceneColor>,
        width: f64,
        line_style: LineStyleKind,
        arrow_end: bool,
        ticks: u8,
        chevrons: u8,
        smooth_2d: bool,
        break_asymptotes: bool,
        fade: tutorlang::PolylineFadeKind,
        opacity: f64,
        drag_vis: DragVis,
    },
    Solid3D {
        kind: Solid3DKind<'a>,
        transform: Transform2D,
        fill: Option<SceneColor>,
        stroke: Option<SceneColor>,
        stroke_width: f64,
        opacity: f64,
    },
    RasterField {
        bounds: [f64; 4],
        width: u32,
        height: u32,
        rgba: &'a [u8],
        opacity: f64,
    },
    Annotation {
        kind: AnnotationKind<'a>,
        pos: [f64; 3],
        color: SceneColor,
        opacity: f64,
    },
    Label {
        world: [f64; 3],
        /// 向量/线段的世界方向 `(dx, dy, dz)`，用于 2D/3D 动态标签锁定单侧法向，避免旋转时在箭头两侧来回翻面。
        dir_world: Option<[f64; 3]>,
        text: &'a str,
        primary_color: SceneColor,
        fill: Option<SceneColor>,
        interior_solid: bool,
        opacity: f64,
    },
}

/// 2D 无限直线 / 射线视口裁剪（Liang-Barsky 参数区间裁剪）。
pub(crate) fn clip_line_or_ray_2d(
    a: [f64; 2],
    b: [f64; 2],
    is_ray: bool,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> Option<([f64; 2], [f64; 2])> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    if dx.hypot(dy) <= 1e-12 {
        return None;
    }
    let mut t0 = if is_ray { 0.0 } else { f64::NEG_INFINITY };
    let mut t1 = f64::INFINITY;
    for (p, q) in [
        (-dx, a[0] - x_min),
        (dx, x_max - a[0]),
        (-dy, a[1] - y_min),
        (dy, y_max - a[1]),
    ] {
        if p.abs() <= 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    if t0 > t1 || !t0.is_finite() || !t1.is_finite() {
        return None;
    }
    Some((
        [a[0] + dx * t0, a[1] + dy * t0],
        [a[0] + dx * t1, a[1] + dy * t1],
    ))
}

/// 3D 无限直线 / 射线与 `box3d` 包围盒的 Slab 参数裁剪。
pub(crate) fn clip_line_or_ray_3d(
    a: [f64; 3],
    b: [f64; 3],
    is_ray: bool,
    bounds: [[f64; 2]; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() <= 1e-12 {
        return None;
    }
    let mut t0 = if is_ray { 0.0 } else { f64::NEG_INFINITY };
    let mut t1 = f64::INFINITY;
    for axis in 0..3 {
        let da = d[axis];
        if da.abs() <= 1e-12 {
            if a[axis] < bounds[axis][0] || a[axis] > bounds[axis][1] {
                return None;
            }
        } else {
            let inv = 1.0 / da;
            let mut ta = (bounds[axis][0] - a[axis]) * inv;
            let mut tb = (bounds[axis][1] - a[axis]) * inv;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
        }
    }
    if t0 > t1 || !t0.is_finite() || !t1.is_finite() {
        return None;
    }
    Some((
        [a[0] + d[0] * t0, a[1] + d[1] * t0, a[2] + d[2] * t0],
        [a[0] + d[0] * t1, a[1] + d[1] * t1, a[2] + d[2] * t1],
    ))
}

fn is_identity_transform(xf: &Transform2D) -> bool {
    xf.x.abs() <= 1e-12
        && xf.y.abs() <= 1e-12
        && xf.z.abs() <= 1e-12
        && xf.rot_deg.abs() <= 1e-12
        && (xf.scale_x - 1.0).abs() <= 1e-12
        && (xf.scale_y - 1.0).abs() <= 1e-12
}

/// 唯一穷举降维入口：递归展开 `Group`、合成 `Transform2D` 与 `DragVis`，流式产出 6 种无损原语。
/// 禁止使用 `_ => {}`，新增任何 `NodeGeom` 变体时由编译器强制在此处补齐降维规则。
pub(crate) fn visit_scene_primitives<'a>(
    nodes: &'a [SceneNode],
    ctx: LowerCtx<'_>,
    emit: &mut impl FnMut(RenderPrim<'a>),
) {
    fn walk<'a>(
        nodes: &'a [SceneNode],
        parent: &Transform2D,
        parent_op: f64,
        inherited_drag: Option<&'a str>,
        in_spotlight: bool,
        ctx: LowerCtx<'_>,
        emit: &mut impl FnMut(RenderPrim<'a>),
    ) {
        for node in nodes {
            let is_group = matches!(node.geom, NodeGeom::Group { .. });
            let node_focused = in_spotlight
                || ctx
                    .spotlight
                    .is_none_or(|(targets, _)| targets.is_empty() || targets.contains(&node.id));
            let spotlight_mul = if !is_group && !node_focused {
                ctx.spotlight.map_or(1.0, |(_, dim_mul)| dim_mul)
            } else {
                1.0
            };
            let op = (parent_op * node.opacity * spotlight_mul).clamp(0.0, 1.0);
            if op <= 0.01 {
                continue;
            }
            let xf = parent.compose(&node.transform);
            let drag_owner = if node.drag.is_some() {
                Some(node.id.as_str())
            } else {
                inherited_drag
            };
            let drag_vis = match drag_owner {
                None => DragVis::Static,
                Some(id) if ctx.active_id == Some(id) => DragVis::Active,
                Some(id) if ctx.hovered_id == Some(id) => DragVis::Hovered,
                Some(_) => DragVis::Idle,
            };
            let origin = xf.local_to_global_3d([0.0, 0.0, 0.0]);
            let primary_color = if matches!(node.geom, NodeGeom::Point { .. }) {
                node.fill.or(node.stroke).unwrap_or(ctx.default_stroke)
            } else {
                node.stroke.or(node.fill).unwrap_or(ctx.default_stroke)
            };
            let mut label_world: Option<[f64; 3]> = None;
            let mut label_dir_world: Option<[f64; 3]> = None;
            let mut interior_solid = false;

            match &node.geom {
                NodeGeom::Group { children } => {
                    walk(children, &xf, op, drag_owner, node_focused, ctx, emit);
                    continue;
                }
                NodeGeom::Point {
                    radius,
                    point_style,
                    ..
                } => {
                    emit(RenderPrim::Point {
                        pos: origin,
                        radius: *radius,
                        style: *point_style,
                        fill: node.fill.unwrap_or(ctx.default_stroke),
                        stroke: node.stroke,
                        opacity: op,
                        drag_vis,
                    });
                    label_world = Some([origin[0], origin[1], origin[2]]);
                }
                NodeGeom::Circle {
                    radius,
                    stroke_width,
                    line_style,
                    normal,
                } => {
                    let is_solid = node.fill.is_some_and(|f| f.a > 0.5);
                    emit(RenderPrim::Circle {
                        center: origin,
                        normal: *normal,
                        transform: xf,
                        radius: *radius,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: *stroke_width,
                        line_style: *line_style,
                        opacity: op,
                        drag_vis,
                    });
                    interior_solid = is_solid;
                    label_world = Some(if is_solid {
                        origin
                    } else {
                        let diag = radius.abs() * FRAC_1_SQRT_2;
                        [origin[0] + diag, origin[1] + diag, origin[2]]
                    });
                }
                NodeGeom::Segment {
                    p1,
                    p2,
                    width,
                    arrow,
                    line_style,
                    ticks,
                    chevrons,
                } => {
                    let w1 = xf.local_to_global_3d(*p1);
                    let w2 = xf.local_to_global_3d(*p2);
                    emit(RenderPrim::Polyline {
                        pts: Cow::Owned(vec![w1, w2]),
                        closed: false,
                        fill: None,
                        stroke: Some(node.stroke.unwrap_or(ctx.default_stroke)),
                        width: *width,
                        line_style: *line_style,
                        arrow_end: *arrow,
                        ticks: *ticks,
                        chevrons: *chevrons,
                        smooth_2d: false,
                        break_asymptotes: false,
                        fade: tutorlang::PolylineFadeKind::None,
                        opacity: op,
                        drag_vis,
                    });
                    label_world = Some([
                        (w1[0] + w2[0]) * 0.5,
                        (w1[1] + w2[1]) * 0.5,
                        (w1[2] + w2[2]) * 0.5,
                    ]);
                    let ddx = w2[0] - w1[0];
                    let ddy = w2[1] - w1[1];
                    let ddz = w2[2] - w1[2];
                    if (ddx * ddx + ddy * ddy + ddz * ddz).sqrt() > 1e-6 {
                        label_dir_world = Some([ddx, ddy, ddz]);
                    }
                }
                NodeGeom::Line {
                    p1,
                    p2,
                    width,
                    line_style,
                } => {
                    let w1 = xf.local_to_global_3d(*p1);
                    let w2 = xf.local_to_global_3d(*p2);
                    let clipped = match ctx.clip {
                        ClipRegion::Rect2D {
                            x_min,
                            x_max,
                            y_min,
                            y_max,
                        } => clip_line_or_ray_2d(
                            [w1[0], w1[1]],
                            [w2[0], w2[1]],
                            false,
                            x_min,
                            x_max,
                            y_min,
                            y_max,
                        )
                        .map(|(ca, cb)| ([ca[0], ca[1], w1[2]], [cb[0], cb[1], w2[2]])),
                        ClipRegion::Box3D(bounds) => clip_line_or_ray_3d(w1, w2, false, bounds),
                    };
                    if let Some((ca, cb)) = clipped {
                        emit(RenderPrim::Polyline {
                            pts: Cow::Owned(vec![ca, cb]),
                            closed: false,
                            fill: None,
                            stroke: Some(node.stroke.unwrap_or(ctx.default_stroke)),
                            width: *width,
                            line_style: *line_style,
                            arrow_end: false,
                            ticks: 0,
                            chevrons: 0,
                            smooth_2d: false,
                            break_asymptotes: false,
                            fade: tutorlang::PolylineFadeKind::None,
                            opacity: op,
                            drag_vis,
                        });
                        label_world = Some([
                            (ca[0] + cb[0]) * 0.5,
                            (ca[1] + cb[1]) * 0.5,
                            (ca[2] + cb[2]) * 0.5,
                        ]);
                        let ddx = cb[0] - ca[0];
                        let ddy = cb[1] - ca[1];
                        let ddz = cb[2] - ca[2];
                        if (ddx * ddx + ddy * ddy + ddz * ddz).sqrt() > 1e-6 {
                            label_dir_world = Some([ddx, ddy, ddz]);
                        }
                    }
                }
                NodeGeom::Ray {
                    origin: r_orig,
                    through,
                    width,
                    line_style,
                } => {
                    let w1 = xf.local_to_global_3d(*r_orig);
                    let w2 = xf.local_to_global_3d(*through);
                    let clipped = match ctx.clip {
                        ClipRegion::Rect2D {
                            x_min,
                            x_max,
                            y_min,
                            y_max,
                        } => clip_line_or_ray_2d(
                            [w1[0], w1[1]],
                            [w2[0], w2[1]],
                            true,
                            x_min,
                            x_max,
                            y_min,
                            y_max,
                        )
                        .map(|(ca, cb)| ([ca[0], ca[1], w1[2]], [cb[0], cb[1], w2[2]])),
                        ClipRegion::Box3D(bounds) => clip_line_or_ray_3d(w1, w2, true, bounds),
                    };
                    if let Some((ca, cb)) = clipped {
                        emit(RenderPrim::Polyline {
                            pts: Cow::Owned(vec![ca, cb]),
                            closed: false,
                            fill: None,
                            stroke: Some(node.stroke.unwrap_or(ctx.default_stroke)),
                            width: *width,
                            line_style: *line_style,
                            arrow_end: false,
                            ticks: 0,
                            chevrons: 0,
                            smooth_2d: false,
                            break_asymptotes: false,
                            fade: tutorlang::PolylineFadeKind::None,
                            opacity: op,
                            drag_vis,
                        });
                        label_world = Some([
                            (ca[0] + cb[0]) * 0.5,
                            (ca[1] + cb[1]) * 0.5,
                            (ca[2] + cb[2]) * 0.5,
                        ]);
                        let ddx = cb[0] - ca[0];
                        let ddy = cb[1] - ca[1];
                        let ddz = cb[2] - ca[2];
                        if (ddx * ddx + ddy * ddy + ddz * ddz).sqrt() > 1e-6 {
                            label_dir_world = Some([ddx, ddy, ddz]);
                        }
                    }
                }
                NodeGeom::Rect {
                    width,
                    height,
                    stroke_width,
                    line_style,
                    normal,
                    rx: _,
                } => {
                    let (corners, center) = if matches!(ctx.clip, ClipRegion::Box3D(_))
                        || normal[0].abs() > 1e-6
                        || normal[1].abs() > 1e-6
                    {
                        let len =
                            (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                                .sqrt();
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
                        let u_raw = [
                            ref_v[1] * n[2] - ref_v[2] * n[1],
                            ref_v[2] * n[0] - ref_v[0] * n[2],
                            ref_v[0] * n[1] - ref_v[1] * n[0],
                        ];
                        let ul = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2])
                            .sqrt()
                            .max(1e-9);
                        let u = [u_raw[0] / ul, u_raw[1] / ul, u_raw[2] / ul];
                        let v = [
                            n[1] * u[2] - n[2] * u[1],
                            n[2] * u[0] - n[0] * u[2],
                            n[0] * u[1] - n[1] * u[0],
                        ];
                        let (hw, hh) = (width.abs() * 0.5, height.abs() * 0.5);
                        let pt = |su: f64, sv: f64| {
                            xf.local_to_global_3d([
                                u[0] * su + v[0] * sv,
                                u[1] * su + v[1] * sv,
                                u[2] * su + v[2] * sv,
                            ])
                        };
                        (
                            vec![pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)],
                            origin,
                        )
                    } else {
                        let (hw, hh) = (width.abs() * 0.5, height.abs() * 0.5);
                        (
                            vec![
                                xf.local_to_global_3d([-hw, -hh, 0.0]),
                                xf.local_to_global_3d([hw, -hh, 0.0]),
                                xf.local_to_global_3d([hw, hh, 0.0]),
                                xf.local_to_global_3d([-hw, hh, 0.0]),
                            ],
                            origin,
                        )
                    };
                    emit(RenderPrim::Polyline {
                        pts: Cow::Owned(corners),
                        closed: true,
                        fill: node.fill,
                        stroke: node.stroke,
                        width: *stroke_width,
                        line_style: *line_style,
                        arrow_end: false,
                        ticks: 0,
                        chevrons: 0,
                        smooth_2d: false,
                        break_asymptotes: false,
                        fade: tutorlang::PolylineFadeKind::None,
                        opacity: op,
                        drag_vis,
                    });
                    interior_solid = node.fill.is_some_and(|f| f.a > 0.5);
                    label_world = Some(center);
                }
                NodeGeom::Polygon {
                    points,
                    stroke_width,
                    line_style,
                    ..
                } if points.len() >= 3 => {
                    let pts: Cow<'a, [[f64; 3]]> = if is_identity_transform(&xf) {
                        Cow::Borrowed(points.as_slice())
                    } else {
                        Cow::Owned(points.iter().map(|&p| xf.local_to_global_3d(p)).collect())
                    };
                    let n = pts.len() as f64;
                    let mut sum = [0.0; 3];
                    for p in pts.iter() {
                        sum[0] += p[0];
                        sum[1] += p[1];
                        sum[2] += p[2];
                    }
                    emit(RenderPrim::Polyline {
                        pts,
                        closed: true,
                        fill: node.fill,
                        stroke: if *stroke_width > 0.0 {
                            Some(node.stroke.unwrap_or(ctx.default_stroke))
                        } else {
                            None
                        },
                        width: *stroke_width,
                        line_style: *line_style,
                        arrow_end: false,
                        ticks: 0,
                        chevrons: 0,
                        smooth_2d: false,
                        break_asymptotes: false,
                        fade: tutorlang::PolylineFadeKind::None,
                        opacity: op,
                        drag_vis,
                    });
                    interior_solid = node.fill.is_some_and(|f| f.a > 0.5);
                    label_world = Some([sum[0] / n, sum[1] / n, sum[2] / n]);
                }
                NodeGeom::Polygon { .. } => {}
                NodeGeom::Polyline {
                    points,
                    stroke_width,
                    line_style,
                    fade,
                } if points.len() >= 2 => {
                    let pts: Cow<'a, [[f64; 3]]> = if is_identity_transform(&xf) {
                        Cow::Borrowed(points.as_slice())
                    } else {
                        Cow::Owned(points.iter().map(|&p| xf.local_to_global_3d(p)).collect())
                    };
                    let mid = pts[pts.len() / 2];
                    emit(RenderPrim::Polyline {
                        pts,
                        closed: false,
                        fill: None,
                        stroke: Some(node.stroke.unwrap_or(ctx.default_stroke)),
                        width: *stroke_width,
                        line_style: *line_style,
                        arrow_end: false,
                        ticks: 0,
                        chevrons: 0,
                        smooth_2d: true,
                        break_asymptotes: true,
                        fade: *fade,
                        opacity: op,
                        drag_vis,
                    });
                    label_world = Some(mid);
                }
                NodeGeom::Polyline { .. } => {}
                NodeGeom::Arc {
                    radius,
                    start_rad,
                    end_rad,
                    sector,
                    stroke_width,
                } => {
                    let steps = ctx.arc_steps.max(8);
                    let mut pts = Vec::with_capacity(steps + 2);
                    if *sector {
                        pts.push(origin);
                    }
                    for i in 0..=steps {
                        let ang = start_rad + (end_rad - start_rad) * (i as f64 / steps as f64);
                        pts.push(xf.local_to_global_3d([
                            radius * ang.cos(),
                            radius * ang.sin(),
                            0.0,
                        ]));
                    }
                    let mid_ang = (start_rad + end_rad) * 0.5;
                    let anchor = xf.local_to_global_3d([
                        radius * mid_ang.cos(),
                        radius * mid_ang.sin(),
                        0.0,
                    ]);
                    emit(RenderPrim::Polyline {
                        pts: Cow::Owned(pts),
                        closed: *sector,
                        fill: if *sector { node.fill } else { None },
                        stroke: Some(node.stroke.unwrap_or(ctx.default_stroke)),
                        width: *stroke_width,
                        line_style: LineStyleKind::Solid,
                        arrow_end: false,
                        ticks: 0,
                        chevrons: 0,
                        smooth_2d: false,
                        break_asymptotes: false,
                        fade: tutorlang::PolylineFadeKind::None,
                        opacity: op,
                        drag_vis,
                    });
                    label_world = Some(anchor);
                }
                NodeGeom::Angle {
                    points,
                    marks,
                    right_angle,
                    reflex,
                } => {
                    let a = xf.local_to_global_3d(points[0]);
                    let v = xf.local_to_global_3d(points[1]);
                    let b = xf.local_to_global_3d(points[2]);
                    emit(RenderPrim::Annotation {
                        kind: AnnotationKind::Angle {
                            a,
                            v,
                            b,
                            marks: *marks,
                            right_angle: *right_angle,
                            reflex: *reflex,
                        },
                        pos: v,
                        color: primary_color,
                        opacity: op,
                    });
                    label_world = Some(v);
                }
                NodeGeom::Text { content, font_size } => {
                    emit(RenderPrim::Annotation {
                        kind: AnnotationKind::Text {
                            content: content.as_str(),
                            font_size: *font_size,
                        },
                        pos: origin,
                        color: node.fill.or(node.stroke).unwrap_or(ctx.default_stroke),
                        opacity: op,
                    });
                }
                NodeGeom::Field {
                    bounds,
                    width,
                    height,
                    rgba,
                    ..
                } => {
                    if *width > 0 && *height > 0 && !rgba.is_empty() {
                        emit(RenderPrim::RasterField {
                            bounds: *bounds,
                            width: *width,
                            height: *height,
                            rgba: rgba.as_slice(),
                            opacity: op,
                        });
                    }
                }
                NodeGeom::BodyProjection { .. }
                | NodeGeom::GraphProjection { .. }
                | NodeGeom::FieldProjection { .. }
                | NodeGeom::ParticleProjection { .. } => {}
                NodeGeom::TexGroup { tex, font_size, .. } => {
                    emit(RenderPrim::Annotation {
                        kind: AnnotationKind::Tex {
                            tex: tex.as_str(),
                            font_size: *font_size,
                            draggable: node.drag.is_some(),
                        },
                        pos: origin,
                        color: node.fill.or(node.stroke).unwrap_or(ctx.default_stroke),
                        opacity: op,
                    });
                }
                NodeGeom::Sphere { radius } => {
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Sphere { radius: *radius },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.5,
                        opacity: op,
                    });
                    label_world = Some(origin);
                }
                NodeGeom::Box3D { size } => {
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Box3D { size: *size },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.8,
                        opacity: op,
                    });
                    label_world = Some(origin);
                }
                NodeGeom::Cylinder {
                    base1,
                    base2,
                    radius,
                } => {
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Cylinder {
                            base1: *base1,
                            base2: *base2,
                            radius: *radius,
                        },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.5,
                        opacity: op,
                    });
                    label_world = Some(origin);
                }
                NodeGeom::Cone {
                    base,
                    vertex,
                    radius,
                } => {
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Cone {
                            base: *base,
                            vertex: *vertex,
                            radius: *radius,
                        },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.5,
                        opacity: op,
                    });
                    label_world = Some(origin);
                }
                NodeGeom::Plane { p1, p2, p3 } => {
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Plane {
                            p1: *p1,
                            p2: *p2,
                            p3: *p3,
                        },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.2,
                        opacity: op,
                    });
                    label_world = Some(origin);
                }
                NodeGeom::Surface {
                    grid,
                    scalars,
                    cmap,
                    ..
                } if grid.len() >= 2 && grid[0].len() >= 2 => {
                    let mid_row = &grid[grid.len() / 2];
                    let anchor = xf.local_to_global_3d(mid_row[mid_row.len() / 2]);
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Surface {
                            grid: grid.as_slice(),
                            scalars: scalars.as_deref(),
                            cmap: cmap.as_deref(),
                        },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: 1.2,
                        opacity: op,
                    });
                    label_world = Some(anchor);
                }
                NodeGeom::Surface { .. } => {}
                NodeGeom::Mesh {
                    vertices,
                    faces,
                    stroke_width,
                } if !vertices.is_empty() && !faces.is_empty() => {
                    let n = vertices.len() as f64;
                    let mut sum = [0.0; 3];
                    for &p in vertices {
                        let wp = xf.local_to_global_3d(p);
                        sum[0] += wp[0];
                        sum[1] += wp[1];
                        sum[2] += wp[2];
                    }
                    emit(RenderPrim::Solid3D {
                        kind: Solid3DKind::Mesh {
                            vertices: vertices.as_slice(),
                            faces: faces.as_slice(),
                        },
                        transform: xf,
                        fill: node.fill,
                        stroke: node.stroke,
                        stroke_width: *stroke_width,
                        opacity: op,
                    });
                    label_world = Some([sum[0] / n, sum[1] / n, sum[2] / n]);
                }
                NodeGeom::Mesh { .. } => {}
            }

            if ctx.emit_labels
                && let Some(text) = node.label.as_deref().filter(|s| !s.is_empty())
                && let Some(world) = label_world
            {
                emit(RenderPrim::Label {
                    world,
                    dir_world: label_dir_world,
                    text,
                    primary_color,
                    fill: node.fill,
                    interior_solid,
                    opacity: op,
                });
            }
        }
    }

    walk(nodes, &Transform2D::default(), 1.0, None, false, ctx, emit);
}
