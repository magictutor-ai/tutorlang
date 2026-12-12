//! 2D 画板的世界坐标变换、坐标层与几何标记。绘制和交互共用同一视口。

use std::f64::consts::PI;

use nsh_core::{
    canvas::{CanvasTextAlign, CanvasTextBaseline, LineCap, LineJoin},
    prelude::*,
};
use tutorlang::{CanvasCardAxisOptions, CanvasRect, ColorRgba, LOGICAL_BOARD_SIZE};

use crate::color::{hsla_from_rgba, rgba_hex};
use crate::fonts::BOARD_AXIS_FONT;

#[derive(Clone, Copy, Debug)]
pub(super) struct MathViewport {
    pub(super) body: CanvasRect,
    cx: f64,
    cy: f64,
    pub(super) scale: f64,
    pub(super) scale_x: f64,
    pub(super) scale_y: f64,
}

impl MathViewport {
    /// 严格 1:1 等比 2D 视口（保证所有几何图形、圆、角度与空间物理仿真在任意窗口宽度下零畸变）。
    pub(super) fn from_body(body: CanvasRect, bounds: [f64; 4]) -> Self {
        Self::from_body_with_anisotropic(body, bounds, false)
    }

    /// 按视图语义自动选择等比或独立轴比例：
    /// 仅当显式声明了 `x` 与 `y` 范围、纵横比失配超过 2.2x、且场景不含空间物理仿真或圆/角/多边形（纯数据图表如 `I(y)` / `(V, P)` / `(F, k)`）时启用独立 `(scale_x, scale_y)`。
    pub(super) fn from_body_for_view(
        body: CanvasRect,
        bounds: [f64; 4],
        tree: &tutorlang::SceneTree,
        vb: &tutorlang::ViewBounds,
    ) -> Self {
        let allow_aniso =
            vb.x.is_some() && vb.y.is_some() && !scene_tree_requires_isotropic_2d(&tree.nodes);
        Self::from_body_with_anisotropic(body, bounds, allow_aniso)
    }

    pub(super) fn from_body_with_anisotropic(
        body: CanvasRect,
        bounds: [f64; 4],
        allow_anisotropic: bool,
    ) -> Self {
        let [xmin, xmax, ymin, ymax] = bounds;
        let span_x = (xmax - xmin).abs().max(1e-3);
        let span_y = (ymax - ymin).abs().max(1e-3);
        let raw_sx = body.width / span_x;
        let raw_sy = body.height / span_y;
        let aspect_mismatch = (raw_sx / raw_sy).max(raw_sy / raw_sx);
        let (scale_x, scale_y) = if allow_anisotropic && aspect_mismatch > 2.2 {
            (raw_sx * 0.92, raw_sy * 0.96)
        } else {
            let iso = raw_sx.min(raw_sy);
            (iso, iso)
        };
        Self {
            body,
            cx: body.x + body.width * 0.5 - (xmin + xmax) * 0.5 * scale_x,
            cy: body.y + body.height * 0.5 + (ymin + ymax) * 0.5 * scale_y,
            scale: scale_x.min(scale_y),
            scale_x,
            scale_y,
        }
    }

    pub(super) fn to_screen(self, x: f64, y: f64) -> (f32, f32) {
        (
            (self.cx + x * self.scale_x) as f32,
            (self.cy - y * self.scale_y) as f32,
        )
    }

    pub(super) fn to_world(self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.cx) / self.scale_x, (self.cy - y) / self.scale_y)
    }

    pub(super) fn style_scale(self) -> f64 {
        let [width, height] = LOGICAL_BOARD_SIZE;
        (self.body.width / width).min(self.body.height / height)
    }

    /// 向外取整至画板逻辑像素，覆盖图元抗锯齿后的边缘。

    pub(super) fn visible_bounds(self) -> [f64; 4] {
        let (left, top) = self.to_world(self.body.x, self.body.y);
        let (right, bottom) = self.to_world(
            self.body.x + self.body.width,
            self.body.y + self.body.height,
        );
        [left, right, bottom, top]
    }

    fn snap(self, screen: f64, start: f64) -> f64 {
        let unit = self.style_scale();
        start + (((screen - start) / unit + 1e-9).floor() + 0.5) * unit
    }
}

pub(super) fn view_allows_anisotropic_2d(
    tree: &tutorlang::SceneTree,
    vb: &tutorlang::ViewBounds,
) -> bool {
    vb.x.is_some() && vb.y.is_some() && !scene_tree_requires_isotropic_2d(&tree.nodes)
}

fn scene_tree_requires_isotropic_2d(nodes: &[tutorlang::SceneNode]) -> bool {
    use tutorlang::NodeGeom;
    nodes.iter().any(|n| match &n.geom {
        NodeGeom::BodyProjection { .. }
        | NodeGeom::GraphProjection { .. }
        | NodeGeom::FieldProjection { .. }
        | NodeGeom::ParticleProjection { .. }
        | NodeGeom::Circle { .. }
        | NodeGeom::Arc { .. }
        | NodeGeom::Angle { .. } => true,
        NodeGeom::Polygon { is_data_band, .. } => !is_data_band,
        NodeGeom::Group { children } => scene_tree_requires_isotropic_2d(children),
        _ => false,
    })
}

const LABEL_GAP: f64 = 3.0;
const LABEL_EDGE_EPSILON: f64 = 1e-6;

#[derive(Clone, Copy)]
pub(crate) struct LabelRect {
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
}

impl LabelRect {
    fn overlaps(self, other: Self, gap: f64) -> bool {
        self.left < other.left + other.width + gap
            && other.left < self.left + self.width + gap
            && self.top < other.top + other.height + gap
            && other.top < self.top + self.height + gap
    }

    fn distance_to(self, (x, y): (f64, f64)) -> f64 {
        (x - x.clamp(self.left, self.left + self.width))
            .hypot(y - y.clamp(self.top, self.top + self.height))
    }

    fn probe(self, half_width: f64) -> Self {
        let padding = LABEL_GAP + half_width;
        Self {
            left: (self.left - padding).floor(),
            top: (self.top - padding).floor(),
            width: (self.width + 2.0 * padding).ceil(),
            height: (self.height + 2.0 * padding).ceil(),
        }
    }

    #[inline]
    fn intersects_line(self, start: (f64, f64), end: (f64, f64)) -> bool {
        let edge = LABEL_EDGE_EPSILON;
        let min_x = self.left + edge;
        let max_x = self.left + self.width - edge;
        let min_y = self.top + edge;
        let max_y = self.top + self.height - edge;
        if start.0.max(end.0) < min_x
            || start.0.min(end.0) > max_x
            || start.1.max(end.1) < min_y
            || start.1.min(end.1) > max_y
        {
            return false;
        }
        let mut low = 0.0_f64;
        let mut high = 1.0_f64;
        let dx = end.0 - start.0;
        if dx.abs() <= f64::EPSILON {
            if start.0 < min_x || start.0 > max_x {
                return false;
            }
        } else {
            let t0 = (min_x - start.0) / dx;
            let t1 = (max_x - start.0) / dx;
            low = low.max(t0.min(t1));
            high = high.min(t0.max(t1));
            if low > high {
                return false;
            }
        }
        let dy = end.1 - start.1;
        if dy.abs() <= f64::EPSILON {
            if start.1 < min_y || start.1 > max_y {
                return false;
            }
        } else {
            let t0 = (min_y - start.1) / dy;
            let t1 = (max_y - start.1) / dy;
            low = low.max(t0.min(t1));
            high = high.min(t0.max(t1));
        }
        low <= high
    }
}

struct PolygonObstacle {
    vertices: Vec<(f64, f64)>,
    aabb: (f64, f64, f64, f64), // (min_x, max_x, min_y, max_y) 广相快速剔除
    half_width: f64,
    filled: bool,
}

impl PolygonObstacle {
    fn new(vertices: Vec<(f64, f64)>, half_width: f64, filled: bool) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &(x, y) in &vertices {
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        Self {
            vertices,
            aabb: (min_x, max_x, min_y, max_y),
            half_width,
            filled,
        }
    }

    fn intersects(&self, rect: LabelRect) -> bool {
        let (min_x, max_x, min_y, max_y) = self.aabb;
        if rect.left + rect.width < min_x
            || rect.left > max_x
            || rect.top + rect.height < min_y
            || rect.top > max_y
        {
            return false;
        }
        let edges = || {
            self.vertices
                .iter()
                .copied()
                .zip(self.vertices.iter().copied().cycle().skip(1))
        };
        if edges().any(|(a, b)| rect.intersects_line(a, b)) {
            return true;
        }
        if !self.filled {
            return false;
        }
        // 检查内部的点，避免把只贴边的填充图形算成相交。
        let (x, y) = (rect.left + rect.width * 0.5, rect.top + rect.height * 0.5);
        edges()
            .filter(|&((ax, ay), (bx, by))| {
                (ay > y) != (by > y) && x < ax + (bx - ax) * (y - ay) / (by - ay)
            })
            .count()
            % 2
            != 0
    }
}

struct LineObstacle {
    start: (f64, f64),
    end: (f64, f64),
    half_width: f64,
    head: Option<PolygonObstacle>,
}

impl LineObstacle {
    #[inline]
    fn intersects(&self, rect: LabelRect) -> bool {
        // 先做 O(1) AABB 粗筛，跳过 95%+ 远离当前候选标签框的曲线短段（避免每段调用 floor/ceil）
        if self.head.is_none() {
            let pad = LABEL_GAP + self.half_width + 1.0;
            if self.start.0.max(self.end.0) < rect.left - pad
                || self.start.0.min(self.end.0) > rect.left + rect.width + pad
                || self.start.1.max(self.end.1) < rect.top - pad
                || self.start.1.min(self.end.1) > rect.top + rect.height + pad
            {
                return false;
            }
        }
        let probe = rect.probe(self.half_width);
        probe.intersects_line(self.start, self.end)
            || self
                .head
                .as_ref()
                .is_some_and(|head| head.intersects(probe) || self.stroke_intersects(probe))
    }

    fn stroke_intersects(&self, rect: LabelRect) -> bool {
        let radius = self.half_width - LABEL_EDGE_EPSILON;
        if rect.distance_to(self.start) < radius || rect.distance_to(self.end) < radius {
            return true;
        }

        // 线身的圆形笔触与矩形的最近点可能落在矩形角上。
        let (ax, ay) = self.start;
        let (dx, dy) = (self.end.0 - ax, self.end.1 - ay);
        let length_sq = dx * dx + dy * dy;
        if length_sq == 0.0 {
            return false;
        }
        [rect.left, rect.left + rect.width].into_iter().any(|x| {
            [rect.top, rect.top + rect.height].into_iter().any(|y| {
                let offset = ((x - ax) * dx + (y - ay) * dy) / length_sq;
                (0.0..=1.0).contains(&offset)
                    && (x - ax - offset * dx).hypot(y - ay - offset * dy) < radius
            })
        })
    }
}

/// 每块板先收集全部可见障碍物，再按绘制顺序布置标签。
pub(super) struct GeometryLabels {
    viewport: MathViewport,
    axes: [bool; 2],
    /// 已落位的前景文字标签 `(rect, depth_opt)`：2D 为 `None`，3D 为相机深度 `Some(depth)`。
    occupied: Vec<(LabelRect, Option<f64>)>,
    /// 3D 同深度避让阈值（深度差超过该值的前景标签只产生遮挡淡出，不触发后景位置躲闪）。
    depth_gate: f64,
    /// 坐标轴刻度数字框（软障碍：静态首帧避让，动态连续动画期不触发跨象限翻跳）。
    ticks: Vec<LabelRect>,
    /// 前景线段障碍 `(line, depth_opt)`：2D 为 `None`，3D 为线段中点深度 `Some(depth)`。
    lines: Vec<(LineObstacle, Option<f64>)>,
    /// 前景点障碍 `(center, radius, depth_opt)`：2D 为 `None`，3D 为点深度 `Some(depth)`。
    points: Vec<((f64, f64), f64, Option<f64>)>,
    polygons: Vec<PolygonObstacle>,
}

impl GeometryLabels {
    pub(super) fn new(
        viewport: MathViewport,
        axes: bool,
        options: Option<&CanvasCardAxisOptions>,
    ) -> Self {
        let show_x = options
            .and_then(|opts| opts.x.as_ref())
            .and_then(|x| x.visible)
            .unwrap_or(axes);
        let show_y = options
            .and_then(|opts| opts.y.as_ref())
            .and_then(|y| y.visible)
            .unwrap_or(axes);
        let mut labels = Self {
            viewport,
            axes: [show_x, show_y],
            occupied: Vec::new(),
            depth_gate: f64::INFINITY,
            ticks: Vec::new(),
            lines: Vec::new(),
            points: Vec::new(),
            polygons: Vec::new(),
        };
        labels.reserve_axis_ticks(options);
        labels
    }

    pub(crate) fn set_depth_gate(&mut self, gate: f64) {
        self.depth_gate = gate;
    }

    /// 将可见坐标轴刻度数字的文字框登记到障碍物集合中，避免图元标签与刻度数字重叠。
    fn reserve_axis_ticks(&mut self, options: Option<&CanvasCardAxisOptions>) {
        let [show_x, show_y] = self.axes;
        if !show_x && !show_y {
            return;
        }
        let viewport = self.viewport;
        let [xmin, xmax, ymin, ymax] = viewport.visible_bounds();
        let x_visible = show_x && ymin <= 0.0 && ymax >= 0.0;
        let y_visible = show_y && xmin <= 0.0 && xmax >= 0.0;
        if !x_visible && !y_visible {
            return;
        }
        let unit = viewport.style_scale();
        let left = viewport.body.x;
        let top = viewport.body.y;
        let right = left + viewport.body.width;
        let bottom = top + viewport.body.height;
        let origin_y = viewport.cy;
        let auto_step = axis_step(viewport.scale / unit);
        let x_options = options.and_then(|opts| opts.x.as_ref());
        let y_options = options.and_then(|opts| opts.y.as_ref());
        let x_step = x_options.and_then(|axis| axis.step).unwrap_or(auto_step);
        let y_step = y_options.and_then(|axis| axis.step).unwrap_or(auto_step);
        let font_size =
            crate::fonts::clamp_logical_font_size(21.0, unit, crate::fonts::BOARD_MIN_FONT_PT);
        // 刻度多为 ASCII 数字与负号，纯几何宽度估算避免依赖文本引擎上下文并留出轻微安全边距
        let estimate_tick_width =
            |text: &str| (text.chars().count() as f64 * font_size * 0.62).ceil();

        if x_visible && x_options.and_then(|axis| axis.show_numbers).unwrap_or(true) {
            let suffix = x_options
                .and_then(|axis| axis.unit_label.as_deref())
                .unwrap_or_default();
            for (k, value) in ticks(xmin, xmax, x_step) {
                let x = viewport.cx + value * viewport.scale;
                if x < left - 2.0 * unit || x > right + 2.0 * unit {
                    continue;
                }
                let label = format!("{}{suffix}", number_text(value, 5));
                let w_logical = estimate_tick_width(&label);
                let mut tx = if k == 0 && y_visible {
                    ((x - left) / unit - 6.0 - w_logical).trunc()
                } else {
                    ((x - left) / unit - w_logical * 0.5).trunc()
                };
                let max_x = (viewport.body.width / unit - (w_logical + 2.0)).max(0.0);
                tx = tx.clamp(2.0, max_x);
                let ty = ((origin_y - top) / unit + font_size + 3.0).trunc();
                self.ticks.push(LabelRect {
                    left: tx,
                    top: ty - font_size,
                    width: w_logical,
                    height: font_size,
                });
            }
        }
        if y_visible && y_options.and_then(|axis| axis.show_numbers).unwrap_or(true) {
            let suffix = y_options
                .and_then(|axis| axis.unit_label.as_deref())
                .unwrap_or_default();
            let max_y = viewport.body.height / unit - 4.0;
            for (k, value) in ticks(ymin, ymax, y_step) {
                let y = viewport.cy - value * viewport.scale;
                if k == 0 || y < top - 2.0 * unit || y > bottom + 2.0 * unit {
                    continue;
                }
                let label = format!("{}{suffix}", number_text(value, 5));
                let width = estimate_tick_width(&label);
                let tx = ((viewport.cx - left) / unit - 6.0 - width).trunc();
                let ty = ((y - top) / unit + font_size * 0.36)
                    .trunc()
                    .clamp(font_size + 2.0, max_y);
                self.ticks.push(LabelRect {
                    left: tx,
                    top: ty - font_size,
                    width,
                    height: font_size,
                });
            }
        }
    }

    pub(crate) fn logical(&self, (x, y): (f32, f32)) -> (f64, f64) {
        let view = self.viewport;
        let unit = view.style_scale();
        (
            (f64::from(x) - view.body.x) / unit,
            (f64::from(y) - view.body.y) / unit,
        )
    }

    pub(crate) fn screen(&self, x: f64, y: f64) -> (f32, f32) {
        let view = self.viewport;
        let unit = view.style_scale();
        (
            (view.body.x + x * unit) as f32,
            (view.body.y + y * unit) as f32,
        )
    }

    pub(crate) fn add_line(&mut self, start: (f32, f32), end: (f32, f32), width: f64) {
        self.add_line_with_depth(start, end, width, None);
    }

    pub(crate) fn add_line_3d(
        &mut self,
        start: (f32, f32),
        end: (f32, f32),
        width: f64,
        depth: f64,
    ) {
        self.add_line_with_depth(start, end, width, Some(depth));
    }

    fn add_line_with_depth(
        &mut self,
        start: (f32, f32),
        end: (f32, f32),
        width: f64,
        depth: Option<f64>,
    ) {
        self.lines.push((
            LineObstacle {
                start: self.logical(start),
                end: self.logical(end),
                half_width: width * 0.5,
                head: None,
            },
            depth,
        ));
    }

    pub(crate) fn add_point(&mut self, center: (f32, f32), radius: f64) {
        self.points.push((self.logical(center), radius, None));
    }

    pub(crate) fn add_point_3d(&mut self, center: (f32, f32), radius: f64, depth: f64) {
        self.points
            .push((self.logical(center), radius, Some(depth)));
    }

    pub(super) fn add_polygon(&mut self, vertices: Vec<(f32, f32)>, width: f64, filled: bool) {
        let pts = vertices.into_iter().map(|p| self.logical(p)).collect();
        self.polygons
            .push(PolygonObstacle::new(pts, width * 0.5, filled));
    }

    fn has_conflict(&self, rect: LabelRect) -> bool {
        let view = self.viewport;
        let unit = view.style_scale();
        let axis_x = (view.cx - view.body.x) / unit;
        let axis_y = (view.cy - view.body.y) / unit;
        if (self.axes[0]
            && axis_y > rect.top - LABEL_GAP
            && axis_y < rect.top + rect.height + LABEL_GAP)
            || (self.axes[1]
                && axis_x > rect.left - LABEL_GAP
                && axis_x < rect.left + rect.width + LABEL_GAP)
        {
            return true;
        }
        if self
            .occupied
            .iter()
            .any(|(other, _)| rect.overlaps(*other, LABEL_GAP))
            || self
                .ticks
                .iter()
                .any(|other| rect.overlaps(*other, LABEL_GAP))
        {
            return true;
        }
        let probe = rect.probe(0.0);
        if self
            .points
            .iter()
            .any(|&((x, y), radius, _)| probe.distance_to((x, y)) < radius)
        {
            return true;
        }
        if self.lines.iter().any(|(line, _)| line.intersects(rect)) {
            return true;
        }
        self.polygons
            .iter()
            .any(|polygon| polygon.intersects(rect.probe(polygon.half_width)))
    }

    #[inline]
    fn is_same_depth(&self, a: Option<f64>, b: Option<f64>) -> bool {
        match (a, b) {
            (Some(da), Some(db)) => (da - db).abs() <= self.depth_gate,
            _ => true,
        }
    }

    fn overlaps_same_depth_label(&self, rect: LabelRect, depth: Option<f64>) -> bool {
        self.occupied.iter().any(|&(other, other_depth)| {
            self.is_same_depth(depth, other_depth) && rect.overlaps(other, LABEL_GAP)
        })
    }

    fn is_occluded_by_front_label(&self, rect: LabelRect, depth: Option<f64>) -> bool {
        let Some(d) = depth else {
            return false;
        };
        self.occupied.iter().any(|&(other, other_depth)| {
            other_depth.is_some_and(|od| d - od > self.depth_gate) && rect.overlaps(other, 2.0)
        })
    }

    /// 统一 2D/3D 前景硬障碍检测：Label / Point / Line 全部按同深度门控过滤，
    /// 跨深度的 3D 球体与箭头杆一律不产生 2D 横向推挤（彻底消除穿行时的“吸附感”）。
    fn has_hard_conflict(&self, rect: LabelRect, depth: Option<f64>) -> bool {
        if self.overlaps_same_depth_label(rect, depth) {
            return true;
        }
        let probe = rect.probe(0.0);
        if self.points.iter().any(|&((x, y), radius, pd)| {
            self.is_same_depth(depth, pd) && probe.distance_to((x, y)) < radius
        }) {
            return true;
        }
        if self
            .lines
            .iter()
            .any(|(line, ld)| self.is_same_depth(depth, *ld) && line.intersects(rect))
        {
            return true;
        }
        self.polygons
            .iter()
            .any(|polygon| polygon.intersects(rect.probe(polygon.half_width)))
    }

    fn hard_conflicts(&self, rect: LabelRect, depth: Option<f64>) -> usize {
        let probe = rect.probe(0.0);
        self.occupied
            .iter()
            .filter(|&&(other, other_depth)| {
                self.is_same_depth(depth, other_depth) && rect.overlaps(other, LABEL_GAP)
            })
            .count()
            * 4
            + self
                .points
                .iter()
                .filter(|&&((x, y), radius, pd)| {
                    self.is_same_depth(depth, pd) && probe.distance_to((x, y)) < radius
                })
                .count()
            + self
                .lines
                .iter()
                .filter(|(line, ld)| self.is_same_depth(depth, *ld) && line.intersects(rect))
                .count()
            + self
                .polygons
                .iter()
                .filter(|polygon| polygon.intersects(rect.probe(polygon.half_width)))
                .count()
    }

    #[cfg(any(test, feature = "trace"))]
    fn diagnose_hard_conflict(
        &self,
        rect: LabelRect,
        depth: Option<f64>,
        right: f64,
        bottom: f64,
    ) -> String {
        let mut reasons: Vec<&'static str> = Vec::new();
        if rect.left < LABEL_GAP
            || rect.top < LABEL_GAP
            || rect.left + rect.width > right
            || rect.top + rect.height > bottom
        {
            reasons.push("Bounds");
        }
        if self.overlaps_same_depth_label(rect, depth) {
            reasons.push("Label");
        }
        let probe = rect.probe(0.0);
        if self.points.iter().any(|&((x, y), radius, pd)| {
            self.is_same_depth(depth, pd) && probe.distance_to((x, y)) < radius
        }) {
            reasons.push("Point");
        }
        if self
            .lines
            .iter()
            .any(|(line, ld)| self.is_same_depth(depth, *ld) && line.intersects(rect))
        {
            reasons.push("Line");
        }
        if self
            .polygons
            .iter()
            .any(|polygon| polygon.intersects(rect.probe(polygon.half_width)))
        {
            reasons.push("Polygon");
        }
        reasons.join("+")
    }

    fn conflicts(&self, rect: LabelRect) -> usize {
        let view = self.viewport;
        let unit = view.style_scale();
        let axis_x = (view.cx - view.body.x) / unit;
        let axis_y = (view.cy - view.body.y) / unit;
        let probe = rect.probe(0.0);
        self.occupied
            .iter()
            .filter(|(other, _)| rect.overlaps(*other, LABEL_GAP))
            .count()
            + self
                .ticks
                .iter()
                .filter(|other| rect.overlaps(**other, LABEL_GAP))
                .count()
            + usize::from(
                self.axes[0]
                    && axis_y > rect.top - LABEL_GAP
                    && axis_y < rect.top + rect.height + LABEL_GAP,
            )
            + usize::from(
                self.axes[1]
                    && axis_x > rect.left - LABEL_GAP
                    && axis_x < rect.left + rect.width + LABEL_GAP,
            )
            + self
                .points
                .iter()
                .filter(|&&((x, y), radius, _)| probe.distance_to((x, y)) < radius)
                .count()
            + self
                .lines
                .iter()
                .filter(|(line, _)| line.intersects(rect))
                .count()
            + self
                .polygons
                .iter()
                .filter(|polygon| polygon.intersects(rect.probe(polygon.half_width)))
                .count()
    }

    fn place(&mut self, rect: LabelRect) -> LabelRect {
        let view = self.viewport;
        let unit = view.style_scale();
        let right = view.body.width / unit - LABEL_GAP;
        let bottom = view.body.height / unit - LABEL_GAP;
        let rect = LabelRect {
            left: rect
                .left
                .clamp(LABEL_GAP, (right - rect.width).max(LABEL_GAP)),
            top: rect
                .top
                .clamp(LABEL_GAP, (bottom - rect.height).max(LABEL_GAP)),
            ..rect
        };
        if !self.has_conflict(rect) {
            self.occupied.push((rect, None));
            return rect;
        }
        // 优先按经典数学排版象限（右上 → 左上 → 右下 → 左下 → 正上）翻转落位，
        // 宽标签可直接翻到锚点左侧或下方，避免纯径向搜索被自身宽度卡住。
        let gap = LABEL_GAP;
        let quadrant_candidates = [
            (gap, -gap),
            (gap, -gap * 2.0),
            (-rect.width - gap * 2.0, 0.0),
            (-rect.width - gap * 2.0, -gap),
            (0.0, rect.height + gap),
            (gap, rect.height + gap),
            (-rect.width - gap * 2.0, rect.height + gap),
            (0.0, -rect.height - gap),
            (-rect.width * 0.5, -rect.height - gap),
        ];
        for (dx, dy) in quadrant_candidates {
            let candidate = LabelRect {
                left: rect.left + dx.round(),
                top: rect.top + dy.round(),
                ..rect
            };
            if candidate.left >= LABEL_GAP
                && candidate.top >= LABEL_GAP
                && candidate.left + candidate.width <= right
                && candidate.top + candidate.height <= bottom
                && !self.has_conflict(candidate)
            {
                self.occupied.push((candidate, None));
                return candidate;
            }
        }
        // 优先象限均有碰撞时，按半径由近到远螺旋搜索；首个无碰撞环即刻提前收敛（最短距离已最优）
        let mut best = rect;
        let mut best_score = 10000.0 * self.conflicts(rect) as f64;
        let mut consider = |dx: f64, dy: f64| -> bool {
            let candidate = LabelRect {
                left: rect.left + dx,
                top: rect.top + dy,
                ..rect
            };
            if candidate.left < LABEL_GAP
                || candidate.top < LABEL_GAP
                || candidate.left + candidate.width > right
                || candidate.top + candidate.height > bottom
            {
                return false;
            }
            if !self.has_conflict(candidate) {
                let score = dx.hypot(dy);
                if score < best_score {
                    best = candidate;
                    best_score = score;
                }
                return true;
            }
            if best_score >= 10000.0 {
                let score = 10000.0 * self.conflicts(candidate) as f64 + dx.hypot(dy);
                if score < best_score {
                    best = candidate;
                    best_score = score;
                }
            }
            false
        };
        const DIRECTION_ORDER: [i32; 16] = [-2, -3, -1, -4, -5, -6, 0, -7, 1, 2, 3, 4, 5, 6, 7, 8];
        for radius in (6..=72).step_by(6) {
            let mut found_clean = false;
            for direction in DIRECTION_ORDER {
                let angle = f64::from(direction) * PI / 8.0;
                let radius = f64::from(radius);
                if consider(
                    (radius * angle.cos()).round(),
                    (radius * angle.sin()).round(),
                ) {
                    found_clean = true;
                }
            }
            if found_clean {
                break;
            }
        }
        self.occupied.push((best, None));
        best
    }
}

#[derive(Clone, Copy)]
struct LabelTemporalState {
    target_dx: f64,
    target_dy: f64,
    cur_dx: f64,
    cur_dy: f64,
    last_anchor_x: f64,
    last_anchor_y: f64,
    last_nx: f64,
    last_ny: f64,
    still_frames: u8,
    locked_normal_sign: f64,
    normal_blocked_frames: u8,
    cur_vis: f32,
    last_wall_ms: f64,
    last_scale: f64,
}

thread_local! {
    static LABEL_TEMPORAL_CACHE: std::cell::RefCell<std::collections::HashMap<String, LabelTemporalState>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[cfg(any(test, feature = "trace"))]
pub(crate) fn clear_label_temporal_cache() {
    LABEL_TEMPORAL_CACHE.with(|c| c.borrow_mut().clear());
}

impl GeometryLabels {
    /// 动态时间连贯避让（向量局部法向侧锁定 + 硬障碍粘性记忆 + 就近角搜索 + 65ms 指数平滑）：
    /// 1. 向量/线段标签（传入 `dir_screen`）在局部法向坐标系内锁定单侧随箭头平滑旋转，杜绝左右翻面；
    /// 2. 普通移动点标签优先锁死上一帧相对偏移，仅对前景硬障碍（其他标签/点/前景线/前景环）避让，
    ///    穿过坐标轴与刻度数字时依靠白边光晕保持轨迹连续，不跨象限闪跳；
    /// 3. 目标偏移切换时以 65ms 时间常数指数平滑过渡，若中间帧与其他前景文字叠字则直接到位。
    pub(crate) fn place_temporal(
        &mut self,
        rect: LabelRect,
        cache_key: Option<&str>,
        dir_screen: Option<(f64, f64)>,
        now_wall_ms: f64,
    ) -> LabelRect {
        self.place_temporal_with_depth(rect, cache_key, dir_screen, None, now_wall_ms)
            .0
    }

    /// 3D 专用时序避让：同深度才做空间避让；被显著更近的前景标签遮挡时不做位置躲闪，
    /// 而是返回平滑过渡的可见度系数 `0.18..=1.0`，既保 3D 空间层次又彻底消除跨深度抖动。
    pub(crate) fn place_temporal_3d(
        &mut self,
        rect: LabelRect,
        cache_key: Option<&str>,
        dir_screen: Option<(f64, f64)>,
        depth: f64,
        now_wall_ms: f64,
    ) -> (LabelRect, f32) {
        self.place_temporal_with_depth(rect, cache_key, dir_screen, Some(depth), now_wall_ms)
    }

    fn place_temporal_with_depth(
        &mut self,
        rect: LabelRect,
        cache_key: Option<&str>,
        dir_screen: Option<(f64, f64)>,
        depth: Option<f64>,
        now_wall_ms: f64,
    ) -> (LabelRect, f32) {
        let Some(key) = cache_key else {
            return (self.place(rect), 1.0);
        };

        let view = self.viewport;
        let unit = view.style_scale();
        let right = view.body.width / unit - LABEL_GAP;
        let bottom = view.body.height / unit - LABEL_GAP;
        let base = LabelRect {
            left: rect
                .left
                .clamp(LABEL_GAP, (right - rect.width).max(LABEL_GAP)),
            top: rect
                .top
                .clamp(LABEL_GAP, (bottom - rect.height).max(LABEL_GAP)),
            ..rect
        };
        let in_bounds = |c: LabelRect| {
            c.left >= LABEL_GAP
                && c.top >= LABEL_GAP
                && c.left + c.width <= right
                && c.top + c.height <= bottom
        };
        let unit_normal = dir_screen.and_then(|(vx, vy)| {
            let len = vx.hypot(vy);
            if len > 1e-4 {
                Some((-vy / len, vx / len))
            } else {
                None
            }
        });
        let normal_offset = |nx: f64, ny: f64, sign: f64, dist: f64| -> (f64, f64) {
            (
                (sign * nx * dist - base.width * 0.5).round(),
                (sign * ny * dist + base.height * 0.5).round(),
            )
        };
        let base_normal_dist =
            (base.width.hypot(base.height) * 0.42 + LABEL_GAP + 6.0).clamp(18.0, 34.0);

        let prev_opt = LABEL_TEMPORAL_CACHE.with(|c| c.borrow().get(key).copied());
        let valid_prev = prev_opt.filter(|p| {
            let dt = now_wall_ms - p.last_wall_ms;
            (0.0..=420.0).contains(&dt) && (p.last_scale - view.scale).abs() <= 1e-3
        });

        let Some(prev) = valid_prev else {
            let (placed, locked_sign) = if let Some((nx, ny)) = unit_normal {
                let mut best_sign = 1.0_f64;
                let mut best_cand = None;
                let mut best_cost = usize::MAX;
                for sign in [1.0_f64, -1.0_f64] {
                    let (dx, dy) = normal_offset(nx, ny, sign, base_normal_dist);
                    let cand = LabelRect {
                        left: base.left + dx,
                        top: base.top + dy,
                        ..base
                    };
                    if in_bounds(cand) {
                        let cost = self.hard_conflicts(cand, depth) * 10
                            + usize::from(self.has_conflict(cand));
                        if cost < best_cost {
                            best_cost = cost;
                            best_sign = sign;
                            best_cand = Some(cand);
                        }
                    }
                }
                if let Some(cand) = best_cand {
                    self.occupied.push((cand, depth));
                    (cand, best_sign)
                } else {
                    let p = self.place(rect);
                    if let Some(last) = self.occupied.last_mut() {
                        last.1 = depth;
                    }
                    (p, 1.0)
                }
            } else {
                let p = self.place(rect);
                if let Some(last) = self.occupied.last_mut() {
                    last.1 = depth;
                }
                (p, 1.0)
            };
            let dx = placed.left - base.left;
            let dy = placed.top - base.top;
            let vis = if self.is_occluded_by_front_label(placed, depth) {
                0.18_f32
            } else {
                1.0_f32
            };
            LABEL_TEMPORAL_CACHE.with(|c| {
                let mut map = c.borrow_mut();
                if map.len() > 512 {
                    map.clear();
                }
                map.insert(
                    key.to_owned(),
                    LabelTemporalState {
                        target_dx: dx,
                        target_dy: dy,
                        cur_dx: dx,
                        cur_dy: dy,
                        last_anchor_x: base.left,
                        last_anchor_y: base.top,
                        last_nx: unit_normal.map_or(0.0, |(nx, _)| nx),
                        last_ny: unit_normal.map_or(0.0, |(_, ny)| ny),
                        still_frames: 0,
                        locked_normal_sign: locked_sign,
                        normal_blocked_frames: 0,
                        cur_vis: vis,
                        last_wall_ms: now_wall_ms,
                        last_scale: view.scale,
                    },
                );
            });
            #[cfg(any(test, feature = "trace"))]
            tutorlang_trace::trace_emit!({
                let (channel, scope, entity) = split_trace_key(key);
                tutorlang_trace::TraceEvent {
                    frame: tutorlang_trace::current_frame(),
                    wall_ms: now_wall_ms,
                    channel: channel.to_owned(),
                    scope: scope.to_owned(),
                    entity: entity.to_owned(),
                    anchor_px: Some([
                        view.body.x + base.left * unit,
                        view.body.y + base.top * unit,
                    ]),
                    target_off_px: Some([dx * unit, dy * unit]),
                    placed_off_px: Some([dx * unit, dy * unit]),
                    rect_px: Some([
                        view.body.x + placed.left * unit,
                        view.body.y + placed.top * unit,
                        placed.width * unit,
                        placed.height * unit,
                    ]),
                    mode: Some("FirstFrame".to_owned()),
                    evicted_by: None,
                    extra: None,
                }
            });
            return (placed, vis);
        };

        let anchor_moved = (base.left - prev.last_anchor_x).hypot(base.top - prev.last_anchor_y);
        let (cur_nx, cur_ny) = unit_normal.unwrap_or((0.0, 0.0));
        let dir_still =
            unit_normal.is_none() || (cur_nx - prev.last_nx).hypot(cur_ny - prev.last_ny) < 0.02;
        let still_frames = if anchor_moved < 0.5 && dir_still {
            prev.still_frames.saturating_add(1)
        } else {
            0
        };
        let is_static_landmark = still_frames >= 2;

        #[cfg(any(test, feature = "trace"))]
        let mut trace_mode: &'static str = "Sticky";
        #[cfg(any(test, feature = "trace"))]
        let mut trace_evicted_by: Option<String> = None;

        let mut locked_sign = prev.locked_normal_sign;
        let mut normal_blocked_frames = prev.normal_blocked_frames;

        // 0. 静态地标（含静止点与静止轴向量，如 N/S/回旋圆/角动量 L）：
        // 只要自身锚点与方向连续 ≥2 帧未动且不与同深度文字叠字，直接锁死原位，不为路过的动线抖动。
        let sticky_cand_0 = LabelRect {
            left: base.left + prev.target_dx,
            top: base.top + prev.target_dy,
            ..base
        };
        let (target_dx, target_dy) = if is_static_landmark
            && in_bounds(sticky_cand_0)
            && !self.overlaps_same_depth_label(sticky_cand_0, depth)
        {
            #[cfg(any(test, feature = "trace"))]
            {
                trace_mode = "LandmarkLock";
            }
            (prev.target_dx, prev.target_dy)
        } else if let Some((nx, ny)) = unit_normal {
            // 向量/线段标签：沿锁定法向侧随箭头平滑旋转（base_normal_dist 已天然避开自身箭头杆），
            // 运动期只避开同深度文字标签与边界，不再被其他线段推挤或翻面。
            let try_side = |sign: f64| -> Option<(f64, f64)> {
                for &extra_d in &[0.0_f64, 8.0, 16.0, 26.0] {
                    let dist = base_normal_dist + extra_d;
                    for &rot_deg in &[0.0_f64, 18.0, -18.0, 34.0, -34.0] {
                        let rad = rot_deg.to_radians();
                        let rnx = nx * rad.cos() - ny * rad.sin();
                        let rny = nx * rad.sin() + ny * rad.cos();
                        let (dx, dy) = normal_offset(rnx, rny, sign, dist);
                        let cand = LabelRect {
                            left: base.left + dx,
                            top: base.top + dy,
                            ..base
                        };
                        if in_bounds(cand) && !self.overlaps_same_depth_label(cand, depth) {
                            return Some((dx, dy));
                        }
                    }
                }
                None
            };
            if let Some(pos) = try_side(locked_sign) {
                normal_blocked_frames = 0;
                #[cfg(any(test, feature = "trace"))]
                {
                    trace_mode = "NormalLock";
                }
                pos
            } else {
                normal_blocked_frames = normal_blocked_frames.saturating_add(1);
                #[cfg(any(test, feature = "trace"))]
                if tutorlang_trace::is_active() {
                    let (dx0, dy0) = normal_offset(nx, ny, locked_sign, base_normal_dist);
                    let c0 = LabelRect {
                        left: base.left + dx0,
                        top: base.top + dy0,
                        ..base
                    };
                    trace_evicted_by = Some(self.diagnose_hard_conflict(c0, depth, right, bottom));
                }
                if normal_blocked_frames >= 6
                    && let Some(pos) = try_side(-locked_sign)
                {
                    locked_sign = -locked_sign;
                    normal_blocked_frames = 0;
                    #[cfg(any(test, feature = "trace"))]
                    {
                        trace_mode = "NormalFlip";
                    }
                    pos
                } else {
                    // 短暂遮挡迟滞期：保持在原锁定侧的最小冲突外扩位，拒绝瞬时跨箭头翻面
                    let mut best = normal_offset(nx, ny, locked_sign, base_normal_dist);
                    let mut best_c = usize::MAX;
                    for &extra_d in &[0.0_f64, 10.0, 20.0] {
                        let (dx, dy) =
                            normal_offset(nx, ny, locked_sign, base_normal_dist + extra_d);
                        let cand = LabelRect {
                            left: base.left + dx,
                            top: base.top + dy,
                            ..base
                        };
                        if in_bounds(cand) {
                            let c = self.hard_conflicts(cand, depth);
                            if c < best_c {
                                best_c = c;
                                best = (dx, dy);
                            }
                        }
                    }
                    #[cfg(any(test, feature = "trace"))]
                    {
                        trace_mode = "NormalHold";
                    }
                    best
                }
            }
        } else {
            // B. 运动点/曲线标签：
            // 首帧已完成全障碍避让；连续运动期只避开同深度文字标签与画板边界，
            // 不再为路过的线段/圆环/自身箭头杆绕点蠕动（白边光晕保障清晰可读）。
            let sticky_cand = LabelRect {
                left: base.left + prev.target_dx,
                top: base.top + prev.target_dy,
                ..base
            };
            let sticky_ok =
                in_bounds(sticky_cand) && !self.overlaps_same_depth_label(sticky_cand, depth);
            if sticky_ok {
                (prev.target_dx, prev.target_dy)
            } else {
                #[cfg(any(test, feature = "trace"))]
                if tutorlang_trace::is_active() {
                    trace_evicted_by =
                        Some(self.diagnose_hard_conflict(sticky_cand, depth, right, bottom));
                }
                let prev_angle = if prev.target_dx.hypot(prev.target_dy) > 1.0 {
                    prev.target_dy.atan2(prev.target_dx)
                } else {
                    -PI * 0.25
                };
                let angle_diff = |a: f64, b: f64| {
                    let mut d = (a - b) % (2.0 * PI);
                    if d > PI {
                        d -= 2.0 * PI;
                    } else if d < -PI {
                        d += 2.0 * PI;
                    }
                    d.abs()
                };
                let mut dirs: [f64; 16] = std::array::from_fn(|i| (i as f64 - 8.0) * PI / 8.0);
                dirs.sort_by(|a, b| {
                    angle_diff(*a, prev_angle)
                        .partial_cmp(&angle_diff(*b, prev_angle))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                let mut best_dx = prev.target_dx;
                let mut best_dy = prev.target_dy;
                let mut best_score = if in_bounds(sticky_cand) {
                    10000.0 * self.hard_conflicts(sticky_cand, depth) as f64
                } else {
                    f64::INFINITY
                };

                let mut first_clean_radius: Option<u32> = None;
                #[cfg(any(test, feature = "trace"))]
                {
                    trace_mode = "Spiral";
                }
                for radius in (12..=72).step_by(6) {
                    if let Some(r0) = first_clean_radius
                        && radius > r0 + 18
                    {
                        break;
                    }
                    let r = f64::from(radius);
                    for &angle in &dirs {
                        let dx = (r * angle.cos()).round();
                        let dy = (r * angle.sin()).round();
                        let cand = LabelRect {
                            left: base.left + dx,
                            top: base.top + dy,
                            ..base
                        };
                        if !in_bounds(cand) {
                            continue;
                        }
                        if !self.has_hard_conflict(cand, depth) {
                            // 强角度连续性权重：宁可外扩 6~18 逻辑单位，也不跨锚点大角度翻跳
                            let score = r + angle_diff(angle, prev_angle) * 32.0;
                            if score < best_score {
                                best_dx = dx;
                                best_dy = dy;
                                best_score = score;
                            }
                            if first_clean_radius.is_none() {
                                first_clean_radius = Some(radius);
                            }
                        } else if best_score >= 10000.0 {
                            let score = 10000.0 * self.hard_conflicts(cand, depth) as f64
                                + r
                                + angle_diff(angle, prev_angle) * 32.0;
                            if score < best_score {
                                best_dx = dx;
                                best_dy = dy;
                                best_score = score;
                            }
                        }
                    }
                }
                (best_dx, best_dy)
            }
        };

        // 3. 65ms 指数平滑：相对偏移柔顺追赶目标，杜绝跨象限瞬移
        let dt = (now_wall_ms - prev.last_wall_ms).clamp(0.0, 100.0);
        let alpha = 1.0 - (-dt / 65.0).exp();
        let mut cur_dx = prev.cur_dx + (target_dx - prev.cur_dx) * alpha;
        let mut cur_dy = prev.cur_dy + (target_dy - prev.cur_dy) * alpha;
        if (target_dx - cur_dx).hypot(target_dy - cur_dy) < 0.5 {
            cur_dx = target_dx;
            cur_dy = target_dy;
        }

        let mut placed = LabelRect {
            left: (base.left + cur_dx).clamp(LABEL_GAP, (right - base.width).max(LABEL_GAP)),
            top: (base.top + cur_dy).clamp(LABEL_GAP, (bottom - base.height).max(LABEL_GAP)),
            ..base
        };
        // 若平滑中间帧与同深度已落位前景文字标签叠字：
        // 距离较近（≤ 24 逻辑单位 ≈ 8~10px）直接到位；距离较远时改用加速平滑（alpha=0.45）快速滑离。
        if self.overlaps_same_depth_label(placed, depth) {
            let jump_dist = (target_dx - prev.cur_dx).hypot(target_dy - prev.cur_dy);
            let (next_dx, next_dy) = if jump_dist <= 24.0 {
                (target_dx, target_dy)
            } else {
                let fast_alpha = 0.45_f64.max(alpha);
                (
                    prev.cur_dx + (target_dx - prev.cur_dx) * fast_alpha,
                    prev.cur_dy + (target_dy - prev.cur_dy) * fast_alpha,
                )
            };
            let snapped = LabelRect {
                left: (base.left + next_dx).clamp(LABEL_GAP, (right - base.width).max(LABEL_GAP)),
                top: (base.top + next_dy).clamp(LABEL_GAP, (bottom - base.height).max(LABEL_GAP)),
                ..base
            };
            cur_dx = next_dx;
            cur_dy = next_dy;
            placed = snapped;
            #[cfg(any(test, feature = "trace"))]
            {
                trace_mode = if jump_dist <= 24.0 {
                    "OccupiedSnap"
                } else {
                    "OccupiedGlide"
                };
            }
        }

        // 4. 3D 跨深度遮挡淡出：后景标签被显著更近的前景标签挡住时柔顺淡出（80ms 指数过渡），不做位置抖动
        let target_vis = if self.is_occluded_by_front_label(placed, depth) {
            0.18_f32
        } else {
            1.0_f32
        };
        let vis_alpha = (1.0 - (-dt / 80.0).exp()) as f32;
        let cur_vis = prev.cur_vis + (target_vis - prev.cur_vis) * vis_alpha;

        LABEL_TEMPORAL_CACHE.with(|c| {
            c.borrow_mut().insert(
                key.to_owned(),
                LabelTemporalState {
                    target_dx,
                    target_dy,
                    cur_dx,
                    cur_dy,
                    last_anchor_x: base.left,
                    last_anchor_y: base.top,
                    last_nx: cur_nx,
                    last_ny: cur_ny,
                    still_frames,
                    locked_normal_sign: locked_sign,
                    normal_blocked_frames,
                    cur_vis,
                    last_wall_ms: now_wall_ms,
                    last_scale: view.scale,
                },
            );
        });
        #[cfg(any(test, feature = "trace"))]
        tutorlang_trace::trace_emit!({
            let (channel, scope, entity) = split_trace_key(key);
            tutorlang_trace::TraceEvent {
                frame: tutorlang_trace::current_frame(),
                wall_ms: now_wall_ms,
                channel: channel.to_owned(),
                scope: scope.to_owned(),
                entity: entity.to_owned(),
                anchor_px: Some([
                    view.body.x + base.left * unit,
                    view.body.y + base.top * unit,
                ]),
                target_off_px: Some([target_dx * unit, target_dy * unit]),
                placed_off_px: Some([cur_dx * unit, cur_dy * unit]),
                rect_px: Some([
                    view.body.x + placed.left * unit,
                    view.body.y + placed.top * unit,
                    placed.width * unit,
                    placed.height * unit,
                ]),
                mode: Some(trace_mode.to_owned()),
                evicted_by: trace_evicted_by,
                extra: None,
            }
        });
        self.occupied.push((placed, depth));
        (placed, cur_vis)
    }
}

#[cfg(any(test, feature = "trace"))]
fn split_trace_key(key: &str) -> (&'static str, &str, &str) {
    // key 格式为 "{view_prefix}:{lbl_idx}:{lbl}" 或 "3d:{view_prefix}:{lbl_idx}:{lbl}"
    let (channel, body) = if let Some(rest) = key.strip_prefix("3d:") {
        ("label.3d", rest)
    } else {
        ("label.2d", key)
    };
    if let Some((scope, rest)) = body.split_once(':') {
        if let Some((_idx, lbl)) = rest.split_once(':') {
            return (channel, scope, lbl);
        }
        return (channel, scope, rest);
    }
    (channel, "view", body)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_d2_avoided_label(
    painter: Painter,
    layout: &mut GeometryLabels,
    text: &str,
    position: (f32, f32),
    color: Hsla,
    opacity: f32,
    light: bool,
    temporal_key: Option<&str>,
    dir_screen: Option<(f64, f64)>,
) -> Painter {
    if text.is_empty() {
        return painter;
    }
    let label_size = 22.0_f64;
    let index_size = (label_size * 0.78).trunc().max(8.0);
    let font = format!("500 {label_size}px {BOARD_AXIS_FONT}");
    let index_font = format!("500 {index_size}px {BOARD_AXIS_FONT}");
    let unit = layout.viewport.style_scale() as f32;
    let width = f64::from(
        label_parts(text)
            .map(|(part, indexed)| {
                measure_board_label(part, if indexed { index_size } else { label_size })
            })
            .sum::<f32>(),
    )
    .round();
    let height = (label_size
        + if label_parts(text).any(|(_, indexed)| indexed) {
            index_size * 0.5
        } else {
            0.0
        })
    .round();
    let (x, y) = layout.logical(position);
    let now_wall = nsh_core::time::unix_ms();
    let rect = layout.place_temporal(
        LabelRect {
            left: x.round(),
            top: y.round() - label_size,
            width,
            height,
        },
        temporal_key,
        dir_screen,
        now_wall,
    );
    let (mut sx, sy) = layout.screen(rect.left, rect.top + label_size);
    let mut painter = painter.line_dash(&[]);
    for (part, indexed) in label_parts(text) {
        let display_font = if indexed { &index_font } else { &font };
        let offset = if indexed {
            index_size as f32 * 0.5 * unit
        } else {
            0.0
        };
        painter = BoardLabels {
            font: display_font,
            unit,
            color,
            background: board_background(light, opacity),
        }
        .draw(painter, part, [sx, sy + offset], CanvasTextAlign::Left);
        sx += measure_board_label(part, if indexed { index_size } else { label_size }) * unit;
    }
    painter
}

impl GeometryLabels {}

/// 布局引擎会向上取整。用放大的字号测量画板字体，再还原到逻辑像素，保留亚像素精度；
/// 带线程局部测量缓存，避免拖拽每帧重复走 CoreText 测量同一标签。
pub(super) fn measure_board_label(text: &str, font_size: f64) -> f32 {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static LABEL_WIDTH_CACHE: RefCell<HashMap<(String, u32), f32>> =
            RefCell::new(HashMap::new());
    }
    const MEASUREMENT_SCALE: f64 = 4.0;
    let size_key = (font_size * 100.0).round() as u32;
    if let Some(w) =
        LABEL_WIDTH_CACHE.with(|c| c.borrow().get(&(text.to_owned(), size_key)).copied())
    {
        return w;
    }
    let font = format!("500 {}px {BOARD_AXIS_FONT}", font_size * MEASUREMENT_SCALE);
    let width = measure_text(&font, text).0 / MEASUREMENT_SCALE as f32;
    LABEL_WIDTH_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 512 {
            map.clear();
        }
        map.insert((text.to_owned(), size_key), width);
    });
    width
}

/// 下标可以由单个字符或花括号包围的完整片段组成。
pub(super) fn label_parts(mut rest: &str) -> impl Iterator<Item = (&str, bool)> + Clone {
    std::iter::from_fn(move || {
        let offset = rest.find('_').unwrap_or(rest.len());
        if offset > 0 {
            let (part, tail) = rest.split_at(offset);
            rest = tail;
            return Some((part, false));
        }
        let tail = rest.strip_prefix('_')?;
        if let Some((index, remainder)) = tail.strip_prefix('{').and_then(|s| s.split_once('}')) {
            rest = remainder;
            return Some((index, true));
        }
        if let Some(ch) = tail.chars().next() {
            let (index, remainder) = tail.split_at(ch.len_utf8());
            rest = remainder;
            return Some((index, true));
        }
        let marker = rest;
        rest = "";
        Some((marker, false))
    })
}

/// 主刻度采用 1/2/5 步长，目标间隔为 100 个逻辑像素。
pub(super) fn axis_step(logical_scale: f64) -> f64 {
    let span = 100.0 / logical_scale;
    let decade = 10.0_f64.powf(span.log10().floor());
    let mantissa = span / decade;
    decade
        * if mantissa > 5.0 {
            5.0
        } else if mantissa > 2.0 {
            2.0
        } else {
            1.0
        }
}

pub(super) fn ticks(min: f64, max: f64, interval: f64) -> impl Iterator<Item = (i64, f64)> {
    let start = (min / interval).ceil() as i64;
    let end = (max / interval).floor() as i64;
    (start..=end)
        .take(4096)
        .map(move |k| (k, k as f64 * interval))
}

fn number_text(value: f64, digits: usize) -> String {
    let abs = format!("{:.*}", digits, value.abs());
    let abs = abs.trim_end_matches('0').trim_end_matches('.');
    let abs = if abs.is_empty() { "0" } else { abs };
    if value < 0.0 {
        format!("-{abs}")
    } else {
        abs.to_owned()
    }
}

#[derive(Clone, Copy)]
enum Direction {
    Horizontal,
    Vertical,
}

fn axis_strip(
    painter: Painter,
    direction: Direction,
    at: f64,
    from: f64,
    to: f64,
    width: f64,
    color: Hsla,
) -> Painter {
    let (x, y, w, h) = match direction {
        Direction::Horizontal => (from, at - width / 2.0, to - from, width),
        Direction::Vertical => (at - width / 2.0, from, width, to - from),
    };
    painter
        .fill_color(color)
        .fill_rect(x as f32, y as f32, w as f32, h as f32)
}

fn measure_axis_tick_cached(logical_font: &str, label: &str) -> f64 {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static TICK_WIDTH_CACHE: RefCell<HashMap<String, f64>> = RefCell::new(HashMap::new());
    }
    if let Some(w) = TICK_WIDTH_CACHE.with(|c| c.borrow().get(label).copied()) {
        return w;
    }
    let w = f64::from(measure_text(logical_font, label).0).round();
    TICK_WIDTH_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() > 256 {
            map.clear();
        }
        map.insert(label.to_owned(), w);
    });
    w
}

/// 符号化精确数值格式化（统一风格）：优先识别 `kπ/d`（d ∈ {1,2,3,4,6}）、整数与简单有理分数 `p/q`（q ∈ {2,3,4,5,6,8}）。
pub(super) fn format_exact_number(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let clean = if v.abs() < 1e-6 { 0.0 } else { v };
    if clean == 0.0 {
        return "0".to_owned();
    }
    if (clean - clean.round()).abs() < 1e-3 && clean.abs() < 1e9 {
        return format!("{}", clean.round() as i64);
    }
    // 1. 识别 π 的常见分数倍（π, π/2, π/3, π/4, π/6, 2π/3, 3π/2 等）
    let pi = std::f64::consts::PI;
    let ratio_pi = clean / pi;
    for &den in &[1_i64, 2, 3, 4, 6] {
        let num = (ratio_pi * den as f64).round() as i64;
        if num != 0 && (ratio_pi - num as f64 / den as f64).abs() < 2e-3 {
            let g = gcd_i64(num.abs(), den);
            let n = num / g;
            let d = den / g;
            return match (n, d) {
                (1, 1) => "π".to_owned(),
                (-1, 1) => "-π".to_owned(),
                (n, 1) => format!("{n}π"),
                (1, d) => format!("π/{d}"),
                (-1, d) => format!("-π/{d}"),
                (n, d) => format!("{n}π/{d}"),
            };
        }
    }
    // 2. 识别简单有理分数（1/2, 1/3, 2/3, 1/4, 3/4, 1/6, 1/8 等）
    if clean.abs() <= 20.0 {
        for &den in &[2_i64, 3, 4, 5, 6, 8] {
            let num = (clean * den as f64).round() as i64;
            if num != 0 && (clean - num as f64 / den as f64).abs() < 1.5e-3 {
                let g = gcd_i64(num.abs(), den);
                let n = num / g;
                let d = den / g;
                if d > 1 {
                    return format!("{n}/{d}");
                }
            }
        }
    }
    let s = format!("{clean:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

pub(super) fn draw_board_2d_axes(
    mut painter: Painter,
    viewport: MathViewport,
    axes: bool,
    grid_kind: tutorlang::GridKind,
    x_step_pi: bool,
    options: Option<&CanvasCardAxisOptions>,
    light: bool,
) -> Painter {
    if grid_kind == tutorlang::GridKind::None {
        return painter;
    }
    if grid_kind == tutorlang::GridKind::Polar {
        return draw_board_2d_polar_grid(painter, viewport, light);
    }
    let grid = options.and_then(|options| options.grid).unwrap_or(axes);
    let x_options = options.and_then(|options| options.x.as_ref());
    let y_options = options.and_then(|options| options.y.as_ref());
    let show_x = x_options.and_then(|axis| axis.visible).unwrap_or(axes);
    let show_y = y_options.and_then(|axis| axis.visible).unwrap_or(axes);
    if !grid && !show_x && !show_y {
        return painter;
    }

    let unit = viewport.style_scale();
    let [xmin, xmax, ymin, ymax] = viewport.visible_bounds();
    let left = viewport.body.x;
    let top = viewport.body.y;
    let right = left + viewport.body.width;
    let bottom = top + viewport.body.height;
    let step_x_auto = axis_step(viewport.scale_x / unit);
    let step_y_auto = axis_step(viewport.scale_y / unit);
    let pi_step = {
        let half_pi_px = std::f64::consts::FRAC_PI_2 * viewport.scale_x;
        if half_pi_px >= 42.0 {
            std::f64::consts::FRAC_PI_2
        } else if std::f64::consts::PI * viewport.scale_x >= 38.0 {
            std::f64::consts::PI
        } else {
            std::f64::consts::TAU
        }
    };
    let x_step = if x_step_pi {
        pi_step
    } else {
        x_options.and_then(|axis| axis.step).unwrap_or(step_x_auto)
    };
    let y_step = y_options.and_then(|axis| axis.step).unwrap_or(step_y_auto);
    let origin_x = viewport.snap(viewport.cx, left);
    let origin_y = viewport.snap(viewport.cy, top);

    painter = painter
        .save()
        .begin_path()
        .rect(bounds(
            point(px(left as f32), px(top as f32)),
            size(
                px(viewport.body.width as f32),
                px(viewport.body.height as f32),
            ),
        ))
        .clip();
    if grid {
        // 统一风格 1-2-5 主次网格：次网格透明度随像素间距连续平滑淡入，避免缩放临界跳变
        let (grid_base, major_alpha, minor_max_alpha) = if light {
            (ColorRgba::new(0, 0, 0, 255), 0.34_f32, 0.13_f32)
        } else {
            (ColorRgba::new(255, 255, 255, 255), 0.26_f32, 0.10_f32)
        };
        let major_color = hsla_from_rgba(grid_base, major_alpha);
        let grid_w = 1.0_f64;
        for (direction, min, max, interval, start, end) in [
            (Direction::Vertical, xmin, xmax, x_step, top, bottom),
            (Direction::Horizontal, ymin, ymax, y_step, left, right),
        ] {
            // 1. 次网格（步长尾数为 2 时 4 等分，1 或 5 时 5 等分）
            let exp = interval.abs().max(1e-12).log10().floor();
            let mantissa = interval / 10_f64.powf(exp);
            let subdiv: i64 = if (mantissa - 2.0).abs() < 0.25 { 4 } else { 5 };
            let minor_interval = interval / subdiv as f64;
            let axis_px_scale = match direction {
                Direction::Vertical => viewport.scale_x,
                Direction::Horizontal => viewport.scale_y,
            };
            let minor_px = minor_interval * axis_px_scale;
            let fade = ((minor_px - 9.0) / 16.0).clamp(0.0, 1.0) as f32;
            if fade > 0.01 {
                let minor_color = hsla_from_rgba(grid_base, minor_max_alpha * fade);
                for (k, value) in ticks(min, max, minor_interval) {
                    if k % subdiv == 0 {
                        continue;
                    }
                    let at = match direction {
                        Direction::Vertical => {
                            (viewport.cx + value * viewport.scale_x).round() + 0.5
                        }
                        Direction::Horizontal => {
                            (viewport.cy - value * viewport.scale_y).round() + 0.5
                        }
                    };
                    let on_edge = match direction {
                        Direction::Vertical => at <= left + 1.0 || at >= right - 1.0,
                        Direction::Horizontal => at <= top + 1.0 || at >= bottom - 1.0,
                    };
                    if !on_edge {
                        painter =
                            axis_strip(painter, direction, at, start, end, grid_w, minor_color);
                    }
                }
            }
            // 2. 主网格
            for (_, value) in ticks(min, max, interval) {
                let at = match direction {
                    Direction::Vertical => (viewport.cx + value * viewport.scale_x).round() + 0.5,
                    Direction::Horizontal => (viewport.cy - value * viewport.scale_y).round() + 0.5,
                };
                // 跳过紧贴画板最外缘 1px 的网格线，避免边缘重叠
                let on_edge = match direction {
                    Direction::Vertical => at <= left + 1.0 || at >= right - 1.0,
                    Direction::Horizontal => at <= top + 1.0 || at >= bottom - 1.0,
                };
                if on_edge {
                    continue;
                }
                painter = axis_strip(painter, direction, at, start, end, grid_w, major_color);
            }
        }
    }

    let x_visible = show_x && ymin <= 0.0 && ymax >= 0.0;
    let y_visible = show_y && xmin <= 0.0 && xmax >= 0.0;
    // 强约束中性坐标骨架（浅色纯黑、深色浅灰，无箭头）
    let axis_color = if light {
        ColorRgba::new(0, 0, 0, 255)
    } else {
        ColorRgba::new(226, 232, 240, 255)
    };
    let font_size =
        crate::fonts::clamp_logical_font_size(21.0, unit, crate::fonts::BOARD_MIN_FONT_PT);
    let logical_font = format!("400 {font_size:.4}px {BOARD_AXIS_FONT}");
    let text_color = hsla_from_rgba(axis_color, 0.90);
    let labels = BoardLabels {
        font: &logical_font,
        unit: unit as f32,
        color: hsla_from_rgba(axis_color, 1.0),
        background: board_background(light, 1.0),
    };
    let axis_width = 1.45_f64;
    let axis_x = viewport.cx.round() - 0.25;
    let axis_y = viewport.cy.round() - 0.25;
    let point = |v: f64| v as f32;

    if x_visible {
        painter = axis_strip(
            painter,
            Direction::Horizontal,
            axis_y,
            left,
            right,
            axis_width,
            text_color,
        );
    }
    if y_visible {
        painter = axis_strip(
            painter,
            Direction::Vertical,
            axis_x,
            top,
            bottom,
            axis_width,
            text_color,
        );
    }

    let edge_labels = BoardLabels {
        font: &logical_font,
        unit: unit as f32,
        color: hsla_from_rgba(axis_color, 0.72),
        background: board_background(light, 1.0),
    };

    if show_x {
        let suffix = x_options
            .and_then(|axis| axis.unit_label.as_deref())
            .unwrap_or_default();
        let x_lbls = if x_visible { &labels } else { &edge_labels };
        let pinned_ty = if x_visible {
            let raw = top + ((origin_y - top) / unit + font_size + 3.0).trunc() * unit;
            raw.clamp(top + (font_size + 4.0) * unit, bottom - 4.0 * unit)
        } else if ymin > 0.0 {
            bottom - 6.0 * unit
        } else {
            top + (font_size + 4.0) * unit
        };
        for (k, value) in ticks(xmin, xmax, x_step) {
            let x = viewport.cx + value * viewport.scale_x;
            if x < left + 10.0 * unit || x > right - 10.0 * unit {
                continue;
            }
            if x_options.and_then(|axis| axis.show_numbers).unwrap_or(true) {
                let num_txt = if x_step_pi {
                    format_exact_number(value)
                } else {
                    number_text(value, 5)
                };
                let label = format!("{num_txt}{suffix}");
                let w_logical = measure_axis_tick_cached(&logical_font, &label);
                let mut tx = if k == 0 && y_visible && x_visible {
                    left + ((x - left) / unit - 6.0 - w_logical).trunc() * unit
                } else {
                    left + ((x - left) / unit - w_logical * 0.5).trunc() * unit
                };
                tx = tx.clamp(
                    left + 2.0 * unit,
                    (right - (w_logical + 2.0) * unit).max(left),
                );
                painter = x_lbls.draw(
                    painter,
                    &label,
                    [point(tx), point(pinned_ty)],
                    CanvasTextAlign::Left,
                );
            }
        }
        if let Some(label) = x_options.and_then(|axis| axis.label.as_deref()) {
            let label_y = if x_visible {
                origin_y - 8.0 * unit
            } else {
                pinned_ty - (font_size + 4.0) * unit
            };
            painter = x_lbls.draw(
                painter,
                label,
                [
                    point(right - 10.0 * unit),
                    point(label_y.clamp(top + font_size * unit, bottom - 6.0 * unit)),
                ],
                CanvasTextAlign::Right,
            );
        }
    }
    if show_y {
        let suffix = y_options
            .and_then(|axis| axis.unit_label.as_deref())
            .unwrap_or_default();
        let y_lbls = if y_visible { &labels } else { &edge_labels };
        for (k, value) in ticks(ymin, ymax, y_step) {
            let y = viewport.cy - value * viewport.scale_y;
            if (k == 0 && x_visible && y_visible)
                || y < top + (font_size + 2.0) * unit
                || y > bottom - 8.0 * unit
            {
                continue;
            }
            if y_options.and_then(|axis| axis.show_numbers).unwrap_or(true) {
                let label = format!("{}{suffix}", number_text(value, 5));
                let width = measure_axis_tick_cached(&logical_font, &label);
                let tx = if y_visible {
                    let raw = left + ((viewport.cx - left) / unit - 6.0 - width).trunc() * unit;
                    raw.clamp(left + 4.0 * unit, (right - (width + 4.0) * unit).max(left))
                } else if xmin > 0.0 {
                    left + 6.0 * unit
                } else {
                    (right - (width + 6.0) * unit).max(left + 4.0 * unit)
                };
                let mut ty = top + ((y - top) / unit + font_size * 0.36).trunc() * unit;
                ty = ty.clamp(top + (font_size + 2.0) * unit, bottom - 4.0 * unit);
                painter = y_lbls.draw(
                    painter,
                    &label,
                    [point(tx), point(ty)],
                    CanvasTextAlign::Left,
                );
            }
        }
        if let Some(label) = y_options.and_then(|axis| axis.label.as_deref()) {
            let label_x = if y_visible {
                origin_x + 8.0 * unit
            } else if xmin > 0.0 {
                left + 8.0 * unit
            } else {
                right - 24.0 * unit
            };
            painter = y_lbls.draw(
                painter,
                label,
                [
                    point(label_x.clamp(left + 6.0 * unit, right - 10.0 * unit)),
                    point(top + font_size * unit),
                ],
                CanvasTextAlign::Left,
            );
        }
    }
    painter.restore()
}

#[allow(clippy::too_many_arguments)]
fn board_background(light: bool, opacity: f32) -> Hsla {
    rgba_hex(if light { 0xf0f0f0 } else { 0x1e2128 }, opacity)
}

struct BoardLabels<'a> {
    font: &'a str,
    unit: f32,
    color: Hsla,
    background: Hsla,
}

impl BoardLabels<'_> {
    /// 先以逻辑字号排版，再用画板比例绘制。刻度与图元标签共用底色描边。
    fn draw(
        &self,
        painter: Painter,
        text: &str,
        [x, y]: [f32; 2],
        align: CanvasTextAlign,
    ) -> Painter {
        let mut p = painter
            .save()
            .translate(x, y)
            .scale(self.unit, self.unit)
            .font(self.font)
            .text_align(align)
            .text_baseline(CanvasTextBaseline::Alphabetic);
        if self.color != self.background {
            p = p
                .line_dash(&[])
                .line_cap(LineCap::Round)
                .line_join(LineJoin::Round)
                .line_width(3.0)
                .stroke_color(self.background)
                .stroke_text(text, 0.0, 0.0);
        }
        p.fill_color(self.color).fill_text(text, 0.0, 0.0).restore()
    }
}

/// 统一风格 2D 极坐标网格：同心圆（标半径 `r`）+ 每 `π/6` 放射角线（标 `π/6, π/3, π/2, ...`）+ 极轴。
fn draw_board_2d_polar_grid(mut painter: Painter, viewport: MathViewport, light: bool) -> Painter {
    let unit = viewport.style_scale();
    let [xmin, xmax, ymin, ymax] = viewport.visible_bounds();
    let left = viewport.body.x;
    let top = viewport.body.y;
    let right = left + viewport.body.width;
    let bottom = top + viewport.body.height;
    let scale = viewport.scale / unit;
    let step = axis_step(scale);
    let max_r = [
        xmin.hypot(ymin),
        xmin.hypot(ymax),
        xmax.hypot(ymin),
        xmax.hypot(ymax),
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    let (grid_base, axis_color) = if light {
        (
            ColorRgba::new(42, 46, 54, 255),
            ColorRgba::new(42, 46, 54, 255),
        )
    } else {
        (
            ColorRgba::new(212, 216, 226, 255),
            ColorRgba::new(212, 216, 226, 255),
        )
    };
    let major_col = hsla_from_rgba(grid_base, if light { 0.14 } else { 0.12 });
    let minor_col = hsla_from_rgba(grid_base, if light { 0.06 } else { 0.05 });
    let axis_col = hsla_from_rgba(axis_color, if light { 0.58 } else { 0.44 });
    let ox = viewport.cx as f32;
    let oy = viewport.cy as f32;

    painter = painter
        .save()
        .begin_path()
        .rect(bounds(
            point(px(left as f32), px(top as f32)),
            size(
                px(viewport.body.width as f32),
                px(viewport.body.height as f32),
            ),
        ))
        .clip();

    // 1. 同心圆（主步长 + 半步长次环）
    let mut r = step * 0.5;
    let mut ring_idx = 1_usize;
    while r <= max_r + step && ring_idx <= 80 {
        let sr = (r * viewport.scale) as f32;
        if sr >= 4.0 {
            let is_major = ring_idx.is_multiple_of(2);
            painter = painter
                .stroke_color(if is_major { major_col } else { minor_col })
                .line_width(if is_major { 1.0 } else { 0.8 })
                .begin_path()
                .arc(ox, oy, sr, 0.0, std::f32::consts::TAU)
                .stroke();
        }
        r += step * 0.5;
        ring_idx += 1;
    }

    // 2. 12 条放射角线（每 π/6 = 30° 一条）
    let max_px = (max_r * viewport.scale) as f32 + 16.0;
    for k in 0..12 {
        let ang = k as f64 * (std::f64::consts::PI / 6.0);
        let (s, c) = ang.sin_cos();
        let is_axis = k % 3 == 0;
        painter = painter
            .stroke_color(if is_axis { axis_col } else { major_col })
            .line_width(if is_axis { 1.35 } else { 0.9 })
            .begin_path()
            .move_to(ox, oy)
            .line_to(ox + (c as f32) * max_px, oy - (s as f32) * max_px)
            .stroke();
    }

    // 3. 半径刻度（沿正极轴）+ 角度 π 分数标签
    let font_str = format!("500 11px {BOARD_AXIS_FONT}");
    let lbl_col = hsla_from_rgba(axis_color, 0.82);
    let bg_col = board_background(light, 1.0);
    let mut r_tick = step;
    while r_tick <= max_r && r_tick <= step * 20.0 {
        let (tx, ty) = viewport.to_screen(r_tick, 0.0);
        if f64::from(tx) > left + 12.0 && f64::from(tx) < right - 18.0 {
            let txt = format_exact_number(r_tick);
            painter = painter
                .save()
                .font(&font_str)
                .text_align(CanvasTextAlign::Center)
                .text_baseline(CanvasTextBaseline::Top)
                .line_width(3.0)
                .stroke_color(bg_col)
                .stroke_text(&txt, tx, ty + 4.0)
                .fill_color(lbl_col)
                .fill_text(&txt, tx, ty + 4.0)
                .restore();
        }
        r_tick += step;
    }

    let rim_r = ((viewport.body.width.min(viewport.body.height) * 0.44) as f32).max(48.0);
    let angle_labels = [
        (1, "π/6"),
        (2, "π/3"),
        (3, "π/2"),
        (4, "2π/3"),
        (5, "5π/6"),
        (6, "π"),
        (7, "7π/6"),
        (8, "4π/3"),
        (9, "3π/2"),
        (10, "5π/3"),
        (11, "11π/6"),
    ];
    for (k, lbl) in angle_labels {
        let ang = k as f64 * (std::f64::consts::PI / 6.0);
        let (s, c) = ang.sin_cos();
        let lx = (ox + (c as f32) * rim_r).clamp(left as f32 + 22.0, right as f32 - 22.0);
        let ly = (oy - (s as f32) * rim_r).clamp(top as f32 + 14.0, bottom as f32 - 14.0);
        painter = painter
            .save()
            .font(&font_str)
            .text_align(CanvasTextAlign::Center)
            .text_baseline(CanvasTextBaseline::Middle)
            .line_width(3.0)
            .stroke_color(bg_col)
            .stroke_text(lbl, lx, ly)
            .fill_color(lbl_col)
            .fill_text(lbl, lx, ly)
            .restore();
    }

    painter.restore()
}

/// 搜索距初始锚点最近且完全位于扇区内的标签框。
#[cfg(test)]
#[path = "scene_2d_tests.rs"]
mod tests;
