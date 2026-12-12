use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Duration;

use nsh_core::{Bounds, LineHeight, Points, prelude::*};
use tutorlang::{DragSession, GateKind};

use crate::color::rgba_hex;
use crate::document;
use crate::fonts::PROSE_UI_FONT;
use crate::icons::{PlayerIcon, render_icon};
use crate::reader_state::{
    ActiveD2Drag, LOUPE_MAX_ZOOM, LOUPE_MIN_ZOOM, PlaybackMode, PlayerState, ScrollFollowMode,
    VIEW_MAX_ZOOM, VIEW_MIN_ZOOM,
};
use crate::scene_renderer::{
    D2InteractionOverlay, D2LayerFilter, D2RenderView, compute_d2_pois_for_curve,
    draw_inline_view_background, draw_inline_view_foreground, hit_test_cached_d2_poi,
    hit_test_d2_curve, hit_test_inline_d2_view, inline_board_bounds, resolve_2d_bounds,
    screen_to_d2_world, soft_snap_d2_world, trace_d2_curve_point,
};
use crate::tex::draw_compiled_tex_painter;

fn button() -> View {
    view().role(AccessibilityRole::Button).cursor_pointer()
}

/// 判定当前可视视口（含预加载缓冲区）内是否存在活跃仿真或 `play=True` 自动驱动画板。
/// 首帧布局完成前（`visible_view_ids() == None`）保守返回 `true`，布局/滚动后精准驱动离屏停钟与滚回唤醒。
pub(crate) fn any_live_view_visible(r: &PlayerState, m: &ScrollMetrics) -> bool {
    let Some(vis) = m.visible_view_ids() else {
        return true;
    };
    r.d2_views.iter().any(|(vid, v)| {
        vis.contains(vid)
            && (v.program.state_drivers.iter().any(|d| d.playing)
                || v.program.uses_telemetry
                || crate::sim_engine::tree_has_sims(&v.tree)
                || r.system_states
                    .values()
                    .any(|o| o.spec.scene_id == v.program.scene_id))
    })
}

/// 当前播放块相对当前视口的离屏方向（仅在完全离开视口时为 `Some`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveBlockDirection {
    Above,
    Below,
}

/// 滚动容器与文档块实时布局测量快照（用于安全区自动跟随、图-式同框与视口离屏判定）。
#[derive(Default)]
pub struct ScrollMetrics {
    pub scroll_y: f32,
    pub viewport_h: f32,
    pub viewport_w: f32,
    pub scroll_top_y: f32,
    pub scroll_bottom_y: f32,
    pub content_h: f32,
    pub layout_rev: u64,
    pub last_user_scroll_wall_ms: f64,
    pub programmatic_until_wall_ms: f64,
    pub last_auto_scroll_wall_ms: f64,
    pub pending_user_delta: f32,
    /// 各块索引对应的 `(top_y, height)`（相对于文档流顶部）。
    pub block_rects: HashMap<usize, (f32, f32)>,
    /// 各画板 `view_id` 对应的文档块索引（用于离屏自动休眠 `play=True` 时钟）。
    pub view_block_idx: HashMap<String, usize>,
    /// 由平台 `TextEngine` 真实排版产出的全页字形包围盒缓存（相对 `page_col` 左上角）。
    pub cached_glyphs: Vec<crate::reader_view::TutorGlyphBox>,
    /// `cached_glyphs` 采样时对应的视口宽度，用于避免滚动时重复采样。
    pub glyphs_width: f32,
    pub glyphs_settled: bool,
    pub glyphs_generation: u64,
}

impl ScrollMetrics {
    /// 返回当前与视口（含 80px 预加载缓冲区）相交的 `view_id` 集合；首帧布局前全部休眠。
    pub fn visible_view_ids(&self) -> Option<std::collections::HashSet<String>> {
        if self.viewport_h <= 1.0 || self.view_block_idx.is_empty() {
            return None;
        }
        if self.block_rects.is_empty() {
            return Some(std::collections::HashSet::new());
        }
        let margin = 80.0;
        let view_top = self.scroll_y - margin;
        let view_bottom = self.scroll_y + self.viewport_h + margin;
        let mut out = std::collections::HashSet::new();
        for (vid, &bidx) in &self.view_block_idx {
            if let Some(&(top, h)) = self.block_rects.get(&bidx)
                && top + h > view_top
                && top < view_bottom
            {
                out.insert(vid.clone());
            }
        }
        Some(out)
    }
    /// 计算当前安全视口高度（动态扣除底部字幕与单槽位胶囊预留空间）。
    pub fn safe_viewport_h(&self, has_beats: bool) -> f32 {
        let bottom_inset = if has_beats { 116.0 } else { 16.0 };
        (self.viewport_h - bottom_inset).max(180.0)
    }

    /// 判定目标块是否满足自动回贴条件（完整落在安全区内，或超高块占安全区可视高度 ≥ 60% 且顶部入区）。
    pub fn is_block_in_safe_view(&self, block_idx: usize, has_beats: bool) -> bool {
        let Some(&(top, h)) = self.block_rects.get(&block_idx) else {
            return false;
        };
        let safe_h = self.safe_viewport_h(has_beats);
        let view_top = self.scroll_y;
        let view_bottom = self.scroll_y + safe_h;
        let blk_bottom = top + h;
        let fully_visible = top >= view_top - 4.0 && blk_bottom <= view_bottom + 4.0;
        if fully_visible {
            return true;
        }
        let visible_overlap = (blk_bottom.min(view_bottom) - top.max(view_top)).max(0.0);
        top >= view_top - 12.0 && visible_overlap >= safe_h * 0.60
    }

    /// 纯几何判定当前播放块是否已经离开可视视口（上方或下方）。
    /// 只要块（及其左侧蓝竖条）仍在视口内可见，即返回 `None`。
    pub fn active_block_offscreen(
        &self,
        block_idx: usize,
        has_beats: bool,
    ) -> Option<ActiveBlockDirection> {
        if self.viewport_h <= 1.0 {
            return None;
        }
        let &(top, h) = self.block_rects.get(&block_idx)?;
        let view_top = self.scroll_y;
        let view_bottom = self.scroll_y + self.safe_viewport_h(has_beats);
        let blk_bottom = top + h;
        if blk_bottom <= view_top + 12.0 {
            Some(ActiveBlockDirection::Above)
        } else if top >= view_bottom - 12.0 {
            Some(ActiveBlockDirection::Below)
        } else {
            None
        }
    }

    /// 计算将目标块（含隐式关联前序画板）平滑滚入安全区所需的目标 `scroll_y`。
    pub fn compute_follow_target_y(
        &self,
        blocks: &[document::DocBlock],
        active_idx: usize,
        has_beats: bool,
    ) -> Option<f32> {
        let &(top, h) = self.block_rects.get(&active_idx)?;
        let safe_h = self.safe_viewport_h(has_beats);

        // 防抖：若目标块已完整落在安全区内且不涉及图-式分离，不触发滚动
        if (top >= self.scroll_y + 12.0 || (self.scroll_y <= 1.0 && top >= 0.0))
            && (top + h) <= self.scroll_y + safe_h - 12.0
        {
            if let Some(scene_idx) = document::linked_scene_index(blocks, active_idx)
                && let Some(&(scene_top, _)) = self.block_rects.get(&scene_idx)
            {
                let combined_h = (top + h) - scene_top;
                if combined_h <= safe_h * 0.80 && scene_top < self.scroll_y + 4.0 {
                    return Some((scene_top - safe_h * 0.10).max(0.0));
                }
            }
            return None;
        }

        // 图-式同框优先：若前序关联画板 + 当前公式联合高度 ≤ 80% 安全视口，一起框入
        if let Some(scene_idx) = document::linked_scene_index(blocks, active_idx)
            && let Some(&(scene_top, _)) = self.block_rects.get(&scene_idx)
        {
            let combined_h = (top + h) - scene_top;
            if combined_h <= safe_h * 0.80 {
                return Some((scene_top - safe_h * 0.12).max(0.0));
            }
        }

        // 超高块（> 70% 安全视口）：顶对齐 6% 优先保底部交互热区不被遮挡；常规块对齐 18% 黄金带
        let anchor_ratio = if h > safe_h * 0.70 { 0.06 } else { 0.18 };
        Some((top - safe_h * anchor_ratio).max(0.0))
    }
}

/// 画板级细粒度响应式信号总线：按 `view_id` 隔离重绘版本，拖拽/缩放/自动播放仅唤醒受影响画板，
/// 避免单画板交互广播唤醒整页其他画板与播控条。
/// 内部信号统一归属顶层 `<TutorPlayer>` 的 `Owner`，避免 `dynamic(...)` 切课节重建时被提前释放。
#[derive(Clone)]
pub struct BoardTicks {
    owner: Owner,
    ticks: Rc<RefCell<HashMap<String, Signal<u32>>>>,
    gpu_ticks: Rc<RefCell<HashMap<String, Signal<u32>>>>,
    view_sizes: Rc<RefCell<HashMap<String, (f64, f64)>>>,
    anim_probe: Option<Signal<u32>>,
    /// 响应式可视仿真/自动播放信号：由滚动与布局边沿更新，全离屏时置 false 彻底关闭定时器，滚回立即唤醒。
    visible_sim_signal: Signal<bool>,
    /// CDP 确定性步进/暂停标志（与 UI 暂停共享解除通道，确保用户点播放/还原或切课时不会被遗留 CDP 暂停锁死）。
    cdp_paused: Rc<std::cell::Cell<bool>>,
}

impl BoardTicks {
    pub fn new(anim_probe: Signal<u32>) -> Self {
        let owner = Owner::current();
        let visible_sim_signal = owner.run(|| signal(true));
        Self {
            owner,
            ticks: Rc::new(RefCell::new(HashMap::new())),
            gpu_ticks: Rc::new(RefCell::new(HashMap::new())),
            view_sizes: Rc::new(RefCell::new(HashMap::new())),
            anim_probe: Some(anim_probe),
            visible_sim_signal,
            cdp_paused: Rc::new(std::cell::Cell::new(false)),
        }
    }

    pub fn is_cdp_paused(&self) -> bool {
        self.cdp_paused.get()
    }

    pub fn set_cdp_paused(&self, paused: bool) {
        self.cdp_paused.set(paused);
    }

    pub fn clear_cdp_paused(&self) {
        self.cdp_paused.set(false);
    }

    pub fn any_sim_visible(&self) -> bool {
        self.visible_sim_signal.get()
    }

    pub fn sync_visible_sims(&self, visible: bool) {
        if self.visible_sim_signal.get_untracked() != visible {
            self.visible_sim_signal.set(visible);
        }
    }

    /// 切课/重载源码时回收旧课程画板信号与尺寸缓存，防止长期会话 HashMap 泄漏。
    pub fn clear(&self) {
        self.ticks.borrow_mut().clear();
        self.gpu_ticks.borrow_mut().clear();
        self.view_sizes.borrow_mut().clear();
        self.sync_visible_sims(true);
    }

    pub fn signal_for(&self, view_id: &str) -> Signal<u32> {
        let mut map = self.ticks.borrow_mut();
        *map.entry(view_id.to_owned())
            .or_insert_with(|| self.owner.run(|| signal(0u32)))
    }

    pub fn gpu_signal_for(&self, view_id: &str) -> Signal<u32> {
        let mut map = self.gpu_ticks.borrow_mut();
        *map.entry(view_id.to_owned())
            .or_insert_with(|| self.owner.run(|| signal(0u32)))
    }

    pub fn set_view_size(&self, view_id: &str, w: f64, h: f64) {
        self.view_sizes
            .borrow_mut()
            .insert(view_id.to_owned(), (w, h));
    }

    pub fn view_sizes_snapshot(&self) -> HashMap<String, (f64, f64)> {
        self.view_sizes.borrow().clone()
    }

    pub fn notify_board(&self, view_id: &str) {
        let b = self.ticks.borrow().get(view_id).copied();
        let g = self.gpu_ticks.borrow().get(view_id).copied();
        batch(|| {
            if let Some(sig) = b {
                sig.update(|v| *v += 1);
            }
            if let Some(sig) = g {
                sig.update(|v| *v += 1);
            }
        });
    }

    pub fn notify_boards(&self, view_ids: &[String]) {
        let sigs: Vec<Signal<u32>> = {
            let map = self.ticks.borrow();
            view_ids
                .iter()
                .filter_map(|id| map.get(id).copied())
                .collect()
        };
        if !sigs.is_empty() {
            batch(|| {
                for sig in sigs {
                    sig.update(|v| *v += 1);
                }
            });
        }
    }

    pub fn notify_gpu_boards(&self, view_ids: &[String]) {
        let sigs: Vec<Signal<u32>> = {
            let map = self.gpu_ticks.borrow();
            view_ids
                .iter()
                .filter_map(|id| map.get(id).copied())
                .collect()
        };
        if !sigs.is_empty() {
            batch(|| {
                for sig in sigs {
                    sig.update(|v| *v += 1);
                }
            });
        }
    }

    pub fn notify_boards_both(&self, view_ids: &[String]) {
        let sigs: Vec<Signal<u32>> = {
            let map = self.ticks.borrow();
            view_ids
                .iter()
                .filter_map(|id| map.get(id).copied())
                .collect()
        };
        let gpu_sigs: Vec<Signal<u32>> = {
            let map = self.gpu_ticks.borrow();
            view_ids
                .iter()
                .filter_map(|id| map.get(id).copied())
                .collect()
        };
        if !sigs.is_empty() || !gpu_sigs.is_empty() {
            batch(|| {
                for sig in sigs {
                    sig.update(|v| *v += 1);
                }
                for sig in gpu_sigs {
                    sig.update(|v| *v += 1);
                }
            });
        }
    }

    pub fn notify_all(&self) {
        let sigs: Vec<Signal<u32>> = self.ticks.borrow().values().copied().collect();
        let gpu_sigs: Vec<Signal<u32>> = self.gpu_ticks.borrow().values().copied().collect();
        batch(|| {
            for sig in sigs {
                sig.update(|v| *v += 1);
            }
            for sig in gpu_sigs {
                sig.update(|v| *v += 1);
            }
            if let Some(p) = self.anim_probe {
                p.update(|v| *v += 1);
            }
        });
    }

    pub fn wake_anim_clock(&self) {
        if let Some(p) = self.anim_probe {
            p.update(|v| *v += 1);
        }
    }
}

pub struct ReaderDeps<FSeek, FSolve, FExplore, FReset, FDetach, FThinkToggle, FLight>
where
    FSeek: Fn(f64) + Clone + 'static,
    FSolve: Fn(u32, String) + Clone + 'static,
    FExplore: Fn(String) + Clone + 'static,
    FReset: Fn(String) + Clone + 'static,
    FDetach: Fn() + Clone + 'static,
    FThinkToggle: Fn(bool) + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    pub state: Rc<RefCell<PlayerState>>,
    pub scroll_ref: ElementRef,
    pub scroll_metrics: Rc<RefCell<ScrollMetrics>>,
    pub time_ms: Signal<f64>,
    pub high_water_ms: Signal<f64>,
    pub expand_all: Signal<bool>,
    pub scroll_mode: Signal<ScrollFollowMode>,
    pub offscreen_dir: Signal<Option<ActiveBlockDirection>>,
    pub source_version: Signal<u32>,
    pub gate_version: Signal<u32>,
    pub board_ticks: BoardTicks,
    pub seek_ms: FSeek,
    pub seek_and_play: Rc<dyn Fn(f64)>,
    pub solve_gate: FSolve,
    pub on_enter_explore: FExplore,
    pub on_reset_board: FReset,
    pub on_user_detach: FDetach,
    pub on_think_toggle: FThinkToggle,
    pub on_layout: Rc<dyn Fn(crate::reader_view::TutorLayoutSnapshot)>,
    pub host_text_selection: bool,
    pub host_body_interaction: Prop<bool>,
    pub cancel_interaction_nonce: Prop<u32>,
    pub is_light: FLight,
}

pub(crate) const SCENE_MIN_VIEW_W: f32 = 280.0;
pub(crate) const SCENE_COL_GAP: f32 = 12.0;

/// 按容器可用宽度自动计算同场景多视图的响应式列数（Mac/iPad 宽屏并排，Mobile/窄分屏自动折为 1 列上下堆叠）。
pub(crate) fn compute_responsive_scene_cols(view_count: usize, container_w: f32) -> usize {
    if view_count <= 1 {
        return 1;
    }
    let avail = container_w.max(SCENE_MIN_VIEW_W);
    let fit = ((avail + SCENE_COL_GAP) / (SCENE_MIN_VIEW_W + SCENE_COL_GAP))
        .floor()
        .max(1.0) as usize;
    view_count.min(fit).max(1)
}

pub(crate) fn compute_inline_scene_height(
    state: &PlayerState,
    view_ids: &[String],
    actual_cols: usize,
    container_w: f32,
) -> f32 {
    let cols = actual_cols.max(1) as f64;
    let cw = f64::from(container_w).clamp(240.0, 680.0);
    let ref_col_w = ((cw - (cols - 1.0) * f64::from(SCENE_COL_GAP)) / cols).max(200.0);
    // 窄屏自动折为单列且同场景含多个联动视图时，收紧单图上限以尽量保持上下两图同屏联动可见
    let max_h = if actual_cols == 1 && view_ids.len() >= 2 {
        260.0
    } else {
        360.0
    };
    let mut best_h: Option<f32> = None;
    for vid in view_ids {
        let bounds = state.d2_views.get(vid).map(|v| v.program.bounds);
        if let Some([xmin, xmax, ymin, ymax]) = bounds {
            let x_span = (xmax - xmin).abs();
            let y_span = (ymax - ymin).abs();
            if x_span > 1e-4 && y_span > 1e-4 {
                let h = ((ref_col_w * (y_span / x_span)) + 32.0).clamp(185.0, max_h) as f32;
                best_h = Some(best_h.map_or(h, |prev| prev.max(h)));
            }
        }
    }
    best_h.unwrap_or_else(|| if max_h < 300.0 { 248.0 } else { 320.0 })
}

fn is_view_3d(r: &PlayerState, vid: &str) -> bool {
    r.d2_views.get(vid).is_some_and(|d2_view| {
        d2_view.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&d2_view.tree)
    })
}

fn view_base_2d_bounds(r: &PlayerState, vid: &str) -> Option<[f64; 4]> {
    let d2_view = r.d2_views.get(vid)?;
    let vb = &d2_view.program.view_bounds;
    if let (Some(x), Some(y)) = (vb.x, vb.y) {
        return Some([
            x[0].min(x[1]),
            x[0].max(x[1]),
            y[0].min(y[1]),
            y[0].max(y[1]),
        ]);
    }
    Some(d2_view.program.bounds)
}

/// 统一执行纯观察层缩放（供 `on_wheel` 与 `on_pinch` 共享）：
/// 仅修改 `ViewCameraState`，不改动 `ModelState` 也不触发探索暂停。
pub(crate) fn apply_view_zoom(
    r: &mut PlayerState,
    vid: &str,
    nx: f64,
    ny: f64,
    factor: f64,
) -> bool {
    let clamped_factor = factor.clamp(0.75, 1.35);
    let nx = nx.clamp(0.0, 1.0);
    let ny = ny.clamp(0.0, 1.0);
    if is_view_3d(r, vid) {
        let cam = r.view_camera_mut(vid);
        cam.reset_anim = None;
        cam.zoom_3d = (cam.zoom_3d * clamped_factor).clamp(VIEW_MIN_ZOOM, VIEW_MAX_ZOOM);
        true
    } else if let Some(base) = view_base_2d_bounds(r, vid) {
        let cam = r.view_camera_mut(vid);
        cam.zoom_2d_at(base, nx, ny, clamped_factor);
        true
    } else {
        false
    }
}

#[derive(Clone, Copy, PartialEq)]
struct OrbitDrag {
    start_delta: [f64; 2],
    last_gdx: f64,
    last_gdy: f64,
    last_wall_ms: f64,
    vel_rad_per_ms: [f64; 2],
}

#[derive(Clone, Copy, PartialEq)]
struct Pan2DDrag {
    start_pan: [f64; 2],
    span_x: f64,
    span_y: f64,
}

#[derive(Clone)]
struct HoveredInlineBoard {
    view_id: String,
    nx: f64,
    ny: f64,
}

const LOUPE_RAIL_W: f32 = 30.0;
const LOUPE_RAIL_GAP: f32 = 8.0;

/// 正圆形光学目镜 + 侧边竖向调焦控制柱的三级自适应定位解（相对单个画板外壳 `board_slot` 左上角 `(0, 0)`）。
#[derive(Clone, Copy, PartialEq)]
struct LoupePlacement {
    ep_size: f32,
    total_w: f32,
    rail_on_left: bool,
    card_x: f32,
    card_y: f32,
    lens_cx: f32,
    lens_cy: f32,
    rx: f32,
    ry: f32,
    reticle_r: f32,
}

/// 纯函数定位器：
/// 1. 宽屏/专注阅读（外侧可用纯白边 `side_margin >= 214px`）：释放 172–222px 大直径正圆 + 30px 竖向调焦柱，外挂至画板外侧留白，控制柱居外侧远离光学引线；
/// 2. 分栏/窄屏（`side_margin < 214px`）：优雅降级为画板内对角反遮挡正圆 + 竖向调焦柱；
/// 3. 钉住态下叠加用户自由拖移偏移 `card_offset`。
#[allow(clippy::too_many_arguments)]
fn compute_loupe_placement(
    bw: f32,
    bh: f32,
    rx: f32,
    ry: f32,
    reticle_r: f32,
    col_idx: usize,
    n_cols: usize,
    page_w: f32,
    pinned: bool,
    card_offset: [f64; 2],
) -> LoupePlacement {
    let content_w = (page_w - 56.0).clamp(160.0, 640.0);
    let side_margin = ((page_w - content_w) * 0.5).max(0.0);
    let (ep_size, rail_on_left, base_x, base_y) = if side_margin >= 214.0 {
        let ep = (side_margin - LOUPE_RAIL_W - LOUPE_RAIL_GAP - 22.0).clamp(172.0, 222.0);
        let total_w = ep + LOUPE_RAIL_GAP + LOUPE_RAIL_W;
        let place_left = if n_cols >= 2 && col_idx == 0 {
            true
        } else if n_cols >= 2 && col_idx + 1 == n_cols {
            false
        } else {
            rx < bw * 0.5
        };
        let gap = 14.0;
        let bx = if place_left {
            -(total_w + gap)
        } else {
            bw + gap
        };
        let by = (ry - ep * 0.5).clamp(4.0, (bh - ep).max(4.0));
        (ep, place_left, bx, by)
    } else {
        let ep = ((bw - LOUPE_RAIL_W - LOUPE_RAIL_GAP) * 0.48).clamp(136.0, 178.0);
        let total_w = ep + LOUPE_RAIL_GAP + LOUPE_RAIL_W;
        let dock_left = rx > bw * 0.52;
        let bx = if dock_left { 8.0 } else { bw - 8.0 - total_w };
        let by = (bh - 8.0 - ep).max(38.0);
        (ep, dock_left, bx, by)
    };
    let total_w = ep_size + LOUPE_RAIL_GAP + LOUPE_RAIL_W;
    let (ox, oy) = if pinned {
        (card_offset[0] as f32, card_offset[1] as f32)
    } else {
        (0.0, 0.0)
    };
    let card_x = base_x + ox;
    let card_y = base_y + oy;
    let lens_x = if rail_on_left {
        card_x + LOUPE_RAIL_W + LOUPE_RAIL_GAP
    } else {
        card_x
    };
    LoupePlacement {
        ep_size,
        total_w,
        rail_on_left,
        card_x,
        card_y,
        lens_cx: lens_x + ep_size * 0.5,
        lens_cy: card_y + ep_size * 0.5,
        rx,
        ry,
        reticle_r,
    }
}

#[inline]
fn loupe_zoom_to_t(zoom: f64) -> f64 {
    let z = zoom.clamp(LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
    (z / LOUPE_MIN_ZOOM).ln() / (LOUPE_MAX_ZOOM / LOUPE_MIN_ZOOM).ln()
}

#[inline]
fn loupe_t_to_zoom(t: f64) -> f64 {
    LOUPE_MIN_ZOOM * (LOUPE_MAX_ZOOM / LOUPE_MIN_ZOOM).powf(t.clamp(0.0, 1.0))
}

fn scene_nodes_have_continuous_sim(nodes: &[tutorlang::SceneNode]) -> bool {
    nodes.iter().any(|n| match &n.geom {
        tutorlang::NodeGeom::BodyProjection { .. }
        | tutorlang::NodeGeom::GraphProjection { .. }
        | tutorlang::NodeGeom::FieldProjection { .. } => true,
        tutorlang::NodeGeom::Group { children, .. } => scene_nodes_have_continuous_sim(children),
        _ => false,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_inline_scene_row<FSolve, FExplore, FReset, FLight>(
    state: Rc<RefCell<PlayerState>>,
    time_ms: Signal<f64>,
    source_version: Signal<u32>,
    gate_version: Signal<u32>,
    page_w_sig: Signal<f32>,
    board_ticks: BoardTicks,
    hovered_board: Rc<RefCell<Option<HoveredInlineBoard>>>,
    solve_gate: FSolve,
    on_enter_explore: FExplore,
    on_reset_board: FReset,
    is_light: FLight,
    view_ids: Vec<String>,
    height_px: f32,
    frameless: bool,
) -> View
where
    FSolve: Fn(u32, String) + Clone + 'static,
    FExplore: Fn(String) + Clone + 'static,
    FReset: Fn(String) + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    let n_cols = view_ids.len();
    let mut row = view().flex_row().gap_3();
    for (col_idx, vid) in view_ids.into_iter().enumerate() {
        let board_tick = board_ticks.signal_for(&vid);
        let gpu_tick = board_ticks.gpu_signal_for(&vid);
        let ticks_key = board_ticks.clone();
        let ticks_hover = board_ticks.clone();
        let ticks_down = board_ticks.clone();
        let ticks_move = board_ticks.clone();
        let ticks_end = board_ticks.clone();
        let ticks_layout = board_ticks.clone();
        let vid_layout = vid.clone();
        let vid_draw = vid.clone();
        let vid_down = vid.clone();
        let vid_move = vid.clone();
        let vid_end = vid.clone();
        let vid_hover = vid.clone();
        let vid_reset_vis = vid.clone();
        let vid_reset_act = vid.clone();
        let st_draw = state.clone();
        let st_down = state.clone();
        let st_hover = state.clone();
        let st_move = state.clone();
        let st_end = state.clone();
        let st_reset_vis = state.clone();
        let solve_end = solve_gate.clone();
        let explore_move = on_enter_explore.clone();
        let reset_click = on_reset_board.clone();
        let view_w = signal(560.0_f64);
        let view_h = signal(height_px as f64);
        let vid_pinch = vid.clone();
        let st_pinch = state.clone();
        let hovered_board_move = hovered_board.clone();
        let hovered_board_leave = hovered_board.clone();
        let vid_leave = vid.clone();
        let hovered_id = signal(Option::<String>::None);
        let active_id = signal(Option::<String>::None);
        let selected_id = signal(Option::<String>::None);
        let selected_curve_id = signal(Option::<String>::None);
        let active_trace = signal(Option::<(String, [f64; 2])>::None);
        let hovered_poi = signal(Option::<[f64; 2]>::None);
        let pinned_pois = signal(Vec::<[f64; 2]>::new());
        let alt_held = signal(false);
        let active_orbit = signal(Option::<OrbitDrag>::None);
        let active_pan = signal(Option::<Pan2DDrag>::None);
        let active_loupe_drag = signal(false);
        let loupe_tick = signal(0_u64);
        let st_key = state.clone();
        let vid_key = vid.clone();
        let explore_key = on_enter_explore.clone();

        // 2D 静态背景层（底色 + 坐标网格 + 坐标轴 + 刻度文字）的派生键：
        // 借助 `computed` 的 `PartialEq` 截断，拖拽前景图元时背景键不变，背景 Canvas 零重绘。
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Bg2dKey {
            bounds_bits: Option<[u64; 4]>,
            axes: bool,
            grid: tutorlang::GridKind,
            x_step_pi: bool,
            light: bool,
            w_bits: u64,
            h_bits: u64,
        }
        let st_bg_key = state.clone();
        let vid_bg_key = vid.clone();
        let bg_key = computed(move || {
            let _tick = board_tick.get();
            let _source = source_version.get();
            let w = view_w.get();
            let h = view_h.get();
            let light = is_light();
            let r = st_bg_key.borrow();
            let view_cam = r.view_camera(&vid_bg_key);
            let (bounds_bits, axes, grid, x_step_pi) = match r.d2_views.get(&vid_bg_key) {
                Some(v)
                    if !v.program.view_bounds.is_3d
                        && !crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree) =>
                {
                    let eff = view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &v.tree,
                        v.program.bounds,
                        &v.program.view_bounds,
                    ));
                    (
                        Some(eff.map(f64::to_bits)),
                        v.program.axes,
                        v.program.grid,
                        v.program.x_step_pi,
                    )
                }
                _ => (None, false, tutorlang::GridKind::Cartesian, false),
            };
            Bg2dKey {
                bounds_bits,
                axes,
                grid,
                x_step_pi,
                light,
                w_bits: w.to_bits(),
                h_bits: h.to_bits(),
            }
        });

        // 2D 关键点（POI）派生缓存：未选中曲线时直接返回空（零开销、零杂乱灰点），
        // 点击选中某条曲线后仅计算该曲线的截距/横截交点/极值，并按 14px 屏幕最小间距去重。
        let st_pois = state.clone();
        let vid_pois = vid.clone();
        let cached_pois = computed(move || {
            let Some(sel_curve) = selected_curve_id.get() else {
                return std::sync::Arc::new(Vec::new());
            };
            let _tick = board_tick.get();
            let _source = source_version.get();
            let w = view_w.get();
            let h = view_h.get();
            let r = st_pois.borrow();
            let view_cam = r.view_camera(&vid_pois);
            let pois = r
                .d2_views
                .get(&vid_pois)
                .filter(|v| {
                    !v.program.view_bounds.is_3d
                        && !crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
                })
                .map(|v| {
                    let eff = view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &v.tree,
                        v.program.bounds,
                        &v.program.view_bounds,
                    ));
                    compute_d2_pois_for_curve(&v.tree, Some(&sel_curve), eff, w, h)
                })
                .unwrap_or_default();
            std::sync::Arc::new(pois)
        });

        let st_background = state.clone();
        let vid_background = vid.clone();
        let background = canvas(move || {
            let key = bg_key.get();
            let r = st_background.borrow();
            let allow_aniso = r.d2_views.get(&vid_background).is_some_and(|v| {
                crate::scene_2d::view_allows_anisotropic_2d(&v.tree, &v.program.view_bounds)
            });
            let axes_2d = key.bounds_bits.map(|b| {
                (
                    b.map(f64::from_bits),
                    key.axes,
                    key.grid,
                    key.x_step_pi,
                    allow_aniso,
                )
            });
            let custom_bg = r.d2_views.get(&vid_background).and_then(|v| v.program.bg);
            draw_inline_view_background(
                &r.world,
                &vid_background,
                axes_2d,
                f64::from_bits(key.w_bits),
                f64::from_bits(key.h_bits),
                key.light,
                frameless,
                custom_bg,
            )
        })
        .test_id("tutor-board-background")
        .absolute()
        .inset_0()
        .pointer_events(PointerEvents::None);

        // 2D 拖拽期间静态前景层键：拖拽首帧分离动/静节点后，静态层键保持恒定 -> 静态前景 Canvas 零重绘，
        // 顶层动态 Canvas 仅绘变化图元（如单点 P + 坐标气泡），触发 nsh-platform-macos 紧凑 CALayer 脏区优化。
        let st_static_key = state.clone();
        let vid_static_key = vid.clone();
        let static_fg_key = computed(move || {
            let _tick = board_tick.get();
            let bg = bg_key.get();
            let r = st_static_key.borrow();
            let has_sims = r
                .d2_views
                .get(&vid_static_key)
                .is_some_and(|v| crate::sim_engine::tree_has_sims(&v.tree));
            let active_drag = r.drag.as_ref().filter(|d| d.hit.card_id == vid_static_key);
            if let Some(drag) = active_drag
                && !has_sims
                && drag.hit.drag_3d_plane_z.is_none()
                && let Some(mask) = drag.dynamic_node_mask.as_ref()
                && mask.iter().any(|&is_dyn| !is_dyn)
            {
                Some((drag.start_wall_ms.to_bits(), mask.clone(), bg))
            } else {
                None
            }
        });

        let st_gpu = state.clone();
        let vid_gpu = vid.clone();
        let sim_gpu_canvas = canvas(move || {
            let _gt = gpu_tick.get();
            let _bt = board_tick.get();
            let _s = source_version.get();
            let w = view_w.get();
            let h = view_h.get();
            let _light = is_light();
            let r = st_gpu.borrow();
            let Some(v) = r.d2_views.get(&vid_gpu) else {
                return Painter::new();
            };
            if !crate::sim_engine::tree_has_gpu_sims(&v.tree)
                || v.program.view_bounds.is_3d
                || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
            {
                return Painter::new();
            }
            let body = inline_board_bounds(w.max(1.0), h.max(1.0));
            let view_cam = r.view_camera(&vid_gpu);
            let eff = view_cam.apply_2d_bounds(resolve_2d_bounds(
                &v.tree,
                v.program.bounds,
                &v.program.view_bounds,
            ));
            let vp = crate::scene_2d::MathViewport::from_body(body, eff);
            r.sims
                .draw_gpu_surfaces(Painter::new(), &vid_gpu, &v.tree, vp)
        })
        .test_id("tutor-board-sim-gpu")
        .absolute()
        .inset_0()
        .z_index(1)
        .pointer_events(PointerEvents::None);

        let st_static_fg = state.clone();
        let vid_static_fg = vid.clone();
        let static_fg = canvas(move || {
            let Some((_, mask, bg)) = static_fg_key.get() else {
                return Painter::new();
            };
            let r = st_static_fg.borrow();
            let frame = r.timeline.evaluate_at(time_ms.get_untracked());
            let is_classroom = r.study_mode == crate::reader_state::StudyMode::Classroom;
            let view_cam = r.view_camera(&vid_static_fg);
            let d2_info = r.d2_views.get(&vid_static_fg).map(|v| D2RenderView {
                view_id: &vid_static_fg,
                tree: &v.tree,
                bounds: v.program.bounds,
                view_bounds: &v.program.view_bounds,
                orbit_angles: v.orbit_angles,
                camera: &view_cam,
                axes: v.program.axes,
                grid: v.program.grid,
                x_step_pi: v.program.x_step_pi,
                draw_2d_axes: false,
                layer_filter: D2LayerFilter::StaticOnly(&mask),
                show_box: v.program.show_box,
                show_xy_plane: v.program.show_xy_plane,
                bg: v.program.bg,
                is_classroom,
                sims: None,
                target: crate::scene_renderer::RenderBackendTarget::LiveSurface,
            });
            draw_inline_view_foreground(
                Painter::new(),
                &r.world,
                d2_info,
                &vid_static_fg,
                &frame,
                f64::from_bits(bg.w_bits),
                f64::from_bits(bg.h_bits),
                bg.light,
                &view_cam,
                D2InteractionOverlay::default(),
                false,
            )
        })
        .test_id("tutor-board-static-fg")
        .absolute()
        .inset_0()
        .z_index(2)
        .pointer_events(PointerEvents::None);

        let inline_canvas = canvas(move || {
            let _tick = board_tick.get();
            let _lt = loupe_tick.get();
            let _s = source_version.get();
            let _g = gate_version.get();
            let t_now = time_ms.get();
            let hov = hovered_id.get();
            let act = active_id.get();
            let sel = selected_id.get();
            let sel_curve = selected_curve_id.get();
            let trace_pt = active_trace.get().map(|(_, pt)| pt);
            let hov_poi = hovered_poi.get();
            let pins = pinned_pois.get();
            let pois = if sel_curve.is_some() {
                Some(cached_pois.get())
            } else {
                None
            };
            let r = st_draw.borrow();
            let frame = r.timeline.evaluate_at(t_now);
            let is_classroom = r.study_mode == crate::reader_state::StudyMode::Classroom;
            let view_cam = r.view_camera(&vid_draw);
            let has_sims = r
                .d2_views
                .get(&vid_draw)
                .is_some_and(|v| crate::sim_engine::tree_has_sims(&v.tree));
            let drag_dyn_mask = if has_sims {
                None
            } else {
                r.drag
                    .as_ref()
                    .filter(|d| d.hit.card_id == vid_draw && d.hit.drag_3d_plane_z.is_none())
                    .and_then(|d| d.dynamic_node_mask.as_deref())
                    .filter(|m| m.iter().any(|&is_dyn| !is_dyn))
            };
            let layer_filter = match drag_dyn_mask {
                Some(mask) => D2LayerFilter::DynamicOnly(mask),
                None => D2LayerFilter::All,
            };
            let d2_info = r.d2_views.get(&vid_draw).map(|v| D2RenderView {
                view_id: &vid_draw,
                tree: &v.tree,
                bounds: v.program.bounds,
                view_bounds: &v.program.view_bounds,
                orbit_angles: v.orbit_angles,
                camera: &view_cam,
                axes: v.program.axes,
                grid: v.program.grid,
                x_step_pi: v.program.x_step_pi,
                draw_2d_axes: false,
                layer_filter,
                show_box: v.program.show_box,
                show_xy_plane: v.program.show_xy_plane,
                bg: v.program.bg,
                is_classroom,
                sims: Some(&r.sims),
                target: crate::scene_renderer::RenderBackendTarget::LiveSurface,
            });
            let mut painter = draw_inline_view_foreground(
                Painter::new(),
                &r.world,
                d2_info,
                &vid_draw,
                &frame,
                view_w.get(),
                view_h.get(),
                is_light(),
                &view_cam,
                D2InteractionOverlay {
                    hovered_id: hov.as_deref(),
                    active_id: act.as_deref(),
                    selected_id: sel.as_deref(),
                    selected_curve_id: sel_curve.as_deref(),
                    trace_point: trace_pt,
                    hovered_poi: hov_poi,
                    cached_pois: pois.as_deref().map(|v| v.as_slice()),
                    pinned_pois: &pins,
                },
                true,
            );
            // 场景 2 科学显微镜：在 2D/3D 主画板上叠加取景圆环、十字准星与光学引线
            if let Some(loupe) = r.view_loupes.get(&vid_draw)
                && loupe.active
            {
                let body = inline_board_bounds(view_w.get().max(1.0), view_h.get().max(1.0));
                if let Some((rx, ry, reticle_r)) = r.resolve_view_reticle(&vid_draw, body) {
                    painter = crate::scene_renderer::draw_loupe_reticle_overlay(
                        painter,
                        rx,
                        ry,
                        reticle_r,
                        loupe.pinned,
                        is_light(),
                    );
                }
            }
            painter
        })
        .test_id("tutor-board-foreground")
        .focusable(true)
        .z_index(3)
        .flex_1()
        .h(px(height_px))
        .on_key_down(move |e: &KeyEvent| {
            alt_held.set(e.modifiers.alt);
            if e.key.as_str() == "Escape" {
                let closed_loupe = {
                    let mut r = st_key.borrow_mut();
                    if let Some(l) = r.view_loupes.get_mut(&vid_key)
                        && l.active
                    {
                        l.active = false;
                        l.pinned = false;
                        l.card_offset = [0.0, 0.0];
                        l.gpu_surface = None;
                        true
                    } else {
                        false
                    }
                };
                if closed_loupe {
                    loupe_tick.update(|v| *v += 1);
                    board_tick.update(|v| *v += 1);
                    return;
                }
                let closed_inst = st_key.borrow_mut().open_instruments.remove(&vid_key);
                if closed_inst {
                    board_tick.update(|v| *v += 1);
                    return;
                }
                batch(|| {
                    if selected_id.get_untracked().is_some() {
                        selected_id.set(None);
                    }
                    if selected_curve_id.get_untracked().is_some() {
                        selected_curve_id.set(None);
                    }
                    active_trace.set(None);
                });
                return;
            }
            // 悬停时间观察快捷键（Space 暂停/继续、`.` 单步、`[`/`]` 显微镜未开时切倍速）
            if e.key.as_str() == " " || e.key.as_str() == "Space" {
                let has_sims = st_key.borrow().scene_has_sims(&vid_key);
                if has_sims {
                    let was_cdp = ticks_key.is_cdp_paused();
                    let was_paused = st_key.borrow().scene_time_state(&vid_key).0;
                    let affected = if was_cdp && !was_paused {
                        ticks_key.clear_cdp_paused();
                        st_key.borrow().scene_views(&vid_key)
                    } else {
                        let (paused, aff) = st_key.borrow_mut().toggle_scene_pause(&vid_key);
                        if !paused {
                            ticks_key.clear_cdp_paused();
                        }
                        aff
                    };
                    ticks_key.notify_boards_both(&affected);
                    ticks_key.wake_anim_clock();
                    return;
                }
            }
            if e.key.as_str() == "." {
                let has_sims = st_key.borrow().scene_has_sims(&vid_key);
                if has_sims {
                    let sizes = ticks_key.view_sizes_snapshot();
                    let pr = nsh_core::prelude::pixel_ratio() as f64;
                    let affected =
                        st_key
                            .borrow_mut()
                            .step_scene_once(&vid_key, Some(&sizes), pr, is_light());
                    ticks_key.notify_boards_both(&affected);
                    return;
                }
            }
            if matches!(e.key.as_str(), "[" | "-" | "]" | "=" | "+") {
                let mult = if matches!(e.key.as_str(), "[" | "-") {
                    1.0 / 1.25
                } else {
                    1.25
                };
                let zoomed_loupe = {
                    let mut r = st_key.borrow_mut();
                    if let Some(l) = r.view_loupes.get_mut(&vid_key)
                        && l.active
                    {
                        let next_z = (l.target_zoom * mult).clamp(LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
                        l.start_zoom_to(next_z, nsh_core::time::unix_ms(), 120.0);
                        true
                    } else {
                        false
                    }
                };
                if zoomed_loupe {
                    loupe_tick.update(|v| *v += 1);
                    ticks_key.wake_anim_clock();
                    return;
                }
                if matches!(e.key.as_str(), "[" | "]") && st_key.borrow().scene_has_sims(&vid_key) {
                    let delta = if e.key.as_str() == "[" { -1 } else { 1 };
                    let (_, affected) = st_key.borrow_mut().cycle_scene_speed(&vid_key, delta);
                    ticks_key.notify_boards(&affected);
                    ticks_key.wake_anim_clock();
                    return;
                }
            }
            let (dx_dir, dy_dir) = match e.key.as_str() {
                "ArrowLeft" => (-1.0, 0.0),
                "ArrowRight" => (1.0, 0.0),
                "ArrowUp" => (0.0, 1.0),
                "ArrowDown" => (0.0, -1.0),
                _ => return,
            };
            let Some(sel_node) = selected_id.get_untracked() else {
                return;
            };
            let mut r = st_key.borrow_mut();
            let view_cam = r.view_camera(&vid_key);
            let mut nudged = false;
            if let Some(d2_view) = r.d2_views.get_mut(&vid_key) {
                let eff = view_cam.apply_2d_bounds(d2_view.program.bounds);
                let step_mul = if e.modifiers.shift { 0.06 } else { 0.015 };
                let step_x = (eff[1] - eff[0]).abs() * step_mul;
                let step_y = (eff[3] - eff[2]).abs() * step_mul;
                if let Some(node) = d2_view.tree.get(&sel_node) {
                    let cur = [node.transform.x, node.transform.y];
                    let target = [cur[0] + dx_dir * step_x, cur[1] + dy_dir * step_y];
                    if let Ok(mut sess) =
                        DragSession::begin(&sel_node, cur, &d2_view.state, &d2_view.tree, |st| {
                            d2_view.program.eval_tree(st)
                        })
                        && sess
                            .update(target, |st| d2_view.program.eval_tree(st))
                            .is_ok()
                        && let Ok((fst, ftree)) = sess.finish(|st| d2_view.program.eval_tree(st))
                    {
                        d2_view.state = fst;
                        d2_view.tree = ftree;
                        d2_view.transition = None;
                        nudged = true;
                    }
                }
            }
            if nudged {
                let sibs = r.propagate_scene_state(&vid_key);
                drop(r);
                batch(|| {
                    explore_key(vid_key.clone());
                    board_tick.update(|v| *v += 1);
                    ticks_key.notify_boards(&sibs);
                });
            }
        })
        .cursor({
            let st_cur = state.clone();
            let vid_cur = vid.clone();
            move || {
                let _lt = loupe_tick.get();
                if active_id.get().is_some()
                    || active_orbit.get().is_some()
                    || active_pan.get().is_some()
                    || active_loupe_drag.get()
                {
                    Cursor::Grabbing
                } else if st_cur
                    .borrow()
                    .view_loupes
                    .get(&vid_cur)
                    .is_some_and(|l| l.active && !l.pinned)
                {
                    Cursor::Crosshair
                } else if hovered_id.get().is_some() {
                    Cursor::Grab
                } else {
                    Cursor::Default
                }
            }
        })
        .on_layout(move |b: &Bounds<Points>| {
            let bw = b.size.width.0 as f64;
            let bh = b.size.height.0 as f64;
            if bw > 0.0 && bh > 0.0 {
                ticks_layout.set_view_size(&vid_layout, bw, bh);
            }
            batch(|| {
                if bw > 0.0 {
                    view_w.set(bw);
                }
                if bh > 0.0 {
                    view_h.set(bh);
                }
            });
        })
        // 内嵌画布不挂 .on_wheel：nsh 契约下子元素监听 on_wheel 会直接拦截普通滚轮/双指滑动，
        // 导致外层文档 scroll() 无法滚动。原生触控板捏合由下方 .on_pinch 处理，
        // Cmd/Ctrl + 滚轮缩放由外层 scroll() 作为无侵入观察者统一路由给当前悬停画布。
        .on_pinch(move |e: &nsh_core::prelude::PinchEvent| {
            // 原生触控板双指捏合缩放（纯观察层操作，不改动 ModelState，不打断播讲）
            let delta = e.delta.0 as f64;
            if delta.abs() < 1e-4 {
                return;
            }
            let factor = 1.0 + delta;
            let w = view_w.get_untracked().max(1.0);
            let h = view_h.get_untracked().max(1.0);
            let nx = e.position.x.0 as f64 / w;
            let ny = e.position.y.0 as f64 / h;
            let mut r = st_pinch.borrow_mut();
            if !apply_view_zoom(&mut r, &vid_pinch, nx, ny, factor) {
                return;
            }
            drop(r);
            board_tick.update(|v| *v += 1);
        })
        .on_mouse_move(move |e: &MouseEvent| {
            let w = view_w.get_untracked().max(1.0);
            let h = view_h.get_untracked().max(1.0);
            let mx = e.position.x.0 as f64;
            let my = e.position.y.0 as f64;
            *hovered_board_move.borrow_mut() = Some(HoveredInlineBoard {
                view_id: vid_hover.clone(),
                nx: (mx / w).clamp(0.0, 1.0),
                ny: (my / h).clamp(0.0, 1.0),
            });
            let mut r = st_hover.borrow_mut();
            if r.drag.is_some() {
                drop(r);
                alt_held.set(e.modifiers.alt);
                return;
            }
            // 场景 2 科学显微镜随动扫视：未钉住时更新取景焦点世界坐标，120fps 实时追踪
            let loupe_scanning = r
                .view_loupes
                .get(&vid_hover)
                .is_some_and(|l| l.active && !l.pinned);
            if loupe_scanning {
                let view_cam = r.view_camera(&vid_hover);
                if let Some(d2_view) = r.d2_views.get(&vid_hover) {
                    let body = inline_board_bounds(w, h);
                    let is_3d = d2_view.program.view_bounds.is_3d
                        || crate::scene_3d::mesh_builder::scene_tree_has_3d(&d2_view.tree);
                    if is_3d {
                        let nx = ((mx - body.x) / body.width.max(1.0)).clamp(0.0, 1.0);
                        let ny = ((my - body.y) / body.height.max(1.0)).clamp(0.0, 1.0);
                        if let Some(l) = r.view_loupes.get_mut(&vid_hover) {
                            l.focus_screen_norm = Some([nx, ny]);
                        }
                    } else {
                        let eff_bounds = view_cam.apply_2d_bounds(resolve_2d_bounds(
                            &d2_view.tree,
                            d2_view.program.bounds,
                            &d2_view.program.view_bounds,
                        ));
                        let vp = crate::scene_2d::MathViewport::from_body(body, eff_bounds);
                        let (wx, wy) = vp.to_world(mx, my);
                        if let Some(l) = r.view_loupes.get_mut(&vid_hover) {
                            l.focus_world = Some([wx, wy]);
                        }
                    }
                    drop(r);
                    loupe_tick.update(|v| *v += 1);
                    ticks_hover.wake_anim_clock();
                    return;
                }
            }
            let view_cam = r.view_camera(&vid_hover);
            let is_3d_hover = is_view_3d(&r, &vid_hover);
            let (next_hover, next_poi) = match r.d2_views.get(&vid_hover) {
                Some(d2_view) if is_3d_hover => {
                    let body = inline_board_bounds(w, h);
                    let camera = crate::scene_3d::scene_3d_camera(
                        &d2_view.tree,
                        body,
                        &d2_view.program.view_bounds,
                        d2_view.orbit_angles,
                        &view_cam,
                    );
                    (
                        crate::scene_3d::hit_test_3d_draggable(&d2_view.tree, camera, mx, my)
                            .map(|(id, _)| id),
                        None,
                    )
                }
                Some(d2_view) => {
                    let eff_bounds = view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    ));
                    let hov = hit_test_inline_d2_view(
                        &vid_hover,
                        &d2_view.tree,
                        eff_bounds,
                        w,
                        h,
                        mx,
                        my,
                    )
                    .map(|h| h.node_id);
                    let poi = if hov.is_none()
                        && (selected_curve_id.get_untracked().is_some()
                            || !pinned_pois.get_untracked().is_empty())
                    {
                        let pois = cached_pois.get_untracked();
                        let pins = pinned_pois.get_untracked();
                        hit_test_cached_d2_poi(&pois, &pins, eff_bounds, w, h, mx, my)
                    } else {
                        None
                    };
                    (hov, poi)
                }
                None => (None, None),
            };
            drop(r);
            batch(|| {
                alt_held.set(e.modifiers.alt);
                hovered_poi.set(next_poi);
                hovered_id.set(next_hover);
            });
        })
        .on_mouse_leave(move |_: &MouseEvent| {
            {
                let mut hb = hovered_board_leave.borrow_mut();
                if hb.as_ref().is_some_and(|h| h.view_id == vid_leave) {
                    *hb = None;
                }
            }
            batch(|| {
                hovered_poi.set(None);
                hovered_id.set(None);
            });
        })
        .claim_leaf_touches_always()
        .on_responder_grant(move |e: &ResponderEvent| {
            let sx = e.location.x.0 as f64;
            let sy = e.location.y.0 as f64;
            let mut r = st_down.borrow_mut();
            let ep = r.interaction_epoch;
            r.active_drag_epoch = Some(ep);
            let view_cam = r.view_camera(&vid_down);
            // 1. 场景 2 科学显微镜点击仲裁（2D/3D 统一）：扫视态单击直接钉住；钉住态点中取景圈则拖动取景圈，点在圈外透传旋转/拖拽交互
            if let Some(loupe_snap) = r.view_loupes.get(&vid_down).cloned()
                && loupe_snap.active
                && let Some(d2_view) = r.d2_views.get(&vid_down)
            {
                let w = view_w.get_untracked().max(1.0);
                let h = view_h.get_untracked().max(1.0);
                let body = inline_board_bounds(w, h);
                let is_3d = d2_view.program.view_bounds.is_3d
                    || crate::scene_3d::mesh_builder::scene_tree_has_3d(&d2_view.tree);
                if is_3d {
                    let nx = ((sx - body.x) / body.width.max(1.0)).clamp(0.0, 1.0);
                    let ny = ((sy - body.y) / body.height.max(1.0)).clamp(0.0, 1.0);
                    if !loupe_snap.pinned {
                        if let Some(l) = r.view_loupes.get_mut(&vid_down) {
                            l.focus_screen_norm = Some([nx, ny]);
                            l.pinned = true;
                        }
                        drop(r);
                        loupe_tick.update(|v| *v += 1);
                        ticks_down.wake_anim_clock();
                        return;
                    } else {
                        let camera = crate::scene_3d::scene_3d_camera(
                            &d2_view.tree,
                            body,
                            &d2_view.program.view_bounds,
                            d2_view.orbit_angles,
                            &view_cam,
                        );
                        let hits_draggable =
                            crate::scene_3d::hit_test_3d_draggable(&d2_view.tree, camera, sx, sy)
                                .is_some();
                        if !hits_draggable {
                            let fnm = loupe_snap.focus_screen_norm.unwrap_or([0.5, 0.5]);
                            let rx = body.x + fnm[0].clamp(0.0, 1.0) * body.width;
                            let ry = body.y + fnm[1].clamp(0.0, 1.0) * body.height;
                            let reticle_r = (body.width.min(body.height) * 0.42
                                / loupe_snap.zoom.max(1.0))
                            .clamp(14.0, 56.0);
                            if (sx - rx).hypot(sy - ry) <= reticle_r + 8.0 {
                                drop(r);
                                active_loupe_drag.set(true);
                                return;
                            }
                        }
                    }
                } else {
                    let eff_bounds = view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    ));
                    let main_vp = crate::scene_2d::MathViewport::from_body(body, eff_bounds);
                    if !loupe_snap.pinned {
                        let (wx, wy) = main_vp.to_world(sx, sy);
                        if let Some(l) = r.view_loupes.get_mut(&vid_down) {
                            l.focus_world = Some([wx, wy]);
                            l.pinned = true;
                        }
                        drop(r);
                        loupe_tick.update(|v| *v += 1);
                        ticks_down.wake_anim_clock();
                        return;
                    } else {
                        // 钉住态下优先让位于场景内可拖拽物理对象（圆柱障碍物/滑块圆点），未命中可拖拽图元时再拖动取景环
                        let hits_draggable = hit_test_inline_d2_view(
                            &vid_down,
                            &d2_view.tree,
                            view_cam.apply_2d_bounds(d2_view.program.bounds),
                            w,
                            h,
                            sx,
                            sy,
                        )
                        .is_some();
                        if !hits_draggable {
                            let focus = loupe_snap.focus_world.unwrap_or([
                                0.5 * (eff_bounds[0] + eff_bounds[1]),
                                0.5 * (eff_bounds[2] + eff_bounds[3]),
                            ]);
                            let (rx, ry) = main_vp.to_screen(focus[0], focus[1]);
                            let half_w = ((eff_bounds[1] - eff_bounds[0])
                                .abs()
                                .min((eff_bounds[3] - eff_bounds[2]).abs())
                                * 0.5
                                / loupe_snap.zoom.max(1.0))
                            .max(0.05);
                            let reticle_r =
                                ((half_w * main_vp.scale) as f32).clamp(14.0, 56.0) as f64;
                            if (sx - rx as f64).hypot(sy - ry as f64) <= reticle_r + 8.0 {
                                drop(r);
                                active_loupe_drag.set(true);
                                return;
                            }
                        }
                    }
                }
            }
            // 2. 其次命中 D2/3D 可拖动图元（3D 视图走真实 3D 相机投影拾取）
            let is_3d_down = is_view_3d(&r, &vid_down);
            let mut drag_3d_camera: Option<(tutorlang::SpatialProjection, [f64; 2])> = None;
            let d2_hit = r.d2_views.get(&vid_down).and_then(|d2_view| {
                let w = view_w.get_untracked().max(1.0);
                let h = view_h.get_untracked().max(1.0);
                if is_3d_down {
                    let body = inline_board_bounds(w, h);
                    let camera = crate::scene_3d::scene_3d_camera(
                        &d2_view.tree,
                        body,
                        &d2_view.program.view_bounds,
                        d2_view.orbit_angles,
                        &view_cam,
                    );
                    crate::scene_3d::hit_test_3d_draggable(&d2_view.tree, camera, sx, sy).map(
                        |(node_id, world_3d)| {
                            let (hx, hy, _) = camera.project(world_3d);
                            drag_3d_camera = Some((camera, [f64::from(hx), f64::from(hy)]));
                            crate::scene_renderer::D2DragHit {
                                card_id: vid_down.clone(),
                                node_id,
                                body_rect: body,
                                bounds: [
                                    camera.bounds[0][0],
                                    camera.bounds[0][1],
                                    camera.bounds[1][0],
                                    camera.bounds[1][1],
                                ],
                                world_pos: [world_3d[0], world_3d[1]],
                                drag_3d_plane_z: Some(world_3d[2]),
                            }
                        },
                    )
                } else {
                    hit_test_inline_d2_view(
                        &vid_down,
                        &d2_view.tree,
                        view_cam.apply_2d_bounds(d2_view.program.bounds),
                        w,
                        h,
                        sx,
                        sy,
                    )
                }
            });
            let drag_begin_res = if let Some(hit) = d2_hit {
                let mut dragged_keys = std::collections::HashSet::new();
                if let Some(d2_view) = r.d2_views.get(&vid_down)
                    && let Some((node, _)) = d2_view.tree.get_with_world_transform(&hit.node_id)
                    && let Some(spec) = &node.drag
                {
                    crate::reader_state::collect_drag_spec_keys(spec, &mut dragged_keys);
                }
                let tel_begin = r.telemetry_for_view(&vid_down).clone();
                let init_drag_state = r.d2_views.get(&vid_down).map(|d2_view| {
                    r.seed_drag_state_from_telemetry(&vid_down, &d2_view.state, &dragged_keys)
                });
                if let Some(d2_view) = r.d2_views.get(&vid_down)
                    && let Some(init_st) = init_drag_state
                    && let Ok(session) = if let Some((cam, _)) = drag_3d_camera {
                        DragSession::begin_3d_screen(
                            &hit.node_id,
                            &init_st,
                            &d2_view.tree,
                            std::sync::Arc::new(move |p3| {
                                let (px, py, _) = cam.project(p3);
                                [f64::from(px), f64::from(py)]
                            }),
                            |st| {
                                let tel =
                                    PlayerState::overlay_drag_state_on_telemetry(&tel_begin, st);
                                d2_view.program.eval_tree_with_telemetry(st, &tel)
                            },
                        )
                    } else {
                        DragSession::begin(
                            &hit.node_id,
                            hit.world_pos,
                            &init_st,
                            &d2_view.tree,
                            |st| {
                                let tel =
                                    PlayerState::overlay_drag_state_on_telemetry(&tel_begin, st);
                                d2_view.program.eval_tree_with_telemetry(st, &tel)
                            },
                        )
                    }
                {
                    Some((hit, dragged_keys, d2_view.tree.nodes.clone(), session))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((hit, dragged_keys, base_nodes, session)) = drag_begin_res {
                let (anchor_sx, anchor_sy) = drag_3d_camera
                    .map(|(_, home_scr)| (home_scr[0], home_scr[1]))
                    .unwrap_or((sx, sy));
                let hit_id = hit.node_id.clone();
                r.drag = Some(ActiveD2Drag {
                    hit,
                    start_x: anchor_sx,
                    start_y: anchor_sy,
                    start_wall_ms: nsh_core::time::unix_ms(),
                    entered_explore: false,
                    last_active_path: "init".to_owned(),
                    dragged_keys,
                    base_nodes,
                    dynamic_node_mask: None,
                    session: Box::new(session),
                });
                drop(r);
                batch(|| {
                    selected_id.set(Some(hit_id.clone()));
                    active_id.set(Some(hit_id));
                });
            } else if is_3d_down
                && let Some(cam3d) = r.d2_views.get(&vid_down).map(|d2_view| {
                    let w = view_w.get_untracked().max(1.0);
                    let h = view_h.get_untracked().max(1.0);
                    let body = inline_board_bounds(w, h);
                    crate::scene_3d::scene_3d_camera(
                        &d2_view.tree,
                        body,
                        &d2_view.program.view_bounds,
                        d2_view.orbit_angles,
                        &view_cam,
                    )
                })
                && r.try_begin_body_drag_3d(
                    &vid_down,
                    cam3d,
                    view_w.get_untracked(),
                    view_h.get_untracked(),
                    sx,
                    sy,
                )
            {
                drop(r);
                board_tick.update(|v| *v += 1);
            } else if !is_3d_down
                && let Some(eff_bounds) = r.d2_views.get(&vid_down).map(|d2_view| {
                    view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    ))
                })
                && r.try_begin_body_drag_2d(
                    &vid_down,
                    eff_bounds,
                    view_w.get_untracked(),
                    view_h.get_untracked(),
                    sx,
                    sy,
                )
            {
                drop(r);
                board_tick.update(|v| *v += 1);
            } else if !is_view_3d(&r, &vid_down)
                && let Some(d2_view) = r.d2_views.get(&vid_down)
                && let Some(poi) = hit_test_cached_d2_poi(
                    &cached_pois.get_untracked(),
                    &pinned_pois.get_untracked(),
                    view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    )),
                    view_w.get_untracked(),
                    view_h.get_untracked(),
                    sx,
                    sy,
                )
            {
                // 2.5 点击关键点（POI）灰点：切换钉住/取消钉住坐标气泡
                drop(r);
                pinned_pois.update(|list| {
                    if let Some(idx) = list
                        .iter()
                        .position(|q| (q[0] - poi[0]).hypot(q[1] - poi[1]) < 2e-2)
                    {
                        list.remove(idx);
                    } else {
                        list.push(poi);
                    }
                });
            } else if !is_view_3d(&r, &vid_down)
                && let Some(d2_view) = r.d2_views.get(&vid_down)
                && let Some((cid, world_pt)) = hit_test_d2_curve(
                    &d2_view.tree,
                    view_cam.apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    )),
                    view_w.get_untracked(),
                    view_h.get_untracked(),
                    sx,
                    sy,
                )
            {
                // 2.6 点击/按住曲线：选中该曲线（仅显示其灰点）并进入沿线坐标追踪
                drop(r);
                batch(|| {
                    selected_id.set(None);
                    selected_curve_id.set(Some(cid.clone()));
                    active_trace.set(Some((cid, world_pt)));
                });
            } else if is_view_3d(&r, &vid_down) {
                // 3. 3D 视图：优先检测是否点击 x/y/z 轴端标签（一键平滑正交对齐），否则开始 Z-up 轨道旋转
                let body = inline_board_bounds(
                    view_w.get_untracked().max(1.0),
                    view_h.get_untracked().max(1.0),
                );
                let axis_opts = r
                    .world
                    .store
                    .get_node(&vid_down)
                    .and_then(|n| n.axis_options.as_ref());
                let axis_hit = r.d2_views.get(&vid_down).and_then(|d2_view| {
                    crate::scene_3d::hit_test_3d_axis_label(
                        &d2_view.tree,
                        body,
                        &d2_view.program.view_bounds,
                        d2_view.orbit_angles,
                        &view_cam,
                        d2_view.program.axes,
                        axis_opts,
                        sx,
                        sy,
                    )
                    .map(|axis| (axis, d2_view.orbit_angles))
                });
                if let Some((axis, base_angles)) = axis_hit {
                    // 目标绝对角：x -> 正视(0, 0)，y -> 侧视(π/2, 0)，z -> 俯视(0, MAX_PITCH)
                    let (target_yaw, target_pitch) = match axis {
                        0 => (0.0, 0.0),
                        1 => (std::f64::consts::FRAC_PI_2, 0.0),
                        _ => (0.0, crate::reader_state::ViewCameraState::MAX_PITCH_RAD),
                    };
                    let target_delta = [target_yaw - base_angles[0], target_pitch - base_angles[1]];
                    let now_wall = nsh_core::time::unix_ms();
                    r.view_camera_mut(&vid_down).start_orbit_to_delta(
                        target_delta,
                        now_wall,
                        260.0,
                    );
                    drop(r);
                    batch(|| {
                        board_tick.update(|v| *v += 1);
                        ticks_down.wake_anim_clock();
                    });
                    return;
                }
                let start_delta = view_cam.orbit_delta;
                let cam = r.view_camera_mut(&vid_down);
                cam.orbit_vel = [0.0, 0.0];
                cam.orbit_target_anim = None;
                drop(r);
                active_orbit.set(Some(OrbitDrag {
                    start_delta,
                    last_gdx: 0.0,
                    last_gdy: 0.0,
                    last_wall_ms: nsh_core::time::unix_ms(),
                    vel_rad_per_ms: [0.0, 0.0],
                }));
            } else if let Some(base) = view_base_2d_bounds(&r, &vid_down) {
                // 4. 统一全 2D 视图空白区拖拽平移（纯观察层操作，不打断播讲）
                let eff = view_cam.apply_2d_bounds(base);
                let start_pan = view_cam.pan_2d;
                drop(r);
                batch(|| {
                    selected_id.set(None);
                    selected_curve_id.set(None);
                    hovered_poi.set(None);
                    active_pan.set(Some(Pan2DDrag {
                        start_pan,
                        span_x: eff[1] - eff[0],
                        span_y: eff[3] - eff[2],
                    }));
                });
            }
        })
        .on_responder_move(move |e: &ResponderEvent| {
            {
                let r = st_move.borrow();
                if r.active_drag_epoch != Some(r.interaction_epoch) {
                    drop(r);
                    batch(|| {
                        active_loupe_drag.set(false);
                        active_orbit.set(None);
                        active_pan.set(None);
                        active_id.set(None);
                        active_trace.set(None);
                    });
                    return;
                }
            }
            if active_loupe_drag.get_untracked() {
                let w = view_w.get_untracked().max(1.0);
                let h = view_h.get_untracked().max(1.0);
                let sx = e.location.x.0 as f64;
                let sy = e.location.y.0 as f64;
                let mut r = st_move.borrow_mut();
                let view_cam = r.view_camera(&vid_move);
                if let Some(d2_view) = r.d2_views.get(&vid_move) {
                    let body = inline_board_bounds(w, h);
                    let is_3d = d2_view.program.view_bounds.is_3d
                        || crate::scene_3d::mesh_builder::scene_tree_has_3d(&d2_view.tree);
                    if is_3d {
                        let nx = ((sx - body.x) / body.width.max(1.0)).clamp(0.0, 1.0);
                        let ny = ((sy - body.y) / body.height.max(1.0)).clamp(0.0, 1.0);
                        if let Some(l) = r.view_loupes.get_mut(&vid_move) {
                            l.focus_screen_norm = Some([nx, ny]);
                        }
                    } else {
                        let eff = view_cam.apply_2d_bounds(resolve_2d_bounds(
                            &d2_view.tree,
                            d2_view.program.bounds,
                            &d2_view.program.view_bounds,
                        ));
                        let vp = crate::scene_2d::MathViewport::from_body(body, eff);
                        let (wx, wy) = vp.to_world(sx, sy);
                        if let Some(l) = r.view_loupes.get_mut(&vid_move) {
                            l.focus_world = Some([wx, wy]);
                        }
                    }
                }
                drop(r);
                loupe_tick.update(|v| *v += 1);
                ticks_move.wake_anim_clock();
                return;
            }
            if let Some((cid, _)) = active_trace.get_untracked() {
                let r = st_move.borrow();
                let next_pt = r.d2_views.get(&vid_move).and_then(|d2_view| {
                    let eff = r.view_camera(&vid_move).apply_2d_bounds(resolve_2d_bounds(
                        &d2_view.tree,
                        d2_view.program.bounds,
                        &d2_view.program.view_bounds,
                    ));
                    trace_d2_curve_point(
                        &d2_view.tree,
                        &cid,
                        &cached_pois.get_untracked(),
                        eff,
                        view_w.get_untracked(),
                        view_h.get_untracked(),
                        e.location.x.0 as f64,
                        e.location.y.0 as f64,
                    )
                });
                drop(r);
                if let Some(pt) = next_pt {
                    active_trace.set(Some((cid, pt)));
                }
                return;
            }
            let gdx = e.gesture.delta.x.0 as f64;
            let gdy = e.gesture.delta.y.0 as f64;
            let mut r = st_move.borrow_mut();
            if let Some(mut orbit) = active_orbit.get_untracked() {
                let now_wall = nsh_core::time::unix_ms();
                let dt = (now_wall - orbit.last_wall_ms).max(1.0);
                if dt < 120.0 {
                    let inst_vy = ((gdx - orbit.last_gdx) * 0.01) / dt;
                    let inst_vp = ((gdy - orbit.last_gdy) * 0.01) / dt;
                    orbit.vel_rad_per_ms = [
                        orbit.vel_rad_per_ms[0] * 0.35 + inst_vy * 0.65,
                        orbit.vel_rad_per_ms[1] * 0.35 + inst_vp * 0.65,
                    ];
                } else {
                    orbit.vel_rad_per_ms = [0.0, 0.0];
                }
                orbit.last_gdx = gdx;
                orbit.last_gdy = gdy;
                orbit.last_wall_ms = now_wall;

                let cam = r.view_camera_mut(&vid_move);
                cam.reset_anim = None;
                cam.orbit_target_anim = None;
                cam.orbit_vel = [0.0, 0.0];
                cam.orbit_delta = [
                    orbit.start_delta[0] + gdx * 0.01,
                    (orbit.start_delta[1] + gdy * 0.01).clamp(
                        -crate::reader_state::ViewCameraState::MAX_PITCH_RAD,
                        crate::reader_state::ViewCameraState::MAX_PITCH_RAD,
                    ),
                ];
                active_orbit.set(Some(orbit));
                drop(r);
                board_tick.update(|v| *v += 1);
                return;
            }
            if let Some(pan) = active_pan.get_untracked() {
                let w = view_w.get_untracked().max(1.0);
                let h = view_h.get_untracked().max(1.0);
                let cam = r.view_camera_mut(&vid_move);
                cam.reset_anim = None;
                cam.pan_2d = [
                    pan.start_pan[0] - (gdx / w) * pan.span_x,
                    pan.start_pan[1] + (gdy / h) * pan.span_y,
                ];
                drop(r);
                board_tick.update(|v| *v += 1);
                return;
            }
            if r.update_body_drag_2d(gdx, gdy) {
                drop(r);
                board_tick.update(|v| *v += 1);
                return;
            }
            if let Some(ActiveD2Drag {
                hit,
                start_x,
                start_y,
                start_wall_ms,
                mut entered_explore,
                mut last_active_path,
                dragged_keys,
                base_nodes,
                mut dynamic_node_mask,
                mut session,
            }) = r.drag.take()
            {
                let now_wall = nsh_core::time::unix_ms();
                let dist = (gdx * gdx + gdy * gdy).sqrt();
                let mut should_notify_explore = None;
                // 位移 > 6px 或长按 ≥ 120ms 才进入探索暂停（防误触一瞬打断播放）
                if !entered_explore && (dist > 6.0 || now_wall - start_wall_ms >= 120.0) {
                    entered_explore = true;
                    let is_gate_target = matches!(
                        &r.playback_mode,
                        PlaybackMode::WaitingAtGate { board_id, .. } if board_id == &hit.card_id
                    );
                    if !r.beats.is_empty() && !is_gate_target {
                        should_notify_explore = Some(hit.card_id.clone());
                    }
                }
                let world_pos = if hit.drag_3d_plane_z.is_some() {
                    // 3D 视图直接在屏幕像素空间求解，支持 X/Y/Z 任意轴向与空间曲面拖拽
                    [start_x + gdx, start_y + gdy]
                } else {
                    let raw_world = screen_to_d2_world(&hit, start_x + gdx, start_y + gdy);
                    let eff_bounds = r
                        .d2_views
                        .get(&hit.card_id)
                        .map(|v| {
                            r.view_camera(&hit.card_id)
                                .apply_2d_bounds(v.program.bounds)
                        })
                        .unwrap_or(hit.bounds);
                    soft_snap_d2_world(
                        raw_world,
                        eff_bounds,
                        view_w.get_untracked(),
                        view_h.get_untracked(),
                        alt_held.get_untracked(),
                    )
                };
                let tel_snap = r.telemetry_for_view(&hit.card_id).clone();
                let mut preview_for_sim: Option<tutorlang::ModelState> = None;
                if let Some(d2_view) = r.d2_views.get_mut(&hit.card_id) {
                    // 合并当前正在自动播放且未被本次拖拽控制的状态键，避免拖拽其他参数时把自动动画拉回旧相位
                    let live_drivers: Vec<(String, serde_json::Value)> = d2_view
                        .program
                        .state_drivers
                        .iter()
                        .filter(|d| d.playing && !dragged_keys.contains(&d.key))
                        .filter_map(|d| {
                            d2_view
                                .state
                                .get(&d.key)
                                .map(|v| (d.key.clone(), v.clone()))
                        })
                        .collect();
                    let eval_with_live = |st: &tutorlang::ModelState| {
                        if live_drivers.is_empty() {
                            let tel = PlayerState::overlay_drag_state_on_telemetry(&tel_snap, st);
                            d2_view.program.eval_tree_with_telemetry(st, &tel)
                        } else {
                            let mut merged = st.clone();
                            for (k, v) in &live_drivers {
                                merged.insert(k.clone(), v.clone());
                            }
                            let tel =
                                PlayerState::overlay_drag_state_on_telemetry(&tel_snap, &merged);
                            d2_view.program.eval_tree_with_telemetry(&merged, &tel)
                        }
                    };
                    if let Ok(mut df) = session.update(world_pos, eval_with_live) {
                        for (k, v) in &live_drivers {
                            df.preview_state.insert(k.clone(), v.clone());
                        }
                        if let Some(ms) = df.branch_transition_ms
                            && ms > 1.0
                            && df.active_path != last_active_path
                            && last_active_path != "init"
                        {
                            d2_view.transition = Some(crate::reader_state::D2SpringTransition {
                                from_tree: d2_view.tree.clone(),
                                to_tree: df.tree.clone(),
                                start_wall_ms: now_wall,
                                duration_ms: ms,
                            });
                        } else if d2_view.transition.is_some() {
                            if let Some(tr) = &mut d2_view.transition {
                                tr.to_tree = df.tree.clone();
                            }
                        } else {
                            if hit.drag_3d_plane_z.is_none()
                                && df.tree.nodes.len() == base_nodes.len()
                            {
                                let mask: Vec<bool> = df
                                    .tree
                                    .nodes
                                    .iter()
                                    .zip(base_nodes.iter())
                                    .map(|(cur, base)| cur.id == hit.node_id || cur != base)
                                    .collect();
                                if let Some(prev) = &mut dynamic_node_mask {
                                    for (p, m) in prev.iter_mut().zip(mask) {
                                        *p |= m;
                                    }
                                } else {
                                    dynamic_node_mask = Some(mask);
                                }
                            } else {
                                dynamic_node_mask = None;
                            }
                            d2_view.tree = df.tree;
                        }
                        last_active_path = df.active_path;
                        preview_for_sim = Some(df.preview_state.clone());
                        d2_view.state = df.preview_state;
                    }
                }
                let card_for_sync = hit.card_id.clone();
                let keys_for_sim = dragged_keys.clone();
                r.drag = Some(ActiveD2Drag {
                    hit,
                    start_x,
                    start_y,
                    start_wall_ms,
                    entered_explore,
                    last_active_path,
                    dragged_keys,
                    base_nodes,
                    dynamic_node_mask,
                    session,
                });
                let has_transition = r
                    .d2_views
                    .get(&card_for_sync)
                    .is_some_and(|v| v.transition.is_some());
                let mut sibs = r.propagate_scene_state(&card_for_sync);
                if let Some(ref preview_st) = preview_for_sim {
                    for s in
                        r.apply_drag_scalar_writebacks(&card_for_sync, preview_st, &keys_for_sim)
                    {
                        if !sibs.contains(&s) {
                            sibs.push(s);
                        }
                    }
                }
                drop(r);
                batch(|| {
                    if let Some(bid) = should_notify_explore {
                        explore_move(bid);
                    }
                    board_tick.update(|v| *v += 1);
                    ticks_move.notify_boards(&sibs);
                    if has_transition {
                        ticks_move.wake_anim_clock();
                    }
                });
            }
        })
        .on_responder_end({
            let st_end = st_end.clone();
            move |_: &ResponderEvent| {
                {
                    let mut r = st_end.borrow_mut();
                    let still_valid = r.active_drag_epoch == Some(r.interaction_epoch);
                    r.active_drag_epoch = None;
                    if !still_valid {
                        drop(r);
                        batch(|| {
                            active_loupe_drag.set(false);
                            active_orbit.set(None);
                            active_pan.set(None);
                            active_id.set(None);
                            active_trace.set(None);
                        });
                        return;
                    }
                }
                let released_orbit = active_orbit.get_untracked();
                let mut solved_seq: Option<u32> = None;
                let mut changed = false;
                let mut wake_anim = false;
                let mut sibs_end: Vec<String> = Vec::new();
                {
                    let mut r = st_end.borrow_mut();
                    if let Some(orbit) = released_orbit {
                        let now_wall = nsh_core::time::unix_ms();
                        if now_wall - orbit.last_wall_ms < 80.0 {
                            r.view_camera_mut(&vid_end)
                                .start_orbit_inertia(orbit.vel_rad_per_ms, now_wall);
                            changed = true;
                            wake_anim = true;
                        }
                    }
                    if r.end_body_drag_2d() {
                        changed = true;
                    }
                    let frame = r.timeline.evaluate_at(time_ms.get_untracked());
                    if let Some(ActiveD2Drag {
                        hit,
                        dragged_keys,
                        session,
                        ..
                    }) = r.drag.take()
                    {
                        let tel_snap = r.telemetry_for_view(&hit.card_id).clone();
                        let finished_opt = if let Some(d2_view) = r.d2_views.get_mut(&hit.card_id) {
                            let release_tree = d2_view.tree.clone();
                            let drop_ms = session.last_frame().drop_transition_ms;
                            let live_drivers: Vec<(String, serde_json::Value)> = d2_view
                                .program
                                .state_drivers
                                .iter()
                                .filter(|d| d.playing && !dragged_keys.contains(&d.key))
                                .filter_map(|d| {
                                    d2_view
                                        .state
                                        .get(&d.key)
                                        .map(|v| (d.key.clone(), v.clone()))
                                })
                                .collect();
                            let eval_with_live = |st: &tutorlang::ModelState| {
                                if live_drivers.is_empty() {
                                    let tel =
                                        PlayerState::overlay_drag_state_on_telemetry(&tel_snap, st);
                                    d2_view.program.eval_tree_with_telemetry(st, &tel)
                                } else {
                                    let mut merged = st.clone();
                                    for (k, v) in &live_drivers {
                                        merged.insert(k.clone(), v.clone());
                                    }
                                    let tel = PlayerState::overlay_drag_state_on_telemetry(
                                        &tel_snap, &merged,
                                    );
                                    d2_view.program.eval_tree_with_telemetry(&merged, &tel)
                                }
                            };
                            if let Ok((mut fst, ftree)) = session.finish(eval_with_live) {
                                for (k, v) in &live_drivers {
                                    fst.insert(k.clone(), v.clone());
                                }
                                // 若松手的是某个自动播放键，反算对应 elapsed_ms 以从松手位置无缝续播
                                for driver in &d2_view.program.state_drivers {
                                    if dragged_keys.contains(&driver.key)
                                        && let Some(dropped_val) =
                                            fst.get(&driver.key).and_then(|v| v.as_f64())
                                    {
                                        let init_val = d2_view
                                            .program
                                            .initial_state
                                            .get(&driver.key)
                                            .and_then(|v| v.as_f64())
                                            .unwrap_or(driver.min);
                                        d2_view.driver_elapsed_ms.insert(
                                            driver.key.clone(),
                                            driver.elapsed_for_value(init_val, dropped_val),
                                        );
                                    }
                                }
                                d2_view.state = fst.clone();
                                if let Some(ms) = drop_ms
                                    && ms > 1.0
                                {
                                    d2_view.transition =
                                        Some(crate::reader_state::D2SpringTransition {
                                            from_tree: release_tree,
                                            to_tree: ftree,
                                            start_wall_ms: nsh_core::time::unix_ms(),
                                            duration_ms: ms,
                                        });
                                    wake_anim = true;
                                } else {
                                    d2_view.transition = None;
                                    d2_view.tree = ftree;
                                }
                                Some(fst)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(fst) = finished_opt {
                            changed = true;
                            let card_for_sync = hit.card_id.clone();
                            if let Some(g) = frame.blocked_by_gate.as_ref()
                                && g.kind == GateKind::Expect
                                && g.card_id == hit.card_id
                                && !g.expected_state.is_empty()
                            {
                                if g.expected_state.iter().all(|(k, v)| fst.get(k) == Some(v)) {
                                    solved_seq = Some(g.seq);
                                } else if let PlaybackMode::WaitingAtGate { attempts, .. } =
                                    &mut r.playback_mode
                                {
                                    *attempts += 1;
                                }
                            }
                            sibs_end = r.propagate_scene_state(&card_for_sync);
                            for s in
                                r.apply_drag_scalar_writebacks(&card_for_sync, &fst, &dragged_keys)
                            {
                                if !sibs_end.contains(&s) {
                                    sibs_end.push(s);
                                }
                            }
                        }
                    }
                }
                batch(|| {
                    active_loupe_drag.set(false);
                    active_orbit.set(None);
                    active_pan.set(None);
                    active_id.set(None);
                    active_trace.set(None);
                    if let Some(seq) = solved_seq {
                        solve_end(seq, String::new());
                    } else if changed {
                        board_tick.update(|v| *v += 1);
                        ticks_end.notify_boards(&sibs_end);
                    }
                    if wake_anim {
                        ticks_end.wake_anim_clock();
                    }
                });
            }
        })
        .on_responder_terminate(move |_: &ResponderEvent| {
            let changed = st_end.borrow_mut().cancel_active_interaction();
            batch(|| {
                active_loupe_drag.set(false);
                active_orbit.set(None);
                active_pan.set(None);
                active_id.set(None);
                active_trace.set(None);
                if changed {
                    board_tick.update(|v| *v += 1);
                }
            });
        });

        // 画布右上角仅保留「还原」胶囊（平时静默不打扰，有拖拽/镜头改动或仿真需重演时一键复位全部状态）；
        // 时间与显微镜观察工具统一置于画布正下方 Tufte 图注行。
        let show_reset = computed(move || {
            let _t = board_tick.get();
            let r = st_reset_vis.borrow();
            r.is_board_explored(&vid_reset_vis) || r.has_sims_for_view(&vid_reset_vis)
        });
        let st_bg_light = state.clone();
        let vid_bg_light = vid.clone();
        let view_is_light = computed(move || {
            let _s = source_version.get();
            let bg = st_bg_light
                .borrow()
                .d2_views
                .get(&vid_bg_light)
                .and_then(|v| v.program.bg);
            match bg {
                Some(c) => crate::color::scene_color_is_light(c),
                None => is_light(),
            }
        });
        let st_reset_sim = state.clone();
        let ticks_reset_sim = board_ticks.clone();
        let reset_pill = when(
            move || show_reset.get(),
            move || {
                let reset = reset_click.clone();
                let bid = vid_reset_act.clone();
                let st_rs = st_reset_sim.clone();
                let ticks_rs = ticks_reset_sim.clone();
                button()
                    .test_id(&format!("btn-reset-board-{bid}"))
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .px(px(8.0))
                    .py(px(4.0))
                    .rounded(px(999.0))
                    .border_1()
                    .border_color(move || {
                        if view_is_light.get() {
                            rgba_hex(0xe2e8f0, 1.0)
                        } else {
                            rgba_hex(0x334155, 0.82)
                        }
                    })
                    .bg(move || {
                        if view_is_light.get() {
                            rgba_hex(0xffffff, 0.94)
                        } else {
                            rgba_hex(0x0f172a, 0.80)
                        }
                    })
                    .on_press(move || {
                        ticks_rs.clear_cdp_paused();
                        let affected = st_rs.borrow_mut().reset_scene_sims(&bid);
                        crate::scene_renderer::clear_point_trails_for_view(&bid);
                        reset(bid.clone());
                        ticks_rs.notify_boards_both(&affected);
                        ticks_rs.wake_anim_clock();
                    })
                    .child(render_icon(
                        || PlayerIcon::RotateLeft,
                        12.0,
                        move || {
                            if view_is_light.get() {
                                rgba_hex(0x475569, 1.0)
                            } else {
                                rgba_hex(0xcbd5e1, 0.95)
                            }
                        },
                    ))
                    .child(
                        text("还原")
                            .text_size(px(11.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(move || {
                                if view_is_light.get() {
                                    rgba_hex(0x334155, 1.0)
                                } else {
                                    rgba_hex(0xe2e8f0, 0.95)
                                }
                            }),
                    )
            },
        );
        let corner_reset = view()
            .flex_row()
            .items_center()
            .absolute()
            .top(px(8.0))
            .right(px(8.0))
            .z_index(6)
            .child(reset_pill);

        let st_loupe_active_flag = state.clone();
        let vid_loupe_active_flag = vid.clone();
        let loupe_is_active = computed(move || {
            let _lt = loupe_tick.get();
            let _bt = board_tick.get();
            let _s = source_version.get();
            st_loupe_active_flag
                .borrow()
                .view_loupes
                .get(&vid_loupe_active_flag)
                .is_some_and(|l| l.active)
        });

        // 场景 2 科学显微镜定位解（Tufte 边白优先外挂 → 窄屏画板内对角反遮挡降级 → 钉住态支持自由拖移）
        let st_loupe_place = state.clone();
        let vid_loupe_place = vid.clone();
        let loupe_placement =
            computed(move || {
                let _lt = loupe_tick.get();
                let _bt = board_tick.get();
                let _s = source_version.get();
                let bw = view_w.get().max(1.0) as f32;
                let bh = view_h.get().max(1.0) as f32;
                let pw = page_w_sig.get().max(bw);
                let r = st_loupe_place.borrow();
                let Some(l) = r.view_loupes.get(&vid_loupe_place) else {
                    return compute_loupe_placement(
                        bw,
                        bh,
                        bw * 0.5,
                        bh * 0.5,
                        22.0,
                        col_idx,
                        n_cols,
                        pw,
                        false,
                        [0.0, 0.0],
                    );
                };
                let Some(_v) = r.d2_views.get(&vid_loupe_place) else {
                    return compute_loupe_placement(
                        bw,
                        bh,
                        bw * 0.5,
                        bh * 0.5,
                        22.0,
                        col_idx,
                        n_cols,
                        pw,
                        l.pinned,
                        l.card_offset,
                    );
                };
                let body = inline_board_bounds(bw as f64, bh as f64);
                let (rx, ry, reticle_r) = r
                    .resolve_view_reticle(&vid_loupe_place, body)
                    .unwrap_or((bw * 0.5, bh * 0.5, 22.0));
                compute_loupe_placement(
                    bw,
                    bh,
                    rx,
                    ry,
                    reticle_r,
                    col_idx,
                    n_cols,
                    pw,
                    l.pinned,
                    l.card_offset,
                )
            });

        // 跨画板边框光学虚线引线层（挂载于无 overflow_hidden 的 board_slot 上，精准切合取景圆周与外挂/拖移后正圆目镜圆周）
        let loupe_leader_overlay = when(
            move || loupe_is_active.get(),
            move || {
                const PAD_X: f32 = 340.0;
                const PAD_Y: f32 = 120.0;
                canvas(move || {
                    let pl = loupe_placement.get();
                    crate::scene_renderer::draw_loupe_leader_line(
                        Painter::new(),
                        pl.rx + PAD_X,
                        pl.ry + PAD_Y,
                        pl.reticle_r,
                        pl.lens_cx + PAD_X,
                        pl.lens_cy + PAD_Y,
                        pl.ep_size * 0.5,
                        is_light(),
                    )
                })
                .absolute()
                .left(px(-PAD_X))
                .top(px(-PAD_Y))
                .w(move || px(view_w.get().max(1.0) as f32 + PAD_X * 2.0))
                .h(move || px(view_h.get().max(1.0) as f32 + PAD_Y * 2.0))
                .z_index(8)
                .pointer_events(PointerEvents::None)
            },
        );

        let st_eyepiece = state.clone();
        let vid_eyepiece = vid.clone();
        let ticks_eyepiece = board_ticks.clone();
        let loupe_eyepiece_card = when(
            move || loupe_is_active.get(),
            move || {
                build_loupe_card_view(
                    st_eyepiece.clone(),
                    vid_eyepiece.clone(),
                    ticks_eyepiece.clone(),
                    loupe_placement,
                    view_w,
                    view_h,
                    gpu_tick,
                    board_tick,
                    loupe_tick,
                    source_version,
                    is_light,
                )
            },
        );

        let mut board_clip = view()
            .w_full()
            .h(px(height_px))
            .relative()
            .overflow_hidden();
        if !frameless {
            board_clip = board_clip.rounded(px(8.0)).bg(move || {
                if is_light() {
                    rgba_hex(0xf0f0f0, 1.0)
                } else {
                    rgba_hex(0x1e2128, 1.0)
                }
            });
        }
        board_clip = board_clip
            .child(background)
            .child(sim_gpu_canvas)
            .child(static_fg)
            .child(inline_canvas)
            .child(corner_reset);

        // 无 overflow_hidden 外壳：让外挂正圆目镜与跨框光学引线自由延伸进外侧纯白边区
        let board_slot = view()
            .flex_1()
            .relative()
            .child(board_clip)
            .child(loupe_leader_overlay)
            .child(loupe_eyepiece_card);
        row = row.child(board_slot);
    }
    row
}

/// 场景 2 正圆形科学显微镜目镜浮窗组件（硬件正圆裁切双层画布 + 外切零遮挡控件 + 钉住态自由拖移）。
#[allow(clippy::too_many_arguments)]
fn build_loupe_card_view<FLight>(
    state: Rc<RefCell<PlayerState>>,
    vid: String,
    board_ticks: BoardTicks,
    placement: Memo<LoupePlacement>,
    view_w: Signal<f64>,
    view_h: Signal<f64>,
    gpu_tick: Signal<u32>,
    board_tick: Signal<u32>,
    loupe_tick: Signal<u64>,
    source_version: Signal<u32>,
    is_light: FLight,
) -> View
where
    FLight: Fn() -> bool + Copy + 'static,
{
    let st_gpu = state.clone();
    let vid_gpu = vid.clone();
    let st_c = state.clone();
    let vid_c = vid.clone();
    let st_meta = state.clone();
    let vid_meta = vid.clone();
    let st_pin = state.clone();
    let vid_pin = vid.clone();
    let st_close = state.clone();
    let vid_close = vid.clone();
    let st_drag_start = state.clone();
    let vid_drag_start = vid.clone();
    let st_drag_move = state.clone();
    let vid_drag_move = vid.clone();

    let loupe_gpu_canvas = canvas(move || {
        let _gt = gpu_tick.get();
        let _bt = board_tick.get();
        let _lt = loupe_tick.get();
        let _s = source_version.get();
        let ep_size = placement.get().ep_size as f64;
        let bw = view_w.get().max(1.0);
        let bh = view_h.get().max(1.0);
        let r = st_gpu.borrow();
        let Some(l) = r.view_loupes.get(&vid_gpu) else {
            return Painter::new();
        };
        if !l.active {
            return Painter::new();
        }
        let Some(v) = r.d2_views.get(&vid_gpu) else {
            return Painter::new();
        };
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        if is_3d {
            let main_body = inline_board_bounds(bw, bh);
            let fnm = l.focus_screen_norm.unwrap_or([0.5, 0.5]);
            let (p, _) = crate::scene_3d::render_scene_tree_3d_loupe(
                Painter::new(),
                &vid_gpu,
                &v.tree,
                main_body,
                &v.program.view_bounds,
                v.orbit_angles,
                &r.view_camera(&vid_gpu),
                v.program.show_box,
                v.program.show_xy_plane,
                fnm,
                l.zoom,
                ep_size,
                is_light(),
                Some(&r.sims),
                crate::scene_renderer::RenderBackendTarget::LiveSurface,
            );
            return p;
        }
        let eff = r.view_camera(&vid_gpu).apply_2d_bounds(resolve_2d_bounds(
            &v.tree,
            v.program.bounds,
            &v.program.view_bounds,
        ));
        let focus = l
            .focus_world
            .unwrap_or([0.5 * (eff[0] + eff[1]), 0.5 * (eff[2] + eff[3])]);
        let half = ((eff[1] - eff[0]).abs().min((eff[3] - eff[2]).abs()) * 0.5 / l.zoom.max(1.0))
            .max(0.05);
        let lbounds = [
            focus[0] - half,
            focus[0] + half,
            focus[1] - half,
            focus[1] + half,
        ];
        crate::scene_renderer::render_board_loupe_gpu_layer(
            Painter::new(),
            l.gpu_surface,
            lbounds,
            ep_size,
        )
    })
    .absolute()
    .top(px(0.0))
    .left(px(0.0))
    .w(move || px(placement.get().ep_size))
    .h(move || px(placement.get().ep_size))
    .z_index(0)
    .pointer_events(PointerEvents::None);

    let eyepiece_canvas = canvas(move || {
        let _gt = gpu_tick.get();
        let _bt = board_tick.get();
        let _lt = loupe_tick.get();
        let _s = source_version.get();
        let ep_size = placement.get().ep_size as f64;
        let bw = view_w.get().max(1.0);
        let bh = view_h.get().max(1.0);
        let r = st_c.borrow();
        let Some(l) = r.view_loupes.get(&vid_c) else {
            return Painter::new();
        };
        if !l.active {
            return Painter::new();
        }
        let Some(v) = r.d2_views.get(&vid_c) else {
            return Painter::new();
        };
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        if is_3d {
            let main_body = inline_board_bounds(bw, bh);
            let main_cam = crate::scene_3d::scene_3d_camera(
                &v.tree,
                main_body,
                &v.program.view_bounds,
                v.orbit_angles,
                &r.view_camera(&vid_c),
            );
            let scale_px = main_cam.scale * l.zoom.clamp(1.0, 20.0);
            return crate::scene_renderer::render_board_loupe_eyepiece_3d_overlay(
                Painter::new(),
                scale_px,
                ep_size,
                is_light(),
            );
        }
        let eff = r.view_camera(&vid_c).apply_2d_bounds(resolve_2d_bounds(
            &v.tree,
            v.program.bounds,
            &v.program.view_bounds,
        ));
        let focus = l
            .focus_world
            .unwrap_or([0.5 * (eff[0] + eff[1]), 0.5 * (eff[2] + eff[3])]);
        let half = ((eff[1] - eff[0]).abs().min((eff[3] - eff[2]).abs()) * 0.5 / l.zoom.max(1.0))
            .max(0.05);
        let lbounds = [
            focus[0] - half,
            focus[0] + half,
            focus[1] - half,
            focus[1] + half,
        ];
        crate::scene_renderer::render_board_loupe_eyepiece(
            Painter::new(),
            &vid_c,
            &v.tree,
            &r.sims,
            lbounds,
            l.zoom,
            ep_size,
            is_light(),
        )
    })
    .absolute()
    .top(px(0.0))
    .left(px(0.0))
    .w(move || px(placement.get().ep_size))
    .h(move || px(placement.get().ep_size))
    .z_index(1)
    .pointer_events(PointerEvents::None);

    let loupe_meta_sig = computed(move || {
        let _lt = loupe_tick.get();
        let _bt = board_tick.get();
        let r = st_meta.borrow();
        r.view_loupes
            .get(&vid_meta)
            .map(|l| (l.zoom, l.pinned))
            .unwrap_or((4.0, false))
    });

    let has_continuous_sim = {
        let r = state.borrow();
        r.d2_views
            .get(&vid)
            .is_some_and(|v| scene_nodes_have_continuous_sim(&v.tree.nodes))
    };

    // 侧边竖向调焦控制柱（宽 30px，与正圆等高）：自上而下依次为 [× 关闭] → [📌 钉住] → 分割线 → [对数无级调焦竖向 Slider] → 底部静默倍率读数
    let close_btn = button()
        .test_id("btn-loupe-close")
        .flex_row()
        .items_center()
        .justify_center()
        .w(px(22.0))
        .h(px(22.0))
        .rounded(px(999.0))
        .on_press(move || {
            let mut r = st_close.borrow_mut();
            if let Some(l) = r.view_loupes.get_mut(&vid_close) {
                l.active = false;
                l.pinned = false;
                l.card_offset = [0.0, 0.0];
                l.gpu_surface = None;
            }
            drop(r);
            loupe_tick.update(|v| *v += 1);
            board_tick.update(|v| *v += 1);
        })
        .child(render_icon(
            || PlayerIcon::Close,
            10.5,
            move || {
                if is_light() {
                    rgba_hex(0x475569, 1.0)
                } else {
                    rgba_hex(0xcbd5e1, 1.0)
                }
            },
        ));

    let pin_btn = button()
        .test_id("btn-loupe-pin")
        .flex_row()
        .items_center()
        .justify_center()
        .w(px(22.0))
        .h(px(22.0))
        .rounded(px(999.0))
        .bg(move || {
            if loupe_meta_sig.get().1 {
                rgba_hex(0x2563eb, 0.95)
            } else {
                rgba_hex(0x000000, 0.0)
            }
        })
        .on_press(move || {
            let mut r = st_pin.borrow_mut();
            if let Some(l) = r.view_loupes.get_mut(&vid_pin) {
                l.pinned = !l.pinned;
                if !l.pinned {
                    l.card_offset = [0.0, 0.0];
                }
            }
            drop(r);
            loupe_tick.update(|v| *v += 1);
        })
        .child(render_icon(
            || PlayerIcon::Pin,
            10.5,
            move || {
                if loupe_meta_sig.get().1 {
                    rgba_hex(0xffffff, 1.0)
                } else if is_light() {
                    rgba_hex(0x475569, 1.0)
                } else {
                    rgba_hex(0xcbd5e1, 1.0)
                }
            },
        ));

    let rail_divider = view().w(px(14.0)).h(px(1.0)).bg(if is_light() {
        rgba_hex(0xe2e8f0, 0.95)
    } else {
        rgba_hex(0x334155, 0.95)
    });

    // 纯无级对数竖向调焦 Slider（向上放大 10.0×，向下缩小 1.5×；点击轨道 120ms 平滑切焦，拖动 120fps 纯无级跟手）
    let slider_h = signal(84.0_f64);
    let slider_dragging = signal(false);
    const SLIDER_PAD_Y: f64 = 7.0;
    let apply_slider_y = {
        let st_s = state.clone();
        let vid_s = vid.clone();
        let ticks_s = board_ticks.clone();
        move |y_local: f64, smooth_ms: f64| {
            let h = slider_h.get_untracked().max(SLIDER_PAD_Y * 2.0 + 4.0);
            let usable = (h - SLIDER_PAD_Y * 2.0).max(1.0);
            // 顶部为 t=1.0 (10.0×)，底部为 t=0.0 (1.5×)
            let t = (1.0 - (y_local - SLIDER_PAD_Y) / usable).clamp(0.0, 1.0);
            let next_z = loupe_t_to_zoom(t);
            let mut r = st_s.borrow_mut();
            if let Some(l) = r.view_loupes.get_mut(&vid_s) {
                l.start_zoom_to(next_z, nsh_core::time::unix_ms(), smooth_ms);
            }
            drop(r);
            loupe_tick.update(|v| *v += 1);
            ticks_s.wake_anim_clock();
        }
    };
    let apply_down = apply_slider_y.clone();
    let apply_move = apply_slider_y;

    let zoom_slider = view()
        .test_id("loupe-zoom-slider")
        .relative()
        .flex_1()
        .w(px(26.0))
        .on_layout(move |b: &Bounds<Points>| {
            if b.size.height.0 > 0.0 {
                slider_h.set(b.size.height.0 as f64);
            }
        })
        .claim_leaf_touches_always()
        .on_responder_grant(move |ev: &ResponderEvent| {
            slider_dragging.set(true);
            apply_down(ev.location.y.0 as f64, 120.0);
        })
        .on_responder_move(move |ev: &ResponderEvent| {
            if slider_dragging.get_untracked() {
                apply_move(ev.location.y.0 as f64, 0.0);
            }
        })
        .on_responder_end(move |_: &ResponderEvent| {
            slider_dragging.set(false);
        })
        .on_responder_terminate(move |_: &ResponderEvent| {
            slider_dragging.set(false);
        })
        .child(
            canvas(move || {
                let h = slider_h.get().max(24.0) as f32;
                let w = 26.0_f32;
                let cx = w * 0.5;
                let pad = SLIDER_PAD_Y as f32;
                let usable = (h - pad * 2.0).max(4.0);
                let z = loupe_meta_sig.get().0;
                let t = loupe_zoom_to_t(z) as f32;
                let thumb_y = pad + (1.0 - t) * usable;
                let dragging = slider_dragging.get();
                let light = is_light();

                let track_w = 4.5_f32;
                let track_x = cx - track_w * 0.5;
                let track_bg = if light {
                    rgba_hex(0xcbd5e1, 0.85)
                } else {
                    rgba_hex(0x334155, 0.90)
                };
                let accent = if light {
                    rgba_hex(0x2563eb, 0.95)
                } else {
                    rgba_hex(0x60a5fa, 0.96)
                };
                let tick_col = if light {
                    rgba_hex(0x94a3b8, 0.72)
                } else {
                    rgba_hex(0x64748b, 0.75)
                };

                // 1. 居中竖槽底轨道
                let mut p = Painter::new()
                    .fill_color(track_bg)
                    .begin_path()
                    .round_rect(
                        Bounds::new(
                            Point::new(px(track_x), px(pad)),
                            Size::new(px(track_w), px(usable)),
                        ),
                        px(track_w * 0.5),
                    )
                    .fill();

                // 2. 底部到当前拇指的光学蓝填充条
                let fill_h = (pad + usable - thumb_y).max(track_w);
                p = p
                    .fill_color(accent)
                    .begin_path()
                    .round_rect(
                        Bounds::new(
                            Point::new(px(track_x), px(thumb_y)),
                            Size::new(px(track_w), px(fill_h)),
                        ),
                        px(track_w * 0.5),
                    )
                    .fill();

                // 3. 轨道右侧 3 条极轻参考刻线（2× / 4× / 8×，不磁吸不卡顿）
                for &ref_z in &[2.0_f64, 4.0, 8.0] {
                    let rt = loupe_zoom_to_t(ref_z) as f32;
                    let ry = pad + (1.0 - rt) * usable;
                    p = p
                        .stroke_color(tick_col)
                        .line_width(1.0)
                        .begin_path()
                        .move_to(cx + 4.2, ry)
                        .line_to(cx + 7.2, ry)
                        .stroke();
                }

                // 4. 连续物理场（Fluid / Wave）在 5.5× 微观跃迁点静默标注一枚 2.6px 青色微点
                if has_continuous_sim {
                    let mt = loupe_zoom_to_t(5.5) as f32;
                    let my = pad + (1.0 - mt) * usable;
                    let dot_col = if z >= 5.5 {
                        rgba_hex(0x06b6d4, 0.95)
                    } else {
                        rgba_hex(0x0ea5e9, 0.58)
                    };
                    p = p
                        .fill_color(dot_col)
                        .begin_path()
                        .arc(cx - 5.8, my, 1.8, 0.0, std::f32::consts::TAU)
                        .fill();
                }

                // 5. 白色横药丸拇指（带微投影与拖动光晕）
                let scale = if dragging { 0.92_f32 } else { 1.0_f32 };
                let tw = 15.0 * scale;
                let th = 9.0 * scale;
                let tx = cx - tw * 0.5;
                let ty = thumb_y - th * 0.5;
                if dragging {
                    p = p
                        .fill_color(rgba_hex(0x2563eb, 0.22))
                        .begin_path()
                        .round_rect(
                            Bounds::new(
                                Point::new(px(tx - 2.5), px(ty - 2.5)),
                                Size::new(px(tw + 5.0), px(th + 5.0)),
                            ),
                            px(7.0),
                        )
                        .fill();
                }
                p = p
                    .fill_color(rgba_hex(0x000000, if light { 0.18 } else { 0.38 }))
                    .begin_path()
                    .round_rect(
                        Bounds::new(Point::new(px(tx), px(ty + 1.0)), Size::new(px(tw), px(th))),
                        px(th * 0.5),
                    )
                    .fill()
                    .fill_color(rgba_hex(0xffffff, 1.0))
                    .begin_path()
                    .round_rect(
                        Bounds::new(Point::new(px(tx), px(ty)), Size::new(px(tw), px(th))),
                        px(th * 0.5),
                    )
                    .fill()
                    .stroke_color(accent)
                    .line_width(1.2)
                    .begin_path()
                    .round_rect(
                        Bounds::new(Point::new(px(tx), px(ty)), Size::new(px(tw), px(th))),
                        px(th * 0.5),
                    )
                    .stroke();
                p
            })
            .w_full()
            .h_full()
            .pointer_events(PointerEvents::None),
        );

    let zoom_readout = text(move || format!("{:.1}×", loupe_meta_sig.get().0))
        .text_size(px(8.5))
        .font_weight(FontWeight::SEMIBOLD)
        .font_family("Menlo, monospace")
        .text_color(move || {
            if slider_dragging.get() {
                if is_light() {
                    rgba_hex(0x2563eb, 1.0)
                } else {
                    rgba_hex(0x60a5fa, 1.0)
                }
            } else if is_light() {
                rgba_hex(0x475569, 0.92)
            } else {
                rgba_hex(0xcbd5e1, 0.92)
            }
        });

    let focus_rail = view()
        .test_id("tutor-board-microscope-rail")
        .absolute()
        .top(px(0.0))
        .left(move || {
            let pl = placement.get();
            px(if pl.rail_on_left {
                0.0
            } else {
                pl.ep_size + LOUPE_RAIL_GAP
            })
        })
        .z_index(3)
        .flex_col()
        .items_center()
        .gap(px(3.0))
        .py(px(4.0))
        .w(px(LOUPE_RAIL_W))
        .h(move || px(placement.get().ep_size))
        .rounded(px(LOUPE_RAIL_W * 0.5))
        .border_1()
        .border_color(if is_light() {
            rgba_hex(0xcbd5e1, 0.95)
        } else {
            rgba_hex(0x475569, 0.95)
        })
        .bg(if is_light() {
            rgba_hex(0xffffff, 0.94)
        } else {
            rgba_hex(0x0f172a, 0.92)
        })
        .child(close_btn)
        .child(pin_btn)
        .child(rail_divider)
        .child(zoom_slider)
        .child(zoom_readout);

    // 钉住态下透明正圆自由拖移热区（未钉住时不挂载，确保窄屏下鼠标穿透触发反遮挡避让）
    let drag_origin: Rc<RefCell<Option<([f64; 2], [f64; 2])>>> = Rc::new(RefCell::new(None));
    let drag_origin_move = drag_origin.clone();
    let drag_origin_end = drag_origin.clone();
    let pinned_drag_handle = when(
        move || loupe_meta_sig.get().1,
        move || {
            let d_s = drag_origin.clone();
            let d_m = drag_origin_move.clone();
            let d_e = drag_origin_end.clone();
            let st_ds = st_drag_start.clone();
            let vid_ds = vid_drag_start.clone();
            let st_dm = st_drag_move.clone();
            let vid_dm = vid_drag_move.clone();
            view()
                .absolute()
                .top(px(0.0))
                .left(px(0.0))
                .w(move || px(placement.get().ep_size))
                .h(move || px(placement.get().ep_size))
                .rounded(move || px(placement.get().ep_size * 0.5))
                .z_index(2)
                .claim_leaf_touches_always()
                .on_responder_grant(move |ev: &ResponderEvent| {
                    let cur_off = st_ds
                        .borrow()
                        .view_loupes
                        .get(&vid_ds)
                        .map(|l| l.card_offset)
                        .unwrap_or([0.0, 0.0]);
                    *d_s.borrow_mut() = Some(([ev.page.x.0 as f64, ev.page.y.0 as f64], cur_off));
                })
                .on_responder_move(move |ev: &ResponderEvent| {
                    let Some((start_pt, start_off)) = *d_m.borrow() else {
                        return;
                    };
                    let dx = ev.page.x.0 as f64 - start_pt[0];
                    let dy = ev.page.y.0 as f64 - start_pt[1];
                    if let Some(l) = st_dm.borrow_mut().view_loupes.get_mut(&vid_dm) {
                        l.card_offset = [start_off[0] + dx, start_off[1] + dy];
                    }
                    loupe_tick.update(|v| *v += 1);
                })
                .on_responder_end({
                    let d_e = d_e.clone();
                    move |_: &ResponderEvent| {
                        *d_e.borrow_mut() = None;
                    }
                })
                .on_responder_terminate(move |_: &ResponderEvent| {
                    *d_e.borrow_mut() = None;
                })
        },
    );

    // 纯净正圆形光学目镜筒（硬件 CALayer 正圆裁切 GPU IOSurface + 矢量/键合/微镜层；零遮挡控件）
    let circular_lens = view()
        .absolute()
        .top(px(0.0))
        .left(move || {
            let pl = placement.get();
            px(if pl.rail_on_left {
                LOUPE_RAIL_W + LOUPE_RAIL_GAP
            } else {
                0.0
            })
        })
        .pointer_events(PointerEvents::BoxNone)
        .w(move || px(placement.get().ep_size))
        .h(move || px(placement.get().ep_size))
        .rounded(move || px(placement.get().ep_size * 0.5))
        .overflow_hidden()
        .border_2()
        .border_color(move || {
            if loupe_meta_sig.get().1 {
                if is_light() {
                    rgba_hex(0x2563eb, 0.80)
                } else {
                    rgba_hex(0x60a5fa, 0.85)
                }
            } else if is_light() {
                rgba_hex(0x94a3b8, 0.92)
            } else {
                rgba_hex(0x64748b, 0.92)
            }
        })
        .bg(if is_light() {
            rgba_hex(0xf8fafc, 0.98)
        } else {
            rgba_hex(0x0f172a, 0.98)
        })
        .child(loupe_gpu_canvas)
        .child(eyepiece_canvas)
        .child(pinned_drag_handle);

    view()
        .test_id("tutor-board-microscope-eyepiece")
        .absolute()
        .left(move || px(placement.get().card_x))
        .top(move || px(placement.get().card_y))
        .z_index(10)
        .pointer_events(PointerEvents::BoxNone)
        .w(move || px(placement.get().total_w))
        .h(move || px(placement.get().ep_size))
        .child(circular_lens)
        .child(focus_rail)
}

/// Tufte 书籍风场景图注行：左端为图注标题，右端恒定保留极简 3 颗工具 `[ ⏸/▶  1×  ·  🔬 ]`（静态画板仅 `[ 🔬 ]`）。
#[allow(clippy::too_many_arguments)]
fn build_scene_caption_toolbar<FLight>(
    state: Rc<RefCell<PlayerState>>,
    source_version: Signal<u32>,
    board_ticks: BoardTicks,
    view_ids: &[String],
    title: &str,
    is_light: FLight,
) -> Option<View>
where
    FLight: Fn() -> bool + Copy + 'static,
{
    let primary_vid = {
        let r = state.borrow();
        view_ids
            .iter()
            .find(|vid| {
                r.d2_views.get(*vid).is_some_and(|v| {
                    v.program.view_bounds.is_3d
                        || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
                })
            })
            .or_else(|| {
                view_ids.iter().find(|vid| {
                    r.d2_views
                        .get(*vid)
                        .is_some_and(|v| crate::sim_engine::tree_has_sims(&v.tree))
                })
            })
            .or_else(|| view_ids.first())
            .cloned()
    };
    let Some(pvid) = primary_vid else {
        return None;
    };

    let primary_tick = board_ticks.signal_for(&pvid);

    let st_has_sim = state.clone();
    let vid_has_sim = pvid.clone();
    let has_sims = computed(move || {
        let _s = source_version.get();
        let _t = primary_tick.get();
        st_has_sim.borrow().scene_has_sims(&vid_has_sim)
    });

    let st_time = state.clone();
    let vid_time = pvid.clone();
    let sim_time = computed(move || {
        let _s = source_version.get();
        let _t = primary_tick.get();
        st_time.borrow().scene_time_state(&vid_time)
    });

    let st_loupe = state.clone();
    let vid_loupe = pvid.clone();
    let loupe_active = computed(move || {
        let _s = source_version.get();
        let _t = primary_tick.get();
        st_loupe
            .borrow()
            .view_loupes
            .get(&vid_loupe)
            .is_some_and(|l| l.active)
    });

    let fmt_speed = |s: f64| -> String {
        if (s - s.round()).abs() < 1e-3 {
            format!("{:.0}×", s)
        } else if (s * 10.0 - (s * 10.0).round()).abs() < 1e-3 {
            format!("{:.1}×", s)
        } else {
            format!("{:.2}×", s)
        }
    };

    let muted_fg = move || {
        if is_light() {
            rgba_hex(0x64748b, 1.0)
        } else {
            rgba_hex(0x94a3b8, 1.0)
        }
    };
    let active_fg = move || {
        if is_light() {
            rgba_hex(0x2563eb, 1.0)
        } else {
            rgba_hex(0x60a5fa, 1.0)
        }
    };
    let active_pill_bg = move || {
        if is_light() {
            rgba_hex(0x2563eb, 0.11)
        } else {
            rgba_hex(0x60a5fa, 0.16)
        }
    };
    let sep_fg = move || {
        if is_light() {
            rgba_hex(0xcbd5e1, 1.0)
        } else {
            rgba_hex(0x475569, 1.0)
        }
    };

    let st_p = state.clone();
    let vid_p = pvid.clone();
    let ticks_p = board_ticks.clone();

    let st_spd = state.clone();
    let vid_spd = pvid.clone();
    let ticks_spd = board_ticks.clone();

    let st_mic = state.clone();
    let vid_mic = pvid.clone();
    let ticks_mic = board_ticks.clone();

    let time_controls = when(
        move || has_sims.get(),
        move || {
            let st_p = st_p.clone();
            let vid_p = vid_p.clone();
            let ticks_p = ticks_p.clone();
            let st_spd = st_spd.clone();
            let vid_spd = vid_spd.clone();
            let ticks_spd = ticks_spd.clone();

            view()
                .flex_row()
                .items_center()
                .gap(px(2.0))
                // 暂停 / 继续
                .child(
                    button()
                        .test_id(&format!("btn-sim-pause-{vid_p}"))
                        .flex_row()
                        .items_center()
                        .justify_center()
                        .w(px(24.0))
                        .h(px(22.0))
                        .rounded(px(6.0))
                        .bg(move || {
                            if sim_time.get().0 {
                                active_pill_bg()
                            } else {
                                rgba_hex(0x000000, 0.0)
                            }
                        })
                        .on_press(move || {
                            let was_cdp = ticks_p.is_cdp_paused();
                            let was_paused = st_p.borrow().scene_time_state(&vid_p).0;
                            let affected = if was_cdp && !was_paused {
                                ticks_p.clear_cdp_paused();
                                st_p.borrow().scene_views(&vid_p)
                            } else {
                                let (paused, aff) = st_p.borrow_mut().toggle_scene_pause(&vid_p);
                                if !paused {
                                    ticks_p.clear_cdp_paused();
                                }
                                aff
                            };
                            ticks_p.notify_boards_both(&affected);
                            ticks_p.wake_anim_clock();
                        })
                        .child(render_icon(
                            move || {
                                if sim_time.get().0 {
                                    PlayerIcon::Play
                                } else {
                                    PlayerIcon::Pause
                                }
                            },
                            12.5,
                            move || {
                                if sim_time.get().0 {
                                    active_fg()
                                } else {
                                    muted_fg()
                                }
                            },
                        )),
                )
                // 单点倍速循环 1× → 0.5× → 0.25× → 2× → 4× → 1×
                .child(
                    button()
                        .test_id(&format!("btn-sim-speed-{vid_spd}"))
                        .flex_row()
                        .items_center()
                        .justify_center()
                        .px(px(5.0))
                        .h(px(22.0))
                        .rounded(px(6.0))
                        .bg(move || {
                            if (sim_time.get().1 - 1.0).abs() > 0.02 {
                                active_pill_bg()
                            } else {
                                rgba_hex(0x000000, 0.0)
                            }
                        })
                        .on_press(move || {
                            let (_, affected) =
                                st_spd.borrow_mut().cycle_scene_speed_loop(&vid_spd);
                            ticks_spd.notify_boards_both(&affected);
                            ticks_spd.wake_anim_clock();
                        })
                        .child(
                            text(move || fmt_speed(sim_time.get().1))
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .font_family("Menlo, monospace")
                                .text_color(move || {
                                    if (sim_time.get().1 - 1.0).abs() > 0.02 {
                                        active_fg()
                                    } else {
                                        muted_fg()
                                    }
                                }),
                        ),
                )
                // 极淡分隔点
                .child(text("·").text_size(px(12.0)).px(px(3.0)).text_color(sep_fg))
        },
    );

    let right_tools = view()
        .flex_row()
        .items_center()
        .gap(px(2.0))
        .child(time_controls)
        // 科学显微镜
        .child(
            button()
                .test_id(&format!("btn-microscope-board-{vid_mic}"))
                .flex_row()
                .items_center()
                .justify_center()
                .w(px(24.0))
                .h(px(22.0))
                .rounded(px(6.0))
                .bg(move || {
                    if loupe_active.get() {
                        active_pill_bg()
                    } else {
                        rgba_hex(0x000000, 0.0)
                    }
                })
                .on_press(move || {
                    let mut r = st_mic.borrow_mut();
                    let entry = r.view_loupes.entry(vid_mic.clone()).or_default();
                    if entry.active {
                        entry.active = false;
                        entry.pinned = false;
                        entry.gpu_surface = None;
                    } else {
                        entry.active = true;
                        entry.pinned = false;
                        if entry.zoom < 1.5 {
                            entry.start_zoom_to(4.0, nsh_core::time::unix_ms(), 0.0);
                        }
                    }
                    drop(r);
                    ticks_mic.notify_board(&vid_mic);
                    ticks_mic.wake_anim_clock();
                })
                .child(render_icon(
                    || PlayerIcon::Microscope,
                    13.0,
                    move || {
                        if loupe_active.get() {
                            active_fg()
                        } else {
                            muted_fg()
                        }
                    },
                )),
        );

    let left_caption = if !title.is_empty() {
        view().flex_1().child(
            text(title.to_owned())
                .text_size(px(12.0))
                .text_color(move || {
                    if is_light() {
                        rgba_hex(0x636973, 1.0)
                    } else {
                        rgba_hex(0x8c92a0, 1.0)
                    }
                }),
        )
    } else {
        view().flex_1()
    };

    Some(
        view()
            .test_id(&format!("scene-caption-toolbar-{pvid}"))
            .direction(LayoutDirection::Ltr)
            .w_full()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            .px(px(2.0))
            .pt(px(2.0))
            .child(left_caption)
            .child(right_tools),
    )
}

/// 画布下方原生轻量控件条：汇总该 `scene` 下各视口通过 `sc.input(..., ui=...)` 声明的 Slider / Toggle / Choice。
fn build_scene_controls_bar<FLight>(
    state: Rc<RefCell<PlayerState>>,
    board_ticks: BoardTicks,
    page_w_sig: Signal<f32>,
    view_ids: &[String],
    is_light: FLight,
) -> Option<View>
where
    FLight: Fn() -> bool + Copy + 'static,
{
    let mut controls: Vec<(String, tutorlang::StateControl)> = Vec::new();
    let mut seen_keys = std::collections::HashSet::new();
    {
        let st = state.borrow();
        for vid in view_ids {
            if let Some(d2) = st.d2_views.get(vid) {
                for ctrl in &d2.program.state_controls {
                    if seen_keys.insert(ctrl.key.clone()) {
                        controls.push((vid.clone(), ctrl.clone()));
                    }
                }
            }
        }
    }
    if controls.is_empty() {
        return None;
    }

    let mut bar = view()
        .direction(LayoutDirection::Ltr)
        .flex_row()
        .flex_wrap()
        .items_end()
        .justify_center()
        .gap(px(24.0))
        .pt(px(8.0))
        .pb(px(4.0));

    for (vid, ctrl) in controls {
        let ctrl_tick = board_ticks.signal_for(&vid);
        match ctrl.kind {
            tutorlang::StateControlKind::Slider {
                min,
                max,
                step,
                unit,
            } => {
                let key = ctrl.key.clone();
                let label = ctrl.label.clone();
                let track_w = signal(236.0_f64);
                let dragging = signal(false);
                let hovered = signal(false);
                const PAD_X: f64 = 14.0;
                let span_f = (max - min).abs().max(1e-9);

                let st_val = state.clone();
                let vid_val = vid.clone();
                let key_val = key.clone();
                let current_val = computed(move || {
                    let _ = ctrl_tick.get();
                    st_val
                        .borrow()
                        .d2_views
                        .get(&vid_val)
                        .and_then(|v| v.state.get(&key_val))
                        .and_then(|j| j.as_f64())
                        .unwrap_or(min)
                });

                // 60fps 自停止弹簧微动效（点击轨道平滑滑行 + 药丸按压/回弹缩放 + 光晕平滑淡入淡出）
                let init_u = ((current_val.get_untracked() - min) / span_f).clamp(0.0, 1.0) as f32;
                let disp_u = signal(init_u);
                let thumb_scale = signal(1.0_f32);
                let glow_t = signal(0.0_f32);
                let anim_running = signal(false);
                let scale_vel = Rc::new(RefCell::new(0.0_f32));

                {
                    let sv = scale_vel.clone();
                    effect(move || {
                        let target_u = ((current_val.get() - min) / span_f).clamp(0.0, 1.0) as f32;
                        let is_drag = dragging.get();
                        let _is_hov = hovered.get();
                        if is_drag {
                            disp_u.set(target_u);
                        }
                        if !anim_running.get_untracked() {
                            anim_running.set(true);
                        }
                        let _ = &sv;
                    });
                }
                {
                    let sv = scale_vel.clone();
                    effect(move || {
                        if !anim_running.get() {
                            return;
                        }
                        let sv = sv.clone();
                        let timer = set_interval(Duration::from_millis(16), move || {
                            let dt = 0.016_f32;
                            let target_u = ((current_val.get_untracked() - min) / span_f)
                                .clamp(0.0, 1.0) as f32;
                            let is_drag = dragging.get_untracked();
                            let is_hov = hovered.get_untracked();
                            let target_scale = if is_drag { 0.87_f32 } else { 1.0_f32 };
                            let target_glow = if is_drag {
                                1.0_f32
                            } else if is_hov {
                                0.55_f32
                            } else {
                                0.0_f32
                            };

                            let cur_u = disp_u.get_untracked();
                            let next_u = if is_drag {
                                target_u
                            } else {
                                cur_u + (target_u - cur_u) * 0.32
                            };

                            // 二阶欠阻尼弹簧：按下平滑收缩，松手带轻微过冲回弹
                            let cur_s = thumb_scale.get_untracked();
                            let mut vel = *sv.borrow();
                            let acc = 360.0 * (target_scale - cur_s) - 24.0 * vel;
                            vel += acc * dt;
                            let next_s = (cur_s + vel * dt).clamp(0.80, 1.08);
                            *sv.borrow_mut() = vel;

                            let cur_g = glow_t.get_untracked();
                            let next_g = cur_g + (target_glow - cur_g) * 0.25;

                            let settled = (next_u - target_u).abs() < 0.001
                                && (next_s - target_scale).abs() < 0.0015
                                && vel.abs() < 0.02
                                && (next_g - target_glow).abs() < 0.01;
                            batch(|| {
                                if settled {
                                    disp_u.set(target_u);
                                    thumb_scale.set(target_scale);
                                    glow_t.set(target_glow);
                                    *sv.borrow_mut() = 0.0;
                                    anim_running.set(false);
                                } else {
                                    disp_u.set(next_u);
                                    thumb_scale.set(next_s);
                                    glow_t.set(next_g);
                                }
                            });
                        });
                        cleanup(move || drop(timer));
                    });
                }

                let apply_ratio = {
                    let st = state.clone();
                    let ticks = board_ticks.clone();
                    let vid = vid.clone();
                    let key = key.clone();
                    move |x_local: f64, immediate: bool| {
                        let w = track_w.get_untracked().max(PAD_X * 2.0 + 1.0);
                        let u = ((x_local - PAD_X) / (w - PAD_X * 2.0)).clamp(0.0, 1.0);
                        let mut v = min + u * (max - min);
                        if let Some(s) = step
                            && s > 0.0
                        {
                            v = (v / s).round() * s;
                            v = v.clamp(min.min(max), min.max(max));
                        }
                        if immediate {
                            let snapped_u = ((v - min) / span_f).clamp(0.0, 1.0) as f32;
                            disp_u.set(snapped_u);
                        }
                        let dirty =
                            st.borrow_mut()
                                .set_d2_state_value(&vid, &key, serde_json::json!(v));
                        ticks.notify_boards(&dirty);
                    }
                };

                let apply_down = apply_ratio.clone();
                let apply_move = apply_ratio.clone();
                let st_slider_esc = state.clone();
                let ticks_slider_esc = board_ticks.clone();
                // HeroUI 规格：32px 隐形点击大热区，内含 20px 高圆角胶囊轨道 + 24×16px 药丸滑块（弹簧按压回弹）
                let track = view()
                    .relative()
                    .focusable(true)
                    .w(move || {
                        let cw = (page_w_sig.get() - 56.0).clamp(160.0, 640.0);
                        px((cw - 16.0).clamp(160.0, 236.0))
                    })
                    .h(px(32.0))
                    .justify_center()
                    .on_key_down(move |e: &KeyEvent| {
                        if e.key.as_str() == "Escape" {
                            let mut closed_vids = Vec::new();
                            {
                                let mut r = st_slider_esc.borrow_mut();
                                for (v_id, l) in &mut r.view_loupes {
                                    if l.active {
                                        l.active = false;
                                        l.pinned = false;
                                        l.card_offset = [0.0, 0.0];
                                        l.gpu_surface = None;
                                        closed_vids.push(v_id.clone());
                                    }
                                }
                            }
                            for v_id in closed_vids {
                                ticks_slider_esc.signal_for(&v_id).update(|v| *v += 1);
                            }
                        }
                    })
                    .on_layout(move |b: &Bounds<Points>| {
                        if b.size.width.0 > 0.0 {
                            track_w.set(b.size.width.0 as f64);
                        }
                    })
                    .on_mouse_move(move |_: &MouseEvent| {
                        if !hovered.get_untracked() {
                            hovered.set(true);
                        }
                    })
                    .on_mouse_leave(move |_: &MouseEvent| {
                        hovered.set(false);
                    })
                    .claim_leaf_touches_always()
                    .on_responder_grant(move |ev: &ResponderEvent| {
                        dragging.set(true);
                        apply_down(ev.location.x.0 as f64, false);
                    })
                    .on_responder_move(move |ev: &ResponderEvent| {
                        if dragging.get_untracked() {
                            apply_move(ev.location.x.0 as f64, true);
                        }
                    })
                    .on_responder_end(move |_: &ResponderEvent| {
                        dragging.set(false);
                    })
                    .on_responder_terminate(move |_: &ResponderEvent| {
                        dragging.set(false);
                    })
                    .child(
                        canvas(move || {
                            let u = disp_u.get().clamp(0.0, 1.0);
                            let scale = thumb_scale.get();
                            let glow = glow_t.get();
                            let light = is_light();
                            let w = track_w.get().max(40.0) as f32;
                            let span = span_f as f32;
                            let pad = PAD_X as f32;
                            let usable = (w - pad * 2.0).max(1.0);
                            let thumb_cx = pad + u * usable;

                            let track_h = 20.0_f32;
                            let track_y = (32.0 - track_h) * 0.5;
                            let track_r = track_h * 0.5;
                            let track_bg = if light {
                                rgba_hex(0x23262b, 0.095)
                            } else {
                                rgba_hex(0xd4d2ca, 0.14)
                            };
                            let accent = if light {
                                rgba_hex(0x2268d1, 0.94)
                            } else {
                                rgba_hex(0x3b82f6, 0.95)
                            };
                            let mut p = Painter::new()
                                .fill_color(track_bg)
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(0.0), px(track_y)),
                                        Size::new(px(w), px(track_h)),
                                    ),
                                    px(track_r),
                                )
                                .fill();

                            // 左侧激活填充槽：延伸至药丸右缘以完整包裹滑块（HeroUI 胶囊嵌槽视觉）
                            let fill_w = (thumb_cx + 14.0).clamp(track_h, w);
                            p = p
                                .fill_color(accent)
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(0.0), px(track_y)),
                                        Size::new(px(fill_w), px(track_h)),
                                    ),
                                    px(track_r),
                                )
                                .fill();

                            // 离散步进刻度点（2..=24 档时自动显示，增强档位阻尼感）
                            if let Some(s) = step
                                && s > 0.0
                            {
                                let n_steps = (span / s as f32).round() as i32;
                                if (2..=24).contains(&n_steps) {
                                    for i in 1..n_steps {
                                        let su = i as f32 / n_steps as f32;
                                        let sx = pad + su * usable;
                                        if (sx - thumb_cx).abs() < 13.0 {
                                            continue;
                                        }
                                        let dot_col = if su <= u {
                                            rgba_hex(0xffffff, 0.45)
                                        } else if light {
                                            rgba_hex(0x23262b, 0.22)
                                        } else {
                                            rgba_hex(0xd4d2ca, 0.26)
                                        };
                                        p = p
                                            .fill_color(dot_col)
                                            .begin_path()
                                            .arc(sx, 16.0, 1.6, 0.0, std::f32::consts::TAU)
                                            .fill();
                                    }
                                }
                            }

                            // 悬停 / 拖拽平滑扩散外光晕
                            let thumb_w = 24.0 * scale;
                            let thumb_h = 16.0 * scale;
                            let thumb_x = thumb_cx - thumb_w * 0.5;
                            let thumb_y = 16.0 - thumb_h * 0.5;
                            if glow > 0.01 {
                                let halo = 2.0 + 3.5 * glow;
                                p = p
                                    .fill_color(rgba_hex(0x2268d1, 0.24 * glow))
                                    .begin_path()
                                    .round_rect(
                                        Bounds::new(
                                            Point::new(px(thumb_x - halo), px(thumb_y - halo)),
                                            Size::new(
                                                px(thumb_w + halo * 2.0),
                                                px(thumb_h + halo * 2.0),
                                            ),
                                        ),
                                        px(10.0 + halo * 0.5),
                                    )
                                    .fill();
                            }

                            // 药丸滑块微投影 + 纯白本体
                            p = p
                                .fill_color(rgba_hex(0x000000, if light { 0.16 } else { 0.35 }))
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(thumb_x), px(thumb_y + 1.2)),
                                        Size::new(px(thumb_w), px(thumb_h)),
                                    ),
                                    px(7.5 * scale),
                                )
                                .fill()
                                .fill_color(rgba_hex(0xffffff, 1.0))
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(thumb_x), px(thumb_y)),
                                        Size::new(px(thumb_w), px(thumb_h)),
                                    ),
                                    px(7.5 * scale),
                                )
                                .fill();
                            p
                        })
                        .w_full()
                        .h_full()
                        .pointer_events(PointerEvents::None),
                    );

                let unit_clone = unit.clone();
                let header = view()
                    .w(move || {
                        let cw = (page_w_sig.get() - 56.0).clamp(160.0, 640.0);
                        px((cw - 16.0).clamp(160.0, 236.0))
                    })
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        view().flex_1().min_w(px(0.0)).child(
                            text(label)
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(move || {
                                    if is_light() {
                                        rgba_hex(0x3f444d, 1.0)
                                    } else {
                                        rgba_hex(0xb8bec9, 1.0)
                                    }
                                }),
                        ),
                    )
                    .child(
                        text(move || {
                            let v = current_val.get();
                            if step.is_some_and(|s| (s - s.round()).abs() < 1e-6 && s >= 1.0) {
                                format!("{:.0}{unit_clone}", v)
                            } else if step.is_some_and(|s| s < 0.01) {
                                format!("{:.3}{unit_clone}", v)
                            } else if step.is_some_and(|s| s < 0.1) {
                                format!("{:.2}{unit_clone}", v)
                            } else {
                                format!("{:.1}{unit_clone}", v)
                            }
                        })
                        .text_size(px(12.0))
                        .font_weight(FontWeight::MEDIUM)
                        .font_family("Menlo, monospace")
                        .text_color(move || {
                            if is_light() {
                                rgba_hex(0x2268d1, 0.92)
                            } else {
                                rgba_hex(0x93c5fd, 0.95)
                            }
                        }),
                    );
                let item = view().gap(px(2.0)).child(header).child(track);
                bar = bar.child(item);
            }
            tutorlang::StateControlKind::Toggle => {
                let key = ctrl.key.clone();
                let label = ctrl.label.clone();
                let st_read = state.clone();
                let vid_read = vid.clone();
                let key_read = key.clone();
                let is_on = computed(move || {
                    let _ = ctrl_tick.get();
                    st_read
                        .borrow()
                        .d2_views
                        .get(&vid_read)
                        .and_then(|v| v.state.get(&key_read))
                        .and_then(|j| j.as_bool())
                        .unwrap_or(false)
                });

                // 60fps 滑动拨片弹簧 + 果冻横向拉伸特效（静止自动停表零 CPU）
                let prog = signal(if is_on.get_untracked() {
                    1.0_f32
                } else {
                    0.0_f32
                });
                let prog_vel = Rc::new(RefCell::new(0.0_f32));
                let toggle_anim = signal(false);
                {
                    effect(move || {
                        let _ = is_on.get();
                        if !toggle_anim.get_untracked() {
                            toggle_anim.set(true);
                        }
                    });
                }
                {
                    let pv = prog_vel.clone();
                    effect(move || {
                        if !toggle_anim.get() {
                            return;
                        }
                        let pv = pv.clone();
                        let timer = set_interval(Duration::from_millis(16), move || {
                            let target = if is_on.get_untracked() {
                                1.0_f32
                            } else {
                                0.0_f32
                            };
                            let cur = prog.get_untracked();
                            let mut v = *pv.borrow();
                            let acc = 340.0 * (target - cur) - 26.0 * v;
                            v += acc * 0.016;
                            let next = (cur + v * 0.016).clamp(0.0, 1.0);
                            *pv.borrow_mut() = v;
                            if (next - target).abs() < 0.002 && v.abs() < 0.02 {
                                prog.set(target);
                                *pv.borrow_mut() = 0.0;
                                toggle_anim.set(false);
                            } else {
                                prog.set(next);
                            }
                        });
                        cleanup(move || drop(timer));
                    });
                }

                let st_click = state.clone();
                let ticks_click = board_ticks.clone();
                let vid_click = vid.clone();
                let key_click = key.clone();
                // HeroUI 规格：38×22px 滑动拨片槽 + 果冻拉伸圆珠，32px 点击高热区
                let toggle_btn = button()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .h(px(32.0))
                    .px(px(6.0))
                    .rounded(px(8.0))
                    .on_press(move || {
                        let cur = st_click
                            .borrow()
                            .d2_views
                            .get(&vid_click)
                            .and_then(|v| v.state.get(&key_click))
                            .and_then(|j| j.as_bool())
                            .unwrap_or(false);
                        let dirty = st_click.borrow_mut().set_d2_state_value(
                            &vid_click,
                            &key_click,
                            serde_json::json!(!cur),
                        );
                        ticks_click.notify_boards(&dirty);
                    })
                    .child(
                        canvas(move || {
                            let t = prog.get().clamp(0.0, 1.0);
                            let light = is_light();
                            // 轨道底色在灰与品牌蓝间平滑插值
                            let (r0, g0, b0, a0) = if light {
                                (35.0_f32, 38.0_f32, 43.0_f32, 0.16_f32)
                            } else {
                                (212.0_f32, 210.0_f32, 202.0_f32, 0.22_f32)
                            };
                            let (r1, g1, b1, a1) = if light {
                                (34.0_f32, 104.0_f32, 209.0_f32, 0.95_f32)
                            } else {
                                (59.0_f32, 130.0_f32, 246.0_f32, 0.95_f32)
                            };
                            let rr = (r0 + (r1 - r0) * t).round() as u32;
                            let gg = (g0 + (g1 - g0) * t).round() as u32;
                            let bb = (b0 + (b1 - b0) * t).round() as u32;
                            let aa = a0 + (a1 - a0) * t;
                            let track_bg = rgba_hex((rr << 16) | (gg << 8) | bb, aa);

                            // 滑行中段果冻横向拉伸：直径 16px -> 中段 21px -> 终点 16px
                            let stretch = (1.0 - (2.0 * t - 1.0).abs()).max(0.0) * 5.0;
                            let knob_h = 16.0_f32;
                            let knob_w = knob_h + stretch;
                            let cx = 11.0 + 16.0 * t;
                            let kx = (cx - knob_w * 0.5).clamp(3.0, 35.0 - knob_w);
                            let ky = 3.0_f32;

                            Painter::new()
                                .fill_color(track_bg)
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(0.0), px(0.0)),
                                        Size::new(px(38.0), px(22.0)),
                                    ),
                                    px(11.0),
                                )
                                .fill()
                                .fill_color(rgba_hex(0x000000, 0.18))
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(kx), px(ky + 1.1)),
                                        Size::new(px(knob_w), px(knob_h)),
                                    ),
                                    px(knob_h * 0.5),
                                )
                                .fill()
                                .fill_color(rgba_hex(0xffffff, 1.0))
                                .begin_path()
                                .round_rect(
                                    Bounds::new(
                                        Point::new(px(kx), px(ky)),
                                        Size::new(px(knob_w), px(knob_h)),
                                    ),
                                    px(knob_h * 0.5),
                                )
                                .fill()
                        })
                        .w(px(38.0))
                        .h(px(22.0))
                        .pointer_events(PointerEvents::None),
                    )
                    .child(
                        text(label)
                            .text_size(px(12.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(move || {
                                if is_on.get() {
                                    if is_light() {
                                        rgba_hex(0x1e293b, 1.0)
                                    } else {
                                        rgba_hex(0xf8fafc, 1.0)
                                    }
                                } else if is_light() {
                                    rgba_hex(0x525866, 1.0)
                                } else {
                                    rgba_hex(0x94a3b8, 1.0)
                                }
                            }),
                    );
                bar = bar.child(toggle_btn);
            }
            tutorlang::StateControlKind::Choice { options } => {
                let key = ctrl.key.clone();
                let label = ctrl.label.clone();
                let n_opts = options.len();
                let opt_vals: Vec<serde_json::Value> =
                    options.iter().map(|(v, _)| v.clone()).collect();
                let st_idx = state.clone();
                let vid_idx = vid.clone();
                let key_idx = key.clone();
                let selected_idx = computed(move || {
                    let _ = ctrl_tick.get();
                    let cur = st_idx
                        .borrow()
                        .d2_views
                        .get(&vid_idx)
                        .and_then(|v| v.state.get(&key_idx))
                        .cloned();
                    opt_vals
                        .iter()
                        .position(|v| cur.as_ref() == Some(v))
                        .unwrap_or(0)
                });

                // 记录各分段按钮布局 (x, width)，驱动底层的滑动白底胶囊指示器
                let slot_rects = Rc::new(RefCell::new(vec![(0.0_f32, 0.0_f32); n_opts]));
                let seg_h = signal(30.0_f32);
                let pill_x = signal(3.0_f32);
                let pill_w = signal(0.0_f32);
                let pill_vx = Rc::new(RefCell::new(0.0_f32));
                let pill_vw = Rc::new(RefCell::new(0.0_f32));
                let pill_anim = signal(false);

                {
                    let sr = slot_rects.clone();
                    effect(move || {
                        let idx = selected_idx.get();
                        let (tx, tw) = sr.borrow().get(idx).copied().unwrap_or((3.0, 0.0));
                        if tw > 0.0 {
                            if pill_w.get_untracked() <= 0.0 {
                                pill_x.set(tx);
                                pill_w.set(tw);
                            } else if !pill_anim.get_untracked() {
                                pill_anim.set(true);
                            }
                        }
                    });
                }
                {
                    let sr = slot_rects.clone();
                    let vx_ref = pill_vx.clone();
                    let vw_ref = pill_vw.clone();
                    effect(move || {
                        if !pill_anim.get() {
                            return;
                        }
                        let sr = sr.clone();
                        let vx_ref = vx_ref.clone();
                        let vw_ref = vw_ref.clone();
                        let timer = set_interval(Duration::from_millis(16), move || {
                            let idx = selected_idx.get_untracked();
                            let (tx, tw) = sr.borrow().get(idx).copied().unwrap_or((3.0, 0.0));
                            if tw <= 0.0 {
                                pill_anim.set(false);
                                return;
                            }
                            let cx = pill_x.get_untracked();
                            let cw = pill_w.get_untracked();
                            let mut vx = *vx_ref.borrow();
                            let mut vw = *vw_ref.borrow();
                            vx += (320.0 * (tx - cx) - 27.0 * vx) * 0.016;
                            vw += (320.0 * (tw - cw) - 27.0 * vw) * 0.016;
                            let nx = cx + vx * 0.016;
                            let nw = (cw + vw * 0.016).max(8.0);
                            *vx_ref.borrow_mut() = vx;
                            *vw_ref.borrow_mut() = vw;
                            let settled = (nx - tx).abs() < 0.25
                                && (nw - tw).abs() < 0.25
                                && vx.abs() < 0.5
                                && vw.abs() < 0.5;
                            batch(|| {
                                if settled {
                                    pill_x.set(tx);
                                    pill_w.set(tw);
                                    *vx_ref.borrow_mut() = 0.0;
                                    *vw_ref.borrow_mut() = 0.0;
                                    pill_anim.set(false);
                                } else {
                                    pill_x.set(nx);
                                    pill_w.set(nw);
                                }
                            });
                        });
                        cleanup(move || drop(timer));
                    });
                }

                let sliding_pill = canvas(move || {
                    let px_v = pill_x.get();
                    let pw_v = pill_w.get();
                    let h = seg_h.get().max(24.0);
                    if pw_v <= 1.0 {
                        return Painter::new();
                    }
                    let light = is_light();
                    let ph = (h - 6.0).max(18.0);
                    let py = 3.0_f32;
                    let fill_col = if light {
                        rgba_hex(0xffffff, 1.0)
                    } else {
                        rgba_hex(0x334155, 0.98)
                    };
                    let border_col = if light {
                        rgba_hex(0x23262b, 0.09)
                    } else {
                        rgba_hex(0xffffff, 0.14)
                    };
                    Painter::new()
                        .fill_color(rgba_hex(0x000000, if light { 0.09 } else { 0.28 }))
                        .begin_path()
                        .round_rect(
                            Bounds::new(
                                Point::new(px(px_v), px(py + 1.0)),
                                Size::new(px(pw_v), px(ph)),
                            ),
                            px(7.5),
                        )
                        .fill()
                        .fill_color(fill_col)
                        .begin_path()
                        .round_rect(
                            Bounds::new(Point::new(px(px_v), px(py)), Size::new(px(pw_v), px(ph))),
                            px(7.5),
                        )
                        .fill()
                        .stroke_color(border_col)
                        .line_width(1.0)
                        .begin_path()
                        .round_rect(
                            Bounds::new(Point::new(px(px_v), px(py)), Size::new(px(pw_v), px(ph))),
                            px(7.5),
                        )
                        .stroke()
                })
                .absolute()
                .inset_0()
                .pointer_events(PointerEvents::None);

                let mut seg = view()
                    .relative()
                    .flex_row()
                    .items_center()
                    .gap(px(3.0))
                    .p(px(3.0))
                    .rounded(px(10.0))
                    .bg(move || {
                        if is_light() {
                            rgba_hex(0x23262b, 0.075)
                        } else {
                            rgba_hex(0xffffff, 0.08)
                        }
                    })
                    .on_layout(move |b: &Bounds<Points>| {
                        if b.size.height.0 > 0.0 {
                            seg_h.set(b.size.height.0);
                        }
                    })
                    .child(sliding_pill);

                for (opt_idx, (opt_val, opt_label)) in options.into_iter().enumerate() {
                    let st_c = state.clone();
                    let ticks_c = board_ticks.clone();
                    let vid_c = vid.clone();
                    let key_c = key.clone();
                    let val_c = opt_val.clone();
                    let sr_lay = slot_rects.clone();
                    let btn = button()
                        .relative()
                        .z_index(1)
                        .px(px(13.0))
                        .py(px(6.0))
                        .rounded(px(7.5))
                        .on_layout(move |b: &Bounds<Points>| {
                            if b.size.width.0 > 0.0 {
                                let x = b.origin.x.0;
                                let w = b.size.width.0;
                                sr_lay.borrow_mut()[opt_idx] = (x, w);
                                if selected_idx.get_untracked() == opt_idx
                                    && pill_w.get_untracked() <= 0.0
                                {
                                    pill_x.set(x);
                                    pill_w.set(w);
                                }
                            }
                        })
                        .on_press(move || {
                            let dirty =
                                st_c.borrow_mut()
                                    .set_d2_state_value(&vid_c, &key_c, val_c.clone());
                            ticks_c.notify_boards(&dirty);
                        })
                        .child(
                            text(opt_label)
                                .text_size(px(12.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(move || {
                                    if selected_idx.get() == opt_idx {
                                        if is_light() {
                                            rgba_hex(0x1e293b, 1.0)
                                        } else {
                                            rgba_hex(0xf8fafc, 1.0)
                                        }
                                    } else if is_light() {
                                        rgba_hex(0x64748b, 1.0)
                                    } else {
                                        rgba_hex(0x94a3b8, 1.0)
                                    }
                                }),
                        );
                    seg = seg.child(btn);
                }
                let mut group = view().flex_row().items_center().gap(px(8.0));
                if !label.is_empty() {
                    group = group.child(
                        text(label)
                            .text_size(px(12.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(move || {
                                if is_light() {
                                    rgba_hex(0x3f444d, 1.0)
                                } else {
                                    rgba_hex(0xb8bec9, 1.0)
                                }
                            }),
                    );
                }
                bar = bar.child(group.child(seg));
            }
        }
    }
    Some(bar)
}

/// AST 归约：将独占段落的数学公式节点（如单行 `$$...$$`）提升为块级 `Block::Math`，
/// 避免脆弱的字符串预处理，同时不误伤代码块或正文行内公式。
fn promote_standalone_math_blocks(blocks: &mut [nsh_base::text_view::Block]) {
    for blk in blocks.iter_mut() {
        match blk {
            nsh_base::text_view::Block::Paragraph { content, .. } => {
                let mut sole_math: Option<&str> = None;
                let mut has_other = false;
                for inline in content.iter() {
                    match inline {
                        nsh_base::text_view::Inline::Math { tex } if sole_math.is_none() => {
                            sole_math = Some(tex.as_str());
                        }
                        nsh_base::text_view::Inline::Text { text: s } if s.trim().is_empty() => {}
                        _ => {
                            has_other = true;
                            break;
                        }
                    }
                }
                if !has_other && let Some(tex) = sole_math {
                    *blk = nsh_base::text_view::Block::Math {
                        tex: tex.to_owned(),
                    };
                }
            }
            nsh_base::text_view::Block::Blockquote { children, .. } => {
                promote_standalone_math_blocks(children);
            }
            nsh_base::text_view::Block::List { items, .. } => {
                for item in items {
                    promote_standalone_math_blocks(&mut item.children);
                }
            }
            _ => {}
        }
    }
}

/// 将鲜艳的十六进制图元色柔化为适合正文语义胶囊的高可读背景色（浅色模式向白混合，深色模式向深灰混合）。
fn soften_hex_for_inline_pill(hex: &str, light: bool) -> Option<String> {
    let raw = hex.strip_prefix('#')?;
    let (r, g, b) = if raw.len() == 6 {
        (
            u8::from_str_radix(&raw[0..2], 16).ok()?,
            u8::from_str_radix(&raw[2..4], 16).ok()?,
            u8::from_str_radix(&raw[4..6], 16).ok()?,
        )
    } else if raw.len() == 3 {
        let d = |s: &str| u8::from_str_radix(s, 16).ok().map(|v| v * 17);
        (d(&raw[0..1])?, d(&raw[1..2])?, d(&raw[2..3])?)
    } else {
        return None;
    };
    let (bg_r, bg_g, bg_b, alpha) = if light {
        (255.0_f32, 255.0_f32, 255.0_f32, 0.24_f32)
    } else {
        (24.0_f32, 26.0_f32, 32.0_f32, 0.36_f32)
    };
    let mix = |fg: u8, bg: f32| -> u8 {
        ((fg as f32) * alpha + bg * (1.0 - alpha))
            .round()
            .clamp(0.0, 255.0) as u8
    };
    Some(format!(
        "#{:02x}{:02x}{:02x}",
        mix(r, bg_r),
        mix(g, bg_g),
        mix(b, bg_b)
    ))
}

fn expand_semantic_spans_in_text(raw: &str, light: bool) -> Vec<nsh_base::text_view::Inline> {
    if !raw.contains("\\span{") {
        return vec![nsh_base::text_view::Inline::Text {
            text: raw.to_owned(),
        }];
    }
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(pos) = rest.find("\\span{") {
        if pos > 0 {
            out.push(nsh_base::text_view::Inline::Text {
                text: rest[..pos].to_owned(),
            });
        }
        let after_tag_start = &rest[pos + "\\span{".len()..];
        let Some(tag_end) = after_tag_start.find('}') else {
            out.push(nsh_base::text_view::Inline::Text {
                text: rest[pos..].to_owned(),
            });
            return out;
        };
        let tag = &after_tag_start[..tag_end];
        let after_tag = &after_tag_start[tag_end + 1..];
        if !after_tag.starts_with('{') {
            out.push(nsh_base::text_view::Inline::Text {
                text: rest[pos..pos + "\\span{".len() + tag_end + 1].to_owned(),
            });
            rest = after_tag;
            continue;
        }
        let body_start = &after_tag[1..];
        let mut depth = 1usize;
        let mut body_end = None;
        for (i, ch) in body_start.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        body_end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end_idx) = body_end else {
            out.push(nsh_base::text_view::Inline::Text {
                text: rest[pos..].to_owned(),
            });
            return out;
        };
        let inner = body_start[..end_idx].to_owned();
        let trimmed_color = tag
            .rsplit_once(':')
            .map(|(_, c)| c.trim())
            .unwrap_or(tag.trim());
        let color_hex = soften_hex_for_inline_pill(trimmed_color, light);
        if let Some(hex) = color_hex {
            out.push(nsh_base::text_view::Inline::Highlight {
                content: vec![nsh_base::text_view::Inline::Text { text: inner }],
                color: Some(hex),
            });
        } else {
            out.push(nsh_base::text_view::Inline::Text { text: inner });
        }
        rest = &body_start[end_idx + 1..];
    }
    if !rest.is_empty() {
        out.push(nsh_base::text_view::Inline::Text {
            text: rest.to_owned(),
        });
    }
    out
}

fn rewrite_inlines_for_semantic_spans(inlines: &mut Vec<nsh_base::text_view::Inline>, light: bool) {
    let mut next = Vec::with_capacity(inlines.len());
    for mut item in inlines.drain(..) {
        match &mut item {
            nsh_base::text_view::Inline::Text { text } => {
                if text.contains("\\span{") {
                    next.extend(expand_semantic_spans_in_text(text, light));
                    continue;
                }
            }
            nsh_base::text_view::Inline::Strong { content }
            | nsh_base::text_view::Inline::Emphasis { content }
            | nsh_base::text_view::Inline::Strikethrough { content }
            | nsh_base::text_view::Inline::Underline { content }
            | nsh_base::text_view::Inline::Highlight { content, .. }
            | nsh_base::text_view::Inline::Link { content, .. } => {
                rewrite_inlines_for_semantic_spans(content, light);
            }
            _ => {}
        }
        next.push(item);
    }
    *inlines = next;
}

fn apply_semantic_spans_to_blocks(blocks: &mut [nsh_base::text_view::Block], light: bool) {
    for blk in blocks.iter_mut() {
        match blk {
            nsh_base::text_view::Block::Paragraph { content, .. }
            | nsh_base::text_view::Block::Heading { content, .. } => {
                rewrite_inlines_for_semantic_spans(content, light);
            }
            nsh_base::text_view::Block::Blockquote { children, .. } => {
                apply_semantic_spans_to_blocks(children, light);
            }
            nsh_base::text_view::Block::List { items, .. } => {
                for item in items {
                    apply_semantic_spans_to_blocks(&mut item.children, light);
                }
            }
            _ => {}
        }
    }
}

/// 统一 Markdown + Math 渲染器：直接复用 `nsh_base::text_view`（CommonMark + GFM + RaTeX 原生公式 + CJK 友好排版 + 文本划选）。
fn render_markdown_body(
    md: &str,
    font_size: f32,
    line_h: f32,
    host_text_selection: bool,
    is_light: impl Fn() -> bool + Copy + 'static,
) -> View {
    const DISPLAY_MATH_PX: f32 = 20.0;
    let mut doc = nsh_base::text_view::Parser::new()
        .options(nsh_base::text_view::MarkdownOptions {
            math: true,
            ..nsh_base::text_view::MarkdownOptions::default()
        })
        .markdown(md);
    promote_standalone_math_blocks(&mut doc.blocks);
    apply_semantic_spans_to_blocks(&mut doc.blocks, is_light());

    let lh_class = SharedString::from(format!("leading-[{line_h}]"));
    let tv_classes = nsh_base::text_view::TextViewClasses {
        paragraph: Some(lh_class.clone()),
        list_item: Some(lh_class),
        ..nsh_base::text_view::TextViewClasses::default()
    };

    view()
        .w_full()
        .text_size(px(font_size))
        .text_color(move || {
            if is_light() {
                rgba_hex(0x23262b, 1.0)
            } else {
                rgba_hex(0xd4d2ca, 1.0)
            }
        })
        .child(
            nsh_base::text_view::text_view()
                .document(doc)
                .classes(tv_classes)
                .selectable(!host_text_selection)
                .render_math(move |m: &nsh_base::text_view::TextViewMath| {
                    let tex_for_render = tutorlang::convert_span_markup_for_tex(&m.tex);
                    if m.display {
                        let inner: AnyElement = match nsh_base::text_view::render_math_formula(
                            &tex_for_render,
                            true,
                            DISPLAY_MATH_PX,
                        ) {
                            Some(formula) => scroll()
                                .horizontal()
                                .w_full()
                                .scrollbar(false)
                                .child(
                                    text("")
                                        .when(!host_text_selection, |text| text.select_text())
                                        .child(
                                            view()
                                                .flex_row()
                                                .align_middle()
                                                .label(m.tex.clone())
                                                .child(formula),
                                        ),
                                )
                                .into_element(),
                            None => text(m.tex.clone())
                                .font_family("Menlo, monospace")
                                .text_size(px(13.5))
                                .when(!host_text_selection, |text| text.select_text())
                                .into_element(),
                        };
                        view()
                            .direction(LayoutDirection::Ltr)
                            .w_full()
                            .rounded(px(8.0))
                            .px(px(18.0))
                            .py(px(14.0))
                            .my(px(4.0))
                            .bg(move || {
                                if is_light() {
                                    rgba_hex(0xf0f0f0, 1.0)
                                } else {
                                    rgba_hex(0xffffff, 0.04)
                                }
                            })
                            .child(inner)
                            .into_element()
                    } else {
                        match nsh_base::text_view::render_math_formula(
                            &tex_for_render,
                            false,
                            font_size * 1.02,
                        ) {
                            Some(formula) => view()
                                .direction(LayoutDirection::Ltr)
                                .flex_row()
                                .align_middle()
                                .label(m.tex.clone())
                                .child(formula)
                                .into_element(),
                            None => text(m.tex.clone())
                                .when(!host_text_selection, |text| text.select_text())
                                .into_element(),
                        }
                    }
                })
                .when(!host_text_selection, |body| body.cursor(Cursor::Text)),
        )
}

/// 构建自上而下高水位渐进披露的教材文档流主视图（含安全区自动跟随、图-式同框与活跃块焦点提示）。
pub fn build_reader_view<FSeek, FSolve, FExplore, FReset, FDetach, FThinkToggle, FLight>(
    deps: ReaderDeps<FSeek, FSolve, FExplore, FReset, FDetach, FThinkToggle, FLight>,
) -> View
where
    FSeek: Fn(f64) + Clone + 'static,
    FSolve: Fn(u32, String) + Clone + 'static,
    FExplore: Fn(String) + Clone + 'static,
    FReset: Fn(String) + Clone + 'static,
    FDetach: Fn() + Clone + 'static,
    FThinkToggle: Fn(bool) + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    let ReaderDeps {
        state,
        scroll_ref,
        scroll_metrics,
        time_ms,
        high_water_ms,
        expand_all,
        scroll_mode,
        offscreen_dir,
        source_version,
        gate_version,
        board_ticks,
        seek_ms,
        seek_and_play,
        solve_gate,
        on_enter_explore,
        on_reset_board,
        on_user_detach,
        on_think_toggle,
        on_layout,
        host_text_selection,
        host_body_interaction,
        cancel_interaction_nonce,
        is_light,
    } = deps;

    {
        let st_cancel = state.clone();
        let last_cancel_nonce = Rc::new(std::cell::Cell::new(
            cancel_interaction_nonce.get_untracked(),
        ));
        effect(move || {
            let nonce = cancel_interaction_nonce.get();
            if nonce != last_cancel_nonce.get() {
                last_cancel_nonce.set(nonce);
                st_cancel.borrow_mut().cancel_active_interaction();
            }
        });
    }

    let st_blocks = state.clone();
    let all_blocks = computed(move || {
        let _s = source_version.get();
        let r = st_blocks.borrow();
        Rc::new(document::build_document_blocks(&r.world, &r.timeline))
    });
    let active_idx_sig = computed(move || {
        let blocks = all_blocks.get();
        let now = time_ms.get();
        document::active_block_index(&blocks, now)
    });

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct TextPlayPin {
        x: f32,
        y: f32,
        line_h: f32,
        word_w: f32,
        target_ms: f64,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum PinPhase {
        Hidden,
        Entering,
        Moving,
        Idle,
        ExitingPlay,
        ExitingDismiss,
    }
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct PinRenderFrame {
        x: f32,
        y: f32,
        line_h: f32,
        stem_op: f32,
        stem_scale_y: f32,
        head_op: f32,
        head_scale: f32,
        head_ty: f32,
        flash_op: f32,
        flash_x: f32,
        flash_y: f32,
        flash_w: f32,
        flash_h: f32,
    }
    impl Default for PinRenderFrame {
        fn default() -> Self {
            Self {
                x: 0.0,
                y: 0.0,
                line_h: 24.0,
                stem_op: 0.0,
                stem_scale_y: 1.0,
                head_op: 0.0,
                head_scale: 1.0,
                head_ty: 0.0,
                flash_op: 0.0,
                flash_x: 0.0,
                flash_y: 0.0,
                flash_w: 0.0,
                flash_h: 24.0,
            }
        }
    }
    struct PinAnimState {
        phase: PinPhase,
        phase_start_ms: f64,
        from_x: f32,
        from_y: f32,
        from_h: f32,
        to_x: f32,
        to_y: f32,
        to_h: f32,
        cur_x: f32,
        cur_y: f32,
        cur_h: f32,
        flash_active: bool,
        flash_start_ms: f64,
        flash_x: f32,
        flash_y: f32,
        flash_w: f32,
        flash_h: f32,
    }
    fn eval_pin_frame(st: &mut PinAnimState, now: f64) -> (PinRenderFrame, bool) {
        let elapsed = (now - st.phase_start_ms).max(0.0);
        let (stem_op, stem_scale_y, head_op, head_scale, head_ty) = match st.phase {
            PinPhase::Hidden => (0.0, 1.0, 0.0, 1.0, 0.0),
            PinPhase::Idle => (1.0, 1.0, 1.0, 1.0, 0.0),
            PinPhase::Entering => {
                let stem_t = (elapsed / 140.0).clamp(0.0, 1.0) as f32;
                let stem_ease = 1.0 - (1.0 - stem_t).powi(3);
                let head_t = ((elapsed - 25.0) / 155.0).clamp(0.0, 1.0) as f32;
                let head_cubic = 1.0 - (1.0 - head_t).powi(3);
                let h_m1 = head_t - 1.0;
                let head_back = 1.0 + 2.35 * h_m1.powi(3) + 1.35 * h_m1.powi(2);
                if elapsed >= 180.0 {
                    st.phase = PinPhase::Idle;
                    (1.0, 1.0, 1.0, 1.0, 0.0)
                } else {
                    (
                        stem_ease,
                        0.5 + 0.5 * stem_ease,
                        head_cubic,
                        0.72 + 0.28 * head_back,
                        4.0 * (1.0 - head_cubic),
                    )
                }
            }
            PinPhase::Moving => {
                let t = (elapsed / 150.0).clamp(0.0, 1.0) as f32;
                let ease = 1.0 - (1.0 - t).powi(3);
                st.cur_x = st.from_x + (st.to_x - st.from_x) * ease;
                st.cur_y = st.from_y + (st.to_y - st.from_y) * ease;
                st.cur_h = st.from_h + (st.to_h - st.from_h) * ease;
                let nod_scale = if t < 0.35 {
                    1.0 - 0.08 * (t / 0.35)
                } else if t < 0.72 {
                    0.92 + 0.12 * ((t - 0.35) / 0.37)
                } else {
                    1.04 - 0.04 * ((t - 0.72) / 0.28)
                };
                if t >= 1.0 {
                    st.phase = PinPhase::Idle;
                    (1.0, 1.0, 1.0, 1.0, 0.0)
                } else {
                    (1.0, 1.0, 1.0, nod_scale, 0.0)
                }
            }
            PinPhase::ExitingPlay => {
                let t = (elapsed / 160.0).clamp(0.0, 1.0) as f32;
                let ease = 1.0 - (1.0 - t).powi(3);
                if t >= 1.0 {
                    st.phase = PinPhase::Hidden;
                    (0.0, 1.0, 0.0, 1.28, 0.0)
                } else {
                    (
                        (1.0 - t * 1.4).clamp(0.0, 1.0),
                        1.0,
                        1.0 - ease,
                        1.0 + 0.28 * ease,
                        0.0,
                    )
                }
            }
            PinPhase::ExitingDismiss => {
                let t = (elapsed / 100.0).clamp(0.0, 1.0) as f32;
                let ease = 1.0 - (1.0 - t).powi(2);
                if t >= 1.0 {
                    st.phase = PinPhase::Hidden;
                    (0.0, 0.8, 0.0, 0.85, 0.0)
                } else {
                    (
                        1.0 - ease,
                        1.0 - 0.2 * ease,
                        1.0 - ease,
                        1.0 - 0.15 * ease,
                        0.0,
                    )
                }
            }
        };
        let flash_op = if st.flash_active {
            let ef = (now - st.flash_start_ms).max(0.0);
            if ef < 60.0 {
                (ef / 60.0) as f32
            } else if ef < 340.0 {
                let u = ((ef - 60.0) / 280.0).clamp(0.0, 1.0) as f32;
                (1.0 - u).powi(2)
            } else {
                st.flash_active = false;
                0.0
            }
        } else {
            0.0
        };
        let running = !matches!(st.phase, PinPhase::Idle | PinPhase::Hidden) || st.flash_active;
        (
            PinRenderFrame {
                x: st.cur_x,
                y: st.cur_y,
                line_h: st.cur_h,
                stem_op,
                stem_scale_y,
                head_op,
                head_scale,
                head_ty,
                flash_op,
                flash_x: st.flash_x,
                flash_y: st.flash_y,
                flash_w: st.flash_w,
                flash_h: st.flash_h,
            },
            running,
        )
    }

    let text_play_pin = signal::<Option<TextPlayPin>>(None);
    let pin_mounted = signal(false);
    let pin_anim_running = signal(false);
    let pin_frame = signal(PinRenderFrame::default());
    let pin_anim = Rc::new(RefCell::new(PinAnimState {
        phase: PinPhase::Hidden,
        phase_start_ms: 0.0,
        from_x: 0.0,
        from_y: 0.0,
        from_h: 24.0,
        to_x: 0.0,
        to_y: 0.0,
        to_h: 24.0,
        cur_x: 0.0,
        cur_y: 0.0,
        cur_h: 24.0,
        flash_active: false,
        flash_start_ms: 0.0,
        flash_x: 0.0,
        flash_y: 0.0,
        flash_w: 0.0,
        flash_h: 24.0,
    }));

    let drop_pin: Rc<dyn Fn(TextPlayPin)> = {
        let pin_anim = pin_anim.clone();
        Rc::new(move |next: TextPlayPin| {
            text_play_pin.set(Some(next));
            let now = nsh_core::time::unix_ms();
            let (frame, running) = {
                let mut st = pin_anim.borrow_mut();
                let dist = (next.x - st.cur_x).hypot(next.y - st.cur_y);
                if matches!(
                    st.phase,
                    PinPhase::Hidden | PinPhase::ExitingPlay | PinPhase::ExitingDismiss
                ) || dist > 120.0
                {
                    st.cur_x = next.x;
                    st.cur_y = next.y;
                    st.cur_h = next.line_h;
                    st.from_x = next.x;
                    st.from_y = next.y;
                    st.from_h = next.line_h;
                    st.to_x = next.x;
                    st.to_y = next.y;
                    st.to_h = next.line_h;
                    st.phase = PinPhase::Entering;
                } else {
                    st.from_x = st.cur_x;
                    st.from_y = st.cur_y;
                    st.from_h = st.cur_h;
                    st.to_x = next.x;
                    st.to_y = next.y;
                    st.to_h = next.line_h;
                    st.phase = PinPhase::Moving;
                }
                st.phase_start_ms = now;
                if next.word_w > 1.0 {
                    st.flash_active = true;
                    st.flash_start_ms = now;
                    st.flash_x = next.x;
                    st.flash_y = next.y;
                    st.flash_w = next.word_w;
                    st.flash_h = next.line_h;
                } else {
                    st.flash_active = false;
                }
                eval_pin_frame(&mut st, now)
            };
            pin_frame.set(frame);
            pin_mounted.set(true);
            pin_anim_running.set(running);
        })
    };

    let exit_pin_play: Rc<dyn Fn() -> Option<f64>> = {
        let pin_anim = pin_anim.clone();
        Rc::new(move || {
            let pin = text_play_pin.get_untracked()?;
            text_play_pin.set(None);
            let now = nsh_core::time::unix_ms();
            let (frame, running) = {
                let mut st = pin_anim.borrow_mut();
                st.phase = PinPhase::ExitingPlay;
                st.phase_start_ms = now;
                eval_pin_frame(&mut st, now)
            };
            pin_frame.set(frame);
            pin_anim_running.set(running);
            Some(pin.target_ms)
        })
    };

    let dismiss_pin: Rc<dyn Fn()> = {
        let pin_anim = pin_anim.clone();
        Rc::new(move || {
            text_play_pin.set(None);
            let now = nsh_core::time::unix_ms();
            let mut started = false;
            let frame = {
                let mut st = pin_anim.borrow_mut();
                if matches!(
                    st.phase,
                    PinPhase::Entering | PinPhase::Moving | PinPhase::Idle
                ) {
                    st.phase = PinPhase::ExitingDismiss;
                    st.phase_start_ms = now;
                    started = true;
                    Some(eval_pin_frame(&mut st, now))
                } else {
                    None
                }
            };
            if started && let Some((f, running)) = frame {
                pin_frame.set(f);
                pin_anim_running.set(running);
            }
        })
    };

    {
        let pin_anim = pin_anim.clone();
        effect(move || {
            if !pin_anim_running.get() {
                return;
            }
            let pin_anim = pin_anim.clone();
            let timer = set_interval(Duration::from_millis(16), move || {
                let now = nsh_core::time::unix_ms();
                let (frame, running, unmount) = {
                    let mut st = pin_anim.borrow_mut();
                    let (frame, running) = eval_pin_frame(&mut st, now);
                    let unmount = st.phase == PinPhase::Hidden && !st.flash_active;
                    (frame, running, unmount)
                };
                batch(|| {
                    pin_frame.set(frame);
                    if !running {
                        pin_anim_running.set(false);
                    }
                    if unmount {
                        pin_mounted.set(false);
                    }
                });
            });
            cleanup(move || timer.cancel());
        });
    }

    {
        let pin_anim = pin_anim.clone();
        effect(move || {
            let _ = source_version.get();
            text_play_pin.set(None);
            {
                let mut st = pin_anim.borrow_mut();
                st.phase = PinPhase::Hidden;
                st.flash_active = false;
            }
            pin_anim_running.set(false);
            pin_mounted.set(false);
        });
    }

    // 自动滚动跟随（仅在 Following 且非纯交互模式下生效，350ms 防抖合并）
    {
        let st_follow = state.clone();
        let metrics_follow = scroll_metrics.clone();
        let sref_follow = scroll_ref.clone();
        let last_followed_idx = Rc::new(RefCell::new(Option::<usize>::None));
        effect(move || {
            let Some(active_idx) = active_idx_sig.get() else {
                return;
            };
            let _hw = high_water_ms.get();
            let _exp = expand_all.get();
            if scroll_mode.get() != ScrollFollowMode::Following {
                return;
            }
            let has_beats = !st_follow.borrow().beats.is_empty();
            if !has_beats {
                return;
            }
            if *last_followed_idx.borrow() == Some(active_idx) {
                return;
            }
            let now_wall = nsh_core::time::unix_ms();
            let blocks = all_blocks.get();
            let target_y = {
                let mut m = metrics_follow.borrow_mut();
                if now_wall - m.last_auto_scroll_wall_ms < 180.0 {
                    None
                } else if let Some(y) = m.compute_follow_target_y(&blocks, active_idx, has_beats) {
                    m.last_auto_scroll_wall_ms = now_wall;
                    m.programmatic_until_wall_ms = now_wall + 480.0;
                    Some(y)
                } else {
                    None
                }
            };
            *last_followed_idx.borrow_mut() = Some(active_idx);
            if let Some(y) = target_y {
                sref_follow.scroll_to(point(px(0.0), px(y)), true);
            }
        });
    }

    // 浮动读讲竖杠（280ms 平滑位移/缩放/淡入淡出）+ 首次播放向右划过光带（560ms）
    #[derive(Clone, Copy)]
    struct CursorTween {
        active: bool,
        start_wall_ms: f64,
        duration_ms: f64,
        from_y: f32,
        to_y: f32,
        from_h: f32,
        to_h: f32,
        from_op: f32,
        to_op: f32,
    }
    struct ReadingCursorAnim {
        cur_y: f32,
        cur_h: f32,
        cur_op: f32,
        last_target_idx: Option<usize>,
        tween: CursorTween,
        sweep_active: bool,
        sweep_start_wall_ms: f64,
        first_sweep_done: bool,
        last_source_ver: u32,
        col_width: f32,
    }
    let cursor_top = signal(0.0_f32);
    let cursor_h = signal(24.0_f32);
    let cursor_op = signal(0.0_f32);
    let cursor_on_hero = signal(false);
    let page_w_sig = signal(720.0_f32);
    let sweep_prog = signal(Option::<f32>::None);
    let cursor_anim_running = signal(false);
    let cursor_anim = Rc::new(RefCell::new(ReadingCursorAnim {
        cur_y: 0.0,
        cur_h: 24.0,
        cur_op: 0.0,
        last_target_idx: None,
        tween: CursorTween {
            active: false,
            start_wall_ms: 0.0,
            duration_ms: 280.0,
            from_y: 0.0,
            to_y: 0.0,
            from_h: 24.0,
            to_h: 24.0,
            from_op: 0.0,
            to_op: 0.0,
        },
        sweep_active: false,
        sweep_start_wall_ms: 0.0,
        first_sweep_done: false,
        last_source_ver: 0,
        col_width: 680.0,
    }));

    // 16ms 自停止补间循环（仅在竖杠滑行或首次光带扫过期间运行，静止时 0 CPU）
    {
        let anim_timer = cursor_anim.clone();
        effect(move || {
            if !cursor_anim_running.get() {
                return;
            }
            let anim_timer = anim_timer.clone();
            let timer = set_interval(Duration::from_millis(16), move || {
                let now = nsh_core::time::unix_ms();
                let (ny, nh, nop, nsw, still_running) = {
                    let mut st = anim_timer.borrow_mut();
                    if st.tween.active {
                        let raw = ((now - st.tween.start_wall_ms) / st.tween.duration_ms.max(1.0))
                            .clamp(0.0, 1.0) as f32;
                        let eased = 1.0 - (1.0 - raw).powi(3);
                        st.cur_y = st.tween.from_y + (st.tween.to_y - st.tween.from_y) * eased;
                        st.cur_h = st.tween.from_h + (st.tween.to_h - st.tween.from_h) * eased;
                        st.cur_op = st.tween.from_op + (st.tween.to_op - st.tween.from_op) * eased;
                        if raw >= 1.0 {
                            st.tween.active = false;
                        }
                    }
                    let sw = if st.sweep_active {
                        let raw = ((now - st.sweep_start_wall_ms) / 780.0).clamp(0.0, 1.0) as f32;
                        if raw >= 1.0 {
                            st.sweep_active = false;
                            None
                        } else {
                            Some(raw)
                        }
                    } else {
                        None
                    };
                    (
                        st.cur_y,
                        st.cur_h,
                        st.cur_op,
                        sw,
                        st.tween.active || st.sweep_active,
                    )
                };
                batch(|| {
                    cursor_top.set(ny);
                    cursor_h.set(nh);
                    cursor_op.set(nop);
                    sweep_prog.set(nsw);
                    if !still_running {
                        cursor_anim_running.set(false);
                    }
                });
            });
            cleanup(move || timer.cancel());
        });
    }

    // 监听播放进度与当前块切换，触发平滑位移/伸缩与首次播放向右光带
    {
        let st_cur = state.clone();
        let metrics_cur = scroll_metrics.clone();
        let anim_cur = cursor_anim.clone();
        effect(move || {
            let src_ver = source_version.get();
            let now_ms = time_ms.get();
            let active_idx = active_idx_sig.get();
            let has_beats = !st_cur.borrow().beats.is_empty();
            let should_show = has_beats && now_ms > 0.5;

            let now_wall = nsh_core::time::unix_ms();
            let mut need_run = false;
            let mut st = anim_cur.borrow_mut();

            if st.last_source_ver != src_ver {
                st.last_source_ver = src_ver;
                st.first_sweep_done = false;
                st.last_target_idx = None;
                st.sweep_active = false;
                st.tween.active = false;
                st.cur_op = 0.0;
                drop(st);
                batch(|| {
                    cursor_op.set(0.0);
                    sweep_prog.set(None);
                    cursor_anim_running.set(false);
                });
                return;
            }

            if !should_show {
                if st.cur_op > 0.01 && (!st.tween.active || st.tween.to_op > 0.01) {
                    st.tween = CursorTween {
                        active: true,
                        start_wall_ms: now_wall,
                        duration_ms: 180.0,
                        from_y: st.cur_y,
                        to_y: st.cur_y,
                        from_h: st.cur_h,
                        to_h: st.cur_h,
                        from_op: st.cur_op,
                        to_op: 0.0,
                    };
                    st.last_target_idx = None;
                    need_run = true;
                }
            } else if let Some(idx) = active_idx
                && let Some(&(rect_y, rect_h)) = metrics_cur.borrow().block_rects.get(&idx)
            {
                // `on_layout` 返回的是相对父容器 `page_col` 的局部坐标，直接对应浮动游标坐标系；
                // 扣除每块上下留白（含通栏蓝横幅内边距与块间距），让竖条精准贴齐内容本身。
                let blocks_snap = all_blocks.get_untracked();
                let is_hero = matches!(
                    blocks_snap.get(idx),
                    Some(document::DocBlock::Heading { level: 1, .. })
                );
                cursor_on_hero.set(is_hero);
                let (top_pad, bottom_pad) = match blocks_snap.get(idx) {
                    Some(document::DocBlock::Heading { level: 1, .. }) => (34.0_f32, 52.0_f32),
                    Some(document::DocBlock::Heading { level: 2, .. }) => (18.0_f32, 16.0_f32),
                    Some(document::DocBlock::Heading { .. }) => (12.0_f32, 16.0_f32),
                    _ => (0.0_f32, 16.0_f32),
                };
                // 单行高度的滑动短游标（22px）：段内按视觉行离散锁行，仅在播放进入下一行时才平滑滑移过去
                const CURSOR_LINE_H: f32 = 22.0;
                let content_y = (rect_y + top_pad + 3.0).max(0.0);
                let content_h = (rect_h - top_pad - bottom_pad - 6.0).max(16.0);
                let (target_y, target_h) = match blocks_snap.get(idx) {
                    Some(document::DocBlock::TextBlock { block_id, .. }) => {
                        let r_cur = st_cur.borrow();
                        let m_cur = metrics_cur.borrow();
                        let progress = r_cur.beat_reading_progress(block_id, now_ms);
                        resolve_reading_cursor_line_span(
                            block_id,
                            rect_y,
                            rect_h,
                            content_y,
                            content_h,
                            CURSOR_LINE_H,
                            progress,
                            &m_cur.cached_glyphs,
                            &r_cur.beats,
                        )
                    }
                    Some(document::DocBlock::Heading { level: 1, .. }) => {
                        (content_y, content_h.min(34.0))
                    }
                    _ => (content_y, content_h.min(CURSOR_LINE_H)),
                };
                let idx_changed = st.last_target_idx != Some(idx);
                let delta_y = (st.tween.to_y - target_y).abs();
                let delta_h = (st.tween.to_h - target_h).abs();
                let geom_changed = delta_y > 0.5 || delta_h > 0.5;

                if idx_changed || geom_changed || (st.cur_op < 0.99 && !st.tween.active) {
                    let was_hidden = st.cur_op < 0.05;
                    let (from_y, from_h, dur) = if was_hidden {
                        // 首次显现：从游标中心轻盈生长（0.45x -> 1.0x）
                        let grow_h = (target_h * 0.45).max(10.0);
                        let grow_y = target_y + (target_h - grow_h) * 0.5;
                        (grow_y, grow_h, 240.0)
                    } else if idx_changed {
                        (st.cur_y, st.cur_h, 260.0)
                    } else if delta_y < 48.0 {
                        // 段内换行：平滑滑移到下一行，行内保持静止
                        (st.cur_y, st.cur_h, 160.0)
                    } else {
                        // 段内大幅回拖/快进
                        (st.cur_y, st.cur_h, 200.0)
                    };
                    st.tween = CursorTween {
                        active: true,
                        start_wall_ms: now_wall,
                        duration_ms: dur,
                        from_y,
                        to_y: target_y,
                        from_h,
                        to_h: target_h,
                        from_op: st.cur_op,
                        to_op: 1.0,
                    };
                    st.last_target_idx = Some(idx);
                    need_run = true;
                }

                // 首次开始播放时，从竖杠向右划过一道轻柔光带（整课仅触发一次）
                if !st.first_sweep_done {
                    st.first_sweep_done = true;
                    st.sweep_active = true;
                    st.sweep_start_wall_ms = now_wall;
                    need_run = true;
                }
            }
            drop(st);
            if need_run && !cursor_anim_running.get_untracked() {
                cursor_anim_running.set(true);
            }
            // 同步更新纯几何离屏方向（零延迟，切块/归零立即生效）
            let next_offscreen = if should_show {
                active_idx
                    .and_then(|idx| metrics_cur.borrow().active_block_offscreen(idx, has_beats))
            } else {
                None
            };
            if offscreen_dir.get_untracked() != next_offscreen {
                offscreen_dir.set(next_offscreen);
            }
        });
    }

    let metrics_scroll = scroll_metrics.clone();
    let metrics_scroll_layout = scroll_metrics.clone();
    let st_scroll = state.clone();
    let st_scroll_layout = state.clone();
    let ticks_scroll = board_ticks.clone();
    let ticks_scroll_layout = board_ticks.clone();
    let hovered_board: Rc<RefCell<Option<HoveredInlineBoard>>> = Rc::new(RefCell::new(None));
    let hovered_board_wheel = hovered_board.clone();
    let st_wheel_obs = state.clone();
    let ticks_wheel_obs = board_ticks.clone();
    let st_root_esc = state.clone();
    let ticks_root_esc = board_ticks.clone();
    let detach_cb = on_user_detach.clone();
    let dismiss_pin_esc = dismiss_pin.clone();

    view()
        .test_id("reader-panel")
        .font_family(PROSE_UI_FONT)
        .flex_1()
        .on_key_down(move |e: &KeyEvent| {
            if e.key.as_str() == "Escape" {
                dismiss_pin_esc();
                let mut closed_vids = Vec::new();
                {
                    let mut r = st_root_esc.borrow_mut();
                    for (vid, l) in &mut r.view_loupes {
                        if l.active {
                            l.active = false;
                            l.pinned = false;
                            l.card_offset = [0.0, 0.0];
                            l.gpu_surface = None;
                            closed_vids.push(vid.clone());
                        }
                    }
                }
                for vid in closed_vids {
                    ticks_root_esc.signal_for(&vid).update(|v| *v += 1);
                }
            }
        })
        .bg(move || {
            if is_light() {
                rgba_hex(0xf8f8f8, 1.0)
            } else {
                rgba_hex(0x181a20, 1.0)
            }
        })
        .child(
            scroll()
                .element_ref(&scroll_ref)
                .flex_1()
                .on_layout({
                    let layout_cb = on_layout.clone();
                    let blocks_sig = all_blocks;
                    move |b: &Bounds<Points>| {
                        let (any_vis, snap) = {
                            let mut m = metrics_scroll_layout.borrow_mut();
                            m.viewport_h = b.size.height.0;
                            m.viewport_w = b.size.width.0;
                            let vis = any_live_view_visible(&st_scroll_layout.borrow(), &m);
                            let s = build_layout_snapshot(&m, &blocks_sig.get_untracked());
                            (vis, s)
                        };
                        ticks_scroll_layout.sync_visible_sims(any_vis);
                        if let Some(snap) = snap {
                            layout_cb(snap);
                        }
                    }
                })
                .on_wheel(move |e: &WheelEvent| {
                    // 作为 scroll() 上的观察者：不拦截普通滚轮/双指滑动；
                    // 若当前悬停画板开启了显微镜，按 Cmd/Ctrl + 滚轮调目镜倍率（不影响主画板缩放）；否则调主画板缩放
                    if !(e.modifiers.ctrl || e.modifiers.cmd) {
                        return;
                    }
                    let Some(target) = hovered_board_wheel.borrow().clone() else {
                        return;
                    };
                    let dy = e.delta.points(px(20.0)).y.0 as f64;
                    if dy.abs() < 1e-3 {
                        return;
                    }
                    let factor = (-dy * 0.0025).exp();
                    let mut r = st_wheel_obs.borrow_mut();
                    if let Some(loupe) = r.view_loupes.get_mut(&target.view_id)
                        && loupe.active
                    {
                        let next_z = (loupe.zoom * factor).clamp(LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
                        loupe.start_zoom_to(next_z, nsh_core::time::unix_ms(), 0.0);
                        drop(r);
                        ticks_wheel_obs
                            .signal_for(&target.view_id)
                            .update(|v| *v += 1);
                        ticks_wheel_obs.wake_anim_clock();
                        return;
                    }
                    if !apply_view_zoom(&mut r, &target.view_id, target.nx, target.ny, factor) {
                        return;
                    }
                    drop(r);
                    ticks_wheel_obs
                        .signal_for(&target.view_id)
                        .update(|v| *v += 1);
                })
                .on_scroll({
                    let layout_cb = on_layout.clone();
                    let blocks_sig = all_blocks;
                    move |e: &ScrollEvent| {
                        let now_wall = nsh_core::time::unix_ms();
                        let next_y = e.offset.y.0;
                        let mut should_detach = false;
                        let (next_offscreen, any_vis, snap) = {
                            let mut m = metrics_scroll.borrow_mut();
                            let delta = (next_y - m.scroll_y).abs();
                            m.scroll_y = next_y;
                            m.viewport_h = e.size.height.0;
                            m.viewport_w = e.size.width.0;
                            let r_ref = st_scroll.borrow();
                            let has_beats = !r_ref.beats.is_empty();
                            if now_wall > m.programmatic_until_wall_ms {
                                m.last_user_scroll_wall_ms = now_wall;
                                m.pending_user_delta += delta;
                                // 24px 防误触脱锁阈值（仅暂停后台自动跟拍，不直接控制回跳按钮显隐）
                                if m.pending_user_delta >= 24.0
                                    && has_beats
                                    && scroll_mode.get_untracked() == ScrollFollowMode::Following
                                {
                                    m.pending_user_delta = 0.0;
                                    should_detach = true;
                                }
                            } else {
                                m.pending_user_delta = 0.0;
                            }
                            let off = if has_beats && time_ms.get_untracked() > 0.5 {
                                active_idx_sig
                                    .get_untracked()
                                    .and_then(|idx| m.active_block_offscreen(idx, has_beats))
                            } else {
                                None
                            };
                            let s = build_layout_snapshot(&m, &blocks_sig.get_untracked());
                            (off, any_live_view_visible(&r_ref, &m), s)
                        };
                        ticks_scroll.sync_visible_sims(any_vis);
                        if let Some(snap) = snap {
                            layout_cb(snap);
                        }
                        if offscreen_dir.get_untracked() != next_offscreen {
                            offscreen_dir.set(next_offscreen);
                        }
                        if should_detach {
                            detach_cb();
                        }
                    }
                })
                .child(dynamic(move || {
                    // 默认全高正常全彩渲染全部文档块；播放中以平滑浮动蓝色竖杠 + 首次蔓延光带指示进度（RTL 语种自动镜像到右侧）
                    let _source = source_version.get();
                    let blocks = all_blocks.get();
                    let is_rtl = document::detect_rtl_document(&blocks);
                    let anim_col_layout = cursor_anim.clone();
                    let anim_sweep_w = cursor_anim.clone();

                    // 单一平滑浮动播放竖杠（绝对定位于 640px 内容栏逻辑起始侧外沿，在蓝横幅内自动切柔白，正文区切品牌蓝）
                    let mut floating_cursor = view()
                        .test_id("reading-active-gutter-bar")
                        .absolute()
                        .top(move || px(cursor_top.get()))
                        .h(move || px(cursor_h.get()))
                        .w(px(3.0))
                        .rounded(px(2.0))
                        .opacity(move || cursor_op.get())
                        .pointer_events(PointerEvents::None)
                        .bg(move || {
                            if cursor_on_hero.get() {
                                rgba_hex(0xffffff, 0.88)
                            } else if is_light() {
                                rgba_hex(0x3a85f7, 0.90)
                            } else {
                                rgba_hex(0x63a2ff, 0.90)
                            }
                        });
                    floating_cursor = if is_rtl {
                        floating_cursor.right(move || {
                            let pw = page_w_sig.get();
                            let cw = (pw - 56.0).clamp(160.0, 640.0);
                            let side = ((pw - cw) * 0.5).max(28.0);
                            px((side - 12.0).max(6.0))
                        })
                    } else {
                        floating_cursor.left(move || {
                            let pw = page_w_sig.get();
                            let cw = (pw - 56.0).clamp(160.0, 640.0);
                            let side = ((pw - cw) * 0.5).max(28.0);
                            px((side - 12.0).max(6.0))
                        })
                    };

                    // 首次播放从起始侧竖条向内侧蔓延的渐变光带（抵达对端后柔化消失，780ms）
                    let first_play_sweep = when(
                        move || sweep_prog.get().is_some(),
                        move || {
                            let anim_w = anim_sweep_w.clone();
                            let mut sweep_box = view()
                                .test_id("reading-first-play-sweep")
                                .absolute()
                                .top(move || px(cursor_top.get()))
                                .h(move || px(cursor_h.get()))
                                .w(move || {
                                    let pw = page_w_sig.get();
                                    let cw = (pw - 56.0).clamp(160.0, 640.0);
                                    px(cw + 9.5)
                                })
                                .overflow_hidden()
                                .rounded(px(6.0))
                                .pointer_events(PointerEvents::None);
                            sweep_box = if is_rtl {
                                sweep_box.right(move || {
                                    let pw = page_w_sig.get();
                                    let cw = (pw - 56.0).clamp(160.0, 640.0);
                                    let side = ((pw - cw) * 0.5).max(28.0);
                                    px((side - 9.5).max(8.5))
                                })
                            } else {
                                sweep_box.left(move || {
                                    let pw = page_w_sig.get();
                                    let cw = (pw - 56.0).clamp(160.0, 640.0);
                                    let side = ((pw - cw) * 0.5).max(28.0);
                                    px((side - 9.5).max(8.5))
                                })
                            };
                            sweep_box.child(
                                canvas(move || {
                                    let Some(raw_p) = sweep_prog.get() else {
                                        return Painter::new();
                                    };
                                    let w = anim_w.borrow().col_width.max(120.0) + 9.5;
                                    let h = cursor_h.get().max(16.0);
                                    // 阶段 1 (0.0..0.58): 从起始侧竖条向内侧蔓延铺开（cubic ease-out）
                                    // 阶段 2 (0.58..1.0): 蔓延到对端后整体柔和消散
                                    let spread_t = (raw_p / 0.58).clamp(0.0, 1.0);
                                    let spread_eased = 1.0 - (1.0 - spread_t).powi(3);
                                    let cur_w = (w * spread_eased).max(2.0);
                                    let env = if raw_p < 0.08 {
                                        raw_p / 0.08
                                    } else if raw_p > 0.58 {
                                        let fade_t = ((raw_p - 0.58) / 0.42).clamp(0.0, 1.0);
                                        (1.0 - fade_t).powi(2)
                                    } else {
                                        1.0
                                    };
                                    let light = is_light();
                                    let on_hero = cursor_on_hero.get();
                                    let peak_a = if on_hero {
                                        0.26_f32
                                    } else if light {
                                        0.20_f32
                                    } else {
                                        0.26_f32
                                    } * env;
                                    // 在蓝横幅内采用纯白→天青渐变，在纸面采用品牌蓝渐变
                                    let (c0, c1, c2) = if on_hero {
                                        (
                                            (255.0_f32, 255.0, 255.0),
                                            (219.0_f32, 234.0, 254.0),
                                            (147.0_f32, 197.0, 253.0),
                                        )
                                    } else if light {
                                        (
                                            (58.0_f32, 133.0, 247.0),  // #3a85f7 品牌蓝 primary
                                            (99.0_f32, 162.0, 255.0),  // #63a2ff
                                            (147.0_f32, 197.0, 253.0), // #93c5fd
                                        )
                                    } else {
                                        (
                                            (99.0_f32, 162.0, 255.0),  // #63a2ff
                                            (56.0_f32, 189.0, 248.0),  // #38bdf8
                                            (165.0_f32, 180.0, 252.0), // #a5b4fc
                                        )
                                    };
                                    let steps = 28usize;
                                    let slice_w = cur_w / steps as f32;
                                    let mut p = Painter::new();
                                    for i in 0..steps {
                                        let u = (i as f32 + 0.5) / steps as f32;
                                        let (r, g, b) = if u < 0.5 {
                                            let t = u * 2.0;
                                            (
                                                c0.0 + (c1.0 - c0.0) * t,
                                                c0.1 + (c1.1 - c0.1) * t,
                                                c0.2 + (c1.2 - c0.2) * t,
                                            )
                                        } else {
                                            let t = (u - 0.5) * 2.0;
                                            (
                                                c1.0 + (c2.0 - c1.0) * t,
                                                c1.1 + (c2.1 - c1.1) * t,
                                                c1.2 + (c2.2 - c1.2) * t,
                                            )
                                        };
                                        let base_fade = (1.0 - u * 0.72).max(0.0);
                                        let edge_feather = if u > 0.86 {
                                            ((1.0 - u) / 0.14).clamp(0.0, 1.0)
                                        } else {
                                            1.0
                                        };
                                        let a =
                                            (peak_a * base_fade * edge_feather).clamp(0.0, 0.34);
                                        if a < 0.002 {
                                            continue;
                                        }
                                        let hex = ((r.round() as u32) << 16)
                                            | ((g.round() as u32) << 8)
                                            | (b.round() as u32);
                                        let sx = if is_rtl {
                                            w - (i as f32 + 1.0) * slice_w
                                        } else {
                                            i as f32 * slice_w
                                        };
                                        p = p
                                            .fill_color(rgba_hex(hex, a))
                                            .begin_path()
                                            .rect(Bounds::new(
                                                Point::new(px(sx), px(0.0)),
                                                Size::new(px(slice_w + 0.8), px(h)),
                                            ))
                                            .fill();
                                    }
                                    p
                                })
                                .w_full()
                                .h_full(),
                            )
                        },
                    );

                    let page_col_ref = nsh_core::element::element_ref();
                    let mut page_col = view()
                        .element_ref(&page_col_ref)
                        .relative()
                        .w_full()
                        .pb(px(148.0))
                        .style_with(move |style| {
                            style.pointer_events(if host_body_interaction.get() {
                                PointerEvents::None
                            } else {
                                PointerEvents::Auto
                            })
                        })
                        .direction(if is_rtl {
                            LayoutDirection::Rtl
                        } else {
                            LayoutDirection::Ltr
                        })
                        .writing_direction(if is_rtl {
                            WritingDirection::Rtl
                        } else {
                            WritingDirection::Ltr
                        })
                        .on_layout(move |b: &Bounds<Points>| {
                            if b.size.width.0 > 0.0 {
                                let pw = b.size.width.0;
                                page_w_sig.set(pw);
                                anim_col_layout.borrow_mut().col_width =
                                    (pw - 56.0).clamp(160.0, 640.0);
                            }
                        });
                    for (idx, blk) in blocks.iter().enumerate() {
                        let seek_click = seek_ms.clone();
                        let think_toggle = on_think_toggle.clone();
                        let drop_pin_blk = drop_pin.clone();
                        let dismiss_pin_blk = dismiss_pin.clone();
                        let pin_st_blk = state.clone();
                        let pin_metrics_blk = scroll_metrics.clone();
                        let is_hero_h1 =
                            matches!(blk, document::DocBlock::Heading { level: 1, .. });
                        let inner: View = match blk {
                            document::DocBlock::Heading {
                                block_id,
                                level,
                                title,
                                seek_ms: maybe_ms,
                                ..
                            } => {
                                let level = *level;
                                let maybe_ms = *maybe_ms;
                                let fs = match level {
                                    1 => 34.0,
                                    2 => 20.0,
                                    _ => 16.5,
                                };
                                let fw = match level {
                                    1 => FontWeight::BOLD,
                                    2 => FontWeight::SEMIBOLD,
                                    _ => FontWeight::MEDIUM,
                                };
                                let tid = format!("doc-heading-{block_id}");
                                button()
                                    .test_id(&tid)
                                    .w_full()
                                    .items_start()
                                    .pt(match level {
                                        1 => px(0.0),
                                        2 => px(18.0),
                                        _ => px(12.0),
                                    })
                                    .on_press({
                                        let dismiss_pin_h = dismiss_pin_blk.clone();
                                        move || {
                                            dismiss_pin_h();
                                            if let Some(ms) = maybe_ms {
                                                seek_click(ms);
                                            }
                                        }
                                    })
                                    .child(
                                        text(title.clone())
                                            .text_size(px(fs))
                                            .line_height(LineHeight::Multiple(match level {
                                                1 => 1.24,
                                                2 => 1.42,
                                                _ => 1.50,
                                            }))
                                            .font_weight(fw)
                                            .text_color(move || {
                                                if level == 1 {
                                                    white()
                                                } else if is_light() {
                                                    rgba_hex(0x23262b, 1.0)
                                                } else {
                                                    rgba_hex(0xd4d2ca, 1.0)
                                                }
                                            }),
                                    )
                            }
                            document::DocBlock::SceneRef {
                                title,
                                view_ids,
                                frameless,
                                ..
                            } => {
                                {
                                    let mut m = scroll_metrics.borrow_mut();
                                    for vid in view_ids {
                                        m.view_block_idx.insert(vid.clone(), idx);
                                    }
                                }
                                let scene_grid: View = if view_ids.len() <= 1 {
                                    let cw =
                                        (page_w_sig.get_untracked() - 56.0).clamp(240.0, 640.0);
                                    let scene_h = compute_inline_scene_height(
                                        &state.borrow(),
                                        view_ids,
                                        1,
                                        cw,
                                    );
                                    build_inline_scene_row(
                                        state.clone(),
                                        time_ms,
                                        source_version,
                                        gate_version,
                                        page_w_sig,
                                        board_ticks.clone(),
                                        hovered_board.clone(),
                                        solve_gate.clone(),
                                        on_enter_explore.clone(),
                                        on_reset_board.clone(),
                                        is_light,
                                        view_ids.clone(),
                                        scene_h,
                                        *frameless,
                                    )
                                } else {
                                    let vids_dyn = view_ids.clone();
                                    let view_count = vids_dyn.len();
                                    let scene_cols = computed(move || {
                                        let cw = (page_w_sig.get() - 56.0).clamp(160.0, 640.0);
                                        compute_responsive_scene_cols(view_count, cw)
                                    });
                                    let st_dyn = state.clone();
                                    let bt_dyn = board_ticks.clone();
                                    let hb_dyn = hovered_board.clone();
                                    let sg_dyn = solve_gate.clone();
                                    let ex_dyn = on_enter_explore.clone();
                                    let rs_dyn = on_reset_board.clone();
                                    let fl = *frameless;
                                    view().child(dynamic(move || {
                                        let actual_cols = scene_cols.get();
                                        let cw =
                                            (page_w_sig.get_untracked() - 56.0).clamp(240.0, 640.0);
                                        let scene_h = compute_inline_scene_height(
                                            &st_dyn.borrow(),
                                            &vids_dyn,
                                            actual_cols,
                                            cw,
                                        );
                                        let mut grid_col = view().gap_3();
                                        for chunk in vids_dyn.chunks(actual_cols) {
                                            let row = build_inline_scene_row(
                                                st_dyn.clone(),
                                                time_ms,
                                                source_version,
                                                gate_version,
                                                page_w_sig,
                                                bt_dyn.clone(),
                                                hb_dyn.clone(),
                                                sg_dyn.clone(),
                                                ex_dyn.clone(),
                                                rs_dyn.clone(),
                                                is_light,
                                                chunk.to_vec(),
                                                scene_h,
                                                fl,
                                            );
                                            grid_col = grid_col.child(row);
                                        }
                                        grid_col
                                    }))
                                };
                                let mut block_view = view()
                                    .direction(LayoutDirection::Ltr)
                                    .gap(px(6.0))
                                    .child(scene_grid);
                                if let Some(caption_bar) = build_scene_caption_toolbar(
                                    state.clone(),
                                    source_version,
                                    board_ticks.clone(),
                                    view_ids,
                                    title,
                                    is_light,
                                ) {
                                    block_view = block_view.child(caption_bar);
                                }
                                if let Some(ctrl_bar) = build_scene_controls_bar(
                                    state.clone(),
                                    board_ticks.clone(),
                                    page_w_sig,
                                    view_ids,
                                    is_light,
                                ) {
                                    block_view = block_view.child(ctrl_bar);
                                }
                                block_view
                            }
                            document::DocBlock::Formula {
                                compiled,
                                seek_ms: maybe_ms,
                                ..
                            } => {
                                let maybe_ms = *maybe_ms;
                                let compiled_draw = compiled.clone();
                                let tex_w = signal(560.0_f64);
                                const DOC_FORMULA_PX: f32 = 16.5;
                                let tex_h = if compiled.layout.valid
                                    && compiled.layout.total_height > 0.0
                                {
                                    ((compiled.layout.total_height as f32 * DOC_FORMULA_PX) + 8.0)
                                        .max(26.0)
                                } else {
                                    26.0
                                };
                                button()
                                    .direction(LayoutDirection::Ltr)
                                    .w_full()
                                    .px(px(14.0))
                                    .py(px(10.0))
                                    .rounded(px(8.0))
                                    .bg(move || {
                                        if is_light() {
                                            rgba_hex(0x23262b, 0.032)
                                        } else {
                                            rgba_hex(0xffffff, 0.035)
                                        }
                                    })
                                    .on_press({
                                        let dismiss_pin_h = dismiss_pin_blk.clone();
                                        move || {
                                            dismiss_pin_h();
                                            if let Some(ms) = maybe_ms {
                                                seek_click(ms);
                                            }
                                        }
                                    })
                                    .child(
                                        canvas(move || {
                                            draw_compiled_tex_painter(
                                                &compiled_draw,
                                                tex_w.get(),
                                                tex_h as f64,
                                                DOC_FORMULA_PX,
                                                is_light(),
                                                1.0_f32,
                                            )
                                        })
                                        .w_full()
                                        .h(px(tex_h))
                                        .on_layout(
                                            move |b: &Bounds<Points>| {
                                                if b.size.width.0 > 0.0 {
                                                    tex_w.set(b.size.width.0 as f64);
                                                }
                                            },
                                        ),
                                    )
                            }
                            document::DocBlock::Think {
                                block_id,
                                question,
                                answer_md,
                                ..
                            } => {
                                let expanded = signal(false);
                                let tid = format!("doc-think-{block_id}");
                                let answer_src = answer_md.clone();
                                view()
                                    .test_id(&tid)
                                    .w_full()
                                    .rounded(px(8.0))
                                    .border_1()
                                    .border_color(move || {
                                        if is_light() {
                                            rgba_hex(0x23262b, 0.09)
                                        } else {
                                            rgba_hex(0xd4d2ca, 0.11)
                                        }
                                    })
                                    .bg(move || {
                                        if is_light() {
                                            rgba_hex(0xf0f0f0, 0.85)
                                        } else {
                                            rgba_hex(0x1e2128, 0.85)
                                        }
                                    })
                                    .px(px(16.0))
                                    .py(px(12.0))
                                    .gap(px(10.0))
                                    .child(
                                        button()
                                            .w_full()
                                            .flex_row()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(10.0))
                                            .on_press(move || {
                                                let next = !expanded.get_untracked();
                                                expanded.set(next);
                                                think_toggle(next);
                                            })
                                            .child(
                                                text(format!("思考 · {question}"))
                                                    .text_size(px(15.0))
                                                    .line_height(LineHeight::Multiple(1.55))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(move || {
                                                        if is_light() {
                                                            rgba_hex(0x23262b, 1.0)
                                                        } else {
                                                            rgba_hex(0xd4d2ca, 1.0)
                                                        }
                                                    }),
                                            )
                                            .child(
                                                text(
                                                    move || {
                                                        if expanded.get() { "⌄" } else { "›" }
                                                    },
                                                )
                                                .text_size(px(16.0))
                                                .text_color(move || {
                                                    if is_light() {
                                                        rgba_hex(0x636973, 1.0)
                                                    } else {
                                                        rgba_hex(0x8c92a0, 1.0)
                                                    }
                                                }),
                                            ),
                                    )
                                    .child(when(
                                        move || expanded.get(),
                                        move || {
                                            view()
                                                .w_full()
                                                .pt(px(10.0))
                                                .border_t(px(1.0))
                                                .border_color(move || {
                                                    if is_light() {
                                                        rgba_hex(0x23262b, 0.08)
                                                    } else {
                                                        rgba_hex(0xd4d2ca, 0.09)
                                                    }
                                                })
                                                .child(render_markdown_body(
                                                    &answer_src,
                                                    15.0,
                                                    1.78,
                                                    host_text_selection,
                                                    is_light,
                                                ))
                                        },
                                    ))
                            }
                            document::DocBlock::TextBlock {
                                block_id,
                                text: body,
                                seek_ms: maybe_ms,
                                ..
                            } => {
                                let maybe_ms = *maybe_ms;
                                let is_spoken = block_id.starts_with("say-");
                                if is_spoken && maybe_ms.is_some() {
                                    let block_id_owned = block_id.clone();
                                    view()
                                        .w_full()
                                        .on_press(move |e: &PressEvent| {
                                            let m = pin_metrics_blk.borrow();
                                            let (blk_top, blk_h) = m
                                                .block_rects
                                                .get(&idx)
                                                .copied()
                                                .unwrap_or((0.0, 24.0));
                                            let cw = (m.viewport_w - 56.0).clamp(160.0, 640.0);
                                            let content_x = ((m.viewport_w - cw) * 0.5).max(28.0);
                                            let click_x = content_x + e.position.x.0;
                                            let click_y = blk_top + e.position.y.0;
                                            let r = pin_st_blk.borrow();
                                            let computed_pin = compute_text_play_pin_coords(
                                                &block_id_owned,
                                                blk_top,
                                                blk_h,
                                                click_x,
                                                click_y,
                                                content_x,
                                                &m.cached_glyphs,
                                                &r.beats,
                                                &r.caption_marks,
                                            );
                                            drop(r);
                                            drop(m);
                                            if let Some((px_x, py_y, line_h, word_w, target_ms)) =
                                                computed_pin
                                            {
                                                drop_pin_blk(TextPlayPin {
                                                    x: px_x,
                                                    y: py_y,
                                                    line_h,
                                                    word_w,
                                                    target_ms,
                                                });
                                            }
                                        })
                                        .child(render_markdown_body(
                                            &body,
                                            16.5,
                                            1.82,
                                            host_text_selection,
                                            is_light,
                                        ))
                                } else if let Some(ms) = maybe_ms {
                                    button()
                                        .w_full()
                                        .items_start()
                                        .on_press(move || {
                                            dismiss_pin_blk();
                                            seek_click(ms);
                                        })
                                        .cursor(Cursor::Pointer)
                                        .child(render_markdown_body(
                                            &body,
                                            16.5,
                                            1.82,
                                            host_text_selection,
                                            is_light,
                                        ))
                                } else {
                                    view()
                                        .w_full()
                                        .on_press(move |_: &PressEvent| {
                                            dismiss_pin_blk();
                                        })
                                        .child(render_markdown_body(
                                            &body,
                                            16.5,
                                            1.82,
                                            host_text_selection,
                                            is_light,
                                        ))
                                }
                            }
                        };

                        // 包裹块：h1 渲染为品牌蓝通栏横幅，其余块居中限宽 640px；上报相对 page_col 的局部坐标
                        let m_layout = scroll_metrics.clone();
                        let st_blk_layout = state.clone();
                        let ticks_blk_layout = board_ticks.clone();
                        let wrapped = if is_hero_h1 {
                            view()
                                .w_full()
                                .pb(px(22.0))
                                .on_layout(move |b: &Bounds<Points>| {
                                    let mut m = m_layout.borrow_mut();
                                    let prev =
                                        m.block_rects.insert(idx, (b.origin.y.0, b.size.height.0));
                                    if prev != Some((b.origin.y.0, b.size.height.0)) {
                                        m.layout_rev = m.layout_rev.wrapping_add(1);
                                    }
                                })
                                .child(
                                    view()
                                        .test_id("reader-hero-banner")
                                        .w_full()
                                        .px(px(28.0))
                                        .pt(px(34.0))
                                        .pb(px(30.0))
                                        .items_center()
                                        .bg(move || {
                                            if is_light() {
                                                rgba_hex(0x2268d1, 1.0)
                                            } else {
                                                rgba_hex(0x1d468a, 1.0)
                                            }
                                        })
                                        .child(view().w_full().max_w(px(640.0)).child(inner)),
                                )
                        } else {
                            let container =
                                view().w_full().max_w(px(640.0)).relative().child(inner);
                            let total_blocks = blocks.len();
                            let blk_layout_cb = on_layout.clone();
                            let blk_all_blocks = blocks.clone();
                            view()
                                .w_full()
                                .px(px(28.0))
                                .pb(px(16.0))
                                .items_center()
                                .on_layout(move |b: &Bounds<Points>| {
                                    let (any_vis, snap) = {
                                        let mut m = m_layout.borrow_mut();
                                        let prev = m
                                            .block_rects
                                            .insert(idx, (b.origin.y.0, b.size.height.0));
                                        if prev != Some((b.origin.y.0, b.size.height.0)) {
                                            m.layout_rev = m.layout_rev.wrapping_add(1);
                                        }
                                        let vis = if m.view_block_idx.values().any(|&bi| bi == idx)
                                        {
                                            Some(any_live_view_visible(&st_blk_layout.borrow(), &m))
                                        } else {
                                            None
                                        };
                                        let snap = if m.block_rects.len() >= total_blocks {
                                            build_layout_snapshot(&m, &blk_all_blocks)
                                        } else {
                                            None
                                        };
                                        (vis, snap)
                                    };
                                    if let Some(vis) = any_vis {
                                        ticks_blk_layout.sync_visible_sims(vis);
                                    }
                                    if let Some(snap) = snap {
                                        blk_layout_cb(snap);
                                    }
                                })
                                .child(container)
                        };
                        page_col = page_col.child(wrapped);
                    }
                    let layout_cb = on_layout.clone();
                    let layout_blocks = blocks.clone();
                    let metrics_page = scroll_metrics.clone();
                    let col_ref_query = page_col_ref.clone();
                    let play_pin_overlay = {
                        let seek_and_play = seek_and_play.clone();
                        let exit_pin_play = exit_pin_play.clone();
                        when(
                            move || pin_mounted.get(),
                            move || {
                                let seek_and_play = seek_and_play.clone();
                                let exit_pin_play = exit_pin_play.clone();
                                let pin_col = move || {
                                    if is_light() {
                                        rgba_hex(0x2268d1, 1.0)
                                    } else {
                                        rgba_hex(0x3b82f6, 1.0)
                                    }
                                };
                                let word_flash = view()
                                    .absolute()
                                    .left(move || px((pin_frame.get().flash_x - 2.0).max(0.0)))
                                    .top(move || px((pin_frame.get().flash_y - 1.0).max(0.0)))
                                    .w(move || px((pin_frame.get().flash_w + 4.0).max(0.0)))
                                    .h(move || px(pin_frame.get().flash_h + 2.0))
                                    .rounded(px(4.0))
                                    .pointer_events(PointerEvents::None)
                                    .bg(move || {
                                        let a = (if is_light() { 0.16 } else { 0.22 })
                                            * pin_frame.get().flash_op;
                                        rgba_hex(if is_light() { 0x2268d1 } else { 0x60a5fa }, a)
                                    });
                                let stem = view()
                                    .absolute()
                                    .left(move || px((pin_frame.get().x - 1.25).max(1.0)))
                                    .top(move || px((pin_frame.get().y - 1.5).max(0.0)))
                                    .w(px(2.5))
                                    .h(move || px(pin_frame.get().line_h + 1.5))
                                    .rounded(px(1.5))
                                    .pointer_events(PointerEvents::None)
                                    .scale_y(move || pin_frame.get().stem_scale_y)
                                    .opacity(move || pin_frame.get().stem_op)
                                    .bg(pin_col);
                                let head = button()
                                    .test_id("text-play-pin-btn")
                                    .w_full()
                                    .h_full()
                                    .rounded(px(11.0))
                                    .items_center()
                                    .justify_center()
                                    .bg(pin_col)
                                    .shadow_sm()
                                    .hover(|s| s.scale(1.08).shadow_md())
                                    .active(|s| s.scale(0.94))
                                    .cursor(Cursor::Pointer)
                                    .on_press(move || {
                                        if let Some(ms) = exit_pin_play() {
                                            seek_and_play(ms);
                                        }
                                    })
                                    .child(render_icon(
                                        || crate::icons::PlayerIcon::Play,
                                        11.0,
                                        || rgba_hex(0xffffff, 1.0),
                                    ));
                                let head_wrap = view()
                                    .absolute()
                                    .left(move || px((pin_frame.get().x - 11.0).max(2.0)))
                                    .top(move || px((pin_frame.get().y - 20.0).max(2.0)))
                                    .w(px(22.0))
                                    .h(px(22.0))
                                    .scale(move || pin_frame.get().head_scale)
                                    .translate_y(move || px(pin_frame.get().head_ty))
                                    .opacity(move || pin_frame.get().head_op)
                                    .child(head);
                                view()
                                    .absolute()
                                    .inset_0()
                                    .pointer_events(PointerEvents::BoxNone)
                                    .child(word_flash)
                                    .child(stem)
                                    .child(head_wrap)
                            },
                        )
                    };
                    page_col
                        .on_layout(move |b: &Bounds<Points>| {
                            let width_now = b.size.width.0;
                            let has_text = layout_blocks.iter().any(|blk| {
                                matches!(
                                    blk,
                                    document::DocBlock::Heading { .. }
                                        | document::DocBlock::TextBlock { .. }
                                        | document::DocBlock::Think { .. }
                                )
                            });
                            let (snap, need_glyphs, glyph_gen) = {
                                let mut m = metrics_page.borrow_mut();
                                m.content_h = b.size.height.0;
                                if !has_text {
                                    m.glyphs_settled = true;
                                    (
                                        build_layout_snapshot(&m, &layout_blocks),
                                        false,
                                        m.glyphs_generation,
                                    )
                                } else {
                                    let need = width_now > 1.0
                                        && (m.cached_glyphs.is_empty()
                                            || (m.glyphs_width - width_now).abs() > 1.0);
                                    let next_gen = if need {
                                        m.glyphs_width = width_now;
                                        m.glyphs_settled = false;
                                        m.glyphs_generation = m.glyphs_generation.wrapping_add(1);
                                        m.glyphs_generation
                                    } else {
                                        m.glyphs_generation
                                    };
                                    (build_layout_snapshot(&m, &layout_blocks), need, next_gen)
                                }
                            };
                            if let Some(snap) = snap {
                                layout_cb(snap);
                            }
                            if need_glyphs {
                                let col_ref = col_ref_query.clone();
                                let metrics_async = metrics_page.clone();
                                let blocks_async = layout_blocks.clone();
                                let cb_async = layout_cb.clone();
                                nsh_core::element::Owner::detached().run(move || {
                                    nsh_core::element::spawn(async move {
                                        let mut rects = col_ref.text_glyph_rects().await;
                                        for _ in 0..3 {
                                            if !rects.is_empty() {
                                                break;
                                            }
                                            nsh_core::element::timer(
                                                std::time::Duration::from_millis(50),
                                            )
                                            .await;
                                            if metrics_async.borrow().glyphs_generation != glyph_gen
                                            {
                                                return;
                                            }
                                            rects = col_ref.text_glyph_rects().await;
                                        }
                                        if rects.is_empty() {
                                            let mut m = metrics_async.borrow_mut();
                                            if m.glyphs_generation == glyph_gen {
                                                m.glyphs_width = 0.0;
                                            }
                                            return;
                                        }
                                        let glyphs: Vec<crate::reader_view::TutorGlyphBox> = rects
                                            .into_iter()
                                            .map(|g| crate::reader_view::TutorGlyphBox {
                                                text: g.text,
                                                x: f64::from(g.bounds.origin.x.0),
                                                y: f64::from(g.bounds.origin.y.0),
                                                w: f64::from(g.bounds.size.width.0),
                                                h: f64::from(g.bounds.size.height.0),
                                            })
                                            .collect();
                                        let snap = {
                                            let mut m = metrics_async.borrow_mut();
                                            if m.glyphs_generation != glyph_gen {
                                                return;
                                            }
                                            m.cached_glyphs = glyphs;
                                            m.glyphs_settled = true;
                                            build_layout_snapshot(&m, &blocks_async)
                                        };
                                        if let Some(snap) = snap {
                                            cb_async(snap);
                                        }
                                    });
                                });
                            }
                        })
                        .child(floating_cursor)
                        .child(first_play_sweep)
                        .child(play_pin_overlay)
                        .into_element()
                })),
        )
}

pub(crate) fn build_layout_snapshot(
    m: &ScrollMetrics,
    blocks: &[document::DocBlock],
) -> Option<crate::reader_view::TutorLayoutSnapshot> {
    if m.viewport_w <= 1.0 || m.block_rects.is_empty() {
        return None;
    }
    let content_w = (f64::from(m.viewport_w) - 56.0).clamp(120.0, 640.0);
    let content_x = ((f64::from(m.viewport_w) - content_w) * 0.5).max(28.0);
    let mut out = Vec::new();
    let mut regions = Vec::new();
    let mut max_bottom = f64::from(m.content_h);
    for (idx, blk) in blocks.iter().enumerate() {
        let Some(&(top_y, height)) = m.block_rects.get(&idx) else {
            continue;
        };
        max_bottom = max_bottom.max(f64::from(top_y + height));
        if height > 2.0 {
            let region_meta = match blk {
                document::DocBlock::SceneRef { .. } => Some((
                    crate::reader_view::TutorRegionKind::InteractiveBoard,
                    String::new(),
                )),
                document::DocBlock::Formula { tex, .. } => Some((
                    crate::reader_view::TutorRegionKind::VisualBlock,
                    tutorlang::strip_span_markup(tex),
                )),
                _ => None,
            };
            if let Some((kind, tex)) = region_meta {
                regions.push(crate::reader_view::TutorSurfaceRegion {
                    region_id: blk.block_id().to_owned(),
                    kind,
                    tex,
                    x: content_x,
                    y: f64::from(top_y),
                    width: content_w,
                    height: (f64::from(height) - 16.0).max(24.0),
                });
            }
        }
        let (text, heading_level, font_size, line_height) = match blk {
            document::DocBlock::Heading { title, level, .. } => {
                let fs = match level {
                    1 => 26.0,
                    2 => 20.0,
                    _ => 17.0,
                };
                (title.clone(), u32::from(*level), fs, fs * 1.35)
            }
            document::DocBlock::TextBlock { text, .. } => (text.clone(), 0, 15.0, 26.0),
            document::DocBlock::Think {
                question,
                answer_md,
                ..
            } => (
                if answer_md.trim().is_empty() {
                    question.clone()
                } else {
                    format!("{question}\n{answer_md}")
                },
                0,
                15.0,
                25.0,
            ),
            _ => continue,
        };
        if text.trim().is_empty() || height <= 2.0 {
            continue;
        }
        out.push(crate::reader_view::TutorTextBlockLayout {
            block_id: blk.block_id().to_owned(),
            text,
            heading_level,
            x: content_x,
            y: f64::from(top_y),
            width: content_w,
            height: (f64::from(height) - 16.0).max(line_height),
            font_size,
            line_height,
            beat_start_ms: blk.reveal_ms(),
        });
    }
    let content_bottom_y = if m.scroll_bottom_y > m.scroll_top_y {
        f64::from(m.scroll_bottom_y)
    } else {
        f64::from(m.scroll_top_y + m.viewport_h)
    };
    let ready = out.is_empty() || (m.glyphs_settled && !m.cached_glyphs.is_empty());
    Some(crate::reader_view::TutorLayoutSnapshot {
        viewport_width: f64::from(m.viewport_w),
        viewport_height: f64::from(m.viewport_h),
        content_top_y: f64::from(m.scroll_top_y),
        content_bottom_y,
        content_height: max_bottom.max(f64::from(m.viewport_h)).max(1.0),
        content_x,
        content_width: content_w,
        scroll_y: f64::from(m.scroll_y),
        ready,
        blocks: out,
        glyphs: m.cached_glyphs.clone(),
        regions,
        regions_rev: m.layout_rev,
    })
}

/// 根据点击坐标与逐字字形框计算播放游标（蓝针）坐标、吸附词宽与精确跳转毫秒；返回 `(x, y, line_h, word_w, target_ms)`。
pub(crate) fn compute_text_play_pin_coords(
    block_id: &str,
    block_top: f32,
    block_h: f32,
    click_x: f32,
    click_y: f32,
    content_x: f32,
    glyphs: &[crate::reader_view::TutorGlyphBox],
    beats: &[tutorlang::SayBeatCue],
    caption_marks: &std::collections::HashMap<
        String,
        Vec<crate::caption_splitter::TimedCaptionMark>,
    >,
) -> Option<(f32, f32, f32, f32, f64)> {
    let beat = beats
        .iter()
        .find(|b| b.beat_id == block_id || format!("say-{}", b.seq) == block_id)?;

    let mut block_glyphs: Vec<&crate::reader_view::TutorGlyphBox> = glyphs
        .iter()
        .filter(|g| {
            let cy = g.y + g.h * 0.5;
            cy >= f64::from(block_top - 4.0) && cy <= f64::from(block_top + block_h + 4.0)
        })
        .collect();
    block_glyphs.sort_by(|a, b| {
        let ay = a.y + a.h * 0.5;
        let by = b.y + b.h * 0.5;
        if (ay - by).abs() > (a.h.min(b.h) * 0.45).max(4.0) {
            ay.total_cmp(&by)
        } else {
            a.x.total_cmp(&b.x)
        }
    });

    // 尚未采样字形时，诚实吸附到段首
    if block_glyphs.is_empty() {
        let (px, py, ph) = block_glyphs
            .first()
            .map(|g| (g.x as f32, g.y as f32, (g.h as f32).clamp(16.0, 34.0)))
            .unwrap_or((content_x, block_top, 24.0));
        return Some((px, py, ph, 0.0, beat.start_ms));
    }

    // 1. 先找到纵向最匹配、横向最接近点击处的字形索引
    let cx = f64::from(click_x);
    let cy = f64::from(click_y);
    let mut best_idx = 0usize;
    let mut best_score = f64::INFINITY;
    for (i, g) in block_glyphs.iter().enumerate() {
        let gy_mid = g.y + g.h * 0.5;
        let dy = if cy >= g.y && cy <= g.y + g.h {
            0.0
        } else {
            (cy - gy_mid).abs()
        };
        let dx = if cx >= g.x && cx <= g.x + g.w {
            0.0
        } else {
            (cx - g.x).abs().min((cx - (g.x + g.w)).abs())
        };
        let score = dy * 1000.0 + dx;
        if score < best_score {
            best_score = score;
            best_idx = i;
        }
    }

    // 2. 向左吸附到最近的词首（借助 icu_segmenter 分词边界）
    let mut reconstructed = String::new();
    let mut glyph_byte_starts: Vec<usize> = Vec::with_capacity(block_glyphs.len());
    for g in &block_glyphs {
        glyph_byte_starts.push(reconstructed.len());
        reconstructed.push_str(&g.text);
    }
    let hit_byte = glyph_byte_starts[best_idx];
    let segmenter = icu_segmenter::WordSegmenter::new_auto(Default::default());
    let mut snapped_byte = 0usize;
    let mut next_word_byte = reconstructed.len();
    for b in segmenter.segment_str(&reconstructed) {
        if b <= hit_byte {
            snapped_byte = b;
        } else {
            next_word_byte = b;
            break;
        }
    }
    let snapped_idx = glyph_byte_starts
        .partition_point(|&b| b < snapped_byte)
        .min(block_glyphs.len() - 1);
    let snapped_glyph = block_glyphs[snapped_idx];
    let pin_x = snapped_glyph.x as f32;
    let pin_y = snapped_glyph.y as f32;
    let pin_h = (snapped_glyph.h as f32).clamp(16.0, 34.0);
    let mut word_max_x = snapped_glyph.x + snapped_glyph.w;
    for j in snapped_idx..block_glyphs.len() {
        if glyph_byte_starts[j] >= next_word_byte {
            break;
        }
        let g = block_glyphs[j];
        if (g.y - snapped_glyph.y).abs() < f64::from(pin_h) * 0.5 {
            word_max_x = word_max_x.max(g.x + g.w);
        }
    }
    let word_w = ((word_max_x - snapped_glyph.x) as f32)
        .max(snapped_glyph.w as f32)
        .clamp(14.0, 220.0);

    // 3. 将显示字符索引映射到口播时间偏移（优先使用 TTS 对齐 marks，否则按 [display|speech] 映射比例）
    let disp_char = reconstructed[..glyph_byte_starts[snapped_idx]]
        .chars()
        .count();
    let total_disp_chars = reconstructed.chars().count().max(1);
    let frac = if let Some(raw) = beat.raw_markdown.as_deref() {
        let parsed = tutorlang::parse_speech_markdown(raw);
        let mapped_char = ((disp_char as f64 / total_disp_chars as f64)
            * parsed.display_plain.chars().count() as f64)
            .round() as usize;
        parsed.display_char_to_speech_fraction(mapped_char)
    } else {
        (disp_char as f64 / total_disp_chars as f64).clamp(0.0, 1.0)
    };

    let rel_ms = if let Some(marks) = caption_marks.get(&beat.beat_id)
        && !marks.is_empty()
    {
        let speech_chars = beat.speech_text.chars().count().max(1) as f64;
        let target_utf16 = (frac * speech_chars).round() as usize;
        let mut chosen = frac * beat.speech_duration_ms;
        for m in marks {
            if target_utf16 <= m.text_end {
                chosen = m.relative_ms;
                break;
            }
            chosen = m.relative_ms;
        }
        chosen
    } else {
        frac * beat.speech_duration_ms
    };

    Some((
        pin_x,
        pin_y,
        pin_h,
        word_w,
        beat.start_ms + rel_ms.clamp(0.0, beat.speech_duration_ms),
    ))
}

/// 将段内连续朗读进度 `progress` 离散锁行到当前视觉行，返回 `(y, h)`；同一行内保持静止，进入下一行时再跳变。
pub(crate) fn resolve_reading_cursor_line_span(
    block_id: &str,
    rect_y: f32,
    rect_h: f32,
    content_y: f32,
    content_h: f32,
    cursor_line_h: f32,
    progress: f32,
    glyphs: &[crate::reader_view::TutorGlyphBox],
    beats: &[tutorlang::SayBeatCue],
) -> (f32, f32) {
    let beat = beats
        .iter()
        .find(|b| b.beat_id == block_id || format!("say-{}", b.seq) == block_id);
    let display_progress = if let Some(raw) = beat.and_then(|b| b.raw_markdown.as_deref()) {
        let parsed = tutorlang::parse_speech_markdown(raw);
        let speech_char = (f64::from(progress.clamp(0.0, 1.0))
            * parsed.speech_text.chars().count() as f64)
            .round() as usize;
        let disp_char = parsed.speech_char_to_display_char(speech_char);
        (disp_char as f32 / parsed.display_plain.chars().count().max(1) as f32).clamp(0.0, 1.0)
    } else {
        progress.clamp(0.0, 1.0)
    };

    let mut block_glyphs: Vec<&crate::reader_view::TutorGlyphBox> = glyphs
        .iter()
        .filter(|g| {
            let cy = g.y + g.h * 0.5;
            cy >= f64::from(rect_y - 4.0) && cy <= f64::from(rect_y + rect_h + 4.0)
        })
        .collect();
    block_glyphs.sort_by(|a, b| {
        let ay = a.y + a.h * 0.5;
        let by = b.y + b.h * 0.5;
        if (ay - by).abs() > (a.h.min(b.h) * 0.45).max(4.0) {
            ay.total_cmp(&by)
        } else {
            a.x.total_cmp(&b.x)
        }
    });

    let mut lines: Vec<(f32, f32, usize)> = Vec::new();
    for g in block_glyphs {
        let top = g.y as f32;
        let bottom = (g.y + g.h) as f32;
        let mid_y = (top + bottom) * 0.5;
        let ch_count = g.text.chars().count().max(1);
        if let Some((l_top, l_bot, count)) = lines.last_mut() {
            let l_h = (*l_bot - *l_top).max(1.0);
            let l_mid = (*l_top + *l_bot) * 0.5;
            if (mid_y - l_mid).abs() <= (l_h * 0.45).max(6.0) {
                *l_top = (*l_top).min(top);
                *l_bot = (*l_bot).max(bottom);
                *count += ch_count;
                continue;
            }
        }
        lines.push((top, bottom, ch_count));
    }

    if !lines.is_empty() {
        let total_chars: usize = lines.iter().map(|(_, _, c)| *c).sum::<usize>().max(1);
        let target_char = ((display_progress.min(0.9999) * total_chars as f32).floor() as usize)
            .min(total_chars - 1);
        let mut acc = 0usize;
        let mut chosen = lines[0];
        for line in lines {
            acc += line.2;
            chosen = line;
            if target_char < acc {
                break;
            }
        }
        let line_h = (chosen.1 - chosen.0).clamp(16.0, 34.0);
        let h = line_h.min(cursor_line_h);
        let y = (chosen.0 + (line_h - h) * 0.5).max(0.0);
        return (y, h);
    }

    let est_lines = (content_h / 30.0).round().max(1.0) as usize;
    let h = content_h.min(cursor_line_h);
    if est_lines <= 1 {
        return (content_y, h);
    }
    let line_idx =
        ((display_progress.min(0.9999) * est_lines as f32).floor() as usize).min(est_lines - 1);
    let step = (content_h - h).max(0.0) / (est_lines - 1) as f32;
    (content_y + step * line_idx as f32, h)
}

#[cfg(test)]
mod reading_cursor_tests {
    use super::resolve_reading_cursor_line_span;
    use crate::reader_view::TutorGlyphBox;

    fn make_line_glyphs(y: f64, h: f64, count: usize) -> Vec<TutorGlyphBox> {
        (0..count)
            .map(|i| TutorGlyphBox {
                text: "字".to_owned(),
                x: 40.0 + (i as f64) * 16.0,
                y,
                w: 15.0,
                h,
            })
            .collect()
    }

    #[test]
    fn reading_cursor_locks_to_visual_line_until_next_line() {
        let mut glyphs = make_line_glyphs(100.0, 24.0, 29);
        glyphs.extend(make_line_glyphs(130.0, 24.0, 7));

        let line0_ys: Vec<f32> = [0.0, 0.25, 0.55, 0.78]
            .into_iter()
            .map(|p| {
                resolve_reading_cursor_line_span(
                    "say-1",
                    96.0,
                    72.0,
                    100.0,
                    56.0,
                    22.0,
                    p,
                    &glyphs,
                    &[],
                )
                .0
            })
            .collect();
        assert!(line0_ys.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-4));
        assert!((line0_ys[0] - 101.0).abs() < 1e-4);

        let line1_ys: Vec<f32> = [0.85, 0.95, 1.0]
            .into_iter()
            .map(|p| {
                resolve_reading_cursor_line_span(
                    "say-1",
                    96.0,
                    72.0,
                    100.0,
                    56.0,
                    22.0,
                    p,
                    &glyphs,
                    &[],
                )
                .0
            })
            .collect();
        assert!(line1_ys.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-4));
        assert!((line1_ys[0] - 131.0).abs() < 1e-4);

        // 空字形回退也按估计行数离散锁行
        let (fb0, _) =
            resolve_reading_cursor_line_span("say-1", 96.0, 72.0, 100.0, 58.0, 22.0, 0.2, &[], &[]);
        let (fb0_b, _) = resolve_reading_cursor_line_span(
            "say-1",
            96.0,
            72.0,
            100.0,
            58.0,
            22.0,
            0.45,
            &[],
            &[],
        );
        let (fb1, _) = resolve_reading_cursor_line_span(
            "say-1",
            96.0,
            72.0,
            100.0,
            58.0,
            22.0,
            0.75,
            &[],
            &[],
        );
        assert!((fb0 - fb0_b).abs() < 1e-4);
        assert!(fb1 > fb0 + 10.0);
    }
}
