use std::collections::{HashMap, HashSet};

use tutorlang::{
    DragSession, GateKind, ModelState, SayBeatCue, SceneProgram, SceneTree, ScriptDiagnostic,
    TimelineEvaluation, TutorDoc, TutorLangSession, TutorTimelineRuntime, lerp_scene_tree,
};

use crate::caption_splitter::{DEFAULT_MAX_CAPTION_COLS, TimedCaptionMark, active_caption_slice};
use crate::scene_renderer::D2DragHit;

/// 播放状态机（与视口滚动跟随严格正交）。
#[derive(Clone, Debug, PartialEq)]
pub enum PlaybackMode {
    Playing,
    PausedByUser,
    PausedForExplore {
        board_id: String,
        origin_time_ms: f64,
        modified: bool,
    },
    WaitingAtGate {
        seq: u32,
        board_id: String,
        attempts: u32,
        entered_wall_ms: f64,
        solved_at_wall_ms: Option<f64>,
        pause_after_solve: bool,
    },
    Completed,
}

/// 视口滚动跟随状态机（与播放状态机严格正交）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrollFollowMode {
    Following,
    Detached,
}

/// 学习/授课场景模式（顶部标题栏一键切换）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudyMode {
    /// 默认自学连续模式。
    SelfStudy,
    /// 课堂授课步进模式（章节与门禁处自动停顿，支持翻页笔）。
    Classroom,
}

/// 画板探索保护记录：记录用户修改后的参数以及“保持参数继续听”的基线快照。
#[derive(Clone, Debug)]
pub struct ExploreBoardGuard {
    pub keep_params: bool,
    /// 进入探索或保持参数时，时间轴对该画板原本求值出的状态；一旦后续时间轴写出新关键帧即触发 450ms 平滑接管。
    pub baseline_timeline_state: ModelState,
}

/// 探索态点击「还原并继续讲解」后的过渡接管任务（过渡完成后再出声）。
#[derive(Clone, Debug)]
pub struct PendingRestore {
    pub board_id: String,
    pub resume_after: bool,
    pub end_wall_ms: f64,
}

pub struct D2SpringTransition {
    pub from_tree: SceneTree,
    pub to_tree: SceneTree,
    pub start_wall_ms: f64,
    pub duration_ms: f64,
}

/// 主画布（2D / 3D 统一）纯观察缩放范围：`0.25× – 24×`。
pub const VIEW_MIN_ZOOM: f64 = 0.25;
pub const VIEW_MAX_ZOOM: f64 = 24.0;
/// 显微镜目镜叠加放大倍率范围：`1.5× – 12×`。
pub const LOUPE_MIN_ZOOM: f64 = 1.5;
pub const LOUPE_MAX_ZOOM: f64 = 12.0;

/// 统一相机 240ms 平滑复位过渡（2D 平移/缩放 + 3D 轨道旋转/缩放一并缓动归位）。
#[derive(Clone, Debug)]
pub struct CameraResetTransition {
    pub from_pan_2d: [f64; 2],
    pub from_zoom_2d: f64,
    pub from_orbit_delta: [f64; 2],
    pub from_zoom_3d: f64,
    pub start_wall_ms: f64,
    pub duration_ms: f64,
}

/// 3D 相机平滑旋转到正交视角的过渡状态。
#[derive(Clone, Debug)]
pub struct OrbitTargetTransition {
    pub from_orbit_delta: [f64; 2],
    pub to_orbit_delta: [f64; 2],
    pub start_wall_ms: f64,
    pub duration_ms: f64,
}

/// 统一视图交互相机（供全部 2D/3D 视图共享，消除 D2 与 BoardState 相机双轨割裂）。
#[derive(Clone, Debug)]
pub struct ViewCameraState {
    pub pan_2d: [f64; 2],
    pub zoom_2d: f64,
    /// 3D 相对讲师默认视角的轨道角增量 `[delta_yaw, delta_pitch]`（弧度，未吸附原值保证拖拽顺滑）。
    pub orbit_delta: [f64; 2],
    pub zoom_3d: f64,
    pub reset_anim: Option<CameraResetTransition>,
    /// 3D 拖拽松手后的惯性角速度 `[vyaw, vpitch]`（rad/ms）。
    pub orbit_vel: [f64; 2],
    pub last_inertia_ms: f64,
    /// 点击 3D `x/y/z` 轴标时的平滑正交对齐动画。
    pub orbit_target_anim: Option<OrbitTargetTransition>,
}

impl Default for ViewCameraState {
    fn default() -> Self {
        Self {
            pan_2d: [0.0, 0.0],
            zoom_2d: 1.0,
            orbit_delta: [0.0, 0.0],
            zoom_3d: 1.0,
            reset_anim: None,
            orbit_vel: [0.0, 0.0],
            last_inertia_ms: 0.0,
            orbit_target_anim: None,
        }
    }
}

impl ViewCameraState {
    pub const MAX_PITCH_RAD: f64 = 1.4835298641951802; // 85°（防止上下倒置反手）
    const SNAP_THRESHOLD_RAD: f64 = 0.08726646259971647; // 5° 正视图轻磁吸阈值

    pub fn is_modified(&self) -> bool {
        self.pan_2d[0].abs() > 1e-4
            || self.pan_2d[1].abs() > 1e-4
            || (self.zoom_2d - 1.0).abs() > 1e-4
            || self.orbit_delta[0].abs() > 1e-4
            || self.orbit_delta[1].abs() > 1e-4
            || (self.zoom_3d - 1.0).abs() > 1e-4
    }

    /// 将 2D 平移与缩放应用到讲师默认数学边界 `[xmin, xmax, ymin, ymax]`。
    pub fn apply_2d_bounds(&self, base: [f64; 4]) -> [f64; 4] {
        let zoom = self.zoom_2d.clamp(VIEW_MIN_ZOOM, VIEW_MAX_ZOOM);
        let cx = (base[0] + base[1]) * 0.5 + self.pan_2d[0];
        let cy = (base[2] + base[3]) * 0.5 + self.pan_2d[1];
        let hx = (base[1] - base[0]) * 0.5 / zoom;
        let hy = (base[3] - base[2]) * 0.5 / zoom;
        [cx - hx, cx + hx, cy - hy, cy + hy]
    }

    /// 以画板归一化指针位置 `(anchor_nx, anchor_ny)`（0..1，y 向下）为不动点执行 2D 定点缩放。
    pub fn zoom_2d_at(&mut self, base: [f64; 4], anchor_nx: f64, anchor_ny: f64, factor: f64) {
        self.reset_anim = None;
        let cur = self.apply_2d_bounds(base);
        let nx = anchor_nx.clamp(0.0, 1.0);
        let ny = anchor_ny.clamp(0.0, 1.0);
        let anchor_wx = cur[0] + nx * (cur[1] - cur[0]);
        let anchor_wy = cur[3] - ny * (cur[3] - cur[2]);
        let next_zoom = (self.zoom_2d * factor).clamp(VIEW_MIN_ZOOM, VIEW_MAX_ZOOM);
        let base_w = base[1] - base[0];
        let base_h = base[3] - base[2];
        let next_w = base_w / next_zoom;
        let next_h = base_h / next_zoom;
        let next_xmin = anchor_wx - nx * next_w;
        let next_ymax = anchor_wy + ny * next_h;
        let next_cx = next_xmin + next_w * 0.5;
        let next_cy = next_ymax - next_h * 0.5;
        let base_cx = (base[0] + base[1]) * 0.5;
        let base_cy = (base[2] + base[3]) * 0.5;
        self.zoom_2d = next_zoom;
        self.pan_2d = [next_cx - base_cx, next_cy - base_cy];
    }

    /// 计算应用限幅（±85°）与正视图轻磁吸（±5°）后的 3D 绝对 `[yaw, pitch]`。
    pub fn snapped_3d_angles(&self, base_yaw: f64, base_pitch: f64) -> [f64; 2] {
        let mut yaw = base_yaw + self.orbit_delta[0];
        let mut pitch =
            (base_pitch + self.orbit_delta[1]).clamp(-Self::MAX_PITCH_RAD, Self::MAX_PITCH_RAD);
        if self.orbit_delta[0].abs() > 1e-4 || self.orbit_delta[1].abs() > 1e-4 {
            // 仅在用户主动旋转后启用正视图轻磁吸，避免干扰讲师预设视角
            if pitch.abs() < Self::SNAP_THRESHOLD_RAD {
                pitch = 0.0;
            } else if (Self::MAX_PITCH_RAD - pitch.abs()) < Self::SNAP_THRESHOLD_RAD {
                pitch = pitch.signum() * Self::MAX_PITCH_RAD;
            }
            let quarter = std::f64::consts::FRAC_PI_2;
            let nearest_q = (yaw / quarter).round() * quarter;
            if (yaw - nearest_q).abs() < Self::SNAP_THRESHOLD_RAD {
                yaw = nearest_q;
            }
        }
        [yaw, pitch]
    }

    /// 启动平滑复位动画（默认 240ms cubic ease-out）。
    pub fn start_reset(&mut self, now_wall_ms: f64, duration_ms: f64) {
        self.orbit_vel = [0.0, 0.0];
        self.orbit_target_anim = None;
        if !self.is_modified() {
            self.reset_anim = None;
            return;
        }
        if duration_ms <= 1.0 {
            *self = Self::default();
            return;
        }
        self.reset_anim = Some(CameraResetTransition {
            from_pan_2d: self.pan_2d,
            from_zoom_2d: self.zoom_2d,
            from_orbit_delta: self.orbit_delta,
            from_zoom_3d: self.zoom_3d,
            start_wall_ms: now_wall_ms,
            duration_ms,
        });
    }

    /// 启动 3D 轨道旋转松手惯性阻尼（约 250ms 指数衰减）。
    pub fn start_orbit_inertia(&mut self, vel_rad_per_ms: [f64; 2], now_wall_ms: f64) {
        self.reset_anim = None;
        self.orbit_target_anim = None;
        let speed = vel_rad_per_ms[0].hypot(vel_rad_per_ms[1]);
        if speed > 0.00015 {
            self.orbit_vel = [
                vel_rad_per_ms[0].clamp(-0.008, 0.008),
                vel_rad_per_ms[1].clamp(-0.008, 0.008),
            ];
            self.last_inertia_ms = now_wall_ms;
        } else {
            self.orbit_vel = [0.0, 0.0];
        }
    }

    /// 平滑旋转 3D 视角到指定相对轨道角 `target_delta`（供点击 `x/y/z` 轴标一键正交对齐）。
    pub fn start_orbit_to_delta(
        &mut self,
        target_delta: [f64; 2],
        now_wall_ms: f64,
        duration_ms: f64,
    ) {
        self.reset_anim = None;
        self.orbit_vel = [0.0, 0.0];
        self.orbit_target_anim = Some(OrbitTargetTransition {
            from_orbit_delta: self.orbit_delta,
            to_orbit_delta: [
                target_delta[0],
                target_delta[1].clamp(-Self::MAX_PITCH_RAD, Self::MAX_PITCH_RAD),
            ],
            start_wall_ms: now_wall_ms,
            duration_ms: duration_ms.max(1.0),
        });
    }

    /// 推进复位动画、正交对齐动画或惯性阻尼，返回是否仍在动画中。
    pub fn advance(&mut self, now_wall_ms: f64) -> bool {
        if let Some(tr) = self.reset_anim.as_ref() {
            let u = ((now_wall_ms - tr.start_wall_ms) / tr.duration_ms.max(1.0)).clamp(0.0, 1.0);
            if u >= 1.0 - 1e-4 {
                *self = Self::default();
                return true;
            }
            let eased = 1.0 - (1.0 - u).powi(3);
            let k = 1.0 - eased;
            self.pan_2d = [tr.from_pan_2d[0] * k, tr.from_pan_2d[1] * k];
            self.zoom_2d = 1.0 + (tr.from_zoom_2d - 1.0) * k;
            self.orbit_delta = [tr.from_orbit_delta[0] * k, tr.from_orbit_delta[1] * k];
            self.zoom_3d = 1.0 + (tr.from_zoom_3d - 1.0) * k;
            return true;
        }
        if let Some(tr) = self.orbit_target_anim.as_ref() {
            let u = ((now_wall_ms - tr.start_wall_ms) / tr.duration_ms.max(1.0)).clamp(0.0, 1.0);
            let eased = 1.0 - (1.0 - u).powi(3);
            self.orbit_delta = [
                tr.from_orbit_delta[0] + (tr.to_orbit_delta[0] - tr.from_orbit_delta[0]) * eased,
                (tr.from_orbit_delta[1] + (tr.to_orbit_delta[1] - tr.from_orbit_delta[1]) * eased)
                    .clamp(-Self::MAX_PITCH_RAD, Self::MAX_PITCH_RAD),
            ];
            if u >= 1.0 - 1e-4 {
                self.orbit_delta = tr.to_orbit_delta;
                self.orbit_target_anim = None;
            }
            return true;
        }
        let speed = self.orbit_vel[0].hypot(self.orbit_vel[1]);
        if speed > 0.00005 {
            let dt = (now_wall_ms - self.last_inertia_ms).clamp(0.0, 50.0);
            self.last_inertia_ms = now_wall_ms;
            self.orbit_delta[0] += self.orbit_vel[0] * dt;
            self.orbit_delta[1] = (self.orbit_delta[1] + self.orbit_vel[1] * dt)
                .clamp(-Self::MAX_PITCH_RAD, Self::MAX_PITCH_RAD);
            let decay = (-dt / 105.0).exp();
            self.orbit_vel[0] *= decay;
            self.orbit_vel[1] *= decay;
            if self.orbit_vel[0].hypot(self.orbit_vel[1]) <= 0.00005 {
                self.orbit_vel = [0.0, 0.0];
            }
            return true;
        }
        false
    }
}

/// 场景 2 科学显微镜（Callout Loupe）独立视窗状态：支持随动扫视、单击钉住、2×/4×/8× 物镜平滑切焦与滚轮微调。
#[derive(Clone, Debug)]
pub struct BoardLoupeState {
    pub active: bool,
    pub pinned: bool,
    /// 当前取景焦点（2D 世界坐标）；为 `None` 时默认取当前画板中心。
    pub focus_world: Option<[f64; 2]>,
    /// 3D 视口显微镜取景焦点（归一化画板坐标 `0..=1`）；为 `None` 时默认 `[0.5, 0.5]`。
    pub focus_screen_norm: Option<[f64; 2]>,
    /// 当前生效倍率（`1.5..=10.0`）。
    pub zoom: f64,
    pub from_zoom: f64,
    pub target_zoom: f64,
    pub anim_start_ms: f64,
    pub anim_duration_ms: f64,
    /// 显微镜目镜专属零拷贝 GPU IOSurface（复用源世界缓冲，不重复求解）。
    pub gpu_surface: Option<(u32, [f64; 4])>,
    /// 钉住态下用户自由拖移正圆目镜产生的屏幕偏移（逻辑点，取消钉住或关闭时归零）。
    pub card_offset: [f64; 2],
}

impl Default for BoardLoupeState {
    fn default() -> Self {
        Self {
            active: false,
            pinned: false,
            focus_world: None,
            focus_screen_norm: None,
            zoom: 4.0,
            from_zoom: 4.0,
            target_zoom: 4.0,
            anim_start_ms: 0.0,
            anim_duration_ms: 0.0,
            gpu_surface: None,
            card_offset: [0.0, 0.0],
        }
    }
}

impl BoardLoupeState {
    pub fn start_zoom_to(&mut self, next_zoom: f64, now_wall_ms: f64, duration_ms: f64) {
        let clamped = next_zoom.clamp(LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
        if duration_ms <= 1.0 {
            self.zoom = clamped;
            self.from_zoom = clamped;
            self.target_zoom = clamped;
            self.anim_duration_ms = 0.0;
        } else {
            self.from_zoom = self.zoom;
            self.target_zoom = clamped;
            self.anim_start_ms = now_wall_ms;
            self.anim_duration_ms = duration_ms;
        }
    }

    pub fn advance(&mut self, now_wall_ms: f64) -> bool {
        if self.anim_duration_ms <= 0.0 {
            return false;
        }
        let u = ((now_wall_ms - self.anim_start_ms) / self.anim_duration_ms).clamp(0.0, 1.0);
        let eased = 1.0 - (1.0 - u).powi(3);
        self.zoom = self.from_zoom + (self.target_zoom - self.from_zoom) * eased;
        if u >= 1.0 - 1e-4 {
            self.zoom = self.target_zoom;
            self.anim_duration_ms = 0.0;
        }
        true
    }
}

pub struct D2ViewState {
    pub program: SceneProgram,
    pub state: ModelState,
    pub tree: SceneTree,
    pub transition: Option<D2SpringTransition>,
    /// 统一 3D 视图轨道相机角 `[yaw, pitch]`（弧度）。
    pub orbit_angles: [f64; 2],
    /// 各声明式自动驱动状态键（`v.state(..., play=True)`）的累计推进时长（ms）。
    pub driver_elapsed_ms: HashMap<String, f64>,
    /// 上一次推进状态驱动器的壁钟时间戳（ms）。
    pub last_driver_wall_ms: Option<f64>,
}

pub struct ActiveBodyDrag {
    pub view_id: String,
    pub state_id: String,
    pub body_id: String,
    pub bounds: [f64; 4],
    pub w: f64,
    pub h: f64,
    pub start_x: f64,
    pub start_y: f64,
    /// 3D 视口拖拽时的相机投影与起始世界锚点（2D 视口为 `None`）。
    pub camera_3d: Option<(tutorlang::SpatialProjection, [f64; 3])>,
}

pub struct ActiveD2Drag {
    pub hit: D2DragHit,
    pub start_x: f64,
    pub start_y: f64,
    pub start_wall_ms: f64,
    pub entered_explore: bool,
    pub last_active_path: String,
    /// 本次拖拽直接控制的状态键集合（用于与 `play=True` 自动驱动器无冲突协同）。
    pub dragged_keys: HashSet<String>,
    /// 拖拽开始时的顶层场景节点快照（用于 2D 动/静前景分层，静止曲线只绘一次）
    pub base_nodes: Vec<tutorlang::SceneNode>,
    /// 拖拽期间已发生变化的顶层节点掩码（`true` = 动态层，`false` = 静止前景层）
    pub dynamic_node_mask: Option<Vec<bool>>,
    pub session: Box<DragSession>,
}

/// 递归收集 `DragSpec` 直接修改的状态键集合（如 `vary("b")` → `{"b"}`）。
pub(crate) fn collect_drag_spec_keys(spec: &tutorlang::DragSpec, out: &mut HashSet<String>) {
    match spec {
        tutorlang::DragSpec::Vary { params, .. } => {
            for p in params {
                out.insert(p.key.clone());
            }
        }
        tutorlang::DragSpec::Fixed { state } => {
            for k in state.keys() {
                out.insert(k.clone());
            }
        }
        tutorlang::DragSpec::Between { specs, .. } | tutorlang::DragSpec::Closest { specs, .. } => {
            for s in specs {
                collect_drag_spec_keys(s, out);
            }
        }
        tutorlang::DragSpec::DropTarget { state, .. }
        | tutorlang::DragSpec::SwitchToStateAndFollow { state, .. } => {
            for k in state.keys() {
                out.insert(k.clone());
            }
        }
        tutorlang::DragSpec::WithFloating { inner, .. }
        | tutorlang::DragSpec::WithSnapRadius { inner, .. }
        | tutorlang::DragSpec::WithDropTransition { inner, .. }
        | tutorlang::DragSpec::WithBranchTransition { inner, .. }
        | tutorlang::DragSpec::OnDrop { inner, .. }
        | tutorlang::DragSpec::During { inner, .. }
        | tutorlang::DragSpec::WithChaining { inner, .. }
        | tutorlang::DragSpec::ChangeGap { inner, .. }
        | tutorlang::DragSpec::WhenPointer { inner, .. } => {
            collect_drag_spec_keys(inner, out);
        }
        tutorlang::DragSpec::WhenFar {
            foreground,
            background,
            ..
        } => {
            collect_drag_spec_keys(foreground, out);
            collect_drag_spec_keys(background, out);
        }
    }
}

/// 统一时间观察倍速档位（慢放观测碰撞/晶格，快进观测星云/星系演化）。
pub const SIM_SPEED_STEPS: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// 场景级时间观察态（与空间观察层 `ViewCameraState` / `BoardLoupeState` 正交对称：不改物理方程，仅调控观察时间）。
#[derive(Clone, Debug)]
pub struct SceneTimeControl {
    pub paused: bool,
    pub speed: f64,
}

impl Default for SceneTimeControl {
    fn default() -> Self {
        Self {
            paused: false,
            speed: 1.0,
        }
    }
}

pub struct PlayerState {
    pub world: TutorDoc,
    pub d2_views: HashMap<String, D2ViewState>,
    /// 全视图统一交互相机（2D 平移/定点缩放 + 3D Z-up 轨道旋转/轻磁吸 + 240ms 复位）。
    pub view_cameras: HashMap<String, ViewCameraState>,
    /// 场景 2 独立显微镜目镜状态（每画板独立，纯观察层，不打断播讲）。
    pub view_loupes: HashMap<String, BoardLoupeState>,
    /// 场景级时间观察状态（按 `scene_id` 共享，保证双视口同源严格同步暂停/倍速/单步）。
    pub scene_time: HashMap<String, SceneTimeControl>,
    /// 当前展开「统一观察仪」胶囊的视口 ID 集合（UI 态，支持点击与 CDP 控制）。
    pub open_instruments: HashSet<String>,
    pub timeline: TutorTimelineRuntime,
    pub diagnostics: Vec<ScriptDiagnostic>,
    pub beats: Vec<SayBeatCue>,
    pub drag: Option<ActiveD2Drag>,
    /// 单调递增的交互租约代际：宿主触发取消或终止时递增，用于使迟到 Move/End 自动失效。
    pub interaction_epoch: u64,
    /// 当前活跃拖拽持有的代际令牌（取消时置 `None`）。
    pub active_drag_epoch: Option<u64>,
    pub body_drag: Option<ActiveBodyDrag>,
    /// 正交双状态机：播放态。
    pub playback_mode: PlaybackMode,
    /// 正交双状态机：视口滚动跟随态。
    pub scroll_mode: ScrollFollowMode,
    /// 顶部标题栏切换：自学 / 课堂授课模式。
    pub study_mode: StudyMode,
    /// 顶部标题栏切换：展开全文（讲义/速览模式）。
    pub expand_all: bool,
    /// 高水位披露时间戳（回拖进度条绝不收起已到达内容）。
    pub high_water_mark_ms: f64,
    /// 会话内已通过的门禁集合（二刷不再强制锁死）。
    pub passed_gates: HashSet<u32>,
    /// 处于探索态或「保持当前参数继续听」保护中的画板。
    pub explored_boards: HashMap<String, ExploreBoardGuard>,
    /// 等待平滑还原完成后自动续播的任务。
    pub pending_restore: Option<PendingRestore>,
    /// 顶部轻提示（文案, 过期壁钟时间 ms）。
    pub toast_notice: Option<(String, f64)>,
    /// 宿主 TTS 下发的逐词/逐片对齐时间戳（按 `beat_id` 索引，用于多语言短字幕精确翻屏）。
    pub caption_marks: HashMap<String, Vec<TimedCaptionMark>>,
    /// 有状态物理模拟世界（Phase 3 统一 `ScenePlanRuntime` 存储）。
    pub sims: crate::sim_engine::SimWorld,
    /// 供未改动 `reader_view.rs:1256` / `reader.rs:45` 60Hz 动画调度查询活跃仿真场景的轻量索引（1:1 映射 `scene_plans`）。
    pub system_states: HashMap<String, ActivePlanSceneStub>,
    /// Phase 3 统一场景推进计划（按 `scene_id` 索引，单时钟驱动 5 类载体与全部规则）。
    pub scene_plans: HashMap<String, tutorlang::CompiledScenePlan>,
    /// Phase 3 测量历史点列缓存（按 `scene_id -> measure_id` 隔离，杜绝多场景同名探针串台）。
    pub plan_measure_histories: HashMap<String, HashMap<String, Vec<[f64; 2]>>>,
    /// Phase 3 场景级只读遥测快照（按 `scene_id` 隔离，杜绝多场景同名状态串台）。
    pub scene_telemetries: HashMap<String, tutorlang::SceneTelemetry>,
    /// M1 聚合遥测镜像（兼容单场景自省与测试读数；视图渲染统一读取 `telemetry_for_scene`）。
    pub telemetry: tutorlang::SceneTelemetry,
}

#[derive(Clone, Debug)]
pub struct ActivePlanSceneSpec {
    pub scene_id: String,
}

#[derive(Clone, Debug)]
pub struct ActivePlanSceneStub {
    pub spec: ActivePlanSceneSpec,
}

fn build_active_plan_stubs(
    plans: &HashMap<String, tutorlang::CompiledScenePlan>,
) -> HashMap<String, ActivePlanSceneStub> {
    plans
        .keys()
        .map(|sid| {
            (
                sid.clone(),
                ActivePlanSceneStub {
                    spec: ActivePlanSceneSpec {
                        scene_id: sid.clone(),
                    },
                },
            )
        })
        .collect()
}

/// 门禁达成后停顿时长（随倍速平滑缩放：1x = 1200ms, 2x = 600ms）。
pub fn gate_auto_resume_delay_ms(rate: f64) -> f64 {
    (1200.0 / rate.max(0.25)).clamp(500.0, 1200.0)
}

/// 探索态画板平滑还原时长（随倍速缩放：1x = 450ms, 2x = 225ms）。
pub fn restore_transition_ms(rate: f64) -> f64 {
    (450.0 / rate.max(0.25)).clamp(200.0, 450.0)
}

/// 自动滚动缓动时长（随倍速缩短，防高频镜头拉扯）。
pub fn scroll_duration_ms(rate: f64) -> f64 {
    (320.0 / rate.max(0.25)).clamp(140.0, 320.0)
}

fn eval_timeline_view_state(
    view: &D2ViewState,
    frame: &TimelineEvaluation,
    view_id: &str,
) -> (ModelState, Option<(ModelState, f64)>) {
    let mut cur_state = view.program.initial_state.clone();
    let mut active_lerp: Option<(ModelState, f64)> = None;
    if let Some(transitions) = frame.d2_transitions.get(view_id) {
        for (patch, progress) in transitions {
            if *progress >= 1.0 - 1e-4 {
                for (k, v) in patch {
                    cur_state.insert(k.clone(), v.clone());
                }
                active_lerp = None;
            } else if *progress > 1e-4 {
                let mut next_state = cur_state.clone();
                for (k, v) in patch {
                    next_state.insert(k.clone(), v.clone());
                }
                active_lerp = Some((next_state, *progress));
            }
        }
    }
    (cur_state, active_lerp)
}

fn build_d2_views(session: &TutorLangSession) -> HashMap<String, D2ViewState> {
    let mut map = HashMap::new();
    for (id, prog) in session.d2_views() {
        if let Ok(tree) = prog.eval_tree(&prog.initial_state) {
            map.insert(
                id.clone(),
                D2ViewState {
                    state: prog.initial_state.clone(),
                    program: prog.clone(),
                    tree,
                    transition: None,
                    orbit_angles: prog.default_camera.unwrap_or([-0.62, 0.42]),
                    driver_elapsed_ms: HashMap::new(),
                    last_driver_wall_ms: None,
                },
            );
        }
    }
    map
}

impl PlayerState {
    pub fn from_source(source: &str) -> Self {
        let mut session = TutorLangSession::new();
        let eval_res = session.eval_all(source);
        let d2_views = build_d2_views(&session);
        let scene_plans = session.scene_plans().clone();
        let system_states = build_active_plan_stubs(&scene_plans);
        let mut world = TutorDoc::default();
        world.ingest_ir_commands(&eval_res.commands);
        let mut timeline = TutorTimelineRuntime::default();
        timeline.ingest_ir_commands(&eval_res.commands);
        timeline.finish_stream();
        let beats = timeline.beats().to_vec();
        let expand_all = beats.is_empty();
        let mut state = Self {
            world,
            d2_views,
            view_cameras: HashMap::new(),
            view_loupes: HashMap::new(),
            scene_time: HashMap::new(),
            open_instruments: HashSet::new(),
            timeline,
            diagnostics: eval_res.diagnostics,
            beats,
            drag: None,
            interaction_epoch: 0,
            active_drag_epoch: None,
            body_drag: None,
            playback_mode: PlaybackMode::PausedByUser,
            scroll_mode: ScrollFollowMode::Following,
            study_mode: StudyMode::SelfStudy,
            expand_all,
            high_water_mark_ms: 0.0,
            passed_gates: HashSet::new(),
            explored_boards: HashMap::new(),
            pending_restore: None,
            toast_notice: None,
            caption_marks: HashMap::new(),
            sims: crate::sim_engine::SimWorld::default(),
            system_states,
            scene_plans,
            plan_measure_histories: HashMap::new(),
            scene_telemetries: HashMap::new(),
            telemetry: tutorlang::SceneTelemetry::default(),
        };
        state.sync_world_to_time(0.0);
        for (vid, v) in &state.d2_views {
            state.sims.sync_view(vid, &v.tree);
        }
        state.publish_initial_telemetry();
        state
    }

    pub fn reload_source(&mut self, source: &str) {
        let mut session = TutorLangSession::new();
        let eval_res = session.eval_all(source);
        self.d2_views = build_d2_views(&session);
        self.scene_plans = session.scene_plans().clone();
        self.system_states = build_active_plan_stubs(&self.scene_plans);
        self.plan_measure_histories.clear();
        self.scene_telemetries.clear();
        self.telemetry = tutorlang::SceneTelemetry::default();
        self.view_cameras.clear();
        self.view_loupes.clear();
        self.scene_time.clear();
        self.open_instruments.clear();
        self.world.reset();
        self.world.ingest_ir_commands(&eval_res.commands);
        self.timeline.reset();
        self.timeline.ingest_ir_commands(&eval_res.commands);
        self.timeline.finish_stream();
        self.diagnostics = eval_res.diagnostics;
        self.beats = self.timeline.beats().to_vec();
        self.drag = None;
        self.body_drag = None;
        self.playback_mode = PlaybackMode::PausedByUser;
        self.scroll_mode = ScrollFollowMode::Following;
        self.expand_all = self.beats.is_empty();
        self.high_water_mark_ms = 0.0;
        self.passed_gates.clear();
        self.explored_boards.clear();
        self.pending_restore = None;
        self.toast_notice = None;
        self.caption_marks.clear();
        self.sims = crate::sim_engine::SimWorld::default();
        self.sync_world_to_time(0.0);
        for (vid, v) in &self.d2_views {
            self.sims.sync_view(vid, &v.tree);
        }
        self.publish_initial_telemetry();
    }

    pub(crate) fn all_scene_states(&self) -> HashMap<String, ModelState> {
        let mut map: HashMap<String, ModelState> = HashMap::new();
        for view in self.d2_views.values() {
            let entry = map.entry(view.program.scene_id.clone()).or_default();
            for (k, v) in &view.state {
                entry.insert(k.clone(), v.clone());
            }
        }
        for sp in self.scene_plans.values() {
            map.entry(sp.spec.scene_id.clone()).or_default();
        }
        map
    }

    pub fn telemetry_for_scene(&self, scene_id: &str) -> &tutorlang::SceneTelemetry {
        self.scene_telemetries
            .get(scene_id)
            .unwrap_or(&self.telemetry)
    }

    pub fn telemetry_for_view(&self, view_id: &str) -> &tutorlang::SceneTelemetry {
        let sid = self.scene_id_for_view(view_id);
        self.telemetry_for_scene(&sid)
    }

    /// 将拖拽试算态中的 `"state.ch"` 标量覆写叠加到只读遥测快照上，使 Dragology 预览与数值雅可比实时可见拖拽位移。
    pub fn overlay_drag_state_on_telemetry(
        base: &tutorlang::SceneTelemetry,
        state: &ModelState,
    ) -> tutorlang::SceneTelemetry {
        let mut out = base.clone();
        for (k, v) in state {
            if let Some(fval) = v.as_f64()
                && fval.is_finite()
                && let Some((st_id, ch)) = k.split_once('.')
            {
                out.scalars
                    .entry(st_id.to_owned())
                    .or_default()
                    .insert(ch.to_owned(), fval);
            }
        }
        out
    }

    /// 拖拽起手时把实时仿真标量同步到试算初始状态，避免拖拽从旧初值跳变。
    pub fn seed_drag_state_from_telemetry(
        &self,
        view_id: &str,
        base: &ModelState,
        keys: &HashSet<String>,
    ) -> ModelState {
        let mut out = base.clone();
        let tel = self.telemetry_for_view(view_id);
        for k in keys {
            if let Some((st_id, ch)) = k.split_once('.')
                && let Some(&fval) = tel.scalars.get(st_id).and_then(|m| m.get(ch))
                && let Some(num) = serde_json::Number::from_f64(fval)
            {
                out.insert(k.clone(), serde_json::Value::Number(num));
            }
        }
        out
    }

    /// 将指针拖拽修改的 `"state.ch"` 标量写回所属场景的 `ScenePlanRuntime` 与遥测快照，并同步重求值同场景依赖遥测的兄弟视图。
    pub fn apply_drag_scalar_writebacks(
        &mut self,
        view_id: &str,
        state: &ModelState,
        keys: &HashSet<String>,
    ) -> Vec<String> {
        let sid = self.scene_id_for_view(view_id);
        let mut wrote_any = false;
        for k in keys {
            if let Some((st_id, ch)) = k.split_once('.')
                && let Some(fval) = state.get(k).and_then(|v| v.as_f64())
                && fval.is_finite()
                && self.sims.set_plan_scalar_value(&sid, st_id, ch, fval)
            {
                self.scene_telemetries
                    .entry(sid.clone())
                    .or_default()
                    .scalars
                    .entry(st_id.to_owned())
                    .or_default()
                    .insert(ch.to_owned(), fval);
                self.telemetry
                    .scalars
                    .entry(st_id.to_owned())
                    .or_default()
                    .insert(ch.to_owned(), fval);
                wrote_any = true;
            }
        }
        if !wrote_any {
            return Vec::new();
        }
        let mut updated_siblings = Vec::new();
        let tel = self.telemetry_for_scene(&sid).clone();
        for (vid, view) in &mut self.d2_views {
            if vid == view_id || view.program.scene_id != sid || !view.program.uses_telemetry {
                continue;
            }
            if let Ok(tree) = view.program.eval_tree_with_telemetry(&view.state, &tel) {
                view.tree = tree;
                view.transition = None;
                updated_siblings.push(vid.clone());
            }
        }
        updated_siblings
    }

    fn view_scene_mapping(&self) -> HashMap<String, String> {
        self.d2_views
            .iter()
            .map(|(vid, v)| (vid.clone(), v.program.scene_id.clone()))
            .collect()
    }

    fn sync_scene_plans(&mut self) {
        let view_scenes = self.view_scene_mapping();
        self.sims.sync_view_scenes(&view_scenes);
        if self.scene_plans.is_empty() {
            self.sims.plan_runtimes.clear();
            return;
        }
        let states = self.all_scene_states();
        self.sims.sync_scene_plans(&self.scene_plans, &states);
    }

    #[allow(dead_code)]
    #[cfg(test)]
    pub(crate) fn scene_merged_state_pub(&self, scene_id: &str) -> ModelState {
        self.scene_merged_state(scene_id)
    }

    /// 仿真 `t=0` 初始化时同步填入合法初值遥测并重求值依赖遥测的视口，杜绝首帧空折线或 NaN。
    pub fn publish_initial_telemetry(&mut self) {
        self.sync_scene_plans();
        if self.scene_plans.is_empty() {
            return;
        }
        let mut dirty = Vec::new();
        self.collect_and_apply_telemetry(None, &mut dirty);
    }

    #[allow(dead_code)]
    #[cfg(test)]
    fn scene_merged_state(&self, scene_id: &str) -> ModelState {
        let mut merged = ModelState::new();
        for view in self.d2_views.values() {
            if view.program.scene_id == scene_id {
                for (k, v) in &view.state {
                    merged.insert(k.clone(), v.clone());
                }
            }
        }
        merged
    }

    fn collect_and_apply_telemetry(
        &mut self,
        active_scenes: Option<&HashSet<String>>,
        dirty: &mut Vec<String>,
    ) {
        if self.scene_plans.is_empty() {
            return;
        }
        let mut changed_scenes: HashSet<String> = HashSet::new();
        let force_hydrate = active_scenes.is_none();

        let mut live_obstacles: HashMap<String, tutorlang::SimObstacleSpec> = HashMap::new();
        for plan in self.scene_plans.values() {
            for m in &plan.spec.measures {
                if let Some(ref nid) = m.on_node_id
                    && !live_obstacles.contains_key(nid)
                {
                    for view in self.d2_views.values() {
                        if view.program.scene_id == plan.spec.scene_id
                            && let Some(obs) = view.tree.resolve_world_obstacle(nid)
                        {
                            live_obstacles.insert(nid.clone(), obs);
                            break;
                        }
                    }
                }
            }
        }

        for (sid, rt) in &self.sims.plan_runtimes {
            if active_scenes.is_some_and(|set| !set.contains(sid)) {
                continue;
            }
            let hist_map = self.plan_measure_histories.entry(sid.clone()).or_default();
            let scene_tel = self.scene_telemetries.entry(sid.clone()).or_default();
            rt.write_telemetry(scene_tel, hist_map, &live_obstacles);
            // 同步写入聚合镜像供单场景自省与既有测试读取
            for (k, v) in &scene_tel.probes {
                self.telemetry.probes.insert(k.clone(), v.clone());
            }
            for (k, v) in &scene_tel.bodies {
                self.telemetry.bodies.insert(k.clone(), v.clone());
            }
            for (k, v) in &scene_tel.scalars {
                self.telemetry.scalars.insert(k.clone(), v.clone());
            }
            changed_scenes.insert(sid.clone());
        }

        if !force_hydrate && changed_scenes.is_empty() {
            return;
        }
        for (vid, view) in &mut self.d2_views {
            if !view.program.uses_telemetry || view.transition.is_some() {
                continue;
            }
            if !force_hydrate && !changed_scenes.contains(&view.program.scene_id) {
                continue;
            }
            let tel = self
                .scene_telemetries
                .get(&view.program.scene_id)
                .unwrap_or(&self.telemetry);
            if let Ok(next_tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                view.tree = next_tree;
                if !dirty.contains(vid) {
                    dirty.push(vid.clone());
                }
            }
        }
    }

    /// 进入画板探索暂停态：记录基线演示状态并保护该画板不被后续时间轴时钟覆写。
    pub fn enter_explore(&mut self, board_id: &str, current_time_ms: f64) {
        let origin_time_ms = match &self.playback_mode {
            PlaybackMode::PausedForExplore { origin_time_ms, .. } => *origin_time_ms,
            _ => current_time_ms,
        };
        let frame = self.timeline.evaluate_at(current_time_ms);
        let baseline = self
            .d2_views
            .get(board_id)
            .map(|v| eval_timeline_view_state(v, &frame, board_id).0)
            .unwrap_or_default();
        self.explored_boards
            .entry(board_id.to_owned())
            .and_modify(|g| g.keep_params = false)
            .or_insert(ExploreBoardGuard {
                keep_params: false,
                baseline_timeline_state: baseline,
            });
        self.pending_restore = None;
        self.playback_mode = PlaybackMode::PausedForExplore {
            board_id: board_id.to_owned(),
            origin_time_ms,
            modified: true,
        };
    }

    /// 将指定画板平滑还原到 `time_ms` 对应的演示态（含 D2 参数缓动与统一相机 240ms 平滑复位）。
    pub fn restore_board_to_timeline(
        &mut self,
        board_id: &str,
        time_ms: f64,
        now_wall_ms: f64,
        duration_ms: f64,
    ) -> bool {
        self.explored_boards.remove(board_id);
        let mut restored_any = false;
        if let Some(cam) = self.view_cameras.get_mut(board_id)
            && cam.is_modified()
        {
            cam.start_reset(now_wall_ms, duration_ms.min(240.0));
            restored_any = true;
        }
        let frame = self.timeline.evaluate_at(time_ms);
        let Some(view) = self.d2_views.get_mut(board_id) else {
            return restored_any;
        };
        let (cur_state, active_lerp) = eval_timeline_view_state(view, &frame, board_id);
        let target_state = active_lerp.map(|(ns, _)| ns).unwrap_or(cur_state);
        let tel = self
            .scene_telemetries
            .get(&view.program.scene_id)
            .unwrap_or(&self.telemetry);
        let Ok(target_tree) = view.program.eval_tree_with_telemetry(&target_state, tel) else {
            return false;
        };
        let from_tree = view.tree.clone();
        view.state = target_state;
        if duration_ms > 1.0 {
            view.transition = Some(D2SpringTransition {
                from_tree,
                to_tree: target_tree,
                start_wall_ms: now_wall_ms,
                duration_ms,
            });
        } else {
            view.transition = None;
            view.tree = target_tree;
        }
        let reset_scene_id = self
            .d2_views
            .get(board_id)
            .map(|v| v.program.scene_id.clone());
        self.sims.reset_view(board_id);
        if let Some(v) = self.d2_views.get(board_id) {
            self.sims.sync_view(board_id, &v.tree);
        }
        if let Some(sid) = reset_scene_id {
            if !sid.is_empty() {
                let sibling_vids: Vec<String> = self
                    .d2_views
                    .iter()
                    .filter(|(vid, v)| vid.as_str() != board_id && v.program.scene_id == sid)
                    .map(|(vid, _)| vid.clone())
                    .collect();
                for svid in sibling_vids {
                    self.sims.reset_view(&svid);
                    if let Some(v) = self.d2_views.get(&svid) {
                        self.sims.sync_view(&svid, &v.tree);
                    }
                }
            }
            self.sims.reset_plan_scene(&sid);
            self.plan_measure_histories.remove(&sid);
            self.scene_telemetries.remove(&sid);
            if let Some(plan) = self.scene_plans.get(&sid) {
                for m in &plan.spec.measures {
                    self.telemetry.probes.remove(&m.measure_id);
                }
            }
            let mut single = HashSet::new();
            single.insert(sid);
            let mut _dirty = Vec::new();
            self.collect_and_apply_telemetry(Some(&single), &mut _dirty);
        }
        true
    }

    /// 保持当前探索参数继续听：退出探索暂停，但保留画板当前状态直至后续时间轴写入显式新关键帧。
    pub fn keep_explored_params_and_resume(&mut self, board_id: &str, time_ms: f64) {
        let frame = self.timeline.evaluate_at(time_ms);
        let baseline = self
            .d2_views
            .get(board_id)
            .map(|v| eval_timeline_view_state(v, &frame, board_id).0)
            .unwrap_or_default();
        self.explored_boards.insert(
            board_id.to_owned(),
            ExploreBoardGuard {
                keep_params: true,
                baseline_timeline_state: baseline,
            },
        );
        self.pending_restore = None;
        self.playback_mode = PlaybackMode::Playing;
    }

    /// 用户主动拖动进度条或点击块跳转：更新高水位、允许越过未解锁门禁并静默同步已修改画板。
    pub fn scrub_to_time(&mut self, next_ms: f64, now_wall_ms: f64) -> f64 {
        let total = self.timeline.total_duration_ms().max(1000.0);
        let clamped = next_ms.clamp(0.0, total);
        self.high_water_mark_ms = self.high_water_mark_ms.max(clamped);

        // 主动拖过未解锁门禁时允许直接越过，并将门禁画板置为终点演示态
        let gates_to_bypass: Vec<(u32, String, ModelState)> = self
            .beats
            .iter()
            .filter_map(|b| {
                let g = b.gate_after.as_ref()?;
                let gate_time = b.start_ms + b.total_duration_ms;
                if gate_time <= clamped + 1.0 && !g.unlocked {
                    Some((g.seq, g.card_id.clone(), g.expected_state.clone()))
                } else {
                    None
                }
            })
            .collect();
        for (seq, card_id, expected) in gates_to_bypass {
            self.timeline.unlock_gate(seq);
            if !expected.is_empty()
                && let Some(view) = self.d2_views.get_mut(&card_id)
            {
                let mut next_st = view.state.clone();
                for (k, v) in expected {
                    next_st.insert(k, v);
                }
                let tel = self
                    .scene_telemetries
                    .get(&view.program.scene_id)
                    .unwrap_or(&self.telemetry);
                if let Ok(tree) = view.program.eval_tree_with_telemetry(&next_st, tel) {
                    view.state = next_st;
                    view.tree = tree;
                    view.transition = None;
                }
            }
        }

        let had_modified = !self.explored_boards.is_empty();
        self.explored_boards.clear();
        self.pending_restore = None;
        if matches!(
            self.playback_mode,
            PlaybackMode::PausedForExplore { .. } | PlaybackMode::WaitingAtGate { .. }
        ) {
            self.playback_mode = PlaybackMode::PausedByUser;
        }
        // Scrub 时间轴大跨度跳转时清空有状态仿真与遥测缓存，确保场景从目标时刻干净重演化
        self.sims.reset_all();
        self.plan_measure_histories.clear();
        self.scene_telemetries.clear();
        self.telemetry.probes.clear();
        self.telemetry.bodies.clear();
        self.telemetry.scalars.clear();
        self.sync_world_to_time(clamped);
        for (vid, view) in &self.d2_views {
            self.sims.sync_view(vid, &view.tree);
        }
        self.publish_initial_telemetry();
        if had_modified {
            self.set_toast("已同步至当前进度状态", now_wall_ms, 1500.0);
        }
        clamped
    }

    pub fn set_toast(&mut self, msg: impl Into<String>, now_wall_ms: f64, duration_ms: f64) {
        self.toast_notice = Some((msg.into(), now_wall_ms + duration_ms));
    }

    pub fn active_toast(&self, now_wall_ms: f64) -> Option<&str> {
        self.toast_notice
            .as_ref()
            .filter(|(_, exp)| now_wall_ms < *exp)
            .map(|(s, _)| s.as_str())
    }

    pub fn view_camera(&self, board_id: &str) -> ViewCameraState {
        self.view_cameras.get(board_id).cloned().unwrap_or_default()
    }

    pub fn view_camera_mut(&mut self, board_id: &str) -> &mut ViewCameraState {
        self.view_cameras.entry(board_id.to_owned()).or_default()
    }

    pub fn is_board_explored(&self, board_id: &str) -> bool {
        self.explored_boards.contains_key(board_id)
            || self
                .view_cameras
                .get(board_id)
                .is_some_and(ViewCameraState::is_modified)
    }

    pub fn has_sims_for_view(&self, board_id: &str) -> bool {
        self.sims.has_view(board_id)
    }

    pub fn scene_id_for_view(&self, view_id: &str) -> String {
        self.d2_views
            .get(view_id)
            .map(|v| {
                if v.program.scene_id.is_empty() {
                    view_id.to_owned()
                } else {
                    v.program.scene_id.clone()
                }
            })
            .unwrap_or_else(|| view_id.to_owned())
    }

    /// 返回与 `view_id` 同属一个 `scene_id` 的全部视口 ID（保证多列视口时间控制严格同步）。
    pub fn scene_views(&self, view_id: &str) -> Vec<String> {
        let sid = self.scene_id_for_view(view_id);
        let mut out: Vec<String> = self
            .d2_views
            .iter()
            .filter(|(vid, v)| {
                let v_sid = if v.program.scene_id.is_empty() {
                    vid.as_str()
                } else {
                    v.program.scene_id.as_str()
                };
                v_sid == sid
            })
            .map(|(vid, _)| vid.clone())
            .collect();
        if out.is_empty() {
            out.push(view_id.to_owned());
        }
        out
    }

    /// 判断 `view_id` 所属场景是否包含任意时间演化内容（`sim_*`、ODE 或 `play=True` 状态驱动器）。
    pub fn scene_has_sims(&self, view_id: &str) -> bool {
        let sid = self.scene_id_for_view(view_id);
        if self.scene_plans.contains_key(&sid) {
            return true;
        }
        for vid in self.scene_views(view_id) {
            if self.sims.has_view(&vid) {
                return true;
            }
            if let Some(v) = self.d2_views.get(&vid)
                && (crate::sim_engine::tree_has_sims(&v.tree)
                    || v.program.state_drivers.iter().any(|d| d.playing))
            {
                return true;
            }
        }
        false
    }

    /// 读取 `view_id` 所属场景的时间观察态 `(paused, speed)`。
    pub fn scene_time_state(&self, view_id: &str) -> (bool, f64) {
        let sid = self.scene_id_for_view(view_id);
        self.scene_time
            .get(&sid)
            .map(|c| (c.paused, c.speed))
            .unwrap_or((false, 1.0))
    }

    pub fn toggle_scene_pause(&mut self, view_id: &str) -> (bool, Vec<String>) {
        let sid = self.scene_id_for_view(view_id);
        let entry = self.scene_time.entry(sid.clone()).or_default();
        entry.paused = !entry.paused;
        let paused = entry.paused;
        let views = self.scene_views(view_id);
        if paused {
            for v in &views {
                self.sims.pause_view(v);
                if let Some(dv) = self.d2_views.get_mut(v) {
                    dv.last_driver_wall_ms = None;
                }
            }
        }
        (paused, views)
    }

    pub fn set_scene_paused(&mut self, view_id: &str, paused: bool) -> Vec<String> {
        let sid = self.scene_id_for_view(view_id);
        let entry = self.scene_time.entry(sid.clone()).or_default();
        entry.paused = paused;
        let views = self.scene_views(view_id);
        if paused {
            for v in &views {
                self.sims.pause_view(v);
                if let Some(dv) = self.d2_views.get_mut(v) {
                    dv.last_driver_wall_ms = None;
                }
            }
        }
        views
    }

    pub fn set_scene_speed(&mut self, view_id: &str, speed: f64) -> (f64, Vec<String>) {
        let sid = self.scene_id_for_view(view_id);
        let clamped = speed.clamp(0.1, 4.0);
        let entry = self.scene_time.entry(sid).or_default();
        entry.speed = clamped;
        (clamped, self.scene_views(view_id))
    }

    pub fn cycle_scene_speed(&mut self, view_id: &str, delta: i32) -> (f64, Vec<String>) {
        let (_, cur) = self.scene_time_state(view_id);
        let idx = SIM_SPEED_STEPS
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| ((*a) - cur).abs().total_cmp(&((*b) - cur).abs()))
            .map(|(i, _)| i as i32)
            .unwrap_or(2);
        let next_idx = (idx + delta).clamp(0, (SIM_SPEED_STEPS.len() as i32) - 1) as usize;
        self.set_scene_speed(view_id, SIM_SPEED_STEPS[next_idx])
    }

    /// 单点倍速循环（零学习成本：1× → 0.5× → 0.25× → 2× → 4× → 1×）。
    pub fn cycle_scene_speed_loop(&mut self, view_id: &str) -> (f64, Vec<String>) {
        const ORDER: [f64; 5] = [1.0, 0.5, 0.25, 2.0, 4.0];
        let (_, cur) = self.scene_time_state(view_id);
        let idx = ORDER
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| ((*a) - cur).abs().total_cmp(&((*b) - cur).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let next = ORDER[(idx + 1) % ORDER.len()];
        self.set_scene_speed(view_id, next)
    }

    /// 暂停所属场景并精确推进 1 个物理时间步（含 2D/3D 流体、波动、粒子、ODE 与状态驱动器）。
    pub fn step_scene_once(
        &mut self,
        view_id: &str,
        view_sizes_pt: Option<&HashMap<String, (f64, f64)>>,
        pixel_ratio: f64,
        is_light: bool,
    ) -> Vec<String> {
        let sid = self.scene_id_for_view(view_id);
        let views = self.set_scene_paused(view_id, true);
        let (_, speed) = self.scene_time_state(view_id);
        let dt_ms = (20.0 * speed).clamp(4.0, 48.0);
        let now_wall_ms = nsh_core::time::unix_ms();
        let mut dirty = views.clone();

        // 1. 步进声明式 state_drivers（如时间参数动画）
        let mut driver_updated: Vec<String> = Vec::new();
        for vid in &views {
            if let Some(view) = self.d2_views.get_mut(vid)
                && !view.program.state_drivers.is_empty()
                && view.transition.is_none()
            {
                let mut changed = false;
                for driver in &view.program.state_drivers {
                    if !driver.playing {
                        continue;
                    }
                    let elapsed = view
                        .driver_elapsed_ms
                        .entry(driver.key.clone())
                        .or_insert(0.0);
                    *elapsed += dt_ms;
                    let init_val = view
                        .program
                        .initial_state
                        .get(&driver.key)
                        .and_then(|v| v.as_f64())
                        .unwrap_or(driver.min);
                    let val = driver.value_at(init_val, *elapsed);
                    if let Some(num) = serde_json::Number::from_f64(val) {
                        view.state
                            .insert(driver.key.clone(), serde_json::Value::Number(num));
                        changed = true;
                    }
                }
                if changed {
                    let tel = self
                        .scene_telemetries
                        .get(&view.program.scene_id)
                        .unwrap_or(&self.telemetry);
                    if let Ok(next_tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                        view.tree = next_tree;
                    }
                    driver_updated.push(vid.clone());
                }
            }
        }
        for vid in driver_updated {
            for sib in self.propagate_scene_state(&vid) {
                if !dirty.contains(&sib) {
                    dirty.push(sib);
                }
            }
        }

        // 2. 步进 Phase 3 统一场景推进计划
        let view_scenes = self.view_scene_mapping();
        self.sims.sync_view_scenes(&view_scenes);
        let scene_states = self.all_scene_states();
        let mut single = HashSet::new();
        single.insert(sid.clone());
        let mut speeds = HashMap::new();
        speeds.insert(sid.clone(), 1.0);
        if !self.scene_plans.is_empty() {
            self.sims.sync_scene_plans(&self.scene_plans, &scene_states);
            self.sims
                .step_plan_scenes_once(Some(&single), &scene_states, &speeds);
        }
        for vid in &views {
            let Some(view) = self.d2_views.get(vid) else {
                continue;
            };
            if !crate::sim_engine::tree_has_sims(&view.tree) {
                continue;
            }
            let gpu_vp = view_sizes_pt.and_then(|sizes| {
                if view.program.view_bounds.is_3d
                    || crate::scene_3d::mesh_builder::scene_tree_has_3d(&view.tree)
                {
                    return None;
                }
                let (w_pt, h_pt) = sizes.get(vid).copied().unwrap_or((560.0, 320.0));
                if w_pt <= 10.0 || h_pt <= 10.0 {
                    return None;
                }
                let body = crate::scene_renderer::inline_board_bounds(w_pt, h_pt);
                let cam = self.view_cameras.get(vid).cloned().unwrap_or_default();
                let eff = cam.apply_2d_bounds(crate::scene_renderer::resolve_2d_bounds(
                    &view.tree,
                    view.program.bounds,
                    &view.program.view_bounds,
                ));
                Some((
                    crate::scene_2d::MathViewport::from_body(body, eff),
                    pixel_ratio,
                    is_light,
                ))
            });
            let _ = self
                .sims
                .step_view_fixed_dt(vid, &view.tree, now_wall_ms, gpu_vp, dt_ms);
        }

        // 3. 写回 Phase 3 遥测快照并重求值依赖遥测的视图
        if !self.scene_plans.is_empty() {
            self.collect_and_apply_telemetry(Some(&single), &mut dirty);
        }
        dirty
    }

    /// 仅将所属场景的物理仿真与轨迹重置回 `t = 0`（保留用户当前的 3D 镜头视角、滑块参数与倍速）。
    pub fn reset_scene_sims(&mut self, view_id: &str) -> Vec<String> {
        let sid = self.scene_id_for_view(view_id);
        let views = self.scene_views(view_id);
        for vid in &views {
            crate::scene_renderer::clear_point_trails_for_view(vid);
            self.sims.reset_view(vid);
            if let Some(v) = self.d2_views.get_mut(vid) {
                v.driver_elapsed_ms.clear();
                v.last_driver_wall_ms = None;
            }
        }
        self.sims.reset_plan_scene(&sid);
        self.plan_measure_histories.remove(&sid);
        self.scene_telemetries.remove(&sid);
        if let Some(plan) = self.scene_plans.get(&sid) {
            for m in &plan.spec.measures {
                self.telemetry.probes.remove(&m.measure_id);
            }
        }
        let mut single = HashSet::new();
        single.insert(sid);
        let mut dirty = views.clone();
        self.collect_and_apply_telemetry(Some(&single), &mut dirty);
        for vid in &views {
            if let Some(v) = self.d2_views.get_mut(vid) {
                let tel = self
                    .scene_telemetries
                    .get(&v.program.scene_id)
                    .unwrap_or(&self.telemetry);
                if let Ok(next_tree) = v.program.eval_tree_with_telemetry(&v.state, tel) {
                    v.tree = next_tree;
                }
                self.sims.sync_view(vid, &v.tree);
            }
        }
        views
    }

    /// 外置控件条直接设置某个视口的 D2 状态键，并同步重求值本视口与同 `scene_id` 下共享该键的兄弟视口。
    pub fn set_d2_state_value(
        &mut self,
        view_id: &str,
        key: &str,
        value: serde_json::Value,
    ) -> Vec<String> {
        let mut dirty = Vec::new();
        if let Some(fval) = value.as_f64()
            && let Some((st_id, ch_name)) = key.split_once('.')
        {
            let sid = self.scene_id_for_view(view_id);
            if self.sims.set_plan_scalar_value(&sid, st_id, ch_name, fval) {
                self.scene_telemetries
                    .entry(sid)
                    .or_default()
                    .scalars
                    .entry(st_id.to_owned())
                    .or_default()
                    .insert(ch_name.to_owned(), fval);
                self.telemetry
                    .scalars
                    .entry(st_id.to_owned())
                    .or_default()
                    .insert(ch_name.to_owned(), fval);
            }
        }
        if let Some(view) = self.d2_views.get_mut(view_id) {
            if view.state.get(key) == Some(&value) {
                return dirty;
            }
            view.state.insert(key.to_owned(), value.clone());
            if let Some(fval) = value.as_f64()
                && let Some(drv) = view.program.state_drivers.iter().find(|d| d.key == key)
            {
                let init_val = view
                    .program
                    .initial_state
                    .get(key)
                    .and_then(|v| v.as_f64())
                    .unwrap_or(drv.min);
                view.driver_elapsed_ms
                    .insert(key.to_owned(), drv.elapsed_for_value(init_val, fval));
            }
            let tel = self
                .scene_telemetries
                .get(&view.program.scene_id)
                .unwrap_or(&self.telemetry);
            if let Ok(tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                view.tree = tree;
                view.transition = None;
                dirty.push(view_id.to_owned());
            }
        }
        if !dirty.is_empty() {
            dirty.extend(self.propagate_scene_state(view_id));
        }
        dirty
    }

    /// 跨视图状态联动：当用户拖拽/控件修改了某个状态键时，同步兄弟视图并纳入 `explored_boards` 保护。
    pub fn propagate_scene_state(&mut self, source_view_id: &str) -> Vec<String> {
        self.propagate_scene_state_internal(source_view_id, true)
    }

    /// 内部跨视图状态传播：`mark_explored=false` 供 `play=True` 与 `sim_body` 被动写回使用，避免误标探索态。
    fn propagate_scene_state_internal(
        &mut self,
        source_view_id: &str,
        mark_explored: bool,
    ) -> Vec<String> {
        let Some((scene_id, updated_state, source_shared)) =
            self.d2_views.get(source_view_id).map(|v| {
                (
                    v.program.scene_id.clone(),
                    v.state.clone(),
                    v.program.shared_state_keys.clone(),
                )
            })
        else {
            return Vec::new();
        };
        if scene_id.is_empty() || source_shared.is_empty() {
            return Vec::new();
        }
        let mut updated_siblings = Vec::new();
        for (vid, view) in &mut self.d2_views {
            if vid == source_view_id || view.program.scene_id != scene_id {
                continue;
            }
            let mut changed = false;
            for (k, val) in &updated_state {
                // 仅同步 sc.state(...) 声明的共享键，防止覆盖兄弟视图同名的局部 v.state(...)
                if source_shared.contains(k)
                    && view.program.shared_state_keys.contains(k)
                    && view.state.get(k) != Some(val)
                {
                    view.state.insert(k.clone(), val.clone());
                    if let Some(fval) = val.as_f64()
                        && let Some(drv) = view.program.state_drivers.iter().find(|d| d.key == *k)
                    {
                        let init_val = view
                            .program
                            .initial_state
                            .get(k)
                            .and_then(|v| v.as_f64())
                            .unwrap_or(drv.min);
                        view.driver_elapsed_ms
                            .insert(k.clone(), drv.elapsed_for_value(init_val, fval));
                    }
                    changed = true;
                }
            }
            if changed {
                let tel = self
                    .scene_telemetries
                    .get(&view.program.scene_id)
                    .unwrap_or(&self.telemetry);
                if let Ok(tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                    view.tree = tree;
                    // 清空兄弟视图旧过渡，防止 advance_d2_transitions 刷回旧树
                    view.transition = None;
                    updated_siblings.push(vid.clone());
                }
            }
        }
        if mark_explored {
            // 仅用户主动交互触发的联动将兄弟视图纳入 explored_boards 保护，防止松手后被时间轴覆写回弹
            for sibling_id in &updated_siblings {
                let baseline = self
                    .d2_views
                    .get(sibling_id)
                    .map(|v| v.program.initial_state.clone())
                    .unwrap_or_default();
                self.explored_boards
                    .entry(sibling_id.clone())
                    .or_insert_with(|| ExploreBoardGuard {
                        keep_params: true,
                        baseline_timeline_state: baseline,
                    });
            }
        }
        updated_siblings
    }

    /// 计算当前块在 `time_ms` 处的实时朗读进度 `[0.0, 1.0]`（优先按 TTS `caption_marks` 字符位置插值，离线时回退时间占比）。
    pub fn beat_reading_progress(&self, block_id: &str, time_ms: f64) -> f32 {
        let beat = self
            .beats
            .iter()
            .find(|b| b.beat_id == block_id || format!("say-{}", b.seq) == block_id)
            .or_else(|| {
                self.beats
                    .iter()
                    .find(|b| time_ms >= b.start_ms && time_ms <= b.start_ms + b.speech_duration_ms)
            });
        let Some(beat) = beat else {
            return 0.0;
        };
        let elapsed_ms = (time_ms - beat.start_ms).max(0.0);
        if let Some(marks) = self.caption_marks.get(&beat.beat_id)
            && !marks.is_empty()
        {
            let total_chars = beat.text.chars().count().max(1) as f64;
            let idx = marks
                .partition_point(|m| m.relative_ms <= elapsed_ms)
                .saturating_sub(1);
            let cur = &marks[idx];
            let char_pos = if let Some(next) = marks.get(idx + 1)
                && next.relative_ms > cur.relative_ms
            {
                let frac = ((elapsed_ms - cur.relative_ms) / (next.relative_ms - cur.relative_ms))
                    .clamp(0.0, 1.0);
                cur.text_start as f64
                    + (next.text_start.saturating_sub(cur.text_start)) as f64 * frac
            } else {
                let tail_ms = (beat.speech_duration_ms - cur.relative_ms).max(1.0);
                let frac = ((elapsed_ms - cur.relative_ms) / tail_ms).clamp(0.0, 1.0);
                let end = (cur.text_end as f64).max(total_chars);
                cur.text_start as f64 + (end - cur.text_start as f64) * frac
            };
            return (char_pos / total_chars).clamp(0.0, 1.0) as f32;
        }
        (elapsed_ms / beat.speech_duration_ms.max(1.0)).clamp(0.0, 1.0) as f32
    }

    /// 返回当前时刻应当展示的单行短字幕片断（自动多语言拆句 + 优先使用 TTS 逐词对齐时间戳）。
    pub fn active_caption_for_time(&self, time_ms: f64, frame: &TimelineEvaluation) -> String {
        if frame.active_caption.trim().is_empty() {
            return String::new();
        }
        if let Some(beat) = frame.active_beat_index.and_then(|i| self.beats.get(i)) {
            let elapsed_ms = (time_ms - beat.start_ms).max(0.0);
            let marks = self.caption_marks.get(&beat.beat_id).map(|v| v.as_slice());
            active_caption_slice(
                &frame.active_caption,
                elapsed_ms,
                beat.speech_duration_ms,
                marks,
                DEFAULT_MAX_CAPTION_COLS,
            )
        } else {
            active_caption_slice(
                &frame.active_caption,
                0.0,
                2000.0,
                None,
                DEFAULT_MAX_CAPTION_COLS,
            )
        }
    }

    pub fn sync_world_to_time(&mut self, time_ms: f64) -> TimelineEvaluation {
        self.high_water_mark_ms = self.high_water_mark_ms.max(time_ms);
        let frame = self.timeline.evaluate_at(time_ms);
        let now_wall_ms = nsh_core::time::unix_ms();

        if self.drag.is_none() {
            let blocked_view = frame
                .blocked_by_gate
                .as_ref()
                .filter(|g| g.kind == GateKind::Expect)
                .map(|g| g.card_id.as_str());
            let mut handover_views: Vec<String> = Vec::new();
            for (view_id, view) in &mut self.d2_views {
                if blocked_view == Some(view_id.as_str()) {
                    continue;
                }
                // 若正在运行还原缓动过渡，不直接硬写 view.tree
                if view.transition.is_some() {
                    continue;
                }
                let (cur_state, active_lerp) = eval_timeline_view_state(view, &frame, view_id);

                // 探索保护：PausedForExplore 期间绝不覆写；keep_params 期间仅当时间轴写出新关键帧才平滑接管
                if let Some(guard) = self.explored_boards.get(view_id) {
                    if !guard.keep_params {
                        continue;
                    }
                    let target_for_cmp =
                        active_lerp.as_ref().map(|(ns, _)| ns).unwrap_or(&cur_state);
                    if target_for_cmp == &guard.baseline_timeline_state {
                        continue;
                    }
                    // 遇到显式新关键帧：450ms 平滑接管
                    let tel = self
                        .scene_telemetries
                        .get(&view.program.scene_id)
                        .unwrap_or(&self.telemetry);
                    if let Ok(target_tree) =
                        view.program.eval_tree_with_telemetry(target_for_cmp, tel)
                    {
                        let from_tree = view.tree.clone();
                        view.state = target_for_cmp.clone();
                        view.transition = Some(D2SpringTransition {
                            from_tree,
                            to_tree: target_tree,
                            start_wall_ms: now_wall_ms,
                            duration_ms: 450.0,
                        });
                        handover_views.push(view_id.clone());
                        continue;
                    }
                }

                // 保护 play=True 自动播放键：当时间轴未下发显式新关键帧时，不覆盖实时演化中的状态
                let mut cur_state = cur_state;
                if active_lerp.is_none() {
                    for drv in &view.program.state_drivers {
                        if drv.playing
                            && cur_state.get(&drv.key) == view.program.initial_state.get(&drv.key)
                            && let Some(live_val) = view.state.get(&drv.key)
                        {
                            cur_state.insert(drv.key.clone(), live_val.clone());
                        }
                    }
                }

                let tel = self
                    .scene_telemetries
                    .get(&view.program.scene_id)
                    .unwrap_or(&self.telemetry);
                if let Some((next_state, t)) = active_lerp {
                    if let (Ok(tree_a), Ok(tree_b)) = (
                        view.program.eval_tree_with_telemetry(&cur_state, tel),
                        view.program.eval_tree_with_telemetry(&next_state, tel),
                    ) {
                        view.tree = lerp_scene_tree(&tree_a, &tree_b, t);
                        view.state = if t < 0.5 { cur_state } else { next_state };
                    }
                } else if cur_state != view.state {
                    if let Ok(tree) = view.program.eval_tree_with_telemetry(&cur_state, tel) {
                        view.tree = tree;
                        view.state = cur_state;
                    }
                }
            }
            if !handover_views.is_empty() {
                for vid in handover_views {
                    self.explored_boards.remove(&vid);
                }
                self.set_toast("已切回演示图形", now_wall_ms, 1500.0);
            }
        }
        frame
    }

    /// 推进所有 D2 视图的松手/切分支/还原缓动过渡动画（ease-out cubic），有任一视图仍在过渡则返回 `true`。
    pub fn advance_d2_transitions(&mut self, now_wall_ms: f64) -> bool {
        !self.advance_d2_transitions_dirty(now_wall_ms).is_empty()
    }

    /// 推进所有 D2 过渡、相机惯性与 `play=True` 自动驱动器，并返回本帧实际发生变化的 `view_id` 列表，
    /// 供画板级信号总线按 `view_id` 精准唤醒，不惊动其他画板。
    pub fn advance_d2_transitions_dirty(&mut self, now_wall_ms: f64) -> Vec<String> {
        self.advance_d2_transitions_dirty_with_visible(now_wall_ms, None)
    }

    /// 推进交互式 D2 过渡、相机阻尼与自动播放驱动；传入 `visible_views` 时自动休眠离屏 `play=True` 时钟。
    pub fn advance_d2_transitions_dirty_with_visible(
        &mut self,
        now_wall_ms: f64,
        visible_views: Option<&std::collections::HashSet<String>>,
    ) -> Vec<String> {
        self.advance_sim_gpu_and_d2_dirty_with_visible(now_wall_ms, visible_views, None, 2.0, true)
            .0
    }

    /// 尝试命中 `bodies(mech).on_drag()` 可拖拽刚体，并激活鼠标弹簧拖拽接管。
    pub fn try_begin_body_drag_2d(
        &mut self,
        view_id: &str,
        bounds: [f64; 4],
        w: f64,
        h: f64,
        sx: f64,
        sy: f64,
    ) -> bool {
        let Some(d2_view) = self.d2_views.get(view_id) else {
            return false;
        };
        let scene_id = d2_view.program.scene_id.clone();
        let draggable_states: Vec<String> = d2_view
            .tree
            .nodes
            .iter()
            .filter_map(|n| match &n.geom {
                tutorlang::NodeGeom::BodyProjection {
                    state_id,
                    draggable: true,
                    ..
                } => Some(state_id.clone()),
                _ => None,
            })
            .collect();
        if draggable_states.is_empty() {
            return false;
        }
        let wx = bounds[0] + (sx / w.max(1.0)) * (bounds[1] - bounds[0]);
        let wy = bounds[3] - (sy / h.max(1.0)) * (bounds[3] - bounds[2]);
        if let Some(rt) = self.sims.plan_runtimes.get_mut(&scene_id) {
            for sid in draggable_states.into_iter().rev() {
                if let Some(bs) = rt.bodies.get_mut(&sid)
                    && let Some(bid) = bs.hit_test_2d(wx, wy)
                {
                    bs.begin_drag(&bid, [wx, wy, 0.0]);
                    self.body_drag = Some(ActiveBodyDrag {
                        view_id: view_id.to_owned(),
                        state_id: sid,
                        body_id: bid,
                        bounds,
                        w: w.max(1.0),
                        h: h.max(1.0),
                        start_x: sx,
                        start_y: sy,
                        camera_3d: None,
                    });
                    return true;
                }
            }
        }
        false
    }

    /// 3D 视口下命中 `bodies(mech).on_drag()` 可拖拽刚体，并激活 3D 相机切平面弹簧拖拽。
    pub fn try_begin_body_drag_3d(
        &mut self,
        _view_id: &str,
        _camera: tutorlang::SpatialProjection,
        _w: f64,
        _h: f64,
        _sx: f64,
        _sy: f64,
    ) -> bool {
        false
    }

    /// 更新活跃刚体鼠标弹簧拖拽的目标世界坐标（统一支持 2D 视口与 3D 相机屏幕切平面）。
    pub fn update_body_drag_2d(&mut self, dx: f64, dy: f64) -> bool {
        let Some(drag) = self.body_drag.as_ref() else {
            return false;
        };
        let sx = drag.start_x + dx;
        let sy = drag.start_y + dy;
        let wx = drag.bounds[0] + (sx / drag.w) * (drag.bounds[1] - drag.bounds[0]);
        let wy = drag.bounds[3] - (sy / drag.h) * (drag.bounds[3] - drag.bounds[2]);
        let scene_id = self.scene_id_for_view(&drag.view_id);
        let state_id = drag.state_id.clone();
        if let Some(rt) = self.sims.plan_runtimes.get_mut(&scene_id)
            && let Some(bs) = rt.bodies.get_mut(&state_id)
        {
            bs.update_drag([wx, wy, 0.0]);
        }
        true
    }

    /// 结束刚体鼠标弹簧拖拽并归还纯动力学演化。
    pub fn end_body_drag_2d(&mut self) -> bool {
        let Some(drag) = self.body_drag.take() else {
            return false;
        };
        let scene_id = self.scene_id_for_view(&drag.view_id);
        if let Some(rt) = self.sims.plan_runtimes.get_mut(&scene_id)
            && let Some(bs) = rt.bodies.get_mut(&drag.state_id)
        {
            bs.end_drag();
        }
        true
    }

    /// 幂等取消进行中的画板交互（拖拽、刚体拖拽、3D 惯性），禁止触发落点写回、惯性或门禁解锁。
    pub fn cancel_active_interaction(&mut self) -> bool {
        self.interaction_epoch = self.interaction_epoch.wrapping_add(1);
        self.active_drag_epoch = None;
        let mut changed = false;
        if self.drag.take().is_some() {
            changed = true;
        }
        if self.end_body_drag_2d() {
            changed = true;
        }
        for cam in self.view_cameras.values_mut() {
            if cam.orbit_vel[0].abs() > 1e-9 || cam.orbit_vel[1].abs() > 1e-9 {
                cam.orbit_vel = [0.0, 0.0];
                changed = true;
            }
        }
        changed
    }

    /// 推进交互式 D2 过渡、相机阻尼、`play=True` 与双通道物理仿真（GPU IOSurface 与 CoreGraphics 脏列表分离）。
    pub fn advance_sim_gpu_and_d2_dirty_with_visible(
        &mut self,
        now_wall_ms: f64,
        visible_views: Option<&std::collections::HashSet<String>>,
        view_sizes_pt: Option<&HashMap<String, (f64, f64)>>,
        pixel_ratio: f64,
        is_light: bool,
    ) -> (Vec<String>, Vec<String>) {
        let mut dirty: Vec<String> = Vec::new();
        let mut gpu_dirty: Vec<String> = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(mgpu) = crate::sim_matter::matter_gpu_if_initialized() {
            mgpu.poll_async_readbacks();
        }
        for (vid, view) in &mut self.d2_views {
            let Some(tr) = view.transition.as_ref() else {
                continue;
            };
            let u = ((now_wall_ms - tr.start_wall_ms) / tr.duration_ms.max(1.0)).clamp(0.0, 1.0);
            if u >= 1.0 - 1e-4 {
                view.tree = tr.to_tree.clone();
                view.transition = None;
                dirty.push(vid.clone());
            } else {
                let eased = 1.0 - (1.0 - u).powi(3);
                view.tree = lerp_scene_tree(&tr.from_tree, &tr.to_tree, eased);
                dirty.push(vid.clone());
            }
        }
        for (vid, cam) in &mut self.view_cameras {
            if cam.advance(now_wall_ms) && !dirty.contains(vid) {
                dirty.push(vid.clone());
            }
        }
        for (vid, loupe) in &mut self.view_loupes {
            if loupe.active && loupe.advance(now_wall_ms) && !dirty.contains(vid) {
                dirty.push(vid.clone());
            }
        }
        // 推进声明式自动播放状态（`v.state(..., play=True)`），拖拽同名键（含同场景共享键）时暂停该键、拖拽其他键时并行推进
        let active_drag = self.drag.as_ref().map(|d| {
            let scene_id = self
                .d2_views
                .get(&d.hit.card_id)
                .map(|v| v.program.scene_id.clone())
                .unwrap_or_default();
            (d.hit.card_id.clone(), scene_id, d.dragged_keys.clone())
        });
        let mut updated_views: Vec<String> = Vec::new();
        for (vid, view) in &mut self.d2_views {
            if view.program.state_drivers.is_empty() || view.transition.is_some() {
                continue;
            }
            // 场景级时间观察暂停（子弹时间）：仅冻结演化，不冻结 3D 相机与显微镜
            let sid = if view.program.scene_id.is_empty() {
                vid.as_str()
            } else {
                view.program.scene_id.as_str()
            };
            let (scene_paused, scene_speed) = self
                .scene_time
                .get(sid)
                .map(|c| (c.paused, c.speed))
                .unwrap_or((false, 1.0));
            if scene_paused {
                view.last_driver_wall_ms = None;
                continue;
            }
            // 离屏自动休眠：滚出可视视口（含预加载缓冲区）的 `play=True` 场景暂停步进，零后台 CPU 开销
            if let Some(vis) = visible_views
                && !vis.contains(vid)
            {
                view.last_driver_wall_ms = None;
                continue;
            }
            let dt = match view.last_driver_wall_ms {
                Some(prev) => (now_wall_ms - prev).clamp(0.0, 100.0) * scene_speed.clamp(0.1, 4.0),
                None => 0.0,
            };
            view.last_driver_wall_ms = Some(now_wall_ms);
            if dt <= 0.0 {
                if view.program.state_drivers.iter().any(|d| d.playing) && !dirty.contains(vid) {
                    dirty.push(vid.clone());
                }
                continue;
            }
            let mut changed = false;
            for driver in &view.program.state_drivers {
                if !driver.playing {
                    continue;
                }
                let paused_by_drag = active_drag.as_ref().is_some_and(|(cid, sid, keys)| {
                    keys.contains(&driver.key)
                        && (cid == vid
                            || (sid == &view.program.scene_id
                                && view.program.shared_state_keys.contains(&driver.key)))
                });
                if paused_by_drag {
                    continue;
                }
                let elapsed = view
                    .driver_elapsed_ms
                    .entry(driver.key.clone())
                    .or_insert(0.0);
                *elapsed += dt;
                let init_val = view
                    .program
                    .initial_state
                    .get(&driver.key)
                    .and_then(|v| v.as_f64())
                    .unwrap_or(driver.min);
                let next_val = driver.value_at(init_val, *elapsed);
                if let Some(num) = serde_json::Number::from_f64(next_val) {
                    view.state
                        .insert(driver.key.clone(), serde_json::Value::Number(num));
                    changed = true;
                }
            }
            if changed {
                let tel = self
                    .scene_telemetries
                    .get(&view.program.scene_id)
                    .unwrap_or(&self.telemetry);
                if let Ok(next_tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                    view.tree = next_tree;
                }
                updated_views.push(vid.clone());
                if !dirty.contains(vid) {
                    dirty.push(vid.clone());
                }
            }
        }
        for vid in updated_views {
            for sib in self.propagate_scene_state_internal(&vid, false) {
                if !dirty.contains(&sib) {
                    dirty.push(sib);
                }
            }
        }
        // 推进有状态物理模拟，离屏自动休眠
        let body_writebacks: Vec<(String, Vec<(String, f64)>)> = Vec::new();
        let ordered_sim_vids: Vec<String> = self
            .d2_views
            .iter()
            .filter(|(_, v)| crate::sim_engine::tree_has_sims(&v.tree))
            .map(|(vid, _)| vid.clone())
            .collect();
        // Phase 3 统一场景推进计划（单时钟驱动 5 类自由度与全部规则拓扑）
        let mut active_plan_scenes: HashSet<String> = HashSet::new();
        if !self.scene_plans.is_empty() {
            let mut plan_speeds: HashMap<String, f64> = HashMap::new();
            for (vid, view) in &self.d2_views {
                if visible_views.is_none_or(|vis| vis.contains(vid)) {
                    let sid = &view.program.scene_id;
                    if self.scene_plans.contains_key(sid) {
                        let (paused, speed) = self
                            .scene_time
                            .get(sid)
                            .map(|c| (c.paused, c.speed))
                            .unwrap_or((false, 1.0));
                        if !paused {
                            active_plan_scenes.insert(sid.clone());
                            plan_speeds.insert(sid.clone(), speed);
                        }
                    }
                }
            }
            if visible_views.is_none() {
                for sid in self.scene_plans.keys() {
                    let (paused, speed) = self
                        .scene_time
                        .get(sid)
                        .map(|c| (c.paused, c.speed))
                        .unwrap_or((false, 1.0));
                    if !paused {
                        active_plan_scenes.insert(sid.clone());
                        plan_speeds.insert(sid.clone(), speed);
                    }
                }
            }
            let view_scenes = self.view_scene_mapping();
            self.sims.sync_view_scenes(&view_scenes);
            let scene_states = self.all_scene_states();
            self.sims.sync_scene_plans(&self.scene_plans, &scene_states);
            self.sims
                .step_plan_scenes_once(Some(&active_plan_scenes), &scene_states, &plan_speeds);
        }

        for vid in &ordered_sim_vids {
            let (scene_paused, scene_speed) = self.scene_time_state(vid);
            if scene_paused {
                self.sims.pause_view(vid);
                continue;
            }
            let Some(view) = self.d2_views.get(vid) else {
                continue;
            };
            if let Some(vis) = visible_views
                && !vis.contains(vid)
            {
                self.sims.pause_view(vid);
                continue;
            }
            {
                let gpu_vp = view_sizes_pt.and_then(|sizes| {
                    if view.program.view_bounds.is_3d
                        || crate::scene_3d::mesh_builder::scene_tree_has_3d(&view.tree)
                    {
                        return None;
                    }
                    let (w_pt, h_pt) = sizes.get(vid).copied().unwrap_or((560.0, 320.0));
                    if w_pt <= 10.0 || h_pt <= 10.0 {
                        return None;
                    }
                    let body = crate::scene_renderer::inline_board_bounds(w_pt, h_pt);
                    let cam = self.view_cameras.get(vid).cloned().unwrap_or_default();
                    let eff = cam.apply_2d_bounds(crate::scene_renderer::resolve_2d_bounds(
                        &view.tree,
                        view.program.bounds,
                        &view.program.view_bounds,
                    ));
                    Some((
                        crate::scene_2d::MathViewport::from_body(body, eff),
                        pixel_ratio,
                        is_light,
                    ))
                });
                let (b_dirty, g_dirty) = self.sims.step_view_split_scaled(
                    vid,
                    &view.tree,
                    now_wall_ms,
                    gpu_vp,
                    scene_speed,
                );
                if b_dirty && !dirty.contains(vid) {
                    dirty.push(vid.clone());
                }
                if g_dirty && !gpu_dirty.contains(vid) {
                    gpu_dirty.push(vid.clone());
                }
            }
        }
        // 将刚体活跃自由度回写至 view.state 并同步给同场景伙伴视口（如 P-V 功图）
        let mut body_updated_views: Vec<String> = Vec::new();
        for (vid, updates) in body_writebacks {
            if let Some(view) = self.d2_views.get_mut(&vid) {
                let mut changed = false;
                for (k, val) in updates {
                    if let Some(num) = serde_json::Number::from_f64(val) {
                        view.state.insert(k, serde_json::Value::Number(num));
                        changed = true;
                    }
                }
                if changed {
                    let tel = self
                        .scene_telemetries
                        .get(&view.program.scene_id)
                        .unwrap_or(&self.telemetry);
                    if let Ok(next_tree) = view.program.eval_tree_with_telemetry(&view.state, tel) {
                        view.tree = next_tree;
                    }
                    body_updated_views.push(vid.clone());
                    if !dirty.contains(&vid) {
                        dirty.push(vid);
                    }
                }
            }
        }
        for vid in body_updated_views {
            for sib in self.propagate_scene_state_internal(&vid, false) {
                if !dirty.contains(&sib) {
                    dirty.push(sib);
                }
            }
        }
        // 场景 2 科学显微镜：为所有激活目镜更新零拷贝 GPU 表面与随动 Micro-Lens
        let active_loupe_vids: Vec<String> = self
            .view_loupes
            .iter()
            .filter(|(_, l)| l.active)
            .map(|(k, _)| k.clone())
            .collect();
        for vid in active_loupe_vids {
            if let Some(vis) = visible_views
                && !vis.contains(&vid)
            {
                continue;
            }
            let Some(view) = self.d2_views.get(&vid) else {
                continue;
            };
            if view.program.view_bounds.is_3d
                || crate::scene_3d::mesh_builder::scene_tree_has_3d(&view.tree)
            {
                continue;
            }
            if let Some(l) = self.view_loupes.get_mut(&vid) {
                l.gpu_surface = None;
            }
            if !dirty.contains(&vid) {
                dirty.push(vid);
            }
        }

        // 同步 Phase 3 活跃场景遥测并重求值依赖遥测的视口
        if !active_plan_scenes.is_empty() {
            self.collect_and_apply_telemetry(Some(&active_plan_scenes), &mut dirty);
        }
        (dirty, gpu_dirty)
    }

    /// 确定性离线步进：以固定步长 `dt_ms` 推进全部可见视图的物理仿真与动画 `steps` 步（供 Inspect / 测试 / 导出复用）。
    pub fn step_deterministic(&mut self, steps: usize, dt_ms: f64) {
        let dt = dt_ms.clamp(1.0, 100.0);
        let visible: HashSet<String> = self.d2_views.keys().cloned().collect();
        let base_ms = 100.0;
        for step in 0..steps {
            let now_ms = base_ms + step as f64 * dt;
            let _ = self.advance_d2_transitions_dirty_with_visible(now_ms, Some(&visible));
        }
    }

    /// 按状态键批量设置数值并同步跨视图传播（一等控制入口，供控件条 / Inspect / 测试共用）。
    pub fn set_numeric_state(&mut self, key: &str, value: f64) -> Vec<String> {
        let owner_views: Vec<String> = self
            .d2_views
            .iter()
            .filter(|(_, v)| {
                v.state.contains_key(key)
                    || v.program.initial_state.contains_key(key)
                    || v.program.state_controls.iter().any(|c| c.key == key)
            })
            .map(|(vid, _)| vid.clone())
            .collect();
        let mut dirty = Vec::new();
        for vid in owner_views {
            dirty.extend(self.set_d2_state_value(&vid, key, serde_json::json!(value)));
        }
        dirty
    }

    /// 设置指定视图的相机绝对轨道角与缩放倍率（3D 设置 `[yaw, pitch]` 与 `zoom_3d`，2D 设置 `zoom_2d`）。
    pub fn set_view_camera_angles(
        &mut self,
        view_id: &str,
        yaw_rad: Option<f64>,
        pitch_rad: Option<f64>,
        zoom: Option<f64>,
    ) {
        let is_3d = self.d2_views.get(view_id).is_some_and(|v| {
            v.program.view_bounds.is_3d || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
        });
        if is_3d {
            if let Some(v) = self.d2_views.get_mut(view_id) {
                if let Some(y) = yaw_rad {
                    v.orbit_angles[0] = y;
                }
                if let Some(p) = pitch_rad {
                    v.orbit_angles[1] = p.clamp(
                        -ViewCameraState::MAX_PITCH_RAD,
                        ViewCameraState::MAX_PITCH_RAD,
                    );
                }
            }
            let cam = self.view_cameras.entry(view_id.to_owned()).or_default();
            if yaw_rad.is_some() {
                cam.orbit_delta[0] = 0.0;
            }
            if pitch_rad.is_some() {
                cam.orbit_delta[1] = 0.0;
            }
            if let Some(z) = zoom {
                cam.zoom_3d = z.clamp(VIEW_MIN_ZOOM, VIEW_MAX_ZOOM);
            }
        } else if let Some(z) = zoom {
            let cam = self.view_cameras.entry(view_id.to_owned()).or_default();
            cam.zoom_2d = z.clamp(VIEW_MIN_ZOOM, VIEW_MAX_ZOOM);
        }
    }

    /// 启用并配置指定 2D/3D 视图的显微镜状态（3D 使用归一化屏幕坐标 `[0..1, 0..1]`，2D 使用世界坐标 `[x, y]`）。
    pub fn set_view_loupe(&mut self, view_id: &str, focus: [f64; 2], zoom: f64, pinned: bool) {
        let is_3d = self.d2_views.get(view_id).is_some_and(|v| {
            v.program.view_bounds.is_3d || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
        });
        let loupe = self.view_loupes.entry(view_id.to_owned()).or_default();
        loupe.active = true;
        loupe.pinned = pinned;
        loupe.zoom = zoom.clamp(LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
        if is_3d {
            loupe.focus_screen_norm = Some([focus[0].clamp(0.0, 1.0), focus[1].clamp(0.0, 1.0)]);
        } else {
            loupe.focus_world = Some(focus);
        }
    }

    /// 统一解析指定视图显微镜取景圆的屏幕坐标与半径 `(rx, ry, reticle_r)`（供实时 UI 与 Inspect 共用单一真相源）。
    pub(crate) fn resolve_view_reticle(
        &self,
        view_id: &str,
        body: tutorlang::CanvasRect,
    ) -> Option<(f32, f32, f32)> {
        let loupe = self.view_loupes.get(view_id)?;
        if !loupe.active {
            return None;
        }
        let v = self.d2_views.get(view_id)?;
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        if is_3d {
            let fnm = loupe.focus_screen_norm.unwrap_or([0.5, 0.5]);
            let rx = (body.x + fnm[0].clamp(0.0, 1.0) * body.width) as f32;
            let ry = (body.y + fnm[1].clamp(0.0, 1.0) * body.height) as f32;
            let r_px = ((body.width.min(body.height) * 0.42 / loupe.zoom.max(1.0)) as f32)
                .clamp(14.0, 56.0);
            Some((rx, ry, r_px))
        } else {
            let eff = self.view_camera(view_id).apply_2d_bounds(
                crate::scene_renderer::resolve_2d_bounds(
                    &v.tree,
                    v.program.bounds,
                    &v.program.view_bounds,
                ),
            );
            let vp = crate::scene_2d::MathViewport::from_body(body, eff);
            let focus = loupe
                .focus_world
                .unwrap_or([0.5 * (eff[0] + eff[1]), 0.5 * (eff[2] + eff[3])]);
            let (rx, ry) = vp.to_screen(focus[0], focus[1]);
            let half_w = ((eff[1] - eff[0]).abs().min((eff[3] - eff[2]).abs()) * 0.5
                / loupe.zoom.max(1.0))
            .max(0.05);
            let r_px = ((half_w * vp.scale) as f32).clamp(14.0, 56.0);
            Some((rx, ry, r_px))
        }
    }
}

pub fn format_time_ms(ms: f64) -> String {
    let sec = (ms / 1000.0).max(0.0).floor() as u64;
    let m = sec / 60;
    let s = sec % 60;
    format!("{m}:{s:02}")
}

#[cfg(test)]
#[path = "reader_state_tests.rs"]
mod tests;
