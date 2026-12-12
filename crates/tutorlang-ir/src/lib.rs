use serde::{Deserialize, Serialize};

mod palette;
pub mod scene_plan;
pub mod speech_map;
pub use palette::{
    DEFAULT_PRIMARY_HEX, PALETTE_CYCLE, VALID_COLORMAPS, colormap_is_diverging, is_valid_colormap,
    named_color_hex, sample_scalar_colormap,
};
pub use scene_plan::{
    ChannelKindSpec, ChannelWritePolicy, ContactTargetSpec, DomainDeclSpec, EnergyEndpointSpec,
    ExchangeLocateSpec, ExchangeOobMode, FluidBoundarySpec, FluidPredictOpSpec, ForceRuleKind,
    InputDeclSpec, PlanEdgeMode, PlanIntegrator, PlanMeasureSource, PlanMeasureSpec, PlanNodeSpec,
    RuleDeclSpec, ScenePlanSpec, SimStateDeclSpec, StateChannelDecl, TractionModelSpec,
};
pub use speech_map::{ParsedSpeechMarkdown, SpeechSpanMap, parse_speech_markdown};

/// 不可变领域状态（纯 JSON 对象，可序列化为活卡片快照）。
pub type ModelState = serde_json::Map<String, serde_json::Value>;

/// 强约束线型（仅 3 种）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LineStyleKind {
    #[default]
    Solid,
    Dashed,
    Dotted,
}

/// 强约束点型（仅 3 种）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PointStyleKind {
    #[default]
    Point,
    Open,
    Cross,
}

/// 视口参考系网格与默认读数格式（仅控制“怎么看”，绝不改变欧氏坐标语义）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GridKind {
    #[default]
    Cartesian,
    Polar,
    Cylindrical,
    Spherical,
    None,
}

/// 轴 Key 视图边界（写法 B：`x=(x0,x1), y=(y0,y1), z=(z0,z1)`；缺省轴自动 Auto-Fit）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ViewBounds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<[f64; 2]>,
    #[serde(default)]
    pub is_3d: bool,
}

impl ViewBounds {
    pub fn ortho_2d(bounds: [f64; 4]) -> Self {
        Self {
            x: Some([bounds[0], bounds[1]]),
            y: Some([bounds[2], bounds[3]]),
            z: None,
            is_3d: false,
        }
    }

    pub fn orbit_3d(bounds: [f64; 6]) -> Self {
        Self {
            x: Some([bounds[0], bounds[1]]),
            y: Some([bounds[2], bounds[3]]),
            z: Some([bounds[4], bounds[5]]),
            is_3d: true,
        }
    }

    pub fn as_2d_fallback(&self) -> [f64; 4] {
        let [x0, x1] = self.x.unwrap_or([-5.0, 5.0]);
        let [y0, y1] = self.y.unwrap_or([-3.0, 3.0]);
        [x0, x1, y0, y1]
    }

    pub fn as_3d_fallback(&self) -> [f64; 6] {
        let [x0, x1] = self.x.unwrap_or([-5.0, 5.0]);
        let [y0, y1] = self.y.unwrap_or([-5.0, 5.0]);
        let [z0, z1] = self.z.unwrap_or([-4.0, 4.0]);
        [x0, x1, y0, y1, z0, z1]
    }
}

/// 脚本解析或求值诊断信息。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptDiagnostic {
    pub line: u32,
    pub column: u32,
    pub message: String,
}

/// 求值产出的单条领域指令记录。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptCommand {
    pub seq: u32,
    pub op: String,
    pub id: String,
    pub bound_name: String,
    pub container_id: String,
    pub line: u32,
    pub column: u32,
    pub args_json: String,
    pub kwargs_json: String,
}

/// 单次流式推块或全量求值的返回结构。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptEvalResult {
    pub ok: bool,
    pub commands: Vec<ScriptCommand>,
    pub diagnostics: Vec<ScriptDiagnostic>,
    pub pending_lines: u32,
}

// =============================================================================
// V2 D2 SceneTree / Transform / DragSpec 纯数据结构
// =============================================================================

/// 统一 2D/3D 局部刚体与缩放变换（2D 为 `z = 0.0` 特例）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform2D {
    pub x: f64,
    pub y: f64,
    #[serde(default)]
    pub z: f64,
    pub rot_deg: f64,
    pub scale_x: f64,
    pub scale_y: f64,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            rot_deg: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
        }
    }
}

impl Transform2D {
    pub fn translate(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            ..Self::default()
        }
    }

    pub fn translate_3d(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z,
            ..Self::default()
        }
    }

    pub fn with_rot(mut self, rot_deg: f64) -> Self {
        self.rot_deg = rot_deg;
        self
    }

    pub fn with_scale(mut self, sx: f64, sy: f64) -> Self {
        self.scale_x = sx;
        self.scale_y = sy;
        self
    }

    /// 将节点局部坐标变换到世界坐标（先缩放，再绕 Z 轴旋转，最后平移）。
    pub fn local_to_global(&self, local: [f64; 2]) -> [f64; 2] {
        let sx = local[0] * self.scale_x;
        let sy = local[1] * self.scale_y;
        let rad = self.rot_deg.to_radians();
        let (sin_r, cos_r) = rad.sin_cos();
        [
            self.x + sx * cos_r - sy * sin_r,
            self.y + sx * sin_r + sy * cos_r,
        ]
    }

    /// 将 3D 局部坐标变换到世界坐标。
    pub fn local_to_global_3d(&self, local: [f64; 3]) -> [f64; 3] {
        let xy = self.local_to_global([local[0], local[1]]);
        [xy[0], xy[1], self.z + local[2]]
    }

    /// 组合父级变换与子级局部变换（先应用子级局部变换，再应用父级变换）。
    pub fn compose(&self, child: &Transform2D) -> Self {
        let pos = self.local_to_global([child.x, child.y]);
        Self {
            x: pos[0],
            y: pos[1],
            z: self.z + child.z,
            rot_deg: self.rot_deg + child.rot_deg,
            scale_x: self.scale_x * child.scale_x,
            scale_y: self.scale_y * child.scale_y,
        }
    }

    /// 将世界坐标反变换到节点局部坐标（先逆平移，再逆旋转，最后逆缩放）。
    pub fn global_to_local(&self, global: [f64; 2]) -> [f64; 2] {
        let dx = global[0] - self.x;
        let dy = global[1] - self.y;
        let rad = (-self.rot_deg).to_radians();
        let (sin_r, cos_r) = rad.sin_cos();
        let rx = dx * cos_r - dy * sin_r;
        let ry = dx * sin_r + dy * cos_r;
        let sx = if self.scale_x.abs() > 1e-9 {
            rx / self.scale_x
        } else {
            rx
        };
        let sy = if self.scale_y.abs() > 1e-9 {
            ry / self.scale_y
        } else {
            ry
        };
        [sx, sy]
    }
}

/// 归一化 RGBA 颜色（0.0..=1.0）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneColor {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl SceneColor {
    pub const fn rgba(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self { r, g, b, a }
    }
}

/// `vary` 连续拖拽的单个可调参数定义。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VaryParam {
    pub key: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

/// `vary` / `along` 连续拖拽的附加几何约束（由 `along(...)` 统一生成）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum VaryConstraint {
    OnCircle { cx: f64, cy: f64, radius: f64 },
    OnSegment { p1: [f64; 2], p2: [f64; 2] },
    OnLine { p1: [f64; 2], p2: [f64; 2] },
}

fn default_one() -> f64 {
    1.0
}

/// Declarative Dragging（D2）递归组合算子与修饰器代数（对齐 Dragology 核心内核）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DragSpec {
    /// 固定离散状态（裸状态会自动提升为 `Fixed`）。
    Fixed { state: ModelState },
    /// 多个子 `DragSpec`（或固定状态）之间的连续凸包/轨道插值变形。
    Between {
        specs: Vec<DragSpec>,
        /// 磁性吸附锐度（默认 1.0 表示线性，越大越倾向吸附到最近端点）。
        #[serde(default = "default_one")]
        sharpness: f64,
    },
    /// 多个子 `DragSpec` 之间按最小 `gap` 动态切换（支持滞回 `stickiness` 与分支锁定 `lock_past`）。
    Closest {
        specs: Vec<DragSpec>,
        #[serde(default)]
        stickiness: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        lock_past: Option<f64>,
    },
    /// 连续数值参数反求（支持 1D 滑块/半径、2D 自由点与几何约束）。
    Vary {
        params: Vec<VaryParam>,
        base_state: ModelState,
        #[serde(skip_serializing_if = "Option::is_none")]
        constraint: Option<VaryConstraint>,
    },
    /// 目标包围盒投放区域（指针落入 `target_id` 包围盒内时 `gap = 0`，否则 `INFINITY`）。
    DropTarget {
        target_id: String,
        state: ModelState,
        #[serde(skip_serializing_if = "Option::is_none")]
        bounds_state: Option<ModelState>,
    },
    /// 修饰器：允许被拖元素自由跟随指针漂浮（可选残影透明度 `ghost_opacity`、弹性牵引上限 `tether_max` 与仅缺失时漂浮 `while_missing`）。
    WithFloating {
        inner: Box<DragSpec>,
        #[serde(skip_serializing_if = "Option::is_none")]
        ghost_opacity: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tether_max: Option<f64>,
        #[serde(default)]
        while_missing: bool,
    },
    /// 修饰器：在落点半径 `radius` 内将预览直接吸附到目标态（可选分支缓动与触发链式切换）。
    WithSnapRadius {
        inner: Box<DragSpec>,
        radius: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        transition_ms: Option<f64>,
        #[serde(default)]
        chain: bool,
    },
    /// 修饰器：松手时以指定毫秒时长平滑缓动到 `drop_state`。
    WithDropTransition {
        inner: Box<DragSpec>,
        duration_ms: f64,
    },
    /// 修饰器：分支切换时以指定毫秒时长平滑过渡。
    WithBranchTransition {
        inner: Box<DragSpec>,
        duration_ms: f64,
    },
    /// 修饰器：保持预览不变，但松手落定时将最终状态改写为 `state`（或合并补丁）。
    OnDrop {
        inner: Box<DragSpec>,
        state: ModelState,
        #[serde(default)]
        merge_patch: bool,
    },
    /// 修饰器：拖拽过程中对每帧状态合并临时补丁并实时重渲染预览。
    During {
        inner: Box<DragSpec>,
        state_patch: ModelState,
    },
    /// 修饰器：当指针离前景轨道超过 `gap_out` 时切换到背景行为，回到 `gap_in` 内切回（滞回防抖）。
    WhenFar {
        foreground: Box<DragSpec>,
        background: Box<DragSpec>,
        gap_in: f64,
        gap_out: f64,
    },
    /// 修饰器：当 `drop_state` 变化时立即提交该状态并无缝链式进入下一段拖拽。
    WithChaining {
        inner: Box<DragSpec>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dragged_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        transition_ms: Option<f64>,
    },
    /// 修饰器：线性缩放/偏移内部算子的 `gap`（用于调节 `closest` 中各分支优先级）。
    ChangeGap {
        inner: Box<DragSpec>,
        scale: f64,
        offset: f64,
    },
    /// 修饰器：指针区域门控（仅当指针世界坐标落入指定 `[min_x, max_x] × [min_y, max_y]` 区间时启用内部算子，否则 `gap = INFINITY`）。
    WhenPointer {
        inner: Box<DragSpec>,
        #[serde(skip_serializing_if = "Option::is_none")]
        min_x: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_x: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        min_y: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_y: Option<f64>,
    },
    /// 立即切换到目标状态并将拖拽焦点无缝转交给 `dragged_id`（对应 Dragology `switchToStateAndFollow`，用于元件库拖出克隆）。
    SwitchToStateAndFollow {
        state: ModelState,
        #[serde(skip_serializing_if = "Option::is_none")]
        dragged_id: Option<String>,
    },
}

impl DragSpec {
    pub fn fixed(state: ModelState) -> Self {
        Self::Fixed { state }
    }

    pub fn between_states(states: Vec<ModelState>) -> Self {
        Self::Between {
            specs: states.into_iter().map(Self::fixed).collect(),
            sharpness: 1.0,
        }
    }

    pub fn closest_states(states: Vec<ModelState>) -> Self {
        Self::Closest {
            specs: states.into_iter().map(Self::fixed).collect(),
            stickiness: 0.0,
            lock_past: None,
        }
    }

    pub fn with_floating(self, ghost_opacity: Option<f64>, tether_max: Option<f64>) -> Self {
        Self::WithFloating {
            inner: Box::new(self),
            ghost_opacity,
            tether_max,
            while_missing: false,
        }
    }

    pub fn with_floating_opts(
        self,
        ghost_opacity: Option<f64>,
        tether_max: Option<f64>,
        while_missing: bool,
    ) -> Self {
        Self::WithFloating {
            inner: Box::new(self),
            ghost_opacity,
            tether_max,
            while_missing,
        }
    }

    pub fn when_pointer(
        self,
        min_x: Option<f64>,
        max_x: Option<f64>,
        min_y: Option<f64>,
        max_y: Option<f64>,
    ) -> Self {
        Self::WhenPointer {
            inner: Box::new(self),
            min_x,
            max_x,
            min_y,
            max_y,
        }
    }

    pub fn switch_to_state_and_follow(state: ModelState, dragged_id: Option<String>) -> Self {
        Self::SwitchToStateAndFollow { state, dragged_id }
    }

    pub fn with_snap_radius(self, radius: f64, transition_ms: Option<f64>, chain: bool) -> Self {
        Self::WithSnapRadius {
            inner: Box::new(self),
            radius,
            transition_ms,
            chain,
        }
    }

    pub fn with_drop_transition(self, duration_ms: f64) -> Self {
        Self::WithDropTransition {
            inner: Box::new(self),
            duration_ms,
        }
    }

    pub fn with_branch_transition(self, duration_ms: f64) -> Self {
        Self::WithBranchTransition {
            inner: Box::new(self),
            duration_ms,
        }
    }

    pub fn on_drop(self, state: ModelState, merge_patch: bool) -> Self {
        Self::OnDrop {
            inner: Box::new(self),
            state,
            merge_patch,
        }
    }

    pub fn during(self, state_patch: ModelState) -> Self {
        Self::During {
            inner: Box::new(self),
            state_patch,
        }
    }

    pub fn when_far(self, background: DragSpec, gap_in: f64, gap_out: f64) -> Self {
        Self::WhenFar {
            foreground: Box::new(self),
            background: Box::new(background),
            gap_in,
            gap_out,
        }
    }

    pub fn with_chaining(self, dragged_id: Option<String>, transition_ms: Option<f64>) -> Self {
        Self::WithChaining {
            inner: Box::new(self),
            dragged_id,
            transition_ms,
        }
    }

    pub fn change_gap(self, scale: f64, offset: f64) -> Self {
        Self::ChangeGap {
            inner: Box::new(self),
            scale,
            offset,
        }
    }
}

fn default_normal() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}

/// 折线沿路径的透明度渐隐模式（彗星尾迹等）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolylineFadeKind {
    #[default]
    None,
    /// 起点（尾部）渐隐至终点（头部）实色
    Tail,
    /// 起点实色至终点渐隐
    Head,
    /// 两端渐隐、中段最亮
    Both,
}

/// 3D 连续体积场载荷（`Arc<[u8]>` 共享 + 64 位内容哈希，拖拽每帧 `Clone`/`PartialEq` 为 O(1)）。
/// 体素按 `(z, y, x)` 排列、每体素 4 字节直接对应 GPU `Rgba8Unorm` 3D 纹理：
/// - `r`: 归一化消光密度 `density ∈ [0, 255]`（Beer-Lambert 吸收与方向自阴影）
/// - `g`: 归一化自发光/场强 `emission ∈ [0, 255]`（单标量场等于 `r`，二元组 `(density, emission)` 时独立解耦）
/// - `b`: 有符号相位（发散场以 `128` 为零点映射 `[0, 255]`；非负场恒为 `255`）
/// - `a`: 预留标志（`255`）
/// GPU 3D 连续场计算程序（由符号追踪生成 WGSL Compute Shader + 独立标量常量槽，零 CPU 体素求值）。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuVolumeProgram {
    pub wgsl_source: String,
    pub wgsl_hash: u64,
    pub bounds: [f64; 6],
    pub explicit_range: Option<[f64; 2]>,
    pub consts: Vec<f32>,
}

impl PartialEq for GpuVolumeProgram {
    fn eq(&self, other: &Self) -> bool {
        self.wgsl_hash == other.wgsl_hash
            && self
                .bounds
                .iter()
                .map(|v| v.to_bits())
                .eq(other.bounds.iter().map(|v| v.to_bits()))
            && self
                .explicit_range
                .map(|r| [r[0].to_bits(), r[1].to_bits()])
                == other
                    .explicit_range
                    .map(|r| [r[0].to_bits(), r[1].to_bits()])
            && self.consts.len() == other.consts.len()
            && self
                .consts
                .iter()
                .zip(other.consts.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VolumeField3D {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub cmap: String,
    pub opacity: f64,
    #[serde(default = "default_one_f64")]
    pub emission_scale: f64,
    #[serde(default)]
    pub diverging: bool,
    #[serde(default)]
    pub dual_channel: bool,
    pub content_hash: u64,
    #[serde(skip, default = "empty_arc_u8")]
    pub voxels: std::sync::Arc<[u8]>,
    #[serde(skip, default)]
    pub gpu_program: Option<GpuVolumeProgram>,
}

fn default_one_f64() -> f64 {
    1.0
}

fn empty_arc_u8() -> std::sync::Arc<[u8]> {
    std::sync::Arc::from([])
}

impl PartialEq for VolumeField3D {
    fn eq(&self, other: &Self) -> bool {
        self.nx == other.nx
            && self.ny == other.ny
            && self.nz == other.nz
            && self.cmap == other.cmap
            && self.opacity.to_bits() == other.opacity.to_bits()
            && self.emission_scale.to_bits() == other.emission_scale.to_bits()
            && self.diverging == other.diverging
            && self.dual_channel == other.dual_channel
            && self.content_hash == other.content_hash
            && self.gpu_program == other.gpu_program
            && (std::sync::Arc::ptr_eq(&self.voxels, &other.voxels)
                || self.voxels.len() == other.voxels.len())
    }
}

/// 统一场景图节点的几何负载（单世界 3D 坐标，2D 图元为 `z = 0` 且 `normal = [0, 0, 1]` 特例）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum NodeGeom {
    Point {
        radius: f64,
        #[serde(default)]
        point_style: PointStyleKind,
        /// 动点轨迹留痕点数（0=关闭，>0 时在画板上保留最近 N 个运动轨迹点）。
        #[serde(default)]
        trail: u16,
    },
    Segment {
        p1: [f64; 3],
        p2: [f64; 3],
        width: f64,
        #[serde(default)]
        arrow: bool,
        #[serde(default)]
        line_style: LineStyleKind,
        /// 等长短杠记号数（0=无，1..=3 为 `/`, `//`, `///`，按恒定屏幕像素绘制）。
        #[serde(default)]
        ticks: u8,
        /// 平行箭头记号数（0=无，1..=3 为 `>`, `>>`, `>>>`，按恒定屏幕像素绘制）。
        #[serde(default)]
        chevrons: u8,
    },
    /// 无限直线（过 `p1`, `p2`）：2D 自动裁剪至视口，3D 自动裁剪至 `box3d`。
    Line {
        p1: [f64; 3],
        p2: [f64; 3],
        width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
    },
    /// 射线（从 `origin` 经 `through` 延伸）：2D 自动裁剪至视口，3D 自动裁剪至 `box3d`。
    Ray {
        origin: [f64; 3],
        through: [f64; 3],
        width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
    },
    Circle {
        radius: f64,
        stroke_width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
        #[serde(default = "default_normal")]
        normal: [f64; 3],
    },
    Arc {
        radius: f64,
        start_rad: f64,
        end_rad: f64,
        sector: bool,
        stroke_width: f64,
    },
    Rect {
        width: f64,
        height: f64,
        rx: f64,
        stroke_width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
        #[serde(default = "default_normal")]
        normal: [f64; 3],
    },
    Polygon {
        points: Vec<[f64; 3]>,
        stroke_width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
        /// 区分函数/数据面积填充（如 `fill_between` / `inequality`）与几何多边形，数据带不锁定 2D 1:1 等比视口。
        #[serde(default)]
        is_data_band: bool,
    },
    Polyline {
        points: Vec<[f64; 3]>,
        stroke_width: f64,
        #[serde(default)]
        line_style: LineStyleKind,
        #[serde(default)]
        fade: PolylineFadeKind,
    },
    Plane {
        p1: [f64; 3],
        p2: [f64; 3],
        p3: [f64; 3],
    },
    Sphere {
        radius: f64,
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
    Box3D {
        size: [f64; 3],
    },
    Surface {
        grid: Vec<Vec<[f64; 3]>>,
        /// `true` 表示 `z = f(x, y)` 标量高度场函数图，`false` 表示参数化三维空间曲面 `(u, v) -> (x, y, z)`。
        #[serde(default)]
        is_heightfield: bool,
        /// 启用 `cmap` 时每个网格顶点对应的标量值（默认取 `z`，参数曲面可返回 4 元组 `(x, y, z, val)` 传入任意标量场）。
        #[serde(default)]
        scalars: Option<Vec<Vec<f64>>>,
        /// 可选科学色带名（来自 `VALID_COLORMAPS`）。
        #[serde(default)]
        cmap: Option<String>,
    },
    /// 通用 3D 多面体 / 三角与多边形网格。
    Mesh {
        vertices: Vec<[f64; 3]>,
        faces: Vec<Vec<usize>>,
        #[serde(default)]
        stroke_width: f64,
    },
    Angle {
        points: [[f64; 3]; 3],
        /// 等角弧道数（0/1=单弧，2=双弧，3=三弧）。
        #[serde(default)]
        marks: u8,
        /// 直角方框开关：`None` 自动检测 90°，`Some(true)` 强制直角框，`Some(false)` 强制圆弧。
        #[serde(default)]
        right_angle: Option<bool>,
        /// 是否绘制优角（> 180°）。
        #[serde(default)]
        reflex: bool,
    },
    Text {
        content: String,
        font_size: f64,
    },
    TexGroup {
        part: Option<String>,
        tex: String,
        font_size: f64,
    },
    /// 2D/3D 统一连续标量场（2D 为 `width × height` RGBA 纹理；3D 携带 `bounds_z` 与 `volume` 体素场供 Beer-Lambert 体渲染）。
    Field {
        bounds: [f64; 4],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds_z: Option<[f64; 2]>,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        volume: Option<VolumeField3D>,
    },
    /// 场景级连续网格场（`sc.field_state`）的只读视觉投影（`heatmap` / `surface` / `volume` / `arrows` / `streamlines`）。
    FieldProjection {
        state_id: String,
        channel: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vec_channels: Option<Vec<String>>,
        projection: FieldProjectionKind,
        bounds: [f64; 4],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds_z: Option<[f64; 2]>,
        cmap: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        range: Option<[f64; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slice: Option<SimSliceSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        portal_label: Option<String>,
    },
    /// 指向场景级 `sc.body_state` 的刚体投影节点（由 `bodies(mech, ...)` 构造，支持 2D/3D 多视口渲染与拖拽接管）。
    BodyProjection {
        state_id: String,
        #[serde(default)]
        draggable: bool,
        #[serde(default)]
        show_contacts: bool,
    },
    /// 指向场景级 `sc.graph_state` 的网络/图投影节点（由 `edges(g, ...)` 构造，支持 2D/3D 节点与连边渲染）。
    GraphProjection {
        state_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        color_channel: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cmap: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        range: Option<[f64; 2]>,
        #[serde(default)]
        node_radius: f64,
        #[serde(default)]
        edge_width: f64,
        #[serde(default)]
        show_nodes: bool,
        #[serde(default)]
        directed: bool,
    },
    /// 指向场景级 `sc.particle_state` 的只读粒子视觉投影（由 `points(particles, ...)` 构造）。
    /// 支持 2D 宏观/微观、3D PBR/GPU 软光斑、3D→3D 微观晶胞与 3D→2D 剖面切片，同一 `state_id` 每帧只步进 1 次。
    ParticleProjection {
        state_id: String,
        bounds: [f64; 4],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds_z: Option<[f64; 2]>,
        #[serde(default)]
        trails: u16,
        #[serde(default)]
        bonds: bool,
        #[serde(default)]
        lattice: bool,
        #[serde(default)]
        track_first: bool,
        #[serde(default)]
        wall_marks: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        focus: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slice: Option<SimSliceSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        portal_label: Option<String>,
    },
    Group {
        children: Vec<SceneNode>,
    },
}

fn default_restitution_one() -> f64 {
    1.0
}

/// 跨维切片平面规格（`dot(p, normal) == offset`）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimSliceSpec {
    pub normal: [f64; 3],
    pub offset: f64,
}

/// 波动光学折射率介质区域规格（由 `media=[(lens, n)]` 生成，局部相速度 $v = c/n$）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimMediumSpec {
    pub obstacle: SimObstacleSpec,
    pub refractive_index: f64,
}

/// `v.sim_matter` 单物种粒子固有物理属性（直径 $\sigma$、短程势阱 $\varepsilon$、质量 $m$、电荷 $q$ 与配色）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimMatterSpecies {
    pub name: String,
    pub sigma: f64,
    pub eps: f64,
    pub mass: f64,
    #[serde(default)]
    pub charge: f64,
    pub color: SceneColor,
}

/// `v.sim_matter` 区域相态/物种填充（由 `fill=[(zone, "crystal"|"liquid"|"gas", species)]` 生成）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimMatterFill {
    pub obstacle: SimObstacleSpec,
    pub phase: String,
    pub species_idx: u32,
}

/// `v.sim_matter` 选择透过半透膜（由 `membranes=[(node, ["water"])]` 生成）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimMatterMembrane {
    pub obstacle: SimObstacleSpec,
    pub allow_species: Vec<u32>,
}

/// 跨载体刚体引用（由 `mech[block]` 构造，用于 `solids=[mech[piston]]` 与 `.measure(..., on=mech[piston])`）。
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BodyCouplingRef {
    pub body_state_id: String,
    pub body_id: String,
}

/// 单个刚体声明（支持单一或复合几何形状，形状坐标均处于刚体局部坐标系）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyDeclSpec {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub shapes: Vec<SimObstacleSpec>,
    pub at: [f64; 3],
    /// 初始转角（弧度；2D 绕 Z 轴）。
    pub rot: f64,
    pub mass: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inertia: Option<f64>,
    pub friction: f64,
    pub restitution: f64,
    pub damping: f64,
    pub fixed: bool,
    pub lock_x: bool,
    pub lock_y: bool,
    pub lock_z: bool,
    pub lock_rot: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill: Option<SceneColor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stroke: Option<SceneColor>,
}

/// 刚体世界中的静态碰撞固壁（来自 `solids=[solid(ramp, friction=mu)]`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyStaticSolidSpec {
    pub obstacle: SimObstacleSpec,
    pub friction: f64,
    pub restitution: f64,
}

/// 刚体关节规格（所有锚点均以世界坐标初始位置声明，由 Rapier 引擎自动换算到两刚体局部系）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JointKindSpec {
    Pin {
        at: [f64; 3],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        motor: Option<f64>,
        #[serde(default = "default_motor_max_torque")]
        max_torque: f64,
    },
    Slider {
        axis: [f64; 3],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        limits: Option<[f64; 2]>,
    },
    Rope {
        at_a: [f64; 3],
        at_b: [f64; 3],
        max_len: f64,
    },
    Gear {
        ratio: f64,
    },
    Spring {
        at_a: [f64; 3],
        at_b: [f64; 3],
        stiffness: f64,
        rest_len: f64,
        damping: f64,
    },
}

fn default_motor_max_torque() -> f64 {
    500.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointDeclSpec {
    pub body_a: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_b: Option<String>,
    pub kind: JointKindSpec,
}

fn default_speed_one() -> f64 {
    1.0
}

/// 场景级刚体动力学状态机规格（`sc.body_state(...)`，统一驱动 Rapier2D / Rapier3D）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyStateSpec {
    pub state_id: String,
    pub scene_id: String,
    pub is_3d: bool,
    pub gravity: [f64; 3],
    pub bodies: Vec<BodyDeclSpec>,
    pub solids: Vec<BodyStaticSolidSpec>,
    pub joints: Vec<JointDeclSpec>,
    pub dt: f64,
    pub substeps: u32,
    #[serde(default = "default_speed_one")]
    pub speed: f64,
    #[serde(default)]
    pub reset_token: i64,
}

/// 图/网络节点初态规格（由 `node(at=(x, y[, z]), **attrs)` 构造）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphNodeSpec {
    pub at: [f64; 3],
    #[serde(default)]
    pub fixed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<SceneColor>,
    #[serde(default)]
    pub attrs: std::collections::BTreeMap<String, f64>,
}

/// 图/网络连边初态规格（由 `edge(a=i, b=j, **attrs)` 构造）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphEdgeSpec {
    pub a: usize,
    pub b: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<SceneColor>,
    #[serde(default)]
    pub attrs: std::collections::BTreeMap<String, f64>,
}

/// 场景级图/网络状态机规格（`sc.graph_state(...)`，统一驱动 CPU 同步 Jacobi 与 WGSL Compute Shader）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphStateSpec {
    pub state_id: String,
    pub scene_id: String,
    pub is_3d: bool,
    pub directed: bool,
    pub node_channels: Vec<String>,
    pub edge_channels: Vec<String>,
    pub param_names: Vec<String>,
    pub initial_params: Vec<f64>,
    pub nodes: Vec<GraphNodeSpec>,
    pub edges: Vec<GraphEdgeSpec>,
    pub bounds: Vec<Option<[Option<f64>; 2]>>,
    pub integrator: String,
    pub dt: f64,
    pub substeps: u32,
    #[serde(default = "default_speed_one")]
    pub speed: f64,
    #[serde(default)]
    pub reset_token: i64,
}

/// 2D/3D 统一物理障碍物规格（2D 图形在 3D 下等价为沿 Z 轴拉伸柱体；3D 图形在 2D 下取 `z=0` 截面）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "camelCase")]
pub enum SimObstacleSpec {
    Circle {
        center: [f64; 2],
        radius: f64,
    },
    Rect {
        center: [f64; 2],
        width: f64,
        height: f64,
        rot: f64,
    },
    Polygon {
        points: Vec<[f64; 2]>,
    },
    Segment {
        a: [f64; 2],
        b: [f64; 2],
        thickness: f64,
    },
    Sphere {
        center: [f64; 3],
        radius: f64,
    },
    Box3D {
        center: [f64; 3],
        size: [f64; 3],
    },
    Cylinder {
        base1: [f64; 3],
        base2: [f64; 3],
        radius: f64,
    },
    Plane {
        origin: [f64; 3],
        normal: [f64; 3],
        thickness: f64,
    },
}

/// `sc.particle_state` 热力学系综模式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParticleEnsembleSpec {
    /// 自动：`G > 0` 默认微正则 NVE，其余默认恒温朗之万 NVT。
    #[default]
    Auto,
    Nvt,
    Nve,
}

fn default_coupling_rate() -> f64 {
    2.5
}

fn default_coupling_cv() -> f64 {
    10.0
}

/// 粒子状态机与网格场的双向热耦合配置（严格能量守恒 `ΔE_particle + ΔE_field = 0`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParticleFieldCouplingSpec {
    pub field_state_id: String,
    pub channel: String,
    #[serde(default = "default_coupling_rate")]
    pub rate: f64,
    #[serde(default = "default_coupling_cv")]
    pub cv: f64,
}

/// 场景级粒子系统状态机声明（`sc.particle_state`，统一驱动 2D/3D CPU 与 Metal GPU 粒子求解器）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParticleStateSpec {
    pub state_id: String,
    pub scene_id: String,
    pub bounds: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_z: Option<[f64; 2]>,
    pub count: u32,
    pub temperature: f64,
    pub gravity: [f64; 3],
    /// `force.drift((vx, vy[, vz]))` 目标漂移速度（速度弛豫项，全零时关闭）。
    #[serde(default)]
    pub drift_vel: [f64; 3],
    #[serde(default)]
    pub grav_const: f64,
    #[serde(default)]
    pub coulomb_const: f64,
    pub species: Vec<SimMatterSpecies>,
    /// 行优先 `S×S` 跨物种短程相互作用强度矩阵 $\varepsilon_{ij}$。
    pub eps_mat: Vec<f64>,
    pub obstacles: Vec<SimObstacleSpec>,
    /// 与 `obstacles` 等长的显式引力质量列表（来自 `solid(geom, mass=...)`，`0.0` 表示纯碰撞固壁无中心引力）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub obstacle_masses: Vec<f64>,
    pub fills: Vec<SimMatterFill>,
    pub membranes: Vec<SimMatterMembrane>,
    /// 与 `sc.body_state` 双向耦合的刚体句柄列表（粒子撞击产生冲量并注入刚体，同时刚体实时位姿充当动壁障碍）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_bodies: Vec<BodyCouplingRef>,
    /// 与 `sc.field_state` 双向热耦合配置（粒子动能 ↔ 网格场温度严格守恒交换）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_coupling: Option<ParticleFieldCouplingSpec>,
    #[serde(default = "default_restitution_one")]
    pub restitution: f64,
    #[serde(default)]
    pub ensemble: ParticleEnsembleSpec,
    /// 自定义每粒子标量属性名称列表（如 `attrs={"align": 0.0, "energy": 1.0}`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attr_names: Vec<String>,
    /// 自定义每粒子标量属性初始默认值（与 `attr_names` 等长）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attr_defaults: Vec<f64>,
    /// 可编程粒子规则的动态参数名列表（`params={...}`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_names: Vec<String>,
    /// 可编程粒子规则的初始参数值（与 `param_names` 等长）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_params: Vec<f64>,
    /// 可编程粒子规则时间步长（未指定时默认 `0.016`）。
    #[serde(default = "default_particle_dt")]
    pub dt: f64,
    /// 可编程粒子规则每帧子步数（未指定时默认 `2`）。
    #[serde(default = "default_particle_substeps")]
    pub substeps: u32,
    pub speed: f64,
    pub reset_token: i64,
}

fn default_particle_dt() -> f64 {
    0.016
}

fn default_particle_substeps() -> u32 {
    2
}

/// `NodeGeom::FieldProjection` 的渲染形态（同一 `sc.field_state` 可在 2D/3D 多视口独立投影）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FieldProjectionKind {
    Heatmap,
    Surface { scale: f64 },
    Volume { emission_scale: f64 },
    Arrows { step: u32, scale: f64 },
    Streamlines { count: u32 },
}

/// 连续网格场每子步后处理算子（`field.inflow` / `field.advect` / `field.vorticity` / `field.project`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum FieldPostOpSpec {
    Inflow {
        velocity: [f64; 3],
        #[serde(default)]
        shear: bool,
    },
    Advect {
        channels: Vec<String>,
        vel_channels: Vec<String>,
        #[serde(default = "default_advect_damping")]
        damping: f64,
    },
    Vorticity {
        vel_channels: Vec<String>,
        strength: f64,
    },
    Project {
        vel_channels: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pressure_channel: Option<String>,
        #[serde(default = "default_sor_iters")]
        iters: u32,
    },
}

fn default_advect_damping() -> f64 {
    1.0
}

fn default_sor_iters() -> u32 {
    28
}

/// 通用连续场 ↔ 刚体表面应力/辐射压耦合契约（由 `sc.couple(field, mech[body], stress=..., scale=..., pin=...)` 生成）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldBodyStressCouplingSpec {
    pub body: BodyCouplingRef,
    pub stress_expr: String,
    #[serde(default = "default_stress_scale")]
    pub scale: f64,
    /// 刚体占据格点时钉死的场通道值（如声学/电磁硬边界 `{"u": 0.0}`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pin_values: Vec<(String, f64)>,
}

fn default_stress_scale() -> f64 {
    1.0
}

/// 跨载体参数闭环写回契约（由 `sc.couple(src, dst, param=..., expr=...)` 生成，支持 0D/图/刚体 ↔ 场/系统/粒子闭环）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneParamCouplingSpec {
    pub scene_id: String,
    pub src_state_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src_body_id: Option<String>,
    pub dst_state_id: String,
    pub dst_param: String,
    pub expr: String,
}

/// 连续网格场的空间区域参数覆盖（由 `region(geom, **vals)` 生成，写入静态或动态通道）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldRegionSpec {
    pub obstacle: SimObstacleSpec,
    pub values: Vec<(String, f64)>,
}

/// 连续网格场的固壁边界覆盖（由 `solid(geom, **vals)` 生成，每子步钉死通道值与固壁掩码）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldSolidSpec {
    pub obstacle: SimObstacleSpec,
    pub values: Vec<(String, f64)>,
}

/// 网格场单通道外边界条件（与 `tutorlang_starlark::EdgeMode` 一一对应）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum FieldEdgeSpec {
    Clamp,
    Periodic,
    Dirichlet { value: f64 },
}

/// 场景级 2D/3D 连续网格场演化核规格（`sc.field_state(...)`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldStateSpec {
    pub state_id: String,
    pub scene_id: String,
    /// 网格分辨率 `(nx, ny, nz)`；2D 场 `nz == 1`。
    pub grid: [u32; 3],
    pub bounds: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_z: Option<[f64; 2]>,
    /// 动态演化通道列表（按索引映射到连续通道主序缓冲 `buf[c * cells + idx]`）。
    pub channels: Vec<String>,
    /// 静态辅助通道名与默认值（例如 `inv_n2 = 1.0`，可被 `regions` 覆写）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub static_channels: Vec<(String, f64)>,
    /// 动态参数名列表（固定顺序，映射到 `consts[0..P]` 保证滑块改参 `wgsl_hash` 零重编译）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_names: Vec<String>,
    pub initial_params: ModelState,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edges: Vec<(String, FieldEdgeSpec)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bounds_clamp: Vec<(String, [Option<f64>; 2])>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_regions: Vec<FieldRegionSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_solids: Vec<FieldSolidSpec>,
    /// 与 `sc.body_state` 双向耦合的刚体句柄列表（流体表面压力+黏性切应力 `surface_wrench` 实时注入刚体，刚体实时位姿充当动壁边界）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coupled_bodies: Vec<BodyCouplingRef>,
    /// 由 `sc.couple(field, mech[body], stress=..., scale=..., pin=...)` 声明的通用表面应力/辐射压耦合列表。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stress_couplings: Vec<FieldBodyStressCouplingSpec>,
    /// 每子步后处理算子列表（`field.inflow` / `field.advect` / `field.vorticity` / `field.project`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub post_ops: Vec<FieldPostOpSpec>,
    /// `"euler"` | `"rk2"` | `"step"`
    pub integrator: String,
    pub dt: f64,
    pub substeps: u32,
    pub speed: f64,
    pub reset_token: i64,
}

/// `.measure(...)` 严格区分量纲的归约算子。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasureReduceKind {
    Value,
    Mean,
    Sum,
    Max,
    Min,
    Profile,
    Flux,
    SurfaceWrench,
    ImpulsePressure,
    PhaseOrder,
}

/// 场景级只读物理测量声明（`<state>.measure(expr, on=..., at=..., reduce=..., ema=..., ...)`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeasureSpec {
    pub measure_id: String,
    pub scene_id: String,
    pub state_id: String,
    /// 待测标量/矢量表达式（如 `"u*u"`、`"v"` 或通道名）。
    pub expr: String,
    pub reduce: MeasureReduceKind,
    /// 可选指向 `(view_id, node_id)` 的空间测量对象（线段/探测屏/几何边界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_target: Option<(String, String)>,
    /// 可选指向 `sc.body_state` 内单个刚体的测量目标（`on=mech[piston]`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_body: Option<BodyCouplingRef>,
    /// 可选空间点坐标。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<[f64; 3]>,
    /// 可选离散冲量压强指定法向面（如 `"+x"` / `"-y"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<String>,
    /// 可选冲量采样滑窗时长（秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<f64>,
    pub samples: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<f64>,
    pub swap_xy: bool,
    pub history: u32,
    /// 可选同状态机内的横坐标表达式/变量名（如 `vs="q"` 或 `vs=lambda s, p: ...`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vs_expr: Option<String>,
}

/// 统一场景图节点（2D/3D 图元与公式 `\part` 共用同一结构）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    pub id: String,
    pub transform: Transform2D,
    pub opacity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stroke: Option<SceneColor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<SceneColor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub geom: NodeGeom,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drag: Option<DragSpec>,
    /// 新出现节点在插值时的源节点 ID（对应 Dragology `emergeFrom`：从源节点位置平滑长出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emerge_from: Option<String>,
}

/// 单帧纯函数求值产出的场景树。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SceneTree {
    pub nodes: Vec<SceneNode>,
}

fn find_node_recursive<'a>(nodes: &'a [SceneNode], id: &str) -> Option<&'a SceneNode> {
    for n in nodes {
        if n.id == id {
            return Some(n);
        }
        if let NodeGeom::Group { children } = &n.geom
            && let Some(found) = find_node_recursive(children, id)
        {
            return Some(found);
        }
    }
    None
}

fn find_node_mut_recursive<'a>(nodes: &'a mut [SceneNode], id: &str) -> Option<&'a mut SceneNode> {
    for n in nodes {
        if n.id == id {
            return Some(n);
        }
        if let NodeGeom::Group { children } = &mut n.geom
            && let Some(found) = find_node_mut_recursive(children, id)
        {
            return Some(found);
        }
    }
    None
}

fn find_with_transform_recursive<'a>(
    nodes: &'a [SceneNode],
    id: &str,
    parent_tf: Transform2D,
) -> Option<(&'a SceneNode, Transform2D, Transform2D)> {
    for n in nodes {
        let world_tf = parent_tf.compose(&n.transform);
        if n.id == id {
            return Some((n, parent_tf, world_tf));
        }
        if let NodeGeom::Group { children } = &n.geom
            && let Some(found) = find_with_transform_recursive(children, id, world_tf)
        {
            return Some(found);
        }
    }
    None
}

impl SceneTree {
    pub fn get(&self, id: &str) -> Option<&SceneNode> {
        find_node_recursive(&self.nodes, id)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut SceneNode> {
        find_node_mut_recursive(&mut self.nodes, id)
    }

    /// 递归查找节点并返回 `(节点引用, 累积世界变换)`。
    pub fn get_with_world_transform(&self, id: &str) -> Option<(&SceneNode, Transform2D)> {
        find_with_transform_recursive(&self.nodes, id, Transform2D::default())
            .map(|(node, _, world_tf)| (node, world_tf))
    }

    /// 递归查找节点并返回 `(节点引用, 父级累积变换, 节点累积世界变换)`。
    pub fn get_with_transforms(&self, id: &str) -> Option<(&SceneNode, Transform2D, Transform2D)> {
        find_with_transform_recursive(&self.nodes, id, Transform2D::default())
    }

    /// 按统一世界变换（含所有父级 `Group` 平移/旋转/缩放）解算节点指定拓扑端口的世界坐标。
    pub fn resolve_world_port(&self, id: &str, port: &str) -> Option<[f64; 3]> {
        let (node, _, world_tf) = self.get_with_transforms(id)?;
        let local = node_local_port(node, port)?;
        Some(world_tf.local_to_global_3d(local))
    }

    /// 按统一世界变换抽取节点的解析物理障碍物规格（供 `probe(kind="force", on=node)` 等角色桥复用）。
    pub fn resolve_world_obstacle(&self, id: &str) -> Option<SimObstacleSpec> {
        let (node, parent_tf, _) = self.get_with_transforms(id)?;
        node_to_world_obstacle(node, parent_tf)
    }
}

/// 沿 `path` 累积 `Group` 仿射变换，解析局部路径节点的拓扑端口世界坐标。
pub fn resolve_node_world_port(
    nodes: &[SceneNode],
    path: &[usize],
    port: &str,
) -> Option<[f64; 3]> {
    if path.is_empty() {
        return None;
    }
    let mut cur = nodes;
    let mut tf = Transform2D::default();
    for (depth, &idx) in path.iter().enumerate() {
        let node = cur.get(idx)?;
        tf = tf.compose(&node.transform);
        if depth + 1 == path.len() {
            let local = node_local_port(node, port)?;
            return Some(tf.local_to_global_3d(local));
        }
        match &node.geom {
            NodeGeom::Group { children } => cur = children,
            _ => return None,
        }
    }
    None
}

fn node_local_bbox_2d(node: &SceneNode) -> Option<([f64; 2], [f64; 2])> {
    match &node.geom {
        NodeGeom::Rect { width, height, .. } => {
            let hw = width.abs() * 0.5;
            let hh = height.abs() * 0.5;
            Some(([-hw, -hh], [hw, hh]))
        }
        NodeGeom::Circle { radius, .. }
        | NodeGeom::Point { radius, .. }
        | NodeGeom::Sphere { radius } => {
            let r = radius.abs();
            Some(([-r, -r], [r, r]))
        }
        NodeGeom::Segment { p1, p2, .. } => Some((
            [p1[0].min(p2[0]), p1[1].min(p2[1])],
            [p1[0].max(p2[0]), p1[1].max(p2[1])],
        )),
        NodeGeom::Polygon { points, .. } | NodeGeom::Polyline { points, .. } => {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for p in points {
                if p[0].is_finite() && p[1].is_finite() {
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
            }
            (min_x.is_finite() && max_x.is_finite()).then_some(([min_x, min_y], [max_x, max_y]))
        }
        NodeGeom::Group { children } => {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for ch in children {
                if let Some((lo, hi)) = node_local_bbox_2d(ch) {
                    for corner in [
                        [lo[0], lo[1]],
                        [hi[0], lo[1]],
                        [hi[0], hi[1]],
                        [lo[0], hi[1]],
                    ] {
                        let g = ch.transform.local_to_global(corner);
                        min_x = min_x.min(g[0]);
                        max_x = max_x.max(g[0]);
                        min_y = min_y.min(g[1]);
                        max_y = max_y.max(g[1]);
                    }
                }
            }
            (min_x.is_finite() && max_x.is_finite()).then_some(([min_x, min_y], [max_x, max_y]))
        }
        _ => Some(([0.0, 0.0], [0.0, 0.0])),
    }
}

fn node_local_port(node: &SceneNode, port: &str) -> Option<[f64; 3]> {
    if matches!(
        &node.geom,
        NodeGeom::Circle { .. } | NodeGeom::Point { .. } | NodeGeom::Sphere { .. }
    ) {
        let r = match &node.geom {
            NodeGeom::Circle { radius, .. }
            | NodeGeom::Point { radius, .. }
            | NodeGeom::Sphere { radius } => radius.abs(),
            _ => 0.0,
        };
        let d = r * std::f64::consts::FRAC_1_SQRT_2;
        return match port {
            "center" | "c" => Some([0.0, 0.0, 0.0]),
            "top" | "n" => Some([0.0, r, 0.0]),
            "bottom" | "s" => Some([0.0, -r, 0.0]),
            "left" | "w" => Some([-r, 0.0, 0.0]),
            "right" | "e" => Some([r, 0.0, 0.0]),
            "top_left" | "nw" => Some([-d, d, 0.0]),
            "top_right" | "ne" => Some([d, d, 0.0]),
            "bottom_left" | "sw" => Some([-d, -d, 0.0]),
            "bottom_right" | "se" => Some([d, -d, 0.0]),
            _ => None,
        };
    }
    let (lo, hi) = node_local_bbox_2d(node)?;
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy = 0.5 * (lo[1] + hi[1]);
    match port {
        "center" | "c" => Some([cx, cy, 0.0]),
        "top" | "n" => Some([cx, hi[1], 0.0]),
        "bottom" | "s" => Some([cx, lo[1], 0.0]),
        "left" | "w" => Some([lo[0], cy, 0.0]),
        "right" | "e" => Some([hi[0], cy, 0.0]),
        "top_left" | "nw" => Some([lo[0], hi[1], 0.0]),
        "top_right" | "ne" => Some([hi[0], hi[1], 0.0]),
        "bottom_left" | "sw" => Some([lo[0], lo[1], 0.0]),
        "bottom_right" | "se" => Some([hi[0], lo[1], 0.0]),
        _ => None,
    }
}

/// 将任意节点（含父级 `Group` 仿射变换）统一映射为世界坐标下的解析障碍物规格。
pub fn node_to_world_obstacle(node: &SceneNode, parent_tf: Transform2D) -> Option<SimObstacleSpec> {
    let tf = parent_tf.compose(&node.transform);
    let scale = 0.5 * (tf.scale_x.abs() + tf.scale_y.abs());
    match &node.geom {
        NodeGeom::Circle { radius, .. } => Some(SimObstacleSpec::Circle {
            center: [tf.x, tf.y],
            radius: (radius.abs() * scale).max(1e-4),
        }),
        NodeGeom::Point { radius, .. } => Some(SimObstacleSpec::Circle {
            center: [tf.x, tf.y],
            radius: (radius.abs() * scale).max(0.08),
        }),
        NodeGeom::Rect { width, height, .. } => Some(SimObstacleSpec::Rect {
            center: [tf.x, tf.y],
            width: (width.abs() * tf.scale_x.abs()).max(1e-4),
            height: (height.abs() * tf.scale_y.abs()).max(1e-4),
            rot: tf.rot_deg.to_radians(),
        }),
        NodeGeom::Polygon { points, .. } if points.len() >= 3 => {
            let pts = points
                .iter()
                .map(|p| tf.local_to_global([p[0], p[1]]))
                .collect();
            Some(SimObstacleSpec::Polygon { points: pts })
        }
        NodeGeom::Segment { p1, p2, width, .. } => {
            let a = tf.local_to_global([p1[0], p1[1]]);
            let b = tf.local_to_global([p2[0], p2[1]]);
            Some(SimObstacleSpec::Segment {
                a,
                b,
                thickness: (width * 0.03 * scale).clamp(0.06, 0.35),
            })
        }
        NodeGeom::Sphere { radius } => Some(SimObstacleSpec::Sphere {
            center: [tf.x, tf.y, tf.z],
            radius: (radius.abs() * scale).max(1e-4),
        }),
        NodeGeom::Box3D { size: [w, h, d] } => Some(SimObstacleSpec::Box3D {
            center: [tf.x, tf.y, tf.z],
            size: [
                (w.abs() * tf.scale_x.abs()).max(1e-4),
                (h.abs() * tf.scale_y.abs()).max(1e-4),
                (d.abs() * scale).max(1e-4),
            ],
        }),
        NodeGeom::Cylinder {
            base1,
            base2,
            radius,
        } => Some(SimObstacleSpec::Cylinder {
            base1: tf.local_to_global_3d(*base1),
            base2: tf.local_to_global_3d(*base2),
            radius: (radius.abs() * scale).max(1e-4),
        }),
        NodeGeom::Plane { p1, p2, p3 } => {
            let w1 = tf.local_to_global_3d(*p1);
            let w2 = tf.local_to_global_3d(*p2);
            let w3 = tf.local_to_global_3d(*p3);
            let e1 = [w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2]];
            let e2 = [w3[0] - w1[0], w3[1] - w1[1], w3[2] - w1[2]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-9);
            Some(SimObstacleSpec::Plane {
                origin: w1,
                normal: [nx / len, ny / len, nz / len],
                thickness: 0.08,
            })
        }
        NodeGeom::Group { children } => {
            let mut sub: Vec<SimObstacleSpec> = children
                .iter()
                .filter_map(|c| node_to_world_obstacle(c, tf))
                .collect();
            if sub.is_empty() {
                return None;
            }
            if sub.len() == 1 {
                return sub.pop();
            }
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for o in &sub {
                match o {
                    SimObstacleSpec::Circle { center, radius } => {
                        min_x = min_x.min(center[0] - radius);
                        max_x = max_x.max(center[0] + radius);
                        min_y = min_y.min(center[1] - radius);
                        max_y = max_y.max(center[1] + radius);
                    }
                    SimObstacleSpec::Rect {
                        center,
                        width,
                        height,
                        rot,
                    } => {
                        let (sr, cr) = rot.sin_cos();
                        let hx = 0.5 * (width * cr.abs() + height * sr.abs());
                        let hy = 0.5 * (width * sr.abs() + height * cr.abs());
                        min_x = min_x.min(center[0] - hx);
                        max_x = max_x.max(center[0] + hx);
                        min_y = min_y.min(center[1] - hy);
                        max_y = max_y.max(center[1] + hy);
                    }
                    SimObstacleSpec::Polygon { points } => {
                        for p in points {
                            min_x = min_x.min(p[0]);
                            max_x = max_x.max(p[0]);
                            min_y = min_y.min(p[1]);
                            max_y = max_y.max(p[1]);
                        }
                    }
                    SimObstacleSpec::Segment { a, b, thickness } => {
                        let hr = thickness * 0.5;
                        min_x = min_x.min(a[0].min(b[0]) - hr);
                        max_x = max_x.max(a[0].max(b[0]) + hr);
                        min_y = min_y.min(a[1].min(b[1]) - hr);
                        max_y = max_y.max(a[1].max(b[1]) + hr);
                    }
                    SimObstacleSpec::Sphere { center, radius } => {
                        min_x = min_x.min(center[0] - radius);
                        max_x = max_x.max(center[0] + radius);
                        min_y = min_y.min(center[1] - radius);
                        max_y = max_y.max(center[1] + radius);
                    }
                    SimObstacleSpec::Box3D { center, size } => {
                        min_x = min_x.min(center[0] - size[0] * 0.5);
                        max_x = max_x.max(center[0] + size[0] * 0.5);
                        min_y = min_y.min(center[1] - size[1] * 0.5);
                        max_y = max_y.max(center[1] + size[1] * 0.5);
                    }
                    SimObstacleSpec::Cylinder {
                        base1,
                        base2,
                        radius,
                    } => {
                        min_x = min_x.min(base1[0].min(base2[0]) - radius);
                        max_x = max_x.max(base1[0].max(base2[0]) + radius);
                        min_y = min_y.min(base1[1].min(base2[1]) - radius);
                        max_y = max_y.max(base1[1].max(base2[1]) + radius);
                    }
                    SimObstacleSpec::Plane { origin, .. } => {
                        min_x = min_x.min(origin[0] - 0.1);
                        max_x = max_x.max(origin[0] + 0.1);
                        min_y = min_y.min(origin[1] - 0.1);
                        max_y = max_y.max(origin[1] + 0.1);
                    }
                }
            }
            Some(SimObstacleSpec::Rect {
                center: [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)],
                width: (max_x - min_x).max(0.05),
                height: (max_y - min_y).max(0.05),
                rot: 0.0,
            })
        }
        _ => None,
    }
}

// =============================================================================
// M1 场景级 ODE 演化核与只读探针遥测契约
// =============================================================================

/// 0D 动力系统演化模式：连续常微分方程（f64 自适应 RK45）或离散步进（支持 `s.rand()` 且永不自动子步）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemStepMode {
    RateRk45,
    DiscreteStep,
}

/// 单个 0D 动力系统状态变量声明（`sc.system_state(init={...}, ...)`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemStateVarSpec {
    pub name: String,
    pub init: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// 若与同场景 `sc.state` 同名，自动记录该场景状态键，实现拖拽接管与演化回写双向同步。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_scene_key: Option<String>,
}

/// 场景级 0D 动力系统状态机声明（`sc.system_state(init=..., rate=...|step=..., params=..., bounds=...)`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemStateSpec {
    pub state_id: String,
    pub scene_id: String,
    pub vars: Vec<SystemStateVarSpec>,
    pub param_names: Vec<String>,
    pub initial_params: Vec<f64>,
    pub mode: SystemStepMode,
    /// 连续模式：模型时间速率（`speed * dt_wall`）；离散模式：单步物理时间增量 `dt`。
    pub dt: f64,
    pub speed: f64,
    pub reset_token: i64,
}

/// 单个测量的只读遥测读数（1 帧延迟 DAG 旁路注入 `__render_<v>`，携带 `(frame_seq, sim_epoch, sim_time)` 对齐时间戳，禁止回写 `state`）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryReading {
    pub val: f64,
    pub vec: [f64; 2],
    pub pts: Vec<[f64; 2]>,
    #[serde(default)]
    pub frame_seq: u64,
    #[serde(default)]
    pub sim_epoch: u64,
    #[serde(default)]
    pub sim_time: f64,
}

/// 单个刚体在当前帧的只读物理状态快照（供视图表达式 `mech[block].x / vx / fx / tau` 与 `.measure` 消费）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BodyTelemetryReading {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub rot: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub omega: f64,
    pub fx: f64,
    pub fy: f64,
    pub fz: f64,
    pub tau: f64,
}

/// 整场共享的只读遥测快照（按 `probe_id` 索引探针读数，按 `(body_state_id, body_id)` 索引刚体状态）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SceneTelemetry {
    pub probes: std::collections::HashMap<String, TelemetryReading>,
    #[serde(default)]
    pub bodies:
        std::collections::HashMap<String, std::collections::HashMap<String, BodyTelemetryReading>>,
    #[serde(default)]
    pub scalars: std::collections::HashMap<String, std::collections::HashMap<String, f64>>,
}

/// 宿主与 PDF 双引擎共用的统一文档块锚点定位协议。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlockLocator {
    pub block_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_range: Option<[u32; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_snapshot: Option<ModelState>,
}

// =============================================================================
// TeX 排版原语协议
// =============================================================================

/// TeX 路径绘制指令（M / L / Q / C / Z）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TexPathCmd {
    pub op: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y1: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y2: Option<f64>,
}

/// TeX 排版输出中的单个绘制原语（glyph / line / rect / path）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TexLayoutItem {
    #[serde(rename = "type")]
    pub kind: String,
    pub x: f64,
    pub y: f64,
    pub color: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_code: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thickness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commands: Option<Vec<TexPathCmd>>,
}

/// TeX 公式排版结果（结构化原语与 em 单位包围盒）。
///
/// 坐标系契约（由 `ratex-layout` 定义并在 `tutorlang-tex` 单测中守护）：
/// - 原点 `(0, 0)` 位于公式包围盒**左上角**（单位 em）；
/// - `+X` 向右，`+Y` 向下；
/// - 数学基线在 `y = height`，底边在 `y = total_height = height + depth`；
/// - 所有 `items`（`glyph` / `line` / `rect` / `path`）均使用此同一坐标系。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TexLayoutResult {
    pub valid: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    pub total_height: f64,
    pub items: Vec<TexLayoutItem>,
}

/// 公式中 `\span{name}{expr}` 的子包围盒（em 单位，与 `TexLayoutResult` 同坐标系）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TexPartBox {
    pub name: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// 一次性编译并缓存的不可变公式产物（布局高度、渲染与 `\part` 锚点共享同一数据源）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CompiledFormula {
    pub raw_tex: String,
    pub cleaned_tex: String,
    pub display: bool,
    pub layout: TexLayoutResult,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<TexPartBox>,
}

impl CompiledFormula {
    /// 计算给定字号下（含上下安全留白）的画布推荐像素高度，确保分式与根号不被裁切。
    pub fn pixel_height(&self, font_px: f32) -> f32 {
        if !self.layout.valid || self.layout.total_height <= 0.0 {
            return (font_px * 1.9).max(38.0);
        }
        let pad = (font_px * 0.7).max(14.0);
        ((self.layout.total_height as f32 * font_px) + pad).max(38.0)
    }

    /// 计算给定字号下（含左右安全留白）的画布推荐像素宽度。
    pub fn pixel_width(&self, font_px: f32) -> f32 {
        if !self.layout.valid || self.layout.width <= 0.0 {
            return (self.cleaned_tex.chars().count().max(1) as f32 * font_px * 0.6).max(40.0);
        }
        (self.layout.width as f32 * font_px) + 16.0
    }
}
