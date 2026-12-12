use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::{
    BodyCouplingRef, BodyDeclSpec, BodyStaticSolidSpec, FieldRegionSpec, FieldSolidSpec,
    GraphEdgeSpec, GraphNodeSpec, JointDeclSpec, MeasureReduceKind, SimMatterFill,
    SimMatterMembrane, SimMatterSpecies, SimObstacleSpec,
};

/// 网格外边界条件（与 `tutorlang_starlark::EdgeMode` 一一对应）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanEdgeMode {
    #[default]
    Clamp,
    Periodic,
    Dirichlet {
        value: f64,
    },
}

/// 统一时间积分格式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanIntegrator {
    Step,
    Euler,
    #[default]
    Rk2,
    Rk45,
}

/// 外生输入声明（`sc.input(init, ...)`）：同时承载数值热更新槽与非数值 UI 状态。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InputDeclSpec {
    pub input_id: String,
    pub scene_id: String,
    pub init: JsonValue,
    /// 若初值为有限数值，登记为可热更新数值输入槽；非数值（`str`/`bool`/`list`）为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_init: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// 空间拓扑载体（`domain.*`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DomainDeclSpec {
    Scalar,
    /// 统一默认格心布局、逐轴物理格距 `h_i = (bounds_max[i] - bounds_min[i]) / dims[i]`、2D 单位厚度。
    Grid {
        dims: [u32; 3],
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
        #[serde(default)]
        default_edge: PlanEdgeMode,
        #[serde(default)]
        regions: Vec<FieldRegionSpec>,
        #[serde(default)]
        solids: Vec<FieldSolidSpec>,
    },
    Points {
        count: u32,
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spawn_min: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        spawn_max: Option<[f64; 3]>,
        is_3d: bool,
        species: Vec<SimMatterSpecies>,
        /// 初值温度（仅用于初始化速度分布，不开启热浴；持续热浴需显式挂 `rule.thermostat`）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        init_temp: Option<f64>,
        #[serde(default = "default_points_seed")]
        seed: u64,
        #[serde(default)]
        fills: Vec<SimMatterFill>,
        #[serde(default)]
        solids: Vec<FieldSolidSpec>,
        #[serde(default)]
        membranes: Vec<SimMatterMembrane>,
        #[serde(default = "default_one_f64")]
        restitution: f64,
    },
    Bodies {
        bodies: Vec<BodyDeclSpec>,
        #[serde(default)]
        solids: Vec<BodyStaticSolidSpec>,
        is_3d: bool,
    },
    Graph {
        nodes: Vec<GraphNodeSpec>,
        edges: Vec<GraphEdgeSpec>,
        directed: bool,
        is_3d: bool,
    },
}

fn default_points_seed() -> u64 {
    0x517C_C1B7_2722_0A95
}

impl DomainDeclSpec {
    /// 网格逐轴物理格距 `(hx, hy, hz)`（非网格返回 `(1, 1, 1)`）。
    pub fn grid_spacings(&self) -> [f64; 3] {
        match self {
            Self::Grid {
                dims,
                bounds_min,
                bounds_max,
                ..
            } => {
                let hx = (bounds_max[0] - bounds_min[0]) / f64::from(dims[0].max(1));
                let hy = (bounds_max[1] - bounds_min[1]) / f64::from(dims[1].max(1));
                let hz = if dims[2] > 1 {
                    (bounds_max[2] - bounds_min[2]) / f64::from(dims[2])
                } else {
                    1.0
                };
                [hx, hy, hz]
            }
            _ => [1.0, 1.0, 1.0],
        }
    }

    /// 单格物理面积/体积 `\Delta V = hx * hy * hz`（2D 单位厚度 `hz = 1`）。
    pub fn cell_volume(&self) -> f64 {
        let [hx, hy, hz] = self.grid_spacings();
        hx * hy * hz
    }
}

/// 状态通道维度类型。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKindSpec {
    #[default]
    Scalar,
    Vec2,
    Vec3,
}

impl ChannelKindSpec {
    pub const fn arity(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
        }
    }
}

/// 通道写权限（`unknown(0.0)` 仅供约束求解器独占写，外部规则写它在安装期报错）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelWritePolicy {
    #[default]
    Normal,
    SolverUnknown,
}

/// 单个状态通道声明。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateChannelDecl {
    pub name: String,
    #[serde(default)]
    pub kind: ChannelKindSpec,
    #[serde(default)]
    pub write_policy: ChannelWritePolicy,
    /// 常数初值（标量 1 项，Vec2 2 项，Vec3 3 项）。
    pub init_values: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_mode: Option<PlanEdgeMode>,
    /// 是否由空间初值函数 `lambda g: ...` 填充（编译后的 SSA 存放在 `CompiledScenePlan`）。
    #[serde(default)]
    pub has_init_fn: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<[Option<f64>; 2]>,
    /// 图状态专用：区分边通道（`true`）与节点通道（`false`）。
    #[serde(default)]
    pub is_edge_channel: bool,
}

/// 内生自由度状态声明（`sc.state(domain.*, ...)`，零演化逻辑）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimStateDeclSpec {
    pub state_id: String,
    pub scene_id: String,
    pub domain: DomainDeclSpec,
    pub channels: Vec<StateChannelDecl>,
}

/// 双边守恒交换端点视图（懂得如何收付能量/标量并维持守恒）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EnergyEndpointSpec {
    /// 粒子动能账本（`kB=1, T = 2K/d`，按实际写回速度复算动能差）。
    KineticEnergy { state_id: String },
    /// 连续网格热能账本（`C_cell = cv_density * dV > 0`）。
    ThermalEnergy {
        state_id: String,
        channel: String,
        cv_density: f64,
    },
    /// 通用标量通道守恒账本。
    ScalarChannel {
        state_id: String,
        channel: String,
        capacity: f64,
    },
}

/// 交换空间定位越界策略（默认 `None`：域外粒子无匹配）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExchangeOobMode {
    #[default]
    None,
    Clamp,
    Periodic,
}

/// 双边守恒交换定位算子。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExchangeLocateSpec {
    CellAt {
        grid_state_id: String,
        points_state_id: String,
        #[serde(default)]
        oob_mode: ExchangeOobMode,
    },
    Identity,
}

/// 接触规则目标对象（动刚体或静态几何障碍）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContactTargetSpec {
    Body(BodyCouplingRef),
    StaticObstacle(SimObstacleSpec),
}

/// 流体边界表面牵引力模型。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TractionModelSpec {
    /// 纯法向压力载荷 `-p n`。
    PressureLoad,
    /// 完整牛顿流体法向+切向黏性牵引 `[-pI + mu(grad u + grad u^T)] n`。
    Newtonian {
        mu: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mu_input: Option<String>,
    },
}

/// 不可压流体边界声明（同时驱动投影前壁速掩码与投影后力矩积分）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FluidBoundarySpec {
    Inlet {
        side: String,
        velocity: [f64; 3],
        #[serde(default)]
        input_vel: [Option<String>; 3],
    },
    NoSlipStatic {
        obstacle: SimObstacleSpec,
    },
    NoSlipBody {
        body: BodyCouplingRef,
        traction: TractionModelSpec,
    },
}

/// 不可压流体预测阶段子算子。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FluidPredictOpSpec {
    Diffuse {
        nu: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        nu_input: Option<String>,
    },
    Advect {
        #[serde(default = "default_advect_damping")]
        damping: f64,
    },
    VorticityConfinement {
        strength: f64,
    },
}

fn default_advect_damping() -> f64 {
    1.0
}

/// 物理力规则种类（粒子/刚体适配器保证只做一次 `F/m` 与一次位置推进）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ForceRuleKind {
    Mie {
        eps_mat: Vec<f64>,
    },
    Gravity {
        g: [f64; 3],
        #[serde(default)]
        input_g: [Option<String>; 3],
    },
    Coulomb {
        k: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        k_input: Option<String>,
    },
    GravConst {
        g: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        g_input: Option<String>,
    },
    /// 可编程 SSA 力公式（返回 `(fx, fy[, fz])`，支持跨场 `em.E.sample(i.pos)`）。
    SymForce,
}

/// 场景级纯规则声明（全部由 `ScenePlanSpec` 持有，构造无副作用）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RuleDeclSpec {
    Rate {
        rule_id: String,
        target_state_id: String,
        target_channels: Vec<String>,
        #[serde(default)]
        integrator: PlanIntegrator,
        #[serde(default = "default_one_substep")]
        substeps: u32,
    },
    Step {
        rule_id: String,
        target_state_id: String,
        target_channels: Vec<String>,
        #[serde(default = "default_one_substep")]
        substeps: u32,
    },
    Force {
        rule_id: String,
        target_state_id: String,
        force: ForceRuleKind,
    },
    Thermostat {
        rule_id: String,
        target_state_id: String,
        temp: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        temp_input: Option<String>,
        #[serde(default = "default_thermostat_rate")]
        rate: f64,
    },
    Exchange {
        rule_id: String,
        src: EnergyEndpointSpec,
        dst: EnergyEndpointSpec,
        locate: ExchangeLocateSpec,
        /// 默认线性通量系数（若 `has_power_expr` 为 `true` 则由编译期 SSA 功率公式求值）。
        #[serde(default = "default_exchange_coeff")]
        coeff: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coeff_input: Option<String>,
        #[serde(default)]
        has_power_expr: bool,
    },
    Contact {
        rule_id: String,
        event_id: String,
        a_state_id: String,
        b_target: ContactTargetSpec,
        #[serde(default = "default_restitution")]
        restitution: f64,
    },
    SurfaceLoad {
        rule_id: String,
        field_state_id: String,
        body: BodyCouplingRef,
        #[serde(default)]
        pin_values: Vec<(String, f64)>,
        #[serde(default = "default_sample_offset_cells")]
        sample_offset_cells: f64,
        #[serde(default = "default_one_f64")]
        scale: f64,
    },
    Incompressible {
        rule_id: String,
        field_state_id: String,
        vel_channel: String,
        pressure_channel: String,
        #[serde(default = "default_one_f64")]
        density: f64,
        #[serde(default = "default_proj_iters")]
        iters: u32,
        predict_ops: Vec<FluidPredictOpSpec>,
        boundaries: Vec<FluidBoundarySpec>,
        #[serde(default)]
        advect_scalars: Vec<(String, f64)>,
    },
    RigidDynamics {
        rule_id: String,
        body_state_id: String,
        #[serde(default)]
        joints: Vec<JointDeclSpec>,
        #[serde(default = "default_one_substep")]
        substeps: u32,
    },
}

fn default_one_substep() -> u32 {
    1
}
fn default_thermostat_rate() -> f64 {
    6.0
}
fn default_exchange_coeff() -> f64 {
    1.0
}
fn default_restitution() -> f64 {
    1.0
}
fn default_sample_offset_cells() -> f64 {
    1.45
}
fn default_one_f64() -> f64 {
    1.0
}
fn default_proj_iters() -> u32 {
    32
}

impl RuleDeclSpec {
    pub fn rule_id(&self) -> &str {
        match self {
            Self::Rate { rule_id, .. }
            | Self::Step { rule_id, .. }
            | Self::Force { rule_id, .. }
            | Self::Thermostat { rule_id, .. }
            | Self::Exchange { rule_id, .. }
            | Self::Contact { rule_id, .. }
            | Self::SurfaceLoad { rule_id, .. }
            | Self::Incompressible { rule_id, .. }
            | Self::RigidDynamics { rule_id, .. } => rule_id,
        }
    }
}

/// 推进计划拓扑树（显式区分并发求和 `Group` 与一阶 Lie 算子分裂 `Split`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanNodeSpec {
    Rule {
        rule_id: String,
    },
    Group {
        children: Vec<PlanNodeSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        integrator: Option<PlanIntegrator>,
    },
    Split {
        children: Vec<PlanNodeSpec>,
    },
    Substep {
        count: u32,
        child: Box<PlanNodeSpec>,
    },
}

/// 测量源（支持状态通道观测与具名接触事件账本观测）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanMeasureSource {
    State { state_id: String },
    ContactEvent { event_id: String },
}

/// 统一场景级测量声明（多 probe 可共读同一状态或同一 `ContactEvent`）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanMeasureSpec {
    pub measure_id: String,
    pub scene_id: String,
    pub source: PlanMeasureSource,
    pub expr: String,
    pub reduce: MeasureReduceKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<[f64; 3]>,
    #[serde(default)]
    pub history: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vs_expr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ema: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_obstacle: Option<SimObstacleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_node_id: Option<String>,
    #[serde(default)]
    pub samples: u32,
    #[serde(default)]
    pub swap_xy: bool,
}

/// 场景级唯一可序列化仿真计划 IR。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScenePlanSpec {
    pub scene_id: String,
    pub dt: f64,
    #[serde(default)]
    pub inputs: Vec<InputDeclSpec>,
    #[serde(default)]
    pub states: Vec<SimStateDeclSpec>,
    #[serde(default)]
    pub rules: Vec<RuleDeclSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlanNodeSpec>,
    #[serde(default)]
    pub measures: Vec<PlanMeasureSpec>,
}
