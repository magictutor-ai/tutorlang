use anyhow::{Result, bail};

use crate::sym_field::{
    CompiledSymRule, EdgeMode, RuleIntegrator, SymBinaryOp, SymCmpOp, SymExtResource,
    SymNeighborOp, SymOp, SymUnaryOp,
};

/// 跨状态外部读取/世界坐标采样接口（供 `SymOp::ReadExt` 与 `SymOp::SampleExt` 统一调用，零静默归零）。
pub trait SymExtProvider {
    fn read_ext(&self, res: &SymExtResource, layer: u8) -> Result<f64>;
    fn sample_ext(&self, res: &SymExtResource, wx: f64, wy: f64, wz: f64, layer: u8)
    -> Result<f64>;
}

/// 默认无外部状态提供器：遇到 `ReadExt` / `SampleExt` 立即返回编译/运行时错误，严禁静默返回 `0.0`。
pub struct NoExtProvider;

impl SymExtProvider for NoExtProvider {
    fn read_ext(&self, res: &SymExtResource, layer: u8) -> Result<f64> {
        bail!(
            "当前求值上下文未绑定外部状态提供器，无法读取 `{}.{}` (layer={layer})",
            res.state_id,
            res.channel_name
        )
    }

    fn sample_ext(
        &self,
        res: &SymExtResource,
        _wx: f64,
        _wy: f64,
        _wz: f64,
        layer: u8,
    ) -> Result<f64> {
        bail!(
            "当前求值上下文未绑定外部场采样器，无法采样 `{}.{}` (layer={layer})",
            res.state_id,
            res.channel_name
        )
    }
}

/// 与 WGSL `hash01_u32` 逐位一致的 32 位哈希，保证网格场 `s.rand()`/`s.noise()` CPU/GPU 严格对齐。
#[inline]
pub fn hash01_u32(a: u32, b: u32, c: u32) -> f32 {
    let mut h: u32 =
        a.wrapping_mul(0x9E37_79B9) ^ b.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35);
    h = (h ^ (h >> 16)).wrapping_mul(0x7FEB_352D);
    h = (h ^ (h >> 15)).wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    ((h >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// 确定性 splitmix64 哈希，输出 `[0, 1)`，用于 0D 系统 `rand`。
#[inline]
pub fn hash01(a: u64, b: u64, c: u64) -> f64 {
    let mut z = a
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(c.wrapping_mul(0x1656_67B1_9E37_79F9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// 严格整数快速幂（保留负底数符号，支持负指数）。
#[inline]
pub fn powi_f64(mut base: f64, exp: i32) -> f64 {
    if exp == 0 {
        return 1.0;
    }
    let neg = exp < 0;
    let mut e = exp.unsigned_abs();
    let mut acc = 1.0_f64;
    while e > 0 {
        if (e & 1) == 1 {
            acc *= base;
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    if neg { 1.0 / acc } else { acc }
}

#[inline]
pub fn powi_f32(mut base: f32, exp: i32) -> f32 {
    if exp == 0 {
        return 1.0;
    }
    let neg = exp < 0;
    let mut e = exp.unsigned_abs();
    let mut acc = 1.0_f32;
    while e > 0 {
        if (e & 1) == 1 {
            acc *= base;
        }
        e >>= 1;
        if e > 0 {
            base *= base;
        }
    }
    if neg { 1.0 / acc } else { acc }
}

/// 0D 动力系统单次求值（严格 `f64` 精度，用于 `sc.system_state` 的 RK45 / Euler / Step）。
///
/// `state` 按 `rule.channel_names` 排列；`params` 仅覆写 `consts_f64[0..rule.param_names.len().min(params.len())]`。
pub fn eval_sym_system_f64(
    rule: &CompiledSymRule,
    state: &[f64],
    params: &[f64],
    t: f64,
    dt: f64,
    step_seq: u64,
    out: &mut [f64],
) -> Result<()> {
    eval_sym_system_f64_ext(rule, state, params, t, dt, step_seq, &NoExtProvider, out)
}

/// 0D 动力系统单次求值（带外部状态提供器，支持同组耦合 ODE 互读与跨状态采样）。
#[allow(clippy::too_many_arguments)]
pub fn eval_sym_system_f64_ext(
    rule: &CompiledSymRule,
    state: &[f64],
    params: &[f64],
    t: f64,
    dt: f64,
    step_seq: u64,
    ext: &dyn SymExtProvider,
    out: &mut [f64],
) -> Result<()> {
    if state.len() != rule.channel_names.len() || out.len() != rule.update_ids.len() {
        bail!("eval_sym_system_f64: 状态或输出槽长度不匹配");
    }
    let mut vals = vec![0.0_f64; rule.nodes.len()];
    for (idx, op) in rule.nodes.iter().enumerate() {
        vals[idx] = match *op {
            SymOp::CoordX | SymOp::CoordY | SymOp::CoordZ => 0.0,
            SymOp::GridI | SymOp::GridJ | SymOp::GridK => 0.0,
            SymOp::GridNx | SymOp::GridNy | SymOp::GridNz => 1.0,
            SymOp::GridDx | SymOp::GridDy | SymOp::GridDz => 1.0,
            SymOp::Edge | SymOp::Edist => 0.0,
            SymOp::Time => t,
            SymOp::Dt => dt,
            SymOp::Const(ci) => rule.resolve_const_f64(params, ci),
            SymOp::Param(pi) => rule.resolve_param_f64(params, pi),
            SymOp::ReadExt {
                resource_slot,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("ReadExt 资源槽 {resource_slot} 越界"))?;
                ext.read_ext(res, layer)?
            }
            SymOp::SampleExt {
                resource_slot,
                wx,
                wy,
                wz,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("SampleExt 资源槽 {resource_slot} 越界"))?;
                let xv = vals[wx as usize];
                let yv = vals[wy as usize];
                let zv = wz.map(|z| vals[z as usize]).unwrap_or(0.0);
                ext.sample_ext(res, xv, yv, zv, layer)?
            }
            SymOp::Channel(k) => state.get(k as usize).copied().unwrap_or(0.0),
            SymOp::Neighbor(_, _) | SymOp::ChannelAt { .. } | SymOp::SampleWorld { .. } => {
                bail!("0D 动力系统不允许使用网格邻域/平移/采样算子")
            }
            SymOp::Noise(seed_id) => hash01(0, 0, vals[seed_id as usize] as i64 as u64),
            SymOp::Rand(slot) => hash01(step_seq, u64::from(slot), 0x517C_C1B7),
            SymOp::GraphDegree(_)
            | SymOp::GraphNeighborChannel(_)
            | SymOp::GraphEdgeChannel(_)
            | SymOp::GraphReduce { .. }
            | SymOp::PartSelf(_)
            | SymOp::PartNb(_)
            | SymOp::PartReduce { .. } => bail!("0D 动力系统不允许使用图/粒子归约算子"),
            SymOp::PowI(a, n) => powi_f64(vals[a as usize], n),
            SymOp::Unary(uop, a) => eval_unary_f64(uop, vals[a as usize]),
            SymOp::Binary(bop, a, b) => eval_binary_f64(bop, vals[a as usize], vals[b as usize]),
            SymOp::Cmp(cop, a, b) => eval_cmp_f64(cop, vals[a as usize], vals[b as usize]),
            SymOp::Clip(a, lo, hi) => vals[a as usize]
                .max(vals[lo as usize])
                .min(vals[hi as usize]),
            // 严格急求值语义（与 WGSL select 对齐）
            SymOp::Where(c, x, y) => {
                if vals[c as usize] != 0.0 {
                    vals[x as usize]
                } else {
                    vals[y as usize]
                }
            }
        };
    }
    for (k, uid) in rule.update_ids.iter().enumerate() {
        out[k] = match uid {
            Some(id) => {
                let v = vals[*id as usize];
                if !v.is_finite() {
                    bail!(
                        "通道 `{}` 在 t={t:.6} 求值出现非有限数 ({v})，请检查定义域（如负数开方/对数/除零）或步长",
                        rule.channel_names[k]
                    );
                }
                v
            }
            None => 0.0,
        };
    }
    Ok(())
}

/// 统一 `f64` 标量 SSA 求值器（支持跨状态 `SymExtProvider`）。
#[allow(clippy::too_many_arguments)]
pub fn eval_sym_scalar_f64_ext(
    rule: &CompiledSymRule,
    channels: &[f64],
    params: &[f64],
    coords: [f64; 3],
    t: f64,
    vals: &mut Vec<f64>,
    ext: &dyn SymExtProvider,
) -> Result<f64> {
    let n = rule.nodes.len();
    if vals.len() < n {
        vals.resize(n, 0.0);
    }
    for (idx, op) in rule.nodes.iter().enumerate() {
        vals[idx] = match *op {
            SymOp::CoordX => coords[0],
            SymOp::CoordY => coords[1],
            SymOp::CoordZ => coords[2],
            SymOp::GridI | SymOp::GridJ | SymOp::GridK => 0.0,
            SymOp::GridNx | SymOp::GridNy | SymOp::GridNz => 1.0,
            SymOp::GridDx | SymOp::GridDy | SymOp::GridDz => 1.0,
            SymOp::Edge | SymOp::Edist => 0.0,
            SymOp::Time => t,
            SymOp::Dt => 0.0,
            SymOp::Const(ci) => rule.resolve_const_f64(params, ci),
            SymOp::Param(pi) => rule.resolve_param_f64(params, pi),
            SymOp::ReadExt {
                resource_slot,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("ReadExt 越界 slot={resource_slot}"))?;
                ext.read_ext(res, layer)?
            }
            SymOp::SampleExt {
                resource_slot,
                wx,
                wy,
                wz,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("SampleExt 越界 slot={resource_slot}"))?;
                let sx = vals[wx as usize];
                let sy = vals[wy as usize];
                let sz = wz.map(|z_id| vals[z_id as usize]).unwrap_or(coords[2]);
                ext.sample_ext(res, sx, sy, sz, layer)?
            }
            SymOp::Channel(k) => channels.get(k as usize).copied().unwrap_or(0.0),
            SymOp::Neighbor(_, _)
            | SymOp::ChannelAt { .. }
            | SymOp::SampleWorld { .. }
            | SymOp::GraphDegree(_)
            | SymOp::GraphNeighborChannel(_)
            | SymOp::GraphEdgeChannel(_)
            | SymOp::GraphReduce { .. }
            | SymOp::PartSelf(_)
            | SymOp::PartNb(_)
            | SymOp::PartReduce { .. } => 0.0,
            SymOp::Noise(seed_id) => hash01(0, 0, vals[seed_id as usize] as i64 as u64),
            SymOp::Rand(slot) => hash01(0, u64::from(slot), 0x517C_C1B7),
            SymOp::PowI(a, e) => powi_f64(vals[a as usize], e),
            SymOp::Unary(uop, a) => eval_unary_f64(uop, vals[a as usize]),
            SymOp::Binary(bop, a, b) => eval_binary_f64(bop, vals[a as usize], vals[b as usize]),
            SymOp::Cmp(cop, a, b) => eval_cmp_f64(cop, vals[a as usize], vals[b as usize]),
            SymOp::Clip(a, lo, hi) => vals[a as usize]
                .max(vals[lo as usize])
                .min(vals[hi as usize]),
            SymOp::Where(c, x, y) => {
                if vals[c as usize] != 0.0 {
                    vals[x as usize]
                } else {
                    vals[y as usize]
                }
            }
        };
    }
    let out = rule
        .update_ids
        .first()
        .and_then(|u| *u)
        .map(|id| vals[id as usize])
        .unwrap_or(0.0);
    Ok(if out.is_finite() { out } else { 0.0 })
}

/// 统一 `f64` 标量 SSA 求值器（供 5 类状态载体的 `.measure(...)` 及静态场共享，零重复求值后端）。
///
/// 复用调用方传入的 `vals` 缓冲实现零堆分配逐点求值；非有限输出自动归零。
pub fn eval_sym_scalar_f64(
    rule: &CompiledSymRule,
    channels: &[f64],
    params: &[f64],
    coords: [f64; 3],
    t: f64,
    vals: &mut Vec<f64>,
) -> f64 {
    eval_sym_scalar_f64_ext(rule, channels, params, coords, t, vals, &NoExtProvider).unwrap_or(0.0)
}

/// 0D 动力系统推进 1 步（严格 `f64`；`Rk45` 采用 4 阶经典 RK4 固定子步或单步自适应 Dormand–Prince）。
pub fn step_sym_system_f64(
    rule: &CompiledSymRule,
    state: &mut [f64],
    params: &[f64],
    t: &mut f64,
    dt: f64,
    step_seq: &mut u64,
    integrator: RuleIntegrator,
    bounds: &[Option<[f64; 2]>],
) -> Result<()> {
    let n = state.len();
    let mut k1 = vec![0.0_f64; n];
    match integrator {
        RuleIntegrator::Step => {
            eval_sym_system_f64(rule, state, params, *t, dt, *step_seq, &mut k1)?;
            for i in 0..n {
                if rule.update_ids[i].is_some() {
                    state[i] = apply_bounds_f64(k1[i], bounds.get(i).copied().flatten());
                }
            }
        }
        RuleIntegrator::Euler => {
            eval_sym_system_f64(rule, state, params, *t, dt, *step_seq, &mut k1)?;
            for i in 0..n {
                if rule.update_ids[i].is_some() {
                    state[i] =
                        apply_bounds_f64(state[i] + dt * k1[i], bounds.get(i).copied().flatten());
                }
            }
        }
        RuleIntegrator::Rk2 => {
            let mut mid = state.to_vec();
            let mut k2 = vec![0.0_f64; n];
            eval_sym_system_f64(rule, state, params, *t, dt, *step_seq, &mut k1)?;
            for i in 0..n {
                if rule.update_ids[i].is_some() {
                    mid[i] = state[i] + 0.5 * dt * k1[i];
                }
            }
            eval_sym_system_f64(rule, &mid, params, *t + 0.5 * dt, dt, *step_seq, &mut k2)?;
            for i in 0..n {
                if rule.update_ids[i].is_some() {
                    state[i] =
                        apply_bounds_f64(state[i] + dt * k2[i], bounds.get(i).copied().flatten());
                }
            }
        }
        RuleIntegrator::Rk45 => {
            // 自适应 Dormand–Prince RK45(5,4)（f64，rtol=1e-8, atol=1e-10，支持大步长内自动细分）
            if dt.abs() > 0.0 {
                let target_t = *t + dt;
                let dir = dt.signum();
                let mut cur_t = *t;
                let mut h = dt;
                let mut tmp = vec![0.0_f64; n];
                let mut y_next = vec![0.0_f64; n];
                let mut k2 = vec![0.0_f64; n];
                let mut k3 = vec![0.0_f64; n];
                let mut k4 = vec![0.0_f64; n];
                let mut k5 = vec![0.0_f64; n];
                let mut k6 = vec![0.0_f64; n];
                let mut k7 = vec![0.0_f64; n];

                const RTOL: f64 = 1e-8;
                const ATOL: f64 = 1e-10;
                const MAX_SUBSTEPS: usize = 2048;

                let mut substeps = 0usize;
                while (target_t - cur_t) * dir > 1e-15 * dt.abs().max(1.0) {
                    substeps += 1;
                    if substeps > MAX_SUBSTEPS {
                        bail!("RK45 自适应步数超过上限 {MAX_SUBSTEPS}，系统可能刚性过强或发生发散");
                    }
                    let rem = target_t - cur_t;
                    if h.abs() > rem.abs() {
                        h = rem;
                    }

                    eval_sym_system_f64(rule, state, params, cur_t, h, *step_seq, &mut k1)?;

                    let min_h = 1e-12 * dt.abs().max(1.0);
                    let mut trial_ok = true;
                    let mut last_err: Option<anyhow::Error> = None;

                    for i in 0..n {
                        tmp[i] = if rule.update_ids[i].is_some() {
                            state[i] + h * (1.0 / 5.0) * k1[i]
                        } else {
                            state[i]
                        };
                    }
                    if let Err(e) = eval_sym_system_f64(
                        rule,
                        &tmp,
                        params,
                        cur_t + h * (1.0 / 5.0),
                        h,
                        *step_seq,
                        &mut k2,
                    ) {
                        trial_ok = false;
                        last_err = Some(e);
                    }

                    if trial_ok {
                        for i in 0..n {
                            tmp[i] = if rule.update_ids[i].is_some() {
                                state[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i])
                            } else {
                                state[i]
                            };
                        }
                        if let Err(e) = eval_sym_system_f64(
                            rule,
                            &tmp,
                            params,
                            cur_t + h * (3.0 / 10.0),
                            h,
                            *step_seq,
                            &mut k3,
                        ) {
                            trial_ok = false;
                            last_err = Some(e);
                        }
                    }

                    if trial_ok {
                        for i in 0..n {
                            tmp[i] = if rule.update_ids[i].is_some() {
                                state[i]
                                    + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i]
                                        + (32.0 / 9.0) * k3[i])
                            } else {
                                state[i]
                            };
                        }
                        if let Err(e) = eval_sym_system_f64(
                            rule,
                            &tmp,
                            params,
                            cur_t + h * (4.0 / 5.0),
                            h,
                            *step_seq,
                            &mut k4,
                        ) {
                            trial_ok = false;
                            last_err = Some(e);
                        }
                    }

                    if trial_ok {
                        for i in 0..n {
                            tmp[i] = if rule.update_ids[i].is_some() {
                                state[i]
                                    + h * ((19372.0 / 6561.0) * k1[i] - (25360.0 / 2187.0) * k2[i]
                                        + (64448.0 / 6561.0) * k3[i]
                                        - (212.0 / 729.0) * k4[i])
                            } else {
                                state[i]
                            };
                        }
                        if let Err(e) = eval_sym_system_f64(
                            rule,
                            &tmp,
                            params,
                            cur_t + h * (8.0 / 9.0),
                            h,
                            *step_seq,
                            &mut k5,
                        ) {
                            trial_ok = false;
                            last_err = Some(e);
                        }
                    }

                    if trial_ok {
                        for i in 0..n {
                            tmp[i] = if rule.update_ids[i].is_some() {
                                state[i]
                                    + h * ((9017.0 / 3168.0) * k1[i] - (355.0 / 33.0) * k2[i]
                                        + (46732.0 / 5247.0) * k3[i]
                                        + (49.0 / 176.0) * k4[i]
                                        - (5103.0 / 18656.0) * k5[i])
                            } else {
                                state[i]
                            };
                        }
                        if let Err(e) = eval_sym_system_f64(
                            rule,
                            &tmp,
                            params,
                            cur_t + h,
                            h,
                            *step_seq,
                            &mut k6,
                        ) {
                            trial_ok = false;
                            last_err = Some(e);
                        }
                    }

                    if trial_ok {
                        for i in 0..n {
                            y_next[i] = if rule.update_ids[i].is_some() {
                                state[i]
                                    + h * ((35.0 / 384.0) * k1[i]
                                        + (500.0 / 1113.0) * k3[i]
                                        + (125.0 / 192.0) * k4[i]
                                        - (2187.0 / 6784.0) * k5[i]
                                        + (11.0 / 84.0) * k6[i])
                            } else {
                                state[i]
                            };
                        }
                        if let Err(e) = eval_sym_system_f64(
                            rule,
                            &y_next,
                            params,
                            cur_t + h,
                            h,
                            *step_seq,
                            &mut k7,
                        ) {
                            trial_ok = false;
                            last_err = Some(e);
                        }
                    }

                    if !trial_ok {
                        if h.abs() <= min_h {
                            return Err(
                                last_err.unwrap_or_else(|| anyhow::anyhow!("RK45 试步发散"))
                            );
                        }
                        h *= 0.25;
                        continue;
                    }

                    let mut err_norm = 0.0_f64;
                    let mut active = 0usize;
                    for i in 0..n {
                        if rule.update_ids[i].is_none() {
                            continue;
                        }
                        let err = h
                            * ((71.0 / 57600.0) * k1[i] - (71.0 / 16695.0) * k3[i]
                                + (71.0 / 1920.0) * k4[i]
                                - (17253.0 / 339200.0) * k5[i]
                                + (22.0 / 525.0) * k6[i]
                                - (1.0 / 40.0) * k7[i]);
                        let sc = ATOL + RTOL * state[i].abs().max(y_next[i].abs());
                        let r = err / sc;
                        err_norm += r * r;
                        active += 1;
                    }
                    err_norm = if active > 0 {
                        (err_norm / active as f64).sqrt()
                    } else {
                        0.0
                    };

                    if err_norm <= 1.0 || h.abs() <= 1e-12 * dt.abs().max(1.0) {
                        for i in 0..n {
                            if rule.update_ids[i].is_some() {
                                state[i] =
                                    apply_bounds_f64(y_next[i], bounds.get(i).copied().flatten());
                            }
                        }
                        cur_t += h;
                        let fac = if err_norm == 0.0 {
                            5.0
                        } else {
                            (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
                        };
                        h *= fac;
                    } else {
                        let fac = (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5);
                        h *= fac;
                    }
                }
            }
        }
    }
    *t += dt;
    *step_seq = step_seq.wrapping_add(1);
    Ok(())
}

/// 2D/3D 网格参数上下文。
#[derive(Clone, Copy, Debug)]
pub struct FieldGridCtx {
    pub dims: [usize; 3], // [nx, ny, nz]（2D 时 nz = 1）
    pub bmin: [f64; 3],
    pub bmax: [f64; 3],
    pub t: f64,
    pub dt: f64,
    pub step_seq: u64,
}

impl FieldGridCtx {
    pub fn cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

/// 在 CPU 上以 `f64` 求值网格场初值图并按「通道优先」输出 `f32` 缓冲。
pub fn eval_sym_init_field_f32(
    init_rule: &CompiledSymRule,
    params: &[f64],
    ctx: FieldGridCtx,
) -> Result<Vec<f32>> {
    let [nx, ny, nz] = ctx.dims;
    let cells = ctx.cells();
    let nc = init_rule.channel_names.len();
    let mut out = vec![0.0_f32; nc * cells];
    let mut vals = vec![0.0_f64; init_rule.nodes.len()];
    let mut ch_vals = vec![0.0_f64; nc];
    let dx = (ctx.bmax[0] - ctx.bmin[0]) / nx.max(1) as f64;
    let dy = (ctx.bmax[1] - ctx.bmin[1]) / ny.max(1) as f64;
    let dz = (ctx.bmax[2] - ctx.bmin[2]) / nz.max(1) as f64;

    for kz in 0..nz {
        let pz = ctx.bmin[2] + (kz as f64 + 0.5) * dz;
        for jy in 0..ny {
            let py = ctx.bmin[1] + (jy as f64 + 0.5) * dy;
            for ix in 0..nx {
                let px = ctx.bmin[0] + (ix as f64 + 0.5) * dx;
                let ed = edist_grid(ix, jy, kz, nx, ny, nz);
                let cell_idx = (kz * ny + jy) * nx + ix;
                ch_vals.fill(0.0);
                for (nid, op) in init_rule.nodes.iter().enumerate() {
                    vals[nid] = match *op {
                        SymOp::CoordX => px,
                        SymOp::CoordY => py,
                        SymOp::CoordZ => pz,
                        SymOp::GridI => ix as f64,
                        SymOp::GridJ => jy as f64,
                        SymOp::GridK => kz as f64,
                        SymOp::GridNx => nx as f64,
                        SymOp::GridNy => ny as f64,
                        SymOp::GridNz => nz as f64,
                        SymOp::GridDx => dx,
                        SymOp::GridDy => dy,
                        SymOp::GridDz => dz,
                        SymOp::Time => 0.0,
                        SymOp::Dt => ctx.dt,
                        SymOp::Edist => ed as f64,
                        SymOp::Edge => {
                            if ed == 0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        SymOp::Const(ci) => init_rule.resolve_const_f64(params, ci),
                        SymOp::Param(pi) => init_rule.resolve_param_f64(params, pi),
                        SymOp::ReadExt { .. } | SymOp::SampleExt { .. } => {
                            bail!("初值公式不允许跨状态 ReadExt/SampleExt")
                        }
                        SymOp::Channel(k) => ch_vals.get(k as usize).copied().unwrap_or(0.0),
                        SymOp::Neighbor(_, _)
                        | SymOp::ChannelAt { .. }
                        | SymOp::SampleWorld { .. } => {
                            bail!("初值公式不允许使用邻域/平移/采样算子")
                        }
                        SymOp::Noise(seed_id) => {
                            let s = vals[seed_id as usize] as i64 as u64;
                            hash01(
                                (ix as u64) ^ ((kz as u64).wrapping_mul(0x9E37)),
                                jy as u64,
                                s,
                            )
                        }
                        SymOp::Rand(_) => bail!("初值公式请使用 s.noise(seed) 而非 s.rand()"),
                        SymOp::GraphDegree(_)
                        | SymOp::GraphNeighborChannel(_)
                        | SymOp::GraphEdgeChannel(_)
                        | SymOp::GraphReduce { .. }
                        | SymOp::PartSelf(_)
                        | SymOp::PartNb(_)
                        | SymOp::PartReduce { .. } => bail!("网格场初值不允许使用图/粒子归约算子"),
                        SymOp::PowI(a, n) => powi_f64(vals[a as usize], n),
                        SymOp::Unary(uop, a) => eval_unary_f64(uop, vals[a as usize]),
                        SymOp::Binary(bop, a, b) => {
                            eval_binary_f64(bop, vals[a as usize], vals[b as usize])
                        }
                        SymOp::Cmp(cop, a, b) => {
                            eval_cmp_f64(cop, vals[a as usize], vals[b as usize])
                        }
                        SymOp::Clip(a, lo, hi) => vals[a as usize]
                            .max(vals[lo as usize])
                            .min(vals[hi as usize]),
                        SymOp::Where(c, x, y) => {
                            if vals[c as usize] != 0.0 {
                                vals[x as usize]
                            } else {
                                vals[y as usize]
                            }
                        }
                    };
                }
                for (c, uid) in init_rule.update_ids.iter().enumerate() {
                    let v = uid.map_or(0.0, |id| vals[id as usize]);
                    if !v.is_finite() || !(v as f32).is_finite() {
                        bail!(
                            "通道 `{}` 初值在 ({ix},{jy},{kz}) 非有限 ({v})",
                            init_rule.channel_names[c]
                        );
                    }
                    ch_vals[c] = v;
                    out[c * cells + cell_idx] = v as f32;
                }
            }
        }
    }
    Ok(out)
}

/// 2D/3D 网格场 CPU 参考步进（`f32` 精度，与 `compile_sym_rule_to_wgsl` 严格逐算子对齐）。
pub fn step_sym_field_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    cur: &[f32],
    nxt: &mut [f32],
    ctx: FieldGridCtx,
    integrator: RuleIntegrator,
    edges: &[EdgeMode],
    bounds: &[Option<[f32; 2]>],
) -> Result<()> {
    let cells = ctx.cells();
    let nc = rule.channel_names.len();
    if cur.len() != nc * cells || nxt.len() != nc * cells {
        bail!("step_sym_field_f32: 场缓冲尺寸不匹配");
    }
    match integrator {
        RuleIntegrator::Step | RuleIntegrator::Euler => {
            eval_grid_pass_f32(
                rule,
                params,
                cur,
                nxt,
                ctx,
                integrator == RuleIntegrator::Euler,
                ctx.dt as f32,
                edges,
                bounds,
            )?;
        }
        RuleIntegrator::Rk2 => {
            let mut mid = cur.to_vec();
            eval_grid_pass_f32(
                rule,
                params,
                cur,
                &mut mid,
                ctx,
                true,
                0.5 * ctx.dt as f32,
                edges,
                bounds,
            )?;
            let mut mid_ctx = ctx;
            mid_ctx.t += 0.5 * ctx.dt;
            // 用 mid 算中点变化率，再写回 cur + dt * rate(mid)
            eval_grid_pass_rk2_second_f32(rule, params, cur, &mid, nxt, mid_ctx, edges, bounds)?;
        }
        RuleIntegrator::Rk45 => bail!("网格场不支持 Rk45，请使用 Euler / Rk2 / Step"),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_grid_pass_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    cur: &[f32],
    nxt: &mut [f32],
    ctx: FieldGridCtx,
    add_dt: bool,
    dt_mul: f32,
    edges: &[EdgeMode],
    bounds: &[Option<[f32; 2]>],
) -> Result<()> {
    let [nx, ny, nz] = ctx.dims;
    let cells = ctx.cells();
    let nc = rule.channel_names.len();
    let mut vals = vec![0.0_f32; rule.nodes.len()];
    let dx = ((ctx.bmax[0] - ctx.bmin[0]) / nx.max(1) as f64) as f32;
    let dy = ((ctx.bmax[1] - ctx.bmin[1]) / ny.max(1) as f64) as f32;
    let dz = ((ctx.bmax[2] - ctx.bmin[2]) / nz.max(1) as f64) as f32;

    for kz in 0..nz {
        let pz = ctx.bmin[2] as f32 + (kz as f32 + 0.5) * dz;
        for jy in 0..ny {
            let py = ctx.bmin[1] as f32 + (jy as f32 + 0.5) * dy;
            for ix in 0..nx {
                let px = ctx.bmin[0] as f32 + (ix as f32 + 0.5) * dx;
                let ed = edist_grid(ix, jy, kz, nx, ny, nz);
                let idx = (kz * ny + jy) * nx + ix;
                eval_cell_nodes_f32(
                    rule, params, cur, ctx, ix, jy, kz, px, py, pz, ed, edges, &mut vals,
                )?;
                for c in 0..nc {
                    let edge_mode = edges.get(c).copied().unwrap_or(EdgeMode::Clamp);
                    let next_v = match rule.update_ids[c] {
                        None => cur[c * cells + idx],
                        Some(uid) => {
                            let mut v = if add_dt {
                                cur[c * cells + idx] + dt_mul * vals[uid as usize]
                            } else {
                                vals[uid as usize]
                            };
                            if let Some([lo, hi]) = bounds.get(c).copied().flatten() {
                                v = v.max(lo).min(hi);
                            }
                            if ed == 0
                                && let EdgeMode::Dirichlet(dv) = edge_mode
                            {
                                v = dv as f32;
                            }
                            v
                        }
                    };
                    nxt[c * cells + idx] = next_v;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_grid_pass_rk2_second_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    base_cur: &[f32],
    mid_cur: &[f32],
    nxt: &mut [f32],
    ctx: FieldGridCtx,
    edges: &[EdgeMode],
    bounds: &[Option<[f32; 2]>],
) -> Result<()> {
    let [nx, ny, nz] = ctx.dims;
    let cells = ctx.cells();
    let nc = rule.channel_names.len();
    let mut vals = vec![0.0_f32; rule.nodes.len()];
    let dx = ((ctx.bmax[0] - ctx.bmin[0]) / nx.max(1) as f64) as f32;
    let dy = ((ctx.bmax[1] - ctx.bmin[1]) / ny.max(1) as f64) as f32;
    let dz = ((ctx.bmax[2] - ctx.bmin[2]) / nz.max(1) as f64) as f32;
    let dt_f = ctx.dt as f32;

    for kz in 0..nz {
        let pz = ctx.bmin[2] as f32 + (kz as f32 + 0.5) * dz;
        for jy in 0..ny {
            let py = ctx.bmin[1] as f32 + (jy as f32 + 0.5) * dy;
            for ix in 0..nx {
                let px = ctx.bmin[0] as f32 + (ix as f32 + 0.5) * dx;
                let ed = edist_grid(ix, jy, kz, nx, ny, nz);
                let idx = (kz * ny + jy) * nx + ix;
                eval_cell_nodes_f32(
                    rule, params, mid_cur, ctx, ix, jy, kz, px, py, pz, ed, edges, &mut vals,
                )?;
                for c in 0..nc {
                    let edge_mode = edges.get(c).copied().unwrap_or(EdgeMode::Clamp);
                    let next_v = match rule.update_ids[c] {
                        None => base_cur[c * cells + idx],
                        Some(uid) => {
                            let mut v = base_cur[c * cells + idx] + dt_f * vals[uid as usize];
                            if let Some([lo, hi]) = bounds.get(c).copied().flatten() {
                                v = v.max(lo).min(hi);
                            }
                            if ed == 0
                                && let EdgeMode::Dirichlet(dv) = edge_mode
                            {
                                v = dv as f32;
                            }
                            v
                        }
                    };
                    nxt[c * cells + idx] = next_v;
                }
            }
        }
    }
    Ok(())
}

/// 计算 2D/3D 网格场每个写通道在所有格点上的瞬时变化率 / 目标值（支持 `SymExtProvider`）。
///
/// 返回 `out`（长度 `nc * cells`），仅 `rule.update_ids[c].is_some()` 的通道被写入；
/// 供 `plan.group` 多条 `rule.rate` 同快照并行求和与 `rule.step` 原子写入使用。
#[allow(clippy::too_many_arguments)]
pub fn eval_sym_field_rates_f32_ext(
    rule: &CompiledSymRule,
    params: &[f32],
    cur: &[f32],
    ctx: FieldGridCtx,
    edges: &[EdgeMode],
    ext: &dyn SymExtProvider,
    out: &mut [f32],
) -> Result<()> {
    let [nx, ny, nz] = ctx.dims;
    let cells = ctx.cells();
    let nc = rule.channel_names.len();
    if cur.len() != nc * cells || out.len() != nc * cells {
        bail!("eval_sym_field_rates_f32_ext: 场缓冲尺寸不匹配");
    }
    let mut vals = vec![0.0_f32; rule.nodes.len()];
    let dx = ((ctx.bmax[0] - ctx.bmin[0]) / nx.max(1) as f64) as f32;
    let dy = ((ctx.bmax[1] - ctx.bmin[1]) / ny.max(1) as f64) as f32;
    let dz = ((ctx.bmax[2] - ctx.bmin[2]) / nz.max(1) as f64) as f32;

    for kz in 0..nz {
        let pz = ctx.bmin[2] as f32 + (kz as f32 + 0.5) * dz;
        for jy in 0..ny {
            let py = ctx.bmin[1] as f32 + (jy as f32 + 0.5) * dy;
            for ix in 0..nx {
                let px = ctx.bmin[0] as f32 + (ix as f32 + 0.5) * dx;
                let ed = edist_grid(ix, jy, kz, nx, ny, nz);
                let idx = (kz * ny + jy) * nx + ix;
                eval_cell_nodes_f32_ext(
                    rule, params, cur, ctx, ix, jy, kz, px, py, pz, ed, edges, ext, &mut vals,
                )?;
                for c in 0..nc {
                    if let Some(uid) = rule.update_ids[c] {
                        let v = vals[uid as usize];
                        if !v.is_finite() {
                            bail!(
                                "通道 `{}` 在 ({ix},{jy},{kz}) 产生非有限值 ({v})",
                                rule.channel_names[c]
                            );
                        }
                        out[c * cells + idx] = v;
                    }
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_cell_nodes_f32(
    rule: &CompiledSymRule,
    params: &[f32],
    cur: &[f32],
    ctx: FieldGridCtx,
    ix: usize,
    jy: usize,
    kz: usize,
    px: f32,
    py: f32,
    pz: f32,
    ed: usize,
    edges: &[EdgeMode],
    vals: &mut [f32],
) -> Result<()> {
    eval_cell_nodes_f32_ext(
        rule,
        params,
        cur,
        ctx,
        ix,
        jy,
        kz,
        px,
        py,
        pz,
        ed,
        edges,
        &NoExtProvider,
        vals,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_cell_nodes_f32_ext(
    rule: &CompiledSymRule,
    params: &[f32],
    cur: &[f32],
    ctx: FieldGridCtx,
    ix: usize,
    jy: usize,
    kz: usize,
    px: f32,
    py: f32,
    pz: f32,
    ed: usize,
    edges: &[EdgeMode],
    ext: &dyn SymExtProvider,
    vals: &mut [f32],
) -> Result<()> {
    let [nx, ny, nz] = ctx.dims;
    let cells = ctx.cells();
    let idx = (kz * ny + jy) * nx + ix;

    let sample = |k: usize, xi: isize, yi: isize, zi: isize| -> f32 {
        let mode = edges.get(k).copied().unwrap_or(EdgeMode::Clamp);
        let wrap = |c: isize, len: usize| -> usize {
            match mode {
                EdgeMode::Periodic => c.rem_euclid(len as isize) as usize,
                EdgeMode::Clamp | EdgeMode::Dirichlet(_) => c.clamp(0, len as isize - 1) as usize,
            }
        };
        let cx = wrap(xi, nx);
        let cy = wrap(yi, ny);
        let cz = wrap(zi, nz);
        cur[k * cells + (cz * ny + cy) * nx + cx]
    };

    let dx_f = ((ctx.bmax[0] - ctx.bmin[0]) / nx.max(1) as f64) as f32;
    let dy_f = ((ctx.bmax[1] - ctx.bmin[1]) / ny.max(1) as f64) as f32;
    let dz_f = ((ctx.bmax[2] - ctx.bmin[2]) / nz.max(1) as f64) as f32;
    let bmin_x = ctx.bmin[0] as f32;
    let bmin_y = ctx.bmin[1] as f32;
    let bmin_z = ctx.bmin[2] as f32;
    let span_x = ((ctx.bmax[0] - ctx.bmin[0]) as f32).max(1e-6);
    let span_y = ((ctx.bmax[1] - ctx.bmin[1]) as f32).max(1e-6);
    let span_z = ((ctx.bmax[2] - ctx.bmin[2]) as f32).max(1e-6);

    let sample_world = |k: usize, wx: f32, wy: f32, wz: f32| -> f32 {
        let fx = (wx - bmin_x) / span_x * nx as f32 - 0.5;
        let fy = (wy - bmin_y) / span_y * ny as f32 - 0.5;
        let x0 = fx.floor() as isize;
        let y0 = fy.floor() as isize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        if nz <= 1 {
            let c00 = sample(k, x0, y0, 0);
            let c10 = sample(k, x0 + 1, y0, 0);
            let c01 = sample(k, x0, y0 + 1, 0);
            let c11 = sample(k, x0 + 1, y0 + 1, 0);
            return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
        }
        let fz = (wz - bmin_z) / span_z * nz as f32 - 0.5;
        let z0 = fz.floor() as isize;
        let tz = fz - z0 as f32;
        let c000 = sample(k, x0, y0, z0);
        let c100 = sample(k, x0 + 1, y0, z0);
        let c010 = sample(k, x0, y0 + 1, z0);
        let c110 = sample(k, x0 + 1, y0 + 1, z0);
        let c001 = sample(k, x0, y0, z0 + 1);
        let c101 = sample(k, x0 + 1, y0, z0 + 1);
        let c011 = sample(k, x0, y0 + 1, z0 + 1);
        let c111 = sample(k, x0 + 1, y0 + 1, z0 + 1);
        let m0 = mix(mix(c000, c100, tx), mix(c010, c110, tx), ty);
        let m1 = mix(mix(c001, c101, tx), mix(c011, c111, tx), ty);
        mix(m0, m1, tz)
    };

    for (nid, op) in rule.nodes.iter().enumerate() {
        vals[nid] = match *op {
            SymOp::CoordX => px,
            SymOp::CoordY => py,
            SymOp::CoordZ => pz,
            SymOp::GridI => ix as f32,
            SymOp::GridJ => jy as f32,
            SymOp::GridK => kz as f32,
            SymOp::GridNx => nx as f32,
            SymOp::GridNy => ny as f32,
            SymOp::GridNz => nz as f32,
            SymOp::GridDx => dx_f,
            SymOp::GridDy => dy_f,
            SymOp::GridDz => dz_f,
            SymOp::Time => ctx.t as f32,
            SymOp::Dt => ctx.dt as f32,
            SymOp::Edist => ed as f32,
            SymOp::Edge => {
                if ed == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            SymOp::Const(ci) => rule.resolve_const_f32(params, ci),
            SymOp::Param(pi) => rule.resolve_param_f32(params, pi),
            SymOp::ReadExt {
                resource_slot,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("ReadExt 越界 slot={resource_slot}"))?;
                ext.read_ext(res, layer)? as f32
            }
            SymOp::SampleExt {
                resource_slot,
                wx,
                wy,
                wz,
                layer,
            } => {
                let res = rule
                    .ext_resources
                    .get(resource_slot as usize)
                    .ok_or_else(|| anyhow::anyhow!("SampleExt 越界 slot={resource_slot}"))?;
                let sx = vals[wx as usize] as f64;
                let sy = vals[wy as usize] as f64;
                let sz = wz
                    .map(|z_id| vals[z_id as usize] as f64)
                    .unwrap_or(pz as f64);
                ext.sample_ext(res, sx, sy, sz, layer)? as f32
            }
            SymOp::Channel(k) => cur[k as usize * cells + idx],
            SymOp::ChannelAt { ch, di, dj, dk } => sample(
                ch as usize,
                ix as isize + isize::from(di),
                jy as isize + isize::from(dj),
                kz as isize + isize::from(dk),
            ),
            SymOp::SampleWorld { ch, wx, wy, wz } => sample_world(
                ch as usize,
                vals[wx as usize],
                vals[wy as usize],
                wz.map(|z_id| vals[z_id as usize]).unwrap_or(pz),
            ),
            SymOp::Neighbor(nop, k) => {
                let ku = k as usize;
                let (xi, yi, zi) = (ix as isize, jy as isize, kz as isize);
                let c = sample(ku, xi, yi, zi);
                match nop {
                    SymNeighborOp::Lap => {
                        let base = sample(ku, xi - 1, yi, zi)
                            + sample(ku, xi + 1, yi, zi)
                            + sample(ku, xi, yi - 1, zi)
                            + sample(ku, xi, yi + 1, zi);
                        if nz > 1 {
                            base + sample(ku, xi, yi, zi - 1) + sample(ku, xi, yi, zi + 1) - 6.0 * c
                        } else {
                            base - 4.0 * c
                        }
                    }
                    SymNeighborOp::LapX => {
                        sample(ku, xi - 1, yi, zi) + sample(ku, xi + 1, yi, zi) - 2.0 * c
                    }
                    SymNeighborOp::LapY => {
                        sample(ku, xi, yi - 1, zi) + sample(ku, xi, yi + 1, zi) - 2.0 * c
                    }
                    SymNeighborOp::LapZ => {
                        if nz > 1 {
                            sample(ku, xi, yi, zi - 1) + sample(ku, xi, yi, zi + 1) - 2.0 * c
                        } else {
                            0.0
                        }
                    }
                    SymNeighborOp::GradX => {
                        0.5 * (sample(ku, xi + 1, yi, zi) - sample(ku, xi - 1, yi, zi))
                    }
                    SymNeighborOp::GradY => {
                        0.5 * (sample(ku, xi, yi + 1, zi) - sample(ku, xi, yi - 1, zi))
                    }
                    SymNeighborOp::GradZ => {
                        if nz > 1 {
                            0.5 * (sample(ku, xi, yi, zi + 1) - sample(ku, xi, yi, zi - 1))
                        } else {
                            0.0
                        }
                    }
                    SymNeighborOp::PhysLap => {
                        let lx = (sample(ku, xi - 1, yi, zi) + sample(ku, xi + 1, yi, zi)
                            - 2.0 * c)
                            / (dx_f * dx_f);
                        let ly = (sample(ku, xi, yi - 1, zi) + sample(ku, xi, yi + 1, zi)
                            - 2.0 * c)
                            / (dy_f * dy_f);
                        if nz > 1 {
                            let lz = (sample(ku, xi, yi, zi - 1) + sample(ku, xi, yi, zi + 1)
                                - 2.0 * c)
                                / (dz_f * dz_f);
                            lx + ly + lz
                        } else {
                            lx + ly
                        }
                    }
                    SymNeighborOp::PhysLapX => {
                        (sample(ku, xi - 1, yi, zi) + sample(ku, xi + 1, yi, zi) - 2.0 * c)
                            / (dx_f * dx_f)
                    }
                    SymNeighborOp::PhysLapY => {
                        (sample(ku, xi, yi - 1, zi) + sample(ku, xi, yi + 1, zi) - 2.0 * c)
                            / (dy_f * dy_f)
                    }
                    SymNeighborOp::PhysLapZ => {
                        if nz > 1 {
                            (sample(ku, xi, yi, zi - 1) + sample(ku, xi, yi, zi + 1) - 2.0 * c)
                                / (dz_f * dz_f)
                        } else {
                            0.0
                        }
                    }
                    SymNeighborOp::PhysGradX => {
                        0.5 * (sample(ku, xi + 1, yi, zi) - sample(ku, xi - 1, yi, zi)) / dx_f
                    }
                    SymNeighborOp::PhysGradY => {
                        0.5 * (sample(ku, xi, yi + 1, zi) - sample(ku, xi, yi - 1, zi)) / dy_f
                    }
                    SymNeighborOp::PhysGradZ => {
                        if nz > 1 {
                            0.5 * (sample(ku, xi, yi, zi + 1) - sample(ku, xi, yi, zi - 1)) / dz_f
                        } else {
                            0.0
                        }
                    }
                }
            }
            SymOp::Noise(_) => bail!("更新规则不允许使用 s.noise"),
            SymOp::Rand(slot) => {
                hash01_u32((idx as u32) ^ (ctx.step_seq as u32), slot, 0x517C_C1B7)
            }
            SymOp::GraphDegree(_)
            | SymOp::GraphNeighborChannel(_)
            | SymOp::GraphEdgeChannel(_)
            | SymOp::GraphReduce { .. }
            | SymOp::PartSelf(_)
            | SymOp::PartNb(_)
            | SymOp::PartReduce { .. } => bail!("网格场更新规则不允许使用图/粒子归约算子"),
            SymOp::PowI(a, n) => powi_f32(vals[a as usize], n),
            SymOp::Unary(uop, a) => eval_unary_f32(uop, vals[a as usize]),
            SymOp::Binary(bop, a, b) => eval_binary_f32(bop, vals[a as usize], vals[b as usize]),
            SymOp::Cmp(cop, a, b) => eval_cmp_f32(cop, vals[a as usize], vals[b as usize]),
            SymOp::Clip(a, lo, hi) => vals[a as usize]
                .max(vals[lo as usize])
                .min(vals[hi as usize]),
            SymOp::Where(c, x, y) => {
                if vals[c as usize] != 0.0 {
                    vals[x as usize]
                } else {
                    vals[y as usize]
                }
            }
        };
    }
    Ok(())
}

#[inline]
fn edist_grid(ix: usize, jy: usize, kz: usize, nx: usize, ny: usize, nz: usize) -> usize {
    let d2 = ix.min(nx - 1 - ix).min(jy).min(ny - 1 - jy);
    if nz > 1 {
        d2.min(kz).min(nz - 1 - kz)
    } else {
        d2
    }
}

#[inline]
fn apply_bounds_f64(v: f64, b: Option<[f64; 2]>) -> f64 {
    match b {
        Some([lo, hi]) => v.max(lo).min(hi),
        None => v,
    }
}

#[inline]
pub(crate) fn eval_unary_f64(op: SymUnaryOp, v: f64) -> f64 {
    match op {
        SymUnaryOp::Neg => -v,
        SymUnaryOp::Not => {
            if v == 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymUnaryOp::Sin => v.sin(),
        SymUnaryOp::Cos => v.cos(),
        SymUnaryOp::Tan => v.tan(),
        SymUnaryOp::Asin => v.asin(),
        SymUnaryOp::Acos => v.acos(),
        SymUnaryOp::Atan => v.atan(),
        SymUnaryOp::Sinh => v.sinh(),
        SymUnaryOp::Cosh => v.cosh(),
        SymUnaryOp::Tanh => v.tanh(),
        SymUnaryOp::Exp => v.exp(),
        SymUnaryOp::Ln => v.ln(),
        SymUnaryOp::Log10 => v.log10(),
        SymUnaryOp::Sqrt => v.sqrt(),
        SymUnaryOp::Abs => v.abs(),
        SymUnaryOp::Sign => {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        SymUnaryOp::Floor => v.floor(),
        SymUnaryOp::Ceil => v.ceil(),
        SymUnaryOp::Round => v.round(),
        SymUnaryOp::Sq => v * v,
        SymUnaryOp::Cube => v * v * v,
        SymUnaryOp::Recip => 1.0 / v,
    }
}

#[inline]
pub(crate) fn eval_unary_f32(op: SymUnaryOp, v: f32) -> f32 {
    match op {
        SymUnaryOp::Neg => -v,
        SymUnaryOp::Not => {
            if v == 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymUnaryOp::Sin => v.sin(),
        SymUnaryOp::Cos => v.cos(),
        SymUnaryOp::Tan => v.tan(),
        SymUnaryOp::Asin => v.asin(),
        SymUnaryOp::Acos => v.acos(),
        SymUnaryOp::Atan => v.atan(),
        SymUnaryOp::Sinh => v.sinh(),
        SymUnaryOp::Cosh => v.cosh(),
        SymUnaryOp::Tanh => v.tanh(),
        SymUnaryOp::Exp => v.exp(),
        SymUnaryOp::Ln => v.ln(),
        SymUnaryOp::Log10 => v.log10(),
        SymUnaryOp::Sqrt => v.sqrt(),
        SymUnaryOp::Abs => v.abs(),
        SymUnaryOp::Sign => {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        SymUnaryOp::Floor => v.floor(),
        SymUnaryOp::Ceil => v.ceil(),
        SymUnaryOp::Round => v.round(),
        SymUnaryOp::Sq => v * v,
        SymUnaryOp::Cube => v * v * v,
        SymUnaryOp::Recip => 1.0 / v,
    }
}

#[inline]
pub(crate) fn eval_binary_f64(op: SymBinaryOp, a: f64, b: f64) -> f64 {
    match op {
        SymBinaryOp::Add => a + b,
        SymBinaryOp::Sub => a - b,
        SymBinaryOp::Mul => a * b,
        SymBinaryOp::Div => a / b,
        // 严格定义域：非整数幂对负底数返回 NaN（绝不静默取 abs）
        SymBinaryOp::Pow => {
            if a < 0.0 && b.fract() != 0.0 {
                f64::NAN
            } else {
                a.powf(b)
            }
        }
        SymBinaryOp::Max => a.max(b),
        SymBinaryOp::Min => a.min(b),
        SymBinaryOp::Hypot => a.hypot(b),
        SymBinaryOp::Atan2 => a.atan2(b),
        SymBinaryOp::And => {
            if a != 0.0 && b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymBinaryOp::Or => {
            if a != 0.0 || b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymBinaryOp::Xor => {
            if (a != 0.0) ^ (b != 0.0) {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline]
pub(crate) fn eval_binary_f32(op: SymBinaryOp, a: f32, b: f32) -> f32 {
    match op {
        SymBinaryOp::Add => a + b,
        SymBinaryOp::Sub => a - b,
        SymBinaryOp::Mul => a * b,
        SymBinaryOp::Div => a / b,
        SymBinaryOp::Pow => {
            if a < 0.0 && b.fract() != 0.0 {
                f32::NAN
            } else {
                a.powf(b)
            }
        }
        SymBinaryOp::Max => a.max(b),
        SymBinaryOp::Min => a.min(b),
        SymBinaryOp::Hypot => a.hypot(b),
        SymBinaryOp::Atan2 => a.atan2(b),
        SymBinaryOp::And => {
            if a != 0.0 && b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymBinaryOp::Or => {
            if a != 0.0 || b != 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SymBinaryOp::Xor => {
            if (a != 0.0) ^ (b != 0.0) {
                1.0
            } else {
                0.0
            }
        }
    }
}

#[inline]
pub(crate) fn eval_cmp_f64(op: SymCmpOp, a: f64, b: f64) -> f64 {
    let ok = match op {
        SymCmpOp::Lt => a < b,
        SymCmpOp::Le => a <= b,
        SymCmpOp::Gt => a > b,
        SymCmpOp::Ge => a >= b,
        SymCmpOp::Eq => a == b,
        SymCmpOp::Ne => a != b,
    };
    if ok { 1.0 } else { 0.0 }
}

#[inline]
pub(crate) fn eval_cmp_f32(op: SymCmpOp, a: f32, b: f32) -> f32 {
    let ok = match op {
        SymCmpOp::Lt => a < b,
        SymCmpOp::Le => a <= b,
        SymCmpOp::Gt => a > b,
        SymCmpOp::Ge => a >= b,
        SymCmpOp::Eq => a == b,
        SymCmpOp::Ne => a != b,
    };
    if ok { 1.0 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym_field::{SymRuleMode, compile_expr_str_to_sym_rule};

    #[test]
    fn literal_const_slot_is_never_overwritten_by_caller_params() {
        let channels = vec!["u".to_owned(), "v".to_owned()];
        let rule = compile_expr_str_to_sym_rule(
            "0.5 * (u * u + v * v)",
            &channels,
            SymRuleMode::FieldRate,
        )
        .expect("compile scalar expr");
        assert!(rule.param_names.is_empty());

        let mut scratch = Vec::new();
        // 传入调用方场景参数（首项 c2=0.36），无参表达式的字面量 0.5 绝不可被 params[0] 覆盖
        let got = eval_sym_scalar_f64(
            &rule,
            &[2.0, 3.0],
            &[0.36, 1.6, 5.5],
            [0.0, 0.0, 0.0],
            0.0,
            &mut scratch,
        );
        assert!(
            (got - 6.5).abs() < 1e-12,
            "expected literal 0.5*(4+9)=6.5, got {got} (params[0] leaked into Const(0))"
        );

        // 实际 f32 网格节点求值路径同样严禁被调用方 params[0]=0.36 污染字面量 0.5
        let mut f32_vals = vec![0.0_f32; rule.nodes.len()];
        let ctx = FieldGridCtx {
            dims: [1, 1, 1],
            bmin: [0.0, 0.0, 0.0],
            bmax: [1.0, 1.0, 1.0],
            t: 0.0,
            dt: 0.01,
            step_seq: 0,
        };
        eval_cell_nodes_f32(
            &rule,
            &[0.36_f32, 1.6, 5.5],
            &[2.0_f32, 3.0_f32],
            ctx,
            0,
            0,
            0,
            0.5,
            0.5,
            0.5,
            0,
            &[EdgeMode::Clamp, EdgeMode::Clamp],
            &mut f32_vals,
        )
        .expect("eval_cell_nodes_f32");
        let got_f32 = f32_vals[rule.update_ids[0].expect("output node") as usize];
        assert!(
            (got_f32 - 6.5_f32).abs() < 1e-5,
            "expected f32 literal 6.5, got {got_f32}"
        );

        // 带 1 个声明参数时：仅 Const(0) 读 params[0]，Const(1) 字面量不受多余 params[1] 污染
        let mut with_param = rule.clone();
        with_param.param_names = vec!["k".to_owned()];
        with_param.consts_f64 = vec![1.0, 0.5];
        with_param.consts = vec![1.0, 0.5];
        assert!((with_param.resolve_const_f64(&[2.0, 99.0], 0) - 2.0).abs() < 1e-12);
        assert!((with_param.resolve_const_f64(&[2.0, 99.0], 1) - 0.5).abs() < 1e-12);
        assert!((with_param.resolve_const_f32(&[2.0, 99.0], 0) - 2.0).abs() < 1e-6);
        assert!((with_param.resolve_const_f32(&[2.0, 99.0], 1) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn anisotropic_3d_physical_laplacian_equals_six_and_wgsl_partitions_params() {
        use crate::sym_field::{
            SymArena, SymOp, SymParamBinding, SymRuleMode, compile_sym_rule_to_wgsl,
        };
        // 3D 各向异性网格 hx=0.25, hy=0.5, hz=1.0：内点 f(x,y,z) = x^2 + y^2 + z^2 的物理拉普拉斯必须严格等于 6.0
        let dims = [5usize, 5, 5];
        let bmin = [0.0, 0.0, 0.0];
        let bmax = [1.25, 2.5, 5.0]; // hx=0.25, hy=0.5, hz=1.0
        let [nx, ny, nz] = dims;
        let dx = (bmax[0] - bmin[0]) / nx as f64;
        let dy = (bmax[1] - bmin[1]) / ny as f64;
        let dz = (bmax[2] - bmin[2]) / nz as f64;
        let cells = nx * ny * nz;
        let mut cur = vec![0.0_f32; cells];
        for kz in 0..nz {
            let z = bmin[2] + (kz as f64 + 0.5) * dz;
            for jy in 0..ny {
                let y = bmin[1] + (jy as f64 + 0.5) * dy;
                for ix in 0..nx {
                    let x = bmin[0] + (ix as f64 + 0.5) * dx;
                    cur[(kz * ny + jy) * nx + ix] = (x * x + y * y + z * z) as f32;
                }
            }
        }
        let mut arena = SymArena::with_mode_physical(SymRuleMode::FieldRate);
        let k_id = arena.push_param("k", 2.0);
        let lit_id = arena.push_const(1.0);
        let lap_id = arena.push_node(SymOp::Neighbor(SymNeighborOp::PhysLap, 0));
        let scaled = arena.push_node(SymOp::Binary(SymBinaryOp::Mul, k_id, lap_id));
        let out_id = arena.push_node(SymOp::Binary(SymBinaryOp::Add, scaled, lit_id));
        let rule = CompiledSymRule {
            mode: SymRuleMode::FieldRate,
            channel_names: vec!["u".to_owned()],
            param_names: Vec::new(),
            nodes: arena.nodes,
            consts_f64: arena.consts_f64,
            consts: arena.consts,
            update_ids: vec![Some(out_id)],
            ext_resources: Vec::new(),
            param_bindings: vec![SymParamBinding {
                input_id: "k".to_owned(),
                default_val: 2.0,
            }],
        };
        let mut vals = vec![0.0_f32; rule.nodes.len()];
        let ctx = FieldGridCtx {
            dims,
            bmin,
            bmax,
            t: 0.0,
            dt: 0.01,
            step_seq: 0,
        };
        // 中心内点 (2, 2, 2)，传入热更新参数 k=3.0，结果必须为 3.0 * 6.0 + 1.0 = 19.0
        eval_cell_nodes_f32(
            &rule,
            &[3.0_f32],
            &cur,
            ctx,
            2,
            2,
            2,
            0.625,
            1.25,
            2.5,
            2,
            &[EdgeMode::Clamp],
            &mut vals,
        )
        .expect("eval anisotropic 3d PhysLap");
        let got = vals[out_id as usize];
        assert!(
            (got - 19.0_f32).abs() < 1e-3,
            "anisotropic 3D PhysLap expected 3*6+1=19.0, got {got}"
        );

        // WGSL 编译分区校验：consts = [param_0=2.0, literal_0=1.0]，Param(0)->consts[0u], Const(0)->consts[1u]
        let wgsl = compile_sym_rule_to_wgsl(
            &rule,
            true,
            RuleIntegrator::Euler,
            &[EdgeMode::Clamp],
            &[None],
        )
        .expect("compile physical lap WGSL");
        assert_eq!(wgsl.consts, vec![2.0_f32, 1.0_f32]);
        assert!(wgsl.wgsl.contains("consts[0u]"));
        assert!(wgsl.wgsl.contains("consts[1u]"));
        assert!(wgsl.wgsl.contains("(dx_f * dx_f)"));
        assert!(wgsl.wgsl.contains("(dy_f * dy_f)"));
        assert!(wgsl.wgsl.contains("(dz_f * dz_f)"));
    }
}
