/// 短程截断半径倍率：`r_c = RC_MULT * sigma_ij`。
pub const RC_MULT: f64 = 2.5;
/// 截断处的无量纲倒距离：`s_c = sigma_ij / r_c = 1.0 / 2.5 = 0.4`。
pub const SC_CUTOFF: f64 = 0.4;
/// Mie(8,4) 最小软化距离倍率：`r_s = max(r, R_SOFT_MULT * sigma_ij)`。
pub const R_SOFT_MULT: f64 = 0.78;
/// 软球排斥核刚度系数：`F_rep(r) = (K_REP / sigma_ij) * ((sigma_ij - r) / sigma_ij)^2`（r < sigma_ij）。
/// 标定使得常温典型相对动能下保持 r_min >= 0.82 * sigma_ij，且在 r = sigma_ij 处 C^1 连续为零，不偏移 Mie(8,4) 平衡间距 2^(1/4)*sigma_ij。
pub const K_REP: f64 = 380.0;
/// 最小有效直径保护下限。
pub const MIN_SIGMA: f64 = 0.02;
/// 短程合力幅值硬限幅（与 2D/3D WGSL 严格一致）。
pub const SHORT_RANGE_F_CLAMP: f64 = 220.0;
/// 长程对力分量硬限幅（与 2D/3D WGSL 严格一致）。
pub const LONG_RANGE_F_CLAMP: f64 = 140.0;
/// 万有引力对力有效缩放系数：`G_eff = GRAV_EFF_SCALE * G`。
pub const GRAV_EFF_SCALE: f64 = 0.055;
/// 长程软化长度：`max(SOFT_LEN_MULT * sigma_ij, SOFT_LEN_MIN)`。
pub const SOFT_LEN_MULT: f64 = 0.45;
pub const SOFT_LEN_MIN: f64 = 0.04;
/// 粒子最大速度限幅。
pub const V_MAX: f64 = 18.0;
/// 朗之万恒温器弛豫率（s^-1）：`alpha = clamp(1 - exp(-THERMO_GAMMA * sub_dt), 0, THERMO_ALPHA_MAX)`。
pub const THERMO_GAMMA: f64 = 1.8;
pub const THERMO_ALPHA_MAX: f64 = 0.25;
/// 单帧最大演化时间上限（秒）。
pub const MAX_FRAME_DT: f64 = 0.032;
/// 目标单子步步长上限（秒），保证 60fps（6 子步）与 120fps（3 子步）拥有严格一致的子步 `sub_dt ≈ 2.78ms`，抑制辛欧拉数值升温。
pub const TARGET_SUB_DT: f64 = 0.0028;
/// 化学键/晶格键实时距离判据：`r < BOND_DIST_MULT * sigma_ij`（删除按物种参数猜想的阈值分支）。
pub const BOND_DIST_MULT: f64 = 1.32;
/// 粒子硬体碰撞半径倍率（CPU / 2D GPU / 3D GPU 严格一致）。
pub const COLLISION_RADIUS_MULT: f64 = 0.45;
/// 显式中心引力源软化下限（`soft_c = max(0.55 * radius, ATTRACTOR_SOFT_MIN)`）。
pub const ATTRACTOR_SOFT_MIN: f64 = 0.12;
/// 最低安全温度下限。
pub const MIN_TEMPERATURE: f64 = 0.02;

/// 粒子热浴系综模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnsembleMode {
    /// 朗之万恒温正则系综（NVT）。
    Nvt,
    /// 微正则守恒系综（NVE，无热浴阻尼与随机力；引力轨道默认采用）。
    Nve,
}

impl EnsembleMode {
    /// 根据是否开启万有引力推导默认系综：引力场景默认 NVE 以守恒角动量，其余默认 NVT。
    #[inline]
    pub fn default_for(grav_const: f64) -> Self {
        if grav_const > 0.0 {
            Self::Nve
        } else {
            Self::Nvt
        }
    }
}

/// 统一 2D/3D CPU/GPU 的子步拆分，修复小 `dt` 下限截断导致模拟时间翻倍的问题。
#[inline]
pub fn substeps_and_dt(dt_sec: f64, speed_scale: f64) -> (u32, f64, f64) {
    let dt_total = (dt_sec * speed_scale.max(0.0)).clamp(0.0, MAX_FRAME_DT);
    if dt_total <= 1e-7 {
        return (0, 0.0, 0.0);
    }
    let substeps = ((dt_total / TARGET_SUB_DT).ceil() as u32).clamp(1, 8);
    let sub_dt = dt_total / f64::from(substeps);
    (substeps, sub_dt, dt_total)
}

/// 统一朗之万热浴耦合系数：`alpha = clamp(1 - exp(-1.8 * sub_dt), 0, 0.25)`（NVE 返回 0）。
#[inline]
pub fn thermostat_alpha(ensemble: EnsembleMode, sub_dt: f64) -> f64 {
    match ensemble {
        EnsembleMode::Nve => 0.0,
        EnsembleMode::Nvt => {
            (1.0 - (-THERMO_GAMMA * sub_dt.max(0.0)).exp()).clamp(0.0, THERMO_ALPHA_MAX)
        }
    }
}

/// 统一容器壁面与障碍物恢复系数（绝不因 `grav_const > 0` 静默篡改用户 `restitution`）。
#[inline]
pub fn wall_restitution(restitution: f64) -> f64 {
    restitution.clamp(0.0, 1.0)
}

/// 唯一短程径向标量力（正为排斥、负为吸引）与对应对势能：
/// 软球排斥核（`r < sigma_ij`） + 位移截断 Mie(8,4) 吸引/排斥（`eps_ij > 0` 且 `r < 2.5 * sigma_ij`）。
#[inline]
pub fn short_range_force_and_potential(r: f64, sigma_ij: f64, eps_ij: f64) -> (f64, f64) {
    let sig = sigma_ij.max(MIN_SIGMA);
    let rc = RC_MULT * sig;
    if r >= rc || r <= 1e-12 {
        return (0.0, 0.0);
    }
    let mut f_mag = 0.0;
    let mut u_pot = 0.0;

    if r < sig {
        let pen = (sig - r) / sig;
        f_mag += (K_REP / sig) * pen * pen;
        u_pot += (K_REP / 3.0) * pen * pen * pen;
    }

    if eps_ij > 1e-5 {
        let r_soft = r.max(R_SOFT_MULT * sig);
        let inv_r = 1.0 / r_soft;
        let sr = sig * inv_r;
        let sr2 = sr * sr;
        let sr4 = sr2 * sr2;
        let sr8 = sr4 * sr4;
        let f_raw = 4.0 * eps_ij * (8.0 * sr8 - 4.0 * sr4) * inv_r;

        let sc2 = SC_CUTOFF * SC_CUTOFF;
        let sc4 = sc2 * sc2;
        let sc8 = sc4 * sc4;
        let f_rc = 4.0 * eps_ij * (8.0 * sc8 - 4.0 * sc4) / rc;
        f_mag += f_raw - f_rc;

        let u_raw = 4.0 * eps_ij * (sr8 - sr4);
        let u_rc = 4.0 * eps_ij * (sc8 - sc4);
        u_pot += (u_raw - u_rc) + (r_soft - rc) * f_rc;
    }

    (
        f_mag.clamp(-SHORT_RANGE_F_CLAMP, SHORT_RANGE_F_CLAMP),
        u_pot,
    )
}

/// 长程软化长度。
#[inline]
pub fn long_range_softening(sigma_ij: f64) -> f64 {
    (SOFT_LEN_MULT * sigma_ij).max(SOFT_LEN_MIN)
}

/// 粒子构型结构统计量（供 CPU/GPU 一致性验收、相变与稀薄极限验证复用）。
#[derive(Clone, Copy, Debug)]
pub struct StructureStats {
    /// 径向分布函数 `g(r)` 主峰对应的无量纲距离 `r_peak / sigma`。
    pub gr_peak_r_over_sigma: f64,
    /// 第一近邻壳层（`r < 1.45 * sigma`）内的平均配位数。
    pub mean_coordination: f64,
    /// 全系统最小粒子对间距 `r_min / sigma`（若 N < 2 则为 `f64::INFINITY`）。
    pub min_dist_over_sigma: f64,
    /// 2D 六重键取向序参量判定出的晶格粒子占比（`0.0..=1.0`）。
    pub crystal_frac: f64,
}

/// 计算 2D 粒子群的径向分布 `g(r)` 主峰位、平均配位数、最小间距与 2D 结晶度 `crystal_frac`。
pub fn analyze_structure_2d(pos: &[[f64; 2]], sigma: f64) -> StructureStats {
    let n = pos.len();
    let sig = sigma.max(MIN_SIGMA);
    if n < 2 {
        return StructureStats {
            gr_peak_r_over_sigma: 0.0,
            mean_coordination: 0.0,
            min_dist_over_sigma: f64::INFINITY,
            crystal_frac: 0.0,
        };
    }

    const NBINS: usize = 60;
    const R_MAX_MULT: f64 = 3.0;
    let bin_w = R_MAX_MULT / NBINS as f64;
    let mut hist = [0.0_f64; NBINS];
    let mut min_r = f64::INFINITY;
    let coord_cut = 1.45 * sig;
    let coord_cut2 = coord_cut * coord_cut;
    let mut total_neighbors = 0usize;
    let mut crystal_count = 0usize;

    for i in 0..n {
        let pi = pos[i];
        let mut nb_cnt = 0usize;
        let mut re6 = 0.0_f64;
        let mut im6 = 0.0_f64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let dx = pos[j][0] - pi[0];
            let dy = pos[j][1] - pi[1];
            let r2 = dx * dx + dy * dy;
            if r2 < 1e-12 {
                min_r = 0.0;
                continue;
            }
            let r = r2.sqrt();
            if r < min_r {
                min_r = r;
            }
            let r_over_s = r / sig;
            if r_over_s < R_MAX_MULT {
                let b = ((r_over_s / bin_w).floor() as usize).min(NBINS - 1);
                hist[b] += 1.0;
            }
            if r2 < coord_cut2 {
                nb_cnt += 1;
                let th6 = 6.0 * dy.atan2(dx);
                re6 += th6.cos();
                im6 += th6.sin();
            }
        }
        total_neighbors += nb_cnt;
        if nb_cnt >= 5 {
            let psi6 = (re6 * re6 + im6 * im6).sqrt() / nb_cnt as f64;
            if psi6 > 0.72 {
                crystal_count += 1;
            }
        }
    }

    // 按环形面积 `2*pi*r*dr` 归一化，查找第一壳层主峰（跳过极近零计数区）
    let mut best_val = -1.0_f64;
    let mut best_r = 0.0_f64;
    for (b, &cnt) in hist.iter().enumerate() {
        let r_mid = (b as f64 + 0.5) * bin_w;
        if r_mid < 0.6 {
            continue;
        }
        let g_norm = cnt / (r_mid * bin_w);
        if g_norm > best_val {
            best_val = g_norm;
            best_r = r_mid;
        }
    }

    StructureStats {
        gr_peak_r_over_sigma: best_r,
        mean_coordination: total_neighbors as f64 / n as f64,
        min_dist_over_sigma: min_r / sig,
        crystal_frac: crystal_count as f64 / n as f64,
    }
}

/// 计算 3D 双物种混合/相分离指标：每个粒子在截断半径 `cut` 内同物种邻居占全部近邻的比例。
pub fn same_species_neighbor_fraction_3d(pos: &[[f32; 3]], species: &[u32], cut: f32) -> f64 {
    let n = pos.len().min(species.len());
    let cut2 = cut * cut;
    let mut same = 0u64;
    let mut total = 0u64;
    for i in 0..n {
        let pi = pos[i];
        let si = species[i];
        for j in (i + 1)..n {
            let dx = pos[j][0] - pi[0];
            let dy = pos[j][1] - pi[1];
            let dz = pos[j][2] - pi[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > 1e-10 && d2 < cut2 {
                total += 2;
                if species[j] == si {
                    same += 2;
                }
            }
        }
    }
    if total == 0 {
        0.5
    } else {
        same as f64 / total as f64
    }
}
