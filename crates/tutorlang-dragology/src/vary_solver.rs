use tutorlang_ir::{ModelState, SceneTree, VaryParam};

use crate::geometry::dist2;
use crate::operator_tree::DragContext;

pub const MAX_VARY_ITERATIONS: usize = 8;

fn clamp_param(param: &VaryParam, v: f64) -> f64 {
    let safe = if v.is_finite() { v } else { 0.0 };
    safe.max(param.min.unwrap_or(f64::NEG_INFINITY))
        .min(param.max.unwrap_or(f64::INFINITY))
}

fn state_with_values(base: &ModelState, params: &[VaryParam], vals: &[f64]) -> ModelState {
    let mut st = base.clone();
    for (p, &v) in params.iter().zip(vals.iter()) {
        let clamped = clamp_param(p, v);
        if let Some(num) = serde_json::Number::from_f64(clamped) {
            st.insert(p.key.clone(), serde_json::Value::Number(num));
        }
    }
    st
}

fn eval_vary_point<F>(
    base: &ModelState,
    params: &[VaryParam],
    vals: &[f64],
    ctx: &DragContext,
    target: [f64; 2],
    eval_render: &mut F,
) -> anyhow::Result<([f64; 2], f64, ModelState, SceneTree)>
where
    F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
{
    let st = state_with_values(base, params, vals);
    let tree = eval_render(&st)?;
    let pos = ctx.grab_pos_in(&tree).unwrap_or([0.0, 0.0]);
    Ok((pos, dist2(pos, target), st, tree))
}

/// 1D 阻尼 Gauss-Newton 求解（线性拖动 1 步即收敛 = 3 次求值，非线性如旋转表盘 2~5 步收敛）。
pub(crate) fn solve_vary_1d<F>(
    base: &ModelState,
    param: &VaryParam,
    initial: f64,
    ctx: &DragContext,
    target: [f64; 2],
    eval_render: &mut F,
) -> anyhow::Result<(Vec<f64>, ModelState, SceneTree)>
where
    F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
{
    let params = std::slice::from_ref(param);
    let mut cur = clamp_param(param, initial);
    let (mut cur_pos, mut cur_f, mut cur_st, mut cur_tree) =
        eval_vary_point(base, params, &[cur], ctx, target, eval_render)?;
    if cur_f < 1e-8 {
        return Ok((vec![cur], cur_st, cur_tree));
    }

    let span = match (param.min, param.max) {
        (Some(lo), Some(hi)) if hi > lo => hi - lo,
        _ => 10.0,
    };
    let eps = (span * 1e-4).clamp(1e-5, 1e-2);
    let mut lambda = 1e-4_f64;

    for _ in 0..MAX_VARY_ITERATIONS {
        // 边界处避免正向差分被 clamp 吃掉
        let probe = if let Some(hi) = param.max
            && cur + eps > hi
        {
            clamp_param(param, cur - eps)
        } else {
            clamp_param(param, cur + eps)
        };
        let du_probe = probe - cur;
        if du_probe.abs() < 1e-12 {
            break;
        }
        let (p_eps, _, _, _) = eval_vary_point(base, params, &[probe], ctx, target, eval_render)?;
        let jx = (p_eps[0] - cur_pos[0]) / du_probe;
        let jy = (p_eps[1] - cur_pos[1]) / du_probe;
        let jtj = jx * jx + jy * jy;
        if jtj < 1e-12 {
            break;
        }
        let rx = target[0] - cur_pos[0];
        let ry = target[1] - cur_pos[1];
        let jtr = jx * rx + jy * ry;
        let step = jtr / (jtj + lambda);
        let cand = clamp_param(param, cur + step);
        if (cand - cur).abs() < 1e-7 {
            break;
        }
        let (p_new, f_new, st_new, tree_new) =
            eval_vary_point(base, params, &[cand], ctx, target, eval_render)?;
        if f_new < cur_f {
            cur = cand;
            cur_pos = p_new;
            cur_f = f_new;
            cur_st = st_new;
            cur_tree = tree_new;
            lambda = (lambda * 0.3).max(1e-6);
            if cur_f < 1e-6 || step.abs() < 1e-4 {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e4 {
                break;
            }
        }
    }

    Ok((vec![cur], cur_st, cur_tree))
}

/// 2D 阻尼 Gauss-Newton（Levenberg-Marquardt）求解：
/// 线性 2D 拖拽（如贝塞尔控制点、三角形顶点、有向图节点）仅需 1 次迭代 = 4 次求值即可精确收敛。
pub(crate) fn solve_vary_2d<F>(
    base: &ModelState,
    params: &[VaryParam],
    initial: [f64; 2],
    ctx: &DragContext,
    target: [f64; 2],
    eval_render: &mut F,
) -> anyhow::Result<(Vec<f64>, ModelState, SceneTree)>
where
    F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
{
    let mut cur = [
        clamp_param(&params[0], initial[0]),
        clamp_param(&params[1], initial[1]),
    ];
    let (mut cur_pos, mut cur_f, mut cur_st, mut cur_tree) =
        eval_vary_point(base, params, &cur, ctx, target, eval_render)?;
    if cur_f < 1e-8 {
        return Ok((vec![cur[0], cur[1]], cur_st, cur_tree));
    }

    let span0 = match (params[0].min, params[0].max) {
        (Some(lo), Some(hi)) if hi > lo => hi - lo,
        _ => 10.0,
    };
    let span1 = match (params[1].min, params[1].max) {
        (Some(lo), Some(hi)) if hi > lo => hi - lo,
        _ => 10.0,
    };
    let eps0 = (span0 * 1e-4).clamp(1e-5, 1e-2);
    let eps1 = (span1 * 1e-4).clamp(1e-5, 1e-2);
    let mut lambda = 1e-4_f64;

    for _ in 0..MAX_VARY_ITERATIONS {
        let p0_probe = if let Some(hi) = params[0].max
            && cur[0] + eps0 > hi
        {
            clamp_param(&params[0], cur[0] - eps0)
        } else {
            clamp_param(&params[0], cur[0] + eps0)
        };
        let p1_probe = if let Some(hi) = params[1].max
            && cur[1] + eps1 > hi
        {
            clamp_param(&params[1], cur[1] - eps1)
        } else {
            clamp_param(&params[1], cur[1] + eps1)
        };
        let d0 = p0_probe - cur[0];
        let d1 = p1_probe - cur[1];
        if d0.abs() < 1e-12 || d1.abs() < 1e-12 {
            break;
        }

        let (pos0, _, _, _) =
            eval_vary_point(base, params, &[p0_probe, cur[1]], ctx, target, eval_render)?;
        let (pos1, _, _, _) =
            eval_vary_point(base, params, &[cur[0], p1_probe], ctx, target, eval_render)?;

        // 2x2 雅可比矩阵 J = [[j00, j01], [j10, j11]]
        let j00 = (pos0[0] - cur_pos[0]) / d0;
        let j10 = (pos0[1] - cur_pos[1]) / d0;
        let j01 = (pos1[0] - cur_pos[0]) / d1;
        let j11 = (pos1[1] - cur_pos[1]) / d1;

        let rx = target[0] - cur_pos[0];
        let ry = target[1] - cur_pos[1];

        // 解 (J^T J + lambda * I) * [du, dv] = J^T * r
        let a = j00 * j00 + j10 * j10 + lambda;
        let b = j00 * j01 + j10 * j11;
        let c = j01 * j01 + j11 * j11 + lambda;
        let det = a * c - b * b;
        if det.abs() < 1e-14 {
            lambda *= 10.0;
            if lambda > 1e4 {
                break;
            }
            continue;
        }
        let g0 = j00 * rx + j10 * ry;
        let g1 = j01 * rx + j11 * ry;
        let du = (c * g0 - b * g1) / det;
        let dv = (-b * g0 + a * g1) / det;

        let cand = [
            clamp_param(&params[0], cur[0] + du),
            clamp_param(&params[1], cur[1] + dv),
        ];
        if (cand[0] - cur[0]).hypot(cand[1] - cur[1]) < 1e-7 {
            break;
        }

        let (p_new, f_new, st_new, tree_new) =
            eval_vary_point(base, params, &cand, ctx, target, eval_render)?;
        if f_new < cur_f {
            cur = cand;
            cur_pos = p_new;
            cur_f = f_new;
            cur_st = st_new;
            cur_tree = tree_new;
            lambda = (lambda * 0.3).max(1e-6);
            if cur_f < 1e-6 || du.hypot(dv) < 1e-4 {
                break;
            }
        } else {
            lambda *= 4.0;
            if lambda > 1e4 {
                break;
            }
        }
    }

    Ok((vec![cur[0], cur[1]], cur_st, cur_tree))
}
