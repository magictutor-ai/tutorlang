use std::collections::HashMap;

use tutorlang_ir::{
    DragSpec, ModelState, NodeGeom, SceneNode, SceneTree, Transform2D, VaryConstraint, VaryParam,
};

use crate::geometry::{
    apply_sharpness, dist, dist2, node_world_bounds_with_transform, point_in_bounds,
    project_point_to_segment,
};
use crate::interpolation::{lerp_f64, lerp_scene_tree};
use crate::vary_solver::{solve_vary_1d, solve_vary_2d};

pub const MAX_CANDIDATE_STATES: usize = 64;

/// 链式状态切换请求（对齐 Dragology `Chaining`）。
#[derive(Clone, Debug, PartialEq)]
pub struct D2ChainRequest {
    pub dragged_id: Option<String>,
    pub transition_ms: Option<f64>,
}

/// 单帧拖拽交互结果（预览场景树 + 落定状态 + 几何误差 + 缓动/链式元数据）。
#[derive(Clone, Debug, PartialEq)]
pub struct D2DragFrame {
    pub tree: SceneTree,
    pub preview_state: ModelState,
    pub progress: f64,
    pub gap: f64,
    pub grab_pos: [f64; 2],
    pub active_path: String,
    pub drop_transition_ms: Option<f64>,
    pub branch_transition_ms: Option<f64>,
    pub chain_now: Option<D2ChainRequest>,
}

/// 可选的 3D→2D 投影器（用于 3D 视图直接在屏幕空间求解任意轴向/曲面拖拽，支持 X/Y/Z 轴与空间曲线）。
pub type GrabProjector = std::sync::Arc<dyn Fn([f64; 3]) -> [f64; 2] + Send + Sync>;

/// 拖拽初始化上下文（对齐 Dragology `DragInitContext`）。
#[derive(Clone)]
pub(crate) struct DragContext {
    pub dragged_id: String,
    pub local_anchor: [f64; 2],
    pub start_state: ModelState,
    pub start_tree: SceneTree,
    pub home_pos: [f64; 2],
    pub projector: Option<GrabProjector>,
}

impl std::fmt::Debug for DragContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DragContext")
            .field("dragged_id", &self.dragged_id)
            .field("local_anchor", &self.local_anchor)
            .field("home_pos", &self.home_pos)
            .field("has_projector", &self.projector.is_some())
            .finish()
    }
}

impl DragContext {
    pub(crate) fn grab_pos_in(&self, tree: &SceneTree) -> Option<[f64; 2]> {
        tree.get_with_world_transform(&self.dragged_id)
            .map(|(_, world_tf)| {
                if let Some(proj) = &self.projector {
                    let p3 = world_tf.local_to_global_3d([
                        self.local_anchor[0],
                        self.local_anchor[1],
                        0.0,
                    ]);
                    proj(p3)
                } else {
                    world_tf.local_to_global(self.local_anchor)
                }
            })
    }
}

fn apply_floating_recursive(
    nodes: &mut Vec<SceneNode>,
    parent_tf: Transform2D,
    dragged_id: &str,
    local_anchor: [f64; 2],
    pointer: [f64; 2],
    ghost_opacity: Option<f64>,
    tether_max: Option<f64>,
) -> Option<[f64; 2]> {
    for idx in 0..nodes.len() {
        if nodes[idx].id == dragged_id {
            let inner_node = nodes[idx].clone();
            let world_tf = parent_tf.compose(&inner_node.transform);
            let inner_grab = world_tf.local_to_global(local_anchor);
            let dx = pointer[0] - inner_grab[0];
            let dy = pointer[1] - inner_grab[1];
            let raw_d = dx.hypot(dy);
            let (shift_x, shift_y) = if let Some(max_d) = tether_max
                && raw_d > 1e-9
                && max_d > 0.0
            {
                let damped = max_d * (1.0 - (-raw_d / max_d).exp());
                (dx / raw_d * damped, dy / raw_d * damped)
            } else {
                (dx, dy)
            };

            let target_world_origin = [world_tf.x + shift_x, world_tf.y + shift_y];
            let target_local_origin = parent_tf.global_to_local(target_world_origin);

            if let Some(g_op) = ghost_opacity {
                let mut ghost = inner_node.clone();
                ghost.id = format!("{}__ghost", inner_node.id);
                ghost.opacity *= g_op.clamp(0.0, 1.0);
                ghost.drag = None;
                nodes.insert(idx, ghost);
                let moved = &mut nodes[idx + 1];
                moved.transform.x = target_local_origin[0];
                moved.transform.y = target_local_origin[1];
                let moved_world = parent_tf.compose(&moved.transform);
                return Some(moved_world.local_to_global(local_anchor));
            } else {
                let moved = &mut nodes[idx];
                moved.transform.x = target_local_origin[0];
                moved.transform.y = target_local_origin[1];
                let moved_world = parent_tf.compose(&moved.transform);
                return Some(moved_world.local_to_global(local_anchor));
            }
        }
        let child_parent_tf = parent_tf.compose(&nodes[idx].transform);
        if let NodeGeom::Group { children } = &mut nodes[idx].geom
            && let Some(grab) = apply_floating_recursive(
                children,
                child_parent_tf,
                dragged_id,
                local_anchor,
                pointer,
                ghost_opacity,
                tether_max,
            )
        {
            return Some(grab);
        }
    }
    None
}

fn merge_state_patch(base: &ModelState, patch: &ModelState) -> ModelState {
    let mut out = base.clone();
    for (k, v) in patch {
        out.insert(k.clone(), v.clone());
    }
    out
}

fn join_path(prefix: &str, suffix: &str) -> String {
    if prefix.is_empty() {
        suffix.to_owned()
    } else if suffix.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}/{suffix}")
    }
}

/// 递归可执行算子树。
#[derive(Clone, Debug)]
pub(crate) enum OpNode {
    Fixed {
        state: ModelState,
        tree: SceneTree,
        grab_pos: [f64; 2],
    },
    BetweenFixed {
        candidates: Vec<(ModelState, SceneTree, [f64; 2])>,
        sharpness: f64,
    },
    BetweenDynamic {
        branches: Vec<OpNode>,
        sharpness: f64,
    },
    Closest {
        options: Vec<OpNode>,
        stickiness: f64,
        lock_past: Option<f64>,
        last_best: Option<usize>,
        locked_index: Option<usize>,
    },
    Vary {
        base_state: ModelState,
        params: Vec<VaryParam>,
        constraint: Option<VaryConstraint>,
        current_values: Vec<f64>,
    },
    DropTarget {
        state: ModelState,
        tree: SceneTree,
        bounds: [f64; 4],
        grab_pos: [f64; 2],
    },
    WithFloating {
        inner: Box<OpNode>,
        ghost_opacity: Option<f64>,
        tether_max: Option<f64>,
        while_missing: bool,
    },
    WithSnapRadius {
        inner: Box<OpNode>,
        radius: f64,
        transition_ms: Option<f64>,
        chain: bool,
        drop_cache: HashMap<String, (SceneTree, [f64; 2])>,
    },
    WithDropTransition {
        inner: Box<OpNode>,
        duration_ms: f64,
    },
    WithBranchTransition {
        inner: Box<OpNode>,
        duration_ms: f64,
    },
    OnDrop {
        inner: Box<OpNode>,
        state: ModelState,
        merge_patch: bool,
    },
    During {
        inner: Box<OpNode>,
        state_patch: ModelState,
    },
    WhenFar {
        foreground: Box<OpNode>,
        background: Box<OpNode>,
        gap_in: f64,
        gap_out: f64,
        in_foreground: bool,
    },
    WithChaining {
        inner: Box<OpNode>,
        dragged_id: Option<String>,
        transition_ms: Option<f64>,
    },
    ChangeGap {
        inner: Box<OpNode>,
        scale: f64,
        offset: f64,
    },
    WhenPointer {
        inner: Box<OpNode>,
        min_x: Option<f64>,
        max_x: Option<f64>,
        min_y: Option<f64>,
        max_y: Option<f64>,
    },
    SwitchToStateAndFollow {
        state: ModelState,
        tree: SceneTree,
        dragged_id: Option<String>,
        grab_pos: [f64; 2],
    },
}

impl OpNode {
    pub(crate) fn build<F>(
        spec: &DragSpec,
        ctx: &DragContext,
        eval_render: &mut F,
    ) -> anyhow::Result<Self>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        match spec {
            DragSpec::Fixed { state } => {
                let tree = eval_render(state)?;
                let grab_pos = ctx.grab_pos_in(&tree).unwrap_or(ctx.home_pos);
                Ok(Self::Fixed {
                    state: state.clone(),
                    tree,
                    grab_pos,
                })
            }
            DragSpec::Between { specs, sharpness } => {
                if specs.is_empty() {
                    anyhow::bail!("between([...]) 至少需要 1 个候选状态或子规格");
                }
                if specs.len() > MAX_CANDIDATE_STATES {
                    anyhow::bail!(
                        "between([...]) 候选数量 {} 超过上限 {MAX_CANDIDATE_STATES}",
                        specs.len()
                    );
                }
                let all_fixed = specs.iter().all(|s| matches!(s, DragSpec::Fixed { .. }));
                if all_fixed {
                    let mut candidates = Vec::with_capacity(specs.len());
                    for s in specs {
                        if let DragSpec::Fixed { state } = s {
                            let tree = eval_render(state)?;
                            let grab_pos = ctx.grab_pos_in(&tree).unwrap_or(ctx.home_pos);
                            candidates.push((state.clone(), tree, grab_pos));
                        }
                    }
                    Ok(Self::BetweenFixed {
                        candidates,
                        sharpness: sharpness.max(1.0),
                    })
                } else {
                    let mut branches = Vec::with_capacity(specs.len());
                    for s in specs {
                        branches.push(Self::build(s, ctx, eval_render)?);
                    }
                    Ok(Self::BetweenDynamic {
                        branches,
                        sharpness: sharpness.max(1.0),
                    })
                }
            }
            DragSpec::Closest {
                specs,
                stickiness,
                lock_past,
            } => {
                if specs.len() > MAX_CANDIDATE_STATES {
                    anyhow::bail!(
                        "closest([...]) 候选数量 {} 超过上限 {MAX_CANDIDATE_STATES}",
                        specs.len()
                    );
                }
                let mut options = Vec::with_capacity(specs.len());
                for s in specs {
                    options.push(Self::build(s, ctx, eval_render)?);
                }
                Ok(Self::Closest {
                    options,
                    stickiness: stickiness.max(0.0),
                    lock_past: *lock_past,
                    last_best: None,
                    locked_index: None,
                })
            }
            DragSpec::Vary {
                params,
                base_state,
                constraint,
            } => {
                if params.is_empty() || params.len() > 2 {
                    anyhow::bail!("vary(...) 目前支持 1 或 2 个连续数值参数");
                }
                let current_values: Vec<f64> = params
                    .iter()
                    .map(|p| {
                        ctx.start_state
                            .get(&p.key)
                            .or_else(|| base_state.get(&p.key))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0)
                    })
                    .collect();
                Ok(Self::Vary {
                    base_state: base_state.clone(),
                    params: params.clone(),
                    constraint: constraint.clone(),
                    current_values,
                })
            }
            DragSpec::DropTarget {
                target_id,
                state,
                bounds_state,
            } => {
                let tree = eval_render(state)?;
                let bounds_tree = match bounds_state {
                    Some(bs) => eval_render(bs)?,
                    None => tree.clone(),
                };
                let (target_node, target_world_tf) = bounds_tree
                    .get_with_world_transform(target_id)
                    .ok_or_else(|| {
                        anyhow::anyhow!("drop_target: 未在渲染树中找到目标元素 '{target_id}'")
                    })?;
                let bounds = node_world_bounds_with_transform(target_node, target_world_tf)
                    .ok_or_else(|| {
                        anyhow::anyhow!("drop_target: 无法计算目标元素 '{target_id}' 的包围盒")
                    })?;
                let grab_pos = ctx
                    .grab_pos_in(&tree)
                    .unwrap_or([(bounds[0] + bounds[2]) * 0.5, (bounds[1] + bounds[3]) * 0.5]);
                Ok(Self::DropTarget {
                    state: state.clone(),
                    tree,
                    bounds,
                    grab_pos,
                })
            }
            DragSpec::WithFloating {
                inner,
                ghost_opacity,
                tether_max,
                while_missing,
            } => Ok(Self::WithFloating {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                ghost_opacity: *ghost_opacity,
                tether_max: *tether_max,
                while_missing: *while_missing,
            }),
            DragSpec::WithSnapRadius {
                inner,
                radius,
                transition_ms,
                chain,
            } => Ok(Self::WithSnapRadius {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                radius: radius.max(0.0),
                transition_ms: *transition_ms,
                chain: *chain,
                drop_cache: HashMap::new(),
            }),
            DragSpec::WithDropTransition { inner, duration_ms } => Ok(Self::WithDropTransition {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                duration_ms: duration_ms.max(0.0),
            }),
            DragSpec::WithBranchTransition { inner, duration_ms } => {
                Ok(Self::WithBranchTransition {
                    inner: Box::new(Self::build(inner, ctx, eval_render)?),
                    duration_ms: duration_ms.max(0.0),
                })
            }
            DragSpec::OnDrop {
                inner,
                state,
                merge_patch,
            } => Ok(Self::OnDrop {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                state: state.clone(),
                merge_patch: *merge_patch,
            }),
            DragSpec::During { inner, state_patch } => Ok(Self::During {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                state_patch: state_patch.clone(),
            }),
            DragSpec::WhenFar {
                foreground,
                background,
                gap_in,
                gap_out,
            } => {
                if gap_in > gap_out {
                    anyhow::bail!(
                        "when_far: gap_in ({gap_in}) 必须 <= gap_out ({gap_out})，否则会产生边界抖动"
                    );
                }
                Ok(Self::WhenFar {
                    foreground: Box::new(Self::build(foreground, ctx, eval_render)?),
                    background: Box::new(Self::build(background, ctx, eval_render)?),
                    gap_in: *gap_in,
                    gap_out: *gap_out,
                    in_foreground: true,
                })
            }
            DragSpec::WithChaining {
                inner,
                dragged_id,
                transition_ms,
            } => Ok(Self::WithChaining {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                dragged_id: dragged_id.clone(),
                transition_ms: *transition_ms,
            }),
            DragSpec::ChangeGap {
                inner,
                scale,
                offset,
            } => Ok(Self::ChangeGap {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                scale: *scale,
                offset: *offset,
            }),
            DragSpec::WhenPointer {
                inner,
                min_x,
                max_x,
                min_y,
                max_y,
            } => Ok(Self::WhenPointer {
                inner: Box::new(Self::build(inner, ctx, eval_render)?),
                min_x: *min_x,
                max_x: *max_x,
                min_y: *min_y,
                max_y: *max_y,
            }),
            DragSpec::SwitchToStateAndFollow { state, dragged_id } => {
                let tree = eval_render(state)?;
                let target_id = dragged_id.as_deref().unwrap_or(&ctx.dragged_id);
                let grab_pos = tree
                    .get_with_world_transform(target_id)
                    .map(|(_, tf)| tf.local_to_global(ctx.local_anchor))
                    .unwrap_or(ctx.home_pos);
                Ok(Self::SwitchToStateAndFollow {
                    state: state.clone(),
                    tree,
                    dragged_id: dragged_id.clone(),
                    grab_pos,
                })
            }
        }
    }

    pub(crate) fn eval<F>(
        &mut self,
        pointer: [f64; 2],
        ctx: &DragContext,
        eval_render: &mut F,
    ) -> anyhow::Result<D2DragFrame>
    where
        F: FnMut(&ModelState) -> anyhow::Result<SceneTree>,
    {
        match self {
            Self::Fixed {
                state,
                tree,
                grab_pos,
            } => Ok(D2DragFrame {
                tree: tree.clone(),
                preview_state: state.clone(),
                progress: 0.0,
                gap: dist(pointer, *grab_pos),
                grab_pos: *grab_pos,
                active_path: "fixed".to_owned(),
                drop_transition_ms: None,
                branch_transition_ms: None,
                chain_now: None,
            }),

            Self::BetweenFixed {
                candidates,
                sharpness,
            } => Ok(eval_between_candidates(candidates, pointer, *sharpness)),

            Self::BetweenDynamic {
                branches,
                sharpness,
            } => {
                let mut candidates = Vec::with_capacity(branches.len());
                for b in branches.iter_mut() {
                    let fr = b.eval(pointer, ctx, eval_render)?;
                    candidates.push((fr.preview_state, fr.tree, fr.grab_pos));
                }
                Ok(eval_between_candidates(&candidates, pointer, *sharpness))
            }

            Self::Closest {
                options,
                stickiness,
                lock_past,
                last_best,
                locked_index,
            } => {
                if options.is_empty() {
                    return Ok(D2DragFrame {
                        tree: ctx.start_tree.clone(),
                        preview_state: ctx.start_state.clone(),
                        progress: 0.0,
                        gap: f64::INFINITY,
                        grab_pos: ctx.home_pos,
                        active_path: "closest/none".to_owned(),
                        drop_transition_ms: None,
                        branch_transition_ms: None,
                        chain_now: None,
                    });
                }

                if let (Some(locked), Some(lp)) = (*locked_index, *lock_past) {
                    let mut locked_frame = options[locked].eval(pointer, ctx, eval_render)?;
                    if dist(locked_frame.grab_pos, ctx.home_pos) > lp {
                        locked_frame.active_path =
                            join_path(&format!("closest/{locked}"), &locked_frame.active_path);
                        *last_best = Some(locked);
                        return Ok(locked_frame);
                    }
                    *locked_index = None;
                }

                let mut frames = Vec::with_capacity(options.len());
                for opt in options.iter_mut() {
                    frames.push(opt.eval(pointer, ctx, eval_render)?);
                }

                let mut best_idx = 0usize;
                let mut best_gap = f64::INFINITY;
                for (i, fr) in frames.iter().enumerate() {
                    if fr.gap < best_gap {
                        best_gap = fr.gap;
                        best_idx = i;
                    }
                }

                if let Some(prev) = *last_best
                    && prev < frames.len()
                    && frames[prev].gap <= best_gap + *stickiness
                {
                    best_idx = prev;
                }

                *last_best = Some(best_idx);
                if let Some(lp) = *lock_past
                    && dist(frames[best_idx].grab_pos, ctx.home_pos) > lp
                {
                    *locked_index = Some(best_idx);
                }

                let mut chosen = frames.swap_remove(best_idx);
                chosen.active_path = join_path(&format!("closest/{best_idx}"), &chosen.active_path);
                if options.len() > 1 && chosen.progress == 0.0 {
                    chosen.progress = best_idx as f64 / (options.len() - 1) as f64;
                }
                Ok(chosen)
            }

            Self::Vary {
                base_state,
                params,
                constraint,
                current_values,
            } => {
                let constrained_target = match constraint {
                    Some(VaryConstraint::OnCircle { cx, cy, radius }) => {
                        let dx = pointer[0] - *cx;
                        let dy = pointer[1] - *cy;
                        let len = dx.hypot(dy).max(1e-9);
                        [*cx + dx / len * *radius, *cy + dy / len * *radius]
                    }
                    Some(VaryConstraint::OnSegment { p1, p2 }) => {
                        let vx = p2[0] - p1[0];
                        let vy = p2[1] - p1[1];
                        let denom = vx * vx + vy * vy;
                        if denom <= 1e-12 {
                            *p1
                        } else {
                            let t = (((pointer[0] - p1[0]) * vx + (pointer[1] - p1[1]) * vy)
                                / denom)
                                .clamp(0.0, 1.0);
                            [p1[0] + vx * t, p1[1] + vy * t]
                        }
                    }
                    Some(VaryConstraint::OnLine { p1, p2 }) => {
                        let vx = p2[0] - p1[0];
                        let vy = p2[1] - p1[1];
                        let denom = vx * vx + vy * vy;
                        if denom <= 1e-12 {
                            *p1
                        } else {
                            let t = ((pointer[0] - p1[0]) * vx + (pointer[1] - p1[1]) * vy) / denom;
                            [p1[0] + vx * t, p1[1] + vy * t]
                        }
                    }
                    None => pointer,
                };

                let (solved_vals, solved_state, solved_tree) = if params.len() == 1 {
                    solve_vary_1d(
                        base_state,
                        &params[0],
                        current_values[0],
                        ctx,
                        constrained_target,
                        eval_render,
                    )?
                } else {
                    solve_vary_2d(
                        base_state,
                        params,
                        [current_values[0], current_values[1]],
                        ctx,
                        constrained_target,
                        eval_render,
                    )?
                };
                *current_values = solved_vals;
                let grab_pos = ctx.grab_pos_in(&solved_tree).unwrap_or(constrained_target);
                Ok(D2DragFrame {
                    tree: solved_tree,
                    preview_state: solved_state,
                    progress: 0.0,
                    gap: dist(pointer, grab_pos),
                    grab_pos,
                    active_path: "vary".to_owned(),
                    drop_transition_ms: None,
                    branch_transition_ms: None,
                    chain_now: None,
                })
            }

            Self::DropTarget {
                state,
                tree,
                bounds,
                grab_pos,
            } => {
                let inside = point_in_bounds(pointer, *bounds);
                Ok(D2DragFrame {
                    tree: tree.clone(),
                    preview_state: state.clone(),
                    progress: if inside { 1.0 } else { 0.0 },
                    gap: if inside { 0.0 } else { f64::INFINITY },
                    grab_pos: *grab_pos,
                    active_path: if inside {
                        "dropTarget/in".to_owned()
                    } else {
                        "dropTarget/out".to_owned()
                    },
                    drop_transition_ms: None,
                    branch_transition_ms: None,
                    chain_now: None,
                })
            }

            Self::WithFloating {
                inner,
                ghost_opacity,
                tether_max,
                while_missing,
            } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                let mut tree = fr.tree.clone();
                if *while_missing {
                    // 仅当被拖节点在当前候选预览树中缺失时，从起始树克隆并跟随指针漂浮
                    if tree.get_with_world_transform(&ctx.dragged_id).is_none()
                        && let Some((orig_node, orig_tf)) =
                            ctx.start_tree.get_with_world_transform(&ctx.dragged_id)
                    {
                        let mut floated = orig_node.clone();
                        floated.transform = orig_tf;
                        floated.drag = None;
                        tree.nodes.push(floated);
                        if let Some(grab) = apply_floating_recursive(
                            &mut tree.nodes,
                            Transform2D::default(),
                            &ctx.dragged_id,
                            ctx.local_anchor,
                            pointer,
                            None,
                            *tether_max,
                        ) {
                            fr.grab_pos = grab;
                            fr.tree = tree;
                        }
                    }
                } else if let Some(grab) = apply_floating_recursive(
                    &mut tree.nodes,
                    Transform2D::default(),
                    &ctx.dragged_id,
                    ctx.local_anchor,
                    pointer,
                    *ghost_opacity,
                    *tether_max,
                ) {
                    fr.grab_pos = grab;
                    fr.tree = tree;
                }
                Ok(fr)
            }

            Self::WithSnapRadius {
                inner,
                radius,
                transition_ms,
                chain,
                drop_cache,
            } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                let key = serde_json::to_string(&fr.preview_state).unwrap_or_default();
                let (drop_tree, drop_grab) = if let Some(cached) = drop_cache.get(&key) {
                    cached.clone()
                } else {
                    let t = eval_render(&fr.preview_state)?;
                    let g = ctx.grab_pos_in(&t).unwrap_or(fr.grab_pos);
                    drop_cache.insert(key, (t.clone(), g));
                    (t, g)
                };

                let snapped = dist2(drop_grab, fr.grab_pos) <= (*radius * *radius);
                if snapped {
                    fr.tree = drop_tree;
                    fr.grab_pos = drop_grab;
                    fr.gap = dist(pointer, drop_grab);
                    if let Some(ms) = *transition_ms {
                        fr.branch_transition_ms = Some(ms);
                    }
                    if *chain {
                        fr.chain_now = Some(D2ChainRequest {
                            dragged_id: None,
                            transition_ms: *transition_ms,
                        });
                    }
                }
                if transition_ms.is_some() {
                    let seg = if snapped { "snapped" } else { "unsnapped" };
                    fr.active_path = join_path(seg, &fr.active_path);
                }
                Ok(fr)
            }

            Self::WithDropTransition { inner, duration_ms } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                fr.drop_transition_ms = Some(*duration_ms);
                Ok(fr)
            }

            Self::WithBranchTransition { inner, duration_ms } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                fr.branch_transition_ms = Some(*duration_ms);
                Ok(fr)
            }

            Self::OnDrop {
                inner,
                state,
                merge_patch,
            } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                fr.preview_state = if *merge_patch {
                    merge_state_patch(&fr.preview_state, state)
                } else {
                    state.clone()
                };
                Ok(fr)
            }

            Self::During { inner, state_patch } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                let transformed = merge_state_patch(&fr.preview_state, state_patch);
                let tree = eval_render(&transformed)?;
                let grab_pos = ctx.grab_pos_in(&tree).unwrap_or(fr.grab_pos);
                fr.tree = tree;
                fr.preview_state = transformed;
                fr.grab_pos = grab_pos;
                fr.gap = dist(pointer, grab_pos);
                Ok(fr)
            }

            Self::WhenFar {
                foreground,
                background,
                gap_in,
                gap_out,
                in_foreground,
            } => {
                let fg = foreground.eval(pointer, ctx, eval_render)?;
                let threshold = if *in_foreground { *gap_out } else { *gap_in };
                *in_foreground = fg.gap <= threshold;
                if *in_foreground {
                    Ok(D2DragFrame {
                        active_path: join_path("whenFar/fg", &fg.active_path),
                        ..fg
                    })
                } else {
                    let mut bg = background.eval(pointer, ctx, eval_render)?;
                    bg.active_path = join_path("whenFar/bg", &bg.active_path);
                    Ok(bg)
                }
            }

            Self::WithChaining {
                inner,
                dragged_id,
                transition_ms,
            } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                if fr.chain_now.is_none() {
                    fr.chain_now = Some(D2ChainRequest {
                        dragged_id: dragged_id.clone(),
                        transition_ms: *transition_ms,
                    });
                }
                Ok(fr)
            }

            Self::ChangeGap {
                inner,
                scale,
                offset,
            } => {
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                if fr.gap.is_finite() {
                    fr.gap = (fr.gap * *scale + *offset).max(0.0);
                }
                Ok(fr)
            }

            Self::WhenPointer {
                inner,
                min_x,
                max_x,
                min_y,
                max_y,
            } => {
                let in_x =
                    min_x.is_none_or(|v| pointer[0] >= v) && max_x.is_none_or(|v| pointer[0] <= v);
                let in_y =
                    min_y.is_none_or(|v| pointer[1] >= v) && max_y.is_none_or(|v| pointer[1] <= v);
                let mut fr = inner.eval(pointer, ctx, eval_render)?;
                if !(in_x && in_y) {
                    fr.gap = f64::INFINITY;
                }
                Ok(fr)
            }

            Self::SwitchToStateAndFollow {
                state,
                tree,
                dragged_id,
                grab_pos,
            } => Ok(D2DragFrame {
                tree: tree.clone(),
                preview_state: state.clone(),
                progress: 1.0,
                gap: 0.0,
                grab_pos: *grab_pos,
                active_path: "switchToStateAndFollow".to_owned(),
                drop_transition_ms: None,
                branch_transition_ms: None,
                chain_now: Some(D2ChainRequest {
                    dragged_id: dragged_id.clone(),
                    transition_ms: None,
                }),
            }),
        }
    }
}

fn eval_between_candidates(
    candidates: &[(ModelState, SceneTree, [f64; 2])],
    pointer: [f64; 2],
    sharpness: f64,
) -> D2DragFrame {
    if candidates.len() == 1 {
        let (st, tree, pos) = &candidates[0];
        return D2DragFrame {
            tree: tree.clone(),
            preview_state: st.clone(),
            progress: 0.0,
            gap: dist(pointer, *pos),
            grab_pos: *pos,
            active_path: "between/0".to_owned(),
            drop_transition_ms: None,
            branch_transition_ms: None,
            chain_now: None,
        };
    }

    let mut best_seg = 0usize;
    let mut best_u = 0.0_f64;
    let mut best_d2 = f64::INFINITY;
    for i in 0..candidates.len() - 1 {
        let (u, d2) = project_point_to_segment(pointer, candidates[i].2, candidates[i + 1].2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_seg = i;
            best_u = u;
        }
    }

    let shaped_u = apply_sharpness(best_u, sharpness);
    let tree = lerp_scene_tree(
        &candidates[best_seg].1,
        &candidates[best_seg + 1].1,
        shaped_u,
    );
    let grab_pos = [
        lerp_f64(
            candidates[best_seg].2[0],
            candidates[best_seg + 1].2[0],
            shaped_u,
        ),
        lerp_f64(
            candidates[best_seg].2[1],
            candidates[best_seg + 1].2[1],
            shaped_u,
        ),
    ];
    let drop_idx = if shaped_u < 0.5 {
        best_seg
    } else {
        best_seg + 1
    };
    let progress = (best_seg as f64 + shaped_u) / (candidates.len() - 1) as f64;
    D2DragFrame {
        tree,
        preview_state: candidates[drop_idx].0.clone(),
        progress: progress.clamp(0.0, 1.0),
        gap: dist(pointer, grab_pos),
        grab_pos,
        active_path: format!("between/{best_seg}"),
        drop_transition_ms: None,
        branch_transition_ms: None,
        chain_now: None,
    }
}
