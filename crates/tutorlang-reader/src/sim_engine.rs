use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nsh_core::canvas::{CanvasTextAlign, CanvasTextBaseline};
use nsh_core::element::Painter;
use nsh_core::prelude::*;
use tutorlang::{
    EdgeMode, FieldProjectionKind, NodeGeom, SceneColor, SceneNode, SceneTree, VolumeField3D,
};

use crate::color::rgba_hex;
use crate::scene_2d::MathViewport;
use crate::scene_3d::mesh_builder::{SimCylInstance, SimSphereInstance};

/// 判断场景树中是否包含任何有状态物理投影节点。
pub(crate) fn tree_has_sims(tree: &SceneTree) -> bool {
    fn walk(nodes: &[SceneNode]) -> bool {
        nodes.iter().any(|n| match &n.geom {
            NodeGeom::FieldProjection { .. }
            | NodeGeom::ParticleProjection { .. }
            | NodeGeom::BodyProjection { .. }
            | NodeGeom::GraphProjection { .. } => true,
            NodeGeom::Group { children } => walk(children),
            _ => false,
        })
    }
    walk(&tree.nodes)
}

/// 判断场景树中是否包含可由 2D GPU 加速的连续场或大规模粒子投影节点。
pub(crate) fn tree_has_gpu_sims(tree: &SceneTree) -> bool {
    fn walk(nodes: &[SceneNode]) -> bool {
        nodes.iter().any(|n| match &n.geom {
            NodeGeom::FieldProjection {
                projection: FieldProjectionKind::Heatmap,
                ..
            } => true,
            NodeGeom::ParticleProjection {
                bounds_z: None,
                slice: None,
                ..
            } => true,
            NodeGeom::Group { children } => walk(children),
            _ => false,
        })
    }
    walk(&tree.nodes)
}

fn collect_sim_nodes<'a>(nodes: &'a [SceneNode], out: &mut Vec<&'a SceneNode>) {
    for n in nodes {
        match &n.geom {
            NodeGeom::FieldProjection { .. }
            | NodeGeom::ParticleProjection { .. }
            | NodeGeom::BodyProjection { .. }
            | NodeGeom::GraphProjection { .. } => out.push(n),
            NodeGeom::Group { children } => collect_sim_nodes(children, out),
            _ => {}
        }
    }
}

fn resolve_grid_vec_slots(
    gr: &crate::sim_plan_executor::GridStateRt,
    vec_channels: Option<&[String]>,
) -> Option<(usize, usize, Option<usize>)> {
    if let Some(vcs) = vec_channels {
        let resolve_one = |name: &str| -> Option<usize> {
            if let Some(base) = name.strip_suffix(".x") {
                gr.scalar_slot(base, Some(0))
            } else if let Some(base) = name.strip_suffix(".y") {
                gr.scalar_slot(base, Some(1))
            } else if let Some(base) = name.strip_suffix(".z") {
                gr.scalar_slot(base, Some(2))
            } else {
                gr.scalar_slot(name, None)
            }
        };
        let sx = vcs.first().and_then(|s| resolve_one(s))?;
        let sy = vcs.get(1).and_then(|s| resolve_one(s))?;
        let sz = vcs.get(2).and_then(|s| resolve_one(s));
        return Some((sx, sy, sz));
    }
    let sx = gr
        .scalar_slot("vel", Some(0))
        .or_else(|| gr.scalar_slot("vx", None))?;
    let sy = gr
        .scalar_slot("vel", Some(1))
        .or_else(|| gr.scalar_slot("vy", None))?;
    let sz = gr
        .scalar_slot("vel", Some(2))
        .or_else(|| gr.scalar_slot("vz", None));
    Some((sx, sy, sz))
}

static NEXT_SIM_WORLD_OWNER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
pub struct SimWorld {
    owner_id: u64,
    known_views: HashSet<String>,
    view_to_scene: HashMap<String, String>,
    last_wall_ms_by_view: HashMap<String, f64>,
    last_step_dt_by_view: HashMap<String, f64>,
    gpu_surfaces: HashMap<(String, String), (u32, [f64; 4])>,
    overlay_cache_3d:
        std::sync::Mutex<HashMap<String, (u64, Arc<crate::scene_3d::mesh_builder::DynamicSim3D>)>>,
    pub(crate) plan_runtimes: HashMap<String, crate::sim_plan_executor::ScenePlanRuntime>,
}

impl Default for SimWorld {
    fn default() -> Self {
        let owner_id = NEXT_SIM_WORLD_OWNER_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            owner_id,
            known_views: HashSet::new(),
            view_to_scene: HashMap::new(),
            last_wall_ms_by_view: HashMap::new(),
            last_step_dt_by_view: HashMap::new(),
            gpu_surfaces: HashMap::new(),
            overlay_cache_3d: std::sync::Mutex::new(HashMap::new()),
            plan_runtimes: HashMap::new(),
        }
    }
}

impl Clone for SimWorld {
    fn clone(&self) -> Self {
        let owner_id = NEXT_SIM_WORLD_OWNER_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            owner_id,
            known_views: self.known_views.clone(),
            view_to_scene: self.view_to_scene.clone(),
            last_wall_ms_by_view: self.last_wall_ms_by_view.clone(),
            last_step_dt_by_view: self.last_step_dt_by_view.clone(),
            gpu_surfaces: HashMap::new(),
            overlay_cache_3d: std::sync::Mutex::new(HashMap::new()),
            plan_runtimes: self.plan_runtimes.clone(),
        }
    }
}

impl Drop for SimWorld {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(mgpu) = crate::sim_matter::matter_gpu_if_initialized() {
            mgpu.release_owner(self.owner_id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(m3gpu) = crate::sim_matter_3d::matter3d_gpu_if_initialized() {
            m3gpu.clear_owner(self.owner_id);
        }
    }
}

impl SimWorld {
    pub fn sync_view_scenes(&mut self, mapping: &HashMap<String, String>) {
        self.view_to_scene.clone_from(mapping);
    }

    fn runtime_for_view(
        &self,
        view_id: &str,
    ) -> Option<&crate::sim_plan_executor::ScenePlanRuntime> {
        if let Some(sid) = self.view_to_scene.get(view_id) {
            return self.plan_runtimes.get(sid);
        }
        if self.plan_runtimes.len() == 1 {
            return self.plan_runtimes.values().next();
        }
        None
    }

    pub fn has_view(&self, view_id: &str) -> bool {
        self.known_views.contains(view_id)
            || self.gpu_surfaces.keys().any(|(vid, _)| vid == view_id)
    }

    pub fn pause_view(&mut self, view_id: &str) {
        self.last_wall_ms_by_view.remove(view_id);
        self.last_step_dt_by_view.remove(view_id);
    }

    pub fn reset_view(&mut self, view_id: &str) {
        self.gpu_surfaces.retain(|(vid, _), _| vid != view_id);
        if let Ok(mut cache) = self.overlay_cache_3d.lock() {
            cache.remove(view_id);
        }
        self.known_views.remove(view_id);
        self.last_wall_ms_by_view.remove(view_id);
        self.last_step_dt_by_view.remove(view_id);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(mgpu) = crate::sim_matter::matter_gpu_if_initialized() {
            mgpu.reset_view(self.owner_id, view_id);
            if let Some(rt) = self.runtime_for_view(view_id) {
                mgpu.reset_view(rt.gpu_owner_id, view_id);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(m3gpu) = crate::sim_matter_3d::matter3d_gpu_if_initialized() {
            m3gpu.reset_view(self.owner_id, view_id);
        }
    }

    pub fn sync_scene_plans(
        &mut self,
        plans: &HashMap<String, tutorlang::CompiledScenePlan>,
        scene_states: &HashMap<String, tutorlang::ModelState>,
    ) {
        self.plan_runtimes.retain(|sid, _| plans.contains_key(sid));
        for (sid, compiled) in plans {
            let need_init = self
                .plan_runtimes
                .get(sid)
                .is_none_or(|rt| rt.compiled.spec != compiled.spec);
            if need_init
                && let Ok(rt) =
                    crate::sim_plan_executor::ScenePlanRuntime::from_compiled(compiled.clone())
            {
                self.plan_runtimes.insert(sid.clone(), rt);
            }
            if let Some(rt) = self.plan_runtimes.get_mut(sid)
                && let Some(st) = scene_states.get(sid)
            {
                rt.sync_inputs_from_model_state(st);
            }
        }
    }

    pub fn step_plan_scenes_once(
        &mut self,
        active_scenes: Option<&HashSet<String>>,
        scene_states: &HashMap<String, tutorlang::ModelState>,
        speeds: &HashMap<String, f64>,
    ) {
        for (sid, rt) in &mut self.plan_runtimes {
            if active_scenes.is_some_and(|set| !set.contains(sid)) {
                continue;
            }
            if let Some(st) = scene_states.get(sid) {
                rt.sync_inputs_from_model_state(st);
            }
            let spd = speeds.get(sid).copied().unwrap_or(1.0);
            let _ = rt.step_tick(spd);
        }
    }

    pub fn reset_plan_scene(&mut self, scene_id: &str) {
        if let Some(rt) = self.plan_runtimes.get_mut(scene_id) {
            let _ = rt.reset();
        }
    }

    pub fn set_plan_scalar_value(
        &mut self,
        scene_id: &str,
        state_id: &str,
        channel: &str,
        val: f64,
    ) -> bool {
        if let Some(rt) = self.plan_runtimes.get_mut(scene_id) {
            return rt.inject_scalar_channel(state_id, channel, val).is_ok();
        }
        false
    }

    pub fn reset_all(&mut self) {
        self.gpu_surfaces.clear();
        for rt in self.plan_runtimes.values_mut() {
            let _ = rt.reset();
        }
        if let Ok(mut cache) = self.overlay_cache_3d.lock() {
            cache.clear();
        }
        #[cfg(not(target_arch = "wasm32"))]
        crate::scene_3d::gpu::clear_math3d_iosurfaces();
        self.known_views.clear();
        self.last_wall_ms_by_view.clear();
        self.last_step_dt_by_view.clear();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(mgpu) = crate::sim_matter::matter_gpu_if_initialized() {
            mgpu.release_owner(self.owner_id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(m3gpu) = crate::sim_matter_3d::matter3d_gpu_if_initialized() {
            m3gpu.clear_owner(self.owner_id);
        }
    }

    pub fn sync_view(&mut self, view_id: &str, tree: &SceneTree) {
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        if nodes.is_empty() {
            self.known_views.remove(view_id);
        } else {
            self.known_views.insert(view_id.to_owned());
        }
        let mut active_keys = HashSet::with_capacity(nodes.len());
        for node in nodes {
            active_keys.insert(node.id.clone());
        }
        self.gpu_surfaces
            .retain(|(vid, nid), _| vid != view_id || active_keys.contains(nid));
    }

    pub fn step_view(&mut self, view_id: &str, tree: &SceneTree, now_wall_ms: f64) -> bool {
        let (board_dirty, gpu_dirty) =
            self.step_view_split_scaled(view_id, tree, now_wall_ms, None, 1.0);
        board_dirty || gpu_dirty
    }

    pub(crate) fn step_view_split_scaled(
        &mut self,
        view_id: &str,
        tree: &SceneTree,
        now_wall_ms: f64,
        gpu_vp: Option<(MathViewport, f64, bool)>,
        time_scale: f64,
    ) -> (bool, bool) {
        let scale = time_scale.clamp(0.05, 6.0);
        let prev_ms = self.last_wall_ms_by_view.get(view_id).copied();
        let raw_dt_ms = match prev_ms {
            Some(prev) => (now_wall_ms - prev).clamp(0.0, 50.0),
            None => 0.0,
        };
        self.step_view_split_dt(view_id, tree, now_wall_ms, gpu_vp, raw_dt_ms * scale)
    }

    pub(crate) fn step_view_fixed_dt(
        &mut self,
        view_id: &str,
        tree: &SceneTree,
        now_wall_ms: f64,
        gpu_vp: Option<(MathViewport, f64, bool)>,
        forced_dt_ms: f64,
    ) -> (bool, bool) {
        self.step_view_split_dt(
            view_id,
            tree,
            now_wall_ms,
            gpu_vp,
            forced_dt_ms.clamp(1.0, 50.0),
        )
    }

    fn step_view_split_dt(
        &mut self,
        view_id: &str,
        tree: &SceneTree,
        now_wall_ms: f64,
        gpu_vp: Option<(MathViewport, f64, bool)>,
        eff_dt_ms: f64,
    ) -> (bool, bool) {
        self.sync_view(view_id, tree);
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        if nodes.is_empty() {
            self.last_wall_ms_by_view.remove(view_id);
            self.last_step_dt_by_view.remove(view_id);
            return (false, false);
        }
        let dt_ms = eff_dt_ms.clamp(0.0, 60.0);
        self.last_wall_ms_by_view
            .insert(view_id.to_owned(), now_wall_ms);
        self.last_step_dt_by_view
            .insert(view_id.to_owned(), dt_ms / 1000.0);

        let mut gpu_dirty = false;
        let mut board_dirty = false;
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let Some((vp, pixel_ratio, is_light)) = gpu_vp
            && let Some(mgpu) = crate::sim_matter::matter_gpu_if_initialized()
        {
            let gpu_renders: Vec<(String, u64, String, String, bool, f64, [f64; 4], u32, u32)> =
                if let Some(rt) = self.runtime_for_view(view_id) {
                    nodes
                        .iter()
                        .filter_map(|node| {
                            if node.opacity <= 0.01 {
                                return None;
                            }
                            let NodeGeom::ParticleProjection {
                                state_id,
                                bonds,
                                slice: None,
                                bounds_z: None,
                                ..
                            } = &node.geom
                            else {
                                return None;
                            };
                            let pts = rt.points.get(state_id)?;
                            if pts.is_3d || pts.last_gpu_seq == 0 {
                                return None;
                            }
                            let domain = [pts.bmin[0], pts.bmax[0], pts.bmin[1], pts.bmax[1]];
                            let (sx0, sy0) = vp.to_screen(domain[0], domain[3]);
                            let (sx1, sy1) = vp.to_screen(domain[1], domain[2]);
                            let out_w = ((sx1 - sx0).abs() as f64 * pixel_ratio.clamp(1.0, 2.5))
                                .round()
                                .clamp(16.0, 2048.0) as u32;
                            let out_h = ((sy1 - sy0).abs() as f64 * pixel_ratio.clamp(1.0, 2.5))
                                .round()
                                .clamp(16.0, 2048.0) as u32;
                            Some((
                                node.id.clone(),
                                rt.gpu_owner_id,
                                rt.compiled.spec.scene_id.clone(),
                                state_id.clone(),
                                *bonds,
                                node.opacity,
                                domain,
                                out_w,
                                out_h,
                            ))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
            for (nid, owner, src_sid, state_id, bonds, opacity, domain, out_w, out_h) in gpu_renders
            {
                if let Some(surf_id) = mgpu.render_world_for_viewport(
                    owner,
                    &src_sid,
                    &state_id,
                    view_id,
                    &nid,
                    bonds,
                    1.0,
                    opacity,
                    is_light,
                    [0.0, 0.0, 1.0, 1.0],
                    out_w,
                    out_h,
                ) {
                    let key = (view_id.to_owned(), nid);
                    let changed = self
                        .gpu_surfaces
                        .insert(key, (surf_id, domain))
                        .is_none_or(|(old_id, _)| old_id != surf_id);
                    gpu_dirty = true;
                    if changed {
                        board_dirty = true;
                    }
                }
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = gpu_vp;

        let has_cpu_nodes = nodes.iter().any(|n| {
            !self
                .gpu_surfaces
                .contains_key(&(view_id.to_owned(), n.id.clone()))
        });
        (board_dirty || has_cpu_nodes || !gpu_dirty, gpu_dirty)
    }

    /// 零拷贝 GPU 渲染层：发射 2D GPU IOSurface。
    pub(crate) fn draw_gpu_surfaces(
        &self,
        mut p: Painter,
        view_id: &str,
        tree: &SceneTree,
        vp: MathViewport,
    ) -> Painter {
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        for node in nodes {
            if node.opacity <= 0.01 {
                continue;
            }
            if !matches!(
                node.geom,
                NodeGeom::FieldProjection { .. } | NodeGeom::ParticleProjection { .. }
            ) {
                continue;
            }
            let key = (view_id.to_owned(), node.id.clone());
            let Some(&(surface_id, bounds)) = self.gpu_surfaces.get(&key) else {
                continue;
            };
            if surface_id == 0 {
                continue;
            }
            let (sx0, sy0) = vp.to_screen(bounds[0], bounds[3]);
            let (sx1, sy1) = vp.to_screen(bounds[1], bounds[2]);
            let dest = Bounds {
                origin: point(px(sx0.min(sx1)), px(sy0.min(sy1))),
                size: size(px((sx1 - sx0).abs()), px((sy1 - sy0).abs())),
            };
            if dest.size.width.0 > 1.0 && dest.size.height.0 > 1.0 {
                p = p.draw_gpu_surface(surface_id, dest);
            }
        }
        p
    }

    /// Pass 1（背景场层）：绘制 `FieldProjection(Heatmap)`。
    pub(crate) fn render_backdrop_fields(
        &self,
        mut p: Painter,
        view_id: &str,
        tree: &SceneTree,
        vp: MathViewport,
        target: crate::scene_renderer::RenderBackendTarget,
    ) -> Painter {
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        for node in nodes {
            if node.opacity <= 0.01 {
                continue;
            }
            let key = (view_id.to_owned(), node.id.clone());
            if let Some(&(surface_id, gpu_bounds)) = self.gpu_surfaces.get(&key) {
                if target == crate::scene_renderer::RenderBackendTarget::OffscreenRgba {
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    if let Some((w_px, h_px, pixels)) =
                        crate::gpu_surface::ring::read_surface_rgba(surface_id)
                    {
                        let (sx0, sy0) = vp.to_screen(gpu_bounds[0], gpu_bounds[3]);
                        let (sx1, sy1) = vp.to_screen(gpu_bounds[1], gpu_bounds[2]);
                        let dest = Bounds {
                            origin: point(px(sx0.min(sx1)), px(sy0.min(sy1))),
                            size: size(px((sx1 - sx0).abs()), px((sy1 - sy0).abs())),
                        };
                        if dest.size.width.0 > 1.0 && dest.size.height.0 > 1.0 {
                            p = p.draw_rgba(w_px, h_px, pixels, dest);
                        }
                        continue;
                    }
                    let _ = (surface_id, gpu_bounds);
                } else {
                    continue;
                }
            }
            if let NodeGeom::FieldProjection {
                state_id,
                channel,
                projection: FieldProjectionKind::Heatmap,
                bounds,
                cmap,
                range,
                slice,
                ..
            } = &node.geom
                && let Some(rt) = self.runtime_for_view(view_id)
                && let Some((w_px, h_px, pixels)) =
                    rt.render_grid_rgba_2d(state_id, channel, *slice, cmap, *range, node.opacity)
            {
                let dest_bounds = if let Some(sl) = *slice {
                    let bz = rt
                        .grids
                        .get(state_id)
                        .map(|g| [g.bmin[2], g.bmax[2]])
                        .unwrap_or([-1.0, 1.0]);
                    if sl.normal[1].abs() > 0.5 {
                        [bounds[0], bounds[1], bz[0], bz[1]]
                    } else if sl.normal[0].abs() > 0.5 {
                        [bounds[2], bounds[3], bz[0], bz[1]]
                    } else {
                        *bounds
                    }
                } else {
                    *bounds
                };
                let (sx0, sy0) = vp.to_screen(dest_bounds[0], dest_bounds[3]);
                let (sx1, sy1) = vp.to_screen(dest_bounds[1], dest_bounds[2]);
                let dest = Bounds {
                    origin: point(px(sx0.min(sx1)), px(sy0.min(sy1))),
                    size: size(px((sx1 - sx0).abs()), px((sy1 - sy0).abs())),
                };
                if dest.size.width.0 > 1.0 && dest.size.height.0 > 1.0 {
                    p = p.draw_rgba(w_px, h_px, Arc::from(pixels), dest);
                }
            }
        }
        p
    }

    /// Pass 2（前景实体层）：绘制速度箭头 `arrows`、流线 `streamlines`、粒子 `points`、刚体 `bodies` 与图 `edges`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_foreground_sims(
        &self,
        mut p: Painter,
        view_id: &str,
        tree: &SceneTree,
        vp: MathViewport,
        _default_stroke: SceneColor,
        is_light: bool,
        stroke_mul: f32,
    ) -> Painter {
        let Some(rt) = self.runtime_for_view(view_id) else {
            return p;
        };
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        for node in nodes {
            if node.opacity <= 0.01 {
                continue;
            }
            match &node.geom {
                NodeGeom::FieldProjection {
                    state_id,
                    vec_channels,
                    projection: FieldProjectionKind::Arrows { step, scale },
                    ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some((sx_s, sy_s, _)) =
                            resolve_grid_vec_slots(gr, vec_channels.as_deref())
                    {
                        let [nx, ny, _] = gr.dims;
                        let cells = gr.cells();
                        let stp = (*step as usize).max(2);
                        let col = if is_light {
                            rgba_hex(0x0f172a, (node.opacity * 0.75) as f32)
                        } else {
                            rgba_hex(0xe2e8f0, (node.opacity * 0.75) as f32)
                        };
                        p = p.stroke_color(col).line_width(1.2 * stroke_mul);
                        for iy in (stp / 2..ny).step_by(stp) {
                            let wy = gr.bmin[1] + (iy as f64 + 0.5) * gr.hy;
                            for ix in (stp / 2..nx).step_by(stp) {
                                let wx = gr.bmin[0] + (ix as f64 + 0.5) * gr.hx;
                                let idx = iy * nx + ix;
                                let vx = f64::from(gr.buf[sx_s * cells + idx]);
                                let vy = f64::from(gr.buf[sy_s * cells + idx]);
                                let spd = vx.hypot(vy);
                                if spd > 1e-4 {
                                    let len = (spd * 0.18 * scale).min(gr.hx * stp as f64 * 0.85);
                                    let (x0, y0) = vp.to_screen(wx, wy);
                                    let (x1, y1) =
                                        vp.to_screen(wx + vx / spd * len, wy + vy / spd * len);
                                    p = p.begin_path().move_to(x0, y0).line_to(x1, y1).stroke();
                                }
                            }
                        }
                    }
                }
                NodeGeom::FieldProjection {
                    state_id,
                    vec_channels,
                    projection: FieldProjectionKind::Streamlines { count },
                    cmap,
                    ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some((sx_s, sy_s, _)) =
                            resolve_grid_vec_slots(gr, vec_channels.as_deref())
                    {
                        let n_lines = (*count as usize).clamp(4, 160);
                        let grid_side = (n_lines as f64).sqrt().ceil() as usize;
                        let step_len = (gr.hx.min(gr.hy) * 0.65).max(1e-3);
                        let z_mid = 0.5 * (gr.bmin[2] + gr.bmax[2]);
                        for s in 0..n_lines {
                            let gx = s % grid_side.max(1);
                            let gy = s / grid_side.max(1);
                            let mut wx = gr.bmin[0]
                                + ((gx as f64 + 0.5) / grid_side.max(1) as f64)
                                    * (gr.bmax[0] - gr.bmin[0]);
                            let mut wy = gr.bmin[1]
                                + ((gy as f64 + 0.5) / grid_side.max(1) as f64)
                                    * (gr.bmax[1] - gr.bmin[1]);
                            let mut pts_scr: Vec<(f32, f32)> = Vec::with_capacity(28);
                            let mut max_spd = 0.0_f64;
                            for _ in 0..28 {
                                if wx < gr.bmin[0]
                                    || wx > gr.bmax[0]
                                    || wy < gr.bmin[1]
                                    || wy > gr.bmax[1]
                                {
                                    break;
                                }
                                pts_scr.push(vp.to_screen(wx, wy));
                                let vx = gr.sample_world(sx_s, wx, wy, z_mid, EdgeMode::Clamp);
                                let vy = gr.sample_world(sy_s, wx, wy, z_mid, EdgeMode::Clamp);
                                let spd = vx.hypot(vy);
                                max_spd = max_spd.max(spd);
                                if spd < 1e-4 {
                                    break;
                                }
                                wx += (vx / spd) * step_len;
                                wy += (vy / spd) * step_len;
                            }
                            if pts_scr.len() >= 2 {
                                let t = (max_spd * 0.4).clamp(0.1, 1.0);
                                let rgba =
                                    tutorlang::sample_scalar_colormap(cmap, t, node.opacity * 0.8);
                                let sc = SceneColor::rgba(
                                    f64::from(rgba[0]) / 255.0,
                                    f64::from(rgba[1]) / 255.0,
                                    f64::from(rgba[2]) / 255.0,
                                    f64::from(rgba[3]) / 255.0,
                                );
                                p = p
                                    .stroke_color(crate::color::scene_color_to_hsla(sc, 1.0))
                                    .line_width(1.25 * stroke_mul)
                                    .begin_path()
                                    .move_to(pts_scr[0].0, pts_scr[0].1);
                                for &(px_s, py_s) in &pts_scr[1..] {
                                    p = p.line_to(px_s, py_s);
                                }
                                p = p.stroke();
                            }
                        }
                    }
                }
                NodeGeom::ParticleProjection {
                    state_id,
                    bonds,
                    slice,
                    ..
                } => {
                    if self
                        .gpu_surfaces
                        .contains_key(&(view_id.to_owned(), node.id.clone()))
                    {
                        continue;
                    }
                    if let Some(pts) = rt.points.get(state_id) {
                        if *bonds && pts.count <= 600 {
                            let bond_col = if is_light {
                                rgba_hex(0x334155, 0.42 * node.opacity as f32)
                            } else {
                                rgba_hex(0xcbd5e1, 0.52 * node.opacity as f32)
                            };
                            p = p.stroke_color(bond_col).line_width(1.2 * stroke_mul);
                            for i in 0..pts.count {
                                let sig_i = pts.species[pts.sp_id[i]].sigma;
                                let (sx0, sy0) = vp.to_screen(pts.pos[i][0], pts.pos[i][1]);
                                for j in (i + 1)..pts.count {
                                    let sig_j = pts.species[pts.sp_id[j]].sigma;
                                    let cut = 0.5
                                        * (sig_i + sig_j)
                                        * crate::sim_matter_law::BOND_DIST_MULT;
                                    let dx = pts.pos[j][0] - pts.pos[i][0];
                                    let dy = pts.pos[j][1] - pts.pos[i][1];
                                    let dz = pts.pos[j][2] - pts.pos[i][2];
                                    if dx * dx + dy * dy + dz * dz < cut * cut {
                                        let (sx1, sy1) = vp.to_screen(pts.pos[j][0], pts.pos[j][1]);
                                        p = p
                                            .begin_path()
                                            .move_to(sx0, sy0)
                                            .line_to(sx1, sy1)
                                            .stroke();
                                    }
                                }
                            }
                        }
                        for i in 0..pts.count {
                            let pos = pts.pos[i];
                            if let Some(sl) = *slice {
                                let d = (pos[0] * sl.normal[0]
                                    + pos[1] * sl.normal[1]
                                    + pos[2] * sl.normal[2]
                                    - sl.offset)
                                    .abs();
                                if d > 0.45 {
                                    continue;
                                }
                            }
                            let sp = &pts.species[pts.sp_id[i]];
                            let (sx, sy) = vp.to_screen(pos[0], pos[1]);
                            let r_px = (0.45 * sp.sigma * vp.scale_x).max(2.2) as f32;
                            let fill = crate::color::scene_color_to_hsla(sp.color, node.opacity);
                            p = p
                                .fill_color(fill)
                                .begin_path()
                                .arc(sx, sy, r_px, 0.0, std::f32::consts::TAU)
                                .fill();
                        }
                    }
                }
                NodeGeom::BodyProjection { state_id, .. } => {
                    if let Some(bs) = rt.bodies.get(state_id) {
                        for b in &bs.bodies {
                            let fill_col = b
                                .decl
                                .fill
                                .or(node.fill)
                                .unwrap_or(SceneColor::rgba(0.22, 0.58, 0.96, 0.85));
                            let stroke_col = b
                                .decl
                                .stroke
                                .or(node.stroke)
                                .unwrap_or(SceneColor::rgba(1.0, 1.0, 1.0, 0.9));
                            let fill_hsla =
                                crate::color::scene_color_to_hsla(fill_col, node.opacity);
                            let stroke_hsla =
                                crate::color::scene_color_to_hsla(stroke_col, node.opacity);
                            for sh in b.world_shapes() {
                                match sh {
                                    tutorlang::SimObstacleSpec::Circle { center, radius } => {
                                        let (cx, cy) = vp.to_screen(center[0], center[1]);
                                        let r_px = (radius.abs() * vp.scale_x).max(2.0) as f32;
                                        p = p
                                            .fill_color(fill_hsla)
                                            .stroke_color(stroke_hsla)
                                            .line_width(1.4 * stroke_mul)
                                            .begin_path()
                                            .arc(cx, cy, r_px, 0.0, std::f32::consts::TAU)
                                            .fill()
                                            .stroke();
                                    }
                                    tutorlang::SimObstacleSpec::Rect {
                                        center,
                                        width,
                                        height,
                                        rot,
                                    } => {
                                        let hw = 0.5 * width;
                                        let hh = 0.5 * height;
                                        let (sr, cr) = rot.sin_cos();
                                        let corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)];
                                        let pts_scr: Vec<(f32, f32)> = corners
                                            .iter()
                                            .map(|&(lx, ly)| {
                                                let wx = center[0] + lx * cr - ly * sr;
                                                let wy = center[1] + lx * sr + ly * cr;
                                                vp.to_screen(wx, wy)
                                            })
                                            .collect();
                                        p = p
                                            .fill_color(fill_hsla)
                                            .stroke_color(stroke_hsla)
                                            .line_width(1.4 * stroke_mul)
                                            .begin_path()
                                            .move_to(pts_scr[0].0, pts_scr[0].1)
                                            .line_to(pts_scr[1].0, pts_scr[1].1)
                                            .line_to(pts_scr[2].0, pts_scr[2].1)
                                            .line_to(pts_scr[3].0, pts_scr[3].1)
                                            .close_path()
                                            .fill()
                                            .stroke();
                                    }
                                    tutorlang::SimObstacleSpec::Polygon { points }
                                        if points.len() >= 3 =>
                                    {
                                        let first = vp.to_screen(points[0][0], points[0][1]);
                                        p = p
                                            .fill_color(fill_hsla)
                                            .stroke_color(stroke_hsla)
                                            .line_width(1.4 * stroke_mul)
                                            .begin_path()
                                            .move_to(first.0, first.1);
                                        for v in &points[1..] {
                                            let s = vp.to_screen(v[0], v[1]);
                                            p = p.line_to(s.0, s.1);
                                        }
                                        p = p.close_path().fill().stroke();
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                NodeGeom::GraphProjection {
                    state_id,
                    color_channel,
                    cmap,
                    range,
                    node_radius,
                    edge_width,
                    show_nodes,
                    ..
                } => {
                    if let Some(gr) = rt.graphs.get(state_id) {
                        let x_ch = gr.node_channels.iter().position(|c| c == "x");
                        let y_ch = gr.node_channels.iter().position(|c| c == "y");
                        let node_xy = |u: usize| -> (f64, f64) {
                            let base = gr.node_pos.get(u).copied().unwrap_or([0.0; 3]);
                            let x = x_ch
                                .and_then(|ci| gr.cur_nodes.get(ci * gr.n_nodes + u))
                                .map(|&v| f64::from(v))
                                .unwrap_or(base[0]);
                            let y = y_ch
                                .and_then(|ci| gr.cur_nodes.get(ci * gr.n_nodes + u))
                                .map(|&v| f64::from(v))
                                .unwrap_or(base[1]);
                            (x, y)
                        };
                        let edge_hsla = crate::color::scene_color_to_hsla(
                            node.stroke
                                .unwrap_or(SceneColor::rgba(0.65, 0.72, 0.82, 0.7)),
                            node.opacity,
                        );
                        p = p
                            .stroke_color(edge_hsla)
                            .line_width((*edge_width as f32) * stroke_mul);
                        for &(a, b) in &gr.edges_ab {
                            if a < gr.n_nodes && b < gr.n_nodes {
                                let (ax0, ay0) = node_xy(a);
                                let (bx0, by0) = node_xy(b);
                                let (ax, ay) = vp.to_screen(ax0, ay0);
                                let (bx, by) = vp.to_screen(bx0, by0);
                                p = p.begin_path().move_to(ax, ay).line_to(bx, by).stroke();
                            }
                        }
                        if *show_nodes {
                            let ch_idx = color_channel
                                .as_deref()
                                .and_then(|c| gr.node_channels.iter().position(|x| x == c))
                                .unwrap_or(0);
                            let cm = cmap.as_deref().unwrap_or("viridis");
                            let (lo, hi) = range.map(|[a, b]| (a, b)).unwrap_or((0.0, 1.0));
                            let inv = 1.0 / (hi - lo).max(1e-9);
                            let r_px = (*node_radius * vp.scale_x).abs().max(3.0) as f32;
                            for u in 0..gr.n_nodes {
                                let v = gr
                                    .cur_nodes
                                    .get(ch_idx * gr.n_nodes + u)
                                    .copied()
                                    .unwrap_or(0.0) as f64;
                                let t = ((v - lo) * inv).clamp(0.0, 1.0);
                                let rgba = tutorlang::sample_scalar_colormap(cm, t, node.opacity);
                                let sc = SceneColor::rgba(
                                    f64::from(rgba[0]) / 255.0,
                                    f64::from(rgba[1]) / 255.0,
                                    f64::from(rgba[2]) / 255.0,
                                    f64::from(rgba[3]) / 255.0,
                                );
                                let (ux, uy) = node_xy(u);
                                let (sx, sy) = vp.to_screen(ux, uy);
                                p = p
                                    .fill_color(crate::color::scene_color_to_hsla(sc, 1.0))
                                    .begin_path()
                                    .arc(sx, sy, r_px, 0.0, std::f32::consts::TAU)
                                    .fill();
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        p
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_loupe_micro_details(
        &self,
        mut p: Painter,
        view_id: &str,
        tree: &SceneTree,
        loupe_vp: MathViewport,
        _zoom: f64,
        _is_light: bool,
        _stroke_mul: f32,
    ) -> Painter {
        let Some(rt) = self.runtime_for_view(view_id) else {
            return p;
        };
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        let Some(first_node) = nodes.first().copied() else {
            return p;
        };
        if let NodeGeom::ParticleProjection { state_id, .. } = &first_node.geom
            && let Some(pts) = rt.points.get(state_id)
        {
            for i in 0..pts.count {
                let sp = &pts.species[pts.sp_id[i]];
                let (sx, sy) = loupe_vp.to_screen(pts.pos[i][0], pts.pos[i][1]);
                let r_px = (0.45 * sp.sigma * loupe_vp.scale_x).max(2.2) as f32;
                let fill = crate::color::scene_color_to_hsla(sp.color, 0.98);
                p = p
                    .fill_color(fill)
                    .begin_path()
                    .arc(sx, sy, r_px, 0.0, std::f32::consts::TAU)
                    .fill();
            }
        }
        p
    }

    /// 提取 3D `domain.grid`（`volume(field.ch, ...)`）实时体积数据直连 `Math3DGpu` 体渲染器。
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn extract_3d_sim_volume(
        &self,
        view_id: &str,
        tree: &SceneTree,
        camera: tutorlang::SpatialProjection,
    ) -> Option<crate::scene_3d::gpu::VolumeRenderInput<'static>> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let rt = self.runtime_for_view(view_id)?;
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        for node in &nodes {
            if let NodeGeom::FieldProjection {
                projection: FieldProjectionKind::Volume { emission_scale },
                state_id,
                channel,
                cmap,
                range,
                ..
            } = &node.geom
                && let Some(gr) = rt.grids.get(state_id)
                && gr.dims[2] > 1
            {
                let [nx, ny, nz] = gr.dims;
                let cells = gr.cells();
                let mut raw = vec![0.0_f32; cells];
                if channel == "speed" {
                    let vx_s = gr
                        .scalar_slot("vel", Some(0))
                        .or_else(|| gr.scalar_slot("vx", None))?;
                    let vy_s = gr
                        .scalar_slot("vel", Some(1))
                        .or_else(|| gr.scalar_slot("vy", None))?;
                    let vz_s = gr
                        .scalar_slot("vel", Some(2))
                        .or_else(|| gr.scalar_slot("vz", None));
                    for i in 0..cells {
                        let vx = gr.buf[vx_s * cells + i];
                        let vy = gr.buf[vy_s * cells + i];
                        let vz = vz_s.map(|s| gr.buf[s * cells + i]).unwrap_or(0.0);
                        raw[i] = (vx * vx + vy * vy + vz * vz).sqrt();
                    }
                } else {
                    let slot = gr.scalar_slot(channel, None)?;
                    raw.copy_from_slice(&gr.buf[slot * cells..(slot + 1) * cells]);
                }
                let (lo, hi) = if let Some([a, b]) = *range {
                    (a, b)
                } else {
                    let mut vmin = f64::INFINITY;
                    let mut vmax = f64::NEG_INFINITY;
                    for &v in &raw {
                        if v.is_finite() {
                            vmin = vmin.min(f64::from(v));
                            vmax = vmax.max(f64::from(v));
                        }
                    }
                    if !vmin.is_finite() || (vmax - vmin).abs() < 1e-9 {
                        (0.0, 1.0)
                    } else {
                        (vmin, vmax)
                    }
                };
                let inv = 1.0 / (hi - lo).max(1e-9);
                let mut voxels = Vec::with_capacity(cells);
                for &v in &raw {
                    let t = ((f64::from(v) - lo) * inv).clamp(0.0, 1.0);
                    voxels.push((t * 255.0).round() as u8);
                }
                let mut h = DefaultHasher::new();
                state_id.hash(&mut h);
                channel.hash(&mut h);
                rt.tick.hash(&mut h);
                let vol = VolumeField3D {
                    nx: nx as u32,
                    ny: ny as u32,
                    nz: nz as u32,
                    cmap: cmap.clone(),
                    opacity: node.opacity.clamp(0.0, 2.0),
                    emission_scale: emission_scale.clamp(0.0, 4.0),
                    diverging: tutorlang::colormap_is_diverging(cmap),
                    dual_channel: false,
                    content_hash: h.finish(),
                    voxels: Arc::from(voxels),
                    gpu_program: None,
                };
                let p0 = camera.to_display([
                    gr.bmin[0].min(gr.bmax[0]),
                    gr.bmin[1].min(gr.bmax[1]),
                    gr.bmin[2].min(gr.bmax[2]),
                ]);
                let p1 = camera.to_display([
                    gr.bmin[0].max(gr.bmax[0]),
                    gr.bmin[1].max(gr.bmax[1]),
                    gr.bmin[2].max(gr.bmax[2]),
                ]);
                return Some(crate::scene_3d::gpu::VolumeRenderInput {
                    source: crate::scene_3d::gpu::VolumeSource::CpuOwned(vol),
                    display_min: [p0[0] as f32, p0[1] as f32, p0[2] as f32],
                    display_max: [p1[0] as f32, p1[1] as f32, p1[2] as f32],
                    light_dir: [0.42, 0.25, 0.87],
                });
            }
        }
        None
    }

    /// 3D 软光斑粒子缓冲提取入口（当前统一由 `build_3d_sim_overlay` 硬件实例化球体渲染）。
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn extract_3d_sim_sprites(
        &self,
        _view_id: &str,
        _tree: &SceneTree,
    ) -> Option<crate::scene_3d::gpu::SpriteRenderInput> {
        None
    }

    /// 统一 3D 仿真覆盖层构建器：支持 `surface`、`arrows`、`streamlines`、`points`、`bodies` 与 `edges`。
    pub(crate) fn build_3d_sim_overlay(
        &self,
        view_id: &str,
        tree: &SceneTree,
        camera: tutorlang::SpatialProjection,
        is_light: bool,
    ) -> Option<Arc<crate::scene_3d::mesh_builder::DynamicSim3D>> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        if nodes.is_empty() {
            return None;
        }

        let rt = self.runtime_for_view(view_id)?;
        let mut sh = DefaultHasher::new();
        is_light.hash(&mut sh);
        for axis in &camera.bounds {
            axis[0].to_bits().hash(&mut sh);
            axis[1].to_bits().hash(&mut sh);
        }
        rt.tick.hash(&mut sh);
        rt.sim_time.to_bits().hash(&mut sh);
        for node in &nodes {
            node.id.hash(&mut sh);
            node.opacity.to_bits().hash(&mut sh);
        }
        let salt = sh.finish();
        if let Ok(cache) = self.overlay_cache_3d.lock()
            && let Some((cached_salt, arc)) = cache.get(view_id)
            && *cached_salt == salt
        {
            return Some(Arc::clone(arc));
        }

        let mut mesh = crate::scene_3d::mesh_builder::GpuMesh::default();
        let mut spheres: Vec<SimSphereInstance> = Vec::new();
        let mut cylinders: Vec<SimCylInstance> = Vec::new();

        for node in nodes {
            if node.opacity <= 0.01 {
                continue;
            }
            match &node.geom {
                NodeGeom::FieldProjection {
                    state_id,
                    channel,
                    projection: FieldProjectionKind::Surface { scale },
                    bounds,
                    bounds_z,
                    cmap,
                    range,
                    ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some(slot) = gr.scalar_slot(channel, None)
                    {
                        let [nx, ny, _] = gr.dims;
                        let cells = gr.cells();
                        let zr = bounds_z.unwrap_or(camera.bounds[2]);
                        let solid = vec![0u8; nx * ny];
                        crate::sim_3d::append_scalar_relief_mesh(
                            *bounds,
                            nx,
                            ny,
                            &gr.buf[slot * cells..slot * cells + nx * ny],
                            &solid,
                            zr,
                            *scale,
                            cmap,
                            *range,
                            node.opacity,
                            &mut mesh,
                        );
                    }
                }
                NodeGeom::FieldProjection {
                    state_id,
                    vec_channels,
                    projection: FieldProjectionKind::Arrows { step, scale },
                    cmap,
                    ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some((sx_s, sy_s, sz_s)) =
                            resolve_grid_vec_slots(gr, vec_channels.as_deref())
                    {
                        let [nx, ny, nz] = gr.dims;
                        let cells = gr.cells();
                        let stp = (*step as usize).max(2);
                        let z_step = if nz > 1 { stp.min(nz) } else { 1 };
                        for iz in (0..nz).step_by(z_step) {
                            let wz = gr.bmin[2] + (iz as f64 + 0.5) * gr.hz;
                            for iy in (stp / 2..ny).step_by(stp) {
                                let wy = gr.bmin[1] + (iy as f64 + 0.5) * gr.hy;
                                for ix in (stp / 2..nx).step_by(stp) {
                                    let wx = gr.bmin[0] + (ix as f64 + 0.5) * gr.hx;
                                    let idx = (iz * ny + iy) * nx + ix;
                                    let vx = f64::from(gr.buf[sx_s * cells + idx]);
                                    let vy = f64::from(gr.buf[sy_s * cells + idx]);
                                    let vz = sz_s
                                        .map(|s| f64::from(gr.buf[s * cells + idx]))
                                        .unwrap_or(0.0);
                                    let spd = (vx * vx + vy * vy + vz * vz).sqrt();
                                    if spd > 1e-4 {
                                        let len = (spd * 0.2 * scale).min(gr.hx * stp as f64);
                                        let rgba = tutorlang::sample_scalar_colormap(
                                            cmap,
                                            (spd * 0.4).clamp(0.1, 1.0),
                                            node.opacity,
                                        );
                                        let col = [
                                            f32::from(rgba[0]) / 255.0,
                                            f32::from(rgba[1]) / 255.0,
                                            f32::from(rgba[2]) / 255.0,
                                            f32::from(rgba[3]) / 255.0,
                                        ];
                                        cylinders.push(SimCylInstance {
                                            a_radius: [wx as f32, wy as f32, wz as f32, 0.03],
                                            b_pad: [
                                                (wx + vx / spd * len) as f32,
                                                (wy + vy / spd * len) as f32,
                                                (wz + vz / spd * len) as f32,
                                                0.0,
                                            ],
                                            color: col,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                NodeGeom::FieldProjection {
                    state_id,
                    vec_channels,
                    projection: FieldProjectionKind::Streamlines { count },
                    cmap,
                    ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some((sx_s, sy_s, sz_s)) =
                            resolve_grid_vec_slots(gr, vec_channels.as_deref())
                    {
                        let n_lines = (*count as usize).clamp(4, 96);
                        let side = (n_lines as f64).cbrt().ceil().max(1.0) as usize;
                        let step_len = gr.hx.min(gr.hy).max(1e-3) * 0.7;
                        for s in 0..n_lines {
                            let gx = s % side;
                            let gy = (s / side) % side;
                            let gz = s / (side * side);
                            let mut wx = gr.bmin[0]
                                + ((gx as f64 + 0.5) / side as f64) * (gr.bmax[0] - gr.bmin[0]);
                            let mut wy = gr.bmin[1]
                                + ((gy as f64 + 0.5) / side as f64) * (gr.bmax[1] - gr.bmin[1]);
                            let mut wz = gr.bmin[2]
                                + ((gz as f64 + 0.5) / side as f64) * (gr.bmax[2] - gr.bmin[2]);
                            for _ in 0..18 {
                                let vx = gr.sample_world(sx_s, wx, wy, wz, EdgeMode::Clamp);
                                let vy = gr.sample_world(sy_s, wx, wy, wz, EdgeMode::Clamp);
                                let vz = sz_s
                                    .map(|sl| gr.sample_world(sl, wx, wy, wz, EdgeMode::Clamp))
                                    .unwrap_or(0.0);
                                let spd = (vx * vx + vy * vy + vz * vz).sqrt();
                                if spd < 1e-4 {
                                    break;
                                }
                                let nx_w = wx + (vx / spd) * step_len;
                                let ny_w = wy + (vy / spd) * step_len;
                                let nz_w = wz + (vz / spd) * step_len;
                                let rgba = tutorlang::sample_scalar_colormap(
                                    cmap,
                                    (spd * 0.4).clamp(0.1, 1.0),
                                    node.opacity * 0.85,
                                );
                                cylinders.push(SimCylInstance {
                                    a_radius: [wx as f32, wy as f32, wz as f32, 0.025],
                                    b_pad: [nx_w as f32, ny_w as f32, nz_w as f32, 0.0],
                                    color: [
                                        f32::from(rgba[0]) / 255.0,
                                        f32::from(rgba[1]) / 255.0,
                                        f32::from(rgba[2]) / 255.0,
                                        f32::from(rgba[3]) / 255.0,
                                    ],
                                });
                                wx = nx_w;
                                wy = ny_w;
                                wz = nz_w;
                            }
                            spheres.push(SimSphereInstance {
                                pos_radius: [wx as f32, wy as f32, wz as f32, 0.055],
                                color: [0.95, 0.85, 0.35, (0.9 * node.opacity) as f32],
                            });
                        }
                    }
                }
                NodeGeom::ParticleProjection {
                    state_id,
                    bonds,
                    slice: None,
                    ..
                } => {
                    if let Some(pts) = rt.points.get(state_id) {
                        for i in 0..pts.count {
                            let sp = &pts.species[pts.sp_id[i]];
                            let pos = pts.pos[i];
                            spheres.push(SimSphereInstance {
                                pos_radius: [
                                    pos[0] as f32,
                                    pos[1] as f32,
                                    pos[2] as f32,
                                    (0.45 * sp.sigma).max(0.04) as f32,
                                ],
                                color: [
                                    sp.color.r as f32,
                                    sp.color.g as f32,
                                    sp.color.b as f32,
                                    (sp.color.a * node.opacity) as f32,
                                ],
                            });
                        }
                        if *bonds && pts.count <= 800 {
                            let bond_col = if is_light {
                                [0.20, 0.25, 0.33, (0.55 * node.opacity) as f32]
                            } else {
                                [0.80, 0.84, 0.88, (0.60 * node.opacity) as f32]
                            };
                            for i in 0..pts.count {
                                let pi = pts.pos[i];
                                let sig_i = pts.species[pts.sp_id[i]].sigma;
                                for j in (i + 1)..pts.count {
                                    let pj = pts.pos[j];
                                    let sig_j = pts.species[pts.sp_id[j]].sigma;
                                    let cut = 0.5
                                        * (sig_i + sig_j)
                                        * crate::sim_matter_law::BOND_DIST_MULT;
                                    let dx = pj[0] - pi[0];
                                    let dy = pj[1] - pi[1];
                                    let dz = pj[2] - pi[2];
                                    if dx * dx + dy * dy + dz * dz < cut * cut {
                                        cylinders.push(SimCylInstance {
                                            a_radius: [
                                                pi[0] as f32,
                                                pi[1] as f32,
                                                pi[2] as f32,
                                                (0.14 * sig_i.min(sig_j)).max(0.02) as f32,
                                            ],
                                            b_pad: [pj[0] as f32, pj[1] as f32, pj[2] as f32, 0.0],
                                            color: bond_col,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                NodeGeom::BodyProjection { state_id, .. } => {
                    if let Some(bs) = rt.bodies.get(state_id) {
                        for b in &bs.bodies {
                            let c = b
                                .decl
                                .fill
                                .or(node.fill)
                                .unwrap_or(SceneColor::rgba(0.22, 0.58, 0.96, 0.9));
                            let col = [
                                c.r as f32,
                                c.g as f32,
                                c.b as f32,
                                (c.a * node.opacity) as f32,
                            ];
                            spheres.push(SimSphereInstance {
                                pos_radius: [
                                    b.pos[0] as f32,
                                    b.pos[1] as f32,
                                    b.pos[2] as f32,
                                    0.25,
                                ],
                                color: col,
                            });
                        }
                    }
                }
                NodeGeom::GraphProjection {
                    state_id,
                    color_channel,
                    cmap,
                    range,
                    node_radius,
                    show_nodes,
                    ..
                } => {
                    if let Some(gr) = rt.graphs.get(state_id) {
                        let x_ch = gr.node_channels.iter().position(|c| c == "x");
                        let y_ch = gr.node_channels.iter().position(|c| c == "y");
                        let z_ch = gr.node_channels.iter().position(|c| c == "z");
                        let node_xyz = |u: usize| -> [f32; 3] {
                            let base = gr.node_pos.get(u).copied().unwrap_or([0.0; 3]);
                            let x = x_ch
                                .and_then(|ci| gr.cur_nodes.get(ci * gr.n_nodes + u))
                                .copied()
                                .unwrap_or(base[0] as f32);
                            let y = y_ch
                                .and_then(|ci| gr.cur_nodes.get(ci * gr.n_nodes + u))
                                .copied()
                                .unwrap_or(base[1] as f32);
                            let z = z_ch
                                .and_then(|ci| gr.cur_nodes.get(ci * gr.n_nodes + u))
                                .copied()
                                .unwrap_or(base[2] as f32);
                            [x, y, z]
                        };
                        for &(a, b) in &gr.edges_ab {
                            if a < gr.n_nodes && b < gr.n_nodes {
                                let pa = node_xyz(a);
                                let pb = node_xyz(b);
                                cylinders.push(SimCylInstance {
                                    a_radius: [pa[0], pa[1], pa[2], 0.03],
                                    b_pad: [pb[0], pb[1], pb[2], 0.0],
                                    color: [0.65, 0.72, 0.82, (0.7 * node.opacity) as f32],
                                });
                            }
                        }
                        if *show_nodes {
                            let ch_idx = color_channel
                                .as_deref()
                                .and_then(|c| gr.node_channels.iter().position(|x| x == c))
                                .unwrap_or(0);
                            let cm = cmap.as_deref().unwrap_or("viridis");
                            let (lo, hi) = range.map(|[a, b]| (a, b)).unwrap_or((0.0, 1.0));
                            let inv = 1.0 / (hi - lo).max(1e-9);
                            for u in 0..gr.n_nodes {
                                let p3 = node_xyz(u);
                                let v = gr
                                    .cur_nodes
                                    .get(ch_idx * gr.n_nodes + u)
                                    .copied()
                                    .unwrap_or(0.0) as f64;
                                let rgba = tutorlang::sample_scalar_colormap(
                                    cm,
                                    ((v - lo) * inv).clamp(0.0, 1.0),
                                    node.opacity,
                                );
                                spheres.push(SimSphereInstance {
                                    pos_radius: [
                                        p3[0],
                                        p3[1],
                                        p3[2],
                                        (*node_radius).max(0.04) as f32,
                                    ],
                                    color: [
                                        f32::from(rgba[0]) / 255.0,
                                        f32::from(rgba[1]) / 255.0,
                                        f32::from(rgba[2]) / 255.0,
                                        f32::from(rgba[3]) / 255.0,
                                    ],
                                });
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if mesh.is_empty() && spheres.is_empty() && cylinders.is_empty() {
            return None;
        }
        let hash = crate::sim_3d::compute_dynamic_sim_hash(&mesh, &spheres, &cylinders, salt);
        mesh.hash = hash;
        let arc = Arc::new(crate::scene_3d::mesh_builder::DynamicSim3D {
            mesh,
            spheres,
            cylinders,
            hash,
        });
        if let Ok(mut cache) = self.overlay_cache_3d.lock() {
            if cache.len() >= 16 && !cache.contains_key(view_id) {
                cache.clear();
            }
            cache.insert(view_id.to_owned(), (salt, Arc::clone(&arc)));
        }
        Some(arc)
    }

    /// 求解器原生自省汇总：返回视图内所有物理仿真的结构化数值健康指标。
    pub(crate) fn inspect_view_sims(
        &self,
        view_id: &str,
        tree: &SceneTree,
    ) -> Vec<crate::inspect::SimInspect> {
        let Some(rt) = self.runtime_for_view(view_id) else {
            return Vec::new();
        };
        let mut nodes = Vec::new();
        collect_sim_nodes(&tree.nodes, &mut nodes);
        let mut out = Vec::new();
        for node in nodes {
            match &node.geom {
                NodeGeom::FieldProjection {
                    state_id, channel, ..
                } => {
                    if let Some(gr) = rt.grids.get(state_id)
                        && let Some(slot) = gr.scalar_slot(channel, None)
                    {
                        let cells = gr.cells();
                        let slice = &gr.buf[slot * cells..(slot + 1) * cells];
                        let mut vals = Vec::with_capacity(slice.len());
                        let mut nan_count = 0usize;
                        let mut sq_sum = 0.0_f64;
                        for &raw in slice {
                            let u = f64::from(raw);
                            if !u.is_finite() {
                                nan_count += 1;
                                continue;
                            }
                            vals.push(u);
                            sq_sum += u * u;
                        }
                        let u_min = vals.iter().copied().fold(f64::INFINITY, f64::min);
                        let u_max = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let u_rms = (sq_sum / vals.len().max(1) as f64).sqrt();
                        let mut abs_vals: Vec<f64> = vals.iter().map(|v| v.abs()).collect();
                        abs_vals.sort_by(|a, b| a.total_cmp(b));
                        let u_p95 =
                            abs_vals
                                .get(((abs_vals.len().saturating_sub(1)) as f64 * 0.95).round()
                                    as usize)
                                .copied()
                                .unwrap_or(0.0);
                        out.push(crate::inspect::SimInspect::Wave {
                            node_id: node.id.clone(),
                            nx: gr.dims[0],
                            ny: gr.dims[1],
                            sim_time: rt.sim_time,
                            u_min: if u_min.is_finite() { u_min } else { 0.0 },
                            u_max: if u_max.is_finite() { u_max } else { 0.0 },
                            u_rms,
                            u_p95,
                            near_source_max: u_max.abs().max(u_min.abs()),
                            far_field_rms: u_rms,
                            near_to_far_ratio: 1.0,
                            nan_count,
                        });
                    }
                }
                NodeGeom::ParticleProjection { state_id, .. } => {
                    if let Some(pts) = rt.points.get(state_id) {
                        let mut nan_count = 0usize;
                        let mut out_of_bounds = 0usize;
                        let mut ke_sum = 0.0_f64;
                        for i in 0..pts.count {
                            let pt = pts.pos[i];
                            let v = pts.vel[i];
                            if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
                                nan_count += 1;
                                continue;
                            }
                            if pt[0] < pts.bmin[0] - 0.15
                                || pt[0] > pts.bmax[0] + 0.15
                                || pt[1] < pts.bmin[1] - 0.15
                                || pt[1] > pts.bmax[1] + 0.15
                                || (pts.is_3d
                                    && (pt[2] < pts.bmin[2] - 0.15 || pt[2] > pts.bmax[2] + 0.15))
                            {
                                out_of_bounds += 1;
                            }
                            let m = pts.species[pts.sp_id[i]].mass;
                            ke_sum += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                        }
                        let dof = if pts.is_3d { 1.5 } else { 1.0 };
                        let temperature = ke_sum / (pts.count.max(1) as f64 * dof);
                        out.push(crate::inspect::SimInspect::Matter {
                            node_id: node.id.clone(),
                            dim: if pts.is_3d { 3 } else { 2 },
                            count: pts.count,
                            temperature,
                            pressure: temperature,
                            out_of_bounds,
                            nan_count,
                        });
                    }
                }
                _ => {}
            }
        }
        out
    }
}

/// 显微镜动态比例尺（1-2-5 自适应物理标尺 + 约化长度单位 σ + 可选显式抽样量级徽标）；
/// `centered = true` 用于正圆形光学目镜底缘居中排布，避免被圆弧裁切。
pub(crate) fn draw_microscope_scale_bar(
    mut p: Painter,
    vp: MathViewport,
    rect: Bounds<Points>,
    sampling_tag: Option<&str>,
    is_light: bool,
    centered: bool,
) -> Painter {
    let px_per_world = vp.scale.abs().max(1.0);
    let compact = centered || rect.size.width.0 < 175.0;
    let target_bar = if compact { 28.0 } else { 46.0 };
    let raw_world = target_bar / px_per_world;
    let exp = raw_world.log10().floor();
    let base = 10.0_f64.powf(exp);
    let frac = raw_world / base;
    let nice = if frac < 1.5 {
        1.0 * base
    } else if frac < 3.5 {
        2.0 * base
    } else if frac < 7.5 {
        5.0 * base
    } else {
        10.0 * base
    };
    let bar_px = (nice * px_per_world).clamp(18.0, if compact { 38.0 } else { 74.0 }) as f32;
    let label = if nice >= 1.0 {
        format!("{:.0} σ", nice)
    } else if nice >= 0.1 {
        format!("{:.1} σ", nice)
    } else {
        format!("{:.2} σ", nice)
    };

    let y_bar = rect.origin.y.0 + rect.size.height.0 - if centered { 14.0 } else { 12.0 };
    let (pill_bg, line_col, text_col) = if is_light {
        (
            rgba_hex(0xffffff, 0.88),
            rgba_hex(0x1e293b, 0.92),
            rgba_hex(0x0f172a, 0.95),
        )
    } else {
        (
            rgba_hex(0x0f172a, 0.86),
            rgba_hex(0xe2e8f0, 0.92),
            rgba_hex(0xf8fafc, 0.95),
        )
    };

    let full_text = match sampling_tag {
        Some(tag) if compact && tag.contains("10⁻⁸") => format!("{label} · ×10⁻⁸"),
        Some(tag) if centered && tag.contains("弹性") => format!("{label} · 媒质"),
        Some(tag) => format!("{label} · {tag}"),
        None => label,
    };
    let font_px = if compact { 9.2 } else { 10.0 };
    let text_w: f32 = full_text
        .chars()
        .map(|c| {
            if c.is_ascii() {
                font_px * 0.62
            } else if matches!(c, 'σ' | '·' | '×' | '⁻' | '⁰'..='⁹') {
                font_px * 0.72
            } else {
                font_px * 1.08
            }
        })
        .sum();
    let max_pill_w = if centered {
        (rect.size.width.0 * 0.72).max(56.0)
    } else {
        (rect.size.width.0 - 14.0).max(48.0)
    };
    let pill_w = (bar_px + 12.0 + text_w + 10.0).min(max_pill_w);
    let pill_x = if centered {
        rect.origin.x.0 + (rect.size.width.0 - pill_w) * 0.5
    } else {
        rect.origin.x.0 + 5.0
    };
    let x0 = pill_x + 4.0;
    let pill_rect = Bounds {
        origin: point(px(pill_x), px(y_bar - 12.5)),
        size: size(px(pill_w), px(19.0)),
    };
    let font_str = format!("500 {font_px}px {}", crate::fonts::BOARD_AXIS_FONT);

    p = p
        .save()
        .fill_color(pill_bg)
        .begin_path()
        .round_rect(pill_rect, px(9.5))
        .fill()
        .stroke_color(line_col)
        .line_width(1.5)
        .begin_path()
        .move_to(x0 + 2.0, y_bar - 6.0)
        .line_to(x0 + 2.0, y_bar - 2.0)
        .line_to(x0 + 2.0 + bar_px, y_bar - 2.0)
        .line_to(x0 + 2.0 + bar_px, y_bar - 6.0)
        .stroke()
        .font(&font_str)
        .fill_color(text_col)
        .text_align(CanvasTextAlign::Left)
        .text_baseline(CanvasTextBaseline::Middle)
        .fill_text(&full_text, x0 + bar_px + 7.0, y_bar - 3.0)
        .restore();
    p
}
