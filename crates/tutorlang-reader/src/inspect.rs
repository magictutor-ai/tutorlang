use std::collections::BTreeMap;

use nsh_core::{canvas::Drawing, prelude::*};
use serde::Serialize;

use crate::color::rgba_hex;
use crate::reader_state::PlayerState;
use crate::scene_2d::MathViewport;
use crate::scene_renderer::{
    RenderBackendTarget, inline_board_bounds, render_view_for_inspect, resolve_2d_bounds,
};

/// 3D/2D 相机覆盖配置（供 Inspect 按精确角度/倍率采样）。
#[derive(Clone, Debug, Default)]
pub struct InspectCameraOverride {
    pub yaw_rad: Option<f64>,
    pub pitch_rad: Option<f64>,
    pub zoom: Option<f64>,
}

impl InspectCameraOverride {
    /// 从命名预设构造 3D 视角：`default` / `iso` / `top` / `side` / `front`。
    pub fn from_preset(preset: &str) -> Self {
        match preset {
            "iso" => Self {
                yaw_rad: Some(-0.68),
                pitch_rad: Some(0.58),
                zoom: None,
            },
            "top" => Self {
                yaw_rad: Some(0.0),
                pitch_rad: Some(1.38),
                zoom: None,
            },
            "side" => Self {
                yaw_rad: Some(0.0),
                pitch_rad: Some(0.06),
                zoom: None,
            },
            "front" => Self {
                yaw_rad: Some(-std::f64::consts::FRAC_PI_2),
                pitch_rad: Some(0.18),
                zoom: None,
            },
            _ => Self::default(),
        }
    }
}

/// 显微镜覆盖配置（2D 使用世界坐标，3D 使用归一化屏幕坐标 `[0..1, 0..1]`）。
#[derive(Clone, Debug)]
pub struct InspectLoupeRequest {
    pub view_id: Option<String>,
    pub focus: [f64; 2],
    pub zoom: f64,
}

/// 统一 2D/3D 确定性快照与物理自省参数。
#[derive(Clone, Debug)]
pub struct InspectOptions {
    pub steps: usize,
    pub dt_ms: f64,
    pub state_overrides: Vec<(String, f64)>,
    pub views: Vec<String>,
    pub view_width: f64,
    pub view_height: f64,
    pub is_light: bool,
    pub camera: InspectCameraOverride,
    pub loupe: Option<InspectLoupeRequest>,
}

impl Default for InspectOptions {
    fn default() -> Self {
        Self {
            steps: 60,
            dt_ms: 25.0,
            state_overrides: Vec::new(),
            views: Vec::new(),
            view_width: 520.0,
            view_height: 420.0,
            is_light: true,
            camera: InspectCameraOverride::default(),
            loupe: None,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ProbeInspect {
    pub val: f64,
    pub vec: [f64; 2],
    pub pts_len: usize,
    pub pts_x_range: Option<[f64; 2]>,
    pub pts_y_range: Option<[f64; 2]>,
    pub nan_count: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind")]
pub enum SimInspect {
    Wave {
        node_id: String,
        nx: usize,
        ny: usize,
        sim_time: f64,
        u_min: f64,
        u_max: f64,
        u_rms: f64,
        u_p95: f64,
        near_source_max: f64,
        far_field_rms: f64,
        near_to_far_ratio: f64,
        nan_count: usize,
    },
    Fluid2D {
        node_id: String,
        nx: usize,
        ny: usize,
        mode: String,
        val_min: f64,
        val_max: f64,
        val_p95: f64,
        solid_fraction: f64,
        nan_count: usize,
    },
    Flow3D {
        node_id: String,
        nx: usize,
        ny: usize,
        nz: usize,
        speed_min: f64,
        speed_max: f64,
        speed_p95: f64,
        tracer_count: usize,
        ribbon_segments: usize,
        solid_fraction: f64,
        nan_count: usize,
    },
    Matter {
        node_id: String,
        dim: u8,
        count: usize,
        temperature: f64,
        pressure: f64,
        out_of_bounds: usize,
        nan_count: usize,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct Overlay3DInspect {
    pub vertices: usize,
    pub triangles: usize,
    pub spheres: usize,
    pub cylinders: usize,
    pub z_span: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CameraInspect {
    pub is_3d: bool,
    pub yaw_deg: Option<f64>,
    pub pitch_deg: Option<f64>,
    pub zoom: f64,
    pub declared_bounds_2d: Option<[f64; 4]>,
    pub visible_bounds_2d: Option<[f64; 4]>,
    pub aspect_expansion_ratio: Option<f64>,
    pub bounds_3d: Option<[[f64; 2]; 3]>,
    pub screen_fill_ratio: Option<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LoupeInspect {
    pub active: bool,
    pub zoom: f64,
    pub reticle_px: [f32; 3],
}

#[derive(Clone, Debug, Serialize)]
pub struct ViewInspect {
    pub view_id: String,
    pub is_3d: bool,
    pub width: f64,
    pub height: f64,
    pub camera: CameraInspect,
    pub loupe: Option<LoupeInspect>,
    pub sims: Vec<SimInspect>,
    pub overlay_3d: Option<Overlay3DInspect>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct InspectReport {
    pub steps: usize,
    pub dt_ms: f64,
    pub sim_time_sec: f64,
    pub diagnostics: Vec<String>,
    pub states: BTreeMap<String, f64>,
    pub probes: BTreeMap<String, ProbeInspect>,
    pub views: Vec<ViewInspect>,
    pub warnings: Vec<String>,
}

/// 同帧快照输出：包含结构化 JSON 报告、单视口矢量/位图组合 `Drawing` 与全课拼图 `Drawing`。
pub struct InspectOutput {
    pub report: InspectReport,
    pub composite_drawing: Drawing,
    pub composite_size: (f64, f64),
    pub per_view: Vec<(String, Drawing, f64, f64)>,
}

/// 对运行中的真实 `PlayerState` 执行同帧 2D/3D 物理与镜头自省，并构建供 `Painter::render` 直接光栅化的完整画板。
pub(crate) fn inspect_live_state(
    state: &PlayerState,
    view_sizes: &std::collections::HashMap<String, (f64, f64)>,
    view_filter: Option<&str>,
    is_light: bool,
    steps: usize,
    dt_ms: f64,
) -> (InspectReport, Painter, f64, f64) {
    let diagnostics: Vec<String> = state
        .diagnostics
        .iter()
        .map(|d| format!("L{}:{}: {}", d.line, d.column, d.message))
        .collect();

    let mut ordered_views: Vec<String> = Vec::new();
    for cmd in state.world.store.commands() {
        if state.d2_views.contains_key(&cmd.id) && !ordered_views.contains(&cmd.id) {
            ordered_views.push(cmd.id.clone());
        }
    }
    let mut extra_views: Vec<String> = state
        .d2_views
        .keys()
        .filter(|vid| !ordered_views.contains(vid))
        .cloned()
        .collect();
    extra_views.sort();
    ordered_views.extend(extra_views);

    let selected_views: Vec<String> = match view_filter {
        Some(want) if !want.is_empty() => ordered_views
            .into_iter()
            .filter(|vid| vid == want)
            .collect(),
        _ => ordered_views,
    };

    let mut states_map = BTreeMap::new();
    for v in state.d2_views.values() {
        for (k, val) in &v.state {
            if let Some(num) = val.as_f64() {
                states_map.insert(k.clone(), num);
            }
        }
    }
    let mut probes_map = BTreeMap::new();
    let mut global_warnings = Vec::new();
    if !diagnostics.is_empty() {
        global_warnings.push(format!(
            "[diagnostics] {} compile diagnostic(s)",
            diagnostics.len()
        ));
    }
    for (k, r) in &state.telemetry.probes {
        let mut nan_count = 0usize;
        if !r.val.is_finite() {
            nan_count += 1;
        }
        if !r.vec[0].is_finite() || !r.vec[1].is_finite() {
            nan_count += 1;
        }
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        let mut y_lo = f64::INFINITY;
        let mut y_hi = f64::NEG_INFINITY;
        for &[px, py] in &r.pts {
            if !px.is_finite() || !py.is_finite() {
                nan_count += 1;
                continue;
            }
            x_lo = x_lo.min(px);
            x_hi = x_hi.max(px);
            y_lo = y_lo.min(py);
            y_hi = y_hi.max(py);
        }
        if nan_count > 0 {
            global_warnings.push(format!(
                "[probe-nan] probe '{k}' has {nan_count} non-finite values"
            ));
        }
        probes_map.insert(
            k.clone(),
            ProbeInspect {
                val: r.val,
                vec: r.vec,
                pts_len: r.pts.len(),
                pts_x_range: x_lo.is_finite().then_some([x_lo, x_hi]),
                pts_y_range: y_lo.is_finite().then_some([y_lo, y_hi]),
                nan_count,
            },
        );
    }

    let mut view_reports = Vec::with_capacity(selected_views.len());
    let mut resolved_dims: Vec<(String, f64, f64)> = Vec::with_capacity(selected_views.len());
    for vid in &selected_views {
        let Some(v) = state.d2_views.get(vid) else {
            continue;
        };
        let (raw_w, raw_h) = view_sizes.get(vid).copied().unwrap_or((520.0, 420.0));
        let vw = raw_w.clamp(160.0, 1400.0);
        let vh = raw_h.clamp(120.0, 1000.0);
        resolved_dims.push((vid.clone(), vw, vh));
        let body = inline_board_bounds(vw, vh);
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        let view_cam = state.view_camera(vid);
        let sims = state.sims.inspect_view_sims(vid, &v.tree);
        let mut warnings = Vec::new();

        let (camera_inspect, overlay_3d) = if is_3d {
            let cam = crate::scene_3d::scene_3d_camera(
                &v.tree,
                body,
                &v.program.view_bounds,
                v.orbit_angles,
                &view_cam,
            );
            let [yaw, pitch] = view_cam.snapped_3d_angles(v.orbit_angles[0], v.orbit_angles[1]);
            let yaw_deg = yaw.to_degrees();
            let pitch_deg = pitch.to_degrees();
            let overlay = state.sims.build_3d_sim_overlay(vid, &v.tree, cam, is_light);
            let b = cam.bounds;
            let mut sx_lo = f64::INFINITY;
            let mut sx_hi = f64::NEG_INFINITY;
            let mut sy_lo = f64::INFINITY;
            let mut sy_hi = f64::NEG_INFINITY;
            for &x in &b[0] {
                for &y in &b[1] {
                    for &z in &b[2] {
                        let (px, py, _) = cam.project([x, y, z]);
                        sx_lo = sx_lo.min(px as f64);
                        sx_hi = sx_hi.max(px as f64);
                        sy_lo = sy_lo.min(py as f64);
                        sy_hi = sy_hi.max(py as f64);
                    }
                }
            }
            let fill_x = ((sx_hi - sx_lo) / vw).max(0.0);
            let fill_y = ((sy_hi - sy_lo) / vh).max(0.0);
            if pitch_deg.abs() < 12.0 {
                warnings.push(format!(
                    "[3d-flat-view] pitch={pitch_deg:.1}° is nearly edge-on"
                ));
            }
            if fill_y < 0.22 {
                warnings.push(format!(
                    "[3d-squashed] projected height ratio is only {:.0}%",
                    fill_y * 100.0
                ));
            }
            let ov_inspect = overlay.as_ref().map(|ov| {
                let z_span = if !ov.mesh.vertices.is_empty() {
                    let (lo, hi) = ov.mesh.vertices.iter().fold(
                        (f64::INFINITY, f64::NEG_INFINITY),
                        |(lo, hi), vtx| {
                            let z = vtx.position[2] as f64;
                            (lo.min(z), hi.max(z))
                        },
                    );
                    lo.is_finite().then_some([lo, hi])
                } else {
                    None
                };
                Overlay3DInspect {
                    vertices: ov.mesh.vertices.len(),
                    triangles: ov.mesh.indices.len() / 3,
                    spheres: ov.spheres.len(),
                    cylinders: ov.cylinders.len(),
                    z_span,
                }
            });
            if !sims.is_empty() && ov_inspect.is_none() {
                warnings
                    .push("[empty-3d-overlay] 3D view has sims but emitted 0 primitives".into());
            }
            (
                CameraInspect {
                    is_3d: true,
                    yaw_deg: Some(yaw_deg),
                    pitch_deg: Some(pitch_deg),
                    zoom: view_cam.zoom_3d,
                    declared_bounds_2d: None,
                    visible_bounds_2d: None,
                    aspect_expansion_ratio: None,
                    bounds_3d: Some(cam.bounds),
                    screen_fill_ratio: Some([fill_x, fill_y]),
                },
                ov_inspect,
            )
        } else {
            let declared = resolve_2d_bounds(&v.tree, v.program.bounds, &v.program.view_bounds);
            let eff = view_cam.apply_2d_bounds(declared);
            let vp = MathViewport::from_body_for_view(body, eff, &v.tree, &v.program.view_bounds);
            let visible = vp.visible_bounds();
            let rx = ((visible[1] - visible[0]) / (eff[1] - eff[0]).abs().max(1e-6)).abs();
            let ry = ((visible[3] - visible[2]) / (eff[3] - eff[2]).abs().max(1e-6)).abs();
            let expansion = rx.max(ry);
            if expansion > 2.5 {
                warnings.push(format!(
                    "[2d-aspect-blowup] visible bounds expanded {expansion:.1}x beyond declared bounds"
                ));
            }
            (
                CameraInspect {
                    is_3d: false,
                    yaw_deg: None,
                    pitch_deg: None,
                    zoom: view_cam.zoom_2d,
                    declared_bounds_2d: Some(eff),
                    visible_bounds_2d: Some(visible),
                    aspect_expansion_ratio: Some(expansion),
                    bounds_3d: None,
                    screen_fill_ratio: None,
                },
                None,
            )
        };

        for sim in &sims {
            match sim {
                SimInspect::Wave {
                    node_id,
                    near_source_max,
                    far_field_rms,
                    near_to_far_ratio,
                    nan_count,
                    ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] wave '{node_id}' has {nan_count} NaNs"));
                    }
                    if *near_source_max > 0.05 && *near_to_far_ratio > 20.0 {
                        warnings.push(format!(
                            "[wave-attenuation] wave '{node_id}' near_max={near_source_max:.3} vs far_rms={far_field_rms:.4} (ratio={near_to_far_ratio:.1}x)"
                        ));
                    }
                }
                SimInspect::Fluid2D {
                    node_id, nan_count, ..
                }
                | SimInspect::Flow3D {
                    node_id, nan_count, ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] flow '{node_id}' has {nan_count} NaNs"));
                    }
                }
                SimInspect::Matter {
                    node_id,
                    out_of_bounds,
                    nan_count,
                    ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] matter '{node_id}' has {nan_count} NaNs"));
                    }
                    if *out_of_bounds > 0 {
                        warnings.push(format!(
                            "[matter-oob] matter '{node_id}' has {out_of_bounds} out-of-bounds particles"
                        ));
                    }
                }
            }
        }

        let loupe_inspect = state
            .view_loupes
            .get(vid)
            .filter(|l| l.active)
            .and_then(|l| {
                state
                    .resolve_view_reticle(vid, body)
                    .map(|(rx, ry, r)| LoupeInspect {
                        active: true,
                        zoom: l.zoom,
                        reticle_px: [rx, ry, r],
                    })
            });

        for w in &warnings {
            global_warnings.push(format!("{vid}: {w}"));
        }

        view_reports.push(ViewInspect {
            view_id: vid.clone(),
            is_3d,
            width: vw,
            height: vh,
            camera: camera_inspect,
            loupe: loupe_inspect,
            sims,
            overlay_3d,
            warnings,
        });
    }

    let n = resolved_dims.len().max(1);
    let cols = if n <= 1 { 1 } else { 2 };
    let rows = n.div_ceil(cols);
    let cell_w = resolved_dims
        .iter()
        .map(|(_, w, _)| *w)
        .fold(0.0_f64, f64::max)
        .max(200.0);
    let cell_h = resolved_dims
        .iter()
        .map(|(_, _, h)| *h)
        .fold(0.0_f64, f64::max)
        .max(160.0);
    let gap = if n <= 1 { 0.0 } else { 14.0 };
    let pad = if n <= 1 { 0.0 } else { 14.0 };
    let comp_w = pad * 2.0 + cols as f64 * cell_w + (cols.saturating_sub(1)) as f64 * gap;
    let comp_h = pad * 2.0 + rows as f64 * cell_h + (rows.saturating_sub(1)) as f64 * gap;
    let page_bg = if is_light {
        rgba_hex(0xffffff, 1.0)
    } else {
        rgba_hex(0x0f172a, 1.0)
    };
    let mut comp_painter = Painter::new()
        .fill_color(page_bg)
        .begin_path()
        .rect(bounds(
            point(px(0.0), px(0.0)),
            size(px(comp_w as f32), px(comp_h as f32)),
        ))
        .fill();
    for (idx, (vid, vw, vh)) in resolved_dims.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let ox = (pad + col as f64 * (cell_w + gap)) as f32;
        let oy = (pad + row as f64 * (cell_h + gap)) as f32;
        comp_painter = comp_painter
            .save()
            .translate(ox, oy)
            .begin_path()
            .rect(bounds(
                point(px(0.0), px(0.0)),
                size(px(*vw as f32), px(*vh as f32)),
            ))
            .clip();
        comp_painter = render_view_for_inspect(
            comp_painter,
            state,
            vid,
            *vw,
            *vh,
            is_light,
            RenderBackendTarget::OffscreenRgba,
        );
        comp_painter = comp_painter.restore();
    }

    let report = InspectReport {
        steps,
        dt_ms,
        sim_time_sec: (steps as f64 * dt_ms) / 1000.0,
        diagnostics,
        states: states_map,
        probes: probes_map,
        views: view_reports,
        warnings: global_warnings,
    };
    (report, comp_painter, comp_w, comp_h)
}

/// 对任意 `.tutor` 源码执行确定性步进、全量 2D/3D 物理与镜头自省，并产出离线可光栅化的真实 `Drawing`。
pub fn inspect_source(source: &str, opts: &InspectOptions) -> InspectOutput {
    let mut state = PlayerState::from_source(source);
    let diagnostics: Vec<String> = state
        .diagnostics
        .iter()
        .map(|d| format!("L{}:{}: {}", d.line, d.column, d.message))
        .collect();

    // 1. 注入用户/Agent 指定的数值状态
    for (k, v) in &opts.state_overrides {
        let _ = state.set_numeric_state(k, *v);
    }

    // 2. 收集有序视口列表（遵循源码中命令声明顺序）
    let mut ordered_views: Vec<String> = Vec::new();
    for cmd in state.world.store.commands() {
        if state.d2_views.contains_key(&cmd.id) && !ordered_views.contains(&cmd.id) {
            ordered_views.push(cmd.id.clone());
        }
    }
    let mut extra_views: Vec<String> = state
        .d2_views
        .keys()
        .filter(|vid| !ordered_views.contains(vid))
        .cloned()
        .collect();
    extra_views.sort();
    ordered_views.extend(extra_views);
    let selected_views: Vec<String> = if opts.views.is_empty() {
        ordered_views
    } else {
        ordered_views
            .into_iter()
            .filter(|vid| opts.views.iter().any(|want| want == vid))
            .collect()
    };

    // 3. 注入相机与显微镜覆盖
    for vid in &selected_views {
        if opts.camera.yaw_rad.is_some()
            || opts.camera.pitch_rad.is_some()
            || opts.camera.zoom.is_some()
        {
            state.set_view_camera_angles(
                vid,
                opts.camera.yaw_rad,
                opts.camera.pitch_rad,
                opts.camera.zoom,
            );
        }
        if let Some(req) = &opts.loupe {
            let matches_view = req
                .view_id
                .as_deref()
                .map(|t| t == vid)
                .unwrap_or_else(|| selected_views.first().is_some_and(|f| f == vid));
            if matches_view {
                state.set_view_loupe(vid, req.focus, req.zoom, true);
            }
        }
    }

    // 4. 确定性物理步进
    state.step_deterministic(opts.steps, opts.dt_ms);

    // 5. 收集全部状态与声明式探针
    let mut states_map = BTreeMap::new();
    for v in state.d2_views.values() {
        for (k, val) in &v.state {
            if let Some(num) = val.as_f64() {
                states_map.insert(k.clone(), num);
            }
        }
    }
    let mut probes_map = BTreeMap::new();
    let mut global_warnings = Vec::new();
    if !diagnostics.is_empty() {
        global_warnings.push(format!(
            "[diagnostics] {} compile diagnostic(s)",
            diagnostics.len()
        ));
    }
    for (k, r) in &state.telemetry.probes {
        let mut nan_count = 0usize;
        if !r.val.is_finite() {
            nan_count += 1;
        }
        if !r.vec[0].is_finite() || !r.vec[1].is_finite() {
            nan_count += 1;
        }
        let mut x_lo = f64::INFINITY;
        let mut x_hi = f64::NEG_INFINITY;
        let mut y_lo = f64::INFINITY;
        let mut y_hi = f64::NEG_INFINITY;
        for &[px, py] in &r.pts {
            if !px.is_finite() || !py.is_finite() {
                nan_count += 1;
                continue;
            }
            x_lo = x_lo.min(px);
            x_hi = x_hi.max(px);
            y_lo = y_lo.min(py);
            y_hi = y_hi.max(py);
        }
        if nan_count > 0 {
            global_warnings.push(format!(
                "[probe-nan] probe '{k}' has {nan_count} non-finite values"
            ));
        }
        probes_map.insert(
            k.clone(),
            ProbeInspect {
                val: r.val,
                vec: r.vec,
                pts_len: r.pts.len(),
                pts_x_range: x_lo.is_finite().then_some([x_lo, x_hi]),
                pts_y_range: y_lo.is_finite().then_some([y_lo, y_hi]),
                nan_count,
            },
        );
    }

    // 6. 逐视口采集镜头/仿真/几何自省并渲染离屏真实画板
    let vw = opts.view_width.max(160.0);
    let vh = opts.view_height.max(120.0);
    let body = inline_board_bounds(vw, vh);
    let mut view_reports = Vec::with_capacity(selected_views.len());
    let mut per_view = Vec::with_capacity(selected_views.len());

    for vid in &selected_views {
        let Some(v) = state.d2_views.get(vid) else {
            continue;
        };
        let is_3d = v.program.view_bounds.is_3d
            || crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree);
        let view_cam = state.view_camera(vid);
        let sims = state.sims.inspect_view_sims(vid, &v.tree);
        let mut warnings = Vec::new();

        let (camera_inspect, overlay_3d) = if is_3d {
            let cam = crate::scene_3d::scene_3d_camera(
                &v.tree,
                body,
                &v.program.view_bounds,
                v.orbit_angles,
                &view_cam,
            );
            let [yaw, pitch] = view_cam.snapped_3d_angles(v.orbit_angles[0], v.orbit_angles[1]);
            let yaw_deg = yaw.to_degrees();
            let pitch_deg = pitch.to_degrees();
            let overlay = state
                .sims
                .build_3d_sim_overlay(vid, &v.tree, cam, opts.is_light);

            // 计算 3D 盒子 8 角点投影的屏幕占比
            let b = cam.bounds;
            let mut sx_lo = f64::INFINITY;
            let mut sx_hi = f64::NEG_INFINITY;
            let mut sy_lo = f64::INFINITY;
            let mut sy_hi = f64::NEG_INFINITY;
            for &x in &b[0] {
                for &y in &b[1] {
                    for &z in &b[2] {
                        let (px, py, _) = cam.project([x, y, z]);
                        sx_lo = sx_lo.min(px as f64);
                        sx_hi = sx_hi.max(px as f64);
                        sy_lo = sy_lo.min(py as f64);
                        sy_hi = sy_hi.max(py as f64);
                    }
                }
            }
            let fill_x = ((sx_hi - sx_lo) / vw).max(0.0);
            let fill_y = ((sy_hi - sy_lo) / vh).max(0.0);

            if pitch_deg.abs() < 12.0 {
                warnings.push(format!(
                    "[3d-flat-view] pitch={pitch_deg:.1}° is nearly edge-on"
                ));
            }
            if fill_y < 0.22 {
                warnings.push(format!(
                    "[3d-squashed] projected height ratio is only {:.0}%",
                    fill_y * 100.0
                ));
            }

            let ov_inspect = overlay.as_ref().map(|ov| {
                let z_span = if !ov.mesh.vertices.is_empty() {
                    let (lo, hi) = ov.mesh.vertices.iter().fold(
                        (f64::INFINITY, f64::NEG_INFINITY),
                        |(lo, hi), vtx| {
                            let z = vtx.position[2] as f64;
                            (lo.min(z), hi.max(z))
                        },
                    );
                    lo.is_finite().then_some([lo, hi])
                } else {
                    None
                };
                Overlay3DInspect {
                    vertices: ov.mesh.vertices.len(),
                    triangles: ov.mesh.indices.len() / 3,
                    spheres: ov.spheres.len(),
                    cylinders: ov.cylinders.len(),
                    z_span,
                }
            });
            if !sims.is_empty() && ov_inspect.is_none() {
                warnings
                    .push("[empty-3d-overlay] 3D view has sims but emitted 0 primitives".into());
            }
            (
                CameraInspect {
                    is_3d: true,
                    yaw_deg: Some(yaw_deg),
                    pitch_deg: Some(pitch_deg),
                    zoom: view_cam.zoom_3d,
                    declared_bounds_2d: None,
                    visible_bounds_2d: None,
                    aspect_expansion_ratio: None,
                    bounds_3d: Some(cam.bounds),
                    screen_fill_ratio: Some([fill_x, fill_y]),
                },
                ov_inspect,
            )
        } else {
            let declared = resolve_2d_bounds(&v.tree, v.program.bounds, &v.program.view_bounds);
            let eff = view_cam.apply_2d_bounds(declared);
            let vp = MathViewport::from_body_for_view(body, eff, &v.tree, &v.program.view_bounds);
            let visible = vp.visible_bounds();
            let rx = ((visible[1] - visible[0]) / (eff[1] - eff[0]).abs().max(1e-6)).abs();
            let ry = ((visible[3] - visible[2]) / (eff[3] - eff[2]).abs().max(1e-6)).abs();
            let expansion = rx.max(ry);
            if expansion > 2.5 {
                warnings.push(format!(
                    "[2d-aspect-blowup] visible bounds expanded {expansion:.1}x beyond declared bounds (declared={eff:?}, visible={visible:?})"
                ));
            }
            (
                CameraInspect {
                    is_3d: false,
                    yaw_deg: None,
                    pitch_deg: None,
                    zoom: view_cam.zoom_2d,
                    declared_bounds_2d: Some(eff),
                    visible_bounds_2d: Some(visible),
                    aspect_expansion_ratio: Some(expansion),
                    bounds_3d: None,
                    screen_fill_ratio: None,
                },
                None,
            )
        };

        // 检查物理仿真健康度
        for sim in &sims {
            match sim {
                SimInspect::Wave {
                    node_id,
                    near_source_max,
                    far_field_rms,
                    near_to_far_ratio,
                    nan_count,
                    ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] wave '{node_id}' has {nan_count} NaNs"));
                    }
                    if *near_source_max > 0.05 && *near_to_far_ratio > 20.0 {
                        warnings.push(format!(
                            "[wave-attenuation] wave '{node_id}' near_max={near_source_max:.3} vs far_rms={far_field_rms:.4} (ratio={near_to_far_ratio:.1}x)"
                        ));
                    }
                }
                SimInspect::Fluid2D {
                    node_id, nan_count, ..
                }
                | SimInspect::Flow3D {
                    node_id, nan_count, ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] flow '{node_id}' has {nan_count} NaNs"));
                    }
                }
                SimInspect::Matter {
                    node_id,
                    out_of_bounds,
                    nan_count,
                    ..
                } => {
                    if *nan_count > 0 {
                        warnings.push(format!("[sim-nan] matter '{node_id}' has {nan_count} NaNs"));
                    }
                    if *out_of_bounds > 0 {
                        warnings.push(format!(
                            "[matter-oob] matter '{node_id}' has {out_of_bounds} out-of-bounds particles"
                        ));
                    }
                }
            }
        }

        let loupe_inspect = state
            .view_loupes
            .get(vid)
            .filter(|l| l.active)
            .and_then(|l| {
                state
                    .resolve_view_reticle(vid, body)
                    .map(|(rx, ry, r)| LoupeInspect {
                        active: true,
                        zoom: l.zoom,
                        reticle_px: [rx, ry, r],
                    })
            });

        for w in &warnings {
            global_warnings.push(format!("{vid}: {w}"));
        }

        let view_painter = render_view_for_inspect(
            Painter::new(),
            &state,
            vid,
            vw,
            vh,
            opts.is_light,
            RenderBackendTarget::OffscreenRgba,
        );
        per_view.push((vid.clone(), view_painter.finish(), vw, vh));

        view_reports.push(ViewInspect {
            view_id: vid.clone(),
            is_3d,
            width: vw,
            height: vh,
            camera: camera_inspect,
            loupe: loupe_inspect,
            sims,
            overlay_3d,
            warnings,
        });
    }

    // 7. 生成全课并排合成画板（与 Studio 多列布局一致）
    let n = selected_views.len().max(1);
    let cols = if n <= 1 { 1 } else { 2 };
    let rows = n.div_ceil(cols);
    let gap = 16.0;
    let pad = 16.0;
    let comp_w = pad * 2.0 + cols as f64 * vw + (cols.saturating_sub(1)) as f64 * gap;
    let comp_h = pad * 2.0 + rows as f64 * vh + (rows.saturating_sub(1)) as f64 * gap;
    let page_bg = if opts.is_light {
        rgba_hex(0xffffff, 1.0)
    } else {
        rgba_hex(0x0f172a, 1.0)
    };
    let mut comp_painter = Painter::new()
        .fill_color(page_bg)
        .begin_path()
        .rect(bounds(
            point(px(0.0), px(0.0)),
            size(px(comp_w as f32), px(comp_h as f32)),
        ))
        .fill();
    for (idx, vid) in selected_views.iter().enumerate() {
        let col = idx % cols;
        let row = idx / cols;
        let ox = (pad + col as f64 * (vw + gap)) as f32;
        let oy = (pad + row as f64 * (vh + gap)) as f32;
        comp_painter = comp_painter
            .save()
            .translate(ox, oy)
            .begin_path()
            .rect(bounds(
                point(px(0.0), px(0.0)),
                size(px(vw as f32), px(vh as f32)),
            ))
            .clip();
        comp_painter = render_view_for_inspect(
            comp_painter,
            &state,
            vid,
            vw,
            vh,
            opts.is_light,
            RenderBackendTarget::OffscreenRgba,
        );
        comp_painter = comp_painter.restore();
    }

    let report = InspectReport {
        steps: opts.steps,
        dt_ms: opts.dt_ms,
        sim_time_sec: (opts.steps as f64 * opts.dt_ms) / 1000.0,
        diagnostics,
        states: states_map,
        probes: probes_map,
        views: view_reports,
        warnings: global_warnings,
    };

    InspectOutput {
        report,
        composite_drawing: comp_painter.finish(),
        composite_size: (comp_w, comp_h),
        per_view,
    }
}
