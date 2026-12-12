use super::*;
use crate::scene_renderer::hit_test_inline_d2_view;

#[test]
fn pure_interactive_script_has_no_beats_and_hits_group_children_and_animates_drop() {
    let src = r#"
sc = scene(title="纯交互")
v = sc.view(x=(0, 10), y=(0, 6), axes=False)
x = sc.input(2.0)
box_g = group(circle(at=(0.0, 0.0), r=0.8, fill=Color.blue), at=(x, 3.0)).on_drag(between([{"x": 2.0}, {"x": 8.0}]).drop_transition(200))
v.draw(box_g)
"#;
    let mut st = PlayerState::from_source(src);
    assert!(st.diagnostics.is_empty(), "{:?}", st.diagnostics);
    assert!(
        st.beats.is_empty(),
        "pure interactive demo must have 0 beats"
    );

    let view = st.d2_views.get("v").expect("v");
    // 屏幕尺寸 500x300 映射到 bounds (0,0,10,6)，中心 (2.0, 3.0) 落在画布左侧
    let hit = hit_test_inline_d2_view(
        "v",
        &view.tree,
        view.program.bounds,
        500.0,
        300.0,
        100.0,
        150.0,
    )
    .expect("hitting child circle inside group must return group id");
    assert_eq!(hit.node_id, "box_g");

    // 验证松手过渡动画推进与收尾
    let from_tree = view.tree.clone();
    let mut target_state = view.state.clone();
    target_state.insert("x".to_owned(), serde_json::json!(8.0));
    let to_tree = view.program.eval_tree(&target_state).unwrap();
    st.d2_views.get_mut("v").unwrap().transition = Some(D2SpringTransition {
        from_tree,
        to_tree,
        start_wall_ms: 1000.0,
        duration_ms: 200.0,
    });

    assert!(st.advance_d2_transitions(1100.0));
    let mid_x = st.d2_views["v"].tree.get("box_g").unwrap().transform.x;
    assert!(
        mid_x > 2.0 && mid_x < 8.0,
        "expected mid interpolation, got {mid_x}"
    );

    assert!(st.advance_d2_transitions(1250.0));
    assert!(st.d2_views["v"].transition.is_none());
    let end_x = st.d2_views["v"].tree.get("box_g").unwrap().transform.x;
    assert!((end_x - 8.0).abs() < 1e-6);

    // 验证未传 view title 时继承 scene 标题（而不是变量名 "v"）
    let blocks = crate::document::build_document_blocks(&st.world, &st.timeline);
    let scene_title = blocks.iter().find_map(|b| match b {
        crate::document::DocBlock::SceneRef { title, .. } => Some(title.as_str()),
        _ => None,
    });
    assert_eq!(scene_title, Some("纯交互"));
}

#[test]
fn explore_pause_protects_board_state_and_restores_smoothly() {
    let src = r##"
md("# 向量基础")
sc = scene(title="拖拽探索")
v = sc.view(x=(0, 10), y=(0, 6), axes=False)
x = sc.input(2.0)
box_g = group(circle(at=(0.0, 0.0), r=0.8, fill=Color.blue), at=(x, 3.0)).on_drag(between([{"x": 2.0}, {"x": 8.0}]))
v.draw(box_g)
md("拖动蓝色圆点试试看。").say()
"##;
    let mut st = PlayerState::from_source(src);
    assert!(!st.beats.is_empty());
    assert!(!st.expand_all);

    // 模拟用户在播放中拖拽并进入探索暂停
    st.enter_explore("v", 300.0);
    assert!(matches!(
        st.playback_mode,
        PlaybackMode::PausedForExplore { ref board_id, origin_time_ms, modified: true }
        if board_id == "v" && (origin_time_ms - 300.0).abs() < 1e-6
    ));
    {
        let view = st.d2_views.get_mut("v").unwrap();
        view.state.insert("x".to_owned(), serde_json::json!(7.5));
        view.tree = view.program.eval_tree(&view.state).unwrap();
    }

    // 关键回归验证：松手后再次调用 sync_world_to_time 绝不能把用户拖出的 x=7.5 覆写回 2.0
    st.sync_world_to_time(350.0);
    assert_eq!(
        st.d2_views["v"].state.get("x"),
        Some(&serde_json::json!(7.5))
    );
    assert!((st.d2_views["v"].tree.get("box_g").unwrap().transform.x - 7.5).abs() < 1e-6);

    // 点击「还原并继续讲解」：启动 450ms 平滑还原
    let dur = restore_transition_ms(1.0);
    assert!((dur - 450.0).abs() < 1e-6);
    assert!(st.restore_board_to_timeline("v", 350.0, 1000.0, dur));
    assert!(!st.is_board_explored("v"));
    assert!(st.advance_d2_transitions(1200.0));
    let mid_x = st.d2_views["v"].tree.get("box_g").unwrap().transform.x;
    assert!(
        mid_x > 2.0 && mid_x < 7.5,
        "expected smooth restore, got {mid_x}"
    );
    assert!(st.advance_d2_transitions(1500.0));
    let end_x = st.d2_views["v"].tree.get("box_g").unwrap().transform.x;
    assert!((end_x - 2.0).abs() < 1e-6);
}

#[test]
fn high_water_mark_and_scrub_sync_modified_board() {
    let src = r###"
md("# 高水位测试")
md("## 第一节")
sc1 = scene(title="图一")
v1 = sc1.view(x=(0, 10), y=(0, 6), axes=False)
x = sc1.input(1.0)
v1.draw(circle(at=(x, 3.0), r=0.5, fill=Color.blue))
md("第一节讲解内容。").say()
md("## 第二节\n\n$$a^2 + b^2 = c^2$$\n\n第二节公式推导。").say()
"###;
    let mut st = PlayerState::from_source(src);
    let blocks = crate::document::build_document_blocks(&st.world, &st.timeline);
    let total = st.timeline.total_duration_ms();
    assert!(blocks.len() >= 4);

    // 播放到末尾后回拖到 0ms：高水位保留全部块不塌缩
    st.sync_world_to_time(total);
    assert!(st.high_water_mark_ms >= total - 1.0);
    st.enter_explore("v1", total);
    st.d2_views
        .get_mut("v1")
        .unwrap()
        .state
        .insert("x".to_owned(), serde_json::json!(9.0));

    let clamped = st.scrub_to_time(0.0, 5000.0);
    assert!((clamped - 0.0).abs() < 1e-6);
    assert_eq!(
        crate::document::visible_block_count(&blocks, 0.0, st.high_water_mark_ms, false),
        blocks.len()
    );
    assert!(!st.is_board_explored("v1"));
    assert_eq!(st.active_toast(5200.0), Some("已同步至当前进度状态"));
    assert_eq!(st.active_toast(7000.0), None);
}

#[test]
fn rate_scaled_timings_respect_bounds() {
    assert!((gate_auto_resume_delay_ms(1.0) - 1200.0).abs() < 1e-6);
    assert!((gate_auto_resume_delay_ms(2.0) - 600.0).abs() < 1e-6);
    assert!((gate_auto_resume_delay_ms(4.0) - 500.0).abs() < 1e-6);
    assert!((restore_transition_ms(1.0) - 450.0).abs() < 1e-6);
    assert!((restore_transition_ms(2.0) - 225.0).abs() < 1e-6);
    assert!((scroll_duration_ms(1.0) - 320.0).abs() < 1e-6);
    assert!((scroll_duration_ms(2.0) - 160.0).abs() < 1e-6);
}

#[test]
fn propagate_scene_state_syncs_only_shared_keys_and_protects_siblings_from_snapback() {
    let src = r#"
sc = scene()
x = sc.input(1.0)
v1 = sc.view(title="2D", x=(0, 5), y=(-2, 2))
v2 = sc.view(title="3D", x=(0, 5), y=(-2, 2), z=(-2, 2))
v1.draw(point(at=(x, 0), fill=Color.red).on_drag(vary("x", min=0.0, max=5.0)))
v2.draw(circle(at=(x, 0, 0), r=1.0, normal=(1, 0, 0), fill=Color.blue))
md("观察两个视图的联动。")
"#;
    let mut st = PlayerState::from_source(src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    assert!(st.d2_views["v1"].program.shared_state_keys.contains("x"));

    // 模拟拖拽 v1 改变共享键 x
    st.d2_views
        .get_mut("v1")
        .unwrap()
        .state
        .insert("x".to_owned(), serde_json::json!(3.5));
    st.propagate_scene_state("v1");

    // 共享键 x 应同步到 v2，且 v2 被纳入 explored_boards 防止回弹
    assert_eq!(
        st.d2_views["v2"].state.get("x"),
        Some(&serde_json::json!(3.5))
    );
    assert!(
        st.is_board_explored("v2"),
        "sibling view must be protected from timeline snapback"
    );
    assert!(st.d2_views["v2"].transition.is_none());

    // 触发 sync_world_to_time 后，v2 仍保留联动值 3.5（不回弹）
    st.sync_world_to_time(0.0);
    assert_eq!(
        st.d2_views["v2"].state.get("x"),
        Some(&serde_json::json!(3.5))
    );
}

#[test]
fn unified_view_camera_supports_2d_pan_anchored_zoom_3d_snap_and_smooth_reset() {
    let base = [-6.0, 6.0, -4.0, 4.0];
    let mut cam = ViewCameraState::default();
    assert!(!cam.is_modified());

    // 1. 2D 空白区平移
    cam.pan_2d = [2.0, -1.0];
    assert_eq!(cam.apply_2d_bounds(base), [-4.0, 8.0, -5.0, 3.0]);
    assert!(cam.is_modified());

    // 2. 2D 协同定点缩放（保持鼠标处数学坐标不动）
    let before = cam.apply_2d_bounds(base);
    let anchor_nx = 0.25;
    let anchor_ny = 0.75;
    let wx_before = before[0] + anchor_nx * (before[1] - before[0]);
    let wy_before = before[3] - anchor_ny * (before[3] - before[2]);
    cam.zoom_2d_at(base, anchor_nx, anchor_ny, 2.0);
    let after = cam.apply_2d_bounds(base);
    let wx_after = after[0] + anchor_nx * (after[1] - after[0]);
    let wy_after = after[3] - anchor_ny * (after[3] - after[2]);
    assert!((wx_before - wx_after).abs() < 1e-6);
    assert!((wy_before - wy_after).abs() < 1e-6);

    // 3. 3D Z-up 仰角限幅 (±85°) 与正视图轻磁吸 (±5°)
    cam.orbit_delta = [0.03, 0.02]; // 落在 0° ±5° 内，轻磁吸到正侧视 0.0
    let [sy, sp] = cam.snapped_3d_angles(0.0, 0.0);
    assert!((sy - 0.0).abs() < 1e-6);
    assert!((sp - 0.0).abs() < 1e-6);

    cam.orbit_delta = [0.0, 3.0]; // 超过 +85°，钳位在 MAX_PITCH_RAD
    let [_, sp_clamped] = cam.snapped_3d_angles(0.0, 0.0);
    assert!((sp_clamped - ViewCameraState::MAX_PITCH_RAD).abs() < 1e-6);

    // 4. 240ms 平滑复位归零
    cam.zoom_3d = 1.8;
    cam.start_reset(1000.0, 240.0);
    assert!(cam.advance(1120.0));
    assert!(cam.is_modified(), "mid-reset should still be interpolating");
    assert!(cam.advance(1250.0));
    assert!(
        !cam.is_modified(),
        "end of 240ms reset should return to identity"
    );
    assert_eq!(cam.apply_2d_bounds(base), base);
}

#[test]
fn black_hole_3d_photon_source_hits_unprojects_and_drags_state_b() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/demos/black-hole-spacetime.tutor");
    let src = std::fs::read_to_string(&path).expect("read black-hole-spacetime.tutor");
    let st = PlayerState::from_source(&src);
    assert!(st.diagnostics.is_empty(), "{:?}", st.diagnostics);
    let view = st.d2_views.get("v").expect("v");
    let body = crate::scene_renderer::inline_board_bounds(600.0, 500.0);
    let cam_state = st.view_camera("v");
    let camera = crate::scene_3d::scene_3d_camera(
        &view.tree,
        body,
        &view.program.view_bounds,
        view.orbit_angles,
        &cam_state,
    );
    // 投影光子源当前 3D 位置并执行屏幕命中拾取
    let b0 = view.state["b"].as_f64().unwrap();
    let z0 = -2.4 / (3.8_f64 * 3.8 + b0 * b0 + 0.42).sqrt() + 0.56;
    let (sx0, sy0, _) = camera.project([-3.8, b0, z0]);
    let (hit_id, world_3d) =
        crate::scene_3d::hit_test_3d_draggable(&view.tree, camera, f64::from(sx0), f64::from(sy0))
            .expect("should hit 3D photon emitter point");
    assert!((world_3d[1] - b0).abs() < 1e-4);

    // 启动 3D 屏幕空间 DragSession 并向 b = 0.8 方向拖动
    let mut sess = tutorlang::DragSession::begin_3d_screen(
        &hit_id,
        &view.state,
        &view.tree,
        std::sync::Arc::new(move |p3| {
            let (px, py, _) = camera.project(p3);
            [f64::from(px), f64::from(py)]
        }),
        |s| view.program.eval_tree(s),
    )
    .expect("begin 3d screen drag");
    let z_target = -2.4 / (3.8_f64 * 3.8 + 0.8 * 0.8 + 0.42).sqrt() + 0.56;
    let (sx1, sy1, _) = camera.project([-3.8, 0.8, z_target]);
    let df = sess
        .update([f64::from(sx1), f64::from(sy1)], |s| {
            view.program.eval_tree(s)
        })
        .expect("update drag");
    // 静态图元（时空弯曲曲面、黑洞球体、吸积盘圆环）必须命中 SceneProgram::dep_cache
    assert!(
        !view.program.dep_cache.lock().unwrap().is_empty(),
        "black-hole static primitives (surface/sphere/circles) must be memoized across drags"
    );
    let mesh = crate::scene_3d::mesh_builder::build_scene_tree_mesh(
        &df.tree, camera, true, true, true, None, true, false, None, None,
    );
    assert!(
        mesh.vertices.len() < 16_000,
        "indexed tube strips must keep black-hole mesh compact, got {} verts",
        mesh.vertices.len()
    );
    let b1 = df.preview_state["b"].as_f64().unwrap();
    assert!(
        (b1 - 0.8).abs() < 0.15,
        "dragging photon source must move state b from {b0} to ~0.8, got {b1}"
    );
}

#[test]
fn black_hole_3d_multi_angle_pbr_render() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/demos/black-hole-spacetime.tutor");
    let src = std::fs::read_to_string(&path).expect("read black-hole-spacetime.tutor");
    let st = PlayerState::from_source(&src);
    assert!(st.diagnostics.is_empty(), "{:?}", st.diagnostics);
    let view = st.d2_views.get("v").expect("v");
    let body = crate::scene_renderer::inline_board_bounds(720.0, 560.0);
    let cam_state = st.view_camera("v");

    // 三个代表性观察视角：正侧俯视、高角度等轴测、低角度仰望漏斗底
    let angles: [(&str, [f64; 2]); 3] = [
        ("camera_front", [0.18, 0.36]),
        ("iso_high", [-0.62, 0.58]),
        ("low_funnel", [0.78, 0.14]),
    ];
    let dump_dir = std::env::var("TUTORLANG_DUMP_VIEWS").ok();
    for (name, orbit) in angles {
        let camera = crate::scene_3d::scene_3d_camera(
            &view.tree,
            body,
            &view.program.view_bounds,
            orbit,
            &cam_state,
        );
        let mesh = crate::scene_3d::mesh_builder::build_scene_tree_mesh(
            &view.tree, camera, true, true, true, None, true, false, None, None,
        );
        assert!(!mesh.is_empty());
        let (w, h) = (960u32, 740u32);
        let Some(rgba) = crate::scene_3d::gpu::render_math3d_offscreen(
            &mesh,
            camera,
            body.width as f32,
            body.height as f32,
            w,
            h,
        ) else {
            return;
        };
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let mut lumas: Vec<u8> = Vec::new();
        for px in rgba.chunks_exact(4) {
            if px[3] > 20 {
                // 预乘 RGBA 合成到白色后的近似亮度，用于验证立体明暗对比度（防止环境光过高洗白画面）
                let a = px[3] as f32 / 255.0;
                let bg = 255.0 * (1.0 - a);
                let r = (px[0] as f32 + bg).clamp(0.0, 255.0);
                let g = (px[1] as f32 + bg).clamp(0.0, 255.0);
                let b = (px[2] as f32 + bg).clamp(0.0, 255.0);
                lumas.push((0.299 * r + 0.587 * g + 0.114 * b) as u8);
            }
        }
        assert!(
            lumas.len() > 5000,
            "{name} should render substantial 3D pixels, got {}",
            lumas.len()
        );
        lumas.sort_unstable();
        let p05 = lumas[lumas.len() * 5 / 100];
        let p95 = lumas[lumas.len() * 95 / 100];
        assert!(
            p95.saturating_sub(p05) >= 90,
            "{name} should maintain rich PBR contrast (p05={p05}, p95={p95})"
        );
        if let Some(dir) = &dump_dir {
            let out_ppm = format!("{dir}/bh_{name}.ppm");
            let mut buf = Vec::with_capacity((w * h * 3 + 32) as usize);
            buf.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
            for px in rgba.chunks_exact(4) {
                // 预乘 RGBA 合成到纯白画布背景上
                let a = px[3] as f32 / 255.0;
                let bg = 255.0 * (1.0 - a);
                buf.push((px[0] as f32 + bg).clamp(0.0, 255.0) as u8);
                buf.push((px[1] as f32 + bg).clamp(0.0, 255.0) as u8);
                buf.push((px[2] as f32 + bg).clamp(0.0, 255.0) as u8);
            }
            std::fs::write(&out_ppm, buf).expect("write ppm");
        }
    }
}

#[test]
fn three_axis_z_drag_and_state_driver_cooperation() {
    // 1. 验证 3D 屏幕空间拖拽原生支持垂直 Z 轴点 C(0, 0, cz)
    let src_axis = include_str!("../../../lessons/parity/three-axis-point-parity.tutor");
    let st_axis = PlayerState::from_source(src_axis);
    assert!(
        st_axis.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st_axis.diagnostics
    );
    let view = st_axis.d2_views.values().next().expect("3d axis view");
    let body = tutorlang::CanvasRect {
        x: 0.0,
        y: 0.0,
        width: 600.0,
        height: 500.0,
    };
    let cam = crate::scene_3d::scene_3d_camera(
        &view.tree,
        body,
        &view.program.view_bounds,
        view.orbit_angles,
        &ViewCameraState::default(),
    );
    let (sx0, sy0, _) = cam.project([0.0, 0.0, 2.5]);
    let (hit_id, world_3d) =
        crate::scene_3d::hit_test_3d_draggable(&view.tree, cam, f64::from(sx0), f64::from(sy0))
            .expect("must hit Z-axis point C(0,0,2.5)");
    assert!((world_3d[2] - 2.5).abs() < 1e-3);
    let mut sess = tutorlang::DragSession::begin_3d_screen(
        &hit_id,
        &view.state,
        &view.tree,
        std::sync::Arc::new(move |p3| {
            let (px, py, _) = cam.project(p3);
            [f64::from(px), f64::from(py)]
        }),
        |s| view.program.eval_tree(s),
    )
    .expect("begin 3d z-axis drag");
    let (sx1, sy1, _) = cam.project([0.0, 0.0, -1.2]);
    let df = sess
        .update([f64::from(sx1), f64::from(sy1)], |s| {
            view.program.eval_tree(s)
        })
        .expect("update z-axis drag");
    let cz1 = df.preview_state["cz"].as_f64().unwrap();
    assert!((cz1 - (-1.2)).abs() < 0.05, "expected cz ~ -1.2, got {cz1}");

    // 2. 验证 StateDriver 三种循环模式与松手相位反算
    let drv_fwd = tutorlang::StateDriver {
        key: "p".into(),
        min: 0.0,
        max: 4.0,
        period_ms: 1000.0,
        loop_mode: tutorlang::StateLoopMode::Forward,
        playing: true,
    };
    assert!((drv_fwd.value_at(0.0, 250.0) - 1.0).abs() < 1e-6);
    assert!((drv_fwd.value_at(0.0, 1250.0) - 1.0).abs() < 1e-6);
    let el = drv_fwd.elapsed_for_value(0.0, 3.0);
    assert!((drv_fwd.value_at(0.0, el) - 3.0).abs() < 1e-6);

    let drv_bounce = tutorlang::StateDriver {
        loop_mode: tutorlang::StateLoopMode::Bounce,
        ..drv_fwd.clone()
    };
    assert!((drv_bounce.value_at(0.0, 1250.0) - 3.0).abs() < 1e-6);

    let drv_forever = tutorlang::StateDriver {
        loop_mode: tutorlang::StateLoopMode::Forever,
        ..drv_fwd.clone()
    };
    assert!((drv_forever.value_at(1.0, 1500.0) - 7.0).abs() < 1e-6);

    // 3. 验证黑洞脚本的 play=True 驱动推进与跨视图共享状态
    let src_bh = include_str!("../../../lessons/demos/black-hole-spacetime.tutor");
    let mut st_bh = PlayerState::from_source(src_bh);
    assert!(st_bh.diagnostics.is_empty());
    let p0 = st_bh.d2_views.values().next().unwrap().state["phase"]
        .as_f64()
        .unwrap();
    assert!(st_bh.advance_d2_transitions(1000.0));
    assert!(st_bh.advance_d2_transitions(1080.0));
    let p1 = st_bh.d2_views.values().next().unwrap().state["phase"]
        .as_f64()
        .unwrap();
    assert!(
        p1 > p0 + 0.05,
        "phase must advance smoothly on tick: {p0} -> {p1}"
    );
}

#[test]
fn observation_layer_pinch_zoom_pan_orbit_never_interrupts_playback_and_drag_cooperates_with_autoplay()
 {
    // 1. 2D 课例（含旁白节拍 + 跨视图 play=True）：验证双指捏合定点缩放与观察层操作不打断播放
    let src_sine = include_str!("../../../lessons/calculus/sine-wave.tutor");
    let mut st = PlayerState::from_source(src_sine);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    st.playback_mode = PlaybackMode::Playing;
    let vid = st.d2_views.keys().next().unwrap().clone();
    let base = st.d2_views[&vid].program.bounds;
    let anchor_nx = 0.7;
    let anchor_ny = 0.3;
    let world_before_x = base[0] + anchor_nx * (base[1] - base[0]);
    let world_before_y = base[3] - anchor_ny * (base[3] - base[2]);

    // 模拟双指捏合放大（delta = +0.25 -> factor = 1.25）
    assert!(crate::reader::apply_view_zoom(
        &mut st, &vid, anchor_nx, anchor_ny, 1.25
    ));
    let eff = st.view_camera(&vid).apply_2d_bounds(base);
    let world_after_x = eff[0] + anchor_nx * (eff[1] - eff[0]);
    let world_after_y = eff[3] - anchor_ny * (eff[3] - eff[2]);
    assert!(
        (world_after_x - world_before_x).abs() < 1e-6,
        "2D pinch zoom must keep anchor X fixed"
    );
    assert!(
        (world_after_y - world_before_y).abs() < 1e-6,
        "2D pinch zoom must keep anchor Y fixed"
    );

    // 纯观察层操作：缩放 + 平移 + 滚动脱离，均不得打断播放或写入 explored_boards
    st.view_camera_mut(&vid).pan_2d = [0.4, -0.2];
    st.scroll_mode = ScrollFollowMode::Detached;
    assert_eq!(st.playback_mode, PlaybackMode::Playing);
    assert!(st.explored_boards.is_empty());
    assert!(st.view_camera(&vid).is_modified());

    // 2. 拖拽 play=True 同名键（theta）：拖拽期间暂停自动推进，松手后从落点无缝续播
    let theta_before_drag = st.d2_views[&vid].state["theta"].as_f64().unwrap();
    let dummy_sess = tutorlang::DragSession::begin(
        &st.d2_views[&vid]
            .tree
            .nodes
            .iter()
            .find(|n| n.drag.is_some())
            .unwrap()
            .id,
        [0.0, 0.0],
        &st.d2_views[&vid].state,
        &st.d2_views[&vid].tree,
        |s| st.d2_views[&vid].program.eval_tree(s),
    )
    .expect("begin dummy drag");
    let mut dragged_theta = std::collections::HashSet::new();
    dragged_theta.insert("theta".to_owned());
    st.drag = Some(ActiveD2Drag {
        hit: crate::scene_renderer::D2DragHit {
            card_id: vid.clone(),
            node_id: "p".to_owned(),
            body_rect: tutorlang::CanvasRect {
                x: 0.0,
                y: 0.0,
                width: 400.0,
                height: 300.0,
            },
            bounds: base,
            world_pos: [0.0, 0.0],
            drag_3d_plane_z: None,
        },
        start_x: 0.0,
        start_y: 0.0,
        start_wall_ms: 1000.0,
        entered_explore: false,
        last_active_path: "init".to_owned(),
        dragged_keys: dragged_theta,
        base_nodes: Vec::new(),
        dynamic_node_mask: None,
        session: Box::new(dummy_sess),
    });
    st.advance_d2_transitions(1000.0);
    st.advance_d2_transitions(1090.0);
    let theta_during_drag = st.d2_views[&vid].state["theta"].as_f64().unwrap();
    assert!(
        (theta_during_drag - theta_before_drag).abs() < 1e-9,
        "dragging a play=True key must pause its auto-driver"
    );

    // 松手在 theta = 3.5 并同步 elapsed_ms，后续帧应从 3.5 往前无缝续播而非跳回 0.8
    st.drag = None;
    {
        let view = st.d2_views.get_mut(&vid).unwrap();
        let drv = view.program.state_drivers[0].clone();
        let init_val = view.program.initial_state["theta"].as_f64().unwrap();
        view.driver_elapsed_ms
            .insert("theta".to_owned(), drv.elapsed_for_value(init_val, 3.5));
        view.state
            .insert("theta".to_owned(), serde_json::json!(3.5));
    }
    st.advance_d2_transitions(1170.0);
    let theta_after_release = st.d2_views[&vid].state["theta"].as_f64().unwrap();
    assert!(
        theta_after_release > 3.5 && theta_after_release < 3.8,
        "after release, play=True must resume seamlessly from 3.5, got {theta_after_release}"
    );

    // 3. 3D 黑洞：双指捏合缩放 zoom_3d + 拖拽异名键 b 时 phase 照常推进
    let src_bh = include_str!("../../../lessons/demos/black-hole-spacetime.tutor");
    let mut st_bh = PlayerState::from_source(src_bh);
    st_bh.playback_mode = PlaybackMode::Playing;
    let bh_vid = st_bh.d2_views.keys().next().unwrap().clone();
    assert!(crate::reader::apply_view_zoom(
        &mut st_bh, &bh_vid, 0.5, 0.5, 1.3
    ));
    assert!((st_bh.view_camera(&bh_vid).zoom_3d - 1.3).abs() < 1e-6);
    assert_eq!(st_bh.playback_mode, PlaybackMode::Playing);

    let phase0 = st_bh.d2_views[&bh_vid].state["phase"].as_f64().unwrap();
    let bh_node_id = st_bh.d2_views[&bh_vid]
        .tree
        .nodes
        .iter()
        .find(|n| n.drag.is_some())
        .unwrap()
        .id
        .clone();
    let bh_sess = tutorlang::DragSession::begin(
        &bh_node_id,
        [-3.8, 2.1],
        &st_bh.d2_views[&bh_vid].state,
        &st_bh.d2_views[&bh_vid].tree,
        |s| st_bh.d2_views[&bh_vid].program.eval_tree(s),
    )
    .expect("begin bh drag");
    let mut dragged_b = std::collections::HashSet::new();
    dragged_b.insert("b".to_owned());
    st_bh.drag = Some(ActiveD2Drag {
        hit: crate::scene_renderer::D2DragHit {
            card_id: bh_vid.clone(),
            node_id: bh_node_id,
            body_rect: tutorlang::CanvasRect {
                x: 0.0,
                y: 0.0,
                width: 600.0,
                height: 500.0,
            },
            bounds: [-4.5, 4.5, -4.5, 4.5],
            world_pos: [-3.8, 2.1],
            drag_3d_plane_z: Some(0.0),
        },
        start_x: 0.0,
        start_y: 0.0,
        start_wall_ms: 2000.0,
        entered_explore: false,
        last_active_path: "init".to_owned(),
        dragged_keys: dragged_b,
        base_nodes: Vec::new(),
        dynamic_node_mask: None,
        session: Box::new(bh_sess),
    });
    st_bh.advance_d2_transitions(2000.0);
    st_bh.advance_d2_transitions(2090.0);
    let phase1 = st_bh.d2_views[&bh_vid].state["phase"].as_f64().unwrap();
    assert!(
        phase1 > phase0 + 0.05,
        "dragging b must NOT pause auto-playing phase: {phase0} -> {phase1}"
    );
}

#[test]
fn curve_poi_requires_curve_selection_and_suppresses_coincident_contour_beads() {
    // 1. hydrogen-orbital-3d.tutor 含重合等值线（inequality 0.42 与 implicit 0.42），必须不产生珍珠链假交点
    let orb_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lessons/demos/hydrogen-orbital-3d.tutor"),
    )
    .expect("read hydrogen-orbital-3d.tutor");
    let st_orb = PlayerState::from_source(&orb_src);
    let orb_view = st_orb.d2_views.get("v_orb").expect("v_orb");
    let bounds = orb_view.program.bounds;
    // 未选中曲线时：严格 0 个灰点（默认干净画板）
    assert!(
        crate::scene_renderer::compute_d2_pois_for_curve(
            &orb_view.tree,
            None,
            bounds,
            500.0,
            420.0
        )
        .is_empty(),
        "unselected canvas must emit 0 POIs"
    );
    // 选中重合的 0.42 等值线组节点时：重合曲线对被抑制，灰点数应极少（绝不出现 60+ 珍珠链）
    for node in &orb_view.tree.nodes {
        let pois = crate::scene_renderer::compute_d2_pois_for_curve(
            &orb_view.tree,
            Some(&node.id),
            bounds,
            500.0,
            420.0,
        );
        assert!(
            pois.len() <= 12,
            "coincident implicit/inequality contour `{}` must not produce pearl necklace POIs, got {}",
            node.id,
            pois.len()
        );
    }

    // 2. drag-snap-poi-parity.tutor：选中抛物线时应精确找到零点/y截距/顶点极值/与直线的横截交点
    let drag_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lessons/parity/drag-snap-poi-parity.tutor"),
    )
    .expect("read drag-snap-poi-parity.tutor");
    let st_drag = PlayerState::from_source(&drag_src);
    let v = st_drag.d2_views.get("v").expect("v");
    let parabola_id = &v.tree.nodes[0].id;
    let pois = crate::scene_renderer::compute_d2_pois_for_curve(
        &v.tree,
        Some(parabola_id),
        v.program.bounds,
        600.0,
        400.0,
    );
    assert!(
        (4..=12).contains(&pois.len()),
        "parabola POIs (intercepts + vertex + 2 line crossings) should be 4..=12, got {}: {:?}",
        pois.len(),
        pois
    );
}

#[test]
fn p0_outline_strips_span_markup_and_offscreen_play_clock_sleeps() {
    let src = r###"
md(r"# 翼型与升力：\span{wing_key}{空气如何托起飞机的秘密}")
md(r"""## 1. \span{s1}{相对风速}

正文内容。

### 1.1 子节标题""")
sc = scene()
v_anim = sc.view(title="自动播放", x=(-4, 4), y=(-3, 3))
t = sc.input(0.0, min=0.0, max=10.0, play=True, speed=1.0)
v_anim.draw(point(at=(t, 0.0), color=Color.blue))
"###;
    // 1. OUTLINE 必须提取多行 md() 内的全部 #/##/### 标题，且不得泄漏 `\span{...}{...}` 原始标记
    let analyzed: serde_json::Value = serde_json::from_str(
        &crate::bridge::TutorLangSessionHandle::analyze(src.to_owned()),
    )
    .expect("parse analyze json");
    let outline = analyzed["outline"].as_array().expect("outline array");
    assert_eq!(
        outline.len(),
        3,
        "expected 3 outline headings, got: {outline:?}"
    );
    assert_eq!(outline[1]["title"].as_str(), Some("1. 相对风速"));
    assert_eq!(outline[2]["title"].as_str(), Some("1.1 子节标题"));
    for item in outline {
        let title = item["title"].as_str().unwrap_or_default();
        assert!(
            !title.contains("\\span{"),
            "outline title leaked raw span markup: {title}"
        );
    }

    // 2. 离屏时 `play=True` 时钟自动休眠，滚回视口后恢复步进且无跳变
    let mut st = PlayerState::from_source(src);
    let empty_vis = std::collections::HashSet::new();
    let dirty0 = st.advance_d2_transitions_dirty_with_visible(1000.0, Some(&empty_vis));
    let dirty1 = st.advance_d2_transitions_dirty_with_visible(1500.0, Some(&empty_vis));
    assert!(dirty0.is_empty() && dirty1.is_empty());
    assert_eq!(st.d2_views["v_anim"].state["t"].as_f64().unwrap(), 0.0);

    let mut vis = std::collections::HashSet::new();
    vis.insert("v_anim".to_owned());
    let _ = st.advance_d2_transitions_dirty_with_visible(2000.0, Some(&vis));
    let dirty2 = st.advance_d2_transitions_dirty_with_visible(2080.0, Some(&vis));
    assert!(dirty2.iter().any(|id| id == "v_anim"));
    let t_after = st.d2_views["v_anim"].state["t"].as_f64().unwrap();
    assert!(
        t_after > 0.01 && t_after < 0.25,
        "expected smooth resume after offscreen sleep without jump, got {t_after}"
    );
}

#[test]
fn p1_controls_frameless_scene_and_semantic_span_bindings() {
    let src = r###"
md(f"空气产生向上的**{span('升力', Color.green, key='lift')}**，且随{span('迎角', Color.amber, key='aoa')}增大而增强。")
sc = scene(frameless=True)
v1 = sc.view(title="左图", x=(-4, 4), y=(-3, 3), axes=False)
v2 = sc.view(title="右图", x=(-4, 4), y=(-3, 3), axes=False)
alpha = sc.input(6.0, min=-12.0, max=20.0, step=0.5, ui=slider("迎角", unit="°"))
show_iso = sc.input(True, ui=toggle("等压线"))
mode = sc.input("cambered", ui=choice([("symmetric", "对称"), ("cambered", "弯度")], label="翼型"))
v1.draw(point(at=(alpha * 0.1, 1.0 if show_iso else -1.0), color=Color.green))
v2.draw(point(at=(alpha * 0.1, 1.0 if mode == "cambered" else -1.0), color=Color.amber))
"###;
    let mut st = PlayerState::from_source(src);
    let v1 = &st.d2_views["v1"];
    // 1. 控件元数据解析完整（Slider / Toggle / Choice）
    assert_eq!(v1.program.state_controls.len(), 3);
    assert!(matches!(
        v1.program.state_controls[0].kind,
        tutorlang::StateControlKind::Slider { min, max, .. } if (min - (-12.0)).abs() < 1e-6 && (max - 20.0).abs() < 1e-6
    ));
    assert!(matches!(
        v1.program.state_controls[1].kind,
        tutorlang::StateControlKind::Toggle
    ));
    assert!(matches!(
        v1.program.state_controls[2].kind,
        tutorlang::StateControlKind::Choice { ref options } if options.len() == 2
    ));

    // 2. 外置控件修改共享状态键 `alpha` 时，双视口同步重求值
    let dirty = st.set_d2_state_value("v1", "alpha", serde_json::json!(15.0));
    assert!(dirty.iter().any(|id| id == "v1"));
    assert!(dirty.iter().any(|id| id == "v2"));
    assert!((st.d2_views["v1"].tree.nodes[0].transform.x - 1.5).abs() < 1e-6);
    assert!((st.d2_views["v2"].tree.nodes[0].transform.x - 1.5).abs() < 1e-6);

    // 3. `frameless=True` 透传到 DocBlock::SceneRef，正文保留语义 `\span{...}{...}`
    let blocks = crate::document::build_document_blocks(&st.world, &st.timeline);
    let has_frameless = blocks.iter().any(|b| {
        matches!(
            b,
            crate::document::DocBlock::SceneRef {
                frameless: true,
                ..
            }
        )
    });
    assert!(has_frameless, "expected frameless=true on SceneRef");
    let has_semantic_span = blocks.iter().any(|b| {
        matches!(
            b,
            crate::document::DocBlock::TextBlock { text, .. } if text.contains("\\span{lift:#")
        )
    });
    assert!(
        has_semantic_span,
        "expected semantic span preserved in TextBlock"
    );

    // 4. `span()` 产出的 `\span{key:#hex}{expr}` 在公式侧自动转 `\textcolor` 且保留 `part == key`
    let tex_converted =
        tutorlang::convert_span_markup_for_tex(r"\span{lift_eq:#16a34a}{L} = \span{plain}{m} g");
    assert_eq!(tex_converted, r"\textcolor{#16a34a}{L} = {m} g");
    let compiled = tutorlang::compile_formula(r"\span{lift_eq:#16a34a}{L} = m g", true);
    assert!(compiled.layout.valid);
    assert!(
        compiled.parts.iter().any(|p| p.name == "lift_eq"),
        "compile_formula should preserve part key 'lift_eq' from key:#hex tag"
    );
}

#[test]
fn stateful_sims_step_pause_offscreen_and_reset() {
    let src = r###"
sc = scene()
v_f = sc.view(title="流体", x=(0, 6), y=(-2, 2))
obs = rect(at=(1.8, 0.0), w=0.8, h=0.8, fill=Color.slate)
fl = sc.state(
    domain.grid((32, 18), x=(0.0, 6.0), y=(-2.0, 2.0), solids=[solid(obs, vx=0.0, vy=0.0)]),
    vel=(1.5, 0.0),
    p=0.0,
)
v_f.draw(heatmap(fl.speed, cmap="magma"), obs)

v_p = sc.view(title="粒子", x=(0, 6), y=(0, 4))
gas_sp = species(sigma=0.14, mass=1.0, color=Color.blue)
ps = sc.state(domain.points(20, x=(0.2, 5.8), y=(0.2, 3.8), species=[gas_sp]))
v_p.draw(points(ps))

v_w = sc.view(title="波场", x=(-4, 4), y=(-3, 3))
wv = sc.state(
    domain.grid((40, 30), x=(-4.0, 4.0), y=(-3.0, 3.0)),
    u=lambda c: np.exp(-((c.x + 2.5) ** 2 + c.y ** 2) * 4.0),
    v=0.0,
)
v_w.draw(heatmap(wv.u, cmap="coolwarm", range=(-1.0, 1.0)))

sc.evolve(plan.group(
    fluid_2d(fl, nu=0.005, boundaries=[inlet("xmin", velocity=(1.5, 0.0))], iters=16),
    rule.thermostat(ps, T=1.2),
    rule.rate(wv, lambda s: {"u": s.v, "v": 2.0 * s.u.lap() - 0.04 * s.v}),
), dt=0.018)
"###;
    let mut st = PlayerState::from_source(src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    assert!(st.has_sims_for_view("v_f"));
    assert!(st.has_sims_for_view("v_p"));
    assert!(st.has_sims_for_view("v_w"));

    let mut all_vis: HashSet<String> = st.d2_views.keys().cloned().collect();
    // 首帧建立时间戳，34ms 后（满足 30Hz PDE 节流预算）所有有状态视图均应推进并标记为 dirty
    let _ = st.advance_d2_transitions_dirty_with_visible(100.0, Some(&all_vis));
    let dirty1 = st.advance_d2_transitions_dirty_with_visible(134.0, Some(&all_vis));
    assert!(dirty1.iter().any(|v| v == "v_f"));
    assert!(dirty1.iter().any(|v| v == "v_p"));
    assert!(dirty1.iter().any(|v| v == "v_w"));

    // 离屏自动休眠：未出现在 visible_views 中的视口不再推进与标记 dirty
    let none_vis = HashSet::new();
    let dirty_off = st.advance_d2_transitions_dirty_with_visible(170.0, Some(&none_vis));
    assert!(
        dirty_off.is_empty(),
        "expected offscreen sims to pause, got {dirty_off:?}"
    );

    // 恢复可见并复位 v_f，物理世界干净重建且可继续推进
    assert!(st.restore_board_to_timeline("v_f", 0.0, 180.0, 0.0));
    assert!(st.has_sims_for_view("v_f"));
    let _ = st.advance_d2_transitions_dirty_with_visible(190.0, Some(&all_vis));
    let dirty2 = st.advance_d2_transitions_dirty_with_visible(224.0, Some(&all_vis));
    assert!(dirty2.iter().any(|v| v == "v_f"));
    all_vis.clear();

    // 额外回归：inflow="shear" (periodic_x=true) + ScrollMetrics 未布局时休眠，连续步进与渲染无越界 panic
    let shear_src = include_str!("../../../lessons/demos/stateful-physics-lab.tutor");
    let mut lab = PlayerState::from_source(shear_src);
    assert!(
        lab.diagnostics.is_empty(),
        "lab diagnostics: {:?}",
        lab.diagnostics
    );
    let vis_all: HashSet<String> = lab.d2_views.keys().cloned().collect();
    for step in 0..25 {
        let t = 100.0 + step as f64 * 34.0;
        let _ = lab.advance_d2_transitions_dirty_with_visible(t, Some(&vis_all));
    }
    let mut sm = crate::reader::ScrollMetrics {
        viewport_h: 800.0,
        viewport_w: 1200.0,
        ..Default::default()
    };
    sm.view_block_idx.insert("vf1".to_owned(), 1);
    sm.view_block_idx.insert("vf2".to_owned(), 4);
    assert!(sm.visible_view_ids().is_some_and(|v| v.is_empty()));
    sm.block_rects.insert(1, (100.0, 320.0));
    let vis_after = sm.visible_view_ids().unwrap();
    assert!(vis_after.contains("vf1"));
    assert!(!vis_after.contains("vf2"));

    // M0a 回归：响应式可视判定随滚动离屏/滚回翻转，且 reload_source 精准释放旧 SimWorld 显存不误伤其他实例
    assert!(crate::reader::any_live_view_visible(&lab, &sm));
    sm.scroll_y = 2000.0;
    assert!(!crate::reader::any_live_view_visible(&lab, &sm));
    sm.scroll_y = 0.0;
    assert!(crate::reader::any_live_view_visible(&lab, &sm));
    lab.reload_source("md(\"# 纯文档无仿真\")\n");
    assert!(lab.d2_views.is_empty());
}

#[test]
fn m1_three_quantitative_benchmark_lessons_drive_ode_force_and_intensity_telemetry() {
    // 1. Hodgkin-Huxley 神经元：t=0 初值合法，连续步进触发动作电位峰值 > +15 mV，相平面点数同步增长
    let hh_src = include_str!("../../../lessons/simulations/hodgkin-huxley-neuron.tutor");
    let mut hh = PlayerState::from_source(hh_src);
    assert!(
        hh.diagnostics.is_empty(),
        "hh diagnostics: {:?}",
        hh.diagnostics
    );
    assert_eq!(hh.scene_plans.len(), 1);
    assert_eq!(
        hh.scene_plans.values().next().unwrap().spec.measures.len(),
        2
    );
    assert!(hh.telemetry.probes.contains_key("v_sig"));
    assert_eq!(hh.telemetry.probes["v_sig"].pts.len(), 1);

    let hh_vis: HashSet<String> = hh.d2_views.keys().cloned().collect();
    let mut peak_v = -100.0_f64;
    for step in 0..85 {
        let _ = hh.advance_d2_transitions_dirty_with_visible(step as f64 * 16.0, Some(&hh_vis));
        peak_v = peak_v.max(hh.telemetry.probes["v_sig"].val);
    }
    assert!(
        peak_v > 15.0,
        "expected HH action potential peak > 15 mV, got {peak_v}"
    );
    assert!(
        hh.telemetry.probes["vn_ph"].pts.len() > 20,
        "expected HH phase trajectory samples > 20, got {}",
        hh.telemetry.probes["vn_ph"].pts.len()
    );

    // 2. 风洞受力测量：CPU/GPU 路径连续步进后 drag/lift 双探针互不覆盖且产出有限历史曲线
    let wt_src = include_str!("../../../lessons/simulations/wind-tunnel-lift-drag.tutor");
    let mut wt = PlayerState::from_source(wt_src);
    assert!(
        wt.diagnostics.is_empty(),
        "wt diagnostics: {:?}",
        wt.diagnostics
    );
    let wt_vis: HashSet<String> = wt.d2_views.keys().cloned().collect();
    for step in 0..25 {
        let _ =
            wt.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&wt_vis));
    }
    let fd_read = wt.telemetry.probes.get("fd").expect("drag probe missing");
    let fl_read = wt.telemetry.probes.get("fl").expect("lift probe missing");
    assert!(fd_read.vec[0].is_finite() && fd_read.vec[1].is_finite());
    assert!(fl_read.vec[0].is_finite() && fl_read.vec[1].is_finite());
    assert!(!fd_read.pts.is_empty(), "expected drag history points");
    assert!(!fl_read.pts.is_empty(), "expected lift history points");
    assert!((fd_read.val - fd_read.vec[0]).abs() < 1e-6);
    assert!((fl_read.val - fl_read.vec[1]).abs() < 1e-6);

    // 3. 光学双缝衍射：intensity 探针产出 96 点 I(y) 曲线（swap_xy=True，y 坐标单调覆盖 [-2.7, 2.7]）
    let opt_src = include_str!("../../../lessons/simulations/optical-diffraction-profile.tutor");
    let mut opt = PlayerState::from_source(opt_src);
    assert!(
        opt.diagnostics.is_empty(),
        "opt diagnostics: {:?}",
        opt.diagnostics
    );
    let opt_vis: HashSet<String> = opt.d2_views.keys().cloned().collect();
    for step in 0..30 {
        let _ = opt
            .advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&opt_vis));
    }
    let i_read = opt
        .telemetry
        .probes
        .get("intensity")
        .expect("intensity probe missing");
    assert_eq!(i_read.pts.len(), 96);
    assert!((i_read.pts[0][1] - (-2.7)).abs() < 1e-3);
    assert!((i_read.pts[95][1] - 2.7).abs() < 1e-3);
}

#[test]
fn m2_four_benchmark_lessons_and_physics_invariants() {
    // 1. 物质三态相变（sim_matter phase + species + eps_cross + fills + portal_label + pressure probe）
    let phase_src = include_str!("../../../lessons/simulations/matter-phase-transition.tutor");
    let mut phase = PlayerState::from_source(phase_src);
    assert!(
        phase.diagnostics.is_empty(),
        "phase diagnostics: {:?}",
        phase.diagnostics
    );
    assert_eq!(
        phase
            .scene_plans
            .values()
            .next()
            .unwrap()
            .spec
            .measures
            .len(),
        1
    );
    let phase_vis: HashSet<String> = phase.d2_views.keys().cloned().collect();
    for step in 0..8 {
        let _ = phase.advance_d2_transitions_dirty_with_visible(
            100.0 + step as f64 * 20.0,
            Some(&phase_vis),
        );
    }
    let p_phase = phase
        .telemetry
        .probes
        .get("p_gauge")
        .expect("phase pressure probe missing");
    assert!(p_phase.val.is_finite() && p_phase.val >= 0.0);
    assert!(!p_phase.pts.is_empty());

    // 2. 分子动理论教学档（sim_matter kinetic + sim_membrane + track_first + pressure probe）
    let kin_src = include_str!("../../../lessons/simulations/matter-kinetic-gas.tutor");
    let mut kin = PlayerState::from_source(kin_src);
    assert!(
        kin.diagnostics.is_empty(),
        "kinetic diagnostics: {:?}",
        kin.diagnostics
    );
    let kin_vis: HashSet<String> = kin.d2_views.keys().cloned().collect();
    for step in 0..16 {
        let _ = kin
            .advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 20.0, Some(&kin_vis));
    }
    let p_kin = kin
        .telemetry
        .probes
        .get("p_gauge")
        .expect("kinetic pressure probe missing");
    assert!(p_kin.val.is_finite() && p_kin.val > 0.0);
    assert!(!p_kin.pts.is_empty());

    // 3. 凸透镜波动折射聚焦：n=1.65 透镜中心焦斑光强显著高于 n=1.0 空气对照
    let lens_src = include_str!("../../../lessons/simulations/convex-lens-wave-focus.tutor");
    let mut lens = PlayerState::from_source(lens_src);
    assert!(
        lens.diagnostics.is_empty(),
        "lens diagnostics: {:?}",
        lens.diagnostics
    );
    let lens_vis: HashSet<String> = lens.d2_views.keys().cloned().collect();
    for step in 0..140 {
        let _ = lens
            .advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&lens_vis));
    }
    let f_lens = lens
        .telemetry
        .probes
        .get("focus")
        .expect("lens focus probe missing");
    assert_eq!(f_lens.pts.len(), 96);
    let mid_lens = f_lens.pts[44..52]
        .iter()
        .map(|p| p[0])
        .fold(0.0_f64, f64::max);

    let air_src = lens_src.replace("sc.input(1.65,", "sc.input(1.0,");
    let mut air = PlayerState::from_source(&air_src);
    assert!(
        air.diagnostics.is_empty(),
        "air diagnostics: {:?}",
        air.diagnostics
    );
    let air_vis: HashSet<String> = air.d2_views.keys().cloned().collect();
    for step in 0..140 {
        let _ = air
            .advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&air_vis));
    }
    let f_air = air
        .telemetry
        .probes
        .get("focus")
        .expect("air focus probe missing");
    let mid_air = f_air.pts[44..52]
        .iter()
        .map(|p| p[0])
        .fold(0.0_f64, f64::max);
    assert!(
        mid_lens > mid_air * 1.15,
        "convex lens (n=1.65) must focus more central intensity than air (n=1.0): lens={mid_lens:.4}, air={mid_air:.4}"
    );

    // 4. Gray-Scott 反应-扩散图灵斑图：演化后浓度场 v 呈现显著非均匀空间分布
    let rd_src = include_str!("../../../lessons/simulations/gray-scott-turing-patterns.tutor");
    let mut rd = PlayerState::from_source(rd_src);
    assert!(
        rd.diagnostics.is_empty(),
        "rd diagnostics: {:?}",
        rd.diagnostics
    );
    let rd_vis: HashSet<String> = rd.d2_views.keys().cloned().collect();
    for step in 0..45 {
        let _ =
            rd.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&rd_vis));
    }
    assert_eq!(rd.d2_views.len(), 2);
    let rd_gr = rd
        .sims
        .plan_runtimes
        .values()
        .find_map(|rt| rt.grids.values().next())
        .expect("gray-scott grid state missing");
    let vc = rd_gr.scalar_slot("v", None).expect("v channel missing");
    let cells = rd_gr.cells();
    let v_slice = &rd_gr.buf[vc * cells..(vc + 1) * cells];
    assert!(
        v_slice.iter().all(|v| v.is_finite()),
        "gray-scott v must stay finite"
    );
    let v_min = v_slice.iter().copied().fold(f32::INFINITY, f32::min);
    let v_max = v_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        v_max - v_min > 0.05,
        "gray-scott v must form non-uniform Turing pattern: v_min={v_min:.4}, v_max={v_max:.4}"
    );
}

#[test]
fn m3_piston_rises_with_pv_diagram_and_waterwheel_spins_with_drag_arbitration() {
    // 1. 气体受热顶起活塞 + P-V 功图（新 sc.body_state 滑槽关节 + sc.particle_state 双向耦合）
    let piston_src = include_str!("../../../lessons/simulations/piston-pv-work.tutor");
    let mut ps = PlayerState::from_source(piston_src);
    assert!(
        ps.diagnostics.is_empty(),
        "piston diagnostics: {:?}",
        ps.diagnostics
    );
    let vis: HashSet<String> = ps.d2_views.keys().cloned().collect();
    for step in 0..20 {
        let _ =
            ps.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 20.0, Some(&vis));
    }
    let py0 = ps.telemetry.bodies["mech"]["piston"].y;
    assert!(
        !ps.is_board_explored("v_pv"),
        "passive body_state step must not mark sibling v_pv as explored"
    );
    // 升高温度至 T=2.2：气体压强增大，自动顶起活塞
    let _ = ps.set_d2_state_value("v_cyl", "temp", serde_json::json!(2.2));
    let mut py_hot_max = py0;
    for step in 20..120 {
        let _ =
            ps.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 20.0, Some(&vis));
        let py_cur = ps.telemetry.bodies["mech"]["piston"].y;
        py_hot_max = py_hot_max.max(py_cur);
    }
    assert!(
        py_hot_max > py0 + 0.12,
        "heated gas (T=2.2) must lift piston via body_state slider: py0={py0:.3}, py_hot_max={py_hot_max:.3}"
    );
    // 降低温度至 T=0.45：重力压回活塞
    let _ = ps.set_d2_state_value("v_cyl", "temp", serde_json::json!(0.45));
    let mut py_cold_min = py_hot_max;
    for step in 120..240 {
        let _ =
            ps.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 20.0, Some(&vis));
        let py_cur = ps.telemetry.bodies["mech"]["piston"].y;
        py_cold_min = py_cold_min.min(py_cur);
    }
    assert!(
        py_cold_min < py_hot_max - 0.15,
        "cooled gas (T=0.45) must allow piston to descend: py_hot_max={py_hot_max:.3}, py_cold_min={py_cold_min:.3}"
    );
    let p_read = ps
        .telemetry
        .probes
        .get("p")
        .expect("piston pressure measure missing");
    assert!(p_read.val.is_finite() && p_read.val >= 0.0);
    assert!(
        p_read.pts.len() >= 10,
        "expected P-V curve points, got {}",
        p_read.pts.len()
    );

    // 2. 鼠标弹簧拖拽接管：命中活塞并向上拉起，松手后恢复动力学
    let bounds = ps.d2_views["v_cyl"].program.bounds;
    let cur_py = ps.telemetry.bodies["mech"]["piston"].y;
    let sx = (3.0 - bounds[0]) / (bounds[1] - bounds[0]) * 600.0;
    let sy = (bounds[3] - cur_py) / (bounds[3] - bounds[2]) * 440.0;
    assert!(
        ps.try_begin_body_drag_2d("v_cyl", bounds, 600.0, 440.0, sx, sy),
        "expected bodies(mech).on_drag() hit test to grab piston"
    );
    assert!(ps.update_body_drag_2d(0.0, -80.0));
    for step in 240..270 {
        let _ =
            ps.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 20.0, Some(&vis));
    }
    let py_dragged = ps.telemetry.bodies["mech"]["piston"].y;
    assert!(
        py_dragged > cur_py + 0.15,
        "mouse spring drag must pull piston upward: before={cur_py:.3}, after={py_dragged:.3}"
    );
    assert!(ps.end_body_drag_2d());

    // 3. 水流冲转四叶水车：导流堰引导水流冲击下半部叶片，驱动铰链刚体持续旋转
    let ww_src = include_str!("../../../lessons/simulations/waterwheel-fluid-turbine.tutor");
    let mut ww = PlayerState::from_source(ww_src);
    assert!(
        ww.diagnostics.is_empty(),
        "waterwheel diagnostics: {:?}",
        ww.diagnostics
    );
    let ww_vis: HashSet<String> = ww.d2_views.keys().cloned().collect();
    let th0 = ww.telemetry.bodies["mech"]["wheel"].rot;
    for step in 0..90 {
        let _ =
            ww.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&ww_vis));
    }
    let th1 = ww.telemetry.bodies["mech"]["wheel"].rot;
    assert!(
        (th1 - th0).abs() > 0.05,
        "waterwheel must spin under fluid torque: th0={th0:.4} rad, th1={th1:.4} rad"
    );
}

#[test]
fn m35_rolling_window_stays_in_viewport_and_scrub_resets_simulations() {
    // 1. 滚动示波器窗口在运行 250 帧后自动左移回 [0, ~6s]，永不滚出画布
    let kin_src = include_str!("../../../lessons/simulations/matter-kinetic-gas.tutor");
    let mut kin = PlayerState::from_source(kin_src);
    assert!(
        kin.diagnostics.is_empty(),
        "kin diagnostics: {:?}",
        kin.diagnostics
    );
    let vis: HashSet<String> = kin.d2_views.keys().cloned().collect();
    for step in 0..250 {
        let _ =
            kin.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 35.0, Some(&vis));
    }
    let p_read = kin
        .telemetry
        .probes
        .get("p_gauge")
        .expect("p_gauge missing");
    assert_eq!(p_read.pts.len(), 160);
    let min_x = p_read.pts.first().unwrap()[0];
    let max_x = p_read.pts.last().unwrap()[0];
    assert!(
        max_x > min_x && max_x - min_x <= 6.2,
        "rolling window span must fit <= 6.2s: min_x={min_x:.3}, max_x={max_x:.3}"
    );

    // 2. scrub_to_time 重置 ODE 与连续场状态并重新灌入干净 t=0 遥测
    let hh_src = include_str!("../../../lessons/simulations/hodgkin-huxley-neuron.tutor");
    let mut hh = PlayerState::from_source(hh_src);
    let hh_vis: HashSet<String> = hh.d2_views.keys().cloned().collect();
    for step in 0..50 {
        let _ = hh.advance_d2_transitions_dirty_with_visible(step as f64 * 16.0, Some(&hh_vis));
    }
    assert!(hh.telemetry.probes["v_sig"].pts.len() > 10);
    let _ = hh.scrub_to_time(0.0, 2000.0);
    assert_eq!(
        hh.telemetry.probes["v_sig"].pts.len(),
        1,
        "scrub_to_time must reset ODE history back to t=0"
    );
}

#[test]
fn m4_sim_view_benchmark_lessons_and_micro_lens_step_cleanly() {
    // 1. M4 标杆课 1：同源微观视窗 + GPU 晶格键合 + 探棒表层晶格
    let crystal_src = include_str!("../../../lessons/simulations/micro-lens-crystal-bonds.tutor");
    let mut cr = PlayerState::from_source(crystal_src);
    assert!(
        cr.diagnostics.is_empty(),
        "crystal diagnostics: {:?}",
        cr.diagnostics
    );
    assert_eq!(cr.d2_views.len(), 2);
    let cr_vis: HashSet<String> = cr.d2_views.keys().cloned().collect();
    let mut sizes = HashMap::new();
    sizes.insert("v_box".to_owned(), (480.0, 320.0));
    sizes.insert("v_micro".to_owned(), (480.0, 320.0));
    let mut any_micro_gpu_or_board = false;
    for step in 0..8 {
        let (bd, gd) = cr.advance_sim_gpu_and_d2_dirty_with_visible(
            100.0 + step as f64 * 20.0,
            Some(&cr_vis),
            Some(&sizes),
            2.0,
            true,
        );
        if bd.iter().any(|v| v == "v_micro") || gd.iter().any(|v| v == "v_micro") {
            any_micro_gpu_or_board = true;
        }
    }
    assert!(
        any_micro_gpu_or_board,
        "v_micro must receive same-source GPU/board updates"
    );

    // 2. M4 标杆课 2：风洞绕流 + 局部放大观察边界层（已迁移至 sc.field_state 多视口同源投影）
    let fluid_src = include_str!("../../../lessons/simulations/fluid-micro-lens-boundary.tutor");
    let mut fl = PlayerState::from_source(fluid_src);
    assert!(
        fl.diagnostics.is_empty(),
        "fluid micro-lens diagnostics: {:?}",
        fl.diagnostics
    );
    let fl_vis: HashSet<String> = fl.d2_views.keys().cloned().collect();
    for step in 0..15 {
        let _ =
            fl.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 34.0, Some(&fl_vis));
    }
    let w_gr = fl
        .sims
        .plan_runtimes
        .values()
        .find_map(|rt| rt.grids.get("water"))
        .expect("water grid missing");
    let vxc = w_gr
        .scalar_slot("vel", Some(0))
        .or_else(|| w_gr.scalar_slot("vx", None))
        .unwrap();
    let vyc = w_gr
        .scalar_slot("vel", Some(1))
        .or_else(|| w_gr.scalar_slot("vy", None))
        .unwrap();
    let cells = w_gr.cells();
    let vy_max = w_gr.buf[vyc * cells..(vyc + 1) * cells]
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        w_gr.buf[vxc * cells..(vxc + 1) * cells]
            .iter()
            .all(|v| v.is_finite())
            && vy_max > 0.05,
        "cylinder wake must produce finite deflected flow (max |vy|={vy_max:.4})"
    );
    let _ = fl.set_d2_state_value("v_flow", "lx", serde_json::json!(2.8));
    let _ = fl.set_d2_state_value("v_flow", "ly", serde_json::json!(0.0));
    let _ = fl.advance_d2_transitions_dirty_with_visible(620.0, Some(&fl_vis));
    let v_inside = fl.telemetry.probes["v_probe"].val;
    let _ = fl.set_d2_state_value("v_flow", "lx", serde_json::json!(2.8));
    let _ = fl.set_d2_state_value("v_flow", "ly", serde_json::json!(1.4));
    let _ = fl.advance_d2_transitions_dirty_with_visible(660.0, Some(&fl_vis));
    let v_outer = fl.telemetry.probes["v_probe"].val;
    assert!(
        v_outer > v_inside + 0.5,
        "dragging probe from inside solid cylinder to freestream must update local speed: inside={v_inside:.3}, outer={v_outer:.3}"
    );
}

#[test]
fn microscope_loupe_and_pinch_zoom_micro_lod_work_end_to_end() {
    // 验证风洞流场双指缩放与显微镜平滑变焦在统一 sc.field_state 下平稳演化
    let wt_src = include_str!("../../../lessons/simulations/wind-tunnel-lift-drag.tutor");
    let mut wt = PlayerState::from_source(wt_src);
    assert!(wt.diagnostics.is_empty());
    let vis: HashSet<String> = wt.d2_views.keys().cloned().collect();
    let mut sizes = HashMap::new();
    sizes.insert("v_flow".to_owned(), (520.0, 320.0));
    sizes.insert("v_force".to_owned(), (520.0, 320.0));

    for step in 0..6 {
        let _ = wt.advance_sim_gpu_and_d2_dirty_with_visible(
            100.0 + step as f64 * 20.0,
            Some(&vis),
            Some(&sizes),
            2.0,
            true,
        );
    }
    wt.view_camera_mut("v_flow").zoom_2d = 4.5;
    for step in 6..12 {
        let _ = wt.advance_sim_gpu_and_d2_dirty_with_visible(
            100.0 + step as f64 * 20.0,
            Some(&vis),
            Some(&sizes),
            2.0,
            true,
        );
    }

    wt.view_camera_mut("v_flow").zoom_2d = 1.0;
    let loupe = wt.view_loupes.entry("v_flow".to_owned()).or_default();
    loupe.active = true;
    loupe.pinned = true;
    loupe.focus_world = Some([2.6, 0.5]);
    loupe.start_zoom_to(8.0, 400.0, 120.0);
    for step in 0..10 {
        let _ = wt.advance_sim_gpu_and_d2_dirty_with_visible(
            400.0 + step as f64 * 20.0,
            Some(&vis),
            Some(&sizes),
            2.0,
            true,
        );
    }
    let final_loupe = wt.view_loupes.get("v_flow").unwrap();
    assert!(
        (final_loupe.zoom - 8.0).abs() < 1e-3,
        "loupe must smoothly reach 8.0x, got {}",
        final_loupe.zoom
    );
    let wt_rt = wt
        .sims
        .plan_runtimes
        .values()
        .next()
        .expect("wind tunnel plan runtime missing");
    let wt_gr = wt_rt
        .grids
        .values()
        .next()
        .expect("wind tunnel grid missing");
    assert!(
        wt_rt.tick >= 20 && wt_gr.buf.iter().all(|v| v.is_finite()),
        "wind tunnel field must keep advancing cleanly under zoom & loupe: tick={}",
        wt_rt.tick
    );
    assert!(
        wt.telemetry
            .probes
            .get("fd")
            .is_some_and(|r| r.val.is_finite() && !r.pts.is_empty()),
        "wind tunnel drag telemetry must remain live under microscope loupe"
    );
}

#[test]
fn unified_3d_simulation_benchmark_lessons_step_overlay_and_gpu_render() {
    let body = tutorlang::CanvasRect {
        x: 0.0,
        y: 0.0,
        width: 320.0,
        height: 240.0,
    };
    let cam_state = crate::reader_state::ViewCameraState::default();

    // 1. 3D 岩盐晶体相变 + 3D→2D 剖面切片 + 压强探针
    let crystal_3d_src = include_str!("../../../lessons/simulations/crystal-phase-3d.tutor");
    let mut c3d = PlayerState::from_source(crystal_3d_src);
    assert!(
        c3d.diagnostics.is_empty(),
        "crystal-phase-3d diag: {:?}",
        c3d.diagnostics
    );
    let vis1: HashSet<String> = c3d.d2_views.keys().cloned().collect();
    for step in 0..8 {
        let _ =
            c3d.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 25.0, Some(&vis1));
    }
    let v_box = c3d.d2_views.get("v_box").expect("v_box missing");
    let cam1 = crate::scene_3d::scene_3d_camera(
        &v_box.tree,
        body,
        &v_box.program.view_bounds,
        [0.65, 0.45],
        &cam_state,
    );
    let overlay1 = c3d
        .sims
        .build_3d_sim_overlay("v_box", &v_box.tree, cam1, true)
        .expect("3D crystal must emit DynamicSim3D overlay");
    assert!(
        overlay1.spheres.len() >= 100,
        "expected >= 100 3D crystal spheres, got {}",
        overlay1.spheres.len()
    );
    assert!(!overlay1.cylinders.is_empty(), "expected 3D crystal bonds");
    let p_val = c3d
        .telemetry
        .probes
        .get("pressure")
        .map(|r| r.val)
        .unwrap_or(0.0);
    assert!(
        p_val.is_finite() && p_val > 0.0,
        "expected positive 3D pressure, got {p_val}"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let static_mesh = crate::scene_3d::mesh_builder::build_scene_tree_mesh(
            &v_box.tree,
            cam1,
            true,
            true,
            false,
            None,
            true,
            false,
            None,
            None,
        );
        let rgba = crate::scene_3d::gpu::render_math3d_offscreen_with_sim(
            &static_mesh,
            Some(overlay1.as_ref()),
            None,
            None,
            None,
            cam1,
            320.0,
            240.0,
            320,
            240,
        );
        if let Some(buf) = rgba {
            let non_empty = buf.chunks_exact(4).filter(|px| px[3] > 10).count();
            assert!(
                non_empty > 200,
                "3D crystal offscreen PBR render produced too few pixels: {non_empty}"
            );
        }
    }

    // 2. 3D 双缝干涉波面高度场 + 右屏光强分布 I(y)
    let wave_3d_src = include_str!("../../../lessons/simulations/double-slit-wave-3d.tutor");
    let mut w3d = PlayerState::from_source(wave_3d_src);
    assert!(
        w3d.diagnostics.is_empty(),
        "double-slit-wave-3d diag: {:?}",
        w3d.diagnostics
    );
    let vis2: HashSet<String> = w3d.d2_views.keys().cloned().collect();
    for step in 0..16 {
        let _ =
            w3d.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 25.0, Some(&vis2));
    }
    let v_wave = w3d.d2_views.get("v_wave").expect("v_wave missing");
    let cam2 = crate::scene_3d::scene_3d_camera(
        &v_wave.tree,
        body,
        &v_wave.program.view_bounds,
        [0.65, 0.45],
        &cam_state,
    );
    let overlay2 = w3d
        .sims
        .build_3d_sim_overlay("v_wave", &v_wave.tree, cam2, true)
        .expect("3D wave must emit heightfield mesh");
    assert!(
        overlay2.mesh.vertices.len() > 200,
        "expected smooth wave heightfield mesh"
    );
    let z_span = overlay2
        .mesh
        .vertices
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v.position[2]), hi.max(v.position[2]))
        });
    assert!(
        z_span.1 - z_span.0 > 0.05,
        "expected non-flat 3D wave oscillations, z_span={z_span:?}"
    );
    let inten = w3d
        .telemetry
        .probes
        .get("intensity")
        .expect("intensity probe missing");
    assert_eq!(inten.pts.len(), 96);

    // 3. 3D 绕球风洞流线 + z=0 二维切片 + 阻力探针
    let flow_3d_src = include_str!("../../../lessons/simulations/sphere-flow-3d.tutor");
    let mut f3d = PlayerState::from_source(flow_3d_src);
    assert!(
        f3d.diagnostics.is_empty(),
        "sphere-flow-3d diag: {:?}",
        f3d.diagnostics
    );
    let vis3: HashSet<String> = f3d.d2_views.keys().cloned().collect();
    for step in 0..12 {
        let _ =
            f3d.advance_d2_transitions_dirty_with_visible(100.0 + step as f64 * 25.0, Some(&vis3));
    }
    let v_3d = f3d.d2_views.get("v_3d").expect("v_3d missing");
    let cam3 = crate::scene_3d::scene_3d_camera(
        &v_3d.tree,
        body,
        &v_3d.program.view_bounds,
        [0.65, 0.45],
        &cam_state,
    );
    let overlay3 = f3d
        .sims
        .build_3d_sim_overlay("v_3d", &v_3d.tree, cam3, true)
        .expect("3D sphere flow must emit streamlines");
    assert!(
        !overlay3.spheres.is_empty(),
        "expected 3D flow tracer heads"
    );
    assert!(
        overlay3.cylinders.len() >= 100,
        "expected 3D streamline tubes, got {}",
        overlay3.cylinders.len()
    );
    let drag_val = f3d
        .telemetry
        .probes
        .get("drag")
        .map(|r| r.val)
        .unwrap_or(0.0);
    assert!(
        drag_val.is_finite() && drag_val > 0.0,
        "expected positive 3D pressure-integrated drag, got {drag_val}"
    );

    // 4. 3D 显微镜目镜相机聚焦与离屏渲染验证
    let (px, py, _) = cam3.project([0.0, 0.0, 0.0]);
    let loupe_cam = cam3.zoomed_loupe(
        f64::from(px) - body.width * 0.5,
        f64::from(py) - body.height * 0.5,
        4.0,
        220.0,
    );
    let (lx, ly, _) = loupe_cam.project([0.0, 0.0, 0.0]);
    assert!(
        (lx - 110.0).abs() < 1e-2 && (ly - 110.0).abs() < 1e-2,
        "3D microscope zoomed_loupe must center focus point at (110, 110), got ({lx}, {ly})"
    );
}

#[test]
fn ten_cross_domain_3d_lessons_step_and_emit_3d_overlays() {
    use std::collections::HashSet;

    let lessons: &[(&str, &str, &str)] = &[
        (
            "3d-thermo-ideal-gas.tutor",
            include_str!("../../../lessons/simulations/3d-thermo-ideal-gas.tutor"),
            "v_gas",
        ),
        (
            "3d-bio-cell-osmosis.tutor",
            include_str!("../../../lessons/simulations/3d-bio-cell-osmosis.tutor"),
            "v_cell",
        ),
        (
            "3d-optics-convex-lens.tutor",
            include_str!("../../../lessons/simulations/3d-optics-convex-lens.tutor"),
            "v_opt",
        ),
        (
            "3d-aero-cylinder-wake.tutor",
            include_str!("../../../lessons/simulations/3d-aero-cylinder-wake.tutor"),
            "v_aero",
        ),
        (
            "3d-geophysics-hydrothermal-plume.tutor",
            include_str!("../../../lessons/simulations/3d-geophysics-hydrothermal-plume.tutor"),
            "v_geo",
        ),
        (
            "3d-acoustics-phased-array.tutor",
            include_str!("../../../lessons/simulations/3d-acoustics-phased-array.tutor"),
            "v_ac",
        ),
        (
            "3d-materials-alloy-crystal.tutor",
            include_str!("../../../lessons/simulations/3d-materials-alloy-crystal.tutor"),
            "v_mat",
        ),
        (
            "3d-chemistry-catalyst-adsorption.tutor",
            include_str!("../../../lessons/simulations/3d-chemistry-catalyst-adsorption.tutor"),
            "v_chem",
        ),
        (
            "3d-microfluidics-venturi.tutor",
            include_str!("../../../lessons/simulations/3d-microfluidics-venturi.tutor"),
            "v_mf",
        ),
        (
            "3d-morphogenesis-turing-relief.tutor",
            include_str!("../../../lessons/simulations/3d-morphogenesis-turing-relief.tutor"),
            "v_rd",
        ),
    ];

    let body = tutorlang::CanvasRect {
        x: 0.0,
        y: 0.0,
        width: 480.0,
        height: 360.0,
    };
    let cam_state = crate::reader_state::ViewCameraState::default();

    for (name, src, view_id) in lessons {
        let mut st = PlayerState::from_source(src);
        assert!(
            st.diagnostics.is_empty(),
            "{name} diagnostics: {:?}",
            st.diagnostics
        );
        let visible: HashSet<String> = st.d2_views.keys().cloned().collect();
        for step in 0..8 {
            let _ = st.advance_d2_transitions_dirty_with_visible(
                100.0 + step as f64 * 25.0,
                Some(&visible),
            );
        }
        let view = st
            .d2_views
            .get(*view_id)
            .unwrap_or_else(|| panic!("{name}: missing view {view_id}"));
        let cam = crate::scene_3d::scene_3d_camera(
            &view.tree,
            body,
            &view.program.view_bounds,
            [0.65, 0.45],
            &cam_state,
        );
        let overlay = st
            .sims
            .build_3d_sim_overlay(view_id, &view.tree, cam, true)
            .unwrap_or_else(|| panic!("{name}: expected 3D sim overlay on {view_id}"));
        let total_geom =
            overlay.spheres.len() + overlay.cylinders.len() + overlay.mesh.vertices.len();
        assert!(total_geom > 0, "{name}: 3D overlay on {view_id} was empty");
    }
}

#[test]
fn loupe_outer_tangents_are_exact_and_skip_nested_circles() {
    let (rx, ry, r1) = (300.0_f32, 100.0_f32, 20.0_f32);
    let (cx, cy, r2) = (100.0_f32, 300.0_f32, 100.0_f32);
    let segs = crate::scene_renderer::loupe_outer_tangents(rx, ry, r1, cx, cy, r2)
        .expect("non-nested circles must have two outer common tangents");
    for [sx, sy, ex, ey] in segs {
        let d1 = (sx - rx).hypot(sy - ry);
        let d2 = (ex - cx).hypot(ey - cy);
        assert!(
            (d1 - r1).abs() < 1e-3,
            "start point must lie on reticle rim: {d1}"
        );
        assert!(
            (d2 - r2).abs() < 1e-3,
            "end point must lie on eyepiece rim: {d2}"
        );
        // 切线向量与两圆半径严格垂直
        let tx = ex - sx;
        let ty = ey - sy;
        let dot1 = tx * (sx - rx) + ty * (sy - ry);
        let dot2 = tx * (ex - cx) + ty * (ey - cy);
        assert!(
            dot1.abs() < 1e-2,
            "tangent must be orthogonal to reticle radius: {dot1}"
        );
        assert!(
            dot2.abs() < 1e-2,
            "tangent must be orthogonal to eyepiece radius: {dot2}"
        );
    }
    // 两条切线位于圆心连线两侧
    assert!((segs[0][0] - segs[1][0]).hypot(segs[0][1] - segs[1][1]) > r1);
    // 小圆完全落入大圆内部时返回 None
    assert!(
        crate::scene_renderer::loupe_outer_tangents(100.0, 300.0, 20.0, 110.0, 305.0, 100.0)
            .is_none()
    );
}

#[test]
fn stateful_dragology_pendulum_evolves_state_and_resumes_after_user_override() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/simulations/damped-pendulum-drag-ode.tutor");
    let src = std::fs::read_to_string(&path).expect("read damped-pendulum-drag-ode.tutor");
    let mut st = PlayerState::from_source(&src);
    assert!(st.diagnostics.is_empty(), "{:?}", st.diagnostics);

    // 确认 Phase 3 标量状态 pend 已编译并注册至 scene_plans
    assert_eq!(st.scene_plans.len(), 1);
    let read_pend = |s: &PlayerState, ch: &str| -> f64 { s.telemetry.scalars["pend"][ch] };

    // 1. 自由演化 30 帧：theta 应从 1.45 明显向 0 摆下
    let theta0 = read_pend(&st, "theta");
    assert!((theta0 - 1.45).abs() < 1e-6);
    st.step_deterministic(30, 16.0);
    let theta1 = read_pend(&st, "theta");
    assert!(
        theta1 < 1.2,
        "pendulum should swing down from 1.45, got {theta1}"
    );

    // 2. 用户直接把摆角改到 -2.0、角速度清零，再继续演化：必须从 -2.0 向正方向摆回！
    let _ = st.set_d2_state_value("v_pend", "pend.theta", serde_json::json!(-2.0));
    let _ = st.set_d2_state_value("v_pend", "pend.omega", serde_json::json!(0.0));
    st.step_deterministic(20, 16.0);
    let theta2 = read_pend(&st, "theta");
    let omega2 = read_pend(&st, "omega");
    assert!(
        theta2 > -2.0,
        "pendulum must resume swinging from -2.0 toward 0, got {theta2}"
    );
    assert!(
        omega2 > 0.0,
        "angular velocity must turn positive, got {omega2}"
    );
}

#[test]
fn scene_time_pause_resume_speed_and_reset_controls_sims_cleanly() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/simulations/damped-pendulum-drag-ode.tutor");
    let src = std::fs::read_to_string(&path).expect("read damped-pendulum-drag-ode.tutor");
    let mut st = PlayerState::from_source(&src);
    assert!(st.scene_has_sims("v_pend"));

    // 1. 初始播放态推进 10 帧：角度变化
    let t0 = 1000.0;
    for i in 0..10 {
        let _ = st.advance_sim_gpu_and_d2_dirty_with_visible(
            t0 + i as f64 * 16.0,
            None,
            None,
            2.0,
            true,
        );
    }
    let theta_run = st.telemetry.scalars["pend"]["theta"];
    assert!(
        theta_run < 1.44,
        "running scene should evolve theta, got {theta_run}"
    );

    // 2. 暂停后继续推进 20 帧：完全冻结
    let (paused, views) = st.toggle_scene_pause("v_pend");
    assert!(paused);
    assert!(views.contains(&"v_pend".to_owned()));
    for i in 10..30 {
        let (b, g) = st.advance_sim_gpu_and_d2_dirty_with_visible(
            t0 + i as f64 * 16.0,
            None,
            None,
            2.0,
            true,
        );
        assert!(b.is_empty() && g.is_empty(), "paused scene must stay idle");
    }
    let theta_paused = st.telemetry.scalars["pend"]["theta"];
    assert!(
        (theta_paused - theta_run).abs() < 1e-12,
        "paused theta must freeze"
    );

    // 3. 恢复播放后立即继续演化
    let (paused2, _) = st.toggle_scene_pause("v_pend");
    assert!(!paused2);
    for i in 30..45 {
        let _ = st.advance_sim_gpu_and_d2_dirty_with_visible(
            t0 + i as f64 * 16.0,
            None,
            None,
            2.0,
            true,
        );
    }
    let theta_resumed = st.telemetry.scalars["pend"]["theta"];
    assert!(
        theta_resumed < theta_paused - 0.01,
        "resumed scene must evolve again: {theta_paused} -> {theta_resumed}"
    );

    // 4. 复位仿真回到初始摆角 1.45
    let _ = st.reset_scene_sims("v_pend");
    let theta_reset = st.telemetry.scalars["pend"]["theta"];
    assert!(
        (theta_reset - 1.45).abs() < 1e-6,
        "reset should restore initial theta, got {theta_reset}"
    );
}

#[test]
fn zoom_2d_and_3d_reach_identical_24x_actual_projected_magnification() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/3d2d/lorenz-butterfly-attractor-3d.tutor");
    let src = std::fs::read_to_string(&path).expect("read lorenz-butterfly-attractor-3d.tutor");
    let mut st = PlayerState::from_source(&src);
    let body = tutorlang::CanvasRect {
        x: 0.0,
        y: 0.0,
        width: 520.0,
        height: 420.0,
    };

    // 1. 测量 1× 下 3D 实际投影屏幕跨度与 2D 实际可视世界跨度
    let proj_3d_span = |st: &PlayerState| -> f64 {
        let v3 = &st.d2_views["v3"];
        let cam = crate::scene_3d::scene_3d_camera(
            &v3.tree,
            body,
            &v3.program.view_bounds,
            v3.orbit_angles,
            &st.view_camera("v3"),
        );
        let (x0, y0, _) = cam.project([0.0, 0.0, 20.0]);
        let (x1, y1, _) = cam.project([1.0, 0.0, 20.0]);
        ((x1 - x0) as f64).hypot((y1 - y0) as f64)
    };
    let span_2d_width = |st: &PlayerState| -> f64 {
        let v2 = &st.d2_views["v2"];
        let base = crate::scene_renderer::resolve_2d_bounds(
            &v2.tree,
            v2.program.bounds,
            &v2.program.view_bounds,
        );
        let eff = st.view_camera("v2").apply_2d_bounds(base);
        (eff[1] - eff[0]).abs()
    };

    let d3_1x = proj_3d_span(&st);
    let w2_1x = span_2d_width(&st);

    // 2. 通过真实交互入口 `apply_view_zoom` 连续放大至上限（24×），验证 3D 实际投影像素距离与 2D 放大倍率完全一致！
    for _ in 0..20 {
        assert!(crate::reader::apply_view_zoom(&mut st, "v3", 0.5, 0.5, 1.3));
        assert!(crate::reader::apply_view_zoom(&mut st, "v2", 0.5, 0.5, 1.3));
    }
    let d3_max = proj_3d_span(&st);
    let w2_max = span_2d_width(&st);
    let ratio_3d = d3_max / d3_1x;
    let ratio_2d = w2_1x / w2_max;
    assert!(
        (ratio_3d - crate::reader_state::VIEW_MAX_ZOOM).abs() < 0.05,
        "3D actual projected magnification must reach {}× (not silently clamped by SpatialProjection), got {ratio_3d:.3}×",
        crate::reader_state::VIEW_MAX_ZOOM,
    );
    assert!(
        (ratio_2d - crate::reader_state::VIEW_MAX_ZOOM).abs() < 0.05,
        "2D actual magnification must reach {}×, got {ratio_2d:.3}×",
        crate::reader_state::VIEW_MAX_ZOOM,
    );
    assert!(
        (ratio_3d - ratio_2d).abs() < 0.05,
        "3D ({ratio_3d:.3}×) and 2D ({ratio_2d:.3}×) max magnification must match",
    );

    // 3. 连续缩小至下限（0.25×），验证 3D 与 2D 缩小倍率同样严格一致
    for _ in 0..30 {
        assert!(crate::reader::apply_view_zoom(
            &mut st, "v3", 0.5, 0.5, 0.75
        ));
        assert!(crate::reader::apply_view_zoom(
            &mut st, "v2", 0.5, 0.5, 0.75
        ));
    }
    let ratio_3d_min = proj_3d_span(&st) / d3_1x;
    let ratio_2d_min = w2_1x / span_2d_width(&st);
    assert!(
        (ratio_3d_min - crate::reader_state::VIEW_MIN_ZOOM).abs() < 0.02,
        "3D min magnification must reach {}×, got {ratio_3d_min:.3}×",
        crate::reader_state::VIEW_MIN_ZOOM,
    );
    assert!(
        (ratio_3d_min - ratio_2d_min).abs() < 0.02,
        "3D ({ratio_3d_min:.3}×) and 2D ({ratio_2d_min:.3}×) min magnification must match",
    );
}

#[test]
fn volume_3d_field_hits_zero_copy_vol_cache_when_only_opacity_state_changes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/3d2d/astronomy-pillars-of-creation-3d.tutor");
    let src = std::fs::read_to_string(&path).expect("read astronomy-pillars-of-creation-3d.tutor");
    let mut st = PlayerState::from_source(&src);
    assert!(st.diagnostics.is_empty(), "{:?}", st.diagnostics);

    let extract_vol = |st: &PlayerState| -> tutorlang::VolumeField3D {
        for n in &st.d2_views["v3"].tree.nodes {
            if let tutorlang::NodeGeom::Field {
                volume: Some(vol), ..
            } = &n.geom
            {
                return vol.clone();
            }
        }
        panic!("3D volume field missing");
    };

    let v0 = extract_vol(&st);
    assert!(
        !st.d2_views["v3"]
            .program
            .vol_cache
            .lock()
            .unwrap()
            .is_empty(),
        "3D volume field must populate vol_cache on initial eval"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert!(
            v0.gpu_program.is_some(),
            "pillars 3D volume must compile via Trace-to-WGSL GPU compute program"
        );
        assert!(
            v0.voxels.is_empty(),
            "GPU-compiled volume must skip CPU voxel buffer allocation"
        );
    }

    // 拖动观测波长 lam（只改 dust_opacity）：必须 O(1) 命中缓存且不重算/不触发 GPU Compute 重派发！
    let _ = st.set_numeric_state("lam", 3.8);
    let v1 = extract_vol(&st);
    assert_eq!(
        v0.content_hash, v1.content_hash,
        "changing lam must preserve content_hash"
    );
    assert!(
        v1.opacity < v0.opacity * 0.3,
        "opacity must update from {} to {}",
        v0.opacity,
        v1.opacity
    );
    assert!(
        (v1.emission_scale - v0.emission_scale).abs() < 1e-9,
        "lam must not alter emission_scale"
    );

    // 拖动紫外电离辉光 uv_glow（走 GPU emission_scale uniform）：同样 O(1) 零重算、零 GPU Compute 重派发！
    let _ = st.set_numeric_state("uv_glow", 1.7);
    let v2 = extract_vol(&st);
    assert_eq!(
        v1.content_hash, v2.content_hash,
        "changing uv_glow must preserve content_hash"
    );
    assert!(
        (v2.opacity - v1.opacity).abs() < 1e-9,
        "uv_glow must not alter dust opacity"
    );
    assert!(
        (v2.emission_scale - 1.7).abs() < 1e-9,
        "emission_scale must update to 1.7, got {}",
        v2.emission_scale
    );

    // 氢原子 3D 量子轨道（发散波函数）：同样全 GPU 符号编译，切换轨道零 CPU 体素循环
    let q_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons/3d2d/quantum-hydrogen-orbitals-3d.tutor");
    let q_src = std::fs::read_to_string(&q_path).expect("read quantum-hydrogen-orbitals-3d.tutor");
    let qst = PlayerState::from_source(&q_src);
    assert!(qst.diagnostics.is_empty(), "{:?}", qst.diagnostics);
    let qv = extract_vol(&qst);
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert!(qv.gpu_program.is_some() && qv.voxels.is_empty() && qv.diverging);
    }

    // 形态参数实时变化测试（fn 真正依赖状态变量 k）：
    // - 必须全 GPU 编译（零 CPU 体素）；
    // - 改 k 时 wgsl_hash 恒定（0 Shader 重编译！），仅更新 consts 与 content_hash；
    // - 真 Metal GPU 渲染两帧且画面像素有真实差异！
    let dep_src = r#"
sc = scene(title="morph-gpu-test")
k = sc.input(0.6, min=0.2, max=4.0)
op = sc.input(0.95, min=0.1, max=1.5)
v3 = sc.view(x=(-2.0, 2.0), y=(-2.0, 2.0), z=(-2.0, 2.0), bg=rgb(4, 6, 14))
def f(X, Y, Z):
    return np.exp(-k * (X * X + Y * Y + Z * Z))
v3.draw(volume(fn=f, x=(-2.0, 2.0), y=(-2.0, 2.0), z=(-2.0, 2.0), steps=(24, 24, 24), cmap="inferno", opacity=op))
"#;
    let mut dst = PlayerState::from_source(dep_src);
    assert!(dst.diagnostics.is_empty(), "{:?}", dst.diagnostics);
    let d0 = extract_vol(&dst);
    let _ = dst.set_numeric_state("op", 0.45);
    let d1 = extract_vol(&dst);
    assert_eq!(d0.content_hash, d1.content_hash);
    assert!((d1.opacity - 0.45).abs() < 1e-9);

    let _ = dst.set_numeric_state("k", 3.2);
    let d2 = extract_vol(&dst);
    assert_ne!(
        d1.content_hash, d2.content_hash,
        "changing morph state k must update content_hash"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        let p0 = d0
            .gpu_program
            .as_ref()
            .expect("morph field must have gpu_program");
        let p2 = d2
            .gpu_program
            .as_ref()
            .expect("morphed field must have gpu_program");
        assert!(d0.voxels.is_empty() && d2.voxels.is_empty());
        assert_eq!(
            p0.wgsl_hash, p2.wgsl_hash,
            "morphing scalar state k must preserve wgsl_hash (0 GPU ComputePipeline recompile)"
        );
        assert_ne!(
            p0.consts, p2.consts,
            "morphing scalar state k must update GPU consts buffer"
        );

        // 端到端真 Metal GPU 渲染验证：Pass 1 (cs_eval) + Pass 2 (cs_pack) + 体渲染均成功且两帧像素不同
        let body = tutorlang::CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 160.0,
            height: 160.0,
        };
        let cam_state = crate::reader_state::ViewCameraState::default();
        let view = &dst.d2_views["v3"];
        let cam = crate::scene_3d::scene_3d_camera(
            &view.tree,
            body,
            &view.program.view_bounds,
            [0.55, 0.35],
            &cam_state,
        );
        let mesh = crate::scene_3d::mesh_builder::build_scene_tree_mesh(
            &view.tree, cam, false, false, false, None, true, false, None, None,
        );
        let pmin = cam.to_display([-2.0, -2.0, -2.0]);
        let pmax = cam.to_display([2.0, 2.0, 2.0]);
        let render_vol = |vol: &tutorlang::VolumeField3D| {
            crate::scene_3d::gpu::render_math3d_offscreen_with_sim(
                &mesh,
                None,
                Some(crate::scene_3d::gpu::VolumeRenderInput {
                    source: crate::scene_3d::gpu::VolumeSource::Cpu(vol),
                    display_min: [pmin[0] as f32, pmin[1] as f32, pmin[2] as f32],
                    display_max: [pmax[0] as f32, pmax[1] as f32, pmax[2] as f32],
                    light_dir: [0.46, 0.28, 0.84],
                }),
                None,
                Some(tutorlang::SceneColor {
                    r: 4.0 / 255.0,
                    g: 6.0 / 255.0,
                    b: 14.0 / 255.0,
                    a: 1.0,
                }),
                cam,
                160.0,
                160.0,
                160,
                160,
            )
            .expect("GPU compute volume render must succeed on Metal")
        };
        let img0 = render_vol(&d0);
        let img2 = render_vol(&d2);
        let bright0 = img0
            .chunks_exact(4)
            .filter(|p| p[0] > 30 || p[1] > 30 || p[2] > 30)
            .count();
        let bright2 = img2
            .chunks_exact(4)
            .filter(|p| p[0] > 30 || p[1] > 30 || p[2] > 30)
            .count();
        assert!(
            bright0 > 100 && bright2 > 50,
            "GPU compute volume produced empty render: {bright0} vs {bright2}"
        );
        assert!(
            bright0 > bright2,
            "larger Gaussian decay k=3.2 ({bright2} bright px) must shrink cloud vs k=0.6 ({bright0} bright px)"
        );
    }
}

#[test]
fn codex_p1_2d_gpu_particles_positions_move_not_frozen() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../lessons/simulations/matter-phase-transition.tutor"
    ))
    .expect("read matter-phase-transition.tutor");
    let mut st = PlayerState::from_source(&src);
    assert!(
        st.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        st.diagnostics
    );
    let pos0: Vec<[f64; 3]> = st
        .sims
        .plan_runtimes
        .values()
        .next()
        .expect("plan runtime")
        .points
        .get("chamber")
        .expect("chamber points")
        .pos
        .clone();
    assert_eq!(pos0.len(), 4096);

    st.step_deterministic(6, 16.0);

    let pts1 = st
        .sims
        .plan_runtimes
        .values()
        .next()
        .expect("plan runtime")
        .points
        .get("chamber")
        .expect("chamber points");
    let mut max_disp = 0.0_f64;
    for (p0, p1) in pos0.iter().zip(pts1.pos.iter()) {
        assert!(p1[0].is_finite() && p1[1].is_finite());
        let d = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        max_disp = max_disp.max(d);
    }
    assert!(
        max_disp > 0.02,
        "2D GPU particles must advance CPU-readable positions (not freeze at initial pos), max_disp={max_disp}"
    );
}

#[test]
fn codex_p1_plan_group_disjoint_step_rules_preserve_both_channels() {
    let src = r#"
sc = scene(title="group-step-merge")
s = sc.state(domain.scalar(), x=1.0, y=2.0)
g = sc.state(domain.grid((8, 8), x=(0.0, 1.0), y=(0.0, 1.0)), a=1.0, b=2.0)
r_sx = rule.step(s, lambda st: {"x": st.x + 10.0})
r_sy = rule.step(s, lambda st: {"y": st.y + 20.0})
r_ga = rule.step(g, lambda gr: {"a": gr.a + 3.0})
r_gb = rule.step(g, lambda gr: {"b": gr.b + 5.0})
sc.evolve(plan.group(r_sx, r_sy, r_ga, r_gb), dt=1.0 / 60.0)
v = sc.view(x=(0, 1), y=(0, 1))
v.draw(heatmap(g.a))
"#;
    let mut st = PlayerState::from_source(src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    st.step_deterministic(1, 16.0);

    let rt = st.sims.plan_runtimes.values().next().expect("runtime");
    let sc_rt = rt.scalars.get("s").expect("scalar s");
    let ix_x = sc_rt.channels.iter().position(|c| c == "x").unwrap();
    let ix_y = sc_rt.channels.iter().position(|c| c == "y").unwrap();
    assert!(
        (sc_rt.values[ix_x] - 11.0).abs() < 1e-9,
        "rule 1 x update clobbered: got {}",
        sc_rt.values[ix_x]
    );
    assert!(
        (sc_rt.values[ix_y] - 22.0).abs() < 1e-9,
        "rule 2 y update missing: got {}",
        sc_rt.values[ix_y]
    );

    let gr_rt = rt.grids.get("g").expect("grid g");
    let cells = gr_rt.cells();
    let sa = gr_rt.scalar_slot("a", None).unwrap();
    let sb = gr_rt.scalar_slot("b", None).unwrap();
    assert!(
        (gr_rt.buf[sa * cells] - 4.0).abs() < 1e-5,
        "grid rule 1 a update clobbered: got {}",
        gr_rt.buf[sa * cells]
    );
    assert!(
        (gr_rt.buf[sb * cells] - 7.0).abs() < 1e-5,
        "grid rule 2 b update missing: got {}",
        gr_rt.buf[sb * cells]
    );
}

#[test]
fn codex_p2_multi_scene_same_state_id_isolated_telemetry_and_render() {
    let src = r#"
sc1 = scene(title="s1")
s = sc1.state(domain.scalar(), val=10.0)
g = sc1.state(domain.grid((8, 8), x=(0.0, 1.0), y=(0.0, 1.0)), u=1.0)
sc1.evolve(rule.rate(s, lambda st: {"val": 0.0}), dt=1.0 / 60.0)
v1 = sc1.view(x=(0, 1), y=(0, 1))
v1.draw(heatmap(g.u), text(text=f"{round(s.val, 1)}", at=(0.5, 0.5)))

sc2 = scene(title="s2")
s = sc2.state(domain.scalar(), val=-50.0)
g = sc2.state(domain.grid((8, 8), x=(0.0, 1.0), y=(0.0, 1.0)), u=9.0)
sc2.evolve(rule.rate(s, lambda st: {"val": 0.0}), dt=1.0 / 60.0)
v2 = sc2.view(x=(0, 1), y=(0, 1))
v2.draw(heatmap(g.u), text(text=f"{round(s.val, 1)}", at=(0.5, 0.5)))
"#;
    let mut st = PlayerState::from_source(src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    st.step_deterministic(2, 16.0);

    let t1 = st.telemetry_for_view("v1").scalars["s"]["val"];
    let t2 = st.telemetry_for_view("v2").scalars["s"]["val"];
    assert!(
        (t1 - 10.0).abs() < 1e-6 && (t2 - (-50.0)).abs() < 1e-6,
        "per-scene telemetry collided: v1={t1}, v2={t2}"
    );

    let ins1 = st.sims.inspect_view_sims("v1", &st.d2_views["v1"].tree);
    let ins2 = st.sims.inspect_view_sims("v2", &st.d2_views["v2"].tree);
    let rms1 = match ins1.first() {
        Some(crate::inspect::SimInspect::Wave { u_rms, .. }) => u_rms,
        other => panic!("expected Wave inspect for v1, got {other:?}"),
    };
    let rms2 = match ins2.first() {
        Some(crate::inspect::SimInspect::Wave { u_rms, .. }) => u_rms,
        other => panic!("expected Wave inspect for v2, got {other:?}"),
    };
    assert!(
        (rms1 - 1.0).abs() < 1e-4 && (rms2 - 9.0).abs() < 1e-4,
        "per-scene grid render/inspect collided: v1_rms={rms1}, v2_rms={rms2}"
    );
}

#[test]
fn codex_p2_pendulum_pointer_drag_session_writes_back_to_sim() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../lessons/simulations/damped-pendulum-drag-ode.tutor"
    ))
    .expect("read damped-pendulum-drag-ode.tutor");
    let mut st = PlayerState::from_source(&src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    st.step_deterministic(12, 16.0);

    let (bob_id, bob_pos, dragged_keys) = {
        let v = &st.d2_views["v_pend"];
        let bob = v
            .tree
            .nodes
            .iter()
            .find(|n| n.label.as_deref() == Some("摆球"))
            .expect("pendulum bob node");
        let (_, wt) = v
            .tree
            .get_with_world_transform(&bob.id)
            .expect("bob world transform");
        let pos = [wt.x, wt.y];
        let mut keys = std::collections::HashSet::new();
        if let Some(spec) = &bob.drag {
            crate::reader_state::collect_drag_spec_keys(spec, &mut keys);
        }
        (bob.id.clone(), pos, keys)
    };
    assert!(dragged_keys.contains("pend.theta"));

    let tel_begin = st.telemetry_for_view("v_pend").clone();
    let init_st =
        st.seed_drag_state_from_telemetry("v_pend", &st.d2_views["v_pend"].state, &dragged_keys);
    let mut session = tutorlang::DragSession::begin(
        &bob_id,
        bob_pos,
        &init_st,
        &st.d2_views["v_pend"].tree,
        |cand| {
            let tel = PlayerState::overlay_drag_state_on_telemetry(&tel_begin, cand);
            st.d2_views["v_pend"]
                .program
                .eval_tree_with_telemetry(cand, &tel)
        },
    )
    .expect("begin pendulum drag session");

    // 拖到左侧摆角 theta ≈ -1.1 rad (L=2.2 => x ≈ -1.96, y ≈ -1.0)
    let target_world = [-1.96, -1.0];
    let df = session
        .update(target_world, |cand| {
            let tel = PlayerState::overlay_drag_state_on_telemetry(&tel_begin, cand);
            st.d2_views["v_pend"]
                .program
                .eval_tree_with_telemetry(cand, &tel)
        })
        .expect("drag update");
    let preview_theta = df
        .preview_state
        .get("pend.theta")
        .and_then(|v| v.as_f64())
        .expect("preview pend.theta");
    assert!(
        preview_theta < -0.5,
        "pointer drag update must solve bob angle to left side, got theta={preview_theta}"
    );

    let (fst, _ftree) = session
        .finish(|cand| {
            let tel = PlayerState::overlay_drag_state_on_telemetry(&tel_begin, cand);
            st.d2_views["v_pend"]
                .program
                .eval_tree_with_telemetry(cand, &tel)
        })
        .expect("drag finish");
    let sibs = st.apply_drag_scalar_writebacks("v_pend", &fst, &dragged_keys);
    assert!(
        sibs.contains(&"v_phase".to_owned()),
        "drag writeback must refresh sibling v_phase view"
    );

    let sim_theta = st.telemetry_for_view("v_pend").scalars["pend"]["theta"];
    assert!(
        (sim_theta - preview_theta).abs() < 0.05 && sim_theta < -0.5,
        "simulation runtime must receive dragged theta: sim={sim_theta}, preview={preview_theta}"
    );
}

#[test]
fn codex_p2_cylinder_wake_y_zero_slice_samples_xz_not_xy() {
    let src = r#"
sc = scene(title="slice-test")
g = sc.state(
    domain.grid((8, 6, 4), x=(-1.0, 1.0), y=(-1.0, 1.0), z=(-1.0, 1.0)),
    u=lambda p: p.z * 100.0 + p.y * 10.0 + p.x,
)
sc.evolve(rule.rate(g, lambda gr: {"u": 0.0}), dt=1.0 / 60.0)
v = sc.view(x=(-1, 1), y=(-1, 1))
v.draw(heatmap(g.u, slice=("y", 0.0)))
"#;
    let st = PlayerState::from_source(src);
    assert!(
        st.diagnostics.is_empty(),
        "diagnostics: {:?}",
        st.diagnostics
    );
    let rt = st.sims.plan_runtimes.values().next().expect("runtime");
    let (w, h, rgba) = rt
        .render_grid_rgba_2d(
            "g",
            "u",
            Some(tutorlang::SimSliceSpec {
                normal: [0.0, 1.0, 0.0],
                offset: 0.0,
            }),
            "viridis",
            Some([-120.0, 120.0]),
            1.0,
        )
        .expect("render y=0 slice");
    assert_eq!(
        (w, h),
        (8, 4),
        "y=0 slice must have (nx, nz) = (8, 4) dimensions, not (nx, ny) = (8, 6)"
    );
    // 顶行 (z_max) 与底行 (z_min) 颜色必须显著不同（z 梯度占主导）
    let top_px = &rgba[0..4];
    let bot_px =
        &rgba[((h as usize - 1) * w as usize) * 4..((h as usize - 1) * w as usize) * 4 + 4];
    let color_diff = (i32::from(top_px[0]) - i32::from(bot_px[0])).abs()
        + (i32::from(top_px[1]) - i32::from(bot_px[1])).abs()
        + (i32::from(top_px[2]) - i32::from(bot_px[2])).abs();
    assert!(
        color_diff > 80,
        "y=0 x-z slice must show strong z variation between top={top_px:?} and bottom={bot_px:?}"
    );
}

#[test]
fn responsive_scene_cols_and_board_font_floors() {
    use crate::fonts::{BOARD_MIN_FONT_PT, clamp_logical_font_size, responsive_board_font_pt};
    use crate::reader::compute_responsive_scene_cols;

    assert_eq!(compute_responsive_scene_cols(1, 340.0), 1);
    assert_eq!(compute_responsive_scene_cols(2, 340.0), 1); // Mobile portrait stacks
    assert_eq!(compute_responsive_scene_cols(2, 560.0), 1); // Narrow split-screen stacks
    assert_eq!(compute_responsive_scene_cols(2, 640.0), 2); // iPad / Mac side-by-side
    assert_eq!(compute_responsive_scene_cols(3, 640.0), 2); // 3 views -> 2 + 1
    assert_eq!(compute_responsive_scene_cols(3, 920.0), 3); // Wide desktop -> 3 cols

    let mobile_unit = 240.0 / 700.0;
    let mobile_tick_screen_pt =
        clamp_logical_font_size(21.0, mobile_unit, BOARD_MIN_FONT_PT) * mobile_unit;
    assert!(
        (mobile_tick_screen_pt - BOARD_MIN_FONT_PT).abs() < 1e-6,
        "short mobile board ticks must clamp to >= 10pt, got {mobile_tick_screen_pt}"
    );
    let desktop_unit = 420.0 / 700.0;
    assert_eq!(
        clamp_logical_font_size(21.0, desktop_unit, BOARD_MIN_FONT_PT),
        21.0
    );

    assert_eq!(responsive_board_font_pt(14.0, 500.0), 14.0);
    let narrow_14 = responsive_board_font_pt(14.0, 320.0);
    assert!(narrow_14 < 14.0 && narrow_14 >= BOARD_MIN_FONT_PT);
    assert!(responsive_board_font_pt(10.5, 260.0) >= BOARD_MIN_FONT_PT);
}
