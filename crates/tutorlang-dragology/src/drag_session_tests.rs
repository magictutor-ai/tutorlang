use super::*;
use serde_json::json;
use tutorlang_ir::{DragSpec, NodeGeom, SceneColor, SceneNode, Transform2D, VaryParam};

fn state(entries: &[(&str, serde_json::Value)]) -> ModelState {
    let mut map = ModelState::new();
    for (k, v) in entries {
        map.insert((*k).to_owned(), v.clone());
    }
    map
}

fn point_node(id: &str, x: f64, y: f64, rot_deg: f64, drag: Option<DragSpec>) -> SceneNode {
    SceneNode {
        id: id.to_owned(),
        transform: Transform2D::translate(x, y).with_rot(rot_deg),
        opacity: 1.0,
        stroke: None,
        fill: Some(SceneColor::rgba(0.2, 0.4, 0.9, 1.0)),
        label: None,
        geom: NodeGeom::Point {
            radius: 0.3,
            point_style: tutorlang_ir::PointStyleKind::Point,
            trail: 0,
        },
        drag,
        emerge_from: None,
    }
}

#[test]
fn between_interpolates_transform_rotation_and_opacity_at_midpoint() {
    let s0 = state(&[("phase", json!("a"))]);
    let s1 = state(&[("phase", json!("b"))]);
    let spec = DragSpec::between_states(vec![s0.clone(), s1.clone()]);

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let is_b = st.get("phase").and_then(|v| v.as_str()) == Some("b");
        let mut n = point_node(
            "tri",
            if is_b { 10.0 } else { 0.0 },
            0.0,
            if is_b { 10.0 } else { 350.0 },
            Some(spec.clone()),
        );
        n.opacity = if is_b { 0.5 } else { 1.0 };
        Ok(SceneTree { nodes: vec![n] })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("tri", [0.0, 0.0], &s0, &t0, render).unwrap();
    let mid = sess.update([5.0, 0.0], render).unwrap();

    assert!((mid.progress - 0.5).abs() < 1e-6);
    let tri = mid.tree.get("tri").unwrap();
    assert!((tri.transform.x - 5.0).abs() < 1e-6);
    assert!((tri.transform.rot_deg % 360.0).abs() < 1e-6);
    assert!((tri.opacity - 0.75).abs() < 1e-6);
}

#[test]
fn exact_local_grab_pos_tracks_rotated_node_without_drift() {
    let s0 = state(&[("step", json!(0))]);
    let s1 = state(&[("step", json!(1))]);
    let spec = DragSpec::between_states(vec![s0.clone(), s1.clone()]);

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let step = st.get("step").and_then(|v| v.as_i64()).unwrap_or(0);
        let n = if step == 0 {
            point_node("arm", 0.0, 0.0, 90.0, Some(spec.clone()))
        } else {
            point_node("arm", 10.0, 0.0, 180.0, Some(spec.clone()))
        };
        Ok(SceneTree { nodes: vec![n] })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("arm", [0.0, 2.0], &s0, &t0, render).unwrap();
    let f0 = sess.update([0.0, 2.0], render).unwrap();
    assert!(f0.progress.abs() < 1e-6);
    assert!(f0.gap < 1e-6);

    let f1 = sess.update([8.0, 0.0], render).unwrap();
    assert!((f1.progress - 1.0).abs() < 1e-6);
    assert!(f1.gap < 1e-6);
}

#[test]
fn closest_supports_nested_between_tracks_with_stickiness_and_lock_past() {
    let s0 = state(&[("dir", json!("home"))]);
    let sr = state(&[("dir", json!("right"))]);
    let su = state(&[("dir", json!("up"))]);
    let spec = DragSpec::Closest {
        specs: vec![
            DragSpec::between_states(vec![s0.clone(), sr.clone()]),
            DragSpec::between_states(vec![s0.clone(), su.clone()]),
        ],
        stickiness: 0.5,
        lock_past: Some(2.0),
    };

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let pos = match st.get("dir").and_then(|v| v.as_str()) {
            Some("right") => (10.0, 0.0),
            Some("up") => (0.0, 10.0),
            _ => (0.0, 0.0),
        };
        Ok(SceneTree {
            nodes: vec![point_node("p", pos.0, pos.1, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("p", [0.0, 0.0], &s0, &t0, render).unwrap();
    let f1 = sess.update([4.0, 0.0], render).unwrap();
    assert!(f1.active_path.starts_with("closest/0"));
    let f2 = sess.update([4.0, 8.0], render).unwrap();
    assert!(f2.active_path.starts_with("closest/0"));
    let _ = sess.update([0.5, 0.0], render).unwrap();
    let f3 = sess.update([0.0, 5.0], render).unwrap();
    assert!(f3.active_path.starts_with("closest/1"));
}

#[test]
fn with_floating_floats_element_with_ghost_and_tether() {
    let s0 = state(&[("k", json!(0))]);
    let spec = DragSpec::fixed(s0.clone()).with_floating(Some(0.4), Some(2.0));
    let render = |_st: &ModelState| -> anyhow::Result<SceneTree> {
        Ok(SceneTree {
            nodes: vec![point_node("box", 0.0, 0.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("box", [0.0, 0.0], &s0, &t0, render).unwrap();
    let fr = sess.update([10.0, 0.0], render).unwrap();
    let ghost = fr.tree.get("box__ghost").expect("must emit ghost node");
    assert!((ghost.opacity - 0.4).abs() < 1e-6);
    let moved = fr.tree.get("box").unwrap();
    assert!(moved.transform.x > 1.5 && moved.transform.x <= 2.0 + 1e-6);
}

#[test]
fn with_snap_radius_snaps_preview_within_radius() {
    let s0 = state(&[("k", json!(0))]);
    let s1 = state(&[("k", json!(1))]);
    let spec = DragSpec::between_states(vec![s0.clone(), s1.clone()]).with_snap_radius(
        1.5,
        Some(150.0),
        false,
    );
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let x = if st.get("k").and_then(|v| v.as_i64()) == Some(1) {
            10.0
        } else {
            0.0
        };
        Ok(SceneTree {
            nodes: vec![point_node("knob", x, 0.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("knob", [0.0, 0.0], &s0, &t0, render).unwrap();
    let snapped = sess.update([9.0, 0.0], render).unwrap();
    assert!((snapped.tree.get("knob").unwrap().transform.x - 10.0).abs() < 1e-6);
    assert!(snapped.active_path.starts_with("snapped/"));
    let free = sess.update([5.0, 0.0], render).unwrap();
    assert!((free.tree.get("knob").unwrap().transform.x - 5.0).abs() < 1e-6);
    assert!(free.active_path.starts_with("unsnapped/"));
}

#[test]
fn when_far_switches_with_hysteresis_gap_in_and_gap_out() {
    let s_fg = state(&[("mode", json!("fg"))]);
    let s_bg = state(&[("mode", json!("bg"))]);
    let spec = DragSpec::fixed(s_fg.clone()).when_far(DragSpec::fixed(s_bg.clone()), 2.0, 4.0);
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let x = if st.get("mode").and_then(|v| v.as_str()) == Some("bg") {
            20.0
        } else {
            0.0
        };
        Ok(SceneTree {
            nodes: vec![point_node("p", x, 0.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s_fg).unwrap();
    let mut sess = DragSession::begin("p", [0.0, 0.0], &s_fg, &t0, render).unwrap();
    assert_eq!(sess.update([3.0, 0.0], render).unwrap().preview_state, s_fg);
    assert_eq!(sess.update([5.0, 0.0], render).unwrap().preview_state, s_bg);
    assert_eq!(sess.update([3.0, 0.0], render).unwrap().preview_state, s_bg);
    assert_eq!(sess.update([1.5, 0.0], render).unwrap().preview_state, s_fg);
}

#[test]
fn drop_target_computes_zero_gap_inside_and_infinity_outside() {
    let s0 = state(&[("zone", json!("none"))]);
    let s_in = state(&[("zone", json!("bin"))]);
    let spec = DragSpec::Closest {
        specs: vec![
            DragSpec::DropTarget {
                target_id: "bin".to_owned(),
                state: s_in.clone(),
                bounds_state: None,
            },
            DragSpec::fixed(s0.clone()),
        ],
        stickiness: 0.0,
        lock_past: None,
    };
    let render = |_st: &ModelState| -> anyhow::Result<SceneTree> {
        Ok(SceneTree {
            nodes: vec![
                SceneNode {
                    id: "bin".to_owned(),
                    transform: Transform2D::translate(8.0, 0.0),
                    opacity: 1.0,
                    stroke: None,
                    fill: None,
                    label: None,
                    geom: NodeGeom::Rect {
                        width: 4.0,
                        height: 4.0,
                        rx: 0.0,
                        stroke_width: 1.0,
                        line_style: tutorlang_ir::LineStyleKind::Solid,
                        normal: [0.0, 0.0, 1.0],
                    },
                    drag: None,
                    emerge_from: None,
                },
                point_node("item", 0.0, 0.0, 0.0, Some(spec.clone())),
            ],
        })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("item", [0.0, 0.0], &s0, &t0, render).unwrap();
    assert_eq!(sess.update([2.0, 1.0], render).unwrap().preview_state, s0);
    let inside = sess.update([10.0, 2.0], render).unwrap();
    assert_eq!(inside.preview_state, s_in);
    assert!(inside.gap.abs() < 1e-9);
}

#[test]
fn on_drop_and_during_transform_drop_state_and_preview() {
    let s0 = state(&[("x", json!(0)), ("dragging", json!(false))]);
    let s1 = state(&[("x", json!(1)), ("dragging", json!(false))]);
    let spec = DragSpec::between_states(vec![s0.clone(), s1.clone()])
        .during(state(&[("dragging", json!(true))]))
        .on_drop(state(&[("committed", json!(true))]), true)
        .with_drop_transition(180.0);

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let x = st.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as f64 * 10.0;
        let mut n = point_node("p", x, 0.0, 0.0, Some(spec.clone()));
        if st.get("dragging").and_then(|v| v.as_bool()) == Some(true) {
            n.opacity = 0.6;
        }
        Ok(SceneTree { nodes: vec![n] })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("p", [0.0, 0.0], &s0, &t0, render).unwrap();
    let fr = sess.update([9.0, 0.0], render).unwrap();
    assert!((fr.tree.get("p").unwrap().opacity - 0.6).abs() < 1e-6);
    assert_eq!(fr.preview_state.get("committed"), Some(&json!(true)));
    assert_eq!(fr.drop_transition_ms, Some(180.0));
}

#[test]
fn with_chaining_seamlessly_transitions_into_next_state_spec() {
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let step = st.get("step").and_then(|v| v.as_i64()).unwrap_or(0);
        let next_spec = match step {
            0 => DragSpec::closest_states(vec![
                state(&[("step", json!(0))]),
                state(&[("step", json!(1))]),
            ])
            .with_chaining(None, Some(120.0)),
            1 => DragSpec::closest_states(vec![
                state(&[("step", json!(1))]),
                state(&[("step", json!(2))]),
            ]),
            _ => DragSpec::fixed(state(&[("step", json!(2))])),
        };
        let x = step as f64 * 5.0;
        Ok(SceneTree {
            nodes: vec![point_node("chip", x, 0.0, 0.0, Some(next_spec))],
        })
    };

    let s0 = state(&[("step", json!(0))]);
    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("chip", [0.0, 0.0], &s0, &t0, render).unwrap();
    let fr = sess.update([9.5, 0.0], render).unwrap();
    assert_eq!(fr.preview_state.get("step"), Some(&json!(2)));
}

#[test]
fn vary_1d_and_on_circle_enforce_hard_bounds_under_extreme_pointers() {
    let base = state(&[("a", json!(2.0))]);
    let spec = DragSpec::Vary {
        params: vec![VaryParam {
            key: "a".to_owned(),
            min: Some(1.0),
            max: Some(6.0),
        }],
        base_state: base.clone(),
        constraint: None,
    };
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let a = st.get("a").and_then(|v| v.as_f64()).unwrap_or(2.0);
        Ok(SceneTree {
            nodes: vec![point_node("divider", a, 0.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&base).unwrap();
    let mut sess = DragSession::begin("divider", [2.0, 0.0], &base, &t0, render).unwrap();
    let mid = sess.update([4.25, 0.0], render).unwrap();
    assert!((mid.preview_state["a"].as_f64().unwrap() - 4.25).abs() < 1e-3);

    let extreme_hi = sess.update([1e6, -1e6], render).unwrap();
    let a_hi = extreme_hi.preview_state["a"].as_f64().unwrap();
    assert!(a_hi.is_finite() && (1.0..=6.0).contains(&a_hi));
    let extreme_lo = sess.update([-1e6, 0.0], render).unwrap();
    let a_lo = extreme_lo.preview_state["a"].as_f64().unwrap();
    assert!(a_lo.is_finite() && (1.0..=6.0).contains(&a_lo));
}

#[test]
fn zero_jump_and_no_nan_invariants_across_degenerate_inputs() {
    let s0 = state(&[("k", json!(0))]);
    let s1 = state(&[("k", json!(1))]);
    let spec = DragSpec::Between {
        specs: vec![DragSpec::fixed(s0.clone()), DragSpec::fixed(s1.clone())],
        sharpness: 3.0,
    };
    let render = |_st: &ModelState| -> anyhow::Result<SceneTree> {
        Ok(SceneTree {
            nodes: vec![point_node("p", 3.0, 4.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("p", [3.0, 4.0], &s0, &t0, render).unwrap();
    let fr = sess.update([3.0, 4.0], render).unwrap();
    assert!(fr.progress.is_finite() && fr.gap.is_finite());
    assert!(fr.grab_pos[0].is_finite() && fr.grab_pos[1].is_finite());
}

#[test]
fn vary_2d_gauss_newton_converges_in_few_evals_for_linear_drag() {
    use std::cell::Cell;
    let base = state(&[("x", json!(2.0)), ("y", json!(3.0))]);
    let spec = DragSpec::Vary {
        params: vec![
            VaryParam {
                key: "x".to_owned(),
                min: Some(0.0),
                max: Some(14.0),
            },
            VaryParam {
                key: "y".to_owned(),
                min: Some(0.0),
                max: Some(10.0),
            },
        ],
        base_state: base.clone(),
        constraint: None,
    };
    let eval_calls = Cell::new(0usize);
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        eval_calls.set(eval_calls.get() + 1);
        let x = st["x"].as_f64().unwrap();
        let y = st["y"].as_f64().unwrap();
        Ok(SceneTree {
            nodes: vec![point_node("p1", x, y, 0.0, Some(spec.clone()))],
        })
    };
    let t0 = render(&base).unwrap();
    let mut sess = DragSession::begin("p1", [2.0, 3.0], &base, &t0, render).unwrap();
    eval_calls.set(0);
    let fr = sess.update([7.25, 6.5], render).unwrap();
    let calls = eval_calls.get();
    assert!((fr.preview_state["x"].as_f64().unwrap() - 7.25).abs() < 1e-3);
    assert!((fr.preview_state["y"].as_f64().unwrap() - 6.5).abs() < 1e-3);
    assert!(
        calls <= 6,
        "expected <= 6 evals per 2D vary frame, got {calls}"
    );
}

#[test]
fn switch_to_state_and_follow_clones_palette_item_and_transfers_drag() {
    let s0 = state(&[("cloned", json!(false)), ("cx", json!(0.0))]);
    let s_cloned = state(&[("cloned", json!(true)), ("cx", json!(0.0))]);
    let spec_palette = DragSpec::switch_to_state_and_follow(s_cloned, Some("clone_1".to_owned()));
    let spec_clone = DragSpec::Vary {
        params: vec![VaryParam {
            key: "cx".to_owned(),
            min: Some(-10.0),
            max: Some(10.0),
        }],
        base_state: state(&[("cloned", json!(true)), ("cx", json!(0.0))]),
        constraint: None,
    };

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let mut nodes = vec![point_node(
            "palette",
            0.0,
            0.0,
            0.0,
            Some(spec_palette.clone()),
        )];
        if st["cloned"].as_bool().unwrap_or(false) {
            let cx = st["cx"].as_f64().unwrap_or(0.0);
            nodes.push(point_node(
                "clone_1",
                cx,
                0.0,
                0.0,
                Some(spec_clone.clone()),
            ));
        }
        Ok(SceneTree { nodes })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("palette", [0.0, 0.0], &s0, &t0, render).unwrap();
    // 第一帧立即触发 switch_to_state_and_follow，把焦点移交到 clone_1 并跟随到 x=5.0
    let fr = sess.update([5.0, 0.0], render).unwrap();
    assert_eq!(fr.preview_state["cloned"], json!(true));
    assert!((fr.preview_state["cx"].as_f64().unwrap() - 5.0).abs() < 1e-2);
}

#[test]
fn when_pointer_gates_branch_crossing_equals_sign() {
    // 跨等号移项演示：等号位于 x=0，只有指针跨过 x >= 0.5 才激活移项变号分支
    let s_lhs = state(&[("side", json!("lhs"))]);
    let s_rhs = state(&[("side", json!("rhs"))]);
    let spec = DragSpec::Closest {
        specs: vec![
            DragSpec::fixed(s_lhs.clone()),
            DragSpec::fixed(s_rhs.clone()).when_pointer(Some(0.5), None, None, None),
        ],
        stickiness: 0.0,
        lock_past: None,
    };
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let x = if st["side"] == "lhs" { -2.0 } else { 2.0 };
        Ok(SceneTree {
            nodes: vec![point_node("term", x, 0.0, 0.0, Some(spec.clone()))],
        })
    };

    let t0 = render(&s_lhs).unwrap();
    let mut sess = DragSession::begin("term", [-2.0, 0.0], &s_lhs, &t0, render).unwrap();
    // 指针在 x=0.2（尚未跨过门控阈值 0.5）：即使离 rhs 更近，也被门控屏蔽，仍停留在 lhs
    let fr_before = sess.update([0.2, 0.0], render).unwrap();
    assert_eq!(fr_before.preview_state["side"], json!("lhs"));
    // 指针跨过 x=1.5：右侧分支解禁，自动切到 rhs
    let fr_after = sess.update([1.5, 0.0], render).unwrap();
    assert_eq!(fr_after.preview_state["side"], json!("rhs"));
}

#[test]
fn with_floating_while_missing_only_floats_absent_node() {
    let s_present = state(&[("present", json!(true))]);
    let s_missing = state(&[("present", json!(false))]);
    let spec = DragSpec::Closest {
        specs: vec![
            DragSpec::fixed(s_present.clone()),
            DragSpec::fixed(s_missing.clone()),
        ],
        stickiness: 0.0,
        lock_past: None,
    }
    .with_floating_opts(None, None, true);

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        if st["present"].as_bool().unwrap_or(true) {
            Ok(SceneTree {
                nodes: vec![point_node("card", 0.0, 0.0, 0.0, Some(spec.clone()))],
            })
        } else {
            Ok(SceneTree { nodes: vec![] })
        }
    };

    let t0 = render(&s_present).unwrap();
    let mut sess = DragSession::begin("card", [0.0, 0.0], &s_present, &t0, render).unwrap();
    // 当 card 存在于预览树中时，while_missing=true 不改变其位置（停在 x=0）
    let fr1 = sess.update([0.2, 0.0], render).unwrap();
    let (_, tf1) = fr1.tree.get_with_world_transform("card").unwrap();
    assert!((tf1.x - 0.0).abs() < 1e-6);

    // 强制测试纯缺失态：从 start_tree 克隆 card 并漂浮到指针 [4.0, 2.0]
    let spec_missing = DragSpec::fixed(s_missing.clone()).with_floating_opts(None, None, true);
    let render_m = |st: &ModelState| -> anyhow::Result<SceneTree> {
        if st["present"].as_bool().unwrap_or(true) {
            Ok(SceneTree {
                nodes: vec![point_node(
                    "card",
                    0.0,
                    0.0,
                    0.0,
                    Some(spec_missing.clone()),
                )],
            })
        } else {
            Ok(SceneTree { nodes: vec![] })
        }
    };
    let t0_m = render_m(&s_present).unwrap();
    let mut sess_m = DragSession::begin("card", [0.0, 0.0], &s_present, &t0_m, render_m).unwrap();
    let fr2 = sess_m.update([4.0, 2.0], render_m).unwrap();
    let (_, tf2) = fr2.tree.get_with_world_transform("card").unwrap();
    assert!((tf2.x - 4.0).abs() < 1e-6 && (tf2.y - 2.0).abs() < 1e-6);
}

#[test]
fn emerge_from_interpolates_new_node_from_source_position() {
    let t0 = SceneTree {
        nodes: vec![point_node("origin", 1.0, 2.0, 0.0, None)],
    };
    let mut child = point_node("sprout", 9.0, 6.0, 0.0, None);
    child.emerge_from = Some("origin".to_owned());
    let t1 = SceneTree {
        nodes: vec![point_node("origin", 1.0, 2.0, 0.0, None), child],
    };
    let mid = crate::lerp_scene_tree(&t0, &t1, 0.5);
    let (node, tf) = mid.get_with_world_transform("sprout").unwrap();
    assert!((tf.x - 5.0).abs() < 1e-6 && (tf.y - 4.0).abs() < 1e-6);
    assert!((node.opacity - 0.5).abs() < 1e-6);
}

// =========================================================================
// 5 个非教学 Dragology 通用性压力测试集（正交覆盖极限边界）
// =========================================================================

#[test]
fn stress_drag_to_copy_clones_and_keeps_original_in_palette() {
    let s0 = state(&[("items", json!([]))]);
    let s1 = state(&[("items", json!([{"id": "c1", "x": 0.0, "y": 0.0}]))]);
    let palette_spec = DragSpec::switch_to_state_and_follow(s1, Some("c1".to_owned()));
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let mut nodes = vec![point_node(
            "palette_src",
            0.0,
            0.0,
            0.0,
            Some(palette_spec.clone()),
        )];
        if let Some(arr) = st["items"].as_array() {
            for item in arr {
                let id = item["id"].as_str().unwrap();
                let x = item["x"].as_f64().unwrap_or(0.0);
                let y = item["y"].as_f64().unwrap_or(0.0);
                let item_spec = DragSpec::Vary {
                    params: vec![
                        VaryParam {
                            key: "x".to_owned(),
                            min: Some(-20.0),
                            max: Some(20.0),
                        },
                        VaryParam {
                            key: "y".to_owned(),
                            min: Some(-20.0),
                            max: Some(20.0),
                        },
                    ],
                    base_state: state(&[
                        ("items", json!([{"id": id, "x": x, "y": y}])),
                        ("x", json!(x)),
                        ("y", json!(y)),
                    ]),
                    constraint: None,
                };
                let cur_x = st.get("x").and_then(|v| v.as_f64()).unwrap_or(x);
                let cur_y = st.get("y").and_then(|v| v.as_f64()).unwrap_or(y);
                nodes.push(point_node(id, cur_x, cur_y, 0.0, Some(item_spec)));
            }
        }
        Ok(SceneTree { nodes })
    };

    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("palette_src", [0.0, 0.0], &s0, &t0, render).unwrap();
    let fr = sess.update([6.0, 3.0], render).unwrap();
    // 原件留在 (0,0)，新副本 c1 跟着指针移动到 (6,3)
    assert!(fr.tree.get_with_world_transform("palette_src").is_some());
    let (_, tf_clone) = fr.tree.get_with_world_transform("c1").unwrap();
    assert!((tf_clone.x - 6.0).abs() < 1e-2 && (tf_clone.y - 3.0).abs() < 1e-2);
}

#[test]
fn stress_lists_2d_cross_container_reorder_with_floating_while_missing() {
    // 模拟 Kanban/Lists-2D：卡片在 ColA / ColB 之间跨列重排，悬空态缺失时保持漂浮
    let s_col_a = state(&[("col", json!("A")), ("idx", json!(0))]);
    let s_col_b = state(&[("col", json!("B")), ("idx", json!(1))]);
    let s_air = state(&[("col", json!("none")), ("idx", json!(-1))]);
    let spec = DragSpec::Closest {
        specs: vec![
            DragSpec::fixed(s_col_a.clone()),
            DragSpec::fixed(s_col_b.clone()),
        ],
        stickiness: 0.0,
        lock_past: None,
    }
    .when_far(DragSpec::fixed(s_air.clone()), 2.0, 2.5)
    .with_floating_opts(None, None, true);

    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let col = st["col"].as_str().unwrap();
        let nodes = match col {
            "A" => vec![point_node("task_1", 0.0, 0.0, 0.0, Some(spec.clone()))],
            "B" => vec![point_node("task_1", 8.0, 2.0, 0.0, Some(spec.clone()))],
            _ => vec![],
        };
        Ok(SceneTree { nodes })
    };

    let t0 = render(&s_col_a).unwrap();
    let mut sess = DragSession::begin("task_1", [0.0, 0.0], &s_col_a, &t0, render).unwrap();
    // 拖到远离两列的空白区 (4.0, 8.0)：进入背景态并触发 while_missing 漂浮
    let fr_air = sess.update([4.0, 8.0], render).unwrap();
    assert_eq!(fr_air.preview_state["col"], json!("none"));
    let (_, tf_air) = fr_air.tree.get_with_world_transform("task_1").unwrap();
    assert!((tf_air.x - 4.0).abs() < 1e-5 && (tf_air.y - 8.0).abs() < 1e-5);
    // 拖到 ColB 附近 (7.8, 2.1)：自动吸附落入 B 列
    let fr_b = sess.update([7.8, 2.1], render).unwrap();
    assert_eq!(fr_b.preview_state["col"], json!("B"));
}

#[test]
fn stress_change_frame_preserves_grab_anchor_under_rotated_scaled_parent() {
    // 父容器旋转 90° + 缩放 2x，子点局部沿 x 轴 vary，验证世界指针准确反解无漂移
    let base = state(&[("lx", json!(1.0))]);
    let spec = DragSpec::Vary {
        params: vec![VaryParam {
            key: "lx".to_owned(),
            min: Some(-5.0),
            max: Some(5.0),
        }],
        base_state: base.clone(),
        constraint: None,
    };
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let lx = st["lx"].as_f64().unwrap();
        let parent = SceneNode {
            id: "rot_frame".to_owned(),
            transform: Transform2D {
                x: 1.0,
                y: 2.0,
                z: 0.0,
                rot_deg: 90.0,
                scale_x: 2.0,
                scale_y: 2.0,
            },
            opacity: 1.0,
            stroke: None,
            fill: None,
            label: None,
            geom: NodeGeom::Group {
                children: vec![point_node("child", lx, 0.0, 0.0, Some(spec.clone()))],
            },
            drag: None,
            emerge_from: None,
        };
        Ok(SceneTree {
            nodes: vec![parent],
        })
    };
    // lx=1.0 在旋转 90°、缩放 2x、平移 (1,2) 后，世界坐标 = (1, 2 + 2*1) = (1, 4)
    let t0 = render(&base).unwrap();
    let mut sess = DragSession::begin("child", [1.0, 4.0], &base, &t0, render).unwrap();
    // 沿世界 +Y 拖到 (1, 8) -> 对应局部 lx = (8 - 2) / 2 = 3.0
    let fr = sess.update([1.0, 8.0], render).unwrap();
    assert!((fr.preview_state["lx"].as_f64().unwrap() - 3.0).abs() < 1e-2);
}

#[test]
fn stress_chain_of_links_multi_hop_chaining_transitions() {
    // 连续多跳链式跃迁：0 -> 1 -> 2
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let step = st["step"].as_i64().unwrap();
        let next_step = (step + 1).min(2);
        let spec = DragSpec::between_states(vec![
            state(&[("step", json!(step))]),
            state(&[("step", json!(next_step))]),
        ])
        .with_snap_radius(0.6, None, true);
        Ok(SceneTree {
            nodes: vec![point_node("link", step as f64 * 4.0, 0.0, 0.0, Some(spec))],
        })
    };
    let s0 = state(&[("step", json!(0))]);
    let t0 = render(&s0).unwrap();
    let mut sess = DragSession::begin("link", [0.0, 0.0], &s0, &t0, render).unwrap();
    let fr1 = sess.update([3.8, 0.0], render).unwrap();
    assert_eq!(fr1.preview_state["step"], json!(1));
    let fr2 = sess.update([7.9, 0.0], render).unwrap();
    assert_eq!(fr2.preview_state["step"], json!(2));
}

#[test]
fn stress_hanoi_constrained_discrete_moves_with_between_and_closest() {
    // 汉诺塔：小盘只能在合法柱子（0, 1, 2）之间沿轨道切换，非法柱子被排除出候选集
    let s_peg0 = state(&[("peg", json!(0))]);
    let s_peg2 = state(&[("peg", json!(2))]);
    // 假设柱 1 顶部有更小的盘（不可放置），仅允许 0 <-> 2
    let spec = DragSpec::Closest {
        specs: vec![DragSpec::between_states(vec![
            s_peg0.clone(),
            s_peg2.clone(),
        ])],
        stickiness: 0.0,
        lock_past: None,
    };
    let render = |st: &ModelState| -> anyhow::Result<SceneTree> {
        let peg = st["peg"].as_i64().unwrap();
        Ok(SceneTree {
            nodes: vec![point_node(
                "disk",
                peg as f64 * 5.0,
                0.0,
                0.0,
                Some(spec.clone()),
            )],
        })
    };
    let t0 = render(&s_peg0).unwrap();
    let mut sess = DragSession::begin("disk", [0.0, 0.0], &s_peg0, &t0, render).unwrap();
    // 拖到中点偏右 x=7.5 -> 落定柱 2（绝不会落到非法柱 1）
    let fr = sess.update([7.5, 0.0], render).unwrap();
    assert_eq!(fr.preview_state["peg"], json!(2));
}
