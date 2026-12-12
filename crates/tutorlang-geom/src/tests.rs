use super::*;
use serde_json::json;
use tutorlang_ir::ScriptCommand;

fn make_cmd(
    seq: u32,
    op: &str,
    id: &str,
    container_id: &str,
    args: serde_json::Value,
    kwargs: serde_json::Value,
) -> ScriptCommand {
    ScriptCommand {
        seq,
        op: op.to_owned(),
        id: id.to_owned(),
        bound_name: id.to_owned(),
        container_id: container_id.to_owned(),
        line: seq,
        column: 1,
        args_json: args.to_string(),
        kwargs_json: kwargs.to_string(),
    }
}

#[test]
fn spatial_projection_preserves_default_origin_and_authored_direction() {
    let frame = CanvasRect {
        x: 0.0,
        y: 0.0,
        width: 1200.0,
        height: 675.0,
    };
    let default_angles = [-std::f64::consts::FRAC_PI_6, 20.0_f64.to_radians()];
    let default =
        SpatialProjection::from_view(frame, SpatialViewOptions::default(), default_angles);
    let (x, y, _) = default.project([0.0, 0.0, 0.0]);
    assert_eq!(x, 600.0);
    assert!((y - 407.977).abs() < 0.001);
    assert_eq!(default.scale, 50.0);
    let [left, right] = default.clip_line([0.0; 3], [1.0, 0.0, 0.0], false).unwrap();
    assert_eq!(left[0], default.bounds[0][0] * 1.5);
    assert_eq!(right[0], default.bounds[0][1] * 1.5);
    let ray = default.clip_line([0.0; 3], [1.0, 0.0, 0.0], true).unwrap();
    assert_eq!(ray, [[0.0; 3], right]);

    let authored = SpatialProjection::from_view(
        frame,
        SpatialViewOptions {
            direction: Some([2.0, -5.0, 3.0]),
            bounds: Some([-5.0, 5.0, -5.0, 5.0, -5.0, 5.0]),
            show_plate: None,
        },
        default_angles,
    );
    assert_eq!(authored.project([0.0; 3]), (600.0, 337.5, 0.0));
    let (x, _, _) = authored.project([1.0, 0.0, 0.0]);
    assert!(x < 600.0);
    let (x, y, _) = authored.project([2.0, -5.0, 3.0]);
    assert_eq!((x, y), (600.0, 337.5));
}

#[test]
fn expr_evaluates_implicit_mul_trig_and_powers() {
    let mut vars = std::collections::HashMap::new();
    vars.insert("x".to_owned(), std::f64::consts::FRAC_PI_6);
    let y = eval_math_expr("2sin(x) + cos(0) - 0.5", &vars).unwrap();
    assert!((y - 1.5).abs() < 1e-9);
}

#[test]
fn expr_selects_only_the_active_piecewise_branch() {
    let mut vars = std::collections::HashMap::from([("t".to_owned(), 0.5)]);
    let expr = "If(t < 1, t^2, If(t <= 2, 1 + t, undefined_branch))";
    assert_eq!(eval_math_expr(expr, &vars).unwrap(), 0.25);
    vars.insert("t".to_owned(), 2.0);
    assert_eq!(eval_math_expr(expr, &vars).unwrap(), 3.0);
    assert!(eval_math_expr("If(t < 1, t)", &vars).unwrap().is_nan());
}

#[test]
fn timeline_evaluates_tween_connect_and_gate_blocking() {
    let cmds = vec![
        make_cmd(1, "card", "c1", "c1", json!([]), json!({ "title": "A" })),
        make_cmd(2, "point", "p", "c1", json!([0, 0]), json!({})),
        make_cmd(3, "say", "", "c1", json!(["移动箭头到右方"]), json!({})),
        make_cmd(
            4,
            "tween",
            "",
            "c1",
            json!([{ "$ref": "p", "$kind": "point" }]),
            json!({ "x": 10.0, "duration": 1000, "easing": "linear", "at": "start" }),
        ),
        make_cmd(
            5,
            "predict_drag",
            "g1",
            "c1",
            json!([{ "$ref": "p", "$kind": "point" }]),
            json!({ "prompt": "拖一下" }),
        ),
        make_cmd(6, "say", "", "c1", json!(["后续讲解"]), json!({})),
    ];

    let mut tl = TutorTimelineRuntime::default();
    let beats = tl.ingest_ir_commands(&cmds);
    let tail = tl.finish_stream();
    assert_eq!(beats.len() + tail.len(), 2);

    // t=500ms 线性缓动到达 x=5.0
    let mid = tl.evaluate_at(500.0);
    let pose = mid.tween_poses.get("p").unwrap();
    assert!((pose.x.unwrap() - 5.0).abs() < 1e-6);
    assert!(mid.blocked_by_gate.is_none());

    // 未解锁门控前不能越过第一拍终点
    let blocked = tl.evaluate_at(10_000.0);
    assert!(blocked.blocked_by_gate.is_some());
    assert_eq!(blocked.active_beat_index, Some(0));

    // 解锁后推进到结束
    assert!(tl.unlock_gate(5));
    let unblocked = tl.evaluate_at(10_000.0);
    assert!(unblocked.blocked_by_gate.is_none());
    assert!(unblocked.ended);
}

#[test]
fn parses_cue_color_hex_into_active_highlight_enclose_and_link() {
    let cmds = vec![
        make_cmd(1, "card", "c1", "c1", json!([]), json!({ "title": "A" })),
        make_cmd(2, "say", "", "c1", json!(["看这个点和连线"]), json!({})),
        make_cmd(
            3,
            "highlight",
            "",
            "c1",
            json!([{ "$ref": "v", "$kind": "view", "$part": "p" }]),
            json!({ "at": "start", "color": "#3b82f6", "duration": 1000 }),
        ),
        make_cmd(
            4,
            "enclose",
            "",
            "c1",
            json!([{ "$ref": "v", "$kind": "view", "$part": "p" }]),
            json!({ "at": "start", "color": "Color(#f97316)", "duration": 1000 }),
        ),
        make_cmd(
            5,
            "link",
            "",
            "c1",
            json!([
                { "$ref": "v", "$kind": "view", "$part": "p" },
                { "$ref": "v", "$kind": "view", "$part": "q" }
            ]),
            json!({ "at": "start", "color": "#8b5cf6", "duration": 1000 }),
        ),
    ];

    let mut tl = TutorTimelineRuntime::default();
    tl.ingest_ir_commands(&cmds);
    tl.finish_stream();
    let eval = tl.evaluate_at(400.0);
    assert_eq!(eval.active_highlights[0].color_hex, Some(0x3b82f6));
    assert_eq!(eval.active_encloses[0].color_hex, Some(0xf97316));
    assert_eq!(eval.active_links[0].color_hex, Some(0x8b5cf6));
}
