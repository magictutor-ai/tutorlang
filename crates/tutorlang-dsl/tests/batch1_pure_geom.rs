use std::path::Path;

use serde_json::Value as JsonValue;
use tutorlang_dsl::{SceneProgram, TutorLangSession};
use tutorlang_ir::{DragSpec, NodeGeom, SceneNode, SceneTelemetry};

fn first_view(session: &TutorLangSession) -> &SceneProgram {
    let mut keys: Vec<&String> = session.d2_views().keys().collect();
    keys.sort();
    session
        .d2_views()
        .get(keys[0])
        .expect("至少应有 1 个 D2 视图")
}

fn load_demo(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../lessons")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("读取 {} 失败: {e}", path.display()))
}

fn find_node<'a>(nodes: &'a [SceneNode], id: &str) -> Option<&'a SceneNode> {
    for n in nodes {
        if n.id == id {
            return Some(n);
        }
        if let NodeGeom::Group { children } = &n.geom
            && let Some(found) = find_node(children, id)
        {
            return Some(found);
        }
    }
    None
}

#[test]
fn e2e_fifteen_puzzle_pure_geom_and_drag_transition() {
    // Given 已迁至纯几何值 + v.draw + sc.state 的 fifteen.tutor
    let src = load_demo("demos/fifteen.tutor");
    let mut session = TutorLangSession::new();
    let res = session.eval_all(&src);
    assert!(res.ok, "fifteen.tutor 求值失败: {:?}", res.diagnostics);

    let views = session.d2_views();
    assert_eq!(views.len(), 1);
    let prog = first_view(&session);
    let tree = prog
        .eval_tree(&prog.initial_state)
        .expect("eval initial tree");

    // Then 8 个数字方块均存在，且与空格相邻的 tile_8 绑定了 between 拖拽规格
    for k in 1..=8 {
        assert!(
            find_node(&tree.nodes, &format!("tile_{k}")).is_some(),
            "缺少方块 tile_{k}"
        );
    }
    let tile8 = find_node(&tree.nodes, "tile_8").unwrap();
    let Some(DragSpec::WithDropTransition { inner, .. }) = &tile8.drag else {
        panic!(
            "tile_8 应绑定 WithDropTransition(Between)，实际: {:?}",
            tile8.drag
        );
    };
    let DragSpec::Between { specs, .. } = inner.as_ref() else {
        panic!("内层应为 Between，实际: {inner:?}");
    };
    assert_eq!(specs.len(), 2);

    // 验证切换到目标状态后拼图判定 solved
    let mut solved_state = prog.initial_state.clone();
    solved_state.insert(
        "board".to_owned(),
        serde_json::json!([1, 2, 3, 4, 5, 6, 7, 8, 0]),
    );
    let solved_tree = prog.eval_tree(&solved_state).expect("eval solved tree");
    let has_solved_text = solved_tree
        .nodes
        .iter()
        .any(|n| matches!(&n.geom, NodeGeom::Text { content, .. } if content.contains("拼图完成")));
    assert!(has_solved_text, "切换至完成态后顶部文案应更新为拼图完成");
}

#[test]
fn e2e_polar_curve_and_polar_coord_coexist_without_collision() {
    // Given 同时使用 polar_curve(...) 与坐标转换 polar(r, th) 的极坐标课
    let src = load_demo("demos/polar-integral-trail.tutor");
    let mut session = TutorLangSession::new();
    let res = session.eval_all(&src);
    assert!(
        res.ok,
        "polar-integral-trail.tutor 求值失败: {:?}",
        res.diagnostics
    );
    assert_eq!(session.d2_views().len(), 2);

    // 验证两视图均可求值且心形线与动点 P 均存在
    let v1 = first_view(&session);
    let t1 = v1.eval_tree(&v1.initial_state).expect("eval v1");
    assert!(find_node(&t1.nodes, "cardioid").is_some());
    let p_node = find_node(&t1.nodes, "P").expect("应包含动点 P");
    assert!(p_node.drag.is_some(), "动点 P 应保留 along 拖拽声明");

    // 验证时间轴 spotlight(cardioid, P) / highlight(cardioid) 正确指向 v1 的节点
    let cmds_json = serde_json::to_string(&res.commands).unwrap();
    assert!(
        cmds_json.contains("cardioid"),
        "旁白节拍应包含指向 cardioid 的高亮/聚光指令: {cmds_json}"
    );
}

#[test]
fn e2e_robot_arm_nested_groups_and_circuit_drop_target_resolution() {
    // 1. Robot Arm 嵌套 group 逆运动学
    let arm_src = load_demo("demos/robot-arm.tutor");
    let mut arm_sess = TutorLangSession::new();
    let arm_res = arm_sess.eval_all(&arm_src);
    assert!(
        arm_res.ok,
        "robot-arm.tutor 失败: {:?}",
        arm_res.diagnostics
    );
    let arm_prog = first_view(&arm_sess);
    let arm_tree = arm_prog.eval_tree(&arm_prog.initial_state).unwrap();
    let eff = find_node(&arm_tree.nodes, "arm1__arm2__effector")
        .or_else(|| find_node(&arm_tree.nodes, "effector"))
        .expect("应保留嵌套 effector 节点");
    assert!(matches!(eff.drag, Some(DragSpec::Vary { .. })));

    // 2. Circuit Builder：drop_target(slot_series) 与 emerge_from(r3_palette) 解析为 DrawInstanceId
    let ckt_src = load_demo("demos/circuit-builder.tutor");
    let mut ckt_sess = TutorLangSession::new();
    let ckt_res = ckt_sess.eval_all(&ckt_src);
    assert!(
        ckt_res.ok,
        "circuit-builder.tutor 失败: {:?}",
        ckt_res.diagnostics
    );
    let ckt_prog = first_view(&ckt_sess);
    let mut st = ckt_prog.initial_state.clone();
    st.insert("has_r3".to_owned(), JsonValue::Bool(true));
    let ckt_tree = ckt_prog.eval_tree(&st).unwrap();
    assert!(find_node(&ckt_tree.nodes, "slot_series").is_some());
    assert!(find_node(&ckt_tree.nodes, "r3_palette").is_some());
    let has_emerge = ckt_tree
        .nodes
        .iter()
        .any(|n| n.emerge_from.as_deref() == Some("r3_palette"));
    assert!(
        has_emerge,
        "R3 应解析 emerge_from 为 r3_palette 的 DrawInstanceId"
    );
}

#[test]
fn draw_duplicate_geom_disambiguates_instance_ids_and_preserves_z_order() {
    let src = r#"
sc = scene(title="Duplicate Draw")
v = sc.view(x=(-4, 4), y=(-4, 4))
p = point(at=(1.0, 2.0), fill=Color.blue)
q = circle(at=(0.0, 0.0), r=1.0, stroke=Color.red)
v.draw(p, q, p)
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "求值失败: {:?}", res.diagnostics);
    let prog = first_view(&session);
    let (tree, geom_map) = prog
        .eval_tree_with_instances(&prog.initial_state, &SceneTelemetry::default())
        .unwrap();

    // 严格保持 z-order：p, q, p#2
    let ids: Vec<&str> = tree.nodes.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, vec!["p", "q", "p#2"]);
    // GeomId -> DrawInstanceId[] 完整记录两次绘制
    assert_eq!(
        geom_map.get("p").map(Vec::as_slice),
        Some(&["p".to_owned(), "p#2".to_owned()][..])
    );
}

#[test]
fn multiview_highlight_broadcasts_and_link_requires_unambiguous_handle() {
    // 1. 同一几何体在两屏绘制：highlight(g) 广播至两屏，link(h1, h2) 明确单屏连接
    let ok_src = r#"
sc = scene(title="MultiView D4")
v1 = sc.view(title="Left", x=(-3, 3), y=(-3, 3))
v2 = sc.view(title="Right", x=(-3, 3), y=(-3, 3))
g = circle(at=(0.0, 0.0), r=1.0, stroke=Color.blue)
h1 = v1.draw(g)
h2 = v2.draw(g)
md("跨屏观察圆").say().at("圆", [highlight(g), link(h1, h2)])
"#;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(ok_src);
    assert!(res.ok, "跨屏 D4 求值失败: {:?}", res.diagnostics);
    let mut view_ids: Vec<String> = sess.d2_views().keys().cloned().collect();
    view_ids.sort();
    assert_eq!(view_ids.len(), 2);
    let cmds_json = serde_json::to_string(&res.commands).unwrap();
    assert!(
        cmds_json.contains(&view_ids[0]) && cmds_json.contains(&view_ids[1]),
        "highlight(g) 必须同时广播至两个视图 {:?}，实际: {cmds_json}",
        view_ids
    );

    // 2. 跨屏几何体直接传给 link(g, g) 必须报多视图歧义错误
    let ambig_src = r#"
sc = scene(title="Ambig Link")
v1 = sc.view(x=(-3, 3), y=(-3, 3))
v2 = sc.view(x=(-3, 3), y=(-3, 3))
g = circle(at=(0.0, 0.0), r=1.0)
v1.draw(g)
v2.draw(g)
md("歧义连线").say().at("连线", [link(g, g)])
"#;
    let mut sess2 = TutorLangSession::new();
    let res2 = sess2.eval_all(ambig_src);
    assert!(!res2.ok, "多视图几何体直接传 link 必须报错");
    assert!(
        res2.diagnostics
            .iter()
            .any(|d| d.message.contains("多视图歧义")),
        "应提示多视图歧义: {:?}",
        res2.diagnostics
    );
}

#[test]
fn state_ref_works_in_vary_and_along_and_style_is_immutable() {
    let src = r#"
sc = scene(title="StateRef & Style")
v = sc.view(x=(-4, 4), y=(-4, 4))
track = circle(at=(0.0, 0.0), r=2.0, stroke=Color.gray)
p1 = point(at=(2.0, 0.0), fill=Color.blue).on_drag(vary(__state_ref("ckt", "q"), min=-5.0, max=5.0))
p2 = p1.style(fill=Color.red, opacity=0.4).on_drag(along(track, __state_ref("b", "x"), __state_ref("b", "y")))
v.draw(track, p1, p2)
"#;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(src);
    assert!(res.ok, "StateRef & style 求值失败: {:?}", res.diagnostics);
    let prog = first_view(&sess);
    let tree = prog.eval_tree(&prog.initial_state).unwrap();

    let n1 = find_node(&tree.nodes, "p1").unwrap();
    let n2 = find_node(&tree.nodes, "p2").unwrap();
    // style 不可变：p1 仍保持 opacity=1.0，p2 为 0.4
    assert!((n1.opacity - 1.0).abs() < 1e-9);
    assert!((n2.opacity - 0.4).abs() < 1e-9);
    // p1 绑定了 StateRef "ckt.q"
    match &n1.drag {
        Some(DragSpec::Vary { params, .. }) => {
            assert_eq!(params.len(), 1);
            assert_eq!(params[0].key, "ckt.q");
        }
        other => panic!("p1 应绑定 StateRef ckt.q，实际: {other:?}"),
    }
    // p2 绑定了 along(track, b.x, b.y)
    match &n2.drag {
        Some(DragSpec::Vary {
            params, constraint, ..
        }) => {
            let keys: Vec<&str> = params.iter().map(|p| p.key.as_str()).collect();
            assert_eq!(keys, vec!["b.x", "b.y"]);
            assert!(
                constraint.is_some(),
                "along(circle_geom) 应提取 OnCircle 约束"
            );
        }
        other => panic!("p2 应绑定 OnCircle StateRef，实际: {other:?}"),
    }
}

#[test]
fn dimension_mismatch_d8_shadowing_and_legacy_syntax_are_rejected() {
    // 1. 2D 视图画 3D sphere 必须报错
    let err_3d_in_2d = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3))
v.draw(sphere(at=(0, 0, 0), r=1.0))
"#;
    let mut s1 = TutorLangSession::new();
    let r1 = s1.eval_all(err_3d_in_2d);
    assert!(!r1.ok, "2D 视图绘制 3D sphere 必须报错");

    // 2. 3D 视图画纯 2D plot 必须报错
    let err_2d_in_3d = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3), z=(-3, 3))
v.draw(plot(fn=lambda x: sin(x), x=(-3, 3)))
"#;
    let mut s2 = TutorLangSession::new();
    let r2 = s2.eval_all(err_2d_in_3d);
    assert!(!r2.ok, "3D 视图绘制 2D plot 必须报错");

    // 3. D8 遮蔽内置几何构造器必须报错
    let err_shadow = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3))
curve = [(0, 0), (1, 1)]
v.draw(polyline(pts=curve))
"#;
    let mut s3 = TutorLangSession::new();
    let r3 = s3.eval_all(err_shadow);
    assert!(!r3.ok, "遮蔽内置构造器 curve 必须报错");
    assert!(r3.diagnostics.iter().any(|d| d.message.contains("遮蔽")));

    // 4. 旧版 v.state(...) / sc.state(数值) 与 v.rect(...) 零过渡代码直接拒绝
    let err_v_state = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3))
a = v.state(1.0)
v.draw(point(at=(a, 0)))
"#;
    let mut s4 = TutorLangSession::new();
    let r4 = s4.eval_all(err_v_state);
    assert!(!r4.ok, "旧版 v.state 必须报错");

    let err_sc_scalar_state = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3))
a = sc.state(1.0)
v.draw(point(at=(a, 0)))
"#;
    let mut s4b = TutorLangSession::new();
    let r4b = s4b.eval_all(err_sc_scalar_state);
    assert!(!r4b.ok, "旧版 sc.state(1.0) 必须报错");
    assert!(
        r4b.diagnostics
            .iter()
            .any(|d| d.message.contains("sc.input")),
        "应提示改用 sc.input: {:?}",
        r4b.diagnostics
    );

    let err_v_rect = r#"
sc = scene()
v = sc.view(x=(-3, 3), y=(-3, 3))
v.rect(at=(0, 0), w=1, h=1)
"#;
    let mut s5 = TutorLangSession::new();
    let r5 = s5.eval_all(err_v_rect);
    assert!(!r5.ok, "旧版 v.rect 必须报错");
    assert!(r5.diagnostics.iter().any(|d| d.message.contains(".draw(")));
}
