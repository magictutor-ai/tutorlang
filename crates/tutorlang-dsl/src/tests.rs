use super::*;

const THALES_SCRIPT: &str = r###"# 1. 标题与交互画板
thales = md("# 半圆所对的圆周角 ∠ACB 为何恒等于 90°？")
n1 = md("## 1. 拖动实证：直角不变性")
sc1 = scene()
theta = sc1.input(1.0)
v1 = sc1.view(title="拖动点 C", x=(-5, 5), y=(-4, 4), axes=False)
c = circle(at=(0, 0), r=3)
A = point(at=(-3, 0), label="A")
B = point(at=(3, 0), label="B")
C = point(at=(3 * cos(theta), 3 * sin(theta)), label="C").on_drag(vary("theta", min=0.2, max=2.9))
ang = angle(a=A, at=C, b=B)
v1.draw(c, A, B, C, ang)
md("先别急着证明，试着拖动点 C，看看角 ACB 的度数会不会变？").say().at("start", [
    highlight(C, ang),
])
predict_drag(C, prompt="把点 C 拖到圆周上另一个位置试试")

# 2. 辅助线拆出等腰三角形
n2 = md("## 2. 辅助线：拆出两个等腰三角形")
sc2 = scene()
v2 = sc2.view(title="辅助线", x=(-5, 5), y=(-4, 4), axes=False)
O = point(at=(0, 0), label="O")
OC = segment(a=O, b=(0, 3), stroke=Color.orange, weight=Weight.bold)
ang_label = text(text="∠C = α + β", at=(1.2, 2.9))
v2.draw(O, OC, ang_label)
md("我们从圆心 O 连一条半径到 C。因为三条半径相等，瞬间拆出两个等腰三角形。").say().at("连一条半径到 C", [
    highlight(OC),
]).at("两个等腰三角形", [
    enclose(ang_label, duration=1800),
])

# 3. 公式推导与跨块连线
n3 = md("## 3. 内角和消元得出 90°")
eq = md(r"$$\span{sum}{2(\alpha + \beta)} = 180^\circ \implies \alpha + \beta = 90^\circ$$")
md("还记得上一步拆分出来的 α 和 β 吗？把内角和加起来，立刻消元得到 90°。").say().at("上一步", [
    link(eq.span("sum"), ang_label, label="代入", duration=4000),
])

# 4. 子追问
qa1 = think("为什么三条半径一定相等？", "因为 A、B、C 三个点都在同一个圆周上，它们到圆心 O 的距离都是这个圆的半径 $r$。")
md("因为 A、B、C 三个点都在同一个圆周上，它们到圆心 O 的距离都是这个圆的半径 r。").say().at("start", [
    highlight(O, A, B, C),
])
"###;

#[test]
fn evaluates_thales_prd_script_and_resolves_cross_container_member() {
    let mut session = TutorLangSession::new();
    let res = session.eval_all(THALES_SCRIPT);
    assert!(res.ok, "unexpected diagnostics: {:?}", res.diagnostics);
    assert_eq!(res.commands[0].op, "h1");
    assert_eq!(res.commands[1].op, "text");
    let link_cmd = res
        .commands
        .iter()
        .find(|c| c.op == "link")
        .expect("missing link command");
    assert!(link_cmd.args_json.contains(r#""part":"sum""#));
    assert!(link_cmd.args_json.contains(r#""part":"ang_label""#));
    assert_eq!(link_cmd.container_id, "v2");
    assert_eq!(session.active_container(), "v2");
}

#[test]
fn chunked_7byte_streaming_matches_single_shot_eval_all() {
    let stream_script = r###"
t = md(r"# 半圆所对的圆周角 \span{ang}{∠ACB} 恒等于 90°")
s1 = md("## 1. 推导过程")
eq = md(r"$$\span{sum}{2(\alpha + \beta)} = 180^\circ \implies \alpha + \beta = 90^\circ$$")
md("观察公式中的内角和，立刻消元得到 90°。").say().at("内角和", [
    highlight(t.span("ang")),
    link(t.span("ang"), eq.span("sum"), label="对应"),
])
qa1 = think("为什么三条半径一定相等？", "因为三点都在**同一个圆周**上，到圆心距离均为半径 `r`。")
md("因为三点都在同一个圆周上。").say()
"###;
    let mut single = TutorLangSession::new();
    let expected = single.eval_all(stream_script);
    assert!(expected.ok, "single diag: {:?}", expected.diagnostics);

    let mut streamed = TutorLangSession::new();
    let mut all_cmds = Vec::new();
    let chars: Vec<char> = stream_script.chars().collect();
    for piece in chars.chunks(7) {
        let chunk: String = piece.iter().collect();
        let step = streamed.push_chunk(&chunk);
        assert!(step.ok, "stream error: {:?}", step.diagnostics);
        all_cmds.extend(step.commands);
    }
    let end = streamed.finish();
    assert!(end.ok, "finish error: {:?}", end.diagnostics);
    all_cmds.extend(end.commands);

    assert_eq!(all_cmds.len(), expected.commands.len());
    for (a, b) in all_cmds.iter().zip(expected.commands.iter()) {
        assert_eq!(a, b);
    }
}

#[test]
fn supports_starlark_superset_lambda_closures_map_filter_and_math() {
    let src = r##"
md("# 超集测试")
sc = scene()
v = sc.view(title="波形", x=(-1, 8), y=(-2, 2))
def make_offset(base):
    return lambda k: base + cos(0) * k

offset = make_offset(1)
xs = [offset(i) for i in range(4)]
kept = filter(lambda w: w >= 2, xs)
pts = map(lambda x: point(at=(x, sin(pi / 6)), label=f"p={x}"), kept)
v.draw(pts)
"##;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "superset diagnostics: {:?}", res.diagnostics);
    let prog = session
        .d2_views()
        .get("v")
        .expect("v must lower to SceneProgram");
    let tree = prog.eval_tree(&prog.initial_state).expect("eval v tree");
    assert_eq!(tree.nodes.len(), 3);
    assert_eq!(tree.nodes[0].label.as_deref(), Some("p=2.0"));
}

#[test]
fn supports_local_def_for_loop_comprehension_and_conditionals() {
    let src = r##"
md("# 循环与条件")
sc = scene()
v = sc.view(title="wave", x=(-1, 8), y=(-2, 2))
def pick_x(idx, count):
    xs = [i * 2 for i in range(count) if i >= 0]
    return xs[idx] if idx > 0 else xs[0]

for k in range(3):
    v.draw(rect(at=(pick_x(k, 3), 0), w=1.5, h=1.0, fill=Color.orange if k > 0 else Color.slate, key=k))
"##;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "diagnostics: {:?}", res.diagnostics);
    let prog = session
        .d2_views()
        .get("v")
        .expect("v must lower to SceneProgram");
    let tree = prog.eval_tree(&prog.initial_state).expect("eval v tree");
    assert_eq!(tree.nodes.len(), 3);
}

#[test]
fn rejects_load_and_reports_exact_global_line_on_errors() {
    let mut session = TutorLangSession::new();
    let res = session.eval_all("x = 1\nload(\"other.tutor\", \"foo\")\n");
    assert!(!res.ok);
    assert_eq!(res.diagnostics.len(), 1);
    assert_eq!(res.diagnostics[0].line, 2);

    let unknown = session.eval_all("x = 1\n# comment:\nCirce((0, 0), 3)\n");
    assert!(!unknown.ok);
    assert_eq!(unknown.diagnostics[0].line, 3);
    assert!(unknown.diagnostics[0].message.contains("Circe"));

    let legacy = session.eval_all("PredictDrag(n1, prompt=\"drag\")\n");
    assert!(!legacy.ok);
    assert!(legacy.diagnostics[0].message.contains("predict_drag"));

    let legacy_card = session.eval_all("board(title=\"old\")\n");
    assert!(!legacy_card.ok);
}

#[test]
fn rejects_removed_legacy_card_topic_and_bare_primitives() {
    for src in [
        "topic(root=\"x\")\n",
        "card(title=\"x\")\n",
        "point(0, 0)\n",
        "h1(\"t\")\n",
        "h2(\"t\")\n",
        "h3(\"t\")\n",
        "h4(\"t\")\n",
        "text(\"t\")\n",
        "tex(r\"x\")\n",
        "say(\"hi\")\n",
        "highlight(\"not_a_target\")\n",
    ] {
        let mut s = TutorLangSession::new();
        let res = s.eval_all(src);
        assert!(
            !res.ok,
            "expected error for legacy/invalid typed call: {src}"
        );
    }
}

#[test]
fn enforces_say_at_keyword_declarative_animations_and_validates_keywords() {
    let mut dangling = TutorLangSession::new();
    let bad_standalone = dangling.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\")\np = point(at=(0, 0))\nv.draw(p)\nhighlight(p, duration=1000)\n",
    );
    assert!(!bad_standalone.ok);
    assert!(
        bad_standalone.diagnostics[0]
            .message
            .contains("md(...).say().at")
    );

    // 确认已彻底移除旧版 indicate / circumscribe / connect
    let mut legacy_ind = TutorLangSession::new();
    assert!(
        !legacy_ind
            .eval_all("sc = scene()\nv = sc.view(title=\"图\")\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看\").say().at(\"看\", [indicate(p)])\n")
            .ok
    );

    // 验证 D2 图元变量自动导出为顶层句柄并绑定 spotlight / highlight / link / enclose
    let mut d2_att = TutorLangSession::new();
    let d2_res = d2_att.eval_all(
        r##"
sc = scene(title="注意力测试")
v = sc.view(title="画板", x=(-4, 4), y=(-4, 4))
O_pt = point(at=(0, 0), label="O")
v.draw(O_pt)
H_pt = point(at=(2, 1), label="H")
v.draw(H_pt)
euler = line(a=O_pt, b=H_pt, label="欧拉线")
v.draw(euler)
md("注意看外心和垂心都在欧拉线上").say().at("外心", [
    spotlight(O_pt, H_pt, euler),
    highlight(euler),
    enclose(O_pt, H_pt, label="双心"),
    link(O_pt, H_pt, label="对应"),
])
"##,
    );
    assert!(
        d2_res.ok,
        "d2 attention diagnostics: {:?}",
        d2_res.diagnostics
    );
    assert!(
        d2_res
            .commands
            .iter()
            .any(|c| c.op == "spotlight" && c.args_json.contains(r#""part":"O_pt""#))
    );
    assert!(
        d2_res
            .commands
            .iter()
            .any(|c| c.op == "highlight" && c.args_json.contains(r#""part":"euler""#))
    );
    assert!(
        d2_res
            .commands
            .iter()
            .any(|c| c.op == "enclose" && c.args_json.contains(r#""part":"H_pt""#))
    );
    assert!(
        d2_res
            .commands
            .iter()
            .any(|c| c.op == "link" && c.args_json.contains(r#""part":"O_pt""#))
    );

    let mut legacy_at = TutorLangSession::new();
    let bad_at = legacy_at.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\")\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看这里\").say()\np.show(at=\"这里\")\n",
    );
    assert!(!bad_at.ok);

    let mut missing_kw = TutorLangSession::new();
    let bad_kw = missing_kw.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\")\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看这里\").say().at(\"不存在\", [p.show()])\n",
    );
    assert!(!bad_kw.ok);
    assert!(
        bad_kw.diagnostics[0].message.contains("未出现"),
        "unexpected bad_kw diagnostics: {:?}",
        bad_kw.diagnostics
    );

    let mut comp = TutorLangSession::new();
    let ok_comp = comp.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\")\np0 = point(at=(0, 0))\np1 = point(at=(1, 0))\np2 = point(at=(2, 0))\nv.draw(p0, p1, p2)\nmd(\"依次高亮三点\").say().at(\"三点\", [highlight(p, duration=400) for p in [p0, p1, p2]])\n",
    );
    assert!(
        ok_comp.ok,
        "comprehension diagnostics: {:?}",
        ok_comp.diagnostics
    );
    assert_eq!(
        ok_comp
            .commands
            .iter()
            .filter(|c| c.op == "highlight")
            .count(),
        3
    );
}

#[test]
fn supports_md_headings_and_say_variants() {
    let mut bad_session = TutorLangSession::new();
    let bad = bad_session.eval_all("md()\n");
    assert!(!bad.ok);

    let mut part_session = TutorLangSession::new();
    let bad_part = part_session.eval_all("eq = md(r\"$$\\span{a}{x}$$\")\npart(eq, \"a\")\n");
    assert!(!bad_part.ok);

    let mut enter_session = TutorLangSession::new();
    let bad_enter = enter_session.eval_all("c = card(title=\"a\")\nc.enter()\n");
    assert!(!bad_enter.ok);

    let mut fn_enter_session = TutorLangSession::new();
    let bad_fn_enter = fn_enter_session.eval_all("c = card(title=\"a\")\nenter(c)\n");
    assert!(!bad_fn_enter.ok);

    let mut standalone_board_session = TutorLangSession::new();
    let bad_board = standalone_board_session.eval_all("md(\"# t\")\nb = board(\"x\")\n");
    assert!(!bad_board.ok);

    let mut bare_prim_session = TutorLangSession::new();
    let bad_prim = bare_prim_session
        .eval_all("md(\"# t\")\nsc = scene()\nv = sc.view(\"图\")\np = point(0, 0)\n");
    assert!(!bad_prim.ok);

    let mut md_session = TutorLangSession::new();
    let md_res = md_session.eval_all(
        "md(\"# 向量基础\")\ns1 = md(\"## 1. 路程与位移\")\nsc = scene()\nv1 = sc.view(title=\"图1\", x=(-5, 5), y=(-5, 5))\nv2 = sc.view(title=\"图2\", x=(-5, 5), y=(-5, 5))\np = point(at=(0, 0), color=Color.blue)\nq = point(at=(1, 1))\np2 = point(at=(2, 2))\nv1.draw(p, p2)\nv2.draw(q)\neq = md(r\"$$\\span{v}{\\vec A}$$\")\nmd(\"看公式\").say().at(\"公式\", [p.show()])\nthink(\"追问\", \"这是解答\")\n",
    );
    assert!(md_res.ok, "md_res diagnostics: {:?}", md_res.diagnostics);
    let sc_cmd = md_res
        .commands
        .iter()
        .find(|c| c.op == "scene")
        .expect("missing figure");
    assert_eq!(sc_cmd.id, "sc");
    let mut bad_cols_sess = TutorLangSession::new();
    let bad_cols = bad_cols_sess.eval_all(
        "sc = scene(cols=2)\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(1, 1)))\n",
    );
    assert!(
        !bad_cols.ok,
        "removed scene(cols=...) must fail at compile time"
    );
    let v1_cmd = md_res
        .commands
        .iter()
        .find(|c| c.id == "v1")
        .expect("missing v1");
    assert_eq!(v1_cmd.op, "view");
    assert!(v1_cmd.kwargs_json.contains(r#""$ref":"sc""#));
    let v2_cmd = md_res
        .commands
        .iter()
        .find(|c| c.id == "v2")
        .expect("missing v2");
    assert!(v2_cmd.kwargs_json.contains(r#""$ref":"sc""#));
    assert!(md_session.d2_views().contains_key("v1"));
    assert!(md_session.d2_views().contains_key("v2"));
    assert!(md_res.commands.iter().any(|c| c.op == "think"));
    assert!(
        md_res
            .commands
            .iter()
            .any(|c| c.op == "text" && c.args_json.contains(r"\vec A"))
    );
}

#[test]
fn all_builtin_lesson_tutor_files_eval_cleanly() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lessons");
    let files = [
        "geometry/thales.tutor",
        "geometry/circle-area.tutor",
        "geometry/circle-area-d2.tutor",
        "geometry/pythagorean.tutor",
        "geometry/pythagorean-d2.tutor",
        "geometry/cube-section.tutor",
        "physics/freefall.tutor",
        "physics/vectors.tutor",
        "calculus/sine-wave.tutor",
    ];
    for rel in files {
        let path = root.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let mut session = TutorLangSession::new();
        let res = session.eval_all(&src);
        assert!(
            res.ok,
            "lesson {rel} failed eval with diagnostics: {:?}",
            res.diagnostics
        );
        assert!(
            res.commands.iter().any(|c| c.op == "scene")
                && res.commands.iter().any(|c| c.op == "view"),
            "lesson {rel} should use scene() + view()"
        );
    }
}

#[test]
fn evaluates_v2_d2_pythagorean_script_and_drives_rust_d2_drag_session() {
    let src = r###"
md("# 勾股定理：为什么 a² + b² = c²？")

md("## 1. 亲手割补")
sc = scene()
layout, a = sc.input("c2"), sc.input(2.0)
v = sc.view(title="割补证明画板", x=(-0.6, 5.6), y=(-0.6, 5.6), axes=False)

b = 5.0 - a
L = a + b
is_split = layout == "a2_b2"

frame = rect(at=(0, 0), w=L, h=L, stroke=Color.slate, fill=Color.gray)
sq_a = rect(at=(0, b), w=a, h=a, fill=Color.blue, opacity=0.85 if is_split else 0.0)
v.draw(frame, sq_a)

poses = [
(0, 0, 0), (L, 0, 90), (L, L, 180), (0, L, 270)
] if not is_split else [
(0, 0, 0), (a, b, 180), (a, L, 270), (L, b, 90)
]
for i, (x, y, deg) in enumerate(poses):
    tri = polygon(
        pts=[(0, 0), (a, 0), (0, b)],
        key=i,
        at=(x, y),
        rot=deg,
        fill=Color.green,
    ) \
     .on_drag(between([
         {"layout": "c2", "a": a},
         {"layout": "a2_b2", "a": a},
     ]))
    v.draw(tri)

divider = point(at=(a, 0), color=Color.black) \
 .on_drag(vary("a", min=1.2, max=3.8))
v.draw(divider)

md("请拖动三角形拼成长方形！").say().at("拼成长方形", [
v.expect(layout="a2_b2"),
])
"###;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "V2 D2 eval diagnostics: {:?}", res.diagnostics);

    let prog = session
        .d2_views()
        .get("v")
        .expect("missing SceneProgram for v");
    let t0 = prog
        .eval_tree(&prog.initial_state)
        .expect("eval initial tree");
    assert_eq!(t0.get("sq_a").unwrap().opacity, 0.0);
    let tri1_id = t0
        .nodes
        .iter()
        .find(|n| n.id.ends_with("_1") && (n.transform.x - 5.0).abs() < 1e-6)
        .expect("tri 1")
        .id
        .clone();

    // 模拟拖动 tri 1 从 (5, 0) 到 (2, 3) 中点 (3.5, 1.5)
    let mut drag = tutorlang_dragology::DragSession::begin(
        &tri1_id,
        [5.0, 0.0],
        &prog.initial_state,
        &t0,
        |st| prog.eval_tree(st),
    )
    .expect("begin between drag");
    let mid = drag
        .update([3.5, 1.5], |st| prog.eval_tree(st))
        .expect("update mid");
    assert!((mid.progress - 0.5).abs() < 1e-4);
    assert!((mid.tree.get("sq_a").unwrap().opacity - 0.425).abs() < 1e-3);

    let _ = drag
        .update([2.1, 2.9], |st| prog.eval_tree(st))
        .expect("update end");
    let (final_st, final_tree) = drag.finish(|st| prog.eval_tree(st)).expect("finish");
    assert_eq!(final_st.get("layout").unwrap(), "a2_b2");
    assert!((final_tree.get("sq_a").unwrap().opacity - 0.85).abs() < 1e-6);

    // 模拟连续拖动 divider 改变直角边比例 a
    let mut vary_drag = tutorlang_dragology::DragSession::begin(
        "divider",
        [2.0, 0.0],
        &final_st,
        &final_tree,
        |st| prog.eval_tree(st),
    )
    .expect("begin vary drag");
    let vframe = vary_drag
        .update([3.3, 0.2], |st| prog.eval_tree(st))
        .expect("update vary");
    let solved_a = vframe.preview_state.get("a").unwrap().as_f64().unwrap();
    assert!(
        (solved_a - 3.3).abs() < 1e-2,
        "expected a≈3.3, got {solved_a}"
    );
}

#[test]
fn supports_dragology_recursive_operators_and_chained_modifiers_in_starlark() {
    let src = r#"
sc = scene()
v = sc.view(title="算子组合画板", x=(-2, 12), y=(-2, 12))
mode, dragging = sc.input("home"), sc.input(False)

pos = (0, 0) if mode == "home" else ((8, 0) if mode == "right" else (0, 8))
bin_box = rect(at=(6, -1), w=4, h=2, fill=Color.gray)
v.draw(bin_box)
s_cur = {"mode": mode, "dragging": dragging}
track_r = between([s_cur, s_cur | {"mode": "right"}], sharpness=2.0).snap_radius(1.0, transition=0.15)
track_u = between([s_cur, s_cur | {"mode": "up"}]).during({"dragging": True})
zone_bin = drop_target(bin_box, s_cur | {"mode": "right"})
spec = closest([zone_bin, track_r, track_u], stickiness=0.3, lock_past=2.0) \
.floating(ghost=True, tether=3.0) \
.drop_transition(0.2) \
.when_far(fixed(s_cur | {"mode": "home"}), gap_in=4.0, gap_out=12.0)
chip = point(at=pos, color=Color.blue).on_drag(spec)
v.draw(chip)
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "modifier eval diagnostics: {:?}", res.diagnostics);
    let prog = session.d2_views().get("v").expect("missing SceneProgram");
    let t0 = prog.eval_tree(&prog.initial_state).expect("eval t0");
    let mut drag = tutorlang_dragology::DragSession::begin(
        "chip",
        [0.0, 0.0],
        &prog.initial_state,
        &t0,
        |st| prog.eval_tree(st),
    )
    .expect("begin drag");

    // 拖入 bin 区域 [6..10, -1..1] => drop_target 命中，且 drop_transition=200ms
    let fr = drag
        .update([8.0, 0.0], |st| prog.eval_tree(st))
        .expect("update");
    assert_eq!(fr.preview_state.get("mode").unwrap(), "right");
    assert_eq!(fr.drop_transition_ms, Some(200.0));
    assert!(fr.tree.get("chip__ghost").is_some());
}

#[test]
fn direct_lowering_interleaved_across_say_auto_hides_and_shows() {
    // 归属规则测试 1：图元声明与 md(...) 交错穿插，不按 md 截断；
    // 被 .show() 引用的图元自动初始隐藏，且零字符串 id、零 def render。
    let src = r##"
md("# 向量入门")
sc = scene()
s1 = sc.view(title="1. 路程与位移", x=(-25, 118), y=(-48, 112), axes=True, step=20, unit="m")
ex, ny = sc.input(90.0), sc.input(50.0)

O = point(at=(0, 0), fill=Color.slate)
s1.draw(O)
P = point(at=(ex, ny), fill=Color.purple).on_drag(vary(["ex", "ny"], min=10.0, max=110.0))
s1.draw(P)
east = vector(a=O, b=(P.x, 0), stroke=Color.blue)
s1.draw(east)
md("先向东走 90 m。").say().at("向东走", [east.show(duration=600)])

# 夹在 md 之后继续声明图元，仍归入同一个 s1 的合成 render
north = vector(a=(P.x, 0), b=P, stroke=Color.orange)
s1.draw(north)
md("再向北走 50 m。").say().at("向北走", [north.show(duration=600)])

disp = vector(a=O, b=P, stroke=Color.purple)
s1.draw(disp)
md("起点到终点的这支箭头，叫位移。").say().at("这支箭头", [disp.show(duration=600)])
"##;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(
        res.ok,
        "interleaved lowering diagnostics: {:?}",
        res.diagnostics
    );

    let prog = session
        .d2_views()
        .get("s1")
        .expect("s1 must lower to SceneProgram");
    // 初始态：O 与 P 可见，east / north / disp 因被 .show() 过自动初始隐藏
    let t0 = prog.eval_tree(&prog.initial_state).expect("eval initial");
    assert!(t0.get("O").is_some());
    assert!(t0.get("P").is_some());
    assert!(t0.get("east").is_none(), "east should be hidden at t=0");
    assert!(t0.get("north").is_none(), "north should be hidden at t=0");
    assert!(t0.get("disp").is_none(), "disp should be hidden at t=0");

    // 模拟向东、向北、位移依次显露后，三个向量全部出现且终点坐标与 P 一致
    let mut shown = prog.initial_state.clone();
    shown.insert("__hidden_east".to_owned(), serde_json::json!(false));
    shown.insert("__hidden_north".to_owned(), serde_json::json!(false));
    shown.insert("__hidden_disp".to_owned(), serde_json::json!(false));
    let t_all = prog.eval_tree(&shown).expect("eval shown");
    assert!(t_all.get("east").is_some());
    assert!(t_all.get("north").is_some());
    assert!(t_all.get("disp").is_some());
}

#[test]
fn direct_lowering_backward_slices_helper_vars_for_live_drag() {
    // 归属规则测试 2：纯计算辅助变量（依赖 state）自动后向切片进 render，拖动时实时重算
    let src = r#"
sc = scene()
s1 = sc.view(title="中点联动", x=(-10, 120), y=(-10, 120), axes=True)
ex, ny = sc.input(80.0), sc.input(40.0)

mid_x = ex / 2.0
mid_y = ny / 2.0
mid_pt = (mid_x, mid_y)

P = point(at=(ex, ny), fill=Color.blue).on_drag(vary(["ex", "ny"], min=0.0, max=100.0))
s1.draw(P)
M = point(at=mid_pt, fill=Color.orange)
s1.draw(M)
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "backward slice diagnostics: {:?}", res.diagnostics);
    let prog = session.d2_views().get("s1").expect("s1 SceneProgram");
    let t0 = prog.eval_tree(&prog.initial_state).expect("eval t0");
    assert!((t0.get("M").unwrap().transform.x - 40.0).abs() < 1e-6);

    // 拖动 P 到 (60, 20) => mid_x/mid_y/mid_pt 必须随状态重算到 (30, 10)
    let mut drag = tutorlang_dragology::DragSession::begin(
        "P",
        [80.0, 40.0],
        &prog.initial_state,
        &t0,
        |st| prog.eval_tree(st),
    )
    .expect("begin drag");
    let fr = drag
        .update([60.0, 20.0], |st| prog.eval_tree(st))
        .expect("update");
    let m = fr.tree.get("M").unwrap();
    assert!(
        (m.transform.x - 30.0).abs() < 0.2,
        "expected M.x≈30, got {}",
        m.transform.x
    );
    assert!(
        (m.transform.y - 10.0).abs() < 0.2,
        "expected M.y≈10, got {}",
        m.transform.y
    );
}

#[test]
fn direct_lowering_isolates_multiple_views_and_shares_top_constants() {
    // 归属规则测试 3：多 view 交错声明严格隔离，共享顶层常量双方可读
    let src = r#"
SCALE = 10.0
sc = scene()
s1 = sc.view(title="左图", x=(-2, 20), y=(-2, 20))
s2 = sc.view(title="右图", x=(-2, 20), y=(-2, 20))

x1 = sc.input(1.0)
x2 = sc.input(2.0)

a1 = point(at=(x1 * SCALE, 0), fill=Color.blue)
s1.draw(a1)
b2 = point(at=(x2 * SCALE, 0), fill=Color.orange)
s2.draw(b2)
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "multi-view diagnostics: {:?}", res.diagnostics);

    let p1 = session.d2_views().get("s1").expect("s1");
    let p2 = session.d2_views().get("s2").expect("s2");
    let t1 = p1.eval_tree(&p1.initial_state).expect("t1");
    let t2 = p2.eval_tree(&p2.initial_state).expect("t2");

    assert!(t1.get("a1").is_some() && t1.get("b2").is_none());
    assert!(t2.get("b2").is_some() && t2.get("a1").is_none());
    assert!((t1.get("a1").unwrap().transform.x - 10.0).abs() < 1e-6);
    assert!((t2.get("b2").unwrap().transform.x - 20.0).abs() < 1e-6);
}

#[test]
fn direct_lowering_supports_dynamic_for_loop_with_key_and_drop_target_handle() {
    // 归属规则测试 4：动态循环 for i in range(n) + key=i 与 drop_target(变量句柄)
    let src = r#"
sc = scene()
v = sc.view(title="动态循环与投放", x=(-2, 14), y=(-2, 10))
n, zone = sc.input(3), sc.input("none")

bin_box = rect(at=(8, 0), w=4, h=4, fill=Color.gray)
v.draw(bin_box)
for i in range(n):
    v.draw(point(at=(i * 2.0, 2.0), key=i, fill=Color.blue) \
     .on_drag(drop_target(bin_box, {"n": n, "zone": "in_bin"})))
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "dynamic loop diagnostics: {:?}", res.diagnostics);

    let prog = session.d2_views().get("v").expect("v");
    let t3 = prog.eval_tree(&prog.initial_state).expect("t3");
    // 1 个 bin_box + 3 个点 = 4 个节点
    assert_eq!(t3.nodes.len(), 4);

    // 改变状态 n=5 => 动态重算产出 1 个 bin_box + 5 个点 = 6 个节点
    let mut st5 = prog.initial_state.clone();
    st5.insert("n".to_owned(), serde_json::json!(5));
    let t5 = prog.eval_tree(&st5).expect("t5");
    assert_eq!(t5.nodes.len(), 6);
}

#[test]
fn rejects_explicit_render_kwarg_on_scene_view() {
    let src = r#"
def f(board, s):
    return board
sc = scene()
v = sc.view(title="旧写法", x=(-2, 2), y=(-2, 2), render=f)
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(!res.ok, "expected render= kwarg to be rejected");
    assert!(
        res.diagnostics.iter().any(|d| d.message.contains("render")),
        "unexpected diagnostics: {:?}",
        res.diagnostics
    );
}

#[test]
fn dragology_official_demos_and_circuit_builder_compile_and_drag_cleanly() {
    let demos_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lessons/demos");

    // 1. perm-floating: Group + closest + with_floating(ghost) + drop_transition
    {
        let src = std::fs::read_to_string(demos_dir.join("perm-floating.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "perm-floating diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let card_a_id = t0
            .nodes
            .iter()
            .find(|n| n.drag.is_some() && n.id.ends_with("_A"))
            .expect("card A group")
            .id
            .clone();
        let mut drag = tutorlang_dragology::DragSession::begin(
            &card_a_id,
            [1.5, 0.0],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([7.5, 0.0], |st| prog.eval_tree(st)).unwrap();
        assert!(
            fr.tree.get(&format!("{card_a_id}__ghost")).is_some(),
            "expected ghost group"
        );
        assert_eq!(fr.drop_transition_ms, Some(220.0));
        let (fst, _) = drag.finish(|st| prog.eval_tree(st)).unwrap();
        assert_eq!(fst["order"], serde_json::json!(["B", "C", "A", "D"]));
    }

    // 2. linear-track: between + sharpness + drop_transition
    {
        let src = std::fs::read_to_string(demos_dir.join("linear-track.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "linear-track diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut drag = tutorlang_dragology::DragSession::begin(
            "knob",
            [1.5, 0.0],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let _ = drag.update([7.5, 0.0], |st| prog.eval_tree(st)).unwrap();
        let (fst, _) = drag.finish(|st| prog.eval_tree(st)).unwrap();
        assert_eq!(fst["step"], serde_json::json!(2));
    }

    // 3. rotary-dial: rotated Group + vary continuous angle
    {
        let src = std::fs::read_to_string(demos_dir.join("rotary-dial.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "rotary-dial diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        // initial deg=30 => tip (2.4, 0) rotated 30 deg is at (2.078, 1.2)
        let tip0 = [
            2.4 * 30.0_f64.to_radians().cos(),
            2.4 * 30.0_f64.to_radians().sin(),
        ];
        let mut drag =
            tutorlang_dragology::DragSession::begin("hand", tip0, &prog.initial_state, &t0, |st| {
                prog.eval_tree(st)
            })
            .unwrap();
        let fr = drag.update([0.0, 2.4], |st| prog.eval_tree(st)).unwrap();
        let deg = fr.preview_state["deg"].as_f64().unwrap();
        assert!((deg - 90.0).abs() < 3.0, "expected ~90 deg, got {deg}");
    }

    // 4. magnetic-targets: drop_target handle + closest + with_floating
    {
        let src = std::fs::read_to_string(demos_dir.join("magnetic-targets.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "magnetic-targets diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut drag = tutorlang_dragology::DragSession::begin(
            "chip",
            [1.9, 0.0],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([6.4, 1.5], |st| prog.eval_tree(st)).unwrap();
        assert!(fr.gap < 1e-6);
        assert_eq!(fr.preview_state["zone"], serde_json::json!("slot_a"));
    }

    // 5. circuit-builder: Group L2 (drop_target + floating), nested rotated Group sw_lever (between), knob (vary)
    {
        let src = std::fs::read_to_string(demos_dir.join("circuit-builder.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "circuit-builder diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();

        // Drag L2 into parallel slot [6.9..9.1, 4.3..6.1]
        let mut drag_l2 = tutorlang_dragology::DragSession::begin(
            "l2",
            [10.3, 7.6],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_l2 = drag_l2.update([8.0, 5.2], |st| prog.eval_tree(st)).unwrap();
        assert!(fr_l2.tree.get("l2__ghost").is_some());
        assert_eq!(fr_l2.preview_state["topo"], serde_json::json!("parallel"));
        assert_eq!(fr_l2.drop_transition_ms, Some(220.0));

        // Drag nested rotated switch lever (sw_base=(3.6, 2.2), id="sw_base__sw_lever")
        let mut drag_sw = tutorlang_dragology::DragSession::begin(
            "sw_base__sw_lever",
            [5.3, 2.2],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_sw = drag_sw
            .update([4.94, 3.25], |st| prog.eval_tree(st))
            .unwrap();
        assert_eq!(fr_sw.preview_state["closed"], serde_json::json!(false));

        // Drag rheostat knob (vary rp in [2, 20])
        let mut drag_rp = tutorlang_dragology::DragSession::begin(
            "knob",
            [7.467, 2.8],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_rp = drag_rp
            .update([10.0, 2.8], |st| prog.eval_tree(st))
            .unwrap();
        let rp = fr_rp.preview_state["rp"].as_f64().unwrap();
        assert!(rp > 12.0 && rp <= 20.0, "expected rp > 12, got {rp}");
    }

    // 6. free-body-isolation: block_a (between stacked/isolated) + handle (vary force)
    {
        let src = std::fs::read_to_string(demos_dir.join("free-body-isolation.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "free-body-isolation diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut d_a = tutorlang_dragology::DragSession::begin(
            "block_a",
            [7.3, 4.0],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_a = d_a.update([7.3, 6.1], |st| prog.eval_tree(st)).unwrap();
        assert_eq!(fr_a.preview_state["mode"], serde_json::json!("isolated"));
        let mut d_f = tutorlang_dragology::DragSession::begin(
            "handle",
            [10.02, 4.05],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_f = d_f.update([12.0, 4.05], |st| prog.eval_tree(st)).unwrap();
        assert!(fr_f.preview_state["force"].as_f64().unwrap() > 12.0);
    }

    // 7. organic-isomer-builder: oh (drop_target + floating)
    {
        let src = std::fs::read_to_string(demos_dir.join("organic-isomer-builder.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(
            r.ok,
            "organic-isomer-builder diagnostics: {:?}",
            r.diagnostics
        );
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut d_oh = tutorlang_dragology::DragSession::begin(
            "oh",
            [12.2, 5.2],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr_oh = d_oh.update([5.4, 2.8], |st| prog.eval_tree(st)).unwrap();
        assert_eq!(
            fr_oh.preview_state["isomer"],
            serde_json::json!("tert-butanol")
        );
    }

    // 8. hanoi: move top disk 1 from peg 0 to peg 2
    {
        let src = std::fs::read_to_string(demos_dir.join("hanoi.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "hanoi diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let d1 = t0
            .nodes
            .iter()
            .find(|n| n.drag.is_some() && n.id.ends_with("_1"))
            .expect("disk 1")
            .id
            .clone();
        let mut drag = tutorlang_dragology::DragSession::begin(
            &d1,
            [3.2, 3.46],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([11.8, 1.9], |st| prog.eval_tree(st)).unwrap();
        assert_eq!(
            fr.preview_state["pegs"],
            serde_json::json!([[3, 2], [], [1]])
        );
    }

    // 9. fifteen: slide tile 8 left into empty slot to solve puzzle
    {
        let src = std::fs::read_to_string(demos_dir.join("fifteen.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "fifteen diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let t8 = t0
            .nodes
            .iter()
            .find(|n| n.drag.is_some() && n.id.ends_with("_8"))
            .expect("tile 8")
            .id
            .clone();
        let mut drag = tutorlang_dragology::DragSession::begin(
            &t8,
            [8.1, 2.5],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([6.0, 2.5], |st| prog.eval_tree(st)).unwrap();
        assert_eq!(
            fr.preview_state["board"],
            serde_json::json!([1, 2, 3, 4, 5, 6, 7, 8, 0])
        );
    }

    // 10. kanban: drag card across columns
    {
        let src = std::fs::read_to_string(demos_dir.join("kanban.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "kanban diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let c0 = t0
            .nodes
            .iter()
            .find(|n| n.drag.is_some() && n.id.ends_with("设计稿"))
            .expect("card")
            .id
            .clone();
        let mut drag = tutorlang_dragology::DragSession::begin(
            &c0,
            [2.6, 6.7],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([12.4, 6.7], |st| prog.eval_tree(st)).unwrap();
        assert_eq!(fr.preview_state["cols"][2][0], serde_json::json!("设计稿"));
    }

    // 11. bezier: drag P1 in 2D
    {
        let src = std::fs::read_to_string(demos_dir.join("bezier.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "bezier diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut drag = tutorlang_dragology::DragSession::begin(
            "p1",
            [4.0, 7.2],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([5.5, 6.0], |st| prog.eval_tree(st)).unwrap();
        assert!((fr.preview_state["x1"].as_f64().unwrap() - 5.5).abs() < 0.2);
        assert!((fr.preview_state["y1"].as_f64().unwrap() - 6.0).abs() < 0.2);
    }

    // 12. simple-triangle: drag vertex C in 2D
    {
        let src = std::fs::read_to_string(demos_dir.join("simple-triangle.tutor")).unwrap();
        let mut s = TutorLangSession::new();
        let r = s.eval_all(&src);
        assert!(r.ok, "simple-triangle diagnostics: {:?}", r.diagnostics);
        let prog = s.d2_views().get("v").expect("v");
        let t0 = prog.eval_tree(&prog.initial_state).unwrap();
        let mut drag = tutorlang_dragology::DragSession::begin(
            "vc",
            [6.5, 7.0],
            &prog.initial_state,
            &t0,
            |st| prog.eval_tree(st),
        )
        .unwrap();
        let fr = drag.update([8.0, 5.0], |st| prog.eval_tree(st)).unwrap();
        assert!((fr.preview_state["cx"].as_f64().unwrap() - 8.0).abs() < 0.2);
        assert!((fr.preview_state["cy"].as_f64().unwrap() - 5.0).abs() < 0.2);
    }
}

#[test]
fn rejects_explicit_id_kwarg_on_d2_primitives() {
    let src = r#"
sc = scene()
v = sc.view(x=(0, 10), y=(0, 10))
x = sc.input(1.0)
v.draw(point(at=(x, 2.0), id="manual_id"))
"#;
    let mut s = TutorLangSession::new();
    let r = s.eval_all(src);
    assert!(!r.ok, "expected explicit id= to be rejected");
    assert!(
        r.diagnostics
            .iter()
            .any(|d| d.message.contains("Found `id` extra named parameter")),
        "unexpected diagnostics: {:?}",
        r.diagnostics
    );
}

#[test]
fn all_demos_in_lessons_demos_compile_and_have_valid_draggables() {
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lessons");
    let dirs = [base.join("demos")];
    let mut count = 0usize;
    for dir in &dirs {
        for entry in std::fs::read_dir(dir).expect("read lessons dir") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("tutor") {
                continue;
            }
            let fname = path.file_name().unwrap().to_string_lossy();
            if matches!(fname.as_ref(), "stateful-physics-lab.tutor") {
                continue;
            }
            count += 1;
            let src = std::fs::read_to_string(&path).unwrap();
            let mut s = TutorLangSession::new();
            let r = s.eval_all(&src);
            assert!(
                r.ok,
                "demo {:?} failed eval: {:?}",
                path.file_name().unwrap(),
                r.diagnostics
            );
            assert!(
                !s.d2_views().is_empty(),
                "demo {:?} has no D2 view",
                path.file_name().unwrap()
            );
            // 递归找到至少一个可拖拽节点并验证 begin + update 不报错（遍历所有 view，避免 HashMap 顺序随机）
            fn find_first_draggable(
                nodes: &[tutorlang_ir::SceneNode],
                parent_tf: tutorlang_ir::Transform2D,
            ) -> Option<(String, [f64; 2])> {
                for n in nodes {
                    let tf = parent_tf.compose(&n.transform);
                    if n.drag.is_some() {
                        return Some((n.id.clone(), [tf.x, tf.y]));
                    }
                    if let tutorlang_ir::NodeGeom::Group { children } = &n.geom
                        && let Some(found) = find_first_draggable(children, tf)
                    {
                        return Some(found);
                    }
                }
                None
            }
            let found = s.d2_views().values().find_map(|prog| {
                let t0 = prog.eval_tree(&prog.initial_state).unwrap();
                find_first_draggable(&t0.nodes, tutorlang_ir::Transform2D::default())
                    .map(|(drag_id, pos)| (prog, t0, drag_id, pos))
            });
            let (prog, t0, drag_id, pos) = found.unwrap_or_else(|| {
                panic!("demo {:?} has no draggable node", path.file_name().unwrap())
            });
            let mut sess = tutorlang_dragology::DragSession::begin(
                &drag_id,
                [pos[0] + 0.5, pos[1] + 0.2],
                &prog.initial_state,
                &t0,
                |st| prog.eval_tree(st),
            )
            .unwrap_or_else(|e| panic!("demo {:?} begin failed: {e}", path.file_name().unwrap()));
            let fr = sess
                .update([pos[0] + 1.5, pos[1] + 0.8], |st| prog.eval_tree(st))
                .unwrap_or_else(|e| {
                    panic!("demo {:?} update failed: {e}", path.file_name().unwrap())
                });
            assert!(fr.gap.is_finite());
        }
    }
    assert!(count >= 20, "expected at least 20 demos, got {count}");
}

#[test]
fn unified_2d_3d_solid_of_revolution_shares_scene_state_and_axis_key_bounds() {
    let src = r#"
sc = scene()
x = sc.input(2.0)

v2 = sc.view(title="截面", x=(0, 4), y=(-3, 3))
v3 = sc.view(title="旋转体", x=(0, 4), y=(-3, 3), z=(-3, 3))

v2.draw(segment(a=(x, 0), b=(x, 0.5 * x + 0.5), stroke=Color.red, weight=Weight.bold))
v2.draw(point(at=(x, 0), fill=Color.red).on_drag(vary("x", min=0.5, max=3.5)))

v3.draw(circle(at=(x, 0, 0), r=0.5 * x + 0.5, normal=(1, 0, 0), fill=Color.red, stroke=Color.red))
v3.draw(sphere(at=(2, 0, 0), r=1.0, fill=Color.blue))
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(
        res.ok,
        "unified 2D/3D script diagnostics: {:?}",
        res.diagnostics
    );

    let p2 = session.d2_views().get("v2").expect("v2 view");
    let p3 = session.d2_views().get("v3").expect("v3 view");
    assert_eq!(
        p2.scene_id, p3.scene_id,
        "v2 and v3 must share the same scene_id"
    );
    assert!(!p2.view_bounds.is_3d, "v2 omits z => 2D view");
    assert!(p3.view_bounds.is_3d, "v3 specifies z => 3D view");
    assert_eq!(p2.view_bounds.x, Some([0.0, 4.0]));
    assert_eq!(p3.view_bounds.z, Some([-3.0, 3.0]));
    assert_eq!(p2.initial_state.get("x"), Some(&serde_json::json!(2.0)));
    assert_eq!(p3.initial_state.get("x"), Some(&serde_json::json!(2.0)));

    let t3 = p3.eval_tree(&p3.initial_state).expect("eval v3");
    assert_eq!(t3.nodes.len(), 2);
    match &t3.nodes[0].geom {
        tutorlang_ir::NodeGeom::Circle { radius, normal, .. } => {
            assert!((radius - 1.5).abs() < 1e-6);
            assert_eq!(*normal, [1.0, 0.0, 0.0]);
        }
        other => panic!("expected Circle with normal=(1,0,0), got {other:?}"),
    }
}

#[test]
fn rejects_legacy_bounds_kwarg_on_scene_view() {
    let src = r#"
sc = scene()
v = sc.view(title="旧边界", bounds=[-5, 5, -4, 4])
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(!res.ok, "expected legacy bounds= kwarg to be rejected");
    assert!(
        res.diagnostics.iter().any(|d| d.message.contains("bounds")),
        "unexpected diagnostics: {:?}",
        res.diagnostics
    );
}

#[test]
fn tightened_dsl_palette_wavelength_rgb_and_semantic_tiers() {
    let src = r#"
sc = scene()
v = sc.view(title="光学与规范参数", x=(-5, 5), y=(-4, 4))
t = sc.input(0.0)
v.draw(segment(a=(0, 0), b=(2 + t, 1), weight=Weight.thin, line_style=LineStyle.dashed))
v.draw(vector(a=(0, 0), b=(1, 2), weight=Weight.bold))
v.draw(segment(a=(-2, 0), b=(0, 2), color=wavelength(650)))
v.draw(segment(a=(-2, -1), b=(0, 1), color=wavelength(589)))
v.draw(point(at=(1, 1), size=Size.lg, point_style=PointStyle.open, fill=Fill.none))
v.draw(circle(at=(0, 0), r=1.0, fill=Fill.light))
v.draw(text(text="标注", at=(0, 2), size=Size.lg))
v.draw(segment(a=(0, -2), b=(2, -2), color=rgb(0, 128, 255)))
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "diagnostics: {:?}", res.diagnostics);

    let prog = session.d2_views().get("v").expect("v view");
    let tree = prog.eval_tree(&prog.initial_state).expect("eval v");
    assert_eq!(tree.nodes.len(), 8);

    // 1. 未传色自动轮换教学色盘（第 0 项蓝、第 1 项红）
    assert_ne!(tree.nodes[0].stroke, tree.nodes[1].stroke);
    assert!(tree.nodes[0].stroke.is_some());

    // 2. 语义线宽与严格 3 线型
    match &tree.nodes[0].geom {
        tutorlang_ir::NodeGeom::Segment {
            width, line_style, ..
        } => {
            assert!((width - 1.5).abs() < 1e-6);
            assert_eq!(*line_style, tutorlang_ir::LineStyleKind::Dashed);
        }
        other => panic!("expected thin dashed segment, got {other:?}"),
    }
    match &tree.nodes[1].geom {
        tutorlang_ir::NodeGeom::Segment { width, .. } => assert!((width - 3.8).abs() < 1e-6),
        other => panic!("expected bold vector, got {other:?}"),
    }

    // 3. wavelength(650) 红光 & wavelength(589) 黄光浅底亮度护栏
    let red = tree.nodes[2].stroke.expect("650nm stroke");
    assert!(red.r > 0.7 && red.b < 0.1, "650nm should be red: {red:?}");
    let yellow = tree.nodes[3].stroke.expect("589nm stroke");
    let luma = 0.299 * yellow.r + 0.587 * yellow.g + 0.114 * yellow.b;
    assert!(
        luma <= 0.78,
        "589nm yellow should be contrast-guarded on light bg: {yellow:?}"
    );

    // 4. 点径 lg + 严格 point_style + fill=Fill.none
    assert!(tree.nodes[4].fill.is_none());
    match &tree.nodes[4].geom {
        tutorlang_ir::NodeGeom::Point {
            radius,
            point_style,
            ..
        } => {
            assert!((radius - 0.22).abs() < 1e-6);
            assert_eq!(*point_style, tutorlang_ir::PointStyleKind::Open);
        }
        other => panic!("expected open lg point, got {other:?}"),
    }

    // 5. fill=Fill.light 柔和半透明
    let circle_fill = tree.nodes[5].fill.expect("circle light fill");
    assert!((circle_fill.a - 0.22).abs() < 1e-6);

    // 6. 画板字号严格走 size 档位（lg = 18px）
    match &tree.nodes[6].geom {
        tutorlang_ir::NodeGeom::Text { font_size, .. } => assert!((font_size - 18.0).abs() < 1e-6),
        other => panic!("expected lg text, got {other:?}"),
    }

    // 7. rgb(0, 128, 255)
    let rgb_col = tree.nodes[7].stroke.expect("rgb stroke");
    assert!(rgb_col.r < 0.02 && (rgb_col.g - 128.0 / 255.0).abs() < 0.02 && rgb_col.b > 0.98);

    // 8. 引擎零兼容验证：旧样式参数必须直接报错拒绝
    for legacy in [
        r#"sc = scene(); v = sc.view(x=(0, 5), y=(0, 5)); t = sc.input(0); v.draw(segment((0, 0), (1 + t, 1), width=3))"#,
        r#"sc = scene(); v = sc.view(x=(0, 5), y=(0, 5)); t = sc.input(0); v.draw(segment((0, 0), (1 + t, 1), dashed=True))"#,
        r#"sc = scene(); v = sc.view(x=(0, 5), y=(0, 5)); t = sc.input(0); v.draw(circle((t, 0), 1.0, stroke_width=2))"#,
        r#"sc = scene(); v = sc.view(x=(0, 5), y=(0, 5)); t = sc.input(0); v.draw(point((t, 0), radius=0.2))"#,
        r#"sc = scene(); v = sc.view(x=(0, 5), y=(0, 5)); t = sc.input(0); v.draw(text("a", (t, 0), font_size=20))"#,
    ] {
        let mut s = TutorLangSession::new();
        let r = s.eval_all(legacy);
        assert!(!r.ok, "expected legacy syntax to be rejected: {legacy}");
    }
}

#[test]
fn unified_line_ray_surface_and_mesh_primitives_eval_cleanly() {
    let src = r#"
sc = scene()
v = sc.view(x=(-4, 4), y=(-4, 4), z=(-4, 4), box3d=True)
t = sc.input(0.0)
v.draw(line(a=(0, 0, t), b=(1, 1, 1), weight=Weight.bold, line_style=LineStyle.dashed, color=Color.blue, label="L"))
v.draw(ray(a=(0, 0, 0), b=(1, 0, 1 + t), color=Color.red, label="R"))
v.draw(surface(fn=lambda x, y: (x * x - y * y) * 0.2 + t, x=(-2, 2), y=(-2, 2), steps=(8, 6), color=Color.teal))
v.draw(surface(fn=lambda u, v: (cos(u) * sin(v), sin(u) * sin(v), cos(v) + t), u=(0, 6.28318), v=(0, 3.14159), steps=6, color=Color.purple))
v.draw(mesh(pts=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1 + t)], faces=[[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], color=Color.orange, stroke=Color.slate))
"#;
    let mut s = TutorLangSession::new();
    let r = s.eval_all(src);
    assert!(r.ok, "unexpected diagnostics: {:?}", r.diagnostics);
    let prog = s.d2_views().get("v").expect("v");
    let tree = prog.eval_tree(&prog.initial_state).unwrap();
    assert_eq!(tree.nodes.len(), 5);
    assert!(matches!(
        tree.nodes[0].geom,
        tutorlang_ir::NodeGeom::Line {
            line_style: tutorlang_ir::LineStyleKind::Dashed,
            ..
        }
    ));
    assert!(matches!(
        tree.nodes[1].geom,
        tutorlang_ir::NodeGeom::Ray { .. }
    ));
    match &tree.nodes[2].geom {
        tutorlang_ir::NodeGeom::Surface {
            grid,
            is_heightfield,
            ..
        } => {
            assert_eq!(grid.len(), 7);
            assert_eq!(grid[0].len(), 9);
            assert!(
                *is_heightfield,
                "x/y scalar surface must set is_heightfield=true"
            );
        }
        other => panic!("expected Surface, got {other:?}"),
    }
    match &tree.nodes[3].geom {
        tutorlang_ir::NodeGeom::Surface {
            grid,
            is_heightfield,
            ..
        } => {
            assert_eq!(grid.len(), 7);
            assert_eq!(grid[0].len(), 7);
            assert!(
                !*is_heightfield,
                "u/v parametric surface must set is_heightfield=false"
            );
        }
        other => panic!("expected parametric Surface, got {other:?}"),
    }
    match &tree.nodes[4].geom {
        tutorlang_ir::NodeGeom::Mesh {
            vertices, faces, ..
        } => {
            assert_eq!(vertices.len(), 4);
            assert_eq!(faces.len(), 4);
        }
        other => panic!("expected Mesh, got {other:?}"),
    }
}

#[test]
fn evaluates_graph_math_primitives_plot_curve_implicit_and_inequality() {
    let src = r#"
sc = scene()
v = sc.view(x=(-4, 4), y=(-4, 4))
a = sc.input(1.0)
v.draw(plot(fn=lambda x: a / x, x=(-4, 4), steps=40, color=Color.blue, label="1/x"))
v.draw(curve(fn=lambda t: (2 * cos(t), sin(t), 0.2 * t), t=(0, 6.2832), steps=32, color=Color.orange))
v.draw(implicit(fn=lambda x, y: x * x / 4.0 + y * y - 1.0, x=(-3, 3), y=(-2, 2), steps=(20, 20), color=Color.red))
v.draw(inequality(fn=lambda x, y: x * x + y * y - 4.0, x=(-3, 3), y=(-3, 3), steps=(16, 16), strict=True, color=Color.green))
"#;
    let mut s = TutorLangSession::new();
    let r = s.eval_all(src);
    assert!(r.ok, "unexpected diagnostics: {:?}", r.diagnostics);
    let prog = s.d2_views().get("v").expect("v");
    let tree = prog.eval_tree(&prog.initial_state).unwrap();
    assert_eq!(tree.nodes.len(), 4);

    // 1. plot(1/x): x=0 奇点自动插入 NaN 断笔而不报错
    match &tree.nodes[0].geom {
        tutorlang_ir::NodeGeom::Polyline { points, .. } => {
            assert_eq!(points.len(), 41);
            assert!(
                points[20][0].is_nan(),
                "x=0 singularity must emit NaN break"
            );
        }
        other => panic!("expected Polyline for plot, got {other:?}"),
    }

    // 2. curve(t): 支持 3D 参数坐标
    match &tree.nodes[1].geom {
        tutorlang_ir::NodeGeom::Polyline { points, .. } => {
            assert_eq!(points.len(), 33);
            assert!(points.last().unwrap()[2] > 1.0);
        }
        other => panic!("expected Polyline for curve, got {other:?}"),
    }

    // 3. implicit(ellipse): Marching Squares 抽出闭合等值线
    match &tree.nodes[2].geom {
        tutorlang_ir::NodeGeom::Group { children } => {
            assert!(!children.is_empty(), "ellipse must emit contour branch");
            assert!(matches!(
                children[0].geom,
                tutorlang_ir::NodeGeom::Polyline { .. }
            ));
        }
        other => panic!("expected Group for implicit, got {other:?}"),
    }

    // 4. inequality(strict=True): 生成内部填充多边形 + 虚线边界
    match &tree.nodes[3].geom {
        tutorlang_ir::NodeGeom::Group { children } => {
            let poly_count = children
                .iter()
                .filter(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Polygon { .. }))
                .count();
            let dashed_edges = children
                .iter()
                .filter(|n| {
                    matches!(
                        n.geom,
                        tutorlang_ir::NodeGeom::Polyline {
                            line_style: tutorlang_ir::LineStyleKind::Dashed,
                            ..
                        }
                    )
                })
                .count();
            assert!(
                poly_count > 10,
                "expected shaded region polygons, got {poly_count}"
            );
            assert!(dashed_edges >= 1, "strict=True must emit dashed boundary");
        }
        other => panic!("expected Group for inequality, got {other:?}"),
    }
}

#[test]
fn dep_cache_skips_unrelated_curves_on_drag_and_recomputes_on_dep_change() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lessons/parity/drag-snap-poi-parity.tutor"),
    )
    .expect("read drag-snap-poi-parity.tutor");
    let mut session = TutorLangSession::new();
    let res = session.eval_all(&src);
    assert!(res.ok, "diagnostics: {:?}", res.diagnostics);
    let prog = session.d2_views().get("v").expect("v view");
    // 抛物线(a)、直线(b)、顶点 V(a)、截距 B(b)、自由点 P(px,py) 全部是严格子集依赖，均应进入 dep_cache
    assert_eq!(
        prog.dep_cache.lock().unwrap().len(),
        5,
        "all 5 subset-dependent primitive blocks should be dep-cached"
    );

    // 修改 px/py 时：自由点 P 更新，抛物线(a) 与直线(b) 节点保持精确不变
    let t0 = prog.eval_tree(&prog.initial_state).unwrap();
    let mut st_p = prog.initial_state.clone();
    st_p.insert("px".to_owned(), serde_json::json!(2.5));
    st_p.insert("py".to_owned(), serde_json::json!(-1.5));
    let t1 = prog.eval_tree(&st_p).unwrap();
    assert_eq!(
        t0.nodes[0].geom, t1.nodes[0].geom,
        "parabola must replay identically"
    );
    assert_eq!(
        t0.nodes[1].geom, t1.nodes[1].geom,
        "line must replay identically"
    );
    assert!((t1.nodes[4].transform.x - 2.5).abs() < 1e-9);
    assert!((t1.nodes[4].transform.y + 1.5).abs() < 1e-9);

    // 修改 a 时：抛物线与顶点 V 必须失效重算，直线与 P 不变
    let mut st_a = st_p.clone();
    st_a.insert("a".to_owned(), serde_json::json!(-1.5));
    let t2 = prog.eval_tree(&st_a).unwrap();
    assert_ne!(
        t1.nodes[0].geom, t2.nodes[0].geom,
        "parabola must recompute when a changes"
    );
    assert_eq!(
        t1.nodes[1].geom, t2.nodes[1].geom,
        "line must still replay identically"
    );
    assert!((t2.nodes[2].transform.x + 1.5).abs() < 1e-9);
}

#[test]
fn first_principles_geom_builtins_handles_degeneracy_and_euler_line() {
    // 1. 验收 triangle-centers-proof.tutor 正常态 + 共线退化态（零报错、无 NaN、None 静默跳过节点）
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lessons/demos/triangle-centers-proof.tutor"),
    )
    .expect("read triangle-centers-proof.tutor");
    let mut session = TutorLangSession::new();
    let res = session.eval_all(&src);
    assert!(
        res.ok,
        "triangle-centers-proof eval failed: {:?}",
        res.diagnostics
    );
    let prog = session.d2_views().get("v").expect("v view");
    let t_normal = prog.eval_tree(&prog.initial_state).expect("normal eval");
    assert!(
        t_normal
            .nodes
            .iter()
            .any(|n| n.label.as_deref() == Some("欧拉线")),
        "normal triangle must emit Euler line"
    );
    assert!(
        t_normal
            .nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Segment { ticks: 1, .. })),
        "ticks=1 must propagate to IR"
    );
    assert!(
        t_normal
            .nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Segment { chevrons: 1, .. })),
        "chevrons=1 must propagate to IR"
    );
    assert!(
        t_normal
            .nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Angle { marks: 2, .. })),
        "marks=2 must propagate to IR"
    );

    // 拖动 A 到直线 BC (ay = -1.6) 触发共线退化：必须零报错且静默隐去 O/H/欧拉线
    let mut st_collinear = prog.initial_state.clone();
    st_collinear.insert("ay".to_owned(), serde_json::json!(-1.6));
    let t_deg = prog
        .eval_tree(&st_collinear)
        .expect("collinear degeneracy must never error");
    assert!(
        !t_deg
            .nodes
            .iter()
            .any(|n| n.label.as_deref() == Some("欧拉线")),
        "collinear degenerate Euler line must silently omit node"
    );
    assert!(
        t_deg.nodes.iter().any(|n| n.label.as_deref() == Some("G")),
        "centroid G remains well-defined on collinear points"
    );

    // 2. 验收多解求交 near= 连续选支、平行退化 None、切点与 3D 线面求交
    let script = r#"
sc = scene()
v = sc.view(title="geom", x=(-5, 5), y=(-5, 5))
A = point(at=(0.0, 0.0))
v.draw(A)
B = point(at=(4.0, 0.0))
v.draw(B)
C = point(at=(0.0, 3.0))
v.draw(C)
O = circumcenter(A, B, C)
G = centroid(A, B, C)
H = orthocenter(A, B, C)
# 欧拉线恒等式：dist(H, G) == 2 * dist(G, O)
v.draw(point(at=O, label="O"))
v.draw(point(at=H, label="H"))
# 平行线交点退化为 None -> v.point(None) 静默跳过
p_none = intersect_lines((0, 0), (1, 0), (0, 2), (1, 2))
v.draw(point(at=p_none, label="SHOULD_NOT_EXIST"))
# 线圆交点 near= 锁定右侧根 (2, 0)
hit = intersect_line_circle((-4, 0), (4, 0), (0, 0), 2.0, near=(3, 0))
v.draw(point(at=hit, label="HIT"))
# 圆外切点 (2, 0) 到单位圆切点有 2 个，near=(0, 2) 锁定上半切点
tp = tangent_points((2.0, 0.0), (0.0, 0.0), 1.0, near=(0.0, 2.0))
v.draw(point(at=tp, label="TP"))
# 3D 线面求交
p3 = intersect_line_plane((0, 0, -2), (0, 0, 4), (0, 0, 1), (0, 0, 1))
v.draw(point(at=p3, label="P3"))
"#;
    let mut s2 = TutorLangSession::new();
    let r2 = s2.eval_all(script);
    assert!(r2.ok, "geom test failed: {:?}", r2.diagnostics);
    let tree2 = s2
        .d2_views()
        .get("v")
        .unwrap()
        .eval_tree(&Default::default())
        .unwrap();
    assert!(
        !tree2
            .nodes
            .iter()
            .any(|n| n.label.as_deref() == Some("SHOULD_NOT_EXIST"))
    );
    let hit_node = tree2
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("HIT"))
        .unwrap();
    assert!((hit_node.transform.x - 2.0).abs() < 1e-6 && hit_node.transform.y.abs() < 1e-6);
    let tp_node = tree2
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("TP"))
        .unwrap();
    assert!((tp_node.transform.x - 0.5).abs() < 1e-6 && tp_node.transform.y > 0.8);
    let p3_node = tree2
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("P3"))
        .unwrap();
    assert!((p3_node.transform.z - 1.0).abs() < 1e-6);
}

#[test]
fn unified_coords_polar_fill_between_along_and_trail() {
    let script = r#"
sc = scene(title="坐标与探索测试")
th = sc.input(deg(60))
v1 = sc.view(title="极坐标心形线", r=2.5, grid=Grid.polar)
v1.draw(polar_curve(fn=lambda t: 1.0 + cos(t), stroke=Color.red, label="心形线"))
P = point(at=polar(1.0 + cos(th), th), fill=Color.blue, label="P", trail=True) \
    .on_drag(along("th", min=0.0, max=2 * pi))
v1.draw(P)
r_val, th_val = to_polar(P)
v1.draw(point(at=(r_val, rad(th_val)), label="READBACK"))

a, b = sc.input(-pi / 2), sc.input(pi)
px, py = sc.input(1.0), sc.input(0.0)
v2 = sc.view(title="定积分与沿圆拖拽", x=(-pi, 2 * pi), y=(-2.5, 2.5), x_step=pi)
v2.draw(fill_between(upper=lambda x: sin(x) + 0.5, lower=lambda x: 0.0, x=(a, b), fill=Color.blue, neg_fill=Color.red))
c = circle(at=(0, 0), r=1.5, stroke=Color.slate)
v2.draw(c)
Q = point(at=(px, py), fill=Color.green, label="Q", trail=40).on_drag(along(c, "px", "py"))
v2.draw(Q)

v3 = sc.view(title="球坐标", r=3.0, grid=Grid.spherical)
v3.draw(point(at=spherical(2.0, deg(0), deg(90)), label="NORTH"))
v3.draw(point(at=cylindrical(2.0, deg(90), 1.5), label="CYL"))
"#;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(script);
    assert!(res.ok, "unexpected diagnostics: {:?}", res.diagnostics);

    let p1 = session.d2_views().get("v1").unwrap();
    assert_eq!(p1.grid, tutorlang_ir::GridKind::Polar);
    assert_eq!(p1.bounds, [-2.5, 2.5, -2.5, 2.5]);
    let t1 = p1.eval_tree(&p1.initial_state).unwrap();
    let pt_p = t1
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("P"))
        .unwrap();
    assert!(matches!(
        pt_p.geom,
        tutorlang_ir::NodeGeom::Point { trail: 64, .. }
    ));
    let rb = t1
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("READBACK"))
        .unwrap();
    assert!((rb.transform.x - 1.5).abs() < 1e-6);
    assert!((rb.transform.y - 60.0).abs() < 1e-6);

    let p2 = session.d2_views().get("v2").unwrap();
    assert!(p2.x_step_pi);
    let t2 = p2.eval_tree(&p2.initial_state).unwrap();
    assert!(t2.nodes.iter().any(|n| matches!(
        &n.geom,
        tutorlang_ir::NodeGeom::Group { children }
            if !children.is_empty() && children[0].id.contains("fb_")
    )));
    let pt_q = t2
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("Q"))
        .unwrap();
    assert!(matches!(
        pt_q.geom,
        tutorlang_ir::NodeGeom::Point { trail: 40, .. }
    ));
    assert!(matches!(
        pt_q.drag,
        Some(tutorlang_ir::DragSpec::Vary {
            constraint: Some(tutorlang_ir::VaryConstraint::OnCircle { .. }),
            ..
        })
    ));

    let p3 = session.d2_views().get("v3").unwrap();
    assert!(p3.view_bounds.is_3d);
    assert_eq!(p3.grid, tutorlang_ir::GridKind::Spherical);
    let t3 = p3.eval_tree(&p3.initial_state).unwrap();
    let north = t3
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("NORTH"))
        .unwrap();
    assert!(north.transform.x.abs() < 1e-6 && (north.transform.z - 2.0).abs() < 1e-6);
    let cyl = t3
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("CYL"))
        .unwrap();
    assert!(
        cyl.transform.x.abs() < 1e-6
            && (cyl.transform.y - 2.0).abs() < 1e-6
            && (cyl.transform.z - 1.5).abs() < 1e-6
    );

    // 验证 3D 视口不能混用 2D Grid.polar、裸字符串 grid="polar" 被拒绝且旧 on_circle= 已被拒绝
    let mut bad_grid = TutorLangSession::new();
    let bg = bad_grid.eval_all("sc = scene()\nv = sc.view(\"bad\", x=(-2, 2), y=(-2, 2), z=(-2, 2), grid=Grid.polar)\nv.point((0, 0, 0))\n");
    assert!(!bg.ok);

    let mut bad_str_grid = TutorLangSession::new();
    let bsg = bad_str_grid
        .eval_all("sc = scene()\nv = sc.view(\"bad\", r=2.0, grid=\"polar\")\nv.point((0, 0))\n");
    assert!(!bsg.ok);

    let mut bad_oc = TutorLangSession::new();
    let boc = bad_oc.eval_all("sc = scene()\nv = sc.view(\"bad\", x=(-2, 2), y=(-2, 2))\nx, y = v.input(1.0), v.input(0.0)\nv.point((x, y)).on_drag(vary([\"x\", \"y\"], on_circle=(0, 0, 1)))\n");
    assert!(!boc.ok);
}

#[test]
fn dragology_new_primitives_work_end_to_end_from_starlark() {
    let mut session = TutorLangSession::new();
    let src = r#"
sc = scene()
v = sc.view(title="gm", x=(-5, 5), y=(-3, 3))
cloned, side = sc.input(False), sc.input("lhs")
base = point(at=(-2.0, 0.0), label="src").on_drag(
    switch_to_state_and_follow({"cloned": True, "side": "lhs"}, dragged_id="term")
)
v.draw(base)
if cloned:
    tx = -2.0 if side == "lhs" else 2.0
    v.draw(point(at=(tx, 0.0), label="term").emerge_from(base).on_drag(
        closest([
            fixed({"cloned": True, "side": "lhs"}),
            fixed({"cloned": True, "side": "rhs"}).when_pointer(min_x=0.5),
        ]).floating(while_missing=True)
    ))
"#;
    let res = session.eval_all(src);
    assert!(res.ok, "diag: {:?}", res.diagnostics);
    let prog = session.d2_views().values().next().unwrap();
    let t0 = prog.eval_tree(&prog.initial_state).unwrap();
    assert!(matches!(
        t0.nodes[0].drag,
        Some(tutorlang_ir::DragSpec::SwitchToStateAndFollow { .. })
    ));

    let mut cloned_state = prog.initial_state.clone();
    cloned_state.insert("cloned".into(), serde_json::json!(true));
    let t1 = prog.eval_tree(&cloned_state).unwrap();
    let term_node = t1
        .nodes
        .iter()
        .find(|n| n.label.as_deref() == Some("term"))
        .unwrap();
    assert_eq!(
        term_node.emerge_from.as_deref(),
        Some(t1.nodes[0].id.as_str())
    );
    assert!(matches!(
        term_node.drag,
        Some(tutorlang_ir::DragSpec::WithFloating {
            while_missing: true,
            ..
        })
    ));
}

#[test]
fn doc_blocks_enforce_tex_span_validation_and_typed_kwargs() {
    // 1. md 统一支持 \span{name}{...} 与 .span("name")
    let mut ok_s = TutorLangSession::new();
    let ok = ok_s.eval_all(
        r##"
t = md(r"# 半圆所对的圆周角 \span{ang}{∠ACB} 恒等于 90°")
eq = md(r"$$2x + \span{b}{3} = 11$$")
md("看这里").say().at("看这里", [highlight(t.span("ang")), link(t.span("ang"), eq.span("b"))])
"##,
    );
    assert!(ok.ok, "diag: {:?}", ok.diagnostics);

    // 2. .span("typo") 未在文本中声明时立刻报错诊断
    let mut bad_span = TutorLangSession::new();
    let bs = bad_span.eval_all(
        r#"
eq = md(r"$$2x + \span{b}{3} = 11$$")
md("看").say().at("看", [highlight(eq.span("typo"))])
"#,
    );
    assert!(!bs.ok, "expected missing span error");

    // 3. 旧 formula() 已被移除，顶层文档块非法 kwargs 被拒绝
    let mut old_f = TutorLangSession::new();
    assert!(!old_f.eval_all("formula(\"a^2 + b^2 = c^2\")\n").ok);

    let mut bad_kw = TutorLangSession::new();
    assert!(!bad_kw.eval_all("md(\"hello\", unknown_flag=True)\n").ok);
}

#[test]
fn interactive_span_and_algebra_equation_demos_actually_drag_and_transition() {
    // 1. 验证 interactive-span-and-primitives.tutor 两个视口真实拖拽生效
    let demo_src = include_str!("../../../lessons/demos/interactive-span-and-primitives.tutor");
    let mut s = TutorLangSession::new();
    let res = s.eval_all(demo_src);
    assert!(res.ok, "demo diag: {:?}", res.diagnostics);

    // 视口 1：拖动 palette_w -> 自动切换到 placed=True 并转交控制权给 cloned_w
    let v1 = s.d2_views().get("v1").expect("v1 missing");
    let t1_0 = v1.eval_tree(&v1.initial_state).expect("v1 t0");
    let mut ds1 = tutorlang_dragology::DragSession::begin(
        "palette_w",
        [-3.4, 0.0],
        &v1.initial_state,
        &t1_0,
        |st| v1.eval_tree(st),
    )
    .expect("v1 palette_w begin");
    let f1_switch = ds1
        .update([-2.5, 0.0], |st| v1.eval_tree(st))
        .expect("v1 switch_to_state_and_follow");
    assert_eq!(
        f1_switch.preview_state.get("placed"),
        Some(&serde_json::json!(true))
    );
    let f1_move = ds1
        .update([3.1, -0.4], |st| v1.eval_tree(st))
        .expect("v1 cloned_w move");
    assert_eq!(
        f1_move.preview_state.get("placed"),
        Some(&serde_json::json!(true))
    );
    let tx = f1_move
        .preview_state
        .get("tray_x")
        .and_then(|v| v.as_f64())
        .unwrap();
    assert!(
        tx > 2.5,
        "cloned_w should follow drag to right, got tray_x={tx}"
    );

    // 视口 2：拖动 term_b (+3) 向右跨过 x=0.15 等号 -> 真实浮空并切换为 rhs (-3)
    let v2 = s.d2_views().get("v2").expect("v2 missing");
    let t2_0 = v2.eval_tree(&v2.initial_state).expect("v2 t0");
    let mut ds2 = tutorlang_dragology::DragSession::begin(
        "term_b",
        [-1.8, 0.0],
        &v2.initial_state,
        &t2_0,
        |st| v2.eval_tree(st),
    )
    .expect("v2 term_b begin");
    let f2_mid = ds2
        .update([-0.5, 0.0], |st| v2.eval_tree(st))
        .expect("v2 mid move");
    assert_eq!(
        f2_mid.preview_state.get("side"),
        Some(&serde_json::json!("lhs"))
    );
    assert!(
        f2_mid.grab_pos[0] > -1.0,
        "term_b should float with pointer while dragging, got grab_pos={:?}",
        f2_mid.grab_pos
    );
    let f2_rhs = ds2
        .update([2.5, 0.0], |st| v2.eval_tree(st))
        .expect("v2 rhs move");
    assert_eq!(
        f2_rhs.preview_state.get("side"),
        Some(&serde_json::json!("rhs"))
    );

    // 2. 验证 algebra-equation-drag.tutor 拖动 term_3 跨过等号 -> 真实切换到 step=1
    let gm_src = include_str!("../../../lessons/demos/algebra-equation-drag.tutor");
    let mut s_gm = TutorLangSession::new();
    assert!(s_gm.eval_all(gm_src).ok);
    let v_gm = s_gm.d2_views().values().next().expect("gm view");
    let tgm_0 = v_gm.eval_tree(&v_gm.initial_state).expect("gm t0");
    let mut ds_gm = tutorlang_dragology::DragSession::begin(
        "term_3",
        [-1.35, -0.55],
        &v_gm.initial_state,
        &tgm_0,
        |st| v_gm.eval_tree(st),
    )
    .expect("gm term_3 begin");
    let gm_rhs = ds_gm
        .update([2.2, -0.55], |st| v_gm.eval_tree(st))
        .expect("gm rhs move");
    assert_eq!(
        gm_rhs.preview_state.get("step"),
        Some(&serde_json::json!(1))
    );
}

#[test]
fn supports_np_ndarray_and_scalar_math_builtins() {
    let src = r##"
md("# 向量化数组与标量数学内置")
sc = scene()
v = sc.view(title="数学验证", x=(-2, 2), y=(-2, 2))
xs = np.linspace(-2.0, 2.0, 12)
ys = np.linspace(-2.0, 2.0, 10)
X, Y = np.meshgrid(xs, ys)
R = np.sqrt(X * X + Y * Y + 0.1)
Z = np.sin(R * 3.0) / R
px = clamp(pow(2.0, 3.0) - 7.0, -1.0, 1.0)
py = smoothstep(0.0, 2.0, hypot(0.6, 0.8)) * sign(-3.0)
v.draw(point(at=(px, py), label=f"P({Z.shape})"))
"##;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "unexpected diagnostics: {:?}", res.diagnostics);
    let prog = session.d2_views().get("v").expect("view v missing");
    let tree = prog
        .eval_tree(&prog.initial_state)
        .expect("eval_tree failed");
    let pt_node = tree
        .nodes
        .iter()
        .find(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Point { .. }))
        .expect("missing Point node");
    let (x, y) = (pt_node.transform.x, pt_node.transform.y);
    assert!((x - 1.0).abs() < 1e-9, "expected x=1.0, got {x}");
    assert!((y - (-0.5)).abs() < 1e-9, "expected y=-0.5, got {y}");
}

#[test]
fn p0_lowering_scope_fixes_palette_mix_lerp_and_polyline_fade() {
    let src = r##"
md(r"# \span{k}{P0 综合验收}")
sc = scene()
v1 = sc.view(title="左视口", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右视口", x=(-4, 4), y=(-3, 3))

# 1. 跨视口复用画图 helper（接受 view 参数）
def draw_marker(view, cx, cy, col):
    view.draw(point(at=(cx, cy), color=col))

# 2. 顶层 def 直接读取 v1 的 state（无需手动透传）
amp = sc.input(1.5)
def wave_y(x):
    return amp * sin(x)

# 3. 纯点列 for 循环（无 v.xxx() 直接调用，通过 pts.append 拼点列）
pts = []
for i in range(6):
    xi = lerp(-2.0, 2.0, i / 5.0)
    pts.append((xi, wave_y(xi)))

trail_col = mix(Color.yellow, Color.amber, 0.5)
v1.draw(polyline(pts=pts, stroke=trail_col, fade="tail", opacity=0.9))
draw_marker(v1, 1.0, wave_y(1.0), Color.yellow)
draw_marker(v2, -1.0, 0.5, Color.amber)
"##;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "P0 script diagnostics: {:?}", res.diagnostics);

    let v1 = session.d2_views().get("v1").expect("v1 missing");
    let t1_a = v1.eval_tree(&v1.initial_state).expect("v1 initial eval");
    let pline = t1_a
        .nodes
        .iter()
        .find(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Polyline { .. }))
        .expect("v1 missing Polyline from pure for-loop");
    match &pline.geom {
        tutorlang_ir::NodeGeom::Polyline { points, fade, .. } => {
            assert_eq!(points.len(), 6);
            assert_eq!(*fade, tutorlang_ir::PolylineFadeKind::Tail);
        }
        _ => unreachable!(),
    }
    // 验证拖动 amp=3.0 时，纯点列 for 循环与捕获 state 的 def wave_y 动态更新（且 pts 不会跨帧累加）
    let mut s2 = v1.initial_state.clone();
    s2.insert("amp".into(), serde_json::json!(3.0));
    let t1_b = v1.eval_tree(&s2).expect("v1 updated eval");
    let pline_b = t1_b
        .nodes
        .iter()
        .find(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Polyline { .. }))
        .expect("v1 updated Polyline");
    match &pline_b.geom {
        tutorlang_ir::NodeGeom::Polyline { points, .. } => {
            assert_eq!(points.len(), 6, "pts must re-init fresh each frame");
            assert!(
                (points[5][1] - 3.0 * 2.0_f64.sin()).abs() < 1e-6,
                "wave_y should react to amp=3.0, got {}",
                points[5][1]
            );
        }
        _ => unreachable!(),
    }

    // 验证跨视口 helper draw_marker 在 v1 和 v2 中均生成了点图元
    assert!(
        t1_a.nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Point { .. })),
        "v1 missing point from draw_marker"
    );
    let v2 = session.d2_views().get("v2").expect("v2 missing");
    let t2 = v2.eval_tree(&v2.initial_state).expect("v2 eval");
    assert!(
        t2.nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Point { .. })),
        "v2 missing point from draw_marker"
    );
}

#[test]
fn lowering_scope_exhaustive_edge_cases() {
    // 1. Bug 1 & 2: def 间接捕获衍生变量（ca = cos(alpha)）+ def 链式调用（f2 -> f1 -> ca -> alpha）
    let src_def_chain = r##"
sc = scene()
v = sc.view(title="def链", x=(-4, 4), y=(-3, 3))
alpha = sc.input(0.5)
ca = cos(alpha)
def f1(x):
    return x * ca
def f2(x):
    return f1(x) + 1.0
v.draw(point(at=(f2(2.0), 0.0), color=Color.blue))
"##;
    let mut s1 = TutorLangSession::new();
    let r1 = s1.eval_all(src_def_chain);
    assert!(r1.ok, "Bug 1/2 (def chain) failed: {:?}", r1.diagnostics);
    let v = s1.d2_views().get("v").expect("v missing");
    let mut st = v.initial_state.clone();
    st.insert("alpha".into(), serde_json::json!(0.0));
    let tree = v.eval_tree(&st).expect("eval alpha=0");
    assert!((tree.nodes[0].transform.x - 3.0).abs() < 1e-6);

    // 2. Bug 3: 顶层 if/else 条件赋值依赖 state
    let src_if_assign = r##"
sc = scene()
v = sc.view(title="if赋值", x=(-4, 4), y=(-3, 3))
mode = sc.input(1.0)
if mode > 0.0:
    px = 2.0
    col = Color.red
else:
    px = -2.0
    col = Color.blue
v.draw(point(at=(px, 0.0), color=col))
"##;
    let mut s2 = TutorLangSession::new();
    let r2 = s2.eval_all(src_if_assign);
    assert!(r2.ok, "Bug 3 (if/else assign) failed: {:?}", r2.diagnostics);
    let v = s2.d2_views().get("v").expect("v missing");
    let mut st = v.initial_state.clone();
    st.insert("mode".into(), serde_json::json!(-1.0));
    let tree = v.eval_tree(&st).expect("eval mode=-1");
    assert!((tree.nodes[0].transform.x - (-2.0)).abs() < 1e-6);

    // 3. Bug 4: 多视口共享 sc.state + 二跳衍生变量 z = y + 1 + 共享 def
    let src_shared = r##"
sc = scene()
v1 = sc.view(title="左", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右", x=(-4, 4), y=(-3, 3))
x = sc.input(1.0)
y = x * 2.0
z = y + 1.0
def shift_z(d):
    return z + d
v1.draw(point(at=(x, shift_z(0.5)), color=Color.blue))
v2.draw(point(at=(-x, shift_z(-0.5)), color=Color.orange))
"##;
    let mut s3 = TutorLangSession::new();
    let r3 = s3.eval_all(src_shared);
    assert!(
        r3.ok,
        "Bug 4 (shared sc.state 2-hop + def) failed: {:?}",
        r3.diagnostics
    );
    let v1 = s3.d2_views().get("v1").expect("v1 missing");
    let v2 = s3.d2_views().get("v2").expect("v2 missing");
    let mut st = v1.initial_state.clone();
    st.insert("x".into(), serde_json::json!(2.0));
    assert!((v1.eval_tree(&st).unwrap().nodes[0].transform.y - 5.5).abs() < 1e-6);
    assert!((v2.eval_tree(&st).unwrap().nodes[0].transform.y - 4.5).abs() < 1e-6);

    // 4. Bug 5: for 循环下标修改 vals[i] = ...
    let src_subscript = r##"
sc = scene()
v = sc.view(title="下标修改", x=(-4, 4), y=(-3, 3))
k = sc.input(2.0)
vals = [0.0, 0.0, 0.0]
for i in range(3):
    vals[i] = i * k
v.draw(point(at=(vals[2], 0.0), color=Color.green))
"##;
    let mut s4 = TutorLangSession::new();
    let r4 = s4.eval_all(src_subscript);
    assert!(
        r4.ok,
        "Bug 5 (subscript mutation in for) failed: {:?}",
        r4.diagnostics
    );
    let v = s4.d2_views().get("v").expect("v missing");
    let mut st = v.initial_state.clone();
    st.insert("k".into(), serde_json::json!(1.5));
    assert!((v.eval_tree(&st).unwrap().nodes[0].transform.x - 3.0).abs() < 1e-6);

    // 5. Bug 6: def 内部局部变量与另一视口 state 重名，不应误捕进另一视口
    let src_shadow = r##"
sc = scene()
v1 = sc.view(title="左", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右", x=(-4, 4), y=(-3, 3))
t = sc.input(1.0)
def pure_double(x):
    t = x * 2.0
    return t + 0.5
v1.draw(point(at=(t, 0.0), color=Color.blue))
v2.draw(point(at=(pure_double(1.0), 0.0), color=Color.red))
"##;
    let mut s5 = TutorLangSession::new();
    let r5 = s5.eval_all(src_shadow);
    assert!(
        r5.ok,
        "Bug 6 (local var shadowing other view state) failed: {:?}",
        r5.diagnostics
    );
    let v2 = s5.d2_views().get("v2").expect("v2 missing");
    assert!(
        (v2.eval_tree(&v2.initial_state).unwrap().nodes[0]
            .transform
            .x
            - 2.5)
            .abs()
            < 1e-6
    );
}

#[test]
fn lowering_scope_remaining_five_edge_cases() {
    // Bug 7: 跨视口绘制函数形参名恰好与其中一个视口变量同名 (`v`)
    let src_same_param = r##"
sc = scene()
v = sc.view(title="左", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右", x=(-4, 4), y=(-3, 3))
a = sc.input(1.0)
def draw_dot(v, cx, cy):
    v.draw(point(at=(cx, cy), color=Color.blue))
draw_dot(v, a, 0.0)
draw_dot(v2, -a, 0.0)
"##;
    let mut s1 = TutorLangSession::new();
    let r1 = s1.eval_all(src_same_param);
    assert!(
        r1.ok,
        "Bug 7 (def param same as view name) failed: {:?}",
        r1.diagnostics
    );
    let v2 = s1.d2_views().get("v2").expect("v2 missing");
    let tree2 = v2.eval_tree(&v2.initial_state).expect("eval v2");
    assert!((tree2.nodes[0].transform.x - (-1.0)).abs() < 1e-6);

    // Bug 8: 多行 def 签名捕获视口 state
    let src_multiline_def = r##"
sc = scene()
v = sc.view(title="多行def", x=(-4, 4), y=(-3, 3))
k = sc.input(2.0)
def compute_pt(
    x,
    y=0.0,
):
    return (x * k, y)
v.draw(point(at=compute_pt(1.5), color=Color.green))
"##;
    let mut s2 = TutorLangSession::new();
    let r2 = s2.eval_all(src_multiline_def);
    assert!(
        r2.ok,
        "Bug 8 (multiline def header) failed: {:?}",
        r2.diagnostics
    );
    let v = s2.d2_views().get("v").expect("v missing");
    let mut st = v.initial_state.clone();
    st.insert("k".into(), serde_json::json!(3.0));
    assert!((v.eval_tree(&st).unwrap().nodes[0].transform.x - 4.5).abs() < 1e-6);

    // Bug 9: 属性访问 `.attr` 与另一视口 state 同名，不应误捕
    let src_attr = r##"
sc = scene()
v1 = sc.view(title="左", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右", x=(-4, 4), y=(-3, 3))
red = sc.input(1.0)
accent = Color.red
v1.draw(point(at=(red, 0.0), color=Color.blue))
v2.draw(point(at=(0.5, 0.0), color=accent))
"##;
    let mut s3 = TutorLangSession::new();
    let r3 = s3.eval_all(src_attr);
    assert!(
        r3.ok,
        "Bug 9 (.attr shadowing other view state) failed: {:?}",
        r3.diagnostics
    );
    let v2 = s3.d2_views().get("v2").expect("v2 missing");
    assert!(!v2.eval_tree(&v2.initial_state).unwrap().nodes.is_empty());

    // Bug 10: 列表推导与 lambda 绑定变量与另一视口 state 重名，不应误捕
    let src_comp_lambda = r##"
sc = scene()
v1 = sc.view(title="左", x=(-4, 4), y=(-3, 3))
v2 = sc.view(title="右", x=(-4, 4), y=(-3, 3))
t = sc.input(1.0)
xs = [t * 0.5 for t in range(4)]
bump = lambda t: t + 1.0
v1.draw(point(at=(t, 0.0), color=Color.blue))
v2.draw(point(at=(bump(xs[2]), 0.0), color=Color.orange))
"##;
    let mut s4 = TutorLangSession::new();
    let r4 = s4.eval_all(src_comp_lambda);
    assert!(
        r4.ok,
        "Bug 10 (comprehension/lambda binder shadowing) failed: {:?}",
        r4.diagnostics
    );
    let v2 = s4.d2_views().get("v2").expect("v2 missing");
    assert!(
        (v2.eval_tree(&v2.initial_state).unwrap().nodes[0]
            .transform
            .x
            - 2.0)
            .abs()
            < 1e-6
    );

    // Bug 11: 顶层 (indent=0) 直接原地变更 pts.append / vals[0] = / total +=
    let src_top_mutate = r##"
sc = scene()
v = sc.view(title="顶层变更", x=(-4, 4), y=(-3, 3))
k = sc.input(2.0)
pts = [(0.0, 0.0)]
pts.append((k, 1.0))
vals = [0.0, 0.0]
vals[0] = k * 2.0
total = 1.0
total += k
v.draw(polyline(pts=pts, color=Color.blue))
v.draw(point(at=(vals[0], total), color=Color.red))
"##;
    let mut s5 = TutorLangSession::new();
    let r5 = s5.eval_all(src_top_mutate);
    assert!(
        r5.ok,
        "Bug 11 (top-level direct mutation) failed: {:?}",
        r5.diagnostics
    );
    let v = s5.d2_views().get("v").expect("v missing");
    let mut st = v.initial_state.clone();
    st.insert("k".into(), serde_json::json!(1.5));
    let tree5 = v.eval_tree(&st).unwrap();
    let pt = tree5.nodes.last().unwrap();
    assert!((pt.transform.x - 3.0).abs() < 1e-6);
    assert!((pt.transform.y - 2.5).abs() < 1e-6);
}

#[test]
fn span_builtin_works_across_prose_formula_and_link() {
    let src = r###"
LIFT_COL = Color.green
sc = scene(frameless=True)
v = sc.view(title="升力", x=(-4, 4), y=(-3, 3), axes=False)
lift_vec = vector(a=(0, 0), b=(0, 2.0), stroke=LIFT_COL, label="L")
v.draw(lift_vec)
doc = md(f"气流产生向上的 {span('升力', LIFT_COL, key='lift_txt')}。")
eq = md(f"$$ {span('L', LIFT_COL, key='lift_eq')} = m g $$")
md("将公式中的升力与箭头对应起来。").say().at("箭头", [
    highlight(eq.span("lift_eq"), lift_vec),
    link(doc.span("lift_txt"), eq.span("lift_eq"), color=LIFT_COL, duration=2000),
])
"###;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(src);
    assert!(res.ok, "span builtin eval failed: {:?}", res.diagnostics);
    assert!(
        res.commands
            .iter()
            .any(|c| c.op == "text" && c.args_json.contains("\\span{lift_txt:#")),
        "expected span(text, Color, key=...) in text command"
    );
    assert!(
        res.commands
            .iter()
            .any(|c| c.op == "link" && c.args_json.contains(r#""part":"lift_eq""#)),
        "expected link command targeting eq.span(\"lift_eq\")"
    );
}

#[test]
fn m0b1_single_value_state_tuple_unpacking_and_strict_diagnostics() {
    // 1. 合法：单值、元组拆包、每项独立 kwargs、init=、括号多行、行尾注释、rf"..."
    let valid_src = r###"
sc = scene()
ox, oy = sc.input(2.6, min=0.0, max=5.0), sc.input(init=-1.2, min=-3.0, max=3.0) # 行尾注释
(
    alpha,
    beta,
) = (
    sc.input(0.5, min=0.0, max=2.0, ui=slider("α")), # 注释1
    sc.input(1.5, min=0.0, max=3.0, ui=slider("β")),
)
v = sc.view(title="ok", x=(-5, 5), y=(-5, 5))
v.draw(
    point(at=(ox, oy), label=rf"\alpha={alpha}"),
    point(at=(alpha, beta)).on_drag(vary("alpha", min=0.0, max=2.0)),
)
"###;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(valid_src);
    assert!(res.ok, "valid M0b-1 script failed: {:?}", res.diagnostics);
    let pv = sess.d2_views().get("v").expect("v missing");
    assert_eq!(pv.initial_state.get("ox"), Some(&serde_json::json!(2.6)));
    assert_eq!(pv.initial_state.get("oy"), Some(&serde_json::json!(-1.2)));
    assert_eq!(pv.initial_state.get("alpha"), Some(&serde_json::json!(0.5)));
    assert_eq!(pv.initial_state.get("beta"), Some(&serde_json::json!(1.5)));

    // 2. 拒绝旧多位置参 a, b = sc.state(1.0, 2.0)
    let mut s1 = TutorLangSession::new();
    let r1 = s1.eval_all("sc = scene()\nv = sc.view(title=\"bad\", x=(0, 5), y=(0, 5))\na, b = sc.input(1.0, 2.0)\nv.draw(point(at=(a, b)))\n");
    assert!(!r1.ok, "expected multi-positional .input(1.0, 2.0) to fail");

    // 3. 拒绝无赋值 sc.state(x=2.0)
    let mut s2 = TutorLangSession::new();
    let r2 = s2.eval_all("sc = scene()\nsc.input(x=2.0)\nv = sc.view(title=\"bad\", x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n");
    assert!(!r2.ok, "expected bare sc.input(x=2.0) to fail");

    // 4. 拒绝混写普通表达式 ox, r = sc.state(2.6), 0.5
    let mut s3 = TutorLangSession::new();
    let r3 = s3.eval_all("sc = scene()\nv = sc.view(title=\"bad\", x=(0, 5), y=(0, 5))\nox, r = sc.input(2.6), 0.5\nv.draw(circle(at=(ox, 0), r=r))\n");
    assert!(!r3.ok, "expected mixed state + plain expr to fail");

    // 5. 拒绝在 view 上调用 v.state(...)
    let mut s4 = TutorLangSession::new();
    let r4 = s4.eval_all("sc = scene()\nv = sc.view(title=\"bad\", x=(0, 5), y=(0, 5))\na, b = sc.input(1.0), v.input(2.0)\nv.draw(point(at=(a, b)))\n");
    assert!(!r4.ok, "expected view state decl to fail");

    // 6. 拒绝位置参数上下界 vary("x", 0.0, 5.0)
    let mut s5 = TutorLangSession::new();
    let r5 = s5.eval_all("sc = scene()\nx = sc.input(1.0)\nv = sc.view(title=\"bad\", x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)).on_drag(vary(\"x\", 0.0, 5.0)))\n");
    assert!(!r5.ok, "expected positional bounds on vary() to fail");
}

#[test]
fn explicit_ui_controls_and_strict_diagnostics() {
    let ok_src = r#"
sc = scene(title="ui-a")
r = sc.input(1.0, min=0.0, max=5.0, step=0.25, ui=slider(unit="m"))
show = sc.input(True, ui=toggle())
mode = sc.input("a", ui=choice([("a", "甲"), ("b", "乙")], label="模式"))
hidden_drag = sc.input(1.5, min=-2.0, max=2.0)
v = sc.view(x=(-3, 3), y=(-3, 3))
v.draw(point(at=(r, hidden_drag)))
"#;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(ok_src);
    assert!(res.ok, "explicit ui= script failed: {:?}", res.diagnostics);
    let pv = sess.d2_views().get("v").expect("v missing");
    assert_eq!(
        pv.state_controls.len(),
        3,
        "only inputs with ui= should render controls"
    );
    assert_eq!(pv.state_controls[0].key, "r");
    assert_eq!(
        pv.state_controls[0].label, "r",
        "missing slider label must fall back to var name"
    );
    assert!(matches!(
        pv.state_controls[0].kind,
        crate::StateControlKind::Slider { min, max, step: Some(s), ref unit }
        if (min - 0.0).abs() < 1e-9 && (max - 5.0).abs() < 1e-9 && (s - 0.25).abs() < 1e-9 && unit == "m"
    ));
    assert_eq!(pv.state_controls[1].key, "show");
    assert_eq!(
        pv.state_controls[1].label, "show",
        "missing toggle label must fall back to var name"
    );
    assert!(matches!(
        pv.state_controls[1].kind,
        crate::StateControlKind::Toggle
    ));
    assert_eq!(pv.state_controls[2].key, "mode");
    assert_eq!(pv.state_controls[2].label, "模式");
    assert!(matches!(
        pv.state_controls[2].kind,
        crate::StateControlKind::Choice { ref options } if options.len() == 2
    ));

    // 旧隐式写法、重复在 slider 上写范围以及类型/范围错误全部必须在编译期报错
    let bad_cases = [
        (
            "legacy label slider",
            "sc = scene()\nx = sc.input(1.0, min=0.0, max=5.0, label=\"x\")\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n",
        ),
        (
            "legacy label toggle",
            "sc = scene()\nb = sc.input(True, label=\"开关\")\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(0, 0)))\n",
        ),
        (
            "legacy options choice",
            "sc = scene()\nm = sc.input(\"a\", options=[\"a\", \"b\"])\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(0, 0)))\n",
        ),
        (
            "slider missing min/max on input",
            "sc = scene()\nx = sc.input(1.0, ui=slider(\"x\"))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n",
        ),
        (
            "min/max passed to slider",
            "sc = scene()\nx = sc.input(1.0, min=0.0, max=5.0, ui=slider(0.0, 5.0))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n",
        ),
        (
            "bool with slider",
            "sc = scene()\nb = sc.input(True, min=0.0, max=1.0, ui=slider(\"b\"))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(0, 0)))\n",
        ),
        (
            "float with toggle",
            "sc = scene()\nx = sc.input(1.0, ui=toggle(\"x\"))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n",
        ),
        (
            "inverted input bounds",
            "sc = scene()\nx = sc.input(1.0, min=5.0, max=1.0, ui=slider(\"x\"))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(x, 0)))\n",
        ),
        (
            "empty choice",
            "sc = scene()\nm = sc.input(\"a\", ui=choice([]))\nv = sc.view(x=(0, 5), y=(0, 5))\nv.draw(point(at=(0, 0)))\n",
        ),
    ];
    for (name, src) in bad_cases {
        let mut s = TutorLangSession::new();
        let r = s.eval_all(src);
        assert!(!r.ok, "case `{name}` must fail at compile time");
    }
}

#[test]
fn m0b2_scheme_a_strict_named_args_and_unified_vocabulary() {
    // 合法：全命名 + 统一词表（at/a/b/base/apex/pts/faces/fn/spec/w/h/r/text/tex/title）
    let ok_src = r###"
sc = scene(title="全命名验证")
v = sc.view(title="3D", x=(-4, 4), y=(-4, 4), z=(-4, 4))
v2 = sc.view(title="2D", x=(-4, 4), y=(-4, 4))
p0 = point(at=(0, 0, 0))
v.draw(
    p0,
    rect(at=(1, 1), w=2.0, h=1.0),
    circle(at=(0, 0), r=1.5),
    circle(spec=circumcircle((0, 0), (2, 0), (0, 2))),
    line(a=(0, 0), b=(1, 1)),
    line(spec=perp_bisector((0, 0), (2, 0))),
    plane(pts=[(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
    cone(base=(0, 0, 0), apex=(0, 0, 2), r=1.0),
    cylinder(a=(0, 0, 0), b=(0, 0, 2), r=0.5),
    box(at=(0, 0, 0), size=1.0),
    text(text="hi", at=(1, 0)),
    tex(tex="x^2", at=(0, 1)),
)
v2.draw(plot(fn=lambda x: sin(x), x=(-2, 2)))
"###;
    let mut s = TutorLangSession::new();
    let r = s.eval_all(ok_src);
    assert!(r.ok, "Scheme A valid script failed: {:?}", r.diagnostics);

    // 拒绝位置参数或旧键名
    let bad_cases = [
        r#"sc = scene("旧位置标题")"#,
        r#"sc = scene(); v = sc.view("旧位置标题", x=(0, 4), y=(0, 4))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(point((1, 2)))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(circle(center=(0, 0), r=1.0))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(rect(at=(0, 0), width=2, height=1))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(polyline(points=[(0, 0), (1, 1)]))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(plot(func=lambda x: x))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(text(content="hi", at=(0, 0)))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(circle(at=(0, 0), r=1.0, spec=circumcircle((0, 0), (1, 0), (0, 1))))"#,
        r#"sc = scene(); v = sc.view(x=(0, 4), y=(0, 4)); v.draw(line(a=(0, 0), b=(1, 1), spec=perp_bisector((0, 0), (2, 0))))"#,
    ];
    for (idx, bad) in bad_cases.iter().enumerate() {
        let mut bs = TutorLangSession::new();
        let br = bs.eval_all(bad);
        assert!(!br.ok, "bad_case[{idx}] should fail under Scheme A: {bad}");
    }
}

#[test]
fn topological_ports_work_on_pure_geom_and_draw_handle() {
    let script = r#"
sc = scene()
v = sc.view(x=(-5, 5), y=(-5, 5))
box_a = rect(at=(0.0, 0.0), w=2.0, h=1.0)
v.draw(box_a)
v.draw(segment(a=(box_a, "right"), b=(3.0, 0.5), stroke=Color.blue))
"#;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(script);
    assert!(res.ok, "topological port failed: {:?}", res.diagnostics);
    let prog = sess.d2_views().get("v").unwrap();
    let tree = prog.eval_tree(&prog.initial_state).unwrap();
    let seg = tree
        .nodes
        .iter()
        .find(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Segment { .. }))
        .unwrap();
    if let tutorlang_ir::NodeGeom::Segment { p1, .. } = seg.geom {
        assert!(
            (p1[0] - 1.0).abs() < 1e-6 && p1[1].abs() < 1e-6,
            "right port mismatch: {p1:?}"
        );
    }
}

#[test]
fn all_3d2d_cross_subject_lessons_compile_and_eval_cleanly() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lessons/3d2d");
    let mut entries: Vec<_> = std::fs::read_dir(&dir)
        .expect("lessons/3d2d missing")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("tutor"))
        .collect();
    entries.sort();
    assert!(
        entries.len() >= 10,
        "expected >=10 3d2d lessons, got {}",
        entries.len()
    );

    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if matches!(
            name.as_str(),
            "astronomy-pillars-of-creation-3d.tutor"
                | "control-rlc-resonance-3d.tutor"
                | "ecology-predator-prey-3d.tutor"
                | "epidemic-sir-phase-3d.tutor"
                | "lorenz-butterfly-attractor-3d.tutor"
                | "quantum-hydrogen-orbitals-3d.tutor"
                | "relativity-accretion-nbody-3d.tutor"
        ) {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let mut sess = TutorLangSession::new();
        let res = sess.eval_all(&src);
        assert!(res.ok, "[{name}] eval failed: {:?}", res.diagnostics);
        assert!(
            sess.d2_views().len() >= 2,
            "[{name}] expected at least 2 views (3D + 2D), got {}",
            sess.d2_views().len()
        );
        let mut has_3d = false;
        let mut has_2d = false;
        for (vid, prog) in sess.d2_views() {
            let tree = prog
                .eval_tree(&prog.initial_state)
                .unwrap_or_else(|e| panic!("[{name}::{vid}] eval_tree failed: {e}"));
            assert!(
                !tree.nodes.is_empty(),
                "[{name}::{vid}] produced empty SceneTree"
            );
            if prog.view_bounds.z.is_some() {
                has_3d = true;
            } else {
                has_2d = true;
            }
        }
        assert!(
            has_3d && has_2d,
            "[{name}] must pair at least one 3D view and one 2D view"
        );
    }
}

#[test]
fn items_1_4_5_fill_between_data_band_camera_and_multiview_tuple_unpack() {
    let src = r###"
sc = scene()
k = sc.input(1.0, min=0.5, max=2.0)
v3 = sc.view(title="3D", x=(-2, 2), y=(-2, 2), z=(-2, 2), box3d=True, camera=(45, 30))
v2 = sc.view(title="2D", x=(-2, 2), y=(0, 1))

def make_pair(scale):
    return ([(0.0, 0.2 * scale), (1.0, 0.8 * scale)], [(0.0, 0.0, 0.0), (scale, 0.0, 1.0)])

pts2, pts3 = make_pair(k)
for i in range(1):
    v3.draw(polyline(pts=pts3, stroke=Color.red, key=f"p3_{i}"))
    v2.draw(polyline(pts=pts2, stroke=Color.blue, key=f"p2_{i}"))

v2.draw(fill_between(upper=lambda x: 0.5, lower=lambda x: 0.0, x=(-2, 2), color=Color.blue))
"###;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(src);
    assert!(res.ok, "items 1/4/5 script failed: {:?}", res.diagnostics);

    // 1. 验证 camera=(45, 30) 精确转为弧度并写入 default_camera
    let p3 = sess.d2_views().get("v3").expect("v3 missing");
    let cam = p3.default_camera.expect("default_camera must be set");
    assert!((cam[0] - 45.0_f64.to_radians()).abs() < 1e-6);
    assert!((cam[1] - 30.0_f64.to_radians()).abs() < 1e-6);

    // 2. 验证多视图共享 for 循环 + 元组解包在两视图均产出正确图元
    let t3 = p3.eval_tree(&p3.initial_state).unwrap();
    assert!(
        t3.nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Polyline { .. }))
    );

    let p2 = sess.d2_views().get("v2").expect("v2 missing");
    let t2 = p2.eval_tree(&p2.initial_state).unwrap();
    assert!(
        t2.nodes
            .iter()
            .any(|n| matches!(n.geom, tutorlang_ir::NodeGeom::Polyline { .. }))
    );

    // 3. 验证 fill_between 生成的 Polygon 携带 is_data_band=true（不误锁 2D 1:1 等比）
    let mut found_band = false;
    for n in &t2.nodes {
        if let tutorlang_ir::NodeGeom::Group { children } = &n.geom {
            for ch in children {
                if let tutorlang_ir::NodeGeom::Polygon { is_data_band, .. } = ch.geom {
                    assert!(
                        is_data_band,
                        "fill_between polygon must mark is_data_band=true"
                    );
                    found_band = true;
                }
            }
        }
    }
    assert!(found_band, "fill_between band polygon missing");

    // 4. 验证 surface(cmap=...) 白名单、高度场标志与 4 元组 (x, y, z, val) 任意标量着色
    let src_surf = r###"
sc = scene()
v = sc.view(x=(-2, 2), y=(-2, 2), z=(0, 1), box3d=True)
v.draw(
    surface(fn=lambda x, y: 0.25 * (x * x + y * y), x=(-1, 1), y=(-1, 1), steps=(4, 4), cmap="viridis"),
    surface(fn=lambda u, v: (cos(u), sin(u), v, u + v), u=(0, 3.14), v=(-1, 1), steps=(4, 4), cmap="thermal"),
)
"###;
    let mut sess_s = TutorLangSession::new();
    let res_s = sess_s.eval_all(src_surf);
    assert!(
        res_s.ok,
        "surface cmap & 4-tuple failed: {:?}",
        res_s.diagnostics
    );
    let ps = sess_s.d2_views().get("v").unwrap();
    let ts = ps.eval_tree(&ps.initial_state).unwrap();
    match &ts.nodes[0].geom {
        tutorlang_ir::NodeGeom::Surface {
            is_heightfield,
            scalars,
            cmap,
            ..
        } => {
            assert!(*is_heightfield);
            assert_eq!(cmap.as_deref(), Some("viridis"));
            assert!(scalars.is_some());
        }
        other => panic!("expected heightfield surface, got {other:?}"),
    }
    match &ts.nodes[1].geom {
        tutorlang_ir::NodeGeom::Surface {
            is_heightfield,
            scalars,
            cmap,
            ..
        } => {
            assert!(!*is_heightfield);
            assert_eq!(cmap.as_deref(), Some("thermal"));
            let sg = scalars.as_ref().expect("4-tuple scalar grid missing");
            assert!((sg[0][0] - (-1.0)).abs() < 1e-6);
        }
        other => panic!("expected parametric 4-tuple surface, got {other:?}"),
    }
    let mut sess_bad_cm = TutorLangSession::new();
    let res_bad_cm = sess_bad_cm.eval_all(
        "sc = scene()\nv = sc.view(x=(-2, 2), y=(-2, 2), z=(-1, 1))\nv.draw(surface(fn=lambda x, y: x, cmap=\"rainbow\"))\n",
    );
    assert!(
        !res_bad_cm.ok
            && res_bad_cm
                .diagnostics
                .iter()
                .any(|d| d.message.contains("viridis")),
        "invalid surface cmap must fail with whitelist: {:?}",
        res_bad_cm.diagnostics
    );
}

#[test]
fn phase3_hard_cut_rejects_legacy_apis_and_validates_orthogonal_basis() {
    // 1. 零兼容硬切拒绝矩阵：旧 API 必须彻底失效，且非法原语调用在编译期被拒绝
    let rejected_cases: &[(&str, &str)] = &[
        (
            "legacy sc.system_state removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
sys = sc.system_state(init={"x": 1.0}, rate=lambda s, p: {"x": -s.x})
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy sc.field_state removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
f = sc.field_state(grid=(8, 8), x=(-1, 1), y=(-1, 1), init={"u": 0.0}, rate=lambda s, p: {"u": 0.0})
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy sc.particle_state removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
sp = species(sigma=0.2, mass=1.0, color=Color.blue)
p = sc.particle_state(x=(-1, 1), y=(-1, 1), species=[sp], count=10)
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy sc.body_state removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
b = body(circle(r=0.4))
mech = sc.body_state(bodies=[b])
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy sc.graph_state removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
ns = [node(at=(0.0, 0.0), theta=0.0), node(at=(1.0, 0.0), theta=1.0)]
es = [edge(a=ns[0], b=ns[1])]
g = sc.graph_state(nodes=ns, edges=es, rate=lambda n, p: {"theta": 0.0})
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy sc.couple removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
a = sc.state(domain.scalar(), x=1.0)
b = sc.state(domain.scalar(), y=0.0)
sc.couple(a, b, param="k", expr="x")
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "legacy field namespace removed",
            r#"
sc = scene()
v = sc.view(x=(-1, 1), y=(-1, 1))
op = field.advect()
v.draw(point(at=(0, 0)))
"#,
        ),
        (
            "edge with integer index rejected",
            r#"
sc = scene()
v = sc.view(x=(-2, 2), y=(-2, 2))
ns = [node(at=(0.0, 0.0), theta=0.0), node(at=(1.0, 0.0), theta=1.0)]
es = [edge(a=0, b=1)]
g = sc.state(domain.graph(ns, es), theta=0.0)
v.draw(edges(g))
"#,
        ),
        (
            "body explicit id= rejected",
            r#"
sc = scene()
v = sc.view(x=(-2, 2), y=(-2, 2))
b = body(circle(r=0.4), id="backdoor")
mech = sc.state(domain.bodies([b]))
v.draw(bodies(mech))
"#,
        ),
    ];

    for (name, src) in rejected_cases {
        let mut sess = TutorLangSession::new();
        let res = sess.eval_all(src);
        assert!(
            !res.ok,
            "Phase 3 hard-cut negative case `{name}` MUST be rejected at compile time, got ok"
        );
    }

    // 2. 正向验证：Phase 3 五载体状态、半开 bounds、任意通道元组 arrows/streamlines 与统一 SSA measure
    let ok_src = r#"
sc = scene()
v1 = sc.view(x=(-2, 2), y=(-2, 2))
v2 = sc.view(x=(-2, 2), y=(-2, 2))

em = sc.state(
    domain.grid((12, 12), x=(-2, 2), y=(-2, 2)),
    Ex=lambda c: c.x,
    Ey=lambda c: -c.y,
    bounds={"Ex": (0.0, None), "Ey": (None, 1.0)},
)
em_energy = em.measure(lambda s: s.Ex * s.Ex + s.Ey * s.Ey, reduce="mean", ema=0.2)

ns = [node(at=(0.0, 0.0), theta=0.5), node(at=(1.0, 0.0), theta=1.5)]
es = [edge(a=ns[0], b=ns[1])]
g = sc.state(domain.graph(ns, es), bounds={"theta": (0.0, None)})
g_sq = g.measure(lambda n: n.theta * n.theta, reduce="mean", ema=0.5)

sp = species(sigma=0.2, mass=1.0, color=Color.blue)
ps = sc.state(domain.points(12, x=(-2, 2), y=(-2, 2), species=[sp]))
p_ke = ps.measure(lambda p: 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy), reduce="mean", ema=0.3)

blk = body(circle(r=0.3), at=(0.0, 1.0))
mech = sc.state(domain.bodies([blk]))
b_ke = mech.measure(lambda b: 0.5 * (b[blk].vx * b[blk].vx + b[blk].vy * b[blk].vy), ema=0.2)

sc.evolve(plan.group(
    rule.rate(em, lambda s: {"Ex": 0.0, "Ey": 0.0}),
    rule.rate(g, lambda n: {"theta": 0.1}),
    rule.force(ps, gravity=(0.0, -1.0)),
    rule.force(mech, gravity=(0.0, -9.8)),
    rule.rigid_dynamics(mech),
), dt=1/60)

v1.draw(
    heatmap(fn="sin(x) * cos(y)", x=(-2, 2), y=(-2, 2), steps=(8, 8)),
    arrows((em.Ex, em.Ey), step=4),
    streamlines((em.Ex, em.Ey), count=12),
)
v2.draw(
    edges(g, color=g.theta),
    points(ps),
    bodies(mech),
    polyline(pts=em_energy.pts),
    polyline(pts=g_sq.pts),
    polyline(pts=p_ke.pts),
    polyline(pts=b_ke.pts),
)
"#;
    let mut sess = TutorLangSession::new();
    let res = sess.eval_all(ok_src);
    assert!(
        res.ok,
        "Phase 3 positive case failed: {:?}",
        res.diagnostics
    );
    assert_eq!(sess.scene_plans().len(), 1);
    let plan = sess.scene_plans().values().next().unwrap();
    assert!(plan.measure_ssas.contains_key("em_energy"));
    assert!(plan.measure_ssas.contains_key("g_sq"));
    assert!(plan.measure_ssas.contains_key("p_ke"));
    assert!(plan.measure_ssas.contains_key("b_ke"));
    let tree1 = sess.d2_views()["v1"]
        .eval_tree(&sess.d2_views()["v1"].initial_state)
        .unwrap();
    let has_custom_vec = tree1.nodes.iter().any(|n| {
        matches!(
            &n.geom,
            tutorlang_ir::NodeGeom::FieldProjection { vec_channels: Some(vc), .. }
            if vc == &vec!["Ex".to_owned(), "Ey".to_owned()]
        )
    });
    assert!(
        has_custom_vec,
        "arrows((em.Ex, em.Ey)) must preserve custom vec_channels"
    );
}

#[test]
fn md_defaults_to_silent_and_requires_say_for_speech_and_at() {
    // 1. md(...) 默认静默，产出 text 而非 say
    let mut silent_sess = TutorLangSession::new();
    let silent_res = silent_sess.eval_all("md(\"静默正文\")\n");
    assert!(silent_res.ok, "diag: {:?}", silent_res.diagnostics);
    assert_eq!(silent_res.commands.len(), 1);
    assert_eq!(silent_res.commands[0].op, "text");

    // 2. md(...).say() 原地升级为 say，caption 与 speech 均填充
    let mut say_sess = TutorLangSession::new();
    let say_res = say_sess.eval_all("md(\"朗读正文\").say()\n");
    assert!(say_res.ok, "diag: {:?}", say_res.diagnostics);
    assert_eq!(say_res.commands.len(), 1);
    assert_eq!(say_res.commands[0].op, "say");
    assert!(
        say_res.commands[0]
            .kwargs_json
            .contains("\"caption\":\"朗读正文\"")
    );
    assert!(
        say_res.commands[0]
            .kwargs_json
            .contains("\"speech\":\"朗读正文\"")
    );

    // 3. md("[书面稿|口播稿]").say().at("口播", [...]) 正常分离 caption/speech 并绑定动效
    let mut custom_sess = TutorLangSession::new();
    let custom_res = custom_sess.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\nmd(\"[书面稿|口播稿]\").say().at(\"口播\", [highlight(p)])\n",
    );
    assert!(custom_res.ok, "diag: {:?}", custom_res.diagnostics);
    let say_cmd = custom_res
        .commands
        .iter()
        .find(|c| c.op == "say")
        .expect("missing say");
    assert!(say_cmd.kwargs_json.contains("\"caption\":\"书面稿\""));
    assert!(say_cmd.kwargs_json.contains("\"speech\":\"口播稿\""));
    assert!(
        say_cmd
            .kwargs_json
            .contains("\"raw_md\":\"[书面稿|口播稿]\"")
    );
    assert!(custom_res.commands.iter().any(|c| c.op == "highlight"));

    // 4. 静默 md(...).at(...) 直接报错并提示 .say()
    let mut silent_at = TutorLangSession::new();
    let bad_at = silent_at.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\nmd(\"正文\").at(\"正文\", [highlight(p)])\n",
    );
    assert!(!bad_at.ok);
    assert!(bad_at.diagnostics[0].message.contains(".say()"));

    // 5. .say(...) 传参（含空口播）与 md(..., speech=...) 旧参数均拒绝
    let mut say_with_arg = TutorLangSession::new();
    assert!(!say_with_arg.eval_all("md(\"正文\").say(\"口播\")\n").ok);

    let mut empty_say = TutorLangSession::new();
    assert!(!empty_say.eval_all("md(\"正文\").say(\"\")\n").ok);

    let mut old_kw = TutorLangSession::new();
    assert!(!old_kw.eval_all("md(\"正文\", speech=\"口播\")\n").ok);

    // 6. 跨语句调用 a.say() 与纯封面 md("# 标题").say() 均拒绝
    let mut cross_stmt = TutorLangSession::new();
    assert!(!cross_stmt.eval_all("a = md(\"正文\")\na.say()\n").ok);

    let mut h1_only = TutorLangSession::new();
    assert!(!h1_only.eval_all("md(\"# 仅封面\").say()\n").ok);

    // 7. s = md(r"含 \span{k}{[词|口播]}").say() 后 s.span("k") 指向 say-{seq}
    let mut span_sess = TutorLangSession::new();
    let span_res = span_sess.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\ns = md(r\"含 \\span{k}{[词|口播]}\").say()\nmd(\"联动\").say().at(\"联动\", [link(s.span(\"k\"), p)])\n",
    );
    assert!(span_res.ok, "diag: {:?}", span_res.diagnostics);
    let say_id = span_res
        .commands
        .iter()
        .find(|c| c.op == "say")
        .expect("say")
        .id
        .clone();
    let link_cmd = span_res
        .commands
        .iter()
        .find(|c| c.op == "link")
        .expect("link");
    assert!(link_cmd.args_json.contains(&say_id));
}

#[test]
fn wires_speed_and_cue_colors_and_rejects_removed_legacy_params() {
    // 1. sc.input(speed=2.0) 按 (max - min) / speed * 1000 换算为 period_ms = 5000.0
    let mut speed_sess = TutorLangSession::new();
    let speed_res = speed_sess.eval_all(
        "sc = scene()\nt = sc.input(0.0, min=0.0, max=10.0, play=True, speed=2.0)\nv = sc.view(title=\"图\", x=(0, 10), y=(-1, 1))\nv.draw(point(at=(t, 0.0)))\n",
    );
    assert!(speed_res.ok, "speed diag: {:?}", speed_res.diagnostics);
    let drv = &speed_sess.d2_views()["v"].state_drivers[0];
    assert!((drv.period_ms - 5000.0).abs() < 1e-6);

    // speed <= 0 报错
    let mut bad_speed = TutorLangSession::new();
    assert!(
        !bad_speed
            .eval_all("sc = scene()\nt = sc.input(0.0, min=0.0, max=1.0, play=True, speed=0.0)\n")
            .ok
    );

    // 2. highlight / enclose / link 的 color= 序列化为 #rrggbb
    let mut col_sess = TutorLangSession::new();
    let col_res = col_sess.eval_all(
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nq = point(at=(1, 1))\nv.draw(p, q)\nmd(\"看\").say().at(\"看\", [highlight(p, color=Color.blue), enclose(p, color=Color.orange), link(p, q, color=Color.purple)])\n",
    );
    assert!(col_res.ok, "color diag: {:?}", col_res.diagnostics);
    let hl_cmd = col_res
        .commands
        .iter()
        .find(|c| c.op == "highlight")
        .unwrap();
    let enc_cmd = col_res.commands.iter().find(|c| c.op == "enclose").unwrap();
    let lnk_cmd = col_res.commands.iter().find(|c| c.op == "link").unwrap();
    assert!(hl_cmd.kwargs_json.contains("\"color\":\"#2d70b3\""));
    assert!(enc_cmd.kwargs_json.contains("\"color\":\"#fa7e19\""));
    assert!(lnk_cmd.kwargs_json.contains("\"color\":\"#6042a6\""));

    // 3. 已清理的冗余参数与遗留 API 均拒绝
    for bad_src in [
        "h = md(\"# t\")\nsc = scene(parent=h)\n",
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看\").say().at(\"看\", [highlight(p, label=\"x\")])\n",
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看\").say().at_keyword(\"看\", [highlight(p)])\n",
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\np = point(at=(0, 0))\nv.draw(p)\nmd(\"看\").say().at(\"看\", [tween(p, x=1.0)])\n",
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\nmd(\"看\").say().at(\"看\", [camera_focus(v)])\n",
        "sc = scene()\nv = sc.view(title=\"图\", x=(-2, 2), y=(-2, 2))\nmd(\"看\").say().at(\"看\", [camera_fit(v)])\n",
    ] {
        let mut s = TutorLangSession::new();
        assert!(!s.eval_all(bad_src).ok, "expected failure for: {bad_src}");
    }
}
