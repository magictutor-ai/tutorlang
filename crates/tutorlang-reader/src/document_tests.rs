use super::*;
use tutorlang::TutorLangSession;

#[test]
fn document_layout_mode_switches_at_960px_and_resolves_collapsed_anchors() {
    assert_eq!(
        DocumentLayoutMode::from_width(1280.0),
        DocumentLayoutMode::WideSplit
    );
    assert_eq!(
        DocumentLayoutMode::from_width(720.0),
        DocumentLayoutMode::NarrowSticky
    );

    let mut reg = AnchorRegistry::default();
    let header_rect = CanvasRect {
        x: 20.0,
        y: 40.0,
        width: 300.0,
        height: 32.0,
    };
    reg.register_collapsed(
        AnchorKey::FormulaPart {
            id: "eq".to_owned(),
            part: "ab".to_owned(),
        },
        header_rect,
    );
    let resolved = reg.resolve_world_target(&WorldTargetRef::Part {
        entity_id: "eq".to_owned(),
        part: "ab".to_owned(),
    });
    assert_eq!(resolved, Some(header_rect));
}

#[test]
fn builds_structured_doc_blocks_from_scene_view_script() {
    let src = r###"
md("# 勾股定理")
md("## 1. 割补")
sc = scene()
v = sc.view(title="证明画板", x=(-1, 5), y=(-1, 5))
eq = md(r"$$\span{ab}{a^2 + b^2} = \span{c}{c^2}$$")
md("观察面积关系。").say()
"###;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "{:?}", res.diagnostics);

    let mut world = TutorDoc::default();
    world.ingest_ir_commands(&res.commands);
    let mut timeline = TutorTimelineRuntime::default();
    timeline.ingest_ir_commands(&res.commands);
    timeline.finish_stream();

    let blocks = build_document_blocks(&world, &timeline);
    assert!(
        blocks
            .iter()
            .any(|b| matches!(b, DocBlock::Heading { level: 1, .. }))
    );
    assert!(
        blocks
            .iter()
            .any(|b| matches!(b, DocBlock::SceneRef { .. }))
    );
    assert!(
        blocks
            .iter()
            .any(|b| matches!(b, DocBlock::TextBlock { text, .. } if text.contains("a^2 + b^2")))
    );
    assert!(
        blocks.iter().any(
            |b| matches!(b, DocBlock::TextBlock { text, .. } if text.contains("观察面积关系"))
        )
    );
}

#[test]
fn progressive_disclosure_reveals_blocks_monotonically_with_time() {
    let src = r###"
md("# 向量入门\n\n先用一句话引入主题。").say()
md("## 1. 路程与位移\n\n标量只有大小，向量有方向。\n\n$$\vec A$$\n\n现在进入第一节讲解。").say()
md("## 2. 向量相加\n\n$$\vec A + \vec B = \vec C$$\n\n现在进入第二节讲解。").say()
"###;
    let mut session = TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "{:?}", res.diagnostics);

    let mut world = TutorDoc::default();
    world.ingest_ir_commands(&res.commands);
    let mut timeline = TutorTimelineRuntime::default();
    timeline.ingest_ir_commands(&res.commands);
    timeline.finish_stream();

    let blocks = build_document_blocks(&world, &timeline);
    // 严格单调递增不变量
    for pair in blocks.windows(2) {
        assert!(
            pair[0].reveal_ms() <= pair[1].reveal_ms(),
            "reveal_ms must be monotonic: {} > {}",
            pair[0].reveal_ms(),
            pair[1].reveal_ms()
        );
    }
    // t = 0 显示开头 h1 及其首句导语 say 正文块，隐藏后续尚未讲到的章节
    let at_zero = revealed_block_count(&blocks, 0.0);
    assert_eq!(
        at_zero, 2,
        "at t=0 h1 + intro say text should be revealed, got {at_zero}"
    );
    // 播放到结尾时全部披露
    let at_end = revealed_block_count(&blocks, timeline.total_duration_ms() + 1000.0);
    assert_eq!(at_end, blocks.len());
}

#[test]
fn extracts_director_timeline_chapters_and_v_to_keyframes_for_vectors() {
    let src = include_str!("../../../lessons/physics/vectors.tutor");
    let mut session = tutorlang::TutorLangSession::new();
    let res = session.eval_all(src);
    assert!(res.ok, "vectors diag: {:?}", res.diagnostics);

    let mut world = TutorDoc::default();
    world.ingest_ir_commands(&res.commands);
    let mut timeline = TutorTimelineRuntime::default();
    timeline.ingest_ir_commands(&res.commands);
    timeline.finish_stream();
    let markers = extract_timeline_markers(&world, &timeline);

    assert_eq!(
        markers.chapters.len(),
        8,
        "vectors.tutor 应提取出 8 个 §1-§8 章节刻度"
    );
    assert_eq!(markers.chapters[0].label, "§1");
    assert_eq!(markers.chapters[7].label, "§8");
    assert!(
        !markers.keyframes.is_empty(),
        "应提取出 v.to(...) 动效关键帧"
    );
    for w in markers.chapters.windows(2) {
        assert!(w[0].frac <= w[1].frac);
    }
    let mid_ch = chapter_at_time(&markers.chapters, markers.chapters[4].start_ms + 50.0)
        .expect("chapter at §5");
    assert_eq!(mid_ch.label, "§5");

    // 2 秒智能重听：本句已播 > 2s 时回本句开头；<= 2s 时回上一句开头
    let beats = timeline.beats();
    assert!(beats.len() >= 3);
    let b1 = beats[1].start_ms;
    assert_eq!(
        smart_beat_jump_target_ms(beats, 1, b1 + 2500.0, -1),
        Some(b1)
    );
    assert_eq!(
        smart_beat_jump_target_ms(beats, 1, b1 + 800.0, -1),
        Some(beats[0].start_ms)
    );
    assert_eq!(
        smart_beat_jump_target_ms(beats, 1, b1 + 800.0, 1),
        Some(beats[2].start_ms)
    );
}
