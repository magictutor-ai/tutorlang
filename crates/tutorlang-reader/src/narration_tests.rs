use super::*;

#[test]
fn a_single_aligned_request_keeps_wait_and_retimes_the_caption_clock() {
    let mut state = PlayerState::from_source("md(\"甲\").say()\nwait(800)\nmd(\"乙\").say()");
    assert!(state.diagnostics.is_empty());
    assert_eq!(state.beats.len(), 2);
    assert_eq!(state.beats[0].wait_after_ms, 800.0);
    assert_eq!(batch_end(&state.beats, 0, false), 1);
    let second_id = state.beats[1].beat_id.clone();
    let settings = Settings {
        playing: true,
        rate: 1.0,
        muted: false,
    };
    let mut narration = Narration::default();
    let (_, command) = narration.step(&mut state, 0.0, settings, true, None);
    let command = command.unwrap();
    assert_eq!(command["says"].as_array().unwrap().len(), 2);
    assert_eq!(command["says"][1]["sayId"], second_id);
    assert_eq!(command["pauses"][0]["beforeSayId"], second_id);
    let mut frame: Snapshot = serde_json::from_value(json!({
        "id": command["id"], "positionMs": 600, "waitElapsedMs": 400,
        "alignment": [{ "sayId": second_id,"startMs": 650, "marks": [] }]
    }))
    .unwrap();
    let (time, _) = narration.step(&mut state, 0.0, settings, true, Some(&frame));
    assert_eq!(time, Some(1000.0));
    assert_eq!(
        state.timeline.evaluate_at(time.unwrap()).active_beat_index,
        Some(0)
    );
    frame.position_ms = 650.0;
    frame.wait_elapsed_ms = 800.0;
    let (time, _) = narration.step(&mut state, 1000.0, settings, true, Some(&frame));
    assert_eq!(
        state.timeline.evaluate_at(time.unwrap()).active_beat_index,
        Some(1)
    );
}

#[test]
fn a_streamed_keyword_retimes_the_animation_without_replaying_it() {
    let source = "md(\"# 测试\")\nsc = scene()\nv = sc.view(title=\"画板\", x=(-4, 4), y=(-4, 4))\np = v.draw(point(at=(0, 0)))\nmd(\"先看这个点\").say().at(\"这个点\", [highlight(p, duration=400)])";
    let mut state = PlayerState::from_source(source);
    assert!(state.diagnostics.is_empty(), "{:?}", state.diagnostics);
    let say_id = state.beats[0].beat_id.clone();
    let settings = Settings {
        playing: true,
        rate: 1.0,
        muted: false,
    };
    let mut narration = Narration::default();
    let (_, command) = narration.step(&mut state, 0.0, settings, true, None);
    let mut frame: Snapshot = serde_json::from_value(json!({
        "id": command.unwrap()["id"], "positionMs": 100,
        "alignment": [{ "sayId": say_id, "startMs": 0, "marks": [
            { "textStart": 2, "textEnd": 5, "sourceMs": 300 }
        ] }]
    }))
    .unwrap();
    narration.step(&mut state, 0.0, settings, true, Some(&frame));
    assert_eq!(state.beats[0].cues[0].start_offset_ms, 300.0);
    frame.position_ms = 500.0;
    narration.step(&mut state, 100.0, settings, true, Some(&frame));
    frame.position_ms = 600.0;
    frame.alignment[0].marks[0].source_ms = 700.0;
    narration.step(&mut state, 500.0, settings, true, Some(&frame));
    assert_eq!(state.beats[0].cues[0].start_offset_ms, 300.0);
}
