use super::*;

#[test]
fn incremental_module_preserves_state_and_supports_superset_features() {
    let globals = base_globals();
    let mut history = Vec::new();

    eval_chunk_with_history(
        &mut history,
        &globals,
        "chunk1.tutor",
        r#"
def make_scaler(k):
    return lambda x: k * x + sin(pi / 6) + cos(0)

scale2 = make_scaler(2.0)
pts = [(3, 4), (1, 2)]
sorted_pts = sorted(pts, key=lambda p: p[0])
tag = struct(name="ok", count=ceil(2.1))
"#,
    )
    .expect("chunk1 should eval cleanly");

    let res = eval_chunk_with_history(
        &mut history,
        &globals,
        "chunk2.tutor",
        r#"
val = scale2(5.0)
mapped = map(lambda p: p[0], sorted_pts)
f"{tag.name}:{tag.count}:first={mapped[0]},val={val}"
"#,
    )
    .expect("chunk2 should see chunk1 bindings");

    assert_eq!(res.as_deref(), Some("ok:3:first=1,val=11.5"));
}

#[test]
fn frozen_render_handle_supports_dict_union_patch_and_1000_fast_invocations() {
    let globals = base_globals();
    let mut history = Vec::new();
    eval_chunk_with_history(
        &mut history,
        &globals,
        "d2_test.tutor",
        r#"
def next_state(s):
    s2 = s | {"stage": "mesh"}
    s3 = patch(s2, a=3.5)
    return s3["stage"] + ":" + str(s3["a"])
"#,
    )
    .expect("dict | dict and patch() should eval cleanly");

    let (owned_fn, _) = history
        .last()
        .unwrap()
        .get_any_visibility("next_state")
        .expect("missing next_state");
    let handle = FrozenRenderHandle::new(owned_fn);

    let start = std::time::Instant::now();
    for _ in 0..1000 {
        let out = handle
            .invoke(10_000, |func, eval| {
                let heap = eval.heap();
                let arg = heap.alloc(AllocDict([
                    (
                        heap.alloc_str("stage").to_value(),
                        heap.alloc_str("c2").to_value(),
                    ),
                    (heap.alloc_str("a").to_value(), heap.alloc(2.0)),
                ]));
                let val = eval
                    .eval_function(func, &[arg], &[])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                Ok(val.unpack_str().unwrap_or("").to_owned())
            })
            .expect("invoke failed");
        assert_eq!(out, "mesh:3.5");
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 1000.0,
        "1000 speculative invocations took too long: {elapsed_ms:.1}ms"
    );
}
