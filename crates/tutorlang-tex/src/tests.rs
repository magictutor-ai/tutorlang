use super::*;

fn assert_valid_layout(tex_str: &str, display: bool) -> Value {
    let mut tex = TutorTex::new();
    let raw = tex.layout(tex_str, display);
    let parsed: Value = serde_json::from_str(&raw).expect("layout output must be valid JSON");

    assert!(
        tex.valid(),
        "expected valid layout for `{tex_str}`: {}",
        tex.last_error()
    );
    assert_eq!(parsed["valid"], json!(true));
    assert!(tex.width() > 0.0, "expected positive width for `{tex_str}`");
    assert!(
        tex.total_height() > 0.0,
        "expected positive total_height for `{tex_str}`"
    );
    assert!(
        tex.primitive_count() > 0,
        "expected non-empty primitives for `{tex_str}`"
    );

    let items = parsed["items"].as_array().expect("items must be an array");
    assert!(
        !items.is_empty(),
        "items array must be non-empty for `{tex_str}`"
    );
    parsed
}

#[test]
fn fraction_produces_primitives_and_positive_bbox() {
    let parsed = assert_valid_layout(r"\frac{a}{b}", true);
    let items = parsed["items"].as_array().unwrap();
    assert!(
        items
            .iter()
            .any(|it| it["type"] == "line" || it["type"] == "rect")
    );
}

#[test]
fn sqrt_produces_primitives_and_positive_bbox() {
    let parsed = assert_valid_layout(r"\sqrt{x}", true);
    let items = parsed["items"].as_array().unwrap();
    assert!(
        items
            .iter()
            .any(|it| it["type"] == "line" || it["type"] == "path" || it["type"] == "rect")
    );
}

#[test]
fn superscript_equation_produces_primitives_and_positive_bbox() {
    let parsed = assert_valid_layout("x^2 + y^2 = r^2", false);
    let items = parsed["items"].as_array().unwrap();
    let glyph_count = items.iter().filter(|it| it["type"] == "glyph").count();
    assert!(glyph_count >= 7);
}

#[test]
fn measure_scales_bounding_box_by_font_size() {
    let mut tex = TutorTex::new();
    let unit = tex.measure(r"\frac{a}{b}", true, 1.0);
    let scaled = tex.measure(r"\frac{a}{b}", true, 24.0);
    assert_eq!(unit.len(), 4);
    assert!((scaled[0] - unit[0] * 24.0).abs() < 1e-9);
    assert!((scaled[3] - unit[3] * 24.0).abs() < 1e-9);
}

#[test]
fn invalid_tex_returns_error_without_panicking() {
    let mut tex = TutorTex::new();
    let raw = tex.layout(r"\frac{a", true);
    let parsed: Value = serde_json::from_str(&raw).unwrap();
    assert!(!tex.valid());
    assert_eq!(parsed["valid"], json!(false));
    assert_eq!(tex.primitive_count(), 0);
    assert!(!tex.last_error().is_empty());
}

#[test]
fn layout_data_returns_structured_primitives_and_errors() {
    let tex = TutorTex::new();
    let ok = tex.layout_data(r"\frac{a}{b}", true);
    assert!(ok.valid);
    assert!(ok.error.is_none());
    assert!(
        ok.items
            .iter()
            .any(|it| it.kind == "line" || it.kind == "rect")
    );

    let err = tex.layout_data(r"\frac{a", true);
    assert!(!err.valid);
    assert!(err.error.is_some());
    assert!(err.items.is_empty());
}

#[test]
fn vec_accent_is_positioned_above_base_glyph_in_y_down_space() {
    let compiled = compile_formula(r"\vec A", true);
    assert!(compiled.layout.valid);
    let base_a = compiled
        .layout
        .items
        .iter()
        .find(|it| it.kind == "glyph" && it.text.as_deref() == Some("A"))
        .expect("must contain base glyph A");
    let accent = compiled
        .layout
        .items
        .iter()
        .find(|it| it.text.as_deref() != Some("A"))
        .expect("must contain vector accent item");
    assert!(
        accent.y < base_a.y,
        "Y-down contract violated: vec accent y={} must be above base A y={}",
        accent.y,
        base_a.y
    );
}

#[test]
fn fraction_and_sqrt_items_stay_within_y_down_bounding_box() {
    for expr in [r"\frac{a+b}{c+d}", r"\sqrt{x^2+y^2}"] {
        let compiled = compile_formula(expr, true);
        assert!(compiled.layout.valid, "failed for {expr}");
        assert!(compiled.layout.total_height > 1.0);
        for item in &compiled.layout.items {
            assert!(
                item.y >= -0.5 && item.y <= compiled.layout.total_height + 0.5,
                "item y={} out of Y-down box [0, {}] for {expr}",
                item.y,
                compiled.layout.total_height
            );
        }
        assert!(compiled.pixel_height(20.0) > compiled.layout.total_height as f32 * 20.0);
    }
}

#[test]
fn compile_formula_extracts_non_overlapping_part_boxes() {
    let compiled = compile_formula(
        r"\span{vec}{\vec A}\text{：位移向量}\qquad\span{size}{A}\text{：位移大小}",
        true,
    );
    assert!(compiled.layout.valid);
    assert_eq!(compiled.parts.len(), 2);
    assert_eq!(compiled.parts[0].name, "vec");
    assert_eq!(compiled.parts[1].name, "size");
    assert!(compiled.parts[0].width > 0.0);
    assert!(compiled.parts[1].width > 0.0);
    assert!(
        compiled.parts[0].x + compiled.parts[0].width < compiled.parts[1].x,
        "expected part `vec` ({:?}) to sit strictly left of `size` ({:?})",
        compiled.parts[0],
        compiled.parts[1]
    );
}
