use super::*;

#[test]
fn layout_separates_labels_with_the_same_anchor() {
    let viewport = MathViewport::from_body(
        CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 1200.0,
            height: 675.0,
        },
        [-6.0, 6.0, -4.0, 4.0],
    );
    let mut layout = GeometryLabels::new(viewport, false, None);
    let input = LabelRect {
        left: 100.0,
        top: 100.0,
        width: 80.0,
        height: 28.0,
    };
    let first = layout.place(input);
    let second = layout.place(input);
    assert_eq!((first.left, first.top), (input.left, input.top));
    assert!(!first.overlaps(second, 3.0));
}

#[test]
fn overlapping_labels_keep_candidate_order_at_different_viewport_scales() {
    let mut results = Vec::new();
    for scale in [1.0, 0.5333333333333333] {
        let viewport = MathViewport::from_body(
            CanvasRect {
                x: 13.0,
                y: 27.0,
                width: 1200.0 * scale,
                height: 675.0 * scale,
            },
            [-6.0, 6.0, -4.0, 4.0],
        );
        let mut layout = GeometryLabels::new(viewport, false, None);
        let start = layout.screen(150.0, 300.0);
        let base = layout.screen(424.0, 300.0);
        let head = [
            layout.screen(440.0, 300.0),
            layout.screen(424.0, 304.0),
            layout.screen(424.0, 296.0),
        ];
        for _ in 0..2 {
            layout.add_line(start, base, 2.0);
            layout.add_polygon(head.to_vec(), 0.0, true);
        }
        let anchor = LabelRect {
            left: 295.0,
            top: 268.0,
            width: 155.0,
            height: 28.0,
        };
        let first = layout.place(anchor);
        let second = layout.place(anchor);
        assert!(!first.overlaps(second, LABEL_GAP));
        assert!(first.left >= anchor.left && first.top <= anchor.top);
        results.push(((first.left, first.top), (second.left, second.top)));
    }
    assert_eq!(results[0], results[1]);
}

#[test]
fn label_placement_reserves_filled_shapes_and_fixed_text() {
    let viewport = MathViewport::from_body(
        CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 1200.0,
            height: 675.0,
        },
        [-6.0, 6.0, -4.0, 4.0],
    );
    let mut layout = GeometryLabels::new(viewport, false, None);
    let input = LabelRect {
        left: 134.0,
        top: 106.0,
        width: 24.0,
        height: 14.0,
    };
    let polygon = vec![(115.0, 90.0), (169.0, 90.0), (169.0, 124.0), (115.0, 124.0)];
    let fixed_text = LabelRect {
        left: 125.0,
        top: 60.0,
        width: 60.0,
        height: 25.0,
    };
    layout.add_polygon(polygon, 1.0, true);
    layout.occupied.push((fixed_text, None));

    let result = layout.place(input);
    assert_eq!(
        layout
            .polygons
            .iter()
            .filter(|shape| shape.intersects(input.probe(shape.half_width)))
            .count(),
        1
    );
    assert!(!layout.polygons[0].intersects(result.probe(layout.polygons[0].half_width)));
    assert!(!result.overlaps(fixed_text, 3.0));
}

#[test]
fn fitting_world_bounds_uses_the_whole_board_and_keeps_the_inverse() {
    let viewport = MathViewport::from_body(
        CanvasRect {
            x: 20.0,
            y: 10.0,
            width: 640.0,
            height: 360.0,
        },
        [-6.0, 6.0, -4.0, 4.0],
    );
    assert_eq!(viewport.to_screen(0.0, 4.0), (340.0, 10.0));
    assert_eq!(viewport.to_screen(0.0, -4.0), (340.0, 370.0));
    assert_eq!(viewport.to_world(421.0, 136.0), (1.8, 1.2));
    assert_eq!(axis_step(viewport.scale / viewport.style_scale()), 1.0);
}

#[test]
fn axis_labels_keep_integer_zeroes_and_fraction_precision() {
    assert_eq!(number_text(-20.0, 5), "-20");
    assert_eq!(number_text(0.0, 5), "0");
    assert_eq!(number_text(60.018, 2), "60.02");
}

#[test]
fn label_placement_avoids_axis_tick_numbers() {
    let viewport = MathViewport::from_body(
        CanvasRect {
            x: 0.0,
            y: 0.0,
            width: 640.0,
            height: 360.0,
        },
        [-6.0, 6.0, -4.0, 4.0],
    );
    let mut layout = GeometryLabels::new(viewport, true, None);
    let tick_count = layout.ticks.len();
    assert!(tick_count > 0);
    // 模拟位于 (-2.2, -0.5) 的点标签，初始锚点会压到 x 轴刻度 "-2"
    let (sx, sy) = viewport.to_screen(-2.2, -0.5);
    let (lx, ly) = layout.logical((sx, sy));
    let placed = layout.place(LabelRect {
        left: lx + 4.0,
        top: ly - 22.0,
        width: 110.0,
        height: 22.0,
    });
    for tick in &layout.ticks[..tick_count] {
        assert!(!placed.overlaps(*tick, LABEL_GAP));
    }
}
