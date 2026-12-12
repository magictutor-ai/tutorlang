use std::cell::RefCell;
use std::rc::Rc;

use nsh_base::input;
use nsh_core::{Bounds, Points, prelude::*};
use tutorlang::GateKind;

use crate::color::rgba_hex;
use crate::document;
use crate::icons::{PlayerIcon, render_icon};
use crate::reader::ActiveBlockDirection;
use crate::reader_state::{PlaybackMode, PlayerState, ScrollFollowMode, StudyMode, format_time_ms};

fn button() -> View {
    view().role(AccessibilityRole::Button).cursor_pointer()
}

pub const PLAYBACK_RATES: [f64; 5] = [0.75, 1.0, 1.25, 1.5, 2.0];

/// 顶部极简模式栏：有外部标题时轻量化显示，右侧仅保留「课堂模式」开关（文档默认全高渲染，不再需要展开全文开关）。
pub fn build_top_header_bar<FToggleClassroom, FLight>(
    title: Prop<SharedString>,
    study_mode: Signal<StudyMode>,
    on_toggle_classroom: FToggleClassroom,
    is_light: FLight,
) -> View
where
    FToggleClassroom: Fn() + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    view()
        .test_id("tutor-top-header")
        .flex_row()
        .items_center()
        .justify_between()
        .px_4()
        .py(px(6.0))
        .border_b_1()
        .border_color(move || {
            if is_light() {
                rgba_hex(0xf1f5f9, 1.0)
            } else {
                rgba_hex(0x1e293b, 0.8)
            }
        })
        .bg(move || {
            if is_light() {
                rgba_hex(0xf8fafc, 0.96)
            } else {
                rgba_hex(0x020617, 0.96)
            }
        })
        .child(
            text(move || {
                let t = title.get();
                if t.trim().is_empty() {
                    SharedString::from("")
                } else {
                    t
                }
            })
            .text_size(px(12.0))
            .font_weight(FontWeight::MEDIUM)
            .text_color(move || {
                if is_light() {
                    rgba_hex(0x64748b, 1.0)
                } else {
                    rgba_hex(0x94a3b8, 1.0)
                }
            }),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap(px(2.0))
                .p(px(2.0))
                .rounded(px(8.0))
                .bg(move || {
                    if is_light() {
                        rgba_hex(0xe2e8f0, 0.55)
                    } else {
                        rgba_hex(0x1e293b, 0.85)
                    }
                })
                .child(
                    button()
                        .test_id("btn-toggle-classroom")
                        .flex_row()
                        .items_center()
                        .gap(px(5.0))
                        .px(px(9.0))
                        .py(px(4.0))
                        .rounded(px(6.0))
                        .bg(move || {
                            if study_mode.get() == StudyMode::Classroom {
                                if is_light() {
                                    rgba_hex(0xffffff, 1.0)
                                } else {
                                    rgba_hex(0x0f172a, 1.0)
                                }
                            } else {
                                rgba_hex(0x000000, 0.0)
                            }
                        })
                        .on_press(on_toggle_classroom)
                        .child(render_icon(
                            || PlayerIcon::Presentation,
                            13.0,
                            move || {
                                if study_mode.get() == StudyMode::Classroom {
                                    rgba_hex(0x0284c7, 1.0)
                                } else if is_light() {
                                    rgba_hex(0x64748b, 1.0)
                                } else {
                                    rgba_hex(0x94a3b8, 1.0)
                                }
                            },
                        ))
                        .child(
                            text("课堂模式")
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(move || {
                                    if study_mode.get() == StudyMode::Classroom {
                                        if is_light() {
                                            rgba_hex(0x0f172a, 1.0)
                                        } else {
                                            rgba_hex(0xf8fafc, 1.0)
                                        }
                                    } else if is_light() {
                                        rgba_hex(0x64748b, 1.0)
                                    } else {
                                        rgba_hex(0x94a3b8, 1.0)
                                    }
                                }),
                        ),
                ),
        )
}

pub struct FloatingOverlayDeps<FSolve, FRestore, FReturn, FPauseGate, FSkipGate, FLight>
where
    FSolve: Fn(u32, String) + Clone + 'static,
    FRestore: Fn() + Clone + 'static,
    FReturn: Fn() + Clone + 'static,
    FPauseGate: Fn() + Clone + 'static,
    FSkipGate: Fn(u32) + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    pub state: Rc<RefCell<PlayerState>>,
    pub time_ms: Signal<f64>,
    pub gate_version: Signal<u32>,
    pub source_version: Signal<u32>,
    pub ui_version: Signal<u32>,
    pub scroll_mode: Signal<ScrollFollowMode>,
    pub offscreen_dir: Signal<Option<ActiveBlockDirection>>,
    pub study_mode: Signal<StudyMode>,
    pub gate_input_text: Signal<String>,
    pub solve_gate: FSolve,
    pub on_restore_and_resume: FRestore,
    pub on_return_to_current: FReturn,
    pub on_pause_after_gate: FPauseGate,
    pub on_skip_gate: FSkipGate,
    pub is_light: FLight,
}

pub fn build_gate_and_captions_overlay<FSolve, FRestore, FReturn, FPauseGate, FSkipGate, FLight>(
    deps: FloatingOverlayDeps<FSolve, FRestore, FReturn, FPauseGate, FSkipGate, FLight>,
) -> impl IntoElement
where
    FSolve: Fn(u32, String) + Clone + 'static,
    FRestore: Fn() + Clone + 'static,
    FReturn: Fn() + Clone + 'static,
    FPauseGate: Fn() + Clone + 'static,
    FSkipGate: Fn(u32) + Clone + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    let FloatingOverlayDeps {
        state,
        time_ms,
        gate_version,
        source_version,
        ui_version,
        scroll_mode,
        offscreen_dir,
        study_mode,
        gate_input_text,
        solve_gate,
        on_restore_and_resume,
        on_return_to_current,
        on_pause_after_gate,
        on_skip_gate,
        is_light,
    } = deps;

    let return_hovered = signal(false);

    // 浮层完整派生快照：仅当门禁序号、播放模式或 toast 真正变化时才触发 dynamic 重建。
    #[derive(Clone, PartialEq)]
    struct OverlaySnapKey {
        blocked_gate_seq: Option<u32>,
        pb_mode: PlaybackMode,
        toast_msg: Option<String>,
    }
    let state_overlay_key = state.clone();
    let overlay_key = computed(move || {
        let cur_t = time_ms.get();
        let _u = ui_version.get();
        let _g = gate_version.get();
        let _s = source_version.get();
        let st = state_overlay_key.borrow();
        let now_wall = nsh_core::time::unix_ms();
        let frame = st.timeline.evaluate_at(cur_t);
        let blocked_gate_seq = frame.blocked_by_gate.as_ref().map(|g| g.seq);
        let pb_mode = st.playback_mode.clone();
        let toast_msg = st.active_toast(now_wall).map(|s| s.to_owned());
        OverlaySnapKey {
            blocked_gate_seq,
            pb_mode,
            toast_msg,
        }
    });

    dynamic(move || {
        let snap = overlay_key.get();
        let cur_t = time_ms.get_untracked();
        let cur_scroll_mode = scroll_mode.get();
        let cur_study_mode = study_mode.get();
        let light = is_light();
        let now_wall = nsh_core::time::unix_ms();

        // 浅色主题采用清透纸感白底 + 极细灰边，深色主题采用暗色玻璃态
        let pill_bg = if light {
            rgba_hex(0xffffff, 0.96)
        } else {
            rgba_hex(0x0f172a, 0.94)
        };
        let pill_border = if light {
            rgba_hex(0xe2e8f0, 1.0)
        } else {
            rgba_hex(0x334155, 1.0)
        };
        let pill_ink = if light {
            rgba_hex(0x0f172a, 1.0)
        } else {
            rgba_hex(0xf8fafc, 1.0)
        };
        let pill_muted = if light {
            rgba_hex(0x475569, 1.0)
        } else {
            rgba_hex(0x94a3b8, 1.0)
        };
        let ghost_bg = if light {
            rgba_hex(0xf1f5f9, 0.9)
        } else {
            rgba_hex(0x1e293b, 0.9)
        };

        let frame = state.borrow().timeline.evaluate_at(cur_t);
        let OverlaySnapKey {
            pb_mode, toast_msg, ..
        } = snap;
        let slot_bottom = px(12.0);

        // 顶部轻提示（1.5s–2s 自动消失）
        let toast_node = toast_msg.map(|msg| {
            view()
                .test_id("player-toast-notice")
                .absolute()
                .top(px(10.0))
                .left(px(14.0))
                .right(px(14.0))
                .items_center()
                .child(
                    view()
                        .px_3()
                        .py(px(5.0))
                        .rounded(px(999.0))
                        .bg(pill_bg)
                        .border_1()
                        .border_color(pill_border)
                        .child(
                            text(msg)
                                .text_size(px(12.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(pill_ink),
                        ),
                )
        });

        // 仅在门禁等待态展示引导条；探索态“继续讲解”已合入底栏播放键
        let floating_slot: Option<View> = match pb_mode {
            PlaybackMode::WaitingAtGate {
                seq,
                attempts,
                entered_wall_ms,
                solved_at_wall_ms,
                pause_after_solve,
                ..
            } if solved_at_wall_ms.is_some() => {
                let restore = on_restore_and_resume.clone();
                let pause_here = on_pause_after_gate.clone();
                let mut row = view()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .px_3()
                    .py(px(6.0))
                    .rounded(px(999.0))
                    .border_1()
                    .border_color(rgba_hex(0x22c55e, 0.45))
                    .bg(pill_bg)
                    .child(render_icon(
                        || PlayerIcon::Check,
                        14.0,
                        || rgba_hex(0x16a34a, 1.0),
                    ))
                    .child(
                        text("已达成")
                            .text_size(px(12.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(rgba_hex(0x16a34a, 1.0)),
                    )
                    .child(
                        button()
                            .test_id("gate-solved-continue")
                            .px_3()
                            .py(px(4.0))
                            .rounded(px(999.0))
                            .bg(rgba_hex(0x16a34a, 1.0))
                            .on_press(restore)
                            .child(text("立即继续").text_size(px(12.0)).text_color(white())),
                    );
                if !pause_after_solve && cur_study_mode == StudyMode::SelfStudy {
                    row = row.child(
                        button()
                            .test_id("gate-solved-stay")
                            .px_2()
                            .py(px(4.0))
                            .rounded(px(999.0))
                            .on_press(pause_here)
                            .child(text("先停一下").text_size(px(11.5)).text_color(pill_muted)),
                    );
                }
                let _ = (seq, attempts, entered_wall_ms);
                Some(
                    view()
                        .test_id("gate-overlay")
                        .absolute()
                        .bottom(slot_bottom)
                        .left(px(14.0))
                        .right(px(14.0))
                        .items_center()
                        .child(row),
                )
            }
            _ if frame.blocked_by_gate.is_some() => {
                let gate = frame.blocked_by_gate.unwrap();
                let seq = gate.seq;
                let (attempts, idle_ms) = match &pb_mode {
                    PlaybackMode::WaitingAtGate {
                        attempts,
                        entered_wall_ms,
                        ..
                    } => (*attempts, (now_wall - *entered_wall_ms).max(0.0)),
                    _ => (0, 0.0),
                };
                let highlight_escape =
                    cur_study_mode == StudyMode::Classroom || attempts >= 3 || idle_ms >= 15000.0;
                let solve_for_drag = solve_gate.clone();
                let solve_for_input = solve_gate.clone();
                let skip_cb = on_skip_gate.clone();
                let go_gate = on_return_to_current.clone();

                let gate_body = match gate.kind {
                    GateKind::Drag | GateKind::Expect => {
                        let mut actions = view().flex_row().items_center().gap_2();
                        if cur_scroll_mode == ScrollFollowMode::Detached {
                            actions = actions.child(
                                button()
                                    .test_id("gate-goto-board")
                                    .flex_row()
                                    .items_center()
                                    .gap(px(4.0))
                                    .px_3()
                                    .py(px(5.0))
                                    .rounded(px(999.0))
                                    .bg(rgba_hex(0x0284c7, 1.0))
                                    .on_press(go_gate)
                                    .child(render_icon(|| PlayerIcon::ArrowDown, 13.0, || white()))
                                    .child(
                                        text("前往操作").text_size(px(12.0)).text_color(white()),
                                    ),
                            );
                        }
                        actions = actions.child(
                            button()
                                .test_id("gate-continue")
                                .px_3()
                                .py(px(5.0))
                                .rounded(px(999.0))
                                .bg(if highlight_escape {
                                    rgba_hex(0x0284c7, 1.0)
                                } else {
                                    ghost_bg
                                })
                                .on_press(move || skip_cb(seq))
                                .child(
                                    text(if highlight_escape {
                                        "演示一遍并继续"
                                    } else {
                                        "演示跳过"
                                    })
                                    .text_size(px(11.5))
                                    .text_color(
                                        if highlight_escape {
                                            white()
                                        } else {
                                            pill_muted
                                        },
                                    ),
                                ),
                        );
                        let _ = solve_for_drag;
                        actions.into_element()
                    }
                    GateKind::Choice => view()
                        .flex_row()
                        .flex_wrap()
                        .gap_2()
                        .justify_center()
                        .children(gate.options.into_iter().map(|opt| {
                            let opt_label = opt.clone();
                            let opt_val = opt.clone();
                            let solve_choice = solve_gate.clone();
                            button()
                                .test_id(&format!("gate-choice-{opt_label}"))
                                .px_3()
                                .py_1()
                                .rounded(px(8.0))
                                .bg(rgba_hex(0x0284c7, 1.0))
                                .on_press(move || solve_choice(seq, opt_val.clone()))
                                .child(text(opt_label).text_size(px(12.0)).text_color(white()))
                        }))
                        .into_element(),
                    GateKind::Input => view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            input()
                                .test_id("gate-input")
                                .w(px(180.0))
                                .px_2()
                                .py_1()
                                .rounded(px(8.0))
                                .border_1()
                                .border_color(pill_border)
                                .bg(ghost_bg)
                                .text_color(pill_ink)
                                .value(move || gate_input_text.get())
                                .placeholder("输入答案...")
                                .on_change(move |val: &str| gate_input_text.set(val.to_owned())),
                        )
                        .child(
                            button()
                                .test_id("gate-input-submit")
                                .px_3()
                                .py_1()
                                .rounded(px(8.0))
                                .bg(rgba_hex(0x0284c7, 1.0))
                                .on_press(move || {
                                    let ans = gate_input_text.get_untracked();
                                    gate_input_text.set(String::new());
                                    solve_for_input(seq, ans);
                                })
                                .child(text("提交").text_size(px(12.0)).text_color(white())),
                        )
                        .into_element(),
                };

                Some(
                    view()
                        .test_id("gate-overlay")
                        .absolute()
                        .bottom(slot_bottom)
                        .left(px(14.0))
                        .right(px(14.0))
                        .items_center()
                        .child(
                            view()
                                .max_w(px(620.0))
                                .px_4()
                                .py_2()
                                .rounded(px(14.0))
                                .border_1()
                                .border_color(pill_border)
                                .bg(pill_bg)
                                .items_center()
                                .gap_2()
                                .child(
                                    text(gate.prompt)
                                        .text_size(px(13.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(pill_ink),
                                )
                                .child(gate_body),
                        ),
                )
            }
            _ => None,
        };

        // 纯几何离屏方向回跳圆钮（左侧与字幕垂直居中对齐；平时纯图标，hover 时显示轻提示）
        let cur_offscreen = offscreen_dir.get();
        let show_return_circle = floating_slot.is_none() && cur_offscreen.is_some();
        let return_circle_node = cur_offscreen.filter(|_| show_return_circle).map(|dir| {
            let ret = on_return_to_current.clone();
            let icon_kind = match dir {
                ActiveBlockDirection::Above => PlayerIcon::ArrowUp,
                ActiveBlockDirection::Below => PlayerIcon::ArrowDown,
            };
            let (tip_label, is_rtl) = {
                let r = state.borrow();
                let blocks = document::build_document_blocks(&r.world, &r.timeline);
                let rtl = document::detect_rtl_document(&blocks);
                let markers = document::extract_timeline_markers(&r.world, &r.timeline);
                let label = document::chapter_at_time(&markers.chapters, time_ms.get_untracked())
                    .map(|ch| {
                        let clean = document::strip_chapter_number_prefix(&ch.title);
                        let short: String = clean.chars().take(16).collect();
                        let ellipsis = if clean.chars().count() > 16 {
                            "…"
                        } else {
                            ""
                        };
                        format!("回到 {} {}{}", ch.label, short, ellipsis)
                    })
                    .unwrap_or_else(|| "回到正在讲".to_owned());
                (label, rtl)
            };
            let accent = if light {
                rgba_hex(0x3a85f7, 1.0)
            } else {
                rgba_hex(0x63a2ff, 1.0)
            };
            let mut circle_btn = button()
                .test_id("detached-return-pill")
                .absolute()
                .bottom(px(12.0))
                .w(px(32.0))
                .h(px(32.0))
                .rounded(px(999.0))
                .items_center()
                .justify_center()
                .border_1()
                .border_color(move || {
                    if return_hovered.get() {
                        if light {
                            rgba_hex(0x3a85f7, 0.58)
                        } else {
                            rgba_hex(0x63a2ff, 0.65)
                        }
                    } else if light {
                        rgba_hex(0x3a85f7, 0.30)
                    } else {
                        rgba_hex(0x63a2ff, 0.36)
                    }
                })
                .bg(move || {
                    if return_hovered.get() {
                        if light {
                            rgba_hex(0xf0f0f0, 0.98)
                        } else {
                            rgba_hex(0x1e2128, 0.96)
                        }
                    } else if light {
                        rgba_hex(0xf8f8f8, 0.95)
                    } else {
                        rgba_hex(0x181a20, 0.92)
                    }
                })
                .on_mouse_enter(move |_: &MouseEvent| return_hovered.set(true))
                .on_mouse_leave(move |_: &MouseEvent| return_hovered.set(false))
                .on_press(move || {
                    return_hovered.set(false);
                    ret();
                })
                .child(render_icon(move || icon_kind, 15.0, move || accent));
            circle_btn = if is_rtl {
                circle_btn.right(px(16.0))
            } else {
                circle_btn.left(px(16.0))
            };

            let hover_tip = when(
                move || return_hovered.get(),
                move || {
                    let tip_text = tip_label.clone();
                    let mut tip_box = view()
                        .test_id("return-circle-tooltip")
                        .absolute()
                        .bottom(px(50.0))
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(px(8.0))
                        .border_1()
                        .border_color(pill_border)
                        .bg(pill_bg)
                        .pointer_events(PointerEvents::None)
                        .child(
                            text(tip_text)
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(pill_ink),
                        );
                    tip_box = if is_rtl {
                        tip_box.right(px(16.0))
                    } else {
                        tip_box.left(px(16.0))
                    };
                    tip_box
                },
            );

            view()
                .absolute()
                .inset_0()
                .pointer_events(PointerEvents::BoxNone)
                .child(hover_tip)
                .child(circle_btn)
        });

        view()
            .absolute()
            .inset_0()
            .overflow_hidden()
            .pointer_events(PointerEvents::BoxNone)
            .child(toast_node)
            .child(floating_slot)
            .child(return_circle_node)
            .into_element()
    })
}

pub fn build_diag_banner(
    state: Rc<RefCell<PlayerState>>,
    source_version: Signal<u32>,
) -> impl IntoElement {
    dynamic(move || {
        let _s = source_version.get();
        let msg = state
            .borrow()
            .diagnostics
            .first()
            .map(|d| d.message.clone());
        if let Some(err_text) = msg {
            view()
                .test_id("tutor-diagnostics-banner")
                .px_3()
                .py_2()
                .bg(rgba_hex(0xfef2f2, 1.0))
                .border_b_1()
                .border_color(rgba_hex(0xfecaca, 1.0))
                .child(
                    text(err_text)
                        .text_size(px(12.0))
                        .text_color(rgba_hex(0xb91c1c, 1.0)),
                )
                .into_element()
        } else {
            view().into_element()
        }
    })
}

pub struct ControlsBarDeps<FSeek, FToggle, FJump, FRate, FLight>
where
    FSeek: Fn(f64) + Clone + 'static,
    FToggle: Fn() + Clone + 'static,
    FJump: Fn(isize) + Clone + 'static,
    FRate: Fn() + Copy + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    pub state: Rc<RefCell<PlayerState>>,
    pub time_ms: Signal<f64>,
    pub playing: Signal<bool>,
    pub rate_idx: Signal<usize>,
    pub muted: Signal<bool>,
    pub track_width: Signal<f32>,
    pub gate_version: Signal<u32>,
    pub source_version: Signal<u32>,
    pub ui_version: Signal<u32>,
    pub seek_ms: FSeek,
    pub toggle_play: FToggle,
    pub jump_beat: FJump,
    pub cycle_rate: FRate,
    pub is_light: FLight,
}

pub fn build_controls_bar<FSeek, FToggle, FJump, FRate, FLight>(
    deps: ControlsBarDeps<FSeek, FToggle, FJump, FRate, FLight>,
) -> View
where
    FSeek: Fn(f64) + Clone + 'static,
    FToggle: Fn() + Clone + 'static,
    FJump: Fn(isize) + Clone + 'static,
    FRate: Fn() + Copy + 'static,
    FLight: Fn() -> bool + Copy + 'static,
{
    let ControlsBarDeps {
        state,
        time_ms,
        playing,
        rate_idx,
        muted,
        track_width,
        gate_version,
        source_version,
        ui_version,
        seek_ms,
        toggle_play,
        jump_beat,
        cycle_rate,
        is_light,
    } = deps;

    let st_press = state.clone();
    let st_move = state.clone();
    let st_paint = state.clone();
    let st_hover = state.clone();
    let st_play_btn = state.clone();
    let st_clock = state;
    let seek_grant = seek_ms.clone();
    let seek_drag = seek_ms;
    let jump_prev = jump_beat.clone();
    let jump_next = jump_beat;
    let toggle_for_pause = toggle_play.clone();
    let toggle_for_play = toggle_play;

    // 导演时间轴悬停与拖拽 scrub 状态
    let hover_frac: Signal<Option<f32>> = signal(None);
    let scrubbing: Signal<bool> = signal(false);

    // 悬浮 Popover 预览（绝对定位浮于时间轴上方，绝不撑高工具栏）
    let hover_popover = when(
        move || hover_frac.get().is_some(),
        move || {
            let st_tip = st_hover.clone();
            view()
                .absolute()
                .bottom(px(26.0))
                .left(move || {
                    let w = track_width.get().max(1.0);
                    let f = hover_frac.get().unwrap_or(0.0);
                    // 跟随鼠标横坐标并夹紧在左右边界内（预留 ~210px 气泡宽度）
                    let raw_x = 12.0 + w * f - 105.0;
                    px(raw_x.clamp(12.0, (w - 200.0).max(12.0)))
                })
                .pointer_events(PointerEvents::None)
                .px(px(10.0))
                .py(px(4.0))
                .rounded(px(8.0))
                .border_1()
                .border_color(move || {
                    if is_light() {
                        rgba_hex(0xcbd5e1, 0.9)
                    } else {
                        rgba_hex(0x334155, 0.95)
                    }
                })
                .bg(move || {
                    if is_light() {
                        rgba_hex(0xffffff, 0.98)
                    } else {
                        rgba_hex(0x0f172a, 0.98)
                    }
                })
                .shadow_sm()
                .child(
                    text(move || {
                        let _s = source_version.get();
                        let Some(frac) = hover_frac.get() else {
                            return String::new();
                        };
                        let r = st_tip.borrow();
                        let markers = document::extract_timeline_markers(&r.world, &r.timeline);
                        let target_ms = (frac as f64) * markers.total_ms;
                        let time_str = format_time_ms(target_ms);
                        if let Some(ch) = document::chapter_at_time(&markers.chapters, target_ms) {
                            let clean = document::strip_chapter_number_prefix(&ch.title);
                            format!("{} {} · {}", ch.label, clean, time_str)
                        } else {
                            time_str
                        }
                    })
                    .tabular_nums()
                    .text_size(px(11.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(move || {
                        if is_light() {
                            rgba_hex(0x0f172a, 1.0)
                        } else {
                            rgba_hex(0xf1f5f9, 1.0)
                        }
                    }),
                )
        },
    );

    // 导演时间轴：含 §1–§N 章节刻度、v.to 动效菱形点、悬停 Popover 预览与连续拖拽 scrub
    view()
        .bg(move || {
            if is_light() {
                rgba_hex(0xffffff, 1.0)
            } else {
                rgba_hex(0x0f172a, 1.0)
            }
        })
        .border_t_1()
        .border_color(move || {
            if is_light() {
                rgba_hex(0xe2e8f0, 0.9)
            } else {
                rgba_hex(0x1e293b, 0.9)
            }
        })
        .child(
            view()
                .test_id("tutor-progress-track")
                .h(px(22.0))
                .px_3()
                .justify_center()
                .cursor_pointer()
                .child(hover_popover)
                .on_layout(move |b: &Bounds<Points>| {
                    let inner_w = (b.size.width.0 - 24.0).max(1.0);
                    track_width.set(inner_w);
                })
                .on_mouse_move(move |e: &MouseEvent| {
                    let w = track_width.get_untracked().max(1.0);
                    let frac = ((e.position.x.0 - 12.0) / w).clamp(0.0, 1.0);
                    hover_frac.set(Some(frac));
                })
                .on_mouse_leave(move |_: &MouseEvent| {
                    if !scrubbing.get_untracked() {
                        hover_frac.set(None);
                    }
                })
                .claim_leaf_touches_always()
                .on_responder_grant({
                    let st_press = st_press.clone();
                    move |e: &ResponderEvent| {
                        scrubbing.set(true);
                        let w = track_width.get_untracked().max(1.0);
                        let frac = ((e.location.x.0 - 12.0) / w).clamp(0.0, 1.0);
                        hover_frac.set(Some(frac));
                        let total = {
                            let mut st = st_press.borrow_mut();
                            let ep = st.interaction_epoch;
                            st.active_drag_epoch = Some(ep);
                            st.timeline.total_duration_ms().max(1000.0)
                        };
                        seek_grant((frac as f64) * total);
                    }
                })
                .on_responder_move(move |e: &ResponderEvent| {
                    if !scrubbing.get_untracked() {
                        return;
                    }
                    let total = {
                        let st = st_move.borrow();
                        if st.active_drag_epoch != Some(st.interaction_epoch) {
                            scrubbing.set(false);
                            hover_frac.set(None);
                            return;
                        }
                        st.timeline.total_duration_ms().max(1000.0)
                    };
                    let w = track_width.get_untracked().max(1.0);
                    let frac = ((e.location.x.0 - 12.0) / w).clamp(0.0, 1.0);
                    hover_frac.set(Some(frac));
                    seek_drag((frac as f64) * total);
                })
                .on_responder_release(move |_: &ResponderEvent| {
                    scrubbing.set(false);
                    hover_frac.set(None);
                })
                .on_responder_terminate(move |_: &ResponderEvent| {
                    scrubbing.set(false);
                    hover_frac.set(None);
                })
                .child(
                    canvas(move || {
                        let _g = gate_version.get();
                        let _s = source_version.get();
                        let cur_ms = time_ms.get();
                        let h_frac = hover_frac.get();
                        let light = is_light();

                        let w = track_width.get().max(1.0);
                        let h = 22.0_f32;
                        let cy = h * 0.5;
                        let track_h = if h_frac.is_some() { 5.0_f32 } else { 3.5_f32 };

                        let r = st_paint.borrow();
                        let markers = document::extract_timeline_markers(&r.world, &r.timeline);
                        drop(r);

                        let frac = (cur_ms / markers.total_ms).clamp(0.0, 1.0) as f32;
                        let rect_b = |x: f32, y: f32, rw: f32, rh: f32| {
                            Bounds::new(Point::new(px(x), px(y)), Size::new(px(rw), px(rh)))
                        };
                        let mut p = Painter::new();

                        // 1. 轨道底条
                        let track_bg = if light {
                            rgba_hex(0xe2e8f0, 1.0)
                        } else {
                            rgba_hex(0x334155, 1.0)
                        };
                        p = p
                            .fill_color(track_bg)
                            .begin_path()
                            .rect(rect_b(0.0, cy - track_h * 0.5, w, track_h))
                            .fill();

                        // 2. 已播放进度条
                        let fill_w = (w * frac).max(0.0);
                        if fill_w > 0.5 {
                            p = p
                                .fill_color(rgba_hex(0x3a85f7, 1.0))
                                .begin_path()
                                .rect(rect_b(0.0, cy - track_h * 0.5, fill_w, track_h))
                                .fill();
                        }

                        // 3. 章节分割刻度（§1..§N）
                        for ch in &markers.chapters {
                            let x = w * ch.frac;
                            let passed = ch.start_ms <= cur_ms + 1.0;
                            let tick_col = if passed {
                                if light {
                                    rgba_hex(0x0369a1, 0.92)
                                } else {
                                    rgba_hex(0x38bdf8, 0.95)
                                }
                            } else if light {
                                rgba_hex(0x94a3b8, 0.85)
                            } else {
                                rgba_hex(0x64748b, 0.85)
                            };
                            p = p
                                .fill_color(tick_col)
                                .begin_path()
                                .rect(rect_b(x - 1.0, cy - 5.5, 2.0, 11.0))
                                .fill();
                        }

                        // 4. v.to(...) 动效关键帧菱形点（◆）
                        for kf in &markers.keyframes {
                            let x = w * kf.frac;
                            let passed = kf.time_ms <= cur_ms + 1.0;
                            let col = if passed {
                                rgba_hex(0x3a85f7, 0.95)
                            } else {
                                rgba_hex(0xf59e0b, 0.92)
                            };
                            let d = 3.2_f32;
                            p = p
                                .fill_color(col)
                                .begin_path()
                                .move_to(x, cy - d)
                                .line_to(x + d, cy)
                                .line_to(x, cy + d)
                                .line_to(x - d, cy)
                                .close_path()
                                .fill();
                        }

                        // 5. 悬停准星线
                        if let Some(hf) = h_frac {
                            let hx = w * hf;
                            let hc = if light {
                                rgba_hex(0x0f172a, 0.45)
                            } else {
                                rgba_hex(0xf8fafc, 0.45)
                            };
                            p = p
                                .fill_color(hc)
                                .begin_path()
                                .rect(rect_b(hx - 0.75, 2.0, 1.5, h - 4.0))
                                .fill();
                        }

                        // 6. 播放头圆点
                        let px_x = (w * frac).clamp(6.0, (w - 6.0).max(6.0));
                        let pr = if h_frac.is_some() { 5.8_f32 } else { 4.6_f32 };
                        let ring_bg = if light {
                            rgba_hex(0xffffff, 1.0)
                        } else {
                            rgba_hex(0x0f172a, 1.0)
                        };
                        p = p
                            .fill_color(ring_bg)
                            .begin_path()
                            .arc(px_x, cy, pr + 1.5, 0.0, std::f32::consts::TAU)
                            .fill()
                            .fill_color(rgba_hex(0x0284c7, 1.0))
                            .begin_path()
                            .arc(px_x, cy, pr, 0.0, std::f32::consts::TAU)
                            .fill();
                        p
                    })
                    .h(px(22.0))
                    .w(relative(1.0))
                    // 轨道容器统一处理鼠标和拖动，绘制层的局部坐标不参与输入。
                    .pointer_events(PointerEvents::None),
                ),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .flex_wrap()
                .px_3()
                .pt(px(2.0))
                .pb(px(5.0))
                .gap_2()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            button()
                                .test_id("btn-prev")
                                .w(px(24.0))
                                .h(px(24.0))
                                .rounded(px(12.0))
                                .items_center()
                                .justify_center()
                                .label("上一句 / 重听本句")
                                .on_press(move || jump_prev(-1))
                                .child(render_icon(
                                    || PlayerIcon::Previous,
                                    14.0,
                                    move || {
                                        if is_light() {
                                            rgba_hex(0x334155, 1.0)
                                        } else {
                                            rgba_hex(0xcbd5e1, 1.0)
                                        }
                                    },
                                )),
                        )
                        .child(
                            when(
                                move || playing.get(),
                                move || {
                                    let toggle = toggle_for_pause.clone();
                                    button()
                                        .test_id("btn-pause")
                                        .w(px(26.0))
                                        .h(px(26.0))
                                        .rounded(px(13.0))
                                        .items_center()
                                        .justify_center()
                                        .bg(move || {
                                            if is_light() {
                                                rgba_hex(0xeff6ff, 1.0)
                                            } else {
                                                rgba_hex(0x1e293b, 1.0)
                                            }
                                        })
                                        .label("暂停")
                                        .on_press(toggle)
                                        .child(render_icon(
                                            || PlayerIcon::Pause,
                                            14.0,
                                            || rgba_hex(0x3a85f7, 1.0),
                                        ))
                                },
                            )
                            .otherwise(move || {
                                let toggle = toggle_for_play.clone();
                                let st_bg = st_play_btn.clone();
                                let st_icon = st_play_btn.clone();
                                let is_explore = move || {
                                    let _u = ui_version.get();
                                    matches!(
                                        st_bg.borrow().playback_mode,
                                        PlaybackMode::PausedForExplore { .. }
                                    )
                                };
                                let is_explore_icon = move || {
                                    let _u = ui_version.get();
                                    matches!(
                                        st_icon.borrow().playback_mode,
                                        PlaybackMode::PausedForExplore { .. }
                                    )
                                };
                                button()
                                    .test_id("btn-play")
                                    .w(px(26.0))
                                    .h(px(26.0))
                                    .rounded(px(13.0))
                                    .items_center()
                                    .justify_center()
                                    .bg(move || {
                                        if is_explore() {
                                            if is_light() {
                                                rgba_hex(0x3a85f7, 1.0)
                                            } else {
                                                rgba_hex(0x63a2ff, 1.0)
                                            }
                                        } else if is_light() {
                                            rgba_hex(0xeff6ff, 1.0)
                                        } else {
                                            rgba_hex(0x1e293b, 1.0)
                                        }
                                    })
                                    .label("播放")
                                    .on_press(toggle)
                                    .child(render_icon(
                                        || PlayerIcon::Play,
                                        14.0,
                                        move || {
                                            if is_explore_icon() {
                                                white()
                                            } else if is_light() {
                                                rgba_hex(0x3a85f7, 1.0)
                                            } else {
                                                rgba_hex(0x63a2ff, 1.0)
                                            }
                                        },
                                    ))
                            }),
                        )
                        .child(
                            button()
                                .test_id("btn-next")
                                .w(px(24.0))
                                .h(px(24.0))
                                .rounded(px(12.0))
                                .items_center()
                                .justify_center()
                                .label("下一段")
                                .on_press(move || jump_next(1))
                                .child(render_icon(
                                    || PlayerIcon::Next,
                                    14.0,
                                    move || {
                                        if is_light() {
                                            rgba_hex(0x334155, 1.0)
                                        } else {
                                            rgba_hex(0xcbd5e1, 1.0)
                                        }
                                    },
                                )),
                        )
                        .child(
                            text(move || {
                                let _g = gate_version.get();
                                let _s = source_version.get();
                                let total =
                                    st_clock.borrow().timeline.total_duration_ms().max(1000.0);
                                format!(
                                    "{} / {}",
                                    format_time_ms(time_ms.get()),
                                    format_time_ms(total)
                                )
                            })
                            .test_id("tutor-time-label")
                            .tabular_nums()
                            .text_size(px(12.0))
                            .text_color(move || {
                                if is_light() {
                                    rgba_hex(0x334155, 1.0)
                                } else {
                                    rgba_hex(0xcbd5e1, 1.0)
                                }
                            }),
                        ),
                )
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            button()
                                .test_id("btn-mute")
                                .w(px(28.0))
                                .h(px(28.0))
                                .rounded(px(14.0))
                                .items_center()
                                .justify_center()
                                .label(move || {
                                    SharedString::from(if muted.get() {
                                        "取消静音"
                                    } else {
                                        "静音"
                                    })
                                })
                                .on_press(move || muted.update(|m| *m = !*m))
                                .child(render_icon(
                                    move || {
                                        if muted.get() {
                                            PlayerIcon::VolumeOff
                                        } else {
                                            PlayerIcon::VolumeHigh
                                        }
                                    },
                                    16.0,
                                    move || {
                                        if muted.get() {
                                            rgba_hex(0xef4444, 1.0)
                                        } else if is_light() {
                                            rgba_hex(0x334155, 1.0)
                                        } else {
                                            rgba_hex(0xcbd5e1, 1.0)
                                        }
                                    },
                                )),
                        )
                        .child(
                            button()
                                .test_id("btn-rate")
                                .px_2()
                                .py_1()
                                .rounded(px(6.0))
                                .border_1()
                                .border_color(move || {
                                    if is_light() {
                                        rgba_hex(0xcbd5e1, 1.0)
                                    } else {
                                        rgba_hex(0x334155, 1.0)
                                    }
                                })
                                .bg(move || {
                                    if is_light() {
                                        rgba_hex(0xf8fafc, 1.0)
                                    } else {
                                        rgba_hex(0x1e293b, 1.0)
                                    }
                                })
                                .label("切换倍速")
                                .on_press(cycle_rate)
                                .child(
                                    text(move || format!("{}x", PLAYBACK_RATES[rate_idx.get()]))
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(move || {
                                            if is_light() {
                                                rgba_hex(0x0f172a, 1.0)
                                            } else {
                                                rgba_hex(0xe2e8f0, 1.0)
                                            }
                                        }),
                                ),
                        ),
                ),
        )
}
