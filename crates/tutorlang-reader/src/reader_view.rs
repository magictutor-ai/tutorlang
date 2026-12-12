use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use nsh_core::prelude::*;
use tutorlang::DocNodeKind;

use crate::color::rgba_hex;
use crate::document;
use crate::fonts::ensure_katex_fonts_registered;
use crate::narration::{Narration, Settings, Snapshot};
use crate::narration_bar::{
    ControlsBarDeps, FloatingOverlayDeps, PLAYBACK_RATES, build_controls_bar, build_diag_banner,
    build_gate_and_captions_overlay, build_top_header_bar,
};
use crate::reader::{
    ActiveBlockDirection, BoardTicks, ReaderDeps, ScrollMetrics, build_reader_view,
};
use crate::reader_state::{
    D2SpringTransition, PendingRestore, PlaybackMode, PlayerState, ScrollFollowMode, StudyMode,
    gate_auto_resume_delay_ms, restore_transition_ms,
};

/// `<TutorPlayer>` 属性。
#[derive(Clone, Debug, PartialEq, Props)]
pub struct TutorPlayerProps {
    /// TutorLang Starlark 超集源码。
    pub source: Prop<SharedString>,
    /// 课程或资料唯一标识。
    #[prop(default)]
    pub lesson_id: Prop<SharedString>,
    /// 课程标题（用于阅读器与摘录卡片）。
    #[prop(default)]
    pub title: Prop<SharedString>,
    /// 界面主题：`"light"` 或 `"dark"`。
    #[prop(default = "light".into())]
    pub theme: Prop<SharedString>,
    /// 初始静音状态。
    #[prop(default)]
    pub initial_muted: Prop<bool>,
    /// 宿主保存的正文滚动位置，单位为 pt，每次打开资料时恢复一次。
    #[prop(default)]
    pub initial_scroll_y: Prop<Option<f64>>,
    /// 外部请求聚焦并跳转的卡片/章节 id（与 `focus_nonce` 配合触发）。
    #[prop(default)]
    pub focus_card: Prop<Option<SharedString>>,
    /// 每次递增触发一次外部聚焦（即使 `focus_card` 与上次相同）。
    #[prop(default)]
    pub focus_nonce: Prop<u32>,
    /// 紧凑嵌入式模式（去掉外圈边距、圆角和边框，直接铺满父容器）。
    #[prop(default)]
    pub compact: Prop<bool>,
    /// 正文选区、光标和摘录入口由外层阅读视口管理。
    #[prop(default)]
    pub host_text_selection: Prop<bool>,
    /// 正文指针交互由宿主管理，播放器继续接收正文滚动。
    #[prop(default)]
    pub host_body_interaction: Prop<bool>,
    /// 宿主切工具、激活准模态或双指缩放时递增，幂等取消进行中的内部拖拽交互。
    #[prop(default)]
    pub cancel_interaction_nonce: Prop<u32>,
    /// 宿主已注入流式旁白。
    #[prop(default)]
    pub narration_enabled: Prop<bool>,
    /// 宿主可以在播放到句子边界前提供对齐。
    #[prop(default)]
    pub narration_aligned: Prop<bool>,
    /// 宿主提供的音频时钟与对齐快照。
    #[prop(default)]
    pub narration_snapshot: Prop<SharedString>,
}

/// 文档流中单个文本块的排版几何快照（供宿主统一静态阅读选区/高亮引擎使用）。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorTextBlockLayout {
    pub block_id: String,
    pub text: String,
    /// 标题级别（1..=6）；非标题文本块为 0。
    pub heading_level: u32,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub font_size: f64,
    pub line_height: f64,
    pub beat_start_ms: f64,
}

/// 由平台 `TextEngine` 真实排版产出的单个字形包围盒（相对文档内容列左上角，单位 pt）。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorGlyphBox {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

/// 文档流中非纯文本区域的几何语义分类（用于宿主摘录/选区命中）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PropEnum)]
pub enum TutorRegionKind {
    /// 2D/3D 可交互画板（支持 on_drag / 2D 平移 / 3D 旋转 / 显微镜）。
    InteractiveBoard,
    /// 静态视觉块（公式、静态图等，宿主默认可框选）。
    #[default]
    VisualBlock,
}

/// 相对文档内容列左上角的只读区域包围盒（单位 pt，与 `TutorTextBlockLayout` 同坐标系）。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorSurfaceRegion {
    pub region_id: String,
    pub kind: TutorRegionKind,
    /// 公式块的纯净 LaTeX 原文（交互画板留空）。
    pub tex: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// `.tutor` 视口与文档块实时布局快照（纯只读几何，不包含任何选区状态机）。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorLayoutSnapshot {
    pub viewport_width: f64,
    pub viewport_height: f64,
    pub content_top_y: f64,
    pub content_bottom_y: f64,
    pub content_height: f64,
    pub content_x: f64,
    pub content_width: f64,
    pub scroll_y: f64,
    pub ready: bool,
    pub blocks: Vec<TutorTextBlockLayout>,
    pub glyphs: Vec<TutorGlyphBox>,
    pub regions: Vec<TutorSurfaceRegion>,
    pub regions_rev: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TutorNormalizedRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TutorHitKind {
    OutsideContent,
    InteractiveBoard,
    TextGlyph,
    VisualBlock,
    EmptyBackground,
}

impl TutorLayoutSnapshot {
    pub fn doc_size(&self) -> [f64; 2] {
        [
            self.viewport_width.max(200.0),
            self.content_height.max(self.viewport_height).max(200.0),
        ]
    }

    pub fn viewport_local_to_norm(
        &self,
        lx: f64,
        ly: f64,
        scroll_y: f64,
        clamp_outside: bool,
    ) -> Option<[f64; 2]> {
        let [doc_w, doc_h] = self.doc_size();
        let top_y = self.content_top_y;
        let bottom_y = self.content_bottom_y;
        let eff_ly = if clamp_outside {
            let max_y = if bottom_y > top_y {
                (bottom_y - 1.0).max(top_y)
            } else {
                ly.max(top_y)
            };
            ly.clamp(top_y, max_y)
        } else if ly < top_y || (bottom_y > top_y && ly >= bottom_y) {
            return None;
        } else {
            ly
        };
        let nx = (lx / doc_w).clamp(0.0, 1.0);
        let ny = ((eff_ly - top_y + scroll_y) / doc_h).clamp(0.0, 1.0);
        Some([nx, ny])
    }

    pub fn normalized_glyphs(&self) -> Vec<(String, TutorNormalizedRect)> {
        let [doc_w, doc_h] = self.doc_size();
        let mut out = Vec::with_capacity(self.glyphs.len());
        for g in &self.glyphs {
            if g.w <= 0.1 || g.h <= 0.1 {
                continue;
            }
            let corners = [g.x, g.y, g.x + g.w, g.y + g.h];
            if !corners.iter().all(|v| v.is_finite()) {
                continue;
            }
            let left = (g.x / doc_w).clamp(0.0, 1.0);
            let top = (g.y / doc_h).clamp(0.0, 1.0);
            let right = (corners[2] / doc_w).clamp(0.0, 1.0);
            let bottom = (corners[3] / doc_h).clamp(0.0, 1.0);
            if right > left && bottom > top {
                out.push((
                    g.text.clone(),
                    TutorNormalizedRect {
                        x: left,
                        y: top,
                        w: right - left,
                        h: bottom - top,
                    },
                ));
            }
        }
        out
    }

    pub fn hit_test_local(&self, lx: f64, ly: f64, scroll_y: f64) -> TutorHitKind {
        let top_y = self.content_top_y;
        let bottom_y = self.content_bottom_y;
        if ly < top_y || (bottom_y > top_y && ly >= bottom_y) {
            return TutorHitKind::OutsideContent;
        }
        let doc_x = lx;
        let doc_y = ly - top_y + scroll_y;
        for region in &self.regions {
            if region.kind == TutorRegionKind::InteractiveBoard
                && doc_x >= region.x
                && doc_x <= region.x + region.width
                && doc_y >= region.y
                && doc_y <= region.y + region.height
            {
                return TutorHitKind::InteractiveBoard;
            }
        }
        if self.glyphs.iter().any(|g| {
            g.w > 0.1
                && g.h > 0.1
                && doc_x >= g.x
                && doc_x <= g.x + g.w
                && doc_y >= g.y
                && doc_y <= g.y + g.h
        }) {
            return TutorHitKind::TextGlyph;
        }
        for region in &self.regions {
            if region.kind == TutorRegionKind::VisualBlock
                && doc_x >= region.x
                && doc_x <= region.x + region.width
                && doc_y >= region.y
                && doc_y <= region.y + region.height
            {
                return TutorHitKind::VisualBlock;
            }
        }
        TutorHitKind::EmptyBackground
    }
}

/// 互动门禁被解开时的事件负载。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorGateEvent {
    pub seq: u32,
    pub answer: String,
}

/// 发给旁白宿主的请求和播控命令。
#[derive(Clone, Debug, Default, PartialEq, JsObject)]
pub struct TutorNarrationEvent {
    pub json: String,
}

/// `<TutorPlayer>` 对外发出的事件。
#[derive(Clone, Debug, PartialEq, Event)]
pub enum TutorPlayerEvent {
    Layout(TutorLayoutSnapshot),
    GateSolved(TutorGateEvent),
    /// 发出旁白合成、暂停、恢复或取消命令。
    Narration(TutorNarrationEvent),
}

/// 全原生竖向教材文档流播放器组件。
#[component]
pub fn TutorPlayer(props: TutorPlayerProps, cx: Scope<TutorPlayerEvent>) -> impl IntoElement {
    ensure_katex_fonts_registered();
    let source_prop = props.source;
    let title_prop = props.title;
    let theme_prop = props.theme;
    let initial_muted = props.initial_muted.get_untracked();
    let initial_scroll_y = props.initial_scroll_y;
    let focus_card_prop = props.focus_card;
    let focus_nonce_prop = props.focus_nonce;
    let compact = props.compact.get_untracked();
    let host_text_selection = props.host_text_selection.get_untracked();
    let host_body_interaction = props.host_body_interaction;
    let cancel_interaction_nonce = props.cancel_interaction_nonce;
    let narration_enabled = props.narration_enabled;
    let narration_aligned = props.narration_aligned;
    let narration_snapshot = props.narration_snapshot;

    let initial_state = PlayerState::from_source(&source_prop.get_untracked());
    let initial_expand_all = initial_state.expand_all;
    let state = Rc::new(RefCell::new(initial_state));

    let time_ms = signal(0.0_f64);
    let high_water_ms = signal(0.0_f64);
    let playing = signal(false);
    let expand_all = signal(initial_expand_all);
    let study_mode = signal(StudyMode::SelfStudy);
    let scroll_mode = signal(ScrollFollowMode::Following);
    let offscreen_dir = signal::<Option<ActiveBlockDirection>>(None);
    let rate_idx = signal(1usize);
    let muted = signal(initial_muted);
    let captions_pref = signal(true);
    let track_width = signal(720.0_f32);
    let gate_version = signal(0u32);
    let gate_input_text = signal(String::new());
    let source_version = signal(0u32);
    let ui_version = signal(0u32);
    let anim_probe = signal(0u32);
    let board_ticks = BoardTicks::new(anim_probe);
    let scroll_ref = element_ref();
    let scroll_metrics = Rc::new(RefCell::new(ScrollMetrics::default()));
    let last_gate_skip_press_ms = Rc::new(RefCell::new(0.0_f64));
    let last_wall_ms = Rc::new(RefCell::new(nsh_core::time::unix_ms()));
    let last_focus_nonce = Rc::new(RefCell::new(0u32));
    let seen_source = Rc::new(RefCell::new(source_prop.get_untracked()));
    let cdp_step_clock = Rc::new(std::cell::Cell::new((0usize, 25.0_f64, 100.0_f64)));
    let lesson_id_prop = props.lesson_id;
    let narration = Rc::new(RefCell::new(Narration::default()));
    let native_tts = Rc::new(crate::native_tts::NativeTts::new());
    cleanup({
        let native_tts = native_tts.clone();
        move || native_tts.stop()
    });
    let snapshot = Rc::new(RefCell::new(None::<Snapshot>));
    let send_narration = {
        let native_tts = native_tts.clone();
        move |command: Option<serde_json::Value>| {
            if let Some(command) = command {
                if narration_enabled.get_untracked() {
                    cx.emit(TutorPlayerEvent::Narration(TutorNarrationEvent {
                        json: command.to_string(),
                    }));
                } else if crate::native_tts::NativeTts::is_available() {
                    native_tts.handle_command(&command);
                }
            }
        }
    };
    {
        let snapshot = snapshot.clone();
        effect(move || {
            *snapshot.borrow_mut() = serde_json::from_str(&narration_snapshot.get()).ok();
        });
        let narration = narration.clone();
        let send_narration = send_narration.clone();
        effect(move || {
            let settings = Settings {
                playing: playing.get(),
                rate: PLAYBACK_RATES[rate_idx.get()],
                muted: muted.get(),
            };
            let enabled = narration_enabled.get() || crate::native_tts::NativeTts::is_available();
            let command = if enabled {
                narration.borrow_mut().control(settings)
            } else {
                narration.borrow_mut().reset()
            };
            send_narration(command);
        });
    }

    // 外部源码更新时重新编译课程并复位时间轴与双状态机
    {
        let state = state.clone();
        let seen_source = seen_source.clone();
        let narration = narration.clone();
        let send_narration = send_narration.clone();
        let scroll_metrics = scroll_metrics.clone();
        let board_ticks_reload = board_ticks.clone();
        effect(move || {
            let next_src = source_prop.get();
            if *seen_source.borrow() == next_src {
                return;
            }
            *seen_source.borrow_mut() = next_src.clone();
            send_narration(narration.borrow_mut().reset());
            let next_expand = {
                let mut r = state.borrow_mut();
                r.reload_source(&next_src);
                r.expand_all
            };
            let mut m = scroll_metrics.borrow_mut();
            m.block_rects.clear();
            m.cached_glyphs.clear();
            m.glyphs_width = 0.0;
            m.glyphs_settled = false;
            m.glyphs_generation = m.glyphs_generation.wrapping_add(1);
            m.view_block_idx.clear();
            drop(m);
            board_ticks_reload.clear();
            board_ticks_reload.clear_cdp_paused();
            batch(|| {
                playing.set(false);
                time_ms.set(0.0);
                high_water_ms.set(0.0);
                expand_all.set(next_expand);
                scroll_mode.set(ScrollFollowMode::Following);
                source_version.update(|v| *v += 1);
                ui_version.update(|v| *v += 1);
                board_ticks_reload.wake_anim_clock();
            });
        });
    }

    // 内嵌原生 CDP 调试协议轮询器（仅独立 Studio 模式启用；紧凑嵌入式模式不占用 19320 端口）
    #[cfg(not(target_arch = "wasm32"))]
    if !compact {
        let cdp_port = crate::cdp::ensure_server_started();
        if let Some(port) = cdp_port {
            let state = state.clone();
            let seen_source = seen_source.clone();
            let scroll_metrics = scroll_metrics.clone();
            let board_ticks = board_ticks.clone();
            let cdp_step_clock = cdp_step_clock.clone();
            let cdp_task = set_interval(Duration::from_millis(16), move || {
                let pending = crate::cdp::drain_pending();
                if pending.is_empty() {
                    return;
                }
                let light_now = theme_prop.get_untracked() != "dark";
                let pr = nsh_core::prelude::pixel_ratio() as f64;
                let view_sizes = board_ticks.view_sizes_snapshot();
                for req in pending {
                    use crate::cdp::{CdpCommand, CdpReply};
                    match req.command {
                        CdpCommand::Version => {
                            let views: Vec<String> =
                                state.borrow().d2_views.keys().cloned().collect();
                            let _ = req.reply.send(CdpReply::Json(serde_json::json!({
                                "ok": true,
                                "product": "TutorLang-Reader",
                                "protocolVersion": "1.0",
                                "port": port,
                                "lesson_id": lesson_id_prop.get_untracked().as_str(),
                                "title": title_prop.get_untracked().as_str(),
                                "paused": board_ticks.is_cdp_paused(),
                                "views": views,
                            })));
                        }
                        CdpCommand::Inspect { view } => {
                            let (steps, dt_ms, _) = cdp_step_clock.get();
                            let (report, _, _, _) = crate::inspect::inspect_live_state(
                                &state.borrow(),
                                &view_sizes,
                                view.as_deref(),
                                light_now,
                                steps,
                                dt_ms,
                            );
                            let _ = req.reply.send(CdpReply::Json(serde_json::json!({
                                "ok": true,
                                "result": report,
                            })));
                        }
                        CdpCommand::Screenshot {
                            view,
                            scale,
                            out_path,
                        } => {
                            let (steps, dt_ms, _) = cdp_step_clock.get();
                            let (_report, painter, w, h) = crate::inspect::inspect_live_state(
                                &state.borrow(),
                                &view_sizes,
                                view.as_deref(),
                                light_now,
                                steps,
                                dt_ms,
                            );
                            let mut ropts = nsh_core::canvas::render::RenderOptions::default();
                            ropts.scale = Some(scale);
                            let sz = size(px(w as f32), px(h as f32));
                            let reply = req.reply;
                            let _ = spawn(async move {
                                match painter.render(sz, ropts).await {
                                    Ok(bytes) => {
                                        if let Some(p) = out_path {
                                            if let Some(parent) = std::path::Path::new(&p).parent()
                                                && !parent.as_os_str().is_empty()
                                            {
                                                let _ = std::fs::create_dir_all(parent);
                                            }
                                            let _ = std::fs::write(&p, &bytes);
                                        }
                                        let _ = reply.send(CdpReply::Png(bytes));
                                    }
                                    Err(e) => {
                                        let _ = reply.send(CdpReply::Error(500, format!("{e:?}")));
                                    }
                                }
                            });
                        }
                        CdpCommand::Snapshot {
                            view,
                            scale,
                            out_png,
                            out_json,
                        } => {
                            let (steps, dt_ms, _) = cdp_step_clock.get();
                            let (report, painter, w, h) = crate::inspect::inspect_live_state(
                                &state.borrow(),
                                &view_sizes,
                                view.as_deref(),
                                light_now,
                                steps,
                                dt_ms,
                            );
                            if let Some(jp) = &out_json {
                                if let Some(parent) = std::path::Path::new(jp).parent()
                                    && !parent.as_os_str().is_empty()
                                {
                                    let _ = std::fs::create_dir_all(parent);
                                }
                                if let Ok(txt) = serde_json::to_string_pretty(&report) {
                                    let _ = std::fs::write(jp, txt);
                                }
                            }
                            let mut ropts = nsh_core::canvas::render::RenderOptions::default();
                            ropts.scale = Some(scale);
                            let sz = size(px(w as f32), px(h as f32));
                            let reply = req.reply;
                            let _ = spawn(async move {
                                match painter.render(sz, ropts).await {
                                    Ok(bytes) => {
                                        let n_bytes = bytes.len();
                                        if let Some(pp) = &out_png {
                                            if let Some(parent) = std::path::Path::new(pp).parent()
                                                && !parent.as_os_str().is_empty()
                                            {
                                                let _ = std::fs::create_dir_all(parent);
                                            }
                                            if let Err(e) = std::fs::write(pp, &bytes) {
                                                let _ = reply.send(CdpReply::Error(
                                                    500,
                                                    format!("write png failed: {e}"),
                                                ));
                                                return;
                                            }
                                        }
                                        let _ = reply.send(CdpReply::Json(serde_json::json!({
                                            "ok": true,
                                            "result": {
                                                "report": report,
                                                "png_path": out_png,
                                                "json_path": out_json,
                                                "png_bytes": n_bytes,
                                            }
                                        })));
                                    }
                                    Err(e) => {
                                        let _ = reply.send(CdpReply::Error(500, format!("{e:?}")));
                                    }
                                }
                            });
                        }
                        CdpCommand::LessonOpen { path, source } => {
                            let loaded = if let Some(src) = source {
                                Ok(src)
                            } else if let Some(p) = path {
                                std::fs::read_to_string(&p).map_err(|e| format!("read '{p}': {e}"))
                            } else {
                                Err("Lesson.open requires 'path' or 'source'".to_owned())
                            };
                            match loaded {
                                Ok(src) => {
                                    // 不改写 seen_source（seen_source 只追踪外部 props.source 变更），
                                    // 避免下一次 reactive flush 把 props.source 误判为新文件而覆写 CDP 打开的课程。
                                    let (next_expand, views, diags) = {
                                        let mut r = state.borrow_mut();
                                        r.reload_source(&src);
                                        let views: Vec<String> =
                                            r.d2_views.keys().cloned().collect();
                                        let diags: Vec<String> = r
                                            .diagnostics
                                            .iter()
                                            .map(|d| {
                                                format!("L{}:{}: {}", d.line, d.column, d.message)
                                            })
                                            .collect();
                                        (r.expand_all, views, diags)
                                    };
                                    cdp_step_clock.set((0, 25.0, 100.0));
                                    {
                                        let mut m = scroll_metrics.borrow_mut();
                                        m.block_rects.clear();
                                        m.cached_glyphs.clear();
                                        m.glyphs_width = 0.0;
                                        m.glyphs_settled = false;
                                        m.glyphs_generation = m.glyphs_generation.wrapping_add(1);
                                        m.view_block_idx.clear();
                                    }
                                    board_ticks.clear();
                                    board_ticks.clear_cdp_paused();
                                    batch(|| {
                                        playing.set(false);
                                        time_ms.set(0.0);
                                        high_water_ms.set(0.0);
                                        expand_all.set(next_expand);
                                        scroll_mode.set(ScrollFollowMode::Following);
                                        source_version.update(|v| *v += 1);
                                        ui_version.update(|v| *v += 1);
                                        board_ticks.wake_anim_clock();
                                    });
                                    let _ = req.reply.send(CdpReply::Json(serde_json::json!({
                                        "ok": true,
                                        "result": { "views": views, "diagnostics": diags }
                                    })));
                                }
                                Err(e) => {
                                    let _ = req.reply.send(CdpReply::Error(400, e));
                                }
                            }
                        }
                        CdpCommand::SimPause => {
                            board_ticks.set_cdp_paused(true);
                            let _ = req.reply.send(CdpReply::Json(
                                serde_json::json!({ "ok": true, "paused": true }),
                            ));
                        }
                        CdpCommand::SimResume => {
                            board_ticks.clear_cdp_paused();
                            board_ticks.wake_anim_clock();
                            let _ = req.reply.send(CdpReply::Json(
                                serde_json::json!({ "ok": true, "paused": false }),
                            ));
                        }
                        CdpCommand::SimReset => {
                            let src = seen_source.borrow().to_string();
                            state.borrow_mut().reload_source(&src);
                            cdp_step_clock.set((0, 25.0, 100.0));
                            board_ticks.clear_cdp_paused();
                            board_ticks.notify_all();
                            ui_version.update(|v| *v += 1);
                            let _ = req
                                .reply
                                .send(CdpReply::Json(serde_json::json!({ "ok": true })));
                        }
                        CdpCommand::SimStep { steps, dt_ms, view } => {
                            board_ticks.set_cdp_paused(true);
                            let (mut total_steps, _, mut clock_ms) = cdp_step_clock.get();
                            let visible: std::collections::HashSet<String> =
                                state.borrow().d2_views.keys().cloned().collect();
                            // 若实时时钟已推进过壁钟时间戳，自动单调对齐避免负 dt 吞步
                            let now_wall = nsh_core::time::unix_ms();
                            if clock_ms < now_wall {
                                clock_ms = now_wall;
                            }
                            for _ in 0..steps {
                                clock_ms += dt_ms;
                                total_steps += 1;
                                let _ = state
                                    .borrow_mut()
                                    .advance_sim_gpu_and_d2_dirty_with_visible(
                                        clock_ms,
                                        Some(&visible),
                                        Some(&view_sizes),
                                        pr,
                                        light_now,
                                    );
                            }
                            cdp_step_clock.set((total_steps, dt_ms, clock_ms));
                            board_ticks.notify_all();
                            let (report, _, _, _) = crate::inspect::inspect_live_state(
                                &state.borrow(),
                                &view_sizes,
                                view.as_deref(),
                                light_now,
                                total_steps,
                                dt_ms,
                            );
                            let _ = req.reply.send(CdpReply::Json(serde_json::json!({
                                "ok": true,
                                "result": report,
                            })));
                        }
                        CdpCommand::StateSet { values } => {
                            for (k, v) in values {
                                let _ = state.borrow_mut().set_numeric_state(&k, v);
                            }
                            board_ticks.notify_all();
                            ui_version.update(|v| *v += 1);
                            let _ = req
                                .reply
                                .send(CdpReply::Json(serde_json::json!({ "ok": true })));
                        }
                        CdpCommand::CameraSet {
                            view,
                            preset,
                            yaw_deg,
                            pitch_deg,
                            zoom,
                        } => {
                            let targets: Vec<String> = if let Some(v) = view {
                                vec![v]
                            } else {
                                state.borrow().d2_views.keys().cloned().collect()
                            };
                            let mut ov = preset
                                .as_deref()
                                .map(crate::inspect::InspectCameraOverride::from_preset)
                                .unwrap_or_default();
                            if let Some(y) = yaw_deg {
                                ov.yaw_rad = Some(y.to_radians());
                            }
                            if let Some(p) = pitch_deg {
                                ov.pitch_rad = Some(p.to_radians());
                            }
                            if zoom.is_some() {
                                ov.zoom = zoom;
                            }
                            for vid in targets {
                                state.borrow_mut().set_view_camera_angles(
                                    &vid,
                                    ov.yaw_rad,
                                    ov.pitch_rad,
                                    ov.zoom,
                                );
                            }
                            board_ticks.notify_all();
                            let _ = req
                                .reply
                                .send(CdpReply::Json(serde_json::json!({ "ok": true })));
                        }
                        CdpCommand::LoupeSet {
                            view,
                            focus,
                            zoom,
                            pinned,
                        } => {
                            let vid =
                                view.or_else(|| state.borrow().d2_views.keys().next().cloned());
                            if let Some(vid) = vid {
                                state.borrow_mut().set_view_loupe(&vid, focus, zoom, pinned);
                                board_ticks.notify_all();
                                ui_version.update(|v| *v += 1);
                            }
                            let _ = req
                                .reply
                                .send(CdpReply::Json(serde_json::json!({ "ok": true })));
                        }
                        CdpCommand::LoupeClose { view } => {
                            {
                                let mut r = state.borrow_mut();
                                if let Some(vid) = view {
                                    if let Some(l) = r.view_loupes.get_mut(&vid) {
                                        l.active = false;
                                    }
                                } else {
                                    for l in r.view_loupes.values_mut() {
                                        l.active = false;
                                    }
                                }
                            }
                            board_ticks.notify_all();
                            ui_version.update(|v| *v += 1);
                            let _ = req
                                .reply
                                .send(CdpReply::Json(serde_json::json!({ "ok": true })));
                        }
                        CdpCommand::InstrumentSet {
                            view,
                            open,
                            paused,
                            speed,
                            step_once,
                            reset_sim,
                        } => {
                            let target_vid = view
                                .or_else(|| state.borrow().d2_views.keys().next().cloned())
                                .unwrap_or_default();
                            if !target_vid.is_empty() {
                                let mut r = state.borrow_mut();
                                if let Some(is_open) = open {
                                    if is_open {
                                        r.open_instruments.insert(target_vid.clone());
                                    } else {
                                        r.open_instruments.remove(&target_vid);
                                    }
                                }
                                if let Some(sp) = speed {
                                    let _ = r.set_scene_speed(&target_vid, sp);
                                }
                                if let Some(p) = paused {
                                    let _ = r.set_scene_paused(&target_vid, p);
                                    if !p {
                                        board_ticks.clear_cdp_paused();
                                    }
                                }
                                if reset_sim {
                                    board_ticks.clear_cdp_paused();
                                    let _ = r.reset_scene_sims(&target_vid);
                                }
                                if step_once {
                                    let _ = r.step_scene_once(
                                        &target_vid,
                                        Some(&view_sizes),
                                        pr,
                                        light_now,
                                    );
                                }
                            }
                            board_ticks.notify_all();
                            board_ticks.wake_anim_clock();
                            ui_version.update(|v| *v += 1);
                            let (p_now, s_now) = state.borrow().scene_time_state(&target_vid);
                            let o_now = state.borrow().open_instruments.contains(&target_vid);
                            let _ = req.reply.send(CdpReply::Json(serde_json::json!({
                                "ok": true,
                                "open": o_now,
                                "paused": p_now,
                                "speed": s_now,
                            })));
                        }
                    }
                }
            });
            cleanup(move || cdp_task.cancel());
        }
    }

    let scroll_to_active_block = {
        let state = state.clone();
        let scroll_ref = scroll_ref.clone();
        let scroll_metrics = scroll_metrics.clone();
        move |animated: bool| {
            let cur_t = time_ms.get_untracked();
            let now_wall = nsh_core::time::unix_ms();
            let target_y = {
                let r = state.borrow();
                let has_beats = !r.beats.is_empty();
                let blocks = document::build_document_blocks(&r.world, &r.timeline);
                document::active_block_index(&blocks, cur_t).and_then(|idx| {
                    let mut m = scroll_metrics.borrow_mut();
                    m.programmatic_until_wall_ms = now_wall + 480.0;
                    m.pending_user_delta = 0.0;
                    m.compute_follow_target_y(&blocks, idx, has_beats)
                        .or_else(|| {
                            m.block_rects.get(&idx).map(|(top, _)| {
                                (top - m.safe_viewport_h(has_beats) * 0.18).max(0.0)
                            })
                        })
                })
            };
            state.borrow_mut().scroll_mode = ScrollFollowMode::Following;
            scroll_mode.set(ScrollFollowMode::Following);
            if let Some(y) = target_y {
                scroll_ref.scroll_to(point(px(0.0), px(y)), animated);
            }
        }
    };

    // 外部目录大纲 / 锚点点击回跳联动
    {
        let st_focus = state.clone();
        let last_focus_nonce = last_focus_nonce.clone();
        let narration = narration.clone();
        let send_narration = send_narration.clone();
        let scroll_to_active = scroll_to_active_block.clone();
        let scroll_ref_focus = scroll_ref.clone();
        let scroll_metrics_focus = scroll_metrics.clone();
        let board_ticks_focus = board_ticks.clone();
        effect(move || {
            let nonce = focus_nonce_prop.get();
            if nonce == *last_focus_nonce.borrow() {
                return;
            }
            *last_focus_nonce.borrow_mut() = nonce;
            if let Some(cid) = focus_card_prop.get() {
                let maybe_seek = {
                    let r = st_focus.borrow();
                    let child_view = r.world.store.get_node(&cid).and_then(|node| {
                        for child_id in &node.children {
                            let Some(child) = r.world.store.get_node(child_id) else {
                                continue;
                            };
                            if child.kind == DocNodeKind::View {
                                return Some(child.id.clone());
                            }
                            if child.kind == DocNodeKind::Scene {
                                for bid in &child.children {
                                    if let Some(b) = r.world.store.get_node(bid)
                                        && b.kind == DocNodeKind::View
                                    {
                                        return Some(b.id.clone());
                                    }
                                }
                            }
                        }
                        None
                    });
                    r.timeline.card_seek_time_ms(&cid).or_else(|| {
                        child_view
                            .as_deref()
                            .and_then(|bid| r.timeline.card_seek_time_ms(bid))
                    })
                };
                if let Some(ms) = maybe_seek {
                    send_narration(narration.borrow_mut().reset());
                    let now_wall = nsh_core::time::unix_ms();
                    let (clamped, hw) = {
                        let mut r = st_focus.borrow_mut();
                        let clamped = r.scrub_to_time(ms, now_wall);
                        (clamped, r.high_water_mark_ms)
                    };
                    batch(|| {
                        time_ms.set(clamped);
                        high_water_ms.set(hw);
                        ui_version.update(|v| *v += 1);
                        board_ticks_focus.notify_all();
                    });
                }
                // 直接按 block_id / view_id 定位目标块，兼容静态教材与无独立节拍的块。
                let direct_y = {
                    let r = st_focus.borrow();
                    let has_beats = !r.beats.is_empty();
                    let blocks = document::build_document_blocks(&r.world, &r.timeline);
                    let target_idx = blocks.iter().position(|b| {
                        b.block_id() == cid.as_str()
                            || matches!(
                                b,
                                document::DocBlock::SceneRef { view_ids, .. }
                                    if view_ids.iter().any(|v| v == cid.as_str())
                            )
                    });
                    target_idx.and_then(|idx| {
                        let mut m = scroll_metrics_focus.borrow_mut();
                        m.programmatic_until_wall_ms = nsh_core::time::unix_ms() + 480.0;
                        m.pending_user_delta = 0.0;
                        m.block_rects
                            .get(&idx)
                            .map(|(top, _)| (top - m.safe_viewport_h(has_beats) * 0.18).max(0.0))
                    })
                };
                if let Some(y) = direct_y {
                    scroll_ref_focus.scroll_to(point(px(0.0), px(y)), true);
                } else if maybe_seek.is_some() {
                    scroll_to_active(true);
                }
            }
        });
    }

    let seek_ms = {
        let state = state.clone();
        let last_wall_ms = last_wall_ms.clone();
        let narration = narration.clone();
        let send_narration = send_narration.clone();
        let scroll_to_active = scroll_to_active_block.clone();
        let board_ticks = board_ticks.clone();
        move |next_ms: f64| {
            send_narration(narration.borrow_mut().reset());
            let now_wall = nsh_core::time::unix_ms();
            let (clamped, hw) = {
                let mut r = state.borrow_mut();
                let clamped = r.scrub_to_time(next_ms, now_wall);
                (clamped, r.high_water_mark_ms)
            };
            *last_wall_ms.borrow_mut() = now_wall;
            batch(|| {
                time_ms.set(clamped);
                high_water_ms.set(hw);
                gate_version.update(|v| *v += 1);
                ui_version.update(|v| *v += 1);
                board_ticks.notify_all();
            });
            scroll_to_active(true);
        }
    };

    let start_playback = {
        let state = state.clone();
        let last_wall_ms = last_wall_ms.clone();
        let narration = narration.clone();
        let send_narration = send_narration.clone();
        move || {
            let cur_t = time_ms.get_untracked();
            let (blocked, reset_to_zero) = {
                let mut r = state.borrow_mut();
                let frame = r.timeline.evaluate_at(cur_t);
                if let Some(gate) = frame.blocked_by_gate.as_ref() {
                    if r.passed_gates.contains(&gate.seq) {
                        r.timeline.unlock_gate(gate.seq);
                        (false, false)
                    } else {
                        (true, false)
                    }
                } else {
                    let total = r.timeline.total_duration_ms().max(1000.0);
                    let reset = cur_t >= total;
                    if reset {
                        r.sync_world_to_time(0.0);
                    }
                    (false, reset)
                }
            };
            if blocked {
                playing.set(false);
                return;
            }
            if reset_to_zero {
                send_narration(narration.borrow_mut().reset());
                time_ms.set(0.0);
            }
            state.borrow_mut().playback_mode = PlaybackMode::Playing;
            *last_wall_ms.borrow_mut() = nsh_core::time::unix_ms();
            batch(|| {
                playing.set(true);
                ui_version.update(|v| *v += 1);
            });
        }
    };

    let on_enter_explore = {
        let state = state.clone();
        move |board_id: String| {
            let cur_t = time_ms.get_untracked();
            state.borrow_mut().enter_explore(&board_id, cur_t);
            batch(|| {
                playing.set(false);
                ui_version.update(|v| *v += 1);
            });
        }
    };

    let on_reset_board = {
        let state = state.clone();
        let board_ticks = board_ticks.clone();
        move |board_id: String| {
            let cur_t = time_ms.get_untracked();
            let rate = PLAYBACK_RATES[rate_idx.get_untracked()];
            let now_wall = nsh_core::time::unix_ms();
            let dur = restore_transition_ms(rate);
            state
                .borrow_mut()
                .restore_board_to_timeline(&board_id, cur_t, now_wall, dur);
            batch(|| {
                board_ticks.notify_board(&board_id);
                board_ticks.wake_anim_clock();
                ui_version.update(|v| *v += 1);
            });
        }
    };

    let on_restore_and_resume = {
        let state = state.clone();
        let start_playback = start_playback.clone();
        let scroll_to_active = scroll_to_active_block.clone();
        let board_ticks = board_ticks.clone();
        move || {
            let cur_t = time_ms.get_untracked();
            let rate = PLAYBACK_RATES[rate_idx.get_untracked()];
            let now_wall = nsh_core::time::unix_ms();
            let action = {
                let mut r = state.borrow_mut();
                // 过渡期间再按一次 Space：立即跳至终态并开播
                if let Some(pending) = r.pending_restore.take() {
                    if let Some(v) = r.d2_views.get_mut(&pending.board_id)
                        && let Some(tr) = v.transition.take()
                    {
                        v.tree = tr.to_tree;
                    }
                    Some(true)
                } else {
                    match r.playback_mode.clone() {
                        PlaybackMode::PausedForExplore { board_id, .. } => {
                            let dur = restore_transition_ms(rate);
                            r.restore_board_to_timeline(&board_id, cur_t, now_wall, dur);
                            r.pending_restore = Some(PendingRestore {
                                board_id,
                                resume_after: true,
                                end_wall_ms: now_wall + dur,
                            });
                            Some(false)
                        }
                        PlaybackMode::WaitingAtGate {
                            solved_at_wall_ms: Some(_),
                            ..
                        } => Some(true),
                        _ => None,
                    }
                }
            };
            match action {
                Some(true) => {
                    board_ticks.notify_all();
                    scroll_to_active(true);
                    start_playback();
                }
                Some(false) => {
                    batch(|| {
                        board_ticks.notify_all();
                        ui_version.update(|v| *v += 1);
                    });
                }
                None => {}
            }
        }
    };

    let on_user_detach = {
        let state = state.clone();
        move || {
            state.borrow_mut().scroll_mode = ScrollFollowMode::Detached;
            scroll_mode.set(ScrollFollowMode::Detached);
        }
    };

    // 思考题展开时间轴保护：展开时若正在播讲则自动暂停，收起时无缝恢复
    let think_auto_paused = Rc::new(RefCell::new(false));
    let on_think_toggle = {
        let state = state.clone();
        let start_playback = start_playback.clone();
        let think_auto_paused = think_auto_paused.clone();
        move |expanded: bool| {
            if expanded {
                if playing.get_untracked() {
                    *think_auto_paused.borrow_mut() = true;
                    state.borrow_mut().playback_mode = PlaybackMode::PausedByUser;
                    playing.set(false);
                }
            } else if *think_auto_paused.borrow() {
                *think_auto_paused.borrow_mut() = false;
                start_playback();
            }
        }
    };

    let on_pause_after_gate = {
        let state = state.clone();
        move || {
            let mut r = state.borrow_mut();
            if let PlaybackMode::WaitingAtGate {
                pause_after_solve, ..
            } = &mut r.playback_mode
            {
                *pause_after_solve = true;
            }
            r.playback_mode = PlaybackMode::PausedByUser;
            drop(r);
            batch(|| {
                playing.set(false);
                ui_version.update(|v| *v += 1);
            });
        }
    };

    let on_skip_gate = {
        let state = state.clone();
        let start_playback = start_playback.clone();
        let board_ticks = board_ticks.clone();
        move |seq: u32| {
            let now_wall = nsh_core::time::unix_ms();
            let is_classroom = study_mode.get_untracked() == StudyMode::Classroom;
            let demo_board: Option<String> = {
                let mut r = state.borrow_mut();
                r.passed_gates.insert(seq);
                r.timeline.unlock_gate(seq);
                let gate_info = r.beats.iter().find_map(|b| {
                    let g = b.gate_after.as_ref()?;
                    (g.seq == seq).then(|| (g.card_id.clone(), g.expected_state.clone()))
                });
                if let Some((card_id, expected)) = gate_info {
                    if !expected.is_empty()
                        && let Some(view) = r.d2_views.get_mut(&card_id)
                    {
                        let from_tree = view.tree.clone();
                        let mut next_st = view.state.clone();
                        for (k, v) in expected {
                            next_st.insert(k, v);
                        }
                        if let Ok(to_tree) = view.program.eval_tree(&next_st) {
                            view.state = next_st;
                            view.transition = Some(D2SpringTransition {
                                from_tree,
                                to_tree,
                                start_wall_ms: now_wall,
                                duration_ms: 600.0,
                            });
                            if !is_classroom {
                                r.pending_restore = Some(PendingRestore {
                                    board_id: card_id.clone(),
                                    resume_after: true,
                                    end_wall_ms: now_wall + 600.0,
                                });
                            }
                            Some(card_id)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            batch(|| {
                gate_version.update(|v| *v += 1);
                if let Some(bid) = demo_board.as_deref() {
                    board_ticks.notify_board(bid);
                    board_ticks.wake_anim_clock();
                }
                if demo_board.is_none() && !is_classroom {
                    start_playback();
                } else if is_classroom {
                    state.borrow_mut().playback_mode = PlaybackMode::PausedByUser;
                    playing.set(false);
                    ui_version.update(|v| *v += 1);
                } else {
                    ui_version.update(|v| *v += 1);
                }
            });
        }
    };

    let toggle_play = {
        let state = state.clone();
        let start_playback = start_playback.clone();
        let on_restore_and_resume = on_restore_and_resume.clone();
        let board_ticks = board_ticks.clone();
        let scroll_metrics = scroll_metrics.clone();
        move || {
            // 纯交互仿真课（无旁白节拍）按空格键直接切换当前可视仿真场景的暂停/继续
            let no_beats = state.borrow().beats.is_empty();
            if no_beats {
                let target_vid = {
                    let r = state.borrow();
                    let vis = scroll_metrics.borrow().visible_view_ids();
                    r.d2_views
                        .keys()
                        .find(|vid| {
                            vis.as_ref().is_none_or(|s| s.contains(*vid)) && r.scene_has_sims(vid)
                        })
                        .or_else(|| r.d2_views.keys().find(|vid| r.scene_has_sims(vid)))
                        .cloned()
                };
                if let Some(vid) = target_vid {
                    let was_cdp = board_ticks.is_cdp_paused();
                    let was_paused = state.borrow().scene_time_state(&vid).0;
                    let affected = if was_cdp && !was_paused {
                        board_ticks.clear_cdp_paused();
                        state.borrow().scene_views(&vid)
                    } else {
                        let (paused, aff) = state.borrow_mut().toggle_scene_pause(&vid);
                        if !paused {
                            board_ticks.clear_cdp_paused();
                        }
                        aff
                    };
                    board_ticks.notify_boards_both(&affected);
                    board_ticks.wake_anim_clock();
                    return;
                }
            }
            if playing.get_untracked() {
                state.borrow_mut().playback_mode = PlaybackMode::PausedByUser;
                batch(|| {
                    playing.set(false);
                    ui_version.update(|v| *v += 1);
                });
                return;
            }
            let pb = state.borrow().playback_mode.clone();
            let has_pending = state.borrow().pending_restore.is_some();
            if has_pending || matches!(pb, PlaybackMode::PausedForExplore { .. }) {
                on_restore_and_resume();
                return;
            }
            if let PlaybackMode::WaitingAtGate {
                solved_at_wall_ms, ..
            } = pb
            {
                if solved_at_wall_ms.is_some() {
                    on_restore_and_resume();
                } else {
                    let now_wall = nsh_core::time::unix_ms();
                    state.borrow_mut().set_toast(
                        "请先完成画板互动，或点击「演示跳过」",
                        now_wall,
                        1500.0,
                    );
                    ui_version.update(|v| *v += 1);
                }
                return;
            }
            start_playback();
        }
    };

    let cycle_rate = move || {
        rate_idx.update(|i| *i = (*i + 1) % PLAYBACK_RATES.len());
    };

    let on_toggle_expand = {
        let state = state.clone();
        move || {
            let next = !expand_all.get_untracked();
            state.borrow_mut().expand_all = next;
            expand_all.set(next);
        }
    };

    let on_toggle_classroom = {
        let state = state.clone();
        let board_ticks = board_ticks.clone();
        move || {
            let next = match study_mode.get_untracked() {
                StudyMode::SelfStudy => StudyMode::Classroom,
                StudyMode::Classroom => StudyMode::SelfStudy,
            };
            let now_wall = nsh_core::time::unix_ms();
            {
                let mut r = state.borrow_mut();
                r.study_mode = next;
                r.set_toast(
                    if next == StudyMode::Classroom {
                        "已切换至课堂模式（节末自动停顿 · 支持翻页笔）"
                    } else {
                        "已切换至自学连续模式"
                    },
                    now_wall,
                    1800.0,
                );
            }
            batch(|| {
                study_mode.set(next);
                board_ticks.notify_all();
                ui_version.update(|v| *v += 1);
            });
        }
    };

    let jump_beat = {
        let state = state.clone();
        let seek_ms = seek_ms.clone();
        move |delta: isize| {
            let cur_t = time_ms.get_untracked();
            let target_ms = {
                let r = state.borrow();
                let cur_idx = r.timeline.evaluate_at(cur_t).active_beat_index.unwrap_or(0);
                document::smart_beat_jump_target_ms(&r.beats, cur_idx, cur_t, delta)
            };
            if let Some(ms) = target_ms {
                seek_ms(ms);
            }
        }
    };

    let solve_gate = {
        let state = state.clone();
        let board_ticks = board_ticks.clone();
        move |seq: u32, answer: String| {
            let now_wall = nsh_core::time::unix_ms();
            let is_classroom = study_mode.get_untracked() == StudyMode::Classroom;
            let unlocked = {
                let mut r = state.borrow_mut();
                r.passed_gates.insert(seq);
                let ok = r.timeline.unlock_gate(seq);
                if ok {
                    let board_id = match &r.playback_mode {
                        PlaybackMode::WaitingAtGate { board_id, .. } => board_id.clone(),
                        _ => String::new(),
                    };
                    r.playback_mode = PlaybackMode::WaitingAtGate {
                        seq,
                        board_id,
                        attempts: 0,
                        entered_wall_ms: now_wall,
                        solved_at_wall_ms: Some(now_wall),
                        pause_after_solve: is_classroom,
                    };
                }
                ok
            };
            if unlocked {
                cx.emit(TutorPlayerEvent::GateSolved(TutorGateEvent { seq, answer }));
                batch(|| {
                    gate_version.update(|v| *v += 1);
                    ui_version.update(|v| *v += 1);
                    board_ticks.wake_anim_clock();
                });
            }
        }
    };

    // 按需播放/动画时钟：仅在播讲中、自动播放驱动、过渡/相机惯性、门禁倒计时或脱离跟随时启停 16ms 定时器，空闲与普通拖拽时零唤醒
    {
        let st_needs = state.clone();
        let ticks_needs = board_ticks.clone();
        let needs_tick = computed(move || {
            let is_playing = playing.get();
            let is_detached = scroll_mode.get() == ScrollFollowMode::Detached;
            let _a = anim_probe.get();
            let _s = source_version.get();
            let _g = gate_version.get();
            if is_playing || is_detached {
                return true;
            }
            let r = st_needs.borrow();
            if r.pending_restore.is_some() {
                return true;
            }
            if matches!(
                &r.playback_mode,
                PlaybackMode::WaitingAtGate {
                    solved_at_wall_ms: Some(_),
                    pause_after_solve: false,
                    ..
                } if r.study_mode == StudyMode::SelfStudy
            ) {
                return true;
            }
            if r.d2_views.values().any(|v| v.transition.is_some()) {
                return true;
            }
            if ticks_needs.any_sim_visible()
                && (r.d2_views.iter().any(|(vid, v)| {
                    !r.scene_time_state(vid).0
                        && (v.program.state_drivers.iter().any(|d| d.playing)
                            || v.program.uses_telemetry
                            || crate::sim_engine::tree_has_sims(&v.tree))
                }) || r
                    .system_states
                    .values()
                    .any(|o| !r.scene_time.get(&o.spec.scene_id).is_some_and(|c| c.paused)))
            {
                return true;
            }
            r.view_cameras.values().any(|c| {
                c.reset_anim.is_some()
                    || c.orbit_target_anim.is_some()
                    || c.orbit_vel[0].abs() > 1e-5
                    || c.orbit_vel[1].abs() > 1e-5
            })
        });
        let st_gpu_mode = state.clone();
        let has_gpu_sims = computed(move || {
            let _s = source_version.get();
            let _g = gate_version.get();
            #[cfg(not(target_arch = "wasm32"))]
            {
                if crate::sim_gpu::sim_gpu().is_none() {
                    return false;
                }
                let r = st_gpu_mode.borrow();
                r.d2_views.values().any(|v| {
                    !v.program.view_bounds.is_3d
                        && !crate::scene_3d::mesh_builder::scene_tree_has_3d(&v.tree)
                        && crate::sim_engine::tree_has_gpu_sims(&v.tree)
                })
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = &st_gpu_mode;
                false
            }
        });
        let state = state.clone();
        let last_wall_ms = last_wall_ms.clone();
        let narration = narration.clone();
        let scroll_metrics = scroll_metrics.clone();
        let start_playback = start_playback.clone();
        let snapshot = snapshot.clone();
        let native_tts = native_tts.clone();
        let send_narration = send_narration.clone();
        let board_ticks = board_ticks.clone();
        effect(move || {
            if !needs_tick.get() {
                return;
            }
            let interval_ms = if has_gpu_sims.get() { 8 } else { 16 };
            let state = state.clone();
            let last_wall_ms = last_wall_ms.clone();
            let narration = narration.clone();
            let scroll_metrics = scroll_metrics.clone();
            let start_playback = start_playback.clone();
            let snapshot = snapshot.clone();
            let native_tts = native_tts.clone();
            let send_narration = send_narration.clone();
            let board_ticks = board_ticks.clone();
            let tick_task = set_interval(Duration::from_millis(interval_ms), move || {
                let now = nsh_core::time::unix_ms();
                let rate = PLAYBACK_RATES[rate_idx.get_untracked()];
                let visible_views = scroll_metrics.borrow().visible_view_ids();
                let view_sizes = board_ticks.view_sizes_snapshot();
                let pr = nsh_core::prelude::pixel_ratio() as f64;
                let light_now = theme_prop.get_untracked() != "dark";
                let is_cdp_paused = board_ticks.is_cdp_paused();
                let (dirty_boards, gpu_dirty) = if is_cdp_paused {
                    (Vec::new(), Vec::new())
                } else {
                    state
                        .borrow_mut()
                        .advance_sim_gpu_and_d2_dirty_with_visible(
                            now,
                            visible_views.as_ref(),
                            Some(&view_sizes),
                            pr,
                            light_now,
                        )
                };

                // 1. 探索还原 / 门禁演示动画完成后自动开播
                let should_resume_after_restore = {
                    let mut r = state.borrow_mut();
                    if let Some(pending) = r.pending_restore.as_ref()
                        && now >= pending.end_wall_ms
                    {
                        let resume = pending.resume_after;
                        r.pending_restore = None;
                        resume
                    } else {
                        false
                    }
                };
                if should_resume_after_restore {
                    start_playback();
                    return;
                }

                // 2. 门禁达成后按倍速缩放的消化倒计时（1x=1200ms, 2x=600ms）
                let should_resume_after_gate = {
                    let r = state.borrow();
                    match &r.playback_mode {
                        PlaybackMode::WaitingAtGate {
                            solved_at_wall_ms: Some(solved_at),
                            pause_after_solve: false,
                            ..
                        } if r.study_mode == StudyMode::SelfStudy => {
                            now - *solved_at >= gate_auto_resume_delay_ms(rate)
                        }
                        _ => false,
                    }
                };
                if should_resume_after_gate {
                    start_playback();
                    return;
                }

                // 3. 350ms 静止自动回贴（Auto Re-attach）
                if scroll_mode.get_untracked() == ScrollFollowMode::Detached {
                    let cur_t = time_ms.get_untracked();
                    let should_reattach = {
                        let r = state.borrow();
                        let has_beats = !r.beats.is_empty();
                        let m = scroll_metrics.borrow();
                        if has_beats && now - m.last_user_scroll_wall_ms >= 350.0 {
                            let blocks = document::build_document_blocks(&r.world, &r.timeline);
                            document::active_block_index(&blocks, cur_t)
                                .is_some_and(|idx| m.is_block_in_safe_view(idx, has_beats))
                        } else {
                            false
                        }
                    };
                    if should_reattach {
                        state.borrow_mut().scroll_mode = ScrollFollowMode::Following;
                        scroll_mode.set(ScrollFollowMode::Following);
                    }
                }

                if !playing.get_untracked() {
                    if !dirty_boards.is_empty() || !gpu_dirty.is_empty() {
                        if !dirty_boards.is_empty() {
                            board_ticks.notify_boards(&dirty_boards);
                        }
                        if !gpu_dirty.is_empty() {
                            board_ticks.notify_gpu_boards(&gpu_dirty);
                        }
                    } else if !is_cdp_paused {
                        // 过渡/惯性刚结束，通知 needs_tick 重新评估以自动关闭定时器
                        board_ticks.wake_anim_clock();
                    }
                    return;
                }
                let dt = (now - *last_wall_ms.borrow()).clamp(0.0, 120.0);
                *last_wall_ms.borrow_mut() = now;
                let mut r = state.borrow_mut();
                let time = time_ms.get_untracked();
                let ext_enabled = narration_enabled.get_untracked();
                let enabled = ext_enabled || crate::native_tts::NativeTts::is_available();
                let (audio_time, command) = if enabled {
                    let aligned = if ext_enabled {
                        narration_aligned.get_untracked()
                    } else {
                        true
                    };
                    let settings = Settings {
                        playing: true,
                        rate,
                        muted: muted.get_untracked(),
                    };
                    if ext_enabled {
                        let snap_ref = snapshot.borrow();
                        narration.borrow_mut().step(
                            &mut r,
                            time,
                            settings,
                            aligned,
                            snap_ref.as_ref(),
                        )
                    } else {
                        let native_snap = native_tts.snapshot();
                        narration.borrow_mut().step(
                            &mut r,
                            time,
                            settings,
                            aligned,
                            native_snap.as_ref(),
                        )
                    }
                } else {
                    (None, None)
                };
                let total = r.timeline.total_duration_ms().max(1000.0);
                let mut next_ms = audio_time.unwrap_or(time + dt * rate).min(total);
                if enabled
                    && audio_time.is_none()
                    && let Some(beat) = r
                        .beats
                        .iter()
                        .find(|beat| beat.start_ms > time && beat.start_ms < next_ms)
                {
                    next_ms = beat.start_ms;
                }

                // 4. 课堂授课模式：到达新章节边界（H1/H2）自动停顿待讲
                if r.study_mode == StudyMode::Classroom {
                    let blocks = document::build_document_blocks(&r.world, &r.timeline);
                    if let Some(boundary_ms) = blocks.iter().find_map(|b| match b {
                        document::DocBlock::Heading {
                            level, reveal_ms, ..
                        } if *level <= 2
                            && *reveal_ms > time + 1.0
                            && *reveal_ms <= next_ms + 1.0 =>
                        {
                            Some(*reveal_ms)
                        }
                        _ => None,
                    }) {
                        r.sync_world_to_time(boundary_ms);
                        r.playback_mode = PlaybackMode::PausedByUser;
                        let hw = r.high_water_mark_ms;
                        drop(r);
                        send_narration(command);
                        batch(|| {
                            time_ms.set(boundary_ms);
                            high_water_ms.set(hw);
                            playing.set(false);
                            ui_version.update(|v| *v += 1);
                            board_ticks.notify_all();
                        });
                        return;
                    }
                }

                let frame = r.sync_world_to_time(next_ms);
                let seek_time = frame.time_ms;
                let hw = r.high_water_mark_ms;

                if let Some(gate) = frame.blocked_by_gate.as_ref() {
                    if r.passed_gates.contains(&gate.seq) {
                        // 二刷记忆：已通过的门禁直接放行
                        r.timeline.unlock_gate(gate.seq);
                        drop(r);
                        send_narration(command);
                        batch(|| {
                            time_ms.set(next_ms);
                            high_water_ms.set(hw);
                            gate_version.update(|v| *v += 1);
                            ui_version.update(|v| *v += 1);
                            board_ticks.notify_all();
                        });
                        return;
                    }
                    r.playback_mode = PlaybackMode::WaitingAtGate {
                        seq: gate.seq,
                        board_id: gate.card_id.clone(),
                        attempts: 0,
                        entered_wall_ms: now,
                        solved_at_wall_ms: None,
                        pause_after_solve: r.study_mode == StudyMode::Classroom,
                    };
                    if scroll_mode.get_untracked() == ScrollFollowMode::Detached {
                        r.set_toast("讲解暂停：下方等你动手操作 ↓", now, 2000.0);
                    }
                    drop(r);
                    send_narration(command);
                    batch(|| {
                        time_ms.set(seek_time);
                        high_water_ms.set(hw);
                        playing.set(false);
                        ui_version.update(|v| *v += 1);
                        board_ticks.notify_all();
                    });
                    return;
                }
                if frame.ended || next_ms >= total {
                    r.playback_mode = PlaybackMode::Completed;
                    drop(r);
                    send_narration(command);
                    batch(|| {
                        time_ms.set(total);
                        high_water_ms.set(hw.max(total));
                        playing.set(false);
                        ui_version.update(|v| *v += 1);
                        board_ticks.notify_all();
                    });
                    return;
                }
                drop(r);
                send_narration(command);
                batch(|| {
                    time_ms.set(next_ms);
                    high_water_ms.set(hw);
                    board_ticks.notify_boards(&dirty_boards);
                    board_ticks.notify_gpu_boards(&gpu_dirty);
                });
            });
            cleanup(move || tick_task.cancel());
        });
    }

    // 确定性键盘快捷键与教室翻页笔矩阵
    {
        let toggle_play = toggle_play.clone();
        on_key("space", move |_| toggle_play());
        on_key("r", move |_| cycle_rate());

        // Left / PageUp：自学模式 2 秒智能重听本句/上一句；课堂模式回到上一关键步并暂停待讲
        let jump_prev_self = jump_beat.clone();
        let jump_prev_cls = jump_beat.clone();
        let st_left = state.clone();
        let handle_prev_step = move || {
            if study_mode.get_untracked() == StudyMode::Classroom {
                st_left.borrow_mut().playback_mode = PlaybackMode::PausedByUser;
                playing.set(false);
                jump_prev_cls(-1);
            } else {
                jump_prev_self(-1);
            }
        };
        let handle_prev_pgup = handle_prev_step.clone();
        on_key_with(
            "left",
            KeyOptions {
                repeat: true,
                ..KeyOptions::default()
            },
            move |_| handle_prev_step(),
        );
        on_key("pageup", move |_| handle_prev_pgup());

        // Right / PageDown：课堂模式翻页笔状态机；自学模式切下一句旁白
        let jump_next_self = jump_beat.clone();
        let st_right = state.clone();
        let start_pb_right = start_playback.clone();
        let restore_right = on_restore_and_resume.clone();
        let skip_gate_right = on_skip_gate.clone();
        let last_skip_ts = last_gate_skip_press_ms.clone();
        let handle_classroom_next = move || {
            let now_wall = nsh_core::time::unix_ms();
            if playing.get_untracked() {
                st_right.borrow_mut().playback_mode = PlaybackMode::PausedByUser;
                batch(|| {
                    playing.set(false);
                    ui_version.update(|v| *v += 1);
                });
                return;
            }
            let pb = st_right.borrow().playback_mode.clone();
            match pb {
                PlaybackMode::PausedForExplore { .. } => restore_right(),
                PlaybackMode::WaitingAtGate {
                    seq,
                    solved_at_wall_ms: None,
                    ..
                } => {
                    let prev_ts = *last_skip_ts.borrow();
                    if now_wall - prev_ts <= 2000.0 {
                        *last_skip_ts.borrow_mut() = 0.0;
                        skip_gate_right(seq);
                    } else {
                        *last_skip_ts.borrow_mut() = now_wall;
                        st_right
                            .borrow_mut()
                            .set_toast("再按一次翻页键跳过门禁", now_wall, 2000.0);
                        ui_version.update(|v| *v += 1);
                    }
                }
                PlaybackMode::WaitingAtGate {
                    solved_at_wall_ms: Some(_),
                    ..
                } => restore_right(),
                _ => start_pb_right(),
            }
        };
        let handle_pgdn = handle_classroom_next.clone();
        on_key_with(
            "right",
            KeyOptions {
                repeat: true,
                ..KeyOptions::default()
            },
            move |_| {
                if study_mode.get_untracked() == StudyMode::Classroom {
                    handle_classroom_next();
                } else {
                    jump_next_self(1);
                }
            },
        );
        let jump_next_pgdn = jump_beat.clone();
        on_key("pagedown", move |_| {
            if study_mode.get_untracked() == StudyMode::Classroom {
                handle_pgdn();
            } else {
                jump_next_pgdn(1);
            }
        });
    }

    let is_light = move || theme_prop.get() != "dark";
    let captions_visible = move || muted.get() || captions_pref.get();

    let diag_banner = build_diag_banner(state.clone(), source_version);
    let reader_view = {
        let state = state.clone();
        let scroll_ref = scroll_ref.clone();
        let scroll_metrics = scroll_metrics.clone();
        let board_ticks = board_ticks.clone();
        let seek_ms = seek_ms.clone();
        let solve_gate = solve_gate.clone();
        let on_enter_explore = on_enter_explore.clone();
        let on_reset_board = on_reset_board.clone();
        let on_user_detach = on_user_detach.clone();
        let on_think_toggle = on_think_toggle.clone();
        let restored_lesson = Rc::new(RefCell::new(None::<SharedString>));
        let on_layout = {
            let scroll_ref = scroll_ref.clone();
            let scroll_metrics = scroll_metrics.clone();
            Rc::new(move |snap: TutorLayoutSnapshot| {
                let lesson = lesson_id_prop.get_untracked();
                if restored_lesson.borrow().as_ref() != Some(&lesson) {
                    if let Some(saved) = initial_scroll_y.get_untracked() {
                        let target = if saved > 0.0 {
                            let metrics = scroll_metrics.borrow();
                            if metrics.content_h <= 0.0 || metrics.viewport_h <= 0.0 {
                                return;
                            }
                            (saved as f32).min((metrics.content_h - metrics.viewport_h).max(0.0))
                        } else {
                            0.0
                        };
                        if (f64::from(target) - snap.scroll_y).abs() > 0.5 {
                            scroll_ref.scroll_to(point(px(0.0), px(target)), false);
                            return;
                        }
                    }
                    *restored_lesson.borrow_mut() = Some(lesson);
                }
                cx.emit(TutorPlayerEvent::Layout(snap));
            })
        };
        let seek_and_play: Rc<dyn Fn(f64)> = {
            let seek_ms = seek_ms.clone();
            let start_playback = start_playback.clone();
            Rc::new(move |ms: f64| {
                seek_ms(ms);
                start_playback();
            })
        };
        catch_error(
            move || {
                build_reader_view(ReaderDeps {
                    state: state.clone(),
                    scroll_ref: scroll_ref.clone(),
                    scroll_metrics: scroll_metrics.clone(),
                    time_ms,
                    high_water_ms,
                    expand_all,
                    scroll_mode,
                    offscreen_dir,
                    source_version,
                    gate_version,
                    board_ticks: board_ticks.clone(),
                    seek_ms: seek_ms.clone(),
                    seek_and_play: seek_and_play.clone(),
                    solve_gate: solve_gate.clone(),
                    on_enter_explore: on_enter_explore.clone(),
                    on_reset_board: on_reset_board.clone(),
                    on_user_detach: on_user_detach.clone(),
                    on_think_toggle: on_think_toggle.clone(),
                    on_layout: on_layout.clone(),
                    host_text_selection,
                    host_body_interaction,
                    cancel_interaction_nonce,
                    is_light,
                })
            },
            move |error, reset| {
                view()
                    .flex_1()
                    .p_4()
                    .gap_2()
                    .items_center()
                    .justify_center()
                    .child(
                        text(format!("画板渲染异常：{error}"))
                            .text_size(px(13.0))
                            .text_color(rgba_hex(0xb91c1c, 1.0)),
                    )
                    .child(
                        view()
                            .role(AccessibilityRole::Button)
                            .cursor_pointer()
                            .px_3()
                            .py_1()
                            .rounded(px(6.0))
                            .bg(rgba_hex(0x2563eb, 1.0))
                            .on_press(move || reset.reset())
                            .child(text("重新加载").text_size(px(12.0)).text_color(white())),
                    )
            },
        )
    };
    let has_timeline_beats = {
        let st = state.clone();
        computed(move || {
            let _ = source_version.get();
            !st.borrow().beats.is_empty()
        })
    };

    // 顶部标题栏（仅保留「课堂模式」开关；文档默认全高展示）
    let top_header_slot = {
        let toggle_classroom = on_toggle_classroom.clone();
        when(
            move || has_timeline_beats.get(),
            move || {
                build_top_header_bar(title_prop, study_mode, toggle_classroom.clone(), is_light)
                    .interaction_order(InteractionOrder::OVERLAY)
            },
        )
    };

    let gate_and_captions_slot = {
        let state = state.clone();
        let solve_gate = solve_gate.clone();
        let restore_cb = on_restore_and_resume.clone();
        let return_cb = scroll_to_active_block.clone();
        let pause_gate_cb = on_pause_after_gate.clone();
        let skip_gate_cb = on_skip_gate.clone();
        when(
            move || has_timeline_beats.get(),
            move || {
                let ret = return_cb.clone();
                build_gate_and_captions_overlay(FloatingOverlayDeps {
                    state: state.clone(),
                    time_ms,
                    gate_version,
                    source_version,
                    ui_version,
                    scroll_mode,
                    offscreen_dir,
                    study_mode,
                    gate_input_text,
                    solve_gate: solve_gate.clone(),
                    on_restore_and_resume: restore_cb.clone(),
                    on_return_to_current: move || ret(true),
                    on_pause_after_gate: pause_gate_cb.clone(),
                    on_skip_gate: skip_gate_cb.clone(),
                    is_light,
                })
            },
        )
    };
    let controls_bar_slot = {
        let state = state.clone();
        let seek_ms = seek_ms.clone();
        let toggle_play = toggle_play.clone();
        let jump_beat = jump_beat.clone();
        let cycle_rate = cycle_rate.clone();
        when(
            move || has_timeline_beats.get(),
            move || {
                build_controls_bar(ControlsBarDeps {
                    state: state.clone(),
                    time_ms,
                    playing,
                    rate_idx,
                    muted,
                    track_width,
                    gate_version,
                    source_version,
                    ui_version,
                    seek_ms: seek_ms.clone(),
                    toggle_play: toggle_play.clone(),
                    jump_beat: jump_beat.clone(),
                    cycle_rate: cycle_rate.clone(),
                    is_light,
                })
                .interaction_order(InteractionOrder::OVERLAY)
            },
        )
    };

    let card = view()
        .flex_1()
        .overflow_hidden()
        .rounded(if compact { px(0.0) } else { px(14.0) })
        .border(if compact { px(0.0) } else { px(1.0) })
        .border_color(move || {
            if is_light() {
                rgba_hex(0xe2e8f0, 1.0)
            } else {
                rgba_hex(0x1e293b, 1.0)
            }
        })
        .bg(move || {
            if is_light() {
                rgba_hex(0xf8f8f8, 1.0)
            } else {
                rgba_hex(0x181a20, 1.0)
            }
        })
        .child(top_header_slot)
        .child(diag_banner)
        .child(
            view()
                .flex_1()
                .relative()
                .on_layout({
                    let metrics = scroll_metrics.clone();
                    let st = state.clone();
                    let cx_layout = cx.clone();
                    move |b: &Bounds<Points>| {
                        let snap = {
                            let mut m = metrics.borrow_mut();
                            let next_top = b.origin.y.0;
                            let next_bottom = b.origin.y.0 + b.size.height.0;
                            if (m.scroll_top_y - next_top).abs() <= 0.5
                                && (m.scroll_bottom_y - next_bottom).abs() <= 0.5
                            {
                                None
                            } else {
                                m.scroll_top_y = next_top;
                                m.scroll_bottom_y = next_bottom;
                                m.layout_rev = m.layout_rev.wrapping_add(1);
                                let r = st.borrow();
                                let blocks =
                                    crate::document::build_document_blocks(&r.world, &r.timeline);
                                crate::reader::build_layout_snapshot(&m, &blocks)
                            }
                        };
                        if let Some(snap) = snap {
                            cx_layout.emit(TutorPlayerEvent::Layout(snap));
                        }
                    }
                })
                .child(reader_view)
                .child(
                    view()
                        .absolute()
                        .inset_0()
                        .pointer_events(PointerEvents::BoxNone)
                        .interaction_order(InteractionOrder::OVERLAY)
                        .child(gate_and_captions_slot),
                ),
        )
        .child(controls_bar_slot);

    if compact {
        view().flex_1().child(card)
    } else {
        view()
            .flex_1()
            .px_3()
            .py_2()
            .bg(move || {
                if is_light() {
                    rgba_hex(0xf8fafc, 1.0)
                } else {
                    rgba_hex(0x020617, 1.0)
                }
            })
            .child(card)
    }
}
