use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use nsh_core::{
    canvas::{CanvasTextAlign, CanvasTextBaseline, LineCap, LineJoin},
    prelude::*,
};
use tutorlang::{CompiledFormula, TexLayoutItem, TexPathCmd, TutorTex, compile_formula};

use crate::color::rgba_hex;

/// 方案 B 文档流内嵌 `FormulaBlock` 的纯 Rust 预编译矢量公式绘制（零逐帧重复解析，支持 `reveal_progress` 从左到右矢量书写动画）。
pub fn draw_compiled_tex_painter(
    compiled: &CompiledFormula,
    width: f64,
    height: f64,
    font_px: f32,
    is_light: bool,
    reveal_progress: f32,
) -> Painter {
    let w = width.max(1.0) as f32;
    let h = height.max(1.0) as f32;
    let fallback_color = if is_light {
        rgba_hex(0x0f172a, 1.0)
    } else {
        rgba_hex(0xf8fafc, 1.0)
    };
    let cx = if compiled.layout.valid && !compiled.layout.items.is_empty() {
        let formula_w = compiled.layout.width as f32 * font_px;
        (formula_w * 0.5).min(w * 0.5)
    } else {
        w * 0.5
    };
    draw_compiled_formula(
        Painter::new(),
        compiled,
        cx,
        h * 0.5,
        font_px,
        fallback_color,
        is_light,
        reveal_progress,
        None,
    )
}

thread_local! {
    static COMPILED_TEX_CACHE: RefCell<HashMap<(String, bool), Arc<CompiledFormula>>> =
        RefCell::new(HashMap::new());
}

pub(crate) fn cached_compile_formula(raw_latex: &str, display: bool) -> Arc<CompiledFormula> {
    COMPILED_TEX_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if let Some(hit) = map.get(&(raw_latex.to_owned(), display)) {
            return Arc::clone(hit);
        }
        let compiled = Arc::new(compile_formula(raw_latex, display));
        if map.len() > 256 {
            map.clear();
        }
        map.insert((raw_latex.to_owned(), display), Arc::clone(&compiled));
        compiled
    })
}

/// 在画布 `(cx, cy)` 居中绘制预编译的 `CompiledFormula`（严格遵守 `TexLayoutResult` 左上角原点 Y-down 契约，支持从左到右矢量书写进度 `reveal_progress`）。
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_compiled_formula(
    mut p: Painter,
    compiled: &CompiledFormula,
    cx: f32,
    cy: f32,
    font_px: f32,
    fallback_color: Hsla,
    is_light: bool,
    reveal_progress: f32,
    text_color: Option<Hsla>,
) -> Painter {
    let progress = reveal_progress.clamp(0.0, 1.0);
    if progress <= 0.001 {
        return p;
    }
    let layout = &compiled.layout;
    if !layout.valid || layout.items.is_empty() {
        let fallback_text = compiled.cleaned_tex.trim_matches('$');
        return p
            .font(&format!("400 {:.1}px \"Times New Roman\", serif", font_px))
            .fill_color(fallback_color.opacity(progress))
            .text_align(CanvasTextAlign::Center)
            .text_baseline(CanvasTextBaseline::Middle)
            .fill_text(fallback_text, cx, cy);
    }

    let ox = cx - (layout.width as f32 * font_px) * 0.5;
    let oy = cy - (layout.total_height as f32 * font_px) * 0.5;
    let layout_w = (layout.width as f32).max(1e-3);
    let default_text_color = text_color.unwrap_or_else(|| {
        if is_light {
            rgba_hex(0x0f172a, 1.0)
        } else {
            rgba_hex(0xf8fafc, 1.0)
        }
    });

    for item in &layout.items {
        let (alpha, dy) = if progress >= 0.999 {
            (1.0_f32, 0.0_f32)
        } else {
            let u = (item.x as f32 / layout_w).clamp(0.0, 1.0);
            let raw = ((progress * 1.18 - u) / 0.18).clamp(0.0, 1.0);
            let eased = 1.0 - (1.0 - raw).powi(3);
            if eased <= 0.01 {
                continue;
            }
            (eased, (1.0 - eased) * 3.0)
        };
        p = paint_tex_item(
            p,
            item,
            ox,
            oy + dy,
            font_px,
            default_text_color.opacity(alpha),
            alpha,
            is_light,
        );
    }
    p
}

fn tex_font_css(font_name: Option<&str>, ch: &str, px_size: f32) -> String {
    let is_cjk = ch
        .chars()
        .any(|c| matches!(c, '\u{2E80}'..='\u{9FFF}' | '\u{FF00}'..='\u{FFEF}'));
    if is_cjk {
        let weight = if font_name.is_some_and(|f| f.contains("Bold")) {
            "600"
        } else {
            "400"
        };
        return format!(
            "{weight} {px_size:.1}px \"PingFang SC\", \"Hiragino Sans GB\", \"Noto Sans CJK SC\", sans-serif"
        );
    }

    let font = font_name.unwrap_or("Main-Regular");
    let italic = font.contains("Italic");
    let bold = font.contains("Bold");
    let style = if italic { "italic " } else { "" };
    let weight = if bold { "700" } else { "400" };
    let family = if font.contains("AMS") {
        "\"KaTeX_AMS\", \"KaTeX_Main\", serif"
    } else if font.contains("Caligraphic") {
        "\"KaTeX_Caligraphic\", \"KaTeX_Main\", serif"
    } else if font.contains("Fraktur") {
        "\"KaTeX_Fraktur\", \"KaTeX_Main\", serif"
    } else if font.contains("Script") {
        "\"KaTeX_Script\", \"KaTeX_Main\", serif"
    } else if font.contains("Size4") {
        "\"KaTeX_Size4\", \"KaTeX_Main\", serif"
    } else if font.contains("Size3") {
        "\"KaTeX_Size3\", \"KaTeX_Main\", serif"
    } else if font.contains("Size2") {
        "\"KaTeX_Size2\", \"KaTeX_Main\", serif"
    } else if font.contains("Size1") {
        "\"KaTeX_Size1\", \"KaTeX_Main\", serif"
    } else if font.contains("Typewriter") {
        "\"KaTeX_Typewriter\", Menlo, monospace"
    } else if font.contains("SansSerif") {
        "\"KaTeX_SansSerif\", sans-serif"
    } else if font.contains("Math") {
        "\"KaTeX_Math\", \"KaTeX_Main\", \"Times New Roman\", serif"
    } else {
        "\"KaTeX_Main\", \"Times New Roman\", serif"
    };
    format!("{style}{weight} {px_size:.1}px {family}")
}

fn paint_tex_item(
    mut p: Painter,
    item: &TexLayoutItem,
    ox: f32,
    oy: f32,
    font_px: f32,
    default_color: Hsla,
    alpha_scale: f32,
    is_light: bool,
) -> Painter {
    let color = if item.color.len() >= 3
        && (item.color[0] > 0.0 || item.color[1] > 0.0 || item.color[2] > 0.0)
    {
        Rgba {
            r: item.color[0] as f32,
            g: item.color[1] as f32,
            b: item.color[2] as f32,
            a: item.color.get(3).copied().unwrap_or(1.0) as f32 * alpha_scale,
        }
        .into()
    } else {
        default_color
    };

    let ix = ox + item.x as f32 * font_px;
    let iy = oy + item.y as f32 * font_px;
    match item.kind.as_str() {
        "glyph" => {
            let scale = item.scale.unwrap_or(1.0) as f32;
            let px_size = (font_px * scale).max(6.0);
            let ch = item
                .text
                .clone()
                .or_else(|| {
                    item.char_code
                        .and_then(char::from_u32)
                        .map(|c| c.to_string())
                })
                .unwrap_or_default();
            if ch.is_empty() {
                return p;
            }
            let font_css = tex_font_css(item.font.as_deref(), &ch, px_size);
            let halo = if is_light {
                Hsla::from(Rgba {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 0.92 * alpha_scale,
                })
            } else {
                Hsla::from(Rgba {
                    r: 0.07,
                    g: 0.09,
                    b: 0.13,
                    a: 0.92 * alpha_scale,
                })
            };
            p.save()
                .font(&font_css)
                .text_align(CanvasTextAlign::Left)
                .text_baseline(CanvasTextBaseline::Alphabetic)
                .line_join(LineJoin::Round)
                .line_cap(LineCap::Round)
                .stroke_color(halo)
                .line_width(3.0)
                .stroke_text(&ch, ix, iy)
                .fill_color(color)
                .fill_text(&ch, ix, iy)
                .restore()
        }
        "line" => {
            let w = item.width.unwrap_or(0.0) as f32 * font_px;
            let thick = (item.thickness.unwrap_or(0.04) as f32 * font_px).max(1.0);
            p.stroke_color(color)
                .line_width(thick)
                .begin_path()
                .move_to(ix, iy)
                .line_to(ix + w, iy)
                .stroke()
        }
        "rect" => {
            let w = item.width.unwrap_or(0.0) as f32 * font_px;
            let h = item.height.unwrap_or(0.0) as f32 * font_px;
            p.fill_color(color)
                .fill_rect(ix, iy, w.max(0.5), h.max(0.5))
        }
        "path" => {
            if let Some(cmds) = &item.commands {
                p = p.begin_path();
                for TexPathCmd {
                    op,
                    x,
                    y,
                    x1,
                    y1,
                    x2,
                    y2,
                } in cmds
                {
                    match op.as_str() {
                        "M" => {
                            p = p.move_to(
                                ix + x.unwrap_or(0.0) as f32 * font_px,
                                iy + y.unwrap_or(0.0) as f32 * font_px,
                            )
                        }
                        "L" => {
                            p = p.line_to(
                                ix + x.unwrap_or(0.0) as f32 * font_px,
                                iy + y.unwrap_or(0.0) as f32 * font_px,
                            )
                        }
                        "Q" => {
                            p = p.quadratic_curve_to(
                                point(
                                    px(ix + x1.unwrap_or(0.0) as f32 * font_px),
                                    px(iy + y1.unwrap_or(0.0) as f32 * font_px),
                                ),
                                point(
                                    px(ix + x.unwrap_or(0.0) as f32 * font_px),
                                    px(iy + y.unwrap_or(0.0) as f32 * font_px),
                                ),
                            );
                        }
                        "C" => {
                            p = p.bezier_curve_to(
                                point(
                                    px(ix + x1.unwrap_or(0.0) as f32 * font_px),
                                    px(iy + y1.unwrap_or(0.0) as f32 * font_px),
                                ),
                                point(
                                    px(ix + x2.unwrap_or(0.0) as f32 * font_px),
                                    px(iy + y2.unwrap_or(0.0) as f32 * font_px),
                                ),
                                point(
                                    px(ix + x.unwrap_or(0.0) as f32 * font_px),
                                    px(iy + y.unwrap_or(0.0) as f32 * font_px),
                                ),
                            );
                        }
                        "Z" => p = p.close_path(),
                        _ => {}
                    }
                }
                if item.fill.unwrap_or(true) {
                    p = p.fill_color(color).fill();
                } else {
                    p = p.stroke_color(color).line_width(1.2).stroke();
                }
            }
            p
        }
        _ => p,
    }
}

/// 在画布 `(cx, cy)` 居中排版并绘制纯 Rust TeX 数学公式（带线程局部编译缓存）。
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn draw_latex_formula(
    p: Painter,
    _tex: &mut TutorTex,
    raw_latex: &str,
    cx: f32,
    cy: f32,
    font_px: f32,
    fallback_color: Hsla,
    is_light: bool,
) -> Painter {
    let compiled = cached_compile_formula(raw_latex, true);
    draw_compiled_formula(
        p,
        &compiled,
        cx,
        cy,
        font_px,
        fallback_color,
        is_light,
        1.0,
        None,
    )
}

/// 在画板 `body` 内绘制 TeX 公式：自动按可用宽度限宽缩放并将中心内推至视口安全区内，避免双栏窄画板裁切。
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_latex_formula_fitted(
    p: Painter,
    _tex: &mut TutorTex,
    raw_latex: &str,
    cx: f32,
    cy: f32,
    font_px: f32,
    fallback_color: Hsla,
    is_light: bool,
    body: tutorlang::CanvasRect,
) -> Painter {
    let compiled = cached_compile_formula(raw_latex, true);
    let pad_x = 12.0_f32;
    let pad_y = 8.0_f32;
    let max_w = (body.width as f32 - pad_x * 2.0).max(40.0);
    let max_h = (body.height as f32 - pad_y * 2.0).max(24.0);
    let (eff_px, hw, hh) = if compiled.layout.valid && compiled.layout.width > 1e-4 {
        let nat_w = compiled.layout.width as f32 * font_px;
        let nat_h = compiled.layout.total_height as f32 * font_px;
        let scale_w = if nat_w > max_w { max_w / nat_w } else { 1.0 };
        let scale_h = if nat_h > max_h { max_h / nat_h } else { 1.0 };
        let scale = scale_w.min(scale_h);
        let px_fit = (font_px * scale).max(9.0);
        (
            px_fit,
            (compiled.layout.width as f32 * px_fit) * 0.5,
            (compiled.layout.total_height as f32 * px_fit) * 0.5,
        )
    } else {
        let est_w = (compiled.cleaned_tex.chars().count().max(2) as f32) * font_px * 0.52;
        let px_fit = if est_w > max_w {
            (font_px * (max_w / est_w)).max(9.0)
        } else {
            font_px
        };
        (px_fit, (est_w.min(max_w)) * 0.5, px_fit * 0.7)
    };
    let left_min = body.x as f32 + pad_x + hw;
    let right_max = (body.x + body.width) as f32 - pad_x - hw;
    let clamped_cx = if left_min <= right_max {
        cx.clamp(left_min, right_max)
    } else {
        body.x as f32 + body.width as f32 * 0.5
    };
    let top_min = body.y as f32 + pad_y + hh;
    let bot_max = (body.y + body.height) as f32 - pad_y - hh;
    let clamped_cy = if top_min <= bot_max {
        cy.clamp(top_min, bot_max)
    } else {
        body.y as f32 + body.height as f32 * 0.5
    };
    draw_compiled_formula(
        p,
        &compiled,
        clamped_cx,
        clamped_cy,
        eff_px,
        fallback_color,
        is_light,
        1.0,
        None,
    )
}
