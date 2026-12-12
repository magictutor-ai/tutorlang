use nsh_core::prelude::register_font;

/// 正文与标题默认界面字体（统一无衬线系统字体，避免平台字体回退警告）。
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "windows"))]
pub const PROSE_UI_FONT: &str = "sans-serif";
#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "windows")))]
pub const PROSE_UI_FONT: &str = "Noto Sans";

pub(crate) const BOARD_AXIS_FONT: &str = "sans-serif";

/// 画板内可读文字的跨端硬下限（pt），防止移动端或窄画板按逻辑画板等比缩糊。
pub(crate) const BOARD_MIN_FONT_PT: f64 = 10.0;

/// 逻辑画板缩放（`screen_pt = logical_size * unit`）下的反算逻辑字号，确保屏幕实绘字号不低于 `min_screen_pt`。
pub(crate) fn clamp_logical_font_size(logical_size: f64, unit: f64, min_screen_pt: f64) -> f64 {
    let u = unit.max(1e-4);
    logical_size.max(min_screen_pt / u)
}

/// 2D 屏幕直绘文字（`text` / `tex` / 图元标注）的窄画板轻量紧凑缩放（`body_w < 380pt` 平滑微缩，硬保底 `10pt`）。
pub(crate) fn responsive_board_font_pt(base_pt: f64, body_w: f64) -> f64 {
    let scale = if body_w < 380.0 {
        (body_w / 380.0).clamp(0.86, 1.0)
    } else {
        1.0
    };
    (base_pt * scale).max(BOARD_MIN_FONT_PT)
}

const KATEX_FONTS: &[&[u8]] = &[
    include_bytes!("../assets/fonts/katex/KaTeX_AMS-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Caligraphic-Bold.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Caligraphic-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Fraktur-Bold.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Fraktur-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Main-Bold.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Main-BoldItalic.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Main-Italic.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Main-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Math-BoldItalic.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Math-Italic.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_SansSerif-Bold.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_SansSerif-Italic.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_SansSerif-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Script-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Size1-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Size2-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Size3-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Size4-Regular.ttf"),
    include_bytes!("../assets/fonts/katex/KaTeX_Typewriter-Regular.ttf"),
];

/// 在进程生命周期内一次性注册全套 KaTeX TrueType 字体。
pub fn ensure_katex_fonts_registered() {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    REGISTERED.call_once(|| {
        for bytes in KATEX_FONTS {
            std::mem::drop(register_font(*bytes));
        }
    });
}
