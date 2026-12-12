use nsh_core::prelude::{Hsla, Rgba};
use tutorlang::{ColorRgba, SceneColor};

pub fn hsla_from_rgba(c: ColorRgba, alpha_mul: f32) -> Hsla {
    Rgba {
        r: c.r as f32 / 255.0,
        g: c.g as f32 / 255.0,
        b: c.b as f32 / 255.0,
        a: (c.a as f32 / 255.0 * alpha_mul).clamp(0.0, 1.0),
    }
    .into()
}

pub fn rgba_hex(hex: u32, a: f32) -> Hsla {
    Rgba {
        r: ((hex >> 16) & 0xff) as f32 / 255.0,
        g: ((hex >> 8) & 0xff) as f32 / 255.0,
        b: (hex & 0xff) as f32 / 255.0,
        a: a.clamp(0.0, 1.0),
    }
    .into()
}

pub fn scene_color_to_hsla(c: SceneColor, alpha_mul: f64) -> Hsla {
    Rgba {
        r: c.r as f32,
        g: c.g as f32,
        b: c.b as f32,
        a: (c.a * alpha_mul).clamp(0.0, 1.0) as f32,
    }
    .into()
}

/// 按 Rec.709 相对亮度判定视口背景属于亮场还是暗场（用于自动反转坐标轴、刻度和标注描边）。
pub fn scene_color_is_light(c: SceneColor) -> bool {
    0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b > 0.45
}
