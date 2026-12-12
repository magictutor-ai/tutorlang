use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorRgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl ColorRgba {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    pub fn with_alpha(self, alpha: f64) -> Self {
        let clamped = alpha.clamp(0.0, 1.0);
        let scaled = ((self.a as f64) * clamped).round().clamp(0.0, 255.0) as u8;
        Self { a: scaled, ..self }
    }

    pub fn to_css(self) -> String {
        if self.a == 255 {
            format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
        } else {
            format!(
                "rgba({}, {}, {}, {:.3})",
                self.r,
                self.g,
                self.b,
                self.a as f64 / 255.0
            )
        }
    }
}

pub fn parse_color_json(val: Option<&JsonValue>, fallback: ColorRgba) -> ColorRgba {
    let Some(v) = val else { return fallback };
    match v {
        JsonValue::String(s) => resolve_color(Some(s), fallback),
        JsonValue::Array(arr) if arr.len() >= 3 => {
            let r = arr[0].as_f64().unwrap_or(0.0);
            let g = arr[1].as_f64().unwrap_or(0.0);
            let b = arr[2].as_f64().unwrap_or(0.0);
            let scale = if r <= 1.0 && g <= 1.0 && b <= 1.0 {
                255.0
            } else {
                1.0
            };
            let a = arr.get(3).and_then(|x| x.as_f64()).unwrap_or(1.0);
            ColorRgba::new(
                (r * scale).round().clamp(0.0, 255.0) as u8,
                (g * scale).round().clamp(0.0, 255.0) as u8,
                (b * scale).round().clamp(0.0, 255.0) as u8,
                (a.clamp(0.0, 1.0) * 255.0).round() as u8,
            )
        }
        _ => fallback,
    }
}

pub fn resolve_color(spec: Option<&str>, fallback: ColorRgba) -> ColorRgba {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return fallback;
    };
    if let Some(hex) = raw.strip_prefix('#') {
        if let Some(parsed) = parse_hex(hex) {
            return parsed;
        }
    }
    tutorlang_ir::named_color_hex(raw)
        .and_then(|h| parse_hex(h.trim_start_matches('#')))
        .unwrap_or(fallback)
}

fn parse_hex(hex: &str) -> Option<ColorRgba> {
    match hex.len() {
        3 => {
            let b = hex.as_bytes();
            let r = u8::from_str_radix(std::str::from_utf8(&[b[0], b[0]]).ok()?, 16).ok()?;
            let g = u8::from_str_radix(std::str::from_utf8(&[b[1], b[1]]).ok()?, 16).ok()?;
            let bl = u8::from_str_radix(std::str::from_utf8(&[b[2], b[2]]).ok()?, 16).ok()?;
            Some(ColorRgba::new(r, g, bl, 255))
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            Some(ColorRgba::new(r, g, b, 255))
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            Some(ColorRgba::new(r, g, b, a))
        }
        _ => None,
    }
}
