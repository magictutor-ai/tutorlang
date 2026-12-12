use tutorlang_ir::ScriptCommand;
use tutorlang_tex::TutorTex;

use crate::layout::{DecodedCommand, DocNodeStore};

pub const DEFAULT_WORLD_BOUNDS: [f64; 4] = [-6.0, 6.0, -4.5, 4.5];

pub struct LatexPartSlice {
    pub offset_x: f64,
    pub width: f64,
    pub total_w: f64,
    pub total_h: f64,
}

pub fn strip_part_macros(input: &str) -> String {
    let mut out = input.to_owned();
    for _ in 0..24 {
        let Some(idx) = out.find("\\span{") else {
            break;
        };
        let bytes = out.as_bytes();
        let mut pos = idx + 6;
        let mut depth = 1usize;
        while pos < bytes.len() && depth > 0 {
            if bytes[pos] == b'{' {
                depth += 1;
            } else if bytes[pos] == b'}' {
                depth -= 1;
            }
            pos += 1;
        }
        if depth != 0 || pos >= bytes.len() || bytes[pos] != b'{' {
            break;
        }
        let body_start = pos + 1;
        pos = body_start;
        depth = 1;
        while pos < bytes.len() && depth > 0 {
            if bytes[pos] == b'{' {
                depth += 1;
            } else if bytes[pos] == b'}' {
                depth -= 1;
            }
            pos += 1;
        }
        if depth != 0 {
            break;
        }
        let inner = out[body_start..pos - 1].to_owned();
        out = format!("{}{{{}}}{}", &out[..idx], inner, &out[pos..]);
    }
    out
}

pub fn extract_latex_part_strings(
    raw_latex: &str,
    part_id: &str,
) -> Option<(String, String, String)> {
    let mut scan = 0usize;
    let bytes = raw_latex.as_bytes();
    while scan < bytes.len() {
        let idx = raw_latex[scan..].find("\\span{").map(|o| scan + o)?;
        let id_start = idx + 6;
        let mut pos = id_start;
        let mut depth = 1usize;
        while pos < bytes.len() && depth > 0 {
            if bytes[pos] == b'{' {
                depth += 1;
            } else if bytes[pos] == b'}' {
                depth -= 1;
            }
            pos += 1;
        }
        if depth != 0 || pos >= bytes.len() || bytes[pos] != b'{' {
            break;
        }
        let current_id = &raw_latex[id_start..pos - 1];
        let body_start = pos + 1;
        pos = body_start;
        depth = 1;
        while pos < bytes.len() && depth > 0 {
            if bytes[pos] == b'{' {
                depth += 1;
            } else if bytes[pos] == b'}' {
                depth -= 1;
            }
            pos += 1;
        }
        if depth != 0 {
            break;
        }
        if current_id == part_id {
            return Some((
                strip_part_macros(raw_latex),
                strip_part_macros(&raw_latex[..idx]),
                strip_part_macros(&raw_latex[body_start..pos - 1]),
            ));
        }
        scan = pos;
    }
    None
}

pub fn measure_latex_part_offset(
    raw_latex: &str,
    part_id: &str,
    font_size: f64,
    tex: &mut TutorTex,
) -> Option<LatexPartSlice> {
    let (full_clean, prefix_clean, part_clean) = extract_latex_part_strings(raw_latex, part_id)?;
    let full_len = full_clean.chars().count().max(1) as f64;
    let mut total_w = (full_len * font_size * 0.55).max(font_size * 1.5);
    let mut total_h = font_size * 1.4;
    let mut offset_x = (prefix_clean.chars().count() as f64 / full_len) * total_w;
    let mut width = ((part_clean.chars().count() as f64 / full_len) * total_w).max(font_size * 0.6);

    if !full_clean.trim().is_empty() {
        let m_full = tex.measure(&full_clean, true, font_size);
        if m_full.len() >= 4 && m_full[0] > 0.0 {
            total_w = m_full[0];
            total_h = total_h.max(m_full[3].max(m_full[1] + m_full[2]));
            let pref_w = if prefix_clean.trim().is_empty() {
                0.0
            } else {
                tex.measure(&prefix_clean, true, font_size)
                    .first()
                    .copied()
                    .unwrap_or(0.0)
            };
            let part_w = if part_clean.trim().is_empty() {
                font_size * 0.6
            } else {
                tex.measure(&part_clean, true, font_size)
                    .first()
                    .copied()
                    .unwrap_or(font_size * 0.6)
            };
            if pref_w >= 0.0 && part_w > 0.0 {
                offset_x = pref_w;
                width = part_w;
            }
        }
    }
    Some(LatexPartSlice {
        offset_x,
        width,
        total_w,
        total_h,
    })
}

/// 统一文档世界容器：管理章节/场景/视图节点树与布局（所有 2D/3D 图形内容由 `SceneProgram` / `SceneTree` 承载）。
#[derive(Clone, Debug, Default)]
pub struct TutorDoc {
    pub store: DocNodeStore,
}

impl TutorDoc {
    pub fn reset(&mut self) {
        self.store.reset();
    }

    pub fn ingest_ir_commands(&mut self, commands: &[ScriptCommand]) {
        let decoded: Vec<DecodedCommand> = commands.iter().map(DecodedCommand::from_ir).collect();
        self.ingest_commands(&decoded);
    }

    pub fn ingest_commands(&mut self, commands: &[DecodedCommand]) {
        self.store.apply_commands(commands);
    }
}
