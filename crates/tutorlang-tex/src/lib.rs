use ratex_layout::{LayoutOptions, layout, to_display_list, validate_layout};
use ratex_types::{Color as TexColor, DisplayItem, DisplayList, MathStyle, PathCommand};
use serde_json::{Value, json};
use tutorlang_ir::{
    CompiledFormula, NodeGeom, SceneNode, TexLayoutItem, TexLayoutResult, TexPartBox, TexPathCmd,
    Transform2D,
};

/// 纯 Rust TeX 公式排版入口：输出结构化原语或 JSON 字符串。
#[derive(Clone, Debug, Default)]
pub struct TutorTex {
    width: f64,
    height: f64,
    depth: f64,
    primitive_count: u32,
    valid: bool,
    last_error: String,
}

/// 将含 `\span{name}{expr}` 标记的 LaTeX 拆解为带稳定 ID 与横向偏移的 V2 `SceneNode` 列表。
pub fn tex_to_scene_nodes(formula_id: &str, raw_tex: &str, font_size: f64) -> Vec<SceneNode> {
    let segments = split_tex_parts(raw_tex);
    let mut widths: Vec<f64> = Vec::with_capacity(segments.len());
    let mut total_w = 0.0_f64;
    for (_, expr) in &segments {
        let lay = layout_tex(expr, true);
        let w = if lay.valid && lay.width > 0.0 {
            lay.width * font_size
        } else {
            expr.chars().count().max(1) as f64 * font_size * 0.55
        };
        widths.push(w);
        total_w += w;
    }

    let mut cursor_x = -total_w * 0.5;
    let mut out = Vec::with_capacity(segments.len());
    for ((idx, (part_name, expr)), w) in segments.into_iter().enumerate().zip(widths) {
        let cx = cursor_x + w * 0.5;
        cursor_x += w;
        let id = match &part_name {
            Some(name) => format!("{formula_id}::span::{name}"),
            None => format!("{formula_id}::seg::{idx}"),
        };
        out.push(SceneNode {
            id,
            transform: Transform2D::translate(cx, 0.0),
            opacity: 1.0,
            stroke: None,
            fill: None,
            label: None,
            geom: NodeGeom::TexGroup {
                part: part_name,
                tex: expr,
                font_size,
            },
            drag: None,
            emerge_from: None,
        });
    }
    out
}

fn split_tex_parts(raw: &str) -> Vec<(Option<String>, String)> {
    let bytes = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut plain_start = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"\\span{") {
            if i > plain_start {
                let seg = raw[plain_start..i].trim();
                if !seg.is_empty() {
                    out.push((None, seg.to_owned()));
                }
            }
            let name_start = i + 6;
            if let Some(name_rel_end) = raw[name_start..].find('}') {
                let name = raw[name_start..name_start + name_rel_end].to_owned();
                let body_brace = name_start + name_rel_end + 1;
                if body_brace < bytes.len() && bytes[body_brace] == b'{' {
                    let mut depth = 0i32;
                    let mut j = body_brace;
                    while j < bytes.len() {
                        match bytes[j] {
                            b'{' => depth += 1,
                            b'}' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                        j += 1;
                    }
                    if depth == 0 {
                        let body = raw[body_brace + 1..j].to_owned();
                        out.push((Some(name), body));
                        i = j + 1;
                        plain_start = i;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    if plain_start < raw.len() {
        let tail = raw[plain_start..].trim();
        if !tail.is_empty() {
            out.push((None, tail.to_owned()));
        }
    }
    if out.is_empty() {
        out.push((None, raw.to_owned()));
    }
    out
}

fn parse_span_tag_key_and_color(tag: &str) -> (Option<String>, Option<String>) {
    let trimmed = tag.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    let is_hex = |s: &str| s.starts_with('#') && (s.len() == 7 || s.len() == 4);
    if let Some((k, c)) = trimmed.split_once(':') {
        let key = (!k.trim().is_empty()).then(|| k.trim().to_owned());
        let color = is_hex(c.trim()).then(|| c.trim().to_owned());
        return (key, color);
    }
    if is_hex(trimmed) {
        return (None, Some(trimmed.to_owned()));
    }
    (Some(trimmed.to_owned()), None)
}

/// 将 TeX 公式中的 `\span{tag}{expr}` 转换为 RaTeX 可直接渲染的 `\textcolor{#hex}{expr}`（无色时展开为 `{expr}`）。
pub fn convert_span_markup_for_tex(raw: &str) -> String {
    if !raw.contains("\\span{") {
        return raw.to_owned();
    }
    let mut out = raw.to_owned();
    loop {
        let Some(idx) = out.find("\\span{") else {
            break;
        };
        let rest = &out[idx + 6..];
        let Some(name_end) = rest.find('}') else {
            break;
        };
        let tag = rest[..name_end].to_owned();
        let after_name = &rest[name_end + 1..];
        if !after_name.starts_with('{') {
            break;
        }
        let mut depth = 0usize;
        let mut close_pos = None;
        for (i, ch) in after_name.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close_pos = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(cpos) = close_pos else { break };
        let inner = after_name[1..cpos].to_owned();
        let (_, color_hex) = parse_span_tag_key_and_color(&tag);
        let replacement = match color_hex {
            Some(hex) => format!("\\textcolor{{{hex}}}{{{inner}}}"),
            None => format!("{{{inner}}}"),
        };
        let total_len = 6 + name_end + 1 + cpos + 1;
        out.replace_range(idx..idx + total_len, &replacement);
    }
    out
}

/// 一次性编译公式为不可变 `CompiledFormula`：
/// - 完整排版一次以保持真实 TeX 字距与对齐；
/// - 同时保留所有 `\span{name}{expr}` 与 `\span{name:color}{expr}` 的子包围盒（em 单位，与 `TexLayoutResult` 同坐标系）。
pub fn compile_formula(raw_tex: &str, display: bool) -> CompiledFormula {
    let raw_segments = split_tex_parts(raw_tex);
    let mut segments: Vec<(Option<String>, String)> = Vec::with_capacity(raw_segments.len());
    let mut cleaned_tex = String::with_capacity(raw_tex.len());
    for (part_tag, expr) in raw_segments {
        if let Some(tag) = part_tag {
            let (part_key, color_hex) = parse_span_tag_key_and_color(&tag);
            if let Some(hex) = color_hex {
                cleaned_tex.push_str("\\textcolor{");
                cleaned_tex.push_str(&hex);
                cleaned_tex.push_str("}{");
                cleaned_tex.push_str(&expr);
                cleaned_tex.push('}');
            } else {
                cleaned_tex.push('{');
                cleaned_tex.push_str(&expr);
                cleaned_tex.push('}');
            }
            segments.push((part_key, expr));
        } else {
            cleaned_tex.push_str(&expr);
            segments.push((None, expr));
        }
    }
    let layout = layout_tex(&cleaned_tex, display);

    let mut seg_widths = Vec::with_capacity(segments.len());
    let mut sum_w = 0.0_f64;
    for (_, expr) in &segments {
        let lay = layout_tex(expr, display);
        let w = if lay.valid && lay.width > 0.0 {
            lay.width
        } else {
            expr.chars().count().max(1) as f64 * 0.55
        };
        seg_widths.push(w);
        sum_w += w;
    }

    let scale_x = if layout.valid && layout.width > 0.0 && sum_w > 0.0 {
        layout.width / sum_w
    } else {
        1.0
    };
    let box_h = if layout.valid && layout.total_height > 0.0 {
        layout.total_height
    } else {
        1.0
    };

    let mut cursor_x = 0.0_f64;
    let mut parts = Vec::new();
    for ((part_name, _), raw_w) in segments.into_iter().zip(seg_widths) {
        let w = raw_w * scale_x;
        if let Some(name) = part_name {
            parts.push(TexPartBox {
                name,
                x: cursor_x,
                y: 0.0,
                width: w,
                height: box_h,
            });
        }
        cursor_x += w;
    }

    CompiledFormula {
        raw_tex: raw_tex.to_owned(),
        cleaned_tex,
        display,
        layout,
        parts,
    }
}

/// 无状态快速排版入口。
pub fn layout_tex(tex: &str, display: bool) -> TexLayoutResult {
    match typeset_display_list(tex, display) {
        Ok(list) => TexLayoutResult {
            valid: true,
            error: None,
            width: list.width,
            height: list.height,
            depth: list.depth,
            total_height: list.height + list.depth,
            items: list.items.iter().map(display_item_to_layout_item).collect(),
        },
        Err(err) => TexLayoutResult {
            valid: false,
            error: Some(err),
            width: 0.0,
            height: 0.0,
            depth: 0.0,
            total_height: 0.0,
            items: Vec::new(),
        },
    }
}

impl TutorTex {
    pub fn new() -> Self {
        Self::default()
    }

    /// 解析并排版 LaTeX 字符串，直接返回结构化结果（不修改实例缓存）。
    pub fn layout_data(&self, tex: &str, display: bool) -> TexLayoutResult {
        layout_tex(tex, display)
    }

    /// 解析并排版 LaTeX 字符串，更新实例统计缓存并返回 JSON 字符串。
    pub fn layout(&mut self, tex: &str, display: bool) -> String {
        match typeset_display_list(tex, display) {
            Ok(list) => {
                self.width = list.width;
                self.height = list.height;
                self.depth = list.depth;
                self.primitive_count = list.items.len() as u32;
                self.valid = true;
                self.last_error.clear();

                let items: Vec<Value> = list.items.iter().map(display_item_to_json).collect();
                json!({
                    "valid": true,
                    "width": list.width,
                    "height": list.height,
                    "depth": list.depth,
                    "totalHeight": list.height + list.depth,
                    "items": items,
                })
                .to_string()
            }
            Err(err) => {
                self.width = 0.0;
                self.height = 0.0;
                self.depth = 0.0;
                self.primitive_count = 0;
                self.valid = false;
                self.last_error = err.clone();

                json!({
                    "valid": false,
                    "error": err,
                    "width": 0.0,
                    "height": 0.0,
                    "depth": 0.0,
                    "totalHeight": 0.0,
                    "items": [],
                })
                .to_string()
            }
        }
    }

    /// 测量公式在指定字号下的包围盒 `[width, height, depth, totalHeight]`。
    pub fn measure(&mut self, tex: &str, display: bool, font_size: f64) -> Vec<f64> {
        let scale = if font_size.is_finite() && font_size > 0.0 {
            font_size
        } else {
            1.0
        };
        match typeset_display_list(tex, display) {
            Ok(list) => {
                self.width = list.width;
                self.height = list.height;
                self.depth = list.depth;
                self.primitive_count = list.items.len() as u32;
                self.valid = true;
                self.last_error.clear();
                vec![
                    list.width * scale,
                    list.height * scale,
                    list.depth * scale,
                    (list.height + list.depth) * scale,
                ]
            }
            Err(err) => {
                self.width = 0.0;
                self.height = 0.0;
                self.depth = 0.0;
                self.primitive_count = 0;
                self.valid = false;
                self.last_error = err;
                vec![0.0, 0.0, 0.0, 0.0]
            }
        }
    }

    pub fn width(&self) -> f64 {
        self.width
    }

    pub fn height(&self) -> f64 {
        self.height
    }

    pub fn depth(&self) -> f64 {
        self.depth
    }

    pub fn total_height(&self) -> f64 {
        self.height + self.depth
    }

    pub fn primitive_count(&self) -> u32 {
        self.primitive_count
    }

    pub fn valid(&self) -> bool {
        self.valid
    }

    pub fn last_error(&self) -> &str {
        &self.last_error
    }
}

fn typeset_display_list(tex: &str, display: bool) -> Result<DisplayList, String> {
    let nodes = ratex_parser::parse(tex).map_err(|e| format!("parse error: {e:?}"))?;
    let options = LayoutOptions {
        style: if display {
            MathStyle::Display
        } else {
            MathStyle::Text
        },
        color: TexColor::BLACK,
        ..LayoutOptions::default()
    };
    let root = layout(&nodes, &options);
    validate_layout(&root).map_err(|e| format!("layout validation error: {e:?}"))?;
    let list = to_display_list(&root);
    if !(list.width.is_finite() && list.height.is_finite() && list.depth.is_finite()) {
        return Err("non-finite bounding box".to_owned());
    }
    Ok(list)
}

fn color_to_vec(color: &TexColor) -> Vec<f64> {
    vec![
        color.r as f64,
        color.g as f64,
        color.b as f64,
        color.a as f64,
    ]
}

fn path_command_to_cmd(cmd: &PathCommand) -> TexPathCmd {
    match *cmd {
        PathCommand::MoveTo { x, y } => TexPathCmd {
            op: "M".to_owned(),
            x: Some(x),
            y: Some(y),
            ..Default::default()
        },
        PathCommand::LineTo { x, y } => TexPathCmd {
            op: "L".to_owned(),
            x: Some(x),
            y: Some(y),
            ..Default::default()
        },
        PathCommand::QuadTo { x1, y1, x, y } => TexPathCmd {
            op: "Q".to_owned(),
            x1: Some(x1),
            y1: Some(y1),
            x: Some(x),
            y: Some(y),
            ..Default::default()
        },
        PathCommand::CubicTo {
            x1,
            y1,
            x2,
            y2,
            x,
            y,
        } => TexPathCmd {
            op: "C".to_owned(),
            x1: Some(x1),
            y1: Some(y1),
            x2: Some(x2),
            y2: Some(y2),
            x: Some(x),
            y: Some(y),
        },
        PathCommand::Close => TexPathCmd {
            op: "Z".to_owned(),
            ..Default::default()
        },
    }
}

fn display_item_to_layout_item(item: &DisplayItem) -> TexLayoutItem {
    match item {
        DisplayItem::GlyphPath {
            x,
            y,
            scale,
            font,
            char_code,
            color,
        } => {
            let text = char::from_u32(*char_code)
                .map(|c| c.to_string())
                .unwrap_or_default();
            TexLayoutItem {
                kind: "glyph".to_owned(),
                x: *x,
                y: *y,
                color: color_to_vec(color),
                scale: Some(*scale),
                font: Some(font.clone()),
                char_code: Some(*char_code),
                text: Some(text),
                ..Default::default()
            }
        }
        DisplayItem::Line {
            x,
            y,
            width,
            thickness,
            color,
            ..
        } => TexLayoutItem {
            kind: "line".to_owned(),
            x: *x,
            y: *y,
            color: color_to_vec(color),
            width: Some(*width),
            thickness: Some(*thickness),
            ..Default::default()
        },
        DisplayItem::Rect {
            x,
            y,
            width,
            height,
            color,
        } => TexLayoutItem {
            kind: "rect".to_owned(),
            x: *x,
            y: *y,
            color: color_to_vec(color),
            width: Some(*width),
            height: Some(*height),
            ..Default::default()
        },
        DisplayItem::Path {
            x,
            y,
            commands,
            fill,
            color,
        } => TexLayoutItem {
            kind: "path".to_owned(),
            x: *x,
            y: *y,
            color: color_to_vec(color),
            fill: Some(*fill),
            commands: Some(commands.iter().map(path_command_to_cmd).collect()),
            ..Default::default()
        },
    }
}

fn color_to_json(color: &TexColor) -> Value {
    json!([color.r, color.g, color.b, color.a])
}

fn path_command_to_json(cmd: &PathCommand) -> Value {
    match *cmd {
        PathCommand::MoveTo { x, y } => json!({ "op": "M", "x": x, "y": y }),
        PathCommand::LineTo { x, y } => json!({ "op": "L", "x": x, "y": y }),
        PathCommand::QuadTo { x1, y1, x, y } => {
            json!({ "op": "Q", "x1": x1, "y1": y1, "x": x, "y": y })
        }
        PathCommand::CubicTo {
            x1,
            y1,
            x2,
            y2,
            x,
            y,
        } => json!({ "op": "C", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x": x, "y": y }),
        PathCommand::Close => json!({ "op": "Z" }),
    }
}

fn display_item_to_json(item: &DisplayItem) -> Value {
    match item {
        DisplayItem::GlyphPath {
            x,
            y,
            scale,
            font,
            char_code,
            color,
        } => {
            let text = char::from_u32(*char_code)
                .map(|c| c.to_string())
                .unwrap_or_default();
            json!({
                "type": "glyph",
                "x": x,
                "y": y,
                "scale": scale,
                "font": font,
                "charCode": char_code,
                "text": text,
                "color": color_to_json(color),
            })
        }
        DisplayItem::Line {
            x,
            y,
            width,
            thickness,
            color,
            ..
        } => json!({
            "type": "line",
            "x": x,
            "y": y,
            "width": width,
            "thickness": thickness,
            "color": color_to_json(color),
        }),
        DisplayItem::Rect {
            x,
            y,
            width,
            height,
            color,
        } => json!({
            "type": "rect",
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "color": color_to_json(color),
        }),
        DisplayItem::Path {
            x,
            y,
            commands,
            fill,
            color,
        } => {
            let cmds: Vec<Value> = commands.iter().map(path_command_to_json).collect();
            json!({
                "type": "path",
                "x": x,
                "y": y,
                "fill": fill,
                "color": color_to_json(color),
                "commands": cmds,
            })
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// 剥离普通标题/正文中的 `\span{name}{content}` 标记，返回干净可读文本（不改动正常花括号）。
pub fn strip_span_markup(raw: &str) -> String {
    let mut out = raw.to_owned();
    loop {
        let Some(idx) = out.find("\\span{") else {
            break;
        };
        let rest = &out[idx + 6..];
        let Some(name_end) = rest.find('}') else {
            break;
        };
        let after_name = &rest[name_end + 1..];
        if !after_name.starts_with('{') {
            break;
        }
        let mut depth = 0usize;
        let mut close_pos = None;
        for (i, ch) in after_name.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close_pos = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(cpos) = close_pos else { break };
        let inner = after_name[1..cpos].to_owned();
        let total_len = 6 + name_end + 1 + cpos + 1;
        out.replace_range(idx..idx + total_len, &inner);
    }
    out
}
