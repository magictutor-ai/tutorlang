use serde::{Deserialize, Serialize};

/// 显示纯文本字符区间 `[display_start, display_end)` 与口播文本字符区间 `[speech_start, speech_end)` 的映射。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechSpanMap {
    pub display_start: usize,
    pub display_end: usize,
    pub speech_start: usize,
    pub speech_end: usize,
}

/// 解析后的 Markdown 文档块：同时保留干净渲染用 `display_markdown`、纯展示文本 `display_plain`、
/// 口播文本 `speech_text` 以及双向字符映射 `spans`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedSpeechMarkdown {
    pub display_markdown: String,
    pub display_plain: String,
    pub speech_text: String,
    pub spans: Vec<SpeechSpanMap>,
    pub has_inline_speech: bool,
}

impl ParsedSpeechMarkdown {
    /// 将显示纯文本中的字符偏移映射为口播文本中的字符偏移。
    pub fn display_char_to_speech_char(&self, display_char: usize) -> usize {
        let d_len = self.display_plain.chars().count();
        let s_len = self.speech_text.chars().count();
        if d_len == 0 || s_len == 0 {
            return 0;
        }
        let target = display_char.min(d_len);
        for sp in &self.spans {
            if target <= sp.display_start {
                return sp.speech_start.min(s_len);
            }
            if target < sp.display_end {
                let d_span = (sp.display_end - sp.display_start).max(1);
                let s_span = sp.speech_end - sp.speech_start;
                let rel = target - sp.display_start;
                let mapped = if d_span == s_span {
                    sp.speech_start + rel
                } else {
                    sp.speech_start + (rel * s_span) / d_span
                };
                return mapped.min(s_len);
            }
        }
        s_len
    }

    /// 将显示纯文本中的字符偏移映射为 `[0.0, 1.0]` 口播进度比例。
    pub fn display_char_to_speech_fraction(&self, display_char: usize) -> f64 {
        let s_len = self.speech_text.chars().count();
        if s_len == 0 {
            return 0.0;
        }
        let s_pos = self.display_char_to_speech_char(display_char);
        (s_pos as f64 / s_len as f64).clamp(0.0, 1.0)
    }

    /// 将口播文本中的字符偏移反向映射为显示纯文本中的字符偏移。
    pub fn speech_char_to_display_char(&self, speech_char: usize) -> usize {
        let d_len = self.display_plain.chars().count();
        let s_len = self.speech_text.chars().count();
        if d_len == 0 || s_len == 0 {
            return 0;
        }
        let target = speech_char.min(s_len);
        for sp in &self.spans {
            if target <= sp.speech_start {
                return sp.display_start.min(d_len);
            }
            if target < sp.speech_end {
                let s_span = (sp.speech_end - sp.speech_start).max(1);
                let d_span = sp.display_end - sp.display_start;
                let rel = target - sp.speech_start;
                let mapped = if s_span == d_span {
                    sp.display_start + rel
                } else {
                    sp.display_start + (rel * d_span) / s_span
                };
                return mapped.min(d_len);
            }
        }
        d_len
    }
}

/// 剥离行内 Markdown 符号（`**`、`` ` ``、`$`、`\span{tag}{text}` → `text`）。
fn strip_inline_markup(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        if let Some(after_span) = rest.strip_prefix("\\span{")
            && let Some(tag_end) = after_span.find('}')
            && after_span[tag_end + 1..].starts_with('{')
        {
            let body_start = tag_end + 2;
            let body_rest = &after_span[body_start..];
            let mut depth = 1usize;
            let mut end_rel = None;
            for (idx, ch) in body_rest.char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end_rel = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(rel) = end_rel {
                out.push_str(&strip_inline_markup(&body_rest[..rel]));
                i += 6 + body_start + rel + 1;
                continue;
            }
        }
        if rest.starts_with("**") {
            i += 2;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        if ch != '`' && ch != '$' {
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    out
}

/// 在单行内尝试从 `[` 位置解析 `[display|speech]`；返回 `(总消费字节数, display_part, speech_part, is_phoneme)`。
fn try_parse_speech_tag(rest: &str) -> Option<(usize, String, String, bool)> {
    let after_open = rest.strip_prefix('[')?;
    let mut pipe_pos: Option<usize> = None;
    let mut close_pos: Option<usize> = None;
    let mut escaped = false;
    let mut in_inline_math = false;
    for (idx, ch) in after_open.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            // 仅把 `\|` 视为转义，保留 `\span`、`\vec` 等 TeX/宏反斜杠
            if after_open[idx + 1..].starts_with('|') {
                escaped = true;
            }
            continue;
        }
        if ch == '$' {
            in_inline_math = !in_inline_math;
            continue;
        }
        if ch == '\n' {
            return None;
        }
        if !in_inline_math && ch == '|' && pipe_pos.is_none() {
            pipe_pos = Some(idx);
        } else if ch == ']' {
            close_pos = Some(idx);
            break;
        }
    }
    let pipe = pipe_pos?;
    let close = close_pos?;
    // 若紧跟 `(` 则是 Markdown 链接 `[text](url)`，不拦截
    if after_open[close + 1..].starts_with('(') {
        return None;
    }
    let raw_display = &after_open[..pipe];
    let raw_speech = &after_open[pipe + 1..close];
    let display_part = raw_display.replace("\\|", "|");
    let speech_raw = raw_speech.replace("\\|", "|");
    let is_phoneme = speech_raw.starts_with("zh:")
        || speech_raw.starts_with("en:")
        || speech_raw.starts_with("ja:");
    Some((1 + close + 1, display_part, speech_raw, is_phoneme))
}

/// 解析原始 Markdown：分离 `[显示|读法]`，输出渲染用 `display_markdown` 与精准映射的 `display_plain` / `speech_text`。
pub fn parse_speech_markdown(raw_md: &str) -> ParsedSpeechMarkdown {
    let mut display_markdown = String::with_capacity(raw_md.len());
    let mut display_plain = String::with_capacity(raw_md.len());
    let mut speech_text = String::with_capacity(raw_md.len());
    let mut spans: Vec<SpeechSpanMap> = Vec::new();
    let mut has_inline_speech = false;

    let mut d_chars = 0usize;
    let mut s_chars = 0usize;
    let mut in_block_math = false;

    let lines: Vec<&str> = raw_md.split('\n').collect();
    for (line_idx, line) in lines.iter().enumerate() {
        if line_idx > 0 {
            display_markdown.push('\n');
        }
        let t = line.trim();
        if in_block_math {
            display_markdown.push_str(line);
            if t.ends_with("$$") {
                in_block_math = false;
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("$$") {
            display_markdown.push_str(line);
            if !rest.ends_with("$$") {
                in_block_math = true;
            }
            continue;
        }
        if t.is_empty() {
            display_markdown.push_str(line);
            continue;
        }

        // 先处理行内的 `[display|speech]` 标签得到本行 `display_line` 与分段列表
        let mut display_line = String::with_capacity(line.len());
        // (is_tag, display_seg, speech_seg)
        let mut segs: Vec<(bool, String, String)> = Vec::new();
        let mut plain_buf = String::new();
        let mut i = 0usize;
        let mut in_inline_math = false;
        let mut span_brace_depth = 0usize;
        while i < line.len() {
            let rest = &line[i..];
            if rest.starts_with("\\|") && !in_inline_math {
                display_line.push('|');
                plain_buf.push('|');
                i += 2;
                continue;
            }
            if !in_inline_math
                && let Some(after_span) = rest.strip_prefix("\\span{")
                && let Some(tag_end) = after_span.find('}')
                && after_span[tag_end + 1..].starts_with('{')
            {
                let prefix_len = 6 + tag_end + 2;
                display_line.push_str(&rest[..prefix_len]);
                span_brace_depth += 1;
                i += prefix_len;
                continue;
            }
            if !in_inline_math && span_brace_depth > 0 && rest.starts_with('}') {
                display_line.push('}');
                span_brace_depth -= 1;
                i += 1;
                continue;
            }
            if !in_inline_math
                && rest.starts_with('[')
                && let Some((consumed, disp, sp_raw, is_phoneme)) = try_parse_speech_tag(rest)
            {
                has_inline_speech = true;
                if !plain_buf.is_empty() {
                    let s = std::mem::take(&mut plain_buf);
                    segs.push((false, s.clone(), s));
                }
                display_line.push_str(&disp);
                let sp_out = if is_phoneme {
                    format!("[{disp}|{sp_raw}]")
                } else {
                    sp_raw
                };
                segs.push((true, disp, sp_out));
                i += consumed;
                continue;
            }
            let ch = rest.chars().next().unwrap();
            if ch == '$' {
                in_inline_math = !in_inline_math;
            }
            display_line.push(ch);
            plain_buf.push(ch);
            i += ch.len_utf8();
        }
        if !plain_buf.is_empty() {
            segs.push((false, plain_buf.clone(), plain_buf));
        }
        display_markdown.push_str(&display_line);

        // 剥离行首 Markdown 块级前缀（# / - / * / >）
        let trimmed_disp = display_line.trim();
        let no_hash = trimmed_disp.trim_start_matches('#').trim_start();
        let prefix_stripped = no_hash
            .strip_prefix("- ")
            .or_else(|| no_hash.strip_prefix("* "))
            .or_else(|| no_hash.strip_prefix("> "))
            .unwrap_or(no_hash);
        let strip_bytes = display_line.len().saturating_sub(
            display_line
                .rfind(prefix_stripped)
                .map(|p| display_line.len() - p)
                .unwrap_or(0),
        );

        let mut line_has_content = false;
        let mut seg_start_in_line = 0usize;
        for (is_tag, d_seg, s_seg) in segs {
            let seg_end_in_line = seg_start_in_line + d_seg.len();
            let d_effective = if seg_end_in_line <= strip_bytes {
                ""
            } else if seg_start_in_line < strip_bytes {
                &d_seg[strip_bytes - seg_start_in_line..]
            } else {
                &d_seg
            };
            let s_effective = if is_tag {
                s_seg.as_str()
            } else if seg_end_in_line <= strip_bytes {
                ""
            } else if seg_start_in_line < strip_bytes {
                &s_seg[strip_bytes - seg_start_in_line..]
            } else {
                &s_seg
            };
            seg_start_in_line = seg_end_in_line;

            let d_clean = strip_inline_markup(d_effective);
            let s_clean = if is_tag && s_effective.starts_with('[') && s_effective.ends_with(']') {
                // Fish 音素标签 `[词|zh:pinyin]` 保留原文供下游识别
                s_effective.to_owned()
            } else {
                strip_inline_markup(s_effective)
            };
            if d_clean.is_empty() && s_clean.is_empty() {
                continue;
            }
            if !line_has_content {
                if !display_plain.is_empty() && !speech_text.is_empty() {
                    display_plain.push(' ');
                    speech_text.push(' ');
                    spans.push(SpeechSpanMap {
                        display_start: d_chars,
                        display_end: d_chars + 1,
                        speech_start: s_chars,
                        speech_end: s_chars + 1,
                    });
                    d_chars += 1;
                    s_chars += 1;
                }
                line_has_content = true;
            }
            let d_count = d_clean.chars().count();
            let s_count = s_clean.chars().count();
            display_plain.push_str(&d_clean);
            speech_text.push_str(&s_clean);
            spans.push(SpeechSpanMap {
                display_start: d_chars,
                display_end: d_chars + d_count,
                speech_start: s_chars,
                speech_end: s_chars + s_count,
            });
            d_chars += d_count;
            s_chars += s_count;
        }
    }

    ParsedSpeechMarkdown {
        display_markdown,
        display_plain,
        speech_text,
        spans,
        has_inline_speech,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_inline_display_speech_and_maps_bidirectionally() {
        let parsed = parse_speech_markdown("你好，今年是[2016|二零一六]年。");
        assert!(parsed.has_inline_speech);
        assert_eq!(parsed.display_markdown, "你好，今年是2016年。");
        assert_eq!(parsed.display_plain, "你好，今年是2016年。");
        assert_eq!(parsed.speech_text, "你好，今年是二零一六年。");

        // "你好，今年是" = 6 chars; "2016" at 6..10 -> "二零一六" at 6..10; "年。" at 10..12
        assert_eq!(parsed.display_char_to_speech_char(6), 6);
        assert_eq!(parsed.display_char_to_speech_char(10), 10);
        assert_eq!(parsed.speech_char_to_display_char(10), 10);
    }

    #[test]
    fn handles_math_phoneme_silent_and_escaped_pipe() {
        let parsed = parse_speech_markdown(
            "[$a^2$|a 的平方] 与 [重|zh:chong2] [（如图）|][|补充] 和 $P(A|B)$ 与 [链接|x](https://a.b) 及 a\\|b",
        );
        assert_eq!(
            parsed.display_markdown,
            "$a^2$ 与 重 （如图） 和 $P(A|B)$ 与 [链接|x](https://a.b) 及 a|b"
        );
        assert!(parsed.speech_text.contains("a 的平方"));
        assert!(parsed.speech_text.contains("[重|zh:chong2]"));
        assert!(!parsed.speech_text.contains("如图"));
        assert!(parsed.speech_text.contains("补充"));
        assert!(parsed.speech_text.contains("P(A|B)"));
        assert!(parsed.speech_text.contains("[链接|x](https://a.b)"));
        assert!(parsed.speech_text.contains("a|b"));
    }

    #[test]
    fn strips_span_and_skips_display_math_block() {
        let parsed = parse_speech_markdown(
            r"## 1. \span{k}{相对风速}

$$x = 1$$

请看 \span{v}{[90 m|九十米]}。",
        );
        assert_eq!(parsed.display_plain, "1. 相对风速 请看 90 m。");
        assert_eq!(parsed.speech_text, "1. 相对风速 请看 九十米。");
    }
}
