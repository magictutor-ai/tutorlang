use icu_segmenter::LineSegmenter;
use unicode_width::UnicodeWidthChar;

/// 默认单行字幕视觉宽度上限（40 视觉列 ≈ 中文/日/韩 20 字，英文/阿拉伯 40 字符，泰文 ~36 字符）。
pub const DEFAULT_MAX_CAPTION_COLS: usize = 40;

/// 单屏拆出的短字幕片断。
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionCue {
    pub text: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub utf16_start: usize,
    pub utf16_end: usize,
    pub visual_width: usize,
    /// 末尾标点带来的自然停顿权重（毫秒，用于无 TTS 时的语速时长分配）。
    pub trailing_pause_ms: f64,
}

/// 宿主 TTS 返回的逐词/逐片相对时间戳（UTF-16 偏移 + 相对当前 beat 起点的毫秒数）。
#[derive(Clone, Debug, PartialEq)]
pub struct TimedCaptionMark {
    pub text_start: usize,
    pub text_end: usize,
    pub relative_ms: f64,
}

/// 计算字符串的视觉显示宽度（拉丁/阿拉伯/泰文基字=1，CJK 全角=2，组合音标/Tashkeel=0）。
pub fn display_width(s: &str) -> usize {
    s.chars().map(|ch| ch.width().unwrap_or(0)).sum()
}

fn is_sentence_terminator(ch: char) -> bool {
    matches!(
        ch,
        '。' | '！' | '？' | '.' | '!' | '?' | '؟' | '।' | '۔' | '።' | '｡'
    )
}

fn is_clause_separator(ch: char) -> bool {
    matches!(ch, '，' | '、' | '；' | '：' | ',' | ';' | ':' | '،' | '؛')
}

fn is_closing_bracket_or_quote(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\'' | ')' | ']' | '}' | '”' | '’' | '）' | '】' | '》' | '」' | '』' | '»'
    )
}

fn trailing_pause_for(s: &str) -> f64 {
    let Some(last) = s.trim_end().chars().last() else {
        return 0.0;
    };
    if is_sentence_terminator(last) {
        280.0
    } else if is_clause_separator(last) {
        160.0
    } else {
        0.0
    }
}

/// 在多语言句末/分句标点处切出自然语块（避免把 `3.14` / `1,000` 拆断，并将紧随的闭引号吸附在前一段末尾）。
fn split_into_clauses(text: &str) -> Vec<(usize, usize)> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut i = 0usize;

    while i < len {
        let (byte_idx, ch) = chars[i];
        let is_punct = is_sentence_terminator(ch) || is_clause_separator(ch);
        if is_punct {
            // 保护数字内部小数点/千分位逗号（如 3.14 或 1,000）
            if matches!(ch, '.' | ',')
                && i > 0
                && i + 1 < len
                && chars[i - 1].1.is_ascii_digit()
                && chars[i + 1].1.is_ascii_digit()
            {
                i += 1;
                continue;
            }
            let mut end_idx = byte_idx + ch.len_utf8();
            // 吸附紧随其后的连续标点或闭引号（遵循 CJK 行首禁则）
            while i + 1 < len
                && (is_sentence_terminator(chars[i + 1].1)
                    || is_clause_separator(chars[i + 1].1)
                    || is_closing_bracket_or_quote(chars[i + 1].1))
            {
                i += 1;
                end_idx = chars[i].0 + chars[i].1.len_utf8();
            }
            clauses.push((start, end_idx));
            start = end_idx;
        }
        i += 1;
    }
    if start < text.len() {
        clauses.push((start, text.len()));
    }
    clauses
}

/// 对超出 `max_cols` 的单个长语块，基于 `icu_segmenter` 合法断行点做均衡动态规划切分（防孤字/防腰斩词）。
fn split_long_clause_balanced(
    full_text: &str,
    clause_start: usize,
    clause_end: usize,
    max_cols: usize,
) -> Vec<(usize, usize)> {
    let slice = &full_text[clause_start..clause_end];
    let total_w = display_width(slice.trim());
    if total_w <= max_cols || slice.trim().is_empty() {
        return vec![(clause_start, clause_end)];
    }

    let segmenter = LineSegmenter::new_auto(Default::default());
    let mut breaks: Vec<usize> = segmenter.segment_str(slice).collect();
    if breaks.first() != Some(&0) {
        breaks.insert(0, 0);
    }
    if breaks.last() != Some(&slice.len()) {
        breaks.push(slice.len());
    }
    breaks.dedup();

    let n = breaks.len();
    if n <= 2 {
        return vec![(clause_start, clause_end)];
    }

    // 计算每个断点前的前缀视觉宽度
    let mut prefix_w = vec![0usize; n];
    for idx in 1..n {
        let seg = &slice[breaks[idx - 1]..breaks[idx]];
        prefix_w[idx] = prefix_w[idx - 1] + display_width(seg);
    }

    let total_span_w = prefix_w[n - 1].max(1);
    let min_chunks = total_span_w.div_ceil(max_cols).max(2);
    let target_w = total_span_w as f64 / min_chunks as f64;

    // 均衡 DP：dp[j] = 将 slice[0..breaks[j]] 切分成若干 ≤ max_cols 段的最优代价（惩罚偏离均衡宽度的平方与短孤字）
    let mut dp = vec![f64::INFINITY; n];
    let mut prev = vec![0usize; n];
    dp[0] = 0.0;

    for j in 1..n {
        for i in 0..j {
            if !dp[i].is_finite() {
                continue;
            }
            let seg = slice[breaks[i]..breaks[j]].trim();
            let w = display_width(seg);
            if w == 0 {
                continue;
            }
            // 允许单个不可再分超长词（j == i + 1）突破上限，否则严格不超过 max_cols
            let overflow_penalty = if w > max_cols {
                if j == i + 1 {
                    ((w - max_cols) as f64).powi(2) * 50.0
                } else {
                    continue;
                }
            } else {
                0.0
            };
            let diff = w as f64 - target_w;
            // 额外惩罚极短末段（孤字 Widow，宽度 < 30% max_cols）
            let widow_penalty = if j == n - 1 && (w as f64) < (max_cols as f64 * 0.30) {
                400.0
            } else {
                0.0
            };
            let cost = dp[i] + diff * diff + overflow_penalty + widow_penalty;
            if cost < dp[j] {
                dp[j] = cost;
                prev[j] = i;
            }
        }
    }

    if !dp[n - 1].is_finite() {
        return vec![(clause_start, clause_end)];
    }

    let mut ranges = Vec::new();
    let mut cur = n - 1;
    while cur > 0 {
        let p = prev[cur];
        ranges.push((clause_start + breaks[p], clause_start + breaks[cur]));
        cur = p;
    }
    ranges.reverse();
    ranges
}

/// 将任意语言的长旁白拆分为单行定宽的短字幕序列（优先按标点合并/分屏，再按 `icu_segmenter` 均衡防孤字切分）。
pub fn split_caption_cues(text: &str, max_cols: usize) -> Vec<CaptionCue> {
    let max_cols = max_cols.max(8);
    if text.trim().is_empty() {
        return Vec::new();
    }

    let raw_clauses = split_into_clauses(text);

    // 合并相邻过短的分句（只要合并后仍 ≤ max_cols 且不跨越强句末标点），防止 2-3 字微碎片闪烁
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (cs, ce) in raw_clauses {
        if let Some((prev_s, prev_e)) = merged.last_mut() {
            let prev_str = text[*prev_s..*prev_e].trim();
            let ends_sentence = prev_str.chars().last().is_some_and(is_sentence_terminator);
            let combined_w = display_width(text[*prev_s..ce].trim());
            if !ends_sentence && combined_w <= max_cols {
                *prev_e = ce;
                continue;
            }
        }
        merged.push((cs, ce));
    }

    // 对仍超过 max_cols 的长语块做 icu_segmenter 均衡切分
    let mut final_ranges: Vec<(usize, usize)> = Vec::new();
    for (cs, ce) in merged {
        final_ranges.extend(split_long_clause_balanced(text, cs, ce, max_cols));
    }

    final_ranges
        .into_iter()
        .filter_map(|(bs, be)| {
            let raw = &text[bs..be];
            let trimmed_start_delta = raw.len() - raw.trim_start().len();
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            let actual_bs = bs + trimmed_start_delta;
            let actual_be = actual_bs + trimmed.len();
            let utf16_start = text[..actual_bs].encode_utf16().count();
            let utf16_end = utf16_start + trimmed.encode_utf16().count();
            Some(CaptionCue {
                text: trimmed.to_owned(),
                byte_start: actual_bs,
                byte_end: actual_be,
                utf16_start,
                utf16_end,
                visual_width: display_width(trimmed),
                trailing_pause_ms: trailing_pause_for(trimmed),
            })
        })
        .collect()
}

/// 根据当前 beat 已播放时长 `elapsed_ms`、`speech_duration_ms` 与可选 TTS `marks`，返回当前应显示的短字幕。
pub fn active_caption_slice(
    text: &str,
    elapsed_ms: f64,
    speech_duration_ms: f64,
    marks: Option<&[TimedCaptionMark]>,
    max_cols: usize,
) -> String {
    let cues = split_caption_cues(text, max_cols);
    if cues.is_empty() {
        return String::new();
    }
    if cues.len() == 1 {
        return cues[0].text.clone();
    }

    let elapsed = elapsed_ms.max(0.0);

    // 路径 A：存在宿主 TTS 逐词对齐时间戳时，按 UTF-16 起点精准切屏
    if let Some(marks) = marks
        && !marks.is_empty()
    {
        let mut active_idx = 0usize;
        for (idx, cue) in cues.iter().enumerate() {
            if idx == 0 {
                continue;
            }
            if let Some(mark) = marks.iter().find(|m| m.text_end > cue.utf16_start)
                && elapsed >= mark.relative_ms
            {
                active_idx = idx;
            }
        }
        return cues[active_idx].text.clone();
    }

    // 路径 B：离线时钟模式，按「视觉宽度 + 标点停顿权重」分配时长，并保障短句最小可读驻留
    let total_ms = speech_duration_ms.max(1.0);
    let weights: Vec<f64> = cues
        .iter()
        .map(|c| (c.visual_width.max(4) as f64) * 45.0 + c.trailing_pause_ms)
        .collect();
    let weight_sum: f64 = weights.iter().sum::<f64>().max(1.0);

    let mut acc_ms = 0.0;
    for (idx, cue) in cues.iter().enumerate() {
        let seg_ms = (weights[idx] / weight_sum) * total_ms;
        acc_ms += seg_ms;
        if elapsed < acc_ms || idx + 1 == cues.len() {
            return cue.text.clone();
        }
    }
    cues.last().map(|c| c.text.clone()).unwrap_or_default()
}

#[cfg(test)]
#[path = "caption_splitter_tests.rs"]
mod tests;
