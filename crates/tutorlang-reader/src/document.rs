use std::collections::HashMap;
use std::sync::Arc;

use tutorlang::{
    BlockLocator, CanvasRect, CompiledFormula, CueOp, DocNodeKind, ModelState, TutorDoc,
    TutorTimelineRuntime, WorldTargetRef, strip_span_markup,
};

/// 跨块锚点唯一键（供 `OverlayCanvas` 吸附跨块 `connect` 曲线与强调光圈）。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnchorKey {
    Block(String),
    FormulaPart { id: String, part: String },
    ViewEntity { view_id: String, entity_id: String },
}

/// 锚点可见性状态（支持折叠时的边缘吸附回退）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AnchorState {
    Visible(CanvasRect),
    CollapsedToHeader(CanvasRect),
}

/// 全局实时锚点表：由各 `HeadingBlock` / `FormulaBlock` / `SceneBlock` 每帧上报。
#[derive(Clone, Debug, Default)]
pub struct AnchorRegistry {
    entries: HashMap<AnchorKey, AnchorState>,
}

impl AnchorRegistry {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn register_visible(&mut self, key: AnchorKey, rect: CanvasRect) {
        self.entries.insert(key, AnchorState::Visible(rect));
    }

    pub fn register_collapsed(&mut self, key: AnchorKey, header_rect: CanvasRect) {
        self.entries
            .insert(key, AnchorState::CollapsedToHeader(header_rect));
    }

    pub fn resolve_rect(&self, key: &AnchorKey) -> Option<CanvasRect> {
        match self.entries.get(key)? {
            AnchorState::Visible(r) | AnchorState::CollapsedToHeader(r) => Some(*r),
        }
    }

    pub fn resolve_world_target(&self, target: &WorldTargetRef) -> Option<CanvasRect> {
        match target {
            WorldTargetRef::Part { entity_id, part } => self
                .resolve_rect(&AnchorKey::FormulaPart {
                    id: entity_id.clone(),
                    part: part.clone(),
                })
                .or_else(|| self.resolve_rect(&AnchorKey::Block(entity_id.clone()))),
            WorldTargetRef::Entity { entity_id } => {
                if let Some(r) = self.resolve_rect(&AnchorKey::Block(entity_id.clone())) {
                    return Some(r);
                }
                for (k, st) in &self.entries {
                    if let AnchorKey::ViewEntity { entity_id: eid, .. } = k
                        && eid == entity_id
                    {
                        return match st {
                            AnchorState::Visible(r) | AnchorState::CollapsedToHeader(r) => Some(*r),
                        };
                    }
                }
                None
            }
        }
    }
}

/// 方案 B 文档流自适应布局模式（防注意力分散硬约束）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocumentLayoutMode {
    /// 宽屏（≥ 960px）：左文档板书流 + 右侧 Sticky 固定 `SceneBlock` 舞台。
    WideSplit,
    /// 窄屏（< 960px）：顶部 Sticky `SceneBlock`（约 48% 高度）+ 固定字幕条 + 下方板书流。
    NarrowSticky,
}

impl DocumentLayoutMode {
    pub fn from_width(viewport_width: f64) -> Self {
        if viewport_width >= 960.0 {
            Self::WideSplit
        } else {
            Self::NarrowSticky
        }
    }
}

/// 文档流中的一等 Block 项（教材模式：仅包含标题、内嵌交互场景、公式块与显式文档文本块，`say` 旁白走底部固定字幕条）。
#[derive(Clone, Debug, PartialEq)]
pub enum DocBlock {
    Heading {
        block_id: String,
        level: u8,
        title: String,
        seek_ms: Option<f64>,
        reveal_ms: f64,
    },
    TextBlock {
        block_id: String,
        text: String,
        seek_ms: Option<f64>,
        reveal_ms: f64,
    },
    Formula {
        block_id: String,
        tex: String,
        compiled: Arc<CompiledFormula>,
        seek_ms: Option<f64>,
        reveal_ms: f64,
    },
    Think {
        block_id: String,
        question: String,
        answer_md: String,
        seek_ms: Option<f64>,
        reveal_ms: f64,
    },
    SceneRef {
        block_id: String,
        title: String,
        view_ids: Vec<String>,
        frameless: bool,
        seek_ms: Option<f64>,
        reveal_ms: f64,
    },
}

impl DocBlock {
    pub fn block_id(&self) -> &str {
        match self {
            Self::Heading { block_id, .. }
            | Self::TextBlock { block_id, .. }
            | Self::Formula { block_id, .. }
            | Self::Think { block_id, .. }
            | Self::SceneRef { block_id, .. } => block_id,
        }
    }

    pub fn reveal_ms(&self) -> f64 {
        match self {
            Self::Heading { reveal_ms, .. }
            | Self::TextBlock { reveal_ms, .. }
            | Self::Formula { reveal_ms, .. }
            | Self::Think { reveal_ms, .. }
            | Self::SceneRef { reveal_ms, .. } => *reveal_ms,
        }
    }

    pub fn to_locator(&self, state_snapshot: Option<ModelState>) -> BlockLocator {
        BlockLocator {
            block_id: self.block_id().to_owned(),
            entity_id: None,
            text_range: None,
            state_snapshot,
        }
    }
}

/// 统计当前播放时刻 `now_ms` 应当披露的文档块数量（严格渐进：`reveal_ms <= now_ms`）。
pub fn revealed_block_count(blocks: &[DocBlock], now_ms: f64) -> usize {
    blocks
        .iter()
        .take_while(|blk| blk.reveal_ms() <= now_ms + 1.0)
        .count()
}

/// 高水位披露数量：在 `expand_all` 时展示全部块，否则展示 `max(now_ms, high_water_ms)` 到达过的全部块（回拖绝不塌缩）。
pub fn visible_block_count(
    blocks: &[DocBlock],
    now_ms: f64,
    high_water_ms: f64,
    expand_all: bool,
) -> usize {
    if expand_all {
        blocks.len()
    } else {
        revealed_block_count(blocks, now_ms.max(high_water_ms))
    }
}

/// 查找当前播放时刻 `now_ms` 对应的活跃聚焦块索引（最后一个 `reveal_ms <= now_ms` 的块）。
pub fn active_block_index(blocks: &[DocBlock], now_ms: f64) -> Option<usize> {
    let count = revealed_block_count(blocks, now_ms);
    count.checked_sub(1)
}

/// 若块 `idx` 是跟在同节画板后的公式/文本块，返回其隐式绑定的前序 `SceneRef` 块索引（遇到新章节标题即止）。
pub fn linked_scene_index(blocks: &[DocBlock], idx: usize) -> Option<usize> {
    match blocks.get(idx)? {
        DocBlock::Formula { .. } | DocBlock::TextBlock { .. } => {}
        _ => return None,
    }
    for i in (0..idx).rev() {
        match &blocks[i] {
            DocBlock::SceneRef { .. } => return Some(i),
            DocBlock::Heading { level, .. } if *level <= 2 => return None,
            _ => {}
        }
    }
    None
}

/// 查找包含指定 `view_id` 的 `SceneRef` 块索引及其起始跳转时间。
pub fn find_scene_for_view(blocks: &[DocBlock], view_id: &str) -> Option<(usize, f64)> {
    blocks.iter().enumerate().find_map(|(i, b)| match b {
        DocBlock::SceneRef {
            view_ids,
            seek_ms,
            reveal_ms,
            ..
        } if view_ids.iter().any(|v| v == view_id) => Some((i, seek_ms.unwrap_or(*reveal_ms))),
        _ => None,
    })
}

/// 获取块的人类可读短标题（用于底部回跳胶囊与焦点提示）。
pub fn block_display_label(block: &DocBlock) -> String {
    match block {
        DocBlock::Heading { title, .. } => title.clone(),
        DocBlock::SceneRef { title, .. } => {
            if title.is_empty() {
                "交互画板".to_owned()
            } else {
                title.clone()
            }
        }
        DocBlock::Formula { .. } => "公式推导".to_owned(),
        DocBlock::Think { question, .. } => {
            let trimmed = question.trim();
            if trimmed.chars().count() > 16 {
                let s: String = trimmed.chars().take(16).collect();
                format!("思考 · {s}…")
            } else {
                format!("思考 · {trimmed}")
            }
        }
        DocBlock::TextBlock { text, .. } => {
            let trimmed = text.trim();
            if trimmed.chars().count() > 16 {
                let s: String = trimmed.chars().take(16).collect();
                format!("{s}…")
            } else {
                trimmed.to_owned()
            }
        }
    }
}

/// 毫秒级无头语法与块切分预检（不执行仿真/渲染循环），供宿主导入阶段快速拒绝空文件或损坏脚本。
pub fn validate_tutor_source(source: &str) -> Result<(), String> {
    if source.trim().is_empty() {
        return Err("空 .tutor 源码".to_owned());
    }
    let mut splitter = tutorlang::BlockSplitter::default();
    let mut blocks = splitter.push(source);
    blocks.extend(splitter.finish());
    if blocks.is_empty() {
        return Err(".tutor 源码未包含有效语句块".to_owned());
    }
    Ok(())
}

/// 轻量无头编译 `.tutor` 源码为有序 `DocBlock` 列表（不初始化 `SimWorld`/`OdeWorld`/`d2_views`），
/// 存在编译诊断错误时直接返回 `Err`，供宿主导入校验与全文索引复用。
pub fn compile_document_blocks(source: &str) -> Result<Vec<DocBlock>, Vec<String>> {
    let mut session = tutorlang::TutorLangSession::new();
    let eval_res = session.eval_all(source);
    if !eval_res.diagnostics.is_empty() {
        return Err(eval_res
            .diagnostics
            .into_iter()
            .map(|d| d.message)
            .collect());
    }
    let mut world = TutorDoc::default();
    world.ingest_ir_commands(&eval_res.commands);
    let mut timeline = TutorTimelineRuntime::default();
    timeline.ingest_ir_commands(&eval_res.commands);
    timeline.finish_stream();
    Ok(build_document_blocks(&world, &timeline))
}

/// 从 `TutorDoc` 命令流与 `TutorTimelineRuntime` 按脚本声明顺序构建自上而下的扁平文档块列表。
pub fn build_document_blocks(world: &TutorDoc, timeline: &TutorTimelineRuntime) -> Vec<DocBlock> {
    let commands = world.store.commands();
    let beats_by_seq: std::collections::HashMap<u32, _> =
        timeline.beats().iter().map(|b| (b.seq, b)).collect();

    let next_beat_start_ms = |after_idx: usize| -> Option<f64> {
        commands[after_idx + 1..].iter().find_map(|c| {
            (c.op == "say")
                .then(|| beats_by_seq.get(&c.seq).map(|b| b.start_ms))
                .flatten()
        })
    };

    let mut blocks = Vec::new();
    let mut running_ms = 0.0_f64;

    for (cmd_idx, cmd) in commands.iter().enumerate() {
        match cmd.op.as_str() {
            "h1" => {
                let title = cmd
                    .kwargs
                    .get("title")
                    .and_then(|v| v.as_str())
                    .or_else(|| cmd.args.first().and_then(|v| v.as_str()))
                    .unwrap_or("");
                blocks.push(DocBlock::Heading {
                    block_id: cmd.id.clone(),
                    level: 1,
                    title: strip_span_markup(title),
                    seek_ms: timeline.card_seek_time_ms(&cmd.id),
                    reveal_ms: 0.0,
                });
            }
            "text" => {
                let Some(content) = cmd.args.first().and_then(|v| v.as_str()) else {
                    continue;
                };
                let trimmed = content.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let is_section_heading = trimmed.starts_with("## ")
                    || trimmed.starts_with("### ")
                    || trimmed.starts_with("#### ");
                let seek_ms = if is_section_heading {
                    next_beat_start_ms(cmd_idx)
                } else {
                    None
                };
                let reveal_ms = seek_ms.unwrap_or(running_ms).max(running_ms);
                running_ms = reveal_ms;
                blocks.push(DocBlock::TextBlock {
                    block_id: cmd.id.clone(),
                    text: content.to_owned(),
                    seek_ms,
                    reveal_ms,
                });
            }
            "say" => {
                let Some(beat) = beats_by_seq.get(&cmd.seq) else {
                    continue;
                };
                let raw = if !beat.caption_text.trim().is_empty() {
                    beat.caption_text.trim()
                } else {
                    beat.text.trim()
                };
                if raw.is_empty() {
                    continue;
                }
                let beat_reveal = beat.start_ms.max(running_ms);
                running_ms = beat_reveal;
                blocks.push(DocBlock::TextBlock {
                    block_id: format!("say-{}", beat.seq),
                    text: raw.to_owned(),
                    seek_ms: Some(beat.start_ms),
                    reveal_ms: beat_reveal,
                });
            }
            "scene" => {
                let Some(node) = world.store.get_node(&cmd.id) else {
                    continue;
                };
                let view_ids: Vec<String> = node
                    .children
                    .iter()
                    .filter(|cid| {
                        world
                            .store
                            .get_node(cid)
                            .is_some_and(|c| c.kind == DocNodeKind::View)
                    })
                    .cloned()
                    .collect();
                let seek_ms = view_ids
                    .iter()
                    .find_map(|vid| timeline.card_seek_time_ms(vid))
                    .or_else(|| next_beat_start_ms(cmd_idx));
                let sc_reveal_ms = seek_ms.unwrap_or(running_ms).max(running_ms);
                running_ms = sc_reveal_ms;
                let view_title = view_ids
                    .first()
                    .and_then(|vid| world.store.get_node(vid))
                    .map(|v| v.title.trim())
                    .filter(|t| !t.is_empty() && Some(*t) != view_ids.first().map(|s| s.as_str()));
                let scene_title = node.title.trim();
                let title = if let Some(vt) = view_title {
                    vt.to_owned()
                } else if !scene_title.is_empty() && scene_title != node.id {
                    scene_title.to_owned()
                } else {
                    String::new()
                };
                let frameless = cmd
                    .kwargs
                    .get("frameless")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                blocks.push(DocBlock::SceneRef {
                    block_id: node.id.clone(),
                    title,
                    view_ids,
                    frameless,
                    seek_ms,
                    reveal_ms: sc_reveal_ms,
                });
            }
            "think" => {
                let Some(question) = cmd.args.first().and_then(|v| v.as_str()) else {
                    continue;
                };
                let answer_md = cmd
                    .args
                    .get(1)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                blocks.push(DocBlock::Think {
                    block_id: cmd.id.clone(),
                    question: strip_span_markup(question),
                    answer_md,
                    seek_ms: None,
                    reveal_ms: running_ms,
                });
            }
            _ => {}
        }
    }

    blocks
}

/// 导演时间轴章节刻度（对应 `h2` 章节，无 `h2` 时退化为 `h1`）。
#[derive(Clone, Debug, PartialEq)]
pub struct TimelineChapter {
    pub index: usize,
    pub label: String,
    pub title: String,
    pub start_ms: f64,
    pub frac: f32,
}

/// 导演时间轴上的 `v.to(...)` 状态动画关键帧刻度。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelineKeyframe {
    pub time_ms: f64,
    pub frac: f32,
}

/// 底部导演时间轴刻度集合。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimelineMarkers {
    pub chapters: Vec<TimelineChapter>,
    pub keyframes: Vec<TimelineKeyframe>,
    pub total_ms: f64,
}

/// 从当前文档树与时间轴提取章节刻度（`§1..§N`）与 `v.to(...)` 动效关键帧。
pub fn extract_timeline_markers(
    world: &TutorDoc,
    timeline: &TutorTimelineRuntime,
) -> TimelineMarkers {
    let total_ms = timeline.total_duration_ms().max(1000.0);
    let blocks = build_document_blocks(world, timeline);

    // 提取所有二级章节作为时间轴 §1..§N 刻度（支持 md("## ...") 原子块与静默章节头）
    let mut chapters = Vec::new();
    for (blk_idx, blk) in blocks.iter().enumerate() {
        match blk {
            DocBlock::Heading {
                level: 2,
                title,
                seek_ms,
                reveal_ms,
                ..
            } => {
                let start_ms = seek_ms.unwrap_or(*reveal_ms).clamp(0.0, total_ms);
                let idx = chapters.len();
                chapters.push(TimelineChapter {
                    index: idx,
                    label: format!("§{}", idx + 1),
                    title: title.clone(),
                    start_ms,
                    frac: (start_ms / total_ms).clamp(0.0, 1.0) as f32,
                });
            }
            DocBlock::TextBlock {
                text,
                seek_ms,
                reveal_ms,
                ..
            } => {
                for line in text.lines() {
                    if let Some(h2) = line.trim().strip_prefix("## ") {
                        // 若该章节头为静默块（seek_ms == None），向前查找本节首个有时间戳的画板/播讲块
                        let resolved_ms = seek_ms
                            .or_else(|| {
                                blocks[blk_idx + 1..].iter().find_map(|next| match next {
                                    DocBlock::SceneRef {
                                        seek_ms: Some(ms), ..
                                    }
                                    | DocBlock::TextBlock {
                                        seek_ms: Some(ms), ..
                                    } => Some(*ms),
                                    _ => None,
                                })
                            })
                            .unwrap_or(*reveal_ms)
                            .clamp(0.0, total_ms);
                        let idx = chapters.len();
                        chapters.push(TimelineChapter {
                            index: idx,
                            label: format!("§{}", idx + 1),
                            title: h2.trim().to_owned(),
                            start_ms: resolved_ms,
                            frac: (resolved_ms / total_ms).clamp(0.0, 1.0) as f32,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    if chapters.is_empty() {
        for blk in &blocks {
            if let DocBlock::Heading {
                level: 1,
                title,
                seek_ms,
                reveal_ms,
                ..
            } = blk
            {
                let start_ms = seek_ms.unwrap_or(*reveal_ms).clamp(0.0, total_ms);
                let idx = chapters.len();
                chapters.push(TimelineChapter {
                    index: idx,
                    label: format!("§{}", idx + 1),
                    title: title.clone(),
                    start_ms,
                    frac: (start_ms / total_ms).clamp(0.0, 1.0) as f32,
                });
            }
        }
    }

    let mut keyframes = Vec::new();
    for beat in timeline.beats() {
        for cue in &beat.cues {
            if cue.op == CueOp::To {
                let t = (beat.start_ms + cue.start_offset_ms).clamp(0.0, total_ms);
                // 避免极近的连续 v.to 菱形完全重叠
                if keyframes
                    .last()
                    .is_none_or(|prev: &TimelineKeyframe| (t - prev.time_ms).abs() > 350.0)
                {
                    keyframes.push(TimelineKeyframe {
                        time_ms: t,
                        frac: (t / total_ms).clamp(0.0, 1.0) as f32,
                    });
                }
            }
        }
    }

    TimelineMarkers {
        chapters,
        keyframes,
        total_ms,
    }
}

/// 根据任意时间戳查找所属章节（最后一个 `start_ms <= time_ms + 1.0` 的章节）。
/// 若当前时间仍在首个 `§1` 章节之前的导语/课题标题段，则返回 `None`。
pub fn chapter_at_time(chapters: &[TimelineChapter], time_ms: f64) -> Option<&TimelineChapter> {
    chapters.iter().rfind(|ch| ch.start_ms <= time_ms + 1.0)
}

/// 根据文档前若干自然语言块的字符分布自动检测是否为 RTL 语种（阿拉伯语、希伯来语、波斯语、乌尔都语等）。
pub fn detect_rtl_document(blocks: &[DocBlock]) -> bool {
    let mut rtl = 0usize;
    let mut ltr = 0usize;
    for blk in blocks.iter().take(12) {
        let sample = match blk {
            DocBlock::Heading { title, .. } => title.as_str(),
            DocBlock::TextBlock { text, .. } => text.as_str(),
            DocBlock::Think { question, .. } => question.as_str(),
            DocBlock::Formula { .. } | DocBlock::SceneRef { .. } => continue,
        };
        for ch in sample.chars() {
            let cp = ch as u32;
            let is_rtl_char = matches!(
                cp,
                0x0590..=0x05FF
                    | 0x0600..=0x06FF
                    | 0x0750..=0x077F
                    | 0x08A0..=0x08FF
                    | 0xFB50..=0xFDFF
                    | 0xFE70..=0xFEFF
            );
            if is_rtl_char {
                rtl += 1;
            } else if ch.is_alphabetic() {
                ltr += 1;
            }
        }
    }
    rtl > 0 && rtl >= ltr
}

/// 去除章节标题前自带的序号前缀（如 `"1. 路程与位移"` → `"路程与位移"`），
/// 避免与 `§1` 拼在一起时出现 `"§1 1. ..."` 的重复编号。
pub fn strip_chapter_number_prefix(title: &str) -> &str {
    let trimmed = title.trim();
    let digits_end = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_end == 0 {
        return trimmed;
    }
    let rest = &trimmed[digits_end..];
    for sep in [". ", "、", "．", ".", " "] {
        if let Some(after) = rest.strip_prefix(sep) {
            let clean = after.trim_start();
            if !clean.is_empty() {
                return clean;
            }
        }
    }
    trimmed
}

/// 2 秒智能语义句跳转：
/// - `delta < 0`：若当前句已播超过 2 秒，先回到本句开头；否则跳到上一句开头。
/// - `delta > 0`：跳到下一句开头。
pub fn smart_beat_jump_target_ms(
    beats: &[tutorlang::SayBeatCue],
    active_idx: usize,
    cur_t: f64,
    delta: isize,
) -> Option<f64> {
    if beats.is_empty() {
        return None;
    }
    let idx = active_idx.min(beats.len() - 1);
    if delta < 0 && cur_t - beats[idx].start_ms > 2000.0 {
        return Some(beats[idx].start_ms);
    }
    let next_idx = (idx as isize + delta).clamp(0, (beats.len() - 1) as isize) as usize;
    Some(beats[next_idx].start_ms)
}

#[cfg(test)]
#[path = "document_tests.rs"]
mod tests;
