//! 全仓通用、编译期零开销的帧轨迹与事件观测库（Agent 友好输出）。
//!
//! - 默认构建（未启用 `trace` feature）：所有宏与入口均展开为空操作，零分支、零分配、零代码体积。
//! - 测试构建（`dev-dependencies` 开启 `trace`）或实机按需开启 `--features trace`：
//!   支持内存捕获（`with_capture`）与环境变量流式落盘（`TUTORLANG_TRACE_FILE`），
//!   并内置 L1 Agent 诊断摘要生成器与 L2 扁平 JSONL 导出。

#[cfg(feature = "trace")]
pub use enabled::*;

#[cfg(not(feature = "trace"))]
pub use disabled::*;

/// 编译期零开销打点宏：未开启 `trace` feature 时直接展开为空块，连参数表达式都不会求值。
#[cfg(feature = "trace")]
#[macro_export]
macro_rules! trace_emit {
    ($event_expr:expr) => {{
        if $crate::is_active() {
            $crate::emit($event_expr);
        }
    }};
}

#[cfg(not(feature = "trace"))]
#[macro_export]
macro_rules! trace_emit {
    ($event_expr:expr) => {{}};
}

#[cfg(not(feature = "trace"))]
mod disabled {
    #[inline(always)]
    pub fn is_active() -> bool {
        false
    }

    #[inline(always)]
    pub fn set_frame(_frame: u64) {}

    #[inline(always)]
    pub fn advance_frame() -> u64 {
        0
    }

    #[inline(always)]
    pub fn current_frame() -> u64 {
        0
    }
}

#[cfg(feature = "trace")]
mod enabled {
    use serde::{Deserialize, Serialize};
    use std::cell::RefCell;
    use std::collections::{BTreeMap, HashSet};
    use std::fs::OpenOptions;
    use std::io::{BufWriter, Write};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};

    static FRAME_COUNTER: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        static LOCAL_CAPTURE: RefCell<Option<Vec<TraceEvent>>> = const { RefCell::new(None) };
    }

    struct FileSink {
        writer: Mutex<BufWriter<std::fs::File>>,
        channels: Option<HashSet<String>>,
    }

    static FILE_SINK: OnceLock<Option<FileSink>> = OnceLock::new();

    fn file_sink() -> Option<&'static FileSink> {
        FILE_SINK
            .get_or_init(|| {
                let path = std::env::var("TUTORLANG_TRACE_FILE").ok()?;
                if path.trim().is_empty() {
                    return None;
                }
                let file = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&path)
                    .ok()?;
                let channels = std::env::var("TUTORLANG_TRACE_FILTER")
                    .ok()
                    .map(|raw| {
                        raw.split(',')
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect::<HashSet<_>>()
                    })
                    .filter(|s| !s.is_empty());
                Some(FileSink {
                    writer: Mutex::new(BufWriter::new(file)),
                    channels,
                })
            })
            .as_ref()
    }

    /// 轨迹元信息（作为 JSONL 首行或 L1 报告头，明确坐标单位与视口尺度）。
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct TraceMeta {
        pub lesson: String,
        pub viewport_px: [f64; 2],
        pub style_scale: f64,
        pub frames: u64,
        pub dt_ms: f64,
        pub unit: String,
    }

    /// 通用扁平帧事件（支持 2D/3D 标签、点/向量轨迹、相机轨道、POI 吸附等任意频道）。
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct TraceEvent {
        pub frame: u64,
        pub wall_ms: f64,
        pub channel: String,
        pub scope: String,
        pub entity: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub anchor_px: Option<[f64; 2]>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub target_off_px: Option<[f64; 2]>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub placed_off_px: Option<[f64; 2]>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub rect_px: Option<[f64; 4]>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub mode: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub evicted_by: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub extra: Option<serde_json::Value>,
    }

    #[inline]
    pub fn is_active() -> bool {
        LOCAL_CAPTURE.with(|c| c.borrow().is_some()) || file_sink().is_some()
    }

    pub fn set_frame(frame: u64) {
        FRAME_COUNTER.store(frame, Ordering::Relaxed);
    }

    pub fn advance_frame() -> u64 {
        FRAME_COUNTER.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn current_frame() -> u64 {
        FRAME_COUNTER.load(Ordering::Relaxed)
    }

    pub fn emit(event: TraceEvent) {
        let captured = LOCAL_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            if let Some(buf) = slot.as_mut() {
                buf.push(event.clone());
                true
            } else {
                false
            }
        });
        if captured {
            return;
        }
        if let Some(sink) = file_sink() {
            if let Some(filter) = &sink.channels
                && !filter.contains(&event.channel)
            {
                return;
            }
            if let Ok(line) = serde_json::to_string(&event)
                && let Ok(mut w) = sink.writer.lock()
            {
                let _ = writeln!(w, "{line}");
                let _ = w.flush();
            }
        }
    }

    /// 在当前线程同步捕获作用域内产生的所有 `TraceEvent`，适合单测与离线课例回放。
    pub fn with_capture<R>(f: impl FnOnce() -> R) -> (R, Vec<TraceEvent>) {
        LOCAL_CAPTURE.with(|cell| {
            *cell.borrow_mut() = Some(Vec::with_capacity(1024));
        });
        let result = f();
        let events = LOCAL_CAPTURE.with(|cell| cell.borrow_mut().take().unwrap_or_default());
        (result, events)
    }

    /// 导出扁平 JSONL（L2 原始明细），供 Agent 按需用 `jq`/`grep` 钻取特定帧窗口。
    pub fn write_jsonl(
        path: impl AsRef<Path>,
        meta: Option<&TraceMeta>,
        events: &[TraceEvent],
    ) -> std::io::Result<()> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        let mut w = BufWriter::new(file);
        if let Some(m) = meta {
            writeln!(w, "{}", serde_json::json!({ "meta": m }))?;
        }
        for ev in events {
            writeln!(w, "{}", serde_json::to_string(ev).unwrap_or_default())?;
        }
        w.flush()
    }

    /// 单个实体的轨迹稳定性评分。
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct EntityStats {
        pub channel: String,
        pub scope: String,
        pub entity: String,
        pub frames: usize,
        pub evictions: usize,
        pub flips_60deg: usize,
        pub flips_120deg: usize,
        pub target_flips_60deg: usize,
        pub reversals: usize,
        pub max_jump_px: f64,
        pub p95_jump_px: f64,
        pub max_target_jump_px: f64,
        pub mode_counts: BTreeMap<String, usize>,
        pub eviction_breakdown: BTreeMap<String, usize>,
    }

    /// Top-K 异常跳变/翻面帧快照，便于 Agent 一眼定位根因。
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct AnomalyEvent {
        pub entity: String,
        pub frame: u64,
        pub anchor_px: [f64; 2],
        pub prev_off_px: [f64; 2],
        pub new_off_px: [f64; 2],
        pub prev_target_px: [f64; 2],
        pub new_target_px: [f64; 2],
        pub jump_px: f64,
        pub target_jump_px: f64,
        pub angle_jump_deg: f64,
        pub target_angle_jump_deg: f64,
        pub mode: String,
        pub evicted_by: String,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct TrajectoryReport {
        pub meta: Option<TraceMeta>,
        pub entities: Vec<EntityStats>,
        pub top_anomalies: Vec<AnomalyEvent>,
    }

    fn angle_diff_deg(a: [f64; 2], b: [f64; 2]) -> f64 {
        let la = a[0].hypot(a[1]);
        let lb = b[0].hypot(b[1]);
        if la < 3.0 || lb < 3.0 {
            return 0.0;
        }
        let cos = ((a[0] * b[0] + a[1] * b[1]) / (la * lb)).clamp(-1.0, 1.0);
        cos.acos().to_degrees()
    }

    /// 分析一组偏移轨迹事件，生成 Agent 友好的 L1 统计评分表与 Top-K 异常帧。
    pub fn analyze_offset_trajectories(
        events: &[TraceEvent],
        meta: Option<TraceMeta>,
        top_k: usize,
    ) -> TrajectoryReport {
        let mut grouped: BTreeMap<(String, String, String), Vec<&TraceEvent>> = BTreeMap::new();
        for ev in events {
            grouped
                .entry((ev.channel.clone(), ev.scope.clone(), ev.entity.clone()))
                .or_default()
                .push(ev);
        }

        let mut entities = Vec::new();
        let mut anomalies = Vec::new();

        for ((channel, scope, entity), mut list) in grouped {
            list.sort_by_key(|e| e.frame);
            let mut mode_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut eviction_breakdown: BTreeMap<String, usize> = BTreeMap::new();
            let mut evictions = 0usize;
            let mut flips_60deg = 0usize;
            let mut flips_120deg = 0usize;
            let mut target_flips_60deg = 0usize;
            let mut reversals = 0usize;
            let mut jumps: Vec<f64> = Vec::new();
            let mut max_target_jump_px = 0.0_f64;

            let mut prev_placed: Option<[f64; 2]> = None;
            let mut prev_target: Option<[f64; 2]> = None;
            let mut prev_target_step: Option<[f64; 2]> = None;

            for ev in &list {
                let mode = ev.mode.as_deref().unwrap_or("Unknown");
                *mode_counts.entry(mode.to_owned()).or_insert(0) += 1;
                if let Some(reason) = ev.evicted_by.as_deref()
                    && !reason.is_empty()
                {
                    evictions += 1;
                    *eviction_breakdown.entry(reason.to_owned()).or_insert(0) += 1;
                }

                let cur_placed = ev.placed_off_px.unwrap_or([0.0, 0.0]);
                let cur_target = ev.target_off_px.unwrap_or(cur_placed);

                if let (Some(pp), Some(pt)) = (prev_placed, prev_target) {
                    let jump = (cur_placed[0] - pp[0]).hypot(cur_placed[1] - pp[1]);
                    let t_jump = (cur_target[0] - pt[0]).hypot(cur_target[1] - pt[1]);
                    jumps.push(jump);
                    if t_jump > max_target_jump_px {
                        max_target_jump_px = t_jump;
                    }
                    let ang = angle_diff_deg(pp, cur_placed);
                    let t_ang = angle_diff_deg(pt, cur_target);
                    if ang > 60.0 {
                        flips_60deg += 1;
                    }
                    if ang > 120.0 {
                        flips_120deg += 1;
                    }
                    if t_ang > 60.0 {
                        target_flips_60deg += 1;
                    }
                    let step = [cur_target[0] - pt[0], cur_target[1] - pt[1]];
                    let step_len = step[0].hypot(step[1]);
                    if step_len > 2.0 {
                        if let Some(ps) = prev_target_step {
                            let pl = ps[0].hypot(ps[1]);
                            if pl > 2.0
                                && (step[0] * ps[0] + step[1] * ps[1]) / (step_len * pl) < -0.35
                            {
                                reversals += 1;
                            }
                        }
                        prev_target_step = Some(step);
                    }

                    if jump > 8.0 || t_jump > 10.0 || ang > 45.0 || t_ang > 45.0 {
                        anomalies.push(AnomalyEvent {
                            entity: entity.clone(),
                            frame: ev.frame,
                            anchor_px: ev.anchor_px.unwrap_or([0.0, 0.0]),
                            prev_off_px: pp,
                            new_off_px: cur_placed,
                            prev_target_px: pt,
                            new_target_px: cur_target,
                            jump_px: jump,
                            target_jump_px: t_jump,
                            angle_jump_deg: ang,
                            target_angle_jump_deg: t_ang,
                            mode: mode.to_owned(),
                            evicted_by: ev.evicted_by.clone().unwrap_or_default(),
                        });
                    }
                }
                prev_placed = Some(cur_placed);
                prev_target = Some(cur_target);
            }

            jumps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let max_jump_px = jumps.last().copied().unwrap_or(0.0);
            let p95_jump_px = if jumps.is_empty() {
                0.0
            } else {
                jumps[(jumps.len() - 1) * 95 / 100]
            };

            entities.push(EntityStats {
                channel,
                scope,
                entity,
                frames: list.len(),
                evictions,
                flips_60deg,
                flips_120deg,
                target_flips_60deg,
                reversals,
                max_jump_px,
                p95_jump_px,
                max_target_jump_px,
                mode_counts,
                eviction_breakdown,
            });
        }

        anomalies.sort_by(|a, b| {
            let sa = a.target_angle_jump_deg + a.target_jump_px * 2.0 + a.jump_px * 2.0;
            let sb = b.target_angle_jump_deg + b.target_jump_px * 2.0 + b.jump_px * 2.0;
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        anomalies.truncate(top_k);

        TrajectoryReport {
            meta,
            entities,
            top_anomalies: anomalies,
        }
    }

    impl TrajectoryReport {
        /// 生成紧凑的 Agent L1 诊断报告（Markdown 表格 + Top-K 异常窗口）。
        pub fn to_agent_markdown(&self) -> String {
            let mut out = String::new();
            if let Some(m) = &self.meta {
                out.push_str(&format!(
                    "# Trajectory Report: {}\nviewport={:.0}x{:.0}px style_scale={:.3} frames={} dt={:.2}ms unit={}\n\n",
                    m.lesson, m.viewport_px[0], m.viewport_px[1], m.style_scale, m.frames, m.dt_ms, m.unit
                ));
            }
            out.push_str("| entity | frames | evict | flip60 | flip120 | tFlip60 | rev | maxJ_px | tMaxJ_px | p95J_px | evicted_by |\n");
            out.push_str(
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n",
            );
            for e in &self.entities {
                let reasons = if e.eviction_breakdown.is_empty() {
                    "-".to_owned()
                } else {
                    e.eviction_breakdown
                        .iter()
                        .map(|(k, v)| format!("{k}:{v}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                out.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {} |\n",
                    e.entity,
                    e.frames,
                    e.evictions,
                    e.flips_60deg,
                    e.flips_120deg,
                    e.target_flips_60deg,
                    e.reversals,
                    e.max_jump_px,
                    e.max_target_jump_px,
                    e.p95_jump_px,
                    reasons
                ));
            }
            if !self.top_anomalies.is_empty() {
                out.push_str("\n## Top Anomalies\n");
                for a in &self.top_anomalies {
                    out.push_str(&format!(
                        "- `{}` @ f={:03} anchor=({:.1},{:.1}) off=({:+.1},{:+.1})->({:+.1},{:+.1}) Δ={:.1}px Δθ={:.0}° | tgt=({:+.1},{:+.1})->({:+.1},{:+.1}) tΔ={:.1}px tΔθ={:.0}° | mode={} evicted_by={}\n",
                        a.entity,
                        a.frame,
                        a.anchor_px[0],
                        a.anchor_px[1],
                        a.prev_off_px[0],
                        a.prev_off_px[1],
                        a.new_off_px[0],
                        a.new_off_px[1],
                        a.jump_px,
                        a.angle_jump_deg,
                        a.prev_target_px[0],
                        a.prev_target_px[1],
                        a.new_target_px[0],
                        a.new_target_px[1],
                        a.target_jump_px,
                        a.target_angle_jump_deg,
                        a.mode,
                        if a.evicted_by.is_empty() { "-" } else { &a.evicted_by }
                    ));
                }
            }
            out
        }
    }
}
