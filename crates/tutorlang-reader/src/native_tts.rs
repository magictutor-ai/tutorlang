//! 原生 macOS 旁白语音输出（基于系统 `/usr/bin/say`），在无外部 Web TTS 宿主时提供开箱即用的桌面端语音播讲。

/// 从口播文本中剥离 `[word|lang:phoneme]` 读音标注，保留展示词 `word`。
pub(crate) fn strip_phoneme_markup(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find(']') {
            let inside = &after_open[..close];
            if let Some((word, lang_phoneme)) = inside.split_once('|')
                && (lang_phoneme.starts_with("zh:")
                    || lang_phoneme.starts_with("en:")
                    || lang_phoneme.starts_with("ja:"))
                && !word.contains('\n')
            {
                out.push_str(word);
                rest = &after_open[close + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after_open;
    }
    out.push_str(rest);
    out
}

/// 根据 `offset_ms / total_ms` 将口播文本按词边界向左吸附并截取剩余片段，用于中段起播。
pub(crate) fn slice_speech_from_offset(text: &str, offset_ms: f64, total_ms: f64) -> &str {
    let trimmed = text.trim();
    if trimmed.is_empty() || offset_ms <= 50.0 || total_ms <= 1.0 {
        return trimmed;
    }
    let frac = (offset_ms / total_ms).clamp(0.0, 0.96);
    if frac <= 0.02 {
        return trimmed;
    }
    let char_count = trimmed.chars().count();
    let target_char = ((char_count as f64) * frac).round() as usize;
    let target_byte = trimmed
        .char_indices()
        .nth(target_char)
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    if target_byte >= trimmed.len() {
        return trimmed;
    }
    let segmenter = icu_segmenter::WordSegmenter::new_auto(Default::default());
    let mut best = 0usize;
    for b in segmenter.segment_str(trimmed) {
        if b <= target_byte {
            best = b;
        } else {
            break;
        }
    }
    let sliced = trimmed[best..].trim_start();
    if sliced.is_empty() { trimmed } else { sliced }
}

#[cfg(target_os = "macos")]
fn contains_cjk(text: &str) -> bool {
    text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

#[cfg(target_os = "macos")]
mod platform {
    use std::collections::HashMap;
    use std::process::{Child, Command, Stdio};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use serde_json::Value;

    use super::{contains_cjk, slice_speech_from_offset, strip_phoneme_markup};
    use crate::narration::{Alignment, Snapshot};

    #[derive(Clone)]
    struct SayItem {
        say_id: String,
        speech_text: String,
        duration_ms: Option<f64>,
    }

    struct Inner {
        generation: u64,
        stream_id: u32,
        playing: bool,
        muted: bool,
        rate: f64,
        position_ms: f64,
        wait_elapsed_ms: f64,
        finished: bool,
        failed: bool,
        duration_ms: Option<f64>,
        alignment: Vec<Alignment>,
        active_child: Option<Child>,
    }

    impl Default for Inner {
        fn default() -> Self {
            Self {
                generation: 0,
                stream_id: 0,
                playing: false,
                muted: false,
                rate: 1.0,
                position_ms: 0.0,
                wait_elapsed_ms: 0.0,
                finished: false,
                failed: false,
                duration_ms: None,
                alignment: Vec::new(),
                active_child: None,
            }
        }
    }

    pub(crate) struct NativeTts {
        inner: Arc<Mutex<Inner>>,
    }

    fn has_tingting_voice() -> bool {
        static HAS_TINGTING: OnceLock<bool> = OnceLock::new();
        *HAS_TINGTING.get_or_init(|| {
            Command::new("/usr/bin/say")
                .args(["-v", "?"])
                .output()
                .ok()
                .map(|out| String::from_utf8_lossy(&out.stdout).contains("Tingting"))
                .unwrap_or(false)
        })
    }

    fn kill_active_child(inner: &mut Inner) {
        if let Some(mut child) = inner.active_child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn estimate_speech_ms(text: &str) -> f64 {
        let chars = text.chars().filter(|c| !c.is_whitespace()).count() as f64;
        (chars * 210.0).max(900.0)
    }

    impl NativeTts {
        pub fn is_available() -> bool {
            std::path::Path::new("/usr/bin/say").exists()
                && std::env::var_os("NSH_HEADLESS").is_none()
        }

        pub fn new() -> Self {
            Self {
                inner: Arc::new(Mutex::new(Inner::default())),
            }
        }

        pub fn handle_command(&self, cmd: &Value) {
            let Some(kind) = cmd.get("type").and_then(|v| v.as_str()) else {
                return;
            };
            match kind {
                "start" => {
                    let stream_id = cmd.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    let playing = cmd.get("playing").and_then(|v| v.as_bool()).unwrap_or(true);
                    let muted = cmd.get("muted").and_then(|v| v.as_bool()).unwrap_or(false);
                    let rate = cmd
                        .get("rate")
                        .and_then(|v| v.as_f64())
                        .filter(|r| r.is_finite() && *r > 0.0)
                        .unwrap_or(1.0);
                    let offset_ms = cmd
                        .get("offsetMs")
                        .and_then(|v| v.as_f64())
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(0.0);
                    let says: Vec<SayItem> = cmd
                        .get("says")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|row| {
                                    let say_id = row.get("sayId")?.as_str()?.to_owned();
                                    let speech_text =
                                        strip_phoneme_markup(row.get("speechText")?.as_str()?);
                                    let duration_ms = row
                                        .get("durationMs")
                                        .and_then(|v| v.as_f64())
                                        .filter(|d| d.is_finite() && *d > 0.0);
                                    Some(SayItem {
                                        say_id,
                                        speech_text,
                                        duration_ms,
                                    })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut pauses: HashMap<String, f64> = HashMap::new();
                    if let Some(arr) = cmd.get("pauses").and_then(|v| v.as_array()) {
                        for p in arr {
                            if let (Some(id), Some(dur)) = (
                                p.get("beforeSayId").and_then(|v| v.as_str()),
                                p.get("durationMs").and_then(|v| v.as_f64()),
                            ) && dur > 0.0
                            {
                                pauses.insert(id.to_owned(), dur);
                            }
                        }
                    }

                    let stream_gen = {
                        let mut st = self.inner.lock().unwrap();
                        kill_active_child(&mut st);
                        st.generation += 1;
                        st.stream_id = stream_id;
                        st.playing = playing;
                        st.muted = muted;
                        st.rate = rate;
                        st.position_ms = offset_ms;
                        st.wait_elapsed_ms = 0.0;
                        st.finished = false;
                        st.failed = false;
                        st.duration_ms = None;
                        st.alignment.clear();
                        st.generation
                    };

                    let shared = Arc::clone(&self.inner);
                    std::thread::spawn(move || {
                        run_worker(shared, stream_gen, offset_ms, says, pauses)
                    });
                }
                "control" => {
                    let id = cmd.get("id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    let mut st = self.inner.lock().unwrap();
                    if st.stream_id != id || st.finished {
                        return;
                    }
                    let new_playing = cmd
                        .get("playing")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(st.playing);
                    let new_muted = cmd
                        .get("muted")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(st.muted);
                    let new_rate = cmd
                        .get("rate")
                        .and_then(|v| v.as_f64())
                        .filter(|r| r.is_finite() && *r > 0.0)
                        .unwrap_or(st.rate);
                    if !new_playing || new_muted {
                        kill_active_child(&mut st);
                    }
                    st.playing = new_playing;
                    st.muted = new_muted;
                    st.rate = new_rate;
                }
                "stop" => {
                    self.stop();
                }
                _ => {}
            }
        }

        pub fn snapshot(&self) -> Option<Snapshot> {
            let st = self.inner.lock().ok()?;
            if st.stream_id == 0 {
                return None;
            }
            Some(Snapshot {
                id: st.stream_id,
                position_ms: st.position_ms,
                wait_elapsed_ms: st.wait_elapsed_ms,
                finished: st.finished,
                failed: st.failed,
                duration_ms: st.duration_ms,
                alignment: st
                    .alignment
                    .iter()
                    .map(|a| Alignment {
                        say_id: a.say_id.clone(),
                        start_ms: a.start_ms,
                        marks: Vec::new(),
                    })
                    .collect(),
            })
        }

        pub fn stop(&self) {
            if let Ok(mut st) = self.inner.lock() {
                kill_active_child(&mut st);
                st.generation += 1;
                st.stream_id = 0;
                st.playing = false;
            }
        }
    }

    impl Drop for NativeTts {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn run_worker(
        shared: Arc<Mutex<Inner>>,
        stream_gen: u64,
        offset_ms: f64,
        says: Vec<SayItem>,
        pauses: HashMap<String, f64>,
    ) {
        let use_tingting = has_tingting_voice();
        for (idx, item) in says.into_iter().enumerate() {
            // 处理句前教学停顿 wait(...)
            if let Some(&pause_ms) = pauses.get(&item.say_id) {
                let mut remaining = pause_ms;
                let mut last = Instant::now();
                while remaining > 0.5 {
                    std::thread::sleep(Duration::from_millis(16));
                    let now = Instant::now();
                    let dt = now.duration_since(last).as_secs_f64() * 1000.0;
                    last = now;
                    let mut st = shared.lock().unwrap();
                    if st.generation != stream_gen {
                        return;
                    }
                    if !st.playing {
                        continue;
                    }
                    let step = (dt * st.rate).min(remaining);
                    st.wait_elapsed_ms += step;
                    remaining -= step;
                }
            }

            // 等待恢复播放，并记录本句起点
            let (muted, rate) = loop {
                let mut st = shared.lock().unwrap();
                if st.generation != stream_gen {
                    return;
                }
                if st.playing {
                    let pos = if idx == 0 { 0.0 } else { st.position_ms };
                    if !st.alignment.iter().any(|a| a.say_id == item.say_id) {
                        st.alignment.push(Alignment {
                            say_id: item.say_id.clone(),
                            start_ms: pos,
                            marks: Vec::new(),
                        });
                    }
                    break (st.muted, st.rate);
                }
                drop(st);
                std::thread::sleep(Duration::from_millis(20));
            };

            let est_dur = item
                .duration_ms
                .unwrap_or_else(|| estimate_speech_ms(&item.speech_text));
            let trimmed = if idx == 0 && offset_ms > 50.0 {
                slice_speech_from_offset(&item.speech_text, offset_ms, est_dur)
            } else {
                item.speech_text.trim()
            };
            if trimmed.is_empty() {
                continue;
            }

            if muted {
                // 静音模式：按估算时长推进时间轴
                let mut remaining = if idx == 0 && offset_ms > 50.0 {
                    (est_dur - offset_ms).max(400.0)
                } else {
                    estimate_speech_ms(trimmed)
                };
                let mut last = Instant::now();
                while remaining > 0.5 {
                    std::thread::sleep(Duration::from_millis(16));
                    let now = Instant::now();
                    let dt = now.duration_since(last).as_secs_f64() * 1000.0;
                    last = now;
                    let mut st = shared.lock().unwrap();
                    if st.generation != stream_gen {
                        return;
                    }
                    if !st.playing {
                        continue;
                    }
                    if !st.muted {
                        break;
                    }
                    let step = (dt * st.rate).min(remaining);
                    st.position_ms += step;
                    remaining -= step;
                }
                continue;
            }

            // 非静音：调用系统 /usr/bin/say
            let wpm = (185.0 * rate).round().clamp(90.0, 420.0) as u32;
            let mut cmd = Command::new("/usr/bin/say");
            if use_tingting && contains_cjk(trimmed) {
                cmd.args(["-v", "Tingting"]);
            }
            cmd.args(["-r", &wpm.to_string(), trimmed])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());

            let Ok(child) = cmd.spawn() else {
                let mut st = shared.lock().unwrap();
                if st.generation == stream_gen {
                    st.failed = true;
                }
                return;
            };
            {
                let mut st = shared.lock().unwrap();
                if st.generation != stream_gen {
                    drop(st);
                    let mut c = child;
                    let _ = c.kill();
                    let _ = c.wait();
                    return;
                }
                st.active_child = Some(child);
            }

            let mut last = Instant::now();
            loop {
                std::thread::sleep(Duration::from_millis(16));
                let now = Instant::now();
                let dt = now.duration_since(last).as_secs_f64() * 1000.0;
                last = now;

                let mut st = shared.lock().unwrap();
                if st.generation != stream_gen {
                    kill_active_child(&mut st);
                    return;
                }
                let Some(child) = st.active_child.as_mut() else {
                    // 外部因暂停或静音杀掉了子进程：等待恢复后继续下一句
                    if !st.playing || st.muted {
                        break;
                    }
                    break;
                };
                match child.try_wait() {
                    Ok(Some(_status)) => {
                        st.active_child = None;
                        st.position_ms += dt * st.rate;
                        break;
                    }
                    Ok(None) => {
                        st.position_ms += dt * st.rate;
                    }
                    Err(_) => {
                        st.active_child = None;
                        break;
                    }
                }
            }
        }

        let mut st = shared.lock().unwrap();
        if st.generation == stream_gen {
            st.finished = true;
            st.duration_ms = Some(st.position_ms);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use serde_json::Value;

    use crate::narration::Snapshot;

    pub(crate) struct NativeTts;

    impl NativeTts {
        pub fn is_available() -> bool {
            false
        }

        pub fn new() -> Self {
            Self
        }

        pub fn handle_command(&self, _cmd: &Value) {}

        pub fn snapshot(&self) -> Option<Snapshot> {
            None
        }

        pub fn stop(&self) {}
    }
}

pub(crate) use platform::NativeTts;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_phoneme_markup_keeping_display_word() {
        assert_eq!(
            strip_phoneme_markup("先求[角|zh:jiao3]的[余弦|zh:yu2 xian2]值"),
            "先求角的余弦值"
        );
        assert_eq!(
            strip_phoneme_markup("普通文本 [非标注] 和 [α|en:alpha]"),
            "普通文本 [非标注] 和 α"
        );
    }

    #[test]
    fn stop_and_snapshot_are_safe_when_idle() {
        let tts = NativeTts::new();
        assert!(tts.snapshot().is_none());
        tts.stop();
        assert!(tts.snapshot().is_none());
    }

    #[test]
    fn slices_speech_from_offset_on_word_boundary() {
        let zh = "研究使用了北京大学团队的新方法";
        let sliced = slice_speech_from_offset(zh, 1500.0, 3000.0);
        assert!(zh.ends_with(sliced));
        assert!(
            sliced.starts_with("北京") || sliced.starts_with("团队") || sliced.len() < zh.len()
        );

        let en = "Hello world from TutorLang reader";
        let en_sliced = slice_speech_from_offset(en, 1500.0, 3000.0);
        assert!(en.ends_with(en_sliced));
        assert!(!en_sliced.starts_with("orld"));
    }
}
