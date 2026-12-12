//! 将宿主音频时钟和按 sayId 提供的标记接回课程时间线。

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};

use serde::Deserialize;
use serde_json::{Value, json};
use tutorlang::SayBeatCue;

use crate::caption_splitter::TimedCaptionMark;
use crate::reader_state::PlayerState;

static NEXT_STREAM: AtomicU32 = AtomicU32::new(1);

#[derive(Default)]
pub(crate) struct Narration {
    stream: Option<Stream>,
    completed_until: usize,
}

struct Stream {
    id: u32,
    first: usize,
    end: usize,
    played_ms: Option<f64>,
    starts: Vec<Option<f64>>,
    settings: Settings,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Settings {
    pub playing: bool,
    pub rate: f64,
    pub muted: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Snapshot {
    pub(crate) id: u32,
    pub(crate) position_ms: f64,
    #[serde(default)]
    pub(crate) wait_elapsed_ms: f64,
    #[serde(default)]
    pub(crate) finished: bool,
    #[serde(default)]
    pub(crate) failed: bool,
    pub(crate) duration_ms: Option<f64>,
    #[serde(default)]
    pub(crate) alignment: Vec<Alignment>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Alignment {
    pub(crate) say_id: String,
    pub(crate) start_ms: f64,
    pub(crate) marks: Vec<Mark>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Mark {
    pub(crate) text_start: usize,
    pub(crate) text_end: usize,
    pub(crate) source_ms: f64,
}

impl Narration {
    pub fn stop(&mut self) -> Option<Value> {
        self.stream
            .take()
            .map(|s| json!({ "type": "stop", "id": s.id }))
    }

    pub fn reset(&mut self) -> Option<Value> {
        self.completed_until = 0;
        self.stop()
    }

    pub fn control(&mut self, settings: Settings) -> Option<Value> {
        let stream = self.stream.as_mut()?;
        if settings == stream.settings {
            return None;
        }
        stream.settings = settings;
        Some(command("control", stream.id, settings))
    }

    pub fn step(
        &mut self,
        state: &mut PlayerState,
        time: f64,
        settings: Settings,
        aligned: bool,
        snapshot: Option<&Snapshot>,
    ) -> (Option<f64>, Option<Value>) {
        if let Some(stream) = self.stream.as_mut() {
            let Some(frame) = snapshot.filter(|frame| frame.id == stream.id) else {
                return (Some(time), None);
            };
            if frame.failed {
                let covered_until = stream.end;
                self.completed_until = covered_until;
                return (None, self.stop());
            }
            let origin = state.beats[stream.first].start_ms;
            stream.apply_timing(state, frame);
            let position = origin + frame.position_ms + frame.wait_elapsed_ms;
            if frame.finished {
                self.completed_until = stream.end;
                return (Some(position), self.stop());
            }
            return (Some(position), None);
        }

        let Some(first) = state.timeline.evaluate_at(time).active_beat_index else {
            return (None, None);
        };
        let beat = &state.beats[first];
        if first < self.completed_until
            || beat.speech_text.trim().is_empty()
            || time - beat.start_ms >= beat.speech_duration_ms
        {
            return (None, None);
        }
        let end = batch_end(&state.beats, first, aligned);
        let id = NEXT_STREAM.fetch_add(1, Ordering::Relaxed);
        let mut request = command("start", id, settings);
        request["says"] = Value::Array(
            state.beats[first..end]
                .iter()
                .map(|beat| {
                    json!({
                        "sayId": beat.beat_id,
                        "speechText": beat.speech_text,
                        "durationMs": beat.speech_duration_ms,
                    })
                })
                .collect(),
        );
        request["pauses"] = Value::Array(state.beats[first..end].windows(2)
            .filter(|pair| pair[0].wait_after_ms > 0.0)
            .map(|pair| json!({ "beforeSayId": pair[1].beat_id, "durationMs": pair[0].wait_after_ms }))
            .collect());
        request["offsetMs"] = json!((time - beat.start_ms).max(0.0));
        self.stream = Some(Stream {
            id,
            first,
            end,
            played_ms: None,
            settings,
            starts: (first..end)
                .map(|index| (index == first).then_some(0.0))
                .collect(),
        });
        (Some(time), Some(request))
    }
}

fn command(kind: &str, id: u32, settings: Settings) -> Value {
    json!({ "type": kind, "id": id, "playing": settings.playing, "rate": settings.rate, "muted": settings.muted })
}

fn batch_end(beats: &[SayBeatCue], first: usize, aligned: bool) -> usize {
    let mut end = first + 1;
    while let Some(next) = beats.get(end) {
        let previous = &beats[end - 1];
        if (!aligned && previous.wait_after_ms > 0.0)
            || previous.gate_after.is_some()
            || next.card_id != previous.card_id
            || next.speech_text.trim().is_empty()
        {
            break;
        }
        end += 1;
    }
    end
}

impl Stream {
    fn apply_timing(&mut self, state: &mut PlayerState, frame: &Snapshot) {
        for (slot, beat) in state.beats[self.first..self.end].iter().enumerate() {
            let proposed = frame
                .alignment
                .iter()
                .find(|row| row.say_id == beat.beat_id);
            if slot > 0
                && self.starts[slot]
                    .zip(self.played_ms)
                    .is_none_or(|(start, played)| start > played)
            {
                self.starts[slot] = proposed.map(|row| row.start_ms).or(self.starts[slot]);
            }
        }
        let mut start = 0.0_f64;
        let mut changed = false;
        for index in self.first..self.end {
            let slot = index - self.first;
            let beat = &state.beats[index];
            let continues = index + 1 < self.end;
            let next_start = self.starts.get(slot + 1).copied().flatten();
            let end = if continues {
                next_start
            } else {
                frame.duration_ms
            };
            let fallback = start + beat.speech_duration_ms;
            let duration = (end.unwrap_or_else(|| {
                if continues {
                    fallback
                } else {
                    fallback.max(frame.position_ms + 100.0)
                }
            }) - start)
                .max(1.0);
            let aligned_row = frame
                .alignment
                .iter()
                .find(|row| row.say_id == beat.beat_id);
            let keywords = aligned_row
                .map(|row| keyword_times(beat, row, start))
                .unwrap_or_default();
            if let Some(row) = aligned_row
                && !row.marks.is_empty()
            {
                let beat_id = beat.beat_id.clone();
                let timed: Vec<TimedCaptionMark> = row
                    .marks
                    .iter()
                    .map(|m| TimedCaptionMark {
                        text_start: m.text_start,
                        text_end: m.text_end,
                        relative_ms: (m.source_ms - start).max(0.0),
                    })
                    .collect();
                state.caption_marks.insert(beat_id, timed);
            }
            let beat = &state.beats[index];
            let played = self
                .played_ms
                .filter(|time| *time >= start)
                .map(|time| time - start);
            if (duration - beat.speech_duration_ms).abs() >= 0.5
                || (continues
                    && beat.total_duration_ms != beat.speech_duration_ms + beat.wait_after_ms)
                || keywords
                    .iter()
                    .any(|(key, time)| beat.keyword_times_ms.get(key) != Some(time))
            {
                state
                    .timeline
                    .apply_stream_timing(index, duration, &keywords, played, continues);
                changed = true;
            }
            start += duration;
        }
        if changed {
            state.beats = state.timeline.beats().to_vec();
        }
        if frame.position_ms > 0.0 {
            self.played_ms = Some(frame.position_ms);
        }
    }
}

fn keyword_times(beat: &SayBeatCue, row: &Alignment, start: f64) -> HashMap<String, f64> {
    beat.keywords
        .iter()
        .filter_map(|keyword| {
            let byte_start = beat.speech_text.find(keyword)?;
            let text_start = beat.speech_text[..byte_start].encode_utf16().count();
            let mark = row
                .marks
                .iter()
                .find(|mark| mark.text_start <= text_start && mark.text_end > text_start)?;
            Some((keyword.clone(), (mark.source_ms - start).max(0.0)))
        })
        .collect()
}

#[cfg(test)]
#[path = "narration_tests.rs"]
mod tests;
