import type { NarrationCommand, TTSAlignment, TTSClient, TTSRequest } from "./tts.js";

export interface NarrationSnapshot {
  id: number;
  positionMs: number;
  waitElapsedMs: number;
  durationMs?: number;
  finished: boolean;
  failed: boolean;
  error?: string;
  alignment: readonly TTSAlignment[];
}

interface PCMChunk {
  start: number;
  end: number;
  samples: Int16Array;
}

interface ScheduledChunk {
  source: AudioBufferSourceNode;
  at: number;
  until: number;
  start: number;
  end: number;
}

interface AudioStream {
  id: number;
  offsetMs: number;
  playing: boolean;
  rate: number;
  gain: GainNode;
  abort: AbortController;
  alignment: readonly TTSAlignment[];
  chunks: PCMChunk[];
  scheduled: ScheduledChunk[];
  sampleRate: number;
  received: number;
  position: number;
  through: number;
  pauses: TeachingPause[];
  total?: number;
  error?: string;
}

interface TeachingPause {
  beforeSayId: string;
  durationMs: number;
  elapsedMs: number;
  frame?: number;
  lastTick?: number;
}

const SCHEDULE_SECONDS = 0.18;
const MAX_AHEAD_SECONDS = 5;
const MAX_UNALIGNED_SECONDS = 30;

/** 播放单声道 PCM。时间只按已经输出的源采样帧推进。 */
export function createNarrationOutput(client: TTSClient, publish: (snapshot: NarrationSnapshot) => void) {
  let context: AudioContext | undefined;
  let stream: AudioStream | undefined;
  let timer: ReturnType<typeof setInterval> | undefined;

  async function unlock() {
    context ??= new AudioContext();
    if (context.state === "suspended") await context.resume();
  }

  function stop() {
    if (!stream) return;
    stream.abort.abort();
    clearInterval(timer);
    for (const node of stream.scheduled) node.source.stop();
    stream.gain.disconnect();
    stream = undefined;
  }

  function updateClock(current: AudioStream) {
    const now = context?.currentTime ?? 0;
    while (current.scheduled.length && current.scheduled[0].until <= now) {
      current.position = current.scheduled[0].end;
      current.scheduled.shift();
    }
    const head = current.scheduled[0];
    if (head && now > head.at) {
      current.position = Math.min(head.end, head.start + Math.floor((now - head.at) * current.rate * current.sampleRate));
    }
    while (current.chunks.length && current.chunks[0].end <= current.position) current.chunks.shift();
  }

  function schedule(current: AudioStream) {
    if (!current.sampleRate || !context) return;
    updateClock(current);
    if (!current.playing || context.state !== "running" || current.error) return;
    const tail = current.scheduled.at(-1);
    let start = tail?.end ?? current.position;
    let at = tail?.until ?? context.currentTime + 0.025;
    let limit = Math.min(current.received, current.total ?? current.through);
    for (const pause of current.pauses) {
      if (pause.elapsedMs >= pause.durationMs) continue;
      if (pause.frame === undefined) {
        const boundary = current.alignment.find(row => row.sayId === pause.beforeSayId);
        if (!boundary) break;
        const nominal = Math.round(boundary.startMs * current.sampleRate / 1000);
        if (nominal > current.received) {
          limit = Math.min(limit, nominal);
          break;
        }
        // 保留所有源采样。插入静默前在句尾 120ms 内优先找低能量区。
        pause.frame = quietCut(current, Math.max(start, nominal));
      }
      if (current.position >= pause.frame && current.scheduled.length === 0) {
        const now = context.currentTime;
        pause.elapsedMs = Math.min(pause.durationMs,
          pause.elapsedMs + (now - (pause.lastTick ?? now)) * 1000 * current.rate);
        pause.lastTick = now;
        if (pause.elapsedMs >= pause.durationMs) continue;
      }
      limit = Math.min(limit, pause.frame);
      break;
    }
    const horizon = context.currentTime + SCHEDULE_SECONDS;
    while (start < limit && at < horizon) {
      const chunk = current.chunks.find(part => part.start <= start && part.end > start);
      if (!chunk) break;
      const frameLimit = Math.max(1, Math.floor((horizon - at) * current.sampleRate * current.rate));
      const end = Math.min(chunk.end, limit, start + frameLimit);
      const buffer = context.createBuffer(1, end - start, current.sampleRate);
      const channel = buffer.getChannelData(0);
      for (let frame = start; frame < end; frame++) channel[frame - start] = chunk.samples[frame - chunk.start] / 32768;
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.playbackRate.value = current.rate;
      source.connect(current.gain);
      source.start(at);
      const until = at + (end - start) / current.sampleRate / current.rate;
      current.scheduled.push({ source, at, until, start, end });
      start = end;
      at = until;
    }
  }

  function quietCut(current: AudioStream, nominal: number): number {
    const scheduledEnd = current.scheduled.at(-1)?.end ?? current.position;
    const window = Math.ceil(current.sampleRate * 0.025);
    const earliest = Math.max(scheduledEnd, nominal - current.sampleRate * 0.12);
    for (let end = nominal; end - window >= earliest; end -= window) {
      let energy = 0;
      let frames = 0;
      for (const chunk of current.chunks) {
        for (let frame = Math.max(chunk.start, end - window); frame < Math.min(end, chunk.end); frame++) {
          const sample = chunk.samples[frame - chunk.start] / 32768;
          energy += sample * sample;
          frames++;
        }
      }
      if (frames === window && energy / frames < 0.0000631) return end;
    }
    return nominal;
  }

  function snapshot(current: AudioStream) {
    const rate = current.sampleRate;
    const finished = current.total !== undefined && current.position >= current.total;
    publish({
      id: current.id,
      positionMs: rate ? current.position * 1000 / rate : current.offsetMs,
      waitElapsedMs: current.pauses.reduce((total, pause) => total + pause.elapsedMs, 0),
      durationMs: current.total === undefined ? undefined : current.total * 1000 / rate,
      alignment: current.alignment,
      finished,
      failed: Boolean(current.error),
      error: current.error,
    });
    if (finished || current.error) clearInterval(timer);
  }

  async function consume(current: AudioStream, request: TTSRequest) {
    try {
      for await (const event of client.synthesize(request, current.abort.signal)) {
        if (current.abort.signal.aborted) return;
        switch (event.type) {
          case "start":
            if (current.sampleRate || !Number.isInteger(event.sampleRate) || event.sampleRate < 8000 || event.sampleRate > 96000) {
              throw new Error("无效的旁白采样率");
            }
            current.sampleRate = event.sampleRate;
            current.position = Math.round(current.offsetMs * event.sampleRate / 1000);
            if (current.pauses.length && event.aligned === false) {
              throw new Error("本次旁白无法提供教学停顿所需的句子边界");
            }
            current.through = (event.aligned ?? client.aligned) ? 0 : Infinity;
            break;
          case "alignment":
            if (!current.sampleRate || !Number.isFinite(event.throughMs) || event.throughMs < 0) {
              throw new Error("旁白对齐范围无效");
            }
            current.alignment = event.says;
            current.through = Math.floor(event.throughMs * current.sampleRate / 1000);
            break;
          case "audio": {
            if (!current.sampleRate || event.startFrame !== current.received || !(event.samples instanceof Int16Array)) {
              throw new Error("旁白音频帧不连续");
            }
            const end = event.startFrame + event.samples.length;
            if (end > current.position) current.chunks.push({ start: event.startFrame, end, samples: event.samples });
            current.received = end;
            break;
          }
          case "done":
            if (!current.sampleRate || !current.received || event.totalFrames !== current.received) {
              throw new Error("旁白结束帧与收到的音频不一致");
            }
            current.total = current.received;
            if (current.pauses.some(pause => !current.alignment.some(row => row.sayId === pause.beforeSayId))) {
              throw new Error("教学停顿缺少句子边界");
            }
            current.position = Math.min(current.position, current.total);
            break;
        }
        schedule(current);
        if (current.total !== undefined) return;
        while (!current.abort.signal.aborted && current.received - current.position > current.sampleRate * MAX_AHEAD_SECONDS) {
          if (current.through <= current.position) {
            if (current.received - current.position > current.sampleRate * MAX_UNALIGNED_SECONDS) {
              throw new Error("旁白音频长时间缺少对应的时间戳");
            }
            break;
          }
          await new Promise(resolve => setTimeout(resolve, 45));
          schedule(current);
        }
      }
      throw new Error("旁白流提前结束");
    } catch (error) {
      if (current.abort.signal.aborted) return;
      for (const node of current.scheduled) node.source.stop();
      current.scheduled = [];
      current.error = error instanceof Error ? error.message : String(error);
      snapshot(current);
    }
  }

  function start(command: Extract<NarrationCommand, { type: "start" }>) {
    stop();
    context ??= new AudioContext();
    const gain = context.createGain();
    gain.gain.value = command.muted ? 0 : 1;
    gain.connect(context.destination);
    const current: AudioStream = {
      ...command, gain, abort: new AbortController(), alignment: [], chunks: [], scheduled: [],
      sampleRate: 0, received: 0, position: 0, through: 0,
      pauses: command.pauses.map(pause => ({ ...pause, elapsedMs: 0 })),
    };
    stream = current;
    timer = setInterval(() => {
      schedule(current);
      snapshot(current);
    }, 25);
    void consume(current, { says: command.says, locale: command.locale, voiceId: command.voiceId });
  }

  return {
    unlock,
    command(command: NarrationCommand) {
      if (command.type === "start") {
        try {
          start(command);
        } catch (error) {
          publish({ id: command.id, positionMs: command.offsetMs, waitElapsedMs: 0,
            failed: true, finished: false, alignment: [], error: String(error) });
        }
        return;
      }
      const current = stream;
      if (!current || current.id !== command.id) return;
      if (command.type === "stop") return stop();
      updateClock(current);
      if (command.rate !== current.rate || command.playing !== current.playing) {
        for (const node of current.scheduled) node.source.stop();
        current.scheduled = [];
        for (const pause of current.pauses) pause.lastTick = undefined;
      }
      current.playing = command.playing;
      current.rate = command.rate;
      current.gain.gain.value = command.muted ? 0 : 1;
      schedule(current);
    },
    dispose() {
      stop();
      if (context) void context.close().catch(() => {});
      context = undefined;
    },
  };
}
