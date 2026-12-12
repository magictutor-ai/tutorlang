const SAMPLE_RATE = 24000;
const FISH_ENDPOINT = "https://api.fish.audio/v1/tts/stream/with-timestamp";
const PHONEME = /\[([^\[\]|\r\n]+)\|(zh|en|ja):([^\[\]|\r\n]+)\]/gu;

function comparable(text: string) {
  return text.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}\p{M}]/gu, "");
}

function prepareText(says: readonly TTSSay[], locale: string | undefined, model: string) {
  const positions: Position[] = [];
  let plain = "";
  function append(text: string, sayId: string, offset: number) {
    for (const character of text) {
      const normalized = comparable(character);
      plain += normalized;
      for (let n = 0; n < normalized.length; n++) positions.push({ sayId, start: offset, end: offset + character.length });
      offset += character.length;
    }
  }
  const rewrite = /^zh(?:-|$)/iu.test(locale ?? "")
    ? (text: string) => text.replace(/[A-Z]{2,}/gu, letters => [...letters].join(":"))
      .replace(/([A-Za-z])\s*撇/gu, "$1:撇")
    : (text: string) => text;
  const markers: [string, string][] = [];
  const text = says.map(say => {
    let offset = 0;
    let result = "";
    for (const match of say.speechText.matchAll(PHONEME)) {
      const prefix = say.speechText.slice(offset, match.index);
      append(prefix, say.sayId, offset);
      result += rewrite(prefix);
      const original = match[1];
      append(original, say.sayId, match.index + 1);
      if (model === "s1") result += original;
      else {
        result += `<|phoneme_start|>${match[3]}<|phoneme_end|>`;
        markers.push([match[3], original]);
      }
      offset = match.index + match[0].length;
    }
    const suffix = say.speechText.slice(offset);
    append(suffix, say.sayId, offset);
    return result + rewrite(suffix);
  }).join("\n");
  return { plain, positions, text, markers };
}

function projectAlignment(prepared: ReturnType<typeof prepareText>, snapshots: Map<number, FishPacket>, firstSayId: string) {
  const says = new Map<string, Omit<TTSAlignment, "marks"> & { marks: TTSAlignment["marks"][number][] }>();
  let throughMs = 0;
  let cursor = 0;
  for (const packet of [...snapshots.values()].sort((a, b) => a.chunk_seq - b.chunk_seq)) {
    const offset = packet.chunk_audio_offset_sec;
    if (!packet.alignment) continue;
    const { segments, audio_duration: duration } = packet.alignment;
    if (!Number.isFinite(offset) || offset < 0 || !Array.isArray(segments) || !(duration >= 0)) {
      throw new Error("Fish 返回了无效的对齐快照");
    }
    let lastEnd = 0;
    let unmappedStart;
    for (const { text, start, end } of segments) {
      if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end < start
          || start < lastEnd - 0.02 || end > duration + 0.06 || typeof text !== "string") {
        throw new Error("Fish 返回了越界的时间戳");
      }
      lastEnd = end;
      const token = comparable(text);
      if (!token) continue;
      const pronunciation = prepared.markers.find(([reading, original]) => comparable(reading) === token
        && prepared.plain.startsWith(comparable(original), cursor));
      const match = pronunciation ? comparable(pronunciation[1]) : token;
      const index = prepared.plain.indexOf(match, cursor);
      if (index < 0 || index - cursor > 12) {
        unmappedStart ??= (offset + start) * 1000;
        continue;
      }
      const positions = prepared.positions.slice(index, index + match.length);
      const sourceMs = (offset + start) * 1000;
      let unitStart = 0;
      while (unitStart < positions.length) {
        const begin = positions[unitStart];
        let unitEnd = unitStart + 1;
        while (positions[unitEnd]?.sayId === begin.sayId) unitEnd++;
        const time = sourceMs + (end - start) * 1000 * unitStart / match.length;
        const mark = { textStart: begin.start, textEnd: positions[unitEnd - 1].end, sourceMs: time };
        const earliest = unitStart === 0 ? unmappedStart ?? time : time;
        let say = says.get(begin.sayId);
        if (!say) {
          say = { sayId: begin.sayId, startMs: begin.sayId === firstSayId ? 0 : earliest, marks: [] };
          says.set(begin.sayId, say);
        }
        say.marks.push(mark);
        unitStart = unitEnd;
      }
      cursor = index + match.length;
      unmappedStart = undefined;
      throughMs = Math.max(throughMs, (offset + end) * 1000);
    }
  }
  return { type: "alignment" as const, says: [...says.values()], throughMs };
}

async function* parseSSE(body: ReadableStream<Uint8Array>): AsyncGenerator<FishPacket> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let data: string[] = [];
  try {
    while (true) {
      const { done, value } = await reader.read();
      pending += decoder.decode(value, { stream: !done });
      if (done) pending += "\n\n";
      let newline;
      while ((newline = pending.indexOf("\n")) >= 0) {
        const line = pending.slice(0, newline).replace(/\r$/u, "");
        pending = pending.slice(newline + 1);
        if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        if (!line && data.length) {
          const payload = data.join("\n");
          data = [];
          if (payload === "[DONE]") return;
          yield JSON.parse(payload);
        }
      }
      if (done) return;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function createFishTTSClient({ apiKey, model, referenceId, fetchImpl = fetch }: FishOptions): TTSClient {
  return {
    aligned: true,
    async *synthesize({ says, locale }, signal) {
      const prepared = prepareText(says, locale, model);
      const response = await fetchImpl(FISH_ENDPOINT, {
        method: "POST",
        signal,
        headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json", model },
        body: JSON.stringify({
          text: prepared.text, reference_id: referenceId, format: "pcm", sample_rate: SAMPLE_RATE,
          latency: "balanced", chunk_length: 100, condition_on_previous_chunks: true,
        }),
      });
      if (!response.ok || !response.body) throw new Error(`Fish 请求失败（HTTP ${response.status}）`);
      yield { type: "start", sampleRate: SAMPLE_RATE, aligned: true };
      const snapshots = new Map<number, FishPacket>();
      let sent = 0;
      let remainder = Buffer.alloc(0);
      for await (const packet of parseSSE(response.body)) {
        if (typeof packet.audio_base64 !== "string" || !Number.isInteger(packet.chunk_seq)) {
          throw new Error("Fish 返回了无效的音频事件");
        }
        if (packet.alignment) {
          snapshots.set(packet.chunk_seq, packet);
          yield projectAlignment(prepared, snapshots, says[0].sayId);
        }
        const bytes = Buffer.concat([remainder, Buffer.from(packet.audio_base64, "base64")]);
        const length = Math.floor(bytes.length / 2);
        remainder = bytes.subarray(length * 2);
        if (length) {
          const samples = new Int16Array(length);
          for (let i = 0; i < length; i++) samples[i] = bytes.readInt16LE(i * 2);
          yield { type: "audio", startFrame: sent, samples };
          sent += length;
        }
      }
      if (!sent || remainder.length) throw new Error("Fish 返回的 PCM 音频不完整");
      const finalAlignment = projectAlignment(prepared, snapshots, says[0].sayId);
      for (const say of says) {
        if (comparable(say.speechText) && !finalAlignment.says.some(row => row.sayId === say.sayId)) {
          throw new Error(`Fish 缺少 ${say.sayId} 的对齐时间戳`);
        }
      }
      yield { type: "done", totalFrames: sent };
    },
  };
}
import { Buffer } from "node:buffer";
import type { TTSAlignment, TTSClient, TTSSay } from "../../../bindings/web/core/src/tts.ts";

interface FishPacket {
  audio_base64: string;
  chunk_seq: number;
  chunk_audio_offset_sec: number;
  alignment: { audio_duration: number; segments: { text: string; start: number; end: number }[] } | null;
}

interface Position {
  sayId: string;
  start: number;
  end: number;
}

interface FishOptions {
  apiKey: string;
  model: string;
  referenceId?: string;
  fetchImpl?: typeof fetch;
}

