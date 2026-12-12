import assert from "node:assert/strict";
import { test } from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { createFishTTSClient } from "../apps/studio/web/fish-tts.ts";
import { createNarrationOutput, type NarrationSnapshot } from "../bindings/web/core/src/narration-output.ts";
import type { TTSClient } from "../bindings/web/core/src/tts.ts";

test("Fish 用一次请求合成两句，在连接结束前交付 PCM 与原文对齐", async () => {
  let upstream!: ReadableStreamDefaultController<Uint8Array>;
  const encoder = new TextEncoder();
  const response = new Response(new ReadableStream({ start(controller) { upstream = controller; } }));
  let requests = 0;
  const client = createFishTTSClient({
    apiKey: "fixture",
    model: "s2-pro",
    fetchImpl: async (_url, options) => {
      requests++;
      assert.deepEqual(JSON.parse(String(options?.body)), {
        text: "A:B:C 指向终点。\n再看 A:撇。", format: "pcm", sample_rate: 24000,
        latency: "balanced", chunk_length: 100, condition_on_previous_chunks: true,
      });
      return response;
    },
  });
  const stream = client.synthesize({ locale: "zh-CN", says: [
    { sayId: "a", speechText: "ABC 指向终点。" },
    { sayId: "b", speechText: "再看 A 撇。" },
  ] }, new AbortController().signal)[Symbol.asyncIterator]();
  assert.equal((await stream.next()).value.type, "start");
  function send(audio: Buffer, segments: { text: string; start: number; end: number }[]) {
    const data = encoder.encode(`data: ${JSON.stringify({
      chunk_seq: 0, chunk_audio_offset_sec: 0, audio_base64: audio.toString("base64"),
      alignment: { audio_duration: 0.02, segments },
    })}\r\n\r\n`);
    upstream.enqueue(data.subarray(0, 139));
    upstream.enqueue(data.subarray(139));
  }
  const first = { text: "A:B:C指向终点", start: 0, end: 0.01 };
  send(Buffer.alloc(481), [first]);
  assert.deepEqual((await stream.next()).value.says, [{
    sayId: "a", startMs: 0, marks: [{ textStart: 0, textEnd: 8, sourceMs: 0 }],
  }]);
  const firstAudio = (await stream.next()).value;
  assert.equal(firstAudio.type, "audio");
  assert.equal(firstAudio.samples.length, 240);
  send(Buffer.alloc(479), [first, { text: "再看A:撇", start: 0.01, end: 0.02 }]);
  const revised = (await stream.next()).value;
  assert.equal(revised.says[0].marks.length, 1);
  assert.deepEqual(revised.says[1], { sayId: "b", startMs: 10, marks: [{ textStart: 0, textEnd: 6, sourceMs: 10 }] });
  assert.equal((await stream.next()).value.startFrame, 240);
  upstream.enqueue(encoder.encode("data: [DONE]\n\n"));
  upstream.close();
  assert.deepEqual((await stream.next()).value, { type: "done", totalFrames: 480 });
  assert.equal((await stream.next()).done, true);
  assert.equal(requests, 1);
});

test("音频时钟逐帧推进，在批次内教学停顿处等待，停止时取消流", async () => {
  class TestContext {
    currentTime = 0;
    state = "running";
    destination = {};
    createGain() { return { gain: { value: 1 }, connect() {}, disconnect() {} }; }
    createBuffer(_channels: number, length: number) { return { getChannelData: () => new Float32Array(length) }; }
    createBufferSource() { return { playbackRate: { value: 1 }, connect() {}, start() {}, stop() {} }; }
    async close() {}
  }
  const context = new TestContext();
  const original = Object.getOwnPropertyDescriptor(globalThis, "AudioContext");
  Object.defineProperty(globalThis, "AudioContext", { configurable: true, value: function () { return context; } });
  let sourceSignal: AbortSignal | undefined;
  let closeStream!: () => void;
  const pending = new Promise<void>(resolve => { closeStream = resolve; });
  const client: TTSClient = {
    aligned: true,
    async *synthesize(_request, signal) {
      sourceSignal = signal;
      yield { type: "start", sampleRate: 24000, aligned: true };
      yield { type: "alignment", throughMs: 240, says: [
        { sayId: "a", startMs: 0, marks: [] }, { sayId: "b", startMs: 100, marks: [] },
      ] };
      yield { type: "audio", startFrame: 0, samples: new Int16Array(5760).fill(4000) };
      await pending;
      yield { type: "done", totalFrames: 5760 };
    },
  };
  let latest: NarrationSnapshot | undefined;
  const output = createNarrationOutput(client, frame => { latest = frame; });
  try {
    output.command({ type: "start", id: 1, offsetMs: 0, playing: true, rate: 1, muted: false,
      says: [{ sayId: "a", speechText: "第一句" }, { sayId: "b", speechText: "第二句" }],
      pauses: [{ beforeSayId: "b", durationMs: 800 }],
    });
    await sleep(70);
    context.currentTime = 0.14;
    await sleep(60);
    assert.equal(latest?.positionMs, 100);
    assert.equal(latest?.durationMs, undefined);
    context.currentTime = 0.54;
    await sleep(60);
    assert.equal(latest?.positionMs, 100);
    assert.ok(latest && Math.abs(latest.waitElapsedMs - 400) < 1);
    context.currentTime = 1.0;
    await sleep(60);
    context.currentTime = 1.1;
    await sleep(60);
    assert.ok(latest && latest.positionMs > 100);
    assert.equal(latest?.waitElapsedMs, 800);
    output.command({ type: "stop", id: 1 });
    assert.equal(sourceSignal?.aborted, true);
  } finally {
    output.dispose();
    closeStream();
    if (original) Object.defineProperty(globalThis, "AudioContext", original);
    else Reflect.deleteProperty(globalThis, "AudioContext");
  }
});
