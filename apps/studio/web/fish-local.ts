import { createServer } from "node:http";
import { once } from "node:events";
import { Buffer } from "node:buffer";
import process from "node:process";
import { createFishTTSClient } from "./fish-tts.ts";
import type { TTSRequest } from "../../../bindings/web/core/src/tts.ts";

const apiKey = process.env.FISH_AUDIO_API_KEY;
if (!apiKey) throw new Error("请先在本机设置 FISH_AUDIO_API_KEY");
const client = createFishTTSClient({
  apiKey,
  model: process.env.FISH_AUDIO_MODEL || "s2-pro",
  referenceId: process.env.FISH_TEACHER_ZH_REFERENCE_ID || undefined,
});
const port = Number(process.env.TUTORLANG_FISH_PORT ?? 18765);
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("TUTORLANG_FISH_PORT 必须是有效端口");
const expectedHost = new URL(`http://127.0.0.1:${port}`).host;
const localOrigin = /^http:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/u;

createServer(async (request, response) => {
  const origin = request.headers.origin;
  if (request.headers.host !== expectedHost || request.url !== "/tts" || (origin && !localOrigin.test(origin))) {
    response.writeHead(403).end();
    return;
  }
  if (origin) response.setHeader("Access-Control-Allow-Origin", origin);
  response.setHeader("Vary", "Origin");
  if (request.method === "OPTIONS") {
    response.writeHead(204, {
      "Access-Control-Allow-Methods": "POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
    }).end();
    return;
  }
  if (request.method !== "POST" || !request.headers["content-type"]?.startsWith("application/json")) {
    response.writeHead(405).end();
    return;
  }
  const abort = new AbortController();
  response.once("close", () => abort.abort());
  try {
    const chunks: Buffer[] = [];
    let bytes = 0;
    for await (const chunk of request) {
      bytes += chunk.length;
      if (bytes > 160_000) throw new Error("旁白请求过长");
      chunks.push(chunk);
    }
    const input = JSON.parse(Buffer.concat(chunks).toString("utf8")) as TTSRequest;
    if (!Array.isArray(input.says) || !input.says.length || !input.says.every(say =>
      typeof say.sayId === "string" && typeof say.speechText === "string" && say.speechText.trim())
      || new Set(input.says.map(say => say.sayId)).size !== input.says.length) {
      throw new Error("旁白请求需要按顺序提供唯一的 sayId 和朗读文本");
    }
    response.writeHead(200, {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store",
    });
    response.flushHeaders();
    for await (const event of client.synthesize(input, abort.signal)) {
      const data = event.type === "audio"
        ? { type: "audio", startFrame: event.startFrame, pcmBase64: encodePCM(event.samples) }
        : event;
      if (!response.write(`${JSON.stringify(data)}\n`)) await once(response, "drain", { signal: abort.signal });
    }
    response.end();
  } catch (error) {
    if (abort.signal.aborted) return;
    const message = error instanceof Error ? error.message : "旁白请求失败";
    if (!response.headersSent) response.writeHead(400);
    response.end(`${JSON.stringify({ type: "error", message })}\n`);
  }
}).listen(port, "127.0.0.1", () => {
  console.log(`Studio Fish 旁白正在监听 http://127.0.0.1:${port}/tts`);
});

function encodePCM(samples: Int16Array) {
  const bytes = Buffer.alloc(samples.length * 2);
  for (let i = 0; i < samples.length; i++) bytes.writeInt16LE(samples[i], i * 2);
  return bytes.toString("base64");
}
