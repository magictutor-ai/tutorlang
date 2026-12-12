import type { createNarrationOutput, NarrationSnapshot } from "../../../bindings/web/core/src/narration-output.js";
import type { NarrationCommand, TTSClient, TTSEvent } from "../../../bindings/web/core/src/tts.js";

interface PagePlayer {
  hostEvent(name: string, snapshot: NarrationSnapshot): void;
}

type WireEvent = Exclude<TTSEvent, { type: "audio" }>
  | { type: "audio"; startFrame: number; pcmBase64: string }
  | { type: "error"; message: string };

// 讲义的默认语言与原生画板文字渲染设置。两端由各自的平台绘制字形。
export function studioWebHost(player: PagePlayer, createOutput: typeof createNarrationOutput) {
  document.documentElement.lang = "zh-CN";

  const style = document.createElement("style");
  style.textContent = `
    [data-testid="tutor-board-background"] canvas {
      text-rendering: optimizeLegibility;
      -webkit-font-smoothing: auto;
    }
    [data-testid="tutor-board-foreground"] canvas {
      text-rendering: optimizeLegibility;
      -webkit-font-smoothing: antialiased;
    }
  `;
  document.head.append(style);

  const query = new URLSearchParams(location.search);
  const fishPort = Number(query.get("ttsPort") ?? 18765);
  const fishEnabled = query.get("tts") === "fish" && Number.isInteger(fishPort)
    && fishPort >= 1 && fishPort <= 65535;
  const endpoint = `http://127.0.0.1:${fishPort}/tts`;
  const output = fishEnabled && globalThis.AudioContext
    ? createOutput(localFishClient(endpoint), frame => player.hostEvent("tutorlang.ttsFrame", frame))
    : undefined;
  if (fishEnabled) {
    const unlock = () => { void output?.unlock().catch(() => {}); };
    window.addEventListener("pointerdown", unlock, { capture: true });
    window.addEventListener("keydown", unlock, { capture: true });
    window.addEventListener("pagehide", event => {
      if (!event.persisted) output?.dispose();
    });
  }

  return {
    call(method: string, message: NarrationCommand | { type: "available" }) {
      if (method !== "tutorlang.tts") throw new Error(`TutorLang 未注册宿主方法：${method}`);
      if (message.type === "available") {
        return Boolean(output);
      }
      output?.command(message);
      return null;
    },
  };
}

/** Studio 的浏览器端 TTSClient。Fish 密钥及供应商协议由本机进程持有。 */
function localFishClient(endpoint: string): TTSClient {
  return {
    aligned: true,
    async *synthesize(request, signal) {
      const response = await fetch(endpoint, {
        method: "POST", signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...request, locale: request.locale ?? "zh-CN" }),
      });
      if (!response.ok || !response.body) throw new Error(`本机 Fish 接口失败（HTTP ${response.status}）`);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let pending = "";
      try {
        while (true) {
          const { value, done } = await reader.read();
          pending += decoder.decode(value, { stream: !done });
          let newline;
          while ((newline = pending.indexOf("\n")) !== -1) {
            const line = pending.slice(0, newline);
            pending = pending.slice(newline + 1);
            if (!line.trim()) continue;
            const event = JSON.parse(line) as WireEvent;
            if (event.type === "error") throw new Error(event.message);
            if (event.type === "audio") {
              const bytes = Uint8Array.from(atob(event.pcmBase64), character => character.charCodeAt(0));
              if (bytes.length % 2 !== 0) throw new Error("旁白 PCM 样本不完整");
              const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
              const samples = new Int16Array(bytes.length / 2);
              for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(i * 2, true);
              yield { type: "audio", startFrame: event.startFrame, samples };
            } else {
              yield event;
            }
          }
          if (done) return;
        }
      } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
      }
    },
  };
}
