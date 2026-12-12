import { cleanup, host, signal } from "nsh";
import type { NarrationCommand } from "../../bindings/web/core/src/tts";

/** Studio 将 Rust 播控事件交给页面宿主，音频字节留在浏览器。 */
export function studioNarration() {
  const enabled = signal(false);
  const snapshot = signal("");
  let activeId: number | undefined;
  if (!host.available()) return { enabled, snapshot, dispatch: (_json: string) => {} };

  let disposed = false;
  const off = host.on("tutorlang.ttsFrame", frame => {
    const status = frame as { id?: number; error?: string } | null;
    if (activeId === undefined || status?.id !== activeId) return;
    if (status?.error) console.warn("Studio 流式旁白失败", status.error);
    snapshot.set(JSON.stringify(frame));
  });
  void host.call("tutorlang.tts", { type: "available" }).then(value => {
    if (!disposed) enabled.set(value === true);
  }).catch(error => console.warn("Studio 无法加载流式旁白", error));

  function dispatch(json: string) {
    const command = JSON.parse(json) as NarrationCommand;
    if (command.type === "start") activeId = command.id;
    if (command.type === "stop" && command.id === activeId) activeId = undefined;
    host.post("tutorlang.tts", command);
  }
  cleanup(() => {
    disposed = true;
    if (activeId !== undefined) host.post("tutorlang.tts", { type: "stop", id: activeId });
    off();
  });
  return { enabled, snapshot, dispatch };
}
