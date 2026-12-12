/**
 */

import { createNarrationOutput, type NarrationSnapshot } from "./narration-output";
import type { NarrationCommand, TTSClient } from "./tts";

export type { TTSClient, TTSRequest, TTSSay, TTSAlignment, TTSEvent } from "./tts";

export interface TutorPlayerMountOptions {
  readonly source: string;
  readonly lessonId?: string;
  readonly title?: string;
  readonly theme?: "light" | "dark";
  readonly initialMuted?: boolean;
  readonly compact?: boolean;
  readonly ttsClient?: TTSClient;
  readonly narrationLocale?: string;
  readonly narrationVoiceId?: string;
  readonly onExcerpt?: (event: {
    readonly cardId: string;
    readonly beatId: string;
    readonly beatStartMs: number;
    readonly badgeLabel: string;
    readonly text: string;
  }) => void;
}

export interface TutorPlayerInstance {
  update(patch: Partial<TutorPlayerMountOptions>): void;
  focusCard(cardId: string): void;
  destroy(): void;
}

export type NshCreatePlayerFn = (
  container: HTMLElement,
  props: Record<string, unknown>,
) => {
  update?(props: Record<string, unknown>): void;
  destroy?(): void;
};

/**
 * 将 Rust 编译产物 (`tutorlang-reader`) 经由 NSH Web 运行时 `createPlayer` 挂载到宿主 DOM 容器。
 */
export function mountTutorPlayer(
  container: HTMLElement,
  createPlayer: NshCreatePlayerFn,
  options: TutorPlayerMountOptions,
): TutorPlayerInstance {
  let { ttsClient, narrationLocale, narrationVoiceId } = options;
  let currentProps: Record<string, unknown> = {
    source: options.source,
    lessonId: options.lessonId ?? "",
    title: options.title ?? "",
    theme: options.theme ?? "light",
    initialMuted: options.initialMuted ?? false,
    compact: options.compact ?? false,
    onExcerpt: options.onExcerpt,
    narrationEnabled: Boolean(ttsClient),
    narrationAligned: Boolean(ttsClient?.aligned),
  };
  let output: ReturnType<typeof createNarrationOutput> | undefined;
  let lastSnapshot: NarrationSnapshot | undefined;
  let activeId: number | undefined;
  const publish = (snapshot: NarrationSnapshot) => {
    lastSnapshot = snapshot;
    currentProps.narrationSnapshot = JSON.stringify(snapshot);
    host.update?.(currentProps);
  };
  if (ttsClient) output = createNarrationOutput(ttsClient, publish);
  const unlock = () => { void output?.unlock().catch(() => {}); };
  container.addEventListener("pointerdown", unlock, { capture: true });
  container.addEventListener("keydown", unlock, { capture: true });
  currentProps.onNarration = ({ value }: { value: { json: string } }) => {
    const command = JSON.parse(value.json) as NarrationCommand;
    if (command.type === "start") {
      activeId = command.id;
      output?.command({ ...command, locale: narrationLocale, voiceId: narrationVoiceId });
    } else {
      output?.command(command);
      if (command.type === "stop" && activeId === command.id) activeId = undefined;
    }
  };
  let nonce = 0;
  const host = createPlayer(container, currentProps);

  return {
    update(patch) {
      const { ttsClient: nextClient, narrationLocale: nextLocale, narrationVoiceId: nextVoice, ...publicProps } = patch;
      if ("ttsClient" in patch && nextClient !== ttsClient) {
        output?.dispose();
        output = nextClient && createNarrationOutput(nextClient, publish);
        ttsClient = nextClient;
        if (activeId !== undefined) {
          publish({ id: activeId, positionMs: lastSnapshot?.positionMs ?? 0,
            waitElapsedMs: lastSnapshot?.waitElapsedMs ?? 0, alignment: [], finished: false, failed: true });
          activeId = undefined;
        }
      }
      if ("narrationLocale" in patch) narrationLocale = nextLocale;
      if ("narrationVoiceId" in patch) narrationVoiceId = nextVoice;
      currentProps = { ...currentProps, ...publicProps, narrationEnabled: Boolean(ttsClient), narrationAligned: Boolean(ttsClient?.aligned) };
      host.update?.(currentProps);
    },
    focusCard(cardId) {
      nonce += 1;
      currentProps = { ...currentProps, focusCard: cardId, focusNonce: nonce };
      host.update?.(currentProps);
    },
    destroy() {
      container.removeEventListener("pointerdown", unlock, true);
      container.removeEventListener("keydown", unlock, true);
      output?.dispose();
      host.destroy?.();
    },
  };
}
