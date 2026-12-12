/**
 */

import { useEffect, useRef } from "react";
import {
  mountTutorPlayer,
  type NshCreatePlayerFn,
  type TutorPlayerInstance,
  type TutorPlayerMountOptions,
} from "@tutorlang/core";

export interface ReactTutorPlayerProps extends TutorPlayerMountOptions {
  readonly createPlayer: NshCreatePlayerFn;
  readonly className?: string;
}

export function TutorPlayer({ createPlayer, className, ...options }: ReactTutorPlayerProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const instanceRef = useRef<TutorPlayerInstance | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const instance = mountTutorPlayer(el, createPlayer, options);
    instanceRef.current = instance;
    return () => {
      instance.destroy();
      instanceRef.current = null;
    };
  }, [createPlayer]);

  useEffect(() => {
    instanceRef.current?.update(options);
  }, [
    options.source,
    options.lessonId,
    options.title,
    options.theme,
    options.initialMuted,
    options.compact,
    options.onExcerpt,
    options.ttsClient,
    options.narrationLocale,
    options.narrationVoiceId,
  ]);

  return <div ref={containerRef} className={className} style={{ width: "100%", height: "100%" }} />;
}
