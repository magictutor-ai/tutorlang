/**
 */

import { defineComponent, h, onBeforeUnmount, onMounted, ref, watch, type PropType } from "vue";
import {
  mountTutorPlayer,
  type NshCreatePlayerFn,
  type TutorPlayerInstance,
  type TTSClient,
} from "@tutorlang/core";

export const TutorPlayer = defineComponent({
  name: "TutorPlayer",
  props: {
    createPlayer: { type: Function as PropType<NshCreatePlayerFn>, required: true },
    source: { type: String, required: true },
    lessonId: { type: String, default: "" },
    title: { type: String, default: "" },
    theme: { type: String as PropType<"light" | "dark">, default: "light" },
    initialMuted: { type: Boolean, default: false },
    compact: { type: Boolean, default: false },
    ttsClient: { type: Object as PropType<TTSClient> },
    narrationLocale: { type: String },
    narrationVoiceId: { type: String },
  },
  emits: ["excerpt"],
  setup(props, { emit }) {
    const containerRef = ref<HTMLElement | null>(null);
    let instance: TutorPlayerInstance | null = null;

    onMounted(() => {
      if (!containerRef.value) return;
      instance = mountTutorPlayer(containerRef.value, props.createPlayer, {
        source: props.source,
        lessonId: props.lessonId,
        title: props.title,
        theme: props.theme,
        initialMuted: props.initialMuted,
        compact: props.compact,
        ttsClient: props.ttsClient,
        narrationLocale: props.narrationLocale,
        narrationVoiceId: props.narrationVoiceId,
        onExcerpt: (ev) => emit("excerpt", ev),
      });
    });

    watch(
      () => [props.source, props.lessonId, props.title, props.theme, props.initialMuted, props.compact,
        props.ttsClient, props.narrationLocale, props.narrationVoiceId],
      () => {
        instance?.update({
          source: props.source,
          lessonId: props.lessonId,
          title: props.title,
          theme: props.theme,
          initialMuted: props.initialMuted,
          compact: props.compact,
          ttsClient: props.ttsClient,
          narrationLocale: props.narrationLocale,
          narrationVoiceId: props.narrationVoiceId,
        });
      },
    );

    onBeforeUnmount(() => {
      instance?.destroy();
      instance = null;
    });

    return () => h("div", { ref: containerRef, style: { width: "100%", height: "100%" } });
  },
});
