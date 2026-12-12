/**
 */

import { mount, View } from "nsh";
import { TUTOR_LESSON_REGISTRY } from "./apps/studio/lessons";
import { TutorStudio } from "./apps/studio/TutorStudio";

function resolveSearchParam(name: string): string | undefined {
  const search =
    typeof globalThis !== "undefined" && "location" in globalThis
      ? (globalThis as { location?: { search?: string } }).location?.search
      : undefined;
  if (!search) return undefined;
  const val = new URLSearchParams(search).get(name)?.trim();
  return val || undefined;
}

function resolveInitialLessonHint(): string | undefined {
  const lessonParam = resolveSearchParam("lesson");
  if (lessonParam) return lessonParam;
  const fromEnv =
    typeof process !== "undefined" ? process.env?.TUTORLANG_INITIAL_LESSON?.trim() : undefined;
  return fromEnv || undefined;
}

function App() {
  const initialLessonHint = resolveInitialLessonHint();
  const focusPreview = resolveSearchParam("mode") === "player";

  return (
    <View
      style={{
        flex: 1,
        backgroundColor: "#f3f4f6",
        paddingBottom: "env(safe-area-inset-bottom)",
        paddingLeft: "env(safe-area-inset-left)",
        paddingRight: "env(safe-area-inset-right)",
      }}
    >
      <TutorStudio
        fallbackLessons={TUTOR_LESSON_REGISTRY}
        initialLessonHint={initialLessonHint}
        initialFocusPreview={focusPreview}
      />
    </View>
  );
}

mount(App);
