/**
 */

export type StudioThemeMode = "light" | "dark";

export interface StudioThemePalette {
  readonly mode: StudioThemeMode;
  readonly windowBg: string;
  readonly titleBarBg: string;
  readonly titleBarBorder: string;
  readonly commandCenterBg: string;
  readonly commandCenterBorder: string;
  readonly sidebarBg: string;
  readonly sidebarHeaderBg: string;
  readonly tabBarBg: string;
  readonly tabActiveBg: string;
  readonly tabBorder: string;
  readonly editorBg: string;
  readonly editorActiveLineBg: string;
  readonly editorGutterBg: string;
  readonly editorGutterFg: string;
  readonly editorText: string;
  readonly editorSelectionBg: string;
  readonly editorCaret: string;
  readonly panelBg: string;
  readonly splitterColor: string;
  readonly border: string;
  readonly text: string;
  readonly textMuted: string;
  readonly textFaint: string;
  readonly accent: string;
  readonly accentBg: string;
  readonly accentText: string;
  readonly hoverBg: string;
  readonly selectionBg: string;
  readonly dirtyDot: string;
  readonly errorFg: string;
  readonly errorBg: string;
  readonly errorBorder: string;
  readonly statusBarBg: string;
  readonly statusBarFg: string;
  readonly statusBarHoverBg: string;
  readonly statusBarDirtyBg: string;
  readonly dialogBg: string;
}

export const STUDIO_THEMES: Record<StudioThemeMode, StudioThemePalette> = {
  light: {
    mode: "light",
    windowBg: "#f3f4f6",
    titleBarBg: "#f8f9fb",
    titleBarBorder: "#e2e6ed",
    commandCenterBg: "#ffffff",
    commandCenterBorder: "#d6dce6",
    sidebarBg: "#f8f9fb",
    sidebarHeaderBg: "#f3f5f8",
    tabBarBg: "#f3f5f8",
    tabActiveBg: "#ffffff",
    tabBorder: "#e2e6ed",
    editorBg: "#ffffff",
    editorActiveLineBg: "#f1f5f9",
    editorGutterBg: "#ffffff",
    editorGutterFg: "#94a3b8",
    editorText: "#0f172a",
    editorSelectionBg: "rgba(2, 132, 199, 0.16)",
    editorCaret: "#0284c7",
    panelBg: "#ffffff",
    splitterColor: "#e2e6ed",
    border: "#e2e6ed",
    text: "#0f172a",
    textMuted: "#475569",
    textFaint: "#94a3b8",
    accent: "#0284c7",
    accentBg: "rgba(2, 132, 199, 0.11)",
    accentText: "#0369a1",
    hoverBg: "rgba(15, 23, 42, 0.05)",
    selectionBg: "rgba(2, 132, 199, 0.12)",
    dirtyDot: "#0284c7",
    errorFg: "#b91c1c",
    errorBg: "#fef2f2",
    errorBorder: "#fecaca",
    statusBarBg: "#0284c7",
    statusBarFg: "#ffffff",
    statusBarHoverBg: "rgba(255, 255, 255, 0.16)",
    statusBarDirtyBg: "#0369a1",
    dialogBg: "#ffffff",
  },
  dark: {
    mode: "dark",
    windowBg: "#18181b",
    titleBarBg: "#18181b",
    titleBarBorder: "#27272a",
    commandCenterBg: "#232329",
    commandCenterBorder: "#32323a",
    sidebarBg: "#18181b",
    sidebarHeaderBg: "#1d1d22",
    tabBarBg: "#18181b",
    tabActiveBg: "#1e1e24",
    tabBorder: "#27272a",
    editorBg: "#1e1e24",
    editorActiveLineBg: "#26262e",
    editorGutterBg: "#1e1e24",
    editorGutterFg: "#52525b",
    editorText: "#e4e4e7",
    editorSelectionBg: "rgba(56, 189, 248, 0.22)",
    editorCaret: "#38bdf8",
    panelBg: "#1e1e24",
    splitterColor: "#27272a",
    border: "#27272a",
    text: "#f4f4f5",
    textMuted: "#a1a1aa",
    textFaint: "#71717a",
    accent: "#38bdf8",
    accentBg: "rgba(56, 189, 248, 0.15)",
    accentText: "#7dd3fc",
    hoverBg: "rgba(255, 255, 255, 0.06)",
    selectionBg: "rgba(56, 189, 248, 0.16)",
    dirtyDot: "#38bdf8",
    errorFg: "#fca5a5",
    errorBg: "#3f1d1d",
    errorBorder: "#7f1d1d",
    statusBarBg: "#18181b",
    statusBarFg: "#d4d4d8",
    statusBarHoverBg: "rgba(255, 255, 255, 0.08)",
    statusBarDirtyBg: "#0284c7",
    dialogBg: "#1f1f26",
  },
};
