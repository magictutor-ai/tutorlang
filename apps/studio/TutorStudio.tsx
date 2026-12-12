/**
 */

import {
  batch,
  cleanup,
  colorScheme,
  effect,
  keymap,
  platform,
  Scroll,
  setColorScheme,
  signal,
  Text,
  untracked,
  View,
  windowSize,
} from "nsh";
import {
  AlertDialog,
  Button,
  DockArea,
  type DockAreaLayout,
  type DockAreaRef,
  type DockPanelOptions,
  Editor,
  type EditorDecoration,
  type EditorDiagnostic,
  type EditorRef,
  ResizablePanel,
  ResizablePanelGroup,
  Tree,
  type TreeEntry,
  type TreeItem,
  type TreeRef,
} from "nsh/base";
import {
  currentWindow,
  isAvailable as hasDesktop,
  Menu,
  type MenuItem as DesktopMenuItem,
  titleBar,
} from "nsh/desktop";
import {
  TutorFiles,
  TutorLangSessionHandle,
  TutorPlayer,
  type TutorPlayerProps,
} from "tutorlang/player";
import { EntryNameDialog, type PaletteActionEntry, QuickOpenDialog } from "./dialogs";
import { computeTutorDecorations } from "./highlight";
import { StudioIcon, type StudioIconName } from "./icons";
import type { TutorLessonEntry } from "./lessons";
import { studioNarration } from "./narration";
import { STUDIO_THEMES, type StudioThemeMode, type StudioThemePalette } from "./theme";

export interface ScriptDiagnostic {
  readonly line: number;
  readonly column: number;
  readonly message: string;
}

export interface OutlineNodeItem {
  readonly id: string;
  readonly title: string;
  readonly depth: number;
  readonly kind: "topic" | "card" | "section" | "board";
  readonly line: number;
}

interface WorkspaceFileMeta {
  readonly path: string;
  readonly name: string;
  readonly relativePath: string;
  readonly title: string;
}

interface RawWorkspaceNode {
  readonly id: string;
  readonly label: string;
  readonly relativePath: string;
  readonly title?: string;
  readonly folder: boolean;
  readonly children?: readonly RawWorkspaceNode[];
}

interface ScanWorkspacePayload {
  readonly root: string;
  readonly name: string;
  readonly tree: readonly RawWorkspaceNode[];
  readonly files: readonly WorkspaceFileMeta[];
}

export interface TutorStudioProps {
  readonly fallbackLessons: readonly TutorLessonEntry[];
  readonly initialLessonHint?: string;
  readonly initialFocusPreview?: boolean;
}

type DockNode = DockAreaLayout["center"];
type GroupKind = "explorer" | "editor" | "preview" | "problems";

const FILE_PREFIX = "file:";
const WELCOME_PANEL = "welcome";
const EXPLORER_PANEL = "explorer";
const PREVIEW_PANEL = "preview";
const PROBLEMS_PANEL = "problems";

const NEW_TUTOR_TEMPLATE = `h1("新课程", subtitle="在这里写下导学核心问题")
say("在这里写下你的开场讲解。")

s1 = h2("1. 概念引入")
sc1 = scene()
v1 = sc1.view("1. 探究画板", bounds=[-6, 6, -4, 4], axes=True, grid=True)
O = v1.point(0, 0, label="O")
say("在画板上演示关键几何关系。")
`;

const mac = platform.os === "macos";

function isFilePanel(panelId: string): boolean {
  return panelId.startsWith(FILE_PREFIX);
}

function panelToPath(panelId: string): string | null {
  return isFilePanel(panelId) ? panelId.slice(FILE_PREFIX.length) : null;
}

function pathToPanel(path: string): string {
  return `${FILE_PREFIX}${path}`;
}

function validateTutorSource(source: string): {
  readonly diagnostics: readonly ScriptDiagnostic[];
  readonly outline: readonly OutlineNodeItem[];
} {
  try {
    const raw = TutorLangSessionHandle.analyze(source);
    const parsed = JSON.parse(raw) as {
      diagnostics?: readonly ScriptDiagnostic[];
      outline?: readonly OutlineNodeItem[];
    };
    return {
      diagnostics: parsed.diagnostics ?? [],
      outline: parsed.outline ?? [],
    };
  } catch (err) {
    return {
      diagnostics: [
        {
          line: 1,
          column: 1,
          message: err instanceof Error ? err.message : String(err),
        },
      ],
      outline: [],
    };
  }
}

function toEditorDiagnostics(items: readonly ScriptDiagnostic[]): EditorDiagnostic[] {
  return items.map((d) => {
    const line = Math.max(0, d.line - 1);
    const col = Math.max(0, d.column - 1);
    return {
      range: {
        start: { line, column: col },
        end: { line, column: col + 12 },
      },
      severity: "error",
      message: d.message,
      source: "TutorLang",
    };
  });
}

function convertWorkspaceTree(
  nodes: readonly RawWorkspaceNode[],
  dirOut: Record<string, { readonly path: string; readonly name: string; readonly relativePath: string }>,
  defaultExpanded: string[],
): TreeItem[] {
  return nodes.map((node) => {
    if (node.folder) {
      dirOut[node.id] = { path: node.id, name: node.label, relativePath: node.relativePath };
      defaultExpanded.push(node.id);
    }
    return {
      id: node.id,
      label: node.label,
      children: node.folder
        ? convertWorkspaceTree(node.children ?? [], dirOut, defaultExpanded)
        : undefined,
    };
  });
}

function buildOutlineTree(
  nodes: readonly OutlineNodeItem[],
): {
  readonly items: TreeItem[];
  readonly byId: Record<string, OutlineNodeItem>;
  readonly defaultExpanded: string[];
} {
  const roots: TreeItem[] = [];
  const stack: { readonly depth: number; readonly item: TreeItem }[] = [];
  const byId: Record<string, OutlineNodeItem> = {};
  const defaultExpanded: string[] = [];

  for (const node of nodes) {
    byId[node.id] = node;
    const item: TreeItem = { id: node.id, label: node.title };
    while (stack.length > 0 && stack[stack.length - 1].depth >= node.depth) {
      stack.pop();
    }
    if (stack.length === 0) {
      roots.push(item);
    } else {
      const parent = stack[stack.length - 1].item;
      if (!parent.children) {
        parent.children = [];
      }
      parent.children.push(item);
      if (!defaultExpanded.includes(parent.id)) {
        defaultExpanded.push(parent.id);
      }
    }
    stack.push({ depth: node.depth, item });
  }

  return { items: roots, byId, defaultExpanded };
}

function parentDirOf(path: string): string {
  const sep = path.lastIndexOf("/");
  if (sep > 0) return path.slice(0, sep);
  const bsep = path.lastIndexOf("\\");
  if (bsep > 0) return path.slice(0, bsep);
  return path;
}

function findNonPreviewTabGroup(node: DockNode): boolean {
  if (node.type === "tabs") {
    return node.panels.some((p) => p !== PREVIEW_PANEL);
  }
  return node.children.some((c) => findNonPreviewTabGroup(c));
}

function insertPanelInEditorGroup(node: DockNode, targetPanel: string): DockNode {
  if (node.type === "tabs") {
    if (node.panels.some((p) => p === PREVIEW_PANEL) && !node.panels.some((p) => isFilePanel(p) || p === WELCOME_PANEL)) {
      return node;
    }
    const existingIdx = node.panels.indexOf(targetPanel);
    if (existingIdx >= 0) {
      return { ...node, activeIndex: existingIdx };
    }
    const nextPanels = node.panels.filter((p) => p !== WELCOME_PANEL);
    nextPanels.push(targetPanel);
    return { ...node, panels: nextPanels, activeIndex: nextPanels.length - 1 };
  }
  return {
    ...node,
    children: node.children.map((child) => insertPanelInEditorGroup(child, targetPanel)),
  };
}

function removePanelFromNode(node: DockNode, targetPanel: string): DockNode {
  if (node.type === "tabs") {
    if (!node.panels.includes(targetPanel)) return node;
    const filtered = node.panels.filter((p) => p !== targetPanel);
    if (filtered.length === 0) {
      return { type: "tabs", panels: [WELCOME_PANEL], activeIndex: 0 };
    }
    const oldIdx = node.panels.indexOf(targetPanel);
    const nextIdx = Math.min(oldIdx, filtered.length - 1);
    return { ...node, panels: filtered, activeIndex: Math.max(0, nextIdx) };
  }
  return {
    ...node,
    children: node.children.map((child) => removePanelFromNode(child, targetPanel)),
  };
}

function collectOpenFilePaths(node: DockNode, out: string[] = []): string[] {
  if (node.type === "tabs") {
    for (const p of node.panels) {
      const path = panelToPath(p);
      if (path) out.push(path);
    }
    return out;
  }
  for (const child of node.children) {
    collectOpenFilePaths(child, out);
  }
  return out;
}

function findInitialFilePath(
  files: readonly WorkspaceFileMeta[],
  hint?: string,
): string | null {
  if (files.length === 0) return null;
  if (hint) {
    const clean = hint.trim().toLowerCase();
    const matched = files.find(
      (f) =>
        f.path.toLowerCase() === clean ||
        f.relativePath.toLowerCase() === clean ||
        f.name.toLowerCase() === clean ||
        f.name.replace(/\.tutor$/i, "").toLowerCase() === clean ||
        f.title.includes(hint),
    );
    if (matched) return matched.path;
  }
  const thales = files.find((f) => f.name.toLowerCase() === "thales.tutor");
  return thales?.path ?? files[0].path;
}

function StudioPreview(props: TutorPlayerProps) {
  const narration = studioNarration();
  return (
    <TutorPlayer
      {...props}
      narrationEnabled={narration.enabled()}
      narrationAligned={narration.enabled()}
      narrationSnapshot={narration.snapshot()}
      onNarration={event => narration.dispatch(event.value.json)}
    />
  );
}

export function TutorStudio(props: TutorStudioProps) {
  const themeModeSig = signal<StudioThemeMode>(untracked(colorScheme));
  const palette = (): StudioThemePalette => STUDIO_THEMES[themeModeSig()];
  effect(() => {
    setColorScheme(themeModeSig());
  });

  // 1. 初始化本地工作区（读取真实 .tutor 目录树）
  const initialRoot = TutorFiles.defaultWorkspaceRoot();
  const workspaceRootSig = signal<string>(initialRoot);
  const workspaceNameSig = signal<string>("lessons");
  const treeItemsSig = signal<TreeItem[]>([]);
  const fileMetaSig = signal<Record<string, WorkspaceFileMeta>>({});
  const dirMetaSig = signal<Record<string, { readonly path: string; readonly name: string; readonly relativePath: string }>>({});
  const explorerExpandedSig = signal<string[]>([]);

  const savedTextSig = signal<Record<string, string>>({});
  const draftTextSig = signal<Record<string, string>>({});
  const compiledTextSig = signal<Record<string, string>>({});
  const diagnosticsMapSig = signal<Record<string, readonly ScriptDiagnostic[]>>({});
  const decorationsMapSig = signal<Record<string, EditorDecoration[]>>({});
  const outlineMapSig = signal<Record<string, readonly OutlineNodeItem[]>>({});
  const outlineExpandedSig = signal<string[]>([]);

  const loadWorkspaceIntoSignals = (root: string): WorkspaceFileMeta[] => {
    try {
      const raw = TutorFiles.scanWorkspace(root);
      const parsed = JSON.parse(raw) as ScanWorkspacePayload;
      const dirs: Record<string, { readonly path: string; readonly name: string; readonly relativePath: string }> = {};
      const expanded: string[] = [];
      const tree = convertWorkspaceTree(parsed.tree, dirs, expanded);
      const metas: Record<string, WorkspaceFileMeta> = { ...untracked(fileMetaSig) };
      for (const f of parsed.files) {
        metas[f.path] = f;
      }
      batch(() => {
        workspaceRootSig.set(parsed.root);
        workspaceNameSig.set(parsed.name);
        treeItemsSig.set(tree);
        dirMetaSig.set(dirs);
        fileMetaSig.set(metas);
        explorerExpandedSig.set(expanded);
      });
      return [...parsed.files];
    } catch {
      const fallbackMetas: Record<string, WorkspaceFileMeta> = {};
      const fallbackTree: TreeItem[] = props.fallbackLessons.map((entry) => {
        const memPath = `memory://${entry.id}.tutor`;
        fallbackMetas[memPath] = {
          path: memPath,
          name: `${entry.id}.tutor`,
          relativePath: `${entry.id}.tutor`,
          title: entry.title,
        };
        return { id: memPath, label: `${entry.id}.tutor` };
      });
      batch(() => {
        workspaceNameSig.set("lessons");
        treeItemsSig.set(fallbackTree);
        fileMetaSig.set(fallbackMetas);
      });
      return Object.values(fallbackMetas);
    }
  };

  const initialFiles = loadWorkspaceIntoSignals(initialRoot);
  const firstFile = findInitialFilePath(initialFiles, props.initialLessonHint);
  const firstText = (() => {
    if (!firstFile) return "";
    if (firstFile.startsWith("memory://")) {
      const id = firstFile.slice("memory://".length).replace(/\.tutor$/, "");
      return props.fallbackLessons.find((l) => l.id === id)?.source ?? "";
    }
    try {
      return TutorFiles.readTutorFile(firstFile);
    } catch {
      return "";
    }
  })();

  if (firstFile) {
    const initAnalysis = validateTutorSource(firstText);
    const { defaultExpanded } = buildOutlineTree(initAnalysis.outline);
    savedTextSig.set({ [firstFile]: firstText });
    draftTextSig.set({ [firstFile]: firstText });
    compiledTextSig.set({ [firstFile]: firstText });
    diagnosticsMapSig.set({ [firstFile]: initAnalysis.diagnostics });
    decorationsMapSig.set({ [firstFile]: computeTutorDecorations(firstText) });
    outlineMapSig.set({ [firstFile]: initAnalysis.outline });
    outlineExpandedSig.set(defaultExpanded);
  }

  const activeFilePathSig = signal<string | null>(firstFile);
  const selectedExplorerIdSig = signal<string | null>(firstFile);
  const cursorPosSig = signal<{ readonly line: number; readonly column: number }>({ line: 1, column: 1 });
  const statusNoticeSig = signal<string>("就绪");

  const wide = untracked(windowSize).width >= 600;
  const createInitialLayout = (firstPanel: string): DockAreaLayout => ({
    center: {
      type: "split",
      axis: "horizontal",
      sizes: [null, null],
      children: [
        { type: "tabs", panels: [firstPanel], activeIndex: 0 },
        { type: "tabs", panels: [PREVIEW_PANEL], activeIndex: 0 },
      ],
    },
    left: { layout: { type: "tabs", panels: [EXPLORER_PANEL], activeIndex: 0 }, size: 256, open: wide },
    bottom: { layout: { type: "tabs", panels: [PROBLEMS_PANEL], activeIndex: 0 }, size: 156, open: false },
  });

  const layoutSig = signal<DockAreaLayout>(
    createInitialLayout(firstFile ? pathToPanel(firstFile) : WELCOME_PANEL),
  );
  const dockShownSig = signal<Record<string, boolean>>({ left: wide, bottom: false });
  const zoomedSig = signal<string | null>(null);
  const focusCardSig = signal<string | undefined>(undefined);
  const focusNonceSig = signal<number>(0);

  const quickOpenSig = signal(false);
  const quickQuerySig = signal("");
  const nameDialogSig = signal<
    | { readonly kind: "new-file"; readonly parentDir: string; readonly value: string; readonly error: string | null }
    | { readonly kind: "new-folder"; readonly parentDir: string; readonly value: string; readonly error: string | null }
    | { readonly kind: "rename"; readonly targetPath: string; readonly value: string; readonly error: string | null }
    | null
  >(null);

  let areaRef: DockAreaRef | undefined;
  let explorerTreeRef: TreeRef | undefined;
  const editorRefs = new Map<string, EditorRef>();
  const debounceTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const panelGroups = new Map<string, number>();
  const groupKindsSig = signal<Record<number, GroupKind>>({});
  let disposed = false;

  cleanup(() => {
    disposed = true;
    for (const timer of debounceTimers.values()) {
      clearTimeout(timer);
    }
    debounceTimers.clear();
  });

  const activeMeta = (): WorkspaceFileMeta | null => {
    const path = activeFilePathSig();
    if (!path) return null;
    return fileMetaSig()[path] ?? {
      path,
      name: path.split("/").pop() ?? "untitled.tutor",
      relativePath: path.split("/").pop() ?? "untitled.tutor",
      title: path.split("/").pop() ?? "untitled.tutor",
    };
  };

  const isPathDirty = (path: string): boolean => {
    const draft = draftTextSig()[path];
    const saved = savedTextSig()[path];
    return draft !== undefined && saved !== undefined && draft !== saved;
  };

  const activeDiagnostics = (): readonly ScriptDiagnostic[] => {
    const path = activeFilePathSig();
    if (!path) return [];
    return diagnosticsMapSig()[path] ?? [];
  };

  const activeOutline = (): readonly OutlineNodeItem[] => {
    const path = activeFilePathSig();
    if (!path) return [];
    return outlineMapSig()[path] ?? [];
  };

  const outlineTreeData = () => buildOutlineTree(activeOutline());

  const activeCompiledSource = (): string => {
    const path = activeFilePathSig();
    if (!path) return "";
    return compiledTextSig()[path] ?? "";
  };

  const applyCompile = (path: string, source: string) => {
    const analysis = validateTutorSource(source);
    const decorations = computeTutorDecorations(source);
    const { defaultExpanded } = buildOutlineTree(analysis.outline);
    batch(() => {
      diagnosticsMapSig.update((prev) => ({ ...prev, [path]: analysis.diagnostics }));
      decorationsMapSig.update((prev) => ({ ...prev, [path]: decorations }));
      outlineMapSig.update((prev) => ({ ...prev, [path]: analysis.outline }));
      if (activeFilePathSig() === path) {
        outlineExpandedSig.set(defaultExpanded);
        focusCardSig.set(undefined);
      }
      compiledTextSig.update((prev) => ({ ...prev, [path]: source }));
    });
  };

  const ensureDiskContentLoaded = (path: string): string => {
    const existing = draftTextSig()[path];
    const saved = savedTextSig()[path];
    if (existing !== undefined) {
      // 若无未保存修改且为磁盘文件，重读磁盘以同步外部改动（如 AI/外部编辑器修改）
      if (path.startsWith("memory://") || existing !== saved) {
        return existing;
      }
      try {
        const disk = TutorFiles.readTutorFile(path);
        if (disk === existing) return existing;
        const analysis = validateTutorSource(disk);
        const decorations = computeTutorDecorations(disk);
        const { defaultExpanded } = buildOutlineTree(analysis.outline);
        batch(() => {
          savedTextSig.update((prev) => ({ ...prev, [path]: disk }));
          draftTextSig.update((prev) => ({ ...prev, [path]: disk }));
          compiledTextSig.update((prev) => ({ ...prev, [path]: disk }));
          diagnosticsMapSig.update((prev) => ({ ...prev, [path]: analysis.diagnostics }));
          decorationsMapSig.update((prev) => ({ ...prev, [path]: decorations }));
          outlineMapSig.update((prev) => ({ ...prev, [path]: analysis.outline }));
          outlineExpandedSig.set(defaultExpanded);
        });
        return disk;
      } catch {
        return existing;
      }
    }
    let text = "";
    if (path.startsWith("memory://")) {
      const id = path.slice("memory://".length).replace(/\.tutor$/, "");
      text = props.fallbackLessons.find((l) => l.id === id)?.source ?? "";
    } else {
      try {
        text = TutorFiles.readTutorFile(path);
      } catch (err) {
        statusNoticeSig.set(err instanceof Error ? err.message : String(err));
      }
    }
    const analysis = validateTutorSource(text);
    const decorations = computeTutorDecorations(text);
    const { defaultExpanded } = buildOutlineTree(analysis.outline);
    batch(() => {
      savedTextSig.update((prev) => ({ ...prev, [path]: text }));
      draftTextSig.update((prev) => ({ ...prev, [path]: text }));
      compiledTextSig.update((prev) => ({ ...prev, [path]: text }));
      diagnosticsMapSig.update((prev) => ({ ...prev, [path]: analysis.diagnostics }));
      decorationsMapSig.update((prev) => ({ ...prev, [path]: decorations }));
      outlineMapSig.update((prev) => ({ ...prev, [path]: analysis.outline }));
      outlineExpandedSig.set(defaultExpanded);
    });
    return text;
  };

  const openFileInEditor = (path: string, focusEditor = false) => {
    ensureDiskContentLoaded(path);
    const targetPanel = pathToPanel(path);
    const curLayout = untracked(layoutSig);
    let nextCenter: DockNode;
    if (findNonPreviewTabGroup(curLayout.center)) {
      nextCenter = insertPanelInEditorGroup(curLayout.center, targetPanel);
    } else {
      nextCenter = {
        type: "split",
        axis: "horizontal",
        sizes: [null, null],
        children: [
          { type: "tabs", panels: [targetPanel], activeIndex: 0 },
          curLayout.center,
        ],
      };
    }

    const analysis = validateTutorSource(untracked(draftTextSig)[path] ?? "");
    const { defaultExpanded } = buildOutlineTree(analysis.outline);
    batch(() => {
      activeFilePathSig.set(path);
      focusCardSig.set(undefined);
      outlineExpandedSig.set(defaultExpanded);
      layoutSig.set({ ...curLayout, center: nextCenter });
    });

    areaRef?.selectPanel(targetPanel);
    explorerTreeRef?.revealItem(path);
    if (focusEditor) {
      editorRefs.get(path)?.focus();
    }
    if (windowSize().width < 600 && dockShownSig().left) {
      areaRef?.toggleDock("left");
    }
  };

  const handleSourceChange = (path: string, nextValue: string) => {
    draftTextSig.update((prev) => ({ ...prev, [path]: nextValue }));
    const oldTimer = debounceTimers.get(path);
    if (oldTimer !== undefined) {
      clearTimeout(oldTimer);
    }
    const nextTimer = setTimeout(() => {
      debounceTimers.delete(path);
      if (!disposed) {
        applyCompile(path, nextValue);
      }
    }, 240);
    debounceTimers.set(path, nextTimer);
  };

  const handleRunNow = () => {
    const path = activeFilePathSig();
    if (!path) return;
    const oldTimer = debounceTimers.get(path);
    if (oldTimer !== undefined) {
      clearTimeout(oldTimer);
      debounceTimers.delete(path);
    }
    const src = draftTextSig()[path] ?? "";
    applyCompile(path, src);
    statusNoticeSig.set(`已运行 ${activeMeta()?.name ?? ""}`);
  };

  const handleSaveFile = async (targetPath?: string | null) => {
    const path = targetPath ?? activeFilePathSig();
    if (!path) return;
    const content = draftTextSig()[path] ?? "";
    if (path.startsWith("memory://")) {
      await handleSaveAsFile(path);
      return;
    }
    try {
      TutorFiles.writeTutorFile(path, content);
      savedTextSig.update((prev) => ({ ...prev, [path]: content }));
      applyCompile(path, content);
      loadWorkspaceIntoSignals(workspaceRootSig());
      statusNoticeSig.set(`已保存 ${fileMetaSig()[path]?.name ?? path}`);
    } catch (err) {
      statusNoticeSig.set(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveAsFile = async (targetPath?: string | null) => {
    const path = targetPath ?? activeFilePathSig();
    const content = path ? (draftTextSig()[path] ?? "") : NEW_TUTOR_TEMPLATE;
    const defaultName = path ? (fileMetaSig()[path]?.name ?? "lesson.tutor") : "lesson.tutor";
    const startDir = path && !path.startsWith("memory://") ? parentDirOf(path) : workspaceRootSig();
    try {
      const savedPath = await TutorFiles.saveTutorFileAs(defaultName, startDir, content);
      if (!savedPath) return;
      loadWorkspaceIntoSignals(workspaceRootSig());
      batch(() => {
        savedTextSig.update((prev) => ({ ...prev, [savedPath]: content }));
        draftTextSig.update((prev) => ({ ...prev, [savedPath]: content }));
        compiledTextSig.update((prev) => ({ ...prev, [savedPath]: content }));
      });
      openFileInEditor(savedPath, true);
      statusNoticeSig.set(`已另存为 ${savedPath.split("/").pop() ?? savedPath}`);
    } catch (err) {
      statusNoticeSig.set(err instanceof Error ? err.message : String(err));
    }
  };

  const handleOpenFolder = async () => {
    try {
      const picked = await TutorFiles.pickWorkspaceFolder(workspaceRootSig());
      if (!picked) return;
      const files = loadWorkspaceIntoSignals(picked);
      const target = findInitialFilePath(files);
      if (target) {
        openFileInEditor(target, false);
      } else {
        activeFilePathSig.set(null);
      }
      statusNoticeSig.set(`已切换工作区: ${picked.split("/").pop() ?? picked}`);
    } catch (err) {
      statusNoticeSig.set(err instanceof Error ? err.message : String(err));
    }
  };

  const handleOpenExternalFiles = async () => {
    try {
      const picked = await TutorFiles.pickTutorFiles(workspaceRootSig());
      if (picked.length === 0) return;
      const metas = { ...fileMetaSig() };
      for (const path of picked) {
        const name = path.split("/").pop() ?? path;
        metas[path] = metas[path] ?? {
          path,
          name,
          relativePath: name,
          title: name.replace(/\.tutor$/i, ""),
        };
      }
      fileMetaSig.set(metas);
      for (const path of picked) {
        openFileInEditor(path, path === picked[picked.length - 1]);
      }
    } catch (err) {
      statusNoticeSig.set(err instanceof Error ? err.message : String(err));
    }
  };

  const forceCloseTab = (path: string) => {
    const panelId = pathToPanel(path);
    const curLayout = untracked(layoutSig);
    const nextCenter = removePanelFromNode(curLayout.center, panelId);
    const remaining = collectOpenFilePaths(nextCenter);
    batch(() => {
      layoutSig.set({ ...curLayout, center: nextCenter });
      if (activeFilePathSig() === path) {
        activeFilePathSig.set(remaining[remaining.length - 1] ?? null);
      }
    });
    editorRefs.delete(path);
  };

  const requestCloseTab = async (path: string) => {
    if (!isPathDirty(path)) {
      forceCloseTab(path);
      return;
    }
    const name = fileMetaSig()[path]?.name ?? "当前文件";
    const answer = await AlertDialog.show({
      title: `保存对“${name}”的更改？`,
      description: "如果不保存，未写入磁盘的课程编辑将会丢失。",
      actions: [
        { id: "save", label: "保存并关闭", role: "default" },
        { id: "discard", label: "不保存", role: "destructive" },
        { id: "cancel", label: "取消", role: "cancel" },
      ],
    });
    if (answer.action === "save") {
      await handleSaveFile(path);
      forceCloseTab(path);
    } else if (answer.action === "discard") {
      const saved = savedTextSig()[path];
      if (saved !== undefined) {
        draftTextSig.update((prev) => ({ ...prev, [path]: saved }));
      }
      forceCloseTab(path);
    }
  };

  const resolveCreateParentDir = (explicitDir?: string): string => {
    if (explicitDir) return explicitDir;
    const sel = selectedExplorerIdSig();
    if (sel) {
      if (dirMetaSig()[sel]) return sel;
      if (fileMetaSig()[sel]) return parentDirOf(sel);
    }
    const active = activeFilePathSig();
    if (active && !active.startsWith("memory://")) return parentDirOf(active);
    return workspaceRootSig();
  };

  const openNewFileDialog = (parentDir?: string) => {
    nameDialogSig.set({ kind: "new-file", parentDir: resolveCreateParentDir(parentDir), value: "", error: null });
  };

  const openNewFolderDialog = (parentDir?: string) => {
    nameDialogSig.set({ kind: "new-folder", parentDir: resolveCreateParentDir(parentDir), value: "", error: null });
  };

  const openRenameDialog = (targetPath: string) => {
    const base = targetPath.split("/").pop() ?? "";
    nameDialogSig.set({ kind: "rename", targetPath, value: base, error: null });
  };

  const submitNameDialog = () => {
    const state = nameDialogSig();
    if (!state) return;
    if (state.kind === "new-file") {
      try {
        const created = TutorFiles.createTutorFile(state.parentDir, state.value, NEW_TUTOR_TEMPLATE);
        nameDialogSig.set(null);
        loadWorkspaceIntoSignals(workspaceRootSig());
        explorerExpandedSig.update((prev) =>
          prev.includes(state.parentDir) ? prev : [...prev, state.parentDir],
        );
        selectedExplorerIdSig.set(created);
        openFileInEditor(created, true);
        statusNoticeSig.set(`已创建 ${created.split("/").pop() ?? created}`);
      } catch (err) {
        nameDialogSig.set({ ...state, error: err instanceof Error ? err.message : String(err) });
      }
      return;
    }
    if (state.kind === "new-folder") {
      try {
        const createdDir = TutorFiles.createFolder(state.parentDir, state.value);
        nameDialogSig.set(null);
        loadWorkspaceIntoSignals(workspaceRootSig());
        explorerExpandedSig.update((prev) => {
          const next = new Set(prev);
          next.add(state.parentDir);
          next.add(createdDir);
          return [...next];
        });
        selectedExplorerIdSig.set(createdDir);
        explorerTreeRef?.revealItem(createdDir);
        statusNoticeSig.set(`已创建目录 ${createdDir.split("/").pop() ?? createdDir}`);
      } catch (err) {
        nameDialogSig.set({ ...state, error: err instanceof Error ? err.message : String(err) });
      }
      return;
    }
    try {
      const renamed = TutorFiles.renameEntry(state.targetPath, state.value);
      nameDialogSig.set(null);
      const wasOpen = collectOpenFilePaths(layoutSig().center).includes(state.targetPath);
      if (wasOpen) {
        const draft = draftTextSig()[state.targetPath];
        const saved = savedTextSig()[state.targetPath];
        forceCloseTab(state.targetPath);
        if (draft !== undefined && saved !== undefined) {
          savedTextSig.update((prev) => ({ ...prev, [renamed]: saved }));
          draftTextSig.update((prev) => ({ ...prev, [renamed]: draft }));
          compiledTextSig.update((prev) => ({ ...prev, [renamed]: draft }));
        }
      }
      loadWorkspaceIntoSignals(workspaceRootSig());
      if (wasOpen) {
        openFileInEditor(renamed, true);
      }
      statusNoticeSig.set(`已重命名为 ${renamed.split("/").pop() ?? renamed}`);
    } catch (err) {
      nameDialogSig.set({ ...state, error: err instanceof Error ? err.message : String(err) });
    }
  };

  const jumpEditorLine = (line: number, column = 0) => {
    const path = activeFilePathSig();
    if (!path) return;
    const pos = { line: Math.max(0, line), column: Math.max(0, column) };
    const ed = editorRefs.get(path);
    ed?.setSelections([{ anchor: pos, head: pos }]);
    ed?.focus();
    areaRef?.selectPanel(pathToPanel(path));
  };

  const togglePreviewZoom = () => {
    if (zoomedSig() === PREVIEW_PANEL) {
      areaRef?.toggleZoom(null);
      return;
    }
    const previewGroup = panelGroups.get(PREVIEW_PANEL) ?? null;
    if (previewGroup !== null) {
      areaRef?.toggleZoom(previewGroup);
    }
  };

  const openTreeContextMenu = (entry: TreeEntry, x: number, y: number) => {
    const dir = entry.folder ? entry.id : parentDirOf(entry.id);
    const items: (DesktopMenuItem | null)[] = [
      entry.folder
        ? null
        : { label: "打开文件", onSelect: () => openFileInEditor(entry.id, true) },
      { label: "在此目录新建 .tutor 文件…", onSelect: () => openNewFileDialog(dir) },
      { label: "在此目录新建子文件夹…", onSelect: () => openNewFolderDialog(dir) },
      { type: "separator" },
      { label: "重命名…", onSelect: () => openRenameDialog(entry.id) },
      { label: "在 Finder 中显示", onSelect: () => void TutorFiles.revealInFinder(entry.id) },
      { type: "separator" },
      {
        label: "移入废纸篓",
        onSelect: () => {
          void TutorFiles.moveFileToTrash(entry.id).then(() => {
            if (!entry.folder) forceCloseTab(entry.id);
            loadWorkspaceIntoSignals(workspaceRootSig());
          });
        },
      },
    ];
    void Menu.popup(items, { x, y });
  };

  const openCommandPalette = (initial = "") => {
    quickQuerySig.set(initial);
    quickOpenSig.set(true);
  };

  const paletteEntries = (): PaletteActionEntry[] => {
    const entries: PaletteActionEntry[] = [];
    const files = Object.values(fileMetaSig()).sort((a, b) =>
      a.relativePath.localeCompare(b.relativePath),
    );
    for (const file of files) {
      entries.push({
        item: {
          id: `open:${file.path}`,
          label: file.name,
          group: "课程文件 (.tutor)",
          keywords: [file.relativePath, file.title],
        },
        icon: "file-tutor",
        detail: `${file.relativePath} · ${file.title}`,
      });
    }
    for (const node of activeOutline()) {
      entries.push({
        item: {
          id: `outline:${node.id}`,
          label: node.title,
          group: "当前文件大纲",
          keywords: [node.kind, String(node.line + 1)],
        },
        icon: "outline",
        detail: `第 ${node.line + 1} 行`,
      });
    }
    entries.push(
      {
        item: { id: "cmd:run", label: "> 运行当前课程脚本", group: "工作台命令", shortcut: "mod+enter" },
        icon: "play",
      },
      {
        item: { id: "cmd:save", label: "> 保存当前文件", group: "工作台命令", shortcut: "mod+s" },
        icon: "save",
      },
      {
        item: { id: "cmd:save-as", label: "> 另存为…", group: "工作台命令", shortcut: "mod+shift+s" },
        icon: "save",
      },
      {
        item: { id: "cmd:new", label: "> 新建 .tutor 课程文件…", group: "工作台命令", shortcut: "mod+n" },
        icon: "file-plus",
      },
      {
        item: { id: "cmd:new-folder", label: "> 新建目录（文件夹）…", group: "工作台命令" },
        icon: "folder-plus",
      },
      {
        item: { id: "cmd:open-folder", label: "> 打开课程文件夹…", group: "工作台命令", shortcut: "mod+shift+o" },
        icon: "folder-open",
      },
      {
        item: { id: "cmd:open-file", label: "> 打开本地 .tutor 文件…", group: "工作台命令", shortcut: "mod+o" },
        icon: "file-tutor",
      },
      {
        item: { id: "cmd:toggle-sidebar", label: "> 切换左侧资源管理器", group: "工作台命令", shortcut: "mod+b" },
        icon: "sidebar",
      },
      {
        item: { id: "cmd:toggle-problems", label: "> 切换底部问题面板", group: "工作台命令", shortcut: "mod+j" },
        icon: "panel-bottom",
      },
      {
        item: { id: "cmd:toggle-zoom", label: "> 专注阅读 / 恢复分栏", group: "工作台命令", shortcut: "mod+\\" },
        icon: "maximize",
      },
      {
        item: { id: "cmd:toggle-theme", label: "> 切换浅色 / 深色主题", group: "工作台命令" },
        icon: themeModeSig() === "light" ? "moon" : "sun",
      },
    );
    return entries;
  };

  const handlePaletteSelect = (id: string) => {
    if (id.startsWith("open:")) {
      openFileInEditor(id.slice("open:".length), true);
      return;
    }
    if (id.startsWith("outline:")) {
      const nodeId = id.slice("outline:".length);
      const target = activeOutline().find((n) => n.id === nodeId);
      if (target) {
        jumpEditorLine(target.line);
        if (target.kind === "card" || target.kind === "section" || target.kind === "board") {
          focusCardSig.set(target.id);
          focusNonceSig.update((n) => n + 1);
        }
      }
      return;
    }
    switch (id) {
      case "cmd:run":
        handleRunNow();
        break;
      case "cmd:save":
        void handleSaveFile();
        break;
      case "cmd:save-as":
        void handleSaveAsFile();
        break;
      case "cmd:new":
        openNewFileDialog();
        break;
      case "cmd:new-folder":
        openNewFolderDialog();
        break;
      case "cmd:open-folder":
        void handleOpenFolder();
        break;
      case "cmd:open-file":
        void handleOpenExternalFiles();
        break;
      case "cmd:toggle-sidebar":
        areaRef?.toggleDock("left");
        break;
      case "cmd:toggle-problems":
        areaRef?.toggleDock("bottom");
        break;
      case "cmd:toggle-zoom":
        togglePreviewZoom();
        break;
      case "cmd:toggle-theme":
        themeModeSig.update((m) => (m === "light" ? "dark" : "light"));
        break;
    }
  };

  // 2. 桌面集成标题栏与原生应用菜单（仅真实桌面启用，无头测试保持零副作用）
  if (hasDesktop && !(platform.idiom === "terminal")) {
    const win = currentWindow();
    effect(() => {
      const meta = activeMeta();
      const dirty = meta && isPathDirty(meta.path) ? "● " : "";
      win.set({
        title: `${dirty}${meta ? meta.name : "TutorStudio"} — ${workspaceNameSig()}`,
        titleBar: { style: "hidden", height: 36 },
      });
    });

    effect(() => {
      const activePath = activeFilePathSig();
      const dirty = activePath ? isPathDirty(activePath) : false;
      Menu.setApplicationMenu([
        mac && {
          label: "TutorStudio",
          submenu: [
            { role: "about" },
            { type: "separator" },
            { role: "hide" },
            { role: "hideOthers" },
            { role: "showAll" },
            { type: "separator" },
            { role: "quit" },
          ],
        },
        {
          label: "文件",
          submenu: [
            { label: "新建 .tutor 文件…", shortcut: "mod+n", onSelect: () => openNewFileDialog() },
            { label: "打开文件…", shortcut: "mod+o", onSelect: () => void handleOpenExternalFiles() },
            { label: "打开文件夹…", shortcut: "mod+shift+o", onSelect: () => void handleOpenFolder() },
            { type: "separator" },
            { label: "保存", shortcut: "mod+s", disabled: !activePath || !dirty, onSelect: () => void handleSaveFile() },
            { label: "另存为…", shortcut: "mod+shift+s", disabled: !activePath, onSelect: () => void handleSaveAsFile() },
            { type: "separator" },
            { label: "关闭标签页", shortcut: "mod+w", disabled: !activePath, onSelect: () => { if (activePath) void requestCloseTab(activePath); } },
          ],
        },
        {
          label: "编辑",
          submenu: [
            { role: "undo" },
            { role: "redo" },
            { type: "separator" },
            { role: "cut" },
            { role: "copy" },
            { role: "paste" },
            { role: "selectAll" },
          ],
        },
        {
          label: "查看",
          submenu: [
            { label: "快速打开文件…", shortcut: "mod+p", onSelect: () => openCommandPalette("") },
            { label: "命令面板…", shortcut: "mod+shift+p", onSelect: () => openCommandPalette("> ") },
            { type: "separator" },
            { label: "切换资源管理器", shortcut: "mod+b", checked: dockShownSig().left, onSelect: () => areaRef?.toggleDock("left") },
            { label: "切换问题面板", shortcut: "mod+j", checked: dockShownSig().bottom, onSelect: () => areaRef?.toggleDock("bottom") },
            { label: "专注阅读", shortcut: "mod+\\", checked: zoomedSig() === PREVIEW_PANEL, onSelect: togglePreviewZoom },
            { type: "separator" },
            { label: "浅色主题 (Light+)", checked: themeModeSig() === "light", onSelect: () => themeModeSig.set("light") },
            { label: "深色主题 (Dark+)", checked: themeModeSig() === "dark", onSelect: () => themeModeSig.set("dark") },
          ],
        },
        {
          label: "运行",
          submenu: [
            { label: "立即运行当前脚本", shortcut: "mod+enter", disabled: !activePath, onSelect: handleRunNow },
          ],
        },
      ]);
    });
  }

  // 3. 全局 IDE 快捷键绑定
  const unbindKeys = [
    keymap.bind("mod+p", () => openCommandPalette("")),
    keymap.bind("mod+shift+p", () => openCommandPalette("> ")),
    keymap.bind("mod+s", () => { void handleSaveFile(); }),
    keymap.bind("mod+shift+s", () => { void handleSaveAsFile(); }),
    keymap.bind("mod+n", () => openNewFileDialog()),
    keymap.bind("mod+o", () => { void handleOpenExternalFiles(); }),
    keymap.bind("mod+shift+o", () => { void handleOpenFolder(); }),
    keymap.bind("mod+b", () => areaRef?.toggleDock("left")),
    keymap.bind("mod+j", () => areaRef?.toggleDock("bottom")),
    keymap.bind("mod+enter", handleRunNow),
    keymap.bind("mod+\\", togglePreviewZoom),
    keymap.bind("mod+w", () => {
      const path = activeFilePathSig();
      if (path) void requestCloseTab(path);
    }),
  ];
  cleanup(() => {
    for (const off of unbindKeys) off();
  });

  const panelOptions = (): DockPanelOptions[] => {
    const opts: DockPanelOptions[] = [
      { id: EXPLORER_PANEL, closable: false, zoomable: false },
      { id: PREVIEW_PANEL, closable: false, zoomable: true },
      { id: PROBLEMS_PANEL, closable: false, zoomable: false },
      { id: WELCOME_PANEL, closable: false, zoomable: false },
    ];
    for (const path of collectOpenFilePaths(layoutSig().center)) {
      opts.push({ id: pathToPanel(path), closable: true, zoomable: true });
    }
    return opts;
  };

  const panelTitle = (panelId: string): string => {
    if (panelId === EXPLORER_PANEL) return "资源管理器";
    if (panelId === PREVIEW_PANEL) return "阅读";
    if (panelId === PROBLEMS_PANEL) return `问题 (${activeDiagnostics().length})`;
    if (panelId === WELCOME_PANEL) return "开始";
    const path = panelToPath(panelId);
    if (path) {
      return fileMetaSig()[path]?.name ?? path.split("/").pop() ?? "untitled.tutor";
    }
    return panelId;
  };

  const iconButtonStyle = (active = false) => ({
    width: 24,
    height: 24,
    borderRadius: 5,
    alignItems: "center" as const,
    justifyContent: "center" as const,
    backgroundColor: active ? palette().accentBg : "transparent",
  });

  // 4. 左侧 Explorer + Outline 双 <Tree> 面板
  const renderExplorerDock = () => (
    <View style={{ flex: 1, backgroundColor: palette().sidebarBg }}>
      <ResizablePanelGroup
        axis="vertical"
        handleStyle={{ height: 1, backgroundColor: palette().border }}
      >
        <ResizablePanel size={360} minSize={120}>
          <View style={{ flex: 1 }}>
            <View
              style={{
                height: 26,
                flexDirection: "row",
                alignItems: "center",
                justifyContent: "space-between",
                paddingLeft: 10,
                paddingRight: 6,
                backgroundColor: palette().sidebarHeaderBg,
                borderBottomWidth: 1,
                borderBottomColor: palette().border,
              }}
            >
              <Text style={{ fontSize: 10, fontWeight: "700", color: palette().textMuted, numberOfLines: 1 }}>
                {() => workspaceNameSig().toUpperCase()}
              </Text>
              <View style={{ flexDirection: "row", alignItems: "center", gap: 2 }}>
                <Button
                  testID="btn-new-file"
                  accessibilityLabel="新建 .tutor 文件"
                  tooltip={<Text>新建 .tutor 文件 (⌘N)</Text>}
                  onPress={() => openNewFileDialog()}
                  style={iconButtonStyle()}
                >
                  <StudioIcon name="file-plus" size={13} color={() => palette().textMuted} />
                </Button>
                <Button
                  testID="btn-new-folder"
                  accessibilityLabel="新建文件夹"
                  tooltip={<Text>新建文件夹</Text>}
                  onPress={() => openNewFolderDialog()}
                  style={iconButtonStyle()}
                >
                  <StudioIcon name="folder-plus" size={13} color={() => palette().textMuted} />
                </Button>
                <Button
                  testID="btn-collapse-all"
                  accessibilityLabel="全部折叠"
                  tooltip={<Text>全部折叠</Text>}
                  onPress={() => explorerExpandedSig.set([])}
                  style={iconButtonStyle()}
                >
                  <StudioIcon name="minimize" size={12} color={() => palette().textMuted} />
                </Button>
                <Button
                  testID="btn-refresh-workspace"
                  accessibilityLabel="刷新工作区"
                  tooltip={<Text>刷新工作区</Text>}
                  onPress={() => {
                    loadWorkspaceIntoSignals(workspaceRootSig());
                    const active = activeFilePathSig();
                    if (active) ensureDiskContentLoaded(active);
                  }}
                  style={iconButtonStyle()}
                >
                  <StudioIcon name="refresh" size={12} color={() => palette().textMuted} />
                </Button>
              </View>
            </View>
            <Tree
              testID="workspace-files-tree"
              ref={(r) => {
                explorerTreeRef = r;
              }}
              items={treeItemsSig()}
              expanded={explorerExpandedSig()}
              selected={selectedExplorerIdSig()}
              reveal
              accessibilityLabel="工作区课程文件树"
              style={{ flex: 1 }}
              listStyle={{ padding: 6, gap: 1 }}
              itemClass="group rounded-md hover:bg-slate-500/10 selected:bg-sky-500/15"
              itemStyle={{
                height: 26,
                paddingRight: 8,
                borderRadius: 5,
                flexDirection: "row",
                alignItems: "center",
              }}
              onExpandedChange={({ expanded }) => explorerExpandedSig.set(expanded)}
              onSelectedChange={({ selected }) => {
                selectedExplorerIdSig.set(selected);
                if (fileMetaSig()[selected]) {
                  openFileInEditor(selected, false);
                }
              }}
              onAction={({ id }) => {
                if (fileMetaSig()[id]) {
                  openFileInEditor(id, true);
                }
              }}
              renderItem={(entry) => {
                const fileMeta = fileMetaSig()[entry.id];
                const dirMeta = dirMetaSig()[entry.id];
                const testKey = fileMeta
                  ? `tree-file-${fileMeta.relativePath}`
                  : dirMeta
                    ? `tree-dir-${dirMeta.relativePath}`
                    : `tree-item-${entry.id}`;
                return (
                  <View
                    testID={testKey}
                    onContextMenu={(e) => openTreeContextMenu(entry, e.pagePosition.x, e.pagePosition.y)}
                    style={{
                      flex: 1,
                      flexDirection: "row",
                      alignItems: "center",
                      gap: 5,
                      paddingLeft: 6 + entry.depth * 14,
                    }}
                  >
                    {entry.folder ? (
                      <StudioIcon
                        name={() =>
                          explorerExpandedSig().includes(entry.id)
                            ? "chevron-down"
                            : "chevron-right"
                        }
                        size={12}
                        color={() => palette().textFaint}
                      />
                    ) : (
                      <View style={{ width: 12 }} />
                    )}
                    <StudioIcon
                      name={() =>
                        entry.folder
                          ? explorerExpandedSig().includes(entry.id)
                            ? "folder-open"
                            : "folder"
                          : "file-tutor"
                      }
                      size={13}
                      color={() => (entry.folder ? palette().textMuted : palette().accent)}
                    />
                    <Text
                      style={{
                        flex: 1,
                        fontSize: 12,
                        fontWeight: activeFilePathSig() === entry.id ? "600" : "400",
                        color: activeFilePathSig() === entry.id ? palette().text : palette().textMuted,
                        numberOfLines: 1,
                      }}
                    >
                      {entry.label}
                    </Text>
                    {!entry.folder && isPathDirty(entry.id) ? (
                      <View
                        style={{
                          width: 6,
                          height: 6,
                          borderRadius: 3,
                          backgroundColor: palette().dirtyDot,
                        }}
                      />
                    ) : null}
                  </View>
                );
              }}
            />
          </View>
        </ResizablePanel>

        <ResizablePanel minSize={100}>
          <View style={{ flex: 1 }}>
            <View
              style={{
                height: 24,
                flexDirection: "row",
                alignItems: "center",
                gap: 6,
                paddingHorizontal: 10,
                backgroundColor: palette().sidebarHeaderBg,
                borderBottomWidth: 1,
                borderBottomColor: palette().border,
              }}
            >
              <StudioIcon name="outline" size={12} color={() => palette().textMuted} />
              <Text style={{ fontSize: 10, fontWeight: "700", color: palette().textMuted }}>
                大纲 OUTLINE
              </Text>
            </View>
            <Tree
              testID="tutor-outline-tree"
              items={outlineTreeData().items}
              expanded={outlineExpandedSig()}
              reveal
              accessibilityLabel="当前课程结构大纲"
              style={{ flex: 1 }}
              listStyle={{ padding: 6, gap: 1 }}
              itemClass="group rounded-md hover:bg-slate-500/10 selected:bg-sky-500/15"
              itemStyle={{
                height: 24,
                paddingRight: 8,
                borderRadius: 5,
                flexDirection: "row",
                alignItems: "center",
              }}
              onExpandedChange={({ expanded }) => outlineExpandedSig.set(expanded)}
              onSelectedChange={({ selected }) => {
                const target = outlineTreeData().byId[selected];
                if (!target) return;
                jumpEditorLine(target.line);
                if (target.kind === "card" || target.kind === "section" || target.kind === "board") {
                  focusCardSig.set(target.id);
                  focusNonceSig.update((n) => n + 1);
                }
              }}
              onAction={({ id }) => {
                const target = outlineTreeData().byId[id];
                if (!target) return;
                jumpEditorLine(target.line);
                if (target.kind === "card" || target.kind === "section" || target.kind === "board") {
                  focusCardSig.set(target.id);
                  focusNonceSig.update((n) => n + 1);
                }
              }}
              renderItem={(entry) => (
                <View
                  testID={`outline-${entry.id}`}
                  style={{
                    flex: 1,
                    flexDirection: "row",
                    alignItems: "center",
                    gap: 4,
                    paddingLeft: 6 + entry.depth * 12,
                  }}
                >
                  {entry.folder ? (
                    <StudioIcon
                      name={() =>
                        outlineExpandedSig().includes(entry.id)
                          ? "chevron-down"
                          : "chevron-right"
                      }
                      size={11}
                      color={() => palette().textFaint}
                    />
                  ) : (
                    <View
                      style={{
                        width: 4,
                        height: 4,
                        borderRadius: 2,
                        marginHorizontal: 3,
                        backgroundColor: palette().textFaint,
                      }}
                    />
                  )}
                  <Text
                    style={{
                      flex: 1,
                      fontSize: 11,
                      fontWeight: entry.depth === 0 ? "600" : "400",
                      color: entry.depth === 0 ? palette().text : palette().textMuted,
                      numberOfLines: 1,
                    }}
                  >
                    {entry.label}
                  </Text>
                </View>
              )}
            />
          </View>
        </ResizablePanel>
      </ResizablePanelGroup>
    </View>
  );

  // 5. 多标签 Editor 面板
  const renderEditorFilePanel = (filePath: string) => {
    const initialText = untracked(() => draftTextSig()[filePath] ?? "");
    const meta = fileMetaSig()[filePath];
    const parts = (meta?.relativePath ?? filePath.split("/").pop() ?? "").split("/").filter(Boolean);
    return (
      <View style={{ flex: 1, backgroundColor: palette().editorBg }}>
        <View
          style={{
            height: 22,
            flexDirection: "row",
            alignItems: "center",
            justifyContent: "space-between",
            paddingHorizontal: 10,
            borderBottomWidth: 1,
            borderBottomColor: palette().border,
            backgroundColor: palette().editorBg,
          }}
        >
          <Text style={{ fontSize: 11, color: palette().textFaint, numberOfLines: 1 }}>
            {parts.join("  ›  ")}
          </Text>
          <Text style={{ fontSize: 11, color: palette().textMuted, numberOfLines: 1 }}>
            {() => fileMetaSig()[filePath]?.title ?? ""}
          </Text>
        </View>
        <Editor
          testID={`tutor-code-editor-${meta?.relativePath ?? filePath}`}
          ref={(r) => {
            if (r) {
              editorRefs.set(filePath, r);
            } else {
              editorRefs.delete(filePath);
            }
          }}
          defaultValue={initialText}
          language="python"
          lineNumbers
          folding
          autoIndent
          autoClose
          softWrap={false}
          fontSize={12}
          lineHeight={19}
          diagnostics={toEditorDiagnostics(diagnosticsMapSig()[filePath] ?? [])}
          decorations={decorationsMapSig()[filePath] ?? []}
          onChange={(e) => handleSourceChange(filePath, e.value)}
          onSelectionChange={({ selections }) => {
            const primary = selections[selections.length - 1];
            if (primary && activeFilePathSig() === filePath) {
              cursorPosSig.set({ line: primary.head.line + 1, column: primary.head.column + 1 });
            }
          }}
          onContextMenu={(e) => {
            void Menu.popup(
              [
                { label: "运行脚本", shortcut: "mod+enter", onSelect: handleRunNow },
                { label: "保存", shortcut: "mod+s", disabled: !isPathDirty(filePath), onSelect: () => void handleSaveFile(filePath) },
                { label: "另存为…", shortcut: "mod+shift+s", onSelect: () => void handleSaveAsFile(filePath) },
                { type: "separator" },
                { label: "在 Finder 中显示", disabled: filePath.startsWith("memory://"), onSelect: () => void TutorFiles.revealInFinder(filePath) },
              ],
              { x: e.x, y: e.y },
            );
          }}
          style={{ flex: 1 }}
          styles={{
            gutter: { backgroundColor: palette().editorGutterBg, paddingHorizontal: 8 },
            lineNumber: { color: palette().editorGutterFg },
            activeLineNumber: { color: palette().accent, fontWeight: "700" },
            content: { backgroundColor: palette().editorBg, paddingLeft: 10 },
            line: { color: palette().editorText },
            activeLine: { backgroundColor: palette().editorActiveLineBg },
            selection: { backgroundColor: palette().editorSelectionBg },
            caret: { backgroundColor: palette().editorCaret },
          }}
        />
      </View>
    );
  };

  const renderWelcomePanel = () => (
    <View
      style={{
        flex: 1,
        backgroundColor: palette().editorBg,
        alignItems: "center",
        justifyContent: "center",
        gap: 12,
        padding: 24,
      }}
    >
      <StudioIcon name="file-tutor" size={36} color={() => palette().textFaint} />
      <Text style={{ fontSize: 14, fontWeight: "600", color: palette().text }}>
        未打开任何 .tutor 课程文件
      </Text>
      <Text style={{ fontSize: 12, color: palette().textMuted }}>
        从左侧资源管理器选择文件，或使用快捷命令快速跳转
      </Text>
      <View style={{ flexDirection: "row", gap: 8 }}>
        <Button
          onPress={() => openCommandPalette("")}
          style={{
            paddingHorizontal: 12,
            paddingVertical: 6,
            borderRadius: 6,
            borderWidth: 1,
            borderColor: palette().border,
          }}
        >
          <Text style={{ fontSize: 12, color: palette().text }}>快速打开 (⌘P)</Text>
        </Button>
        <Button
          onPress={() => openNewFileDialog()}
          style={{
            paddingHorizontal: 12,
            paddingVertical: 6,
            borderRadius: 6,
            backgroundColor: palette().accent,
          }}
        >
          <Text style={{ fontSize: 12, fontWeight: "600", color: "#ffffff" }}>新建 .tutor</Text>
        </Button>
      </View>
    </View>
  );

  // 6. 右侧预览（compact 无多余边框）
  const renderPreviewPanel = () => {
    const meta = activeMeta();
    return (
      <View style={{ flex: 1, backgroundColor: palette().panelBg }}>
        <StudioPreview
          source={activeCompiledSource()}
          lessonId={meta?.relativePath ?? "empty"}
          title={meta?.title ?? "TutorLang 预览"}
          theme={themeModeSig()}
          focusCard={focusCardSig()}
          focusNonce={focusNonceSig()}
          compact
        />
      </View>
    );
  };

  // 7. 底部问题面板
  const renderProblemsPanel = () => (
    <Scroll style={{ flex: 1, backgroundColor: palette().panelBg }}>
      <View style={{ padding: 10, gap: 6 }}>
        <If
          when={activeDiagnostics().length > 0}
          else={
            <Text style={{ fontSize: 12, color: palette().textMuted, padding: 4 }}>
              当前脚本无语法或约束错误
            </Text>
          }
        >
          <Each of={activeDiagnostics()} key={(d, i) => `${d.line}:${d.column}:${i}`}>
            {(diagAcc) => (
              <Button
                onPress={() => {
                  const cur = diagAcc();
                  jumpEditorLine(cur.line - 1, cur.column - 1);
                }}
                style={{
                  flexDirection: "row",
                  alignItems: "center",
                  justifyContent: "space-between",
                  paddingHorizontal: 10,
                  paddingVertical: 6,
                  borderRadius: 6,
                  backgroundColor: palette().errorBg,
                  borderWidth: 1,
                  borderColor: palette().errorBorder,
                }}
              >
                <Text style={{ fontSize: 12, color: palette().errorFg }}>
                  {diagAcc().message}
                </Text>
                <Text style={{ fontSize: 11, color: palette().errorFg }}>
                  {`${diagAcc().line}:${diagAcc().column}`}
                </Text>
              </Button>
            )}
          </Each>
        </If>
      </View>
    </Scroll>
  );

  const renderPanel = (panelId: string) => {
    if (panelId === EXPLORER_PANEL) return renderExplorerDock();
    if (panelId === PREVIEW_PANEL) return renderPreviewPanel();
    if (panelId === PROBLEMS_PANEL) return renderProblemsPanel();
    if (panelId === WELCOME_PANEL) return renderWelcomePanel();
    const path = panelToPath(panelId);
    if (path) return renderEditorFilePanel(path);
    return renderWelcomePanel();
  };

  // 8. 每个分栏单层 TabBar 右侧的精简 VS Code 行内操作按钮
  const renderTabBarEndContent = (kind: GroupKind | undefined) => {
    if (kind === "explorer") {
      return (
        <View style={{ flexDirection: "row", alignItems: "center", gap: 2, paddingRight: 6 }}>
          <Button
            testID="btn-open-folder"
            accessibilityLabel="打开课程文件夹"
            tooltip={<Text>打开文件夹 (⇧⌘O)</Text>}
            onPress={() => void handleOpenFolder()}
            style={iconButtonStyle()}
          >
            <StudioIcon name="folder-open" size={13} color={() => palette().textMuted} />
          </Button>
        </View>
      );
    }

    if (kind === "preview") {
      return (
        <View style={{ flexDirection: "row", alignItems: "center", gap: 4, paddingRight: 8 }}>
          <Button
            testID="btn-zoom-preview"
            accessibilityLabel="切换专注阅读"
            tooltip={<Text>专注阅读 / 恢复分栏 (⌘\)</Text>}
            onPress={togglePreviewZoom}
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 4,
              paddingHorizontal: 7,
              height: 22,
              borderRadius: 5,
              backgroundColor: zoomedSig() === PREVIEW_PANEL ? palette().accentBg : "transparent",
            }}
          >
            <StudioIcon
              name={() => (zoomedSig() === PREVIEW_PANEL ? "minimize" : "maximize")}
              size={12}
              color={() => (zoomedSig() === PREVIEW_PANEL ? palette().accent : palette().textMuted)}
            />
            <Text
              style={{
                fontSize: 11,
                fontWeight: "500",
                color: zoomedSig() === PREVIEW_PANEL ? palette().accentText : palette().textMuted,
              }}
            >
              {() => (zoomedSig() === PREVIEW_PANEL ? "恢复分栏" : "专注阅读")}
            </Text>
          </Button>
        </View>
      );
    }

    if (kind === "problems") {
      return (
        <View style={{ flexDirection: "row", alignItems: "center", paddingRight: 6 }}>
          <Button
            testID="btn-close-problems"
            accessibilityLabel="收起问题面板"
            onPress={() => areaRef?.toggleDock("bottom")}
            style={iconButtonStyle()}
          >
            <StudioIcon name="close" size={13} color={() => palette().textMuted} />
          </Button>
        </View>
      );
    }

    if (kind === "editor") {
      const activePath = activeFilePathSig();
      const dirty = activePath ? isPathDirty(activePath) : false;
      return (
        <View style={{ flexDirection: "row", alignItems: "center", gap: 4, paddingRight: 8 }}>
          <Button
            testID="btn-save-file"
            accessibilityLabel="保存当前文件"
            tooltip={<Text>保存 (⌘S)</Text>}
            disabled={!activePath || !dirty}
            onPress={() => void handleSaveFile()}
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 4,
              paddingHorizontal: 7,
              height: 22,
              borderRadius: 5,
              backgroundColor: dirty ? palette().accentBg : "transparent",
            }}
          >
            <StudioIcon
              name="save"
              size={12}
              color={() => (dirty ? palette().accent : palette().textFaint)}
            />
            <Text
              style={{
                fontSize: 11,
                fontWeight: dirty ? "600" : "400",
                color: dirty ? palette().accentText : palette().textFaint,
              }}
            >
              保存
            </Text>
          </Button>
          <Button
            testID="btn-run-script"
            accessibilityLabel="运行脚本"
            tooltip={<Text>立即运行 (⌘⏎)</Text>}
            disabled={!activePath}
            onPress={handleRunNow}
            style={{
              flexDirection: "row",
              alignItems: "center",
              gap: 4,
              paddingHorizontal: 7,
              height: 22,
              borderRadius: 5,
            }}
          >
            <StudioIcon name="play" size={12} color={() => palette().accent} />
            <Text style={{ fontSize: 11, fontWeight: "600", color: palette().text }}>
              运行
            </Text>
          </Button>
        </View>
      );
    }

    return null;
  };

  const renderTabBarEnd = (groupId: number) => (
    <View style={{ marginLeft: "auto", flexDirection: "row", alignItems: "center" }}>
      {() => renderTabBarEndContent(groupId === 0 ? "editor" : groupKindsSig()[groupId])}
    </View>
  );

  const titleSafeInsets = () => (hasDesktop && !(platform.idiom === "terminal") ? titleBar() : { height: 36, left: 0, right: 0 });
  const topBarHeight = () => titleSafeInsets().height || 36;

  return (
    <View style={{ flex: 1, backgroundColor: palette().windowBg }}>
      {/* VS Code 集成式窗口顶栏 + Command Center */}
      <View
        desktop={{ windowDrag: true }}
        style={{
          height: topBarHeight(),
          flexDirection: "row",
          alignItems: "center",
          gap: 8,
          paddingLeft: titleSafeInsets().left + 10,
          paddingRight: titleSafeInsets().right + 10,
          borderBottomWidth: 1,
          borderBottomColor: palette().titleBarBorder,
          backgroundColor: palette().titleBarBg,
        }}
      >
        <View style={{ flexDirection: "row", alignItems: "center", gap: 4 }}>
          <Button
            testID="btn-toggle-files"
            accessibilityLabel="切换资源管理器"
            tooltip={<Text>切换资源管理器 (⌘B)</Text>}
            onPress={() => areaRef?.toggleDock("left")}
            style={iconButtonStyle(dockShownSig().left)}
          >
            <StudioIcon
              name="sidebar"
              size={14}
              color={() => (dockShownSig().left ? palette().accent : palette().textMuted)}
            />
          </Button>
          <Button
            testID="btn-toggle-problems"
            accessibilityLabel="切换问题面板"
            tooltip={<Text>切换问题面板 (⌘J)</Text>}
            onPress={() => areaRef?.toggleDock("bottom")}
            style={iconButtonStyle(dockShownSig().bottom)}
          >
            <StudioIcon
              name="panel-bottom"
              size={14}
              color={() => (dockShownSig().bottom ? palette().accent : palette().textMuted)}
            />
          </Button>
        </View>

        <View style={{ flex: 1, alignItems: "center" }}>
          <Button
            testID="btn-command-center"
            accessibilityLabel="打开命令中心"
            onPress={() => openCommandPalette("")}
            style={{
              width: "100%",
              maxWidth: 420,
              height: 24,
              flexDirection: "row",
              alignItems: "center",
              justifyContent: "center",
              gap: 6,
              paddingHorizontal: 10,
              borderRadius: 6,
              borderWidth: 1,
              borderColor: palette().commandCenterBorder,
              backgroundColor: palette().commandCenterBg,
            }}
          >
            <StudioIcon name="search" size={12} color={() => palette().textFaint} />
            <Text style={{ fontSize: 11, color: palette().textMuted, numberOfLines: 1 }}>
              {() => {
                const meta = activeMeta();
                return meta
                  ? `${meta.name}  —  ${workspaceNameSig()} (⌘P)`
                  : `搜索 .tutor 课程或命令 (⌘P)`;
              }}
            </Text>
          </Button>
        </View>

        <View style={{ flexDirection: "row", alignItems: "center", gap: 4 }}>
          <Button
            testID="btn-open-external"
            accessibilityLabel="打开本地 .tutor 文件"
            tooltip={<Text>打开 .tutor 文件 (⌘O)</Text>}
            onPress={() => void handleOpenExternalFiles()}
            style={{
              paddingHorizontal: 8,
              height: 24,
              borderRadius: 5,
              justifyContent: "center",
            }}
          >
            <Text style={{ fontSize: 11, fontWeight: "500", color: palette().textMuted }}>
              打开文件
            </Text>
          </Button>
          <Button
            testID="btn-toggle-theme"
            accessibilityLabel="切换浅色或深色主题"
            tooltip={<Text>切换浅色 / 深色主题</Text>}
            onPress={() => themeModeSig.update((m) => (m === "light" ? "dark" : "light"))}
            style={iconButtonStyle()}
          >
            <StudioIcon
              name={() => (themeModeSig() === "light" ? "moon" : "sun")}
              size={14}
              color={() => palette().textMuted}
            />
          </Button>
        </View>
      </View>

      {/* DockArea 主体：零多余 renderDock 顶条，单层 TabBar + 行内操作 */}
      <View style={{ flex: 1 }}>
        <DockArea
          ref={(r) => {
            areaRef = r;
            if (props.initialFocusPreview && zoomedSig() !== PREVIEW_PANEL) {
              const previewGroup = panelGroups.get(PREVIEW_PANEL);
              if (typeof previewGroup === "number") {
                r.toggleZoom(previewGroup);
              }
            }
          }}
          style={{ flex: 1 }}
          layout={layoutSig()}
          panels={panelOptions()}
          onLayoutChange={({ layout }) => {
            layoutSig.set(layout);
            const openPaths = collectOpenFilePaths(layout.center);
            const cur = activeFilePathSig();
            if (cur && !openPaths.includes(cur)) {
              activeFilePathSig.set(openPaths[0] ?? null);
            }
          }}
          onPanelActiveChange={({ panel, active }) => {
            if (!active) return;
            const path = panelToPath(panel);
            if (path && activeFilePathSig() !== path) {
              ensureDiskContentLoaded(path);
              const outline = outlineMapSig()[path] ?? [];
              batch(() => {
                activeFilePathSig.set(path);
                focusCardSig.set(undefined);
                outlineExpandedSig.set(buildOutlineTree(outline).defaultExpanded);
              });
            }
          }}
          onDockOpenChange={({ placement, open }) =>
            dockShownSig.update((prev) => ({ ...prev, [placement]: open }))
          }
          onZoomChange={({ panel }) => zoomedSig.set(panel)}
          groupStyle={{ flex: 1, backgroundColor: palette().panelBg }}
          tabBarStyle={{
            height: 30,
            flexDirection: "row",
            alignItems: "center",
            borderBottomWidth: 1,
            borderBottomColor: palette().tabBorder,
            backgroundColor: palette().tabBarBg,
          }}
          tabBarShrink
          tabDragInBar
          contentStyle={{ flex: 1 }}
          handleAccessibilityLabel="调整分栏大小"
          handleStyle={{ flexBasis: 1, backgroundColor: palette().splitterColor }}
          handleThumbStyle={{
            width: 3,
            height: 32,
            borderRadius: 999,
            backgroundColor: palette().textFaint,
          }}
          dockStyle={{ backgroundColor: palette().sidebarBg }}
          dropIndicatorStyle={{
            borderWidth: 2,
            borderColor: palette().accent,
            backgroundColor: palette().accentBg,
            borderRadius: 6,
          }}
          drawerStyle={{
            backgroundColor: palette().sidebarBg,
            borderRightWidth: 1,
            borderRightColor: palette().border,
          }}
          backdropStyle={{ backgroundColor: "rgba(15, 23, 42, 0.35)" }}
          renderTabBarEnd={renderTabBarEnd}
          renderTab={(tab) => {
            panelGroups.set(tab.panel, tab.group);
            const kind: GroupKind =
              tab.panel === EXPLORER_PANEL
                ? "explorer"
                : tab.panel === PREVIEW_PANEL
                  ? "preview"
                  : tab.panel === PROBLEMS_PANEL
                    ? "problems"
                    : "editor";
            if (untracked(groupKindsSig)[tab.group] !== kind) {
              queueMicrotask(() => {
                if (!disposed && untracked(groupKindsSig)[tab.group] !== kind) {
                  groupKindsSig.update((prev) => ({ ...prev, [tab.group]: kind }));
                }
              });
            }

            const path = panelToPath(tab.panel);
            const meta = path ? fileMetaSig()[path] : null;
            const tabKey = meta ? `dock-tab-file-${meta.relativePath}` : `dock-tab-${tab.panel}`;
            const tabIcon: StudioIconName =
              tab.panel === EXPLORER_PANEL
                ? "folder"
                : tab.panel === PREVIEW_PANEL
                  ? "play"
                  : tab.panel === PROBLEMS_PANEL
                    ? "error-circle"
                    : "file-tutor";

            return (
              <View
                testID={tabKey}
                style={{
                  height: 30,
                  flexDirection: "row",
                  alignItems: "center",
                  gap: 6,
                  paddingHorizontal: 10,
                  borderRightWidth: 1,
                  borderRightColor: palette().tabBorder,
                  borderBottomWidth: tab.active ? 2 : 0,
                  borderBottomColor: palette().accent,
                  backgroundColor: tab.active ? palette().tabActiveBg : "transparent",
                }}
              >
                <StudioIcon
                  name={tabIcon}
                  size={12}
                  color={() => (tab.active ? palette().accent : palette().textMuted)}
                />
                <Text
                  style={{
                    fontSize: 11,
                    fontWeight: tab.active ? "600" : "500",
                    color: tab.active ? palette().text : palette().textMuted,
                  }}
                >
                  {() => panelTitle(tab.panel)}
                </Text>
                {path && isPathDirty(path) ? (
                  <View
                    testID={`tab-dirty-${meta?.relativePath ?? path}`}
                    style={{
                      width: 6,
                      height: 6,
                      borderRadius: 3,
                      backgroundColor: palette().dirtyDot,
                    }}
                  />
                ) : null}
                {path ? (
                  <Button
                    testID={`btn-close-tab-${meta?.relativePath ?? path}`}
                    accessibilityLabel={`关闭 ${panelTitle(tab.panel)}`}
                    onPress={() => void requestCloseTab(path)}
                    style={{
                      width: 16,
                      height: 16,
                      borderRadius: 4,
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    <StudioIcon name="close" size={10} color={() => palette().textFaint} />
                  </Button>
                ) : null}
              </View>
            );
          }}
          renderDragPreview={(tab) => (
            <View
              style={{
                paddingHorizontal: 10,
                paddingVertical: 5,
                borderRadius: 6,
                borderWidth: 1,
                borderColor: palette().border,
                backgroundColor: palette().dialogBg,
              }}
            >
              <Text style={{ fontSize: 12, fontWeight: "600", color: palette().text }}>
                {() => panelTitle(tab.panel)}
              </Text>
            </View>
          )}
          renderPanel={(panel) => renderPanel(panel.id)}
        />
      </View>

      {/* VS Code 24px 底部状态栏 */}
      <View
        style={{
          height: 24,
          flexDirection: "row",
          alignItems: "center",
          justifyContent: "space-between",
          paddingHorizontal: 10,
          borderTopWidth: themeModeSig() === "dark" ? 1 : 0,
          borderTopColor: palette().border,
          backgroundColor: activeFilePathSig() && isPathDirty(activeFilePathSig()!) ? palette().statusBarDirtyBg : palette().statusBarBg,
        }}
      >
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
          <Button
            testID="btn-status-workspace"
            onPress={() => void handleOpenFolder()}
            style={{ flexDirection: "row", alignItems: "center", gap: 4, paddingVertical: 2 }}
          >
            <StudioIcon name="folder" size={11} color={() => palette().statusBarFg} />
            <Text style={{ fontSize: 11, fontWeight: "600", color: palette().statusBarFg }}>
              {() => workspaceNameSig()}
            </Text>
          </Button>
          <Button
            testID="btn-status-problems"
            onPress={() => areaRef?.toggleDock("bottom")}
            style={{ flexDirection: "row", alignItems: "center", gap: 4, paddingVertical: 2 }}
          >
            <StudioIcon name="error-circle" size={11} color={() => palette().statusBarFg} />
            <Text style={{ fontSize: 11, color: palette().statusBarFg }}>
              {() => `${activeDiagnostics().length} 问题`}
            </Text>
          </Button>
          <Text style={{ fontSize: 11, color: palette().statusBarFg, numberOfLines: 1 }}>
            {() => {
              const path = activeFilePathSig();
              if (!path) return statusNoticeSig();
              return isPathDirty(path) ? "● 未保存" : statusNoticeSig();
            }}
          </Text>
        </View>

        <View style={{ flexDirection: "row", alignItems: "center", gap: 12 }}>
          <Text style={{ fontSize: 11, color: palette().statusBarFg }}>
            {() => `行 ${cursorPosSig().line}, 列 ${cursorPosSig().column}`}
          </Text>
          <Text style={{ fontSize: 11, color: palette().statusBarFg }}>TutorLang</Text>
          <Text style={{ fontSize: 11, color: palette().statusBarFg }}>UTF-8</Text>
          <Button onPress={() => themeModeSig.update((m) => (m === "light" ? "dark" : "light"))}>
            <Text style={{ fontSize: 11, color: palette().statusBarFg }}>
              {() => (themeModeSig() === "light" ? "Light+" : "Dark+")}
            </Text>
          </Button>
        </View>
      </View>

      {/* 原生 Command 快速跳转 & 新建/重命名 Dialog */}
      <QuickOpenDialog
        open={() => quickOpenSig()}
        query={() => quickQuerySig()}
        entries={paletteEntries}
        palette={palette}
        onQueryChange={(q) => quickQuerySig.set(q)}
        onClose={() => quickOpenSig.set(false)}
        onSelectId={handlePaletteSelect}
      />

      <EntryNameDialog
        open={() => nameDialogSig() !== null}
        title={() => {
          const kind = nameDialogSig()?.kind;
          if (kind === "rename") return "重命名文件或文件夹";
          if (kind === "new-folder") return "新建课程文件夹";
          return "新建 .tutor 课程文件";
        }}
        placeholder={() => {
          const kind = nameDialogSig()?.kind;
          if (kind === "rename") return "输入新名称";
          if (kind === "new-folder") return "例如：algebra";
          return "例如：ellipse-locus.tutor";
        }}
        value={() => nameDialogSig()?.value ?? ""}
        error={() => nameDialogSig()?.error ?? null}
        confirmLabel={() => (nameDialogSig()?.kind === "rename" ? "确认重命名" : "创建")}
        palette={palette}
        onChange={(val) => {
          const cur = nameDialogSig();
          if (cur) nameDialogSig.set({ ...cur, value: val, error: null });
        }}
        onCancel={() => nameDialogSig.set(null)}
        onSubmit={submitNameDialog}
      />
    </View>
  );
}
