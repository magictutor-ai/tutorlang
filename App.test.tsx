/**
 */

import { expect, open, test } from "nsh/test";
import { TutorFiles, TutorLangSessionHandle, TutorTexHandle } from "tutorlang/player";

test("user can use VS Code workbench Tree, Outline tree, jump mind-map cards, focus preview and change rate", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });

  expect(app.texts()).toContain("geometry");
  expect(app.texts()).toContain("physics");
  expect(app.texts()).toContain("calculus");
  expect(app.texts()).toContain("thales.tutor");
  expect(app.texts()).toContain("1. 拖动实证：直角不变性");
  expect(app.texts()).toContain("2. 辅助线：拆出两个等腰三角形");
  expect(app.texts()).toContain("3. 内角和消元得出 90°");
  expect(app.texts()).toContain(
    "在半圆上任取一点 C 并连接直径两端，∠ACB 为什么总是直角？我们通过拖动观察与辅助线来揭开原因。",
  );

  await app.press("btn-next");
  expect(app.texts()).toContain("先别急着证明，试着拖动点 C，看看角 ACB 的度数会不会变？");

  await app.press("outline-s2");
  expect(app.texts()).toContain(
    "我们从圆心 O 连一条半径到 C。因为三条半径相等，瞬间拆出两个等腰三角形。",
  );

  await app.press("btn-toggle-files");
  await app.press("btn-toggle-files");

  await app.press("btn-play");
  await app.press("btn-pause");

  await app.press("btn-zoom-preview");
  expect(app.texts()).toContain("恢复分栏");
  await app.press("btn-zoom-preview");
  expect(app.texts()).toContain("专注预览");

  expect(app.texts()).toContain("1x");
  await app.press("btn-rate");
  expect(app.texts()).toContain("1.25x");
  await app.press("btn-rate");
  expect(app.texts()).toContain("1.5x");
});

test("user can control TutorPlayer seek -3s/+3s and cycle rate via keyboard shortcuts", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });

  expect(app.texts().some((t) => t.startsWith("0:00 / "))).toBe(true);
  await app.keyboard.press("right");
  expect(app.texts().some((t) => t.startsWith("0:03 / "))).toBe(true);
  await app.keyboard.press("right");
  expect(app.texts().some((t) => t.startsWith("0:06 / "))).toBe(true);
  await app.keyboard.press("left");
  expect(app.texts().some((t) => t.startsWith("0:03 / "))).toBe(true);

  await app.keyboard.press("r");
  expect(app.texts()).toContain("1.25x");
  await app.keyboard.press("r");
  expect(app.texts()).toContain("1.5x");
});

test("user can switch local .tutor files from workspace Tree and open Command Center", async () => {
  const app = await open("./App.tsx", { width: 1280, height: 800 });

  expect(app.texts()).toContain("circle-area.tutor");
  expect(app.texts()).toContain("pythagorean.tutor");
  expect(app.texts()).toContain("sine-wave.tutor");
  expect(app.texts()).toContain("cube-section.tutor");
  expect(app.texts()).toContain("vectors.tutor");

  await app.press("tree-file-physics/freefall.tutor");
  expect(app.texts()).toContain("1. 常压、稀薄空气与真空对照实验");
  expect(app.texts()).toContain("lab = scene(cols=3)");

  await app.press("tree-file-geometry/circle-area.tutor");
  expect(app.texts()).toContain("1. 半径与圆周扫掠");

  await app.press("tree-file-geometry/cube-section.tutor");
  expect(app.texts()).toContain("1. 空间正方体与相邻顶点正三角形截面");

  await app.press("tree-file-physics/vectors.tutor");
  expect(app.texts()).toContain("1. 路程与位移：向东 90 m 再向北 50 m");

  await app.press("btn-command-center");
  expect(app.texts().some((t) => t.includes("运行当前课程脚本"))).toBe(true);
  await app.keyboard.press("escape");

  await app.press("btn-new-file");
  expect(app.texts()).toContain("新建 .tutor 课程文件");
  await app.press("btn-dialog-cancel");

  await app.press("btn-new-folder");
  expect(app.texts()).toContain("新建课程文件夹");
  await app.press("btn-dialog-cancel");
});

test("TutorFiles and TutorLangSessionHandle read, edit, create, and compile local .tutor files", () => {
  const root = TutorFiles.defaultWorkspaceRoot();
  const payload = JSON.parse(TutorFiles.scanWorkspace(root)) as {
    root: string;
    files: { path: string; name: string; relativePath: string; title: string }[];
  };
  expect(payload.files.length).toBeGreaterThanOrEqual(7);

  for (const file of payload.files) {
    const source = TutorFiles.readTutorFile(file.path);
    const parsed = JSON.parse(TutorLangSessionHandle.analyze(source)) as {
      ok: boolean;
      diagnostics: unknown[];
      outline: unknown[];
    };
    expect(parsed.diagnostics).toEqual([]);
    expect(parsed.ok).toBe(true);
    expect(parsed.outline.length).toBeGreaterThan(0);
  }

  const starlarkSuperset = `
t = topic(layout="flow", root="闭包与 lambda 测试")
c = card(parent=t, title="动态求值")
pts = [(i, round(sin(i * pi / 4.0), 3)) for i in range(4)]
make_point = lambda p: point(p[0], p[1])
_ = [make_point(p) for p in pts]
say("一共生成四个采样点")
`;
  const analysis = JSON.parse(TutorLangSessionHandle.analyze(starlarkSuperset)) as {
    ok: boolean;
    diagnostics: unknown[];
  };
  expect(analysis.ok).toBe(true);
  expect(analysis.diagnostics.length).toBe(0);

  const tex = new TutorTexHandle();
  const layout = JSON.parse(tex.layout("x^2 + y^2 = r^2", true)) as {
    valid: boolean;
    items: unknown[];
  };
  expect(layout.valid).toBe(true);
  expect(layout.items.length).toBeGreaterThan(0);
  tex.dispose();
});
