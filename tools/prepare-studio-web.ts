import { mkdir, readFile, writeFile } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import { fileURLToPath } from "node:url";

// NSH 的 web.host 直接加载一个浏览器模块。两段源码的 import 都是类型导入。
const sources = await Promise.all([
  readFile(new URL("../bindings/web/core/src/narration-output.ts", import.meta.url), "utf8"),
  readFile(new URL("../apps/studio/web/host.ts", import.meta.url), "utf8"),
]);
const dir = new URL("../.nsh/", import.meta.url);
await mkdir(dir, { recursive: true });
await writeFile(new URL("studio-web-host.js", dir), `${sources.map(source => stripTypeScriptTypes(source)).join("\n")}
export const createHost = player => studioWebHost(player, createNarrationOutput);
`);

if (process.argv[2] === "--run") {
  const binary = process.platform === "win32" ? "nsh.exe" : "nsh";
  const sibling = new URL(`../../nsh/target/debug/${binary}`, import.meta.url);
  const cli = existsSync(sibling) ? fileURLToPath(sibling) : binary;
  const result = spawnSync(cli, ["run", "--target", "web", ...process.argv.slice(3)], {
    cwd: new URL("../", import.meta.url),
    stdio: "inherit",
  });
  if (result.error) throw result.error;
  process.exitCode = result.status ?? 1;
}
