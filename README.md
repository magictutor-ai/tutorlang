# TutorLang

TutorLang 是一套面向交互式数理化教学与可编程画布的编译、几何仿真与阅读播放引擎，基于 Rust 与 [NSH](https://github.com/longbridge/nsh)（使用 `../nsh` 本地检出）构建。

本项目采用 **Apache License 2.0 (`Apache-2.0`)** 开源（见 [LICENSE](LICENSE)），第三方组件署名见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## Workspace 结构

- `crates/tutorlang-dsl`：TutorLang 领域语言前端与解析
- `crates/tutorlang-starlark`：Starlark 脚本执行绑定（基于 `third_party/starlark`）
- `crates/tutorlang-ir`：中间表示与场景/动画计划结构
- `crates/tutorlang-geom`：几何构型、约束与轨迹求解
- `crates/tutorlang-dragology`：交互拖拽与手势约束求解
- `crates/tutorlang-tex`：数学公式排版与渲染桥接
- `crates/tutorlang-trace`：执行轨迹采集与调试支持
- `crates/tutorlang`：编译器、仿真内核与统一导出接口
- `crates/tutorlang-reader`：原生及 Web 交互式阅读与物理仿真播放器（内置 KaTeX 字体）
- `apps/studio/`：Web Studio 宿主与交互播放器入口

## 构建与检查

```sh
cargo check --workspace --tests
cargo test -p tutorlang --lib
```

NSH 集成检查与测试：

```sh
nsh check
nsh test
```

## Studio Web 与流式旁白（TTS）

Web Studio 的页面宿主由 TypeScript 生成，使用 Node 24 与工作区 NSH CLI：

- 运行 `npm run studio:web` 会先生成页面宿主再启动 Studio。
- 直接调用 `nsh run --target web`、`nsh test` 或 `nsh package --target web` 前，先运行 `npm run studio:prepare-web`。
- macOS 从源码构建 Web 运行时时，将支持 wasm32 的 LLVM 工具放到 `PATH` 前面，例如 `PATH=/opt/homebrew/opt/llvm/bin:$PATH npm run studio:web`，并使用与 `Cargo.lock` 一致的 `wasm-bindgen`（可通过 `NSH_WASM_BINDGEN` 指定路径）。

本地 Fish Audio TTS 调试：

- 在环境中设置 `FISH_AUDIO_API_KEY`，运行 `npm run studio:fish`（默认监听 `127.0.0.1:18765`，可通过 `TUTORLANG_FISH_PORT` 调整）。
- 打开 Studio 页面时附加 `?tts=fish`（自定义端口时加 `&ttsPort=<port>`）。
- Web 嵌入方也可从 `@tutorlang/core` 导入 `TTSClient`，通过 `mountTutorPlayer` 的 `ttsClient` 注入自定义实现。
