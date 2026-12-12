# TutorLang 开发与构建说明

## 构建与运行

- **NSH 应用**：`nsh run`、`nsh check`、`nsh test`、`nsh package --target <ios|android|web|macos|linux|windows|gpui>`。
- **Web Studio（Node 24）**：先运行 `npm run studio:prepare-web` 再执行 `nsh` Web 命令，或直接运行 `npm run studio:web`。
- **macOS 编译 Web 运行时**：把支持 wasm32 的 LLVM 放到 `PATH` 前面（`PATH=/opt/homebrew/opt/llvm/bin:$PATH npm run studio:web`）；`wasm-bindgen` 需与 `Cargo.lock` 版本一致，可通过 `NSH_WASM_BINDGEN` 指定。
- **本地 Fish TTS**：设置 `FISH_AUDIO_API_KEY` 后运行 `npm run studio:fish`（默认监听 `127.0.0.1:18765`，可通过 `TUTORLANG_FISH_PORT` 与页面 `&ttsPort=` 覆盖）。
