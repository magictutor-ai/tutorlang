use std::collections::HashMap;

use nsh_core::prelude::*;
use serde_json::{Value, json};
use tutorlang::{DocNodeStore, TutorLangSession, TutorTex};

/// 供 Studio TSX 同步做代码诊断、大纲提取与流式求值的会话句柄。
#[class]
pub struct TutorLangSessionHandle {
    inner: TutorLangSession,
}

#[class]
impl TutorLangSessionHandle {
    /// 创建全新的 TutorLang 求值会话实例。
    pub fn new() -> Self {
        Self {
            inner: TutorLangSession::new(),
        }
    }

    /// 推入一小段脚本并立即求值完成块，返回 JSON 字符串。
    pub fn push_chunk(&mut self, chunk: String) -> String {
        let res = self.inner.push_chunk(&chunk);
        serde_json::to_string(&res).unwrap_or_else(|_| "{}".into())
    }

    /// 一次性全量求值 `.tutor` 源码，返回 `ScriptEvalResult` JSON。
    pub fn eval_all(&mut self, source: String) -> String {
        let res = self.inner.eval_all(&source);
        serde_json::to_string(&res).unwrap_or_else(|_| "{}".into())
    }

    /// 无状态一次性分析源码，直接返回 `{ diagnostics, outline }` JSON（供 Studio 左侧大纲和诊断面板使用）。
    pub fn analyze(source: String) -> String {
        let mut session = TutorLangSession::new();
        let eval = session.eval_all(&source);
        let mut store = DocNodeStore::default();
        store.apply_ir_commands(&eval.commands);

        let mut line_by_id: HashMap<String, u32> = HashMap::new();
        for cmd in &eval.commands {
            if matches!(
                cmd.op.as_str(),
                "topic" | "card" | "h1" | "h2" | "h3" | "h4" | "scene" | "view"
            ) {
                line_by_id
                    .entry(cmd.id.clone())
                    .or_insert_with(|| cmd.line.saturating_sub(1));
            }
        }

        let mut outline: Vec<Value> = Vec::new();
        let mut heading_seq = 0usize;
        for cmd in &eval.commands {
            match cmd.op.as_str() {
                "topic" | "card" | "h1" | "h2" | "h3" | "h4" => {
                    let kwargs: Value =
                        serde_json::from_str(&cmd.kwargs_json).unwrap_or(Value::Null);
                    let args: Value = serde_json::from_str(&cmd.args_json).unwrap_or(Value::Null);
                    let raw_title = kwargs
                        .get("title")
                        .and_then(|v| v.as_str())
                        .or_else(|| {
                            args.as_array()
                                .and_then(|a| a.first())
                                .and_then(|v| v.as_str())
                        })
                        .unwrap_or("");
                    let title = tutorlang::strip_span_markup(raw_title).trim().to_owned();
                    if title.is_empty() {
                        continue;
                    }
                    let depth: usize = match cmd.op.as_str() {
                        "topic" | "h1" => 0,
                        "h2" => 1,
                        "h3" => 2,
                        "h4" => 3,
                        _ => 1,
                    };
                    let kind = match cmd.op.as_str() {
                        "topic" => "topic",
                        "card" => "card",
                        _ => "section",
                    };
                    outline.push(json!({
                        "id": cmd.id,
                        "title": title,
                        "depth": depth,
                        "kind": kind,
                        "line": cmd.line.saturating_sub(1),
                    }));
                }
                "text" => {
                    let args: Value = serde_json::from_str(&cmd.args_json).unwrap_or(Value::Null);
                    let Some(content) = args
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                    else {
                        continue;
                    };
                    let base_line = cmd.line.saturating_sub(1);
                    let mut in_code_fence = false;
                    for (offset, raw_line) in content.lines().enumerate() {
                        let trimmed = raw_line.trim();
                        if trimmed.starts_with("```") {
                            in_code_fence = !in_code_fence;
                            continue;
                        }
                        if in_code_fence {
                            continue;
                        }
                        let (level, rest) = if let Some(r) = trimmed.strip_prefix("#### ") {
                            (4usize, r)
                        } else if let Some(r) = trimmed.strip_prefix("### ") {
                            (3usize, r)
                        } else if let Some(r) = trimmed.strip_prefix("## ") {
                            (2usize, r)
                        } else if let Some(r) = trimmed.strip_prefix("# ") {
                            (1usize, r)
                        } else {
                            continue;
                        };
                        let title = tutorlang::strip_span_markup(rest).trim().to_owned();
                        if title.is_empty() {
                            continue;
                        }
                        heading_seq += 1;
                        outline.push(json!({
                            "id": format!("{}::h{heading_seq}", cmd.id),
                            "title": title,
                            "depth": level.saturating_sub(1),
                            "kind": "section",
                            "line": base_line + offset as u32,
                        }));
                    }
                }
                _ => {}
            }
        }
        let _ = store;
        let _ = line_by_id;

        json!({
            "ok": eval.ok,
            "diagnostics": eval.diagnostics,
            "outline": outline,
        })
        .to_string()
    }

    /// 重置当前会话状态。
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

impl Default for TutorLangSessionHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// 供 TSX 宿主或测试直接调用的纯 Rust TeX 公式排版句柄。
#[class]
pub struct TutorTexHandle {
    inner: TutorTex,
}

#[class]
impl TutorTexHandle {
    /// 创建全新的 TutorTex 公式排版器实例。
    pub fn new() -> Self {
        Self {
            inner: TutorTex::new(),
        }
    }

    /// 排版 TeX 公式并返回包含包围盒与路径原语的 JSON 字符串。
    pub fn layout(&mut self, tex: String, display: bool) -> String {
        self.inner.layout(&tex, display)
    }

    /// 测量 TeX 公式在指定字号下的 `[width, height, depth, totalHeight]`。
    pub fn measure(&mut self, tex: String, font_size: f64, display: bool) -> Vec<f64> {
        self.inner.measure(&tex, display, font_size)
    }
}

impl Default for TutorTexHandle {
    fn default() -> Self {
        Self::new()
    }
}
