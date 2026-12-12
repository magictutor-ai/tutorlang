/**
 */
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use tutorlang_dsl::TutorLangSession;

/// 跨阶段待迁移仿真课清单（全部清零：100% 课程已按「一与涌现」新 DSL 严格通过）。
const MIGRATING_LESSONS: &[&str] = &[];

fn collect_tutor_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_tutor_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("tutor") {
            out.push(path);
        }
    }
}

fn lessons_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../lessons")
}

fn all_lessons() -> Vec<PathBuf> {
    let root = lessons_root();
    let mut files = Vec::new();
    collect_tutor_files(&root, &mut files);
    files.sort();
    files
}

fn rel_lesson_key(path: &Path) -> String {
    path.strip_prefix(lessons_root())
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn every_lesson_evaluates_without_diagnostics() {
    let migrating: HashSet<&str> = MIGRATING_LESSONS.iter().copied().collect();
    let files = all_lessons();
    let existing: HashSet<String> = files.iter().map(|p| rel_lesson_key(p)).collect();

    // 守卫：禁止 MIGRATING_LESSONS 残留不存在的失效路径
    for &m in MIGRATING_LESSONS {
        assert!(
            existing.contains(m),
            "MIGRATING_LESSONS 包含不存在的课程: {m}"
        );
    }

    let mut failures = Vec::new();
    let mut checked = 0usize;
    for path in &files {
        let rel = rel_lesson_key(path);
        if migrating.contains(rel.as_str()) {
            continue;
        }
        checked += 1;
        let src = std::fs::read_to_string(path).unwrap();
        let mut session = TutorLangSession::new();
        let res = session.eval_all(&src);
        if !res.ok {
            let msgs: Vec<_> = res.diagnostics.iter().map(|d| d.message.clone()).collect();
            failures.push(format!("{rel}: {msgs:?}"));
            continue;
        }
        // 同时验证每个 D2 视图的初始 SceneTree 均可正常求值
        for (vid, prog) in session.d2_views() {
            if let Err(err) = prog.eval_tree(&prog.initial_state) {
                failures.push(format!("{rel} ({vid} eval_tree): {err}"));
            }
        }
    }
    eprintln!(
        "lessons_strict: 已严格验收 {checked} 节课程（MIGRATING_LESSONS 待迁 {} 节）",
        MIGRATING_LESSONS.len()
    );
    assert!(
        failures.is_empty(),
        "课程脚本求值失败 ({} / {checked}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// 审计输出：各课程走 D2 `SceneTree` 路径情况（`--nocapture` 查看）。
#[test]
fn audit_lesson_runtime_paths() {
    let migrating: HashSet<&str> = MIGRATING_LESSONS.iter().copied().collect();
    for path in all_lessons() {
        let rel = rel_lesson_key(&path);
        if migrating.contains(rel.as_str()) {
            continue;
        }
        let src = std::fs::read_to_string(&path).unwrap();
        let mut session = TutorLangSession::new();
        let res = session.eval_all(&src);
        println!(
            "AUDIT {} ok={} d2_views={}",
            rel,
            res.ok,
            session.d2_views().len()
        );
    }
}
