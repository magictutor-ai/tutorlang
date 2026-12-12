use std::fs;
use std::path::{Path, PathBuf};

use nsh_core::file_dialog::{FileFilter, OpenDialog, SaveDialog};
use nsh_core::prelude::*;
use serde_json::{Value, json};

/// 忽略扫描的构建或版本控制目录。
const IGNORED_DIRS: &[&str] = &[".git", "node_modules", "target", ".nsh", "dist", "build"];

/// 本地 `.tutor` 工作区与文件对话框服务。
#[module]
pub struct TutorFiles;

#[module]
impl TutorFiles {
    /// 返回默认本地课程目录的绝对路径（优先探测工作区内的 `lessons/`）。
    pub fn default_workspace_root() -> String {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let mut cursor = Some(cwd.as_path());
        for _ in 0..4 {
            if let Some(dir) = cursor {
                let candidate = dir.join("lessons");
                if candidate.is_dir() {
                    return canonical_string(&candidate);
                }
                cursor = dir.parent();
            }
        }
        canonical_string(&cwd)
    }

    /// 扫描工作区目录树并收集所有 `.tutor` 课程文件，返回 JSON 字符串。
    pub fn scan_workspace(root: String) -> Result<String, String> {
        let root_path = PathBuf::from(root.trim());
        if !root_path.is_dir() {
            return Err(format!("工作区目录不存在: {root}"));
        }
        let canon = canonical_path(&root_path);
        let name = canon
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_owned();

        let mut flat_files = Vec::new();
        let tree = collect_dir(&canon, &canon, &mut flat_files, 0)?;

        Ok(json!({
            "root": path_to_string(&canon),
            "name": name,
            "tree": tree,
            "files": flat_files,
        })
        .to_string())
    }

    /// 读取本地 `.tutor` 文件的 UTF-8 源码。
    pub fn read_tutor_file(path: String) -> Result<String, String> {
        let target = PathBuf::from(path.trim());
        fs::read_to_string(&target).map_err(|err| format!("读取文件失败 ({path}): {err}"))
    }

    /// 将修改后的 `.tutor` 源码写回本地文件。
    pub fn write_tutor_file(path: String, content: String) -> Result<(), String> {
        let target = PathBuf::from(path.trim());
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| format!("创建父目录失败 ({}): {err}", parent.display()))?;
        }
        fs::write(&target, content).map_err(|err| format!("保存文件失败 ({path}): {err}"))
    }

    /// 在指定目录下新建 `.tutor` 文件（自动补全 `.tutor` 扩展名）并返回规范化绝对路径。
    pub fn create_tutor_file(
        parent_dir: String,
        file_name: String,
        initial_content: String,
    ) -> Result<String, String> {
        let dir = PathBuf::from(parent_dir.trim());
        if !dir.is_dir() {
            return Err(format!("目标目录不存在: {parent_dir}"));
        }
        let clean = sanitize_entry_name(&file_name)?;
        let final_name = if clean.to_ascii_lowercase().ends_with(".tutor") {
            clean
        } else {
            format!("{clean}.tutor")
        };
        let target = dir.join(final_name);
        if target.exists() {
            return Err(format!("文件已存在: {}", target.display()));
        }
        fs::write(&target, initial_content)
            .map_err(|err| format!("新建文件失败 ({}): {err}", target.display()))?;
        Ok(canonical_string(&target))
    }

    /// 在指定目录下新建子文件夹并返回规范化绝对路径。
    pub fn create_folder(parent_dir: String, folder_name: String) -> Result<String, String> {
        let dir = PathBuf::from(parent_dir.trim());
        if !dir.is_dir() {
            return Err(format!("父目录不存在: {parent_dir}"));
        }
        let clean = sanitize_entry_name(&folder_name)?;
        let target = dir.join(clean);
        if target.exists() {
            return Err(format!("目录已存在: {}", target.display()));
        }
        fs::create_dir_all(&target)
            .map_err(|err| format!("新建目录失败 ({}): {err}", target.display()))?;
        Ok(canonical_string(&target))
    }

    /// 重命名同目录下的文件或文件夹，返回新规范化绝对路径。
    pub fn rename_entry(path: String, new_name: String) -> Result<String, String> {
        let src = PathBuf::from(path.trim());
        if !src.exists() {
            return Err(format!("路径不存在: {path}"));
        }
        let clean = sanitize_entry_name(&new_name)?;
        let final_name = if src.is_file()
            && src
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("tutor"))
            && !clean.to_ascii_lowercase().ends_with(".tutor")
        {
            format!("{clean}.tutor")
        } else {
            clean
        };
        let parent = src.parent().ok_or_else(|| "无法解析父目录".to_owned())?;
        let dst = parent.join(final_name);
        if dst.exists() && dst != src {
            return Err(format!("目标名称已存在: {}", dst.display()));
        }
        fs::rename(&src, &dst).map_err(|err| format!("重命名失败: {err}"))?;
        Ok(canonical_string(&dst))
    }

    /// 呼出系统文件夹选择对话框，返回所选文件夹路径（取消返回 null）。
    pub async fn pick_workspace_folder(start_dir: String) -> Result<Option<String>, String> {
        let mut dialog = OpenDialog::folders().title("打开 TutorLang 课程文件夹");
        let start = PathBuf::from(start_dir.trim());
        if start.is_dir() {
            dialog = dialog.directory(start);
        }
        let picked = pick_paths(dialog).await?;
        Ok(picked
            .and_then(|mut list| list.pop())
            .map(|p| canonical_string(&p)))
    }

    /// 呼出系统文件选择对话框，选择一个或多个 `.tutor` 文件。
    pub async fn pick_tutor_files(start_dir: String) -> Result<Vec<String>, String> {
        let mut dialog = OpenDialog::files()
            .multiple(true)
            .filter(FileFilter::new("TutorLang 脚本", ["tutor"]))
            .title("打开 .tutor 课程文件");
        let start = PathBuf::from(start_dir.trim());
        if start.is_dir() {
            dialog = dialog.directory(start);
        }
        let picked = pick_paths(dialog).await?;
        Ok(picked
            .unwrap_or_default()
            .into_iter()
            .map(|p| canonical_string(&p))
            .collect())
    }

    /// 呼出系统保存对话框并把内容写入用户选定的 `.tutor` 路径。
    pub async fn save_tutor_file_as(
        default_name: String,
        start_dir: String,
        content: String,
    ) -> Result<Option<String>, String> {
        let suggested = if default_name.trim().is_empty() {
            "untitled.tutor".to_owned()
        } else if default_name.to_ascii_lowercase().ends_with(".tutor") {
            default_name.trim().to_owned()
        } else {
            format!("{}.tutor", default_name.trim())
        };
        let mut dialog = SaveDialog::new()
            .file_name(suggested)
            .filter(FileFilter::new("TutorLang 脚本", ["tutor"]))
            .title("另存为 .tutor 文件");
        let start = PathBuf::from(start_dir.trim());
        if start.is_dir() {
            dialog = dialog.directory(start);
        }
        let Some(chosen) = pick_save_path(dialog).await? else {
            return Ok(None);
        };
        let final_path = if chosen.extension().is_none() {
            chosen.with_extension("tutor")
        } else {
            chosen
        };
        fs::write(&final_path, content)
            .map_err(|err| format!("写入文件失败 ({}): {err}", final_path.display()))?;
        Ok(Some(canonical_string(&final_path)))
    }

    /// 在 Finder / 系统文件管理器中定位该文件或文件夹。
    pub async fn reveal_in_finder(path: String) -> Result<(), String> {
        reveal_path(canonical_path(Path::new(path.trim()))).await
    }

    /// 将文件或文件夹移入系统废纸篓。
    pub async fn move_file_to_trash(path: String) -> Result<(), String> {
        move_to_trash(canonical_path(Path::new(path.trim())))
            .await
            .map(|_| ())
    }
}

fn sanitize_entry_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("名称不能为空".to_owned());
    }
    if trimmed == "." || trimmed == ".." || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("名称不能包含路径分隔符或特殊目录名".to_owned());
    }
    Ok(trimmed.to_owned())
}

fn canonical_path(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn canonical_string(path: &Path) -> String {
    path_to_string(&canonical_path(path))
}

fn path_to_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn collect_dir(
    root: &Path,
    dir: &Path,
    flat_files: &mut Vec<Value>,
    depth: usize,
) -> Result<Vec<Value>, String> {
    if depth > 12 {
        return Ok(Vec::new());
    }
    let entries =
        fs::read_dir(dir).map_err(|err| format!("读取目录失败 ({}): {err}", dir.display()))?;

    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut files: Vec<(String, PathBuf)> = Vec::new();

    for entry in entries {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            if IGNORED_DIRS.contains(&name.as_str()) {
                continue;
            }
            dirs.push((name, path));
        } else if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("tutor"))
        {
            files.push((name, path));
        }
    }

    dirs.sort_by_key(|a| a.0.to_ascii_lowercase());
    files.sort_by_key(|a| a.0.to_ascii_lowercase());

    let mut nodes = Vec::new();
    for (name, path) in dirs {
        let children = collect_dir(root, &path, flat_files, depth + 1)?;
        let abs = canonical_string(&path);
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        nodes.push(json!({
            "id": abs,
            "label": name,
            "relativePath": rel,
            "folder": true,
            "children": children,
        }));
    }

    for (name, path) in files {
        let abs = canonical_string(&path);
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        let title = extract_tutor_title(&path).unwrap_or_else(|| {
            name.strip_suffix(".tutor")
                .or_else(|| name.strip_suffix(".TUTOR"))
                .unwrap_or(&name)
                .to_owned()
        });
        flat_files.push(json!({
            "path": abs,
            "name": name,
            "relativePath": rel,
            "title": title,
        }));
        nodes.push(json!({
            "id": abs,
            "label": name,
            "relativePath": rel,
            "title": title,
            "folder": false,
        }));
    }

    Ok(nodes)
}

/// 快速扫描 `.tutor` 文件首部提取展示标题（优先 `h1("标题", ...)` 或 `topic(..., root="...")`，其次 `# 标题`），不阻塞 UI。
fn extract_tutor_title(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    for line in text.lines().take(40) {
        let trimmed = line.trim();
        if trimmed.contains("h1(")
            && let Some(val) = extract_h1_title(trimmed)
        {
            return Some(val);
        }
        if trimmed.contains("topic(")
            && let Some(val) = extract_quoted_attr(trimmed, "root")
        {
            return Some(val);
        }
    }
    for line in text.lines().take(24) {
        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("# ") {
            let clean = heading.trim();
            if !clean.is_empty() {
                return Some(clean.to_owned());
            }
        }
    }
    None
}

fn extract_h1_title(line: &str) -> Option<String> {
    if let Some(titled) = extract_quoted_attr(line, "title") {
        return Some(titled);
    }
    let idx = line.find("h1(")?;
    let rest = line[idx + 3..].trim_start();
    let quote = rest.chars().next().filter(|&c| c == '"' || c == '\'')?;
    let body = &rest[1..];
    let end = body.find(quote)?;
    let val = body[..end].trim();
    (!val.is_empty()).then(|| val.to_owned())
}

fn extract_quoted_attr(line: &str, key: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let pat = format!("{key}={quote}");
        if let Some(idx) = line.find(&pat) {
            let rest = &line[idx + pat.len()..];
            if let Some(end) = rest.find(quote) {
                let val = rest[..end].trim();
                if !val.is_empty() {
                    return Some(val.to_owned());
                }
            }
        }
    }
    None
}
