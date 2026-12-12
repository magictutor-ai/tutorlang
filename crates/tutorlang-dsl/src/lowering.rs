use std::collections::{HashMap, HashSet};

const VIEW_PRIMITIVES: &[&str] = &["draw"];

const PURE_GEOM_CONSTRUCTORS: &[&str] = &[
    "group",
    "point",
    "vector",
    "segment",
    "line",
    "ray",
    "rect",
    "polygon",
    "polyline",
    "circle",
    "arc",
    "plane",
    "sphere",
    "cylinder",
    "cone",
    "box",
    "surface",
    "mesh",
    "plot",
    "polar_curve",
    "fill_between",
    "curve",
    "implicit",
    "inequality",
    "angle",
    "text",
    "tex",
    "heatmap",
    "volume",
    "arrows",
    "streamlines",
    "points",
    "bodies",
    "edges",
    "field",
];

const LEGACY_VIEW_PRIMITIVES: &[&str] = &[
    "group",
    "point",
    "vector",
    "segment",
    "line",
    "ray",
    "rect",
    "polygon",
    "polyline",
    "circle",
    "arc",
    "plane",
    "sphere",
    "cylinder",
    "cone",
    "cube",
    "box",
    "surface",
    "mesh",
    "plot",
    "polar",
    "polar_curve",
    "fill_between",
    "curve",
    "implicit",
    "inequality",
    "field",
    "sim_flow",
    "sim_wave",
    "sim_matter",
    "sim_view",
    "angle",
    "text",
    "tex",
];

const TIMELINE_OR_DOC_OPS: &[&str] = &[
    "md",
    "think",
    "scene",
    "spotlight",
    "highlight",
    "link",
    "enclose",
    "pause",
    "predict_drag",
];

#[derive(Clone, Debug)]
struct TopStmt {
    index: usize,
    start_line: u32,
    raw: String,
    assigned_vars: Vec<String>,
}

#[derive(Clone, Debug)]
struct StateDriverDecl {
    key: String,
    kwargs: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
struct DirectViewInfo {
    view_var: String,
    scene_var: String,
    decl_stmt_idx: usize,
    state_vars: Vec<(String, String)>,
    state_drivers: Vec<StateDriverDecl>,
    shared_state_keys: Vec<String>,
    state_stmt_indices: Vec<usize>,
    prim_stmt_indices: Vec<usize>,
    prim_vars: HashMap<String, String>, // var_name -> node_id
    draw_handle_vars: HashMap<String, String>, // handle_var -> node_id
    slice_stmt_indices: Vec<usize>,
    hidden_vars: HashSet<String>,
}

fn extract_view_scene_receiver(raw: &str) -> String {
    let Some((_, rhs)) = raw.split_once('=') else {
        return String::new();
    };
    let rhs = rhs.trim();
    rhs.split_once(".view(")
        .map(|(recv, _)| recv.trim().to_owned())
        .unwrap_or_default()
}

/// 从跨视图共享的 `for` / `if` 语句块中滤除其他视图的图元调用（保留缩进并替换为 `pass` 防空块语法错误）。
fn filter_block_for_view(raw: &str, other_receivers: &[String]) -> String {
    if other_receivers.is_empty() {
        return raw.to_owned();
    }
    let other_map: HashMap<String, usize> = other_receivers
        .iter()
        .enumerate()
        .map(|(i, r)| (r.clone(), i))
        .collect();
    let mut out = Vec::new();
    let lines: Vec<&str> = raw.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        let is_block_header = trimmed.ends_with(':')
            && (trimmed.starts_with("for ")
                || trimmed.starts_with("if ")
                || trimmed.starts_with("elif ")
                || trimmed == "else:");
        if !is_block_header && !trimmed.is_empty() && !trimmed.starts_with('#') {
            // 收集可能跨行的单条图元调用语句
            let mut stmt_buf = String::from(line);
            let mut in_triple: Option<char> = None;
            let mut depth = bracket_delta_with_triple(line, &mut in_triple);
            let mut end_i = i + 1;
            while end_i < lines.len() && (depth > 0 || in_triple.is_some()) {
                stmt_buf.push('\n');
                stmt_buf.push_str(lines[end_i]);
                depth += bracket_delta_with_triple(lines[end_i], &mut in_triple);
                end_i += 1;
            }
            let touches_other = !find_referenced_view_primitives(&stmt_buf, &other_map).is_empty()
                || !find_view_arg_helper_calls(&stmt_buf, &other_map).is_empty();
            if touches_other {
                let indent_len = line.len() - line.trim_start().len();
                out.push(format!("{}pass", &line[..indent_len]));
                i = end_i;
                continue;
            }
            for k in i..end_i {
                out.push(lines[k].to_owned());
            }
            i = end_i;
            continue;
        }
        out.push(line.to_owned());
        i += 1;
    }
    out.join("\n")
}

/// 将 Python 风格的 `rf"..."` / `fr"..."`（含三引号与大小写变体）透明归一化为 Starlark 原生 `f"..."`。
/// 仅转义字面量段中的反斜杠，保留 `{...}` 表达式段与原始换行不变。
pub fn normalize_raw_fstrings(src: &str) -> String {
    if !src.contains('"') && !src.contains('\'') {
        return src.to_owned();
    }
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(src.len() + 16);
    let mut i = 0usize;
    let mut in_comment = false;

    while i < n {
        let ch = chars[i];
        if in_comment {
            out.push(ch);
            if ch == '\n' {
                in_comment = false;
            }
            i += 1;
            continue;
        }
        if ch == '#' {
            in_comment = true;
            out.push(ch);
            i += 1;
            continue;
        }
        let prev_is_ident = i > 0 && (chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '_');
        if !prev_is_ident && i + 2 < n {
            let c0 = chars[i].to_ascii_lowercase();
            let c1 = chars[i + 1].to_ascii_lowercase();
            let q = chars[i + 2];
            if ((c0 == 'r' && c1 == 'f') || (c0 == 'f' && c1 == 'r')) && (q == '"' || q == '\'') {
                let is_triple = i + 4 < n && chars[i + 3] == q && chars[i + 4] == q;
                out.push('f');
                if is_triple {
                    out.push(q);
                    out.push(q);
                    out.push(q);
                    i += 5;
                } else {
                    out.push(q);
                    i += 3;
                }
                let mut brace_depth = 0usize;
                let mut inner_str: Option<char> = None;
                let mut inner_esc = false;
                while i < n {
                    let c = chars[i];
                    if brace_depth > 0 {
                        out.push(c);
                        if let Some(iq) = inner_str {
                            if inner_esc {
                                inner_esc = false;
                            } else if c == '\\' {
                                inner_esc = true;
                            } else if c == iq {
                                inner_str = None;
                            }
                        } else if c == '"' || c == '\'' {
                            inner_str = Some(c);
                        } else if c == '{' {
                            brace_depth += 1;
                        } else if c == '}' {
                            brace_depth -= 1;
                        }
                        i += 1;
                        continue;
                    }
                    if is_triple && c == q && i + 2 < n && chars[i + 1] == q && chars[i + 2] == q {
                        out.push(q);
                        out.push(q);
                        out.push(q);
                        i += 3;
                        break;
                    }
                    if !is_triple && c == q {
                        out.push(q);
                        i += 1;
                        break;
                    }
                    if c == '{' {
                        if i + 1 < n && chars[i + 1] == '{' {
                            out.push('{');
                            out.push('{');
                            i += 2;
                        } else {
                            brace_depth = 1;
                            out.push('{');
                            i += 1;
                        }
                    } else if c == '}' && i + 1 < n && chars[i + 1] == '}' {
                        out.push('}');
                        out.push('}');
                        i += 2;
                    } else if c == '\\' {
                        if i + 1 < n && chars[i + 1] == q {
                            out.push('\\');
                            out.push(q);
                            i += 2;
                        } else {
                            out.push('\\');
                            out.push('\\');
                            i += 1;
                        }
                    } else {
                        out.push(c);
                        i += 1;
                    }
                }
                continue;
            }
        }
        if ch == '"' || ch == '\'' {
            let is_triple = i + 2 < n && chars[i + 1] == ch && chars[i + 2] == ch;
            if is_triple {
                out.push(ch);
                out.push(ch);
                out.push(ch);
                i += 3;
                let mut esc = false;
                while i < n {
                    let c = chars[i];
                    out.push(c);
                    if esc {
                        esc = false;
                    } else if c == '\\' {
                        esc = true;
                    } else if c == ch && i + 2 < n && chars[i + 1] == ch && chars[i + 2] == ch {
                        out.push(ch);
                        out.push(ch);
                        i += 3;
                        break;
                    }
                    i += 1;
                }
            } else {
                out.push(ch);
                i += 1;
                let mut esc = false;
                while i < n {
                    let c = chars[i];
                    out.push(c);
                    if esc {
                        esc = false;
                    } else if c == '\\' {
                        esc = true;
                    } else if c == ch {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// 将同作用域直写的 `sc.view(...)` 降归为编译器内部 `__compiled_render` 纯函数。
pub fn lower_direct_d2_views(src: &str) -> String {
    let mut stmts = split_top_level_statements(src);
    if stmts.is_empty() {
        return src.to_owned();
    }

    // 1. 识别所有 `<v> = <sc>.view(...)`
    let mut views: Vec<DirectViewInfo> = Vec::new();
    let mut view_var_to_idx: HashMap<String, usize> = HashMap::new();
    let mut scene_var_to_views: HashMap<String, Vec<usize>> = HashMap::new();
    for st in &stmts {
        if st.assigned_vars.len() == 1 && is_direct_view_decl(&st.raw) {
            let vname = st.assigned_vars[0].clone();
            let sname = extract_view_scene_receiver(&st.raw);
            let idx = views.len();
            view_var_to_idx.insert(vname.clone(), idx);
            if !sname.is_empty() {
                scene_var_to_views
                    .entry(sname.clone())
                    .or_default()
                    .push(idx);
            }
            views.push(DirectViewInfo {
                view_var: vname,
                scene_var: sname,
                decl_stmt_idx: st.index,
                state_vars: Vec::new(),
                state_drivers: Vec::new(),
                shared_state_keys: Vec::new(),
                state_stmt_indices: Vec::new(),
                prim_stmt_indices: Vec::new(),
                prim_vars: HashMap::new(),
                draw_handle_vars: HashMap::new(),
                slice_stmt_indices: Vec::new(),
                hidden_vars: HashSet::new(),
            });
        }
    }

    if views.is_empty() {
        return src.to_owned();
    }

    // 1.5 D8 内置构造器防遮蔽诊断 + 旧版 `v.<图元>(...)` 明确报错
    for st in &stmts {
        if st.raw.trim_start().starts_with("def ") || is_doc_or_timeline_stmt(&st.raw) {
            continue;
        }
        for av in &st.assigned_vars {
            if PURE_GEOM_CONSTRUCTORS.contains(&av.as_str()) {
                let msg = format!(
                    "第 {} 行：变量名 `{av}` 遮蔽了内置几何构造器 `{av}(...)`，请改用其他变量名",
                    st.start_line
                );
                let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
                return format!("fail(\"{escaped}\")\n");
            }
        }
        if let Some((vname, legacy_prim)) =
            find_legacy_view_primitive_call(&st.raw, &view_var_to_idx)
        {
            let suggested = match legacy_prim {
                "cube" => "box",
                "polar" => "polar_curve",
                other => other,
            };
            let msg = format!(
                "第 {} 行：视图不再提供 `{vname}.{legacy_prim}(...)`，请改用纯几何值 `{suggested}(...)` 配合 `{vname}.draw(...)`",
                st.start_line
            );
            let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
            return format!("fail(\"{escaped}\")\n");
        }
    }

    // 2. 按接收者归集 `<sc>.state(...)`、`<v>.state(...)`、`<sc>.sim_ode(...)`、`<sim>.probe(...)` 与 `<v|group>.<primitive>(...)`
    let receiver_to_view: HashMap<String, usize> = view_var_to_idx.clone();
    let mut claimed_by_view: HashMap<usize, usize> = HashMap::new();
    let mut multi_view_stmts: HashSet<usize> = HashSet::new();
    let mut scene_state_vars: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut plan_body_vars: HashSet<String> = HashSet::new();
    let mut plan_scalar_vars: HashSet<String> = HashSet::new();
    let mut plan_state_vars: HashSet<String> = HashSet::new();
    let mut plan_contact_vars: HashSet<String> = HashSet::new();
    let mut plan_probe_vars: HashSet<String> = HashSet::new();
    let mut plan_init_stmts: HashMap<String, usize> = HashMap::new();
    let mut plan_top_level_stmts: HashSet<usize> = HashSet::new();
    let scene_key_map: HashMap<String, usize> = scene_var_to_views
        .keys()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    // 1.5 为所有 `<bvar> = body(...)` 静态注入稳定 `__id="<bvar>"`，确保顶层与动态配置闭包内刚体 ID 严格一致
    for st in &mut stmts {
        if st.assigned_vars.len() == 1 && !st.raw.trim_start().starts_with("def ") {
            let bvar = &st.assigned_vars[0];
            if let Some(eq_pos) = find_top_level_assign_eq(&st.raw) {
                let rhs = st.raw[eq_pos + 1..].trim();
                if rhs.starts_with("body(") && !rhs.contains("__id=") {
                    if let Some(close_rel) = find_matching_paren(&rhs["body(".len()..]) {
                        let open_abs = st.raw[eq_pos + 1..].find("body(").unwrap()
                            + eq_pos
                            + 1
                            + "body(".len();
                        let close_abs = open_abs + close_rel;
                        let inner = st.raw[open_abs..close_abs].trim();
                        let sep = if inner.is_empty() || inner.ends_with(',') {
                            ""
                        } else {
                            ", "
                        };
                        let mut patched = String::with_capacity(st.raw.len() + bvar.len() + 12);
                        patched.push_str(&st.raw[..close_abs]);
                        patched.push_str(sep);
                        patched.push_str(&format!("__id=\"{bvar}\""));
                        patched.push_str(&st.raw[close_abs..]);
                        st.raw = patched;
                    }
                }
            }
        }
    }

    for st in &stmts {
        if views.iter().any(|v| v.decl_stmt_idx == st.index) {
            continue;
        }
        // 统一识别场景级外生输入声明：
        // - 单变量：`x = sc.input(1.0, min=0, max=5, label="...")` 或 `x = sc.input(init=1.0)`
        // - 原生多赋值：`ox, oy = sc.input(2.6), sc.input(0.0)`（支持括号/多行及各自独立 kwargs）
        // - 顶层保留原语句使 `rule.*` 捕获 `SymInputVal`（热更参数槽），同时向该 scene 下各视口注册滑块与 `__s[v]` 绑定。
        if !st.raw.trim_start().starts_with("def ")
            && !is_doc_or_timeline_stmt(&st.raw)
            && contains_input_call_outside_strings(&st.raw)
        {
            match parse_strict_input_decl(
                &st.raw,
                st.start_line,
                &st.assigned_vars,
                &scene_key_map,
                &view_var_to_idx,
                &views,
            ) {
                Ok(parsed) => {
                    if let Some(target_views) = scene_var_to_views.get(&parsed.receiver) {
                        for item in &parsed.items {
                            scene_state_vars
                                .entry(parsed.receiver.clone())
                                .or_default()
                                .push((item.var.clone(), item.init_expr.clone()));
                        }
                        for &vi in target_views {
                            for item in &parsed.items {
                                views[vi]
                                    .state_vars
                                    .push((item.var.clone(), item.init_expr.clone()));
                                views[vi].shared_state_keys.push(item.var.clone());
                                if !item.kwargs.is_empty() {
                                    views[vi].state_drivers.push(StateDriverDecl {
                                        key: item.var.clone(),
                                        kwargs: item.kwargs.clone(),
                                    });
                                }
                            }
                            views[vi].state_stmt_indices.push(st.index);
                        }
                    }
                    plan_top_level_stmts.insert(st.index);
                    continue;
                }
                Err(msg) => {
                    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
                    return format!("fail(\"{escaped}\")\n");
                }
            }
        }
        // 识别 Phase 3 `sc.state(domain.*, ...)`、`rule.contact(...)`、`sc.evolve(...)` 与 Phase 3 `*.measure(...)`
        if !st.raw.trim_start().starts_with("def ") && is_phase3_domain_state_stmt(&st.raw) {
            plan_top_level_stmts.insert(st.index);
            if st.assigned_vars.len() == 1 {
                let var = st.assigned_vars[0].clone();
                plan_state_vars.insert(var.clone());
                if st.raw.contains("domain.bodies(") {
                    plan_body_vars.insert(var.clone());
                    plan_init_stmts.insert(var, st.index);
                } else if st.raw.contains("domain.scalar(") {
                    plan_scalar_vars.insert(var.clone());
                    plan_init_stmts.insert(var, st.index);
                }
            }
            continue;
        }
        if !st.raw.trim_start().starts_with("def ")
            && (st.raw.contains("rule.")
                || st.raw.contains(".evolve(")
                || st.raw.contains("fluid_2d(")
                || st.raw.contains("fluid_3d("))
        {
            plan_top_level_stmts.insert(st.index);
            if st.assigned_vars.len() == 1 && st.raw.contains("rule.contact(") {
                plan_contact_vars.insert(st.assigned_vars[0].clone());
            }
            continue;
        }
        if st.assigned_vars.len() == 1
            && !st.raw.trim_start().starts_with("def ")
            && let Some((recv, _)) = parse_method_call_rhs(&st.raw, "measure")
            && (plan_state_vars.contains(&recv) || plan_contact_vars.contains(&recv))
        {
            plan_probe_vars.insert(st.assigned_vars[0].clone());
            plan_top_level_stmts.insert(st.index);
            continue;
        }
        // 检查是否包含某个直写 view（或其 group 子句柄）的图元调用（直接调用、for/if 块内调用，或将 view 作为参数传入自定义绘制 helper 如 `draw_car(v1, ...)`）
        // 顶层 `def` 函数不在此处按字面接收者吞入，避免形参名与视口变量同名（如 `def draw(v, ...)`）时被误吞。
        let mut matched_views =
            if st.raw.trim_start().starts_with("def ") || is_doc_or_timeline_stmt(&st.raw) {
                Vec::new()
            } else {
                find_referenced_view_primitives(&st.raw, &receiver_to_view)
            };
        if matched_views.is_empty()
            && !is_doc_or_timeline_stmt(&st.raw)
            && !st.raw.trim_start().starts_with("def ")
            && !st.raw.contains(".show(")
            && !st.raw.contains(".hide(")
        {
            matched_views = find_view_arg_helper_calls(&st.raw, &receiver_to_view);
        }
        if matched_views.len() == 1 {
            let vi = matched_views[0];
            views[vi].prim_stmt_indices.push(st.index);
            claimed_by_view.insert(st.index, vi);
            if st.assigned_vars.len() == 1 {
                let var = st.assigned_vars[0].clone();
                let target_id = extract_single_draw_ident(&st.raw, &views[vi].view_var)
                    .unwrap_or_else(|| var.clone());
                views[vi]
                    .draw_handle_vars
                    .insert(var.clone(), target_id.clone());
                views[vi].prim_vars.insert(var, target_id);
            }
        } else if matched_views.len() > 1 {
            // 跨视图共享的 `for` / `if` 语句块（例如同一循环里同步绘制 `v3.polyline(...)` 与 `v2.polyline(...)`）：
            // 按各视图过滤掉其他视图的图元调用后分别归入每个视图渲染闭包。
            for &vi in &matched_views {
                views[vi].prim_stmt_indices.push(st.index);
            }
            claimed_by_view.insert(st.index, matched_views[0]);
            multi_view_stmts.insert(st.index);
        }
    }

    // 已彻底移除旧版 V1 BoardState 路径：所有 sc.view(...) 统一降归为唯一强类型 D2 运行时
    let active_views: HashSet<usize> = (0..views.len()).collect();
    if active_views.is_empty() {
        return src.to_owned();
    }

    // 3. 后向依赖切片：统一收集纯计算赋值、纯点列/条件赋值 for/if 块，以及顶层 def，通过不动点闭合归属
    let mut var_def_stmts: HashMap<String, Vec<usize>> = HashMap::new();
    let mut mutated_only_stmts: HashSet<usize> = HashSet::new();
    for st in &stmts {
        if !claimed_by_view.contains_key(&st.index)
            && !plan_top_level_stmts.contains(&st.index)
            && !views.iter().any(|v| v.decl_stmt_idx == st.index)
            && !is_doc_or_timeline_stmt(&st.raw)
        {
            if let Some((fn_name, _)) = parse_def_header(&st.raw) {
                var_def_stmts.entry(fn_name).or_default().push(st.index);
                continue;
            }
            for v in &st.assigned_vars {
                var_def_stmts.entry(v.clone()).or_default().push(st.index);
            }
            // 纯点列 for/if 变更语句（如 `pts.append(...)`、`vals[i] = ...`）以及 if/else 块内条件赋值
            let mut block_defs = collect_mutated_vars(&st.raw);
            for bv in collect_block_assigned_vars(&st.raw) {
                if !block_defs.contains(&bv) {
                    block_defs.push(bv);
                }
            }
            if !block_defs.is_empty() {
                if st.assigned_vars.is_empty() {
                    mutated_only_stmts.insert(st.index);
                }
                for v in block_defs {
                    let entry = var_def_stmts.entry(v).or_default();
                    if entry.last() != Some(&st.index) {
                        entry.push(st.index);
                    }
                }
            }
        }
    }

    // 统计每个纯计算/def/块语句被哪些 active view 依赖（若变量名已被本 view 的 state 或图元声明遮蔽，则不再向外回溯）
    let mut helper_users: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &vi in &active_views {
        let local_shadowed: HashSet<&str> = views[vi]
            .state_vars
            .iter()
            .map(|(k, _)| k.as_str())
            .chain(views[vi].prim_vars.keys().map(|k| k.as_str()))
            .collect();
        let mut visited_stmts: HashSet<usize> = HashSet::new();
        let mut queue: Vec<(String, usize)> = Vec::new();
        let other_receivers_for_vi: Vec<String> = receiver_to_view
            .iter()
            .filter(|&(_, &owner)| owner != vi)
            .map(|(name, _)| name.clone())
            .collect();
        for &si in views[vi]
            .prim_stmt_indices
            .iter()
            .chain(views[vi].slice_stmt_indices.iter())
        {
            let eff_src = if multi_view_stmts.contains(&si) {
                filter_block_for_view(&stmts[si].raw, &other_receivers_for_vi)
            } else {
                stmts[si].raw.clone()
            };
            for ident in collect_free_identifiers(&eff_src) {
                queue.push((ident, si));
            }
        }
        while let Some((var, use_si)) = queue.pop() {
            if local_shadowed.contains(var.as_str()) {
                continue;
            }
            if let Some(defs) = var_def_stmts.get(&var) {
                // 回溯所有在 use_si 之前的变更/条件赋值语句，直到遇到最近的完整赋值初始化（如 pts = [] / px = 0.0）
                for &def_si in defs.iter().rev() {
                    if def_si >= use_si {
                        continue;
                    }
                    if visited_stmts.insert(def_si) {
                        helper_users.entry(def_si).or_default().insert(vi);
                        for ident in collect_free_identifiers(&stmts[def_si].raw) {
                            queue.push((ident, def_si));
                        }
                    }
                    if !mutated_only_stmts.contains(&def_si) {
                        break;
                    }
                }
            }
        }
    }

    // 收集所有顶层旁白/时间轴语句中引用的标识符（如 `highlight(cardioid)`、`seg.show()`、`link(h1, h2)`）
    let mut top_timeline_idents: HashSet<String> = HashSet::new();
    for st in &stmts {
        if is_doc_or_timeline_stmt(&st.raw) {
            top_timeline_idents.extend(collect_identifiers(&st.raw));
        }
    }

    // 识别顶层纯几何值定义语句（`g = rect(...)` / `g = circle(...).on_drag(...)` 等），建立 `var -> owners` 映射（D4）
    let mut pure_geom_def_stmts: HashMap<String, usize> = HashMap::new();
    for st in &stmts {
        if !claimed_by_view.contains_key(&st.index)
            && !plan_top_level_stmts.contains(&st.index)
            && !views.iter().any(|v| v.decl_stmt_idx == st.index)
            && !is_doc_or_timeline_stmt(&st.raw)
            && !st.raw.trim_start().starts_with("def ")
            && st.assigned_vars.len() == 1
            && is_pure_geom_stmt(&st.raw)
        {
            pure_geom_def_stmts.insert(st.assigned_vars[0].clone(), st.index);
        }
    }
    let mut geom_owners: HashMap<String, Vec<usize>> = HashMap::new();
    for (gvar, &def_si) in &pure_geom_def_stmts {
        if let Some(users) = helper_users.get(&def_si) {
            let mut owners: Vec<usize> = users.iter().copied().collect();
            owners.sort_unstable();
            for &vi in &owners {
                views[vi].prim_vars.insert(gvar.clone(), gvar.clone());
            }
            if !owners.is_empty() {
                geom_owners.insert(gvar.clone(), owners);
            }
        }
    }

    // 任何顶层语句若引用了某 view 的 prim_vars（如 `G = centroid(A, B, C)` 即使暂未传给 v.draw），
    // 也必须归入该 view 的 slice，否则在顶层求值时会报 `Variable A not found`。
    for (si, st) in stmts.iter().enumerate() {
        if claimed_by_view.contains_key(&si)
            || plan_top_level_stmts.contains(&si)
            || st.assigned_vars.is_empty()
        {
            continue;
        }
        let idents = collect_free_identifiers(&st.raw);
        for &vi in &active_views {
            if idents.iter().any(|id| views[vi].prim_vars.contains_key(id)) {
                views[vi].slice_stmt_indices.push(si);
                claimed_by_view.insert(si, vi);
                break;
            }
        }
    }

    // 提前收集物理测量与刚体状态机变量名集，纳入视图切片不动点
    let probe_var_set: HashSet<String> = plan_probe_vars.clone();
    let body_var_set: HashSet<String> = plan_body_vars.clone();

    // 统一不动点传递闭包：支持单视口与多视口共享 sc.state 的衍生变量、探针/刚体衍生变量、def 链、if/else 条件赋值与 for 变更；
    // 同时把被时间轴引用（如 `highlight(g)` / `g.show()`）的纯几何值语句切入对应视图闭包，防止顶层 `__geom_ref` 遮蔽闭包内 `GeomVal`。
    let mut slice_sets: Vec<HashSet<usize>> = views
        .iter()
        .map(|v| v.slice_stmt_indices.iter().copied().collect())
        .collect();
    for &vi in &active_views {
        loop {
            let mut added = false;
            let mut in_view_vars: HashSet<String> = views[vi]
                .state_vars
                .iter()
                .map(|(k, _)| k.clone())
                .chain(views[vi].prim_vars.keys().cloned())
                .chain(probe_var_set.iter().cloned())
                .chain(body_var_set.iter().cloned())
                .chain(plan_scalar_vars.iter().cloned())
                .collect();
            let mut mutated_in_slice: HashSet<String> = HashSet::new();
            for &si in &views[vi].slice_stmt_indices {
                for v in &stmts[si].assigned_vars {
                    in_view_vars.insert(v.clone());
                }
                if let Some((fn_name, _)) = parse_def_header(&stmts[si].raw) {
                    in_view_vars.insert(fn_name);
                }
                for bv in collect_block_assigned_vars(&stmts[si].raw) {
                    in_view_vars.insert(bv.clone());
                    mutated_in_slice.insert(bv);
                }
                for mv in collect_mutated_vars(&stmts[si].raw) {
                    mutated_in_slice.insert(mv);
                }
            }
            for (&def_si, users) in &helper_users {
                if !users.contains(&vi) || slice_sets[vi].contains(&def_si) {
                    continue;
                }
                if plan_top_level_stmts.contains(&def_si) {
                    continue;
                }
                // `x = body(...)` 与 `x = species(...)` 是场景级句柄，必须留在顶层供 sc.body_state / sc.particle_state / measure / 视图共享
                let is_scene_handle_decl =
                    stmts[def_si].raw.split_once('=').is_some_and(|(_, rhs)| {
                        let r = rhs.trim_start();
                        r.starts_with("body(") || r.starts_with("species(")
                    });
                if is_scene_handle_decl {
                    continue;
                }
                let free_idents = collect_free_identifiers(&stmts[def_si].raw);
                let defines_mutated = stmts[def_si]
                    .assigned_vars
                    .iter()
                    .any(|v| mutated_in_slice.contains(v));
                let defines_timeline_geom = stmts[def_si]
                    .assigned_vars
                    .iter()
                    .any(|v| top_timeline_idents.contains(v) && geom_owners.contains_key(v));
                let declared_after_view = def_si > views[vi].decl_stmt_idx;
                if defines_mutated
                    || defines_timeline_geom
                    || declared_after_view
                    || free_idents.iter().any(|id| in_view_vars.contains(id))
                {
                    views[vi].slice_stmt_indices.push(def_si);
                    slice_sets[vi].insert(def_si);
                    claimed_by_view.entry(def_si).or_insert(vi);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }
        views[vi].slice_stmt_indices.sort_unstable();
    }

    // 4. 扫描时间轴语句中的 `<prim_var>.show(...)` / `<prim_var>.hide(...)`，记录需默认隐藏的图元
    let mut prim_owner: HashMap<String, usize> = HashMap::new();
    for (vi, v) in views.iter().enumerate() {
        if active_views.contains(&vi) {
            for pv in v.prim_vars.keys() {
                prim_owner.insert(pv.clone(), vi);
            }
        }
    }

    let mut rewritten_stmts: Vec<Option<String>> = stmts
        .iter()
        .map(|s| {
            // 留在顶层的静态纯几何定义同样注入 `__id="<var>"`，确保 `GeomId` 与 `DrawInstanceId` 人类可读且可供 `drop_target` 绑定
            if s.assigned_vars.len() == 1
                && (pure_geom_def_stmts.get(&s.assigned_vars[0]) == Some(&s.index)
                    || (!s.raw.trim_start().starts_with("def ") && is_pure_geom_stmt(&s.raw)))
            {
                Some(inject_implicit_ids(
                    &s.raw,
                    &[],
                    s.start_line,
                    &HashMap::new(),
                ))
            } else {
                Some(s.raw.clone())
            }
        })
        .collect();
    // 收集全部仅存在于视图/仿真闭包内的局部符号（含传递依赖的局部赋值与 `def` 链），
    // 确保不依赖局部符号的纯顶层常量（如 `piston_w = 0.28`）与纯 `def` 可安全留存顶层供 `body(...)` 等共享
    let mut local_only_vars: HashSet<String> = HashSet::new();
    for v in &views {
        local_only_vars.insert(v.view_var.clone());
        for (k, _) in &v.state_vars {
            local_only_vars.insert(k.clone());
        }
        for k in v.prim_vars.keys() {
            local_only_vars.insert(k.clone());
        }
    }
    for (g, _) in &geom_owners {
        if top_timeline_idents.contains(g) {
            local_only_vars.insert(g.clone());
        }
    }
    for st in &stmts {
        if claimed_by_view.contains_key(&st.index)
            && !st.raw.trim_start().starts_with("def ")
            && !collect_mutated_vars(&st.raw).is_empty()
        {
            for v in &st.assigned_vars {
                local_only_vars.insert(v.clone());
            }
        }
    }
    loop {
        let mut added = false;
        for st in &stmts {
            if !claimed_by_view.contains_key(&st.index) {
                continue;
            }
            let touches_local = collect_free_identifiers(&st.raw)
                .iter()
                .any(|id| local_only_vars.contains(id));
            if !touches_local {
                continue;
            }
            if let Some((fn_name, _)) = parse_def_header(&st.raw) {
                if local_only_vars.insert(fn_name) {
                    added = true;
                }
            } else {
                for v in &st.assigned_vars {
                    if local_only_vars.insert(v.clone()) {
                        added = true;
                    }
                }
            }
        }
        if !added {
            break;
        }
    }
    // 计算被 Phase 3 顶层计划语句（`sc.input`/`sc.state(domain.*)`/`rule.*`/`sc.evolve`/`*.measure`）直接或传递引用的定义语句，
    // 确保这些纯几何/初值常量（如 `baffle`、`ramp`、`floor_wall`、`top`）即使被视图绘制引用也必须保留在顶层。
    // 严格遵守词法先后顺序（仅回溯出现在消费者之前的语句）且不拉取依赖视图局部状态（`local_only_vars`）的语句。
    let mut plan_needed_stmts: HashSet<usize> = plan_top_level_stmts.clone();
    loop {
        let mut needed_idents_max_si: HashMap<String, usize> = HashMap::new();
        for &si in &plan_needed_stmts {
            for id in collect_free_identifiers(&stmts[si].raw) {
                needed_idents_max_si
                    .entry(id)
                    .and_modify(|m| *m = (*m).max(si))
                    .or_insert(si);
            }
        }
        let mut added = false;
        for st in &stmts {
            if plan_needed_stmts.contains(&st.index) {
                continue;
            }
            let defines_needed = st.assigned_vars.iter().any(|v| {
                needed_idents_max_si
                    .get(v)
                    .is_some_and(|&consumer_si| st.index < consumer_si)
            }) || collect_mutated_vars(&st.raw).iter().any(|v| {
                needed_idents_max_si
                    .get(v)
                    .is_some_and(|&consumer_si| st.index < consumer_si)
            }) || parse_def_header(&st.raw).is_some_and(|(fn_name, _)| {
                needed_idents_max_si
                    .get(&fn_name)
                    .is_some_and(|&consumer_si| st.index < consumer_si)
            });
            if defines_needed && plan_needed_stmts.insert(st.index) {
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    for st in &stmts {
        if claimed_by_view.contains_key(&st.index) {
            if plan_needed_stmts.contains(&st.index) {
                continue;
            }
            let is_pure_top_def = st.raw.trim_start().starts_with("def ")
                && !collect_free_identifiers(&st.raw)
                    .iter()
                    .any(|id| local_only_vars.contains(id));
            let is_pure_top_val = !st.assigned_vars.is_empty()
                && collect_mutated_vars(&st.raw).is_empty()
                && !st.assigned_vars.iter().any(|v| {
                    local_only_vars.contains(v)
                        || geom_owners.contains_key(v)
                        || prim_owner.contains_key(v)
                })
                && !collect_free_identifiers(&st.raw).iter().any(|id| {
                    local_only_vars.contains(id)
                        || body_var_set.contains(id)
                        || probe_var_set.contains(id)
                });
            if !is_pure_top_def && !is_pure_top_val {
                rewritten_stmts[st.index] = None;
            }
            continue;
        }
        let mut text = st.raw.clone();
        for (pv, &vi) in &prim_owner {
            let vname = &views[vi].view_var;
            let (next_text, saw_show) = rewrite_show_hide_calls(&text, pv, vname);
            if saw_show {
                views[vi].hidden_vars.insert(pv.clone());
            }
            text = next_text;
        }
        rewritten_stmts[st.index] = Some(text);
    }

    // 编译期遥测只读硬守卫：严格限定在 `.on_drag(...)` 括号范围内禁止引用 `.measure(...)` 变量
    if !probe_var_set.is_empty() {
        for st in &stmts {
            let mut search_from = 0usize;
            while let Some(rel) = st.raw[search_from..].find(".on_drag(") {
                let args_start = search_from + rel + ".on_drag(".len();
                let args_end = find_matching_paren(&st.raw[args_start..])
                    .map(|end| args_start + end)
                    .unwrap_or(st.raw.len());
                let drag_args = &st.raw[args_start..args_end];
                for id in collect_identifiers(drag_args) {
                    if probe_var_set.contains(&id) {
                        let msg = format!(
                            "第 {} 行：探针 `{id}` 严格只读，禁止在 `.on_drag(...)` 中引用或写回状态",
                            st.start_line
                        );
                        let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
                        return format!("fail(\"{escaped}\")\n");
                    }
                }
                search_from = args_end;
            }
        }
    }

    // 为被视图引用的 Phase 3 刚体/标量状态在顶层补一份只读初值别名 `__plan_init_<var>`，供 __render_<v> 传给 __tel
    for (var, &si) in &plan_init_stmts {
        if let Some(Some(existing)) = rewritten_stmts.get_mut(si) {
            existing.push_str(&format!("\n__plan_init_{var} = {var}"));
        }
    }

    // 5. 为每个 active view 生成 `def __render_<v>(<v>, __s, __tel):` 并注入 `state=...` 与 `render=__render_<v>`
    for (vi, v) in views.iter().enumerate() {
        if !active_views.contains(&vi) {
            continue;
        }
        let mut body_indices: Vec<usize> = Vec::new();
        body_indices.extend_from_slice(&v.slice_stmt_indices);
        body_indices.extend_from_slice(&v.prim_stmt_indices);
        body_indices.sort_unstable();

        // 检测本视口是否引用了场景级探针变量、刚体状态机变量或 Phase 3 标量状态变量
        let mut used_probes: Vec<String> = Vec::new();
        let mut used_probe_seen: HashSet<String> = HashSet::new();
        let mut used_bodies: Vec<String> = Vec::new();
        let mut used_body_seen: HashSet<String> = HashSet::new();
        let mut used_plan_scalars: Vec<String> = Vec::new();
        let mut used_plan_scalar_seen: HashSet<String> = HashSet::new();
        for &si in &body_indices {
            for id in collect_identifiers(&stmts[si].raw) {
                if probe_var_set.contains(&id) && used_probe_seen.insert(id.clone()) {
                    used_probes.push(id.clone());
                }
                if body_var_set.contains(&id) && used_body_seen.insert(id.clone()) {
                    used_bodies.push(id.clone());
                }
                if plan_scalar_vars.contains(&id) && used_plan_scalar_seen.insert(id.clone()) {
                    used_plan_scalars.push(id);
                }
            }
        }
        let uses_telemetry =
            !used_probes.is_empty() || !used_bodies.is_empty() || !used_plan_scalars.is_empty();

        let render_fn_name = format!("__render_{}", v.view_var);
        let mut fn_lines = Vec::new();
        fn_lines.push(format!("def {render_fn_name}({}, __s, __tel):", v.view_var));
        for (sv, _) in &v.state_vars {
            fn_lines.push(format!("    {sv} = __s[\"{sv}\"]"));
        }
        for pv in &used_probes {
            fn_lines.push(format!("    {pv} = __tel.probe(\"{pv}\")"));
        }
        for bv in &used_bodies {
            fn_lines.push(format!("    {bv} = __tel.body(\"{bv}\", __plan_init_{bv})"));
        }
        for sv in &used_plan_scalars {
            fn_lines.push(format!(
                "    {sv} = __tel.scalar(\"{sv}\", __plan_init_{sv})"
            ));
        }
        let view_receivers: Vec<String> = receiver_to_view
            .iter()
            .filter(|&(_, &owner)| owner == vi)
            .map(|(name, _)| name.clone())
            .collect();
        let other_receivers: Vec<String> = receiver_to_view
            .iter()
            .filter(|&(_, &owner)| owner != vi)
            .map(|(name, _)| name.clone())
            .collect();

        // 计算对 state_vars 与 __telemetry 的前向响应式污染集：与 state/telemetry 无关的纯静态图元语句包裹为按槽缓存，
        // 编译期语句级细粒度依赖分析（覆盖 0 依赖静态图元 + 严格子集状态依赖图元）：
        // 拖拽某控制点（如 P）时，仅依赖其他状态键（如 a / b）的曲线与辅助列表推导直接 O(1) 复放。
        // 凡直接或间接依赖探针的语句携带哨兵 `"__telemetry"`，严禁进入 `__replay_cached`。
        let prim_set: HashSet<usize> = v.prim_stmt_indices.iter().copied().collect();
        let mut var_deps: HashMap<String, std::collections::BTreeSet<String>> = HashMap::new();
        for (k, _) in &v.state_vars {
            let mut s = std::collections::BTreeSet::new();
            s.insert(k.clone());
            var_deps.insert(k.clone(), s);
        }
        for pv in &used_probes {
            let mut s = std::collections::BTreeSet::new();
            s.insert("__telemetry".to_owned());
            var_deps.insert(pv.clone(), s);
        }
        for bv in &used_bodies {
            let mut s = std::collections::BTreeSet::new();
            s.insert("__telemetry".to_owned());
            var_deps.insert(bv.clone(), s);
        }
        for sv in &used_plan_scalars {
            let mut s = std::collections::BTreeSet::new();
            s.insert("__telemetry".to_owned());
            var_deps.insert(sv.clone(), s);
        }
        loop {
            let mut changed = false;
            for &si in &body_indices {
                let idents = collect_free_identifiers(&stmts[si].raw);
                let mut stmt_deps = std::collections::BTreeSet::new();
                for id in &idents {
                    if let Some(ds) = var_deps.get(id) {
                        stmt_deps.extend(ds.iter().cloned());
                    }
                }
                if !stmt_deps.is_empty() {
                    let mut targets: Vec<String> = stmts[si].assigned_vars.clone();
                    if let Some((fn_name, _)) = parse_def_header(&stmts[si].raw) {
                        targets.push(fn_name);
                    }
                    targets.extend(collect_mutated_vars(&stmts[si].raw));
                    targets.extend(collect_block_assigned_vars(&stmts[si].raw));
                    for av in targets {
                        let entry = var_deps.entry(av).or_default();
                        for d in &stmt_deps {
                            if entry.insert(d.clone()) {
                                changed = true;
                            }
                        }
                    }
                    // 若动态语句调用了某个 group 接收者（如 g.point((b, 0))），把依赖传播给该 group
                    for recv in &view_receivers {
                        if recv != &v.view_var && idents.iter().any(|id| id == recv) {
                            let entry = var_deps.entry(recv.clone()).or_default();
                            for d in &stmt_deps {
                                if entry.insert(d.clone()) {
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // 记录每个局部变量在 body_indices 中的所有引用站点（用于判断哪些纯计算语句可与紧邻图元打包缓存）
        let mut var_users: HashMap<String, HashSet<usize>> = HashMap::new();
        for &si in &body_indices {
            let assigned: HashSet<&String> = stmts[si].assigned_vars.iter().collect();
            for id in collect_identifiers(&stmts[si].raw) {
                if !assigned.contains(&id) {
                    var_users.entry(id).or_default().insert(si);
                }
            }
        }

        // 决定哪些连续语句块可以打包进 `__replay_cached(slot, deps_csv)`
        // 规则：
        // 1. 目标图元语句在 prim_set 中、不依赖 __slice__、不调用子 group 接收者、其赋值变量不被其他语句引用；
        // 2. 依赖键集合为空（静态）或为全部 state_vars 的真子集（部分状态依赖）；
        // 3. 若紧邻前置语句是纯计算赋值（非 prim / 非 slice / 不含 view 接收者）且其赋值变量仅被本缓存块使用，则一并打包跳过。
        let mut emit_groups: Vec<(Option<(String, String)>, Vec<usize>)> = Vec::new();
        let mut i = 0;
        while i < body_indices.len() {
            let si = body_indices[i];
            let stmt = &stmts[si];
            let idents = collect_identifiers(&stmt.raw);
            let mut stmt_deps = std::collections::BTreeSet::new();
            for id in &idents {
                if let Some(ds) = var_deps.get(id) {
                    stmt_deps.extend(ds.iter().cloned());
                }
            }
            let touches_child_group = idents
                .iter()
                .any(|id| id != &v.view_var && view_receivers.contains(id));
            let assigned_escaped = stmt.assigned_vars.iter().any(|av| {
                receiver_to_view.contains_key(av)
                    || var_users
                        .get(av)
                        .is_some_and(|users| users.iter().any(|&u| u != si))
            });
            let is_cacheable = prim_set.contains(&si)
                && !touches_child_group
                && !assigned_escaped
                && !stmt_deps.contains("__telemetry")
                && (stmt_deps.is_empty() || stmt_deps.len() < v.state_vars.len());

            if is_cacheable {
                let mut block = vec![si];
                let mut block_set: HashSet<usize> = HashSet::from([si]);
                // 向前回溯吸收仅被当前缓存块消费的纯辅助计算语句（如 `parabola = [...]`）
                while let Some((None, prev_stmts)) = emit_groups.last()
                    && prev_stmts.len() == 1
                {
                    let psi = prev_stmts[0];
                    let pstmt = &stmts[psi];
                    let pidents = collect_identifiers(&pstmt.raw);
                    let is_pure_local_helper = !prim_set.contains(&psi)
                        && !pstmt.assigned_vars.is_empty()
                        && !pidents.iter().any(|id| view_receivers.contains(id))
                        && pstmt.assigned_vars.iter().all(|av| {
                            !receiver_to_view.contains_key(av)
                                && var_users.get(av).is_some_and(|users| {
                                    !users.is_empty() && users.iter().all(|u| block_set.contains(u))
                                })
                        });
                    if !is_pure_local_helper {
                        break;
                    }
                    emit_groups.pop();
                    block.insert(0, psi);
                    block_set.insert(psi);
                }
                let deps_csv = stmt_deps.into_iter().collect::<Vec<_>>().join(",");
                emit_groups.push((Some((format!("s{si}"), deps_csv)), block));
            } else {
                emit_groups.push((None, vec![si]));
            }
            i += 1;
        }

        for (cache_meta, group_stmts) in emit_groups {
            if let Some((slot, deps_csv)) = cache_meta {
                fn_lines.push(format!(
                    "    if not {}.__replay_cached(\"{slot}\", \"{deps_csv}\"):",
                    v.view_var
                ));
                for si in group_stmts {
                    let eff_raw = if multi_view_stmts.contains(&si) {
                        filter_block_for_view(&stmts[si].raw, &other_receivers)
                    } else {
                        stmts[si].raw.clone()
                    };
                    let with_id = inject_implicit_ids(
                        &eff_raw,
                        &view_receivers,
                        stmts[si].start_line,
                        &var_deps,
                    );
                    for line in with_id.lines() {
                        if line.trim().is_empty() {
                            fn_lines.push(String::new());
                        } else {
                            fn_lines.push(format!("        {line}"));
                        }
                    }
                }
                fn_lines.push(format!(
                    "        {}.__commit_cached(\"{slot}\")",
                    v.view_var
                ));
            } else {
                for si in group_stmts {
                    let eff_raw = if multi_view_stmts.contains(&si) {
                        filter_block_for_view(&stmts[si].raw, &other_receivers)
                    } else {
                        stmts[si].raw.clone()
                    };
                    let with_id = inject_implicit_ids(
                        &eff_raw,
                        &view_receivers,
                        stmts[si].start_line,
                        &var_deps,
                    );
                    for line in with_id.lines() {
                        if line.trim().is_empty() {
                            fn_lines.push(String::new());
                        } else {
                            fn_lines.push(format!("    {line}"));
                        }
                    }
                }
            }
        }
        if fn_lines.len() == 1 {
            fn_lines.push("    pass".to_owned());
        }

        // 构造初始 state 字典（含自动推导的 __hidden_<var>: True）
        let mut state_entries: Vec<String> = v
            .state_vars
            .iter()
            .map(|(k, expr)| format!("\"{k}\": {expr}"))
            .collect();
        let mut hidden_sorted: Vec<&String> = v.hidden_vars.iter().collect();
        hidden_sorted.sort();
        for hv in hidden_sorted {
            state_entries.push(format!("\"__hidden_{hv}\": True"));
        }
        let state_dict = format!("{{{}}}", state_entries.join(", "));
        let shared_list = format!(
            "[{}]",
            v.shared_state_keys
                .iter()
                .map(|k| format!("\"{k}\""))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let drivers_list = format!(
            "[{}]",
            v.state_drivers
                .iter()
                .map(|d| {
                    let mut fields = vec![format!("\"key\": \"{}\"", d.key)];
                    for (k, val) in &d.kwargs {
                        fields.push(format!("\"{k}\": {val}"));
                    }
                    format!("{{{}}}", fields.join(", "))
                })
                .collect::<Vec<_>>()
                .join(", ")
        );
        let orig_decl = &stmts[v.decl_stmt_idx].raw;
        let patched_decl = inject_view_state_and_render(
            orig_decl,
            &state_dict,
            &shared_list,
            &drivers_list,
            &render_fn_name,
            uses_telemetry,
        );
        // 预先统计需要顶层导出的 D4 引用：
        // - 单屏 `h = v.draw(...)` 句柄 -> 在该视口声明后导出 `h = v.__node("<id>")`
        // - 纯几何变量 `g` 被时间轴引用 -> 在最后一个绘制它的视口声明后导出 `g = __geom_ref("g", v1.__node("g"), ...)`
        let mut exported_refs: Vec<String> = Vec::new();
        let mut top_idents_after: HashSet<String> = HashSet::new();
        for (si, maybe_raw) in rewritten_stmts.iter().enumerate() {
            if si > v.decl_stmt_idx
                && let Some(raw_text) = maybe_raw
            {
                top_idents_after.extend(collect_identifiers(raw_text));
            }
        }
        let mut handle_pairs: Vec<(&String, &String)> = v.draw_handle_vars.iter().collect();
        handle_pairs.sort_by(|a, b| a.0.cmp(b.0));
        for (var_name, node_id) in handle_pairs {
            if top_idents_after.contains(var_name) {
                exported_refs.push(format!("{var_name} = {}.__node(\"{node_id}\")", v.view_var));
            }
        }
        let mut geom_pairs: Vec<(&String, &Vec<usize>)> = geom_owners.iter().collect();
        geom_pairs.sort_by(|a, b| a.0.cmp(b.0));
        for (gvar, owners) in geom_pairs {
            if top_timeline_idents.contains(gvar)
                && owners.iter().map(|&oi| views[oi].decl_stmt_idx).max() == Some(v.decl_stmt_idx)
            {
                let parts: Vec<String> = owners
                    .iter()
                    .map(|&oi| format!("{}.__node(\"{gvar}\")", views[oi].view_var))
                    .collect();
                exported_refs.push(format!(
                    "{gvar} = __geom_ref(\"{gvar}\", {})",
                    parts.join(", ")
                ));
            }
        }
        let decl_block = if exported_refs.is_empty() {
            format!("{}\n{}", fn_lines.join("\n"), patched_decl)
        } else {
            format!(
                "{}\n{}\n{}",
                fn_lines.join("\n"),
                patched_decl,
                exported_refs.join("\n")
            )
        };
        rewritten_stmts[v.decl_stmt_idx] = Some(decl_block);
    }

    rewritten_stmts
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("\n")
}

fn split_top_level_statements(src: &str) -> Vec<TopStmt> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            out.push(TopStmt {
                index: out.len(),
                start_line: (i + 1) as u32,
                raw: line.to_owned(),
                assigned_vars: Vec::new(),
            });
            i += 1;
            continue;
        }
        let start = i;
        let mut buf = String::from(line);
        let mut in_triple: Option<char> = None;
        let mut depth = bracket_delta_with_triple(line, &mut in_triple);
        let mut cont = line.trim_end().ends_with('\\');
        i += 1;
        while i < lines.len() && (depth > 0 || cont || in_triple.is_some()) {
            buf.push('\n');
            buf.push_str(lines[i]);
            depth += bracket_delta_with_triple(lines[i], &mut in_triple);
            cont = in_triple.is_none() && lines[i].trim_end().ends_with('\\');
            i += 1;
        }
        // 如果是块头（for / if / def），继续收集缩进体
        if buf.trim_end().ends_with(':') {
            while i < lines.len() {
                let next = lines[i];
                let nt = next.trim();
                if nt.is_empty() || next.starts_with(' ') || next.starts_with('\t') {
                    buf.push('\n');
                    buf.push_str(next);
                    i += 1;
                } else if nt.starts_with("elif ") || nt.starts_with("else:") {
                    buf.push('\n');
                    buf.push_str(next);
                    i += 1;
                } else {
                    break;
                }
            }
        }
        let assigned_vars = parse_lhs_assigned_vars(&buf);
        out.push(TopStmt {
            index: out.len(),
            start_line: (start + 1) as u32,
            raw: buf,
            assigned_vars,
        });
    }
    out
}

fn bracket_delta_with_triple(line: &str, in_triple: &mut Option<char>) -> i32 {
    let mut d = 0i32;
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut idx = 0usize;
    while idx < n {
        let ch = chars[idx];
        if let Some(tq) = *in_triple {
            if escaped {
                escaped = false;
                idx += 1;
            } else if ch == '\\' {
                escaped = true;
                idx += 1;
            } else if ch == tq && idx + 2 < n && chars[idx + 1] == tq && chars[idx + 2] == tq {
                *in_triple = None;
                idx += 3;
            } else {
                idx += 1;
            }
            continue;
        }
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            idx += 1;
            continue;
        }
        match ch {
            '"' | '\'' => {
                if idx + 2 < n && chars[idx + 1] == ch && chars[idx + 2] == ch {
                    *in_triple = Some(ch);
                    idx += 3;
                    continue;
                }
                in_str = Some(ch);
            }
            '#' => break,
            '(' | '[' | '{' => d += 1,
            ')' | ']' | '}' => d -= 1,
            _ => {}
        }
        idx += 1;
    }
    d
}

fn find_top_level_assign_eq(stmt: &str) -> Option<usize> {
    let bytes = stmt.as_bytes();
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut in_comment = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_comment {
            if b == b'\n' {
                in_comment = false;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'#' => in_comment = true,
            b'"' | b'\'' => in_str = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = i.checked_sub(1).map(|p| bytes[p]);
                let next = bytes.get(i + 1).copied();
                if !matches!(
                    prev,
                    Some(b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/')
                ) && next != Some(b'=')
                {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn strip_matching_outer_parens(s: &str) -> &str {
    let t = s.trim();
    let bytes = t.as_bytes();
    if bytes.len() < 2 {
        return t;
    }
    let (open, close) = match (bytes[0], bytes[bytes.len() - 1]) {
        (b'(', b')') => (b'(', b')'),
        (b'[', b']') => (b'[', b']'),
        _ => return t,
    };
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = Some(b),
            x if x == open => depth += 1,
            x if x == close => {
                depth -= 1;
                if depth == 0 && i + 1 < bytes.len() {
                    return t;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if depth == 0 {
        t[1..t.len() - 1].trim()
    } else {
        t
    }
}

fn parse_lhs_assigned_vars(stmt: &str) -> Vec<String> {
    let first = stmt.lines().next().unwrap_or("").trim();
    if first.starts_with("def ")
        || first.starts_with("for ")
        || first.starts_with("if ")
        || first.starts_with('#')
    {
        return Vec::new();
    }
    let Some(pos) = find_top_level_assign_eq(stmt) else {
        return Vec::new();
    };
    let lhs = strip_matching_outer_parens(stmt[..pos].trim());
    let mut vars = Vec::new();
    for part in lhs.split(',') {
        let name = part.trim();
        if name.is_empty() {
            continue;
        }
        if is_valid_ident(name) {
            vars.push(name.to_owned());
        } else {
            return Vec::new();
        }
    }
    vars
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_direct_view_decl(raw: &str) -> bool {
    let Some((_, rhs)) = raw.split_once('=') else {
        return false;
    };
    let rhs = rhs.trim_start();
    if let Some(dot) = rhs.find(".view(") {
        is_valid_ident(rhs[..dot].trim())
    } else {
        false
    }
}

struct ParsedStateItem {
    var: String,
    init_expr: String,
    kwargs: Vec<(String, String)>,
}

struct ParsedStateDecl {
    receiver: String,
    items: Vec<ParsedStateItem>,
}

fn contains_input_call_outside_strings(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut in_str: Option<u8> = None;
    let mut in_triple: Option<u8> = None;
    let mut in_comment = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_comment {
            if b == b'\n' {
                in_comment = false;
            }
            i += 1;
            continue;
        }
        if let Some(tq) = in_triple {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == tq && i + 2 < bytes.len() && bytes[i + 1] == tq && bytes[i + 2] == tq {
                in_triple = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(q) = in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'#' => in_comment = true,
            b'"' | b'\'' => {
                if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                    in_triple = Some(b);
                    i += 3;
                    continue;
                }
                in_str = Some(b);
            }
            b'.' if raw[i..].starts_with(".input(") => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// 剥离字符串外部的 `# ...` 行注释，保留换行与字符串字面量原样。
fn strip_comments_outside_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_str: Option<char> = None;
    let mut in_comment = false;
    let mut escaped = false;
    for ch in s.chars() {
        if in_comment {
            if ch == '\n' {
                in_comment = false;
                out.push('\n');
            }
            continue;
        }
        if let Some(q) = in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        if ch == '#' {
            in_comment = true;
            continue;
        }
        if ch == '"' || ch == '\'' {
            in_str = Some(ch);
        }
        out.push(ch);
    }
    out
}

fn parse_single_input_call(item: &str) -> Result<(String, String, Vec<(String, String)>), String> {
    let t = item.trim();
    let Some(dot) = t.find(".input(") else {
        return Err("禁止在同一赋值语句中混写 .input() 与普通表达式，请拆分为独立语句".to_owned());
    };
    let recv = t[..dot].trim();
    if !is_valid_ident(recv) {
        return Err(format!("非法的 .input() 接收者 `{recv}`"));
    }
    let Some(inner) = t[dot + ".input(".len()..].strip_suffix(')') else {
        return Err("非法的 .input() 调用语法".to_owned());
    };
    let mut positional = Vec::new();
    let mut kwargs = Vec::new();
    for arg in split_top_level_commas(inner) {
        if arg.trim().is_empty() {
            continue;
        }
        if let Some((k, v)) = split_top_level_kwarg(&arg) {
            kwargs.push((k, v));
        } else {
            positional.push(arg);
        }
    }
    let init_kw_idx = kwargs.iter().position(|(k, _)| k == "init");
    let init_expr = match (positional.len(), init_kw_idx) {
        (1, None) => positional.remove(0),
        (0, Some(idx)) => kwargs.remove(idx).1,
        (n, _) if n > 1 => {
            return Err(
                "sc.input(init, ...) 仅声明单个输入，不支持多位置参数；请改写为 a, b = sc.input(...), sc.input(...)"
                    .to_owned(),
            );
        }
        _ => {
            return Err(
                ".input(init, ...) 必须且只能提供 1 个初值（位置首参或 init=...）".to_owned(),
            );
        }
    };
    for (k, _) in &kwargs {
        if matches!(k.as_str(), "label" | "options" | "unit") {
            return Err(format!(
                "sc.input(...) 不再接受顶层 `{k}=...`，请使用 `ui=slider(...)/toggle(...)/choice(...)` 显式声明外置控件"
            ));
        }
    }
    Ok((recv.to_owned(), init_expr, kwargs))
}

fn parse_strict_input_decl(
    raw: &str,
    line: u32,
    assigned_vars: &[String],
    scene_receivers: &HashMap<String, usize>,
    view_receivers: &HashMap<String, usize>,
    views: &[DirectViewInfo],
) -> Result<ParsedStateDecl, String> {
    let Some(eq_pos) = find_top_level_assign_eq(raw) else {
        return Err(format!(
            "第 {line} 行：不再支持无赋值 sc.input(k=v)，请改用显式单值赋值（如 x = sc.input(2.0)）"
        ));
    };
    if assigned_vars.is_empty() {
        return Err(format!(
            "第 {line} 行：.input() 左侧必须为合法标识符或标识符元组"
        ));
    }
    let rhs_no_comments = strip_comments_outside_strings(&raw[eq_pos + 1..]);
    let rhs = strip_matching_outer_parens(rhs_no_comments.trim());
    let rhs_items: Vec<String> = split_top_level_commas(rhs)
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect();
    if rhs_items.len() == 1 && assigned_vars.len() > 1 {
        return Err(format!(
            "第 {line} 行：.input(init, ...) 仅声明单个输入，不再支持 `a, b = sc.input(1, 2)`；请改写为 `a, b = sc.input(1), sc.input(2)`"
        ));
    }
    if rhs_items.len() != assigned_vars.len() {
        return Err(format!(
            "第 {line} 行：.input() 左侧变量数({})与右侧调用数({})不一致",
            assigned_vars.len(),
            rhs_items.len()
        ));
    }
    let mut first_recv: Option<String> = None;
    let mut items = Vec::with_capacity(assigned_vars.len());
    for (var, item_src) in assigned_vars.iter().zip(rhs_items.iter()) {
        let (recv, init_expr, kwargs) =
            parse_single_input_call(item_src).map_err(|e| format!("第 {line} 行：{e}"))?;
        if let Some(&vi) = view_receivers.get(&recv) {
            let sc_name = if views[vi].scene_var.is_empty() {
                "sc"
            } else {
                views[vi].scene_var.as_str()
            };
            return Err(format!(
                "第 {line} 行：输入声明统一挂在 scene 上，请将 `{recv}.input(...)` 改写为 `{sc_name}.input(...)`"
            ));
        }
        if !scene_receivers.contains_key(&recv) {
            return Err(format!(
                "第 {line} 行：未知的 .input() 接收者 `{recv}`（应为已声明的 scene 变量）"
            ));
        }
        match &first_recv {
            Some(prev) if prev != &recv => {
                return Err(format!(
                    "第 {line} 行：禁止在同一赋值语句中跨接收者混写 `{prev}.input(...)` 与 `{recv}.input(...)`，请拆分为独立语句"
                ));
            }
            None => first_recv = Some(recv),
            _ => {}
        }
        items.push(ParsedStateItem {
            var: var.clone(),
            init_expr,
            kwargs,
        });
    }
    Ok(ParsedStateDecl {
        receiver: first_recv.unwrap(),
        items,
    })
}

/// 仅拆分顶层 `ident=expr` 关键字参数（不误拆比较运算 `==`/`!=`/`<=`/`>=` 或括号内部）。
fn split_top_level_kwarg(item: &str) -> Option<(String, String)> {
    let bytes = item.as_bytes();
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                in_str = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b'=' if depth == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = bytes.get(i + 1).copied().unwrap_or(0);
                if matches!(prev, b'=' | b'!' | b'<' | b'>') || next == b'=' {
                    return None;
                }
                let k = item[..i].trim();
                let v = item[i + 1..].trim();
                if !k.is_empty()
                    && !v.is_empty()
                    && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    return Some((k.to_owned(), v.to_owned()));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    let mut in_lambda_params = false;
    let bytes = s.as_bytes();
    let is_ident_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        if depth == 0
            && !in_lambda_params
            && ch == 'l'
            && s[idx..].starts_with("lambda")
            && (idx == 0 || !is_ident_byte(bytes[idx - 1]))
            && (idx + 6 >= bytes.len() || !is_ident_byte(bytes[idx + 6]))
        {
            in_lambda_params = true;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 && in_lambda_params => {
                in_lambda_params = false;
            }
            ',' if depth == 0 && !in_lambda_params => {
                let part = s[start..idx].trim();
                if !part.is_empty() {
                    out.push(part.to_owned());
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

fn find_referenced_view_primitives(raw: &str, view_vars: &HashMap<String, usize>) -> Vec<usize> {
    let mut found = HashSet::new();
    for (vname, &vi) in view_vars {
        for prim in VIEW_PRIMITIVES {
            let pat = format!("{vname}.{prim}(");
            if raw.contains(&pat) {
                found.insert(vi);
            }
        }
    }
    let mut out: Vec<usize> = found.into_iter().collect();
    out.sort_unstable();
    out
}

/// 识别将单个视口句柄作为参数传入自定义绘制 helper 的调用（例如 `draw_car(v1, cx, cy)`）。
fn find_view_arg_helper_calls(raw: &str, view_vars: &HashMap<String, usize>) -> Vec<usize> {
    let trimmed = raw.trim();
    // 排除纯赋值/控制语句以外的非调用表达式（如无括号），只匹配包含函数调用 `(` 的语句
    if !trimmed.contains('(') {
        return Vec::new();
    }
    let mut found = HashSet::new();
    for ident in collect_identifiers(raw) {
        if let Some(&vi) = view_vars.get(&ident) {
            found.insert(vi);
        }
    }
    let mut out: Vec<usize> = found.into_iter().collect();
    out.sort_unstable();
    out
}

/// 解析顶层 `def fn_name(a, b=1, ...):` 的函数名与形参集合（支持多行参数签名）。
fn parse_def_header(raw: &str) -> Option<(String, HashSet<String>)> {
    let trimmed = raw.trim_start();
    let rest = trimmed.strip_prefix("def ")?;
    let (name, after_open) = rest.split_once('(')?;
    let fn_name = name.trim();
    if !is_valid_ident(fn_name) {
        return None;
    }
    let close_idx = find_matching_paren(after_open)?;
    let params_str = &after_open[..close_idx];
    let mut params = HashSet::new();
    for part in split_top_level_commas(params_str) {
        let p = part
            .split('=')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches('*');
        if is_valid_ident(p) {
            params.insert(p.to_owned());
        }
    }
    Some((fn_name.to_owned(), params))
}

/// 收集 `def` 函数体内部本地赋值和 `for` 循环绑定的局部变量名，防止与外部视口 `state` 重名误捕。
fn collect_def_local_vars(raw: &str) -> HashSet<String> {
    let mut locals = HashSet::new();
    let body = if let Some(rest) = raw.trim_start().strip_prefix("def ")
        && let Some((_, after_open)) = rest.split_once('(')
        && let Some(close_idx) = find_matching_paren(after_open)
        && let Some(colon_rel) = after_open[close_idx..].find(':')
    {
        &after_open[close_idx + colon_rel + 1..]
    } else {
        raw
    };
    for line in body.lines() {
        let l = line.trim();
        for v in parse_lhs_assigned_vars(l) {
            locals.insert(v);
        }
        if let Some(rest) = l.strip_prefix("for ")
            && let Some((vars_part, _)) = rest.split_once(" in ")
        {
            for part in vars_part.split(',') {
                let name = part.trim().trim_matches(|c| c == '(' || c == ')');
                if is_valid_ident(name) {
                    locals.insert(name.to_owned());
                }
            }
        }
    }
    locals
}

/// 收集行内推导式（`for x in ...`）与 `lambda x, y=1: ...` 绑定的局部标识符。
fn collect_inline_binders(raw: &str) -> HashSet<String> {
    let mut binders = HashSet::new();
    let mut rest = raw;
    while let Some(pos) = rest.find("for ") {
        let before_ok = pos == 0
            || !rest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && rest.as_bytes()[pos - 1] != b'_';
        let after = &rest[pos + 4..];
        if before_ok && let Some((vars_part, _)) = after.split_once(" in ") {
            if !vars_part.contains('\n') && !vars_part.contains(':') {
                for part in vars_part.split(',') {
                    let name = part.trim().trim_matches(|c| c == '(' || c == ')');
                    if is_valid_ident(name) {
                        binders.insert(name.to_owned());
                    }
                }
            }
        }
        rest = after;
    }
    let mut lrest = raw;
    while let Some(pos) = lrest.find("lambda") {
        let before_ok = pos == 0
            || !lrest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && lrest.as_bytes()[pos - 1] != b'_';
        let after = &lrest[pos + 6..];
        let after_ok = after
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_whitespace() || *b == b':');
        if before_ok
            && after_ok
            && let Some((params_part, _)) = after.split_once(':')
        {
            if !params_part.contains('\n') {
                for part in split_top_level_commas(params_part) {
                    let p = part
                        .split('=')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .trim_start_matches('*');
                    if is_valid_ident(p) {
                        binders.insert(p.to_owned());
                    }
                }
            }
        }
        lrest = after;
    }
    binders
}

/// 收集语句的自由标识符：自动排除行内推导/lambda 绑定变量，以及 `def` 的函数名、形参与局部变量。
fn collect_free_identifiers(raw: &str) -> Vec<String> {
    let idents = collect_identifiers(raw);
    let mut bound = collect_inline_binders(raw);
    if let Some((fn_name, params)) = parse_def_header(raw) {
        bound.insert(fn_name);
        bound.extend(params);
        bound.extend(collect_def_local_vars(raw));
    }
    idents
        .into_iter()
        .filter(|id| !bound.contains(id))
        .collect()
}

/// 收集 `for` / `if` 语句块内缩进赋值的变量名（如 `if mode > 0: px = 2.0 else: px = -2.0`）。
fn collect_block_assigned_vars(raw: &str) -> Vec<String> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with("for ") && !trimmed.starts_with("if ") {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for line in raw.lines().skip(1) {
        let l = line.trim();
        for v in parse_lhs_assigned_vars(l) {
            if seen.insert(v.clone()) {
                out.push(v);
            }
        }
    }
    out
}

/// 收集顶层语句或 `for` / `if` 块内通过 `.append(` / `.extend(` / `.insert(` / `+=`/`-=`/`*=`/`/=` / 下标赋值 `a[i] = ...` 变更的外部变量名。
fn collect_mutated_vars(raw: &str) -> Vec<String> {
    let trimmed = raw.trim_start();
    if trimmed.starts_with("def ") {
        return Vec::new();
    }
    let is_block = trimmed.starts_with("for ") || trimmed.starts_with("if ");
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_base = |lhs: &str| {
        let base = lhs.trim().split('[').next().unwrap_or("").trim();
        if is_valid_ident(base) && seen.insert(base.to_owned()) {
            out.push(base.to_owned());
        }
    };
    let lines: Vec<&str> = if is_block {
        raw.lines().skip(1).collect()
    } else {
        raw.lines().collect()
    };
    for line in lines {
        let l = line.trim();
        for suffix in [".append(", ".extend(", ".insert("] {
            if let Some((lhs, _)) = l.split_once(suffix) {
                push_base(lhs);
            }
        }
        for op in ["+=", "-=", "*=", "/="] {
            if let Some((lhs, _)) = l.split_once(op) {
                push_base(lhs);
            }
        }
        if let Some((lhs, rhs)) = l.split_once('=')
            && !rhs.starts_with('=')
            && !lhs.ends_with(|c| matches!(c, '!' | '<' | '>' | '+' | '-' | '*' | '/'))
            && lhs.contains('[')
        {
            push_base(lhs);
        }
    }
    out
}

fn is_phase3_domain_state_stmt(raw: &str) -> bool {
    let mut rest = raw;
    while let Some(pos) = rest.find(".state(") {
        let after = rest[pos + ".state(".len()..].trim_start();
        if after.starts_with("domain.") {
            return true;
        }
        rest = &rest[pos + ".state(".len()..];
    }
    false
}

fn is_doc_or_timeline_stmt(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    for op in TIMELINE_OR_DOC_OPS {
        if trimmed.starts_with(&format!("{op}(")) {
            return true;
        }
    }
    if let Some((_, rhs)) = trimmed.split_once('=') {
        let rt = rhs.trim_start();
        for op in TIMELINE_OR_DOC_OPS {
            if rt.starts_with(&format!("{op}(")) {
                return true;
            }
        }
    }
    false
}

fn collect_identifiers(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str: Option<(char, bool)> = None;
    let mut fstr_brace_depth = 0usize;
    let mut escaped = false;
    let mut after_dot = false;
    let flush = |cur: &mut String, out: &mut Vec<String>, after_dot: &mut bool| {
        if !cur.is_empty() {
            let ident = std::mem::take(cur);
            if !*after_dot {
                out.push(ident);
            }
        }
        *after_dot = false;
    };
    for ch in raw.chars() {
        if let Some((q, is_fstr)) = in_str {
            if fstr_brace_depth > 0 {
                if ch == '{' {
                    fstr_brace_depth += 1;
                    flush(&mut cur, &mut out, &mut after_dot);
                } else if ch == '}' {
                    flush(&mut cur, &mut out, &mut after_dot);
                    fstr_brace_depth -= 1;
                } else if ch.is_ascii_alphanumeric() || ch == '_' {
                    if cur.is_empty() && ch.is_ascii_digit() {
                        after_dot = false;
                        continue;
                    }
                    cur.push(ch);
                } else {
                    flush(&mut cur, &mut out, &mut after_dot);
                    if ch == '.' {
                        after_dot = true;
                    }
                }
                continue;
            }
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if is_fstr && ch == '{' {
                fstr_brace_depth = 1;
                after_dot = false;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        if ch == '"' || ch == '\'' {
            let is_fstr = !after_dot
                && matches!(
                    cur.as_str(),
                    "f" | "F" | "rf" | "fr" | "RF" | "FR" | "rF" | "Rf" | "fR" | "Fr"
                );
            if !cur.is_empty() {
                if !is_fstr {
                    flush(&mut cur, &mut out, &mut after_dot);
                } else {
                    cur.clear();
                    after_dot = false;
                }
            } else {
                after_dot = false;
            }
            in_str = Some((ch, is_fstr));
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if cur.is_empty() && ch.is_ascii_digit() {
                after_dot = false;
                continue;
            }
            cur.push(ch);
        } else {
            flush(&mut cur, &mut out, &mut after_dot);
            if ch == '.' {
                after_dot = true;
            }
        }
    }
    flush(&mut cur, &mut out, &mut after_dot);
    out
}

fn rewrite_show_hide_calls(src: &str, prim_var: &str, view_var: &str) -> (String, bool) {
    let mut out = src.to_owned();
    let mut saw_show = false;
    for (method, hidden_bool) in [("show", "False"), ("hide", "True")] {
        let pat = format!("{prim_var}.{method}(");
        while let Some(pos) = out.find(&pat) {
            if pos > 0 {
                let prev = out.as_bytes()[pos - 1];
                if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' {
                    break;
                }
            }
            let args_start = pos + pat.len();
            if let Some(rel_end) = find_matching_paren(&out[args_start..]) {
                let args_end = args_start + rel_end;
                let inner_args = out[args_start..args_end].trim();
                let replacement = if inner_args.is_empty() {
                    format!("{view_var}.to(__hidden_{prim_var}={hidden_bool})")
                } else {
                    format!("{view_var}.to(__hidden_{prim_var}={hidden_bool}, {inner_args})")
                };
                out.replace_range(pos..=args_end, &replacement);
                if method == "show" {
                    saw_show = true;
                }
            } else {
                break;
            }
        }
    }
    (out, saw_show)
}

fn find_matching_paren(s: &str) -> Option<usize> {
    let mut depth = 1i32;
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_legacy_view_primitive_call(
    raw: &str,
    view_vars: &HashMap<String, usize>,
) -> Option<(String, &'static str)> {
    let cleaned = strip_comments_outside_strings(raw);
    for vname in view_vars.keys() {
        for &prim in LEGACY_VIEW_PRIMITIVES {
            let pat = format!("{vname}.{prim}(");
            if let Some(pos) = find_outside_strings(&cleaned, &pat) {
                let valid_prev = pos == 0
                    || !(cleaned.as_bytes()[pos - 1].is_ascii_alphanumeric()
                        || cleaned.as_bytes()[pos - 1] == b'_'
                        || cleaned.as_bytes()[pos - 1] == b'.');
                if valid_prev {
                    return Some((vname.clone(), prim));
                }
            }
        }
    }
    None
}

fn find_outside_strings(s: &str, pat: &str) -> Option<usize> {
    let mut in_str: Option<char> = None;
    let mut in_comment = false;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if in_comment {
            if ch == '\n' {
                in_comment = false;
            }
            continue;
        }
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        if ch == '#' {
            in_comment = true;
            continue;
        }
        if ch == '"' || ch == '\'' {
            in_str = Some(ch);
            continue;
        }
        if s[i..].starts_with(pat) {
            return Some(i);
        }
    }
    None
}

fn extract_single_draw_ident(raw: &str, view_var: &str) -> Option<String> {
    let cleaned = strip_comments_outside_strings(raw);
    let pat = format!("{view_var}.draw(");
    let pos = find_outside_strings(&cleaned, &pat)?;
    let args_start = pos + pat.len();
    let rel_end = find_matching_paren(&cleaned[args_start..])?;
    let inner = cleaned[args_start..args_start + rel_end].trim();
    if is_valid_ident(inner) {
        Some(inner.to_owned())
    } else {
        None
    }
}

fn is_pure_geom_stmt(raw: &str) -> bool {
    let Some(eq) = find_top_level_assign_eq(raw) else {
        return false;
    };
    let rhs = strip_comments_outside_strings(&raw[eq + 1..]);
    let t = rhs.trim();
    for &ctor in PURE_GEOM_CONSTRUCTORS {
        if let Some(rest) = t.strip_prefix(ctor)
            && rest.starts_with('(')
        {
            return true;
        }
    }
    false
}

fn inject_implicit_ids(
    raw: &str,
    receivers: &[String],
    start_line: u32,
    _var_deps: &HashMap<String, std::collections::BTreeSet<String>>,
) -> String {
    let mut out = raw.to_owned();

    // 1. 为具名赋值的纯几何构造器 `<var> = <ctor>(...)` 与含 `key=` 的构造器注入稳定 `__id`
    let mut search_from = 0usize;
    while search_from < out.len() {
        let mut next_hit: Option<(usize, usize)> = None;
        for &ctor in PURE_GEOM_CONSTRUCTORS {
            let pat = format!("{ctor}(");
            if let Some(rel) = find_outside_strings(&out[search_from..], &pat) {
                let abs = search_from + rel;
                let prev_ok = abs == 0
                    || !(out.as_bytes()[abs - 1].is_ascii_alphanumeric()
                        || out.as_bytes()[abs - 1] == b'_'
                        || out.as_bytes()[abs - 1] == b'.');
                if !prev_ok {
                    continue;
                }
                // 跳过 `def ctor(`
                let line_start = out[..abs].rfind('\n').map(|i| i + 1).unwrap_or(0);
                if out[line_start..abs].trim_start().starts_with("def ") {
                    continue;
                }
                if next_hit.is_none() || abs < next_hit.unwrap().0 {
                    next_hit = Some((abs, abs + pat.len()));
                }
            }
        }
        let Some((hit_start, args_start)) = next_hit else {
            break;
        };
        let Some(rel_end) = find_matching_paren(&out[args_start..]) else {
            break;
        };
        let args_end = args_start + rel_end;
        let inner = &out[args_start..args_end];
        if !inner.contains("__id=") && !inner.contains("__id =") {
            let line_start = out[..hit_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let before_hit = &out[line_start..hit_start];
            let line_assigned = parse_lhs_assigned_vars(before_hit);
            // 仅当此调用直接是该行赋值的顶层右值（`var = rect(...)` 或 `var = v.draw(rect(...))`）才绑定变量名 `__id`
            let is_direct_rhs = if line_assigned.len() == 1 {
                if let Some(eq) = find_top_level_assign_eq(before_hit) {
                    let after_eq = before_hit[eq + 1..].trim();
                    after_eq.is_empty()
                        || receivers.iter().any(|r| after_eq == format!("{r}.draw("))
                } else {
                    false
                }
            } else {
                false
            };
            if is_direct_rhs {
                let id_base = line_assigned[0].clone();
                let (cleaned_inner, key_expr) = extract_key_kwarg(inner);
                let id_arg = match key_expr {
                    Some(k) => format!("__id=f\"{id_base}_{{{k}}}\""),
                    None => format!("__id=\"{id_base}\""),
                };
                let new_inner = if cleaned_inner.trim().is_empty() {
                    id_arg
                } else {
                    format!(
                        "{}, {id_arg}",
                        cleaned_inner.trim_end().trim_end_matches(',')
                    )
                };
                out.replace_range(args_start..args_end, &new_inner);
                // 继续从 `args_start` 内部向后扫（以便嵌套 `group(circle(...))` 内层也能处理）
                search_from = args_start;
                continue;
            }
        }
        search_from = args_start;
    }

    // 1.5 为 `<var> = <expr>.style(...)` 注入 `__id="<var>"`（保证派生样式值获得独立身份）
    let mut style_from = 0usize;
    while style_from < out.len() {
        let Some(rel) = find_outside_strings(&out[style_from..], ".style(") else {
            break;
        };
        let hit_start = style_from + rel;
        let args_start = hit_start + ".style(".len();
        let Some(rel_end) = find_matching_paren(&out[args_start..]) else {
            break;
        };
        let args_end = args_start + rel_end;
        let inner = &out[args_start..args_end];
        if !inner.contains("__id=") && !inner.contains("__id =") {
            let line_start = out[..hit_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
            let line_assigned = parse_lhs_assigned_vars(&out[line_start..hit_start]);
            if line_assigned.len() == 1 {
                let id_arg = format!("__id=\"{}\"", line_assigned[0]);
                let new_inner = if inner.trim().is_empty() {
                    id_arg
                } else {
                    format!("{}, {id_arg}", inner.trim_end().trim_end_matches(','))
                };
                out.replace_range(args_start..args_end, &new_inner);
                style_from = args_start + new_inner.len() + 1;
                continue;
            }
        }
        style_from = args_end + 1;
    }

    // 2. 为 `<v>.draw(...)` 注入确定性调用位点 `__call="d<line>_<idx>"`
    let mut draw_from = 0usize;
    let mut draw_idx = 0usize;
    while draw_from < out.len() {
        let mut next_hit: Option<(usize, usize)> = None;
        for recv in receivers {
            let pat = format!("{recv}.draw(");
            if let Some(rel) = find_outside_strings(&out[draw_from..], &pat) {
                let abs = draw_from + rel;
                let prev_ok = abs == 0
                    || !(out.as_bytes()[abs - 1].is_ascii_alphanumeric()
                        || out.as_bytes()[abs - 1] == b'_'
                        || out.as_bytes()[abs - 1] == b'.');
                if prev_ok && (next_hit.is_none() || abs < next_hit.unwrap().0) {
                    next_hit = Some((abs, abs + pat.len()));
                }
            }
        }
        let Some((_hit_start, args_start)) = next_hit else {
            break;
        };
        let Some(rel_end) = find_matching_paren(&out[args_start..]) else {
            break;
        };
        let args_end = args_start + rel_end;
        let inner = &out[args_start..args_end];
        if !inner.contains("__call=") && !inner.contains("__call =") {
            let call_arg = format!("__call=\"d{start_line}_{draw_idx}\"");
            draw_idx += 1;
            let new_inner = if inner.trim().is_empty() {
                call_arg
            } else {
                format!("{}, {call_arg}", inner.trim_end().trim_end_matches(','))
            };
            out.replace_range(args_start..args_end, &new_inner);
            draw_from = args_start + new_inner.len() + 1;
        } else {
            draw_from = args_end + 1;
        }
    }

    out
}

fn extract_key_kwarg(inner: &str) -> (String, Option<String>) {
    let parts = split_top_level_commas(inner);
    let mut kept = Vec::new();
    let mut key_expr = None;
    for p in parts {
        if let Some((k, v)) = p.split_once('=')
            && k.trim() == "key"
        {
            key_expr = Some(v.trim().to_owned());
            continue;
        }
        kept.push(p);
    }
    (kept.join(", "), key_expr)
}

/// 解析顶层单赋值方法调用 `<var> = <recv>.<method>(<inner>)`，返回 `(recv, inner)`。
fn parse_method_call_rhs(raw: &str, method: &str) -> Option<(String, String)> {
    let eq = find_top_level_assign_eq(raw)?;
    let rhs = strip_comments_outside_strings(&raw[eq + 1..]);
    let t = rhs.trim();
    let needle = format!(".{method}(");
    let dot = t.find(&needle)?;
    let recv = t[..dot].trim();
    if !is_valid_ident(recv) {
        return None;
    }
    let args_start = dot + needle.len();
    let rel_end = find_matching_paren(&t[args_start..])?;
    if !t[args_start + rel_end + 1..].trim().is_empty() {
        return None;
    }
    Some((
        recv.to_owned(),
        t[args_start..args_start + rel_end].to_owned(),
    ))
}

fn inject_view_state_and_render(
    decl: &str,
    state_dict: &str,
    shared_keys: &str,
    state_drivers: &str,
    render_fn: &str,
    uses_telemetry: bool,
) -> String {
    let Some(pos) = decl.find(".view(") else {
        return decl.to_owned();
    };
    let args_start = pos + ".view(".len();
    let Some(rel_end) = find_matching_paren(&decl[args_start..]) else {
        return decl.to_owned();
    };
    let args_end = args_start + rel_end;
    let inner = decl[args_start..args_end].trim_end().trim_end_matches(',');
    let has_state = inner.contains("state=") || inner.contains("state =");
    let tel_flag = if uses_telemetry { "True" } else { "False" };
    let extra = if has_state {
        format!(
            "__shared_keys={shared_keys}, __state_drivers={state_drivers}, __compiled_render={render_fn}, __uses_telemetry={tel_flag}"
        )
    } else {
        format!(
            "state={state_dict}, __shared_keys={shared_keys}, __state_drivers={state_drivers}, __compiled_render={render_fn}, __uses_telemetry={tel_flag}"
        )
    };
    let mut out = decl.to_owned();
    let replacement = if inner.is_empty() {
        extra
    } else {
        format!("{inner}, {extra}")
    };
    out.replace_range(args_start..args_end, &replacement);
    out
}
