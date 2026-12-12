/// 默认主教学色（默认教学蓝）。
pub const DEFAULT_PRIMARY_HEX: &str = "#2d70b3";

/// 标准 6 色教学轮换色板（蓝 → 红 → 绿 → 紫 → 橙 → 黑）。
pub const PALETTE_CYCLE: [&str; 6] = [
    "#2d70b3", "#c74440", "#348543", "#6042a6", "#fa7e19", "#000000",
];

/// 强约束语义命名色解析（与 DSL `Color.*` 枚举保持同一真相源）。
pub fn named_color_hex(name: &str) -> Option<&'static str> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "blue" => "#2d70b3",
        "red" => "#c74440",
        "green" => "#388c46",
        "purple" => "#6042a6",
        "orange" => "#fa7e19",
        "yellow" => "#f4c41a",
        "amber" => "#d97706",
        "teal" => "#009689",
        "cyan" => "#0891b2",
        "pink" => "#db2777",
        "magenta" => "#c026d3",
        "brown" => "#92400e",
        "slate" | "gray" | "grey" => "#64748b",
        "black" => "#0f172a",
        "white" => "#ffffff",
        _ => return None,
    })
}

/// 引擎与 DSL 共享的合法色带白名单唯一真相源。
pub const VALID_COLORMAPS: &[&str] = &[
    "magma", "viridis", "coolwarm", "pressure", "thermal", "inferno", "electric",
];

/// 判断色带名称是否在合法白名单中。
pub fn is_valid_colormap(cmap: &str) -> bool {
    VALID_COLORMAPS.contains(&cmap)
}

/// 判断给定色带是否以零为对称中心（双极发散色带）。
pub fn colormap_is_diverging(cmap: &str) -> bool {
    matches!(cmap, "pressure" | "coolwarm" | "electric")
}

fn lerp_stops(t: f64, stops: &[(f64, [f64; 3])]) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let f = ((t - w[0].0) / (w[1].0 - w[0].0).max(1e-9)).clamp(0.0, 1.0);
            return [
                (w[0].1[0] + (w[1].1[0] - w[0].1[0]) * f)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (w[0].1[1] + (w[1].1[1] - w[0].1[1]) * f)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (w[0].1[2] + (w[1].1[2] - w[0].1[2]) * f)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            ];
        }
    }
    let last = stops.last().unwrap().1;
    [last[0] as u8, last[1] as u8, last[2] as u8]
}

/// 统一标量场色带采样（供 `v.field`、`v.sim_fluid` 与 `v.sim_wave` 共用，返回直通 RGBA8）。
pub fn sample_scalar_colormap(cmap: &str, t_norm: f64, opacity: f64) -> [u8; 4] {
    let t = t_norm.clamp(0.0, 1.0);
    let op = opacity.clamp(0.0, 1.0);
    match cmap {
        "electric" => {
            let s = (t * 2.0 - 1.0).clamp(-1.0, 1.0);
            let mag = s.abs().powf(0.82);
            let rgb = if s < 0.0 {
                lerp_stops(
                    mag,
                    &[(0.0, [96.0, 148.0, 250.0]), (1.0, [48.0, 86.0, 218.0])],
                )
            } else {
                lerp_stops(
                    mag,
                    &[(0.0, [244.0, 114.0, 132.0]), (1.0, [214.0, 48.0, 78.0])],
                )
            };
            [
                rgb[0],
                rgb[1],
                rgb[2],
                (mag * op * 255.0).round().clamp(0.0, 255.0) as u8,
            ]
        }
        "viridis" => {
            let rgb = lerp_stops(
                t,
                &[
                    (0.0, [68.0, 1.0, 84.0]),
                    (0.25, [59.0, 82.0, 139.0]),
                    (0.5, [33.0, 145.0, 140.0]),
                    (0.75, [94.0, 201.0, 98.0]),
                    (1.0, [253.0, 231.0, 37.0]),
                ],
            );
            [
                rgb[0],
                rgb[1],
                rgb[2],
                (op * 255.0).round().clamp(0.0, 255.0) as u8,
            ]
        }
        "magma" => {
            let rgb = lerp_stops(
                t,
                &[
                    (0.0, [10.0, 8.0, 22.0]),
                    (0.28, [122.0, 24.0, 92.0]),
                    (0.55, [198.0, 48.0, 92.0]),
                    (0.80, [246.0, 128.0, 72.0]),
                    (1.0, [254.0, 246.0, 226.0]),
                ],
            );
            [
                rgb[0],
                rgb[1],
                rgb[2],
                (op * 255.0).round().clamp(0.0, 255.0) as u8,
            ]
        }
        "thermal" | "inferno" => {
            let rgb = lerp_stops(
                t,
                &[
                    (0.0, [18.0, 12.0, 38.0]),
                    (0.25, [120.0, 28.0, 109.0]),
                    (0.5, [207.0, 68.0, 70.0]),
                    (0.75, [251.0, 155.0, 6.0]),
                    (1.0, [252.0, 255.0, 164.0]),
                ],
            );
            [
                rgb[0],
                rgb[1],
                rgb[2],
                (op * 255.0).round().clamp(0.0, 255.0) as u8,
            ]
        }
        _ => {
            let s = (t * 2.0 - 1.0).clamp(-1.0, 1.0);
            let mag = s.abs().powf(0.80);
            let rgb = if s < 0.0 {
                lerp_stops(
                    mag,
                    &[(0.0, [92.0, 164.0, 252.0]), (1.0, [34.0, 104.0, 209.0])],
                )
            } else {
                lerp_stops(
                    mag,
                    &[(0.0, [246.0, 148.0, 72.0]), (1.0, [218.0, 76.0, 52.0])],
                )
            };
            [
                rgb[0],
                rgb[1],
                rgb[2],
                (mag * op * 255.0).round().clamp(0.0, 255.0) as u8,
            ]
        }
    }
}
