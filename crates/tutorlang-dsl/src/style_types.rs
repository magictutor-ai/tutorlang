use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_simple_value;
use starlark::values::{
    Heap, NoSerialize, StarlarkValue, UnpackValue, Value, ValueLike, starlark_value,
};
use tutorlang_ir::{GridKind, LineStyleKind, PointStyleKind, SceneColor};

// ============================================================================
// 1. Weight（线宽档位）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Allocative)]
pub enum WeightKind {
    Thin,
    Normal,
    Bold,
}

impl WeightKind {
    pub fn as_px(self, default_normal: f64) -> f64 {
        match self {
            Self::Thin => 1.5,
            Self::Normal => default_normal,
            Self::Bold => 3.8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Thin => "thin",
            Self::Normal => "normal",
            Self::Bold => "bold",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct WeightVal(pub WeightKind);

impl fmt::Display for WeightVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Weight.{}", self.0.name())
    }
}

starlark_simple_value!(WeightVal);

#[starlark_value(type = "Weight")]
impl<'v> StarlarkValue<'v> for WeightVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<WeightVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct WeightNamespace;

impl fmt::Display for WeightNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Weight")
    }
}

starlark_simple_value!(WeightNamespace);

#[starlark_value(type = "WeightEnum")]
impl<'v> StarlarkValue<'v> for WeightNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let kind = match attribute {
            "thin" => WeightKind::Thin,
            "normal" => WeightKind::Normal,
            "bold" => WeightKind::Bold,
            _ => return None,
        };
        Some(heap.alloc(WeightVal(kind)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["thin".into(), "normal".into(), "bold".into()]
    }
}

// ============================================================================
// 2. Size（点径 / 画板字号档位）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Allocative)]
pub enum SizeKind {
    Sm,
    Md,
    Lg,
}

impl SizeKind {
    pub fn point_radius(self) -> f64 {
        match self {
            Self::Sm => 0.12,
            Self::Md => 0.16,
            Self::Lg => 0.22,
        }
    }

    pub fn font_px(self, default_md: f64) -> f64 {
        match self {
            Self::Sm => 12.0,
            Self::Md => default_md,
            Self::Lg => 18.0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Sm => "sm",
            Self::Md => "md",
            Self::Lg => "lg",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SizeVal(pub SizeKind);

impl fmt::Display for SizeVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Size.{}", self.0.name())
    }
}

starlark_simple_value!(SizeVal);

#[starlark_value(type = "Size")]
impl<'v> StarlarkValue<'v> for SizeVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<SizeVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct SizeNamespace;

impl fmt::Display for SizeNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Size")
    }
}

starlark_simple_value!(SizeNamespace);

#[starlark_value(type = "SizeEnum")]
impl<'v> StarlarkValue<'v> for SizeNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let kind = match attribute {
            "sm" => SizeKind::Sm,
            "md" => SizeKind::Md,
            "lg" => SizeKind::Lg,
            _ => return None,
        };
        Some(heap.alloc(SizeVal(kind)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["sm".into(), "md".into(), "lg".into()]
    }
}

// ============================================================================
// 3. LineStyle（严格 3 线型枚举）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct LineStyleVal(#[allocative(skip)] pub LineStyleKind);

impl fmt::Display for LineStyleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            LineStyleKind::Solid => "solid",
            LineStyleKind::Dashed => "dashed",
            LineStyleKind::Dotted => "dotted",
        };
        write!(f, "LineStyle.{name}")
    }
}

starlark_simple_value!(LineStyleVal);

#[starlark_value(type = "LineStyle")]
impl<'v> StarlarkValue<'v> for LineStyleVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<LineStyleVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct LineStyleNamespace;

impl fmt::Display for LineStyleNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LineStyle")
    }
}

starlark_simple_value!(LineStyleNamespace);

#[starlark_value(type = "LineStyleEnum")]
impl<'v> StarlarkValue<'v> for LineStyleNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let kind = match attribute {
            "solid" => LineStyleKind::Solid,
            "dashed" => LineStyleKind::Dashed,
            "dotted" => LineStyleKind::Dotted,
            _ => return None,
        };
        Some(heap.alloc(LineStyleVal(kind)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["solid".into(), "dashed".into(), "dotted".into()]
    }
}

// ============================================================================
// 4. PointStyle（严格 3 点型枚举）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PointStyleVal(#[allocative(skip)] pub PointStyleKind);

impl fmt::Display for PointStyleVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            PointStyleKind::Point => "point",
            PointStyleKind::Open => "open",
            PointStyleKind::Cross => "cross",
        };
        write!(f, "PointStyle.{name}")
    }
}

starlark_simple_value!(PointStyleVal);

#[starlark_value(type = "PointStyle")]
impl<'v> StarlarkValue<'v> for PointStyleVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<PointStyleVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct PointStyleNamespace;

impl fmt::Display for PointStyleNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PointStyle")
    }
}

starlark_simple_value!(PointStyleNamespace);

#[starlark_value(type = "PointStyleEnum")]
impl<'v> StarlarkValue<'v> for PointStyleNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let kind = match attribute {
            "point" => PointStyleKind::Point,
            "open" => PointStyleKind::Open,
            "cross" => PointStyleKind::Cross,
            _ => return None,
        };
        Some(heap.alloc(PointStyleVal(kind)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["point".into(), "open".into(), "cross".into()]
    }
}

// ============================================================================
// 5. Fill（填充模式枚举）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Allocative)]
pub enum FillMode {
    None,
    Light,
    Solid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct FillVal(pub FillMode);

impl fmt::Display for FillVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            FillMode::None => "none",
            FillMode::Light => "light",
            FillMode::Solid => "solid",
        };
        write!(f, "Fill.{name}")
    }
}

starlark_simple_value!(FillVal);

#[starlark_value(type = "Fill")]
impl<'v> StarlarkValue<'v> for FillVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<FillVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct FillNamespace;

impl fmt::Display for FillNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Fill")
    }
}

starlark_simple_value!(FillNamespace);

#[starlark_value(type = "FillEnum")]
impl<'v> StarlarkValue<'v> for FillNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let mode = match attribute {
            "none" => FillMode::None,
            "light" => FillMode::Light,
            "solid" => FillMode::Solid,
            _ => return None,
        };
        Some(heap.alloc(FillVal(mode)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["none".into(), "light".into(), "solid".into()]
    }
}

// ============================================================================
// 6. Color（强类型颜色值：Color.* / wavelength(nm) / rgb(r, g, b)）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ColorVal(#[allocative(skip)] pub SceneColor);

impl ColorVal {
    pub fn from_rgb_u8(r: u8, g: u8, b: u8) -> Self {
        Self(SceneColor::rgba(
            f64::from(r) / 255.0,
            f64::from(g) / 255.0,
            f64::from(b) / 255.0,
            1.0,
        ))
    }

    pub fn from_wavelength_nm(nm: f64) -> Self {
        let wl = nm.clamp(380.0, 780.0);
        let (r0, g0, b0) = if wl < 440.0 {
            (-(wl - 440.0) / (440.0 - 380.0), 0.0, 1.0)
        } else if wl < 490.0 {
            (0.0, (wl - 440.0) / (490.0 - 440.0), 1.0)
        } else if wl < 510.0 {
            (0.0, 1.0, -(wl - 510.0) / (510.0 - 490.0))
        } else if wl < 580.0 {
            ((wl - 510.0) / (580.0 - 510.0), 1.0, 0.0)
        } else if wl < 645.0 {
            (1.0, -(wl - 645.0) / (645.0 - 580.0), 0.0)
        } else {
            (1.0, 0.0, 0.0)
        };
        let factor = if wl < 420.0 {
            0.3 + 0.7 * (wl - 380.0) / (420.0 - 380.0)
        } else if wl > 700.0 {
            0.3 + 0.7 * (780.0 - wl) / (780.0 - 700.0)
        } else {
            1.0
        };
        let gamma = 0.8;
        let mut r = if r0 > 0.0 {
            (r0 * factor).powf(gamma)
        } else {
            0.0
        };
        let mut g = if g0 > 0.0 {
            (g0 * factor).powf(gamma)
        } else {
            0.0
        };
        let mut b = if b0 > 0.0 {
            (b0 * factor).powf(gamma)
        } else {
            0.0
        };
        // 浅色画板护栏：对亮度过高的纯黄/黄绿段轻微压暗，确保白底清晰可见
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        if luma > 0.76 {
            let scale = 0.76 / luma;
            r *= scale;
            g *= scale;
            b *= scale;
        }
        Self(SceneColor::rgba(
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            1.0,
        ))
    }

    pub fn from_rgb_numbers(r: f64, g: f64, b: f64) -> Self {
        let normalized = r <= 1.0 && g <= 1.0 && b <= 1.0 && r >= 0.0 && g >= 0.0 && b >= 0.0;
        let norm = |v: f64| {
            if normalized {
                v.clamp(0.0, 1.0)
            } else {
                (v.clamp(0.0, 255.0)) / 255.0
            }
        };
        Self(SceneColor::rgba(norm(r), norm(g), norm(b), 1.0))
    }

    pub fn to_hex_string(&self) -> String {
        format!(
            "#{:02x}{:02x}{:02x}",
            (self.0.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
    }
}

impl fmt::Display for ColorVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Color(#{:02x}{:02x}{:02x})",
            (self.0.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.0.b.clamp(0.0, 1.0) * 255.0).round() as u8,
        )
    }
}

starlark_simple_value!(ColorVal);

#[starlark_value(type = "Color")]
impl<'v> StarlarkValue<'v> for ColorVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other.downcast_ref::<ColorVal>().is_some_and(|o| {
            (o.0.r - self.0.r).abs() < 1e-4
                && (o.0.g - self.0.g).abs() < 1e-4
                && (o.0.b - self.0.b).abs() < 1e-4
                && (o.0.a - self.0.a).abs() < 1e-4
        }))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct ColorNamespace;

impl fmt::Display for ColorNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Color")
    }
}

starlark_simple_value!(ColorNamespace);

/// 标准教学语义色表（高对比度主色 + 中性灰黑白）。
pub fn teaching_palette_color(idx: usize) -> SceneColor {
    const PALETTE: [(u8, u8, u8); 6] = [
        (0x2d, 0x70, 0xb3), // blue
        (0xc7, 0x44, 0x40), // red
        (0x38, 0x8c, 0x46), // green
        (0x60, 0x42, 0xa6), // purple
        (0xfa, 0x7e, 0x19), // orange
        (0x47, 0x55, 0x69), // slate
    ];
    let (r, g, b) = PALETTE[idx % PALETTE.len()];
    ColorVal::from_rgb_u8(r, g, b).0
}

#[starlark_value(type = "ColorEnum")]
impl<'v> StarlarkValue<'v> for ColorNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let color = match attribute {
            "blue" => ColorVal::from_rgb_u8(0x2d, 0x70, 0xb3),
            "red" => ColorVal::from_rgb_u8(0xc7, 0x44, 0x40),
            "green" => ColorVal::from_rgb_u8(0x38, 0x8c, 0x46),
            "purple" => ColorVal::from_rgb_u8(0x60, 0x42, 0xa6),
            "orange" => ColorVal::from_rgb_u8(0xfa, 0x7e, 0x19),
            "yellow" => ColorVal::from_rgb_u8(0xf4, 0xc4, 0x1a),
            "amber" => ColorVal::from_rgb_u8(0xd9, 0x77, 0x06),
            "teal" => ColorVal::from_rgb_u8(0x00, 0x96, 0x89),
            "cyan" => ColorVal::from_rgb_u8(0x08, 0x91, 0xb2),
            "pink" => ColorVal::from_rgb_u8(0xdb, 0x27, 0x77),
            "magenta" => ColorVal::from_rgb_u8(0xc0, 0x26, 0xd3),
            "brown" => ColorVal::from_rgb_u8(0x92, 0x40, 0x0e),
            "slate" | "gray" => ColorVal::from_rgb_u8(0x64, 0x74, 0x8b),
            "black" => ColorVal::from_rgb_u8(0x0f, 0x17, 0x2a),
            "white" => ColorVal::from_rgb_u8(0xff, 0xff, 0xff),
            _ => return None,
        };
        Some(heap.alloc(color))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "blue".into(),
            "red".into(),
            "green".into(),
            "purple".into(),
            "orange".into(),
            "yellow".into(),
            "amber".into(),
            "teal".into(),
            "cyan".into(),
            "pink".into(),
            "magenta".into(),
            "brown".into(),
            "slate".into(),
            "gray".into(),
            "black".into(),
            "white".into(),
        ]
    }
}

// ============================================================================
// 7. 强类型 FillArg（只接受 Fill.* 或 Color.* / wavelength() / rgb()，拒绝裸字符串）
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub enum FillArg {
    Mode(FillMode),
    Color(SceneColor),
}

impl FillArg {
    pub fn resolve(self, base_stroke: Option<SceneColor>, is_3d: bool) -> Option<SceneColor> {
        let light_alpha = if is_3d { 0.30 } else { 0.22 };
        match self {
            Self::Mode(FillMode::None) => None,
            Self::Mode(FillMode::Light) => base_stroke.map(|mut c| {
                c.a = light_alpha;
                c
            }),
            Self::Mode(FillMode::Solid) => base_stroke.map(|mut c| {
                c.a = 0.88;
                c
            }),
            Self::Color(c) => Some(c),
        }
    }
}

impl<'v> UnpackValue<'v> for FillArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(fv) = value.downcast_ref::<FillVal>() {
            return Ok(Some(FillArg::Mode(fv.0)));
        }
        if let Some(cv) = value.downcast_ref::<ColorVal>() {
            return Ok(Some(FillArg::Color(cv.0)));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for FillArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(
            <FillVal as starlark::values::type_repr::StarlarkTypeRepr>::starlark_type_repr(),
            <ColorVal as starlark::values::type_repr::StarlarkTypeRepr>::starlark_type_repr(),
        )
    }
}

/// 向 Starlark 全局作用域注册强类型样式枚举命名空间：`Weight`、`Size`、`LineStyle`、`PointStyle`、`Fill`、`Color`。
// ============================================================================
// 7. Grid（强类型坐标系参考网格枚举）
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct GridVal(#[allocative(skip)] pub GridKind);

impl fmt::Display for GridVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.0 {
            GridKind::Cartesian => "cartesian",
            GridKind::Polar => "polar",
            GridKind::Cylindrical => "cylindrical",
            GridKind::Spherical => "spherical",
            GridKind::None => "none",
        };
        write!(f, "Grid.{name}")
    }
}

starlark_simple_value!(GridVal);

#[starlark_value(type = "Grid")]
impl<'v> StarlarkValue<'v> for GridVal {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<GridVal>()
            .is_some_and(|o| o.0 == self.0))
    }
}

#[derive(Clone, Copy, Debug, ProvidesStaticType, NoSerialize, Allocative)]
struct GridNamespace;

impl fmt::Display for GridNamespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Grid")
    }
}

starlark_simple_value!(GridNamespace);

#[starlark_value(type = "GridEnum")]
impl<'v> StarlarkValue<'v> for GridNamespace {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let kind = match attribute {
            "cartesian" => GridKind::Cartesian,
            "polar" => GridKind::Polar,
            "cylindrical" => GridKind::Cylindrical,
            "spherical" => GridKind::Spherical,
            "none" => GridKind::None,
            _ => return None,
        };
        Some(heap.alloc(GridVal(kind)))
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "cartesian".into(),
            "polar".into(),
            "cylindrical".into(),
            "spherical".into(),
            "none".into(),
        ]
    }
}

pub fn register_style_globals(builder: &mut GlobalsBuilder) {
    builder.set("Weight", WeightNamespace);
    builder.set("Size", SizeNamespace);
    builder.set("LineStyle", LineStyleNamespace);
    builder.set("PointStyle", PointStyleNamespace);
    builder.set("Fill", FillNamespace);
    builder.set("Color", ColorNamespace);
    builder.set("Grid", GridNamespace);
}

// ============================================================================
// 8. 强类型几何与基础参数解包器（彻底替代 `args: &Arguments` + JSON 猜参）
// ============================================================================

/// 强类型数值参数（接受 Starlark `int` 或 `float`，拒绝字符串/布尔/对象）。
#[derive(Clone, Copy, Debug)]
pub struct NumArg(pub f64);

impl<'v> UnpackValue<'v> for NumArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(i) = value.unpack_i32() {
            return Ok(Some(Self(f64::from(i))));
        }
        if let Some(f) = value.downcast_ref::<starlark::values::float::StarlarkFloat>() {
            return Ok(Some(Self(f.0)));
        }
        if let Some(n) = tutorlang_starlark::unpack_numeric_or_input(value) {
            return Ok(Some(Self(n)));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for NumArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(starlark::typing::Ty::int(), starlark::typing::Ty::float())
    }
}

/// 强类型 2D/3D 点坐标参数（接受 2 元组/列表 `(x, y)` 或 3 元组/列表 `(x, y, z)`）。
#[derive(Clone, Copy, Debug)]
pub struct Point3Arg(pub [f64; 3]);

impl<'v> UnpackValue<'v> for Point3Arg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        let mut items = Vec::with_capacity(3);
        if let Some(t) = starlark::values::tuple::TupleRef::from_value(value) {
            for v in t.iter() {
                let Some(n) = NumArg::unpack_value_impl(v)? else {
                    return Ok(None);
                };
                items.push(n.0);
            }
        } else if let Some(l) = starlark::values::list::ListRef::from_value(value) {
            for v in l.iter() {
                let Some(n) = NumArg::unpack_value_impl(v)? else {
                    return Ok(None);
                };
                items.push(n.0);
            }
        } else {
            return Ok(None);
        }
        match items.len() {
            2 => Ok(Some(Self([items[0], items[1], 0.0]))),
            3 => Ok(Some(Self([items[0], items[1], items[2]]))),
            _ => Ok(None),
        }
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for Point3Arg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::list(NumArg::starlark_type_repr())
    }
}

/// 强类型点列参数（用于 `polygon` / `polyline`：`[(x0, y0), (x1, y1), ...]`）。
#[derive(Clone, Debug)]
pub struct PointsArg(pub Vec<[f64; 3]>);

impl<'v> UnpackValue<'v> for PointsArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        let mut pts = Vec::new();
        if let Some(l) = starlark::values::list::ListRef::from_value(value) {
            for v in l.iter() {
                let Some(p) = Point3Arg::unpack_value_impl(v)? else {
                    return Ok(None);
                };
                pts.push(p.0);
            }
        } else if let Some(t) = starlark::values::tuple::TupleRef::from_value(value) {
            for v in t.iter() {
                let Some(p) = Point3Arg::unpack_value_impl(v)? else {
                    return Ok(None);
                };
                pts.push(p.0);
            }
        } else {
            return Ok(None);
        }
        Ok(Some(Self(pts)))
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for PointsArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::list(Point3Arg::starlark_type_repr())
    }
}

/// 强类型稳定键参数（循环内 `key=` 接受 `int` 或 `str`）。
#[derive(Clone, Debug)]
pub struct KeyArg(pub String);

impl<'v> UnpackValue<'v> for KeyArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(s) = value.unpack_str() {
            return Ok(Some(Self(s.to_owned())));
        }
        if let Some(i) = value.unpack_i32() {
            return Ok(Some(Self(i.to_string())));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for KeyArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(starlark::typing::Ty::string(), starlark::typing::Ty::int())
    }
}
