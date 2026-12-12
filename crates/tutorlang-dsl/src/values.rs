use std::fmt;
use std::sync::{Arc, Mutex};

use allocative::Allocative;
use serde_json::{Map as JsonMap, Value as JsonValue, json};
use starlark::any::ProvidesStaticType;
use starlark::collections::SmallMap;
use starlark::environment::Methods;
use starlark::eval::Arguments;
use starlark::values::dict::{Dict, DictRef};
use starlark::values::float::UnpackFloat;
use starlark::values::list::ListRef;
use starlark::values::tuple::TupleRef;
use starlark::values::{
    Heap, NoSerialize, StarlarkValue, UnpackValue, Value, ValueLike, starlark_value,
};
use starlark::{methods_static, starlark_simple_value};

use crate::builtins::{entity_methods, md_methods, say_methods};

/// 容器节点（`topic`/`card`/`h1`~`h4`/`scene`/`view`）内登记的命名成员列表。
pub type ContainerMembers = Arc<Mutex<Vec<(String, JsonValue)>>>;

/// TutorLang 实体引用（容器、几何图元、公式、控件等）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct EntityRef {
    pub id: String,
    pub kind: String,
    pub container_id: String,
    pub is_container: bool,
    #[allocative(skip)]
    pub members: Option<ContainerMembers>,
}

impl fmt::Display for EntityRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<{} {}>", self.kind, self.id)
    }
}

starlark_simple_value!(EntityRef);
methods_static!(ENTITY_METHODS = entity_methods);

#[starlark_value(type = "tutor_entity")]
impl<'v> StarlarkValue<'v> for EntityRef {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(ENTITY_METHODS.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        let members = self.members.as_ref()?;
        let guard = members.lock().ok()?;
        let (_, json_val) = guard.iter().rev().find(|(k, _)| k == attribute)?;
        Some(json_to_starlark(json_val, heap, None))
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        self.members.as_ref().is_some_and(|m| {
            m.lock()
                .map(|g| g.iter().any(|(k, _)| k == attribute))
                .unwrap_or(false)
        })
    }

    fn dir_attr(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(members) = &self.members
            && let Ok(guard) = members.lock()
        {
            for (k, _) in guard.iter() {
                if !out.contains(k) {
                    out.push(k.clone());
                }
            }
        }
        out
    }
}

/// 公式局部片段引用（由 `eq.span("name")` 生成）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PartRef {
    pub target_id: String,
    pub part: String,
}

impl fmt::Display for PartRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Span {}.span(\"{}\")>", self.target_id, self.part)
    }
}

starlark_simple_value!(PartRef);

#[starlark_value(type = "tutor_part")]
impl<'v> StarlarkValue<'v> for PartRef {}

/// 纯几何值跨视图引用（D4：`GeomId -> Vec<DrawInstanceId>` 广播索引）。
///
/// 由 `lowering.rs` 注入 `__geom_ref(v1.__node(...), v2.__node(...))` 生成：
/// - 传给 `highlight` / `spotlight` / `enclose` / `show` / `hide` 时广播至全部已绘制视图实例；
/// - 传给 `link(a, b)` 时仅在单视图出现（`targets.len() == 1`）时解包为唯一目标，多视图时明确提示改传 `DrawHandle`。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct GeomTargetRef {
    pub geom_id: String,
    pub targets: Vec<PartRef>,
}

impl fmt::Display for GeomTargetRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<GeomRef {} ({} views)>",
            self.geom_id,
            self.targets.len()
        )
    }
}

starlark_simple_value!(GeomTargetRef);

#[starlark_value(type = "tutor_geom_ref")]
impl<'v> StarlarkValue<'v> for GeomTargetRef {}

/// `md(...)` 返回的静默文档块句柄，支持 `.say()` 与 `.span(name)`。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct MdHandle {
    pub doc_seq: Option<u32>,
    pub raw_body_md: String,
    pub body_md: String,
    pub h1_span_owners: Vec<(String, String)>,
    pub body_spans: Vec<String>,
    pub span_owners: Vec<(String, String)>,
}

impl fmt::Display for MdHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Md#{}>", self.doc_seq.unwrap_or(0))
    }
}

starlark_simple_value!(MdHandle);
methods_static!(MD_METHODS = md_methods);

#[starlark_value(type = "tutor_md")]
impl<'v> StarlarkValue<'v> for MdHandle {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(MD_METHODS.methods())
    }
}

/// `.say()` 返回的节拍句柄，供 `.at(keyword, action)` 挂载动画。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct SayHandle {
    pub seq: u32,
    pub text: String,
    pub span_owners: Vec<(String, String)>,
}

impl fmt::Display for SayHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Say#{}>", self.seq)
    }
}

starlark_simple_value!(SayHandle);
methods_static!(SAY_METHODS = say_methods);

#[starlark_value(type = "tutor_say")]
impl<'v> StarlarkValue<'v> for SayHandle {
    fn get_methods() -> Option<&'static Methods>
    where
        Self: Sized,
    {
        Some(SAY_METHODS.methods())
    }
}

/// 由动画描述符或实体动效方法生成的声明式动效对象。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct AnimationCue {
    pub cue_id: u64,
    pub op: String,
    #[allocative(skip)]
    pub args: Vec<JsonValue>,
    #[allocative(skip)]
    pub kwargs: Vec<(String, JsonValue)>,
    pub line: u32,
    pub column: u32,
}

impl fmt::Display for AnimationCue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Animation {}>", self.op)
    }
}

starlark_simple_value!(AnimationCue);

#[starlark_value(type = "tutor_animation")]
impl<'v> StarlarkValue<'v> for AnimationCue {}

/// 显式外置 UI 控件声明（方案 A + 解法 1：定义域 `min/max/step` 归 `sc.input`，`ui=` 只管展示）。
#[derive(Clone, Debug, PartialEq)]
pub enum UiControlSpec {
    Slider {
        label: Option<String>,
        unit: String,
    },
    Toggle {
        label: Option<String>,
    },
    Choice {
        options: Vec<(JsonValue, String)>,
        label: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct UiControlVal(#[allocative(skip)] pub UiControlSpec);

starlark::starlark_simple_value!(UiControlVal);

impl fmt::Display for UiControlVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            UiControlSpec::Slider { label, .. } => {
                write!(f, "slider({})", label.as_deref().unwrap_or(""))
            }
            UiControlSpec::Toggle { label } => {
                write!(f, "toggle({})", label.as_deref().unwrap_or(""))
            }
            UiControlSpec::Choice { options, .. } => write!(f, "choice({} options)", options.len()),
        }
    }
}

#[starlark_value(type = "ui_control")]
impl<'v> StarlarkValue<'v> for UiControlVal {}

/// 将 Starlark 运行时值序列化为 `ScriptCommand` / 容器成员使用的规范 JSON。
pub fn starlark_to_json<'v>(val: Value<'v>) -> anyhow::Result<JsonValue> {
    if val.is_none() {
        return Ok(JsonValue::Null);
    }
    if let Some(b) = val.unpack_bool() {
        return Ok(JsonValue::Bool(b));
    }
    if let Some(i) = val.unpack_i32() {
        return Ok(json!(i as i64));
    }
    if let Some(f) = UnpackFloat::unpack_value_opt(val) {
        let num = f.0;
        if num.fract() == 0.0 && num >= i64::MIN as f64 && num <= i64::MAX as f64 {
            // 优先还原精确整数（覆盖超过 i32 范围的整型字面量）
            if val.get_type() == "int" {
                return Ok(json!(num as i64));
            }
        }
        return serde_json::Number::from_f64(num)
            .map(JsonValue::Number)
            .ok_or_else(|| anyhow::anyhow!("不支持非有限浮点数（NaN / Infinity）写入指令参数"));
    }
    if let Some(s) = val.unpack_str() {
        return Ok(JsonValue::String(s.to_owned()));
    }
    if let Some(e) = val.downcast_ref::<EntityRef>() {
        return Ok(json!({ "$ref": e.id, "$kind": e.kind }));
    }
    if let Some(p) = val.downcast_ref::<PartRef>() {
        return Ok(json!({ "$part": { "target": p.target_id, "part": p.part } }));
    }
    if let Some(m) = val.downcast_ref::<MdHandle>() {
        return Ok(JsonValue::String(format!(
            "<Md#{}>",
            m.doc_seq.unwrap_or(0)
        )));
    }
    if let Some(s) = val.downcast_ref::<SayHandle>() {
        return Ok(JsonValue::String(format!("<Say#{}>", s.seq)));
    }
    if let Some(a) = val.downcast_ref::<AnimationCue>() {
        return Ok(JsonValue::String(format!("<Animation {}>", a.op)));
    }
    if let Some(ui) = val.downcast_ref::<UiControlVal>() {
        return Ok(match &ui.0 {
            UiControlSpec::Slider { label, unit } => json!({
                "$ui": "slider",
                "label": label,
                "unit": unit,
            }),
            UiControlSpec::Toggle { label } => json!({
                "$ui": "toggle",
                "label": label,
            }),
            UiControlSpec::Choice { options, label } => {
                let opts: Vec<JsonValue> =
                    options.iter().map(|(v, text)| json!([v, text])).collect();
                json!({
                    "$ui": "choice",
                    "options": opts,
                    "label": label,
                })
            }
        });
    }
    if let Some(list) = ListRef::from_value(val) {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(starlark_to_json(item)?);
        }
        return Ok(JsonValue::Array(arr));
    }
    if let Some(tuple) = TupleRef::from_value(val) {
        let mut arr = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            arr.push(starlark_to_json(item)?);
        }
        return Ok(JsonValue::Array(arr));
    }
    if let Some(dict) = DictRef::from_value(val) {
        let mut obj = JsonMap::new();
        for (k, v) in dict.iter() {
            let key = k
                .unpack_str()
                .map(str::to_owned)
                .unwrap_or_else(|| k.to_str());
            obj.insert(key, starlark_to_json(v)?);
        }
        return Ok(JsonValue::Object(obj));
    }
    Ok(JsonValue::String(val.to_str()))
}

/// 将持久化 JSON 值还原到当前 Starlark `Heap`（用于容器成员属性访问如 `n2.ang_label`）。
pub fn json_to_starlark<'v>(
    val: &JsonValue,
    heap: Heap<'v>,
    lookup_container: Option<&dyn Fn(&str) -> Option<(bool, Option<ContainerMembers>)>>,
) -> Value<'v> {
    match val {
        JsonValue::Null => Value::new_none(),
        JsonValue::Bool(b) => Value::new_bool(*b),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64()
                && let Ok(i32_val) = i32::try_from(i)
            {
                return heap.alloc(i32_val);
            }
            heap.alloc(n.as_f64().unwrap_or(0.0))
        }
        JsonValue::String(s) => heap.alloc_str(s).to_value(),
        JsonValue::Array(items) => {
            let converted: Vec<Value<'v>> = items
                .iter()
                .map(|it| json_to_starlark(it, heap, lookup_container))
                .collect();
            heap.alloc(converted)
        }
        JsonValue::Object(obj) => {
            if let (Some(JsonValue::String(id)), Some(JsonValue::String(kind))) =
                (obj.get("$ref"), obj.get("$kind"))
            {
                let (is_container, members) = lookup_container
                    .and_then(|f| f(id))
                    .unwrap_or((false, None));
                return heap.alloc(EntityRef {
                    id: id.clone(),
                    kind: kind.clone(),
                    container_id: String::new(),
                    is_container,
                    members,
                });
            }
            if let Some(JsonValue::Object(part)) = obj.get("$part")
                && let (Some(JsonValue::String(target)), Some(JsonValue::String(name))) =
                    (part.get("target"), part.get("part"))
            {
                return heap.alloc(PartRef {
                    target_id: target.clone(),
                    part: name.clone(),
                });
            }
            let mut map = SmallMap::with_capacity(obj.len());
            for (k, v) in obj {
                let key = heap.alloc_str(k).to_value();
                let hashed_key = key.get_hashed().expect("string keys are hashable");
                map.insert_hashed(hashed_key, json_to_starlark(v, heap, lookup_container));
            }
            heap.alloc(Dict::new(map))
        }
    }
}

/// 将 Starlark 函数调用的 `Arguments` 提取为 JSON 位置参数列表与具名参数键值对（供 `dragology.rs` 内部辅助使用）。
pub fn unpack_args_json<'v>(
    args: &Arguments<'v, '_>,
    heap: Heap<'v>,
) -> anyhow::Result<(Vec<JsonValue>, Vec<(String, JsonValue)>)> {
    let pos_vals = args
        .positions(heap)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .map(starlark_to_json)
        .collect::<anyhow::Result<Vec<_>>>()?;
    let named_map = args.names_map().map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut kw_vals = Vec::with_capacity(named_map.len());
    for (k, v) in named_map {
        kw_vals.push((k.as_str().to_owned(), starlark_to_json(v)?));
    }
    Ok((pos_vals, kw_vals))
}

/// 强类型单目标参数（`link`）：接受 `EntityRef`、`PartRef`、`DrawHandle` 或单视图 `GeomTargetRef`。
#[derive(Clone, Debug)]
pub struct TargetArg(pub JsonValue);

impl<'v> UnpackValue<'v> for TargetArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(e) = value.downcast_ref::<EntityRef>() {
            return Ok(Some(Self(json!({ "$ref": e.id, "$kind": e.kind }))));
        }
        if let Some(p) = value.downcast_ref::<PartRef>() {
            return Ok(Some(Self(
                json!({ "$part": { "target": p.target_id, "part": p.part } }),
            )));
        }
        if let Some(h) = value.downcast_ref::<crate::dragology::DrawHandle>() {
            let Some(part) = h.primary_id() else {
                anyhow::bail!("空的 DrawHandle 无法作为目标");
            };
            return Ok(Some(Self(
                json!({ "$part": { "target": h.view_id, "part": part } }),
            )));
        }
        if let Some(g) = value.downcast_ref::<GeomTargetRef>() {
            match g.targets.as_slice() {
                [only] => {
                    return Ok(Some(Self(
                        json!({ "$part": { "target": only.target_id, "part": only.part } }),
                    )));
                }
                [] => anyhow::bail!(
                    "几何体 `{}` 未被任何视图 v.draw(...) 绘制，无法作为目标",
                    g.geom_id
                ),
                _ => anyhow::bail!(
                    "几何体 `{}` 在 {} 个视图中均有绘制，存在多视图歧义；请改传单屏句柄 `h = v.draw(...)`",
                    g.geom_id,
                    g.targets.len()
                ),
            }
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for TargetArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::union2(
            EntityRef::starlark_type_repr(),
            PartRef::starlark_type_repr(),
        )
    }
}

/// 强类型可广播目标参数（`highlight` / `spotlight` / `enclose` / `show` / `hide`）：
/// 传入 `GeomTargetRef` 时自动展开为全部视图中的 `DrawInstanceId` 列表。
#[derive(Clone, Debug)]
pub struct BroadcastTargetArg(pub Vec<JsonValue>);

impl<'v> UnpackValue<'v> for BroadcastTargetArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        if let Some(g) = value.downcast_ref::<GeomTargetRef>() {
            let list = g
                .targets
                .iter()
                .map(|p| json!({ "$part": { "target": p.target_id, "part": p.part } }))
                .collect();
            return Ok(Some(Self(list)));
        }
        if let Some(h) = value.downcast_ref::<crate::dragology::DrawHandle>() {
            let list = h
                .instance_ids
                .iter()
                .map(|id| json!({ "$part": { "target": h.view_id, "part": id } }))
                .collect();
            return Ok(Some(Self(list)));
        }
        if let Some(single) = TargetArg::unpack_value_impl(value)? {
            return Ok(Some(Self(vec![single.0])));
        }
        Ok(None)
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for BroadcastTargetArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        TargetArg::starlark_type_repr()
    }
}

/// 强类型视口轴范围参数：接受二元组或二元列表 `(min, max)`。
#[derive(Clone, Copy, Debug)]
pub struct AxisRangeArg(pub [f64; 2]);

impl<'v> UnpackValue<'v> for AxisRangeArg {
    type Error = anyhow::Error;

    fn unpack_value_impl(value: Value<'v>) -> Result<Option<Self>, Self::Error> {
        let mut nums = Vec::with_capacity(2);
        if let Some(t) = TupleRef::from_value(value) {
            if t.len() != 2 {
                return Ok(None);
            }
            for item in t.iter() {
                let Some(n) = crate::style_types::NumArg::unpack_value_impl(item)? else {
                    return Ok(None);
                };
                nums.push(n.0);
            }
        } else if let Some(l) = ListRef::from_value(value) {
            if l.len() != 2 {
                return Ok(None);
            }
            for item in l.iter() {
                let Some(n) = crate::style_types::NumArg::unpack_value_impl(item)? else {
                    return Ok(None);
                };
                nums.push(n.0);
            }
        } else {
            return Ok(None);
        }
        if nums[0].is_finite() && nums[1].is_finite() {
            Ok(Some(Self([nums[0], nums[1]])))
        } else {
            Ok(None)
        }
    }
}

impl starlark::values::type_repr::StarlarkTypeRepr for AxisRangeArg {
    type Canonical = Self;

    fn starlark_type_repr() -> starlark::typing::Ty {
        starlark::typing::Ty::list(crate::style_types::NumArg::starlark_type_repr())
    }
}
