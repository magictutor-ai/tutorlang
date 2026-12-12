use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_module;
use starlark::starlark_simple_value;
use starlark::values::dict::DictRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueLike, starlark_value};
use tutorlang_ir::{GraphNodeSpec, NodeGeom, SceneColor};

use crate::dragology::GeomDim;
use crate::scene_typed::{TypedNodeMeta, make_geom_val};
use crate::style_types::{ColorVal, NumArg, Point3Arg};

static NEXT_GRAPH_NODE_ID: AtomicU64 = AtomicU64::new(1);

/// `node(at=(x, y[, z]), fixed=False, color=..., **attrs)` 构造的纯图节点句柄。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct GraphNodeVal {
    pub node_id: u64,
    #[allocative(skip)]
    pub spec: GraphNodeSpec,
}

starlark_simple_value!(GraphNodeVal);

impl fmt::Display for GraphNodeVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<node #{} at=({:.2},{:.2},{:.2}) attrs={}>",
            self.node_id,
            self.spec.at[0],
            self.spec.at[1],
            self.spec.at[2],
            self.spec.attrs.len()
        )
    }
}

#[starlark_value(type = "graph_node_decl")]
impl<'v> StarlarkValue<'v> for GraphNodeVal {}

/// `edge(a=node_a, b=node_b, color=..., **attrs)` 构造的纯图边声明（严格绑定节点句柄）。
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct GraphEdgeVal {
    pub a_node_id: u64,
    pub b_node_id: u64,
    #[allocative(skip)]
    pub color: Option<SceneColor>,
    #[allocative(skip)]
    pub attrs: BTreeMap<String, f64>,
}

starlark_simple_value!(GraphEdgeVal);

impl fmt::Display for GraphEdgeVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<edge (#{}->#{})>", self.a_node_id, self.b_node_id)
    }
}

#[starlark_value(type = "graph_edge_decl")]
impl<'v> StarlarkValue<'v> for GraphEdgeVal {}

fn unpack_num(v: Value<'_>) -> Option<f64> {
    if let Some(i) = v.unpack_i32() {
        Some(f64::from(i))
    } else if let Some(f) = v.downcast_ref::<starlark::values::float::StarlarkFloat>() {
        Some(f.0)
    } else {
        v.unpack_bool().map(|b| if b { 1.0 } else { 0.0 })
    }
}

/// 注册全局图构造函数：`node(...)`、`edge(...)`、`edges(...)`。
#[starlark_module]
pub fn register_graph_globals(builder: &mut GlobalsBuilder) {
    fn node<'v>(
        #[starlark(require = named)] at: Point3Arg,
        #[starlark(require = named)] fixed: Option<bool>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        #[starlark(kwargs)] kwargs: DictRef<'v>,
    ) -> anyhow::Result<GraphNodeVal> {
        let mut attrs = BTreeMap::new();
        for (k, v) in kwargs.iter() {
            let Some(name) = k.unpack_str() else {
                anyhow::bail!("node: 属性名必须是字符串");
            };
            let Some(num) = unpack_num(v) else {
                anyhow::bail!("node: 属性 `{name}` 必须是有限数值");
            };
            if !num.is_finite() {
                anyhow::bail!("node: 属性 `{name}` 必须有限");
            }
            attrs.insert(name.to_owned(), num);
        }
        Ok(GraphNodeVal {
            node_id: NEXT_GRAPH_NODE_ID.fetch_add(1, Ordering::Relaxed),
            spec: GraphNodeSpec {
                at: at.0,
                fixed: fixed.unwrap_or(false),
                color: color.map(|c| c.0),
                attrs,
            },
        })
    }

    fn edge<'v>(
        #[starlark(require = named)] a: Value<'v>,
        #[starlark(require = named)] b: Value<'v>,
        #[starlark(require = named)] color: Option<&ColorVal>,
        #[starlark(kwargs)] kwargs: DictRef<'v>,
    ) -> anyhow::Result<GraphEdgeVal> {
        let Some(na) = a.downcast_ref::<GraphNodeVal>() else {
            anyhow::bail!(
                "edge: 参数 `a` 必须是 node(...) 返回的节点句柄（如 edge(a=nodes[0], b=nodes[1])），实际为 {}",
                a.get_type()
            );
        };
        let Some(nb) = b.downcast_ref::<GraphNodeVal>() else {
            anyhow::bail!(
                "edge: 参数 `b` 必须是 node(...) 返回的节点句柄（如 edge(a=nodes[0], b=nodes[1])），实际为 {}",
                b.get_type()
            );
        };
        let mut attrs = BTreeMap::new();
        for (k, v) in kwargs.iter() {
            let Some(name) = k.unpack_str() else {
                anyhow::bail!("edge: 属性名必须是字符串");
            };
            let Some(num) = unpack_num(v) else {
                anyhow::bail!("edge: 属性 `{name}` 必须是有限数值");
            };
            if !num.is_finite() {
                anyhow::bail!("edge: 属性 `{name}` 必须有限");
            }
            attrs.insert(name.to_owned(), num);
        }
        Ok(GraphEdgeVal {
            a_node_id: na.node_id,
            b_node_id: nb.node_id,
            color: color.map(|c| c.0),
            attrs,
        })
    }

    /// 图/网络投影原语：`edges(g, color=g.theta, cmap="twilight", range=(0, 6.28), node_radius=0.14, width=2.0, show_nodes=True)`
    #[allow(clippy::too_many_arguments)]
    fn edges<'v>(
        #[starlark(require = pos)] graph: Value<'v>,
        #[starlark(require = named)] color: Option<Value<'v>>,
        #[starlark(require = named)] cmap: Option<&str>,
        #[starlark(require = named)] range: Option<Value<'v>>,
        #[starlark(require = named)] node_radius: Option<NumArg>,
        #[starlark(require = named)] width: Option<NumArg>,
        #[starlark(require = named)] show_nodes: Option<bool>,
        #[starlark(require = named)] opacity: Option<NumArg>,
        #[starlark(require = named)] __id: Option<&str>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let (state_id, node_channels, is_3d, directed) = if let Some(ps) =
            graph.downcast_ref::<crate::plan_dsl::PlanStateVal>()
            && let tutorlang_ir::DomainDeclSpec::Graph {
                directed, is_3d, ..
            } = &ps.domain
        {
            let nch: Vec<String> = ps
                .channels
                .iter()
                .filter(|c| !c.is_edge_channel)
                .map(|c| c.name.clone())
                .collect();
            (ps.state_id.clone(), nch, *is_3d, *directed)
        } else {
            anyhow::bail!("edges(g, ...) 首参必须是 domain.graph 状态句柄");
        };
        let mut color_channel: Option<String> = None;
        let mut static_color: Option<&ColorVal> = None;
        if let Some(cv) = color
            && !cv.is_none()
        {
            if let Some(ef) = cv.downcast_ref::<tutorlang_starlark::SymExtFieldVal>() {
                if ef.state_id != state_id {
                    anyhow::bail!(
                        "edges: color 引用了其他图状态 `{}` 的通道 `{}`（目标图状态为 `{}`）",
                        ef.state_id,
                        ef.channel_name,
                        state_id
                    );
                }
                color_channel = Some(ef.channel_name.clone());
            } else if let Some(s) = cv.unpack_str() {
                if !node_channels.iter().any(|c| c == s) {
                    anyhow::bail!(
                        "edges: color=\"{s}\" 引用了不存在的节点通道（可用通道：{:?}）",
                        node_channels
                    );
                }
                color_channel = Some(s.to_owned());
            } else if let Some(col) = cv.downcast_ref::<ColorVal>() {
                static_color = Some(col);
            } else {
                anyhow::bail!(
                    "edges: color 必须是图通道引用（如 g.theta）、通道名字符串或 Color 值，实际为 {}",
                    cv.get_type()
                );
            }
        }
        let mut range_pair = None;
        if let Some(rv) = range
            && !rv.is_none()
        {
            let items: Vec<f64> = rv
                .iterate(heap)
                .map_err(|_| anyhow::anyhow!("edges: range 必须是 (lo, hi) 二元组"))?
                .filter_map(unpack_num)
                .collect();
            if items.len() == 2 && items[0].is_finite() && items[1].is_finite() {
                range_pair = Some([items[0], items[1]]);
            }
        }
        let dim = if is_3d {
            GeomDim::Only3D
        } else {
            GeomDim::Only2D
        };
        let meta = TypedNodeMeta {
            pos: None,
            rot: None,
            scale: None,
            opacity,
            color: static_color,
            stroke: static_color,
            fill: None,
            label: None,
            key: None,
            internal_id: __id,
        };
        make_geom_val(
            dim,
            "graph",
            [0.0, 0.0, 0.0],
            meta,
            NodeGeom::GraphProjection {
                state_id,
                color_channel,
                cmap: cmap.map(str::to_owned),
                range: range_pair,
                node_radius: node_radius.map(|n| n.0).unwrap_or(0.14),
                edge_width: width.map(|n| n.0).unwrap_or(1.8),
                show_nodes: show_nodes.unwrap_or(true),
                directed,
            },
            Vec::new(),
            heap,
        )
    }
}
