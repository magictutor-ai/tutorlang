use std::collections::{HashMap, HashSet};

use tutorlang_ir::{NodeGeom, SceneColor, SceneNode, SceneTree, Transform2D};

/// 两个角度之间按最短弧插值（避免 270° → 0° 反向绕大圈）。
fn lerp_angle_deg(a: f64, b: f64, t: f64) -> f64 {
    let mut delta = (b - a) % 360.0;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    a + delta * t
}

pub(crate) fn lerp_f64(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn lerp_color(a: Option<SceneColor>, b: Option<SceneColor>, t: f64) -> Option<SceneColor> {
    match (a, b) {
        (Some(ca), Some(cb)) => Some(SceneColor {
            r: lerp_f64(ca.r, cb.r, t),
            g: lerp_f64(ca.g, cb.g, t),
            b: lerp_f64(ca.b, cb.b, t),
            a: lerp_f64(ca.a, cb.a, t),
        }),
        (Some(ca), None) => Some(SceneColor {
            a: ca.a * (1.0 - t),
            ..ca
        }),
        (None, Some(cb)) => Some(SceneColor { a: cb.a * t, ..cb }),
        (None, None) => None,
    }
}

fn lerp_vec3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        lerp_f64(a[0], b[0], t),
        lerp_f64(a[1], b[1], t),
        lerp_f64(a[2], b[2], t),
    ]
}

pub fn lerp_transform(a: Transform2D, b: Transform2D, t: f64) -> Transform2D {
    Transform2D {
        x: lerp_f64(a.x, b.x, t),
        y: lerp_f64(a.y, b.y, t),
        z: lerp_f64(a.z, b.z, t),
        rot_deg: lerp_angle_deg(a.rot_deg, b.rot_deg, t),
        scale_x: lerp_f64(a.scale_x, b.scale_x, t),
        scale_y: lerp_f64(a.scale_y, b.scale_y, t),
    }
}

fn lerp_geom(a: &NodeGeom, b: &NodeGeom, t: f64, a_root: &SceneTree) -> NodeGeom {
    match (a, b) {
        (
            NodeGeom::Point {
                radius: ra,
                point_style: psa,
                trail: ta,
            },
            NodeGeom::Point {
                radius: rb,
                point_style: psb,
                trail: tb,
            },
        ) => NodeGeom::Point {
            radius: lerp_f64(*ra, *rb, t),
            point_style: if t < 0.5 { *psa } else { *psb },
            trail: if t < 0.5 { *ta } else { *tb },
        },
        (
            NodeGeom::Segment {
                p1: a1,
                p2: a2,
                width: aw,
                arrow: a_arrow,
                line_style: a_ls,
                ticks: a_ticks,
                chevrons: a_chevrons,
            },
            NodeGeom::Segment {
                p1: b1,
                p2: b2,
                width: bw,
                arrow: b_arrow,
                line_style: b_ls,
                ticks: b_ticks,
                chevrons: b_chevrons,
            },
        ) => NodeGeom::Segment {
            p1: lerp_vec3(*a1, *b1, t),
            p2: lerp_vec3(*a2, *b2, t),
            width: lerp_f64(*aw, *bw, t),
            arrow: if t < 0.5 { *a_arrow } else { *b_arrow },
            line_style: if t < 0.5 { *a_ls } else { *b_ls },
            ticks: if t < 0.5 { *a_ticks } else { *b_ticks },
            chevrons: if t < 0.5 { *a_chevrons } else { *b_chevrons },
        },
        (
            NodeGeom::Circle {
                radius: ra,
                stroke_width: sa,
                line_style: la,
                normal: na,
            },
            NodeGeom::Circle {
                radius: rb,
                stroke_width: sb,
                line_style: lb,
                normal: nb,
            },
        ) => NodeGeom::Circle {
            radius: lerp_f64(*ra, *rb, t),
            stroke_width: lerp_f64(*sa, *sb, t),
            line_style: if t < 0.5 { *la } else { *lb },
            normal: lerp_vec3(*na, *nb, t),
        },
        (
            NodeGeom::Arc {
                radius: ra,
                start_rad: sa,
                end_rad: ea,
                sector: seca,
                stroke_width: swa,
            },
            NodeGeom::Arc {
                radius: rb,
                start_rad: sb,
                end_rad: eb,
                sector: secb,
                stroke_width: swb,
            },
        ) => NodeGeom::Arc {
            radius: lerp_f64(*ra, *rb, t),
            start_rad: lerp_f64(*sa, *sb, t),
            end_rad: lerp_f64(*ea, *eb, t),
            sector: if t < 0.5 { *seca } else { *secb },
            stroke_width: lerp_f64(*swa, *swb, t),
        },
        (
            NodeGeom::Rect {
                width: wa,
                height: ha,
                rx: rxa,
                stroke_width: sa,
                line_style: la,
                normal: na,
            },
            NodeGeom::Rect {
                width: wb,
                height: hb,
                rx: rxb,
                stroke_width: sb,
                line_style: lb,
                normal: nb,
            },
        ) => NodeGeom::Rect {
            width: lerp_f64(*wa, *wb, t),
            height: lerp_f64(*ha, *hb, t),
            rx: lerp_f64(*rxa, *rxb, t),
            stroke_width: lerp_f64(*sa, *sb, t),
            line_style: if t < 0.5 { *la } else { *lb },
            normal: lerp_vec3(*na, *nb, t),
        },
        (
            NodeGeom::Polygon {
                points: pa,
                stroke_width: sa,
                line_style: lsa,
                is_data_band: ba,
            },
            NodeGeom::Polygon {
                points: pb,
                stroke_width: sb,
                line_style: lsb,
                is_data_band: bb,
            },
        ) if pa.len() == pb.len() => NodeGeom::Polygon {
            points: pa
                .iter()
                .zip(pb.iter())
                .map(|(u, v)| lerp_vec3(*u, *v, t))
                .collect(),
            stroke_width: lerp_f64(*sa, *sb, t),
            line_style: if t < 0.5 { *lsa } else { *lsb },
            is_data_band: if t < 0.5 { *ba } else { *bb },
        },
        (
            NodeGeom::Polyline {
                points: pa,
                stroke_width: sa,
                line_style: lsa,
                fade: fa,
            },
            NodeGeom::Polyline {
                points: pb,
                stroke_width: sb,
                line_style: lsb,
                fade: fb,
            },
        ) if pa.len() == pb.len() => NodeGeom::Polyline {
            points: pa
                .iter()
                .zip(pb.iter())
                .map(|(u, v)| lerp_vec3(*u, *v, t))
                .collect(),
            stroke_width: lerp_f64(*sa, *sb, t),
            line_style: if t < 0.5 { *lsa } else { *lsb },
            fade: if t < 0.5 { *fa } else { *fb },
        },
        (NodeGeom::Sphere { radius: ra }, NodeGeom::Sphere { radius: rb }) => NodeGeom::Sphere {
            radius: lerp_f64(*ra, *rb, t),
        },
        (
            NodeGeom::Cylinder {
                base1: a1,
                base2: a2,
                radius: ra,
            },
            NodeGeom::Cylinder {
                base1: b1,
                base2: b2,
                radius: rb,
            },
        ) => NodeGeom::Cylinder {
            base1: lerp_vec3(*a1, *b1, t),
            base2: lerp_vec3(*a2, *b2, t),
            radius: lerp_f64(*ra, *rb, t),
        },
        (
            NodeGeom::Cone {
                base: a1,
                vertex: a2,
                radius: ra,
            },
            NodeGeom::Cone {
                base: b1,
                vertex: b2,
                radius: rb,
            },
        ) => NodeGeom::Cone {
            base: lerp_vec3(*a1, *b1, t),
            vertex: lerp_vec3(*a2, *b2, t),
            radius: lerp_f64(*ra, *rb, t),
        },
        (NodeGeom::Box3D { size: sa }, NodeGeom::Box3D { size: sb }) => NodeGeom::Box3D {
            size: lerp_vec3(*sa, *sb, t),
        },
        (
            NodeGeom::Plane {
                p1: a1,
                p2: a2,
                p3: a3,
            },
            NodeGeom::Plane {
                p1: b1,
                p2: b2,
                p3: b3,
            },
        ) => NodeGeom::Plane {
            p1: lerp_vec3(*a1, *b1, t),
            p2: lerp_vec3(*a2, *b2, t),
            p3: lerp_vec3(*a3, *b3, t),
        },
        (
            NodeGeom::Text {
                content: ca,
                font_size: fa,
            },
            NodeGeom::Text {
                content: cb,
                font_size: fb,
            },
        ) => NodeGeom::Text {
            content: if t < 0.5 { ca.clone() } else { cb.clone() },
            font_size: lerp_f64(*fa, *fb, t),
        },
        (
            NodeGeom::TexGroup {
                part: pa,
                tex: ta,
                font_size: fa,
            },
            NodeGeom::TexGroup {
                part: pb,
                tex: tb,
                font_size: fb,
            },
        ) => NodeGeom::TexGroup {
            part: if t < 0.5 { pa.clone() } else { pb.clone() },
            tex: if t < 0.5 { ta.clone() } else { tb.clone() },
            font_size: lerp_f64(*fa, *fb, t),
        },
        (
            NodeGeom::Line {
                p1: a1,
                p2: a2,
                width: wa,
                line_style: la,
            },
            NodeGeom::Line {
                p1: b1,
                p2: b2,
                width: wb,
                line_style: lb,
            },
        ) => NodeGeom::Line {
            p1: lerp_vec3(*a1, *b1, t),
            p2: lerp_vec3(*a2, *b2, t),
            width: lerp_f64(*wa, *wb, t),
            line_style: if t < 0.5 { *la } else { *lb },
        },
        (
            NodeGeom::Ray {
                origin: oa,
                through: ta,
                width: wa,
                line_style: la,
            },
            NodeGeom::Ray {
                origin: ob,
                through: tb,
                width: wb,
                line_style: lb,
            },
        ) => NodeGeom::Ray {
            origin: lerp_vec3(*oa, *ob, t),
            through: lerp_vec3(*ta, *tb, t),
            width: lerp_f64(*wa, *wb, t),
            line_style: if t < 0.5 { *la } else { *lb },
        },
        (
            NodeGeom::Surface {
                grid: ga,
                is_heightfield: ha,
                scalars: sa,
                cmap: ca,
            },
            NodeGeom::Surface {
                grid: gb,
                is_heightfield: hb,
                scalars: sb,
                cmap: cb,
            },
        ) if ga.len() == gb.len()
            && ga
                .iter()
                .zip(gb.iter())
                .all(|(ra, rb)| ra.len() == rb.len()) =>
        {
            NodeGeom::Surface {
                grid: ga
                    .iter()
                    .zip(gb.iter())
                    .map(|(ra, rb)| {
                        ra.iter()
                            .zip(rb.iter())
                            .map(|(&pa, &pb)| lerp_vec3(pa, pb, t))
                            .collect()
                    })
                    .collect(),
                is_heightfield: if t < 0.5 { *ha } else { *hb },
                scalars: if t < 0.5 { sa.clone() } else { sb.clone() },
                cmap: if t < 0.5 { ca.clone() } else { cb.clone() },
            }
        }
        (
            NodeGeom::Mesh {
                vertices: va,
                faces: fa,
                stroke_width: swa,
            },
            NodeGeom::Mesh {
                vertices: vb,
                faces: fb,
                stroke_width: swb,
            },
        ) if va.len() == vb.len() && fa == fb => NodeGeom::Mesh {
            vertices: va
                .iter()
                .zip(vb.iter())
                .map(|(&pa, &pb)| lerp_vec3(pa, pb, t))
                .collect(),
            faces: fa.clone(),
            stroke_width: lerp_f64(*swa, *swb, t),
        },
        (
            NodeGeom::Angle {
                points: pa,
                marks: ma,
                right_angle: ra,
                reflex: rxa,
            },
            NodeGeom::Angle {
                points: pb,
                marks: mb,
                right_angle: rb,
                reflex: rxb,
            },
        ) => NodeGeom::Angle {
            points: [
                lerp_vec3(pa[0], pb[0], t),
                lerp_vec3(pa[1], pb[1], t),
                lerp_vec3(pa[2], pb[2], t),
            ],
            marks: if t < 0.5 { *ma } else { *mb },
            right_angle: if t < 0.5 { *ra } else { *rb },
            reflex: if t < 0.5 { *rxa } else { *rxb },
        },
        (NodeGeom::Group { children: ca }, NodeGeom::Group { children: cb }) => NodeGeom::Group {
            children: lerp_nodes(ca, cb, t, a_root),
        },
        _ => {
            if t < 0.5 {
                a.clone()
            } else {
                b.clone()
            }
        }
    }
}

fn lerp_nodes(a: &[SceneNode], b: &[SceneNode], t: f64, a_root: &SceneTree) -> Vec<SceneNode> {
    let b_map: HashMap<&str, &SceneNode> = b.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut emitted: HashSet<String> = HashSet::with_capacity(a.len() + b.len());
    let mut nodes = Vec::with_capacity(a.len().max(b.len()));

    for na in a {
        emitted.insert(na.id.clone());
        if let Some(nb) = b_map.get(na.id.as_str()) {
            nodes.push(SceneNode {
                id: na.id.clone(),
                transform: lerp_transform(na.transform, nb.transform, t),
                opacity: lerp_f64(na.opacity, nb.opacity, t),
                stroke: lerp_color(na.stroke, nb.stroke, t),
                fill: lerp_color(na.fill, nb.fill, t),
                label: if t < 0.5 {
                    na.label.clone()
                } else {
                    nb.label.clone()
                },
                geom: lerp_geom(&na.geom, &nb.geom, t, a_root),
                drag: nb.drag.clone().or_else(|| na.drag.clone()),
                emerge_from: nb.emerge_from.clone(),
            });
        } else {
            let mut fading = na.clone();
            fading.opacity *= 1.0 - t;
            nodes.push(fading);
        }
    }

    for nb in b {
        if !emitted.contains(&nb.id) {
            let mut entering = nb.clone();
            // 对齐 Dragology `emergeFrom`：新节点从源节点位置平滑长出并淡入
            if let Some(src_id) = &nb.emerge_from
                && let Some((_, src_tf)) = a_root.get_with_world_transform(src_id)
            {
                entering.transform = lerp_transform(src_tf, nb.transform, t);
            }
            entering.opacity *= t;
            nodes.push(entering);
        }
    }

    nodes
}

/// 按稳定 `id` 对两棵 `SceneTree` 做平滑插值（同时驱动拖拽变形与导演 `to(...)` 过渡动画）。
pub fn lerp_scene_tree(a: &SceneTree, b: &SceneTree, t: f64) -> SceneTree {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return a.clone();
    }
    if t >= 1.0 {
        return b.clone();
    }
    SceneTree {
        nodes: lerp_nodes(&a.nodes, &b.nodes, t, a),
    }
}
