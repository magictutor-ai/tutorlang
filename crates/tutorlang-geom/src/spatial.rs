//! 三维点、平面和由底面构成的多面体。

pub type SpatialPoint = [f64; 3];

pub fn add(a: SpatialPoint, b: SpatialPoint) -> SpatialPoint {
    std::array::from_fn(|i| a[i] + b[i])
}

pub fn sub(a: SpatialPoint, b: SpatialPoint) -> SpatialPoint {
    std::array::from_fn(|i| a[i] - b[i])
}

pub fn mul(p: SpatialPoint, factor: f64) -> SpatialPoint {
    p.map(|component| component * factor)
}

pub fn dot(a: SpatialPoint, b: SpatialPoint) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn cross(a: SpatialPoint, b: SpatialPoint) -> SpatialPoint {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn length(p: SpatialPoint) -> f64 {
    p[0].hypot(p[1]).hypot(p[2])
}

pub fn unit(p: SpatialPoint) -> Option<SpatialPoint> {
    let norm = length(p);
    (norm.is_finite() && norm > f64::EPSILON).then(|| mul(p, 1.0 / norm))
}

pub fn normal(points: &[SpatialPoint]) -> Option<SpatialPoint> {
    let (origin, rest) = points.split_first()?;
    unit(rest.windows(2).fold([0.0; 3], |sum, edge| {
        add(sum, cross(sub(edge[0], *origin), sub(edge[1], *origin)))
    }))
}

pub fn plane_corners(
    points: [SpatialPoint; 3],
    center: SpatialPoint,
    half_size: f64,
) -> Option<[SpatialPoint; 4]> {
    let n = normal(&points)?;
    let offset = dot(sub(center, points[0]), n);
    let projected = sub(center, mul(n, offset));
    let u = unit(sub(points[1], points[0]))?;
    let v = cross(n, u);
    let du = mul(u, half_size);
    let dv = mul(v, half_size);
    Some([
        sub(sub(projected, du), dv),
        sub(add(projected, du), dv),
        add(add(projected, du), dv),
        add(sub(projected, du), dv),
    ])
}
