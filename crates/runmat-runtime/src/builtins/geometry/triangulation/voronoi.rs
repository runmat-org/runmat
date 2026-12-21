use super::*;

type Point = [f64; 2];

fn delta(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

// Translate to the first site and scale before squaring the differences.
fn center(a: Point, b: Point, c: Point) -> BuiltinResult<Point> {
    let u = delta(b, a);
    let v = delta(c, a);
    let scale = u[0].hypot(u[1]).max(v[0].hypot(v[1]));
    let [x, y] = u.map(|n| n / scale);
    let [s, t] = v.map(|n| n / scale);
    let d = 2. * (x * t - y * s);
    let p = x * x + y * y;
    let q = s * s + t * t;
    let result = [
        a[0] + scale * ((p * t - q * y) / d),
        a[1] + scale * ((q * x - p * s) / d),
    ];
    if result.iter().any(|n| !n.is_finite()) {
        return Err(invalid("voronoi: degenerate or unrepresentable triangle"));
    }
    Ok(result)
}

pub(super) fn edges(points: &[Point], triangles: &[[usize; 3]]) -> BuiltinResult<Vec<[Point; 2]>> {
    if triangles.is_empty() {
        return Err(invalid(
            "voronoi: expected at least three noncollinear sites",
        ));
    }
    let mut incident = std::collections::BTreeMap::new();
    let mut segments = Vec::new();
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for p in points {
        for k in 0..2 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    let span = (max[0] - min[0]).hypot(max[1] - min[1]);
    for &[a, b, c] in triangles {
        let origin = center(points[a], points[b], points[c])?;
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            let key = (i.min(j), i.max(j));
            let side = turn(points[key.0], points[key.1], points[k]).signum();
            let previous = match incident.entry(key) {
                std::collections::btree_map::Entry::Vacant(first) => {
                    first.insert(Some((origin, side)));
                    continue;
                }
                std::collections::btree_map::Entry::Occupied(found) => found.into_mut(),
            };
            // Internal edges join the two circumcenters. Cocircular sites share one vertex.
            if let Some((other, other_side)) = *previous {
                if side == other_side {
                    return Err(invalid("voronoi: overlapping triangles"));
                }
                if other != origin {
                    segments.push([other, origin]);
                }
                *previous = None;
            } else {
                return Err(invalid("voronoi: more than two triangles share an edge"));
            }
        }
    }
    // Extend a boundary ray perpendicular to its side, away from the third site.
    for ((i, j), boundary) in incident {
        let Some((origin, side)) = boundary else {
            continue;
        };
        let [x, y] = delta(points[j], points[i]);
        let [dx, dy] = delta(points[i], origin);
        let length = span + dx.hypot(dy);
        let normal = [side * y, -side * x].map(|n| n / x.hypot(y));
        let end = [
            origin[0] + length * normal[0],
            origin[1] + length * normal[1],
        ];
        if end.iter().any(|v| !v.is_finite()) {
            return Err(invalid("voronoi: edge exceeds coordinate range"));
        }
        segments.push([origin, end]);
    }
    Ok(segments)
}

#[runtime_builtin(
    name = "voronoi",
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::triangulation",
    context = true
)]
pub async fn voronoi_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let count = current_requested_outputs();
    if count > 2 {
        return Err(crate::runtime_error::semantic_error(
            "TooManyOutputs",
            "voronoi: too many output arguments",
        ));
    }
    if !(1..=3).contains(&args.len()) {
        return Err(invalid(
            "voronoi: expected a triangulation or x, y and optional triangle indices",
        ));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "voronoi",
        "planar triangulation scratch storage requires an unrestricted workspace",
    )?;
    let values = gather_values(args, runtime.as_ref()).await?;
    let inputs = values.view();
    let (points, triangles) = if inputs.len() == 1 {
        let object = require_delaunay_object(&inputs[0])?;
        let points = object_points(object)?;
        let triangles = object_triangles(object, Some(points.len()))?;
        (points, triangles)
    } else {
        let points = vector_points(&inputs[0], &inputs[1], "voronoi")?;
        let triangles = if inputs.len() == 3 {
            connectivity_from_value(&inputs[2], Some(points.len()))?
        } else {
            delaunay_2d(&points)
                .map_err(|e| invalid(e.to_string()))?
                .triangles
        };
        (points, triangles)
    };
    let segments = edges(&points, &triangles)?;
    let tensor = |data: Vec<f64>, rows, cols| {
        Tensor::new_2d(data, rows, cols)
            .map(Value::Tensor)
            .map_err(invalid)
    };
    if count == 2 {
        let coordinates = |k: usize| {
            tensor(
                segments.iter().flat_map(|[a, b]| [a[k], b[k]]).collect(),
                2,
                segments.len(),
            )
        };
        return Ok(Value::output_list(vec![coordinates(0)?, coordinates(1)?]));
    }
    let sites = |k: usize| tensor(points.iter().map(|p| p[k]).collect(), points.len(), 1);
    let lines = |k: usize| {
        tensor(
            segments
                .iter()
                .flat_map(|[a, b]| [a[k], b[k], f64::NAN])
                .collect(),
            3 * segments.len(),
            1,
        )
    };
    let args = [
        sites(0)?,
        sites(1)?,
        Value::string("b."),
        lines(0)?,
        lines(1)?,
        Value::string("b-"),
    ];
    let handles = crate::call_builtin_async_with_outputs("plot", &args, 1).await?;
    Ok(handles.value().clone())
}
