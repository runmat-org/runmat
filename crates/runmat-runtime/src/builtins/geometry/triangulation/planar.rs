use super::*;

async fn sites(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
    name: &'static str,
    max: usize,
) -> BuiltinResult<Vec<[f64; 2]>> {
    if current_requested_outputs() > max {
        return Err(crate::runtime_error::semantic_error(
            "TooManyOutputs",
            format!("{name}: too many output arguments"),
        ));
    }
    if !(1..=2).contains(&args.len()) {
        return Err(invalid(format!(
            "{name}: supply an N-by-2 matrix or two coordinate vectors"
        )));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        name,
        "planar triangulation scratch storage requires an unrestricted workspace",
    )?;
    let values = gather_values(args, runtime).await?;
    if values.view().iter().any(is_typed_integer_numeric_value) {
        return Err(invalid(format!(
            "{name}: expected floating point coordinates"
        )));
    }
    let points = if values.len() == 1 {
        matrix_points(&values[0], name)?
    } else {
        vector_points(&values[0], &values[1], name)?
    };
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(format!("{name}: coordinates must be finite")));
    }
    Ok(points)
}

#[runtime_builtin(
    name = "delaunay",
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::triangulation",
    context = true
)]
pub async fn delaunay_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let points = sites(runtime.as_ref(), args, "delaunay", 1).await?;
    let mut mesh = delaunay_2d(&points).map_err(|e| invalid(e.to_string()))?;
    for tri in &mut mesh.triangles {
        if turn(points[tri[0]], points[tri[1]], points[tri[2]]) < 0. {
            tri.swap(1, 2);
        }
    }
    triangles_tensor(&mesh.triangles)
}

pub(super) fn turn(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

// Andrew's monotone chain. Retain original row numbers for repeated points.
pub(super) fn hull(points: &[[f64; 2]]) -> BuiltinResult<(Vec<usize>, f64)> {
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_by(|&a, &b| {
        points[a]
            .partial_cmp(&points[b])
            .expect("finite coordinates")
    });
    order.dedup_by(|a, b| points[*a] == points[*b]);
    if order.len() < 3 {
        return Err(invalid("convhull requires three distinct planar points"));
    }
    let mut vertices: Vec<usize> = Vec::new();
    for reverse in [false, true] {
        let start = vertices.len();
        for i in 0..order.len() {
            let index = order[if reverse { order.len() - 1 - i } else { i }];
            while vertices.len() >= start + 2 {
                let n = vertices.len();
                if turn(
                    points[vertices[n - 2]],
                    points[vertices[n - 1]],
                    points[index],
                ) > 0.
                {
                    break;
                }
                vertices.pop();
            }
            vertices.push(index);
        }
        vertices.pop();
    }
    if vertices.len() < 3 {
        return Err(invalid("convhull requires noncollinear points"));
    }
    vertices.push(vertices[0]);
    let area = vertices
        .windows(2)
        .map(|w| turn(points[vertices[0]], points[w[0]], points[w[1]]))
        .sum::<f64>()
        / 2.;
    Ok((vertices, area))
}

#[runtime_builtin(
    name = "convhull",
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::triangulation",
    context = true
)]
pub async fn convhull_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let points = sites(runtime.as_ref(), args, "convhull", 2).await?;
    let (vertices, area) = hull(&points)?;
    let rows = vertices.len();
    let indices = Value::Tensor(
        Tensor::new_2d(
            vertices.into_iter().map(|i| (i + 1) as f64).collect(),
            rows,
            1,
        )
        .map_err(invalid)?,
    );
    if current_requested_outputs() > 1 {
        Ok(Value::output_list(vec![indices, Value::Num(area)]))
    } else {
        Ok(indices)
    }
}
