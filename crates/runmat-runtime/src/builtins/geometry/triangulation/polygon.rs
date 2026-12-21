//! Polygon boundaries are separated by NaN rows. Classification uses nesting
//! depth, so winding direction and input order do not change the filled area.
use super::*;
use runmat_types::StaticClassIdentity;
use runmat_value::UnboundedObjectBuilder;
const CLASS: StaticClassIdentity = StaticClassIdentity::new("polyshape");
type Point = [f64; 2];
fn bad(reason: impl std::fmt::Display) -> crate::RuntimeError {
    build_runtime_error(format!("polyshape: {reason}"))
        .with_identifier("RunMat:polyshape:InvalidArgument")
        .build()
}
fn orient(a: Point, b: Point, c: Point) -> f64 {
    let coord = |[x, y]: Point| robust::Coord { x, y };
    robust::orient2d(coord(a), coord(b), coord(c))
}
fn edges(r: &[Point]) -> impl Iterator<Item = (Point, Point)> + '_ {
    r.iter().copied().zip(r.iter().copied().cycle().skip(1))
}
fn crosses(a: Point, b: Point, c: Point, d: Point) -> bool {
    for k in 0..2 {
        if a[k].max(b[k]) < c[k].min(d[k]) || c[k].max(d[k]) < a[k].min(b[k]) {
            return false;
        }
    }
    let separates = |a, b, c, d| {
        let x = orient(a, b, c);
        let y = orient(a, b, d);
        (x > 0. && y > 0.) || (x < 0. && y < 0.)
    };
    !separates(a, b, c, d) && !separates(c, d, a, b)
}
fn contains(r: &[Point], p: Point) -> bool {
    edges(r).fold(false, |inside, (a, b)| {
        let straddles = (a[1] > p[1]) != (b[1] > p[1]);
        inside ^ (straddles && ((orient(a, b, p) > 0.) == (b[1] > a[1])))
    })
}
fn boundaries(points: impl IntoIterator<Item = Point>) -> BuiltinResult<Vec<Vec<Point>>> {
    let mut rings = Vec::new();
    let mut r = Vec::new();
    for p in points.into_iter().chain([[f64::NAN; 2]]) {
        if p.iter().all(|v| v.is_nan()) {
            if r.is_empty() {
                continue;
            }
            if r.first() == r.last() {
                r.pop();
            }
            if r.len() < 3 {
                return Err(bad("each boundary needs three distinct vertices"));
            }
            rings.push(std::mem::take(&mut r));
        } else if !p.iter().all(|v| v.is_finite()) {
            return Err(bad("expected finite coordinates or NaN pairs"));
        } else if r.last() != Some(&p) {
            r.push(p);
        }
    }
    Ok(rings)
}
fn measure(
    rings: &[Vec<Point>],
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<(usize, f64)> {
    let mut holes = 0;
    let mut area = 0.;
    for (i, r) in rings.iter().enumerate() {
        let mut twice = 0.;
        for (j, (a, b)) in edges(r).enumerate() {
            if runtime.is_some_and(|rt| rt.is_cancelled()) {
                return Err(bad("cancelled"));
            }
            let c = r[(j + 2) % r.len()];
            if orient(a, b, c) == 0.
                && (0..2).any(|k| b[k] < a[k].min(c[k]) || b[k] > a[k].max(c[k]))
            {
                return Err(bad("overlapping adjacent edges"));
            }
            for (k, (c, d)) in edges(r).enumerate().skip(j + 2) {
                if j == 0 && k + 1 == r.len() {
                    continue;
                }
                if crosses(a, b, c, d) {
                    return Err(bad("simplify self-intersections before import"));
                }
            }
            for other in &rings[..i] {
                if edges(other).any(|(c, d)| crosses(a, b, c, d)) {
                    return Err(bad("boundaries must not touch or cross"));
                }
            }
            // Anchor the triangle fan at a vertex to avoid subtracting large
            // absolute coordinates when a small polygon lies far from the origin.
            twice += orient(r[0], a, b);
        }
        if twice == 0. || !twice.is_finite() {
            return Err(bad("degenerate or unrepresentable area"));
        }
        let depth = rings
            .iter()
            .enumerate()
            .filter(|(k, ring)| *k != i && contains(ring, r[0]))
            .count();
        let hole = depth % 2 == 1;
        holes += usize::from(hole);
        area += twice.abs() * if hole { -0.5 } else { 0.5 };
    }
    if !area.is_finite() || area < 0. {
        return Err(bad("unrepresentable area"));
    }
    Ok((holes, area))
}
fn matrix(t: &Tensor) -> BuiltinResult<Vec<Vec<Point>>> {
    let (n, m) = coordinate_matrix_dimensions(t);
    if t.is_empty() {
        return Ok(vec![]);
    }
    if m != 2 || !has_only_trailing_singletons(t.shape()) {
        return Err(bad("expected an N-by-2 matrix"));
    }
    let p = tensor_utils::tensor_values_f64_cow(t);
    boundaries((0..n).map(|i| [p[i], p[i + n]]))
}
#[runtime_builtin(
    name = "polyshape",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::triangulation"
)]
pub async fn polyshape_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "polyshape",
        "polygon boundaries require host storage",
    )?;
    let args = gather_values(args, runtime.as_ref()).await?;
    let input = |i: usize| {
        numeric_tensor(&args[i], "polyshape").map_err(|_| bad("expected real numeric vertices"))
    };
    let rings = match args.len() {
        0 => vec![],
        1 => matrix(&input(0)?)?,
        2 => {
            let x = input(0)?;
            let y = input(1)?;
            if x.len() != y.len() || (!x.is_empty() && !(is_vector(&x) && is_vector(&y))) {
                return Err(bad("expected equal-length coordinate vectors"));
            }
            let a = tensor_utils::tensor_values_f64_cow(&x);
            let b = tensor_utils::tensor_values_f64_cow(&y);
            boundaries(a.iter().zip(b.iter()).map(|(&x, &y)| [x, y]))?
        }
        _ => return Err(bad("expected a matrix or two vectors")),
    };
    let (holes, _) = measure(&rings, runtime.as_ref())?;
    let mut vertices = Vec::new();
    for k in 0..2 {
        for (i, r) in rings.iter().enumerate() {
            if i > 0 {
                vertices.push(f64::NAN);
            }
            vertices.extend(r.iter().map(|p| p[k]));
        }
    }
    let n = vertices.len() / 2;
    let mut obj = UnboundedObjectBuilder::new(CLASS);
    obj.insert(
        "Vertices".into(),
        Value::Tensor(Tensor::new_2d(vertices, n, 2).map_err(bad)?),
    );
    obj.insert(
        "NumRegions".into(),
        Value::Num((rings.len() - holes) as f64),
    );
    obj.insert("NumHoles".into(), Value::Num(holes as f64));
    static REGISTRATION: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(CLASS);
    REGISTRATION.ensure_declared_object()?;
    Ok(Value::Object(obj.finish()))
}
#[runtime_builtin(
    name = "polyshape.area",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::geometry::triangulation"
)]
pub async fn polygon_area_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    p: Value,
) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime.as_ref(),
        "area",
        "polygon boundaries require host storage",
    )?;
    if let Value::Object(obj) = p {
        if obj.is_class(CLASS) {
            if let Some(Value::Tensor(t)) = obj.property("Vertices") {
                let (_, a) = measure(&matrix(t)?, runtime.as_ref())?;
                return Ok(Value::Num(a));
            }
        }
    }
    Err(bad("expected a scalar polyshape"))
}
