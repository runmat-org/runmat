//! The N-D gridded evaluation engine as a crate service.
//!
//! `griddedInterpolant` objects and the `fixed.interp*` lookup-table
//! functions evaluate through the same bracket, nearest and step kernels.
//! This entry point takes the grid, the sample values (with any trailing
//! value-set dimensions) and the query points, and returns one value per
//! query point per value set; points outside the grid take a caller-chosen
//! constant.

use super::*;

/// Methods the constant-extrapolation entry point evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GridMethod {
    Linear,
    Nearest,
    /// One-dimensional grids only.
    Next,
    /// One-dimensional grids only.
    Previous,
}

/// Query points: scattered points (one coordinate per grid dimension each)
/// or the full grid spanned by one vector per dimension (ndgrid order).
pub(crate) enum GridQueries {
    Points(Vec<Vec<f64>>),
    Vectors(Vec<Vec<f64>>),
}

impl GridQueries {
    fn into_plan(self) -> BuiltinResult<QueryPlan> {
        match self {
            Self::Points(points) => {
                let count = points.len();
                Ok(QueryPlan {
                    coords: QueryCoords::Explicit(points),
                    shape: vec![count, 1],
                })
            }
            Self::Vectors(vectors) => full_query_grid(vectors),
        }
    }
}

/// Evaluate `values` on `grid` at `queries`. `values` has the grid sizes
/// first, then any value-set dimensions; the result lists every query point
/// for the first value set, then the second, and so on. A query with a NaN
/// coordinate gives NaN; a query outside the grid gives `outside`.
pub(crate) fn evaluate_grid(
    grid: Vec<Vec<f64>>,
    values: Tensor,
    method: GridMethod,
    queries: GridQueries,
    outside: f64,
) -> BuiltinResult<Vec<f64>> {
    if grid.is_empty() || grid.iter().any(|axis| axis.len() < 2) {
        return Err(invalid(
            "each grid dimension needs at least two sample points",
        ));
    }
    if matches!(method, GridMethod::Next | GridMethod::Previous) && grid.len() != 1 {
        return Err(invalid(
            "'next' and 'previous' apply to one-dimensional grids",
        ));
    }
    let grid_size = grid
        .iter()
        .map(Vec::len)
        .try_fold(1usize, |acc, len| acc.checked_mul(len))
        .ok_or_else(|| invalid("grid size exceeds platform limits"))?;
    if !values.len().is_multiple_of(grid_size) {
        return Err(invalid("sample values do not match the grid size"));
    }
    let sets = values.len() / grid_size;
    let spec = InterpolantSpec {
        grid_vectors: grid,
        values,
        method: match method {
            GridMethod::Linear => InterpMethod::Linear,
            GridMethod::Nearest => InterpMethod::Nearest,
            GridMethod::Next => InterpMethod::Next,
            GridMethod::Previous => InterpMethod::Previous,
        },
        extrapolation: ExtrapolationMethod::None,
    };
    let plan = queries.into_plan()?;
    let total = plan
        .len()
        .checked_mul(sets)
        .ok_or_else(|| invalid("interpolation output size exceeds platform limits"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| invalid("interpolation output exceeds available memory"))?;
    let data = tensor_utils::tensor_values_f64_cow(&spec.values);
    let mut scratch = vec![0.0; spec.grid_vectors.len()];
    for set in 0..sets {
        let offset = set * grid_size;
        for query in 0..plan.len() {
            let point = plan.point_at(query, &mut scratch);
            out.push(if point.iter().any(|coord| coord.is_nan()) {
                f64::NAN
            } else if point_outside_grid(&spec, point) {
                outside
            } else {
                match spec.method {
                    InterpMethod::Nearest => interpolate_nearest(&spec, &data, point, offset),
                    InterpMethod::Next => interpolate_step(&spec, &data, point[0], offset, true),
                    InterpMethod::Previous => {
                        interpolate_step(&spec, &data, point[0], offset, false)
                    }
                    _ => interpolate_linear(&spec, &data, point, offset),
                }
            });
        }
    }
    Ok(out)
}
