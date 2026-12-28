//! Integrate a rectilinear vector field and render the resulting paths.
use super::coordinate_admission::CoordinateWork;
use super::op_common::split_leading_axes_arguments;
use super::patch::numeric_tensor_for_plot;
use crate::builtins::common::tensor::tensor_values_f64;
use crate::call::BuiltinArguments;
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::StreamGridForm;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Tensor, Value};

#[runtime_builtin(
    name = "stream2",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::streams"
)]
pub async fn stream2_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    stream(runtime, args, "stream2").await
}
#[runtime_builtin(
    name = "stream3",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::streams"
)]
pub async fn stream3_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    stream(runtime, args, "stream3").await
}
#[runtime_builtin(
    name = "streamline",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::streams"
)]
pub async fn streamline_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    stream(runtime, args, "streamline").await
}

fn invalid(name: &str, msg: impl AsRef<str>) -> RuntimeError {
    crate::runtime_error::semantic_error(
        &format!("RunMat:{name}:InvalidArgument"),
        format!("{name}: {}", msg.as_ref()),
    )
}
async fn stream(
    runtime: Option<crate::context::RuntimeContext>,
    args: BuiltinArguments,
    name: &'static str,
) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n>1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            format!("{name}: expected at most one output"),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), name)?;
    let draw = name == "streamline";
    let (axes, data) = if draw {
        split_leading_axes_arguments(args.fork(), name)?
    } else {
        (None, args.fork())
    };
    let n = data
        .iter()
        .position(|v| matches!(v, Value::String(_) | Value::CharArray(_)))
        .unwrap_or(data.len());
    if (!draw && n != data.len()) || !(data.len() - n).is_multiple_of(2) {
        return Err(invalid(name, "unexpected options"));
    }
    let paths = if draw && n == 1 && matches!(data.first(), Some(Value::Cell(_))) {
        let Value::Cell(cell) = &data[0] else {
            unreachable!()
        };
        cell.data().to_vec()
    } else {
        let fields = data
            .iter()
            .take(n)
            .map(|v| numeric_tensor_for_plot(v.clone(), name))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let form = StreamGridForm::select(name, n, fields.first().map(|t| t.shape().len()))
            .ok_or_else(|| invalid(name, "expected vector components and starting coordinates"))?;
        integrate(&fields, form, name, &work)?
    };
    if !draw {
        let count = paths.len();
        return work.finish(
            CellArray::new(paths, 1, count)
                .map(Value::Cell)
                .map_err(|e| invalid(name, e)),
        );
    }
    let mut lines = vec![];
    if axes.is_some() {
        lines.push(args[0].clone());
    }
    let mut dimensions = None;
    for path in paths {
        work.check_invocation()?;
        let points = numeric_tensor_for_plot(path, name)?;
        if points.len() == 0 {
            continue;
        }
        let &[rows, d] = points.shape() else {
            return Err(invalid(name, "expected vertex matrices"));
        };
        if !(2..=3).contains(&d) || dimensions.is_some_and(|prior| prior != d) {
            return Err(invalid(
                name,
                "each path must have the same two or three columns",
            ));
        }
        dimensions = Some(d);
        for col in tensor_values_f64(&points).chunks_exact(rows) {
            lines.push(Value::Tensor(
                Tensor::new(col.to_vec(), vec![rows, 1]).map_err(|e| invalid(name, e))?,
            ));
        }
        lines.extend(data.iter().skip(n).cloned());
    }
    let forwarded = BuiltinArguments::from_borrowed(&lines, runtime.as_ref())?;
    work.check()?;
    let result = match dimensions {
        Some(3) => super::plot3::plot3_builtin(runtime.clone(), forwarded).await,
        Some(_) => super::plot::plot_handles_with_runtime(runtime.as_ref(), forwarded)
            .await
            .map(super::plot::line_handles_value),
        None => Tensor::new(vec![], vec![0, 1])
            .map(Value::Tensor)
            .map_err(|e| invalid(name, e)),
    };
    work.finish(result)
}

struct Axis {
    knots: Vec<f64>,
    stride: usize,
}
impl Axis {
    fn locate(&self, x: f64) -> Option<(usize, f64)> {
        let a = &self.knots;
        let last = a.len() - 1;
        if !x.is_finite() || x < a[0].min(a[last]) || x > a[0].max(a[last]) {
            return None;
        }
        let increasing = a[0] < a[last];
        let k = a
            .partition_point(|&v| if increasing { v <= x } else { v >= x })
            .saturating_sub(1)
            .min(last - 1);
        Some((k * self.stride, (x - a[k]) / (a[k + 1] - a[k])))
    }
}
struct Grid {
    axes: Vec<Axis>,
    values: Vec<Vec<f64>>,
}
impl Grid {
    // Bilinear or trilinear interpolation. A zero-weight neighbor may be NaN.
    fn at(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let mut offset = 0;
        let mut fraction = [0.; 3];
        for (j, a) in self.axes.iter().enumerate() {
            let (base, t) = a.locate(p[j])?;
            offset += base;
            fraction[j] = t;
        }
        let mut value = [0.; 3];
        for mask in 0..(1 << self.axes.len()) {
            let mut index = offset;
            let mut weight = 1.;
            for (j, a) in self.axes.iter().enumerate() {
                if mask & (1 << j) == 0 {
                    weight *= 1. - fraction[j]
                } else {
                    index += a.stride;
                    weight *= fraction[j]
                }
            }
            if weight != 0. {
                for (j, field) in self.values.iter().enumerate() {
                    value[j] += weight * field[index];
                }
            }
        }
        Some(value)
    }
    fn trace(
        &self,
        mut p: [f64; 3],
        step: f64,
        limit: usize,
        work: &CoordinateWork<'_>,
        name: &str,
    ) -> BuiltinResult<Value> {
        let d = self.axes.len();
        let mut path = Vec::new();
        while path.len() < limit {
            if path.len() % 256 == 0 {
                work.check_invocation()?;
            }
            let Some(v) = self.at(p) else { break };
            if v.iter().any(|x| !x.is_finite()) {
                break;
            }
            if path.len() >= 2 && path[path.len() - 2] == p {
                break;
            }
            path.push(p);
            let norm = v[0].hypot(v[1]).hypot(v[2]);
            if norm == 0. {
                break;
            }
            let dir = v.map(|x| x / norm);
            let predictor = std::array::from_fn(|j| p[j] + step * dir[j]);
            let next = if let Some(w) = self.at(predictor) {
                let length = w[0].hypot(w[1]).hypot(w[2]);
                if length == 0. || !length.is_finite() {
                    predictor
                } else {
                    std::array::from_fn(|j| p[j] + 0.5 * step * (dir[j] + w[j] / length))
                }
            } else {
                predictor
            };
            if next == p {
                break;
            }
            p = next;
        }
        let values = (0..d)
            .flat_map(|j| path.iter().map(move |p| p[j]))
            .collect();
        Tensor::new(values, vec![path.len(), d])
            .map(Value::Tensor)
            .map_err(|e| invalid(name, e))
    }
}
fn integrate(
    t: &[Tensor],
    form: StreamGridForm,
    name: &str,
    work: &CoordinateWork<'_>,
) -> BuiltinResult<Vec<Value>> {
    let d = form.dimensions;
    let first = if form.explicit { d } else { 0 };
    let shape = t[0].shape();
    let fail = |e: &str| invalid(name, e);
    if shape.len() != d
        || shape.iter().any(|n| *n < 2)
        || t[..first + d].iter().any(|v| v.shape() != shape)
    {
        return Err(fail(
            "expected matching grids with at least two points per dimension",
        ));
    }
    let (step, limit) = if form.options {
        let opt = &t[first + 2 * d];
        let numbers = tensor_values_f64(opt);
        if opt.shape().len() > 2
            || !(1..=2).contains(&numbers.len())
            || !numbers[0].is_finite()
            || numbers[0] <= 0.
        {
            return Err(fail("expected a positive step or [step maxvert]"));
        }
        let limit = numbers.get(1).copied().unwrap_or(10000.);
        if limit.fract() != 0. || limit < 1. || limit >= usize::MAX as f64 {
            return Err(fail("expected a positive integer vertex limit"));
        }
        (numbers[0], limit as usize)
    } else {
        (0.1, 10000)
    };
    let mut axes = Vec::new();
    for j in 0..d {
        let k = [1, 0, 2][j];
        let stride = shape[..k].iter().product::<usize>();
        let size = shape[k];
        let knots = if form.explicit {
            let grid = tensor_values_f64(&t[j]);
            let a = (0..size).map(|i| grid[i * stride]).collect::<Vec<_>>();
            if !a.iter().all(|v| v.is_finite())
                || !(a.windows(2).all(|v| v[1] > v[0]) || a.windows(2).all(|v| v[1] < v[0]))
                || grid
                    .iter()
                    .enumerate()
                    .any(|(i, &v)| v != a[i / stride % size])
            {
                return Err(fail("coordinates must form a strictly monotone meshgrid"));
            }
            a
        } else {
            (1..=size).map(|i| i as f64).collect()
        };
        axes.push(Axis { knots, stride });
    }
    let grid = Grid {
        axes,
        values: t[first..first + d].iter().map(tensor_values_f64).collect(),
    };
    let seeds = &t[first + d..first + 2 * d];
    let non_scalar = seeds.iter().find(|t| t.len() != 1);
    if seeds.iter().any(|s| {
        s.shape().len() > 2 || s.len() != 1 && non_scalar.is_some_and(|t| t.shape() != s.shape())
    }) {
        return Err(fail(
            "starting coordinates must be scalar or have equal shapes",
        ));
    }
    let count = non_scalar.map_or(1, |s| s.len());
    let starts = seeds.iter().map(tensor_values_f64).collect::<Vec<_>>();
    (0..count)
        .map(|i| {
            let mut p = [0.; 3];
            for (j, a) in starts.iter().enumerate() {
                p[j] = if a.len() == 1 { a[0] } else { a[i] };
            }
            grid.trace(p, step, limit, work, name)
        })
        .collect()
}
