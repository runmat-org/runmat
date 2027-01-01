use super::*;
use crate::builtins::common::random_args::keyword_of;
use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
const NAME: &str = "smoothdata";

// Estimate the smallest useful width by comparing the energy remaining
// after averaging to the requested fraction. Prefix sums keep each trial
// linear in the number of observations along the selected dimension.
fn width(data: &[f64], shape: &[usize], axis: usize, factor: f64) -> usize {
    let n = shape.get(axis).copied().unwrap_or(1);
    if n < 2 || data.is_empty() || factor == 0. {
        return 1;
    }
    let stride = shape[..axis].iter().product::<usize>();
    let scale = data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::abs)
        .fold(0., f64::max);
    if scale == 0. {
        return 1;
    }
    let energy = |k: usize| {
        let mut sum = 0.;
        let mut prefix = vec![(0., 0usize); n + 1];
        for block in data.chunks_exact(n * stride) {
            for offset in 0..stride {
                for i in 0..n {
                    let x = block[offset + i * stride];
                    let (s, c) = prefix[i];
                    prefix[i + 1] = if x.is_finite() {
                        (s + x / scale, c + 1)
                    } else {
                        (s, c)
                    };
                }
                for i in 0..n {
                    if !block[offset + i * stride].is_finite() {
                        continue;
                    }
                    let (s, c) = prefix[i.saturating_sub(k / 2)];
                    let (t, d) = prefix[(i + k.div_ceil(2)).min(n)];
                    sum += ((t - s) / (d - c) as f64).powi(2);
                }
            }
        }
        sum
    };
    let target = (1. - factor) * energy(1);
    let mut best = (f64::INFINITY, 1);
    let (mut lo, mut hi) = (1, n);
    while lo <= hi {
        let k = lo + (hi - lo) / 2;
        let e = energy(k);
        let candidate = ((e - target).abs(), k);
        if candidate < best {
            best = candidate;
        }
        if e > target {
            lo = k + 1;
        } else {
            hi = k - 1;
        }
    }
    best.1
}

#[runtime_builtin(
    name = "smoothdata",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::math::reduction::moving::smoothdata"
)]
pub(super) async fn smoothdata_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let fail = |s: &str| invalid_argument(NAME, s);
    use runmat_builtins::{SmoothingControls, SmoothingToken};
    let tokens = args
        .iter()
        .take(SmoothingControls::MAX_CONTROLS + 1)
        .map(|arg| {
            Ok(keyword_of(arg)?
                .as_deref()
                .map_or(SmoothingToken::Value, SmoothingToken::keyword))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let plan = SmoothingControls::bind(&tokens)
        .map_err(fail)?
        .ok_or_else(|| fail("unresolved smoothing control"))?;
    let dim = plan
        .dimension
        .map(|i| tensor::parse_dimension(&args[i], NAME).map_err(|e| invalid_argument(NAME, e)))
        .transpose()?;
    let op = if plan.median {
        MovingOp::Median
    } else {
        MovingOp::Mean
    };
    let window = plan.window.map(|i| args[i].clone());
    let flag = plan.flag.map(|i| args[i].clone());
    let samples = plan.points.map(|i| args[i].clone());
    let factor = plan
        .factor
        .map(|i| {
            SmoothingControls::factor_value(
                tensor::scalar_f64_from_host_value(&args[i]).ok().flatten(),
            )
            .map_err(fail)
        })
        .transpose()?;
    let window = if let Some(w) = window {
        w
    } else {
        let host = crate::gather_if_needed_async(&value).await?;
        let x = tensor::value_into_tensor_for(NAME, host).map_err(|e| invalid_input(NAME, e))?;
        let axis = dim.unwrap_or_else(|| default_dimension(x.shape())) - 1;
        Value::Num(width(
            &x.materialize_f64(),
            x.shape(),
            axis,
            factor.unwrap_or(0.25),
        ) as f64)
    };
    let mut controls = vec![value, window.clone()];
    if let Some(d) = dim {
        controls.push(Value::Num(d as f64));
    }
    controls.push(flag.unwrap_or_else(|| Value::from("omitnan")));
    if let Some(points) = samples {
        controls.extend([Value::from("SamplePoints"), points]);
    }
    let args = BuiltinArguments::from_borrowed(&controls, runtime.as_ref())?;
    let result = dispatch::moving_builtin(runtime.as_ref(), NAME, op, args).await?;
    Ok(match crate::output_count::current_output_count() {
        None => result,
        Some(0) => Value::output_list(vec![]),
        Some(1) => Value::output_list(vec![result]),
        Some(2) => Value::output_list(vec![result, window]),
        _ => return Err(fail("expected at most two outputs")),
    })
}
