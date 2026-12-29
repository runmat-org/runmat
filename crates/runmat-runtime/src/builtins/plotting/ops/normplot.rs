//! Normal probability axes use normal scores with probability tick labels.
use super::{
    coordinate_admission::CoordinateWork,
    op_common::{polar::tensor_columns, split_leading_axes_arguments},
    patch::numeric_tensor_for_plot,
    plotting_error,
};
use crate::builtins::stats::summary::distribution_math::standard_normal_inv as score;
use crate::{call::BuiltinArguments, BuiltinResult};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Tensor, Value};

const NAME: &str = "normplot";
fn column(x: Vec<f64>) -> BuiltinResult<Value> {
    let n = x.len();
    Tensor::new(x, vec![n, 1])
        .map(Value::Tensor)
        .map_err(|e| plotting_error(NAME, e.to_string()))
}

// The sample at zero-based index i has cumulative probability (i+0.5)/n.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let i = (p * sorted.len() as f64 - 0.5).clamp(0., (sorted.len() - 1) as f64);
    let a = sorted[i.floor() as usize];
    let b = sorted[i.ceil() as usize];
    a * (1. - i.fract()) + b * i.fract()
}

#[runtime_builtin(
    name = "normplot",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::normplot"
)]
pub async fn normplot_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n>1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "normplot: expected at most one output".to_string(),
        ));
    }
    let work = CoordinateWork::admit(runtime.as_ref(), NAME)?;
    let (axes, data) = split_leading_axes_arguments(args.fork(), NAME)?;
    let invalid = || {
        plotting_error(
            NAME,
            "normplot: expected a real vector or matrix with finite observations in each column",
        )
    };
    if data.len() != 1 {
        return Err(invalid());
    }
    let t = numeric_tensor_for_plot(data[0].clone(), NAME)?;
    if t.len() == 0 || t.shape().len() > 2 {
        return Err(invalid());
    }
    let target = || {
        if axes.is_some() {
            vec![args[0].clone()]
        } else {
            Vec::new()
        }
    };
    let mut lines = target();
    let mut fits = Vec::new();
    let mut extensions = Vec::new();
    let q = score(0.75);
    for (i, mut x) in tensor_columns(&t).into_iter().enumerate() {
        work.check()?;
        x.retain(|v| !v.is_nan());
        if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        x.sort_by(f64::total_cmp);
        let n = x.len();
        let y = (0..n)
            .map(|k| score((k as f64 + 0.5) / n as f64))
            .collect::<Vec<_>>();
        let (a, b) = (quantile(&x, 0.25), quantile(&x, 0.75));
        let (lo, hi) = (x[0], x[n - 1]);
        let scale = a.abs().max(b.abs());
        let extrapolate = |v: f64| {
            if (b - a).is_finite() && (v - a).is_finite() {
                q * (2. * ((v - a) / (b - a)) - 1.)
            } else {
                q * (2. * ((v / scale - a / scale) / (b / scale - a / scale)) - 1.)
            }
        };
        let (bottom, top) = if a == b {
            (y[0].min(-q), y[n - 1].max(q))
        } else {
            (extrapolate(lo), extrapolate(hi))
        };
        let color = ["b", "r", "g", "m", "c", "k"][i % 6];
        lines.extend([column(x)?, column(y)?, Value::string(format!("{color}+"))]);
        fits.extend([
            column(vec![a, b])?,
            column(vec![-q, q])?,
            Value::string(format!("{color}-")),
        ]);
        extensions.extend([
            column(vec![
                if a == b { a } else { lo },
                a,
                f64::NAN,
                b,
                if a == b { b } else { hi },
            ])?,
            column(vec![bottom, -q, f64::NAN, q, top])?,
            Value::string(format!("{color}--")),
        ]);
    }
    lines.extend(fits);
    lines.extend(extensions);
    let h = super::plot::plot_handles_with_runtime(
        runtime.as_ref(),
        BuiltinArguments::from_borrowed(&lines, runtime.as_ref())?,
    )
    .await?;
    let ticks = [
        0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999,
    ];
    let decorate = |arg: Value| {
        let mut v = target();
        v.push(arg);
        BuiltinArguments::from_borrowed(&v, runtime.as_ref())
    };
    // Only the outer plot returns handles. Axis setters run as statements.
    let _axis_outputs = crate::output_count::push_output_count(Some(0))?;
    super::yticks::yticks_builtin_registered(
        runtime.clone(),
        decorate(column(ticks.iter().copied().map(score).collect())?)?,
    )?;
    let labels = ticks.iter().map(|p| Value::string(p.to_string())).collect();
    let cell = CellArray::new(labels, 1, ticks.len()).map_err(|_| invalid())?;
    super::yticklabels::yticklabels_builtin_registered(
        runtime.clone(),
        decorate(Value::Cell(cell))?,
    )?;
    super::xlabel::xlabel_builtin(decorate(Value::string("Data".to_owned()))?)?;
    super::ylabel::ylabel_builtin(decorate(Value::string("Probability".to_owned()))?)?;
    super::title::title_outputs_builtin(decorate(Value::string(
        "Normal Probability Plot".to_owned(),
    ))?)?;
    Ok(super::plot::line_handles_value(h))
}
