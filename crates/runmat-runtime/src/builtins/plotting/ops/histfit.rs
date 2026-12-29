//! Frequency bars overlaid with a fitted density on the same axes.
use super::{
    coordinate_admission::CoordinateWork, op_common::axes_target::prepare_axes_call,
    patch::numeric_tensor_for_plot, plotting_error, state::PreparedPlotTarget,
};
use crate::builtins::common::{tensor::tensor_values_f64, validation::value_text_scalar_string};
use crate::builtins::stats::summary::{fitted_distribution::mle::fitted_density, ksdensity};
use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_macros::runtime_builtin;
use runmat_plot::plots::{LinePlot, LineStyle};
use runmat_value::{Tensor, Value};

const NAME: &str = "histfit";
// Bound explicit plot geometry before allocating bins or a discrete support.
const MAX_POINTS: usize = 1_000_000;

fn invalid(detail: &str) -> crate::RuntimeError {
    plotting_error(NAME, format!("histfit: {detail}"))
}

fn bin_count(value: Option<&Value>, n: usize) -> BuiltinResult<usize> {
    let default = (n as f64).sqrt().ceil() as usize;
    let Some(value) = value else {
        return Ok(default);
    };
    let t = numeric_tensor_for_plot(value.clone(), NAME)?;
    if t.integer_storage().is_none() {
        match t.len() {
            0 => return Ok(default),
            1 => {
                let count = crate::builtins::common::tensor::tensor_value_f64(&t, 0);
                if count.fract() == 0. && (1.0..=MAX_POINTS as f64).contains(&count) {
                    return Ok(count as usize);
                }
            }
            _ => {}
        }
    }
    Err(invalid(
        "expected [] or a positive integer bin count up to 1000000",
    ))
}

fn column(data: &[f64]) -> BuiltinResult<Value> {
    Tensor::new(data.to_vec(), vec![data.len(), 1])
        .map(Value::Tensor)
        .map_err(|e| invalid(&e.to_string()))
}

async fn curve(
    runtime: Option<&RuntimeContext>,
    sample: &[f64],
    dist: &str,
    width: f64,
) -> BuiltinResult<(Vec<f64>, Vec<f64>)> {
    let (lo, hi) = sample
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    let points: Vec<_> = if matches!(
        dist,
        "negative binomial" | "negativebinomial" | "nbin" | "poisson"
    ) {
        if lo < 0. || hi - lo >= MAX_POINTS as f64 || sample.iter().any(|x| x.fract() != 0.) {
            return Err(invalid(
                "expected nonnegative integer observations spanning at most 1000000 values",
            ));
        }
        (0..=(hi - lo) as usize).map(|i| lo + i as f64).collect()
    } else {
        (0..100)
            .map(|i| lo + (hi - lo) * (i as f64 / 99.))
            .collect()
    };
    let mut density = if dist == "kernel" {
        let inputs =
            BuiltinArguments::from_borrowed(&[column(sample)?, column(&points)?], runtime)?;
        let _output = crate::output_count::push_output_count(Some(1))?;
        let Value::OutputList(outputs) = ksdensity::evaluate(runtime, inputs).await? else {
            return Err(invalid("missing kernel density"));
        };
        let Some(Value::Tensor(t)) = outputs.first() else {
            return Err(invalid("invalid kernel density"));
        };
        tensor_values_f64(t)
    } else {
        fitted_density(runtime, sample, dist, &points).await?
    };
    // Counts, rather than relative frequencies, give the histogram area n*width.
    for y in &mut density {
        *y *= sample.len() as f64 * width;
    }
    if !density.iter().any(|y| y.is_finite()) {
        return Err(invalid("sample has no finite fitted density"));
    }
    Ok((points, density))
}

#[runtime_builtin(
    name = "histfit",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::plotting::histfit"
)]
pub async fn histfit_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(),Some(n) if n>1) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:plotting:TooManyOutputs",
            "histfit: expected at most one output",
        ));
    }
    let runtime = runtime.as_ref();
    let work = CoordinateWork::admit(runtime, NAME)?;
    let (prepared, inputs) = prepare_axes_call(runtime, NAME, args.view())?;
    if !(1..=3).contains(&inputs.len()) {
        return Err(invalid(
            "expected a vector, optional bin count and distribution",
        ));
    }
    let dist = match inputs.get(2) {
        None => "normal".to_owned(),
        Some(v) => value_text_scalar_string(v)
            .ok_or_else(|| invalid("expected a distribution name"))?
            .trim()
            .to_ascii_lowercase(),
    };
    if matches!(inputs[0], Value::GpuTensor(_)) && matches!(dist.as_str(), "rician" | "stable") {
        return Err(invalid("Rician and stable fits require host observations"));
    }
    let data = numeric_tensor_for_plot(inputs[0].clone(), NAME)?;
    if data.integer_storage().is_some()
        || data.shape().len() > 2
        || data.shape().iter().filter(|&&n| n > 1).count() > 1
    {
        return Err(invalid("expected a real single or double vector"));
    }
    let mut sample = tensor_values_f64(&data);
    sample.retain(|x| !x.is_nan());
    if sample.is_empty() || sample.iter().any(|x| !x.is_finite()) {
        return Err(invalid("expected finite observations after omitting NaN"));
    }
    let count = bin_count(inputs.get(1), sample.len())?;
    let (bar, width) = super::hist::frequency_chart(&sample, count)?;
    let (x, y) = curve(runtime, &sample, &dist, width).await?;
    let line = LinePlot::new(x, y)
        .map_err(|e| invalid(&e.to_string()))?
        .with_style(glam::Vec4::new(1., 0., 0., 1.), 2., LineStyle::Solid);
    work.check()?;
    let explicit = prepared.is_explicit();
    let map = |e| super::properties::map_figure_error(NAME, e);
    let target = PreparedPlotTarget::prepare(prepared.resolve(NAME)?, explicit).map_err(map)?;
    let mut objects = None;
    let result = target.render(runtime, NAME, Default::default(), |figure, axes| {
        let bars = figure.add_bar_chart_on_axes(bar, axes);
        let fit = figure.add_line_plot_on_axes(line, axes);
        objects = Some((axes, bars, fit));
        Ok(())
    });
    if let Err(err) = result {
        if !super::state::presentation_unavailable(&err) {
            return Err(err);
        }
    }
    let (axes, bars, fit) = objects.ok_or_else(|| invalid("failed to create plot"))?;
    let handles = [
        target.register_bar(axes, bars).map_err(map)?,
        target.register_line(axes, fit).map_err(map)?,
    ];
    work.finish(column(&handles))
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;

    #[test]
    fn density_uses_bar_area_and_sample_standard_deviation() {
        let sample = [1., 2., 3.];
        assert_eq!(bin_count(None, sample.len()).unwrap(), 2);
        assert!(bin_count(Some(&Value::Num(1.5)), sample.len()).is_err());
        let (bars, width) = super::super::hist::frequency_chart(&sample, 2).unwrap();
        assert_eq!(bars.values().unwrap(), &[1., 2.]);
        assert_eq!(bars.positions().unwrap(), &[1.5, 2.5]);
        let (x, y) = block_on(curve(None, &sample, "normal", width)).unwrap();
        let expected = 3. * (-0.5f64).exp() / std::f64::consts::TAU.sqrt();
        assert_eq!((x[0], x[99]), (1., 3.));
        assert!((y[0] - expected).abs() < 1e-12);
        let (x, y) = block_on(curve(None, &sample, "poisson", width)).unwrap();
        assert_eq!(x, sample);
        assert!((y[0] - 6. * (-2.0f64).exp()).abs() < 1e-12);
    }
}
