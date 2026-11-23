//! Point estimates and exact intervals through shared distribution numerics.

use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_of;
use crate::call::BuiltinArguments;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::ExecutionServiceError;
use runmat_builtins::DistributionTail;
use runmat_macros::runtime_builtin;

const MLE: FitPurpose = FitPurpose::Mle;

#[runtime_builtin(
    name = "mle",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::stats::summary::fitted_distribution::mle"
)]
fn mle_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    data: Value,
    options: BuiltinArguments,
) -> BuiltinResult<Value> {
    let outputs = requested_outputs.unwrap_or(1);
    if outputs > 2 {
        return Err(MLE.invalid("at most two outputs may be requested"));
    }
    let data = host_double_vector(&data, "observations")?;
    require_unbounded_workspace(
        runtime.as_ref(),
        "mle",
        "fitting workspace is not available under a finite host-memory policy",
    )?;
    let Options {
        family,
        frequency,
        alpha,
    } = parse_options(&options)?;
    if outputs == 2
        && matches!(
            family,
            DistributionKind::Poisson | DistributionKind::Gamma | DistributionKind::Weibull
        )
    {
        return Err(unsupported(format_args!(
            "{} confidence intervals are not supported yet",
            family.canonical_name()
        )));
    }
    let check_cancelled = || {
        if runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime.as_ref()))
        } else {
            Ok(())
        }
    };
    let sample = parse_weighted_sample(data, frequency, MLE, check_cancelled)?;
    let parameters = fit_parameters(family, &sample, check_cancelled);
    check_cancelled()?;
    let parameters = parameters?;
    if !parameters.iter().all(|parameter| parameter.is_finite()) {
        return Err(MLE.numerical("parameter estimate is outside the finite double range"));
    }
    if matches!(
        family,
        DistributionKind::Normal | DistributionKind::Lognormal
    ) && matches!(parameters.as_slice(), [_, scale] if *scale == 0.0)
    {
        return Err(unsupported(
            "zero-scale Normal and Lognormal fits are not supported yet",
        ));
    }
    let confidence = if outputs == 2 {
        Some(confidence_interval(
            family,
            &parameters,
            sample.total_weight,
            alpha,
            check_cancelled,
        )?)
    } else {
        None
    };
    check_cancelled()?;
    let point = match parameters.as_slice() {
        [parameter] => Ok(Value::Num(*parameter)),
        _ => {
            let width = parameters.len();
            Tensor::new(parameters, vec![1, width])
                .map(Value::Tensor)
                .map_err(|message| internal_for("mle", format!("mle: {message}")))
        }
    }?;
    Ok(match confidence {
        None => point,
        Some(interval) => Value::output_list(vec![point, Value::Tensor(interval)]),
    })
}

fn confidence_interval(
    family: DistributionKind,
    estimates: &[f64],
    observations: f64,
    alpha: f64,
    poll: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Tensor> {
    let tail = 0.5 * alpha;
    if tail == 0.0 {
        return Err(MLE.numerical("confidence tail is below the double-precision range"));
    }
    let gamma = |shape, side| {
        let upper = side == DistributionTail::Upper;
        let quantile = invert_positive_tail(
            tail,
            shape,
            side,
            |x| {
                distribution_math::checked_regularized_gamma_tail(shape, x, upper).ok_or_else(
                    || MLE.numerical("confidence-interval gamma pivot did not converge"),
                )
            },
            &poll,
        )?;
        if quantile.is_finite() && quantile >= f64::MIN_POSITIVE {
            Ok(quantile)
        } else {
            Err(MLE
                .numerical("confidence-interval gamma pivot is outside the double-precision range"))
        }
    };
    let (data, width) = match (family, estimates) {
        (DistributionKind::Normal | DistributionKind::Lognormal, &[mu, sigma]) => {
            // For logged observations Lognormal has the same pivots as Normal.
            // The point estimate divides SSE by N; the t and chi-square pivots
            // use N-1 degrees of freedom and the same SSE.
            let df = observations - 1.0;
            if df <= 0.0 {
                return Err(
                    MLE.invalid("Normal and Lognormal intervals require at least two observations")
                );
            }
            let upper = gamma(df / 2.0, DistributionTail::Upper)?;
            let lower = gamma(df / 2.0, DistributionTail::Lower)?;
            poll()?;
            let t = distribution_math::student_t_inv_upper_tail(tail, df);
            let half = sigma * (t / df.sqrt());
            let numerator = (observations * 0.5).sqrt();
            let lower_scale = sigma * (numerator / upper.sqrt());
            let upper_scale = sigma * (numerator / lower.sqrt());
            if lower_scale == 0.0 || upper_scale == 0.0 {
                return Err(MLE.numerical("confidence scale is below the double-precision range"));
            }
            (vec![mu - half, mu + half, lower_scale, upper_scale], 2)
        }
        (DistributionKind::Exponential, &[mean]) => {
            // Sum(X)/mu follows Gamma(N, 1) for N uncensored observations.
            let upper = gamma(observations, DistributionTail::Upper)?;
            let lower = gamma(observations, DistributionTail::Lower)?;
            let lo = mean * (observations / upper);
            let hi = mean * (observations / lower);
            if lo == 0.0 || hi == 0.0 {
                return Err(MLE.numerical("confidence mean is below the double-precision range"));
            }
            (vec![lo, hi], 1)
        }
        _ => {
            return Err(unsupported(
                "confidence intervals are not supported for this family",
            ))
        }
    };
    if !data.iter().all(|bound| bound.is_finite())
        || data.chunks_exact(2).any(|bounds| bounds[0] > bounds[1])
    {
        return Err(MLE.numerical("confidence bounds are outside the double-precision range"));
    }
    Tensor::new(data, vec![2, width])
        .map_err(|message| internal_for("mle", format!("mle: {message}")))
}

fn host_double_vector<'a>(value: &'a Value, role: &str) -> BuiltinResult<&'a [f64]> {
    match value {
        Value::Num(value) => Ok(std::slice::from_ref(value)),
        Value::Tensor(tensor) => {
            let shape = tensor.shape();
            if shape.iter().skip(2).any(|&extent| extent != 1)
                || shape.iter().take(2).filter(|&&extent| extent != 1).count() > 1
            {
                return Err(MLE.invalid(format_args!("{role} must be a vector")));
            }
            tensor.as_f64_slice().ok_or_else(|| {
                MLE.invalid(format_args!("{role} must be a real host double vector"))
            })
        }
        _ => Err(MLE.invalid(format_args!("{role} must be a real host double vector"))),
    }
}

struct Options<'a> {
    family: DistributionKind,
    frequency: Option<&'a [f64]>,
    alpha: f64,
}

fn parse_options(options: &BuiltinArguments) -> BuiltinResult<Options<'_>> {
    if !options.len().is_multiple_of(2) {
        return Err(MLE.invalid("name-value options must be paired"));
    }
    let mut family = None;
    let mut frequency = None;
    let mut alpha = None;
    let mut values = options.iter();
    while let (Some(key), Some(value)) = (values.next(), values.next()) {
        let key = option_text(key, "option names")?;
        match key.as_str() {
            "distribution" if family.is_none() => {
                let name = option_text(value, "Distribution")?;
                family = Some(match name.as_str() {
                    "normal" => DistributionKind::Normal,
                    "lognormal" => DistributionKind::Lognormal,
                    "exponential" => DistributionKind::Exponential,
                    "poisson" => DistributionKind::Poisson,
                    "gamma" => DistributionKind::Gamma,
                    "weibull" | "wbl" => DistributionKind::Weibull,
                    _ => {
                        return Err(unsupported(format_args!(
                            "Distribution '{name}' is not supported; use Normal, Lognormal, Exponential, Poisson, Gamma, or Weibull"
                        )))
                    }
                });
            }
            "frequency" if frequency.is_none() => {
                frequency = Some(host_double_vector(value, "Frequency")?);
            }
            "alpha" if alpha.is_none() => {
                let values = host_double_vector(value, "Alpha")?;
                let [value] = values else {
                    return Err(MLE.invalid("Alpha must be a scalar strictly between zero and one"));
                };
                if !(0.0 < *value && *value < 1.0) {
                    return Err(MLE.invalid("Alpha must be a scalar strictly between zero and one"));
                }
                alpha = Some(*value);
            }
            "distribution" | "frequency" | "alpha" => {
                return Err(MLE.invalid(format_args!("option '{key}' may be specified only once")));
            }
            "censoring" | "truncationbounds" | "ntrials" | "theta" | "mu" | "pdf" | "cdf"
            | "logpdf" | "logsf" | "nloglf" | "start" | "lowerbound" | "upperbound" | "options"
            | "optimfun" => {
                return Err(unsupported(format_args!(
                    "option '{key}' is not supported yet"
                )));
            }
            _ => return Err(MLE.invalid(format_args!("unknown option '{key}'"))),
        }
    }
    Ok(Options {
        family: family.unwrap_or(DistributionKind::Normal),
        frequency,
        alpha: alpha.unwrap_or(0.05),
    })
}

fn option_text(value: &Value, role: &str) -> BuiltinResult<String> {
    scalar_keyword_of(value, "mle")?.ok_or_else(|| MLE.invalid(format_args!("{role} must be text")))
}

fn unsupported(message: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("mle: {message}"))
        .with_builtin("mle")
        .with_identifier("RunMat:mle:UnsupportedForm")
        .build()
}
