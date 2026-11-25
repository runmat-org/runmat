//! Point estimates and confidence intervals through shared distribution numerics.

use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_of;
use crate::call::BuiltinArguments;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::ExecutionServiceError;
use runmat_builtins::DistributionTail;
use runmat_macros::runtime_builtin;

mod closed_form;
mod optimized;

use closed_form::ClosedFamily;
use optimized::OptimizedFamily;

const MLE: FitPurpose = FitPurpose::Mle;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MleFamily {
    /// Families shared with fitdist and the distribution objects.
    Shared(DistributionKind),
    /// Families whose estimates and intervals have closed forms.
    Closed(ClosedFamily),
    /// Families fitted by a likelihood search on the shared Nelder-Mead engine.
    Optimized(OptimizedFamily),
}

#[runtime_builtin(
    name = "mle",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::stats::summary::fitted_distribution::mle"
)]
async fn mle_builtin(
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
        trials,
        mu,
        theta,
        frequency,
        alpha,
    } = parse_options(&options)?;
    let check_cancelled = || {
        if runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime.as_ref()))
        } else {
            Ok(())
        }
    };
    let family = match family {
        MleFamily::Shared(kind) => kind,
        MleFamily::Closed(closed) => {
            let fit = closed_form::fit(
                closed,
                closed_form::Observations {
                    data,
                    frequency,
                    trials,
                    mu,
                },
                alpha,
                outputs == 2,
                &check_cancelled,
            )?;
            check_cancelled()?;
            return closed_form::publish(fit);
        }
        MleFamily::Optimized(optimized) => {
            let rows = optimized::Rows::new(data, frequency, theta, &check_cancelled)?;
            let fit =
                optimized::fit(optimized, rows, alpha, outputs == 2, runtime.as_ref()).await?;
            check_cancelled()?;
            return closed_form::publish(closed_form::ClosedFit {
                parameters: fit.parameters,
                interval: fit.interval,
            });
        }
    };
    let sample = parse_weighted_sample(data, frequency, MLE, check_cancelled)?;
    let fit = if outputs == 2 {
        fit_with_mle_interval_information(family, &sample, check_cancelled)
            .map(|(parameters, information)| (parameters, Some(information)))
    } else {
        fit_parameters(family, &sample, check_cancelled).map(|parameters| (parameters, None))
    };
    check_cancelled()?;
    let (parameters, information) = fit?;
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
    let confidence = if let Some(information) = information {
        Some(confidence_interval(
            family,
            &parameters,
            information,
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
    information: MleIntervalInformation,
    observations: f64,
    alpha: f64,
    poll: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Tensor> {
    let tail = 0.5 * alpha;
    if tail == 0.0 {
        return Err(MLE.numerical("confidence tail is below the double-precision range"));
    }
    let gamma = |shape, side| gamma_pivot(tail, shape, side, &poll);
    let (data, width) = match (family, estimates, information) {
        (
            DistributionKind::Normal | DistributionKind::Lognormal,
            &[mu, sigma],
            MleIntervalInformation::ContinuousPivot,
        ) => {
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
        (DistributionKind::Exponential, &[mean], MleIntervalInformation::ContinuousPivot) => {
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
        (DistributionKind::Poisson, &[_], MleIntervalInformation::PoissonCount(count)) => {
            // The sum of independent Poisson counts has rate N*lambda.
            // Invert the exact lower and upper tails via Gamma(S,1) and
            // Gamma(S+1,1). Use the sum itself instead of rounding N*phat.
            const INTEGER_LIMIT: f64 = (1_u64 << f64::MANTISSA_DIGITS) as f64;
            if count >= INTEGER_LIMIT || observations >= INTEGER_LIMIT {
                return Err(MLE.numerical(
                    "Poisson confidence intervals require exactly representable aggregate counts",
                ));
            }
            let lo = if count == 0.0 {
                0.0
            } else {
                gamma(count, DistributionTail::Lower)? / observations
            };
            let hi = gamma(count + 1.0, DistributionTail::Upper)? / observations;
            if (count > 0.0 && lo == 0.0) || hi == 0.0 {
                return Err(MLE.numerical("Poisson confidence bound is below the double range"));
            }
            (vec![lo, hi], 1)
        }
        (
            DistributionKind::Gamma | DistributionKind::Weibull,
            &[first, second],
            MleIntervalInformation::LogStandardErrors([first_error, second_error]),
        ) => {
            poll()?;
            let critical = -distribution_math::standard_normal_inv(tail);
            let [first_lo, first_hi] = log_wald_interval(first, first_error, critical)?;
            let [second_lo, second_hi] = log_wald_interval(second, second_error, critical)?;
            (vec![first_lo, first_hi, second_lo, second_hi], 2)
        }
        _ => {
            return Err(internal_for(
                "mle",
                "mle: inconsistent confidence interval information",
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

/// Quantile of Gamma(shape, 1) with `tail` probability on the given side.
pub(super) fn gamma_pivot(
    tail: f64,
    shape: f64,
    side: DistributionTail,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<f64> {
    let upper = side == DistributionTail::Upper;
    let quantile = invert_positive_tail(
        tail,
        shape,
        side,
        |x| {
            distribution_math::checked_regularized_gamma_tail(shape, x, upper)
                .ok_or_else(|| MLE.numerical("confidence-interval gamma pivot did not converge"))
        },
        poll,
    )?;
    if quantile.is_finite() && quantile >= f64::MIN_POSITIVE {
        Ok(quantile)
    } else {
        Err(MLE.numerical("confidence-interval gamma pivot is outside the double-precision range"))
    }
}

pub(super) fn log_wald_interval(
    estimate: f64,
    error: f64,
    critical: f64,
) -> BuiltinResult<[f64; 2]> {
    let width = critical * error;
    if !width.is_finite() || width < 0.0 || error <= 0.0 {
        return Err(MLE.numerical("confidence-interval information is outside the double range"));
    }
    let bound = |delta: f64| {
        let factor = delta.exp();
        if factor.is_normal() {
            estimate * factor
        } else {
            // Scale in log space if the factor alone is not representable.
            (estimate.ln() + delta).exp()
        }
    };
    let bounds = [bound(-width), bound(width)];
    if bounds[0] <= 0.0 {
        return Err(MLE.numerical("confidence bound is below the double-precision range"));
    }
    Ok(bounds)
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
    family: MleFamily,
    trials: Option<&'a [f64]>,
    mu: Option<f64>,
    theta: f64,
    frequency: Option<&'a [f64]>,
    alpha: f64,
}

fn parse_options(options: &BuiltinArguments) -> BuiltinResult<Options<'_>> {
    if !options.len().is_multiple_of(2) {
        return Err(MLE.invalid("name-value options must be paired"));
    }
    let mut family = None;
    let mut trials = None;
    let mut mu = None;
    let mut theta = None;
    let mut frequency = None;
    let mut alpha = None;
    let mut values = options.iter();
    while let (Some(key), Some(value)) = (values.next(), values.next()) {
        let key = option_text(key, "option names")?;
        match key.as_str() {
            "distribution" if family.is_none() => {
                let name = option_text(value, "Distribution")?;
                family = Some(match name.as_str() {
                    "normal" => MleFamily::Shared(DistributionKind::Normal),
                    "lognormal" => MleFamily::Shared(DistributionKind::Lognormal),
                    "exponential" => MleFamily::Shared(DistributionKind::Exponential),
                    "poisson" => MleFamily::Shared(DistributionKind::Poisson),
                    "gamma" => MleFamily::Shared(DistributionKind::Gamma),
                    "weibull" | "wbl" => MleFamily::Shared(DistributionKind::Weibull),
                    other => match ClosedFamily::from_name(other) {
                        Some(closed) => MleFamily::Closed(closed),
                        None if OptimizedFamily::from_name(other).is_some() => {
                            MleFamily::Optimized(
                                OptimizedFamily::from_name(other).expect("matched family"),
                            )
                        }
                        None => {
                            return Err(unsupported(format_args!(
                                "Distribution '{name}' is not supported yet"
                            )))
                        }
                    },
                });
            }
            "ntrials" if trials.is_none() => {
                trials = Some(host_double_vector(value, "NTrials")?);
            }
            "mu" if mu.is_none() => {
                let values = host_double_vector(value, "mu")?;
                let [value] = values else {
                    return Err(MLE.invalid("mu must be a finite real scalar"));
                };
                if !value.is_finite() {
                    return Err(MLE.invalid("mu must be a finite real scalar"));
                }
                mu = Some(*value);
            }
            "theta" if theta.is_none() => {
                let values = host_double_vector(value, "Theta")?;
                let [value] = values else {
                    return Err(MLE.invalid("Theta must be a finite real scalar"));
                };
                if !value.is_finite() {
                    return Err(MLE.invalid("Theta must be a finite real scalar"));
                }
                theta = Some(*value);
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
            "distribution" | "frequency" | "alpha" | "ntrials" | "mu" | "theta" => {
                return Err(MLE.invalid(format_args!("option '{key}' may be specified only once")));
            }
            "censoring" | "truncationbounds" | "pdf" | "cdf" | "logpdf" | "logsf"
            | "nloglf" | "start" | "lowerbound" | "upperbound" | "options" | "optimfun" => {
                return Err(unsupported(format_args!(
                    "option '{key}' is not supported yet"
                )));
            }
            _ => return Err(MLE.invalid(format_args!("unknown option '{key}'"))),
        }
    }
    let family = family.unwrap_or(MleFamily::Shared(DistributionKind::Normal));
    if trials.is_some() && family != MleFamily::Closed(ClosedFamily::Binomial) {
        return Err(MLE.invalid("NTrials applies only to the Binomial distribution"));
    }
    if mu.is_some() && family != MleFamily::Closed(ClosedFamily::HalfNormal) {
        return Err(MLE.invalid("mu applies only to the Half Normal distribution"));
    }
    if theta.is_some()
        && family != MleFamily::Optimized(OptimizedFamily::GeneralizedPareto)
    {
        return Err(MLE.invalid("Theta applies only to the Generalized Pareto distribution"));
    }
    Ok(Options {
        family,
        trials,
        mu,
        theta: theta.unwrap_or(0.0),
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
