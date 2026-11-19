//! Point estimates through the shared fitted-distribution numerical owner.

use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_of;
use crate::call::BuiltinArguments;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::ExecutionServiceError;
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
    if requested_outputs.unwrap_or(1) > 1 {
        return Err(unsupported(
            "confidence-interval output is not supported yet",
        ));
    }
    let data = host_double_vector(&data, "observations")?;
    require_unbounded_workspace(
        runtime.as_ref(),
        "mle",
        "fitting workspace is not available under a finite host-memory policy",
    )?;
    let (family, frequency) = parse_options(&options)?;
    let check_cancelled = || {
        if runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime.as_ref()))
        } else {
            Ok(())
        }
    };
    let sample = parse_weighted_sample(data, frequency, MLE, check_cancelled)?;
    let parameters = fit_parameters(family, &sample);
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
    match parameters.as_slice() {
        [parameter] => Ok(Value::Num(*parameter)),
        _ => {
            let width = parameters.len();
            Tensor::new(parameters, vec![1, width])
                .map(Value::Tensor)
                .map_err(|message| internal_for("mle", format!("mle: {message}")))
        }
    }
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

fn parse_options(options: &BuiltinArguments) -> BuiltinResult<(DistributionKind, Option<&[f64]>)> {
    if options.len() % 2 != 0 {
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
                    _ => {
                        return Err(unsupported(format_args!(
                            "Distribution '{name}' is not supported; use Normal, Lognormal, Exponential, or Poisson"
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
    Ok((family.unwrap_or(DistributionKind::Normal), frequency))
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
