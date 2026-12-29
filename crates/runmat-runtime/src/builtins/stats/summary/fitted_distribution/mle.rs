//! Point estimates and confidence intervals through shared distribution numerics.

use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_of;
use crate::call::BuiltinArguments;
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::ExecutionServiceError;
use runmat_builtins::DistributionTail;
use runmat_macros::runtime_builtin;

mod closed_form;
mod families;
mod likelihood;
mod optimized;
mod stable;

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
    /// S(alpha, beta, gamma, delta; 0), fitted on the likelihood engine.
    Stable,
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
    // gpuArray data and option values are gathered; phat and pci return to
    // the device of the gpuArray data (or of the first gpuArray option).
    let resident = std::iter::once(&data)
        .chain(options.iter())
        .find_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        });
    let (data, options) = if resident.is_some() {
        let data = crate::dispatcher::gather_if_needed_async(&data).await?;
        let gathered = options
            .try_map_preserving_roots_async(options.len(), runtime.as_ref(), async |index| {
                crate::dispatcher::gather_if_needed_async(&options[index]).await
            })
            .await?;
        (data, gathered)
    } else {
        (data, options)
    };
    // Single data is fitted in double; phat and pci are returned as single.
    let single = super::cdf::is_single_value(&data);
    let observations = Observations::parse(&data)?;
    require_unbounded_workspace(
        runtime.as_ref(),
        "mle",
        "fitting workspace is not available under a finite host-memory policy",
    )?;
    let options = parse_options(&options)?;
    if resident.is_some() && options.family == MleFamily::Stable {
        return Err(MLE.invalid("the Stable distribution does not support gpuArray data"));
    }
    let value = fit_value(runtime.as_ref(), outputs, observations, options).await?;
    let value = if single { to_single(value)? } else { value };
    match resident {
        None => Ok(value),
        Some(handle) => {
            let restore = |value: Value| {
                crate::builtins::common::resident_output::restore_to_source_provider_protecting(
                    value,
                    Some(&handle),
                    &[],
                )
            };
            match value {
                Value::OutputList(values) => Ok(Value::output_list(
                    values
                        .iter()
                        .cloned()
                        .map(restore)
                        .collect::<BuiltinResult<Vec<_>>>()?,
                )),
                other => restore(other),
            }
        }
    }
}

/// The sample: a vector of observations, or a two-column matrix of
/// `[lower upper]` rows for interval-censored data.
struct Observations<'a> {
    values: std::borrow::Cow<'a, [f64]>,
    two_column: bool,
}

impl<'a> Observations<'a> {
    fn parse(value: &'a Value) -> BuiltinResult<Self> {
        if let Value::Tensor(tensor) = value {
            let shape = tensor.shape();
            if shape.len() == 2 && shape[1] == 2 && shape[0] != 1 {
                return Ok(Self {
                    values: host_values(value, "observations")?,
                    two_column: true,
                });
            }
        }
        Ok(Self {
            values: host_double_vector(value, "observations")?,
            two_column: false,
        })
    }
}

fn to_single(value: Value) -> BuiltinResult<Value> {
    let narrow = |value: Value| -> BuiltinResult<Value> {
        match value {
            Value::Num(v) => Tensor::from_f32(vec![v as f32], vec![1, 1]),
            Value::Tensor(t) => {
                let data = (0..t.len())
                    .map(|i| crate::builtins::common::tensor::tensor_value_f64(&t, i) as f32)
                    .collect();
                Tensor::from_f32(data, t.shape().to_vec())
            }
            other => return Ok(other),
        }
        .map(Value::Tensor)
        .map_err(|message| internal_for("mle", format!("mle: {message}")))
    };
    match value {
        Value::OutputList(values) => Ok(Value::output_list(
            values
                .iter()
                .cloned()
                .map(narrow)
                .collect::<BuiltinResult<Vec<_>>>()?,
        )),
        other => narrow(other),
    }
}

async fn fit_value(
    runtime: Option<&RuntimeContext>,
    outputs: usize,
    observations: Observations<'_>,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    let runtime = runtime.cloned();
    if options.generic(&observations) {
        return fit_generic(runtime.as_ref(), outputs, &observations, options).await;
    }
    let data: &[f64] = &observations.values;
    let Options {
        family,
        trials,
        mu,
        theta,
        frequency,
        alpha,
        ..
    } = options;
    let trials = trials.as_deref();
    let frequency = frequency.as_deref();
    let check_cancelled = || {
        if runtime.as_ref().is_some_and(RuntimeContext::is_cancelled) {
            Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime.as_ref()))
        } else {
            Ok(())
        }
    };
    let family = match family {
        MleFamily::Shared(kind) => kind,
        MleFamily::Stable => unreachable!("stable fits take the likelihood engine"),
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

fn host_double_vector<'a>(
    value: &'a Value,
    role: &str,
) -> BuiltinResult<std::borrow::Cow<'a, [f64]>> {
    if let Value::Tensor(tensor) = value {
        let shape = tensor.shape();
        if shape.iter().skip(2).any(|&extent| extent != 1)
            || shape.iter().take(2).filter(|&&extent| extent != 1).count() > 1
        {
            return Err(MLE.invalid(format_args!("{role} must be a vector")));
        }
    }
    host_values(value, role)
}

/// Real host double or single values (single values widen exactly).
fn host_values<'a>(value: &'a Value, role: &str) -> BuiltinResult<std::borrow::Cow<'a, [f64]>> {
    use std::borrow::Cow;
    match value {
        Value::Num(value) => Ok(Cow::Borrowed(std::slice::from_ref(value))),
        Value::Tensor(tensor) => {
            if let Some(values) = tensor.as_f64_slice() {
                Ok(Cow::Borrowed(values))
            } else if let Some(values) = tensor.as_f32_slice() {
                Ok(Cow::Owned(values.iter().map(|&v| f64::from(v)).collect()))
            } else {
                Err(MLE.invalid(format_args!("{role} must be real single or double values")))
            }
        }
        _ => Err(MLE.invalid(format_args!("{role} must be real single or double values"))),
    }
}

/// Censoring flags: logical, or numeric 0 (observed), 1 (right) and -1 (left).
fn censoring_flags(value: &Value) -> BuiltinResult<Vec<f64>> {
    let flags: Vec<f64> = match value {
        Value::Bool(flag) => vec![f64::from(u8::from(*flag))],
        Value::LogicalArray(array) => array.data.iter().map(|&b| f64::from(b)).collect(),
        _ => host_double_vector(value, "Censoring")?.into_owned(),
    };
    if flags.iter().any(|&c| c != 0.0 && c != 1.0 && c != -1.0) {
        return Err(MLE.invalid("Censoring values must be 0, 1 or -1"));
    }
    Ok(flags)
}

fn scalar_of(value: &Value, role: &str) -> BuiltinResult<f64> {
    match host_double_vector(value, role)?.as_ref() {
        [value] => Ok(*value),
        _ => Err(MLE.invalid(format_args!("{role} must be a scalar"))),
    }
}

struct Options<'a> {
    family: MleFamily,
    /// The Distribution text as given, for messages.
    family_name: String,
    trials: Option<std::borrow::Cow<'a, [f64]>>,
    mu: Option<f64>,
    theta: f64,
    frequency: Option<std::borrow::Cow<'a, [f64]>>,
    alpha: f64,
    censoring: Option<Vec<f64>>,
    truncation: Option<(f64, f64)>,
    custom: CustomFunctions,
    start: Option<Vec<f64>>,
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    statset: Option<&'a Value>,
    fmincon: bool,
}

#[derive(Default)]
struct CustomFunctions {
    pdf: Option<likelihood::Callable>,
    cdf: Option<likelihood::Callable>,
    logpdf: Option<likelihood::Callable>,
    logsf: Option<likelihood::Callable>,
    nloglf: Option<likelihood::Callable>,
}

impl CustomFunctions {
    fn any(&self) -> bool {
        self.pdf.is_some()
            || self.cdf.is_some()
            || self.logpdf.is_some()
            || self.logsf.is_some()
            || self.nloglf.is_some()
    }

    fn into_model(self) -> BuiltinResult<likelihood::Custom> {
        use likelihood::Custom;
        match self {
            Self {
                nloglf: Some(nloglf),
                pdf: None,
                cdf: None,
                logpdf: None,
                logsf: None,
            } => Ok(Custom::Nloglf(nloglf)),
            Self {
                pdf: Some(pdf),
                cdf,
                nloglf: None,
                logpdf: None,
                logsf: None,
            } => Ok(Custom::Density { pdf, cdf }),
            Self {
                logpdf: Some(logpdf),
                logsf,
                nloglf: None,
                pdf: None,
                cdf: None,
            } => Ok(Custom::LogDensity { logpdf, logsf }),
            _ => Err(MLE.invalid(
                "define a custom distribution by pdf (with optional cdf), logpdf (with optional logsf) or nloglf",
            )),
        }
    }
}

impl Options<'_> {
    /// Censored, truncated, interval and custom fits use the likelihood
    /// engine; complete built-in samples keep their family's own fitter.
    fn generic(&self, observations: &Observations<'_>) -> bool {
        self.family == MleFamily::Stable
            || observations.two_column
            || self.custom.any()
            || self.truncation.is_some()
            || self
                .censoring
                .as_ref()
                .is_some_and(|flags| flags.iter().any(|&c| c != 0.0))
    }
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
    let mut censoring = None;
    let mut truncation = None;
    let mut custom = CustomFunctions::default();
    let mut start = None;
    let mut lower = None;
    let mut upper = None;
    let mut statset = None;
    let mut optim_fun = None;
    let mut family_name = None;
    let mut seen = std::collections::HashSet::new();
    let mut values = options.iter();
    while let (Some(key), Some(value)) = (values.next(), values.next()) {
        let key = option_text(key, "option names")?;
        if !seen.insert(key.clone()) {
            return Err(MLE.invalid(format_args!("option '{key}' may be specified only once")));
        }
        match key.as_str() {
            "distribution" => {
                let name = option_text(value, "Distribution")?;
                family_name = Some(name.clone());
                family = Some(match name.as_str() {
                    "normal" => MleFamily::Shared(DistributionKind::Normal),
                    "lognormal" => MleFamily::Shared(DistributionKind::Lognormal),
                    "exponential" => MleFamily::Shared(DistributionKind::Exponential),
                    "poisson" => MleFamily::Shared(DistributionKind::Poisson),
                    "gamma" => MleFamily::Shared(DistributionKind::Gamma),
                    "weibull" | "wbl" => MleFamily::Shared(DistributionKind::Weibull),
                    "stable" => MleFamily::Stable,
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
            "ntrials" => trials = Some(host_double_vector(value, "NTrials")?),
            "mu" => {
                let value = scalar_of(value, "mu")?;
                if !value.is_finite() {
                    return Err(MLE.invalid("mu must be a finite real scalar"));
                }
                mu = Some(value);
            }
            "theta" => {
                let value = scalar_of(value, "Theta")?;
                if !value.is_finite() {
                    return Err(MLE.invalid("Theta must be a finite real scalar"));
                }
                theta = Some(value);
            }
            "frequency" => frequency = Some(host_double_vector(value, "Frequency")?),
            "alpha" => {
                let value = scalar_of(value, "Alpha").map_err(|_| {
                    MLE.invalid("Alpha must be a scalar strictly between zero and one")
                })?;
                if !(0.0 < value && value < 1.0) {
                    return Err(MLE.invalid("Alpha must be a scalar strictly between zero and one"));
                }
                alpha = Some(value);
            }
            "censoring" => censoring = Some(censoring_flags(value)?),
            "truncationbounds" => {
                let bounds = host_double_vector(value, "TruncationBounds")?;
                let [lo, hi] = bounds.as_ref() else {
                    return Err(MLE.invalid("TruncationBounds must be a two-element vector"));
                };
                if lo.is_nan() || hi.is_nan() || lo >= hi {
                    return Err(MLE.invalid("TruncationBounds must satisfy lower < upper"));
                }
                truncation = Some((*lo, *hi));
            }
            "pdf" => custom.pdf = Some(likelihood::Callable::parse(value, "pdf")?),
            "cdf" => custom.cdf = Some(likelihood::Callable::parse(value, "cdf")?),
            "logpdf" => custom.logpdf = Some(likelihood::Callable::parse(value, "logpdf")?),
            "logsf" => custom.logsf = Some(likelihood::Callable::parse(value, "logsf")?),
            "nloglf" => custom.nloglf = Some(likelihood::Callable::parse(value, "nloglf")?),
            "start" => start = Some(host_double_vector(value, "Start")?.into_owned()),
            "lowerbound" => lower = Some(host_double_vector(value, "LowerBound")?.into_owned()),
            "upperbound" => upper = Some(host_double_vector(value, "UpperBound")?.into_owned()),
            "options" => statset = Some(value),
            "optimfun" => {
                optim_fun = Some(match option_text(value, "OptimFun")?.as_str() {
                    "fminsearch" => false,
                    "fmincon" => true,
                    _ => return Err(MLE.invalid("OptimFun must be \"fminsearch\" or \"fmincon\"")),
                })
            }
            _ => return Err(MLE.invalid(format_args!("unknown option '{key}'"))),
        }
    }
    let family_given = family.is_some();
    let family = family.unwrap_or(MleFamily::Shared(DistributionKind::Normal));
    if trials.is_some() && family != MleFamily::Closed(ClosedFamily::Binomial) {
        return Err(MLE.invalid("NTrials applies only to the Binomial distribution"));
    }
    if mu.is_some() && family != MleFamily::Closed(ClosedFamily::HalfNormal) {
        return Err(MLE.invalid("mu applies only to the Half Normal distribution"));
    }
    if theta.is_some() && family != MleFamily::Optimized(OptimizedFamily::GeneralizedPareto) {
        return Err(MLE.invalid("Theta applies only to the Generalized Pareto distribution"));
    }
    if family_given && custom.any() {
        return Err(MLE.invalid(
            "Distribution cannot be combined with custom pdf, cdf, logpdf, logsf or nloglf functions",
        ));
    }
    Ok(Options {
        family,
        family_name: family_name.unwrap_or_else(|| "normal".to_owned()),
        trials,
        mu,
        theta: theta.unwrap_or(0.0),
        frequency,
        alpha: alpha.unwrap_or(0.05),
        censoring,
        truncation,
        custom,
        start,
        lower,
        upper,
        statset,
        fmincon: optim_fun.unwrap_or(false),
    })
}

/// Censored, interval, truncated and custom fits on the likelihood engine.
async fn fit_generic(
    runtime: Option<&RuntimeContext>,
    outputs: usize,
    observations: &Observations<'_>,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    use likelihood::{Observed, Row};
    let values: &[f64] = &observations.values;
    let n = if observations.two_column {
        values.len() / 2
    } else {
        values.len()
    };
    if options.frequency.as_ref().is_some_and(|f| f.len() != n) {
        return Err(MLE.invalid("Frequency must contain one value per observation"));
    }
    if observations.two_column && options.censoring.is_some() {
        // The reference page: Censoring is ignored for two-column data.
    } else if options.censoring.as_ref().is_some_and(|c| c.len() != n) {
        return Err(MLE.invalid("Censoring must contain one value per observation"));
    }
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let weight = options.frequency.as_ref().map_or(1.0, |f| f[i]);
        if weight.is_nan() {
            continue;
        }
        if !weight.is_finite() || weight < 0.0 || weight.fract() != 0.0 {
            return Err(MLE.invalid("Frequency values must be nonnegative finite integer counts"));
        }
        let row = if observations.two_column {
            let (lo, hi) = (values[i], values[i + n]);
            if lo.is_nan() || hi.is_nan() {
                continue;
            }
            if lo > hi {
                return Err(MLE.invalid("each interval row must satisfy lower <= upper"));
            }
            match (lo == f64::NEG_INFINITY, hi == f64::INFINITY) {
                (true, true) => return Err(MLE.invalid("an interval row cannot be [-Inf Inf]")),
                (true, false) => Row {
                    observed: Observed::Left,
                    x: hi,
                    upper: hi,
                    weight,
                },
                (false, true) => Row {
                    observed: Observed::Right,
                    x: lo,
                    upper: lo,
                    weight,
                },
                _ if lo == hi => Row {
                    observed: Observed::Exact,
                    x: lo,
                    upper: lo,
                    weight,
                },
                _ => Row {
                    observed: Observed::Interval,
                    x: lo,
                    upper: hi,
                    weight,
                },
            }
        } else {
            let x = values[i];
            if x.is_nan() {
                continue;
            }
            if !x.is_finite() {
                return Err(MLE.invalid("data must not contain Inf values"));
            }
            let observed = match options.censoring.as_ref().map_or(0.0, |c| c[i]) {
                1.0 => Observed::Right,
                -1.0 => Observed::Left,
                _ => Observed::Exact,
            };
            Row {
                observed,
                x,
                upper: x,
                weight,
            }
        };
        if let Some((lo, hi)) = options.truncation {
            if row.x < lo || row.upper > hi {
                return Err(MLE.invalid("data must lie within TruncationBounds"));
            }
        }
        if row.weight > 0.0 {
            rows.push(row);
        }
    }
    if rows.is_empty() {
        return Err(MLE.invalid("at least one observation is required"));
    }
    let any_left = rows.iter().any(|r| r.observed == Observed::Left);
    let raw = likelihood::Raw {
        data: if observations.two_column {
            let mut data = Vec::with_capacity(2 * rows.len());
            data.extend(rows.iter().map(|r| match r.observed {
                Observed::Left => f64::NEG_INFINITY,
                _ => r.x,
            }));
            data.extend(rows.iter().map(|r| match r.observed {
                Observed::Right => f64::INFINITY,
                Observed::Left => r.x,
                _ => r.upper,
            }));
            Value::Tensor(tensor(data, vec![rows.len(), 2])?)
        } else {
            Value::Tensor(tensor(
                rows.iter().map(|r| r.x).collect(),
                vec![rows.len(), 1],
            )?)
        },
        cens: {
            let flags = rows.iter().map(|r| match r.observed {
                Observed::Right => 1.0,
                Observed::Left => -1.0,
                _ => 0.0,
            });
            if any_left {
                Value::Tensor(tensor(flags.collect(), vec![rows.len(), 1])?)
            } else {
                let bits: Vec<u8> = flags.map(|f| u8::from(f != 0.0)).collect();
                Value::LogicalArray(
                    runmat_value::LogicalArray::new(bits, vec![rows.len(), 1])
                        .map_err(|message| internal_for("mle", format!("mle: {message}")))?,
                )
            }
        },
        freq: Value::Tensor(tensor(
            rows.iter().map(|r| r.weight).collect(),
            vec![rows.len(), 1],
        )?),
    };
    let custom = options.custom.any();
    let (model, start) = if custom {
        let start = options
            .start
            .clone()
            .ok_or_else(|| MLE.invalid("Start is required for a custom distribution"))?;
        (
            likelihood::Model::Custom(Box::new(options.custom.into_model()?)),
            start,
        )
    } else {
        let kind = match options.family {
            MleFamily::Shared(DistributionKind::Poisson)
                if rows.iter().any(|r| r.observed != Observed::Exact) =>
            {
                return Err(MLE.invalid("the Poisson distribution does not support censoring"));
            }
            MleFamily::Shared(kind) => kind,
            family => {
                return fit_family(runtime, outputs, family, &rows, raw, options).await;
            }
        };
        let start = match options.start.clone() {
            Some(start) => start,
            None => {
                // Fit the representative points (an interval's midpoint).
                let points: Vec<f64> = rows
                    .iter()
                    .map(|r| match r.observed {
                        Observed::Interval => 0.5 * (r.x + r.upper),
                        _ => r.x,
                    })
                    .collect();
                let weights: Vec<f64> = rows.iter().map(|r| r.weight).collect();
                let sample = parse_weighted_sample(&points, Some(&weights), MLE, || Ok(()))?;
                fit_parameters(kind, &sample, || Ok(()))?
            }
        };
        (likelihood::Model::Shared(kind), start)
    };
    let parameters = start.len();
    let mut controls = if custom {
        likelihood::Controls::mlecustom()
    } else {
        likelihood::Controls::builtin()
    };
    if let Some(statset) = options.statset {
        controls.apply_statset(statset)?;
    }
    controls.fmincon = options.fmincon;
    let problem = likelihood::Problem {
        model,
        rows: &rows,
        raw,
        truncation: options.truncation,
        start,
        lower: options
            .lower
            .unwrap_or_else(|| vec![f64::NEG_INFINITY; parameters]),
        upper: options
            .upper
            .unwrap_or_else(|| vec![f64::INFINITY; parameters]),
        controls,
    };
    let fit = likelihood::fit(problem, options.alpha, outputs == 2, runtime).await?;
    closed_form::publish(closed_form::ClosedFit {
        parameters: fit.parameters,
        interval: fit.interval,
    })
}

/// Censored, interval or truncated data for the optimized and closed
/// families, and every stable fit: each family's own density and
/// distribution function on the likelihood engine.
async fn fit_family(
    runtime: Option<&RuntimeContext>,
    outputs: usize,
    family: MleFamily,
    rows: &[likelihood::Row],
    raw: likelihood::Raw,
    options: Options<'_>,
) -> BuiltinResult<Value> {
    use likelihood::Observed;
    let name = options.family_name.clone();
    let model = match family {
        MleFamily::Stable => families::Family::Stable,
        MleFamily::Optimized(family) => families::Family::Optimized {
            family,
            theta: options.theta,
        },
        MleFamily::Closed(closed) => {
            families::Family::closed(closed, options.mu).ok_or_else(|| {
                MLE.invalid(format_args!(
                    "the {name} distribution does not support censoring or truncation"
                ))
            })?
        }
        MleFamily::Shared(_) => unreachable!("shared families use the shared likelihood"),
    };
    let censored = rows.iter().any(|r| r.observed != Observed::Exact);
    if censored && !model.censoring() {
        return Err(MLE.invalid(format_args!(
            "the {name} distribution does not support censoring"
        )));
    }
    if options.truncation.is_some() && !model.truncation() {
        return Err(MLE.invalid(format_args!(
            "the {name} distribution does not support TruncationBounds"
        )));
    }
    let start_required = options.truncation.is_some()
        || rows
            .iter()
            .any(|r| matches!(r.observed, Observed::Left | Observed::Interval));
    if model.needs_start() && start_required && options.start.is_none() {
        return Err(MLE.invalid(format_args!(
            "Start is required for the {name} distribution with truncated, left-censored or interval-censored data"
        )));
    }
    for row in rows.iter().filter(|r| r.observed == Observed::Exact) {
        model.check_support(row.x)?;
    }
    let start = match options.start.clone() {
        Some(start) => start,
        None => {
            let points: Vec<f64> = rows
                .iter()
                .map(|r| match r.observed {
                    Observed::Interval => 0.5 * (r.x + r.upper),
                    _ => r.x,
                })
                .collect();
            let weights: Vec<f64> = rows.iter().map(|r| r.weight).collect();
            model.start(&points, &weights)?
        }
    };
    let parameters = model.domains().len();
    if start.len() != parameters {
        return Err(MLE.invalid(format_args!(
            "Start must contain {parameters} values for the {name} distribution"
        )));
    }
    let mut controls = likelihood::Controls::builtin();
    if let Some(statset) = options.statset {
        controls.apply_statset(statset)?;
    }
    controls.fmincon = options.fmincon;
    let problem = likelihood::Problem {
        model: likelihood::Model::Family(model),
        rows,
        raw,
        truncation: options.truncation,
        start,
        lower: options
            .lower
            .unwrap_or_else(|| vec![f64::NEG_INFINITY; parameters]),
        upper: options
            .upper
            .unwrap_or_else(|| vec![f64::INFINITY; parameters]),
        controls,
    };
    let fit = likelihood::fit(problem, options.alpha, outputs == 2, runtime).await?;
    closed_form::publish(closed_form::ClosedFit {
        parameters: fit.parameters,
        interval: fit.interval,
    })
}

fn tensor(data: Vec<f64>, shape: Vec<usize>) -> BuiltinResult<Tensor> {
    Tensor::new(data, shape).map_err(|message| internal_for("mle", format!("mle: {message}")))
}

/// Evaluate a fitted curve without constructing a public distribution object.
/// Families shared with fitdist use its variance convention. The other families
/// use the same model for both parameter estimation and density evaluation.
pub(crate) async fn fitted_density(
    runtime: Option<&RuntimeContext>,
    data: &[f64],
    name: &str,
    points: &[f64],
) -> BuiltinResult<Vec<f64>> {
    let args = BuiltinArguments::from_borrowed(
        &[Value::from("Distribution"), Value::string(name.to_owned())],
        runtime,
    )?;
    let options = parse_options(&args)?;
    let check = || {
        if runtime.is_some_and(RuntimeContext::is_cancelled) {
            return Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime));
        }
        Ok(())
    };
    let model = match options.family {
        MleFamily::Shared(kind) => {
            let sample = parse_weighted_sample(data, None, FitPurpose::Fitdist, check)?;
            let parameters = fit_parameters(kind, &sample, check)?;
            return Ok(points
                .iter()
                .map(|&x| pdf_scalar_raw(kind, &parameters, x))
                .collect());
        }
        MleFamily::Closed(kind) => families::Family::closed(kind, options.mu)
            .ok_or_else(|| MLE.invalid("unsupported histogram distribution"))?,
        MleFamily::Optimized(family) => families::Family::Optimized {
            family,
            theta: options.theta,
        },
        MleFamily::Stable => families::Family::Stable,
    };
    let observations = Observations {
        values: std::borrow::Cow::Borrowed(data),
        two_column: false,
    };
    let fit = fit_value(runtime, 1, observations, options).await?;
    let parameters = host_values(&fit, "parameters")?;
    points
        .iter()
        .map(|&x| {
            check()?;
            Ok(model.log_density(x, &parameters).exp())
        })
        .collect()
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
