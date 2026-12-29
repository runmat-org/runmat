use super::*;

pub(super) fn parse_sample(tensor: Tensor, options: FitOptions) -> BuiltinResult<WeightedSample> {
    if tensor
        .shape()
        .iter()
        .copied()
        .filter(|dim| *dim > 1)
        .count()
        > 1
    {
        return Err(invalid("fitdist: data must be a vector"));
    }
    parse_weighted_sample(
        &tensor::tensor_values_f64_cow(&tensor),
        options.frequency.as_deref(),
        FitPurpose::Fitdist,
        || Ok(()),
    )
}

pub(super) fn parse_weighted_sample(
    data: &[f64],
    frequency: Option<&[f64]>,
    purpose: FitPurpose,
    mut check_cancelled: impl FnMut() -> BuiltinResult<()>,
) -> BuiltinResult<WeightedSample> {
    if frequency.is_some_and(|frequency| frequency.len() != data.len()) {
        return Err(purpose.invalid("Frequency must contain one value per observation"));
    }
    let mut values = Vec::new();
    let mut weights = Vec::new();
    let mut total_weight = 0.0;
    for (index, &value) in data.iter().enumerate() {
        if index % 4096 == 0 {
            check_cancelled()?;
        }
        let weight = frequency.map_or(1.0, |frequency| frequency[index]);
        // mle drops the entire row if either field is missing. fitdist
        // retains its existing strict Frequency validation before omission.
        if purpose == FitPurpose::Mle && (value.is_nan() || weight.is_nan()) {
            continue;
        }
        if !weight.is_finite() || weight < 0.0 || weight.fract() != 0.0 {
            return Err(
                purpose.invalid("Frequency values must be nonnegative finite integer counts")
            );
        }
        if value.is_nan() || weight == 0.0 {
            continue;
        }
        if !value.is_finite() {
            return Err(purpose.invalid("data must not contain Inf values"));
        }
        values.push(value);
        weights.push(weight);
        total_weight += weight;
    }
    if values.is_empty() || total_weight <= 0.0 {
        return Err(purpose.invalid("at least one finite observation is required"));
    }
    if purpose == FitPurpose::Mle && !total_weight.is_finite() {
        return Err(purpose.numerical("total frequency exceeds the finite double range"));
    }
    Ok(WeightedSample {
        values,
        weights,
        total_weight,
        purpose,
    })
}

pub(super) fn fit_parameters(
    kind: DistributionKind,
    sample: &WeightedSample,
    poll: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Vec<f64>> {
    match kind {
        DistributionKind::Normal => fit_normal(sample),
        DistributionKind::Exponential => fit_exponential(sample),
        DistributionKind::Lognormal => fit_lognormal(sample),
        DistributionKind::Gamma => fit_gamma(sample, &poll),
        DistributionKind::Weibull => Ok(fit_weibull(sample, &poll)?.parameters.to_vec()),
        DistributionKind::Poisson => Ok(vec![poisson_count(sample, &poll)? / sample.total_weight]),
    }
}

pub(super) enum MleIntervalInformation {
    ContinuousPivot,
    PoissonCount(f64),
    LogStandardErrors([f64; 2]),
}

pub(super) fn fit_with_mle_interval_information(
    kind: DistributionKind,
    sample: &WeightedSample,
    poll: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<(Vec<f64>, MleIntervalInformation)> {
    let sqrt_observations = sample.total_weight.sqrt();
    match kind {
        DistributionKind::Poisson => {
            let count = poisson_count(sample, &poll)?;
            Ok((
                vec![count / sample.total_weight],
                MleIntervalInformation::PoissonCount(count),
            ))
        }
        DistributionKind::Gamma => {
            let estimates = fit_gamma(sample, &poll)?;
            let shape = estimates[0];
            // The profile information per observation is trigamma(shape) - 1/shape.
            // Invert the original information by its Schur complement, then apply
            // the log-parameter Jacobian. This avoids subtracting nearly equal terms
            // or forming scale^2 when the sample units are very large or small.
            let shape_error = shape.recip() / (-gamma_shape_terms(shape, true).1).sqrt();
            let scale_error = shape.sqrt().recip().hypot(shape_error);
            Ok((
                estimates,
                MleIntervalInformation::LogStandardErrors([
                    shape_error / sqrt_observations,
                    scale_error / sqrt_observations,
                ]),
            ))
        }
        DistributionKind::Weibull => {
            let fit = fit_weibull(sample, &poll)?;
            let (centered_mean, centered_variance) =
                fit.tilted_log_from_scale.ok_or_else(|| {
                    sample
                        .purpose
                        .numerical("Weibull profile information is unavailable")
                })?;
            let [_, shape] = fit.parameters;
            // The curvature in the shape direction after profiling log(scale)
            // is 1/shape^2 + Var_tilted(log(x/scale)). The off-diagonal original
            // information depends on the tilted mean, so the log(scale) interval
            // includes joint shape uncertainty.
            let inv_shape = shape.recip();
            let sqrt_profile = inv_shape.hypot(centered_variance.sqrt());
            let scale_error = 1.0_f64.hypot(centered_mean / sqrt_profile) * inv_shape;
            let shape_error = inv_shape / sqrt_profile;
            Ok((
                fit.parameters.to_vec(),
                MleIntervalInformation::LogStandardErrors([
                    scale_error / sqrt_observations,
                    shape_error / sqrt_observations,
                ]),
            ))
        }
        DistributionKind::Normal | DistributionKind::Lognormal | DistributionKind::Exponential => {
            Ok((
                fit_parameters(kind, sample, poll)?,
                MleIntervalInformation::ContinuousPivot,
            ))
        }
    }
}

pub(super) fn fit_distribution(
    kind: DistributionKind,
    sample: &WeightedSample,
) -> BuiltinResult<FittedDistribution> {
    let parameters = fit_parameters(kind, sample, || Ok(()))?;
    let fit = FittedDistribution {
        kind,
        nlogl: sample
            .values
            .iter()
            .zip(sample.weights.iter())
            .map(|(value, weight)| -weight * pdf_scalar_raw(kind, &parameters, *value).ln())
            .sum(),
        parameters,
        observations: sample.total_weight,
    };
    Ok(fit)
}

pub(super) fn fit_normal(sample: &WeightedSample) -> BuiltinResult<Vec<f64>> {
    let mu = weighted_mean(sample);
    // Uncensored fitdist uses unbiased variance, including in log space.
    // mle uses the population denominator even for those two families.
    let denominator = match sample.purpose {
        FitPurpose::Fitdist => (sample.total_weight - 1.).max(1.),
        FitPurpose::Mle => sample.total_weight,
    };
    let variance = sample
        .values
        .iter()
        .zip(sample.weights.iter())
        .map(|(value, weight)| weight * (value - mu).powi(2))
        .sum::<f64>()
        / denominator;
    if variance < 0.0 {
        return Err(sample.purpose.numerical("normal variance is invalid"));
    }
    Ok(vec![mu, variance.sqrt()])
}

pub(super) fn fit_exponential(sample: &WeightedSample) -> BuiltinResult<Vec<f64>> {
    require_range(sample, |value| value >= 0.0, "Exponential")?;
    let mu = weighted_mean(sample);
    if mu <= 0.0 {
        return Err(sample
            .purpose
            .invalid("Exponential data must have positive mean"));
    }
    Ok(vec![mu])
}

pub(super) fn fit_lognormal(sample: &WeightedSample) -> BuiltinResult<Vec<f64>> {
    require_range(sample, |value| value > 0.0, "Lognormal")?;
    let logs = transformed_sample(sample, |value| value.ln());
    fit_normal(&logs)
}

struct ShapeProfile {
    name: &'static str,
    iterations: usize,
    step_tolerance: f64,
    increasing: bool,
}

struct ShapeScore {
    score: f64,
    slope: f64,
    residual_scale: f64,
}

impl ShapeProfile {
    fn solve(
        &self,
        mut shape: f64,
        purpose: FitPurpose,
        evaluate: impl Fn(f64) -> BuiltinResult<ShapeScore>,
        poll: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<f64> {
        let strict = purpose == FitPurpose::Mle;
        let failed = || purpose.numerical(format_args!("{} fit did not converge", self.name));
        let valid_score = |score: &ShapeScore| {
            score.score.is_finite()
                && score.slope.is_finite()
                && if self.increasing {
                    score.slope > 0.0
                } else {
                    score.slope < 0.0
                }
        };
        for _ in 0..self.iterations {
            poll()?;
            let score = evaluate(shape)?;
            if strict && !valid_score(&score) {
                return Err(failed());
            }
            let step = score.score / score.slope;
            let candidate = shape - step;
            let accepted = candidate.is_finite() && candidate > 0.0;
            shape = if accepted { candidate } else { shape * 0.5 };
            if !strict {
                // Preserve fitdist's original step criterion and cap behavior.
                if step.abs() <= self.step_tolerance * shape.max(1.0) {
                    break;
                }
            } else if accepted && step.abs() <= self.step_tolerance * shape {
                let at_candidate = evaluate(shape)?;
                let scale = at_candidate.residual_scale;
                // A rounded plateau, rejected candidate, or exhausted loop
                // cannot substitute for a small profile residual.
                if valid_score(&at_candidate)
                    && scale.is_finite()
                    && scale > 0.0
                    && (at_candidate.score / scale).abs() <= 8.0 * self.step_tolerance
                {
                    return Ok(shape);
                }
            }
        }
        if strict || !shape.is_finite() || shape <= 0.0 {
            Err(failed())
        } else {
            Ok(shape)
        }
    }
}

fn fit_gamma(
    sample: &WeightedSample,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Vec<f64>> {
    require_range(sample, |value| value > 0.0, "Gamma")?;
    let strict = sample.purpose == FitPurpose::Mle;
    let (mean, s) = if strict {
        distinct_positive_sample(sample, "Gamma")?;
        let reference = positive_reference(sample);
        let mut normalized_mean = 0.0;
        let mut log_mean = 0.0;
        for (index, (&value, &weight)) in sample.values.iter().zip(&sample.weights).enumerate() {
            if index % 4096 == 0 {
                poll()?;
            }
            let weight = weight / sample.total_weight;
            normalized_mean += weight * (value / reference);
            log_mean += weight * relative_log(value, reference);
        }
        let log_normalized_mean = normalized_mean.ln();
        let gap = log_normalized_mean - log_mean;
        // Jensen's gap is second-order near constant data. Reject when
        // rounding in the weighted sums can dominate the computed gap.
        let noise = 16.0
            * f64::EPSILON
            * sample.values.len() as f64
            * (1.0 + log_normalized_mean.abs() + log_mean.abs());
        if !gap.is_finite() || gap <= noise {
            return Err(sample
                .purpose
                .numerical("Gamma shape is unresolved for nearly constant or extreme data"));
        }
        (reference * normalized_mean.min(1.0), gap)
    } else {
        let mean = weighted_mean(sample);
        let mean_log = sample
            .values
            .iter()
            .zip(sample.weights.iter())
            .map(|(value, weight)| weight * value.ln())
            .sum::<f64>()
            / sample.total_weight;
        (mean, mean.ln() - mean_log)
    };
    if s <= 0.0 {
        return Err(sample
            .purpose
            .numerical("Gamma shape is undefined for nearly constant data"));
    }
    let initial =
        ((3.0 - s + ((s - 3.0).powi(2) + 24.0 * s).sqrt()) / (12.0 * s)).max(MIN_POSITIVE);
    let shape = ShapeProfile {
        name: "Gamma",
        iterations: 64,
        step_tolerance: 1.0e-12,
        increasing: false,
    }
    .solve(
        initial,
        sample.purpose,
        |shape| {
            let (gap, slope) = gamma_shape_terms(shape, strict);
            Ok(ShapeScore {
                score: gap - s,
                slope,
                residual_scale: s,
            })
        },
        poll,
    )?;
    let scale = mean / shape;
    if strict && (!scale.is_finite() || scale <= 0.0) {
        return Err(sample
            .purpose
            .numerical("Gamma scale is outside the finite positive range"));
    }
    Ok(vec![shape, scale])
}

fn gamma_shape_terms(shape: f64, strict: bool) -> (f64, f64) {
    if strict && shape >= 8.0 {
        // The same asymptotic terms as digamma/trigamma, after cancelling
        // log(shape) and 1/shape before floating-point evaluation.
        let inv = 1.0 / shape;
        let inv2 = inv * inv;
        let gap = 0.5 * inv + inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0));
        let slope = -inv2 * (0.5 + inv * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 / 42.0)));
        (gap, slope)
    } else {
        (shape.ln() - digamma(shape), 1.0 / shape - trigamma(shape))
    }
}

struct WeibullFit {
    parameters: [f64; 2],
    tilted_log_from_scale: Option<(f64, f64)>,
}

fn fit_weibull(
    sample: &WeightedSample,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<WeibullFit> {
    require_range(sample, |value| value > 0.0, "Weibull")?;
    let strict = sample.purpose == FitPurpose::Mle;
    let reference = if strict {
        distinct_positive_sample(sample, "Weibull")?;
        Some(positive_reference(sample))
    } else {
        None
    };
    let logs = transformed_sample(sample, |value| {
        reference.map_or_else(|| value.ln(), |reference| relative_log(value, reference))
    });
    let log_mean = if strict {
        logs.values
            .iter()
            .zip(&logs.weights)
            .map(|(value, weight)| (weight / logs.total_weight) * value)
            .sum::<f64>()
    } else {
        weighted_mean(&logs)
    };
    let log_var = logs
        .values
        .iter()
        .zip(logs.weights.iter())
        .map(|(value, weight)| {
            if strict {
                (weight / logs.total_weight) * (value - log_mean).powi(2)
            } else {
                weight * (value - log_mean).powi(2)
            }
        })
        .sum::<f64>()
        / if strict { 1.0 } else { logs.total_weight };
    let initial = (std::f64::consts::PI / (6.0 * log_var.max(1.0e-12)).sqrt()).clamp(0.1, 100.0);
    let shape = ShapeProfile {
        name: "Weibull",
        iterations: 80,
        step_tolerance: 1.0e-11,
        increasing: true,
    }
    .solve(
        initial,
        sample.purpose,
        |shape| {
            let (tilted_mean, tilted_var) = if strict {
                let (_, mean, variance) = weibull_relative_moments(&logs, shape, poll)?;
                (mean, variance)
            } else {
                let (a, b, c) = weibull_sums(sample, shape);
                (a / b, c / b - (a / b).powi(2))
            };
            Ok(ShapeScore {
                score: tilted_mean - log_mean - 1.0 / shape,
                slope: tilted_var + 1.0 / shape.powi(2),
                residual_scale: 1.0 / shape,
            })
        },
        poll,
    )?;
    let (scale, tilted_log_from_scale) = if let Some(reference) = reference {
        let (mass, mean, variance) = weibull_relative_moments(&logs, shape, poll)?;
        let log_factor = mass.min(1.0).ln() / shape;
        let factor = log_factor.exp();
        let scale = if factor >= f64::MIN_POSITIVE {
            reference * factor
        } else {
            (reference.ln() + log_factor).exp()
        };
        (scale, Some((mean - log_factor, variance)))
    } else {
        let scale = (sample
            .values
            .iter()
            .zip(sample.weights.iter())
            .map(|(value, weight)| weight * value.powf(shape))
            .sum::<f64>()
            / sample.total_weight)
            .powf(1.0 / shape);
        (scale, None)
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(sample.purpose.numerical("Weibull scale is invalid"));
    }
    Ok(WeibullFit {
        parameters: [scale, shape],
        tilted_log_from_scale,
    })
}

fn positive_reference(sample: &WeightedSample) -> f64 {
    sample.values.iter().copied().fold(0.0, f64::max)
}

fn distinct_positive_sample(sample: &WeightedSample, family: &str) -> BuiltinResult<()> {
    if sample.values.iter().any(|value| *value != sample.values[0]) {
        Ok(())
    } else {
        Err(sample.purpose.numerical(format_args!(
            "{family} fit requires distinct positive observations for a finite shape"
        )))
    }
}

fn relative_log(value: f64, reference: f64) -> f64 {
    if value > reference * 0.5 {
        ((value - reference) / reference).ln_1p()
    } else {
        // The direct quotient can underflow when the data span many decades.
        value.ln() - reference.ln()
    }
}

fn weibull_relative_moments(
    logs: &WeightedSample,
    shape: f64,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<(f64, f64, f64)> {
    let tilted = || {
        logs.values
            .iter()
            .copied()
            .zip(&logs.weights)
            .map(move |(log, weight)| (log, (weight / logs.total_weight) * (shape * log).exp()))
    };
    let mut mass = 0.0;
    let mut first = 0.0;
    for (index, (log, weight)) in tilted().enumerate() {
        if index % 4096 == 0 {
            poll()?;
        }
        mass += weight;
        first += weight * log;
    }
    if !mass.is_finite() || mass <= 0.0 {
        return Err(logs
            .purpose
            .numerical("Weibull profile weight is outside the finite positive range"));
    }
    let mean = first / mass;
    let mut centered = 0.0;
    for (index, (log, weight)) in tilted().enumerate() {
        if index % 4096 == 0 {
            poll()?;
        }
        centered += (weight / mass) * (log - mean).powi(2);
    }
    Ok((mass, mean, centered))
}

fn poisson_count(
    sample: &WeightedSample,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<f64> {
    let mut count = 0.0;
    for (index, (&value, &weight)) in sample.values.iter().zip(&sample.weights).enumerate() {
        if index % 4096 == 0 {
            poll()?;
        }
        if value < 0.0 || value.fract() != 0.0 {
            return Err(sample
                .purpose
                .invalid("Poisson distribution data are outside the supported range"));
        }
        count += value * weight;
    }
    Ok(count)
}

pub(super) fn require_range(
    sample: &WeightedSample,
    pred: impl Fn(f64) -> bool,
    name: &str,
) -> BuiltinResult<()> {
    if sample.values.iter().copied().all(pred) {
        Ok(())
    } else {
        Err(sample.purpose.invalid(format_args!(
            "{name} distribution data are outside the supported range"
        )))
    }
}

pub(super) fn transformed_sample(
    sample: &WeightedSample,
    transform: impl Fn(f64) -> f64,
) -> WeightedSample {
    WeightedSample {
        values: sample.values.iter().copied().map(transform).collect(),
        weights: sample.weights.clone(),
        total_weight: sample.total_weight,
        purpose: sample.purpose,
    }
}

pub(super) fn weighted_mean(sample: &WeightedSample) -> f64 {
    sample
        .values
        .iter()
        .zip(sample.weights.iter())
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        / sample.total_weight
}

pub(super) fn weibull_sums(sample: &WeightedSample, shape: f64) -> (f64, f64, f64) {
    let mut weighted_xk_log = 0.0;
    let mut weighted_xk = 0.0;
    let mut weighted_xk_log2 = 0.0;
    for (value, weight) in sample.values.iter().zip(sample.weights.iter()) {
        let log_value = value.ln();
        let xk = value.powf(shape);
        weighted_xk_log += weight * xk * log_value;
        weighted_xk += weight * xk;
        weighted_xk_log2 += weight * xk * log_value * log_value;
    }
    (weighted_xk_log, weighted_xk, weighted_xk_log2)
}

#[cfg(test)]
mod iteration_tests {
    use super::*;

    #[test]
    fn mle_shape_solver_does_not_publish_the_iteration_cap() {
        let profile = ShapeProfile {
            name: "shape fixture",
            iterations: 1,
            step_tolerance: 1e-12,
            increasing: true,
        };
        let evaluate = |shape: f64| {
            Ok(ShapeScore {
                score: shape * shape - 2.0,
                slope: 2.0 * shape,
                residual_scale: 2.0,
            })
        };
        let poll = || Ok(());
        assert_eq!(
            profile
                .solve(4.0, FitPurpose::Fitdist, evaluate, &poll)
                .unwrap(),
            2.25
        );
        let error = profile
            .solve(4.0, FitPurpose::Mle, evaluate, &poll)
            .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:mle:Numerical"));
    }
}
