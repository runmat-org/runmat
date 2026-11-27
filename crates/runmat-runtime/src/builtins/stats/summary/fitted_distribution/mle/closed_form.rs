//! mle families whose estimates (and intervals) have closed forms.
//!
//! Bernoulli and Binomial use Clopper-Pearson intervals; Discrete Uniform,
//! Uniform and Rayleigh use their exact pivots; Geometric, Half Normal and
//! Inverse Gaussian use Wald intervals (Geometric on the probability scale
//! clipped to [0,1], the positive parameters on the log scale).

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClosedFamily {
    Bernoulli,
    Binomial,
    Geometric,
    DiscreteUniform,
    Uniform,
    Rayleigh,
    HalfNormal,
    InverseGaussian,
}

impl ClosedFamily {
    /// Lowercase names and aliases from the mle reference page.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "bernoulli" => Self::Bernoulli,
            "binomial" => Self::Binomial,
            "geometric" => Self::Geometric,
            "discrete uniform" | "unid" => Self::DiscreteUniform,
            "uniform" => Self::Uniform,
            "rayleigh" => Self::Rayleigh,
            "half normal" | "hn" => Self::HalfNormal,
            "inversegaussian" => Self::InverseGaussian,
            _ => return None,
        })
    }
}

pub(super) struct Observations<'a> {
    pub data: &'a [f64],
    pub frequency: Option<&'a [f64]>,
    pub trials: Option<&'a [f64]>,
    pub mu: Option<f64>,
}

pub(super) struct ClosedFit {
    pub parameters: Vec<f64>,
    pub interval: Option<Vec<f64>>,
}

/// Rows retained after dropping NaN rows and zero frequencies.
struct Rows {
    values: Vec<f64>,
    weights: Vec<f64>,
    trials: Vec<f64>,
    total: f64,
}

/// Largest integer below which every integer is exactly representable.
const INTEGER_LIMIT: f64 = (1_u64 << f64::MANTISSA_DIGITS) as f64;

fn rows(
    observations: &Observations<'_>,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Rows> {
    let count = observations.data.len();
    if observations
        .frequency
        .is_some_and(|frequency| frequency.len() != count)
    {
        return Err(MLE.invalid("Frequency must contain one value per observation"));
    }
    if let Some(trials) = observations.trials {
        if trials.len() != 1 && trials.len() != count {
            return Err(
                MLE.invalid("NTrials must be a scalar or contain one value per observation")
            );
        }
    }
    let mut rows = Rows {
        values: Vec::new(),
        weights: Vec::new(),
        trials: Vec::new(),
        total: 0.0,
    };
    for (index, &value) in observations.data.iter().enumerate() {
        if index % 4096 == 0 {
            poll()?;
        }
        let weight = observations.frequency.map_or(1.0, |f| f[index]);
        let trial = observations
            .trials
            .map_or(1.0, |t| if t.len() == 1 { t[0] } else { t[index] });
        // mle drops a row when any of its fields is missing.
        if value.is_nan() || weight.is_nan() || trial.is_nan() {
            continue;
        }
        if !weight.is_finite() || weight < 0.0 || weight.fract() != 0.0 {
            return Err(MLE.invalid("Frequency values must be nonnegative finite integer counts"));
        }
        if weight == 0.0 {
            continue;
        }
        if !value.is_finite() {
            return Err(MLE.invalid("data must not contain Inf values"));
        }
        rows.values.push(value);
        rows.weights.push(weight);
        rows.trials.push(trial);
        rows.total += weight;
    }
    if rows.values.is_empty() {
        return Err(MLE.invalid("at least one finite observation is required"));
    }
    if !rows.total.is_finite() {
        return Err(MLE.numerical("total frequency exceeds the finite double range"));
    }
    Ok(rows)
}

impl Rows {
    fn weighted_sum(&self, f: impl Fn(f64, f64) -> f64) -> f64 {
        self.values
            .iter()
            .zip(&self.weights)
            .zip(&self.trials)
            .map(|((&x, &w), &n)| w * f(x, n))
            .sum()
    }

    fn require(&self, ok: impl Fn(f64) -> bool, message: &str) -> BuiltinResult<()> {
        if self.values.iter().all(|&x| ok(x)) {
            Ok(())
        } else {
            Err(MLE.invalid(message))
        }
    }

    fn max(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    fn min(&self) -> f64 {
        self.values.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

fn is_integer(x: f64) -> bool {
    x.fract() == 0.0 && x.abs() < INTEGER_LIMIT
}

pub(super) fn fit(
    family: ClosedFamily,
    observations: Observations<'_>,
    alpha: f64,
    interval: bool,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<ClosedFit> {
    if family == ClosedFamily::Binomial && observations.trials.is_none() {
        return Err(MLE.invalid("the Binomial distribution requires NTrials"));
    }
    let rows = rows(&observations, poll)?;
    let n = rows.total;
    let tail = 0.5 * alpha;
    let critical = -distribution_math::standard_normal_inv(tail);
    let (parameters, bounds) = match family {
        ClosedFamily::Bernoulli | ClosedFamily::Binomial => {
            if family == ClosedFamily::Bernoulli {
                rows.require(|x| x == 0.0 || x == 1.0, "Bernoulli data must be 0 or 1")?;
            } else {
                if !rows.trials.iter().all(|&t| is_integer(t) && t > 0.0) {
                    return Err(MLE.invalid("NTrials must contain positive integers"));
                }
                let within = rows
                    .values
                    .iter()
                    .zip(&rows.trials)
                    .all(|(&x, &t)| is_integer(x) && (0.0..=t).contains(&x));
                if !within {
                    return Err(MLE.invalid(
                        "Binomial data must be integers between 0 and the number of trials",
                    ));
                }
            }
            let successes = rows.weighted_sum(|x, _| x);
            let trials = rows.weighted_sum(|_, t| t);
            if successes >= INTEGER_LIMIT || trials >= INTEGER_LIMIT {
                return Err(MLE
                    .numerical("success and trial totals must be exactly representable integers"));
            }
            let p = successes / trials;
            let bounds = interval
                .then(|| clopper_pearson(successes, trials, tail, poll))
                .transpose()?;
            (vec![p], bounds.map(|[lo, hi]| vec![lo, hi]))
        }
        ClosedFamily::Geometric => {
            rows.require(
                |x| is_integer(x) && x >= 0.0,
                "Geometric data must be nonnegative integers",
            )?;
            let p = 1.0 / (1.0 + rows.weighted_sum(|x, _| x) / n);
            let half = critical * p * ((1.0 - p) / n).sqrt();
            let bounds = vec![(p - half).max(0.0), (p + half).min(1.0)];
            (vec![p], interval.then_some(bounds))
        }
        ClosedFamily::DiscreteUniform => {
            rows.require(
                |x| is_integer(x) && x >= 1.0,
                "Discrete Uniform data must be positive integers",
            )?;
            let maximum = rows.max();
            // N is plausible while P(max(X) <= maximum | N) = (maximum/N)^n >= alpha.
            let upper = (maximum / alpha.powf(1.0 / n)).floor();
            (vec![maximum], interval.then(|| vec![maximum, upper]))
        }
        ClosedFamily::Uniform => {
            let (a, b) = (rows.min(), rows.max());
            // (max - min) / (b - a) has P(range ratio <= r) <= r^n.
            let spread = (b - a) / alpha.powf(1.0 / n);
            (
                vec![a, b],
                interval.then(|| vec![b - spread, a, b, a + spread]),
            )
        }
        ClosedFamily::Rayleigh => {
            rows.require(|x| x >= 0.0, "Rayleigh data must be nonnegative")?;
            let squares = rows.weighted_sum(|x, _| x * x);
            if squares <= 0.0 {
                return Err(MLE.invalid("Rayleigh data must contain a positive value"));
            }
            let scale = (squares / (2.0 * n)).sqrt();
            let bounds = if interval {
                // Sum(X.^2)/(2 b^2) follows Gamma(n, 1).
                let upper = gamma_pivot(tail, n, DistributionTail::Upper, poll)?;
                let lower = gamma_pivot(tail, n, DistributionTail::Lower, poll)?;
                Some(vec![scale * (n / upper).sqrt(), scale * (n / lower).sqrt()])
            } else {
                None
            };
            (vec![scale], bounds)
        }
        ClosedFamily::HalfNormal => {
            let mu = observations.mu.unwrap_or(0.0);
            rows.require(
                |x| x >= mu,
                "Half Normal data must not be below mu; specify mu for data with smaller values",
            )?;
            let squares = rows.weighted_sum(|x, _| (x - mu) * (x - mu));
            if squares <= 0.0 {
                return Err(MLE.invalid("Half Normal data must contain a value above mu"));
            }
            let sigma = (squares / n).sqrt();
            let bounds = interval
                .then(|| log_wald_interval(sigma, (0.5 / n).sqrt(), critical))
                .transpose()?;
            (vec![sigma], bounds.map(|[lo, hi]| vec![lo, hi]))
        }
        ClosedFamily::InverseGaussian => {
            rows.require(|x| x > 0.0, "InverseGaussian data must be positive")?;
            let mu = rows.weighted_sum(|x, _| x) / n;
            let spread = rows.weighted_sum(|x, _| 1.0 / x - 1.0 / mu);
            if spread <= 0.0 {
                return Err(
                    MLE.numerical("InverseGaussian shape is unbounded for data without spread")
                );
            }
            let lambda = n / spread;
            let bounds = if interval {
                let [mu_lo, mu_hi] = log_wald_interval(mu, (mu / (lambda * n)).sqrt(), critical)?;
                let [l_lo, l_hi] = log_wald_interval(lambda, (2.0 / n).sqrt(), critical)?;
                Some(vec![mu_lo, mu_hi, l_lo, l_hi])
            } else {
                None
            };
            (vec![mu, lambda], bounds)
        }
    };
    poll()?;
    if !parameters.iter().all(|p| p.is_finite()) {
        return Err(MLE.numerical("parameter estimate is outside the finite double range"));
    }
    if let Some(bounds) = &bounds {
        if !bounds.iter().all(|b| b.is_finite())
            || bounds.chunks_exact(2).any(|pair| pair[0] > pair[1])
        {
            return Err(MLE.numerical("confidence bounds are outside the double-precision range"));
        }
    }
    Ok(ClosedFit {
        parameters,
        interval: bounds,
    })
}

/// Exact binomial interval from Beta quantiles of the success count.
fn clopper_pearson(
    successes: f64,
    trials: f64,
    tail: f64,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<[f64; 2]> {
    let lower = if successes == 0.0 {
        0.0
    } else {
        beta_lower_quantile(tail, successes, trials - successes + 1.0, poll)?
    };
    // The upper bound is 1 - Beta quantile of the failure count, which keeps
    // small upper-tail probabilities accurate.
    let upper = if successes == trials {
        1.0
    } else {
        1.0 - beta_lower_quantile(tail, trials - successes, successes + 1.0, poll)?
    };
    Ok([lower, upper])
}

/// x in (0,1) with I_x(a,b) = p, by bisection on the regularized beta.
fn beta_lower_quantile(
    p: f64,
    a: f64,
    b: f64,
    poll: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<f64> {
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for step in 0..1100 {
        if step % 64 == 0 {
            poll()?;
        }
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let value = distribution_math::regularized_beta(mid, a, b);
        if !value.is_finite() {
            return Err(MLE.numerical("confidence-interval beta pivot did not converge"));
        }
        if value < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

pub(super) fn publish(fit: ClosedFit) -> BuiltinResult<Value> {
    let width = fit.parameters.len();
    let point = match fit.parameters.as_slice() {
        [parameter] => Value::Num(*parameter),
        _ => Tensor::new(fit.parameters, vec![1, width])
            .map(Value::Tensor)
            .map_err(|message| internal_for("mle", format!("mle: {message}")))?,
    };
    Ok(match fit.interval {
        None => point,
        Some(bounds) => {
            let interval = Tensor::new(bounds, vec![2, width])
                .map_err(|message| internal_for("mle", format!("mle: {message}")))?;
            Value::output_list(vec![point, Value::Tensor(interval)])
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(family: ClosedFamily, data: &[f64], trials: Option<&[f64]>) -> ClosedFit {
        fit(
            family,
            Observations {
                data,
                frequency: None,
                trials,
                mu: None,
            },
            0.05,
            true,
            &|| Ok(()),
        )
        .expect("closed-form fit")
    }

    #[test]
    fn closed_form_estimates_and_exact_intervals() {
        let binomial = run(ClosedFamily::Binomial, &[3.0, 5.0], Some(&[10.0]));
        assert_eq!(binomial.parameters, vec![0.4]);
        let [lo, hi] = binomial.interval.unwrap()[..] else {
            panic!()
        };
        // Clopper-Pearson bounds solve the two binomial tail equations.
        assert!((distribution_math::regularized_beta(lo, 8.0, 13.0) - 0.025).abs() < 1e-12);
        assert!((1.0 - distribution_math::regularized_beta(hi, 9.0, 12.0) - 0.025).abs() < 1e-12);

        let all = run(ClosedFamily::Bernoulli, &[1.0, 1.0], None);
        assert_eq!(all.interval.unwrap()[1], 1.0);

        let rayleigh = run(ClosedFamily::Rayleigh, &[1.0, 2.0, 2.0], None);
        assert!((rayleigh.parameters[0] - 1.5f64.sqrt()).abs() < 1e-15);

        let uniform = run(ClosedFamily::Uniform, &[2.0, 4.0], None);
        let spread = 2.0 / 0.05f64.sqrt();
        assert_eq!(
            uniform.interval.unwrap(),
            vec![4.0 - spread, 2.0, 4.0, 2.0 + spread]
        );

        let unid = run(ClosedFamily::DiscreteUniform, &[3.0, 7.0], None);
        assert_eq!(
            unid.interval.unwrap(),
            vec![7.0, (7.0 / 0.05f64.sqrt()).floor()]
        );

        let ig = run(ClosedFamily::InverseGaussian, &[1.0, 2.0, 4.0], None);
        let mu = 7.0 / 3.0;
        let lambda = 3.0 / (1.75 - 3.0 / mu);
        assert!((ig.parameters[0] - mu).abs() < 1e-14 && (ig.parameters[1] - lambda).abs() < 1e-12);
    }
}
