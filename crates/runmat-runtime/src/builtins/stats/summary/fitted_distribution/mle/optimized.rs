//! Families whose maximum likelihood estimates need a numerical search.
//!
//! The search is the shared Nelder-Mead engine over an unconstrained
//! parameterization (logarithms for positive parameters). Confidence
//! intervals are Wald intervals from the observed information, the inverse
//! of a central-difference Hessian of the negative log-likelihood; positive
//! parameters use the interval of their logarithm, as the MathWorks fitting
//! functions do.

use super::*;
use crate::builtins::math::optim::common::{nelder_mead as nm, ScalarCooperation};
use crate::builtins::stats::summary::distribution_math;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OptimizedFamily {
    Beta,
    BirnbaumSaunders,
    Burr,
    ExtremeValue,
    GeneralizedExtremeValue,
    GeneralizedPareto,
    Logistic,
    LogLogistic,
    Nakagami,
    NegativeBinomial,
    Rician,
    TLocationScale,
}

/// The domain of one parameter and the search coordinate that maps onto it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Domain {
    Real,
    Positive,
    /// Searched like `Positive`; its interval is a Wald interval clipped at
    /// zero, since the estimate may approach the boundary (Rician `s`).
    NonNegative,
    /// Strictly above the bound (Nakagami shape >= 0.5).
    Above(f64),
    /// Open unit interval (NegativeBinomial probability).
    Probability,
    /// Between two finite bounds (stable alpha in (0, 2], beta in [-1, 1]);
    /// its interval is a Wald interval clipped to the bounds.
    Between(f64, f64),
}

impl Domain {
    pub(super) fn search_coordinate(self, value: f64) -> f64 {
        match self {
            Self::Real => value,
            Self::Positive | Self::NonNegative => value.max(f64::MIN_POSITIVE).ln(),
            Self::Above(bound) => (value - bound).max(f64::MIN_POSITIVE).ln(),
            Self::Probability => (value / (1.0 - value)).ln(),
            Self::Between(lower, upper) => {
                let unit = ((value - lower) / (upper - lower)).clamp(1e-12, 1.0 - 1e-12);
                (unit / (1.0 - unit)).ln()
            }
        }
    }
    pub(super) fn natural_value(self, coordinate: f64) -> f64 {
        match self {
            Self::Real => coordinate,
            Self::Positive | Self::NonNegative => coordinate.exp(),
            Self::Above(bound) => bound + coordinate.exp(),
            Self::Probability => 1.0 / (1.0 + (-coordinate).exp()),
            Self::Between(lower, upper) => lower + (upper - lower) / (1.0 + (-coordinate).exp()),
        }
    }

    /// The Wald interval of an estimate with standard error `error`.
    pub(super) fn wald(self, estimate: f64, error: f64, critical: f64) -> BuiltinResult<[f64; 2]> {
        Ok(match self {
            Self::Real | Self::Above(_) | Self::Probability => {
                [estimate - critical * error, estimate + critical * error]
            }
            Self::NonNegative => [
                (estimate - critical * error).max(0.0),
                estimate + critical * error,
            ],
            Self::Between(lower, upper) => [
                (estimate - critical * error).max(lower),
                (estimate + critical * error).min(upper),
            ],
            Self::Positive => super::log_wald_interval(estimate, error / estimate, critical)?,
        })
    }
}

impl OptimizedFamily {
    /// Lowercase names and aliases from the mle reference page.
    /// Spaces and hyphens are ignored, so "Extreme Value" and "ExtremeValue"
    /// name the same family.
    pub(super) fn from_name(name: &str) -> Option<Self> {
        let compact: String = name.chars().filter(|c| !matches!(c, ' ' | '-')).collect();
        Some(match compact.as_str() {
            "beta" => Self::Beta,
            "birnbaumsaunders" => Self::BirnbaumSaunders,
            "burr" => Self::Burr,
            "extremevalue" | "ev" => Self::ExtremeValue,
            "generalizedextremevalue" | "gev" => Self::GeneralizedExtremeValue,
            "generalizedpareto" | "gp" => Self::GeneralizedPareto,
            "logistic" => Self::Logistic,
            "loglogistic" => Self::LogLogistic,
            "nakagami" => Self::Nakagami,
            "negativebinomial" | "nbin" => Self::NegativeBinomial,
            "rician" => Self::Rician,
            "tlocationscale" => Self::TLocationScale,
            _ => return None,
        })
    }

    pub(super) fn domains(self) -> &'static [Domain] {
        use Domain::*;
        match self {
            Self::Beta => &[Positive, Positive],
            Self::BirnbaumSaunders => &[Positive, Positive],
            Self::Burr => &[Positive, Positive, Positive],
            Self::ExtremeValue | Self::Logistic | Self::LogLogistic => &[Real, Positive],
            // [k sigma mu]
            Self::GeneralizedExtremeValue => &[Real, Positive, Real],
            // [k sigma]
            Self::GeneralizedPareto => &[Real, Positive],
            Self::Nakagami => &[Above(0.5), Positive],
            Self::NegativeBinomial => &[Positive, Probability],
            Self::Rician => &[NonNegative, Positive],
            Self::TLocationScale => &[Real, Positive, Positive],
        }
    }

    /// Reject observations outside the family's support.
    fn check_support(self, rows: &Rows) -> BuiltinResult<()> {
        let all = |predicate: fn(f64) -> bool, message: &'static str| {
            if rows.values.iter().all(|&x| predicate(x)) {
                Ok(())
            } else {
                Err(MLE.invalid(message))
            }
        };
        match self {
            Self::Beta => all(
                |x| x > 0.0 && x < 1.0,
                "Beta data must lie strictly between 0 and 1",
            ),
            Self::BirnbaumSaunders | Self::Burr | Self::LogLogistic => {
                all(|x| x > 0.0, "data must be positive for this distribution")
            }
            Self::Nakagami | Self::Rician => {
                all(|x| x > 0.0, "data must be positive for this distribution")
            }
            Self::NegativeBinomial => all(
                |x| x >= 0.0 && x.fract() == 0.0,
                "Negative Binomial data must be nonnegative integers",
            ),
            Self::GeneralizedPareto => all(
                |x| x >= 0.0,
                "Generalized Pareto data must not be below the threshold Theta",
            ),
            _ => Ok(()),
        }
    }

    /// Log density (or mass) at x; -Inf outside the support.
    pub(super) fn log_density(self, x: f64, p: &[f64]) -> f64 {
        match (self, p) {
            (Self::Beta, &[a, b]) => (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - log_beta(a, b),
            (Self::BirnbaumSaunders, &[beta, gamma]) => {
                let (r, s) = ((x / beta).sqrt(), (beta / x).sqrt());
                let z = (r - s) / gamma;
                ((r + s) / (2.0 * gamma * x)).ln() + distribution_math::standard_normal_log_pdf(z)
            }
            (Self::Burr, &[alpha, c, k]) => {
                let t = x / alpha;
                (k * c / alpha).ln() + (c - 1.0) * t.ln() - (k + 1.0) * t.powf(c).ln_1p()
            }
            (Self::ExtremeValue, &[mu, sigma]) => {
                let z = (x - mu) / sigma;
                z - z.exp() - sigma.ln()
            }
            (Self::GeneralizedExtremeValue, &[k, sigma, mu]) => {
                let z = (x - mu) / sigma;
                if k.abs() < 1e-12 {
                    -sigma.ln() - z - (-z).exp()
                } else {
                    let t = k * z;
                    if t <= -1.0 {
                        return f64::NEG_INFINITY;
                    }
                    let log_t = t.ln_1p();
                    -sigma.ln() - (1.0 + 1.0 / k) * log_t - (-log_t / k).exp()
                }
            }
            (Self::GeneralizedPareto, &[k, sigma]) => {
                let z = x / sigma;
                if k.abs() < 1e-12 {
                    -sigma.ln() - z
                } else {
                    let t = k * z;
                    if t <= -1.0 {
                        return f64::NEG_INFINITY;
                    }
                    -sigma.ln() - (1.0 + 1.0 / k) * t.ln_1p()
                }
            }
            (Self::Logistic, &[mu, sigma]) => logistic_log_density((x - mu) / sigma) - sigma.ln(),
            (Self::LogLogistic, &[mu, sigma]) => {
                let y = x.ln();
                logistic_log_density((y - mu) / sigma) - sigma.ln() - y
            }
            (Self::Nakagami, &[mu, omega]) => {
                std::f64::consts::LN_2 + mu * (mu / omega).ln() - log_gamma(mu)
                    + (2.0 * mu - 1.0) * x.ln()
                    - mu * x * x / omega
            }
            (Self::NegativeBinomial, &[r, prob]) => {
                log_gamma(x + r) - log_gamma(r) - log_gamma(x + 1.0)
                    + r * prob.ln()
                    + x * (-prob).ln_1p()
            }
            (Self::Rician, &[s, sigma]) => {
                let v = sigma * sigma;
                x.ln() - v.ln() - (x - s) * (x - s) / (2.0 * v) + log_scaled_bessel_i0(x * s / v)
            }
            (Self::TLocationScale, &[mu, sigma, nu]) => {
                let z = (x - mu) / sigma;
                log_gamma(0.5 * (nu + 1.0))
                    - log_gamma(0.5 * nu)
                    - 0.5 * (nu * std::f64::consts::PI).ln()
                    - sigma.ln()
                    - 0.5 * (nu + 1.0) * (z * z / nu).ln_1p()
            }
            _ => f64::NAN,
        }
    }

    /// (F(x), 1 - F(x)), each computed directly where the family allows.
    pub(super) fn tails(self, x: f64, p: &[f64]) -> (f64, f64) {
        use distribution_math::{
            regularized_beta, regularized_gamma_p, regularized_gamma_q, standard_normal_cdf,
            standard_normal_cdf_upper, student_t_cdf, student_t_cdf_upper,
        };
        let logistic = |z: f64| (1.0 / (1.0 + (-z).exp()), 1.0 / (1.0 + z.exp()));
        match (self, p) {
            (Self::Beta, &[a, b]) => {
                if x <= 0.0 {
                    (0.0, 1.0)
                } else if x >= 1.0 {
                    (1.0, 0.0)
                } else {
                    (regularized_beta(x, a, b), regularized_beta(1.0 - x, b, a))
                }
            }
            (Self::BirnbaumSaunders, &[beta, gamma]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                let z = ((x / beta).sqrt() - (beta / x).sqrt()) / gamma;
                (standard_normal_cdf(z), standard_normal_cdf_upper(z))
            }
            (Self::Burr, &[alpha, c, k]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                let log_upper = -k * (x / alpha).powf(c).ln_1p();
                (-log_upper.exp_m1(), log_upper.exp())
            }
            (Self::ExtremeValue, &[mu, sigma]) => {
                let w = ((x - mu) / sigma).exp();
                (-(-w).exp_m1(), (-w).exp())
            }
            (Self::GeneralizedExtremeValue, &[k, sigma, mu]) => {
                let z = (x - mu) / sigma;
                let u = if k.abs() < 1e-12 {
                    (-z).exp()
                } else if 1.0 + k * z <= 0.0 {
                    return if k > 0.0 { (0.0, 1.0) } else { (1.0, 0.0) };
                } else {
                    (-(k * z).ln_1p() / k).exp()
                };
                ((-u).exp(), -(-u).exp_m1())
            }
            (Self::GeneralizedPareto, &[k, sigma]) => {
                let z = x / sigma;
                if z <= 0.0 {
                    return (0.0, 1.0);
                }
                let log_upper = if k.abs() < 1e-12 {
                    -z
                } else if 1.0 + k * z <= 0.0 {
                    return (1.0, 0.0);
                } else {
                    -(k * z).ln_1p() / k
                };
                (-log_upper.exp_m1(), log_upper.exp())
            }
            (Self::Logistic, &[mu, sigma]) => logistic((x - mu) / sigma),
            (Self::LogLogistic, &[mu, sigma]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                logistic((x.ln() - mu) / sigma)
            }
            (Self::Nakagami, &[mu, omega]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                let u = mu * x * x / omega;
                (regularized_gamma_p(mu, u), regularized_gamma_q(mu, u))
            }
            (Self::Rician, &[s, sigma]) => {
                if x <= 0.0 {
                    return (0.0, 1.0);
                }
                rician_tails(s / sigma, x / sigma)
            }
            (Self::TLocationScale, &[mu, sigma, nu]) => {
                let z = (x - mu) / sigma;
                (student_t_cdf(z, nu), student_t_cdf_upper(z, nu))
            }
            (Self::NegativeBinomial, &[r, prob]) => {
                if x < 0.0 {
                    return (0.0, 1.0);
                }
                let n = x.floor();
                (
                    regularized_beta(prob, r, n + 1.0),
                    regularized_beta(1.0 - prob, n + 1.0, r),
                )
            }
            _ => (f64::NAN, f64::NAN),
        }
    }

    /// Moment-based starting values in the natural parameterization.
    pub(super) fn start(self, rows: &Rows) -> Vec<f64> {
        let mean = rows.mean(|x| x);
        let var = (rows.mean(|x| x * x) - mean * mean).max(f64::MIN_POSITIVE);
        let sd = var.sqrt();
        let pi = std::f64::consts::PI;
        match self {
            Self::Beta => {
                let common = (mean * (1.0 - mean) / var - 1.0).max(0.1);
                vec![(mean * common).max(1e-3), ((1.0 - mean) * common).max(1e-3)]
            }
            Self::BirnbaumSaunders => {
                let harmonic = 1.0 / rows.mean(|x| 1.0 / x);
                let beta = (mean * harmonic).sqrt();
                let gamma = (2.0 * ((mean / harmonic).sqrt() - 1.0)).max(1e-6).sqrt();
                vec![beta, gamma.max(1e-3)]
            }
            Self::Burr => vec![rows.median(), 1.0, 1.0],
            Self::ExtremeValue => {
                let sigma = sd * 6f64.sqrt() / pi;
                vec![mean + 0.577_215_664_901_532_9 * sigma, sigma]
            }
            Self::GeneralizedExtremeValue => {
                let sigma = sd * 6f64.sqrt() / pi;
                vec![0.0, sigma, mean - 0.577_215_664_901_532_9 * sigma]
            }
            Self::GeneralizedPareto => {
                let k = (0.5 * (1.0 - mean * mean / var)).clamp(-0.45, 0.45);
                vec![k, (mean * (1.0 - k)).max(f64::MIN_POSITIVE)]
            }
            Self::Logistic => vec![mean, sd * 3f64.sqrt() / pi],
            Self::LogLogistic => {
                let log_mean = rows.mean(f64::ln);
                let log_var =
                    (rows.mean(|x| x.ln() * x.ln()) - log_mean * log_mean).max(f64::MIN_POSITIVE);
                vec![log_mean, log_var.sqrt() * 3f64.sqrt() / pi]
            }
            Self::Nakagami => {
                let omega = rows.mean(|x| x * x);
                let fourth = rows.mean(|x| x.powi(4));
                let spread = (fourth - omega * omega).max(f64::MIN_POSITIVE);
                vec![(omega * omega / spread).max(0.51), omega]
            }
            Self::NegativeBinomial => {
                let prob = if var > mean { mean / var } else { 0.9 };
                vec![(mean * prob / (1.0 - prob)).max(1e-3), prob]
            }
            Self::Rician => {
                let omega = rows.mean(|x| x * x);
                let s = (2.0 * mean * mean - omega).max(0.0).sqrt();
                let sigma = (0.5 * (omega - s * s)).max(f64::MIN_POSITIVE).sqrt();
                vec![s.max(1e-3 * sd.max(1.0)), sigma]
            }
            Self::TLocationScale => vec![rows.median(), sd.max(f64::MIN_POSITIVE), 5.0],
        }
    }
}

/// Rows retained after dropping NaN rows and zero frequencies.
pub(super) struct Rows {
    values: Vec<f64>,
    weights: Vec<f64>,
    total: f64,
}

impl Rows {
    pub(super) fn new(
        data: &[f64],
        frequency: Option<&[f64]>,
        theta: f64,
        poll: &impl Fn() -> BuiltinResult<()>,
    ) -> BuiltinResult<Self> {
        if frequency.is_some_and(|frequency| frequency.len() != data.len()) {
            return Err(MLE.invalid("Frequency must contain one value per observation"));
        }
        let mut rows = Self {
            values: Vec::new(),
            weights: Vec::new(),
            total: 0.0,
        };
        for (index, &value) in data.iter().enumerate() {
            if index % 4096 == 0 {
                poll()?;
            }
            let weight = frequency.map_or(1.0, |f| f[index]);
            if value.is_nan() || weight.is_nan() {
                continue;
            }
            if !weight.is_finite() || weight < 0.0 || weight.fract() != 0.0 {
                return Err(
                    MLE.invalid("Frequency values must be nonnegative finite integer counts")
                );
            }
            if weight == 0.0 {
                continue;
            }
            if !value.is_finite() {
                return Err(MLE.invalid("data must not contain Inf values"));
            }
            rows.values.push(value - theta);
            rows.weights.push(weight);
            rows.total += weight;
        }
        if rows.values.is_empty() {
            return Err(MLE.invalid("at least one finite observation is required"));
        }
        Ok(rows)
    }

    fn mean(&self, f: impl Fn(f64) -> f64) -> f64 {
        self.values
            .iter()
            .zip(&self.weights)
            .map(|(&x, &w)| w * f(x))
            .sum::<f64>()
            / self.total
    }

    fn median(&self) -> f64 {
        let mut sorted = self.values.clone();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    }

    fn negative_log_likelihood(&self, family: OptimizedFamily, parameters: &[f64]) -> f64 {
        let total: f64 = self
            .values
            .iter()
            .zip(&self.weights)
            .map(|(&x, &w)| w * family.log_density(x, parameters))
            .sum();
        if total.is_nan() {
            f64::INFINITY
        } else {
            -total
        }
    }
}

struct Objective<'a> {
    family: OptimizedFamily,
    rows: &'a Rows,
    cooperation: ScalarCooperation,
    calls: usize,
}

const MAX_EVALUATIONS: usize = 40_000;

impl nm::Oracle for Objective<'_> {
    fn cooperation(&mut self) -> &mut ScalarCooperation {
        &mut self.cooperation
    }
    fn calls(&self) -> usize {
        self.calls
    }
    fn remaining(&self) -> usize {
        MAX_EVALUATIONS.saturating_sub(self.calls)
    }
    async fn measure(&mut self, x: &[f64]) -> BuiltinResult<nm::Measurement> {
        if self.calls >= MAX_EVALUATIONS {
            return Ok(nm::Measurement::Stopped(nm::OracleStop::Evaluations));
        }
        self.calls += 1;
        let parameters = natural(self.family, x);
        let value = self.rows.negative_log_likelihood(self.family, &parameters);
        Ok(nm::Measurement::Defined(if value.is_finite() {
            value
        } else {
            f64::INFINITY
        }))
    }
}

struct Silent;

impl nm::Events for Silent {
    async fn notify(
        &mut self,
        _phase: crate::builtins::math::optim::common::output_callback::OutputState,
        _point: &nm::Point,
        _iterations: usize,
        _calls: usize,
        _procedure: nm::Procedure,
        cooperation: &mut ScalarCooperation,
    ) -> BuiltinResult<bool> {
        if cooperation
            .runtime()
            .is_some_and(crate::context::RuntimeContext::is_cancelled)
        {
            return Ok(true);
        }
        Ok(false)
    }
}

fn natural(family: OptimizedFamily, coordinates: &[f64]) -> Vec<f64> {
    family
        .domains()
        .iter()
        .zip(coordinates)
        .map(|(domain, &c)| domain.natural_value(c))
        .collect()
}

fn policy() -> nm::Policy {
    nm::Policy {
        identity: runmat_builtins::MLE_CATALOG_ENTRY.identity,
        invalid: &runmat_builtins::MLE_ERROR_INVALID_ARGUMENT,
        allocation_identifier: "RunMat:mle:AllocationFailed",
        retry: crate::GpuGatherRetry::Never,
    }
}

pub(super) struct OptimizedFit {
    pub parameters: Vec<f64>,
    pub interval: Option<Vec<f64>>,
}

/// Maximize the likelihood and, on request, the Wald intervals.
pub(super) async fn fit(
    family: OptimizedFamily,
    rows: Rows,
    alpha: f64,
    with_interval: bool,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<OptimizedFit> {
    family.check_support(&rows)?;
    let start: Vec<f64> = family
        .start(&rows)
        .into_iter()
        .zip(family.domains())
        .map(|(value, domain)| domain.search_coordinate(value))
        .collect();
    let mut objective = Objective {
        family,
        rows: &rows,
        cooperation: ScalarCooperation::for_builtin(
            runmat_builtins::MLE_CATALOG_ENTRY.identity,
            runtime,
        ),
        calls: 0,
    };
    let controls = nm::Controls {
        tol_x: 1e-10,
        tol_fun: 1e-12,
        max_iter: 20_000,
    };
    // Restart once from the first optimum: a restarted simplex escapes the
    // early collapse that a single Nelder-Mead run can show.
    let mut point = start;
    for _ in 0..2 {
        let outcome = nm::minimize(
            policy(),
            nm::Initial::Evaluate(point),
            &mut objective,
            &controls,
            &mut Silent,
        )
        .await?;
        if runtime.is_some_and(crate::context::RuntimeContext::is_cancelled) {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(runtime));
        }
        if !outcome.point.f.is_finite() {
            return Err(MLE.numerical("the likelihood search found no finite likelihood"));
        }
        point = outcome.point.x;
    }
    let parameters = natural(family, &point);
    if !parameters.iter().all(|value| value.is_finite()) {
        return Err(MLE.numerical("parameter estimate is outside the finite double range"));
    }
    let interval = if with_interval {
        Some(wald_interval(family, &rows, &parameters, alpha)?)
    } else {
        None
    };
    Ok(OptimizedFit {
        parameters,
        interval,
    })
}

fn wald_interval(
    family: OptimizedFamily,
    rows: &Rows,
    parameters: &[f64],
    alpha: f64,
) -> BuiltinResult<Vec<f64>> {
    let n = parameters.len();
    let f = |p: &[f64]| rows.negative_log_likelihood(family, p);
    let steps: Vec<f64> = parameters
        .iter()
        .map(|&p| 1e-4 * p.abs().max(1e-2))
        .collect();
    let mut hessian = vec![0.0; n * n];
    let at = |offsets: &[(usize, f64)]| {
        let mut p = parameters.to_vec();
        for &(index, delta) in offsets {
            p[index] += delta;
        }
        f(&p)
    };
    let center = f(parameters);
    for i in 0..n {
        let hi = steps[i];
        hessian[i * n + i] = (at(&[(i, hi)]) - 2.0 * center + at(&[(i, -hi)])) / (hi * hi);
        for j in 0..i {
            let hj = steps[j];
            let value =
                (at(&[(i, hi), (j, hj)]) - at(&[(i, hi), (j, -hj)]) - at(&[(i, -hi), (j, hj)])
                    + at(&[(i, -hi), (j, -hj)]))
                    / (4.0 * hi * hj);
            hessian[i * n + j] = value;
            hessian[j * n + i] = value;
        }
    }
    let covariance = invert(&hessian, n)
        .ok_or_else(|| MLE.numerical("the observed information matrix is singular"))?;
    let critical = -distribution_math::standard_normal_inv(0.5 * alpha);
    let mut bounds = Vec::with_capacity(2 * n);
    for (index, (&estimate, domain)) in parameters.iter().zip(family.domains()).enumerate() {
        let variance = covariance[index * n + index];
        if !(variance.is_finite() && variance > 0.0) {
            return Err(MLE.numerical("the observed information matrix is not positive definite"));
        }
        let [lo, hi] = domain.wald(estimate, variance.sqrt(), critical)?;
        bounds.push(lo);
        bounds.push(hi);
    }
    Ok(bounds)
}

/// Gauss-Jordan inverse with partial pivoting of a small dense matrix.
pub(super) fn invert(matrix: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = matrix.to_vec();
    let mut inverse = vec![0.0; n * n];
    for i in 0..n {
        inverse[i * n + i] = 1.0;
    }
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&x, &y| a[x * n + column].abs().total_cmp(&a[y * n + column].abs()))?;
        if a[pivot * n + column].abs() < f64::MIN_POSITIVE {
            return None;
        }
        for k in 0..n {
            a.swap(column * n + k, pivot * n + k);
            inverse.swap(column * n + k, pivot * n + k);
        }
        let scale = a[column * n + column];
        for k in 0..n {
            a[column * n + k] /= scale;
            inverse[column * n + k] /= scale;
        }
        for row in 0..n {
            if row != column {
                let factor = a[row * n + column];
                for k in 0..n {
                    a[row * n + k] -= factor * a[column * n + k];
                    inverse[row * n + k] -= factor * inverse[column * n + k];
                }
            }
        }
    }
    Some(inverse)
}

fn logistic_log_density(z: f64) -> f64 {
    // log(e^-z / (1 + e^-z)^2), stable for both signs of z.
    -z.abs() - 2.0 * (-z.abs()).exp().ln_1p()
}

fn log_beta(a: f64, b: f64) -> f64 {
    log_gamma(a) + log_gamma(b) - log_gamma(a + b)
}

/// log Gamma(x) for x > 0 (Lanczos, g = 7).
pub(super) fn log_gamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection keeps accuracy near zero.
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - log_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut sum = COEFFICIENTS[0];
    for (index, &c) in COEFFICIENTS.iter().enumerate().skip(1) {
        sum += c / (x + index as f64);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// log(I0(z) * exp(-z)) for z >= 0 (Abramowitz and Stegun 9.8.1 and 9.8.2).
/// Rician (F, 1 - F) at `b = x / sigma` for `a = s / sigma`, from the
/// Marcum Q function `Q1(a, b) = 1 - F`. `(X / sigma)^2` is noncentral
/// chi-square with 2 degrees of freedom and noncentrality `a^2`, so each tail
/// is a Poisson(`a^2 / 2`) mixture of regularized gamma tails at `b^2 / 2`:
/// `Q1 = sum_k w_k Q(k + 1, b^2 / 2)`, `F = sum_k w_k P(k + 1, b^2 / 2)`.
/// Every term is positive, so both tails keep full relative accuracy. The sum
/// starts at the Poisson mode and runs outwards until the terms are below the
/// last bit of the partial sum.
pub(super) fn rician_tails(a: f64, b: f64) -> (f64, f64) {
    use distribution_math::{regularized_gamma_p, regularized_gamma_q};
    let mu = 0.5 * a * a;
    let u = 0.5 * b * b;
    if mu == 0.0 {
        return (-(-u).exp_m1(), (-u).exp());
    }
    let mode = mu.floor();
    let log_weight = |k: f64| -mu + k * mu.ln() - log_gamma(k + 1.0);
    let tail = |k: f64| {
        let w = log_weight(k).exp();
        (
            w * regularized_gamma_p(k + 1.0, u),
            w * regularized_gamma_q(k + 1.0, u),
            w,
        )
    };
    let (mut lower, mut upper, _) = tail(mode);
    const EPS: f64 = 1e-17;
    // Below the mode the weights and Q(k + 1, u) fall as k falls, while
    // P(k + 1, u) <= 1 rises: the weight bounds the lower-tail terms.
    let mut k = mode - 1.0;
    while k >= 0.0 {
        let (p, q, w) = tail(k);
        lower += p;
        upper += q;
        if (w <= EPS * lower && q <= EPS * upper) || w == 0.0 {
            break;
        }
        k -= 1.0;
    }
    // Above the mode the weights fall faster than geometrically and
    // P(k + 1, u) falls with them, while Q(k + 1, u) <= 1 rises.
    let mut k = mode + 1.0;
    while k <= mode + 1.0e6 {
        let (p, q, w) = tail(k);
        lower += p;
        upper += q;
        if (p <= EPS * lower && w <= EPS * upper) || w == 0.0 {
            break;
        }
        k += 1.0;
    }
    (lower, upper)
}

fn log_scaled_bessel_i0(z: f64) -> f64 {
    if z <= 3.75 {
        let t = (z / 3.75).powi(2);
        let i0 = 1.0
            + t * (3.515_622_9
                + t * (3.089_942_4
                    + t * (1.206_749_2 + t * (0.265_973_2 + t * (0.036_076_8 + t * 0.004_581_3)))));
        i0.ln() - z
    } else {
        let t = 3.75 / z;
        let p = 0.398_942_28
            + t * (0.013_285_92
                + t * (0.002_253_19
                    + t * (-0.001_575_65
                        + t * (0.009_162_81
                            + t * (-0.020_577_06
                                + t * (0.026_355_37 + t * (-0.016_476_33 + t * 0.003_923_77)))))));
        p.ln() - 0.5 * z.ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_gamma_matches_known_values() {
        assert!((log_gamma(1.0)).abs() < 1e-13);
        assert!((log_gamma(5.0) - 24f64.ln()).abs() < 1e-12);
        assert!((log_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
    }

    #[test]
    fn rician_marcum_tails_match_high_precision_references() {
        // (a, b, F, Q1) with Q1(a, b) = 1 - F, from the same Poisson-gamma
        // mixture evaluated in 80-digit decimal arithmetic. Adaptive
        // quadrature of the density agrees only to about 1e-10 relative,
        // which is why the earlier quadrature tails could not be verified.
        // The series is limited by the regularized gamma tails (~1e-13).
        let cases: [(f64, f64, f64, f64); 11] = [
            (0.0, 1.0, 0.3934693402873666, 0.6065306597126334),
            (0.3, 0.2, 0.018938509840650083, 0.98106149015935),
            (1.0, 1.0, 0.2671201962031798, 0.7328798037968203),
            (2.0, 1.5, 0.2092322206032299, 0.7907677793967701),
            (2.0, 4.0, 0.965865155068556, 0.03413484493144408),
            (5.0, 5.5, 0.6569332459013019, 0.3430667540986982),
            (12.0, 9.0, 0.0011517582630585126, 0.9988482417369415),
            (12.0, 15.0, 0.9984756077165232, 0.0015243922834767456),
            (40.0, 41.0, 0.8383385534093557, 0.16166144659064433),
            (1.0, 30.0, 1.0, 1.8105713778406754e-184),
            (3.0, 0.01, 5.554984292637669e-07, 0.9999994445015707),
        ];
        for (a, b, f_ref, q_ref) in cases {
            let (f, q) = rician_tails(a, b);
            assert!(
                ((f - f_ref) / f_ref).abs() <= 1e-12,
                "F({a},{b}) {f} vs {f_ref}"
            );
            assert!(
                ((q - q_ref) / q_ref).abs() <= 1e-12,
                "Q({a},{b}) {q} vs {q_ref}"
            );
        }
        // The density integrates to the cdf (quadrature tolerance).
        let p = [2.0, 1.0];
        let density = |t: f64| OptimizedFamily::Rician.log_density(t, &p).exp();
        let lower = super::super::stable::integrate(&density, 0.0, 1.5);
        assert!((rician_tails(2.0, 1.5).0 - lower).abs() <= 1e-9);
    }

    #[test]
    fn densities_integrate_to_one() {
        let cases: &[(OptimizedFamily, &[f64], f64, f64)] = &[
            (OptimizedFamily::Beta, &[2.0, 3.0], 0.0, 1.0),
            (OptimizedFamily::BirnbaumSaunders, &[1.5, 0.5], 0.0, 30.0),
            (OptimizedFamily::Burr, &[1.0, 2.0, 1.5], 0.0, 200.0),
            (OptimizedFamily::ExtremeValue, &[1.0, 2.0], -40.0, 15.0),
            (
                OptimizedFamily::GeneralizedExtremeValue,
                &[0.2, 1.0, 0.0],
                -4.9,
                400.0,
            ),
            (OptimizedFamily::GeneralizedPareto, &[-0.25, 1.0], 0.0, 4.0),
            (OptimizedFamily::Logistic, &[0.5, 1.5], -60.0, 60.0),
            (OptimizedFamily::LogLogistic, &[0.0, 0.3], 0.0, 200.0),
            (OptimizedFamily::Nakagami, &[1.5, 2.0], 0.0, 15.0),
            (OptimizedFamily::Rician, &[2.0, 1.0], 0.0, 15.0),
            (
                OptimizedFamily::TLocationScale,
                &[1.0, 2.0, 4.0],
                -2000.0,
                2000.0,
            ),
        ];
        for &(family, parameters, lo, hi) in cases {
            let steps = 400_000;
            let h = (hi - lo) / steps as f64;
            let total: f64 = (0..steps)
                .map(|i| {
                    let x = lo + (i as f64 + 0.5) * h;
                    let value = family.log_density(x, parameters).exp();
                    if value.is_finite() {
                        value * h
                    } else {
                        0.0
                    }
                })
                .sum();
            assert!((total - 1.0).abs() < 2e-3, "{family:?}: {total}");
        }
        let mass: f64 = (0..2000)
            .map(|k| {
                OptimizedFamily::NegativeBinomial
                    .log_density(k as f64, &[3.0, 0.4])
                    .exp()
            })
            .sum();
        assert!((mass - 1.0).abs() < 1e-10);
    }
}
