//! Censored, truncated and custom likelihoods on the shared Nelder-Mead engine.
//!
//! One negative log-likelihood serves every case of the mle reference page's
//! Algorithms section: an exact observation contributes `log f(x)`, a left
//! censored one `log F(x)`, a right censored one `log(1 - F(x))`, an interval
//! `log(F(xU) - F(xL))`, and truncation to `[L, U]` subtracts
//! `log(F(U) - F(L))` per observation. The density and cdf come from a
//! built-in family or from the caller's `pdf`/`cdf`, `logpdf`/`logsf`; an
//! `nloglf` function returns the whole negative log-likelihood itself.

use super::optimized::Domain;
use super::*;
use crate::builtins::math::optim::common::{self as optim, nelder_mead as nm, ScalarCooperation};
use crate::builtins::stats::summary::distribution_math;

/// How one row of the sample was observed.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Observed {
    Exact,
    Left,
    Right,
    /// Between `x` and `upper`.
    Interval,
}

#[derive(Clone, Copy)]
pub(super) struct Row {
    pub observed: Observed,
    pub x: f64,
    pub upper: f64,
    pub weight: f64,
}

/// A caller function and the extra arguments of its `{handle, args...}` form.
pub(super) struct Callable {
    handle: Value,
    extra: Vec<Value>,
}

impl Callable {
    pub(super) fn parse(value: &Value, role: &str) -> BuiltinResult<Self> {
        match value {
            Value::FunctionHandle(_) | Value::Closure(_) => Ok(Self {
                handle: value.clone(),
                extra: Vec::new(),
            }),
            Value::Cell(cell)
                if cell
                    .data()
                    .first()
                    .is_some_and(|f| matches!(f, Value::FunctionHandle(_) | Value::Closure(_))) =>
            {
                Ok(Self {
                    handle: cell.data()[0].clone(),
                    extra: cell.data()[1..].to_vec(),
                })
            }
            _ => Err(MLE.invalid(format_args!(
                "{role} must be a function handle or a cell array {{handle, args...}}"
            ))),
        }
    }
}

/// A likelihood the caller defines.
pub(super) enum Custom {
    Density {
        pdf: Callable,
        cdf: Option<Callable>,
    },
    LogDensity {
        logpdf: Callable,
        logsf: Option<Callable>,
    },
    Nloglf(Callable),
}

/// The distribution whose likelihood is maximized.
pub(super) enum Model {
    Shared(DistributionKind),
    Family(super::families::Family),
    Custom(Box<Custom>),
}

impl Model {
    /// Built-in families search each parameter in the coordinate of its
    /// domain (log scale for positive parameters); custom parameters are
    /// searched as given, within LowerBound and UpperBound.
    fn domains(&self) -> Vec<Domain> {
        match self {
            Model::Shared(kind) => match kind {
                DistributionKind::Normal | DistributionKind::Lognormal => {
                    vec![Domain::Real, Domain::Positive]
                }
                DistributionKind::Exponential | DistributionKind::Poisson => vec![Domain::Positive],
                DistributionKind::Gamma | DistributionKind::Weibull => {
                    vec![Domain::Positive, Domain::Positive]
                }
            },
            Model::Family(family) => family.domains(),
            Model::Custom(_) => Vec::new(),
        }
    }
}

/// `statset("mlecustom")` controls and the optimizer choice.
pub(super) struct Controls {
    pub max_iter: usize,
    pub max_fun_evals: usize,
    pub tol_x: f64,
    pub tol_fun: f64,
    pub fun_val_check: bool,
    pub fmincon: bool,
}

impl Controls {
    /// The mlecustom defaults (MaxIter 200, MaxFunEvals 400, TolX and TolFun
    /// 1e-6, FunValCheck on).
    pub(super) fn mlecustom() -> Self {
        Self {
            max_iter: 200,
            max_fun_evals: 400,
            tol_x: 1e-6,
            tol_fun: 1e-6,
            fun_val_check: true,
            fmincon: false,
        }
    }

    /// Built-in families converge tightly unless Options says otherwise.
    pub(super) fn builtin() -> Self {
        Self {
            max_iter: 20_000,
            max_fun_evals: 40_000,
            tol_x: 1e-10,
            tol_fun: 1e-12,
            fun_val_check: false,
            fmincon: false,
        }
    }

    pub(super) fn apply_statset(&mut self, value: &Value) -> BuiltinResult<()> {
        let Value::Struct(options) = value else {
            return Err(MLE.invalid("Options must be a statset structure"));
        };
        for (name, field) in &options.fields {
            let empty = matches!(field, Value::Tensor(t) if t.is_empty());
            if empty {
                continue;
            }
            let number = || -> BuiltinResult<f64> {
                match field {
                    Value::Num(v) => Ok(*v),
                    Value::Int(v) => Ok(v.to_f64()),
                    Value::Tensor(t) if t.len() == 1 => {
                        Ok(crate::builtins::common::tensor::tensor_value_f64(t, 0))
                    }
                    _ => Err(MLE.invalid(format_args!("Options.{name} must be a scalar"))),
                }
            };
            match name.to_ascii_lowercase().as_str() {
                "maxiter" => self.max_iter = count(number()?, name)?,
                "maxfunevals" => self.max_fun_evals = count(number()?, name)?,
                "tolx" => self.tol_x = tolerance(number()?, name)?,
                "tolfun" => self.tol_fun = tolerance(number()?, name)?,
                "funvalcheck" => {
                    self.fun_val_check = option_text(field, "Options.FunValCheck")? == "on"
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn count(value: f64, name: &str) -> BuiltinResult<usize> {
    if value.is_finite() && value >= 1.0 {
        Ok(value.floor() as usize)
    } else if value == f64::INFINITY {
        Ok(usize::MAX / 2)
    } else {
        Err(MLE.invalid(format_args!("Options.{name} must be a positive count")))
    }
}

fn tolerance(value: f64, name: &str) -> BuiltinResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MLE.invalid(format_args!(
            "Options.{name} must be a nonnegative finite scalar"
        )))
    }
}

/// The sample as passed to an `nloglf` function.
pub(super) struct Raw {
    pub data: Value,
    pub cens: Value,
    pub freq: Value,
}

pub(super) struct Problem<'a> {
    pub model: Model,
    pub rows: &'a [Row],
    pub raw: Raw,
    pub truncation: Option<(f64, f64)>,
    pub start: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub controls: Controls,
}

struct Objective<'a, 'b> {
    problem: &'b Problem<'a>,
    cooperation: ScalarCooperation,
    calls: usize,
    max_calls: usize,
    /// `fmincon`: bounded coordinates map onto the box.
    transformed: bool,
}

fn natural_value(lower: f64, upper: f64, domain: Domain, c: f64, transformed: bool) -> f64 {
    if domain != Domain::Real {
        return domain.natural_value(c);
    }
    if !transformed {
        return c;
    }
    match (lower.is_finite(), upper.is_finite()) {
        (true, true) => lower + (upper - lower) * 0.5 * (c.sin() + 1.0),
        (true, false) => lower + c * c,
        (false, true) => upper - c * c,
        (false, false) => c,
    }
}

fn coordinate(lower: f64, upper: f64, domain: Domain, v: f64, transformed: bool) -> f64 {
    if domain != Domain::Real {
        return domain.search_coordinate(v);
    }
    if !transformed {
        return v;
    }
    match (lower.is_finite(), upper.is_finite()) {
        (true, true) => {
            let t = (2.0 * (v - lower) / (upper - lower) - 1.0).clamp(-1.0, 1.0);
            t.asin()
        }
        (true, false) => (v - lower).max(0.0).sqrt(),
        (false, true) => (upper - v).max(0.0).sqrt(),
        (false, false) => v,
    }
}

impl Problem<'_> {
    fn domain(&self, index: usize) -> Domain {
        self.model
            .domains()
            .get(index)
            .copied()
            .unwrap_or(Domain::Real)
    }

    fn natural(&self, coordinates: &[f64], transformed: bool) -> Vec<f64> {
        coordinates
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                natural_value(self.lower[i], self.upper[i], self.domain(i), c, transformed)
            })
            .collect()
    }

    fn coordinates(&self, values: &[f64], transformed: bool) -> Vec<f64> {
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| coordinate(self.lower[i], self.upper[i], self.domain(i), v, transformed))
            .collect()
    }

    fn in_bounds(&self, p: &[f64]) -> bool {
        p.iter()
            .enumerate()
            .all(|(i, &v)| v >= self.lower[i] && v <= self.upper[i])
    }

    /// The negative log-likelihood at natural parameters `p`; outside the
    /// bounds it is infinite when `bounded`.
    async fn nll(
        &self,
        p: &[f64],
        bounded: bool,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<f64> {
        if bounded && !self.in_bounds(p) {
            return Ok(f64::INFINITY);
        }
        let value = match &self.model {
            Model::Shared(kind) => self.shared_nll(*kind, p),
            Model::Family(family) => self.family_nll(*family, p),
            Model::Custom(custom) if matches!(**custom, Custom::Nloglf(_)) => {
                let Custom::Nloglf(f) = &**custom else {
                    unreachable!("matched nloglf");
                };
                let params = Value::Tensor(
                    Tensor::new(p.to_vec(), vec![1, p.len()])
                        .map_err(|m| internal_for("mle", format!("mle: {m}")))?,
                );
                let mut args = vec![
                    params,
                    self.raw.data.clone(),
                    self.raw.cens.clone(),
                    self.raw.freq.clone(),
                ];
                if let Some((lo, hi)) = self.truncation {
                    args.push(Value::Tensor(
                        Tensor::new(vec![lo, hi], vec![1, 2])
                            .map_err(|m| internal_for("mle", format!("mle: {m}")))?,
                    ));
                }
                args.extend(f.extra.iter().cloned());
                let values = call(runtime, &f.handle, args).await?;
                match values.as_slice() {
                    [value] => *value,
                    _ => return Err(MLE.invalid("nloglf must return a scalar")),
                }
            }
            Model::Custom(custom) => self.custom_nll(custom, p, runtime).await?,
        };
        Ok(value)
    }

    fn shared_nll(&self, kind: DistributionKind, p: &[f64]) -> f64 {
        let fit = FittedDistribution {
            kind,
            parameters: p.to_vec(),
            nlogl: 0.0,
            observations: 0.0,
        };
        self.closed_nll(
            |x| pdf_scalar_raw(kind, p, x).ln(),
            |x| {
                (
                    cdf_scalar_with_tail(&fit, x, CdfTail::Lower),
                    cdf_scalar_with_tail(&fit, x, CdfTail::Upper),
                )
            },
        )
    }

    fn family_nll(&self, family: super::families::Family, p: &[f64]) -> f64 {
        self.closed_nll(|x| family.log_density(x, p), |x| family.tails(x, p))
    }

    /// The negative log-likelihood from a log density and the pair of
    /// tail probabilities `(F(x), 1 - F(x))`.
    fn closed_nll(&self, log_pdf: impl Fn(f64) -> f64, tails: impl Fn(f64) -> (f64, f64)) -> f64 {
        let mut total = 0.0;
        for row in self.rows {
            let log = match row.observed {
                Observed::Exact => log_pdf(row.x),
                Observed::Left => tails(row.x).0.ln(),
                Observed::Right => tails(row.x).1.ln(),
                Observed::Interval => {
                    let ((f_lower, s_lower), (f_upper, s_upper)) = (tails(row.x), tails(row.upper));
                    interval_mass(f_lower, f_upper, s_lower, s_upper).ln()
                }
            };
            total += row.weight * log;
        }
        if let Some((lo, hi)) = self.truncation {
            let ((f_lower, s_lower), (f_upper, s_upper)) = (tails(lo), tails(hi));
            let mass = interval_mass(f_lower, f_upper, s_lower, s_upper);
            total -= self.rows.iter().map(|row| row.weight).sum::<f64>() * mass.ln();
        }
        if total.is_nan() {
            f64::INFINITY
        } else {
            -total
        }
    }

    async fn custom_nll(
        &self,
        custom: &Custom,
        p: &[f64],
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<f64> {
        let exact: Vec<f64> = self.select(|r| r.observed == Observed::Exact, |r| r.x);
        let exact_w: Vec<f64> = self.select(|r| r.observed == Observed::Exact, |r| r.weight);
        let mut total = 0.0;
        let (density, log_density, tail) = match custom {
            Custom::Density { pdf, cdf } => (Some(pdf), None, cdf.as_ref()),
            Custom::LogDensity { logpdf, logsf } => (None, Some(logpdf), logsf.as_ref()),
            Custom::Nloglf(_) => unreachable!("nloglf handled by the caller"),
        };
        if !exact.is_empty() {
            let values = match (density, log_density) {
                (Some(f), _) => evaluate(runtime, f, &exact, p)
                    .await?
                    .iter()
                    .map(|v| v.ln())
                    .collect(),
                (_, Some(f)) => evaluate(runtime, f, &exact, p).await?,
                _ => Vec::new(),
            };
            if values.len() != exact.len() {
                return Err(
                    MLE.invalid("the density function must return one value per observation")
                );
            }
            total += values.iter().zip(&exact_w).map(|(v, w)| w * v).sum::<f64>();
        }
        // log F(x) and log(1 - F(x)) from a cdf or a log survival function.
        let censored_points: Vec<f64> = {
            let mut points = Vec::new();
            for row in self.rows {
                match row.observed {
                    Observed::Exact => {}
                    Observed::Left | Observed::Right => points.push(row.x),
                    Observed::Interval => {
                        points.push(row.x);
                        points.push(row.upper);
                    }
                }
            }
            if let Some((lo, hi)) = self.truncation {
                points.push(lo);
                points.push(hi);
            }
            points
        };
        if censored_points.is_empty() {
            return Ok(-total);
        }
        let Some(tail) = tail else {
            return Err(
                MLE.invalid("censored or truncated data needs cdf with pdf, or logsf with logpdf")
            );
        };
        let raw = evaluate(runtime, tail, &censored_points, p).await?;
        if raw.len() != censored_points.len() {
            return Err(MLE.invalid("the cdf function must return one value per observation"));
        }
        // (cdf, survival) at each point.
        let pairs: Vec<(f64, f64)> = raw
            .iter()
            .map(|&v| {
                if density.is_some() {
                    (v, 1.0 - v)
                } else {
                    let sf = v.exp();
                    (1.0 - sf, sf)
                }
            })
            .collect();
        let mut next = pairs.iter();
        for row in self.rows {
            let log = match row.observed {
                Observed::Exact => continue,
                Observed::Left => next.next().map_or(f64::NAN, |(f, _)| f.ln()),
                Observed::Right => next.next().map_or(f64::NAN, |(_, s)| s.ln()),
                Observed::Interval => {
                    let (fl, sl) = *next.next().unwrap_or(&(f64::NAN, f64::NAN));
                    let (fu, su) = *next.next().unwrap_or(&(f64::NAN, f64::NAN));
                    interval_mass(fl, fu, sl, su).ln()
                }
            };
            total += row.weight * log;
        }
        if self.truncation.is_some() {
            let (fl, sl) = *next.next().unwrap_or(&(f64::NAN, f64::NAN));
            let (fu, su) = *next.next().unwrap_or(&(f64::NAN, f64::NAN));
            let mass = interval_mass(fl, fu, sl, su);
            total -= self.rows.iter().map(|row| row.weight).sum::<f64>() * mass.ln();
        }
        Ok(if total.is_nan() {
            f64::INFINITY
        } else {
            -total
        })
    }

    fn select(&self, keep: impl Fn(&Row) -> bool, map: impl Fn(&Row) -> f64) -> Vec<f64> {
        self.rows.iter().filter(|r| keep(r)).map(map).collect()
    }
}

/// `F(U) - F(L)`, taken from the survival side in the upper tail so that a
/// far-right interval keeps its precision.
fn interval_mass(f_lower: f64, f_upper: f64, s_lower: f64, s_upper: f64) -> f64 {
    if f_lower > 0.5 {
        s_lower - s_upper
    } else {
        f_upper - f_lower
    }
}

async fn call(
    runtime: Option<&RuntimeContext>,
    handle: &Value,
    args: Vec<Value>,
) -> BuiltinResult<Vec<f64>> {
    let value = optim::call_function_in_context(runtime, handle, args, 1).await?;
    let runtime = runtime.cloned();
    value
        .with_owned_async(|value| async move {
            let value =
                crate::dispatcher::gather_if_needed_in_context_async(&value, runtime.as_ref())
                    .await?;
            let tensor = crate::builtins::common::tensor::value_into_tensor_for("mle", value)
                .map_err(|message| {
                    MLE.invalid(format_args!("custom function result: {message}"))
                })?;
            Ok((0..tensor.len())
                .map(|i| crate::builtins::common::tensor::tensor_value_f64(&tensor, i))
                .collect())
        })
        .await
}

/// `f(x, p1, ..., pk, extra...)` with `x` a column of observations.
async fn evaluate(
    runtime: Option<&RuntimeContext>,
    f: &Callable,
    x: &[f64],
    p: &[f64],
) -> BuiltinResult<Vec<f64>> {
    let mut args = Vec::with_capacity(1 + p.len() + f.extra.len());
    args.push(Value::Tensor(
        Tensor::new(x.to_vec(), vec![x.len(), 1])
            .map_err(|m| internal_for("mle", format!("mle: {m}")))?,
    ));
    args.extend(p.iter().map(|&v| Value::Num(v)));
    args.extend(f.extra.iter().cloned());
    call(runtime, &f.handle, args).await
}

impl nm::Oracle for Objective<'_, '_> {
    fn cooperation(&mut self) -> &mut ScalarCooperation {
        &mut self.cooperation
    }
    fn calls(&self) -> usize {
        self.calls
    }
    fn remaining(&self) -> usize {
        self.max_calls.saturating_sub(self.calls)
    }
    async fn measure(&mut self, x: &[f64]) -> BuiltinResult<nm::Measurement> {
        if self.calls >= self.max_calls {
            return Ok(nm::Measurement::Stopped(nm::OracleStop::Evaluations));
        }
        self.calls += 1;
        self.cooperation.completed(1).await?;
        let p = self.problem.natural(x, self.transformed);
        let runtime = self.cooperation.runtime().cloned();
        let value = self.problem.nll(&p, true, runtime.as_ref()).await?;
        if value.is_nan() && self.problem.controls.fun_val_check {
            return Err(build_runtime_error(
                "mle: the negative log-likelihood is NaN (FunValCheck)",
            )
            .with_builtin("mle")
            .with_identifier("RunMat:mle:InvalidFunctionValue")
            .build());
        }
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
        Ok(cooperation
            .runtime()
            .is_some_and(crate::context::RuntimeContext::is_cancelled))
    }
}

pub(super) struct Fit {
    pub parameters: Vec<f64>,
    pub interval: Option<Vec<f64>>,
}

/// Maximize the likelihood from `start` and, on request, Wald intervals.
pub(super) async fn fit(
    problem: Problem<'_>,
    alpha: f64,
    with_interval: bool,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Fit> {
    let n = problem.start.len();
    if problem.lower.len() != n || problem.upper.len() != n {
        return Err(MLE.invalid("LowerBound and UpperBound must have the length of Start"));
    }
    if !problem.in_bounds(&problem.start) {
        return Err(MLE.invalid("Start must lie within LowerBound and UpperBound"));
    }
    let transformed = problem.controls.fmincon;
    let builtin = !matches!(problem.model, Model::Custom(_));
    let mut objective = Objective {
        problem: &problem,
        cooperation: ScalarCooperation::for_builtin(
            runmat_builtins::MLE_CATALOG_ENTRY.identity,
            runtime,
        ),
        calls: 0,
        max_calls: problem.controls.max_fun_evals,
        transformed,
    };
    let controls = nm::Controls {
        tol_x: problem.controls.tol_x,
        tol_fun: problem.controls.tol_fun,
        max_iter: problem.controls.max_iter,
    };
    let mut point = problem.coordinates(&problem.start, transformed);
    // Built-in families restart once from the first optimum, as the
    // optimized families do; custom fits run the caller's budget once.
    for _ in 0..if builtin { 2 } else { 1 } {
        let outcome = nm::minimize(
            policy(),
            nm::Initial::Evaluate(point),
            &mut objective,
            &controls,
            &mut Silent,
        )
        .await?;
        if runtime.is_some_and(RuntimeContext::is_cancelled) {
            return Err(ExecutionServiceError::Cancelled.into_runtime_error_in_context(runtime));
        }
        if !outcome.point.f.is_finite() {
            return Err(MLE.numerical("the likelihood search found no finite likelihood"));
        }
        point = outcome.point.x;
    }
    let parameters = problem.natural(&point, transformed);
    if !parameters.iter().all(|value| value.is_finite()) {
        return Err(MLE.numerical("parameter estimate is outside the finite double range"));
    }
    let interval = if with_interval {
        Some(wald(&problem, &parameters, alpha, runtime).await?)
    } else {
        None
    };
    Ok(Fit {
        parameters,
        interval,
    })
}

fn policy() -> nm::Policy {
    nm::Policy {
        identity: runmat_builtins::MLE_CATALOG_ENTRY.identity,
        invalid: &runmat_builtins::MLE_ERROR_INVALID_ARGUMENT,
        allocation_identifier: "RunMat:mle:AllocationFailed",
        retry: crate::GpuGatherRetry::Never,
    }
}

/// Wald intervals from a central-difference observed information. Positive
/// built-in parameters use the log scale; other parameters are symmetric.
async fn wald(
    problem: &Problem<'_>,
    p: &[f64],
    alpha: f64,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Vec<f64>> {
    let n = p.len();
    let steps: Vec<f64> = p.iter().map(|&v| 1e-4 * v.abs().max(1e-2)).collect();
    let at = async |offsets: &[(usize, f64)]| -> BuiltinResult<f64> {
        let mut q = p.to_vec();
        for &(i, d) in offsets {
            q[i] += d;
        }
        // The information is a local property of the likelihood; bounds
        // do not apply to the difference stencil.
        problem.nll(&q, false, runtime).await
    };
    let center = at(&[]).await?;
    let mut hessian = vec![0.0; n * n];
    for i in 0..n {
        let hi = steps[i];
        hessian[i * n + i] =
            (at(&[(i, hi)]).await? - 2.0 * center + at(&[(i, -hi)]).await?) / (hi * hi);
        for j in 0..i {
            let hj = steps[j];
            let value = (at(&[(i, hi), (j, hj)]).await?
                - at(&[(i, hi), (j, -hj)]).await?
                - at(&[(i, -hi), (j, hj)]).await?
                + at(&[(i, -hi), (j, -hj)]).await?)
                / (4.0 * hi * hj);
            hessian[i * n + j] = value;
            hessian[j * n + i] = value;
        }
    }
    let covariance = super::optimized::invert(&hessian, n)
        .ok_or_else(|| MLE.numerical("the observed information matrix is singular"))?;
    let critical = -distribution_math::standard_normal_inv(0.5 * alpha);
    let mut bounds = Vec::with_capacity(2 * n);
    for (i, &estimate) in p.iter().enumerate() {
        let variance = covariance[i * n + i];
        if !(variance.is_finite() && variance > 0.0) {
            return Err(MLE.numerical("the observed information matrix is not positive definite"));
        }
        let [lo, hi] = problem
            .domain(i)
            .wald(estimate, variance.sqrt(), critical)?;
        bounds.push(lo);
        bounds.push(hi);
    }
    Ok(bounds)
}
