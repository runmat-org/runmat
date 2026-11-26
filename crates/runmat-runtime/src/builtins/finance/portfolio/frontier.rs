//! Efficient portfolios: frontier limits, the frontier, portfolios by target
//! return or risk, the maximum Sharpe ratio portfolio and custom objectives.

use runmat_value::Value;

use super::solver::{Goal, Model, Outcome, Relax, Solver};
use super::state::{self, column, empty, Mat, Port};
use super::{call_n, invalid, outputs, Call};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Net return of weights `x`: `RiskFreeRate*(1 - sum(x)) + AssetMean'*x`
/// less buy and sell costs relative to InitPort.
pub(super) fn port_return(port: &Port, x: &[f64]) -> f64 {
    let n = x.len();
    let rf = port.risk_free_rate.unwrap_or(0.0);
    let mean = port.asset_mean.as_deref().unwrap_or(&[]);
    let x0 = port.init(n);
    let mut r = rf * (1.0 - x.iter().sum::<f64>());
    for i in 0..n {
        r += mean.get(i).copied().unwrap_or(0.0) * x[i];
        let trade = x[i] - x0[i];
        if let Some(c) = &port.buy_cost {
            r -= c[i] * trade.max(0.0);
        }
        if let Some(c) = &port.sell_cost {
            r -= c[i] * (-trade).max(0.0);
        }
    }
    r
}

pub(super) fn port_risk(port: &Port, x: &[f64]) -> f64 {
    let Some(c) = &port.asset_covar else {
        return f64::NAN;
    };
    let n = x.len();
    let mut v = 0.0;
    for i in 0..n {
        for j in 0..n {
            v += x[i] * c.at(i, j) * x[j];
        }
    }
    v.max(0.0).sqrt()
}

/// `[pwgt, pbuy, psell]` for portfolios given as columns.
pub(super) fn weights_outputs(port: &Port, columns: &[Vec<f64>]) -> BuiltinResult<Value> {
    Ok(outputs(weights_values(port, columns)?))
}

fn weights_values(port: &Port, columns: &[Vec<f64>]) -> BuiltinResult<Vec<Value>> {
    let n = port.n()?;
    let x0 = port.init(n);
    let buys: Vec<Vec<f64>> = columns
        .iter()
        .map(|x| x.iter().zip(&x0).map(|(a, b)| (a - b).max(0.0)).collect())
        .collect();
    let sells: Vec<Vec<f64>> = columns
        .iter()
        .map(|x| x.iter().zip(&x0).map(|(a, b)| (b - a).max(0.0)).collect())
        .collect();
    Ok(vec![
        Mat::from_cols(n, columns).value()?,
        Mat::from_cols(n, &buys).value()?,
        Mat::from_cols(n, &sells).value()?,
    ])
}

pub(super) struct Limits {
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

impl Solver<'_> {
    /// The minimum-risk portfolio, taking the highest return among
    /// portfolios with the same risk.
    pub(super) async fn min_risk(&self, model: &Model) -> BuiltinResult<Vec<f64>> {
        let x = self.solve(model, Goal::MinRisk).await?;
        if self.port.asset_mean.is_none() || !model.binaries.is_empty() {
            return Ok(x);
        }
        let risk = port_risk(self.port, &x);
        let limit = risk * (1.0 + 1e-7) + 1e-10;
        match self.solve(model, Goal::MaxReturnAtRisk(limit)).await {
            // Keep the tie-break only when the conic solve stays at the
            // minimum risk; otherwise its tolerance would move the point.
            Ok(better)
                if port_return(self.port, &better) > port_return(self.port, &x)
                    && port_risk(self.port, &better) <= limit =>
            {
                Ok(better)
            }
            _ => Ok(x),
        }
    }

    /// The maximum-return portfolio with the lowest risk among those with
    /// the same return.
    pub(super) async fn max_return(&self, model: &Model) -> BuiltinResult<Vec<f64>> {
        let x = self.solve(model, Goal::MaxReturn).await?;
        if self.port.asset_covar.is_none() {
            return Ok(x);
        }
        let r = port_return(self.port, &x);
        let target = r - 1e-9 * r.abs().max(1.0);
        match self.solve(model, Goal::MinRiskAtReturn(target)).await {
            Ok(better) if port_risk(self.port, &better) <= port_risk(self.port, &x) => Ok(better),
            _ => Ok(x),
        }
    }

    pub(super) async fn limits(&self, model: &Model) -> BuiltinResult<Limits> {
        Ok(Limits {
            min: self.min_risk(model).await?,
            max: self.max_return(model).await?,
        })
    }

    /// Portfolios on the frontier at the target returns (clamped to the
    /// efficient range).
    pub(super) async fn by_return(
        &self,
        model: &Model,
        limits: &Limits,
        targets: &[f64],
    ) -> BuiltinResult<Vec<Vec<f64>>> {
        let lo = port_return(self.port, &limits.min);
        let hi = port_return(self.port, &limits.max);
        let mut out = Vec::with_capacity(targets.len());
        for &t in targets {
            let tol = 1e-10 * hi.abs().max(1.0);
            out.push(if t <= lo + tol {
                limits.min.clone()
            } else if t >= hi - tol {
                limits.max.clone()
            } else {
                self.solve(model, Goal::MinRiskAtReturn(t)).await?
            });
        }
        Ok(out)
    }
}

fn solver<'a>(call: &'a Call<'_>) -> Solver<'a> {
    Solver {
        runtime: call.runtime,
        port: &call.port,
    }
}

/// `estimateFrontier(obj, NumPorts)`.
pub(super) async fn estimate_frontier(call: Call<'_>) -> BuiltinResult<Value> {
    if call.args.len() > 1 {
        return Err(invalid("estimateFrontier: too many input arguments"));
    }
    let count = match call.args.first() {
        None => 10.0,
        Some(v) => state::scalar(v, "NumPorts")?.unwrap_or(10.0),
    };
    if count < 1.0 || count.fract() != 0.0 {
        return Err(invalid("NumPorts must be a positive integer"));
    }
    let count = count as usize;
    let model = Model::build(&call.port, false)?;
    let s = solver(&call);
    let columns = if count == 1 {
        vec![s.min_risk(&model).await?]
    } else {
        let limits = s.limits(&model).await?;
        let lo = port_return(&call.port, &limits.min);
        let hi = port_return(&call.port, &limits.max);
        let targets: Vec<f64> = (0..count)
            .map(|k| lo + (hi - lo) * k as f64 / (count - 1) as f64)
            .collect();
        let mut columns = s.by_return(&model, &limits, &targets).await?;
        columns[0] = limits.min.clone();
        columns[count - 1] = limits.max.clone();
        columns
    };
    weights_outputs(&call.port, &columns)
}

/// `estimateFrontierLimits(obj, Choice)` with Choice `'Both'`, `'Min'` or `'Max'`.
pub(super) async fn estimate_frontier_limits(call: Call<'_>) -> BuiltinResult<Value> {
    if call.args.len() > 1 {
        return Err(invalid("estimateFrontierLimits: too many input arguments"));
    }
    let choice = match call.args.first() {
        None => "both".to_string(),
        Some(v) => state::text(v)?
            .unwrap_or_else(|| "both".into())
            .to_ascii_lowercase(),
    };
    let model = Model::build(&call.port, false)?;
    let s = solver(&call);
    let columns = match choice.as_str() {
        "both" => {
            let limits = s.limits(&model).await?;
            vec![limits.min, limits.max]
        }
        "min" => vec![s.min_risk(&model).await?],
        "max" => vec![s.max_return(&model).await?],
        other => {
            return Err(invalid(format!(
                "Choice must be 'Both', 'Min' or 'Max', not '{other}'"
            )))
        }
    };
    weights_outputs(&call.port, &columns)
}

/// `estimateFrontierByReturn(obj, TargetReturn)`.
pub(super) async fn estimate_frontier_by_return(call: Call<'_>) -> BuiltinResult<Value> {
    if call.args.len() != 1 {
        return Err(invalid("estimateFrontierByReturn requires TargetReturn"));
    }
    let targets = state::vector(&call.args[0], "TargetReturn")?
        .ok_or_else(|| invalid("TargetReturn must not be empty"))?;
    let model = Model::build(&call.port, false)?;
    let s = solver(&call);
    let limits = s.limits(&model).await?;
    let columns = s.by_return(&model, &limits, &targets).await?;
    weights_outputs(&call.port, &columns)
}

/// `estimateFrontierByRisk(obj, TargetRisk, 'Method', m)`.
pub(super) async fn estimate_frontier_by_risk(call: Call<'_>) -> BuiltinResult<Value> {
    if call.args.is_empty() {
        return Err(invalid("estimateFrontierByRisk requires TargetRisk"));
    }
    let targets = state::vector(&call.args[0], "TargetRisk")?
        .ok_or_else(|| invalid("TargetRisk must not be empty"))?;
    let mut iterative = false;
    for pair in call.args[1..].chunks(2) {
        let name = state::text(&pair[0])?.unwrap_or_default();
        if !name.eq_ignore_ascii_case("Method") || pair.len() < 2 {
            return Err(invalid(format!("unknown name-value argument '{name}'")));
        }
        iterative = match state::text(&pair[1])?
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "direct" => false,
            "iterative" => true,
            other => {
                return Err(invalid(format!(
                    "Method must be 'direct' or 'iterative', not '{other}'"
                )))
            }
        };
    }
    let model = Model::build(&call.port, false)?;
    let s = solver(&call);
    let limits = s.limits(&model).await?;
    let lo = port_risk(&call.port, &limits.min);
    let hi = port_risk(&call.port, &limits.max);
    let mut columns = Vec::with_capacity(targets.len());
    for &t in &targets {
        let tol = 1e-10 * hi.abs().max(1.0);
        columns.push(if t <= lo + tol {
            limits.min.clone()
        } else if t >= hi - tol {
            limits.max.clone()
        } else if iterative || !model.binaries.is_empty() {
            risk_by_bisection(&s, &model, &limits, t).await?
        } else {
            s.solve(&model, Goal::MaxReturnAtRisk(t)).await?
        });
    }
    weights_outputs(&call.port, &columns)
}

/// The frontier portfolio whose risk is `target`: a one-dimensional search
/// over return between the frontier limits.
async fn risk_by_bisection(
    s: &Solver<'_>,
    model: &Model,
    limits: &Limits,
    target: f64,
) -> BuiltinResult<Vec<f64>> {
    let mut lo = port_return(s.port, &limits.min);
    let mut hi = port_return(s.port, &limits.max);
    let mut best = limits.min.clone();
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let x = s.solve(model, Goal::MinRiskAtReturn(mid)).await?;
        if port_risk(s.port, &x) > target {
            hi = mid;
        } else {
            lo = mid;
            best = x;
        }
        if hi - lo <= 1e-10 * hi.abs().max(1.0) {
            break;
        }
    }
    Ok(best)
}

/// `estimateMaxSharpeRatio(obj, 'Method', m, 'TolX', tol)`.
pub(super) async fn estimate_max_sharpe_ratio(call: Call<'_>) -> BuiltinResult<Value> {
    let mut direct = true;
    let mut tol_x = 1e-6;
    if !call.args.len().is_multiple_of(2) {
        return Err(invalid(
            "estimateMaxSharpeRatio: name-value arguments must come in pairs",
        ));
    }
    for pair in call.args.chunks(2) {
        let name = state::text(&pair[0])?
            .unwrap_or_default()
            .to_ascii_lowercase();
        match name.as_str() {
            "method" => {
                direct = match state::text(&pair[1])?
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "direct" => true,
                    "iterative" => false,
                    other => {
                        return Err(invalid(format!(
                            "Method must be 'direct' or 'iterative', not '{other}'"
                        )))
                    }
                }
            }
            "tolx" => {
                tol_x = state::scalar(&pair[1], "TolX")?.unwrap_or(1e-6);
                if tol_x <= 0.0 {
                    return Err(invalid("TolX must be a positive scalar"));
                }
            }
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        }
    }
    Model::require_mean(&call.port)?;
    let model = Model::build(&call.port, false)?;
    let s = solver(&call);
    let rf = call.port.risk_free_rate.unwrap_or(0.0);
    let x_max = s.max_return(&model).await?;
    if port_return(&call.port, &x_max) <= rf {
        return weights_outputs(&call.port, &[x_max]);
    }
    if direct && model.binaries.is_empty() {
        if let Some(x) = sharpe_direct(&s, &model).await? {
            return weights_outputs(&call.port, &[x]);
        }
    }
    let limits = Limits {
        min: s.min_risk(&model).await?,
        max: x_max,
    };
    let x = sharpe_iterative(&s, &model, &limits, rf, tol_x).await?;
    weights_outputs(&call.port, &[x])
}

/// Maximize `(return - rf) / risk` with the substitution `w = k x`:
/// minimize `w' C w` subject to the homogenized constraints and an excess
/// return of 1, then `x = w / k`.
async fn sharpe_direct(s: &Solver<'_>, model: &Model) -> BuiltinResult<Option<Vec<f64>>> {
    let nv = model.nv + 1;
    let k = model.nv;
    let widen = |row: &[f64], rhs: f64| {
        let mut r = row.to_vec();
        r.push(-rhs);
        (r, 0.0)
    };
    let mut ineq: Vec<(Vec<f64>, f64)> = model.ineq.iter().map(|(r, b)| widen(r, *b)).collect();
    let mut eq: Vec<(Vec<f64>, f64)> = model.eq.iter().map(|(r, b)| widen(r, *b)).collect();
    for j in 0..model.nv {
        if model.lb[j].is_finite() {
            let mut r = vec![0.0; nv];
            r[j] = -1.0;
            r[k] = model.lb[j];
            ineq.push((r, 0.0));
        }
        if model.ub[j].is_finite() {
            let mut r = vec![0.0; nv];
            r[j] = 1.0;
            r[k] = -model.ub[j];
            ineq.push((r, 0.0));
        }
    }
    // Excess return ret.z (ret0 is the risk-free rate) equals 1.
    let mut normal = model.ret.clone();
    normal.push(0.0);
    eq.push((normal, 1.0));
    let mut lb = vec![f64::NEG_INFINITY; nv];
    let ub = vec![f64::INFINITY; nv];
    lb[k] = 0.0;
    let cones = model
        .cones
        .iter()
        .map(|cone| {
            let mut a = Mat::zeros(cone.a.rows, nv);
            for r in 0..cone.a.rows {
                for c in 0..model.nv {
                    a.set(r, c, cone.a.at(r, c));
                }
                a.set(r, k, -cone.b[r]);
            }
            let mut d = cone.d.clone();
            d.push(-cone.gamma);
            super::solver::Cone {
                a,
                b: vec![0.0; cone.a.rows],
                d,
                gamma: 0.0,
            }
        })
        .collect();
    let homogeneous = Model {
        n: model.n,
        nv,
        ineq,
        eq,
        lb: lb.clone(),
        ub: ub.clone(),
        binaries: Vec::new(),
        holding: Vec::new(),
        ret: vec![0.0; nv],
        ret0: 0.0,
        covar: model.covar.clone(),
        factor: model.factor.clone(),
        cones,
    };
    let outcome = match s.relaxation(&homogeneous, Goal::MinRisk, &lb, &ub).await {
        Ok(outcome) => outcome,
        Err(_) => return Ok(None),
    };
    let Outcome::Solved(w, _) = outcome else {
        return Ok(None);
    };
    let kappa = w[k];
    if kappa <= 1e-10 {
        return Ok(None);
    }
    Ok(Some(w[..model.n].iter().map(|v| v / kappa).collect()))
}

/// Golden-section search over target return for the largest Sharpe ratio.
async fn sharpe_iterative(
    s: &Solver<'_>,
    model: &Model,
    limits: &Limits,
    rf: f64,
    tol_x: f64,
) -> BuiltinResult<Vec<f64>> {
    let sharpe = |x: &[f64]| {
        let risk = port_risk(s.port, x);
        let excess = port_return(s.port, x) - rf;
        if risk <= 0.0 {
            if excess > 0.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        } else {
            excess / risk
        }
    };
    let mut a = port_return(s.port, &limits.min);
    let mut b = port_return(s.port, &limits.max);
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - ratio * (b - a);
    let mut d = a + ratio * (b - a);
    let at = |t: f64| async move {
        s.by_return(model, limits, &[t])
            .await
            .map(|mut v| v.remove(0))
    };
    let mut xc = at(c).await?;
    let mut xd = at(d).await?;
    let mut best = if sharpe(&limits.min) > sharpe(&limits.max) {
        limits.min.clone()
    } else {
        limits.max.clone()
    };
    while (b - a).abs() > tol_x {
        if sharpe(&xc) > sharpe(&xd) {
            b = d;
            d = c;
            xd = xc;
            c = b - ratio * (b - a);
            xc = at(c).await?;
        } else {
            a = c;
            c = d;
            xc = xd;
            d = a + ratio * (b - a);
            xd = at(d).await?;
        }
    }
    for x in [xc, xd] {
        if sharpe(&x) > sharpe(&best) {
            best = x;
        }
    }
    Ok(best)
}

/// `estimateCustomObjectivePortfolio(obj, fun, Name, Value)`.
pub(super) async fn estimate_custom_objective_portfolio(call: Call<'_>) -> BuiltinResult<Value> {
    let Some(fun) = call.args.first().cloned() else {
        return Err(invalid(
            "estimateCustomObjectivePortfolio requires a function handle",
        ));
    };
    if !matches!(fun, Value::FunctionHandle(_) | Value::Closure(_)) {
        return Err(invalid("fun must be a function handle"));
    }
    let n = call.port.n()?;
    let mut maximize = false;
    let mut target_return = None;
    let mut target_volatility = None;
    let mut initial = None;
    let rest = &call.args[1..];
    if !rest.len().is_multiple_of(2) {
        return Err(invalid("name-value arguments must come in pairs"));
    }
    for pair in rest.chunks(2) {
        let name = state::text(&pair[0])?
            .unwrap_or_default()
            .to_ascii_lowercase();
        match name.as_str() {
            "objectivesense" => {
                maximize = match state::text(&pair[1])?
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "minimize" => false,
                    "maximize" => true,
                    other => {
                        return Err(invalid(format!(
                            "ObjectiveSense must be \"minimize\" or \"maximize\", not \"{other}\""
                        )))
                    }
                }
            }
            "targetreturn" => target_return = state::scalar(&pair[1], "TargetReturn")?,
            "targetvolatility" => {
                target_volatility = state::scalar(&pair[1], "TargetVolatility")?;
                if target_volatility.is_some_and(|v| v < 0.0) {
                    return Err(invalid("TargetVolatility must be nonnegative"));
                }
            }
            // The bound only steers mixed-integer cuts; the relaxations
            // here need no objective bound.
            "objectivebound" => {
                state::scalar(&pair[1], "ObjectiveBound")?;
            }
            "initialpoint" => {
                let x = state::vector(&pair[1], "InitialPoint")?;
                if x.as_ref().is_some_and(|x| x.len() != n) {
                    return Err(invalid(format!("InitialPoint must have {n} elements")));
                }
                initial = x;
            }
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        }
    }
    if target_return.is_some() {
        Model::require_mean(&call.port)?;
    }
    let mut model = Model::build(&call.port, false)?;
    if let Some(t) = target_return {
        model
            .ineq
            .push((model.ret.iter().map(|v| -v).collect(), model.ret0 - t));
    }
    let covar = call.port.asset_covar.clone();
    if (target_volatility.is_some() || call.port.tracking_error.is_some()) && covar.is_none() {
        return Err(invalid("AssetCovar is not set"));
    }
    let x0 = call.port.init(n);
    let start = initial.unwrap_or_else(|| vec![1.0 / n as f64; n]);
    let mut z0 = vec![0.0; model.nv];
    z0[..n].copy_from_slice(&start);
    if model.nv >= 3 * n {
        for i in 0..n {
            z0[n + i] = (start[i] - x0[i]).max(0.0);
            z0[2 * n + i] = (x0[i] - start[i]).max(0.0);
        }
    }
    let objective = if model.nv == n && !maximize {
        fun
    } else {
        crate::call::closures::closure_value(
            "__runmat_portfolio_objective".into(),
            vec![
                fun,
                Value::Num(n as f64),
                Value::Num(if maximize { -1.0 } else { 1.0 }),
            ],
        )
    };
    let nonlcon = match (&covar, call.port.tracking_error, target_volatility) {
        (Some(c), te, vol) if te.is_some() || vol.is_some() => {
            crate::call::closures::closure_value(
                "__runmat_portfolio_nonlcon".into(),
                vec![
                    c.value()?,
                    column(
                        &call
                            .port
                            .tracking_port
                            .clone()
                            .unwrap_or_else(|| vec![0.0; n]),
                    )?,
                    Value::Num(te.map_or(-1.0, |t| t * t)),
                    Value::Num(vol.map_or(-1.0, |v| v * v)),
                ],
            )
        }
        _ => empty(),
    };
    let options =
        if call.port.solver_type == "fmincon" && !state::is_empty(&call.port.solver_options) {
            call.port.solver_options.clone()
        } else {
            super::call(
                call.runtime,
                "optimoptions",
                &[
                    state::char_value("fmincon"),
                    state::char_value("Algorithm"),
                    state::char_value("sqp"),
                    state::char_value("Display"),
                    state::char_value("off"),
                ],
            )
            .await?
        };
    let problem = CustomProblem {
        objective,
        nonlcon,
        options,
        start: z0,
    };
    if !model.binaries.is_empty() {
        // Mixed-integer problems: branch and bound over fmincon relaxations;
        // the page returns an integer exitflag here.
        let outcome = solver(&call)
            .branch_and_bound(&model, &Relax::Custom(&problem))
            .await?;
        let Outcome::Solved(mut z, _) = outcome else {
            return Err(crate::build_runtime_error(
                "Portfolio: the portfolio set is empty (the constraints are infeasible)",
            )
            .with_identifier("RunMat:Portfolio:InfeasibleSet")
            .build());
        };
        model.zero_unheld(&mut z);
        let mut values = weights_values(&call.port, &[clean(&z[..n])])?;
        values.push(Value::Num(1.0));
        return Ok(outputs(values));
    }
    let (z, flag) = problem
        .solve(call.runtime, &model, &model.lb, &model.ub)
        .await?;
    let mut values = weights_values(&call.port, &[clean(&z[..n])])?;
    values.push(exitflag_member(flag, call.runtime)?);
    Ok(outputs(values))
}

fn clean(x: &[f64]) -> Vec<f64> {
    x.iter()
        .map(|v| if v.abs() < 1e-12 { 0.0 } else { *v })
        .collect()
}

/// The continuous exitflag: fmincon's integer flag as the documented
/// `OptimizationExitflag` member.
fn exitflag_member(flag: f64, runtime: &RuntimeContext) -> BuiltinResult<Value> {
    use runmat_builtins::OptimizationExitflag as Flag;
    let member = match flag as i64 {
        1 => Flag::OptimalSolution,
        2 => Flag::StepSizeBelowTolerance,
        3 => Flag::FunctionChangeBelowTolerance,
        4 | 5 => Flag::DirectionTooSmall,
        0 => Flag::SolverLimitExceeded,
        -1 => Flag::OutputFcnStop,
        -2 => Flag::NoFeasiblePointFound,
        -3 => Flag::ObjectiveLimitReached,
        _ => return Ok(Value::Num(flag)),
    };
    crate::builtins::math::optim::optimmodel::exitflag::publish_member(member, runtime)
}

/// A custom objective over the portfolio set, solved with fmincon.
pub(super) struct CustomProblem {
    objective: Value,
    nonlcon: Value,
    options: Value,
    start: Vec<f64>,
}

impl CustomProblem {
    /// fmincon over the bounds `lb`, `ub`: the solution and fmincon's flag.
    async fn solve(
        &self,
        runtime: &RuntimeContext,
        model: &Model,
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<(Vec<f64>, f64)> {
        let start: Vec<f64> = self
            .start
            .iter()
            .zip(lb.iter().zip(ub))
            .map(|(x, (l, u))| x.max(*l).min(*u))
            .collect();
        let mut args = vec![self.objective.clone(), column(&start)?];
        args.extend(linear_args(model, lb, ub)?);
        args.push(self.nonlcon.clone());
        args.push(self.options.clone());
        let out = call_n(runtime, "fmincon", &args, 3).await?;
        let z = state::vector(&out[0], "solution")?.unwrap_or_default();
        let flag = state::scalar(&out[2], "exitflag")?.unwrap_or(1.0);
        Ok((z, flag))
    }

    /// One branch-and-bound node; the objective value orders the nodes.
    pub(super) async fn relaxation(
        &self,
        runtime: &RuntimeContext,
        model: &Model,
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Outcome> {
        let (z, flag) = self.solve(runtime, model, lb, ub).await?;
        if flag == -2.0 || z.len() != model.nv {
            return Ok(Outcome::Infeasible);
        }
        let fval = call_n(runtime, "feval", &[self.objective.clone(), column(&z)?], 1).await?;
        let value = state::scalar(&fval[0], "objective")?.unwrap_or(f64::INFINITY);
        Ok(Outcome::Solved(z, value))
    }
}

fn linear_args(model: &Model, lb: &[f64], ub: &[f64]) -> BuiltinResult<Vec<Value>> {
    let stack = |rows: &[(Vec<f64>, f64)]| -> BuiltinResult<(Value, Value)> {
        if rows.is_empty() {
            return Ok((empty(), empty()));
        }
        let mut m = Mat::zeros(rows.len(), model.nv);
        for (r, (coeffs, _)) in rows.iter().enumerate() {
            for (c, v) in coeffs.iter().enumerate() {
                m.set(r, c, *v);
            }
        }
        let rhs: Vec<f64> = rows.iter().map(|(_, b)| *b).collect();
        Ok((m.value()?, column(&rhs)?))
    };
    let (a, b) = stack(&model.ineq)?;
    let (aeq, beq) = stack(&model.eq)?;
    let finite = |v: &[f64]| -> BuiltinResult<Value> {
        if v.iter().all(|x| x.is_infinite()) {
            Ok(empty())
        } else {
            column(v)
        }
    };
    Ok(vec![a, b, aeq, beq, finite(lb)?, finite(ub)?])
}

/// `fun(z(1:n)) * sense` for fmincon over the extended variables.
pub(super) async fn custom_objective_callback(
    runtime: &RuntimeContext,
    args: Vec<Value>,
) -> BuiltinResult<Value> {
    let [fun, n, sense, z]: [Value; 4] = args
        .try_into()
        .map_err(|_| invalid("objective callback expects (fun, n, sense, z)"))?;
    let n = state::scalar(&n, "n")?.unwrap_or(0.0) as usize;
    let sense = state::scalar(&sense, "sense")?.unwrap_or(1.0);
    let z = state::vector(&z, "z")?.unwrap_or_default();
    let x = column(&z[..n.min(z.len())])?;
    let value =
        crate::builtins::math::optim::common::call_function_in_context(Some(runtime), &fun, [x], 1)
            .await?
            .value()
            .clone();
    let f = state::scalar(&value, "objective value")?
        .ok_or_else(|| invalid("the objective must return a real scalar"))?;
    Ok(Value::Num(sense * f))
}

/// `[c, ceq]` for the tracking-error and volatility limits.
pub(super) fn custom_constraint_callback(args: Vec<Value>) -> BuiltinResult<Value> {
    let [covar, center, te2, vol2, z]: [Value; 5] = args
        .try_into()
        .map_err(|_| invalid("constraint callback expects (C, xT, te2, vol2, z)"))?;
    let c = state::matrix(&covar, "AssetCovar")?.ok_or_else(|| invalid("AssetCovar is empty"))?;
    let center = state::vector(&center, "TrackingPort")?.unwrap_or_default();
    let z = state::vector(&z, "z")?.unwrap_or_default();
    let n = c.rows;
    let quad = |d: &dyn Fn(usize) -> f64| {
        let mut v = 0.0;
        for i in 0..n {
            for j in 0..n {
                v += d(i) * c.at(i, j) * d(j);
            }
        }
        v
    };
    let mut ineq = Vec::new();
    if let Some(te2) = state::scalar(&te2, "te2")?.filter(|v| *v >= 0.0) {
        ineq.push(quad(&|i| z[i] - center[i]) - te2);
    }
    if let Some(vol2) = state::scalar(&vol2, "vol2")?.filter(|v| *v >= 0.0) {
        ineq.push(quad(&|i| z[i]) - vol2);
    }
    Ok(Value::output_list(vec![column(&ineq)?, empty()]))
}
