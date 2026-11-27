//! The Portfolio optimization model and its solution on the shared solvers.
//!
//! Variables are the asset weights `x`, then (when turnover limits or costs
//! apply) the purchases `b` and sales `s` with `x = InitPort + b - s`, then
//! the binary holding indicators for conditional bounds and asset-count
//! limits, then the indicators and products of the conditional budget.
//! Continuous problems go to `quadprog` (minimum risk), `linprog` (maximum
//! return) or `coneprog` (any problem with a tracking-error or risk cone).
//! Problems with binary variables run a branch and bound whose relaxations
//! use the same solvers.

use nalgebra::{DMatrix, SymmetricEigen};
use runmat_value::{CellArray, Value};

use super::lcprog;
use super::state::{char_value, column, struct_value, Mat, Port};
use super::{call_n, invalid, warn};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

/// Documented defaults of `setSolverMINLP` for a Portfolio object.
pub(super) fn default_minlp_options() -> Value {
    struct_value(vec![
        ("MaxIterations", Value::Num(1000.0)),
        ("AbsoluteGapTolerance", Value::Num(1e-7)),
        ("RelativeGapTolerance", Value::Num(1e-5)),
        ("NonlinearScalingFactor", Value::Num(1000.0)),
        ("ObjectiveScalingFactor", Value::Num(1000.0)),
        ("Display", char_value("off")),
        ("CutGeneration", char_value("basic")),
        ("CutSelectionHeuristic", char_value("quantile")),
        ("QuantileThreshold", Value::Num(0.6)),
        ("MaxIterationsInactiveCut", Value::Num(15.0)),
        ("ActiveCutTolerance", Value::Num(1e-7)),
        ("ExtendedFormulation", Value::Bool(false)),
        ("NumInnerCuts", Value::Num(10.0)),
        ("NumInitialOuterCuts", Value::Num(10.0)),
        ("NumIterationsEarlyIntegerConvergence", Value::Num(30.0)),
        ("TrustRegionStartIteration", Value::Num(2.0)),
        ("ShrinkRatio", Value::Num(0.75)),
        ("InitialDelta", Value::Num(0.5)),
        ("DeltaLimit", Value::Num(1e6)),
        ("DeltaLowerBound", Value::Num(0.01)),
    ])
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Goal {
    MinRisk,
    MaxReturn,
    /// Minimum risk with net return at least the target.
    MinRiskAtReturn(f64),
    /// Maximum net return with risk at most the target.
    MaxReturnAtRisk(f64),
}

/// `||a z - b|| <= d'z - gamma`.
#[derive(Clone, Debug)]
pub(super) struct Cone {
    pub a: Mat,
    pub b: Vec<f64>,
    pub d: Vec<f64>,
    pub gamma: f64,
}

#[derive(Clone, Debug)]
pub(super) struct Model {
    pub n: usize,
    pub nv: usize,
    pub ineq: Vec<(Vec<f64>, f64)>,
    pub eq: Vec<(Vec<f64>, f64)>,
    pub lb: Vec<f64>,
    pub ub: Vec<f64>,
    pub binaries: Vec<usize>,
    /// (weight, holding indicator) pairs: indicator 0 forces the weight to 0.
    pub holding: Vec<(usize, usize)>,
    /// Net return coefficients and constant: `ret . z + ret0`.
    pub ret: Vec<f64>,
    pub ret0: f64,
    pub covar: Option<Mat>,
    /// `L` with `AssetCovar = L L'`.
    pub factor: Option<Mat>,
    pub cones: Vec<Cone>,
}

pub(super) fn covariance_factor(covar: &Mat) -> Mat {
    let n = covar.rows;
    let m = DMatrix::from_column_slice(n, n, &covar.data);
    let eig = SymmetricEigen::new((&m + m.transpose()) * 0.5);
    let mut out = Mat::zeros(n, n);
    for k in 0..n {
        let scale = eig.eigenvalues[k].max(0.0).sqrt();
        for i in 0..n {
            out.set(i, k, eig.eigenvectors[(i, k)] * scale);
        }
    }
    out
}

/// Move solver round-off (at most 1e-6) in a fixed budget onto the held
/// asset with the most room inside its bounds, so `sum(x)` equals the
/// budget to machine precision.
fn polish_budget(port: &Port, x: &mut [f64]) {
    let (Some(lo), Some(hi)) = (port.lower_budget, port.upper_budget) else {
        return;
    };
    if lo != hi {
        return;
    }
    let residual = lo - x.iter().sum::<f64>();
    if residual == 0.0 || residual.abs() > 1e-6 {
        return;
    }
    let n = x.len();
    let lower = port
        .lower_bound
        .clone()
        .unwrap_or_else(|| vec![f64::NEG_INFINITY; n]);
    let upper = port
        .upper_bound
        .clone()
        .unwrap_or_else(|| vec![f64::INFINITY; n]);
    let room = |i: usize| {
        if residual > 0.0 {
            upper[i] - x[i]
        } else {
            x[i] - lower[i]
        }
    };
    if let Some(i) = (0..n)
        .filter(|&i| x[i] != 0.0)
        .max_by(|&a, &b| room(a).total_cmp(&room(b)))
        .filter(|&i| room(i) >= residual.abs())
    {
        x[i] += residual;
    }
}

/// Whether the asset bounds alone rule out the budget: the bounds' sum
/// lies above the upper budget or below the lower budget.
pub(super) fn budget_excludes_bounds(port: &Port, n: usize) -> bool {
    let lower = port
        .lower_bound
        .clone()
        .unwrap_or_else(|| vec![f64::NEG_INFINITY; n]);
    let upper = port
        .upper_bound
        .clone()
        .unwrap_or_else(|| vec![f64::INFINITY; n]);
    let tol = 1e-12;
    let low: f64 = lower.iter().sum();
    let high: f64 = upper.iter().sum();
    port.upper_budget.is_some_and(|u| low > u + tol)
        || port.lower_budget.is_some_and(|l| high < l - tol)
}

/// Bounds tightened by the budget: `x_i <= U - sum_{j!=i} lb_j` and
/// `x_i >= L - sum_{j!=i} ub_j` where those sums are finite.
fn implied_bounds(
    lower: &[f64],
    upper: &[f64],
    lower_budget: Option<f64>,
    upper_budget: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let lower_sum: f64 = lower.iter().sum();
    let upper_sum: f64 = upper.iter().sum();
    let mut lo = lower.to_vec();
    let mut hi = upper.to_vec();
    for i in 0..lower.len() {
        if let Some(u) = upper_budget.filter(|u| u.is_finite()) {
            let others = lower_sum - lower[i];
            if others.is_finite() {
                hi[i] = hi[i].min(u - others);
            }
        }
        if let Some(l) = lower_budget.filter(|l| l.is_finite()) {
            let others = upper_sum - upper[i];
            if others.is_finite() {
                lo[i] = lo[i].max(l - others);
            }
        }
    }
    (lo, hi)
}

pub(super) fn min_eigenvalue(covar: &Mat) -> f64 {
    let n = covar.rows;
    let m = DMatrix::from_column_slice(n, n, &covar.data);
    SymmetricEigen::new((&m + m.transpose()) * 0.5)
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

impl Model {
    /// The feasible set of `port`. `relaxed` drops the mixed-integer parts
    /// (estimateBounds ignores them).
    pub(super) fn build(port: &Port, relaxed: bool) -> BuiltinResult<Self> {
        let n = port.n()?;
        let x0 = port.init(n);
        let trade = port.turnover.is_some()
            || port.buy_turnover.is_some()
            || port.sell_turnover.is_some()
            || port.has_costs();
        let card = !relaxed
            && (port.has_bounds_conditional()
                || port.min_num_assets.is_some()
                || port.max_num_assets.is_some());
        let cond_budget = !relaxed && port.cond_upper_budget.is_some();
        let (xb, bb, sb) = (0, n, 2 * n);
        let db = if trade { 3 * n } else { n };
        let cb = db + if card { n } else { 0 };
        let yb = cb + if cond_budget { n } else { 0 };
        let nv = yb + if cond_budget { n } else { 0 };
        let mut model = Model {
            n,
            nv,
            ineq: Vec::new(),
            eq: Vec::new(),
            lb: vec![f64::NEG_INFINITY; nv],
            ub: vec![f64::INFINITY; nv],
            binaries: Vec::new(),
            holding: Vec::new(),
            ret: vec![0.0; nv],
            ret0: port.risk_free_rate.unwrap_or(0.0),
            covar: port.asset_covar.clone(),
            factor: port.asset_covar.as_ref().map(covariance_factor),
            cones: Vec::new(),
        };
        let unit = |i: usize| {
            let mut r = vec![0.0; nv];
            r[i] = 1.0;
            r
        };
        let row_x = |coeffs: &[f64]| {
            let mut r = vec![0.0; nv];
            r[xb..xb + n].copy_from_slice(coeffs);
            r
        };
        let rf = model.ret0;
        if let Some(mean) = &port.asset_mean {
            for i in 0..n {
                model.ret[xb + i] = mean[i] - rf;
            }
        }
        // Bounds.
        let lower = port
            .lower_bound
            .clone()
            .unwrap_or_else(|| vec![f64::NEG_INFINITY; n]);
        let upper = port
            .upper_bound
            .clone()
            .unwrap_or_else(|| vec![f64::INFINITY; n]);
        let conditional = port.bound_type.clone().unwrap_or_else(|| vec![false; n]);
        for i in 0..n {
            if card && conditional[i] {
                model.lb[xb + i] = lower[i].min(0.0);
                model.ub[xb + i] = upper[i].max(0.0);
            } else {
                model.lb[xb + i] = lower[i];
                model.ub[xb + i] = upper[i];
            }
        }
        // Budget.
        let ones = vec![1.0; n];
        if let Some(lb) = port.lower_budget {
            if port.upper_budget == Some(lb) {
                model.eq.push((row_x(&ones), lb));
            } else {
                model
                    .ineq
                    .push((row_x(&ones.iter().map(|v| -v).collect::<Vec<_>>()), -lb));
            }
        }
        if let Some(ub) = port.upper_budget {
            if port.lower_budget != Some(ub) {
                model.ineq.push((row_x(&ones), ub));
            }
        }
        // General linear constraints.
        if let (Some(a), Some(b)) = (&port.a_inequality, &port.b_inequality) {
            for r in 0..a.rows {
                model.ineq.push((row_x(&a.row(r)), b[r]));
            }
        }
        if let (Some(a), Some(b)) = (&port.a_equality, &port.b_equality) {
            for r in 0..a.rows {
                model.eq.push((row_x(&a.row(r)), b[r]));
            }
        }
        // Group bounds.
        if let Some(g) = &port.group_matrix {
            for r in 0..g.rows {
                let coeffs = g.row(r);
                if let Some(lo) = port
                    .lower_group
                    .as_ref()
                    .map(|v| v[r])
                    .filter(|v| v.is_finite())
                {
                    model
                        .ineq
                        .push((row_x(&coeffs.iter().map(|v| -v).collect::<Vec<_>>()), -lo));
                }
                if let Some(hi) = port
                    .upper_group
                    .as_ref()
                    .map(|v| v[r])
                    .filter(|v| v.is_finite())
                {
                    model.ineq.push((row_x(&coeffs), hi));
                }
            }
        }
        // Group ratios: (GroupB x) .* LowerRatio <= GroupA x <= (GroupB x) .* UpperRatio.
        if let (Some(ga), Some(gb)) = (&port.group_a, &port.group_b) {
            for r in 0..ga.rows {
                let a = ga.row(r);
                let b = gb.row(r);
                if let Some(lo) = port
                    .lower_ratio
                    .as_ref()
                    .map(|v| v[r])
                    .filter(|v| v.is_finite())
                {
                    let c: Vec<f64> = (0..n).map(|i| lo * b[i] - a[i]).collect();
                    model.ineq.push((row_x(&c), 0.0));
                }
                if let Some(hi) = port
                    .upper_ratio
                    .as_ref()
                    .map(|v| v[r])
                    .filter(|v| v.is_finite())
                {
                    let c: Vec<f64> = (0..n).map(|i| a[i] - hi * b[i]).collect();
                    model.ineq.push((row_x(&c), 0.0));
                }
            }
        }
        // Trades: x - b + s = x0, b, s >= 0.
        if trade {
            let buy = port.buy_cost.clone().unwrap_or_else(|| vec![0.0; n]);
            let sell = port.sell_cost.clone().unwrap_or_else(|| vec![0.0; n]);
            for i in 0..n {
                let mut r = vec![0.0; nv];
                r[xb + i] = 1.0;
                r[bb + i] = -1.0;
                r[sb + i] = 1.0;
                model.eq.push((r, x0[i]));
                model.lb[bb + i] = 0.0;
                model.lb[sb + i] = 0.0;
                model.ret[bb + i] = -buy[i];
                model.ret[sb + i] = -sell[i];
            }
            let mut buys = vec![0.0; nv];
            let mut sells = vec![0.0; nv];
            for i in 0..n {
                buys[bb + i] = 1.0;
                sells[sb + i] = 1.0;
            }
            if let Some(t) = port.turnover {
                let both: Vec<f64> = buys.iter().zip(&sells).map(|(a, b)| a + b).collect();
                model.ineq.push((both, 2.0 * t));
            }
            if let Some(t) = port.buy_turnover {
                model.ineq.push((buys.clone(), t));
            }
            if let Some(t) = port.sell_turnover {
                model.ineq.push((sells, t));
            }
        }
        // Holding indicators. An unbounded side of an asset takes the bound
        // the budget implies from the other assets' bounds (long-only
        // portfolios with a budget of 1 hold at most 1 in any asset).
        let (lower, upper) = if card {
            implied_bounds(&lower, &upper, port.lower_budget, port.upper_budget)
        } else {
            (lower, upper)
        };
        if card {
            for i in 0..n {
                let d = db + i;
                model.binaries.push(d);
                model.holding.push((xb + i, d));
                model.lb[d] = 0.0;
                model.ub[d] = 1.0;
                let (lo, hi) = (lower[i], upper[i]);
                if conditional[i] {
                    if lo < 0.0 {
                        return Err(invalid("conditional bounds cannot be negative"));
                    }
                    if !hi.is_finite() {
                        return Err(invalid(
                            "conditional bounds and asset-count limits require finite upper bounds",
                        ));
                    }
                    // x_i = 0 or lo <= x_i <= hi.
                    let mut r = unit(xb + i);
                    r[d] = -hi;
                    model.ineq.push((r, 0.0));
                    let mut r = unit(xb + i).iter().map(|v| -v).collect::<Vec<_>>();
                    r[d] = lo.max(0.0);
                    model.ineq.push((r, 0.0));
                } else if lo > 0.0 || hi < 0.0 {
                    // Zero is outside the bounds: the asset is always held.
                    model.lb[d] = 1.0;
                } else {
                    if !hi.is_finite() || !lo.is_finite() {
                        return Err(invalid(
                            "asset-count limits require finite bounds on every asset",
                        ));
                    }
                    let mut r = unit(xb + i);
                    r[d] = -hi;
                    model.ineq.push((r, 0.0));
                    let mut r = unit(xb + i).iter().map(|v| -v).collect::<Vec<_>>();
                    r[d] = lo;
                    model.ineq.push((r, 0.0));
                }
            }
            let mut count = vec![0.0; nv];
            for i in 0..n {
                count[db + i] = 1.0;
            }
            if let Some(max) = port.max_num_assets {
                model.ineq.push((count.clone(), max));
            }
            if let Some(min) = port.min_num_assets {
                model.ineq.push((count.iter().map(|v| -v).collect(), -min));
            }
        }
        // Conditional budget: the sum of weights at or above their threshold
        // is at most ConditionalUpperBudget.
        if cond_budget {
            let theta = port
                .cond_threshold
                .clone()
                .unwrap_or_else(|| vec![f64::INFINITY; n]);
            let beta = port.cond_upper_budget.unwrap_or(f64::INFINITY);
            let mut total = vec![0.0; nv];
            for i in 0..n {
                let (lo, hi) = (model.lb[xb + i], model.ub[xb + i]);
                let (d, y) = (cb + i, yb + i);
                model.lb[d] = 0.0;
                model.ub[d] = 1.0;
                model.lb[y] = f64::NEG_INFINITY;
                if !theta[i].is_finite() || hi < theta[i] {
                    // The asset can never reach its threshold.
                    model.ub[d] = 0.0;
                    model.lb[y] = 0.0;
                    model.ub[y] = 0.0;
                    continue;
                }
                if !lo.is_finite() || !hi.is_finite() {
                    return Err(invalid(
                        "the conditional budget requires finite lower and upper bounds; use setBounds",
                    ));
                }
                model.binaries.push(d);
                // x_i >= theta_i forces d_i = 1: x_i <= theta_i + (hi - theta_i) d_i.
                let mut r = unit(xb + i);
                r[d] = -(hi - theta[i]);
                model.ineq.push((r, theta[i] - 1e-9));
                // y_i = d_i x_i.
                let mut r = unit(y);
                r[d] = -hi;
                model.ineq.push((r, 0.0));
                let mut r = unit(y).iter().map(|v| -v).collect::<Vec<_>>();
                r[d] = lo;
                model.ineq.push((r, 0.0));
                let mut r = unit(y);
                r[xb + i] = -1.0;
                r[d] = -lo;
                model.ineq.push((r, -lo));
                let mut r = unit(y).iter().map(|v| -v).collect::<Vec<_>>();
                r[xb + i] = 1.0;
                r[d] = hi;
                model.ineq.push((r, hi));
                total[y] = 1.0;
            }
            model.ineq.push((total, beta));
        }
        // Tracking error: ||L'(x - xT)|| <= TrackingError.
        if let Some(te) = port.tracking_error {
            let factor = model
                .factor
                .clone()
                .ok_or_else(|| invalid("a tracking-error constraint requires AssetCovar"))?;
            let target = port.tracking_port.clone().unwrap_or_else(|| vec![0.0; n]);
            model.cones.push(model.risk_cone(&factor, &target, te));
        }
        Ok(model)
    }

    /// `||L'(x - center)|| <= limit` as a cone over all variables.
    fn risk_cone(&self, factor: &Mat, center: &[f64], limit: f64) -> Cone {
        let k = factor.cols;
        let mut a = Mat::zeros(k, self.nv);
        let mut b = vec![0.0; k];
        for j in 0..k {
            for i in 0..self.n {
                a.set(j, i, factor.at(i, j));
                b[j] += factor.at(i, j) * center[i];
            }
        }
        Cone {
            a,
            b,
            d: vec![0.0; self.nv],
            gamma: -limit,
        }
    }

    /// A weight whose holding indicator is 0 is exactly 0; drop the
    /// relaxation's round-off.
    pub(super) fn zero_unheld(&self, z: &mut [f64]) {
        for &(x, d) in &self.holding {
            if z[d] < 0.5 {
                z[x] = 0.0;
            }
        }
    }

    pub(super) fn net_return(&self, z: &[f64]) -> f64 {
        self.ret.iter().zip(z).map(|(a, b)| a * b).sum::<f64>() + self.ret0
    }

    pub(super) fn variance(&self, x: &[f64]) -> f64 {
        let Some(c) = &self.covar else {
            return f64::NAN;
        };
        let mut v = 0.0;
        for i in 0..self.n {
            for j in 0..self.n {
                v += x[i] * c.at(i, j) * x[j];
            }
        }
        v
    }

    fn require_covariance(&self) -> BuiltinResult<()> {
        if self.covar.is_none() {
            return Err(invalid(
                "AssetCovar is not set; use setAssetMoments or estimateAssetMoments",
            ));
        }
        Ok(())
    }

    pub(super) fn require_mean(port: &Port) -> BuiltinResult<()> {
        if port.asset_mean.is_none() {
            return Err(invalid(
                "AssetMean is not set; use setAssetMoments or estimateAssetMoments",
            ));
        }
        Ok(())
    }
}

/// The continuous problem solved at each node: a built-in goal or a custom
/// objective solved with fmincon.
pub(super) enum Relax<'a> {
    Goal(Goal),
    Custom(&'a super::frontier::CustomProblem),
}

pub(super) enum Outcome {
    Solved(Vec<f64>, f64),
    Infeasible,
}

pub(super) struct Solver<'a> {
    pub runtime: &'a RuntimeContext,
    pub port: &'a Port,
}

impl Solver<'_> {
    /// Weights of the optimal portfolio for `goal`.
    pub(super) async fn solve(&self, model: &Model, goal: Goal) -> BuiltinResult<Vec<f64>> {
        match goal {
            Goal::MinRisk | Goal::MinRiskAtReturn(_) | Goal::MaxReturnAtRisk(_) => {
                model.require_covariance()?
            }
            Goal::MaxReturn => {}
        }
        if matches!(
            goal,
            Goal::MaxReturn | Goal::MinRiskAtReturn(_) | Goal::MaxReturnAtRisk(_)
        ) {
            Model::require_mean(self.port)?;
        }
        let outcome = if budget_excludes_bounds(self.port, model.n) {
            Outcome::Infeasible
        } else if model.binaries.is_empty() {
            self.relaxation(model, goal, &model.lb, &model.ub).await?
        } else {
            self.branch_and_bound(model, &Relax::Goal(goal)).await?
        };
        match outcome {
            Outcome::Solved(mut z, _) => {
                model.zero_unheld(&mut z);
                let mut x = z[..model.n].to_vec();
                polish_budget(self.port, &mut x);
                Ok(x)
            }
            Outcome::Infeasible => Err(crate::build_runtime_error(
                "Portfolio: the portfolio set is empty (the constraints are infeasible)",
            )
            .with_identifier("RunMat:Portfolio:InfeasibleSet")
            .build()),
        }
    }

    pub(super) async fn branch_and_bound(
        &self,
        model: &Model,
        relax: &Relax<'_>,
    ) -> BuiltinResult<Outcome> {
        let options = &self.port.solver_options_minlp;
        let field = |name: &str, default: f64| match options {
            Value::Struct(s) => s
                .fields
                .get(name)
                .and_then(|v| match v {
                    Value::Num(n) => Some(*n),
                    _ => None,
                })
                .unwrap_or(default),
            _ => default,
        };
        let max_iterations = field("MaxIterations", 1000.0) as usize;
        let abs_gap = field("AbsoluteGapTolerance", 1e-7);
        let rel_gap = field("RelativeGapTolerance", 1e-5);
        let mut stack = vec![(model.lb.clone(), model.ub.clone())];
        let mut best: Option<(Vec<f64>, f64)> = None;
        let mut iterations = 0;
        while let Some((lb, ub)) = stack.pop() {
            iterations += 1;
            if iterations > max_iterations {
                if best.is_none() {
                    return Err(invalid(
                        "the mixed-integer solver reached MaxIterations without a feasible portfolio",
                    ));
                }
                warn(
                    "RunMat:Portfolio:MaxIterations",
                    "the mixed-integer solver reached MaxIterations; the portfolio may not be optimal",
                )?;
                break;
            }
            let node = match relax {
                Relax::Goal(goal) => self.relaxation(model, *goal, &lb, &ub).await,
                Relax::Custom(problem) => problem.relaxation(self.runtime, model, &lb, &ub).await,
            };
            // A node the solver cannot certify (for example an infeasible
            // fixing that linprog/quadprog report as unverified) is pruned;
            // unboundedness still stops the search.
            let node = match node {
                Ok(node) => node,
                Err(e) if e.identifier() == Some("RunMat:Portfolio:UnboundedSet") => return Err(e),
                Err(_) => continue,
            };
            let Outcome::Solved(z, objective) = node else {
                continue;
            };
            if let Some((_, incumbent)) = &best {
                let gap = abs_gap.max(rel_gap * incumbent.abs());
                if objective >= incumbent - gap {
                    continue;
                }
            }
            let branch = model
                .binaries
                .iter()
                .copied()
                .filter(|&j| lb[j] != ub[j])
                .map(|j| (j, (z[j] - z[j].round()).abs()))
                .filter(|(_, frac)| *frac > 1e-6)
                .max_by(|a, b| a.1.total_cmp(&b.1));
            match branch {
                None => {
                    let mut z = z;
                    for &j in &model.binaries {
                        z[j] = z[j].round();
                    }
                    best = Some((z, objective));
                }
                Some((j, _)) => {
                    let mut down = (lb.clone(), ub.clone());
                    down.1[j] = 0.0;
                    // An unheld asset's weight is fixed at exactly 0, so the
                    // solver leaves no round-off in it.
                    for &(x, _) in model.holding.iter().filter(|(_, d)| *d == j) {
                        down.0[x] = 0.0;
                        down.1[x] = 0.0;
                    }
                    let mut up = (lb, ub);
                    up.0[j] = 1.0;
                    if z[j] >= 0.5 {
                        stack.push(down);
                        stack.push(up);
                    } else {
                        stack.push(up);
                        stack.push(down);
                    }
                }
            }
        }
        Ok(best.map_or(Outcome::Infeasible, |(z, objective)| {
            Outcome::Solved(z, objective)
        }))
    }

    /// The continuous problem over the given variable bounds.
    pub(super) async fn relaxation(
        &self,
        model: &Model,
        goal: Goal,
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Outcome> {
        let mut ineq = model.ineq.clone();
        let mut cones = model.cones.clone();
        if let Goal::MinRiskAtReturn(target) = goal {
            ineq.push((model.ret.iter().map(|v| -v).collect(), model.ret0 - target));
        }
        if let Goal::MaxReturnAtRisk(target) = goal {
            let factor = model.factor.clone().expect("covariance checked");
            cones.push(model.risk_cone(&factor, &vec![0.0; model.n], target));
        }
        let minimize_risk = matches!(goal, Goal::MinRisk | Goal::MinRiskAtReturn(_));
        if cones.is_empty() {
            if minimize_risk {
                self.quadratic(model, &ineq, lb, ub).await
            } else {
                self.linear(model, &ineq, lb, ub).await
            }
        } else {
            self.conic(model, &ineq, cones, lb, ub, minimize_risk).await
        }
    }

    async fn options(&self, solver: &str) -> BuiltinResult<Value> {
        if solver == "quadprog" && self.port.solver_type == "quadprog" {
            if let Value::Struct(_) | Value::Object(_) = self.port.solver_options {
                return Ok(self.port.solver_options.clone());
            }
        }
        let mut args = vec![char_value(solver), char_value("Display"), char_value("off")];
        if solver == "quadprog" {
            // Tighter than quadprog's 1e-8 default so the budget equality
            // survives checkFeasibility's 1e-8 test after branch and bound.
            args.extend([char_value("ConstraintTolerance"), Value::Num(1e-10)]);
        }
        super::call(self.runtime, "optimoptions", &args).await
    }

    fn linear_args(
        &self,
        nv: usize,
        ineq: &[(Vec<f64>, f64)],
        eq: &[(Vec<f64>, f64)],
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Vec<Value>> {
        let stack = |rows: &[(Vec<f64>, f64)]| -> BuiltinResult<(Value, Value)> {
            if rows.is_empty() {
                return Ok((super::state::empty(), super::state::empty()));
            }
            let mut m = Mat::zeros(rows.len(), nv);
            for (r, (coeffs, _)) in rows.iter().enumerate() {
                for (c, v) in coeffs.iter().enumerate() {
                    m.set(r, c, *v);
                }
            }
            let rhs: Vec<f64> = rows.iter().map(|(_, b)| *b).collect();
            Ok((m.value()?, column(&rhs)?))
        };
        let (a, b) = stack(ineq)?;
        let (aeq, beq) = stack(eq)?;
        Ok(vec![a, b, aeq, beq, column(lb)?, column(ub)?])
    }

    async fn quadratic(
        &self,
        model: &Model,
        ineq: &[(Vec<f64>, f64)],
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Outcome> {
        let covar = model.covar.as_ref().expect("covariance checked");
        let mut h = Mat::zeros(model.nv, model.nv);
        for i in 0..model.n {
            for j in 0..model.n {
                h.set(i, j, covar.at(i, j) + covar.at(j, i));
            }
        }
        if self.port.solver_type == "lcprog" {
            return self.lcprog(model, &h, ineq, lb, ub);
        }
        let mut args = vec![h.value()?, column(&vec![0.0; model.nv])?];
        args.extend(self.linear_args(model.nv, ineq, &model.eq, lb, ub)?);
        args.push(super::state::empty());
        args.push(self.options("quadprog").await?);
        let out = call_n(self.runtime, "quadprog", &args, 3).await?;
        self.outcome(model, &out, "quadprog", |z| model.variance(z))
    }

    /// The minimum-risk problem on the `lcprog` solver (Lemke's method on
    /// the KKT complementarity problem), with the options `setSolver` stored.
    fn lcprog(
        &self,
        model: &Model,
        h: &Mat,
        ineq: &[(Vec<f64>, f64)],
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Outcome> {
        let options = &self.port.solver_options;
        let field = |name: &str| match options {
            Value::Struct(s) => s.fields.get(name).cloned(),
            _ => None,
        };
        let number = |name: &str, default: f64| match field(name) {
            Some(Value::Num(v)) => v,
            Some(Value::Int(i)) => i.to_f64(),
            _ => default,
        };
        let max_iter = number("MaxIter", 1.0 + (model.nv as f64).powi(3));
        if max_iter.is_nan() || max_iter < 1.0 {
            return Err(invalid("lcprog: MaxIter must be a positive integer"));
        }
        let tol_piv = number("TolPiv", 1e-9);
        if tol_piv.is_nan() || tol_piv < 0.0 {
            return Err(invalid("lcprog: TolPiv must be a nonnegative number"));
        }
        let tie_text = match field("TieBreak") {
            Some(v) => super::state::text(&v)?.unwrap_or_else(|| "first".into()),
            None => "first".into(),
        };
        let tie_break = lcprog::TieBreak::parse(&tie_text).ok_or_else(|| {
            invalid(format!(
                "lcprog: TieBreak must be 'first', 'last' or 'random', not '{tie_text}'"
            ))
        })?;
        let mut hessian = vec![0.0; model.nv * model.nv];
        for i in 0..model.nv {
            for j in 0..model.nv {
                hessian[i * model.nv + j] = h.at(i, j);
            }
        }
        let c = vec![0.0; model.nv];
        let (x, status, _) = lcprog::solve_qp(
            &lcprog::Qp {
                h: &hessian,
                c: &c,
                ineq,
                eq: &model.eq,
                lb,
                ub,
            },
            &lcprog::LcpOptions {
                max_iter: max_iter.min(usize::MAX as f64) as usize,
                tie_break,
                tol_piv,
            },
        );
        let flag = match status {
            lcprog::LcpStatus::Solved => 1.0,
            lcprog::LcpStatus::IterationLimit => 0.0,
            // Ray termination on a positive semidefinite KKT system: the
            // bounded portfolio set is empty.
            lcprog::LcpStatus::Ray => -2.0,
        };
        let out = [
            column(&x)?,
            Value::Num(model.variance(&x)),
            Value::Num(flag),
        ];
        self.outcome(model, &out, "lcprog", |z| model.variance(z))
    }

    async fn linear(
        &self,
        model: &Model,
        ineq: &[(Vec<f64>, f64)],
        lb: &[f64],
        ub: &[f64],
    ) -> BuiltinResult<Outcome> {
        let f: Vec<f64> = model.ret.iter().map(|v| -v).collect();
        let mut args = vec![column(&f)?];
        args.extend(self.linear_args(model.nv, ineq, &model.eq, lb, ub)?);
        args.push(self.options("linprog").await?);
        let out = call_n(self.runtime, "linprog", &args, 3).await?;
        self.outcome(model, &out, "linprog", |z| -model.net_return(z))
    }

    async fn conic(
        &self,
        model: &Model,
        ineq: &[(Vec<f64>, f64)],
        mut cones: Vec<Cone>,
        lb: &[f64],
        ub: &[f64],
        minimize_risk: bool,
    ) -> BuiltinResult<Outcome> {
        // Minimizing risk adds t >= ||L'x|| and minimizes t.
        let nv = model.nv + usize::from(minimize_risk);
        let widen = |row: &[f64]| {
            let mut r = row.to_vec();
            r.resize(nv, 0.0);
            r
        };
        let mut f = vec![0.0; nv];
        let (mut lb, mut ub) = (lb.to_vec(), ub.to_vec());
        if minimize_risk {
            let factor = model.factor.clone().expect("covariance checked");
            let mut cone = model.risk_cone(&factor, &vec![0.0; model.n], 0.0);
            cone.d.push(1.0);
            let mut a = Mat::zeros(cone.a.rows, nv);
            for r in 0..cone.a.rows {
                for c in 0..model.nv {
                    a.set(r, c, cone.a.at(r, c));
                }
            }
            cone.a = a;
            cone.gamma = 0.0;
            for existing in cones.iter_mut() {
                let mut a = Mat::zeros(existing.a.rows, nv);
                for r in 0..existing.a.rows {
                    for c in 0..model.nv {
                        a.set(r, c, existing.a.at(r, c));
                    }
                }
                existing.a = a;
                existing.d.push(0.0);
            }
            cones.push(cone);
            f[nv - 1] = 1.0;
            lb.push(0.0);
            ub.push(f64::INFINITY);
        } else {
            for (i, v) in model.ret.iter().enumerate() {
                f[i] = -v;
            }
        }
        let mut soc = Vec::with_capacity(cones.len());
        for cone in &cones {
            soc.push(
                super::call(
                    self.runtime,
                    "secondordercone",
                    &[
                        cone.a.value()?,
                        column(&cone.b)?,
                        column(&cone.d)?,
                        Value::Num(cone.gamma),
                    ],
                )
                .await?,
            );
        }
        let count = soc.len();
        let soc = Value::Cell(CellArray::new(soc, 1, count).map_err(invalid)?);
        let ineq: Vec<(Vec<f64>, f64)> = ineq.iter().map(|(r, b)| (widen(r), *b)).collect();
        let eq: Vec<(Vec<f64>, f64)> = model.eq.iter().map(|(r, b)| (widen(r), *b)).collect();
        let mut args = vec![column(&f)?, soc];
        args.extend(self.linear_args(nv, &ineq, &eq, &lb, &ub)?);
        args.push(self.options("coneprog").await?);
        let out = call_n(self.runtime, "coneprog", &args, 3).await?;
        if minimize_risk {
            self.outcome(model, &out, "coneprog", |z| model.variance(z))
        } else {
            self.outcome(model, &out, "coneprog", |z| -model.net_return(z))
        }
    }

    fn outcome(
        &self,
        model: &Model,
        out: &[Value],
        solver: &str,
        objective: impl Fn(&[f64]) -> f64,
    ) -> BuiltinResult<Outcome> {
        let flag = match out.get(2) {
            Some(Value::Num(v)) => *v,
            Some(Value::Int(i)) => i.to_f64(),
            _ => 1.0,
        };
        if flag == -2.0 {
            return Ok(Outcome::Infeasible);
        }
        if flag == -3.0 {
            return Err(unbounded());
        }
        if flag <= 0.0 {
            return Err(invalid(format!(
                "{solver} did not converge on the portfolio problem (exitflag {flag})"
            )));
        }
        let mut z = super::state::vector(&out[0], "solution")?.unwrap_or_default();
        z.truncate(model.nv);
        // Remove solver round-off below the feasibility tolerance.
        for v in z.iter_mut().take(model.n) {
            if v.abs() < 1e-12 {
                *v = 0.0;
            }
        }
        let value = objective(&z);
        Ok(Outcome::Solved(z, value))
    }
}

pub(super) fn unbounded() -> RuntimeError {
    crate::build_runtime_error(
        "Portfolio: the portfolio set is unbounded; set bounds or a budget (for example with setDefaultConstraints)",
    )
    .with_identifier("RunMat:Portfolio:UnboundedSet")
    .build()
}
