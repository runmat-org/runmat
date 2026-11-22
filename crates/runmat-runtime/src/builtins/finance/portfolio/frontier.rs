//! Endpoints and fixed-return points of a continuous mean–variance Portfolio.
//!
//! The shared QP owner minimizes `w'Covar*w/2`, which preserves the exact
//! supplied covariance and has the same minimizers as variance. The shared
//! LP owner maximizes portfolio return, using exact trade coordinates for
//! supported proportional costs. Each solver certifies its supplied model.

use super::*;
use crate::builtins::math::optim::{
    common::conic::{linear as exact_linear, Model as ConicRows},
    linprog::supplied as lp,
    quadprog::supplied as qp,
};
use clarabel::algebra::CscMatrix;
use runmat_value::ExactHostNumericAllocationError;
#[path = "frontier/net.rs"]
mod net;
#[path = "frontier/risk.rs"]
mod risk;

const LIMITS: &str = "estimateFrontierLimits";
const BY_RETURN: &str = "estimateFrontierByReturn";
const BY_RISK: &str = "estimateFrontierByRisk";
const ESTIMATE: &str = "estimateFrontier";
// MATLAB names this defaultNumPorts. Hidden property override semantics
// have not been established for the staged Portfolio class.
const DEFAULT_POINTS: usize = 10;
type Products = [Option<RootedValue>; 3];

#[derive(Clone, Copy)]
enum Choice {
    Min,
    Max,
    Both,
}

impl Choice {
    fn parse(value: Option<&Value>, work: &Work<'_>) -> BuiltinResult<Self> {
        let Some(value) = value.filter(|value| !is_empty(value)) else {
            return Ok(Self::Both);
        };
        if !is_text(value) {
            return Err(invalid("Choice must be Min, Max, Both, or []"));
        }
        let value =
            crate::call::argument_text::convert_captured(value, work.runtime, &work.captured)?;
        let value = value.as_str();
        if value.eq_ignore_ascii_case("Min") {
            Ok(Self::Min)
        } else if value.eq_ignore_ascii_case("Max") {
            Ok(Self::Max)
        } else if value.eq_ignore_ascii_case("Both") {
            Ok(Self::Both)
        } else {
            Err(invalid("Choice must be Min, Max, Both, or []"))
        }
    }
}

pub(super) async fn estimate(
    runtime: &RuntimeContext,
    source: &Value,
    choice: Option<&Value>,
    products: usize,
) -> BuiltinResult<Products> {
    if !(1..=3).contains(&products) {
        return Err(invalid("frontier endpoints expect one to three results"));
    }
    let mut work = capture(runtime, LIMITS)?;
    let _roots = RootedValueLease::for_values_iterator_in_context(
        std::iter::once(source).chain(choice),
        runtime,
    )?;
    work.check()?;
    let choice = Choice::parse(choice, &work)?;
    let mut model = Model::admit(source, !matches!(choice, Choice::Min), &mut work).await?;
    let (weights, columns) = match choice {
        Choice::Min => (model.minimum(None, &mut work).await?, 1),
        Choice::Max => {
            // A Portfolio still requires valid covariance even though the
            // maximum-return LP itself has no quadratic term.
            verify_covariance(model.feasible.count, model.covariance, LIMITS, &mut work).await?;
            (model.maximum(&mut work).await?, 1)
        }
        Choice::Both => {
            let mut min = model.minimum(None, &mut work).await?;
            let max = model.maximum(&mut work).await?;
            min.try_reserve_exact(max.len())
                .map_err(|_| reserve(runtime))?;
            append_weights(&mut min, &max, &mut work).await?;
            (min, 2)
        }
    };
    publish(weights, columns, &model, products, &mut work).await
}

/// Use the existing endpoint certificates to bracket the scalar QPs, then
/// preserve the caller's target order in the column-major products.
pub(super) async fn estimate_by_return(
    runtime: &RuntimeContext,
    source: &Value,
    targets: &Value,
    products: usize,
) -> BuiltinResult<Products> {
    if !(1..=3).contains(&products) {
        return Err(invalid(
            "estimateFrontierByReturn expects one to three results",
        ));
    }
    let mut work = capture(runtime, BY_RETURN)?;
    let _roots =
        RootedValueLease::for_values_iterator_in_context([source, targets].into_iter(), runtime)?;
    work.check()?;
    let targets = optional_real(Some(targets), Property::AssetMean)?
        .ok_or_else(|| invalid("TargetReturn must be a nonempty real double vector"))?;
    targets
        .asset_extent(Property::AssetMean)
        .map_err(|_| invalid("TargetReturn must be a real double vector"))?;
    targets.validate(Property::AssetMean, &mut work).await?;

    let mut model = Model::admit(source, true, &mut work).await?;
    let targets = Targets::Explicit(targets.parts().0);
    let (weights, clamped) = model.sample(targets, &mut work).await?;
    let result = publish(weights, targets.count(), &model, products, &mut work).await?;
    if clamped {
        work.check()?;
        let _scope = runtime.enter();
        crate::warnings::emit(crate::warnings::WarningRequest {
            builtin: BY_RETURN,
            identifier: "RunMat:Portfolio:TargetReturnOutOfRange",
            message: "target returns outside the efficient range used the nearest endpoint",
            show_identifier: true,
        })?;
    }
    work.check()?;
    Ok(result)
}

pub(super) async fn estimate_frontier(
    runtime: &RuntimeContext,
    source: &Value,
    count: Option<&Value>,
    products: usize,
) -> BuiltinResult<Products> {
    if !(1..=3).contains(&products) {
        return Err(invalid("estimateFrontier expects one to three results"));
    }
    let mut work = capture(runtime, ESTIMATE)?;
    let _roots = RootedValueLease::for_values_iterator_in_context(
        std::iter::once(source).chain(count),
        runtime,
    )?;
    work.check()?;
    let columns = match count {
        None => DEFAULT_POINTS,
        Some(value) => asset_count(value)
            .ok()
            .flatten()
            .ok_or_else(|| invalid("NumPorts must be a representable positive double integer"))?,
    };
    let mut model = Model::admit(source, columns > 1, &mut work).await?;
    let (weights, _) = model.sample(Targets::Grid(columns), &mut work).await?;
    publish(weights, columns, &model, products, &mut work).await
}

/// Stage the explicitly requested iterative form. The documented default
/// direct method is a distinct optimization with a quadratic risk cap.
pub(super) async fn estimate_by_risk(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<Products> {
    if !(1..=3).contains(&products) {
        return Err(invalid(
            "estimateFrontierByRisk expects one to three results",
        ));
    }
    let mut work = capture(runtime, BY_RISK)?;
    let _roots = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((source, rest)) = args.split_first() else {
        return Err(invalid(
            "estimateFrontierByRisk requires a Portfolio and TargetRisk",
        ));
    };
    let Some((targets, options)) = rest.split_first() else {
        return Err(invalid("estimateFrontierByRisk requires TargetRisk"));
    };
    let method = risk::Method::parse(options, &work)?;
    let targets = optional_real(Some(targets), Property::AssetMean)?
        .ok_or_else(|| invalid("TargetRisk must be a nonempty real double vector"))?;
    targets
        .asset_extent(Property::AssetMean)
        .map_err(|_| invalid("TargetRisk must be a real double vector"))?;
    targets.validate(Property::AssetMean, &mut work).await?;
    let (targets, _) = targets.parts();
    let mut model = Model::admit(source, true, &mut work).await?;
    let (weights, clamped) = match method {
        risk::Method::Direct => {
            risk::sample_direct(&mut model, targets, products, &mut work).await?
        }
        risk::Method::Iterative => (risk::sample(&mut model, targets, &mut work).await?, false),
    };
    let result = publish(weights, targets.len(), &model, products, &mut work).await?;
    if clamped {
        work.check()?;
        let _scope = runtime.enter();
        crate::warnings::emit(crate::warnings::WarningRequest {
            builtin: BY_RISK,
            identifier: "RunMat:Portfolio:TargetRiskOutOfRange",
            message: "target risks outside the efficient range used the nearest endpoint",
            show_identifier: true,
        })?;
    }
    work.check()?;
    Ok(result)
}

#[derive(Clone, Copy)]
enum Targets<'a> {
    Explicit(&'a [f64]),
    Grid(usize),
}

impl Targets<'_> {
    fn count(self) -> usize {
        match self {
            Self::Explicit(values) => values.len(),
            Self::Grid(count) => count,
        }
    }

    fn at(self, index: usize, min: f64, max: f64) -> f64 {
        match self {
            Self::Explicit(values) => values[index],
            Self::Grid(count) => {
                if index == 0 || min == max {
                    return min;
                }
                if index == count - 1 {
                    return max;
                }
                let fraction = index as f64 / (count - 1) as f64;
                // Opposite-sign endpoints can have an overflowing difference.
                // A convex combination stays in range and needs no target array.
                if min.is_sign_negative() != max.is_sign_negative() {
                    ((1. - fraction) * min + fraction * max).clamp(min, max)
                } else {
                    fraction.mul_add(max - min, min).clamp(min, max)
                }
            }
        }
    }
}

fn capture<'a>(runtime: &'a RuntimeContext, name: &'static str) -> BuiltinResult<Work<'a>> {
    let mut work = Work::capture_for(runtime, name)?;
    // Neither selected solver has a finite workspace certificate.
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        name,
        "the selected frontier solvers require an unbounded workspace",
    )?;
    work.cooperation.pin_allocation_epoch()?;
    Ok(work)
}

struct Model<'a> {
    feasible: FeasibleSet<'a>,
    covariance: &'a [f64],
    mean: &'a [f64],
    risk_free: f64,
    initial: Option<&'a [f64]>,
    trade_costs: Option<costs::Proportional<'a>>,
}

impl<'a> Model<'a> {
    async fn admit(
        source: &'a Value,
        targets_net_return: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        let Value::Object(object) = source else {
            return Err(invalid("expected an authored Portfolio"));
        };
        let fields = authored_fields(object)?;
        let raw = |property: Property| fields[property as usize].expect("admitted authored fields");
        let count = asset_count(raw(Property::NumAssets))?
            .ok_or_else(|| invalid("frontier endpoint requires NumAssets"))?;
        bound_type::require_continuous(raw(Property::BoundType), count, work).await?;
        let trade_costs = match costs::Proportional::admit(&fields, count, work).await? {
            Some(candidate) if candidate.has_nonzero(work).await? => {
                // The pure variance minimum does not depend on buy/sell
                // costs or impose a return target.
                if targets_net_return {
                    net::require_convex_rates(&candidate, work).await?;
                }
                Some(candidate)
            }
            _ => None,
        };
        let covariance = retained_tensor(raw(Property::AssetCovar), [count, count])?
            .ok_or_else(|| invalid("frontier endpoint requires AssetCovar"))?;
        let mean = retained_tensor(raw(Property::AssetMean), [count, 1])?
            .ok_or_else(|| invalid("frontier endpoint requires AssetMean"))?;
        let initial = retained_tensor(raw(Property::InitPort), [count, 1])?;
        let lower = retained_tensor(raw(Property::LowerBound), [count, 1])?;
        let upper = retained_tensor(raw(Property::UpperBound), [count, 1])?;
        let authored = linear::Constraints::admit(&fields, work).await?;
        let [equalities, inequalities] = authored.pairs();
        if [equalities, inequalities]
            .into_iter()
            .flatten()
            .any(|rows| rows.columns() != count)
        {
            return Err(invalid(
                "linear constraint column count differs from NumAssets",
            ));
        }
        let groups = match groups::Rows::admit(&fields, work).await? {
            Some(groups) => {
                if groups.columns() != count {
                    return Err(invalid("GroupMatrix column count differs from NumAssets"));
                }
                groups.lower(work).await?
            }
            None => None,
        };
        let finite_scalar = |property: Property| -> BuiltinResult<Option<f64>> {
            Ok(optional_real(Some(raw(property)), property)?
                .map(|view| view.scalar_value(property))
                .transpose()?
                .filter(|value| value.is_finite()))
        };
        let risk_free = finite_scalar(Property::RiskFreeRate)?.unwrap_or(0.);
        let lower_budget = finite_scalar(Property::LowerBudget)?;
        let upper_budget = finite_scalar(Property::UpperBudget)?;
        validate_budget_order(lower_budget, upper_budget)?;
        for (property, tensor) in [
            (Property::AssetCovar, Some(covariance)),
            (Property::AssetMean, Some(mean)),
            (Property::InitPort, initial),
            (Property::LowerBound, lower),
            (Property::UpperBound, upper),
        ] {
            if let Some(tensor) = tensor {
                let [rows, columns] = tensor.shape() else {
                    unreachable!("validated tensor rank")
                };
                Real::Tensor(tensor, doubles(tensor), [*rows, *columns])
                    .validate(property, work)
                    .await?;
            }
        }
        let turnover = turnover::Constraint::admit(&fields, initial.map(doubles))?;
        Ok(Self {
            feasible: FeasibleSet {
                count,
                lower: lower.map(doubles),
                upper: upper.map(doubles),
                lower_budget,
                upper_budget,
                linear: authored,
                groups,
                turnover,
                compact_verified: false,
            },
            covariance: doubles(covariance),
            mean: doubles(mean),
            risk_free,
            initial: initial.map(doubles),
            trade_costs,
        })
    }

    async fn minimum(
        &mut self,
        target: Option<(f64, &[f64])>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Vec<f64>> {
        let target = target.map(|(rhs, lower)| {
            (
                ReturnTarget {
                    mean: self.mean,
                    rate: self.risk_free,
                    rhs,
                },
                lower,
            )
        });
        let p = covariance_upper(
            self.feasible.count,
            self.covariance,
            target.is_some_and(|(target, _)| target.uses_cash()),
            work,
        )
        .await?;
        minimum(
            &mut self.feasible,
            p,
            target,
            self.trade_costs.as_ref(),
            work,
        )
        .await
    }

    async fn maximum(&mut self, work: &mut Work<'_>) -> BuiltinResult<Vec<f64>> {
        maximum(
            &mut self.feasible,
            self.mean,
            self.risk_free,
            self.trade_costs.as_ref(),
            work,
        )
        .await
    }

    async fn sample(
        &mut self,
        targets: Targets<'_>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<(Vec<f64>, bool)> {
        // A single grid point uses the documented defaultFrontierLimit=min;
        // the maximum-return solver is unnecessary in this case.
        if matches!(targets, Targets::Grid(1)) {
            return self
                .minimum(None, work)
                .await
                .map(|weights| (weights, false));
        }
        let len = self
            .feasible
            .count
            .checked_mul(targets.count())
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        let mut weights = backing(len, work.runtime)?;
        let min = self.minimum(None, work).await?;
        let max = self.maximum(work).await?;
        let min_return = self.return_at(&min, work).await?;
        let max_return = self.return_at(&max, work).await?;
        if min_return > max_return {
            return Err(failure(
                "Unverified",
                "the certified frontier endpoints have reversed returns",
            ));
        }
        let mut clamped = false;
        for index in 0..targets.count() {
            work.check()?;
            let target = targets.at(index, min_return, max_return);
            // A grid over an exactly collapsed interval repeats the minimum
            // risk point. Do not assume an undocumented near-flat tolerance.
            if target <= min_return {
                clamped |= target < min_return;
                append_weights(&mut weights, &min, work).await?;
            } else if target >= max_return {
                clamped |= target > max_return;
                append_weights(&mut weights, &max, work).await?;
            } else {
                let point = self.minimum(Some((target, &min)), work).await?;
                append_weights(&mut weights, &point, work).await?;
            }
        }
        Ok((weights, clamped))
    }

    async fn return_at(&self, weights: &[f64], work: &mut Work<'_>) -> BuiltinResult<f64> {
        // Net calls bracket with the actual directional portfolio they
        // return, including its residual cash computed from these weights.
        let fixed_budget = if self.trade_costs.is_none() {
            self.feasible.fixed_budget()
        } else {
            None
        };
        self.measured_return(weights, fixed_budget, work).await
    }

    async fn measured_return(
        &self,
        weights: &[f64],
        fixed_budget: Option<f64>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<f64> {
        let gross =
            moments::gross_return(weights, self.mean, self.risk_free, fixed_budget, work).await?;
        let value = match &self.trade_costs {
            Some(costs) => gross - costs.deduction(weights, work).await?,
            None => gross,
        };
        if !value.is_finite() {
            return Err(failure(
                "Unverified",
                "endpoint return overflowed double storage",
            ));
        }
        Ok(value)
    }
}

async fn append_weights(
    output: &mut Vec<f64>,
    weights: &[f64],
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    for chunk in weights.chunks(Work::CHUNK) {
        output.extend_from_slice(chunk);
        work.completed(chunk.len()).await?;
    }
    Ok(())
}

async fn publish(
    weights: Vec<f64>,
    columns: usize,
    model: &Model<'_>,
    products: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<Products> {
    work.check()?;
    let count = model.feasible.count;
    let initial = model.initial;
    let runtime = work.runtime;
    if count.checked_mul(columns) != Some(weights.len()) {
        return Err(failure("Unverified", "invalid frontier result shape"));
    }
    let difference =
        |index: usize| weights[index] - initial.map_or(0., |values| values[index % count]);
    if products >= 2 {
        for from in (0..weights.len()).step_by(Work::CHUNK) {
            let end = weights.len().min(from.saturating_add(Work::CHUNK));
            if !(from..end).all(|index| difference(index).is_finite()) {
                return Err(failure(
                    "Unverified",
                    "purchases or sales overflowed double storage",
                ));
            }
            work.completed(end - from).await?;
        }
    }
    let mut result = [None, None, None];
    for (slot, target) in result.iter_mut().enumerate().take(products).skip(1) {
        let value = work
            .tensor([count, columns], |index| {
                let delta = difference(index);
                if slot == 1 {
                    delta.max(0.)
                } else {
                    (-delta).max(0.)
                }
            })
            .await?;
        *target = Some(RootedValue::in_captured_context(
            value,
            runtime,
            &work.captured,
        )?);
    }
    let weights = Tensor::new(weights, vec![count, columns])
        .map(Value::Tensor)
        .map_err(|_| failure("Unverified", "invalid frontier result shape"))?;
    result[0] = Some(RootedValue::in_captured_context(
        weights,
        runtime,
        &work.captured,
    )?);
    work.check()?;
    Ok(result)
}

fn failure(code: &str, detail: &str) -> RuntimeError {
    crate::build_runtime_error(format!("Portfolio frontier: {detail}"))
        .with_identifier(format!("RunMat:Portfolio:{code}"))
        .with_builtin("Portfolio")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn backing<T>(count: usize, runtime: &RuntimeContext) -> BuiltinResult<Vec<T>> {
    runmat_value::exact_capacity_vec(count).map_err(|source| allocation(runtime, source.into()))
}

fn reserve(runtime: &RuntimeContext) -> RuntimeError {
    allocation(
        runtime,
        ExactHostNumericAllocationError::AllocationFailed.into(),
    )
}

fn infeasible() -> RuntimeError {
    failure(
        "Infeasible",
        "the original portfolio constraints are infeasible",
    )
}

fn nonconvex() -> RuntimeError {
    failure("Nonconvex", "AssetCovar is not positive semidefinite")
}

/// Verify previously validated symmetric covariance with the same owner as
/// the frontier. Admit its workspace before creating the sparse projection.
pub(super) async fn verify_covariance(
    assets: usize,
    covariance: &[f64],
    method: &'static str,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    work.check()?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(work.runtime),
        method,
        "the selected covariance certificate requires an unbounded workspace",
    )?;
    work.cooperation.pin_allocation_epoch()?;
    work.check()?;
    let upper = covariance_upper(assets, covariance, false, work).await?;
    let valid = qp::certify_covariance(&upper, &mut work.cooperation).await?;
    work.check()?;
    if !valid {
        return Err(nonconvex());
    }
    Ok(())
}

fn unbounded() -> RuntimeError {
    failure(
        "UnboundedSet",
        "the authored portfolio does not bound all asset weights",
    )
}

struct FeasibleSet<'a> {
    count: usize,
    lower: Option<&'a [f64]>,
    upper: Option<&'a [f64]>,
    lower_budget: Option<f64>,
    upper_budget: Option<f64>,
    linear: linear::Constraints<'a>,
    groups: Option<groups::Lowered<'a>>,
    turnover: Option<turnover::Constraint<'a>>,
    compact_verified: bool,
}

#[derive(Clone, Copy)]
struct SumRow {
    holding: f64,
    cash: f64,
    rhs: f64,
}

type SumRows = [Option<SumRow>; 2];

impl SumRow {
    fn holdings(holding: f64, rhs: f64) -> Self {
        Self {
            holding,
            cash: 0.,
            rhs,
        }
    }
}

#[derive(Clone, Copy)]
struct ReturnTarget<'a> {
    mean: &'a [f64],
    rate: f64,
    rhs: f64,
}

impl ReturnTarget<'_> {
    fn uses_cash(self) -> bool {
        self.rate != 0.
    }
}

impl FeasibleSet<'_> {
    fn fixed_budget(&self) -> Option<f64> {
        self.lower_budget
            .filter(|lower| Some(*lower) == self.upper_budget)
    }

    fn budget_rows(&self, cash: bool) -> (SumRows, SumRows) {
        let fixed = self.fixed_budget();
        // Cash never changes the authored budget on risky holdings.
        let equalities = [
            fixed.map(|rhs| SumRow::holdings(1., rhs)),
            cash.then_some(SumRow {
                holding: 1.,
                cash: 1.,
                rhs: 1.,
            }),
        ];
        let inequalities = if fixed.is_some() {
            [None, None]
        } else {
            [
                self.lower_budget.map(|lower| SumRow::holdings(-1., -lower)),
                self.upper_budget.map(|upper| SumRow::holdings(1., upper)),
            ]
        };
        (equalities, inequalities)
    }

    async fn lower(
        &self,
        f: Vec<f64>,
        cash: bool,
        target: Option<ReturnTarget<'_>>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<(lp::Problem, bool)> {
        let Bounds {
            mut lb,
            mut ub,
            compact,
        } = bounds(
            self.count,
            self.lower,
            self.upper,
            self.lower_budget,
            self.upper_budget,
            work,
        )
        .await?;
        if cash {
            lb.try_reserve_exact(1).map_err(|_| reserve(work.runtime))?;
            ub.try_reserve_exact(1).map_err(|_| reserve(work.runtime))?;
            lb.push(f64::NEG_INFINITY);
            ub.push(f64::INFINITY);
        }
        let (equality, inequalities) = self.budget_rows(cash);
        let [authored_eq, authored_ineq] = self.linear.pairs();
        let (a_eq, b_eq) = constraint_rows(
            self.count,
            authored_eq,
            None,
            equality,
            RowMode::Holdings { cash, target },
            work,
        )
        .await?;
        let (a_ineq, b_ineq) = constraint_rows(
            self.count,
            authored_ineq,
            self.groups.as_ref(),
            inequalities,
            RowMode::Holdings { cash, target: None },
            work,
        )
        .await?;
        Ok((
            lp::Problem {
                f,
                a_ineq,
                b_ineq,
                a_eq,
                b_eq,
                lb,
                ub,
            },
            compact,
        ))
    }

    async fn require_compact(
        &mut self,
        box_budget_proof: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<()> {
        // Every risky coordinate is bounded by its initial holding plus or
        // minus twice the finite total turnover limit. All constraints are
        // closed; any included cash coordinate is fixed by the holdings sum.
        if self.compact_verified || box_budget_proof || self.turnover.is_some() {
            self.compact_verified = true;
            return Ok(());
        }
        let [authored_eq, authored_ineq] = self.linear.pairs();
        if authored_eq.is_none() && authored_ineq.is_none() && self.groups.is_none() {
            return Err(unbounded());
        }
        let f = zero_cost(self.count, work).await?;
        let (authored, _) = self.lower(f, false, None, work).await?;
        let owned = lp::LinearRows::new(
            authored,
            runmat_builtins::BuiltinCatalogIdentity { name: "Portfolio" },
            &mut work.cooperation,
        )
        .await?;
        if let Some(enclosure) = original_row_enclosure(&owned.view(), work).await? {
            let mut bounded = true;
            for chunk in enclosure.chunks(Work::CHUNK) {
                bounded &= chunk
                    .iter()
                    .all(|interval| interval.lower.is_some() && interval.upper.is_some());
                work.completed(chunk.len()).await?;
            }
            if bounded {
                self.compact_verified = true;
                return Ok(());
            }
        }
        drop(owned);
        // A finite lower/upper bound constrains the corresponding
        // displacement to d >= 0 or d <= 0; both make d == 0.
        // Once every coordinate's sign is known, normalization by
        // sum(sign(d_i) * d_i) == 1 detects every nonzero recession ray
        // using one linear feasibility problem. It changes no holding row.
        let mut lb = backing(self.count, work.runtime)?;
        let mut ub = backing(self.count, work.runtime)?;
        let mut normalization = backing(self.count, work.runtime)?;
        for from in (0..self.count).step_by(Work::CHUNK) {
            let end = self.count.min(from.saturating_add(Work::CHUNK));
            for index in from..end {
                let lower = self.lower.is_some_and(|values| values[index].is_finite());
                let upper = self.upper.is_some_and(|values| values[index].is_finite());
                let (low, high, sign) = match (lower, upper) {
                    (true, true) => (0., 0., 0.),
                    (true, false) => (0., f64::INFINITY, 1.),
                    (false, true) => (f64::NEG_INFINITY, 0., -1.),
                    (false, false) => {
                        return Err(failure("UnsupportedCompactness",
                            "cannot certify linear compactness when an asset has no known displacement sign"));
                    }
                };
                lb.push(low);
                ub.push(high);
                normalization.push(sign);
            }
            work.completed(end - from).await?;
        }
        let (equality, inequalities) = self.budget_rows(false);
        let (a_eq, b_eq) = constraint_rows(
            self.count,
            authored_eq,
            None,
            equality,
            RowMode::Recession {
                normalization: Some(&normalization),
            },
            work,
        )
        .await?;
        let (a_ineq, b_ineq) = constraint_rows(
            self.count,
            authored_ineq,
            self.groups.as_ref(),
            inequalities,
            RowMode::Recession {
                normalization: None,
            },
            work,
        )
        .await?;
        let f = zero_cost(self.count, work).await?;
        let problem = lp::Problem {
            f,
            a_ineq,
            b_ineq,
            a_eq,
            b_eq,
            lb,
            ub,
        };
        work.check()?;
        let proof = lp::certify_feasibility(problem, &mut work.cooperation).await?;
        work.check()?;
        match proof {
            lp::Feasibility::Infeasible => {
                self.compact_verified = true;
                Ok(())
            }
            lp::Feasibility::ExactPoint => Err(failure(
                "UnboundedSet",
                "the authored portfolio admits a nonzero recession direction",
            )),
            lp::Feasibility::Unverified => Err(failure(
                "UnsupportedCompactness",
                "the selected solver could not verify a compactness certificate",
            )),
        }
    }
}

async fn original_row_enclosure(
    model: &ConicRows<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Vec<exact_linear::CoordinateEnclosure>>> {
    let Some(certificates) = exact_linear::LinearCertificates::borrow(model, &mut work.cooperation)
        .await?
        .filter(|certificates| !certificates.is_infeasible())
    else {
        return Ok(None);
    };
    certificates
        .coordinate_enclosure(&mut work.cooperation)
        .await
        .map(Some)
}

async fn zero_cost(count: usize, work: &mut Work<'_>) -> BuiltinResult<Vec<f64>> {
    let mut f = backing(count, work.runtime)?;
    for from in (0..count).step_by(Work::CHUNK) {
        let end = count.min(from.saturating_add(Work::CHUNK));
        f.resize(end, 0.);
        work.completed(end - from).await?;
    }
    Ok(f)
}

async fn minimum(
    feasible: &mut FeasibleSet<'_>,
    p: CscMatrix<f64>,
    target: Option<(ReturnTarget<'_>, &[f64])>,
    costs: Option<&costs::Proportional<'_>>,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    let cash = target.is_some_and(|(target, _)| target.uses_cash());
    let f = zero_cost(p.n, work).await?;
    let gross_target = if costs.is_none() {
        target.map(|(target, _)| target)
    } else {
        None
    };
    let (problem, compact) = feasible.lower(f, cash, gross_target, work).await?;
    work.check()?;
    let trade = net::Trade::select(costs.filter(|_| target.is_some()), feasible.turnover);
    let outcome = match (target, costs, trade) {
        (Some((target, lower)), Some(_), Some(trade)) => {
            net::solve_target(p, problem, trade, target, lower, work).await?
        }
        (_, _, Some(trade)) => net::solve_variance(p, problem, trade, work).await?,
        _ => {
            qp::solve(
                qp::Problem {
                    p,
                    f: problem.f,
                    a_ineq: problem.a_ineq,
                    b_ineq: problem.b_ineq,
                    a_eq: problem.a_eq,
                    b_eq: problem.b_eq,
                    lb: problem.lb,
                    ub: problem.ub,
                },
                &mut work.cooperation,
            )
            .await?
        }
    };
    work.check()?;
    match outcome {
        qp::Termination::Optimal(point) => {
            checked_point(point, feasible, cash, compact, work).await
        }
        qp::Termination::Infeasible if target.is_none() => Err(infeasible()),
        qp::Termination::Infeasible => Err(failure(
            "Unverified",
            "the selected solver could not realize an interior target return",
        )),
        qp::Termination::Nonconvex => Err(nonconvex()),
        qp::Termination::Unverified(message) => Err(failure("Unverified", message)),
    }
}

async fn maximum(
    feasible: &mut FeasibleSet<'_>,
    mean: &[f64],
    risk_free: f64,
    trade_costs: Option<&costs::Proportional<'_>>,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    let (problem, cash, compact) = maximum_problem(feasible, mean, risk_free, work).await?;
    work.check()?;
    let outcome = match net::Trade::select(trade_costs, feasible.turnover) {
        Some(trade) => net::solve_maximum(problem, trade, work).await?,
        None => lp::solve(problem, &mut work.cooperation).await?,
    };
    work.check()?;
    match outcome {
        lp::Termination::Optimal(point) => {
            checked_point(point, feasible, cash, compact, work).await
        }
        lp::Termination::Infeasible => Err(infeasible()),
        lp::Termination::Unbounded if !compact && !feasible.compact_verified => Err(unbounded()),
        lp::Termination::Unbounded => Err(failure(
            "Unverified",
            "unbounded certificate conflicts with finite portfolio bounds",
        )),
        lp::Termination::Unverified(message) => Err(failure("Unverified", &message)),
    }
}

async fn maximum_problem(
    feasible: &FeasibleSet<'_>,
    mean: &[f64],
    risk_free: f64,
    work: &mut Work<'_>,
) -> BuiltinResult<(lp::Problem, bool, bool)> {
    // A fixed budget makes cash return constant. Otherwise a nonzero rate
    // gets its own original coefficient rather than forming rounded m-rfr.
    let cash = risk_free != 0. && feasible.fixed_budget().is_none();
    let dimension = mean
        .len()
        .checked_add(usize::from(cash))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut f = backing(dimension, work.runtime)?;
    for chunk in mean.chunks(Work::CHUNK) {
        f.extend(chunk.iter().map(|mean| -mean));
        work.completed(chunk.len()).await?;
    }
    if cash {
        f.push(-risk_free);
    }
    let (problem, compact) = feasible.lower(f, cash, None, work).await?;
    Ok((problem, cash, compact))
}

async fn checked_point(
    mut point: Vec<f64>,
    feasible: &mut FeasibleSet<'_>,
    cash: bool,
    compact: bool,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    if point.len().checked_sub(usize::from(cash)) != Some(feasible.count) {
        return Err(failure(
            "Unverified",
            "solver result does not match NumAssets",
        ));
    }
    feasible.require_compact(compact, work).await?;
    if cash {
        point.pop();
    }
    if let Some(turnover) = feasible.turnover {
        if !turnover.contains(&point, &mut work.cooperation).await? {
            return Err(failure(
                "Unverified",
                "returned weights exceed the exact average turnover limit",
            ));
        }
    }
    Ok(point)
}

// A missing component bound is finite if a finite sum bound and all the
// other opposite component bounds imply it. For this slice (box plus sum),
// this accounts for every recession direction without solving a second
// model, clipping user coefficients or adding unnecessary constraints.
struct Bounds {
    lb: Vec<f64>,
    ub: Vec<f64>,
    compact: bool,
}

async fn bounds(
    count: usize,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    lower_budget: Option<f64>,
    upper_budget: Option<f64>,
    work: &mut Work<'_>,
) -> BuiltinResult<Bounds> {
    let mut lower_missing = 0;
    let mut upper_missing = 0;
    let mut lb = backing(count, work.runtime)?;
    let mut ub = backing(count, work.runtime)?;
    for from in (0..count).step_by(Work::CHUNK) {
        let end = count.min(from.saturating_add(Work::CHUNK));
        for index in from..end {
            let lower = lower.map_or(f64::NEG_INFINITY, |values| values[index]);
            let upper = upper.map_or(f64::INFINITY, |values| values[index]);
            lower_missing += usize::from(!lower.is_finite());
            upper_missing += usize::from(!upper.is_finite());
            lb.push(lower);
            ub.push(upper);
        }
        work.completed(end - from).await?;
    }
    let mut compact = true;
    for (lowers, uppers) in lb.chunks(Work::CHUNK).zip(ub.chunks(Work::CHUNK)) {
        for (&lower, &upper) in lowers.iter().zip(uppers) {
            // Inconsistent authored bounds still go to the solver certificate
            // path. This check only fences a feasible but unbounded set.
            let low = lower.is_finite()
                || lower_budget.is_some() && upper_missing == usize::from(!upper.is_finite());
            let high = upper.is_finite()
                || upper_budget.is_some() && lower_missing == usize::from(!lower.is_finite());
            compact &= low && high;
        }
        work.completed(lowers.len()).await?;
    }
    Ok(Bounds { lb, ub, compact })
}

enum RowMode<'a> {
    Holdings {
        cash: bool,
        target: Option<ReturnTarget<'a>>,
    },
    Recession {
        normalization: Option<&'a [f64]>,
    },
}

async fn constraint_rows(
    assets: usize,
    authored: Option<&linear::Rows<'_>>,
    groups: Option<&groups::Lowered<'_>>,
    budget_rows: SumRows,
    mode: RowMode<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<(CscMatrix<f64>, Vec<f64>)> {
    let (cash, target, normalization, homogeneous) = match mode {
        RowMode::Holdings { cash, target } => (cash, target, None, false),
        RowMode::Recession { normalization } => (false, None, normalization, true),
    };
    if normalization.is_some_and(|values| values.len() != assets) {
        return Err(invalid(
            "recession normalization width differs from NumAssets",
        ));
    }
    if target.is_some_and(|target| target.mean.len() != assets || target.uses_cash() != cash) {
        return Err(invalid(
            "target return row does not match the holding variables",
        ));
    }
    let user_count = authored.map_or(0, linear::Rows::rows);
    let group_rhs = groups.map_or(&[][..], groups::Lowered::rhs);
    let budget_offset = user_count
        .checked_add(group_rhs.len())
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let budget_count = budget_rows.iter().flatten().count();
    let nrows = budget_offset
        .checked_add(budget_count)
        .and_then(|count| {
            count.checked_add(usize::from(normalization.is_some() || target.is_some()))
        })
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let columns = assets
        .checked_add(usize::from(cash))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let budget_capacity = assets
        .checked_add(usize::from(cash))
        .and_then(|count| count.checked_mul(budget_count))
        .and_then(|count| count.checked_add(normalization.map_or(0, <[f64]>::len)))
        .and_then(|count| count.checked_add(if target.is_some() { columns } else { 0 }))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let pointers = columns
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut pointers = backing(pointers, work.runtime)?;
    let mut indices = backing(budget_capacity, work.runtime)?;
    let mut coefficients = backing(budget_capacity, work.runtime)?;
    let mut b = backing(nrows, work.runtime)?;
    if let Some(authored) = authored {
        for from in (0..user_count).step_by(Work::CHUNK) {
            let end = user_count.min(from.saturating_add(Work::CHUNK));
            if homogeneous {
                b.resize(end, 0.);
            } else {
                b.extend((from..end).map(|row| authored.rhs(row)));
            }
            work.completed(end - from).await?;
        }
    }
    for chunk in group_rhs.chunks(Work::CHUNK) {
        b.extend(
            chunk
                .iter()
                .map(|&value| if homogeneous { 0. } else { value }),
        );
        work.completed(chunk.len()).await?;
    }
    b.extend(
        budget_rows
            .iter()
            .flatten()
            .map(|row| if homogeneous { 0. } else { row.rhs }),
    );
    if normalization.is_some() {
        b.push(1.);
    }
    if let Some(target) = target {
        b.push(target.rhs);
    }
    pointers.push(0);
    for column in 0..assets {
        if let Some(authored) = authored {
            let source = authored.column(column);
            for from in (0..source.len()).step_by(Work::CHUNK) {
                let end = source.len().min(from.saturating_add(Work::CHUNK));
                for index in from..end {
                    let (row, coefficient) = source.at(index);
                    push_coefficient(
                        &mut indices,
                        &mut coefficients,
                        row,
                        coefficient,
                        work.runtime,
                    )?;
                }
                work.completed(end - from).await?;
            }
        }
        if let Some(groups) = groups {
            let source = groups.column(column);
            for start in (0..source.len()).step_by(Work::CHUNK) {
                let end = source.len().min(start.saturating_add(Work::CHUNK));
                for index in start..end {
                    let (row, coefficient) = source.at(index);
                    for (side, row) in groups.indices(row).into_iter().enumerate() {
                        if let Some(row) = row {
                            push_coefficient(
                                &mut indices,
                                &mut coefficients,
                                user_count + row,
                                if side == 0 { -coefficient } else { coefficient },
                                work.runtime,
                            )?;
                        }
                    }
                }
                work.completed(end - start).await?;
            }
        }
        for (row, entry) in budget_rows.iter().flatten().enumerate() {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                budget_offset + row,
                entry.holding,
                work.runtime,
            )?;
        }
        if let Some(normalization) = normalization {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                budget_offset + budget_count,
                normalization[column],
                work.runtime,
            )?;
        }
        if let Some(target) = target {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                budget_offset + budget_count,
                target.mean[column],
                work.runtime,
            )?;
        }
        pointers.push(coefficients.len());
        if column % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    work.completed(assets % Work::CHUNK).await?;
    if cash {
        for (row, entry) in budget_rows.iter().flatten().enumerate() {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                budget_offset + row,
                entry.cash,
                work.runtime,
            )?;
        }
        if let Some(target) = target {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                budget_offset + budget_count,
                target.rate,
                work.runtime,
            )?;
        }
        pointers.push(coefficients.len());
    }
    Ok((
        CscMatrix::new(nrows, columns, pointers, indices, coefficients),
        b,
    ))
}

fn push_coefficient(
    indices: &mut Vec<usize>,
    coefficients: &mut Vec<f64>,
    row: usize,
    coefficient: f64,
    runtime: &RuntimeContext,
) -> BuiltinResult<()> {
    if coefficient != 0. {
        indices.try_reserve(1).map_err(|_| reserve(runtime))?;
        coefficients.try_reserve(1).map_err(|_| reserve(runtime))?;
        indices.push(row);
        coefficients.push(coefficient);
    }
    Ok(())
}

async fn covariance_upper(
    n: usize,
    covariance: &[f64],
    cash: bool,
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let dimension = n
        .checked_add(usize::from(cash))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let pointers = dimension
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut pointers = backing(pointers, work.runtime)?;
    let mut indices = Vec::new();
    let mut coefficients = Vec::new();
    pointers.push(0);
    for (column, values) in covariance.chunks_exact(n).enumerate() {
        for (chunk, values) in values[..=column].chunks(Work::CHUNK).enumerate() {
            for (offset, &value) in values.iter().enumerate() {
                push_coefficient(
                    &mut indices,
                    &mut coefficients,
                    chunk * Work::CHUNK + offset,
                    value,
                    work.runtime,
                )?;
            }
            work.completed(values.len()).await?;
        }
        pointers.push(coefficients.len());
    }
    if cash {
        // No variance or covariance comes from the risk-free holding.
        pointers.push(coefficients.len());
    }
    Ok(CscMatrix::new(
        dimension,
        dimension,
        pointers,
        indices,
        coefficients,
    ))
}
