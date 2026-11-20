//! Endpoints of a continuous mean–variance Portfolio.
//!
//! The shared QP owner minimizes `w'Covar*w/2`, which preserves the exact
//! supplied covariance and has the same minimizers as variance. The shared
//! LP owner maximizes gross portfolio return. Each solver certifies its
//! original supplied model.

use super::*;
use crate::builtins::math::optim::{linprog::supplied as lp, quadprog::supplied as qp};
use clarabel::algebra::CscMatrix;
use runmat_value::ExactHostNumericAllocationError;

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
) -> BuiltinResult<[Option<RootedValue>; 3]> {
    if !(1..=3).contains(&products) {
        return Err(invalid("frontier endpoints expect one to three results"));
    }
    let mut work = Work::capture(runtime)?;
    // The existing QP workspace has no finite certificate. Refuse here,
    // before copying any supplied coefficient or starting the optimizer.
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "estimateFrontierLimits",
        "the selected frontier solvers require an unbounded workspace",
    )?;
    work.cooperation.pin_allocation_epoch()?;
    let _roots = RootedValueLease::for_values_iterator_in_context(
        std::iter::once(source).chain(choice),
        runtime,
    )?;
    work.check()?;
    let choice = Choice::parse(choice, &work)?;
    let Value::Object(object) = source else {
        return Err(invalid("expected an authored Portfolio"));
    };
    let fields = authored_fields(object)?;
    let raw = |property: Property| fields[property as usize].expect("admitted authored fields");
    let count = asset_count(raw(Property::NumAssets))?
        .ok_or_else(|| invalid("frontier endpoint requires NumAssets"))?;
    let covariance = retained_tensor(raw(Property::AssetCovar), [count, count])?
        .ok_or_else(|| invalid("frontier endpoint requires AssetCovar"))?;
    let mean = retained_tensor(raw(Property::AssetMean), [count, 1])?
        .ok_or_else(|| invalid("frontier endpoint requires AssetMean"))?;
    let initial = retained_tensor(raw(Property::InitPort), [count, 1])?;
    let lower = retained_tensor(raw(Property::LowerBound), [count, 1])?;
    let upper = retained_tensor(raw(Property::UpperBound), [count, 1])?;
    let authored = linear::Constraints::admit(&fields, &mut work).await?;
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
    let finite_scalar = |property: Property| -> BuiltinResult<Option<f64>> {
        Ok(optional_real(Some(raw(property)), property)?
            .map(|view| view.scalar_value(property))
            .transpose()?
            .filter(|value| value.is_finite()))
    };
    let risk_free = finite_scalar(Property::RiskFreeRate)?.unwrap_or(0.);
    let lower_budget = finite_scalar(Property::LowerBudget)?;
    let upper_budget = finite_scalar(Property::UpperBudget)?;
    if matches!((lower_budget, upper_budget), (Some(lower), Some(upper)) if lower > upper) {
        return Err(invalid("LowerBudget exceeds UpperBudget"));
    }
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
                .validate(property, &mut work)
                .await?;
        }
    }
    let mut feasible = FeasibleSet {
        count,
        lower: lower.map(doubles),
        upper: upper.map(doubles),
        lower_budget,
        upper_budget,
        equalities,
        inequalities,
        compact_verified: false,
    };
    let p = covariance_upper(count, doubles(covariance), &mut work).await?;
    work.check()?;
    let (weights, columns) = match choice {
        Choice::Min => (minimum(&mut feasible, p, &mut work).await?, 1),
        Choice::Max => {
            // A Portfolio still requires valid covariance even though the
            // maximum-return LP itself has no quadratic term.
            let valid = qp::certify_covariance(&p, &mut work.cooperation).await?;
            work.check()?;
            if !valid {
                return Err(nonconvex());
            }
            drop(p);
            (
                maximum(&mut feasible, doubles(mean), risk_free, &mut work).await?,
                1,
            )
        }
        Choice::Both => {
            let mut min = minimum(&mut feasible, p, &mut work).await?;
            let max = maximum(&mut feasible, doubles(mean), risk_free, &mut work).await?;
            min.try_reserve_exact(max.len())
                .map_err(|_| reserve(runtime))?;
            for chunk in max.chunks(Work::CHUNK) {
                min.extend_from_slice(chunk);
                work.completed(chunk.len()).await?;
            }
            (min, 2)
        }
    };
    work.check()?;
    let initial = initial.map(doubles);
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
    crate::build_runtime_error(format!("estimateFrontierLimits: {detail}"))
        .with_identifier(format!("RunMat:Portfolio:{code}"))
        .with_builtin("estimateFrontierLimits")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn retained_tensor(value: &Value, shape: [usize; 2]) -> BuiltinResult<Option<&Tensor>> {
    if is_empty(value) {
        return Ok(None);
    }
    let Value::Tensor(tensor) = value else {
        return Err(invalid(
            "portfolio data must be a canonical real double tensor",
        ));
    };
    if tensor.shape() != shape || tensor.as_f64_slice().is_none() {
        return Err(invalid("portfolio data does not match NumAssets"));
    }
    tensor
        .validate_shape()
        .map_err(|_| invalid("invalid retained portfolio shape"))?;
    Ok(Some(tensor))
}

fn doubles(tensor: &Tensor) -> &[f64] {
    tensor.as_f64_slice().expect("validated retained double")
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
    equalities: Option<&'a linear::Rows<'a>>,
    inequalities: Option<&'a linear::Rows<'a>>,
    compact_verified: bool,
}

type SumRows = [Option<(f64, f64)>; 2];

impl FeasibleSet<'_> {
    fn fixed_budget(&self) -> Option<f64> {
        self.lower_budget
            .filter(|lower| Some(*lower) == self.upper_budget)
    }

    fn budget_rows(&self, cash: bool) -> (SumRows, SumRows) {
        let fixed = self.fixed_budget();
        // With variable cash, the original budget still constrains only
        // risky holdings. The extra row is sum(w) + cash = 1.
        let equality = if cash {
            Some((1., 1.))
        } else {
            fixed.map(|rhs| (1., rhs))
        };
        let inequalities = if fixed.is_some() {
            [None, None]
        } else {
            [
                self.lower_budget.map(|lower| (-1., -lower)),
                self.upper_budget.map(|upper| (1., upper)),
            ]
        };
        ([equality, None], inequalities)
    }

    async fn lower(
        &self,
        f: Vec<f64>,
        cash: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<(lp::Problem, bool)> {
        let fixed = self.fixed_budget();
        if cash && fixed.is_some() {
            return Err(invalid("the cash column requires a variable risky budget"));
        }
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
        let (a_eq, b_eq) = constraint_rows(
            self.count,
            self.equalities,
            equality,
            RowMode::Holdings {
                cash_coefficient: cash.then_some(1.),
            },
            work,
        )
        .await?;
        let (a_ineq, b_ineq) = constraint_rows(
            self.count,
            self.inequalities,
            inequalities,
            RowMode::Holdings {
                cash_coefficient: cash.then_some(0.),
            },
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
        if self.compact_verified || box_budget_proof {
            self.compact_verified = true;
            return Ok(());
        }
        if self.equalities.is_none() && self.inequalities.is_none() {
            return Err(unbounded());
        }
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
            self.equalities,
            equality,
            RowMode::Recession {
                normalization: Some(&normalization),
            },
            work,
        )
        .await?;
        let (a_ineq, b_ineq) = constraint_rows(
            self.count,
            self.inequalities,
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
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
    let f = zero_cost(feasible.count, work).await?;
    let (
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
    ) = feasible.lower(f, false, work).await?;
    work.check()?;
    let outcome = qp::solve(
        qp::Problem {
            p,
            f,
            a_ineq,
            b_ineq,
            a_eq,
            b_eq,
            lb,
            ub,
        },
        &mut work.cooperation,
    )
    .await?;
    work.check()?;
    match outcome {
        qp::Termination::Optimal(point) => {
            checked_point(point, feasible, false, compact, work).await
        }
        qp::Termination::Infeasible => Err(infeasible()),
        qp::Termination::Nonconvex => Err(nonconvex()),
        qp::Termination::Unverified(message) => Err(failure("Unverified", message)),
    }
}

async fn maximum(
    feasible: &mut FeasibleSet<'_>,
    mean: &[f64],
    risk_free: f64,
    work: &mut Work<'_>,
) -> BuiltinResult<Vec<f64>> {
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
    let (problem, compact) = feasible.lower(f, cash, work).await?;
    work.check()?;
    let outcome = lp::solve(problem, &mut work.cooperation).await?;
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
    Holdings { cash_coefficient: Option<f64> },
    Recession { normalization: Option<&'a [f64]> },
}

async fn constraint_rows(
    assets: usize,
    authored: Option<&linear::Rows<'_>>,
    budget_rows: SumRows,
    mode: RowMode<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<(CscMatrix<f64>, Vec<f64>)> {
    let (cash_coefficient, normalization, homogeneous) = match mode {
        RowMode::Holdings { cash_coefficient } => (cash_coefficient, None, false),
        RowMode::Recession { normalization } => (None, normalization, true),
    };
    if normalization.is_some_and(|values| values.len() != assets) {
        return Err(invalid(
            "recession normalization width differs from NumAssets",
        ));
    }
    let user_count = authored.map_or(0, linear::Rows::rows);
    let budget_count = budget_rows.iter().flatten().count();
    let nrows = user_count
        .checked_add(budget_count)
        .and_then(|count| count.checked_add(usize::from(normalization.is_some())))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let columns = assets
        .checked_add(usize::from(cash_coefficient.is_some()))
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let has_cash_entry = cash_coefficient.is_some_and(|coefficient| coefficient != 0.);
    let budget_capacity = assets
        .checked_add(usize::from(has_cash_entry))
        .and_then(|count| count.checked_mul(budget_count))
        .and_then(|count| count.checked_add(normalization.map_or(0, <[f64]>::len)))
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
    b.extend(
        budget_rows
            .iter()
            .flatten()
            .map(|&(_, rhs)| if homogeneous { 0. } else { rhs }),
    );
    if normalization.is_some() {
        b.push(1.);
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
        for (row, &(coefficient, _)) in budget_rows.iter().flatten().enumerate() {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                user_count + row,
                coefficient,
                work.runtime,
            )?;
        }
        if let Some(normalization) = normalization {
            push_coefficient(
                &mut indices,
                &mut coefficients,
                user_count + budget_count,
                normalization[column],
                work.runtime,
            )?;
        }
        pointers.push(coefficients.len());
        if column % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
        }
    }
    work.completed(assets % Work::CHUNK).await?;
    if let Some(cash) = cash_coefficient {
        if has_cash_entry {
            for row in user_count..nrows {
                push_coefficient(&mut indices, &mut coefficients, row, cash, work.runtime)?;
            }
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
    work: &mut Work<'_>,
) -> BuiltinResult<CscMatrix<f64>> {
    let pointers = n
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
    Ok(CscMatrix::new(n, n, pointers, indices, coefficients))
}
