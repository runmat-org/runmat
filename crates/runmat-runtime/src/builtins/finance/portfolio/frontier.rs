//! Minimum-risk endpoint of a continuous mean–variance Portfolio.
//!
//! The objective `w'Covar*w/2` has the same minimizers as variance and
//! retains the original binary64 covariance, including subnormal entries.
//! The generic QP owner validates the exact supplied model and certificates.

use super::*;
use crate::builtins::math::optim::quadprog::supplied::{self, Problem, Termination};
use clarabel::algebra::CscMatrix;
use runmat_value::ExactHostNumericAllocationError;

// The caller selects the documented Min endpoint. The Max and Both paths
// need an independently certified maximum-return endpoint.
pub(super) async fn minimum(
    runtime: &RuntimeContext,
    source: &Value,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 3]> {
    if !(1..=3).contains(&products) {
        return Err(invalid(
            "minimum frontier endpoint expects one to three results",
        ));
    }
    let mut work = Work::capture(runtime)?;
    // The existing QP workspace has no finite certificate. Refuse here,
    // before copying any supplied coefficient or starting the optimizer.
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "estimateFrontierLimits",
        "the selected QP solver requires an unbounded workspace",
    )?;
    work.cooperation.pin_allocation_epoch()?;
    let _roots =
        RootedValueLease::for_values_iterator_in_context(std::iter::once(source), runtime)?;
    work.check()?;
    let Value::Object(object) = source else {
        return Err(invalid("expected an authored Portfolio"));
    };
    let fields = authored_fields(object)?;
    let raw = |property: Property| fields[property as usize].expect("admitted authored fields");
    let count = asset_count(raw(Property::NumAssets))?
        .ok_or_else(|| invalid("minimum frontier endpoint requires NumAssets"))?;
    let covariance = retained_tensor(raw(Property::AssetCovar), [count, count])?
        .ok_or_else(|| invalid("minimum frontier endpoint requires AssetCovar"))?;
    let mean = retained_tensor(raw(Property::AssetMean), [count, 1])?
        .ok_or_else(|| invalid("minimum frontier endpoint requires AssetMean"))?;
    let initial = retained_tensor(raw(Property::InitPort), [count, 1])?;
    let lower = retained_tensor(raw(Property::LowerBound), [count, 1])?;
    let upper = retained_tensor(raw(Property::UpperBound), [count, 1])?;
    let budget_limit = |property: Property| -> BuiltinResult<Option<f64>> {
        Ok(optional_real(Some(raw(property)), property)?
            .map(|view| view.scalar_value(property))
            .transpose()?
            .filter(|value| value.is_finite()))
    };
    let lower_budget = budget_limit(Property::LowerBudget)?;
    let upper_budget = budget_limit(Property::UpperBudget)?;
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
    let lower = lower.map(doubles);
    let upper = upper.map(doubles);
    let Bounds { lb, ub, compact } =
        bounds(count, lower, upper, lower_budget, upper_budget, &mut work).await?;
    let equality = match (lower_budget, upper_budget) {
        (Some(lower), Some(upper)) if lower == upper => Some((1.0, lower)),
        _ => None,
    };
    let inequalities = if equality.is_some() {
        [None, None]
    } else {
        [
            lower_budget.map(|lower| (-1.0, -lower)),
            upper_budget.map(|upper| (1.0, upper)),
        ]
    };
    let (a_eq, b_eq) = sum_rows(count, [equality, None], &mut work).await?;
    let (a_ineq, b_ineq) = sum_rows(count, inequalities, &mut work).await?;
    let p = covariance_upper(count, doubles(covariance), &mut work).await?;
    let mut f = backing(count, runtime)?;
    for from in (0..count).step_by(Work::CHUNK) {
        let end = count.min(from.saturating_add(Work::CHUNK));
        f.resize(end, 0.0);
        work.completed(end - from).await?;
    }
    let problem = Problem {
        p,
        f,
        a_ineq,
        b_ineq,
        a_eq,
        b_eq,
        lb,
        ub,
    };
    work.check()?;
    let outcome = supplied::solve(problem, &mut work.cooperation).await?;
    work.check()?;
    let weights = match outcome {
        Termination::Optimal(_) if !compact => {
            return Err(failure(
                "UnboundedSet",
                "finite bounds or budgets must bound all asset weights",
            ));
        }
        Termination::Optimal(weights) if weights.len() == count => weights,
        Termination::Infeasible => {
            return Err(failure(
                "Infeasible",
                "the original portfolio constraints are infeasible",
            ));
        }
        Termination::Nonconvex => {
            return Err(failure(
                "Nonconvex",
                "AssetCovar is not positive semidefinite",
            ));
        }
        Termination::Unverified(message) => return Err(failure("Unverified", message)),
        Termination::Optimal(_) => {
            return Err(failure(
                "Unverified",
                "solver result does not match NumAssets",
            ));
        }
    };
    let initial = initial.map(doubles);
    let difference = |index: usize| weights[index] - initial.map_or(0., |values| values[index]);
    if products >= 2 {
        for from in (0..count).step_by(Work::CHUNK) {
            let end = count.min(from.saturating_add(Work::CHUNK));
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
            .tensor([count, 1], |index| {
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
    let weights = Tensor::new(weights, vec![count, 1])
        .map(Value::Tensor)
        .map_err(|_| failure("Unverified", "invalid minimum-risk result shape"))?;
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
            // Inconsistent authored bounds still go to the QP certificate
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

async fn sum_rows(
    columns: usize,
    rows: [Option<(f64, f64)>; 2],
    work: &mut Work<'_>,
) -> BuiltinResult<(CscMatrix<f64>, Vec<f64>)> {
    let nrows = rows.iter().flatten().count();
    let entries = columns
        .checked_mul(nrows)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let pointers = columns
        .checked_add(1)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let mut pointers = backing(pointers, work.runtime)?;
    let mut indices = backing(entries, work.runtime)?;
    let mut coefficients = backing(entries, work.runtime)?;
    let b = rows.iter().flatten().map(|&(_, rhs)| rhs).collect();
    pointers.push(0);
    for from in (0..columns).step_by(Work::CHUNK) {
        let end = columns.min(from.saturating_add(Work::CHUNK));
        for _ in from..end {
            for (row, &(coefficient, _)) in rows.iter().flatten().enumerate() {
                indices.push(row);
                coefficients.push(coefficient);
            }
            pointers.push(coefficients.len());
        }
        work.completed(end - from).await?;
    }
    Ok((
        CscMatrix::new(nrows, columns, pointers, indices, coefficients),
        b,
    ))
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
    let runtime = work.runtime;
    let reserve = |_| {
        allocation(
            runtime,
            ExactHostNumericAllocationError::AllocationFailed.into(),
        )
    };
    pointers.push(0);
    for (column, values) in covariance.chunks_exact(n).enumerate() {
        for (chunk, values) in values[..=column].chunks(Work::CHUNK).enumerate() {
            for (offset, &value) in values.iter().enumerate() {
                if value != 0.0 {
                    indices.try_reserve(1).map_err(reserve)?;
                    coefficients.try_reserve(1).map_err(reserve)?;
                    indices.push(chunk * Work::CHUNK + offset);
                    coefficients.push(value);
                }
            }
            work.completed(values.len()).await?;
        }
        pointers.push(coefficients.len());
    }
    Ok(CscMatrix::new(n, n, pointers, indices, coefficients))
}
