//! Exact shared covariance admission for measurements and frontier solves.

use super::*;
use crate::builtins::math::optim::quadprog;
use clarabel::algebra::CscMatrix;
use runmat_value::ExactHostNumericAllocationError;

pub(super) fn nonconvex() -> RuntimeError {
    crate::build_runtime_error("Portfolio frontier: AssetCovar is not positive semidefinite")
        .with_identifier("RunMat:Portfolio:Nonconvex")
        .with_builtin("Portfolio")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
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
    let valid = quadprog::certify_covariance(&upper, &mut work.cooperation).await?;
    work.check()?;
    if !valid {
        return Err(nonconvex());
    }
    Ok(())
}

pub(super) fn push_coefficient(
    indices: &mut Vec<usize>,
    coefficients: &mut Vec<f64>,
    row: usize,
    coefficient: f64,
    runtime: &RuntimeContext,
) -> BuiltinResult<()> {
    if coefficient != 0. {
        let reserve = |_| {
            allocation(
                runtime,
                ExactHostNumericAllocationError::AllocationFailed.into(),
            )
        };
        indices.try_reserve(1).map_err(reserve)?;
        coefficients.try_reserve(1).map_err(reserve)?;
        indices.push(row);
        coefficients.push(coefficient);
    }
    Ok(())
}

pub(super) async fn covariance_upper(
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
    let mut pointers = runmat_value::exact_capacity_vec(pointers)
        .map_err(|source| allocation(work.runtime, source.into()))?;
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
