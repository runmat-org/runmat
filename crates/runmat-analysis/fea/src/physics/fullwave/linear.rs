//! The one linear-solver boundary of the full-wave solver. Assembly hands over triplets and
//! one right-hand side per port; recovery receives the solutions. An iterative or device
//! solver replaces this function without touching assembly or recovery.
use super::{c64, FullWaveError};
use crate::solve::sparse_direct::{self, ComplexEntry};
use runmat_sparse_solvers::direct::DirectWorkspacePolicy;

/// Accepted relative residual ‖Ax − b‖/‖b‖ of each port solve.
pub(super) const RESIDUAL_TARGET: f64 = 1e-8;

pub(super) struct LinearSolution {
    pub columns: Vec<Vec<c64>>,
    pub worst_relative_residual: f64,
}

pub(super) fn solve_columns(
    dimension: usize,
    entries: &[ComplexEntry],
    columns: &[Vec<(f64, f64)>],
) -> Result<LinearSolution, FullWaveError> {
    if dimension == 0 {
        return Err(FullWaveError::InvalidInput(
            "every degree of freedom is eliminated".into(),
        ));
    }
    let solved = sparse_direct::solve_complex_columns(
        dimension,
        entries,
        columns,
        DirectWorkspacePolicy::BackendManaged,
    )
    .map_err(|error| FullWaveError::Solve(error.to_string()))?;
    let worst = solved
        .iter()
        .map(|s| s.relative_residual)
        .fold(0.0, f64::max);
    if !worst.is_finite() || worst > RESIDUAL_TARGET {
        return Err(FullWaveError::Solve(format!(
            "relative residual {worst:e} exceeds {RESIDUAL_TARGET:e}"
        )));
    }
    Ok(LinearSolution {
        columns: solved
            .into_iter()
            .map(|s| {
                s.solution
                    .into_iter()
                    .map(|(a, b)| c64::new(a, b))
                    .collect()
            })
            .collect(),
        worst_relative_residual: worst,
    })
}
