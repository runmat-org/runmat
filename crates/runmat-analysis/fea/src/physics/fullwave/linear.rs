//! The one linear-solver boundary of the full-wave solver. Assembly hands over triplets and
//! one right-hand side per port; recovery receives the solutions. The direct solver is the
//! reference; the iterative one (`solve::complex_schwarz` on the blocks of `decompose`)
//! takes over when the factors of the whole matrix become too large.
use super::{c64, decompose, FullWaveError, FullWaveProblem, LinearMethod};
use crate::solve::complex_schwarz::solve_complex_schwarz_columns;
use crate::solve::complex_symmetric::solve_complex_symmetric_columns;
use crate::solve::sparse_direct::{ComplexDirectSolution, ComplexEntry};

/// Accepted relative residual ‖Ax − b‖/‖b‖ of each port solve.
pub(super) const RESIDUAL_TARGET: f64 = 1e-8;

pub(super) struct LinearSolution {
    pub columns: Vec<Vec<c64>>,
    pub worst_relative_residual: f64,
    /// Iterations of the slowest column; zero for the direct solver.
    pub iterations: usize,
}

pub(super) fn solve_columns(
    problem: &FullWaveProblem,
    space: &super::space::WaveSpace,
    method: LinearMethod,
    dimension: usize,
    entries: &[ComplexEntry],
    columns: &[Vec<(f64, f64)>],
) -> Result<LinearSolution, FullWaveError> {
    if dimension == 0 {
        return Err(FullWaveError::InvalidInput(
            "every degree of freedom is eliminated".into(),
        ));
    }
    let failed = |error: crate::solve::sparse_direct::SparseDirectError| {
        FullWaveError::Solve(error.to_string())
    };
    // The order-1 space is its own coarse space, so an iteration would gain nothing.
    let iterative = space.order == 2
        && match method {
            LinearMethod::Auto => dimension > super::ITERATIVE_UNKNOWN_LIMIT,
            LinearMethod::Direct => false,
            LinearMethod::Iterative => true,
        };
    let (solved, iterations): (Vec<ComplexDirectSolution>, usize) = if iterative {
        let layout = decompose::schwarz_layout(problem, space, dimension);
        let solution =
            solve_complex_schwarz_columns(dimension, entries, columns, &layout, RESIDUAL_TARGET)
                .map_err(failed)?;
        (solution.columns, solution.iterations)
    } else {
        let solved =
            solve_complex_symmetric_columns(dimension, entries, columns).map_err(failed)?;
        (solved, 0)
    };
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
        iterations,
    })
}
