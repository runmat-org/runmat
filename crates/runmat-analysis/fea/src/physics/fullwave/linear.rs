//! The one linear-solver boundary of the full-wave solver. Assembly hands over the matrix
//! and one right-hand side per port; recovery receives the solutions. The direct solver is
//! the reference; the iterative one (`solve::complex_schwarz` on the blocks of `decompose`)
//! takes over when the factors of the whole matrix become too large.
use super::operator::{Operator, Pattern};
use super::precision::single_precision_fits;
use super::{c64, decompose, FullWaveError, FullWaveProblem, LinearMethod};
use crate::solve::complex_schwarz::{
    solve_complex_schwarz_columns, SchwarzAnalyses, SchwarzLayout,
};
use crate::solve::complex_symmetric::{solve_complex_symmetric_columns, FactorPrecision};
use crate::solve::scaled_factor::{FactorCounts, KeptAnalysis};
use std::sync::{Arc, OnceLock};

/// Accepted relative residual ‖Ax − b‖/‖b‖ of each port solve.
pub(super) const RESIDUAL_TARGET: f64 = 1e-8;

/// What the frequencies of one problem share: the sparsity pattern of the matrix, the
/// elimination orders of the factorizations and the blocks of the preconditioner. The first
/// frequency fills it.
#[derive(Default)]
pub(super) struct Reuse {
    pub pattern: OnceLock<Arc<Pattern>>,
    direct: KeptAnalysis,
    blocks: OnceLock<(SchwarzLayout, SchwarzAnalyses)>,
}

#[cfg(test)]
impl Reuse {
    /// Symbolic analyses run so far.
    pub fn analyses(&self) -> usize {
        self.direct.runs() + self.blocks.get().map_or(0, |(_, kept)| kept.runs())
    }

    /// Matrices factored per frequency.
    pub fn blocks(&self) -> usize {
        self.blocks.get().map_or(1, |(layout, _)| {
            1 + layout.subdomains.len() + usize::from(!layout.shell.is_empty())
        })
    }
}

pub(super) struct LinearSolution {
    pub columns: Vec<Vec<c64>>,
    pub worst_relative_residual: f64,
    /// Iterations of the slowest column; zero for the direct solver.
    pub iterations: usize,
    pub factors: FactorCounts,
    /// Upper bound of the bytes held by the matrix values and their solve.
    pub working_bytes: u64,
}

pub(super) fn solve_columns(
    problem: &FullWaveProblem,
    space: &super::space::WaveSpace,
    method: LinearMethod,
    operator: &Operator,
    columns: &[Vec<(f64, f64)>],
    reuse: &Reuse,
) -> Result<LinearSolution, FullWaveError> {
    let matrix = operator.view();
    let dimension = matrix.nrows();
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
    let solved = if iterative {
        let (layout, analyses) = reuse.blocks.get_or_init(|| {
            let layout = decompose::schwarz_layout(problem, space, dimension);
            let analyses = SchwarzAnalyses::new(&layout);
            (layout, analyses)
        });
        solve_complex_schwarz_columns(matrix, columns, layout, analyses, RESIDUAL_TARGET)
    } else {
        let precision = match method {
            LinearMethod::Auto if single_precision_fits(problem, space, matrix) => {
                FactorPrecision::Mixed
            }
            _ => FactorPrecision::Double,
        };
        solve_complex_symmetric_columns(matrix, columns, precision, &reuse.direct)
    }
    .map_err(failed)?;
    let worst = solved
        .columns
        .iter()
        .map(|s| s.relative_residual)
        .fold(0.0, f64::max);
    if !worst.is_finite() || worst > RESIDUAL_TARGET {
        return Err(FullWaveError::Solve(format!(
            "relative residual {worst:e} exceeds {RESIDUAL_TARGET:e}"
        )));
    }
    Ok(LinearSolution {
        worst_relative_residual: worst,
        iterations: solved.iterations,
        factors: solved.factors,
        working_bytes: solved.working_bytes + operator.value_bytes(),
        columns: solved
            .columns
            .into_iter()
            .map(|s| {
                s.solution
                    .into_iter()
                    .map(|(a, b)| c64::new(a, b))
                    .collect()
            })
            .collect(),
    })
}
