//! The one linear-solver boundary of the full-wave solver. Assembly hands over the matrix
//! and one right-hand side per port; recovery receives the solutions. The direct solver is
//! the reference; the iterative one (`solve::complex_schwarz` on the blocks of `decompose`)
//! takes over when the factors of the whole matrix do not fit the memory (`method`), or when
//! the direct solver fails.
use super::method::{usable, LinearSolver, MethodChoice, MethodReason, PointMemory};
use super::operator::{Operator, Pattern};
use super::precision::single_precision_fits;
use super::{c64, decompose, FullWaveError, FullWaveProblem, LinearMethod};
use crate::solve::complex_schwarz::{
    solve_complex_schwarz_columns, SchwarzAnalyses, SchwarzLayout,
};
use crate::solve::complex_symmetric::SystemSolution;
use crate::solve::complex_symmetric::{solve_complex_symmetric_columns, FactorPrecision};
use crate::solve::scaled_factor::{FactorCounts, KeptAnalysis};
use crate::solve::sparse_direct::SparseDirectError;
use runmat_sparse_solvers::error::SolverError;
use std::sync::{Arc, OnceLock};

/// Accepted relative residual ‖Ax − b‖/‖b‖ of each port solve.
pub(super) const RESIDUAL_TARGET: f64 = 1e-8;

/// What the frequencies of one problem share: the sparsity pattern of the matrix, the
/// elimination orders of the factorizations and the blocks of the preconditioner. The first
/// frequency fills it.
#[derive(Default)]
pub(super) struct Reuse {
    pub pattern: OnceLock<Arc<Pattern>>,
    direct: OnceLock<KeptAnalysis>,
    /// The solver of the first frequency that `LinearMethod::Auto` chose for.
    choice: OnceLock<MethodChoice>,
    blocks: OnceLock<(SchwarzLayout, SchwarzAnalyses)>,
}

#[cfg(test)]
impl Reuse {
    /// Symbolic analyses run so far.
    pub fn analyses(&self) -> usize {
        self.direct.get().map_or(0, KeptAnalysis::runs)
            + self.blocks.get().map_or(0, |(_, kept)| kept.runs())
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
    pub choice: MethodChoice,
    pub worst_relative_residual: f64,
    /// Iterations of the slowest column; zero for the direct solver.
    pub iterations: usize,
    /// Refinement steps of the column that took most; zero for the iterative solver.
    pub refinement_steps: usize,
    pub factors: FactorCounts,
    /// Upper bound of the bytes held by the matrix values and their solve.
    pub working_bytes: u64,
}

fn worst_residual(solved: &SystemSolution) -> f64 {
    let residuals = solved.columns.iter().map(|s| s.relative_residual);
    residuals.fold(0.0, |a, b| {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    })
}

/// Why the result of a direct solve cannot be used, or `None` when it can.
fn direct_failure(direct: &Result<SystemSolution, SparseDirectError>) -> Option<MethodReason> {
    match direct {
        Ok(solved) => {
            let relative_residual = worst_residual(solved);
            let accepted = relative_residual <= RESIDUAL_TARGET;
            (!accepted).then_some(MethodReason::DirectInaccurate { relative_residual })
        }
        Err(SparseDirectError::OutOfMemory { needed_bytes }) => {
            Some(MethodReason::DirectOutOfMemory {
                needed_bytes: *needed_bytes,
            })
        }
        // The input is wrong for either solver.
        Err(SparseDirectError::Invalid(_)) => None,
        Err(SparseDirectError::Factorization(_) | SparseDirectError::Breakdown) => {
            Some(MethodReason::DirectFailed)
        }
    }
}

pub(super) fn solve_columns(
    problem: &FullWaveProblem,
    space: &super::space::WaveSpace,
    method: LinearMethod,
    operator: &Operator,
    columns: &[Vec<(f64, f64)>],
    reuse: &Reuse,
    memory: PointMemory,
) -> Result<LinearSolution, FullWaveError> {
    let matrix = operator.view();
    let dimension = matrix.nrows();
    if dimension == 0 {
        return Err(FullWaveError::InvalidInput(
            "every degree of freedom is eliminated".into(),
        ));
    }
    let failed = |error: SparseDirectError| FullWaveError::Solve(error.to_string());
    let precision = match method {
        LinearMethod::AutoMixedPrecision if single_precision_fits(problem, space, matrix) => {
            FactorPrecision::Mixed
        }
        _ => FactorPrecision::Double,
    };
    let free_bytes = || memory.free_bytes(operator.value_bytes());
    let mut choice = match method {
        LinearMethod::Direct => MethodChoice::requested(LinearSolver::Direct),
        // The order-1 space is its own coarse space, so an iteration would gain nothing.
        _ if space.order != 2 => MethodChoice {
            solver: LinearSolver::Direct,
            reason: MethodReason::FirstOrder,
        },
        LinearMethod::Iterative => MethodChoice::requested(LinearSolver::Iterative),
        LinearMethod::Auto | LinearMethod::AutoMixedPrecision => match reuse.choice.get() {
            Some(&choice) => choice,
            None => {
                let kept = KeptAnalysis::default();
                let choice = match kept.peak_bytes(matrix, precision) {
                    Ok(needed) => MethodChoice::by_memory(needed, free_bytes()),
                    Err(SolverError::Cancelled) => {
                        return Err(FullWaveError::Solve("cancelled".into()))
                    }
                    Err(_) => MethodChoice::iterative(MethodReason::DirectFailed),
                };
                // The elimination order of the whole matrix is large; only a direct solve
                // needs it.
                if choice.solver == LinearSolver::Direct {
                    let _ = reuse.direct.set(kept);
                }
                choice
            }
        },
    };
    let mut solved = None;
    if choice.solver == LinearSolver::Direct {
        let auto = matches!(
            method,
            LinearMethod::Auto | LinearMethod::AutoMixedPrecision
        );
        let may_fall_back = auto && space.order == 2;
        let limit_bytes = match may_fall_back {
            true => free_bytes().map_or(0, usable),
            false => u64::MAX,
        };
        let kept = reuse.direct.get_or_init(KeptAnalysis::default);
        let direct = solve_complex_symmetric_columns(matrix, columns, precision, kept, limit_bytes);
        match direct_failure(&direct) {
            Some(reason) if may_fall_back && !crate::is_fea_cancelled() => {
                choice = MethodChoice::iterative(reason);
                tracing::warn!("{choice}");
            }
            _ => solved = Some(direct.map_err(failed)?),
        }
    }
    let solved = match solved {
        Some(solved) => solved,
        None => {
            let (layout, analyses) = reuse.blocks.get_or_init(|| {
                let layout = decompose::schwarz_layout(problem, space, dimension);
                let analyses = SchwarzAnalyses::new(&layout);
                (layout, analyses)
            });
            solve_complex_schwarz_columns(matrix, columns, layout, analyses, RESIDUAL_TARGET)
                .map_err(failed)?
        }
    };
    let worst = worst_residual(&solved);
    if !worst.is_finite() || worst > RESIDUAL_TARGET {
        return Err(FullWaveError::Solve(format!(
            "relative residual {worst:e} exceeds {RESIDUAL_TARGET:e}"
        )));
    }
    let _ = reuse.choice.set(choice);
    Ok(LinearSolution {
        choice,
        worst_relative_residual: worst,
        iterations: solved.iterations,
        refinement_steps: solved
            .columns
            .iter()
            .map(|s| s.refinement_steps)
            .max()
            .unwrap_or(0),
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

#[cfg(test)]
mod tests {
    use super::super::tests::transmission_line::{frequency, line, End};
    use super::super::{on_cpu_pool, solve_on_space, FullWaveSolution};
    use super::*;
    use crate::solve::sparse_direct::ComplexDirectSolution;

    fn solve(order: usize, reuse: &Reuse, memory: PointMemory) -> FullWaveSolution {
        solve_at(frequency(), order, reuse, memory)
    }

    fn solve_at(
        frequency_hz: f64,
        order: usize,
        reuse: &Reuse,
        memory: PointMemory,
    ) -> FullWaveSolution {
        let problem = line(order, 12.0, 0.6, End::Absorbing);
        let space = super::super::space::WaveSpace::build(&problem).unwrap();
        let method = LinearMethod::AutoMixedPrecision;
        on_cpu_pool(|| solve_on_space(&problem, &space, frequency_hz, method, reuse, memory))
            .unwrap()
            .0
    }

    #[test]
    fn auto_chooses_by_memory_and_says_why() {
        let roomy = solve(2, &Reuse::default(), PointMemory::Lane(1 << 32));
        let d = &roomy.diagnostics;
        assert_eq!(d.method.solver, LinearSolver::Direct);
        assert!(matches!(d.method.reason, MethodReason::DirectFits { .. }));
        assert_eq!((d.iterations, d.method.notice()), (0, None));

        let tight = solve(2, &Reuse::default(), PointMemory::Lane(0));
        let d = &tight.diagnostics;
        assert_eq!(d.method.solver, LinearSolver::Iterative);
        assert!(matches!(
            d.method.reason,
            MethodReason::DirectTooLarge { needed_bytes, free_bytes: 0 } if needed_bytes > 0
        ));
        assert!(d.iterations > 0 && d.method.notice().is_none());
        assert!((tight.s[0][0] - roomy.s[0][0]).norm() < 1e-7);

        let first_order = solve(1, &Reuse::default(), PointMemory::Lane(0));
        let method = first_order.diagnostics.method;
        assert_eq!(method.solver, LinearSolver::Direct);
        assert_eq!(method.reason, MethodReason::FirstOrder);
    }

    /// The factor in double precision does not fit after the choice for the direct solver.
    #[test]
    fn a_direct_solver_out_of_memory_falls_back_with_a_notice() {
        let reuse = Reuse::default();
        let direct = MethodChoice::by_memory(1, Some(100));
        reuse.choice.set(direct).unwrap();
        // Far below the cell size, where the solve starts in double precision.
        let solved = solve_at(1e-3 * frequency(), 2, &reuse, PointMemory::Lane(0));
        let method = solved.diagnostics.method;
        assert_eq!(method.solver, LinearSolver::Iterative);
        assert!(method.notice().unwrap().contains("ran out of memory"));
        assert!(solved.diagnostics.worst_relative_residual <= RESIDUAL_TARGET);
    }

    #[test]
    fn a_direct_result_is_used_only_at_the_accepted_residual() {
        let result = |relative_residual| {
            Ok(SystemSolution {
                columns: vec![ComplexDirectSolution {
                    solution: vec![],
                    relative_residual,
                    refinement_relative_residual: relative_residual,
                    refinement_steps: 0,
                }],
                iterations: 0,
                factors: FactorCounts::default(),
                working_bytes: 0,
            })
        };
        assert_eq!(direct_failure(&result(1e-9)), None);
        assert_eq!(
            direct_failure(&result(1e-7)),
            Some(MethodReason::DirectInaccurate {
                relative_residual: 1e-7
            })
        );
        assert!(direct_failure(&result(f64::NAN)).is_some());
        assert_eq!(
            direct_failure(&Err(SparseDirectError::Breakdown)),
            Some(MethodReason::DirectFailed)
        );
        let invalid = Err(SparseDirectError::Invalid(String::new()));
        assert_eq!(direct_failure(&invalid), None);
    }
}
