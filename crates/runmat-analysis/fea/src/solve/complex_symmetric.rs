//! Direct solve of large sparse complex-symmetric systems (A = Aᵀ, not Hermitian), such as
//! driven Maxwell operators.
//!
//! The matrix is scaled to a unit diagonal and factored as L D Lᵀ
//! (`runmat_sparse_solvers::direct::multifrontal`). Pivoting stays inside the fronts, so
//! every solution is refined and certified on the original operator.
use super::scaled_factor::{FactorCounts, KeptAnalysis, MixedFactor};
use super::sparse_direct::{
    certified_residual, complex_rhs, ComplexDirectSolution, SparseDirectError,
};
use runmat_sparse_solvers::error::SolverError;
use runmat_sparse_solvers::{c64, CsrRef};

const REFINEMENT_STEPS: usize = 8;
/// Refinement from a single-precision factor gains fewer digits per step. It goes on while
/// each step halves the residual; a step costs a few percent of another factorization.
const SINGLE_PRECISION_REFINEMENT_STEPS: usize = 40;
const REFINEMENT_TARGET: f64 = 1e-13;
/// Residual that refinement from a single-precision factor must reach; the matrix is factored
/// in double precision otherwise.
const SINGLE_PRECISION_RESIDUAL: f64 = 1e-12;
/// Largest accepted |a_ij − a_ji| relative to the largest entry.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// Solutions of one system and the memory its solve needed.
#[derive(Debug)]
pub struct SystemSolution {
    pub columns: Vec<ComplexDirectSolution>,
    /// Largest iteration count over the columns; zero for a direct solve.
    pub iterations: usize,
    pub factors: FactorCounts,
    /// Upper bound of the bytes the solve held besides the matrix and the right-hand sides.
    pub working_bytes: u64,
}

/// Precision of the factors of a direct solve. Refinement runs in double precision and to the
/// same residual in both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorPrecision {
    /// Single precision when it is accurate enough to refine from.
    Mixed,
    Double,
}

/// Factor one complex-symmetric system and solve it for every column. The caller decides
/// from `relative_residual` whether a solution is acceptable.
pub fn solve_complex_symmetric_columns(
    matrix: CsrRef<'_, c64>,
    columns: &[Vec<(f64, f64)>],
    precision: FactorPrecision,
    kept: &KeptAnalysis,
) -> Result<SystemSolution, SparseDirectError> {
    let dimension = matrix.nrows();
    if columns.is_empty() || dimension == 0 {
        return Err(SparseDirectError::Invalid(
            "multi-column solve needs a nonempty system and at least one column".into(),
        ));
    }
    check_symmetry(matrix)?;
    let rhs = columns
        .iter()
        .map(|column| complex_rhs(dimension, column))
        .collect::<Result<Vec<_>, _>>()?;
    let failed = |error: SolverError| SparseDirectError::Factorization(error.to_string());
    let plan = super::shared_sparse::ambient_plan();
    super::shared_sparse::with_plan(plan, || {
        let mut factor = match precision {
            FactorPrecision::Mixed => MixedFactor::new(matrix, kept),
            FactorPrecision::Double => MixedFactor::double(matrix, kept),
        }
        .map_err(failed)?;
        let refined = |factor: &MixedFactor| {
            let solve = |b: &Vec<c64>| refine(matrix, factor, b);
            rhs.iter().map(solve).collect::<Result<Vec<_>, _>>()
        };
        let mut columns = refined(&factor);
        let accurate = columns.as_ref().is_ok_and(|columns| {
            let mut residuals = columns.iter().map(|c| c.relative_residual);
            residuals.all(|r| r <= SINGLE_PRECISION_RESIDUAL)
        });
        if !accurate && !factor.is_double() {
            factor = factor.again_in_double(matrix, kept).map_err(failed)?;
            columns = refined(&factor);
        }
        Ok(SystemSolution {
            columns: columns?,
            iterations: 0,
            factors: factor.counts(),
            // The scaled values are a second copy of the matrix values.
            working_bytes: factor.bytes()
                + factor.working_bytes()
                + std::mem::size_of_val(matrix.values()) as u64,
        })
    })
}

/// Solve A x = b with a factor of A and iterative refinement on A itself.
fn refine(
    matrix: CsrRef<'_, c64>,
    factor: &MixedFactor,
    b: &[c64],
) -> Result<ComplexDirectSolution, SparseDirectError> {
    let mut x = vec![c64::new(0.0, 0.0); b.len()];
    let mut correction = b.to_vec();
    let mut best = f64::INFINITY;
    let mut steps = 0;
    let most = if factor.is_double() {
        REFINEMENT_STEPS
    } else {
        SINGLE_PRECISION_REFINEMENT_STEPS
    };
    loop {
        let step = factor
            .solve(&correction)
            .map_err(|error| SparseDirectError::Factorization(error.to_string()))?;
        let next: Vec<c64> = x.iter().zip(step).map(|(x, d)| x + d).collect();
        let residual = certified_residual(matrix, b, &next);
        if !residual.is_finite() && best.is_infinite() {
            return Err(SparseDirectError::Breakdown);
        }
        if residual >= best || !residual.is_finite() {
            break;
        }
        let stalled = residual > 0.5 * best;
        best = residual;
        x = next;
        if best <= REFINEMENT_TARGET || stalled || steps == most {
            break;
        }
        steps += 1;
        matrix.residual(&x, b, &mut correction);
    }
    Ok(ComplexDirectSolution {
        solution: x.into_iter().map(|z| (z.re, z.im)).collect(),
        relative_residual: best,
        refinement_relative_residual: best,
        refinement_steps: steps,
    })
}

/// Compare A with Aᵀ by value. An entry stored on one side only counts as a zero on the
/// other: assembly drops exact zeros, and rounding can make one of a pair vanish.
fn check_symmetry(view: CsrRef<'_, c64>) -> Result<(), SparseDirectError> {
    let zero = c64::new(0.0, 0.0);
    let largest = view.values().iter().map(|v| v.norm()).fold(0.0, f64::max);
    let allowed = SYMMETRY_TOLERANCE * largest;
    let transpose = view.transpose(false);
    let symmetric = (0..view.nrows()).all(|row| {
        let (columns, values) = view.row(row);
        let (mirror_columns, mirror_values) = transpose.as_ref().row(row);
        let (mut i, mut j) = (0, 0);
        while i < columns.len() || j < mirror_columns.len() {
            let a = columns.get(i).copied().unwrap_or(usize::MAX);
            let b = mirror_columns.get(j).copied().unwrap_or(usize::MAX);
            let left = if a <= b { values[i] } else { zero };
            let right = if b <= a { mirror_values[j] } else { zero };
            if (left - right).norm() > allowed {
                return false;
            }
            i += usize::from(a <= b);
            j += usize::from(b <= a);
        }
        true
    });
    if symmetric {
        Ok(())
    } else {
        Err(SparseDirectError::Invalid(
            "the complex-symmetric solve was given an unsymmetric matrix".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::sparse_direct::{complex_operator, ComplexEntry};
    use super::*;

    fn solve(
        n: usize,
        entries: &[ComplexEntry],
        columns: &[Vec<(f64, f64)>],
    ) -> Result<Vec<ComplexDirectSolution>, SparseDirectError> {
        let matrix = complex_operator(n, entries)?;
        solve_complex_symmetric_columns(
            matrix.as_ref(),
            columns,
            FactorPrecision::Double,
            &KeptAnalysis::default(),
        )
        .map(|s| s.columns)
    }

    /// 3D Helmholtz-like grid operator with loss: indefinite and complex symmetric.
    fn grid(n: usize) -> (usize, Vec<ComplexEntry>) {
        let id = |i: usize, j: usize, k: usize| i + n * (j + n * k);
        let mut entries = Vec::new();
        let mut push = |row, column, real, imaginary| {
            entries.push(ComplexEntry {
                row,
                column,
                real,
                imaginary,
            })
        };
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let a = id(i, j, k);
                    push(a, a, 6.0 - 2.7, 0.3 * ((i + j) % 3) as f64);
                    for (b, inside) in [
                        (id(i + 1, j, k), i + 1 < n),
                        (id(i, j + 1, k), j + 1 < n),
                        (id(i, j, k + 1), k + 1 < n),
                    ] {
                        if inside {
                            push(a, b, -1.0, 0.05);
                            push(b, a, -1.0, 0.05);
                        }
                    }
                }
            }
        }
        (n * n * n, entries)
    }

    #[test]
    fn indefinite_grid_agrees_with_the_general_lu() {
        let (n, entries) = grid(9);
        let columns: Vec<Vec<(f64, f64)>> = (0..2)
            .map(|c| {
                (0..n)
                    .map(|i| (((i * 7 + c) % 11) as f64 - 5.0, ((i + c) % 3) as f64))
                    .collect()
            })
            .collect();
        let symmetric = solve(n, &entries, &columns).unwrap();
        for (a, rhs) in symmetric.iter().zip(&columns) {
            let b = super::super::sparse_direct::solve_complex(
                n,
                &entries,
                rhs,
                runmat_sparse_solvers::direct::DirectWorkspacePolicy::BackendManaged,
            )
            .unwrap();
            assert!(a.relative_residual < 1e-12, "{}", a.relative_residual);
            for (x, y) in a.solution.iter().zip(&b.solution) {
                assert!((x.0 - y.0).abs() < 1e-9 && (x.1 - y.1).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a_rounding_residue_stored_on_one_side_is_accepted() {
        let (n, mut entries) = grid(4);
        entries.push(ComplexEntry {
            row: 0,
            column: n - 1,
            real: 1e-18,
            imaginary: 0.0,
        });
        let solved = solve(n, &entries, &[vec![(1.0, 0.0); n]]).unwrap();
        assert!(solved[0].relative_residual < 1e-12);
    }

    #[test]
    fn unsymmetric_values_are_rejected() {
        let (n, mut entries) = grid(3);
        entries[1].real += 1e-3;
        let error = solve(n, &entries, &[vec![(1.0, 0.0); n]]);
        assert!(matches!(error, Err(SparseDirectError::Invalid(_))));
    }

    #[test]
    fn a_kept_analysis_serves_equal_and_smaller_patterns_only() {
        let (n, entries) = grid(6);
        let kept = KeptAnalysis::default();
        let rhs = vec![(1.0, 0.5); n];
        let solve_kept = |entries: &[ComplexEntry]| {
            let matrix = complex_operator(n, entries).unwrap();
            let solved = solve_complex_symmetric_columns(
                matrix.as_ref(),
                std::slice::from_ref(&rhs),
                FactorPrecision::Mixed,
                &kept,
            )
            .unwrap();
            let fresh = solve(n, entries, std::slice::from_ref(&rhs)).unwrap();
            for (a, b) in solved.columns[0].solution.iter().zip(&fresh[0].solution) {
                assert!((a.0 - b.0).abs() < 1e-10 && (a.1 - b.1).abs() < 1e-10);
            }
        };
        solve_kept(&entries);
        let mut shifted = entries.clone();
        for entry in &mut shifted {
            if entry.row == entry.column {
                entry.real += 0.4;
            }
        }
        solve_kept(&shifted);
        assert_eq!(kept.runs(), 1);
        for (row, column) in [(0, n - 1), (n - 1, 0)] {
            shifted.push(ComplexEntry {
                row,
                column,
                real: 0.3,
                imaginary: 0.0,
            });
        }
        solve_kept(&shifted);
        assert_eq!(kept.runs(), 2);
        solve_kept(&entries);
        assert_eq!(kept.runs(), 2);
    }

    /// Refinement from single-precision factors ends at the residual of double precision, and
    /// a matrix it cannot handle is factored in double precision.
    #[test]
    fn mixed_precision_reaches_the_double_precision_residual() {
        let (n, entries) = grid(8);
        let mut stiff = entries.clone();
        // A ring that only a shift of 1e-7 ties down.
        for i in 0..n {
            let j = (i + 1) % n;
            for (row, column, real) in [
                (n + i, n + i, 2.0 - 1e-7),
                (n + i, n + j, -1.0),
                (n + j, n + i, -1.0),
            ] {
                stiff.push(ComplexEntry {
                    row,
                    column,
                    real,
                    imaginary: 0.0,
                });
            }
        }
        for (dimension, entries, double) in [(n, &entries, false), (2 * n, &stiff, true)] {
            let matrix = complex_operator(dimension, entries).unwrap();
            let rhs = vec![vec![(1.0, 0.5); dimension]];
            let solve = |precision| {
                let kept = KeptAnalysis::default();
                let solved =
                    solve_complex_symmetric_columns(matrix.as_ref(), &rhs, precision, &kept);
                solved.unwrap()
            };
            let mixed = solve(FactorPrecision::Mixed);
            let reference = solve(FactorPrecision::Double);
            assert!(mixed.columns[0].relative_residual <= SINGLE_PRECISION_RESIDUAL);
            assert_eq!(mixed.working_bytes == reference.working_bytes, double);
            let size = |z: &(f64, f64)| z.0.hypot(z.1);
            let largest = reference.columns[0]
                .solution
                .iter()
                .map(size)
                .fold(0.0, f64::max);
            let pairs = mixed.columns[0]
                .solution
                .iter()
                .zip(&reference.columns[0].solution);
            for (a, b) in pairs {
                assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-8 * largest);
            }
        }
    }
}
