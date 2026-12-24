//! Direct solve of large sparse complex-symmetric systems (A = Aᵀ, not Hermitian), such as
//! driven Maxwell operators.
//!
//! The matrix is scaled to a unit diagonal and factored as L D Lᵀ
//! (`runmat_sparse_solvers::direct::multifrontal`). Pivoting stays inside the fronts, so
//! every solution is refined and certified on the original operator.
pub use super::scaled_factor::FactorPrecision;
use super::scaled_factor::{FactorCounts, KeptAnalysis, MixedFactor};
use super::sparse_direct::{
    certified_residual, complex_rhs, ComplexDirectSolution, SparseDirectError,
};
use runmat_sparse_solvers::error::{SolverError, SolverResult};
use runmat_sparse_solvers::{c64, CsrRef};

const REFINEMENT_STEPS: usize = 8;
/// Refinement from a single-precision factor gains fewer digits per step. It goes on while
/// each step halves the residual; a step costs a few percent of another factorization.
const SINGLE_PRECISION_REFINEMENT_STEPS: usize = 40;
const REFINEMENT_TARGET: f64 = 1e-13;
/// Residual that refinement from a single-precision factor must reach; the matrix is factored
/// in double precision otherwise.
pub const SINGLE_PRECISION_RESIDUAL: f64 = 1e-12;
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

/// Factor one complex-symmetric system and solve it for every column. The caller decides
/// from `relative_residual` whether a solution is acceptable.
///
/// A solution from a single-precision factor has a residual of at most 1e-12; the matrix is
/// factored again in double precision otherwise. Double precision runs only within `limit_bytes`, against the estimate of `KeptAnalysis::peak_bytes`.
pub fn solve_complex_symmetric_columns(
    matrix: CsrRef<'_, c64>,
    columns: &[Vec<(f64, f64)>],
    precision: FactorPrecision,
    kept: &KeptAnalysis,
    limit_bytes: u64,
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
    let failed = |error: SolverError| match error {
        SolverError::OutOfMemory { bytes } => SparseDirectError::OutOfMemory {
            needed_bytes: bytes,
        },
        SolverError::OverBudget { required, .. } => SparseDirectError::OutOfMemory {
            needed_bytes: required,
        },
        error => SparseDirectError::Factorization(error.to_string()),
    };
    let plan = super::shared_sparse::ambient_plan();
    super::shared_sparse::with_plan(plan, || {
        let mut factor = match precision {
            FactorPrecision::Mixed => MixedFactor::for_refinement(matrix, kept, limit_bytes),
            FactorPrecision::Double => MixedFactor::double(matrix, kept, limit_bytes),
        }
        .map_err(failed)?;
        let refined = |factor: &MixedFactor| {
            let most = match factor.is_double() {
                true => REFINEMENT_STEPS,
                false => SINGLE_PRECISION_REFINEMENT_STEPS,
            };
            let solve = |b: &Vec<c64>| refine(matrix, |r| factor.solve(r), most, b);
            rhs.iter().map(solve).collect::<Result<Vec<_>, _>>()
        };
        let mut columns = refined(&factor);
        let accurate = columns.as_ref().is_ok_and(|columns| {
            let mut residuals = columns.iter().map(|c| c.relative_residual);
            residuals.all(|r| r <= SINGLE_PRECISION_RESIDUAL)
        });
        if !accurate && !factor.is_double() {
            factor = factor
                .again_in_double(matrix, kept, limit_bytes)
                .map_err(failed)?;
            columns = refined(&factor);
        }
        Ok(SystemSolution {
            columns: columns?,
            iterations: 0,
            factors: factor.counts(),
            working_bytes: factor.peak_bytes(matrix),
        })
    })
}

/// Solve A x = b with an approximate `solve` for A and at most `most` steps of iterative
/// refinement on A itself. Refinement ends at the target residual, when the residual grows,
/// or when a step does not halve it. Every residual is b − A x of the original matrix, not of
/// the scaled one that was factored, and is summed in double precision with compensation
/// (`certified_residual`), whatever the precision of the factor. The solution with the smallest residual is returned with
/// that residual, which the caller has to check.
fn refine(
    matrix: CsrRef<'_, c64>,
    solve: impl Fn(&[c64]) -> SolverResult<Vec<c64>>,
    most: usize,
    b: &[c64],
) -> Result<ComplexDirectSolution, SparseDirectError> {
    let mut x = vec![c64::new(0.0, 0.0); b.len()];
    let mut correction = b.to_vec();
    let mut best = f64::INFINITY;
    let mut steps = 0;
    loop {
        let step = solve(&correction)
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
            u64::MAX,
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
                u64::MAX,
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
                let solved = solve_complex_symmetric_columns(
                    matrix.as_ref(),
                    &rhs,
                    precision,
                    &kept,
                    u64::MAX,
                );
                solved.unwrap()
            };
            // Double precision after a failed trial has to fit the limit.
            let tight = solve_complex_symmetric_columns(
                matrix.as_ref(),
                &rhs,
                FactorPrecision::Mixed,
                &KeptAnalysis::default(),
                1,
            );
            assert_eq!(
                matches!(tight, Err(SparseDirectError::OutOfMemory { needed_bytes }) if needed_bytes > 1),
                double
            );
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

    /// Refinement with a solve that is off by the factor `scale` leaves |1 − scale| of the
    /// residual at each step.
    fn refine_scaled(scale: f64, most: usize) -> ComplexDirectSolution {
        let (n, entries) = grid(6);
        let matrix = complex_operator(n, &entries).unwrap();
        let factor =
            MixedFactor::double(matrix.as_ref(), &KeptAnalysis::default(), u64::MAX).unwrap();
        let solve = |r: &[c64]| Ok(factor.solve(r)?.iter().map(|x| x * scale).collect());
        let b: Vec<c64> = (0..n).map(|i| c64::new(1.0, (i % 3) as f64)).collect();
        refine(matrix.as_ref(), solve, most, &b).unwrap()
    }

    #[test]
    fn refinement_stops_at_the_target_or_when_it_no_longer_gains() {
        // A tenth of the residual is left each time: 1e-13 after about 13 solves.
        let converged = refine_scaled(0.9, 40);
        assert!(converged.relative_residual <= SINGLE_PRECISION_RESIDUAL);
        assert!((11..=14).contains(&converged.refinement_steps));
        // The residual grows by a half: the first solution is kept, with its true residual.
        let growing = refine_scaled(2.5, 40);
        assert_eq!(growing.refinement_steps, 1);
        assert!((growing.relative_residual - 1.5).abs() < 1e-9);
        // Each step leaves 0.7 of the residual: too slow, so the second solve ends it.
        let stalled = refine_scaled(0.3, 40);
        assert_eq!(stalled.refinement_steps, 1);
        assert!((stalled.relative_residual - 0.49).abs() < 1e-9);
        // Still converging when the steps run out.
        let short = refine_scaled(0.9, 3);
        assert_eq!(short.refinement_steps, 3);
        assert!(short.relative_residual > SINGLE_PRECISION_RESIDUAL);
    }

    /// The matrix at the rounding floor: its residual cannot reach the target of 1e-13, and
    /// refinement ends there with a result inside the accepted 1e-12.
    #[test]
    fn refinement_ends_at_the_rounding_floor() {
        let (n, entries) = ring(400, 3e-4);
        let matrix = complex_operator(n, &entries).unwrap();
        let b: Vec<(f64, f64)> = (0..n).map(|i| (1.0 + (i % 7) as f64, 0.5)).collect();
        let solved = solve_complex_symmetric_columns(
            matrix.as_ref(),
            &[b],
            FactorPrecision::Mixed,
            &KeptAnalysis::default(),
            u64::MAX,
        )
        .unwrap();
        let column = &solved.columns[0];
        assert_eq!(solved.factors.single, 1);
        assert!(column.relative_residual > REFINEMENT_TARGET);
        assert!(column.relative_residual <= SINGLE_PRECISION_RESIDUAL);
        assert!(column.refinement_steps < SINGLE_PRECISION_REFINEMENT_STEPS);
    }

    /// A closed ring of springs that only a small shift ties down.
    fn ring(n: usize, shift: f64) -> (usize, Vec<ComplexEntry>) {
        let mut entries = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            for (row, column, real) in [(i, i, 2.0 - shift), (i, j, -1.0), (j, i, -1.0)] {
                entries.push(ComplexEntry {
                    row,
                    column,
                    real,
                    imaginary: 0.0,
                });
            }
        }
        (n, entries)
    }

    /// Whichever way the precision was guessed, a result from single precision meets 1e-12, and
    /// any other is exactly the one of double precision: a stalled solution is not returned.
    #[test]
    fn a_wrong_guess_of_the_precision_costs_time_only() {
        let (mut accepted, mut stalled) = (0, 0);
        for shift in [1e-1, 1e-3, 1e-5, 1e-6, 3e-7, 1e-7, 3e-8, 1e-8] {
            let (n, entries) = ring(400, shift);
            let matrix = complex_operator(n, &entries).unwrap();
            let matrix = matrix.as_ref();
            let rhs = vec![(0..n).map(|i| ((i % 5) as f64, 1.0)).collect::<Vec<_>>()];
            let solve = |precision| {
                let kept = KeptAnalysis::default();
                solve_complex_symmetric_columns(matrix, &rhs, precision, &kept, u64::MAX).unwrap()
            };
            let double = solve(FactorPrecision::Double);
            let counts = |solved: &SystemSolution| {
                let f = solved.factors;
                (f.single, f.double, f.rejected)
            };
            assert_eq!(counts(&double), (0, 1, 0));
            let mixed = solve(FactorPrecision::Mixed);
            if counts(&mixed) == (1, 0, 0) {
                let residual = mixed.columns[0].relative_residual;
                assert!(residual <= SINGLE_PRECISION_RESIDUAL);
                accepted += 1;
            } else {
                assert_eq!(counts(&mixed), (0, 1, 1));
                assert_eq!(mixed.columns, double.columns);
                stalled += 1;
            }
        }
        // Both ways through were taken.
        assert!(accepted > 0 && stalled > 0);
    }

    /// ‖b − A x‖/‖b‖ from the triplets the matrix was made of, in double precision.
    fn independent_residual(
        n: usize,
        entries: &[ComplexEntry],
        x: &[(f64, f64)],
        b: &[c64],
    ) -> f64 {
        let mut r = b.to_vec();
        for e in entries {
            let (re, im) = x[e.column];
            r[e.row] -= c64::new(e.real, e.imaginary) * c64::new(re, im);
        }
        assert_eq!(r.len(), n);
        let norm = |v: &[c64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        norm(&r) / norm(b)
    }

    /// The reported residual is the one of the original matrix in double precision. The
    /// unknowns differ in size by 1e8, so the residual of the scaled matrix is another
    /// number, and one from single-precision values could not get below about 1e-8.
    #[test]
    fn the_reported_residual_is_of_the_original_matrix_in_double_precision() {
        let (n, mut entries) = grid(6);
        let size = |i: usize| 10_f64.powf((i % 9) as f64 - 4.0) * (1.0 + 1e-3 * i as f64);
        for e in &mut entries {
            let scale = size(e.row) * size(e.column);
            (e.real, e.imaginary) = (e.real * scale, e.imaginary * scale);
        }
        let matrix = complex_operator(n, &entries).unwrap();
        let matrix = matrix.as_ref();
        let b: Vec<c64> = (0..n)
            .map(|i| c64::new(1.0 + i as f64, 0.5) * size(i))
            .collect();
        let factor = MixedFactor::for_refinement(matrix, &KeptAnalysis::default(), u64::MAX);
        let factor = factor.unwrap();
        assert!(!factor.is_double());
        let solved = refine(matrix, |r| factor.solve(r), 40, &b).unwrap();
        assert!(solved.relative_residual <= SINGLE_PRECISION_RESIDUAL);
        let independent = independent_residual(n, &entries, &solved.solution, &b);
        assert!(independent <= SINGLE_PRECISION_RESIDUAL, "{independent:e}");

        // A solve that is 10 % off in one unknown of small scale, stopped at once: far from
        // rounding, both numbers have to agree closely.
        let off = |r: &[c64]| {
            let mut x = factor.solve(r)?;
            x[0] *= 1.1;
            Ok(x)
        };
        let solved = refine(matrix, off, 0, &b).unwrap();
        let independent = independent_residual(n, &entries, &solved.solution, &b);
        let ratio = solved.relative_residual / independent;
        assert!((ratio - 1.0).abs() < 1e-3, "{ratio}");
        let scaled = {
            let scale = |i: usize| factor_scale(matrix, i);
            let mut r = b.clone();
            for e in &entries {
                let (re, im) = solved.solution[e.column];
                r[e.row] -= c64::new(e.real, e.imaginary) * c64::new(re, im);
            }
            let norm = |v: &[c64]| {
                let parts = v.iter().enumerate();
                parts
                    .map(|(i, z)| (z * scale(i)).norm_sqr())
                    .sum::<f64>()
                    .sqrt()
            };
            norm(&r) / norm(&b)
        };
        let apart = scaled / independent;
        assert!(
            !(0.5..2.0).contains(&apart),
            "the case cannot tell the two apart: {apart}"
        );
    }

    fn factor_scale(matrix: CsrRef<'_, c64>, row: usize) -> f64 {
        matrix.get(row, row).norm().sqrt().recip()
    }

    /// The smallest eigenvalue is 1e-9 of the largest, below what single precision resolves.
    #[test]
    fn a_nearly_singular_matrix_ends_in_double_precision() {
        let (n, entries) = ring(400, 4e-9);
        let matrix = complex_operator(n, &entries).unwrap();
        let matrix = matrix.as_ref();
        // The constant vector is the nearly singular direction.
        let exact: Vec<c64> = (0..n).map(|i| c64::new(1.0, (i % 4) as f64)).collect();
        let mut b = vec![c64::new(0.0, 0.0); n];
        matrix.spmv(&exact, &mut b);
        let error = |x: &[(f64, f64)]| {
            let off = x
                .iter()
                .zip(&exact)
                .map(|(x, v)| (c64::new(x.0, x.1) - v).norm());
            off.fold(0.0, f64::max)
        };

        let kept = KeptAnalysis::default();
        let single = MixedFactor::for_refinement(matrix, &kept, u64::MAX).unwrap();
        assert!(!single.is_double());
        let most = SINGLE_PRECISION_REFINEMENT_STEPS;
        let stalled = refine(matrix, |r| single.solve(r), most, &b).unwrap();
        assert!(stalled.relative_residual > SINGLE_PRECISION_RESIDUAL);
        assert!(stalled.refinement_steps < most);

        let columns = [b.iter().map(|z| (z.re, z.im)).collect::<Vec<_>>()];
        let precision = FactorPrecision::Mixed;
        let solved =
            solve_complex_symmetric_columns(matrix, &columns, precision, &kept, u64::MAX).unwrap();
        assert_eq!((solved.factors.double, solved.factors.rejected), (1, 1));
        let (good, bad) = (error(&solved.columns[0].solution), error(&stalled.solution));
        assert!(good < 1e-5 && good < 1e-2 * bad, "{good:e} against {bad:e}");
    }
}
