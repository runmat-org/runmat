//! Direct solve of large sparse complex-symmetric systems (A = Aᵀ, not Hermitian), such as
//! driven Maxwell operators.
//!
//! A x = b with A = P + iQ is the real symmetric indefinite system
//!
//! [ P  −Q ] [Re x]   [ Re b ]
//! [ −Q −P ] [Im x] = [−Im b ],
//!
//! which the shared Bunch–Kaufman factorization takes under a nested-dissection ordering.
//! The general LU orders columns for arbitrary pivoting, and on 3D meshes that costs an
//! order of magnitude more fill. Pivoting here stays inside supernodes, so every solution
//! is refined and certified on the original complex operator.
use super::sparse_direct::{
    certified_residual, complex_operator, complex_rhs, ComplexDirectSolution, ComplexEntry,
    SparseDirectError,
};
use runmat_sparse_solvers::direct::{DirectOptions, DirectSolver, FactorKind};
use runmat_sparse_solvers::{c64, CsrMatrix};

const REFINEMENT_STEPS: usize = 8;
const REFINEMENT_TARGET: f64 = 1e-13;
/// Largest accepted |a_ij − a_ji| relative to the largest entry.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// Factor one complex-symmetric system and solve it for every column. The caller decides
/// from `relative_residual` whether a solution is acceptable.
pub fn solve_complex_symmetric_columns(
    dimension: usize,
    entries: &[ComplexEntry],
    columns: &[Vec<(f64, f64)>],
) -> Result<Vec<ComplexDirectSolution>, SparseDirectError> {
    if columns.is_empty() || dimension == 0 {
        return Err(SparseDirectError::Invalid(
            "multi-column solve needs a nonempty system and at least one column".into(),
        ));
    }
    let matrix = complex_operator(dimension, entries)?;
    check_symmetry(&matrix)?;
    let rhs = columns
        .iter()
        .map(|column| complex_rhs(dimension, column))
        .collect::<Result<Vec<_>, _>>()?;
    let failed = |error: runmat_sparse_solvers::error::SolverError| {
        SparseDirectError::Factorization(error.to_string())
    };
    let plan = super::shared_sparse::ambient_plan();
    super::shared_sparse::with_plan(plan, || {
        let real = real_equivalent(&matrix);
        let solver = DirectSolver::<f64>::new(
            real.as_ref().into(),
            DirectOptions::new(FactorKind::BunchKaufman),
            super::shared_sparse::control(),
        )
        .map_err(failed)?;
        drop(real);
        rhs.iter()
            .map(|b| {
                let mut x = vec![c64::new(0.0, 0.0); dimension];
                let mut correction = b.clone();
                let mut best = f64::INFINITY;
                let mut steps = 0;
                loop {
                    let mut packed: Vec<f64> =
                        correction.iter().flat_map(|v| [v.re, -v.im]).collect();
                    solver.solve_in_place(&mut packed, 1).map_err(failed)?;
                    let next: Vec<c64> = x
                        .iter()
                        .zip(packed.chunks_exact(2))
                        .map(|(x, d)| x + c64::new(d[0], d[1]))
                        .collect();
                    let residual = certified_residual(&matrix, b, &next);
                    if !residual.is_finite() && best.is_infinite() {
                        return Err(SparseDirectError::Breakdown);
                    }
                    if residual >= best || !residual.is_finite() {
                        break;
                    }
                    let stalled = residual > 0.5 * best;
                    best = residual;
                    x = next;
                    if best <= REFINEMENT_TARGET || stalled || steps == REFINEMENT_STEPS {
                        break;
                    }
                    steps += 1;
                    matrix.as_ref().residual(&x, b, &mut correction);
                }
                Ok(ComplexDirectSolution {
                    solution: x.into_iter().map(|z| (z.re, z.im)).collect(),
                    relative_residual: best,
                    refinement_relative_residual: best,
                    refinement_steps: steps,
                })
            })
            .collect()
    })
}

/// Compare A with Aᵀ by value. An entry stored on one side only counts as a zero on the
/// other: assembly drops exact zeros, and rounding can make one of a pair vanish.
fn check_symmetry(matrix: &CsrMatrix<c64>) -> Result<(), SparseDirectError> {
    let zero = c64::new(0.0, 0.0);
    let largest = matrix.values().iter().map(|v| v.norm()).fold(0.0, f64::max);
    let allowed = SYMMETRY_TOLERANCE * largest;
    let view = matrix.as_ref();
    let transpose = view.transpose(false);
    let symmetric = (0..matrix.nrows()).all(|row| {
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

/// Interleaved real form: unknowns (Re x_i, Im x_i), equations (Re, −Im).
fn real_equivalent(matrix: &CsrMatrix<c64>) -> CsrMatrix<f64> {
    let n = matrix.nrows();
    let mut row_ptr = Vec::with_capacity(2 * n + 1);
    let mut col_idx = Vec::with_capacity(4 * matrix.nnz());
    let mut values = Vec::with_capacity(4 * matrix.nnz());
    row_ptr.push(0);
    for row in 0..n {
        let (columns, entries) = matrix.as_ref().row(row);
        for imaginary_row in [false, true] {
            for (&j, a) in columns.iter().zip(entries) {
                col_idx.extend([2 * j, 2 * j + 1]);
                values.extend(if imaginary_row {
                    [-a.im, -a.re]
                } else {
                    [a.re, -a.im]
                });
            }
            row_ptr.push(col_idx.len());
        }
    }
    CsrMatrix::try_new(2 * n, 2 * n, row_ptr, col_idx, values)
        .expect("expanding a canonical matrix keeps it canonical")
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let symmetric = solve_complex_symmetric_columns(n, &entries, &columns).unwrap();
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
        let solved = solve_complex_symmetric_columns(n, &entries, &[vec![(1.0, 0.0); n]]).unwrap();
        assert!(solved[0].relative_residual < 1e-12);
    }

    #[test]
    fn unsymmetric_values_are_rejected() {
        let (n, mut entries) = grid(3);
        entries[1].real += 1e-3;
        let error = solve_complex_symmetric_columns(n, &entries, &[vec![(1.0, 0.0); n]]);
        assert!(matches!(error, Err(SparseDirectError::Invalid(_))));
    }
}
