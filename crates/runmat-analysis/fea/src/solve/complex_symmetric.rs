//! Direct solve of large sparse complex-symmetric systems (A = Aᵀ, not Hermitian), such as
//! driven Maxwell operators.
//!
//! The matrix is scaled to a unit diagonal and factored as L D Lᵀ
//! (`runmat_sparse_solvers::direct::multifrontal`). Pivoting stays inside the fronts, so
//! every solution is refined and certified on the original operator.
use super::sparse_direct::{
    certified_residual, complex_operator, complex_rhs, ComplexDirectSolution, ComplexEntry,
    SparseDirectError,
};
use runmat_sparse_solvers::direct::multifrontal::{SymmetricAnalysis, SymmetricFactor};
use runmat_sparse_solvers::direct::FactorScalar;
use runmat_sparse_solvers::error::{SolverError, SolverResult};
use runmat_sparse_solvers::ordering::Ordering;
use runmat_sparse_solvers::{c64, CsrMatrix};
use std::sync::Arc;

const REFINEMENT_STEPS: usize = 8;
const REFINEMENT_TARGET: f64 = 1e-13;
/// Largest accepted |a_ij − a_ji| relative to the largest entry.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// Factor of a complex-symmetric matrix scaled to a unit diagonal, in single or double
/// precision.
pub(super) struct ScaledFactor<T> {
    factor: SymmetricFactor<T>,
    scale: Vec<f64>,
}

impl<T: FactorScalar> ScaledFactor<T> {
    pub fn new(matrix: &CsrMatrix<c64>) -> SolverResult<Self> {
        let view = matrix.as_ref();
        let scale: Vec<f64> = (0..matrix.nrows())
            .map(|row| {
                let diagonal = view.get(row, row).norm();
                let largest = || view.row(row).1.iter().map(|v| v.norm()).fold(0.0, f64::max);
                match if diagonal > 0.0 { diagonal } else { largest() } {
                    size if size > 0.0 => size.sqrt().recip(),
                    _ => 1.0,
                }
            })
            .collect();
        let mut values = Vec::with_capacity(matrix.nnz());
        for (row, s) in scale.iter().enumerate() {
            let (columns, entries) = view.row(row);
            values.extend(columns.iter().zip(entries).map(|(&column, a)| {
                let a = a * (s * scale[column]);
                T::from_parts(a.re, a.im)
            }));
        }
        let scaled = CsrMatrix::try_new(
            matrix.nrows(),
            matrix.ncols(),
            matrix.row_ptr().to_vec(),
            matrix.col_idx().to_vec(),
            values,
        )?;
        let control = super::shared_sparse::control();
        let analysis = SymmetricAnalysis::new(scaled.as_ref(), &Ordering::Auto, control)?;
        let factor = SymmetricFactor::new(Arc::new(analysis), scaled.as_ref(), control)?;
        Ok(Self { factor, scale })
    }

    /// x with A x ≈ b. The right-hand side is normalized first, so that a small residual
    /// stays in the range of single precision.
    pub fn solve(&self, b: &[c64]) -> SolverResult<Vec<c64>> {
        let size = b
            .iter()
            .zip(&self.scale)
            .map(|(b, s)| (b * s).norm())
            .fold(0.0, f64::max);
        if size == 0.0 {
            return Ok(vec![c64::new(0.0, 0.0); b.len()]);
        }
        let mut packed: Vec<T> = b
            .iter()
            .zip(&self.scale)
            .map(|(b, s)| {
                let b = b * (s / size);
                T::from_parts(b.re, b.im)
            })
            .collect();
        self.factor.solve_in_place(&mut packed, 1)?;
        Ok(packed
            .iter()
            .zip(&self.scale)
            .map(|(x, s)| c64::new(x.re(), x.im()) * (s * size))
            .collect())
    }

    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    pub fn replaced_pivots(&self) -> usize {
        self.factor.replaced_pivots()
    }
}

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
    let failed = |error: SolverError| SparseDirectError::Factorization(error.to_string());
    let plan = super::shared_sparse::ambient_plan();
    super::shared_sparse::with_plan(plan, || {
        let factor = ScaledFactor::<c64>::new(&matrix).map_err(failed)?;
        rhs.iter()
            .map(|b| {
                let mut x = vec![c64::new(0.0, 0.0); dimension];
                let mut correction = b.clone();
                let mut best = f64::INFINITY;
                let mut steps = 0;
                loop {
                    let step = factor.solve(&correction).map_err(failed)?;
                    let next: Vec<c64> = x.iter().zip(step).map(|(x, d)| x + d).collect();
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
