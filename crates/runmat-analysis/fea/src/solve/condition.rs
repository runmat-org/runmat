//! Condition number of a complex-symmetric matrix from a factorization, for qualification.
//!
//! Hager's estimate of ‖B⁻¹‖₁ as refined by Higham (N. J. Higham, *Accuracy and Stability of
//! Numerical Algorithms*, 2nd ed., section 15.3). It is a lower bound, rarely by more than a
//! factor of three.
use super::scaled_factor::{KeptAnalysis, ScaledFactor};
use runmat_sparse_solvers::error::SolverResult;
use runmat_sparse_solvers::{c64, CsrRef};

/// Estimate of ‖B‖₁ ‖B⁻¹‖₁ for B = S A S, the matrix scaled to a unit diagonal that is
/// factored.
pub(crate) fn scaled_condition(matrix: CsrRef<'_, c64>) -> SolverResult<f64> {
    let factor = ScaledFactor::<c64>::new(matrix, &KeptAnalysis::default())?;
    let scale = factor.scale();
    // B = Bᵀ, so row sums are column sums.
    let row_sum = |row: usize| {
        let (columns, values) = matrix.row(row);
        let entries = columns.iter().zip(values);
        entries.map(|(&c, a)| a.norm() * scale[c]).sum::<f64>() * scale[row]
    };
    let norm = (0..matrix.nrows()).map(row_sum).fold(0.0, f64::max);
    let unscale = |v: &[c64]| -> Vec<c64> { v.iter().zip(scale).map(|(v, s)| v / *s).collect() };
    let solve = |v: &[c64]| Ok(unscale(&factor.solve(&unscale(v))?));
    Ok(norm * inverse_norm(matrix.nrows(), solve)?)
}

/// Estimate of ‖B⁻¹‖₁ from solves with B = Bᵀ.
fn inverse_norm(n: usize, solve: impl Fn(&[c64]) -> SolverResult<Vec<c64>>) -> SolverResult<f64> {
    let norm = |v: &[c64]| v.iter().map(|z| z.norm()).sum::<f64>();
    let conjugate = |v: &[c64]| v.iter().map(|z| z.conj()).collect::<Vec<_>>();
    let mut x = vec![c64::new(1.0 / n as f64, 0.0); n];
    let mut estimate = 0.0_f64;
    let mut at = usize::MAX;
    for _ in 0..5 {
        let y = solve(&x)?;
        let size = norm(&y);
        if size <= estimate {
            break;
        }
        estimate = size;
        let sign = |z: &c64| match z.norm() {
            size if size > 0.0 => z / size,
            _ => c64::new(1.0, 0.0),
        };
        let signs: Vec<c64> = y.iter().map(sign).collect();
        let z = conjugate(&solve(&conjugate(&signs))?);
        let larger = |a: usize, b: usize| if z[b].norm() > z[a].norm() { b } else { a };
        let largest = (0..n).fold(0, larger);
        if largest == at {
            break;
        }
        at = largest;
        x = vec![c64::new(0.0, 0.0); n];
        x[at] = c64::new(1.0, 0.0);
    }
    let last = (n.max(2) - 1) as f64;
    let alternating: Vec<c64> = (0..n)
        .map(|i| c64::new((1.0 + i as f64 / last) * [1.0, -1.0][i % 2], 0.0))
        .collect();
    Ok(estimate.max(2.0 * norm(&solve(&alternating)?) / (3.0 * n as f64)))
}

#[cfg(test)]
mod tests {
    use super::super::sparse_direct::{complex_operator, ComplexEntry};
    use super::*;

    /// Closed ring with diagonal 2 − s and neighbors −1: the constant vector has the
    /// eigenvalue −s, so ‖B⁻¹‖₁ is about 2/s for a small s after scaling, and ‖B‖₁ about 2.
    #[test]
    fn the_estimate_follows_the_smallest_eigenvalue() {
        let n = 200;
        for shift in [1e-6, 1e-8] {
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
            let matrix = complex_operator(n, &entries).unwrap();
            let estimate = scaled_condition(matrix.as_ref()).unwrap();
            let exact = 4.0 / shift;
            assert!(
                (0.3..1.5).contains(&(estimate / exact)),
                "{estimate:e} {exact:e}"
            );
        }
    }
}
