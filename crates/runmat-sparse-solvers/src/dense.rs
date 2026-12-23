//! Small dense kernels (projected eigenproblems, coarse grids, local blocks) on faer with explicit
//! parallelism. Matrices are column-major.

use faer::{MatMut, MatRef};

use crate::error::{SolverError, SolverResult};
use crate::par;
use crate::scalar::{c64, Scalar};
use runmat_simulation_usage::{LedgerError, OperationCount, UsageCategory, UsageContext};

fn measured_dense<R>(
    category: UsageCategory,
    elements: usize,
    per_element: u64,
    work: impl FnOnce() -> R,
) -> SolverResult<R> {
    let Some(context) = UsageContext::capture() else {
        return Ok(work());
    };
    let elements = u64::try_from(elements).map_err(|_| LedgerError::CountOverflow)?;
    let count = OperationCount::from_operations(per_element)
        .checked_mul(elements)
        .map_err(LedgerError::from)?;
    let mut reservation = context.ledger().reserve(category, count)?;
    let result = work();
    reservation.complete(count)?;
    Ok(result)
}

/// Parallel above 512 rows, with at most `n` threads so the scratch stays within
/// [`symmetric_eigen_scratch_values`].
fn symmetric_eigen_parallelism(n: usize) -> faer::Par {
    let parallelism = par::faer_par();
    if n >= 512 && parallelism.degree() <= n {
        parallelism
    } else {
        faer::Par::Seq
    }
}

fn symmetric_eigen_scratch(n: usize, parallelism: faer::Par) -> faer::dyn_stack::StackReq {
    faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        parallelism,
        Default::default(),
    )
}

/// Upper bound on the scratch [`symmetric_eigen`] allocates for an `n × n` matrix, in `f64`
/// values. The parallel tridiagonalization holds one `n`-vector per thread, and the solver runs
/// at most `n` threads, so the parallel case adds at most `n²` values to the serial scratch.
/// The bound does not depend on the host's thread count.
pub fn symmetric_eigen_scratch_values(n: usize) -> usize {
    let serial = symmetric_eigen_scratch(n, faer::Par::Seq)
        .size_bytes()
        .div_ceil(std::mem::size_of::<f64>());
    let parallel = if n >= 512 { n.saturating_mul(n) } else { 0 };
    serial.saturating_add(parallel)
}

/// Eigen-decomposition of a real symmetric `n × n` matrix (lower triangle read). Returns
/// ascending eigenvalues and column-major orthonormal eigenvectors.
/// The opaque faer eigen kernel is explicitly excluded from rsua-1 in 0.7.0;
/// independently measured caller kernels retain their own charges.
pub fn symmetric_eigen(a: &[f64], n: usize) -> SolverResult<(Vec<f64>, Vec<f64>)> {
    assert_eq!(a.len(), n * n);
    let mut values = vec![0.0; n];
    let mut vectors = vec![0.0; n * n];
    if n == 0 {
        return Ok((values, vectors));
    }
    let parallelism = symmetric_eigen_parallelism(n);
    let req = symmetric_eigen_scratch(n, parallelism);
    let mut buffer =
        faer::dyn_stack::MemBuffer::try_new(req).map_err(|_| SolverError::OutOfMemory {
            bytes: req.size_bytes() as u64,
        })?;
    faer::linalg::evd::self_adjoint_evd(
        MatRef::from_column_major_slice(a, n, n),
        faer::diag::DiagMut::from_slice_mut(&mut values),
        Some(MatMut::from_column_major_slice_mut(&mut vectors, n, n)),
        parallelism,
        faer::dyn_stack::MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|error| SolverError::Breakdown(format!("dense symmetric eigensolver: {error:?}")))?;
    Ok((values, vectors))
}

/// Eigenvalues and right eigenvectors of a general complex `n × n` matrix (column-major), in the
/// order the QR iteration deflates them. Eigenvectors are column-major with unit 2-norm. Meant for
/// the small projected matrices of Krylov eigensolvers and rational fits, so it runs serially.
/// The eigenvectors of a defective or tightly clustered eigenvalue can be parallel.
pub fn general_eigen(a: &[c64], n: usize) -> SolverResult<(Vec<c64>, Vec<c64>)> {
    assert_eq!(a.len(), n * n);
    let mut values = vec![c64::new(0.0, 0.0); n];
    let mut vectors = vec![c64::new(0.0, 0.0); n * n];
    if n == 0 {
        return Ok((values, vectors));
    }
    let req = faer::linalg::evd::evd_scratch::<c64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::No,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        faer::Par::Seq,
        Default::default(),
    );
    let mut buffer =
        faer::dyn_stack::MemBuffer::try_new(req).map_err(|_| SolverError::OutOfMemory {
            bytes: req.size_bytes() as u64,
        })?;
    faer::linalg::evd::evd_cplx::<f64>(
        MatRef::from_column_major_slice(a, n, n),
        faer::diag::DiagMut::from_slice_mut(&mut values),
        None,
        Some(MatMut::from_column_major_slice_mut(&mut vectors, n, n)),
        faer::Par::Seq,
        faer::dyn_stack::MemStack::new(&mut buffer),
        Default::default(),
    )
    .map_err(|error| SolverError::Breakdown(format!("dense general eigensolver: {error:?}")))?;
    for (value, column) in values.iter().zip(vectors.chunks_exact_mut(n)) {
        // The back substitution does not rescale, so a large cluster of equal eigenvalues
        // overflows it.
        if normalize(column).is_none() {
            inverse_iteration(a, n, *value, column)?;
        }
    }
    Ok((values, vectors))
}

/// Scale to unit 2-norm and return the previous norm, or `None` if it is zero or not finite.
fn normalize(x: &mut [c64]) -> Option<f64> {
    let largest = x.iter().fold(0.0_f64, |m, v| {
        // `max` would drop a NaN.
        if m.is_nan() || v.re.is_nan() || v.im.is_nan() {
            f64::NAN
        } else {
            m.max(v.re.abs()).max(v.im.abs())
        }
    });
    if !(largest.is_finite() && largest > 0.0) {
        return None;
    }
    x.iter_mut().for_each(|v| *v /= largest);
    let norm = x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    x.iter_mut().for_each(|v| *v /= norm);
    Some(largest * norm)
}

/// Eigenvector of `a` for the computed eigenvalue `value`. The residual of a normalized iterate
/// is the inverse of its growth in that step, and on a defective matrix a later step can grow
/// less, so the iterate with the largest growth is kept.
fn inverse_iteration(a: &[c64], n: usize, value: c64, out: &mut [c64]) -> SolverResult<()> {
    let zero = c64::new(0.0, 0.0);
    let size = a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let floor = f64::EPSILON * size.max(f64::MIN_POSITIVE);
    // LU of A − value·I with partial pivoting, L unit lower, pivots kept above the floor.
    let mut lu = a.to_vec();
    for i in 0..n {
        lu[i * n + i] -= value;
    }
    let mut pivots = vec![0; n];
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| lu[k * n + i].norm().total_cmp(&lu[k * n + j].norm()))
            .expect("a nonempty column");
        pivots[k] = p;
        if p != k {
            for column in 0..n {
                lu.swap(column * n + k, column * n + p);
            }
        }
        if lu[k * n + k].norm() < floor {
            lu[k * n + k] = c64::new(floor, 0.0);
        }
        let pivot = lu[k * n + k];
        for i in k + 1..n {
            lu[k * n + i] /= pivot;
        }
        for column in k + 1..n {
            let factor = lu[column * n + k];
            if factor != zero {
                for i in k + 1..n {
                    let update = lu[k * n + i] * factor;
                    lu[column * n + i] -= update;
                }
            }
        }
    }
    let mut x: Vec<c64> = (0..n)
        .map(|i| c64::new(1.0, (i * 7 % 11) as f64 / 11.0))
        .collect();
    normalize(&mut x);
    let mut best = f64::NEG_INFINITY;
    for _ in 0..3 {
        // The stored L has every row exchange applied, so the exchanges come first.
        for (k, &p) in pivots.iter().enumerate() {
            x.swap(k, p);
        }
        for k in 0..n {
            let value = x[k];
            for i in k + 1..n {
                let update = lu[k * n + i] * value;
                x[i] -= update;
            }
        }
        // Column-oriented back substitution; the vector is rescaled before it can overflow.
        let mut log_scale = 0.0;
        for k in (0..n).rev() {
            x[k] /= lu[k * n + k];
            let magnitude = x[k].norm();
            if magnitude > 1e100 {
                x.iter_mut().for_each(|v| *v /= magnitude);
                log_scale += magnitude.ln();
            }
            let value = x[k];
            for i in 0..k {
                let update = lu[k * n + i] * value;
                x[i] -= update;
            }
        }
        let Some(norm) = normalize(&mut x) else {
            break;
        };
        let growth = log_scale + norm.ln();
        if growth > best {
            best = growth;
            out.copy_from_slice(&x);
        }
    }
    if best == f64::NEG_INFINITY {
        return Err(SolverError::Breakdown(
            "dense general eigensolver: an eigenvector overflowed".into(),
        ));
    }
    Ok(())
}

/// In-place dense Cholesky `A = L Lᵀ` (lower triangle of the column-major input overwritten;
/// the strict upper triangle is left as it was).
///
/// The factorizations this crate makes are small: multigrid coarse grids of at most 400 rows
/// and smoother blocks. A right-looking column sweep over the contiguous columns factors them
/// in place and allocates nothing, so the caller's reservation of the `n²` matrix is its whole
/// memory. The blocked BLAS path adds a packing buffer sized from the host's cache geometry,
/// which no admission can derive from the problem: 132 MiB for a coarse grid of at most 400
/// rows on a host with a 33 MiB L3 cache.
pub fn cholesky_in_place(a: &mut [f64], n: usize) -> SolverResult<()> {
    assert_eq!(a.len(), n * n);
    for j in 0..n {
        let (done, rest) = a.split_at_mut((j + 1) * n);
        let column = &mut done[j * n..];
        let pivot = column[j];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return Err(SolverError::NotPositiveDefinite { pivot: j });
        }
        let diagonal = pivot.sqrt();
        column[j] = diagonal;
        for value in &mut column[j + 1..] {
            *value /= diagonal;
        }
        // Update the trailing lower triangle: A(i, k) -= L(i, j) L(k, j) for i >= k > j.
        let column = &done[j * n..];
        for (offset, target) in rest.chunks_exact_mut(n).enumerate() {
            let k = j + 1 + offset;
            let factor = column[k];
            if factor != 0.0 {
                for (entry, &l) in target[k..].iter_mut().zip(&column[k..]) {
                    *entry -= l * factor;
                }
            }
        }
    }
    Ok(())
}

/// Solves `L Lᵀ X = B` with a factor from [`cholesky_in_place`] (`k` column-major right-hand sides).
pub fn cholesky_solve(l: &[f64], n: usize, rhs: &mut [f64], k: usize) {
    faer::linalg::cholesky::llt::solve::solve_in_place_with_conj(
        MatRef::from_column_major_slice(l, n, n),
        faer::Conj::No,
        MatMut::from_column_major_slice_mut(rhs, n, k),
        faer::Par::Seq,
        faer::dyn_stack::MemStack::new(&mut faer::dyn_stack::MemBuffer::new(
            faer::linalg::cholesky::llt::solve::solve_in_place_scratch::<f64>(n, k, faer::Par::Seq),
        )),
    );
}

/// Dense LU with partial pivoting for small general systems (column-major), any scalar.
#[derive(Debug, Clone)]
pub struct DenseLu<T> {
    n: usize,
    lu: Vec<T>,
    pivots: Vec<usize>,
}

impl<T: Scalar> DenseLu<T> {
    /// Factors column-major `a`; pivots of modulus `<= pivot_floor` are rejected as singular.
    pub fn with_pivot_floor(a: Vec<T>, n: usize, pivot_floor: f64) -> SolverResult<Self> {
        Self::factor(a, n, pivot_floor)
    }

    /// Factors a row-major matrix (`a[row * n + column]`).
    pub fn from_row_major(a: &[T], n: usize, pivot_floor: f64) -> SolverResult<Self> {
        let mut column_major = vec![T::zero(); n * n];
        for row in 0..n {
            for column in 0..n {
                column_major[column * n + row] = a[row * n + column];
            }
        }
        Self::factor(column_major, n, pivot_floor)
    }

    pub fn new(a: Vec<T>, n: usize) -> SolverResult<Self> {
        Self::factor(a, n, 0.0)
    }

    fn factor(mut a: Vec<T>, n: usize, pivot_floor: f64) -> SolverResult<Self> {
        assert_eq!(a.len(), n * n);
        let mut pivots = vec![0usize; n];
        for k in 0..n {
            let magnitude_evaluations = if T::IS_COMPLEX {
                (k..n).filter(|&i| a[k * n + i].im() != 0.0).count()
            } else {
                0
            };
            let (p, best) = measured_dense(
                UsageCategory::Factorization,
                magnitude_evaluations,
                1,
                || {
                    let mut p = k;
                    let mut best = a[k * n + k].abs();
                    for i in k + 1..n {
                        let v = a[k * n + i].abs();
                        if v > best {
                            best = v;
                            p = i;
                        }
                    }
                    (p, best)
                },
            )?;
            if best <= pivot_floor || best == 0.0 || !best.is_finite() {
                return Err(SolverError::Singular { pivot: k });
            }
            pivots[k] = p;
            if p != k {
                for c in 0..n {
                    a.swap(c * n + k, c * n + p);
                }
            }
            let pivot = a[k * n + k];
            let remaining = n - k - 1;
            measured_dense(
                UsageCategory::Factorization,
                remaining,
                if T::IS_COMPLEX { 11 } else { 1 },
                || {
                    for i in k + 1..n {
                        a[k * n + i] /= pivot;
                    }
                },
            )?;
            for c in k + 1..n {
                let factor = a[c * n + k];
                if factor != T::zero() {
                    measured_dense(
                        UsageCategory::Factorization,
                        remaining,
                        if T::IS_COMPLEX { 8 } else { 2 },
                        || {
                            for i in k + 1..n {
                                let l = a[k * n + i];
                                a[c * n + i] -= l * factor;
                            }
                        },
                    )?;
                }
            }
        }
        Ok(Self { n, lu: a, pivots })
    }

    pub fn solve_in_place(&self, b: &mut [T]) -> SolverResult<()> {
        let n = self.n;
        if b.len() != n {
            return Err(SolverError::Dimension(
                "dense LU right-hand side extent".into(),
            ));
        }
        for c in 0..n {
            measured_dense(
                UsageCategory::Solve,
                n - c - 1,
                if T::IS_COMPLEX { 8 } else { 2 },
                || {
                    if c == 0 {
                        for k in 0..n {
                            b.swap(k, self.pivots[k]);
                        }
                    }
                    let value = b[c];
                    for (i, target) in b.iter_mut().enumerate().take(n).skip(c + 1) {
                        *target -= self.lu[c * n + i] * value;
                    }
                },
            )?;
        }
        for c in (0..n).rev() {
            measured_dense(
                UsageCategory::Solve,
                1,
                if T::IS_COMPLEX { 11 } else { 1 },
                || {
                    b[c] /= self.lu[c * n + c];
                },
            )?;
            let value = b[c];
            measured_dense(
                UsageCategory::Solve,
                c,
                if T::IS_COMPLEX { 8 } else { 2 },
                || {
                    for (i, target) in b.iter_mut().enumerate().take(c) {
                        *target -= self.lu[c * n + i] * value;
                    }
                },
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn general_eigenpairs_satisfy_the_matrix_equation() {
        let mut state = 7u64;
        let mut random = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for n in [1, 2, 3, 7, 30, 36, 60, 80, 150] {
            for case in 0..4 {
                // Dense, upper Hessenberg, clustered at zero, and real companion-like input.
                let mut a = vec![c64::new(0.0, 0.0); n * n];
                for column in 0..n {
                    for row in 0..n {
                        let value = c64::new(random(), random());
                        a[column * n + row] = match case {
                            0 => value,
                            1 if row <= column + 1 => value,
                            2 if row == column => {
                                c64::new(if row < 3 { 1.0 + row as f64 } else { 0.0 }, 0.0)
                            }
                            2 if row < column => value * 1e-3,
                            3 => c64::new(value.re, 0.0),
                            _ => c64::new(0.0, 0.0),
                        };
                    }
                }
                let size = a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
                let (values, vectors) = general_eigen(&a, n).unwrap();
                for (value, x) in values.iter().zip(vectors.chunks_exact(n)) {
                    let defect = (0..n)
                        .map(|row| {
                            let ax: c64 = (0..n).map(|k| a[k * n + row] * x[k]).sum();
                            (ax - value * x[row]).norm_sqr()
                        })
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        defect <= 1e-11 * size,
                        "n {n} case {case}: defect {defect:e} for {value}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_kernels_match_known_values() {
        let a = vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0];
        let (values, _) = symmetric_eigen(&a, 3).unwrap();
        let expected = [2.0 - 2f64.sqrt(), 2.0, 2.0 + 2f64.sqrt()];
        for (v, e) in values.iter().zip(expected) {
            assert!((v - e).abs() < 1e-12);
        }
        let mut l = a.clone();
        cholesky_in_place(&mut l, 3).unwrap();
        let mut x = vec![1.0, 0.0, 1.0];
        cholesky_solve(&l, 3, &mut x, 1);
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
        let lu = DenseLu::new(vec![0.0, 1.0, 2.0, 3.0], 2).unwrap();
        let mut y = vec![2.0, 4.0];
        lu.solve_in_place(&mut y).unwrap();
        // [[0,2],[1,3]] y = [2,4] -> y = [1, 1]
        assert!((y[0] - 1.0).abs() < 1e-14 && (y[1] - 1.0).abs() < 1e-14);
    }

    #[test]
    fn dense_lu_solve_refuses_before_permutation_and_conserves_completed_work() {
        let lu = DenseLu::new(vec![0.0, 1.0, 2.0, 3.0], 2).unwrap();
        let count = OperationCount::from_operations;
        let ledger =
            Arc::new(runmat_simulation_usage::UsageLedger::new(count(6), count(1)).unwrap());
        let context = UsageContext::new(Arc::clone(&ledger));
        let _guard = context.enter();
        let original = [2.0, 4.0];
        let mut rhs = original;
        assert!(matches!(
            lu.solve_in_place(&mut rhs),
            Err(SolverError::Usage(LedgerError::MoreGrantRequired { .. }))
        ));
        assert_eq!(rhs, original);
        assert_eq!(
            ledger.snapshot().unwrap().completed.solve,
            OperationCount::ZERO
        );
        ledger.update_grant(count(6)).unwrap();
        lu.solve_in_place(&mut rhs).unwrap();
        assert_eq!(rhs, [1.0, 1.0]);
        assert_eq!(ledger.snapshot().unwrap().completed.solve, count(6));
    }
}
