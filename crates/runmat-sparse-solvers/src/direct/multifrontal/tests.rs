use super::*;
use crate::ordering::Ordering;
use crate::par::with_threads;
use crate::scalar::{c32, c64};
use crate::TripletBuilder;

/// 7-point grid operator, indefinite, with an unsymmetric-looking but symmetric complex part.
fn grid<T: FactorScalar>(n: usize, shift: f64) -> crate::CsrMatrix<T> {
    let id = |i: usize, j: usize, k: usize| i + n * (j + n * k);
    let mut a = TripletBuilder::<T>::new(n * n * n, n * n * n);
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let row = id(i, j, k);
                a.push(row, row, T::from_parts(6.0 - shift, 0.1 * (row % 3) as f64));
                for (column, inside) in [
                    (id(i + 1, j, k), i + 1 < n),
                    (id(i, j + 1, k), j + 1 < n),
                    (id(i, j, k + 1), k + 1 < n),
                ] {
                    if inside {
                        let value = T::from_parts(-1.0 + 0.01 * (row % 7) as f64, 0.05);
                        a.push(row, column, value);
                        a.push(column, row, value);
                    }
                }
            }
        }
    }
    a.build()
}

fn error_of<T: FactorScalar>(matrix: &crate::CsrMatrix<T>, columns: usize) -> f64 {
    let n = matrix.nrows();
    let exact: Vec<T> = (0..n * columns)
        .map(|i| T::from_parts(((i * 37) % 19) as f64 - 9.0, ((i * 11) % 7) as f64 - 3.0))
        .collect();
    let mut rhs = vec![<T as Scalar>::zero(); n * columns];
    for (x, b) in exact.chunks(n).zip(rhs.chunks_mut(n)) {
        matrix.as_ref().spmv(x, b);
    }
    let analysis =
        SymmetricAnalysis::new(matrix.as_ref(), &Ordering::Auto, SolveControl::NONE).unwrap();
    let factor =
        SymmetricFactor::new(Arc::new(analysis), matrix.as_ref(), SolveControl::NONE).unwrap();
    assert_eq!(factor.replaced_pivots(), 0);
    factor.solve_in_place(&mut rhs, columns).unwrap();
    let norm = |v: &mut dyn Iterator<Item = f64>| v.sum::<f64>().sqrt();
    norm(&mut rhs.iter().zip(&exact).map(|(a, b)| (*a - *b).abs2()))
        / norm(&mut exact.iter().map(|b| b.abs2()))
}

#[test]
fn solves_indefinite_systems_in_every_scalar() {
    for shift in [0.0, 1.3, 2.7] {
        assert!(error_of(&grid::<f64>(12, shift), 1) < 1e-10);
        assert!(error_of(&grid::<c64>(12, shift), 3) < 1e-11);
        assert!(error_of(&grid::<c32>(12, shift), 1) < 2e-3);
    }
}

#[test]
fn zero_diagonal_needs_two_by_two_pivots() {
    // [0 B; Bᵀ 0] with a tridiagonal B: no 1×1 pivot exists at the start.
    let n = 60;
    let mut a = TripletBuilder::<c64>::new(2 * n, 2 * n);
    for i in 0..n {
        for j in [i.wrapping_sub(1), i, i + 1] {
            if j < n {
                let value = c64::new(if i == j { 3.0 } else { 1.0 }, 0.2);
                a.push(i, n + j, value);
                a.push(n + j, i, value);
            }
        }
    }
    assert!(error_of(&a.build(), 2) < 1e-11);
}

#[test]
fn factor_does_not_depend_on_the_thread_count() {
    let matrix = grid::<c64>(20, 2.7);
    let solve = |threads: usize| {
        with_threads(threads, || {
            let analysis =
                SymmetricAnalysis::new(matrix.as_ref(), &Ordering::Auto, SolveControl::NONE)
                    .unwrap();
            let factor =
                SymmetricFactor::new(Arc::new(analysis), matrix.as_ref(), SolveControl::NONE)
                    .unwrap();
            let mut x: Vec<c64> = (0..matrix.nrows())
                .map(|i| c64::new((i % 5) as f64, 1.0))
                .collect();
            factor.solve_in_place(&mut x, 1).unwrap();
            x
        })
    };
    let one = solve(1);
    assert_eq!(one, solve(3));
    assert_eq!(one, solve(8));
}

#[test]
fn a_singular_matrix_reports_replaced_pivots() {
    let mut a = TripletBuilder::<f64>::new(3, 3);
    a.push(0, 0, 2.0);
    a.push(1, 1, 0.0);
    a.push(2, 2, 1.0);
    let matrix = a.build();
    let analysis =
        SymmetricAnalysis::new(matrix.as_ref(), &Ordering::Identity, SolveControl::NONE).unwrap();
    let factor =
        SymmetricFactor::new(Arc::new(analysis), matrix.as_ref(), SolveControl::NONE).unwrap();
    assert_eq!(factor.replaced_pivots(), 1);
}
