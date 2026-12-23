use super::*;

#[test]
fn retained_qr_and_cholesky_estimate_inverse_one_norm() {
    let a = Tensor::new(vec![3.0, 1.0, 2.0, 4.0], vec![2, 2]).unwrap();
    let q = Tensor::new(
        vec![
            3.0 / 10.0_f64.sqrt(),
            1.0 / 10.0_f64.sqrt(),
            -1.0 / 10.0_f64.sqrt(),
            3.0 / 10.0_f64.sqrt(),
        ],
        vec![2, 2],
    )
    .unwrap();
    let r = Tensor::new(
        vec![10.0_f64.sqrt(), 0.0, 10.0_f64.sqrt(), 10.0_f64.sqrt()],
        vec![2, 2],
    )
    .unwrap();
    let estimate =
        square_factor_rcond_for_provider(&a, ProviderSquareFactor::Qr { q: &q, r: &r }).unwrap();
    assert!((estimate - 1.0 / 3.0).abs() < 1e-12);

    let spd = Tensor::new(vec![4.0, 1.0, 1.0, 3.0], vec![2, 2]).unwrap();
    let chol = Tensor::new(vec![2.0, 0.0, 0.5, 2.75_f64.sqrt()], vec![2, 2]).unwrap();
    let estimate =
        square_factor_rcond_for_provider(&spd, ProviderSquareFactor::Cholesky { r: &chol })
            .unwrap();
    assert!((estimate - 0.44).abs() < 1e-12);

    let singular = Tensor::new(vec![1.0, 0.0, 0.0, 0.0], vec![2, 2]).unwrap();
    let identity = Tensor::new(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]).unwrap();
    assert_eq!(
        square_factor_rcond_for_provider(
            &singular,
            ProviderSquareFactor::Qr {
                q: &identity,
                r: &singular,
            },
        )
        .unwrap(),
        0.0
    );
    assert_eq!(
        square_factor_rcond_for_provider(
            &singular,
            ProviderSquareFactor::Cholesky { r: &singular },
        )
        .unwrap(),
        0.0
    );
}

#[test]
fn retained_factors_normalize_large_and_small_finite_matrices() {
    // The first A column has a finite pair whose unscaled 1-norm
    // overflows f64, even though A and both QR factors are finite.
    let magnitude = 1.0e308;
    let root_two = 2.0_f64.sqrt();
    let a = Tensor::new(vec![magnitude, magnitude, 0.0, magnitude], vec![2, 2]).unwrap();
    let q = Tensor::new(
        vec![
            1.0 / root_two,
            1.0 / root_two,
            -1.0 / root_two,
            1.0 / root_two,
        ],
        vec![2, 2],
    )
    .unwrap();
    let r = Tensor::new(
        vec![
            root_two * magnitude,
            0.0,
            magnitude / root_two,
            magnitude / root_two,
        ],
        vec![2, 2],
    )
    .unwrap();
    let qr =
        square_factor_rcond_for_provider(&a, ProviderSquareFactor::Qr { q: &q, r: &r }).unwrap();
    // This is a bounded inverse-norm estimate, not the exact condition
    // number. The sign iteration estimates 1; its alternating-vector
    // probe raises that to 4/3 for the unscaled matrix, giving 3/8.
    assert!((qr - 3.0 / 8.0).abs() < 1.0e-12, "QR estimate: {qr}");

    // For a symmetric positive matrix, ||A||_1 = 1.9e308 but its
    // normalized condition number is exactly 19.
    let spd = Tensor::new(
        vec![magnitude, 0.9 * magnitude, 0.9 * magnitude, magnitude],
        vec![2, 2],
    )
    .unwrap();
    let root = magnitude.sqrt();
    let chol = Tensor::new(
        vec![root, 0.0, 0.9 * root, 0.19_f64.sqrt() * root],
        vec![2, 2],
    )
    .unwrap();
    let chol_estimate =
        square_factor_rcond_for_provider(&spd, ProviderSquareFactor::Cholesky { r: &chol })
            .unwrap();
    assert!((chol_estimate - 1.0 / 19.0).abs() < 1.0e-12);

    // Direct inverse solves for this finite tiny matrix have a vector
    // 1-norm above f64::MAX; normalized retained factors do not.
    // Both columns contribute to the sign iteration for this matrix,
    // avoiding an exact-zero sign whose rounding depends on the QR path.
    // ||A||_1 = 1.9*tiny and ||inv(A)||_1 = 1.9/(0.55*tiny).
    let tiny = 1.0e-309;
    let small = Tensor::new(vec![tiny, 0.9 * tiny, 0.5 * tiny, tiny], vec![2, 2]).unwrap();
    let root = 1.81_f64.sqrt();
    let q = Tensor::new(
        vec![1.0 / root, 0.9 / root, -0.9 / root, 1.0 / root],
        vec![2, 2],
    )
    .unwrap();
    let r = Tensor::new(
        vec![root * tiny, 0.0, 1.4 / root * tiny, 0.55 / root * tiny],
        vec![2, 2],
    )
    .unwrap();
    let small_estimate =
        square_factor_rcond_for_provider(&small, ProviderSquareFactor::Qr { q: &q, r: &r })
            .unwrap();
    assert!(
        (small_estimate - 0.55 / 3.61).abs() < 1.0e-12,
        "tiny QR estimate: {small_estimate}"
    );
}
