use super::*;
use num_complex::Complex64;

#[test]
fn inverse_one_norm_matches_small_independent_reference() {
    let real = DMatrix::from_column_slice(2, 2, &[1.0, 3.0, 2.0, 4.0]);
    let actual = reciprocal_one_norm(real);
    // ||A||_1 = 6; ||A^-1||_1 = 3.5.
    assert!((actual - 1.0 / 21.0).abs() < 1e-12);
    let unfactored = DMatrix::from_column_slice(2, 2, &[1.0, 3.0, 2.0, 4.0]);
    let factor = unfactored.lu();
    assert!((reciprocal_one_norm_from_lu(&factor, 6.0) - actual).abs() < 1e-12);

    assert_eq!(binary_lu_scale(1.0 + 1e-12), Some(1.0));
    assert_eq!(
        binary_lu_scale(f64::MAX),
        Some(f64::from_bits(2046_u64 << 52))
    );
    assert_eq!(binary_lu_scale(f64::from_bits(1)), Some(f64::MIN_POSITIVE));

    let complex = DMatrix::from_column_slice(
        2,
        2,
        &[
            Complex64::new(1.0, 2.0),
            Complex64::new(0.0, 3.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(2.0, -1.0),
        ],
    );
    // This reference independently evaluates the two inverse columns.
    let inverse_norm = (1.0 / Complex64::new(1.0, 2.0).norm()
        + Complex64::new(0.0, 3.0).norm()
            / Complex64::new(1.0, 2.0).norm()
            / Complex64::new(2.0, -1.0).norm())
    .max(1.0 / Complex64::new(2.0, -1.0).norm());
    let matrix_norm = (Complex64::new(1.0, 2.0).norm() + 3.0).max(Complex64::new(2.0, -1.0).norm());
    let expected = 1.0 / (matrix_norm * inverse_norm);
    assert!((reciprocal_one_norm(complex) - expected).abs() < 1e-12);
}

#[test]
fn finite_large_complex_scalar_keeps_unit_reciprocal_condition() {
    for component in [1e308, f64::MAX, f64::from_bits(1)] {
        let matrix = DMatrix::from_element(1, 1, Complex64::new(component, component));
        let actual = reciprocal_one_norm(matrix);
        assert!(
            (actual - 1.0).abs() < 1e-12,
            "component {component:e}: reciprocal condition was {actual}"
        );
    }
}
