use super::*;

#[test]
fn root_mean_square_does_not_overflow_for_large_finite_values() {
    let large = f64::MAX / 2.0;
    assert_eq!(root_mean_square(&[large, large]), large);
}

#[test]
fn root_mean_square_preserves_zero_infinity_and_nan_boundaries() {
    assert_eq!(root_mean_square(&[0.0, 0.0]), 0.0);
    assert!(root_mean_square(&[f64::INFINITY, 1.0]).is_infinite());
    assert!(root_mean_square(&[f64::NAN]).is_nan());
    assert!(root_mean_square(&[]).is_nan());
}

#[test]
fn harmonic_mean_of_tiny_finite_values_does_not_underflow_to_zero() {
    let tiny = f64::MIN_POSITIVE;
    assert_eq!(harmonic_mean(&[tiny, tiny]), tiny);
}

#[test]
fn geometric_zero_times_infinity_is_not_a_defined_mean() {
    assert!(geometric_mean(&[0.0, f64::INFINITY]).is_nan());
    assert_eq!(geometric_mean(&[0.0, 4.0]), 0.0);
}
