use super::floats_match;

#[test]
fn floating_comparison_uses_absolute_tolerance_near_zero() {
    assert!(floats_match(4.0e-7, 0.0, 1.0e-6, 1.0e-8));
    assert!(!floats_match(2.0e-6, 0.0, 1.0e-6, 1.0e-8));
}

#[test]
fn floating_comparison_scales_relative_tolerance_with_magnitude() {
    assert!(floats_match(100.004, 100.0, 1.0e-6, 5.0e-5));
    assert!(!floats_match(100.006, 100.0, 1.0e-6, 5.0e-5));
}

#[test]
fn floating_comparison_requires_nonfinite_values_to_match_exactly() {
    assert!(floats_match(f64::INFINITY, f64::INFINITY, 0.0, 0.0));
    assert!(!floats_match(f64::INFINITY, f64::MAX, 1.0, 1.0));
    assert!(!floats_match(f64::NAN, f64::NAN, 1.0, 1.0));
}
