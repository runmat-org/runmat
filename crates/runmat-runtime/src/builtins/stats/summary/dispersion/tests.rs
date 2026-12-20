use super::*;

fn near(actual: f64, expected: f64) {
    assert!(actual.is_finite(), "{actual}");
    assert!(
        ((actual - expected) / expected).abs() < 1e-12,
        "{actual} != {expected}"
    );
}

#[test]
fn scale_does_not_overflow_or_underflow_finite_dispersion() {
    let expected = 1.0 / 2.0_f64.sqrt();
    near(
        finite_sample_std_scaled(&[1e200, 2e200], 1.0).unwrap() / 1e200,
        expected,
    );
    near(
        finite_sample_std_scaled(&[1e-200, 2e-200], 1.0).unwrap() / 1e-200,
        expected,
    );
    near(
        finite_sample_std_scaled(&[-1e308, 1e308], 1.0).unwrap() / 1e308,
        2.0_f64.sqrt(),
    );
    near(
        finite_sample_std_scaled(&[-1e308, 1e308], 0.5).unwrap() / 1e308,
        1.0 / 2.0_f64.sqrt(),
    );
}

#[test]
fn reference_differences_keep_offset_and_subnormal_spread() {
    let base = 1e200_f64;
    let next = f64::from_bits(base.to_bits() + 1);
    let spread = finite_sample_std_scaled(&[base, next], 1.0).unwrap();
    assert!(spread.is_finite() && spread > 0.0);
    assert_eq!(finite_sample_std_scaled(&[base, base], 1.0), Some(0.0));

    let tiny = f64::from_bits(1);
    assert!(finite_sample_std_scaled(&[tiny, 2.0 * tiny], 1.0).unwrap() > 0.0);
    assert_eq!(finite_sample_std_scaled(&[tiny, tiny], 1.0), Some(0.0));
}

#[test]
fn missing_inputs_and_unrepresentable_results_are_distinct() {
    assert_eq!(finite_sample_std_scaled(&[], 1.0), None);
    assert_eq!(finite_sample_std_scaled(&[1.0], 1.0), None);
    assert_eq!(finite_sample_std_scaled(&[1.0, f64::NAN], 1.0), None);
    assert_eq!(
        finite_sample_std_scaled(&[-f64::MAX, f64::MAX], 1.0),
        Some(f64::INFINITY)
    );
}
