use super::*;

#[test]
fn finite_extreme_midpoints_do_not_overflow() {
    assert_eq!(midpoint(-f64::MAX, f64::MAX), 0.0);
    assert_eq!(midpoint(0.0, f64::MAX), f64::MAX * 0.5);
    assert_eq!(midpoint(-f64::MAX, 0.0), -f64::MAX * 0.5);
    assert_eq!(midpoint(0.0, f64::from_bits(1)), 0.0);
}

#[test]
fn scaled_estimates_preserve_cancelling_nonrepresentable_intervals() {
    let huge = 1.0e308;
    let constant = simpson(0.0, huge, 1.0, 1.0, 1.0).to_f64().unwrap();
    assert!((constant - huge).abs() / huge < 1.0e-15);
    assert_eq!(
        simpson(-f64::MAX, f64::MAX, 0.0, 0.0, 0.0).to_f64(),
        Some(0.0)
    );
    let left = simpson(-f64::MAX, 0.0, -f64::MAX, -f64::MAX * 0.5, 0.0);
    let right = simpson(0.0, f64::MAX, 0.0, f64::MAX * 0.5, f64::MAX);
    assert!(left.to_f64().is_none());
    assert!(right.to_f64().is_none());
    assert_eq!(left.add(right).to_f64(), Some(0.0));
    assert!(simpson(-f64::MAX, f64::MAX, 1.0, 1.0, 1.0)
        .to_f64()
        .is_none());
    let tiny = f64::from_bits(1);
    assert!(simpson(-f64::MAX, f64::MAX, tiny, tiny, tiny)
        .to_f64()
        .is_some_and(|value| value > 0.0));
}
