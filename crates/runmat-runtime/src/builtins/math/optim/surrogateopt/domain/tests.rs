#[test]
fn finite_extreme_box_has_real_interior_and_exact_endpoints() {
    let (lower, upper) = (-f64::MAX, f64::MAX);
    assert_eq!(super::interpolate(0.0, lower, upper), lower);
    assert_eq!(super::interpolate(1.0, lower, upper), upper);
    assert_eq!(super::interpolate(0.5, lower, upper), 0.0);
    assert_eq!(super::normalize(0.0, lower, upper), 0.5);
    for unit in [0.125, 0.25, 0.75, 0.875] {
        let value = super::interpolate(unit, lower, upper);
        assert!(value.is_finite() && value > lower && value < upper);
        assert!((super::normalize(value, lower, upper) - unit).abs() < 1e-15);
    }
    let tiny = f64::from_bits(1);
    assert_eq!(super::interpolate(0.0, 0.0, tiny), 0.0);
    assert_eq!(super::interpolate(1.0, 0.0, tiny), tiny);
    assert_eq!(super::normalize(tiny, 0.0, tiny), 1.0);
}
