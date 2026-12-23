use super::*;

#[test]
fn tiny_distinct_quartiles_produce_nonzero_slope() {
    let geometry = reference_geometry(
        &[1.0e-300, 2.0e-300, 3.0e-300, 4.0e-300],
        &[2.0, 4.0, 6.0, 8.0],
    )
    .unwrap();
    assert_eq!(geometry.reference_x, vec![1.0e-300, 4.0e-300]);
    assert!((geometry.reference_y[0] - 2.0).abs() < 1.0e-12);
    assert!((geometry.reference_y[1] - 8.0).abs() < 1.0e-12);
    assert!(geometry.quartile_x[1] > geometry.quartile_x[0]);
    assert!(geometry.quartile_y[1] > geometry.quartile_y[0]);
}

#[test]
fn finite_opposite_sign_quartiles_do_not_overflow_difference() {
    let data = [-1.7e308, -1.6e308, 1.6e308, 1.7e308];
    let geometry = reference_geometry(&data, &data).unwrap();
    assert_eq!(
        geometry.reference_x,
        data.iter().copied().step_by(3).collect::<Vec<_>>()
    );
    assert!(geometry.reference_y.iter().all(|value| value.is_finite()));
    for (actual, expected) in geometry.reference_y.iter().zip(geometry.reference_x.iter()) {
        assert!((actual / expected - 1.0).abs() < 1.0e-12);
    }
}

#[test]
fn y_quartiles_use_marginal_order_not_x_pair_order() {
    let geometry = reference_geometry(&[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0]).unwrap();
    assert_eq!(geometry.quartile_y, vec![1.75, 3.25]);
}

#[test]
fn convex_quantile_of_large_finite_observations_stays_finite() {
    let values = [1.6e308, 1.7e308];
    let middle = quantile_from_sorted(&values, 0.5);
    assert!(middle.is_finite());
    assert!((middle / 1.65e308 - 1.0).abs() < 1.0e-15);
}

#[test]
fn adjacent_high_and_subnormal_quartiles_keep_their_finite_slope() {
    let high: f64 = 1.0e308;
    let adjacent = f64::from_bits(high.to_bits() + 1);
    let high_slope = quartile_slope(high, adjacent, 1.0, 2.0).unwrap();
    assert!(high_slope.is_finite() && high_slope > 0.0);
    let tiny = f64::from_bits(1);
    assert_eq!(
        quartile_slope(tiny, tiny * 2.0, tiny, tiny * 2.0).unwrap(),
        1.0
    );
}

#[test]
fn unrepresentable_true_reference_slope_is_an_owned_error() {
    let tiny = f64::from_bits(1);
    let err = quartile_slope(0.0, tiny, 0.0, 1.0e308)
        .expect_err("unrepresentable finite-input secant slope");
    assert!(err.message().contains("slope must be finite"));
    let err = reference_geometry(
        &[0.0, tiny, tiny * 2.0, tiny * 3.0],
        &[0.0, 1.0e308, 1.0e308, 1.0e308],
    )
    .expect_err("invalid line must not reach renderer");
    assert!(err.message().contains("slope must be finite"));
}
