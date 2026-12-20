use super::*;
#[test]
fn logarithmic_argument_preserves_closed_form_tails_below_the_x_frontier() {
    for log_x in [-710.0, -1000.0, -1400.0] {
        let actual = regularized_beta_from_log_x(log_x, 0.5, 1.0);
        assert!((actual / (log_x * 0.5).exp() - 1.0).abs() < 1e-13);
        let actual = regularized_beta_from_log_x(log_x, 0.5, 0.5);
        let expected = 2.0 / std::f64::consts::PI * (log_x * 0.5).exp();
        assert!((actual / expected - 1.0).abs() < 1e-12);
    }
    let actual = regularized_beta_from_log_x(-746.0, 1.0, 1e10);
    assert!((actual / (-746.0 + 1e10f64.ln()).exp() - 1.0).abs() < 1e-12);
    let log_x = f64::MIN_POSITIVE.ln() - 0.5;
    let b = 1e308_f64;
    let expected = -(-(log_x + b.ln()).exp()).exp_m1();
    assert!((regularized_beta_from_log_x(log_x, 1.0, b) - expected).abs() < 1e-13);
    assert_eq!(
        regularized_beta_from_log_x(f64::NEG_INFINITY, 0.5, 1.0),
        0.0
    );
    assert_eq!(regularized_beta_from_log_x(0.0, 0.5, 1.0), 1.0);
    assert!(regularized_beta_from_log_x(f64::NAN, 0.5, 1.0).is_nan());
    assert!(
        (regularized_beta_from_log_x(0.25f64.ln(), 2.0, 3.0) - regularized_beta(0.25, 2.0, 3.0))
            .abs()
            < 1e-14
    );
}
