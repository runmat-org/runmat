use super::{fill_linear_line, summary_value, Summary};

#[test]
fn mixed_signed_zero_midpoint_does_not_inherit_sorted_negative_zero() {
    let median = summary_value(vec![-0.0, 0.0], &Summary::Median);
    assert_eq!(median.to_bits(), 0.0f64.to_bits());
    let mut line = [-0.0, f64::NAN, 0.0];
    fill_linear_line(&mut line, 0, 3, 1);
    assert_eq!(line[1].to_bits(), 0.0f64.to_bits());
}

#[test]
fn finite_summary_extremes_do_not_overflow() {
    for method in [Summary::Mean, Summary::Median] {
        assert_eq!(summary_value(vec![f64::MAX, f64::MAX], &method), f64::MAX);
        assert_eq!(summary_value(vec![-f64::MAX, f64::MAX], &method), 0.0);
        assert_eq!(
            summary_value(vec![f64::from_bits(1), f64::from_bits(1)], &method),
            f64::from_bits(1)
        );
        assert!(summary_value(vec![f64::INFINITY, f64::NEG_INFINITY], &method).is_nan());
        assert_eq!(
            summary_value(vec![f64::INFINITY, f64::INFINITY], &method),
            f64::INFINITY
        );
        assert!(summary_value(vec![-0.0, -0.0], &method).is_sign_negative());
    }
}

#[test]
fn mean_keeps_small_residual_after_large_cancellation_in_any_order() {
    assert_eq!(
        summary_value(
            vec![-1e300, 2_f64.powi(53), 1e300, -0.25, -2_f64.powi(53)],
            &Summary::Mean
        ),
        -0.05
    );
    assert_eq!(
        summary_value(vec![2_f64.powi(51), -3.75, 4.0], &Summary::Mean),
        750_599_937_895_082.8
    );
    assert_eq!(
        summary_value(vec![1.0, 2_f64.powi(-53), 0.0], &Summary::Mean),
        f64::from_bits((1.0_f64 / 3.0).to_bits() + 1)
    );
    for values in [
        vec![f64::MAX, 1.0, -f64::MAX],
        vec![-f64::MAX, f64::MAX, 1.0],
        vec![1.0, -f64::MAX, f64::MAX],
    ] {
        assert_eq!(summary_value(values, &Summary::Mean), 1.0 / 3.0);
    }
    for values in [
        vec![f64::MAX, -f64::MAX, f64::MIN_POSITIVE],
        vec![f64::MIN_POSITIVE, f64::MAX, -f64::MAX],
    ] {
        assert_eq!(
            summary_value(values, &Summary::Mean),
            f64::MIN_POSITIVE / 3.0
        );
    }
    assert_eq!(
        summary_value(vec![f64::MAX, f64::MAX, -f64::MAX], &Summary::Mean),
        f64::MAX / 3.0
    );
    assert_eq!(
        summary_value(
            vec![f64::MAX, f64::MAX, -f64::MAX, 1.0, -f64::MAX],
            &Summary::Mean
        ),
        0.2
    );
    let mut subnormal_after_overflow = vec![f64::MAX, f64::MAX, -f64::MAX, -f64::MAX];
    subnormal_after_overflow.extend(std::iter::repeat_n(f64::from_bits(1), 5));
    assert_eq!(
        summary_value(subnormal_after_overflow, &Summary::Mean),
        f64::from_bits(1)
    );
}

#[test]
fn linear_fill_keeps_finite_midpoints_and_strided_lines() {
    let mut adjacent_subnormals = [f64::from_bits(1), f64::NAN, f64::from_bits(2)];
    fill_linear_line(&mut adjacent_subnormals, 0, 3, 1);
    assert_eq!(adjacent_subnormals[1], f64::from_bits(2));
    let mut data = vec![-f64::MAX, 42.0, f64::NAN, 43.0, f64::MAX, 44.0];
    fill_linear_line(&mut data, 0, 3, 2);
    assert_eq!(data, [-f64::MAX, 42.0, 0.0, 43.0, f64::MAX, 44.0]);

    for endpoint in [f64::MAX, f64::from_bits(1), -0.0] {
        let mut line = [endpoint, f64::NAN, endpoint];
        fill_linear_line(&mut line, 0, 3, 1);
        assert_eq!(line[1], endpoint);
        if endpoint == 0.0 {
            assert!(line[1].is_sign_negative());
        }
    }
    let mut infinities = [f64::INFINITY, f64::NAN, f64::INFINITY];
    fill_linear_line(&mut infinities, 0, 3, 1);
    assert_eq!(infinities[1], f64::INFINITY);

    let mut opposite_infinities = [f64::NEG_INFINITY, f64::NAN, f64::INFINITY];
    fill_linear_line(&mut opposite_infinities, 0, 3, 1);
    assert!(opposite_infinities[1].is_nan());

    let mut long_run = [-f64::MAX, f64::NAN, f64::NAN, f64::MAX];
    fill_linear_line(&mut long_run, 0, 4, 1);
    assert!(long_run[1].is_finite() && long_run[2].is_finite());
    assert!(long_run[1] < 0.0 && long_run[2] > 0.0);
    assert!(((long_run[1] + long_run[2]) / f64::MAX).abs() < f64::EPSILON);
}
