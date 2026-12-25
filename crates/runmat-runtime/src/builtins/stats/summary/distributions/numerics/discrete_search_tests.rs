use super::*;
use std::cell::Cell;

#[test]
fn discrete_inverse_preserves_cdf_crossing_and_wide_endpoint() {
    let binomial = binoinv_scalar(0.75, 10.0, 0.5, || Ok(())).unwrap();
    assert_eq!(binomial, 6.0);
    assert!(binocdf_scalar(binomial - 1.0, 10.0, 0.5, DistributionTail::Lower) < 0.75);
    assert!(binocdf_scalar(binomial, 10.0, 0.5, DistributionTail::Lower) >= 0.75);

    let poisson = poissinv_scalar(0.8, 3.0, || Ok(())).unwrap();
    assert_eq!(poisson, 4.0);
    assert!(poisscdf_scalar(poisson - 1.0, 3.0) < 0.8);
    assert!(poisscdf_scalar(poisson, 3.0) >= 0.8);

    let wide_trials = (1_u64 << 54) as f64;
    assert_eq!(
        binoinv_scalar(1.0, wide_trials, 0.5, || Ok(())).unwrap(),
        wide_trials
    );
}

#[test]
fn wide_representable_threshold_progresses_and_polls() {
    let threshold = f64::from_bits(((1_u64 << 54) as f64).to_bits() + 3);
    let polls = Cell::new(0);
    let result = distribution_math::first_representable_discrete_quantile(
        0.5,
        threshold * 2.0,
        |value| if value >= threshold { 1.0 } else { 0.0 },
        &|| {
            polls.set(polls.get() + 1);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(result, threshold);
    assert!(polls.get() > 1);
    assert!(
        polls.get() <= 70,
        "ordered-float bisection must make progress"
    );
}

#[test]
fn discrete_search_propagates_cooperative_cancellation() {
    let polls = Cell::new(0);
    let error = distribution_math::first_representable_discrete_quantile(
        0.5,
        1.0e18,
        |value| if value >= 1.0e16 { 1.0 } else { 0.0 },
        &|| {
            polls.set(polls.get() + 1);
            if polls.get() > 2 {
                Err(normal_error("icdf", "icdf: cancelled"))
            } else {
                Ok(())
            }
        },
    )
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:icdf:InvalidArgument"));
}
