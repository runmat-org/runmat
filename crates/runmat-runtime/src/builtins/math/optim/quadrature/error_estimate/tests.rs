use super::*;

#[test]
fn roundoff_floor_does_not_accept_unearned_huge_cancellation() {
    let huge = ScaledEstimate::from_f64(1.0e300);
    let error = adjusted_error(ScaledEstimate::from_f64(0.0), huge, huge);
    assert!(error.to_f64().expect("representable floor") > 1.0e285);
}

#[test]
fn resasc_modulates_small_embedded_difference_without_below_floor_claim() {
    let error = adjusted_error(
        ScaledEstimate::from_f64(1.0e-10),
        ScaledEstimate::from_f64(1.0),
        ScaledEstimate::from_f64(1.0),
    );
    let value = error.to_f64().expect("representable estimate");
    assert!(value > ROUNDOFF_FACTOR);
    assert!(value < 1.0e-10);
}
