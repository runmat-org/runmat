use super::*;
#[test]
fn endpoints_wide_convex_coordinates_and_finite_extrapolation_are_preserved() {
    assert_eq!(
        interpolate(-0., 0., 0.).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        interpolate(-0., 0., 1.).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(interpolate(-f64::MAX, f64::MAX, 0.5), Some(0.));
    assert_eq!(interpolate(-2., 2., 1.25), Some(3.));
    assert!(interpolate(-f64::MAX, f64::MAX, 2.).is_none());
    assert!(interpolate(0., 1., f64::NAN).is_none());
}
