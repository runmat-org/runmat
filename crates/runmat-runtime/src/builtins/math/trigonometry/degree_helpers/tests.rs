use super::*;

#[test]
fn reduce_degrees_handles_canonical_angles() {
    assert_eq!(reduce_degrees(0.0), Some(0.0));
    assert_eq!(reduce_degrees(30.0), Some(30.0));
    assert_eq!(reduce_degrees(90.0), Some(90.0));
    assert_eq!(reduce_degrees(180.0), Some(180.0));
    assert_eq!(reduce_degrees(-180.0), Some(180.0));
    assert_eq!(reduce_degrees(270.0), Some(-90.0));
    assert_eq!(reduce_degrees(-270.0), Some(90.0));
    assert_eq!(reduce_degrees(360.0), Some(0.0));
    assert_eq!(reduce_degrees(-360.0), Some(0.0));
    assert_eq!(reduce_degrees(720.0), Some(0.0));
    assert_eq!(reduce_degrees(-30.0), Some(-30.0));
}

#[test]
fn reduce_degrees_rejects_nonfinite() {
    assert!(reduce_degrees(f64::NAN).is_none());
    assert!(reduce_degrees(f64::INFINITY).is_none());
    assert!(reduce_degrees(f64::NEG_INFINITY).is_none());
}
