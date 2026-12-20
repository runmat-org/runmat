use super::*;
use crate::builtins::math::optim::quadrature::QuadratureIdentity;

#[test]
fn real_waypoints_normalize_order_and_skip_duplicate_intervals() {
    let mut cooperation = QuadratureCooperation::new(QuadratureIdentity::Integral, None);
    let segments = futures::executor::block_on(real_segments(
        1.0,
        0.0,
        &[
            Complex::new(0.75, 0.0),
            Complex::new(0.25, 0.0),
            Complex::new(0.25, 0.0),
        ],
        &mut cooperation,
    ))
    .expect("ordered finite path");
    assert_eq!(segments.len(), 3);
    assert!(matches!(segments[0].domain, OpenDomain::Finite));
    assert_eq!((segments[0].a, segments[0].b), (0.0, 0.25));
    assert_eq!((segments[1].a, segments[1].b), (0.25, 0.75));
    assert_eq!((segments[2].a, segments[2].b), (0.75, 1.0));
    assert!(futures::executor::block_on(real_segments(
        0.0,
        1.0,
        &[Complex::new(2.0, 0.0)],
        &mut cooperation,
    ))
    .is_err());
    assert!(futures::executor::block_on(real_segments(
        0.0,
        1.0,
        &[Complex::new(0.5, 1.0)],
        &mut cooperation,
    ))
    .is_err());
    let normalized = futures::executor::block_on(real_segments(
        0.0,
        1.0,
        &[Complex::new(0.75, 0.0), Complex::new(0.25, 0.0)],
        &mut cooperation,
    ))
    .expect("unordered real waypoints form an initial mesh");
    assert_eq!(normalized.len(), 3);
    assert_eq!((normalized[0].a, normalized[0].b), (0.0, 0.25));
    assert_eq!((normalized[1].a, normalized[1].b), (0.25, 0.75));
    assert_eq!((normalized[2].a, normalized[2].b), (0.75, 1.0));
}

#[test]
fn improper_paths_use_open_tails_and_finite_waypoint_spans() {
    let mut cooperation = QuadratureCooperation::new(QuadratureIdentity::Integral, None);
    let segments = futures::executor::block_on(real_segments(
        f64::NEG_INFINITY,
        f64::INFINITY,
        &[Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)],
        &mut cooperation,
    ))
    .expect("improper path");
    assert_eq!(segments.len(), 3);
    assert!(matches!(segments[0].domain, OpenDomain::LeftInfinite { bound } if bound == 1.0));
    assert!(matches!(segments[1].domain, OpenDomain::Finite));
    assert_eq!((segments[1].a, segments[1].b), (1.0, 2.0));
    assert!(matches!(segments[2].domain, OpenDomain::RightInfinite { bound } if bound == 2.0));
}
