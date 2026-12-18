//! The segregated iteration's convection factors move towards the limiter's value by
//! `limiter::FACTOR_RELAXATION` per outer step, so a cell whose factor responds strongly to its
//! own velocity damps instead of flipping between two states. The accepted factors are the
//! limiter's own.
// The canonical limiter, not the test module of the same name.
use crate::physics::cfd::canonical::limiter;

// The relaxation is a proper damping factor.
const _: () = assert!(limiter::FACTOR_RELAXATION > 0.0 && limiter::FACTOR_RELAXATION < 1.0);

#[test]
fn relaxation_moves_the_factors_towards_the_limiter_and_keeps_its_fixed_point() {
    let previous = vec![[1.0, 0.2, 0.6]];
    let target = vec![[0.4, 0.2, 1.0]];
    let moved = limiter::relax(&previous, &target);
    for k in 0..3 {
        let expected =
            previous[0][k] + limiter::FACTOR_RELAXATION * (target[0][k] - previous[0][k]);
        assert!((moved[0][k] - expected).abs() <= 1e-15);
    }
    assert_eq!(limiter::relax(&target, &target), target);
}
