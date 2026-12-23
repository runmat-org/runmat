use super::*;
#[test]
fn finite_overflow_stable_gains_and_three_success_transition_are_distinct() {
    assert_eq!(relative_decrease(f64::MAX, -f64::MAX), Some(2.0));
    assert_eq!(relative_decrease(0.0, -f64::MAX), Some(f64::MAX));
    assert_eq!(relative_decrease(f64::INFINITY, 0.0), None);
    let mut state = Transitions::new(1.0).unwrap();
    assert_eq!(state.successful(1.0, 1.0, 1.0 - 1e-6).unwrap(), 1.0);
    assert_eq!(state.successful(1.0, 1.0, 1.0 - 1e-6).unwrap(), 1.0);
    assert_eq!(state.successful(1.0, 1.0, 1.0 - 1e-6).unwrap(), 1.5);
    assert_eq!(state.successful(2.0, 1.0, 1.0 - 1e-6).unwrap(), 2.0);
    assert_eq!(state.unsuccessful(), 0.5);
    assert_eq!(state.successful(1.0, 1.0, 0.5).unwrap(), 2.0);
    assert!(state.successful(1.0, 1.0, 1.0).is_err());
}
