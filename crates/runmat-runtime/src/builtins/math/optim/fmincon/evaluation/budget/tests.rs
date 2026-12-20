use super::*;
#[test]
fn one_point_can_call_both_functions_without_doubling_public_budget() {
    let mut budget = Budget::new(2);
    assert!(budget.begin_point());
    budget.completed_objective();
    budget.completed_constraints();
    assert_eq!(budget.counts().points, 1);
    assert_eq!(budget.counts().objective_calls, 1);
    assert_eq!(budget.counts().constraint_calls, 1);
    assert!(!budget.permits_sweep_and_trial(1));
    assert!(budget.begin_point());
    budget.completed_constraints();
    assert!(!budget.begin_point());
    assert_eq!(budget.counts().points, 2);
    assert_eq!(budget.counts().constraint_calls, 2);
    assert!(!Budget::new(0).begin_point());
    assert!(!budget.permits_sweep_and_trial(usize::MAX));
}
