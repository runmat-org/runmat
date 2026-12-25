use super::*;
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::rc::Rc;

#[test]
fn solver_context_and_budget_retain_the_same_original_cancellation_generation() {
    let original = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        original.token(),
    );
    let mut cooperation = ScalarCooperation::new(OptimSolver::Patternsearch, Some(&runtime));
    let successor = CancellationSource::new();
    let _replacement = runtime.scoped_cancellation_token(successor.token());
    assert!(!runtime.cancellation().same_generation(&original.token()));
    let (selected, budget) = cooperation.runtime_budget();
    assert!(selected
        .unwrap()
        .cancellation()
        .same_generation(&original.token()));
    assert!(budget
        .unwrap()
        .cancellation_token()
        .same_generation(&original.token()));
    original.cancel(CancellationReason::User);
    assert!(cooperation.runtime().unwrap().is_cancelled());
    assert!(!runtime.is_cancelled());
    let error = futures::executor::block_on(cooperation.completed(0)).unwrap_err();
    assert!(crate::runtime_error::error_has_control_cancellation_origin(
        &error
    ));
}
