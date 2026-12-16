use super::*;
use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use std::rc::Rc;

#[test]
fn dropout_success_observes_cancellation_but_concurrent_failure_stays_operational() {
    let source = CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    );
    assert!(after_mask(Ok(()), Some(&runtime), "forward").is_ok());
    source.cancel(CancellationReason::User);
    let abandoned = after_mask(Ok(()), Some(&runtime), "forward");
    assert!(matches!(
        abandoned,
        Err(StageExecutionFailure::Abandoned(error))
            if error.gpu_gather_retry == crate::GpuGatherRetry::Never
    ));
    let failure = after_mask::<()>(
        Err(deep_learning_error("forward", "mask provider failed")),
        Some(&runtime),
        "forward",
    );
    assert!(matches!(
        failure,
        Err(StageExecutionFailure::Operational(error))
            if error.message() == "mask provider failed"
    ));
}
