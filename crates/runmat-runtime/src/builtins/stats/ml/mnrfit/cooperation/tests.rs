use super::*;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use std::rc::Rc;

#[test]
fn active_fit_keeps_its_invocation_token_across_context_rebinding() {
    let original = CancellationSource::new();
    let context = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        original.token(),
    );
    let fit = FitCooperation::new(Some(&context));
    let replacement = CancellationSource::new();
    context.replace_cancellation_token(replacement.token());
    replacement.cancel(CancellationReason::User);
    fit.check()
        .expect("later generation must not cancel the active fit");
    original.cancel(CancellationReason::User);
    assert!(fit.check().is_err());
}
