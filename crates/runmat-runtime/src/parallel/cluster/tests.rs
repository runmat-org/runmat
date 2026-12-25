use super::*;
use std::rc::Rc;

#[test]
fn timed_wait_retires_only_the_wait_and_preserves_completion_and_cancellation() {
    use std::cell::Cell;
    use std::time::Duration;
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let context = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        cancellation.token(),
    );
    let dropped = Rc::new(Cell::new(false));
    struct RetainedWait(Rc<Cell<bool>>);
    impl Drop for RetainedWait {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }
    let retained = RetainedWait(dropped.clone());
    let unfinished = async move {
        let _retained = retained;
        std::future::pending::<BuiltinResult<()>>().await
    };
    assert!(!futures::executor::block_on(wait_with_deadline(
        &context,
        unfinished,
        Some(Duration::ZERO)
    ))
    .unwrap());
    assert!(dropped.get());
    assert!(
        !cancellation.token().is_cancelled(),
        "timeout must not cancel the job/session authority"
    );
    assert!(futures::executor::block_on(wait_with_deadline(
        &context,
        std::future::ready(Ok(())),
        Some(Duration::ZERO)
    ))
    .unwrap());
    assert!(terminal_for_wait(ExecutionHandleState::Cancelled, true).unwrap());
    assert!(terminal_for_wait(ExecutionHandleState::Failed, true).is_err());
    assert!(terminal_for_wait(ExecutionHandleState::Failed, false).unwrap());
    cancellation.cancel(runmat_execution::CancellationReason::User);
    assert!(futures::executor::block_on(wait_with_deadline(
        &context,
        std::future::pending(),
        Some(Duration::ZERO)
    ))
    .is_err());
}

#[test]
fn local_cluster_requires_a_real_durable_service_and_never_creates_a_pool() {
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let arguments =
        crate::call::BuiltinArguments::from_borrowed(&[Value::string("Processes")], Some(&context))
            .unwrap();
    let failure = futures::executor::block_on(select(&context, arguments.view())).unwrap_err();
    assert!(failure.to_string().contains("durable-job supervisor"));
    assert!(context.execution().current_pool().unwrap().is_none());
}

#[test]
fn unknown_profiles_are_not_reinterpreted_as_local() {
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let arguments =
        crate::call::BuiltinArguments::from_borrowed(&[Value::string("remote")], Some(&context))
            .unwrap();
    let failure = futures::executor::block_on(select(&context, arguments.view())).unwrap_err();
    assert!(failure
        .to_string()
        .contains("not Processes or a saved profile"));
}
