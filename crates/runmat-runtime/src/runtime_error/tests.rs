use super::*;
use crate::context::{RuntimeContext, RuntimeContextGuard};
use crate::execution::RuntimeExecutionService;
use std::error::Error;
use std::rc::Rc;

#[test]
fn semantic_errors_use_the_active_session_namespace() {
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    context.set_error_namespace("Acme");
    let _scope = RuntimeContextGuard::enter(context);

    assert_eq!(
        semantic_error("MATLAB:badsubscript", "bad index").identifier(),
        Some("Acme:badsubscript")
    );
    assert_eq!(
        semantic_error("IndexOutOfBounds", "bad index").identifier(),
        Some("Acme:IndexOutOfBounds")
    );
}

#[test]
fn control_cancellation_follows_retained_runtime_owners_but_not_text() {
    let original = crate::execution::ExecutionServiceError::Cancelled.into_runtime_error();
    let retained: RuntimeErrorOwner = original.into();
    let outward = RuntimeError::from_shared_original(retained.clone());
    assert!(error_has_control_cancellation_origin(&outward));

    let coincidental = build_runtime_error("execution was cancelled")
        .with_identifier("RunMat:parallel:Cancelled")
        .with_source(std::io::Error::other("ordinary language failure"))
        .build();
    assert!(!error_has_control_cancellation_origin(&coincidental));
}

#[test]
fn typed_source_alone_does_not_mint_control_origin() {
    let checkpoint = build_runtime_error("checkpoint stopped")
        .with_source(
            crate::context::host_allocation::HostAllocationError::Resource(
                crate::context::host_effect::HostEffectAllocationError::Cancelled,
            ),
        )
        .build();
    assert!(!error_has_control_cancellation_origin(&checkpoint));
}

#[test]
fn semantic_source_keeps_the_original_diagnostic_lease_until_wrapper_drop() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Debug)]
    struct Lease(Arc<AtomicUsize>);
    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    context.set_error_namespace("Acme");
    let _scope = RuntimeContextGuard::enter(context);
    let drops = Arc::new(AtomicUsize::new(0));
    let original = build_runtime_error("typed inner")
        .with_identifier("Acme:Inner")
        .with_retained_diagnostic_allocation(runmat_async::RetainedDiagnosticAllocation::Owned(
            Box::new(Lease(drops.clone())),
        ))
        .build();
    let wrapped =
        semantic_error_with_source("RunMat:Workspace:LexicalPublication", "outer", original);
    assert_eq!(
        wrapped.identifier(),
        Some("Acme:Workspace:LexicalPublication")
    );
    assert_eq!(
        wrapped
            .source()
            .and_then(|source| source.downcast_ref::<RuntimeError>())
            .and_then(RuntimeError::identifier),
        Some("Acme:Inner")
    );
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(wrapped);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn caught_exception_materialization_preserves_structured_and_legacy_errors() {
    let structured = semantic_error("IndexOutOfBounds", "bad index");
    let exception = exception_from_error(structured);
    assert_eq!(exception.identifier, "RunMat:IndexOutOfBounds");
    assert_eq!(exception.message, "bad index");

    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    context.set_error_namespace("Acme");
    let _scope = RuntimeContextGuard::enter(context);
    let legacy = crate::build_runtime_error("legacy detail").build();
    let exception = exception_from_error(legacy);
    assert_eq!(exception.identifier, "Acme:error");
    assert_eq!(exception.message, "legacy detail");
}

#[test]
fn rethrow_preserves_original_frames_policy_and_downcastable_source() {
    let original = build_runtime_error("inner failure")
        .with_identifier("RunMat:diagnostics:Inner")
        .with_builtin("source")
        .with_call_frames(vec![CallFrame {
            function: "origin".into(),
            source_id: Some(7),
            span: Some((3, 8)),
            source_owner: None,
            diagnostic_source: None,
        }])
        .with_span((3, 5).into())
        .with_phase("execution")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .with_failure_origin(RuntimeFailureOrigin::LanguageEvaluation)
        .with_source(std::io::Error::other("typed original cause"))
        .build();
    let caught = exception_from_error(original);
    assert!(caught
        .stack
        .iter()
        .map(runmat_value::Utf8Text::as_str)
        .eq(["origin"]));
    let detail =
        runmat_value::MException::new("RunMat:diagnostics:Detail".into(), "authored detail".into());
    let appended = add_exception_cause_in_context(None, &caught, &detail).unwrap();
    assert!(caught.causes.as_slice().is_empty());
    assert_ne!(appended, caught);
    assert!(RuntimeErrorOwner::ptr_eq(
        caught.original().unwrap(),
        appended.original().unwrap()
    ));
    let fresh = throw_exception(appended.clone());
    assert_eq!(fresh.identifier(), Some("RunMat:diagnostics:Inner"));
    assert_eq!(fresh.message(), "inner failure");
    assert!(fresh.span.is_none() && fresh.context.call_frames.is_empty());
    assert!(!fresh.exception_stack_is_preserved());
    let current_source = fresh
        .source()
        .unwrap()
        .downcast_ref::<SharedRuntimeErrorSource>()
        .expect("throw retains the exact prior diagnostic as a distinct source");
    assert_eq!(
        current_source.original().context.call_frames[0].source_id,
        Some(7)
    );
    assert!(current_source
        .original()
        .source()
        .unwrap()
        .is::<std::io::Error>());
    assert_eq!(
        exception_from_error(fresh).causes.as_slice().as_ptr(),
        appended.causes.as_slice().as_ptr(),
    );
    let reraised = error_from_exception(appended.clone());
    assert_eq!(reraised.identifier(), Some("RunMat:diagnostics:Inner"));
    assert_eq!(reraised.context.call_frames[0].source_id, Some(7));
    assert_eq!(reraised.context.phase.as_deref(), Some("execution"));
    assert_eq!(reraised.gpu_gather_retry, GpuGatherRetry::Never);
    assert_eq!(
        reraised.failure_origin,
        RuntimeFailureOrigin::LanguageEvaluation
    );
    let shared = reraised
        .source()
        .unwrap()
        .downcast_ref::<runmat_async::SharedRuntimeErrorSource>()
        .expect("exact original runtime error owner");
    assert!(shared.original().source().unwrap().is::<std::io::Error>());
    assert!(shared.original().authored_exception_causes().is_none());
    let recaught = exception_from_error(reraised);
    assert_eq!(recaught.causes.as_slice(), &[detail]);
    assert_eq!(
        recaught.causes.as_slice().as_ptr(),
        appended.causes.as_slice().as_ptr(),
        "catch and rethrow retain the exact appended child owner"
    );
}

#[test]
fn uniquely_owned_rethrow_recovers_exact_original_without_wrapper() {
    let original = build_runtime_error("inner failure")
        .with_identifier("RunMat:diagnostics:Inner")
        .with_source(std::io::Error::other("distinctive original cause"))
        .build();
    let reraised = error_from_exception(exception_from_error(original));
    assert!(reraised.source().unwrap().is::<std::io::Error>());
}
