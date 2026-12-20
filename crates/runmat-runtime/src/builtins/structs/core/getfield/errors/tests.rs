use super::*;
use crate::runtime_error::RuntimeFailureOrigin;
use std::error::Error;

#[test]
fn remapping_preserves_control_text_and_direct_typed_source_without_rewrapping() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    runtime.set_error_namespace("SelectedGetfield");
    let mappers: [fn(RuntimeError, Option<&str>) -> RuntimeError; 2] = [remap, remap_index];
    for map in mappers {
        for prefix in [None, Some("getfield: ")] {
            let original = crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(&runtime));
            let message = original.message.as_ptr();
            let identifier = original.identifier.as_ref().unwrap().as_ptr();
            let source = original.source().unwrap() as *const (dyn Error + 'static);
            let error = map(original, prefix);
            assert_eq!(error.identifier(), Some("SelectedGetfield:Cancelled"));
            assert_eq!(
                error.failure_origin(),
                RuntimeFailureOrigin::ExecutionControlCancellation
            );
            assert_eq!(error.message.as_ptr(), message);
            assert_eq!(error.identifier.as_ref().unwrap().as_ptr(), identifier);
            assert!(std::ptr::eq(error.source().unwrap(), source));
            assert!(matches!(
                error
                    .source()
                    .unwrap()
                    .downcast_ref::<crate::execution::ExecutionServiceError>(),
                Some(crate::execution::ExecutionServiceError::Cancelled)
            ));
        }
    }
}

#[test]
fn ordinary_presentation_keeps_existing_origin_and_does_not_infer_control_from_text() {
    let original = build_runtime_error("ordinary failure")
        .with_identifier("SelectedGetfield:Cancelled")
        .with_failure_origin(RuntimeFailureOrigin::LanguageEvaluation)
        .with_source(std::io::Error::other("ordinary source"))
        .build();
    let message = original.message.as_ptr();
    let direct = remap(original, None);
    assert_eq!(direct.message.as_ptr(), message);
    assert!(direct.source().unwrap().is::<std::io::Error>());

    let prefixed = remap(direct, Some("getfield: "));
    assert_eq!(prefixed.message(), "getfield: ordinary failure");
    assert_eq!(prefixed.identifier(), Some("SelectedGetfield:Cancelled"));
    assert_eq!(
        prefixed.failure_origin(),
        RuntimeFailureOrigin::LanguageEvaluation
    );
    assert!(!crate::runtime_error::error_has_control_cancellation_origin(&prefixed));
    let indexed = remap_index(prefixed, Some("getfield: "));
    assert_eq!(indexed.identifier(), GETFIELD_ERROR_INTERNAL.identifier);
    assert_eq!(
        indexed.failure_origin(),
        RuntimeFailureOrigin::LanguageEvaluation
    );
    assert!(indexed.source().unwrap().is::<RuntimeError>());
}
