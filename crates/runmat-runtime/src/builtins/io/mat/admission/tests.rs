use super::*;
use crate::build_runtime_error;

#[test]
fn cancellation_is_classified_through_wrapped_typed_causes() {
    let inner = build_runtime_error("codec cancelled")
        .with_source(crate::execution::ExecutionServiceError::Cancelled)
        .build();
    let outer = build_runtime_error("MAT: wrapped codec error")
        .with_source(inner)
        .build();
    assert!(typed_cancelled(&outer));
    assert!(!typed_cancelled(
        &build_runtime_error("ordinary failure").build()
    ));
}
