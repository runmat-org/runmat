use super::*;
use std::error::Error;

#[test]
fn committed_child_range_makes_later_failure_terminal() {
    let error = after_stream_commit("randi", error("randi", "sample allocation failed"));
    let source = error.source().expect("typed stream effect source");
    let typed = source
        .downcast_ref::<runmat_accelerate_api::ProviderExecutionError>()
        .expect("provider execution disposition");
    assert!(typed.is_after_effect());
    assert!(!typed.is_unsupported());
}
