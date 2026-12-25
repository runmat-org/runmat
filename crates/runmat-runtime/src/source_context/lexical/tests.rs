use super::*;
use crate::context::{RuntimeContext, RuntimeServicePorts};
use crate::execution::RuntimeExecutionService;
use crate::source_context::{lease_source_context_in_context, source_info_in_context};
use std::rc::Rc;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn nested_source_identity_binds_execution_and_lexical_provenance() {
    let runtime = runtime();
    let _runtime = runtime.enter();
    let first_outer = lease_source_context_in_context(
        &runtime,
        "first.m",
        Some(Arc::from("/project/first.m")),
        "value = eval('shared');",
    )
    .expect("first outer source");
    let first_nested = lease_nested_source_context_in_context(
        &runtime,
        "<eval>",
        "shared",
        Some(first_outer.source_id()),
    )
    .expect("first nested source");
    let second_outer = lease_source_context_in_context(
        &runtime,
        "second.m",
        Some(Arc::from("/project/second.m")),
        "value = eval('shared');",
    )
    .expect("second outer source");
    let second_nested = lease_nested_source_context_in_context(
        &runtime,
        "<eval>",
        "shared",
        Some(second_outer.source_id()),
    )
    .expect("second nested source");

    let first = first_nested.source_info();
    assert_eq!(first.name.as_ref(), "<eval>");
    assert_eq!(first.fullpath_name.as_deref(), None);
    assert_eq!(first.lexical_file_name(), "first.m");
    assert_eq!(first.lexical_file_fullpath_name(), Some("/project/first.m"));
    assert_ne!(
        first_nested.source_ref().semantic_content_revision(),
        second_nested.source_ref().semantic_content_revision(),
        "the same dynamic text in different lexical files is distinct provenance"
    );

    let child = runtime
        .fork_parallel_lab(RuntimeServicePorts::default())
        .expect("idle session fork");
    drop(first_nested);
    let inherited = source_info_in_context(&child, first.source_id.expect("nested source id"))
        .expect("parallel snapshot retains admitted nested provenance");
    assert_eq!(inherited.name.as_ref(), "<eval>");
    assert_eq!(inherited.lexical_file_name(), "first.m");
}

#[test]
fn unavailable_lexical_source_rejects_before_issuing_nested_identity() {
    let runtime = runtime();
    let unavailable = SourceId(77);
    let error =
        lease_nested_source_context_in_context(&runtime, "<eval>", "untrusted", Some(unavailable))
            .expect_err("unavailable lexical source must fail closed");
    assert!(matches!(
        error,
        NestedSourceIdentityError::SourceUnavailable(source_id)
            if source_id == unavailable
    ));

    let first = lease_source_context_in_context(&runtime, "first.m", None, "first")
        .expect("rejection does not consume source identity");
    assert_eq!(first.source_id(), SourceId(0));
}
