use super::RuntimeInvocationArity;
use crate::context::RuntimeContext;
use std::rc::Rc;

#[test]
fn sibling_call_arity_is_selected_by_context_not_mutated_session_state() {
    let execution = Rc::new(crate::execution::RuntimeExecutionService::new());
    let parent = RuntimeContext::new(execution);
    let first = parent
        .clone()
        .with_invocation_arity(RuntimeInvocationArity::function(2, 1));
    let second = parent
        .clone()
        .with_invocation_arity(RuntimeInvocationArity::function(3, 0));
    assert_eq!(parent.invocation_arity(), None);
    assert_eq!(
        first
            .invocation_arity()
            .and_then(RuntimeInvocationArity::function_counts),
        Some((2, 1))
    );
    assert_eq!(
        second
            .invocation_arity()
            .and_then(RuntimeInvocationArity::function_counts),
        Some((3, 0))
    );
    assert_eq!(RuntimeInvocationArity::Script.function_counts(), None);
    assert_eq!(RuntimeInvocationArity::Script.intrinsic_counts(), (0, 0));
    let lab = second
        .fork_parallel_lab(crate::context::RuntimeServicePorts::default())
        .expect("idle session fork");
    assert_eq!(
        lab.invocation_arity(),
        Some(RuntimeInvocationArity::function(3, 0))
    );
}
