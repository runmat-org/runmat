use super::*;
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use std::rc::Rc;

#[test]
fn tic_returns_session_owned_uint64_token() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let Value::Int(IntValue::U64(first)) =
        block_on(tic_builtin(Some(runtime.clone()), None)).unwrap()
    else {
        panic!("expected uint64 token")
    };
    let Value::Int(IntValue::U64(second)) =
        block_on(tic_builtin(Some(runtime.clone()), None)).unwrap()
    else {
        panic!("expected uint64 token")
    };
    assert_ne!(first, second);
    assert!(runtime
        .state()
        .timing
        .borrow()
        .start_for(crate::context::StopwatchToken::from_raw(first))
        .is_some());
    assert!(runtime
        .state()
        .timing
        .borrow()
        .start_for(crate::context::StopwatchToken::from_raw(second))
        .is_some());
}

#[test]
fn unobserved_tic_retains_only_latest_start() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    for _ in 0..1000 {
        block_on(tic_builtin(Some(runtime.clone()), Some(0))).unwrap();
    }
    assert!(runtime.state().timing.borrow().latest_start().is_some());
    let foreign = crate::context::StopwatchToken::from_raw(0);
    assert!(runtime.state().timing.borrow().start_for(foreign).is_none());
}
