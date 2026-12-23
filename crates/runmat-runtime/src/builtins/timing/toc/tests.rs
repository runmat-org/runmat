use super::*;
use crate::builtins::timing::tic::tic_builtin;
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use std::rc::Rc;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn toc_requires_matching_tic() {
    let error = block_on(toc_builtin(
        Some(runtime()),
        None,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), TOC_ERROR_NO_MATCHING_TIC.identifier);
}

#[test]
fn toc_keeps_latest_and_rejects_foreign_token() {
    let first = runtime();
    let second = runtime();
    let token = block_on(tic_builtin(Some(first.clone()), None)).unwrap();
    let elapsed = block_on(toc_builtin(
        Some(first.clone()),
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![token.clone()]),
    ))
    .unwrap();
    let latest = block_on(toc_builtin(
        Some(first),
        None,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert!(latest >= elapsed);
    let error = block_on(toc_builtin(
        Some(second),
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![token]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), TOC_ERROR_INVALID_HANDLE.identifier);
}

#[test]
fn toc_rejects_double_and_forged_token() {
    let runtime = runtime();
    let token = block_on(tic_builtin(Some(runtime.clone()), None)).unwrap();
    let Value::Int(IntValue::U64(raw)) = token else {
        panic!("uint64")
    };
    for invalid in [Value::Num(raw as f64), Value::Int(IntValue::U64(0))] {
        let error = block_on(toc_builtin(
            Some(runtime.clone()),
            None,
            crate::builtins::common::test_support::builtin_arguments(vec![invalid]),
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), TOC_ERROR_INVALID_HANDLE.identifier);
    }
}

#[test]
fn toc_rejects_extra_inputs_before_state_access() {
    let error = block_on(toc_builtin(
        None,
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Num(0.0),
            Value::Num(0.0),
        ]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), TOC_ERROR_TOO_MANY_INPUTS.identifier);
}

#[test]
fn toc_rejects_extra_outputs_before_state_access() {
    let error = block_on(toc_builtin(
        None,
        Some(2),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), TOC_ERROR_TOO_MANY_OUTPUTS.identifier);
}
