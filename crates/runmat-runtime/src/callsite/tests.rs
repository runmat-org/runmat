use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use std::rc::Rc;
use std::task::{Context, Poll};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn interleaved_pending_input_callsites_restore_each_session() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let future = |source: usize| {
        with_function_input_callsite(
            Some(CallsiteInfo {
                source_id: Some(SourceId(source)),
                arg_spans: vec![Span {
                    start: source,
                    end: source + 1,
                }]
                .into(),
            }),
            std::future::poll_fn(move |_| {
                let current =
                    current_function_input_callsite().expect("callsite active only during poll");
                assert_eq!(current.source_id, Some(SourceId(source)));
                Poll::<()>::Pending
            }),
        )
    };
    let mut first = Box::pin(first.scope(future(1)));
    let mut second = Box::pin(second.scope(future(2)));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(first.as_mut().poll(&mut context).is_pending());
    assert!(current_function_input_callsite().is_none());
    assert!(second.as_mut().poll(&mut context).is_pending());
    assert!(current_function_input_callsite().is_none());
    drop(first);
    assert!(second.as_mut().poll(&mut context).is_pending());
    drop(second);
    assert!(current_function_input_callsite().is_none());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn ordinary_callsite_is_not_ambient_while_builtin_future_is_pending() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let info = CallsiteInfo {
        source_id: Some(SourceId(9)),
        arg_spans: vec![Span { start: 1, end: 2 }].into(),
    };
    let mut pending = Box::pin(runtime.scope(with_callsite(
        Some(info.clone()),
        std::future::poll_fn(move |_| {
            assert_eq!(current_callsite(), Some(info.clone()));
            Poll::<()>::Pending
        }),
    )));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(pending.as_mut().poll(&mut context).is_pending());
    assert!(current_callsite().is_none());
    drop(pending);
    assert!(current_callsite().is_none());
}
