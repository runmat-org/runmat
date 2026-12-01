//! Public `waitfor` through builtin dispatch (waitfor.html, R2026a).
use super::*;
use crate::builtins::plotting::state::{
    close_figure, figure_graphics_receiver, graphics_receiver_object, new_figure_handle,
};
use crate::builtins::plotting::tests::{ensure_plot_test_env, lock_plot_registry};
use crate::execution::RootedValue;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

type Call<'a> = Pin<Box<dyn Future<Output = Result<RootedValue, RuntimeError>> + 'a>>;

fn call<'a>(runtime: &'a RuntimeContext, args: &'a [Value], outputs: usize) -> Call<'a> {
    Box::pin(crate::call_builtin_async_with_outputs_in_context(
        runtime, "waitfor", args, outputs,
    ))
}

fn identifier(result: Result<RootedValue, RuntimeError>) -> Option<String> {
    result
        .err()
        .and_then(|error| error.identifier().map(str::to_owned))
}

/// waitfor(obj), waitfor(obj,propname) and waitfor(obj,propname,propvalue)
/// return immediately for a closed Figure or an invalid handle, without a
/// graphics host; a live Figure without a host reports the missing host.
#[test]
fn waitfor_closed_and_invalid_graphics_handles_return_immediately_without_a_host() {
    let _guard = lock_plot_registry();
    ensure_plot_test_env();
    runmat_gc::gc_test_context(|| {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let _scope = runtime.enter();
        let figure = new_figure_handle();
        let receiver = figure_graphics_receiver(figure).unwrap().unwrap();
        let object = graphics_receiver_object(receiver).unwrap().unwrap();
        // A live Figure in a session without a graphics host can never close.
        assert!(futures::executor::block_on(call(
            &runtime,
            std::slice::from_ref(object.value()),
            0
        ))
        .is_err());
        close_figure(Some(figure)).unwrap();
        let closed = object.value().clone();
        let invalid = Value::Num(98765.0);
        let one = [closed.clone()];
        let two = [closed.clone(), Value::from("Visible")];
        let three = [closed, Value::from("Visible"), Value::from("on")];
        let numeric = [invalid.clone()];
        let numeric_three = [invalid, Value::from("Name"), Value::from("x")];
        let cases: [&[Value]; 5] = [&one, &two, &three, &numeric, &numeric_three];
        for args in cases {
            futures::executor::block_on(call(&runtime, args, 0)).unwrap();
        }
    });
}

#[test]
fn waitfor_rejects_invalid_calls_before_waiting() {
    let _guard = lock_plot_registry();
    runmat_gc::gc_test_context(|| {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let _scope = runtime.enter();
        let invalid = Some("RunMat:waitfor:InvalidArguments".to_owned());
        assert_eq!(
            identifier(futures::executor::block_on(call(&runtime, &[], 0))),
            invalid
        );
        assert_eq!(
            identifier(futures::executor::block_on(call(
                &runtime,
                &[Value::from("not a handle")],
                0
            ))),
            invalid
        );
        let four = [
            Value::Num(1.0),
            Value::from("a"),
            Value::from("b"),
            Value::Num(2.0),
        ];
        assert_eq!(
            identifier(futures::executor::block_on(call(&runtime, &four, 0))),
            invalid
        );
        assert_eq!(
            identifier(futures::executor::block_on(call(
                &runtime,
                &[Value::Num(98765.0)],
                1
            ))),
            Some("RunMat:waitfor:TooManyOutputs".to_owned())
        );
    });
}

/// waitfor(h) on an ordinary handle object returns when it is deleted, and
/// immediately once it is deleted.
#[test]
fn waitfor_ordinary_handle_returns_when_deleted() {
    let _guard = lock_plot_registry();
    runmat_gc::gc_test_context(|| {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let _scope = runtime.enter();
        let object = RootedValue::new(
            futures::executor::block_on(crate::new_handle_object_builtin("handle".into())).unwrap(),
        )
        .unwrap();
        let args = [object.value().clone()];
        let mut waiting = call(&runtime, &args, 0);
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(waiting.as_mut().poll(&mut cx).is_pending());
        futures::executor::block_on(crate::call_builtin_async_with_outputs_in_context(
            &runtime,
            "delete",
            std::slice::from_ref(object.value()),
            0,
        ))
        .unwrap();
        assert!(matches!(waiting.as_mut().poll(&mut cx), Poll::Ready(Ok(_))));
        futures::executor::block_on(call(&runtime, &args, 0)).unwrap();
    });
}
