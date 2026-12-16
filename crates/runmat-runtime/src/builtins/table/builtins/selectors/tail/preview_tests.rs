use super::*;
use std::{
    cell::Cell,
    future::{poll_fn, Future},
    rc::Rc,
    task::{Context, Poll},
};

#[test]
fn row_preview_keeps_its_original_invocation_after_a_pending_read() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let preview = LocalPreview::capture(&runtime).unwrap();
    let polls = Cell::new(0);
    let read = poll_fn(|_| {
        let polled = polls.get();
        polls.set(polled + 1);
        if polled == 0 {
            Poll::Pending
        } else {
            Poll::Ready(Ok(Value::Num(3.0)))
        }
    });
    let mut stage = std::pin::pin!(preview.wait(read));
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    assert!(stage.as_mut().poll(&mut cx).is_pending());
    assert_eq!(polls.get(), 1);

    let _replacement =
        runtime.scoped_cancellation_token(runmat_execution::CancellationToken::default());
    let Poll::Ready(Err(error)) = stage.as_mut().poll(&mut cx) else {
        panic!("a replacement invocation must not finish an earlier preview");
    };
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    assert!(error
        .message()
        .contains("row preview lost the selected workspace"));
    assert_eq!(polls.get(), 1, "the retired read must not be polled again");
}
