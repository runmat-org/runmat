//! Wait on a selected Figure's lifetime without retaining a registry lock.

use super::{graphics_receiver_valid, observer_registry, FigureHandle, FigureObserverRegistry};
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, ExecutionServiceError};
use crate::BuiltinResult;
use futures::future::poll_fn;
use futures::task::AtomicWaker;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef};
use std::sync::Arc;
use std::task::Poll;

/// Keep the wake registration scoped to one future, including cancellation or
/// drop. The bus uses the number only to route a wake, never to grant access.
struct FigureWaitSubscription {
    registry: &'static FigureObserverRegistry,
    waker: Arc<AtomicWaker>,
}

impl FigureWaitSubscription {
    fn new(handle: FigureHandle) -> Self {
        let registry = observer_registry();
        let waker = Arc::new(AtomicWaker::new());
        registry
            .observers
            .lock()
            .expect("figure observers poisoned")
            .waiters
            .push((handle, Arc::downgrade(&waker)));
        Self { registry, waker }
    }
}

impl Drop for FigureWaitSubscription {
    fn drop(&mut self) {
        let exact = Arc::downgrade(&self.waker);
        self.registry
            .observers
            .lock()
            .expect("figure observers poisoned")
            .waiters
            .retain(|(_, waiter)| !waiter.ptr_eq(&exact));
    }
}

/// The host admits this exact Figure and binds a private invocation token
/// before entering the wait. The process-wide registry cannot grant access.
pub(crate) async fn wait_for_captured_figure_close(
    runtime: &RuntimeContext,
    receiver: GraphicsReceiverRef,
) -> BuiltinResult<()> {
    let original = runtime.cancellation();
    let cancelled =
        || ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime));
    if original.is_cancelled() {
        return Err(cancelled());
    }
    let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
        return Err(invalid_figure());
    };
    if !graphics_receiver_valid(&receiver) {
        return Err(invalid_figure());
    }
    let subscription = FigureWaitSubscription::new(FigureHandle::from(figure));
    await_cancellable_with_token(
        &original,
        poll_fn(|context| {
            subscription.waker.register(context.waker());
            if graphics_receiver_valid(&receiver) {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        }),
    )
    .await
    .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    if !original.same_generation(&runtime.cancellation()) {
        return Err(cancelled());
    }
    Ok(())
}

fn invalid_figure() -> crate::RuntimeError {
    crate::build_runtime_error("waitfor: expected the exact live Figure receiver")
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:SelectedFigureRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::plotting::state::{
        close_figure, figure_graphics_receiver, new_figure_handle, reset_plot_state, select_figure,
    };
    use crate::builtins::plotting::tests::lock_plot_registry;
    use crate::execution::RuntimeExecutionService;
    use futures::task::{waker, ArcWake};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::future::Future;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Context;

    #[derive(Default)]
    struct Wakes(AtomicUsize);

    impl ArcWake for Wakes {
        fn wake_by_ref(arc_self: &Arc<Self>) {
            arc_self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn figure_close_waits_for_the_original_lease_and_releases_its_wake() {
        let _registry = lock_plot_registry();
        reset_plot_state();
        let cancellation = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let handle = new_figure_handle();
        let former = figure_graphics_receiver(handle).unwrap().unwrap();
        let wakes = Arc::new(Wakes::default());
        let waker = waker(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        let forged = GraphicsReceiverRef::issued(former.kind(), former.generation());
        assert!(matches!(
            Box::pin(wait_for_captured_figure_close(&runtime, forged))
                .as_mut()
                .poll(&mut cx),
            Poll::Ready(Err(_))
        ));
        let mut wait = Box::pin(wait_for_captured_figure_close(&runtime, former.clone()));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        let other = new_figure_handle();
        close_figure(Some(other)).unwrap();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        close_figure(Some(handle)).unwrap();
        assert!(wakes.0.load(Ordering::Relaxed) > 0);
        select_figure(handle);
        let successor = figure_graphics_receiver(handle).unwrap().unwrap();
        assert!(!former.shares_lease(&successor));
        assert!(matches!(wait.as_mut().poll(&mut cx), Poll::Ready(Ok(()))));
        assert!(graphics_receiver_valid(&successor));

        let mut abandoned = Box::pin(wait_for_captured_figure_close(&runtime, successor.clone()));
        assert!(abandoned.as_mut().poll(&mut cx).is_pending());
        drop(abandoned);
        let previous = wakes.0.load(Ordering::Relaxed);
        reset_plot_state();
        assert_eq!(wakes.0.load(Ordering::Relaxed), previous);

        select_figure(handle);
        let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
        let mut wait_reset = Box::pin(wait_for_captured_figure_close(&runtime, receiver));
        assert!(wait_reset.as_mut().poll(&mut cx).is_pending());
        reset_plot_state();
        assert!(wakes.0.load(Ordering::Relaxed) > previous);
        assert!(matches!(
            wait_reset.as_mut().poll(&mut cx),
            Poll::Ready(Ok(()))
        ));

        select_figure(handle);
        let receiver = figure_graphics_receiver(handle).unwrap().unwrap();
        let invocation = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        let mut wait_cancel = Box::pin(wait_for_captured_figure_close(
            &invocation,
            receiver.clone(),
        ));
        assert!(wait_cancel.as_mut().poll(&mut cx).is_pending());
        let later = CancellationSource::new();
        let _scope = runtime.scoped_cancellation_token(later.token());
        assert!(cancellation.cancel(CancellationReason::User));
        assert!(matches!(
            wait_cancel.as_mut().poll(&mut cx),
            Poll::Ready(Err(_))
        ));
        assert!(graphics_receiver_valid(&receiver));
        close_figure(Some(handle)).unwrap();
    }
}
