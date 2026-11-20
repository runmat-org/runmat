//! A selected native graphics wait may suspend its exact bound callback. The
//! ordered queue retains the parent, and only the next admitted child can run.

use super::{mutation::MutationSuspension, *};
use std::future::{poll_fn, Future};
use std::task::Poll;

struct CallbackSuspension {
    envelope: Arc<Envelope>,
    cancellation: runmat_execution::cancellation::CancellationToken,
    _mutation: MutationSuspension,
}

fn selection_lost() -> RuntimeError {
    build_runtime_error("waitfor: the selected graphics callback is no longer active")
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:CallbackSelection")
        .build()
}

impl RuntimeGraphicsCallbackQueue {
    fn suspend_current_callback(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<CallbackSuspension>, RuntimeError> {
        if self.is_closed()
            || !self.belongs_to(runtime.local_identity())
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return Err(selection_lost());
        }
        let frames = self.0.active.borrow();
        let Some(frame) = frames.last() else {
            if runtime.graphics_callback_mutation().is_some() {
                return Err(selection_lost());
            }
            // A foreground wait relies on the existing session driver; an
            // installed queue without that driver would leave it pending.
            if !self.0.driving.get() || self.drain_in_progress() {
                return Err(build_runtime_error(
                    "waitfor: the selected session is not driving graphics callbacks",
                )
                .with_builtin("waitfor")
                .with_identifier("RunMat:waitfor:CallbackDriverUnavailable")
                .build());
            }
            return Ok(None);
        };
        let selected = runtime
            .graphics_callback_mutation()
            .ok_or_else(selection_lost)?;
        let parked = frame
            .mutation
            .as_ref()
            .filter(|mutation| mutation.same_scope(&selected))
            .ok_or_else(selection_lost)?;
        if !frame.cancellation.same_generation(&runtime.cancellation())
            || frame.cancellation.is_cancelled()
            || !frame.envelope.claim.is_live()
        {
            return Err(selection_lost());
        }
        if frames.len() >= runtime.callstack_limit() {
            return Err(build_runtime_error(
                "waitfor: graphics callback nesting reached the selected call stack limit",
            )
            .with_builtin("waitfor")
            .with_identifier("RunMat:waitfor:CallbackDepth")
            .build());
        }
        let mutation = parked.suspend().ok_or_else(selection_lost)?;
        Ok(Some(CallbackSuspension {
            envelope: Arc::clone(&frame.envelope),
            cancellation: frame.cancellation.clone(),
            _mutation: mutation,
        }))
    }

    // A wait outcome is sticky, but the suspended callback cannot resume
    // while an admitted child still owns a workspace frame or host receipt.
    pub(in crate::context) async fn drive_selected_graphics_wait<T>(
        &self,
        runtime: &RuntimeContext,
        wait: impl Future<Output = Result<T, RuntimeError>>,
    ) -> Result<T, RuntimeError> {
        let Some(suspension) = self.suspend_current_callback(runtime)? else {
            return wait.await;
        };
        let mut wait = std::pin::pin!(wait);
        let mut cancelled = std::pin::pin!(suspension.cancellation.cancelled());
        let cancellation_error = || {
            crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime))
        };
        let mut result = None;
        loop {
            let prefix = &suspension.envelope;
            let live = || {
                !self.is_closed()
                    && prefix.claim.is_live()
                    && !suspension.cancellation.is_cancelled()
            };
            // If a retirement wakes us mid-child, stop and let the active
            // guard quarantine any unsettled effects before unwinding the parent.
            let step = {
                let mut child = std::pin::pin!(self.dispatch_next(Some(prefix)));
                let mut started_poll = false;
                let mut wake = std::pin::pin!(self.0.wait_wake.notified());
                poll_fn(|cx| {
                    if cancelled.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(cancellation_error()));
                    }
                    if !live() {
                        return Poll::Ready(Err(selection_lost()));
                    }
                    if result.is_none() {
                        match wait.as_mut().poll(cx) {
                            Poll::Ready(Ok(value)) => result = Some(value),
                            Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                            Poll::Pending => {}
                        }
                    }
                    if result.is_some() && !started_poll {
                        return Poll::Ready(Ok(None));
                    }
                    started_poll = true;
                    match child.as_mut().poll(cx) {
                        Poll::Ready(Ok(_)) if suspension.cancellation.is_cancelled() => {
                            Poll::Ready(Err(cancellation_error()))
                        }
                        Poll::Ready(Ok(_)) if !live() => Poll::Ready(Err(selection_lost())),
                        Poll::Ready(step) => Poll::Ready(
                            step.map(Some)
                                .map_err(GraphicsCallbackDriveError::into_runtime_error),
                        ),
                        Poll::Pending => {
                            // An ingress or parent-retirement notification
                            // must not disappear into the independent idle pump.
                            if wake.as_mut().poll(cx).is_ready() {
                                wake.as_mut().set(self.0.wait_wake.notified());
                                cx.waker().wake_by_ref();
                            }
                            Poll::Pending
                        }
                    }
                })
                .await?
            };
            if let Some(value) = result.take() {
                return Ok(value);
            }
            if step == Some(DispatchStep::Empty) {
                let mut wake = std::pin::pin!(self.0.wait_wake.notified());
                let ready = poll_fn(|cx| {
                    if cancelled.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(cancellation_error()));
                    }
                    if !live() {
                        return Poll::Ready(Err(selection_lost()));
                    }
                    if let Poll::Ready(result) = wait.as_mut().poll(cx) {
                        return Poll::Ready(result.map(Some));
                    }
                    wake.as_mut().poll(cx).map(|()| Ok(None))
                })
                .await?;
                if let Some(value) = ready {
                    return Ok(value);
                }
            }
        }
    }

    pub(super) fn nested_scene_admitted(
        &self,
        parent: Option<&Arc<Envelope>>,
        child: &Envelope,
    ) -> bool {
        let (Some(parent), Some(payload)) = (parent, child.payload.as_ref()) else {
            return true;
        };
        let (figure, scene) = payload.figure_and_scene();
        let frames = self.0.active.borrow();
        let Some(frame) = frames
            .last()
            .filter(|frame| Arc::ptr_eq(&frame.envelope, parent))
        else {
            return false;
        };
        frame
            .mutation
            .as_ref()
            .is_some_and(|scope| !scope.selects(figure) || scope.can_delegate(figure, scene))
    }

    pub(super) fn adopt_nested_scene(
        &self,
        parent: Option<&Arc<Envelope>>,
        child: &Envelope,
        mutation: Option<&GraphicsCallbackMutationScope>,
    ) -> bool {
        let (Some(parent), Some(payload)) = (parent, child.payload.as_ref()) else {
            return true;
        };
        let (figure, original) = payload.figure_and_scene();
        let frames = self.0.active.borrow();
        let Some(frame) = frames
            .iter()
            .rev()
            .nth(1)
            .filter(|frame| Arc::ptr_eq(&frame.envelope, parent))
        else {
            return false;
        };
        frame.mutation.as_ref().is_some_and(|scope| {
            !scope.selects(figure)
                || mutation.is_some_and(|child| scope.adopt_child(child, figure, original))
        })
    }
}
