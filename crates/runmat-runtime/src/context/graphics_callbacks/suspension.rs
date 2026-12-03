//! Native and Browser callback-processing boundaries may suspend their exact
//! bound callback. The same ordered queue owns the parent and admitted child.

use super::{mutation::MutationSuspension, *};
use std::future::{poll_fn, Future};
use std::task::Poll;

struct CallbackSuspension {
    frame: CallbackFrameId,
    receiver: GraphicsReceiverRef,
    cancellation: runmat_execution::cancellation::CancellationToken,
    source: SuspensionSource,
}

enum SuspensionSource {
    Host {
        claim: Arc<CallbackClaim>,
        _mutation: MutationSuspension,
    },
    #[cfg(feature = "app-ui")]
    Foreground {
        lifecycle: Rc<ForegroundLifecycle>,
        interruptible: bool,
        _guard: super::foreground::ForegroundSuspension,
    },
}

impl CallbackSuspension {
    fn invocation_is_live(&self, runtime: &RuntimeContext) -> bool {
        !self.cancellation.is_cancelled()
            && self.cancellation.same_generation(&runtime.cancellation())
            && match &self.source {
                SuspensionSource::Host { claim, .. } => claim.authorizes_running_invocation(),
                #[cfg(feature = "app-ui")]
                SuspensionSource::Foreground { lifecycle, .. } => {
                    lifecycle.state(runtime).is_some()
                }
            }
    }

    fn can_resume(&self, runtime: &RuntimeContext) -> bool {
        self.invocation_is_live(runtime)
            && match &self.source {
                SuspensionSource::Host { .. } => true,
                #[cfg(feature = "app-ui")]
                SuspensionSource::Foreground { lifecycle, .. } => lifecycle.still_selected(runtime),
            }
    }
}

pub(super) struct DeferredCallback {
    blocker: CallbackFrameId,
    pub(super) envelope: Arc<Envelope>,
}

#[derive(Clone, Copy)]
enum Boundary {
    Drawnow,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    Waitfor,
}

impl Boundary {
    fn name(self) -> &'static str {
        match self {
            Self::Drawnow => "drawnow",
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Self::Waitfor => "waitfor",
        }
    }

    fn selection_lost(self) -> RuntimeError {
        let identifier = match self {
            Self::Drawnow => "RunMat:graphics:CallbackFrameMismatch",
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Self::Waitfor => "RunMat:waitfor:CallbackSelection",
        };
        build_runtime_error("the selected graphics callback is no longer active")
            .with_builtin(self.name())
            .with_identifier(identifier)
            .build()
    }

    fn depth_limit(self) -> RuntimeError {
        let identifier = match self {
            Self::Drawnow => "RunMat:graphics:CallbackDepth",
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            Self::Waitfor => "RunMat:waitfor:CallbackDepth",
        };
        build_runtime_error("graphics callback nesting reached the selected call stack limit")
            .with_builtin(self.name())
            .with_identifier(identifier)
            .build()
    }
}

impl RuntimeGraphicsCallbackQueue {
    fn suspend_current_callback(
        &self,
        runtime: &RuntimeContext,
        boundary: Boundary,
    ) -> Result<Option<CallbackSuspension>, RuntimeError> {
        if self.is_closed()
            || !self.belongs_to(runtime.local_identity())
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return Err(boundary.selection_lost());
        }
        let frames = self.0.active.borrow();
        let Some(frame) = frames.last() else {
            if runtime.graphics_callback_mutation().is_some() {
                return Err(boundary.selection_lost());
            }
            #[cfg(feature = "app-ui")]
            if runtime.foreground_graphics_lifecycle().is_some() {
                return Err(boundary.selection_lost());
            }
            // A foreground wait relies on the existing session driver; an
            // installed queue without that driver would leave it pending.
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            if matches!(boundary, Boundary::Waitfor)
                && (!self.0.driving.get() || self.drain_in_progress())
            {
                return Err(build_runtime_error(
                    "waitfor: the selected session is not driving graphics callbacks",
                )
                .with_builtin("waitfor")
                .with_identifier("RunMat:waitfor:CallbackDriverUnavailable")
                .build());
            }
            return Ok(None);
        };
        if !frame.cancellation.same_generation(&runtime.cancellation())
            || frame.cancellation.is_cancelled()
        {
            return Err(boundary.selection_lost());
        }
        if !matches!(boundary, Boundary::Drawnow) && frames.len() >= runtime.callstack_limit() {
            return Err(boundary.depth_limit());
        }
        let receiver = frame
            .receiver
            .clone()
            .ok_or_else(|| boundary.selection_lost())?;
        let source = match &frame.source {
            CallbackFrameSource::Host(envelope) => {
                let selected = runtime
                    .graphics_callback_mutation()
                    .ok_or_else(|| boundary.selection_lost())?;
                let parked = frame
                    .mutation
                    .as_ref()
                    .filter(|mutation| mutation.same_scope(&selected))
                    .filter(|_| envelope.claim.authorizes_running_invocation())
                    .ok_or_else(|| boundary.selection_lost())?;
                let mutation = parked.suspend().ok_or_else(|| boundary.selection_lost())?;
                SuspensionSource::Host {
                    claim: Arc::clone(&envelope.claim),
                    _mutation: mutation,
                }
            }
            #[cfg(feature = "app-ui")]
            CallbackFrameSource::Foreground(lifecycle) => {
                if !runtime
                    .foreground_graphics_lifecycle()
                    .and_then(Weak::upgrade)
                    .is_some_and(|permit| Rc::ptr_eq(&permit, lifecycle))
                {
                    return Err(boundary.selection_lost());
                }
                let (scene, interruptible) = lifecycle
                    .state(runtime)
                    .ok_or_else(|| boundary.selection_lost())?;
                let guard = lifecycle
                    .suspend(scene)
                    .ok_or_else(|| boundary.selection_lost())?;
                SuspensionSource::Foreground {
                    lifecycle: lifecycle.clone(),
                    interruptible,
                    _guard: guard,
                }
            }
        };
        Ok(Some(CallbackSuspension {
            frame: frame.id,
            receiver,
            cancellation: frame.cancellation.clone(),
            source,
        }))
    }

    pub(crate) async fn process_selected_drawnow(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), GraphicsCallbackDriveError> {
        let boundary = Boundary::Drawnow;
        let Some(suspension) = self.suspend_current_callback(runtime, boundary)? else {
            return self.process_classified().await;
        };
        let interruptible = match &suspension.source {
            #[cfg(feature = "app-ui")]
            SuspensionSource::Foreground { interruptible, .. } => *interruptible,
            SuspensionSource::Host { claim, .. }
                if suspension.receiver.kind() == GraphicsReceiverKind::Menu =>
            {
                match crate::builtins::plotting::state::app_menu::callback_execution_policy(
                    runtime,
                    &suspension.receiver,
                ) {
                    Some(policy) => policy.interruptible,
                    // The callback deleted its own item and keeps running
                    // with the item's Interruptible at deletion.
                    None => match claim.interruptible_at_source_deletion() {
                        Some(interruptible) => interruptible,
                        None => return Err(boundary.selection_lost().into()),
                    },
                }
            }
            SuspensionSource::Host { claim, .. }
                if matches!(
                    suspension.receiver.kind(),
                    GraphicsReceiverKind::AppControl { .. }
                ) =>
            {
                // A classic uicontrol's or component's Interruptible (as it
                // was at deletion if the callback deleted its own control);
                // other controls keep the default 'on'.
                crate::builtins::plotting::state::app_control::callback_execution_policy(
                    runtime,
                    &suspension.receiver,
                )
                .map(|policy| policy.interruptible)
                .or_else(|| claim.interruptible_at_source_deletion())
                .unwrap_or(true)
            }
            SuspensionSource::Host { .. } => true,
        };
        if !interruptible {
            self.defer_or_cancel(runtime, &suspension)?;
            return suspension
                .can_resume(runtime)
                .then_some(())
                .ok_or_else(|| boundary.selection_lost().into());
        }
        if self.0.active.borrow().len() >= runtime.callstack_limit() {
            return Err(boundary.depth_limit().into());
        }
        let mut workspace = GraphicsCallbackWorkspaceHandoff::capture(runtime);
        let outcome = self
            .drain_selected_drawnow(runtime, &suspension, &mut workspace)
            .await;
        if self.is_closed() || !suspension.invocation_is_live(runtime) {
            #[cfg(feature = "app-ui")]
            if matches!(&suspension.source, SuspensionSource::Foreground { .. }) && outcome.is_ok()
            {
                return Err(boundary.selection_lost().into());
            }
            return outcome;
        }
        if !suspension.can_resume(runtime) {
            return outcome.and(Err(boundary.selection_lost().into()));
        }
        let resumed = workspace.resume();
        match (outcome, resumed) {
            (Ok(()), result) => result.map_err(Into::into),
            (Err(primary), Ok(())) => Err(primary),
            (Err(primary), Err(refresh)) => {
                tracing::warn!(error = ?refresh, "original graphics callback workspace could not resume");
                Err(primary)
            }
        }
    }

    async fn drain_selected_drawnow(
        &self,
        runtime: &RuntimeContext,
        suspension: &CallbackSuspension,
        workspace: &mut GraphicsCallbackWorkspaceHandoff<'_>,
    ) -> Result<(), GraphicsCallbackDriveError> {
        let boundary = Boundary::Drawnow;
        let mut cancelled = std::pin::pin!(suspension.cancellation.cancelled());
        loop {
            let mut child = std::pin::pin!(self.dispatch_next(
                Some(suspension.frame),
                false,
                Some(&mut *workspace),
            ));
            let mut wake = std::pin::pin!(self.0.wait_wake.notified());
            let step = poll_fn(|cx| {
                if cancelled.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Err(crate::execution::ExecutionServiceError::Cancelled
                        .into_runtime_error_in_context(Some(runtime))
                        .into()));
                }
                if self.is_closed() || !suspension.invocation_is_live(runtime) {
                    return Poll::Ready(Err(boundary.selection_lost().into()));
                }
                match child.as_mut().poll(cx) {
                    Poll::Ready(Ok(_)) if suspension.cancellation.is_cancelled() => {
                        Poll::Ready(Err(crate::execution::ExecutionServiceError::Cancelled
                            .into_runtime_error_in_context(Some(runtime))
                            .into()))
                    }
                    Poll::Ready(Ok(_))
                        if self.is_closed() || !suspension.invocation_is_live(runtime) =>
                    {
                        Poll::Ready(Err(boundary.selection_lost().into()))
                    }
                    Poll::Ready(step) => Poll::Ready(step),
                    Poll::Pending => {
                        if wake.as_mut().poll(cx).is_ready() {
                            wake.as_mut().set(self.0.wait_wake.notified());
                            cx.waker().wake_by_ref();
                        }
                        Poll::Pending
                    }
                }
            })
            .await?;
            if step == DispatchStep::Empty {
                return Ok(());
            }
        }
    }

    fn defer_or_cancel(
        &self,
        runtime: &RuntimeContext,
        suspension: &CallbackSuspension,
    ) -> Result<(), GraphicsCallbackDriveError> {
        // A producer can reuse a cancelled event's slot concurrently. Limit
        // this pass to one capacity worth of work before returning to the
        // selected callback; later admissions keep their physical FIFO order.
        for _ in 0..self.0.pending.maximum {
            if runtime.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(runtime))
                    .into());
            }
            if self.is_closed() || !suspension.invocation_is_live(runtime) {
                return Err(Boundary::Drawnow.selection_lost().into());
            }
            let current = self.0.in_flight.borrow().clone();
            let envelope = match current {
                Some(InFlight::Indeterminate(envelope)) => {
                    return Err(callback_indeterminate(&envelope).into());
                }
                Some(InFlight::Ready(envelope)) => envelope,
                None => {
                    let Some(envelope) = self.next_envelope(false) else {
                        break;
                    };
                    *self.0.in_flight.borrow_mut() = Some(InFlight::Ready(Arc::clone(&envelope)));
                    envelope
                }
            };
            let failure = self.non_interrupting_failure(runtime, &envelope);
            if failure.is_none() {
                // Fallible reserve before detaching the pending FIFO head.
                self.0.deferred.borrow_mut().try_reserve(1).map_err(|_| {
                    build_runtime_error("cannot reserve a deferred graphics callback")
                        .with_identifier("RunMat:graphics:CallbackFrameCapacity")
                        .build()
                })?;
            }
            *self.0.in_flight.borrow_mut() = None;
            if let Some(failure) = failure {
                envelope.pending.release();
                if let Some(reply) = &envelope.reply {
                    reply.reject_queued(failure);
                }
            } else {
                self.0.deferred.borrow_mut().push_back(DeferredCallback {
                    blocker: suspension.frame,
                    envelope,
                });
            }
        }
        Ok(())
    }

    fn non_interrupting_failure(
        &self,
        runtime: &RuntimeContext,
        envelope: &Envelope,
    ) -> Option<GraphicsCallbackHostFailure> {
        if !envelope.claim.is_live()
            || envelope
                .reply
                .as_ref()
                .is_some_and(|reply| reply.is_retired())
        {
            return Some(GraphicsCallbackHostFailure::Retired);
        }
        let receiver = {
            let registrations = self.0.registrations.borrow();
            let Some(registration) = registrations
                .get(&envelope.registration)
                .filter(|registration| Arc::ptr_eq(&registration.live, &envelope.claim))
            else {
                return Some(GraphicsCallbackHostFailure::Retired);
            };
            registration.receiver.clone()
        };
        let receiver = receiver.as_ref()?;
        if let GraphicsReceiverKind::AppControl { figure, .. } = receiver.kind() {
            // A classic uicontrol with BusyAction 'cancel' drops input that
            // arrives while an uninterruptible callback runs.
            return (figure == envelope.event.figure
                && crate::builtins::plotting::state::app_control::callback_execution_policy(
                    runtime, receiver,
                )
                .is_some_and(|policy| policy.cancel_when_busy))
            .then_some(GraphicsCallbackHostFailure::BusyActionCancelled);
        }
        if receiver.kind() != GraphicsReceiverKind::Menu {
            return None;
        }
        // A retired/moved menu's old scene cannot gain policy authority in its
        // new Figure. Admission before invocation still checks the payload.
        if receiver.menu_figure() != Some(envelope.event.figure)
            || !envelope.payload.as_ref().is_some_and(|payload| {
                crate::plotting_hooks::graphics_callback_payload_valid(
                    receiver,
                    envelope.event.kind,
                    payload,
                )
            })
            || envelope
                .app_input
                .as_ref()
                .is_some_and(|input| !input.is_admissible())
        {
            return Some(GraphicsCallbackHostFailure::Retired);
        }
        match crate::builtins::plotting::state::app_menu::callback_execution_policy(
            runtime, receiver,
        ) {
            Some(policy) if policy.cancel_when_busy => {
                Some(GraphicsCallbackHostFailure::BusyActionCancelled)
            }
            Some(_) => None,
            None => Some(GraphicsCallbackHostFailure::Retired),
        }
    }

    pub(super) fn take_unblocked_deferred(&self, wait_override: bool) -> Option<Arc<Envelope>> {
        let mut deferred = self.0.deferred.borrow_mut();
        if wait_override {
            return deferred.pop_front().map(|entry| entry.envelope);
        }
        let active = self.0.active.borrow();
        let first = deferred
            .iter()
            .position(|entry| !active.iter().any(|frame| frame.id == entry.blocker))?;
        deferred.remove(first).map(|entry| entry.envelope)
    }

    /// Native retirement of a different Figure leaves the parent's scene
    /// intact. The same Figure cannot return a live scene to that parent.
    #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
    pub(super) fn native_close_conflicts(&self, parent: CallbackFrameId, child: &Envelope) -> bool {
        let active = self.0.active.borrow();
        active
            .last()
            .filter(|frame| frame.id == parent)
            .zip(child.payload.as_ref())
            .is_none_or(|(parent, child)| {
                let figure = child.figure_and_scene().0;
                match &parent.source {
                    CallbackFrameSource::Host(_) => parent
                        .mutation
                        .as_ref()
                        .is_none_or(|scope| scope.selects(figure)),
                    #[cfg(feature = "app-ui")]
                    CallbackFrameSource::Foreground(lifecycle) => lifecycle.selects_figure(figure),
                }
            })
    }

    /// Hold a same-Figure close behind the ordinary suspended parent, with
    /// its original capacity slot. Nested waits reject it instead.
    #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
    pub(super) fn defer_native_figure_close(
        &self,
        parent: CallbackFrameId,
        envelope: &Arc<Envelope>,
    ) -> Result<(), RuntimeError> {
        let mut deferred = self.0.deferred.borrow_mut();
        deferred.try_reserve(1).map_err(|_| {
            build_runtime_error("cannot reserve the pending native Figure close")
                .with_identifier("RunMat:graphics:CallbackFrameCapacity")
                .build()
        })?;
        deferred.push_back(DeferredCallback {
            blocker: parent,
            envelope: Arc::clone(envelope),
        });
        *self.0.in_flight.borrow_mut() = None;
        Ok(())
    }

    // A wait outcome is sticky, but the suspended callback cannot resume
    // while an admitted child still owns a workspace frame or host receipt.
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) async fn drive_selected_graphics_wait<T>(
        &self,
        runtime: &RuntimeContext,
        wait: impl Future<Output = Result<T, RuntimeError>>,
    ) -> Result<T, RuntimeError> {
        let boundary = Boundary::Waitfor;
        let Some(suspension) = self.suspend_current_callback(runtime, boundary)? else {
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
            let live = || {
                !self.is_closed()
                    && suspension.invocation_is_live(runtime)
                    && !suspension.cancellation.is_cancelled()
            };
            // If a retirement wakes us mid-child, stop and let the active
            // guard quarantine any unsettled effects before unwinding the parent.
            let step = {
                let mut child =
                    std::pin::pin!(self.dispatch_next(Some(suspension.frame), true, None));
                let mut started_poll = false;
                let mut wake = std::pin::pin!(self.0.wait_wake.notified());
                poll_fn(|cx| {
                    if cancelled.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(cancellation_error()));
                    }
                    if !live() {
                        return Poll::Ready(Err(boundary.selection_lost()));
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
                        Poll::Ready(Ok(_)) if !live() => {
                            Poll::Ready(Err(boundary.selection_lost()))
                        }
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
                return suspension
                    .can_resume(runtime)
                    .then_some(value)
                    .ok_or_else(|| boundary.selection_lost());
            }
            if step == Some(DispatchStep::Empty) {
                let mut wake = std::pin::pin!(self.0.wait_wake.notified());
                let ready = poll_fn(|cx| {
                    if cancelled.as_mut().poll(cx).is_ready() {
                        return Poll::Ready(Err(cancellation_error()));
                    }
                    if !live() {
                        return Poll::Ready(Err(boundary.selection_lost()));
                    }
                    if let Poll::Ready(result) = wait.as_mut().poll(cx) {
                        return Poll::Ready(result.map(Some));
                    }
                    wake.as_mut().poll(cx).map(|()| Ok(None))
                })
                .await?;
                if let Some(value) = ready {
                    return suspension
                        .can_resume(runtime)
                        .then_some(value)
                        .ok_or_else(|| boundary.selection_lost());
                }
            }
        }
    }

    pub(super) fn nested_scene_admitted(
        &self,
        parent: Option<CallbackFrameId>,
        child: &Envelope,
    ) -> bool {
        let (Some(parent), Some(payload)) = (parent, child.payload.as_ref()) else {
            return true;
        };
        let (figure, scene) = payload.figure_and_scene();
        let frames = self.0.active.borrow();
        let Some(frame) = frames.last().filter(|frame| frame.id == parent) else {
            return false;
        };
        match &frame.source {
            CallbackFrameSource::Host(_) => frame
                .mutation
                .as_ref()
                .is_some_and(|scope| !scope.selects(figure) || scope.can_delegate(figure, scene)),
            #[cfg(feature = "app-ui")]
            CallbackFrameSource::Foreground(lifecycle) => lifecycle.admits_child(figure, scene),
        }
    }

    pub(super) fn adopt_nested_scene(
        &self,
        parent: Option<CallbackFrameId>,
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
            .filter(|frame| frame.id == parent)
        else {
            return false;
        };
        match &frame.source {
            CallbackFrameSource::Host(_) => frame.mutation.as_ref().is_some_and(|scope| {
                !scope.selects(figure)
                    || mutation.is_some_and(|child| scope.adopt_child(child, figure, original))
            }),
            #[cfg(feature = "app-ui")]
            CallbackFrameSource::Foreground(lifecycle) => {
                lifecycle.adopt_child(figure, original, mutation)
            }
        }
    }
}
