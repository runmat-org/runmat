//! One session-lane driver for script execution and idle host callbacks.
//!
//! The execution future and callback drain are never polled concurrently.
//! A selected drawnow may interrupt its own active bound callback on that
//! callback's stack. The idle host pump still waits until that drain ends.

use super::*;
use futures::future::{poll_fn, select, Either};
use std::future::Future;
use std::task::Poll;

pub(super) struct HostInputFlight {
    queue: Arc<AtomicBool>,
    pub(super) cancellation: runmat_execution::CancellationToken,
    wait_wake: Arc<Notify>,
    retired: Cell<bool>,
    pending: RefCell<Vec<std::sync::Weak<HostReply>>>,
}

impl HostInputFlight {
    pub(super) fn track(&self, reply: &Arc<HostReply>) {
        let mut pending = self.pending.borrow_mut();
        pending.retain(|reply| reply.upgrade().is_some_and(|reply| reply.is_queued()));
        if reply.is_queued() {
            pending.push(Arc::downgrade(reply));
        }
    }
    fn retire(&self) {
        // Revoke queued gestures in this turn, even if their producers never
        // poll or drop the acknowledgement. Started work keeps its original
        // disposition and is settled by the existing callback driver.
        if self.retired.replace(true) {
            return;
        }
        let pending = self.pending.take();
        for reply in pending.into_iter().filter_map(|reply| reply.upgrade()) {
            reply.reject_queued(GraphicsCallbackHostFailure::Retired);
        }
        // A host may still be awaiting paint evidence and have no callback
        // reply to wake it. This flight can retire on successful execution
        // without cancelling its token or closing the shared queue.
        signal_waiters(&self.wait_wake);
    }
}

struct HostInputFlightGuard(Rc<HostInputFlight>);

impl Drop for HostInputFlightGuard {
    fn drop(&mut self) {
        self.0.retire();
    }
}

/// A same-lane capability for host input during one foreground execution.
/// Keeping it does not extend the driver's lifetime or retain any callback.
#[doc(hidden)]
#[derive(Clone)]
pub struct GraphicsCallbackExecutionIngress(Weak<HostInputFlight>);

impl GraphicsCallbackExecutionIngress {
    /// Wait for this exact flight without retaining the Runtime, queue or
    /// invocation owner. A pre-callback paint observation uses this fence.
    #[cfg(runmat_surface_host)]
    #[doc(hidden)]
    pub fn retirement(&self) -> impl Future<Output = ()> + use<> {
        let owned = self
            .0
            .upgrade()
            .map(|flight| (Arc::clone(&flight.wait_wake), flight.cancellation.clone()));
        let original = self.0.clone();
        async move {
            let Some((wake, cancellation)) = owned else {
                return;
            };
            loop {
                let notify = wake.notified();
                if original.upgrade().is_none_or(|flight| {
                    flight.retired.get() || flight.queue.load(Ordering::Acquire)
                }) || cancellation.is_cancelled()
                {
                    return;
                }
                let cancelled = cancellation.cancelled();
                futures::pin_mut!(notify, cancelled);
                if matches!(select(notify, cancelled).await, Either::Right(_)) {
                    return;
                }
            }
        }
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn shares_flight(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }

    pub(super) fn select(
        &self,
        queue: &Arc<AtomicBool>,
    ) -> Result<Rc<HostInputFlight>, GraphicsCallbackIngressFailure> {
        let flight = self
            .0
            .upgrade()
            .ok_or(GraphicsCallbackIngressFailure::Retired)?;
        if !Arc::ptr_eq(&flight.queue, queue) {
            return Err(GraphicsCallbackIngressFailure::MismatchedScope);
        }
        if flight.retired.get()
            || queue.load(Ordering::Acquire)
            || flight.cancellation.is_cancelled()
        {
            return Err(GraphicsCallbackIngressFailure::Retired);
        }
        Ok(flight)
    }

    #[cfg(any(test, runmat_surface_host))]
    pub(crate) fn matches_queue(
        &self,
        queue: &RuntimeGraphicsCallbackQueue,
        runtime: &RuntimeContext,
    ) -> bool {
        self.select(&queue.0.closed)
            .is_ok_and(|flight| flight.cancellation.same_generation(&runtime.cancellation()))
    }
}

impl RuntimeGraphicsCallbackQueue {
    /// Run the ordinary callback driver and issue a lease for ingress in
    /// this execution only. No input path may start a second drain.
    #[doc(hidden)]
    pub async fn drive_execution_with_host_input<F: Future>(
        &self,
        runtime: &RuntimeContext,
        execution: impl FnOnce(GraphicsCallbackExecutionIngress) -> F,
    ) -> Result<F::Output, GraphicsCallbackDriveError> {
        if runtime.execution_assignment().is_some()
            || runtime.is_cancelled()
            || !self.belongs_to(runtime.local_identity())
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return Err(build_runtime_error(
                "the foreground graphics callback owner is not selected",
            )
            .with_identifier("RunMat:graphics:CallbackSelection")
            .build()
            .into());
        }
        super::super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "foreground graphics input",
            "host input tickets require an unbounded workspace",
        )?;
        let flight = HostInputFlightGuard(Rc::new(HostInputFlight {
            queue: self.0.closed.clone(),
            cancellation: runtime.cancellation(),
            wait_wake: self.0.wait_wake.clone(),
            retired: Cell::new(false),
            pending: RefCell::new(Vec::new()),
        }));
        let lease = GraphicsCallbackExecutionIngress(Rc::downgrade(&flight.0));
        let result = self
            .drive_execution_with_host_callbacks_classified(async move {
                // The existing driver admits this future before the slot is
                // published. A rejected reentrant run cannot replace it.
                #[cfg(any(test, runmat_surface_host))]
                let _active = {
                    struct Active<'a>(&'a RefCell<Option<GraphicsCallbackExecutionIngress>>);
                    impl Drop for Active<'_> {
                        fn drop(&mut self) {
                            self.0.borrow_mut().take();
                        }
                    }
                    let slot = &self.0.active_host_input;
                    debug_assert!(slot.borrow().is_none());
                    *slot.borrow_mut() = Some(lease.clone());
                    Active(slot)
                };
                execution(lease).await
            })
            .await;
        drop(flight);
        result
    }

    /// Borrow the input lease of the already-admitted foreground owner.
    /// An idle queue and a nested callback cannot make progress on this route.
    #[cfg(any(test, runmat_surface_host))]
    pub(crate) fn selected_foreground_host_input(
        &self,
        runtime: &RuntimeContext,
    ) -> Option<GraphicsCallbackExecutionIngress> {
        if self.has_active_callback()
            || self.drain_in_progress()
            || !self.belongs_to(runtime.local_identity())
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return None;
        }
        self.0
            .active_host_input
            .borrow()
            .as_ref()
            .filter(|flight| flight.matches_queue(self, runtime))
            .cloned()
    }

    /// The input lease a waitfor may block on: the foreground owner's, also
    /// from inside one of its callbacks. A waitfor in a callback blocks on the
    /// callback's stack (`drive_selected_graphics_wait`), which runs the
    /// callbacks of later page input until the wait ends. An idle drain
    /// outside any callback still has no input owner.
    #[cfg(runmat_surface_host)]
    pub(crate) fn selected_wait_host_input(
        &self,
        runtime: &RuntimeContext,
    ) -> Option<GraphicsCallbackExecutionIngress> {
        if (!self.has_active_callback() && self.drain_in_progress())
            || !self.belongs_to(runtime.local_identity())
            || !runtime
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return None;
        }
        self.0
            .active_host_input
            .borrow()
            .as_ref()
            .filter(|flight| flight.matches_queue(self, runtime))
            .cloned()
    }

    #[cfg(any(test, runmat_surface_host))]
    pub(crate) async fn wait_for_foreground_host_input_retirement(
        &self,
        runtime: &RuntimeContext,
        captured: &GraphicsCallbackExecutionIngress,
    ) {
        loop {
            let wake = self.0.wait_wake.notified();
            if !captured.matches_queue(self, runtime) {
                return;
            }
            wake.await;
        }
    }

    /// Drive an invocation and admitted GUI events on its originating local
    /// lane. An idle callback failure remains the original RuntimeError and
    /// stops this invocation; it is never converted to a successful host
    /// receipt. The caller owns the invocation's cancellation/drop policy.
    pub async fn drive_execution_with_host_callbacks<F: Future>(
        &self,
        execution: F,
    ) -> Result<F::Output, RuntimeError> {
        self.drive_execution_with_host_callbacks_classified(execution)
            .await
            .map_err(GraphicsCallbackDriveError::into_runtime_error)
    }

    /// Retain an externally pinned execution when a consumed callback-local
    /// failure is recoverable. Service/authority failures remain terminal.
    pub async fn drive_execution_with_host_callbacks_classified<F: Future>(
        &self,
        execution: F,
    ) -> Result<F::Output, GraphicsCallbackDriveError> {
        if self.0.driving.replace(true) {
            return Err(
                build_runtime_error("graphics callback session lane is already driving")
                    .with_identifier("RunMat:graphics:CallbackDriverReentrant")
                    .build()
                    .into(),
            );
        }
        struct DriveGuard<'a>(&'a Inner);
        impl Drop for DriveGuard<'_> {
            fn drop(&mut self) {
                self.0.driving.set(false);
            }
        }
        let _guard = DriveGuard(&self.0);
        let mut execution = Box::pin(execution);
        loop {
            if self.is_closed() {
                return Ok(execution.await);
            }
            let admission = self.wait_for_host_admission();
            futures::pin_mut!(admission);
            match select(execution.as_mut(), admission).await {
                Either::Left((result, _)) => return Ok(result),
                Either::Right((false, _)) => return Ok(execution.await),
                Either::Right((true, _)) => {}
            }

            // A host admission may wake while drawnow is already draining
            // inside the execution future. Keep that invocation as the sole
            // drain owner until it yields with draining=false. The wake is
            // retained by this loop, so work admitted just after drawnow's
            // terminal empty check still gets a later idle drain.
            while self.foreground_or_drain_in_progress() {
                let completed = poll_fn(|context| match execution.as_mut().poll(context) {
                    Poll::Ready(result) => Poll::Ready(Some(result)),
                    Poll::Pending if !self.foreground_or_drain_in_progress() => Poll::Ready(None),
                    Poll::Pending => Poll::Pending,
                })
                .await;
                if let Some(result) = completed {
                    return Ok(result);
                }
            }
            self.process_classified().await?;
        }
    }

    fn foreground_or_drain_in_progress(&self) -> bool {
        #[cfg(all(
            feature = "app-ui",
            any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host,)
        ))]
        if self.foreground_lifecycle_active() {
            return true;
        }
        self.drain_in_progress()
    }
}

#[cfg(test)]
#[path = "drive_tests.rs"]
mod tests;
