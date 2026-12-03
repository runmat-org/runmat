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
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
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

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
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

    #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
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
                #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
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
    #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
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
    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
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

    #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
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
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        if self.foreground_lifecycle_active() {
            return true;
        }
        self.drain_in_progress()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(target_arch = "wasm32"))]
    use crate::context::RuntimeLocalTaskSupervisor;
    use crate::execution::RuntimeExecutionService;
    use futures::channel::oneshot;
    use futures::FutureExt;
    use std::cell::Cell;
    use std::cell::RefCell;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn classified_callback_failure_preserves_one_pinned_execution_and_terminal_authority_failures()
    {
        #[derive(Clone, Copy, Debug)]
        enum Case {
            Language,
            Operational,
            Retired,
            Cancelled,
        }
        for case in [
            Case::Language,
            Case::Operational,
            Case::Retired,
            Case::Cancelled,
        ] {
            futures::executor::block_on(async {
                let cancellation = runmat_execution::cancellation::CancellationSource::new();
                let selected = RuntimeContext::with_cancellation(
                    Rc::new(RuntimeExecutionService::new()),
                    cancellation.token(),
                );
                let capacity = NonZeroUsize::new(2).unwrap();
                let queue = RuntimeGraphicsCallbackQueue::new(capacity, capacity);
                let weak = queue.downgrade();
                let calls = Rc::new(Cell::new(0));
                let callback_calls = Rc::clone(&calls);
                let callback: Rc<GraphicsCallbackResponder> = Rc::new(move |_| {
                    let weak = weak.clone();
                    let cancellation = cancellation.clone();
                    let calls = Rc::clone(&callback_calls);
                    Box::pin(async move {
                        calls.set(calls.get() + 1);
                        if matches!(case, Case::Retired) {
                            weak.upgrade().unwrap().close();
                        }
                        if matches!(case, Case::Cancelled) {
                            cancellation.cancel(runmat_execution::CancellationReason::User);
                        }
                        let mut error = build_runtime_error("callback diagnostic")
                            .with_identifier("RunMat:SameDiagnostic")
                            .with_failure_origin(if matches!(case, Case::Operational) {
                                crate::runtime_error::RuntimeFailureOrigin::Unclassified
                            } else {
                                crate::runtime_error::RuntimeFailureOrigin::LanguageEvaluation
                            });
                        if matches!(case, Case::Operational) {
                            error =
                                error.with_source(std::io::Error::other("owned operational cause"));
                        }
                        Err(error.build())
                    })
                });
                let (_registration, ingress) = queue
                    .register_response(selected, 9, GraphicsCallbackKind::PanActionPre, callback)
                    .unwrap();
                ingress
                    .send(GraphicsCallbackHostEvent {
                        figure: 9,
                        kind: GraphicsCallbackKind::PanActionPre,
                        position: None,
                    })
                    .unwrap();
                let polls = Rc::new(Cell::new(0));
                let source_polls = Rc::clone(&polls);
                let mut original = Box::pin(std::future::poll_fn(move |_| {
                    source_polls.set(source_polls.get() + 1);
                    if source_polls.get() == 1 {
                        Poll::Pending
                    } else {
                        Poll::Ready("primary source outcome and streams")
                    }
                }));
                let failure = queue
                    .drive_execution_with_host_callbacks_classified(original.as_mut())
                    .await
                    .unwrap_err();
                assert_eq!(calls.get(), 1, "{case:?}");
                assert_eq!(
                    polls.get(),
                    1,
                    "source remains pinned at the suspended poll"
                );
                match (case, failure) {
                    (Case::Language, GraphicsCallbackDriveError::Callback(error)) => {
                        assert_eq!(error.identifier(), Some("RunMat:SameDiagnostic"));
                        assert_eq!(
                            queue
                                .drive_execution_with_host_callbacks_classified(original.as_mut())
                                .await
                                .unwrap(),
                            "primary source outcome and streams"
                        );
                        assert_eq!(polls.get(), 2);
                        assert_eq!(calls.get(), 1, "consumed callback was not replayed");
                    }
                    (Case::Operational, GraphicsCallbackDriveError::Service(error)) => {
                        assert!(error
                            .source
                            .as_ref()
                            .unwrap()
                            .downcast_ref::<std::io::Error>()
                            .is_some());
                    }
                    (Case::Retired | Case::Cancelled, GraphicsCallbackDriveError::Service(_)) => {}
                    (case, failure) => panic!("incorrect recovery for {case:?}: {failure:?}"),
                }
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn idle_callback_participates_in_the_same_local_task_supervisor_poll() {
        let host = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test host reactor");
        host.block_on(async {
            let selected = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
            let supervisor = Rc::new(RuntimeLocalTaskSupervisor::new());
            let queue = RuntimeGraphicsCallbackQueue::new(
                NonZeroUsize::new(1).expect("nonzero pending"),
                NonZeroUsize::new(1).expect("nonzero registrations"),
            );
            let (begin, begun) = oneshot::channel::<()>();
            let (callback_done, callback_complete) = oneshot::channel::<()>();
            let (execution_done, execution_complete) = oneshot::channel::<()>();
            let task = supervisor
                .submission_port(selected.local_identity())
                .spawn_local(
                    selected.local_identity(),
                    Box::pin(async move {
                        begun.await.expect("callback starts local task");
                        callback_done.send(()).expect("callback still waiting");
                        execution_done.send(()).expect("execution still waiting");
                    }),
                )
                .expect("admit local task");
            let begin = Rc::new(RefCell::new(Some(begin)));
            let callback_complete = Rc::new(RefCell::new(Some(callback_complete)));
            let observed = Rc::new(Cell::new(false));
            let callback: Rc<GraphicsCallbackResponder> = {
                let supervisor = Rc::clone(&supervisor);
                let begin = Rc::clone(&begin);
                let callback_complete = Rc::clone(&callback_complete);
                let observed = Rc::clone(&observed);
                Rc::new(move |_| {
                    let begin = begin.borrow_mut().take().expect("one callback");
                    let done = callback_complete
                        .borrow_mut()
                        .take()
                        .expect("one completion");
                    let supervisor = Rc::clone(&supervisor);
                    let observed = Rc::clone(&observed);
                    Box::pin(async move {
                        begin.send(()).expect("local task retained");
                        supervisor
                            .participate_foreground(async {
                                done.await.expect("supervisor-owned local task progressed");
                            })
                            .await
                            .expect("callback runs inside the active supervisor poll");
                        observed.set(true);
                        Ok(GraphicsCallbackResult::Completed)
                    })
                })
            };
            let (_registration, ingress) = queue
                .register_response(selected, 9, GraphicsCallbackKind::PanActionPre, callback)
                .expect("register callback");
            ingress
                .send(GraphicsCallbackHostEvent {
                    figure: 9,
                    kind: GraphicsCallbackKind::PanActionPre,
                    position: None,
                })
                .expect("admit host event");
            supervisor
                .drive_until(queue.drive_execution_with_host_callbacks(async move {
                    execution_complete
                        .await
                        .expect("local execution completion");
                }))
                .await
                .expect("local supervisor")
                .expect("idle graphics driver");
            assert!(observed.get());
            assert_eq!(
                task.outcome(),
                Some(crate::context::RuntimeLocalTaskOutcome::Completed)
            );
        });
    }

    #[test]
    fn idle_host_event_runs_once_while_execution_is_pending() {
        futures::executor::block_on(async {
            let queue = RuntimeGraphicsCallbackQueue::new(
                NonZeroUsize::new(2).expect("nonzero pending"),
                NonZeroUsize::new(1).expect("nonzero registrations"),
            );
            let entered = Rc::new(Cell::new(0));
            let observed = Rc::clone(&entered);
            let callback: Rc<GraphicsCallbackResponder> = Rc::new(move |_| {
                observed.set(observed.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            });
            let (_registration, ingress) = queue
                .register_response(
                    RuntimeContext::new(Rc::new(RuntimeExecutionService::new())),
                    9,
                    GraphicsCallbackKind::PanActionPre,
                    callback,
                )
                .expect("register callback");
            let (complete, execution) = oneshot::channel::<()>();
            let mut lane = Box::pin(queue.drive_execution_with_host_callbacks(async move {
                execution.await.expect("execution completion")
            }));
            assert!(lane.as_mut().now_or_never().is_none());
            ingress
                .send(GraphicsCallbackHostEvent {
                    figure: 9,
                    kind: GraphicsCallbackKind::PanActionPre,
                    position: None,
                })
                .expect("admit host event");
            assert!(lane.as_mut().now_or_never().is_none());
            assert_eq!(entered.get(), 1);
            complete.send(()).expect("complete execution");
            lane.await.expect("callback driver");
            assert_eq!(entered.get(), 1);
        });
    }

    #[test]
    fn host_wake_during_drawnow_drain_does_not_start_a_second_drain() {
        futures::executor::block_on(async {
            let queue = RuntimeGraphicsCallbackQueue::new(
                NonZeroUsize::new(2).expect("nonzero pending"),
                NonZeroUsize::new(1).expect("nonzero registrations"),
            );
            let (release, suspended) = oneshot::channel::<()>();
            let first = Rc::new(RefCell::new(Some(suspended)));
            let calls = Rc::new(Cell::new(0));
            let callback: Rc<GraphicsCallbackResponder> = {
                let first = Rc::clone(&first);
                let calls = Rc::clone(&calls);
                Rc::new(move |_| {
                    calls.set(calls.get() + 1);
                    let gate = first.borrow_mut().take();
                    Box::pin(async move {
                        if let Some(gate) = gate {
                            gate.await.expect("release first callback");
                        }
                        Ok(GraphicsCallbackResult::Completed)
                    })
                })
            };
            let (_registration, ingress) = queue
                .register_response(
                    RuntimeContext::new(Rc::new(RuntimeExecutionService::new())),
                    9,
                    GraphicsCallbackKind::PanActionPre,
                    callback,
                )
                .expect("register callback");
            ingress
                .send(GraphicsCallbackHostEvent {
                    figure: 9,
                    kind: GraphicsCallbackKind::PanActionPre,
                    position: None,
                })
                .expect("first event");
            let mut lane = Box::pin(
                queue.drive_execution_with_host_callbacks(async { queue.process().await }),
            );
            assert!(lane.as_mut().now_or_never().is_none());
            assert_eq!(calls.get(), 1);
            assert!(queue.drain_in_progress());
            ingress
                .send(GraphicsCallbackHostEvent {
                    figure: 9,
                    kind: GraphicsCallbackKind::PanActionPre,
                    position: None,
                })
                .expect("second event during first callback");
            assert!(lane.as_mut().now_or_never().is_none());
            assert_eq!(calls.get(), 1, "second drain must not race drawnow");
            release.send(()).expect("release first callback");
            lane.await
                .expect("session driver")
                .expect("one ordered callback drain");
            assert_eq!(calls.get(), 2);
        });
    }

    #[test]
    fn second_session_lane_driver_rejects_until_first_is_dropped() {
        futures::executor::block_on(async {
            let queue = RuntimeGraphicsCallbackQueue::new(
                NonZeroUsize::new(1).expect("nonzero pending"),
                NonZeroUsize::new(1).expect("nonzero registrations"),
            );
            let mut first = Box::pin(
                queue.drive_execution_with_host_callbacks(futures::future::pending::<()>()),
            );
            assert!(first.as_mut().now_or_never().is_none());
            let rejected = queue
                .drive_execution_with_host_callbacks(async {})
                .await
                .expect_err("one session owns the callback pump");
            assert_eq!(
                rejected.identifier(),
                Some("RunMat:graphics:CallbackDriverReentrant")
            );
            drop(first);
            queue
                .drive_execution_with_host_callbacks(async {})
                .await
                .expect("dropped driver releases session lane");
        });
    }

    #[test]
    fn foreground_input_is_dispatched_by_its_own_driver_or_retired() {
        futures::executor::block_on(async {
            let capacity = NonZeroUsize::new(2).unwrap();
            let cancellation = runmat_execution::CancellationSource::new();
            let runtime = RuntimeContext::with_cancellation(
                Rc::new(RuntimeExecutionService::new()),
                cancellation.token(),
            );
            let queue =
                RuntimeGraphicsCallbackQueue::new_for_selected(&runtime, capacity, capacity);
            let ports = runtime
                .service_ports()
                .clone()
                .with_graphics_callback_queue(queue.downgrade());
            let runtime = runtime.with_service_ports(ports);
            let other = RuntimeGraphicsCallbackQueue::new(capacity, capacity);
            let calls = Rc::new(Cell::new(0));
            let count = calls.clone();
            let original_token = runtime.cancellation();
            let registration_token = runmat_execution::CancellationSource::new().token();
            let (_registration, ingress) = queue
                .register_response(
                    runtime.clone().with_cancellation_token(registration_token),
                    9,
                    GraphicsCallbackKind::PanActionPre,
                    Rc::new(move |_| {
                        let current = crate::context::legacy::active().unwrap().cancellation();
                        assert!(current.same_generation(&original_token));
                        count.set(count.get() + 1);
                        Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
                    }),
                )
                .unwrap();
            let event = GraphicsCallbackHostEvent {
                figure: 9,
                kind: GraphicsCallbackKind::PanActionPre,
                position: None,
            };
            let lease = RefCell::new(None);
            {
                #[derive(Default)]
                struct WakeCount(std::sync::atomic::AtomicUsize);
                impl std::task::Wake for WakeCount {
                    fn wake(self: Arc<Self>) {
                        self.wake_by_ref();
                    }

                    fn wake_by_ref(self: &Arc<Self>) {
                        self.0.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let (finish, finished) = oneshot::channel::<()>();
                let mut completion =
                    Box::pin(queue.drive_execution_with_host_input(&runtime, |input| {
                        lease.replace(Some(input));
                        async move { finished.await.unwrap() }
                    }));
                assert!(completion.as_mut().now_or_never().is_none());
                let observed = lease.borrow().clone().unwrap();
                let mut wait = std::pin::pin!(
                    queue.wait_for_foreground_host_input_retirement(&runtime, &observed)
                );
                let counter = Arc::new(WakeCount::default());
                let waker = std::task::Waker::from(counter.clone());
                let mut cx = std::task::Context::from_waker(&waker);
                assert!(wait.as_mut().poll(&mut cx).is_pending());
                finish.send(()).unwrap();
                completion.as_mut().now_or_never().unwrap().unwrap();
                assert!(
                    counter.0.load(Ordering::Relaxed) > 0,
                    "normal completion wakes a paint observer with no queued reply"
                );
                assert!(wait.as_mut().poll(&mut cx).is_ready());
                assert!(!runtime.is_cancelled() && !queue.is_closed());
            }
            let driven = || {
                queue.drive_execution_with_host_input(&runtime, |input| {
                    lease.replace(Some(input));
                    futures::future::pending::<()>()
                })
            };
            assert!(queue.selected_foreground_host_input(&runtime).is_none());
            let mut first = Box::pin(driven());
            assert!(first.as_mut().now_or_never().is_none());
            let original = lease.borrow().clone().unwrap();
            assert!(queue
                .selected_foreground_host_input(&runtime)
                .is_some_and(|selected| Weak::ptr_eq(&selected.0, &original.0)));
            let other_generation = runtime
                .clone()
                .with_cancellation_token(runmat_execution::CancellationSource::new().token());
            assert!(queue
                .selected_foreground_host_input(&other_generation)
                .is_none());
            assert!(
                driven().await.is_err(),
                "reentrant driver must not replace the flight"
            );
            assert!(queue
                .selected_foreground_host_input(&runtime)
                .is_some_and(|selected| Weak::ptr_eq(&selected.0, &original.0)));
            assert!(matches!(
                original.select(&other.0.closed),
                Err(GraphicsCallbackIngressFailure::MismatchedScope)
            ));

            let accepted = ingress.request_inner(event, None, Some(&original)).unwrap();
            assert!(first.as_mut().now_or_never().is_none());
            assert_eq!(accepted.await, Ok(GraphicsCallbackResult::Completed));
            assert_eq!(calls.get(), 1);

            let abandoned = ingress.request_inner(event, None, Some(&original)).unwrap();
            drop(first);
            assert!(queue.selected_foreground_host_input(&runtime).is_none());
            assert_eq!(abandoned.await, Err(GraphicsCallbackHostFailure::Retired));
            let mut next = Box::pin(driven());
            assert!(next.as_mut().now_or_never().is_none());
            assert!(matches!(
                ingress.request_inner(event, None, Some(&original)),
                Err(GraphicsCallbackIngressError {
                    failure: GraphicsCallbackIngressFailure::Retired,
                    ..
                })
            ));
            assert_eq!(
                calls.get(),
                1,
                "an old queued callback cannot cross executions"
            );

            let current = lease.borrow().clone().unwrap();
            let cancelled = ingress.request_inner(event, None, Some(&current)).unwrap();
            cancellation.cancel(runmat_execution::CancellationReason::User);
            assert!(queue.selected_foreground_host_input(&runtime).is_none());
            assert!(next.as_mut().now_or_never().is_none());
            assert_eq!(cancelled.await, Err(GraphicsCallbackHostFailure::Retired));
            assert_eq!(calls.get(), 1, "cancelled input never entered its callback");
        });
    }
}
