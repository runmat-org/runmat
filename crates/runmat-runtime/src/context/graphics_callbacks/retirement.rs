//! Exact session-owner retirement for callbacks and host acknowledgements.

use super::*;

impl RuntimeGraphicsCallbackQueue {
    /// Revoke this session's callback authority even if an embedding host
    /// retained a strong queue clone. Closing is idempotent. A callback that
    /// already began is reported Indeterminate, never silently replayable.
    pub fn close(&self) {
        if self.0.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        // Wake the one session-lane idle pump even when an embedding host
        // retains its strong queue clone after session retirement.
        self.0.admission_wake.notify_one();
        signal_waiters(&self.0.wait_wake);

        let in_flight = self.0.in_flight.borrow_mut().take();
        let active = std::mem::take(&mut *self.0.active.borrow_mut());
        for envelope in active.iter().filter_map(ActiveCallback::host_envelope) {
            envelope.claim.retire();
            if let Some(reply) = &envelope.reply {
                reply.close_started();
            }
        }
        if let Some(state) = &in_flight {
            let envelope = state.envelope();
            // A property owner may already have been removed while its
            // cooperation turn is pending. Fence that exact envelope too.
            envelope.claim.retire();
            if let Some(reply) = &envelope.reply {
                match state {
                    InFlight::Ready(_) => {
                        // Ready can also describe the narrow interval after
                        // the reply's DISPATCHED CAS but before publishing
                        // the active frame. The queued rejection wins only
                        // before that CAS; otherwise close the started reply.
                        reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                        reply.close_started();
                    }
                    InFlight::Indeterminate(_) => reply.close_started(),
                }
            }
        }

        // Detach all Rc-local owners under short borrows. Registration and
        // callable destructors may reenter the queue, so none run while a
        // RefCell guard is held. Retire claims before releasing the roots.
        let properties = std::mem::take(&mut *self.0.property_registrations.borrow_mut());
        let registrations = std::mem::take(&mut *self.0.registrations.borrow_mut());
        for registration in registrations.values() {
            registration.live.retire();
        }
        for property in &properties {
            property.owner.live.retire();
        }

        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        {
            let deferred = std::mem::take(&mut *self.0.deferred.borrow_mut());
            for entry in deferred {
                let envelope = entry.envelope;
                envelope.claim.retire();
                if let Some(reply) = &envelope.reply {
                    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                }
            }
        }

        // Host submission racing close may land just after this drain. Its
        // post-send closed check rejects its own ticket; no closed queue may
        // process an envelope or retain a live callable registration.
        loop {
            let received = { self.0.receiver.borrow().try_recv() };
            let Ok(envelope) = received else {
                break;
            };
            envelope.claim.retire();
            if let Some(reply) = envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
        }
        drop(in_flight);
        drop(active);
        drop(properties);
        drop(registrations);
    }

    /// Start a new command on a session whose earlier command left an
    /// indeterminate callback invocation. That invocation was reported to the
    /// earlier command and stays unreplayed. Every registration, property
    /// callback, queued ticket and deferred event admitted before this point
    /// retires, as `close` retires them, and the session admits new
    /// registrations again. Returns whether an indeterminate session was
    /// retired. A healthy session, a closed one, or one with a callback
    /// frame, drain or execution drive still on its stack is unchanged.
    pub fn retire_indeterminate_for_new_command(&self) -> bool {
        if self.is_closed()
            || !self.0.quarantined.load(Ordering::Acquire)
            || !self.0.active.borrow().is_empty()
            || self.0.draining.get()
            || self.0.driving.get()
        {
            return false;
        }
        signal_waiters(&self.0.wait_wake);
        let in_flight = self.0.in_flight.borrow_mut().take();
        if let Some(state) = &in_flight {
            let envelope = state.envelope();
            envelope.claim.retire();
            if let Some(reply) = &envelope.reply {
                match state {
                    InFlight::Ready(_) => {
                        reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                        reply.close_started();
                    }
                    InFlight::Indeterminate(_) => reply.close_started(),
                }
            }
        }
        let properties = std::mem::take(&mut *self.0.property_registrations.borrow_mut());
        let registrations = std::mem::take(&mut *self.0.registrations.borrow_mut());
        for registration in registrations.values() {
            registration.live.retire();
        }
        for property in &properties {
            property.owner.live.retire();
        }
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        let deferred = std::mem::take(&mut *self.0.deferred.borrow_mut());
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        for entry in &deferred {
            entry.envelope.claim.retire();
            if let Some(reply) = &entry.envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
        }
        loop {
            let received = { self.0.receiver.borrow().try_recv() };
            let Ok(envelope) = received else {
                break;
            };
            envelope.claim.retire();
            if let Some(reply) = envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
        }
        // Every claim that could observe the fence has retired, so lifting
        // it cannot readmit an earlier ingress.
        self.0.quarantined.store(false, Ordering::Release);
        drop(in_flight);
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        drop(deferred);
        drop(properties);
        drop(registrations);
        true
    }

    pub fn is_closed(&self) -> bool {
        self.0.closed.load(Ordering::Acquire)
    }

    /// Leave this session with a started callback whose drain was abandoned,
    /// the state a crashed or dropped callback drive leaves behind.
    #[cfg(any(test, feature = "interaction-test-hooks"))]
    pub fn abandon_started_callback_for_testing(
        &self,
        selected: RuntimeContext,
    ) -> Result<(), RuntimeError> {
        let started = Rc::new(Cell::new(false));
        let callback: Rc<GraphicsCallbackResponder> = {
            let started = Rc::clone(&started);
            Rc::new(move |_| {
                started.set(true);
                Box::pin(std::future::pending())
            })
        };
        let (registration, ingress) = self.register_inner(
            selected,
            7,
            GraphicsCallbackKind::PanActionPre,
            None,
            callback,
        )?;
        ingress
            .send(GraphicsCallbackHostEvent {
                figure: 7,
                kind: GraphicsCallbackKind::PanActionPre,
                position: None,
            })
            .map_err(|_| build_runtime_error("test event was not admitted").build())?;
        let mut processing = Box::pin(self.process());
        // Cooperation checkpoints may yield before the callback starts.
        for _ in 0..1024 {
            let polled = futures::executor::block_on(futures::future::poll_fn(|context| {
                std::task::Poll::Ready(std::future::Future::poll(processing.as_mut(), context))
            }));
            if polled.is_ready() {
                return Err(build_runtime_error("test callback did not stay pending").build());
            }
            if started.get() {
                break;
            }
        }
        if !started.get() {
            return Err(build_runtime_error("test callback did not start").build());
        }
        drop(processing);
        drop(registration);
        Ok(())
    }

    /// Whether this session admits a new callback registration now.
    #[cfg(any(test, feature = "interaction-test-hooks"))]
    pub fn registration_admission_for_testing(&self) -> Result<(), RuntimeError> {
        self.require_registration_admission()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::RuntimeExecutionService;
    use std::future::Future;
    use std::num::NonZeroUsize;
    use std::task::Poll;

    fn selected() -> RuntimeContext {
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
    }

    fn queue() -> RuntimeGraphicsCallbackQueue {
        RuntimeGraphicsCallbackQueue::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(2).unwrap(),
        )
    }

    fn event() -> GraphicsCallbackHostEvent {
        GraphicsCallbackHostEvent {
            figure: 7,
            kind: GraphicsCallbackKind::PanActionPre,
            position: None,
        }
    }

    #[test]
    fn close_retires_queued_tickets_and_callable_roots_with_external_queue_clone() {
        struct Dropped {
            count: Rc<Cell<usize>>,
            owner: WeakRuntimeGraphicsCallbackQueue,
        }
        impl Drop for Dropped {
            fn drop(&mut self) {
                let owner = self.owner.upgrade().expect("external queue stays alive");
                assert!(owner.0.registrations.borrow_mut().is_empty());
                assert!(owner.0.property_registrations.borrow_mut().is_empty());
                self.count.set(self.count.get() + 1);
            }
        }
        let owner = queue();
        let external = owner.clone();
        let drops = Rc::new(Cell::new(0));
        let witness = Dropped {
            count: drops.clone(),
            owner: owner.downgrade(),
        };
        let callback: Rc<GraphicsCallbackResponder> = Rc::new(move |_| {
            let _keep_witness = &witness;
            Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
        });
        let (_registration, ingress) = owner
            .register_response(
                selected(),
                7,
                GraphicsCallbackKind::PanActionPre,
                callback.clone(),
            )
            .unwrap();
        drop(callback);
        let first = ingress.request(event()).unwrap();
        let second = ingress.request(event()).unwrap();
        owner.close();
        owner.close();
        assert!(external.is_closed());
        assert!(!ingress.is_live());
        assert_eq!(drops.get(), 1, "closed owner releases the callable root");
        assert_eq!(
            futures::executor::block_on(first),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert_eq!(
            futures::executor::block_on(second),
            Err(GraphicsCallbackHostFailure::Retired)
        );
        assert_eq!(
            ingress.request(event()).err().unwrap().failure,
            GraphicsCallbackIngressFailure::Retired
        );
        assert_eq!(
            futures::executor::block_on(external.process())
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:CallbackSessionRetired")
        );
    }

    #[test]
    fn new_command_retires_an_indeterminate_session_and_admits_registrations() {
        let owner = queue();
        assert!(
            !owner.retire_indeterminate_for_new_command(),
            "a healthy session keeps its registrations"
        );
        owner
            .abandon_started_callback_for_testing(selected())
            .unwrap();
        assert_eq!(
            futures::executor::block_on(owner.process())
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:CallbackIndeterminate"),
            "the abandoned invocation stays indeterminate for its own command"
        );
        assert_eq!(
            owner
                .registration_admission_for_testing()
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:CallbackIndeterminate")
        );
        let calls = Rc::new(Cell::new(0));
        let earlier: Rc<GraphicsCallbackResponder> =
            Rc::new(|_| Box::pin(async { Ok(GraphicsCallbackResult::Completed) }));
        assert!(owner
            .register_response(selected(), 7, GraphicsCallbackKind::PanActionPre, earlier)
            .is_err());

        assert!(owner.retire_indeterminate_for_new_command());
        assert!(!owner.is_closed());
        owner.registration_admission_for_testing().unwrap();
        futures::executor::block_on(owner.process()).unwrap();
        let callback: Rc<GraphicsCallbackResponder> = {
            let calls = calls.clone();
            Rc::new(move |_| {
                calls.set(calls.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            })
        };
        let (_registration, ingress) = owner
            .register_response(selected(), 7, GraphicsCallbackKind::PanActionPre, callback)
            .unwrap();
        for expected in 1..=2 {
            let ticket = ingress.request(event()).unwrap();
            futures::executor::block_on(owner.process()).unwrap();
            assert_eq!(
                futures::executor::block_on(ticket),
                Ok(GraphicsCallbackResult::Completed)
            );
            assert_eq!(calls.get(), expected);
        }
        assert!(!owner.retire_indeterminate_for_new_command());
        assert!(
            ingress.is_live(),
            "the new command's callback stays registered"
        );
    }

    #[test]
    fn closing_started_callback_reports_indeterminate_without_replay() {
        let owner = queue();
        let calls = Rc::new(Cell::new(0));
        let callback: Rc<GraphicsCallbackResponder> = {
            let calls = calls.clone();
            Rc::new(move |_| {
                calls.set(calls.get() + 1);
                Box::pin(futures::future::pending())
            })
        };
        let (_registration, ingress) = owner
            .register_response(selected(), 7, GraphicsCallbackKind::PanActionPre, callback)
            .unwrap();
        let ticket = ingress.request(event()).unwrap();
        let mut processing = Box::pin(owner.process());
        futures::executor::block_on(futures::future::poll_fn(|context| {
            assert!(processing.as_mut().poll(context).is_pending());
            Poll::Ready(())
        }));
        assert_eq!(calls.get(), 1);
        owner.close();
        assert_eq!(
            ticket.disposition(),
            GraphicsCallbackDisposition::Indeterminate
        );
        assert_eq!(
            futures::executor::block_on(ticket),
            Err(GraphicsCallbackHostFailure::Indeterminate)
        );
        drop(processing);
        assert_eq!(calls.get(), 1);
        assert_eq!(
            futures::executor::block_on(owner.process())
                .unwrap_err()
                .identifier(),
            Some("RunMat:graphics:CallbackSessionRetired")
        );
    }

    #[test]
    fn close_between_reply_begin_and_invoking_publication_is_indeterminate() {
        let owner = queue();
        let calls = Rc::new(Cell::new(0));
        let callback: Rc<GraphicsCallbackResponder> = {
            let calls = calls.clone();
            Rc::new(move |_| {
                calls.set(calls.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            })
        };
        let (_registration, ingress) = owner
            .register_response(selected(), 7, GraphicsCallbackKind::PanActionPre, callback)
            .unwrap();
        let ticket = ingress.request(event()).unwrap();
        let envelope = Arc::new(owner.0.receiver.borrow().try_recv().unwrap());
        *owner.0.in_flight.borrow_mut() = Some(InFlight::Ready(Arc::clone(&envelope)));
        let mut invocation = envelope.claim.begin().expect("live claim");
        let reply = envelope.reply.as_ref().expect("host request");
        assert!(reply.begin(), "dispatch CAS wins before close");

        // No callback has been called yet, but the host can no longer safely
        // replay the request: close observes Ready with a dispatched reply.
        owner.close();
        assert_eq!(calls.get(), 0);
        assert_eq!(
            ticket.disposition(),
            GraphicsCallbackDisposition::Indeterminate
        );
        invocation.terminal();
        reply.complete(Ok(GraphicsCallbackResult::Completed));
        assert_eq!(
            futures::executor::block_on(ticket),
            Err(GraphicsCallbackHostFailure::Indeterminate)
        );
        assert_eq!(calls.get(), 0);
    }

    #[test]
    fn dropped_queued_ticket_after_claim_acquisition_cannot_publish_callback() {
        let owner = queue();
        let calls = Rc::new(Cell::new(0));
        let callback: Rc<GraphicsCallbackResponder> = {
            let calls = calls.clone();
            Rc::new(move |_| {
                calls.set(calls.get() + 1);
                Box::pin(async { Ok(GraphicsCallbackResult::Completed) })
            })
        };
        let (_registration, ingress) = owner
            .register_response(selected(), 7, GraphicsCallbackKind::PanActionPre, callback)
            .unwrap();
        let mut ticket = ingress.request(event()).unwrap();
        let envelope = owner.0.receiver.borrow().try_recv().unwrap();
        let mut invocation = envelope.claim.begin().expect("claim acquired");
        assert_eq!(ticket.abandon(), GraphicsCallbackDisposition::NotPublished);
        assert!(!envelope.reply.as_ref().expect("host request").begin());
        invocation.abort_before_invocation();
        drop(invocation);
        assert_eq!(calls.get(), 0);
        assert_eq!(
            envelope.claim.retire(),
            GraphicsCallbackDisposition::NotPublished
        );
        drop(ticket);
    }
}
