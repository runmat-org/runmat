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
#[path = "retirement_tests.rs"]
mod tests;
