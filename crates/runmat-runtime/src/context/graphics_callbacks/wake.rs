//! Bounded cross-lane wake for one session-owned callback drain.
//!
//! The GUI owns only `GraphicsCallbackIngress` (Send metadata); this wake
//! stores at most one permit and never captures a RuntimeContext or callable.

use super::*;

impl RuntimeGraphicsCallbackQueue {
    /// Wait for a host admission or owner close. A notification can be
    /// coalesced or spuriously observed after a prior drain, so the caller
    /// must invoke the sole ordered `process()` owner and then wait again.
    /// `false` means this session queue has retired.
    pub(super) async fn wait_for_host_admission(&self) -> bool {
        if self.is_closed() {
            return false;
        }
        self.0.admission_wake.notified().await;
        !self.is_closed()
    }

    /// The session lane must not start an idle drain while a drawnow flush
    /// owns the same ordered queue. A later host wake remains coalesced until
    /// that drain returns, at which point it can be observed again.
    pub(super) fn drain_in_progress(&self) -> bool {
        self.0.draining.get()
    }
}

#[cfg(test)]
#[path = "wake_tests.rs"]
mod tests;
