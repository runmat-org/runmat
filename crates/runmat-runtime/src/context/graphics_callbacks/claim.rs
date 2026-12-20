//! Atomic replacement fence for one session-owned graphics callback claim.
use super::GraphicsCallbackDisposition;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const RETIRED: usize = 1 << (usize::BITS - 1);
const INDETERMINATE: usize = 1 << (usize::BITS - 2);
const PUBLISHED: usize = 1 << (usize::BITS - 3);
#[cfg(any(test, feature = "plot-core"))]
const SELECTED_FIGURE_CLOSED: usize = 1 << (usize::BITS - 4);
const SOURCE_DELETED: usize = 1 << (usize::BITS - 5);
/// With SOURCE_DELETED: the source's Interruptible was 'off' when deleted.
const DELETED_UNINTERRUPTIBLE: usize = 1 << (usize::BITS - 6);
const ACTIVE_MASK: usize = DELETED_UNINTERRUPTIBLE - 1;

#[derive(Default)]
pub(super) struct CallbackClaim(AtomicUsize);

impl CallbackClaim {
    pub(super) fn is_live(&self) -> bool {
        self.0.load(Ordering::Acquire) & RETIRED == 0
    }

    /// Retire the still-active claim as part of canonical Figure deletion.
    /// A prior replacement or generic revoke wins the same atomic fence.
    #[cfg(any(test, feature = "plot-core"))]
    pub(super) fn retire_for_selected_figure_close(&self) -> bool {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state & (RETIRED | INDETERMINATE) == 0 && state & ACTIVE_MASK == 1)
                    .then_some(state | RETIRED | SELECTED_FIGURE_CLOSED)
            })
            .is_ok()
    }

    #[cfg(any(test, feature = "plot-core"))]
    pub(super) fn selected_figure_closed(&self) -> bool {
        self.0.load(Ordering::Acquire) & SELECTED_FIGURE_CLOSED != 0
    }

    /// Retire the claim because its registration (the callback's source
    /// object) was dropped. An invocation already running from this claim
    /// keeps its authority for the rest of its run, as MATLAB keeps running
    /// a callback after it deletes its own source; no later invocation can
    /// begin. A prior retirement (replacement, close) keeps its meaning.
    /// `interruptible` is the source's Interruptible at deletion; the running
    /// invocation keeps that policy after its source is gone.
    pub(super) fn retire_for_source_deletion(&self, interruptible: bool) {
        let deleted = if interruptible {
            SOURCE_DELETED
        } else {
            SOURCE_DELETED | DELETED_UNINTERRUPTIBLE
        };
        let _ = self
            .0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                Some(if state & RETIRED == 0 && state & ACTIVE_MASK > 0 {
                    state | RETIRED | deleted
                } else {
                    state | RETIRED
                })
            });
    }

    /// Authority of an invocation that already began from this claim: the
    /// claim is live, or its source was deleted while the invocation ran.
    /// Every plot-core build uses it: the editor final-draft phase checks it too.
    #[cfg(any(test, feature = "plot-core"))]
    pub(super) fn authorizes_running_invocation(&self) -> bool {
        self.is_live() || self.source_deleted_during_invocation()
    }

    pub(super) fn source_deleted_during_invocation(&self) -> bool {
        self.0.load(Ordering::Acquire) & SOURCE_DELETED != 0
    }

    /// The Interruptible value the source had when it was deleted during
    /// the running invocation; None while the source is not deleted.
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    pub(super) fn interruptible_at_source_deletion(&self) -> Option<bool> {
        let state = self.0.load(Ordering::Acquire);
        (state & SOURCE_DELETED != 0).then_some(state & DELETED_UNINTERRUPTIBLE == 0)
    }

    pub(super) fn begin(self: &Arc<Self>) -> Option<ActiveCallbackClaim> {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                if state & (RETIRED | INDETERMINATE) == 0 && state & ACTIVE_MASK < ACTIVE_MASK {
                    Some(state + 1)
                } else {
                    None
                }
            })
            .ok()?;
        Some(ActiveCallbackClaim {
            claim: Arc::clone(self),
            terminal: false,
        })
    }

    pub(super) fn retire(&self) -> GraphicsCallbackDisposition {
        let prior = self.0.fetch_or(RETIRED, Ordering::AcqRel);
        if prior & (ACTIVE_MASK | INDETERMINATE) != 0 {
            GraphicsCallbackDisposition::Indeterminate
        } else if prior & PUBLISHED != 0 {
            GraphicsCallbackDisposition::Published
        } else {
            GraphicsCallbackDisposition::NotPublished
        }
    }
}

pub(super) struct ActiveCallbackClaim {
    claim: Arc<CallbackClaim>,
    terminal: bool,
}

impl ActiveCallbackClaim {
    /// A host ticket retired after claim acquisition but before dispatch.
    /// No callback ran, so neither publication nor an indeterminate effect
    /// may be recorded by this guard's Drop.
    pub(super) fn abort_before_invocation(&mut self) {
        self.terminal = true;
    }

    pub(super) fn terminal(&mut self) {
        self.claim.0.fetch_or(PUBLISHED, Ordering::AcqRel);
        self.terminal = true;
    }
}

impl Drop for ActiveCallbackClaim {
    fn drop(&mut self) {
        if !self.terminal {
            self.claim.0.fetch_or(INDETERMINATE, Ordering::AcqRel);
        }
        let prior = self.claim.0.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prior & ACTIVE_MASK > 0);
    }
}

#[cfg(test)]
#[path = "claim_tests.rs"]
mod tests;
