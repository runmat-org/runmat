//! Safepoint polls for crates that run long CPU work on a mutator thread
//! without depending on `runmat-gc` (the parser, HIR and MIR passes, code
//! generation, artifact decoding).
//!
//! `runmat-gc` owns the stop request: it installs its safepoint handler and
//! then sets the flag here when a collection on one thread needs the other
//! attached threads to stop. A poll costs one atomic load while no stop is
//! requested.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static HANDLER: OnceLock<fn()> = OnceLock::new();

/// Stop here if another thread requested a stop. Call it in loops that can
/// run for more than a few milliseconds without allocating GC values, only
/// where every GC handle the thread still needs is rooted. A stopped thread
/// publishes its roots and waits for the collection to finish.
#[inline]
pub fn safepoint_poll() {
    if STOP_REQUESTED.load(Ordering::SeqCst) {
        poll_slow();
    }
}

#[cold]
#[inline(never)]
fn poll_slow() {
    if let Some(handler) = HANDLER.get() {
        handler();
    }
}

/// Whether a stop is requested. Read by the collector's own polls.
#[doc(hidden)]
#[inline]
pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

/// Set or clear the stop request. Only the collector calls this, after
/// [`install_safepoint_handler`].
#[doc(hidden)]
pub fn set_stop_requested(requested: bool) {
    STOP_REQUESTED.store(requested, Ordering::SeqCst);
}

/// Install the function that [`safepoint_poll`] runs while a stop is
/// requested. The first installation wins.
#[doc(hidden)]
pub fn install_safepoint_handler(handler: fn()) {
    let _ = HANDLER.set(handler);
}
