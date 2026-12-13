//! Reuse of decoded, validated nonlinear blocks and semantic states within one replay scope.
//!
//! Publishing a nonlinear study replays its original phase chain more than once: the root
//! import, then a block prefix for each projected block. Every replay reads the same stored
//! blocks and states. Decoding and validating a block with its accepted point history is the
//! dominant cost, and a terminal block is decoded again inside each state that carries it.
//!
//! The owner of an immutable source creates one `DecodeReuse` and runs each replay inside
//! [`DecodeReuse::scope`]. Within the scope, `NonlinearSolidBlockArtifact::from_canonical_bytes`
//! and `CanonicalSemanticState::from_canonical_bytes` look up the SHA-256 of the exact bytes
//! they were handed:
//!
//! - A hit returns a clone of the value decoded and validated from identical bytes. Decoding
//!   and validation are deterministic and depend only on those bytes, so the clone is the value
//!   a fresh decode would return. A block entry is also keyed by the expected identity, so a
//!   block is never accepted under an identity it was not checked against.
//! - A miss decodes and validates as usual and records the value only when both succeed.
//!   Changed bytes have a different digest, so a tampered block or state is always decoded
//!   and validated afresh, and refused.
//!
//! Outside a scope, and on other threads, decoding is unchanged. Entries live until the owner
//! clears or drops the reuse.
use super::{AnalysisExecutionResult, CanonicalSemanticState, NonlinearSolidBlockArtifact};
use runmat_execution::Digest;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct DecodeReuse {
    blocks: Mutex<HashMap<(Digest, Digest), NonlinearSolidBlockArtifact>>,
    states: Mutex<HashMap<Digest, CanonicalSemanticState>>,
}

impl std::fmt::Debug for DecodeReuse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeReuse").finish_non_exhaustive()
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<Arc<DecodeReuse>>> = const { RefCell::new(None) };
}

struct Restore(Option<Arc<DecodeReuse>>);

impl Drop for Restore {
    fn drop(&mut self) {
        let previous = self.0.take();
        ACTIVE.with(|active| *active.borrow_mut() = previous);
    }
}

impl DecodeReuse {
    /// Run `f` with this reuse active on the current thread. Nested scopes restore the outer
    /// reuse on exit, including on unwind.
    pub fn scope<R>(self: &Arc<Self>, f: impl FnOnce() -> R) -> R {
        let previous = ACTIVE.with(|active| active.borrow_mut().replace(Arc::clone(self)));
        let _restore = Restore(previous);
        f()
    }

    /// Release every held value.
    pub fn clear(&self) {
        lock(&self.blocks).clear();
        lock(&self.states).clear();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn active() -> Option<Arc<DecodeReuse>> {
    ACTIVE.with(|active| active.borrow().clone())
}

pub(super) fn block(
    bytes: &[u8],
    expected_identity: Digest,
    decode: impl FnOnce() -> AnalysisExecutionResult<NonlinearSolidBlockArtifact>,
) -> AnalysisExecutionResult<NonlinearSolidBlockArtifact> {
    let Some(reuse) = active() else {
        return decode_counted(decode);
    };
    let key = (Digest::sha256(bytes), expected_identity);
    if let Some(value) = lock(&reuse.blocks).get(&key) {
        return Ok(value.clone());
    }
    let value = decode_counted(decode)?;
    lock(&reuse.blocks).insert(key, value.clone());
    Ok(value)
}

pub(super) fn state(
    bytes: &[u8],
    decode: impl FnOnce() -> AnalysisExecutionResult<CanonicalSemanticState>,
) -> AnalysisExecutionResult<CanonicalSemanticState> {
    let Some(reuse) = active() else {
        return decode_counted(decode);
    };
    let key = Digest::sha256(bytes);
    if let Some(value) = lock(&reuse.states).get(&key) {
        return Ok(value.clone());
    }
    let value = decode_counted(decode)?;
    lock(&reuse.states).insert(key, value.clone());
    Ok(value)
}

fn decode_counted<T>(
    decode: impl FnOnce() -> AnalysisExecutionResult<T>,
) -> AnalysisExecutionResult<T> {
    #[cfg(test)]
    DECODES.with(|count| count.set(count.get() + 1));
    decode()
}

#[cfg(test)]
thread_local! {
    static DECODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Full decodes (decode plus validation) of blocks and states on this thread (tests only).
#[cfg(test)]
pub(crate) fn decodes() -> u64 {
    DECODES.with(|count| count.get())
}
