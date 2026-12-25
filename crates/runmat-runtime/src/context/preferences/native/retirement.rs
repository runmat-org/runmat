//! Own a queued blocking preference worker and its deferred-work lease.
//!
//! Tokio may discard a queued closure without polling it. Explicitly retire
//! the work capture before the lease in that case and on unwind.

use runmat_execution::profiling::{CommandDeferredWork, DeferredWorkTerminal};

pub(super) struct BlockingWork<F> {
    work: Option<F>,
    deferred: Option<CommandDeferredWork>,
}

impl<F> BlockingWork<F> {
    pub(super) fn new(work: F, deferred: Option<CommandDeferredWork>) -> Self {
        Self {
            work: Some(work),
            deferred,
        }
    }

    pub(super) fn run<R>(mut self) -> R
    where
        F: FnOnce() -> R,
    {
        let work = self.work.take().expect("blocking work is consumed once");
        let result = work();
        if let Some(deferred) = self.deferred.take() {
            deferred.complete(DeferredWorkTerminal::Completed);
        }
        result
    }
}

impl<F> Drop for BlockingWork<F> {
    fn drop(&mut self) {
        drop(self.work.take());
        drop(self.deferred.take());
    }
}

#[cfg(test)]
#[path = "retirement_tests.rs"]
mod tests;
