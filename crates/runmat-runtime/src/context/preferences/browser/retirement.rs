//! Retain an IndexedDB observer subject until its actual terminal event.

use runmat_execution::profiling::{CommandDeferredWork, DeferredWorkTerminal};

pub(super) struct Observer<T> {
    subject: Option<T>,
    deferred: Option<CommandDeferredWork>,
}

impl<T> Observer<T> {
    pub(super) fn new(subject: T, deferred: Option<CommandDeferredWork>) -> Self {
        Self {
            subject: Some(subject),
            deferred,
        }
    }

    pub(super) fn subject(&self) -> &T {
        self.subject.as_ref().expect("observer subject is live")
    }

    pub(super) fn finish(mut self, terminal_observed: bool) {
        drop(self.subject.take());
        if terminal_observed {
            if let Some(deferred) = self.deferred.take() {
                deferred.complete(DeferredWorkTerminal::Completed);
            }
        }
    }
}

impl<T> Drop for Observer<T> {
    fn drop(&mut self) {
        drop(self.subject.take());
        drop(self.deferred.take());
    }
}

#[cfg(test)]
#[path = "retirement_tests.rs"]
mod tests;
