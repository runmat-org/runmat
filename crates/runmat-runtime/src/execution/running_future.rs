use crate::context::RuntimeContext;
use crate::execution::{ExecutionServiceError, RootedValueSequence};
use runmat_execution::CancellationReason;
#[cfg(test)]
use runmat_value::Value;

/// Owns exactly the service handle transitioned to Running by begin_await.
/// Cancellation/abandonment never drains unrelated futures or sibling scopes.
#[must_use]
pub struct RunningFutureLease {
    runtime: RuntimeContext,
    handle: super::FutureExecutionHandle,
    complete: bool,
}

impl RunningFutureLease {
    /// Take ownership only after this service returns `AwaitAction::ExecuteFuture`.
    pub fn new(runtime: RuntimeContext, handle: impl Into<super::FutureExecutionHandle>) -> Self {
        Self {
            runtime,
            handle: handle.into(),
            complete: false,
        }
    }

    pub fn complete(
        &mut self,
        result: Result<RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        self.runtime
            .execution()
            .complete_future(self.handle.completion_ref(), result)?;
        self.complete = true;
        Ok(())
    }
}

impl Drop for RunningFutureLease {
    fn drop(&mut self) {
        if !self.complete {
            let _context = self.runtime.enter();
            let reason = self
                .runtime
                .cancellation()
                .reason()
                .unwrap_or(CancellationReason::ParentScope);
            // Drop cannot report an error. This is the exact live handle from
            // this service; a backend rejection must not trigger a wider drain
            // or a fabricated successful completion.
            let _ = self
                .runtime
                .execution()
                .cancel(&self.handle.retained_value(), reason);
        }
    }
}

#[cfg(test)]
mod tests;
