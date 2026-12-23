//! Visibility supplied by the actual MEX session owner, not its Core consumer.
use super::*;
#[cfg(test)]
use runmat_mex::DirectMexBoundaryHostServices;

impl MexRuntimeSession {
    pub(super) fn visit_session_retained_values(
        &self,
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        // Native lanes can own persistent MxArrays, callback RuntimeContexts and
        // in-flight command values on another thread. Isolated clients retain
        // origin RuntimeContexts. Their complete visibility is not yet exposed;
        // a module path or an idle-looking queue does not prove their absence.
        if self.shutdown_in_progress.get()
            || self.native_lane.try_borrow().ok()?.is_some()
            || !self.native_modules.try_borrow().ok()?.is_empty()
            || !self.isolated.try_borrow().ok()?.is_empty()
            || !self.active_isolated.try_borrow().ok()?.is_empty()
        {
            return None;
        }
        for context in self.native_values.try_borrow().ok()?.values() {
            context.visit_retained_handles(&mut |handle| {
                // Only the lightweight handle identity is wrapped. Managed
                // payloads remain borrowed through the existing Value visitor.
                visitor(&Value::HandleObject(handle.clone()))
            })?;
        }
        // Artifact paths/identities and isolation policy contain no Values.
        // In particular, an uninitialized default adapter is provably empty.
        Some(())
    }
}

#[cfg(test)]
mod tests;
