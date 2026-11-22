//! Reentrant callback lookups use the original VM workspace effect boundary.

use super::RuntimeContext;
use crate::RuntimeError;
use runmat_execution::cancellation::CancellationToken;

/// Retain the exact workspace at a selected foreground callback boundary.
///
/// The current VM frame owns admission and can delegate to its existing
/// publishing frame. This guard cannot select another workspace, create a
/// projection, or copy the current frame back into the session.
pub struct GraphicsCallbackWorkspaceHandoff<'a> {
    runtime: &'a RuntimeContext,
    generation: CancellationToken,
    entered: bool,
}

impl<'a> GraphicsCallbackWorkspaceHandoff<'a> {
    pub fn capture(runtime: &'a RuntimeContext) -> Self {
        Self {
            runtime,
            generation: runtime.cancellation(),
            entered: false,
        }
    }

    fn checkpoint(&self) -> Result<(), RuntimeError> {
        if self.generation.is_cancelled()
            || !self
                .generation
                .same_generation(&self.runtime.cancellation())
        {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(self.runtime)));
        }
        Ok(())
    }

    /// Make the admitted caller prefix visible before the first child body.
    /// Later children read the canonical state after the preceding children.
    pub fn before_callback(&mut self) -> Result<(), RuntimeError> {
        self.checkpoint()?;
        if !self.entered {
            if let Some(workspace) = self.runtime.service_ports().workspace() {
                workspace.ensure_effect_authority_with_context(self.runtime)?;
            }
            self.entered = true;
        }
        Ok(())
    }

    /// Read the ordered child effects into the same suspended VM frame
    /// before that frame executes its next instruction.
    pub fn resume(self) -> Result<(), RuntimeError> {
        if !self.entered {
            return Ok(());
        }
        self.checkpoint()?;
        if let Some(workspace) = self.runtime.service_ports().workspace() {
            workspace.ensure_effect_authority_with_context(self.runtime)?;
        }
        Ok(())
    }
}
