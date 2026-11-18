//! Exact same-worker surface prerequisite. The plot domain remains the existing
//! SharedGlobalRegistry; this port does not assert a session-private registry.
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::{build_runtime_error, RuntimeError};
use std::rc::{Rc, Weak};

/// Nonserialized weak attachment to one installed surface lifetime and original
/// Runtime. Numeric IDs describe routing only and cannot keep a surface alive.
pub struct WebSurfacePresentationPort {
    surface: u32,
    lifetime: Weak<()>,
    binding: Weak<()>,
    receiver: runmat_value::GraphicsReceiverRef,
    context: RuntimeContextLocalId,
}
impl WebSurfacePresentationPort {
    pub fn receiver(&self) -> &runmat_value::GraphicsReceiverRef {
        &self.receiver
    }
    pub(super) fn surface_id(&self) -> u32 {
        self.surface
    }

    pub(super) fn validate(
        &self,
        runtime: &RuntimeContext,
        current: &Rc<()>,
        binding: &Rc<()>,
    ) -> Result<(), RuntimeError> {
        if self.context != runtime.local_identity()
            || !self
                .lifetime
                .upgrade()
                .is_some_and(|original| Rc::ptr_eq(&original, current))
            || !self
                .binding
                .upgrade()
                .is_some_and(|original| Rc::ptr_eq(&original, binding))
        {
            return Err(build_runtime_error(
                "selected web surface lifetime or Runtime differs from its original attachment",
            )
            .with_identifier("RunMat:graphics:WebSurfaceRetired")
            .build());
        }
        ensure_not_cancelled(runtime)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected web presentation",
            "the existing Web renderer requires unrestricted workspace",
        )
    }

    /// Side-effect-free same-host preflight for the current property proposal.
    /// Presentation independently revalidates the resulting exact scene.
    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn admit_scene_update(
        &self,
        runtime: &RuntimeContext,
        proposal: &crate::context::RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        super::wasm::admit_selected_surface(self, runtime, proposal)
    }

    /// Synchronous real renderer completion, not a lazy Runtime flush operation.
    /// An adapter must call this only after its operation's first poll, marking
    /// dispatch before entry; success certifies presentation with callbacks
    /// deferred. It does not certify browser compositor scanout or callback work.
    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn present_selected_scene(
        &self,
        runtime: &RuntimeContext,
        scene: &crate::context::RuntimeGraphicsScene,
    ) -> Result<crate::context::GraphicsFlushReceipt, RuntimeError> {
        super::wasm::present_selected_surface(self, runtime, scene)
    }
}

/// Trusted same-worker host selection. This does not install a presentation
/// service, infer a surface from figure handles or grant callbacks to a session.
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
pub fn capture_surface_presentation_port(
    runtime: &RuntimeContext,
    surface: u32,
) -> Result<WebSurfacePresentationPort, RuntimeError> {
    ensure_not_cancelled(runtime)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "selected web presentation",
        "the existing Web renderer requires unrestricted workspace",
    )?;
    let (lifetime, binding, receiver) = super::wasm::surface_selection(surface)?;
    Ok(WebSurfacePresentationPort {
        surface,
        lifetime,
        binding,
        receiver,
        context: runtime.local_identity(),
    })
}

fn ensure_not_cancelled(runtime: &RuntimeContext) -> Result<(), RuntimeError> {
    if runtime.is_cancelled() {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(runtime)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_surface_lifetime_cannot_rebind_to_same_numeric_id_or_foreign_runtime() {
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let foreign =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let installed = Rc::new(());
        let binding = Rc::new(());
        let port = WebSurfacePresentationPort {
            surface: 7,
            lifetime: Rc::downgrade(&installed),
            binding: Rc::downgrade(&binding),
            receiver: runmat_value::GraphicsReceiverRef::issued(
                runmat_value::GraphicsReceiverKind::Figure { figure: 7 },
                1,
            ),
            context: runtime.local_identity(),
        };
        assert_eq!(port.surface_id(), 7);
        assert!(port.validate(&runtime, &installed, &binding).is_ok());
        assert!(port.validate(&foreign, &installed, &binding).is_err());
        let rebound = Rc::new(());
        assert!(
            port.validate(&runtime, &installed, &rebound).is_err(),
            "A to B to A cannot revive the selected binding"
        );
        assert_eq!(
            port.receiver().kind(),
            runmat_value::GraphicsReceiverKind::Figure { figure: 7 }
        );
        let replacement = Rc::new(());
        assert!(port.validate(&runtime, &replacement, &binding).is_err());
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(port.validate(&runtime, &installed, &binding).is_err());
        drop(installed);
        assert!(port.lifetime.upgrade().is_none());
        assert!(port.validate(&runtime, &replacement, &binding).is_err());
    }
}
