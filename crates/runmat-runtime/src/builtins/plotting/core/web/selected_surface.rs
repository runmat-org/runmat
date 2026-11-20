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
    retired: std::cell::Cell<bool>,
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
        if self.retired.get()
            || self.context != runtime.local_identity()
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

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn presented_app_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGeometry>, RuntimeError> {
        super::wasm::presented_app_geometry(self, runtime, figure, scene, slot)
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn render_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        event: crate::context::WebGraphicsPointerEvent,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGesture>, RuntimeError> {
        self.check_input_surface(runtime, surface)?;
        super::wasm::render_selected_app_input(self, runtime, event)
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub(crate) fn check_input_surface(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
    ) -> Result<(), RuntimeError> {
        if surface != self.surface {
            return Err(super::web_error("pointer event targets another surface"));
        }
        self.check_live(runtime)
    }

    pub fn retire(&self) {
        self.retired.set(true);
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn check_context(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.retired.get() || self.context != runtime.local_identity() {
            return Err(super::web_error(
                "selected web invocation or attachment has retired",
            ));
        }
        ensure_not_cancelled(runtime)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected web presentation",
            "the existing Web renderer requires unrestricted workspace",
        )
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn check_live(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.check_context(runtime)?;
        let (lifetime, binding, receiver) = super::wasm::surface_selection(self.surface)?;
        let lifetime = lifetime
            .upgrade()
            .ok_or_else(|| super::web_error("surface retired"))?;
        let binding = binding
            .upgrade()
            .ok_or_else(|| super::web_error("binding retired"))?;
        self.validate(runtime, &lifetime, &binding)?;
        if !self.receiver.shares_lease(&receiver) {
            return Err(super::web_error("selected Figure receiver changed"));
        }
        Ok(())
    }

    /// Admit one lazy exact-scene operation. This owner alone couples dispatch,
    /// abandonment and successful visible/hidden presentation disposition.
    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn present_scene_update(
        self: Rc<Self>,
        runtime: &RuntimeContext,
        scene: crate::context::RuntimeGraphicsScene,
    ) -> Result<std::pin::Pin<Box<dyn crate::context::RuntimeGraphicsFlushOperation>>, RuntimeError>
    {
        self.check_live(runtime)?;
        Ok(Box::pin(SelectedPresentation {
            port: self,
            runtime: runtime.clone(),
            scene: Some(scene),
            disposition: crate::context::GraphicsFlushDisposition::NotPublished,
        }))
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
        retired: std::cell::Cell::new(false),
    })
}

#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
struct SelectedPresentation {
    port: Rc<WebSurfacePresentationPort>,
    runtime: RuntimeContext,
    scene: Option<crate::context::RuntimeGraphicsScene>,
    disposition: crate::context::GraphicsFlushDisposition,
}
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
impl std::future::Future for SelectedPresentation {
    type Output = Result<crate::context::GraphicsFlushReceipt, RuntimeError>;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        let Some(scene) = this.scene.take() else {
            return std::task::Poll::Ready(Err(super::web_error(
                "selected presentation has retired",
            )));
        };
        std::task::Poll::Ready(super::wasm::present_selected_surface(
            &this.port,
            &this.runtime,
            &scene,
            &mut this.disposition,
        ))
    }
}
#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
impl crate::context::RuntimeGraphicsFlushOperation for SelectedPresentation {
    fn disposition(&self) -> crate::context::GraphicsFlushDisposition {
        self.disposition
    }
    fn abandon(self: std::pin::Pin<&mut Self>) -> crate::context::GraphicsFlushDisposition {
        let this = self.get_mut();
        this.scene.take();
        this.disposition
    }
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
            retired: std::cell::Cell::new(false),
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
        let retired = WebSurfacePresentationPort {
            surface: 7,
            lifetime: Rc::downgrade(&installed),
            binding: Rc::downgrade(&binding),
            receiver: port.receiver.clone(),
            context: runtime.local_identity(),
            retired: std::cell::Cell::new(false),
        };
        retired.retire();
        assert!(retired.validate(&runtime, &installed, &binding).is_err());
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(port.validate(&runtime, &installed, &binding).is_err());
        drop(installed);
        assert!(port.lifetime.upgrade().is_none());
        assert!(port.validate(&runtime, &replacement, &binding).is_err());
    }
}
