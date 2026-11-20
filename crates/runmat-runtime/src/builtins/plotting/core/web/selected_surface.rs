//! Exact same-worker surface prerequisite. The plot domain remains the existing
//! SharedGlobalRegistry; this port does not assert a session-private registry.
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::{build_runtime_error, RuntimeError};
use std::cell::RefCell;
use std::rc::{Rc, Weak};

struct ExactBinding {
    binding: Weak<()>,
    receiver: Option<runmat_value::GraphicsReceiverRef>,
    reservation: Option<Rc<()>>,
}

/// Nonserialized weak attachment to one installed surface lifetime and original
/// Runtime. Numeric IDs describe routing only and cannot keep a surface alive.
pub struct WebSurfacePresentationPort {
    surface: u32,
    lifetime: Weak<()>,
    selected: RefCell<ExactBinding>,
    fresh_origin: bool,
    context: RuntimeContextLocalId,
    retired: std::cell::Cell<bool>,
}
impl WebSurfacePresentationPort {
    pub fn receiver(&self) -> Option<runmat_value::GraphicsReceiverRef> {
        self.selected.borrow().receiver.clone()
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
                .selected
                .borrow()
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

    #[cfg(any(test, all(target_arch = "wasm32", feature = "plot-web")))]
    pub(super) fn reserve_matches(&self, reservation: &Weak<()>) -> bool {
        let selected = self.selected.borrow();
        selected.receiver.is_none()
            && selected.reservation.as_ref().is_some_and(|owner| {
                reservation
                    .upgrade()
                    .is_some_and(|live| Rc::ptr_eq(owner, &live))
            })
    }

    #[cfg(any(test, all(target_arch = "wasm32", feature = "plot-web")))]
    pub(super) fn bind_first_scene(
        &self,
        new_binding: &Rc<()>,
        receiver: runmat_value::GraphicsReceiverRef,
    ) {
        let mut selected = self.selected.borrow_mut();
        debug_assert!(self.fresh_origin && selected.reservation.is_some());
        selected.binding = Rc::downgrade(new_binding);
        selected.receiver = Some(receiver);
        selected.reservation = None;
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
        let _ = self.selected.borrow_mut().reservation.take();
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn retire_selected_figure(&self, receiver: &runmat_value::GraphicsReceiverRef) {
        if self.fresh_origin {
            super::wasm::retire_fresh_surface_figure(self, receiver);
        }
        self.retire();
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub(super) fn binding_matches(&self, lifetime: &Rc<()>, binding: &Rc<()>) -> bool {
        self.lifetime
            .upgrade()
            .is_some_and(|original| Rc::ptr_eq(&original, lifetime))
            && self
                .selected
                .borrow()
                .binding
                .upgrade()
                .is_some_and(|original| Rc::ptr_eq(&original, binding))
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
        if !matches!((self.receiver(), receiver), (Some(original), Some(current)) if original.shares_lease(&current))
        {
            return Err(super::web_error("selected Figure receiver changed"));
        }
        Ok(())
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn check_fresh(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.check_context(runtime)?;
        super::wasm::check_reserved_fresh_surface(self, runtime)
    }

    #[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
    pub fn present_first_scene(
        self: Rc<Self>,
        runtime: &RuntimeContext,
        scene: crate::context::RuntimeGraphicsScene,
    ) -> Result<std::pin::Pin<Box<dyn crate::context::RuntimeGraphicsFlushOperation>>, RuntimeError>
    {
        self.check_fresh(runtime)?;
        Ok(Box::pin(SelectedPresentation {
            port: self,
            runtime: runtime.clone(),
            scene: Some(scene),
            fresh: true,
            disposition: crate::context::GraphicsFlushDisposition::NotPublished,
        }))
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
            fresh: false,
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
    let receiver = receiver
        .ok_or_else(|| super::web_error("selected surface requires an already bound Figure"))?;
    Ok(WebSurfacePresentationPort {
        surface,
        lifetime,
        selected: RefCell::new(ExactBinding {
            binding,
            receiver: Some(receiver),
            reservation: None,
        }),
        fresh_origin: false,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    })
}

#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
pub fn reserve_fresh_surface_presentation_port(
    runtime: &RuntimeContext,
    surface: u32,
) -> Result<WebSurfacePresentationPort, RuntimeError> {
    ensure_not_cancelled(runtime)?;
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "selected fresh web presentation",
        "the existing Web renderer requires unrestricted workspace",
    )?;
    let (lifetime, binding, reservation) = super::wasm::reserve_fresh_surface(surface)?;
    Ok(WebSurfacePresentationPort {
        surface,
        lifetime,
        selected: RefCell::new(ExactBinding {
            binding,
            receiver: None,
            reservation: Some(reservation),
        }),
        fresh_origin: true,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    })
}

#[cfg(all(target_arch = "wasm32", feature = "plot-web"))]
struct SelectedPresentation {
    port: Rc<WebSurfacePresentationPort>,
    runtime: RuntimeContext,
    scene: Option<crate::context::RuntimeGraphicsScene>,
    fresh: bool,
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
            this.fresh,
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
            selected: RefCell::new(ExactBinding {
                binding: Rc::downgrade(&binding),
                receiver: Some(runmat_value::GraphicsReceiverRef::issued(
                    runmat_value::GraphicsReceiverKind::Figure { figure: 7 },
                    1,
                )),
                reservation: None,
            }),
            fresh_origin: false,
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
            port.receiver().unwrap().kind(),
            runmat_value::GraphicsReceiverKind::Figure { figure: 7 }
        );
        let replacement = Rc::new(());
        assert!(port.validate(&runtime, &replacement, &binding).is_err());
        let retired = WebSurfacePresentationPort {
            surface: 7,
            lifetime: Rc::downgrade(&installed),
            selected: RefCell::new(ExactBinding {
                binding: Rc::downgrade(&binding),
                receiver: port.receiver(),
                reservation: None,
            }),
            fresh_origin: false,
            context: runtime.local_identity(),
            retired: std::cell::Cell::new(false),
        };
        retired.retire();
        assert!(retired.validate(&runtime, &installed, &binding).is_err());
        let reservation = Rc::new(());
        let reservation_weak = Rc::downgrade(&reservation);
        let fresh = WebSurfacePresentationPort {
            surface: 7,
            lifetime: Rc::downgrade(&installed),
            selected: RefCell::new(ExactBinding {
                binding: Rc::downgrade(&binding),
                receiver: None,
                reservation: Some(reservation),
            }),
            fresh_origin: true,
            context: runtime.local_identity(),
            retired: std::cell::Cell::new(false),
        };
        assert!(fresh.receiver().is_none());
        assert!(fresh.reserve_matches(&reservation_weak));
        assert!(!fresh.reserve_matches(&Rc::downgrade(&Rc::new(()))));
        let receiver = port.receiver().unwrap();
        fresh.bind_first_scene(&rebound, receiver.clone());
        assert!(reservation_weak.upgrade().is_none());
        assert!(fresh.receiver().unwrap().shares_lease(&receiver));
        assert!(fresh.validate(&runtime, &installed, &binding).is_err());
        assert!(fresh.validate(&runtime, &installed, &rebound).is_ok());
        assert!(fresh.validate(&foreign, &installed, &rebound).is_err());
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(port.validate(&runtime, &installed, &binding).is_err());
        drop(installed);
        assert!(port.lifetime.upgrade().is_none());
        assert!(port.validate(&runtime, &replacement, &binding).is_err());
    }
}
