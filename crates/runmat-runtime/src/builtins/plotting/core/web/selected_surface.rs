//! Exact same-worker surface prerequisite. The plot domain remains the existing
//! SharedGlobalRegistry; this port does not assert a session-private registry.
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::{build_runtime_error, RuntimeError};
use futures::task::AtomicWaker;
use runmat_value::GraphicsReceiverRef;
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::task::{Context, Poll};

/// Lifetime of one binding installed in the renderer. Observing loss does
/// not keep the binding, renderer or canvas alive.
#[derive(Default)]
pub(super) struct WebSurfaceBinding {
    watch: RefCell<Weak<WebSurfaceLifetimeWatch>>,
}

impl WebSurfaceBinding {
    pub(super) fn retire(&self) -> Option<WakeSurfaceLifetime> {
        let watch = self.watch.borrow().upgrade()?;
        watch.latch_loss().then(|| WakeSurfaceLifetime(watch))
    }

    fn watch(
        &self,
        receiver: GraphicsReceiverRef,
        complete: Box<dyn Fn() -> bool>,
    ) -> Result<Rc<WebSurfaceLifetimeWatch>, RuntimeError> {
        let mut current = self.watch.borrow_mut();
        if current.strong_count() != 0 {
            return Err(super::web_error(
                "the selected canvas already has a lifetime waiter",
            ));
        }
        let watch = Rc::new(WebSurfaceLifetimeWatch {
            receiver,
            complete,
            lost: Cell::new(false),
            waker: AtomicWaker::new(),
        });
        *current = Rc::downgrade(&watch);
        Ok(watch)
    }
}

/// Carries a latched loss out of the renderer registry before waking.
pub(super) struct WakeSurfaceLifetime(Rc<WebSurfaceLifetimeWatch>);

impl Drop for WakeSurfaceLifetime {
    fn drop(&mut self) {
        self.0.waker.wake();
    }
}

pub(crate) struct WebSurfaceLifetimeWatch {
    receiver: GraphicsReceiverRef,
    complete: Box<dyn Fn() -> bool>,
    lost: Cell<bool>,
    waker: AtomicWaker,
}

impl WebSurfaceLifetimeWatch {
    fn latch_loss(&self) -> bool {
        // Canonical close retires the exact issuer before removing the
        // canvas. If canvas loss arrives first it remains an error even if
        // the Figure is closed before its wait is polled again.
        !super::super::state::figure_receiver_retired(&self.receiver)
            && !(self.complete)()
            && !self.lost.replace(true)
    }

    pub(crate) fn poll_loss(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.waker.register(cx.waker());
        if self.lost.get() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    }
}

struct ExactBinding {
    binding: Weak<WebSurfaceBinding>,
    receiver: Option<runmat_value::GraphicsReceiverRef>,
    reservation: Option<Rc<()>>,
    watch: Weak<WebSurfaceLifetimeWatch>,
}

/// Nonserialized weak attachment to one installed surface lifetime and original
/// Runtime. Numeric IDs describe routing only and cannot keep a surface alive.
pub struct WebSurfacePresentationPort {
    surface: u32,
    lifetime: Weak<()>,
    #[cfg(runmat_surface_host)]
    frame_owner: Rc<()>,
    selected: RefCell<ExactBinding>,
    fresh_origin: bool,
    context: RuntimeContextLocalId,
    retired: std::cell::Cell<bool>,
}
impl WebSurfacePresentationPort {
    pub fn receiver(&self) -> Option<runmat_value::GraphicsReceiverRef> {
        self.selected.borrow().receiver.clone()
    }
    pub(crate) fn surface_id(&self) -> u32 {
        self.surface
    }

    #[cfg(runmat_surface_host)]
    pub(super) fn frame_owner(&self) -> &Rc<()> {
        &self.frame_owner
    }

    pub(super) fn validate(
        &self,
        runtime: &RuntimeContext,
        current: &Rc<()>,
        binding: &Rc<WebSurfaceBinding>,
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

    #[cfg(any(test, runmat_surface_host))]
    pub(super) fn reserve_matches(&self, reservation: &Weak<()>) -> bool {
        let selected = self.selected.borrow();
        selected.receiver.is_none()
            && selected.reservation.as_ref().is_some_and(|owner| {
                reservation
                    .upgrade()
                    .is_some_and(|live| Rc::ptr_eq(owner, &live))
            })
    }

    #[cfg(any(test, runmat_surface_host))]
    pub(super) fn bind_first_scene(
        &self,
        new_binding: &Rc<WebSurfaceBinding>,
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
    #[cfg(runmat_surface_host)]
    pub fn admit_scene_update(
        &self,
        runtime: &RuntimeContext,
        proposal: &crate::context::RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        super::wasm::admit_selected_surface(self, runtime, proposal)
    }

    #[cfg(runmat_surface_host)]
    pub fn presented_app_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGeometry>, RuntimeError> {
        super::wasm::presented_app_geometry(self, runtime, figure, scene, slot)
    }

    #[cfg(runmat_surface_host)]
    pub fn presented_grid_axes_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        index: usize,
    ) -> Result<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>, RuntimeError> {
        super::wasm::presented_grid_axes_geometry(self, runtime, figure, scene, index)
    }

    #[cfg(all(runmat_surface_host, feature = "app-ui"))]
    pub(crate) fn presented_grid_components_in_view(
        &self,
        runtime: &RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridViewportRead<'_>,
    ) -> Result<Option<Vec<u8>>, RuntimeError> {
        super::wasm::presented_grid_components_in_view(self, runtime, request)
    }

    #[cfg(runmat_surface_host)]
    pub fn presented_table_position(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        id: u32,
    ) -> Result<Option<[f64; 4]>, RuntimeError> {
        super::wasm::presented_table_position(self, runtime, figure, scene, id)
    }

    #[cfg(all(runmat_surface_host, any(test, feature = "app-ui")))]
    pub fn context_popup_readback(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        menu: &runmat_value::GraphicsReceiverRef,
    ) -> Result<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>, RuntimeError> {
        super::wasm::context_popup_readback(self, runtime, figure, scene, menu)
    }

    #[cfg(runmat_surface_host)]
    pub fn render_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        event: crate::context::WebGraphicsInputEvent,
        queue: &crate::context::RuntimeGraphicsCallbackQueue,
        execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
        editor_owner: Option<&runmat_plot::plots::app_geometry::AppEditorReceipt>,
    ) -> Result<
        (
            runmat_plot::web::SelectedAppInputReceipt,
            Option<runmat_plot::plots::app_geometry::ContextPopupOpeningHandle>,
            Option<runmat_plot::plots::app_geometry::ContextLinePickingHandle>,
        ),
        RuntimeError,
    > {
        self.check_surface_route(runtime, surface)?;
        super::wasm::render_selected_app_input(self, runtime, event, queue, execution, editor_owner)
    }

    #[cfg(runmat_surface_host)]
    pub fn poll_context_opening(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        handle: &runmat_plot::plots::app_geometry::ContextPopupOpeningHandle,
        accepted: bool,
        cx: &mut std::task::Context<'_>,
    ) -> Result<
        std::task::Poll<Option<runmat_plot::plots::app_geometry::ContextPopupPresentation>>,
        RuntimeError,
    > {
        self.check_surface_route(runtime, surface)?;
        super::wasm::poll_context_opening(self, runtime, handle, accepted, cx)
    }

    #[cfg(runmat_surface_host)]
    pub fn poll_context_line(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        handle: &runmat_plot::plots::app_geometry::ContextLinePickingHandle,
        queue: &crate::context::RuntimeGraphicsCallbackQueue,
        execution: Option<&crate::context::GraphicsCallbackExecutionIngress>,
        cx: &mut std::task::Context<'_>,
    ) -> Result<std::task::Poll<crate::context::WebContextLinePickingResult>, RuntimeError> {
        self.check_surface_route(runtime, surface)?;
        super::wasm::poll_context_line(self, runtime, handle, queue, execution, cx)
    }

    #[cfg(runmat_surface_host)]
    pub fn present_explicit_context_popup(
        &self,
        runtime: &RuntimeContext,
        request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<runmat_plot::plots::app_geometry::ProgrammaticPopupReceipt, RuntimeError> {
        self.check_live(runtime)?;
        super::wasm::present_explicit_context_popup(self, runtime, request)
    }

    #[cfg(all(runmat_surface_host, feature = "app-ui"))]
    pub(crate) fn present_grid_scroll(
        &self,
        runtime: &RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridScrollRequest,
    ) -> Result<bool, RuntimeError> {
        self.check_live(runtime)?;
        super::wasm::present_grid_scroll(self, runtime, request)
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn focus_app_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        point: [f32; 2],
    ) -> Result<Option<(runmat_plot::plots::app_geometry::AppEditorFocus, [f32; 4])>, RuntimeError>
    {
        self.check_surface_route(runtime, surface)?;
        super::wasm::focus_selected_app_editor(self, runtime, point)
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn check_app_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        focus: &runmat_plot::plots::app_geometry::AppEditorFocus,
    ) -> Result<(), RuntimeError> {
        self.check_surface_route(runtime, surface)?;
        super::wasm::check_selected_app_editor(self, runtime, focus)
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn prepare_app_editor_successor(
        &self,
        runtime: &RuntimeContext,
        original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        super::wasm::prepare_selected_editor_successor(self, runtime, original, successor)
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn check_surface_route(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
    ) -> Result<(), RuntimeError> {
        if surface != self.surface {
            return Err(super::web_error("the request targets another surface"));
        }
        self.check_live(runtime)
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn admit_inspector_frame(
        &self,
        runtime: &RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
    ) -> Result<(), RuntimeError> {
        super::wasm::admit_selected_inspector_frame(self, runtime, receiver, scene)
    }

    pub fn retire(&self) {
        self.retired.set(true);
        let watch = {
            let mut selected = self.selected.borrow_mut();
            selected.reservation.take();
            selected.watch.upgrade()
        };
        if let Some(watch) = watch {
            if watch.latch_loss() {
                watch.waker.wake();
            }
        }
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn watch_lifetime(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        complete: Box<dyn Fn() -> bool>,
    ) -> Result<Rc<WebSurfaceLifetimeWatch>, RuntimeError> {
        self.check_live(runtime).map_err(|source| {
            build_runtime_error("waitfor: the selected Browser canvas detached or changed binding")
                .with_builtin("waitfor")
                .with_identifier("RunMat:waitfor:BrowserSurfaceRetired")
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .with_source(source)
                .build()
        })?;
        let mut selected = self.selected.borrow_mut();
        if !selected
            .receiver
            .as_ref()
            .is_some_and(|current| current.shares_lease(receiver))
        {
            return Err(super::web_error("the canvas owns a different Figure"));
        }
        let binding = selected
            .binding
            .upgrade()
            .ok_or_else(|| super::web_error("binding retired"))?;
        let watch = binding.watch(receiver.clone(), complete)?;
        selected.watch = Rc::downgrade(&watch);
        Ok(watch)
    }

    #[cfg(runmat_surface_host)]
    pub fn retire_selected_figure(&self, receiver: &runmat_value::GraphicsReceiverRef) {
        if self.fresh_origin {
            super::wasm::retire_fresh_surface_figure(self, receiver);
        }
        self.retire();
    }

    #[cfg(runmat_surface_host)]
    pub(super) fn binding_matches(
        &self,
        lifetime: &Rc<()>,
        binding: &Rc<WebSurfaceBinding>,
    ) -> bool {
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

    #[cfg(runmat_surface_host)]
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

    #[cfg(runmat_surface_host)]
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

    #[cfg(runmat_surface_host)]
    pub fn check_fresh(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        self.check_context(runtime)?;
        super::wasm::check_reserved_fresh_surface(self, runtime)
    }

    #[cfg(runmat_surface_host)]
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
    #[cfg(runmat_surface_host)]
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
#[cfg(runmat_surface_host)]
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
        frame_owner: Rc::new(()),
        selected: RefCell::new(ExactBinding {
            binding,
            receiver: Some(receiver),
            reservation: None,
            watch: Weak::new(),
        }),
        fresh_origin: false,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    })
}

#[cfg(runmat_surface_host)]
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
        frame_owner: Rc::new(()),
        selected: RefCell::new(ExactBinding {
            binding,
            receiver: None,
            reservation: Some(reservation),
            watch: Weak::new(),
        }),
        fresh_origin: true,
        context: runtime.local_identity(),
        retired: std::cell::Cell::new(false),
    })
}

#[cfg(runmat_surface_host)]
struct SelectedPresentation {
    port: Rc<WebSurfacePresentationPort>,
    runtime: RuntimeContext,
    scene: Option<crate::context::RuntimeGraphicsScene>,
    fresh: bool,
    disposition: crate::context::GraphicsFlushDisposition,
}
#[cfg(runmat_surface_host)]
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
#[cfg(runmat_surface_host)]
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
#[path = "selected_surface_tests.rs"]
mod tests;
