//! Explicit same-worker service for exact selected Figure/surface issuances.
use super::web_surface_routes::SurfaceRoutes;
use super::*;
use crate::builtins::plotting::{state, web::WebSurfacePresentationPort};
use crate::{build_runtime_error, RuntimeError};
use futures::future::{select, Either};
use runmat_value::{GraphicsReceiverRef, GraphicsSceneLease};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    future::Future,
    num::NonZeroUsize,
    pin::Pin,
    rc::{Rc, Weak},
    sync::atomic::{AtomicU32, Ordering},
    task::{Context, Poll},
};

#[path = "web_graphics/editor.rs"]
mod editor;
pub use editor::{WebAppEditorCommit, WebAppEditorFocus, WebAppEditorInput};

fn error(message: &'static str) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:graphics:WebPresentation")
        .build()
}

fn wait_error(identifier: &'static str, message: &'static str) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin("waitfor")
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn foreground_wait_unavailable() -> RuntimeError {
    wait_error(
        "RunMat:waitfor:BrowserForegroundUnavailable",
        "waitfor: the original Browser foreground input driver is unavailable",
    )
}

/// waitfor.html: when the property already has the requested value, or the
/// object is already gone, waitfor returns at once. That outcome needs no
/// Browser input driver, so a run without foreground app input (or a
/// callback) still completes it. A wait that would have to suspend reports
/// the missing driver.
fn settled_without_input<'a, F>(
    prepare: impl FnOnce() -> Result<(F, Box<dyn Fn() -> bool>), RuntimeError>,
) -> Result<WebGraphicsWait<'a>, RuntimeError>
where
    F: Future<Output = Result<FigureWaitOutcome, RuntimeError>> + 'a,
{
    let (observer, complete) = prepare()?;
    if complete() {
        return Ok(Box::pin(observer));
    }
    // A plot child or uitable compares its admitted value after `get`
    // reads it, so its first poll can settle without host input.
    let mut observer = Box::pin(observer);
    Ok(Box::pin(std::future::poll_fn(move |cx| {
        match observer.as_mut().poll(cx) {
            Poll::Ready(result) => Poll::Ready(result),
            Poll::Pending => Poll::Ready(Err(foreground_wait_unavailable())),
        }
    })))
}

/// A newly mounted canvas issued by the selected embedding host. Its release
/// closes only that mount, including if the first Figure never publishes.
pub struct WebMountedAppSurface {
    surface: u32,
    publish: Option<Box<dyn FnOnce(u32, u32)>>,
    release: Option<Box<dyn FnOnce()>>,
}

impl WebMountedAppSurface {
    pub fn new(
        surface: u32,
        publish: impl FnOnce(u32) + 'static,
        release: impl FnOnce() + 'static,
    ) -> Self {
        Self::new_with_epoch(surface, move |figure, _epoch| publish(figure), release)
    }

    /// Publish the Figure and the exact epoch needed to retire this one route.
    pub fn new_with_epoch(
        surface: u32,
        publish: impl FnOnce(u32, u32) + 'static,
        release: impl FnOnce() + 'static,
    ) -> Self {
        Self {
            surface,
            publish: Some(Box::new(publish)),
            release: Some(Box::new(release)),
        }
    }
}

impl Drop for WebMountedAppSurface {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

pub type WebAppSurfaceOpener =
    Rc<dyn Fn() -> RuntimeServiceFuture<Result<WebMountedAppSurface, RuntimeError>>>;

/// The embedding host chooses a mount policy before its first Figure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WebAppSurfaceMode {
    Single,
    Multiple,
}

struct Selection {
    port: Rc<WebSurfacePresentationPort>,
    input_epoch: u32,
    mount: RefCell<Option<WebMountedAppSurface>>,
    editor: RefCell<Option<editor::EditorSession>>,
    first_scene: RefCell<Option<(GraphicsReceiverRef, GraphicsSceneLease)>>,
    dirty: Cell<u64>,
    painted: Cell<u64>,
}

impl Selection {
    fn new(
        port: WebSurfacePresentationPort,
        mount: Option<WebMountedAppSurface>,
    ) -> Result<Rc<Self>, RuntimeError> {
        // An event captured before a reattach must not address its successor,
        // even if the reported surface ID and Figure look unchanged.
        static NEXT_EPOCH: AtomicU32 = AtomicU32::new(1);
        let input_epoch = NEXT_EPOCH
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| error("web graphics attachment generations exhausted"))?;
        let bound = port.receiver().is_some();
        Ok(Rc::new(Self {
            port: Rc::new(port),
            input_epoch,
            mount: RefCell::new(mount),
            editor: RefCell::new(None),
            first_scene: RefCell::new(None),
            dirty: Cell::new(if bound { 1 } else { 0 }),
            painted: Cell::new(0),
        }))
    }

    fn surface(&self) -> u32 {
        self.port.surface_id()
    }

    fn owns_figure(&self, receiver: &GraphicsReceiverRef) -> bool {
        self.port
            .receiver()
            .is_some_and(|figure| figure.shares_lease(receiver))
    }

    fn owns_first_scene(&self, scene: &RuntimeGraphicsScene) -> bool {
        self.first_scene
            .borrow()
            .as_ref()
            .is_some_and(|(receiver, lease)| {
                receiver.shares_lease(scene.receiver()) && lease.shares_lease(scene.scene())
            })
    }

    fn mark_dirty(&self) -> Result<(), RuntimeError> {
        let generation = self
            .dirty
            .get()
            .checked_add(1)
            .ok_or_else(|| error("web frame generations exhausted"))?;
        self.dirty.set(generation);
        Ok(())
    }

    fn retire(&self) {
        drop(self.editor.borrow_mut().take());
        drop(self.first_scene.borrow_mut().take());
        if let Some(receiver) = self.port.receiver() {
            self.port.retire_selected_figure(&receiver);
        } else {
            self.port.retire();
        }
        let mount = self.mount.borrow_mut().take();
        drop(mount);
    }
}

/// A capture belongs to one admitted execution, not to the canvas's mount
/// request. Its weak entries cannot keep a callback flight or surface alive.
struct ForegroundInput {
    flight: GraphicsCallbackExecutionIngress,
    routes: BTreeMap<u32, Weak<Selection>>,
}

impl ForegroundInput {
    fn grant(&mut self, route: &Rc<Selection>) {
        self.routes.insert(route.surface(), Rc::downgrade(route));
    }

    fn owns(&self, route: &Rc<Selection>) -> bool {
        self.routes
            .get(&route.surface())
            .is_some_and(|original| Weak::ptr_eq(original, &Rc::downgrade(route)))
    }

    fn revoke(&mut self, route: &Rc<Selection>) {
        if self.owns(route) {
            self.routes.remove(&route.surface());
        }
    }
}

struct Inner {
    identity: RuntimeContextLocalId,
    routes: RefCell<SurfaceRoutes<Selection>>,
    foreground: RefCell<Option<ForegroundInput>>,
    opener: Option<WebAppSurfaceOpener>,
    app_surface_mode: WebAppSurfaceMode,
    staged_edit_fields: bool,
    callbacks: WeakRuntimeGraphicsCallbackQueue,
    maximum_snapshot_bytes: NonZeroUsize,
    busy: Cell<bool>,
    retired: Cell<bool>,
}
impl Inner {
    fn check(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if self.retired.get() || self.identity != runtime.local_identity() {
            return Err(error("web graphics attachment has retired"));
        }
        if runtime.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected web presentation",
            "the existing Web renderer requires unrestricted workspace",
        )
    }
    fn surface_selection(&self, surface: u32) -> Result<Rc<Selection>, RuntimeError> {
        self.routes
            .borrow()
            .live(surface)
            .cloned()
            .ok_or_else(|| error("no selected web surface for this route"))
    }

    fn figure_selection(&self, receiver: &GraphicsReceiverRef) -> Option<Rc<Selection>> {
        self.routes
            .borrow()
            .live_routes()
            .find(|route| route.owns_figure(receiver))
            .cloned()
    }

    fn live_figure(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
    ) -> Result<Rc<Selection>, RuntimeError> {
        let route = self
            .figure_selection(receiver)
            .ok_or_else(|| error("no selected web surface owns this Figure"))?;
        route.port.check_live(runtime)?;
        Ok(route)
    }

    fn fresh_selection(&self) -> Result<Rc<Selection>, RuntimeError> {
        let routes = self.routes.borrow();
        if self.opener.is_some() {
            routes.provisional().cloned()
        } else {
            // The explicit attachment mode installs only one exact port.
            routes.live_routes().next().cloned()
        }
        .ok_or_else(|| error("no selected reservation for a fresh Figure"))
    }

    fn owns_live(&self, expected: &Rc<Selection>) -> bool {
        self.routes
            .borrow()
            .live(expected.surface())
            .is_some_and(|route| Rc::ptr_eq(route, expected))
    }

    fn accepts_foreground(
        &self,
        route: &Rc<Selection>,
        flight: &GraphicsCallbackExecutionIngress,
    ) -> bool {
        self.foreground
            .borrow()
            .as_ref()
            .is_some_and(|selected| selected.flight.shares_flight(flight) && selected.owns(route))
    }

    fn remove_if(&self, expected: &Rc<Selection>) {
        // Release host-owned cleanup after dropping the RefCell borrow: a
        // mounted host can synchronously observe its abort signal.
        let removed = {
            let mut routes = self.routes.borrow_mut();
            routes
                .remove_live(expected.surface(), expected)
                .or_else(|| routes.remove_provisional(expected))
        };
        if let Some(removed) = removed {
            if let Some(foreground) = self.foreground.borrow_mut().as_mut() {
                foreground.revoke(&removed);
            }
            removed.retire();
        }
    }
    fn origin_runtime(&self) -> Result<RuntimeContext, RuntimeError> {
        let runtime = legacy::active()
            .ok_or_else(|| error("web graphics requires its selected invocation scope"))?;
        self.check(&runtime)?;
        Ok(runtime)
    }
}
pub struct WebGraphicsAttachment(Rc<Inner>);
impl WebGraphicsAttachment {
    fn is_selected(&self, runtime: &RuntimeContext) -> bool {
        runtime
            .service_ports()
            .graphics_presentation()
            .is_some_and(|presenter| {
                std::ptr::addr_eq(
                    presenter.as_ref(),
                    self as &dyn RuntimeGraphicsPresentationService,
                )
            })
    }

    fn select_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<(Rc<Selection>, RuntimeGraphicsCallbackQueue), RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        if epoch != selected.input_epoch {
            return Err(error("app input belongs to a retired web attachment"));
        }
        let queue = self
            .0
            .callbacks
            .upgrade()
            .filter(|queue| queue.belongs_to(runtime.local_identity()))
            .ok_or_else(|| error("selected app input callback queue retired"))?;
        if !self.is_selected(runtime)
            || execution.is_some_and(|execution| {
                !execution.matches_queue(&queue, runtime)
                    || !self.0.accepts_foreground(&selected, execution)
            })
        {
            return Err(error(
                "app input belongs to a different or retired execution",
            ));
        }
        selected.port.check_surface_route(runtime, surface)?;
        Ok((selected, queue))
    }

    fn request_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        event: WebGraphicsInputEvent,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<WebGraphicsInputRequest, RuntimeError> {
        let (selected, queue) = self.select_app_input(runtime, surface, epoch, execution)?;
        let editor_input = match &event {
            WebGraphicsInputEvent::EditorContext {
                focus_generation,
                press,
                release,
            } => Some((*focus_generation, Some((*press, *release)))),
            WebGraphicsInputEvent::EditorContextKey { focus_generation } => {
                Some((*focus_generation, None))
            }
            _ => None,
        };
        let editor_owner = match editor_input {
            Some((focus_generation, contacts)) => {
                let focused = selected.editor.borrow();
                let focus = focused
                    .as_ref()
                    .and_then(|editor| editor.context_focus(focus_generation, contacts, execution))
                    .ok_or_else(|| error("context input belongs to a retired editor focus"))?;
                selected.port.check_app_editor(runtime, surface, focus)?;
                if !state::app_menu::editor_context_available(runtime, focus) {
                    return Ok(WebGraphicsInputRequest::NoCallback);
                }
                Some(
                    focus
                        .open_receipt()
                        .ok_or_else(|| error("context editor focus retired"))?,
                )
            }
            None => None,
        };
        let (receipt, opening, picking) = selected.port.render_app_input(
            runtime,
            surface,
            event,
            &queue,
            execution,
            editor_owner.as_ref(),
        )?;
        if let Some(picking) = picking {
            return Ok(WebGraphicsInputRequest::ContextPicking(Box::new(picking)));
        }
        if let Some(opening) = opening {
            return Ok(WebGraphicsInputRequest::ContextOpening(opening));
        }
        let Some(gesture) = receipt.gesture else {
            return Ok(receipt
                .context_popup
                .map_or(WebGraphicsInputRequest::NoCallback, |popup| {
                    WebGraphicsInputRequest::ContextPresented(Box::new(popup))
                }));
        };
        Ok(state::app_control::request_presented_activation(
            gesture,
            &queue.host_admission_token(),
            execution,
        )?
        .map_or(
            WebGraphicsInputRequest::NoCallback,
            WebGraphicsInputRequest::Callback,
        ))
    }

    pub fn new(
        runtime: &RuntimeContext,
        port: WebSurfacePresentationPort,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        let bound = port.receiver().is_some();
        if bound {
            port.check_live(runtime)?;
        } else {
            port.check_fresh(runtime)?;
        }
        Self::install(
            runtime,
            Some(Selection::new(port, None)?),
            None,
            WebAppSurfaceMode::Single,
            false,
            callbacks,
            maximum_snapshot_bytes,
        )
    }

    pub fn new_lazy(
        runtime: &RuntimeContext,
        opener: WebAppSurfaceOpener,
        mode: WebAppSurfaceMode,
        staged_edit_fields: bool,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        Self::install(
            runtime,
            None,
            Some(opener),
            mode,
            staged_edit_fields,
            callbacks,
            maximum_snapshot_bytes,
        )
    }

    fn install(
        runtime: &RuntimeContext,
        selection: Option<Rc<Selection>>,
        opener: Option<WebAppSurfaceOpener>,
        app_surface_mode: WebAppSurfaceMode,
        staged_edit_fields: bool,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_snapshot_bytes: NonZeroUsize,
    ) -> Result<Self, RuntimeError> {
        if staged_edit_fields && (!cfg!(feature = "menu-qualification") || opener.is_none()) {
            return Err(error(
                "staged edit fields require the qualified Browser app host",
            ));
        }
        if !callbacks
            .upgrade()
            .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error(
                "web graphics requires its original live callback queue",
            ));
        }
        Ok(Self(Rc::new(Inner {
            identity: runtime.local_identity(),
            routes: RefCell::new(SurfaceRoutes::new(
                selection.map(|route| (route.surface(), route)),
            )),
            foreground: RefCell::new(None),
            opener,
            app_surface_mode,
            staged_edit_fields,
            callbacks,
            maximum_snapshot_bytes,
            busy: Cell::new(false),
            retired: Cell::new(false),
        })))
    }
    fn prepare_selected_wait<'a, F>(
        &'a self,
        runtime: &'a RuntimeContext,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        prepare: impl FnOnce() -> Result<(F, Box<dyn Fn() -> bool>), RuntimeError>,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError>
    where
        F: Future<Output = Result<FigureWaitOutcome, RuntimeError>> + 'a,
    {
        if runtime.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        self.0.check(runtime)?;
        let driver = if !self.is_selected(runtime) || runtime.execution_assignment().is_some() {
            None
        } else {
            self.0.callbacks.upgrade().and_then(|queue| {
                // A callback's mutation scope is selected only while that
                // callback runs on this queue.
                if runtime.graphics_callback_mutation().is_some() && !queue.has_active_callback() {
                    return None;
                }
                let flight = queue.selected_wait_host_input(runtime)?;
                Some((queue, flight))
            })
        };
        let Some((queue, flight)) = driver else {
            return settled_without_input(prepare);
        };
        if !state::figure_scene_is_current(figure, scene) {
            return Err(wait_error(
                "RunMat:waitfor:SelectedFigureRequired",
                "waitfor: expected the exact presented Figure",
            ));
        }
        let selected = self.0.live_figure(runtime, figure)?;
        if !self.0.accepts_foreground(&selected, &flight) {
            return settled_without_input(prepare);
        }
        let (observer, complete) = prepare()?;
        // The port checks the same immutable renderer binding/input epoch
        // used by active pointer ingress. The probe reads only the outcome
        // of the owning registry observer, never host or user code.
        let surface = selected.port.watch_lifetime(runtime, figure, complete)?;
        Ok(Box::pin(async move {
            // Inside a callback the wait blocks on that callback's stack and
            // runs the callbacks of later input (waitfor.html: the program
            // keeps processing callbacks while it waits).
            let wait = async {
                let mut observer = std::pin::pin!(observer);
                let observe = std::future::poll_fn(|cx| {
                    if runtime.is_cancelled() {
                        return Poll::Ready(Err(
                            crate::execution::ExecutionServiceError::Cancelled
                                .into_runtime_error_in_context(Some(runtime)),
                        ));
                    }
                    if !flight.matches_queue(&queue, runtime) {
                        return Poll::Ready(Err(foreground_wait_unavailable()));
                    }
                    if surface.poll_loss(cx).is_ready() {
                        return Poll::Ready(Err(wait_error(
                            "RunMat:waitfor:BrowserSurfaceRetired",
                            "waitfor: the selected Browser canvas detached or changed binding",
                        )));
                    }
                    observer.as_mut().poll(cx)
                });
                let retired = queue.wait_for_foreground_host_input_retirement(runtime, &flight);
                futures::pin_mut!(observe, retired);
                match select(observe, retired).await {
                    Either::Left((result, _)) => result,
                    Either::Right(((), _)) if runtime.is_cancelled() => {
                        Err(crate::execution::ExecutionServiceError::Cancelled
                            .into_runtime_error_in_context(Some(runtime)))
                    }
                    Either::Right(((), _)) => Err(foreground_wait_unavailable()),
                }
            };
            queue.drive_selected_graphics_wait(runtime, wait).await
        }))
    }
}

impl RuntimeGraphicsPresentationService for WebGraphicsAttachment {
    fn admits_staged_edit_fields(&self) -> bool {
        // Ordinary canvas installation never selects the typed DOM editor.
        // The embedding host must explicitly opt in on this exact attachment.
        self.0.staged_edit_fields
            && !self.0.retired.get()
            && self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| !queue.is_closed())
    }

    #[cfg(feature = "app-ui")]
    fn admits_app_controls(&self, runtime: &RuntimeContext) -> bool {
        !self.0.retired.get()
            && self.0.identity == runtime.local_identity()
            && self.0.callbacks.upgrade().is_some_and(|queue| {
                queue.belongs_to(runtime.local_identity())
                    && runtime
                        .service_ports()
                        .graphics_callback_queue()
                        .is_some_and(|selected| selected.points_to(&queue))
            })
            && (self.0.opener.is_some() || self.0.routes.borrow().live_routes().next().is_some())
    }

    #[cfg(feature = "app-ui")]
    fn supports_app_grid_scroll(&self, runtime: &RuntimeContext) -> bool {
        self.admits_app_controls(runtime)
    }

    #[cfg(feature = "app-ui")]
    fn prepare_grid_scroll<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridScrollRequest,
    ) -> Result<super::graphics_presentation::RuntimeGridScrollCompletion<'a>, RuntimeError> {
        self.0.check(runtime)?;
        let receiver = request.figure().clone();
        let selected = self
            .0
            .figure_selection(&receiver)
            .ok_or_else(|| error("no selected canvas owns the Grid Figure"))?;
        let generation = runtime.cancellation();
        let check = move |selected: &Rc<Selection>| {
            self.0.check(runtime)?;
            if runtime.execution_assignment().is_some()
                || generation.is_cancelled()
                || !generation.same_generation(&runtime.cancellation())
                || !self
                    .0
                    .figure_selection(&receiver)
                    .is_some_and(|current| Rc::ptr_eq(selected, &current))
                || !self.supports_app_grid_scroll(runtime)
            {
                return Err(error("Grid scroll belongs to another invocation or canvas"));
            }
            selected.port.check_live(runtime)
        };
        check(&selected)?;
        if !request.is_current() {
            return Err(error("Grid scroll selection has retired"));
        }
        Ok(Box::pin(async move {
            check(&selected)?;
            let presented = selected.port.present_grid_scroll(runtime, request)?;
            check(&selected)?;
            Ok(presented)
        }))
    }

    fn prepare_explicit_context_popup<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<RuntimeContextPopupCompletion<'a>, RuntimeError> {
        self.0.check(runtime)?;
        let receiver = request.figure().clone();
        let selected = self
            .0
            .figure_selection(&receiver)
            .ok_or_else(|| error("no selected canvas owns the ContextMenu Figure"))?;
        let generation = runtime.cancellation();
        let check = move |selected: &Rc<Selection>| {
            self.0.check(runtime)?;
            if runtime.execution_assignment().is_some()
                || generation.is_cancelled()
                || !generation.same_generation(&runtime.cancellation())
                || !self
                    .0
                    .figure_selection(&receiver)
                    .is_some_and(|current| Rc::ptr_eq(selected, &current))
                || !runtime
                    .service_ports()
                    .graphics_presentation()
                    .is_some_and(|service| {
                        std::ptr::addr_eq(
                            service.as_ref(),
                            self as &dyn RuntimeGraphicsPresentationService,
                        )
                    })
            {
                return Err(error(
                    "context popup belongs to another invocation or canvas",
                ));
            }
            selected.port.check_live(runtime)
        };
        check(&selected)?;
        if !request.is_current() {
            return Err(error("context popup selection has retired"));
        }
        Ok(Box::pin(async move {
            check(&selected)?;
            let receipt = selected
                .port
                .present_explicit_context_popup(runtime, request)?;
            check(&selected)?;
            Ok(receipt)
        }))
    }

    fn is_selected_for_presentation(&self) -> bool {
        self.0.opener.is_none() || self.0.routes.borrow().live_routes().next().is_some()
    }

    fn prepare_web_figure_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        receiver: GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        condition: FigureWaitCondition,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        let observed = receiver.clone();
        self.prepare_selected_wait(runtime, &receiver, scene, move || {
            let (observe, complete) =
                state::prepare_browser_figure_wait(runtime, observed.clone(), condition)?;
            let observe = async move {
                let outcome = observe.await?;
                if outcome == FigureWaitOutcome::Retired
                    && !state::figure_receiver_retired(&observed)
                {
                    return Err(wait_error(
                        "RunMat:waitfor:BrowserFigureWaitUnavailable",
                        "waitfor: the original Figure retirement could not be verified",
                    ));
                }
                Ok(outcome)
            };
            Ok((observe, complete))
        })
    }

    fn prepare_web_axes_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: AxesWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        let (figure, scene) = request.parent_scene();
        let (figure, scene) = (figure.clone(), scene.clone());
        self.prepare_selected_wait(runtime, &figure, &scene, || {
            request.prepare_browser(runtime)
        })
    }

    fn prepare_web_child_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: ChildWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        let (figure, scene) = request.parent_scene();
        let (figure, scene) = (figure.clone(), scene.clone());
        self.prepare_selected_wait(runtime, &figure, &scene, || {
            request.prepare_browser(runtime)
        })
    }

    fn prepare_web_app_control_wait<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        request: AppControlWaitRequest,
    ) -> Result<WebGraphicsWait<'a>, RuntimeError> {
        let (figure, scene) = request.parent_scene();
        let (figure, scene) = (figure.clone(), scene.clone());
        self.prepare_selected_wait(runtime, &figure, &scene, || {
            request.prepare_browser(runtime)
        })
    }

    fn flush(&self, _: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        // Zero-sized Box has no allocation. Bare legacy entry cannot admit a
        // current invocation; canonical Runtime consumers use preparation below.
        Box::pin(ContextRequired)
    }
    fn prepare_flush_in_context(
        &self,
        runtime: &RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        self.0.check(runtime)?; // includes finite refusal before any Box/Vec
        if request.rate != GraphicsFlushRate::Immediate {
            return Err(error(
                "selected web service has no admitted rate/busy timer policy",
            ));
        }
        if request.callbacks == GraphicsCallbackPolicy::Process
            && !self.0.callbacks.upgrade().is_some_and(|queue| {
                queue.belongs_to(runtime.local_identity())
                    && runtime
                        .service_ports()
                        .graphics_callback_queue()
                        .is_some_and(|selected| selected.points_to(&queue))
            })
        {
            return Err(error("web graphics callback owner has retired"));
        }
        let routes: Vec<_> = self.0.routes.borrow().live_routes().cloned().collect();
        let mut scenes = VecDeque::new();
        // Keep the original invocation's snapshot budget even when multiple
        // selected Figures are dirty. Do not retain one whole budget per tab.
        let mut remaining = self.0.maximum_snapshot_bytes.get();
        for selected in routes {
            let generation = selected.dirty.get();
            if generation == selected.painted.get() {
                continue;
            }
            let Some(receiver) = selected
                .port
                .receiver()
                .filter(state::graphics_receiver_valid)
            else {
                continue;
            };
            selected.port.check_live(runtime)?;
            let runmat_value::GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
                return Err(error("selected web port is not a Figure"));
            };
            let snapshot = state::capture_figure_persistence_snapshot(
                &[state::FigureHandle::from(figure)],
                1,
                remaining,
            )
            .map_err(|cause| {
                build_runtime_error("web scene snapshot admission failed")
                    .with_source(cause)
                    .build()
            })?;
            let snapshot = snapshot
                .entries
                .into_iter()
                .next()
                .ok_or_else(|| error("selected Figure has retired"))?;
            let scene = RuntimeGraphicsScene { receiver, snapshot };
            remaining = scene
                .retained_byte_upper_bound()
                .and_then(|bytes| remaining.checked_sub(bytes))
                .ok_or_else(|| error("web flush exceeds its retained Snapshot budget"))?;
            scenes.push_back(PendingFrame {
                selected,
                generation,
                scene,
            });
        }
        Ok(Box::pin(Flush {
            owner: self.0.clone(),
            scenes,
            frame: None,
            callbacks: None,
            runtime: runtime.clone(),
            request,
            phase: 0,
            disposition: GraphicsFlushDisposition::NotPublished,
            presentation: GraphicsPresentation::NoFigure,
            owns_busy: false,
        }))
    }
    fn admit_scene_update(
        &self,
        proposal: &RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        let runtime = self.0.origin_runtime()?;
        if proposal.retained_byte_upper_bound() > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "web property scene exceeds its selected retention bound",
            ));
        }
        self.0
            .live_figure(&runtime, proposal.receiver())?
            .port
            .admit_scene_update(&runtime, proposal)
    }
    fn admit_fresh_app_figure(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        self.0.check(runtime)?;
        if self.0.busy.get() || retained_bytes > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "fresh app Figure exceeds its selected surface or retention capacity",
            ));
        }
        self.0.fresh_selection()?.port.check_fresh(runtime)
    }

    fn prepare_fresh_app_figure(
        &self,
        runtime: &RuntimeContext,
        retained_bytes: usize,
    ) -> Result<Option<RuntimeFreshAppFigurePreparation>, RuntimeError> {
        let Some(opener) = self.0.opener.clone() else {
            self.admit_fresh_app_figure(runtime, retained_bytes)?;
            return Ok(None);
        };
        self.0.check(runtime)?;
        if self.0.busy.get() || retained_bytes > self.0.maximum_snapshot_bytes.get() {
            return Err(error(
                "fresh app Figure exceeds selected retention capacity",
            ));
        }
        let opening = {
            let mut routes = self.0.routes.borrow_mut();
            if self.0.app_surface_mode == WebAppSurfaceMode::Single
                && routes.live_routes().next().is_some()
            {
                return Err(error("the selected presenter owns one app Figure surface"));
            }
            routes
                .begin_opening()
                .ok_or_else(|| error("app Figure host has no available surface reservation"))?
        };
        let mounting_execution = self
            .0
            .callbacks
            .upgrade()
            .and_then(|queue| queue.selected_foreground_host_input(runtime));
        let runtime = runtime.clone();
        let owner = self.0.clone();
        let operation: RuntimeFreshAppFigurePreparation = Box::pin(async move {
            owner.check(&runtime)?;
            let mount = opener().await?;
            owner.check(&runtime)?;
            let port = crate::builtins::plotting::web::reserve_fresh_surface_presentation_port(
                &runtime,
                mount.surface,
            )?;
            let selected = Selection::new(port, Some(mount))?;
            let installed = owner.routes.borrow_mut().install_provisional(
                &opening,
                selected.surface(),
                selected.clone(),
            );
            if !installed {
                return Err(error(
                    "fresh app canvas request was replaced while mounting",
                ));
            }
            let reservation: Box<dyn RuntimeFreshAppFigureReservation> = Box::new(WebReservation {
                owner,
                selected,
                opening,
                mounting_execution,
                committed: false,
            });
            Ok(reservation)
        });
        Ok(Some(operation))
    }

    fn mounts_explicit_app_figures(&self) -> bool {
        // Multiple mode goes through admission even when it is currently
        // full. A refused mount must not publish an invisible substitute.
        self.0.opener.is_some()
            && !self.0.retired.get()
            && (self.0.app_surface_mode == WebAppSurfaceMode::Multiple
                || self.0.routes.borrow().live_routes().next().is_none())
    }

    fn present_fresh_app_figure(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        let runtime = self.0.origin_runtime()?;
        let retained = scene
            .retained_byte_upper_bound()
            .ok_or_else(|| error("fresh app Figure retention overflowed"))?;
        self.admit_fresh_app_figure(&runtime, retained)?;
        let route = self.0.fresh_selection()?;
        if self.0.opener.is_some() && !route.owns_first_scene(&scene) {
            return Err(error(
                "fresh app presentation does not own the reserved scene",
            ));
        }
        route.port.clone().present_first_scene(&runtime, scene)
    }
    fn admit_property_inspection(
        &self,
        proposal: &RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        // This port already requires the original live surface/Figure binding.
        self.admit_scene_update(proposal)
    }
    fn present_scene_update(
        &self,
        scene: RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        let runtime = self.0.origin_runtime()?;
        if scene
            .retained_byte_upper_bound()
            .is_none_or(|bytes| bytes > self.0.maximum_snapshot_bytes.get())
        {
            return Err(error("web scene exceeds its selected retention bound"));
        }
        self.0
            .live_figure(&runtime, scene.receiver())?
            .port
            .clone()
            .present_scene_update(&runtime, scene)
    }
    fn prepare_app_editor_successor(
        &self,
        runtime: &RuntimeContext,
        original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        successor: &runmat_value::GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        self.0.check(runtime).ok()?;
        self.0
            .live_figure(runtime, original.figure())
            .ok()?
            .port
            .prepare_app_editor_successor(runtime, original, successor)
    }

    fn presented_app_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<runmat_plot::plots::app_geometry::AppControlGeometry>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .live_figure(runtime, figure)?
            .port
            .presented_app_geometry(runtime, figure, scene, slot)
    }

    fn presented_grid_axes_geometry(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        index: usize,
    ) -> Result<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .live_figure(runtime, figure)?
            .port
            .presented_grid_axes_geometry(runtime, figure, scene, index)
    }

    #[cfg(feature = "app-ui")]
    fn presented_grid_components_in_view(
        &self,
        runtime: &RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridViewportRead<'_>,
    ) -> Result<Option<Vec<u8>>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .live_figure(runtime, request.figure)?
            .port
            .presented_grid_components_in_view(runtime, request)
    }

    fn presented_table_position(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        id: u32,
    ) -> Result<Option<[f64; 4]>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .live_figure(runtime, figure)?
            .port
            .presented_table_position(runtime, figure, scene, id)
    }

    #[cfg(any(test, feature = "app-ui"))]
    fn context_popup_readback(
        &self,
        runtime: &RuntimeContext,
        figure: &runmat_value::GraphicsReceiverRef,
        scene: &runmat_value::GraphicsSceneLease,
        menu: &runmat_value::GraphicsReceiverRef,
    ) -> Result<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>, RuntimeError> {
        self.0.check(runtime)?;
        self.0
            .live_figure(runtime, figure)?
            .port
            .context_popup_readback(runtime, figure, scene, menu)
    }
    fn web_app_input_epoch(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
    ) -> Result<u32, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        selected.port.check_surface_route(runtime, surface)?;
        Ok(selected.input_epoch)
    }

    fn retire_web_app_surface(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        attachment_epoch: u32,
    ) -> Result<(), RuntimeError> {
        self.0.check(runtime)?;
        let route = self.0.surface_selection(surface)?;
        if route.input_epoch != attachment_epoch {
            return Err(error("detach belongs to a retired web attachment"));
        }
        // The renderer may already be gone. Identity comes from this exact
        // session route and epoch; cleanup cannot acquire a successor port.
        if self.0.opener.is_none() {
            self.0.retired.set(true);
        }
        self.0.remove_if(&route);
        Ok(())
    }

    fn read_web_figure_inspector(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        attachment_epoch: u32,
    ) -> Result<FigureInspectorSnapshot, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        if attachment_epoch != selected.input_epoch {
            return Err(error("inspection belongs to a retired web attachment"));
        }
        selected.port.check_surface_route(runtime, surface)?;
        let receiver = selected
            .port
            .receiver()
            .ok_or_else(|| error("inspection requires the committed Figure"))?;
        runtime.read_attached_figure_inspector(&receiver, |scene| {
            selected
                .port
                .admit_inspector_frame(runtime, &receiver, scene)
        })
    }

    fn request_web_app_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        event: WebGraphicsInputEvent,
    ) -> Result<WebGraphicsInputRequest, RuntimeError> {
        self.request_app_input(runtime, surface, epoch, event, None)
    }

    fn poll_web_context_opening(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        handle: &runmat_plot::plots::app_geometry::ContextPopupOpeningHandle,
        execution: Option<&GraphicsCallbackExecutionIngress>,
        accepted: bool,
        cx: &mut Context<'_>,
    ) -> Result<
        Poll<Option<runmat_plot::plots::app_geometry::ContextPopupPresentation>>,
        RuntimeError,
    > {
        let (selected, _) = self.select_app_input(runtime, surface, epoch, execution)?;
        selected
            .port
            .poll_context_opening(runtime, surface, handle, accepted, cx)
    }

    fn poll_web_context_line(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        handle: &runmat_plot::plots::app_geometry::ContextLinePickingHandle,
        execution: Option<&GraphicsCallbackExecutionIngress>,
        cx: &mut Context<'_>,
    ) -> Result<Poll<WebContextLinePickingResult>, RuntimeError> {
        let (selected, queue) = self.select_app_input(runtime, surface, epoch, execution)?;
        selected
            .port
            .poll_context_line(runtime, surface, handle, &queue, execution, cx)
    }

    fn supports_web_app_execution_input(&self) -> bool {
        !self.0.retired.get()
    }

    fn select_web_app_execution_input(
        &self,
        runtime: &RuntimeContext,
        execution: &GraphicsCallbackExecutionIngress,
    ) -> Result<(), RuntimeError> {
        self.0.check(runtime)?;
        let flight = self
            .0
            .callbacks
            .upgrade()
            .and_then(|queue| queue.selected_foreground_host_input(runtime))
            .filter(|issued| issued.shares_flight(execution))
            .ok_or_else(|| error("the Browser foreground input flight was not admitted"))?;
        let routes: Vec<_> = self.0.routes.borrow().live_routes().cloned().collect();
        let mut selected = ForegroundInput {
            flight,
            routes: BTreeMap::new(),
        };
        for route in routes {
            // Capture only live owned renderer bindings. The legacy explicit
            // reservation already owns its exact (as yet unbound) port.
            let valid = match route.port.receiver() {
                Some(receiver) => {
                    state::graphics_receiver_valid(&receiver)
                        && route.port.check_live(runtime).is_ok()
                }
                None => self.0.opener.is_none() && route.port.check_fresh(runtime).is_ok(),
            };
            if valid && self.0.owns_live(&route) {
                selected.grant(&route);
            }
        }
        let mut foreground = self.0.foreground.borrow_mut();
        if foreground.is_some() {
            return Err(error(
                "another Browser foreground input flight is already selected",
            ));
        }
        *foreground = Some(selected);
        Ok(())
    }

    fn web_app_execution_input_epoch(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        execution: &GraphicsCallbackExecutionIngress,
    ) -> Result<u32, RuntimeError> {
        self.0.check(runtime)?;
        let selected = self.0.surface_selection(surface)?;
        if !self
            .0
            .callbacks
            .upgrade()
            .is_some_and(|queue| execution.matches_queue(&queue, runtime))
            || !self.is_selected(runtime)
            || !self.0.accepts_foreground(&selected, execution)
        {
            return Err(error(
                "surface is not selected by the current Browser execution",
            ));
        }
        selected.port.check_surface_route(runtime, surface)?;
        Ok(selected.input_epoch)
    }

    fn request_web_app_execution_input(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        event: WebGraphicsInputEvent,
        execution: &GraphicsCallbackExecutionIngress,
    ) -> Result<WebGraphicsInputRequest, RuntimeError> {
        self.request_app_input(runtime, surface, epoch, event, Some(execution))
    }
    fn begin_web_app_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        point: [f32; 2],
    ) -> Result<Option<WebAppEditorFocus>, RuntimeError> {
        self.begin_editor(runtime, surface, epoch, point, None)
    }
    fn request_web_app_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: WebAppEditorInput,
    ) -> Result<Option<GraphicsCallbackHostTicket>, RuntimeError> {
        self.editor_event(runtime, surface, epoch, generation, event, None)
    }
    fn begin_web_app_execution_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        point: [f32; 2],
        execution: &GraphicsCallbackExecutionIngress,
    ) -> Result<Option<WebAppEditorFocus>, RuntimeError> {
        self.begin_editor(runtime, surface, epoch, point, Some(execution))
    }
    fn request_web_app_execution_editor(
        &self,
        runtime: &RuntimeContext,
        surface: u32,
        epoch: u32,
        generation: u32,
        event: WebAppEditorInput,
        execution: &GraphicsCallbackExecutionIngress,
    ) -> Result<Option<GraphicsCallbackHostTicket>, RuntimeError> {
        self.editor_event(runtime, surface, epoch, generation, event, Some(execution))
    }
    fn retire_web_app_execution_input(&self, execution: &GraphicsCallbackExecutionIngress) {
        let retired = self
            .0
            .foreground
            .borrow_mut()
            .take_if(|current| current.flight.shares_flight(execution));
        if retired.is_some() {
            self.retire_execution_editor(execution);
        }
    }
    fn stage_scene(
        &self,
        receiver: runmat_value::GraphicsReceiverRef,
    ) -> Result<GraphicsSceneStaging, RuntimeError> {
        let runtime = self.0.origin_runtime()?;
        let Some(route) = self.0.figure_selection(&receiver) else {
            return Ok(GraphicsSceneStaging::Unowned);
        };
        route.port.check_live(&runtime)?;
        route.mark_dirty()?;
        Ok(GraphicsSceneStaging::DeferredToFlush)
    }
    fn retire(&self) {
        self.0.retired.set(true);
        self.0.foreground.borrow_mut().take();
        let routes: Vec<_> = self.0.routes.borrow_mut().drain().collect();
        for route in routes {
            route.retire();
        }
    }
    fn retire_scene(&self, receiver: &runmat_value::GraphicsReceiverRef) {
        let selected = self.0.figure_selection(receiver).or_else(|| {
            self.0
                .routes
                .borrow()
                .provisional()
                .filter(|route| {
                    route
                        .first_scene
                        .borrow()
                        .as_ref()
                        .is_some_and(|(first, _)| first.shares_lease(receiver))
                })
                .cloned()
        });
        if let Some(selected) = selected {
            if self.0.opener.is_none() {
                self.0.retired.set(true);
            }
            self.0.remove_if(&selected);
        }
    }
}

struct WebReservation {
    owner: Rc<Inner>,
    selected: Rc<Selection>,
    opening: Rc<()>,
    mounting_execution: Option<GraphicsCallbackExecutionIngress>,
    committed: bool,
}

impl RuntimeFreshAppFigureReservation for WebReservation {
    fn select_first_scene(
        &self,
        runtime: &RuntimeContext,
        scene: &RuntimeGraphicsScene,
    ) -> Result<(), RuntimeError> {
        self.owner.check(runtime)?;
        if !self
            .owner
            .routes
            .borrow()
            .owns_provisional(&self.opening, &self.selected)
        {
            return Err(error("the reserved web surface has retired"));
        }
        self.selected.port.check_fresh(runtime)?;
        let mut first = self.selected.first_scene.borrow_mut();
        if first.is_some() {
            return Err(error(
                "the reserved web surface already owns its first scene",
            ));
        }
        *first = Some((scene.receiver().clone(), scene.scene().clone()));
        Ok(())
    }

    fn check_presented(
        &self,
        runtime: &RuntimeContext,
        receiver: &runmat_value::GraphicsReceiverRef,
    ) -> Result<(), RuntimeError> {
        self.owner.check(runtime)?;
        if !self
            .owner
            .routes
            .borrow()
            .owns_provisional(&self.opening, &self.selected)
            || !self.selected.owns_figure(receiver)
            || !self
                .selected
                .first_scene
                .borrow()
                .as_ref()
                .is_some_and(|(first, _)| first.shares_lease(receiver))
        {
            return Err(error(
                "fresh app frame does not belong to the mounted surface",
            ));
        }
        self.selected.port.check_live(runtime)
    }

    fn commit(mut self: Box<Self>) {
        let Some(runmat_value::GraphicsReceiverKind::Figure { figure }) = self
            .selected
            .port
            .receiver()
            .map(|receiver| receiver.kind())
        else {
            return;
        };
        if !self
            .owner
            .routes
            .borrow_mut()
            .publish(&self.opening, &self.selected)
        {
            return;
        }
        self.committed = true;
        self.selected.first_scene.borrow_mut().take();
        if let Some(execution) = &self.mounting_execution {
            if let Some(foreground) = self
                .owner
                .foreground
                .borrow_mut()
                .as_mut()
                .filter(|current| current.flight.shares_flight(execution))
            {
                foreground.grant(&self.selected);
            }
        }
        // The callback may enter embedding code. Do not keep a borrow while
        // reporting the already committed handle for this one mount.
        let publish = self
            .selected
            .mount
            .borrow_mut()
            .as_mut()
            .and_then(|mount| mount.publish.take());
        if let Some(publish) = publish {
            publish(figure, self.selected.input_epoch);
        }
    }
}

impl Drop for WebReservation {
    fn drop(&mut self) {
        if !self.committed {
            let retired = self
                .owner
                .routes
                .borrow_mut()
                .abandon_opening(&self.opening);
            if let Some(retired) = retired {
                retired.retire();
            }
        }
    }
}
impl Drop for WebGraphicsAttachment {
    fn drop(&mut self) {
        self.retire();
    }
}

struct ContextRequired;
impl Future for ContextRequired {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;
    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(Err(error(
            "selected web flush requires context-aware preparation",
        )))
    }
}
impl RuntimeGraphicsFlushOperation for ContextRequired {
    fn disposition(&self) -> GraphicsFlushDisposition {
        GraphicsFlushDisposition::NotPublished
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        GraphicsFlushDisposition::NotPublished
    }
}
struct PendingFrame {
    selected: Rc<Selection>,
    generation: u64,
    scene: RuntimeGraphicsScene,
}

struct InFlightFrame {
    selected: Rc<Selection>,
    generation: u64,
    operation: Pin<Box<dyn RuntimeGraphicsFlushOperation>>,
}

struct Flush {
    owner: Rc<Inner>,
    scenes: VecDeque<PendingFrame>,
    frame: Option<InFlightFrame>,
    callbacks: Option<RuntimeServiceFuture<Result<(), RuntimeError>>>,
    runtime: RuntimeContext,
    request: GraphicsFlushRequest,
    phase: u8,
    disposition: GraphicsFlushDisposition,
    presentation: GraphicsPresentation,
    owns_busy: bool,
}
impl Flush {
    fn fail(&mut self, error: RuntimeError) -> Poll<Result<GraphicsFlushReceipt, RuntimeError>> {
        self.scenes.clear();
        self.frame.take();
        self.callbacks.take();
        self.phase = 3;
        self.release_busy();
        Poll::Ready(Err(error))
    }
    fn release_busy(&mut self) {
        if self.owns_busy {
            self.owner.busy.set(false);
            self.owns_busy = false;
        }
    }
    fn observe(&mut self, next: GraphicsFlushDisposition) {
        self.disposition = match (self.disposition, next) {
            (GraphicsFlushDisposition::Published, _) | (_, GraphicsFlushDisposition::Published) => {
                GraphicsFlushDisposition::Published
            }
            (GraphicsFlushDisposition::Indeterminate, _)
            | (_, GraphicsFlushDisposition::Indeterminate) => {
                GraphicsFlushDisposition::Indeterminate
            }
            _ => GraphicsFlushDisposition::NotPublished,
        };
    }
}
impl Future for Flush {
    type Output = Result<GraphicsFlushReceipt, RuntimeError>;
    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Err(error) = this.owner.check(&this.runtime) {
            return this.fail(error);
        }
        if this.phase == 0 {
            if this.owner.busy.replace(true) {
                return this.fail(error("web graphics renderer is busy"));
            }
            this.owns_busy = true;
            this.phase = 1;
        }
        if this.phase == 1 {
            loop {
                if this.frame.is_none() {
                    let Some(PendingFrame {
                        selected,
                        generation,
                        scene,
                    }) = this.scenes.pop_front()
                    else {
                        break;
                    };
                    if !this.owner.owns_live(&selected) || selected.painted.get() >= generation {
                        continue;
                    }
                    let operation = match selected
                        .port
                        .clone()
                        .present_scene_update(&this.runtime, scene)
                    {
                        Ok(operation) => operation,
                        Err(error) => return this.fail(error),
                    };
                    this.frame = Some(InFlightFrame {
                        selected,
                        generation,
                        operation,
                    });
                }
                let mut frame = this.frame.take().expect("admitted web frame");
                if !this.owner.owns_live(&frame.selected) {
                    this.observe(frame.operation.as_mut().abandon());
                    continue;
                }
                let result = frame.operation.as_mut().poll(context);
                let disposition = frame.operation.disposition();
                this.observe(disposition);
                match result {
                    Poll::Pending => {
                        this.frame = Some(frame);
                        return Poll::Pending;
                    }
                    Poll::Ready(Err(error)) => {
                        return this.fail(error);
                    }
                    Poll::Ready(Ok(receipt)) => {
                        if receipt.presentation == GraphicsPresentation::Presented
                            || this.presentation == GraphicsPresentation::NoFigure
                        {
                            this.presentation = receipt.presentation;
                        }
                        frame.selected.painted.set(frame.generation);
                    }
                }
            }
            this.release_busy();
            if this.request.callbacks == GraphicsCallbackPolicy::Process {
                let Some(queue) = this.owner.callbacks.upgrade() else {
                    return this.fail(error("web callback queue retired"));
                };
                let runtime = this.runtime.clone();
                this.callbacks = Some(Box::pin(async move {
                    queue
                        .process_selected_drawnow(&runtime)
                        .await
                        .map_err(super::GraphicsCallbackDriveError::into_runtime_error)
                }));
            }
            this.phase = 2;
        }
        if this.phase == 2 {
            if let Some(callbacks) = &mut this.callbacks {
                this.disposition = match this.disposition {
                    GraphicsFlushDisposition::Published => GraphicsFlushDisposition::Published,
                    _ => GraphicsFlushDisposition::Indeterminate,
                };
                match callbacks.as_mut().poll(context) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(Err(error)) => return this.fail(error),
                    Poll::Ready(Ok(())) => this.disposition = GraphicsFlushDisposition::Published,
                }
                this.callbacks.take();
            }
            this.phase = 3;
            return Poll::Ready(Ok(GraphicsFlushReceipt {
                presentation: this.presentation,
                callbacks: if this.request.callbacks == GraphicsCallbackPolicy::Process {
                    GraphicsCallbackReceipt::Processed
                } else {
                    GraphicsCallbackReceipt::Deferred
                },
            }));
        }
        Poll::Ready(Err(error("web flush has already completed")))
    }
}
impl RuntimeGraphicsFlushOperation for Flush {
    fn disposition(&self) -> GraphicsFlushDisposition {
        self.disposition
    }
    fn abandon(self: Pin<&mut Self>) -> GraphicsFlushDisposition {
        let this = self.get_mut();
        if let Some(frame) = &mut this.frame {
            let disposition = frame.operation.as_mut().abandon();
            this.observe(disposition);
        }
        this.scenes.clear();
        this.frame.take();
        this.callbacks.take();
        this.phase = 3;
        this.release_busy();
        this.disposition
    }
}
impl Drop for Flush {
    fn drop(&mut self) {
        self.release_busy();
    }
}
