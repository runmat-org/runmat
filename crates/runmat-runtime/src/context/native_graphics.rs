//! Session-lane bridge to the OS-main-thread plot host. The existing plot
//! domain is explicitly SharedGlobalRegistry, not a session-private registry.

use super::{
    GraphicsFlushRequest, GraphicsSceneStaging, RuntimeGraphicsFlushOperation,
    RuntimeGraphicsPresentationService, WeakRuntimeGraphicsCallbackQueue,
};
use crate::builtins::plotting::state::{
    self, FigureSnapshotEntry, FigureWaitCondition, FigureWaitOutcome,
};
use crate::{build_runtime_error, RuntimeError};
use runmat_execution::{CancellationReason, CancellationSource, CancellationToken};
use runmat_plot::gui::frame_command::{FramePort, NativeWindowGeometry};
use runmat_plot::gui::host_loop::{WindowOpenPort, WindowOpenReceipt};
use runmat_plot::plots::app_geometry::AppControlGeometry;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::future::{poll_fn, Future};
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::task::Poll;
use std::time::Instant;

mod operation;
#[cfg(feature = "app-ui")]
mod user_close;
pub(super) mod window_placement;

pub(super) struct Scene {
    receiver: GraphicsReceiverRef,
    snapshot: FigureSnapshotEntry,
}

pub(super) struct OwnedWindow {
    receiver: GraphicsReceiverRef,
    receipt: WindowOpenReceipt,
    // A hint to avoid resubmitting a frame. The OS owner still verifies the
    // window, presented scene, and live Runtime lease before placement.
    last_presented_scene: Option<GraphicsSceneLease>,
    #[cfg(feature = "app-ui")]
    close_binding: Option<user_close::CloseBinding>,
}

pub(super) struct Inner {
    opener: WindowOpenPort,
    callbacks: WeakRuntimeGraphicsCallbackQueue,
    pending: RefCell<BTreeMap<u32, GraphicsReceiverRef>>,
    windows: RefCell<BTreeMap<u32, OwnedWindow>>,
    maximum_figures: NonZeroUsize,
    maximum_snapshot_bytes: NonZeroUsize,
    window_config: runmat_plot::gui::WindowConfig,
    busy: Cell<bool>,
    retirement: CancellationSource,
    last_presented: Cell<Option<Instant>>,
}

/// Explicit local host attachment. This cannot be serialized into a worker
/// request; the owning session must install it and retire it on shutdown.
pub struct NativeGraphicsAttachment(Rc<Inner>);

impl NativeGraphicsAttachment {
    fn read_presented_window<T>(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        read: impl FnOnce(&FramePort) -> Option<T>,
    ) -> Result<Option<T>, RuntimeError> {
        if runtime.is_cancelled()
            || self.0.is_closed()
            || self.0.opener.is_closed()
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
            || !state::figure_scene_is_current(receiver, scene)
        {
            return Ok(None);
        }
        let windows = self
            .0
            .windows
            .try_borrow()
            .map_err(|_| error("native window owner is busy"))?;
        Ok(windows
            .get(&scene.figure())
            .filter(|window| window.receiver.shares_lease(receiver))
            .and_then(|window| read(window.receipt.frame_port())))
    }
    pub fn new(
        opener: WindowOpenPort,
        callbacks: WeakRuntimeGraphicsCallbackQueue,
        maximum_figures: NonZeroUsize,
        maximum_snapshot_bytes: NonZeroUsize,
        window_config: runmat_plot::gui::WindowConfig,
    ) -> Result<Self, RuntimeError> {
        if opener.is_closed() {
            return Err(source_error(
                "native window host has retired",
                runmat_plot::gui::host_loop::WindowOpenError::Closed,
            ));
        }
        Ok(Self(Rc::new(Inner {
            opener,
            callbacks,
            pending: RefCell::new(BTreeMap::new()),
            windows: RefCell::new(BTreeMap::new()),
            maximum_figures,
            maximum_snapshot_bytes,
            window_config,
            busy: Cell::new(false),
            retirement: CancellationSource::new(),
            last_presented: Cell::new(None),
        })))
    }

    /// Observe the live OS window for this attachment's exact presented
    /// Figure. This read does not infer the monitor's usable work area or
    /// acquire permission to reposition a window.
    pub async fn selected_window_geometry(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Result<NativeWindowGeometry, RuntimeError> {
        let generation = runtime.cancellation();
        let select = || self.selected_window_port(runtime, receiver, scene, &generation);
        let port = select()?;
        let check = || {
            if port.shares_live_window(&select()?) {
                Ok(())
            } else {
                Err(error("the selected window was replaced"))
            }
        };
        let mut ticket = std::pin::pin!(port.query_window_geometry(receiver, scene));
        let observed = runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(poll_fn(|cx| {
                if let Err(error) = check() {
                    return Poll::Ready(Err(error));
                }
                ticket.as_mut().poll(cx).map(|result| {
                    result
                        .map_err(|cause| source_error("native window geometry read failed", cause))
                })
            })))
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))??;
        check()?;
        Ok(observed)
    }

    /// Wait on this attachment's exact, already selected native Figure. The
    /// session's existing callback lane continues to drive input.
    /// This prerequisite does not register the language builtin.
    #[doc(hidden)]
    pub async fn wait_for_selected_figure(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        condition: FigureWaitCondition,
    ) -> Result<FigureWaitOutcome, RuntimeError> {
        let selected = receiver.clone();
        self.drive_selected_wait(
            runtime,
            receiver,
            scene,
            runtime.cancellation(),
            move |invocation| async move {
                state::wait_for_captured_figure(&invocation, selected, condition).await
            },
        )
        .await
    }

    async fn wait_for_selected_app_control(
        &self,
        runtime: &super::RuntimeContext,
        request: super::NativeAppControlWaitRequest,
    ) -> Result<FigureWaitOutcome, RuntimeError> {
        request.check(runtime)?;
        let (receiver, scene) = request.parent_scene();
        let receiver = receiver.clone();
        let scene = scene.clone();
        let generation = request.generation().clone();
        self.drive_selected_wait(
            runtime,
            &receiver,
            &scene,
            generation,
            move |invocation| async move { request.observe(&invocation).await },
        )
        .await
    }

    async fn wait_inside_selected_callback(
        &self,
        runtime: &super::RuntimeContext,
        request: super::OrdinaryHandleWaitRequest,
    ) -> Result<(), RuntimeError> {
        let selection = runtime
            .graphics_callback_mutation()
            .and_then(|scope| scope.live_selection());
        #[cfg(feature = "app-ui")]
        let selection = selection.or_else(|| {
            runtime
                .foreground_graphics_lifecycle()?
                .upgrade()?
                .live_native_selection(runtime)
        });
        let (receiver, scene) = selection
            .ok_or_else(|| error("the ordinary handle's native callback selection retired"))?;
        let generation = request.generation().clone();
        self.drive_selected_wait(
            runtime,
            &receiver,
            &scene,
            generation,
            move |invocation| async move { request.wait(&invocation).await },
        )
        .await
    }

    /// These observations borrow the same physical parent selection and the
    /// same invocation-scoped callback lane. The wait body itself cannot
    /// start a presentation or admit a second dispatcher.
    async fn drive_selected_wait<F, T>(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: CancellationToken,
        observe: impl FnOnce(super::RuntimeContext) -> F,
    ) -> Result<T, RuntimeError>
    where
        F: Future<Output = Result<T, RuntimeError>>,
    {
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "waitfor",
            "waiting for a native graphics object requires an unbounded workspace",
        )?;
        // The same admission used by native geometry proves this attachment,
        // its callback queue and the original Figure's window and scene.
        let window = self.selected_window_port(runtime, receiver, scene, &generation)?;
        if !window.is_live() {
            return Err(error("the selected native Figure window has closed"));
        }
        let queue = self
            .0
            .callbacks
            .upgrade()
            .ok_or_else(|| error("graphics callback owner has retired"))?;
        // Nested callback invocations can temporarily install another token in
        // the session. Only the original invocation owns this cancellation.
        let invocation = runtime.clone().with_cancellation_token(generation);
        let mut wait = std::pin::pin!(observe(invocation.clone()));
        let mut retirement = std::pin::pin!(self.0.retirement.token().cancelled());
        invocation
            .scope(queue.drive_selected_graphics_wait(
                &invocation,
                poll_fn(|cx| {
                    if retirement.as_mut().poll(cx).is_ready()
                        || self.0.opener.is_closed()
                        || !self.is_selected_by(runtime)
                        || queue.is_closed()
                    {
                        return Poll::Ready(Err(error(
                            "the selected native graphics attachment retired",
                        )));
                    }
                    // Property edits advance the scene; hiding a Figure can close
                    // its OS window without retiring the original object lease.
                    wait.as_mut().poll(cx)
                }),
            ))
            .await
    }

    fn selected_window_port(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: &CancellationToken,
    ) -> Result<FramePort, RuntimeError> {
        self.selected_window_port_for(runtime, receiver, scene, generation, "movegui")
    }

    fn selected_window_port_for(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: &CancellationToken,
        operation: &'static str,
    ) -> Result<FramePort, RuntimeError> {
        self.check_window_scope(runtime, receiver, scene, generation, operation)?;
        let windows = self
            .0
            .windows
            .try_borrow()
            .map_err(|_| error("native window owner is busy"))?;
        windows
            .get(&scene.figure())
            .filter(|window| window.receiver.shares_lease(receiver))
            .map(|window| window.receipt.frame_port().clone())
            .ok_or_else(|| error("the selected Figure has no owned native window"))
    }

    fn check_selected_window_scope(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: &CancellationToken,
    ) -> Result<(), RuntimeError> {
        self.check_window_scope(runtime, receiver, scene, generation, "movegui")
    }

    fn check_window_scope(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: &CancellationToken,
        operation: &'static str,
    ) -> Result<(), RuntimeError> {
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            operation,
            "the selected native window requires an unbounded workspace",
        )?;
        if runtime.execution_assignment().is_some()
            || !generation.same_generation(&runtime.cancellation())
            || generation.is_cancelled()
            || self.0.is_closed()
            || self.0.opener.is_closed()
            || !self.is_selected_by(runtime)
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
            || !state::figure_scene_is_current(receiver, scene)
        {
            return Err(error("native window selection is no longer current"));
        }
        Ok(())
    }

    fn is_selected_by(&self, runtime: &super::RuntimeContext) -> bool {
        runtime
            .service_ports()
            .graphics_presentation()
            .is_some_and(|selected| {
                std::ptr::addr_eq(
                    selected.as_ref(),
                    self as &dyn RuntimeGraphicsPresentationService,
                )
            })
    }
}

pub(super) fn error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:graphics:NativePresentation")
        .build()
}

pub(super) fn source_error(
    message: &str,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:graphics:NativePresentation")
        .with_source(source)
        .build()
}

#[derive(Debug, thiserror::Error)]
#[error("native scene identity capacity exhausted (maximum {maximum})")]
struct SceneCapacity {
    maximum: usize,
}

impl Inner {
    fn is_closed(&self) -> bool {
        self.retirement.token().is_cancelled()
    }

    fn ensure_available(&self) -> Result<(), RuntimeError> {
        if self.opener.is_closed() {
            return Err(error("native window host has retired"));
        }
        if self.is_closed() {
            return Err(error("native graphics attachment has retired"));
        }
        Ok(())
    }

    fn owns_selected_callback_queue(&self, runtime: &super::RuntimeContext) -> bool {
        self.callbacks.upgrade().is_some_and(|queue| {
            queue.belongs_to(runtime.local_identity())
                && runtime
                    .service_ports()
                    .graphics_callback_queue()
                    .is_some_and(|selected| selected.points_to(&queue))
        })
    }

    fn admit_receiver(&self, receiver: &GraphicsReceiverRef) -> Result<u32, RuntimeError> {
        self.ensure_available()?;
        let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
            return Err(error(
                "native presentation requires an exact Figure receiver",
            ));
        };
        if !state::graphics_receiver_valid(receiver) {
            return Err(error("native scene receiver has retired"));
        }
        self.admit_capacity(Some((figure, receiver)))?;
        Ok(figure)
    }

    fn admit_capacity(
        &self,
        selected: Option<(u32, &GraphicsReceiverRef)>,
    ) -> Result<(), RuntimeError> {
        let pending = self.pending.borrow();
        let windows = self.windows.borrow();
        let already = selected.is_some_and(|(figure, receiver)| {
            pending
                .get(&figure)
                .is_some_and(|owned| owned.shares_lease(receiver))
                || windows
                    .get(&figure)
                    .is_some_and(|owned| owned.receiver.shares_lease(receiver))
        });
        let windows_count = windows
            .values()
            .filter(|owned| state::graphics_receiver_valid(&owned.receiver))
            .count();
        let pending_only = pending
            .iter()
            .filter(|(id, owned)| {
                state::graphics_receiver_valid(owned)
                    && !windows
                        .get(id)
                        .is_some_and(|window| window.receiver.shares_lease(owned))
            })
            .count();
        if !already
            && windows_count
                .checked_add(pending_only)
                .is_none_or(|count| count >= self.maximum_figures.get())
        {
            return Err(source_error(
                "native scene retention capacity exhausted",
                SceneCapacity {
                    maximum: self.maximum_figures.get(),
                },
            ));
        }
        Ok(())
    }

    fn admit_snapshot_bytes(&self, bytes: usize) -> Result<(), RuntimeError> {
        let maximum = self.maximum_snapshot_bytes.get();
        if bytes > maximum {
            return Err(source_error(
                "native scene retention budget exhausted",
                state::FigurePersistenceSnapshotError::BudgetExceeded {
                    retained_bytes: bytes,
                    maximum_bytes: maximum,
                },
            ));
        }
        Ok(())
    }
    fn prune_retired_windows(&self) -> bool {
        let mut windows = self.windows.borrow_mut();
        let before = windows.len();
        windows.retain(|_, window| state::graphics_receiver_valid(&window.receiver));
        before != windows.len()
    }
    /// Freeze the latest scenes at flush admission, never refresh their lease
    /// after an open/frame has become Pending. Staging retains object identity,
    /// not an obsolete source-data copy or a numeric revision as authority.
    fn capture_scenes(&self) -> Result<std::collections::VecDeque<Scene>, RuntimeError> {
        let pending = self.pending.borrow();
        let handles: Vec<_> = pending
            .iter()
            .filter(|(_, receiver)| state::graphics_receiver_valid(receiver))
            .map(|(handle, _)| state::FigureHandle::from(*handle))
            .collect();
        let snapshot = state::capture_figure_persistence_snapshot(
            &handles,
            self.maximum_figures.get(),
            self.maximum_snapshot_bytes.get(),
        )
        .map_err(|source| source_error("native flush scene capture failed", source))?;
        let mut scenes = std::collections::VecDeque::new();
        for entry in snapshot.entries {
            let receiver = pending
                .get(&entry.handle.as_u32())
                .expect("captured pending identity");
            if state::figure_scene_is_current(receiver, &entry.scene_lease) {
                scenes.push_back(Scene {
                    receiver: receiver.clone(),
                    snapshot: entry,
                });
            }
        }
        Ok(scenes)
    }
}

impl RuntimeGraphicsPresentationService for NativeGraphicsAttachment {
    #[cfg(any(test, feature = "app-ui"))]
    fn context_popup_readback(
        &self,
        runtime: &super::RuntimeContext,
        figure: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        menu: &GraphicsReceiverRef,
    ) -> Result<Option<runmat_plot::plots::app_geometry::ContextPopupReadback>, RuntimeError> {
        let generation = runtime.cancellation();
        let port =
            self.selected_window_port_for(runtime, figure, scene, &generation, "ContextMenu")?;
        Ok(port.context_popup_readback(figure, scene, menu))
    }

    fn prepare_explicit_context_popup<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: runmat_plot::plots::app_geometry::ProgrammaticContextPopup,
    ) -> Result<super::RuntimeContextPopupCompletion<'a>, RuntimeError> {
        let generation = runtime.cancellation();
        let receiver = request.figure().clone();
        let scene = request.scene().clone();
        use runmat_plot::gui::frame_command::FrameDisposition;
        use runmat_plot::plots::app_geometry::ProgrammaticPopupReceipt;
        let port =
            self.selected_window_port_for(runtime, &receiver, &scene, &generation, "open")?;
        if !request.is_current() || !port.is_live() {
            return Err(error("context popup selection has retired"));
        }
        Ok(Box::pin(async move {
            let check = || {
                let current =
                    self.selected_window_port_for(runtime, &receiver, &scene, &generation, "open")?;
                if !port.shares_live_window(&current) {
                    return Err(error("context popup window was replaced"));
                }
                Ok(())
            };
            check()?;
            let mut ticket = std::pin::pin!(port.present_explicit_context_popup(request));
            let observed = runtime
                .cpu_cooperation()
                .await_cancellable(runtime.scope(poll_fn(|cx| {
                    if let Err(error) = check() {
                        return Poll::Ready(Err(error));
                    }
                    ticket.as_mut().poll(cx).map(|result| {
                        result.map_err(|cause| {
                            source_error("native context popup operation failed", cause)
                        })
                    })
                })))
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
                .and_then(|receipt| receipt);
            let result = observed.and_then(|receipt| {
                check()?;
                if receipt == ProgrammaticPopupReceipt::Unavailable {
                    return Err(error(
                        "the selected native window did not acknowledge the context popup operation",
                    ));
                }
                Ok(receipt)
            });
            result.map_err(|failure| {
                super::attach_graphics_disposition(
                    failure,
                    match ticket.abandon() {
                        FrameDisposition::NotPublished => {
                            super::GraphicsFlushDisposition::NotPublished
                        }
                        FrameDisposition::Indeterminate => {
                            super::GraphicsFlushDisposition::Indeterminate
                        }
                        FrameDisposition::Published => super::GraphicsFlushDisposition::Published,
                    },
                )
            })
        }))
    }

    #[cfg(feature = "app-ui")]
    fn admits_app_controls(&self, runtime: &super::RuntimeContext) -> bool {
        self.0.ensure_available().is_ok()
            && self.is_selected_by(runtime)
            && self.0.owns_selected_callback_queue(runtime)
    }

    #[cfg(feature = "app-ui")]
    fn mounts_explicit_app_figures(&self) -> bool {
        // This installed explicit host owns the first frame. Let its
        // admission report closure/budget errors; never fall back to an
        // unpresented Figure after selecting it.
        true
    }

    fn supports_app_editor_input(
        &self,
        _: runmat_plot::plots::app_control::AppEditorInputMode,
    ) -> bool {
        !self.0.opener.is_closed()
    }

    #[cfg(feature = "app-ui")]
    fn supports_app_grid_scroll(&self, runtime: &super::RuntimeContext) -> bool {
        self.admits_app_controls(runtime) && !self.0.opener.is_closed()
    }

    #[cfg(feature = "app-ui")]
    fn prepare_grid_scroll<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridScrollRequest,
    ) -> Result<super::graphics_presentation::RuntimeGridScrollCompletion<'a>, RuntimeError> {
        use runmat_plot::gui::frame_command::FrameDisposition;
        let generation = runtime.cancellation();
        let receiver = request.figure().clone();
        let scene = request.scene().clone();
        let port =
            self.selected_window_port_for(runtime, &receiver, &scene, &generation, "scroll")?;
        if !request.is_current() || !port.is_live() {
            return Err(error("Grid scroll selection has retired"));
        }
        Ok(Box::pin(async move {
            let check = || {
                let current = self.selected_window_port_for(
                    runtime,
                    &receiver,
                    &scene,
                    &generation,
                    "scroll",
                )?;
                if !port.shares_live_window(&current) {
                    return Err(error("Grid scroll window was replaced"));
                }
                Ok(())
            };
            check()?;
            let mut ticket = std::pin::pin!(port.present_grid_scroll(request));
            let result = runtime
                .cpu_cooperation()
                .await_cancellable(runtime.scope(poll_fn(|cx| {
                    if let Err(failure) = check() {
                        return Poll::Ready(Err(failure));
                    }
                    ticket.as_mut().poll(cx).map(|result| {
                        result.map_err(|cause| source_error("native Grid scroll failed", cause))
                    })
                })))
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
                .and_then(|result| result)
                .and_then(|presented| {
                    check()?;
                    if !presented {
                        return Err(error(
                            "the selected native window did not acknowledge the Grid scroll",
                        ));
                    }
                    Ok(true)
                });
            result.map_err(|failure| {
                super::attach_graphics_disposition(
                    failure,
                    match ticket.abandon() {
                        FrameDisposition::NotPublished => {
                            super::GraphicsFlushDisposition::NotPublished
                        }
                        FrameDisposition::Indeterminate => {
                            super::GraphicsFlushDisposition::Indeterminate
                        }
                        FrameDisposition::Published => super::GraphicsFlushDisposition::Published,
                    },
                )
            })
        }))
    }

    fn prepare_native_figure_wait<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        receiver: GraphicsReceiverRef,
        scene: GraphicsSceneLease,
        condition: FigureWaitCondition,
    ) -> Result<super::NativeFigureWaitCompletion<'a>, RuntimeError> {
        Ok(Box::pin(async move {
            self.wait_for_selected_figure(runtime, &receiver, &scene, condition)
                .await
        }))
    }

    fn prepare_native_app_control_wait<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: super::NativeAppControlWaitRequest,
    ) -> Result<super::NativeFigureWaitCompletion<'a>, RuntimeError> {
        Ok(Box::pin(
            self.wait_for_selected_app_control(runtime, request),
        ))
    }

    fn prepare_native_axes_wait<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: super::NativeAxesWaitRequest,
    ) -> Result<super::NativeFigureWaitCompletion<'a>, RuntimeError> {
        request.check(runtime)?;
        let (receiver, scene) = request.parent_scene();
        let (receiver, scene) = (receiver.clone(), scene.clone());
        let generation = request.generation().clone();
        Ok(Box::pin(async move {
            self.drive_selected_wait(
                runtime,
                &receiver,
                &scene,
                generation,
                move |invocation| async move { request.observe(&invocation).await },
            )
            .await
        }))
    }

    fn prepare_native_child_wait<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: super::ChildWaitRequest,
    ) -> Result<super::NativeFigureWaitCompletion<'a>, RuntimeError> {
        request.check(runtime)?;
        let (receiver, scene) = request.parent_scene();
        let (receiver, scene) = (receiver.clone(), scene.clone());
        let generation = request.generation().clone();
        Ok(Box::pin(async move {
            self.drive_selected_wait(
                runtime,
                &receiver,
                &scene,
                generation,
                move |invocation| async move { request.observe(&invocation).await },
            )
            .await
        }))
    }

    fn prepare_native_nested_handle_wait<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: super::OrdinaryHandleWaitRequest,
    ) -> Result<super::NativeOrdinaryHandleWaitCompletion<'a>, RuntimeError> {
        Ok(Box::pin(
            self.wait_inside_selected_callback(runtime, request),
        ))
    }

    fn prepare_native_figure_placement<'a>(
        &'a self,
        runtime: &'a super::RuntimeContext,
        request: window_placement::NativeFigurePlacementRequest,
    ) -> Result<window_placement::NativeFigurePlacementCompletion<'a>, RuntimeError> {
        self.prepare_placement(runtime, request)
    }

    fn admit_fresh_native_figure_placement(
        &self,
        runtime: &super::RuntimeContext,
        retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        if !WindowOpenPort::supports_placement() || runtime.execution_assignment().is_some() {
            return Err(super::graphics_presentation::native_placement_unavailable());
        }
        // Fresh app and ordinary Figures share the same native window owner.
        self.admit_fresh_app_figure(runtime, retained_bytes)
    }

    fn flush(&self, request: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        Box::pin(operation::Flush::new(Rc::clone(&self.0), request))
    }

    fn prepare_flush_in_context(
        &self,
        runtime: &super::RuntimeContext,
        request: GraphicsFlushRequest,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        if request.callbacks == super::GraphicsCallbackPolicy::Process
            && !self.0.owns_selected_callback_queue(runtime)
        {
            return Err(error("native graphics callback owner has retired"));
        }
        Ok(Box::pin(
            operation::Flush::new(Rc::clone(&self.0), request).for_invocation(runtime),
        ))
    }

    fn admit_scene_update(
        &self,
        proposal: &super::RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        self.0.admit_receiver(proposal.receiver())?;
        if !state::figure_scene_is_current(proposal.receiver(), proposal.scene()) {
            return Err(error("original property scene has retired"));
        }
        // Refuse known immediate-presentation conflicts before the property
        // plan writes; the operation still rechecks when it is polled.
        if self.0.busy.get() {
            return Err(error("native presentation is already flushing"));
        }
        proposal
            .validate_retained_budget(self.0.maximum_snapshot_bytes)
            .map_err(|source| {
                source_error("proposed native scene retention budget exhausted", source)
            })
    }

    fn admit_fresh_app_figure(
        &self,
        runtime: &super::RuntimeContext,
        retained_bytes: usize,
    ) -> Result<(), RuntimeError> {
        self.0.ensure_available()?;
        if runtime.is_cancelled()
            || runtime.execution_assignment().is_some()
            || !self.is_selected_by(runtime)
            || !self.0.owns_selected_callback_queue(runtime)
        {
            return Err(error("native graphics selection has retired"));
        }
        if self.0.busy.get() {
            return Err(error("native presentation is already flushing"));
        }
        self.0.admit_capacity(None)?;
        self.0.admit_snapshot_bytes(retained_bytes)
    }

    fn admit_property_inspection(
        &self,
        proposal: &super::RuntimeGraphicsSceneProposal,
    ) -> Result<(), RuntimeError> {
        let receiver = proposal.receiver();
        let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
            return Err(error("inspection requires the exact attached Figure"));
        };
        let attached = self.0.windows.borrow().get(&figure).is_some_and(|window| {
            window.receiver.shares_lease(receiver)
                && window.receipt.frame_port().is_live()
                && window
                    .last_presented_scene
                    .as_ref()
                    .is_some_and(|presented| presented.shares_lease(proposal.scene()))
        });
        if !attached {
            return Err(error(
                "the native inspector host has not presented the current Figure scene",
            ));
        }
        self.admit_scene_update(proposal)
    }

    fn present_scene_update(
        &self,
        scene: super::RuntimeGraphicsScene,
    ) -> Result<Pin<Box<dyn RuntimeGraphicsFlushOperation>>, RuntimeError> {
        self.0.admit_receiver(&scene.receiver)?;
        if !state::figure_scene_is_current(&scene.receiver, &scene.snapshot.scene_lease) {
            return Err(error("selected presentation scene has retired"));
        }
        let bytes = scene.retained_byte_upper_bound().ok_or_else(|| {
            source_error(
                "native scene size overflowed",
                state::FigurePersistenceSnapshotError::SizeOverflow,
            )
        })?;
        self.0.admit_snapshot_bytes(bytes)?;
        Ok(Box::pin(operation::Flush::selected(
            Rc::clone(&self.0),
            Scene {
                receiver: scene.receiver,
                snapshot: scene.snapshot,
            },
        )))
    }

    fn prepare_app_editor_successor(
        &self,
        runtime: &super::RuntimeContext,
        original: &runmat_plot::plots::app_geometry::AppEditorReceipt,
        successor: &GraphicsSceneLease,
    ) -> Option<runmat_plot::plots::app_geometry::AppEditorSceneContinuation> {
        if runtime.is_cancelled()
            || self.0.is_closed()
            || self.0.opener.is_closed()
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
            || !state::figure_scene_is_current(original.figure(), successor)
        {
            return None;
        }
        self.0
            .windows
            .try_borrow()
            .ok()?
            .get(&successor.figure())
            .filter(|window| window.receiver.shares_lease(original.figure()))?
            .receipt
            .frame_port()
            .prepare_editor_successor(original, successor)
    }

    fn presented_app_geometry(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<AppControlGeometry>, RuntimeError> {
        self.read_presented_window(runtime, receiver, scene, |port| {
            port.presented_app_geometry(receiver, scene, slot)
        })
    }

    fn presented_figure_size(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
    ) -> Result<Option<[f64; 2]>, RuntimeError> {
        self.read_presented_window(runtime, receiver, scene, |port| {
            port.presented_figure_size(receiver, scene)
        })
    }

    fn presented_table_position(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        id: u32,
    ) -> Result<Option<[f64; 4]>, RuntimeError> {
        self.read_presented_window(runtime, receiver, scene, |port| {
            port.presented_table_position(receiver, scene, id)
        })
    }

    fn presented_grid_axes_geometry(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        index: usize,
    ) -> Result<Option<runmat_plot::plots::app_geometry::GridAxesGeometry>, RuntimeError> {
        self.read_presented_window(runtime, receiver, scene, |port| {
            port.presented_grid_axes_geometry(receiver, scene, index)
        })
    }

    #[cfg(feature = "app-ui")]
    fn presented_grid_components_in_view(
        &self,
        runtime: &super::RuntimeContext,
        request: runmat_plot::plots::app_geometry::GridViewportRead<'_>,
    ) -> Result<Option<Vec<u8>>, RuntimeError> {
        self.read_presented_window(runtime, request.figure, request.scene, |port| {
            port.presented_grid_components_in_view(request)
        })
    }

    fn stage_scene(
        &self,
        receiver: GraphicsReceiverRef,
    ) -> Result<GraphicsSceneStaging, RuntimeError> {
        let figure = self.0.admit_receiver(&receiver)?;
        let mut pending = self.0.pending.borrow_mut();
        pending.retain(|_, receiver| state::graphics_receiver_valid(receiver));
        pending.insert(figure, receiver);
        Ok(GraphicsSceneStaging::DeferredToFlush)
    }

    fn retire(&self) {
        self.0.retirement.cancel(CancellationReason::Shutdown);
        self.0.pending.borrow_mut().clear();
        // Linear receipts close exact windows even if routing handles are reused.
        self.0.windows.borrow_mut().clear();
    }

    fn retire_scene(&self, receiver: &GraphicsReceiverRef) {
        let GraphicsReceiverKind::Figure { figure } = receiver.kind() else {
            return;
        };
        let mut pending = self.0.pending.borrow_mut();
        if pending
            .get(&figure)
            .is_some_and(|owned| owned.shares_lease(receiver))
        {
            pending.remove(&figure);
        }
        drop(pending);
        let mut windows = self.0.windows.borrow_mut();
        if windows
            .get(&figure)
            .is_some_and(|window| window.receiver.shares_lease(receiver))
        {
            windows.remove(&figure);
        }
    }
}

impl Drop for NativeGraphicsAttachment {
    fn drop(&mut self) {
        self.retire();
    }
}
