//! Session-lane bridge to the OS-main-thread plot host. The existing plot
//! domain is explicitly SharedGlobalRegistry, not a session-private registry.

use super::{
    GraphicsFlushRequest, GraphicsSceneStaging, RuntimeGraphicsFlushOperation,
    RuntimeGraphicsPresentationService, WeakRuntimeGraphicsCallbackQueue,
};
use crate::builtins::plotting::state::{self, FigureSnapshotEntry};
use crate::{build_runtime_error, RuntimeError};
use runmat_execution::cancellation::CancellationToken;
#[cfg(target_os = "macos")]
use runmat_plot::gui::frame_command::{AppKitMovePlacement, AppKitMoveReceipt, FrameDisposition};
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

pub(super) struct Scene {
    receiver: GraphicsReceiverRef,
    snapshot: FigureSnapshotEntry,
}

pub(super) struct OwnedWindow {
    receiver: GraphicsReceiverRef,
    receipt: WindowOpenReceipt,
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
    closed: Cell<bool>,
    last_presented: Cell<Option<Instant>>,
}

/// Explicit local host attachment. This cannot be serialized into a worker
/// request; the owning session must install it and retire it on shutdown.
pub struct NativeGraphicsAttachment(Rc<Inner>);

impl NativeGraphicsAttachment {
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
            closed: Cell::new(false),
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

    /// Apply a named placement to an already presented normal macOS window.
    /// This native operation does not choose a default Figure, change Figure
    /// properties, or participate in an in-progress graphics callback.
    #[cfg(target_os = "macos")]
    pub async fn move_selected_appkit_window(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        placement: AppKitMovePlacement,
    ) -> Result<AppKitMoveReceipt, RuntimeError> {
        use super::graphics_presentation::{attach_disposition, GraphicsFlushDisposition};
        let generation = runtime.cancellation();
        let select = || {
            if runtime.graphics_callback_mutation().is_some() {
                return Err(error(
                    "native window moves require a direct selected invocation",
                ));
            }
            self.selected_window_port(runtime, receiver, scene, &generation)
        };
        let port = select()?;
        let check = || {
            if port.shares_live_window(&select()?) {
                Ok(())
            } else {
                Err(error("the selected window was replaced"))
            }
        };
        // The event loop receives no session Rc. Claim dispatch while the
        // Runtime still owns these exact leases, then release the registry
        // before AppKit enters any native callbacks.
        let effect_receiver = receiver.clone();
        let effect_scene = scene.clone();
        let effect_generation = generation.clone();
        let mut ticket =
            std::pin::pin!(
                port.move_appkit_window(receiver, scene, placement, move |claim| {
                    state::claim_appkit_window_move(
                        &effect_receiver,
                        &effect_scene,
                        &effect_generation,
                        claim,
                    )
                },)
            );
        let result = runtime
            .cpu_cooperation()
            .await_cancellable(runtime.scope(poll_fn(|cx| {
                if let Err(error) = check() {
                    return Poll::Ready(Err(error));
                }
                ticket.as_mut().poll(cx).map(|result| {
                    result.map_err(|cause| source_error("native AppKit window move failed", cause))
                })
            })))
            .await;
        let disposition = match ticket.abandon() {
            FrameDisposition::NotPublished => GraphicsFlushDisposition::NotPublished,
            FrameDisposition::Indeterminate => GraphicsFlushDisposition::Indeterminate,
            FrameDisposition::Published => GraphicsFlushDisposition::Published,
        };
        let result = match result {
            Ok(result) => result,
            Err(cause) => Err(cause.into_runtime_error_in_context(Some(runtime))),
        };
        result
            .and_then(|receipt| check().map(|()| receipt))
            .map_err(|error| attach_disposition(error, disposition))
    }

    fn selected_window_port(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        generation: &CancellationToken,
    ) -> Result<FramePort, RuntimeError> {
        super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "movegui",
            "the native window geometry transport requires an unbounded workspace",
        )?;
        if runtime.execution_assignment().is_some()
            || !generation.same_generation(&runtime.cancellation())
            || generation.is_cancelled()
            || self.0.closed.get()
            || self.0.opener.is_closed()
            || !runtime
                .service_ports()
                .graphics_presentation()
                .is_some_and(|selected| {
                    std::ptr::addr_eq(
                        selected.as_ref(),
                        self as &dyn RuntimeGraphicsPresentationService,
                    )
                })
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
            || !state::figure_scene_is_current(receiver, scene)
        {
            return Err(error(
                "native window geometry selection is no longer current",
            ));
        }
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
    fn ensure_available(&self) -> Result<(), RuntimeError> {
        if self.opener.is_closed() {
            return Err(error("native window host has retired"));
        }
        if self.closed.get() {
            return Err(error("native graphics attachment has retired"));
        }
        Ok(())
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
    fn flush(&self, request: GraphicsFlushRequest) -> Pin<Box<dyn RuntimeGraphicsFlushOperation>> {
        Box::pin(operation::Flush::new(Rc::clone(&self.0), request))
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
            || !self
                .0
                .callbacks
                .upgrade()
                .is_some_and(|queue| queue.belongs_to(runtime.local_identity()))
        {
            return Err(error("native graphics selection has retired"));
        }
        if self.0.busy.get() {
            return Err(error("native presentation is already flushing"));
        }
        self.0.admit_capacity(None)?;
        self.0.admit_snapshot_bytes(retained_bytes)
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

    fn presented_app_geometry(
        &self,
        runtime: &super::RuntimeContext,
        receiver: &GraphicsReceiverRef,
        scene: &GraphicsSceneLease,
        slot: u32,
    ) -> Result<Option<AppControlGeometry>, RuntimeError> {
        if runtime.is_cancelled()
            || self.0.closed.get()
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
            .and_then(|window| {
                window
                    .receipt
                    .frame_port()
                    .presented_app_geometry(receiver, scene, slot)
            }))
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
        self.0.closed.set(true);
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
