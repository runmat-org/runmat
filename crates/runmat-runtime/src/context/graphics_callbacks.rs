//! Session-local graphics callback ingress and ordered drain.
//!
//! GUI/browser producers receive only a `Send` selection port. Callable values,
//! selected invocation context, and workspaces remain on the session lane.
//! The Core session must own this queue strongly; an installed presentation
//! service may refer to it only weakly, because registrations retain selected
//! contexts whose service ports can point back to presentation.

use super::{RuntimeContext, RuntimeContextLocalId, RuntimeServiceFuture};
use crate::{build_runtime_error, RuntimeError};
#[cfg(feature = "plot-core")]
use runmat_plot::plots::app_geometry::{AppControlGesture, AppEditorEvent, AppEditorReceipt};
pub use runmat_value::GraphicsCallbackIngressFailure;
pub use runmat_value::GraphicsCallbackRolePayload;
pub use runmat_value::{GraphicsCallbackKind, GraphicsCallbackResult};
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::Arc;
use tokio::sync::Notify;

#[path = "graphics_callbacks/claim.rs"]
mod claim;
use claim::CallbackClaim;
#[path = "graphics_callbacks/attachment.rs"]
mod attachment;
#[path = "graphics_callbacks/mutation.rs"]
mod mutation;
#[path = "graphics_callbacks/property_registration.rs"]
mod property_registration;
pub(crate) use mutation::GraphicsCallbackMutationScope;
#[path = "graphics_callbacks/host_request.rs"]
mod host_request;
pub use host_request::GraphicsCallbackHostTicket;
use host_request::HostReply;
#[path = "graphics_callbacks/drive.rs"]
mod drive;
pub use drive::GraphicsCallbackExecutionIngress;
#[cfg(feature = "plot-core")]
#[path = "graphics_callbacks/editor_final.rs"]
mod editor_final;
#[path = "graphics_callbacks/retirement.rs"]
mod retirement;
#[path = "graphics_callbacks/wake.rs"]
mod wake;
#[path = "graphics_callbacks/workspace_handoff.rs"]
mod workspace_handoff;
pub use workspace_handoff::GraphicsCallbackWorkspaceHandoff;
#[cfg(any(
    all(feature = "gui", not(target_arch = "wasm32")),
    all(feature = "plot-web", target_arch = "wasm32")
))]
#[path = "graphics_callbacks/suspension.rs"]
mod suspension;
#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32"),
    )
))]
#[path = "graphics_callbacks/foreground.rs"]
mod foreground;
#[cfg(all(
    feature = "app-ui",
    any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32"),
    )
))]
pub(crate) use foreground::ForegroundLifecycle;
pub use runmat_value::{GraphicsCallbackDisposition, GraphicsCallbackHostFailure};

/// Host metadata only. The session-side adapter constructs callable arguments
/// under the registration's semantic context; a numeric figure is never
/// treated as a session capability or a native Figure/Axes object. Host
/// gestures do not carry a command-profiling origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphicsCallbackHostEvent {
    pub figure: u32,
    pub kind: GraphicsCallbackKind,
    pub position: Option<(f64, f64)>,
}

struct Envelope {
    pending: PendingSlot,
    registration: u64,
    /// An ID may be reused by a property replacement. Old queued gestures
    /// must never execute the new callable at that same registration slot.
    claim: Arc<CallbackClaim>,
    event: GraphicsCallbackHostEvent,
    payload: Option<GraphicsCallbackRolePayload>,
    reply: Option<Arc<HostReply>>,
    #[cfg(feature = "plot-core")]
    app_input: Option<AppInput>,
}

#[cfg(feature = "plot-core")]
#[derive(Clone)]
enum AppInput {
    Gesture(Arc<AppControlGesture>),
    #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
    NativeClose(Arc<runmat_plot::gui::frame_command::NativeFigureCloseRequest>),
    Editor {
        receipt: AppEditorReceipt,
        final_draft: Option<EditorDraftAdmission>,
    },
}

#[cfg(feature = "plot-core")]
#[derive(Clone)]
struct EditorDraftAdmission {
    registration: u64,
    claim: Arc<CallbackClaim>,
}

#[cfg(feature = "plot-core")]
impl AppInput {
    fn matches(&self, payload: &GraphicsCallbackRolePayload) -> bool {
        let (figure, scene) = payload.figure_and_scene();
        match (self, payload) {
            (Self::Gesture(_), GraphicsCallbackRolePayload::AppEditor { .. }) => false,
            (Self::Gesture(gesture), _) => {
                gesture.figure().shares_lease(figure) && gesture.scene().shares_lease(scene)
            }
            (
                Self::Editor { receipt, .. },
                GraphicsCallbackRolePayload::AppEditor { control, .. },
            ) => {
                receipt.figure().shares_lease(figure)
                    && receipt.scene().shares_lease(scene)
                    && receipt.control().shares_lease(control)
            }
            (Self::Editor { .. }, _) => false,
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            (Self::NativeClose(request), GraphicsCallbackRolePayload::NativeFigureClose { .. }) => {
                request.figure().shares_lease(figure) && request.scene().shares_lease(scene)
            }
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            (Self::NativeClose(_), _) => false,
        }
    }

    fn is_admissible(&self) -> bool {
        match self {
            Self::Gesture(gesture) => gesture.is_live(),
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            Self::NativeClose(request) => request.is_live(),
            Self::Editor {
                receipt,
                final_draft,
            } => {
                receipt.is_admissible()
                    && final_draft
                        .as_ref()
                        .is_none_or(|draft| draft.claim.is_live())
            }
        }
    }

    fn is_live(&self) -> bool {
        match self {
            Self::Gesture(gesture) => gesture.is_live(),
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            Self::NativeClose(request) => request.is_live(),
            Self::Editor {
                receipt,
                final_draft,
            } => {
                receipt.is_live()
                    && final_draft
                        .as_ref()
                        .is_none_or(|draft| draft.claim.is_live())
            }
        }
    }

    fn is_queued_or_dispatching(&self) -> bool {
        match self {
            Self::Gesture(gesture) => gesture.is_live(),
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            Self::NativeClose(request) => request.is_live(),
            Self::Editor { receipt, .. } => receipt.is_queued_or_dispatching(),
        }
    }

    fn begin_dispatch(&self) -> bool {
        match self {
            Self::Gesture(gesture) => gesture.is_live(),
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            Self::NativeClose(request) => request.begin_dispatch(),
            Self::Editor {
                receipt,
                final_draft,
            } => {
                final_draft
                    .as_ref()
                    .is_none_or(|draft| draft.claim.is_live())
                    && receipt.begin_dispatch()
            }
        }
    }

    #[cfg(any(test, feature = "app-ui"))]
    fn opening_editor(&self) -> Option<AppEditorReceipt> {
        match self {
            Self::Gesture(gesture) => gesture.opening_editor().cloned(),
            _ => None,
        }
    }

    #[cfg(any(test, feature = "app-ui"))]
    fn opening_popup(&self) -> Option<runmat_plot::plots::app_geometry::ContextPopupOpeningVeto> {
        match self {
            Self::Gesture(gesture) => gesture.opening_veto().cloned(),
            _ => None,
        }
    }
}

/// A pending event keeps the same capacity slot while it crosses the host
/// channel, awaits cooperation, or is deferred behind an active callback.
/// Started callbacks are instead bounded by the selected call stack.
struct PendingCapacity {
    count: AtomicUsize,
    maximum: usize,
}

struct PendingSlot {
    owner: Arc<PendingCapacity>,
    held: AtomicBool,
}

impl PendingSlot {
    fn release(&self) {
        if self.held.swap(false, Ordering::AcqRel) {
            self.owner.count.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for PendingSlot {
    fn drop(&mut self) {
        self.release();
    }
}

/// This is the sole part that may cross the GUI/worker boundary.
#[derive(Clone)]
pub struct GraphicsCallbackIngress {
    representation: IngressRepresentation,
    registration: u64,
    figure: u32,
    menu: Option<GraphicsReceiverRef>,
    kind: GraphicsCallbackKind,
    #[cfg(feature = "plot-core")]
    editor_receiver: Option<GraphicsReceiverRef>,
    #[cfg(feature = "plot-core")]
    editor_final_draft: Option<EditorDraftAdmission>,
    live: Arc<CallbackClaim>,
    closed: Arc<AtomicBool>,
    quarantined: Arc<AtomicBool>,
    sender: SyncSender<Envelope>,
    pending: Arc<PendingCapacity>,
    admission_wake: Arc<Notify>,
    wait_wake: Arc<Notify>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum IngressRepresentation {
    Metadata,
    Bound,
}

fn signal_waiters(wake: &Notify) {
    // Nested waits can be polled by the same task. Wake every registered
    // level and retain one permit for an arrival before registration.
    wake.notify_waiters();
    wake.notify_one();
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphicsCallbackIngressError {
    pub event: GraphicsCallbackHostEvent,
    pub failure: GraphicsCallbackIngressFailure,
}

/// A request that was never enqueued. Backpressure returns the original
/// one-shot input so the host can retry it without minting another commit.
#[cfg(feature = "plot-core")]
#[derive(Debug)]
pub struct GraphicsAppEditorIngressError {
    pub error: GraphicsCallbackIngressError,
    pub input: AppEditorEvent,
}

impl GraphicsCallbackIngress {
    fn reserve(
        &self,
        event: GraphicsCallbackHostEvent,
    ) -> Result<PendingSlot, GraphicsCallbackIngressError> {
        let owner = &self.pending;
        owner
            .count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < owner.maximum).then(|| count + 1)
            })
            .map_err(|_| GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::Full,
            })?;
        Ok(PendingSlot {
            owner: Arc::clone(owner),
            held: AtomicBool::new(true),
        })
    }

    pub fn figure(&self) -> u32 {
        self.menu
            .as_ref()
            .and_then(GraphicsReceiverRef::menu_figure)
            .unwrap_or(self.figure)
    }

    fn matches_figure(&self, figure: u32) -> bool {
        self.menu.as_ref().map_or(self.figure == figure, |menu| {
            menu.menu_figure() == Some(figure)
        })
    }

    pub fn kind(&self) -> GraphicsCallbackKind {
        self.kind
    }

    pub fn revoke(&self) -> GraphicsCallbackDisposition {
        let disposition = self.live.retire();
        signal_waiters(&self.wait_wake);
        disposition
    }

    /// Revoke because the callback's source object was deleted. A callback
    /// already running from this ingress keeps running, as MATLAB keeps
    /// running a callback that deletes its own source; no new one begins.
    /// The running callback keeps the source's Interruptible value as it was
    /// at deletion.
    pub fn revoke_for_source_deletion(&self, interruptible: bool) {
        self.live.retire_for_source_deletion(interruptible);
        signal_waiters(&self.wait_wake);
    }

    pub fn is_live(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
            && !self.quarantined.load(Ordering::Acquire)
            && self.live.is_live()
    }

    /// Never block a GUI/DOM event lane. Full is a typed backpressure result;
    /// the host must retain or report this event, never silently discard it.
    pub fn send(
        &self,
        event: GraphicsCallbackHostEvent,
    ) -> Result<(), GraphicsCallbackIngressError> {
        if self.representation != IngressRepresentation::Metadata || event.kind.is_app_editor() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if !self.matches_figure(event.figure) || event.kind != self.kind {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if !self.is_live() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::Retired,
            });
        }
        self.sender
            .try_send(Envelope {
                pending: self.reserve(event)?,
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload: None,
                reply: None,
                #[cfg(feature = "plot-core")]
                app_input: None,
            })
            .map_err(|error| match error {
                TrySendError::Full(envelope) => GraphicsCallbackIngressError {
                    event: envelope.event,
                    failure: GraphicsCallbackIngressFailure::Full,
                },
                TrySendError::Disconnected(envelope) => GraphicsCallbackIngressError {
                    event: envelope.event,
                    failure: GraphicsCallbackIngressFailure::Closed,
                },
            })?;
        // The envelope is physically queued even if its exact claim retires
        // in the following race check. Wake the session owner to discard it
        // and release bounded ingress capacity.
        self.admission_wake.notify_one();
        signal_waiters(&self.wait_wake);
        // Close or quarantine can race the admission; neither can execute it.
        if !self.is_live() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::Retired,
            });
        }
        Ok(())
    }

    /// Submit a result-bearing host gesture without blocking the UI lane.
    /// The returned ticket is lazy only with respect to its acknowledgement:
    /// the request itself is admitted here, and Drop can retire it before the
    /// session callback begins.
    pub fn request(
        &self,
        event: GraphicsCallbackHostEvent,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        self.request_inner(event, None, None)
    }

    pub fn request_bound(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        if event.kind.requires_presented_menu()
            || event.kind == GraphicsCallbackKind::NativeFigureClose
            || !payload.matches_role(event.kind)
        {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        self.request_inner(event, Some(payload), None)
    }

    #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
    pub(crate) fn request_native_figure_close(
        &self,
        request: runmat_plot::gui::frame_command::NativeFigureCloseRequest,
        host_queue: &Arc<AtomicBool>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        let event = GraphicsCallbackHostEvent {
            figure: request.scene().figure(),
            kind: GraphicsCallbackKind::NativeFigureClose,
            position: None,
        };
        let payload = GraphicsCallbackRolePayload::NativeFigureClose {
            figure: request.figure().clone(),
            scene: request.scene().clone(),
        };
        let (reply, ticket) = HostReply::for_execution(None);
        self.enqueue_app_input(
            event,
            payload,
            AppInput::NativeClose(Arc::new(request)),
            host_queue,
            Some(reply),
        )?;
        Ok(ticket)
    }

    #[cfg(all(test, feature = "plot-core"))]
    pub(crate) fn request_menu_fixture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        assert!(event.kind.requires_presented_menu());
        assert!(payload.matches_role(event.kind));
        self.request_inner(event, Some(payload), None)
    }

    /// Admit one real app-surface gesture to the existing bounded queue.
    /// Admission is a transport result, never an application receipt.
    #[cfg(feature = "plot-core")]
    pub fn send_app_gesture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        gesture: runmat_plot::plots::app_geometry::AppSurfaceGesture,
        host_queue: &Arc<AtomicBool>,
    ) -> Result<(), GraphicsCallbackIngressError> {
        self.enqueue_app_input(
            event,
            payload,
            AppInput::Gesture(Arc::new(gesture)),
            host_queue,
            None,
        )
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) fn request_app_gesture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        gesture: runmat_plot::plots::app_geometry::AppSurfaceGesture,
        host_queue: &Arc<AtomicBool>,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        let execution = execution
            .map(|lease| lease.select(host_queue))
            .transpose()
            .map_err(|failure| GraphicsCallbackIngressError { event, failure })?;
        let (reply, ticket) =
            HostReply::for_execution(execution.as_ref().map(|flight| flight.cancellation.clone()));
        if let Some(execution) = execution {
            execution.track(&reply);
        }
        self.enqueue_app_input(
            event,
            payload,
            AppInput::Gesture(Arc::new(gesture)),
            host_queue,
            Some(reply),
        )?;
        Ok(ticket)
    }

    /// Carry a focus-proven editor event through the existing bounded queue.
    /// Transport admission is not a claim that a value was committed.
    #[cfg(feature = "plot-core")]
    pub fn request_app_editor(
        &self,
        input: AppEditorEvent,
        host_queue: &Arc<AtomicBool>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsAppEditorIngressError> {
        self.request_app_editor_with_execution(input, host_queue, None)
    }

    /// Share the editor receipt path with foreground Browser ingress. Its
    /// private flight owns cancellation and retirement before dispatch.
    #[cfg(feature = "plot-core")]
    pub(crate) fn request_app_editor_with_execution(
        &self,
        input: AppEditorEvent,
        host_queue: &Arc<AtomicBool>,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsAppEditorIngressError> {
        let receipt = input.receipt();
        let event = GraphicsCallbackHostEvent {
            figure: receipt.scene().figure(),
            kind: self.kind,
            position: None,
        };
        use runmat_value::GraphicsAppEditorChange;
        let phase_matches = match input.change() {
            GraphicsAppEditorChange::Draft(_) => {
                self.kind.is_app_editor() && self.editor_final_draft.is_none()
            }
            GraphicsAppEditorChange::Commit { .. } => {
                self.kind == GraphicsCallbackKind::AppEditorInput
            }
            GraphicsAppEditorChange::FinalDraft(_) => false,
        };
        if !phase_matches
            || !self
                .editor_receiver
                .as_ref()
                .is_some_and(|owner| owner.shares_lease(receipt.control()))
        {
            return Err(GraphicsAppEditorIngressError {
                error: GraphicsCallbackIngressError {
                    event,
                    failure: GraphicsCallbackIngressFailure::MismatchedScope,
                },
                input,
            });
        }
        let payload = GraphicsCallbackRolePayload::AppEditor {
            figure: receipt.figure().clone(),
            scene: receipt.scene().clone(),
            control: receipt.control().clone(),
            change: input.change().clone(),
        };
        let execution = match execution.map(|lease| lease.select(host_queue)).transpose() {
            Ok(execution) => execution,
            Err(failure) => {
                return Err(GraphicsAppEditorIngressError {
                    error: GraphicsCallbackIngressError { event, failure },
                    input,
                })
            }
        };
        let (reply, ticket) =
            HostReply::for_execution(execution.as_ref().map(|flight| flight.cancellation.clone()));
        if let Some(execution) = execution {
            execution.track(&reply);
        }
        if let Err(error) = self.enqueue_app_input(
            event,
            payload,
            AppInput::Editor {
                receipt: receipt.clone(),
                final_draft: self.editor_final_draft.clone(),
            },
            host_queue,
            Some(reply),
        ) {
            return Err(GraphicsAppEditorIngressError { error, input });
        }
        Ok(ticket)
    }

    #[cfg(feature = "plot-core")]
    fn enqueue_app_input(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        input: AppInput,
        host_queue: &Arc<AtomicBool>,
        reply: Option<Arc<HostReply>>,
    ) -> Result<(), GraphicsCallbackIngressError> {
        let fail = |failure| GraphicsCallbackIngressError { event, failure };
        let gesture_matches = match &input {
            AppInput::Gesture(gesture) => {
                let (figure, scene) = payload.figure_and_scene();
                let matches_menu_slot = |menu: &GraphicsReceiverRef| {
                    crate::builtins::plotting::state::app_menu::matches_paint_slot(
                        figure,
                        scene,
                        menu,
                        gesture.slot(),
                    )
                };
                match &payload {
                    GraphicsCallbackRolePayload::MenuBarSelection {
                        menu_tree, menu, ..
                    } => {
                        gesture
                            .menu_revision()
                            .is_some_and(|revision| revision.shares_lease(menu_tree))
                            && matches_menu_slot(menu)
                    }
                    GraphicsCallbackRolePayload::ContextMenuSelection {
                        target,
                        context,
                        menu,
                        interaction,
                        branch_opened,
                        ..
                    } => {
                        let origin_matches = match target {
                            Some(target) => {
                                gesture.context_attachment().is_some_and(|attachment| {
                                    attachment.target.shares_lease(target)
                                        && attachment.menu.shares_lease(context)
                                })
                            }
                            None => {
                                interaction.is_none()
                                    && gesture
                                        .programmatic_context()
                                        .is_some_and(|menu| menu.shares_lease(context))
                            }
                        };
                        origin_matches
                            && gesture.context_interaction() == *interaction
                            && gesture.context_branch_opened() == *branch_opened
                            && matches_menu_slot(menu)
                    }
                    GraphicsCallbackRolePayload::ContextMenuOpening {
                        target,
                        context,
                        interaction,
                        ..
                    } => {
                        gesture.opening_attachment().is_some_and(|attachment| {
                            attachment.target.shares_lease(target)
                                && attachment.menu.shares_lease(context)
                        }) && gesture.context_interaction() == *interaction
                            && matches_menu_slot(context)
                    }
                    GraphicsCallbackRolePayload::Action { axes, .. }
                        if event.kind == GraphicsCallbackKind::AxesButtonDown =>
                    {
                        matches!(
                            axes.kind(),
                            GraphicsReceiverKind::Axes { index, .. }
                                if gesture.axes_press() == Some(index)
                        )
                    }
                    _ => {
                        event.kind.is_app_control()
                            && gesture.axes_press().is_none()
                            && gesture.menu_revision().is_none()
                            && gesture.context_attachment().is_none()
                            && gesture.programmatic_context().is_none()
                            && gesture.opening_attachment().is_none()
                    }
                }
            }
            AppInput::Editor { .. } => true,
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            AppInput::NativeClose(_) => {
                event.kind == GraphicsCallbackKind::NativeFigureClose && reply.is_some()
            }
        };
        if self.representation != IngressRepresentation::Bound
            || !Arc::ptr_eq(&self.closed, host_queue)
            || !self.matches_figure(event.figure)
            || event.kind != self.kind
            || !payload.matches_role(event.kind)
            || !input.matches(&payload)
            || (event.kind == GraphicsCallbackKind::ContextMenuOpening && reply.is_none())
            || !gesture_matches
        {
            return Err(fail(GraphicsCallbackIngressFailure::MismatchedScope));
        }
        if !self.is_live() || !input.is_admissible() {
            return Err(fail(GraphicsCallbackIngressFailure::Retired));
        }
        let pending = self.reserve(event)?;
        self.sender
            .try_send(Envelope {
                pending,
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload: Some(payload),
                reply: reply.clone(),
                app_input: Some(input.clone()),
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => fail(GraphicsCallbackIngressFailure::Full),
                TrySendError::Disconnected(_) => fail(GraphicsCallbackIngressFailure::Closed),
            })?;
        let retired = !self.is_live() || !input.is_queued_or_dispatching();
        if retired {
            if let Some(reply) = &reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
        }
        self.admission_wake.notify_one();
        signal_waiters(&self.wait_wake);
        if retired && reply.is_none() {
            Err(fail(GraphicsCallbackIngressFailure::Retired))
        } else {
            Ok(())
        }
    }

    fn request_inner(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: Option<GraphicsCallbackRolePayload>,
        execution: Option<&GraphicsCallbackExecutionIngress>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        if event.kind.is_app_editor() || event.kind == GraphicsCallbackKind::NativeFigureClose {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if (self.representation == IngressRepresentation::Bound) != payload.is_some() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if !self.matches_figure(event.figure) || event.kind != self.kind {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if !self.is_live() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::Retired,
            });
        }
        let pending = self.reserve(event)?;
        let execution = execution
            .map(|lease| lease.select(&self.closed))
            .transpose()
            .map_err(|failure| GraphicsCallbackIngressError { event, failure })?;
        let (reply, ticket) =
            HostReply::for_execution(execution.as_ref().map(|flight| flight.cancellation.clone()));
        if let Some(execution) = execution {
            execution.track(&reply);
        }
        self.sender
            .try_send(Envelope {
                pending,
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload,
                reply: Some(Arc::clone(&reply)),
                #[cfg(feature = "plot-core")]
                app_input: None,
            })
            .map_err(|error| match error {
                TrySendError::Full(envelope) => GraphicsCallbackIngressError {
                    event: envelope.event,
                    failure: GraphicsCallbackIngressFailure::Full,
                },
                TrySendError::Disconnected(envelope) => GraphicsCallbackIngressError {
                    event: envelope.event,
                    failure: GraphicsCallbackIngressFailure::Closed,
                },
            })?;
        if !self.is_live() {
            reply.reject_queued(GraphicsCallbackHostFailure::Retired);
        }
        self.admission_wake.notify_one();
        signal_waiters(&self.wait_wake);
        Ok(ticket)
    }
}

/// The registration adapter owns the exact callable and constructs its
/// documented `(source,event)` arguments on the session lane. This queue does
/// not invent Figure/Axes objects from numeric handles. An opaque handler may
/// capture its own runtime context; the queue cannot certify that capture as
/// an event's command-profiling origin.
pub type GraphicsCallbackHandler =
    dyn Fn(GraphicsCallbackHostEvent) -> RuntimeServiceFuture<Result<(), RuntimeError>>;

pub type GraphicsCallbackResponder =
    dyn Fn(
        GraphicsCallbackHostEvent,
    ) -> RuntimeServiceFuture<Result<GraphicsCallbackResult, RuntimeError>>;

pub type GraphicsBoundCallbackResponder =
    dyn Fn(
        GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    ) -> RuntimeServiceFuture<Result<GraphicsCallbackResult, RuntimeError>>;

/// The invocation selection is supplied by the queue after event admission.
/// Persistent responders must not substitute their registration-time context.
pub type GraphicsSelectedBoundCallbackResponder =
    dyn Fn(
        RuntimeContext,
        GraphicsCallbackHostEvent,
        GraphicsCallbackRolePayload,
    ) -> RuntimeServiceFuture<Result<GraphicsCallbackResult, RuntimeError>>;

#[derive(Clone)]
enum RegisteredCallback {
    Metadata(Rc<GraphicsCallbackResponder>),
    Bound(Rc<GraphicsSelectedBoundCallbackResponder>),
}

impl From<Rc<GraphicsCallbackResponder>> for RegisteredCallback {
    fn from(value: Rc<GraphicsCallbackResponder>) -> Self {
        Self::Metadata(value)
    }
}

impl RegisteredCallback {
    fn representation(&self) -> IngressRepresentation {
        match self {
            Self::Metadata(_) => IngressRepresentation::Metadata,
            Self::Bound(_) => IngressRepresentation::Bound,
        }
    }
}

struct Registration {
    selected: RuntimeContext,
    callback: RegisteredCallback,
    figure: u32,
    kind: GraphicsCallbackKind,
    receiver: Option<GraphicsReceiverRef>,
    live: Arc<CallbackClaim>,
}

struct PropertyRegistration {
    receiver: GraphicsReceiverRef,
    kind: GraphicsCallbackKind,
    owner: GraphicsCallbackRegistration,
}

#[derive(Clone)]
enum InFlight {
    /// A checkpoint may suspend before the callback has been invoked. An
    /// abandoned drain leaves this event at the logical FIFO head for retry.
    Ready(Arc<Envelope>),
    /// A callback may already have produced effects. Abandonment must not
    /// invoke it again without an explicit host reconciliation decision.
    Indeterminate(Arc<Envelope>),
}

impl InFlight {
    fn envelope(&self) -> Arc<Envelope> {
        match self {
            Self::Ready(envelope) | Self::Indeterminate(envelope) => Arc::clone(envelope),
        }
    }
}

fn callback_indeterminate(envelope: &Envelope) -> RuntimeError {
    build_runtime_error(format!(
        "graphics callback may have run before drain abandonment (registration {}, figure {}, kind {:?})",
        envelope.registration, envelope.event.figure, envelope.event.kind
    ))
    .with_identifier("RunMat:graphics:CallbackIndeterminate")
    .build()
}

/// Local identity of an admitted invocation on this queue's active stack.
/// Host events, registrations and receiver slots have separate lifetimes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CallbackFrameId(u64);

struct ActiveCallback {
    id: CallbackFrameId,
    source: CallbackFrameSource,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    receiver: Option<GraphicsReceiverRef>,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    mutation: Option<GraphicsCallbackMutationScope>,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    cancellation: runmat_execution::cancellation::CancellationToken,
}

enum CallbackFrameSource {
    Host(Arc<Envelope>),
    #[cfg(all(
        feature = "app-ui",
        any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32"),
        )
    ))]
    Foreground(Rc<ForegroundLifecycle>),
}

impl ActiveCallback {
    fn host_envelope(&self) -> Option<&Arc<Envelope>> {
        match &self.source {
            CallbackFrameSource::Host(envelope) => Some(envelope),
            #[cfg(all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32"),
                )
            ))]
            CallbackFrameSource::Foreground(_) => None,
        }
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32"),
    ))]
    fn accepts_nested_dispatch(&self) -> bool {
        match &self.source {
            CallbackFrameSource::Host(envelope) => {
                envelope.claim.authorizes_running_invocation()
                    && self
                        .mutation
                        .as_ref()
                        .is_some_and(GraphicsCallbackMutationScope::is_suspended)
            }
            #[cfg(feature = "app-ui")]
            CallbackFrameSource::Foreground(lifecycle) => lifecycle.is_suspended(),
        }
    }
}

struct Inner {
    owner: Option<RuntimeContextLocalId>,
    receiver: RefCell<Receiver<Envelope>>,
    sender: SyncSender<Envelope>,
    pending: Arc<PendingCapacity>,
    closed: Arc<AtomicBool>,
    // Terminal input fence; the local owner keeps the indeterminate head for diagnostics.
    quarantined: Arc<AtomicBool>,
    admission_wake: Arc<Notify>,
    wait_wake: Arc<Notify>,
    registrations: RefCell<HashMap<u64, Registration>>,
    /// The session queue, not a process-global scene or a RuntimeContext
    /// service port, owns the selected callable's registration lifetime.
    property_registrations: RefCell<Vec<PropertyRegistration>>,
    maximum_registrations: NonZeroUsize,
    next_registration: Cell<u64>,
    driving: Cell<bool>,
    #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
    active_host_input: RefCell<Option<GraphicsCallbackExecutionIngress>>,
    draining: Cell<bool>,
    in_flight: RefCell<Option<InFlight>>,
    next_frame_id: Cell<u64>,
    active: RefCell<Vec<ActiveCallback>>,
    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    deferred: RefCell<std::collections::VecDeque<suspension::DeferredCallback>>,
}

/// Strong owner belongs to the session, not a service port or GUI window.
#[derive(Clone)]
pub struct RuntimeGraphicsCallbackQueue(Rc<Inner>);

#[derive(Clone)]
pub struct WeakRuntimeGraphicsCallbackQueue(Weak<Inner>);

/// Recovery belongs to the callback producer, never diagnostic spelling.
/// Callback means that exact envelope was consumed with live authority;
/// it does not authorize invoking it again or replaying its effects.
#[derive(Debug, thiserror::Error)]
pub enum GraphicsCallbackDriveError {
    #[error("{0}")]
    Callback(#[source] RuntimeError),
    #[error("{0}")]
    Service(#[source] RuntimeError),
}

impl GraphicsCallbackDriveError {
    pub fn into_runtime_error(self) -> RuntimeError {
        match self {
            Self::Callback(error) | Self::Service(error) => error,
        }
    }
}

impl From<RuntimeError> for GraphicsCallbackDriveError {
    fn from(error: RuntimeError) -> Self {
        Self::Service(error)
    }
}

impl WeakRuntimeGraphicsCallbackQueue {
    pub fn upgrade(&self) -> Option<RuntimeGraphicsCallbackQueue> {
        self.0.upgrade().map(RuntimeGraphicsCallbackQueue)
    }

    pub(crate) fn points_to(&self, queue: &RuntimeGraphicsCallbackQueue) -> bool {
        self.0
            .upgrade()
            .is_some_and(|owner| Rc::ptr_eq(&owner, &queue.0))
    }
}

pub struct GraphicsCallbackRegistration {
    owner: Weak<Inner>,
    id: u64,
    live: Arc<CallbackClaim>,
}

impl Drop for GraphicsCallbackRegistration {
    fn drop(&mut self) {
        // The source object is gone. A callback it is running keeps going.
        // Deleting the source revokes its ingress first with the source's
        // Interruptible; this later retirement leaves that value in place.
        self.live.retire_for_source_deletion(true);
        if let Some(owner) = self.owner.upgrade() {
            signal_waiters(&owner.wait_wake);
            let removed = { owner.registrations.borrow_mut().remove(&self.id) };
            // Callback/context destructors may reenter this session queue.
            drop(removed);
        }
    }
}

impl RuntimeGraphicsCallbackQueue {
    /// Borrow one pending FIFO ticket without releasing its host capacity.
    fn next_envelope(&self, _wait_override: bool) -> Option<Arc<Envelope>> {
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        if let Some(envelope) = self.take_unblocked_deferred(_wait_override) {
            return Some(envelope);
        }
        match self.0.receiver.borrow().try_recv() {
            Ok(envelope) => Some(Arc::new(envelope)),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }

    pub(crate) fn has_active_callback(&self) -> bool {
        !self.0.active.borrow().is_empty()
    }

    pub(crate) fn belongs_to(&self, selected: RuntimeContextLocalId) -> bool {
        self.0.owner == Some(selected) && !self.0.closed.load(Ordering::Acquire)
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) fn selected_owner(&self) -> Option<RuntimeContextLocalId> {
        self.0.owner
    }

    fn require_registration_admission(&self) -> Result<(), RuntimeError> {
        let (message, identifier) = if self.is_closed() {
            (
                "graphics callback session has retired",
                "RunMat:graphics:CallbackSessionRetired",
            )
        } else if self.0.quarantined.load(Ordering::Acquire) {
            (
                "graphics callback session has an indeterminate invocation",
                "RunMat:graphics:CallbackIndeterminate",
            )
        } else {
            return Ok(());
        };
        Err(build_runtime_error(message)
            .with_identifier(identifier)
            .build())
    }

    pub fn downgrade(&self) -> WeakRuntimeGraphicsCallbackQueue {
        WeakRuntimeGraphicsCallbackQueue(Rc::downgrade(&self.0))
    }

    #[cfg(any(
        all(test, feature = "plot-core"),
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
    pub(crate) fn host_admission_token(&self) -> Arc<AtomicBool> {
        self.0.closed.clone()
    }

    pub fn new_for_selected(
        selected: &RuntimeContext,
        maximum_pending_events: NonZeroUsize,
        maximum_registrations: NonZeroUsize,
    ) -> Self {
        Self::new_with_owner(
            Some(selected.local_identity()),
            maximum_pending_events,
            maximum_registrations,
        )
    }

    #[cfg(test)]
    pub fn new(maximum_pending_events: NonZeroUsize, maximum_registrations: NonZeroUsize) -> Self {
        Self::new_with_owner(None, maximum_pending_events, maximum_registrations)
    }

    fn new_with_owner(
        owner: Option<RuntimeContextLocalId>,
        maximum_pending_events: NonZeroUsize,
        maximum_registrations: NonZeroUsize,
    ) -> Self {
        let (sender, receiver) = mpsc::sync_channel(maximum_pending_events.get());
        Self(Rc::new(Inner {
            owner,
            receiver: RefCell::new(receiver),
            sender,
            pending: Arc::new(PendingCapacity {
                count: AtomicUsize::new(0),
                maximum: maximum_pending_events.get(),
            }),
            closed: Arc::new(AtomicBool::new(false)),
            quarantined: Arc::new(AtomicBool::new(false)),
            admission_wake: Arc::new(Notify::new()),
            wait_wake: Arc::new(Notify::new()),
            registrations: RefCell::new(HashMap::new()),
            property_registrations: RefCell::new(Vec::new()),
            maximum_registrations,
            next_registration: Cell::new(1),
            driving: Cell::new(false),
            #[cfg(any(test, all(feature = "plot-web", target_arch = "wasm32")))]
            active_host_input: RefCell::new(None),
            draining: Cell::new(false),
            in_flight: RefCell::new(None),
            next_frame_id: Cell::new(1),
            active: RefCell::new(Vec::new()),
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            deferred: RefCell::new(std::collections::VecDeque::new()),
        }))
    }

    #[cfg(test)]
    pub fn register(
        &self,
        selected: RuntimeContext,
        figure: u32,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsCallbackHandler>,
    ) -> Result<(GraphicsCallbackRegistration, GraphicsCallbackIngress), RuntimeError> {
        let responder: Rc<GraphicsCallbackResponder> = Rc::new(move |event| {
            let future = callback(event);
            Box::pin(async move { future.await.map(|()| GraphicsCallbackResult::Completed) })
        });
        self.register_inner(selected, figure, kind, None, responder)
    }

    #[cfg(test)]
    pub fn register_response(
        &self,
        selected: RuntimeContext,
        figure: u32,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsCallbackResponder>,
    ) -> Result<(GraphicsCallbackRegistration, GraphicsCallbackIngress), RuntimeError> {
        self.register_inner(selected, figure, kind, None, callback)
    }

    /// Admit a production callback only for an exact live Figure lease and
    /// the selected session's own callback queue. The shared plot registry
    /// may be used by other sessions, but their callable roots may not be
    /// installed through this queue's selected execution context.
    pub fn register_graphics_response(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsCallbackResponder>,
    ) -> Result<(GraphicsCallbackRegistration, GraphicsCallbackIngress), RuntimeError> {
        if kind.requires_bound_scene() {
            return Err(build_runtime_error(
                "selected child callbacks require an exact scene payload",
            )
            .with_identifier("RunMat:graphics:CallbackSource")
            .build());
        }
        let figure = self.validate_graphics_source(&selected, &receiver, kind)?;
        self.register_inner(selected, figure, kind, Some(receiver), callback)
    }

    fn validate_graphics_source(
        &self,
        selected: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
    ) -> Result<u32, RuntimeError> {
        self.require_registration_admission()?;
        let figure = match receiver.kind() {
            GraphicsReceiverKind::Figure { figure } if !kind.requires_bound_scene() => figure,
            #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
            GraphicsReceiverKind::Figure { figure }
                if kind == GraphicsCallbackKind::NativeFigureClose
                    && crate::builtins::plotting::state::app_menu::owns_native_figure_close(
                        selected, receiver,
                    ) =>
            {
                figure
            }
            #[cfg(feature = "plot-core")]
            GraphicsReceiverKind::AppControl { figure, .. }
                if kind.is_app_control()
                    && crate::builtins::plotting::state::app_control::owns_action(
                        selected, receiver, kind,
                    ) =>
            {
                figure
            }
            #[cfg(feature = "plot-core")]
            GraphicsReceiverKind::Axes { figure, .. }
                if kind == GraphicsCallbackKind::AxesButtonDown
                    && crate::builtins::plotting::state::axes_language::owned_by(
                        selected, receiver,
                    ) =>
            {
                figure
            }
            #[cfg(feature = "plot-core")]
            GraphicsReceiverKind::Menu
                if kind.requires_presented_menu()
                    && crate::builtins::plotting::state::app_menu::owns_action(
                        selected, receiver, kind,
                    ) =>
            {
                receiver.menu_figure().ok_or_else(|| {
                    build_runtime_error("graphics callback source is retired")
                        .with_identifier("RunMat:graphics:CallbackSourceRetired")
                        .build()
                })?
            }
            _ => {
                return Err(build_runtime_error(
                    "graphics callback role does not match its live source",
                )
                .with_identifier("RunMat:graphics:CallbackSource")
                .build())
            }
        };
        if !crate::plotting_hooks::graphics_receiver_valid(receiver) {
            return Err(build_runtime_error("graphics callback source is retired")
                .with_identifier("RunMat:graphics:CallbackSourceRetired")
                .build());
        }
        if self.0.owner != Some(selected.local_identity())
            || !selected
                .service_ports()
                .graphics_callback_queue()
                .is_some_and(|queue| queue.points_to(self))
        {
            return Err(build_runtime_error(
                "graphics callback selected context does not own this queue",
            )
            .with_identifier("RunMat:graphics:CallbackSessionMismatch")
            .build());
        }
        Ok(figure)
    }

    #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
    pub(crate) fn register_native_figure_close(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        callback: Rc<GraphicsSelectedBoundCallbackResponder>,
    ) -> Result<(GraphicsCallbackRegistration, GraphicsCallbackIngress), RuntimeError> {
        let kind = GraphicsCallbackKind::NativeFigureClose;
        let figure = self.validate_graphics_source(&selected, &receiver, kind)?;
        self.register_inner(
            selected,
            figure,
            kind,
            Some(receiver),
            RegisteredCallback::Bound(callback),
        )
    }

    /// Replace exactly one live Figure property registration. The queue's
    /// bounded slot remains owned by the session; no old ingress can dispatch
    /// the replacement because queued envelopes carry the old claim identity.
    pub fn replace_graphics_property_response(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsCallbackResponder>,
    ) -> Result<GraphicsCallbackIngress, RuntimeError> {
        self.replace_property(
            selected,
            receiver,
            kind,
            RegisteredCallback::Metadata(callback),
        )
    }

    pub fn replace_graphics_bound_property_response(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsBoundCallbackResponder>,
    ) -> Result<GraphicsCallbackIngress, RuntimeError> {
        self.replace_selected_graphics_bound_property_response(
            selected,
            receiver,
            kind,
            Rc::new(move |_, event, payload| callback(event, payload)),
        )
    }

    pub fn replace_selected_graphics_bound_property_response(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsSelectedBoundCallbackResponder>,
    ) -> Result<GraphicsCallbackIngress, RuntimeError> {
        self.replace_property(
            selected,
            receiver,
            kind,
            RegisteredCallback::Bound(callback),
        )
    }

    fn replace_property(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: RegisteredCallback,
    ) -> Result<GraphicsCallbackIngress, RuntimeError> {
        self.replace_property_transaction(selected, receiver, kind, callback, Ok)
    }

    /// The sealed publisher may only replace the prepared Figure property slot.
    /// It cannot await, invoke user code, or touch this queue.
    #[cfg(feature = "plot-core")]
    pub(crate) fn replace_selected_property_transaction<T>(
        &self,
        selected: RuntimeContext,
        receiver: GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
        callback: Rc<GraphicsSelectedBoundCallbackResponder>,
        publish: impl FnOnce(GraphicsCallbackIngress) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        self.replace_property_transaction(
            selected,
            receiver,
            kind,
            RegisteredCallback::Bound(callback),
            publish,
        )
    }

    /// Clearing a property revokes its exact claim and releases callable roots
    /// without affecting a different Figure whose number was later reused.
    pub fn clear_graphics_property_response(
        &self,
        receiver: &GraphicsReceiverRef,
        kind: GraphicsCallbackKind,
    ) -> bool {
        let old = {
            let mut properties = self.0.property_registrations.borrow_mut();
            properties
                .iter()
                .position(|property| {
                    property.kind == kind && property.receiver.shares_lease(receiver)
                })
                .map(|index| properties.swap_remove(index))
        };
        old.is_some()
    }

    /// A global Figure can retire without borrowing a session-local queue.
    /// The next session-lane admission/drain releases those exact old roots;
    /// a reused numeric figure never inherits their registration slot.
    fn prune_retired_graphics_properties(&self) {
        let candidates = {
            let properties = self.0.property_registrations.borrow();
            properties
                .iter()
                .map(|property| {
                    (
                        property.receiver.clone(),
                        property.kind,
                        property.owner.live.is_live(),
                    )
                })
                .collect::<Vec<_>>()
        };
        for (receiver, kind, live) in candidates {
            if !live || !crate::plotting_hooks::graphics_receiver_valid(&receiver) {
                self.clear_graphics_property_response(&receiver, kind);
            }
        }
    }

    fn register_inner(
        &self,
        selected: RuntimeContext,
        figure: u32,
        kind: GraphicsCallbackKind,
        receiver: Option<GraphicsReceiverRef>,
        callback: impl Into<RegisteredCallback>,
    ) -> Result<(GraphicsCallbackRegistration, GraphicsCallbackIngress), RuntimeError> {
        let callback = callback.into();
        let representation = callback.representation();
        let menu = receiver
            .as_ref()
            .filter(|receiver| receiver.kind() == GraphicsReceiverKind::Menu)
            .cloned();
        self.require_registration_admission()?;
        if self.0.registrations.borrow().len() >= self.0.maximum_registrations.get() {
            return Err(
                build_runtime_error("graphics callback registration capacity exhausted")
                    .with_identifier("RunMat:graphics:CallbackRegistrationCapacity")
                    .build(),
            );
        }
        let id = self.0.next_registration.get();
        let next = id.checked_add(1).ok_or_else(|| {
            build_runtime_error("graphics callback identity space exhausted")
                .with_identifier("RunMat:graphics:CallbackIdentityExhausted")
                .build()
        })?;
        self.0.next_registration.set(next);
        let live = Arc::new(CallbackClaim::default());
        #[cfg(feature = "plot-core")]
        let editor_receiver = receiver.as_ref().filter(|_| kind.is_app_editor()).cloned();
        self.0.registrations.borrow_mut().insert(
            id,
            Registration {
                // Registration-time command accounting must not be replayed
                // by an unrelated host gesture or a later drain command.
                selected: selected
                    .with_cleanup_command_origin(None)
                    .with_graphics_callback_mutation(None),
                callback,
                figure,
                kind,
                receiver,
                live: live.clone(),
            },
        );
        Ok((
            GraphicsCallbackRegistration {
                owner: Rc::downgrade(&self.0),
                id,
                live: live.clone(),
            },
            GraphicsCallbackIngress {
                representation,
                registration: id,
                figure,
                menu,
                kind,
                #[cfg(feature = "plot-core")]
                editor_receiver,
                #[cfg(feature = "plot-core")]
                editor_final_draft: None,
                live,
                closed: Arc::clone(&self.0.closed),
                quarantined: Arc::clone(&self.0.quarantined),
                sender: self.0.sender.clone(),
                pending: Arc::clone(&self.0.pending),
                admission_wake: Arc::clone(&self.0.admission_wake),
                wait_wake: Arc::clone(&self.0.wait_wake),
            },
        ))
    }

    /// `nocallbacks`/`update` leave received ingress queued.
    /// A later Process drains all work admitted before its terminal empty check,
    /// including callbacks added by another callback. The host must order its
    /// frame receipt after all input events that the flush promises to drain.
    pub fn defer(&self) {}

    pub async fn process(&self) -> Result<(), RuntimeError> {
        self.process_classified()
            .await
            .map_err(GraphicsCallbackDriveError::into_runtime_error)
    }

    pub(crate) async fn process_classified(&self) -> Result<(), GraphicsCallbackDriveError> {
        let mut drain = self.begin_drain()?;
        while drain.dispatch_one().await? == DispatchStep::Settled {}
        Ok(())
    }

    fn begin_drain(&self) -> Result<CallbackDrain<'_>, GraphicsCallbackDriveError> {
        if self.is_closed() {
            return Err(build_runtime_error("graphics callback session has retired")
                .with_identifier("RunMat:graphics:CallbackSessionRetired")
                .build()
                .into());
        }
        if self.0.draining.replace(true) {
            return Err(
                build_runtime_error("graphics callback queue is already draining")
                    .with_identifier("RunMat:graphics:CallbackDrainReentrant")
                    .build()
                    .into(),
            );
        }
        let drain = CallbackDrain { queue: self };
        self.prune_retired_graphics_properties();
        Ok(drain)
    }

    fn callback_scope_live(
        &self,
        selected: &RuntimeContext,
        claim: &CallbackClaim,
        receiver: Option<&GraphicsReceiverRef>,
    ) -> bool {
        !self.is_closed()
            && !selected.is_cancelled()
            && claim.is_live()
            && receiver.is_none_or(crate::plotting_hooks::graphics_receiver_valid)
    }
}

struct CallbackDrain<'a> {
    queue: &'a RuntimeGraphicsCallbackQueue,
}

impl Drop for CallbackDrain<'_> {
    fn drop(&mut self) {
        self.queue.0.draining.set(false);
    }
}

/// The invocation owns its envelope independently of the pre-invocation
/// FIFO head. Dropping it after effects may have begun cannot replay it.
struct ActiveCallbackGuard<'a> {
    owner: &'a Inner,
    id: CallbackFrameId,
    envelope: Arc<Envelope>,
    settled: bool,
}

impl Drop for ActiveCallbackGuard<'_> {
    fn drop(&mut self) {
        let active = self.owner.active.borrow_mut().pop();
        if self.owner.closed.load(Ordering::Acquire) {
            // Close already retired the original claims and host tickets.
            return;
        }
        debug_assert!(active.is_some_and(|frame| frame.id == self.id
            && frame
                .host_envelope()
                .is_some_and(|envelope| Arc::ptr_eq(envelope, &self.envelope))));
        if !self.settled {
            let mut head = self.owner.in_flight.borrow_mut();
            if matches!(head.as_ref(), Some(InFlight::Indeterminate(_))) {
                // Preserve the first unsettled effect and retire this other
                // started ticket. An error caught by the parent cannot replay either.
                drop(head);
                if let Some(reply) = &self.envelope.reply {
                    reply.close_started();
                }
                return;
            }
            let queued = head.replace(InFlight::Indeterminate(Arc::clone(&self.envelope)));
            drop(head);
            // No later request can pass an indeterminate head. Settle work
            // that never started, including any producer racing this fence.
            self.owner.quarantined.store(true, Ordering::Release);
            if let Some(InFlight::Ready(ready)) = queued {
                if let Some(reply) = &ready.reply {
                    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                }
            }
            loop {
                let received = { self.owner.receiver.borrow().try_recv() };
                let Ok(envelope) = received else { break };
                if let Some(reply) = &envelope.reply {
                    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchStep {
    Empty,
    Settled,
}

impl CallbackDrain<'_> {
    /// Settle at most one FIFO envelope, including a retired envelope. Keep
    /// the next envelope queued until the same exclusive drain asks for it.
    async fn dispatch_one(&mut self) -> Result<DispatchStep, GraphicsCallbackDriveError> {
        self.queue.dispatch_next(None, false, None).await
    }
}

impl RuntimeGraphicsCallbackQueue {
    fn issue_callback_frame_id(&self) -> Result<CallbackFrameId, RuntimeError> {
        let id = self.0.next_frame_id.get();
        let next = id.checked_add(1).ok_or_else(|| {
            build_runtime_error("the graphics callback frame identity space is exhausted")
                .with_identifier("RunMat:graphics:CallbackFrameCapacity")
                .build()
        })?;
        self.0.next_frame_id.set(next);
        Ok(CallbackFrameId(id))
    }

    fn dispatch_parent_selected(&self, parent: Option<CallbackFrameId>) -> bool {
        let frames = self.0.active.borrow();
        match (frames.last(), parent) {
            (None, None) => true,
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            (Some(frame), Some(parent)) => frame.id == parent && frame.accepts_nested_dispatch(),
            _ => false,
        }
    }

    async fn dispatch_next(
        &self,
        parent: Option<CallbackFrameId>,
        wait_override: bool,
        mut workspace: Option<&mut GraphicsCallbackWorkspaceHandoff<'_>>,
    ) -> Result<DispatchStep, GraphicsCallbackDriveError> {
        let queue = self;
        if queue.is_closed() {
            return Err(build_runtime_error("graphics callback session has retired")
                .with_identifier("RunMat:graphics:CallbackSessionRetired")
                .build()
                .into());
        }
        if !queue.dispatch_parent_selected(parent) {
            return Err(
                build_runtime_error("graphics callback frame is not selected")
                    .with_identifier("RunMat:graphics:CallbackFrameMismatch")
                    .build()
                    .into(),
            );
        }
        let current = queue.0.in_flight.borrow().clone();
        let envelope = match current {
            Some(InFlight::Indeterminate(envelope)) => {
                return Err(callback_indeterminate(&envelope).into());
            }
            Some(InFlight::Ready(envelope)) => envelope,
            None => {
                let Some(envelope) = queue.next_envelope(wait_override) else {
                    return Ok(DispatchStep::Empty);
                };
                *queue.0.in_flight.borrow_mut() = Some(InFlight::Ready(Arc::clone(&envelope)));
                envelope
            }
        };
        #[cfg(all(feature = "gui", feature = "app-ui", not(target_arch = "wasm32")))]
        if envelope.event.kind == GraphicsCallbackKind::NativeFigureClose {
            if let Some(parent) =
                parent.filter(|parent| queue.native_close_conflicts(*parent, &envelope))
            {
                if wait_override {
                    // An ordinary child may borrow that live scene in a nested
                    // wait. Physical retirement cannot hand it back.
                    if let Some(reply) = &envelope.reply {
                        reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                    }
                    envelope.pending.release();
                    *queue.0.in_flight.borrow_mut() = None;
                } else {
                    queue.defer_native_figure_close(parent, &envelope)?;
                }
                return Ok(DispatchStep::Settled);
            }
        }
        let selected = {
            let registrations = queue.0.registrations.borrow();
            registrations
                .get(&envelope.registration)
                .and_then(|registration| {
                    (registration
                        .receiver
                        .as_ref()
                        .filter(|receiver| receiver.kind() == GraphicsReceiverKind::Menu)
                        .map_or(registration.figure == envelope.event.figure, |receiver| {
                            receiver.menu_figure() == Some(envelope.event.figure)
                        })
                        && registration.kind == envelope.event.kind
                        && Arc::ptr_eq(&registration.live, &envelope.claim)
                        && registration.live.is_live())
                    .then_some(registration)
                    .filter(|registration| {
                        registration.receiver.as_ref().is_none_or(|receiver| {
                            crate::plotting_hooks::graphics_receiver_valid(receiver)
                        })
                    })
                    .map(|registration| {
                        (
                            registration.selected.clone(),
                            registration.callback.clone(),
                            Arc::clone(&registration.live),
                            registration.receiver.clone(),
                        )
                    })
                })
        };
        let Some((selected, callback, claim, receiver)) = selected else {
            // A retired registration cannot be resurrected by a late host
            // event, even when its numeric figure handle has been reused.
            if let Some(reply) = &envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
        };
        let selected = match envelope.reply.as_ref().and_then(|reply| reply.execution()) {
            Some(generation) => selected.with_cancellation_token(generation.clone()),
            None => selected,
        };
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        let selected = if let Some(parent) = parent {
            let frames = queue.0.active.borrow();
            let frame = frames.last().expect("validated parent frame");
            debug_assert_eq!(frame.id, parent);
            if !queue.belongs_to(selected.local_identity()) || selected.is_cancelled() {
                return Err(
                    build_runtime_error("nested graphics callback authority has retired")
                        .with_identifier("RunMat:graphics:CallbackFrameMismatch")
                        .build()
                        .into(),
                );
            }
            selected.with_cancellation_token(frame.cancellation.clone())
        } else {
            selected
        };
        if let Some(reply) = envelope.reply.as_ref() {
            if reply.execution().is_some_and(|token| token.is_cancelled()) {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            if reply.is_retired() {
                *queue.0.in_flight.borrow_mut() = None;
                return Ok(DispatchStep::Settled);
            }
        }
        let mut cooperation = selected.cpu_cooperation();
        cooperation
            .checkpoint(1)
            .await
            .map_err(crate::execution::ExecutionServiceError::into_runtime_error)?;
        let payload_valid = || match &callback {
            RegisteredCallback::Metadata(_) => envelope.payload.is_none(),
            RegisteredCallback::Bound(_) => receiver
                .as_ref()
                .zip(envelope.payload.as_ref())
                .is_some_and(|(receiver, payload)| {
                    crate::plotting_hooks::graphics_callback_payload_valid(
                        receiver,
                        envelope.event.kind,
                        payload,
                    )
                }),
        };
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        let nested_scene_admitted = || queue.nested_scene_admitted(parent, &envelope);
        #[cfg(not(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )))]
        let nested_scene_admitted = || parent.is_none();
        let input_live = || {
            #[cfg(feature = "plot-core")]
            if let Some(input) = &envelope.app_input {
                return input.is_live();
            }
            true
        };
        let event_is_current = || payload_valid() && nested_scene_admitted() && input_live();
        if !event_is_current() {
            if let Some(reply) = &envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
        }
        queue.0.active.borrow_mut().try_reserve(1).map_err(|_| {
            build_runtime_error("cannot reserve a graphics callback frame")
                .with_identifier("RunMat:graphics:CallbackFrameCapacity")
                .build()
        })?;
        let frame_id = queue.issue_callback_frame_id()?;
        if let Some(workspace) = &mut workspace {
            // The exact pending event passed selection and cooperation.
            // Publish the caller's admitted prefix before the first child.
            workspace.before_callback()?;
            if selected.is_cancelled() {
                return Err(crate::execution::ExecutionServiceError::Cancelled
                    .into_runtime_error_in_context(Some(&selected))
                    .into());
            }
            if queue.is_closed() || !queue.dispatch_parent_selected(parent) {
                return Err(
                    build_runtime_error("nested graphics callback authority has retired")
                        .with_identifier("RunMat:graphics:CallbackFrameMismatch")
                        .build()
                        .into(),
                );
            }
            // Canonical workspace publication can drop a retired owner.
            // Recheck the exact presentation before beginning any callback.
            if !event_is_current() {
                if let Some(reply) = &envelope.reply {
                    reply.reject_queued(GraphicsCallbackHostFailure::Retired);
                }
                *queue.0.in_flight.borrow_mut() = None;
                return Ok(DispatchStep::Settled);
            }
        }
        // The owner may replace or retire this registration while the
        // cooperation turn is pending. Starting an invocation and
        // retiring its claim have one atomic winner.
        let event = envelope.event;
        #[cfg(feature = "plot-core")]
        let can_close_own_figure = event.kind == GraphicsCallbackKind::NativeFigureClose
            || (parent.is_none()
                && matches!(
                    event.kind,
                    GraphicsCallbackKind::AppButtonPushed
                        | GraphicsCallbackKind::AppButtonValueChanged
                        | GraphicsCallbackKind::AppTabSelectionChanged
                        | GraphicsCallbackKind::AppControlButtonDown
                        | GraphicsCallbackKind::AppControlKeyPress
                        | GraphicsCallbackKind::AppControlKeyRelease
                        | GraphicsCallbackKind::AppPanelSizeChanged
                        | GraphicsCallbackKind::AppPanelResize
                        | GraphicsCallbackKind::AxesButtonDown
                ));
        let mutation = receiver
            .as_ref()
            .zip(envelope.payload.as_ref())
            .map(|(_, payload)| {
                GraphicsCallbackMutationScope::begin(
                    payload.figure_and_scene().0.clone(),
                    payload.figure_and_scene().1.clone(),
                    #[cfg(feature = "plot-core")]
                    can_close_own_figure.then(|| Arc::clone(&claim)),
                    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
                    envelope
                        .app_input
                        .as_ref()
                        .and_then(AppInput::opening_editor),
                    #[cfg(all(feature = "plot-core", any(test, feature = "app-ui")))]
                    if event.kind == GraphicsCallbackKind::ContextMenuOpening {
                        envelope
                            .app_input
                            .as_ref()
                            .and_then(AppInput::opening_popup)
                    } else {
                        None
                    },
                )
            });
        let Some(mut invocation) = claim.begin() else {
            if let Some(reply) = &envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
        };
        #[cfg(feature = "plot-core")]
        let input_started = envelope
            .app_input
            .as_ref()
            .is_none_or(AppInput::begin_dispatch);
        #[cfg(not(feature = "plot-core"))]
        let input_started = true;
        if !input_started {
            invocation.abort_before_invocation();
            if let Some(reply) = &envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
        }
        if let Some(reply) = envelope.reply.as_ref() {
            if !reply.begin() {
                invocation.abort_before_invocation();
                *queue.0.in_flight.borrow_mut() = None;
                return Ok(DispatchStep::Settled);
            }
        }
        let callback_selected = selected
            .clone()
            .with_graphics_callback_mutation(mutation.as_ref().map(|(scope, _)| scope.clone()));
        queue.0.active.borrow_mut().push(ActiveCallback {
            id: frame_id,
            source: CallbackFrameSource::Host(Arc::clone(&envelope)),
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            receiver: receiver.clone(),
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            mutation: mutation.as_ref().map(|(scope, _)| scope.clone()),
            #[cfg(any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32")
            ))]
            cancellation: callback_selected.cancellation(),
        });
        let mut active = ActiveCallbackGuard {
            owner: &queue.0,
            id: frame_id,
            envelope: Arc::clone(&envelope),
            settled: false,
        };
        *queue.0.in_flight.borrow_mut() = None;
        envelope.pending.release();
        let result = callback_selected
            .scope(async {
                match &callback {
                    RegisteredCallback::Metadata(callback) => callback(event).await,
                    RegisteredCallback::Bound(callback) => {
                        callback(
                            callback_selected.clone(),
                            event,
                            envelope
                                .payload
                                .as_ref()
                                .expect("bound payload admitted")
                                .clone(),
                        )
                        .await
                    }
                }
            })
            .await;
        let scope_final_scene = mutation
            .as_ref()
            .zip(receiver.as_ref())
            .zip(envelope.payload.as_ref())
            .and_then(|(((scope, _), _), payload)| {
                scope.final_scene(payload.figure_and_scene().0, payload.figure_and_scene().1)
            });
        let final_scene = scope_final_scene.clone().filter(|scene| {
            receiver
                .as_ref()
                .zip(envelope.payload.as_ref())
                .is_some_and(|(receiver, payload)| {
                    crate::plotting_hooks::graphics_callback_payload_valid_at_scene(
                        receiver,
                        envelope.event.kind,
                        payload,
                        scene,
                    )
                })
        });
        // A top-level app callback can close its own Figure. The registry
        // atomically retires its still-active claim before dropping the
        // control. A generic revoke or replacement is not proof of close.
        #[cfg(feature = "plot-core")]
        let closed_own_figure = can_close_own_figure
            && claim.selected_figure_closed()
            && mutation
                .as_ref()
                .zip(envelope.payload.as_ref())
                .is_some_and(|((scope, _), payload)| {
                    let (figure, original) = payload.figure_and_scene();
                    scope.committed_figure_retirement(figure, original)
                });
        #[cfg(not(feature = "plot-core"))]
        let closed_own_figure = false;
        // The callback deleted its own source (or a callback it admitted
        // did). Its payload no longer names a live object, but its scene
        // successors are still exact and it ran to completion.
        let deleted_own_source = claim.source_deleted_during_invocation()
            && envelope.event.kind != GraphicsCallbackKind::ContextMenuOpening
            && scope_final_scene.is_some();
        let authority_lost = callback.representation() == IngressRepresentation::Bound
            && (!(closed_own_figure
                || deleted_own_source
                || (final_scene.is_some() && claim.is_live()))
                || queue.is_closed()
                || selected.is_cancelled());
        let authority_lost = authority_lost
            || matches!(
                queue.0.in_flight.borrow().as_ref(),
                Some(InFlight::Indeterminate(_))
            );
        #[cfg(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        ))]
        let authority_lost = authority_lost
            || !queue.adopt_nested_scene(
                parent,
                &envelope,
                mutation.as_ref().map(|(scope, _)| scope),
            );
        if authority_lost {
            // Effects may already have occurred. Retire the ticket without
            // publishing success or replacing the callback's primary error.
            if let Some(reply) = &envelope.reply {
                reply.close_started();
            }
            return match result {
                Err(error) => Err(error.into()),
                Ok(_) => Err(build_runtime_error(
                    "graphics callback authority changed after invocation",
                )
                .with_identifier("RunMat:graphics:CallbackIndeterminate")
                .build()
                .into()),
            };
        }
        invocation.terminal();
        active.settled = true;
        drop(mutation);
        match result {
            Ok(value) => {
                let valid = matches!(
                    (envelope.event.kind, &value),
                    (
                        GraphicsCallbackKind::PanButtonDownFilter
                            | GraphicsCallbackKind::ZoomButtonDownFilter,
                        GraphicsCallbackResult::Suppress(_)
                    ) | (
                        GraphicsCallbackKind::DataCursorUpdate,
                        GraphicsCallbackResult::DataTipText(_)
                    ) | (
                        GraphicsCallbackKind::PanActionPre
                            | GraphicsCallbackKind::PanActionPost
                            | GraphicsCallbackKind::ZoomActionPre
                            | GraphicsCallbackKind::ZoomActionPost
                            | GraphicsCallbackKind::AppButtonPushed
                            | GraphicsCallbackKind::AppButtonValueChanged
                            | GraphicsCallbackKind::AppTabSelectionChanged
                            | GraphicsCallbackKind::AppControlButtonDown
                            | GraphicsCallbackKind::AppControlKeyPress
                            | GraphicsCallbackKind::AppControlKeyRelease
                            | GraphicsCallbackKind::AppPanelSizeChanged
                            | GraphicsCallbackKind::AppPanelResize
                            | GraphicsCallbackKind::AxesButtonDown
                            | GraphicsCallbackKind::FigureThemeChanged
                            | GraphicsCallbackKind::MenuSelected
                            | GraphicsCallbackKind::ContextMenuOpening
                            | GraphicsCallbackKind::NativeFigureClose,
                        GraphicsCallbackResult::Completed
                    ) | (
                        GraphicsCallbackKind::AppEditorInput | GraphicsCallbackKind::AppEditorDraft,
                        GraphicsCallbackResult::AppEditor(_)
                    )
                );
                if envelope.reply.is_some() && !valid {
                    if let Some(reply) = &envelope.reply {
                        reply.complete(Err(GraphicsCallbackHostFailure::InvalidResult));
                    }
                    let error = build_runtime_error(
                        "graphics callback returned a result incompatible with its event kind",
                    )
                    .with_identifier("RunMat:graphics:CallbackResult")
                    .build();
                    return Err(
                        if queue.callback_scope_live(&selected, &claim, receiver.as_ref()) {
                            GraphicsCallbackDriveError::Callback(error)
                        } else {
                            GraphicsCallbackDriveError::Service(error)
                        },
                    );
                }
                if let Some(reply) = &envelope.reply {
                    let value = if event.kind == GraphicsCallbackKind::ContextMenuOpening {
                        GraphicsCallbackResult::ContextMenuOpened(
                            final_scene.expect("bound opening passed its final scene checks"),
                        )
                    } else {
                        value
                    };
                    reply.complete(Ok(value));
                }
            }
            Err(error) => {
                if let Some(reply) = &envelope.reply {
                    reply.complete(Err(GraphicsCallbackHostFailure::CallbackFailed));
                }
                let local = error.failure_origin()
                    == crate::runtime_error::RuntimeFailureOrigin::LanguageEvaluation
                    && if closed_own_figure || claim.source_deleted_during_invocation() {
                        !queue.is_closed() && !selected.is_cancelled()
                    } else {
                        queue.callback_scope_live(&selected, &claim, receiver.as_ref())
                    };
                return Err(if local {
                    GraphicsCallbackDriveError::Callback(error)
                } else {
                    GraphicsCallbackDriveError::Service(error)
                });
            }
        }
        Ok(DispatchStep::Settled)
    }
}

#[cfg(test)]
#[path = "graphics_callbacks/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "graphics_callbacks/profiling_tests.rs"]
mod profiling_tests;

#[cfg(all(test, feature = "plot-core"))]
#[path = "graphics_callbacks/mutation_tests.rs"]
mod mutation_tests;
