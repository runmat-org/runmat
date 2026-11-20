//! Session-local graphics callback ingress and ordered drain.
//!
//! GUI/browser producers receive only a `Send` selection port. Callable values,
//! selected invocation context, and workspaces remain on the session lane.
//! The Core session must own this queue strongly; an installed presentation
//! service may refer to it only weakly, because registrations retain selected
//! contexts whose service ports can point back to presentation.

use super::{RuntimeContext, RuntimeContextLocalId, RuntimeServiceFuture};
use crate::{build_runtime_error, RuntimeError};
pub use runmat_value::GraphicsCallbackIngressFailure;
pub use runmat_value::GraphicsCallbackRolePayload;
pub use runmat_value::{GraphicsCallbackKind, GraphicsCallbackResult};
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, Ordering};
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
#[path = "graphics_callbacks/retirement.rs"]
mod retirement;
#[path = "graphics_callbacks/wake.rs"]
mod wake;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
#[path = "graphics_callbacks/suspension.rs"]
mod suspension;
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
    registration: u64,
    /// An ID may be reused by a property replacement. Old queued gestures
    /// must never execute the new callable at that same registration slot.
    claim: Arc<CallbackClaim>,
    event: GraphicsCallbackHostEvent,
    payload: Option<GraphicsCallbackRolePayload>,
    reply: Option<Arc<HostReply>>,
    #[cfg(feature = "plot-core")]
    app_gesture: Option<runmat_plot::plots::app_geometry::AppControlGesture>,
}

/// This is the sole part that may cross the GUI/worker boundary.
#[derive(Clone)]
pub struct GraphicsCallbackIngress {
    representation: IngressRepresentation,
    registration: u64,
    figure: u32,
    kind: GraphicsCallbackKind,
    live: Arc<CallbackClaim>,
    closed: Arc<AtomicBool>,
    sender: SyncSender<Envelope>,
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

impl GraphicsCallbackIngress {
    pub fn figure(&self) -> u32 {
        self.figure
    }

    pub fn kind(&self) -> GraphicsCallbackKind {
        self.kind
    }

    pub fn revoke(&self) -> GraphicsCallbackDisposition {
        let disposition = self.live.retire();
        signal_waiters(&self.wait_wake);
        disposition
    }

    pub fn is_live(&self) -> bool {
        !self.closed.load(Ordering::Acquire) && self.live.is_live()
    }

    /// Never block a GUI/DOM event lane. Full is a typed backpressure result;
    /// the host must retain or report this event, never silently discard it.
    pub fn send(
        &self,
        event: GraphicsCallbackHostEvent,
    ) -> Result<(), GraphicsCallbackIngressError> {
        if self.representation != IngressRepresentation::Metadata {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if event.figure != self.figure || event.kind != self.kind {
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
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload: None,
                reply: None,
                #[cfg(feature = "plot-core")]
                app_gesture: None,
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
        // A concurrent host admission can race session close between the
        // first liveness check and try_send. Closed queues never execute it.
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
        self.request_inner(event, None)
    }

    pub fn request_bound(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        if !payload.matches_role(event.kind) {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        self.request_inner(event, Some(payload))
    }

    /// Admit one real app-surface gesture to the existing bounded queue.
    /// Admission is a transport result, never an application receipt.
    #[cfg(feature = "plot-core")]
    pub fn send_app_gesture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        gesture: runmat_plot::plots::app_geometry::AppControlGesture,
        host_queue: &Arc<AtomicBool>,
    ) -> Result<(), GraphicsCallbackIngressError> {
        self.enqueue_app_gesture(event, payload, gesture, host_queue, None)
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub(crate) fn request_app_gesture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        gesture: runmat_plot::plots::app_geometry::AppControlGesture,
        host_queue: &Arc<AtomicBool>,
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        let (reply, ticket) = HostReply::new();
        self.enqueue_app_gesture(event, payload, gesture, host_queue, Some(reply))?;
        Ok(ticket)
    }

    #[cfg(feature = "plot-core")]
    fn enqueue_app_gesture(
        &self,
        event: GraphicsCallbackHostEvent,
        payload: GraphicsCallbackRolePayload,
        gesture: runmat_plot::plots::app_geometry::AppControlGesture,
        host_queue: &Arc<AtomicBool>,
        reply: Option<Arc<HostReply>>,
    ) -> Result<(), GraphicsCallbackIngressError> {
        let fail = |failure| GraphicsCallbackIngressError { event, failure };
        let (figure, scene) = payload.figure_and_scene();
        if self.representation != IngressRepresentation::Bound
            || !Arc::ptr_eq(&self.closed, host_queue)
            || event.figure != self.figure
            || event.kind != self.kind
            || !payload.matches_role(event.kind)
            || !gesture.figure().shares_lease(figure)
            || !gesture.scene().shares_lease(scene)
        {
            return Err(fail(GraphicsCallbackIngressFailure::MismatchedScope));
        }
        if !self.is_live() || !gesture.is_live() {
            return Err(fail(GraphicsCallbackIngressFailure::Retired));
        }
        self.sender
            .try_send(Envelope {
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload: Some(payload),
                reply: reply.clone(),
                app_gesture: Some(gesture.clone()),
            })
            .map_err(|error| match error {
                TrySendError::Full(_) => fail(GraphicsCallbackIngressFailure::Full),
                TrySendError::Disconnected(_) => fail(GraphicsCallbackIngressFailure::Closed),
            })?;
        let retired = !self.is_live() || !gesture.is_live();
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
    ) -> Result<GraphicsCallbackHostTicket, GraphicsCallbackIngressError> {
        if (self.representation == IngressRepresentation::Bound) != payload.is_some() {
            return Err(GraphicsCallbackIngressError {
                event,
                failure: GraphicsCallbackIngressFailure::MismatchedScope,
            });
        }
        if event.figure != self.figure || event.kind != self.kind {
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
        let (reply, ticket) = HostReply::new();
        self.sender
            .try_send(Envelope {
                registration: self.registration,
                claim: Arc::clone(&self.live),
                event,
                payload,
                reply: Some(Arc::clone(&reply)),
                #[cfg(feature = "plot-core")]
                app_gesture: None,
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

struct ActiveCallback {
    envelope: Arc<Envelope>,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    mutation: Option<GraphicsCallbackMutationScope>,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    cancellation: runmat_execution::cancellation::CancellationToken,
}

struct Inner {
    owner: Option<RuntimeContextLocalId>,
    receiver: RefCell<Receiver<Envelope>>,
    sender: SyncSender<Envelope>,
    closed: Arc<AtomicBool>,
    admission_wake: Arc<Notify>,
    wait_wake: Arc<Notify>,
    registrations: RefCell<HashMap<u64, Registration>>,
    /// The session queue, not a process-global scene or a RuntimeContext
    /// service port, owns the selected callable's registration lifetime.
    property_registrations: RefCell<Vec<PropertyRegistration>>,
    maximum_registrations: NonZeroUsize,
    next_registration: Cell<u64>,
    driving: Cell<bool>,
    draining: Cell<bool>,
    in_flight: RefCell<Option<InFlight>>,
    active: RefCell<Vec<ActiveCallback>>,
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
        self.live.retire();
        if let Some(owner) = self.owner.upgrade() {
            signal_waiters(&owner.wait_wake);
            let removed = { owner.registrations.borrow_mut().remove(&self.id) };
            // Callback/context destructors may reenter this session queue.
            drop(removed);
        }
    }
}

impl RuntimeGraphicsCallbackQueue {
    pub(crate) fn has_active_callback(&self) -> bool {
        !self.0.active.borrow().is_empty()
    }

    pub(crate) fn belongs_to(&self, selected: RuntimeContextLocalId) -> bool {
        self.0.owner == Some(selected) && !self.0.closed.load(Ordering::Acquire)
    }

    pub fn downgrade(&self) -> WeakRuntimeGraphicsCallbackQueue {
        WeakRuntimeGraphicsCallbackQueue(Rc::downgrade(&self.0))
    }

    #[cfg(any(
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
            closed: Arc::new(AtomicBool::new(false)),
            admission_wake: Arc::new(Notify::new()),
            wait_wake: Arc::new(Notify::new()),
            registrations: RefCell::new(HashMap::new()),
            property_registrations: RefCell::new(Vec::new()),
            maximum_registrations,
            next_registration: Cell::new(1),
            driving: Cell::new(false),
            draining: Cell::new(false),
            in_flight: RefCell::new(None),
            active: RefCell::new(Vec::new()),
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
        if kind.is_app_control() {
            return Err(build_runtime_error(
                "app control callbacks require an exact scene payload",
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
        if self.is_closed() {
            return Err(build_runtime_error("graphics callback session has retired")
                .with_identifier("RunMat:graphics:CallbackSessionRetired")
                .build());
        }
        let figure = match receiver.kind() {
            GraphicsReceiverKind::Figure { figure } if !kind.is_app_control() => figure,
            #[cfg(feature = "plot-core")]
            GraphicsReceiverKind::AppControl { figure, .. }
                if kind.is_app_control()
                    && crate::builtins::plotting::state::app_control::owns_action(
                        selected, receiver, kind,
                    ) =>
            {
                figure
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
        if self.is_closed() {
            return Err(build_runtime_error("graphics callback session has retired")
                .with_identifier("RunMat:graphics:CallbackSessionRetired")
                .build());
        }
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
                kind,
                live,
                closed: Arc::clone(&self.0.closed),
                sender: self.0.sender.clone(),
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
        debug_assert!(active.is_some_and(|frame| Arc::ptr_eq(&frame.envelope, &self.envelope)));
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
            if let Some(InFlight::Ready(ready)) = queued {
                if let Some(reply) = &ready.reply {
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
        self.queue.dispatch_next(None).await
    }
}

impl RuntimeGraphicsCallbackQueue {
    async fn dispatch_next(
        &self,
        parent: Option<&Arc<Envelope>>,
    ) -> Result<DispatchStep, GraphicsCallbackDriveError> {
        let queue = self;
        if queue.is_closed() {
            return Err(build_runtime_error("graphics callback session has retired")
                .with_identifier("RunMat:graphics:CallbackSessionRetired")
                .build()
                .into());
        }
        {
            let frames = queue.0.active.borrow();
            match (frames.last(), parent) {
                (None, None) => {}
                #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
                (Some(frame), Some(parent))
                    if Arc::ptr_eq(&frame.envelope, parent)
                        && frame
                            .mutation
                            .as_ref()
                            .is_some_and(GraphicsCallbackMutationScope::is_suspended) => {}
                _ => {
                    return Err(
                        build_runtime_error("graphics callback frame is not selected")
                            .with_identifier("RunMat:graphics:CallbackFrameMismatch")
                            .build()
                            .into(),
                    );
                }
            }
        }
        let current = queue.0.in_flight.borrow().clone();
        let envelope = match current {
            Some(InFlight::Indeterminate(envelope)) => {
                return Err(build_runtime_error(format!(
                    "graphics callback may have run before drain abandonment (registration {}, figure {}, kind {:?})",
                    envelope.registration, envelope.event.figure, envelope.event.kind
                ))
                .with_identifier("RunMat:graphics:CallbackIndeterminate")
                .build().into());
            }
            Some(InFlight::Ready(envelope)) => envelope,
            None => {
                let received = queue.0.receiver.borrow().try_recv();
                match received {
                    Ok(envelope) => {
                        let envelope = Arc::new(envelope);
                        *queue.0.in_flight.borrow_mut() =
                            Some(InFlight::Ready(Arc::clone(&envelope)));
                        envelope
                    }
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => {
                        return Ok(DispatchStep::Empty)
                    }
                }
            }
        };
        let selected = {
            let registrations = queue.0.registrations.borrow();
            registrations
                .get(&envelope.registration)
                .and_then(|registration| {
                    (registration.figure == envelope.event.figure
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
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let selected = if let Some(parent) = parent {
            let frames = queue.0.active.borrow();
            let frame = frames.last().expect("validated parent frame");
            debug_assert!(Arc::ptr_eq(&frame.envelope, parent));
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
        if envelope
            .reply
            .as_ref()
            .is_some_and(|reply| reply.is_retired())
        {
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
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
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        let nested_scene_admitted = queue.nested_scene_admitted(parent, &envelope);
        #[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
        let nested_scene_admitted = parent.is_none();
        let gesture_live = || {
            #[cfg(feature = "plot-core")]
            if let Some(gesture) = &envelope.app_gesture {
                return gesture.is_live();
            }
            true
        };
        if !payload_valid() || !nested_scene_admitted || !gesture_live() {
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
        // The owner may replace or retire this registration while the
        // cooperation turn is pending. Starting an invocation and
        // retiring its claim have one atomic winner.
        let event = envelope.event;
        let mutation = receiver
            .as_ref()
            .zip(envelope.payload.as_ref())
            .map(|(_, payload)| {
                GraphicsCallbackMutationScope::begin(
                    payload.figure_and_scene().0.clone(),
                    payload.figure_and_scene().1.clone(),
                )
            });
        let Some(mut invocation) = claim.begin() else {
            if let Some(reply) = &envelope.reply {
                reply.reject_queued(GraphicsCallbackHostFailure::Retired);
            }
            *queue.0.in_flight.borrow_mut() = None;
            return Ok(DispatchStep::Settled);
        };
        if !gesture_live() {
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
            envelope: Arc::clone(&envelope),
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            mutation: mutation.as_ref().map(|(scope, _)| scope.clone()),
            #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
            cancellation: callback_selected.cancellation(),
        });
        let mut active = ActiveCallbackGuard {
            owner: &queue.0,
            envelope: Arc::clone(&envelope),
            settled: false,
        };
        *queue.0.in_flight.borrow_mut() = None;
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
        let payload_after_valid = mutation
            .as_ref()
            .zip(receiver.as_ref())
            .zip(envelope.payload.as_ref())
            .is_some_and(|(((scope, _), receiver), payload)| {
                scope
                    .final_scene(payload.figure_and_scene().0, payload.figure_and_scene().1)
                    .is_some_and(|scene| {
                        crate::plotting_hooks::graphics_callback_payload_valid_at_scene(
                            receiver,
                            envelope.event.kind,
                            payload,
                            &scene,
                        )
                    })
            });
        let authority_lost = callback.representation() == IngressRepresentation::Bound
            && (!payload_after_valid
                || !claim.is_live()
                || queue.is_closed()
                || selected.is_cancelled());
        let authority_lost = authority_lost
            || matches!(
                queue.0.in_flight.borrow().as_ref(),
                Some(InFlight::Indeterminate(_))
            );
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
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
                            | GraphicsCallbackKind::AppTabSelectionChanged,
                        GraphicsCallbackResult::Completed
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
                    reply.complete(Ok(value));
                }
            }
            Err(error) => {
                if let Some(reply) = &envelope.reply {
                    reply.complete(Err(GraphicsCallbackHostFailure::CallbackFailed));
                }
                let local = error.failure_origin()
                    == crate::runtime_error::RuntimeFailureOrigin::LanguageEvaluation
                    && queue.callback_scope_live(&selected, &claim, receiver.as_ref());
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
