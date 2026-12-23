use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use futures::channel::{mpsc as async_mpsc, oneshot};
use futures::FutureExt;
use runmat_mex::{
    MexAsyncHostServices, MexAsyncOperation, MexAsyncResult, MexAsyncResultHandle,
    MexBoundaryHostServices, MexDiagnostic, MexEngineCompletion, MexLoadError, MexModule,
    MexModuleRetirement, MexNativeInvocation, MxApiMode, MxArray, MxBoundaryInterface,
};

mod callback_tasks;
mod inbox;
use super::services::OriginMexBoundaryServices;
use callback_tasks::CallbackTasks;
use inbox::CallbackInbox;

#[derive(Debug, Clone, Copy)]
pub(super) struct NativeModuleMetadata {
    pub mode: MxApiMode,
    pub interface: MxBoundaryInterface,
}

#[derive(Debug)]
pub(super) enum NativeModuleLoadError {
    IsolatedHostRequired,
    Failed {
        message: String,
        dependency: Option<String>,
    },
}

impl std::fmt::Display for NativeModuleLoadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IsolatedHostRequired => formatter.write_str(
                "the MEX module already has an in-process owner and requires an isolated host",
            ),
            Self::Failed { message, .. } => formatter.write_str(message),
        }
    }
}

pub(super) struct NativeMexLane {
    commands: mpsc::Sender<NativeCommand>,
    callback_closer: async_mpsc::UnboundedSender<BoundaryEnvelope>,
    callbacks: CallbackInbox,
    services: RefCell<HashMap<u64, OriginServiceEntry>>,
    callback_tasks: CallbackTasks,
    next_service: Cell<u64>,
    callback_depth: Cell<usize>,
    abandoned: Cell<bool>,
    default_owner: NativeLaneOwner,
    session_owners: RefCell<Vec<NativeLaneOwner>>,
}

/// A host-session identity for service settlement on a shared native lane.
/// It does not own the lane or authorize another session's module lifecycle.
#[derive(Clone, Default)]
pub(super) struct NativeLaneOwner(Arc<AtomicBool>);

impl NativeLaneOwner {
    pub(super) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn is_live(&self) -> bool {
        !self.0.load(Ordering::Acquire)
    }

    fn retire(&self) {
        self.0.store(true, Ordering::Release);
    }
}

struct NativeLaneState {
    receiver: RefCell<mpsc::Receiver<NativeCommand>>,
    modules: RefCell<HashMap<PathBuf, OwnedNativeModule>>,
    callbacks: async_mpsc::UnboundedSender<BoundaryEnvelope>,
    command_depth: Cell<usize>,
    retirement_pending: Cell<bool>,
    retirement_pruning: Cell<bool>,
    stop_requested: Cell<bool>,
}

struct OwnedNativeModule {
    owner: NativeLaneOwner,
    module: Rc<MexModule>,
}

thread_local! {
    static CURRENT_NATIVE_LANE: RefCell<Option<Rc<NativeLaneState>>> = const { RefCell::new(None) };
}

struct OriginServiceEntry {
    owner: NativeLaneOwner,
    services: Rc<dyn OriginMexBoundaryServices>,
    invocation_active: bool,
    native_lease_active: bool,
    async_requests: usize,
    active_callbacks: usize,
}

enum NativeCommand {
    Load {
        owner: NativeLaneOwner,
        path: PathBuf,
        compatible_isolated: bool,
        response: oneshot::Sender<Result<NativeModuleMetadata, NativeModuleLoadError>>,
    },
    Invoke {
        owner: NativeLaneOwner,
        path: PathBuf,
        inputs: Vec<MxArray>,
        requested_outputs: usize,
        service_id: u64,
        response: oneshot::Sender<Result<MexNativeInvocation, MexLoadError>>,
    },
    Clear {
        owner: NativeLaneOwner,
        path: PathBuf,
        service_id: u64,
        response: oneshot::Sender<Result<bool, MexLoadError>>,
    },
    ShutdownModule {
        owner: NativeLaneOwner,
        path: PathBuf,
        service_id: u64,
        response: oneshot::Sender<Result<MexModuleRetirement, MexLoadError>>,
    },
    RetireOwner {
        owner: NativeLaneOwner,
    },
    Shutdown,
}

enum BoundaryEnvelope {
    Request {
        service_id: u64,
        request: Box<BoundaryRequest>,
    },
    AsyncStarted {
        service_id: u64,
    },
    AsyncFinished {
        service_id: u64,
    },
    ServiceFinished {
        service_id: u64,
    },
    InvocationFinished {
        service_id: u64,
    },
}

pub(super) enum BoundaryRequest {
    Eval {
        command: String,
        response: mpsc::SyncSender<Result<(), MexDiagnostic>>,
    },
    Call {
        function: String,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
        response: mpsc::SyncSender<Result<Vec<MxArray>, MexDiagnostic>>,
    },
    GetVariable {
        workspace: String,
        name: String,
        response: mpsc::SyncSender<Result<Option<MxArray>, MexDiagnostic>>,
    },
    PutVariable {
        workspace: String,
        name: String,
        value: MxArray,
        response: mpsc::SyncSender<Result<(), MexDiagnostic>>,
    },
    GetObjectProperty {
        object: MxArray,
        index: usize,
        name: String,
        response: mpsc::SyncSender<Result<MxArray, MexDiagnostic>>,
    },
    SetObjectProperty {
        object: MxArray,
        index: usize,
        name: String,
        value: MxArray,
        response: mpsc::SyncSender<Result<MxArray, MexDiagnostic>>,
    },
    Async {
        operation: MexAsyncOperation,
        result: Arc<NativeAsyncResult>,
    },
}

enum NativeAsyncState {
    Pending,
    Running,
    Cancelled,
    Complete(MexEngineCompletion<Vec<MxArray>>),
}

pub(super) struct NativeAsyncResult {
    state: Mutex<NativeAsyncState>,
    ready: Condvar,
    cancellation: runmat_execution::cancellation::CancellationSource,
    _origin: Arc<OriginServiceLease>,
}

struct OriginServiceLease {
    callbacks: async_mpsc::UnboundedSender<BoundaryEnvelope>,
    service_id: u64,
    owner: NativeLaneOwner,
}

impl Drop for OriginServiceLease {
    fn drop(&mut self) {
        let _ = self
            .callbacks
            .unbounded_send(BoundaryEnvelope::ServiceFinished {
                service_id: self.service_id,
            });
    }
}

impl NativeAsyncResult {
    fn pending(origin: Arc<OriginServiceLease>) -> Self {
        Self {
            state: Mutex::new(NativeAsyncState::Pending),
            ready: Condvar::new(),
            cancellation: runmat_execution::cancellation::CancellationSource::new(),
            _origin: origin,
        }
    }

    fn begin(&self) -> bool {
        let mut state = self.state.lock().expect("MEX async result is not poisoned");
        if matches!(*state, NativeAsyncState::Pending) {
            *state = NativeAsyncState::Running;
            true
        } else {
            false
        }
    }

    fn complete(&self, result: MexEngineCompletion<Vec<MxArray>>) {
        let mut state = self.state.lock().expect("MEX async result is not poisoned");
        if !matches!(*state, NativeAsyncState::Cancelled) {
            *state = NativeAsyncState::Complete(result);
        }
        self.ready.notify_all();
    }

    fn cancellation(&self) -> runmat_execution::cancellation::CancellationToken {
        self.cancellation.token()
    }
}

impl Drop for NativeAsyncResult {
    fn drop(&mut self) {
        let _ = self
            ._origin
            .callbacks
            .unbounded_send(BoundaryEnvelope::AsyncFinished {
                service_id: self._origin.service_id,
            });
    }
}

impl MexAsyncResult for NativeAsyncResult {
    fn cancel(&self, allow_interrupt: bool) -> bool {
        let requested = {
            let mut state = self.state.lock().expect("MEX async result is not poisoned");
            match *state {
                NativeAsyncState::Pending => {
                    *state = NativeAsyncState::Cancelled;
                    true
                }
                NativeAsyncState::Running if allow_interrupt => true,
                NativeAsyncState::Running
                | NativeAsyncState::Cancelled
                | NativeAsyncState::Complete(_) => false,
            }
        };
        if requested {
            self.cancellation
                .cancel(runmat_execution::CancellationReason::User);
            self.ready.notify_all();
        }
        requested
    }

    fn is_ready(&self) -> bool {
        !matches!(
            *self.state.lock().expect("MEX async result is not poisoned"),
            NativeAsyncState::Pending | NativeAsyncState::Running
        )
    }

    fn wait(&self, timeout: Option<Duration>) -> bool {
        let mut state = self.state.lock().expect("MEX async result is not poisoned");
        match timeout {
            None => {
                while matches!(
                    *state,
                    NativeAsyncState::Pending | NativeAsyncState::Running
                ) {
                    state = self
                        .ready
                        .wait(state)
                        .expect("MEX async result is not poisoned");
                }
            }
            Some(timeout) => {
                let deadline = Instant::now() + timeout;
                while matches!(
                    *state,
                    NativeAsyncState::Pending | NativeAsyncState::Running
                ) {
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        return false;
                    };
                    let (next, wait) = self
                        .ready
                        .wait_timeout(state, remaining)
                        .expect("MEX async result is not poisoned");
                    state = next;
                    if wait.timed_out()
                        && matches!(
                            *state,
                            NativeAsyncState::Pending | NativeAsyncState::Running
                        )
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn result(&self) -> MexEngineCompletion<Vec<MxArray>> {
        self.wait(None);
        match &*self.state.lock().expect("MEX async result is not poisoned") {
            NativeAsyncState::Complete(result) => result.clone(),
            NativeAsyncState::Cancelled => MexEngineCompletion::from_result(Err(MexDiagnostic {
                identifier: Some("RunMat:MEX:Cancelled".into()),
                message: "asynchronous MEX engine operation was cancelled".into(),
            })),
            NativeAsyncState::Pending | NativeAsyncState::Running => unreachable!(),
        }
    }
}

impl NativeMexLane {
    /// Only runtime sessions register here. The direct lane API's default
    /// owner remains outside this lease set and retains its old Drop behavior.
    pub(super) fn register_session_owner(
        &self,
        owner: &NativeLaneOwner,
    ) -> Result<(), MexLoadError> {
        if self.abandoned.get() || !owner.is_live() {
            return Err(MexLoadError::NativeLane(
                "the MEX native lane has retired".into(),
            ));
        }
        let mut owners = self.session_owners.borrow_mut();
        if !owners.iter().any(|registered| registered.same(owner)) {
            owners.push(owner.clone());
        }
        Ok(())
    }

    pub(super) fn retire_session_owner(&self, owner: &NativeLaneOwner) {
        let mut owners = self.session_owners.borrow_mut();
        let Some(index) = owners.iter().position(|registered| registered.same(owner)) else {
            return;
        };
        owner.retire();
        owners.swap_remove(index);
        let last = owners.is_empty();
        drop(owners);
        if self
            .commands
            .send(NativeCommand::RetireOwner {
                owner: owner.clone(),
            })
            .is_err()
        {
            self.force_abandon();
            return;
        }
        if last {
            self.force_abandon();
        }
    }

    pub(super) fn has_pending_services_for(&self, owner: &NativeLaneOwner) -> bool {
        self.services
            .borrow()
            .values()
            .any(|entry| entry.owner.same(owner))
    }

    pub(super) fn in_callback_for(&self, owner: &NativeLaneOwner) -> bool {
        self.callback_tasks.active_for(owner)
    }

    /// Revoke only this session's callbacks. A testing child may retire while
    /// its parent MEX is still waiting for the test result on this same lane.
    pub(super) fn force_abandon_for(&self, owner: &NativeLaneOwner) {
        self.callback_tasks.cancel_for(owner);
        self.services
            .borrow_mut()
            .retain(|_, entry| !entry.owner.same(owner));
        // Queued envelopes for the retired owner are rejected by the ordinary
        // missing-service path; the shared channel and other owners stay live.
    }

    /// Explicit host forced-disposal boundary. It must run even if an origin
    /// service's RuntimeContext keeps the MEX session Rc alive, so Drop alone
    /// is not an adequate revocation point.
    pub(super) fn force_abandon(&self) {
        if self.abandoned.replace(true) {
            return;
        }
        self.default_owner.retire();
        for owner in std::mem::take(&mut *self.session_owners.borrow_mut()) {
            owner.retire();
        }
        self.callback_closer.close_channel();
        let pending_services = self.services.borrow().len();
        self.callback_tasks.cancel_all();
        let mut rejected_requests = 0usize;
        for envelope in self.callbacks.close_and_drain() {
            if let BoundaryEnvelope::Request { request, .. } = envelope {
                reject_request(*request, "the originating MEX host was disposed");
                rejected_requests += 1;
            }
        }
        // An already-dispatched callback owns a cloned service Rc until it
        // returns. Clearing the table drops all other origin registrations.
        let retired_services = std::mem::take(&mut *self.services.borrow_mut());
        drop(retired_services);
        if pending_services != 0 || rejected_requests != 0 {
            tracing::warn!(
                pending_services,
                rejected_requests,
                "abandoned pending native MEX work during forced host disposal"
            );
        }
        let _ = self.commands.send(NativeCommand::Shutdown);
    }

    pub(super) fn spawn() -> Result<Self, String> {
        let (commands, receiver) = mpsc::channel();
        let (callback_sender, callbacks) = async_mpsc::unbounded();
        let callback_closer = callback_sender.clone();
        std::thread::Builder::new()
            .name("runmat-mex-native".into())
            .spawn(move || lane_main(receiver, callback_sender))
            .map_err(|error| format!("could not start the MEX native lane: {error}"))?;
        Ok(Self {
            commands,
            callback_closer,
            callbacks: CallbackInbox::new(callbacks),
            services: RefCell::new(HashMap::new()),
            callback_tasks: CallbackTasks::new(),
            next_service: Cell::new(1),
            callback_depth: Cell::new(0),
            abandoned: Cell::new(false),
            default_owner: NativeLaneOwner::default(),
            session_owners: RefCell::new(Vec::new()),
        })
    }

    #[cfg(test)]
    pub(super) async fn load(
        &self,
        path: &Path,
    ) -> Result<NativeModuleMetadata, NativeModuleLoadError> {
        self.load_with_policy_for(&self.default_owner, path, false)
            .await
    }

    pub(super) async fn load_with_policy(
        &self,
        path: &Path,
        compatible_isolated: bool,
    ) -> Result<NativeModuleMetadata, NativeModuleLoadError> {
        self.load_with_policy_for(&self.default_owner, path, compatible_isolated)
            .await
    }

    pub(super) async fn load_for(
        &self,
        owner: &NativeLaneOwner,
        path: &Path,
    ) -> Result<NativeModuleMetadata, NativeModuleLoadError> {
        self.load_with_policy_for(owner, path, false).await
    }

    async fn load_with_policy_for(
        &self,
        owner: &NativeLaneOwner,
        path: &Path,
        compatible_isolated: bool,
    ) -> Result<NativeModuleMetadata, NativeModuleLoadError> {
        if self.abandoned.get() {
            return Err(NativeModuleLoadError::Failed {
                message: "the originating MEX host was disposed".into(),
                dependency: None,
            });
        }
        let (response, receiver) = oneshot::channel();
        self.commands
            .send(NativeCommand::Load {
                owner: owner.clone(),
                path: path.to_path_buf(),
                compatible_isolated,
                response,
            })
            .map_err(|_| {
                self.force_abandon();
                NativeModuleLoadError::Failed {
                    message: "the MEX native lane stopped".into(),
                    dependency: None,
                }
            })?;
        receiver.await.map_err(|_| {
            self.force_abandon();
            NativeModuleLoadError::Failed {
                message: "the MEX native lane stopped while loading a module".into(),
                dependency: None,
            }
        })?
    }

    pub(super) async fn invoke(
        &self,
        path: &Path,
        inputs: Vec<MxArray>,
        requested_outputs: usize,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<MexNativeInvocation, MexLoadError> {
        self.invoke_for(
            &self.default_owner,
            path,
            inputs,
            requested_outputs,
            services,
        )
        .await
    }

    pub(super) async fn invoke_for(
        &self,
        owner: &NativeLaneOwner,
        path: &Path,
        inputs: Vec<MxArray>,
        requested_outputs: usize,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<MexNativeInvocation, MexLoadError> {
        if self.abandoned.get() {
            return Err(MexLoadError::NativeLane(
                "the originating MEX host was disposed".into(),
            ));
        }
        let service_id = self.register_services_for(owner, services)?;
        let (response, receiver) = oneshot::channel();
        self.commands
            .send(NativeCommand::Invoke {
                owner: owner.clone(),
                path: path.to_path_buf(),
                inputs,
                requested_outputs,
                service_id,
                response,
            })
            .map_err(|_| {
                self.force_abandon();
                MexLoadError::NativeLane("the MEX native lane stopped".into())
            })?;

        self.wait_with_callbacks(receiver, "invocation").await
    }

    pub(super) async fn clear(
        &self,
        path: &Path,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<bool, MexLoadError> {
        self.clear_for(&self.default_owner, path, services).await
    }

    pub(super) async fn clear_for(
        &self,
        owner: &NativeLaneOwner,
        path: &Path,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<bool, MexLoadError> {
        if self.abandoned.get() {
            return Err(MexLoadError::NativeLane(
                "the originating MEX host was disposed".into(),
            ));
        }
        let service_id = self.register_services_for(owner, services)?;
        let (response, receiver) = oneshot::channel();
        self.commands
            .send(NativeCommand::Clear {
                owner: owner.clone(),
                path: path.to_path_buf(),
                service_id,
                response,
            })
            .map_err(|_| {
                self.force_abandon();
                MexLoadError::NativeLane("the MEX native lane stopped".into())
            })?;
        self.wait_with_callbacks(receiver, "clear").await
    }

    pub(super) async fn shutdown_module(
        &self,
        path: &Path,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<MexModuleRetirement, MexLoadError> {
        self.shutdown_module_for(&self.default_owner, path, services)
            .await
    }

    pub(super) async fn shutdown_module_for(
        &self,
        owner: &NativeLaneOwner,
        path: &Path,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<MexModuleRetirement, MexLoadError> {
        if self.abandoned.get() {
            return Err(MexLoadError::NativeLane(
                "the originating MEX host was disposed".into(),
            ));
        }
        let service_id = self.register_services_for(owner, services)?;
        let (response, receiver) = oneshot::channel();
        self.commands
            .send(NativeCommand::ShutdownModule {
                owner: owner.clone(),
                path: path.to_path_buf(),
                service_id,
                response,
            })
            .map_err(|_| {
                self.force_abandon();
                MexLoadError::NativeLane("the MEX native lane stopped".into())
            })?;
        self.wait_with_callbacks(receiver, "shutdown").await
    }

    #[cfg(test)]
    fn register_services(
        &self,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<u64, MexLoadError> {
        self.register_services_for(&self.default_owner, services)
    }

    fn register_services_for(
        &self,
        owner: &NativeLaneOwner,
        services: Rc<dyn OriginMexBoundaryServices>,
    ) -> Result<u64, MexLoadError> {
        let id = self.next_service.get();
        let next = id.checked_add(1).ok_or_else(|| {
            MexLoadError::NativeLane("MEX origin service identity exhausted".into())
        })?;
        self.next_service.set(next);
        self.services.borrow_mut().insert(
            id,
            OriginServiceEntry {
                owner: owner.clone(),
                services,
                invocation_active: true,
                native_lease_active: true,
                async_requests: 0,
                active_callbacks: 0,
            },
        );
        Ok(id)
    }

    #[cfg(test)]
    pub(super) fn hold_test_services(&self, services: Rc<dyn OriginMexBoundaryServices>) {
        self.register_services(services)
            .expect("register test origin service");
    }

    async fn wait_with_callbacks<T>(
        &self,
        receiver: oneshot::Receiver<Result<T, MexLoadError>>,
        operation: &str,
    ) -> Result<T, MexLoadError> {
        enum WaitEvent<T> {
            Response(Result<Result<T, MexLoadError>, oneshot::Canceled>),
            Callback(Option<BoundaryEnvelope>),
            Task(u64),
        }

        let mut result = receiver.fuse();
        loop {
            let event = {
                let callback = self.callbacks.next().fuse();
                futures::pin_mut!(callback);
                let task = self
                    .callback_tasks
                    .next_completed(&self.callback_depth)
                    .fuse();
                futures::pin_mut!(task);
                futures::select! {
                    response = result => WaitEvent::Response(response),
                    envelope = callback => WaitEvent::Callback(envelope),
                    service_id = task => WaitEvent::Task(service_id),
                }
            };

            match event {
                WaitEvent::Response(response) => {
                    let response = response.map_err(|_| {
                        self.force_abandon();
                        MexLoadError::NativeLane(format!(
                            "the MEX native lane stopped during {operation}"
                        ))
                    })?;
                    self.drain_ready_callbacks();
                    return response;
                }
                WaitEvent::Callback(envelope) => {
                    let Some(envelope) = envelope else {
                        return result.await.map_err(|_| {
                            self.force_abandon();
                            MexLoadError::NativeLane(format!(
                                "the MEX native lane stopped during {operation}"
                            ))
                        })?;
                    };
                    // Dispatch only after the callback future has left scope and
                    // released the receiver lock. Host services may synchronously
                    // re-enter this lane and must be able to receive callbacks.
                    self.service_envelope(envelope);
                }
                WaitEvent::Task(service_id) => self.finish_callback_task(service_id),
            }
        }
    }

    pub(super) async fn service_background_once(&self) -> bool {
        enum BackgroundEvent {
            Envelope(Option<BoundaryEnvelope>),
            Task(u64),
        }
        let event = {
            let callback = self.callbacks.next().fuse();
            futures::pin_mut!(callback);
            let task = self
                .callback_tasks
                .next_completed(&self.callback_depth)
                .fuse();
            futures::pin_mut!(task);
            futures::select! {
                envelope = callback => BackgroundEvent::Envelope(envelope),
                service_id = task => BackgroundEvent::Task(service_id),
            }
        };
        match event {
            BackgroundEvent::Envelope(Some(envelope)) => {
                self.service_envelope(envelope);
                true
            }
            BackgroundEvent::Envelope(None) => false,
            BackgroundEvent::Task(service_id) => {
                self.finish_callback_task(service_id);
                true
            }
        }
    }

    /// Finish every already-submitted native command and outstanding callback
    /// lease before the origin session can retire its token-table roots.
    /// This remains necessary when the foreground future was cancelled after
    /// command submission. Calling it from within a callback would wait on
    /// the callback currently on the stack, so that phase is rejected.
    pub(super) async fn settle_pending_for(
        &self,
        owner: &NativeLaneOwner,
    ) -> Result<(), MexLoadError> {
        if self.in_callback_for(owner) {
            return Err(MexLoadError::ReentrantModule);
        }
        loop {
            if !self.has_pending_services_for(owner) {
                break;
            }
            if !self.service_background_once().await {
                return Err(MexLoadError::NativeLane(
                    "the MEX callback channel closed before operation retirement".into(),
                ));
            }
        }
        Ok(())
    }

    /// Reach native command completion before module unload. A completed
    /// async-result handle may intentionally remain in the module's request
    /// table until mexAtExit or unload drops it, so it is not a pre-unload
    /// quiescence condition. `settle_pending_for` remains the post-unload gate.
    pub(super) async fn settle_commands_for(
        &self,
        owner: &NativeLaneOwner,
    ) -> Result<(), MexLoadError> {
        if self.in_callback_for(owner) {
            return Err(MexLoadError::ReentrantModule);
        }
        loop {
            let pending_command = self
                .services
                .borrow()
                .values()
                .any(|entry| entry.invocation_active && entry.owner.same(owner));
            if !pending_command {
                return Ok(());
            }
            if !self.service_background_once().await {
                return Err(MexLoadError::NativeLane(
                    "the MEX callback channel closed before command completion".into(),
                ));
            }
        }
    }

    fn drain_ready_callbacks(&self) {
        loop {
            let envelope = self.callbacks.pop_ready();
            match envelope {
                Some(envelope) => self.service_envelope(envelope),
                None => break,
            }
        }
    }

    fn service_envelope(&self, envelope: BoundaryEnvelope) {
        match envelope {
            BoundaryEnvelope::Request {
                service_id,
                request,
            } => {
                if self.abandoned.get() {
                    reject_request(*request, "the originating MEX host was disposed");
                    return;
                }
                let selected = self
                    .services
                    .borrow()
                    .get(&service_id)
                    .map(|entry| (entry.owner.clone(), Rc::clone(&entry.services)));
                if let Some((owner, services)) = selected {
                    if self
                        .callback_tasks
                        .admit(&owner, service_id, *request, services)
                    {
                        if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
                            entry.active_callbacks += 1;
                        }
                    }
                } else {
                    reject_request(*request, "the originating runtime service has ended");
                }
            }
            BoundaryEnvelope::AsyncStarted { service_id } => {
                if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
                    entry.async_requests += 1;
                }
            }
            BoundaryEnvelope::AsyncFinished { service_id } => {
                if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
                    entry.async_requests = entry.async_requests.saturating_sub(1);
                }
                self.remove_completed_service(service_id);
            }
            BoundaryEnvelope::ServiceFinished { service_id } => {
                if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
                    entry.native_lease_active = false;
                }
                self.remove_completed_service(service_id);
            }
            BoundaryEnvelope::InvocationFinished { service_id } => {
                if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
                    entry.invocation_active = false;
                }
                self.remove_completed_service(service_id);
            }
        }
    }

    fn remove_completed_service(&self, service_id: u64) {
        let remove = self
            .services
            .borrow()
            .get(&service_id)
            .is_some_and(|entry| {
                !entry.invocation_active
                    && !entry.native_lease_active
                    && entry.async_requests == 0
                    && entry.active_callbacks == 0
            });
        if remove {
            let retired = self.services.borrow_mut().remove(&service_id);
            drop(retired);
        }
    }

    fn finish_callback_task(&self, service_id: u64) {
        if let Some(entry) = self.services.borrow_mut().get_mut(&service_id) {
            entry.active_callbacks = entry.active_callbacks.saturating_sub(1);
        }
        self.remove_completed_service(service_id);
    }
}

impl Drop for NativeMexLane {
    fn drop(&mut self) {
        self.force_abandon();
    }
}

fn lane_main(
    receiver: mpsc::Receiver<NativeCommand>,
    callbacks: async_mpsc::UnboundedSender<BoundaryEnvelope>,
) {
    let lane = Rc::new(NativeLaneState {
        receiver: RefCell::new(receiver),
        modules: RefCell::new(HashMap::new()),
        callbacks,
        command_depth: Cell::new(0),
        retirement_pending: Cell::new(false),
        retirement_pruning: Cell::new(false),
        stop_requested: Cell::new(false),
    });
    CURRENT_NATIVE_LANE.with(|current| {
        assert!(current.borrow_mut().replace(Rc::clone(&lane)).is_none());
    });
    while process_next_command(&lane, true) {}
    CURRENT_NATIVE_LANE.with(|current| {
        current.borrow_mut().take();
    });
}

fn process_next_command(lane: &Rc<NativeLaneState>, wait: bool) -> bool {
    let command = if wait {
        lane.receiver.borrow_mut().recv().ok()
    } else {
        lane.receiver.borrow_mut().try_recv().ok()
    };
    let Some(command) = command else {
        return !wait && !lane.stop_requested.get();
    };
    process_command(lane, command)
}

fn process_command(lane: &Rc<NativeLaneState>, command: NativeCommand) -> bool {
    lane.command_depth.set(
        lane.command_depth
            .get()
            .checked_add(1)
            .expect("MEX native command nesting exhausted"),
    );
    let keep_running = process_command_inner(lane, command);
    let remaining = lane.command_depth.get() - 1;
    lane.command_depth.set(remaining);
    if remaining == 0 && lane.retirement_pending.get() && !lane.retirement_pruning.replace(true) {
        while lane.retirement_pending.replace(false) {
            prune_retired_modules(lane);
        }
        lane.retirement_pruning.set(false);
    }
    keep_running && !lane.stop_requested.get()
}

fn process_command_inner(lane: &Rc<NativeLaneState>, command: NativeCommand) -> bool {
    match command {
        NativeCommand::Load {
            owner,
            path,
            compatible_isolated,
            response,
        } => {
            let result = load_module(lane, &owner, &path, compatible_isolated).map(|module| {
                NativeModuleMetadata {
                    mode: module.api_mode(),
                    interface: module.boundary_interface(),
                }
            });
            let _ = response.send(result.map_err(|error| {
                if error.requires_isolated_host() {
                    NativeModuleLoadError::IsolatedHostRequired
                } else {
                    NativeModuleLoadError::Failed {
                        message: error.to_string(),
                        dependency: error.missing_dependency(),
                    }
                }
            }));
        }
        NativeCommand::Invoke {
            owner,
            path,
            inputs,
            requested_outputs,
            service_id,
            response,
        } => {
            let origin = Arc::new(OriginServiceLease {
                callbacks: lane.callbacks.clone(),
                service_id,
                owner: owner.clone(),
            });
            let result = load_module(lane, &owner, &path, false).and_then(|module| {
                module.invoke_native(
                    inputs,
                    requested_outputs,
                    module.api_mode(),
                    Arc::new(NativeBoundaryProxy {
                        origin: Arc::clone(&origin),
                    }),
                )
            });
            drop(origin);
            let _ = lane
                .callbacks
                .unbounded_send(BoundaryEnvelope::InvocationFinished { service_id });
            let _ = response.send(result);
        }
        NativeCommand::Clear {
            owner,
            path,
            service_id,
            response,
        } => {
            let origin = Arc::new(OriginServiceLease {
                callbacks: lane.callbacks.clone(),
                service_id,
                owner: owner.clone(),
            });
            let module = owned_module(lane, &owner, &path);
            let result = match module {
                Ok(Some(module)) => {
                    let cleared =
                        module.clear_with_boundary_services(Arc::new(NativeBoundaryProxy {
                            origin: Arc::clone(&origin),
                        }));
                    if cleared.as_ref().is_ok_and(|cleared| *cleared) {
                        lane.modules.borrow_mut().remove(&path);
                    }
                    cleared
                }
                Ok(None) => Ok(true),
                Err(error) => Err(error),
            };
            drop(origin);
            let _ = lane
                .callbacks
                .unbounded_send(BoundaryEnvelope::InvocationFinished { service_id });
            let _ = response.send(result);
        }
        NativeCommand::ShutdownModule {
            owner,
            path,
            service_id,
            response,
        } => {
            let origin = Arc::new(OriginServiceLease {
                callbacks: lane.callbacks.clone(),
                service_id,
                owner: owner.clone(),
            });
            let services = Arc::new(NativeBoundaryProxy {
                origin: Arc::clone(&origin),
            });
            let outcome = owned_module(lane, &owner, &path).map(|module| {
                module
                    .as_ref()
                    .map_or(MexModuleRetirement::Retired(Ok(())), |module| {
                        module.shutdown_with_boundary_services_retirement(services)
                    })
            });
            if matches!(&outcome, Ok(MexModuleRetirement::Retired(_))) {
                lane.modules.borrow_mut().remove(&path);
            }
            drop(origin);
            let _ = lane
                .callbacks
                .unbounded_send(BoundaryEnvelope::InvocationFinished { service_id });
            let _ = response.send(outcome);
        }
        NativeCommand::RetireOwner { owner } => {
            debug_assert!(!owner.is_live());
            lane.retirement_pending.set(true);
        }
        NativeCommand::Shutdown => {
            lane.stop_requested.set(true);
            return false;
        }
    }
    true
}

/// Forced disposal has no acknowledged mexAtExit. Drop only after the entire
/// native reentry stack unwinds, never while a retired module's code is on it.
/// Remove entries under the map borrow, then run module unloads outside it:
/// unload hooks may synchronously reenter the same physical lane.
fn prune_retired_modules(lane: &NativeLaneState) {
    let paths = lane
        .modules
        .borrow()
        .iter()
        .filter(|(_, entry)| !entry.owner.is_live())
        .map(|(path, _)| path.clone())
        .collect::<Vec<_>>();
    let retired = {
        let mut modules = lane.modules.borrow_mut();
        paths
            .into_iter()
            .filter_map(|path| modules.remove(&path))
            .collect::<Vec<_>>()
    };
    drop(retired);
}

fn load_module(
    lane: &NativeLaneState,
    owner: &NativeLaneOwner,
    path: &Path,
    compatible_isolated: bool,
) -> Result<Rc<MexModule>, MexLoadError> {
    if !owner.is_live() {
        return Err(MexLoadError::NativeLane(
            "the MEX session has retired".into(),
        ));
    }
    if let Some(module) = owned_module(lane, owner, path)? {
        return Ok(module);
    }
    let module = Rc::new(if compatible_isolated {
        MexModule::load_compatible_isolated(path)?
    } else {
        MexModule::load(path)?
    });
    if !owner.is_live() {
        return Err(MexLoadError::NativeLane(
            "the MEX session retired while loading a module".into(),
        ));
    }
    lane.modules.borrow_mut().insert(
        path.to_path_buf(),
        OwnedNativeModule {
            owner: owner.clone(),
            module: Rc::clone(&module),
        },
    );
    Ok(module)
}

fn owned_module(
    lane: &NativeLaneState,
    owner: &NativeLaneOwner,
    path: &Path,
) -> Result<Option<Rc<MexModule>>, MexLoadError> {
    if !owner.is_live() {
        return Err(MexLoadError::NativeLane(
            "the MEX session has retired".into(),
        ));
    }
    lane.modules.borrow().get(path).map_or(Ok(None), |entry| {
        if entry.owner.same(owner) {
            Ok(Some(Rc::clone(&entry.module)))
        } else {
            Err(MexLoadError::InProcessOwnership {
                path: path.display().to_string(),
            })
        }
    })
}

struct NativeBoundaryProxy {
    origin: Arc<OriginServiceLease>,
}

impl NativeBoundaryProxy {
    fn request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T, MexDiagnostic>>) -> BoundaryRequest,
    ) -> Result<T, MexDiagnostic> {
        if !self.origin.owner.is_live() {
            return Err(lane_diagnostic("the originating MEX session has retired"));
        }
        let (response, receiver) = mpsc::sync_channel(1);
        self.origin
            .callbacks
            .unbounded_send(BoundaryEnvelope::Request {
                service_id: self.origin.service_id,
                request: Box::new(build(response)),
            })
            .map_err(|_| lane_diagnostic("the originating runtime task stopped"))?;
        loop {
            match receiver.recv_timeout(Duration::from_millis(1)) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(lane_diagnostic("the originating runtime task stopped"));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            CURRENT_NATIVE_LANE.with(|current| {
                if let Some(lane) = current.borrow().as_ref().cloned() {
                    let _ = process_next_command(&lane, false);
                }
            });
            if !self.origin.owner.is_live() {
                return Err(lane_diagnostic("the originating MEX session has retired"));
            }
        }
    }
}

impl MexBoundaryHostServices for NativeBoundaryProxy {
    fn eval(&self, command: &str) -> Result<(), MexDiagnostic> {
        self.request(|response| BoundaryRequest::Eval {
            command: command.into(),
            response,
        })
    }

    fn call(
        &self,
        function: &str,
        arguments: Vec<MxArray>,
        requested_outputs: usize,
    ) -> Result<Vec<MxArray>, MexDiagnostic> {
        self.request(|response| BoundaryRequest::Call {
            function: function.into(),
            arguments,
            requested_outputs,
            response,
        })
    }

    fn get_variable(&self, workspace: &str, name: &str) -> Result<Option<MxArray>, MexDiagnostic> {
        self.request(|response| BoundaryRequest::GetVariable {
            workspace: workspace.into(),
            name: name.into(),
            response,
        })
    }

    fn put_variable(
        &self,
        workspace: &str,
        name: &str,
        value: MxArray,
    ) -> Result<(), MexDiagnostic> {
        self.request(|response| BoundaryRequest::PutVariable {
            workspace: workspace.into(),
            name: name.into(),
            value,
            response,
        })
    }

    fn get_object_property(
        &self,
        object: MxArray,
        index: usize,
        name: &str,
    ) -> Result<MxArray, MexDiagnostic> {
        self.request(|response| BoundaryRequest::GetObjectProperty {
            object,
            index,
            name: name.into(),
            response,
        })
    }

    fn set_object_property(
        &self,
        object: MxArray,
        index: usize,
        name: &str,
        value: MxArray,
    ) -> Result<MxArray, MexDiagnostic> {
        self.request(|response| BoundaryRequest::SetObjectProperty {
            object,
            index,
            name: name.into(),
            value,
            response,
        })
    }
}

impl MexAsyncHostServices for NativeBoundaryProxy {
    fn submit(&self, operation: MexAsyncOperation) -> Result<MexAsyncResultHandle, MexDiagnostic> {
        self.origin
            .callbacks
            .unbounded_send(BoundaryEnvelope::AsyncStarted {
                service_id: self.origin.service_id,
            })
            .map_err(|_| lane_diagnostic("the originating runtime task stopped"))?;
        let result = Arc::new(NativeAsyncResult::pending(Arc::clone(&self.origin)));
        self.origin
            .callbacks
            .unbounded_send(BoundaryEnvelope::Request {
                service_id: self.origin.service_id,
                request: Box::new(BoundaryRequest::Async {
                    operation,
                    result: Arc::clone(&result),
                }),
            })
            .map_err(|_| lane_diagnostic("the originating runtime task stopped"))?;
        Ok(result)
    }
}

fn reject_request(request: BoundaryRequest, message: &str) {
    let diagnostic = || lane_diagnostic(message);
    match request {
        BoundaryRequest::Eval { response, .. } | BoundaryRequest::PutVariable { response, .. } => {
            let _ = response.send(Err(diagnostic()));
        }
        BoundaryRequest::Call { response, .. } => {
            let _ = response.send(Err(diagnostic()));
        }
        BoundaryRequest::GetVariable { response, .. } => {
            let _ = response.send(Err(diagnostic()));
        }
        BoundaryRequest::GetObjectProperty { response, .. }
        | BoundaryRequest::SetObjectProperty { response, .. } => {
            let _ = response.send(Err(diagnostic()));
        }
        BoundaryRequest::Async { result, .. } => {
            if result.begin() {
                result.complete(MexEngineCompletion::from_result(Err(diagnostic())));
            }
        }
    }
}

fn lane_diagnostic(message: &str) -> MexDiagnostic {
    MexDiagnostic {
        identifier: Some("RunMat:MEX:NativeLane".into()),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
