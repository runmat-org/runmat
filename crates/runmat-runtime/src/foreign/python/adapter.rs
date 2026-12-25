use runmat_process_host::private_bytes::PrivateByteLease;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::{Rc, Weak};
use std::sync::{Arc, Mutex};

use runmat_process_host::shared_memory::SharedSnapshotParent;
use runmat_process_host::{ProcessGroupPlacement, ProcessSpawnEvidence};
use runmat_python::{
    discover_python, InstalledPythonArtifacts, PythonArtifactBundle, PythonCall,
    PythonCallbackInvocation, PythonDiscoveryRequest, PythonError, PythonExecutionMode,
    PythonObjectHandle, PythonSession, PythonSessionConfig, PythonValue, PYTHON_ADAPTER_ID,
    PYTHON_ADAPTER_VERSION,
};
use runmat_types::{
    CapabilityRequirement, ForeignAffinity, ForeignCapability, ForeignLifetime, ForeignOwnership,
    ForeignTypeIdentity,
};
use runmat_value::{ForeignRef, ForeignResourceKey, Value, WeakForeignRef};

mod callback_admission;
mod environment;
mod in_process;
mod isolated;
mod prepared;
mod project_replacement;
mod project_retirement;
use callback_admission::CallbackAdmission;
#[cfg(test)]
use environment::{environment_metadata, validate_environment};
use environment::{issued_python_status_value, validate_rooted_environment};
use isolated::{IsolatedCallGuard, NestedCallLease};
use prepared::{prepare_python_call, PreparedPythonCall};
pub use project_replacement::{
    PreparedPythonProjectReplacement, ReadyPythonProjectReplacement,
    ReadyPythonProjectReplacementLocal,
};
pub use project_retirement::VerifiedPythonProjectRetirement;

use super::super::project_retirement::ProjectRetirementAuthority;
use super::super::{
    foreign_callback_request, foreign_error, invoke_foreign_callback, ForeignAdapter,
    ForeignAdapterDescriptor, ForeignAdapterFuture, ForeignErrorKind, ForeignExecutionPolicy,
    ForeignHandleRegistry, ForeignHostRegistration, ForeignHostRelease, ForeignResourceMetadata,
};
use super::conversion::{value_from_python, value_to_python};
use super::{IsolatedPythonClient, NestedPythonCall, NestedPythonQueue, PythonClientRetirement};
use crate::builtins::common::validation::value_text_scalar_string;
use crate::context::{ForeignCall, ForeignCallCompletion, RuntimeContext};
use crate::execution::RetainedValueReadLease;
use crate::{build_runtime_error, RuntimeError};

#[derive(Debug, Default)]
struct ReleaseQueue(Mutex<Vec<u64>>);

#[derive(Clone)]
struct PythonCallbackRegistration {
    callback: crate::call::RetainedCallableTarget,
    context: RuntimeContext,
    foreign: std::rc::Weak<dyn crate::context::RuntimeForeignService>,
}

impl ForeignHostRelease for ReleaseQueue {
    fn release(&self, key: &ForeignResourceKey) {
        if let Ok(mut released) = self.0.lock() {
            released.push(key.handle);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PythonRuntimeConfiguration {
    pub executable: Option<std::path::PathBuf>,
    pub version: Option<(u16, u16)>,
    pub minimum_version: (u16, u16),
    pub maximum_version: Option<(u16, u16)>,
    #[serde(default)]
    pub exact_version: Option<runmat_python::PythonVersion>,
    #[serde(default)]
    pub required_abi_tag: Option<String>,
    #[serde(default)]
    pub required_platform_tag: Option<String>,
    pub execution_mode: PythonExecutionMode,
    #[serde(default)]
    pub module_paths: Vec<std::path::PathBuf>,
    #[serde(default)]
    pub artifact_identities: BTreeSet<String>,
}

impl Default for PythonRuntimeConfiguration {
    fn default() -> Self {
        Self {
            executable: None,
            version: None,
            minimum_version: (3, 9),
            maximum_version: None,
            exact_version: None,
            required_abi_tag: None,
            required_platform_tag: None,
            execution_mode: PythonExecutionMode::InProcess,
            module_paths: Vec::new(),
            artifact_identities: BTreeSet::new(),
        }
    }
}

pub struct PythonAdapter {
    handles: ForeignHandleRegistry,
    self_weak: Weak<PythonAdapter>,
    host_identity: String,
    session: RefCell<Option<PythonSession>>,
    selected_byte_lease: RefCell<Option<PrivateByteLease>>,
    snapshot_parent: RefCell<Option<SharedSnapshotParent>>,
    spawn_unverified: ProcessSpawnEvidence,
    retirement_requested: Rc<Cell<bool>>,
    project_retirement: Rc<ProjectRetirementAuthority>,
    isolated_client: Rc<RefCell<Option<IsolatedPythonClient>>>,
    isolated_call_active: Rc<Cell<bool>>,
    nested_isolated_calls: NestedPythonQueue,
    configuration: Rc<RefCell<PythonRuntimeConfiguration>>,
    released: Arc<ReleaseQueue>,
    resources: RefCell<BTreeMap<u64, PythonObjectHandle>>,
    python_to_foreign: RefCell<BTreeMap<PythonObjectHandle, WeakForeignRef>>,
    callbacks: RefCell<BTreeMap<u64, PythonCallbackRegistration>>,
    next_callback: Cell<u64>,
    terminated: Rc<Cell<bool>>,
    installed_artifacts: RefCell<Option<InstalledPythonArtifacts>>,
    process_group_placement: Cell<ProcessGroupPlacement>,
}

/// Borrowed evidence from the same owner that retains the installed wheel
/// roots. A raw configuration alone cannot issue this evidence.
pub struct PythonInstalledPathProvenance<'a> {
    installed: std::cell::Ref<'a, InstalledPythonArtifacts>,
}

impl PythonInstalledPathProvenance<'_> {
    pub fn module_paths(&self) -> &[std::path::PathBuf] {
        self.installed.module_paths()
    }

    pub fn wheel_identities(&self) -> &BTreeSet<runmat_python::PythonArtifactIdentity> {
        self.installed.wheel_identities()
    }
}

fn installed_matches_configuration(
    installed: &InstalledPythonArtifacts,
    configuration: &PythonRuntimeConfiguration,
) -> bool {
    let mut roots = installed.module_paths().iter();
    let mut next_root = roots.next();
    for path in &configuration.module_paths {
        if next_root.is_some_and(|root| root == path) {
            next_root = roots.next();
        }
    }
    next_root.is_none()
        && installed
            .artifact_identities()
            .is_subset(&configuration.artifact_identities)
}

/// A joined helper proves only its own retirement; the outer Graph process
/// owner must still verify the enclosing tree before deleting parent bytes.
pub enum PythonAdapterRetirement {
    Retained(RuntimeError),
    Retired {
        scope: Option<runmat_process_host::ContainedChildRetirement>,
        result: Result<(), RuntimeError>,
    },
}

impl Drop for PythonAdapter {
    fn drop(&mut self) {
        // Let the canonical ProcessHost guard retire the exact child before
        // either selected archives or extracted wheels can leave this owner.
        if let Ok(mut slot) = self.isolated_client.try_borrow_mut() {
            let client = slot.take();
            drop(slot);
            drop(client);
        }
        if self.spawn_unverified.is_unverified() {
            let mut leases = Vec::new();
            if let Some(lease) = self.selected_byte_lease.get_mut().as_ref() {
                leases.push(lease.clone());
            }
            if let Some(installed) = self.installed_artifacts.get_mut().as_ref() {
                leases.push(installed.byte_lease());
            }
            for lease in leases {
                if let Err(error) = lease
                    .persist_unverified(None, "Python child retirement unverified at adapter drop")
                {
                    eprintln!("Python private bytes retained without recovery marker: {error}");
                }
            }
        }
    }
}

#[derive(Clone)]
struct IsolatedPythonState {
    handles: ForeignHandleRegistry,
    host_identity: String,
    client: Rc<RefCell<Option<IsolatedPythonClient>>>,
    call_active: Rc<Cell<bool>>,
    nested_calls: NestedPythonQueue,
    configuration: Rc<RefCell<PythonRuntimeConfiguration>>,
    released: Arc<ReleaseQueue>,
    terminated: Rc<Cell<bool>>,
    process_group_placement: ProcessGroupPlacement,
    snapshot_parent: Option<SharedSnapshotParent>,
    spawn_unverified: ProcessSpawnEvidence,
    retirement_requested: Rc<Cell<bool>>,
    project_retirement: Rc<ProjectRetirementAuthority>,
    byte_leases: Vec<PrivateByteLease>,
}

impl std::fmt::Debug for PythonAdapter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PythonAdapter")
            .field("host_identity", &self.host_identity)
            .field("running", &self.session.borrow().is_some())
            .field("configuration", &self.configuration.borrow())
            .finish_non_exhaustive()
    }
}

impl PythonAdapter {
    pub fn new(handles: ForeignHandleRegistry) -> Result<Rc<Self>, RuntimeError> {
        Self::with_configuration(handles, PythonRuntimeConfiguration::default())
    }

    pub fn new_in_process_group(
        handles: ForeignHandleRegistry,
        placement: ProcessGroupPlacement,
    ) -> Result<Rc<Self>, RuntimeError> {
        Self::new_in_process_group_with_parent(handles, placement, None)
    }

    pub fn new_in_process_group_with_parent(
        handles: ForeignHandleRegistry,
        placement: ProcessGroupPlacement,
        snapshot_parent: Option<SharedSnapshotParent>,
    ) -> Result<Rc<Self>, RuntimeError> {
        let adapter = Self::new(handles)?;
        adapter.process_group_placement.set(placement);
        *adapter.snapshot_parent.borrow_mut() = snapshot_parent;
        Ok(adapter)
    }

    pub fn with_configuration(
        handles: ForeignHandleRegistry,
        configuration: PythonRuntimeConfiguration,
    ) -> Result<Rc<Self>, RuntimeError> {
        let host_identity = "python-session".to_owned();
        let released = Arc::new(ReleaseQueue::default());
        handles.register_host(ForeignHostRegistration {
            identity: host_identity.clone(),
            adapter: PYTHON_ADAPTER_ID.to_string(),
            session_identity: host_identity.clone(),
            capabilities: BTreeSet::from([
                ForeignCapability::Invoke,
                ForeignCapability::Read,
                ForeignCapability::Write,
                ForeignCapability::Callback,
                ForeignCapability::Transfer,
                ForeignCapability::ZeroCopy,
            ]),
            policy: policy(configuration.execution_mode),
            release: released.clone(),
        })?;
        Ok(Rc::new_cyclic(|self_weak| Self {
            handles,
            self_weak: self_weak.clone(),
            host_identity,
            session: RefCell::new(None),
            selected_byte_lease: RefCell::new(None),
            snapshot_parent: RefCell::new(None),
            spawn_unverified: ProcessSpawnEvidence::default(),
            retirement_requested: Rc::new(Cell::new(false)),
            project_retirement: Rc::new(ProjectRetirementAuthority::default()),
            isolated_client: Rc::new(RefCell::new(None)),
            isolated_call_active: Rc::new(Cell::new(false)),
            nested_isolated_calls: Rc::new(RefCell::new(std::collections::VecDeque::new())),
            configuration: Rc::new(RefCell::new(configuration)),
            released,
            resources: RefCell::new(BTreeMap::new()),
            python_to_foreign: RefCell::new(BTreeMap::new()),
            callbacks: RefCell::new(BTreeMap::new()),
            next_callback: Cell::new(1),
            terminated: Rc::new(Cell::new(false)),
            installed_artifacts: RefCell::new(None),
            process_group_placement: Cell::new(ProcessGroupPlacement::OwnGroup),
        }))
    }

    pub fn configure(&self, configuration: PythonRuntimeConfiguration) -> Result<(), RuntimeError> {
        if self.is_running()
            || self.isolated_call_active.get()
            || self.project_retirement.is_pending()
        {
            return Err(invalid_call(
                "Python configuration is immutable after the interpreter starts",
            ));
        }
        self.handles
            .reconfigure_host(&self.host_identity, policy(configuration.execution_mode))?;
        *self.configuration.borrow_mut() = configuration;
        self.terminated.set(false);
        Ok(())
    }

    /// Read the effective typed policy without copying its paths or identities.
    pub fn configuration(&self) -> std::cell::Ref<'_, PythonRuntimeConfiguration> {
        self.configuration.borrow()
    }

    pub fn installed_path_provenance(&self) -> Option<PythonInstalledPathProvenance<'_>> {
        let installed =
            std::cell::Ref::filter_map(self.installed_artifacts.borrow(), |slot| slot.as_ref())
                .ok()?;
        let configuration = self.configuration.borrow();
        if installed.module_paths().is_empty()
            || !installed_matches_configuration(&installed, &configuration)
        {
            return None;
        }
        drop(configuration);
        Some(PythonInstalledPathProvenance { installed })
    }

    pub fn is_running(&self) -> bool {
        self.session.borrow().is_some() || self.isolated_client.borrow().is_some()
    }

    pub fn attach_selected_byte_lease(&self, lease: PrivateByteLease) -> Result<(), RuntimeError> {
        if self.is_running() || self.selected_byte_lease.borrow().is_some() {
            return Err(invalid_call(
                "Python selected byte owner may be attached only once before interpreter startup",
            ));
        }
        *self.selected_byte_lease.borrow_mut() = Some(lease);
        Ok(())
    }

    fn private_byte_leases(&self) -> Vec<PrivateByteLease> {
        let mut leases = Vec::new();
        if let Some(lease) = self.selected_byte_lease.borrow().clone() {
            leases.push(lease);
        }
        if let Some(installed) = self.installed_artifacts.borrow().as_ref() {
            leases.push(installed.byte_lease());
        }
        leases
    }

    pub async fn shutdown_selected_retirement(
        &self,
        context: Option<&RuntimeContext>,
    ) -> PythonAdapterRetirement {
        self.retirement_requested.set(true);
        if self.isolated_call_active.get() {
            return PythonAdapterRetirement::Retained(invalid_call(
                "Python isolated call is still active during retirement",
            ));
        }
        if self.configuration.borrow().execution_mode == PythonExecutionMode::InProcess {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                let complete = {
                    let session = self.session.borrow();
                    session
                        .as_ref()
                        .is_none_or(PythonSession::request_retirement)
                };
                if complete {
                    self.session.borrow_mut().take();
                    let result = self.handles.restart_host(&self.host_identity).map(|_| ());
                    self.resources.borrow_mut().clear();
                    self.python_to_foreign.borrow_mut().clear();
                    if let Ok(mut released) = self.released.0.lock() {
                        released.clear();
                    }
                    self.terminated.set(true);
                    self.selected_byte_lease.borrow_mut().take();
                    return PythonAdapterRetirement::Retired {
                        scope: None,
                        result,
                    };
                }
                if tokio::time::Instant::now() >= deadline {
                    return PythonAdapterRetirement::Retained(invalid_call(
                        "Python interpreter lane retirement could not be verified",
                    ));
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
        if let Err(error) = isolated::admit_missing_client(
            &self.spawn_unverified,
            self.isolated_client.borrow().is_some(),
        ) {
            return PythonAdapterRetirement::Retained(error);
        }
        if self.isolated_client.borrow().is_none() {
            self.selected_byte_lease.borrow_mut().take();
            return PythonAdapterRetirement::Retired {
                scope: None,
                result: Ok(()),
            };
        }
        let state = self.isolated_state();
        state.call_active.set(true);
        let mut guard = IsolatedCallGuard::begin(state.clone());
        let released = match take_releases(&state.released) {
            Ok(released) => released,
            Err(error) => {
                guard.finish_running();
                return PythonAdapterRetirement::Retained(error);
            }
        };
        let outcome = guard
            .client()
            .as_mut()
            .expect("isolated client slot was checked before retirement")
            .shutdown_retirement(context, released)
            .await;
        match outcome {
            PythonClientRetirement::Retained {
                retirement,
                prior_protocol,
            } => {
                guard.finish_running();
                let error = super::isolation::runtime_error(retirement);
                if let Some(prior) = prior_protocol {
                    let prior = super::isolation::runtime_error(prior);
                    return PythonAdapterRetirement::Retained(
                        crate::runtime_error::complete_with_cleanup::<()>(Err(prior), Err(error))
                            .expect_err("both Python retirement phases failed"),
                    );
                }
                PythonAdapterRetirement::Retained(error)
            }
            PythonClientRetirement::Retired { scope, result } => {
                let result = result.map_err(super::isolation::runtime_error);
                let result = guard.finish_terminal(result);
                self.selected_byte_lease.borrow_mut().take();
                PythonAdapterRetirement::Retired {
                    scope: Some(scope),
                    result,
                }
            }
        }
    }

    pub fn install_artifact_bundle(
        &self,
        bundle: &PythonArtifactBundle,
    ) -> Result<(), RuntimeError> {
        let configuration = self.configuration.borrow().clone();
        self.install_artifact_bundle_with_configuration(bundle, configuration, false)
    }

    fn install_artifact_bundle_with_configuration(
        &self,
        bundle: &PythonArtifactBundle,
        configuration: PythonRuntimeConfiguration,
        reset_terminated: bool,
    ) -> Result<(), RuntimeError> {
        if self.project_retirement.is_pending() {
            return Err(invalid_call("Python project interpreter is retiring"));
        }
        if self.is_running() || self.isolated_call_active.get() {
            return Err(invalid_call(
                "Python artifacts cannot change after the interpreter starts",
            ));
        }
        self.handles
            .admit_host_reconfiguration(&self.host_identity)?;
        bundle.validate().map_err(python_artifact_error)?;
        validate_bundle_environment(bundle, &configuration)?;
        let installed = bundle.install().map_err(python_artifact_error)?;
        let mut updated = configuration;
        updated.module_paths = installed.module_paths().to_vec();
        updated.artifact_identities = installed.artifact_identities().clone();
        self.handles
            .reconfigure_host(&self.host_identity, policy(updated.execution_mode))?;
        *self.configuration.borrow_mut() = updated;
        *self.installed_artifacts.borrow_mut() = Some(installed);
        if reset_terminated {
            self.terminated.set(false);
        }
        Ok(())
    }

    pub fn install_portable_artifact_bundle(
        &self,
        bundle: &PythonArtifactBundle,
    ) -> Result<(), RuntimeError> {
        if bundle.environment.is_some() {
            let mut configuration = self.configuration.borrow().clone();
            pin_configuration_to_bundle_environment(&mut configuration, bundle);
            configuration.module_paths.clear();
            configuration.artifact_identities.clear();
            return self.install_artifact_bundle_with_configuration(bundle, configuration, true);
        }
        self.install_artifact_bundle(bundle)
    }

    pub fn clear_artifact_bundle(&self) -> Result<(), RuntimeError> {
        if self.is_running()
            || self.isolated_call_active.get()
            || self.project_retirement.is_pending()
        {
            return Err(invalid_call(
                "Python artifacts cannot be cleared after the interpreter starts",
            ));
        }
        self.handles.revoke_host_controls(&self.host_identity)?;
        let mut configuration = self.configuration.borrow_mut();
        configuration.module_paths.clear();
        configuration.artifact_identities.clear();
        drop(configuration);
        self.installed_artifacts.borrow_mut().take();
        Ok(())
    }

    fn ensure_session(&self) -> Result<PythonSession, RuntimeError> {
        if self.project_retirement.is_pending() {
            return Err(invalid_call("Python project interpreter is retiring"));
        }
        if let Some(session) = self.session.borrow().clone() {
            return Ok(session);
        }
        let configuration = self.configuration.borrow().clone();
        debug_assert_eq!(configuration.execution_mode, PythonExecutionMode::InProcess);
        let installation =
            discover_python(&discovery_request(&configuration)).map_err(python_runtime_error)?;
        let byte_leases = self.private_byte_leases();
        let installed = self.installed_artifacts.borrow();
        let installed = installed.as_ref();
        if installed
            .is_some_and(|installed| !installed_matches_configuration(installed, &configuration))
        {
            return Err(invalid_call(
                "installed Python wheel roots or identities differ from active configuration",
            ));
        }
        let session = PythonSession::start_with_installed_artifacts(
            PythonSessionConfig {
                installation,
                module_paths: configuration.module_paths,
            },
            byte_leases,
            installed,
        )
        .map_err(python_runtime_error)?;
        *self.session.borrow_mut() = Some(session.clone());
        self.terminated.set(false);
        Ok(session)
    }

    fn take_releases(&self) -> Result<Vec<u64>, RuntimeError> {
        let mut released = self.released.0.lock().map_err(|_| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                "Python release queue lock was poisoned",
            )
        })?;
        Ok(std::mem::take(&mut *released))
    }

    fn invoke_control_now(
        &self,
        runtime: Option<&RuntimeContext>,
        call: ForeignCall,
    ) -> Result<runmat_value::ValueSequence, RuntimeError> {
        match call.symbol.as_str() {
            "status" => self
                .status_value(runtime)
                .and_then(super::super::single_output_sequence),
            "configure" => self
                .configure_value(runtime, call.arguments)
                .and_then(super::super::single_output_sequence),
            "terminate" => self
                .terminate_value(runtime, call.arguments)
                .and_then(super::super::single_output_sequence),
            _ => Err(invalid_call(
                "unsupported synchronous Python control operation",
            )),
        }
    }

    fn prepare_invocation(
        &self,
        context: &RuntimeContext,
        prepared: PreparedPythonCall,
    ) -> Result<(PythonCall, Option<ForeignRef>), RuntimeError> {
        let mut assigned_receiver = None;
        let mut callback_admission = CallbackAdmission::new(&self.callbacks);
        let python_call = match prepared {
            PreparedPythonCall::InvokeQualified { name, arguments } => {
                PythonCall::InvokeQualified {
                    name,
                    arguments: callback_admission.convert_arguments(self, context, arguments)?,
                }
            }
            PreparedPythonCall::GetMember { receiver, name } => PythonCall::GetMember {
                receiver: self.python_handle(&receiver)?,
                name,
            },
            PreparedPythonCall::SetMember {
                receiver,
                name,
                value,
            } => {
                assigned_receiver = Some(receiver.clone());
                PythonCall::SetMember {
                    receiver: self.python_handle(&receiver)?,
                    name,
                    value: callback_admission.convert(self, context, value)?,
                }
            }
            PreparedPythonCall::InvokeMember {
                receiver,
                name,
                arguments,
            } => PythonCall::InvokeMember {
                receiver: self.python_handle(&receiver)?,
                name,
                arguments: callback_admission.convert_arguments(self, context, arguments)?,
            },
            PreparedPythonCall::GetItem { receiver, index } => PythonCall::GetItem {
                receiver: self.python_handle(&receiver)?,
                index,
            },
            PreparedPythonCall::SetItem {
                receiver,
                index,
                value,
            } => {
                let handle = self.python_handle(&receiver)?;
                assigned_receiver = Some(receiver);
                PythonCall::SetItem {
                    receiver: handle,
                    index,
                    value: callback_admission.convert(self, context, value)?,
                }
            }
            PreparedPythonCall::Iterate { receiver } => PythonCall::Iterate {
                receiver: self.python_handle(&receiver)?,
            },
            PreparedPythonCall::Run {
                code,
                outputs,
                inputs,
            } => PythonCall::ExecutePersistent {
                code,
                inputs: callback_admission.convert_named_inputs(self, context, inputs)?,
                outputs,
            },
            PreparedPythonCall::RunFile {
                path,
                arguments,
                outputs,
                inputs,
            } => PythonCall::ExecuteFile {
                path: path.into(),
                arguments,
                inputs: callback_admission.convert_named_inputs(self, context, inputs)?,
                outputs,
            },
        };
        callback_admission.publish();
        Ok((python_call, assigned_receiver))
    }

    fn shape_python_outputs(
        requested_outputs: usize,
        values: runmat_value::OutputListStorage,
    ) -> Result<runmat_value::ValueSequence, RuntimeError> {
        if values.len() == 1 && requested_outputs <= 1 {
            return super::super::single_output_sequence(
                values
                    .try_into_first()
                    .map_err(|_| {
                        crate::sequence::sequence_error_to_runtime(
                            runmat_value::ValueSequenceError::SharedOutputStorage,
                        )
                    })?
                    .expect("one Python output"),
            );
        }
        runmat_value::ValueSequence::from_output_storage(values)
            .map_err(crate::sequence::sequence_error_to_runtime)
    }

    fn argument_to_python(
        &self,
        context: &RuntimeContext,
        value: crate::call::RootedArgumentValue,
    ) -> Result<PythonValue, RuntimeError> {
        crate::foreign::reject_scoped_callback(value.value())?;
        if super::super::is_callable(value.value()) {
            let foreign = context
                .service_ports()
                .foreign()
                .map(Rc::downgrade)
                .ok_or_else(|| invalid_call("Python callback requires a foreign runtime"))?;
            let callback = self.next_callback.get();
            self.next_callback.set(
                callback
                    .checked_add(1)
                    .ok_or_else(|| invalid_call("Python callback identity space is exhausted"))?,
            );
            let callback_value = match value {
                crate::call::RootedArgumentValue::Owned(value) => {
                    crate::call::RetainedCallableTarget::Direct(
                        RetainedValueReadLease::prepare_owned(value, context)?,
                    )
                }
                crate::call::RootedArgumentValue::Captured(value) => {
                    crate::call::RetainedCallableTarget::Captured(value)
                }
            };
            self.callbacks.borrow_mut().insert(
                callback,
                PythonCallbackRegistration {
                    callback: callback_value,
                    context: context
                        .clone()
                        .with_service_ports(context.service_ports().clone().without_foreign()),
                    foreign,
                },
            );
            return Ok(PythonValue::Callback(callback));
        }
        if let Value::Foreign(reference) = value.value() {
            if reference.type_identity.family == PYTHON_ADAPTER_ID {
                return self.python_handle(reference).map(PythonValue::Object);
            }
        }
        match value.into_owned() {
            Ok(value) => value_to_python(value),
            Err(value) => super::conversion::value_ref_to_python(value.value()),
        }
    }

    fn register_python_object(
        &self,
        handle: PythonObjectHandle,
        metadata: runmat_python::PythonObjectMetadata,
    ) -> Result<Value, RuntimeError> {
        let qualified_type = if metadata.module == "builtins" {
            metadata.type_name
        } else {
            format!("{}.{}", metadata.module, metadata.type_name)
        };
        let reference = self.handles.register_resource(
            &self.host_identity,
            ForeignResourceMetadata {
                type_identity: ForeignTypeIdentity {
                    family: PYTHON_ADAPTER_ID.into(),
                    name: qualified_type,
                    version: PYTHON_ADAPTER_VERSION,
                },
                ownership: ForeignOwnership::Shared,
                affinity: ForeignAffinity::OriginProcess,
                lifetime: ForeignLifetime::Session,
            },
        )?;
        self.resources.borrow_mut().insert(reference.handle, handle);
        if let Some(weak) = reference.downgrade() {
            self.python_to_foreign.borrow_mut().insert(handle, weak);
        }
        Ok(Value::Foreign(reference))
    }

    fn python_handle(&self, reference: &ForeignRef) -> Result<PythonObjectHandle, RuntimeError> {
        let resolved = self.handles.resolve(reference, ForeignCapability::Invoke)?;
        self.resources
            .borrow()
            .get(&resolved.key.handle)
            .copied()
            .ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::StaleHandle,
                    format!("Python object handle {} is not live", resolved.key.handle),
                )
            })
    }

    fn callback_context(
        &self,
        callback: u64,
        invocation_context: &RuntimeContext,
        authority: Option<&runmat_python::PythonReentryAuthority>,
    ) -> Result<(PythonCallbackRegistration, RuntimeContext), PythonError> {
        let registration = self
            .callbacks
            .borrow()
            .get(&callback)
            .cloned()
            .ok_or_else(|| {
                PythonError::host(
                    "PythonCallbackError",
                    "Python callback identity is stale or belongs to another session",
                )
            })?;
        if registration.context.local_identity() != invocation_context.local_identity() {
            return Err(PythonError::host(
                "PythonCallbackError",
                "Python callback invocation belongs to another Runtime owner",
            ));
        }
        let foreign = registration.foreign.upgrade().ok_or_else(|| {
            PythonError::host(
                "PythonCallbackError",
                "callback's originating foreign runtime has ended",
            )
        })?;
        let mut context = registration
            .context
            .clone()
            .with_service_ports(
                registration
                    .context
                    .service_ports()
                    .clone()
                    .with_foreign(foreign),
            )
            .try_with_inherited_callback_invocation_authority_from(invocation_context)
            .expect("callback Runtime owner checked before authority projection");
        if let Some(authority) = authority {
            context = context.with_python_reentry(authority.clone());
        }
        Ok((registration, context))
    }

    fn finish_callback(
        &self,
        context: &RuntimeContext,
        sequence: crate::execution::RootedValueSequence,
    ) -> Result<PythonValue, PythonError> {
        sequence.with_owned_sequence(|sequence| {
            let values = crate::sequence::ResolveValueSequence::resolve(
                sequence,
                runmat_types::SequenceUse::SelectPrefix { count: 1 },
                crate::sequence::SequenceResolutionContext::default(),
            )
            .map_err(|error| PythonError::host("PythonCallbackError", error.to_string()))?;
            let value = crate::sequence::into_first_output(values)
                .map_err(|error| PythonError::host("PythonCallbackError", error.to_string()))?
                .expect("one Python callback output was selected");
            self.argument_to_python(context, value.into())
                .map_err(|error| PythonError::host("PythonCallbackError", error.to_string()))
        })
    }

    fn status_value(&self, runtime: Option<&RuntimeContext>) -> Result<Value, RuntimeError> {
        let configuration = self.configuration.borrow().clone();
        let running = self.is_running();
        let process_id = self
            .isolated_client
            .borrow()
            .as_ref()
            .and_then(IsolatedPythonClient::process_id)
            .or_else(|| running.then(std::process::id));
        issued_python_status_value(
            runtime,
            &self.handles,
            &self.host_identity,
            &configuration,
            running,
            self.terminated.get(),
            process_id,
        )
    }

    fn configure_value(
        &self,
        runtime: Option<&RuntimeContext>,
        arguments: crate::call::RootedFunctionArguments,
    ) -> Result<Value, RuntimeError> {
        if self.is_running() || self.isolated_call_active.get() {
            return Err(invalid_call(
                "pyenv cannot change Python configuration after startup",
            ));
        }
        if arguments.is_empty() || !arguments.len().is_multiple_of(2) {
            return Err(invalid_call("pyenv requires name-value pairs"));
        }
        let mut configuration = self.configuration.borrow().clone();
        let mut arguments = arguments.try_into_values()?;
        while let Some(name) = arguments.next() {
            let name =
                string_argument_ref(Some(name.value()), "pyenv option")?.to_ascii_lowercase();
            let value = string_argument_ref(
                arguments
                    .next()
                    .as_ref()
                    .map(crate::call::RootedArgumentValue::value),
                "pyenv option value",
            )?;
            match name.as_str() {
                "version" => {
                    let path = std::path::PathBuf::from(&value);
                    if path.is_file() || value.contains(std::path::MAIN_SEPARATOR) {
                        configuration.executable = Some(path);
                        configuration.version = None;
                    } else {
                        configuration.version = Some(parse_version_pair(&value)?);
                        configuration.executable = None;
                    }
                }
                "executionmode" => {
                    configuration.execution_mode = match value.to_ascii_lowercase().as_str() {
                        "inprocess" => PythonExecutionMode::InProcess,
                        "outofprocess" => PythonExecutionMode::OutOfProcess,
                        _ => {
                            return Err(invalid_call(
                                "Python ExecutionMode must be 'InProcess' or 'OutOfProcess'",
                            ));
                        }
                    };
                }
                _ => {
                    return Err(invalid_call(
                        "pyenv supports the 'Version' and 'ExecutionMode' options",
                    ));
                }
            }
        }
        discover_python(&discovery_request(&configuration)).map_err(python_runtime_error)?;
        self.configure(configuration)?;
        self.status_value(runtime)
    }

    fn terminate_value(
        &self,
        runtime: Option<&RuntimeContext>,
        arguments: crate::call::RootedFunctionArguments,
    ) -> Result<Value, RuntimeError> {
        validate_rooted_environment(&self.handles, &self.host_identity, &arguments)?;
        if self.configuration.borrow().execution_mode != PythonExecutionMode::OutOfProcess {
            return Err(invalid_call(
                "terminate is available only for an OutOfProcess Python environment",
            ));
        }
        self.handles.restart_host(&self.host_identity)?;
        self.session.borrow_mut().take();
        self.resources.borrow_mut().clear();
        self.python_to_foreign.borrow_mut().clear();
        if let Ok(mut released) = self.released.0.lock() {
            released.clear();
        }
        self.terminated.set(true);
        self.status_value(runtime)
    }

    fn isolated_state(&self) -> IsolatedPythonState {
        IsolatedPythonState {
            handles: self.handles.clone(),
            host_identity: self.host_identity.clone(),
            client: Rc::clone(&self.isolated_client),
            call_active: Rc::clone(&self.isolated_call_active),
            nested_calls: Rc::clone(&self.nested_isolated_calls),
            configuration: Rc::clone(&self.configuration),
            released: Arc::clone(&self.released),
            terminated: Rc::clone(&self.terminated),
            process_group_placement: self.process_group_placement.get(),
            snapshot_parent: self.snapshot_parent.borrow().clone(),
            spawn_unverified: self.spawn_unverified.clone(),
            retirement_requested: Rc::clone(&self.retirement_requested),
            project_retirement: Rc::clone(&self.project_retirement),
            byte_leases: self.private_byte_leases(),
        }
    }
}

async fn invoke_isolated(
    state: IsolatedPythonState,
    context: RuntimeContext,
    call: ForeignCall,
) -> Result<crate::execution::RootedValueSequence, RuntimeError> {
    if state.retirement_requested.get() || state.project_retirement.is_pending() {
        return Err(invalid_call("Python selected adapter is retiring"));
    }
    let _input_roots = crate::execution::RootedValueLease::for_values(call.arguments.iter())
        .map_err(|error| error.into_runtime_error())?;
    if state.call_active.replace(true) {
        let requested_outputs = call.requested_outputs;
        let (reply, response) = tokio::sync::oneshot::channel();
        let ownership = Rc::new(());
        state.nested_calls.borrow_mut().push_back(NestedPythonCall {
            call,
            reply,
            ownership: Rc::clone(&ownership),
        });
        let _lease = NestedCallLease::new(Rc::clone(&state.nested_calls), ownership);
        let outputs = response.await.map_err(|_| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                "isolated Python callback ended before its nested call completed",
            )
        })??;
        return isolated_outputs(outputs, requested_outputs);
    }
    let mut guard = IsolatedCallGuard::begin(state.clone());
    guard.admit_replacement_spawn()?;
    if guard.client().is_none() {
        let configuration = state.configuration.borrow().clone();
        *guard.client() = Some(
            IsolatedPythonClient::spawn(
                Some(&context),
                &configuration,
                state.process_group_placement,
                state.snapshot_parent.clone(),
                state.spawn_unverified.clone(),
                state.byte_leases.clone(),
            )
            .await
            .map_err(super::isolation::runtime_error)?,
        );
        state.terminated.set(false);
    }
    let released = take_releases(&state.released)?;
    let requested_outputs = call.requested_outputs;
    let outcome = guard
        .client()
        .as_mut()
        .expect("isolated Python client initialized")
        .invoke(
            context,
            call,
            &state.handles,
            &state.host_identity,
            released,
            &state.nested_calls,
        )
        .await
        .and_then(|outputs| isolated_outputs(outputs, requested_outputs));
    let terminal = guard
        .client()
        .as_ref()
        .is_some_and(IsolatedPythonClient::transport_output_unavailable)
        || outcome.as_ref().err().is_some_and(|error| {
            matches!(
                error.identifier(),
                Some(
                    "RunMat:Python:Cancelled"
                        | "RunMat:Python:HostCrashed"
                        | "RunMat:Python:HostTransport"
                        | "RunMat:Python:HostAuthentication"
                )
            )
        });
    if terminal {
        guard.finish_terminal(outcome)
    } else {
        guard.finish_running();
        outcome
    }
}

fn isolated_outputs(
    outputs: crate::execution::RootedValues,
    requested_outputs: usize,
) -> Result<crate::execution::RootedValueSequence, RuntimeError> {
    outputs.with_owned_output_storage(|values| {
        let sequence = match (requested_outputs, values.len()) {
            (1, 1) => runmat_value::ValueSequence::single(
                values
                    .try_into_first()
                    .map_err(|_| {
                        crate::sequence::sequence_error_to_runtime(
                            runmat_value::ValueSequenceError::SharedOutputStorage,
                        )
                    })?
                    .expect("one isolated Python output"),
            )
            .map_err(|error| invalid_call(error.to_string())),
            _ => runmat_value::ValueSequence::from_output_storage(values)
                .map_err(|error| invalid_call(error.to_string())),
        }?;
        crate::execution::RootedValueSequence::new(sequence)
            .map_err(|error| error.into_runtime_error())
    })
}

async fn terminate_isolated(
    state: IsolatedPythonState,
    context: Option<RuntimeContext>,
    arguments: crate::call::RootedFunctionArguments,
) -> Result<Value, RuntimeError> {
    if state.retirement_requested.get() || state.project_retirement.is_pending() {
        return Err(invalid_call("Python selected adapter is retiring"));
    }
    validate_rooted_environment(&state.handles, &state.host_identity, &arguments)?;
    if state.configuration.borrow().execution_mode != PythonExecutionMode::OutOfProcess {
        return Err(invalid_call(
            "terminate is available only for an OutOfProcess Python environment",
        ));
    }
    if state.call_active.replace(true) {
        return Err(invalid_call(
            "terminate cannot run during an active isolated Python call",
        ));
    }
    let mut guard = IsolatedCallGuard::begin(state.clone());
    let shutdown = if let Some(client) = guard.client().as_mut() {
        let released = match take_releases(&state.released) {
            Ok(released) => released,
            Err(error) => {
                guard.finish_running();
                return Err(error);
            }
        };
        Some(client.shutdown_retirement(context.as_ref(), released).await)
    } else {
        None
    };
    let shutdown = match shutdown {
        Some(PythonClientRetirement::Retained {
            retirement,
            prior_protocol,
        }) => {
            guard.finish_running();
            let error = super::isolation::runtime_error(retirement);
            return Err(match prior_protocol {
                Some(prior) => crate::runtime_error::complete_with_cleanup::<()>(
                    Err(super::isolation::runtime_error(prior)),
                    Err(error),
                )
                .expect_err("both Python retirement phases failed"),
                None => error,
            });
        }
        Some(PythonClientRetirement::Retired { result, .. }) => {
            result.map_err(super::isolation::runtime_error)
        }
        None => Ok(()),
    };
    guard.finish_terminal(shutdown)?;
    let configuration = state.configuration.borrow().clone();
    issued_python_status_value(
        context.as_ref(),
        &state.handles,
        &state.host_identity,
        &configuration,
        false,
        true,
        None,
    )
}

fn take_releases(released: &ReleaseQueue) -> Result<Vec<u64>, RuntimeError> {
    let mut released = released.0.lock().map_err(|_| {
        foreign_error(
            ForeignErrorKind::HostUnavailable,
            "Python release queue lock was poisoned",
        )
    })?;
    Ok(std::mem::take(&mut *released))
}

impl ForeignAdapter for PythonAdapter {
    fn visit_retained_values(&self, visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        let callbacks = self.callbacks.try_borrow().ok()?;
        if !callbacks.is_empty() {
            // Callback registrations retain RuntimeContexts as well as Values.
            // Their recursively injected services are not enumerable through
            // this adapter alone; never pretend callback values are all roots.
            return None;
        }
        for request in self.nested_isolated_calls.try_borrow().ok()?.iter() {
            for value in &request.call.arguments {
                visitor(value)?;
            }
        }
        Some(())
    }
    fn descriptor(&self) -> ForeignAdapterDescriptor {
        ForeignAdapterDescriptor {
            adapter: runmat_types::ForeignAdapterId::new(PYTHON_ADAPTER_ID)
                .expect("the built-in Python adapter identity is valid"),
            version: PYTHON_ADAPTER_VERSION,
            capabilities: BTreeSet::from([CapabilityRequirement::ForeignRuntime]),
            foreign_capabilities: BTreeSet::from([
                ForeignCapability::Invoke,
                ForeignCapability::Read,
                ForeignCapability::Write,
                ForeignCapability::Callback,
                ForeignCapability::Transfer,
                ForeignCapability::ZeroCopy,
            ]),
            artifact_identities: self
                .configuration
                .borrow()
                .artifact_identities
                .iter()
                .map(|identity| {
                    runmat_types::ForeignArtifactIdentity::new(identity.clone())
                        .expect("installed Python artifact identities are canonical")
                })
                .collect(),
            supports_wasm: false,
            supports_host_bridge: false,
            execution_stack: runmat_types::ExecutionStackRequirement::Process,
        }
    }

    fn invoke(&self, context: RuntimeContext, call: ForeignCall) -> ForeignAdapterFuture {
        if self.retirement_requested.get() || self.project_retirement.is_pending() {
            let error = invalid_call("Python selected adapter is retiring");
            return Box::pin(async move { ForeignCallCompletion::invoked(Err(error)) });
        }
        let mode = self.configuration.borrow().execution_mode;
        if matches!(call.symbol.as_str(), "status" | "configure")
            || (mode == PythonExecutionMode::InProcess && call.symbol == "terminate")
        {
            let result = self
                .invoke_control_now(Some(&context), call)
                .and_then(|sequence| {
                    crate::execution::RootedValueSequence::in_context(sequence, &context)
                });
            return Box::pin(async move { ForeignCallCompletion::invoked(result) });
        }
        if mode == PythonExecutionMode::InProcess {
            let Some(owner) = self.self_weak.upgrade() else {
                let error = invalid_call("Python adapter owner is unavailable");
                return Box::pin(async move { ForeignCallCompletion::invoked(Err(error)) });
            };
            return Box::pin(async move {
                ForeignCallCompletion::invoked(owner.invoke_in_process(context, call).await)
            });
        }
        if call.symbol == "terminate" {
            let state = self.isolated_state();
            let arguments = call.arguments;
            return Box::pin(async move {
                let result = terminate_isolated(state, Some(context.clone()), arguments)
                    .await
                    .and_then(super::super::single_output_sequence);
                ForeignCallCompletion::invoked(result.and_then(|sequence| {
                    crate::execution::RootedValueSequence::in_context(sequence, &context)
                }))
            });
        }
        let state = self.isolated_state();
        Box::pin(async move {
            ForeignCallCompletion::invoked(invoke_isolated(state, context, call).await)
        })
    }

    fn is_isolated(&self) -> bool {
        self.configuration.borrow().execution_mode == PythonExecutionMode::OutOfProcess
    }
}

fn discovery_request(configuration: &PythonRuntimeConfiguration) -> PythonDiscoveryRequest {
    PythonDiscoveryRequest {
        executable: configuration.executable.clone(),
        version: configuration.version,
        minimum_version: configuration.minimum_version,
        maximum_version: configuration.maximum_version,
        exact_version: configuration.exact_version,
        required_abi_tag: configuration.required_abi_tag.clone(),
        required_platform_tag: configuration.required_platform_tag.clone(),
    }
}

fn policy(mode: PythonExecutionMode) -> ForeignExecutionPolicy {
    match mode {
        PythonExecutionMode::InProcess => ForeignExecutionPolicy::trusted_in_process(),
        PythonExecutionMode::OutOfProcess => ForeignExecutionPolicy {
            trust: super::super::ForeignTrust::Trusted,
            isolation: super::super::ForeignIsolation::IsolatedProcess,
        },
    }
}

fn validate_bundle_environment(
    bundle: &PythonArtifactBundle,
    configuration: &PythonRuntimeConfiguration,
) -> Result<(), RuntimeError> {
    let installation =
        discover_python(&discovery_request(configuration)).map_err(python_runtime_error)?;
    if let Some(required) = &bundle.environment {
        if required.implementation != "cpython"
            || required.version != installation.version
            || required.abi_tag != installation.abi_tag
            || required.platform_tag != installation.platform_tag
            || required.execution_mode != configuration.execution_mode
        {
            return Err(invalid_call(format!(
                "Python artifact environment requires {} {} ({}, {}) in {:?} mode, but this session resolved {} {} ({}, {}) in {:?} mode",
                required.implementation,
                required.version,
                required.abi_tag,
                required.platform_tag,
                required.execution_mode,
                installation.implementation,
                installation.version,
                installation.abi_tag,
                installation.platform_tag,
                configuration.execution_mode
            )));
        }
    }
    Ok(())
}

fn pin_configuration_to_bundle_environment(
    configuration: &mut PythonRuntimeConfiguration,
    bundle: &PythonArtifactBundle,
) {
    let Some(environment) = bundle.environment.as_ref() else {
        return;
    };
    configuration.version = Some((environment.version.major, environment.version.minor));
    configuration.minimum_version = (environment.version.major, environment.version.minor);
    configuration.maximum_version = Some((environment.version.major, environment.version.minor));
    configuration.execution_mode = environment.execution_mode;
    configuration.exact_version = Some(environment.version);
    configuration.required_abi_tag = Some(environment.abi_tag.clone());
    configuration.required_platform_tag = Some(environment.platform_tag.clone());
}

#[cfg(test)]
fn string_argument(value: Option<Value>, label: &str) -> Result<String, RuntimeError> {
    match value {
        Some(value) => value_text_scalar_string(&value)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| invalid_call(format!("{label} must be non-empty text"))),
        None => Err(invalid_call(format!("{label} is required"))),
    }
}

fn string_argument_ref(value: Option<&Value>, label: &str) -> Result<String, RuntimeError> {
    value
        .and_then(value_text_scalar_string)
        .ok_or_else(|| invalid_call(format!("{label} must be text")))
}

#[cfg(test)]
fn output_names(value: Option<Value>) -> Result<Vec<String>, RuntimeError> {
    match value {
        None => Ok(Vec::new()),
        Some(Value::String(value)) => value
            .into_text()
            .map(|text| vec![text.into_string_unbounded()])
            .ok_or_else(|| invalid_call("Python output names must be text")),
        Some(Value::CharArray(value)) => value_text_scalar_string(&Value::CharArray(value))
            .map(|value| vec![value])
            .ok_or_else(|| invalid_call("Python outputs must be text")),
        Some(Value::StringArray(value)) => value
            .data()
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid_call("Python output names must be text"))
            })
            .collect(),
        Some(Value::Cell(value)) => value
            .data()
            .iter()
            .map(|value| {
                value_text_scalar_string(value)
                    .ok_or_else(|| invalid_call("Python output names must be text"))
            })
            .collect(),
        Some(_) => Err(invalid_call("Python outputs must be text")),
    }
}

pub(super) fn output_names_ref(value: Option<&Value>) -> Result<Vec<String>, RuntimeError> {
    match value {
        None => Ok(Vec::new()),
        Some(Value::String(value)) => value
            .as_str()
            .map(|text| vec![text.to_owned()])
            .ok_or_else(|| invalid_call("Python output names must be text")),
        Some(Value::CharArray(value)) => value_text_scalar_string(&Value::CharArray(value.clone()))
            .map(|value| vec![value])
            .ok_or_else(|| invalid_call("Python outputs must be text")),
        Some(Value::StringArray(value)) => value
            .data()
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid_call("Python output names must be text"))
            })
            .collect(),
        Some(Value::Cell(value)) => value
            .data()
            .iter()
            .map(|value| {
                value_text_scalar_string(value)
                    .ok_or_else(|| invalid_call("Python output names must be text"))
            })
            .collect(),
        Some(_) => Err(invalid_call("Python outputs must be text")),
    }
}

#[cfg(test)]
fn split_file_inputs(arguments: Vec<Value>) -> Result<(Vec<String>, Vec<Value>), RuntimeError> {
    if arguments.len() >= 2 {
        if let Some(position) = arguments.iter().position(|value| {
            value_text_scalar_string(value)
                .is_some_and(|value| value.eq_ignore_ascii_case("Arguments"))
        }) {
            let Some(Value::Cell(values)) = arguments.get(position + 1) else {
                return Err(invalid_call(
                    "pyrunfile Arguments must be a cell array of text",
                ));
            };
            let script_arguments = values
                .data()
                .iter()
                .map(|value| {
                    value_text_scalar_string(value)
                        .ok_or_else(|| invalid_call("pyrunfile Arguments must contain text"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut inputs = arguments;
            inputs.drain(position..=position + 1);
            return Ok((script_arguments, inputs));
        }
    }
    Ok((Vec::new(), arguments))
}

#[cfg(test)]
fn python_index(value: Option<Value>) -> Result<PythonValue, RuntimeError> {
    let value = value.ok_or_else(|| invalid_call("Python index is required"))?;
    let one_based = match value {
        Value::Int(value) => {
            let index = value
                .try_to_u64()
                .and_then(|value| value.checked_sub(1))
                .ok_or_else(|| {
                    invalid_call("Python positional indices must be positive integers")
                })?;
            return Ok(PythonValue::Unsigned(index));
        }
        Value::Num(value) => value,
        _ => return value_to_python(value),
    };
    if !one_based.is_finite()
        || one_based.fract() != 0.0
        || one_based < 1.0
        || one_based >= u64::MAX as f64
    {
        return Err(invalid_call(
            "Python positional indices must be positive integers",
        ));
    }
    Ok(PythonValue::Unsigned(one_based as u64 - 1))
}

pub(super) fn python_index_ref(value: Option<&Value>) -> Result<PythonValue, RuntimeError> {
    let value = value.ok_or_else(|| invalid_call("Python index is required"))?;
    let one_based = match value {
        Value::Int(value) => {
            let index = value
                .try_to_u64()
                .and_then(|value| value.checked_sub(1))
                .ok_or_else(|| {
                    invalid_call("Python positional indices must be positive integers")
                })?;
            return Ok(PythonValue::Unsigned(index));
        }
        Value::Num(value) => *value,
        _ => return super::conversion::value_ref_to_python(value),
    };
    if !one_based.is_finite()
        || one_based.fract() != 0.0
        || one_based < 1.0
        || one_based >= u64::MAX as f64
    {
        return Err(invalid_call(
            "Python positional indices must be positive integers",
        ));
    }
    Ok(PythonValue::Unsigned(one_based as u64 - 1))
}

#[cfg(test)]
fn python_indices(values: Vec<Value>) -> Result<PythonValue, RuntimeError> {
    if values.is_empty() {
        return Err(invalid_call("Python indexing requires at least one index"));
    }
    let mut indices = values
        .into_iter()
        .map(|value| python_index(Some(value)))
        .collect::<Result<Vec<_>, _>>()?;
    if indices.len() == 1 {
        Ok(indices.pop().expect("one index"))
    } else {
        Ok(PythonValue::Tuple(indices))
    }
}

#[cfg(test)]
fn split_item_assignment_arguments(
    mut arguments: Vec<Value>,
) -> Result<(Vec<Value>, Value), RuntimeError> {
    let value = arguments
        .pop()
        .ok_or_else(|| invalid_call("Python item assignment requires a value"))?;
    if arguments.is_empty() {
        return Err(invalid_call("Python indexing requires at least one index"));
    }
    Ok((arguments, value))
}

fn parse_version_pair(value: &str) -> Result<(u16, u16), RuntimeError> {
    let mut parts = value.trim_start_matches("Python ").split('.');
    let major = parts
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| invalid_call("Python Version must identify a major and minor release"))?;
    let minor = parts
        .next()
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| invalid_call("Python Version must identify a major and minor release"))?;
    Ok((major, minor))
}

fn python_runtime_error(error: PythonError) -> RuntimeError {
    let type_name = error
        .type_name
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || *character == '_')
        .collect::<String>();
    let message = if error.formatted_traceback.is_empty() {
        format!("{}: {}", error.type_name, error.message)
    } else {
        format!(
            "{}: {}\n{}",
            error.type_name, error.message, error.formatted_traceback
        )
    };
    build_runtime_error(message)
        .with_builtin("python")
        .with_identifier(format!("RunMat:Python:{type_name}"))
        .with_source(error)
        .build()
}

fn python_artifact_error(error: runmat_python::PythonArtifactError) -> RuntimeError {
    foreign_error(ForeignErrorKind::InvalidManifest, error.to_string())
}

fn invalid_call(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin("python")
        .with_identifier("RunMat:Foreign:InvalidCall")
        .build()
}

#[cfg(test)]
#[path = "adapter/text_tests.rs"]
mod text_tests;

#[cfg(test)]
mod tests;
