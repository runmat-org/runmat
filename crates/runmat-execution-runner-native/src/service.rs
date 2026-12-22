use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use runmat_execution::{
    CancellationReason, ExecutionHandleSnapshot, ExecutionHandleState, ExecutionScopeId,
    FutureHandle, FutureId, JobHandle, OutputContract, PoolBackend, PoolHandle, PoolRequest,
    PoolSnapshot, PoolState, TaskHandle, TaskId, TaskResultClaim,
};
use runmat_runtime::execution::{
    AwaitAction, DeferredCall, DurableJobOptions, ExecutionServiceError, GraphResultReceipt,
    RuntimeExecutionServices, SpmdExecutionMode,
};
use runmat_value::{Value, ValueSequence};

use crate::config::fresh_scope_id;
use crate::driver::{LocalDriver, TaskCompletion};
mod parquet;
use crate::durable::DurableJobBridge;
use crate::{NativeExecutionConfig, NativeExecutionResult};

mod future_table;
mod materialization;
mod output;
mod job_output;
mod job_receipt;
mod job_stores;
mod spmd;
mod test_class_groups;
use future_table::FutureTable;
use job_receipt::{DurableJobReceipt, JobResultAuthority};

static NEXT_NATIVE_SCOPE: AtomicU64 = AtomicU64::new(1);

enum FutureState {
    Deferred(Rc<DeferredCall>),
    ExecutingInCaller,
    Materializing(materialization::Reservation),
    Running(RunningCompletion),
    // Graph cancellation is requested, but its selected receipt and host
    // resources remain owned until the process driver reports retirement.
    CancellingGraph(RunningCompletion),
    GraphResolved {
        result: Result<runmat_runtime::execution::RootedValueSequence, ExecutionServiceError>,
        receipt: Rc<dyn GraphResultReceipt>,
    },
    Completed(Result<runmat_runtime::execution::RootedValueSequence, ExecutionServiceError>),
    Cancelled,
}

enum RunningCompletion {
    Direct {
        completion: Arc<TaskCompletion>,
        output: Rc<RefCell<output::CallerOutput>>,
    },
    Graph {
        completion: Arc<TaskCompletion>,
        receipt: Rc<dyn GraphResultReceipt>,
        output: Rc<RefCell<output::CallerOutput>>,
    },
}

impl FutureState {
    /// Once an outcome exists, cancellation cannot rewrite it through another
    /// handle. A retained Running completion may already be terminal before
    /// its first await decodes the result. This check does not certify physical
    /// retirement: even an unverified terminal keeps its existing exact owner.
    fn has_terminal_outcome(&self) -> bool {
        match self {
            Self::Completed(_) | Self::GraphResolved { .. } | Self::Cancelled => true,
            Self::Running(running) => running.completion().verified_terminal().is_some(),
            Self::Deferred(_)
            | Self::ExecutingInCaller
            | Self::Materializing(_)
            | Self::CancellingGraph(_) => false,
        }
    }
}

impl RunningCompletion {
    fn new(completion: Arc<TaskCompletion>, receipt: Option<Rc<dyn GraphResultReceipt>>) -> Self {
        let output = Rc::new(RefCell::new(output::CallerOutput::default()));
        match receipt {
            Some(receipt) => Self::Graph {
                completion,
                receipt,
                output,
            },
            None => Self::Direct { completion, output },
        }
    }

    fn completion(&self) -> &Arc<TaskCompletion> {
        match self {
            Self::Direct { completion, .. } | Self::Graph { completion, .. } => completion,
        }
    }

    fn output(&self) -> &Rc<RefCell<output::CallerOutput>> {
        match self {
            Self::Direct { output, .. } | Self::Graph { output, .. } => output,
        }
    }
}

struct TaskRecord {
    future_id: FutureId,
    generation: u64,
    read: bool,
    claimed: bool,
    completion_order: Option<u64>,
    retention: runmat_runtime::execution::TaskRetention,
    callback_completion: Option<Arc<TaskCompletion>>,
}

struct State {
    next_future: u64,
    next_task: u64,
    next_materialization: u64,
    futures: FutureTable,
    cancelling_graphs: Vec<FutureId>,
    tasks: HashMap<TaskId, TaskRecord>,
    durable_jobs: HashMap<runmat_execution::JobId, Rc<DurableJobReceipt>>,
    /// Job stores other than the default one (MATLAB cluster
    /// `JobStorageLocation`), each with its own supervisor bridge.
    job_stores: HashMap<std::path::PathBuf, DurableJobBridge>,
    /// Jobs this session reached in a non-default store.
    store_jobs: HashMap<runmat_execution::JobId, std::path::PathBuf>,
    /// Supervisor profile of an explicitly selected client; other stores
    /// reuse it. `None` resolves the current executable's profile.
    store_template: Option<crate::supervisor::LocalSupervisorConfig>,
    pool_generation: u64,
    pool_open: bool,
    background: Option<Arc<crate::driver::threads::Workers>>,
    pool_backend: PoolBackend,
    threads: Option<Arc<crate::driver::threads::Workers>>,
    pool_attachments: Option<Arc<crate::pool_attachments::PoolAttachmentSnapshot>>,
}

pub struct NativeExecutionService {
    scope_id: ExecutionScopeId,
    driver: Arc<LocalDriver>,
    durable: DurableJobBridge,
    selected_script_jobs: bool,
    staged_test_plugin_waves: bool,
    selected_script_project: Option<runmat_config::runtime::ClusterRuntimePolicy>,
    local_job_resources: runmat_execution::resource::ResourceRequest,
    /// Durable job store root of the supervisor this service submits to.
    job_storage_location: Option<std::path::PathBuf>,
    selected_parquet_worker: bool,
    remote_jobs: Option<crate::remote_jobs::RemoteJobs>,
    state: Mutex<State>,
}

/// One authored test plugin assignment a native worker runs: the frozen run it belongs to, its
/// plan, the assignment and the evidence its receipt records.
#[doc(hidden)]
pub struct StagedTestPluginAssignment<'a> {
    pub snapshot: &'a runmat_test::discovery::FrozenTestRunSnapshot,
    pub plan: &'a runmat_test::plan::TestPlan,
    pub assignment: runmat_test::result::ParallelTestAssignment,
    pub options: runmat_test::result::TestEvidenceOptions,
}

impl NativeExecutionService {
    /// Enable only for the current native application binary when it
    /// handles the dedicated Parquet marker before ordinary session setup.
    pub fn with_selected_parquet_worker(mut self) -> Self {
        self.selected_parquet_worker = true;
        self
    }

    /// Opt in this fixture host only. Ordinary runtime and remote services do
    /// not acquire authored-plugin admission by opening a pool.
    #[doc(hidden)]
    pub fn with_staged_test_plugin_waves(mut self) -> Self {
        self.staged_test_plugin_waves = true;
        self
    }

    #[doc(hidden)]
    pub async fn execute_staged_test_plugin_assignment(
        &self,
        pool: PoolHandle,
        selected: StagedTestPluginAssignment<'_>,
        receivers: runmat_execution::value::PortableSelectedCode,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<
        (
            runmat_test::result::ObservedTestAssignment,
            runmat_test_runner_execution::FinalizedPluginBuffer,
        ),
        ExecutionServiceError,
    > {
        if !self.staged_test_plugin_waves || runtime.execution_assignment().is_some() {
            return Err(ExecutionServiceError::ForeignScope);
        }
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected authored test plugin",
            "the native worker needs exact receiver and settled plan storage",
        )?;
        let StagedTestPluginAssignment {
            snapshot,
            plan,
            assignment,
            options,
        } = selected;
        let submission =
            runmat_test_runner::worker::RunSubmission::new(plan.clone(), snapshot.clone())
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        let cancellation = runtime.cancellation();
        let wave = test_class_groups::Wave {
            submission,
            assignments: vec![assignment],
            evidence: Some(options),
            plugin: Some(test_class_groups::PluginWave {
                receivers,
                first_group: 1,
                num_groups: 1,
            }),
        };
        let mut selected =
            runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || {
                test_class_groups::execute(self, pool, wave, runtime, cancellation)
            })?
            .await?;
        if selected.len() != 1 {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        match selected.pop() {
            Some(test_class_groups::WaveResult::WithPlugin(receipt, buffer)) => {
                Ok((receipt, buffer))
            }
            _ => Err(ExecutionServiceError::InvalidOutputContract),
        }
    }

    fn submit_selected_graph_job(
        &self,
        call: &DeferredCall,
        options: DurableJobOptions,
        outputs: OutputContract,
        attachments: Option<crate::durable::PendingGraphAttachments>,
    ) -> Result<JobHandle, ExecutionServiceError> {
        let target = runmat_execution_artifact::ProgramTarget::portable(format!(
            "{}-{}-interpreter-bytecode-v2",
            std::env::consts::ARCH,
            std::env::consts::OS
        ));
        let (_, mut request, receipt) = runmat_vm::materialize_deferred_graph_call(
            call,
            outputs.clone(),
            target,
            runmat_execution::value::ValueLimits::default(),
        )?;
        // A local Function job starts in its `CurrentFolder`, as a Script
        // job does; the worker installs the job's local services there.
        // Its `Pool` travels the same way; the worker opens that pool.
        // The cluster's `NumThreads` travels the same way; the worker
        // starts the job with that many computational threads.
        if options.current_folder.is_some() || options.pool.is_some() {
            let controls = request.invocation_controls.get_or_insert_with(|| {
                runmat_execution_artifact::GraphInvocationControls {
                    environment: call.environment.clone(),
                    console: call.console,
                    current_folder: None,
                    pool: None,
                    num_threads: None,
                    task_hooks: Vec::new(),
                }
            });
            if let Some(folder) = &options.current_folder {
                controls.current_folder = Some(folder.clone());
            }
            if options.pool.is_some() {
                controls.pool = options.pool;
            }
        }
        if options.num_threads.is_some() {
            request
                .invocation_controls
                .get_or_insert_with(|| runmat_execution_artifact::GraphInvocationControls {
                    environment: call.environment.clone(),
                    console: call.console,
                    ..Default::default()
                })
                .num_threads = options.num_threads;
        }
        // Task hooks the client found below AttachedFiles travel the same
        // way; the worker runs one only when AttachedFiles has none.
        if !options.task_hooks.is_empty() {
            request
                .invocation_controls
                .get_or_insert_with(|| runmat_execution_artifact::GraphInvocationControls {
                    environment: call.environment.clone(),
                    console: call.console,
                    ..Default::default()
                })
                .task_hooks = options.task_hooks.clone();
        }
        if options.current_folder.is_some()
            || options.pool.is_some()
            || options.num_threads.is_some()
            || !options.task_hooks.is_empty()
        {
            request.schema_version = request
                .schema_version
                .max(runmat_execution::value::GRAPH_REQUEST_SCHEMA_V14);
        }
        let store = options.job_storage_location.clone();
        let submitted =
            self.store_bridge(store.as_deref())?
                .submit_graph(request, options, attachments)?;
        self.record_store_job(submitted.handle.id, store.as_deref());
        if submitted.handle.outputs != outputs {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        self.retain_durable_receipt(submitted, JobResultAuthority::SelectedGraph(receipt))
            .map(|record| record.handle.clone())
    }

    pub fn with_remote_job_transport(
        mut self,
        transport: Rc<dyn crate::RemoteJobTransport>,
    ) -> Self {
        self.remote_jobs = Some(crate::remote_jobs::RemoteJobs::new(transport));
        self
    }
    fn sweep_completed_graph_cancellations(&self) {
        let mut state = self.state.lock().expect("native service poisoned");
        let retired = retire_verified_graph_cancellations(&mut state);
        drop(state);
        for task in &retired.callbacks {
            self.driver.release_completed_callback(*task);
        }
        drop(retired);
    }

    pub fn new(config: NativeExecutionConfig) -> NativeExecutionResult<Self> {
        Self::new_with_job_client(config, None)
    }

    pub(crate) fn new_with_selected_script_profile(
        config: NativeExecutionConfig,
        profile: crate::supervisor::LocalSupervisorConfig,
        project: Option<runmat_config::runtime::ClusterRuntimePolicy>,
    ) -> NativeExecutionResult<Self> {
        let client =
            crate::supervisor::LocalSupervisorClient::for_selected_script_profile(profile)?;
        let mut service = Self::new_with_job_client(config, Some(client))?;
        service.selected_script_project = project;
        Ok(service)
    }

    fn new_with_job_client(
        mut config: NativeExecutionConfig,
        client: Option<crate::supervisor::LocalSupervisorClient>,
    ) -> NativeExecutionResult<Self> {
        let nonce = NEXT_NATIVE_SCOPE.fetch_add(1, Ordering::Relaxed);
        let scope_id = fresh_scope_id(b"native-session", nonce);
        config.scope_store(scope_id);
        let local_job_resources = runmat_execution::resource::ResourceRequest {
            cpu_millicores: config.worker_cpu_millicores,
            memory_bytes: config.worker_memory_bytes,
            scratch_bytes: config.worker_scratch_bytes,
            max_wall_millis: 24 * 60 * 60 * 1000,
            max_artifact_bytes: u64::from(config.max_message_bytes),
            max_egress_bytes: 0,
            max_relay_bytes: 0,
            accelerators: vec![],
            required_capabilities: std::collections::BTreeSet::from([
                runmat_execution::resource::Capability::ProcessIsolation,
            ]),
        };
        // An explicit selected profile always admits Script jobs. The ordinary
        // host admits them when its own worker profile carries the V15 Script
        // capability; the durable bridge then issues the same admission for
        // the resolved supervisor profile.
        let job_storage_location = match &client {
            Some(client) => Some(client.paths().root.clone()),
            None => crate::supervisor::SupervisorPaths::platform_default()
                .ok()
                .map(|paths| paths.root),
        };
        let selected_script_jobs = client.is_some()
            || config
                .worker_capabilities
                .contains(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15);
        let driver = LocalDriver::new(config, scope_id)?;
        let store_template = client.as_ref().map(|client| client.config().clone());
        let durable = match client {
            Some(client) => DurableJobBridge::start_selected(client),
            None => DurableJobBridge::start(),
        }
        .map_err(|error| crate::NativeExecutionError::Configuration(error.to_string()))?;
        Ok(Self {
            scope_id,
            driver,
            durable,
            selected_script_jobs,
            staged_test_plugin_waves: false,
            selected_script_project: None,
            local_job_resources,
            job_storage_location,
            selected_parquet_worker: false,
            remote_jobs: None,
            state: Mutex::new(State {
                next_future: 0,
                next_task: 0,
                next_materialization: 0,
                futures: FutureTable::default(),
                cancelling_graphs: Vec::new(),
                tasks: HashMap::new(),
                durable_jobs: HashMap::new(),
                job_stores: HashMap::new(),
                store_jobs: HashMap::new(),
                store_template,
                pool_generation: 1,
                pool_open: false,
                background: None,
                threads: None,
                pool_backend: PoolBackend::LocalProcesses,
                pool_attachments: None,
            }),
        })
    }

    fn validate_scope(&self, scope_id: ExecutionScopeId) -> Result<(), ExecutionServiceError> {
        if scope_id == self.scope_id {
            Ok(())
        } else {
            Err(ExecutionServiceError::ForeignScope)
        }
    }

    fn thread_workers_for(
        &self,
        handle: Option<&PoolHandle>,
    ) -> Result<Option<Arc<crate::driver::threads::Workers>>, ExecutionServiceError> {
        let Some(handle) = handle else {
            return Ok(None);
        };
        self.validate_scope(handle.scope_id)?;
        let state = self.state.lock().expect("native service poisoned");
        if handle.is_background() {
            return state
                .background
                .clone()
                .map(Some)
                .ok_or(ExecutionServiceError::UnknownHandle);
        }
        if !state.pool_open
            || handle.id != self.driver.pool_id()
            || handle.generation != state.pool_generation
        {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        Ok(state.threads.clone())
    }
    fn pool_attachments_for(
        &self,
        handle: Option<&PoolHandle>,
    ) -> Result<Option<Arc<crate::pool_attachments::PoolAttachmentSnapshot>>, ExecutionServiceError>
    {
        let Some(handle) = handle else {
            return Ok(None);
        };
        self.validate_scope(handle.scope_id)?;
        if handle.is_background() {
            return Ok(None);
        }
        let state = self.state.lock().expect("native service poisoned");
        if !state.pool_open
            || handle.id != self.driver.pool_id()
            || handle.generation != state.pool_generation
        {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        Ok(state.pool_attachments.clone())
    }

    fn future_for_value(
        &self,
        value: Value,
    ) -> Result<
        Result<runmat_runtime::execution::FutureExecutionHandle, Value>,
        ExecutionServiceError,
    > {
        match value {
            Value::Future(handle) => {
                self.validate_scope(handle.scope_id)?;
                self.state
                    .lock()
                    .expect("native service poisoned")
                    .futures
                    .validate(&handle.id, &handle.outputs)?;
                Ok(Ok(handle.into()))
            }
            Value::Task(handle) => {
                self.validate_scope(handle.scope_id)?;
                let state = self.state.lock().expect("native service poisoned");
                let task = state
                    .tasks
                    .get(&handle.id)
                    .ok_or(ExecutionServiceError::UnknownHandle)?;
                if task.generation != handle.generation {
                    return Err(ExecutionServiceError::UnknownHandle);
                }
                state.futures.validate(&task.future_id, &handle.outputs)?;
                Ok(Ok(
                    runmat_runtime::execution::FutureExecutionHandle::from_task(
                        handle,
                        task.future_id,
                    ),
                ))
            }
            value => Ok(Err(value)),
        }
    }
}

impl RuntimeExecutionServices for NativeExecutionService {
    fn selected_parquet_pool(&self) -> Result<PoolSnapshot, ExecutionServiceError> {
        parquet::pool(self)
    }

    fn check_selected_parquet_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        parquet::check_handle(self, pool)
    }

    fn execute_selected_parquet_wave<'a>(
        &'a self,
        selected: &PoolHandle,
        inputs: Vec<runmat_runtime::execution::native_parquet::ParquetWorkInput<'a>>,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            Vec<Vec<runmat_runtime::execution::RootedValue>>,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        self.check_selected_parquet_pool(selected)?;
        let pool = parquet::pool(self)?;
        if pool.handle != *selected {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, || {
            parquet::run(self, pool, inputs, runtime)
        })
    }

    fn supports_script_jobs(&self) -> bool {
        self.selected_script_jobs
    }

    fn submit_script_in_context<'a>(
        &'a self,
        capture: Box<dyn runmat_runtime::execution::SelectedScriptSubmission>,
        options: DurableJobOptions,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            JobHandle,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        self.submit_script_capture_in_context(capture, options, Vec::new(), runtime)
    }

    fn submit_script_with_attachment_inputs_in_context<'a>(
        &'a self,
        capture: Box<dyn runmat_runtime::execution::SelectedScriptSubmission>,
        options: DurableJobOptions,
        paths: Vec<std::path::PathBuf>,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            JobHandle,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        self.submit_script_capture_in_context(capture, options, paths, runtime)
    }

    fn poll_named_job_in_context(
        &self,
        job: &runmat_value::SharedJobHandle,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<Option<Rc<runmat_runtime::execution::RootedNamedWorkspace>>, ExecutionServiceError>
    {
        self.poll_script_workspace_in_context(job, runtime)
    }
    fn visit_retained_values(&self, visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        if let Some(remote) = &self.remote_jobs {
            remote.visit_retained_values(visitor)?;
        }
        let mut state = self.state.try_lock().ok()?;
        let retired = retire_verified_graph_cancellations(&mut state);
        drop(state);
        for task in &retired.callbacks {
            self.driver.release_completed_callback(*task);
        }
        drop(retired);
        let state = self.state.try_lock().ok()?;
        for future in state.futures.values() {
            match future {
                FutureState::Deferred(call) => call.invocation.visit_retained_values(visitor)?,
                FutureState::Materializing(reservation) => {
                    reservation.call.invocation.visit_retained_values(visitor)?;
                }
                FutureState::Completed(Ok(sequence))
                | FutureState::GraphResolved {
                    result: Ok(sequence),
                    ..
                } => {
                    for value in sequence.value().iter() {
                        visitor(value)?;
                    }
                }
                // Running workers retain serialized ValuePayload/AttemptSuccess,
                // never this process's resident Value handles.
                FutureState::Running(_)
                | FutureState::CancellingGraph(_)
                | FutureState::ExecutingInCaller
                | FutureState::Completed(Err(_))
                | FutureState::GraphResolved { result: Err(_), .. }
                | FutureState::Cancelled => {}
            }
        }
        for job in state.durable_jobs.values() {
            // Root leases protect collection; alias visibility also has to
            // expose these cached values before an ownership-sensitive move.
            let terminal = job.terminal.try_borrow().ok()?;
            if let Some(Ok(sequence)) = terminal.as_ref() {
                for value in sequence.value().iter() {
                    visitor(value)?;
                }
            }
            let workspace = job.workspace_terminal.try_borrow().ok()?;
            if let Some(Ok(workspace)) = workspace.as_ref() {
                workspace.visit_retained_values(visitor)?;
            }
        }
        Some(())
    }

    fn scope_id(&self) -> ExecutionScopeId {
        self.scope_id
    }

    fn spmd_execution_mode(&self) -> SpmdExecutionMode {
        SpmdExecutionMode::IsolatedWorkers
    }

    fn queue_hub(&self) -> Option<Arc<runmat_runtime::parallel::queue::Hub>> {
        Some(self.driver.queue_hub())
    }

    fn background_pool(&self) -> Result<PoolSnapshot, ExecutionServiceError> {
        let mut state = self.state.lock().expect("native service poisoned");
        let workers = self
            .driver
            .active_workers()
            .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        if state.background.is_none() {
            state.background = Some(state.threads.clone().unwrap_or_default());
        }
        Ok(PoolSnapshot {
            handle: PoolHandle::background(self.scope_id),
            backend: PoolBackend::LocalThreads,
            workers,
            state: PoolState::Ready,
        })
    }

    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        let state = self.state.lock().expect("native service poisoned");
        if !state.pool_open {
            return Ok(None);
        }
        let workers = self
            .driver
            .active_workers()
            .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        Ok(Some(PoolSnapshot {
            handle: PoolHandle {
                id: self.driver.pool_id(),
                scope_id: self.scope_id,
                generation: state.pool_generation,
            },
            backend: state.pool_backend,
            workers,
            state: PoolState::Ready,
        }))
    }

    fn ensure_pool(&self, request: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError> {
        let backend = {
            let state = self.state.lock().expect("native service poisoned");
            let backend = request.backend.unwrap_or(if state.pool_open {
                state.pool_backend
            } else {
                PoolBackend::LocalProcesses
            });
            if !matches!(
                backend,
                PoolBackend::LocalProcesses | PoolBackend::LocalThreads
            ) {
                return Err(ExecutionServiceError::Failed(
                    "select a local process or thread pool".into(),
                ));
            }
            if state.pool_open && state.pool_backend != backend {
                return Err(ExecutionServiceError::Failed(
                    "close the active pool before changing its backend".into(),
                ));
            }
            backend
        };
        if request.workers.is_none() {
            let state = self.state.lock().expect("native service poisoned");
            if state.pool_open {
                let generation = state.pool_generation;
                drop(state);
                let workers = self
                    .driver
                    .active_workers()
                    .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
                return Ok(PoolSnapshot {
                    handle: PoolHandle {
                        id: self.driver.pool_id(),
                        scope_id: self.scope_id,
                        generation,
                    },
                    backend,
                    workers,
                    state: PoolState::Ready,
                });
            }
        }
        let workers = request.workers.unwrap_or_else(|| self.driver.max_workers());
        let (previous_workers, generation, attachments) = {
            let state = self.state.lock().expect("native service poisoned");
            let workers = if state.pool_open {
                Some(
                    self.driver
                        .active_workers()
                        .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?,
                )
            } else {
                None
            };
            (
                workers,
                state.pool_generation,
                state.pool_attachments.clone(),
            )
        };
        let resized = previous_workers.is_some_and(|previous| previous != workers);
        let successor = if resized {
            let generation = generation
                .checked_add(1)
                .ok_or(ExecutionServiceError::UnknownHandle)?;
            let next = attachments
                .as_deref()
                .map(|data| self.driver.reissue_pool_attachments(data, generation))
                .transpose()
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
            Some((generation, next.map(Arc::new)))
        } else {
            None
        };
        self.driver
            .resize_pool(request.workers)
            .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        // Pool tasks submitted from now on start with the opening cluster's
        // `NumThreads` (automatic for a pool opened without a cluster).
        self.driver.set_pool_num_threads(request.num_threads);
        let mut state = self.state.lock().expect("native service poisoned");
        if let Some((generation, attachments)) = successor {
            state.pool_generation = generation;
            state.pool_attachments = attachments;
        }
        if backend == PoolBackend::LocalThreads && state.threads.is_none() {
            state.threads = Some(state.background.clone().unwrap_or_default());
        }
        state.pool_backend = backend;
        state.pool_open = true;
        Ok(PoolSnapshot {
            handle: PoolHandle {
                id: self.driver.pool_id(),
                scope_id: self.scope_id,
                generation: state.pool_generation,
            },
            backend,
            workers,
            state: PoolState::Ready,
        })
    }

    fn ensure_pool_with_attachment_inputs<'a>(
        &'a self,
        request: PoolRequest,
        minimum: Option<u32>,
        paths: Vec<std::path::PathBuf>,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            PoolSnapshot,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        if request
            .backend
            .is_some_and(|backend| backend != PoolBackend::LocalProcesses)
        {
            return Err(ExecutionServiceError::Failed(
                "AttachedFiles requires a local process pool".into(),
            ));
        }
        let workers = request.workers.unwrap_or_else(|| self.driver.max_workers());
        let workers = match minimum {
            Some(minimum)
                if minimum > 0 && minimum <= workers && minimum <= self.driver.max_workers() =>
            {
                workers.min(self.driver.max_workers())
            }
            Some(_) => {
                return Err(ExecutionServiceError::Failed(
                    "the requested worker range exceeds this session's process pool capacity"
                        .into(),
                ))
            }
            None if workers > 0 && workers <= self.driver.max_workers() => workers,
            None => {
                return Err(ExecutionServiceError::Failed(
                    "the requested worker count exceeds this session's process pool capacity"
                        .into(),
                ))
            }
        };
        let pool = {
            let state = self.state.lock().expect("native service poisoned");
            if state.pool_open {
                return Err(ExecutionServiceError::Failed(
                    "AttachedFiles can only be specified when opening a new local process pool"
                        .into(),
                ));
            }
            PoolHandle {
                id: self.driver.pool_id(),
                scope_id: self.scope_id,
                generation: state.pool_generation,
            }
        };
        let num_threads = request.num_threads;
        let original = runtime.cancellation();
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            let sink = crate::attachment_objects::NativeAttachmentSink {
                store: self.driver.object_store(),
                total: self.local_job_resources.scratch_bytes,
            };
            let captured =
                runmat_runtime::execution::CapturedExplicitGraphAttachments::capture_streamed_data(
                    runtime, original, paths, &sink,
                )
                .await?;
            let (original, files) = captured.into_sources();
            let files = crate::supervisor::ExplicitGraphTaskHooks::from_capture(files)
                .map_err(ExecutionServiceError::Failed)?;
            {
                let state = self.state.lock().expect("native service poisoned");
                if state.pool_open || state.pool_generation != pool.generation {
                    return Err(ExecutionServiceError::UnknownHandle);
                }
            }
            let selected = self
                .driver
                .prepare_pool_attachments(pool.clone(), files)
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
            if original.is_cancelled() {
                return Err(ExecutionServiceError::Cancelled);
            }
            let mut state = self.state.lock().expect("native service poisoned");
            if state.pool_open || state.pool_generation != pool.generation {
                return Err(ExecutionServiceError::UnknownHandle);
            }
            self.driver
                .resize_pool(Some(workers))
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
            self.driver.set_pool_num_threads(num_threads);
            state.pool_attachments = Some(Arc::new(selected));
            state.pool_open = true;
            Ok(PoolSnapshot {
                handle: pool,
                backend: PoolBackend::LocalProcesses,
                workers,
                state: PoolState::Ready,
            })
        })
    }

    fn ensure_pool_range(
        &self,
        backend: Option<PoolBackend>,
        minimum: u32,
        maximum: u32,
        num_threads: Option<u32>,
    ) -> Result<PoolSnapshot, ExecutionServiceError> {
        let workers = maximum.min(self.driver.max_workers());
        if minimum == 0 || minimum > maximum || workers < minimum {
            return Err(ExecutionServiceError::Failed(
                "the requested worker range exceeds this session's local pool capacity".into(),
            ));
        }
        self.ensure_pool(PoolRequest {
            num_threads,
            backend,
            workers: Some(workers),
        })
    }

    fn close_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        self.validate_scope(pool.scope_id)?;
        let mut state = self.state.lock().expect("native service poisoned");
        if !state.pool_open
            || pool.id != self.driver.pool_id()
            || pool.generation != state.pool_generation
        {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        let successor = state
            .pool_generation
            .checked_add(1)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        let retirement = self
            .driver
            .prepare_pool_retirement(CancellationReason::User)
            .map_err(|error| ExecutionServiceError::Infrastructure(error.to_string()))?;
        state.pool_generation = successor;
        // The background queue can still own these OS threads.
        let threads = state.threads.take().filter(|_| state.background.is_none());
        state.pool_open = false;
        state.pool_backend = PoolBackend::LocalProcesses;
        let old_attachments = state.pool_attachments.take();
        for future in state.futures.values_mut() {
            if let FutureState::Materializing(reservation) = future {
                if !reservation.background {
                    reservation.cancelled = true;
                }
            }
        }
        drop(state);
        self.driver.publish_cancellation(retirement);
        if let Some(workers) = threads {
            workers.close();
        }
        drop(old_attachments);
        Ok(())
    }

    fn execute_spmd_gang<'a>(
        &'a self,
        call: runmat_runtime::execution::SpmdGangCall,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            runmat_runtime::execution::SpmdGangResults,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || {
            spmd::execute(self, call, runtime)
        })
    }

    fn requires_program_capture(&self) -> bool {
        true
    }

    fn supports_test_parallel_waves(&self) -> bool {
        true
    }

    fn execute_test_parallel_wave<'a>(
        &'a self,
        pool: PoolHandle,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        plan: &runmat_test::plan::TestPlan,
        assignments: &[runmat_test::result::ParallelTestAssignment],
        evidence: Option<runmat_test::result::TestEvidenceOptions>,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            Vec<runmat_test::result::ObservedTestAssignment>,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        let cancellation = runtime.cancellation();
        runmat_runtime::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "parallel test wave",
            "test processes need frozen sources and bounded complete worker receipts",
        )?;
        let submission =
            runmat_test_runner::worker::RunSubmission::new(plan.clone(), snapshot.clone())
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        let assignments = assignments.to_vec();
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            let wave = test_class_groups::Wave {
                submission,
                assignments,
                evidence,
                plugin: None,
            };
            test_class_groups::execute(self, pool, wave, runtime, cancellation)
                .await?
                .into_iter()
                .map(|result| match result {
                    test_class_groups::WaveResult::Ordinary(receipt) => Ok(receipt),
                    _ => Err(ExecutionServiceError::InvalidOutputContract),
                })
                .collect()
        })
    }

    fn supports_callback_batches(&self) -> bool {
        true
    }
    fn submit_callback_batch(
        &self,
        calls: Vec<DeferredCall>,
        pool: &PoolHandle,
        cancellation: runmat_execution::cancellation::CancellationToken,
    ) -> Result<Vec<TaskHandle>, ExecutionServiceError> {
        materialization::submit_callback_batch(self, calls, pool, cancellation, None)
    }
    fn submit_callback_batch_in_context(
        &self,
        calls: Vec<DeferredCall>,
        pool: &PoolHandle,
        cancellation: runmat_execution::cancellation::CancellationToken,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<Vec<TaskHandle>, ExecutionServiceError> {
        self.driver
            .bind_console_parent(runtime, calls.iter().any(|call| call.console.is_some()))?;
        let owner =
            runmat_runtime::context::host_allocation::HostControlAllocationOwner::capture(runtime)
                .map_err(|error| {
                    runmat_runtime::context::host_allocation::host_allocation_runtime_error(
                        Some(runtime),
                        "RunMat:parallel:CpuControl",
                        "native callback control admission",
                        error,
                    )
                })?;
        materialization::submit_callback_batch(self, calls, pool, cancellation, owner)
    }
    fn release_callback_batch(&self, tasks: &[TaskHandle]) -> Result<(), ExecutionServiceError> {
        materialization::release_callback_batch(self, tasks)
    }
    fn wait_pending<'a>(
        &'a self,
        value: &Value,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        Option<
            runmat_runtime::execution::AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>,
        >,
        ExecutionServiceError,
    > {
        if let Value::Job(handle) = value {
            if let Some(remote) = &self.remote_jobs {
                if let Some(record) = remote.receipt(handle)? {
                    return remote.wait(record, runtime).map(Some);
                }
            }
            job_output::require_local_bridge_workspace(runtime)?;
            let record = self.durable_receipt(handle)?;
            return Ok(Some(job_output::wait(
                record,
                self.job_bridge(handle.id)?,
                handle.clone(),
                runtime,
            )?));
        }
        if !matches!(value, Value::Future(_) | Value::Task(_)) {
            return Ok(None);
        }
        let completion = (|| {
            let future = self
                .future_for_value(value.clone())?
                .map_err(|_| ExecutionServiceError::UnknownHandle)?;
            self.validate_scope(future.scope_id)?;
            let state = self.state.lock().expect("native service poisoned");
            match state.futures.get(&future.id) {
                Some(FutureState::Running(running) | FutureState::CancellingGraph(running)) => {
                    let receipt = match running {
                        RunningCompletion::Graph { receipt, .. } => Some(Rc::clone(receipt)),
                        RunningCompletion::Direct { .. } => None,
                    };
                    Ok(Some((
                        Arc::clone(running.completion()),
                        receipt,
                        Rc::clone(running.output()),
                    )))
                }
                Some(_) => Ok(None),
                None => Err(ExecutionServiceError::UnknownHandle),
            }
        })();
        Ok(Some(
            runmat_runtime::execution::admit_execution_supervisor_with(
                runtime,
                move || async move {
                    if let Some((completion, receipt, output)) = completion? {
                        if let Some(receipt) = receipt.as_ref() {
                            receipt.check_issuing_context(runtime)?;
                        }
                        loop {
                            let wake = completion.raw_output_notification();
                            tokio::pin!(wake);
                            wake.as_mut().enable();
                            let pumped = match output.try_borrow_mut() {
                                Ok(mut output) => output.pump(&completion, runtime),
                                Err(_) => {
                                    return Err(ExecutionServiceError::Infrastructure(
                                        "application output delivery is already in progress".into(),
                                    ))
                                }
                            };
                            match pumped {
                                Ok(true) => {
                                    tokio::task::yield_now().await;
                                    continue;
                                }
                                Err(_) => {
                                    completion.stop_for_output_delivery();
                                    Arc::clone(&completion).wait_terminal().await;
                                    return Err(output.borrow_mut().settle_failure(
                                        &completion,
                                        runtime,
                                        receipt.as_deref(),
                                    ));
                                }
                                Ok(false) => {}
                            }
                            if completion.verified_terminal().is_some() {
                                break;
                            }
                            wake.await;
                        }
                    }
                    Ok(())
                },
            )?,
        ))
    }
    fn create_future(&self, call: DeferredCall) -> Result<FutureHandle, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        let requested_outputs = u16::try_from(call.invocation.requested_outputs())
            .map_err(|_| ExecutionServiceError::InvalidOutputContract)?;
        let mut state = self.state.lock().expect("native service poisoned");
        let sequence = state.next_future;
        state.next_future = sequence
            .checked_add(1)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        let id = FutureId::derive(&[self.scope_id.bytes(), &sequence.to_be_bytes()]);
        let outputs = OutputContract {
            requested_outputs,
            owned_work: None,
        };
        state
            .futures
            .issue(id, outputs.clone(), FutureState::Deferred(Rc::new(call)));
        Ok(FutureHandle {
            id,
            scope_id: self.scope_id,
            outputs,
        })
    }

    fn spawn(&self, future: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        materialization::spawn(self, future, None, None)
    }

    fn spawn_in_context(
        &self,
        future: &FutureHandle,
        pool: Option<&PoolHandle>,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<TaskHandle, ExecutionServiceError> {
        let capture_requested = {
            let state = self.state.lock().expect("native service poisoned");
            match state.futures.get(&future.id) {
                Some(FutureState::Deferred(call)) => call.console.is_some(),
                Some(FutureState::Materializing(reservation)) => reservation.call.console.is_some(),
                _ => false,
            }
        };
        self.driver
            .bind_console_parent(runtime, capture_requested)?;
        if let Some(pool) = pool {
            self.inspect_pool(pool)?;
        }
        let owner =
            runmat_runtime::context::host_allocation::HostControlAllocationOwner::capture(runtime)
                .map_err(|error| {
                    runmat_runtime::context::host_allocation::host_allocation_runtime_error(
                        Some(runtime),
                        "RunMat:parallel:CpuControl",
                        "native task control admission",
                        error,
                    )
                })?;
        self.sweep_completed_graph_cancellations();
        materialization::spawn(self, future, owner, pool)
    }

    fn inspect_future(
        &self,
        future: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.validate_scope(future.scope_id)?;
        self.sweep_completed_graph_cancellations();
        let state = self.state.lock().expect("native service poisoned");
        let stored_state = state.futures.validate(&future.id, &future.outputs)?;
        Ok(ExecutionHandleSnapshot {
            state: native_future_state(stored_state),
            outputs: future.outputs.clone(),
            read: state
                .tasks
                .values()
                .find(|task| task.future_id == future.id)
                .is_some_and(|task| task.read),
        })
    }

    fn inspect_task(
        &self,
        task: &TaskHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.validate_scope(task.scope_id)?;
        self.sweep_completed_graph_cancellations();
        let state = self.state.lock().expect("native service poisoned");
        let record = state
            .tasks
            .get(&task.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if record.generation != task.generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        let state = native_future_state(state.futures.validate(&record.future_id, &task.outputs)?);
        Ok(ExecutionHandleSnapshot {
            state,
            outputs: task.outputs.clone(),
            read: record.read,
        })
    }

    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        let mut state = self.state.lock().expect("native service poisoned");
        let mut selected: Option<(u64, usize, TaskId)> = None;
        let mut has_unread = false;
        for (index, task) in tasks.iter().enumerate() {
            self.validate_scope(task.scope_id)?;
            let record = state
                .tasks
                .get(&task.id)
                .ok_or(ExecutionServiceError::UnknownHandle)?;
            if record.generation != task.generation {
                return Err(ExecutionServiceError::UnknownHandle);
            }
            if record.read {
                continue;
            }
            has_unread = true;
            if record.claimed {
                continue;
            }
            let order =
                record
                    .completion_order
                    .or_else(|| match state.futures.get(&record.future_id) {
                        Some(
                            FutureState::Running(running) | FutureState::CancellingGraph(running),
                        ) => running.completion().completion_order(),
                        _ => None,
                    });
            if let Some(order) = order {
                let candidate = (order, index, task.id);
                if selected.is_none_or(|current| candidate < current) {
                    selected = Some(candidate);
                }
            }
        }
        let Some((_, index, task_id)) = selected else {
            return Ok(if has_unread {
                TaskResultClaim::Pending
            } else {
                TaskResultClaim::Exhausted
            });
        };
        state
            .tasks
            .get_mut(&task_id)
            .expect("task identity was validated above")
            .claimed = true;
        Ok(TaskResultClaim::Claimed { index })
    }

    fn mark_task_result_read(&self, task: &TaskHandle) -> Result<(), ExecutionServiceError> {
        self.validate_scope(task.scope_id)?;
        let mut state = self.state.lock().expect("native service poisoned");
        let record = state
            .tasks
            .get_mut(&task.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if record.generation != task.generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        record.claimed = false;
        record.read = true;
        Ok(())
    }

    fn supports_local_jobs(&self) -> bool {
        true
    }

    fn supports_remote_jobs(&self) -> bool {
        self.remote_jobs.is_some()
    }

    fn install_remote_job_policy(
        &self,
        revision: runmat_execution::ProgramRevision,
        canonical_policy: Arc<[u8]>,
    ) -> Result<(), ExecutionServiceError> {
        self.remote_jobs
            .as_ref()
            .ok_or_else(|| {
                ExecutionServiceError::Failed("remote job transport unavailable".into())
            })?
            .transport
            .install_project_policy(revision, canonical_policy)
    }

    fn resolve_remote_cluster_in_context<'a>(
        &'a self,
        profile: &'a str,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            runmat_runtime::execution::RemoteJobCluster,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        self.remote_jobs
            .as_ref()
            .ok_or_else(|| {
                ExecutionServiceError::Failed("remote job transport unavailable".into())
            })?
            .transport
            .resolve_cluster(profile, runtime)
    }

    fn submit_remote_job_in_context<'a>(
        &'a self,
        cluster: &'a str,
        call: DeferredCall,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            JobHandle,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        self.remote_jobs
            .as_ref()
            .ok_or_else(|| {
                ExecutionServiceError::Failed("remote job transport unavailable".into())
            })?
            .submit(self.scope_id, cluster, call, runtime)
    }

    fn job_external_run_id(
        &self,
        job: &runmat_value::SharedJobHandle,
    ) -> Result<Option<String>, ExecutionServiceError> {
        Ok(match &self.remote_jobs {
            Some(remote) => remote.receipt(job)?.map(|record| record.run.clone()),
            None => None,
        })
    }

    fn wait_for_job_state_in_context<'a>(
        &'a self,
        job: &'a runmat_value::SharedJobHandle,
        state: runmat_runtime::execution::HistoricalJobState,
        observe_once: bool,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<'a, bool, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        if runtime.is_cancelled() {
            return Err(ExecutionServiceError::Cancelled);
        }
        if let Some(remote) = &self.remote_jobs {
            if let Some(record) = remote.receipt(job)? {
                record.check_context(runtime)?;
                return Err(runmat_runtime::runtime_error::semantic_error(
                    "RunMat:wait:UnsupportedState",
                    "the selected remote transport does not expose exact historical job state",
                )
                .into());
            }
        }
        job_output::require_local_bridge_workspace(runtime)?;
        self.prune_expired_job_receipt(job.id)?;
        let record = self.durable_receipt(job)?;
        record.authority.check_context(runtime)?;
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            loop {
                record.authority.check_context(runtime)?;
                if runtime.is_cancelled() {
                    return Err(ExecutionServiceError::Cancelled);
                }
                let (reached, terminal) = self
                    .job_bridge(job.id)?
                    .observe_job_state(job.clone(), state)?;
                if runtime.is_cancelled() {
                    return Err(ExecutionServiceError::Cancelled);
                }
                if reached || observe_once {
                    return Ok(reached);
                }
                if terminal {
                    return Err(runmat_runtime::runtime_error::semantic_error(
                        "RunMat:wait:StateNotReached", "the original job is terminal without a journaled transition to the requested state",
                    ).into());
                }
                tokio::time::sleep(crate::durable::AWAIT_POLL_INTERVAL).await;
            }
        })
    }

    fn inspect_job_in_context<'a>(
        &'a self,
        job: &'a runmat_value::SharedJobHandle,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<
            'a,
            ExecutionHandleSnapshot,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        if let Some(remote) = &self.remote_jobs {
            if let Some(record) = remote.receipt(job)? {
                return remote.inspect(record, runtime);
            }
        }
        job_output::require_local_bridge_workspace(runtime)?;
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            self.inspect_job(job)
        })
    }

    fn cancel_in_context<'a>(
        &'a self,
        value: &'a Value,
        reason: CancellationReason,
        runtime: &'a runmat_runtime::context::RuntimeContext,
    ) -> Result<
        runmat_runtime::execution::AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>,
        ExecutionServiceError,
    > {
        if let (Some(remote), Value::Job(job)) = (&self.remote_jobs, value) {
            if let Some(record) = remote.receipt(job)? {
                record.check_context(runtime)?;
                return runmat_runtime::execution::admit_execution_supervisor_with(
                    runtime,
                    move || async move { remote.transport.cancel(&record.run, runtime)?.await },
                );
            }
        }
        runmat_runtime::execution::admit_execution_supervisor_with(runtime, move || async move {
            self.cancel(value, reason)
        })
    }

    fn local_job_options(&self) -> Result<DurableJobOptions, ExecutionServiceError> {
        Ok(DurableJobOptions {
            idempotency_key: None,
            retention_millis: 24 * 60 * 60 * 1000,
            resources: self.local_job_resources.clone(),
            current_folder: None,
            pool: None,
            num_threads: None,
            scheduler: None,
            job_storage_location: None,
            task_hooks: Vec::new(),
        })
    }

    fn local_cluster_capacity(&self) -> Option<runmat_runtime::execution::LocalClusterCapacity> {
        Some(runmat_runtime::execution::LocalClusterCapacity {
            num_workers: self.driver.max_workers(),
            // A worker's automatic thread policy follows its CPU grant.
            num_threads: self
                .local_job_resources
                .cpu_millicores
                .div_ceil(1000)
                .max(1),
            job_storage_location: self
                .job_storage_location
                .as_ref()
                .map(|path| path.to_string_lossy().into_owned()),
        })
    }

    fn list_local_jobs(
        &self,
        store: Option<&std::path::Path>,
    ) -> Result<Vec<JobHandle>, ExecutionServiceError> {
        let _ = self.prune_expired_job_receipts();
        let mut listed = self.store_bridge(store)?.list_jobs()?;
        for job in &listed {
            self.record_store_job(job.handle.id, store);
        }
        listed.sort_by_key(|job| job.submitted_unix_millis);
        let mut jobs = Vec::with_capacity(listed.len());
        for job in listed {
            let held = self
                .state
                .lock()
                .expect("native service poisoned")
                .durable_jobs
                .get(&job.handle.id)
                .is_some_and(|record| record.handle == job.handle);
            if held {
                jobs.push(job.handle);
                continue;
            }
            // A portable job from another session gets a receipt that fetches
            // like one this session issued. A Graph or Script job gets a
            // listed receipt: State, wait, diary and cancel work, and a fetch
            // refuses because its outputs decode against the issuing program.
            let imported = if job.workload_kind == crate::supervisor::LocalJobWorkloadKind::Program
            {
                self.durable_receipt(&job.handle.clone().into()).is_ok()
            } else {
                self.retain_durable_receipt(
                    crate::durable::SubmittedJob {
                        handle: job.handle.clone(),
                        retain_until_unix_millis: job.retain_until_unix_millis,
                        disposition: crate::supervisor::JobSubmissionDisposition::Duplicate,
                    },
                    JobResultAuthority::Listed,
                )
                .is_ok()
            };
            if imported {
                jobs.push(job.handle);
            }
        }
        Ok(jobs)
    }

    fn inspect_job(
        &self,
        job: &runmat_value::SharedJobHandle,
    ) -> Result<runmat_execution::ExecutionHandleSnapshot, ExecutionServiceError> {
        if let Some(remote) = &self.remote_jobs {
            if remote.receipt(job)?.is_some() {
                return Err(ExecutionServiceError::Failed(
                    "remote job state requires issuing-context async inspection".into(),
                ));
            }
        }
        use crate::supervisor::LocalJobState;
        use runmat_execution::ExecutionHandleState;
        self.prune_expired_job_receipt(job.id)?;
        let _record = self.durable_receipt(job)?;
        let bridge = self.job_bridge(job.id)?;
        let state = match bridge.state(job.clone())? {
            LocalJobState::Queued | LocalJobState::Starting => ExecutionHandleState::Queued,
            LocalJobState::Running | LocalJobState::Cancelling => ExecutionHandleState::Running,
            LocalJobState::Succeeded => ExecutionHandleState::Finished,
            LocalJobState::Failed => match bridge.try_response(job) {
                Ok(Some(runmat_execution_artifact::ProgramExecutionResponse::RuntimeFailure {
                    ..
                })) => ExecutionHandleState::Finished,
                _ => ExecutionHandleState::Failed,
            },
            LocalJobState::Indeterminate => ExecutionHandleState::Failed,
            LocalJobState::Cancelled => ExecutionHandleState::Cancelled,
        };
        Ok(runmat_execution::ExecutionHandleSnapshot {
            state,
            outputs: job.outputs.clone(),
            read: false,
        })
    }

    fn job_console_text(
        &self,
        job: &runmat_value::SharedJobHandle,
    ) -> Result<Option<String>, ExecutionServiceError> {
        if let Some(remote) = &self.remote_jobs {
            if remote.receipt(job)?.is_some() {
                return Err(ExecutionServiceError::Failed(
                    "diary of a remote job is available through runmat job attach".into(),
                ));
            }
        }
        let _record = self.durable_receipt(job)?;
        let bridge = self.job_bridge(job.id)?;
        // The job's last attempt holds its console journal.
        let mut attempt = None;
        for ordinal in 1..=u32::from(u16::MAX) + 1 {
            match bridge.raw_output_attempt(job.clone(), ordinal)?.attempt {
                Some(found) => attempt = Some(found.attempt_id),
                None => break,
            }
        }
        let Some(attempt) = attempt else {
            return Ok(None);
        };
        let budget = runmat_execution::console::ConsoleReadBudget {
            max_fragments: 256,
            max_text_bytes: 1024 * 1024,
        };
        let mut cursor = runmat_execution::console::ConsoleCursor::default();
        let mut text = String::new();
        loop {
            let first = cursor == runmat_execution::console::ConsoleCursor::default();
            let page = match bridge.console_page(job.clone(), attempt, cursor, budget) {
                Ok(Some(page)) => page,
                // A job submitted without console capture keeps no journal,
                // and the supervisor refuses to page one.
                Ok(None) | Err(_) if first => return Ok(None),
                Ok(None) => break,
                Err(error) => return Err(error),
            };
            for fragment in &page.fragments {
                if !matches!(
                    fragment.stream,
                    runmat_execution::console::ConsoleStream::ClearScreen
                ) {
                    text.push_str(&fragment.text);
                }
            }
            if page.fragments.is_empty() || page.next_cursor == cursor {
                break;
            }
            cursor = page.next_cursor;
        }
        Ok(Some(text))
    }

    fn submit_job(
        &self,
        call: DeferredCall,
        options: DurableJobOptions,
    ) -> Result<JobHandle, ExecutionServiceError> {
        if let runmat_types::SpawnSafetyFact::NotSpawnSafe { reason } = call.spawn_safety {
            return Err(ExecutionServiceError::SpawnUnsafe(reason));
        }
        // Best-effort reclamation cannot prevent a valid new submission when
        // the supervisor is temporarily unavailable.
        let _ = self.prune_expired_job_receipts();
        let requested_outputs = u16::try_from(call.invocation.requested_outputs())
            .map_err(|_| ExecutionServiceError::InvalidOutputContract)?;
        let outputs = OutputContract {
            requested_outputs,
            owned_work: None,
        };
        if matches!(
            &call.program,
            runmat_runtime::execution::DeferredProgram::SelectedGraph(_)
        ) {
            return self.submit_selected_graph_job(&call, options, outputs, None);
        }
        let (callable, invocation_context, recipe, artifact, arguments) =
            materialize_call(&call, outputs)?;
        let store = options.job_storage_location.clone();
        let submitted = self.store_bridge(store.as_deref())?.submit(
            runmat_execution_artifact::ProgramExecutionRequest {
                controls: runmat_execution::ProgramInvocationControls {
                    scheduler: options.scheduler,
                    num_threads: options.num_threads,
                },
                schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
                recipe,
                artifact,
                callable,
                context: invocation_context,
                assignment: None,
                job_id: None,
                arguments,
                requested_outputs,
                environment: call.environment.clone(),
                console: call.console,
            },
            options,
        )?;
        self.record_store_job(submitted.handle.id, store.as_deref());
        if submitted.handle.outputs.requested_outputs != requested_outputs {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        self.retain_durable_receipt(submitted, JobResultAuthority::Direct)
            .map(|record| record.handle.clone())
    }

    fn submit_job_with_captured_attachments(
        &self,
        call: DeferredCall,
        options: DurableJobOptions,
        files: runmat_runtime::execution::CapturedExplicitGraphAttachments,
    ) -> Result<JobHandle, ExecutionServiceError> {
        if let runmat_types::SpawnSafetyFact::NotSpawnSafe { reason } = call.spawn_safety {
            return Err(ExecutionServiceError::SpawnUnsafe(reason));
        }
        if !matches!(
            &call.program,
            runmat_runtime::execution::DeferredProgram::SelectedGraph(_)
        ) {
            return Err(ExecutionServiceError::Failed(
                "explicit attachments require native retained Graph execution".into(),
            ));
        }
        let attachments = crate::durable::PendingGraphAttachments::from_capture(files)?;
        let _ = self.prune_expired_job_receipts();
        let requested_outputs = u16::try_from(call.invocation.requested_outputs())
            .map_err(|_| ExecutionServiceError::InvalidOutputContract)?;
        self.submit_selected_graph_job(
            &call,
            options,
            OutputContract {
                requested_outputs,
                owned_work: None,
            },
            Some(attachments),
        )
    }

    fn await_job(
        &self,
        job: &runmat_value::SharedJobHandle,
    ) -> Result<Value, ExecutionServiceError> {
        if self
            .state
            .lock()
            .expect("native service poisoned")
            .durable_jobs
            .get(&job.id)
            .is_some_and(|record| {
                matches!(
                    &record.authority,
                    JobResultAuthority::SelectedGraph(_) | JobResultAuthority::SelectedScript(_)
                )
            })
        {
            return Err(ExecutionServiceError::Failed(
                "graph job requires the issuing runtime context".into(),
            ));
        }
        self.job_bridge(job.id)?.await_job(job.clone())
    }

    fn begin_await(&self, value: Value) -> Result<AwaitAction, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        if let Value::Job(handle) = &value {
            if let Some(record) = self
                .state
                .lock()
                .expect("native service poisoned")
                .durable_jobs
                .get(&handle.id)
            {
                if matches!(&record.authority, JobResultAuthority::SelectedScript(_)) {
                    return Err(if record.handle == **handle {
                        ExecutionServiceError::InvalidOutputContract
                    } else {
                        ExecutionServiceError::UnknownHandle
                    });
                }
            }
            return self
                .job_bridge(handle.id)?
                .try_await_job(handle)
                .and_then(|value| {
                    value
                        .map(|value| {
                            ValueSequence::single(value)
                                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))
                                .and_then(runmat_runtime::execution::RootedValueSequence::new)
                        })
                        .transpose()
                })
                .map(|result| match result {
                    Some(value) => AwaitAction::Completed(value),
                    None => AwaitAction::Pending(value),
                });
        }
        let original = value.clone();
        let future = match self.future_for_value(value)? {
            Ok(future) => future,
            Err(value) => return Ok(AwaitAction::Passthrough(value)),
        };
        self.validate_scope(future.scope_id)?;
        let completion = {
            let mut state = self.state.lock().expect("native service poisoned");
            match state
                .futures
                .get_mut(&future.id)
                .ok_or(ExecutionServiceError::UnknownHandle)?
            {
                FutureState::Deferred(_) => {
                    let retired = state
                        .futures
                        .insert(future.id, FutureState::ExecutingInCaller)
                        .expect("future was just resolved");
                    drop(state);
                    let FutureState::Deferred(call) = retired else {
                        unreachable!("validated deferred future changed under mutex")
                    };
                    let call = Rc::try_unwrap(call).map_err(|_| {
                        ExecutionServiceError::Infrastructure(
                            "deferred call retained an unexpected concurrent owner".into(),
                        )
                    })?;
                    return Ok(AwaitAction::ExecuteFuture {
                        handle: future,
                        call: Box::new(call),
                    });
                }
                FutureState::Materializing(reservation) if reservation.cancelled => {
                    return Err(ExecutionServiceError::Cancelled);
                }
                FutureState::Materializing(_) => return Ok(AwaitAction::Pending(original)),
                FutureState::ExecutingInCaller => {
                    return Err(ExecutionServiceError::Failed(
                        "future is executing in its caller".into(),
                    ));
                }
                FutureState::Running(RunningCompletion::Direct { completion, output }) => {
                    let output = output.try_borrow().map_err(|_| {
                        ExecutionServiceError::Infrastructure(
                            "application output delivery is already in progress".into(),
                        )
                    })?;
                    if output.pending(completion) {
                        return Err(ExecutionServiceError::Infrastructure(
                            "application output requires the issuing runtime context".into(),
                        ));
                    }
                    Arc::clone(completion)
                }
                FutureState::Running(RunningCompletion::Graph { .. }) => {
                    return Err(ExecutionServiceError::Infrastructure(
                        "graph result requires the issuing runtime context".into(),
                    ));
                }
                FutureState::CancellingGraph(_) => {
                    return Err(ExecutionServiceError::Infrastructure(
                        "graph result requires the issuing runtime context".into(),
                    ));
                }
                FutureState::GraphResolved { .. } => {
                    return Err(ExecutionServiceError::Infrastructure(
                        "graph result requires the issuing runtime context".into(),
                    ));
                }
                FutureState::Completed(result) => {
                    let result = result.clone();
                    return result.map(AwaitAction::Completed);
                }
                FutureState::Cancelled => return Err(ExecutionServiceError::Cancelled),
            }
        };
        let Some(outcome) = completion.try_value() else {
            return Ok(AwaitAction::Pending(original));
        };
        let result = outcome
            .and_then(|success| {
                let Some((outputs, result_objects)) = success.values() else {
                    return Err(crate::driver::TransferFailure::Infrastructure(
                        "SPMD task result requires the typed gang execution path".into(),
                    ));
                };
                if !result_objects.is_empty() {
                    return Err(crate::driver::TransferFailure::Infrastructure(
                        "native runtime call returned externalized objects without an artifact consumer"
                            .into(),
                    ));
                }
                outputs
                    .iter()
                    .map(runmat_runtime::execution::value_codec::decode_inline_value)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| {
                        crate::driver::TransferFailure::Infrastructure(error.to_string())
                    })
                    .and_then(|values| {
                        ValueSequence::comma_separated(values).map_err(|error| {
                            crate::driver::TransferFailure::Infrastructure(error.to_string())
                        })
                    })
            })
            .map_err(|failure| match failure {
                crate::driver::TransferFailure::Execution(message) => {
                    ExecutionServiceError::Failed(message)
                }
                crate::driver::TransferFailure::Infrastructure(message) => {
                    ExecutionServiceError::Infrastructure(message)
                }
                crate::driver::TransferFailure::WorkerLost(message)
                | crate::driver::TransferFailure::RetirementUnverified(message) => {
                    ExecutionServiceError::WorkerLost(message)
                }
                crate::driver::TransferFailure::Cancelled => ExecutionServiceError::Cancelled,
                crate::driver::TransferFailure::Runtime(failure) => {
                    ExecutionServiceError::RuntimeFailure(failure)
                }
            });
        let mut state = self.state.lock().expect("native service poisoned");
        let rooted = result.and_then(runmat_runtime::execution::RootedValueSequence::new);
        let retired = state
            .futures
            .insert(future.id, FutureState::Completed(rooted.clone()));
        drop(state);
        drop(retired);
        rooted.map(AwaitAction::Completed)
    }

    fn begin_await_in_context(
        &self,
        value: Value,
        runtime: &runmat_runtime::context::RuntimeContext,
    ) -> Result<AwaitAction, ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        if let Value::Job(handle) = &value {
            if let Some(remote) = &self.remote_jobs {
                if let Some(record) = remote.receipt(handle)? {
                    return record.begin_await(runtime, value);
                }
            }
            self.prune_expired_job_receipt(handle.id)?;
            let record = self.durable_receipt(handle)?;
            record.authority.check_context(runtime)?;
            if matches!(&record.authority, JobResultAuthority::SelectedScript(_)) {
                return Err(ExecutionServiceError::InvalidOutputContract);
            }
            if let Some(terminal) = record.terminal.borrow().as_ref() {
                return terminal.clone().map(AwaitAction::Completed);
            }
            if !record
                .output
                .try_borrow()
                .is_ok_and(|output| output.complete())
            {
                return Ok(AwaitAction::Pending(value));
            }
            let Some(response) = self.job_bridge(handle.id)?.try_response(handle)? else {
                return Ok(AwaitAction::Pending(value));
            };
            let terminal = record.authority.decode(
                runtime,
                response,
                usize::from(record.handle.outputs.requested_outputs),
            );
            if matches!(
                &terminal,
                Err(ExecutionServiceError::ForeignScope | ExecutionServiceError::UnknownHandle)
            ) {
                // An expired issuer must not publish into a caller's retained cache.
                return terminal.map(AwaitAction::Completed);
            }
            let mut pending = Some(terminal);
            let published = {
                let mut cache = record.terminal.borrow_mut();
                if cache.is_none() {
                    *cache = pending.take();
                }
                cache
                    .as_ref()
                    .expect("durable terminal was published")
                    .clone()
            };
            // Drop any reentrant loser outside the RefCell borrow.
            drop(pending);
            return published.map(AwaitAction::Completed);
        }
        let original = value.clone();
        let future = match self.future_for_value(value)? {
            Ok(future) => future,
            Err(value) => return Ok(AwaitAction::Passthrough(value)),
        };
        self.validate_scope(future.scope_id)?;
        let pending_output = {
            let state = self.state.lock().expect("native service poisoned");
            // future_for_value validated the public handle's output contract
            // before reducing it to this internal execution identity.
            match state
                .futures
                .get(&future.id)
                .ok_or(ExecutionServiceError::UnknownHandle)?
            {
                FutureState::Running(running) | FutureState::CancellingGraph(running) => {
                    let receipt = match running {
                        RunningCompletion::Graph { receipt, .. } => Some(Rc::clone(receipt)),
                        RunningCompletion::Direct { .. } => None,
                    };
                    Some((
                        Arc::clone(running.completion()),
                        Rc::clone(running.output()),
                        receipt,
                    ))
                }
                _ => None,
            }
        };
        if let Some((completion, output, receipt)) = pending_output {
            if let Some(receipt) = receipt {
                receipt.check_issuing_context(runtime)?;
            }
            let pending = output
                .try_borrow()
                .map_or(true, |output| output.pending(&completion))
                || completion.raw_output_failure().is_some();
            if pending {
                return Ok(AwaitAction::Pending(original));
            }
        }
        let graph_running = {
            let state = self.state.lock().expect("native service poisoned");
            match state.futures.get(&future.id) {
                Some(FutureState::Running(RunningCompletion::Graph {
                    completion,
                    receipt,
                    ..
                })) => Some((Arc::clone(completion), Rc::clone(receipt))),
                Some(FutureState::CancellingGraph(RunningCompletion::Graph {
                    completion,
                    receipt,
                    ..
                })) => {
                    let completion = Arc::clone(completion);
                    let receipt = Rc::clone(receipt);
                    drop(state);
                    receipt.check_issuing_context(runtime)?;
                    return cancelling_graph_await(&completion, original);
                }
                Some(FutureState::GraphResolved { result, receipt }) => {
                    let result = result.clone();
                    let receipt = Rc::clone(receipt);
                    drop(state);
                    receipt.check_issuing_context(runtime)?;
                    return result.map(AwaitAction::Completed);
                }
                _ => None,
            }
        };
        let Some((completion, receipt)) = graph_running else {
            return self.begin_await(original);
        };
        receipt.check_issuing_context(runtime)?;
        let Some(transfer) = completion.try_value() else {
            return Ok(AwaitAction::Pending(original));
        };
        let rooted = match transfer {
            Ok(runmat_execution_runner::AttemptSuccess::Graph { graph, .. }) => {
                receipt.decode_in_context(runtime, &graph)
            }
            Ok(_) => Err(ExecutionServiceError::Infrastructure(
                "graph task returned a non-graph result".into(),
            )),
            Err(failure) => Err(match failure {
                crate::driver::TransferFailure::Execution(message) => {
                    ExecutionServiceError::Failed(message)
                }
                crate::driver::TransferFailure::Infrastructure(message) => {
                    ExecutionServiceError::Infrastructure(message)
                }
                crate::driver::TransferFailure::WorkerLost(message)
                | crate::driver::TransferFailure::RetirementUnverified(message) => {
                    ExecutionServiceError::WorkerLost(message)
                }
                crate::driver::TransferFailure::Cancelled => ExecutionServiceError::Cancelled,
                crate::driver::TransferFailure::Runtime(failure) => receipt
                    .decode_failure_in_context(runtime, &failure)
                    .map(|error| ExecutionServiceError::LocalizedRuntimeFailure(error.into()))
                    .unwrap_or_else(|error| error),
            }),
        };
        if matches!(&rooted, Err(ExecutionServiceError::ForeignScope)) {
            // A different session may inspect this handle, but it cannot
            // consume the issuing session's completed graph or receipt.
            return Err(ExecutionServiceError::ForeignScope);
        }
        let mut state = self.state.lock().expect("native service poisoned");
        match state.futures.get(&future.id) {
            Some(FutureState::Running(RunningCompletion::Graph { .. })) => {}
            Some(FutureState::Cancelled) => return Err(ExecutionServiceError::Cancelled),
            Some(FutureState::CancellingGraph(_)) => {
                return cancelling_graph_await(&completion, original);
            }
            Some(FutureState::GraphResolved { result, receipt }) => {
                let result = result.clone();
                let receipt = Rc::clone(receipt);
                drop(state);
                receipt.check_issuing_context(runtime)?;
                return result.map(AwaitAction::Completed);
            }
            Some(FutureState::Completed(_)) => {
                return Err(ExecutionServiceError::Infrastructure(
                    "graph task changed into a direct result".into(),
                ));
            }
            _ => {
                return Err(ExecutionServiceError::Infrastructure(
                    "graph task changed ownership during result publication".into(),
                ))
            }
        }
        let retired = state.futures.insert(
            future.id,
            FutureState::GraphResolved {
                result: rooted.clone(),
                receipt,
            },
        );
        drop(state);
        drop(retired);
        rooted.map(AwaitAction::Completed)
    }

    fn complete_future(
        &self,
        future: runmat_runtime::execution::FutureCompletionRef<'_>,
        result: Result<runmat_runtime::execution::RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        self.validate_scope(future.scope_id)?;
        let mut state = self.state.lock().expect("native service poisoned");
        let record = state.futures.validate(&future.id, future.outputs)?;
        // A caller completing a future that was cancelled meanwhile learns of the cancellation.
        if matches!(record, FutureState::Cancelled) {
            return Err(ExecutionServiceError::Cancelled);
        }
        if !matches!(record, FutureState::ExecutingInCaller) {
            return Err(ExecutionServiceError::Failed(
                "future is not executing in its caller".into(),
            ));
        }
        if result.as_ref().is_ok_and(|sequence| {
            sequence.value().len() != usize::from(future.outputs.requested_outputs)
        }) {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        let retired = state
            .futures
            .insert(future.id, FutureState::Completed(result));
        record_native_completion(&mut state, future.id);
        drop(state);
        drop(retired);
        Ok(())
    }

    fn cancel(
        &self,
        value: &Value,
        reason: CancellationReason,
    ) -> Result<(), ExecutionServiceError> {
        self.sweep_completed_graph_cancellations();
        let (future_id, outputs) = match value {
            Value::Future(handle) => {
                self.validate_scope(handle.scope_id)?;
                (handle.id, &handle.outputs)
            }
            Value::Task(handle) => {
                self.validate_scope(handle.scope_id)?;
                let state = self.state.lock().expect("native service poisoned");
                let task = state
                    .tasks
                    .get(&handle.id)
                    .ok_or(ExecutionServiceError::UnknownHandle)?;
                if task.generation != handle.generation {
                    return Err(ExecutionServiceError::UnknownHandle);
                }
                (task.future_id, &handle.outputs)
            }
            Value::Job(handle) => {
                return self.job_bridge(handle.id)?.cancel(handle.clone(), reason)
            }
            _ => return Err(ExecutionServiceError::UnknownHandle),
        };
        let mut state = self.state.lock().expect("native service poisoned");
        state.futures.validate(&future_id, outputs)?;
        let record = state
            .futures
            .get_mut(&future_id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if let FutureState::Materializing(reservation) = record {
            reservation.cancelled = true;
            return Ok(());
        }
        // Preserve every terminal outcome through the canonical state query;
        // cancellation already in progress must not be restarted either.
        if matches!(record, FutureState::CancellingGraph(_)) || record.has_terminal_outcome() {
            return Ok(());
        }
        let previous = std::mem::replace(record, FutureState::Cancelled);
        let (running, retired) = match previous {
            FutureState::Running(RunningCompletion::Graph {
                completion,
                receipt,
                output,
            }) => {
                *state.futures.get_mut(&future_id).expect("future exists") =
                    FutureState::CancellingGraph(RunningCompletion::Graph {
                        completion: Arc::clone(&completion),
                        receipt,
                        output,
                    });
                state.cancelling_graphs.push(future_id);
                (Some(completion), None)
            }
            other => {
                let running = match &other {
                    FutureState::Running(running) => Some(Arc::clone(running.completion())),
                    _ => None,
                };
                record_native_completion(&mut state, future_id);
                (running, Some(other))
            }
        };
        let task_id = running.as_ref().and_then(|_| {
            state
                .tasks
                .iter()
                .find(|(_, task)| task.future_id == future_id)
                .map(|(task_id, _)| *task_id)
        });
        drop(state);
        if let Some(completion) = running {
            completion.cancel_with_reason(reason);
            let task_id = task_id.ok_or_else(|| {
                ExecutionServiceError::Infrastructure(
                    "running native future has no accepted scheduler task".into(),
                )
            })?;
            self.driver
                .cancel_task(task_id, reason)
                .map_err(|error| ExecutionServiceError::Infrastructure(error.to_string()))?;
        }
        drop(retired);
        Ok(())
    }

    fn drain_scope(&self, reason: CancellationReason) {
        self.sweep_completed_graph_cancellations();
        self.driver.cancel_all(reason);
        let mut state = self.state.lock().expect("native service poisoned");
        let mut retired = Vec::new();
        let mut running = Vec::new();
        let mut newly_cancelling = Vec::new();
        for (future_id, future) in state.futures.iter_mut() {
            if let FutureState::Materializing(reservation) = future {
                reservation.cancelled = true;
                continue;
            }
            if matches!(future, FutureState::CancellingGraph(_)) {
                continue;
            }
            if !future.has_terminal_outcome() {
                let previous = std::mem::replace(future, FutureState::Cancelled);
                if let FutureState::Running(RunningCompletion::Graph { .. }) = &previous {
                    *future = FutureState::CancellingGraph(match previous {
                        FutureState::Running(running) => running,
                        _ => unreachable!(),
                    });
                    newly_cancelling.push(*future_id);
                    continue;
                }
                if let FutureState::Running(completion) = &previous {
                    running.push(Arc::clone(completion.completion()));
                }
                retired.push(previous);
            }
        }
        state.cancelling_graphs.extend(newly_cancelling);
        let future_ids = state
            .tasks
            .values()
            .map(|task| task.future_id)
            .collect::<Vec<_>>();
        for future_id in future_ids {
            if !matches!(
                state.futures.get(&future_id),
                Some(FutureState::CancellingGraph(_))
            ) {
                record_native_completion(&mut state, future_id);
            }
        }
        drop(state);
        for completion in running {
            completion.cancel();
        }
        drop(retired);
    }
}

struct RetiredGraphValues {
    _values: Vec<FutureState>,
    callbacks: Vec<TaskId>,
}
fn retire_verified_graph_cancellations(state: &mut State) -> RetiredGraphValues {
    let mut still_pending = Vec::new();
    let mut completed = Vec::new();
    for id in std::mem::take(&mut state.cancelling_graphs) {
        let completion = match state.futures.get(&id) {
            Some(FutureState::CancellingGraph(running)) => Some(running.completion()),
            Some(_) => state
                .tasks
                .values()
                .find(|task| {
                    task.future_id == id
                        && task.retention
                            == runmat_runtime::execution::TaskRetention::ReleasingCallbackBatch
                })
                .and_then(|task| task.callback_completion.as_ref()),
            None => None,
        };
        if let Some(completion) = completion {
            match completion.verified_terminal() {
                Some(true) => completed.push((id, completion.completion_order())),
                None => still_pending.push(id),
                Some(false) => {}
            }
        }
    }
    state.cancelling_graphs = still_pending;
    let mut retired = Vec::with_capacity(completed.len());
    let mut callbacks = Vec::new();
    for (future_id, order) in completed {
        let releasing = state.tasks.iter().find_map(|(id, task)| {
            (task.future_id == future_id
                && task.retention
                    == runmat_runtime::execution::TaskRetention::ReleasingCallbackBatch)
                .then_some(*id)
        });
        if let Some(task) = releasing {
            if let Some(previous) = state.futures.remove(&future_id) {
                retired.push(previous);
            }
            state.tasks.remove(&task);
            callbacks.push(task);
            continue;
        }
        if let Some(previous) = state.futures.insert(future_id, FutureState::Cancelled) {
            retired.push(previous);
        }
        if let Some(task) = state
            .tasks
            .values_mut()
            .find(|task| task.future_id == future_id)
        {
            if task.completion_order.is_none() {
                task.completion_order = order;
            }
        }
    }
    RetiredGraphValues {
        _values: retired,
        callbacks,
    }
}

fn record_native_completion(state: &mut State, future_id: FutureId) {
    let Some(task) = state
        .tasks
        .values_mut()
        .find(|task| task.future_id == future_id)
    else {
        return;
    };
    if task.completion_order.is_none() {
        task.completion_order = Some(crate::driver::next_task_completion_order());
    }
}

fn native_future_state(state: &FutureState) -> ExecutionHandleState {
    match state {
        FutureState::Deferred(_) => ExecutionHandleState::Deferred,
        FutureState::ExecutingInCaller => ExecutionHandleState::Running,
        FutureState::Materializing(reservation) if reservation.cancelled => {
            ExecutionHandleState::Cancelled
        }
        FutureState::Materializing(_) => ExecutionHandleState::Running,
        FutureState::CancellingGraph(running)
            if running.completion().verified_terminal().is_none() =>
        {
            ExecutionHandleState::Running
        }
        FutureState::CancellingGraph(running)
            if running.completion().verified_terminal() == Some(false) =>
        {
            ExecutionHandleState::Failed
        }
        FutureState::CancellingGraph(_) => ExecutionHandleState::Cancelled,
        FutureState::Running(running) => match running.completion().terminal_succeeded() {
            Some(true) => ExecutionHandleState::Finished,
            Some(false) => ExecutionHandleState::Failed,
            None => ExecutionHandleState::Running,
        },
        FutureState::Completed(Ok(_)) => ExecutionHandleState::Finished,
        FutureState::Completed(Err(_)) => ExecutionHandleState::Failed,
        FutureState::GraphResolved { result: Ok(_), .. } => ExecutionHandleState::Finished,
        FutureState::GraphResolved { result: Err(_), .. } => ExecutionHandleState::Failed,
        FutureState::Cancelled => ExecutionHandleState::Cancelled,
    }
}

fn cancelling_graph_await(
    completion: &TaskCompletion,
    original: Value,
) -> Result<AwaitAction, ExecutionServiceError> {
    if completion.verified_terminal().is_none() {
        return Ok(AwaitAction::Pending(original));
    }
    match completion.original_failure() {
        Some(crate::driver::TransferFailure::RetirementUnverified(message)) => {
            Err(ExecutionServiceError::WorkerLost(message))
        }
        _ => Err(ExecutionServiceError::Cancelled),
    }
}

fn materialize_call(
    call: &DeferredCall,
    outputs: OutputContract,
) -> Result<
    (
        runmat_execution::ProgramCallable,
        runmat_execution::ProgramInvocationContext,
        runmat_execution_artifact::ProgramBuildRecipe,
        runmat_execution_artifact::ProgramArtifact,
        Vec<runmat_execution::value::ValuePayload>,
    ),
    ExecutionServiceError,
> {
    runmat_vm::materialize_deferred_call(
        call,
        outputs,
        runmat_execution_artifact::ProgramTarget::portable(format!(
            "{}-{}-interpreter-bytecode-v2",
            std::env::consts::ARCH,
            std::env::consts::OS,
        )),
    )
}

#[cfg(test)]
mod spmd_failure_tests {
    use super::{spmd::retain_first_spmd_failure, ExecutionServiceError};

    #[test]
    fn originating_completion_wins_over_rank_iteration_order() {
        let mut first = None;
        retain_first_spmd_failure(
            &mut first,
            Some(12),
            ExecutionServiceError::Failed("peer termination".into()),
        );
        retain_first_spmd_failure(
            &mut first,
            Some(11),
            ExecutionServiceError::RuntimeFailure(Box::new(
                runmat_execution::ProgramRuntimeFailure {
                    message: "source failure".into(),
                    identifier: Some("RunMat:IndexOutOfBounds".into()),
                    span: None,
                    builtin: None,
                    task_id: None,
                    call_frames: Vec::new(),
                    call_frames_elided: 0,
                    call_stack: Vec::new(),
                    phase: None,
                },
            )),
        );
        let Some((11, ExecutionServiceError::RuntimeFailure(failure))) = first else {
            panic!("earliest structured runtime failure was not retained");
        };
        assert_eq!(
            failure.identifier.as_deref(),
            Some("RunMat:IndexOutOfBounds")
        );
    }
}
