use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use runmat_execution::resource::ResourceRequest;
use runmat_execution::{
    CancellationReason, ExecutionHandleSnapshot, ExecutionHandleState, ExecutionScopeId,
    FutureHandle, FutureId, JobHandle, OutputContract, PoolBackend, PoolHandle, PoolId,
    PoolRequest, PoolSnapshot, PoolState, TaskHandle, TaskId, TaskResultClaim,
};
use runmat_value::Value;

use super::{CpuCooperationPolicy, ExecutionServiceError};

#[path = "services/deferred_program.rs"]
mod deferred_program;
pub use deferred_program::{
    AdmittedCallableReentry, CapturedScriptInvocation, DeferredGraphCapture, DeferredGraphProgram,
    DeferredGraphSnapshot, DeferredProgram, DeferredSelectedCodeCapture, GraphResultReceipt,
    RestoredCallableGraph, RootedNamedWorkspace, SelectedScriptSubmission,
};

static NEXT_SERVICE_NONCE: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, PartialEq)]
pub enum DeferredInvocation {
    Callable(Box<crate::call::descriptor::CallableDescriptor>),
    Program {
        callable: runmat_execution::ProgramCallable,
        context: runmat_execution::ProgramInvocationContext,
        arguments: Vec<Value>,
        requested_outputs: usize,
        /// The selected body whose code contains a parallel region: the root
        /// of the executing frame's static definition graph. `None` for a
        /// region in the primary program and for every other callable.
        region_owner: Option<Box<runmat_value::BoundFunctionBinding>>,
    },
}

#[cfg(test)]
#[path = "services/deferred_roots_tests.rs"]
mod deferred_roots_tests;

impl DeferredInvocation {
    /// Only a deferred callable pays for this allocation. Ordinary callable
    /// descriptors remain inline at their non-deferred call sites.
    pub fn callable(descriptor: crate::call::descriptor::CallableDescriptor) -> Self {
        Self::Callable(Box::new(descriptor))
    }

    /// Values retained by this invocation, including its callable target graph.
    pub fn visit_retained_values(
        &self,
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        match self {
            Self::Callable(descriptor) => descriptor.visit_retained_values(visitor),
            Self::Program { arguments, .. } => {
                for value in arguments {
                    visitor(value)?;
                }
                Some(())
            }
        }
    }

    pub fn requested_outputs(&self) -> usize {
        match self {
            Self::Callable(descriptor) => descriptor.requested_outputs,
            Self::Program {
                requested_outputs, ..
            } => *requested_outputs,
        }
    }

    pub fn arguments(&self) -> &[Value] {
        match self {
            Self::Callable(descriptor) => &descriptor.args,
            Self::Program { arguments, .. } => arguments,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeferredCall {
    /// Retained at creation from the selected compiler/catalog owner, not
    /// reconstructed later from a Future's wire/type representation.
    pub spawn_safety: runmat_types::SpawnSafetyFact,
    pub invocation: DeferredInvocation,
    /// Retry semantics proven at the call's semantic origin. Execution
    /// adapters must carry this value unchanged into their task request.
    pub retry: runmat_execution::RetryPolicy,
    pub program_revision: Option<runmat_execution::ProgramRevision>,
    /// Invocation environment frozen at the call's semantic origin.
    pub environment: runmat_execution::EnvironmentSnapshot,
    /// Console capture controls requested by the invoking owner.
    pub console: Option<runmat_execution::console::ConsoleLimits>,
    /// Whole-call semantic capabilities emitted by analysis and retained in
    /// bytecode. Execution adapters translate these facts into leases; they do
    /// not rediscover requirements from source or builtin spelling.
    pub capabilities: runmat_types::CapabilitySet,
    /// Exact, runtime-opaque program description supplied by the VM.
    ///
    /// The serial service does not inspect this payload. Execution adapters may
    /// require it to reproduce the callable in an isolated worker.
    pub program: DeferredProgram,
}

impl DeferredCall {
    pub fn require_spawn_admission(
        &self,
        outputs: &OutputContract,
    ) -> Result<(), ExecutionServiceError> {
        if outputs.requested_outputs as usize != self.invocation.requested_outputs()
            || outputs.owned_work.is_some()
        {
            return Err(ExecutionServiceError::InvalidOutputContract);
        }
        if let runmat_types::SpawnSafetyFact::NotSpawnSafe { reason } = self.spawn_safety {
            return Err(ExecutionServiceError::SpawnUnsafe(reason));
        }
        Ok(())
    }
}

/// Exact compiler-bound SPMD program submitted as one gang operation.
/// Execution backends may place ranks in separate workers, but may not split
/// admission, retry, or result identity into unrelated ordinary futures.
#[derive(Clone, Debug, PartialEq)]
pub struct SpmdGangCall {
    pub gang: runmat_execution::GangHandle,
    pub region: runmat_types::ParallelRegionId,
    pub captures: Vec<Value>,
    pub requested_outputs: usize,
    pub program_revision: Option<runmat_execution::ProgramRevision>,
    pub capabilities: runmat_types::CapabilitySet,
    pub program: Vec<u8>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpmdRankResult {
    pub rank: runmat_types::LabRank,
    pub outputs: Vec<Option<runmat_execution::SpmdOutputValue>>,
}

/// Rank results retain the exact parent-control backing until caller decoding ends.
pub type SpmdGangResults = crate::context::host_allocation::HostControlVec<SpmdRankResult>;

/// How an execution backend runs one compiler-owned SPMD gang.
///
/// Program capture and SPMD placement are independent capabilities: a browser
/// host may require captured programs for ordinary tasks while retaining SPMD
/// ranks in one cooperative runtime, whereas a native process pool executes
/// each rank through an isolated program worker.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpmdExecutionMode {
    Cooperative,
    IsolatedWorkers,
}

impl SpmdGangCall {
    pub fn validate(&self) -> Result<(), ExecutionServiceError> {
        self.gang
            .validate()
            .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
        if self.requested_outputs > u16::MAX as usize
            || self.captures.len() > 4096
            || self.program.is_empty()
        {
            return Err(ExecutionServiceError::Failed(
                "SPMD gang call is empty or exceeds its bounded execution contract".into(),
            ));
        }
        Ok(())
    }
}

/// Local cluster capacity that the execution service owns. `parcluster`
/// and `getCurrentCluster` report it as the cluster object's properties.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalClusterCapacity {
    /// Workers that the local scheduler can run at once.
    pub num_workers: u32,
    /// Computational threads each worker starts with.
    pub num_threads: u32,
    /// Directory where the durable job store keeps job and task records.
    pub job_storage_location: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DurableJobOptions {
    pub idempotency_key: Option<String>,
    pub retention_millis: u64,
    pub resources: ResourceRequest,
    /// Absolute folder a local job starts in (MATLAB `CurrentFolder`).
    /// `None` keeps the worker process folder.
    pub current_folder: Option<String>,
    /// `[min max]` workers of the pool the job's worker opens (MATLAB
    /// `Pool`). `None` runs the job on one worker.
    pub pool: Option<[u32; 2]>,
    /// Computational threads each job worker starts with (MATLAB cluster
    /// `NumThreads`). `None` keeps the worker's automatic selection.
    pub num_threads: Option<u32>,
    /// Job store of the cluster that submits the job (MATLAB
    /// `JobStorageLocation`). `None` uses the host's default store.
    pub job_storage_location: Option<std::path::PathBuf>,
    /// `taskStartup.m` and `taskFinish.m` from the job's `AdditionalPaths`
    /// or the installation's `toolbox/parallel/user` folder. The worker runs
    /// one only when `AttachedFiles` has none.
    pub task_hooks: Vec<runmat_execution::SearchPathTaskHook>,
}

/// Historical states require evidence from the issuing scheduler, not ordering
/// comparisons against a current or terminal snapshot.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoricalJobState {
    Queued,
    Running,
}

#[derive(Clone, Debug, PartialEq)]
pub enum AwaitAction {
    Passthrough(Value),
    /// The host has started the operation but cannot complete it synchronously.
    ///
    /// The caller waits through `wait_pending` before polling `begin_await`
    /// again. Adapters can await an actual completion event without keeping
    /// an executor's microtask queue permanently runnable.
    Pending(Value),
    ExecuteFuture {
        handle: super::FutureExecutionHandle,
        call: Box<DeferredCall>,
    },
    Completed(super::RootedValueSequence),
}

/// Service-local result ownership. Handles alone cannot turn a public,
/// refetchable Future into an internal numerical temporary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TaskRetention {
    Refetchable,
    CallbackBatch,
    ReleasingCallbackBatch,
}

pub trait RuntimeExecutionServices {
    fn selected_parquet_pool(&self) -> Result<PoolSnapshot, ExecutionServiceError> {
        Err(ExecutionServiceError::Infrastructure(
            "the selected execution adapter has no bounded local Parquet workers".into(),
        ))
    }

    fn check_selected_parquet_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        self.inspect_pool(pool).map(|_| ())
    }

    fn execute_selected_parquet_wave<'a>(
        &'a self,
        _pool: &PoolHandle,
        _inputs: Vec<super::native_parquet::ParquetWorkInput<'a>>,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, Vec<Vec<super::RootedValue>>, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Infrastructure(
            "the selected execution adapter has no bounded local Parquet workers".into(),
        ))
    }

    fn cpu_cooperation_policy(&self) -> CpuCooperationPolicy {
        CpuCooperationPolicy::NeverYield
    }

    fn cooperate_cpu(
        &self,
    ) -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        Box::pin(async {
            Err(ExecutionServiceError::Infrastructure(
                "CPU task-turn scheduling is unavailable in this execution adapter".into(),
            ))
        })
    }

    /// Complete process-local values retained by this service. `None` means
    /// alias visibility is unavailable, not that the service retains nothing.
    fn visit_retained_values(&self, _visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        None
    }

    fn scope_id(&self) -> ExecutionScopeId;
    fn requires_program_capture(&self) -> bool {
        false
    }
    fn spmd_execution_mode(&self) -> SpmdExecutionMode {
        SpmdExecutionMode::Cooperative
    }
    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError>;
    fn ensure_pool(&self, request: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError>;
    fn ensure_pool_with_attachment_inputs<'a>(
        &'a self,
        _request: PoolRequest,
        _minimum: Option<u32>,
        _paths: Vec<std::path::PathBuf>,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, PoolSnapshot, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Failed(
            "this execution backend does not admit pinned native pool attachments".into(),
        ))
    }
    /// Select the largest supported size in an inclusive range before opening
    /// or resizing a pool. Adapters without a capacity owner reject ranges.
    /// This host-side operation does not extend the serialized pool request.
    fn ensure_pool_range(
        &self,
        backend: Option<PoolBackend>,
        minimum: u32,
        maximum: u32,
        num_threads: Option<u32>,
    ) -> Result<PoolSnapshot, ExecutionServiceError> {
        if minimum > 0 && minimum == maximum {
            return self.ensure_pool(PoolRequest {
                num_threads,
                backend,
                workers: Some(minimum),
            });
        }
        Err(ExecutionServiceError::Failed(
            "this execution backend cannot select a worker count from a range".into(),
        ))
    }
    fn close_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError>;
    fn execute_spmd_gang<'a>(
        &'a self,
        _call: SpmdGangCall,
        runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, SpmdGangResults, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        super::admit_execution_supervisor_with(runtime, || async {
            Err(ExecutionServiceError::Failed(
                "this execution backend does not provide isolated SPMD gangs".into(),
            ))
        })
    }
    fn inspect_pool(&self, pool: &PoolHandle) -> Result<PoolSnapshot, ExecutionServiceError> {
        let snapshot = self
            .current_pool()?
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if snapshot.handle == *pool {
            Ok(snapshot)
        } else if snapshot.handle.scope_id == pool.scope_id {
            Err(ExecutionServiceError::UnknownHandle)
        } else {
            Err(ExecutionServiceError::ForeignScope)
        }
    }
    /// Run one bounded wave on the original selected worker pool. Each class
    /// fixture assignment must execute as a single activation.
    fn supports_test_parallel_waves(&self) -> bool {
        false
    }

    fn execute_test_parallel_wave<'a>(
        &'a self,
        _pool: PoolHandle,
        _snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        _plan: &runmat_test::plan::TestPlan,
        _assignments: &[runmat_test::result::ParallelTestAssignment],
        _evidence: Option<runmat_test::result::TestEvidenceOptions>,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<
            'a,
            Vec<runmat_test::result::ObservedTestAssignment>,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Infrastructure(
            "this execution backend does not admit parallel test waves".into(),
        ))
    }

    /// Convenience for a caller admitting only whole class activations.
    fn execute_test_class_groups<'a>(
        &'a self,
        pool: PoolHandle,
        snapshot: runmat_test::discovery::FrozenTestRunSnapshot,
        plan: runmat_test::plan::TestPlan,
        groups: Vec<runmat_test::identity::FixtureGroupId>,
        runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<
            'a,
            Vec<runmat_test::result::ClassGroupExecution>,
            ExecutionServiceError,
        >,
        ExecutionServiceError,
    > {
        let assignments = groups
            .into_iter()
            .map(runmat_test::result::ParallelTestAssignment::Class)
            .collect::<Vec<_>>();
        let wave =
            self.execute_test_parallel_wave(pool, &snapshot, &plan, &assignments, None, runtime)?;
        super::admit_execution_supervisor_with(runtime, move || async move {
            wave.await?
                .into_iter()
                .map(|result| match result.settlement {
                    runmat_test::result::SettledParallelAssignment::Class(class) => Ok(class),
                    _ => Err(ExecutionServiceError::InvalidOutputContract),
                })
                .collect()
        })
    }
    /// Atomic worker publication and task-change wake, not a serial pool.
    fn supports_callback_batches(&self) -> bool {
        false
    }
    fn submit_callback_batch(
        &self,
        _calls: Vec<DeferredCall>,
        _pool: &PoolHandle,
        _cancellation: runmat_execution::cancellation::CancellationToken,
    ) -> Result<Vec<TaskHandle>, ExecutionServiceError> {
        Err(ExecutionServiceError::Infrastructure(
            "worker callback batches unavailable".into(),
        ))
    }
    fn submit_callback_batch_in_context(
        &self,
        calls: Vec<DeferredCall>,
        pool: &PoolHandle,
        cancellation: runmat_execution::cancellation::CancellationToken,
        _runtime: &crate::context::RuntimeContext,
    ) -> Result<Vec<TaskHandle>, ExecutionServiceError> {
        self.submit_callback_batch(calls, pool, cancellation)
    }
    /// Release only internal batch handles; pending cancellation keeps its
    /// exact receipt until verified physical retirement. Public Futures retain
    /// their ordinary repeated-fetch semantics.
    fn release_callback_batch(&self, _tasks: &[TaskHandle]) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::Infrastructure(
            "worker callback retirement unavailable".into(),
        ))
    }
    /// Wait for progress on the exact value returned by `AwaitAction::Pending`.
    /// Event-backed adapters return a wake future. `None` preserves cooperative
    /// polling for handles whose progress is driven by their caller.
    /// The borrowed context owns any caller-visible output publication; it must
    /// not be retained by the service or transferred to a process-owner thread.
    /// A supervisor keeps cancellation cleanup in the adapter's state machine.
    fn wait_pending<'a>(
        &'a self,
        _value: &Value,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        Option<super::AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>>,
        ExecutionServiceError,
    > {
        Ok(None)
    }
    fn create_future(&self, call: DeferredCall) -> Result<FutureHandle, ExecutionServiceError>;
    fn spawn(&self, future: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError>;
    /// Launch using the caller's explicit allocation authority. A process
    /// adapter carries only the resulting control issuer, never the RuntimeContext.
    fn spawn_in_context(
        &self,
        future: &FutureHandle,
        pool: Option<&PoolHandle>,
        _runtime: &crate::context::RuntimeContext,
    ) -> Result<TaskHandle, ExecutionServiceError> {
        self.spawn_on(future, pool)
    }
    fn inspect_future(
        &self,
        future: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError>;
    fn inspect_task(
        &self,
        task: &TaskHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError>;
    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError>;
    fn mark_task_result_read(&self, task: &TaskHandle) -> Result<(), ExecutionServiceError>;
    fn spawn_on(
        &self,
        future: &FutureHandle,
        pool: Option<&PoolHandle>,
    ) -> Result<TaskHandle, ExecutionServiceError> {
        if let Some(pool) = pool {
            let current = self
                .current_pool()?
                .ok_or(ExecutionServiceError::UnknownHandle)?;
            if current.handle != *pool {
                return Err(if current.handle.scope_id == pool.scope_id {
                    ExecutionServiceError::UnknownHandle
                } else {
                    ExecutionServiceError::ForeignScope
                });
            }
        }
        self.spawn(future)
    }
    /// Whether this service admits durable local-process jobs. This does not
    /// describe remote cluster profiles or the interactive pool.
    fn supports_local_jobs(&self) -> bool {
        false
    }
    fn supports_remote_jobs(&self) -> bool {
        false
    }
    fn install_remote_job_policy(
        &self,
        _revision: runmat_execution::ProgramRevision,
        _canonical_policy_object: std::sync::Arc<[u8]>,
    ) -> Result<(), ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "remote job transport unavailable".into(),
        ))
    }
    fn resolve_remote_cluster_in_context<'a>(
        &'a self,
        _profile: &'a str,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, super::RemoteJobCluster, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Failed(
            "remote cluster selection unavailable".into(),
        ))
    }
    fn submit_remote_job_in_context<'a>(
        &'a self,
        _cluster: &'a str,
        _call: DeferredCall,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, JobHandle, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Failed(
            "remote job submission unavailable".into(),
        ))
    }
    fn job_external_run_id(
        &self,
        _job: &runmat_value::SharedJobHandle,
    ) -> Result<Option<String>, ExecutionServiceError> {
        Ok(None)
    }
    fn local_job_options(&self) -> Result<DurableJobOptions, ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "local durable-job resource policy is unavailable".into(),
        ))
    }
    /// Capacity of the local cluster this service schedules on. Services
    /// without a local scheduler report none.
    fn local_cluster_capacity(&self) -> Option<LocalClusterCapacity> {
        None
    }
    /// Jobs in the local cluster's job store that this service can inspect
    /// and fetch, oldest first (MATLAB `cluster.Jobs`). Native services list
    /// the supervisor's jobs, including jobs other sessions submitted.
    /// `store` selects a cluster's `JobStorageLocation`; `None` lists the
    /// host's default store.
    fn list_local_jobs(
        &self,
        _store: Option<&std::path::Path>,
    ) -> Result<Vec<JobHandle>, ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "this execution backend has no local job store to list".into(),
        ))
    }
    fn inspect_job(
        &self,
        _job: &runmat_value::SharedJobHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    /// Text a local job wrote to its console (MATLAB `diary(job)`), read from
    /// the job's console journal. `None` when the job kept no journal.
    fn job_console_text(
        &self,
        _job: &runmat_value::SharedJobHandle,
    ) -> Result<Option<String>, ExecutionServiceError> {
        Err(ExecutionServiceError::UnknownHandle)
    }
    /// `observe_once` performs one observation without registering a timer or
    /// progress waiter. Otherwise success means the exact state was reached.
    fn wait_for_job_state_in_context<'a>(
        &'a self,
        _job: &'a runmat_value::SharedJobHandle,
        _state: HistoricalJobState,
        _observe_once: bool,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, bool, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(crate::runtime_error::semantic_error(
            "RunMat:wait:UnsupportedState",
            "the issuing execution service does not expose exact historical job state",
        )
        .into())
    }
    fn inspect_job_in_context<'a>(
        &'a self,
        job: &'a runmat_value::SharedJobHandle,
        runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, ExecutionHandleSnapshot, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        super::admit_execution_supervisor_with(
            runtime,
            move || async move { self.inspect_job(job) },
        )
    }
    fn cancel_in_context<'a>(
        &'a self,
        value: &'a Value,
        reason: CancellationReason,
        runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, (), ExecutionServiceError>,
        ExecutionServiceError,
    > {
        super::admit_execution_supervisor_with(runtime, move || async move {
            self.cancel(value, reason)
        })
    }
    fn submit_job(
        &self,
        _call: DeferredCall,
        _options: DurableJobOptions,
    ) -> Result<JobHandle, ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "durable jobs are unavailable in this execution backend".into(),
        ))
    }
    /// Only an explicitly selected host admits a named Script producer.
    fn supports_script_jobs(&self) -> bool {
        false
    }

    fn submit_script_in_context<'a>(
        &'a self,
        _capture: Box<dyn SelectedScriptSubmission>,
        _options: DurableJobOptions,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, JobHandle, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Failed(
            "this execution backend does not admit selected Script jobs".into(),
        ))
    }

    /// Only a selected Script service may bind pinned attachments to the
    /// Script admission. Plain jobs still use the existing port.
    fn submit_script_with_attachment_inputs_in_context<'a>(
        &'a self,
        _capture: Box<dyn SelectedScriptSubmission>,
        _options: DurableJobOptions,
        _paths: Vec<std::path::PathBuf>,
        _runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, JobHandle, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        Err(ExecutionServiceError::Failed(
            "this execution backend does not admit selected Script attachments".into(),
        ))
    }

    /// Observe the issuing caller's named receipt once; this does not wait or
    /// grant workspace mutation authority. Ordinary/callable routes refuse.
    fn poll_named_job_in_context(
        &self,
        _job: &runmat_value::SharedJobHandle,
        _runtime: &crate::context::RuntimeContext,
    ) -> Result<Option<std::rc::Rc<RootedNamedWorkspace>>, ExecutionServiceError> {
        Err(ExecutionServiceError::InvalidOutputContract)
    }
    /// Submit under the selected session without blocking its executor on
    /// transport progress. Local services keep their existing submission path.
    /// Implementations must retain callable roots until capture is complete.
    fn submit_job_in_context<'a>(
        &'a self,
        call: DeferredCall,
        options: DurableJobOptions,
        runtime: &'a crate::context::RuntimeContext,
    ) -> Result<
        super::AdmittedExecutionSupervisor<'a, JobHandle, ExecutionServiceError>,
        ExecutionServiceError,
    > {
        let roots =
            super::RootedValueLease::for_deferred_invocation_in_context(&call.invocation, runtime)?;
        super::admit_execution_supervisor_with(runtime, move || async move {
            let _roots = roots;
            self.submit_job(call, options)
        })
    }
    fn submit_job_with_captured_attachments(
        &self,
        _call: DeferredCall,
        _options: DurableJobOptions,
        _files: super::CapturedExplicitGraphAttachments,
    ) -> Result<JobHandle, ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "explicit Graph attachments are unavailable in this execution backend".into(),
        ))
    }
    fn await_job(
        &self,
        _job: &runmat_value::SharedJobHandle,
    ) -> Result<Value, ExecutionServiceError> {
        Err(ExecutionServiceError::Failed(
            "durable jobs are unavailable in this execution backend".into(),
        ))
    }
    fn begin_await(&self, value: Value) -> Result<AwaitAction, ExecutionServiceError>;

    /// Decode an admitted graph result under the caller's exact session and
    /// source authority. Direct callers retain their existing fast path.
    fn begin_await_in_context(
        &self,
        value: Value,
        _runtime: &crate::context::RuntimeContext,
    ) -> Result<AwaitAction, ExecutionServiceError> {
        self.begin_await(value)
    }
    fn complete_future(
        &self,
        future: super::FutureCompletionRef<'_>,
        result: Result<super::RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError>;
    fn cancel(
        &self,
        value: &Value,
        reason: CancellationReason,
    ) -> Result<(), ExecutionServiceError>;
    fn drain_scope(&self, reason: CancellationReason);
}

#[derive(Clone, Debug)]
enum FutureState {
    Deferred(Box<DeferredCall>),
    Running,
    Completed(Result<super::RootedValueSequence, ExecutionServiceError>),
    Cancelled,
}

#[derive(Clone, Debug)]
struct TaskRecord {
    future_id: FutureId,
    generation: u64,
    read: bool,
    claimed: bool,
    completion_order: Option<u64>,
}

#[derive(Debug)]
struct ServiceState {
    next_future: u64,
    next_task: u64,
    next_completion: u64,
    futures: HashMap<FutureId, FutureState>,
    tasks: HashMap<TaskId, TaskRecord>,
    pool_generation: u64,
    pool_open: bool,
}

/// Root-scoped serial execution service.
///
/// It is the correctness backend used when no process/worker scheduler is
/// composed. Handles and state transitions are real; execution placement is
/// deliberately delegated to later scheduler adapters.
#[derive(Debug)]
pub struct RuntimeExecutionService {
    scope_id: ExecutionScopeId,
    state: Mutex<ServiceState>,
    cpu_turn: Option<CpuTaskTurn>,
}

#[derive(Clone, Copy, Debug)]
struct CpuTaskTurn {
    policy: CpuCooperationPolicy,
    schedule: fn() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>>,
}

impl RuntimeExecutionService {
    pub fn new() -> Self {
        let nonce = NEXT_SERVICE_NONCE.fetch_add(1, Ordering::Relaxed);
        Self {
            scope_id: ExecutionScopeId::derive(&[&nonce.to_be_bytes()]),
            cpu_turn: None,
            state: Mutex::new(ServiceState {
                next_future: 0,
                next_task: 0,
                next_completion: 0,
                futures: HashMap::new(),
                tasks: HashMap::new(),
                pool_generation: 1,
                pool_open: false,
            }),
        }
    }

    /// Select a real host task-turn ingress without composing another pool or
    /// scheduler. Ordinary serial execution retains its NeverYield default.
    pub fn with_cpu_task_turn(
        mut self,
        policy: CpuCooperationPolicy,
        turn: fn() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>>,
    ) -> Self {
        self.cpu_turn = Some(CpuTaskTurn {
            policy,
            schedule: turn,
        });
        self
    }

    fn validate_scope(&self, scope_id: ExecutionScopeId) -> Result<(), ExecutionServiceError> {
        if scope_id == self.scope_id {
            Ok(())
        } else {
            Err(ExecutionServiceError::ForeignScope)
        }
    }

    fn pool_snapshot(&self, generation: u64) -> PoolSnapshot {
        PoolSnapshot {
            handle: PoolHandle {
                id: PoolId::derive(&[self.scope_id.bytes(), b"serial"]),
                scope_id: self.scope_id,
                generation,
            },
            backend: PoolBackend::Serial,
            workers: 1,
            state: PoolState::Ready,
        }
    }
}

impl Default for RuntimeExecutionService {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeExecutionServices for RuntimeExecutionService {
    fn cpu_cooperation_policy(&self) -> CpuCooperationPolicy {
        self.cpu_turn
            .as_ref()
            .map_or(CpuCooperationPolicy::NeverYield, |turn| turn.policy)
    }

    fn cooperate_cpu(
        &self,
    ) -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>> {
        match self.cpu_turn {
            Some(turn) => (turn.schedule)(),
            None => Box::pin(async {
                Err(ExecutionServiceError::Infrastructure(
                    "CPU task-turn scheduling is unavailable in this execution adapter".into(),
                ))
            }),
        }
    }

    fn visit_retained_values(&self, visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        let state = self.state.try_lock().ok()?;
        for future in state.futures.values() {
            match future {
                FutureState::Deferred(call) => call.invocation.visit_retained_values(visitor)?,
                FutureState::Completed(Ok(sequence)) => {
                    for value in sequence.value().iter() {
                        visitor(value)?;
                    }
                }
                // The caller owns the moved invocation while Running; its
                // execution frame must participate in the same root scan.
                FutureState::Running | FutureState::Completed(Err(_)) | FutureState::Cancelled => {}
            }
        }
        Some(())
    }

    fn scope_id(&self) -> ExecutionScopeId {
        self.scope_id
    }

    fn current_pool(&self) -> Result<Option<PoolSnapshot>, ExecutionServiceError> {
        let state = self.state.lock().expect("execution service state poisoned");
        Ok(state
            .pool_open
            .then(|| self.pool_snapshot(state.pool_generation)))
    }

    fn ensure_pool(&self, request: PoolRequest) -> Result<PoolSnapshot, ExecutionServiceError> {
        if request.workers.is_some_and(|workers| workers != 1)
            || request
                .backend
                .is_some_and(|backend| backend != PoolBackend::Serial)
        {
            return Err(ExecutionServiceError::Failed(
                "the serial execution backend provides exactly one worker".into(),
            ));
        }
        let mut state = self.state.lock().expect("execution service state poisoned");
        state.pool_open = true;
        Ok(self.pool_snapshot(state.pool_generation))
    }

    fn ensure_pool_range(
        &self,
        backend: Option<PoolBackend>,
        minimum: u32,
        maximum: u32,
        num_threads: Option<u32>,
    ) -> Result<PoolSnapshot, ExecutionServiceError> {
        if minimum != 1 || maximum < minimum {
            return Err(ExecutionServiceError::Failed(
                "the serial execution backend provides exactly one worker".into(),
            ));
        }
        self.ensure_pool(PoolRequest {
            num_threads,
            backend,
            workers: Some(1),
        })
    }

    fn close_pool(&self, pool: &PoolHandle) -> Result<(), ExecutionServiceError> {
        self.validate_scope(pool.scope_id)?;
        let mut state = self.state.lock().expect("execution service state poisoned");
        if !state.pool_open || pool.generation != state.pool_generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        state.pool_open = false;
        state.pool_generation = state.pool_generation.wrapping_add(1);
        drop(state);
        self.drain_scope(CancellationReason::User);
        Ok(())
    }

    fn create_future(&self, call: DeferredCall) -> Result<FutureHandle, ExecutionServiceError> {
        let requested_outputs = u16::try_from(call.invocation.requested_outputs())
            .map_err(|_| ExecutionServiceError::InvalidOutputContract)?;
        let mut state = self.state.lock().expect("execution service state poisoned");
        let sequence = state.next_future;
        state.next_future = state.next_future.wrapping_add(1);
        let id = FutureId::derive(&[self.scope_id.bytes(), &sequence.to_be_bytes()]);
        state
            .futures
            .insert(id, FutureState::Deferred(Box::new(call)));
        Ok(FutureHandle {
            id,
            scope_id: self.scope_id,
            outputs: OutputContract {
                requested_outputs,
                owned_work: None,
            },
        })
    }

    fn spawn(&self, future: &FutureHandle) -> Result<TaskHandle, ExecutionServiceError> {
        self.validate_scope(future.scope_id)?;
        let mut state = self.state.lock().expect("execution service state poisoned");
        match state.futures.get(&future.id) {
            Some(FutureState::Deferred(call))
                if !state.tasks.values().any(|task| task.future_id == future.id) =>
            {
                call.require_spawn_admission(&future.outputs)?;
            }
            Some(_) => {
                return Err(ExecutionServiceError::Failed(
                    "future has already been scheduled".into(),
                ));
            }
            None => return Err(ExecutionServiceError::UnknownHandle),
        }
        let sequence = state.next_task;
        state.next_task = state.next_task.wrapping_add(1);
        let id = TaskId::derive(&[self.scope_id.bytes(), &sequence.to_be_bytes()]);
        let generation = 1;
        state.tasks.insert(
            id,
            TaskRecord {
                future_id: future.id,
                generation,
                read: false,
                claimed: false,
                completion_order: Some(sequence),
            },
        );
        Ok(TaskHandle {
            id,
            scope_id: self.scope_id,
            generation,
            outputs: future.outputs.clone(),
        })
    }

    fn inspect_future(
        &self,
        future: &FutureHandle,
    ) -> Result<ExecutionHandleSnapshot, ExecutionServiceError> {
        self.validate_scope(future.scope_id)?;
        let state = self.state.lock().expect("execution service state poisoned");
        let stored_state = state
            .futures
            .get(&future.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        Ok(ExecutionHandleSnapshot {
            state: future_state(stored_state),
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
        let state = self.state.lock().expect("execution service state poisoned");
        let record = state
            .tasks
            .get(&task.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if record.generation != task.generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        let handle_state = state
            .futures
            .get(&record.future_id)
            .map(future_state)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        Ok(ExecutionHandleSnapshot {
            state: handle_state,
            outputs: task.outputs.clone(),
            read: record.read,
        })
    }

    fn claim_next_task_result(
        &self,
        tasks: &[runmat_value::SharedTaskHandle],
    ) -> Result<TaskResultClaim, ExecutionServiceError> {
        let mut state = self.state.lock().expect("execution service state poisoned");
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
            if let Some(order) = record.completion_order {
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
        let mut state = self.state.lock().expect("execution service state poisoned");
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

    fn begin_await(&self, value: Value) -> Result<AwaitAction, ExecutionServiceError> {
        if let Value::Job(handle) = &value {
            let value = self.await_job(handle)?;
            let sequence = runmat_value::ValueSequence::single(value)
                .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
            return Ok(AwaitAction::Completed(super::RootedValueSequence::new(
                sequence,
            )?));
        }
        let future = match value {
            Value::Future(handle) => super::FutureExecutionHandle::from(handle),
            Value::Task(task) => {
                self.validate_scope(task.scope_id)?;
                let state = self.state.lock().expect("execution service state poisoned");
                let record = state
                    .tasks
                    .get(&task.id)
                    .ok_or(ExecutionServiceError::UnknownHandle)?;
                if record.generation != task.generation {
                    return Err(ExecutionServiceError::UnknownHandle);
                }
                super::FutureExecutionHandle::from_task(task, record.future_id)
            }
            value => return Ok(AwaitAction::Passthrough(value)),
        };
        self.validate_scope(future.scope_id)?;
        let mut state = self.state.lock().expect("execution service state poisoned");
        let record = state
            .futures
            .get_mut(&future.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        match record {
            FutureState::Deferred(_) => {
                let FutureState::Deferred(call) = std::mem::replace(record, FutureState::Running)
                else {
                    unreachable!("deferred state matched while holding its owner lock")
                };
                Ok(AwaitAction::ExecuteFuture {
                    handle: future,
                    call,
                })
            }
            FutureState::Running => Err(ExecutionServiceError::Failed(
                "execution is already being awaited".to_string(),
            )),
            FutureState::Completed(result) => {
                let result = result.clone();
                result.map(|value| AwaitAction::Completed(value.clone()))
            }
            FutureState::Cancelled => Err(ExecutionServiceError::Cancelled),
        }
    }

    fn complete_future(
        &self,
        future: super::FutureCompletionRef<'_>,
        result: Result<super::RootedValueSequence, ExecutionServiceError>,
    ) -> Result<(), ExecutionServiceError> {
        self.validate_scope(future.scope_id)?;
        let mut state = self.state.lock().expect("execution service state poisoned");
        let record = state
            .futures
            .get_mut(&future.id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        if !matches!(record, FutureState::Running) {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        *record = FutureState::Completed(result);
        record_completion(&mut state, future.id);
        Ok(())
    }

    fn cancel(
        &self,
        value: &Value,
        _reason: CancellationReason,
    ) -> Result<(), ExecutionServiceError> {
        let mut state = self.state.lock().expect("execution service state poisoned");
        let future_id = match value {
            Value::Future(handle) => {
                self.validate_scope(handle.scope_id)?;
                handle.id
            }
            Value::Task(handle) => {
                self.validate_scope(handle.scope_id)?;
                let record = state
                    .tasks
                    .get(&handle.id)
                    .ok_or(ExecutionServiceError::UnknownHandle)?;
                if record.generation != handle.generation {
                    return Err(ExecutionServiceError::UnknownHandle);
                }
                record.future_id
            }
            _ => return Err(ExecutionServiceError::UnknownHandle),
        };
        let record = state
            .futures
            .get_mut(&future_id)
            .ok_or(ExecutionServiceError::UnknownHandle)?;
        // The future owns the single terminal result for every task alias.
        if matches!(record, FutureState::Completed(_) | FutureState::Cancelled) {
            return Ok(());
        }
        let retired = std::mem::replace(record, FutureState::Cancelled);
        record_completion(&mut state, future_id);
        drop(state);
        drop(retired);
        Ok(())
    }

    fn drain_scope(&self, _reason: CancellationReason) {
        let mut state = self.state.lock().expect("execution service state poisoned");
        let mut completed = Vec::new();
        let mut retired = Vec::new();
        for future in state.futures.values_mut() {
            if !matches!(future, FutureState::Completed(_)) {
                let prior = std::mem::replace(future, FutureState::Cancelled);
                if let FutureState::Deferred(call) = prior {
                    retired.push(call);
                }
            }
        }
        for task in state.tasks.values() {
            completed.push(task.future_id);
        }
        for future_id in completed {
            record_completion(&mut state, future_id);
        }
        drop(state);
        // A deferred argument or callable generation may own a Foreign lease.
        // Its release callback is allowed to reenter the execution service, so
        // retire deferred calls only after releasing the service-state lock.
        drop(retired);
    }
}

fn record_completion(state: &mut ServiceState, future_id: FutureId) {
    let Some(task_id) = state
        .tasks
        .iter()
        .find_map(|(task_id, task)| (task.future_id == future_id).then_some(*task_id))
    else {
        return;
    };
    if state
        .tasks
        .get(&task_id)
        .is_some_and(|task| task.completion_order.is_some())
    {
        return;
    }
    let order = state.next_completion;
    state.next_completion = order.wrapping_add(1);
    state
        .tasks
        .get_mut(&task_id)
        .expect("task was resolved above")
        .completion_order = Some(order);
}

fn future_state(state: &FutureState) -> ExecutionHandleState {
    match state {
        FutureState::Deferred(_) => ExecutionHandleState::Deferred,
        FutureState::Running => ExecutionHandleState::Running,
        FutureState::Completed(Ok(_)) => ExecutionHandleState::Finished,
        FutureState::Completed(Err(_)) => ExecutionHandleState::Failed,
        FutureState::Cancelled => ExecutionHandleState::Cancelled,
    }
}

#[cfg(test)]
mod tests;
