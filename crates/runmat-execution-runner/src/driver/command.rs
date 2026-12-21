use runmat_execution::identity::WorkerId;
use runmat_execution::resource::Capability;
use runmat_execution::state::PoolState;
use runmat_execution::value::ValueRef;
use runmat_execution::{CancellationReason, ExecutionScopeId, GangHandle, PoolId, TaskId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use crate::cancellation::EscalationPolicy;
use crate::pool::{PoolSpec, ResizeRequest, WorkerSpec};
use crate::port::BackendReport;
use crate::scheduler::FairnessPolicy;
use crate::task::{AttemptRequest, TaskSubmission};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DriverConfig {
    pub max_in_flight: u32,
    pub fairness: FairnessPolicy,
    pub cancellation_escalation: EscalationPolicy,
}

impl Default for DriverConfig {
    fn default() -> Self {
        Self {
            max_in_flight: 1024,
            fairness: FairnessPolicy::default(),
            cancellation_escalation: EscalationPolicy::default(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DriverCommand {
    RegisterScope {
        scope_id: ExecutionScopeId,
        parent: Option<ExecutionScopeId>,
    },
    CreatePool(PoolSpec),
    /// Recompute the pool's software capability ceiling from its registered,
    /// ready worker records. Callers may not provide capability bits here.
    RefreshPoolCapabilities {
        pool_id: PoolId,
    },
    SetPoolState {
        pool_id: PoolId,
        state: PoolState,
    },
    ResizePool {
        pool_id: PoolId,
        request: ResizeRequest,
    },
    RegisterWorker(WorkerSpec),
    /// The backend has checked a binary-issued, session-bound readiness frame.
    AdmitWorkerSoftwareCapabilities {
        worker_id: WorkerId,
        capabilities: BTreeSet<Capability>,
    },
    ActivateWorker(WorkerId),
    DrainWorker(WorkerId),
    WorkerLost(WorkerId),
    /// Fence the provider before recording its original triggering loss report,
    /// then close any other active attempts on that worker in the same command.
    WorkerLostWithReport {
        worker_id: WorkerId,
        report: Box<BackendReport>,
    },
    Submit(Box<TaskSubmission>),
    /// Atomically admit a related set of tasks before scheduling any member.
    /// This is used by gang execution so no rank can launch against a
    /// partially registered task set.
    SubmitBatch(Vec<TaskSubmission>),
    /// Existing scheduler admission for private Parquet work with live,
    /// process-local authority. Portable submissions cannot use this kind.
    SubmitSelectedLocalParquetBatch(Vec<TaskSubmission>),
    BackendReport(BackendReport),
    /// Cancel one accepted task without affecting sibling tasks in its scope.
    CancelTask {
        task_id: TaskId,
        reason: CancellationReason,
        now_millis: u64,
    },
    CancelScope {
        scope_id: ExecutionScopeId,
        reason: CancellationReason,
        now_millis: u64,
    },
    /// Cancel the work already admitted for this pool and scope in one
    /// scheduling turn. Unlike CancelScope, this does not revoke admission.
    CancelPoolWork {
        /// Session background tasks sharing workers with this pool.
        background: BTreeSet<TaskId>,
        scope_id: ExecutionScopeId,
        pool_id: PoolId,
        reason: CancellationReason,
        now_millis: u64,
    },
    CancelGang {
        gang: GangHandle,
        reason: CancellationReason,
        now_millis: u64,
    },
    Tick {
        now_millis: u64,
    },
    Checkpoint,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DriverAction {
    Launch(AttemptRequest),
    Cancel(AttemptRequest),
    Terminate(AttemptRequest),
    ResizePool {
        pool_id: PoolId,
        desired_workers: u32,
    },
    Checkpoint,
    GarbageCollectResults {
        task_id: TaskId,
        objects: Vec<ValueRef>,
    },
}
