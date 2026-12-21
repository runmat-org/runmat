use serde::{Deserialize, Serialize};

use crate::identity::{ExecutionScopeId, FutureId, JobId, PoolId, RunId, TaskId};
use crate::state::PoolState;

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct OutputContract {
    pub requested_outputs: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_work: Option<crate::task::OwnedBuiltinResponseContract>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct FutureHandle {
    pub id: FutureId,
    pub scope_id: ExecutionScopeId,
    pub outputs: OutputContract,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct TaskHandle {
    pub id: TaskId,
    pub scope_id: ExecutionScopeId,
    pub generation: u64,
    pub outputs: OutputContract,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct PoolHandle {
    pub id: PoolId,
    pub scope_id: ExecutionScopeId,
    pub generation: u64,
}

impl PoolHandle {
    /// The session background queue survives foreground pool generations.
    pub fn background(scope_id: ExecutionScopeId) -> Self {
        Self {
            id: PoolId::derive(&[b"background-pool", scope_id.bytes()]),
            scope_id,
            generation: 1,
        }
    }

    pub fn is_background(&self) -> bool {
        *self == Self::background(self.scope_id)
    }

    /// Namespace retained local SPMD values independently of any worker pool.
    pub fn local_spmd(scope_id: ExecutionScopeId) -> Self {
        Self {
            id: PoolId::derive(&[b"local-spmd", scope_id.bytes()]),
            scope_id,
            generation: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolBackend {
    Serial,
    LocalProcesses,
    BrowserWorkers,
    Remote,
    LocalThreads,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct PoolRequest {
    pub backend: Option<PoolBackend>,
    pub workers: Option<u32>,
    /// Computational threads each pool worker starts with (MATLAB cluster
    /// `NumThreads` of the cluster `parpool` opens the pool on). `None`
    /// keeps the workers' automatic selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<u32>,
}

impl PoolRequest {
    pub const fn automatic() -> Self {
        Self {
            backend: None,
            workers: None,
            num_threads: None,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct PoolSnapshot {
    pub handle: PoolHandle,
    pub backend: PoolBackend,
    pub workers: u32,
    pub state: PoolState,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionHandleState {
    Deferred,
    Queued,
    Running,
    Finished,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct ExecutionHandleSnapshot {
    pub state: ExecutionHandleState,
    pub outputs: OutputContract,
    pub read: bool,
}

/// Result of atomically attempting to reserve a completed task result.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskResultClaim {
    Pending,
    Exhausted,
    Claimed { index: usize },
}

#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct JobHandle {
    pub id: JobId,
    pub run_id: RunId,
    pub generation: u64,
    pub outputs: OutputContract,
}
