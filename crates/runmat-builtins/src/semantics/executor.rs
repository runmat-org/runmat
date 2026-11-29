//! Execution operations declared by canonical builtin contracts. Ordinary
//! runtime calls do not acquire executor semantics from their names.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BuiltinExecutorIntrinsic {
    Parallel(ParallelExecutorIntrinsic),
}

impl BuiltinExecutorIntrinsic {
    pub const fn requires_executor_lowering(self) -> bool {
        match self {
            Self::Parallel(operation) => operation.requires_executor_lowering(),
        }
    }

    pub const fn takes_statement_nargout(self) -> bool {
        match self {
            Self::Parallel(operation) => operation.takes_statement_nargout(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParallelExecutorIntrinsic {
    EnsurePool,
    CurrentPool,
    ScheduleFeval,
    ScheduleFevalOnAll,
    FetchOutputs,
    FetchNext,
    SubmitBatch,
    /// `submit(job)` captures each task's callable, as `batch` does.
    SubmitJob,
    /// `wait` on futures needs the executor that drives them; other
    /// receivers (jobs, timers, devices) keep their ordinary call path.
    Wait,
}

impl ParallelExecutorIntrinsic {
    /// Pool operations have ordinary runtime implementations. Future
    /// submission/waits require the executor to lower the operation.
    pub const fn requires_executor_lowering(self) -> bool {
        match self {
            Self::EnsurePool | Self::CurrentPool => false,
            Self::ScheduleFeval
            | Self::ScheduleFevalOnAll
            | Self::SubmitBatch
            | Self::SubmitJob
            | Self::FetchOutputs
            | Self::FetchNext
            | Self::Wait => true,
        }
    }

    /// A statement call (`fetchOutputs(F);`) runs at nargout = 0, as MATLAB
    /// does: the executor publishes the first output to ans only when the
    /// operation produced one (a zero-output future produces none).
    pub const fn takes_statement_nargout(self) -> bool {
        matches!(self, Self::FetchOutputs)
    }
}
