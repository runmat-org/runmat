//! Borrow one exact original task independent of its existing worker route.
use super::store::{PersistedRequest, PersistedWorkload};
use crate::{NativeExecutionError, NativeExecutionResult};
pub(super) struct RetainedSubmission(pub(super) std::sync::Arc<PersistedRequest>);
impl RetainedSubmission {
    pub(super) fn task(&self) -> &runmat_execution_runner::TaskSubmission {
        match &self.0.workload {
            PersistedWorkload::Program { submission: s } => &s.task,
            PersistedWorkload::Graph { submission: s } => s
                .task
                .as_ref()
                .expect("retained Graph requires original task"),
            PersistedWorkload::Script { .. } => unreachable!("retained task is not a script"),
        }
    }
    pub(super) fn validate_response(
        &self,
        response: &crate::protocol::WorkerResponse,
    ) -> NativeExecutionResult<()> {
        match &self.0.workload {
            PersistedWorkload::Program { submission: s } => {
                response.validate_against(&s.program_request())
            }
            PersistedWorkload::Graph { submission: s } => s.request.validate_response(response),
            PersistedWorkload::Script { .. } => unreachable!("retained task is not a script"),
        }
        .map_err(|e| NativeExecutionError::Protocol(e.to_string()))
    }
}
