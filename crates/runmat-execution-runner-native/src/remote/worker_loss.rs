//! Names a lost worker as the reason when a run ends because of it.

use std::sync::Arc;
use std::time::Duration;

use runmat_execution_artifact::ProgramExecutionResponse;

use super::pool_execution::{
    RemoteExecutionStop, RemotePoolExecutionOutcome, RECONCILE_INTERVAL, WORKER_READY_TIMEOUT,
};
use super::RemotePoolDriver;
use crate::{NativeExecutionError, NativeExecutionResult};

pub(super) const WORKER_LOST: &str =
    "A worker of the run stopped answering, so the run was ended. Send the run again.";

/// Counts the rounds in which work waits for a replacement that the server does not hand out.
pub(super) struct ReplacementWait {
    rounds: u32,
    limit: Duration,
}

impl ReplacementWait {
    /// A replacement has as long as the first worker of a run: the time in which a machine must
    /// become free, and the time that the worker then has to start.
    pub(super) fn new(patience: Duration) -> Self {
        Self {
            rounds: 0,
            limit: patience + WORKER_READY_TIMEOUT,
        }
    }

    /// Look at the pool after the server has answered. An outage of the server takes no rounds.
    pub(super) fn is_over(&mut self, pool: &RemotePoolDriver) -> bool {
        self.rounds = if pool.waits_for_a_replacement() {
            self.rounds + 1
        } else {
            0
        };
        RECONCILE_INTERVAL * self.rounds >= self.limit
    }
}

/// The work of a lost worker is not repeated, because nothing proves that it has ended. The run
/// then fails where it needs that work or a worker, with an error that names neither. The
/// person gets the reason, and the original error stays in the program's log.
///
/// An error that a script raised itself stays as it is.
pub(super) fn name_lost_worker(
    pool: &Arc<RemotePoolDriver>,
    outcome: NativeExecutionResult<RemotePoolExecutionOutcome>,
) -> NativeExecutionResult<RemotePoolExecutionOutcome> {
    let error = match &outcome {
        Ok(Ok(result)) if !result.cancelled => match &result.response {
            ProgramExecutionResponse::Failure { message } => message.clone(),
            _ => return outcome,
        },
        Ok(Err(RemoteExecutionStop::Indeterminate(message))) => message.clone(),
        Err(error) if !matches!(error, NativeExecutionError::Cancelled) => error.to_string(),
        _ => return outcome,
    };
    if !pool.lost_work_with_a_worker() {
        return outcome;
    }
    eprintln!("the run ends because a worker was lost: {error}");
    Ok(Err(RemoteExecutionStop::Indeterminate(WORKER_LOST.into())))
}
