//! The wait for a machine for the first worker of a run.

use std::time::Duration;

use rand::Rng as _;
use runmat_execution_transport_native::control::{
    DriverAuthority, DriverControlPlane, DriverWorkerPool, ResourceRequest,
};
use runmat_execution_transport_native::{TransportError, TransportResult};
use tokio::sync::watch;

use crate::{NativeExecutionError, NativeExecutionResult};

const LONGEST_PAUSE: Duration = Duration::from_secs(15);
const LIST_PAUSE: Duration = Duration::from_secs(5);
const LIST_TIMEOUT: Duration = Duration::from_secs(10);

/// When a run last asked for its list of workers. A full cluster refuses every request of every
/// run, so the list is not read each time.
pub(super) struct LastList {
    at: Option<tokio::time::Instant>,
    cancellation: watch::Receiver<bool>,
}

impl LastList {
    pub(super) fn new(cancellation: watch::Receiver<bool>) -> Self {
        Self {
            at: None,
            cancellation,
        }
    }

    /// Read the list if it is due. A cancelled run doesn't wait for it.
    async fn read(
        &mut self,
        control: &dyn DriverControlPlane,
        authority: &DriverAuthority,
    ) -> Option<DriverWorkerPool> {
        let now = tokio::time::Instant::now();
        if self.at.is_some_and(|last| now - last < LIST_PAUSE) {
            return None;
        }
        self.at = Some(now);
        tokio::select! {
            biased;
            Ok(_) = self.cancellation.wait_for(|cancelled| *cancelled) => None,
            list = tokio::time::timeout(LIST_TIMEOUT, control.list_workers(authority)) => {
                list.ok()?.ok()
            }
        }
    }
}

/// Whether the server holds a machine for one of these workers.
pub(super) fn any_placed(pool: &DriverWorkerPool) -> bool {
    pool.workers
        .iter()
        .any(|worker| matches!(worker.state.as_str(), "offered" | "active"))
}

/// How long a run waits. Two runs that each hold a place can wait for each other, so the wait
/// ends, and it ends at different times for the two.
pub(super) fn patience() -> Duration {
    Duration::from_secs(rand::thread_rng().gen_range(9 * 60..=11 * 60))
}

/// Ask for all workers of the run. The server refuses the whole request when it has no machine for
/// one of them, although it may have placed others; its list then names those. Without that list
/// the refusal stands.
pub(super) async fn request_workers(
    control: &dyn DriverControlPlane,
    authority: &DriverAuthority,
    generation: u64,
    desired_workers: u32,
    resources: &ResourceRequest,
    last_list: &mut LastList,
) -> TransportResult<DriverWorkerPool> {
    let answer = control
        .resize_workers(authority, generation, desired_workers, resources.clone())
        .await;
    if !matches!(
        answer,
        Err(TransportError::NoFreeMachine | TransportError::TooLarge)
    ) {
        return answer;
    }
    match last_list.read(control, authority).await {
        Some(pool)
            if pool.generation == generation + 1
                && pool.desired_workers == desired_workers
                && pool.resources == *resources
                && any_placed(&pool) =>
        {
            Ok(pool)
        }
        _ => answer,
    }
}

/// Ask for the workers until a machine is free for at least one, the run is cancelled or `patience`
/// is over.
pub(super) async fn first_workers(
    control: &dyn DriverControlPlane,
    authority: &DriverAuthority,
    desired_workers: u32,
    resources: &ResourceRequest,
    mut cancellation: watch::Receiver<bool>,
    patience: Duration,
) -> TransportResult<DriverWorkerPool> {
    let begin = tokio::time::Instant::now();
    let mut pause = Duration::from_secs(1);
    let mut told = false;
    let mut last_list = LastList::new(cancellation.clone());
    loop {
        let answer = request_workers(
            control,
            authority,
            0,
            desired_workers,
            resources,
            &mut last_list,
        )
        .await;
        let waited = begin.elapsed();
        if !matches!(answer, Err(TransportError::NoFreeMachine)) || waited >= patience {
            return answer;
        }
        if !told {
            eprintln!("Waiting for a free machine for this run's worker.");
            told = true;
        }
        tokio::select! {
            () = tokio::time::sleep(pause.min(patience - waited)) => {}
            Ok(_) = cancellation.wait_for(|cancelled| *cancelled) => return answer,
        }
        pause = (pause * 2).min(LONGEST_PAUSE);
    }
}

/// Why the run ends without its first worker, if the cluster has no machine for it.
pub(super) fn refusal(error: &TransportError) -> Option<NativeExecutionError> {
    let (reason, text) = match error {
        TransportError::NoFreeMachine => (
            "no-free-machine",
            "The cluster had no free machine for this run's worker for about 10 minutes, so nothing was computed. Send the run again later.".into(),
        ),
        TransportError::TooLarge => ("request-exceeds-nodes", error.to_string()),
        _ => return None,
    };
    Some(NativeExecutionError::NoWorker { reason, text })
}

/// A run that has workers goes on with them when the cluster has no machine for another.
pub(super) fn or_present(
    answer: TransportResult<DriverWorkerPool>,
    present: &DriverWorkerPool,
) -> NativeExecutionResult<DriverWorkerPool> {
    match answer {
        Err(TransportError::NoFreeMachine | TransportError::TooLarge) => Ok(present.clone()),
        answer => answer.map_err(|error| NativeExecutionError::Protocol(error.to_string())),
    }
}

#[cfg(test)]
mod tests;
