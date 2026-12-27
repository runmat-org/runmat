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

/// How long a run waits. Two runs that each hold a place can wait for each other, so the wait
/// ends, and it ends at different times for the two.
pub(super) fn patience() -> Duration {
    Duration::from_secs(rand::thread_rng().gen_range(9 * 60..=11 * 60))
}

/// Ask for the workers until a machine is free, the run is cancelled or `patience` is over.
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
    loop {
        let answer = control
            .resize_workers(authority, 0, desired_workers, resources.clone())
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
