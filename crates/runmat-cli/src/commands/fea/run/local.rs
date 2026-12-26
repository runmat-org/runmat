//! One local run: Ctrl-C and the optional time limit stop it in whatever phase it is.
use std::io::Write as _;
use std::time::{Duration, Instant};

use anyhow::Result;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution_runner_native::{
    FeaExecutionError, LocalFeaExecution, LocalFeaExecutionOptions, RunTimeLimit,
    RunTimeLimitReached,
};
use runmat_runtime::analysis::FeaRootSelector;

use super::{FeaComputeAllocation, NativeCheckedFeaSource};

/// How long a stopped run may take to end by itself: a worker that does not answer gets 2 s before
/// it is killed.
const STOP_GRACE: Duration = Duration::from_secs(5);

/// Unlike `eprintln!`, does not panic when the reader of standard error is gone.
fn say(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

fn limit_text(reached: &RunTimeLimitReached) -> String {
    format!("{reached} Run it again with a longer `--time-limit`, or without it for no limit.")
}

pub(super) async fn execute(
    source: &NativeCheckedFeaSource,
    root: FeaRootSelector,
    compute: &FeaComputeAllocation,
    time_limit: Option<RunTimeLimit>,
) -> Result<LocalFeaExecution> {
    let stop = CancellationSource::new();
    let interrupted = stop.token();
    let limit = time_limit.clone();
    // Ctrl-C and the time limit cancel the run, which ends its worker processes and saves nothing.
    // A second Ctrl-C ends this process at once; so does a call that does not return in time, such
    // as one that reads a large CAD file. Workers end with this process.
    let signals = tokio::spawn(async move {
        let mut presses = 0_u32;
        let mut stopping: Option<Instant> = None;
        // Kept across rounds: a new listener would miss a press between two of them.
        let mut press = Box::pin(tokio::signal::ctrl_c());
        loop {
            tokio::select! {
                signal = &mut press => {
                    if signal.is_err() {
                        return;
                    }
                    press = Box::pin(tokio::signal::ctrl_c());
                    presses += 1;
                    if presses > 1 {
                        std::process::exit(130);
                    }
                    stop.cancel(runmat_execution::CancellationReason::User);
                    say("Cancelling. Press Ctrl-C again to stop now.");
                    stopping.get_or_insert_with(Instant::now);
                }
                _ = tokio::time::sleep(Duration::from_millis(200)) => {}
            }
            let reached = limit.as_ref().and_then(RunTimeLimit::reached);
            if reached.is_some() {
                stopping.get_or_insert_with(Instant::now);
            }
            if stopping.is_some_and(|since| since.elapsed() >= STOP_GRACE) {
                let reason = match reached {
                    Some(reached) if presses == 0 => limit_text(&reached),
                    _ => FeaExecutionError::Cancelled.to_string(),
                };
                say(&format!("error: {reason}"));
                std::process::exit(1);
            }
        }
    });
    let result = runmat_runtime::interrupt::with_interrupt(
        interrupted.clone(),
        runmat_execution_runner_native::execute_checked_fea_locally(
            &source.session_source,
            LocalFeaExecutionOptions {
                root: Some(root),
                workers: None,
                backend: compute.backend,
                accelerators: compute.accelerators.clone(),
                accelerator_placement: compute.placement.clone(),
                progress_observer: super::super::progress::observer_from_env(),
                time_limit,
                ..Default::default()
            },
        ),
    )
    .await;
    signals.abort();
    match result {
        Err(_) if interrupted.is_cancelled() => {
            anyhow::bail!(FeaExecutionError::Cancelled)
        }
        Err(FeaExecutionError::TimeLimit(reached)) => anyhow::bail!(limit_text(&reached)),
        result => result.map_err(anyhow::Error::msg),
    }
}
