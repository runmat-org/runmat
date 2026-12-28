//! One local run: Ctrl-C and the optional time limit stop it in whatever phase it is.
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use runmat_analysis_fea::progress::{FeaProgressEvent, FeaProgressPhase};
use runmat_execution::cancellation::{CancellationSource, CancellationToken};
use runmat_execution_runner_native::{
    FeaExecutionError, LocalFeaExecution, LocalFeaExecutionOptions, LocalFeaProgressObserver,
    RunTimeLimit, RunTimeLimitReached,
};
use runmat_runtime::analysis::FeaRootSelector;

use super::{FeaComputeAllocation, NativeCheckedFeaSource};
use crate::commands::stop::{next_press, Press, Watch, STOP_GRACE};

/// Unlike `eprintln!`, does not panic when the reader of standard error is gone.
fn say(text: &str) {
    let _ = writeln!(std::io::stderr(), "{text}");
}

fn limit_text(reached: &RunTimeLimitReached) -> String {
    format!("{reached} Run it again with a longer `--time-limit`, or without it for no limit.")
}

/// Whether the run has begun to save results. A sweep saves each case when it is complete.
#[derive(Clone, Default)]
struct Saving(Arc<AtomicBool>);

impl Saving {
    fn note(&self, phase: FeaProgressPhase) {
        if phase == FeaProgressPhase::ArtifactPersistence {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    fn observer(&self, host: Option<LocalFeaProgressObserver>) -> LocalFeaProgressObserver {
        let saving = self.clone();
        Arc::new(move |event: FeaProgressEvent| {
            saving.note(event.phase);
            if let Some(host) = &host {
                host(event);
            }
        })
    }

    /// What a cancelled run says about its results.
    fn cancelled(&self) -> String {
        if self.0.load(Ordering::Relaxed) {
            "the run was cancelled after it began to save results, so some may be saved".into()
        } else {
            FeaExecutionError::Cancelled.to_string()
        }
    }
}

/// Cancels the run at Ctrl-C and at the time limit, which ends its worker processes. A second Ctrl-C
/// ends this process at once; so does a call that does not return in time, such as one that reads a
/// large CAD file. Workers end with this process.
async fn watch(
    mut press: Press,
    stop: CancellationSource,
    limit: Option<RunTimeLimit>,
    saving: Saving,
) {
    let mut presses = 0_u32;
    let mut stopping: Option<Instant> = None;
    loop {
        // `press` is kept across rounds: a new listener would miss a press between two of them.
        tokio::select! {
            pressed = &mut press => {
                if pressed.is_ok() {
                    press = next_press().await;
                    presses += 1;
                    if presses > 1 {
                        std::process::exit(130);
                    }
                    stop.cancel(runmat_execution::CancellationReason::User);
                    say("Cancelling. Press Ctrl-C again to stop now.");
                    stopping.get_or_insert_with(Instant::now);
                } else {
                    // Without Ctrl-C the time limit still ends the run.
                    press = Box::pin(std::future::pending());
                }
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
                _ => saving.cancelled(),
            };
            say(&format!("error: {reason}"));
            std::process::exit(1);
        }
    }
}

/// `observe` makes the progress observer; the token it gets is cancelled on Ctrl-C.
pub(super) async fn execute(
    source: &NativeCheckedFeaSource,
    root: FeaRootSelector,
    compute: &FeaComputeAllocation,
    time_limit: Option<RunTimeLimit>,
    observe: impl FnOnce(CancellationToken) -> Option<LocalFeaProgressObserver>,
) -> Result<LocalFeaExecution> {
    let stop = CancellationSource::new();
    let interrupted = stop.token();
    let progress_observer = observe(interrupted.clone());
    let saving = Saving::default();
    let (limit, saved) = (time_limit.clone(), saving.clone());
    let watch = Watch::start(|press| watch(press, stop, limit, saved))?;
    let result = runmat_runtime::interrupt::with_interrupt(
        interrupted.clone(),
        super::super::outside_code::solve(
            &source.session_source,
            LocalFeaExecutionOptions {
                root: Some(root),
                workers: None,
                backend: compute.backend,
                accelerators: compute.accelerators.clone(),
                accelerator_placement: compute.placement.clone(),
                progress_observer: Some(saving.observer(progress_observer)),
                time_limit,
                ..Default::default()
            },
        ),
    )
    .await;
    drop(watch);
    match result {
        Err(_) if interrupted.is_cancelled() => {
            anyhow::bail!(saving.cancelled())
        }
        Err(FeaExecutionError::TimeLimit(reached)) => anyhow::bail!(limit_text(&reached)),
        result => result.map_err(anyhow::Error::msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancelled_run_promises_no_empty_result_folder_once_it_saves() {
        let saving = Saving::default();
        let text = |phase| {
            saving.note(phase);
            saving.cancelled()
        };
        assert_eq!(
            text(FeaProgressPhase::Solve),
            "the run was cancelled; no result was saved"
        );
        assert_eq!(
            text(FeaProgressPhase::ArtifactPersistence),
            "the run was cancelled after it began to save results, so some may be saved"
        );
        // A second case of a sweep goes on after the first is saved.
        assert!(text(FeaProgressPhase::Solve).contains("some may be saved"));
    }
}
