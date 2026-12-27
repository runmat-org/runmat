//! The optional time limit of one local run.
//!
//! The limit belongs to the run, never to the study: it changes no plan, checksum or saved
//! number. The host keeps a [`RunTimeLimit`] and may change it while the run is under way.
use super::{FeaExecutionError, LocalFeaExecution, LocalFeaExecutionOptions};
use runmat_analysis_fea::progress::{FeaProgressEvent, FeaProgressPhase, FeaProgressStatus};
use runmat_execution::cancellation::{CancellationSource, CancellationToken};
use runmat_execution::CancellationReason;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// A limit on the duration of one run, counted from [`RunTimeLimit::starting_now`].
#[derive(Clone, Debug)]
pub struct RunTimeLimit(Arc<Shared>);

#[derive(Debug)]
struct Shared {
    started: Instant,
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Debug)]
struct State {
    limit: Option<Duration>,
    phase: FeaProgressPhase,
    phase_started: Instant,
    reached: Option<RunTimeLimitReached>,
}

/// Why a run stopped at its time limit. `Display` states the facts; each host adds how its user
/// changes the limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunTimeLimitReached {
    pub limit: Duration,
    /// Where the run was when it stopped.
    pub phase: FeaProgressPhase,
    /// How long the run had been in that phase.
    pub phase_elapsed: Duration,
}

impl std::fmt::Display for RunTimeLimitReached {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&crate::limit_text::run(
            self.limit,
            self.phase,
            self.phase_elapsed,
        ))
    }
}

impl std::error::Error for RunTimeLimitReached {}

impl RunTimeLimit {
    /// Starts the run's clock. `None` places no limit until [`RunTimeLimit::set`] adds one.
    pub fn starting_now(limit: Option<Duration>) -> Self {
        let started = Instant::now();
        Self(Arc::new(Shared {
            started,
            state: Mutex::new(State {
                limit,
                phase: FeaProgressPhase::GeometryLoad,
                phase_started: started,
                reached: None,
            }),
            changed: Condvar::new(),
        }))
    }

    /// Changes the limit, also while the run is under way. A run that already reached its limit
    /// stays stopped.
    pub fn set(&self, limit: Option<Duration>) {
        self.0.state().limit = limit;
        self.0.changed.notify_all();
    }

    /// The current limit.
    pub fn limit(&self) -> Option<Duration> {
        self.0.state().limit
    }

    /// The limit this run stopped at, if it did.
    pub fn reached(&self) -> Option<RunTimeLimitReached> {
        self.0.state().reached.clone()
    }

    /// Does `work` that is part of the run outside its execution, such as a question to the
    /// person. At the limit `work` is interrupted, and the run's error is returned.
    pub async fn during<R>(&self, work: impl FnOnce() -> R) -> Result<R, FeaExecutionError> {
        let (token, _watch) = self.watch()?;
        let result = runmat_runtime::interrupt::with_interrupt(token, async { work() }).await;
        match self.reached() {
            Some(reached) => Err(FeaExecutionError::TimeLimit(Box::new(reached))),
            None => Ok(result),
        }
    }

    /// Watches the limit until the returned [`Watch`] is dropped; the token is cancelled at it.
    fn watch(&self) -> Result<(CancellationToken, Watch), FeaExecutionError> {
        let stop = CancellationSource::new();
        let token = stop.token();
        let watch = Watch {
            shared: Arc::clone(&self.0),
            finished: Arc::default(),
        };
        let (shared, finished) = (Arc::clone(&self.0), Arc::clone(&watch.finished));
        std::thread::Builder::new()
            .name("runmat-time-limit".into())
            .spawn(move || shared.watch(&stop, &finished))
            .map_err(|error| format!("cannot start the timer of the run's time limit: {error}"))?;
        Ok((token, watch))
    }

    fn observe(&self, event: &FeaProgressEvent) {
        let mut state = self.0.state();
        if state.phase != event.phase && event.status != FeaProgressStatus::Completed {
            state.phase = event.phase;
            state.phase_started = Instant::now();
        }
    }
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Waits on its own thread, so that a phase which computes without yielding is stopped too.
    fn watch(&self, stop: &CancellationSource, finished: &AtomicBool) {
        let mut state = self.state();
        while !finished.load(Ordering::Relaxed) {
            let Some(limit) = state.limit else {
                state = self
                    .changed
                    .wait(state)
                    .unwrap_or_else(|error| error.into_inner());
                continue;
            };
            let remaining = limit.saturating_sub(self.started.elapsed());
            if remaining.is_zero() {
                state.reached = Some(RunTimeLimitReached {
                    limit,
                    phase: state.phase,
                    phase_elapsed: state.phase_started.elapsed(),
                });
                drop(state);
                stop.cancel(CancellationReason::Deadline);
                return;
            }
            state = self
                .changed
                .wait_timeout(state, remaining)
                .unwrap_or_else(|error| error.into_inner())
                .0;
        }
    }
}

/// Ends the watching thread when the run ends or its future is dropped.
struct Watch {
    shared: Arc<Shared>,
    finished: Arc<AtomicBool>,
}

impl Drop for Watch {
    fn drop(&mut self) {
        // Set under the lock, so that the thread can't miss it between its check and its wait.
        let _state = self.shared.state();
        self.finished.store(true, Ordering::Relaxed);
        self.shared.changed.notify_all();
    }
}

/// Runs `run` under the time limit in `options`, when there is one.
pub(super) async fn supervise<F>(
    mut options: LocalFeaExecutionOptions,
    run: impl FnOnce(LocalFeaExecutionOptions) -> F,
) -> Result<LocalFeaExecution, FeaExecutionError>
where
    F: std::future::Future<Output = Result<LocalFeaExecution, FeaExecutionError>>,
{
    let Some(limit) = options.time_limit.clone() else {
        return run(options).await;
    };
    let host = options.progress_observer.take();
    let tracked = limit.clone();
    options.progress_observer = Some(Arc::new(move |event| {
        tracked.observe(&event);
        if let Some(host) = &host {
            host(event);
        }
    }));
    let (token, _watch) = limit.watch()?;
    let result = runmat_runtime::interrupt::with_interrupt(token, run(options)).await;
    match (result, limit.reached()) {
        // What a stopped run saved, or failed to save, stays the storage outcome.
        (Err(FeaExecutionError::Publication(error)), _) => {
            Err(FeaExecutionError::Publication(error))
        }
        (Err(_), Some(reached)) => Err(FeaExecutionError::TimeLimit(Box::new(reached))),
        (result, _) => result,
    }
}

#[cfg(test)]
#[path = "tests/time_limit.rs"]
mod tests;
