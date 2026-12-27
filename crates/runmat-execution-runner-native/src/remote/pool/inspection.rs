//! Read original scheduler metadata under its owner lock; no whole-pool copies.
use super::RemotePoolDriver;
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::TaskId;
use std::collections::BTreeSet;

fn retained_console(
    attempt: &runmat_execution_runner::task::AttemptRecord,
) -> (
    Option<&runmat_execution::console::ConsoleTranscript>,
    &[runmat_execution::console::ScopedConsoleTranscript],
    Option<runmat_execution::console::ConsoleSourceIdentity>,
) {
    if let Some(terminal) = attempt.terminal.as_ref().filter(|terminal| {
        terminal.console.is_some()
            || !terminal.console_scopes.is_empty()
            || terminal.delegated_console_root.is_some()
    }) {
        (
            terminal.console.as_deref(),
            &terminal.console_scopes,
            terminal.delegated_console_root,
        )
    } else if let Some(retired) = &attempt.unverified_retirement {
        (
            retired.console.as_deref(),
            &retired.console_scopes,
            retired.delegated_console_root,
        )
    } else {
        (None, &[], None)
    }
}

impl RemotePoolDriver {
    /// The builds of the workers that have registered.
    pub(in crate::remote) fn worker_builds(
        &self,
    ) -> NativeExecutionResult<Vec<runmat_execution::host::RunMatBuild>> {
        let driver = self.driver.lock().expect("remote driver poisoned");
        let pool = driver
            .pool_record(self.pool_id)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))?;
        Ok(pool
            .workers
            .values()
            .map(|worker| (&worker.spec.host).into())
            .collect())
    }

    pub(crate) fn task_console_requested(&self, id: TaskId) -> bool {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .snapshot_ref()
            .tasks
            .get(&id)
            .is_some_and(|task| task.submission.request.console.is_some())
    }

    pub(crate) fn cancellation_state_flags(&self) -> (bool, bool) {
        use runmat_execution::state::TaskState;
        let driver = self.driver.lock().expect("remote driver poisoned");
        let mut flags = (false, false);
        for task in driver.snapshot_ref().tasks.values() {
            flags.0 |= task.state == TaskState::Indeterminate;
            flags.1 |= task.state == TaskState::Cancelled;
        }
        flags
    }

    pub(crate) fn has_task_state(&self, state: runmat_execution::state::TaskState) -> bool {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .snapshot_ref()
            .tasks
            .values()
            .any(|task| task.state == state)
    }

    pub(crate) fn task_state(&self, id: TaskId) -> Option<runmat_execution::state::TaskState> {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .snapshot_ref()
            .tasks
            .get(&id)
            .map(|task| task.state)
    }

    pub(crate) fn encode_terminal_console(
        &self,
        task_id: TaskId,
        outputs: &runmat_execution_artifact::ProgramExecutionOutputs,
    ) -> NativeExecutionResult<Vec<u8>> {
        let admitted_budget = self.console_retention_limits();
        let driver = self.driver.lock().expect("remote driver poisoned");
        let task = driver
            .task_record(task_id)
            .map_err(NativeExecutionError::Driver)?;
        let attempt = if let Some(committed) = &task.committed {
            driver.snapshot_ref().attempts.get(&committed.attempt_id)
        } else {
            driver
                .snapshot_ref()
                .attempts
                .values()
                .filter(|attempt| attempt.request.task_id == task_id)
                .max_by_key(|attempt| attempt.request.ordinal)
        };
        // Root, source inventory and delegation marker share one retained
        // observation, including an interrupted prefix from retirement.
        let (console, _, delegated_root) =
            attempt.map(retained_console).unwrap_or((None, &[], None));
        if let Some(console) = console {
            if Some(console.limits()) != task.submission.request.console {
                return Err(NativeExecutionError::Protocol(
                    "retained console differs from admitted task controls".into(),
                ));
            }
        }
        let root_attempt = attempt.map(|attempt| attempt.request.id);
        let mut scopes = Vec::new();
        for attempt in driver.snapshot_ref().attempts.values() {
            let (transcript, nested, _) = retained_console(attempt);
            for scope in nested {
                if scopes.len() >= admitted_budget.map_or(0, |budget| budget.max_scopes as usize) {
                    return Err(NativeExecutionError::Protocol(
                        "retained console source inventory exceeds admission".into(),
                    ));
                }
                scopes.push(runmat_execution_artifact::ProgramExecutionConsoleScopeRef {
                    scope_id: scope.scope_id,
                    pool_id: scope.pool_id,
                    task_id: scope.task_id,
                    attempt_id: scope.attempt_id,
                    transcript: &scope.transcript,
                });
            }
            if Some(attempt.request.id) == root_attempt {
                continue;
            }
            let Some(transcript) = transcript else {
                continue;
            };
            if Some(transcript.limits()) != attempt.request.task.console {
                return Err(NativeExecutionError::Protocol(
                    "retained child console differs from admitted attempt controls".into(),
                ));
            }
            if scopes.len() >= admitted_budget.map_or(0, |budget| budget.max_scopes as usize) {
                return Err(NativeExecutionError::Protocol(
                    "retained console source inventory exceeds admission".into(),
                ));
            }
            scopes.push(runmat_execution_artifact::ProgramExecutionConsoleScopeRef {
                scope_id: attempt.request.scope_id,
                pool_id: attempt.request.task.pool_id,
                task_id: attempt.request.task_id,
                attempt_id: attempt.request.id,
                transcript,
            });
        }
        // Identity order is deterministic inventory order, never a claim of
        // chronology between independent attempt transcripts.
        scopes.sort_by_key(|scope| {
            (
                scope.scope_id,
                scope.pool_id,
                scope.task_id,
                scope.attempt_id,
            )
        });
        let budget = if console.is_some() || !scopes.is_empty() {
            admitted_budget
        } else {
            None
        };
        outputs
            .encode_with_retained_console(console, &scopes, budget, delegated_root)
            .map_err(|error| NativeExecutionError::Protocol(error.to_string()))
    }

    /// Query only authenticated retained scheduler metadata under its owner lock.
    /// This is generic task state, independent of any FEA producer identity.
    pub(crate) fn retained_committed_task_ids(
        &self,
        candidates: &BTreeSet<TaskId>,
    ) -> BTreeSet<TaskId> {
        let driver = self.driver.lock().expect("remote driver poisoned");
        candidates
            .iter()
            .copied()
            .filter(|id| {
                driver.task_record(*id).is_ok_and(|task| {
                    task.submission.request.scope_id == self.scope_id
                        && task.submission.request.pool_id == self.pool_id
                        && task.state == runmat_execution::state::TaskState::Succeeded
                        && task.committed.is_some()
                })
            })
            .collect()
    }

    /// Original admitted task/history captured under the driver lock, without a pool copy.
    pub fn task_execution_evidence(
        &self,
        task_id: TaskId,
    ) -> NativeExecutionResult<runmat_execution_runner::TaskExecutionEvidence> {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .task_execution_evidence(task_id)
            .map_err(NativeExecutionError::Driver)
    }

    pub fn snapshot(&self) -> runmat_execution_runner::DriverSnapshot {
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .snapshot()
    }

    /// Advisory inspection only; actual launches remain admitted by the shared driver.
    pub(in crate::remote) async fn worker_is_ready_and_routed(
        &self,
        worker_id: runmat_execution::identity::WorkerId,
    ) -> bool {
        if !self.channels.read().await.contains_key(&worker_id) {
            return false;
        }
        self.driver
            .lock()
            .expect("remote driver poisoned")
            .pool_record(self.pool_id)
            .is_ok_and(|pool| {
                pool.workers.get(&worker_id).is_some_and(|worker| {
                    worker.lifecycle == runmat_execution_runner::pool::WorkerLifecycle::Ready
                })
            })
    }

    /// This process had the worker, and its route has ended for good.
    pub(in crate::remote) fn worker_was_lost(
        &self,
        worker_id: runmat_execution::identity::WorkerId,
    ) -> bool {
        let admitted = self
            .admitted_workers
            .lock()
            .expect("admitted workers poisoned")
            .contains(&worker_id);
        admitted
            && self
                .driver
                .lock()
                .expect("remote driver poisoned")
                .pool_record(self.pool_id)
                .is_ok_and(|pool| {
                    pool.workers.get(&worker_id).is_some_and(|worker| {
                        worker.lifecycle == runmat_execution_runner::pool::WorkerLifecycle::Lost
                    })
                })
    }

    /// Remember that work was refused while every worker of the run was lost. A replacement can
    /// join before the run ends, and the refusal still is why it ends.
    pub(super) fn note_refusal(&self, error: &NativeExecutionError) {
        let NativeExecutionError::Driver(runmat_execution_runner::RunnerError::PoolCapacity(_)) =
            error
        else {
            return;
        };
        let driver = self.driver.lock().expect("remote driver poisoned");
        if driver.pool_record(self.pool_id).is_ok_and(|pool| {
            has_lost_worker(pool) && !pool.workers.values().any(|worker| worker.accepts_work())
        }) {
            self.refused_without_workers
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Remember that work failed by itself. A worker that is lost while the run ends does not
    /// explain that failure.
    pub(crate) fn note_own_failure(&self) {
        if !self.lost_work_with_a_worker() {
            self.failed_before_a_loss
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    pub(in crate::remote) fn failed_by_itself(&self) -> bool {
        self.failed_before_a_loss
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Why all work of the run was cancelled, if it was.
    pub(in crate::remote) fn cancelled_for(&self) -> Option<runmat_execution::CancellationReason> {
        let driver = self.driver.lock().expect("remote driver poisoned");
        let cancelled = driver.snapshot_ref().cancellation.state(self.scope_id);
        cancelled.map(|state| state.reason)
    }

    /// Work waits, every worker that could do it is gone, and at least one of them was lost.
    pub(in crate::remote) fn waits_for_a_replacement(&self) -> bool {
        use runmat_execution::state::TaskState;
        let held = self
            .awaiting_retirement
            .lock()
            .expect("late retirement registry poisoned");
        let driver = self.driver.lock().expect("remote driver poisoned");
        let snapshot = driver.snapshot_ref();
        let waits = snapshot.tasks.values().any(|task| {
            matches!(
                task.state,
                TaskState::Deferred | TaskState::Ready | TaskState::Assigned | TaskState::Running
            )
        });
        waits
            && snapshot.pools.get(&self.pool_id).is_some_and(|pool| {
                has_lost_worker(pool)
                    && !pool.workers.values().any(|worker| {
                        worker.accepts_work()
                            || held
                                .get(&worker.spec.id)
                                .is_some_and(|held| held.is_awaited())
                    })
            })
    }

    /// The run lost work with a worker, or had no worker left for its next work.
    pub(in crate::remote) fn lost_work_with_a_worker(&self) -> bool {
        if self
            .failed_before_a_loss
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return false;
        }
        self.refused_without_workers
            .load(std::sync::atomic::Ordering::Acquire)
            || (self.has_task_state(runmat_execution::state::TaskState::Indeterminate)
                && self
                    .driver
                    .lock()
                    .expect("remote driver poisoned")
                    .pool_record(self.pool_id)
                    .is_ok_and(has_lost_worker))
    }

    /// True for the first fault since the worker's last admission.
    pub(in crate::remote) fn remember_admission_fault(
        &self,
        worker_id: runmat_execution::identity::WorkerId,
        fault: String,
    ) -> bool {
        let first = self.forget_admission_fault(worker_id);
        self.admission_faults
            .lock()
            .expect("admission faults poisoned")
            .push((worker_id, fault));
        first
    }

    /// True when the worker had no fault.
    pub(in crate::remote) fn forget_admission_fault(
        &self,
        worker_id: runmat_execution::identity::WorkerId,
    ) -> bool {
        let mut faults = self
            .admission_faults
            .lock()
            .expect("admission faults poisoned");
        let before = faults.len();
        faults.retain(|(worker, _)| *worker != worker_id);
        faults.len() == before
    }

    /// Why the worker that failed last couldn't join, unless it has joined since.
    pub(in crate::remote) fn last_admission_fault(&self) -> Option<String> {
        self.admission_faults
            .lock()
            .expect("admission faults poisoned")
            .last()
            .map(|(_, fault)| fault.clone())
    }

    /// Ready for work, or answered and only waiting for the proof that its attempt is over.
    pub(in crate::remote) async fn keeps_worker(
        &self,
        worker_id: runmat_execution::identity::WorkerId,
    ) -> bool {
        self.worker_is_ready_and_routed(worker_id).await
            || (self.awaits_retirement(worker_id)
                && self.channels.read().await.contains_key(&worker_id))
    }
}

fn has_lost_worker(pool: &runmat_execution_runner::pool::PoolRecord) -> bool {
    pool.workers
        .values()
        .any(|worker| worker.lifecycle == runmat_execution_runner::pool::WorkerLifecycle::Lost)
}
