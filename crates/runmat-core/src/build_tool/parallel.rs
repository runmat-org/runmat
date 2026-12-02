//! `buildtool -parallel`: run each ready task of an admitted BuildFile on a
//! worker of the current parallel pool.
//!
//! A task starts only after every task it depends on has finished. Tasks
//! that must run on the client (built-in task classes and tasks with no
//! actions) run there; every other task is scheduled on a free worker. Lines
//! follow the R2026a buildtool example: `== Scheduled t (Worker n)` when a
//! task is sent to a worker, `== Completed t (Worker n)` when the worker
//! returns, then `** Done t` (or the failure block and `** Failed t`).
//!
//! Failures: without `-continueOnFailure` no new task starts after a task
//! fails; tasks already running finish and are reported, and every task not
//! started is skipped. With `-continueOnFailure` every task whose
//! dependencies all succeeded still runs, and the dependents of a failed
//! task are skipped. Either way the build ends with the summary and the
//! first failure's error, as the serial runner does.

use std::collections::{BTreeSet, HashMap};

use futures::future::LocalBoxFuture;
use futures::stream::{FuturesUnordered, StreamExt};
use runmat_runtime::context::{RuntimeBuildTaskArgumentGroup, RuntimeBuildTaskArguments};
use runmat_types::verbosity::Verbosity;

use super::observation::{invalid_task_arguments, BuildOutput};
use super::BuildTaskRunOutcome;
use crate::RunError;

/// Where one started task runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BuildTaskPlacement {
    Client,
    Worker,
}

/// The effect of one started task: the outer error ends the build (an
/// admission or cancellation failure), the inner one is the task's failure.
pub(crate) type StartedBuildTask<'f> = LocalBoxFuture<'f, Result<Result<(), RunError>, RunError>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Pending,
    Running,
    /// Finished without failure: completed, up to date, or user skipped.
    Succeeded,
    /// Failed, or not run because a dependency failed.
    Failed,
    /// Not run because the build stopped at an earlier failure.
    NotRun,
}

impl super::SelectedBuildPlan {
    /// Whether `task` runs on the client in a parallel build. R2026a runs a
    /// TestTask (and the other built-in task classes) on the client.
    pub(crate) fn runs_on_client(&self, task: &str) -> bool {
        self.task(task)
            .is_none_or(|node| node.builtin().is_some() || node.actions().len() == 0)
    }

    /// Schedule the selected tasks on `workers` pool workers. `start` returns
    /// the effect of one task at its placement; it is polled together with
    /// every other running task.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn drive_parallel<'args, 'f>(
        &self,
        requested: &[&str],
        skip: &[String],
        task_arguments: Option<&'args RuntimeBuildTaskArguments>,
        continue_on_failure: bool,
        verbosity: Verbosity,
        workers: usize,
        check: impl Fn() -> Result<(), RunError>,
        start: impl Fn(
            &str,
            Option<RuntimeBuildTaskArgumentGroup<'args>>,
            BuildTaskPlacement,
        ) -> StartedBuildTask<'f>,
    ) -> Result<(), RunError> {
        let build_start = runmat_time::Instant::now();
        check()?;
        let graph_error = |error: super::BuildPlanError| {
            RunError::Runtime(
                runmat_runtime::build_runtime_error(error.to_string())
                    .with_identifier("RunMat:BuildTool:SelectedBuildFile")
                    .build(),
            )
        };
        let ordered = self.ordered_tasks(requested).map_err(graph_error)?;
        let skipped = self.validate_skip_names(skip).map_err(graph_error)?;
        let requested_indices = match task_arguments {
            Some(arguments) => {
                if arguments.task_count() != requested.len() {
                    return Err(invalid_task_arguments(
                        "taskArgs does not match the requested tasks",
                    ));
                }
                let mut indices = HashMap::with_capacity(requested.len());
                for (index, &name) in requested.iter().enumerate() {
                    if indices.insert(name, index).is_some() && arguments.is_grouped() {
                        return Err(invalid_task_arguments(
                            "grouped taskArgs cannot assign more than one group to the same task",
                        ));
                    }
                }
                Some(indices)
            }
            None => None,
        };
        let workers = workers.max(1);
        let mut free: BTreeSet<usize> = (1..=workers).collect();
        let mut state: HashMap<&str, State> =
            ordered.iter().map(|task| (*task, State::Pending)).collect();
        let mut incremental_of = HashMap::new();
        let mut output = BuildOutput::new(verbosity, ordered.len());
        let mut first_failure: Option<RunError> = None;
        let mut halted = false;
        type Finished<'p> = (&'p str, Option<usize>, Result<Result<(), RunError>, RunError>);
        let mut running: FuturesUnordered<LocalBoxFuture<'_, Finished<'_>>> =
            FuturesUnordered::new();
        loop {
            // One forward pass in dependency order settles every task whose
            // dependencies are known, and starts the ones that can run now.
            for &task in &ordered {
                check()?;
                if state[task] != State::Pending {
                    continue;
                }
                let dependencies = self
                    .task(task)
                    .map(|node| node.dependencies().collect::<Vec<_>>())
                    .unwrap_or_default();
                let dependency_states = dependencies
                    .iter()
                    .filter_map(|name| state.get(name).copied())
                    .collect::<Vec<_>>();
                if skipped.contains(task) {
                    // Skipping is a user override, not a failure to propagate.
                    output.not_run(task, &BuildTaskRunOutcome::UserSkipped)?;
                    state.insert(task, State::Succeeded);
                    continue;
                }
                if dependency_states.contains(&State::Failed) {
                    output.not_run(task, &BuildTaskRunOutcome::DependencyFailed)?;
                    state.insert(task, State::Failed);
                    continue;
                }
                if dependency_states
                    .iter()
                    .any(|dependency| *dependency != State::Succeeded)
                {
                    if halted
                        && !dependency_states
                            .iter()
                            .any(|dependency| *dependency == State::Running)
                    {
                        output.not_run(task, &BuildTaskRunOutcome::NotRunAfterFailure)?;
                        state.insert(task, State::NotRun);
                    }
                    continue;
                }
                if halted {
                    output.not_run(task, &BuildTaskRunOutcome::NotRunAfterFailure)?;
                    state.insert(task, State::NotRun);
                    continue;
                }
                let placement = if self.runs_on_client(task) {
                    BuildTaskPlacement::Client
                } else {
                    BuildTaskPlacement::Worker
                };
                if placement == BuildTaskPlacement::Worker && free.is_empty() {
                    continue;
                }
                let group = match (&requested_indices, task_arguments) {
                    (Some(indices), Some(arguments)) => indices
                        .get(task)
                        .map(|&index| arguments.for_task(index))
                        .transpose()?,
                    _ => None,
                };
                if let Some(group) = &group {
                    if !group.is_empty()
                        && self
                            .task(task)
                            .is_some_and(|node| node.actions().len() != 1)
                    {
                        return Err(invalid_task_arguments(
                            "task arguments currently require a task with one selected action",
                        ));
                    }
                }
                let incremental = match (self.root_folder(), self.task(task)) {
                    (Some(root), Some(node))
                        if node.incremental().participates()
                            && group.as_ref().is_none_or(|group| group.is_empty()) =>
                    {
                        Some((root.to_path_buf(), node.incremental().clone()))
                    }
                    _ => None,
                };
                if let Some((root, declared)) = &incremental {
                    if super::incremental::is_up_to_date(root, task, declared).await {
                        output.not_run(task, &BuildTaskRunOutcome::UpToDate)?;
                        state.insert(task, State::Succeeded);
                        continue;
                    }
                }
                if let Some(incremental) = incremental {
                    incremental_of.insert(task, incremental);
                }
                let slot = match placement {
                    BuildTaskPlacement::Worker => {
                        let slot = free.pop_first().expect("a free worker was checked");
                        output.line(
                            Verbosity::Concise,
                            format!("== Scheduled {task} (Worker {slot})"),
                        )?;
                        Some(slot)
                    }
                    BuildTaskPlacement::Client => None,
                };
                state.insert(task, State::Running);
                let effect = start(task, group, placement);
                running.push(Box::pin(async move { (task, slot, effect.await) }));
            }
            let Some((task, slot, result)) = running.next().await else {
                break;
            };
            check()?;
            let result = result?;
            if let Some(slot) = slot {
                free.insert(slot);
                output.line(
                    Verbosity::Concise,
                    format!("== Completed {task} (Worker {slot})"),
                )?;
            }
            if let Some((root, declared)) = incremental_of.remove(task) {
                if result.is_ok() {
                    super::incremental::record(&root, task, &declared).await;
                } else {
                    super::incremental::forget(&root, task, &declared).await;
                }
            }
            match result {
                Ok(()) => {
                    output.line(Verbosity::Concise, format!("** Done {task}"))?;
                    state.insert(task, State::Succeeded);
                }
                Err(error) => {
                    output.finished(task, Some(&error))?;
                    state.insert(task, State::Failed);
                    halted |= !continue_on_failure;
                    first_failure.get_or_insert(error);
                }
            }
        }
        // Tasks still pending waited on a task that never started.
        for &task in &ordered {
            if state[task] == State::Pending {
                output.not_run(task, &BuildTaskRunOutcome::NotRunAfterFailure)?;
            }
        }
        check()?;
        output.summary(build_start.elapsed())?;
        match first_failure {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
