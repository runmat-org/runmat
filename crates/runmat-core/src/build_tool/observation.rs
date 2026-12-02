//! Observations from one completed serial run of an admitted BuildFile.

use crate::RunError;
use runmat_runtime::console::{record_console_line, ConsoleStream};
use runmat_runtime::{
    context::{
        BuildTaskResultState, BuildTaskResultView, RuntimeBuildTaskArgumentGroup,
        RuntimeBuildTaskArguments, RuntimeContext,
    },
    execution::RootedValue,
    source_context::SelectedProgramSourceOwner,
    BuiltinResult,
};
use runmat_types::verbosity::Verbosity;
use std::{ops::AsyncFnMut, time::Duration};

/// Command-window build output: `** Starting`/`** Finished` lines per task
/// at `Concise` and above, and the closing summary at `Terse` and above.
pub(super) struct BuildOutput {
    verbosity: Verbosity,
    total: usize,
    failed: usize,
    skipped: usize,
}

impl BuildOutput {
    pub(super) fn new(verbosity: Verbosity, total: usize) -> Self {
        Self {
            verbosity,
            total,
            failed: 0,
            skipped: 0,
        }
    }

    pub(super) fn line(&self, at_least: Verbosity, text: String) -> Result<(), RunError> {
        if self.verbosity >= at_least {
            record_console_line(ConsoleStream::Stdout, text)?;
        }
        Ok(())
    }

    fn starting(&self, task: &str) -> Result<(), RunError> {
        self.line(Verbosity::Concise, format!("** Starting {task}"))
    }

    pub(super) fn finished(
        &mut self,
        task: &str,
        error: Option<&RunError>,
    ) -> Result<(), RunError> {
        match error {
            None => self.line(Verbosity::Concise, format!("** Finished {task}"))?,
            Some(error) => {
                self.failed += 1;
                if self.verbosity >= Verbosity::Terse {
                    let rule = format!("## {}", "-".repeat(77));
                    record_console_line(ConsoleStream::Stderr, rule.clone())?;
                    for line in error.to_string().lines() {
                        record_console_line(ConsoleStream::Stderr, format!("## {line}"))?;
                    }
                    record_console_line(ConsoleStream::Stderr, rule)?;
                }
                self.line(Verbosity::Concise, format!("** Failed {task}"))?;
            }
        }
        self.line(Verbosity::Concise, String::new())
    }

    /// A task the runner did not invoke.
    pub(super) fn not_run(
        &mut self,
        task: &str,
        outcome: &BuildTaskRunOutcome,
    ) -> Result<(), RunError> {
        let reason = match outcome {
            BuildTaskRunOutcome::UserSkipped => "user requested",
            BuildTaskRunOutcome::UpToDate => "up-to-date",
            BuildTaskRunOutcome::DependencyFailed => "dependency failed",
            BuildTaskRunOutcome::NotRunAfterFailure => "build failed",
            BuildTaskRunOutcome::Completed | BuildTaskRunOutcome::Failed(_) => return Ok(()),
        };
        self.skipped += 1;
        if self.verbosity >= Verbosity::Detailed {
            self.line(Verbosity::Detailed, format!("** Skipped {task} ({reason})"))?;
        } else {
            self.line(Verbosity::Concise, format!("** Skipped {task}"))?;
        }
        self.line(Verbosity::Concise, String::new())
    }

    pub(super) fn summary(&self, elapsed: Duration) -> Result<(), RunError> {
        let status = if self.failed == 0 {
            "Build Successful:"
        } else {
            "Build Failed:"
        };
        let noun = if self.total == 1 { "Task" } else { "Tasks" };
        self.line(Verbosity::Terse, status.to_owned())?;
        self.line(
            Verbosity::Terse,
            format!(
                "    {} {noun}: {} Failed, {} Skipped",
                self.total, self.failed, self.skipped
            ),
        )?;
        self.line(
            Verbosity::Terse,
            format!(
                "    {} sec total build time",
                five_significant(elapsed.as_secs_f64())
            ),
        )
    }
}

/// `%.5g`-style seconds, as in `3.4923 sec total build time`.
fn five_significant(seconds: f64) -> String {
    if seconds <= 0.0 || !seconds.is_finite() {
        return "0".to_owned();
    }
    let decimals = (4 - seconds.log10().floor() as i32).max(0) as usize;
    let text = format!("{seconds:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        text
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SerialBuildReporting {
    ReturnFirstFailure,
    ContinueThenReturnFirstFailure,
    Observe { continue_on_failure: bool },
}

impl SerialBuildReporting {
    pub(crate) fn observes(self) -> bool {
        matches!(self, Self::Observe { .. })
    }

    pub(crate) fn for_command(continue_on_failure: bool) -> Self {
        if continue_on_failure {
            Self::ContinueThenReturnFirstFailure
        } else {
            Self::ReturnFirstFailure
        }
    }
}

impl super::SelectedBuildPlan {
    /// Walk and observe the same graph for both foreground execution owners.
    /// The owner supplies exact task invocation and distinguishes admission
    /// failure from a task action that ran and failed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn drive_serial<'args>(
        &self,
        requested: &[&str],
        skip: &[String],
        task_arguments: Option<&'args RuntimeBuildTaskArguments>,
        reporting: SerialBuildReporting,
        verbosity: Verbosity,
        check: impl Fn() -> Result<(), RunError>,
        mut invoke: impl AsyncFnMut(
            &str,
            Option<RuntimeBuildTaskArgumentGroup<'args>>,
        ) -> Result<(Result<(), RunError>, Duration), RunError>,
    ) -> Result<Option<BuildPlanRunReceipt>, RunError> {
        let start = reporting.observes().then(runmat_time::Instant::now);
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
        let requested_indices = if let Some(arguments) = task_arguments {
            if arguments.task_count() != requested.len() {
                return Err(invalid_task_arguments(
                    "taskArgs does not match the requested tasks",
                ));
            }
            let mut indices = std::collections::HashMap::with_capacity(requested.len());
            for (index, &name) in requested.iter().enumerate() {
                check()?;
                if indices.insert(name, index).is_some() && arguments.is_grouped() {
                    return Err(invalid_task_arguments(
                        "grouped taskArgs cannot assign more than one group to the same task",
                    ));
                }
                if !skipped.contains(name)
                    && !arguments.for_task(index)?.is_empty()
                    && self
                        .task(name)
                        .is_some_and(|task| !task.accepts_task_arguments())
                {
                    return Err(invalid_task_arguments(
                        "task arguments currently require a task with one selected action",
                    ));
                }
            }
            Some(indices)
        } else {
            None
        };
        let mut receipt = start.map(|start| (start, Vec::with_capacity(ordered.len())));
        let mut failed_dependencies = std::collections::HashSet::new();
        let mut first_command_failure = None;
        let mut halted = false;
        let mut output = BuildOutput::new(verbosity, ordered.len());
        for task in ordered {
            check()?;
            let (outcome, duration) = if skipped.contains(task) {
                // Skipping is a user override, not a failure to propagate.
                (BuildTaskRunOutcome::UserSkipped, Duration::ZERO)
            } else if self.task(task).is_some_and(|node| {
                node.dependencies()
                    .any(|name| failed_dependencies.contains(name))
            }) {
                failed_dependencies.insert(task);
                (BuildTaskRunOutcome::DependencyFailed, Duration::ZERO)
            } else if halted {
                (BuildTaskRunOutcome::NotRunAfterFailure, Duration::ZERO)
            } else {
                // Bind against the explicit request, never its sorted closure.
                // A prerequisite receives args only if also named explicitly.
                let group = match (&requested_indices, task_arguments) {
                    (Some(indices), Some(arguments)) => indices
                        .get(task)
                        .map(|&index| arguments.for_task(index))
                        .transpose()?,
                    _ => None,
                };
                // Incremental builds: a task with declared Inputs or Outputs
                // and no task arguments is skipped when it is up to date.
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
                        let outcome = BuildTaskRunOutcome::UpToDate;
                        output.not_run(task, &outcome)?;
                        if let Some((_, tasks)) = &mut receipt {
                            tasks.push(BuildTaskRunReceipt {
                                name: task.to_owned(),
                                duration: Duration::ZERO,
                                outcome,
                            });
                        }
                        continue;
                    }
                }
                output.starting(task)?;
                let (result, duration) = invoke(task, group).await?;
                if let Some((root, declared)) = &incremental {
                    if result.is_ok() {
                        super::incremental::record(root, task, declared).await;
                    } else {
                        super::incremental::forget(root, task, declared).await;
                    }
                }
                output.finished(task, result.as_ref().err())?;
                if matches!(reporting, SerialBuildReporting::ReturnFirstFailure) {
                    if let Err(error) = result {
                        output.summary(build_start.elapsed())?;
                        return Err(error);
                    }
                    continue;
                }
                check()?;
                match result {
                    Ok(()) => (BuildTaskRunOutcome::Completed, duration),
                    Err(error) => {
                        failed_dependencies.insert(task);
                        if matches!(
                            reporting,
                            SerialBuildReporting::ContinueThenReturnFirstFailure
                        ) {
                            // Retain the original language error, without
                            // building a result row or re-running the task.
                            first_command_failure.get_or_insert(error);
                            continue;
                        }
                        halted = matches!(
                            reporting,
                            SerialBuildReporting::Observe {
                                continue_on_failure: false
                            }
                        );
                        (BuildTaskRunOutcome::Failed(error), duration)
                    }
                }
            };
            output.not_run(task, &outcome)?;
            if let Some((_, tasks)) = &mut receipt {
                tasks.push(BuildTaskRunReceipt {
                    name: task.to_owned(),
                    duration,
                    outcome,
                });
            }
        }
        check()?;
        output.summary(build_start.elapsed())?;
        if let Some(error) = first_command_failure {
            return Err(error);
        }
        Ok(receipt.map(|(start, tasks)| {
            BuildPlanRunReceipt::observed(self.source_owner().clone(), start.elapsed(), tasks)
        }))
    }
}

pub(super) fn invalid_task_arguments(detail: &'static str) -> RunError {
    RunError::Runtime(
        runmat_runtime::build_runtime_error(detail)
            .with_identifier("RunMat:buildplan:InvalidRunInput")
            .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
            .build(),
    )
}

/// Original runner observations. Argument, authority and cancellation
/// failures do not produce a receipt. Task failures retain the actual error.
#[doc(hidden)]
#[derive(Debug)]
pub struct BuildPlanRunReceipt {
    source: SelectedProgramSourceOwner,
    duration: Duration,
    tasks: Vec<BuildTaskRunReceipt>,
}

impl BuildPlanRunReceipt {
    pub(crate) fn observed(
        source: SelectedProgramSourceOwner,
        duration: Duration,
        tasks: Vec<BuildTaskRunReceipt>,
    ) -> Self {
        Self {
            source,
            duration,
            tasks,
        }
    }

    pub fn duration(&self) -> Duration {
        self.duration
    }

    pub fn tasks(&self) -> &[BuildTaskRunReceipt] {
        &self.tasks
    }

    /// A projection of the real receipt, not a constructor of successful work.
    #[doc(hidden)]
    pub fn project_in(&self, runtime: &RuntimeContext) -> BuiltinResult<RootedValue> {
        runtime.prepare_selected_build_result(
            &self.source,
            self.duration,
            self.tasks.iter().map(|task| BuildTaskResultView {
                name: &task.name,
                duration: task.duration,
                state: match &task.outcome {
                    BuildTaskRunOutcome::Completed => BuildTaskResultState::Completed,
                    BuildTaskRunOutcome::Failed(_) => BuildTaskResultState::Failed,
                    BuildTaskRunOutcome::UserSkipped => BuildTaskResultState::UserRequested,
                    BuildTaskRunOutcome::UpToDate => BuildTaskResultState::UpToDate,
                    BuildTaskRunOutcome::DependencyFailed => BuildTaskResultState::DependencyFailed,
                    BuildTaskRunOutcome::NotRunAfterFailure => {
                        BuildTaskResultState::NotRunAfterFailure
                    }
                },
            }),
        )
    }
}

#[doc(hidden)]
#[derive(Debug)]
pub struct BuildTaskRunReceipt {
    pub name: String,
    pub duration: Duration,
    pub outcome: BuildTaskRunOutcome,
}

#[doc(hidden)]
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub enum BuildTaskRunOutcome {
    Completed,
    Failed(RunError),
    UserSkipped,
    /// The task declares Inputs or Outputs and nothing changed since its
    /// last successful run.
    UpToDate,
    /// The observed failed task is a prerequisite of this task in the
    /// selected graph, following only dependencies that were to be run.
    DependencyFailed,
    /// The serial runner stopped at an earlier failure. This alone does not
    /// claim that the task was a dependent of the failed task.
    NotRunAfterFailure,
}
