//! Observations from one completed serial run of an admitted BuildFile.

use crate::RunError;
use runmat_runtime::{
    context::{
        BuildTaskResultState, BuildTaskResultView, RuntimeBuildTaskArgumentGroup,
        RuntimeBuildTaskArguments, RuntimeContext,
    },
    execution::RootedValue,
    source_context::SelectedProgramSourceOwner,
    BuiltinResult,
};
use std::{ops::AsyncFnMut, time::Duration};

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
    pub(crate) async fn drive_serial<'args>(
        &self,
        requested: &[&str],
        skip: &[String],
        task_arguments: Option<&'args RuntimeBuildTaskArguments>,
        reporting: SerialBuildReporting,
        check: impl Fn() -> Result<(), RunError>,
        mut invoke: impl AsyncFnMut(
            &str,
            Option<RuntimeBuildTaskArgumentGroup<'args>>,
        ) -> Result<(Result<(), RunError>, Duration), RunError>,
    ) -> Result<Option<BuildPlanRunReceipt>, RunError> {
        let start = reporting.observes().then(runmat_time::Instant::now);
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
                        .is_some_and(|task| task.actions().len() != 1)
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
                let (result, duration) = invoke(task, group).await?;
                if matches!(reporting, SerialBuildReporting::ReturnFirstFailure) {
                    result?;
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
            if let Some((_, tasks)) = &mut receipt {
                tasks.push(BuildTaskRunReceipt {
                    name: task.to_owned(),
                    duration,
                    outcome,
                });
            }
        }
        check()?;
        if let Some(error) = first_command_failure {
            return Err(error);
        }
        Ok(receipt.map(|(start, tasks)| {
            BuildPlanRunReceipt::observed(self.source_owner().clone(), start.elapsed(), tasks)
        }))
    }
}

fn invalid_task_arguments(detail: &'static str) -> RunError {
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
    /// The observed failed task is a prerequisite of this task in the
    /// selected graph, following only dependencies that were to be run.
    DependencyFailed,
    /// The serial runner stopped at an earlier failure. This alone does not
    /// claim that the task was a dependent of the failed task.
    NotRunAfterFailure,
}
