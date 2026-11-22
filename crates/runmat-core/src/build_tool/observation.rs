//! Observations from one completed serial run of an admitted BuildFile.

use crate::RunError;
use runmat_runtime::{
    context::{BuildTaskResultState, BuildTaskResultView, RuntimeContext},
    execution::RootedValue,
    source_context::SelectedProgramSourceOwner,
    BuiltinResult,
};
use std::{ops::AsyncFnMut, time::Duration};

impl super::SelectedBuildPlan {
    /// Walk and observe the same graph for both foreground execution owners.
    /// The owner supplies exact task invocation and distinguishes admission
    /// failure from a task action that ran and failed.
    pub(crate) async fn drive_serial(
        &self,
        requested: &[&str],
        skip: &[String],
        observe: bool,
        check: impl Fn() -> Result<(), RunError>,
        mut invoke: impl AsyncFnMut(&str) -> Result<(Result<(), RunError>, Duration), RunError>,
    ) -> Result<Option<BuildPlanRunReceipt>, RunError> {
        let start = observe.then(runmat_time::Instant::now);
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
        let mut receipt = start.map(|start| (start, Vec::with_capacity(ordered.len())));
        let mut ordered = ordered.into_iter();
        while let Some(task) = ordered.next() {
            check()?;
            if skipped.contains(task) {
                if let Some((_, tasks)) = &mut receipt {
                    tasks.push(BuildTaskRunReceipt {
                        name: task.to_owned(),
                        duration: Duration::ZERO,
                        outcome: BuildTaskRunOutcome::UserSkipped,
                    });
                }
                continue;
            }
            let (result, duration) = invoke(task).await?;
            let Some((_, tasks)) = &mut receipt else {
                result?;
                continue;
            };
            check()?;
            let failed = result.is_err();
            tasks.push(BuildTaskRunReceipt {
                name: task.to_owned(),
                duration,
                outcome: result.map_or_else(BuildTaskRunOutcome::Failed, |()| {
                    BuildTaskRunOutcome::Completed
                }),
            });
            if failed {
                // Only an actual dependency on a failed task is a
                // DependencyFailed skip. Preserve the other pending state.
                let mut failed_dependencies = std::collections::HashSet::from([task]);
                for pending in ordered {
                    check()?;
                    let outcome = if skipped.contains(pending) {
                        BuildTaskRunOutcome::UserSkipped
                    } else if self.task(pending).is_some_and(|node| {
                        node.dependencies()
                            .any(|name| failed_dependencies.contains(name))
                    }) {
                        failed_dependencies.insert(pending);
                        BuildTaskRunOutcome::DependencyFailed
                    } else {
                        BuildTaskRunOutcome::NotRunAfterFailure
                    };
                    tasks.push(BuildTaskRunReceipt {
                        name: pending.to_owned(),
                        duration: Duration::ZERO,
                        outcome,
                    });
                }
                break;
            }
        }
        check()?;
        Ok(receipt.map(|(start, tasks)| {
            BuildPlanRunReceipt::observed(self.source_owner().clone(), start.elapsed(), tasks)
        }))
    }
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
