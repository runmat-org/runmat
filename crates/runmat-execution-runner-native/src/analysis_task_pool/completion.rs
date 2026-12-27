//! Original scheduler evidence and delivery outcome are separate authorities.
use super::*;
use runmat_execution::state::TaskState;

pub(crate) struct AnalysisTaskCompletion {
    pub response: ProgramExecutionResponse,
    pub attempt: Option<AttemptSuccess>,
    pub evidence: TaskExecutionEvidence,
    pub failure: Option<crate::task_outcome::NativeTaskFailure>,
    pub original_graph_wall_millis: Option<u64>,
    /// This task's failure made the pool cancel the rest of its wave.
    pub ended_the_wave: bool,
}

impl AnalysisTaskCompletion {
    pub(crate) fn from_native(
        completion: crate::NativeProgramCompletion,
    ) -> NativeExecutionResult<Self> {
        let (result, evidence, checkpoint) = completion.into_parts();
        let checkpoint_failure =
            crate::task_outcome::NativeTaskFailure::from_checkpoint(&checkpoint);
        let evidence = evidence.ok_or_else(|| {
            checkpoint_failure.as_ref().map_or_else(
                || protocol("local completion lacks original scheduler evidence"),
                |failure| failure.error(),
            )
        })?;
        let mut completed = Self::new(evidence, result)?;
        if let Some(failure) = checkpoint_failure {
            completed.response = ProgramExecutionResponse::Failure {
                message: checkpoint
                    .delivery_error()
                    .expect("failed checkpoint has a diagnostic"),
            };
            completed.attempt = None;
            completed.failure = Some(failure);
        }
        Ok(completed)
    }
    pub(crate) fn new(
        evidence: TaskExecutionEvidence,
        result: Result<AttemptSuccess, String>,
    ) -> NativeExecutionResult<Self> {
        evidence.validate().map_err(protocol)?;
        if !matches!(
            evidence.task.state,
            TaskState::Succeeded
                | TaskState::Failed
                | TaskState::Cancelled
                | TaskState::Indeterminate
        ) || evidence.attempts.iter().any(|attempt| {
            attempt.terminal.is_none()
                && !(result.is_err()
                    && evidence.task.state == TaskState::Indeterminate
                    && attempt
                        .unverified_retirement
                        .as_ref()
                        .is_some_and(|evidence| evidence.retired_at_driver_millis.is_none()))
        }) {
            return Err(protocol(
                "analysis completion still has active scheduler work",
            ));
        }
        let failure = crate::task_outcome::NativeTaskFailure::from_scheduler(&evidence, &result);
        let (response, attempt) = match result {
            Ok(success) => {
                let commit = evidence
                    .task
                    .committed
                    .as_ref()
                    .ok_or_else(|| protocol("delivered success lacks a scheduler commit"))?;
                if success != commit.result {
                    return Err(protocol(
                        "delivered success differs from the original scheduler commit",
                    ));
                }
                (success_response(success.clone()), Some(success))
            }
            Err(message) => (ProgramExecutionResponse::Failure { message }, None),
        };
        Ok(Self {
            response,
            attempt,
            evidence,
            failure,
            original_graph_wall_millis: None,
            ended_the_wave: false,
        })
    }
}

/// Callers report the first failure they read, which may belong to a task that was cancelled or
/// failed later. Every failed task of a wave therefore carries the failure that ended the wave.
pub(crate) fn name_the_first_failure(wave: &mut [AnalysisTaskCompletion]) {
    let Some(cause) = wave
        .iter()
        .find(|completion| completion.ended_the_wave)
        .and_then(|completion| completion.failure.clone())
    else {
        return;
    };
    for completion in wave {
        if completion.failure.is_some() && !completion.ended_the_wave {
            completion.response = ProgramExecutionResponse::Failure {
                message: cause.error().to_string(),
            };
            completion.failure = Some(cause.clone());
        }
    }
}

/// Some tasks have not ended in the time that a cancelled wave has. The failure that ended the
/// wave stays the reason; without one the reason is `overdue`.
pub(crate) fn unfinished_wave(
    wave: &[Option<AnalysisTaskCompletion>],
    overdue: &str,
) -> NativeExecutionError {
    wave.iter()
        .flatten()
        .find(|completion| completion.ended_the_wave)
        .and_then(|completion| completion.failure.as_ref())
        .map_or_else(|| protocol(overdue), |failure| failure.error())
}

/// Surface the original delivery failure before asking for successful accounting.
pub(crate) fn delivered_attempt<'a>(
    response: &ProgramExecutionResponse,
    attempt: Option<&'a AttemptSuccess>,
    failure: Option<&crate::task_outcome::NativeTaskFailure>,
) -> NativeExecutionResult<&'a AttemptSuccess> {
    if let Some(failure) = failure {
        return Err(failure.error());
    }
    if let ProgramExecutionResponse::Failure { message } = response {
        return Err(protocol(message));
    }
    attempt.ok_or_else(|| protocol("analysis task lacks scheduler attempt evidence"))
}
