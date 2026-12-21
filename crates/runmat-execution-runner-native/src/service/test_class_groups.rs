//! Whole class activations and independent cases on the selected process pool.
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use futures::stream::{FuturesUnordered, StreamExt};
use runmat_execution::CancellationToken;
use runmat_execution::{
    CancellationReason, PoolBackend, PoolHandle, PoolState, RetryPolicy, TaskId,
};
use runmat_execution_runner::AttemptSuccess;
use runmat_runtime::context::{host_allocation::HostControlAllocationOwner, RuntimeContext};
use runmat_runtime::execution::{ExecutionServiceError, RuntimeExecutionServices};
use runmat_test::result::{
    ObservedTestAssignment, ParallelTestAssignment, SettledParallelAssignment, TestEvidenceOptions,
};
use runmat_test_runner::worker::RunSubmission;
use runmat_test_runner_execution::{
    decode_class_group_execution, decode_execution, decode_observed_execution,
    FinalizedPluginBuffer, ObservedTestWorkload, ParallelPluginBufferSelection,
    PendingPluginBuffer, PluginTestWorkload, TestAttemptWorkload, TestClassGroupWorkload,
};

use super::NativeExecutionService;
use crate::driver::{
    LocalDriver, LocalPoolSubmission, LocalProgramSubmission, LocalWorkerSubmission,
    TaskCompletion, TransferFailure,
};

struct OwnedWave<'a> {
    driver: &'a Arc<LocalDriver>,
    tasks: Vec<(TaskId, Arc<TaskCompletion>)>,
    abandon_reason: CancellationReason,
}

pub(super) struct PluginWave {
    pub(super) receivers: runmat_execution::value::PortableSelectedCode,
    pub(super) first_group: u32,
    pub(super) num_groups: u32,
}

pub(super) enum WaveResult {
    Ordinary(ObservedTestAssignment),
    WithPlugin(ObservedTestAssignment, FinalizedPluginBuffer),
}

impl OwnedWave<'_> {
    fn cancel_pending(&self, reason: CancellationReason) {
        for (id, completion) in &self.tasks {
            if completion.verified_terminal().is_none() {
                let _ = self.driver.cancel_task(*id, reason);
            }
        }
    }
}

impl Drop for OwnedWave<'_> {
    fn drop(&mut self) {
        self.cancel_pending(self.abandon_reason);
        for (id, completion) in &self.tasks {
            self.driver.release_internal_task(*id, completion);
        }
    }
}

/// One wave of test class groups: the frozen run, one assignment per worker, the evidence the
/// receipts record and, for an authored plugin, its receivers.
pub(super) struct Wave {
    pub(super) submission: RunSubmission,
    pub(super) assignments: Vec<ParallelTestAssignment>,
    pub(super) evidence: Option<TestEvidenceOptions>,
    pub(super) plugin: Option<PluginWave>,
}

pub(super) async fn execute(
    service: &NativeExecutionService,
    pool: PoolHandle,
    wave: Wave,
    runtime: &RuntimeContext,
    cancellation: CancellationToken,
) -> Result<Vec<WaveResult>, ExecutionServiceError> {
    let Wave {
        submission,
        assignments,
        evidence,
        plugin,
    } = wave;
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled);
    }
    if runtime.execution().scope_id() != service.scope_id {
        return Err(ExecutionServiceError::ForeignScope);
    }
    let pool_epoch = service.driver.pool_work_epoch();
    let current = service.inspect_pool(&pool)?;
    // Per-wave staging holds one exact frozen snapshot per worker request.
    // The caller may present additional waves after settling this one.
    if current.backend != PoolBackend::LocalProcesses
        || current.state != PoolState::Ready
        || assignments.len() > current.workers as usize
    {
        return Err(ExecutionServiceError::Failed(
            "test wave exceeds its selected local process pool".into(),
        ));
    }
    if assignments.iter().collect::<BTreeSet<_>>().len() != assignments.len() {
        return Err(ExecutionServiceError::Failed(
            "a test assignment cannot be submitted twice in the same wave".into(),
        ));
    }
    let controls = HostControlAllocationOwner::capture(runtime).map_err(|error| {
        runmat_runtime::context::host_allocation::host_allocation_runtime_error(
            Some(runtime),
            "RunMat:parallel:CpuControl",
            "native test wave control admission",
            error,
        )
    })?;
    runmat_test::plan::validate_plan(&submission.plan)
        .map_err(|error| ExecutionServiceError::Failed(error.to_string()))?;
    if assignments.is_empty() {
        return Ok(Vec::new());
    }
    let plugin_selection = plugin
        .as_ref()
        .map(|wave| {
            use runmat_execution::value::{GraphNode, GraphSelectedObjectKind};
            let options = evidence.ok_or(ExecutionServiceError::InvalidOutputContract)?;
            let constructors = wave
                .receivers
                .graph
                .roots
                .iter()
                .map(
                    |root| match wave.receivers.graph.nodes.get(root.0 as usize) {
                        Some(GraphNode::SelectedObject(object))
                            if object.kind == GraphSelectedObjectKind::Handle =>
                        {
                            Ok(object.constructor.origin)
                        }
                        _ => Err(ExecutionServiceError::InvalidOutputContract),
                    },
                )
                .collect::<Result<Vec<_>, _>>()?;
            // The staged witness admits one authored receiver. A stack of
            // around overrides must nest through the same lifecycle before any
            // client can request multiple registrations.
            if constructors.len() != 1 {
                return Err(ExecutionServiceError::InvalidOutputContract);
            }
            Ok((wave, options, constructors))
        })
        .transpose()?;
    let ids = {
        let mut state = service.state.lock().expect("native service poisoned");
        if !state.pool_open || state.pool_generation != pool.generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        let start = state.next_task;
        state.next_task = start.checked_add(assignments.len() as u64).ok_or_else(|| {
            ExecutionServiceError::Infrastructure("native task identity exhausted".into())
        })?;
        (start..state.next_task)
            .map(|sequence| {
                TaskId::derive(&[
                    service.scope_id.bytes(),
                    b"selected-test-wave",
                    &sequence.to_be_bytes(),
                ])
            })
            .collect::<Vec<_>>()
    };
    let mut pending = Vec::with_capacity(assignments.len());
    let mut requests = Vec::with_capacity(assignments.len());
    for (index, (assignment, task_id)) in assignments.iter().zip(&ids).enumerate() {
        if cancellation.is_cancelled() {
            return Err(ExecutionServiceError::Cancelled);
        }
        assignment
            .validate(&submission.plan)
            .map_err(|message| ExecutionServiceError::Failed(message.into()))?;
        let mut pending_receipt = None;
        let request = if let Some((wave, options, constructors)) = &plugin_selection {
            let group = wave
                .first_group
                .checked_add(
                    u32::try_from(index)
                        .map_err(|_| ExecutionServiceError::InvalidOutputContract)?,
                )
                .ok_or(ExecutionServiceError::InvalidOutputContract)?;
            let selected = ParallelPluginBufferSelection::new(
                &submission,
                assignment.clone(),
                pool.clone(),
                *task_id,
                group,
                wave.num_groups,
                constructors.clone(),
            )
            .map_err(ExecutionServiceError::Failed)?;
            pending_receipt = Some(selected.clone().await_retirement());
            PluginTestWorkload::new(
                submission.clone(),
                selected,
                *options,
                wave.receivers.clone(),
            )
            .and_then(|workload| workload.program_request())
        } else if let Some(options) = evidence {
            ObservedTestWorkload::new(
                submission.clone(),
                assignment.clone(),
                options,
                pool.clone(),
            )
            .program_request()
        } else {
            match assignment {
                ParallelTestAssignment::Class(group) => {
                    TestClassGroupWorkload::new(submission.clone(), group.clone(), 1, pool.clone())
                        .and_then(|workload| workload.program_request())
                }
                ParallelTestAssignment::Case(id) => {
                    TestAttemptWorkload::new(submission.clone(), id.clone(), 1).and_then(
                        |workload| workload.program_request(runmat_types::InteropManifest::empty()),
                    )
                }
            }
        }
        .map_err(ExecutionServiceError::Failed)?;
        pending.push(pending_receipt);
        requests.push(request);
    }
    let tasks = requests
        .into_iter()
        .zip(ids.iter().copied())
        .map(|(request, task_id)| {
            let outputs = request.recipe.outputs.clone();
            LocalWorkerSubmission::Direct(Box::new(LocalProgramSubmission {
                task_id,
                callable: request.callable,
                invocation_context: request.context,
                recipe: request.recipe,
                artifact: request.artifact,
                inputs: request.arguments,
                outputs,
                retry: RetryPolicy::Never,
                environment: request.environment,
                console: None,
            }))
        })
        .collect();
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled);
    }
    let admission = LocalPoolSubmission {
        background: false,
        threads: None,
        epoch: pool_epoch,
        attachments: service.pool_attachments_for(Some(&pool))?,
    };
    let completions = service
        .driver
        .submit_local_workers_with_control(tasks, controls, admission)
        .map_err(|error| match error {
            crate::NativeExecutionError::Cancelled => ExecutionServiceError::Cancelled,
            other => ExecutionServiceError::Infrastructure(other.to_string()),
        })?;
    let mut owned = OwnedWave {
        driver: &service.driver,
        tasks: ids.into_iter().zip(completions).collect(),
        abandon_reason: CancellationReason::ParentScope,
    };
    let mut waits = owned
        .tasks
        .iter()
        .enumerate()
        .map(|(index, (_, completion))| {
            let completion = Arc::clone(completion);
            async move {
                Arc::clone(&completion).wait_terminal().await;
                (index, completion)
            }
        })
        .collect::<FuturesUnordered<_>>();
    let mut results = (0..assignments.len()).map(|_| None).collect::<Vec<_>>();
    let mut failure = None;
    let mut retirement_failure = None;
    while !waits.is_empty() {
        let next = if failure.is_some() {
            waits.next().await
        } else {
            tokio::select! {
                biased;
                ready = waits.next() => ready,
                _ = cancellation.cancelled() => None,
                // Live interrupt flags do not themselves wake token listeners.
                _ = tokio::time::sleep(Duration::from_millis(10)) => None,
            }
        };
        let Some((index, completion)) = next else {
            if let Some(reason) = cancellation.stop_reason() {
                owned.abandon_reason = reason;
                owned.cancel_pending(owned.abandon_reason);
                failure = Some(ExecutionServiceError::Cancelled);
            }
            continue;
        };
        if completion.verified_terminal() != Some(true) {
            retirement_failure.get_or_insert_with(|| {
                ExecutionServiceError::WorkerLost(
                    "the process owner could not confirm test worker retirement".into(),
                )
            });
        }
        let result = if let Some(waiting) = pending[index].take() {
            read_plugin_result(&completion, waiting, &submission, evidence)
                .map(|(observed, buffer)| WaveResult::WithPlugin(observed, buffer))
        } else {
            read_result(&completion, &submission, &assignments[index], evidence)
                .map(WaveResult::Ordinary)
        };
        match result {
            Ok(result) => results[index] = Some(result),
            Err(error) if failure.is_none() => {
                owned.abandon_reason = CancellationReason::DependencyFailed;
                owned.cancel_pending(owned.abandon_reason);
                failure = Some(error);
            }
            Err(_) => {}
        }
    }
    if let Some(error) = retirement_failure.or(failure) {
        return Err(error);
    }
    results
        .into_iter()
        .map(|result| result.ok_or(ExecutionServiceError::InvalidOutputContract))
        .collect()
}

fn read_plugin_result(
    completion: &TaskCompletion,
    waiting: PendingPluginBuffer,
    submission: &RunSubmission,
    options: Option<TestEvidenceOptions>,
) -> Result<(ObservedTestAssignment, FinalizedPluginBuffer), ExecutionServiceError> {
    let options = options.ok_or(ExecutionServiceError::InvalidOutputContract)?;
    let completion = completion
        .try_native_completion()
        .ok_or(ExecutionServiceError::InvalidOutputContract)?;
    completion
        .delivery_result()
        .map_err(|error| ExecutionServiceError::Infrastructure(error.to_string()))?;
    let evidence = completion
        .execution_evidence()
        .ok_or(ExecutionServiceError::InvalidOutputContract)?;
    waiting
        .finalize(evidence, submission, options)
        .map_err(ExecutionServiceError::Infrastructure)
}

fn read_result(
    completion: &TaskCompletion,
    submission: &RunSubmission,
    assignment: &ParallelTestAssignment,
    evidence: Option<TestEvidenceOptions>,
) -> Result<ObservedTestAssignment, ExecutionServiceError> {
    let outcome = completion
        .try_value()
        .ok_or(ExecutionServiceError::InvalidOutputContract)?;
    let outputs = match outcome {
        Ok(AttemptSuccess::Values {
            outputs,
            result_objects,
            ..
        }) if outputs.len() == 1 && result_objects.is_empty() => outputs,
        Ok(_) => return Err(ExecutionServiceError::InvalidOutputContract),
        Err(TransferFailure::Cancelled) => return Err(ExecutionServiceError::Cancelled),
        Err(TransferFailure::Execution(message)) => {
            return Err(ExecutionServiceError::Failed(message))
        }
        Err(TransferFailure::Infrastructure(message)) => {
            return Err(ExecutionServiceError::Infrastructure(message))
        }
        Err(
            TransferFailure::WorkerLost(message) | TransferFailure::RetirementUnverified(message),
        ) => {
            return Err(ExecutionServiceError::WorkerLost(message));
        }
        Err(TransferFailure::Runtime(failure)) => {
            return Err(ExecutionServiceError::RuntimeFailure(failure))
        }
    };
    if let Some(options) = evidence {
        let receipt = decode_observed_execution(&outputs[0])
            .map_err(ExecutionServiceError::Infrastructure)?;
        receipt
            .validate(&submission.snapshot, &submission.plan, assignment, options)
            .map_err(ExecutionServiceError::Infrastructure)?;
        return Ok(receipt);
    }
    let settlement = match assignment {
        ParallelTestAssignment::Class(_) => {
            decode_class_group_execution(&outputs[0]).map(SettledParallelAssignment::Class)
        }
        ParallelTestAssignment::Case(_) => {
            decode_execution(&outputs[0]).map(|case| SettledParallelAssignment::Case {
                result: case.result,
                events: case.events,
                coverage: case.coverage,
            })
        }
    }
    .map_err(ExecutionServiceError::Infrastructure)?;
    settlement
        .check_selection(&submission.plan, assignment)
        .map_err(|error| ExecutionServiceError::Infrastructure(error.into()))?;
    Ok(ObservedTestAssignment {
        settlement,
        durations: Vec::new(),
        exceptions: Vec::new(),
    })
}
