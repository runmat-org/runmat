//! Run one bounded wave on the already-selected native process pool.
//! Drive pinned input requests back on the originating Runtime future.
use super::NativeExecutionService;
use crate::driver::{
    parquet::{physical_plan_digest, LocalParquetPlan, ParquetOriginWork, SelectedParquetTask},
    LocalDriver, TransferFailure,
};
use crate::parquet_range::{origin_error, ParquetOriginStep, PendingBatchDelivery};
use runmat_execution::{
    resource::Capability,
    task::{Callable, RetryPolicy, TaskRequest, TASK_REQUEST_SCHEMA_VERSION},
    CancellationReason, OutputContract, PoolBackend, PoolHandle, PoolSnapshot, ProgramCallable,
    TaskExecutableIdentity, TaskId,
};
use runmat_execution_runner::TaskSubmission;
use runmat_runtime::{
    context::{host_allocation::HostControlAllocationOwner, RuntimeContext},
    execution::{
        native_parquet::{ParquetPartitionResults, ParquetWorkInput},
        ExecutionServiceError, RootedValue, RuntimeExecutionServices,
    },
};
use std::{collections::BTreeSet, future::poll_fn, sync::Arc};

pub(super) fn pool(
    service: &NativeExecutionService,
) -> Result<PoolSnapshot, ExecutionServiceError> {
    if !service.selected_parquet_worker || !cfg!(any(target_os = "linux", windows)) {
        return Err(unavailable(
            "the selected platform has no verified Parquet decoder memory limit",
        ));
    }
    service
        .current_pool()?
        .filter(|pool| pool.backend == PoolBackend::LocalProcesses && pool.workers > 0)
        .ok_or_else(|| {
            unavailable("readall requires a selected local process pool for parallel decoding")
        })
}

pub(super) fn check_handle(
    service: &NativeExecutionService,
    pool: &PoolHandle,
) -> Result<(), ExecutionServiceError> {
    service.validate_scope(pool.scope_id)?;
    let state = service.state.lock().expect("native service poisoned");
    if !state.pool_open
        || pool.id != service.driver.pool_id()
        || pool.generation != state.pool_generation
    {
        return Err(ExecutionServiceError::UnknownHandle);
    }
    Ok(())
}

pub(super) async fn run<'a>(
    service: &NativeExecutionService,
    pool: PoolSnapshot,
    inputs: Vec<ParquetWorkInput<'a>>,
    runtime: &'a RuntimeContext,
) -> Result<Vec<Vec<RootedValue>>, ExecutionServiceError> {
    if inputs.is_empty() || inputs.len() > pool.workers as usize {
        return Err(unavailable(
            "Parquet wave exceeds the selected process pool",
        ));
    }
    let pool_epoch = service.driver.pool_work_epoch();
    if HostControlAllocationOwner::capture(runtime)
        .map_err(unavailable)?
        .is_some()
    {
        return Err(unavailable(
            "Parquet typed host output has no finite workspace admission",
        ));
    }
    let cancellation = runtime.cancellation();
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled);
    }
    for input in &inputs {
        input.projection.check_authority()?;
    }
    let mut resources = service.local_job_resources.clone();
    resources.accelerators.clear();
    resources.required_capabilities = BTreeSet::from([Capability::ProcessIsolation]);
    resources.max_artifact_bytes = 0;
    resources.max_egress_bytes = 0;
    resources.max_relay_bytes = 0;
    let output_budget = usize::try_from(resources.memory_bytes).map_err(unavailable)?;
    let host = runmat_execution::host::ExecutionHostRequirement {
        schema_version: runmat_execution::host::EXECUTION_HOST_SCHEMA_VERSION,
        environment: runmat_core::program_environment(runmat_core::CompatMode::Matlab),
        native_target: None,
        capabilities: runmat_types::CapabilitySet::default(),
        interop: runmat_types::InteropManifest::empty(),
        additional_units: Vec::new(),
        execution_stack: runmat_types::ExecutionStackRequirement::Process,
        permitted_trust_tiers: BTreeSet::from([
            runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
        ]),
    };
    let callable = Callable::for_program(
        "selected-local-parquet",
        &ProgramCallable::builtin("readall").map_err(unavailable)?,
    );
    let (ids, registrations) = {
        let mut state = service.state.lock().expect("native service poisoned");
        if !state.pool_open || state.pool_generation != pool.handle.generation {
            return Err(ExecutionServiceError::UnknownHandle);
        }
        let mut tasks = Vec::with_capacity(inputs.len());
        let mut ids = Vec::with_capacity(inputs.len());
        for input in &inputs {
            let sequence = state.next_task;
            state.next_task = sequence
                .checked_add(1)
                .ok_or_else(|| unavailable("native task sequence overflow"))?;
            let id = TaskId::derive(&[
                service.scope_id.bytes(),
                b"parquet",
                &sequence.to_be_bytes(),
            ]);
            let plan = LocalParquetPlan {
                partition: input.partition.clone(),
                file_ordinal: input.file_ordinal,
                file_bytes: input.file.metadata().map_err(unavailable)?.1,
            };
            let task = TaskRequest {
                controls: runmat_execution::ProgramInvocationControls::full(),
                schema_version: TASK_REQUEST_SCHEMA_VERSION,
                id,
                scope_id: service.scope_id,
                pool_id: pool.handle.id,
                executable: TaskExecutableIdentity::SelectedLocalParquet(
                    physical_plan_digest(&plan).map_err(unavailable)?,
                ),
                callable: callable.clone(),
                host: host.clone(),
                invocation_context: runmat_execution::ProgramInvocationContext::Direct,
                inputs: Vec::new(),
                environment: Default::default(),
                console: None,
                outputs: OutputContract {
                    requested_outputs: 0,
                    owned_work: None,
                },
                resources: resources.clone(),
                retry: RetryPolicy::Never,
                deadline_unix_millis: cancellation.deadline_unix_ms(),
            };
            ids.push(id);
            tasks.push((
                TaskSubmission {
                    request: task,
                    dependencies: BTreeSet::new(),
                    priority: 0,
                },
                plan,
            ));
        }
        (ids, tasks)
    };
    let tasks = service
        .driver
        .submit_selected_parquet(registrations, pool_epoch)
        .map_err(|error| match error {
            crate::NativeExecutionError::Cancelled => ExecutionServiceError::Cancelled,
            other => unavailable(other),
        })?;
    let mut cleanup = Wave {
        driver: &service.driver,
        tasks: ids,
        armed: true,
    };
    let completions = tasks
        .iter()
        .map(|task| Arc::clone(&task.completion))
        .collect::<Vec<_>>();
    let check_pool = || service.check_selected_parquet_pool(&pool.handle);
    // try_join_all drives every live origin concurrently and returns typed
    // partitions in the original submitted (inventory/physical) order.
    let result =
        futures::future::try_join_all(tasks.into_iter().zip(inputs).map(|(task, input)| {
            drive_partition(task, input, output_budget, runtime, &check_pool)
        }))
        .await;
    if result.is_err() {
        cleanup.cancel();
        futures::future::join_all(
            completions
                .into_iter()
                .map(|completion| completion.wait_terminal()),
        )
        .await;
    }
    cleanup.armed = false;
    for task in &cleanup.tasks {
        service.driver.release_completed_callback(*task);
    }
    if result.is_ok() {
        check_pool()?;
    }
    result
}

async fn drive_partition(
    mut task: SelectedParquetTask,
    input: ParquetWorkInput<'_>,
    output_budget: usize,
    runtime: &RuntimeContext,
    check_pool: &impl Fn() -> Result<(), ExecutionServiceError>,
) -> Result<Vec<RootedValue>, ExecutionServiceError> {
    let cancellation = runtime.cancellation();
    let check = || {
        if cancellation.is_cancelled() {
            return Err(ExecutionServiceError::Cancelled);
        }
        check_pool()?;
        input.projection.check_authority()?;
        Ok(())
    };
    let terminal = Arc::clone(&task.completion).wait_terminal();
    let mut terminal = std::pin::pin!(terminal);
    let assigned = tokio::select! {
        biased;
        _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
        _ = &mut terminal => {
            check()?;
            settled(&task)?;
            return Err(unavailable("Parquet process settled without its selected source"));
        }
        assignment = &mut task.assignment => assignment.map_err(unavailable)?,
    };
    check()?;
    let file_bytes = input.file.metadata().map_err(origin_error)?.1;
    let (port, mut origin) = crate::parquet_range::selected_parquet_range_attempt(
        runtime,
        &input.file,
        assigned.assignment,
        input.file_ordinal,
        0..file_bytes,
    )
    .map_err(|cause| {
        if cancellation.is_cancelled() {
            ExecutionServiceError::Cancelled
        } else {
            origin_error(cause)
        }
    })?;
    let results = ParquetPartitionResults::new(input.schema, input.partition.rows, output_budget);
    assigned
        .scoped_work
        .send(ParquetOriginWork {
            port,
            partition: input.partition,
            results,
        })
        .map_err(|_| unavailable("the exact Parquet attempt retired before source binding"))?;
    // These are provisional selected-session values, not scheduler output.
    // Keep them on this local future, in physical order, until the exact
    // process exits successfully and the scheduler confirms retirement.
    let mut projected = Vec::new();
    loop {
        let step = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
            _ = &mut terminal => {
                check()?;
                settled(&task)?;
                return Ok(projected);
            }
            event = origin.serve_next(&check) => event?,
        };
        match step {
            ParquetOriginStep::RangeServed => {}
            ParquetOriginStep::Closed => {
                check()?;
                tokio::select! {
                    biased;
                    _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
                    _ = &mut terminal => {},
                }
                check()?;
                settled(&task)?;
                return Ok(projected);
            }
            ParquetOriginStep::Batch(PendingBatchDelivery {
                batch,
                mut consumed,
            }) => {
                if cancellation.is_cancelled() {
                    return Err(ExecutionServiceError::Cancelled);
                }
                if consumed.is_closed() {
                    return Err(unavailable("Parquet attempt retired before batch decoding"));
                }
                check()?;
                input.file.metadata().map_err(origin_error)?;
                let batch = batch.decode().map_err(unavailable)?;
                let table = {
                    let mut project = input.projection.project(&batch);
                    tokio::select! {
                        biased;
                        _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
                        _ = consumed.closed() => return Err(unavailable("Parquet attempt retired while a batch was being projected")),
                        result = poll_fn(|cx| {
                            check()?;
                            let result = project.as_mut().poll(cx);
                            check()?;
                            result.map(|output| output.map_err(ExecutionServiceError::from))
                        }) => result?,
                    }
                };
                // The transport decoder and Arrow backing both retire before
                // acknowledgement. Projection copied into owned RunMat columns.
                drop(batch);
                check()?;
                input.file.metadata().map_err(origin_error)?;
                projected.try_reserve(1).map_err(unavailable)?;
                projected.push(table);
                consumed.send(()).map_err(|_| {
                    unavailable("Parquet projected batch lost its original attempt")
                })?;
            }
        }
    }
}

fn settled(task: &SelectedParquetTask) -> Result<(), ExecutionServiceError> {
    task.completion
        .try_value()
        .ok_or_else(|| unavailable("Parquet process settled without its exact result"))?
        .map(|_| ())
        .map_err(|error| match error {
            TransferFailure::Cancelled => ExecutionServiceError::Cancelled,
            other => unavailable(other),
        })
}

struct Wave<'a> {
    driver: &'a Arc<LocalDriver>,
    tasks: Vec<TaskId>,
    armed: bool,
}
impl Wave<'_> {
    fn cancel(&self) {
        for id in &self.tasks {
            let _ = self
                .driver
                .cancel_task(*id, CancellationReason::ParentScope);
        }
    }
}
impl Drop for Wave<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.cancel();
        }
    }
}

fn unavailable(error: impl std::fmt::Display) -> ExecutionServiceError {
    ExecutionServiceError::Infrastructure(error.to_string())
}
