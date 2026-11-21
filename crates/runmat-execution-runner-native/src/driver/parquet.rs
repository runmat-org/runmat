//! Native selected task registration. The scheduler only sees an opaque
//! physical plan digest. It cannot create a file capability or replay a task.
use super::{LocalDriver, TaskCompletion, TaskSubmission, TransferFailure};
use crate::parquet_range::ParquetRangeDriver;
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{Digest, PoolBackend, ProgramExecutionAssignment, TaskExecutableIdentity};
use runmat_execution_runner::AttemptRequest;
use runmat_runtime::execution::native_parquet::{
    ParquetPartitionPlan, ParquetPartitionResults, RecordBatch,
};
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

pub(crate) struct ParquetOriginWork {
    pub(crate) port: ParquetRangeDriver,
    pub(crate) partition: ParquetPartitionPlan,
    pub(crate) results: ParquetPartitionResults,
}

#[derive(serde::Serialize)]
pub(crate) struct LocalParquetPlan {
    pub(crate) partition: ParquetPartitionPlan,
    pub(crate) file_ordinal: u64,
    pub(crate) file_bytes: u64,
}

pub(crate) struct ParquetAssignment {
    pub(crate) assignment: ProgramExecutionAssignment,
    pub(crate) scoped_work: oneshot::Sender<ParquetOriginWork>,
}

pub(super) struct ParquetTaskCompletion {
    origin: Mutex<Option<oneshot::Sender<ParquetAssignment>>>,
    batches: Mutex<Option<Vec<RecordBatch>>>,
}

impl ParquetTaskCompletion {
    pub(super) async fn claim(
        &self,
        request: &AttemptRequest,
        should_stop: impl Fn() -> bool,
    ) -> Result<ParquetOriginWork, TransferFailure> {
        let origin = self
            .origin
            .lock()
            .expect("Parquet assignment poisoned")
            .take()
            .ok_or_else(|| {
                TransferFailure::Infrastructure("Parquet placement was already claimed".into())
            })?;
        let assignment = ProgramExecutionAssignment {
            scope_id: request.scope_id,
            pool_id: request.task.pool_id,
            task_id: request.task_id,
            attempt_id: request.id,
            worker_id: request.worker_id,
            backend: PoolBackend::LocalProcesses,
            resources: request.resource_assignment.clone(),
        };
        let (scoped_work, mut ready) = oneshot::channel();
        if should_stop() {
            return Err(TransferFailure::Cancelled);
        }
        origin
            .send(ParquetAssignment {
                assignment: assignment.clone(),
                scoped_work,
            })
            .map_err(|_| TransferFailure::Cancelled)?;
        let work = loop {
            if should_stop() {
                return Err(TransferFailure::Cancelled);
            }
            tokio::select! {
                work = &mut ready => break work.map_err(|_| TransferFailure::Cancelled)?,
                _ = tokio::time::sleep(std::time::Duration::from_millis(10)) => {}
            }
        };
        let selected = LocalParquetPlan {
            partition: work.partition.clone(),
            file_ordinal: work.port.task().file_ordinal(),
            file_bytes: work
                .port
                .task()
                .whole_file_bytes()
                .map_err(|error| TransferFailure::Infrastructure(error.to_string()))?,
        };
        if work.port.task().assignment() != &assignment
            || request.task.executable
                != TaskExecutableIdentity::SelectedLocalParquet(
                    physical_plan_digest(&selected)
                        .map_err(|error| TransferFailure::Infrastructure(error.to_string()))?,
                )
        {
            return Err(TransferFailure::Infrastructure(
                "live Parquet authority does not match its original scheduler placement".into(),
            ));
        }
        Ok(work)
    }

    pub(super) fn retain(&self, batches: Vec<RecordBatch>) {
        *self.batches.lock().expect("Parquet result poisoned") = Some(batches);
    }
}

pub(crate) struct SelectedParquetTask {
    pub(crate) assignment: oneshot::Receiver<ParquetAssignment>,
    pub(crate) completion: Arc<TaskCompletion>,
}

impl SelectedParquetTask {
    /// Return batches only after the scheduler publishes the exact settled
    /// successful result. The process owner must already have reaped its tree.
    pub(crate) fn take_verified_batches(
        &self,
    ) -> Option<Result<Vec<RecordBatch>, TransferFailure>> {
        let terminal = self.completion.try_value()?;
        let selected = self.completion.parquet.as_ref()?;
        let batches = selected
            .batches
            .lock()
            .expect("Parquet result poisoned")
            .take();
        Some(terminal.and_then(|_| {
            batches.ok_or_else(|| {
                TransferFailure::Infrastructure(
                    "settled Parquet task had no verified local buffers".into(),
                )
            })
        }))
    }
}

impl LocalDriver {
    pub(crate) fn submit_selected_parquet(
        self: &Arc<Self>,
        tasks: Vec<(TaskSubmission, LocalParquetPlan)>,
    ) -> NativeExecutionResult<Vec<SelectedParquetTask>> {
        if self.remote_graph_inventory.is_some() {
            return Err(protocol(
                "remote allocation cannot submit selected local Parquet",
            ));
        }
        let mut handles = Vec::new();
        let mut registrations = Vec::new();
        for (task, partition) in tasks {
            if task.request.executable
                != TaskExecutableIdentity::SelectedLocalParquet(physical_plan_digest(&partition)?)
                || task.request.pool_id != self.pool_id
                || task.request.scope_id != self.scope_id
            {
                return Err(protocol(
                    "Parquet registration does not match its selected pool and partition",
                ));
            }
            let (origin, assignment) = oneshot::channel();
            let mut completion = TaskCompletion::new();
            completion.parquet = Some(ParquetTaskCompletion {
                origin: Mutex::new(Some(origin)),
                batches: Mutex::new(None),
            });
            let completion = Arc::new(completion);
            handles.push(SelectedParquetTask {
                assignment,
                completion: Arc::clone(&completion),
            });
            registrations.push((task, completion));
        }
        self.publish_submissions(registrations)?;
        Ok(handles)
    }
}

pub(crate) fn physical_plan_digest(partition: &LocalParquetPlan) -> NativeExecutionResult<Digest> {
    let bytes = runmat_canonical_codec::encode_json_bounded(
        partition,
        crate::parquet_range::MAX_REPLY_FRAME,
    )?;
    Ok(Digest::sha256(&bytes))
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
