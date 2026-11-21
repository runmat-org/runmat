//! The parent half of the selected Parquet worker's private process pipe.
//! A staged partition is not a result until its owned child has retired.
use super::{ParquetRangeDriver, ParquetResultAssembler, MAX_REPLY_FRAME, MAX_REQUEST_FRAME};
use crate::protocol::{WorkerDriverMessage, WorkerProcessMessage};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_process_host::ipc::{read_payload, write_payload, FrameLimits};
use runmat_runtime::execution::native_parquet::RecordBatch;
use std::{future::Future, time::Duration};
use tokio::io::{AsyncRead, AsyncWrite};

pub struct StagedParquetPartition {
    pub(crate) batches: Vec<RecordBatch>,
}

impl StagedParquetPartition {
    /// Number of complete physical batches held behind the retirement fence.
    pub fn batch_count(&self) -> usize {
        self.batches.len()
    }
}

/// Drive only the dedicated local Parquet process protocol. The launch
/// owner closes the control pipe and verifies full process-tree retirement
/// before moving the staged buffers into selected table assembly.
pub async fn receive_selected_parquet_partition(
    control_in: &mut (impl AsyncRead + Unpin),
    control_out: &mut (impl AsyncWrite + Unpin),
    port: &ParquetRangeDriver,
    mut assembler: ParquetResultAssembler,
    work_should_stop: impl Fn() -> bool,
) -> NativeExecutionResult<StagedParquetPartition> {
    if !assembler.owns(port.task()) {
        return Err(protocol(
            "selected Parquet input and output belong to different attempts",
        ));
    }
    let frame = FrameLimits {
        max_message_bytes: MAX_REPLY_FRAME as u32,
    };
    let mut batches = Vec::new();
    loop {
        let payload = until_stopped(port, &work_should_stop, async {
            Ok(read_payload(control_in, frame).await?)
        })
        .await?;
        let message: WorkerProcessMessage = serde_json::from_slice(&payload).map_err(protocol)?;
        match message {
            WorkerProcessMessage::ParquetRange { request }
                if payload.len() as u64 <= MAX_REQUEST_FRAME =>
            {
                let reply = until_stopped(port, &work_should_stop, async {
                    port.exchange(port.task().assignment(), request)
                        .await
                        .map_err(protocol)
                })
                .await?;
                let payload = runmat_canonical_codec::encode_json_bounded(
                    &WorkerDriverMessage::ParquetRange { reply },
                    MAX_REPLY_FRAME,
                )?;
                until_stopped(port, &work_should_stop, async {
                    Ok(write_payload(control_out, &payload, frame).await?)
                })
                .await?;
            }
            WorkerProcessMessage::ParquetResultPart { part } => {
                if let Some(batch) = assembler.accept(part).map_err(protocol)? {
                    batches.try_reserve(1).map_err(protocol)?;
                    batches.push(batch);
                }
            }
            WorkerProcessMessage::ParquetPartitionComplete { terminal }
                if payload.len() as u64 <= MAX_REQUEST_FRAME =>
            {
                assembler.finish(terminal).map_err(protocol)?;
                if work_should_stop() || port.is_cancelled() {
                    return Err(protocol(
                        "selected Parquet process stopped before terminal delivery",
                    ));
                }
                return Ok(StagedParquetPartition { batches });
            }
            WorkerProcessMessage::InfrastructureFailure { message } => {
                return Err(protocol(message))
            }
            _ => return Err(protocol("unexpected control in a selected Parquet attempt")),
        }
    }
}

async fn until_stopped<T>(
    port: &ParquetRangeDriver,
    work_should_stop: &impl Fn() -> bool,
    operation: impl Future<Output = NativeExecutionResult<T>>,
) -> NativeExecutionResult<T> {
    let mut operation = std::pin::pin!(operation);
    loop {
        if work_should_stop() || port.is_cancelled() {
            return Err(protocol("selected Parquet process was stopped"));
        }
        tokio::select! {
            biased;
            _ = port.cancellation.cancelled() => return Err(protocol("selected Parquet process was cancelled")),
            result = &mut operation => {
                if work_should_stop() || port.is_cancelled() {
                    return Err(protocol("selected Parquet process stopped during an IPC operation"));
                }
                return result;
            }
            _ = tokio::time::sleep(Duration::from_millis(10)) => {}
        }
    }
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
