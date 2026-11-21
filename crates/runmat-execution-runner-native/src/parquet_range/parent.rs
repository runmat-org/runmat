//! The parent half of the selected Parquet worker's private process pipe.
//! A staged partition is not a result until its owned child has retired.
use super::{ParquetRangeDriver, ParquetResultAssembler, MAX_REPLY_FRAME, MAX_REQUEST_FRAME};
use crate::protocol::{WorkerDriverMessage, WorkerProcessMessage};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_process_host::ipc::{read_payload, write_payload, FrameLimits};
use std::{future::Future, time::Duration};
use tokio::io::{AsyncRead, AsyncWrite};

/// Drive only the dedicated local Parquet process protocol. The launch
/// owner closes the control pipe and verifies full process-tree retirement
/// before the original caller can use its provisional typed tables.
pub async fn receive_selected_parquet_partition(
    control_in: &mut (impl AsyncRead + Unpin),
    control_out: &mut (impl AsyncWrite + Unpin),
    port: &ParquetRangeDriver,
    mut assembler: ParquetResultAssembler,
    work_should_stop: impl Fn() -> bool,
) -> NativeExecutionResult<()> {
    if !assembler.owns(port.task()) {
        return Err(protocol(
            "selected Parquet input and output belong to different attempts",
        ));
    }
    let frame = FrameLimits {
        max_message_bytes: MAX_REPLY_FRAME as u32,
    };
    loop {
        let payload = until_stopped(port, &work_should_stop, async {
            Ok(read_payload(control_in, frame).await?)
        })
        .await?;
        let frame_len = payload.len() as u64;
        let message: WorkerProcessMessage = serde_json::from_slice(&payload).map_err(protocol)?;
        drop(payload);
        match message {
            WorkerProcessMessage::ParquetRange { request }
                if frame_len <= MAX_REQUEST_FRAME =>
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
                    until_stopped(port, &work_should_stop, async {
                        port.deliver_batch(batch).await.map_err(protocol)
                    })
                    .await?;
                    assembler.confirm().map_err(protocol)?;
                }
            }
            WorkerProcessMessage::ParquetPartitionComplete { terminal }
                if frame_len <= MAX_REQUEST_FRAME =>
            {
                assembler.finish(terminal).map_err(protocol)?;
                if work_should_stop() || port.is_cancelled() {
                    return Err(protocol(
                        "selected Parquet process stopped before terminal delivery",
                    ));
                }
                return Ok(());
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
