//! Selected local Parquet compute. No RuntimeContext or filesystem provider
//! is installed here. The private parent channel owns every input range.
use super::collective::WorkerControlChannel;
use crate::parquet_range::{
    ParquetPartitionTerminal, ParquetRangeRequest, ParquetRangeTask, ParquetResultPart,
    SelectedParquetLaunch, MAX_REPLY_FRAME, MAX_REQUEST_FRAME,
};
use crate::protocol::{WorkerDriverMessage, WorkerProcessMessage};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_filesystem::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES;
use runmat_runtime::execution::native_parquet::{
    encode_parquet_arrow_batch, ParquetArrowStep, ParquetFooter,
};
use std::ops::Range;

pub(super) async fn run(
    launch: SelectedParquetLaunch,
    channel: &WorkerControlChannel,
) -> NativeExecutionResult<Vec<u8>> {
    launch.validate().map_err(protocol)?;
    let SelectedParquetLaunch {
        task,
        partition,
        max_batch_bytes,
        memory_limit_bytes,
    } = launch;
    if !runmat_process_host::child::current_process_memory_limit()?
        .is_some_and(|actual| actual > 0 && actual <= memory_limit_bytes)
    {
        return Err(protocol(
            "Parquet worker does not have its original physical memory limit",
        ));
    }
    let mut input = WorkerRanges {
        task: &task,
        channel,
        sequence: 0,
    };
    let footer =
        ParquetFooter::new(task.whole_file_bytes().map_err(protocol)?).map_err(protocol)?;
    let trailer = input.read(footer.trailer_range()).await?;
    let metadata = input
        .read(footer.metadata_range(&trailer).map_err(protocol)?)
        .await?;
    let mut reader = partition
        .open(
            footer
                .decode(trailer.into(), metadata.into())
                .map_err(protocol)?,
        )
        .map_err(protocol)?;
    loop {
        match reader.advance().map_err(protocol)? {
            ParquetArrowStep::Ranges(ranges) => {
                for range in ranges {
                    let bytes = input.read(range.clone()).await?;
                    reader.push_range(range, bytes.into()).map_err(protocol)?;
                }
            }
            ParquetArrowStep::RowGroup => {}
            ParquetArrowStep::Batch { ordinal, batch } => {
                let limit = usize::try_from(max_batch_bytes).map_err(protocol)?;
                let bytes = encode_parquet_arrow_batch(&batch, limit).map_err(protocol)?;
                let size = u64::try_from(bytes.len()).map_err(protocol)?;
                let mut offset = 0;
                for bytes in bytes.chunks(MAX_WORKSPACE_HOST_PART_BYTES) {
                    let part =
                        ParquetResultPart::encode(task.clone(), ordinal, size, offset, bytes)
                            .map_err(protocol)?;
                    let payload = runmat_canonical_codec::encode_json_bounded(
                        &WorkerProcessMessage::ParquetResultPart { part },
                        MAX_REPLY_FRAME,
                    )?;
                    channel.write_payload(payload).await?;
                    offset += bytes.len() as u64;
                }
            }
            ParquetArrowStep::Finished { batch_count } => {
                let terminal = ParquetPartitionTerminal {
                    task,
                    batches: batch_count,
                };
                return Ok(runmat_canonical_codec::encode_json_bounded(
                    &WorkerProcessMessage::ParquetPartitionComplete { terminal },
                    MAX_REQUEST_FRAME,
                )?);
            }
        }
    }
}

struct WorkerRanges<'a> {
    task: &'a ParquetRangeTask,
    channel: &'a WorkerControlChannel,
    sequence: u64,
}

impl WorkerRanges<'_> {
    async fn read(&mut self, range: Range<u64>) -> NativeExecutionResult<Vec<u8>> {
        if range.end > self.task.whole_file_bytes().map_err(protocol)? {
            return Err(protocol(
                "Parquet decoder requested outside the selected file",
            ));
        }
        let extent = range
            .end
            .checked_sub(range.start)
            .filter(|extent| *extent != 0)
            .and_then(|extent| usize::try_from(extent).ok())
            .ok_or_else(|| protocol("invalid Parquet decoder requested extent"))?;
        let mut offset = range.start;
        let mut output = Vec::new();
        output.try_reserve_exact(extent).map_err(protocol)?;
        while offset < range.end {
            let count = (range.end - offset).min(MAX_WORKSPACE_HOST_PART_BYTES as u64) as u32;
            self.sequence = self
                .sequence
                .checked_add(1)
                .ok_or_else(|| protocol("Parquet range sequence overflow"))?;
            let request = ParquetRangeRequest::new(self.task, self.sequence, offset, count)
                .map_err(protocol)?;
            let payload = runmat_canonical_codec::encode_json_bounded(
                &WorkerProcessMessage::ParquetRange {
                    request: request.clone(),
                },
                MAX_REQUEST_FRAME,
            )?;
            let payload = self.channel.exchange(payload).await?;
            if payload.len() as u64 > MAX_REPLY_FRAME {
                return Err(protocol(
                    "Parquet range reply exceeds its control frame budget",
                ));
            }
            let WorkerDriverMessage::ParquetRange { reply } =
                serde_json::from_slice(&payload).map_err(protocol)?
            else {
                return Err(protocol(
                    "Parquet worker received an unrelated driver response",
                ));
            };
            output.extend(reply.into_bytes(&request).map_err(protocol)?);
            offset += u64::from(count);
        }
        Ok(output)
    }
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
