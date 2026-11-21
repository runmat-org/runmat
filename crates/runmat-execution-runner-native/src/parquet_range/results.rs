use super::{
    decode_exact_part, denied, invalid, ParquetRangeTask, MAX_WORKSPACE_HOST_PART_BYTES, STANDARD,
};
use base64::Engine;
use runmat_runtime::execution::native_parquet::{
    ParquetPartitionPlan, ParquetPartitionResults, PreparedParquetBatch,
};
use serde::{Deserialize, Serialize};
use std::io;

/// Private, process-local launch. No language program, environment variable,
/// snapshot credential, version name, or ambient filesystem input crosses it.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectedParquetLaunch {
    pub(crate) task: ParquetRangeTask,
    pub(crate) partition: ParquetPartitionPlan,
    pub(crate) max_batch_bytes: u64,
    pub(crate) memory_limit_bytes: u64,
}

impl SelectedParquetLaunch {
    pub(crate) fn validate(&self) -> io::Result<()> {
        if !cfg!(any(target_os = "linux", windows)) {
            return Err(denied(
                "the local Parquet decoder has no verified process memory limit",
            ));
        }
        self.task.validate()?;
        self.task.whole_file_bytes()?;
        if self.partition.batch_rows == 0
            || self.max_batch_bytes > self.memory_limit_bytes
            || usize::try_from(self.max_batch_bytes).map_or(true, |limit| limit == 0)
        {
            return Err(invalid("invalid selected Parquet result geometry"));
        }
        Ok(())
    }
}

/// One bounded portion of the exact Arrow IPC batch. Large batches still
/// use one checked transport part at a time over the existing private pipe.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetResultPart {
    pub(crate) task: ParquetRangeTask,
    pub(crate) batch: u64,
    pub(crate) size: u64,
    pub(crate) offset: u64,
    bytes: String,
}

impl ParquetResultPart {
    pub(crate) fn encode(
        task: ParquetRangeTask,
        batch: u64,
        size: u64,
        offset: u64,
        bytes: &[u8],
    ) -> io::Result<Self> {
        let length = u64::try_from(bytes.len()).map_err(io::Error::other)?;
        if bytes.is_empty()
            || bytes.len() > MAX_WORKSPACE_HOST_PART_BYTES
            || offset.checked_add(length).is_none_or(|end| end > size)
        {
            return Err(invalid("invalid Parquet result part"));
        }
        Ok(Self {
            task,
            batch,
            size,
            offset,
            bytes: STANDARD.encode(bytes),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetPartitionTerminal {
    pub(crate) task: ParquetRangeTask,
    pub(crate) batches: u64,
}

struct PendingBatch {
    declared_size: usize,
    bytes: Vec<u8>,
}

/// Assemble only the next batch for the exact original partition. The
/// caller sends each returned frame to the selected origin for decoding
/// before accepting another; terminal success still requires retirement.
/// Schedule consumers in admitted inventory order, not completion order.
pub struct ParquetResultAssembler {
    task: ParquetRangeTask,
    results: ParquetPartitionResults,
    pending: Option<PendingBatch>,
}

impl ParquetResultAssembler {
    /// The caller supplies the schema and row geometry it admitted from the
    /// file footer, rather than trusting either fact from a child result.
    pub fn new(task: ParquetRangeTask, results: ParquetPartitionResults) -> io::Result<Self> {
        task.validate()?;
        if results.max_batch_bytes() == 0 {
            return Err(invalid("Parquet result requires an admitted batch budget"));
        }
        Ok(Self {
            task,
            results,
            pending: None,
        })
    }

    pub fn accept(&mut self, part: ParquetResultPart) -> io::Result<Option<PreparedParquetBatch>> {
        let ordinal = self
            .results
            .next_batch_ordinal()
            .ok_or_else(|| denied("Parquet batch still awaits selected acknowledgement"))?;
        if part.task != self.task || part.batch != ordinal {
            return Err(denied(
                "Parquet result part belongs to a different attempt or batch",
            ));
        }
        let size = usize::try_from(part.size)
            .ok()
            .filter(|size| *size != 0 && *size <= self.results.max_batch_bytes())
            .ok_or_else(|| invalid("Parquet batch would exceed its selected wire budget"))?;
        let offset = usize::try_from(part.offset).map_err(io::Error::other)?;
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.declared_size != size || pending.bytes.len() != offset)
            || (self.pending.is_none() && offset != 0)
        {
            return Err(denied(
                "Parquet batch part does not follow its original extent",
            ));
        }
        let tail = size
            .checked_sub(offset)
            .filter(|tail| *tail != 0)
            .ok_or_else(|| invalid("Parquet result part is outside the batch"))?;
        let part = decode_exact_part(part.bytes, tail.min(MAX_WORKSPACE_HOST_PART_BYTES))?;
        if self.pending.is_none() {
            let bytes = runmat_value::exact_capacity_vec(size).map_err(io::Error::other)?;
            self.pending = Some(PendingBatch {
                declared_size: size,
                bytes,
            });
        }
        let pending = self.pending.as_mut().expect("admitted Parquet batch");
        pending.bytes.extend(part);
        if pending.bytes.len() != pending.declared_size {
            return Ok(None);
        }
        let completed = self
            .pending
            .take()
            .expect("observed completed Parquet batch");
        self.results.prepare(ordinal, completed.bytes).map(Some)
    }

    pub(super) fn owns(&self, task: &ParquetRangeTask) -> bool {
        &self.task == task
    }

    pub(super) fn confirm(&mut self) -> io::Result<()> {
        self.results.confirm()
    }

    /// A worker terminal frame alone does not prove process retirement.
    pub fn finish(self, terminal: ParquetPartitionTerminal) -> io::Result<()> {
        if terminal.task != self.task || self.pending.is_some() {
            return Err(denied("Parquet partition terminal is stale or incomplete"));
        }
        self.results.finish(terminal.batches)
    }
}
