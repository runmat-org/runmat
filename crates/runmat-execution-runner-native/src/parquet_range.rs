//! Local Parquet range control. The process driver carries only placement
//! identity and bounded bytes. The original caller polls the actual file
//! capability under its selected Runtime/workspace/filesystem authority.
use std::{
    future::{poll_fn, Future},
    io,
    ops::Range,
    rc::Rc,
};

use base64::{engine::general_purpose::STANDARD, Engine};
use runmat_execution::{cancellation::CancellationToken, PoolBackend, ProgramExecutionAssignment};
use runmat_filesystem::{
    workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES, PinnedRangeRevoker, SelectedPinnedFile,
    SelectedPinnedRangeGrant,
};
use runmat_runtime::context::{
    host_allocation::HostControlAllocationOwner, RuntimeContext, RuntimeWorkspaceService,
};
use runmat_runtime::execution::native_parquet::PreparedParquetBatch;
use runmat_runtime::execution::ExecutionServiceError;
use runmat_types::EffectKind;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, Mutex};

mod results;
mod parent;
pub use parent::receive_selected_parquet_partition;
pub use results::{
    ParquetPartitionTerminal, ParquetResultAssembler, ParquetResultPart, SelectedParquetLaunch,
};

const CONTROL_VERSION: u16 = 1;
pub(crate) const MAX_REQUEST_FRAME: u64 = 4096;
// The wire carries at most one base64-encoded part and its fixed-size
// CPU-only assignment. The expression includes base64 padding.
pub(crate) const MAX_REPLY_FRAME: u64 =
    (MAX_WORKSPACE_HOST_PART_BYTES as u64).div_ceil(3) * 4 + MAX_REQUEST_FRAME;

/// Identity of one file partition assigned to a local CPU process. This
/// carries no path, version identifier, project, credential or read handle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetRangeTask {
    version: u16,
    assignment: ProgramExecutionAssignment,
    file_ordinal: u64,
    extent_start: u64,
    extent_end: u64,
}

impl ParquetRangeTask {
    pub(crate) fn validate(&self) -> io::Result<()> {
        if self.version != CONTROL_VERSION
            || self.assignment.backend != PoolBackend::LocalProcesses
            || !self.assignment.resources.accelerator_leases.is_empty()
            || self.extent_start >= self.extent_end
        {
            return Err(denied("invalid local Parquet task scope"));
        }
        self.assignment.validate().map_err(io::Error::other)
    }

    /// The scheduler's exact original placement, for the private launch.
    pub fn assignment(&self) -> &ProgramExecutionAssignment {
        &self.assignment
    }

    pub(crate) fn file_ordinal(&self) -> u64 {
        self.file_ordinal
    }

    pub(crate) fn whole_file_bytes(&self) -> io::Result<u64> {
        if self.extent_start != 0 {
            return Err(denied(
                "Parquet decoder requires the selected full file extent",
            ));
        }
        Ok(self.extent_end)
    }
}

/// The only supported worker request. Includes the exact attempt and file
/// partition so a queued request cannot redirect to a replacement grant.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetRangeRequest {
    task: ParquetRangeTask,
    sequence: u64,
    offset: u64,
    length: u32,
}

impl ParquetRangeRequest {
    /// Construct the next request from the admitted launch identity.
    pub fn new(
        task: &ParquetRangeTask,
        sequence: u64,
        offset: u64,
        length: u32,
    ) -> io::Result<Self> {
        let request = Self {
            task: task.clone(),
            sequence,
            offset,
            length,
        };
        task.validate()?;
        request.validate_for(task, sequence)?;
        Ok(request)
    }

    fn validate_for(&self, task: &ParquetRangeTask, expected: u64) -> io::Result<()> {
        if self.task != *task || self.sequence == 0 || self.sequence != expected {
            return Err(denied(
                "unexpected Parquet task, attempt or request sequence",
            ));
        }
        if self.length == 0
            || self.length as usize > MAX_WORKSPACE_HOST_PART_BYTES
            || self.offset < task.extent_start
            || self
                .offset
                .checked_add(u64::from(self.length))
                .is_none_or(|end| end > task.extent_end)
        {
            return Err(invalid("Parquet range exceeds its admitted extent"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParquetRangeReply {
    request: ParquetRangeRequest,
    bytes: String,
}

impl ParquetRangeReply {
    /// Validate the exact pending request and reply length before allocating
    /// the decoded part. Wrong or replayed replies never yield data.
    pub fn into_bytes(self, pending: &ParquetRangeRequest) -> io::Result<Vec<u8>> {
        if self.request != *pending {
            return Err(denied("Parquet reply does not match its pending request"));
        }
        decode_exact_part(self.bytes, pending.length as usize)
    }
}

fn decode_exact_part(encoded: String, expected: usize) -> io::Result<Vec<u8>> {
    if expected == 0 || expected > MAX_WORKSPACE_HOST_PART_BYTES {
        return Err(invalid("invalid Parquet control part length"));
    }
    let padding = (3 - expected % 3) % 3;
    if encoded.len() != expected.div_ceil(3) * 4
        || encoded
            .as_bytes()
            .iter()
            .rev()
            .take_while(|byte| **byte == b'=')
            .count()
            != padding
    {
        return Err(invalid("wrong Parquet control part length"));
    }
    let bytes = STANDARD.decode(encoded).map_err(io::Error::other)?;
    if bytes.len() != expected {
        return Err(invalid("wrong decoded Parquet control part length"));
    }
    Ok(bytes)
}

struct PendingRange {
    request: ParquetRangeRequest,
    reply: oneshot::Sender<Vec<u8>>,
}

pub(crate) struct PendingBatchDelivery {
    pub(crate) batch: PreparedParquetBatch,
    pub(crate) consumed: oneshot::Sender<()>,
}

enum PendingOperation {
    Range(PendingRange),
    Batch(PendingBatchDelivery),
}

pub(crate) enum ParquetOriginStep {
    Closed,
    RangeServed,
    Batch(PendingBatchDelivery),
}

/// A driver can send one outstanding operation to the original selected poll.
/// It cannot construct or poll an immutable-file capability itself.
pub struct ParquetRangeDriver {
    task: ParquetRangeTask,
    requests: mpsc::Sender<PendingOperation>,
    sequence: Mutex<u64>,
    cancellation: CancellationToken,
}

/// Local-only selected origin. Keep it beside the runtime's captured
/// execution and workspace checks, never on a spawned driver thread.
pub struct SelectedParquetRangeOrigin<'runtime, 'file, 'input> {
    runtime: &'runtime RuntimeContext,
    workspace: Option<Rc<dyn RuntimeWorkspaceService>>,
    grant: SelectedPinnedRangeGrant<'file, 'input>,
    _revoker: PinnedRangeRevoker,
    requests: mpsc::Receiver<PendingOperation>,
    cancellation: CancellationToken,
}

/// Issue the narrow channel only from an already-assigned local CPU process
/// and a selected immutable file. The returned origin must be supervised by
/// the exact invocation; ordinary program workers are not given this port.
pub fn selected_parquet_range_attempt<'runtime, 'file, 'input>(
    runtime: &'runtime RuntimeContext,
    file: &'file SelectedPinnedFile<'input>,
    assignment: ProgramExecutionAssignment,
    file_ordinal: u64,
    extent: Range<u64>,
) -> io::Result<(
    ParquetRangeDriver,
    SelectedParquetRangeOrigin<'runtime, 'file, 'input>,
)> {
    let task = ParquetRangeTask {
        version: CONTROL_VERSION,
        assignment,
        file_ordinal,
        extent_start: extent.start,
        extent_end: extent.end,
    };
    task.validate()?;
    let cancellation = runtime.cancellation();
    if cancellation.is_cancelled() {
        return Err(cancelled());
    }
    let workspace = runtime.service_ports().workspace().cloned();
    check_host(runtime, workspace.as_ref())?;
    let (grant, revoker) = file.range_grant(extent)?;
    let (requests, receiver) = mpsc::channel(1);
    Ok((
        ParquetRangeDriver {
            task,
            requests,
            sequence: Mutex::new(0),
            cancellation: cancellation.clone(),
        },
        SelectedParquetRangeOrigin {
            runtime,
            workspace,
            grant,
            _revoker: revoker,
            requests: receiver,
            cancellation,
        },
    ))
}

impl ParquetRangeDriver {
    pub fn task(&self) -> &ParquetRangeTask {
        &self.task
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }

    pub(crate) async fn exchange(
        &self,
        assignment: &ProgramExecutionAssignment,
        request: ParquetRangeRequest,
    ) -> io::Result<ParquetRangeReply> {
        if self.is_cancelled() {
            return Err(cancelled());
        }
        if assignment != self.task.assignment() {
            return Err(denied("Parquet request does not belong to this process"));
        }
        // Never queue requests while the current grant is unresolved. The
        // owned control pipe itself also exchanges exactly one part at a time.
        let mut sequence = self
            .sequence
            .try_lock()
            .map_err(|_| denied("Parquet already has an outstanding range request"))?;
        let next = sequence
            .checked_add(1)
            .ok_or_else(|| denied("Parquet range sequence is exhausted"))?;
        request.validate_for(&self.task, next)?;
        let (reply, result) = oneshot::channel();
        self.requests
            .try_send(PendingOperation::Range(PendingRange {
                request: request.clone(),
                reply,
            }))
            .map_err(|_| denied("Parquet selected range origin is unavailable"))?;
        *sequence = next;
        let bytes = tokio::select! {
            biased;
            _ = self.cancellation.cancelled() => return Err(cancelled()),
            result = result => result.map_err(|_| denied("Parquet selected range origin retired"))?,
        };
        if self.is_cancelled() {
            return Err(cancelled());
        }
        if bytes.len() != request.length as usize {
            return Err(invalid("selected Parquet range returned the wrong length"));
        }
        Ok(ParquetRangeReply {
            request,
            bytes: STANDARD.encode(bytes),
        })
    }

    /// Backpressure on the same attempt channel as the immutable input reads.
    /// The driver will not read a second output frame while the original
    /// caller still holds this transport/Arrow batch.
    pub(crate) async fn deliver_batch(&self, batch: PreparedParquetBatch) -> io::Result<()> {
        if self.is_cancelled() {
            return Err(cancelled());
        }
        let _round_trip = self
            .sequence
            .try_lock()
            .map_err(|_| denied("Parquet already has an outstanding operation"))?;
        let (consumed, result) = oneshot::channel();
        self.requests
            .try_send(PendingOperation::Batch(PendingBatchDelivery {
                batch,
                consumed,
            }))
            .map_err(|_| denied("Parquet selected origin is unavailable"))?;
        tokio::select! {
            biased;
            _ = self.cancellation.cancelled() => return Err(cancelled()),
            result = result => result.map_err(|_| denied("Parquet output was not consumed by its selected origin"))?,
        }
        if self.is_cancelled() {
            return Err(cancelled());
        }
        Ok(())
    }
}

impl SelectedParquetRangeOrigin<'_, '_, '_> {
    /// Serve one request on the original caller's poll scope. The caller's
    /// live Runtime/workspace check is evaluated before and after every
    /// provider poll, as well as immediately before returning bytes to IPC.
    /// A dropped process reply abandons an in-flight provider future.
    pub(crate) async fn serve_next(
        &mut self,
        check: impl Fn() -> Result<(), ExecutionServiceError>,
    ) -> Result<ParquetOriginStep, ExecutionServiceError> {
        let cancellation = &self.cancellation;
        let runtime = self.runtime;
        let workspace = self.workspace.as_ref();
        let check = || {
            if cancellation.is_cancelled() {
                return Err(ExecutionServiceError::Cancelled);
            }
            if !cancellation.same_generation(&runtime.cancellation()) {
                return Err(origin_error(denied(
                    "original Parquet Runtime cancellation owner changed",
                )));
            }
            check_host(runtime, workspace).map_err(origin_error)?;
            check()
        };
        check()?;
        let pending = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
            pending = self.requests.recv() => pending,
        };
        let PendingRange { request, mut reply } = match pending {
            Some(PendingOperation::Range(range)) => range,
            Some(PendingOperation::Batch(delivery)) => {
                check()?;
                return Ok(ParquetOriginStep::Batch(delivery));
            }
            None => return Ok(ParquetOriginStep::Closed),
        };
        let mut read = std::pin::pin!(self
            .grant
            .read_range(request.offset, request.length as usize));
        let result = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(ExecutionServiceError::Cancelled),
            _ = reply.closed() => return Ok(ParquetOriginStep::Closed),
            result = poll_fn(|context| {
                check()?;
                let result = read.as_mut().poll(context);
                check()?;
                result.map(|read| read.map_err(origin_error))
            }) => result,
        }?;
        check()?;
        // A failed read stays on the originating invocation with its typed
        // cause. Dropping the reply retires the worker channel; the service
        // cancels the rest of the wave and awaits process retirement.
        Ok(if reply.send(result).is_ok() {
            ParquetOriginStep::RangeServed
        } else {
            ParquetOriginStep::Closed
        })
    }
}

pub(crate) fn origin_error(cause: io::Error) -> ExecutionServiceError {
    runmat_runtime::build_runtime_error(format!(
        "readall: selected Parquet worker input failed: {cause}"
    ))
    .with_builtin("readall")
    .with_identifier("RunMat:readall:ParquetInput")
    .with_source(cause)
    .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
    .build()
    .into()
}

fn check_host(
    runtime: &RuntimeContext,
    workspace: Option<&Rc<dyn RuntimeWorkspaceService>>,
) -> io::Result<()> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)
        .map_err(|error| io::Error::other(error.to_string()))?;
    if HostControlAllocationOwner::capture(runtime)
        .map_err(io::Error::other)?
        .is_some()
    {
        return Err(denied(
            "Parquet worker transport is not admitted by a finite workspace",
        ));
    }
    match (workspace, runtime.service_ports().workspace()) {
        (None, None) => {}
        (Some(original), Some(current)) if Rc::ptr_eq(original, current) => {
            original
                .ensure_effect_authority_with_context(runtime)
                .map_err(|error| io::Error::other(error.to_string()))?;
        }
        _ => return Err(denied("original Parquet workspace owner changed")),
    }
    Ok(())
}

fn denied(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn cancelled() -> io::Error {
    io::Error::new(
        io::ErrorKind::Interrupted,
        "selected Parquet range was cancelled",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{WorkerDriverMessage, WorkerProcessMessage};
    use runmat_execution::{
        identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId},
        CancellationReason, CancellationSource,
    };

    #[tokio::test]
    async fn selected_parquet_range_wire_refuses_wrong_attempt_sequence_and_extent() {
        let task = ParquetRangeTask {
            version: CONTROL_VERSION,
            assignment: ProgramExecutionAssignment {
                scope_id: ExecutionScopeId::derive(&[b"parquet-range-scope"]),
                pool_id: PoolId::derive(&[b"parquet-range-pool"]),
                task_id: TaskId::derive(&[b"parquet-range-task"]),
                attempt_id: AttemptId::derive(&[b"parquet-range-attempt"]),
                worker_id: WorkerId::derive(&[b"parquet-range-worker"]),
                backend: PoolBackend::LocalProcesses,
                resources: Default::default(),
            },
            file_ordinal: 7,
            extent_start: 3,
            extent_end: 6 + MAX_WORKSPACE_HOST_PART_BYTES as u64,
        };
        let mut remote = task.clone();
        remote.assignment.backend = PoolBackend::Remote;
        assert!(ParquetRangeRequest::new(&remote, 1, 3, 3).is_err());
        assert!(ParquetRangeRequest::new(&task, 1, 2, 1).is_err());
        assert!(ParquetRangeRequest::new(&task, 1, 3, 0).is_err());
        assert!(
            ParquetRangeRequest::new(&task, 1, 3, MAX_WORKSPACE_HOST_PART_BYTES as u32 + 1)
                .is_err()
        );

        let (requests, mut receiver) = mpsc::channel(1);
        let stop = CancellationSource::new();
        let driver = ParquetRangeDriver {
            task: task.clone(),
            requests,
            sequence: Mutex::new(0),
            cancellation: stop.token(),
        };
        let mut replacement = task.clone();
        replacement.assignment.attempt_id = AttemptId::derive(&[b"parquet-range-replacement"]);
        let foreign = ParquetRangeRequest::new(&replacement, 1, 3, 3).unwrap();
        assert!(driver.exchange(task.assignment(), foreign).await.is_err());
        let skipped = ParquetRangeRequest::new(&task, 2, 3, 3).unwrap();
        assert!(driver.exchange(task.assignment(), skipped).await.is_err());
        assert!(receiver.try_recv().is_err());

        let request = ParquetRangeRequest::new(&task, 1, 3, 3).unwrap();
        let encoded = runmat_canonical_codec::encode_json_bounded(
            &WorkerProcessMessage::ParquetRange {
                request: request.clone(),
            },
            MAX_REQUEST_FRAME,
        )
        .unwrap();
        let WorkerProcessMessage::ParquetRange { request: received } =
            serde_json::from_slice(&encoded).unwrap()
        else {
            panic!("wrong worker frame");
        };
        let (reply, ()) = tokio::join!(driver.exchange(task.assignment(), received), async {
            let PendingOperation::Range(pending) = receiver.recv().await.unwrap() else {
                panic!("expected the selected range request");
            };
            assert_eq!(pending.request, request);
            pending.reply.send(b"abc".to_vec()).unwrap();
        });
        let reply = reply.unwrap();
        let mut truncated = reply.clone();
        truncated.bytes = STANDARD.encode(b"ab");
        assert!(truncated.into_bytes(&request).is_err());
        let encoded = runmat_canonical_codec::encode_json_bounded(
            &WorkerDriverMessage::ParquetRange { reply },
            MAX_REPLY_FRAME,
        )
        .unwrap();
        let WorkerDriverMessage::ParquetRange { reply } = serde_json::from_slice(&encoded).unwrap()
        else {
            panic!("wrong driver frame");
        };
        assert_eq!(reply.into_bytes(&request).unwrap(), b"abc");
        assert!(driver.exchange(task.assignment(), request).await.is_err());
        assert!(receiver.try_recv().is_err());

        let request = ParquetRangeRequest::new(&task, 2, 3, 1).unwrap();
        let mut exchange = Box::pin(driver.exchange(task.assignment(), request));
        assert!(futures::poll!(exchange.as_mut()).is_pending());
        let PendingOperation::Range(pending) = receiver.recv().await.unwrap() else {
            panic!("expected the selected range request");
        };
        assert!(stop.cancel(CancellationReason::User));
        assert_eq!(
            exchange.await.unwrap_err().kind(),
            io::ErrorKind::Interrupted
        );
        assert!(
            pending.reply.is_closed(),
            "attempt stop abandons the pending origin read"
        );
    }
}
