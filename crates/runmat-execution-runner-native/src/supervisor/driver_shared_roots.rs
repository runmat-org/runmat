//! One authenticated startup exchange on the detached Graph driver's
//! file-backed launch. No control channel remains after the handoff.

use super::{DurableProgramAttempt, RetainedGraphSharedRoots};
use crate::shared_root_transfer::{
    AuthorizedSharedRootTransfer, ReceivedDriverSharedRoots, SharedRootTicket, MAX_TICKET_BYTES,
};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{Digest, JobId};
use runmat_process_host::ipc::{
    private_control::{connect_host_blocking, BlockingControl, PrivateControlListener},
    read_payload, read_payload_blocking, write_payload, write_payload_blocking, FrameLimits,
    IpcByteCounter, MeteredIo,
};
use runmat_process_host::{HostCommand, ProcessSpawnEvidence};
use serde::{Deserialize, Serialize};
use std::time::Duration;

const LIMITS: FrameLimits = FrameLimits {
    max_message_bytes: MAX_TICKET_BYTES as u32,
};
const BOOTSTRAP_WAIT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Ready,
    Release,
    Committed,
}

#[derive(Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    stage: Phase,
    ticket: Digest,
}

pub(super) enum DetachedSharedLaunch {
    Committed(u32),
    ReleaseUnconfirmed(String),
}

pub(super) async fn launch(
    command: HostCommand,
    attempt: &DurableProgramAttempt,
    offer: AuthorizedSharedRootTransfer<'_>,
) -> NativeExecutionResult<DetachedSharedLaunch> {
    if command.executable != std::env::current_exe().map_err(super::filesystem::io_error)? {
        return Err(invalid(
            "shared directory startup requires the paired native driver executable",
        ));
    }
    check_cancellation(attempt)?;
    let ticket = offer.ticket.fingerprint()?;
    let bytes = encode(&offer.ticket)?;
    reserve_original_delivery(attempt, ticket)?;
    let mut released = false;
    let deadline = offer.ticket.remaining()?;
    let result = tokio::time::timeout(deadline, async {
        let listener = PrivateControlListener::bind().map_err(super::filesystem::io_error)?;
        let child = command
            .spawn_detached_with_file_bootstrap(
                &ProcessSpawnEvidence::default(),
                listener.endpoint(),
            )
            .await?;
        let pid = child
            .id()
            .ok_or_else(|| invalid("selected detached driver lacks its original pid"))?;
        let connection = listener
            .accept()
            .await
            .map_err(super::filesystem::io_error)?;
        connection
            .check_exact_linux_child(pid)
            .map_err(super::filesystem::io_error)?;
        let mut reader = connection.reader;
        let mut writer = MeteredIo::new(connection.writer, IpcByteCounter::default());
        check_cancellation(attempt)?;
        write_payload(&mut writer, &bytes, LIMITS).await?;
        offer.send(&mut writer, pid).await?;
        check(
            &read_payload(&mut reader, LIMITS).await?,
            Phase::Ready,
            ticket,
        )?;
        check_cancellation(attempt)?;
        offer.ticket.remaining()?;
        let release = encode(&Receipt {
            stage: Phase::Release,
            ticket,
        })?;
        // Once we attempt release, the child may have received the full
        // frame even if our subsequent write/receipt reports an error.
        released = true;
        write_payload(&mut writer, &release, LIMITS).await?;
        check(
            &read_payload(&mut reader, LIMITS).await?,
            Phase::Committed,
            ticket,
        )?;
        drop(child);
        Ok::<_, NativeExecutionError>(pid)
    })
    .await
    .map_err(|_| invalid("private detached directory bootstrap exceeded its deadline"))
    .and_then(|result| result);
    match result {
        Ok(pid) => Ok(DetachedSharedLaunch::Committed(pid)),
        Err(error) if released => Ok(DetachedSharedLaunch::ReleaseUnconfirmed(error.to_string())),
        Err(error) => Err(error),
    }
}

pub(super) struct PendingCommit {
    control: BlockingControl,
    ticket: Digest,
}

impl PendingCommit {
    pub(super) fn committed(mut self) -> NativeExecutionResult<()> {
        write_payload_blocking(
            &mut self.control.writer,
            &encode(&Receipt {
                stage: Phase::Committed,
                ticket: self.ticket,
            })?,
            LIMITS,
        )?;
        Ok(())
    }
}

pub(super) fn receive(
    retained: &RetainedGraphSharedRoots,
    attempt: &DurableProgramAttempt,
    job: JobId,
    submission: Digest,
) -> NativeExecutionResult<(ReceivedDriverSharedRoots, PendingCommit)> {
    check_cancellation(attempt)?;
    let mut control = connect_host_blocking().map_err(super::filesystem::io_error)?;
    control
        .check_exact_linux_parent()
        .map_err(super::filesystem::io_error)?;
    control
        .reader
        .set_read_timeout(Some(BOOTSTRAP_WAIT))
        .map_err(super::filesystem::io_error)?;
    control
        .writer
        .set_write_timeout(Some(BOOTSTRAP_WAIT))
        .map_err(super::filesystem::io_error)?;
    let ticket: SharedRootTicket = decode(&read_payload_blocking(&mut control.reader, LIMITS)?)?;
    ticket.check_attempt(
        job,
        &crate::driver::process::graph::native_graph_assignment(&attempt.request),
    )?;
    ticket.check_submission(submission)?;
    retained.check_ticket(&ticket)?;
    let fingerprint = ticket.fingerprint()?;
    let claimed: Digest = super::filesystem::read_json(&delivery_claim(attempt))?;
    if claimed != fingerprint {
        return Err(invalid(
            "shared directory bootstrap differs from its durable delivery claim",
        ));
    }
    let received = ReceivedDriverSharedRoots::receive(ticket, &mut control)?;
    check_cancellation(attempt)?;
    write_payload_blocking(
        &mut control.writer,
        &encode(&Receipt {
            stage: Phase::Ready,
            ticket: fingerprint,
        })?,
        LIMITS,
    )?;
    let remaining = received.ticket.remaining()?;
    control
        .reader
        .set_read_timeout(Some(remaining))
        .map_err(super::filesystem::io_error)?;
    check(
        &read_payload_blocking(&mut control.reader, LIMITS)?,
        Phase::Release,
        fingerprint,
    )?;
    control
        .check_exact_linux_parent()
        .map_err(super::filesystem::io_error)?;
    check_cancellation(attempt)?;
    received.ticket.remaining()?;
    Ok((
        received,
        PendingCommit {
            control,
            ticket: fingerprint,
        },
    ))
}

pub(super) fn check_cancellation(attempt: &DurableProgramAttempt) -> NativeExecutionResult<()> {
    let path = super::program_store::cancel_path(&attempt.job_directory, attempt.request.id);
    if super::control::pending(&path, &attempt.request)?.is_some() {
        return Err(invalid(
            "original Graph assignment was cancelled before shared directory admission",
        ));
    }
    Ok(())
}

fn delivery_claim(attempt: &DurableProgramAttempt) -> std::path::PathBuf {
    attempt
        .job_directory
        .join(format!("{}.shared-root-delivery.json", attempt.request.id))
}

fn reserve_original_delivery(
    attempt: &DurableProgramAttempt,
    ticket: Digest,
) -> NativeExecutionResult<()> {
    use runmat_filesystem::{AtomicCreateResult, NativeFsProvider, PublicationDurability};
    let path = delivery_claim(attempt);
    match NativeFsProvider
        .atomic_create_private_new(&path, &encode(&ticket)?, 256)
        .map_err(super::filesystem::io_error)?
    {
        AtomicCreateResult::Published {
            durability: PublicationDurability::Durable,
        } => Ok(()),
        AtomicCreateResult::Existing(_) => Err(invalid(
            "original attempt already reserved its directory delivery",
        )),
        AtomicCreateResult::Published {
            durability: PublicationDurability::AtomicVisibility,
        } => Err(invalid(
            "original directory delivery claim could not be made durable",
        )),
    }
}

fn check(bytes: &[u8], stage: Phase, ticket: Digest) -> NativeExecutionResult<()> {
    let receipt: Receipt = decode(bytes)?;
    if receipt != (Receipt { stage, ticket }) {
        return Err(invalid(
            "detached driver receipt differs from its exact directory handoff",
        ));
    }
    Ok(())
}

fn encode(value: &impl Serialize) -> NativeExecutionResult<Vec<u8>> {
    Ok(runmat_canonical_codec::encode_json_bounded(
        value,
        MAX_TICKET_BYTES,
    )?)
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> NativeExecutionResult<T> {
    serde_json::from_slice(bytes).map_err(|error| NativeExecutionError::Protocol(error.to_string()))
}

fn invalid(message: &'static str) -> NativeExecutionError {
    NativeExecutionError::Protocol(message.into())
}
