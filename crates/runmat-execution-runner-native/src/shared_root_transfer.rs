//! Authenticated directory transfer for the private staged native Graph
//! bootstrap. The application task never receives raw descriptors.

use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{Digest, JobId, ProgramExecutionAssignment};
use runmat_filesystem::{ConfinedNativeReadRoot, FsBoundedInput, FsResourceLease};
use runmat_process_host::ipc::private_control::{
    BlockingControl, ControlWriter, MAX_CONTROL_DESCRIPTORS,
};
use runmat_process_host::ipc::MeteredIo;
use runmat_runtime::context::{WorkerSharedReadGrant, WorkerSharedReadRoot};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io,
    os::fd::AsFd,
    os::unix::fs::MetadataExt,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

const TTL_MILLIS: u64 = 30_000;
pub(crate) const MAX_TICKET_BYTES: u64 = 16 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SharedRootTicket {
    pub job: JobId,
    assignment: ProgramExecutionAssignment,
    request: Digest,
    profile: Digest,
    issuer: uuid::Uuid,
    issued: u64,
    expires: u64,
    roots: Vec<DirectoryIdentity>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct DirectoryIdentity {
    grant: Digest,
    device: u64,
    inode: u64,
    mount: u64,
}

pub struct AuthorizedSharedRootTransfer<'a> {
    pub(crate) ticket: SharedRootTicket,
    files: Vec<&'a File>,
    sent: AtomicBool,
}

pub(crate) struct ReceivedDriverSharedRoots {
    pub(crate) ticket: SharedRootTicket,
    files: Vec<File>,
}

impl ReceivedDriverSharedRoots {
    pub(crate) fn receive(
        ticket: SharedRootTicket,
        control: &mut BlockingControl,
    ) -> NativeExecutionResult<Self> {
        let files = ticket.receive(control)?;
        Ok(Self { ticket, files })
    }

    /// The worker receives the same ticket and original deadline. No renewal,
    /// new profile lookup or pathname is involved in the relay.
    pub(crate) fn relay(&self) -> AuthorizedSharedRootTransfer<'_> {
        AuthorizedSharedRootTransfer {
            ticket: self.ticket.clone(),
            files: self.files.iter().collect(),
            sent: AtomicBool::new(false),
        }
    }
}

impl<'a> AuthorizedSharedRootTransfer<'a> {
    pub(crate) fn issue(
        job: JobId,
        assignment: ProgramExecutionAssignment,
        request: Digest,
        profile: Digest,
        issuer: uuid::Uuid,
        submitted_deadline: Option<u64>,
        roots: &[(Digest, &'a File)],
    ) -> NativeExecutionResult<Self> {
        let issued = crate::supervisor::unix_millis();
        let mut expires = issued.saturating_add(TTL_MILLIS);
        if let Some(deadline) = submitted_deadline {
            expires = expires.min(deadline);
        }
        let ticket = SharedRootTicket {
            job,
            assignment,
            request,
            profile,
            issuer,
            issued,
            expires,
            roots: roots
                .iter()
                .map(|(id, file)| DirectoryIdentity::capture(*id, file))
                .collect::<NativeExecutionResult<_>>()?,
        };
        ticket.remaining()?;
        Ok(Self {
            ticket,
            files: roots.iter().map(|(_, file)| *file).collect(),
            sent: AtomicBool::new(false),
        })
    }

    pub(crate) async fn send(
        &self,
        writer: &mut MeteredIo<ControlWriter>,
        pid: u32,
    ) -> NativeExecutionResult<()> {
        let remaining = self.ticket.remaining()?;
        self.ticket.check_files(self.files.iter().copied())?;
        if self.sent.swap(true, Ordering::AcqRel) {
            return Err(invalid(
                "private shared directory delivery was already attempted",
            ));
        }
        let descriptors: Vec<_> = self.files.iter().map(|file| file.as_fd()).collect();
        tokio::time::timeout(remaining, writer.send_linux_descriptors(pid, &descriptors))
            .await
            .map_err(|_| invalid("private shared directory delivery expired"))?
            .map_err(io_error)?;
        self.ticket.remaining()?;
        Ok(())
    }
}

impl SharedRootTicket {
    pub(crate) fn check_profile_selection(
        &self,
        profile: Digest,
        issuer: uuid::Uuid,
        ordered: &[Digest],
    ) -> NativeExecutionResult<()> {
        if self.profile != profile
            || self.issuer != issuer
            || !self
                .roots
                .iter()
                .map(|root| root.grant)
                .eq(ordered.iter().copied())
        {
            return Err(invalid(
                "private directory ticket differs from its retained profile selection",
            ));
        }
        Ok(())
    }
    pub(crate) fn check_submission(&self, request: Digest) -> NativeExecutionResult<()> {
        if self.request != request {
            return Err(invalid(
                "private shared directory transfer differs from its retained request",
            ));
        }
        Ok(())
    }
    pub(crate) fn check_attempt(
        &self,
        job: JobId,
        assignment: &ProgramExecutionAssignment,
    ) -> NativeExecutionResult<()> {
        self.remaining()?;
        if self.job != job || self.assignment != *assignment {
            return Err(invalid(
                "shared directory transfer differs from its original Graph attempt",
            ));
        }
        Ok(())
    }

    pub(crate) fn fingerprint(&self) -> NativeExecutionResult<Digest> {
        let bytes = runmat_canonical_codec::encode_json_bounded(self, MAX_TICKET_BYTES)?;
        Ok(Digest::sha256(bytes))
    }

    pub(crate) fn remaining(&self) -> NativeExecutionResult<Duration> {
        let now = crate::supervisor::unix_millis();
        if self.assignment.backend != runmat_execution::PoolBackend::LocalProcesses
            || self.roots.is_empty()
            || self.roots.len() > MAX_CONTROL_DESCRIPTORS
            || self.issued > now
            || self.expires <= now
            || self.expires.saturating_sub(self.issued) > TTL_MILLIS
        {
            return Err(invalid(
                "missing, invalid or expired private shared directory transfer",
            ));
        }
        Ok(Duration::from_millis(self.expires - now))
    }

    pub(crate) fn receive(
        &self,
        control: &mut BlockingControl,
    ) -> NativeExecutionResult<Vec<File>> {
        let files = control
            .receive_linux_descriptors(self.roots.len(), self.remaining()?)
            .map_err(io_error)?;
        self.ticket_fence(&files)?;
        Ok(files)
    }

    pub(crate) fn install_worker_hooks(
        &self,
        files: Vec<File>,
    ) -> NativeExecutionResult<crate::worker::WorkerSharedHookRoots> {
        self.ticket_fence(&files)?;
        let live = Arc::new(());
        let mut identities = Vec::with_capacity(files.len());
        let mut grants = Vec::with_capacity(files.len());
        for (selected, file) in self.roots.iter().zip(files) {
            let root = ConfinedNativeReadRoot::from_preopened_managed(file, Arc::downgrade(&live))
                .map_err(io_error)?;
            grants.push(configured_read_grant(selected.grant, root).map_err(io_error)?);
            identities.push(selected.grant);
        }
        self.remaining()?;
        Ok(crate::worker::WorkerSharedHookRoots {
            assignment: self.assignment.clone(),
            job: self.job,
            identities,
            grants,
            _live: live,
        })
    }

    fn ticket_fence(&self, files: &[File]) -> NativeExecutionResult<()> {
        self.remaining()?;
        self.check_files(files.iter())
    }

    fn check_files<'a>(
        &self,
        files: impl ExactSizeIterator<Item = &'a File>,
    ) -> NativeExecutionResult<()> {
        if self.roots.len() != files.len() {
            return Err(invalid(
                "private shared directory count differs from the original transfer",
            ));
        }
        for (selected, file) in self.roots.iter().zip(files) {
            if DirectoryIdentity::capture(selected.grant, file)? != *selected {
                return Err(invalid(
                    "private shared directory handle differs from the original grant order",
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn configured_read_grant(
    identity: Digest,
    root: ConfinedNativeReadRoot,
) -> io::Result<WorkerSharedReadGrant> {
    WorkerSharedReadGrant::from_configured_host(identity, Rc::new(OpenedDirectory(root)))
}

struct OpenedDirectory(ConfinedNativeReadRoot);

impl WorkerSharedReadRoot for OpenedDirectory {
    fn resource_lease(&self) -> Arc<dyn FsResourceLease> {
        self.0.resource_lease()
    }

    fn open_relative(&self, relative: &str) -> io::Result<Option<FsBoundedInput>> {
        self.0.open_relative(relative)
    }
}

impl DirectoryIdentity {
    fn capture(grant: Digest, file: &File) -> NativeExecutionResult<Self> {
        let metadata = file.metadata().map_err(io_error)?;
        if !metadata.is_dir() || metadata.nlink() == 0 {
            return Err(invalid(
                "private shared directory descriptor is not a live directory",
            ));
        }
        let mount = runmat_filesystem::ConfinedNativeReadRoot::transport_mount_id(file)
            .map_err(io_error)?;
        Ok(Self {
            grant,
            device: metadata.dev(),
            inode: metadata.ino(),
            mount,
        })
    }
}

fn invalid(message: &'static str) -> NativeExecutionError {
    NativeExecutionError::Protocol(message.into())
}

fn io_error(error: std::io::Error) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_execution::identity::{AttemptId, ExecutionScopeId, PoolId, TaskId, WorkerId};

    #[test]
    #[ignore = "requires Linux statx mount identity"]
    fn expired_foreign_and_reordered_directory_tickets_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("first");
        let second = temp.path().join("second");
        std::fs::create_dir(&first).unwrap();
        std::fs::create_dir(&second).unwrap();
        let first = File::open(first).unwrap();
        let second = File::open(second).unwrap();
        let job = JobId::derive(&[b"original-job"]);
        let assignment = ProgramExecutionAssignment {
            scope_id: ExecutionScopeId::derive(&[b"scope"]),
            pool_id: PoolId::derive(&[b"pool"]),
            task_id: TaskId::derive(&[b"task"]),
            attempt_id: AttemptId::derive(&[b"attempt"]),
            worker_id: WorkerId::derive(&[b"worker"]),
            backend: runmat_execution::PoolBackend::LocalProcesses,
            resources: Default::default(),
        };
        let original = Digest::sha256(b"durable-request");
        let grant = AuthorizedSharedRootTransfer::issue(
            job,
            assignment.clone(),
            original,
            Digest::sha256(b"profile"),
            uuid::Uuid::new_v4(),
            None,
            &[
                (Digest::sha256(b"first"), &first),
                (Digest::sha256(b"second"), &second),
            ],
        )
        .unwrap();
        grant.ticket.check_attempt(job, &assignment).unwrap();
        grant
            .ticket
            .check_files([&first, &second].into_iter())
            .unwrap();
        assert!(grant
            .ticket
            .check_files([&second, &first].into_iter())
            .is_err());
        assert!(grant.ticket.check_files([&first].into_iter()).is_err());
        assert!(grant
            .ticket
            .check_attempt(JobId::derive(&[b"other-job"]), &assignment)
            .is_err());
        assert!(grant
            .ticket
            .check_submission(Digest::sha256(b"changed-request"))
            .is_err());
        let mut expired = grant.ticket;
        expired.expires = expired.issued;
        assert!(expired.remaining().is_err());
    }
}
