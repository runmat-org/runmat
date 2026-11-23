//! Selected read-only search tier for ordered, already confined native host
//! grants. A provider, working directory or path string is not a grant.

use super::{
    host_allocation::HostControlAllocationOwner, ProgramExecutionJobGuard, RuntimeContext,
    WorkerAttachmentInvocation,
};
use runmat_execution::{
    cancellation::CancellationToken, Digest, JobId, PoolBackend, ProgramExecutionAssignment,
};
use runmat_filesystem::{
    is_portable_relative, FsBoundedInput, FsFilePayloadContract, FsResourceContract,
    FsResourceLease,
};
use runmat_value::ExactHostAllocationClaim;
use std::{
    io::{self, Read, Seek, SeekFrom},
    rc::Rc,
    sync::Arc,
};

pub const MAX_WORKER_SHARED_ROOTS: usize = 64;

mod source;
pub use source::SelectedSharedWorkerTaskHook;

/// Trusted native profile port. An implementation must confine each open to
/// its already-approved, retained directory (including under concurrent
/// namespace changes), expose regular files only, and preserve its exact
/// owned resource lease on the returned handle. It must not read ambient
/// paths or provide write authority. There is no adapter from a generic path
/// or filesystem provider.
pub trait WorkerSharedReadRoot {
    fn resource_lease(&self) -> Arc<dyn FsResourceLease>;

    /// Only `Ok(None)` certifies absence in this root. Unavailable, revoked,
    /// non-regular and unconfined paths are errors, even if the underlying
    /// system uses NotFound for some of them.
    fn open_relative(&self, relative: &str) -> io::Result<Option<FsBoundedInput>>;
}

/// One opaque configured root identity (grant and configuration revision)
/// resolved by the trusted host. This is not a persisted format or a way for
/// caller-supplied paths to acquire a lease.
#[derive(Clone)]
pub struct WorkerSharedReadGrant {
    identity: Digest,
    root: Rc<dyn WorkerSharedReadRoot>,
    lease: Arc<dyn FsResourceLease>,
    contract: FsResourceContract,
}

impl WorkerSharedReadGrant {
    pub fn from_configured_host(
        identity: Digest,
        root: Rc<dyn WorkerSharedReadRoot>,
    ) -> io::Result<Self> {
        let lease = root.resource_lease();
        let contract = lease.contract();
        if contract.opened_input_handle != Some(FsFilePayloadContract::CallerOwnedBuffer)
            || contract.opened_output_handle.is_some()
            || !lease.is_valid()
        {
            return Err(denied(
                "configured shared root has no live read-only input lease",
            ));
        }
        Ok(Self {
            identity,
            root,
            lease,
            contract,
        })
    }

    fn check(&self) -> io::Result<()> {
        if !self.lease.is_valid() || self.lease.contract() != self.contract {
            return Err(denied("the selected shared root changed or was revoked"));
        }
        Ok(())
    }
}

/// One ordered root selection borrowed by the original Runtime invocation.
/// A source resolver and a relative data reader can both use the bounded
/// handle returned by `open`; neither needs to reopen a native pathname.
pub struct SelectedWorkerSharedRoots<'a> {
    runtime: &'a RuntimeContext,
    _job_guard: &'a ProgramExecutionJobGuard,
    invocation: WorkerAttachmentInvocation,
    cancellation: CancellationToken,
    grants: Vec<WorkerSharedReadGrant>,
}

impl<'a> SelectedWorkerSharedRoots<'a> {
    /// The durable native host must supply the original authenticated root
    /// identities from the retained request and the grants from its selected
    /// profile. Both lists must match exactly and in order.
    pub fn bind(
        runtime: &'a RuntimeContext,
        job_guard: &'a ProgramExecutionJobGuard,
        assignment: ProgramExecutionAssignment,
        job: JobId,
        retained: &[Digest],
        grants: Vec<WorkerSharedReadGrant>,
    ) -> io::Result<Self> {
        if !job_guard.owns(runtime, job)
            || assignment.backend != PoolBackend::LocalProcesses
            || retained.is_empty()
            || retained.len() > MAX_WORKER_SHARED_ROOTS
            || retained.len() != grants.len()
        {
            return Err(denied("invalid durable local shared-root selection"));
        }
        for (index, (identity, grant)) in retained.iter().zip(&grants).enumerate() {
            if *identity != grant.identity
                || retained[..index].contains(identity)
                || grants[..index]
                    .iter()
                    .any(|prior| Arc::ptr_eq(&grant.lease, &prior.lease))
            {
                return Err(denied(
                    "shared roots differ from the retained configured order",
                ));
            }
        }
        let invocation = WorkerAttachmentInvocation::new(Some(assignment), Some(job))
            .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, error))?;
        let cancellation = runtime.cancellation();
        if !cancellation.has_execution_generation() {
            return Err(denied(
                "shared roots require the original execution generation",
            ));
        }
        let selected = Self {
            runtime,
            _job_guard: job_guard,
            invocation,
            cancellation,
            grants,
        };
        selected.check_selection()?;
        Ok(selected)
    }

    fn check_invocation(&self) -> io::Result<()> {
        if self.cancellation.is_cancelled() || self.runtime.is_cancelled() {
            // Read::read_exact/read_to_end retry Interrupted. Cancellation
            // of this execution generation is terminal for the handle.
            return Err(denied("shared-root read was cancelled"));
        }
        if !self.invocation.matches(self.runtime)
            || !self
                .cancellation
                .same_generation(&self.runtime.cancellation())
        {
            return Err(denied(
                "the original shared-root invocation is no longer selected",
            ));
        }
        Ok(())
    }

    fn check_selection(&self) -> io::Result<()> {
        self.check_invocation()?;
        for grant in &self.grants {
            grant.check()?;
        }
        Ok(())
    }

    pub fn open<'s>(
        &'s self,
        relative: &str,
    ) -> io::Result<Option<SelectedWorkerSharedInput<'s, 'a>>> {
        if !is_portable_relative(relative) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "shared-root lookup requires a normalized relative path",
            ));
        }
        self.check_selection()?;
        let owner = HostControlAllocationOwner::capture(self.runtime).map_err(io::Error::other)?;
        for (index, grant) in self.grants.iter().enumerate() {
            // Ordinary borrowed cursors keep their path. Finite cursors
            // reserve the selected lease's exact handle block before open.
            let claim = if let Some(owner) = &owner {
                owner.checkpoint(self.runtime).map_err(io::Error::other)?;
                let cost = grant.lease.managed_opened_input_cost().ok_or_else(|| {
                    denied("shared-root open has no managed handle allocation contract")
                })?;
                let bytes = usize::try_from(cost.requested_heap_bytes).map_err(io::Error::other)?;
                Some(owner.claim(bytes).map_err(io::Error::other)?)
            } else {
                None
            };
            let outcome = grant.root.open_relative(relative);
            self.check_selection()?;
            if let Some(owner) = &owner {
                owner.checkpoint(self.runtime).map_err(io::Error::other)?;
            }
            let Some(input) = outcome.map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    denied("shared root did not certify absence")
                } else {
                    error
                }
            })?
            else {
                continue;
            };
            if !input.uses_owned_resource_lease(&grant.lease) {
                return Err(denied("opened source has a different shared-root lease"));
            }
            return Ok(Some(SelectedWorkerSharedInput {
                input,
                _open_claim: claim,
                owner,
                roots: self,
                index,
            }));
        }
        Ok(None)
    }
}

/// The selected file keeps its rooted cursor and original invocation. The
/// caller can stream bytes into an admitted buffer under either reader.
pub struct SelectedWorkerSharedInput<'s, 'a> {
    input: FsBoundedInput,
    _open_claim: Option<ExactHostAllocationClaim>,
    owner: Option<HostControlAllocationOwner>,
    roots: &'s SelectedWorkerSharedRoots<'a>,
    index: usize,
}

impl SelectedWorkerSharedInput<'_, '_> {
    pub fn root_identity(&self) -> Digest {
        self.roots.grants[self.index].identity
    }

    pub fn opened_extent(&self) -> io::Result<u64> {
        self.check()?;
        Ok(self.input.opened_extent())
    }

    fn check(&self) -> io::Result<()> {
        self.roots.check_invocation()?;
        if let Some(owner) = &self.owner {
            owner
                .checkpoint(self.roots.runtime)
                .map_err(io::Error::other)?;
        }
        self.roots.grants[self.index].check()
    }
}

impl Read for SelectedWorkerSharedInput<'_, '_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.check()?;
        let bytes = self.input.read(buffer)?;
        self.check()?;
        Ok(bytes)
    }
}

impl Seek for SelectedWorkerSharedInput<'_, '_> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.check()?;
        let offset = self.input.seek(position)?;
        self.check()?;
        Ok(offset)
    }
}

fn denied(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}

#[cfg(test)]
mod tests;
