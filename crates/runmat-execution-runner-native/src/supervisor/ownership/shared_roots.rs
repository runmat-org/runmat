//! Adopt only directory handles that the configured native host has already
//! selected. This keeps physical confinement with the filesystem owner and
//! task admission with the original retained Graph attempt.

use super::{io_error, DurableAttemptLease, GraphHookCapture};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::Digest;
use runmat_filesystem::{ConfinedNativeReadRoot, FsBoundedInput, FsResourceLease};
use runmat_runtime::context::{
    ProgramExecutionJobGuard, RuntimeContext, SelectedWorkerSharedRoots, WorkerSharedReadGrant,
    WorkerSharedReadRoot, MAX_WORKER_SHARED_ROOTS,
};
use std::{io, rc::Rc, sync::Arc};

pub struct DurableSelectedSharedRoots<'a> {
    roots: SelectedWorkerSharedRoots<'a>,
    _live: Arc<()>,
    _attempt: &'a DurableAttemptLease,
}

impl<'a> DurableSelectedSharedRoots<'a> {
    pub fn roots(&self) -> &SelectedWorkerSharedRoots<'a> {
        &self.roots
    }
}

impl DurableAttemptLease {
    pub(in crate::supervisor) fn install_driver_shared_roots(
        &mut self,
        roots: crate::shared_root_transfer::ReceivedDriverSharedRoots,
    ) -> NativeExecutionResult<()> {
        let (assignment, _) = self.select_shared_root_delivery()?;
        let job = self.job_id.ok_or_else(invalid)?;
        roots.ticket.check_attempt(job, &assignment)?;
        self.received_driver_shared_roots = Some(roots);
        Ok(())
    }

    pub(in crate::supervisor) fn take_driver_shared_roots(
        &mut self,
    ) -> Option<crate::shared_root_transfer::ReceivedDriverSharedRoots> {
        self.received_driver_shared_roots.take()
    }

    pub(in crate::supervisor) fn select_shared_root_delivery(
        &self,
    ) -> NativeExecutionResult<(runmat_execution::ProgramExecutionAssignment, Option<u64>)> {
        if !matches!(self.graph_hook_capture, GraphHookCapture::Verified(_))
            || self.shared_root_transfer_selected.set(()).is_err()
        {
            return Err(invalid());
        }
        Ok((
            crate::driver::process::graph::native_graph_assignment(&self.request),
            self.request.task.deadline_unix_millis,
        ))
    }

    pub(in crate::supervisor) fn validate_shared_root_assignment(
        &self,
        store: &crate::supervisor::store::JobStore,
        job: runmat_execution::JobId,
    ) -> NativeExecutionResult<()> {
        self.validate(&store.job_dir(job), &self.request)?;
        store.require_program_assignment(job, &self.request)
    }

    /// Adopt the selected native host's confined directory handles for the
    /// exact retained local Graph job. The host must supply the ordered root
    /// identities from authenticated request metadata and the matching open
    /// directory handles from its configured profile. Neither is obtained
    /// from task-authored filesystem paths. This does not carry descriptors
    /// to a child process or install a project search path.
    #[doc(hidden)]
    pub(in crate::supervisor) fn select_graph_shared_roots<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        job_guard: &'a ProgramExecutionJobGuard,
        retained: &[Digest],
        directories: Vec<(Digest, &ConfinedNativeReadRoot)>,
    ) -> NativeExecutionResult<DurableSelectedSharedRoots<'a>> {
        let job = self
            .job_id
            .filter(|job| runtime.execution_job() == Some(*job))
            .ok_or_else(invalid)?;
        let assignment = crate::driver::process::graph::native_graph_assignment(&self.request);
        let cancellation = runtime.cancellation();
        if !matches!(self.graph_hook_capture, GraphHookCapture::Verified(_))
            || runtime.execution_assignment().as_ref() != Some(&assignment)
            || !cancellation.has_execution_generation()
            || cancellation.is_cancelled()
            || retained.is_empty()
            || retained.len() > MAX_WORKER_SHARED_ROOTS
            || retained.len() != directories.len()
            || retained.iter().zip(&directories).enumerate().any(
                |(index, (original, (configured, _)))| {
                    original != configured || retained[..index].contains(original)
                },
            )
        {
            return Err(invalid());
        }
        let live = Arc::new(());
        let grants = directories
            .into_iter()
            .map(|(identity, directory)| {
                let live = Arc::downgrade(&live);
                let cancellation = cancellation.clone();
                let root = directory.restrict_lifetime(move || {
                    live.strong_count() > 0 && !cancellation.is_cancelled()
                })?;
                WorkerSharedReadGrant::from_configured_host(
                    identity,
                    Rc::new(OpenedDirectory(root)),
                )
            })
            .collect::<io::Result<Vec<_>>>()
            .map_err(io_error)?;
        let roots =
            SelectedWorkerSharedRoots::bind(runtime, job_guard, assignment, job, retained, grants)
                .map_err(io_error)?;
        Ok(DurableSelectedSharedRoots {
            roots,
            _live: live,
            _attempt: self,
        })
    }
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

fn invalid() -> NativeExecutionError {
    NativeExecutionError::Protocol(
        "shared directory grants differ from the original selected local Graph job".into(),
    )
}
