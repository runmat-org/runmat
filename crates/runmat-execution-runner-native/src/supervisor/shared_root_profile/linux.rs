use super::{RetainedGraphSharedRoots, MAX_WORKER_SHARED_ROOTS};
use crate::shared_root_transfer::AuthorizedSharedRootTransfer;
use crate::supervisor::{
    filesystem::io_error, DurableAttemptLease, DurableSelectedSharedRoots, LocalSupervisor,
};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::Digest;
use runmat_filesystem::ConfinedNativeReadRoot;
use runmat_runtime::context::{ProgramExecutionJobGuard, RuntimeContext};
use std::{collections::BTreeMap, fs::File, sync::Arc};

/// Descriptor issuer for one live selected local supervisor and its frozen
/// profile. Reopening a metadata record cannot recreate the issuer.
pub struct SelectedSharedRootProfile<'a> {
    supervisor: &'a LocalSupervisor,
    issuer: Arc<LinuxSharedRootIssuer>,
}

pub(in crate::supervisor) struct LinuxSharedRootIssuer {
    profile: Digest,
    generation: uuid::Uuid,
    roots: BTreeMap<Digest, ConfiguredDirectory>,
}

struct ConfiguredDirectory {
    root: ConfinedNativeReadRoot,
    transport: File,
}

impl LocalSupervisor {
    /// A trusted embedding host may opt a live Linux profile into a set of
    /// pre-opened directories. IPC clients and task text cannot supply it.
    #[doc(hidden)]
    pub fn capture_shared_root_profile(
        &self,
        roots: Vec<(Digest, File)>,
    ) -> NativeExecutionResult<SelectedSharedRootProfile<'_>> {
        if roots.is_empty()
            || roots.len() > MAX_WORKER_SHARED_ROOTS
            || roots.iter().enumerate().any(|(index, (key, _))| {
                roots[..index].iter().any(|(candidate, _)| key == candidate)
            })
        {
            return Err(invalid());
        }
        let profile = self.config.identity()?;
        let mut admitted = BTreeMap::new();
        for (id, root) in roots {
            // Probe exact confinement before any request can name this grant.
            let transport = root.try_clone().map_err(io_error)?;
            let root = ConfinedNativeReadRoot::from_preopened(root, || true).map_err(io_error)?;
            admitted.insert(id, ConfiguredDirectory { root, transport });
        }
        Ok(SelectedSharedRootProfile {
            supervisor: self,
            issuer: Arc::new(LinuxSharedRootIssuer {
                profile,
                generation: uuid::Uuid::new_v4(),
                roots: admitted,
            }),
        })
    }
}

impl SelectedSharedRootProfile<'_> {
    /// Submit a durable Graph with an ordered fallback for the two worker
    /// hook filenames. The grants do not extend the task's source search path
    /// or data access. The supervisor owns the approved descriptors even if
    /// this caller returns while the task is still queued.
    pub async fn submit_graph(
        &self,
        submission: super::super::GraphBatchSubmission,
        ordered_grants: &[Digest],
    ) -> NativeExecutionResult<(super::super::LocalJobRecord, bool)> {
        let selection = self.select(ordered_grants)?;
        let installed = self
            .supervisor
            .shared_root_issuer
            .get_or_init(|| self.issuer.clone());
        if !Arc::ptr_eq(installed, &self.issuer) {
            return Err(invalid());
        }
        self.supervisor
            .submit_graph_selected(
                submission,
                runmat_runtime::analysis::fea_run_admission::current_local_fea_organization_hint(),
                false,
                Some(selection),
            )
            .await
    }

    /// Prepare ordered opaque identifiers for the original request. This
    /// step does not grant reads or create a job.
    pub fn select(
        &self,
        ordered_grants: &[Digest],
    ) -> NativeExecutionResult<RetainedGraphSharedRoots> {
        if ordered_grants.is_empty()
            || ordered_grants.len() > MAX_WORKER_SHARED_ROOTS
            || ordered_grants.iter().enumerate().any(|(index, id)| {
                ordered_grants[..index].contains(id) || !self.issuer.roots.contains_key(id)
            })
        {
            return Err(invalid());
        }
        Ok(RetainedGraphSharedRoots {
            profile: self.issuer.profile,
            issuer: self.issuer.generation,
            ordered_grants: ordered_grants.to_vec(),
        })
    }

    /// The exact profile issuer must still be live after durable publication.
    /// Adopt only the original persisted selection and immutable assignment,
    /// never current caller-supplied IDs or a later routing pointer.
    pub async fn adopt<'r>(
        &'r self,
        lease: &'r DurableAttemptLease,
        runtime: &'r RuntimeContext,
        guard: &'r ProgramExecutionJobGuard,
    ) -> NativeExecutionResult<DurableSelectedSharedRoots<'r>> {
        let (_, retained, _) = self.recover(lease).await?;
        let configured = retained
            .ordered_grants
            .iter()
            .map(|&id| {
                let root = self.issuer.roots.get(&id).ok_or_else(invalid)?;
                Ok((id, &root.root))
            })
            .collect::<NativeExecutionResult<_>>()?;
        lease.select_graph_shared_roots(runtime, guard, &retained.ordered_grants, configured)
    }

    /// Prepare the one private descriptor delivery for the durable attempt.
    /// The original profile remains alive while the selected driver launches.
    pub async fn authorize_worker_transfer<'r>(
        &'r self,
        lease: &'r DurableAttemptLease,
    ) -> NativeExecutionResult<AuthorizedSharedRootTransfer<'r>> {
        let (job, retained, submission) = self.recover(lease).await?;
        let (assignment, deadline) = lease.select_shared_root_delivery()?;
        self.issuer
            .offer(&retained, job, assignment, submission, deadline)
    }

    async fn recover(
        &self,
        lease: &DurableAttemptLease,
    ) -> NativeExecutionResult<(runmat_execution::JobId, RetainedGraphSharedRoots, Digest)> {
        let job = lease.job_id().ok_or_else(invalid)?;
        let (retained, submission) = {
            let store = self.supervisor.store.lock().await;
            let snapshot = self.supervisor.prepare_request(&store, job).await?;
            // The request's own checksum is not authority to amend the job.
            // Compare it against the independently retained record and task.
            if store.record(job)?.state.is_terminal() {
                return Err(invalid());
            }
            lease.validate_shared_root_assignment(&store, job)?;
            let original = store.validated_request(job)?;
            let super::super::store::PersistedWorkload::Graph { submission } = &original.workload
            else {
                return Err(invalid());
            };
            let retained = original.graph_shared_roots.as_ref().ok_or_else(invalid)?;
            if retained.profile != self.issuer.profile || retained.issuer != self.issuer.generation
            {
                return Err(invalid());
            }
            let retained = retained.clone();
            let submission = submission.request_digest()?;
            drop(snapshot);
            (retained, submission)
        };
        Ok((job, retained, submission))
    }
}

impl LinuxSharedRootIssuer {
    pub(in crate::supervisor) fn offer(
        &self,
        retained: &RetainedGraphSharedRoots,
        job: runmat_execution::JobId,
        assignment: runmat_execution::ProgramExecutionAssignment,
        submission: Digest,
        deadline: Option<u64>,
    ) -> NativeExecutionResult<AuthorizedSharedRootTransfer<'_>> {
        if retained.profile != self.profile || retained.issuer != self.generation {
            return Err(invalid());
        }
        let files = retained
            .ordered_grants
            .iter()
            .map(|&id| {
                let root = self.roots.get(&id).ok_or_else(invalid)?;
                if !root.root.resource_lease().is_valid() {
                    return Err(invalid());
                }
                Ok((id, &root.transport))
            })
            .collect::<NativeExecutionResult<Vec<_>>>()?;
        AuthorizedSharedRootTransfer::issue(
            job,
            assignment,
            submission,
            self.profile,
            self.generation,
            deadline,
            &files,
        )
    }
}

fn invalid() -> NativeExecutionError {
    NativeExecutionError::Configuration(
        "the selected supervisor profile did not issue this ordered shared directory grant".into(),
    )
}
