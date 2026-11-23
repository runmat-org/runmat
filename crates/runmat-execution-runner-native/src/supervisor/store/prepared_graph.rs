//! Graph encoding prepares bytes, never durable jobs or scheduler mutations.
use super::*;
use crate::supervisor::model::{GraphBatchSubmission, ValidatedGraphBatchSubmission};

pub(in crate::supervisor) struct PreparedGraphRecord {
    request: Arc<PersistedRequest>,
    bytes: Vec<u8>,
    identity: GraphRequestIdentity,
}

impl PreparedGraphRecord {
    pub(in crate::supervisor) fn submission(&self) -> &GraphBatchSubmission {
        let PersistedWorkload::Graph { submission } = &self.request.workload else {
            unreachable!()
        };
        submission
    }
    pub(in crate::supervisor) fn idempotency_digest(&self) -> Option<Digest> {
        self.request.idempotency_key_digest
    }
}

impl JobStore {
    pub(in crate::supervisor) fn prepare_graph_record(
        validated: ValidatedGraphBatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
    ) -> NativeExecutionResult<PreparedGraphRecord> {
        Self::prepare_graph_record_with_shared_roots(validated, organization, None)
    }

    pub(in crate::supervisor) fn prepare_graph_record_with_shared_roots(
        validated: ValidatedGraphBatchSubmission,
        organization: runmat_runtime::analysis::fea_run_admission::FeaLocalOrganization,
        graph_shared_roots: Option<super::super::RetainedGraphSharedRoots>,
    ) -> NativeExecutionResult<PreparedGraphRecord> {
        let ValidatedGraphBatchSubmission {
            submission,
            request_digest,
            idempotency_key_digest,
        } = validated;
        let request_digest = match &graph_shared_roots {
            Some(roots) if submission.task.is_some() && !submission.is_script_workspace() => {
                roots.bind_request(request_digest)?
            }
            Some(_) => {
                return Err(NativeExecutionError::Protocol(
                    "shared roots require an original retained Graph assignment".into(),
                ));
            }
            None => request_digest,
        };
        let request_digest = bind_organization(request_digest, organization);
        let nonce = Uuid::new_v4();
        let id = JobId::derive(&[request_digest.bytes(), nonce.as_bytes()]);
        let request = Arc::new(PersistedRequest {
            local_fea_organization: organization,
            schema_version: 1,
            handle: JobHandle {
                id,
                run_id: RunId::derive(&[id.bytes(), b"local-batch"]),
                generation: 1,
                outputs: OutputContract {
                    requested_outputs: submission.request.requested_outputs,
                    owned_work: None,
                },
            },
            request_digest,
            retention_millis: submission.retention_millis,
            workload: PersistedWorkload::Graph {
                submission: Box::new(submission),
            },
            graph_shared_roots,
            idempotency_key_digest,
        });
        let bytes = runmat_canonical_codec::encode_json_bounded(
            &*request,
            super::super::filesystem::MAX_PERSISTED_JSON_BYTES,
        )?;
        let identity = GraphRequestIdentity::new(&bytes);
        Ok(PreparedGraphRecord {
            request,
            bytes,
            identity,
        })
    }

    /// Caller holds the durable-store lock and supplies its authenticated
    /// idempotency lookup. Publication and state mutation stay on that future.
    pub(in crate::supervisor) fn create_prepared_graph(
        &self,
        prepared: PreparedGraphRecord,
        existing: Option<LocalJobRecord>,
        now: u64,
    ) -> NativeExecutionResult<(LocalJobRecord, bool, Option<RequestSnapshotGuard>)> {
        let PreparedGraphRecord {
            request,
            bytes,
            identity,
        } = prepared;
        if let Some(existing) = existing {
            if request.idempotency_key_digest.is_none()
                || existing.idempotency_key_digest != request.idempotency_key_digest
                || existing.request_digest != request.request_digest
            {
                return Err(NativeExecutionError::Protocol(
                    "idempotency key was already used for a different batch request".into(),
                ));
            }
            return Ok((existing, false, None));
        }
        let job_dir = self.job_dir(request.handle.id);
        secure_directory(&job_dir)?;
        atomic_write(&job_dir.join("request.json"), &bytes)?;
        let mut record = LocalJobRecord {
            local_fea_organization: request.local_fea_organization,
            schema_version: 1,
            handle: request.handle.clone(),
            workload_kind: request.workload.kind(),
            state: LocalJobState::Queued,
            request_digest: request.request_digest,
            workload_digest: request.workload.digest(),
            idempotency_key_digest: request.idempotency_key_digest,
            submitted_unix_millis: now,
            updated_unix_millis: now,
            retain_until_unix_millis: now.saturating_add(request.retention_millis),
            driver_process_id: None,
            exit_code: None,
            message: None,
        };
        self.write_record(&mut record)?;
        let snapshot = self.install_request(RequestSnapshot(request, Some(identity)));
        Ok((record, true, Some(snapshot)))
    }
}
