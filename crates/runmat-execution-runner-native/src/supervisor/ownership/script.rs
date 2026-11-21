//! Local retained Script permission remains borrowed from the physical lease.
use super::*;
use crate::supervisor::{DurableProgramAttempt, GraphBatchSubmission};
use runmat_execution::{resource::Capability, Digest};
use runmat_execution_artifact::GraphExecutionRequest;

pub(crate) struct DurableScriptWorkerGrant<'a> {
    lease: &'a DurableAttemptLease,
    attempt: &'a DurableProgramAttempt,
    batch_digest: Digest,
    graph_digest: Digest,
}

impl DurableAttemptLease {
    pub(in crate::supervisor) fn script_worker_grant<'a>(
        &'a self,
        attempt: &'a DurableProgramAttempt,
        submission: &GraphBatchSubmission,
    ) -> NativeExecutionResult<DurableScriptWorkerGrant<'a>> {
        let grant = DurableScriptWorkerGrant {
            lease: self,
            attempt,
            batch_digest: submission.request_digest()?,
            graph_digest: graph_digest(&submission.request)?,
        };
        grant.validate(&attempt.config, &attempt.request, &submission.request)?;
        Ok(grant)
    }
}

impl DurableScriptWorkerGrant<'_> {
    pub(crate) fn validate(
        &self,
        config: &crate::NativeExecutionConfig,
        request: &AttemptRequest,
        graph: &GraphExecutionRequest,
    ) -> NativeExecutionResult<()> {
        self.lease.validate(&self.attempt.job_directory, request)?;
        request
            .validate()
            .map_err(|error| invalid(error.to_string()))?;
        let job = self
            .lease
            .job_id()
            .ok_or_else(|| invalid("Script lease has no verified job"))?;
        config.validate().map_err(invalid)?;
        if *config != self.attempt.config
            || !config
                .worker_capabilities
                .contains(&Capability::GraphScriptWorkspaceV15)
            || !config
                .worker_capabilities
                .contains(&Capability::ProcessIsolation)
            || !request
                .task
                .resources
                .required_capabilities
                .is_subset(&config.worker_capabilities)
            || graph.assignment.is_some()
            || graph.job_id.is_some()
            || graph_digest(graph)? != self.graph_digest
        {
            return Err(invalid(
                "Script worker seal differs from its selected host or complete graph",
            ));
        }
        let snapshot = crate::supervisor::store::JobStore::read_request_snapshot(
            self.attempt.job_directory.clone(),
            job,
            None,
        )?;
        let crate::supervisor::store::PersistedWorkload::Graph { submission } =
            &snapshot.request().workload
        else {
            return Err(invalid("Script lease does not name a retained graph"));
        };
        submission.validate_retained()?;
        if !submission.is_script_workspace() || submission.request_digest()? != self.batch_digest {
            return Err(invalid(
                "Script seal differs from its persisted full batch digest",
            ));
        }
        let task = submission
            .task
            .as_ref()
            .ok_or_else(|| invalid("Script lease lacks its original task"))?;
        crate::supervisor::program_store::verify_owned_assignment(self.attempt, task)?;
        if crate::supervisor::control::pending(
            &crate::supervisor::program_store::cancel_path(&self.attempt.job_directory, request.id),
            request,
        )?
        .is_some()
        {
            return Err(invalid("Script worker seal was revoked before staging"));
        }
        Ok(())
    }

    pub(crate) fn validate_staging(
        &self,
        config: &crate::NativeExecutionConfig,
        request: &AttemptRequest,
        graph: &GraphExecutionRequest,
        job: runmat_execution::JobId,
        attachments: Option<&crate::supervisor::ExplicitGraphTaskHooks>,
    ) -> NativeExecutionResult<()> {
        if self.lease.job_id() != Some(job) {
            return Err(invalid("Script staging differs from its lease-owned job"));
        }
        self.validate(config, request, graph)?;
        if let Some(attachments) = attachments {
            attachments.require_data_only().map_err(invalid)?;
        }
        self.lease.validate_graph_hook_capture(attachments)
    }
}

fn graph_digest(graph: &GraphExecutionRequest) -> NativeExecutionResult<Digest> {
    crate::metadata_identity::json_digest(
        b"runmat-retained-script-projection-v15\0",
        graph,
        runmat_execution::resource::MAX_GRAPH_PROGRAM_WIRE_BYTES,
    )
}

fn invalid(message: impl Into<String>) -> NativeExecutionError {
    NativeExecutionError::Protocol(message.into())
}
