use runmat_execution::value::ValuePayload;
use runmat_execution::ProgramRevision;
use runmat_execution_artifact::cache::{CacheExport, CacheImport};
use runmat_execution_artifact::object::ObjectInventoryLimits;
use runmat_execution_runner::AttemptSuccess;
use std::future::Future;

use crate::{
    import_result_publication, import_stage_evidence_observation, MeshingProgressSink,
    MeshingStageKernel, PlannedMeshingStage,
};

use super::ExactMeshingDagRunError;

#[derive(Debug, thiserror::Error)]
pub enum MeshingStageExecutionError {
    #[error("{0}")]
    Message(String),
    #[error("{0}")]
    Failure(Box<runmat_meshing_core::MeshingFailure>),
}

impl MeshingStageExecutionError {
    pub fn new(message: impl Into<String>) -> Self {
        Self::Message(message.into())
    }

    pub const fn failure(&self) -> Option<&runmat_meshing_core::MeshingFailure> {
        match self {
            Self::Message(_) => None,
            Self::Failure(failure) => Some(failure),
        }
    }
}

pub trait ExactMeshingDagExecutor: CacheImport + CacheExport {
    /// Partition tasks of one batch this executor runs at the same time. The DAG plans each
    /// partition with an equal share of the run's memory ceiling across that many tasks. The
    /// default suits executors that run a batch one stage at a time.
    fn concurrent_partitions(&self) -> u32 {
        1
    }

    fn execute_stage<'a>(
        &'a mut self,
        stage: &'a PlannedMeshingStage,
        revision: ProgramRevision,
    ) -> impl Future<Output = Result<AttemptSuccess, MeshingStageExecutionError>> + 'a;

    /// Executes an algorithmically independent canonical partition batch. Implementations may
    /// schedule the batch concurrently but must return successes in the same order as `stages`.
    /// The default preserves the serial reference behavior.
    fn execute_stages<'a>(
        &'a mut self,
        stages: &'a [PlannedMeshingStage],
        revision: ProgramRevision,
    ) -> impl Future<Output = Result<Vec<AttemptSuccess>, MeshingStageExecutionError>> + 'a {
        async move {
            let mut successes = Vec::with_capacity(stages.len());
            for stage in stages {
                successes.push(self.execute_stage(stage, revision.clone()).await?);
            }
            Ok(successes)
        }
    }
}

pub struct SerialExactMeshingExecutor<'a, S> {
    pub store: &'a mut S,
    pub kernel: &'a dyn MeshingStageKernel,
    pub cancellation: &'a dyn runmat_meshing_core::MeshingCancellationSignal,
    pub progress: &'a mut dyn MeshingProgressSink,
    pub chunk_policy: runmat_meshing_core::MeshingChunkPolicy,
    pub inventory_limits: ObjectInventoryLimits,
}

impl<S: CacheImport> CacheImport for SerialExactMeshingExecutor<'_, S> {
    fn read_verified_bounded_with_admission(
        &self,
        digest: runmat_execution::Digest,
        maximum_bytes: u64,
        admit: &mut dyn FnMut(u64) -> runmat_execution_artifact::ArtifactResult<()>,
    ) -> runmat_execution_artifact::ArtifactResult<Option<Vec<u8>>> {
        self.store
            .read_verified_bounded_with_admission(digest, maximum_bytes, admit)
    }
    fn read_verified_bounded(
        &self,
        digest: runmat_execution::Digest,
        maximum_bytes: u64,
    ) -> runmat_execution_artifact::ArtifactResult<Option<Vec<u8>>> {
        self.store.read_verified_bounded(digest, maximum_bytes)
    }
    fn read_verified(
        &self,
        digest: runmat_execution::Digest,
    ) -> runmat_execution_artifact::ArtifactResult<Option<Vec<u8>>> {
        self.store.read_verified(digest)
    }
}

impl<S: CacheExport> CacheExport for SerialExactMeshingExecutor<'_, S> {
    fn write_verified(
        &mut self,
        object: &runmat_execution_artifact::LogicalObject,
    ) -> runmat_execution_artifact::ArtifactResult<()> {
        self.store.write_verified(object)
    }
}

impl<S: CacheImport + CacheExport> ExactMeshingDagExecutor for SerialExactMeshingExecutor<'_, S> {
    async fn execute_stage<'a>(
        &'a mut self,
        stage: &'a PlannedMeshingStage,
        revision: ProgramRevision,
    ) -> Result<AttemptSuccess, MeshingStageExecutionError> {
        let invocation = stage
            .prepare_invocation(revision)
            .map_err(|error| MeshingStageExecutionError::new(error.to_string()))?;
        invocation
            .write_to(self.store)
            .map_err(|error| MeshingStageExecutionError::new(error.to_string()))?;
        crate::execute_serial_stage(
            invocation.request(),
            self.store,
            self.kernel,
            self.cancellation,
            self.progress,
            self.chunk_policy,
            self.inventory_limits,
        )
        .map(|completed| completed.attempt_success())
        .map_err(map_serial_execution_error)
    }
}

fn map_serial_execution_error(
    error: crate::MeshingSerialExecutionError,
) -> MeshingStageExecutionError {
    match error {
        crate::MeshingSerialExecutionError::Stage(failure) => {
            MeshingStageExecutionError::Failure(failure)
        }
        crate::MeshingSerialExecutionError::Bridge(error) => {
            MeshingStageExecutionError::new(error.to_string())
        }
    }
}

pub(super) struct ExecutedStage {
    pub root: runmat_execution::value::ValueRef,
    pub result_objects: Vec<runmat_execution::value::ValueRef>,
    pub evidence: runmat_meshing_core::MeshingStageEvidence,
}

pub(super) async fn execute_planned_stage<E: ExactMeshingDagExecutor>(
    executor: &mut E,
    stage: &PlannedMeshingStage,
    revision: ProgramRevision,
    limits: ObjectInventoryLimits,
) -> Result<ExecutedStage, ExactMeshingDagRunError> {
    let success = executor.execute_stage(stage, revision).await?;
    admit_stage_success(executor, stage, success, limits)
}

pub(super) fn admit_stage_success<E: ExactMeshingDagExecutor>(
    executor: &E,
    stage: &PlannedMeshingStage,
    success: AttemptSuccess,
    limits: ObjectInventoryLimits,
) -> Result<ExecutedStage, ExactMeshingDagRunError> {
    let Some((outputs, result_objects)) = success.into_values() else {
        return Err(crate::MeshingExecutionError::Invalid(
            "meshing stage executor must return a value result".into(),
        )
        .into());
    };
    let [ValuePayload::Object(root)] = outputs.as_slice() else {
        return Err(crate::MeshingExecutionError::Invalid(
            "meshing stage executor must return one externalized root".into(),
        )
        .into());
    };
    let root = root.as_ref().clone();
    let publication = import_result_publication(
        executor,
        &root,
        stage.host().artifact_access.clone(),
        limits,
    )?;
    if result_objects.len() != publication.result_objects().len() + 1
        || !publication
            .result_objects()
            .iter()
            .all(|reference| result_objects.contains(reference))
    {
        return Err(crate::MeshingExecutionError::Identity(
            "meshing stage result inventory contains missing or unrelated objects",
        )
        .into());
    }
    let evidence =
        import_stage_evidence_observation(executor, stage.host(), &result_objects, limits)?;
    Ok(ExecutedStage {
        root,
        result_objects,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_executor_preserves_typed_stage_failures() {
        let failure = runmat_meshing_core::MeshingFailure {
            schema_version: runmat_meshing_core::MESHING_FAILURE_SCHEMA_VERSION,
            category: runmat_meshing_core::MeshingFailureCategory::InvalidGeometry,
            stage: runmat_meshing_core::MeshingStageKind::SurfaceMesh,
            operation: runmat_meshing_core::MeshingOperation::TriangulateSurface,
            entity_ids: Vec::new(),
            witnesses: Vec::new(),
            request_values: Vec::new(),
            achieved_values: Vec::new(),
            accounting_error: None,
            remediation: "repair the exact boundary".into(),
        };

        let error = map_serial_execution_error(crate::MeshingSerialExecutionError::Stage(
            Box::new(failure.clone()),
        ));

        assert_eq!(error.failure(), Some(&failure));
    }
}
