use runmat_execution::value::ValuePayload;
use runmat_execution::PoolHandle;
use runmat_execution_artifact::{ExecutableForm, ProgramExecutionRequest, ProgramTarget};
use runmat_test::result::{ObservedTestAssignment, ParallelTestAssignment, TestEvidenceOptions};
use runmat_test_runner::worker::RunSubmission;
use serde::{Deserialize, Serialize};

use super::class_group::{check_local_assignment, validate_receipt_size};
use super::workload::{decode_receipt, encode_receipt, test_program_request, TestArtifactContract};

const VERSION: u16 = 1;
const ARTIFACT: TestArtifactContract = TestArtifactContract {
    mode: "observed_test_assignment",
    entrypoint: "observed_test_assignment",
    profile: "observed-native-test-assignment-v1",
    form: ExecutableForm::ObservedTestAssignmentV1,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedTestWorkload {
    schema_version: u16,
    pub submission: RunSubmission,
    pub assignment: ParallelTestAssignment,
    pub options: TestEvidenceOptions,
    pool: PoolHandle,
}

impl ObservedTestWorkload {
    pub fn new(
        submission: RunSubmission,
        assignment: ParallelTestAssignment,
        options: TestEvidenceOptions,
        pool: PoolHandle,
    ) -> Self {
        Self {
            schema_version: VERSION,
            submission,
            assignment,
            options,
            pool,
        }
    }

    fn validate(&self) -> Result<(), String> {
        self.options.validate()?;
        self.submission
            .snapshot
            .validate()
            .map_err(|error| error.to_string())?;
        runmat_test::plan::validate_plan(&self.submission.plan)
            .map_err(|error| error.to_string())?;
        self.assignment.validate(&self.submission.plan)?;
        if self.schema_version != VERSION
            || self.submission.plan.program_revision != self.submission.snapshot.program_revision
        {
            return Err("test evidence does not belong to the exact frozen program".into());
        }
        Ok(())
    }

    pub fn program_request(&self) -> Result<ProgramExecutionRequest, String> {
        self.validate()?;
        test_program_request(
            self,
            &self.submission.plan.program_revision,
            runmat_types::InteropManifest::empty(),
            None,
            ARTIFACT,
        )
    }

    pub fn from_assigned_program(request: &ProgramExecutionRequest) -> Result<Self, String> {
        request.validate().map_err(|error| error.to_string())?;
        if request.artifact.form != ARTIFACT.form
            || request.recipe.execution_mode != ARTIFACT.mode
            || request.recipe.target != ProgramTarget::portable(ARTIFACT.profile)
            || request.recipe.foreign_policy.is_some()
            || request.recipe.interop != runmat_types::InteropManifest::empty()
            || !request.recipe.accelerators.is_empty()
            || !request.environment.entries().is_empty()
            || request.console.is_some()
            || request.requested_outputs != 1
        {
            return Err("program request is not an observed native test assignment".into());
        }
        let selected: Self = serde_json::from_slice(&request.artifact.executable_bytes)
            .map_err(|error| error.to_string())?;
        selected.validate()?;
        check_local_assignment(&selected.pool, request)?;
        if selected.submission.plan.program_revision != request.recipe.program_revision {
            return Err("test assignment and recipe have different frozen revisions".into());
        }
        Ok(selected)
    }
}

pub fn encode_observed_execution(
    evidence: &ObservedTestAssignment,
) -> Result<ValuePayload, String> {
    let receipt = encode_receipt(evidence)?;
    validate_receipt_size(&receipt)?;
    Ok(receipt)
}

pub fn decode_observed_execution(receipt: &ValuePayload) -> Result<ObservedTestAssignment, String> {
    validate_receipt_size(receipt)?;
    decode_receipt(receipt)
}
