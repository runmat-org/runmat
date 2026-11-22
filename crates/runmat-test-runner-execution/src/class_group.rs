use runmat_execution::value::{InlineValue, ValuePayload};
use runmat_execution_artifact::{ExecutableForm, ProgramExecutionRequest, ProgramTarget};
use runmat_test::descriptor::ProcedureKind;
use runmat_test::identity::FixtureGroupId;
use runmat_test::result::ClassGroupExecution;
use runmat_test_runner::worker::RunSubmission;
use serde::{Deserialize, Serialize};

use super::workload::{decode_receipt, encode_receipt, test_program_request, TestArtifactContract};

pub const TEST_CLASS_GROUP_EXECUTION_MODE: &str = "test_class_group";
pub const TEST_CLASS_GROUP_TARGET_PROFILE: &str = "portable-test-class-group-v1";
const SCHEMA_VERSION: u16 = 1;
const ARTIFACT: TestArtifactContract = TestArtifactContract {
    mode: TEST_CLASS_GROUP_EXECUTION_MODE,
    entrypoint: "test_class_group",
    profile: TEST_CLASS_GROUP_TARGET_PROFILE,
    form: ExecutableForm::TestClassGroupV1,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestClassGroupWorkload {
    pub schema_version: u16,
    pub submission: RunSubmission,
    pub group_id: FixtureGroupId,
    pub attempt: u32,
    pub pool: runmat_execution::PoolHandle,
}

impl TestClassGroupWorkload {
    pub fn new(
        submission: RunSubmission,
        group_id: FixtureGroupId,
        attempt: u32,
        pool: runmat_execution::PoolHandle,
    ) -> Result<Self, String> {
        let workload = Self {
            schema_version: SCHEMA_VERSION,
            submission,
            group_id,
            attempt,
            pool,
        };
        workload.validate()?;
        Ok(workload)
    }

    pub fn check_worker_assignment(&self, request: &ProgramExecutionRequest) -> Result<(), String> {
        check_local_assignment(&self.pool, request)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.submission
            .snapshot
            .validate()
            .map_err(|error| error.to_string())?;
        let plan = &self.submission.plan;
        runmat_test::plan::validate_plan(plan).map_err(|error| error.to_string())?;
        let group = plan
            .suites
            .iter()
            .flat_map(|suite| &suite.fixture_groups)
            .find(|group| group.id == self.group_id)
            .ok_or("class activation is absent from the selected test plan")?;
        if self.schema_version != SCHEMA_VERSION
            || self.attempt == 0
            || plan.program_revision != self.submission.snapshot.program_revision
            || !group.requires_class_owned_attempt()
            || group
                .tests
                .iter()
                .any(|test| test.procedure.kind != ProcedureKind::Method)
        {
            return Err("class activation does not belong to its exact frozen submission".into());
        }
        group
            .require_executable_fixtures()
            .map_err(|error| error.to_string())
    }

    /// The selected local pool accepts self-contained frozen sources. A
    /// remote/project-backed adapter must provide its own authenticated
    /// handoff before enabling its route.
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

    pub fn from_program_request(request: &ProgramExecutionRequest) -> Result<Self, String> {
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
            return Err("program request is not a selected class fixture activation".into());
        }
        let workload: Self = serde_json::from_slice(&request.artifact.executable_bytes)
            .map_err(|error| error.to_string())?;
        workload.validate()?;
        if workload.submission.plan.program_revision != request.recipe.program_revision {
            return Err("test class workload and program recipe revisions differ".into());
        }
        Ok(workload)
    }
}

pub fn encode_class_group_execution(
    execution: &ClassGroupExecution,
) -> Result<ValuePayload, String> {
    let receipt = encode_receipt(execution)?;
    validate_receipt_size(&receipt)?;
    Ok(receipt)
}

pub fn decode_class_group_execution(value: &ValuePayload) -> Result<ClassGroupExecution, String> {
    validate_receipt_size(value)?;
    decode_receipt(value)
}

pub(super) fn validate_receipt_size(value: &ValuePayload) -> Result<(), String> {
    if let ValuePayload::Inline(inline) = value {
        if let InlineValue::Dense(bytes) = inline.as_ref() {
            if bytes.little_endian_data.len()
                <= runmat_test::protocol::ProtocolLimits::default().max_message_bytes as usize
            {
                return Ok(());
            }
        }
    }
    Err("test result is not a bounded inline receipt".into())
}

pub(super) fn check_local_assignment(
    pool: &runmat_execution::PoolHandle,
    request: &ProgramExecutionRequest,
) -> Result<(), String> {
    let assignment = request
        .assignment
        .as_ref()
        .ok_or("selected test work requires an assigned process from the original pool")?;
    if request.job_id.is_some()
        || assignment.scope_id != pool.scope_id
        || assignment.pool_id != pool.id
        || assignment.backend != runmat_execution::PoolBackend::LocalProcesses
    {
        return Err("selected test work requires the original local process pool".into());
    }
    Ok(())
}
