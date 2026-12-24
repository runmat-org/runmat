use runmat_execution::value::{DenseValue, ElementType, InlineValue, ValuePayload};
use runmat_execution::OutputContract;
use runmat_execution_artifact::{
    ExecutableForm, ProgramArtifact, ProgramBuildRecipe, ProgramExecutionRequest,
    PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
};
use runmat_test::identity::TestId;
use runmat_test_runner::worker::{RunSubmission, WorkerExecution};
use serde::{Deserialize, Serialize};

pub const TEST_ATTEMPT_EXECUTION_MODE: &str = "test";
pub const TEST_ATTEMPT_TARGET_PROFILE: &str = "portable-test-attempt-v1";
const TEST_ATTEMPT_SCHEMA_V1: u16 = 1;

pub(super) struct TestArtifactContract {
    pub mode: &'static str,
    pub entrypoint: &'static str,
    pub profile: &'static str,
    pub form: ExecutableForm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestAttemptWorkload {
    pub schema_version: u16,
    pub submission: RunSubmission,
    pub test_id: TestId,
    pub attempt: u32,
}

impl TestAttemptWorkload {
    pub fn new(submission: RunSubmission, test_id: TestId, attempt: u32) -> Result<Self, String> {
        let workload = Self {
            schema_version: TEST_ATTEMPT_SCHEMA_V1,
            submission,
            test_id,
            attempt,
        };
        workload.validate()?;
        Ok(workload)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.submission
            .snapshot
            .validate()
            .map_err(|error| error.to_string())?;
        if self.schema_version != TEST_ATTEMPT_SCHEMA_V1
            || self.attempt == 0
            || self.submission.plan.program_revision != self.submission.snapshot.program_revision
            || !self
                .submission
                .plan
                .tests()
                .any(|test| test.id == self.test_id)
        {
            return Err("test attempt does not belong to its exact frozen submission".into());
        }
        Ok(())
    }

    pub fn program_request(
        &self,
        interop: runmat_types::InteropManifest,
    ) -> Result<ProgramExecutionRequest, String> {
        self.program_request_with_policy(interop, None)
    }

    /// Bind a policy descriptor captured by the submitter before a remote
    /// test attempt is materialized. The caller must place its exact object
    /// in the authenticated bundle beside this request.
    pub fn program_request_with_policy(
        &self,
        interop: runmat_types::InteropManifest,
        foreign_policy: Option<runmat_execution_artifact::ObjectDescriptor>,
    ) -> Result<ProgramExecutionRequest, String> {
        self.validate()?;
        test_program_request(
            self,
            &self.submission.plan.program_revision,
            interop,
            foreign_policy,
            TestArtifactContract {
                mode: TEST_ATTEMPT_EXECUTION_MODE,
                entrypoint: "test_attempt",
                profile: TEST_ATTEMPT_TARGET_PROFILE,
                form: ExecutableForm::TestAttemptV1,
            },
        )
    }

    pub fn from_program_request(request: &ProgramExecutionRequest) -> Result<Self, String> {
        request.validate().map_err(|error| error.to_string())?;
        if request.artifact.form != ExecutableForm::TestAttemptV1
            || request.recipe.execution_mode != TEST_ATTEMPT_EXECUTION_MODE
            || request.recipe.target
                != runmat_execution_artifact::ProgramTarget::portable(TEST_ATTEMPT_TARGET_PROFILE)
        {
            return Err("program request is not a test attempt".into());
        }
        let workload: Self = serde_json::from_slice(&request.artifact.executable_bytes)
            .map_err(|error| error.to_string())?;
        workload.validate()?;
        if workload.submission.plan.program_revision != request.recipe.program_revision {
            return Err("test workload and program recipe revisions differ".into());
        }
        Ok(workload)
    }
}

pub(super) fn test_program_request(
    workload: &impl Serialize,
    revision: &runmat_execution::ProgramRevision,
    interop: runmat_types::InteropManifest,
    foreign_policy: Option<runmat_execution_artifact::ObjectDescriptor>,
    contract: TestArtifactContract,
) -> Result<ProgramExecutionRequest, String> {
    let recipe = ProgramBuildRecipe {
        schema_version: runmat_execution_artifact::PROGRAM_BUILD_RECIPE_SCHEMA_VERSION,
        program_revision: revision.clone(),
        entrypoint: contract.entrypoint.into(),
        outputs: OutputContract {
            requested_outputs: 1,
            owned_work: None,
        },
        execution_mode: contract.mode.into(),
        target: runmat_execution_artifact::ProgramTarget::portable(contract.profile),
        interop,
        foreign_policy,
        accelerators: Vec::new(),
        features: Default::default(),
        compile_options: Default::default(),
        source_objects: Vec::new(),
        expected_artifact_id: None,
    };
    let bytes = serde_json::to_vec(workload).map_err(|error| error.to_string())?;
    let artifact = ProgramArtifact::materialize(&recipe, contract.form, bytes)
        .map_err(|error| error.to_string())?;
    let request = ProgramExecutionRequest {
        controls: runmat_execution::ProgramInvocationControls::full(),
        console: None,
        environment: runmat_execution::EnvironmentSnapshot::default(),
        schema_version: PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
        recipe,
        artifact,
        callable: runmat_execution::ProgramCallable::semantic(
            runmat_execution::ProgramFunctionId(0),
            None,
        ),
        context: runmat_execution::ProgramInvocationContext::Direct,
        assignment: None,
        job_id: None,
        arguments: Vec::new(),
        requested_outputs: 1,
    };
    request.validate().map_err(|error| error.to_string())?;
    Ok(request)
}

pub fn encode_execution(execution: &WorkerExecution) -> Result<ValuePayload, String> {
    encode_receipt(execution)
}

pub(super) fn encode_receipt(execution: &impl Serialize) -> Result<ValuePayload, String> {
    let bytes = serde_json::to_vec(execution).map_err(|error| error.to_string())?;
    Ok(ValuePayload::Inline(Box::new(InlineValue::Dense(
        DenseValue {
            element_type: ElementType::U8,
            shape: vec![bytes.len() as u64],
            little_endian_data: bytes,
        },
    ))))
}

pub fn decode_execution(value: &ValuePayload) -> Result<WorkerExecution, String> {
    decode_receipt(value)
}

pub(super) fn decode_receipt<T: serde::de::DeserializeOwned>(
    value: &ValuePayload,
) -> Result<T, String> {
    let ValuePayload::Inline(value) = value else {
        return Err("test execution result must be inline".into());
    };
    let InlineValue::Dense(value) = value.as_ref() else {
        return Err("test execution result must be an encoded byte vector".into());
    };
    if value.element_type != ElementType::U8
        || value.shape != [value.little_endian_data.len() as u64]
    {
        return Err("test execution result byte-vector shape is invalid".into());
    }
    serde_json::from_slice(&value.little_endian_data).map_err(|error| error.to_string())
}
