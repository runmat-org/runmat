//! Execution-owner metadata travels beside an unchanged original program request.
use super::ProgramExecutionRequest;
use crate::{ArtifactError, ArtifactResult};
use runmat_execution::resource::ResourceRequest;
use serde::{Deserialize, Serialize};

pub const RESERVED_PROGRAM_REQUEST_SCHEMA_VERSION: u16 = 1;

/// A portable process handoff after the scheduler has reserved this task's resources.
/// Decoding validates the handoff; it does not independently prove scheduler ownership.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReservedProgramExecutionRequest {
    schema_version: u16,
    request: ProgramExecutionRequest,
    resources: ResourceRequest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outside_code: Option<OutsideCodeGrant>,
}

/// The person allowed this one program to run Python, Java, MEX files, native libraries and
/// other programs. Only the process that starts a worker on the same computer writes it, from
/// the decision its own host gave. No task, stored program or file of a project carries it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutsideCodeGrant {
    /// The real path of the allowed project's folder.
    pub project: String,
    /// The folder in it that holds the program's function.
    pub folder: String,
}

impl ReservedProgramExecutionRequest {
    pub fn new(
        request: ProgramExecutionRequest,
        resources: ResourceRequest,
    ) -> ArtifactResult<Self> {
        let handoff = Self {
            schema_version: RESERVED_PROGRAM_REQUEST_SCHEMA_VERSION,
            request,
            resources,
            outside_code: None,
        };
        handoff.validate()?;
        Ok(handoff)
    }

    /// Lets the program, which must be one that only calculates, run outside code.
    pub fn with_outside_code(mut self, grant: OutsideCodeGrant) -> ArtifactResult<Self> {
        self.outside_code = Some(grant);
        self.validate()?;
        Ok(self)
    }

    pub fn outside_code(&self) -> Option<&OutsideCodeGrant> {
        self.outside_code.as_ref()
    }
    pub fn validate(&self) -> ArtifactResult<()> {
        if self.schema_version != RESERVED_PROGRAM_REQUEST_SCHEMA_VERSION {
            return Err(ArtifactError::Invalid(
                "unsupported reserved program handoff schema".into(),
            ));
        }
        self.request.validate_for_portable_host()?;
        if self.outside_code.is_some()
            && self.request.controls.session != runmat_execution::InvocationSession::Computation
        {
            return Err(ArtifactError::Invalid(
                "only a program that calculates takes a permission for outside code".into(),
            ));
        }
        self.resources
            .validate()
            .map_err(|error| ArtifactError::Invalid(error.to_string()))
    }
    pub fn request(&self) -> &ProgramExecutionRequest {
        &self.request
    }
    pub fn resources(&self) -> &ResourceRequest {
        &self.resources
    }
    pub fn into_parts(self) -> (ProgramExecutionRequest, ResourceRequest) {
        (self.request, self.resources)
    }
}
