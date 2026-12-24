use serde::{Deserialize, Serialize};

mod assignment;
mod callable;
mod failure;
mod parallel;
mod owned_builtin;
mod search_path_hooks;
pub use search_path_hooks::{
    SearchPathTaskHook, MAX_SEARCH_PATH_TASK_HOOK_BYTES, SEARCH_PATH_TASK_HOOK_FILES,
};

pub use assignment::ProgramExecutionAssignment;
pub use callable::ProgramCallable;
pub use failure::{
    ProgramCallFrame, ProgramDetachedDiagnosticSource, ProgramRuntimeFailure, ProgramSourceSpan,
};
pub use owned_builtin::{
    OwnedBuiltinBinding, OwnedBuiltinDenseOutputContract, OwnedBuiltinResponseContract,
    OwnedBuiltinWorkRequest, OwnedBuiltinWorkResponse, OWNED_BUILTIN_FAILURE_WIRE_BYTES,
    OWNED_BUILTIN_MAX_RESPONSE_WIRE_BYTES, OWNED_BUILTIN_VALUE_LIMITS,
    OWNED_BUILTIN_WORK_SCHEMA_VERSION,
};
pub use parallel::{
    deterministic_iteration_seed, ParallelChunk, ParallelRandomStream, ParallelRandomnessContext,
    ParallelTaskContext, ParallelTaskGraph, ProgramInvocationContext, RUNMAT_MT_DEFAULT_SEED,
};

pub const TASK_REQUEST_SCHEMA_VERSION: u16 = crate::schema::EXECUTION_SCHEMA_V2;

use crate::handle::OutputContract;
use crate::identity::{ArtifactId, Digest, ExecutionScopeId, PoolId, TaskId};
use crate::resource::ResourceRequest;
use crate::value::ValuePayload;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Callable {
    pub owner_identity: String,
    pub program: ProgramCallable,
}

impl Callable {
    /// Builds scheduler metadata from the exact callable admitted by the
    /// program worker. The scheduler may display and hash this metadata, but
    /// the typed [`ProgramCallable`] remains execution authority.
    pub fn for_program(owner_identity: impl Into<String>, callable: &ProgramCallable) -> Self {
        Self {
            owner_identity: owner_identity.into(),
            program: callable.clone(),
        }
    }

    pub fn identifies_program(&self, callable: &ProgramCallable) -> bool {
        self.program == *callable
    }

    pub fn qualified_name(&self) -> String {
        self.program.display_name()
    }

    pub fn entrypoint_digest(&self) -> crate::Digest {
        self.program.identity_digest()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryPolicy {
    Never,
    IdempotentInfrastructure,
    ExplicitlyIdempotent { max_attempts: u16 },
    TestPolicy { max_attempts: u16 },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "identity",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum TaskExecutableIdentity {
    ProgramArtifact(ArtifactId),
    /// Exact digest of an admitted canonical binding and catalog revision.
    OwnedBuiltin(Digest),
    /// Opaque local partition-plan fingerprint. The live range authority
    /// and native Arrow outputs are never portable scheduler values.
    SelectedLocalParquet(Digest),
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskRequest {
    pub schema_version: u16,
    pub id: TaskId,
    pub scope_id: ExecutionScopeId,
    pub pool_id: PoolId,
    pub executable: TaskExecutableIdentity,
    pub callable: Callable,
    /// Compiler-derived runtime, target, interop, stack, and trust contract.
    /// Scheduling must satisfy it before an attempt receives resources.
    pub host: crate::host::ExecutionHostRequirement,
    /// Typed per-task invocation metadata. This is separate from the immutable
    /// program artifact so retries and parallel chunks can share one compiled
    /// product without aliasing their execution context.
    #[serde(default)]
    pub invocation_context: ProgramInvocationContext,
    pub inputs: Vec<ValuePayload>,
    pub environment: crate::EnvironmentSnapshot,
    #[serde(deserialize_with = "crate::console::deserialize_controls")]
    pub console: Option<crate::console::ConsoleLimits>,
    pub outputs: OutputContract,
    pub resources: ResourceRequest,
    pub retry: RetryPolicy,
    pub deadline_unix_millis: Option<u64>,
    /// Per-task worker session controls (MATLAB cluster `NumThreads`).
    #[serde(default, skip_serializing_if = "ProgramInvocationControls::is_empty")]
    pub controls: ProgramInvocationControls,
}

/// Session controls a worker applies before it runs one portable invocation.
/// They travel with the task, never with the shared compiled artifact.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramInvocationControls {
    /// Computational threads the worker session starts with (MATLAB cluster
    /// `NumThreads`). `None` keeps the worker's automatic selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_threads: Option<u32>,
    /// The session the program runs in. Every request that is to run states it.
    #[serde(default, skip_serializing_if = "InvocationSession::is_unstated")]
    pub session: InvocationSession,
}

/// The session a worker opens for a program.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InvocationSession {
    /// The request names no session. Its record can be read, and no worker runs it.
    #[default]
    #[serde(skip)]
    Unstated,
    /// A session with everything the worker's host offers.
    Full,
    /// A session that calculates and has no other effect on the machine.
    Computation,
}

impl InvocationSession {
    pub const fn is_unstated(&self) -> bool {
        matches!(self, Self::Unstated)
    }

    /// The session to open, or the refusal of a request that names none.
    pub fn stated(self) -> Result<Self, crate::ContractError> {
        if self.is_unstated() {
            return Err(crate::ContractError::invalid(
                "invocation controls",
                "the request doesn't say which session its program runs in; send it again from the same RunMat version as this worker",
            ));
        }
        Ok(self)
    }
}

impl ProgramInvocationControls {
    /// The controls of a program that runs in the host's full session.
    pub const fn full() -> Self {
        Self {
            num_threads: None,
            session: InvocationSession::Full,
        }
    }

    /// The controls of a program that only calculates.
    pub const fn computation() -> Self {
        Self {
            num_threads: None,
            session: InvocationSession::Computation,
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.num_threads.is_none() && self.session.is_unstated()
    }

    pub fn validate(&self) -> Result<(), crate::ContractError> {
        if self.num_threads == Some(0) {
            return Err(crate::ContractError::invalid(
                "invocation controls",
                "NumThreads must be positive",
            ));
        }
        Ok(())
    }
}

impl TaskRequest {
    /// Admit the original context component. Whole execution storage remains separate.
    pub fn validate_invocation_reservation(&self) -> Result<(), crate::ContractError> {
        self.controls.validate()?;
        let minimum = crate::console::invocation_memory_bytes(&self.environment, self.console)?;
        let console = self
            .console
            .map(|limits| limits.storage_profile())
            .transpose()?;
        if minimum > self.resources.memory_bytes {
            return Err(crate::ContractError::invalid(
                "invocation context",
                "exceeds task memory reservation",
            ));
        }
        if console
            .is_some_and(|profile| profile.max_encoded_bytes > self.resources.max_artifact_bytes)
        {
            return Err(crate::ContractError::invalid(
                "invocation console",
                "exceeds task artifact reservation",
            ));
        }
        Ok(())
    }

    pub fn validate_executable(&self) -> Result<(), crate::ContractError> {
        if self.schema_version != TASK_REQUEST_SCHEMA_VERSION {
            return Err(crate::ContractError::invalid(
                "task request",
                "unsupported executable-work schema",
            ));
        }
        if matches!(
            &self.executable,
            TaskExecutableIdentity::SelectedLocalParquet(_)
        ) && (self.callable.owner_identity != "selected-local-parquet"
            || !matches!(&self.callable.program, ProgramCallable::Builtin { name } if name.0 == "readall")
            || !matches!(self.invocation_context, ProgramInvocationContext::Direct)
            || !self.inputs.is_empty()
            || !self.environment.entries().is_empty()
            || self.console.is_some()
            || self.outputs.requested_outputs != 0
            || !self.resources.accelerators.is_empty()
            || !self
                .resources
                .required_capabilities
                .contains(&crate::resource::Capability::ProcessIsolation)
            || self.retry != RetryPolicy::Never)
        {
            return Err(crate::ContractError::invalid(
                "selected local Parquet task",
                "the attempt has portable data, unsupported controls, or retry authority",
            ));
        }
        if matches!(&self.executable, TaskExecutableIdentity::OwnedBuiltin(_))
            && (!matches!(&self.callable.program, ProgramCallable::Builtin { .. })
                || self.outputs.owned_work.is_none())
        {
            return Err(crate::ContractError::invalid(
                "task request",
                "owned builtin identity lacks its exact callable or output contract",
            ));
        }
        if !matches!(&self.executable, TaskExecutableIdentity::OwnedBuiltin(_))
            && self.outputs.owned_work.is_some()
        {
            return Err(crate::ContractError::invalid(
                "task request",
                "program artifact cannot carry an owned builtin output contract",
            ));
        }
        if let Some(contract) = &self.outputs.owned_work {
            contract.validate(self.outputs.requested_outputs)?;
        }
        Ok(())
    }

    pub fn program_artifact_id(&self) -> Option<ArtifactId> {
        match &self.executable {
            TaskExecutableIdentity::ProgramArtifact(id) => Some(*id),
            TaskExecutableIdentity::OwnedBuiltin(_)
            | TaskExecutableIdentity::SelectedLocalParquet(_) => None,
        }
    }
}

#[cfg(test)]
mod console_tests;
