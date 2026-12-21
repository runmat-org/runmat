//! Bind an original caller grant to the existing authenticated Graph projection.
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{identity::ArtifactId, resource::Capability};
use runmat_execution_artifact::GraphExecutionRequest;
use runmat_execution_runner::TaskSubmission;

/// Backend requirements added while constructing a submission, before admission.
/// Original admitted grants are validated below, never expanded in place.
pub(crate) fn required_capabilities(
    schema_version: u16,
) -> NativeExecutionResult<std::collections::BTreeSet<Capability>> {
    local_capabilities(schema_version, false)
}

pub(crate) fn local_capabilities(
    schema_version: u16,
    threaded: bool,
) -> NativeExecutionResult<std::collections::BTreeSet<Capability>> {
    let schema = runmat_execution::value::GraphRequiredSchema::from_version(schema_version)
        .ok_or_else(|| invalid("unsupported Graph schema"))?;
    let mut capabilities = std::collections::BTreeSet::new();
    if threaded {
        capabilities.insert(runmat_execution_runner::scheduler::local_thread_slot());
    } else {
        capabilities.insert(Capability::ProcessIsolation);
    }
    if let Some(capability) = schema.required_capability() {
        capabilities.insert(capability);
    }
    Ok(capabilities)
}

pub(crate) fn primary_artifact(request: &GraphExecutionRequest) -> ArtifactId {
    ArtifactId::derive(&[request.artifact.id.0.bytes()])
}
pub(crate) fn validate_original(
    request: &GraphExecutionRequest,
    task: &TaskSubmission,
) -> NativeExecutionResult<()> {
    validate_original_label(request, task, || {
        request.scheduler_callable().map_err(invalid)
    })
}

/// Validate retained Script metadata without treating its opaque scheduler
/// label as a callable. Execution still requires a selected host and lease.
pub(crate) fn validate_script_original(
    request: &GraphExecutionRequest,
    task: &TaskSubmission,
) -> NativeExecutionResult<()> {
    validate_original_label(request, task, || {
        Ok(request
            .validate_v15_script_target()
            .map_err(invalid)?
            .scheduler_label())
    })
}

fn validate_original_label(
    request: &GraphExecutionRequest,
    task: &TaskSubmission,
    label: impl FnOnce() -> NativeExecutionResult<runmat_execution::ProgramCallable>,
) -> NativeExecutionResult<()> {
    let original = &task.request;
    original.validate_executable().map_err(invalid)?;
    original
        .validate_invocation_reservation()
        .map_err(invalid)?;
    request
        .recipe
        .validate_resource_request(&original.resources)
        .map_err(invalid)?;
    let callable = label()?;
    let host = request
        .execution_host_requirement(original.host.permitted_trust_tiers.clone())
        .map_err(invalid)?;
    if original.program_artifact_id() != Some(primary_artifact(request))
        || original.callable.program != callable
        || original.host != host
        || original.invocation_context != request.context
        || original.outputs != request.recipe.outputs
        || !original.inputs.is_empty()
        || !runmat_execution_artifact::GraphInvocationControls::matches_original(
            request.invocation_controls.as_ref(),
            &original.environment,
            original.console,
        )
    {
        return Err(invalid("original task differs from its exact Graph source, callable, context, input or output authority"));
    }
    if !original
        .resources
        .required_capabilities
        .contains(&Capability::ProcessIsolation)
    {
        return Err(invalid(
            "Graph task requires process isolation in its original grant",
        ));
    }
    let schema = runmat_execution::value::GraphRequiredSchema::from_version(request.schema_version)
        .ok_or_else(|| invalid("unsupported Graph schema"))?;
    if schema
        .required_capability()
        .is_some_and(|cap| !original.resources.required_capabilities.contains(&cap))
    {
        return Err(invalid(
            "original task omits its required Graph decoder capability",
        ));
    }
    Ok(())
}
pub(crate) fn validate_floor(
    request: &GraphExecutionRequest,
    task: &TaskSubmission,
    wire_length: u64,
) -> NativeExecutionResult<()> {
    validate_floor_with_attachments(request, task, wire_length, 0)
}

pub(crate) fn validate_floor_with_attachments(
    request: &GraphExecutionRequest,
    task: &TaskSubmission,
    wire_length: u64,
    attached_bytes: u64,
) -> NativeExecutionResult<()> {
    let wire = usize::try_from(wire_length).map_err(invalid)?;
    let memory = request
        .input_allocation_floor_bytes(wire)
        .map_err(invalid)?
        .checked_add(attached_bytes)
        .ok_or_else(|| invalid("retained Graph attachment memory size overflows"))?;
    if task.request.resources.memory_bytes < memory {
        return Err(invalid(
            "original task memory grant is below the authenticated Graph input-allocation floor",
        ));
    }
    // CPU/wall defaults are not proven input minima. Scratch is checked from
    // authenticated materialized objects separately, not from wire length.
    Ok(())
}
pub(crate) fn validate_scratch(
    admitted: &runmat_execution_artifact::ValidatedGraphExecutionRequest,
    task: &TaskSubmission,
) -> NativeExecutionResult<()> {
    materialization_with_attachments(admitted.selected_bundles(), task, 0).map(|_| ())
}
pub(crate) fn materialization_with_attachments(
    bundles: &[Option<runmat_execution_artifact::ExecutionBundle>],
    task: &TaskSubmission,
    attached_bytes: u64,
) -> NativeExecutionResult<u64> {
    // SelectedForeignMaterialization writes exactly these objects, once per
    // selected bundle, into parent-owned attempt scratch before executing.
    // This is an input floor, not an OS filesystem quota or a prediction of
    // arbitrary foreign-code writes.
    let bytes = crate::attempt_scratch::materialized_bytes(bundles)?
        .checked_add(attached_bytes)
        .ok_or_else(|| invalid("retained Graph attachment scratch size overflows"))?;
    crate::attempt_scratch::remaining_bytes(
        task.request.resources.scratch_bytes,
        bytes,
        task.request.console,
    )?;
    Ok(bytes)
}
fn invalid(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
