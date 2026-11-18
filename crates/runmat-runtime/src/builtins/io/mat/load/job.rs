//! Typed job dispatch shares the ordinary load invocation/output owner.
use super::*;
use crate::execution::ExecutionServiceError;
use runmat_execution::ExecutionHandleState;

pub(super) async fn load(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
    requested: Option<usize>,
) -> BuiltinResult<RootedValue> {
    if args.len() != 1 {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:load:UnsupportedJobSelection",
            "named job variable, wildcard and regular-expression selection are not implemented",
        ));
    }
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:load:JobAuthorityUnavailable",
            "job load requires its issuing Runtime",
        )
    })?;
    let Value::Job(handle) = args.first().expect("job dispatch") else {
        unreachable!()
    };
    let failure = |error: ExecutionServiceError| error.into_runtime_error_in_context(Some(runtime));
    // Validate original receipt authority before a state query or caller write.
    let mut named = runtime
        .execution()
        .poll_named_job_in_context(handle, runtime)
        .map_err(failure)?;
    let state = runtime
        .execution()
        .inspect_job_in_context(handle, runtime)
        .map_err(failure)?
        .await
        .map_err(failure)?
        .state;
    if matches!(
        state,
        ExecutionHandleState::Deferred
            | ExecutionHandleState::Queued
            | ExecutionHandleState::Running
    ) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:load:JobNotFinished",
            "wait for the batch job to finish before loading its workspace",
        ));
    }
    // Terminal publication can still be draining its original console cursor.
    // Reuse that waiter only after establishing terminal scheduler state.
    while named.is_none() {
        let value = Value::Job(handle.clone());
        let pending = runtime
            .execution()
            .wait_pending(&value, runtime)
            .map_err(failure)?
            .ok_or_else(|| failure(ExecutionServiceError::UnknownHandle))?;
        pending.await.map_err(failure)?;
        named = runtime
            .execution()
            .poll_named_job_in_context(handle, runtime)
            .map_err(failure)?;
    }
    let named = named.expect("terminal named result");
    if requested != Some(0) {
        return named.first_output_in_context(runtime);
    }
    let service = runtime
        .service_ports()
        .require_workspace("load job current workspace")
        .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
    let identity = service
        .capture_workspace_completion_identity_with_context(runtime)?
        .ok_or_else(|| {
            crate::runtime_error::semantic_error(
                "RunMat:load:WorkspaceUnavailable",
                "current caller has no exact whole-workspace completion authority",
            )
        })?;
    named.apply_to_completion_in_context(runtime, service.as_ref(), identity)?;
    RootedValue::new(Value::output_list(Vec::new())).map_err(failure)
}
