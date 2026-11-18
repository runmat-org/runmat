//! Typed job dispatch shares the ordinary load invocation/output owner.
use super::*;
use crate::execution::ExecutionServiceError;
use runmat_execution::ExecutionHandleState;

pub(super) async fn load(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
    requested: Option<usize>,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:load:JobAuthorityUnavailable",
            "job load requires its issuing Runtime",
        )
    })?;
    let Value::Job(handle) = args.first().expect("job dispatch") else {
        unreachable!()
    };
    let mut names = Vec::new();
    if args.len() > 1 {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "load",
            "named job selection control storage requires unrestricted workspace",
        )?;
        names.reserve(args.len() - 1);
        for selector in args.iter().skip(1) {
            let name = controls::value_to_string_scalar(selector)?.ok_or_else(|| {
                load_error_with(
                    &LOAD_ERROR_INVALID_ARGUMENT,
                    "load: job variable names must be character vectors or string scalars",
                )
            })?;
            if name.starts_with('-') || name.contains('*') {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:load:UnsupportedJobSelection",
                    "job wildcard and regular-expression selection are not implemented",
                ));
            }
            names.push(name);
        }
    }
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
    named.check_context(runtime)?;
    if !names.is_empty() {
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "load",
            "named job selection control storage requires unrestricted workspace",
        )?;
        let mut selection = NamedSelection(Vec::with_capacity(names.len()));
        controls::for_selected_names(
            &names,
            |name| named.get(name),
            |name, value| {
                if !selection.0.iter().any(|(existing, _)| *existing == name) {
                    selection.0.push((name, value));
                }
            },
            "job workspace",
        )?;
        if requested != Some(0) {
            let mut output = runmat_value::UnboundedStructValueBuilder::new();
            for (name, value) in &selection.0 {
                output.fields.insert((*name).to_owned(), (*value).clone());
            }
            named.check_context(runtime)?;
            return RootedValue::new(Value::Struct(output.finish())).map_err(failure);
        }
        let service = runtime
            .service_ports()
            .require_workspace("load selected job variables")
            .map_err(crate::context::RuntimeCapabilityError::into_runtime_error)?;
        let identity = service
            .capture_workspace_completion_identity_with_context(runtime)?
            .ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    "RunMat:load:WorkspaceUnavailable",
                    "current caller has no exact whole-workspace completion authority",
                )
            })?;
        named.check_context(runtime)?;
        service.apply_workspace_completion_with_context(runtime, identity, &selection)?;
        return RootedValue::new(Value::output_list(Vec::new())).map_err(failure);
    }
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

/// Borrows the already-rooted receipt for one complete selection/transaction.
/// Missing names are checked before any caller write; no selected Value store
/// or independent root forest is manufactured for statement form.
struct NamedSelection<'a>(Vec<(&'a str, &'a Value)>);

impl crate::workspace::WorkspaceCompletionSource for NamedSelection<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn action(&self, index: usize) -> Option<crate::workspace::WorkspaceCompletionAction<'_>> {
        let (name, value) = self.0.get(index)?;
        Some(crate::workspace::WorkspaceCompletionAction::AssignLocal {
            name,
            value: crate::workspace::WorkspaceCompletionValue::Borrowed(value),
        })
    }
}
