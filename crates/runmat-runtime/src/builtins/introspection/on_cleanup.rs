//! MATLAB-compatible `onCleanup` handle object.
pub(crate) mod lifecycle;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
#[cfg(test)]
use once_cell::sync::Lazy;
use runmat_builtins::{
    BuiltinErrorDescriptor, CANCEL_DESCRIPTOR, CANCEL_ERROR_EXECUTION_SERVICE,
    CANCEL_ERROR_OUTPUTS, CANCEL_ERROR_RUNTIME_CONTEXT, ON_CLEANUP_DELETE_DESCRIPTOR,
    ON_CLEANUP_DELETE_ERROR_OUTPUTS, ON_CLEANUP_ERROR_GC, ON_CLEANUP_ERROR_HOST,
    ON_CLEANUP_ERROR_INVALID_CALLBACK, ON_CLEANUP_ERROR_INVALID_OBJECT,
};
use runmat_macros::runtime_builtin;
use runmat_types::MemberAccess;
#[cfg(test)]
use runmat_value::ObjectInstance;
use runmat_value::{HandleRef, Value};
use std::collections::HashMap;
#[cfg(test)]
use std::sync::Mutex;

pub(crate) const ON_CLEANUP_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("onCleanup");
const CALLBACK_PROPERTY: &str = "__oncleanup_callback";
const ACTIVE_PROPERTY: &str = "__oncleanup_active";
#[cfg(test)]
pub(crate) static ON_CLEANUP_TEST_LOCK: Lazy<Mutex<()>> = Lazy::new(|| Mutex::new(()));

fn operation_error(mut error: RuntimeError) -> RuntimeError {
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

#[runtime_builtin(
    name = "onCleanup",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::on_cleanup"
)]
pub(crate) async fn on_cleanup_builtin(callback: Value) -> BuiltinResult<RootedValue> {
    let callback = canonicalize_cleanup_callback(callback)?;
    let registry = crate::context::legacy::active()
        .and_then(|runtime| runtime.cleanup_registry())
        .ok_or_else(|| on_cleanup_error(&ON_CLEANUP_ERROR_HOST, ON_CLEANUP_ERROR_HOST.message))?;
    ensure_on_cleanup_class_registered();
    let mut object = runmat_value::UnboundedObjectBuilder::new(ON_CLEANUP_CLASS);
    object.insert(CALLBACK_PROPERTY.to_string(), callback.clone());
    object.insert(ACTIVE_PROPERTY.to_string(), Value::Bool(true));
    object.insert(
        crate::HANDLE_VALID_FLAG_PROPERTY.to_string(),
        Value::Bool(true),
    );

    let target_root = runmat_gc::gc_allocate_rooted(Value::Object(object.finish()))
        .map_err(|err| on_cleanup_error(&ON_CLEANUP_ERROR_GC, format!("onCleanup: {err}")))?;
    let target = target_root.handle();
    // This producer owns the returned lease before any root retirement can
    // synchronously wake the lifecycle host. The registry's target pin is not
    // an outside owner and cannot by itself make Active ineligible to queue.
    let output = RootedValue::new(Value::HandleObject(HandleRef {
        class_name: ON_CLEANUP_CLASS.into(),
        target,
        valid: true,
    }))
    .map_err(|err| on_cleanup_error(&ON_CLEANUP_ERROR_GC, format!("onCleanup: {err}")))?;
    registry
        .register(target, callback)
        .map_err(|err| on_cleanup_error(&ON_CLEANUP_ERROR_GC, format!("onCleanup: {err}")))?;

    target_root
        .unroot()
        .map_err(|err| on_cleanup_error(&ON_CLEANUP_ERROR_GC, format!("onCleanup: {err}")))?;

    Ok(output)
}

#[runtime_builtin(
    name = "__runmat_oncleanup_delete",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::on_cleanup"
)]
pub(crate) async fn on_cleanup_delete_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &ON_CLEANUP_DELETE_DESCRIPTOR,
        &ON_CLEANUP_DELETE_ERROR_OUTPUTS,
        "__runmat_oncleanup_delete",
    )
    .map_err(operation_error)?;
    // A selected invocation may not invalidate a foreign session's handle.
    // Once ownership is established, dispatch failure still invalidates this
    // same handle, preserving the existing delete lifecycle semantics.
    let invalidate_owned = match &value {
        Value::HandleObject(handle) if is_on_cleanup_handle(handle) => runtime
            .as_ref()
            .and_then(RuntimeContext::cleanup_registry)
            .is_some_and(|registry| registry.find(handle.target).is_some()),
        _ => false,
    };
    let cleanup_result = run_on_cleanup_value(runtime.as_ref(), &value).await;
    let invalidation_result = match &value {
        Value::HandleObject(handle) if invalidate_owned => {
            if crate::set_handle_valid(handle, false) {
                Ok(())
            } else {
                Err(on_cleanup_error(
                    &ON_CLEANUP_ERROR_INVALID_OBJECT,
                    "onCleanup: failed to invalidate cleanup object",
                ))
            }
        }
        _ => Ok(()),
    };
    cleanup_result.map_err(operation_error)?;
    invalidation_result.map_err(operation_error)?;
    Ok(Value::Num(0.0))
}

#[runtime_builtin(
    name = "cancel",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::on_cleanup"
)]
async fn on_cleanup_cancel_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &CANCEL_DESCRIPTOR,
        &CANCEL_ERROR_OUTPUTS,
        "cancel",
    )
    .map_err(operation_error)?;
    if matches!(&value, Value::Job(_)) {
        let context = runtime.as_ref().ok_or_else(|| {
            cancel_error(
                &CANCEL_ERROR_RUNTIME_CONTEXT,
                CANCEL_ERROR_RUNTIME_CONTEXT.message,
            )
        })?;
        context
            .execution()
            .cancel_in_context(&value, runmat_execution::CancellationReason::User, context)
            .map_err(|error| {
                cancel_error(&CANCEL_ERROR_EXECUTION_SERVICE, format!("cancel: {error}"))
            })?
            .await
            .map_err(|error| {
                cancel_error(&CANCEL_ERROR_EXECUTION_SERVICE, format!("cancel: {error}"))
            })?;
    } else {
        cancel_target(runtime.as_ref(), &value).map_err(operation_error)?;
    }
    Ok(Value::Num(0.0))
}

fn cancel_target(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<()> {
    if let Some(tasks) = crate::parallel::future::output_task_values(value) {
        let context = runtime.ok_or_else(|| {
            cancel_error(
                &CANCEL_ERROR_RUNTIME_CONTEXT,
                CANCEL_ERROR_RUNTIME_CONTEXT.message,
            )
        })?;
        for task in tasks {
            context
                .execution()
                .cancel(task, runmat_execution::CancellationReason::User)
                .map_err(|error| {
                    cancel_error(&CANCEL_ERROR_EXECUTION_SERVICE, format!("cancel: {error}"))
                })?;
        }
        return Ok(());
    }
    let execution_value = crate::parallel::future::execution_value(value).unwrap_or(value);
    match execution_value {
        Value::Future(_) | Value::Task(_) | Value::Job(_) => {
            let context = runtime.ok_or_else(|| {
                cancel_error(
                    &CANCEL_ERROR_RUNTIME_CONTEXT,
                    CANCEL_ERROR_RUNTIME_CONTEXT.message,
                )
            })?;
            context
                .execution()
                .cancel(execution_value, runmat_execution::CancellationReason::User)
                .map_err(|error| {
                    cancel_error(&CANCEL_ERROR_EXECUTION_SERVICE, format!("cancel: {error}"))
                })?;
        }
        _ => cancel_on_cleanup_value(runtime, value)?,
    }
    Ok(())
}

pub(crate) async fn run_cleanup_after_detach(
    detached: &crate::workspace::DetachedWorkspaceValues,
) -> BuiltinResult<()> {
    let Some(runtime) = crate::context::legacy::active() else {
        return Ok(());
    };
    let Some(registry) = runtime.cleanup_registry() else {
        return Ok(());
    };
    let completion = registry.issue_completion()?;
    lifecycle::dispatch::schedule_before_retirement(&runtime, &registry, &[])?;
    lifecycle::dispatch::schedule_completion(
        &runtime,
        &registry,
        &[detached.root_registration()],
        completion,
    )?;
    lifecycle::dispatch::drain_completion(&runtime, &registry, completion).await
}

#[cfg(test)]
pub(crate) async fn run_cleanup_for_workspace_value(value: &Value) -> BuiltinResult<()> {
    let detached =
        crate::workspace::DetachedWorkspaceValues::new(vec![("fixture".into(), value.clone())])
            .map_err(crate::workspace::base_workspace_error_to_runtime)?;
    run_cleanup_after_detach(&detached).await
}

fn ensure_on_cleanup_class_registered() {
    if crate::class_registry::get_class(&ON_CLEANUP_CLASS.owned()).is_some() {
        return;
    }
    let mut methods = HashMap::new();
    methods.insert(
        "delete".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "delete".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "__runmat_oncleanup_delete".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    methods.insert(
        "cancel".into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: "cancel".into(),
            is_static: false,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: "cancel".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    crate::class_registry::register_builtin_class(
        ON_CLEANUP_CLASS,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: ON_CLEANUP_CLASS.into(),
            parent: Some(runmat_types::standard::HANDLE.into()),
            properties:
                HashMap::<runmat_types::MemberName, crate::class_registry::RuntimeProperty>::new(),
            methods,
        },
    );
}

fn canonicalize_cleanup_callback(callback: Value) -> BuiltinResult<Value> {
    match callback {
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_) => {
            crate::canonicalize_callback_handle_for_semantic_resolution(callback)
        }
        _ => Err(on_cleanup_error(
            &ON_CLEANUP_ERROR_INVALID_CALLBACK,
            ON_CLEANUP_ERROR_INVALID_CALLBACK.message,
        )),
    }
}

async fn run_on_cleanup_value(
    runtime: Option<&RuntimeContext>,
    value: &Value,
) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_on_cleanup_handle(handle) => {
            run_on_cleanup_handle(runtime, handle).await
        }
        other => Err(on_cleanup_error(
            &ON_CLEANUP_ERROR_INVALID_OBJECT,
            format!(
                "onCleanup: expected onCleanup object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

async fn run_on_cleanup_handle(
    runtime: Option<&RuntimeContext>,
    handle: &HandleRef,
) -> BuiltinResult<()> {
    if !is_on_cleanup_handle(handle) || !crate::is_handle_valid(handle) {
        return Ok(());
    }
    let runtime = runtime
        .ok_or_else(|| on_cleanup_error(&ON_CLEANUP_ERROR_HOST, ON_CLEANUP_ERROR_HOST.message))?;
    let registry = runtime
        .cleanup_registry()
        .ok_or_else(|| on_cleanup_error(&ON_CLEANUP_ERROR_HOST, ON_CLEANUP_ERROR_HOST.message))?;
    let entry = registry.find(handle.target).ok_or_else(|| {
        on_cleanup_error(
            &ON_CLEANUP_ERROR_INVALID_OBJECT,
            "onCleanup: object is not owned by this session",
        )
    })?;
    if entry.phase() == lifecycle::registry::CleanupPhase::Active {
        let completion = registry.issue_completion()?;
        lifecycle::dispatch::schedule_before_retirement(runtime, &registry, &[])?;
        deactivate_handle(handle)?;
        if registry.queue_explicit_for_completion(
            &entry,
            runtime.command_profiling(),
            Some(completion),
        ) {
            let _ = lifecycle::dispatch::start_queued(runtime, &registry, entry.clone());
            // A service may synchronously poll or destroy the submitted task
            // before returning its lease; report that exact terminal receipt.
            return lifecycle::dispatch::drain_completion(runtime, &registry, completion).await;
        }
    }
    // This destructor has already been admitted. Repeated delete is a no-op,
    // including self-delete and two callbacks deleting each other. Only the
    // invocation that admitted it owns its completion wait.
    Ok(())
}

fn cancel_on_cleanup_value(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<()> {
    match value {
        Value::HandleObject(handle) if is_on_cleanup_handle(handle) => {
            if !crate::is_handle_valid(handle) {
                return Ok(());
            }
            let runtime = runtime.ok_or_else(|| {
                on_cleanup_error(&ON_CLEANUP_ERROR_HOST, ON_CLEANUP_ERROR_HOST.message)
            })?;
            let registry = runtime.cleanup_registry().ok_or_else(|| {
                on_cleanup_error(&ON_CLEANUP_ERROR_HOST, ON_CLEANUP_ERROR_HOST.message)
            })?;
            let entry = registry.find(handle.target).ok_or_else(|| {
                on_cleanup_error(
                    &ON_CLEANUP_ERROR_INVALID_OBJECT,
                    "onCleanup: object is not owned by this session",
                )
            })?;
            deactivate_handle(handle)?;
            registry.cancel(&entry);
            Ok(())
        }
        other => Err(on_cleanup_error(
            &ON_CLEANUP_ERROR_INVALID_OBJECT,
            format!(
                "onCleanup: expected onCleanup object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn deactivate_handle(handle: &HandleRef) -> BuiltinResult<()> {
    if !is_on_cleanup_handle(handle) || !crate::is_handle_valid(handle) {
        return Ok(());
    }

    runmat_gc::gc_with_value_mut(&handle.target, |target| {
        let Value::Object(object) = target else {
            return;
        };
        let active = matches!(object.property(ACTIVE_PROPERTY), Some(Value::Bool(true)));
        if !active {
            return;
        }
        let previous = std::mem::replace(target, Value::Num(0.0));
        let Value::Object(object) = previous else {
            unreachable!("cleanup target was checked as an object")
        };
        let mut object = match object.into_unbounded_builder() {
            Ok(object) => object,
            Err(object) => {
                *target = Value::Object(object);
                return;
            }
        };
        object.insert(ACTIVE_PROPERTY.to_string(), Value::Bool(false));
        *target = Value::Object(object.finish());
    })
    .map_err(|err| on_cleanup_error(&ON_CLEANUP_ERROR_GC, format!("onCleanup: {err}")))?;
    Ok(())
}

fn is_on_cleanup_handle(handle: &HandleRef) -> bool {
    handle.class_name == ON_CLEANUP_CLASS
}

fn on_cleanup_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("onCleanup");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn cancel_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("cancel");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
