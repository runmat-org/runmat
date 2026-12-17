use crate::call::closures::method_access_permitted;
use crate::call::identity::external_qualified_identity;
use crate::execution::{RootedValue, RootedValueSequence};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_types::CallableFallbackPolicy;
use runmat_value::Value;

/// Outcome of resolving and invoking an operator overload.
///
/// `None` is produced only when resolution completed without selecting a
/// callee. Once a callee is selected, its result or error is returned directly;
/// callers must not treat an invocation error as permission to try another
/// implementation.
pub type OperatorMethodDispatch = Option<RootedValue>;

pub(super) fn is_operator_overload_method(name: &runmat_types::MethodName) -> bool {
    runmat_types::OperatorOverloadMethod::from_name(name).is_some()
}

async fn try_operator_method_with_outputs(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &Value,
    method_args: crate::call::BuiltinArguments,
    name: &str,
    requested_outputs: usize,
    caller_function_name: Option<&str>,
) -> Result<Option<RootedValueSequence>, RuntimeError> {
    let class_name = match receiver {
        Value::Object(object) => object.class_name().clone(),
        Value::ObjectArray(array) => array.class_name().clone(),
        Value::HandleObject(handle) => handle.class_name.as_identity().clone(),
        _ => {
            return Err(semantic_error(
                "InvalidObjectDispatch",
                "operator dispatch requires an object operand",
            ));
        }
    };
    // Half has no method table of its own: an operator whose half form is the
    // double owner plus one rounding calls that builtin, which widens.
    if crate::execution::half::prototype(receiver).is_some()
        && crate::execution::half::HalfEmulation::for_builtin(name).is_some()
    {
        let operands: Vec<Value> = method_args.iter().cloned().collect();
        let result = match runtime {
            Some(runtime) => {
                crate::call_builtin_sequence_async_with_outputs_in_context(
                    runtime,
                    name,
                    &operands,
                    requested_outputs,
                )
                .await
            }
            None => {
                crate::call_builtin_sequence_async_with_outputs(name, &operands, requested_outputs)
                    .await
            }
        };
        drop(method_args);
        return result.map(Some);
    }
    let method_name = runmat_types::MethodName::from(name);
    if crate::object::protocol::selected_receiver_has_authority(receiver)? {
        let access = crate::object::protocol::ObjectAccessContext::from_legacy_function_name(
            caller_function_name,
        );
        let Some(method) = crate::object::protocol::resolve_declared_object_method(
            receiver,
            &method_name,
            &access,
        )?
        else {
            return Ok(None);
        };
        let result = crate::object::protocol::invoke_resolved_object_method_retained(
            runtime,
            &method,
            method_args,
            requested_outputs,
        )
        .await?;
        return Ok(Some(result));
    }
    if let Some(bound) = crate::class_registry::lookup_bound_method(&class_name, &method_name) {
        let declaration = &bound.declaration;
        if declaration.is_static {
            return Err(semantic_error(
                "MethodStaticOnInstance",
                format!(
                    "Method '{}' is static; use classref({}).{}",
                    name, class_name, name
                ),
            ));
        }
        if !method_access_permitted(
            &bound.declaring_class,
            &declaration.access,
            caller_function_name,
        ) {
            return Err(semantic_error(
                "MethodPrivate",
                format!("Method '{}' is private", name),
            ));
        }
        return super::call_registered_method(runtime, bound, method_args, requested_outputs)
            .await
            .map(Some);
    }

    // Enumeration equality is intrinsic unless the class declared an
    // overload. Resolving an external Class.eq would reload the class file.
    if matches!(name, "eq" | "ne")
        && matches!(receiver, Value::Object(obj)
        if crate::object::resolve::enumeration_member_name(obj).is_some())
    {
        return Ok(None);
    }

    super::try_call_identity_with_policy(
        runtime,
        external_qualified_identity(class_name.display_name(), name),
        method_args,
        requested_outputs,
        CallableFallbackPolicy::ExternalBoundary,
    )
    .await
}

fn missing_operator_method(name: &str) -> RuntimeError {
    semantic_error(
        "UndefinedFunction",
        format!("selected class has no admitted '{name}' operator method"),
    )
}

pub async fn call_rhs_operator_method_ordered_with_outputs(
    lhs: Value,
    rhs: Value,
    name: String,
    requested_outputs: usize,
    caller_function_name: Option<&str>,
) -> Result<RootedValueSequence, RuntimeError> {
    call_rhs_operator_method_ordered_with_context(
        None,
        lhs,
        rhs,
        name,
        requested_outputs,
        caller_function_name,
    )
    .await
}

pub async fn call_rhs_operator_method_ordered_with_outputs_in_context(
    runtime: &crate::context::RuntimeContext,
    lhs: Value,
    rhs: Value,
    name: String,
    requested_outputs: usize,
    caller_function_name: Option<&str>,
) -> Result<RootedValueSequence, RuntimeError> {
    call_rhs_operator_method_ordered_with_context(
        Some(runtime),
        lhs,
        rhs,
        name,
        requested_outputs,
        caller_function_name,
    )
    .await
}

async fn call_rhs_operator_method_ordered_with_context(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: Value,
    rhs: Value,
    name: String,
    requested_outputs: usize,
    caller_function_name: Option<&str>,
) -> Result<RootedValueSequence, RuntimeError> {
    let work = call_rhs_operator_method_ordered_in_scope(
        runtime,
        lhs,
        rhs,
        name,
        requested_outputs,
        caller_function_name,
    );
    match runtime {
        Some(runtime) => runtime.scope(work).await,
        None => work.await,
    }
}

async fn call_rhs_operator_method_ordered_in_scope(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: Value,
    rhs: Value,
    name: String,
    requested_outputs: usize,
    caller_function_name: Option<&str>,
) -> Result<RootedValueSequence, RuntimeError> {
    let receiver = rhs.clone();
    try_operator_method_with_outputs(
        runtime,
        &receiver,
        crate::call::BuiltinArguments::from_borrowed(&[lhs, rhs], runtime)?,
        &name,
        requested_outputs,
        caller_function_name,
    )
    .await?
    .ok_or_else(|| missing_operator_method(&name))
}

pub async fn call_object_operator_method(
    base: Value,
    method: &str,
    arg: Value,
) -> Result<RootedValue, RuntimeError> {
    match try_call_object_operator_method(base, method, arg).await? {
        Some(value) => Ok(value),
        None => Err(missing_operator_method(method)),
    }
}

pub async fn call_object_operator_method_in_context(
    runtime: &crate::context::RuntimeContext,
    base: Value,
    method: &str,
    arg: Value,
) -> Result<RootedValue, RuntimeError> {
    match try_call_object_operator_method_in_context(runtime, base, method, arg).await? {
        Some(value) => Ok(value),
        None => Err(missing_operator_method(method)),
    }
}

// Receiver selection never changes the source order of the two arguments.
fn operator_receiver<'a>(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &'a Value,
    rhs: &'a Value,
) -> &'a Value {
    let left = match lhs {
        Value::Object(obj) => obj.class_name(),
        Value::ObjectArray(array) => array.class_name(),
        Value::HandleObject(handle) => handle.class_name.as_identity(),
        _ => return lhs,
    };
    let right = match rhs {
        Value::Object(obj) => obj.class_name(),
        Value::ObjectArray(array) => array.class_name(),
        Value::HandleObject(handle) => handle.class_name.as_identity(),
        _ => return lhs,
    };
    if left == right {
        return lhs;
    }
    let superior = match rhs {
        Value::Object(obj) if obj.selected_class().is_some() => obj
            .selected_class()
            .and_then(|facts| facts.declarations().class_declarations().get(right))
            .is_some_and(|class| class.inferior_classes.contains(left)),
        _ => match runtime.and_then(|runtime| runtime.selected_class_projection()) {
            Some(projection) => projection.declares_inferior_class(right, left),
            None => crate::class_registry::get_class(right)
                .is_some_and(|class| class.parent.inferior_classes.contains(left)),
        },
    };
    if superior {
        rhs
    } else {
        lhs
    }
}

pub async fn try_call_object_operator_method(
    base: Value,
    method: &str,
    arg: Value,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    let receiver = operator_receiver(None, &base, &arg).clone();
    operator_method_dispatch(
        None,
        &receiver,
        crate::call::BuiltinArguments::from_borrowed(&[base, arg], None)?,
        method,
    )
    .await
}

pub async fn try_call_object_operator_method_in_context(
    runtime: &crate::context::RuntimeContext,
    base: Value,
    method: &str,
    arg: Value,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    let receiver = operator_receiver(Some(runtime), &base, &arg).clone();
    runtime
        .scope(operator_method_dispatch(
            Some(runtime),
            &receiver,
            crate::call::BuiltinArguments::from_borrowed(&[base, arg], Some(runtime))?,
            method,
        ))
        .await
}

pub async fn call_rhs_object_operator_method_ordered(
    lhs: Value,
    rhs: Value,
    method: &str,
) -> Result<RootedValue, RuntimeError> {
    match try_call_rhs_object_operator_method_ordered(lhs, rhs, method).await? {
        Some(value) => Ok(value),
        None => Err(missing_operator_method(method)),
    }
}

pub async fn call_rhs_object_operator_method_ordered_in_context(
    runtime: &crate::context::RuntimeContext,
    lhs: Value,
    rhs: Value,
    method: &str,
) -> Result<RootedValue, RuntimeError> {
    match try_call_rhs_object_operator_method_ordered_in_context(runtime, lhs, rhs, method).await? {
        Some(value) => Ok(value),
        None => Err(missing_operator_method(method)),
    }
}

pub async fn try_call_rhs_object_operator_method_ordered(
    lhs: Value,
    rhs: Value,
    method: &str,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    let receiver = rhs.clone();
    operator_method_dispatch(
        None,
        &receiver,
        crate::call::BuiltinArguments::from_borrowed(&[lhs, rhs], None)?,
        method,
    )
    .await
}

pub async fn try_call_rhs_object_operator_method_ordered_in_context(
    runtime: &crate::context::RuntimeContext,
    lhs: Value,
    rhs: Value,
    method: &str,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    let receiver = rhs.clone();
    runtime
        .scope(operator_method_dispatch(
            Some(runtime),
            &receiver,
            crate::call::BuiltinArguments::from_borrowed(&[lhs, rhs], Some(runtime))?,
            method,
        ))
        .await
}

async fn operator_method_dispatch(
    runtime: Option<&crate::context::RuntimeContext>,
    receiver: &Value,
    args: crate::call::BuiltinArguments,
    method: &str,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    match try_operator_method_with_outputs(runtime, receiver, args, method, 1, None).await? {
        Some(values) => super::require_single(values).map(Some),
        None => Ok(None),
    }
}

/// Logical builtins are the common VM/native ingress for `&`, `|` and `~`.
/// Try the ordinary method authority on object operands before treating them
/// as primitive truth values. Preserve operand order in a right-side method.
pub(crate) async fn try_logical_overload(
    runtime: Option<&crate::context::RuntimeContext>,
    lhs: &Value,
    rhs: Option<&Value>,
    name: &str,
) -> Result<OperatorMethodDispatch, RuntimeError> {
    let is_object = |value: &Value| matches!(value, Value::Object(_) | Value::HandleObject(_));
    let left = is_object(lhs);
    let right = rhs.filter(|value| is_object(value));
    if !left && right.is_none() {
        return Ok(None);
    }
    let args = match rhs {
        Some(rhs) => {
            crate::call::BuiltinArguments::from_borrowed(&[lhs.clone(), rhs.clone()], runtime)?
        }
        None => crate::call::BuiltinArguments::from_borrowed(std::slice::from_ref(lhs), runtime)?,
    };
    if left {
        if let Some(value) = operator_method_dispatch(runtime, lhs, args.fork(), name).await? {
            return Ok(Some(value));
        }
    }
    match right {
        Some(right) => operator_method_dispatch(runtime, right, args, name).await,
        None => Ok(None),
    }
}
