use super::{foreign_error, ForeignErrorKind};
use std::future::Future;
use std::pin::Pin;

use crate::call::descriptor::{
    CallableCallKind, CallableDescriptor, CallableMetadata, CallableTarget, RetainedClosureValue,
};
use crate::context::{RuntimeCallRequest, RuntimeContext};
use crate::RuntimeError;
use runmat_types::{CallableFallbackPolicy, CallableIdentity};
use runmat_value::Value;

/// Invocation-scoped callables are local to the pumped original evaluator.
/// Refuse before foreign callback registration or transmission, not after a
/// foreign effect has already occurred.
pub(crate) fn reject_scoped_callback(value: &Value) -> Result<(), RuntimeError> {
    if matches!(value, Value::ScopedFunctionHandle(_)) {
        let mut error = foreign_error(
            ForeignErrorKind::CallbackFailed,
            "invocation-scoped callables cannot cross a foreign boundary",
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        return Err(error);
    }
    Ok(())
}

/// Normalize one retained RunMat callable into the executor-neutral callback
/// request. Captures remain in the callable generation; `arguments` contains
/// only the explicitly supplied suffix.
pub fn foreign_callback_request(
    context: &RuntimeContext,
    callback: &crate::call::RetainedCallableTarget,
    arguments: Vec<Value>,
    requested_outputs: usize,
) -> Result<RuntimeCallRequest, RuntimeError> {
    let arguments = crate::execution::RootedValues::in_context(arguments, context)?;
    foreign_callback_request_rooted(context, callback, arguments, requested_outputs)
}

/// Build a callback request by moving the original rooted argument collection
/// into the selected descriptor. This is the canonical adapter boundary for
/// decoded foreign callback arguments: nested payloads are never cloned merely
/// to preserve their roots across the call service future.
pub(crate) fn foreign_callback_request_rooted(
    context: &RuntimeContext,
    callback: &crate::call::RetainedCallableTarget,
    arguments: crate::execution::RootedValues,
    requested_outputs: usize,
) -> Result<RuntimeCallRequest, RuntimeError> {
    use runmat_types::MethodId;
    reject_scoped_callback(callback.value())?;

    let target = match callback.value() {
        Value::FunctionHandle(name) => {
            let identity = crate::callable_identity_for_handle_name(name).0;
            CallableTarget::Resolved {
                fallback_policy: fallback_policy(&identity),
                identity: identity.into(),
            }
        }
        Value::ExternalFunctionHandle(name) => {
            let identity = crate::external_callable_identity_for_name(name);
            CallableTarget::Resolved {
                fallback_policy: fallback_policy(&identity),
                identity: identity.into(),
            }
        }
        Value::MethodFunctionHandle(name) => {
            let identity = CallableIdentity::Method(MethodId(name.name().to_owned()));
            CallableTarget::Resolved {
                fallback_policy: fallback_policy(&identity),
                identity: identity.into(),
            }
        }
        Value::BoundFunctionHandle(handle) => {
            CallableTarget::Bound(runmat_value::BoundFunctionBinding {
                function: handle.function,
                authority: handle.authority.clone(),
            })
        }
        Value::Closure(closure) => {
            let retained = RetainedClosureValue::from_callable_owner(callback)?;
            match &closure.binding {
                Some(binding) => CallableTarget::BoundLexical {
                    binding: binding.clone(),
                    closure: retained,
                },
                None => {
                    let identity =
                        crate::callable_identity_for_handle_name(&closure.function_name).0;
                    CallableTarget::CapturedResolved {
                        fallback_policy: fallback_policy(&identity),
                        identity: identity.into(),
                        closure: retained,
                    }
                }
            }
        }
        _ => {
            return Err(foreign_error(
                ForeignErrorKind::CallbackFailed,
                "foreign callback target is not a callable RunMat value",
            ));
        }
    };
    let display_name = match &target {
        CallableTarget::Resolved { identity, .. }
        | CallableTarget::CapturedResolved { identity, .. } => {
            crate::call::identity::strict_callable_display_name(identity.as_identity())
        }
        _ => None,
    };
    let supplied_roots =
        crate::execution::RootedValueLease::for_values_in_context(arguments.values(), context)?;
    let arguments = arguments.try_into_values()?.collect();
    RuntimeCallRequest::new(
        CallableDescriptor {
            target,
            args: arguments,
            requested_outputs,
            metadata: CallableMetadata {
                call_kind: CallableCallKind::Direct,
                display_name: display_name.map(Into::into),
                ..CallableMetadata::default()
            },
        },
        Some(callback.clone()),
        supplied_roots,
    )
}

fn fallback_policy(identity: &CallableIdentity) -> CallableFallbackPolicy {
    match identity {
        CallableIdentity::DynamicName(_)
        | CallableIdentity::Imported(_)
        | CallableIdentity::Method(_) => CallableFallbackPolicy::RuntimeNameResolution,
        CallableIdentity::ExternalName(_) => CallableFallbackPolicy::ExternalBoundary,
        _ => CallableFallbackPolicy::None,
    }
}

pub fn invoke_foreign_callback(
    context: RuntimeContext,
    request: RuntimeCallRequest,
) -> Pin<
    Box<dyn Future<Output = Result<crate::execution::RootedValueSequence, RuntimeError>> + 'static>,
> {
    Box::pin(async move {
        if context.is_cancelled() {
            return Err(foreign_error(
                ForeignErrorKind::CallbackFailed,
                "foreign callback was cancelled before invocation",
            ));
        }
        let service = context
            .service_ports()
            .require_call("foreign callback")
            .map_err(|error| error.into_runtime_error())?
            .clone();
        context
            .scope(service.invoke(context.clone(), request))
            .await
    })
}

#[cfg(test)]
mod tests;
