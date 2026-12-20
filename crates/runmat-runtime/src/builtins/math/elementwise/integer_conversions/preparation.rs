use crate::builtins::common::integer_conversion::{admits_preparation, cast_value, CastError};
use crate::context::preparation::{execute_invocation, BuiltinPreparationAdmission};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease};
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinBindingIdentity, BuiltinCatalogIdentity, BuiltinPreparationFormId};
use runmat_types::IntegerClass;
use runmat_value::Value;

pub(super) async fn execute(
    runtime: Option<&RuntimeContext>,
    identity: BuiltinCatalogIdentity,
    value: Value,
    target: IntegerClass,
    error: fn(CastError) -> RuntimeError,
) -> BuiltinResult<RootedValue> {
    let _input = RootedValueLease::for_values(std::iter::once(&value))
        .map_err(|cause| cause.into_runtime_error())?;
    let value = match &value {
        Value::Object(object) if crate::builtins::table::categorical_label_view(object).is_ok() => {
            let view = crate::builtins::table::categorical_label_view(object)?;
            Value::Tensor(view.checked_code_component(runtime).await?.clone())
        }
        _ => value,
    };
    if let Value::Object(object) = &value {
        if let Some(half) = object.half_array() {
            let output = super::half::convert(runtime, half, target).await?;
            return match runtime {
                Some(runtime) => RootedValue::in_context(output, runtime),
                None => RootedValue::new(output).map_err(|cause| cause.into_runtime_error()),
            };
        }
    }
    let value = crate::object::resolve::numeric_enumeration_operand(value)?;
    if !admits_preparation(&value).map_err(error)? {
        let converted = cast_value(value, target).await.map_err(error)?;
        return RootedValue::new(converted).map_err(|cause| cause.into_runtime_error());
    }
    if let Value::GpuTensor(handle) = &value {
        crate::builtins::common::gpu_helpers::require_resident_compute_owner(handle, || {
            error(CastError::Internal(
                "no acceleration provider owns the input handle".into(),
            ))
        })?;
    }
    execute_invocation(
        runtime,
        BuiltinPreparationAdmission {
            binding: BuiltinBindingIdentity {
                builtin: identity,
                variant: "default",
            },
            form: BuiltinPreparationFormId(0),
            signature: 0,
            input_count: 1,
            requested_outputs: crate::output_count::current_output_count(),
        },
        vec![value],
        |mut operands| async move {
            // The shared carrier checks the count. Re-admit inside cast_value:
            // an injected service may intentionally transform its operand.
            let converted = cast_value(operands.pop().expect("one admitted operand"), target)
                .await
                .map_err(error)?;
            RootedValue::new(converted).map_err(|cause| cause.into_runtime_error())
        },
    )
    .await
}
