//! Callable spellings of the shared bytecode/native unary operator engine.
use crate::execution::RootedValue;
use crate::unary_arithmetic::{evaluate_in_context, UnaryArithmeticOperation};
use crate::BuiltinResult;
use runmat_value::Value;

#[runmat_macros::runtime_builtin(
    name = "uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn uplus_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    unary(runtime.as_ref(), UnaryArithmeticOperation::Plus, value).await
}

#[runmat_macros::runtime_builtin(
    name = "uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn uminus_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    unary(runtime.as_ref(), UnaryArithmeticOperation::Minus, value).await
}

async fn unary(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    evaluate_in_context(runtime, operation, value).await
}

#[runmat_macros::runtime_builtin(
    name = "duration.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn duration_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        false,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "duration.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn duration_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        false,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn calendar_duration_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        true,
    )
    .await
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn calendar_duration_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    temporal_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        true,
    )
    .await
}

async fn tabular_method(
    runtime: Option<&crate::context::RuntimeContext>,
    operation: UnaryArithmeticOperation,
    value: Value,
    expected: runmat_types::StaticClassIdentity,
) -> BuiltinResult<RootedValue> {
    validate_call_outputs(runtime, operation)?;
    if !matches!(&value, Value::Object(object) if object.is_class(expected)) {
        return Err(crate::build_runtime_error(
            "tabular unary operation: incorrect receiver class",
        )
        .with_identifier("RunMat:UnaryTable:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    crate::unary_arithmetic::tabular::evaluate(runtime, operation, value).await
}

#[runmat_macros::runtime_builtin(
    name = "table.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn table_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        runmat_types::standard::TABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "table.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn table_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        runmat_types::standard::TABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "timetable.uplus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn timetable_uplus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Plus,
        value,
        runmat_types::standard::TIMETABLE,
    )
    .await
}
#[runmat_macros::runtime_builtin(
    name = "timetable.uminus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::binary_arithmetic::unary"
)]
async fn timetable_uminus(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    tabular_method(
        runtime.as_ref(),
        UnaryArithmeticOperation::Minus,
        value,
        runmat_types::standard::TIMETABLE,
    )
    .await
}

mod helpers;
use helpers::{temporal_method, validate_call_outputs};

#[cfg(test)]
mod tests;
