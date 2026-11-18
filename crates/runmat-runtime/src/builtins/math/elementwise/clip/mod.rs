//! Class-preserving clipping; host selection uses canonical exact comparisons.
mod numeric;
mod temporal;
#[cfg(test)]
mod tests;

use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("clip: {message}"))
        .with_builtin("clip")
        .with_identifier("RunMat:clip:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[runmat_macros::runtime_builtin(
    name = "clip",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::math::elementwise::clip"
)]
async fn clip_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 3 {
        return Err(invalid(
            "expected X, lower and upper; tabular option handling is unfinished",
        ));
    }
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(invalid("expected at most one output"));
    }
    evaluate(runtime.as_ref(), &args[0], &args[1], &args[2]).await
}

async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    if let Value::Object(object) = x {
        if object.is_class(runmat_types::standard::DATETIME)
            || object.is_class(runmat_types::standard::DURATION)
        {
            return temporal::evaluate(runtime, x, lower, upper).await;
        }
    }
    let value = numeric::evaluate(runtime, x, lower, upper).await?;
    crate::execution::RootedValue::in_optional_context(value, runtime)
}
