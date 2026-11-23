//! Class-preserving clipping; host selection uses canonical exact comparisons.
mod allocation;
mod numeric;
mod resident;
mod temporal;
#[cfg(test)]
mod tests;

use crate::{BuiltinResult, RuntimeError};
pub(in crate::builtins) use allocation::ClipAllocation;
use runmat_value::Value;

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("clip: {message}"))
        .with_builtin("clip")
        .with_identifier("RunMat:clip:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// Borrow the double `Inf` sentinel. Table variables and array operations
/// can store the same scalar in a one-element double tensor.
pub(crate) fn double_infinity(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Num(number) => *number,
        Value::Tensor(tensor) => match tensor.as_f64_slice()? {
            [number] => *number,
            _ => return None,
        },
        _ => return None,
    };
    number.is_infinite().then_some(number)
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
    if args.len() < 3 {
        return Err(invalid("expected X, lower and upper"));
    }
    if crate::output_count::current_output_count_in(runtime.as_ref()).is_some_and(|count| count > 1)
    {
        return Err(invalid("expected at most one output"));
    }
    if matches!(&args[0], Value::Object(object) if crate::builtins::table::is_tabular_object(object))
    {
        return crate::builtins::table::clip_tabular(
            runtime.as_ref(),
            &args[0],
            &args[1],
            &args[2],
            args.view().range(3..)?,
        )
        .await;
    }
    if args.len() > 3 {
        return Err(invalid(
            "name-value options require a table or timetable input",
        ));
    }
    evaluate(runtime.as_ref(), &args[0], &args[1], &args[2]).await
}

pub(crate) async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    if let Value::Object(object) = x {
        if crate::builtins::table::is_tabular_object(object) {
            return Box::pin(crate::builtins::table::clip_tabular(
                runtime,
                x,
                lower,
                upper,
                crate::call::FunctionArgumentView::from_slice(&[]),
            ))
            .await;
        }
        if object.is_class(runmat_types::standard::CATEGORICAL) {
            return Box::pin(crate::builtins::table::clip_categorical(
                runtime, x, lower, upper,
            ))
            .await;
        }
        if object.is_class(runmat_types::standard::DATETIME)
            || object.is_class(runmat_types::standard::DURATION)
        {
            return temporal::evaluate(runtime, x, lower, upper).await;
        }
    }
    if resident::has_resident_operand([x, lower, upper]) {
        return resident::evaluate(runtime, x, lower, upper).await;
    }
    let authority = ClipAllocation::capture(runtime)?;
    let value = numeric::evaluate_captured(&authority, x, lower, upper).await?;
    authority.root(value)
}
