//! Grow arrays without trimming existing elements.
mod controls;
mod geometry;
mod gpu;
mod containers;
mod numeric;
mod structure;
mod temporal;
mod categorical;
mod tabular;
#[cfg(test)]
mod tests;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("paddata: {message}"))
        .with_builtin("paddata")
        .with_identifier("RunMat:paddata:InvalidInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn allocation(runtime: Option<&RuntimeContext>, cause: HostAllocationError) -> RuntimeError {
    let mut error = host_allocation_runtime_error(
        runtime,
        "RunMat:paddata:AllocationFailed",
        "paddata: host padding admission failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}
fn check(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
) -> BuiltinResult<()> {
    match receipt {
        Some(receipt) => receipt.checkpoint(runtime.expect("receipt has runtime")),
        None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
            if policy == HostAllocationPolicy::Unbounded {
                Ok(())
            } else {
                Err(HostAllocationError::StaleAuthority)
            }
        }),
    }
    .map_err(|cause| allocation(runtime, cause))
}

#[runmat_macros::runtime_builtin(
    name = "paddata",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::array::shape::paddata"
)]
async fn paddata_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<crate::execution::RootedValue> {
    if args.len() < 2 {
        return Err(invalid("expected A and target size m"));
    }
    if crate::output_count::current_output_count_in(runtime.as_ref()).is_some_and(|count| count > 1)
    {
        return Err(invalid("expected at most one output"));
    }
    let options = controls::Options::parse(args.view().range(2..)?)?;
    evaluate(runtime.as_ref(), &args[0], &args[1], options).await
}

async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: controls::Options<'_>,
) -> BuiltinResult<crate::execution::RootedValue> {
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::TABLE) || object.is_class(runmat_types::standard::TIMETABLE))
    {
        return tabular::evaluate(runtime, value, target, options).await;
    }
    evaluate_column(runtime, value, target, options).await
}

async fn evaluate_column(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: controls::Options<'_>,
) -> BuiltinResult<crate::execution::RootedValue> {
    // A table variable that is itself a table or timetable pads its rows the
    // same way as the outer table; boxing breaks the async recursion.
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::TABLE) || object.is_class(runmat_types::standard::TIMETABLE))
    {
        return Box::pin(tabular::evaluate(runtime, value, target, options)).await;
    }
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL))
    {
        return categorical::evaluate(runtime, value, target, options).await;
    }
    if matches!(value, Value::Object(object) if object.is_class(runmat_types::standard::DATETIME) || object.is_class(runmat_types::standard::DURATION) || object.is_class(runmat_types::standard::CALENDAR_DURATION))
    {
        return temporal::evaluate(runtime, value, target, options, false).await;
    }
    if matches!(value, Value::Struct(_) | Value::StructArray(_)) {
        return structure::evaluate(runtime, value, target, options).await;
    }
    if matches!(
        value,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) {
        return containers::evaluate(runtime, value, target, options).await;
    }
    let result = match value {
        Value::GpuTensor(handle) => gpu::evaluate(runtime, handle, target, options).await?,
        _ => numeric::evaluate(runtime, value, target, options).await?,
    };
    crate::execution::RootedValue::in_optional_context(result, runtime)
}

/// Append a sentinel row for unmatched observations in a relational join.
/// Floating-point and duration variables use NaN rather than numeric zero.
pub(crate) async fn append_missing_row(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    height: usize,
) -> BuiltinResult<crate::execution::RootedValue> {
    let dimension = Value::Num(1.);
    let target = Value::Num(
        height
            .checked_add(1)
            .ok_or_else(|| invalid("row extent overflow"))? as f64,
    );
    let nan = Value::Num(f64::NAN);
    let mut options = controls::Options {
        dimension: Some(&dimension),
        fill: None,
        pattern: controls::Pattern::Constant,
        side: controls::Side::Trailing,
    };
    if matches!(value,Value::Object(o) if o.is_class(runmat_types::standard::DURATION)||o.is_class(runmat_types::standard::CALENDAR_DURATION))
    {
        return temporal::evaluate(runtime, value, &target, options, true).await;
    }
    if matches!(
        value,
        Value::Num(_) | Value::Complex(..) | Value::ComplexTensor(_)
    ) || matches!(value,Value::Tensor(t) if t.integer_storage().is_none())
    {
        options.fill = Some(&nan);
    }
    evaluate_column(runtime, value, &target, options).await
}
