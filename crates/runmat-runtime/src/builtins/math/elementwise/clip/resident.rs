//! Provider-resident clipping. The host owner computes the result from the
//! gathered operands, then the result returns to the input's provider with
//! the input's class, as for other class-preserving elementwise builtins.

use super::*;
use crate::builtins::common::gpu_helpers;
use std::borrow::Cow;

pub(super) fn has_resident_operand(values: [&Value; 3]) -> bool {
    values
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
}

pub(super) async fn evaluate(
    runtime: Option<&crate::context::RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    gpu_helpers::require_resident_compute_values(&[x, lower, upper], false, || {
        invalid("no active GPU provider for a resident operand")
    })?;
    let host_x = gather(x).await?;
    let host_lower = gather(lower).await?;
    let host_upper = gather(upper).await?;
    let authority = ClipAllocation::capture(runtime)?;
    let value = numeric::evaluate_captured(&authority, &host_x, &host_lower, &host_upper).await?;
    let value = match x {
        Value::GpuTensor(source) => {
            gpu_helpers::restore_class_preserving_value(source, value, "clip")?
        }
        _ => value,
    };
    authority.root(value)
}

async fn gather(value: &Value) -> BuiltinResult<Cow<'_, Value>> {
    match value {
        Value::GpuTensor(_) => gpu_helpers::gather_value_async(value).await.map(Cow::Owned),
        other => Ok(Cow::Borrowed(other)),
    }
}
