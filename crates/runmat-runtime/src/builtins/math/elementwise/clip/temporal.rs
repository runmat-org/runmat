//! Clip borrowed canonical temporal components and retain receiver metadata.
use super::*;
use crate::context::host_allocation::{host_allocation_runtime_error, HostAllocationError};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use runmat_types::standard;
use std::borrow::Cow;

fn component<'a>(value: &'a Value, datetime: bool) -> BuiltinResult<&'a Value> {
    let Value::Object(object) = value else {
        return Err(invalid(
            "temporal bounds must have the input class or be infinite scalar bounds",
        ));
    };
    let class = if datetime {
        standard::DATETIME
    } else {
        standard::DURATION
    };
    if !object.is_class(class) {
        return Err(invalid("temporal bounds must have the input class"));
    }
    if datetime
        && object
            .property("TimeZone")
            .is_some_and(|zone| !empty_zone(zone))
    {
        // The current datetime owner carries local-naive serials and Format,
        // not an issued absolute-instant/zone mapping. A zone label cannot
        // authorize comparing those serials as if they were absolute instants.
        return Err(invalid(
            "zoned datetime clipping requires an absolute-instant component; timezone-bearing serial storage is unsupported",
        ));
    }
    let field = if datetime {
        runmat_builtins::DATETIME_SERIAL_PROPERTY
    } else {
        runmat_builtins::DURATION_DAYS_PROPERTY
    };
    match object.property(field) {
        Some(value @ Value::Num(_)) => Ok(value),
        Some(value @ Value::Tensor(tensor)) if tensor.integer_storage().is_none() => Ok(value),
        _ => Err(invalid(
            "temporal values require real floating host component storage",
        )),
    }
}

fn empty_zone(value: &Value) -> bool {
    match value {
        Value::String(text) => text.as_str() == Some(""),
        Value::StringArray(array) => {
            array.validate_layout().is_ok()
                && array.data().len() == 1
                && array.data()[0].as_str() == Some("")
        }
        Value::CharArray(array) => {
            array.validate_layout().is_ok()
                && array.data().is_empty()
                && array.rows <= 1
                && array.shape().iter().skip(2).all(|&extent| extent == 1)
        }
        _ => false,
    }
}

fn bound(value: &Value, datetime: bool) -> BuiltinResult<Cow<'_, Value>> {
    if let Some(infinity) = double_infinity(value) {
        // Scalar sentinels need no broadcast metadata for retained unit axes.
        Ok(Cow::Owned(Value::Num(infinity)))
    } else {
        component(value, datetime).map(Cow::Borrowed)
    }
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    x: &Value,
    lower: &Value,
    upper: &Value,
) -> BuiltinResult<RootedValue> {
    // All three objects remain live while selection cooperatively yields.
    let x = RootedValue::in_optional_context(x.clone(), runtime)?;
    let lower = RootedValue::in_optional_context(lower.clone(), runtime)?;
    let upper = RootedValue::in_optional_context(upper.clone(), runtime)?;
    let Value::Object(object) = x.value() else {
        unreachable!("temporal dispatcher")
    };
    let datetime = object.is_class(standard::DATETIME);
    let payload = component(x.value(), datetime)?;
    let lower = bound(lower.value(), datetime)?;
    let upper = bound(upper.value(), datetime)?;
    let result = numeric::evaluate(runtime, payload, lower.as_ref(), upper.as_ref()).await?;
    let result = RootedValue::in_optional_context(result, runtime)?;
    let mut destination = object.clone();
    let field = if datetime {
        runmat_builtins::DATETIME_SERIAL_PROPERTY
    } else {
        runmat_builtins::DURATION_DAYS_PROPERTY
    };
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error =
            host_allocation_runtime_error(runtime, "RunMat:clip:AllocationFailed", message, cause);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        std::iter::once((field, result.value())),
        allocation,
        invalid,
    )?;
    RootedValue::in_optional_context(Value::Object(destination), runtime)
}
