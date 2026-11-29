//! Publish one shaped intrinsic half object through ordinary host admission.

use crate::{
    context::{
        host_allocation::{
            host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
            HostAllocationReceipt,
        },
        RuntimeContext,
    },
    RuntimeError,
};
use runmat_value::{HalfArray, ObjectInstance, Value};

mod binary;
mod emulated;
mod ingress;
mod mask;
mod output;
pub(crate) use binary::HalfArithmetic;
pub(crate) use emulated::HalfEmulation;
#[cfg(test)]
pub(super) use ingress::construct_with_budget;
pub(crate) use mask::HalfMask;
#[cfg(test)]
pub(super) use output::filled_with_budget;
pub(crate) use output::{
    filled, identity, initialized, map_promoting_unary, map_to_real, negate, HalfComponents,
};

pub(crate) fn prototype(value: &Value) -> Option<&HalfArray> {
    match value {
        Value::Object(object) => object.half_array(),
        _ => None,
    }
}

pub(crate) fn issue(
    context: Option<&RuntimeContext>,
    array: HalfArray,
) -> Result<Value, RuntimeError> {
    let plan = output_plan(context, 0, 0, 0)?;
    let receipt =
        HostAllocationReceipt::admit(context, plan).map_err(|error| allocation(context, error))?;
    issue_with_receipt(context, receipt.as_ref(), array)
}

/// Create a tiny real or complex half constant using the same admitted shape,
/// payload, and object representation as the ordinary conversion.
pub(crate) fn scalar_constant(
    context: Option<&RuntimeContext>,
    value: f64,
    complex: bool,
) -> Result<Value, RuntimeError> {
    let error = |cause| allocation(context, cause);
    let source = if complex {
        Value::Complex(value, 0.0)
    } else {
        Value::Num(value)
    };
    let captured = output::capture(context)?;
    let plan = output_plan(
        context,
        0,
        HalfArray::requested_bytes(&[1, 1], complex).map_err(|cause| error(cause.into()))?,
        2,
    )?;
    let receipt = match context.zip(captured.as_ref()) {
        Some((runtime, captured)) => captured.admit(runtime, plan).map_err(error)?,
        None => None,
    };
    let array = match context.zip(receipt.as_ref()) {
        Some((runtime, receipt)) => receipt
            .with_output_allocation(runtime, |permit| {
                HalfArray::try_from_value_exact(&source, permit)
            })
            .map_err(error)?,
        None => HalfArray::from_value_unbounded(&source).map_err(|cause| error(cause.into()))?,
    };
    output::validate(context, captured.as_ref())?;
    let result = issue_with_receipt(context, receipt.as_ref(), array)?;
    output::validate(context, captured.as_ref())?;
    Ok(result)
}

fn output_plan(
    context: Option<&RuntimeContext>,
    scratch_bytes: u64,
    array_bytes: usize,
    array_claims: usize,
) -> Result<HostAllocationPlan, RuntimeError> {
    let quote =
        ObjectInstance::half_object_quote().map_err(|error| allocation(context, error.into()))?;
    let bytes = quote
        .requested_bytes
        .checked_add(array_bytes)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| allocation(context, HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        bytes,
        quote.retained_claims + array_claims,
    )
    .map_err(|error| allocation(context, error))?;
    HostAllocationPlan::new(scratch_bytes, retained).map_err(|error| allocation(context, error))
}

fn issue_with_receipt(
    context: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
    array: HalfArray,
) -> Result<Value, RuntimeError> {
    let object = match receipt {
        Some(receipt) => receipt
            .with_output_allocation(
                context.expect("managed half owner has an explicit context"),
                |permit| ObjectInstance::try_new_half_exact(array, permit),
            )
            .map_err(|error| allocation(context, error))?,
        None => ObjectInstance::new_half_unbounded(array),
    };
    Ok(Value::Object(object))
}

pub(crate) fn allocation(
    context: Option<&RuntimeContext>,
    error: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        context,
        "RunMat:half:HostAllocation",
        "half value backing admission failed",
        error,
    )
}
