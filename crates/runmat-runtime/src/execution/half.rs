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

pub(crate) fn issue(
    context: Option<&RuntimeContext>,
    array: HalfArray,
) -> Result<Value, RuntimeError> {
    let quote =
        ObjectInstance::half_object_quote().map_err(|error| allocation(context, error.into()))?;
    let bytes = u64::try_from(quote.requested_bytes)
        .map_err(|_| allocation(context, HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(bytes, quote.retained_claims)
        .map_err(|error| allocation(context, error))?;
    let plan = HostAllocationPlan::new(0, retained).map_err(|error| allocation(context, error))?;
    let receipt =
        HostAllocationReceipt::admit(context, plan).map_err(|error| allocation(context, error))?;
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
