//! Selected constructor for the intrinsic half array.

use super::{
    allocation, issue_with_receipt,
    output::{initialize, invalid_shape, write_components},
    output_plan,
};
use crate::{
    call::FunctionArgumentView,
    context::{
        host_allocation::{CapturedHostAllocation, HostAllocationError},
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue, RootedValueLease},
    runtime_error::semantic_error,
    BuiltinResult,
};
use runmat_value::{
    ExactHostNumericAllocationError, HalfArray, HalfArraySource, SharedShape, Value,
};

impl RuntimeContext {
    /// Construct one selected intrinsic half value from a dense host input.
    /// The language binding and host calls share allocation and cancellation.
    pub async fn construct_half_value(
        &self,
        arguments: FunctionArgumentView<'_>,
        requested_outputs: usize,
    ) -> BuiltinResult<RootedValue> {
        let Some(value) = arguments
            .first()
            .filter(|_| arguments.len() == 1 && requested_outputs <= 1)
        else {
            return Err(invalid("expected one input and at most one output"));
        };
        construct_with_budget(self, value, self.cpu_cooperation()).await
    }
}

pub(in crate::execution) async fn construct_with_budget(
    runtime: &RuntimeContext,
    source: &Value,
    mut budget: CpuCooperationBudget,
) -> BuiltinResult<RootedValue> {
    let error = |cause| allocation(Some(runtime), cause);
    let captured = CapturedHostAllocation::capture(runtime).map_err(error)?;
    if !budget
        .cancellation_token()
        .same_generation(&captured.cancellation_token())
    {
        return Err(error(HostAllocationError::StaleAuthority));
    }
    // Only a typed admitted host class can reach the shape, rooting and
    // output owners. Device/sparse values never start a transfer.
    let input = HalfArraySource::select(source).map_err(|cause| match cause {
        ExactHostNumericAllocationError::UnsupportedClass => {
            invalid("expected a dense logical, single, double, integer or issued half value")
        }
        cause => error(cause.into()),
    })?;
    let _roots =
        RootedValueLease::for_values_iterator_in_context(std::iter::once(source), runtime)?;
    captured.check(runtime).map_err(error)?;

    let payload = HalfArray::requested_bytes(input.shape(), !input.is_real())
        .map_err(|cause| error(cause.into()))?;
    // The shape always has one claim. An empty typed array has no payload
    // backing or payload claim; its shape and complexity still survive.
    let plan = output_plan(
        Some(runtime),
        0,
        payload,
        1 + usize::from(!input.is_empty()),
    )?;
    let receipt = captured.admit(runtime, plan).map_err(error)?;
    let check = || {
        captured.check(runtime).map_err(error)?;
        if let Some(receipt) = &receipt {
            receipt.checkpoint(runtime).map_err(error)?;
        }
        Ok(())
    };
    check()?;

    let shape = if let Some(receipt) = &receipt {
        let mut builder = receipt
            .with_output_allocation(runtime, |permit| {
                SharedShape::begin_exact(input.shape().len(), permit)
            })
            .map_err(error)?;
        initialize(
            Some(runtime),
            Some(&mut budget),
            &check,
            input.shape().len(),
            |index| {
                builder
                    .try_push(input.shape()[index])
                    .map_err(|_| invalid_shape())
            },
        )
        .await?;
        builder.try_finish().map_err(|_| invalid_shape())?
    } else {
        let mut dimensions = runmat_value::exact_capacity_vec(input.shape().len())
            .map_err(|cause| error(cause.into()))?;
        initialize(
            Some(runtime),
            Some(&mut budget),
            &check,
            input.shape().len(),
            |index| {
                dimensions.push(input.shape()[index]);
                Ok(())
            },
        )
        .await?;
        SharedShape::new_unmanaged(dimensions)
    };
    let array = if input.is_real() {
        HalfArray::from_shared_real(
            shape,
            write_components(
                Some(runtime),
                receipt.as_ref(),
                Some(&mut budget),
                &check,
                input.len(),
                |i| input.real_at(i),
            )
            .await?,
        )
    } else {
        HalfArray::from_shared_complex(
            shape,
            write_components(
                Some(runtime),
                receipt.as_ref(),
                Some(&mut budget),
                &check,
                input.len(),
                |i| input.complex_at(i),
            )
            .await?,
        )
    }
    .map_err(|cause| error(cause.into()))?;
    check()?;
    let output = issue_with_receipt(Some(runtime), receipt.as_ref(), array)?;
    check()?;
    let rooted = RootedValue::in_context(output, runtime)?;
    check()?;
    Ok(rooted)
}

fn invalid(detail: &'static str) -> crate::RuntimeError {
    semantic_error("RunMat:half:InvalidInput", detail)
}
