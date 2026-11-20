//! Staged, selected constructor for the intrinsic half array.

use super::{allocation, issue_with_receipt};
use crate::{
    call::FunctionArgumentView,
    context::{
        host_allocation::{
            prepare_host_array, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
            HostAllocationReceipt, PreparedHostArray,
        },
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue, RootedValueLease},
    runtime_error::semantic_error,
    BuiltinResult,
};
use runmat_value::{
    ExactArrayStorage, ExactHostNumericAllocationError, HalfArray, HalfArraySource, ObjectInstance,
    SharedShape, Value,
};

impl RuntimeContext {
    /// Construct one selected intrinsic half value from a dense host input.
    /// This entry is not installed as a language builtin.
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

    let envelope = ObjectInstance::half_object_quote().map_err(|cause| error(cause.into()))?;
    let payload = HalfArray::requested_bytes(input.shape(), !input.is_real())
        .map_err(|cause| error(cause.into()))?;
    let bytes = envelope
        .requested_bytes
        .checked_add(payload)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    // The shape always has one claim. An empty typed array has no payload
    // backing or payload claim; its shape and complexity still survive.
    let claims = envelope.retained_claims + 1 + usize::from(!input.is_empty());
    let retained = HostAllocationPlan::retained_exact_output_bytes(bytes, claims).map_err(error)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(error)?;
    let receipt = HostAllocationReceipt::admit(Some(runtime), plan).map_err(error)?;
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
        initialize(runtime, &mut budget, &check, input.shape().len(), |index| {
            builder
                .try_push(input.shape()[index])
                .map_err(|_| invalid_shape())
        })
        .await?;
        builder.try_finish().map_err(|_| invalid_shape())?
    } else {
        let mut dimensions = runmat_value::exact_capacity_vec(input.shape().len())
            .map_err(|cause| error(cause.into()))?;
        initialize(runtime, &mut budget, &check, input.shape().len(), |index| {
            dimensions.push(input.shape()[index]);
            Ok(())
        })
        .await?;
        SharedShape::new_unmanaged(dimensions)
    };
    let array = if input.is_real() {
        HalfArray::from_shared_real(
            shape,
            convert(
                runtime,
                receipt.as_ref(),
                &mut budget,
                &check,
                input.len(),
                |i| input.real_at(i),
            )
            .await?,
        )
    } else {
        HalfArray::from_shared_complex(
            shape,
            convert(
                runtime,
                receipt.as_ref(),
                &mut budget,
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

async fn convert<T>(
    runtime: &RuntimeContext,
    receipt: Option<&HostAllocationReceipt>,
    budget: &mut CpuCooperationBudget,
    check: &impl Fn() -> BuiltinResult<()>,
    count: usize,
    mut component: impl FnMut(usize) -> Option<T>,
) -> BuiltinResult<ExactArrayStorage<T>> {
    check()?;
    let mut output = match receipt {
        Some(receipt) => PreparedHostArray::from_output_receipt(runtime, receipt, count)?,
        None => prepare_host_array(runtime, count)?,
    };
    initialize(runtime, budget, check, count, |index| {
        output
            .try_push(component(index).ok_or_else(invalid_shape)?)
            .map_err(|_| invalid_shape())
    })
    .await?;
    output.try_finish().map_err(|_| invalid_shape())
}

async fn initialize(
    runtime: &RuntimeContext,
    budget: &mut CpuCooperationBudget,
    check: &impl Fn() -> BuiltinResult<()>,
    len: usize,
    mut initialize: impl FnMut(usize) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let mut start = 0usize;
    while start < len {
        check()?;
        let limit = budget
            .remaining_until_turn()
            .map_or(4096, |remaining| remaining.get().min(4096) as usize);
        let end = start.saturating_add(limit).min(len);
        for index in start..end {
            initialize(index)?;
        }
        budget
            .checkpoint((end - start) as u64)
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
        start = end;
    }
    check()
}

fn invalid(detail: &'static str) -> crate::RuntimeError {
    semantic_error("RunMat:half:InvalidInput", detail)
}

fn invalid_shape() -> crate::RuntimeError {
    semantic_error(
        "RunMat:half:InvalidShape",
        "half input shape differs from its storage",
    )
}
