//! Cooperative initialization of the final selected binary16 storage.

use super::{allocation, issue_with_receipt, output_plan};
use crate::{
    context::{
        host_allocation::{
            prepare_host_array_optional, CapturedHostAllocation, HostAllocationError,
            HostAllocationReceipt, PreparedHostArray,
        },
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue},
    runtime_error::semantic_error,
    BuiltinResult,
};
use runmat_value::{Binary16, ComplexElement, ExactArrayStorage, HalfArray, Value};

pub(crate) fn identity(
    runtime: Option<&RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let captured = capture(runtime)?;
    let output = RootedValue::in_optional_context(value, runtime)?;
    validate(runtime, captured.as_ref())?;
    Ok(output)
}

pub(crate) async fn negate(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
) -> BuiltinResult<RootedValue> {
    let captured = capture(runtime)?;
    let error = |cause| allocation(runtime, cause);
    let shape = input.shared_shape();
    let payload_bytes = if input.is_real() {
        ExactArrayStorage::<Binary16>::requested_bytes(input.len())
    } else {
        ExactArrayStorage::<ComplexElement<Binary16>>::requested_bytes(input.len())
    }
    .map_err(|cause| error(cause.into()))?;
    let shape_bytes = shape
        .unclaimed_shared_bytes()
        .map_err(|cause| error(cause.into()))?;
    let plan = output_plan(
        runtime,
        0,
        payload_bytes
            .checked_add(shape_bytes.unwrap_or(0))
            .ok_or_else(|| error(HostAllocationError::Overflow))?,
        usize::from(!input.is_empty()) + usize::from(shape_bytes.is_some()),
    )?;
    let receipt = match runtime.zip(captured.as_ref()) {
        Some((runtime, captured)) => captured.admit(runtime, plan).map_err(error)?,
        None => None,
    };
    let check = || {
        validate(runtime, captured.as_ref())?;
        if let Some(receipt) = &receipt {
            receipt
                .checkpoint(runtime.expect("managed half arithmetic has a runtime"))
                .map_err(error)?;
        }
        Ok(())
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);

    // HalfArray owns raw numeric components only; no handle or GC edge can
    // retire while the borrowed typed backing is used across a turn.
    let result = if let Some(source) = input.as_real_slice() {
        HalfArray::from_shared_real(
            shape.clone(),
            write_components(
                runtime,
                receipt.as_ref(),
                budget.as_mut(),
                &check,
                source.len(),
                |i| source.get(i).map(|&value| -value),
            )
            .await?,
        )
    } else {
        let source = input.as_complex_slice().ok_or_else(invalid_shape)?;
        HalfArray::from_shared_complex(
            shape.clone(),
            write_components(
                runtime,
                receipt.as_ref(),
                budget.as_mut(),
                &check,
                source.len(),
                |i| {
                    source
                        .get(i)
                        .map(|&ComplexElement(real, imag)| ComplexElement(-real, -imag))
                },
            )
            .await?,
        )
    }
    .map_err(|cause| error(cause.into()))?;
    check()?;
    if let Some(receipt) = &receipt {
        receipt
            .with_output_allocation(
                runtime.expect("managed half arithmetic has a runtime"),
                |permit| shape.try_promote_shared_claim(permit),
            )
            .map_err(error)?;
    }
    let output = issue_with_receipt(runtime, receipt.as_ref(), result)?;
    let rooted = RootedValue::in_optional_context(output, runtime)?;
    check()?;
    Ok(rooted)
}

pub(super) async fn write_components<T>(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
    budget: Option<&mut CpuCooperationBudget>,
    check: &impl Fn() -> BuiltinResult<()>,
    count: usize,
    mut component: impl FnMut(usize) -> Option<T>,
) -> BuiltinResult<ExactArrayStorage<T>> {
    check()?;
    let mut output = match receipt {
        Some(receipt) => PreparedHostArray::from_output_receipt(
            runtime.expect("managed component allocation has a runtime"),
            receipt,
            count,
        )?,
        // The caller already captured and checked an unbounded decision.
        // Do not select a new managed owner for the same operation.
        None => prepare_host_array_optional(None, count)?,
    };
    initialize(runtime, budget, check, count, |index| {
        output
            .try_push(component(index).ok_or_else(invalid_shape)?)
            .map_err(|_| invalid_shape())
    })
    .await?;
    output.try_finish().map_err(|_| invalid_shape())
}

pub(super) async fn initialize(
    runtime: Option<&RuntimeContext>,
    mut budget: Option<&mut CpuCooperationBudget>,
    check: &impl Fn() -> BuiltinResult<()>,
    len: usize,
    mut initialize: impl FnMut(usize) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let mut start = 0usize;
    while start < len {
        check()?;
        let limit = budget
            .as_deref()
            .and_then(CpuCooperationBudget::remaining_until_turn)
            .map_or(4096, |remaining| remaining.get().min(4096) as usize);
        let end = start.saturating_add(limit).min(len);
        for index in start..end {
            initialize(index)?;
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint((end - start) as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
        start = end;
    }
    check()
}

pub(super) fn capture(
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Option<CapturedHostAllocation>> {
    runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|cause| allocation(runtime, cause))
}

pub(super) fn validate(
    runtime: Option<&RuntimeContext>,
    captured: Option<&CapturedHostAllocation>,
) -> BuiltinResult<()> {
    if let Some((runtime, captured)) = runtime.zip(captured) {
        captured
            .check(runtime)
            .map_err(|cause| allocation(Some(runtime), cause))?;
    }
    Ok(())
}

pub(super) fn invalid_shape() -> crate::RuntimeError {
    semantic_error(
        "RunMat:half:InvalidShape",
        "half input shape differs from its storage",
    )
}
