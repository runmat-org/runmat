//! Cooperative initialization of the final selected binary16 storage.

use super::{allocation, issue_with_receipt, output_plan};
use crate::{
    context::{
        host_allocation::{
            prepare_host_array_optional, CapturedHostAllocation, HostAllocationError,
            HostAllocationPolicy, HostAllocationReceipt, PreparedHostArray,
        },
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue},
    runtime_error::semantic_error,
    BuiltinResult,
};
use runmat_value::{
    Binary16, ComplexElement, ExactArrayStorage, ExactHostNumericAllocationError, HalfArray,
    SharedShape, Value,
};

pub(crate) fn identity(
    runtime: Option<&RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let captured = capture(runtime)?;
    let output = RootedValue::in_optional_context(value, runtime)?;
    validate(runtime, captured.as_ref())?;
    Ok(output)
}

/// Create a new dense half array without a wider intermediate or a provider.
/// Prototype complexity is passed separately from the exact real fill bits.
pub(crate) async fn filled(
    runtime: Option<&RuntimeContext>,
    dimensions: &[usize],
    complex: bool,
    fill: Binary16,
) -> BuiltinResult<Value> {
    filled_with_budget(
        runtime,
        dimensions,
        complex,
        fill,
        runtime.map(RuntimeContext::cpu_cooperation),
    )
    .await
}

pub(in crate::execution) async fn filled_with_budget(
    runtime: Option<&RuntimeContext>,
    dimensions: &[usize],
    complex: bool,
    fill: Binary16,
    budget: Option<CpuCooperationBudget>,
) -> BuiltinResult<Value> {
    initialized_with_budget(runtime, dimensions, complex, |_| fill, budget).await
}

/// Write each real component directly into the admitted binary16 array.
pub(crate) async fn initialized(
    runtime: Option<&RuntimeContext>,
    dimensions: &[usize],
    complex: bool,
    component: impl Fn(usize) -> Binary16,
) -> BuiltinResult<Value> {
    initialized_with_budget(
        runtime,
        dimensions,
        complex,
        component,
        runtime.map(RuntimeContext::cpu_cooperation),
    )
    .await
}

async fn initialized_with_budget(
    runtime: Option<&RuntimeContext>,
    dimensions: &[usize],
    complex: bool,
    component: impl Fn(usize) -> Binary16,
    mut budget: Option<CpuCooperationBudget>,
) -> BuiltinResult<Value> {
    let captured = capture(runtime)?;
    let error = |cause| allocation(runtime, cause);
    if runtime.is_none()
        && HostAllocationReceipt::policy(None).map_err(error)? != HostAllocationPolicy::Unbounded
    {
        return Err(error(HostAllocationError::MissingManagedOwner));
    }
    if budget
        .as_ref()
        .zip(captured.as_ref())
        .is_some_and(|(budget, captured)| {
            !budget
                .cancellation_token()
                .same_generation(&captured.cancellation_token())
        })
    {
        return Err(error(HostAllocationError::StaleAuthority));
    }
    let len = HalfArray::shape_element_count(dimensions).map_err(|cause| error(cause.into()))?;
    let bytes =
        HalfArray::requested_bytes(dimensions, complex).map_err(|cause| error(cause.into()))?;
    let plan = output_plan(runtime, 0, bytes, 1 + usize::from(len != 0))?;
    let receipt = match runtime.zip(captured.as_ref()) {
        Some((runtime, captured)) => captured.admit(runtime, plan).map_err(error)?,
        None => None,
    };
    let check = || {
        validate(runtime, captured.as_ref())?;
        if let Some((runtime, receipt)) = runtime.zip(receipt.as_ref()) {
            receipt.checkpoint(runtime).map_err(error)?;
        }
        Ok(())
    };
    let shape = write_shape(
        runtime,
        receipt.as_ref(),
        budget.as_mut(),
        &check,
        dimensions,
    )
    .await?;
    let array = if complex {
        let data = write_components(
            runtime,
            receipt.as_ref(),
            budget.as_mut(),
            &check,
            len,
            |index| Some(ComplexElement(component(index), Binary16::ZERO)),
        )
        .await?;
        HalfArray::from_shared_complex(shape, data)
    } else {
        let data = write_components(
            runtime,
            receipt.as_ref(),
            budget.as_mut(),
            &check,
            len,
            |index| Some(component(index)),
        )
        .await?;
        HalfArray::from_shared_real(shape, data)
    }
    .map_err(|cause| error(cause.into()))?;
    check()?;
    let value = issue_with_receipt(runtime, receipt.as_ref(), array)?;
    check()?;
    Ok(value)
}

pub(super) async fn write_shape(
    runtime: Option<&RuntimeContext>,
    receipt: Option<&HostAllocationReceipt>,
    budget: Option<&mut CpuCooperationBudget>,
    check: &impl Fn() -> BuiltinResult<()>,
    dimensions: &[usize],
) -> BuiltinResult<SharedShape> {
    let error = |cause| allocation(runtime, cause);
    check()?;
    if let Some(receipt) = receipt {
        let mut builder = receipt
            .with_output_allocation(
                runtime.expect("managed half shape allocation has a runtime"),
                |permit| SharedShape::begin_exact(dimensions.len(), permit),
            )
            .map_err(error)?;
        initialize(runtime, budget, check, dimensions.len(), |index| {
            builder
                .try_push(dimensions[index])
                .map_err(|_| invalid_shape())
        })
        .await?;
        builder.try_finish().map_err(|_| invalid_shape())
    } else {
        let mut owned = runmat_value::exact_capacity_vec(dimensions.len())
            .map_err(|cause| error(cause.into()))?;
        initialize(runtime, budget, check, dimensions.len(), |index| {
            owned.push(dimensions[index]);
            Ok(())
        })
        .await?;
        Ok(SharedShape::new_unmanaged(owned))
    }
}

pub(crate) async fn negate(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
) -> BuiltinResult<RootedValue> {
    if let Some(source) = input.as_real_slice() {
        return write_same_shape(runtime, input, HalfArray::from_shared_real, |i| {
            source.get(i).map(|&value| -value)
        })
        .await;
    }
    let source = input.as_complex_slice().ok_or_else(invalid_shape)?;
    write_same_shape(runtime, input, HalfArray::from_shared_complex, |i| {
        source
            .get(i)
            .map(|&ComplexElement(real, imag)| ComplexElement(-real, -imag))
    })
    .await
}

#[derive(Clone, Copy)]
pub(crate) enum HalfComponents {
    Real,
    Imaginary,
    Conjugate,
}

impl HalfComponents {
    pub(crate) async fn try_execute(
        self,
        runtime: Option<&RuntimeContext>,
        value: &Value,
    ) -> BuiltinResult<Option<RootedValue>> {
        let Value::Object(object) = value else {
            return Ok(None);
        };
        let Some(input) = object.half_array() else {
            return Ok(None);
        };
        if runtime.is_some_and(|runtime| {
            runtime.vm_fusion_host_route().is_some()
                || runtime.native_region_host_route().is_some()
                || runtime.prepared_host_execution().is_some()
        }) {
            return Err(crate::build_runtime_error(
                "prepared component arithmetic does not own a binary16 representation",
            )
            .with_identifier("RunMat:Placement:InvalidDecision")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build());
        }
        let Some(source) = input.as_complex_slice() else {
            return match self {
                Self::Real | Self::Conjugate => identity(runtime, value.clone()),
                Self::Imaginary => {
                    write_same_shape(runtime, input, HalfArray::from_shared_real, |_| {
                        Some(Binary16::ZERO)
                    })
                    .await
                }
            }
            .map(Some);
        };
        match self {
            Self::Real => {
                write_same_shape(runtime, input, HalfArray::from_shared_real, |i| {
                    source.get(i).map(|value| value.0)
                })
                .await
            }
            Self::Imaginary => {
                write_same_shape(runtime, input, HalfArray::from_shared_real, |i| {
                    source.get(i).map(|value| value.1)
                })
                .await
            }
            Self::Conjugate => {
                write_same_shape(runtime, input, HalfArray::from_shared_complex, |i| {
                    source
                        .get(i)
                        .map(|&ComplexElement(real, imag)| ComplexElement(real, -imag))
                })
                .await
            }
        }
        .map(Some)
    }
}

pub(crate) async fn map_to_real(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
    map_real: impl Fn(Binary16) -> Binary16,
    map_complex: impl Fn(ComplexElement<Binary16>) -> Binary16,
) -> BuiltinResult<RootedValue> {
    if let Some(source) = input.as_real_slice() {
        return write_same_shape(runtime, input, HalfArray::from_shared_real, |index| {
            source.get(index).copied().map(&map_real)
        })
        .await;
    }
    let source = input.as_complex_slice().ok_or_else(invalid_shape)?;
    write_same_shape(runtime, input, HalfArray::from_shared_real, |index| {
        source.get(index).copied().map(&map_complex)
    })
    .await
}

async fn write_same_shape<T>(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
    wrap: impl FnOnce(
        SharedShape,
        ExactArrayStorage<T>,
    ) -> Result<HalfArray, ExactHostNumericAllocationError>,
    component: impl FnMut(usize) -> Option<T>,
) -> BuiltinResult<RootedValue> {
    let captured = capture(runtime)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    write_same_shape_captured(
        runtime,
        input,
        captured.as_ref(),
        budget.as_mut(),
        wrap,
        component,
    )
    .await
}

/// Apply a genuine real/complex operation without widening the array. The
/// source scan and final writer retain the same selected authority and budget.
pub(crate) async fn map_promoting_unary(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
    needs_complex: impl Fn(Binary16) -> bool,
    map_real: impl Fn(Binary16) -> Binary16,
    map_complex: impl Fn(ComplexElement<Binary16>) -> ComplexElement<Binary16>,
) -> BuiltinResult<RootedValue> {
    let captured = capture(runtime)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    if let Some(source) = input.as_real_slice() {
        let mut promotes = false;
        initialize(
            runtime,
            budget.as_mut(),
            &|| validate(runtime, captured.as_ref()),
            source.len(),
            |index| {
                promotes = promotes || needs_complex(source[index]);
                Ok(())
            },
        )
        .await?;
        if promotes {
            write_same_shape_captured(
                runtime,
                input,
                captured.as_ref(),
                budget.as_mut(),
                HalfArray::from_shared_complex,
                |i| {
                    source
                        .get(i)
                        .map(|&value| map_complex(ComplexElement(value, Binary16::ZERO)))
                },
            )
            .await
        } else {
            write_same_shape_captured(
                runtime,
                input,
                captured.as_ref(),
                budget.as_mut(),
                HalfArray::from_shared_real,
                |i| source.get(i).copied().map(&map_real),
            )
            .await
        }
    } else {
        let source = input.as_complex_slice().ok_or_else(invalid_shape)?;
        write_same_shape_captured(
            runtime,
            input,
            captured.as_ref(),
            budget.as_mut(),
            HalfArray::from_shared_complex,
            |i| source.get(i).copied().map(&map_complex),
        )
        .await
    }
}

async fn write_same_shape_captured<T>(
    runtime: Option<&RuntimeContext>,
    input: &HalfArray,
    captured: Option<&CapturedHostAllocation>,
    budget: Option<&mut CpuCooperationBudget>,
    wrap: impl FnOnce(
        SharedShape,
        ExactArrayStorage<T>,
    ) -> Result<HalfArray, ExactHostNumericAllocationError>,
    component: impl FnMut(usize) -> Option<T>,
) -> BuiltinResult<RootedValue> {
    validate(runtime, captured)?;
    let error = |cause| allocation(runtime, cause);
    let shape = input.shared_shape();
    let payload_bytes = ExactArrayStorage::<T>::requested_bytes(input.len())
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
    let receipt = match runtime.zip(captured) {
        Some((runtime, captured)) => captured.admit(runtime, plan).map_err(error)?,
        None => None,
    };
    let check = || {
        validate(runtime, captured)?;
        if let Some(receipt) = &receipt {
            receipt
                .checkpoint(runtime.expect("managed half arithmetic has a runtime"))
                .map_err(error)?;
        }
        Ok(())
    };
    // HalfArray owns raw numeric components only; no handle or GC edge can
    // retire while the borrowed typed backing is used across a turn.
    let data = write_components(
        runtime,
        receipt.as_ref(),
        budget,
        &check,
        input.len(),
        component,
    )
    .await?;
    let result = wrap(shape.clone(), data).map_err(|cause| error(cause.into()))?;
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
