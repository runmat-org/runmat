//! Exact retained output for text transforms that select a borrowed substring.

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{
    exact_capacity_vec, ExactArrayInitializationError, ExactArrayStorage, SharedShape, StringArray,
    StringElement, Utf8Text,
};

const CHECKPOINT_CHUNK: usize = 4096;

pub(crate) fn transform_string_array_borrowed(
    runtime: Option<&RuntimeContext>,
    input: StringArray,
    select: impl for<'a> Fn(&'a str) -> &'a str,
    admission_error: impl Fn(&RuntimeContext, HostAllocationError) -> RuntimeError,
    invalid: impl Fn(String) -> RuntimeError,
) -> BuiltinResult<StringArray> {
    transform_string_array_borrowed_indexed(
        runtime,
        input,
        |_, text| select(text),
        admission_error,
        invalid,
    )
}

pub(crate) fn transform_string_array_borrowed_indexed(
    runtime: Option<&RuntimeContext>,
    input: StringArray,
    select: impl for<'a> Fn(usize, &'a str) -> &'a str,
    admission_error: impl Fn(&RuntimeContext, HostAllocationError) -> RuntimeError,
    invalid: impl Fn(String) -> RuntimeError,
) -> BuiltinResult<StringArray> {
    try_transform_string_array_borrowed_indexed(
        runtime,
        input,
        |index, text| Ok(select(index, text)),
        admission_error,
        invalid,
    )
}

/// Select a substring of each nonmissing element. A fallible selection can
/// reject a control during sizing, before retained allocation is reserved.
pub(crate) fn try_transform_string_array_borrowed_indexed(
    runtime: Option<&RuntimeContext>,
    input: StringArray,
    select: impl for<'a> Fn(usize, &'a str) -> BuiltinResult<&'a str>,
    admission_error: impl Fn(&RuntimeContext, HostAllocationError) -> RuntimeError,
    invalid: impl Fn(String) -> RuntimeError,
) -> BuiltinResult<StringArray> {
    let ordinary = || -> BuiltinResult<StringArray> {
        let values = input
            .data()
            .iter()
            .enumerate()
            .map(|(index, text)| match text.as_str() {
                Some(text) => {
                    select(index, text).map(|selected| StringElement::text(selected.to_owned()))
                }
                None => Ok(StringElement::Missing),
            })
            .collect::<BuiltinResult<_>>()?;
        StringArray::from_elements_unbounded(values, input.shape().to_vec()).map_err(&invalid)
    };
    let Some(runtime) = runtime else {
        return ordinary();
    };

    let reuse_shape = input.shape.is_admitted();
    let mut physical = ExactArrayStorage::<StringElement>::requested_bytes(input.data().len())
        .map_err(|cause| admission_error(runtime, HostAllocationError::Numeric(cause)))?;
    if !reuse_shape {
        physical = physical
            .checked_add(
                SharedShape::requested_bytes_for_rank(input.shape.len()).map_err(|cause| {
                    admission_error(runtime, HostAllocationError::Numeric(cause))
                })?,
            )
            .ok_or_else(|| admission_error(runtime, HostAllocationError::Overflow))?;
    }
    let mut claims = usize::from(!input.data().is_empty()) + usize::from(!reuse_shape);
    for (index, text) in input.data().iter().enumerate() {
        if index % CHECKPOINT_CHUNK == 0 && runtime.is_cancelled() {
            return Err(admission_error(runtime, HostAllocationError::Cancelled));
        }
        let Some(source) = text.as_str() else {
            continue;
        };
        let selected = select(index, source)?;
        if selected == source && text.has_retained_claim() {
            continue;
        }
        physical = physical
            .checked_add(
                Utf8Text::requested_bytes_for_capacity(selected.len()).map_err(|cause| {
                    admission_error(runtime, HostAllocationError::Numeric(cause))
                })?,
            )
            .ok_or_else(|| admission_error(runtime, HostAllocationError::Overflow))?;
        claims = claims
            .checked_add(usize::from(!selected.is_empty()))
            .ok_or_else(|| admission_error(runtime, HostAllocationError::Overflow))?;
    }
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(physical)
            .map_err(|_| admission_error(runtime, HostAllocationError::Overflow))?,
        claims,
    )
    .map_err(|cause| admission_error(runtime, cause))?;
    let plan =
        HostAllocationPlan::new(0, retained).map_err(|cause| admission_error(runtime, cause))?;
    let Some(receipt) = HostAllocationReceipt::admit(Some(runtime), plan)
        .map_err(|cause| admission_error(runtime, cause))?
    else {
        return ordinary();
    };

    let shape = if reuse_shape {
        input.shape.clone()
    } else {
        receipt
            .with_output_allocation(runtime, |permit| {
                SharedShape::new_admitted_from_slice(input.shape(), permit)
            })
            .map_err(|cause| admission_error(runtime, cause))?
    };
    let data = receipt
        .with_output_construction(runtime, |permit| {
            ExactArrayStorage::try_initialize(input.data().len(), permit, |index| {
                if index % CHECKPOINT_CHUNK == 0 {
                    receipt
                        .checkpoint(runtime)
                        .map_err(|cause| admission_error(runtime, cause))?;
                }
                let text = &input.data()[index];
                let Some(source) = text.as_str() else {
                    return Ok(StringElement::Missing);
                };
                let selected = select(index, source)?;
                if selected == source && text.has_retained_claim() {
                    return Ok(text.clone());
                }
                let mut bytes = exact_capacity_vec::<u8>(selected.len()).map_err(|cause| {
                    admission_error(runtime, HostAllocationError::Numeric(cause))
                })?;
                bytes.extend_from_slice(selected.as_bytes());
                // SAFETY: selected is a borrowed UTF-8 substring and its bytes
                // move unchanged into this exact-capacity backing.
                let fresh = Utf8Text::new(unsafe { String::from_utf8_unchecked(bytes) });
                fresh
                    .try_admit_exact(permit)
                    .map(StringElement::Text)
                    .map_err(|failure| {
                        admission_error(runtime, HostAllocationError::Numeric(failure.source()))
                    })
            })
        })
        .map_err(|cause| admission_error(runtime, cause))?
        .map_err(|cause| match cause {
            ExactArrayInitializationError::Allocation(cause) => {
                admission_error(runtime, HostAllocationError::Numeric(cause))
            }
            ExactArrayInitializationError::Element(error) => error,
        })?;
    receipt
        .checkpoint(runtime)
        .map_err(|cause| admission_error(runtime, cause))?;
    let output = StringArray::from_admitted(data, shape).map_err(invalid)?;
    receipt
        .checkpoint(runtime)
        .map_err(|cause| admission_error(runtime, cause))?;
    Ok(output)
}

pub(crate) fn transform_scalar_borrowed(
    runtime: Option<&RuntimeContext>,
    input: StringElement,
    select: impl for<'a> Fn(&'a str) -> &'a str,
    admission_error: impl Fn(&RuntimeContext, HostAllocationError) -> RuntimeError,
) -> BuiltinResult<StringElement> {
    try_transform_scalar_borrowed(runtime, input, |text| Ok(select(text)), admission_error)
}

pub(crate) fn try_transform_scalar_borrowed(
    runtime: Option<&RuntimeContext>,
    input: StringElement,
    select: impl for<'a> Fn(&'a str) -> BuiltinResult<&'a str>,
    admission_error: impl Fn(&RuntimeContext, HostAllocationError) -> RuntimeError,
) -> BuiltinResult<StringElement> {
    if let Some(runtime) = runtime {
        if runtime.is_cancelled() {
            return Err(admission_error(runtime, HostAllocationError::Cancelled));
        }
    }
    let Some(source) = input.as_str() else {
        return Ok(StringElement::Missing);
    };
    let selected = select(source)?;
    if selected == source && input.has_retained_claim() {
        return Ok(input);
    }
    let ordinary = || Ok(StringElement::text(selected.to_owned()));
    let Some(runtime) = runtime else {
        return ordinary();
    };
    let physical = Utf8Text::requested_bytes_for_capacity(selected.len())
        .map_err(|cause| admission_error(runtime, HostAllocationError::Numeric(cause)))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(physical)
            .map_err(|_| admission_error(runtime, HostAllocationError::Overflow))?,
        usize::from(!selected.is_empty()),
    )
    .map_err(|cause| admission_error(runtime, cause))?;
    let plan =
        HostAllocationPlan::new(0, retained).map_err(|cause| admission_error(runtime, cause))?;
    let Some(receipt) = HostAllocationReceipt::admit(Some(runtime), plan)
        .map_err(|cause| admission_error(runtime, cause))?
    else {
        return ordinary();
    };
    let output = receipt
        .with_output_construction(runtime, |permit| {
            let mut bytes =
                exact_capacity_vec::<u8>(selected.len()).map_err(HostAllocationError::Numeric)?;
            bytes.extend_from_slice(selected.as_bytes());
            // SAFETY: selected is valid UTF-8 borrowed from the source.
            Utf8Text::new(unsafe { String::from_utf8_unchecked(bytes) })
                .try_admit_exact(permit)
                .map_err(|failure| HostAllocationError::Numeric(failure.source()))
        })
        .map_err(|cause| admission_error(runtime, cause))?
        .map_err(|cause| admission_error(runtime, cause))?;
    receipt
        .checkpoint(runtime)
        .map_err(|cause| admission_error(runtime, cause))?;
    Ok(StringElement::Text(output))
}

#[cfg(test)]
mod tests;
