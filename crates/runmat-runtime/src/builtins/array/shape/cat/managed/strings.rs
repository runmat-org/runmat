//! Exact column-major output for already measured homogeneous string inputs.
use super::*;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, SharedShape, StringElement, Utf8Text,
};

pub(in crate::builtins::array::shape::cat) fn strings(
    context: &RuntimeContext,
    captured: &CapturedHostAllocation,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let error = |cause| admission_error(context, cause);
    let overflow = || error(HostAllocationError::Overflow);
    let geometry = inspect_geometry(dim_zero, values)?;
    let items = ExactArrayStorage::<StringElement>::requested_bytes(geometry.len)
        .map_err(|cause| error(cause.into()))?;
    let shape = SharedShape::requested_bytes_for_rank(geometry.output_rank)
        .map_err(|cause| error(cause.into()))?;
    let mut bytes = items.checked_add(shape).ok_or_else(overflow)?;
    let mut claims = usize::from(items != 0) + usize::from(shape != 0);
    for value in values {
        captured.check(context).map_err(error)?;
        if let Value::StringArray(array) = value {
            array.validate_layout().map_err(cat_err)?;
        }
        for item in string_items(value)? {
            captured.check(context).map_err(error)?;
            if let Some(text) = item.text_ref().filter(|text| !text.has_retained_claim()) {
                let owned = Utf8Text::requested_bytes_for_capacity(text.len())
                    .map_err(|cause| error(cause.into()))?;
                bytes = bytes.checked_add(owned).ok_or_else(overflow)?;
                claims = claims
                    .checked_add(usize::from(owned != 0))
                    .ok_or_else(overflow)?;
            }
        }
    }
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(bytes).map_err(|_| overflow())?,
        claims,
    )
    .map_err(error)?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(geometry.rank).map_err(error)?;
    let receipt = admit_captured(
        context,
        captured,
        HostAllocationPlan::new(scratch, retained).map_err(error)?,
    )?;
    let mut shape = receipt
        .temporary_typed::<usize>(context, geometry.rank)
        .map_err(error)?;
    for axis in 0..geometry.rank {
        shape.as_mut_slice()[axis] = output_extent(values, axis, dim_zero, geometry.has_nonempty)?;
    }
    let result = receipt
        .with_output_construction(context, |permit| {
            let mut output = ExactArrayStorage::try_begin(geometry.len, permit)
                .map_err(|cause| error(cause.into()))?;
            fill_elements(
                || receipt.checkpoint(context).map_err(error),
                dim_zero,
                values,
                shape.as_slice(),
                &geometry,
                |_, value, index| {
                    let entry = string_items(value)?
                        .get(index)
                        .ok_or_else(|| cat_err("cat: string column changed its admitted extent"))?;
                    let retained = match entry {
                        StringElement::Text(text)
                            if !text.has_retained_claim() && text.capacity() != 0 =>
                        {
                            StringElement::Text(
                                Utf8Text::try_copy_str_exact_with(text.as_str(), permit, |_| {
                                    receipt.checkpoint(context)
                                })
                                .map_err(|cause| match cause {
                                    ExactArrayInitializationError::Allocation(cause) => {
                                        error(cause.into())
                                    }
                                    ExactArrayInitializationError::Element(cause) => error(cause),
                                })?,
                            )
                        }
                        _ => entry.clone(),
                    };
                    output
                        .try_push(retained)
                        .map_err(|_| cat_err("cat: string output exceeds its admitted extent"))
                },
            )?;
            let output = output
                .try_finish()
                .map_err(|_| cat_err("cat: unfilled string output"))?;
            let shape = SharedShape::new_admitted_from_slice(
                &shape.as_slice()[..geometry.output_rank],
                permit,
            )
            .map_err(|cause| error(cause.into()))?;
            StringArray::from_admitted(output, shape)
                .map(Value::StringArray)
                .map_err(cat_err)
        })
        .map_err(error)??;
    captured.check(context).map_err(error)?;
    Ok(result)
}

fn string_items(value: &Value) -> BuiltinResult<&[StringElement]> {
    match value {
        Value::Object(obj) if obj.is_class(runmat_types::standard::MISSING) => {
            const MISSING: &[StringElement] = &[StringElement::Missing];
            Ok(MISSING)
        }
        Value::String(element) => Ok(std::slice::from_ref(element)),
        Value::StringArray(array) => Ok(array.data()),
        _ => Err(cat_err("cat: measured string columns must be homogeneous")),
    }
}
