//! Shared column-major geometry for admitted numerical and Layer assembly.

use super::*;
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
    HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use crate::execution::object_array::{Class, ObjectArrayConstruction};
use runmat_value::{ExactHostLogicalTensorAllocation, NumericScalar, Value};

const CHECKPOINT_CHUNK: usize = 4096;

mod authored_objects;
mod build_tasks;
mod character;
mod complex;
mod layers;
mod mapped;
mod strings;
mod testing_objects;
pub(super) use authored_objects::{authored_object_class, authored_objects};
pub(super) use build_tasks::{build_tasks, is_build_task_value};
pub(super) use character::character;
pub(super) use complex::complex;
pub(super) use layers::{is_layer_value, layers};
pub(crate) use mapped::mapped_column_codes;
pub(super) use strings::strings;
pub(super) use testing_objects::{is_testing_object, testing_objects};

pub(super) fn admission_error(
    context: &RuntimeContext,
    cause: HostAllocationError,
) -> RuntimeError {
    build_runtime_error(format!("cat: host allocation: {cause}"))
        .with_builtin(BUILTIN_NAME)
        .with_identifier(format!(
            "{}:{}",
            context.error_namespace(),
            cause.runtime_identifier_suffix()
        ))
        .with_source(cause)
        .build()
}

fn source_shape(value: &Value) -> BuiltinResult<&[usize]> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.shape()),
        Value::ComplexTensor(tensor) => Ok(tensor.shape()),
        Value::LogicalArray(array) => Ok(&array.shape),
        Value::StringArray(array) => Ok(array.shape()),
        Value::ObjectArray(array) => Ok(array.shape()),
        Value::Object(_) | Value::HandleObject(_) => Ok(&[1, 1]),
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_) => Ok(&[1, 1]),
        _ => Err(cat_err(
            "cat: selected numerical owner received a nonnumerical input",
        )),
    }
}

fn source_len(value: &Value) -> BuiltinResult<usize> {
    match value {
        Value::Tensor(tensor) => Ok(tensor.len()),
        Value::ComplexTensor(tensor) => Ok(tensor.len()),
        Value::LogicalArray(array) => Ok(array.data.len()),
        Value::StringArray(array) => Ok(array.data().len()),
        Value::ObjectArray(array) => Ok(array.len()),
        Value::Object(_) | Value::HandleObject(_) => Ok(1),
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_) => Ok(1),
        _ => Err(cat_err(
            "cat: selected numerical owner received a nonnumerical input",
        )),
    }
}

fn checked_extent_product(extents: &[usize]) -> Option<usize> {
    if extents.contains(&0) {
        Some(0)
    } else {
        checked_product(extents)
    }
}

fn extent(value: &Value, axis: usize) -> BuiltinResult<usize> {
    Ok(source_shape(value)?.get(axis).copied().unwrap_or(1))
}

fn active(value: &Value, has_nonempty: bool) -> BuiltinResult<bool> {
    Ok(!has_nonempty || !source_shape(value)?.contains(&0))
}

fn output_extent(
    values: FunctionArgumentView<'_>,
    axis: usize,
    concat_axis: usize,
    has_nonempty: bool,
) -> BuiltinResult<usize> {
    let mut first = None;
    let mut sum = 0usize;
    for (index, value) in values.iter().enumerate() {
        if !active(value, has_nonempty)? {
            continue;
        }
        let current = extent(value, axis)?;
        if axis == concat_axis {
            sum = sum
                .checked_add(current)
                .ok_or_else(|| cat_err("cat: concatenated dimension exceeds maximum size"))?;
        } else if let Some(expected) = first {
            if current != expected {
                return Err(cat_err(format!(
                    "cat: dimension {} mismatch between input 1 and input {}",
                    axis + 1,
                    index + 1
                )));
            }
        } else {
            first = Some(current);
        }
    }
    Ok(if axis == concat_axis {
        sum
    } else {
        first.unwrap_or(1)
    })
}

fn source_scalar(value: &Value, index: usize) -> BuiltinResult<NumericScalar> {
    let scalar = match value {
        Value::Tensor(tensor) => tensor.host_buffer().value_at(index),
        Value::LogicalArray(array) => array
            .data
            .get(index)
            .copied()
            .map(|value| NumericScalar::F64(f64::from(value))),
        Value::Num(value) if index == 0 => Some(NumericScalar::F64(*value)),
        Value::Int(value) if index == 0 => Some(NumericScalar::from(value.clone())),
        Value::Bool(value) if index == 0 => Some(NumericScalar::F64(f64::from(u8::from(*value)))),
        _ => None,
    };
    scalar.ok_or_else(|| cat_err("cat: source geometry changed during numerical assembly"))
}

fn convert_scalar(
    scalar: NumericScalar,
    dtype: NumericDType,
    integer: Option<IntegerClass>,
) -> NumericScalar {
    if scalar.numeric_dtype() == dtype {
        return scalar;
    }
    if let Some(target) = integer {
        let converted = match scalar.into_int_value() {
            Some(value) => target.cast_int(&value),
            None => target.cast_scalar(scalar.materialize_f64()),
        };
        NumericScalar::from(converted)
    } else if dtype == NumericDType::F32 {
        NumericScalar::F32(scalar.materialize_f64() as f32)
    } else {
        NumericScalar::F64(scalar.materialize_f64())
    }
}

struct CatGeometry {
    rank: usize,
    output_rank: usize,
    len: usize,
    has_nonempty: bool,
}

fn inspect_geometry(
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<CatGeometry> {
    let mut has_nonempty = false;
    let mut rank = dim_zero
        .checked_add(1)
        .ok_or_else(|| cat_err("cat: dimension exceeds maximum size"))?;
    for value in values {
        let shape = source_shape(value)?;
        has_nonempty |= !shape.contains(&0);
        rank = rank.max(shape.len());
    }
    let mut has_zero = false;
    for axis in 0..rank {
        has_zero |= output_extent(values, axis, dim_zero, has_nonempty)? == 0;
    }
    let mut len = 1usize;
    if has_zero {
        len = 0;
    } else {
        for axis in 0..rank {
            len = len
                .checked_mul(output_extent(values, axis, dim_zero, has_nonempty)?)
                .ok_or_else(|| cat_err("cat: resulting array exceeds maximum size"))?;
        }
    }
    for value in values {
        let shape = source_shape(value)?;
        let count = if shape.contains(&0) {
            0
        } else {
            checked_product(shape)
                .ok_or_else(|| cat_err("cat: input dimensions exceed maximum size"))?
        };
        if count != source_len(value)? {
            return Err(cat_err(
                "cat: input shape does not match its numerical payload",
            ));
        }
    }
    let minimum_rank = (dim_zero + 1).max(2).min(rank);
    let mut output_rank = minimum_rank;
    for axis in minimum_rank..rank {
        if output_extent(values, axis, dim_zero, has_nonempty)? != 1 {
            output_rank = axis + 1;
        }
    }
    Ok(CatGeometry {
        rank,
        output_rank,
        len,
        has_nonempty,
    })
}

fn fill_elements(
    mut checkpoint: impl FnMut() -> BuiltinResult<()>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
    shape: &[usize],
    geometry: &CatGeometry,
    mut write: impl FnMut(usize, &Value, usize) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    if geometry.len == 0 {
        return checkpoint();
    }
    let mut destination = 0usize;
    for chunk in source_chunks(dim_zero, values, shape, geometry)? {
        let (_, value, source) = chunk?;
        for source_index in source {
            if destination.is_multiple_of(CHECKPOINT_CHUNK) {
                checkpoint()?;
            }
            write(destination, value, source_index)?;
            destination += 1;
        }
    }
    if destination != geometry.len {
        return Err(cat_err("cat: assembly did not fill admitted output"));
    }
    checkpoint()
}

type SourceChunk<'a> = (usize, &'a Value, std::ops::Range<usize>);

fn source_chunks<'a>(
    dim_zero: usize,
    values: FunctionArgumentView<'a>,
    shape: &[usize],
    geometry: &CatGeometry,
) -> BuiltinResult<impl Iterator<Item = BuiltinResult<SourceChunk<'a>>> + 'a> {
    let inner = if dim_zero == 0 {
        1
    } else {
        checked_extent_product(&shape[..dim_zero])
            .ok_or_else(|| cat_err("cat: inner dimension overflow"))?
    };
    let outer = if dim_zero + 1 >= geometry.rank {
        1
    } else {
        checked_extent_product(&shape[dim_zero + 1..])
            .ok_or_else(|| cat_err("cat: outer dimension overflow"))?
    };
    let has_nonempty = geometry.has_nonempty;
    Ok((0..outer).flat_map(move |outer_index| {
        values
            .iter()
            .enumerate()
            .filter_map(move |(ordinal, value)| {
                let selected: BuiltinResult<Option<SourceChunk<'a>>> = (|| {
                    if !active(value, has_nonempty)? {
                        return Ok(None);
                    }
                    let chunk = extent(value, dim_zero)?
                        .checked_mul(inner)
                        .ok_or_else(|| cat_err("cat: source chunk size overflow"))?;
                    let offset = outer_index
                        .checked_mul(chunk)
                        .ok_or_else(|| cat_err("cat: source offset overflow"))?;
                    let end = offset
                        .checked_add(chunk)
                        .ok_or_else(|| cat_err("cat: source range overflow"))?;
                    Ok(Some((ordinal, value, offset..end)))
                })();
                selected.transpose()
            })
    }))
}

fn object_element(source: &Value, index: usize) -> BuiltinResult<&Value> {
    match source {
        Value::ObjectArray(array) => array.data().get(index),
        Value::Object(_) | Value::HandleObject(_) if index == 0 => Some(source),
        _ => None,
    }
    .ok_or_else(|| cat_err("cat: selected object array source element is missing"))
}

fn concatenate_objects(
    runtime: Option<&RuntimeContext>,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
    geometry: &CatGeometry,
    class: Class<'_>,
    mut element: impl FnMut(&Value, usize) -> BuiltinResult<&Value>,
) -> BuiltinResult<Value> {
    let allocation = |cause| match runtime {
        Some(context) => admission_error(context, cause),
        None => cat_err(format!("cat: host allocation: {cause}")),
    };
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(geometry.rank).map_err(allocation)?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(scratch, 0).map_err(allocation)?,
    )
    .map_err(allocation)?;
    let mut assemble = |shape: &mut [usize]| -> BuiltinResult<Value> {
        for (axis, extent) in shape.iter_mut().enumerate() {
            *extent = output_extent(values, axis, dim_zero, geometry.has_nonempty)?;
        }
        let mut output = ObjectArrayConstruction::new(
            runtime,
            class,
            geometry.len,
            &shape[..geometry.output_rank],
            std::iter::empty(),
            matches!(class, Class::Name(_)),
        )?;
        fill_elements(
            || Ok(()), // Each destination push checks the exact owner.
            dim_zero,
            values,
            shape,
            geometry,
            |_, source, index| output.push(element(source, index)?.clone()),
        )?;
        output.finish_value()
    };
    match receipt {
        Some(receipt) => {
            let context = runtime.expect("managed concatenation context");
            let mut scratch = receipt
                .temporary_typed::<usize>(context, geometry.rank)
                .map_err(allocation)?;
            assemble(scratch.as_mut_slice())
        }
        None => assemble(&mut vec![0; geometry.rank]),
    }
}

pub(super) fn numeric(
    context: &RuntimeContext,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let captured = CapturedHostAllocation::capture(context)
        .map_err(|cause| admission_error(context, cause))?;
    numeric_captured(context, &captured, dim_zero, values)
}

pub(super) fn numeric_captured(
    context: &RuntimeContext,
    captured: &CapturedHostAllocation,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let integer = leftmost_integer_target(values);
    let dtype = integer.map(NumericDType::from).unwrap_or_else(|| {
        if values.iter().any(|value| {
            matches!(value, Value::Tensor(tensor) if tensor.numeric_dtype() == NumericDType::F32)
        }) {
            NumericDType::F32
        } else {
            NumericDType::F64
        }
    });
    let geometry = inspect_geometry(dim_zero, values)?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(geometry.rank)
        .map_err(|cause| admission_error(context, cause))?;
    let retained = HostAllocationPlan::retained_tensor_bytes_for_dimensions(
        dtype,
        geometry.len,
        geometry.output_rank,
    )
    .map_err(|cause| admission_error(context, cause))?;
    let plan = HostAllocationPlan::new(scratch, retained)
        .map_err(|cause| admission_error(context, cause))?;
    let receipt = admit_captured(context, captured, plan)?;
    let mut shape = receipt
        .temporary_typed::<usize>(context, geometry.rank)
        .map_err(|cause| admission_error(context, cause))?;
    for axis in 0..geometry.rank {
        shape.as_mut_slice()[axis] = output_extent(values, axis, dim_zero, geometry.has_nonempty)?;
    }
    let mut output = receipt
        .exact_output_tensor(context, dtype, &shape.as_slice()[..geometry.output_rank])
        .map_err(|cause| admission_error(context, cause))?;
    fill_elements(
        || {
            receipt
                .checkpoint(context)
                .map_err(|cause| admission_error(context, cause))
        },
        dim_zero,
        values,
        shape.as_slice(),
        &geometry,
        |destination, value, source_index| {
            output
                .set_value(
                    destination,
                    convert_scalar(source_scalar(value, source_index)?, dtype, integer),
                )
                .map_err(cat_err)
        },
    )?;
    output
        .into_tensor()
        .map(tensor::tensor_into_value)
        .map_err(|cause| cat_err(format!("cat: {cause}")))
}

pub(super) fn logical(
    context: &RuntimeContext,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let captured = CapturedHostAllocation::capture(context)
        .map_err(|cause| admission_error(context, cause))?;
    logical_captured(context, &captured, dim_zero, values)
}

pub(super) fn logical_captured(
    context: &RuntimeContext,
    captured: &CapturedHostAllocation,
    dim_zero: usize,
    values: FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let geometry = inspect_geometry(dim_zero, values)?;
    let raw = ExactHostLogicalTensorAllocation::requested_bytes_for_dimensions(
        geometry.len,
        geometry.output_rank,
    )
    .map_err(|cause| admission_error(context, HostAllocationError::Numeric(cause)))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(raw).map_err(|_| admission_error(context, HostAllocationError::Overflow))?,
        ExactHostLogicalTensorAllocation::retained_claim_count(),
    )
    .map_err(|cause| admission_error(context, cause))?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(geometry.rank)
        .map_err(|cause| admission_error(context, cause))?;
    let plan = HostAllocationPlan::new(scratch, retained)
        .map_err(|cause| admission_error(context, cause))?;
    let receipt = admit_captured(context, captured, plan)?;
    let mut shape = receipt
        .temporary_typed::<usize>(context, geometry.rank)
        .map_err(|cause| admission_error(context, cause))?;
    for axis in 0..geometry.rank {
        shape.as_mut_slice()[axis] = output_extent(values, axis, dim_zero, geometry.has_nonempty)?;
    }
    let mut output = receipt
        .with_output_allocation(context, |permit| {
            ExactHostLogicalTensorAllocation::new(&shape.as_slice()[..geometry.output_rank], permit)
        })
        .map_err(|cause| admission_error(context, cause))?;
    fill_elements(
        || {
            receipt
                .checkpoint(context)
                .map_err(|cause| admission_error(context, cause))
        },
        dim_zero,
        values,
        shape.as_slice(),
        &geometry,
        |destination, value, source_index| {
            let element = match value {
                Value::Bool(element) if source_index == 0 => u8::from(*element),
                Value::LogicalArray(array) => *array.data.get(source_index).ok_or_else(|| {
                    cat_err("cat: logical source geometry changed during assembly")
                })?,
                _ => {
                    return Err(cat_err(
                        "cat: selected logical owner received nonlogical input",
                    ))
                }
            };
            output.as_mut_slice()[destination] = element;
            Ok(())
        },
    )?;
    output
        .into_array()
        .map(Value::LogicalArray)
        .map_err(|cause| admission_error(context, HostAllocationError::Numeric(cause)))
}

fn admit_captured(
    context: &RuntimeContext,
    captured: &CapturedHostAllocation,
    plan: HostAllocationPlan,
) -> BuiltinResult<HostAllocationReceipt> {
    captured
        .admit(context, plan)
        .map_err(|cause| admission_error(context, cause))?
        .ok_or_else(|| admission_error(context, HostAllocationError::MissingManagedOwner))
}

#[cfg(test)]
mod tests;
