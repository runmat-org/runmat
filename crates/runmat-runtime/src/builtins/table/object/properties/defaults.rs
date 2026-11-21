//! Build the canonical defaults after the caller has retained its columns.
//! Copy names directly into charged UTF-8 and exact array backing.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, SharedShape, StringElement, Utf8Text,
};

pub(in crate::builtins::table::object) fn admitted_default_properties(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    class: runmat_types::StaticClassIdentity,
    names: &[String],
    row_names: Option<&[String]>,
) -> BuiltinResult<RootedValue> {
    let default_axis = [
        default_row_dimension(class == TIMETABLE_CLASS),
        DEFAULT_VARIABLE_DIM_NAME,
    ];
    let variables = text_array(runtime, allocation, [1, names.len()], |i| names[i].as_str())?;
    let rows = row_names.unwrap_or_default();
    let observations = text_array(runtime, allocation, [rows.len(), 1], |i| rows[i].as_str())?;
    let dimensions = text_array(runtime, allocation, [1, 2], |i| default_axis[i])?;
    let empty_units = text_array(runtime, allocation, [1, names.len()], |_| "")?;
    let empty_descriptions = empty_units.clone();
    let description = Value::String(StringElement::Text(Utf8Text::new(String::new())));
    let userdata = empty_user_data(runtime, allocation)?;
    crate::execution::structure::construct_struct_from_fields_in_captured_context(
        runtime,
        allocation,
        [
            (VARIABLE_NAMES, &variables),
            (ROW_NAMES, &observations),
            (DIMENSION_NAMES, &dimensions),
            (VARIABLE_UNITS, &empty_units),
            (VARIABLE_DESCRIPTIONS, &empty_descriptions),
            (DESCRIPTION, &description),
            (USER_DATA, &userdata),
        ]
        .into_iter(),
    )
}

fn text_array<'a>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    shape: [usize; 2],
    text: impl Fn(usize) -> &'a str,
) -> BuiltinResult<Value> {
    let error = |cause| allocation_error(runtime, cause);
    let count = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let items = ExactArrayStorage::<StringElement>::requested_bytes(count)
        .map_err(|cause| error(cause.into()))?;
    let dimensions =
        SharedShape::requested_bytes_for_rank(shape.len()).map_err(|cause| error(cause.into()))?;
    let mut bytes = items
        .checked_add(dimensions)
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let mut claims = usize::from(items != 0) + usize::from(dimensions != 0);
    for i in 0..count {
        allocation.check(runtime).map_err(error)?;
        let text_bytes = Utf8Text::requested_bytes_for_capacity(text(i).len())
            .map_err(|cause| error(cause.into()))?;
        bytes = bytes
            .checked_add(text_bytes)
            .ok_or_else(|| error(HostAllocationError::Overflow))?;
        claims = claims
            .checked_add(usize::from(text_bytes != 0))
            .ok_or_else(|| error(HostAllocationError::Overflow))?;
    }
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?,
        claims,
    )
    .map_err(error)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(error)?;
    let receipt = allocation
        .admit(runtime, plan)
        .map_err(error)?
        .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
    let array = receipt
        .with_output_construction(runtime, |permit| {
            let mut items =
                ExactArrayStorage::try_begin(count, permit).map_err(|cause| error(cause.into()))?;
            for i in 0..count {
                allocation.check(runtime).map_err(error)?;
                let entry = Utf8Text::try_copy_str_exact_with(text(i), permit, |_| {
                    allocation.check(runtime)
                })
                .map_err(|cause| match cause {
                    ExactArrayInitializationError::Allocation(cause) => error(cause.into()),
                    ExactArrayInitializationError::Element(cause) => error(cause),
                })?;
                items
                    .try_push(StringElement::Text(entry))
                    .map_err(|_| invalid_variable("table: default text extent changed"))?;
            }
            let items = items
                .try_finish()
                .map_err(|_| invalid_variable("table: default text is incomplete"))?;
            let shape = SharedShape::new_admitted_from_slice(&shape, permit)
                .map_err(|cause| error(cause.into()))?;
            StringArray::from_admitted(items, shape).map_err(invalid_variable)
        })
        .map_err(error)??;
    Ok(Value::StringArray(array))
}

fn empty_user_data(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
) -> BuiltinResult<Value> {
    let error = |cause| allocation_error(runtime, cause);
    let retained =
        HostAllocationPlan::retained_tensor_bytes_for_dimensions(NumericDType::F64, 0, 2)
            .map_err(error)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(error)?;
    let receipt = allocation
        .admit(runtime, plan)
        .map_err(error)?
        .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
    let value = receipt
        .exact_output_tensor(runtime, NumericDType::F64, &[0, 0])
        .map_err(error)?
        .into_tensor()
        .map_err(|cause| error(cause.into()))?;
    allocation.check(runtime).map_err(error)?;
    Ok(Value::Tensor(value))
}

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:table:HostAllocation",
        "table: default Properties allocation authority changed or was insufficient",
        cause,
    )
}
