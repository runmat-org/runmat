//! Build the canonical defaults after the caller has retained its columns.
//! Text lists are admitted cell arrays of character vectors.
use super::*;
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::execution::RootedValue;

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
    let list = |shape: [usize; 2], text: &dyn Fn(usize) -> String| {
        allocation
            .check(runtime)
            .map_err(|cause| allocation_error(runtime, cause))?;
        text_list_cell(Some(runtime), shape, |index| {
            Ok(std::borrow::Cow::Owned(text(index)))
        })
    };
    let variables = list([1, names.len()], &|i| names[i].clone())?;
    let rows = row_names.unwrap_or_default();
    let observations = if rows.is_empty() {
        list([0, 0], &|_| String::new())?
    } else {
        list([rows.len(), 1], &|i| rows[i].clone())?
    };
    let dimensions = list([1, 2], &|i| default_axis[i].to_owned())?;
    let empty_units = list([0, 0], &|_| String::new())?;
    let empty_descriptions = list([0, 0], &|_| String::new())?;
    let description = empty_character_vector(Some(runtime))?;
    let userdata = empty_user_data(runtime, allocation)?;
    let (variables, observations, dimensions, empty_units, empty_descriptions) = (
        variables.value(),
        observations.value(),
        dimensions.value(),
        empty_units.value(),
        empty_descriptions.value(),
    );
    crate::execution::structure::construct_struct_from_fields_in_captured_context(
        runtime,
        allocation,
        [
            (VARIABLE_NAMES, variables),
            (ROW_NAMES, observations),
            (DIMENSION_NAMES, dimensions),
            (VARIABLE_UNITS, empty_units),
            (VARIABLE_DESCRIPTIONS, empty_descriptions),
            (DESCRIPTION, &description),
            (USER_DATA, &userdata),
        ]
        .into_iter(),
    )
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
