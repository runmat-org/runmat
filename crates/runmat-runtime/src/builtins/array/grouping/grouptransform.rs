//! Transform source observations through the shared exact-key grouping engine.

use crate::builtins::common::grouping_keys::{GroupIndex, KeyOrder};
use crate::builtins::table::{is_tabular_object, value_row_count};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValues, RootedValuesBuilder};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Value};

use super::variables::{build_index, columns_for_observations, GroupColumn};

mod bins;
mod method;
mod options;
mod rows;
mod table;
use method::Method;
use options::Controls;

fn invalid(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("grouptransform")
        .with_identifier("RunMat:grouptransform:InvalidInput")
        .build()
}

#[runtime_builtin(
    name = "grouptransform",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::grouping::grouptransform",
    context = true
)]
async fn grouptransform_builtin(
    runtime: Option<RuntimeContext>,
    data: Value,
    grouping: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let table = matches!(&data, Value::Object(object) if is_tabular_object(object));
    let requested = crate::output_count::current_output_count_in(runtime);
    if requested.is_some_and(|count| count > if table { 1 } else { 2 }) {
        return Err(invalid("grouptransform: too many outputs for this input"));
    }
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "grouptransform",
        "group planning needs an unrestricted workspace",
    )?;
    let controls = Controls::parse(rest.view(), table)?;
    let transform = Method::select(runtime, controls.method)?;
    let data =
        RootedValue::in_optional_context(crate::gather_if_needed_async(&data).await?, runtime)?;
    if let Value::Object(object) = data.value() {
        if is_tabular_object(object) {
            return table::transform(runtime, object, &grouping, &controls, &transform)
                .await
                .and_then(|out| finish(runtime, requested, out, None));
        }
    }
    let rows = value_row_count(data.value())?;
    let groups = crate::gather_if_needed_async(&grouping).await?;
    let columns = columns_for_observations("groups", groups, rows)
        .map_err(|cause| cause.attach(invalid("grouptransform: invalid grouping vectors")))?;
    let prepared = bins::prepare(runtime, columns, &controls, false).await?;
    let columns = &prepared.columns;
    let index = observation_groups(columns, rows)?;
    let output = transform_array(runtime, &data, &index, &transform, controls.replace).await?;
    let grouping = if requested == Some(2) {
        if let [column] = columns.as_slice() {
            Some(column.value().clone())
        } else {
            let count = columns.len();
            let values = columns
                .iter()
                .map(|column| column.value().clone())
                .collect();
            Some(Value::Cell(
                CellArray::new(values, 1, count).map_err(invalid)?,
            ))
        }
    } else {
        None
    };
    finish(runtime, requested, output, grouping)
}

fn finish(
    runtime: Option<&RuntimeContext>,
    requested: Option<usize>,
    result: RootedValue,
    grouping: Option<Value>,
) -> BuiltinResult<RootedValue> {
    match requested {
        None => Ok(result),
        Some(0) => RootedValue::in_optional_context(Value::output_list(Vec::new()), runtime),
        Some(_) => {
            let mut outputs = vec![result.value().clone()];
            outputs.extend(grouping);
            RootedValue::in_optional_context(Value::output_list(outputs), runtime)
        }
    }
}

fn observation_groups(columns: &[GroupColumn], rows: usize) -> BuiltinResult<GroupIndex> {
    if columns.iter().any(|column| column.rows != rows) {
        return Err(invalid(
            "grouptransform: grouping vectors must have one entry per data row",
        ));
    }
    // grouptransform has no IncludeMissingGroups option; like the
    // groupsummary/groupcounts default, rows with a missing grouping value
    // (NaN, NaT, <undefined>, <missing>, or a value outside every bin) form
    // one group of their own and are transformed with each other.
    build_index(columns, true, KeyOrder::Sorted)
        .map_err(|cause| cause.attach(invalid("grouptransform: grouping failed")))
}

async fn transform_array(
    runtime: Option<&RuntimeContext>,
    data: &RootedValue,
    index: &GroupIndex,
    method: &Method,
    replace: bool,
) -> BuiltinResult<RootedValue> {
    let width = array_width(data.value())?;
    if width == 0 {
        return RootedValue::in_optional_context(data.value().clone(), runtime);
    }
    let mut outputs = RootedValuesBuilder::with_capacity(width + usize::from(!replace));
    if !replace {
        outputs
            .push(data.value().clone())
            .map_err(|cause| cause.into_runtime_error())?;
    }
    for column in 0..width {
        let value = if width == 1 {
            data.value().clone()
        } else {
            super::splitapply::select_columns(data.value(), &[column])?
        };
        let value = RootedValue::in_optional_context(value, runtime)?;
        let result = rows::transform(runtime, value.value(), index, method).await?;
        outputs
            .push(result.value().clone())
            .map_err(|cause| cause.into_runtime_error())?;
    }
    let values = outputs
        .finish()
        .map_err(|cause| cause.into_runtime_error())?;
    crate::dispatcher::call_retained_builtin_single("horzcat", values.into(), runtime).await
}

fn array_width(value: &Value) -> BuiltinResult<usize> {
    let dimensions = match value {
        Value::Tensor(value) => value.shape(),
        Value::ComplexTensor(value) => value.shape(),
        Value::LogicalArray(value) => value.shape.as_slice(),
        Value::Cell(value) => value.shape.as_slice(),
        Value::StringArray(value) => value.shape.as_slice(),
        Value::CharArray(value) => return Ok(value.cols),
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_) => return Ok(1),
        _ => {
            return Err(invalid(
                "grouptransform: expected a matrix or column vector",
            ))
        }
    };
    if dimensions
        .get(2..)
        .unwrap_or_default()
        .iter()
        .any(|&size| size != 1)
    {
        return Err(invalid("grouptransform: data must be two-dimensional"));
    }
    Ok(dimensions.get(1).copied().unwrap_or(1))
}

async fn builtin(
    runtime: Option<&RuntimeContext>,
    name: &str,
    values: Vec<Value>,
) -> BuiltinResult<RootedValue> {
    let arguments = RootedValues::new(values).map_err(|cause| cause.into_runtime_error())?;
    crate::dispatcher::call_retained_builtin_single(name, arguments.into(), runtime).await
}

#[cfg(test)]
mod tests;
