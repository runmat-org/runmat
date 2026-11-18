//! Transform source observations through the shared exact-key grouping engine.

use crate::builtins::common::grouping_keys::{GroupIndex, KeyOrder};
use crate::builtins::table::{
    is_tabular_object, parse_data_variable_selector, publish_variable_changes,
    select_rows_in_context, table_height, table_variable_names_from_object, table_variables_ref,
    value_row_count,
};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValues, RootedValuesBuilder};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, IntValue, Value};

use super::variables::{build_index, columns_from_value, GroupColumn};

mod bins;
mod method;
mod options;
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
            return transform_table(runtime, object, &grouping, &controls, &transform)
                .await
                .and_then(|out| finish(runtime, requested, out, None));
        }
    }
    let groups = crate::gather_if_needed_async(&grouping).await?;
    let columns = columns_from_value("groups", groups, true)
        .map_err(|cause| cause.attach(invalid("grouptransform: invalid grouping vectors")))?;
    let prepared = bins::prepare(runtime, columns, &controls, false).await?;
    let columns = &prepared.columns;
    let rows = value_row_count(data.value())?;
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
    let index = build_index(columns, false, KeyOrder::Sorted)
        .map_err(|cause| cause.attach(invalid("grouptransform: grouping failed")))?;
    if index.ids.iter().any(|id| id.is_nan()) {
        return Err(invalid(
            "grouptransform: missing group keys and out-of-bin rows are not supported",
        ));
    }
    Ok(index)
}

async fn transform_table(
    runtime: Option<&RuntimeContext>,
    source: &runmat_value::ObjectInstance,
    group_selector: &Value,
    controls: &Controls<'_>,
    method: &Method,
) -> BuiltinResult<RootedValue> {
    let names = table_variable_names_from_object(source)?;
    let grouping = parse_data_variable_selector(runtime, group_selector, source, &names).await?;
    let selected = match controls.data {
        Some(selector) => parse_data_variable_selector(runtime, selector, source, &names).await?,
        None => names
            .iter()
            .filter(|name| !grouping.contains(name))
            .cloned()
            .collect(),
    };
    if selected.iter().any(|name| grouping.contains(name)) {
        return Err(invalid(
            "grouptransform: a grouping variable cannot also be a data variable",
        ));
    }
    let variables = table_variables_ref(source)?
        .ok_or_else(|| invalid("grouptransform: table variables are missing"))?;
    let find = |name: &str| {
        variables
            .fields
            .get(name)
            .ok_or_else(|| invalid(format!("grouptransform: unknown variable '{name}'")))
    };
    let mut columns = Vec::with_capacity(grouping.len());
    for name in &grouping {
        let value = crate::gather_if_needed_async(find(name)?).await?;
        columns.push(
            GroupColumn::vector(name.clone(), value).map_err(|cause| {
                cause.attach(invalid("grouptransform: invalid grouping variable"))
            })?,
        );
    }
    let prepared = bins::prepare(runtime, columns, controls, true).await?;
    let index = observation_groups(&prepared.columns, table_height(source)?)?;
    let mut results = Vec::with_capacity(selected.len());
    for name in selected {
        let input = RootedValue::in_optional_context(
            crate::gather_if_needed_async(find(&name)?).await?,
            runtime,
        )?;
        let result = transform_rows(runtime, input.value(), &index, method).await?;
        results.push((name, result));
    }
    let mut added = Vec::new();
    let replacements = if controls.replace {
        results.as_slice()
    } else {
        added.extend(
            results
                .iter()
                .map(|(name, result)| (format!("{}_{name}", method.name()), result)),
        );
        &[]
    };
    added.extend(
        prepared
            .labels
            .iter()
            .map(|(name, value)| (name.clone(), value)),
    );
    publish_variable_changes(runtime, source, replacements, &added)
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
        let result = transform_rows(runtime, value.value(), index, method).await?;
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

async fn transform_rows(
    runtime: Option<&RuntimeContext>,
    data: &Value,
    index: &GroupIndex,
    method: &Method,
) -> BuiltinResult<RootedValue> {
    if index.row_groups.is_empty() {
        return RootedValue::in_optional_context(data.clone(), runtime);
    }
    let mut packed = RootedValuesBuilder::with_capacity(index.row_groups.len());
    let mut order = vec![0; index.ids.len()];
    let mut packed_row = 0;
    let mut cooperation = runtime.map(RuntimeContext::cpu_cooperation);
    for rows in &index.row_groups {
        let group = RootedValue::in_optional_context(
            select_rows_in_context(runtime, data, rows)?,
            runtime,
        )?;
        let result = method.apply(runtime, group).await?;
        let result =
            match value_row_count(result.value())? {
                count if count == rows.len() => result,
                1 => repeat_result_row(runtime, result.value(), rows.len()).await?,
                _ => return Err(invalid(
                    "grouptransform: the result must have one row or one row per group observation",
                )),
            };
        packed
            .push(result.value().clone())
            .map_err(|cause| cause.into_runtime_error())?;
        for &row in rows {
            order[row] = packed_row;
            packed_row += 1;
        }
        if let Some(service) = &mut cooperation {
            service
                .checkpoint(rows.len() as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(runtime))?;
        }
    }
    let packed = packed
        .finish()
        .map_err(|cause| cause.into_runtime_error())?;
    let packed =
        crate::dispatcher::call_retained_builtin_single("vertcat", packed.into(), runtime).await?;
    RootedValue::in_optional_context(
        select_rows_in_context(runtime, packed.value(), &order)?,
        runtime,
    )
}

async fn repeat_result_row(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    rows: usize,
) -> BuiltinResult<RootedValue> {
    match value {
        // Scalars have no row storage for the column gather to index. Let the
        // array replication owner materialize the column with its exact class.
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Complex(_, _)
        | Value::String(_)
        | Value::Struct(_) => {
            let rows = u64::try_from(rows)
                .map_err(|_| invalid("grouptransform: result row count exceeds the size limit"))?;
            builtin(
                runtime,
                "repmat",
                vec![
                    value.clone(),
                    Value::Int(IntValue::U64(rows)),
                    Value::Num(1.0),
                ],
            )
            .await
        }
        _ => RootedValue::in_optional_context(
            select_rows_in_context(runtime, value, &vec![0; rows])?,
            runtime,
        ),
    }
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
