//! Decode primitive table columns without dispatching external class methods.
use super::*;
use crate::builtins::table::{
    empty_table_with_rows, table_from_columns_with_properties, table_height,
};
use runmat_value::NumericStorage;

fn invalid() -> crate::RuntimeError {
    load_error("load: invalid or unsupported MCOS table properties")
}

fn extent(a: &MatArray) -> BuiltinResult<usize> {
    if let MatData::Numeric {
        real: NumericStorage::F64(data),
        imag: None,
    } = &a.data
    {
        if let [n] = data.as_slice() {
            if a.dims == [1, 1] && *n >= 0.0 && *n < usize::MAX as f64 && n.fract() == 0.0 {
                return Ok(*n as usize);
            }
        }
    }
    Err(invalid())
}

fn vector(a: MatArray) -> BuiltinResult<Vec<MatArray>> {
    if let MatData::Cell { elements } = a.data {
        if a.dims == [1, elements.len()]
            || a.dims == [elements.len(), 1]
            || (elements.is_empty() && a.dims == [0, 0])
        {
            return Ok(elements);
        }
    }
    Err(invalid())
}

fn labels(a: MatArray) -> BuiltinResult<Vec<String>> {
    let labels = vector(a)?
        .into_iter()
        .map(|v| {
            if let MatData::Char { data } = v.data {
                if v.dims == [1, data.len()] && !data.is_empty() {
                    return String::from_utf16(&data).map_err(|_| invalid());
                }
            }
            Err(invalid())
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    if labels
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len()
        != labels.len()
    {
        return Err(invalid());
    }
    Ok(labels)
}

// Restore public metadata through the table owner's validation path.
fn properties(a: MatArray) -> BuiltinResult<Vec<(String, Value)>> {
    let mut updates = Vec::new();
    let MatData::Struct {
        field_names,
        field_values,
    } = a.data
    else {
        return Err(invalid());
    };
    if a.dims != [1, 1] || field_names.len() != field_values.len() {
        return Err(invalid());
    }
    for (name, v) in field_names.into_iter().zip(field_values) {
        let supported = match name.as_str() {
            "DimensionNames" => labels(v)? == ["Row", "Variables"],
            "versionSavedFrom" | "VersionSavedFrom" => extent(&v)? > 0,
            "minCompatibleVersion" => extent(&v)? <= 4,
            "useVariableNamesOriginal"
            | "useDimensionNamesOriginal"
            | "useVariableNames2048"
            | "useDimensionNames2048" => {
                matches!(v.data,MatData::Logical{data} if data==[0])
            }
            "CustomProps" | "VariableCustomProps" => {
                matches!(v.data,MatData::Struct{field_names,field_values} if field_names.is_empty() && field_values.is_empty())
            }
            "Description" | "UserData" | "VariableDescriptions" | "VariableUnits" => {
                if !v.dims.contains(&0) {
                    if contains_mat_object(&v)
                        || (name == "Description" && !matches!(&v.data, MatData::Char { .. }))
                    {
                        return Err(invalid());
                    }
                    updates.push((name.clone(), decoder::mat_array_to_value(v)?));
                }
                true
            }
            "DimensionNamesOriginal"
            | "DimensionNames2048"
            | "VariableContinuity"
            | "VariableNamesOriginal"
            | "VariableNames2048"
            | "incompatibilityMsg" => v.dims.contains(&0),
            _ => false,
        };
        if !supported {
            return Err(load_error(format!(
                "load: unsupported table property {name}"
            )));
        }
    }
    Ok(updates)
}

pub(super) fn restore(
    fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    restore_with_endpoints(fields, runtime, None)
}

pub(super) fn restore_with_endpoints(
    fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
    endpoints: Option<MatArray>,
) -> BuiltinResult<RootedValue> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "load",
        "table MAT restoration requires owned columns",
    )?;
    let [data, names, rows, cols, row_names, ndims, props]: [MatArray; 7] =
        fields.try_into().map_err(|_| invalid())?;
    let height = extent(&rows)?;
    let width = extent(&cols)?;
    let mut names = labels(names)?;
    let rows = labels(row_names)?;
    let mut data = vector(data)?;
    if extent(&ndims)? != 2
        || width != data.len()
        || width != names.len()
        || (!rows.is_empty() && rows.len() != height)
        || data.iter().any(contains_mat_object)
    {
        return Err(invalid());
    }
    let updates = properties(props)?;
    if let Some(ends) = endpoints {
        if ends.dims != [height, 2] || names.iter().any(|n| n == "EndNodes") {
            return Err(invalid());
        }
        names.insert(0, "EndNodes".into());
        data.insert(0, ends);
    }
    let columns = data
        .into_iter()
        .map(decoder::mat_array_to_value)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let mut result = if names.is_empty() && rows.is_empty() {
        empty_table_with_rows(height)?
    } else {
        table_from_columns_with_properties(names, columns, (!rows.is_empty()).then_some(rows))?
    };
    let Value::Object(obj) = &mut result else {
        return Err(invalid());
    };
    if table_height(obj)? != height {
        return Err(invalid());
    }
    if !updates.is_empty() {
        crate::builtins::table::restore_mat_properties(runtime, obj, updates)?;
    }
    RootedValue::in_optional_context(result, runtime)
}

pub(super) async fn restore_timetable(
    fields: Vec<MatArray>,
    runtime: Option<&crate::context::RuntimeContext>,
    authority: &MatDatetimeReadAuthority,
) -> BuiltinResult<RootedValue> {
    let [record]: [MatArray; 1] = fields.try_into().map_err(|_| invalid())?;
    let MatData::Struct {
        field_names,
        field_values,
    } = record.data
    else {
        return Err(invalid());
    };
    if record.dims != [1, 1] || field_names.len() != field_values.len() {
        return Err(invalid());
    }
    let count = field_names.len();
    let mut props: std::collections::HashMap<_, _> =
        field_names.into_iter().zip(field_values).collect();
    if props.len() != count {
        return Err(invalid());
    }
    let mut take = |key: &str| props.remove(key).ok_or_else(invalid);
    let names = labels(take("varNames")?)?;
    let data = vector(take("data")?)?;
    let height = extent(&take("numRows")?)?;
    let width = extent(&take("numVars")?)?;
    let times = take("rowTimes")?;
    if extent(&take("numDims")?)? != 2
        || labels(take("dimNames")?)? != ["Time", "Variables"]
        || names.len() != width
        || data.len() != width
        || data.iter().any(contains_mat_object)
    {
        return Err(invalid());
    }
    for (name, v) in props {
        let valid = match name.as_str() {
            "minCompatibleVersion" => extent(&v)? <= 2,
            "versionSavedFrom" => extent(&v)? > 0,
            "useDimNamesOrig" | "useVarNamesOrig" => {
                matches!(v.data,MatData::Logical{data} if data==[0])
            }
            "CustomProps" | "VariableCustomProps" => {
                matches!(v.data,MatData::Struct{field_names,..} if field_names.is_empty())
            }
            "arrayProps" => {
                matches!(v.data,MatData::Struct{field_values,..} if field_values.iter().all(|a|a.dims.contains(&0) || matches!(&a.data,MatData::Struct{field_names,..} if field_names.is_empty())))
            }
            "timeEvents" | "varContinuity" | "varUnits" | "varDescriptions" | "dimNamesOrig"
            | "varNamesOrig" | "incompatibilityMsg" => v.dims.contains(&0),
            _ => false,
        };
        if !valid {
            return Err(invalid());
        }
    }
    let MatData::McosProperties {
        name: name @ ("datetime" | "duration"),
        fields,
    } = times.data
    else {
        return Err(invalid());
    };
    let times = restore_time_fields(name, fields, runtime, authority).await?;
    let columns = data
        .into_iter()
        .map(decoder::mat_array_to_value)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let table = if names.is_empty() {
        empty_table_with_rows(height)?
    } else {
        table_from_columns_with_properties(names, columns, None)?
    };
    let Value::Object(obj) = &table else {
        return Err(invalid());
    };
    if table_height(obj)? != height {
        return Err(invalid());
    }
    let args = [table, Value::string("RowTimes"), times.value().clone()];
    match runtime {
        Some(runtime) => {
            crate::dispatcher::call_builtin_async_in_context(runtime, "table2timetable", &args)
                .await
        }
        None => crate::dispatcher::call_builtin_async("table2timetable", &args).await,
    }
}
