use super::*;
#[cfg(test)]
use runmat_builtins::BuiltinIntegerInputAvailability;
use runmat_builtins::{
    GROUPSUMMARY_INTEGER_CONTROL_EXTENSION, GROUPSUMMARY_RESIDENT_INPUT_EXTENSION,
    GRPSTATS_INTEGER_ALPHA_EXTENSION, GRPSTATS_INTEGER_DATA_EXTENSION,
    GRPSTATS_INTEGER_SELECTOR_EXTENSION, GRPSTATS_RESIDENT_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, NumericScalar};

#[runtime_builtin(
    name = "grpstats",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn grpstats_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    group: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_grpstats_extensions(&value, &group, rest.view())?;
    let value = gather_retained_value(&value, runtime.as_ref()).await?;
    let group = gather_retained_value(&group, runtime.as_ref()).await?;
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    grpstats_impl(value, group, rest.view())
}

#[runtime_builtin(
    name = "pivot",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn pivot_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    table: Value,
    rowvars: Value,
    colvars: Value,
    datavar: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let table = gather_retained_value(&table, runtime.as_ref()).await?;
    let rowvars = gather_retained_value(&rowvars, runtime.as_ref()).await?;
    let colvars = gather_retained_value(&colvars, runtime.as_ref()).await?;
    let datavar = gather_retained_value(&datavar, runtime.as_ref()).await?;
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    let method = parse_named_text_option(rest.view(), "Method", "sum", "pivot")?;
    pivot_impl(table, rowvars, colvars, datavar, &method)
}

#[runtime_builtin(
    name = "groupsummary",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn groupsummary_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    table: Value,
    groupvars: Value,
    method: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_groupsummary_extensions(&table, &groupvars, &method, rest.view())?;
    let table = gather_retained_value(&table, runtime.as_ref()).await?;
    let groupvars = gather_retained_value(&groupvars, runtime.as_ref()).await?;
    let method = gather_retained_value(&method, runtime.as_ref()).await?;
    let rest = gather_retained_values(&rest, runtime.as_ref()).await?;
    if matches!(&table, Value::Object(object) if is_tabular_object(object)) {
        groupsummary_with_numeric_bins(runtime.as_ref(), table, groupvars, method, rest).await
    } else {
        groupsummary_array(runtime.as_ref(), table, groupvars, method, rest).await
    }
}

async fn groupsummary_array(
    runtime: Option<&crate::context::RuntimeContext>,
    data: Value,
    groupvars: Value,
    method_or_bins: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let data = groupsummary_array_columns(&data, "input array")?;
    let groups = groupsummary_group_columns(groupvars)?;
    let rows = data.first().map(value_row_count).transpose()?.unwrap_or(0);
    for value in &groups {
        if value_row_count(value)? != rows {
            return Err(invalid_argument(
                "groupsummary: grouping vectors must have the same number of rows as A",
            ));
        }
    }
    let group_names = (1..=groups.len())
        .map(|index| format!("Group{index}"))
        .collect::<Vec<_>>();
    let data_names = (1..=data.len())
        .map(|index| format!("Data{index}"))
        .collect::<Vec<_>>();
    let mut names = group_names.clone();
    names.extend(data_names.iter().cloned());
    let mut columns = groups;
    columns.extend(data);
    let table = table_from_columns(names, columns)?;
    let group_selector = if group_names.len() == 1 {
        Value::from(group_names[0].as_str())
    } else {
        Value::StringArray(
            StringArray::new(group_names.clone(), vec![1, group_names.len()])
                .map_err(invalid_variable)?,
        )
    };
    let result =
        groupsummary_with_numeric_bins(runtime, table, group_selector, method_or_bins, rest)
            .await?;
    groupsummary_array_outputs(result, &group_names)
}

fn groupsummary_array_columns(value: &Value, role: &str) -> BuiltinResult<Vec<Value>> {
    match value {
        Value::Tensor(tensor) => (0..tensor.cols())
            .map(|column| groupsummary_tensor_column(tensor, column).map(Value::Tensor))
            .collect(),
        Value::Cell(cell) => {
            let mut columns = Vec::new();
            for value in cell.data().iter() {
                let mut nested = groupsummary_array_columns(value, role)?;
                columns.append(&mut nested);
            }
            if columns.is_empty() {
                return Err(invalid_argument(format!(
                    "groupsummary: {role} must contain at least one numeric column"
                )));
            }
            Ok(columns)
        }
        _ => Err(invalid_argument(format!(
            "groupsummary: {role} must be a numeric vector, matrix, or cell array of numeric arrays"
        ))),
    }
}

fn groupsummary_group_columns(value: Value) -> BuiltinResult<Vec<Value>> {
    groupsummary_array_columns(&value, "groupvars")
}

fn groupsummary_tensor_column(tensor: &Tensor, column: usize) -> BuiltinResult<Tensor> {
    let rows = tensor.rows();
    let indices = (0..rows).map(|row| row + column * rows).collect::<Vec<_>>();
    if let Some(storage) = tensor.integer_storage() {
        let exact = storage.exact_values();
        let values = indices
            .iter()
            .map(|index| {
                exact
                    .get(*index)
                    .cloned()
                    .ok_or_else(|| invalid_index("groupsummary: array column index out of bounds"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        return Tensor::new_integer(
            storage
                .from_exact_values_like(values)
                .map_err(invalid_variable)?,
            vec![rows, 1],
        )
        .map_err(invalid_variable);
    }
    if tensor.numeric_dtype() == runmat_value::NumericDType::F32 {
        return Tensor::from_f32(
            indices
                .iter()
                .map(|index| {
                    tensor
                        .numeric_value_at(*index)
                        .map(|value| value.materialize_f64() as f32)
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| invalid_index("groupsummary: array column index out of bounds"))?,
            vec![rows, 1],
        )
        .map_err(invalid_variable);
    }
    Tensor::new(
        indices
            .iter()
            .map(|index| {
                tensor
                    .numeric_value_at(*index)
                    .map(NumericScalar::materialize_f64)
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid_index("groupsummary: array column index out of bounds"))?,
        vec![rows, 1],
    )
    .map_err(invalid_variable)
}

fn groupsummary_array_outputs(result: Value, group_names: &[String]) -> BuiltinResult<Value> {
    let Value::Object(object) = result else {
        return Err(invalid_argument(
            "groupsummary: internal array summary did not produce a table",
        ));
    };
    let names = table_variable_names_from_object(&object)?;
    let variables = table_variables(&object)?;
    let group_count = variables
        .fields
        .get("GroupCount")
        .cloned()
        .ok_or_else(|| invalid_variable("groupsummary: missing GroupCount output"))?;
    let summaries = names
        .iter()
        .filter(|name| !group_names.contains(name) && name.as_str() != "GroupCount")
        .map(|name| {
            variables
                .fields
                .get(name)
                .cloned()
                .ok_or_else(|| invalid_variable("groupsummary: missing summary output"))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let summary = groupsummary_concat_columns(summaries)?;
    let groups = group_names
        .iter()
        .map(|name| {
            variables
                .fields
                .get(name)
                .cloned()
                .ok_or_else(|| invalid_variable("groupsummary: missing group output"))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let groups = if groups.len() == 1 {
        groups.into_iter().next().expect("one grouping output")
    } else {
        Value::Cell(CellArray::new(groups, 1, group_names.len()).map_err(invalid_variable)?)
    };
    groupsummary_multi_output(vec![summary, groups, group_count])
}

fn groupsummary_concat_columns(columns: Vec<Value>) -> BuiltinResult<Value> {
    let tensors = columns
        .into_iter()
        .map(|value| match value {
            Value::Tensor(tensor) => Ok(tensor),
            _ => Err(invalid_variable(
                "groupsummary: array summary methods must return numeric columns",
            )),
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let rows = tensors.first().map(Tensor::rows).unwrap_or(0);
    if tensors
        .iter()
        .any(|tensor| tensor.rows() != rows || tensor.cols() != 1)
    {
        return Err(invalid_variable(
            "groupsummary: array summary columns have incompatible sizes",
        ));
    }
    if let Some(first) = tensors.first().and_then(Tensor::integer_storage) {
        if tensors.iter().all(|tensor| {
            tensor
                .integer_storage()
                .is_some_and(|storage| storage.numeric_dtype() == first.numeric_dtype())
        }) {
            let mut values = Vec::with_capacity(rows.saturating_mul(tensors.len()));
            for tensor in &tensors {
                values.extend(
                    tensor
                        .integer_storage()
                        .expect("checked integer summary")
                        .exact_values(),
                );
            }
            return first
                .from_exact_values_like(values)
                .and_then(|storage| Tensor::new_integer(storage, vec![rows, tensors.len()]))
                .map(Value::Tensor)
                .map_err(invalid_variable);
        }
    }
    if tensors
        .iter()
        .all(|tensor| tensor.numeric_dtype() == runmat_value::NumericDType::F32)
    {
        let values = tensors
            .iter()
            .flat_map(|tensor| {
                tensor
                    .materialize_f64()
                    .into_iter()
                    .map(|value| value as f32)
            })
            .collect();
        return Tensor::from_f32(values, vec![rows, tensors.len()])
            .map(Value::Tensor)
            .map_err(invalid_variable);
    }
    let values = tensors.iter().flat_map(Tensor::materialize_f64).collect();
    Tensor::new(values, vec![rows, tensors.len()])
        .map(Value::Tensor)
        .map_err(invalid_variable)
}

fn groupsummary_multi_output(outputs: Vec<Value>) -> BuiltinResult<Value> {
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count, outputs,
        ));
    }
    Ok(outputs
        .into_iter()
        .next()
        .unwrap_or(Value::output_list(Vec::new())))
}

fn value_is_native_integer(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some())
}

fn option_name(value: &Value) -> BuiltinResult<Option<String>> {
    Ok(match value {
        Value::String(value) => value.as_str().map(str::to_owned),
        Value::CharArray(value) if value.rows == 1 => Some(
            runmat_value::decode_utf16_code_units(value.data()).map_err(|error| {
                table_error_with_source(
                    &TABLE_ERROR_INVALID_ARGUMENT,
                    format!("table option name is not valid UTF-16 text: {error}"),
                    error,
                )
            })?,
        ),
        Value::StringArray(value) if value.data().len() == 1 => {
            value.data()[0].as_str().map(str::to_owned)
        }
        _ => None,
    })
}

fn ensure_groupsummary_extensions(
    table: &Value,
    groupvars: &Value,
    method: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if groupsummary_contains_explicit_gpu(table)
        || groupsummary_contains_explicit_gpu(groupvars)
        || groupsummary_contains_explicit_gpu(method)
        || rest.iter().any(groupsummary_contains_explicit_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GROUPSUMMARY_RESIDENT_INPUT_EXTENSION,
            "groupsummary",
        )?;
    }
    let mut has_integer_extension_control = false;
    for index in 0..rest.len().saturating_sub(1) {
        let pair = rest
            .range(index..index + 2)
            .expect("bounded adjacent option view");
        if option_name(&pair[0])?.is_some_and(|name| {
            name.eq_ignore_ascii_case("IncludeMissingGroups")
                || name.eq_ignore_ascii_case("IncludeEmptyGroups")
        }) && value_is_native_integer(&pair[1])
        {
            has_integer_extension_control = true;
            break;
        }
    }
    if has_integer_extension_control {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GROUPSUMMARY_INTEGER_CONTROL_EXTENSION,
            "groupsummary",
        )?;
    }
    if groupsummary_typed_integer_scalar(method) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GROUPSUMMARY_INTEGER_CONTROL_EXTENSION,
            "groupsummary",
        )?;
    }
    Ok(())
}

fn groupsummary_typed_integer_scalar(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.len() == 1 && tensor.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if handle.shape().iter().all(|&dimension| dimension == 1) && runmat_accelerate_api::handle_integer_type(handle).is_some())
        || matches!(value, Value::Cell(cell) if cell.data().len() == 1 && groupsummary_typed_integer_scalar(&cell.data()[0]))
}

fn groupsummary_contains_explicit_gpu(value: &Value) -> bool {
    match value {
        Value::GpuTensor(handle) => runmat_accelerate_api::handle_is_explicit(handle),
        Value::Cell(cell) => cell.data().iter().any(groupsummary_contains_explicit_gpu),
        Value::Struct(value) => value
            .fields
            .values()
            .any(groupsummary_contains_explicit_gpu),
        Value::Object(value) => value
            .properties()
            .values()
            .any(groupsummary_contains_explicit_gpu),
        Value::Closure(value) => value
            .captures
            .iter()
            .any(groupsummary_contains_explicit_gpu),
        Value::OutputList(values) => values.iter().any(groupsummary_contains_explicit_gpu),
        _ => false,
    }
}

async fn groupsummary_with_numeric_bins(
    runtime: Option<&crate::context::RuntimeContext>,
    table: Value,
    groupvars: Value,
    method_or_bins: Value,
    mut rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !groupsummary_is_numeric_bins(&method_or_bins)? {
        return groupsummary_impl(table, groupvars, method_or_bins, rest.view());
    }
    if rest.is_empty() {
        return Err(invalid_argument(
            "groupsummary: a computation method must follow groupbins",
        ));
    }
    let method = rest.pop_front().expect("nonempty computation method");
    let bin_spec = match &method_or_bins {
        Value::Cell(cell) if cell.data().len() == 1 => &cell.data()[0],
        Value::Cell(_) => {
            return Err(invalid_argument(
                "groupsummary: a cell groupbins argument must contain exactly one specification for one grouping variable",
            ))
        }
        value => value,
    };
    let object = into_table_object(table, "groupsummary")?;
    let names = table_variable_names_from_object(&object)?;
    let selected = parse_variable_selector_for_object(Some(&groupvars), &object, &names)?;
    if selected.len() != 1 {
        return Err(invalid_argument(
            "groupsummary: numeric groupbins currently require one numeric grouping variable; multiple and time grouping variables are not implemented",
        ));
    }
    let variables = table_variables(&object)?;
    let group_value = variables
        .fields
        .get(&selected[0])
        .ok_or_else(|| invalid_variable("groupsummary: missing grouping variable"))?;
    let values = groupsummary_numeric_scalars(group_value)?;
    if scalar_text(bin_spec, "groupbins").is_ok_and(|text| text.eq_ignore_ascii_case("none")) {
        let (_, _, forwarded) = groupsummary_bin_options(rest, runtime).await?;
        return groupsummary_impl(Value::Object(object), groupvars, method, forwarded.view());
    }
    let (included_right, include_empty, forwarded) =
        groupsummary_bin_options(rest, runtime).await?;
    let (assignments, labels) = groupsummary_bin_assignments(&values, bin_spec, included_right)?;
    let internal = assignments
        .into_iter()
        .map(|bin| {
            bin.map(|index| {
                runmat_value::StringElement::text(format!("{index:08}|{}", labels[index]))
            })
            .unwrap_or(runmat_value::StringElement::Missing)
        })
        .collect::<Vec<_>>();
    let mut replaced = Vec::with_capacity(names.len());
    for name in &names {
        if name == &selected[0] {
            replaced.push(Value::StringArray(
                StringArray::from_elements_unbounded(internal.clone(), vec![internal.len(), 1])
                    .map_err(invalid_variable)?,
            ));
        } else {
            replaced.push(
                variables
                    .fields
                    .get(name)
                    .cloned()
                    .ok_or_else(|| invalid_variable("groupsummary: missing table variable"))?,
            );
        }
    }
    let binned_table = table_from_columns(names, replaced)?;
    let result = groupsummary_impl(binned_table, groupvars, method, forwarded.view())?;
    groupsummary_finalize_bins(result, &selected[0], &labels, include_empty)
}

fn groupsummary_is_numeric_bins(value: &Value) -> BuiltinResult<bool> {
    Ok(match value {
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) => true,
        Value::Cell(cell) if cell.data().len() == 1 => {
            groupsummary_is_numeric_bins(&cell.data()[0])?
        }
        Value::String(text) => text
            .as_str()
            .is_some_and(|text| text.eq_ignore_ascii_case("none")),
        Value::CharArray(chars) if chars.rows == 1 => {
            option_name(value)?.is_some_and(|text| text.eq_ignore_ascii_case("none"))
        }
        _ => false,
    })
}

async fn groupsummary_bin_options(
    rest: crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<(bool, bool, crate::call::BuiltinArguments)> {
    let mut included_right = false;
    let mut include_empty = false;
    let mut forwarded_count = 0usize;
    let mut index = 0;
    if let Some(value) = rest.first() {
        if !option_name(value)?.is_some_and(|name| {
            name.eq_ignore_ascii_case("IncludedEdge")
                || name.eq_ignore_ascii_case("IncludeEmptyGroups")
                || name.eq_ignore_ascii_case("IncludeMissingGroups")
        }) {
            forwarded_count += 1;
            index = 1;
        }
    }
    while index < rest.len() {
        if index + 1 >= rest.len() {
            return Err(invalid_argument(
                "groupsummary: name-value options must be provided in pairs",
            ));
        }
        let name = scalar_text(&rest[index], "groupsummary option name")?;
        if name.eq_ignore_ascii_case("IncludedEdge") {
            included_right = match scalar_text(&rest[index + 1], "IncludedEdge")?
                .to_ascii_lowercase()
                .as_str()
            {
                "left" => false,
                "right" => true,
                _ => {
                    return Err(invalid_argument(
                        "groupsummary: IncludedEdge must be 'left' or 'right'",
                    ))
                }
            };
        } else if name.eq_ignore_ascii_case("IncludeEmptyGroups") {
            include_empty = zero_one_bool_scalar(&rest[index + 1], "IncludeEmptyGroups")?;
        } else {
            forwarded_count += 2;
        }
        index += 2;
    }
    // The read-only pass above validates all pairs before destination admission.
    // Only forwarded headers are initialized; all payload/root owners stay shared.
    let has_selector = match rest.first() {
        Some(value) => !option_name(value)?.is_some_and(|name| {
            name.eq_ignore_ascii_case("IncludedEdge")
                || name.eq_ignore_ascii_case("IncludeEmptyGroups")
                || name.eq_ignore_ascii_case("IncludeMissingGroups")
        }),
        None => false,
    };
    let mut cursor = 0usize;
    let mut pair_value = false;
    let forwarded = rest
        .try_map_preserving_roots_async(forwarded_count, runtime, async |_| {
            if has_selector && cursor == 0 {
                cursor = 1;
                return Ok(rest[0].clone());
            }
            loop {
                if pair_value {
                    let value = rest[cursor].clone();
                    cursor += 1;
                    pair_value = false;
                    return Ok(value);
                }
                let name = scalar_text(&rest[cursor], "groupsummary option name")?;
                if name.eq_ignore_ascii_case("IncludedEdge")
                    || name.eq_ignore_ascii_case("IncludeEmptyGroups")
                {
                    cursor += 2;
                    continue;
                }
                let value = rest[cursor].clone();
                cursor += 1;
                pair_value = true;
                return Ok(value);
            }
        })
        .await?;
    Ok((included_right, include_empty, forwarded))
}

fn groupsummary_numeric_scalars(value: &Value) -> BuiltinResult<Vec<NumericScalar>> {
    match value {
        Value::Tensor(tensor) => (0..tensor.len())
            .map(|index| {
                tensor
                    .numeric_value_at(index)
                    .ok_or_else(|| invalid_argument("groupsummary: invalid numeric grouping value"))
            })
            .collect(),
        Value::Num(value) => Ok(vec![NumericScalar::F64(*value)]),
        Value::Int(value) => Ok(vec![NumericScalar::from(value.clone())]),
        _ => Err(invalid_argument(
            "groupsummary: numeric groupbins require a numeric grouping variable",
        )),
    }
}

fn groupsummary_bin_assignments(
    values: &[NumericScalar],
    spec: &Value,
    included_right: bool,
) -> BuiltinResult<(Vec<Option<usize>>, Vec<String>)> {
    if scalar_text(spec, "groupbins").is_ok_and(|text| text.eq_ignore_ascii_case("none")) {
        return Err(invalid_argument(
            "groupsummary: 'none' groupbins does not transform numeric groups; use the ordinary method form",
        ));
    }
    if groupsummary_is_bin_count(spec) {
        let count = groupsummary_bin_count(spec)?;
        return groupsummary_equal_count_bins(values, count, included_right);
    }
    let edges = groupsummary_numeric_scalars(spec)?;
    if edges.len() < 2 {
        return Err(invalid_argument(
            "groupsummary: numeric bin edges must contain at least two values",
        ));
    }
    for pair in edges.windows(2) {
        if groupsummary_compare_numeric(pair[0], pair[1]) != Some(Ordering::Less) {
            return Err(invalid_argument(
                "groupsummary: numeric bin edges must be finite and strictly increasing",
            ));
        }
    }
    let labels = (0..edges.len() - 1)
        .map(|index| {
            groupsummary_edge_label(
                edges[index],
                edges[index + 1],
                index,
                edges.len() - 1,
                included_right,
            )
        })
        .collect::<Vec<_>>();
    let assignments = values
        .iter()
        .map(|value| groupsummary_find_edge_bin(*value, &edges, included_right))
        .collect();
    Ok((assignments, labels))
}

fn groupsummary_is_bin_count(value: &Value) -> bool {
    matches!(value, Value::Num(value) if value.is_finite() && *value > 0.0 && value.fract() == 0.0)
        || matches!(value, Value::Int(value) if value.try_to_usize().is_some_and(|value| value > 0))
        || matches!(value, Value::Tensor(tensor) if tensor.len() == 1)
}

fn groupsummary_bin_count(value: &Value) -> BuiltinResult<usize> {
    let parsed = match value {
        Value::Int(value) => value.try_to_usize(),
        Value::Num(value) if value.is_finite() && *value > 0.0 && value.fract() == 0.0 => {
            Some(*value as usize)
        }
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .integer_storage()
            .and_then(|storage| storage.value_at(0))
            .and_then(|value| value.try_to_usize())
            .or_else(|| {
                let value = tensor.materialize_f64()[0];
                (value.is_finite() && value > 0.0 && value.fract() == 0.0).then_some(value as usize)
            }),
        _ => None,
    };
    parsed
        .filter(|value| *value > 0 && *value <= 1_000_000)
        .ok_or_else(|| {
            invalid_argument(
                "groupsummary: number of bins must be a positive integer no greater than 1000000",
            )
        })
}

fn groupsummary_numeric_integer(value: NumericScalar) -> Option<i128> {
    value.into_int_value().map(|value| match value {
        IntValue::I8(value) => i128::from(value),
        IntValue::I16(value) => i128::from(value),
        IntValue::I32(value) => i128::from(value),
        IntValue::I64(value) => i128::from(value),
        IntValue::U8(value) => i128::from(value),
        IntValue::U16(value) => i128::from(value),
        IntValue::U32(value) => i128::from(value),
        IntValue::U64(value) => i128::from(value),
    })
}

fn groupsummary_compare_numeric(left: NumericScalar, right: NumericScalar) -> Option<Ordering> {
    match (
        groupsummary_numeric_integer(left),
        groupsummary_numeric_integer(right),
    ) {
        (Some(left), Some(right)) => Some(left.cmp(&right)),
        (Some(left), None) => groupsummary_compare_integer_float(left, right.materialize_f64()),
        (None, Some(right)) => {
            groupsummary_compare_integer_float(right, left.materialize_f64()).map(Ordering::reverse)
        }
        (None, None) => left.materialize_f64().partial_cmp(&right.materialize_f64()),
    }
}

fn groupsummary_compare_integer_float(integer: i128, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if float == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    let truncated = float.trunc();
    if truncated < i128::MIN as f64 {
        return Some(Ordering::Greater);
    }
    if truncated > i128::MAX as f64 {
        return Some(Ordering::Less);
    }
    let ordering = integer.cmp(&(truncated as i128));
    if ordering == Ordering::Equal && float.fract() != 0.0 {
        Some(if float.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    } else {
        Some(ordering)
    }
}

fn groupsummary_find_edge_bin(
    value: NumericScalar,
    edges: &[NumericScalar],
    included_right: bool,
) -> Option<usize> {
    groupsummary_compare_numeric(value, value)?;
    for index in 0..edges.len() - 1 {
        let lower = groupsummary_compare_numeric(value, edges[index])?;
        let upper = groupsummary_compare_numeric(value, edges[index + 1])?;
        let hit = if included_right {
            (lower == Ordering::Greater || (index == 0 && lower == Ordering::Equal))
                && upper != Ordering::Greater
        } else {
            lower != Ordering::Less
                && (upper == Ordering::Less
                    || (index + 2 == edges.len() && upper == Ordering::Equal))
        };
        if hit {
            return Some(index);
        }
    }
    None
}

fn groupsummary_equal_count_bins(
    values: &[NumericScalar],
    count: usize,
    included_right: bool,
) -> BuiltinResult<(Vec<Option<usize>>, Vec<String>)> {
    let mut finite = values
        .iter()
        .copied()
        .filter(|value| groupsummary_compare_numeric(*value, *value).is_some())
        .collect::<Vec<_>>();
    finite.sort_by(|left, right| {
        groupsummary_compare_numeric(*left, *right).unwrap_or(Ordering::Equal)
    });
    let Some(minimum) = finite.first().copied() else {
        return Ok((
            vec![None; values.len()],
            (1..=count).map(|index| format!("bin{index}")).collect(),
        ));
    };
    let maximum = *finite.last().expect("nonempty finite grouping values");
    let assignments = if let (Some(minimum), Some(maximum)) = (
        groupsummary_numeric_integer(minimum),
        groupsummary_numeric_integer(maximum),
    ) {
        let range = (maximum - minimum) as u128;
        values
            .iter()
            .map(|value| {
                let value = groupsummary_numeric_integer(*value)?;
                if range == 0 {
                    return Some(0);
                }
                let delta = (value - minimum) as u128;
                let scaled = delta * count as u128;
                let index = if included_right && delta > 0 {
                    scaled.div_ceil(range).saturating_sub(1)
                } else {
                    scaled / range
                };
                Some((index as usize).min(count - 1))
            })
            .collect()
    } else {
        let minimum = minimum.materialize_f64();
        let maximum = maximum.materialize_f64();
        values
            .iter()
            .map(|value| {
                let value = value.materialize_f64();
                if !value.is_finite() {
                    None
                } else if minimum == maximum {
                    Some(0)
                } else {
                    let scaled = (value - minimum) * count as f64 / (maximum - minimum);
                    let index = if included_right && value > minimum {
                        scaled.ceil() - 1.0
                    } else {
                        scaled.floor()
                    };
                    Some((index.max(0.0) as usize).min(count - 1))
                }
            })
            .collect()
    };
    Ok((
        assignments,
        (1..=count).map(|index| format!("bin{index}")).collect(),
    ))
}

fn groupsummary_scalar_label(value: NumericScalar) -> String {
    value
        .into_int_value()
        .map(|value| match value {
            IntValue::I8(value) => value.to_string(),
            IntValue::I16(value) => value.to_string(),
            IntValue::I32(value) => value.to_string(),
            IntValue::I64(value) => value.to_string(),
            IntValue::U8(value) => value.to_string(),
            IntValue::U16(value) => value.to_string(),
            IntValue::U32(value) => value.to_string(),
            IntValue::U64(value) => value.to_string(),
        })
        .unwrap_or_else(|| format_key_number(value.materialize_f64()))
}

fn groupsummary_edge_label(
    lower: NumericScalar,
    upper: NumericScalar,
    index: usize,
    count: usize,
    included_right: bool,
) -> String {
    let lower = groupsummary_scalar_label(lower);
    let upper = groupsummary_scalar_label(upper);
    if included_right {
        format!("{}{lower}, {upper}]", if index == 0 { "[" } else { "(" })
    } else {
        format!(
            "[{lower}, {upper}{}",
            if index + 1 == count { "]" } else { ")" }
        )
    }
}

fn groupsummary_finalize_bins(
    result: Value,
    group_name: &str,
    labels: &[String],
    include_empty: bool,
) -> BuiltinResult<Value> {
    let Value::Object(object) = result else {
        return Err(invalid_argument("groupsummary: expected table result"));
    };
    let names = table_variable_names_from_object(&object)?;
    let variables = table_variables(&object)?;
    let Value::StringArray(groups) = variables
        .fields
        .get(group_name)
        .ok_or_else(|| invalid_variable("groupsummary: missing output grouping variable"))?
    else {
        return Err(invalid_variable(
            "groupsummary: invalid binned grouping output",
        ));
    };
    let existing = groups
        .data()
        .iter()
        .enumerate()
        .map(|(row, label)| (label.clone(), row))
        .collect::<BTreeMap<_, _>>();
    let mut desired = labels
        .iter()
        .enumerate()
        .map(|(index, label)| {
            (
                runmat_value::StringElement::text(format!("{index:08}|{label}")),
                runmat_value::StringElement::text(label.clone()),
            )
        })
        .filter(|(internal, _)| include_empty || existing.contains_key(internal))
        .collect::<Vec<_>>();
    if existing.contains_key(&runmat_value::StringElement::Missing) {
        desired.push((
            runmat_value::StringElement::Missing,
            runmat_value::StringElement::Missing,
        ));
    }
    let mut output = Vec::with_capacity(names.len());
    for name in &names {
        if name == group_name {
            output.push(Value::StringArray(
                StringArray::from_elements_unbounded(
                    desired.iter().map(|(_, label)| label.clone()).collect(),
                    vec![desired.len(), 1],
                )
                .map_err(invalid_variable)?,
            ));
            continue;
        }
        let value = variables
            .fields
            .get(name)
            .ok_or_else(|| invalid_variable("groupsummary: missing output variable"))?;
        let Value::Tensor(tensor) = value else {
            return Err(invalid_variable(
                "groupsummary: binned output supports numeric summary variables",
            ));
        };
        if tensor.integer_storage().is_some()
            && desired
                .iter()
                .any(|(internal, _)| !existing.contains_key(internal))
        {
            return Err(invalid_argument(
                "groupsummary: empty binned groups for integer-class min/max are not implemented because the public fill class is unresolved",
            ));
        }
        if tensor.integer_storage().is_some() {
            let rows = desired
                .iter()
                .filter_map(|(internal, _)| existing.get(internal).copied())
                .collect::<Vec<_>>();
            output.push(select_rows(value, &rows)?);
        } else {
            let values = desired
                .iter()
                .map(|(internal, _)| {
                    existing
                        .get(internal)
                        .map(|row| tensor.materialize_f64()[*row])
                        .unwrap_or_else(|| if name == "GroupCount" { 0.0 } else { f64::NAN })
                })
                .collect::<Vec<_>>();
            output.push(Value::Tensor(
                Tensor::new(values, vec![desired.len(), 1]).map_err(invalid_variable)?,
            ));
        }
    }
    table_from_columns(names, output)
}

fn ensure_grpstats_extensions(
    value: &Value,
    group: &Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if crate::value_contains_gpu(value)
        || crate::value_contains_gpu(group)
        || rest.iter().any(crate::value_contains_gpu)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GRPSTATS_RESIDENT_INPUT_EXTENSION,
            "grpstats",
        )?;
    }
    let table_input = matches!(value, Value::Object(object) if is_tabular_object(object));
    if !table_input && value_is_native_integer(value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GRPSTATS_INTEGER_DATA_EXTENSION,
            "grpstats",
        )?;
    }
    if rest.first().is_some_and(value_is_native_integer) || has_integer_option(&rest, "Alpha")? {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GRPSTATS_INTEGER_ALPHA_EXTENSION,
            "grpstats",
        )?;
    }
    if table_input && (value_is_native_integer(group) || has_integer_option(&rest, "DataVars")?) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &GRPSTATS_INTEGER_SELECTOR_EXTENSION,
            "grpstats",
        )?;
    }
    Ok(())
}

fn has_integer_option(
    rest: &crate::call::FunctionArgumentView<'_>,
    expected: &str,
) -> BuiltinResult<bool> {
    for index in 0..rest.len().saturating_sub(1) {
        let pair = rest
            .range(index..index + 2)
            .expect("bounded adjacent option view");
        if option_name(&pair[0])?.is_some_and(|name| name.eq_ignore_ascii_case(expected))
            && value_is_native_integer(&pair[1])
        {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod integer_compatibility_tests;
