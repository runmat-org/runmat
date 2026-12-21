use super::selectors::parse_row_selector_for_object;
use super::*;

pub(in crate::builtins::table) fn table_member_get(
    object: &ObjectInstance,
    payload: &Value,
) -> BuiltinResult<Value> {
    let name = scalar_text(payload, "table member")?;
    if name == PROPERTIES_MEMBER {
        return table_public_properties(object).map(Value::Struct);
    }
    if object.is_class(TIMETABLE_CLASS) {
        let props = table_public_properties(object)?;
        let time_dimension_name = timetable_row_dimension_name(object)?;
        if name == ROW_TIMES || name == time_dimension_name {
            if let Some(row_times) = props.fields.get(ROW_TIMES).cloned() {
                return Ok(row_times);
            }
        }
    }
    let variables = table_variables(object)?;
    variables.fields.get(&name).cloned().ok_or_else(|| {
        crate::runtime_error::matlab_error(
            invalid_variable(format!("Unrecognized table variable name '{name}'.")),
            "table:UnrecognizedVarName",
        )
    })
}

pub(in crate::builtins::table) fn table_member_set(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    field: &str,
    rhs: Value,
) -> BuiltinResult<()> {
    if field == PROPERTIES_MEMBER {
        let Value::Struct(props) = rhs else {
            return Err(invalid_variable(
                "table: Properties assignment expects a scalar struct",
            ));
        };
        apply_properties(runtime, object, props)?;
        return Ok(());
    }
    if deletion_rhs(&rhs) {
        let mut names = table_variable_names_from_object(object)?;
        let i = names
            .iter()
            .position(|v| v == field)
            .ok_or_else(|| invalid_variable(format!("table: unrecognized variable '{field}'")))?;
        names.remove(i);
        let value = project_variables(runtime, object, names)?;
        *object = into_table_object(value, "table variable deletion")?;
        return Ok(());
    }
    let variables = table_variables(object)?;
    let mut names = table_variable_names_from_object(object)?;
    let height = table_height(object)?;
    let rhs_rows = value_row_count(&rhs)?;
    if variables.fields.is_empty() && height != 0 {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "table",
            "first-column variable-name metadata requires an unrestricted workspace",
        )?;
    }
    if (!variables.fields.is_empty() || height != 0) && rhs_rows != height {
        return Err(invalid_variable(format!(
            "table: variable '{field}' has {rhs_rows} rows but table has {height}"
        )));
    }
    if !variables.fields.contains_key(field) {
        names.push(field.to_string());
    }
    let (variables, _variable_roots) = replace_struct_fields(runtime, &variables, &[(field, rhs)])?;
    let props = table_public_properties(object)?;
    let (props, _property_roots) = updated_variable_metadata_names(runtime, &props, names)?;
    let updates = [
        (TABLE_VARIABLES_FIELD, Value::Struct(variables)),
        (TABLE_PROPERTIES_FIELD, Value::Struct(props.clone())),
        (PROPERTIES_MEMBER, Value::Struct(props)),
    ];
    let mut destination = object.clone();
    remove_obsolete_height(runtime, &mut destination, 1, rhs_rows)?;
    replace_table_properties(
        runtime,
        &mut destination,
        updates.iter().map(|(name, value)| (*name, value)),
    )?;
    validate_tabular_geometry(&destination)?;
    if custom::has_properties(object) {
        let width = table_width(object)?;
        if table_width(&destination)? > width {
            let order = (0..width)
                .map(Some)
                .chain(std::iter::once(None))
                .collect::<Vec<_>>();
            custom::project(runtime, object, &mut destination, &order)?;
        }
    }
    *object = destination;
    Ok(())
}

#[cfg(test)]
pub(in crate::builtins::table) fn table_paren_get(
    object: &ObjectInstance,
    payload: &Value,
) -> BuiltinResult<Value> {
    table_paren_get_in_context(None, object, payload)
}

pub(in crate::builtins::table) fn table_paren_get_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    payload: &Value,
) -> BuiltinResult<Value> {
    let selectors = selector_values(payload)?;
    let rows = parse_row_selector_for_object(runtime, selectors.first(), object)?;
    let variable_names = table_variable_names_from_object(object)?;
    let selected_names =
        parse_variable_selector_for_object(selectors.get(1), object, &variable_names)?;
    project_selection(runtime, object, selected_names, &rows)
}

fn deletion_rhs(value: &Value) -> bool {
    matches!(value,Value::Tensor(t) if t.shape()==[0,0] && t.numeric_dtype()==runmat_value::NumericDType::F64)
}

fn project_variables(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    names: Vec<String>,
) -> BuiltinResult<Value> {
    let variables = table_variables(object)?;
    let columns = names
        .iter()
        .map(|name| {
            variables
                .fields
                .get(name)
                .cloned()
                .ok_or_else(|| invalid_variable("table: missing variable"))
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let row_names = table_public_properties(object)?
        .fields
        .get(ROW_NAMES)
        .map(|v| text_list_names(v, ROW_NAMES))
        .transpose()?
        .filter(|n| !n.is_empty());
    table_from_columns_like(runtime, object, names, columns, row_names, None)
}

pub(super) fn project_selection(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    selected_names: Vec<String>,
    rows: &[usize],
) -> BuiltinResult<Value> {
    let variables = table_variables(object)?;
    let mut out = Vec::with_capacity(selected_names.len());
    for name in &selected_names {
        let value = variables
            .fields
            .get(name)
            .ok_or_else(|| invalid_variable(format!("table: missing variable '{name}'")))?;
        out.push(select_rows(value, rows)?);
    }
    subset_tabular_object_in_context(runtime, object, selected_names, out, rows)
}

pub(in crate::builtins::table) fn subset_tabular_object_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &ObjectInstance,
    names: Vec<String>,
    columns: Vec<Value>,
    rows: &[usize],
) -> BuiltinResult<Value> {
    let row_names = selected_row_names(source, rows)?;
    table_from_columns_like(runtime, source, names, columns, row_names, Some(rows))
}

pub(in crate::builtins::table) fn table_brace_get(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    payload: &Value,
) -> BuiltinResult<Value> {
    // Row/variable selector vectors and subset metadata still use the
    // ordinary indexing owner, including the empty-width Tensor shape below.
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "table.subsref",
        "table brace selector and subset metadata require an unrestricted workspace",
    )?;
    let subset = table_paren_get_in_context(runtime, object, payload)?;
    let object = into_table_object(subset, "table brace indexing")?;
    let variables = table_variables(&object)?;
    if variables.fields.is_empty() {
        return Tensor::new(Vec::new(), vec![table_height(&object)?, 0])
            .map(Value::Tensor)
            .map_err(invalid_variable);
    }
    if variables.fields.len() == 1 {
        return variables
            .fields
            .values()
            .next()
            .cloned()
            .ok_or_else(|| invalid_variable("table: missing selected variable"));
    }
    let values = variables.fields.values().collect::<Vec<_>>();
    if values.iter().all(|value| matches!(value, Value::Tensor(_))) {
        return concatenate_numeric_columns(&values);
    }
    CellArray::new(
        values.into_iter().cloned().collect(),
        1,
        variables.fields.len(),
    )
    .map(Value::Cell)
    .map_err(|err| invalid_variable(format!("table: {err}")))
}

pub(in crate::builtins::table) async fn table_cell_assign(
    runtime: Option<&crate::context::RuntimeContext>,
    object: ObjectInstance,
    payload: &Value,
    cells: CellArray,
) -> BuiltinResult<Value> {
    let selectors = selector_values(payload)?;
    if selectors.len() != 2 || cells.shape().len() != 2 {
        return Err(invalid_index(
            "table: expected two subscripts and a cell matrix",
        ));
    }
    let names = table_variable_names_from_object(&object)?;
    let selected = parse_variable_selector_for_object(selectors.get(1), &object, &names)?;
    if selected.len() != cells.cols {
        return Err(invalid_variable(
            "table: cell columns must match the selected variables",
        ));
    }
    let height = table_height(&object)?;
    let append = if matches!(
        selectors.first(),
        Some(Value::Num(_) | Value::Int(_) | Value::Tensor(_))
    ) {
        let limit = height
            .checked_add(cells.rows)
            .ok_or_else(|| invalid_index("table: row count overflow"))?;
        let rows = super::selectors::parse_row_selector(selectors.first(), limit)?;
        !rows.is_empty() && rows.into_iter().eq(height..limit)
    } else {
        false
    };
    if append && (selected.len() != names.len() || object.is_class(TIMETABLE_CLASS)) {
        return Err(invalid_index(
            "table: appending cells requires complete table rows",
        ));
    }
    let (labels, _lease) =
        text_list_from_names(runtime, [1, selected.len()], &selected)?.into_value_and_lease();
    let options = crate::call::BuiltinArguments::from_borrowed(
        &[Value::from("VariableNames"), labels],
        runtime,
    )?;
    let rhs = crate::builtins::table::builtins::conversions::constructors::cell2table_builtin(
        runtime.cloned(),
        Value::Cell(cells),
        options,
    )
    .await?;
    if append {
        let inputs =
            crate::call::BuiltinArguments::from_borrowed(&[Value::Object(object), rhs], runtime)?;
        return crate::builtins::table::builtins::join_rows(runtime, inputs.view()).await;
    }
    table_paren_assign(runtime, object, payload, rhs)
}

pub(in crate::builtins::table) fn table_paren_assign(
    runtime: Option<&crate::context::RuntimeContext>,
    mut object: ObjectInstance,
    payload: &Value,
    rhs: Value,
) -> BuiltinResult<Value> {
    let selectors = selector_values(payload)?;
    let rows = parse_row_selector_for_object(runtime, selectors.first(), &object)?;
    let variable_names = table_variable_names_from_object(&object)?;
    let selected_names =
        parse_variable_selector_for_object(selectors.get(1), &object, &variable_names)?;
    if deletion_rhs(&rhs) {
        use super::selectors::is_colon_selector;
        if selectors.len() != 2 {
            return Err(invalid_index("table: deletion requires two subscripts"));
        }
        if is_colon_selector(&selectors[1]) {
            let mut keep = vec![true; table_height(&object)?];
            for row in rows {
                *keep
                    .get_mut(row)
                    .ok_or_else(|| invalid_index("table: row out of range"))? = false;
            }
            let remaining = keep
                .into_iter()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i))
                .collect::<Vec<_>>();
            return project_selection(runtime, &object, variable_names, &remaining);
        }
        if is_colon_selector(&selectors[0]) {
            let removed = selected_names
                .into_iter()
                .collect::<std::collections::HashSet<_>>();
            let columns = variable_names
                .into_iter()
                .filter(|n| !removed.contains(n))
                .collect();
            return project_variables(runtime, &object, columns);
        }
        return Err(invalid_index("table: delete whole rows or whole variables"));
    }
    let rhs_table = into_table_object(rhs, "table paren assignment")?;
    let rhs_names = table_variable_names_from_object(&rhs_table)?;
    if selected_names.len() != rhs_names.len() {
        return Err(invalid_variable(
            "table: assignment variable count must match selected variables",
        ));
    }
    let mut variables = table_variables(&object)?;
    let rhs_variables = table_variables(&rhs_table)?;
    for (target_name, rhs_name) in selected_names.iter().zip(rhs_names.iter()) {
        let current =
            variables.fields.get(target_name).cloned().ok_or_else(|| {
                invalid_variable(format!("table: missing variable '{target_name}'"))
            })?;
        let rhs_col =
            rhs_variables.fields.get(rhs_name).cloned().ok_or_else(|| {
                invalid_variable(format!("table: missing rhs variable '{rhs_name}'"))
            })?;
        let replacement = assign_rows(current, &rows, rhs_col)?;
        let (next, _roots) =
            replace_struct_fields(runtime, &variables, &[(target_name.as_str(), replacement)])?;
        variables = next;
    }
    replace_table_property(
        runtime,
        &mut object,
        TABLE_VARIABLES_FIELD,
        Value::Struct(variables),
    )?;
    Ok(Value::Object(object))
}

pub(in crate::builtins::table) fn table_brace_assign(
    runtime: Option<&crate::context::RuntimeContext>,
    mut object: ObjectInstance,
    payload: &Value,
    rhs: Value,
) -> BuiltinResult<Value> {
    let selectors = selector_values(payload)?;
    let rows = parse_row_selector_for_object(runtime, selectors.first(), &object)?;
    let variable_names = table_variable_names_from_object(&object)?;
    let selected_names =
        parse_variable_selector_for_object(selectors.get(1), &object, &variable_names)?;
    if selected_names.len() != 1 {
        return Err(invalid_variable(
            "table: brace assignment supports one variable at a time",
        ));
    }
    let variables = table_variables(&object)?;
    let target = selected_names[0].clone();
    let current = variables
        .fields
        .get(&target)
        .cloned()
        .ok_or_else(|| invalid_variable(format!("table: missing variable '{target}'")))?;
    let replacement = assign_rows(current, &rows, rhs)?;
    let (variables, _roots) =
        replace_struct_fields(runtime, &variables, &[(target.as_str(), replacement)])?;
    replace_table_property(
        runtime,
        &mut object,
        TABLE_VARIABLES_FIELD,
        Value::Struct(variables),
    )?;
    Ok(Value::Object(object))
}

pub(in crate::builtins::table) fn selector_values(payload: &Value) -> BuiltinResult<Vec<Value>> {
    match payload {
        Value::Cell(cell) => {
            let mut out = Vec::with_capacity(cell.data().len());
            for handle in cell.data() {
                out.push(handle.clone());
            }
            Ok(out)
        }
        other => Ok(vec![other.clone()]),
    }
}
