//! Row names, height and properties of vertically concatenated tables.
use super::*;

/// The table of `columns` stacked from `parts`, each a source table or an unnamed row block.
pub(crate) fn stacked_table(
    runtime: Option<&crate::context::RuntimeContext>,
    first: &ObjectInstance,
    names: Vec<String>,
    columns: Vec<Value>,
    parts: &[(Option<&ObjectInstance>, usize)],
    row_times: Option<Value>,
) -> BuiltinResult<Value> {
    let sources = parts
        .iter()
        .filter_map(|(source, _)| *source)
        .collect::<Vec<_>>();
    let height = parts
        .iter()
        .try_fold(0usize, |height, (_, rows)| height.checked_add(*rows))
        .ok_or_else(|| invalid_variable("table: stacked height overflows usize"))?;
    if columns.is_empty() && height != 0 {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "table",
            "empty-width stacked metadata construction requires an unrestricted workspace",
        )?;
    }
    let timed = first.is_class(TIMETABLE_CLASS);
    let mut output = table_from_columns_with_class_and_height(
        first.class_name().clone(),
        names.clone(),
        columns,
        if timed {
            None
        } else {
            stacked_row_names(parts)?
        },
        Some(height),
    )?;
    if let (true, Value::Object(object)) = (timed, &mut output) {
        let row_dimension = timetable_row_dimension_name(first)?;
        set_timetable_row_times(runtime, object, row_times, Some(row_dimension))?;
    }
    inherit_table_metadata(runtime, &sources, &names, output)
}

/// Source row names in order; unnamed rows get `RowN` for their position when any source has names.
fn stacked_row_names(
    parts: &[(Option<&ObjectInstance>, usize)],
) -> BuiltinResult<Option<Vec<String>>> {
    let mut names = Vec::new();
    for (source, rows) in parts {
        let named = match source {
            Some(source) => selected_row_names(source, &(0..*rows).collect::<Vec<_>>())?,
            None => None,
        };
        match named {
            Some(source_names) => names.extend(source_names.into_iter().map(Some)),
            None => names.extend(std::iter::repeat_n(None, *rows)),
        }
    }
    let mut taken = HashSet::new();
    for name in names.iter().flatten() {
        if !taken.insert(name.clone()) {
            return Err(invalid_variable(format!(
                "table: duplicate row name '{name}' in vertical concatenation"
            )));
        }
    }
    if taken.is_empty() {
        return Ok(None);
    }
    let mut output = Vec::with_capacity(names.len());
    for (index, name) in names.into_iter().enumerate() {
        output.push(match name {
            Some(name) => name,
            None => {
                let base = format!("Row{}", index + 1);
                let mut candidate = base.clone();
                let mut suffix = 0usize;
                while !taken.insert(candidate.clone()) {
                    suffix += 1;
                    candidate = format!("{base}_{suffix}");
                }
                candidate
            }
        });
    }
    Ok(Some(output))
}

/// Give `output` the first nonempty value of each property other than names, row names and times.
pub(in crate::builtins::table) fn inherit_table_metadata(
    runtime: Option<&crate::context::RuntimeContext>,
    sources: &[&ObjectInstance],
    names: &[String],
    output: Value,
) -> BuiltinResult<Value> {
    let mut object = into_table_object(output, "table metadata")?;
    let properties = table_public_properties(&object)?;
    let mut updates: Vec<(String, Value)> = Vec::new();
    let mut roots = Vec::new();
    for source in sources {
        let source_names = table_variable_names_from_object(source)?;
        for (field, value) in table_public_properties(source)?.fields.iter() {
            if matches!(field, VARIABLE_NAMES | ROW_NAMES | ROW_TIMES)
                || updates.iter().any(|(updated, _)| updated == field)
                || option_value_is_empty(value)
                || (field == DIMENSION_NAMES && properties.fields.get(field) == Some(value))
            {
                continue;
            }
            let value = if matches!(field, VARIABLE_UNITS | VARIABLE_DESCRIPTIONS) {
                let texts = text_list_names(value, field)?;
                let ordered = names
                    .iter()
                    .map(|name| {
                        source_names
                            .iter()
                            .position(|source_name| source_name == name)
                            .and_then(|index| texts.get(index).cloned())
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>();
                let (value, lease) =
                    variable_metadata_cell(runtime, &ordered)?.into_value_and_lease();
                roots.push(lease);
                value
            } else {
                value.clone()
            };
            updates.push((field.to_string(), value));
        }
    }
    if !updates.is_empty() {
        let updates = updates
            .iter()
            .map(|(field, value)| (field.as_str(), value.clone()))
            .collect::<Vec<_>>();
        let (properties, _roots) = replace_struct_fields(runtime, &properties, &updates)?;
        sync_table_properties(runtime, &mut object, properties)?;
    }
    Ok(Value::Object(object))
}
