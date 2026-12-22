use super::*;

mod defaults;
mod text_list;
pub(super) use defaults::admitted_default_properties;
pub(crate) use text_list::table_row_names_value;
#[cfg(test)]
pub(crate) use text_list::{cellstr_value, text_list_strings};
pub(in crate::builtins::table) use text_list::{
    empty_character_vector, text_list_cell, text_list_from_names, text_list_names,
    variable_metadata_cell, TextList,
};

pub(in crate::builtins::table) fn is_variable_dimension(
    object: &ObjectInstance,
    name: &str,
) -> BuiltinResult<bool> {
    if name == PROPERTIES_MEMBER
        || table_variables_ref(object)?.is_some_and(|vars| vars.fields.contains_key(name))
    {
        return Ok(false);
    }
    let Some(Value::Struct(props)) = stored_table_properties(object) else {
        return Ok(name == DEFAULT_VARIABLE_DIM_NAME);
    };
    match props.fields.get(DIMENSION_NAMES).and_then(TextList::read) {
        Some(names) if names.len() == 2 => Ok(names.text(1)? == name),
        _ => Ok(false),
    }
}

pub(in crate::builtins::table) fn timetable_row_dimension_name(
    object: &ObjectInstance,
) -> BuiltinResult<String> {
    let properties = table_public_properties(object)?;
    match properties
        .fields
        .get(DIMENSION_NAMES)
        .and_then(TextList::read)
    {
        Some(names) if !names.is_empty() => names.text(0),
        _ => Ok("Time".to_owned()),
    }
}

pub(in crate::builtins::table) fn default_properties(
    variable_names: Vec<String>,
    row_names: Option<Vec<String>>,
) -> StructValue {
    default_properties_for_class(TABLE_CLASS, variable_names, row_names)
}

pub(in crate::builtins::table) fn default_properties_for_class(
    class_name: impl Into<runmat_types::ClassIdentity>,
    variable_names: Vec<String>,
    row_names: Option<Vec<String>>,
) -> StructValue {
    let class_name = class_name.into();
    let mut props = runmat_value::UnboundedStructValueBuilder::new();
    let list = |shape: [usize; 2], names: &[String]| {
        text_list_from_names(None, shape, names)
            .expect("unbounded Properties text list")
            .into_value_and_lease()
            .0
    };
    props.insert(
        VARIABLE_NAMES,
        list([1, variable_names.len()], &variable_names),
    );
    props.insert(
        ROW_NAMES,
        match row_names {
            Some(names) => list([names.len(), 1], &names),
            None => list([0, 0], &[]),
        },
    );
    props.insert(
        DIMENSION_NAMES,
        list(
            [1, 2],
            &[
                default_row_dimension(class_name.is(TIMETABLE_CLASS)).to_string(),
                DEFAULT_VARIABLE_DIM_NAME.to_string(),
            ],
        ),
    );
    props.insert(VARIABLE_UNITS, list([0, 0], &[]));
    props.insert(VARIABLE_DESCRIPTIONS, list([0, 0], &[]));
    props.insert(
        DESCRIPTION,
        Value::CharArray(
            runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).expect("empty description"),
        ),
    );
    props.insert(USER_DATA, Value::Tensor(Tensor::zeros(vec![0, 0])));
    props.finish()
}

/// Return row labels only when default metadata can be reconstructed losslessly.
pub(crate) fn default_mat_table_rows(
    object: &ObjectInstance,
    names: &[String],
) -> BuiltinResult<Option<Vec<String>>> {
    let Some(Value::Struct(props)) = stored_table_properties(object) else {
        return Ok(None);
    };
    let Some(rows) = props.fields.get(ROW_NAMES) else {
        return Ok(None);
    };
    let rows = text_list_names(rows, ROW_NAMES)?;
    if object.is_class(TIMETABLE_CLASS) {
        let expected = default_properties_for_class(TIMETABLE_CLASS, names.to_vec(), None);
        return Ok((props.fields.len() == expected.fields.len() + 1
            && props.fields.contains_key(ROW_TIMES)
            && expected
                .fields
                .iter()
                .all(|(key, value)| props.fields.get(key) == Some(value)))
        .then_some(rows));
    }
    let expected = default_properties(names.to_vec(), (!rows.is_empty()).then(|| rows.clone()));
    Ok((props == &expected).then_some(rows))
}

fn default_row_dimension(timetable: bool) -> &'static str {
    if timetable {
        "Time"
    } else {
        DEFAULT_ROW_DIM_NAME
    }
}

pub(in crate::builtins::table) fn stored_table_properties(
    object: &ObjectInstance,
) -> Option<&Value> {
    object
        .properties()
        .get(TABLE_PROPERTIES_FIELD)
        .or_else(|| object.properties().get(PROPERTIES_MEMBER))
}

pub(in crate::builtins::table) fn table_public_properties(
    object: &ObjectInstance,
) -> BuiltinResult<StructValue> {
    match stored_table_properties(object) {
        Some(Value::Struct(st)) => Ok(st.clone()),
        Some(other) => Err(invalid_variable(format!(
            "table: invalid Properties storage {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Ok(default_properties(
            table_variable_names_from_object(object)?,
            None,
        )),
    }
}

pub(in crate::builtins::table) fn sync_table_properties(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    props: StructValue,
) -> BuiltinResult<()> {
    let updates = [
        (TABLE_PROPERTIES_FIELD, Value::Struct(props.clone())),
        (PROPERTIES_MEMBER, Value::Struct(props)),
    ];
    replace_table_properties(
        runtime,
        object,
        updates.iter().map(|(name, value)| (*name, value)),
    )
}

pub(in crate::builtins::table) fn replace_table_property(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    name: &str,
    value: Value,
) -> BuiltinResult<Option<Value>> {
    let mut destination = object.clone();
    let old = crate::execution::object::replacement::replace_property(
        runtime,
        &mut destination,
        name,
        value,
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:table:HostAllocation",
                message,
                source,
            )
        },
        invalid_variable,
    )?;
    validate_tabular_geometry(&destination)?;
    *object = destination;
    Ok(old)
}

pub(in crate::builtins::table) fn replace_table_properties<'a, I>(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    updates: I,
) -> BuiltinResult<()>
where
    I: Iterator<Item = (&'a str, &'a Value)> + Clone,
{
    let mut destination = object.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        updates,
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                runtime,
                "RunMat:table:HostAllocation",
                message,
                source,
            )
        },
        invalid_variable,
    )?;
    validate_tabular_geometry(&destination)?;
    *object = destination;
    Ok(())
}

pub(in crate::builtins::table) fn set_table_dimension_names(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    dimension_names: Vec<String>,
    context: &str,
) -> BuiltinResult<()> {
    let properties = table_public_properties(object)?;
    if dimension_names.len() != 2 {
        return Err(invalid_variable(format!(
            "{context}: DimensionNames must have two names"
        )));
    }
    let (value, _names) =
        text_list_from_names(runtime, [1, 2], &dimension_names)?.into_value_and_lease();
    let (properties, _roots) =
        replace_struct_fields(runtime, &properties, &[(DIMENSION_NAMES, value)])?;
    sync_table_properties(runtime, object, properties)
}

pub(in crate::builtins::table) fn apply_properties(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &mut ObjectInstance,
    props: StructValue,
) -> BuiltinResult<()> {
    custom::validate(object, &props)?;
    let (props, _list_roots) = normalized_text_lists(runtime, object, props)?;
    let renamed = if let Some(value) = props.fields.get(VARIABLE_NAMES) {
        let names = variable_name_list(value)?;
        let renamed = renamed_table_variables(object, &names)?;
        Some((renamed, names))
    } else {
        None
    };
    if let Some((renamed, names)) = renamed {
        let (props, _property_roots) = updated_variable_metadata_names(runtime, &props, names)?;
        let updates = [
            (TABLE_VARIABLES_FIELD, Value::Struct(renamed)),
            (TABLE_PROPERTIES_FIELD, Value::Struct(props.clone())),
            (PROPERTIES_MEMBER, Value::Struct(props)),
        ];
        replace_table_properties(
            runtime,
            object,
            updates.iter().map(|(name, value)| (*name, value)),
        )
    } else {
        sync_table_properties(runtime, object, props)
    }
}

/// Store assigned RowNames, DimensionNames, VariableUnits and
/// VariableDescriptions as cell arrays of character vectors, whichever text
/// form the caller assigned (table.html, timetable.html "Properties").
fn normalized_text_lists(
    runtime: Option<&crate::context::RuntimeContext>,
    object: &ObjectInstance,
    props: StructValue,
) -> BuiltinResult<(StructValue, Option<crate::execution::RootedValueLease>)> {
    let width = table_variable_names_from_object(object)?.len();
    let mut updates = Vec::new();
    let mut roots = Vec::new();
    for field in [
        ROW_NAMES,
        DIMENSION_NAMES,
        VARIABLE_UNITS,
        VARIABLE_DESCRIPTIONS,
    ] {
        let Some(value) = props.fields.get(field) else {
            continue;
        };
        let texts = if option_value_is_empty(value) && !matches!(value, Value::Cell(_)) {
            Vec::new()
        } else {
            text_list_names(value, field)?
        };
        let list = match field {
            ROW_NAMES => {
                if texts.is_empty() {
                    text_list_from_names(runtime, [0, 0], &[])?
                } else {
                    if texts.len() != table_height(object)? {
                        return Err(invalid_variable(
                            "table: RowNames must have one name per row",
                        ));
                    }
                    let mut seen = HashSet::with_capacity(texts.len());
                    if texts
                        .iter()
                        .any(|name| name.is_empty() || !seen.insert(name.as_str()))
                    {
                        return Err(invalid_variable(
                            "table: RowNames must be nonempty and unique",
                        ));
                    }
                    text_list_from_names(runtime, [texts.len(), 1], &texts)?
                }
            }
            DIMENSION_NAMES => {
                if texts.len() != 2 || texts.iter().any(String::is_empty) {
                    return Err(invalid_variable(
                        "table: DimensionNames must have two nonempty names",
                    ));
                }
                text_list_from_names(runtime, [1, 2], &texts)?
            }
            _ => {
                if !texts.is_empty() && texts.len() != width {
                    return Err(invalid_variable(format!(
                        "table: {field} must have one entry per variable"
                    )));
                }
                variable_metadata_cell(runtime, &texts)?
            }
        };
        let (value, lease) = list.into_value_and_lease();
        roots.push(lease);
        updates.push((field, value));
    }
    // Description is a character vector; a string scalar converts.
    if let Some(Value::String(text)) = props.fields.get(DESCRIPTION) {
        let text = text
            .as_str()
            .ok_or_else(|| invalid_variable("table: Description must not be missing"))?;
        updates.push((
            DESCRIPTION,
            if text.is_empty() {
                empty_character_vector(runtime)?
            } else {
                Value::CharArray(runmat_value::CharArray::new_row(text))
            },
        ));
    }
    if updates.is_empty() {
        return Ok((props, None));
    }
    let result = replace_struct_fields(runtime, &props, &updates);
    drop(roots);
    result
}

fn renamed_table_variables(
    object: &ObjectInstance,
    new_names: &[String],
) -> BuiltinResult<StructValue> {
    let old_names = table_variable_names_from_object(object)?;
    if old_names.len() != new_names.len() {
        return Err(invalid_variable(
            "table: VariableNames assignment must preserve variable count",
        ));
    }
    validate_variable_names(new_names)?;
    let variables = table_variables(object)?;
    let mut renamed = runmat_value::UnboundedStructValueBuilder::new();
    for (old, new) in old_names.iter().zip(new_names.iter()) {
        let value = variables
            .fields
            .get(old)
            .cloned()
            .ok_or_else(|| invalid_variable(format!("table: missing variable '{old}'")))?;
        renamed.insert(new.clone(), value);
    }
    Ok(renamed.finish())
}

pub(in crate::builtins::table) fn updated_variable_metadata_names(
    runtime: Option<&crate::context::RuntimeContext>,
    props: &StructValue,
    names: Vec<String>,
) -> BuiltinResult<(StructValue, Option<crate::execution::RootedValueLease>)> {
    let (variable_names, _names_root) =
        text_list_from_names(runtime, [1, names.len()], &names)?.into_value_and_lease();
    let mut updates = vec![(VARIABLE_NAMES, variable_names)];
    let mut roots = Vec::new();
    for field in [VARIABLE_UNITS, VARIABLE_DESCRIPTIONS] {
        let existing = props.fields.get(field).and_then(TextList::read);
        let mut texts = Vec::with_capacity(names.len());
        for index in 0..names.len() {
            texts.push(match existing {
                Some(list) if index < list.len() => list.text(index)?,
                _ => String::new(),
            });
        }
        let (value, lease) = variable_metadata_cell(runtime, &texts)?.into_value_and_lease();
        roots.push(lease);
        updates.push((field, value));
    }
    replace_struct_fields(runtime, props, &updates)
}

/// Extend VariableNames, VariableUnits and VariableDescriptions to the
/// appended variables. The caller retains the source and new columns until
/// Properties publication.
pub(in crate::builtins::table) fn appended_variable_metadata_owned<'a>(
    runtime: &crate::context::RuntimeContext,
    props: &StructValue,
    names: impl Iterator<Item = &'a str> + Clone,
) -> BuiltinResult<(StructValue, Option<crate::execution::RootedValueLease>)> {
    let names: Vec<String> = names.map(str::to_owned).collect();
    updated_variable_metadata_names(Some(runtime), props, names)
}

pub(in crate::builtins::table) fn replace_struct_fields(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &StructValue,
    updates: &[(&str, Value)],
) -> BuiltinResult<(StructValue, Option<crate::execution::RootedValueLease>)> {
    if let Some(runtime) = runtime {
        let _source = crate::execution::structure::replacement::lease(
            &Value::Struct(source.clone()),
            Some(runtime),
        )?;
        let fields = source
            .fields
            .iter()
            .filter(|(name, _)| !updates.iter().any(|(updated, _)| name == updated))
            .chain(updates.iter().map(|(name, value)| (*name, value)));
        let output = crate::execution::construct_struct_from_fields_in_context(runtime, fields)?;
        let (output, roots) = output.into_value_and_lease();
        let Value::Struct(output) = output else {
            unreachable!("structure replacement publishes a structure")
        };
        return Ok((output, Some(roots)));
    }
    let mut builder = runmat_value::UnboundedStructValueBuilder::from_structure(source.clone());
    for (name, value) in updates {
        builder.insert(*name, value.clone());
    }
    Ok((builder.finish(), None))
}
