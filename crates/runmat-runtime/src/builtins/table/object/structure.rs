use super::*;

/// Publish already-rooted additions in one private canonical table transaction.
/// Names are unique before entry and all columns retain the source row count.
pub(in crate::builtins::table) fn publish_variable_additions_owned(
    runtime: &crate::context::RuntimeContext,
    source: &ObjectInstance,
    additions: &[(runmat_value::Utf8Text, crate::execution::RootedValue)],
) -> BuiltinResult<crate::execution::RootedValue> {
    let allocation = |message, cause| {
        crate::context::host_allocation::host_allocation_runtime_error(
            Some(runtime),
            "RunMat:table:AppendAllocation",
            message,
            cause,
        )
    };
    let owner =
        crate::context::host_allocation::HostAllocationReceipt::capture_owner(Some(runtime))
            .map_err(|cause| allocation("table append authority failed", cause))?;
    let check = || -> BuiltinResult<()> {
        if let Some(owner) = &owner {
            owner
                .check(runtime)
                .map_err(|cause| allocation("table append authority changed", cause))?;
        }
        Ok(())
    };
    check()?;
    if additions.is_empty() {
        return crate::execution::RootedValue::in_optional_context(
            Value::Object(source.clone()),
            Some(runtime),
        );
    }
    let variables = table_variables_ref(source)?
        .ok_or_else(|| invalid_variable("table: missing variable storage"))?;
    let rows = table_height(source)?;
    for (ordinal, (name, value)) in additions.iter().enumerate() {
        check()?;
        if name.is_empty()
            || variables.fields.contains_key(name.as_str())
            || additions[..ordinal].iter().any(|(other, _)| other == name)
            || value_row_count(value.value())? != rows
        {
            return Err(invalid_variable(
                "table: appended names must be unique and columns must retain source rows",
            ));
        }
    }
    let Some(Value::Struct(props)) = source
        .property(TABLE_PROPERTIES_FIELD)
        .or_else(|| source.property(PROPERTIES_MEMBER))
    else {
        return Err(invalid_variable(
            "table: managed append requires canonical Properties storage",
        ));
    };
    let Some(declared) = props.fields.get(VARIABLE_NAMES).and_then(TextList::read) else {
        return Err(invalid_variable("table: missing variable name metadata"));
    };
    check()?;
    if declared.len() != variables.fields.len()
        || !variables
            .fields
            .keys()
            .enumerate()
            .all(|(index, key)| declared.matches(index, key))
    {
        return Err(invalid_variable(
            "table: source variable metadata or row counts disagree",
        ));
    }
    for value in variables.fields.values() {
        check()?;
        if value_row_count(value)? != rows {
            return Err(invalid_variable(
                "table: source variable row counts disagree",
            ));
        }
    }
    let fields = variables.fields.iter().chain(
        additions
            .iter()
            .map(|(name, value)| (name.as_str(), value.value())),
    );
    let output = crate::execution::structure::construct_struct_from_fields_in_optional_context(
        Some(runtime),
        fields,
    )?;
    let names = variables
        .fields
        .keys()
        .chain(additions.iter().map(|(name, _)| name.as_str()));
    let (properties, property_roots) = appended_variable_metadata_owned(runtime, props, names)?;
    let properties = Value::Struct(properties);
    let mut destination = source.clone();
    crate::execution::object::replacement::replace_properties(
        Some(runtime),
        &mut destination,
        [
            (TABLE_VARIABLES_FIELD, output.value()),
            (TABLE_PROPERTIES_FIELD, &properties),
            (PROPERTIES_MEMBER, &properties),
        ]
        .into_iter(),
        allocation,
        invalid_variable,
    )?;
    check()?;
    let output = crate::execution::RootedValue::in_optional_context(
        Value::Object(destination),
        Some(runtime),
    )?;
    drop(property_roots);
    Ok(output)
}

/// Publish transformed variables through the source table's existing rows and
/// metadata. Results stay rooted until the complete table is ready.
pub(crate) fn publish_transformed_variables(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &ObjectInstance,
    transformed: &[(String, crate::execution::RootedValue)],
    append_names: Option<Vec<String>>,
) -> BuiltinResult<crate::execution::RootedValue> {
    match append_names {
        None => publish_variable_changes(runtime, source, transformed, &[]),
        Some(appended) => {
            if appended.len() != transformed.len() {
                return Err(invalid_variable(
                    "table: transformed append names do not match results",
                ));
            }
            let names = table_variable_names_from_object(source)?;
            let selected = transformed
                .iter()
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>();
            validate_unique_names(&selected)?;
            if selected.iter().any(|name| !names.contains(name)) {
                return Err(invalid_variable(
                    "table: transformed variable has no source",
                ));
            }
            let additions = appended
                .into_iter()
                .zip(transformed.iter().map(|(_, result)| result))
                .collect::<Vec<_>>();
            publish_variable_changes(runtime, source, &[], &additions)
        }
    }
}

/// Apply replacements and independent new variables in one table edit.
pub(crate) fn publish_variable_changes(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &ObjectInstance,
    replacements: &[(String, crate::execution::RootedValue)],
    additions: &[(String, &crate::execution::RootedValue)],
) -> BuiltinResult<crate::execution::RootedValue> {
    let names = table_variable_names_from_object(source)?;
    let rows = table_height(source)?;
    let variables = table_variables_ref(source)?
        .ok_or_else(|| invalid_variable("table: missing source variable storage"))?;
    let selected = replacements
        .iter()
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    validate_unique_names(&selected)?;
    for (name, result) in replacements {
        if !names.contains(name) || value_row_count(result.value())? != rows {
            return Err(invalid_variable(
                "table: transformed variables must retain their source rows",
            ));
        }
    }
    for (_, result) in additions {
        if value_row_count(result.value())? != rows {
            return Err(invalid_variable(
                "table: appended variables must retain their source rows",
            ));
        }
    }
    let mut output_names = names.clone();
    if !additions.is_empty() {
        output_names.extend(additions.iter().map(|(name, _)| name.clone()));
        output_names = make_unique_names(output_names);
    }
    let mut output = runmat_value::UnboundedStructValueBuilder::with_capacity(output_names.len());
    for name in &names {
        let value = replacements
            .iter()
            .find(|(selected, _)| selected == name)
            .map(|(_, result)| result.value())
            .or_else(|| variables.fields.get(name))
            .ok_or_else(|| invalid_variable("table: missing source variable"))?;
        output.insert(name.clone(), value.clone());
    }
    for (name, (_, result)) in output_names[names.len()..].iter().zip(additions) {
        output.insert(name.clone(), result.value().clone());
    }
    let output = crate::execution::RootedValue::in_optional_context(
        Value::Struct(output.finish()),
        runtime,
    )?;
    let mut destination = source.clone();
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        std::iter::once((TABLE_VARIABLES_FIELD, output.value())),
        |message, cause| invalid_variable(format!("table: {message}: {cause}")),
        invalid_variable,
    )?;
    if !additions.is_empty() {
        let props = table_public_properties(source)?;
        let (props, _roots) = updated_variable_metadata_names(runtime, &props, output_names)?;
        sync_table_properties(runtime, &mut destination, props)?;
    }
    validate_tabular_geometry(&destination)?;
    crate::execution::RootedValue::in_optional_context(Value::Object(destination), runtime)
}

pub fn table_from_columns(names: Vec<String>, columns: Vec<Value>) -> BuiltinResult<Value> {
    table_from_columns_with_properties(names, columns, None)
}

/// A table with `height` rows and no variables.
pub(crate) fn empty_table_with_rows(height: usize) -> BuiltinResult<Value> {
    table_from_columns_with_class_and_height(
        TABLE_CLASS,
        Vec::new(),
        Vec::new(),
        None,
        Some(height),
    )
}

pub fn table_replace_variables_like(
    source: &ObjectInstance,
    variables: StructValue,
) -> BuiltinResult<Value> {
    let names = table_variable_names_from_object(source)?;
    if variables.fields.len() != names.len()
        || names
            .iter()
            .any(|name| !variables.fields.contains_key(name))
    {
        return Err(invalid_variable(
            "table: replacement variables must preserve variable names and order",
        ));
    }
    let columns = names
        .iter()
        .filter_map(|name| variables.fields.get(name).cloned())
        .collect::<Vec<_>>();
    let source_height = table_height(source)?;
    let height = if columns.is_empty() {
        source_height
    } else {
        validate_column_heights(&names, &columns)?
    };
    if height != source_height {
        return Err(invalid_variable(format!(
            "table: replacement variables have {height} rows but expected {source_height}"
        )));
    }
    let mut object = source.clone();
    crate::execution::object::replacement::replace_property(
        None,
        &mut object,
        TABLE_VARIABLES_FIELD,
        Value::Struct(variables),
        |_, source| invalid_variable(format!("table: replacement admission failed: {source}")),
        invalid_variable,
    )?;
    validate_tabular_geometry(&object)?;
    Ok(Value::Object(object))
}

/// Retain each completed variable through validation and replacement Object
/// publication. The input batch and names are constructed in the same table
/// traversal; no raw column may escape an awaited producer before admission.
pub(crate) fn table_replace_variables_like_owned(
    source: &ObjectInstance,
    names: Vec<String>,
    columns: crate::execution::RootedValues,
) -> BuiltinResult<crate::execution::RootedValue> {
    columns.with_owned_output_storage(|values| {
        if names.len() != values.len() {
            return Err(crate::RuntimeError::new(
                "table: owned column count differs from variable names",
            ));
        }
        let mut variables = runmat_value::UnboundedStructValueBuilder::new();
        let values = values.try_into_owned().map_err(|_| {
            crate::sequence::sequence_error_to_runtime(
                runmat_value::ValueSequenceError::SharedOutputStorage,
            )
        })?;
        for (name, value) in names.into_iter().zip(values) {
            variables.insert(name, value);
        }
        let variables = variables.finish();
        let replacement = table_replace_variables_like(source, variables)?;
        crate::execution::RootedValue::new(replacement).map_err(|error| error.into_runtime_error())
    })
}

/// Align named rows to the first named input. Unnamed rows match by position.
pub(crate) fn join_columns(
    runtime: Option<&crate::context::RuntimeContext>,
    inputs: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "horzcat",
        "table column assembly requires an unrestricted workspace",
    )?;
    let mut names = Vec::new();
    let mut columns = Vec::new();
    let mut height = None;
    let mut rows: Option<Vec<String>> = None;
    let mut metadata = [
        (VARIABLE_UNITS, Vec::new()),
        (VARIABLE_DESCRIPTIONS, Vec::new()),
    ];
    for input in inputs.iter() {
        let object =
            table_object(input).ok_or_else(|| invalid_variable("horzcat: expected a table"))?;
        let width_names = table_variable_names_from_object(object)?;
        let count = table_height(object)?;
        if count == 0 && width_names.is_empty() {
            continue;
        }
        if *height.get_or_insert(count) != count {
            return Err(invalid_variable(
                "horzcat: tables must have the same height",
            ));
        }
        let props = table_public_properties(object)?;
        let texts = |field: &str| {
            props
                .fields
                .get(field)
                .map(|value| text_list_names(value, field))
                .transpose()
                .map(Option::unwrap_or_default)
        };
        let labels = texts(ROW_NAMES)?;
        let mut order = None;
        if !labels.is_empty() {
            if let Some(first) = &rows {
                if first != &labels {
                    let indices: BTreeMap<_, _> = labels
                        .iter()
                        .enumerate()
                        .map(|(i, name)| (name, i))
                        .collect();
                    order = Some(
                        first
                            .iter()
                            .map(|name| {
                                indices.get(name).copied().ok_or_else(|| {
                                    invalid_variable("horzcat: table row names must match")
                                })
                            })
                            .collect::<BuiltinResult<Vec<_>>>()?,
                    );
                }
            } else {
                rows = Some(labels);
            }
        }
        for (field, values) in &mut metadata {
            let items = texts(field)?;
            if items.is_empty() {
                values.resize(names.len() + width_names.len(), String::new());
            } else if items.len() == width_names.len() {
                values.extend(items);
            } else {
                return Err(invalid_variable("horzcat: invalid table variable metadata"));
            }
        }
        let vars = table_variables_ref(object)?;
        for name in width_names {
            let column = vars
                .and_then(|v| v.fields.get(name.as_str()))
                .ok_or_else(|| invalid_variable("horzcat: missing table column"))?;
            columns.push(match &order {
                Some(indices) => select_rows_in_context(runtime, column, indices)?,
                None => column.clone(),
            });
            names.push(name);
        }
    }
    let mut result =
        table_from_columns_with_class_and_height(TABLE_CLASS, names, columns, rows, height)?;
    if let Value::Object(object) = &mut result {
        let props = table_public_properties(object)?;
        let mut updates = Vec::new();
        let mut roots = Vec::new();
        for (field, values) in metadata {
            if values.iter().any(|value| !value.is_empty()) {
                let (value, lease) =
                    variable_metadata_cell(runtime, &values)?.into_value_and_lease();
                roots.push(lease);
                updates.push((field, value));
            }
        }
        if !updates.is_empty() {
            let (props, _lease) = replace_struct_fields(runtime, &props, &updates)?;
            sync_table_properties(runtime, object, props)?;
        }
    }
    Ok(result)
}

pub(crate) fn table_from_columns_with_properties(
    names: Vec<String>,
    columns: Vec<Value>,
    row_names: Option<Vec<String>>,
) -> BuiltinResult<Value> {
    table_from_columns_with_class(TABLE_CLASS, names, columns, row_names)
}

pub(crate) fn table_from_columns_like(
    runtime: Option<&crate::context::RuntimeContext>,
    source: &ObjectInstance,
    names: Vec<String>,
    columns: Vec<Value>,
    row_names: Option<Vec<String>>,
    selected_rows: Option<&[usize]>,
) -> BuiltinResult<Value> {
    let height = if columns.is_empty() {
        Some(match selected_rows {
            Some(rows) => rows.len(),
            None => table_height(source)?,
        })
    } else {
        None
    };
    if height.is_some_and(|height| height != 0) {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "table",
            "empty-width subset metadata construction requires an unrestricted workspace",
        )?;
    }
    let mut out = table_from_columns_with_class_and_height(
        source.class_name().clone(),
        names,
        columns,
        row_names,
        height,
    )?;
    if source.is_class(TIMETABLE_CLASS) {
        if let Value::Object(object) = &mut out {
            let row_times = if let Some(rows) = selected_rows {
                selected_row_times(runtime, source, rows)?
            } else {
                timetable_row_times(source)?
            };
            let row_dimension = timetable_row_dimension_name(source)?;
            set_timetable_row_times(runtime, object, row_times, Some(row_dimension))?;
        }
    }
    if let Value::Object(ref mut target) = out {
        if custom::has_properties(source) {
            let old = table_variable_names_from_object(source)?;
            let order = table_variable_names_from_object(target)?
                .iter()
                .map(|n| old.iter().position(|v| v == n))
                .collect::<Vec<_>>();
            custom::project(runtime, source, target, &order)?;
        }
    }
    Ok(out)
}

pub(in crate::builtins::table) fn table_from_columns_with_class(
    class_name: impl Into<runmat_types::ClassIdentity>,
    names: Vec<String>,
    columns: Vec<Value>,
    row_names: Option<Vec<String>>,
) -> BuiltinResult<Value> {
    table_from_columns_with_class_and_height(class_name, names, columns, row_names, None)
}

pub(in crate::builtins::table) fn table_from_columns_with_class_and_height(
    class_name: impl Into<runmat_types::ClassIdentity>,
    names: Vec<String>,
    columns: Vec<Value>,
    row_names: Option<Vec<String>>,
    requested_height: Option<usize>,
) -> BuiltinResult<Value> {
    let class_name = class_name.into();
    ensure_table_class_registered();
    if names.len() != columns.len() {
        return Err(invalid_variable(
            "table: number of variable names must match number of variables",
        ));
    }
    validate_unique_names(&names)?;
    let height = if columns.is_empty() {
        requested_height
            .or_else(|| row_names.as_ref().map(Vec::len))
            .unwrap_or(0)
    } else {
        let height = validate_column_heights(&names, &columns)?;
        if requested_height.is_some_and(|requested| requested != height) {
            return Err(invalid_variable(
                "requested table height disagrees with columns",
            ));
        }
        height
    };
    let empty = columns.is_empty();
    if empty && height != 0 {
        crate::context::host_allocation::require_unbounded_workspace(
            None,
            "table",
            "empty-width constructor metadata requires an unrestricted workspace",
        )?;
    }
    if let Some(row_names) = &row_names {
        if row_names.len() != height {
            return Err(invalid_variable(
                "table: number of row names must match table height",
            ));
        }
    }
    let mut variables = runmat_value::UnboundedStructValueBuilder::new();
    for (name, value) in names.iter().cloned().zip(columns) {
        variables.insert(name, value);
    }
    let props = default_properties_for_class(class_name.clone(), names, row_names);
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        class_name,
        3 + usize::from(empty && height != 0),
    );
    if empty && height != 0 {
        object.insert(TABLE_EMPTY_HEIGHT_FIELD.to_owned(), empty_height(height)?);
    }
    object.insert(
        TABLE_VARIABLES_FIELD.to_string(),
        Value::Struct(variables.finish()),
    );
    object.insert(
        TABLE_PROPERTIES_FIELD.to_string(),
        Value::Struct(props.clone()),
    );
    object.insert(PROPERTIES_MEMBER.to_string(), Value::Struct(props));
    Ok(Value::Object(object.finish()))
}

pub(in crate::builtins::table) fn table_from_retained_columns_with_class<'a, I>(
    runtime: Option<&crate::context::RuntimeContext>,
    class_name: runmat_types::StaticClassIdentity,
    names: Vec<String>,
    columns: I,
    row_names: Option<Vec<String>>,
) -> BuiltinResult<Value>
where
    I: Iterator<Item = &'a Value> + Clone,
{
    table_from_retained_columns_with_class_and_height(
        runtime, class_name, names, columns, row_names, None,
    )
}

pub(in crate::builtins::table) fn table_from_retained_columns_with_class_and_height<'a, I>(
    runtime: Option<&crate::context::RuntimeContext>,
    class_name: runmat_types::StaticClassIdentity,
    names: Vec<String>,
    columns: I,
    row_names: Option<Vec<String>>,
    requested_height: Option<usize>,
) -> BuiltinResult<Value>
where
    I: Iterator<Item = &'a Value> + Clone,
{
    use crate::context::host_allocation::CapturedHostAllocation;

    let allocation = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|cause| table_publication_error(runtime, cause))?;
    let result = publish_retained_columns(
        runtime.zip(allocation.as_ref()),
        class_name,
        names,
        columns,
        row_names,
        requested_height,
    )?;
    Ok(result.into_value_and_lease().0)
}

/// Publish finished columns whose existing roots remain owned by the caller.
/// This admits table metadata, map/key slots and the object; it does not
/// adopt or quote the caller's computation or original column allocations.
pub(super) fn publish_retained_columns<'a, I>(
    selected: Option<(
        &crate::context::RuntimeContext,
        &crate::context::host_allocation::CapturedHostAllocation,
    )>,
    class_name: runmat_types::StaticClassIdentity,
    names: Vec<String>,
    columns: I,
    row_names: Option<Vec<String>>,
    requested_height: Option<usize>,
) -> BuiltinResult<crate::execution::RootedValue>
where
    I: Iterator<Item = &'a Value> + Clone,
{
    use crate::context::host_allocation::HostControlVec;
    use crate::execution::{object, structure, RootedValue};

    let runtime = selected.map(|(runtime, _)| runtime);
    let error = |cause| table_publication_error(runtime, cause);
    let check = || {
        selected.map_or(Ok(()), |(runtime, allocation)| {
            allocation.check(runtime).map_err(error)
        })
    };
    check()?;
    if names.len() != columns.clone().count() {
        return Err(invalid_variable(
            "table: number of variable names must match number of variables",
        ));
    }
    if let Some(owner) = selected.and_then(|(_, allocation)| allocation.control_owner()) {
        // Store only borrowed keys. Sorting the exact scratch uses no second
        // collection or string allocation, even for many variable names.
        let mut keys = HostControlVec::with_capacity(names.len(), Some(&owner)).map_err(error)?;
        for name in &names {
            check()?;
            keys.try_push(name.as_str())
                .map_err(|_| invalid_variable("table: variable name extent changed"))?;
        }
        keys.sort_unstable();
        check()?;
        if let Some(duplicates) = keys.windows(2).find(|keys| keys[0] == keys[1]) {
            return Err(crate::runtime_error::matlab_error(
                invalid_variable(format!(
                    "table: duplicate variable name '{}'",
                    duplicates[0]
                )),
                "table:DuplicateVarNames",
            ));
        }
    } else {
        ensure_table_class_registered();
        validate_unique_names(&names)?;
    }
    let empty = names.is_empty();
    let height = if empty {
        requested_height
            .or_else(|| row_names.as_ref().map(Vec::len))
            .unwrap_or(0)
    } else {
        let height = validate_column_heights_iter(&names, columns.clone())?;
        if requested_height.is_some_and(|requested| requested != height) {
            return Err(invalid_variable(
                "requested table height disagrees with columns",
            ));
        }
        height
    };
    if row_names.as_ref().is_some_and(|rows| rows.len() != height) {
        return Err(invalid_variable(
            "table: number of row names must match table height",
        ));
    }
    let variable_fields = names.iter().map(String::as_str).zip(columns);
    let variables = if let Some((runtime, allocation)) = selected {
        structure::construct_struct_from_fields_in_captured_context(
            runtime,
            allocation,
            variable_fields,
        )?
    } else {
        structure::construct_struct_from_fields_in_optional_context(runtime, variable_fields)?
    };
    let properties = match selected {
        Some((runtime, allocation)) if allocation.is_managed() => admitted_default_properties(
            runtime,
            allocation,
            class_name,
            &names,
            row_names.as_deref(),
        )?,
        _ => RootedValue::in_optional_context(
            Value::Struct(default_properties_for_class(class_name, names, row_names)),
            runtime,
        )?,
    };
    let fields = [
        (TABLE_VARIABLES_FIELD, variables.value()),
        (TABLE_PROPERTIES_FIELD, properties.value()),
        (PROPERTIES_MEMBER, properties.value()),
    ];
    let height = if empty && height != 0 {
        Some(empty_height(height)?)
    } else {
        None
    };
    let fields = fields
        .into_iter()
        .chain(height.iter().map(|value| (TABLE_EMPTY_HEIGHT_FIELD, value)));
    check()?;
    let result = if let Some((runtime, allocation)) = selected {
        object::construct_object_with_metadata_in_captured_context(
            runtime,
            allocation,
            class_name.display_name(),
            fields,
            None,
            None,
        )?
    } else {
        object::construct_object_from_borrowed_fields(runtime, class_name.display_name(), fields)?
    };
    check()?;
    Ok(result)
}

fn table_publication_error(
    runtime: Option<&crate::context::RuntimeContext>,
    cause: crate::context::host_allocation::HostAllocationError,
) -> crate::RuntimeError {
    crate::context::host_allocation::host_allocation_runtime_error(
        runtime,
        "RunMat:table:HostAllocation",
        "table: publication allocation authority changed or was insufficient",
        cause,
    )
}

pub(super) fn validate_column_heights(names: &[String], columns: &[Value]) -> BuiltinResult<usize> {
    validate_column_heights_iter(names, columns.iter())
}

fn validate_column_heights_iter<'a>(
    names: &[String],
    columns: impl Iterator<Item = &'a Value> + Clone,
) -> BuiltinResult<usize> {
    let Some(first) = columns.clone().next() else {
        return Ok(0);
    };
    let height = value_row_count(first)?;
    for (name, value) in names.iter().zip(columns) {
        let rows = value_row_count(value)?;
        if rows != height {
            return Err(invalid_variable(format!(
                "table: variable '{name}' has {rows} rows but expected {height}"
            )));
        }
    }
    Ok(height)
}

pub fn is_table_value(value: &Value) -> bool {
    table_object(value).is_some()
}

pub fn is_tabular_object(object: &ObjectInstance) -> bool {
    is_tabular_class(object)
}

pub(in crate::builtins::table) fn table_object(value: &Value) -> Option<&ObjectInstance> {
    match value {
        Value::Object(object) if is_tabular_class(object) => Some(object),
        _ => None,
    }
}

pub(in crate::builtins::table) fn into_table_object(
    value: Value,
    context: &str,
) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if is_tabular_class(&object) => Ok(object),
        other => Err(invalid_argument(format!(
            "{context}: expected table, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

pub(in crate::builtins::table) fn into_timetable_object(
    value: Value,
    context: &str,
) -> BuiltinResult<ObjectInstance> {
    match value {
        Value::Object(object) if object.is_class(TIMETABLE_CLASS) => Ok(object),
        other => Err(invalid_argument(format!(
            "{context}: expected timetable, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

pub(in crate::builtins::table) fn is_tabular_class(object: &ObjectInstance) -> bool {
    object.class_name().is(TABLE_CLASS) || object.class_name().is(TIMETABLE_CLASS)
}

pub fn table_variables(object: &ObjectInstance) -> BuiltinResult<StructValue> {
    Ok(table_variables_ref(object)?.cloned().unwrap_or_default())
}

pub(crate) fn table_variables_ref(object: &ObjectInstance) -> BuiltinResult<Option<&StructValue>> {
    match object.properties().get(TABLE_VARIABLES_FIELD) {
        Some(Value::Struct(st)) => Ok(Some(st)),
        Some(other) => Err(invalid_variable(format!(
            "table: invalid internal variable storage {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Ok(None),
    }
}

pub fn table_variable_names_from_object(object: &ObjectInstance) -> BuiltinResult<Vec<String>> {
    let variables = table_variables_ref(object)?;
    let properties = object
        .properties()
        .get(TABLE_PROPERTIES_FIELD)
        .or_else(|| object.properties().get(PROPERTIES_MEMBER));
    let Some(properties) = properties else {
        // Only legacy table objects with no Properties payload lack an order
        // receipt. Their storage-key order remains the supported fallback.
        return Ok(variables
            .map(|variables| variables.fields.keys().map(ToOwned::to_owned).collect())
            .unwrap_or_default());
    };
    let Value::Struct(properties) = properties else {
        return Err(invalid_variable("table: invalid Properties storage"));
    };
    let source = properties
        .fields
        .get(VARIABLE_NAMES)
        .ok_or_else(|| invalid_variable("table: Properties.VariableNames is missing"))?;
    let names = text_list_names(source, VARIABLE_NAMES)?;
    let actual = variables.ok_or_else(|| invalid_variable("table: variable storage is missing"))?;
    if names.len() != actual.fields.len()
        || names.iter().any(|name| !actual.fields.contains_key(name))
    {
        return Err(invalid_variable(
            "table: Properties.VariableNames disagrees with variable storage",
        ));
    }
    Ok(names)
}

pub fn table_height(object: &ObjectInstance) -> BuiltinResult<usize> {
    geometry_height(object)
}

pub fn table_width(object: &ObjectInstance) -> BuiltinResult<usize> {
    table_variables(object).map(|vars| vars.fields.len())
}
