//! Publish a changed observation count with canonical columns and metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;

/// Select observations while retaining the original schema and property
/// owners. No default metadata or parallel column/name collection is rebuilt.
pub(crate) fn table_select_observations_owned(
    runtime: Option<&RuntimeContext>,
    source: &ObjectInstance,
    rows: &[usize],
) -> BuiltinResult<RootedValue> {
    let owner = crate::indexing::plan::admission::Owner::new(runtime)?;
    let source_root = RootedValue::in_optional_context(Value::Object(source.clone()), runtime)?;
    validate_tabular_geometry(source)?;
    let height = table_height(source)?;
    if rows.iter().any(|&row| row >= height) {
        return Err(invalid_index(
            "table: observation selection exceeds source height",
        ));
    }
    let variables = table_variables_ref(source)?
        .ok_or_else(|| invalid_variable("table variables are missing"))?;
    let (mut columns, mut roots) =
        crate::execution::structure::replacement::record(variables, runtime)?;
    for (name, value) in variables.fields.iter() {
        let selected = select_rows_in_context(runtime, value, rows)?;
        let selected = RootedValue::in_optional_context(selected, runtime)?;
        owner.check()?;
        columns
            .try_replace_unique(name, selected.value().clone())
            .map_err(|_| invalid_variable("table: observation destination is no longer unique"))?;
        roots = crate::execution::structure::replacement::lease(
            &Value::Struct(columns.clone()),
            runtime,
        )?;
    }
    let props = match source
        .property(TABLE_PROPERTIES_FIELD)
        .or_else(|| source.property(PROPERTIES_MEMBER))
    {
        Some(Value::Struct(props)) => props,
        _ => {
            return Err(invalid_variable(
                "table: observation selection requires canonical Properties storage",
            ))
        }
    };
    let names = match props.fields.get(ROW_NAMES) {
        Some(Value::StringArray(names)) if names.data().is_empty() => None,
        Some(names @ Value::Cell(values)) if values.data().is_empty() => {
            Some(super::row_names::select_owned(runtime, names, 0, &[])?)
        }
        Some(names) => Some(super::row_names::select_owned(
            runtime, names, height, rows,
        )?),
        None => return Err(invalid_variable("table: RowNames metadata is missing")),
    };
    let times = if source.is_class(TIMETABLE_CLASS) {
        let times = props
            .fields
            .get(ROW_TIMES)
            .ok_or_else(|| invalid_variable("timetable: RowTimes metadata is missing"))?;
        validate_explicit_row_times(times, height)?;
        Some(RootedValue::in_optional_context(
            select_rows_in_context(runtime, times, rows)?,
            runtime,
        )?)
    } else {
        None
    };
    let columns = RootedValue::in_optional_context(Value::Struct(columns), runtime)?;
    let result =
        table_replace_observations_owned(runtime, source, columns, rows.len(), names, times)?;
    owner.check()?;
    drop(roots);
    drop(source_root);
    Ok(result)
}

/// Columns and optional axis replacements remain independently rooted until
/// the receiver's complete new generation is published. This does not infer
/// row names, extrapolate row times, or create default table metadata.
pub(crate) fn table_replace_observations_owned(
    runtime: Option<&RuntimeContext>,
    source: &ObjectInstance,
    variables: RootedValue,
    height: usize,
    row_names: Option<RootedValue>,
    row_times: Option<RootedValue>,
) -> BuiltinResult<RootedValue> {
    let allocation = |message: &'static str, cause: HostAllocationError| {
        let mut error =
            host_allocation_runtime_error(runtime, "RunMat:table:HostAllocation", message, cause);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation("table observation authority is unavailable", cause))?;
    let authority = || {
        match &owner {
            Some(owner) => owner.check(runtime.expect("owner has runtime")),
            None => HostAllocationReceipt::policy(runtime).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(|cause| allocation("table observation authority is no longer current", cause))
    };
    authority()?;
    if !is_tabular_object(source) {
        return Err(invalid_variable(
            "table observation replacement requires table or timetable input",
        ));
    }
    let source_root = RootedValue::in_optional_context(Value::Object(source.clone()), runtime)?;
    let original = table_variables_ref(source)?
        .ok_or_else(|| invalid_variable("table variables are missing"))?;
    let Value::Struct(columns) = variables.value() else {
        return Err(invalid_variable(
            "table replacement columns must use canonical structure storage",
        ));
    };
    if original.fields.len() != columns.fields.len() {
        return Err(invalid_variable(
            "table observation replacement must preserve variable names and order",
        ));
    }
    for ((original_name, _), (name, column)) in original.fields.iter().zip(columns.fields.iter()) {
        authority()?;
        if original_name != name || value_row_count(column)? != height {
            return Err(invalid_variable(
                "table replacement names, order or observation counts disagree",
            ));
        }
    }
    let props = match source
        .property(TABLE_PROPERTIES_FIELD)
        .or_else(|| source.property(PROPERTIES_MEMBER))
    {
        Some(Value::Struct(props)) => props,
        _ => {
            return Err(invalid_variable(
                "table observation replacement requires canonical Properties storage",
            ))
        }
    };
    let names = row_names
        .as_ref()
        .map(RootedValue::value)
        .or_else(|| props.fields.get(ROW_NAMES));
    match names {
        Some(Value::StringArray(names))
            if names.data().is_empty() || names.data().len() == height => {}
        _ => {
            return Err(invalid_variable(
                "table RowNames must be empty or match the new observation count",
            ))
        }
    }
    if source.is_class(TIMETABLE_CLASS) {
        let times = row_times
            .as_ref()
            .map(RootedValue::value)
            .or_else(|| props.fields.get(ROW_TIMES))
            .ok_or_else(|| invalid_variable("timetable row-time replacement is required"))?;
        validate_explicit_row_times(times, height)?;
    } else if row_times.is_some() {
        return Err(invalid_variable(
            "table input cannot receive timetable RowTimes",
        ));
    }
    let updates = [
        (ROW_NAMES, row_names.as_ref()),
        (ROW_TIMES, row_times.as_ref()),
    ];
    let properties = if row_names.is_some() || row_times.is_some() {
        crate::execution::structure::construct_struct_from_fields_in_optional_context(
            runtime,
            props
                .fields
                .iter()
                .filter(|(name, _)| {
                    !updates
                        .iter()
                        .any(|(updated, value)| name == updated && value.is_some())
                })
                .chain(
                    updates
                        .iter()
                        .filter_map(|(name, value)| value.map(|value| (*name, value.value()))),
                ),
        )?
    } else {
        RootedValue::in_optional_context(Value::Struct(props.clone()), runtime)?
    };
    let mut destination = source.clone();
    remove_obsolete_height(runtime, &mut destination, columns.fields.len(), height)?;
    let height_value = if columns.fields.is_empty() && height != 0 {
        Some(empty_height(height)?)
    } else {
        None
    };
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        [
            (TABLE_VARIABLES_FIELD, variables.value()),
            (TABLE_PROPERTIES_FIELD, properties.value()),
            (PROPERTIES_MEMBER, properties.value()),
        ]
        .into_iter()
        .chain(
            height_value
                .iter()
                .map(|value| (TABLE_EMPTY_HEIGHT_FIELD, value)),
        ),
        allocation,
        invalid_variable,
    )?;
    authority()?;
    validate_tabular_geometry(&destination)?;
    let output = RootedValue::in_optional_context(Value::Object(destination), runtime)?;
    drop(source_root);
    Ok(output)
}
