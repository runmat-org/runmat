//! Publish a changed observation count with canonical columns and metadata.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;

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
    if columns.fields.is_empty() && height != 0 {
        return Err(invalid_variable(
            "nonzero height without variables needs canonical table geometry support",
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
        if !matches!(times, Value::Object(value) if value.is_class(runmat_types::standard::DATETIME) || value.is_class(runmat_types::standard::DURATION))
            || value_row_count(times)? != height
        {
            return Err(invalid_variable("R2026a timetable RowTimes must be datetime or duration with the new observation count"));
        }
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
    crate::execution::object::replacement::replace_properties(
        runtime,
        &mut destination,
        [
            (TABLE_VARIABLES_FIELD, variables.value()),
            (TABLE_PROPERTIES_FIELD, properties.value()),
            (PROPERTIES_MEMBER, properties.value()),
        ]
        .into_iter(),
        allocation,
        invalid_variable,
    )?;
    authority()?;
    let output = RootedValue::in_optional_context(Value::Object(destination), runtime)?;
    drop(source_root);
    Ok(output)
}
