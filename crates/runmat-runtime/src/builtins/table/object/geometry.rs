//! One row-count authority: columns, or an exact count for empty-width tables.
use super::*;
use crate::context::RuntimeContext;

pub(in crate::builtins::table) fn empty_height(height: usize) -> BuiltinResult<Value> {
    Ok(Value::Int(runmat_value::IntValue::U64(
        u64::try_from(height)
            .map_err(|_| invalid_variable("table height exceeds exact integer storage"))?,
    )))
}

pub(crate) fn validate_tabular_geometry(object: &ObjectInstance) -> BuiltinResult<()> {
    if is_tabular_object(object) {
        checked_height(object)?;
    }
    Ok(())
}

pub(crate) fn validate_persisted_tabular_geometry(object: &ObjectInstance) -> BuiltinResult<()> {
    if is_tabular_object(object) {
        if !matches!(
            object.property(TABLE_VARIABLES_FIELD),
            Some(Value::Struct(_))
        ) || !matches!(
            object
                .property(TABLE_PROPERTIES_FIELD)
                .or_else(|| object.property(PROPERTIES_MEMBER)),
            Some(Value::Struct(_))
        ) {
            return Err(invalid_variable("persisted tables require RunMat canonical variable/property records; external native table layouts remain unsupported"));
        }
        checked_height(object)?;
    }
    Ok(())
}

pub(in crate::builtins::table) fn height(object: &ObjectInstance) -> BuiltinResult<usize> {
    if let Some(first) =
        table_variables_ref(object)?.and_then(|variables| variables.fields.values().next())
    {
        if object.property(TABLE_EMPTY_HEIGHT_FIELD).is_some() {
            return Err(invalid_variable(
                "nonempty table columns cannot have an independent empty-width height",
            ));
        }
        // Constructors and candidate mutations validate the complete table.
        // Ordinary reads retain the first-column cost; untrusted ingress must
        // call validate_tabular_geometry/validate_persisted_tabular_geometry.
        return value_row_count(first);
    }
    checked_height(object)
}

fn checked_height(object: &ObjectInstance) -> BuiltinResult<usize> {
    let variables = table_variables_ref(object)?;
    let columns = variables.map(|value| &value.fields);
    let count = match object.property(TABLE_EMPTY_HEIGHT_FIELD) {
        None => None,
        Some(Value::Int(runmat_value::IntValue::U64(value))) => {
            Some(usize::try_from(*value).map_err(|_| {
                invalid_variable("table empty-width height exceeds platform limits")
            })?)
        }
        _ => {
            return Err(invalid_variable(
                "table empty-width height must be an exact uint64 scalar",
            ))
        }
    };
    let mut known = if let Some(columns) = columns.filter(|columns| !columns.is_empty()) {
        if count.is_some() {
            return Err(invalid_variable(
                "nonempty table columns cannot have an independent empty-width height",
            ));
        }
        let mut height = None;
        for value in columns.values() {
            let rows = value_row_count(value)?;
            if height.is_some_and(|height| height != rows) {
                return Err(invalid_variable("table column heights disagree"));
            }
            height = Some(rows);
        }
        height
    } else {
        count
    };
    for props in [
        object.property(TABLE_PROPERTIES_FIELD),
        object.property(PROPERTIES_MEMBER),
    ]
    .into_iter()
    .flatten()
    {
        let Value::Struct(props) = props else {
            return Err(invalid_variable(
                "table geometry requires canonical Properties storage",
            ));
        };
        let mut agree = |rows| {
            if known.is_some_and(|height| height != rows) {
                return Err(invalid_variable("table height and row axes disagree"));
            }
            known = Some(rows);
            Ok(())
        };
        match props.fields.get(ROW_NAMES) {
            Some(Value::String(_)) => agree(1)?,
            Some(Value::StringArray(names)) if !names.data().is_empty() => {
                row_name_shape(names.shape())?;
                agree(names.data().len())?
            }
            Some(Value::Cell(names)) if !names.data().is_empty() => {
                row_name_shape(&names.shape)?;
                agree(names.data().len())?;
            }
            None | Some(Value::StringArray(_)) | Some(Value::Cell(_)) => {}
            _ => {
                return Err(invalid_variable(
                    "table RowNames must use canonical text collection storage",
                ))
            }
        }
        if object.is_class(TIMETABLE_CLASS) {
            if let Some(times) = props.fields.get(ROW_TIMES) {
                let rows = value_row_count(times)?;
                if matches!(times, Value::Object(_)) {
                    validate_explicit_row_times(times, rows)?;
                } else {
                    // Preserve the separately mode-gated numeric-axis runtime
                    // extension when reading an existing value; do not relabel
                    // it as a MATLAB R2026a constructor form.
                    match times {
                        Value::Num(_) | Value::Int(_) => {}
                        Value::Tensor(value)
                            if value.len() == rows
                                && value.cols() == 1
                                && value.shape().iter().skip(2).all(|&n| n == 1) => {}
                        _ => {
                            return Err(invalid_variable(
                                "timetable RowTimes must be a single temporal or numeric column",
                            ))
                        }
                    }
                }
                agree(rows)?;
            }
        }
    }
    Ok(known.unwrap_or(0))
}

fn row_name_shape(shape: &[usize]) -> BuiltinResult<()> {
    if shape.iter().take(2).filter(|&&n| n > 1).count() > 1 || shape.iter().skip(2).any(|&n| n != 1)
    {
        return Err(invalid_variable("table RowNames must be a vector"));
    }
    Ok(())
}

/// Retire an obsolete private slot in an unpublished destination. The caller
/// publishes the complete generation only after every subsequent edit succeeds.
pub(in crate::builtins::table) fn remove_obsolete_height(
    runtime: Option<&RuntimeContext>,
    object: &mut ObjectInstance,
    width: usize,
    height: usize,
) -> BuiltinResult<()> {
    if (width != 0 || height == 0) && object.property(TABLE_EMPTY_HEIGHT_FIELD).is_some() {
        crate::execution::object::replacement::remove_property(
            runtime,
            object,
            TABLE_EMPTY_HEIGHT_FIELD,
            |message, cause| {
                crate::context::host_allocation::host_allocation_runtime_error(
                    runtime,
                    "RunMat:table:HostAllocation",
                    message,
                    cause,
                )
            },
            invalid_variable,
        )?;
    }
    Ok(())
}
