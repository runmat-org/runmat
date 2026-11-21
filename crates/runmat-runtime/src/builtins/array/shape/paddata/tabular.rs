//! Pad observations through the canonical table generation owner.
use super::*;
use crate::context::host_allocation::CapturedHostAllocation;
use crate::execution::RootedValue;

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: controls::Options<'_>,
) -> BuiltinResult<RootedValue> {
    let owner = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    authority()?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let fill = options
        .fill
        .map(|value| RootedValue::in_optional_context(value.clone(), runtime))
        .transpose()?;
    let Value::Object(object) = source.value() else {
        unreachable!("tabular dispatcher")
    };
    let sizes = controls::Sizes::new(target)?;
    if sizes.len() != 1 {
        return Err(invalid("table padding currently requires one row target"));
    }
    let target_rows = sizes.at(0)?;
    if let Some(dimension) = options.dimension {
        let dimension = controls::Sizes::new(dimension)?;
        if dimension.len() != 1 || dimension.at(0)? != 1 {
            return Err(invalid(
                "table padding currently operates along dimension 1",
            ));
        }
    }
    let variables = crate::builtins::table::table_variables_ref(object)?
        .ok_or_else(|| invalid("table variable storage is missing"))?;
    let rows = crate::builtins::table::table_height(object)?;
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for column in variables.fields.values() {
        if crate::builtins::table::value_row_count(column)? != rows {
            return Err(invalid("table input observation counts disagree"));
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    let custom = match fill.as_ref().map(RootedValue::value) {
        None => None,
        Some(Value::Tensor(value)) if value.len() == 0 => None,
        Some(Value::Cell(value)) if value.data().len() != variables.fields.len() => {
            return Err(invalid(
                "table FillValue cells must match the number of variables",
            ))
        }
        Some(value) => Some(value),
    };
    if target_rows <= rows {
        return RootedValue::in_optional_context(source.value().clone(), runtime);
    }
    let props = match object.property("Properties") {
        Some(Value::Struct(props)) => props,
        _ => {
            return Err(invalid(
                "table padding requires canonical Properties storage",
            ))
        }
    };
    let row_names = match props.fields.get("RowNames") {
        Some(Value::StringArray(names)) if names.data().is_empty() => None,
        Some(Value::Cell(names)) if names.data().is_empty() => None,
        Some(names) => {
            if object.is_class(runmat_types::standard::TIMETABLE) {
                return Err(invalid(
                    "nonempty timetable RowNames metadata is not a qualified R2026a row axis",
                ));
            }
            if options.side != controls::Side::Trailing {
                return Err(invalid(
                    "leading and both-side named-row padding remain unverified",
                ));
            }
            Some(
                crate::builtins::table::append_trailing_default_row_names(
                    runtime,
                    names,
                    rows,
                    target_rows,
                    owner.as_ref(),
                )
                .await?,
            )
        }
        None => return Err(invalid("table row-name metadata is missing")),
    };
    authority()?;
    let row_times = if object.is_class(runmat_types::standard::TIMETABLE) {
        let times = props
            .fields
            .get("RowTimes")
            .ok_or_else(|| invalid("timetable RowTimes are missing"))?;
        Some(
            crate::builtins::table::extend_regular_duration_row_times(
                runtime,
                times,
                rows,
                target_rows,
                options.side.leading_count(target_rows - rows),
                owner.as_ref(),
            )
            .await?,
        )
    } else {
        None
    };
    authority()?;
    let (mut destination, mut roots) =
        crate::execution::structure::replacement::record(variables, runtime)?;
    let dimension = Value::Num(1.);
    for (index, (name, input)) in variables.fields.iter().enumerate() {
        let custom = match custom {
            Some(Value::Cell(values)) => values.get_column_major(index),
            other => other,
        };
        let result = super::evaluate_column(
            runtime,
            input,
            target,
            controls::Options {
                dimension: Some(&dimension),
                fill: custom,
                ..options
            },
        )
        .await?;
        authority()?;
        if crate::builtins::table::value_row_count(result.value())? != target_rows {
            return Err(invalid("padded variable has the wrong observation count"));
        }
        let (result, result_roots) = result.into_value_and_lease();
        destination
            .try_replace_unique(name, result)
            .map_err(|_| invalid("table column destination is no longer unique"))?;
        roots = crate::execution::structure::replacement::lease(
            &Value::Struct(destination.clone()),
            runtime,
        )?;
        drop(result_roots);
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    let columns = RootedValue::in_optional_context(Value::Struct(destination), runtime)?;
    let result = crate::builtins::table::table_replace_observations_owned(
        runtime,
        object,
        columns,
        target_rows,
        row_names,
        row_times,
    )?;
    authority()?;
    drop(roots);
    Ok(result)
}
