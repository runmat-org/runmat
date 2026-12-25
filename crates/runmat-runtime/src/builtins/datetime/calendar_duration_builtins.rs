use super::capabilities::SECONDS_PER_DAY;
use super::*;

async fn prepare_calendar_unit_input(name: &'static str, value: Value) -> BuiltinResult<Value> {
    if matches!(value, Value::GpuTensor(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::CALENDAR_DURATION_GPU_INPUT_EXTENSION,
            name,
        )?;
    }
    gather_if_needed_async(&value)
        .await
        .map_err(|err| datetime_error(format!("{name}: {}", err.message())))
}

#[runmat_macros::runtime_builtin(
    name = "calendarDuration",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime",
    context = true
)]
pub(super) async fn calendar_duration_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if !matches!(args.len(), 0 | 1 | 3..=6) {
        return Err(datetime_error(
            "calendarDuration: expected no input, a component matrix, or Y/M/D[/H/M/S] components",
        ));
    }
    if matches!(args.len(), 0 | 4 | 5) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::CALENDAR_DURATION_SHORTHAND_EXTENSION,
            "calendarDuration",
        )?;
    }
    if args.iter().any(|arg| matches!(arg, Value::GpuTensor(_))) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::CALENDAR_DURATION_GPU_INPUT_EXTENSION,
            "calendarDuration",
        )?;
    }
    if args
        .iter()
        .any(|arg| matches!(arg, Value::Bool(_) | Value::LogicalArray(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::CALENDAR_DURATION_LOGICAL_COMPONENT_EXTENSION,
            "calendarDuration",
        )?;
    }
    if args.len() == 1 && is_calendar_duration_object(&args[0]) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::CALENDAR_DURATION_SHORTHAND_EXTENSION,
            "calendarDuration",
        )?;
    }
    let args = gather_retained_args(args, runtime.as_ref()).await?;
    if args.is_empty() {
        return calendar_duration_object_from_components(
            runtime.as_ref(),
            vec![0.0],
            vec![0.0],
            vec![1, 1],
        );
    }
    if args.len() == 1 && is_calendar_duration_object(&args[0]) {
        return Ok(args[0].clone());
    }

    let labels = ["years", "months", "days", "hours", "minutes", "seconds"];
    let positional = match args.len() {
        1 => {
            let components = component_tensor(args[0].clone(), "calendarDuration")?;
            let shape = components.shape().to_vec();
            if shape.len() == 2 && matches!(shape[1], 3 | 6) {
                let rows = shape[0];
                let columns = shape[1];
                let values = tensor::tensor_into_values_f64(components);
                let mut months = Vec::with_capacity(rows);
                let mut days = Vec::with_capacity(rows);
                for row in 0..rows {
                    let part = |column: usize| values[row + column * rows];
                    for column in 0..columns {
                        validate_calendar_component(part(column), column)?;
                    }
                    let month = part(0) * 12.0 + part(1);
                    let day = part(2)
                        + if columns == 6 {
                            part(3) / 24.0 + part(4) / (24.0 * 60.0) + part(5) / SECONDS_PER_DAY
                        } else {
                            0.0
                        };
                    if !month.is_finite() || !day.is_finite() {
                        return Err(datetime_error(
                            "calendarDuration: resulting calendar duration is outside supported range",
                        ));
                    }
                    months.push(month);
                    days.push(day);
                }
                return calendar_duration_object_from_components(
                    runtime.as_ref(),
                    months,
                    days,
                    vec![rows, 1],
                );
            }
            crate::compatibility::ensure_builtin_extension_enabled(
                &runmat_builtins::CALENDAR_DURATION_SHORTHAND_EXTENSION,
                "calendarDuration",
            )?;
            let day_values = tensor::tensor_into_values_f64(components);
            for value in day_values.iter().copied() {
                validate_calendar_component(value, 2)?;
            }
            return calendar_duration_object_from_components(
                runtime.as_ref(),
                vec![0.0; day_values.len()],
                day_values,
                shape,
            );
        }
        3 | 6 => args,
        4 | 5 => args,
        _ => {
            return Err(datetime_error(
                "calendarDuration: expected no input, days, or Y/M/D[/H/M/S] components",
            ))
        }
    };

    let mut arrays = Vec::with_capacity(6);
    for (idx, arg) in positional.into_iter().enumerate() {
        arrays.push(component_tensor(arg, labels[idx])?);
    }
    while arrays.len() < 6 {
        arrays.push(Tensor::new(vec![0.0], vec![1, 1]).unwrap());
    }
    let (broadcasted, shape) = broadcast_component_data(&arrays, &labels)?;
    let len = broadcasted[0].len();
    let mut months = Vec::with_capacity(len);
    let mut days = Vec::with_capacity(len);
    for idx in 0..len {
        for (component, values) in broadcasted.iter().enumerate() {
            validate_calendar_component(values[idx], component)?;
        }
        let month_value = broadcasted[0][idx] * 12.0 + broadcasted[1][idx];
        let day_value = broadcasted[2][idx]
            + broadcasted[3][idx] / 24.0
            + broadcasted[4][idx] / (24.0 * 60.0)
            + broadcasted[5][idx] / SECONDS_PER_DAY;
        if !month_value.is_finite() || !day_value.is_finite() {
            return Err(datetime_error(
                "calendarDuration: resulting calendar duration is outside supported range",
            ));
        }
        months.push(month_value);
        days.push(day_value);
    }
    calendar_duration_object_from_components(runtime.as_ref(), months, days, shape)
}

fn validate_calendar_component(value: f64, component: usize) -> BuiltinResult<()> {
    if !value.is_finite() || (component != 5 && value.fract() != 0.0) {
        return Err(datetime_error(
            "calendarDuration: calendar components must be finite; years, months, days, hours and minutes must be integers",
        ));
    }
    Ok(())
}

#[runmat_macros::runtime_builtin(
    name = "caldays",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn caldays_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let value = prepare_calendar_unit_input("caldays", value).await?;
    calendar_duration_unit_value(value, "caldays", 0.0, 1.0)
}

#[runmat_macros::runtime_builtin(
    name = "calweeks",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calweeks_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let value = prepare_calendar_unit_input("calweeks", value).await?;
    calendar_duration_unit_value(value, "calweeks", 0.0, 7.0)
}

#[runmat_macros::runtime_builtin(
    name = "calmonths",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calmonths_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let value = prepare_calendar_unit_input("calmonths", value).await?;
    calendar_duration_unit_value(value, "calmonths", 1.0, 0.0)
}

#[runmat_macros::runtime_builtin(
    name = "calquarters",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calquarters_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let value = prepare_calendar_unit_input("calquarters", value).await?;
    calendar_duration_unit_value(value, "calquarters", 3.0, 0.0)
}

#[runmat_macros::runtime_builtin(
    name = "calyears",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) async fn calyears_builtin(value: Value) -> crate::BuiltinResult<Value> {
    let value = prepare_calendar_unit_input("calyears", value).await?;
    calendar_duration_unit_value(value, "calyears", 12.0, 0.0)
}

#[runmat_macros::runtime_builtin(
    name = "iscalendarduration",
    binding_variant = "default",
    builtin_path = "crate::builtins::datetime"
)]
pub(super) fn iscalendarduration_builtin(value: Value) -> crate::BuiltinResult<Value> {
    Ok(Value::Bool(is_calendar_duration_object(&value)))
}

#[cfg(test)]
pub(crate) async fn calendar_duration_builtin_source(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    let retained = crate::call::BuiltinArguments::from_borrowed(&args, runtime.as_ref())?;
    calendar_duration_builtin(runtime, retained).await
}

#[cfg(test)]
mod tests;
