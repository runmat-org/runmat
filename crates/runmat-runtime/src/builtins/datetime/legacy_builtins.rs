use super::capabilities::{
    BUILTIN_NAME, DATETIME_CLASS, DATETIME_GPU_INPUT_EXTENSION, DATETIME_LOGICAL_INPUT_EXTENSION,
    SECONDS_PER_DAY,
};
use super::*;
use runmat_builtins::{
    DATENUM_PARTIAL_COMPONENT_EXTENSION, ISBETWEEN_SERIAL_DATE_EXTENSION,
    LEGACY_TYPED_NUMERIC_EXTENSION,
};

fn preflight_legacy_inputs<'a>(
    builtin: &'static str,
    mut values: impl Iterator<Item = &'a Value> + Clone,
    typed_numeric_is_extension: bool,
) -> BuiltinResult<()> {
    if values
        .clone()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_GPU_INPUT_EXTENSION,
            builtin,
        )?;
    }
    if values
        .clone()
        .any(|value| matches!(value, Value::Bool(_) | Value::LogicalArray(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_LOGICAL_INPUT_EXTENSION,
            builtin,
        )?;
    }
    if typed_numeric_is_extension && values.any(is_typed_legacy_numeric) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &LEGACY_TYPED_NUMERIC_EXTENSION,
            builtin,
        )?;
    }
    Ok(())
}

#[runmat_macros::runtime_builtin(
    name = "datenum",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default",
    context = true
)]
pub(super) async fn datenum_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let formatted = matches!(args.len(), 2 | 3)
        && matches!(
            &args[0],
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        );
    if !runmat_builtins::DATENUM_CATALOG_ENTRY
        .descriptor
        .accepts_input_count(args.len())
        || (args.len() == 2 && !formatted)
    {
        return Err(datetime_error(
            "datenum: expected datetime, text, date vector, or Y/M/D components",
        ));
    }
    if matches!(args.len(), 4 | 5) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATENUM_PARTIAL_COMPONENT_EXTENSION,
            "datenum",
        )?;
    }
    preflight_legacy_inputs("datenum", args.iter(), true)?;
    let owner = super::allocation::datenum::capture(runtime.as_ref())?;
    if let Some(owner) = owner {
        let runtime = runtime.as_ref().expect("managed owner has runtime context");
        return super::allocation::datenum::managed(runtime, owner, args).await;
    }
    let work = super::allocation::UnboundedCalendarWork::admit(runtime.as_ref(), "datenum")?;
    let args = args
        .try_map_preserving_roots_async(args.len(), runtime.as_ref(), async |index| {
            work.check()?;
            let gather = gather_if_needed_async(&args[index]);
            let value = match runtime.as_ref() {
                Some(runtime) => runtime.scope(gather).await,
                None => gather.await,
            }
            .map_err(|source| datetime_gather_error(runtime.as_ref(), source))?;
            work.check()?;
            Ok(value)
        })
        .await
        .map_err(super::allocation::datenum::never)?;
    let tensor = match args.len() {
        0 => Tensor::new(
            vec![datenum_from_naive(current_naive_local(runtime.as_ref())?)],
            vec![1, 1],
        )
        .map_err(|err| datetime_error(format!("datenum: {err}")))?,
        2 | 3 if formatted => {
            let options = LegacyInput::new(&args[1], args.get(2))?;
            let (serials, shape, _) =
                parse_text_input(&args[0], None, runtime.as_ref(), true, Some(&options))?;
            Tensor::new(serials, shape).map_err(|err| datetime_error(format!("datenum: {err}")))?
        }
        1 => match &args[0] {
            Value::Object(obj) if obj.is_class(DATETIME_CLASS) => {
                local_serial_tensor_for_object(obj)?
            }
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
                let (serials, shape, _) = parse_legacy_text_input(&args[0], runtime.as_ref())?;
                Tensor::new(serials, shape)
                    .map_err(|err| datetime_error(format!("datenum: {err}")))?
            }
            Value::Tensor(_) => {
                if let Ok(datevec) = tensor_from_datevec_like(args[0].clone(), "datenum") {
                    datenum_from_datevec_tensor(&datevec, "datenum")?
                } else {
                    serial_tensor_from_value(args[0].clone(), "datenum")?
                }
            }
            _ => serial_tensor_from_value(args[0].clone(), "datenum")?,
        },
        3..=6 => {
            let datetime = build_from_components(runtime.as_ref(), args, None)?;
            serials_from_datetime_value(&datetime)?
        }
        _ => {
            return Err(datetime_error(
                "datenum: expected datetime, text, date vector, or Y/M/D components",
            ))
        }
    };
    work.check()?;
    if tensor::tensor_element_len(&tensor) == 1 {
        Ok(Value::Num(tensor::tensor_value_f64(&tensor, 0)))
    } else {
        Ok(Value::Tensor(tensor))
    }
}

#[runmat_macros::runtime_builtin(
    name = "datevec",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default",
    context = true
)]
pub(super) async fn datevec_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 6) {
        return Err(datetime_error("datevec: supports at most six outputs"));
    }
    preflight_legacy_inputs("datevec", [&value].into_iter(), true)?;
    let value = gather_if_needed_async(&value)
        .await
        .map_err(|err| datetime_error(format!("datevec: {}", err.message())))?;
    let serials = match rest.len() {
        0 => numeric_or_datetime_serial_tensor(runtime.as_ref(), value, "datevec")?,
        1 | 2 => {
            let options = LegacyInput::new(&rest[0], rest.get(1))?;
            let (serials, shape, _) =
                parse_text_input(&value, None, runtime.as_ref(), true, Some(&options))?;
            Tensor::new(serials, shape).map_err(|err| datetime_error(format!("datevec: {err}")))?
        }
        _ => {
            return Err(datetime_error(
                "datevec: expected a date, optional format and optional pivot year",
            ))
        }
    };
    let matrix = datevec_matrix_from_serial_tensor(&serials)?;
    if let Some(out_count) = crate::output_count::current_output_count().filter(|count| *count != 1)
    {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        let mut outputs = Vec::with_capacity(out_count.min(6));
        let matrix_values = tensor::tensor_values_f64_cow(&matrix);
        let (matrix_rows, _) = datevec_matrix_dimensions(&matrix);
        for col in 0..6.min(out_count) {
            let mut data = Vec::with_capacity(matrix_rows);
            for row in 0..matrix_rows {
                data.push(matrix_values[col * matrix_rows + row]);
            }
            outputs.push(if data.len() == 1 {
                Value::Num(data[0])
            } else {
                Value::Tensor(
                    Tensor::new(data, vec![matrix_rows, 1])
                        .map_err(|err| datetime_error(format!("datevec: {err}")))?,
                )
            });
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count, outputs,
        ));
    }
    Ok(Value::Tensor(matrix))
}

#[runmat_macros::runtime_builtin(
    name = "datestr",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default",
    context = true
)]
pub(super) async fn datestr_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if rest.len() > 2 {
        return Err(datetime_error(
            "datestr: expected a date, optional format and optional local flag",
        ));
    }
    preflight_legacy_inputs("datestr", [&value].into_iter(), true)?;
    if rest
        .iter()
        .any(|option| matches!(option, Value::GpuTensor(_)))
    {
        return Err(datetime_error(
            "datestr: format must be host text or a scalar double code",
        ));
    }
    let value = gather_in_runtime(runtime.as_ref(), &value)
        .await
        .map_err(|err| datetime_error(format!("datestr: {}", err.message())))?;
    let rest = gather_retained_args(rest, runtime.as_ref()).await?;
    let pivot = if rest.len() == 2 && matches!(&rest[1], Value::Num(_) | Value::Tensor(_)) {
        Some(LegacyInput::new(&rest[1], None)?)
    } else {
        None
    };
    let format = match rest.len() {
        2 if pivot.is_none() => {
            if !scalar_text(&rest[1], "datestr locale")?.eq_ignore_ascii_case("local") {
                return Err(datetime_error("datestr: expected 'local' after the format"));
            }
            parse_datestr_format(rest.first())?
        }
        1 if matches!(
            &rest[0],
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
        ) && scalar_text(&rest[0], "datestr format")?.eq_ignore_ascii_case("local") =>
        {
            parse_datestr_format(None)?
        }
        _ => parse_datestr_format(rest.first())?,
    };
    let serials = match &value {
        _ if pivot.is_some() => {
            let (serials, shape, _) =
                parse_text_input(&value, None, runtime.as_ref(), true, pivot.as_ref())?;
            Tensor::new(serials, shape).map_err(|err| datetime_error(format!("datestr: {err}")))?
        }
        Value::Tensor(_) => {
            if let Ok(datevec) = tensor_from_datevec_like(value.clone(), "datestr") {
                datenum_from_datevec_tensor(&datevec, "datestr")?
            } else {
                numeric_or_datetime_serial_tensor(runtime.as_ref(), value, "datestr")?
            }
        }
        _ => numeric_or_datetime_serial_tensor(runtime.as_ref(), value, "datestr")?,
    };
    let serial_values = tensor::tensor_values_f64_cow(&serials);
    let format = format.resolve_default(&serial_values)?;
    let mut rows = Vec::with_capacity(serial_values.len());
    for serial in serial_values.iter() {
        rows.push(format.render(*serial)?);
    }
    Ok(Value::CharArray(char_array_from_rows(&rows, "datestr")?))
}

#[runmat_macros::runtime_builtin(
    name = "weekday",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default",
    context = true
)]
pub(super) async fn weekday_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if rest.len() > 2 {
        return Err(datetime_error(
            "weekday: expected a date, optional day form and optional language",
        ));
    }
    if crate::output_count::current_output_count().is_some_and(|count| count > 2) {
        return Err(datetime_error("weekday: supports at most two outputs"));
    }
    let mut long_names = false;
    for (index, option) in rest.iter().enumerate() {
        match scalar_text(option, "weekday option")?
            .to_ascii_lowercase()
            .as_str()
        {
            "short" if index == 0 => {}
            "long" if index == 0 => long_names = true,
            "en_us" if index + 1 == rest.len() => {}
            "local" if index + 1 == rest.len() => {
                let locale = ["LC_ALL", "LC_TIME", "LANG"]
                    .into_iter()
                    .filter_map(|key| std::env::var(key).ok())
                    .find(|v| !v.is_empty())
                    .unwrap_or_default();
                let language = locale.split(['_', '.', '-']).next().unwrap_or_default();
                if !matches!(language, "" | "C" | "POSIX" | "en") {
                    return Err(datetime_error(
                        "weekday: local weekday names are available only for English locales",
                    ));
                }
            }
            _ => {
                return Err(datetime_error(
                    "weekday: expected 'short' or 'long' followed by optional 'en_US' or 'local'",
                ))
            }
        }
    }
    preflight_legacy_inputs("weekday", [&value].into_iter(), false)?;
    let value = gather_in_runtime(runtime.as_ref(), &value)
        .await
        .map_err(|err| datetime_error(format!("weekday: {}", err.message())))?;
    let serials = numeric_or_datetime_serial_tensor(runtime.as_ref(), value, "weekday")?;
    let serial_values = tensor::tensor_values_f64_cow(&serials);
    let mut nums = Vec::with_capacity(serial_values.len());
    let include_names = crate::output_count::current_output_count() == Some(2);
    let mut names = if include_names {
        Vec::with_capacity(serial_values.len())
    } else {
        Vec::new()
    };
    for serial in serial_values.iter() {
        let weekday = naive_from_datenum(*serial)?.weekday();
        nums.push(f64::from(weekday.num_days_from_sunday()) + 1.0);
        if include_names {
            names.push(
                match (weekday, long_names) {
                    (Weekday::Sun, true) => "Sunday",
                    (Weekday::Mon, true) => "Monday",
                    (Weekday::Tue, true) => "Tuesday",
                    (Weekday::Wed, true) => "Wednesday",
                    (Weekday::Thu, true) => "Thursday",
                    (Weekday::Fri, true) => "Friday",
                    (Weekday::Sat, true) => "Saturday",
                    (Weekday::Sun, false) => "Sun",
                    (Weekday::Mon, false) => "Mon",
                    (Weekday::Tue, false) => "Tues",
                    (Weekday::Wed, false) => "Wed",
                    (Weekday::Thu, false) => "Thurs",
                    (Weekday::Fri, false) => "Fri",
                    (Weekday::Sat, false) => "Sat",
                }
                .to_string(),
            );
        }
    }
    let shape = tensor::default_shape_for(serials.shape(), serial_values.len());
    let num_value = tensor_or_scalar(nums, shape.clone())?;
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count < 2 {
            return Ok(crate::output_count::output_list_with_padding(
                out_count,
                vec![num_value],
            ));
        }
        let name_value = Value::CharArray(char_array_from_rows(&names, "weekday")?);
        return Ok(crate::output_count::output_list_with_padding(
            out_count,
            vec![num_value, name_value],
        ));
    }
    Ok(num_value)
}

#[runmat_macros::runtime_builtin(
    name = "eomday",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default"
)]
pub(super) async fn eomday_builtin(year: Value, month: Value) -> crate::BuiltinResult<Value> {
    preflight_legacy_inputs("eomday", [&year, &month].into_iter(), false)?;
    let year = gather_if_needed_async(&year)
        .await
        .map_err(|err| datetime_error(format!("eomday: {}", err.message())))?;
    let month = gather_if_needed_async(&month)
        .await
        .map_err(|err| datetime_error(format!("eomday: {}", err.message())))?;
    let years = component_tensor(year, "year")?;
    let months = component_tensor(month, "month")?;
    let (year_data, month_data, shape) =
        tensor::binary_numeric_tensors(&years, &months, "eomday", BUILTIN_NAME)?;
    let mut out = Vec::with_capacity(year_data.len());
    for (year, month) in year_data.iter().zip(month_data.iter()) {
        let year = round_component(*year, "year", -262_000, 262_000)? as i32;
        let month = round_component(*month, "month", 1, 12)? as u32;
        out.push(f64::from(days_in_month(year, month)?));
    }
    tensor_or_scalar(out, shape)
}

#[runmat_macros::runtime_builtin(
    name = "etime",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default"
)]
pub(super) async fn etime_builtin(t2: Value, t1: Value) -> crate::BuiltinResult<Value> {
    preflight_legacy_inputs("etime", [&t2, &t1].into_iter(), true)?;
    let t2 = gather_if_needed_async(&t2)
        .await
        .map_err(|err| datetime_error(format!("etime: {}", err.message())))?;
    let t1 = gather_if_needed_async(&t1)
        .await
        .map_err(|err| datetime_error(format!("etime: {}", err.message())))?;
    let t2 = datenum_from_datevec_tensor(&tensor_from_datevec_like(t2, "etime")?, "etime")?;
    let t1 = datenum_from_datevec_tensor(&tensor_from_datevec_like(t1, "etime")?, "etime")?;
    let (left, right, shape) = tensor::binary_numeric_tensors(&t2, &t1, "etime", BUILTIN_NAME)?;
    let out = left
        .iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b) * SECONDS_PER_DAY)
        .collect::<Vec<_>>();
    tensor_or_scalar(out, shape)
}

#[runmat_macros::runtime_builtin(
    name = "isbetween",
    builtin_path = "crate::builtins::datetime",
    binding_variant = "default",
    context = true
)]
pub(super) async fn isbetween_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    lower: Value,
    upper: Value,
) -> crate::BuiltinResult<Value> {
    if [&value, &lower, &upper].iter().any(|operand| {
        matches!(
            operand,
            Value::Num(_)
                | Value::Int(_)
                | Value::Tensor(_)
                | Value::String(_)
                | Value::StringArray(_)
                | Value::CharArray(_)
        )
    }) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISBETWEEN_SERIAL_DATE_EXTENSION,
            "isbetween",
        )?;
    }
    preflight_legacy_inputs("isbetween", [&value, &lower, &upper].into_iter(), false)?;
    let value = gather_if_needed_async(&value)
        .await
        .map_err(|err| datetime_error(format!("isbetween: {}", err.message())))?;
    let lower = gather_if_needed_async(&lower)
        .await
        .map_err(|err| datetime_error(format!("isbetween: {}", err.message())))?;
    let upper = gather_if_needed_async(&upper)
        .await
        .map_err(|err| datetime_error(format!("isbetween: {}", err.message())))?;
    // Zoned operands compare as instants, so bounds in another zone work;
    // zoned and unzoned values do not compare.
    let zoned = [&value, &lower, &upper]
        .iter()
        .map(|value| is_zoned_datetime(value))
        .collect::<BuiltinResult<Vec<_>>>()?;
    let (values, lower, upper) = if zoned.iter().any(|zoned| *zoned) {
        if !zoned.iter().all(|zoned| *zoned) {
            return Err(datetime_error(
                "isbetween: cannot compare zoned datetime with an unzoned operand",
            ));
        }
        (
            instant_day_tensor(&value)?,
            instant_day_tensor(&lower)?,
            instant_day_tensor(&upper)?,
        )
    } else {
        (
            numeric_or_datetime_serial_tensor(runtime.as_ref(), value, "isbetween")?,
            numeric_or_datetime_serial_tensor(runtime.as_ref(), lower, "isbetween")?,
            numeric_or_datetime_serial_tensor(runtime.as_ref(), upper, "isbetween")?,
        )
    };
    let (values_data, lower_data, upper_data, shape) =
        implicit_broadcast_three_numeric_tensors(&values, &lower, &upper, "isbetween")?;
    let out = values_data
        .iter()
        .zip(lower_data.iter())
        .zip(upper_data.iter())
        .map(|((value, lower), upper)| u8::from(value >= lower && value <= upper))
        .collect::<Vec<_>>();
    if out.len() == 1 {
        Ok(Value::Bool(out[0] != 0))
    } else {
        Ok(Value::LogicalArray(
            runmat_value::LogicalArray::new(out, shape)
                .map_err(|err| datetime_error(format!("isbetween: {err}")))?,
        ))
    }
}
#[cfg(test)]
pub(crate) async fn datenum_builtin_source(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    datenum_builtin(
        None,
        crate::call::BuiltinArguments::from_borrowed(&args, None)?,
    )
    .await
}
#[cfg(test)]
pub(crate) async fn datestr_builtin_source(
    value: Value,
    rest: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    datestr_builtin(
        None,
        value,
        crate::call::BuiltinArguments::from_borrowed(&rest, None)?,
    )
    .await
}
#[cfg(test)]
pub(crate) async fn weekday_builtin_source(
    value: Value,
    rest: Vec<Value>,
) -> crate::BuiltinResult<Value> {
    weekday_builtin(
        None,
        value,
        crate::call::BuiltinArguments::from_borrowed(&rest, None)?,
    )
    .await
}
