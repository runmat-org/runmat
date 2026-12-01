mod stored_component;
pub(super) use stored_component::map as map_stored_datetime_component;
pub(in crate::builtins::datetime) use stored_component::SerialView as BorrowedDatetimeSerial;
pub(super) use stored_component::{map_legacy_component, ComponentKind};
pub(in crate::builtins::datetime) use stored_component::{PreparedControl, Work as CalendarWork};

use super::capabilities::{
    DATETIME_CLASS, DATETIME_GPU_INPUT_EXTENSION, DATETIME_LOGICAL_INPUT_EXTENSION,
};
use super::*;

pub fn datetime_summary(value: &Value) -> BuiltinResult<Option<String>> {
    let Value::Object(obj) = value else {
        return Ok(None);
    };
    if !obj.is_class(DATETIME_CLASS) {
        return Ok(None);
    }
    let shape =
        match runmat_value::zoned_datetime::ZonedArray::from_object(obj).map_err(datetime_error)? {
            Some(zoned) if zoned.len() == 1 => return datetime_display_text(value),
            Some(zoned) => zoned.shape().to_vec(),
            None => {
                let serials = serial_tensor_for_object(obj)?;
                let len = tensor::tensor_element_len(&serials);
                if len == 1 {
                    return datetime_display_text(value);
                }
                tensor::default_shape_for(serials.shape(), len)
            }
        };
    Ok(Some(format!(
        "[{} datetime]",
        shape
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>()
            .join("x")
    )))
}

pub(super) fn component_tensor_from_datetime(
    value: &Value,
    label: &str,
    extractor: impl Fn(&NaiveDateTime) -> f64,
) -> BuiltinResult<Value> {
    let serials = local_serials_from_datetime_value(value)?;
    let values = tensor::tensor_values_f64_cow(&serials);
    let mut out = Vec::with_capacity(values.len());
    for serial in values.iter().copied() {
        out.push(stored_datetime_component(serial, &extractor)?);
    }
    if out.len() == 1 {
        Ok(Value::Num(out[0]))
    } else {
        let shape = serials.shape().to_vec();
        let tensor =
            Tensor::new(out, shape).map_err(|err| datetime_error(format!("{label}: {err}")))?;
        Ok(Value::Tensor(tensor))
    }
}

/// Missing stored datetimes have no numeric calendar component. Keep other
/// invalid serials on the normal conversion error path.
fn stored_datetime_component(
    serial: f64,
    extract: impl FnOnce(&NaiveDateTime) -> f64,
) -> BuiltinResult<f64> {
    if serial.is_nan() {
        return Ok(f64::NAN);
    }
    // Clock components read through the same whole-second snap as display.
    clock_from_serial(serial).map(|date| extract(&date))
}

pub(super) fn component_tensor_from_serials(
    serials: &Tensor,
    label: &str,
    extractor: impl Fn(&NaiveDateTime) -> f64,
) -> BuiltinResult<Value> {
    let values = tensor::tensor_values_f64_cow(serials);
    let mut out = Vec::with_capacity(values.len());
    for serial in values.iter().copied() {
        out.push(if serial.is_finite() {
            extractor(&clock_from_serial(serial)?)
        } else {
            f64::NAN
        });
    }
    let shape = tensor::default_shape_for(serials.shape(), values.len());
    tensor_or_scalar(out, shape)
        .map_err(|err| datetime_error(format!("{label}: {}", err.message())))
}

pub(super) fn is_typed_legacy_numeric(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(tensor) if tensor.integer_storage().is_some() || tensor.as_f32_slice().is_some())
}

pub(super) async fn prepare_legacy_component_input(
    work: &super::allocation::UnboundedCalendarWork<'_>,
    builtin: &'static str,
    value: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    typed_extension: &'static BuiltinExtensionDescriptor,
) -> BuiltinResult<(Value, Option<String>)> {
    work.check()?;
    if rest.len() > 1 {
        return Err(datetime_error(format!(
            "{builtin}: expected at most one component type or legacy date format"
        )));
    }
    if matches!(value, Value::GpuTensor(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_GPU_INPUT_EXTENSION,
            builtin,
        )?;
    }
    if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_LOGICAL_INPUT_EXTENSION,
            builtin,
        )?;
    }
    if is_typed_legacy_numeric(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(typed_extension, builtin)?;
    }
    if rest
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        return Err(datetime_error(format!(
            "{builtin}: component type or legacy date format must be host text"
        )));
    }

    let value = gather_if_needed_async(&value)
        .await
        .map_err(|err| crate::builtins::common::map_control_flow_with_builtin(err, builtin))?;
    work.check()?;
    let option = rest
        .first()
        .map(|value| scalar_text(value, &format!("{builtin} component type or date format")))
        .transpose()?;
    Ok((value, option))
}

pub(super) fn numeric_component_from_modern_or_legacy(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
    value: Value,
    legacy_format: Option<&str>,
    extractor: impl Fn(&NaiveDateTime) -> f64,
) -> BuiltinResult<Value> {
    if is_datetime_object(&value) {
        if legacy_format.is_some() {
            return Err(datetime_error(format!(
                "{builtin}: legacy date format is not supported for datetime input"
            )));
        }
        return component_tensor_from_datetime(&value, builtin, extractor);
    }
    let serials = match value {
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            let (components, shape) =
                map_legacy_component_text(runtime, value, legacy_format, builtin, extractor)?;
            return tensor_or_scalar(components, shape)
                .map_err(|err| datetime_error(format!("{builtin}: {}", err.message())));
        }
        value => serial_tensor_from_value(value, &format!("{builtin} legacy serial input"))?,
    };
    component_tensor_from_serials(&serials, builtin, extractor)
}

pub(super) fn month_name(month: u32, short: bool) -> &'static str {
    const FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let index = month.saturating_sub(1) as usize;
    if short {
        SHORT.get(index).copied().unwrap_or("")
    } else {
        FULL.get(index).copied().unwrap_or("")
    }
}

pub(super) fn month_names_from_datetime(value: &Value, short: bool) -> BuiltinResult<Value> {
    let serials = local_serials_from_datetime_value(value)?;
    let values = tensor::tensor_values_f64_cow(&serials);
    let shape = tensor::default_shape_for(serials.shape(), values.len());
    let mut out = Vec::with_capacity(values.len());
    for serial in values.iter().copied() {
        let text = if serial.is_finite() {
            month_name(clock_from_serial(serial)?.month(), short)
        } else {
            ""
        };
        out.push(Value::CharArray(CharArray::new_row(text)));
    }
    runmat_value::CellArray::new_with_shape(out, shape)
        .map(Value::Cell)
        .map_err(|err| datetime_error(format!("month: {err}")))
}

pub(super) fn tensor_or_scalar(data: Vec<f64>, shape: Vec<usize>) -> BuiltinResult<Value> {
    if data.len() == 1 {
        Ok(Value::Num(data[0]))
    } else {
        Ok(Value::Tensor(Tensor::new(data, shape).map_err(|err| {
            datetime_error(format!("datetime: {err}"))
        })?))
    }
}

/// Comparison results: a logical scalar or a logical array of `shape`.
pub(super) fn logical_or_scalar(data: Vec<bool>, shape: Vec<usize>) -> BuiltinResult<Value> {
    if data.len() == 1 {
        Ok(Value::Bool(data[0]))
    } else {
        runmat_value::LogicalArray::new(data.into_iter().map(u8::from).collect(), shape)
            .map(Value::LogicalArray)
            .map_err(|err| datetime_error(format!("datetime: {err}")))
    }
}

pub(super) fn numeric_or_datetime_serial_tensor(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    context: &str,
) -> BuiltinResult<Tensor> {
    match &value {
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => local_serial_tensor_for_object(obj),
        Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
            let (serials, shape, _) = parse_text_input_with_runtime(&value, None, runtime)?;
            Tensor::new(serials, shape).map_err(|err| datetime_error(format!("{context}: {err}")))
        }
        _ => serial_tensor_from_value(value, context),
    }
}

pub(super) fn datevec_components_from_serial(serial: f64) -> BuiltinResult<[f64; 6]> {
    let naive = clock_from_serial(serial)?;
    Ok([
        naive.year() as f64,
        naive.month() as f64,
        naive.day() as f64,
        naive.hour() as f64,
        naive.minute() as f64,
        naive.second() as f64 + f64::from(naive.nanosecond()) / 1_000_000_000.0,
    ])
}

pub(super) fn datevec_matrix_from_serial_tensor(serials: &Tensor) -> BuiltinResult<Tensor> {
    let values = tensor::tensor_values_f64_cow(serials);
    let rows = values.len();
    let mut data = vec![0.0; rows.saturating_mul(6)];
    for (row, serial) in values.iter().enumerate() {
        let components = datevec_components_from_serial(*serial)?;
        for col in 0..6 {
            data[col * rows + row] = components[col];
        }
    }
    Tensor::new(data, vec![rows, 6]).map_err(|err| datetime_error(format!("datevec: {err}")))
}

pub(crate) fn current_naive_local(
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<NaiveDateTime> {
    let runtime = runtime
        .ok_or_else(|| datetime_error("current calendar time requires a runtime context"))?;
    let timing = runtime.service_ports().timing()?;
    timing
        .local_datetime_at_instant(wall_calendar_instant(timing.wall_time_since_epoch())?)
        .ok_or_else(|| {
            datetime_error("current calendar time is unavailable under the runtime clock policy")
        })
}

pub(super) fn wall_calendar_instant(
    sample: std::time::Duration,
) -> BuiltinResult<crate::context::RuntimeCalendarInstant> {
    crate::context::RuntimeCalendarInstant::from_epoch_duration(sample)
        .ok_or_else(|| datetime_error("current clock is outside the signed calendar range"))
}

pub(super) fn days_in_month(year: i32, month: u32) -> BuiltinResult<u32> {
    let _ = NaiveDate::from_ymd_opt(year, month, 1)
        .ok_or_else(|| datetime_error("eomday: invalid year/month"))?;
    let (next_year, next_month) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    let next = NaiveDate::from_ymd_opt(next_year, next_month, 1)
        .ok_or_else(|| datetime_error("eomday: invalid year/month"))?;
    Ok((next - Duration::days(1)).day())
}
