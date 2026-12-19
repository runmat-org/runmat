use super::capabilities::{
    BUILTIN_NAME, DATETIME_CLASS, DATETIME_LOGICAL_INPUT_EXTENSION, DEFAULT_DATETIME_FORMAT,
    FORMAT_FIELD, SECONDS_PER_DAY, SERIAL_FIELD, UNIX_DATENUM,
};
use super::*;

pub(super) fn datetime_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(BUILTIN_NAME)
        .with_identifier(
            DATETIME_ERROR_INVALID_INPUT
                .identifier
                .expect("datetime invalid-input descriptor identifier"),
        )
        .build()
}

pub(super) fn datetime_utf16_error(source: runmat_value::Utf16DecodeError) -> RuntimeError {
    build_runtime_error("datetime: malformed UTF-16 character input")
        .with_builtin(BUILTIN_NAME)
        .with_identifier(
            DATETIME_ERROR_INVALID_INPUT
                .identifier
                .expect("datetime invalid-input descriptor identifier"),
        )
        .with_source(source)
        .build()
}

pub(super) fn datetime_argument_error(message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin(BUILTIN_NAME)
        .with_identifier(
            DATETIME_ERROR_INVALID_ARGUMENT
                .identifier
                .expect("datetime invalid-argument descriptor identifier"),
        )
        .build()
}

pub(super) fn datetime_execution_error(
    runtime: Option<&crate::context::RuntimeContext>,
    source: crate::execution::ExecutionServiceError,
) -> RuntimeError {
    let mut error = if source == crate::execution::ExecutionServiceError::Cancelled {
        build_runtime_error("datetime: execution was cancelled")
            .with_builtin(BUILTIN_NAME)
            .with_identifier(format!(
                "{}:Cancelled",
                runtime.map_or(
                    "RunMat".to_string(),
                    crate::context::RuntimeContext::error_namespace
                )
            ))
            .build()
    } else {
        source.clone().into_runtime_error()
    };
    error.source = Some(Box::new(source));
    error
}

pub(super) fn datetime_gather_error(
    runtime: Option<&crate::context::RuntimeContext>,
    source: RuntimeError,
) -> RuntimeError {
    let mut cause: &(dyn std::error::Error + 'static) = &source;
    let cancelled = loop {
        if matches!(
            cause.downcast_ref::<crate::execution::ExecutionServiceError>(),
            Some(crate::execution::ExecutionServiceError::Cancelled)
        ) {
            break true;
        }
        let Some(next) = cause.source() else {
            break false;
        };
        cause = next;
    };
    let mut error = if cancelled {
        build_runtime_error("datetime: execution was cancelled")
            .with_builtin(BUILTIN_NAME)
            .with_identifier(format!(
                "{}:Cancelled",
                runtime.map_or(
                    "RunMat".to_string(),
                    crate::context::RuntimeContext::error_namespace
                )
            ))
            .build()
    } else {
        datetime_error(format!("datetime: {}", source.message()))
    };
    error.source = Some(Box::new(source));
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

pub(super) fn ensure_datetime_class_registered() {
    crate::class_registry::ensure_datetime_registered();
}

pub(super) fn scalar_text(value: &Value, context: &str) -> BuiltinResult<String> {
    match value {
        Value::String(text) => Ok(nonmissing_text(text, context)?.to_owned()),
        Value::StringArray(array) if array.data().len() == 1 => {
            Ok(nonmissing_text(&array.data()[0], context)?.to_owned())
        }
        Value::CharArray(array) if array.rows == 1 => {
            runmat_value::decode_utf16_code_units(array.data()).map_err(datetime_utf16_error)
        }
        _ => Err(datetime_error(format!(
            "datetime: {context} must be a string scalar or character vector"
        ))),
    }
}

pub(super) fn tensor_from_numeric(value: Value, context: &str) -> BuiltinResult<Tensor> {
    if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DATETIME_LOGICAL_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    tensor::value_into_tensor_for(context, value)
        .map_err(|message| datetime_error(format!("datetime: {message}")))
}

pub(super) fn validate_authoritative_integer_storage(
    tensor: &Tensor,
    context: &str,
) -> BuiltinResult<()> {
    let Some(storage) = tensor.integer_storage() else {
        return Ok(());
    };
    for index in 0..storage.len() {
        let value = storage
            .value_at(index)
            .expect("index is within integer storage");
        let Some(value) = value.try_to_i64() else {
            return Err(datetime_error(format!(
                "datetime: {context} integer value is outside the supported calendar range"
            )));
        };
        // Chrono's civil calendar is far narrower than i64. Reject from exact
        // storage while the value is still authoritative; every admitted
        // integer is then exactly representable at the serial-date boundary.
        if !(-1_000_000_000..=1_000_000_000).contains(&value) {
            return Err(datetime_error(format!(
                "datetime: {context} integer value is outside the supported calendar range"
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_authoritative_serial_storage(
    tensor: &Tensor,
    context: &str,
) -> BuiltinResult<()> {
    let Some(storage) = tensor.integer_storage() else {
        return Ok(());
    };
    for index in 0..storage.len() {
        let value = storage
            .value_at(index)
            .expect("index is within integer storage");
        let Some(value) = value.try_to_i64() else {
            return Err(datetime_error(format!(
                "datetime: {context} integer serial is outside the supported serial-date range"
            )));
        };
        // RunMat's current serial-date representation and Chrono-backed civil
        // calendar are narrower than i64. Establish that boundary from exact
        // storage so no wide I64/U64 is rounded into apparent admissibility.
        if !(-1_000_000_000..=1_000_000_000).contains(&value) {
            return Err(datetime_error(format!(
                "datetime: {context} integer serial is outside the supported serial-date range"
            )));
        }
    }
    Ok(())
}

pub(super) fn serial_tensor_from_value(value: Value, context: &str) -> BuiltinResult<Tensor> {
    let tensor = tensor_from_numeric(value, context)?;
    validate_authoritative_serial_storage(&tensor, context)?;
    let tensor = tensor::integer_tensor_to_f64(tensor)
        .map_err(|err| datetime_error(format!("datetime: {err}")))?;
    // Keep explicit empty and N-D numeric geometry; collapsing every empty
    // input to 0-by-1 would change the shape of date-array comparisons.
    let shape = if tensor.shape().is_empty() {
        vec![1, 1]
    } else {
        tensor.shape().to_vec()
    };
    let values = tensor::tensor_into_values_f64(tensor);
    Tensor::new(values, shape).map_err(|err| datetime_error(format!("datetime: {err}")))
}

pub(super) fn format_for_object(obj: &ObjectInstance) -> BuiltinResult<String> {
    Ok(match obj.properties().get(FORMAT_FIELD) {
        Some(Value::String(text)) => nonmissing_text(text, "Format")?.to_owned(),
        Some(Value::StringArray(array)) if array.data().len() == 1 => {
            nonmissing_text(&array.data()[0], "Format")?.to_owned()
        }
        Some(Value::CharArray(array)) if array.rows == 1 => {
            runmat_value::decode_utf16_code_units(array.data()).map_err(datetime_utf16_error)?
        }
        _ => DEFAULT_DATETIME_FORMAT.to_string(),
    })
}

pub(crate) fn serial_tensor_for_object(obj: &ObjectInstance) -> BuiltinResult<Tensor> {
    match runmat_value::zoned_datetime::civil_serial(obj).map_err(datetime_error)? {
        Some(Value::Tensor(tensor)) => Ok(tensor.clone()),
        Some(Value::Num(value)) => Tensor::new(vec![*value], vec![1, 1])
            .map_err(|err| datetime_error(format!("datetime: {err}"))),
        Some(other) => Err(datetime_error(format!(
            "datetime: invalid internal serial storage {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Err(datetime_error("datetime: missing internal serial storage")),
    }
}

/// Civil (wall-clock) serial dates of a datetime array. An unzoned array
/// stores them directly; a zoned array maps each instant to the clock time in
/// its own TimeZone, the frame in which MATLAB reports the components of a
/// zoned datetime (hour, day, ymd, datenum, ...). NaT maps to NaN.
pub(crate) fn local_serial_tensor_for_object(obj: &ObjectInstance) -> BuiltinResult<Tensor> {
    let Some((clocks, shape)) = local_clocks_for_zoned_object(obj)? else {
        return serial_tensor_for_object(obj);
    };
    let serials = clocks
        .into_iter()
        .map(|clock| clock.map_or(f64::NAN, serial_for_clock))
        .collect();
    Tensor::new(serials, shape).map_err(|err| datetime_error(format!("datetime: {err}")))
}

/// The clock times of a zoned array in its own TimeZone at full (nanosecond)
/// precision, with their shape; `None` for an unzoned array. NaT is `None`.
/// Components such as `second` read these directly, so they keep the
/// nanoseconds that a serial date (about 10 microseconds) cannot carry.
#[allow(clippy::type_complexity)]
pub(crate) fn local_clocks_for_zoned_object(
    obj: &ObjectInstance,
) -> BuiltinResult<Option<(Vec<Option<NaiveDateTime>>, Vec<usize>)>> {
    let Some(zoned) =
        runmat_value::zoned_datetime::ZonedArray::from_object(obj).map_err(datetime_error)?
    else {
        return Ok(None);
    };
    let calendar = crate::context::ZonedCivilCalendar::capture(zoned.time_zone(), None)?;
    let mut clocks = Vec::with_capacity(zoned.len());
    for index in 0..zoned.len() {
        clocks.push(match zoned.at(index).map_err(datetime_error)? {
            Some(instant) => Some(
                calendar
                    .at(instant)
                    .ok_or_else(|| {
                        datetime_error("datetime: instant is outside the supported calendar range")
                    })?
                    .naive_local(),
            ),
            None => None,
        });
    }
    Ok(Some((clocks, zoned.shape().to_vec())))
}

/// The serial date of a clock time, chosen among the nearest doubles so that
/// it reads back in the same whole second (`naive_from_datenum` floors the
/// seconds, and one ulp of a present-day serial is about 10 microseconds).
fn serial_for_clock(clock: NaiveDateTime) -> f64 {
    let serial = datenum_from_naive(clock);
    let whole = clock.and_utc().timestamp();
    [serial, serial.next_up(), serial.next_down()]
        .into_iter()
        .find(|candidate| {
            naive_from_datenum(*candidate).is_ok_and(|read| read.and_utc().timestamp() == whole)
        })
        .unwrap_or(serial)
}

/// The clock time of a serial date, snapped to the whole second when it lies
/// within 50 microseconds of one. A present-day serial resolves only about
/// 10 microseconds, so a clock time such as 02:30:00 must not read back as
/// 02:29:59.99999 before it is placed in a time zone; genuine fractions of a
/// second are kept.
pub(crate) fn clock_from_serial(serial: f64) -> BuiltinResult<NaiveDateTime> {
    const SNAP_NANOS: u32 = 50_000;
    let naive = naive_from_datenum(serial)?;
    let nanos = naive.nanosecond();
    let base = naive.with_nanosecond(0).unwrap_or(naive);
    if nanos < SNAP_NANOS {
        Ok(base)
    } else if nanos > 1_000_000_000 - SNAP_NANOS {
        base.checked_add_signed(Duration::seconds(1))
            .ok_or_else(|| {
                datetime_error("datetime: serial date number is outside the supported range")
            })
    } else {
        Ok(naive)
    }
}

pub(crate) fn is_zoned_datetime(value: &Value) -> BuiltinResult<bool> {
    match value {
        Value::Object(obj) => Ok(runmat_value::zoned_datetime::ZonedArray::from_object(obj)
            .map_err(datetime_error)?
            .is_some()),
        _ => Ok(false),
    }
}

/// Days since the POSIX epoch of each instant of a zoned array (NaT is NaN):
/// an order-preserving key for comparing instants across zones.
pub(crate) fn instant_day_tensor(value: &Value) -> BuiltinResult<Tensor> {
    let Value::Object(obj) = value else {
        return Err(datetime_error("datetime: expected a zoned datetime value"));
    };
    let zoned = runmat_value::zoned_datetime::ZonedArray::from_object(obj)
        .map_err(datetime_error)?
        .ok_or_else(|| datetime_error("datetime: expected a zoned datetime value"))?;
    let mut days = Vec::with_capacity(zoned.len());
    for index in 0..zoned.len() {
        days.push(match zoned.at(index).map_err(datetime_error)? {
            Some(instant) => {
                let (seconds, nanos) = instant.parts();
                (seconds as f64 + f64::from(nanos) * 1e-9) / SECONDS_PER_DAY
            }
            None => f64::NAN,
        });
    }
    Tensor::new(days, zoned.shape().to_vec())
        .map_err(|err| datetime_error(format!("datetime: {err}")))
}

pub(crate) fn datetime_object_from_serial_tensor(
    runtime: Option<&crate::context::RuntimeContext>,
    serials: Tensor,
    format: impl Into<String>,
) -> BuiltinResult<Value> {
    datetime_object_from_owned_parts(runtime, serials, Value::string(format.into()))
}

/// Construct a scalar using the datetime class already installed in the
/// session baseline, without selecting a new allocation owner.
pub(crate) fn datetime_object_from_captured_scalar(
    runtime: &crate::context::RuntimeContext,
    captured: &crate::context::host_allocation::CapturedHostAllocation,
    serial: f64,
    format: &str,
) -> BuiltinResult<crate::execution::RootedValue> {
    let format = crate::call::argument_text::copy_parts_captured(&[format], runtime, captured)?;
    let fields = [
        (SERIAL_FIELD, Value::Num(serial)),
        (FORMAT_FIELD, Value::String(format.into())),
    ];
    crate::execution::object::construct_object_with_metadata_in_captured_context(
        runtime,
        captured,
        DATETIME_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        None,
        Some(
            crate::execution::object::ObjectNativeInitialization::BootstrappedValueClass(
                runmat_value::BootstrappedValueClass::Datetime,
            ),
        ),
    )
}

/// An observed epoch is a UTC civil scalar. Lack of a selected clock
/// produces NaT, not an epoch-zero date or a finish-time approximation.
pub(crate) fn datetime_from_observed_epoch_millis(
    runtime: &crate::context::RuntimeContext,
    epoch_millis: Option<u64>,
) -> BuiltinResult<crate::execution::RootedValue> {
    ensure_datetime_class_registered();
    let serial = epoch_millis.map_or(f64::NAN, |epoch| {
        epoch as f64 / (1_000.0 * SECONDS_PER_DAY) + UNIX_DATENUM
    });
    let format = crate::call::argument_text::copy_str(DEFAULT_DATETIME_FORMAT, Some(runtime))?;
    let fields = [
        (SERIAL_FIELD, Value::Num(serial)),
        (FORMAT_FIELD, Value::String(format.into())),
    ];
    crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        DATETIME_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )
}

/// Publish already-owned serial and format values without copying either payload.
pub(super) fn datetime_object_from_owned_parts(
    runtime: Option<&crate::context::RuntimeContext>,
    serials: Tensor,
    format: Value,
) -> BuiltinResult<Value> {
    ensure_datetime_class_registered();
    let fields = [
        (SERIAL_FIELD, Value::Tensor(serials)),
        (FORMAT_FIELD, format),
    ];
    let object = crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        DATETIME_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
    )?;
    Ok(object.into_value_and_lease().0)
}

pub(super) fn datetime_object_from_serials(
    runtime: Option<&crate::context::RuntimeContext>,
    serials: Vec<f64>,
    shape: Vec<usize>,
    format: impl Into<String>,
) -> BuiltinResult<Value> {
    datetime_object_from_serials_with_format_value(
        runtime,
        serials,
        shape,
        Value::string(format.into()),
    )
}

pub(super) fn datetime_object_from_serials_with_format_value(
    runtime: Option<&crate::context::RuntimeContext>,
    serials: Vec<f64>,
    shape: Vec<usize>,
    format: Value,
) -> BuiltinResult<Value> {
    let tensor =
        Tensor::new(serials, shape).map_err(|err| datetime_error(format!("datetime: {err}")))?;
    datetime_object_from_owned_parts(runtime, tensor, format)
}

pub(super) fn format_token_to_strftime(format: &str) -> String {
    let mut result = String::new();
    crate::builtins::common::validation::write_datetime_format_to_strftime(&mut result, format)
        .expect("writing to a String");
    result
}

pub(crate) fn datenum_from_naive(datetime: NaiveDateTime) -> f64 {
    let base = NaiveDate::from_ymd_opt(1970, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let duration = datetime - base;
    let seconds = duration.num_seconds();
    let nanos = (duration - Duration::seconds(seconds))
        .num_nanoseconds()
        .unwrap_or(0);
    let total_seconds = seconds as f64 + nanos as f64 / 1_000_000_000.0;
    total_seconds / SECONDS_PER_DAY + UNIX_DATENUM
}

pub(crate) fn naive_from_datenum(serial: f64) -> BuiltinResult<NaiveDateTime> {
    if !serial.is_finite() {
        return Err(datetime_error(
            "datetime: serial date numbers must be finite",
        ));
    }
    let total_seconds = (serial - UNIX_DATENUM) * SECONDS_PER_DAY;
    if !total_seconds.is_finite()
        || total_seconds < i64::MIN as f64
        || total_seconds > i64::MAX as f64
    {
        return Err(datetime_error(
            "datetime: serial date number is outside the supported range",
        ));
    }
    let mut seconds = total_seconds.floor() as i64;
    let mut nanos = ((total_seconds - seconds as f64) * 1_000_000_000.0).round() as i64;
    if nanos == 1_000_000_000 {
        seconds = seconds.checked_add(1).ok_or_else(|| {
            datetime_error("datetime: serial date number is outside the supported range")
        })?;
        nanos = 0;
    }
    let base = NaiveDate::from_ymd_opt(1970, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let duration = Duration::try_seconds(seconds)
        .and_then(|duration| duration.checked_add(&Duration::nanoseconds(nanos)))
        .ok_or_else(|| {
            datetime_error("datetime: serial date number is outside the supported range")
        })?;
    base.checked_add_signed(duration).ok_or_else(|| {
        datetime_error("datetime: serial date number is outside the supported range")
    })
}
/// Retain logical argument generations through exact final-slot gathering.
pub(super) async fn gather_retained_args(
    args: crate::call::BuiltinArguments,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<crate::call::BuiltinArguments> {
    args.try_map_preserving_roots_async(args.len(), runtime, async |index| {
        let gather = gather_if_needed_async(&args[index]);
        match runtime {
            Some(runtime) => runtime.scope(gather).await,
            None => gather.await,
        }
        .map_err(|err| datetime_error(format!("datetime: {}", err.message())))
    })
    .await
}
pub(super) async fn gather_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> BuiltinResult<Value> {
    let gather = gather_if_needed_async(value);
    match runtime {
        Some(runtime) => runtime.scope(gather).await,
        None => gather.await,
    }
}

pub(super) fn nonmissing_text<'a>(
    text: &'a runmat_value::StringElement,
    context: &str,
) -> BuiltinResult<&'a str> {
    text.as_str()
        .ok_or_else(|| datetime_error(format!("datetime: {context} must not be missing")))
}
