//! One schema for a fixed-offset datetime's native MAT value payload.

use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};
use runmat_types::standard::{
    DATETIME, DATETIME_INSTANT_NANOS_PROPERTY as NANOS,
    DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS, DATETIME_TIME_ZONE_PROPERTY as ZONE,
};
use runmat_value::{zoned_datetime::ZonedArray, ObjectInstance, StructValue, Value};

const FORMAT: &str = "Format";

struct ZonedMatFields<'a> {
    seconds: &'a Value,
    nanos: &'a Value,
    format: &'a Value,
    zone: &'a Value,
}

impl<'a> ZonedMatFields<'a> {
    fn read(count: usize, get: impl Fn(&str) -> Option<&'a Value>) -> BuiltinResult<Self> {
        if count != 4 {
            return Err(error("expected four zoned datetime value fields"));
        }
        let read =
            |name| get(name).ok_or_else(|| error(format!("missing zoned datetime field {name}")));
        let format = read(FORMAT)?;
        let zone = read(ZONE)?;
        for (name, text) in [(FORMAT, format), (ZONE, zone)] {
            if !is_scalar_text(text) {
                return Err(error(format!("invalid zoned datetime text field {name}")));
            }
        }
        Ok(Self {
            seconds: read(SECONDS)?,
            nanos: read(NANOS)?,
            format,
            zone,
        })
    }
}

fn is_scalar_text(value: &Value) -> bool {
    match value {
        Value::String(text) => text.as_str().is_some(),
        Value::StringArray(array) => {
            array.validate_layout().is_ok()
                && matches!(array.data(), [text] if text.as_str().is_some())
        }
        Value::CharArray(array) => {
            array.rows == 1
                && crate::builtins::common::shape::effective_rank(array.shape()) == 2
                && array.validate_layout().is_ok()
                && char::decode_utf16(array.data().iter().map(|unit| unit.raw()))
                    .all(|ch| ch.is_ok())
        }
        _ => false,
    }
}

pub(super) fn validate_envelope(value_class: bool) -> BuiltinResult<()> {
    if !value_class {
        return Err(error("datetime requires a MAT value-class envelope"));
    }
    Ok(())
}

pub(super) fn validate_object(
    object: &ObjectInstance,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    if let Some(source) = ZonedArray::from_object(object).map_err(error)? {
        if object.dynamic_property_count() != 0 {
            return Err(error(
                "zoned datetime MAT values cannot carry dynamic properties",
            ));
        }
        ZonedMatFields::read(object.property_count(), |field| object.property(field))?;
        validate_instants(source, runtime)?;
    }
    Ok(())
}

pub(super) fn restore(
    fields: &StructValue,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let fields = ZonedMatFields::read(fields.fields.len(), |field| fields.fields.get(field))?;
    let zone = crate::call::argument_text::convert(fields.zone, runtime)?;
    let source =
        ZonedArray::from_fields(fields.seconds, fields.nanos, zone.as_str()).map_err(error)?;
    validate_instants(source, runtime)?;
    let format = Value::String(crate::call::argument_text::convert(fields.format, runtime)?.into());
    let zone = Value::String(zone.into());
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime,
        DATETIME.display_name(),
        [
            (SECONDS, fields.seconds),
            (NANOS, fields.nanos),
            (FORMAT, &format),
            (ZONE, &zone),
        ]
        .into_iter(),
    )
}

fn validate_instants(
    source: ZonedArray<'_>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<()> {
    let cancellation = runtime.map(RuntimeContext::cancellation);
    for index in 0..source.len() {
        if index.is_multiple_of(1024)
            && cancellation
                .as_ref()
                .is_some_and(runmat_execution::CancellationToken::is_cancelled)
        {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(runtime));
        }
        if let Some(value) = source.at(index).map_err(error)? {
            if crate::context::RuntimeCalendarInstant::from_posix_instant(value).is_none() {
                return Err(error(
                    "zoned datetime MAT instant is outside the supported calendar range",
                ));
            }
        }
    }
    Ok(())
}

fn error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:MAT:InvalidZonedDatetime")
        .build()
}
