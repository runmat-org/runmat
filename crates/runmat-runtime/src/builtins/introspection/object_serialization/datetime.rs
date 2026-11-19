//! Native MAT value payloads for civil and fixed-offset datetime.

use crate::{
    context::{
        host_allocation::{
            host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        },
        RuntimeContext,
    },
    execution::RootedValue,
    BuiltinResult,
};
use runmat_types::standard::{
    DATETIME, DATETIME_INSTANT_NANOS_PROPERTY as NANOS,
    DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS, DATETIME_SERIAL_PROPERTY as SERIAL,
    DATETIME_TIME_ZONE_PROPERTY as ZONE,
};
use runmat_value::{zoned_datetime::ZonedArray, NumericDType, ObjectInstance, StructValue, Value};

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

fn validate_civil<'a>(count: usize, get: impl Fn(&str) -> Option<&'a Value>) -> BuiltinResult<()> {
    match get(SERIAL) {
        Some(Value::Num(_)) => {}
        Some(Value::Tensor(serial))
            if matches!(
                serial.numeric_dtype(),
                NumericDType::F32 | NumericDType::F64
            ) => {}
        _ => {
            return Err(error(
                "civil datetime requires a real floating-point serial field",
            ))
        }
    }
    let format = get(FORMAT);
    let zone = get(ZONE);
    if format.is_some_and(|text| !is_scalar_text(text))
        || zone.is_some_and(|value| !runmat_value::zoned_datetime::empty_zone(value))
        || count != 1 + usize::from(format.is_some()) + usize::from(zone.is_some())
    {
        return Err(error("invalid civil datetime MAT fields"));
    }
    Ok(())
}

pub(super) fn prepare(
    object: &ObjectInstance,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    if object.dynamic_property_count() != 0
        || object.has_native_payload()
        || object.selected_class().is_some()
    {
        return Err(error("datetime MAT values cannot carry extra object state"));
    }
    let authority = capture(runtime)?;
    if let Some(source) = ZonedArray::from_object(object).map_err(error)? {
        ZonedMatFields::read(object.property_count(), |field| object.property(field))?;
        validate_instants(source, runtime, authority.as_ref())?;
    } else {
        validate_civil(object.property_count(), |field| object.property(field))?;
    }
    match runtime.zip(authority.as_ref()) {
        Some((runtime, authority)) => {
            crate::execution::structure::construct_struct_from_fields_in_captured_context(
                runtime,
                authority,
                object.properties().iter(),
            )
        }
        None => crate::execution::structure::construct_struct_from_fields_in_optional_context(
            None,
            object.properties().iter(),
        ),
    }
}

pub(super) fn restore(
    fields: &StructValue,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let authority = capture(runtime)?;
    if !fields
        .fields
        .iter()
        .any(|(name, _)| runmat_value::zoned_datetime::instant_field(name))
    {
        // A stripped payload without a serial field is not a civil datetime.
        validate_civil(fields.fields.len(), |field| fields.fields.get(field))?;
        return publish(runtime, authority.as_ref(), fields.fields.iter());
    }
    let fields = ZonedMatFields::read(fields.fields.len(), |field| fields.fields.get(field))?;
    let convert = |value| match runtime.zip(authority.as_ref()) {
        Some((runtime, authority)) => {
            crate::call::argument_text::convert_validated_text_captured(value, runtime, authority)
        }
        None => crate::call::argument_text::convert(value, None),
    };
    let zone = convert(fields.zone)?;
    let source =
        ZonedArray::from_fields(fields.seconds, fields.nanos, zone.as_str()).map_err(error)?;
    validate_instants(source, runtime, authority.as_ref())?;
    let format = Value::String(convert(fields.format)?.into());
    let zone = Value::String(zone.into());
    publish(
        runtime,
        authority.as_ref(),
        [
            (SECONDS, fields.seconds),
            (NANOS, fields.nanos),
            (FORMAT, &format),
            (ZONE, &zone),
        ]
        .into_iter(),
    )
}

fn publish<'a>(
    runtime: Option<&RuntimeContext>,
    authority: Option<&CapturedHostAllocation>,
    fields: impl Iterator<Item = (&'a str, &'a Value)> + Clone,
) -> BuiltinResult<RootedValue> {
    match runtime.zip(authority) {
        Some((runtime, authority)) => {
            crate::execution::object::construct_object_with_metadata_in_captured_context(
                runtime,
                authority,
                DATETIME.display_name(),
                fields,
                None,
                None,
            )
        }
        None => crate::execution::object::construct_object_from_borrowed_fields(
            None,
            DATETIME.display_name(),
            fields,
        ),
    }
}

fn capture(runtime: Option<&RuntimeContext>) -> BuiltinResult<Option<CapturedHostAllocation>> {
    runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|source| allocation_error(runtime, source))
}

fn allocation_error(
    runtime: Option<&RuntimeContext>,
    source: HostAllocationError,
) -> crate::RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:MAT:DatetimeAllocationFailed",
        "MAT datetime allocation failed",
        source,
    )
}

fn validate_instants(
    source: ZonedArray<'_>,
    runtime: Option<&RuntimeContext>,
    authority: Option<&CapturedHostAllocation>,
) -> BuiltinResult<()> {
    let check = || {
        if let Some((runtime, authority)) = runtime.zip(authority) {
            authority
                .check(runtime)
                .map_err(|source| allocation_error(Some(runtime), source))?;
        }
        Ok(())
    };
    check()?;
    for index in 0..source.len() {
        if index.is_multiple_of(1024) {
            check()?;
        }
        if let Some(value) = source.at(index).map_err(error)? {
            if crate::context::RuntimeCalendarInstant::from_posix_instant(value).is_none() {
                return Err(error(
                    "zoned datetime MAT instant is outside the supported calendar range",
                ));
            }
        }
    }
    check()
}

pub(super) fn error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:MAT:InvalidZonedDatetime")
        .build()
}
