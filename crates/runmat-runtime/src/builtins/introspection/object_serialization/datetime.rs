//! Native MAT value payloads for civil and absolute-instant datetime.

use crate::{
    builtins::io::mat::format::{MatArray, MatClass, MatData},
    context::{
        host_allocation::{
            host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
            HostAllocationPlan,
        },
        RuntimeContext,
    },
    execution::{CpuCooperationBudget, RootedValue},
    BuiltinResult,
};
use runmat_types::standard::{
    DATETIME, DATETIME_INSTANT_NANOS_PROPERTY as NANOS,
    DATETIME_INSTANT_SECONDS_PROPERTY as SECONDS, DATETIME_SERIAL_PROPERTY as SERIAL,
    DATETIME_TIME_ZONE_PROPERTY as ZONE,
};
use runmat_value::{
    zoned_datetime::{DatetimeZone, ZonedArray},
    NumericDType, ObjectInstance, StructValue, Utf16CodeUnit, Utf8Text, Utf8TextCharBuilder, Value,
};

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

/// A built-in date payload contains only primitive numeric planes and character
/// rows. Establish this before the general MAT reader visits its children.
pub(super) fn validate_wire(array: &MatArray) -> BuiltinResult<()> {
    let MatData::Struct {
        field_names,
        field_values,
    } = &array.data
    else {
        return Err(error("datetime requires its saved property structure"));
    };
    if array.class != MatClass::Struct
        || array.dims != [1, 1]
        || field_names.len() != field_values.len()
        || !(1..=4).contains(&field_names.len())
    {
        return Err(error("invalid datetime MAT property structure"));
    }
    let get = |name: &str| {
        field_names
            .iter()
            .zip(field_values)
            .find_map(|(key, value)| (key == name).then_some(value))
    };
    let numeric = |field, class, dtype| {
        get(field).is_some_and(|value| {
            value.class == class
                && matches!(&value.data, MatData::Numeric { real, imag: None }
            if real.numeric_dtype() == dtype)
        })
    };
    let character = |value: &MatArray| {
        value.class == MatClass::Char
            && matches!(
                &value.data,
                MatData::Char { .. } | MatData::StringRow { .. }
            )
    };
    if get(SECONDS).is_some() || get(NANOS).is_some() {
        if field_names.len() != 4
            || !numeric(SECONDS, MatClass::Int64, NumericDType::I64)
            || !numeric(NANOS, MatClass::UInt32, NumericDType::U32)
            || !get(ZONE).is_some_and(validate_wire_zone)
            || !get(FORMAT).is_some_and(character)
        {
            return Err(error("invalid zoned datetime MAT fields"));
        }
    } else {
        let format = get(FORMAT);
        let zone = get(ZONE);
        if !(numeric(SERIAL, MatClass::Double, NumericDType::F64)
            || numeric(SERIAL, MatClass::Single, NumericDType::F32))
            || format.is_some_and(|value| !character(value))
            || zone.is_some_and(|value| !character(value))
            || field_names.len() != 1 + usize::from(format.is_some()) + usize::from(zone.is_some())
        {
            return Err(error("invalid civil datetime MAT fields"));
        }
    }
    Ok(())
}

fn validate_wire_zone(array: &MatArray) -> bool {
    let (MatData::Char { data } | MatData::StringRow { data }) = &array.data else {
        return false;
    };
    if array.class != MatClass::Char
        || array.dims.first() != Some(&1)
        || array.dims.get(1) != Some(&data.len())
        || array.dims.iter().skip(2).any(|&dim| dim != 1)
        || data.len() > DatetimeZone::MAX_LABEL_LEN
    {
        return false;
    }
    // Only the database identifiers and numeric offsets accepted by the live
    // value schema are valid on the wire. Check before nested decoding.
    let mut ascii = [0u8; DatetimeZone::MAX_LABEL_LEN];
    for (&unit, byte) in data.iter().zip(&mut ascii) {
        if unit > 0x7F {
            return false;
        }
        *byte = unit as u8;
    }
    std::str::from_utf8(&ascii[..data.len()])
        .ok()
        .and_then(DatetimeZone::parse)
        .is_some()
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

pub(super) async fn prepare(
    object: &ObjectInstance,
    runtime: Option<&RuntimeContext>,
    authority: Option<&CapturedHostAllocation>,
) -> BuiltinResult<RootedValue> {
    if object.dynamic_property_count() != 0
        || object.has_native_payload()
        || object.selected_class().is_some()
    {
        return Err(error("datetime MAT values cannot carry extra object state"));
    }
    let mut work = SchemaWork::new(runtime, authority)?;
    if let Some(source) = ZonedArray::from_object(object).map_err(error)? {
        let fields = ZonedMatFields::read(object.property_count(), |field| object.property(field))?;
        work.validate_text(fields.format).await?;
        work.validate_instants(source).await?;
    } else {
        validate_civil(object.property_count(), |field| object.property(field))?;
        if let Some(format) = object.property(FORMAT) {
            work.validate_text(format).await?;
        }
    }
    work.check()?;
    match runtime.zip(authority) {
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

pub(super) async fn restore(
    fields: &StructValue,
    read_authority: &MatDatetimeReadAuthority,
) -> BuiltinResult<RootedValue> {
    let (runtime, authority) = read_authority.selected()?;
    let mut work = SchemaWork::new(runtime, authority)?;
    if !fields
        .fields
        .iter()
        .any(|(name, _)| runmat_value::zoned_datetime::instant_field(name))
    {
        // A stripped payload without a serial field is not a civil datetime.
        validate_civil(fields.fields.len(), |field| fields.fields.get(field))?;
        if let Some(format) = fields.fields.get(FORMAT) {
            work.validate_text(format).await?;
        }
        return publish(runtime, authority, fields.fields.iter());
    }
    let fields = ZonedMatFields::read(fields.fields.len(), |field| fields.fields.get(field))?;
    // Keep the direct decoded-value path bounded as well as the raw reader.
    let zone_len = if let Value::CharArray(array) = fields.zone {
        array.data().len()
    } else {
        utf8_text(fields.zone)
            .expect("validated text")
            .as_str()
            .len()
    };
    if zone_len > DatetimeZone::MAX_LABEL_LEN {
        return Err(error("zoned datetime requires a valid TimeZone"));
    }
    let zone = work.copy_text(fields.zone).await?;
    let source =
        ZonedArray::from_fields(fields.seconds, fields.nanos, zone.as_str()).map_err(error)?;
    work.validate_instants(source).await?;
    let format = Value::String(work.copy_text(fields.format).await?.into());
    let zone = Value::String(zone.into());
    publish(
        runtime,
        authority,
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

/// Capture at the MAT input boundary. Defer any admission error until a
/// resolved registered builtin actually needs the native datetime schema.
pub(crate) struct MatDatetimeReadAuthority {
    runtime: Option<RuntimeContext>,
    captured: Result<Option<CapturedHostAllocation>, HostAllocationError>,
}

impl MatDatetimeReadAuthority {
    pub(crate) fn capture(runtime: Option<&RuntimeContext>) -> Self {
        let runtime = runtime.cloned().or_else(crate::context::legacy::active);
        let captured = runtime
            .as_ref()
            .map(CapturedHostAllocation::capture)
            .transpose();
        Self { runtime, captured }
    }

    pub(crate) fn check(&self) -> BuiltinResult<()> {
        self.selected().map(|_| ())
    }

    pub(crate) fn decode_primitives<T>(
        &self,
        decode: impl FnOnce() -> BuiltinResult<T>,
    ) -> BuiltinResult<T> {
        let (runtime, _) = self.selected()?;
        let _active = runtime.map(RuntimeContext::enter);
        let result = decode();
        self.check()?;
        result
    }

    fn selected(
        &self,
    ) -> BuiltinResult<(Option<&RuntimeContext>, Option<&CapturedHostAllocation>)> {
        let runtime = self.runtime.as_ref();
        let captured = self
            .captured
            .as_ref()
            .map_err(|source| allocation_error(runtime, *source))?
            .as_ref();
        if let Some((runtime, captured)) = runtime.zip(captured) {
            captured
                .check(runtime)
                .map_err(|source| allocation_error(Some(runtime), source))?;
        } else if crate::context::legacy::active().is_some() {
            return Err(allocation_error(None, HostAllocationError::StaleAuthority));
        }
        Ok((runtime, captured))
    }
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

struct SchemaWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    authority: Option<&'a CapturedHostAllocation>,
    budget: Option<CpuCooperationBudget>,
}

fn utf8_text(value: &Value) -> Option<&Utf8Text> {
    match value {
        Value::String(text) => text.text_ref(),
        Value::StringArray(array) => array.data().first().and_then(|text| text.text_ref()),
        _ => None,
    }
}

impl<'a> SchemaWork<'a> {
    fn new(
        runtime: Option<&'a RuntimeContext>,
        authority: Option<&'a CapturedHostAllocation>,
    ) -> BuiltinResult<Self> {
        if runtime.is_some() != authority.is_some() {
            return Err(allocation_error(
                runtime,
                HostAllocationError::StaleAuthority,
            ));
        }
        let budget = runtime.zip(authority).map(|(runtime, authority)| {
            CpuCooperationBudget::new(runtime.execution().clone(), authority.cancellation_token())
        });
        let work = Self {
            runtime,
            authority,
            budget,
        };
        work.check()?;
        Ok(work)
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, authority)) = self.runtime.zip(self.authority) {
            authority
                .check(runtime)
                .map_err(|source| allocation_error(Some(runtime), source))?;
        }
        Ok(())
    }

    fn limit(&self) -> usize {
        self.budget
            .as_ref()
            .and_then(CpuCooperationBudget::remaining_until_turn)
            .map_or(256, |remaining| remaining.get().min(256) as usize)
    }

    async fn completed(&mut self, count: usize) -> BuiltinResult<()> {
        self.check()?;
        if let Some(budget) = &mut self.budget {
            budget
                .checkpoint(count as u64)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(self.runtime))?;
        }
        self.check()
    }

    async fn each_character(
        &mut self,
        units: &[Utf16CodeUnit],
        mut visit: impl FnMut(char) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        self.check()?;
        let mut decoded = char::decode_utf16(units.iter().map(|unit| unit.raw()));
        loop {
            let mut count = 0;
            for character in decoded.by_ref().take(self.limit()) {
                visit(character.map_err(|_| error("invalid datetime MAT text encoding"))?)?;
                count += 1;
            }
            if count == 0 {
                return self.check();
            }
            self.completed(count).await?;
        }
    }

    async fn validate_text(&mut self, value: &Value) -> BuiltinResult<()> {
        match value {
            Value::CharArray(array) => self.each_character(array.data(), |_| Ok(())).await,
            _ => self.check(),
        }
    }

    async fn copy_text(&mut self, value: &Value) -> BuiltinResult<Utf8Text> {
        self.check()?;
        let Value::CharArray(array) = value else {
            let text = utf8_text(value).expect("validated text");
            return match self.runtime.zip(self.authority) {
                Some((runtime, authority)) => {
                    crate::call::argument_text::retain_captured(text, runtime, authority)
                }
                None => Ok(text.clone()),
            };
        };
        let runtime = self.runtime;
        let failure = |cause| allocation_error(runtime, cause);
        let mut bytes = 0usize;
        self.each_character(array.data(), |character| {
            bytes = bytes
                .checked_add(character.len_utf8())
                .ok_or_else(|| failure(HostAllocationError::Overflow))?;
            Ok(())
        })
        .await?;
        if let Some((runtime, authority)) = runtime.zip(self.authority) {
            let physical = Utf8Text::requested_bytes_for_capacity(bytes)
                .map_err(|cause| failure(cause.into()))?;
            let retained = HostAllocationPlan::retained_exact_output_bytes(
                u64::try_from(physical).map_err(|_| failure(HostAllocationError::Overflow))?,
                usize::from(bytes != 0),
            )
            .map_err(failure)?;
            let plan = HostAllocationPlan::new(0, retained).map_err(failure)?;
            if let Some(receipt) = authority.admit(runtime, plan).map_err(failure)? {
                let permit = receipt.output_permit(runtime).map_err(failure)?;
                let mut output = Utf8TextCharBuilder::try_new(bytes, &permit)
                    .map_err(|cause| failure(cause.into()))?;
                self.each_character(array.data(), |character| {
                    output
                        .try_push(character)
                        .map_err(|cause| failure(cause.into()))
                })
                .await?;
                receipt.checkpoint(runtime).map_err(failure)?;
                return output.try_finish().map_err(|cause| failure(cause.into()));
            }
        }
        let mut output = String::new();
        output
            .try_reserve_exact(bytes)
            .map_err(|cause| error(format!("could not allocate datetime MAT text: {cause}")))?;
        self.each_character(array.data(), |character| {
            output.push(character);
            Ok(())
        })
        .await?;
        Ok(Utf8Text::new(output))
    }

    async fn validate_instants(&mut self, source: ZonedArray<'_>) -> BuiltinResult<()> {
        self.check()?;
        let mut start = 0usize;
        while start < source.len() {
            let end = start.saturating_add(self.limit()).min(source.len());
            for index in start..end {
                if let Some(value) = source.at(index).map_err(error)? {
                    if crate::context::RuntimeCalendarInstant::from_zoned_posix_instant(
                        value,
                        source.time_zone(),
                    )
                    .is_none()
                    {
                        return Err(error(
                            "zoned datetime MAT instant is outside the supported calendar range",
                        ));
                    }
                }
            }
            self.completed(end - start).await?;
            start = end;
        }
        Ok(())
    }
}

pub(super) fn error(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:MAT:InvalidZonedDatetime")
        .build()
}
