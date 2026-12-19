mod interval;
use super::capabilities::{
    BUILTIN_NAME, CALENDAR_DAYS_FIELD, CALENDAR_DURATION_CLASS, CALENDAR_MONTHS_FIELD,
    DATETIME_CLASS, DEFAULT_DATETIME_FORMAT, SECONDS_PER_DAY,
};
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostText, HostTextAllocation, HostTextError,
};
pub(crate) use interval::{Arithmetic, Interval};

pub fn is_datetime_object(value: &Value) -> bool {
    matches!(value, Value::Object(obj) if obj.is_class(DATETIME_CLASS))
}

pub fn is_calendar_duration_object(value: &Value) -> bool {
    matches!(value, Value::Object(obj) if obj.is_class(CALENDAR_DURATION_CLASS))
}

pub(super) fn calendar_duration_tensor_for_object(
    obj: &ObjectInstance,
    field: &str,
) -> BuiltinResult<Tensor> {
    match obj.properties().get(field) {
        Some(Value::Tensor(tensor)) => Ok(tensor.clone()),
        Some(Value::Num(value)) => Tensor::new(vec![*value], vec![1, 1])
            .map_err(|err| datetime_error(format!("calendarDuration: {err}"))),
        Some(other) => Err(datetime_error(format!(
            "calendarDuration: invalid internal {field} storage {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
        None => Err(datetime_error(format!(
            "calendarDuration: missing internal {field} storage"
        ))),
    }
}

pub(crate) fn calendar_duration_tensors_from_value(
    value: &Value,
) -> BuiltinResult<(Tensor, Tensor)> {
    match value {
        Value::Object(obj) if obj.is_class(CALENDAR_DURATION_CLASS) => Ok((
            calendar_duration_tensor_for_object(obj, CALENDAR_MONTHS_FIELD)?,
            calendar_duration_tensor_for_object(obj, CALENDAR_DAYS_FIELD)?,
        )),
        _ => Err(datetime_error(
            "calendarDuration: expected a calendarDuration value",
        )),
    }
}

pub(crate) fn calendar_duration_object_from_tensors(
    runtime: Option<&crate::context::RuntimeContext>,
    months: Tensor,
    days: Tensor,
) -> BuiltinResult<Value> {
    Interval {
        months,
        days,
        seconds: None,
        method: Arithmetic::Default,
    }
    .publish(runtime)
}

pub(super) fn calendar_duration_object_from_components(
    runtime: Option<&crate::context::RuntimeContext>,
    months: Vec<f64>,
    days: Vec<f64>,
    shape: Vec<usize>,
) -> BuiltinResult<Value> {
    let month_tensor = Tensor::new(months, shape.clone())
        .map_err(|err| datetime_error(format!("calendarDuration: {err}")))?;
    let day_tensor = Tensor::new(days, shape)
        .map_err(|err| datetime_error(format!("calendarDuration: {err}")))?;
    calendar_duration_object_from_tensors(runtime, month_tensor, day_tensor)
}

pub(super) fn calendar_duration_unit_value(
    value: Value,
    unit_name: &str,
    months_per_unit: f64,
    days_per_unit: f64,
) -> BuiltinResult<Value> {
    if is_calendar_duration_object(&value) {
        let (months, days) = calendar_duration_tensors_from_value(&value)?;
        if months.is_empty() || days.is_empty() {
            if !months.is_empty() || !days.is_empty() || months.shape() != days.shape() {
                return Err(datetime_error(format!(
                    "{unit_name}: calendarDuration components must have matching sizes"
                )));
            }
            return tensor_or_scalar(Vec::new(), months.shape().to_vec());
        }
        let (month_data, day_data, shape) =
            tensor::binary_numeric_tensors(&months, &days, unit_name, BUILTIN_NAME)?;
        let data = month_data
            .iter()
            .zip(day_data.iter())
            .map(|(months, days)| {
                if months_per_unit != 0.0 {
                    (months / months_per_unit).trunc()
                } else {
                    (days / days_per_unit).trunc()
                }
            })
            .collect::<Vec<_>>();
        return tensor_or_scalar(data, shape);
    }

    let numeric = if matches!(value, Value::Bool(_) | Value::LogicalArray(_)) {
        let tensor = tensor::value_into_tensor_for(unit_name, value)
            .map_err(|message| datetime_error(format!("{unit_name}: {message}")))?;
        normalize_component_tensor(tensor, unit_name)?
    } else {
        component_tensor(value, unit_name)?
    };
    let values = tensor::tensor_values_f64_cow(&numeric);
    let shape = numeric.shape().to_vec();
    let mut months = Vec::with_capacity(values.len());
    let mut days = Vec::with_capacity(values.len());
    for value in values.iter().copied() {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err(datetime_error(format!(
                "{unit_name}: values must be finite integers"
            )));
        }
        let month_value = value * months_per_unit;
        let day_value = value * days_per_unit;
        if !month_value.is_finite() || !day_value.is_finite() {
            return Err(datetime_error(format!(
                "{unit_name}: resulting calendar duration is outside supported range"
            )));
        }
        months.push(month_value);
        days.push(day_value);
    }
    calendar_duration_object_from_components(None, months, days, shape)
}

pub(super) fn add_months_clamped(
    value: NaiveDateTime,
    month_delta: i64,
) -> BuiltinResult<NaiveDateTime> {
    let current_month = i64::from(value.year())
        .checked_mul(12)
        .and_then(|base| base.checked_add(i64::from(value.month() - 1)))
        .ok_or_else(|| datetime_error("calendarDuration: result date is out of range"))?;
    let zero_based = current_month
        .checked_add(month_delta)
        .ok_or_else(|| datetime_error("calendarDuration: result date is out of range"))?;
    let year_i64 = zero_based.div_euclid(12);
    let year = i32::try_from(year_i64)
        .map_err(|_| datetime_error("calendarDuration: result date is out of range"))?;
    let month = zero_based.rem_euclid(12) as u32 + 1;
    let day = value.day().min(days_in_month(year, month)?);
    NaiveDate::from_ymd_opt(year, month, day)
        .and_then(|date| {
            date.and_hms_nano_opt(
                value.hour(),
                value.minute(),
                value.second(),
                value.nanosecond(),
            )
        })
        .ok_or_else(|| datetime_error("calendarDuration: result date is out of range"))
}

pub(super) fn add_fractional_days(value: NaiveDateTime, days: f64) -> BuiltinResult<NaiveDateTime> {
    if !days.is_finite() {
        return Err(datetime_error(
            "calendarDuration: day components must be finite",
        ));
    }
    let whole = Duration::try_days(days.trunc() as i64)
        .ok_or_else(|| datetime_error("calendarDuration: day count outside supported range"))?;
    let nanos = (days.fract() * SECONDS_PER_DAY * 1e9).round() as i64;
    value
        .checked_add_signed(whole)
        .and_then(|d| d.checked_add_signed(Duration::nanoseconds(nanos)))
        .ok_or_else(|| datetime_error("calendarDuration: date outside supported range"))
}

pub(super) fn apply_calendar_duration_to_serials(
    serials: &Tensor,
    months: &Tensor,
    days: &Tensor,
    method: Arithmetic,
    sign: f64,
    context: &str,
) -> BuiltinResult<(Vec<f64>, Vec<usize>)> {
    let (serial_data, month_data, day_data, shape) =
        broadcast_three_numeric_tensors(serials, months, days, context)?;
    let mut out = Vec::with_capacity(serial_data.len());
    for ((serial, months), days) in serial_data
        .iter()
        .zip(month_data.iter())
        .zip(day_data.iter())
    {
        if serial.is_nan() || months.is_nan() || days.is_nan() {
            out.push(f64::NAN);
            continue;
        }
        if !months.is_finite() {
            return Err(datetime_error(format!(
                "{context}: month components must be finite"
            )));
        }
        let signed_months = months * sign;
        let rounded_months = signed_months.round();
        if (rounded_months - signed_months).abs() > 1e-9 {
            return Err(datetime_error(format!(
                "{context}: calendar month components must be integers for datetime arithmetic"
            )));
        }
        if rounded_months < i64::MIN as f64 || rounded_months > i64::MAX as f64 {
            return Err(datetime_error(format!(
                "{context}: calendar month component is outside supported range"
            )));
        }
        let shifted = method.shift(naive_from_datenum(*serial)?, rounded_months as i64)?;
        out.push(datenum_from_naive(add_fractional_days(
            shifted,
            days * sign,
        )?));
    }
    Ok((out, shape))
}

pub(crate) fn serials_from_datetime_value(value: &Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => serial_tensor_for_object(obj),
        _ => Err(datetime_error("datetime: expected a datetime value")),
    }
}

/// Wall-clock serials of a datetime value, zoned or not
/// (see `local_serial_tensor_for_object`).
pub(crate) fn local_serials_from_datetime_value(value: &Value) -> BuiltinResult<Tensor> {
    match value {
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => local_serial_tensor_for_object(obj),
        _ => Err(datetime_error("datetime: expected a datetime value")),
    }
}

pub(crate) fn datetime_format_from_value(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::Object(obj) if obj.is_class(DATETIME_CLASS) => format_for_object(obj),
        _ => Ok(DEFAULT_DATETIME_FORMAT.to_string()),
    }
}

pub(crate) fn datetime_row_times_from_calendar_step(
    start: &Value,
    step: &Value,
    count: usize,
) -> BuiltinResult<Value> {
    let start_serials = serials_from_datetime_value(start)?;
    if start_serials.len() != 1 {
        return Err(datetime_error(
            "array2timetable: StartTime must be a scalar",
        ));
    }
    let interval = Interval::read(step)?;
    let days = interval.serial_days()?;
    let months = interval.months;
    if months.len() != 1 || days.len() != 1 {
        return Err(datetime_error("array2timetable: TimeStep must be a scalar"));
    }
    let month_step = tensor::tensor_value_f64(&months, 0);
    let day_step = tensor::tensor_value_f64(&days, 0);
    if !month_step.is_finite() || !day_step.is_finite() {
        return Err(datetime_error("array2timetable: TimeStep must be finite"));
    }
    let one_month_step = Tensor::new(vec![month_step], vec![1, 1])
        .map_err(|error| datetime_error(format!("array2timetable: {error}")))?;
    let one_day_step = Tensor::new(vec![day_step], vec![1, 1])
        .map_err(|error| datetime_error(format!("array2timetable: {error}")))?;
    let (next_serial, _) = apply_calendar_duration_to_serials(
        &start_serials,
        &one_month_step,
        &one_day_step,
        interval.method,
        1.0,
        "array2timetable",
    )?;
    if next_serial[0] <= tensor::tensor_value_f64(&start_serials, 0) {
        return Err(datetime_error("array2timetable: TimeStep must be positive"));
    }
    let mut serials = Vec::with_capacity(count);
    for index in 0..count {
        let factor = index as f64;
        let month_offset = Tensor::new(vec![month_step * factor], vec![1, 1])
            .map_err(|error| datetime_error(format!("array2timetable: {error}")))?;
        let day_offset = Tensor::new(vec![day_step * factor], vec![1, 1])
            .map_err(|error| datetime_error(format!("array2timetable: {error}")))?;
        let (value, _) = apply_calendar_duration_to_serials(
            &start_serials,
            &month_offset,
            &day_offset,
            interval.method,
            1.0,
            "array2timetable",
        )?;
        serials.push(value[0]);
    }
    if count > 1 && serials.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(datetime_error(
            "array2timetable: TimeStep must produce increasing row times",
        ));
    }
    datetime_object_from_serial_tensor(
        None,
        Tensor::new(serials, vec![count, 1])
            .map_err(|error| datetime_error(format!("array2timetable: {error}")))?,
        datetime_format_from_value(start)?,
    )
}

pub fn datetime_string_array(value: &Value) -> BuiltinResult<Option<StringArray>> {
    let runtime = crate::context::legacy::active();
    datetime_string_array_in(value, runtime.as_ref())
}

pub(crate) fn datetime_string_array_in(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<StringArray>> {
    let Some(view) = DatetimeTextView::new(value, runtime)? else {
        return Ok(None);
    };
    let mut strings = Vec::with_capacity(view.len());
    for index in 0..view.len() {
        let missing = match &view.values {
            DatetimeDisplayValues::Civil(Value::Num(serial)) => serial.is_nan(),
            DatetimeDisplayValues::Civil(Value::Tensor(values)) => values
                .numeric_value_at(index)
                .ok_or_else(|| datetime_error("datetime: invalid serial storage"))?
                .materialize_f64()
                .is_nan(),
            DatetimeDisplayValues::Civil(_) => unreachable!("validated civil serial storage"),
            DatetimeDisplayValues::Zoned { values, .. } => {
                values.at(index).map_err(datetime_error)?.is_none()
            }
        };
        strings.push(if missing {
            runmat_value::StringElement::Missing
        } else {
            view.text(index)?
                .ok_or_else(|| {
                    datetime_error("datetime: display index is outside the stored values")
                })?
                .into()
        });
    }
    let array =
        StringArray::from_elements_unbounded(strings, view.shape()).map_err(datetime_error)?;
    view.check()?;
    Ok(Some(array))
}

/// Read text for selected elements without projecting an entire datetime column.
pub(crate) struct DatetimeTextView<'a> {
    values: DatetimeDisplayValues<'a>,
    format: DatetimeDisplayFormat<'a>,
    captured: Option<(
        &'a crate::context::RuntimeContext,
        &'a CapturedHostAllocation,
    )>,
}

enum DatetimeDisplayFormat<'a> {
    Ordinary(String),
    Borrowed(&'a str),
    Transcoded(runmat_value::Utf8Text),
    Prepared(HostText),
}

impl DatetimeDisplayFormat<'_> {
    fn as_str(&self) -> &str {
        match self {
            Self::Ordinary(format) => format,
            Self::Borrowed(format) => format,
            Self::Transcoded(format) => format.as_str(),
            Self::Prepared(format) => format.as_str(),
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum DatetimeDisplayValues<'a> {
    Civil(&'a Value),
    Zoned {
        values: runmat_value::zoned_datetime::ZonedArray<'a>,
        calendar: crate::context::ZonedCivilCalendar,
        workspace: Option<(&'a crate::context::RuntimeContext, CapturedHostAllocation)>,
    },
}

impl<'a> DatetimeTextView<'a> {
    pub(crate) fn new(
        value: &'a Value,
        runtime: Option<&'a crate::context::RuntimeContext>,
    ) -> BuiltinResult<Option<Self>> {
        Self::prepare(value, runtime, None)
    }

    pub(crate) fn new_captured(
        value: &'a Value,
        runtime: &'a crate::context::RuntimeContext,
        authority: &'a CapturedHostAllocation,
    ) -> BuiltinResult<Option<Self>> {
        authority
            .check(runtime)
            .map_err(|cause| preview_format_authority_error(runtime, cause))?;
        Self::prepare(value, Some(runtime), Some((runtime, authority)))
    }

    fn prepare(
        value: &'a Value,
        runtime: Option<&'a crate::context::RuntimeContext>,
        captured: Option<(
            &'a crate::context::RuntimeContext,
            &'a CapturedHostAllocation,
        )>,
    ) -> BuiltinResult<Option<Self>> {
        use DatetimeDisplayValues::*;
        let Value::Object(object) = value else {
            return Ok(None);
        };
        if !object.is_class(DATETIME_CLASS) {
            return Ok(None);
        }
        let format = if let Some((runtime, authority)) = captured {
            captured_display_picture(object, runtime, authority)?
        } else {
            DatetimeDisplayFormat::Ordinary(format_for_object(object)?)
        };
        let (values, format) = if let Some(values) =
            runmat_value::zoned_datetime::ZonedArray::from_object(object).map_err(datetime_error)?
        {
            let zone = values.time_zone();
            // Whole-array conversion still builds ordinary StringArray
            // backing. A selected preview uses its admitted output sink.
            let workspace = runtime
                .filter(|_| captured.is_none() && zone.iana().is_some())
                .map(|runtime| {
                    named_zone_format_workspace(runtime).map(|workspace| (runtime, workspace))
                })
                .transpose()?;
            let calendar = crate::context::ZonedCivilCalendar::capture(zone, runtime)?;
            validate_zoned_display_format(format.as_str())?;
            (
                Zoned {
                    values,
                    calendar,
                    workspace,
                },
                format,
            )
        } else {
            let format = if let Some((runtime, authority)) = captured {
                DatetimeDisplayFormat::Prepared(prepare_civil_format(
                    format.as_str(),
                    runtime,
                    authority,
                )?)
            } else {
                DatetimeDisplayFormat::Ordinary(format_token_to_strftime(format.as_str()))
            };
            let serial = match runmat_value::zoned_datetime::civil_serial(object)
                .map_err(datetime_error)?
            {
                Some(value @ (Value::Tensor(_) | Value::Num(_))) => value,
                Some(other) => {
                    return Err(datetime_error(format!(
                        "datetime: invalid internal serial storage {__vt_other}",
                        __vt_other = crate::value_text!(other)
                    )))
                }
                None => return Err(datetime_error("datetime: missing internal serial storage")),
            };
            (Civil(serial), format)
        };
        let view = Self {
            values,
            format,
            captured,
        };
        view.check()?;
        Ok(Some(view))
    }

    fn len(&self) -> usize {
        match self.values {
            DatetimeDisplayValues::Civil(Value::Tensor(values)) => values.len(),
            DatetimeDisplayValues::Zoned { values, .. } => values.len(),
            DatetimeDisplayValues::Civil(_) => 1,
        }
    }

    fn shape(&self) -> Vec<usize> {
        self.display_shape().to_vec()
    }

    fn display_shape(&self) -> &[usize] {
        match &self.values {
            DatetimeDisplayValues::Civil(Value::Tensor(values)) => match values.shape() {
                [] if values.is_empty() => &[0, 1],
                [] => &[1, 1],
                shape => shape,
            },
            DatetimeDisplayValues::Zoned { values, .. } => values.shape(),
            DatetimeDisplayValues::Civil(_) => &[1, 1],
        }
    }

    fn display_grid(&self) -> crate::builtins::common::format::text_grid::TextGrid {
        crate::builtins::common::format::text_grid::TextGrid::column_major(
            self.display_shape(),
            self.len(),
        )
    }

    pub(crate) fn display_scratch_columns(&self) -> usize {
        self.display_grid().scratch_columns()
    }

    pub(crate) fn write_display(
        &self,
        out: &mut dyn std::fmt::Write,
        widths: &mut [usize],
    ) -> BuiltinResult<()> {
        self.display_grid().write(
            out,
            widths,
            |out, index| {
                if self.write_prepared_text(out, index)? {
                    Ok(())
                } else {
                    Err(datetime_error(
                        "datetime: display index is outside the stored values",
                    ))
                }
            },
            || datetime_error("datetime: unable to write date array display"),
        )
    }

    pub(crate) fn text(&self, index: usize) -> BuiltinResult<Option<String>> {
        let mut text = String::new();
        Ok(self.write_text(&mut text, index)?.then_some(text))
    }

    pub(crate) fn write_text(
        &self,
        out: &mut dyn std::fmt::Write,
        index: usize,
    ) -> BuiltinResult<bool> {
        self.check()?;
        let written = self.write_prepared_text(out, index)?;
        self.check()?;
        Ok(written)
    }

    /// Rendering itself must remain pure between the measured and final
    /// console passes. Its caller checks the captured authority around both.
    pub(crate) fn write_prepared_text(
        &self,
        out: &mut dyn std::fmt::Write,
        index: usize,
    ) -> BuiltinResult<bool> {
        use DatetimeDisplayValues::*;
        if index >= self.len() {
            return Ok(false);
        }
        let format = self.format.as_str();
        match &self.values {
            Civil(Value::Num(serial)) => write_serial_display(out, *serial, format)?,
            Civil(Value::Tensor(values)) => {
                let serial = values
                    .numeric_value_at(index)
                    .ok_or_else(|| datetime_error("datetime: invalid numeric serial storage"))?;
                write_serial_display(out, serial.materialize_f64(), format)?
            }
            Civil(_) => unreachable!("validated civil serial storage"),
            Zoned {
                values, calendar, ..
            } => {
                if let Some(instant) = values.at(index).map_err(datetime_error)? {
                    let date = calendar.at(instant).ok_or_else(|| {
                        datetime_error(
                            "datetime: zoned date is outside the supported display range",
                        )
                    })?;
                    write_zoned_display(out, date, format)?;
                } else {
                    out.write_str("NaT")
                        .map_err(|_| datetime_error("datetime: unable to write display text"))?;
                }
            }
        };
        Ok(true)
    }

    pub(crate) fn is_captured(&self) -> bool {
        self.captured.is_some()
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, authority)) = self.captured {
            authority
                .check(runtime)
                .map_err(|cause| preview_format_authority_error(runtime, cause))?;
        }
        if let DatetimeDisplayValues::Zoned {
            workspace: Some((runtime, workspace)),
            ..
        } = &self.values
        {
            workspace
                .check(runtime)
                .map_err(|cause| named_zone_format_authority_error(runtime, cause))?;
        }
        Ok(())
    }
}

fn captured_display_picture<'a>(
    object: &'a ObjectInstance,
    runtime: &crate::context::RuntimeContext,
    authority: &CapturedHostAllocation,
) -> BuiltinResult<DatetimeDisplayFormat<'a>> {
    use super::capabilities::FORMAT_FIELD;
    Ok(match object.property(FORMAT_FIELD) {
        Some(Value::String(text)) => {
            DatetimeDisplayFormat::Borrowed(nonmissing_text(text, "Format")?)
        }
        Some(Value::StringArray(array)) if array.data().len() == 1 => {
            DatetimeDisplayFormat::Borrowed(nonmissing_text(&array.data()[0], "Format")?)
        }
        Some(Value::CharArray(array)) if array.rows == 1 => DatetimeDisplayFormat::Transcoded(
            crate::call::argument_text::copy_chars_captured(array.data(), runtime, authority)?,
        ),
        _ => DatetimeDisplayFormat::Borrowed(DEFAULT_DATETIME_FORMAT),
    })
}

fn prepare_civil_format(
    format: &str,
    runtime: &crate::context::RuntimeContext,
    authority: &CapturedHostAllocation,
) -> BuiltinResult<HostText> {
    use crate::builtins::common::validation::write_datetime_format_to_strftime;
    struct Count(usize);
    impl std::fmt::Write for Count {
        fn write_str(&mut self, text: &str) -> std::fmt::Result {
            self.0 = self.0.checked_add(text.len()).ok_or(std::fmt::Error)?;
            Ok(())
        }
    }
    let allocation = |cause| preview_format_authority_error(runtime, cause);
    let text_error = |cause: HostTextError| match cause {
        HostTextError::Allocation(cause) => allocation(HostAllocationError::Numeric(cause)),
        cause => datetime_error(format!("datetime: could not prepare Format: {cause}")),
    };
    let mut count = Count(0);
    write_datetime_format_to_strftime(&mut count, format)
        .map_err(|_| allocation(HostAllocationError::Overflow))?;
    let physical = HostTextAllocation::requested_bytes(count.0).map_err(text_error)?;
    let bytes = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(physical).map_err(|_| allocation(HostAllocationError::Overflow))?,
        HostTextAllocation::claim_count(count.0),
    )
    .map_err(allocation)?;
    let receipt = authority
        .admit(
            runtime,
            HostAllocationPlan::new(0, bytes).map_err(allocation)?,
        )
        .map_err(allocation)?
        .ok_or_else(|| allocation(HostAllocationError::MissingManagedOwner))?;
    let permit = receipt.output_permit(runtime).map_err(allocation)?;
    let mut writer = HostTextAllocation::try_new(count.0, &permit).map_err(text_error)?;
    if write_datetime_format_to_strftime(&mut writer, format).is_err() {
        writer.fail_formatting();
    }
    let result = writer.finish().map_err(text_error)?;
    receipt.checkpoint(runtime).map_err(allocation)?;
    authority.check(runtime).map_err(allocation)?;
    Ok(result)
}

fn preview_format_authority_error(
    runtime: &crate::context::RuntimeContext,
    cause: HostAllocationError,
) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:datetime:PreviewFormatAllocation",
        "datetime: preview Format lost the selected workspace",
        cause,
    )
}

fn named_zone_format_workspace(
    runtime: &crate::context::RuntimeContext,
) -> BuiltinResult<CapturedHostAllocation> {
    let authority = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| named_zone_format_authority_error(runtime, cause))?;
    if authority.is_managed() {
        return Err(crate::build_runtime_error(
            "datetime: named time-zone formatting requires unbounded host allocation",
        )
        .with_identifier("RunMat:datetime:ZoneDisplayAllocation")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build());
    }
    Ok(authority)
}

fn named_zone_format_authority_error(
    runtime: &crate::context::RuntimeContext,
    cause: HostAllocationError,
) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:datetime:ZoneDisplayAllocation",
        "datetime: named time-zone formatting lost its execution authority",
        cause,
    )
}

pub(crate) fn utc_instant_label(instant: runmat_value::zoned_datetime::PosixInstant) -> String {
    let (seconds, nanos) = instant.parts();
    chrono::DateTime::from_timestamp(seconds, nanos).map_or_else(
        || format!("{seconds}s + {nanos}ns since Unix epoch"),
        |date| date.format("%Y-%m-%dT%H:%M:%S%.fZ").to_string(),
    )
}

pub fn datetime_display_text(value: &Value) -> BuiltinResult<Option<String>> {
    let runtime = crate::context::legacy::active();
    let Some(view) = DatetimeTextView::new(value, runtime.as_ref())? else {
        return Ok(None);
    };
    let mut widths = vec![0; view.display_scratch_columns()];
    let mut text = String::new();
    view.write_display(&mut text, &mut widths)?;
    view.check()?;
    Ok(Some(text))
}

/// The text of one calendarDuration element in the default 'ymdt' format
/// (www.mathworks.com/help/matlab/ref/calendarduration.html): nonzero years,
/// months, days, hours, minutes and seconds as `1y 2mo 3d 4h 5m 6s`; a zero
/// value is `0d`; a missing value is NaN.
pub(crate) fn calendar_duration_text(months: f64, days: f64, seconds: f64) -> String {
    if months.is_nan() || days.is_nan() {
        return "NaN".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    let years = (months / 12.0).trunc();
    let rest_months = months - years * 12.0;
    if years != 0.0 {
        parts.push(format!("{years}y"));
    }
    if rest_months != 0.0 {
        parts.push(format!("{rest_months}mo"));
    }
    let whole_days = days.trunc();
    if whole_days != 0.0 {
        parts.push(format!("{whole_days}d"));
    }
    // Time of day to the microsecond, so 1/24 day is exactly 1h.
    let micros = (((days - whole_days) * SECONDS_PER_DAY + seconds) * 1e6).round() as i64;
    if micros != 0 {
        let sign = if micros < 0 { "-" } else { "" };
        let micros = micros.unsigned_abs();
        let hours = micros / 3_600_000_000;
        let minutes = micros / 60_000_000 % 60;
        let seconds = (micros % 60_000_000) as f64 / 1e6;
        if hours != 0 {
            parts.push(format!("{sign}{hours}h"));
        }
        if minutes != 0 {
            parts.push(format!("{sign}{minutes}m"));
        }
        if seconds != 0.0 {
            parts.push(format!("{sign}{seconds}s"));
        }
    }
    if parts.is_empty() {
        "0d".to_string()
    } else {
        parts.join(" ")
    }
}

/// `string(L)` for a calendarDuration array: one element per value, same shape.
pub fn calendar_duration_string_array(value: &Value) -> BuiltinResult<Option<StringArray>> {
    if !is_calendar_duration_object(value) {
        return Ok(None);
    }
    let interval = Interval::read(value)?;
    let (months, days) = (&interval.months, &interval.days);
    let months_values = tensor::tensor_values_f64(&months);
    let day_values = tensor::tensor_values_f64(&days);
    let texts = months_values
        .iter()
        .zip(day_values.iter())
        .enumerate()
        .map(|(i, (months, days))| calendar_duration_text(*months, *days, interval.elapsed(i)))
        .collect();
    StringArray::new(texts, months.shape().to_vec())
        .map(Some)
        .map_err(|err| datetime_error(format!("calendarDuration: {err}")))
}
