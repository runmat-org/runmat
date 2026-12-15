use super::*;
use crate::builtins::common::format::text_grid::TextGrid;
use std::fmt::{self, Write};

fn write_seconds_field(out: &mut dyn Write, seconds: f64) -> fmt::Result {
    let whole = seconds.floor();
    let fractional = seconds - whole;
    if fractional.abs() <= 1e-9 {
        write!(out, "{:02}", whole as i64)
    } else {
        write_decimal_seconds(out, format_args!("{seconds:06.3}"))
    }
}

fn write_decimal_seconds(out: &mut dyn Write, arguments: fmt::Arguments<'_>) -> fmt::Result {
    // Fixed-point f64 text has at most 309 integer digits, plus sign,
    // decimal point and up to twelve fractional digits.
    const CAPACITY: usize = f64::MAX_10_EXP as usize + 15;
    struct SecondsText {
        bytes: [u8; CAPACITY],
        len: usize,
    }
    impl Write for SecondsText {
        fn write_str(&mut self, text: &str) -> fmt::Result {
            let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
            self.bytes
                .get_mut(self.len..end)
                .ok_or(fmt::Error)?
                .copy_from_slice(text.as_bytes());
            self.len = end;
            Ok(())
        }
    }
    let mut buffer = SecondsText {
        bytes: [0; CAPACITY],
        len: 0,
    };
    buffer.write_fmt(arguments)?;
    let text = std::str::from_utf8(&buffer.bytes[..buffer.len]).map_err(|_| fmt::Error)?;
    if text.contains('.') {
        out.write_str(text.trim_end_matches('0').trim_end_matches('.'))
    } else {
        out.write_str(text)
    }
}

#[derive(Clone, Copy)]
enum ClockFormat {
    HoursMinutesSeconds,
    HoursMinutes,
    MinutesSeconds,
    Seconds,
    Unit(f64, &'static str, &'static str),
}

impl ClockFormat {
    const KEYS: [(&'static str, Self); 10] = [
        ("hh:mm:ss", Self::HoursMinutesSeconds),
        ("hh:mm", Self::HoursMinutes),
        ("mm:ss", Self::MinutesSeconds),
        (
            "s",
            Self::Unit(FixedDurationUnit::Second.days(), "sec", "sec"),
        ),
        (
            "ms",
            Self::Unit(1.0 / (SECONDS_PER_DAY * 1000.), "ms", "ms"),
        ),
        (
            "m",
            Self::Unit(FixedDurationUnit::Minute.days(), "min", "min"),
        ),
        ("h", Self::Unit(FixedDurationUnit::Hour.days(), "hr", "hr")),
        (
            "d",
            Self::Unit(FixedDurationUnit::Day.days(), "day", "days"),
        ),
        ("y", Self::Unit(FixedDurationUnit::Year.days(), "yr", "yrs")),
        ("ss", Self::Seconds),
    ];

    fn from_object(object: &ObjectInstance) -> BuiltinResult<Self> {
        let format = match object.property(FORMAT_FIELD) {
            Some(Value::String(text)) => {
                duration_nonmissing_text(text, "Format", DurationErrorKind::InvalidFormat)?
            }
            Some(Value::StringArray(array)) if array.data().len() == 1 => duration_nonmissing_text(
                &array.data()[0],
                "Format",
                DurationErrorKind::InvalidFormat,
            )?,
            Some(Value::CharArray(array)) if array.rows == 1 => {
                return Self::KEYS
                    .iter()
                    .find_map(|(key, format)| {
                        array
                            .data()
                            .iter()
                            .map(|unit| unit.raw())
                            .eq(key.bytes().map(u16::from))
                            .then_some(*format)
                    })
                    .ok_or_else(|| {
                        duration_error(
                            DurationErrorKind::InvalidFormat,
                            "duration: unsupported character Format value",
                        )
                    });
            }
            _ => DEFAULT_DURATION_FORMAT,
        };
        Self::KEYS
            .iter()
            .find(|(key, _)| format == *key)
            .map(|(_, format)| *format)
            .ok_or_else(|| {
                duration_error(
                    DurationErrorKind::InvalidFormat,
                    format!("duration: unsupported Format value '{format}'"),
                )
            })
    }
}

fn write_duration_value(out: &mut dyn Write, days: f64, format: ClockFormat) -> fmt::Result {
    if days.is_nan() {
        return out.write_str("NaN");
    }
    if days == f64::INFINITY {
        return out.write_str("Inf");
    }
    if days == f64::NEG_INFINITY {
        return out.write_str("-Inf");
    }

    let total_seconds = days * SECONDS_PER_DAY;
    let sign = if total_seconds < 0.0 { "-" } else { "" };
    let total_seconds = total_seconds.abs();
    let total_seconds = if total_seconds < 1e12 {
        (total_seconds * 1000.).round() / 1000.
    } else {
        total_seconds
    };
    let total_hours = (total_seconds / 3600.0).floor();
    let total_minutes = (total_seconds / 60.0).floor();
    let hours = total_hours as i64;
    let minutes_component = ((total_seconds / 60.0).floor() as i64) % 60;
    let seconds_component =
        total_seconds - (hours as f64 * 3600.0) - (minutes_component as f64 * 60.0);

    match format {
        ClockFormat::HoursMinutesSeconds => {
            write!(out, "{sign}{hours:02}:{minutes_component:02}:")?;
            write_seconds_field(out, seconds_component)
        }
        ClockFormat::HoursMinutes => write!(out, "{sign}{hours:02}:{minutes_component:02}"),
        ClockFormat::MinutesSeconds => {
            write!(out, "{sign}{:02}:", total_minutes as i64)?;
            write_seconds_field(out, total_seconds - total_minutes * 60.0)
        }
        ClockFormat::Unit(scale, singular, plural) => {
            let value = days / scale;
            write_decimal_seconds(out, format_args!("{value:.12}"))?;
            write!(
                out,
                " {}",
                if value.abs() == 1. { singular } else { plural }
            )
        }
        ClockFormat::Seconds => {
            out.write_str(sign)?;
            write_decimal_seconds(out, format_args!("{total_seconds:.3}"))
        }
    }
}

pub(crate) struct DurationTextView<'a> {
    days: &'a Value,
    format: ClockFormat,
}

impl<'a> DurationTextView<'a> {
    pub(crate) fn new(value: &'a Value) -> BuiltinResult<Option<Self>> {
        let Value::Object(object) = value else {
            return Ok(None);
        };
        if !object.is_class(DURATION_CLASS) {
            return Ok(None);
        }
        let days = match object.property(DAYS_FIELD) {
            Some(days @ (Value::Num(_) | Value::Tensor(_))) => days,
            _ => {
                return Err(duration_error(
                    DurationErrorKind::InvalidObject,
                    "duration: display requires host day storage",
                ))
            }
        };
        Ok(Some(Self {
            days,
            format: ClockFormat::from_object(object)?,
        }))
    }

    fn shape(&self) -> &[usize] {
        match self.days {
            Value::Tensor(values) => values.shape(),
            _ => &[1, 1],
        }
    }

    fn len(&self) -> usize {
        match self.days {
            Value::Tensor(values) => values.len(),
            _ => 1,
        }
    }

    fn write_at(&self, out: &mut dyn Write, index: usize) -> BuiltinResult<()> {
        let days = match self.days {
            Value::Num(days) if index == 0 => Some(*days),
            Value::Tensor(days) => days
                .numeric_value_at(index)
                .map(|scalar| scalar.materialize_f64()),
            _ => None,
        }
        .ok_or_else(|| {
            duration_error(
                DurationErrorKind::InvalidObject,
                "duration: display index is outside the stored values",
            )
        })?;
        write_duration_value(out, days, self.format).map_err(|_| display_error())
    }

    fn grid(&self) -> TextGrid {
        TextGrid::column_major(self.shape(), self.len())
    }

    pub(crate) fn display_scratch_columns(&self) -> usize {
        self.grid().scratch_columns()
    }

    pub(crate) fn write_display(
        &self,
        out: &mut dyn Write,
        widths: &mut [usize],
    ) -> BuiltinResult<()> {
        self.grid().write(
            out,
            widths,
            |out, index| self.write_at(out, index),
            display_error,
        )
    }
}

fn display_error() -> crate::RuntimeError {
    duration_error(
        DurationErrorKind::Internal,
        "duration: unable to write display text",
    )
}

pub fn duration_string_array(value: &Value) -> BuiltinResult<Option<StringArray>> {
    let Some(view) = DurationTextView::new(value)? else {
        return Ok(None);
    };
    let mut strings = Vec::with_capacity(view.len());
    for index in 0..view.len() {
        let mut text = String::new();
        view.write_at(&mut text, index)?;
        strings.push(text);
    }
    let array = StringArray::new(strings, view.shape().to_vec())
        .map_err(|err| duration_error(DurationErrorKind::Internal, format!("duration: {err}")))?;
    Ok(Some(array))
}

pub fn duration_display_text(value: &Value) -> BuiltinResult<Option<String>> {
    let Some(view) = DurationTextView::new(value)? else {
        return Ok(None);
    };
    let mut widths = vec![0; view.display_scratch_columns()];
    let mut text = String::new();
    view.write_display(&mut text, &mut widths)?;
    Ok(Some(text))
}

pub fn duration_summary(value: &Value) -> BuiltinResult<Option<String>> {
    let Value::Object(obj) = value else {
        return Ok(None);
    };
    if !obj.is_class(DURATION_CLASS) {
        return Ok(None);
    }
    let days = duration_tensor_from_duration_value(value)?;
    let len = days.len();
    if len == 1 {
        return duration_display_text(value);
    }
    let shape = days.shape();
    Ok(Some(format!(
        "[{} duration]",
        shape
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>()
            .join("x")
    )))
}

pub fn duration_char_array(value: &Value) -> BuiltinResult<Option<CharArray>> {
    let Some(array) = duration_string_array(value)? else {
        return Ok(None);
    };
    let width = array.data().iter().try_fold(0usize, |width, text| {
        duration_nonmissing_text(
            text,
            "character conversion",
            DurationErrorKind::InvalidArgument,
        )
        .map(|text| width.max(text.encode_utf16().count()))
    })?;
    let rows = array.data().len();
    let mut data = vec![runmat_value::Utf16CodeUnit::from_raw(b' ' as u16); rows * width];
    for (row, text) in array.data().iter().enumerate() {
        for (col, unit) in duration_nonmissing_text(
            text,
            "character conversion",
            DurationErrorKind::InvalidArgument,
        )?
        .encode_utf16()
        .enumerate()
        {
            data[row * width + col] = runmat_value::Utf16CodeUnit::from_raw(unit);
        }
    }
    let out = CharArray::from_code_units(data, rows, width)
        .map_err(|err| duration_error(DurationErrorKind::Internal, format!("duration: {err}")))?;
    Ok(Some(out))
}
