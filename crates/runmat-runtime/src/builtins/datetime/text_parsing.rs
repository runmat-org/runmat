use super::capabilities::{DEFAULT_DATETIME_FORMAT, DEFAULT_DATE_FORMAT, SECONDS_PER_DAY};
use super::*;
use runmat_value::CellArray;
use std::borrow::Cow;

mod datestr_format;
pub(super) use self::datestr_format::parse_datestr_format;

pub(super) fn decode_datetime_row(units: &[runmat_value::Utf16CodeUnit]) -> BuiltinResult<String> {
    runmat_value::decode_utf16_code_units(units).map_err(datetime_utf16_error)
}

pub(super) fn utf16_chunk_end(units: &[runmat_value::Utf16CodeUnit], start: usize) -> usize {
    let mut end = start.saturating_add(1024).min(units.len());
    if end < units.len() && (0xD800..=0xDBFF).contains(&units[end - 1].raw()) {
        end += 1;
    }
    end
}

pub(super) fn encode_utf16_chunk(
    units: &[runmat_value::Utf16CodeUnit],
    source_offset: usize,
    target: &mut [u8],
) -> Result<usize, runmat_value::Utf16DecodeError> {
    let mut encoded_len = 0usize;
    let mut unit_index = source_offset;
    for decoded in char::decode_utf16(units.iter().map(|unit| unit.raw())) {
        let character = decoded.map_err(|error| runmat_value::Utf16DecodeError {
            index: unit_index,
            unpaired_surrogate: error.unpaired_surrogate(),
        })?;
        let mut bytes = [0u8; 4];
        let encoded = character.encode_utf8(&mut bytes).as_bytes();
        target[encoded_len..encoded_len + encoded.len()].copy_from_slice(encoded);
        encoded_len += encoded.len();
        unit_index += character.len_utf16();
    }
    Ok(encoded_len)
}

pub(super) async fn validate_cell_text_input(
    value: &Value,
    budget: Option<&mut crate::execution::CpuCooperationBudget>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    let Value::Cell(cells) = value else {
        return Ok(());
    };
    validate_cell_text_elements(cells, budget, runtime).await
}

async fn validate_cell_text_elements(
    cells: &CellArray,
    budget: Option<&mut crate::execution::CpuCooperationBudget>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    let mut budget = budget;
    for (index, element) in cells.data().iter().enumerate() {
        if let Some(budget) = budget.as_deref_mut() {
            budget
                .checkpoint(1)
                .await
                .map_err(|source| datetime_execution_error(runtime, source))?;
        }
        if !matches!(element, Value::CharArray(_))
            || !crate::builtins::common::validation::value_is_text_scalar(element)
        {
            return Err(datetime_argument_error(format!(
                "datetime: cell element {} must be a character vector",
                index + 1
            )));
        }
    }
    Ok(())
}

// Gregorian calendar and weekday patterns repeat every 400 years. For
// display only, preserve the original day fraction and move distant dates
// into a cycle chrono can represent. Never coerce the stored datetime.
fn display_clock(serial: f64) -> BuiltinResult<(NaiveDateTime, i64)> {
    const CYCLE_DAYS: i64 = 146097;
    const START_2000: i64 = 730486;
    if serial.abs() < 90_000_000.0 {
        return Ok((clock_from_serial(serial)?, 0));
    }
    if !serial.is_finite() || serial.abs() >= (1_u64 << 53) as f64 {
        return Err(datetime_error(
            "datetime: serial date number is outside the supported range",
        ));
    }
    let cycles = (serial.floor() as i64 - START_2000).div_euclid(CYCLE_DAYS);
    let reduced = serial - (cycles * CYCLE_DAYS) as f64;
    Ok((clock_from_serial(reduced)?, cycles * 400))
}

fn write_civil_clock(
    out: &mut dyn std::fmt::Write,
    clock: NaiveDateTime,
    offset: i64,
    format: &str,
) -> std::fmt::Result {
    use chrono::format::{Item, Numeric, Pad, StrftimeItems};
    let year = i64::from(clock.year()) + offset;
    if (1..=9999).contains(&year) && !format.contains("%_Y") {
        return clock.format(format).write_to(out);
    }
    let era_year = if year <= 0 { 1 - year } else { year };
    for item in StrftimeItems::new(format) {
        match item {
            Item::Numeric(Numeric::Year, Pad::None) => write!(out, "{year}")?,
            Item::Numeric(Numeric::Year, Pad::Space) if year < 0 => write!(out, "-{:04}", -year)?,
            Item::Numeric(Numeric::Year, Pad::Space) => write!(out, "{year:04}")?,
            Item::Numeric(Numeric::Year, _) => write!(out, "{era_year:04}")?,
            Item::Numeric(Numeric::YearMod100, _) => write!(out, "{:02}", era_year % 100)?,
            other => clock
                .format_with_items(std::iter::once(other))
                .write_to(out)?,
        }
    }
    Ok(())
}

pub(super) fn write_serial_display(
    out: &mut dyn std::fmt::Write,
    serial: f64,
    chrono_format: &str,
) -> BuiltinResult<()> {
    let written = if serial.is_nan() {
        out.write_str("NaT")
    } else if serial.is_infinite() {
        out.write_str(if serial.is_sign_positive() {
            "Inf"
        } else {
            "-Inf"
        })
    } else {
        // A present-day serial resolves about 10 microseconds, so the clock
        // snaps to the whole second it lies within 50 microseconds of;
        // otherwise 14:05:09 stored as 14:05:08.99999 would show second 8.
        let (mut clock, offset) = display_clock(serial)?;
        if chrono_format.contains("%3f") {
            // Snap only within one representable day-number step of a
            // millisecond. Preserve genuine sub-millisecond fractions.
            let nanos = i64::from(clock.nanosecond());
            let delta = ((nanos + 500_000) / 1_000_000) * 1_000_000 - nanos;
            let step = (serial.next_up() - serial) * SECONDS_PER_DAY * 1e9;
            if (delta.abs() as f64) <= step.ceil() {
                clock = clock
                    .checked_add_signed(chrono::Duration::nanoseconds(delta))
                    .ok_or_else(|| {
                        datetime_error("datetime: display time outside supported range")
                    })?;
            }
        }
        write_civil_clock(out, clock, offset, chrono_format)
    };
    written.map_err(|_| datetime_error("datetime: unable to write display text"))
}

enum ZonedDisplayPart<'a> {
    Literal(&'a str),
    Date(&'static str),
    Offset { colon: bool, use_z: bool },
}

/// Interpret the supported zoned tokens without a temporary strftime string.
fn zoned_display_parts(
    format: &str,
    mut emit: impl FnMut(ZonedDisplayPart<'_>) -> std::fmt::Result,
) -> BuiltinResult<()> {
    use ZonedDisplayPart::*;
    let mut output = |part| {
        emit(part).map_err(|_| datetime_error("datetime: unable to write zoned display text"))
    };
    let mut remaining = format;
    while let Some(ch) = remaining.chars().next() {
        if matches!(ch, 'd' | 'y' | 'u') {
            let count = remaining
                .bytes()
                .take_while(|&byte| byte == ch as u8)
                .count();
            output(Date(match (ch, count) {
                ('d', 1) => "%-d",
                ('d', 2) => "%d",
                ('y', 1) => "%-Y",
                ('y' | 'u', 4) => "%Y",
                _ => {
                    return Err(datetime_error(
                        "datetime: unsupported zoned display format token",
                    ))
                }
            }))?;
            remaining = &remaining[count..];
            continue;
        }
        if let Some(after) = remaining.strip_prefix('\'') {
            if let Some(rest) = after.strip_prefix('\'') {
                output(Literal("'"))?;
                remaining = rest;
            } else {
                let (literal, rest) = after
                    .split_once('\'')
                    .ok_or_else(|| datetime_error("datetime: unterminated quoted literal"))?;
                output(Literal(literal))?;
                remaining = rest;
            }
        } else if let Some(rest) = remaining.strip_prefix("XXX") {
            output(Offset {
                colon: true,
                use_z: true,
            })?;
            remaining = rest;
        } else if remaining.starts_with("ZZZZZ") {
            output(Offset {
                colon: true,
                use_z: false,
            })?;
            remaining = &remaining[5..];
        } else if ch == 'Z' {
            output(Offset {
                colon: false,
                use_z: false,
            })?;
            remaining = &remaining[1..];
        } else if let Some((source, target)) = [
            ("eeee", "%A"),
            ("MMM", "%b"),
            ("MM", "%m"),
            ("HH", "%H"),
            ("mm", "%M"),
            ("ss", "%S"),
        ]
        .into_iter()
        .find(|(source, _)| remaining.starts_with(source))
        {
            output(Date(target))?;
            remaining = &remaining[source.len()..];
        } else if ch == 'S' {
            let count = remaining.bytes().take_while(|byte| *byte == b'S').count();
            let target = match count {
                3 => "%3f",
                6 => "%6f",
                9 => "%9f",
                _ => {
                    return Err(datetime_error(
                        "datetime: zoned fractional display supports 3, 6, or 9 S digits",
                    ))
                }
            };
            output(Date(target))?;
            remaining = &remaining[count..];
        } else if ch.is_alphabetic() || ch == '%' {
            return Err(datetime_error(
                "datetime: unsupported zoned display format token",
            ));
        } else {
            output(Literal(&remaining[..ch.len_utf8()]))?;
            remaining = &remaining[ch.len_utf8()..];
        }
    }
    Ok(())
}

pub(super) fn validate_zoned_display_format(format: &str) -> BuiltinResult<()> {
    zoned_display_parts(format, |_| Ok(()))
}

pub(super) fn write_zoned_display(
    out: &mut dyn std::fmt::Write,
    date: chrono::DateTime<chrono::FixedOffset>,
    format: &str,
) -> BuiltinResult<()> {
    let local = date.naive_local();
    let offset_seconds = date.offset().local_minus_utc();
    zoned_display_parts(format, |part| match part {
        ZonedDisplayPart::Literal(text) => out.write_str(text),
        ZonedDisplayPart::Date(pattern) => local.format(pattern).write_to(out),
        ZonedDisplayPart::Offset { use_z: true, .. } if offset_seconds == 0 => out.write_str("Z"),
        ZonedDisplayPart::Offset { colon, .. } => {
            // Match the previous %z / %:z rounding, including a negative
            // offset with magnitude below half a minute.
            let minutes = (offset_seconds.unsigned_abs() + 30) / 60;
            let sign = if offset_seconds < 0 { '-' } else { '+' };
            let separator = if colon { ":" } else { "" };
            write!(
                out,
                "{sign}{:02}{separator}{:02}",
                minutes / 60,
                minutes % 60
            )
        }
    })
}

pub(super) fn parse_datetime_text(text: &str) -> Option<(NaiveDateTime, bool)> {
    parse_datetime_text_trimmed(text.trim())
}

fn parse_datetime_text_trimmed(trimmed: &str) -> Option<(NaiveDateTime, bool)> {
    if trimmed.is_empty() {
        return None;
    }

    for (pattern, has_time) in [
        ("%Y-%m-%d %H:%M:%S", true),
        ("%Y-%m-%d %H:%M", true),
        ("%Y/%m/%d %H:%M:%S%.f", true),
        ("%Y/%m/%d %H:%M:%S", true),
        ("%Y/%m/%d %H:%M", true),
        ("%Y-%m-%d", false),
        ("%d-%b-%Y %H:%M:%S", true),
        ("%d-%b-%Y %H:%M", true),
        ("%d-%b-%Y", false),
        ("%d %b %Y", false),
        ("%m/%d/%Y %H:%M:%S", true),
        ("%m/%d/%Y %H:%M", true),
        ("%m/%d/%Y", false),
    ] {
        if has_time {
            if let Ok(value) = NaiveDateTime::parse_from_str(trimmed, pattern) {
                return Some((value, true));
            }
        } else if let Ok(value) = NaiveDate::parse_from_str(trimmed, pattern) {
            return Some((value.and_hms_opt(0, 0, 0).unwrap(), false));
        }
    }

    None
}

pub(super) fn parse_datetime_text_with_input_format(
    text: &str,
    input_format: Option<&str>,
) -> Option<(NaiveDateTime, bool)> {
    parse_datetime_text_with_input_format_trimmed(text.trim(), input_format)
}

fn parse_datetime_text_with_input_format_trimmed(
    trimmed: &str,
    input_format: Option<&str>,
) -> Option<(NaiveDateTime, bool)> {
    if trimmed.is_empty() {
        return None;
    }
    let Some(input_format) = input_format else {
        return parse_datetime_text_trimmed(trimmed);
    };
    crate::builtins::common::validation::parse_datetime_with_input_format(trimmed, input_format)
}

pub(super) struct LegacyInput {
    pattern: Option<String>,
    pivot: Option<i32>,
}

impl LegacyInput {
    pub(super) fn new(second: &Value, third: Option<&Value>) -> BuiltinResult<Self> {
        use datestr_format::{LegacyDatestrFormat, Token::*};
        let is_format = matches!(
            second,
            Value::CharArray(_) | Value::String(_) | Value::StringArray(_)
        );
        let pivot = match (is_format, third) {
            (true, value) => value,
            (false, None) => Some(second),
            _ => {
                return Err(datetime_error(
                    "Expected a date format before the pivot year",
                ))
            }
        }
        .map(|value| {
            let n = match value {
                Value::Num(n) => *n,
                Value::Tensor(t)
                    if t.len() == 1 && t.numeric_dtype() == runmat_value::NumericDType::F64 =>
                {
                    tensor::tensor_value_f64(t, 0)
                }
                _ => return Err(datetime_error("Pivot year must be a real double scalar")),
            };
            if n.fract() != 0.0 || !(-262143.0..=262043.0).contains(&n) {
                return Err(datetime_error(
                    "Pivot year must start a representable 100-year interval",
                ));
            }
            Ok(n as i32)
        })
        .transpose()?;
        if !is_format {
            return Ok(Self {
                pattern: None,
                pivot,
            });
        }
        let LegacyDatestrFormat::Explicit {
            tokens,
            twelve_hour,
        } = parse_datestr_format(Some(second))?
        else {
            return Err(datetime_error("Expected a legacy date format"));
        };
        let mut pattern = String::new();
        let mut field = false;
        for token in tokens {
            pattern.push_str(match token {
                Year4 => "%Y",
                Year2 => "%y",
                MonthFull => "%B",
                MonthShort => "%b",
                MonthNumber => "%m",
                WeekdayFull => "%A",
                WeekdayShort => "%a",
                DayNumber => "%d",
                Hour if twelve_hour => "%I",
                Hour => "%H",
                Minute => "%M",
                Second => "%S",
                Millisecond => "%3f",
                Meridiem => "%p",
                MonthInitial | WeekdayInitial | Quarter => {
                    return Err(datetime_error("Ambiguous legacy date input field"))
                }
                Literal(c) => {
                    if c == '%' {
                        pattern.push('%');
                    }
                    pattern.push(c);
                    continue;
                }
            });
            field = true;
        }
        if !field {
            return Err(datetime_error(
                "Date format must contain a date or time field",
            ));
        }
        Ok(Self {
            pattern: Some(pattern),
            pivot,
        })
    }

    pub(super) fn parse(
        &self,
        text: &str,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<NaiveDateTime> {
        use chrono::format::{parse, Parsed, StrftimeItems};
        let text = text.trim();
        let Some(pattern) = &self.pattern else {
            if let Some(date) = legacy_short_date(text, runtime, self.pivot)? {
                return Ok(date);
            }
            return parse_legacy_date_text_borrowed(text, runtime);
        };
        let invalid = |_: chrono::ParseError| unrecognized_date(text);
        let mut parts = Parsed::new();
        parse(&mut parts, text, StrftimeItems::new(pattern)).map_err(invalid)?;
        if let Some(short) = parts.year_mod_100() {
            let floor = match self.pivot {
                Some(year) => year,
                None => current_naive_local(runtime)?.year() - 50,
            };
            parts
                .set_year(i64::from(floor + (short - floor).rem_euclid(100)))
                .map_err(invalid)?;
        } else if parts.year().is_none() {
            parts
                .set_year(i64::from(current_naive_local(runtime)?.year()))
                .map_err(invalid)?;
        }
        if parts.month().is_none() {
            parts.set_month(1).map_err(invalid)?;
        }
        if parts.day().is_none() {
            parts.set_day(1).map_err(invalid)?;
        }
        if parts.hour_mod_12().is_none() {
            parts.set_hour(0).map_err(invalid)?;
        }
        if parts.minute().is_none() {
            parts.set_minute(0).map_err(invalid)?;
        }
        parts.to_naive_datetime_with_offset(0).map_err(invalid)
    }
}

fn legacy_short_date(
    text: &str,
    runtime: Option<&crate::context::RuntimeContext>,
    pivot: Option<i32>,
) -> BuiltinResult<Option<NaiveDateTime>> {
    let text = text.trim();
    let separator = if text.contains('/') { '/' } else { '-' };
    let mut parts = text.split(separator);
    let (Some(first), Some(second), Some(short), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Ok(None);
    };
    if short.len() != 2 || !short.bytes().all(|c| c.is_ascii_digit()) {
        return Ok(None);
    }
    // Legacy datevec accepts a zero-padded month even in a four-digit
    // field. Prefer a valid month/day pair, otherwise leave ISO dates alone.
    let candidate = if let (Ok(month), Ok(day)) = (first.parse::<u32>(), second.parse::<u32>()) {
        NaiveDate::from_ymd_opt(2000, month, day)
    } else if first.len() <= 2 {
        let month = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ]
        .iter()
        .position(|name| name.eq_ignore_ascii_case(second));
        month
            .zip(first.parse().ok())
            .and_then(|(month, day)| NaiveDate::from_ymd_opt(2000, month as u32 + 1, day))
    } else {
        None
    };
    let Some(candidate) = candidate else {
        return Ok(None);
    };
    let floor = match pivot {
        Some(year) => year,
        None => current_naive_local(runtime)?.year() - 50,
    };
    let short = short.parse::<i32>().expect("two decimal digits");
    let year = floor + (short - floor).rem_euclid(100);
    candidate
        .with_year(year)
        .map(midnight)
        .map(Some)
        .ok_or_else(|| unrecognized_date(text))
}

pub(super) fn parse_legacy_text_input(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<(Vec<f64>, Vec<usize>, String)> {
    parse_text_input(value, None, runtime, true, None)
}

pub(super) fn parse_text_input_with_runtime(
    value: &Value,
    input_format: Option<&str>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<(Vec<f64>, Vec<usize>, String)> {
    parse_text_input(value, input_format, runtime, false, None)
}

fn unrecognized_date(text: &str) -> crate::RuntimeError {
    crate::runtime_error::matlab_error(
        datetime_error(format!("datetime: unable to parse date/time text '{text}'")),
        "datetime:UnrecognizedDateStringSuggestLocale",
    )
}

pub(super) fn parse_text_input(
    value: &Value,
    input_format: Option<&str>,
    runtime: Option<&crate::context::RuntimeContext>,
    legacy: bool,
    options: Option<&LegacyInput>,
) -> BuiltinResult<(Vec<f64>, Vec<usize>, String)> {
    let relative = |text: &str| {
        if options.is_some() {
            Ok(None)
        } else {
            relative_datetime(text.trim(), runtime)
        }
    };
    let parse = |text: &str| {
        if let Some(options) = options {
            return options.parse(text, runtime).map(|date| Some((date, true)));
        }
        if legacy {
            if let Some(date) = legacy_short_date(text, runtime, None)? {
                return Ok(Some((date, false)));
            }
        }
        parse_calendar_text(text, input_format, runtime)
    };
    match value {
        Value::String(text) => {
            let text = nonmissing_text(text, "date/time input")?;
            if let Some(relative) = relative(text)? {
                let has_time = text.trim().eq_ignore_ascii_case("now");
                return Ok((
                    vec![datenum_from_naive(relative)],
                    vec![1, 1],
                    if has_time {
                        DEFAULT_DATETIME_FORMAT
                    } else {
                        DEFAULT_DATE_FORMAT
                    }
                    .to_string(),
                ));
            }
            let (naive, has_time) = parse(text)?
                .ok_or_else(|| {
                    crate::runtime_error::matlab_error(datetime_error(format!("datetime: unable to parse date/time text '{text}'")), "datetime:UnrecognizedDateStringSuggestLocale")
                })?;
            Ok((
                vec![datenum_from_naive(naive)],
                vec![1, 1],
                if has_time {
                    DEFAULT_DATETIME_FORMAT.to_string()
                } else {
                    DEFAULT_DATE_FORMAT.to_string()
                },
            ))
        }
        Value::StringArray(array) => {
            let mut serials = Vec::with_capacity(array.data().len());
            let mut has_time = false;
            let mut unrecognized = None;
            for text in array.data() {
                let text = nonmissing_text(text, "date/time input")?;
                let parsed = relative(text)?
                    .map(|value| (value, text.trim().eq_ignore_ascii_case("now")))
                    .or(parse(text)?);
                if let Some((naive, parsed_has_time)) = parsed {
                    serials.push(datenum_from_naive(naive));
                    has_time |= parsed_has_time;
                } else {
                    unrecognized.get_or_insert(text);
                    serials.push(f64::NAN);
                }
            }
            // In a mixed array, a recognized date supplies the format for the
            // array. Keep unparseable elements in their original positions.
            if let Some(text) = unrecognized {
                if legacy || serials.iter().all(|value| value.is_nan()) {
                    return Err(unrecognized_date(text));
                }
            }
            Ok((
                serials,
                tensor::default_shape_for(&array.shape, array.data().len()),
                if has_time {
                    DEFAULT_DATETIME_FORMAT.to_string()
                } else {
                    DEFAULT_DATE_FORMAT.to_string()
                },
            ))
        }
        Value::CharArray(array) => {
            let mut texts = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let start = row * array.cols;
                let end = start + array.cols;
                texts.push(decode_datetime_row(&array.data()[start..end])?.trim_end().to_string());
            }
            parse_text_input(
                &Value::StringArray(
                    StringArray::new(texts, vec![array.rows, 1])
                        .map_err(|err| datetime_error(format!("datetime: {err}")))?,
                ),
                input_format,
                runtime, legacy, options,
            )
        }
        _ => Err(datetime_error(
            "datetime: text input must be a string scalar, string array, character array, or cell array of character vectors",
        )),
    }
}

pub(super) async fn parse_cell_text_input(
    value: &Value,
    input_format: Option<&str>,
    budget: Option<&mut crate::execution::CpuCooperationBudget>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<(Vec<f64>, Vec<usize>, String)> {
    let Value::Cell(cells) = value else {
        return Err(datetime_argument_error(
            "datetime: expected cell array of character vectors",
        ));
    };
    let mut budget = budget;
    let mut serials = Vec::with_capacity(cells.data().len());
    let mut has_time = false;
    let mut unrecognized = None;
    for (index, element) in cells.data().iter().enumerate() {
        let Value::CharArray(chars) = element else {
            return Err(datetime_argument_error(format!(
                "datetime: cell element {} must be a character vector",
                index + 1
            )));
        };
        if !crate::builtins::common::validation::value_is_text_scalar(element) {
            return Err(datetime_argument_error(format!(
                "datetime: cell element {} must be a character vector",
                index + 1
            )));
        }
        if let Some(budget) = budget.as_deref_mut() {
            budget
                .checkpoint(1)
                .await
                .map_err(|source| datetime_execution_error(runtime, source))?;
        }
        let mut text = String::new();
        let capacity = chars.data().len().checked_mul(4).ok_or_else(|| {
            datetime_error("datetime: character vector allocation exceeds platform limits")
        })?;
        text.try_reserve(capacity).map_err(|source| {
            let mut error = datetime_error("datetime: character vector allocation failed");
            error.source = Some(Box::new(source));
            error
        })?;
        let mut unit_index = 0usize;
        let mut last_checkpoint = 0usize;
        let mut first_non_whitespace = None;
        let mut last_non_whitespace_end = 0usize;
        for decoded in char::decode_utf16(chars.data().iter().map(|unit| unit.raw())) {
            if unit_index.saturating_sub(last_checkpoint) >= 1024 {
                if let Some(budget) = budget.as_deref_mut() {
                    budget
                        .checkpoint(u64::try_from(unit_index - last_checkpoint).unwrap_or(u64::MAX))
                        .await
                        .map_err(|source| datetime_execution_error(runtime, source))?;
                }
                last_checkpoint = unit_index;
            }
            let character = decoded.map_err(|source| {
                datetime_utf16_error(runmat_value::Utf16DecodeError {
                    index: unit_index,
                    unpaired_surrogate: source.unpaired_surrogate(),
                })
            })?;
            let start = text.len();
            text.push(character);
            if !character.is_whitespace() {
                first_non_whitespace.get_or_insert(start);
                last_non_whitespace_end = text.len();
            }
            unit_index += character.len_utf16();
        }
        if let Some(budget) = budget.as_deref_mut() {
            budget
                .checkpoint(
                    u64::try_from(unit_index - last_checkpoint)
                        .unwrap_or(u64::MAX)
                        .max(1),
                )
                .await
                .map_err(|source| datetime_execution_error(runtime, source))?;
        }
        let trimmed = first_non_whitespace
            .map(|start| &text[start..last_non_whitespace_end])
            .unwrap_or("");
        let parsed = relative_datetime(trimmed, runtime)?
            .map(|value| (value, trimmed.eq_ignore_ascii_case("now")))
            .or(parse_calendar_text(trimmed, input_format, runtime)?);
        if let Some((naive, parsed_has_time)) = parsed {
            serials.push(datenum_from_naive(naive));
            has_time |= parsed_has_time;
        } else {
            unrecognized.get_or_insert_with(|| unrecognized_date(&text));
            serials.push(f64::NAN);
        }
    }
    if let Some(error) = unrecognized {
        if serials.iter().all(|value| value.is_nan()) {
            return Err(error);
        }
    }
    Ok((
        serials,
        cells.shape().to_vec(),
        if has_time {
            DEFAULT_DATETIME_FORMAT
        } else {
            DEFAULT_DATE_FORMAT
        }
        .to_string(),
    ))
}

pub(super) fn relative_datetime(
    text: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<NaiveDateTime>> {
    if !["now", "today", "tomorrow", "yesterday"]
        .iter()
        .any(|name| text.eq_ignore_ascii_case(name))
    {
        return Ok(None);
    }
    let now = current_naive_local(runtime)?;
    Ok(if text.eq_ignore_ascii_case("now") {
        Some(now)
    } else if text.eq_ignore_ascii_case("today") {
        Some(midnight(now.date()))
    } else if text.eq_ignore_ascii_case("tomorrow") {
        Some(midnight(
            now.date()
                .checked_add_signed(Duration::days(1))
                .ok_or_else(|| datetime_error("tomorrow is outside the calendar range"))?,
        ))
    } else if text.eq_ignore_ascii_case("yesterday") {
        Some(midnight(
            now.date()
                .checked_sub_signed(Duration::days(1))
                .ok_or_else(|| datetime_error("yesterday is outside the calendar range"))?,
        ))
    } else {
        None
    })
}

fn parse_calendar_text(
    text: &str,
    input_format: Option<&str>,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<(NaiveDateTime, bool)>> {
    let instant = input_format
        .is_none()
        .then(|| DateTime::parse_from_rfc3339(text.trim()))
        .and_then(Result::ok);
    if let Some(instant) = instant {
        let runtime = runtime
            .ok_or_else(|| datetime_error("timezone conversion requires a runtime context"))?;
        let instant = crate::context::RuntimeCalendarInstant::from_naive_utc(instant.naive_utc());
        return runtime
            .service_ports()
            .timing()?
            .local_datetime_at_instant(instant)
            .map(|local| Some((local, true)))
            .ok_or_else(|| {
                datetime_error("timezone conversion is unavailable under the runtime clock policy")
            });
    }
    Ok(parse_datetime_text_with_input_format(text, input_format))
}

/// Parse one borrowed legacy date input before projecting it to serial days.
pub(super) fn parse_legacy_date_text_borrowed(
    text: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<NaiveDateTime> {
    let trimmed = text.trim();
    if let Some(date) = legacy_short_date(trimmed, runtime, None)? {
        return Ok(date);
    }
    relative_datetime(trimmed, runtime)?
        .or(parse_calendar_text(trimmed, None, runtime)?.map(|(date, _)| date))
        .ok_or_else(|| {
            crate::runtime_error::matlab_error(
                datetime_error(format!("datetime: unable to parse date/time text '{text}'")),
                "datetime:UnrecognizedDateStringSuggestLocale",
            )
        })
}

/// Parse one borrowed datenum input without manufacturing a text array,
/// serial vector, or format string.
pub(super) fn parse_datenum_text_borrowed(
    text: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<f64> {
    parse_legacy_date_text_borrowed(text, runtime).map(datenum_from_naive)
}

pub(super) fn legacy_date_format_to_strftime(format: &str) -> String {
    let mut out = format.to_string();
    for (source, target) in [
        (".fff", "%.3f"),
        ("yyyy", "%Y"),
        ("mmmm", "%B"),
        ("mmm", "%b"),
        ("HH", "%H"),
        ("hh", "%H"),
        ("MM", "%M"),
        ("ss", "%S"),
        ("mm", "%m"),
        ("dd", "%d"),
    ] {
        out = out.replace(source, target);
    }
    out
}

pub(super) fn map_legacy_component_text(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    input_format: Option<&str>,
    label: &str,
    extractor: impl Fn(&NaiveDateTime) -> f64,
) -> BuiltinResult<(Vec<f64>, Vec<usize>)> {
    let (texts, shape): (Vec<Cow<'_, str>>, Vec<usize>) = match &value {
        Value::String(text) => (
            vec![Cow::Borrowed(nonmissing_text(text, "legacy date input")?)],
            vec![1, 1],
        ),
        Value::StringArray(array) => {
            let shape = tensor::default_shape_for(&array.shape, array.data().len());
            (
                array
                    .data()
                    .iter()
                    .map(|text| nonmissing_text(text, "legacy date input").map(Cow::Borrowed))
                    .collect::<BuiltinResult<Vec<_>>>()?,
                shape,
            )
        }
        Value::CharArray(array) => {
            let texts = (0..array.rows)
                .map(|row| {
                    decode_datetime_row(&array.data()[row * array.cols..(row + 1) * array.cols])
                        .map(|text| Cow::Owned(text.trim_end().to_string()))
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            (texts, vec![array.rows, 1])
        }
        _ => {
            return Err(datetime_error(format!(
                "{label}: expected legacy date text"
            )))
        }
    };
    let legacy_format = input_format.map(legacy_date_format_to_strftime);
    let mut components = Vec::with_capacity(texts.len());
    for text in texts {
        let parsed = parse_legacy_component_text_borrowed(
            runtime,
            &text,
            legacy_format.as_deref(),
            label,
            false,
        )?;
        components.push(extractor(&parsed));
    }
    Ok((components, shape))
}

/// Parse one borrowed legacy component element. The owning route supplies any
/// decoded character row and the optional already-converted format backing.
pub(super) fn parse_legacy_component_text_borrowed(
    runtime: Option<&crate::context::RuntimeContext>,
    text: &str,
    format: Option<&str>,
    label: &str,
    date_only_format: bool,
) -> BuiltinResult<NaiveDateTime> {
    let parsed = if let Some(format) = format {
        if date_only_format {
            NaiveDate::parse_from_str(text.trim(), format)
                .ok()
                .map(|date| date.and_hms_opt(0, 0, 0).unwrap())
        } else {
            NaiveDateTime::parse_from_str(text.trim(), format)
                .ok()
                .or_else(|| {
                    NaiveDate::parse_from_str(text.trim(), format)
                        .ok()
                        .map(|date| date.and_hms_opt(0, 0, 0).unwrap())
                })
        }
    } else {
        relative_datetime(text.trim(), runtime)?
            .or(parse_calendar_text(text, None, runtime)?.map(|(date, _)| date))
    }
    .ok_or_else(|| {
        datetime_error(format!(
            "{label}: unable to parse legacy date text '{text}'"
        ))
    })?;
    Ok(parsed)
}

pub(super) fn parse_legacy_day_text(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    input_format: Option<&str>,
) -> BuiltinResult<(Vec<f64>, Vec<usize>)> {
    let (texts, shape): (Vec<Cow<'_, str>>, Vec<usize>) = match &value {
        Value::String(text) => (
            vec![Cow::Borrowed(nonmissing_text(text, "legacy date input")?)],
            vec![1, 1],
        ),
        Value::StringArray(array) => {
            let shape = tensor::default_shape_for(&array.shape, array.data().len());
            (
                array
                    .data()
                    .iter()
                    .map(|text| nonmissing_text(text, "legacy date input").map(Cow::Borrowed))
                    .collect::<BuiltinResult<Vec<_>>>()?,
                shape,
            )
        }
        Value::CharArray(array) => {
            let mut texts = Vec::with_capacity(array.rows);
            for row in 0..array.rows {
                let text =
                    decode_datetime_row(&array.data()[row * array.cols..(row + 1) * array.cols])?;
                texts.push(Cow::Owned(text.trim_end().to_string()));
            }
            (texts, vec![array.rows, 1])
        }
        _ => return Err(datetime_error("day: expected legacy date text")),
    };
    let legacy_format = input_format.map(legacy_date_format_to_strftime);
    let mut serials = Vec::with_capacity(texts.len());
    for text in texts {
        let parsed = if let Some(format) = legacy_format.as_deref() {
            NaiveDate::parse_from_str(text.trim(), format)
                .ok()
                .map(|date| date.and_hms_opt(0, 0, 0).unwrap())
        } else {
            relative_datetime(text.trim(), runtime)?
                .or(parse_calendar_text(&text, None, runtime)?.map(|(value, _)| value))
        }
        .ok_or_else(|| datetime_error(format!("day: unable to parse legacy date text '{text}'")))?;
        serials.push(datenum_from_naive(parsed));
    }
    Ok((serials, shape))
}
