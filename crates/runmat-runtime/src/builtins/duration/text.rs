use super::*;

#[derive(Clone, Copy)]
struct InputFormat {
    fields: usize,
    ends_in_minutes: bool,
    precision: Option<usize>,
}

fn invalid() -> RuntimeError {
    duration_error(
        DurationErrorKind::InvalidArgument,
        "duration: expected elapsed time matching the input format",
    )
}

impl InputFormat {
    fn parse(format: &str) -> BuiltinResult<Self> {
        let (base, fraction) = format
            .split_once('.')
            .map_or((format, None), |(base, digits)| (base, Some(digits)));
        let fields = match base {
            "dd:hh:mm:ss" => 4,
            "hh:mm:ss" => 3,
            "mm:ss" => 2,
            "hh:mm" if fraction.is_none() => 2,
            _ => return Err(invalid()),
        };
        if fraction.is_some_and(|s| !(1..=9).contains(&s.len()) || !s.bytes().all(|b| b == b'S')) {
            return Err(invalid());
        }
        Ok(Self {
            fields,
            ends_in_minutes: base == "hh:mm",
            precision: fraction.map(str::len),
        })
    }
}

fn parse_days(text: &str, input: Option<InputFormat>) -> BuiltinResult<f64> {
    let text = text.trim();
    let (sign, unsigned) = text.strip_prefix('-').map_or((1.0, text), |s| (-1.0, s));
    let (whole, fraction) = unsigned
        .split_once('.')
        .map_or((unsigned, None), |(w, f)| (w, Some(f)));
    let count = whole.split(':').count();
    let fmt = match input {
        Some(f) if f.fields == count => f,
        None if matches!(count, 3 | 4) => InputFormat {
            fields: count,
            ends_in_minutes: false,
            precision: None,
        },
        _ => return Err(invalid()),
    };
    let mut total = 0.0;
    for (i, field) in whole.split(':').enumerate() {
        if field.is_empty() || !field.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        let value = field.parse::<f64>().map_err(|_| invalid())?;
        let radix = if i == 1 && count == 4 { 24.0 } else { 60.0 };
        total = total * radix + value;
    }
    if !total.is_finite() {
        return Err(invalid());
    }
    if let Some(digits) = fraction {
        if fmt.ends_in_minutes
            || !(1..=9).contains(&digits.len())
            || !digits.bytes().all(|b| b.is_ascii_digit())
            || fmt.precision.is_some_and(|n| digits.len() != n)
        {
            return Err(invalid());
        }
        total +=
            digits.parse::<u32>().map_err(|_| invalid())? as f64 / 10_f64.powi(digits.len() as i32);
    } else if fmt.precision.is_some() {
        return Err(invalid());
    }
    if fmt.ends_in_minutes {
        total *= 60.0;
    }
    Ok(sign * total / SECONDS_PER_DAY)
}

pub(super) fn from_text(
    runtime: Option<&crate::context::RuntimeContext>,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    if !matches!(args.len(), 1 | 3 | 5) {
        return Err(invalid());
    }
    let mut input = None;
    let mut display = None;
    for i in (1..args.len()).step_by(2) {
        let name = scalar_text(&args[i], "option")?;
        let value = scalar_text(&args[i + 1], "format")?;
        match name.to_ascii_lowercase().as_str() {
            "inputformat" if input.is_none() => input = Some(InputFormat::parse(&value)?),
            "format" if display.is_none() => {
                validate_duration_format(&value)?;
                display = Some(value);
            }
            _ => {
                return Err(duration_error(
                    DurationErrorKind::InvalidArgument,
                    "duration: expected InputFormat or Format once each",
                ))
            }
        }
    }
    let (days, shape) = match &args[0] {
        Value::StringArray(array) => {
            let days = array
                .data()
                .iter()
                .map(|v| {
                    parse_days(
                        duration_nonmissing_text(
                            v,
                            "elapsed time",
                            DurationErrorKind::InvalidArgument,
                        )?,
                        input,
                    )
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            (days, array.shape.to_vec())
        }
        Value::Cell(cells) => {
            let days = cells
                .data()
                .iter()
                .map(|v| {
                    if !matches!(v, Value::CharArray(_)) {
                        return Err(invalid());
                    }
                    parse_days(&scalar_text(v, "elapsed time")?, input)
                })
                .collect::<BuiltinResult<Vec<_>>>()?;
            (days, cells.shape().to_vec())
        }
        value => (
            vec![parse_days(&scalar_text(value, "elapsed time")?, input)?],
            vec![1, 1],
        ),
    };
    duration_object_from_days(
        runtime,
        days,
        shape,
        display.unwrap_or_else(|| DEFAULT_DURATION_FORMAT.to_owned()),
    )
}
