use super::capabilities::{DATETIME_CLASS, FORMAT_FIELD};
use super::model::scalar_text;
use super::*;

fn text_of(text: &runmat_value::StringElement) -> &str {
    text.as_str().unwrap_or("NaT")
}

/// `char(t)`: one row per element in column-major order; NaT is 'NaT'
/// (www.mathworks.com/help/matlab/ref/datetime.char.html).
pub fn datetime_char_array(value: &Value) -> BuiltinResult<Option<CharArray>> {
    let Some(array) = datetime_string_array(value)? else {
        return Ok(None);
    };
    let width = array.data().iter().fold(0usize, |width, text| {
        width.max(text_of(text).encode_utf16().count())
    });
    let rows = array.data().len();
    let mut data = vec![Utf16CodeUnit::from_raw(b' ' as u16); rows * width];
    for (row, text) in array.data().iter().enumerate() {
        for (col, unit) in text_of(text).encode_utf16().enumerate() {
            data[row * width + col] = Utf16CodeUnit::from_raw(unit);
        }
    }
    let out = CharArray::from_code_units(data, rows, width)
        .map_err(|err| datetime_error(format!("datetime: {err}")))?;
    Ok(Some(out))
}

/// `char(t, fmt)` and `char(t, fmt, locale)`: the text of `t` displayed with
/// `fmt` in place of its Format property. RunMat names months and weekdays in
/// English, so the locale must be an English one or 'system'.
pub fn datetime_char_array_with_format(
    value: &Value,
    format: &Value,
    locale: Option<&Value>,
) -> BuiltinResult<Option<CharArray>> {
    match datetime_with_display_format(value, format, locale)? {
        Some(formatted) => datetime_char_array(&formatted),
        None => Ok(None),
    }
}

/// `string(t, fmt)` and `string(t, fmt, locale)`
/// (www.mathworks.com/help/matlab/ref/datetime.string.html).
pub fn datetime_string_array_with_format(
    value: &Value,
    format: &Value,
    locale: Option<&Value>,
) -> BuiltinResult<Option<StringArray>> {
    match datetime_with_display_format(value, format, locale)? {
        Some(formatted) => datetime_string_array(&formatted),
        None => Ok(None),
    }
}

/// A copy of datetime `value` whose Format property is `format`.
fn datetime_with_display_format(
    value: &Value,
    format: &Value,
    locale: Option<&Value>,
) -> BuiltinResult<Option<Value>> {
    let Value::Object(object) = value else {
        return Ok(None);
    };
    if !object.is_class(DATETIME_CLASS) {
        return Ok(None);
    }
    let format = scalar_text(format, "format")?;
    if format
        .split('\'')
        .step_by(2)
        .any(|field| field.contains(['Y', 'F']))
    {
        return Err(build_runtime_error(
            "datetime: use y for calendar years and S for fractional seconds",
        )
        .with_builtin("datetime")
        .with_identifier("MATLAB:datetime:UnsupportedSymbol")
        .build());
    }
    if let Some(locale) = locale {
        let locale = scalar_text(locale, "locale")?;
        let lower = locale.to_ascii_lowercase();
        if !(lower == "system"
            || lower == "en"
            || lower.starts_with("en_")
            || lower.starts_with("en-"))
        {
            return Err(datetime_error(format!(
                "datetime: locale '{locale}' is not supported; RunMat writes month and day names in English ('en_US', 'system')"
            )));
        }
    }
    let mut object = object.clone();
    crate::execution::object::replacement::replace_property(
        None,
        &mut object,
        FORMAT_FIELD,
        Value::String(format.into()),
        |message, source| {
            crate::context::host_allocation::host_allocation_runtime_error(
                None,
                "RunMat:datetime:PropertyAllocation",
                message,
                source,
            )
        },
        datetime_error,
    )?;
    Ok(Some(Value::Object(object)))
}
