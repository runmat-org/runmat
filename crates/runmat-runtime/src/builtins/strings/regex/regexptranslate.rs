//! `regexptranslate`: turn text into a regular expression (MATLAB R2026a).
//!
//! `escape` puts a backslash before each regular-expression special
//! character, `wildcard` turns `*`, `?` and `.` into `.*`, `.` and `\.`, and
//! `flexible` is `regexprep(str, expression, regexptranslate('escape',
//! expression))`. Each operation runs through `regexprep`, so the result has
//! the class and shape of `str` (char row, cell array of char vectors or
//! string array).

use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, StringElement, Value};

use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

const BUILTIN: &str = "regexptranslate";
/// The characters `escape` puts a backslash before.
const ESCAPE_PATTERN: &str = r"[\[\]\(\)\{\}\.\*\+\?\^\$\|\\]";

fn translate_error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message.into())
        .with_builtin(BUILTIN)
        .with_identifier(identifier)
        .build()
}

fn char_row(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

async fn option_text(value: &Value, what: &str) -> BuiltinResult<String> {
    let value = gather_if_needed_async(value).await?;
    match &value {
        Value::CharArray(chars) if chars.rows <= 1 => Ok(chars.row_string().unwrap_or_default()),
        Value::String(StringElement::Text(text)) => Ok(text.as_str().to_string()),
        Value::StringArray(array) if array.data().len() == 1 => match array.data().first() {
            Some(StringElement::Text(text)) => Ok(text.as_str().to_string()),
            _ => Err(translate_error(
                "MATLAB:regexptranslate:InvalidInput",
                format!("{BUILTIN}: {what} must be a character vector or string scalar."),
            )),
        },
        _ => Err(translate_error(
            "MATLAB:regexptranslate:InvalidInput",
            format!("{BUILTIN}: {what} must be a character vector or string scalar."),
        )),
    }
}

async fn regexprep(subject: Value, pattern: &str, replacement: &str) -> BuiltinResult<Value> {
    let result = crate::call_builtin_async(
        "regexprep",
        &[subject, char_row(pattern), char_row(replacement)],
    )
    .await?;
    Ok(result.value().clone())
}

async fn escape_text(text: &str) -> BuiltinResult<String> {
    let escaped = regexprep(char_row(text), ESCAPE_PATTERN, r"\\$0").await?;
    match escaped {
        Value::CharArray(chars) => Ok(chars.row_string().unwrap_or_default()),
        other => Err(translate_error(
            "RunMat:regexptranslate:Internal",
            format!(
                "{BUILTIN}: escaping returned {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[runtime_builtin(
    name = "regexptranslate",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::regex::regexptranslate"
)]
async fn regexptranslate_builtin(
    op: Value,
    text: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let rest: Vec<Value> = rest.into_iter().collect();
    let operation = option_text(&op, "The first input").await?;
    let subject = gather_if_needed_async(&text).await?;
    if !matches!(
        subject,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_) | Value::Cell(_)
    ) {
        return Err(translate_error(
            "MATLAB:regexptranslate:InvalidInput",
            format!(
                "{BUILTIN}: The second input must be a character vector, a cell array of character vectors, or a string array."
            ),
        ));
    }
    match operation.to_ascii_lowercase().as_str() {
        "escape" | "wildcard" if !rest.is_empty() => Err(translate_error(
            "MATLAB:TooManyInputs",
            format!("{BUILTIN}: Too many input arguments."),
        )),
        "escape" => regexprep(subject, ESCAPE_PATTERN, r"\\$0").await,
        "wildcard" => {
            let dots = regexprep(subject, r"\.", r"\\.").await?;
            let stars = regexprep(dots, r"\*", ".*").await?;
            regexprep(stars, r"\?", ".").await
        }
        "flexible" => {
            let [expression] = rest.as_slice() else {
                return Err(translate_error(
                    "MATLAB:regexptranslate:FlexibleExpression",
                    format!(
                        "{BUILTIN}: The 'flexible' operation requires a regular expression as the third input."
                    ),
                ));
            };
            let expression = option_text(expression, "The regular expression").await?;
            let replacement = escape_text(&expression).await?;
            regexprep(subject, &expression, &replacement).await
        }
        _ => Err(translate_error(
            "MATLAB:regexptranslate:InvalidOperation",
            format!(
                "{BUILTIN}: Unknown operation '{operation}'. Use 'escape', 'wildcard' or 'flexible'."
            ),
        )),
    }
}

#[cfg(test)]
mod tests;
