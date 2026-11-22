//! Regex-backed pattern construction.

use runmat_builtins::{REGEXP_PATTERN_DESCRIPTOR, REGEXP_PATTERN_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use super::pattern::{regexp_pattern_in_context, RegexpOptions};
use crate::builtins::strings::core::compat::compat_error;
use crate::BuiltinResult;

const NAME: &str = "regexpPattern";

#[runtime_builtin(
    name = "regexpPattern",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::regexp_pattern"
)]
pub(crate) async fn regexp_pattern_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &REGEXP_PATTERN_DESCRIPTOR,
        &REGEXP_PATTERN_ERROR_TOO_MANY_OUTPUTS,
        NAME,
        runtime.as_ref(),
    )?;
    if args.is_empty() || args.len().is_multiple_of(2) || args.len() > 9 {
        return Err(invalid("expected expression and optional name-value pairs"));
    }
    let (mut dot, mut spacing, mut case, mut anchors) = (None, None, None, None);
    for pair in args.view().range(1..)?.chunks_exact(2) {
        let (name, value) = (&pair[0], &pair[1]);
        let (slot, value) = if token_equals(name, "DotExceptNewline") {
            (&mut dot, flag(value)?)
        } else if token_equals(name, "FreeSpacing") {
            (&mut spacing, flag(value)?)
        } else if token_equals(name, "IgnoreCase") {
            (&mut case, flag(value)?)
        } else if token_equals(name, "Anchors") {
            let line = if token_equals(value, "line") {
                true
            } else if token_equals(value, "text") {
                false
            } else {
                return Err(invalid("Anchors must be 'text' or 'line'"));
            };
            (&mut anchors, line)
        } else {
            return Err(invalid("unknown option name"));
        };
        if slot.replace(value).is_some() {
            return Err(invalid("duplicate option name"));
        }
    }
    regexp_pattern_in_context(
        runtime.as_ref(),
        &args[0],
        RegexpOptions {
            dot_except_newline: dot.unwrap_or(false),
            free_spacing: spacing.unwrap_or(false),
            ignore_case: case.unwrap_or(false),
            line_anchors: anchors.unwrap_or(false),
        },
    )
}

// Options are ASCII control tokens. Borrow character storage so resolving one
// never admits or materializes a separate UTF-8 copy.
fn token_equals(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(value) => value
            .as_str()
            .is_some_and(|value| value.eq_ignore_ascii_case(expected)),
        Value::StringArray(value) if value.data().len() == 1 => value.data()[0]
            .as_str()
            .is_some_and(|value| value.eq_ignore_ascii_case(expected)),
        Value::CharArray(value)
            if value.rows == 1
                && value.data().len() == expected.len()
                && value.shape().iter().skip(2).all(|&extent| extent == 1)
                && value.validate_layout().is_ok() =>
        {
            value
                .data()
                .iter()
                .zip(expected.bytes())
                .all(|(unit, byte)| {
                    u8::try_from(unit.raw()).is_ok_and(|unit| unit.eq_ignore_ascii_case(&byte))
                })
        }
        _ => false,
    }
}

fn flag(value: &Value) -> BuiltinResult<bool> {
    let invalid = || invalid("flag values must be scalar logical or numeric 0 or 1");
    let number = match value {
        Value::Bool(flag) => return Ok(*flag),
        Value::Num(number) => *number,
        Value::LogicalArray(array) if array.data.len() == 1 => return Ok(array.data[0] != 0),
        Value::Tensor(tensor) if tensor.len() == 1 => *tensor
            .as_f64_slice()
            .and_then(|slice| slice.first())
            .ok_or_else(invalid)?,
        _ => return Err(invalid()),
    };
    match number {
        0.0 => Ok(false),
        1.0 => Ok(true),
        _ => Err(invalid()),
    }
}

fn invalid(message: &str) -> crate::RuntimeError {
    compat_error(NAME, format!("{NAME}: {message}"))
}
