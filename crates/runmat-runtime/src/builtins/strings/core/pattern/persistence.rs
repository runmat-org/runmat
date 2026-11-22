//! Restore Pattern source inside the existing MAT value-object envelope.

use super::decimal::{PREFIX, SUFFIX};
use super::publication::PatternPublication;
use super::regexp::{RegexpOptions, EXPRESSION, OPTIONS};
use super::source::{decimal_bounds, has_decimal_field};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{StructValue, Utf8Text, Value};

pub(crate) fn is_pattern_payload(payload: &Value) -> bool {
    matches!(payload, Value::Struct(fields) if {
        let field = |name: &str| fields.fields.get(name);
        field("Literal").is_some() || field("Regex").is_some() || field(EXPRESSION).is_some() || field(OPTIONS).is_some()
            || has_decimal_field(field)
    })
}

pub(crate) fn restore_pattern_mat(
    runtime: Option<&RuntimeContext>,
    fields: &StructValue,
) -> BuiltinResult<RootedValue> {
    let field = |name: &str| fields.fields.get(name);
    if has_decimal_field(field) {
        return restore_decimal_pattern_mat(runtime, fields);
    }
    let publication = PatternPublication::capture(runtime)?;
    match (
        field("Literal"),
        field("Regex"),
        field(EXPRESSION),
        field(OPTIONS),
        fields.fields.len(),
    ) {
        (Some(value), None, None, None, 1) => {
            publication.single("Literal", restore_text(&publication, value)?)
        }
        (None, Some(value), None, None, 1) => {
            publication.single("Regex", restore_text(&publication, value)?)
        }
        (None, None, Some(value), Some(options), 2) => {
            let options = RegexpOptions::from_value(options).ok_or_else(invalid)?;
            publication.regexp(restore_text(&publication, value)?, options)
        }
        _ => Err(invalid()),
    }
}

pub(super) fn restore_decimal_pattern_mat(
    runtime: Option<&RuntimeContext>,
    fields: &StructValue,
) -> BuiltinResult<RootedValue> {
    let field = |name: &str| fields.fields.get(name);
    let (minimum, maximum) = decimal_bounds(field).ok_or_else(invalid)?;
    if fields.fields.len() != 3 + usize::from(maximum.is_some()) {
        return Err(invalid());
    }
    let publication = PatternPublication::capture(runtime)?;
    let prefix = restore_text(&publication, field(PREFIX).ok_or_else(invalid)?)?;
    let suffix = restore_text(&publication, field(SUFFIX).ok_or_else(invalid)?)?;
    publication.decimal(prefix, suffix, minimum, maximum)
}

fn restore_text(publication: &PatternPublication<'_>, value: &Value) -> BuiltinResult<Utf8Text> {
    match value {
        Value::CharArray(text) if text.shape().len() == 2 && text.rows <= 1 => {
            text.validate_layout().map_err(|_| invalid())?;
            publication.characters(text.data())
        }
        Value::String(text) => publication.parts(&[text.as_str().ok_or_else(invalid)?]),
        _ => Err(invalid()),
    }
}

fn invalid() -> crate::RuntimeError {
    crate::build_runtime_error("load: invalid persisted pattern source")
        .with_identifier("RunMat:load:InvalidPatternSource")
        .build()
}
