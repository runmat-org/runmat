//! Reconcile typed decimal Pattern fields inside the existing MAT object envelope.

use super::decimal::{PREFIX, SUFFIX};
use super::publication::PatternPublication;
use super::source::{decimal_bounds, has_decimal_field};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{StructValue, Utf8Text, Value};

pub(crate) fn is_decimal_pattern_payload(payload: &Value) -> bool {
    matches!(payload, Value::Struct(fields) if has_decimal_field(|name| fields.fields.get(name)))
}

pub(crate) fn restore_decimal_pattern_mat(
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
        Value::CharArray(text) if text.shape().len() == 2 && text.rows == 1 => {
            text.validate_layout().map_err(|_| invalid())?;
            publication.characters(text.data())
        }
        Value::String(text) => publication.parts(&[text.as_str().ok_or_else(invalid)?]),
        _ => Err(invalid()),
    }
}

fn invalid() -> crate::RuntimeError {
    crate::build_runtime_error("load: invalid persisted decimal pattern source")
        .with_identifier("RunMat:load:InvalidPatternSource")
        .build()
}
