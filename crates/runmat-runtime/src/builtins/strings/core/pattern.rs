//! Host pattern construction and ordered composition.

use runmat_builtins::{
    PATTERN_DESCRIPTOR, PATTERN_ERROR_TOO_MANY_OUTPUTS, PATTERN_PLUS_DESCRIPTOR,
    PATTERN_PLUS_ERROR_INVALID_INPUT, PATTERN_PLUS_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_types::standard::PATTERN;
use runmat_value::Value;

use crate::builtins::strings::common::{
    has_unsupported_character_pages, scalar_text_input, text_input_admission, TextInput,
};
use crate::builtins::strings::core::compat::{compat_error, literal_pattern_in_context};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::BuiltinResult;

mod decimal;
pub(crate) mod persistence;
mod publication;
pub(crate) mod source;
use decimal::DecimalRun;
use publication::PatternPublication;
use source::{pattern_source, PatternSource};

#[cfg(test)]
mod tests;

#[runtime_builtin(
    name = "pattern",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::pattern"
)]
pub(crate) async fn pattern_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    text: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &PATTERN_DESCRIPTOR,
        &PATTERN_ERROR_TOO_MANY_OUTPUTS,
        "pattern",
    )?;
    if crate::dispatcher::value_contains_gpu(&text) {
        return Err(compat_error(
            "pattern",
            "pattern: expected a host text scalar",
        ));
    }
    let text = scalar_text_input(&text, runtime.as_ref(), |runtime, cause| {
        text_input_admission("pattern", runtime, cause)
    })?
    .ok_or_else(|| compat_error("pattern", "pattern: expected a text scalar"))?;
    literal_pattern_in_context(runtime.as_ref(), text)
}

const ADDITION: &str = "pattern.plus";
const ADDITION_WORKSPACE: &str = "pattern composition requires an unbounded regex workspace";

#[runtime_builtin(
    name = "pattern.plus",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::pattern"
)]
pub(crate) async fn pattern_plus_builtin(
    runtime: Option<RuntimeContext>,
    lhs: Value,
    rhs: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &PATTERN_PLUS_DESCRIPTOR,
        &PATTERN_PLUS_ERROR_TOO_MANY_OUTPUTS,
        ADDITION,
    )?;
    concatenate(runtime.as_ref(), &lhs, &rhs)
}

fn concatenate(runtime: Option<&RuntimeContext>, lhs: &Value, rhs: &Value) -> BuiltinResult<Value> {
    let publication = PatternPublication::capture(runtime)?;
    let is_pattern =
        |value: &Value| matches!(value, Value::Object(object) if object.is_class(PATTERN));
    if !is_pattern(lhs) && !is_pattern(rhs) {
        return Err(invalid_addition());
    }
    // Read both source kinds before decoding character text. Raw regex forms
    // cannot become available by admitting only their literal operands.
    for argument in [lhs, rhs] {
        if let Value::Object(object) = argument {
            if matches!(
                pattern_source(object).ok_or_else(invalid_addition)?,
                PatternSource::Regex(_)
            ) {
                require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
            }
        }
    }
    let left = addition_operand(lhs, &publication)?;
    let right = addition_operand(rhs, &publication)?;
    let result = match (&left, &right) {
        (Operand::Literal(a), Operand::Literal(b)) => {
            publication.single("Literal", publication.parts(&[a.as_str(), b.as_str()])?)?
        }
        (Operand::Literal(a), Operand::Decimal(b)) => publication.decimal(
            publication.parts(&[a.as_str(), b.prefix])?,
            publication.parts(&[b.suffix])?,
            b.minimum,
            b.maximum,
        )?,
        (Operand::Decimal(a), Operand::Literal(b)) => publication.decimal(
            publication.parts(&[a.prefix])?,
            publication.parts(&[a.suffix, b.as_str()])?,
            a.minimum,
            a.maximum,
        )?,
        (Operand::Decimal(a), Operand::Decimal(b))
            if a.suffix.is_empty() && b.prefix.is_empty() =>
        {
            let minimum = a
                .minimum
                .checked_add(b.minimum)
                .ok_or_else(invalid_addition)?;
            let maximum = match a.maximum.zip(b.maximum) {
                Some((a, b)) => Some(a.checked_add(b).ok_or_else(invalid_addition)?),
                None => None,
            };
            publication.decimal(
                publication.parts(&[a.prefix])?,
                publication.parts(&[b.suffix])?,
                minimum,
                maximum,
            )?
        }
        _ => regex_concatenation(runtime, &publication, [left, right])?,
    };
    result.with_owned(Ok)
}

fn addition_operand<'a>(
    value: &'a Value,
    publication: &PatternPublication<'_>,
) -> BuiltinResult<Operand<'a>> {
    match value {
        Value::Object(object) => match pattern_source(object).ok_or_else(invalid_addition)? {
            PatternSource::Literal(text) => Ok(Operand::Literal(TextInput::Borrowed(text))),
            PatternSource::Regex(regex) => Ok(Operand::Regex(regex)),
            PatternSource::Decimal(run) => Ok(Operand::Decimal(run)),
        },
        Value::CharArray(array) if !has_unsupported_character_pages(value) && array.rows <= 1 => {
            array.validate_layout().map_err(|_| invalid_addition())?;
            Ok(Operand::Literal(TextInput::Owned(
                publication.characters(array.data())?,
            )))
        }
        Value::String(text) => text
            .as_str()
            .map(TextInput::Borrowed)
            .map(Operand::Literal)
            .ok_or_else(invalid_addition),
        Value::StringArray(text) if text.data().len() == 1 => text.data()[0]
            .as_str()
            .map(TextInput::Borrowed)
            .map(Operand::Literal)
            .ok_or_else(invalid_addition),
        _ => Err(invalid_addition()),
    }
}

fn regex_concatenation(
    runtime: Option<&RuntimeContext>,
    publication: &PatternPublication<'_>,
    operands: [Operand<'_>; 2],
) -> BuiltinResult<crate::execution::RootedValue> {
    require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
    publication.check()?;
    let mut expression = String::new();
    for operand in operands {
        // Scope alternation and inline flags to the original operand.
        expression.push_str("(?:");
        match operand {
            Operand::Literal(text) => {
                append_fragment(publication, &mut expression, text.as_str(), true)?
            }
            Operand::Regex(regex) => append_fragment(publication, &mut expression, regex, false)?,
            Operand::Decimal(run) => {
                append_fragment(publication, &mut expression, run.prefix, true)?;
                run.append_quantifier(&mut expression);
                append_fragment(publication, &mut expression, run.suffix, true)?;
            }
        }
        expression.push(')');
    }
    publication.single("Regex", runmat_value::Utf8Text::new(expression))
}

enum Operand<'a> {
    Literal(TextInput<'a>),
    Regex(&'a str),
    Decimal(DecimalRun<'a>),
}

fn append_fragment(
    publication: &PatternPublication<'_>,
    expression: &mut String,
    mut fragment: &str,
    escape: bool,
) -> BuiltinResult<()> {
    const CHECKPOINT_BYTES: usize = 4096;
    while !fragment.is_empty() {
        publication.check()?;
        let mut end = fragment.len().min(CHECKPOINT_BYTES);
        while !fragment.is_char_boundary(end) {
            end -= 1;
        }
        let (chunk, rest) = fragment.split_at(end);
        if escape {
            expression.push_str(&regex::escape(chunk));
        } else {
            expression.push_str(chunk);
        }
        fragment = rest;
    }
    Ok(())
}

pub(super) fn decimal_pattern_in_context(
    runtime: Option<&RuntimeContext>,
    minimum: usize,
    maximum: Option<usize>,
) -> BuiltinResult<Value> {
    let publication = PatternPublication::capture(runtime)?;
    publication
        .decimal(
            "".into(),
            "".into(),
            minimum as u64,
            maximum.map(|n| n as u64),
        )?
        .with_owned(Ok)
}

fn invalid_addition() -> crate::RuntimeError {
    crate::build_runtime_error(PATTERN_PLUS_ERROR_INVALID_INPUT.message)
        .with_builtin(ADDITION)
        .with_identifier(
            PATTERN_PLUS_ERROR_INVALID_INPUT
                .identifier
                .expect("catalog identifier"),
        )
        .build()
}
