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
use crate::builtins::strings::core::compat::{
    compat_error, literal_pattern_in_context, pattern_object_in_context, pattern_source,
    PatternSource,
};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::BuiltinResult;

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
    require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
    let is_pattern =
        |value: &Value| matches!(value, Value::Object(object) if object.is_class(PATTERN));
    if !is_pattern(lhs) && !is_pattern(rhs) {
        return Err(invalid_addition());
    }
    let mut expression = String::new();
    for operand in [lhs, rhs] {
        require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
        let source = match operand {
            Value::Object(object) => match pattern_source(object).ok_or_else(invalid_addition)? {
                PatternSource::Literal(text) => Operand::Literal(TextInput::Borrowed(text)),
                PatternSource::Regex(regex) => Operand::Regex(regex),
            },
            text if !has_unsupported_character_pages(text) => Operand::Literal(
                scalar_text_input(text, runtime, |runtime, cause| {
                    text_input_admission(ADDITION, runtime, cause)
                })?
                .ok_or_else(invalid_addition)?,
            ),
            _ => return Err(invalid_addition()),
        };
        // Scope alternation and inline flags to the original operand.
        expression.push_str("(?:");
        let (fragment, escape) = match &source {
            Operand::Literal(text) => (text.as_str(), true),
            Operand::Regex(regex) => (*regex, false),
        };
        append_fragment(runtime, &mut expression, fragment, escape)?;
        expression.push(')');
    }
    require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
    pattern_object_in_context(runtime, &expression)
}

enum Operand<'a> {
    Literal(TextInput<'a>),
    Regex(&'a str),
}

fn append_fragment(
    runtime: Option<&RuntimeContext>,
    expression: &mut String,
    mut fragment: &str,
    escape: bool,
) -> BuiltinResult<()> {
    const CHECKPOINT_BYTES: usize = 4096;
    while !fragment.is_empty() {
        require_unbounded_workspace(runtime, ADDITION, ADDITION_WORKSPACE)?;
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
