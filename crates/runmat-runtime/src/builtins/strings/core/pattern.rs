//! Host pattern construction and ordered composition.

use runmat_builtins::{
    PATTERN_DESCRIPTOR, PATTERN_ERROR_TOO_MANY_OUTPUTS, PATTERN_OR_DESCRIPTOR,
    PATTERN_OR_ERROR_INVALID_INPUT, PATTERN_OR_ERROR_TOO_MANY_OUTPUTS, PATTERN_PLUS_DESCRIPTOR,
    PATTERN_PLUS_ERROR_INVALID_INPUT, PATTERN_PLUS_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_types::standard::PATTERN;
use runmat_value::Value;

use crate::builtins::strings::common::{
    has_unsupported_character_pages, scalar_text_input, text_input_admission, TextInput,
};
use crate::builtins::strings::core::compat::{compat_error, literal_pattern_in_context};
use crate::context::RuntimeContext;
use crate::BuiltinResult;
use std::fmt;

mod alternation;
mod decimal;
pub(crate) mod persistence;
mod publication;
mod regexp;
pub(crate) mod source;
use decimal::DecimalRun;
use publication::PatternPublication;
pub(super) use regexp::RegexpOptions;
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

#[runtime_builtin(
    name = "pattern.or",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::pattern"
)]
pub(crate) async fn pattern_or_builtin(
    runtime: Option<RuntimeContext>,
    lhs: Value,
    rhs: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs_in(
        &PATTERN_OR_DESCRIPTOR,
        &PATTERN_OR_ERROR_TOO_MANY_OUTPUTS,
        "pattern.or",
        runtime.as_ref(),
    )?;
    alternation::alternate(runtime.as_ref(), &lhs, &rhs).await
}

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
    let left = composition_operand(lhs, &publication, ADDITION)?;
    let right = composition_operand(rhs, &publication, ADDITION)?;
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
        _ => publish_regex(&publication, |expression| {
            append_arm(&publication, expression, &left, ADDITION)?;
            append_arm(&publication, expression, &right, ADDITION)
        })?,
    };
    result.with_owned(Ok)
}

fn composition_operand<'a>(
    value: &'a Value,
    publication: &PatternPublication<'_>,
    builtin: &'static str,
) -> BuiltinResult<Operand<'a>> {
    let invalid = || invalid_composition(builtin);
    match value {
        Value::Object(object) => match pattern_source(object).ok_or_else(invalid)? {
            PatternSource::Literal(text) => Ok(Operand::Literal(TextInput::Borrowed(text))),
            PatternSource::Regex(regex) => Ok(Operand::Regex(regex)),
            PatternSource::Regexp {
                expression,
                options,
            } => Ok(Operand::Regexp(expression, options)),
            PatternSource::Decimal(run) => Ok(Operand::Decimal(run)),
        },
        Value::CharArray(array) if !has_unsupported_character_pages(value) && array.rows <= 1 => {
            array.validate_layout().map_err(|_| invalid())?;
            Ok(Operand::Literal(TextInput::Owned(
                publication.characters(array.data())?,
            )))
        }
        Value::String(text) => text
            .as_str()
            .map(TextInput::Borrowed)
            .map(Operand::Literal)
            .ok_or_else(invalid),
        Value::StringArray(text) if text.data().len() == 1 => text.data()[0]
            .as_str()
            .map(TextInput::Borrowed)
            .map(Operand::Literal)
            .ok_or_else(invalid),
        _ => Err(invalid()),
    }
}

/// Publish a composed Regex source. The expression is measured first and
/// then written into the exact admitted output text, so no unadmitted
/// expression buffer exists. Lowering a typed regexpPattern operand parses
/// it once per pass; that parse scratch is admitted for the call.
fn publish_regex(
    publication: &PatternPublication<'_>,
    write: impl Fn(&mut dyn fmt::Write) -> BuiltinResult<()>,
) -> BuiltinResult<crate::execution::RootedValue> {
    publication.check()?;
    let mut length = ExpressionLength(0);
    write(&mut length)?;
    let text = publication.generated_text(length.0, |bytes| write(&mut ExpressionBytes(bytes)))?;
    publication.single("Regex", text)
}

/// Counts expression bytes without storing them.
struct ExpressionLength(usize);

impl fmt::Write for ExpressionLength {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0 = self.0.checked_add(text.len()).ok_or(fmt::Error)?;
        Ok(())
    }
}

/// Writes expression bytes into an exact-capacity admitted buffer.
struct ExpressionBytes<'a>(&'a mut Vec<u8>);

impl fmt::Write for ExpressionBytes<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.0.capacity() - self.0.len() < text.len() {
            return Err(fmt::Error);
        }
        self.0.extend_from_slice(text.as_bytes());
        Ok(())
    }
}

/// Append one operand scoped in a non-capturing group so alternation and
/// inline flags stay with the original operand.
fn append_arm<W: fmt::Write + ?Sized>(
    publication: &PatternPublication<'_>,
    expression: &mut W,
    operand: &Operand<'_>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    let failed = |_| invalid_composition(builtin);
    expression.write_str("(?:").map_err(failed)?;
    match operand {
        Operand::Literal(text) => {
            append_fragment(publication, expression, text.as_str(), true, builtin)?
        }
        Operand::Regex(regex) => append_fragment(publication, expression, regex, false, builtin)?,
        Operand::Regexp(source, options) => {
            let _parse = publication.scratch(source.len())?;
            options.append(source, expression, builtin, false)?
        }
        Operand::Decimal(run) => {
            append_fragment(publication, expression, run.prefix, true, builtin)?;
            run.append_quantifier(expression).map_err(failed)?;
            append_fragment(publication, expression, run.suffix, true, builtin)?;
        }
    }
    expression.write_str(")").map_err(failed)
}

enum Operand<'a> {
    Literal(TextInput<'a>),
    Regex(&'a str),
    Regexp(&'a str, RegexpOptions),
    Decimal(DecimalRun<'a>),
}

fn append_fragment<W: fmt::Write + ?Sized>(
    publication: &PatternPublication<'_>,
    expression: &mut W,
    mut fragment: &str,
    escape: bool,
    builtin: &'static str,
) -> BuiltinResult<()> {
    const CHECKPOINT_BYTES: usize = 4096;
    let failed = |_| invalid_composition(builtin);
    while !fragment.is_empty() {
        publication.check()?;
        let mut end = fragment.len().min(CHECKPOINT_BYTES);
        while !fragment.is_char_boundary(end) {
            end -= 1;
        }
        let (chunk, rest) = fragment.split_at(end);
        if escape {
            // The same meta-character set as `regex::escape`.
            for scalar in chunk.chars() {
                if regex_syntax::is_meta_character(scalar) {
                    expression.write_char('\\').map_err(failed)?;
                }
                expression.write_char(scalar).map_err(failed)?;
            }
        } else {
            expression.write_str(chunk).map_err(failed)?;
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

pub(super) fn regexp_pattern_in_context(
    runtime: Option<&RuntimeContext>,
    expression: &Value,
    options: RegexpOptions,
) -> BuiltinResult<Value> {
    let invalid = || {
        compat_error(
            "regexpPattern",
            "regexpPattern: expected a host text scalar",
        )
    };
    let publication = PatternPublication::capture(runtime)?;
    let expression = match expression {
        Value::String(text) => publication.parts(&[text.as_str().ok_or_else(invalid)?])?,
        Value::StringArray(text) if text.data().len() == 1 => {
            publication.parts(&[text.data()[0].as_str().ok_or_else(invalid)?])?
        }
        Value::CharArray(text)
            if text.rows <= 1 && !has_unsupported_character_pages(expression) =>
        {
            text.validate_layout().map_err(|_| invalid())?;
            publication.characters(text.data())?
        }
        _ => return Err(invalid()),
    };
    publication.regexp(expression, options)?.with_owned(Ok)
}

#[runtime_builtin(
    name = "caseInsensitivePattern",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::pattern"
)]
pub(crate) async fn case_insensitive_pattern_builtin(
    runtime: Option<RuntimeContext>,
    pat: Value,
) -> BuiltinResult<Value> {
    const NAME: &str = "caseInsensitivePattern";
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::CASE_INSENSITIVE_PATTERN_DESCRIPTOR,
        &runmat_builtins::CASE_INSENSITIVE_PATTERN_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let publication = PatternPublication::capture(runtime.as_ref())?;
    let operand = composition_operand(&pat, &publication, NAME)?;
    publish_regex(&publication, |mut out| {
        out.write_str("(?i:")
            .map_err(|_| invalid_composition(NAME))?;
        append_arm(&publication, &mut out, &operand, NAME)?;
        out.write_str(")").map_err(|_| invalid_composition(NAME))
    })?
    .with_owned(Ok)
}

#[runtime_builtin(
    name = "characterListPattern",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::core::pattern"
)]
pub(crate) async fn character_list_pattern_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "characterListPattern";
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::CHARACTER_LIST_PATTERN_DESCRIPTOR,
        &runmat_builtins::CHARACTER_LIST_PATTERN_ERROR_TOO_MANY_OUTPUTS,
        NAME,
    )?;
    let invalid = || invalid_composition(NAME);
    if !(1..=2).contains(&args.len()) {
        return Err(invalid());
    }
    let publication = PatternPublication::capture(runtime.as_ref())?;
    let text = |i: usize| match composition_operand(&args[i], &publication, NAME)? {
        Operand::Literal(value) => Ok(value),
        _ => Err(invalid()),
    };
    let list = text(0)?;
    let range = if args.len() == 2 {
        let scalar = |s: &str| {
            let mut chars = s.chars();
            let ch = chars.next().ok_or_else(invalid)?;
            if chars.next().is_some() || ch.len_utf16() != 1 {
                return Err(invalid());
            }
            Ok(ch)
        };
        let start = scalar(list.as_str())?;
        let end = scalar(text(1)?.as_str())?;
        if start > end {
            return Err(invalid());
        }
        Some((start, end))
    } else {
        None
    };
    publish_regex(&publication, |out| {
        let failed = |_| invalid();
        if let Some((start, end)) = range {
            return write!(out, r"[\x{{{:x}}}-\x{{{:x}}}]", start as u32, end as u32)
                .map_err(failed);
        }
        if list.as_str().is_empty() {
            return out.write_str(r"[^\s\S]").map_err(failed);
        }
        out.write_str("[").map_err(failed)?;
        for (i, ch) in list.as_str().chars().enumerate() {
            if i % 4096 == 0 {
                publication.check()?;
            }
            write!(out, r"\x{{{:x}}}", ch as u32).map_err(failed)?;
        }
        out.write_str("]").map_err(failed)
    })?
    .with_owned(Ok)
}

fn invalid_addition() -> crate::RuntimeError {
    invalid_composition(ADDITION)
}

fn invalid_composition(builtin: &'static str) -> crate::RuntimeError {
    let error = match builtin {
        "characterListPattern" => runmat_builtins::CHARACTER_LIST_PATTERN_ERROR_INVALID_INPUT,
        "caseInsensitivePattern" => runmat_builtins::CASE_INSENSITIVE_PATTERN_ERROR_INVALID_INPUT,
        ADDITION => PATTERN_PLUS_ERROR_INVALID_INPUT,
        _ => PATTERN_OR_ERROR_INVALID_INPUT,
    };
    crate::build_runtime_error(error.message)
        .with_builtin(builtin)
        .with_identifier(error.identifier.expect("catalog identifier"))
        .build()
}
