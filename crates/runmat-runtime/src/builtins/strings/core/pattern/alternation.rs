//! Ordered alternatives over the existing Pattern source and output owners.

use super::source::whole::{is_literal_alternation, WholePatternWork};
use super::{
    append_fragment, composition_operand, invalid_composition, Operand, PatternPublication,
};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use runmat_types::standard::PATTERN;
use runmat_value::{Utf8Text, Value};

const ALTERNATION: &str = "pattern.or";

pub(super) async fn alternate(
    runtime: Option<&RuntimeContext>,
    lhs: &Value,
    rhs: &Value,
) -> BuiltinResult<Value> {
    let invalid = || invalid_composition(ALTERNATION);
    let is_pattern =
        |value: &Value| matches!(value, Value::Object(object) if object.is_class(PATTERN));
    if !is_pattern(lhs) && !is_pattern(rhs) {
        return Err(invalid());
    }
    let publication = PatternPublication::capture(runtime)?;
    let lhs = publication.root(lhs)?;
    let rhs = publication.root(rhs)?;
    let left = composition_operand(lhs.value(), &publication, ALTERNATION)?;
    let right = composition_operand(rhs.value(), &publication, ALTERNATION)?;
    let mut budget = publication.cooperation();
    let mut work = WholePatternWork::new(runtime, budget.as_mut(), || publication.check());
    let result = match (
        LiteralArms::from_operand(&left, &mut work).await?,
        LiteralArms::from_operand(&right, &mut work).await?,
    ) {
        (Some(left), Some(right)) => {
            let write = |push: &mut dyn FnMut(u8) -> BuiltinResult<()>| {
                left.visit(&publication, &mut *push)?;
                push(b'|')?;
                right.visit(&publication, push)
            };
            let mut length = 0usize;
            write(&mut |_| {
                length = length.checked_add(1).ok_or_else(invalid)?;
                Ok(())
            })?;
            publication.generated_text(length, |buffer| {
                write(&mut |byte| {
                    if buffer.len() == length {
                        return Err(invalid());
                    }
                    buffer.push(byte);
                    Ok(())
                })
            })?
        }
        _ => {
            require_unbounded_workspace(
                runtime,
                ALTERNATION,
                "general pattern alternation requires an unbounded regex workspace",
            )?;
            let mut expression = String::new();
            append_arm(&publication, &mut expression, left)?;
            expression.push('|');
            append_arm(&publication, &mut expression, right)?;
            Utf8Text::new(expression)
        }
    };
    publication.single("Regex", result)?.with_owned(Ok)
}

#[derive(Clone, Copy)]
struct LiteralArms<'a> {
    text: &'a str,
    escape: bool,
}

impl<'a> LiteralArms<'a> {
    async fn from_operand(
        operand: &'a Operand<'_>,
        work: &mut WholePatternWork<'_, impl Fn() -> BuiltinResult<()>>,
    ) -> BuiltinResult<Option<Self>> {
        Ok(match operand {
            Operand::Literal(text) if !text.as_str().is_empty() => Some(Self {
                text: text.as_str(),
                escape: true,
            }),
            Operand::Regex(text) if is_literal_alternation(text, work).await? => Some(Self {
                text,
                escape: false,
            }),
            Operand::Regexp(text, options)
                if options.finite_whole_dot_all().is_some()
                    && is_literal_alternation(text, work).await? =>
            {
                Some(Self {
                    text,
                    escape: false,
                })
            }
            _ => None,
        })
    }

    fn visit(
        self,
        publication: &PatternPublication<'_>,
        mut push: impl FnMut(u8) -> Result<(), RuntimeError>,
    ) -> BuiltinResult<()> {
        for chunk in self.text.as_bytes().chunks(4096) {
            publication.check()?;
            for &byte in chunk {
                if self.escape && regex_syntax::is_meta_character(char::from(byte)) {
                    push(b'\\')?;
                }
                push(byte)?;
            }
        }
        Ok(())
    }
}

fn append_arm(
    publication: &PatternPublication<'_>,
    expression: &mut String,
    operand: Operand<'_>,
) -> BuiltinResult<()> {
    expression.push_str("(?:");
    match operand {
        Operand::Literal(text) => append_fragment(publication, expression, text.as_str(), true)?,
        Operand::Regex(regex) => append_fragment(publication, expression, regex, false)?,
        Operand::Regexp(regex, options) => options.append(regex, expression, ALTERNATION, false)?,
        Operand::Decimal(run) => {
            append_fragment(publication, expression, run.prefix, true)?;
            run.append_quantifier(expression);
            append_fragment(publication, expression, run.suffix, true)?;
        }
    }
    expression.push(')');
    Ok(())
}
