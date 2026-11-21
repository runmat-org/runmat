//! Canonical source discriminant for scalar Pattern values.

pub(crate) use super::decimal::DecimalRun;
use super::decimal::{MAXIMUM, MINIMUM, PREFIX, SUFFIX};
use runmat_value::{IntValue, ObjectInstance, Value};

pub(crate) mod whole;

#[derive(Clone, Copy)]
pub(crate) enum PatternSource<'a> {
    Literal(&'a str),
    Regex(&'a str),
    Decimal(DecimalRun<'a>),
}

pub(crate) fn pattern_source(object: &ObjectInstance) -> Option<PatternSource<'_>> {
    if !object.is_class(runmat_types::standard::PATTERN) {
        return None;
    }
    let fields = |name: &str| object.property(name);
    match (fields("Literal"), fields("Regex")) {
        (Some(Value::String(text)), None) if !has_decimal_field(fields) => {
            text.as_str().map(PatternSource::Literal)
        }
        (None, Some(Value::String(text))) if !has_decimal_field(fields) => {
            text.as_str().map(PatternSource::Regex)
        }
        (None, None) => parse_decimal(fields, |value| match value {
            Value::String(text) => text.as_str(),
            _ => None,
        })
        .map(PatternSource::Decimal),
        _ => None,
    }
}

pub(super) fn has_decimal_field<'a>(fields: impl Fn(&str) -> Option<&'a Value>) -> bool {
    [PREFIX, SUFFIX, MINIMUM, MAXIMUM]
        .into_iter()
        .any(|name| fields(name).is_some())
}

pub(super) fn decimal_bounds<'a>(
    fields: impl Fn(&str) -> Option<&'a Value>,
) -> Option<(u64, Option<u64>)> {
    let Value::Int(IntValue::U64(minimum)) = fields(MINIMUM)? else {
        return None;
    };
    let maximum = match fields(MAXIMUM) {
        None => None,
        Some(Value::Int(IntValue::U64(maximum))) if maximum >= minimum => Some(*maximum),
        _ => return None,
    };
    Some((*minimum, maximum))
}

fn parse_decimal<'a>(
    fields: impl Fn(&str) -> Option<&'a Value>,
    text: impl Fn(&'a Value) -> Option<&'a str>,
) -> Option<DecimalRun<'a>> {
    let (minimum, maximum) = decimal_bounds(&fields)?;
    Some(DecimalRun {
        prefix: text(fields(PREFIX)?)?,
        suffix: text(fields(SUFFIX)?)?,
        minimum,
        maximum,
    })
}

impl PatternSource<'_> {
    #[cfg(test)]
    pub(crate) fn try_matches_whole<E>(
        self,
        text: &str,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<bool>, E> {
        self.finite_whole(&mut checkpoint)?
            .map(|pattern| pattern.matches(text, checkpoint))
            .transpose()
    }

    pub(crate) fn append_regex(self, output: &mut String) {
        match self {
            Self::Literal(text) => output.push_str(&regex::escape(text)),
            Self::Regex(text) => output.push_str(text),
            Self::Decimal(run) => run.append_regex(output),
        }
    }
}
