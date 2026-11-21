//! Finite leftmost-first search over owned literal and decimal Pattern sources.
//!
//! The selected allocation owner funds the ordered alternatives once. Matching
//! borrows that list and never allocates per subject element or match.

use super::{
    folded::fold_key, invalid, pattern_source, PatternSource, Steps, TextArray, TextInput, Work,
};
use crate::builtins::strings::core::{
    classification::is_decimal_digit, pattern::source::DecimalRun,
};
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use crate::BuiltinResult;
use runmat_value::{ExactArrayStorage, Value};
use std::ops::Range;

enum Arm<'a> {
    Literal(TextInput<'a>),
    Decimal(DecimalRun<'a>),
}

impl<'a> Arm<'a> {
    fn from_source(source: PatternSource<'a>) -> Option<Self> {
        match source {
            PatternSource::Literal(text) => Some(Self::Literal(TextInput::Borrowed(text))),
            PatternSource::Decimal(run) => Some(Self::Decimal(run)),
            PatternSource::Regex(_) => None,
        }
    }

    async fn match_prefix(
        &self,
        subject: &str,
        ignore_case: bool,
        steps: &mut Steps,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<usize>> {
        match self {
            Self::Literal(text) => {
                literal_prefix(subject, text.as_str(), ignore_case, steps, work).await
            }
            Self::Decimal(run) => {
                let (prefix, suffix, minimum, maximum) = run.parts();
                let Some(start) = literal_prefix(subject, prefix, ignore_case, steps, work).await?
                else {
                    return Ok(None);
                };
                if u64::try_from(subject.len() - start).is_ok_and(|bytes| bytes < minimum) {
                    return Ok(None);
                }
                let mut end = start;
                let mut count = 0u64;
                for scalar in subject[start..].chars() {
                    steps.step(work).await?;
                    if maximum == Some(count) || !is_decimal_digit(scalar) {
                        break;
                    }
                    count += 1;
                    end += scalar.len_utf8();
                }
                // A decimal quantifier is greedy. A following literal may
                // consume digits itself, so try the deepest endpoint first.
                while count >= minimum {
                    if let Some(len) =
                        literal_prefix(&subject[end..], suffix, ignore_case, steps, work).await?
                    {
                        return Ok(Some(end + len));
                    }
                    if count == minimum {
                        break;
                    }
                    end -= subject[start..end]
                        .chars()
                        .next_back()
                        .expect("counted decimal scalar")
                        .len_utf8();
                    count -= 1;
                    steps.step(work).await?;
                }
                Ok(None)
            }
        }
    }
}

enum Ordered<'a> {
    One(Arm<'a>),
    Many(ExactArrayStorage<Option<Arm<'a>>>),
}

pub(crate) struct Choices<'a> {
    arms: Ordered<'a>,
    ignore_case: bool,
}

pub(super) async fn prepare<'a>(
    pattern: &'a Value,
    source: Option<PatternSource<'a>>,
    text: Option<&TextArray<'a>>,
    ignore_case: bool,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Choices<'a>>> {
    if let Some(source) = source {
        return Ok(Arm::from_source(source).map(|arm| Choices {
            arms: Ordered::One(arm),
            ignore_case,
        }));
    }
    let members = match text {
        Some(text) => Members::Text(text),
        None => {
            let Value::ObjectArray(array) = pattern else {
                return Ok(None);
            };
            let mut steps = Steps::default();
            for value in array.data() {
                if matches!(object_source(value, work)?, PatternSource::Regex(_)) {
                    return Ok(None);
                }
                steps.step(work).await?;
            }
            steps.flush(work).await?;
            Members::Patterns(array.data())
        }
    };
    let len = members.len();
    let runtime = work
        .runtime
        .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
    let physical = ExactArrayStorage::<Option<Arm<'_>>>::requested_bytes(len)
        .map_err(|cause| work.allocation(cause.into()))?;
    let bytes =
        u64::try_from(physical).map_err(|_| work.allocation(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(bytes, usize::from(len != 0))
        .map_err(|cause| work.allocation(cause))?;
    let plan = HostAllocationPlan::new(0, retained).map_err(|cause| work.allocation(cause))?;
    let receipt = work
        .admit(plan)?
        .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
    let permit = receipt
        .output_permit(runtime)
        .map_err(|cause| work.allocation(cause))?;
    let mut storage = ExactArrayStorage::try_begin(len, &permit)
        .map_err(|cause| work.allocation(cause.into()))?;
    let mut steps = Steps::default();
    for index in 0..len {
        let arm = match &members {
            Members::Text(text) => text.at_selected(index, work)?.map(Arm::Literal),
            Members::Patterns(values) => Arm::from_source(object_source(&values[index], work)?),
        };
        storage
            .try_push(arm)
            .map_err(|_| work.allocation(HostAllocationError::Overflow))?;
        steps.step(work).await?;
    }
    steps.flush(work).await?;
    let storage = storage
        .try_finish()
        .map_err(|_| work.allocation(HostAllocationError::Overflow))?;
    work.check()?;
    Ok(Some(Choices {
        arms: Ordered::Many(storage),
        ignore_case,
    }))
}

enum Members<'a, 'v> {
    Text(&'a TextArray<'v>),
    Patterns(&'v [Value]),
}

impl Members<'_, '_> {
    fn len(&self) -> usize {
        match self {
            Self::Text(text) => text.len,
            Self::Patterns(values) => values.len(),
        }
    }
}

fn object_source<'a>(value: &'a Value, work: &Work<'_>) -> BuiltinResult<PatternSource<'a>> {
    match value {
        Value::Object(object) => pattern_source(object),
        _ => None,
    }
    .ok_or_else(|| invalid(work.name, "invalid pattern array element"))
}

impl Choices<'_> {
    pub(super) async fn visit(
        &self,
        subject: &str,
        work: &mut Work<'_>,
        mut matched: impl FnMut(Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let mut steps = Steps::default();
        let mut resume = 0;
        let mut last_end = None;
        for offset in subject
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(subject.len()))
        {
            steps.step(work).await?;
            if offset < resume {
                continue;
            }
            let remaining = &subject[offset..];
            let width = match &self.arms {
                Ordered::One(arm) => {
                    arm.match_prefix(remaining, self.ignore_case, &mut steps, work)
                        .await?
                }
                Ordered::Many(arms) => {
                    let mut width = None;
                    for arm in arms.as_slice() {
                        steps.step(work).await?;
                        if let Some(arm) = arm {
                            width = arm
                                .match_prefix(remaining, self.ignore_case, &mut steps, work)
                                .await?;
                            if width.is_some() {
                                break;
                            }
                        }
                    }
                    width
                }
            };
            if let Some(width) = width {
                // Preserve the ordinary regex iterator's empty-span rule:
                // after a match ending here, skip an empty winner and move
                // to the next UTF-8 boundary instead of retrying another arm.
                if width == 0 && last_end == Some(offset) {
                    continue;
                }
                resume = offset + width;
                last_end = Some(resume);
                matched(offset..resume)?;
            }
        }
        steps.flush(work).await
    }
}

pub(super) async fn literal_prefix(
    subject: &str,
    pattern: &str,
    ignore_case: bool,
    steps: &mut Steps,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<usize>> {
    if !ignore_case {
        let Some(prefix) = subject.as_bytes().get(..pattern.len()) else {
            return Ok(None);
        };
        if pattern.len() <= 4096 {
            steps.charge(work, pattern.len() as u64).await?;
            return Ok((prefix == pattern.as_bytes()).then_some(pattern.len()));
        }
        for (actual, expected) in prefix.chunks(4096).zip(pattern.as_bytes().chunks(4096)) {
            steps.charge(work, actual.len() as u64).await?;
            if actual != expected {
                return Ok(None);
            }
        }
        return Ok(Some(pattern.len()));
    }
    let mut chars = subject.chars();
    for expected in pattern.chars() {
        steps.step(work).await?;
        if !chars
            .next()
            .is_some_and(|actual| fold_key(actual) == fold_key(expected))
        {
            return Ok(None);
        }
    }
    Ok(Some(subject.len() - chars.as_str().len()))
}
