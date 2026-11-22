//! Finite leftmost-first search over owned literal and decimal Pattern sources.
//!
//! The selected allocation owner funds the ordered alternatives once. Matching
//! borrows that list and never allocates per subject element or match.

use super::{
    folded::{fold_key, Boundary},
    invalid, pattern_source, PatternSource, Steps, TextArray, TextInput, Work,
};
use crate::builtins::strings::core::pattern::source::DecimalRun;
use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
use crate::BuiltinResult;
use runmat_value::{ExactArrayStorage, ExactArrayStorageBuilder, Value};
use std::ops::Range;

mod decimal;

enum Arm<'a> {
    Missing,
    Literal(TextInput<'a>),
    Decimal(ExactArrayStorage<decimal::Decimal>),
}

impl<'a> Arm<'a> {
    async fn from_source(
        source: PatternSource<'a>,
        ignore_case: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        Ok(match source {
            PatternSource::Literal(text) => Some(Self::Literal(TextInput::Borrowed(text))),
            PatternSource::Decimal(run) => {
                // Keep the inline alternative small. The larger cursor state
                // is an exact, claimed allocation under the original Work.
                let mut state = begin_exact(1, work)?;
                state
                    .try_push(decimal::Decimal::prepare(run, ignore_case, work).await?)
                    .map_err(|_| work.allocation(HostAllocationError::Overflow))?;
                Some(Self::Decimal(state.try_finish().map_err(|_| {
                    work.allocation(HostAllocationError::Overflow)
                })?))
            }
            PatternSource::Regex(_) | PatternSource::Regexp { .. } => None,
        })
    }

    fn reset(&mut self, work: &Work<'_>) -> BuiltinResult<()> {
        if let Self::Decimal(state) = self {
            decimal_state(state, work)?.reset();
        }
        Ok(())
    }

    async fn match_at(
        &mut self,
        subject: &str,
        at: Boundary,
        ignore_case: bool,
        steps: &mut Steps,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<usize>> {
        match self {
            Self::Missing => Ok(None),
            Self::Literal(text) => {
                literal_prefix(&subject[at.byte..], text.as_str(), ignore_case, steps, work).await
            }
            Self::Decimal(state) => {
                decimal_state(state, work)?
                    .match_at(subject, at, steps, work)
                    .await
            }
        }
    }
}

fn decimal_state<'a>(
    state: &'a mut ExactArrayStorage<decimal::Decimal>,
    work: &Work<'_>,
) -> BuiltinResult<&'a mut decimal::Decimal> {
    state
        .try_as_mut_slice_unique()
        .and_then(|element| element.first_mut())
        .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))
}

enum Ordered<'a> {
    One(Arm<'a>),
    Many(ExactArrayStorage<Arm<'a>>),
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
        return Ok(Arm::from_source(source, ignore_case, work)
            .await?
            .map(|arm| Choices {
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
                if matches!(
                    object_source(value, work)?,
                    PatternSource::Regex(_) | PatternSource::Regexp { .. }
                ) {
                    return Ok(None);
                }
                steps.step(work).await?;
            }
            steps.flush(work).await?;
            Members::Patterns(array.data())
        }
    };
    let len = members.len();
    let mut storage = begin_exact(len, work)?;
    let mut steps = Steps::default();
    for index in 0..len {
        let arm = match &members {
            Members::Text(text) => text
                .at_selected(index, work)?
                .map_or(Arm::Missing, Arm::Literal),
            Members::Patterns(values) => {
                Arm::from_source(object_source(&values[index], work)?, ignore_case, work)
                    .await?
                    .ok_or_else(|| invalid(work.name, "invalid finite pattern array element"))?
            }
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

fn begin_exact<T>(len: usize, work: &Work<'_>) -> BuiltinResult<ExactArrayStorageBuilder<T>> {
    let runtime = work
        .runtime
        .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
    let physical = ExactArrayStorage::<T>::requested_bytes(len)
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
    ExactArrayStorage::try_begin(len, &permit).map_err(|cause| work.allocation(cause.into()))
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
        &mut self,
        subject: &str,
        work: &mut Work<'_>,
        mut matched: impl FnMut(Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let mut steps = Steps::default();
        let mut resume = 0;
        let mut last_end = None;
        let arms = match &mut self.arms {
            Ordered::One(arm) => std::slice::from_mut(arm),
            Ordered::Many(arms) => arms
                .try_as_mut_slice_unique()
                .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?,
        };
        for arm in arms.iter_mut() {
            arm.reset(work)?;
            steps.step(work).await?;
        }
        for (scalar, offset) in subject
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(subject.len()))
            .enumerate()
        {
            steps.step(work).await?;
            if offset < resume {
                continue;
            }
            let at = Boundary {
                scalar,
                byte: offset,
            };
            let mut width = None;
            for arm in arms.iter_mut() {
                steps.step(work).await?;
                width = arm
                    .match_at(subject, at, self.ignore_case, &mut steps, work)
                    .await?;
                if width.is_some() {
                    break;
                }
            }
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
