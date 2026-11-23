//! Linear-time literal matching in the selected finite workspace.

use super::{Steps, Work};
use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt, HostTypedWorkspace,
};
use crate::BuiltinResult;
use std::ops::Range;

include!(concat!(env!("OUT_DIR"), "/unicode_simple_case_fold.rs"));

pub(super) fn fold_key(scalar: char) -> u32 {
    if scalar.is_ascii() {
        return u32::from(scalar.to_ascii_uppercase());
    }
    let key = u32::from(scalar);
    SIMPLE_CASE_FOLD
        .binary_search_by_key(&key, |(from, _)| *from)
        .map_or(key, |index| SIMPLE_CASE_FOLD[index].1)
}

pub(crate) struct Pattern {
    keys: Keys,
    ignore_case: bool,
}

#[allow(clippy::large_enum_variant)]
enum Keys {
    Single(u32),
    Many {
        storage: HostTypedWorkspace<usize>,
        receipt: HostAllocationReceipt,
    },
}

impl Pattern {
    pub(super) async fn prepare(
        literal: &str,
        ignore_case: bool,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Self> {
        let runtime = work
            .runtime
            .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
        let mut chars = literal.chars();
        let first = chars.next().expect("folded literal must be nonempty");
        let key = |scalar| {
            if ignore_case {
                fold_key(scalar)
            } else {
                u32::from(scalar)
            }
        };
        if chars.as_str().is_empty() {
            return Ok(Self {
                keys: Keys::Single(key(first)),
                ignore_case,
            });
        }

        let mut steps = Steps::default();
        let mut len = 1usize;
        for _ in chars {
            steps.step(work).await?;
            len += 1; // The byte length of the source bounds its scalar count.
        }
        let entries = len
            .checked_mul(2)
            .ok_or(HostAllocationError::Overflow)
            .map_err(|error| work.allocation(error))?;
        let bytes = HostTypedWorkspace::<usize>::quoted_bytes(entries)
            .map_err(|error| work.allocation(error))?;
        let plan = HostAllocationPlan::new(bytes, 0).map_err(|error| work.allocation(error))?;
        let receipt = work
            .admit(plan)?
            .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
        let mut storage = receipt
            .temporary_typed(runtime, entries)
            .map_err(|error| work.allocation(error))?;
        let (keys, failure) = storage.as_mut_slice().split_at_mut(len);
        for (slot, scalar) in keys.iter_mut().zip(literal.chars()) {
            steps.step(work).await?;
            *slot = key(scalar) as usize;
        }
        for i in 1..len {
            let prefix = advance(keys, failure, failure[i - 1], keys[i], &mut steps, work).await?;
            failure[i] = prefix;
        }
        steps.flush(work).await?;
        work.check()?;
        receipt
            .checkpoint(runtime)
            .map_err(|error| work.allocation(error))?;
        Ok(Self {
            keys: Keys::Many { storage, receipt },
            ignore_case,
        })
    }

    fn key(&self, scalar: char) -> u32 {
        if self.ignore_case {
            fold_key(scalar)
        } else {
            u32::from(scalar)
        }
    }

    /// Find the next overlapping literal occurrence without walking any
    /// subject scalar twice. The cursor belongs to one subject visit.
    pub(super) async fn next_overlapping(
        &self,
        subject: &str,
        cursor: &mut Cursor,
        steps: &mut Steps,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Occurrence>> {
        let (keys, failure): (&[usize], &[usize]);
        let singleton;
        match &self.keys {
            Keys::Single(key) => {
                singleton = [*key as usize];
                keys = &singleton;
                failure = &[0];
            }
            Keys::Many { storage, receipt } => {
                let runtime = work
                    .runtime
                    .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
                receipt
                    .checkpoint(runtime)
                    .map_err(|error| work.allocation(error))?;
                (keys, failure) = storage.as_slice().split_at(storage.as_slice().len() / 2);
            }
        }
        for scalar in subject[cursor.end.byte..].chars() {
            cursor.end.advance(scalar);
            cursor.prefix = advance(
                keys,
                failure,
                cursor.prefix,
                self.key(scalar) as usize,
                steps,
                work,
            )
            .await?;
            if cursor.prefix == keys.len() {
                cursor.prefix = failure[keys.len() - 1];
                return Ok(Some(Occurrence {
                    start: cursor.end.scalar - keys.len(),
                    end: cursor.end,
                }));
            }
        }
        Ok(None)
    }

    pub(super) async fn visit(
        &self,
        subject: &str,
        work: &mut Work<'_>,
        mut matched: impl FnMut(Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let runtime = work
            .runtime
            .ok_or_else(|| work.allocation(HostAllocationError::StaleAuthority))?;
        let mut steps = Steps::default();
        match &self.keys {
            Keys::Single(key) => {
                for (offset, scalar) in subject.char_indices() {
                    steps.step(work).await?;
                    if self.key(scalar) == *key {
                        matched(offset..offset + scalar.len_utf8())?;
                    }
                }
            }
            Keys::Many { storage, receipt } => {
                receipt
                    .checkpoint(runtime)
                    .map_err(|error| work.allocation(error))?;
                let (keys, failure) = storage.as_slice().split_at(storage.as_slice().len() / 2);
                let mut prefix = 0;
                for (offset, scalar) in subject.char_indices() {
                    prefix = advance(
                        keys,
                        failure,
                        prefix,
                        self.key(scalar) as usize,
                        &mut steps,
                        work,
                    )
                    .await?;
                    if prefix == keys.len() {
                        let end = offset + scalar.len_utf8();
                        // Accepted matches never overlap, so resolving UTF-8
                        // source offsets this way adds at most one linear scan.
                        let mut start = offset;
                        for (position, _) in subject[..end].char_indices().rev().take(keys.len()) {
                            steps.step(work).await?;
                            start = position;
                        }
                        receipt
                            .checkpoint(runtime)
                            .map_err(|error| work.allocation(error))?;
                        matched(start..end)?;
                        prefix = 0;
                    }
                }
                receipt
                    .checkpoint(runtime)
                    .map_err(|error| work.allocation(error))?;
            }
        }
        steps.flush(work).await
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Boundary {
    pub(super) scalar: usize,
    pub(super) byte: usize,
}

impl Boundary {
    pub(super) fn advance(&mut self, scalar: char) {
        self.scalar += 1;
        self.byte += scalar.len_utf8();
    }
}

#[derive(Default)]
pub(super) struct Cursor {
    end: Boundary,
    prefix: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Occurrence {
    pub(super) start: usize,
    pub(super) end: Boundary,
}

async fn advance(
    keys: &[usize],
    failure: &[usize],
    mut prefix: usize,
    key: usize,
    steps: &mut Steps,
    work: &mut Work<'_>,
) -> BuiltinResult<usize> {
    loop {
        steps.step(work).await?;
        if keys[prefix] == key {
            return Ok(prefix + 1);
        }
        if prefix == 0 {
            return Ok(0);
        }
        prefix = failure[prefix - 1];
    }
}
