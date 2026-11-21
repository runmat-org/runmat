//! Linear-time literal matching in the selected finite workspace.

use super::{allocation, checkpoint};
use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt, HostTypedWorkspace,
};
use crate::context::RuntimeContext;
use crate::execution::CpuCooperationBudget;
use crate::BuiltinResult;
use std::ops::Range;

include!(concat!(env!("OUT_DIR"), "/unicode_simple_case_fold.rs"));

fn fold_key(scalar: char) -> u32 {
    if scalar.is_ascii() {
        return u32::from(scalar.to_ascii_uppercase());
    }
    let key = u32::from(scalar);
    SIMPLE_CASE_FOLD
        .binary_search_by_key(&key, |(from, _)| *from)
        .map_or(key, |index| SIMPLE_CASE_FOLD[index].1)
}

pub(crate) enum Pattern {
    Single(u32),
    Many {
        storage: HostTypedWorkspace<usize>,
        receipt: HostAllocationReceipt,
    },
}

impl Pattern {
    pub(super) async fn prepare(
        name: &'static str,
        literal: &str,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Self> {
        let to_error = |source| allocation(name, Some(runtime), source);
        let owner = HostAllocationReceipt::capture_owner(Some(runtime))
            .map_err(to_error)?
            .ok_or_else(|| to_error(HostAllocationError::StaleAuthority))?;
        let mut chars = literal.chars();
        let first = chars.next().expect("folded literal must be nonempty");
        if chars.as_str().is_empty() {
            return Ok(Self::Single(fold_key(first)));
        }

        let mut budget = Some(runtime.cpu_cooperation());
        let mut work = Work::default();
        let mut len = 1usize;
        for _ in chars {
            work.step(&mut budget, runtime).await?;
            len += 1; // The byte length of the source bounds its scalar count.
        }
        let entries = len
            .checked_mul(2)
            .ok_or(HostAllocationError::Overflow)
            .map_err(to_error)?;
        let bytes = HostTypedWorkspace::<usize>::quoted_bytes(entries).map_err(to_error)?;
        let plan = HostAllocationPlan::new(bytes, 0).map_err(to_error)?;
        owner.check(runtime).map_err(to_error)?;
        let receipt = HostAllocationReceipt::admit(Some(runtime), plan)
            .map_err(to_error)?
            .ok_or_else(|| to_error(HostAllocationError::StaleAuthority))?;
        let mut storage = receipt
            .temporary_typed(runtime, entries)
            .map_err(to_error)?;
        let (keys, failure) = storage.as_mut_slice().split_at_mut(len);
        for (slot, scalar) in keys.iter_mut().zip(literal.chars()) {
            work.step(&mut budget, runtime).await?;
            *slot = fold_key(scalar) as usize;
        }
        for i in 1..len {
            let prefix = advance(
                keys,
                failure,
                failure[i - 1],
                keys[i],
                &mut work,
                &mut budget,
                runtime,
            )
            .await?;
            failure[i] = prefix;
        }
        work.flush(&mut budget, runtime).await?;
        owner.check(runtime).map_err(to_error)?;
        receipt.checkpoint(runtime).map_err(to_error)?;
        Ok(Self::Many { storage, receipt })
    }

    pub(super) async fn visit(
        &self,
        name: &'static str,
        subject: &str,
        budget: &mut Option<CpuCooperationBudget>,
        runtime: Option<&RuntimeContext>,
        mut matched: impl FnMut(Range<usize>) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let runtime = runtime
            .ok_or_else(|| allocation(name, runtime, HostAllocationError::StaleAuthority))?;
        let mut work = Work::default();
        match self {
            Self::Single(key) => {
                for (offset, scalar) in subject.char_indices() {
                    work.step(budget, runtime).await?;
                    if fold_key(scalar) == *key {
                        matched(offset..offset + scalar.len_utf8())?;
                    }
                }
            }
            Self::Many { storage, receipt } => {
                let check = || {
                    receipt
                        .checkpoint(runtime)
                        .map_err(|error| allocation(name, Some(runtime), error))
                };
                check()?;
                let (keys, failure) = storage.as_slice().split_at(storage.as_slice().len() / 2);
                let mut prefix = 0;
                for (offset, scalar) in subject.char_indices() {
                    prefix = advance(
                        keys,
                        failure,
                        prefix,
                        fold_key(scalar) as usize,
                        &mut work,
                        budget,
                        runtime,
                    )
                    .await?;
                    if prefix == keys.len() {
                        let end = offset + scalar.len_utf8();
                        // Accepted matches never overlap, so resolving UTF-8
                        // source offsets this way adds at most one linear scan.
                        let mut start = offset;
                        for (position, _) in subject[..end].char_indices().rev().take(keys.len()) {
                            work.step(budget, runtime).await?;
                            start = position;
                        }
                        check()?;
                        matched(start..end)?;
                        prefix = 0;
                    }
                }
                work.flush(budget, runtime).await?;
                check()?;
            }
        }
        work.flush(budget, runtime).await
    }
}

async fn advance(
    keys: &[usize],
    failure: &[usize],
    mut prefix: usize,
    key: usize,
    work: &mut Work,
    budget: &mut Option<CpuCooperationBudget>,
    runtime: &RuntimeContext,
) -> BuiltinResult<usize> {
    loop {
        work.step(budget, runtime).await?;
        if keys[prefix] == key {
            return Ok(prefix + 1);
        }
        if prefix == 0 {
            return Ok(0);
        }
        prefix = failure[prefix - 1];
    }
}

#[derive(Default)]
struct Work(u64);

impl Work {
    async fn step(
        &mut self,
        budget: &mut Option<CpuCooperationBudget>,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<()> {
        self.0 += 1;
        if self.0 == 256 {
            self.flush(budget, runtime).await?;
        }
        Ok(())
    }

    async fn flush(
        &mut self,
        budget: &mut Option<CpuCooperationBudget>,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<()> {
        if self.0 == 0 {
            return Ok(());
        }
        checkpoint(budget, Some(runtime), std::mem::take(&mut self.0)).await
    }
}
