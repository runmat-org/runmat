//! Exact growable worklist and index for cyclic MAT handle graphs.

use std::{collections::hash_map::RandomState, hash::BuildHasher, ops::AsyncFnMut};

use crate::context::host_allocation::{
    HostAllocationError, HostControlAllocationOwner, HostControlVec,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_gc_api::GcHandle;

pub(super) struct Targets {
    handles: HostControlVec<GcHandle>,
    slots: HostControlVec<Option<GcHandle>>,
    hasher: RandomState,
    next: usize,
}

impl Targets {
    pub(super) fn new(
        owner: Option<&HostControlAllocationOwner>,
    ) -> Result<Self, HostAllocationError> {
        Ok(Self {
            handles: HostControlVec::with_capacity(0, owner)?,
            slots: HostControlVec::with_capacity(0, owner)?,
            hasher: RandomState::new(),
            next: 0,
        })
    }

    pub(super) fn next(&mut self) -> Option<GcHandle> {
        let handle = *self.handles.get(self.next)?;
        self.next += 1;
        Some(handle)
    }

    pub(super) async fn insert(
        &mut self,
        handle: GcHandle,
        mut step: impl AsyncFnMut(usize) -> BuiltinResult<()>,
        allocation: impl Fn(HostAllocationError) -> RuntimeError,
    ) -> BuiltinResult<()> {
        if !self.slots.is_empty() && self.slots[probe(&self.slots, &self.hasher, handle)].is_some()
        {
            return Ok(());
        }
        if self.handles.len() == self.handles.capacity() {
            let capacity = self
                .handles
                .capacity()
                .max(2)
                .checked_mul(2)
                .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
            let max_slots = capacity
                .checked_mul(2)
                .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
            let mut slots = HostControlVec::with_capacity(max_slots, self.slots.allocation_owner())
                .map_err(&allocation)?;
            let mut handles =
                HostControlVec::with_capacity(capacity, self.handles.allocation_owner())
                    .map_err(&allocation)?;
            for base in (0..max_slots).step_by(super::SCAN_QUANTUM) {
                let slots_here = (max_slots - base).min(super::SCAN_QUANTUM);
                for _ in 0..slots_here {
                    slots
                        .try_push(None)
                        .map_err(|_| allocation(HostAllocationError::Overflow))?;
                }
                step(slots_here).await?;
            }
            for chunk in self.handles.chunks(super::SCAN_QUANTUM) {
                for handle in chunk.iter().copied() {
                    let index = probe(&slots, &self.hasher, handle);
                    slots[index] = Some(handle);
                    handles
                        .try_push(handle)
                        .map_err(|_| allocation(HostAllocationError::Overflow))?;
                }
                step(chunk.len()).await?;
            }
            self.handles = handles;
            self.slots = slots;
        }
        let index = probe(&self.slots, &self.hasher, handle);
        self.slots[index] = Some(handle);
        self.handles
            .try_push(handle)
            .map_err(|_| allocation(HostAllocationError::Overflow))
    }
}

fn probe(slots: &[Option<GcHandle>], hasher: &RandomState, handle: GcHandle) -> usize {
    let mask = slots.len() - 1;
    let mut index = hasher.hash_one(handle) as usize & mask;
    while slots[index].is_some_and(|existing| existing != handle) {
        index = (index + 1) & mask;
    }
    index
}
