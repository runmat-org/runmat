//! One session's graphics-root storage and the allocation of its table.
//!
//! Preparing a managed write can allocate replacement bucket backing without
//! borrowing the live root map. Committing only moves roots into preallocated
//! slots; it does not call the provider or drop a displaced language Value.

use super::GraphicsValueRoot;
use crate::context::host_allocation::{
    frame_hash_table_retained_bytes, CapturedHostAllocation, FrameCollectionGate,
    HostAllocationError, HostAllocationPlan, OperationCollectionAllocator,
};
use crate::context::RuntimeContext;
use std::collections::{hash_map::RandomState, HashMap};
use std::sync::atomic::Ordering;

type AdmittedRoots =
    hashbrown::HashMap<u64, GraphicsValueRoot, RandomState, OperationCollectionAllocator>;

#[derive(Debug)]
enum Backing {
    Ordinary(HashMap<u64, GraphicsValueRoot>),
    Managed(AdmittedRoots),
}

#[derive(Debug)]
pub(crate) struct GraphicsRootStore {
    backing: Backing,
}

impl Default for GraphicsRootStore {
    fn default() -> Self {
        Self {
            backing: Backing::Ordinary(HashMap::new()),
        }
    }
}

pub(super) struct PreparedGraphicsRootInsert {
    replacement: Option<AdmittedRoots>,
}

impl GraphicsRootStore {
    pub(crate) fn len(&self) -> usize {
        match &self.backing {
            Backing::Ordinary(roots) => roots.len(),
            Backing::Managed(roots) => roots.len(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn is_managed(&self) -> bool {
        matches!(&self.backing, Backing::Managed(_))
    }

    pub(crate) fn get(&self, slot: &u64) -> Option<&GraphicsValueRoot> {
        match &self.backing {
            Backing::Ordinary(roots) => roots.get(slot),
            Backing::Managed(roots) => roots.get(slot),
        }
    }

    #[cfg(any(test, feature = "menu-qualification"))]
    pub(crate) fn get_mut(&mut self, slot: &u64) -> Option<&mut GraphicsValueRoot> {
        match &mut self.backing {
            Backing::Ordinary(roots) => roots.get_mut(slot),
            Backing::Managed(roots) => roots.get_mut(slot),
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&u64, &GraphicsValueRoot)> {
        let (ordinary, managed) = match &self.backing {
            Backing::Ordinary(roots) => (Some(roots.iter()), None),
            Backing::Managed(roots) => (None, Some(roots.iter())),
        };
        ordinary
            .into_iter()
            .flatten()
            .chain(managed.into_iter().flatten())
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &u64> {
        self.iter().map(|(key, _)| key)
    }

    #[cfg(test)]
    pub(crate) fn values(&self) -> impl Iterator<Item = &GraphicsValueRoot> {
        self.iter().map(|(_, value)| value)
    }

    pub(crate) fn remove(&mut self, slot: &u64) -> Option<GraphicsValueRoot> {
        let removed = match &mut self.backing {
            Backing::Ordinary(roots) => roots.remove(slot),
            Backing::Managed(roots) => roots.remove(slot),
        };
        if matches!(&self.backing, Backing::Managed(roots) if roots.is_empty()) {
            // Only empty management metadata retires here. The caller will
            // release the removed Value after the root-map borrow ends.
            *self = Self::default();
        }
        removed
    }

    pub(crate) fn take_revoked_ordinary(&mut self) -> Vec<GraphicsValueRoot> {
        let dead = |_: &u64, root: &mut GraphicsValueRoot| !root.live.load(Ordering::Acquire);
        let retired = match &mut self.backing {
            Backing::Ordinary(roots) => roots.extract_if(dead).map(|(_, root)| root).collect(),
            Backing::Managed(roots) => roots.extract_if(dead).map(|(_, root)| root).collect(),
        };
        if matches!(&self.backing, Backing::Managed(roots) if roots.is_empty()) {
            *self = Self::default();
        }
        retired
    }

    pub(crate) fn insert_ordinary(
        &mut self,
        slot: u64,
        root: GraphicsValueRoot,
    ) -> Option<GraphicsValueRoot> {
        if matches!(self.backing, Backing::Managed(_)) {
            // An ordinary operation may move the existing roots without
            // keeping an expired operation permit on its root table.
            let Backing::Managed(mut roots) = std::mem::take(&mut *self).backing else {
                unreachable!()
            };
            self.backing = Backing::Ordinary(roots.drain().collect());
        }
        let Backing::Ordinary(roots) = &mut self.backing else {
            unreachable!()
        };
        roots.insert(slot, root)
    }

    pub(super) fn prepare_managed_insert(
        runtime: &RuntimeContext,
        captured: &CapturedHostAllocation,
    ) -> Result<PreparedGraphicsRootInsert, HostAllocationError> {
        let needed_capacity = {
            let roots = runtime.state().graphics_values.borrow();
            let needed = roots
                .len()
                .checked_add(1)
                .ok_or(HostAllocationError::Overflow)?;
            match &roots.backing {
                Backing::Managed(old) if old.capacity() >= needed => None,
                _ => Some(needed),
            }
        };
        let replacement = if let Some(capacity) = needed_capacity {
            let bytes = FrameCollectionGate::retained_bytes()?
                .checked_add(frame_hash_table_retained_bytes::<u64, GraphicsValueRoot>(
                    capacity,
                )?)
                .ok_or(HostAllocationError::Overflow)?;
            let receipt = captured
                .admit(runtime, HostAllocationPlan::new(0, bytes)?)?
                .ok_or(HostAllocationError::StaleAuthority)?;
            let gate = FrameCollectionGate::prepare(runtime, &receipt)?;
            let permit = gate.install(runtime, &receipt)?;
            let mut roots = AdmittedRoots::with_hasher_in(RandomState::new(), gate.allocator());
            let reserved = roots.try_reserve(capacity);
            drop(permit);
            receipt.checkpoint(runtime)?;
            reserved.map_err(|_| {
                HostAllocationError::Numeric(
                    runmat_value::ExactHostNumericAllocationError::AllocationFailed,
                )
            })?;
            Some(roots)
        } else {
            None
        };
        Ok(PreparedGraphicsRootInsert { replacement })
    }
}

impl PreparedGraphicsRootInsert {
    /// The caller authenticates its original session and effect authority
    /// before this action. Table growth between prepare and commit fails
    /// before either owner is changed.
    pub(super) fn commit(
        self,
        roots: &mut GraphicsRootStore,
        slot: u64,
        root: GraphicsValueRoot,
    ) -> Result<(), GraphicsValueRoot> {
        let Some(needed) = roots.len().checked_add(1) else {
            return Err(root);
        };
        if roots.get(&slot).is_some() {
            return Err(root);
        }
        if let Some(mut replacement) = self.replacement {
            if replacement.capacity() < needed {
                return Err(root);
            }
            match &mut roots.backing {
                Backing::Ordinary(old) => {
                    for (slot, root) in old.drain() {
                        replacement.insert(slot, root);
                    }
                }
                Backing::Managed(old) => {
                    for (slot, root) in old.drain() {
                        replacement.insert(slot, root);
                    }
                }
            }
            replacement.insert(slot, root);
            roots.backing = Backing::Managed(replacement);
            return Ok(());
        }
        let Backing::Managed(old) = &mut roots.backing else {
            return Err(root);
        };
        if old.capacity() < needed {
            return Err(root);
        }
        old.insert(slot, root);
        Ok(())
    }
}
