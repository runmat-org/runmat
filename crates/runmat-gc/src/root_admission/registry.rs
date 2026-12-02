use super::allocator::{empty_map, table_layout, RegistryAllocator, RootMap};
use super::RootAdmissionError;
use crate::{GcError, GcHandle, ROOT_ADMISSION};

pub(crate) struct RootRegistry {
    map: Option<RootMap<GcHandle, usize>>,
    revision: u64,
    exhausted: bool,
}

/// Opaque retired backing returned to the GC owner for destruction after its
/// registry and admission locks have been released.
pub(crate) struct RetiredRootRegistry {
    _map: RootMap<GcHandle, usize>,
}

impl RootRegistry {
    pub(crate) fn new() -> Self {
        Self {
            map: None,
            revision: 0,
            exhausted: false,
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.map.as_ref().map_or(0, |map| map.len())
    }
    pub(crate) fn capacity(&self) -> usize {
        self.map.as_ref().map_or(0, |map| map.capacity())
    }
    pub(crate) fn keys(&self) -> impl Iterator<Item = &GcHandle> {
        self.map.iter().flat_map(|map| map.keys())
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&GcHandle, &usize)> {
        self.map.iter().flat_map(|map| map.iter())
    }
    #[cfg(test)]
    pub(crate) fn contains_key(&self, handle: &GcHandle) -> bool {
        self.map
            .as_ref()
            .is_some_and(|map| map.contains_key(handle))
    }
    #[cfg(test)]
    pub(crate) fn get(&self, handle: &GcHandle) -> Option<&usize> {
        self.map.as_ref().and_then(|map| map.get(handle))
    }
    pub(crate) fn clear(&mut self) -> Option<RetiredRootRegistry> {
        let retired = self.map.take();
        self.advance_revision();
        retired.map(|map| RetiredRootRegistry { _map: map })
    }
    pub(super) fn plan_revision(&self) -> Result<u64, RootAdmissionError> {
        (!self.exhausted)
            .then_some(self.revision)
            .ok_or(RootAdmissionError::RevisionExhausted)
    }
    /// A plan made at `revision` still publishes when the registry has not
    /// changed since, or when it changed but the planned table still holds
    /// every new handle: the current table without growth when the plan has
    /// no replacement (`replacement_capacity` None), else the replacement.
    /// Roots added or released on other threads between plan and publish
    /// then do not fail this admission.
    pub(super) fn validate_plan(
        &self,
        revision: u64,
        handles: &[GcHandle],
        replacement_capacity: Option<usize>,
    ) -> Result<(), RootAdmissionError> {
        if self.exhausted {
            return Err(RootAdmissionError::RevisionExhausted);
        }
        if self.revision != revision {
            let new_handles = handles
                .iter()
                .filter(|handle| {
                    self.map
                        .as_ref()
                        .is_none_or(|map| !map.contains_key(*handle))
                })
                .count();
            let needed = self
                .len()
                .checked_add(new_handles)
                .ok_or(RootAdmissionError::CountOverflow)?;
            let fits = match replacement_capacity {
                Some(capacity) => needed <= capacity,
                None => self.map.is_some() && needed <= self.capacity(),
            };
            if !fits {
                return Err(RootAdmissionError::StalePlan);
            }
        }
        self.revision
            .checked_add(1)
            .ok_or(RootAdmissionError::RevisionExhausted)
            .map(|_| ())
    }
    pub(super) fn validate_increment(&self, handle: GcHandle) -> Result<(), RootAdmissionError> {
        self.map
            .as_ref()
            .and_then(|map| map.get(&handle))
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or(RootAdmissionError::RegistrationCountOverflow)
            .map(|_| ())
    }
    pub(super) fn commit_prepared(
        &mut self,
        handles: &[GcHandle],
        replacement: Option<RootMap<GcHandle, usize>>,
    ) -> Option<RootMap<GcHandle, usize>> {
        let retired = if let Some(map) = replacement {
            self.map.replace(map)
        } else {
            for handle in handles {
                increment_map(
                    self.map
                        .as_mut()
                        .expect("nonempty prepared roots have a map"),
                    *handle,
                )
                .expect("prepared root increments were validated before publication");
            }
            None
        };
        self.advance_revision();
        retired
    }
    pub(crate) fn add_unbounded(
        &mut self,
        handle: GcHandle,
    ) -> crate::Result<Option<RetiredRootRegistry>> {
        self.validate_increment(handle).map_err(root_error)?;
        let mut retired = None;
        if self.len() == self.capacity()
            && !self
                .map
                .as_ref()
                .is_some_and(|map| map.contains_key(&handle))
        {
            let target = self
                .len()
                .checked_add(1)
                .ok_or_else(|| root_error(RootAdmissionError::CountOverflow))?;
            let layout = table_layout::<GcHandle, usize>(target)
                .map_err(|_| root_error(RootAdmissionError::LayoutOverflow))?;
            let mut replacement = empty_map(target, RegistryAllocator::unbounded(layout))
                .map_err(|_| root_error(RootAdmissionError::AllocationFailed))?;
            for (old, count) in self.iter() {
                replacement.insert(*old, *count);
            }
            retired = self.map.replace(replacement);
        }
        increment_map(
            self.map
                .as_mut()
                .expect("unbounded root admission prepared a map"),
            handle,
        )
        .map_err(root_error)?;
        self.advance_revision();
        Ok(retired.map(|map| RetiredRootRegistry { _map: map }))
    }
    /// Publish a deduplicated batch under the caller's admission and registry
    /// locks. All fallible checks and replacement preparation precede mutation.
    pub(super) fn commit_unbounded(
        &mut self,
        handles: &[GcHandle],
    ) -> Result<Option<RootMap<GcHandle, usize>>, RootAdmissionError> {
        self.validate_plan(self.plan_revision()?, handles, None)?;
        let mut target = self.len();
        for handle in handles {
            self.validate_increment(*handle)?;
            if !self
                .map
                .as_ref()
                .is_some_and(|map| map.contains_key(handle))
            {
                target = target
                    .checked_add(1)
                    .ok_or(RootAdmissionError::CountOverflow)?;
            }
        }
        let replacement = if target > self.capacity() {
            let layout = table_layout::<GcHandle, usize>(target)
                .map_err(|_| RootAdmissionError::LayoutOverflow)?;
            let mut map = empty_map(target, RegistryAllocator::unbounded(layout))
                .map_err(|_| RootAdmissionError::AllocationFailed)?;
            for (handle, count) in self.iter() {
                map.insert(*handle, *count);
            }
            for handle in handles {
                increment_map(&mut map, *handle)?;
            }
            Some(map)
        } else {
            None
        };
        Ok(self.commit_prepared(handles, replacement))
    }
    pub(crate) fn remove(&mut self, handle: GcHandle) -> Option<RetiredRootRegistry> {
        match self.map.as_mut().and_then(|map| map.get_mut(&handle)) {
            Some(count) if *count > 1 => *count -= 1,
            Some(_) => {
                self.map
                    .as_mut()
                    .expect("located root has a map")
                    .remove(&handle);
            }
            None => {}
        }
        self.advance_revision();
        // No replacement allocation is needed on release. Keep a nonempty
        // generation intact, and retire an empty generation with its actual
        // allocator claim after the caller releases the GC locks.
        if self.map.as_ref().is_some_and(|map| map.is_empty()) {
            self.map.take().map(|map| RetiredRootRegistry { _map: map })
        } else {
            None
        }
    }
    fn advance_revision(&mut self) {
        match self.revision.checked_add(1) {
            Some(next) => self.revision = next,
            None => self.exhausted = true,
        }
    }
}

impl crate::GarbageCollector {
    pub(super) fn remove_root_batch(&self, handles: &[GcHandle]) {
        let retired = {
            let _admission = ROOT_ADMISSION.write();
            let mut registry = self.root_ptrs.lock();
            let mut retired = None;
            for handle in handles {
                if let Some(map) = registry.remove(*handle) {
                    retired = Some(map);
                }
            }
            retired
        };
        drop(retired);
        for handle in handles {
            crate::root_retirement::notify(crate::RootRetirement::Explicit(*handle));
        }
    }
}

pub(super) fn increment_map(
    map: &mut RootMap<GcHandle, usize>,
    handle: GcHandle,
) -> Result<(), RootAdmissionError> {
    let count = map.entry(handle).or_insert(0);
    *count = count
        .checked_add(1)
        .ok_or(RootAdmissionError::RegistrationCountOverflow)?;
    Ok(())
}
fn root_error(error: RootAdmissionError) -> GcError {
    GcError::RootRegistrationFailed(error.to_string())
}
