//! One admitted executor write, composed from neutral workspace owners.
//!
//! Collection growth and GC-root admission remain separate publication
//! stages; this borrowed alias path never certifies an unsupported Value.

use runmat_value::{ExactHostAllocationPermit, ExactHostNumericAllocationError, Value};

use crate::workspace::retained::{
    is_allocation_free_workspace_alias, WorkspaceName, WorkspaceRetainedValue,
};
use crate::workspace::WorkspaceSlotReadLease;

/// An admitted name/value alias. This is deliberately not a collection-slot
/// permit and does not authorize insertion into projection/delta/origin maps.
#[derive(Clone, Debug)]
pub(crate) struct PreparedWorkspaceWrite {
    slot: usize,
    name: WorkspaceName,
    value: WorkspaceRetainedValue,
}

impl PreparedWorkspaceWrite {
    pub(crate) const fn retained_claim_count() -> usize {
        2
    }

    /// A retained source already owns its Value header and roots. This write
    /// allocates only a new admitted name; no second Value owner is minted.
    pub(crate) fn retained_generation_bytes(
        name: &str,
        source: &WorkspaceSlotReadLease,
    ) -> Result<Option<u64>, crate::context::host_allocation::HostAllocationError> {
        if !source.shared_generation().has_retained_claim() {
            return Ok(None);
        }
        let raw = WorkspaceName::requested_bytes(name)?;
        crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(raw)
                .map_err(|_| crate::context::host_allocation::HostAllocationError::Overflow)?,
            1,
        )
        .map(Some)
    }

    pub(crate) fn prepare_retained(
        slot: usize,
        name: &str,
        source: WorkspaceSlotReadLease,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<Option<Self>, ExactHostNumericAllocationError> {
        let generation = source.shared_generation();
        if !generation.has_retained_claim() {
            return Ok(None);
        }
        let roots = source.shared_roots();
        let name = WorkspaceName::prepare(name, permit)?;
        Ok(Some(Self {
            slot,
            name,
            value: WorkspaceRetainedValue::from_shared_generation(generation, roots),
        }))
    }

    /// Exact backing bytes excluding the two permit claim controls.
    pub(crate) fn requested_bytes(
        name: &str,
        value: &Value,
    ) -> Result<Option<usize>, ExactHostNumericAllocationError> {
        if !is_allocation_free_workspace_alias(value) {
            return Ok(None);
        }
        WorkspaceName::requested_bytes(name)?
            .checked_add(WorkspaceRetainedValue::requested_bytes())
            .map(Some)
            .ok_or(ExactHostNumericAllocationError::LayoutOverflow)
    }

    pub(super) fn retained_bytes(
        name: &str,
        value: &Value,
    ) -> Result<Option<u64>, crate::context::host_allocation::HostAllocationError> {
        let Some(raw) = Self::requested_bytes(name, value)? else {
            return Ok(None);
        };
        crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(raw)
                .map_err(|_| crate::context::host_allocation::HostAllocationError::Overflow)?,
            Self::retained_claim_count(),
        )
        .map(Some)
    }

    pub(crate) fn prepare(
        slot: usize,
        name: &str,
        value: &Value,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<Option<Self>, ExactHostNumericAllocationError> {
        if !is_allocation_free_workspace_alias(value) {
            return Ok(None);
        }
        let name = WorkspaceName::prepare(name, permit)?;
        let value = WorkspaceRetainedValue::prepare(value, permit)?
            .expect("value eligibility was checked before admission");
        Ok(Some(Self { slot, name, value }))
    }

    pub(crate) fn slot(&self) -> usize {
        self.slot
    }

    pub(crate) fn name(&self) -> &WorkspaceName {
        &self.name
    }

    pub(crate) fn value(&self) -> &WorkspaceRetainedValue {
        &self.value
    }

    pub(crate) fn into_parts(self) -> (usize, WorkspaceName, WorkspaceRetainedValue) {
        (self.slot, self.name, self.value)
    }
}

#[cfg(test)]
mod tests;
