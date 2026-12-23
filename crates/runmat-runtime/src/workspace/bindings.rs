//! Active global aliases of one execution frame.
//!
//! The VM and native executor share this authority with their dynamic-workspace
//! adapter. A detached snapshot is used only when transferring a frame across
//! execution engines; it must not become a second mutable alias store.

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FrameGlobalBinding {
    Named(String),
    LegacySlot(usize),
}

/// Exact session destination of one live workspace-global binding. The
/// workspace spelling is a separate key; a named target may differ from it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GlobalBindingTarget {
    Named(crate::workspace::WorkspaceName),
    LegacySlot(usize),
}

impl GlobalBindingTarget {
    pub(crate) fn additional_retained_bytes(
        &self,
    ) -> Result<u64, crate::context::host_allocation::HostAllocationError> {
        use crate::context::host_allocation::{HostAllocationError, HostAllocationPlan};
        match self {
            Self::Named(name) if !name.has_retained_claim() => {
                let bytes = u64::try_from(crate::workspace::WorkspaceName::requested_bytes(
                    name.as_str(),
                )?)
                .map_err(|_| HostAllocationError::Overflow)?;
                HostAllocationPlan::retained_exact_output_bytes(bytes, 1)
            }
            _ => Ok(0),
        }
    }

    pub(crate) fn prepare_retained(
        &self,
        permit: &dyn runmat_value::ExactHostAllocationPermit,
    ) -> Result<Self, runmat_value::ExactHostNumericAllocationError> {
        match self {
            Self::Named(name) if !name.has_retained_claim() => Ok(Self::Named(
                crate::workspace::WorkspaceName::prepare(name.as_str(), permit)?,
            )),
            _ => Ok(self.clone()),
        }
    }
}

mod owner;
pub use owner::{
    FrameGlobalBindings, FrameGlobalBindingsRetirement, PreparedAliasBinding,
    PreparedAliasReplacement, PreparedAliasReplacementRetirement,
};

#[cfg(test)]
mod tests;
