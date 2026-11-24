//! The byte and entry limits of one workspace transaction (capture, publication,
//! journal recovery), derived from the resources the run was admitted with.
//!
//! A budget has one constructor, [`WorkspaceBudget::admitted`]: the run's admitted
//! memory plus scratch bytes, lowered to what this platform can address. There is
//! no default budget. Hosts build it when they admit a run and hand it to every
//! local transaction of that run; Desktop and the SDK receive it from the runtime
//! with the run's admission.
use crate::{streaming::MAX_WORKSPACE_TRANSFER_PATH_BYTES, WorkspaceEdit};
use serde::{Deserialize, Serialize};

/// Resident bytes one workspace entry costs beyond its contents: its path
/// (bounded by [`MAX_WORKSPACE_TRANSFER_PATH_BYTES`]) plus the fixed record of
/// size, kind and digest. The entry limit is the byte limit divided by this cost.
pub const WORKSPACE_ENTRY_RESIDENT_BYTES: u64 = MAX_WORKSPACE_TRANSFER_PATH_BYTES as u64 + 64;

/// Byte and entry limits of one workspace transaction of one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "WorkspaceBudgetWire", into = "WorkspaceBudgetWire")]
pub struct WorkspaceBudget {
    max_bytes: u64,
    max_entries: u64,
}

/// Wire form of [`WorkspaceBudget`]; deserialization rederives nothing but
/// refuses an empty or over-platform budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceBudgetWire {
    #[serde(with = "runmat_types::wire_integer")]
    pub max_bytes: u64,
    #[serde(with = "runmat_types::wire_integer")]
    pub max_entries: u64,
}

/// A budget could not be formed from the run's admission.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WorkspaceBudgetError {
    #[error("The run was admitted with no memory or scratch, so it has no workspace budget. Request memory for the run before it reads or writes its workspace.")]
    Empty,
    #[error("A workspace budget of {max_bytes} bytes and {max_entries} entries exceeds this platform's ceiling of {ceiling_bytes} bytes.")]
    AbovePlatform {
        max_bytes: u64,
        max_entries: u64,
        ceiling_bytes: u64,
    },
}

/// A workspace transaction needs more than its run's budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("This workspace transaction needs {required_bytes} bytes in {required_entries} entries, but the run's workspace budget is {max_bytes} bytes and {max_entries} entries (its admitted memory plus scratch, within this platform's address space). Request more memory or scratch for the run to move a larger workspace.")]
pub struct WorkspaceBudgetExceeded {
    pub required_bytes: u64,
    pub required_entries: u64,
    pub max_bytes: u64,
    pub max_entries: u64,
}

impl WorkspaceBudget {
    /// The budget of a run admitted `memory_bytes` of memory and `scratch_bytes`
    /// of scratch (`ResourceRequest::memory_bytes` plus `scratch_bytes`), lowered
    /// to [`platform_ceiling_bytes`].
    pub fn admitted(memory_bytes: u64, scratch_bytes: u64) -> Result<Self, WorkspaceBudgetError> {
        let admitted = memory_bytes.saturating_add(scratch_bytes);
        Self::within_platform(admitted.min(platform_ceiling_bytes()))
    }

    fn within_platform(max_bytes: u64) -> Result<Self, WorkspaceBudgetError> {
        let max_entries = max_bytes / WORKSPACE_ENTRY_RESIDENT_BYTES;
        if max_entries == 0 {
            return Err(WorkspaceBudgetError::Empty);
        }
        Ok(Self {
            max_bytes,
            max_entries,
        })
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    pub fn max_entries(&self) -> u64 {
        self.max_entries
    }

    /// The smaller of two budgets, for a transaction nested in another admission.
    pub fn min(self, other: Self) -> Self {
        Self {
            max_bytes: self.max_bytes.min(other.max_bytes),
            max_entries: self.max_entries.min(other.max_entries),
        }
    }

    /// Refuse a transaction of `bytes` content bytes in `entries` entries.
    pub fn check(&self, bytes: u64, entries: u64) -> Result<(), WorkspaceBudgetExceeded> {
        if bytes > self.max_bytes || entries > self.max_entries {
            return Err(WorkspaceBudgetExceeded {
                required_bytes: bytes,
                required_entries: entries,
                max_bytes: self.max_bytes,
                max_entries: self.max_entries,
            });
        }
        Ok(())
    }

    /// Refuse a publication whose written bytes or edit count exceed the budget.
    pub fn check_edits(&self, edits: &[WorkspaceEdit]) -> Result<(), WorkspaceBudgetExceeded> {
        let bytes = edits.iter().fold(0u64, |total, edit| {
            total.saturating_add(match edit {
                WorkspaceEdit::Write { bytes, .. } => bytes.len() as u64,
                _ => 0,
            })
        });
        self.check(bytes, edits.len() as u64)
    }

    /// Capture limits of this budget, as a capture request carries them.
    pub fn capture_files(&self) -> u32 {
        u32::try_from(self.max_entries).unwrap_or(u32::MAX)
    }
}

impl WorkspaceBudgetExceeded {
    pub fn into_io(self) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, self)
    }
}

impl From<WorkspaceBudgetError> for std::io::Error {
    fn from(error: WorkspaceBudgetError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, error)
    }
}

/// The budget carried by an I/O error, when a transaction exceeded it.
pub fn budget_exceeded(error: &std::io::Error) -> Option<&WorkspaceBudgetExceeded> {
    error.get_ref()?.downcast_ref()
}

/// Bytes one transaction can hold on this platform. A wasm32 instance addresses
/// 4 GiB; the memory the instance has already grown (its code, stack and the
/// runtime's own heap) is reserved. Native hosts address `usize`, within the
/// largest integer the JavaScript wire carries exactly.
pub fn platform_ceiling_bytes() -> u64 {
    #[cfg(target_arch = "wasm32")]
    {
        const WASM32_ADDRESS_SPACE_BYTES: u64 = 1 << 32;
        const WASM_PAGE_BYTES: u64 = 64 * 1024;
        let reserved = core::arch::wasm32::memory_size(0) as u64 * WASM_PAGE_BYTES;
        WASM32_ADDRESS_SPACE_BYTES.saturating_sub(reserved)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        (usize::MAX as u64).min(runmat_types::wire_integer::MAX_WIRE_INTEGER)
    }
}

impl TryFrom<WorkspaceBudgetWire> for WorkspaceBudget {
    type Error = WorkspaceBudgetError;
    fn try_from(wire: WorkspaceBudgetWire) -> Result<Self, Self::Error> {
        let ceiling_bytes = platform_ceiling_bytes();
        if wire.max_entries == 0 || wire.max_bytes == 0 {
            return Err(WorkspaceBudgetError::Empty);
        }
        if wire.max_bytes > ceiling_bytes || wire.max_entries > wire.max_bytes {
            return Err(WorkspaceBudgetError::AbovePlatform {
                max_bytes: wire.max_bytes,
                max_entries: wire.max_entries,
                ceiling_bytes,
            });
        }
        Ok(Self {
            max_bytes: wire.max_bytes,
            max_entries: wire.max_entries,
        })
    }
}

impl From<WorkspaceBudget> for WorkspaceBudgetWire {
    fn from(budget: WorkspaceBudget) -> Self {
        Self {
            max_bytes: budget.max_bytes,
            max_entries: budget.max_entries,
        }
    }
}

#[cfg(test)]
mod tests;
