//! Provider-independent contracts shared by runtime hosts and project authorities.
pub use runmat_workspace_contracts::{
    budget_exceeded, platform_ceiling_bytes, publication_digest, WorkspaceBudget,
    WorkspaceBudgetError, WorkspaceBudgetExceeded, WorkspaceCaptureRequest, WorkspaceEdit,
    WorkspaceFile, WorkspacePublicationId, WorkspacePublicationOutcome,
    WorkspacePublicationReceipt, WorkspacePublicationRequest, WorkspaceRevision, WorkspaceSnapshot,
};

pub mod streaming;

/// The original streamed finalization is still unsettled. A fresh submission
/// is not a safe retry. The transcript identity contains no path or authority.
#[derive(Debug)]
pub struct UnverifiedWorkspaceCommit {
    pub finish: streaming::WorkspacePublicationFinish,
}

impl std::fmt::Display for UnverifiedWorkspaceCommit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("workspace commit could not be verified")
    }
}

impl std::error::Error for UnverifiedWorkspaceCommit {}

pub fn unverified_commit(error: &std::io::Error) -> Option<&UnverifiedWorkspaceCommit> {
    error.get_ref()?.downcast_ref()
}

/// Original native journal receipt of a visible commit whose durability participating access
/// could not confirm. Its presence is neither successful recovery nor rejection.
pub fn indeterminate_receipt(error: &std::io::Error) -> Option<&WorkspacePublicationReceipt> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::workspace_native::journal_receipt(error)
    }
    #[cfg(target_arch = "wasm32")]
    {
        // Browser providers report publication outcomes through the portable
        // contract; they cannot attach a native journal receipt to an I/O error.
        let _ = error;
        None
    }
}
