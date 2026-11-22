//! Optional streaming capability on the existing filesystem provider.
use crate::workspace_access::SealedWorkspaceCommitKey;
use crate::FileHandle;
use async_trait::async_trait;
pub use runmat_workspace_contracts::streaming::*;
use runmat_workspace_contracts::WorkspacePublicationOutcome;
use std::io;

/// Recheck the caller's original cancellation or lease between chunks and
/// before completing a staged operation.
pub type WorkspaceTransferCheckpoint<'a> = &'a mut dyn FnMut() -> io::Result<()>;

/// One admitted workspace selection on its original provider. Remote
/// operations use the wire scope selected by the host, while any local
/// staging tree retains the original logical scope.
pub struct WorkspaceTransferAccess<'a> {
    pub(crate) transfer: &'a dyn WorkspaceTransfer,
    pub(crate) logical: WorkspaceTransferScope,
    pub(crate) wire: WorkspaceTransferScope,
    writable: bool,
    #[cfg(target_arch = "wasm32")]
    pub(crate) transaction_scratch: Option<&'a crate::js::JsWorkspaceScratch>,
}

impl<'a> WorkspaceTransferAccess<'a> {
    /// Construct after the host has authorized the logical root and selected
    /// its corresponding scoped root on the same project authority.
    pub fn new(
        transfer: &'a dyn WorkspaceTransfer,
        logical: WorkspaceTransferScope,
        wire: WorkspaceTransferScope,
        writable: bool,
    ) -> io::Result<Self> {
        validate_scope(&logical)?;
        validate_scope(&wire)?;
        // Exclusions and entries are relative. A mounted subtree changes
        // the absolute root only, never the semantics of any relative path.
        if wire.excluded_subtrees != logical.excluded_subtrees {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "workspace exclusions changed across the mount",
            ));
        }
        Ok(Self::validated(transfer, logical, wire, writable))
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn excluding_reserved_roots(
        transfer: &'a dyn WorkspaceTransfer,
        logical: WorkspaceTransferScope,
        reserved: &[String],
        writable: bool,
    ) -> io::Result<Self> {
        validate_scope(&logical)?;
        let mut wire = logical.clone();
        for root in reserved {
            if root == &logical.root || relative_under(&logical.root, root).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "workspace root is reserved by its filesystem provider",
                ));
            }
            if let Some(relative) = relative_under(root, &logical.root) {
                if !wire.excludes(relative) {
                    wire.excluded_subtrees.push(relative.to_owned());
                }
            }
        }
        validate_scope(&wire)?;
        Ok(Self::validated(transfer, logical, wire, writable))
    }

    fn validated(
        transfer: &'a dyn WorkspaceTransfer,
        logical: WorkspaceTransferScope,
        wire: WorkspaceTransferScope,
        writable: bool,
    ) -> Self {
        Self {
            transfer,
            logical,
            wire,
            writable,
            #[cfg(target_arch = "wasm32")]
            transaction_scratch: None,
        }
    }

    pub(crate) fn matches(&self, scope: &WorkspaceTransferScope, writable: bool) -> bool {
        self.logical == *scope && self.writable == writable
    }
}

#[cfg(target_arch = "wasm32")]
fn relative_under<'a>(path: &'a str, ancestor: &str) -> Option<&'a str> {
    if ancestor == "/" {
        path.strip_prefix('/')
    } else {
        path.strip_prefix(ancestor)?.strip_prefix('/')
    }
}

pub(crate) fn validate_scope(scope: &WorkspaceTransferScope) -> io::Result<()> {
    scope
        .validate()
        .map_err(|error| io::Error::new(io::ErrorKind::PermissionDenied, error))
}

#[async_trait(?Send)]
pub trait WorkspaceTransfer: Send + Sync {
    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceManifestOutcome>;

    /// Write the verified version to a caller-owned staging handle. Discard
    /// the handle on any failure; a prefix may already have been copied.
    async fn read_file(
        &self,
        request: &WorkspaceContentReadRequest,
        expected: WorkspaceContentIdentity,
        destination: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()>;

    /// Stream the selected input without publishing or changing a visible path.
    async fn stage_file(
        &self,
        expected: WorkspaceContentIdentity,
        source: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StagedWorkspaceContent>;

    async fn start_publication(
        &self,
        request: &WorkspacePublicationStart,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck>;

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck>;

    /// An ambiguous response is resolved with lookup of the original request.
    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome>;

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>>;

    /// Obtain the current writable installation/project/writer from the
    /// selected host before staging an explicitly recoverable publication.
    async fn prepare_workspace_seal(
        &self,
        _checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceDraftAuthority> {
        Err(seals_unavailable())
    }

    /// Retain this original, complete key. The selected host must independently
    /// authorize the sealed identity; this is neither Finish nor a restage.
    async fn retain_workspace_seal(
        &self,
        _key: &SealedWorkspaceCommitKey,
        _checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        Err(seals_unavailable())
    }

    /// Check whether this known seal was retained. True does not establish
    /// that Finish committed; false is not evidence of rollback.
    async fn confirm_workspace_seal(
        &self,
        _key: &SealedWorkspaceCommitKey,
        _checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<bool> {
        Err(seals_unavailable())
    }

    /// Scoped draft recovery is optional and cannot be emulated with reads
    /// or edits through the legacy publication path.
    async fn publication_attempt(
        &self,
        _action: WorkspacePublicationAttemptAction,
        _request: &WorkspacePublicationAttempt,
        _checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAttemptStatus> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "workspace draft attempt authority is unavailable",
        ))
    }
}

pub(crate) fn seals_unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "workspace seal authority is unavailable",
    )
}
