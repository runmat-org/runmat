//! Optional streaming capability on the existing filesystem provider.
use crate::FileHandle;
use async_trait::async_trait;
pub use runmat_workspace_contracts::streaming::*;
use runmat_workspace_contracts::WorkspacePublicationOutcome;
use std::io;

/// Recheck the caller's original cancellation or lease between chunks and
/// before completing a staged operation.
pub type WorkspaceTransferCheckpoint<'a> = &'a mut dyn FnMut() -> io::Result<()>;

#[async_trait(?Send)]
pub trait WorkspaceTransfer: Send + Sync {
    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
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
    ) -> io::Result<WorkspacePublicationAppendAck>;

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
    ) -> io::Result<WorkspacePublicationAppendAck>;

    /// An ambiguous response is resolved with lookup of the original request.
    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
    ) -> io::Result<WorkspacePublicationOutcome>;

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
    ) -> io::Result<Option<WorkspacePublicationOutcome>>;
}
