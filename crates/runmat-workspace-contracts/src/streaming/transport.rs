//! Project-scoped control messages for the immutable file data plane.
use super::{
    validate_relative_path, validate_token, WorkspaceContentIdentity, WorkspaceRevision,
    WorkspaceTransferError, WorkspaceTransferScope,
};
use serde::{Deserialize, Serialize};

/// Maximum physical buffer for one client upload chunk (not a file limit).
pub const MAX_WORKSPACE_CONTENT_CHUNK_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentReadRequest {
    pub selection: WorkspaceTransferScope,
    pub revision: WorkspaceRevision,
    pub path: String,
    pub version: String,
}

impl WorkspaceContentReadRequest {
    pub fn validate(&self) -> Result<(), WorkspaceTransferError> {
        self.selection.validate()?;
        validate_relative_path(&self.path)?;
        if self.selection.excludes(&self.path) {
            return Err(WorkspaceTransferError::Path);
        }
        validate_token(&self.version)
    }
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentReadGrant {
    /// Optional only when the authorized immutable content has zero bytes.
    pub download_url: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadStart {
    pub content: WorkspaceContentIdentity,
    pub max_chunk_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadSession {
    pub session_id: String,
    pub chunk_size_bytes: u32,
}

impl WorkspaceContentUploadSession {
    pub fn validate(
        &self,
        request: WorkspaceContentUploadStart,
    ) -> Result<(), WorkspaceTransferError> {
        validate_token(&self.session_id)?;
        if self.chunk_size_bytes == 0
            || self.chunk_size_bytes > request.max_chunk_bytes
            || self.chunk_size_bytes as usize > MAX_WORKSPACE_CONTENT_CHUNK_BYTES
        {
            return Err(WorkspaceTransferError::Size);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadChunk {
    pub session_id: String,
    #[serde(with = "runmat_types::wire_integer")]
    pub index: u64,
    #[serde(with = "runmat_types::wire_integer")]
    pub offset: u64,
    pub content: WorkspaceContentIdentity,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadHeader {
    pub name: String,
    pub value: String,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadTarget {
    #[serde(with = "runmat_types::wire_integer")]
    pub index: u64,
    /// One signed PUT target. No project authentication accompanies the PUT.
    pub upload_url: String,
    pub headers: Vec<WorkspaceContentUploadHeader>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadComplete {
    pub session_id: String,
    #[serde(with = "runmat_types::wire_integer")]
    pub chunk_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentUploadAbort {
    pub session_id: String,
}
