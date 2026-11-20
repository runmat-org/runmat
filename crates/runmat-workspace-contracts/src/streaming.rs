//! Bounded, metadata-only steps for coherent remote workspace transfer.
//!
//! Reuse the provider's project authorization on every step. The authority
//! issues immutable read versions, continuation cursors and staged uploads.
//! Receiving a syntactically valid opaque token grants no authority.
use crate::{WorkspacePublicationId, WorkspaceRevision};
use serde::{Deserialize, Serialize};

/// Server response for the authenticated writer and its selected project.
/// The opaque digest is stable across sessions and contains no credentials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceDraftAuthority {
    pub project_id: String,
    pub identity: [u8; 32],
}
use sha2::{Digest, Sha256};

pub mod transport;
pub mod wire;
pub use transport::*;

// These bound one control message, never the workspace or publication.
pub const MAX_WORKSPACE_CONTROL_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_WORKSPACE_PAGE_ENTRIES: usize = 256;
pub const MAX_WORKSPACE_SCOPE_EXCLUSIONS: usize = 1024;
pub const MAX_WORKSPACE_TRANSFER_PATH_BYTES: usize = 1024;
pub const MAX_WORKSPACE_TRANSFER_TOKEN_BYTES: usize = 4096;
/// One Rust/JS host part. Independent of the storage multipart geometry.
pub const MAX_WORKSPACE_HOST_PART_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceTransferScope {
    /// Canonical absolute logical project path, using forward slashes.
    pub root: String,
    /// Canonical paths relative to root. Order is part of a publication's
    /// request identity; the provider may sort internally for its guard.
    pub excluded_subtrees: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceContentDigest(pub [u8; 32]);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceContentIdentity {
    #[serde(with = "runmat_types::wire_integer")]
    pub size: u64,
    pub sha256: WorkspaceContentDigest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceManifestEntry {
    pub path: String,
    /// Read reference to the exact captured content, including the accepted
    /// document frontier when collaboration owns the file.
    pub version: String,
    pub content: WorkspaceContentIdentity,
    pub readonly: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceManifestCursor {
    pub revision: WorkspaceRevision,
    /// Scoped by the provider to the project, actor, selection and revision.
    pub token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceManifestRequest {
    pub selection: WorkspaceTransferScope,
    pub cursor: Option<WorkspaceManifestCursor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceManifestPage {
    pub revision: WorkspaceRevision,
    /// Canonical relative paths strictly increase in UTF-8 byte order.
    pub entries: Vec<WorkspaceManifestEntry>,
    pub next: Option<WorkspaceManifestCursor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkspaceManifestOutcome {
    Page {
        page: WorkspaceManifestPage,
    },
    /// The authorized selection's root is absent. A writable client may
    /// stage edits from this revision; the root is created at commit only.
    MissingRoot {
        revision: WorkspaceRevision,
    },
    /// The provider can no longer serve the pinned inventory. Discard the
    /// incomplete capture; the current revision is not a replacement page.
    Conflict {
        current: WorkspaceRevision,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StagedWorkspaceContent {
    /// Provider-issued receipt for a fully verified upload with no visible
    /// workspace side effect. This is neither a URL nor a storage object key.
    pub stage_id: String,
    pub content: WorkspaceContentIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StagedWorkspaceEdit {
    Write {
        path: String,
        upload: StagedWorkspaceContent,
    },
    Remove {
        path: String,
    },
    Rename {
        from: String,
        to: String,
    },
}

/// Open an invisible publication. Until commit, each page and upload is
/// retryable staging state. An absent receipt does not establish the
/// publication's result. A repeated start with a different header is rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePublicationStart {
    pub id: WorkspacePublicationId,
    pub selection: WorkspaceTransferScope,
    pub expected_revision: WorkspaceRevision,
}

/// Identifies a saved draft before its upload-dependent finish key exists.
/// The authority is checked against the selected server, project and writer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePublicationAttempt {
    pub start: WorkspacePublicationStart,
    pub authority: [u8; 32],
    pub draft_digest: WorkspacePublicationDigest,
}

impl WorkspacePublicationAttempt {
    pub fn validate(&self) -> Result<(), WorkspaceTransferError> {
        if self.authority == [0; 32] || self.draft_digest.0 == [0; 32] {
            return Err(WorkspaceTransferError::Identity);
        }
        self.start.selection.validate()
    }
}

/// Only `Aborted` proves the original attempt can never finish. A sealed
/// or published attempt requires the separate, exact finish-key lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkspacePublicationAttemptStatus {
    /// The registered attempt is still eligible for abort. This does not
    /// attest to the presence or completeness of uploads or edit pages.
    Open,
    Aborted,
    Indeterminate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspacePublicationAttemptAction {
    Bind,
    Status,
    Abort,
}

/// Append one bounded page at the exact next offset. An exact replay returns
/// the original acknowledgement; reusing an offset for different edits or
/// leaving a gap is an error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePublicationAppend {
    pub id: WorkspacePublicationId,
    #[serde(with = "runmat_types::wire_integer")]
    pub start: u64,
    pub edits: Vec<StagedWorkspaceEdit>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePublicationAppendAck {
    #[serde(with = "runmat_types::wire_integer")]
    pub next: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspacePublicationDigest(pub [u8; 32]);

/// The action the provider may take under its durable staging lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspacePublicationPageAdmission {
    Append {
        acknowledgement: WorkspacePublicationAppendAck,
        page_digest: WorkspacePublicationDigest,
    },
    Replay(WorkspacePublicationAppendAck),
}

/// Finalize or look up exactly one completed edit transcript. Finalize must
/// recheck the revision, completed uploads (actor, project, size and SHA-256)
/// and current path policy before an atomic commit with the durable receipt.
/// Lookup must work after staging has expired, without re-opening any upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspacePublicationFinish {
    pub id: WorkspacePublicationId,
    #[serde(with = "runmat_types::wire_integer")]
    pub edit_count: u64,
    pub fingerprint: WorkspacePublicationDigest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WorkspaceTransferError {
    #[error("invalid canonical workspace path")]
    Path,
    #[error("invalid workspace transfer token")]
    Token,
    #[error("workspace transfer page exceeds its message limit")]
    PageLimit,
    #[error("workspace transfer belongs to a different revision or operation")]
    Identity,
    #[error("workspace transfer pages are out of order")]
    Order,
    #[error("workspace content size does not match its pinned identity")]
    Size,
    #[error("workspace content SHA-256 does not match its pinned identity")]
    Digest,
}

impl WorkspaceTransferScope {
    pub fn validate(&self) -> Result<(), WorkspaceTransferError> {
        if self.root != "/" {
            if self.root.len() > MAX_WORKSPACE_TRANSFER_PATH_BYTES {
                return Err(WorkspaceTransferError::Path);
            }
            validate_relative_path(
                self.root
                    .strip_prefix('/')
                    .ok_or(WorkspaceTransferError::Path)?,
            )?;
        }
        if self.excluded_subtrees.len() > MAX_WORKSPACE_SCOPE_EXCLUSIONS {
            return Err(WorkspaceTransferError::PageLimit);
        }
        self.excluded_subtrees
            .iter()
            .try_for_each(|path| validate_relative_path(path))
    }

    pub fn excludes(&self, path: &str) -> bool {
        self.excluded_subtrees.iter().any(|excluded| {
            path == excluded.as_str()
                || path
                    .strip_prefix(excluded.as_str())
                    .is_some_and(|tail| tail.starts_with('/'))
        })
    }

    /// A file cannot replace a directory needed to reach an excluded tree.
    pub fn permits_file_write(&self, path: &str) -> bool {
        !self.excludes(path)
            && !self.excluded_subtrees.iter().any(|excluded| {
                excluded
                    .strip_prefix(path)
                    .is_some_and(|tail| tail.starts_with('/'))
            })
    }
}

pub fn validate_relative_path(path: &str) -> Result<(), WorkspaceTransferError> {
    if path.len() > MAX_WORKSPACE_TRANSFER_PATH_BYTES
        || path.contains(['\\', ':'])
        || path.contains(char::is_control)
        || path
            .split('/')
            .any(|segment| matches!(segment, "" | "." | ".."))
        || path.as_bytes().windows(3).any(|part| {
            part[0] == b'%'
                && matches!(
                    (part[1], part[2].to_ascii_lowercase()),
                    (b'0', b'0') | (b'2', b'e' | b'f') | (b'5', b'c')
                )
        })
    {
        return Err(WorkspaceTransferError::Path);
    }
    Ok(())
}

fn validate_token(token: &str) -> Result<(), WorkspaceTransferError> {
    if token.is_empty()
        || token.len() > MAX_WORKSPACE_TRANSFER_TOKEN_BYTES
        || token.contains(char::is_control)
    {
        Err(WorkspaceTransferError::Token)
    } else {
        Ok(())
    }
}

impl WorkspaceManifestRequest {
    pub fn validate(&self) -> Result<(), WorkspaceTransferError> {
        self.selection.validate()?;
        if let Some(cursor) = &self.cursor {
            validate_token(&cursor.token)?;
        }
        Ok(())
    }
}

/// Checks one inventory in order while retaining only its current cursor
/// and final path. Process the page only after its acceptance succeeds.
pub struct WorkspaceManifestTraversal {
    request: WorkspaceManifestRequest,
    revision: Option<WorkspaceRevision>,
    last_path: Option<String>,
    complete: bool,
}

impl WorkspaceManifestTraversal {
    pub fn new(selection: WorkspaceTransferScope) -> Result<Self, WorkspaceTransferError> {
        selection.validate()?;
        Ok(Self {
            request: WorkspaceManifestRequest {
                selection,
                cursor: None,
            },
            revision: None,
            last_path: None,
            complete: false,
        })
    }

    pub fn request(&self) -> Option<&WorkspaceManifestRequest> {
        (!self.complete).then_some(&self.request)
    }

    /// Return the revision only after the final page has passed validation.
    pub fn completed_revision(&self) -> Option<WorkspaceRevision> {
        self.revision.filter(|_| self.complete)
    }

    pub fn accept(&mut self, page: &WorkspaceManifestPage) -> Result<(), WorkspaceTransferError> {
        if self.complete {
            return Err(WorkspaceTransferError::Order);
        }
        if self
            .revision
            .is_some_and(|revision| revision != page.revision)
        {
            return Err(WorkspaceTransferError::Identity);
        }
        if page.entries.len() > MAX_WORKSPACE_PAGE_ENTRIES {
            return Err(WorkspaceTransferError::PageLimit);
        }
        if let Some(next) = &page.next {
            validate_token(&next.token)?;
            if next.revision != page.revision {
                return Err(WorkspaceTransferError::Identity);
            }
            if page.entries.is_empty() || self.request.cursor.as_ref() == Some(next) {
                return Err(WorkspaceTransferError::Order);
            }
        } else if page.entries.is_empty() && self.request.cursor.is_some() {
            // A provider returning a cursor must already know there is more.
            return Err(WorkspaceTransferError::Order);
        }
        let mut prior = self.last_path.as_deref();
        for entry in &page.entries {
            validate_relative_path(&entry.path)?;
            validate_token(&entry.version)?;
            entry.content.validate()?;
            if self.request.selection.excludes(&entry.path) {
                return Err(WorkspaceTransferError::Path);
            }
            if prior.is_some_and(|previous| previous >= entry.path.as_str()) {
                return Err(WorkspaceTransferError::Order);
            }
            prior = Some(&entry.path);
        }
        self.revision = Some(page.revision);
        self.last_path = prior.map(str::to_owned);
        self.request.cursor = page.next.clone();
        self.complete = page.next.is_none();
        Ok(())
    }
}

impl WorkspaceContentIdentity {
    pub fn validate(self) -> Result<(), WorkspaceTransferError> {
        runmat_types::wire_integer::bounded(self.size).ok_or(WorkspaceTransferError::Size)?;
        Ok(())
    }
}

impl StagedWorkspaceContent {
    pub fn validate(&self) -> Result<(), WorkspaceTransferError> {
        validate_token(&self.stage_id)?;
        self.content.validate()
    }
}

/// Verify a stream incrementally before exposing its finalized file or
/// constructing a staged reference. Chunk size is controlled by the caller;
/// this accumulator never retains the content. An oversized chunk does not
/// advance the hash or counter.
pub struct WorkspaceContentVerifier {
    expected: WorkspaceContentIdentity,
    seen: u64,
    hash: Sha256,
}

impl WorkspaceContentVerifier {
    pub fn new(expected: WorkspaceContentIdentity) -> Self {
        Self {
            expected,
            seen: 0,
            hash: Sha256::new(),
        }
    }

    pub fn update(&mut self, bytes: &[u8]) -> Result<(), WorkspaceTransferError> {
        let count = u64::try_from(bytes.len()).map_err(|_| WorkspaceTransferError::Size)?;
        self.seen = self
            .seen
            .checked_add(count)
            .filter(|size| *size <= self.expected.size)
            .ok_or(WorkspaceTransferError::Size)?;
        self.hash.update(bytes);
        Ok(())
    }

    pub fn verify(self) -> Result<(), WorkspaceTransferError> {
        if self.seen != self.expected.size {
            return Err(WorkspaceTransferError::Size);
        }
        let observed = WorkspaceContentDigest(self.hash.finalize().into());
        if observed != self.expected.sha256 {
            return Err(WorkspaceTransferError::Digest);
        }
        Ok(())
    }
}

impl WorkspacePublicationAppend {
    pub fn validate(&self) -> Result<WorkspacePublicationAppendAck, WorkspaceTransferError> {
        if self.edits.is_empty() || self.edits.len() > MAX_WORKSPACE_PAGE_ENTRIES {
            return Err(WorkspaceTransferError::PageLimit);
        }
        let next = self
            .start
            .checked_add(self.edits.len() as u64)
            .and_then(runmat_types::wire_integer::bounded)
            .ok_or(WorkspaceTransferError::Order)?;
        self.edits
            .iter()
            .try_for_each(StagedWorkspaceEdit::validate)?;
        Ok(WorkspacePublicationAppendAck { next })
    }

    /// Store this small identity beside the accepted offset to authenticate
    /// exact page replays without rereading a staged object.
    pub fn page_digest(&self) -> Result<WorkspacePublicationDigest, WorkspaceTransferError> {
        let next = self.validate()?.next;
        Ok(self.validated_digest(next))
    }

    /// Classify a request against the existing stage. Supply the next offset
    /// and any accepted digest recorded at this exact (publication ID, start)
    /// key under the original project and actor.
    pub fn admit(
        &self,
        next: u64,
        recorded: Option<WorkspacePublicationDigest>,
    ) -> Result<WorkspacePublicationPageAdmission, WorkspaceTransferError> {
        let acknowledgement = self.validate()?;
        let page_digest = self.validated_digest(acknowledgement.next);
        match recorded {
            Some(digest) if self.start < next && acknowledgement.next <= next => {
                if page_digest == digest {
                    Ok(WorkspacePublicationPageAdmission::Replay(acknowledgement))
                } else {
                    Err(WorkspaceTransferError::Identity)
                }
            }
            None if self.start == next => Ok(WorkspacePublicationPageAdmission::Append {
                acknowledgement,
                page_digest,
            }),
            _ => Err(WorkspaceTransferError::Order),
        }
    }

    fn validated_digest(&self, next: u64) -> WorkspacePublicationDigest {
        let mut hash = Sha256::new();
        hash.update(b"runmat-workspace-edit-page-v1\0");
        hash.update(self.id.0);
        hash.update(self.start.to_be_bytes());
        hash.update(next.to_be_bytes());
        self.edits
            .iter()
            .for_each(|edit| edit.update_hash(&mut hash));
        WorkspacePublicationDigest(hash.finalize().into())
    }
}

impl StagedWorkspaceEdit {
    fn validate(&self) -> Result<(), WorkspaceTransferError> {
        match self {
            Self::Write { path, upload } => {
                validate_relative_path(path)?;
                upload.validate()
            }
            Self::Remove { path } => validate_relative_path(path),
            Self::Rename { from, to } => {
                validate_relative_path(from)?;
                validate_relative_path(to)
            }
        }
    }

    fn respects_exclusions(&self, selection: &WorkspaceTransferScope) -> bool {
        match self {
            Self::Write { path, .. } => selection.permits_file_write(path),
            Self::Remove { path } => !selection.excludes(path),
            Self::Rename { from, to } => {
                !selection.excludes(from) && selection.permits_file_write(to)
            }
        }
    }

    fn update_hash(&self, hash: &mut Sha256) {
        match self {
            Self::Write { path, upload } => {
                hash.update([1]);
                hash_string(hash, path);
                hash_string(hash, &upload.stage_id);
                hash.update(upload.content.size.to_be_bytes());
                hash.update(upload.content.sha256.0);
            }
            Self::Remove { path } => {
                hash.update([2]);
                hash_string(hash, path);
            }
            Self::Rename { from, to } => {
                hash.update([3]);
                hash_string(hash, from);
                hash_string(hash, to);
            }
        }
    }
}

/// Exact idempotency identity of a staged publication, independent of page
/// boundaries. The authority should recompute it from durable ordered edit
/// rows inside its publication transaction rather than trust a client hash.
pub struct WorkspacePublicationTranscript<'a> {
    selection: &'a WorkspaceTransferScope,
    id: WorkspacePublicationId,
    count: u64,
    hash: Sha256,
}

impl<'a> WorkspacePublicationTranscript<'a> {
    pub fn new(start: &'a WorkspacePublicationStart) -> Result<Self, WorkspaceTransferError> {
        start.selection.validate()?;
        let mut hash = Sha256::new();
        hash.update(b"runmat-workspace-publication-v2\0");
        hash.update(start.id.0);
        hash_string(&mut hash, &start.selection.root);
        hash.update((start.selection.excluded_subtrees.len() as u64).to_be_bytes());
        for excluded in &start.selection.excluded_subtrees {
            hash_string(&mut hash, excluded);
        }
        hash.update(start.expected_revision.0);
        Ok(Self {
            selection: &start.selection,
            id: start.id,
            count: 0,
            hash,
        })
    }

    pub fn append(
        &mut self,
        page: &WorkspacePublicationAppend,
    ) -> Result<WorkspacePublicationAppendAck, WorkspaceTransferError> {
        if page.id != self.id {
            return Err(WorkspaceTransferError::Identity);
        }
        if page.start != self.count {
            return Err(WorkspaceTransferError::Order);
        }
        let acknowledgement = page.validate()?;
        if page
            .edits
            .iter()
            .any(|edit| !edit.respects_exclusions(self.selection))
        {
            return Err(WorkspaceTransferError::Path);
        }
        page.edits
            .iter()
            .for_each(|edit| edit.update_hash(&mut self.hash));
        self.count = acknowledgement.next;
        Ok(acknowledgement)
    }

    pub fn finish(mut self) -> WorkspacePublicationFinish {
        self.hash.update([0]);
        self.hash.update(self.count.to_be_bytes());
        WorkspacePublicationFinish {
            id: self.id,
            edit_count: self.count,
            fingerprint: WorkspacePublicationDigest(self.hash.finalize().into()),
        }
    }

    /// Check the client's claimed completion against the original header
    /// and all staged edits accepted by the authority.
    pub fn verify(self, claimed: WorkspacePublicationFinish) -> Result<(), WorkspaceTransferError> {
        if self.finish() == claimed {
            Ok(())
        } else {
            Err(WorkspaceTransferError::Identity)
        }
    }
}

fn hash_string(hash: &mut Sha256, value: &str) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value.as_bytes());
}

#[cfg(test)]
mod tests;
