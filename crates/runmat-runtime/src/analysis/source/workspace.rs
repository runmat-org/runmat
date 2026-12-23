//! An immutable candidate view. Applying source edits here never writes a provider.
use super::{source_digest, FeaSourceSnapshotBuilder, PreparedFeaSourceSnapshot};
use runmat_analysis_language::{LogicalSourcePath, SourceDigest};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

pub use runmat_fea_source::{FeaWorkspaceEdit, FeaWorkspaceFile, FeaWorkspaceSnapshot};

#[derive(Debug, thiserror::Error)]
pub enum FeaWorkspaceError {
    #[error("candidate path is outside the captured project: {0}")]
    OutOfScope(String),
    #[error("duplicate captured path: {0}")]
    DuplicatePath(String),
    #[error("candidate source does not exist: {0}")]
    MissingPath(String),
    #[error("rename destination already exists: {0}")]
    DestinationExists(String),
    #[error("captured source has no immutable version: {0}")]
    MissingVersion(String),
    #[error("candidate workspace exceeds its source capture budget")]
    CaptureLimit,
    #[error("candidate source checking failed: {0}")]
    Check(String),
}

pub struct FeaWorkspaceCandidate {
    source_root: PathBuf,
    base: BTreeMap<LogicalSourcePath, Arc<FeaWorkspaceFile>>,
    files: BTreeMap<LogicalSourcePath, Arc<FeaWorkspaceFile>>,
    changed: BTreeSet<LogicalSourcePath>,
}

fn confined(path: &LogicalSourcePath) -> Result<(), FeaWorkspaceError> {
    if path.as_str().len() > 1024 {
        return Err(FeaWorkspaceError::CaptureLimit);
    }
    let normalized = LogicalSourcePath::new(path.as_str())
        .map_err(|_| FeaWorkspaceError::OutOfScope(path.to_string()))?;
    let root = LogicalSourcePath::root();
    if normalized == root || !runmat_analysis_language::logical_path_is_within(&root, &normalized) {
        return Err(FeaWorkspaceError::OutOfScope(path.to_string()));
    }
    Ok(())
}

impl FeaWorkspaceCandidate {
    pub fn new(
        snapshot: FeaWorkspaceSnapshot,
        edits: Vec<FeaWorkspaceEdit>,
    ) -> Result<Self, FeaWorkspaceError> {
        if snapshot.files.len() > runmat_fea_source::MAX_FEA_WORKSPACE_FILES
            || edits.len() > runmat_fea_source::MAX_FEA_WORKSPACE_FILES
        {
            return Err(FeaWorkspaceError::CaptureLimit);
        }
        let mut bytes = 0usize;
        let mut files = BTreeMap::new();
        for file in snapshot.files {
            bytes = bytes
                .checked_add(file.bytes.len())
                .ok_or(FeaWorkspaceError::CaptureLimit)?;
            if bytes > runmat_fea_source::MAX_FEA_CAPTURE_BYTES {
                return Err(FeaWorkspaceError::CaptureLimit);
            }
            confined(&file.path)?;
            if file.version.is_empty() || file.version.len() > 256 {
                return Err(FeaWorkspaceError::MissingVersion(file.path.to_string()));
            }
            if files.contains_key(&file.path) {
                return Err(FeaWorkspaceError::DuplicatePath(file.path.to_string()));
            }
            files.insert(file.path.clone(), Arc::new(file));
        }
        let mut candidate = Self {
            source_root: snapshot.source_root,
            base: files.clone(),
            files,
            changed: BTreeSet::new(),
        };
        for edit in edits {
            match edit {
                FeaWorkspaceEdit::Write { path, bytes } => {
                    confined(&path)?;
                    candidate.changed.insert(path.clone());
                    candidate.files.insert(
                        path.clone(),
                        Arc::new(FeaWorkspaceFile {
                            path,
                            version: String::new(),
                            bytes,
                        }),
                    );
                }
                FeaWorkspaceEdit::Remove { path } => {
                    confined(&path)?;
                    if candidate.files.remove(&path).is_none() {
                        return Err(FeaWorkspaceError::MissingPath(path.to_string()));
                    }
                    candidate.changed.insert(path);
                }
                FeaWorkspaceEdit::Rename { from, to } => {
                    confined(&from)?;
                    confined(&to)?;
                    if candidate.files.contains_key(&to) {
                        return Err(FeaWorkspaceError::DestinationExists(to.to_string()));
                    }
                    let source = candidate
                        .files
                        .remove(&from)
                        .ok_or_else(|| FeaWorkspaceError::MissingPath(from.to_string()))?;
                    candidate.files.insert(
                        to.clone(),
                        Arc::new(FeaWorkspaceFile {
                            path: to.clone(),
                            version: String::new(),
                            bytes: source.bytes.clone(),
                        }),
                    );
                    candidate.changed.insert(from);
                    candidate.changed.insert(to);
                }
            }
        }
        let (source_bytes, geometry_bytes) = candidate
            .files
            .values()
            .try_fold((0usize, 0usize), |(source, geometry), file| {
                let is_source = matches!(
                    std::path::Path::new(file.path.as_str())
                        .extension()
                        .and_then(|extension| extension.to_str()),
                    Some("fea" | "module" | "m" | "toml")
                );
                if is_source {
                    Some((source.checked_add(file.bytes.len())?, geometry))
                } else {
                    Some((source, geometry.checked_add(file.bytes.len())?))
                }
            })
            .ok_or(FeaWorkspaceError::CaptureLimit)?;
        if candidate.files.len() > runmat_fea_source::MAX_FEA_WORKSPACE_FILES
            || source_bytes > runmat_fea_source::MAX_FEA_SOURCE_BYTES
            || geometry_bytes > runmat_fea_source::MAX_FEA_GEOMETRY_BYTES
        {
            return Err(FeaWorkspaceError::CaptureLimit);
        }
        Ok(candidate)
    }

    pub fn read(&self, path: &LogicalSourcePath) -> Option<&[u8]> {
        self.files.get(path).map(|file| file.bytes.as_slice())
    }
    pub fn base_version(&self, path: &LogicalSourcePath) -> Option<&str> {
        self.base.get(path).map(|file| file.version.as_str())
    }
    pub fn changed_paths(&self) -> impl Iterator<Item = &LogicalSourcePath> {
        self.changed.iter()
    }
    pub fn files(&self) -> impl Iterator<Item = (&LogicalSourcePath, &[u8])> {
        self.files
            .iter()
            .map(|(path, file)| (path, file.bytes.as_slice()))
    }
    pub fn source_root(&self) -> &std::path::Path {
        &self.source_root
    }

    /// Includes file identity, immutable base version and bytes. Reordering a
    /// capture cannot alter identity; deleting/replacing an import always does.
    pub fn digest(&self) -> SourceDigest {
        let entries = self
            .files
            .iter()
            .map(|(path, file)| (path, &file.version, source_digest(&file.bytes)))
            .collect::<Vec<_>>();
        let base = self
            .base
            .iter()
            .map(|(path, file)| (path, &file.version, source_digest(&file.bytes)))
            .collect::<Vec<_>>();
        source_digest(
            &serde_json::to_vec(&("runmat-fea-candidate-v2", base, &self.changed, entries))
                .expect("source identities are serializable"),
        )
    }

    pub fn prepare(
        &self,
        root: &LogicalSourcePath,
    ) -> Result<PreparedFeaSourceSnapshot, FeaWorkspaceError> {
        confined(root)?;
        let bytes = self
            .read(root)
            .ok_or_else(|| FeaWorkspaceError::MissingPath(root.to_string()))?;
        let mut snapshot = FeaSourceSnapshotBuilder::new(
            &self.source_root,
            FeaSourceSnapshotBuilder::source_module(root.clone(), bytes),
        )
        .map_err(FeaWorkspaceError::Check)?;
        let mut attempted = BTreeSet::new();
        loop {
            let missing = snapshot
                .missing_module_paths()
                .map_err(FeaWorkspaceError::Check)?;
            let pending = missing
                .into_iter()
                .filter(|path| attempted.insert(path.clone()))
                .collect::<Vec<_>>();
            if pending.is_empty() {
                break;
            }
            for path in pending {
                if let Some(bytes) = self.read(&path) {
                    snapshot
                        .add_module(FeaSourceSnapshotBuilder::source_module(path, bytes))
                        .map_err(FeaWorkspaceError::Check)?;
                }
            }
        }
        snapshot.prepare().map_err(FeaWorkspaceError::Check)
    }
}

#[cfg(test)]
mod tests;
