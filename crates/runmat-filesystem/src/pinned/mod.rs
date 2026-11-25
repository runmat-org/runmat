//! Execution-scoped filesystem authority. The manifest fixes all input names
//! and versions; subsequent shared edits cannot change a running computation.
mod mounts;
mod inventory;
mod output;
mod provider;
mod ranges;
mod remote;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
pub use inventory::{
    InputSnapshotReference, PinnedInputInventory, PinnedInputLookup, PinnedInputPage,
    MAX_PINNED_INPUT_PAGE_ENTRIES,
};
pub use provider::PinnedFsProvider;
pub use remote::{remote_input_entries, remote_inputs, MAX_REMOTE_INPUT_LOCATIONS};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io,
    path::{Component, Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PinnedEntry {
    pub path: String,
    pub content: PinnedContent,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PinnedContent {
    File {
        #[serde(rename = "versionId")]
        version_id: String,
        size: u64,
    },
    Directory {},
}
impl PinnedEntry {
    fn is_directory(&self) -> bool {
        matches!(self.content, PinnedContent::Directory { .. })
    }
    fn size(&self) -> u64 {
        match self.content {
            PinnedContent::File { size, .. } => size,
            PinnedContent::Directory { .. } => 0,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InputManifest {
    pub snapshot_id: String,
    pub entries: Vec<PinnedEntry>,
}

/// Host-owned local callers can pass an explicit inventory. A collaborative
/// run passes only its immutable snapshot reference to the selected provider.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RunInputSelection {
    Inline(InputManifest),
    Snapshot(InputSnapshotReference),
}

impl From<InputManifest> for RunInputSelection {
    fn from(manifest: InputManifest) -> Self {
        Self::Inline(manifest)
    }
}

impl InputManifest {
    fn index(self) -> io::Result<BTreeMap<PathBuf, PinnedEntry>> {
        if self.snapshot_id.is_empty()
            || self.snapshot_id.len() > 160
            || self.entries.len() > 10_000
        {
            return Err(invalid("invalid input manifest"));
        }
        let mut entries = BTreeMap::new();
        for entry in self.entries {
            let path = normalize(Path::new(&entry.path))?;
            if let PinnedContent::File { version_id, .. } = &entry.content {
                if version_id.is_empty() || version_id.len() > 160 {
                    return Err(invalid("missing immutable input version"));
                }
            }
            if entries.insert(path, entry).is_some() {
                return Err(invalid("duplicate input path"));
            }
        }
        let paths: Vec<_> = entries.keys().cloned().collect();
        for path in paths {
            let mut parent = inventory_parent(&path);
            while let Some(path) = parent {
                if entries
                    .get(&path)
                    .is_some_and(|entry| !entry.is_directory())
                {
                    return Err(invalid("input file is also a directory"));
                }
                parent = inventory_parent(&path);
                entries.entry(path).or_insert_with_key(|path| PinnedEntry {
                    path: path.to_string_lossy().into_owned(),
                    content: PinnedContent::Directory {},
                });
            }
        }
        entries
            .entry(PathBuf::from("/"))
            .or_insert_with(|| PinnedEntry {
                path: "/".into(),
                content: PinnedContent::Directory {},
            });
        Ok(entries)
    }
}
/// A remote location (`s3://bucket/key`, `runmat-server://org/project/key`)
/// keeps its canonical URL as its inventory key; its folders are key
/// prefixes up to the storage root (`s3://bucket/`). Every other path is
/// project relative and rooted at `/`.
fn remote_location(path: &Path) -> io::Result<Option<crate::remote_location::RemoteLocation>> {
    match crate::remote_location::RemoteLocation::from_path(path) {
        Ok(location) => Ok(location),
        Err(err) if path.to_str().is_some_and(|text| text.contains("://")) => Err(err),
        Err(_) => Ok(None),
    }
}

/// Whether an inventory key names a remote location.
pub(crate) fn is_remote_key(path: &Path) -> bool {
    matches!(remote_location(path), Ok(Some(_)))
}

/// The folder that holds an inventory key; `None` at a root.
pub(super) fn inventory_parent(path: &Path) -> Option<PathBuf> {
    match remote_location(path) {
        Ok(Some(location)) if location.key.is_empty() => None,
        Ok(Some(location)) => {
            let parent = location
                .key
                .rsplit_once('/')
                .map_or("", |(parent, _)| parent);
            Some(location.with_key(parent).to_path())
        }
        _ => path.parent().map(Path::to_path_buf),
    }
}

pub(super) fn normalize(path: &Path) -> io::Result<PathBuf> {
    if let Some(location) = remote_location(path)? {
        return Ok(location.to_path());
    }
    let mut result = PathBuf::from("/");
    for part in path.components() {
        match part {
            Component::Normal(part) => result.push(part),
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if !result.pop() {
                    return Err(invalid("input path escapes project"));
                }
            }
            Component::Prefix(_) => return Err(invalid("input path must be project relative")),
        }
    }
    Ok(result)
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
