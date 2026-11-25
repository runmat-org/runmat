use super::{invalid, inventory_parent, is_remote_key, normalize, PinnedContent, PinnedEntry};
use crate::{DirEntry, FsFileType, FsProvider};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io,
    ops::Bound::{Excluded, Included, Unbounded},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

pub const MAX_PINNED_INPUT_PAGE_ENTRIES: usize = 256;

/// A committed immutable run snapshot. The installed filesystem provider,
/// never the execution request, supplies its inventory and version authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InputSnapshotReference {
    pub snapshot_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PinnedInputLookup {
    pub snapshot_id: String,
    pub entry: Option<PinnedEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PinnedInputPage {
    pub snapshot_id: String,
    pub entries: Vec<PinnedEntry>,
    pub next: Option<String>,
}

/// Optional inventory on the original provider that also owns immutable
/// content reads. Missing entries must never be resolved against live heads.
#[async_trait(?Send)]
pub trait PinnedInputInventory: Send + Sync {
    /// The root and ancestors implied by captured descendants are directories.
    async fn lookup(&self, snapshot: &str, path: &str) -> io::Result<PinnedInputLookup>;
    /// Only immediate children in strictly increasing UTF-8 byte order.
    async fn children(
        &self,
        snapshot: &str,
        directory: &str,
        after: Option<&str>,
    ) -> io::Result<PinnedInputPage>;
}

#[derive(Clone)]
pub(super) enum Inventory {
    Inline(Arc<BTreeMap<PathBuf, PinnedEntry>>),
    Snapshot,
}

impl Inventory {
    pub(super) async fn input(
        &self,
        base: &dyn FsProvider,
        snapshot: &str,
        path: &Path,
    ) -> io::Result<Option<PinnedEntry>> {
        if let Self::Inline(entries) = self {
            return Ok(entries.get(path).cloned());
        }
        // A collaborative snapshot holds project files only; remote
        // locations are listed only in an inline inventory.
        if is_remote_key(path) {
            return Ok(None);
        }
        let name = virtual_name(path)?;
        let selected = authority(base)?.lookup(snapshot, &name).await?;
        if selected.snapshot_id != snapshot {
            return Err(malformed("input lookup returned a different snapshot"));
        }
        if let Some(entry) = &selected.entry {
            if entry.path != name {
                return Err(malformed("input lookup returned a different path"));
            }
            validate_entry(entry)?;
        }
        Ok(selected.entry)
    }

    pub(super) async fn directory(
        &self,
        base: &dyn FsProvider,
        snapshot: &str,
        path: &Path,
    ) -> io::Result<Vec<DirEntry>> {
        let mut result = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let page = self
                .directory_page(base, snapshot, path, after.as_deref())
                .await?;
            result.extend(
                page.entries
                    .iter()
                    .map(|entry| dir_entry(PathBuf::from(&entry.path), entry)),
            );
            match page.next {
                None => return Ok(result),
                Some(next) => after = Some(next),
            }
        }
    }

    pub(super) async fn directory_page(
        &self,
        base: &dyn FsProvider,
        snapshot: &str,
        path: &Path,
        after: Option<&str>,
    ) -> io::Result<PinnedInputPage> {
        let directory = virtual_name(path)?;
        let after_path = after
            .map(|after| {
                let child = normalize(Path::new(after))?;
                if inventory_parent(&child).as_deref() != Some(path)
                    || virtual_name(&child)? != after
                {
                    return Err(invalid("cursor is not an immediate input directory child"));
                }
                Ok(child)
            })
            .transpose()?;
        let page = if let Self::Inline(entries) = self {
            let lower = after_path.map_or_else(|| Included(path.to_path_buf()), Excluded);
            let mut children = entries
                .range((lower, Unbounded))
                .take_while(|(child, _)| child.starts_with(path))
                .filter(|(child, _)| inventory_parent(child).as_deref() == Some(path));
            let mut page = Vec::new();
            for (child, entry) in children.by_ref().take(MAX_PINNED_INPUT_PAGE_ENTRIES) {
                page.push(PinnedEntry {
                    path: virtual_name(child)?,
                    content: entry.content.clone(),
                });
            }
            let next = children
                .next()
                .and_then(|_| page.last())
                .map(|entry| entry.path.clone());
            PinnedInputPage {
                snapshot_id: snapshot.to_owned(),
                entries: page,
                next,
            }
        } else {
            authority(base)?
                .children(snapshot, &directory, after)
                .await?
        };
        if page.snapshot_id != snapshot || page.entries.len() > MAX_PINNED_INPUT_PAGE_ENTRIES {
            return Err(malformed("invalid pinned input directory page"));
        }
        if page.entries.is_empty() && (after.is_some() || page.next.is_some()) {
            return Err(malformed("pinned input directory did not advance"));
        }
        let mut previous = after;
        for entry in &page.entries {
            let child = validate_entry(entry)?;
            if inventory_parent(&child).as_deref() != Some(path)
                || previous.is_some_and(|previous| previous >= entry.path.as_str())
            {
                return Err(malformed(
                    "pinned input directory returned an unexpected child",
                ));
            }
            previous = Some(&entry.path);
        }
        if page
            .next
            .as_deref()
            .is_some_and(|next| Some(next) != previous)
        {
            return Err(malformed("invalid pinned input directory cursor"));
        }
        Ok(page)
    }
}

pub(super) fn authority(base: &dyn FsProvider) -> io::Result<&dyn PinnedInputInventory> {
    base.pinned_input_inventory().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            "selected filesystem does not own a pinned input inventory",
        )
    })
}

fn dir_entry(path: PathBuf, entry: &PinnedEntry) -> DirEntry {
    let name = path.file_name().unwrap_or_default().into();
    let kind = if entry.is_directory() {
        FsFileType::Directory
    } else {
        FsFileType::File
    };
    DirEntry::new(path, name, kind)
}

fn validate_entry(entry: &PinnedEntry) -> io::Result<PathBuf> {
    let path = normalize(Path::new(&entry.path))?;
    if virtual_name(&path)? != entry.path {
        return Err(malformed("pinned input path is not canonical"));
    }
    if let PinnedContent::File { version_id, .. } = &entry.content {
        if inventory_parent(&path).is_none() || version_id.is_empty() || version_id.len() > 160 {
            return Err(malformed("invalid pinned input file identity"));
        }
    }
    Ok(path)
}

pub(super) fn virtual_name(path: &Path) -> io::Result<String> {
    if let Some(location) = crate::remote_location::RemoteLocation::from_path(path)
        .ok()
        .flatten()
    {
        return Ok(location.to_string());
    }
    let mut parts = Vec::new();
    for part in path.components() {
        match part {
            Component::RootDir => {}
            Component::Normal(segment) => parts.push(
                segment
                    .to_str()
                    .ok_or_else(|| invalid("pinned input path must be UTF-8"))?,
            ),
            _ => return Err(invalid("pinned input path must be virtual rooted")),
        }
    }
    Ok(format!("/{}", parts.join("/")))
}

fn malformed(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
