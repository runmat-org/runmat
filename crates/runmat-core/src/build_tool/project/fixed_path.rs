//! Inspect the direct, bounded sidecar pairs used by fixed-path project metadata.

use super::{
    checked_read, invalid,
    name::{attribute, require_info},
    parse_descriptor, read_descriptor,
};
use runmat_execution::Digest;
use runmat_filesystem::{CapturedReadScope, DirEntry, FsFileType, FsProvider};
use std::{
    collections::BTreeMap,
    io,
    path::{Path, PathBuf},
};

const MAX_DIRECTORY_ENTRIES: usize = 256;
const MAX_SIDECAR_BYTES: u64 = 16 * 1024;

pub(super) struct FixedPathDirectory {
    path: PathBuf,
    records: BTreeMap<String, Record>,
}

#[derive(Default)]
struct Record {
    pointers: Vec<Pointer>,
    definition: Option<DirEntry>,
    multiple_definitions: bool,
}

pub(super) struct Pointer {
    location: Option<String>,
    kind: Option<String>,
    digest: Digest,
    plain: bool,
}

impl Pointer {
    pub(super) fn is(&self, location: &str, kind: &str) -> bool {
        self.location() == Some(location) && self.kind() == Some(kind)
    }
    pub(super) fn location(&self) -> Option<&str> {
        self.location.as_deref()
    }
    pub(super) fn kind(&self) -> Option<&str> {
        self.kind.as_deref()
    }
    pub(super) fn digest(&self) -> Digest {
        self.digest
    }
    pub(super) fn is_plain(&self) -> bool {
        self.plain
    }
}

impl FixedPathDirectory {
    pub(super) async fn open(
        filesystem: &CapturedReadScope,
        provider: &dyn FsProvider,
        path: PathBuf,
    ) -> io::Result<Self> {
        if !checked_read(filesystem, provider.symlink_metadata(&path))
            .await?
            .is_dir()
            || checked_read(filesystem, provider.canonicalize(&path)).await? != path
        {
            return Err(invalid("project store is not an exact directory"));
        }
        let entries = checked_read(
            filesystem,
            provider.read_dir_bounded(&path, MAX_DIRECTORY_ENTRIES),
        )
        .await?;
        if entries.len() > MAX_DIRECTORY_ENTRIES
            || checked_read(filesystem, provider.canonicalize(&path)).await? != path
        {
            return Err(invalid(
                "project store directory changed or exceeded its limit",
            ));
        }
        let mut records = BTreeMap::<String, Record>::new();
        for entry in entries {
            let Some((stem, is_pointer)) = sidecar(&entry) else {
                continue;
            };
            let record = records.entry(stem.to_owned()).or_default();
            if is_pointer {
                let bytes = read_direct_file(filesystem, provider, &entry, &path).await?;
                let (location, kind, plain) = parse_descriptor(&bytes, |namespace, element| {
                    require_info(namespace, element)?;
                    Ok((
                        attribute(element, b"location")?,
                        attribute(element, b"type")?,
                        element.attributes().all(|attribute| {
                            attribute.is_ok_and(|attribute| {
                                matches!(attribute.key.as_ref(), b"location" | b"type")
                            })
                        }),
                    ))
                })?;
                record.pointers.push(Pointer {
                    location,
                    kind,
                    digest: Digest::sha256(&bytes),
                    plain,
                });
            } else if record.definition.is_some() {
                record.multiple_definitions = true;
            } else {
                record.definition = Some(entry);
            }
        }
        Ok(Self { path, records })
    }

    pub(super) fn pointers(&self) -> impl Iterator<Item = (&str, &Pointer)> {
        self.records.iter().flat_map(|(stem, record)| {
            record
                .pointers
                .iter()
                .map(move |pointer| (stem.as_str(), pointer))
        })
    }

    pub(super) fn has_unpaired_definition(&self) -> bool {
        self.records
            .values()
            .any(|record| record.definition.is_some() && record.pointers.is_empty())
    }

    pub(super) fn has_single_pointer(&self, stem: &str) -> bool {
        self.records
            .get(stem)
            .is_some_and(|record| record.pointers.len() == 1)
    }

    pub(super) async fn read_definition(
        &self,
        filesystem: &CapturedReadScope,
        provider: &dyn FsProvider,
        stem: &str,
    ) -> io::Result<Vec<u8>> {
        let record = self
            .records
            .get(stem)
            .filter(|record| record.pointers.len() == 1 && !record.multiple_definitions)
            .ok_or_else(|| invalid("ambiguous project store record"))?;
        let definition = record
            .definition
            .as_ref()
            .ok_or_else(|| invalid("project store pointer has no definition"))?;
        read_direct_file(filesystem, provider, definition, &self.path).await
    }
}

fn sidecar(entry: &DirEntry) -> Option<(&str, bool)> {
    let filename = entry.file_name().to_str()?.strip_suffix(".xml")?;
    for (suffix, is_pointer) in [("_sp", true), ("_sd", false), ("p", true), ("d", false)] {
        if let Some(stem) = filename.strip_suffix(suffix).filter(|stem| {
            !stem.is_empty()
                && stem
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        }) {
            return Some((stem, is_pointer));
        }
    }
    None
}

async fn read_direct_file(
    filesystem: &CapturedReadScope,
    provider: &dyn FsProvider,
    entry: &DirEntry,
    directory: &Path,
) -> io::Result<Vec<u8>> {
    if entry.file_type() != FsFileType::File
        || entry.path().parent() != Some(directory)
        || entry.path().file_name() != Some(entry.file_name().as_os_str())
    {
        return Err(invalid("project store record is not a direct regular file"));
    }
    read_descriptor(filesystem, provider, entry.path(), MAX_SIDECAR_BYTES).await
}
