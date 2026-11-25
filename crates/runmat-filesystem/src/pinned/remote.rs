//! Remote locations in a run's input inventory.
//!
//! A host that builds a run's [`InputManifest`](super::InputManifest) adds
//! the objects of a remote location with [`remote_input_entries`]. Each
//! entry records the object's version (ETag, generation, modification time
//! plus length, or the server's content hash); the run then reads exactly
//! that version, and a read of a changed object fails.

use super::{PinnedContent, PinnedEntry};
use crate::remote_location::RemoteLocation;
use crate::FsProvider;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The most entries one inventory holds.
const MAX_ENTRIES: usize = 10_000;

/// List the objects that a remote location names, each with the version
/// that pins it:
/// - a file gives one entry;
/// - a folder gives every object below it, at any depth;
/// - a location with `*` or `?` in its key gives the objects whose URLs
///   match it; a wildcard matches within one path segment.
///
/// Call it on the host, outside a run. It fails when the location names
/// nothing, or when its storage cannot pin versions.
pub async fn remote_input_entries(location: &str) -> io::Result<Vec<PinnedEntry>> {
    let path = Path::new(location);
    let parsed = RemoteLocation::from_path(path)?.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("'{location}' is not a remote location"),
        )
    })?;
    let (provider, _) = crate::remote_location::route(path).expect("remote location")?;
    let mut files = Vec::new();
    let segments: Vec<&str> = parsed.key.split('/').filter(|s| !s.is_empty()).collect();
    match segments
        .iter()
        .position(|segment| segment.contains(['*', '?']))
    {
        Some(first) => {
            let root = parsed.with_key(segments[..first].join("/")).to_path();
            walk(&provider, &root, Some((&segments, first)), &mut files).await?;
        }
        None => {
            let meta = provider.metadata(&parsed.to_path()).await?;
            if meta.is_dir() {
                walk(&provider, &parsed.to_path(), None, &mut files).await?;
            } else {
                files.push(parsed.to_path());
            }
        }
    }
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("'{location}' matches no files"),
        ));
    }
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        let (version_id, size) = provider.input_version(&file).await?;
        entries.push(PinnedEntry {
            path: file.to_string_lossy().into_owned(),
            content: PinnedContent::File { version_id, size },
        });
    }
    Ok(entries)
}

/// Collect files below `folder`. With a pattern, descend only as deep as
/// the pattern and keep files whose segments match it.
async fn walk(
    provider: &Arc<dyn FsProvider>,
    folder: &Path,
    pattern: Option<(&[&str], usize)>,
    files: &mut Vec<PathBuf>,
) -> io::Result<()> {
    let mut pending = vec![(folder.to_path_buf(), pattern.map_or(0, |(_, depth)| depth))];
    while let Some((folder, depth)) = pending.pop() {
        for entry in provider.read_dir(&folder).await? {
            let name = entry.file_name().to_string_lossy();
            let child = entry.path().to_path_buf();
            if let Some((segments, _)) = pattern {
                let Some(segment) = segments.get(depth) else {
                    continue;
                };
                if !matches(segment, &name) {
                    continue;
                }
                let last = depth + 1 == segments.len();
                if entry.is_dir() {
                    if !last {
                        pending.push((child, depth + 1));
                    }
                } else if last {
                    files.push(child);
                }
            } else if entry.is_dir() {
                pending.push((child, depth + 1));
            } else {
                files.push(child);
            }
            if files.len() > MAX_ENTRIES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("a run's inputs hold at most {MAX_ENTRIES} files"),
                ));
            }
        }
    }
    files.sort();
    Ok(())
}

/// Wildcard match within one segment: `*` matches any run of characters,
/// `?` one character.
fn matches(pattern: &str, name: &str) -> bool {
    let (pattern, name): (Vec<char>, Vec<char>) =
        (pattern.chars().collect(), name.chars().collect());
    let (mut p, mut n, mut star, mut mark) = (0, 0, None, 0);
    while n < name.len() {
        if p < pattern.len() && (pattern[p] == '?' || pattern[p] == name[n]) {
            p += 1;
            n += 1;
        } else if p < pattern.len() && pattern[p] == '*' {
            star = Some(p);
            mark = n;
            p += 1;
        } else if let Some(star) = star {
            p = star + 1;
            mark += 1;
            n = mark;
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|c| *c == '*')
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn wildcards_match_within_one_segment() {
        assert!(matches("*.parquet", "a.parquet"));
        assert!(matches("part-?.csv", "part-1.csv"));
        assert!(!matches("part-?.csv", "part-10.csv"));
        assert!(matches("*", "anything"));
        assert!(!matches("*.csv", "a.parquet"));
        assert!(matches("a*b*c", "aXbYc"));
    }
}
