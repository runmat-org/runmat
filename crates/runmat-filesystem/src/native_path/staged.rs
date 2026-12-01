//! Native-path access to a remote location. A native library (HDF5) opens an
//! OS path, so the object is staged to a private local copy: read access
//! downloads it, read-write access downloads it when it exists, and
//! [`super::CapturedNativePath::finish`] uploads the copy as one object.
//! Dropping the owner without `finish` removes the copy and publishes
//! nothing, so a failed write never replaces the remote object.

use super::{NativePathAuthority, NativePathGrant};
use crate::{File, FsProvider, NativePathIntent, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The local copy of one remote object and where it publishes.
pub(super) struct StagedNativeCopy {
    provider: Arc<dyn FsProvider>,
    location: PathBuf,
    intent: NativePathIntent,
    local: PathBuf,
    // Removed with its contents on drop.
    _folder: tempfile::TempDir,
}

struct StagedAuthority;

impl NativePathAuthority for StagedAuthority {
    fn is_valid(&self) -> bool {
        true
    }
}

pub(super) fn stage(
    provider: Arc<dyn FsProvider>,
    location: PathBuf,
    intent: NativePathIntent,
) -> io::Result<(NativePathGrant, StagedNativeCopy)> {
    if intent == NativePathIntent::ProcessWorkingDirectory {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "'{}' is a remote location and cannot be a working directory",
                location.display()
            ),
        ));
    }
    let folder = tempfile::Builder::new()
        .prefix("runmat-remote-")
        .tempdir()?;
    let name = location
        .file_name()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "object".into());
    let local = folder.path().join(name);
    match OpenOptions::new()
        .read(true)
        .open_on(provider.as_ref(), &location)
    {
        Ok(mut remote) => {
            let mut copy = std::fs::File::create(&local)?;
            io::copy(&mut remote, &mut copy)?;
            copy.sync_all()?;
        }
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                && intent == NativePathIntent::ReadWriteCreate => {}
        Err(error) => return Err(error),
    }
    let grant =
        NativePathGrant::issued_by_provider(local.clone(), intent, Box::new(StagedAuthority))?;
    Ok((
        grant,
        StagedNativeCopy {
            provider,
            location,
            intent,
            local,
            _folder: folder,
        },
    ))
}

impl StagedNativeCopy {
    pub(super) fn location(&self) -> &Path {
        &self.location
    }

    /// Upload the local copy after a read-write use. A read copy, or a copy
    /// the library never created, publishes nothing.
    pub(super) fn publish(&self) -> io::Result<()> {
        if self.intent != NativePathIntent::ReadWriteCreate || !self.local.exists() {
            return Ok(());
        }
        let mut copy = std::fs::File::open(&self.local)?;
        let mut remote: File = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open_on(self.provider.as_ref(), &self.location)?;
        io::copy(&mut copy, &mut remote)?;
        remote.flush()
    }
}
