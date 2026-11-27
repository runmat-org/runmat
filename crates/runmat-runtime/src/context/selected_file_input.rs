//! Read one bounded input through a captured path and filesystem authority.
use runmat_filesystem as fs;
use std::{
    io::{self, Read},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const READ_CHUNK_BYTES: usize = 64 * 1024;

pub(crate) struct CapturedFileInput {
    provider: Arc<dyn fs::FsProvider>,
    path: PathBuf,
    lease: Option<fs::CapturedFsResourceLease>,
    format: &'static str,
}

impl CapturedFileInput {
    pub(crate) fn capture(path: &Path, format: &'static str) -> io::Result<Self> {
        let (provider, path) = fs::capture_provider_path(path)?;
        Self::from_selected(provider, path, format)
    }

    pub(crate) fn capture_url(url: &url::Url, format: &'static str) -> io::Result<Self> {
        let (provider, path) = fs::capture_provider_file_url(url)?;
        Self::from_selected(provider, path, format)
    }

    pub(crate) fn from_selected(
        provider: Arc<dyn fs::FsProvider>,
        path: PathBuf,
        format: &'static str,
    ) -> io::Result<Self> {
        let lease = fs::capture_resource_lease_for_effect(provider.clone())?;
        Ok(Self {
            provider,
            path,
            lease,
            format,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn resource_contract(&self) -> Option<fs::FsResourceContract> {
        self.lease
            .as_ref()
            .map(fs::CapturedFsResourceLease::contract)
    }

    pub(crate) fn check(&self) -> io::Result<()> {
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{} filesystem authority was revoked", self.format),
            ));
        }
        Ok(())
    }

    pub(crate) async fn read(&self, maximum: usize, allow_empty: bool) -> io::Result<Vec<u8>> {
        self.read_path(&self.path, maximum, allow_empty).await
    }

    /// Read a resolved candidate through this captured provider without ever
    /// asking its ordinary open path to stage an unbounded payload.
    pub(crate) async fn read_direct_at(
        &self,
        path: &Path,
        maximum: usize,
        check_call: impl Fn() -> io::Result<()>,
    ) -> io::Result<Vec<u8>> {
        if !self.provider.path_namespace().is_absolute(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "bounded input requires an absolute path in the captured provider namespace",
            ));
        }
        let check = || {
            check_call()?;
            self.check()
        };
        check()?;
        // The provider lease pins the selected filesystem revision. Its
        // ordinary open contract may differ from the dedicated bounded input
        // contract, which FsBoundedInput validates on the opened handle.
        // A provider without resource leases (a host-supplied browser
        // filesystem) has no bounded input either; its files are read through
        // the ordinary open path, still bounded by the metadata size and
        // checked for growth.
        let Some(lease) = self.lease.as_ref() else {
            let bytes = self.read_path(path, maximum, false).await?;
            check()?;
            return Ok(bytes);
        };
        let metadata = self.provider.metadata(path).await?;
        check()?;
        if !metadata.is_file() || metadata.is_empty() || metadata.len() > maximum as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} input must be a nonempty ordinary file of at most {maximum} bytes",
                    self.format
                ),
            ));
        }
        let source = self
            .provider
            .open_bounded_input(path)
            .await
            .map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{} input disappeared before opening", self.format),
                    )
                } else {
                    error
                }
            })?
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "selected {} provider did not open a bounded input",
                        self.format
                    ),
                )
            })?;
        check()?;
        if !source.is_valid() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{} opened input authority was revoked", self.format),
            ));
        }
        let size = metadata.len();
        if source.resource_revision() != lease.contract().revision || source.opened_extent() != size
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} input changed before opening", self.format),
            ));
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(io::Error::other)?;
        bytes.resize(size as usize, 0);
        read_exact_extent(source, &mut bytes, self.format, &check)?;
        check()?;
        Ok(bytes)
    }

    /// Read a declared relative member under this captured directory.
    pub(crate) async fn read_member(&self, member: &Path, maximum: usize) -> io::Result<Vec<u8>> {
        if member.as_os_str().is_empty()
            || !member
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "input folder member must be relative",
            ));
        }
        self.read_path(&self.path.join(member), maximum, false)
            .await
    }

    async fn read_path(
        &self,
        path: &Path,
        maximum: usize,
        allow_empty: bool,
    ) -> io::Result<Vec<u8>> {
        let provider = &self.provider;
        let format = self.format;
        let check = || self.check();
        let validate = |meta: fs::FsMetadata| {
            if !meta.is_file() || (!allow_empty && meta.is_empty()) || meta.len() > maximum as u64 {
                let shape = if allow_empty {
                    "an ordinary file"
                } else {
                    "a nonempty ordinary file"
                };
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{format} input must be {shape} of at most {maximum} bytes"),
                ));
            }
            Ok(meta.len())
        };
        check()?;
        let size = validate(provider.metadata(path).await?)?;
        check()?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(io::Error::other)?;
        bytes.resize(size as usize, 0);
        if let Some(source) = provider.open_bounded_input(path).await? {
            check()?;
            let lease = self.lease.as_ref().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("bounded {format} input has no captured filesystem authority"),
                )
            })?;
            if source.resource_revision() != lease.contract().revision
                || source.opened_extent() != size
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{format} input changed before opening"),
                ));
            }
            read_exact_extent(source, &mut bytes, format, &check)?;
        } else {
            let file = fs::File::open_async_on(provider.as_ref(), path).await?;
            check()?;
            // A host filesystem whose handles report no metadata (the
            // browser's) is checked by path; the read below still refuses
            // any byte past the admitted size.
            let opened = match file.metadata_async().await {
                Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                    provider.metadata(path).await?
                }
                result => result?,
            };
            if validate(opened)? != size {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{format} input changed before opening"),
                ));
            }
            read_exact_extent(file, &mut bytes, format, &check)?;
        }
        check()?;
        Ok(bytes)
    }
}

pub(super) fn read_exact_extent(
    mut source: impl Read,
    output: &mut [u8],
    format: &'static str,
    mut check: impl FnMut() -> io::Result<()>,
) -> io::Result<()> {
    for chunk in output.chunks_mut(READ_CHUNK_BYTES) {
        check()?;
        source.read_exact(chunk)?;
    }
    // Check for growth with one stack byte; never grow the admitted buffer.
    check()?;
    if source.read(&mut [0])? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{format} input changed during read"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_file_extent_detects_short_and_long_inputs_without_resizing() {
        let mut output = [0; 2];
        assert_eq!(
            read_exact_extent(&b"a"[..], &mut output, "model", || Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof,
        );
        assert_eq!(
            read_exact_extent(&b"abc"[..], &mut output, "model", || Ok(()))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData,
        );
        read_exact_extent(&b"ab"[..], &mut output, "model", || Ok(())).unwrap();
        assert_eq!(&output, b"ab");
    }

    #[test]
    fn model_file_extent_rechecks_authority_before_the_next_window() {
        let source = [1; READ_CHUNK_BYTES + 1];
        let mut output = [0; READ_CHUNK_BYTES + 1];
        let mut checks = 0;
        let error = read_exact_extent(&source[..], &mut output, "model", || {
            checks += 1;
            if checks > 1 {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(output[READ_CHUNK_BYTES], 0);
    }
}
