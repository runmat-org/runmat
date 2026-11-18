//! Read a bounded model from the caller's captured filesystem authority.
use runmat_filesystem as fs;
use std::{
    io::{self, Read},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const READ_CHUNK_BYTES: usize = 64 * 1024;

pub(in crate::builtins) async fn read_model_file(
    path: &Path,
    maximum: usize,
    format: &'static str,
) -> io::Result<Vec<u8>> {
    let source = Capture::new(path, format)?;
    source.read(&source.path, maximum).await
}

struct Capture {
    provider: Arc<dyn fs::FsProvider>,
    path: PathBuf,
    lease: Option<fs::CapturedFsResourceLease>,
    format: &'static str,
}

impl Capture {
    fn new(path: &Path, format: &'static str) -> io::Result<Self> {
        let (provider, path) = fs::capture_provider_path(path)?;
        let advertised = provider.resource_lease().is_some();
        let lease = fs::capture_resource_lease(provider.clone());
        if advertised && lease.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{format} filesystem authority was revoked before model admission"),
            ));
        }
        Ok(Self {
            provider,
            path,
            lease,
            format,
        })
    }

    fn check(&self) -> io::Result<()> {
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("{} filesystem authority was revoked", self.format),
            ));
        }
        Ok(())
    }

    async fn read(&self, path: &Path, maximum: usize) -> io::Result<Vec<u8>> {
        let provider = &self.provider;
        let format = self.format;
        let check = || self.check();
        let validate = |meta: fs::FsMetadata| {
            if !meta.is_file() || meta.is_empty() || meta.len() > maximum as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                    "{format} input must be a nonempty ordinary file of at most {maximum} bytes"
                ),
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
            if validate(file.metadata_async().await?)? != size {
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

/// A folder import keeps one selected provider, resolved root and lease
/// while reading its known relative members. The resulting byte buffers
/// are immutable snapshots of each read, not an atomic directory snapshot.
pub(super) struct ModelFolderInput(Capture);

impl ModelFolderInput {
    pub(super) fn capture(path: &Path, format: &'static str) -> io::Result<Self> {
        Capture::new(path, format).map(Self)
    }

    pub(super) async fn read(&self, member: &'static str, maximum: usize) -> io::Result<Vec<u8>> {
        let member = Path::new(member);
        if member.as_os_str().is_empty()
            || !member
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "model folder member must be relative",
            ));
        }
        self.0.read(&self.0.path.join(member), maximum).await
    }

    pub(super) fn check(&self) -> io::Result<()> {
        self.0.check()
    }
}

fn read_exact_extent(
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
