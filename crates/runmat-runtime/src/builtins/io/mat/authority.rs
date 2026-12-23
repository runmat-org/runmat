//! Invocation-owned MAT filesystem authority. A selected path and provider
//! stay together across asynchronous opens, reads, and publication.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use runmat_filesystem::{self as fs, CapturedFsResourceLease, FsProvider};

mod handle;
pub(crate) use handle::{issue_matfile, resolve_matfile};

pub(crate) struct MatFsPath {
    provider: Arc<dyn FsProvider>,
    path: PathBuf,
    resource: Option<CapturedFsResourceLease>,
}

impl MatFsPath {
    pub(crate) fn capture(path: PathBuf) -> io::Result<Self> {
        let (provider, path) = fs::capture_provider_path(&path)?;
        let resource = fs::capture_resource_lease(provider.clone());
        Ok(Self {
            provider,
            path,
            resource,
        })
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub(crate) fn provider(&self) -> &Arc<dyn FsProvider> {
        &self.provider
    }

    pub(crate) fn check_current(&self) -> io::Result<()> {
        if self
            .resource
            .as_ref()
            .is_some_and(|lease| !lease.is_valid())
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "captured MAT filesystem authority was revoked",
            ));
        }
        Ok(())
    }

    pub(crate) async fn open(&self) -> io::Result<fs::File> {
        self.check_current()?;
        let file = fs::File::open_async_on(self.provider.as_ref(), &self.path).await?;
        self.check_current()?;
        Ok(file)
    }

    pub(crate) async fn metadata(&self) -> io::Result<fs::FsMetadata> {
        self.check_current()?;
        let metadata = self.provider.metadata(&self.path).await?;
        self.check_current()?;
        Ok(metadata)
    }

    pub(crate) async fn write(&self, bytes: &[u8]) -> io::Result<()> {
        self.check_current()?;
        self.provider.write(&self.path, bytes).await?;
        self.check_current()
    }
}

#[cfg(test)]
mod tests;
