//! One invocation's XML path, provider, and optional provider resource lease.
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use runmat_filesystem::{self as fs, CapturedFsResourceLease, FsProvider};

pub(super) struct XmlFsPath {
    provider: Arc<dyn FsProvider>,
    path: PathBuf,
    lease: Option<CapturedFsResourceLease>,
}

/// A filename that must be materialized can still retain the provider and
/// working directory selected before that suspension.
pub(super) struct XmlPathOwner {
    provider: Arc<dyn FsProvider>,
    cwd: PathBuf,
    lease: Option<CapturedFsResourceLease>,
}

impl XmlPathOwner {
    pub(super) fn capture() -> io::Result<Self> {
        let (provider, cwd) = fs::current_provider_with_current_dir()?;
        let lease = capture_lease(&provider)?;
        Ok(Self {
            provider,
            cwd,
            lease,
        })
    }

    pub(super) fn resolve(self, path: PathBuf) -> io::Result<XmlFsPath> {
        let path = if self.provider.path_namespace().is_absolute(&path) {
            path
        } else {
            self.cwd.join(path)
        };
        let provider = fs::provider_for_captured_path(&self.provider, &path)?;
        let lease = if Arc::ptr_eq(&provider, &self.provider) {
            self.lease
        } else {
            None
        };
        Ok(XmlFsPath {
            provider,
            path,
            lease,
        })
    }
}

impl XmlFsPath {
    pub(super) fn capture(path: PathBuf) -> io::Result<Self> {
        let (provider, path) = fs::capture_provider_path(&path)?;
        let lease = capture_lease(&provider)?;
        Ok(Self {
            provider,
            path,
            lease,
        })
    }

    pub(super) fn check_current(&self) -> io::Result<()> {
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "captured XML filesystem authority was revoked",
            ));
        }
        Ok(())
    }

    pub(super) async fn read_bytes(&self) -> io::Result<Vec<u8>> {
        self.check_current()?;
        let bytes = self.provider.read(&self.path).await?;
        self.check_current()?;
        Ok(bytes)
    }

    /// Begin a staged replacement of the destination, or `None` when the
    /// provider cannot stage one.
    pub(super) fn begin_staged_replace(&self) -> io::Result<Option<Box<dyn fs::FsStagedOutput>>> {
        self.check_current()?;
        let staged = self.provider.begin_staged_replace(&self.path)?;
        self.check_current()?;
        Ok(staged)
    }

    pub(super) async fn write(&self, bytes: &[u8]) -> io::Result<()> {
        self.check_current()?;
        self.provider.write(&self.path, bytes).await?;
        self.check_current()
    }
}

fn capture_lease(provider: &Arc<dyn FsProvider>) -> io::Result<Option<CapturedFsResourceLease>> {
    let advertised = provider.resource_lease().is_some();
    let captured = fs::capture_resource_lease(provider.clone());
    if advertised && captured.is_none() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "captured XML filesystem authority was revoked",
        ));
    }
    Ok(captured)
}

#[cfg(test)]
#[path = "source_tests.rs"]
mod tests;
