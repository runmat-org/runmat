//! Captured local filesystem authority for an in-program test artifact.
//! Local paths never become portable test-worker artifact references.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_filesystem::{CapturedFsResourceLease, FsProvider};

use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

pub struct CapturedTestArtifact {
    provider: Arc<dyn FsProvider>,
    lease: Option<CapturedFsResourceLease>,
    path: PathBuf,
    cancellation: runmat_execution::cancellation::CancellationToken,
}

/// A completed write to a selected local provider. The logical path is
/// display data, not permission to reopen the file on a different provider.
#[derive(Debug)]
pub struct LocalTestArtifactReceipt {
    pub path: PathBuf,
    pub byte_len: usize,
    pub sha256: runmat_execution::Digest,
}

impl CapturedTestArtifact {
    pub fn capture(runtime: &RuntimeContext, path: &Path) -> BuiltinResult<Self> {
        let _scope = runtime.enter();
        let (provider, path) = runmat_filesystem::capture_provider_path(path).map_err(|error| {
            artifact_error(format!("could not resolve artifact destination: {error}"))
        })?;
        let lease = runmat_filesystem::capture_resource_lease_for_effect(provider.clone())
            .map_err(|error| {
                artifact_error(format!("could not retain artifact destination: {error}"))
            })?;
        let selected = Self {
            provider,
            lease,
            path,
            cancellation: runtime.cancellation(),
        };
        selected.check_before_write()?;
        Ok(selected)
    }

    pub fn check_before_write(&self) -> BuiltinResult<()> {
        if self.cancellation.is_cancelled() {
            return Err(artifact_error(
                "test run canceled before writing the artifact",
            ));
        }
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(artifact_error(
                "test artifact filesystem authority was revoked",
            ));
        }
        Ok(())
    }

    pub async fn publish(self, bytes: &[u8]) -> BuiltinResult<LocalTestArtifactReceipt> {
        self.check_before_write()?;
        let byte_len = bytes.len();
        let sha256 = runmat_execution::Digest::sha256(bytes);
        self.check_before_write()?;
        self.provider
            .write(&self.path, bytes)
            .await
            .map_err(|error| artifact_error(format!("could not write test artifact: {error}")))?;
        // Once the provider confirms success, late cancellation is not an
        // unwritten file. Keep the completed receipt.
        Ok(LocalTestArtifactReceipt {
            path: self.path,
            byte_len,
            sha256,
        })
    }
}

fn artifact_error(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:ArtifactPublication")
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn selected_artifact_retains_provider_and_original_cancellation() {
        let _guard = runmat_filesystem::provider_override_lock();
        let original = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir("/"));
        let selected = runmat_filesystem::replace_provider(original.clone());
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_cancellation_token(cancellation.token());
        let target =
            CapturedTestArtifact::capture(&runtime, Path::new("/test-report.xml")).unwrap();
        let canceled =
            CapturedTestArtifact::capture(&runtime, Path::new("/not-written.xml")).unwrap();
        drop(selected);
        let replacement = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir("/"));
        let _replacement = runmat_filesystem::replace_provider(replacement.clone());

        let bytes = b"<testsuite/>";
        let receipt = futures::executor::block_on(target.publish(bytes)).unwrap();
        assert_eq!(receipt.path.as_path(), Path::new("/test-report.xml"));
        assert_eq!(receipt.byte_len, bytes.len());
        assert_eq!(receipt.sha256, runmat_execution::Digest::sha256(bytes));
        assert_eq!(original.read_project_path(&receipt.path).unwrap(), bytes);
        assert!(replacement.read_project_path(&receipt.path).is_err());

        cancellation.cancel(runmat_execution::CancellationReason::User);
        let error = futures::executor::block_on(canceled.publish(bytes)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:Testing:ArtifactPublication")
        );
        assert!(original.read_project_path("/not-written.xml").is_err());
        assert!(replacement.read_project_path("/not-written.xml").is_err());
    }
}
