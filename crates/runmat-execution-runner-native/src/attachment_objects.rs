//! Use the selected native execution object's existing parent-owned cache.
use crate::{FilesystemObjectStore, NativeExecutionError, NativeExecutionResult};
use runmat_execution::Digest;
use runmat_execution_artifact::{
    cache::{FilesystemObjectWriter, MAX_VERIFIED_OBJECT_PART_BYTES},
    ArtifactError,
};
use runmat_runtime::execution::{
    AttachmentObjectSink, AttachmentObjectWriter, ExecutionServiceError,
};

pub(crate) struct NativeAttachmentSink {
    pub(crate) store: FilesystemObjectStore,
    pub(crate) total: u64,
}

struct Writer<'a>(FilesystemObjectWriter<'a>);

impl AttachmentObjectSink for NativeAttachmentSink {
    fn total_byte_bound(&self) -> u64 {
        self.total
    }

    fn begin(
        &self,
        size: u64,
    ) -> Result<Box<dyn AttachmentObjectWriter + '_>, ExecutionServiceError> {
        let writer = self
            .store
            .begin_verified_write(size)
            .map_err(artifact_error)?;
        Ok(Box::new(Writer(writer)))
    }
}

impl AttachmentObjectWriter for Writer<'_> {
    fn write_part(&mut self, bytes: &[u8]) -> Result<(), ExecutionServiceError> {
        self.0.write_part(bytes).map_err(artifact_error)
    }

    fn finish(
        self: Box<Self>,
        checkpoint: &mut dyn FnMut() -> Result<(), ExecutionServiceError>,
    ) -> Result<Digest, ExecutionServiceError> {
        let mut scratch = vec![0; MAX_VERIFIED_OBJECT_PART_BYTES];
        let mut denied = None;
        let result = self.0.finish(&mut scratch, || match checkpoint() {
            Ok(()) => Ok(()),
            Err(error) => {
                denied = Some(error);
                Err(ArtifactError::Io(std::io::Error::from(
                    std::io::ErrorKind::Interrupted,
                )))
            }
        });
        denied.map_or_else(|| result.map_err(artifact_error), Err)
    }
}

fn artifact_error(error: ArtifactError) -> ExecutionServiceError {
    ExecutionServiceError::Failed(format!("stage pinned attachment: {error}"))
}

/// Only authenticated private process launch handlers call this method, with
/// an already admitted per-attempt materialization bound. Unassigned callers
/// have no path-based object store selection.
pub(crate) fn worker_object_store(maximum: u64) -> NativeExecutionResult<FilesystemObjectStore> {
    let root = std::env::var_os(crate::NATIVE_OBJECT_STORE_ROOT_ENV).ok_or_else(|| {
        NativeExecutionError::Protocol("selected attachment object store is absent".into())
    })?;
    FilesystemObjectStore::open(std::path::PathBuf::from(root), maximum.max(1))
        .map_err(|error| NativeExecutionError::Protocol(error.to_string()))
}
