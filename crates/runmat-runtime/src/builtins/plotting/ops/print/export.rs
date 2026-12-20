//! Captured filesystem authority for one PNG export.

use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_filesystem::{self as fs, CapturedFsResourceLease, FsProvider, FsPublicationFailure};

use super::{print_error_with_source, BUILTIN_NAME, PRINT_ERROR_IO};
use crate::context::RuntimeContext;
use crate::execution::staged_file::{self, StagedCpuCooperation, StagedFileError};
use crate::{BuiltinResult, RuntimeError};

pub(super) struct PrintFsOwner {
    provider: Arc<dyn FsProvider>,
    cwd: Option<PathBuf>,
    lease: Option<CapturedFsResourceLease>,
}

pub(super) struct PrintFsPath {
    provider: Arc<dyn FsProvider>,
    path: PathBuf,
    lease: Option<CapturedFsResourceLease>,
}

impl PrintFsOwner {
    /// The filename may be resident, so retain the selected provider and CWD
    /// before the first materialization await.
    pub(super) fn capture(known_path: Option<&Path>) -> io::Result<Self> {
        let (provider, cwd) = if let Some(path) = known_path {
            fs::capture_provider_for_paths(&[path])?
        } else {
            let (provider, cwd) = fs::current_provider_with_current_dir()?;
            (provider, Some(cwd))
        };
        let lease = fs::capture_resource_lease_for_effect(provider.clone())?;
        let owner = Self {
            provider,
            cwd,
            lease,
        };
        owner.check()?;
        Ok(owner)
    }

    pub(super) fn path(self, path: PathBuf) -> io::Result<PrintFsPath> {
        let path = if self.provider.path_namespace().is_absolute(&path) {
            path
        } else {
            self.cwd
                .as_ref()
                .ok_or_else(|| io::Error::other("relative PNG path has no captured directory"))?
                .join(path)
        };
        let selected = PrintFsPath {
            provider: self.provider,
            path,
            lease: self.lease,
        };
        selected.check()?;
        Ok(selected)
    }

    fn check(&self) -> io::Result<()> {
        check(self.lease.as_ref())
    }
}

impl PrintFsPath {
    fn check(&self) -> io::Result<()> {
        check(self.lease.as_ref())
    }

    #[cfg(test)]
    pub(super) fn path_name(&self) -> &Path {
        &self.path
    }
}

fn check(lease: Option<&CapturedFsResourceLease>) -> io::Result<()> {
    if lease.is_some_and(|lease| !lease.is_valid()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "print filesystem authority was revoked",
        ));
    }
    Ok(())
}

pub(super) fn map_io(source: io::Error) -> RuntimeError {
    print_error_with_source(
        format!("{}: {source}", PRINT_ERROR_IO.message),
        &PRINT_ERROR_IO,
        source,
    )
}

pub(super) async fn await_effect<T>(
    runtime: Option<&RuntimeContext>,
    work: impl Future<Output = T>,
) -> BuiltinResult<T> {
    staged_file::await_cancellable(runtime, BUILTIN_NAME, work).await
}

pub(super) async fn replace_png(
    runtime: Option<&RuntimeContext>,
    selected: &PrintFsPath,
    payload: &[u8],
) -> BuiltinResult<()> {
    let mut cooperation = StagedCpuCooperation::new(runtime, BUILTIN_NAME);
    let mut stage = staged_file::begin_stage(
        &mut cooperation,
        || selected.check(),
        || selected.provider.begin_staged_replace(&selected.path),
        "selected filesystem provider cannot stage PNG replacement",
    )
    .await
    .map_err(map_staged_error)?;
    staged_file::write_stage_bytes(
        runtime,
        &mut cooperation,
        BUILTIN_NAME,
        || selected.check(),
        stage.as_mut(),
        payload,
        staged_file::StagedWriteMessages {
            no_progress: "staged PNG write made no progress",
            excess_progress: "staged PNG write reported excess progress",
        },
    )
    .await
    .map_err(map_staged_error)?;
    staged_file::finish_stage(
        runtime,
        &mut cooperation,
        BUILTIN_NAME,
        || selected.check(),
        stage,
    )
    .await
    .map_err(map_staged_error)
}

fn map_staged_error(error: StagedFileError) -> RuntimeError {
    match error {
        StagedFileError::Io(source) => map_io(source),
        StagedFileError::Control(error) => error,
        StagedFileError::Publication(source) => map_publication(source),
        StagedFileError::PublicationInterrupted(error, disposition) => {
            staged_file::interruption_error(error, disposition)
        }
    }
}

fn map_publication(source: FsPublicationFailure) -> RuntimeError {
    print_error_with_source(
        format!("{}: {source}", PRINT_ERROR_IO.message),
        &PRINT_ERROR_IO,
        source,
    )
}

#[cfg(test)]
#[path = "export_tests.rs"]
mod tests;
