//! Table serializers use the existing selected tabular path/staged owner.
//! This bridge adds no filesystem or publication authority.
use super::{
    cooperation::{await_io, TabularCooperation},
    path::{TabularFsOwner, TabularFsPath},
    write_owner,
};
use crate::{context::RuntimeContext, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinErrorDescriptor, TabularWriteKind};
use std::path::{Path, PathBuf};

/// Function-specific diagnostics for the shared selected table-file owner.
#[derive(Clone, Copy)]
pub(in crate::builtins) struct WriterIdentity {
    pub name: &'static str,
    pub io_error: &'static BuiltinErrorDescriptor,
}

impl From<TabularWriteKind> for WriterIdentity {
    fn from(kind: TabularWriteKind) -> Self {
        Self {
            name: kind.name(),
            io_error: kind.io_error(),
        }
    }
}

fn io(
    writer: WriterIdentity,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    crate::build_runtime_error(format!("{}: selected table file write failed", writer.name))
        .with_builtin(writer.name)
        .with_identifier(
            writer
                .io_error
                .identifier
                .expect("canonical writer IO identity"),
        )
        .with_source(source)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
pub(in crate::builtins) fn capture(
    writer: impl Into<WriterIdentity>,
    path: Option<&Path>,
) -> BuiltinResult<TabularFsOwner> {
    TabularFsOwner::capture(path).map_err(|source| io(writer.into(), source))
}
pub(in crate::builtins) fn resolve(
    writer: impl Into<WriterIdentity>,
    owner: TabularFsOwner,
    path: PathBuf,
) -> BuiltinResult<TabularFsPath> {
    owner.path(path).map_err(|source| io(writer.into(), source))
}
pub(in crate::builtins) async fn publish(
    runtime: Option<&RuntimeContext>,
    writer: impl Into<WriterIdentity>,
    selected: &TabularFsPath,
    bytes: &[u8],
) -> BuiltinResult<()> {
    let writer = writer.into();
    let lock = await_io(
        runtime,
        writer.name,
        write_owner::write_lock_for_path(selected),
    )
    .await?
    .map_err(|source| io(writer, source))?;
    let _guard = await_io(runtime, writer.name, lock.lock()).await?;
    let mut cooperation = TabularCooperation::new(runtime, writer.name);
    let result =
        write_owner::safe_replace_file(runtime, &mut cooperation, writer.name, selected, bytes)
            .await;
    result.map_err(|source| {
        let mut error = match source {
            write_owner::StagedWriteError::Control(error) => error,
            write_owner::StagedWriteError::PublicationInterrupted(error, disposition) => {
                write_owner::publication_interruption_error(error, disposition)
            }
            write_owner::StagedWriteError::Publication(source) => io(writer, source),
            write_owner::StagedWriteError::Io(source) => io(writer, source),
        };
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    })
}
