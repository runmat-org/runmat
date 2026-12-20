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

use super::writecell::{build_xlsx_workbook, CellTable, CellValue, RangeStart};

pub(in crate::builtins) fn is_xlsx(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("xlsx"))
}

pub(in crate::builtins) fn numeric_cell(value: runmat_value::NumericScalar) -> CellValue {
    use runmat_value::NumericScalar;
    match value {
        NumericScalar::F64(v) if v.is_finite() => CellValue::Number(v),
        NumericScalar::F32(v) if v.is_finite() => CellValue::Single(v),
        NumericScalar::F64(_) | NumericScalar::F32(_) if value.is_nan() => CellValue::Empty,
        NumericScalar::F64(_) | NumericScalar::F32(_) => CellValue::Text(
            crate::builtins::common::format::format_delimited_numeric(value),
        ),
        integer => CellValue::Integer(integer.into_int_value().expect("integer cell")),
    }
}

pub(in crate::builtins) fn workbook(
    rows: usize,
    cols: usize,
    cells: Vec<CellValue>,
) -> BuiltinResult<Vec<u8>> {
    if rows > 1_048_576 || cols > 16_384 {
        return Err(
            crate::build_runtime_error("Worksheet exceeds the XLSX row or column limit").build(),
        );
    }
    let table = CellTable::from_cells(rows, cols, cells)?;
    build_xlsx_workbook(&table, "Sheet1", RangeStart { row: 0, col: 0 })
}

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
    let mut error = crate::build_runtime_error(format!(
        "{}: selected table file write failed: {source}",
        writer.name
    ))
    .with_builtin(writer.name)
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never);
    if let Some(identifier) = writer.io_error.identifier {
        error = error.with_identifier(identifier);
    }
    error.build()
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
pub(in crate::builtins) enum TableOutput {
    Text(Vec<u8>),
    Sheet {
        rows: usize,
        cols: usize,
        cells: Vec<CellValue>,
    },
}

pub(in crate::builtins) async fn publish_table(
    runtime: Option<&RuntimeContext>,
    kind: TabularWriteKind,
    selected: &TabularFsPath,
    output: TableOutput,
) -> BuiltinResult<usize> {
    let writer = WriterIdentity::from(kind);
    let lock = await_io(
        runtime,
        writer.name,
        write_owner::write_lock_for_path(selected),
    )
    .await?
    .map_err(|source| io(writer, source))?;
    let _guard = await_io(runtime, writer.name, lock.lock()).await?;
    let mut cooperation = TabularCooperation::new(runtime, writer.name);
    let bytes = match output {
        TableOutput::Text(bytes) => bytes,
        TableOutput::Sheet { rows, cols, cells } => await_io(
            runtime,
            writer.name,
            super::xlswrite::overlay_table(selected, &mut cooperation, rows, cols, cells),
        )
        .await?
        .map_err(|source| io(writer, source))?,
    };
    if bytes.len() as u128 > (1u128 << 53) {
        return Err(io(
            writer,
            std::io::Error::other("bytes-written output exceeds exact double range"),
        ));
    }
    replace(runtime, writer, selected, &bytes, &mut cooperation).await?;
    Ok(bytes.len())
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
    // These writers construct a single sheet. Preserve existing workbooks
    // until the writer can update a range without losing unrelated sheets.
    if is_xlsx(selected.path()) && writer.name != "parquetwrite" {
        match await_io(runtime, writer.name, selected.metadata()).await? {
            Ok(meta) if !meta.is_empty() => {
                return Err(io(
                    writer,
                    std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "Updating existing XLSX workbooks is unsupported. Choose a new file.",
                    ),
                ))
            }
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io(writer, e)),
            _ => {}
        }
    }
    let mut cooperation = TabularCooperation::new(runtime, writer.name);
    replace(runtime, writer, selected, bytes, &mut cooperation).await
}

async fn replace(
    runtime: Option<&RuntimeContext>,
    writer: WriterIdentity,
    selected: &TabularFsPath,
    bytes: &[u8],
    cooperation: &mut TabularCooperation<'_>,
) -> BuiltinResult<()> {
    let result =
        write_owner::safe_replace_file(runtime, cooperation, writer.name, selected, bytes).await;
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
