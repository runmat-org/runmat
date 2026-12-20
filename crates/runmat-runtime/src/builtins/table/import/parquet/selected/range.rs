//! Selected physical input bytes. Arrow adoption and decoding remain a
//! separate allocation boundary from the exact range backing.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostControlVec,
};
use bytes::Bytes;
use runmat_filesystem::workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES;
use std::ops::Range;

pub(super) async fn read_range(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    file: &DatastoreFile<'_>,
    range: &Range<u64>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Bytes> {
    // Bytes/Arrow can allocate their own owners independently of the payload.
    require_ordinary(runtime, allocation)?;
    check()?;
    let file = match file {
        DatastoreFile::Pinned(file) => file,
        DatastoreFile::Native { handle, size, .. } => {
            use std::io::{Read, Seek, SeekFrom};
            let extent = checked_extent(*size, range)?;
            let mut result = runmat_value::exact_capacity_vec(extent)
                .map_err(|cause| admission(runtime, cause.into()))?;
            let mut cooperation = runtime.cpu_cooperation();
            while result.len() < extent {
                check()?;
                let offset = result.len();
                let count = (extent - offset).min(MAX_WORKSPACE_HOST_PART_BYTES);
                result.resize(offset + count, 0u8);
                {
                    let mut reader = handle
                        .lock()
                        .map_err(|_| decode("Parquet file lock poisoned"))?;
                    reader
                        .seek(SeekFrom::Start(range.start + offset as u64))
                        .map_err(range_error)?;
                    reader
                        .read_exact(&mut result[offset..])
                        .map_err(range_error)?;
                }
                cooperation
                    .checkpoint(count as u64)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
            check()?;
            return Ok(Bytes::from(result));
        }
    };
    if file.supports_range_into().map_err(range_error)? {
        let bytes = read_admitted_range(runtime, allocation, file, range, check).await?;
        check()?;
        return bytes
            .into_unmanaged_vec()
            .map(Bytes::from)
            .ok_or_else(|| decode("Arrow cannot own managed Parquet range backing"));
    }
    let extent = checked_extent(file.size(), range)?;
    let (mut grant, _revoker) = file.range_grant(range.clone()).map_err(range_error)?;
    let mut cursor = range.start;
    if extent <= MAX_WORKSPACE_HOST_PART_BYTES {
        let bytes = grant
            .read_range(cursor, extent)
            .await
            .map_err(range_error)?;
        check()?;
        return Ok(Bytes::from(bytes));
    }
    let mut result = runmat_value::exact_capacity_vec(extent)
        .map_err(|cause| admission(runtime, cause.into()))?;
    while cursor != range.end {
        check()?;
        let count = (range.end - cursor).min(MAX_WORKSPACE_HOST_PART_BYTES as u64) as usize;
        let part = grant.read_range(cursor, count).await.map_err(range_error)?;
        check()?;
        result.extend(part);
        cursor += count as u64;
    }
    Ok(Bytes::from(result))
}

/// Own the complete physical range before its first provider access. The
/// provider writes each bounded part into this backing without a second
/// payload. The live claim follows the returned range until it is dropped.
pub(in crate::builtins::table) async fn read_admitted_range(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    file: &SelectedPinnedFile<'_>,
    range: &Range<u64>,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<HostControlVec<u8>> {
    let checkpoint = || {
        allocation
            .check(runtime)
            .map_err(|cause| admission(runtime, cause))?;
        check()
    };
    checkpoint()?;
    let extent = checked_extent(file.size(), range)?;
    if !file.supports_range_into().map_err(range_error)? {
        return Err(range_error(std::io::ErrorKind::Unsupported.into()));
    }
    let owner = allocation.control_owner();
    let mut result = HostControlVec::with_capacity(extent, owner.as_ref())
        .map_err(|cause| admission(runtime, cause))?;
    let mut cursor = range.start;
    let mut cooperation = runtime.cpu_cooperation();
    while cursor != range.end {
        checkpoint()?;
        let count = (range.end - cursor).min(MAX_WORKSPACE_HOST_PART_BYTES as u64) as usize;
        let part = result
            .append_zeroed(count)
            .map_err(|cause| admission(runtime, cause))?;
        file.read_range_into(cursor, part).map_err(range_error)?;
        checkpoint()?;
        cursor += count as u64;
        cooperation
            .checkpoint(count as u64)
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
    }
    checkpoint()?;
    Ok(result)
}

fn checked_extent(size: u64, range: &Range<u64>) -> BuiltinResult<usize> {
    range
        .end
        .checked_sub(range.start)
        .filter(|extent| *extent != 0 && range.end <= size)
        .and_then(|extent| usize::try_from(extent).ok())
        .ok_or_else(|| decode("Parquet range is outside the selected file"))
}

fn range_error(source: std::io::Error) -> crate::RuntimeError {
    table_error_with_source(
        &TABLE_ERROR_UNSUPPORTED_FILE,
        format!("parquetDatastore: cannot read the exact selected range: {source}"),
        source,
    )
}

fn admission(runtime: &RuntimeContext, source: HostAllocationError) -> crate::RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:parquetDatastore:RangeAllocation",
        "parquetDatastore: exact selected input range",
        source,
    )
}
