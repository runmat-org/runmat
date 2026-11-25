//! Pinned reads of remote objects.
//!
//! A run's input inventory records each object's version id: the service's
//! ETag (`etag:<value>`) where it has one, else the modification time and
//! length (`mtime:<nanoseconds>:<length>`, HDFS). A pinned read sends the
//! ETag as `If-Match` where the service supports conditional reads; else it
//! compares the current version before and after the read. Either way a
//! changed or deleted object fails the read instead of returning new bytes.

use std::io;
use std::ops::Range;

use opendal::{ErrorKind as StoreErrorKind, Metadata, Operator};

use super::super::{changed, RemoteLocation};
use super::store_error;

fn version_of(location: &RemoteLocation, meta: &Metadata) -> io::Result<String> {
    if let Some(etag) = meta.etag().filter(|etag| !etag.is_empty()) {
        return Ok(format!("etag:{etag}"));
    }
    let modified = meta.last_modified().and_then(|time| {
        let time: std::time::SystemTime = time.into();
        time.duration_since(std::time::UNIX_EPOCH)
            .ok()
            .map(|since| since.as_nanos())
    });
    match modified {
        Some(nanos) => Ok(format!("mtime:{nanos}:{}", meta.content_length())),
        None => Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("'{location}' has no version or modification time to pin"),
        )),
    }
}

/// The current version id and size of an object.
pub(super) async fn current(op: &Operator, location: &RemoteLocation) -> io::Result<(String, u64)> {
    let meta = op
        .stat(&location.key)
        .await
        .map_err(|err| store_error(location, err))?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::IsADirectory,
            format!("'{location}' is a folder"),
        ));
    }
    Ok((version_of(location, &meta)?, meta.content_length()))
}

/// The byte range `offset..offset + length`, inside an object of `size`.
pub(super) fn extent(size: u64, offset: u64, length: usize) -> io::Result<Range<u64>> {
    offset
        .checked_add(length as u64)
        .filter(|end| *end <= size)
        .map(|end| offset..end)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "pinned input range exceeds its recorded size",
            )
        })
}

async fn unchanged(
    op: &Operator,
    location: &RemoteLocation,
    version: &str,
    size: u64,
) -> io::Result<()> {
    match current(op, location).await {
        Ok((current, length)) if current == version && length == size => Ok(()),
        Ok(_) => Err(changed(location)),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Err(changed(location)),
        Err(err) => Err(err),
    }
}

/// Read `range` of the recorded version, or fail with the pinned-input
/// "changed" error when the object no longer has it.
pub(super) async fn read(
    op: &Operator,
    location: &RemoteLocation,
    version: &str,
    size: u64,
    range: Range<u64>,
) -> io::Result<Vec<u8>> {
    let expected = (range.end - range.start) as usize;
    let conditional = op.info().full_capability().read_with_if_match;
    let bytes = match version.strip_prefix("etag:") {
        Some(etag) if conditional => {
            if range.is_empty() {
                unchanged(op, location, version, size).await?;
                return Ok(Vec::new());
            }
            match op
                .read_with(&location.key)
                .range(range)
                .if_match(etag)
                .await
            {
                Ok(buffer) => buffer.to_vec(),
                Err(err)
                    if matches!(
                        err.kind(),
                        StoreErrorKind::ConditionNotMatch | StoreErrorKind::NotFound
                    ) =>
                {
                    return Err(changed(location))
                }
                Err(err) => return Err(store_error(location, err)),
            }
        }
        _ => {
            unchanged(op, location, version, size).await?;
            let bytes = if range.is_empty() {
                Vec::new()
            } else {
                op.read_with(&location.key)
                    .range(range)
                    .await
                    .map_err(|err| store_error(location, err))?
                    .to_vec()
            };
            unchanged(op, location, version, size).await?;
            bytes
        }
    };
    if bytes.len() != expected {
        return Err(changed(location));
    }
    Ok(bytes)
}
