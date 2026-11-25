//! File handles and staged outputs over one storage object.

use std::io::{self, Read, Seek, SeekFrom, Write};

use async_trait::async_trait;
use opendal::Operator;

use super::{block, put, spawn, store_error, CHUNK_BYTES};
use crate::remote_location::RemoteLocation;
use crate::{FileHandle, FsFileType, FsMetadata, FsPublicationFailure, FsStagedOutput};

/// A staged replacement: bytes collect locally and publish with one upload.
pub(super) struct StagedObject {
    pub(super) operator: Operator,
    pub(super) location: RemoteLocation,
    pub(super) data: Vec<u8>,
}

#[async_trait(?Send)]
impl FsStagedOutput for StagedObject {
    async fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.data.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    async fn flush_and_sync(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn publish(self: Box<Self>) -> Result<(), FsPublicationFailure> {
        let StagedObject {
            operator,
            location,
            data,
        } = *self;
        // A failed single upload leaves the previous object in place.
        spawn(put(operator, location, data))
            .await
            .map_err(FsPublicationFailure::not_published)
    }
}

/// A read-only handle that fetches the object in blocks as it is read.
pub(super) struct ObjectReader {
    operator: Operator,
    location: RemoteLocation,
    metadata: FsMetadata,
    position: u64,
    block_start: u64,
    block: Vec<u8>,
}

impl ObjectReader {
    pub(super) fn new(operator: Operator, location: RemoteLocation, metadata: FsMetadata) -> Self {
        Self {
            operator,
            location,
            metadata,
            position: 0,
            block_start: 0,
            block: Vec::new(),
        }
    }

    fn fill(&mut self) -> io::Result<()> {
        let len = self.metadata.len();
        let start = self.position;
        let end = (start + CHUNK_BYTES as u64).min(len);
        let (op, location) = (self.operator.clone(), self.location.clone());
        self.block = block(async move {
            op.read_with(&location.key)
                .range(start..end)
                .await
                .map(|buffer| buffer.to_vec())
                .map_err(|err| store_error(&location, err))
        })?;
        self.block_start = start;
        Ok(())
    }
}

impl Read for ObjectReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() || self.position >= self.metadata.len() {
            return Ok(0);
        }
        let in_block = self.position >= self.block_start
            && self.position < self.block_start + self.block.len() as u64;
        if !in_block {
            self.fill()?;
        }
        let offset = (self.position - self.block_start) as usize;
        let available = &self.block[offset..];
        let amount = available.len().min(buf.len());
        buf[..amount].copy_from_slice(&available[..amount]);
        self.position += amount as u64;
        Ok(amount)
    }
}

impl Write for ObjectReader {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("'{}' was not opened for writing", self.location),
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Seek for ObjectReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => self.metadata.len().checked_add_signed(offset),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        };
        self.position = target
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        Ok(self.position)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectReader {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(self.metadata.clone())
    }
}

/// A writable handle: the object's bytes live in memory and upload as one
/// object on flush and on close.
pub(super) struct ObjectWriter {
    pub(super) operator: Operator,
    pub(super) location: RemoteLocation,
    pub(super) data: Vec<u8>,
    pub(super) position: usize,
    pub(super) append: bool,
    pub(super) dirty: bool,
}

impl ObjectWriter {
    fn upload(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let (op, location, data) = (
            self.operator.clone(),
            self.location.clone(),
            self.data.clone(),
        );
        block(put(op, location, data))?;
        self.dirty = false;
        Ok(())
    }
}

impl Read for ObjectWriter {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let start = self.position.min(self.data.len());
        let amount = (self.data.len() - start).min(buf.len());
        buf[..amount].copy_from_slice(&self.data[start..start + amount]);
        self.position = start + amount;
        Ok(amount)
    }
}

impl Write for ObjectWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.append {
            self.position = self.data.len();
        }
        let end = self.position + buf.len();
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.position..end].copy_from_slice(buf);
        self.position = end;
        self.dirty = true;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.upload()
    }
}

impl Seek for ObjectWriter {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::End(offset) => (self.data.len() as u64).checked_add_signed(offset),
            SeekFrom::Current(offset) => (self.position as u64).checked_add_signed(offset),
        };
        let target = target
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        self.position = usize::try_from(target)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "seek out of range"))?;
        Ok(target)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectWriter {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(
            FsFileType::File,
            self.data.len() as u64,
            None,
            false,
        ))
    }

    async fn flush_async(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let (op, location, data) = (
            self.operator.clone(),
            self.location.clone(),
            self.data.clone(),
        );
        spawn(put(op, location, data)).await?;
        self.dirty = false;
        Ok(())
    }
}

impl Drop for ObjectWriter {
    fn drop(&mut self) {
        if let Err(err) = self.upload() {
            log::error!("upload of '{}' failed on close: {err}", self.location);
        }
    }
}
