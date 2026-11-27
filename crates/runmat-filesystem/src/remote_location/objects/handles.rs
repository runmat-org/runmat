//! Open file handles and staged outputs over one object.

use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use async_trait::async_trait;

use super::{offload, ObjectApi, Objects, BLOCK_BYTES};
use crate::remote_location::{changed, RemoteLocation};
use crate::{FileHandle, FsFileType, FsMetadata, FsPublicationFailure, FsStagedOutput};

/// A staged replacement: bytes collect in memory and publish with one upload,
/// so a failed upload leaves the previous object in place.
pub(super) struct StagedObject {
    objects: Arc<Objects>,
    location: RemoteLocation,
    data: Vec<u8>,
}

impl StagedObject {
    pub(super) fn new(objects: Arc<Objects>, location: RemoteLocation) -> Self {
        Self {
            objects,
            location,
            data: Vec::new(),
        }
    }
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
            objects,
            location,
            data,
        } = *self;
        offload(&objects, move |objects| objects.write(&location, &data))
            .await
            .map_err(FsPublicationFailure::not_published)
    }
}

/// A read-only handle that fetches the object in blocks as it is read.
pub(super) struct ObjectReader {
    api: Arc<dyn ObjectApi>,
    location: RemoteLocation,
    metadata: FsMetadata,
    position: u64,
    block_start: u64,
    block: Vec<u8>,
}

impl ObjectReader {
    pub(super) fn new(
        api: Arc<dyn ObjectApi>,
        location: RemoteLocation,
        metadata: FsMetadata,
    ) -> Self {
        Self {
            api,
            location,
            metadata,
            position: 0,
            block_start: 0,
            block: Vec::new(),
        }
    }
}

impl Read for ObjectReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let size = self.metadata.len();
        if self.position >= size || buf.is_empty() {
            return Ok(0);
        }
        let block_end = self.block_start + self.block.len() as u64;
        if self.position < self.block_start || self.position >= block_end {
            let end = (self.position + BLOCK_BYTES).min(size);
            self.block = match self
                .api
                .get(&self.location.key, Some(self.position..end), None)?
            {
                Some((bytes, _)) => bytes,
                None => return Err(changed(&self.location)),
            };
            self.block_start = self.position;
            if self.block.is_empty() {
                return Ok(0);
            }
        }
        let offset = (self.position - self.block_start) as usize;
        let amount = (self.block.len() - offset).min(buf.len());
        buf[..amount].copy_from_slice(&self.block[offset..offset + amount]);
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
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "seek before start"))?;
        self.position = target;
        Ok(target)
    }
}

#[async_trait(?Send)]
impl FileHandle for ObjectReader {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(self.metadata.clone())
    }
}

/// A writable handle: the object's bytes in memory, uploaded as one object on
/// flush and on close.
pub(super) struct ObjectWriter {
    objects: Arc<Objects>,
    location: RemoteLocation,
    data: Vec<u8>,
    position: usize,
    append: bool,
    dirty: bool,
}

impl ObjectWriter {
    pub(super) fn new(
        objects: Arc<Objects>,
        location: RemoteLocation,
        data: Vec<u8>,
        append: bool,
        dirty: bool,
    ) -> Self {
        Self {
            objects,
            location,
            position: if append { data.len() } else { 0 },
            data,
            append,
            dirty,
        }
    }

    fn upload(&mut self) -> io::Result<()> {
        if self.dirty {
            self.objects.write(&self.location, &self.data)?;
            self.dirty = false;
        }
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
        }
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
        let location = self.location.clone();
        let data = self.data.clone();
        offload(&self.objects, move |objects| {
            objects.write(&location, &data)
        })
        .await?;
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
