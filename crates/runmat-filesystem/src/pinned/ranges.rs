//! Bounded file handle over the selected immutable version. Keep a single
//! window so a byte-at-a-time parser does not need a request for every byte.

use crate::{
    workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES, FileHandle, FsFileType, FsMetadata,
    FsProvider,
};
use async_trait::async_trait;
use std::{
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::Arc,
};

pub(super) struct VersionRangeHandle {
    owner: Arc<dyn FsProvider>,
    path: PathBuf,
    version: String,
    snapshot: String,
    size: u64,
    position: u64,
    window_start: u64,
    window: Vec<u8>,
}

impl VersionRangeHandle {
    pub(super) fn new(
        owner: Arc<dyn FsProvider>,
        path: PathBuf,
        version: String,
        size: u64,
        snapshot: String,
    ) -> Self {
        Self {
            owner,
            path,
            version,
            snapshot,
            size,
            position: 0,
            window_start: 0,
            window: Vec::new(),
        }
    }

    fn needs_window(&self) -> bool {
        self.position < self.window_start
            || self.position - self.window_start >= self.window.len() as u64
    }

    fn next_window(&mut self) -> (u64, usize) {
        let max = MAX_WORKSPACE_HOST_PART_BYTES as u64;
        let start = (self.position / max) * max;
        // Drop the previous window before requesting the next one.
        self.window = Vec::new();
        (start, (self.size - start).min(max) as usize)
    }

    fn retain_window(&mut self, start: u64, length: usize, bytes: Vec<u8>) -> io::Result<()> {
        if bytes.len() != length {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "immutable range length mismatch",
            ));
        }
        self.window = bytes;
        self.window_start = start;
        Ok(())
    }

    fn read_window(&mut self, output: &mut [u8]) -> usize {
        let start = (self.position - self.window_start) as usize;
        let source = &self.window[start..];
        let length = output.len().min(source.len());
        output[..length].copy_from_slice(&source[..length]);
        self.position += length as u64;
        length
    }

    fn eof(&self, output: &[u8]) -> bool {
        output.is_empty() || self.position >= self.size
    }
}

impl Read for VersionRangeHandle {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.eof(output) {
            return Ok(0);
        }
        if self.needs_window() {
            let (start, length) = self.next_window();
            let bytes = self.owner.read_version_range_sync(
                &self.path,
                &self.version,
                self.size,
                &self.snapshot,
                start,
                length,
            )?;
            self.retain_window(start, length, bytes)?;
        }
        Ok(self.read_window(output))
    }
}

impl Seek for VersionRangeHandle {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        let position = match from {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.size.checked_add_signed(delta),
        }
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "invalid immutable file seek"))?;
        self.position = position;
        Ok(position)
    }
}

impl Write for VersionRangeHandle {
    fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
        Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "execution inputs are immutable",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[async_trait(?Send)]
impl FileHandle for VersionRangeHandle {
    async fn read_async(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.eof(output) {
            return Ok(0);
        }
        if self.needs_window() {
            let (start, length) = self.next_window();
            let bytes = self
                .owner
                .read_version_range(
                    &self.path,
                    &self.version,
                    self.size,
                    &self.snapshot,
                    start,
                    length,
                )
                .await?;
            self.retain_window(start, length, bytes)?;
        }
        Ok(self.read_window(output))
    }

    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new(FsFileType::File, self.size, None, true))
    }
}
