//! Positional caller-buffer I/O over one already opened disposable object.
//! This module does not select a provider, open a path, or provision storage.

use crate::{
    workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES, FsFilePayloadContract, FsResourceContract,
    FsResourceLeaseHandle,
};
use std::io::{self, ErrorKind};

#[cfg(target_arch = "wasm32")]
pub(super) mod view;

/// Implemented by the selected execution worker, for an exclusive object in
/// its disposable scratch namespace. No live-project file may implement this
/// admission. Reads and writes must use the provided range without retaining
/// a private payload-sized copy.
pub(crate) trait ScratchBacking: Send + Sync {
    /// An opaque backing supplies its own captured worker authority. The
    /// caller cannot pair the bytes with a lease from a different instance.
    fn resource_lease(&self) -> Option<FsResourceLeaseHandle>;
    fn existing_extent(&self) -> io::Result<u64>;
    fn read_at(&mut self, offset: u64, output: &mut [u8]) -> io::Result<usize>;
    fn write_at(&mut self, offset: u64, input: &[u8]) -> io::Result<usize>;
    fn flush(&mut self) -> io::Result<()>;

    /// Retire synchronous access immediately. A backend may schedule removal
    /// of precisely its original scratch object on the same worker.
    fn close(self: Box<Self>) -> io::Result<()>;
}

/// The issuing worker must provide a lease for the original generation and
/// cancellation signal. An ordinary cloud provider or a mutable "current
/// worker" reference is not evidence for this local backing.
pub(crate) struct SelectedScratch {
    backing: Option<Box<dyn ScratchBacking>>,
    lease: Option<(FsResourceLeaseHandle, FsResourceContract)>,
    maximum_extent: u64,
    extent: u64,
}

impl SelectedScratch {
    /// Consume, rather than reopen, a pre-opened scratch object. The caller
    /// provisions it before entering the synchronous artifact operation; the
    /// storage allowance is independent of network and resident byte limits.
    pub(crate) fn admit(backing: Box<dyn ScratchBacking>, maximum_extent: u64) -> io::Result<Self> {
        let lease = backing.resource_lease().map(|lease| {
            let contract = lease.lease().contract();
            (lease, contract)
        });
        let mut scratch = Self {
            backing: Some(backing),
            lease,
            maximum_extent,
            extent: 0,
        };
        if maximum_extent == 0
            || scratch.lease.as_ref().is_none_or(|(_, contract)| {
                contract.opened_input_handle != Some(FsFilePayloadContract::CallerOwnedBuffer)
                    || contract.opened_output_handle
                        != Some(FsFilePayloadContract::CallerOwnedBuffer)
            })
        {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "browser scratch has no bounded storage lease",
            ));
        }
        if scratch.checked(|backing| backing.existing_extent())? != 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "browser scratch object is not new and empty",
            ));
        }
        Ok(scratch)
    }

    pub(super) fn extent(&mut self) -> io::Result<u64> {
        self.check()?;
        Ok(self.extent)
    }

    #[cfg(target_arch = "wasm32")]
    fn check_write_end(&mut self, end: u64) -> io::Result<()> {
        self.check()?;
        if end > self.maximum_extent {
            return Err(invalid("browser scratch write exceeds its allowance"));
        }
        Ok(())
    }

    /// Read only one window. Callers can supply large slices, but the backing
    /// never receives more than one protocol-sized part or any unwritten byte.
    pub(super) fn read_at(&mut self, offset: u64, output: &mut [u8]) -> io::Result<usize> {
        self.check()?;
        let available = self
            .extent
            .checked_sub(offset)
            .ok_or_else(|| invalid("browser scratch read exceeds its extent"))?;
        let length = bounded_len(output.len(), available);
        if length == 0 {
            return Ok(0);
        }
        let output = &mut output[..length];
        match self.checked(|backing| backing.read_at(offset, output)) {
            Ok(read) if read > 0 && read <= length => Ok(read),
            outcome => {
                output.fill(0);
                let _ = self.retire();
                Err(outcome.err().unwrap_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidData,
                        "browser scratch returned an invalid read count",
                    )
                }))
            }
        }
    }

    /// Append or overwrite one bounded window. This owner cannot write sparse
    /// holes or extend beyond the original allowance.
    pub(super) fn write_at(&mut self, offset: u64, input: &[u8]) -> io::Result<usize> {
        self.check()?;
        if offset > self.extent {
            return Err(invalid(
                "browser scratch write would leave an unwritten hole",
            ));
        }
        if input.is_empty() {
            return Ok(0);
        }
        let available = self
            .maximum_extent
            .checked_sub(offset)
            .ok_or_else(|| invalid("browser scratch write exceeds its allowance"))?;
        let length = bounded_len(input.len(), available);
        if length == 0 {
            return Err(invalid("browser scratch write exceeds its allowance"));
        }
        let count = self.checked(|backing| backing.write_at(offset, &input[..length]))?;
        if count == 0 || count > length {
            let _ = self.retire();
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "browser scratch returned an invalid write count",
            ));
        }
        self.extent = self.extent.max(offset + count as u64);
        Ok(count)
    }

    pub(super) fn flush(&mut self) -> io::Result<()> {
        self.checked(|backing| backing.flush())
    }

    /// Teardown must always target the original instance, even after its
    /// generation is no longer current. Take it before invoking the host so
    /// an uncertain close cannot be repeated on this or another owner.
    pub(super) fn retire(&mut self) -> io::Result<()> {
        let result = self
            .backing
            .take()
            .map(|backing| backing.close())
            .transpose();
        self.lease = None;
        result.map(|_| ())
    }

    fn check(&mut self) -> io::Result<()> {
        if self.backing.is_some()
            && self.lease.as_ref().is_some_and(|(lease, contract)| {
                lease.lease().is_valid()
                    && lease.lease().contract() == *contract
                    && lease.lease().is_valid()
            })
        {
            return Ok(());
        }
        let _ = self.retire();
        Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "browser scratch lease is no longer current",
        ))
    }

    fn checked<T>(
        &mut self,
        operation: impl FnOnce(&mut dyn ScratchBacking) -> io::Result<T>,
    ) -> io::Result<T> {
        self.check()?;
        let result = operation(self.backing.as_deref_mut().expect("checked scratch object"));
        self.check()?;
        if result.is_err() {
            // After a backing error its actual extent may no longer match the
            // logical extent. Never continue the transaction with it.
            let _ = self.retire();
        }
        result
    }
}

impl Drop for SelectedScratch {
    fn drop(&mut self) {
        let _ = self.retire();
    }
}

fn bounded_len(requested: usize, available: u64) -> usize {
    requested
        .min(MAX_WORKSPACE_HOST_PART_BYTES)
        .min(usize::try_from(available).unwrap_or(usize::MAX))
}

fn invalid(detail: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, detail)
}

#[cfg(test)]
mod tests;
