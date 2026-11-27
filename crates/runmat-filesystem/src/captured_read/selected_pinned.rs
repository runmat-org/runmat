//! Exact pinned directory paging and version ranges. Never consult outputs,
//! mounted dependencies, or a live filesystem as a fallback.
use super::*;
use crate::pinned::{PinnedContent, PinnedEntry, PinnedInputPage};
use futures::channel::oneshot;
use std::{ops::Range, pin::Pin, task::Poll};

impl SelectedPinnedInputView {
    fn pinned_provider(&self) -> io::Result<&Arc<PinnedFsProvider>> {
        self.scope
            .pinned_inputs
            .as_ref()
            .ok_or_else(pinned_scope_required)
    }

    async fn checked<T>(&self, future: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        let mut future = std::pin::pin!(future);
        poll_fn(|cx| {
            self.revalidate()?;
            let result = future.as_mut().poll(cx);
            self.revalidate()?;
            result
        })
        .await
    }

    /// Resolve one immutable manifest object using the captured working directory.
    pub async fn entry(&self, path: &Path) -> io::Result<PinnedEntry> {
        let absolute = self.resolve_path(path)?;
        self.checked(self.pinned_provider()?.explicit_entry(&absolute))
            .await
    }

    /// Read one validated page of immediate immutable children in inventory order.
    pub async fn children(&self, path: &Path, after: Option<&str>) -> io::Result<PinnedInputPage> {
        let absolute = self.resolve_path(path)?;
        self.checked(
            self.pinned_provider()?
                .explicit_directory_page(&absolute, after),
        )
        .await
    }

    /// Admit a version owned by this exact selection without reading file bytes.
    pub async fn file(&self, path: &Path) -> io::Result<SelectedPinnedFile<'_>> {
        let entry = self.entry(path).await?;
        let PinnedContent::File { version_id, size } = entry.content else {
            return Err(io::Error::new(
                io::ErrorKind::IsADirectory,
                "pinned input is a directory",
            ));
        };
        Ok(SelectedPinnedFile {
            input: self,
            path: PathBuf::from(entry.path),
            version_id,
            size,
        })
    }
}

pub struct SelectedPinnedFile<'a> {
    input: &'a SelectedPinnedInputView,
    path: PathBuf,
    version_id: String,
    size: u64,
}

pub struct SelectedPinnedFileIdentity<'a> {
    pub snapshot: &'a str,
    pub path: &'a Path,
    pub version: &'a str,
    pub size: u64,
}

impl<'input> SelectedPinnedFile<'input> {
    /// Metadata of the same provider selection that serves all file ranges.
    /// The identifiers do not convey a filesystem or version-read grant.
    pub fn identity(&self) -> io::Result<SelectedPinnedFileIdentity<'_>> {
        self.input.revalidate()?;
        Ok(SelectedPinnedFileIdentity {
            snapshot: self.input.pinned_provider()?.snapshot_identity(),
            path: &self.path,
            version: &self.version_id,
            size: self.size,
        })
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Observe the exact selected file name and physical byte extent without
    /// opening data or revealing the provider's internal version identifier.
    /// The selected owner must still be active even for metadata-only users.
    pub fn metadata(&self) -> io::Result<(&Path, u64)> {
        self.input.revalidate()?;
        Ok((&self.path, self.size))
    }

    /// Compare a later receipt to this inventory revision. Copying the
    /// revision alone confers no authority to issue or read a file.
    pub fn observed_revision(&self) -> io::Result<&str> {
        self.input.revalidate()?;
        Ok(&self.version_id)
    }

    /// Lend only this byte extent to a range consumer. The grant borrows the
    /// file and retains its distinct original input selection. Poll it under
    /// that scope and drop the revoker to retire it, even during a pending read.
    pub fn range_grant<'file>(
        &'file self,
        extent: Range<u64>,
    ) -> io::Result<(SelectedPinnedRangeGrant<'file, 'input>, PinnedRangeRevoker)> {
        self.input.revalidate()?;
        if extent.start > extent.end || extent.end > self.size {
            return Err(invalid_range());
        }
        let (revoke, revocation) = oneshot::channel();
        Ok((
            SelectedPinnedRangeGrant {
                file: self,
                extent,
                revocation,
            },
            PinnedRangeRevoker { _lifetime: revoke },
        ))
    }

    /// Read exactly one bounded range through the original selected provider.
    /// The provider must explicitly implement immutable range reads.
    pub async fn read_range(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        self.input
            .checked(self.input.pinned_provider()?.read_selected_version_range(
                &self.path,
                &self.version_id,
                self.size,
                offset,
                length,
            ))
            .await
    }

    /// This exact selected provider supports a caller-owned destination
    /// without an intermediate payload or asynchronous provider allocation.
    pub fn supports_range_into(&self) -> io::Result<bool> {
        self.input.revalidate()?;
        Ok(self
            .input
            .pinned_provider()?
            .supports_selected_version_range_into(&self.path))
    }

    /// Fill a bounded region from the original file receipt. A caller must
    /// not publish the destination if the selected authority changes.
    pub fn read_range_into(&self, offset: u64, destination: &mut [u8]) -> io::Result<()> {
        self.input.revalidate()?;
        let result = self
            .input
            .pinned_provider()?
            .read_selected_version_range_into(
                &self.path,
                &self.version_id,
                self.size,
                offset,
                destination,
            );
        self.input.revalidate()?;
        result
    }
}

/// One active request at a time on one admitted extent. No caller-supplied
/// path, snapshot, provider or file version can enter this interface.
pub struct SelectedPinnedRangeGrant<'file, 'input> {
    file: &'file SelectedPinnedFile<'input>,
    extent: Range<u64>,
    revocation: oneshot::Receiver<()>,
}

/// Dropping this owner permanently revokes its grant and wakes a pending read.
#[must_use = "retain the revoker while ranges may be read"]
pub struct PinnedRangeRevoker {
    _lifetime: oneshot::Sender<()>,
}

impl SelectedPinnedRangeGrant<'_, '_> {
    /// Read one provider-bounded part of the granted extent.
    pub async fn read_range(&mut self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let end = u64::try_from(length)
            .ok()
            .and_then(|length| offset.checked_add(length));
        if offset < self.extent.start || end.is_none_or(|end| end > self.extent.end) {
            return Err(invalid_range());
        }
        let mut read = std::pin::pin!(self.file.read_range(offset, length));
        let revocation = &mut self.revocation;
        poll_fn(|cx| {
            if revocation.try_recv().is_err() {
                return Poll::Ready(Err(revoked_range()));
            }
            match read.as_mut().poll(cx) {
                Poll::Ready(result) if revocation.try_recv().is_ok() => Poll::Ready(result),
                Poll::Ready(_) => Poll::Ready(Err(revoked_range())),
                Poll::Pending if Pin::new(&mut *revocation).poll(cx).is_ready() => {
                    Poll::Ready(Err(revoked_range()))
                }
                Poll::Pending => Poll::Pending,
            }
        })
        .await
    }
}

fn invalid_range() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "immutable input range exceeds its grant",
    )
}

fn revoked_range() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "immutable input range grant was revoked",
    )
}
