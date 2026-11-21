//! Exact pinned directory paging and version ranges. Never consult outputs,
//! mounted dependencies, or a live filesystem as a fallback.
use super::*;
use crate::pinned::{PinnedContent, PinnedEntry, PinnedInputPage};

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

impl SelectedPinnedFile<'_> {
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
}
