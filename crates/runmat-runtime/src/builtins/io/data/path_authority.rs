//! One filesystem and working-directory authority for a public data path call.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_filesystem::{self as fs, FsProvider};

use crate::data::{data_error, data_error_with_source};
use crate::BuiltinResult;

pub(super) struct DataPathAuthority {
    provider: Arc<dyn FsProvider>,
    cwd: Option<PathBuf>,
}

impl DataPathAuthority {
    /// The parsed path set is fixed before any filesystem effect. Absolute-only
    /// calls do not need a working directory, including when it is unavailable.
    pub(super) fn capture(paths: &[impl AsRef<Path>]) -> BuiltinResult<Self> {
        let paths = paths
            .iter()
            .map(|path| path.as_ref())
            .collect::<Vec<&Path>>();
        let (provider, cwd) = fs::capture_provider_for_paths(&paths).map_err(|source| {
            data_error_with_source(
                format!("data: failed to capture current directory: {source}"),
                source,
            )
        })?;
        Ok(Self { provider, cwd })
    }

    #[cfg(test)]
    fn capture_with(
        paths: &[impl AsRef<Path>],
        absolute_provider: impl FnOnce() -> Arc<dyn FsProvider>,
        relative_provider_and_dir: impl FnOnce() -> std::io::Result<(Arc<dyn FsProvider>, PathBuf)>,
    ) -> BuiltinResult<Self> {
        let provider = absolute_provider();
        if paths
            .iter()
            .all(|path| provider.path_namespace().is_absolute(path.as_ref()))
        {
            return Ok(Self {
                provider,
                cwd: None,
            });
        }
        let (provider, cwd) = relative_provider_and_dir().map_err(|source| {
            data_error_with_source(
                format!("data: failed to capture current directory: {source}"),
                source,
            )
        })?;
        Ok(Self {
            provider,
            cwd: Some(cwd),
        })
    }

    pub(super) fn resolve(&self, path: impl AsRef<Path>) -> BuiltinResult<PathBuf> {
        let path = path.as_ref();
        if self.provider.path_namespace().is_absolute(path) {
            Ok(path.to_path_buf())
        } else {
            self.cwd.as_ref().map(|cwd| cwd.join(path)).ok_or_else(|| {
                data_error("data: relative path was not included in captured authority")
            })
        }
    }

    pub(super) fn provider(&self) -> &dyn FsProvider {
        self.provider.as_ref()
    }

    pub(super) fn provider_arc(&self) -> &Arc<dyn FsProvider> {
        &self.provider
    }

    /// A recursive copy into its own tree would discover the destination it
    /// just created and recurse without bound. Canonicalize the source and the
    /// destination's existing prefixes through this same provider so
    /// symlink aliases and `..` components cannot evade the pre-effect check.
    pub(super) async fn admit_tree_destination(
        &self,
        source: &Path,
        destination: &Path,
    ) -> BuiltinResult<()> {
        let source_canonical = self.provider.canonicalize(source).await.map_err(|cause| {
            data_error_with_source(
                format!(
                    "data: failed to resolve source '{}': {cause}",
                    source.display()
                ),
                cause,
            )
        })?;
        let destination_canonical = self.canonical_destination(destination).await?;
        if destination_canonical.starts_with(&source_canonical) {
            return Err(data_error(
                "data: destination must not be the source dataset or one of its descendants",
            ));
        }
        Ok(())
    }

    async fn canonical_destination(&self, destination: &Path) -> BuiltinResult<PathBuf> {
        let root = destination
            .ancestors()
            .last()
            .ok_or_else(|| data_error("data: destination has no filesystem root"))?;
        let mut canonical = self.provider.canonicalize(root).await.map_err(|cause| {
            data_error_with_source(
                format!(
                    "data: failed to resolve destination root '{}': {cause}",
                    root.display()
                ),
                cause,
            )
        })?;
        let suffix = destination
            .strip_prefix(root)
            .map_err(|_| data_error("data: destination is outside its filesystem root"))?;
        for component in suffix.components() {
            match component {
                std::path::Component::CurDir => {}
                std::path::Component::Normal(part) => {
                    canonical.push(part);
                    canonical = self.canonicalize_if_existing(&canonical).await?;
                }
                std::path::Component::ParentDir => {
                    if !canonical.pop() {
                        return Err(data_error("data: destination escapes filesystem root"));
                    }
                    canonical = self.canonicalize_if_existing(&canonical).await?;
                }
                std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                    return Err(data_error("data: destination has an invalid path suffix"));
                }
            }
        }
        Ok(canonical)
    }

    async fn canonicalize_if_existing(&self, path: &Path) -> BuiltinResult<PathBuf> {
        match self.provider.canonicalize(path).await {
            Ok(path) => Ok(path),
            Err(cause) if cause.kind() == std::io::ErrorKind::NotFound => Ok(path.to_path_buf()),
            Err(cause) => Err(data_error_with_source(
                format!(
                    "data: failed to resolve destination '{}': {cause}",
                    path.display()
                ),
                cause,
            )),
        }
    }
}

#[cfg(test)]
mod tests;
