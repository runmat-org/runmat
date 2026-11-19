//! Snapshot the primary viewer file through the selected filesystem.
use super::WebFileLocation;
use crate::context::{
    host_allocation::require_unbounded_workspace, selected_file_input::CapturedFileInput,
    RuntimeContext,
};
use crate::RuntimeError;
use std::{
    io,
    path::{Path, PathBuf},
};
use url::Url;

/// Bytes accepted by the selected filesystem. The source location is
/// presentation metadata, not authority to load it from a Window or OS.
pub struct SelectedWebDocument {
    bytes: Vec<u8>,
    source_path: PathBuf,
    requested_url: Option<Url>,
}

impl std::fmt::Debug for SelectedWebDocument {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SelectedWebDocument")
            .field("byte_count", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

impl SelectedWebDocument {
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    pub fn requested_url(&self) -> Option<&Url> {
        self.requested_url.as_ref()
    }
}

impl RuntimeContext {
    /// Prepare one local HTML Viewer file. Related asset reads need their
    /// own selected grants; the viewer cannot treat the path as an OS URL.
    pub async fn read_web_document(
        &self,
        location: &WebFileLocation<'_>,
        maximum_bytes: usize,
    ) -> Result<SelectedWebDocument, RuntimeError> {
        let require_workspace = || {
            require_unbounded_workspace(
                Some(self),
                "web",
                "the document transport requires an unbounded workspace",
            )
        };
        require_workspace()?;
        let response = self
            .cpu_cooperation()
            .await_cancellable(self.scope(async {
                let input = match location {
                    WebFileLocation::Path(path) => {
                        CapturedFileInput::capture(Path::new(path), "HTML Viewer")
                    }
                    WebFileLocation::AbsoluteFileUrl(url) => {
                        CapturedFileInput::capture_url(url, "HTML Viewer")
                    }
                }?;
                let bytes = input.read(maximum_bytes, true).await?;
                Ok::<_, io::Error>(SelectedWebDocument {
                    bytes,
                    source_path: input.path().to_owned(),
                    requested_url: match location {
                        WebFileLocation::Path(_) => None,
                        WebFileLocation::AbsoluteFileUrl(url) => Some(url.clone()),
                    },
                })
            }))
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))?
            .map_err(document_error)?;
        require_workspace()?;
        Ok(response)
    }
}

fn document_error(source: io::Error) -> RuntimeError {
    crate::build_runtime_error(format!(
        "web: could not read the selected document: {source}"
    ))
    .with_builtin("web")
    .with_identifier("RunMat:web:DocumentReadFailed")
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_filesystem::{FsProvider, MemoryFsProvider};
    use std::{rc::Rc, sync::Arc};

    #[test]
    fn web_document_resolves_under_the_selected_provider_without_loading_a_url() {
        let _storage_guard = runmat_filesystem::provider_override_lock();
        let provider = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
        let _selected = runmat_filesystem::replace_provider(provider.clone());
        runmat_filesystem::set_current_dir("/workspace").unwrap();
        let path = Path::new("/workspace/a b.html");
        block_on(provider.write(path, b"<p>selected</p>")).unwrap();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let url = Url::parse("file:///workspace/a%20b.html#section").unwrap();
        let file = WebFileLocation::AbsoluteFileUrl(url);
        let result = block_on(runtime.read_web_document(&file, 32)).unwrap();
        assert_eq!(result.bytes(), b"<p>selected</p>");
        assert_eq!(result.source_path(), path);
        assert_eq!(result.requested_url().unwrap().fragment(), Some("section"));
        let relative = WebFileLocation::Path("a b.html");
        assert_eq!(
            block_on(runtime.read_web_document(&relative, 32))
                .unwrap()
                .bytes(),
            result.bytes()
        );
        assert!(block_on(runtime.read_web_document(&file, 3)).is_err());
        for url in [
            "file://remote/workspace/a%20b.html",
            "file:///workspace%2Fa%20b.html",
            "file:///workspace/a%00b.html",
            "file:///workspace/a%_b.html",
        ] {
            let invalid = WebFileLocation::AbsoluteFileUrl(Url::parse(url).unwrap());
            assert_eq!(
                block_on(runtime.read_web_document(&invalid, 32))
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:web:DocumentReadFailed")
            );
        }
    }
}
