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

    #[cfg(target_os = "linux")]
    #[test]
    fn local_web_document_retains_exact_assets_and_retires_selected_authority() {
        use super::super::WebDocumentResourcePath;
        use runmat_execution::{CancellationReason, CancellationSource};
        use runmat_filesystem::NativeFsProvider;
        use std::{fs, os::unix::fs::symlink};

        let _storage_guard = runmat_filesystem::provider_override_lock();
        let _selected = runmat_filesystem::replace_provider(Arc::new(NativeFsProvider));
        let cwd = runmat_filesystem::current_dir().unwrap();
        let scratch = tempfile::tempdir_in(&cwd).unwrap();
        let root = scratch.path().join("report");
        let outside = scratch.path().join("outside");
        fs::create_dir_all(root.join("assets")).unwrap();
        fs::create_dir(&outside).unwrap();
        let document = root.join("a b.html");
        let html = b"<link rel=\"stylesheet\" href=\"assets/style.css\">";
        let css = b"body { color: green; }";
        fs::write(&document, html).unwrap();
        fs::write(root.join("assets/style.css"), css).unwrap();
        fs::write(outside.join("foreign.css"), b"not selected").unwrap();
        symlink(&outside, root.join("outside")).unwrap();
        symlink(outside.join("foreign.css"), root.join("foreign.css")).unwrap();

        let cancellation = CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let mut url = Url::from_file_path(&document).unwrap();
        url.set_query(Some("mode=report"));
        url.set_fragment(Some("details"));
        let selected = WebFileLocation::AbsoluteFileUrl(url);
        let key = |value| WebDocumentResourcePath::from_decoded(value).unwrap();
        let asset = key("assets/style.css");
        let admitted = std::slice::from_ref(&asset);
        let exact_budget = html.len() + css.len();
        let prepared =
            block_on(runtime.prepare_local_web_document(&selected, admitted, exact_budget))
                .unwrap();
        assert_eq!(prepared.primary().as_path(), Path::new("a b.html"));
        assert_eq!(prepared.query(), Some("mode=report"));
        assert_eq!(prepared.fragment(), Some("details"));
        assert_eq!(
            prepared.resource(prepared.primary()).unwrap(),
            Some(&html[..])
        );
        assert_eq!(prepared.resource(&asset).unwrap(), Some(&css[..]));
        assert!(prepared.snapshot_for_local_origin(&runtime).is_ok());
        assert!(prepared.resource(&key("unlisted.css")).unwrap().is_none());
        assert!(block_on(runtime.prepare_local_web_document(
            &selected,
            admitted,
            exact_budget - 1,
        ))
        .is_err());
        for invalid in [
            "",
            "./a.css",
            "../foreign.css",
            "/foreign.css",
            "a//b",
            "a\\b",
        ] {
            assert!(WebDocumentResourcePath::from_decoded(invalid).is_err());
        }
        for unsafe_asset in [key("outside/foreign.css"), key("foreign.css")] {
            assert!(block_on(runtime.prepare_local_web_document(
                &selected,
                &[unsafe_asset],
                exact_budget,
            ))
            .is_err());
        }

        let relative = document.strip_prefix(&cwd).unwrap().to_str().unwrap();
        let second = block_on(runtime.prepare_local_web_document(
            &WebFileLocation::Path(relative),
            admitted,
            exact_budget,
        ))
        .unwrap();
        assert_eq!(second.resource(second.primary()).unwrap(), Some(&html[..]));
        second.retire();
        assert!(second.resource(&asset).is_err());

        let replacement = root.join("replacement");
        fs::write(&replacement, b"foreign primary").unwrap();
        fs::rename(replacement, &document).unwrap();
        fs::write(root.join("assets/style.css"), b"foreign CSS").unwrap();
        assert_eq!(
            prepared.resource(prepared.primary()).unwrap(),
            Some(&html[..])
        );
        assert_eq!(prepared.resource(&asset).unwrap(), Some(&css[..]));
        prepared.check_original_invocation(&runtime).unwrap();
        let rebound = runtime
            .clone()
            .with_cancellation_token(CancellationSource::new().token());
        assert!(prepared.check_original_invocation(&rebound).is_err());
        assert!(prepared.snapshot_for_local_origin(&rebound).is_err());
        {
            let _foreign = runmat_filesystem::replace_provider(Arc::new(
                MemoryFsProvider::with_current_dir("/workspace"),
            ));
            assert!(prepared.check_original_invocation(&runtime).is_err());
            assert!(block_on(runtime.prepare_local_web_document(
                &selected,
                admitted,
                exact_budget,
            ))
            .is_err());
        }

        let independent =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let old_directory =
            block_on(independent.prepare_local_web_document(&selected, admitted, exact_budget))
                .unwrap();
        assert!(prepared.check_original_invocation(&independent).is_err());
        let disposed = {
            let session =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            block_on(session.prepare_local_web_document(&selected, admitted, exact_budget)).unwrap()
        };
        assert!(disposed.resource(&asset).is_err());
        cancellation.cancel(CancellationReason::User);
        assert!(prepared.resource(&asset).is_err());
        let original = scratch.path().join("retired-report");
        fs::rename(&root, &original).unwrap();
        fs::create_dir_all(root.join("assets")).unwrap();
        fs::write(root.join("assets/style.css"), b"replacement directory").unwrap();
        assert!(old_directory.resource(&asset).is_err());
        fs::rename(&root, scratch.path().join("replacement-report")).unwrap();
        fs::rename(original, &root).unwrap();
        assert!(old_directory.resource(&asset).is_err());
    }

    #[cfg(all(target_os = "linux", feature = "linux-passive-web"))]
    #[tokio::test]
    async fn passive_local_web_document_intake_serves_its_exact_html_and_css_graph() {
        use super::super::WebDocumentResourcePath;
        use runmat_filesystem::NativeFsProvider;
        use runmat_process_host::local_document::LocalDocumentOrigin;
        use std::fs;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _storage_guard = runmat_filesystem::provider_override_lock();
        let _selected = runmat_filesystem::replace_provider(Arc::new(NativeFsProvider));
        let cwd = runmat_filesystem::current_dir().unwrap();
        let root = tempfile::tempdir_in(cwd).unwrap();
        let root = root.path();
        fs::create_dir_all(root.join("assets/theme")).unwrap();
        fs::create_dir(root.join("images")).unwrap();
        let primary = root.join("selected.html");
        let html =
            br##"<!doctype html><meta http-equiv="Content-Type" content="text/html; charset=utf-8">
<link rel="StyleSheet" href="./assets/main.css?v=1">
<style>.sample { background-image: url("images/logo%20blue.png") }</style>
<img src="images/logo&#32;blue.png"><a href="#summary">Summary</a>"##;
        let main_css = br#"@import "theme/report.css"; .sample {color: green}"#;
        let nested_css = br#"@import "../main.css"; .sample { border-image-source:url(../../images/logo%20blue.png) }"#;
        // One authored blue RGBA pixel, including PNG chunk checksums.
        let image = [
            0x89u8, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00,
            0x00, 0x1f, 0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x44, 0x41, 0x54, 0x78,
            0x9c, 0x63, 0x90, 0x73, 0xdb, 0xf2, 0x1f, 0x00, 0x03, 0xb6, 0x02, 0x18, 0xa2, 0x4c,
            0x8f, 0x22, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        fs::write(&primary, html).unwrap();
        fs::write(root.join("assets/main.css"), main_css).unwrap();
        fs::write(root.join("assets/theme/report.css"), nested_css).unwrap();
        fs::write(root.join("images/logo blue.png"), image).unwrap();
        fs::write(root.join("images/unused.png"), b"never admitted").unwrap();
        let outside = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
        fs::write(outside.path().join("foreign.png"), image).unwrap();
        fs::write(outside.path().join("foreign.css"), b"p { color: red }").unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("linked")).unwrap();
        std::os::unix::fs::symlink(outside.path().join("foreign.png"), root.join("linked.png"))
            .unwrap();

        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let mut url = Url::from_file_path(&primary).unwrap();
        url.set_query(Some("mode=passive"));
        url.set_fragment(Some("summary"));
        let location = WebFileLocation::AbsoluteFileUrl(url);
        let budget = html.len() + main_css.len() + nested_css.len() + image.len();
        assert!(runtime
            .prepare_passive_local_web_document(&location, budget - 1)
            .await
            .is_err());
        let prepared = Arc::new(
            runtime
                .prepare_passive_local_web_document(&location, budget)
                .await
                .unwrap(),
        );
        let selected = prepared.clone();
        let origin = LocalDocumentOrigin::bind(
            prepared.snapshot_for_local_origin(&runtime).unwrap(),
            prepared.query(),
            prepared.fragment(),
            move || selected.check_current().is_ok(),
        )
        .await
        .unwrap();
        let port = origin.address().port().unwrap();
        let prefix = origin.address().path().rsplit_once('/').unwrap().0;
        let get = |path: String| async move {
            let mut stream = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .await
                .unwrap();
            let message = format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(message.as_bytes()).await.unwrap();
            let mut response = Vec::new();
            stream.read_to_end(&mut response).await.unwrap();
            response
        };
        assert_eq!(origin.address().query(), Some("mode=passive"));
        assert_eq!(origin.address().fragment(), Some("summary"));
        for (resource, expected) in [
            ("selected.html?mode=passive", &html[..]),
            ("assets/main.css?v=1", &main_css[..]),
            ("assets/theme/report.css", &nested_css[..]),
            ("images/logo%20blue.png", &image[..]),
        ] {
            let response = get(format!("{prefix}/{resource}")).await;
            assert!(response.starts_with(b"HTTP/1.1 200"));
            assert!(response.ends_with(expected));
        }
        let key = WebDocumentResourcePath::from_decoded("images/unused.png").unwrap();
        assert!(prepared.resource(&key).unwrap().is_none());
        assert!(get(format!("{prefix}/images/unused.png"))
            .await
            .starts_with(b"HTTP/1.1 404"));
        // Retiring the lease closes the listener within one recheck interval.
        prepared.retire();
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        assert!(!origin.is_running());
        assert!(
            tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .await
                .is_err()
        );
        drop(origin);

        for rejected in [
            "<script>fetch('images/unused.png')</script>",
            "<img src='images/logo%20blue.png' onload='advance()'>",
            "<img src='images/%2e%2e/images/logo%20blue.png'>",
            "<img src='../outside.png'>",
            "<img src='https://example.invalid/remote.png'>",
            "<img srcset='images/logo%20blue.png 1x'>",
            "<meta charset='windows-1252'>",
            "<style>.sample {background-image:image-set('images/logo%20blue.png' 1x)}</style>",
            "<link rel='stylesheet' href='missing.css'>",
            "<img src='linked.png'>",
            "<img src='linked/foreign.png'>",
            "<link rel='stylesheet' href='linked/foreign.css'>",
            "<img src='images/..%2f..%2flinked.png'>",
        ] {
            fs::write(&primary, rejected).unwrap();
            assert!(
                runtime
                    .prepare_passive_local_web_document(&location, budget)
                    .await
                    .is_err(),
                "{rejected}"
            );
        }
    }
}
