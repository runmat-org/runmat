//! Execute the requested web route and prepare its exact output prefix.
use super::{
    unavailable, viewer_unavailable, ExternalWebLaunch, WebFileLocation, WebNavigation,
    WebViewerContent, WebViewerRequest,
};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
        HostAllocationError,
    },
    RuntimeContext,
};
use crate::execution::RootedValueSequence;
use crate::RuntimeError;
use runmat_value::{CharArray, Tensor, Value, ValueSequence};
use std::future::{poll_fn, Future};

impl RuntimeContext {
    /// Use the installed owner for all documented destination forms. Missing
    /// capabilities report an error before trying a different destination.
    /// Viewer outputs are admitted before committing any visible tab change.
    pub async fn execute_web_call<'a>(
        &self,
        args: impl IntoIterator<Item = &'a Value>,
        outputs: usize,
        maximum_document_bytes: usize,
    ) -> Result<RootedValueSequence, RuntimeError> {
        if outputs > 3 {
            return Err(invalid("expected zero to three outputs"));
        }
        require_unbounded_workspace(
            Some(self),
            "web",
            "web host transport and result projection require an unbounded workspace",
        )?;
        let mut args = args.into_iter();
        let first = args.next();
        let address = first.map(text_argument).transpose()?;
        let string_address = matches!(first, Some(Value::String(_) | Value::StringArray(_)));
        let options = args.map(text_argument).collect::<Result<Vec<_>, _>>()?;
        let request = WebNavigation::parse(address.as_deref(), options.iter().map(AsRef::as_ref))?;
        match request {
            WebNavigation::External(target) => {
                self.run_external_web_call(outputs, self.launch_external_web(target))
                    .await
            }
            WebNavigation::ExternalFile(location) => {
                self.run_external_web_call(outputs, self.launch_selected_web_file(&location))
                    .await
            }
            viewer => {
                let presenter = self.selected_web_viewer().ok_or_else(viewer_unavailable)?;
                let request = match viewer {
                    WebNavigation::BlankViewer => WebViewerRequest {
                        content: WebViewerContent::CurrentOrBlank,
                        options: Default::default(),
                    },
                    WebNavigation::InlineHtml(html, options) => {
                        if html.len() > maximum_document_bytes {
                            return Err(invalid("inline HTML exceeds the viewer byte limit"));
                        }
                        WebViewerRequest {
                            content: WebViewerContent::InlineHtml(html.to_owned()),
                            options,
                        }
                    }
                    WebNavigation::ViewerFile(location, options) => WebViewerRequest {
                        content: WebViewerContent::Document(
                            self.read_web_document(&location, maximum_document_bytes)
                                .await?,
                        ),
                        options,
                    },
                    WebNavigation::External(_) | WebNavigation::ExternalFile(_) => {
                        unreachable!("external routes were handled separately")
                    }
                };
                self.present_to_selected_web_viewer(
                    &presenter,
                    request,
                    outputs > 1,
                    |receiver, address| {
                        let address = || {
                            if string_address {
                                Value::string(address)
                            } else {
                                character(&address)
                            }
                        };
                        output_sequence(
                            self,
                            outputs,
                            0,
                            || receiver.expect("admitted Viewer receiver"),
                            address,
                        )
                    },
                )
                .await
            }
        }
    }

    async fn run_external_web_call(
        &self,
        outputs: usize,
        launch: impl Future<Output = Result<ExternalWebLaunch, RuntimeError>>,
    ) -> Result<RootedValueSequence, RuntimeError> {
        let admission = ExternalWebAdmission::capture(self, "web")?;
        // Admit the requested result before the browser can receive the request.
        // The launch acknowledgement then selects one already-rooted result.
        let opened = external_outputs(self, ExternalWebLaunch::Opened, outputs)?;
        let no_browser = external_outputs(self, ExternalWebLaunch::NoBrowser, outputs)?;
        let failed = external_outputs(self, ExternalWebLaunch::LaunchFailed, outputs)?;
        let status = admission.acknowledge(self, launch).await?;
        Ok(match status {
            ExternalWebLaunch::Opened => opened,
            ExternalWebLaunch::NoBrowser => no_browser,
            ExternalWebLaunch::LaunchFailed => failed,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn launch_selected_web_file(
        &self,
        location: &WebFileLocation<'_>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        let launcher = self
            .service_ports()
            .external_web()
            .filter(|_| self.execution_assignment().is_none())
            .filter(|launcher| launcher.supports_external_web_file());
        let host = self
            .service_ports()
            .host()
            .filter(|host| launcher.is_none() && host.supports_external_web_file());
        if launcher.is_none() && host.is_none() {
            return Err(unavailable());
        }
        #[cfg(all(target_os = "linux", feature = "linux-passive-web"))]
        if let Some(launcher) = launcher.as_ref().filter(|launcher| {
            launcher.supports_admitted_local_web_document() && is_html_location(location)
        }) {
            if let Some(document) = self.prepare_passive_web_document_or_file(location).await? {
                let document = std::sync::Arc::new(document);
                let status = self
                    .cpu_cooperation()
                    .await_cancellable(
                        launcher.launch_admitted_local_web_document(self, document.clone()),
                    )
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(Some(self)))?;
                if !matches!(status, Ok(ExternalWebLaunch::Opened)) {
                    document.retire();
                }
                return status;
            }
        }
        let file = self
            .scope(async { ExternalWebFile::capture(location) })
            .await?;
        let file = std::rc::Rc::new(file);
        let budget = self.cpu_cooperation();
        let cancellation = budget.cancellation_token();
        let status = budget
            .await_cancellable(async {
                file.check_current()?;
                let mut pending = if let Some(launcher) = launcher {
                    launcher.launch_external_web_file(file.clone(), cancellation)
                } else {
                    host.expect("selected file launcher or host")
                        .launch_external_web_file(file.clone())
                };
                poll_fn(|cx| {
                    file.check_current()?;
                    pending.as_mut().poll(cx)
                })
                .await
            })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))??;
        file.check_current()?;
        Ok(status)
    }

    #[cfg(target_arch = "wasm32")]
    async fn launch_selected_web_file(
        &self,
        _location: &WebFileLocation<'_>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        Err(unavailable())
    }
}

/// `web(file)` serves `.html`/`.htm` documents from the passive local origin.
#[cfg(all(target_os = "linux", feature = "linux-passive-web"))]
fn is_html_location(location: &WebFileLocation<'_>) -> bool {
    let path = match location {
        WebFileLocation::Path(path) => std::path::Path::new(path).to_path_buf(),
        WebFileLocation::AbsoluteFileUrl(url) => std::path::PathBuf::from(url.path()),
    };
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("html") || extension.eq_ignore_ascii_case("htm")
        })
}

/// Observe a browser submission only under the original invocation.
pub(super) struct ExternalWebAdmission {
    authority: CapturedHostAllocation,
    builtin: &'static str,
}

impl ExternalWebAdmission {
    pub(super) fn capture(
        runtime: &RuntimeContext,
        builtin: &'static str,
    ) -> Result<Self, RuntimeError> {
        let authority = CapturedHostAllocation::capture(runtime)
            .map_err(|error| Self::invalid_authority(runtime, builtin, error))?;
        if authority.is_managed() {
            return Err(Self::invalid_authority(
                runtime,
                builtin,
                HostAllocationError::StaleAuthority,
            ));
        }
        Ok(Self { authority, builtin })
    }

    pub(super) async fn acknowledge(
        &self,
        runtime: &RuntimeContext,
        launch: impl Future<Output = Result<ExternalWebLaunch, RuntimeError>>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        let invalid = |error| Self::invalid_authority(runtime, self.builtin, error);
        let mut launch = std::pin::pin!(launch);
        poll_fn(|cx| {
            self.authority.check(runtime).map_err(invalid)?;
            let result = launch.as_mut().poll(cx);
            self.authority.check(runtime).map_err(invalid)?;
            result
        })
        .await
    }

    fn invalid_authority(
        runtime: &RuntimeContext,
        builtin: &str,
        error: HostAllocationError,
    ) -> RuntimeError {
        host_allocation_runtime_error(
            Some(runtime),
            "RunMat:Placement:InsufficientResourceEvidence",
            format!("{builtin}: the original browser launch authority is no longer available"),
            error,
        )
    }
}

fn external_outputs(
    runtime: &RuntimeContext,
    status: ExternalWebLaunch,
    outputs: usize,
) -> Result<RootedValueSequence, RuntimeError> {
    output_sequence(
        runtime,
        outputs,
        status.status_code(),
        || Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("canonical empty matrix")),
        || character(""),
    )
}

fn output_sequence(
    runtime: &RuntimeContext,
    outputs: usize,
    status: u8,
    receiver: impl FnOnce() -> Value,
    address: impl FnOnce() -> Value,
) -> Result<RootedValueSequence, RuntimeError> {
    let status = Value::Num(f64::from(status));
    let sequence = match outputs {
        0 => return Ok(RootedValueSequence::empty()),
        1 => ValueSequence::single(status),
        2 => ValueSequence::comma_separated(vec![status, receiver()]),
        3 => ValueSequence::comma_separated(vec![status, receiver(), address()]),
        _ => unreachable!("web output count was validated"),
    }
    .map_err(crate::sequence::sequence_error_to_runtime)?;
    RootedValueSequence::in_context(sequence, runtime)
}

fn character(text: &str) -> Value {
    let value = if text.is_empty() {
        CharArray::from_code_units(Vec::new(), 0, 0).expect("valid empty character array")
    } else {
        CharArray::new_row(text)
    };
    Value::CharArray(value)
}

fn text_argument(value: &Value) -> Result<std::borrow::Cow<'_, str>, RuntimeError> {
    scalar_text_argument(value).map_err(|error| match error {
        WebTextArgumentError::InvalidCodeUnits => invalid("text contains malformed UTF-16"),
        WebTextArgumentError::NotScalarText => {
            invalid("addresses and options must be character vectors or strings")
        }
    })
}

pub(super) enum WebTextArgumentError {
    InvalidCodeUnits,
    NotScalarText,
}

pub(super) fn scalar_text_argument(
    value: &Value,
) -> Result<std::borrow::Cow<'_, str>, WebTextArgumentError> {
    use std::borrow::Cow;
    match value {
        Value::String(text) => text.as_str().map(Cow::Borrowed),
        Value::StringArray(array) if array.validate_layout().is_ok() && array.data().len() == 1 => {
            array.data()[0].as_str().map(Cow::Borrowed)
        }
        Value::CharArray(array)
            if array.validate_layout().is_ok()
                && (array.rows == 1 || array.cols == 1 || array.data().is_empty())
                && crate::builtins::common::shape::effective_rank(array.shape()) <= 2 =>
        {
            return runmat_value::decode_utf16_code_units(array.data())
                .map(Cow::Owned)
                .map_err(|_| WebTextArgumentError::InvalidCodeUnits);
        }
        _ => None,
    }
    .ok_or(WebTextArgumentError::NotScalarText)
}

fn invalid(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("web: {message}"))
        .with_builtin("web")
        .with_identifier("RunMat:web:InvalidArgument")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(not(target_arch = "wasm32"))]
pub struct ExternalWebFile {
    grant: runmat_filesystem::CapturedNativePath,
    url: url::Url,
    #[cfg(target_os = "linux")]
    portal_input: std::fs::File,
}

#[cfg(not(target_arch = "wasm32"))]
impl ExternalWebFile {
    fn capture(location: &WebFileLocation<'_>) -> Result<Self, RuntimeError> {
        use runmat_filesystem::{
            capture_native_file_url, capture_native_path, NativePathIntent, NativeProcessRevocation,
        };
        let grant = match location {
            WebFileLocation::Path(path) => capture_native_path(path, NativePathIntent::Read),
            WebFileLocation::AbsoluteFileUrl(url) => {
                capture_native_file_url(url, NativePathIntent::Read)
            }
        }
        .map_err(file_error)?
        .ok_or_else(|| {
            invalid("the selected filesystem cannot expose this file to a system browser")
        })?;
        // A revocable mapping valid for a short native call cannot authorize a
        // separate application to keep reading after this request completes.
        if !matches!(grant.process_revocation(), NativeProcessRevocation::Stable) {
            return Err(invalid(
                "opening a local link externally requires a stable native file grant",
            ));
        }
        grant.check_current().map_err(file_error)?;
        let mut url = url::Url::from_file_path(grant.path())
            .map_err(|_| invalid("the native file grant cannot be represented as a URL"))?;
        if url.has_host() || url.path().starts_with("//") {
            return Err(invalid("the native browser requires a local file URL"));
        }
        let metadata = std::fs::symlink_metadata(grant.path()).map_err(file_error)?;
        if !grant
            .path()
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                ["html", "htm", "xhtml"]
                    .iter()
                    .any(|valid| extension.eq_ignore_ascii_case(valid))
            })
            || !metadata.is_file()
        {
            return Err(invalid("the selected location must be a regular HTML file"));
        }
        #[cfg(target_os = "linux")]
        let portal_input = open_portal_input(grant.path(), &metadata)?;
        grant.check_current().map_err(file_error)?;
        if let WebFileLocation::AbsoluteFileUrl(original) = location {
            url.set_query(original.query());
            url.set_fragment(original.fragment());
        }
        Ok(Self {
            grant,
            url,
            #[cfg(target_os = "linux")]
            portal_input,
        })
    }

    pub fn url(&self) -> &url::Url {
        &self.url
    }

    pub fn check_current(&self) -> Result<(), RuntimeError> {
        self.grant.check_current().map_err(file_error)
    }

    /// XDG cannot reopen a file URL. Borrow the exact read-only ordinary
    /// file captured under the selected provider, never a new path lookup.
    #[cfg(target_os = "linux")]
    pub fn linux_portal_input(&self) -> Result<&std::fs::File, RuntimeError> {
        self.check_current()?;
        if self.url.query().is_some() || self.url.fragment().is_some() {
            return Err(invalid(
                "the Linux desktop file opener does not accept a query or fragment",
            ));
        }
        Ok(&self.portal_input)
    }
}

#[cfg(target_os = "linux")]
fn open_portal_input(
    path: &std::path::Path,
    selected: &std::fs::Metadata,
) -> Result<std::fs::File, RuntimeError> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    // Reject final symlink swaps and do not block if a non-regular file
    // replaces the selected pathname between lstat and this open.
    let input = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(file_error)?;
    let opened = input.metadata().map_err(file_error)?;
    if !opened.is_file() || (opened.dev(), opened.ino()) != (selected.dev(), selected.ino()) {
        return Err(file_error(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the selected HTML file changed before it was opened",
        )));
    }
    Ok(input)
}

#[cfg(not(target_arch = "wasm32"))]
fn file_error(source: std::io::Error) -> RuntimeError {
    crate::build_runtime_error(format!(
        "web: could not open the selected native file: {source}"
    ))
    .with_builtin("web")
    .with_identifier("RunMat:web:ExternalFileUnavailable")
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        ExternalWebTarget, HostInteraction, PreparedWebViewerPresentation, RuntimeHostService,
        RuntimePreparedWebViewer, RuntimeServiceFuture, RuntimeServicePorts, RuntimeWebViewerTab,
        WebViewerCommitOutcome, WebViewerTab,
    };
    use futures::executor::block_on;
    use runmat_execution::CancellationToken;
    use std::task::{Context, Poll};
    use std::{cell::Cell, rc::Rc};

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_portal_file_keeps_the_original_opened_object() {
        // The GC heap is process-wide; hold it so a parallel test's reset
        // cannot invalidate this test's handles.
        let _gc = runmat_gc::gc_test_guard();
        use std::io::Read;

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("report.html");
        let original = root.path().join("original.html");
        std::fs::write(&path, b"original report").unwrap();
        let selected = std::fs::symlink_metadata(&path).unwrap();
        let mut fd = open_portal_input(&path, &selected).unwrap();
        std::fs::rename(&path, &original).unwrap();
        std::fs::write(&path, b"replacement report").unwrap();
        assert!(open_portal_input(&path, &selected).is_err());
        let mut bytes = Vec::new();
        fd.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"original report");

        let alias = root.path().join("alias.html");
        std::os::unix::fs::symlink(original, &alias).unwrap();
        assert!(open_portal_input(&alias, &selected).is_err());
    }

    struct Tab;
    impl RuntimeWebViewerTab for Tab {
        fn close(&self, _: CancellationToken) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            Box::pin(async { WebViewerCommitOutcome::Committed })
        }
    }

    struct Commit;

    impl RuntimePreparedWebViewer for Commit {
        fn commit(
            self: Box<Self>,
            _: CancellationToken,
        ) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            Box::pin(async { WebViewerCommitOutcome::Committed })
        }
    }

    struct Host {
        launches: Cell<usize>,
        launch_target: Cell<&'static str>,
        launch_status: Cell<ExternalWebLaunch>,
        projections: Cell<usize>,
        tab: WebViewerTab,
    }
    impl RuntimeHostService for Host {
        fn console(&self, _: crate::console::ConsoleStream, _: crate::console::ConsoleText) {}
        fn warning(&self, _: crate::warning_store::RuntimeWarning) {}
        fn interact(
            &self,
            _: HostInteraction,
        ) -> RuntimeServiceFuture<Result<crate::interaction::InteractionResponse, RuntimeError>>
        {
            panic!("web may not fall back to console interaction")
        }
        fn launch_external_web(
            &self,
            address: ExternalWebTarget,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            assert_eq!(address.as_str(), self.launch_target.get());
            self.launches.set(self.launches.get() + 1);
            let status = self.launch_status.get();
            Box::pin(async move { Ok(status) })
        }
        fn supports_web_viewer(&self) -> bool {
            true
        }
        fn prepare_web_viewer(
            &self,
            request: WebViewerRequest,
        ) -> RuntimeServiceFuture<Result<PreparedWebViewerPresentation, RuntimeError>> {
            self.projections.set(self.projections.get() + 1);
            let accepted = match request.content {
                WebViewerContent::CurrentOrBlank => String::new(),
                WebViewerContent::InlineHtml(html) => {
                    assert!(request.options.new_tab && request.options.hide_toolbar);
                    format!("text://{html}")
                }
                WebViewerContent::Document(_) | WebViewerContent::GeneratedReport(_) => {
                    panic!("test expects only blank or raw inline content")
                }
            };
            let tab = self.tab.clone();
            Box::pin(async move {
                Ok(PreparedWebViewerPresentation {
                    tab,
                    current_address: accepted,
                    publication: Box::new(Commit),
                })
            })
        }
    }

    #[test]
    fn web_call_projects_status_empty_browser_outputs_and_viewer_text_class() {
        // The GC heap is process-wide; hold it so a parallel test's reset
        // cannot invalidate this test's handles.
        let _gc = runmat_gc::gc_test_guard();
        let host = Rc::new(Host {
            launches: Cell::new(0),
            launch_target: Cell::new("https://example.test/"),
            launch_status: Cell::new(ExternalWebLaunch::LaunchFailed),
            projections: Cell::new(0),
            tab: WebViewerTab::new(Rc::new(Tab)),
        });
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        let external = [Value::string("https://example.test/")];
        let call = |args: &[Value], outputs| {
            block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "web", args, outputs,
            ))
        };
        for outputs in 0..=3 {
            let result = call(&external, outputs).unwrap();
            let result = result.as_slice();
            assert_eq!(result.len(), outputs);
            if outputs > 0 {
                assert_eq!(result[0], Value::Num(2.0));
            }
            if outputs > 1 {
                assert!(matches!(&result[1], Value::Tensor(array) if array.shape() == [0, 0]));
            }
            if outputs == 3 {
                assert!(
                    matches!(&result[2], Value::CharArray(chars) if chars.rows == 0 && chars.cols == 0)
                );
            }
        }
        assert_eq!(host.launches.get(), 4);
        assert!(call(&external, 4).is_err());
        assert!(call(&[external[0].clone(), character("-invalid")], 1).is_err());
        assert_eq!(host.launches.get(), 4);
        for (status, code) in [
            (ExternalWebLaunch::Opened, 0.0),
            (ExternalWebLaunch::NoBrowser, 1.0),
        ] {
            host.launch_status.set(status);
            assert_eq!(call(&external, 1).unwrap().as_slice()[0], Value::Num(code));
        }
        assert!(call(&[Value::Num(42.0)], 3).is_err());
        let blank = call(&[], 2).unwrap();
        assert_eq!(blank.as_slice().len(), 2);
        assert_eq!(blank.as_slice()[0], Value::Num(0.0));
        assert!(matches!(&blank.as_slice()[1], Value::HandleObject(_)));
        let input = "text://<p>Hi</p>";
        for address in [Value::string(input), character(input)] {
            let string_address = matches!(address, Value::String(_));
            let args = [address, character("-new"), Value::string("-notoolbar")];
            assert!(block_on(runtime.execute_web_call(&args, 3, 1)).is_err());
            let result = call(&args, 3).unwrap();
            let result = result.as_slice();
            assert_eq!(result.len(), 3);
            assert_eq!(result[0], Value::Num(0.0));
            assert!(matches!(&result[1], Value::HandleObject(_)));
            assert_eq!(
                result[2],
                if string_address {
                    Value::string(input)
                } else {
                    character(input)
                },
            );
        }
        assert_eq!(host.projections.get(), 3);

        let unprovided =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        for (args, identifier) in [
            (&external[..], "RunMat:host:ExternalWebUnavailable"),
            (&[][..], "RunMat:host:WebViewerUnavailable"),
        ] {
            let result = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                &unprovided,
                "web",
                args,
                0,
            ));
            assert_eq!(result.err().unwrap().identifier(), Some(identifier));
        }
    }

    /// The person's next run opens the page.
    #[test]
    fn a_run_kept_inside_opens_no_web_page_and_still_shows_its_own() {
        // The GC heap is process-wide; hold it so a parallel test's reset
        // cannot invalidate this test's handles.
        let _gc = runmat_gc::gc_test_guard();
        use crate::context::outside_effects::{OutsideEffects, REFUSED};
        let host = Rc::new(Host {
            launches: Cell::new(0),
            launch_target: Cell::new("https://example.test/"),
            launch_status: Cell::new(ExternalWebLaunch::Opened),
            projections: Cell::new(0),
            tab: WebViewerTab::new(Rc::new(Tab)),
        });
        let mut runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        let call = |runtime: &RuntimeContext, name: &str, args: &[Value]| {
            block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
                runtime, name, args, 0,
            ))
            .map(|_| ())
        };
        let page = [character("https://example.test/")];
        let own = ["text://<p>Hi</p>", "-new", "-notoolbar"].map(character);
        runtime.set_outside_effects(OutsideEffects::Refused);
        for (name, args) in [("web", &page[..]), ("demo", &[])] {
            let error = call(&runtime, name, args).unwrap_err();
            assert_eq!(error.identifier(), Some(REFUSED), "{name}");
            let says = format!("'{name}' opens a web page");
            assert!(error.to_string().contains(&says), "{error}");
        }
        assert_eq!(host.launches.get(), 0);
        call(&runtime, "web", &own).unwrap();
        assert_eq!(host.projections.get(), 1);

        runtime.set_outside_effects(OutsideEffects::Open);
        call(&runtime, "web", &page).unwrap();
        assert_eq!(host.launches.get(), 1);
    }

    #[test]
    fn demo_opens_product_examples_only_in_the_selected_browser() {
        // The GC heap is process-wide; hold it so a parallel test's reset
        // cannot invalidate this test's handles.
        let _gc = runmat_gc::gc_test_guard();
        let host = Rc::new(Host {
            launches: Cell::new(0),
            launch_target: Cell::new("https://github.com/runmat-org/runmat-examples"),
            launch_status: Cell::new(ExternalWebLaunch::Opened),
            projections: Cell::new(0),
            tab: WebViewerTab::new(Rc::new(Tab)),
        });
        let cancellation = runmat_execution::CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(crate::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        )
        .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        use crate::dispatcher::{
            call_builtin_sequence_async_in_context,
            call_builtin_sequence_async_with_outputs_in_context,
        };
        let call = |args: &[Value], outputs| {
            block_on(call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "demo", args, outputs,
            ))
        };
        let bare = block_on(call_builtin_sequence_async_in_context(
            &runtime,
            "demo",
            &[],
        ))
        .expect("demo uses the selected host without an implicit output");
        assert!(bare.value().is_empty());
        for (args, relative) in [
            (vec![Value::string("matlab")], "matlab"),
            (vec![Value::string("simulink")], "simulink"),
            (vec![Value::string("toolbox"), character("stats")], "stats"),
            (
                vec![character("toolbox"), Value::string("vision")],
                "vision",
            ),
            (
                vec![character("simulink"), character("slcontrol")],
                "slcontrol",
            ),
            (vec![Value::string("blockset"), character("mcb")], "mcb"),
            // Every product's examples page is named by its short name.
            (vec![character("toolbox"), character("comm")], "comm"),
            (vec![character("simulink"), character("mcb")], "mcb"),
        ] {
            let expected = match relative {
                "matlab" => "https://www.mathworks.com/help/releases/R2026a/matlab/examples.html",
                "simulink" => {
                    "https://www.mathworks.com/help/releases/R2026a/simulink/examples.html"
                }
                "stats" => "https://www.mathworks.com/help/releases/R2026a/stats/examples.html",
                "vision" => "https://www.mathworks.com/help/releases/R2026a/vision/examples.html",
                "slcontrol" => {
                    "https://www.mathworks.com/help/releases/R2026a/slcontrol/examples.html"
                }
                "mcb" => "https://www.mathworks.com/help/releases/R2026a/mcb/examples.html",
                "comm" => "https://www.mathworks.com/help/releases/R2026a/comm/examples.html",
                _ => unreachable!(),
            };
            host.launch_target.set(expected);
            assert!(call(&args, 0).unwrap().value().is_empty());
        }
        let invalid = "RunMat:demo:InvalidArgument";
        let unknown = "RunMat:demo:ExamplesUnavailable";
        for (args, outputs, identifier) in [
            (vec![], 1, invalid),
            (vec![Value::Num(1.0)], 0, invalid),
            (vec![Value::string("toolbox")], 0, invalid),
            (
                vec![Value::string("matlab"), character("stats")],
                0,
                invalid,
            ),
            (vec![character("demos")], 0, invalid),
            (
                vec![
                    character("toolbox"),
                    character("stats"),
                    character("regression"),
                ],
                0,
                invalid,
            ),
            (
                vec![character("matlab"), character("getting started")],
                0,
                invalid,
            ),
            // Full product names are not short names (R2024b and later).
            (
                vec![
                    character("toolbox"),
                    character("Statistics and Machine Learning Toolbox"),
                ],
                0,
                unknown,
            ),
            (
                vec![Value::string("toolbox"), character("https://example.test/")],
                0,
                unknown,
            ),
        ] {
            assert_eq!(
                call(&args, outputs).unwrap_err().identifier(),
                Some(identifier)
            );
        }
        assert_eq!(host.launches.get(), 9);
        assert_eq!(host.projections.get(), 0);

        host.launch_target
            .set("https://github.com/runmat-org/runmat-examples");
        for (status, identifier) in [
            (
                ExternalWebLaunch::NoBrowser,
                "RunMat:demo:BrowserUnavailable",
            ),
            (
                ExternalWebLaunch::LaunchFailed,
                "RunMat:demo:BrowserLaunchFailed",
            ),
        ] {
            host.launch_status.set(status);
            assert_eq!(call(&[], 0).unwrap_err().identifier(), Some(identifier));
        }
        assert_eq!(host.launches.get(), 11);
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(call(&[], 0).is_err());
        assert_eq!(host.launches.get(), 11);

        let headless =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        assert_eq!(
            block_on(call_builtin_sequence_async_with_outputs_in_context(
                &headless,
                "demo",
                &[],
                0,
            ))
            .unwrap_err()
            .identifier(),
            Some("RunMat:demo:BrowserUnavailable")
        );
    }

    #[test]
    fn replacing_invocation_does_not_poll_a_pending_external_launch_again() {
        // The GC heap is process-wide; hold it so a parallel test's reset
        // cannot invalidate this test's handles.
        let _gc = runmat_gc::gc_test_guard();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let polls = Cell::new(0);
        let launch = poll_fn(|_| {
            assert_eq!(polls.replace(polls.get() + 1), 0);
            Poll::Pending
        });
        let mut call = std::pin::pin!(runtime.run_external_web_call(3, launch));
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(call.as_mut().poll(&mut cx).is_pending());
        let _previous =
            runtime.replace_cancellation_token(runmat_execution::CancellationSource::new().token());
        let Poll::Ready(Err(error)) = call.as_mut().poll(&mut cx) else {
            panic!("a revoked invocation must not resume the launcher");
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:parallel:InfrastructureFailure")
        );
        assert_eq!(polls.get(), 1);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod native_files_tests;

#[cfg(all(test, target_os = "linux", feature = "linux-passive-web"))]
mod native_documents_tests;
