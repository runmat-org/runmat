//! Execute the requested web route and prepare its exact output prefix.
use super::{
    unavailable, viewer_unavailable, ExternalWebLaunch, WebFileLocation, WebNavigation,
    WebViewerContent, WebViewerRequest,
};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_value::{CharArray, Value};

/// Typed outputs ready for the language adapter. An external call leaves the
/// second output empty. The address is present only for a third Viewer output.
pub struct WebCallOutputs {
    pub status: Option<u8>,
    pub viewer: Option<RootedValue>,
    pub address: Option<Value>,
}

impl RuntimeContext {
    /// Use the installed owner for all documented destination forms. Missing
    /// capabilities report an error before trying a different destination.
    /// Keep the language binding gated until the presenter can prepare a tab
    /// without changing its visible state. Receiver and output admission must
    /// finish before the presenter commits the change.
    pub async fn execute_web_call(
        &self,
        args: &[Value],
        outputs: usize,
        maximum_document_bytes: usize,
    ) -> Result<WebCallOutputs, RuntimeError> {
        if outputs > 3 {
            return Err(invalid("expected zero to three outputs"));
        }
        let require_workspace = || {
            require_unbounded_workspace(
                Some(self),
                "web",
                "web host transport and result projection require an unbounded workspace",
            )
        };
        require_workspace()?;
        let address = args.first().map(text_argument).transpose()?;
        let string_address = matches!(args.first(), Some(Value::String(_) | Value::StringArray(_)));
        let options = args
            .iter()
            .skip(1)
            .map(text_argument)
            .collect::<Result<Vec<_>, _>>()?;
        let request = WebNavigation::parse(address.as_deref(), options.iter().map(AsRef::as_ref))?;
        let result = match request {
            WebNavigation::External(target) => {
                external_outputs(self.launch_external_web(target).await?, outputs)
            }
            WebNavigation::ExternalFile(location) => {
                external_outputs(self.launch_selected_web_file(&location).await?, outputs)
            }
            viewer => {
                if !self
                    .service_ports()
                    .host()
                    .is_some_and(|host| host.supports_web_viewer())
                {
                    return Err(viewer_unavailable());
                }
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
                let opened = self.show_web_viewer(request).await?;
                require_workspace()?;
                WebCallOutputs {
                    status: (outputs > 0).then_some(0),
                    viewer: (outputs > 1)
                        .then(|| self.publish_web_viewer_receiver(&opened.handle))
                        .transpose()?,
                    address: (outputs > 2).then(|| {
                        if string_address {
                            Value::string(opened.current_address)
                        } else {
                            character(&opened.current_address)
                        }
                    }),
                }
            }
        };
        require_workspace()?;
        Ok(result)
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn launch_selected_web_file(
        &self,
        location: &WebFileLocation<'_>,
    ) -> Result<ExternalWebLaunch, RuntimeError> {
        let host = self
            .service_ports()
            .host()
            .filter(|host| host.supports_external_web_file())
            .ok_or_else(unavailable)?;
        let file = self
            .scope(async { ExternalWebFile::capture(location) })
            .await?;
        let file = std::rc::Rc::new(file);
        let status = self
            .cpu_cooperation()
            .await_cancellable(async {
                file.check_current()?;
                host.launch_external_web_file(file.clone()).await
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

fn external_outputs(status: ExternalWebLaunch, outputs: usize) -> WebCallOutputs {
    WebCallOutputs {
        status: (outputs > 0).then_some(status.status_code()),
        viewer: None,
        address: (outputs > 2).then(|| character("")),
    }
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
                .map_err(|_| invalid("text contains malformed UTF-16"));
        }
        _ => None,
    }
    .ok_or_else(|| invalid("addresses and options must be character vectors or strings"))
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
        if !std::fs::metadata(grant.path())
            .map_err(file_error)?
            .is_file()
        {
            return Err(invalid("the selected location is not a file"));
        }
        grant.check_current().map_err(file_error)?;
        let mut url = url::Url::from_file_path(grant.path())
            .map_err(|_| invalid("the native file grant cannot be represented as a URL"))?;
        if let WebFileLocation::AbsoluteFileUrl(original) = location {
            url.set_query(original.query());
            url.set_fragment(original.fragment());
        }
        Ok(Self { grant, url })
    }

    pub fn url(&self) -> &url::Url {
        &self.url
    }

    pub fn check_current(&self) -> Result<(), RuntimeError> {
        self.grant.check_current().map_err(file_error)
    }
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
        ExternalWebTarget, HostInteraction, RuntimeHostService, RuntimeServiceFuture,
        RuntimeServicePorts, RuntimeWebViewerTab, WebViewerHostPresentation, WebViewerTab,
    };
    use futures::executor::block_on;
    use std::{cell::Cell, rc::Rc};

    struct Tab;
    impl RuntimeWebViewerTab for Tab {
        fn close(&self) -> RuntimeServiceFuture<Result<(), RuntimeError>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct Host {
        launches: Cell<usize>,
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
            assert_eq!(address.as_str(), "https://example.test/");
            self.launches.set(self.launches.get() + 1);
            Box::pin(async { Ok(ExternalWebLaunch::LaunchFailed) })
        }
        fn supports_web_viewer(&self) -> bool {
            true
        }
        fn present_web_viewer(
            &self,
            request: WebViewerRequest,
        ) -> RuntimeServiceFuture<Result<WebViewerHostPresentation, RuntimeError>> {
            self.projections.set(self.projections.get() + 1);
            let accepted = match request.content {
                WebViewerContent::CurrentOrBlank => String::new(),
                WebViewerContent::InlineHtml(html) => {
                    assert!(request.options.new_tab && request.options.hide_toolbar);
                    format!("text://{html}")
                }
                WebViewerContent::Document(_) => panic!("test expects no file effects"),
            };
            let tab = self.tab.clone();
            Box::pin(async move {
                Ok(WebViewerHostPresentation {
                    tab,
                    current_address: accepted,
                })
            })
        }
    }

    #[test]
    fn web_call_projects_status_empty_browser_outputs_and_viewer_text_class() {
        let host = Rc::new(Host {
            launches: Cell::new(0),
            projections: Cell::new(0),
            tab: WebViewerTab::new(Rc::new(Tab)),
        });
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_service_ports(RuntimeServicePorts::default().with_host(host.clone()));
        let external = [Value::string("https://example.test/")];
        for outputs in 0..=3 {
            let result = block_on(runtime.execute_web_call(&external, outputs, 16)).unwrap();
            assert_eq!(result.status, (outputs > 0).then_some(2));
            assert!(result.viewer.is_none());
            if outputs == 3 {
                assert!(
                    matches!(result.address, Some(Value::CharArray(chars)) if chars.rows == 0 && chars.cols == 0)
                );
            } else {
                assert!(result.address.is_none());
            }
        }
        assert_eq!(host.launches.get(), 4);
        assert!(block_on(runtime.execute_web_call(&external, 4, 16)).is_err());
        assert_eq!(host.launches.get(), 4);
        assert!(block_on(runtime.execute_web_call(&[Value::Num(42.0)], 3, 16)).is_err());
        let blank = block_on(runtime.execute_web_call(&[], 2, 16)).unwrap();
        assert_eq!(blank.status, Some(0));
        assert!(blank.viewer.is_some() && blank.address.is_none());
        let input = "text://<p>Hi</p>";
        for address in [Value::string(input), character(input)] {
            let string_address = matches!(address, Value::String(_));
            let args = [address, character("-new"), Value::string("-notoolbar")];
            assert!(block_on(runtime.execute_web_call(&args, 3, 1)).is_err());
            let result = block_on(runtime.execute_web_call(&args, 3, 16)).unwrap();
            assert_eq!(result.status, Some(0));
            assert!(result.viewer.is_some());
            assert_eq!(
                result.address,
                Some(if string_address {
                    Value::string(input)
                } else {
                    character(input)
                }),
            );
        }
        assert_eq!(host.projections.get(), 3);
    }
}
