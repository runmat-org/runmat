use runmat_filesystem::{
    js::JsFsProvider, DirectoryDialogRequest, DirectoryDialogSelection, OpenFileDialogRequest,
    OpenFileDialogSelection, SaveFileDialogRequest, SaveFileDialogSelection,
};
use runmat_runtime::context::{
    ClipboardRequest, ClipboardResponse, ExternalWebLaunch, ExternalWebTarget, HostInteraction,
    InputDialogRequest, InputDialogResponse, ListDialogRequest, ListDialogResponse,
    PropertyInspectorRequest, PropertyInspectorResponse, QuestionDialogRequest,
    QuestionDialogResponse, RuntimeHostService, RuntimeServiceFuture,
};
use runmat_runtime::{interaction::InteractionResponse, RuntimeError};
use std::cell::RefCell;
use std::io;
use std::rc::Rc;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

pub(crate) fn install_js_fs_provider(bindings: &JsValue) -> Result<Rc<JsDialogHost>, JsValue> {
    let provider = Arc::new(JsFsProvider::new(bindings)?);
    runmat_filesystem::set_provider(provider.clone());
    Ok(Rc::new(JsDialogHost {
        provider: Some(provider),
        ..JsDialogHost::default()
    }))
}

/// The selected browser host keeps its UI hook independent of replacements
/// of the filesystem provider. Neither hook authorizes portable workers.
#[derive(Default)]
pub(crate) struct JsDialogHost {
    provider: Option<Arc<JsFsProvider>>,
    question: RefCell<Option<js_sys::Function>>,
    input: RefCell<Option<js_sys::Function>>,
    list: RefCell<Option<js_sys::Function>>,
    clipboard: RefCell<Option<js_sys::Function>>,
    external_web: RefCell<Option<js_sys::Function>>,
    inspector: RefCell<Option<js_sys::Function>>,
}

impl JsDialogHost {
    pub(crate) fn workspace_draft_provider(
        &self,
    ) -> Option<(Arc<JsFsProvider>, web_sys::AbortSignal)> {
        let provider = self.provider.as_ref()?;
        Some((provider.clone(), provider.workspace_draft_retirement()?))
    }

    pub(crate) fn set_question_handler(&self, handler: Option<js_sys::Function>) {
        self.question.replace(handler);
    }

    pub(crate) fn question_handler(&self) -> Option<js_sys::Function> {
        self.question.borrow().clone()
    }

    pub(crate) fn set_input_handler(&self, handler: Option<js_sys::Function>) {
        self.input.replace(handler);
    }

    pub(crate) fn input_handler(&self) -> Option<js_sys::Function> {
        self.input.borrow().clone()
    }
    pub(crate) fn set_list_handler(&self, handler: Option<js_sys::Function>) {
        self.list.replace(handler);
    }

    pub(crate) fn list_handler(&self) -> Option<js_sys::Function> {
        self.list.borrow().clone()
    }
    pub(crate) fn set_clipboard_handler(&self, handler: Option<js_sys::Function>) {
        self.clipboard.replace(handler);
    }
    pub(crate) fn clipboard_handler(&self) -> Option<js_sys::Function> {
        self.clipboard.borrow().clone()
    }
    pub(crate) fn set_external_web_handler(&self, handler: Option<js_sys::Function>) {
        self.external_web.replace(handler);
    }
    pub(crate) fn set_inspector_handler(&self, handler: Option<js_sys::Function>) {
        self.inspector.replace(handler);
    }
    pub(crate) fn inspector_handler(&self) -> Option<js_sys::Function> {
        self.inspector.borrow().clone()
    }
    pub(crate) fn external_web_handler(&self) -> Option<js_sys::Function> {
        self.external_web.borrow().clone()
    }
}

impl RuntimeHostService for JsDialogHost {
    fn console(
        &self,
        stream: runmat_runtime::console::ConsoleStream,
        text: runmat_runtime::console::ConsoleText,
    ) {
        runmat_runtime::console::forward_recorded_console_output(stream, text);
    }

    fn warning(&self, _: runmat_runtime::warning_store::RuntimeWarning) {}

    fn interact(
        &self,
        request: HostInteraction,
    ) -> RuntimeServiceFuture<Result<InteractionResponse, RuntimeError>> {
        runmat_runtime::interaction::invoke_installed_async_handler(request).unwrap_or_else(|| {
            Box::pin(async {
                Err(runmat_runtime::build_runtime_error(
                    "The browser host does not provide interactive input",
                )
                .with_identifier("RunMat:host:InteractionUnavailable")
                .build())
            })
        })
    }

    fn select_file_open(
        &self,
        request: OpenFileDialogRequest,
    ) -> RuntimeServiceFuture<Result<Option<OpenFileDialogSelection>, RuntimeError>> {
        let provider = self.provider.clone();
        Box::pin(async move {
            match provider {
                Some(provider) => provider
                    .select_file_open(&request)
                    .await
                    .map_err(dialog_error),
                None => Ok(None),
            }
        })
    }

    fn select_file_save(
        &self,
        request: SaveFileDialogRequest,
    ) -> RuntimeServiceFuture<Result<Option<SaveFileDialogSelection>, RuntimeError>> {
        let provider = self.provider.clone();
        Box::pin(async move {
            match provider {
                Some(provider) => provider
                    .select_file_save(&request)
                    .await
                    .map_err(dialog_error),
                None => Ok(None),
            }
        })
    }

    fn select_directory(
        &self,
        _request: DirectoryDialogRequest,
    ) -> RuntimeServiceFuture<Result<Option<DirectoryDialogSelection>, RuntimeError>> {
        Box::pin(async { Ok(None) })
    }

    fn ask_question(
        &self,
        request: Rc<QuestionDialogRequest>,
    ) -> RuntimeServiceFuture<Result<QuestionDialogResponse, RuntimeError>> {
        present_on_host(self.question_handler(), request, HostRequestKind::Question)
    }

    fn request_input(
        &self,
        request: Rc<InputDialogRequest>,
    ) -> RuntimeServiceFuture<Result<InputDialogResponse, RuntimeError>> {
        present_on_host(self.input_handler(), request, HostRequestKind::Input)
    }
    fn select_list(
        &self,
        request: Rc<ListDialogRequest>,
    ) -> RuntimeServiceFuture<Result<ListDialogResponse, RuntimeError>> {
        present_on_host(self.list_handler(), request, HostRequestKind::List)
    }
    fn request_clipboard(
        &self,
        request: Rc<ClipboardRequest>,
    ) -> RuntimeServiceFuture<Result<ClipboardResponse, RuntimeError>> {
        present_on_host(
            self.clipboard_handler(),
            request,
            HostRequestKind::Clipboard,
        )
    }
    fn request_property_inspector(
        &self,
        request: Rc<PropertyInspectorRequest>,
    ) -> RuntimeServiceFuture<Result<PropertyInspectorResponse, RuntimeError>> {
        present_on_host(
            self.inspector_handler(),
            request,
            HostRequestKind::Inspector,
        )
    }
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        present_on_host(
            self.external_web_handler(),
            Rc::new(target),
            HostRequestKind::ExternalWeb,
        )
    }
}

#[derive(Clone, Copy)]
enum HostRequestKind {
    Question,
    Input,
    List,
    Clipboard,
    ExternalWeb,
    Inspector,
}

impl HostRequestKind {
    fn label(self) -> &'static str {
        match self {
            Self::Question => "question dialog",
            Self::Input => "input dialog",
            Self::List => "list dialog",
            Self::Clipboard => "clipboard operation",
            Self::ExternalWeb => "external browser launch",
            Self::Inspector => "Property Inspector",
        }
    }

    fn unavailable(self) -> RuntimeError {
        let (message, identifier) = match self {
            Self::Question => (
                "The active host does not provide question dialogs",
                "RunMat:host:QuestionDialogUnavailable",
            ),
            Self::List => (
                "The active host does not provide list dialogs",
                "RunMat:host:ListDialogUnavailable",
            ),
            Self::Input => (
                "The active host does not provide input dialogs",
                "RunMat:host:InputDialogUnavailable",
            ),
            Self::Clipboard => (
                "The selected host does not provide clipboard access",
                "RunMat:host:ClipboardUnavailable",
            ),
            Self::ExternalWeb => (
                "The active host does not provide external browser launches",
                "RunMat:host:ExternalWebUnavailable",
            ),
            Self::Inspector => (
                "The selected host does not provide a Property Inspector",
                "RunMat:host:PropertyInspectorUnavailable",
            ),
        };
        runmat_runtime::build_runtime_error(message)
            .with_identifier(identifier)
            .build()
    }
    fn failed(self, message: String) -> RuntimeError {
        let identifier = match self {
            Self::Question => "RunMat:host:QuestionDialogFailed",
            Self::Input => "RunMat:host:InputDialogFailed",
            Self::List => "RunMat:host:ListDialogFailed",
            Self::Clipboard => "RunMat:host:ClipboardFailed",
            Self::ExternalWeb => "RunMat:host:ExternalWebFailed",
            Self::Inspector => "RunMat:host:PropertyInspectorFailed",
        };
        runmat_runtime::build_runtime_error(message)
            .with_identifier(identifier)
            .build()
    }
    fn failed_js(self, message: String, cause: JsValue) -> RuntimeError {
        if matches!(self, Self::Clipboard)
            && js_sys::Reflect::get(&cause, &"name".into())
                .ok()
                .and_then(|name| name.as_string())
                .is_some_and(|name| matches!(name.as_str(), "NotAllowedError" | "SecurityError"))
        {
            return runmat_runtime::build_runtime_error(
                "The selected clipboard host denied permission",
            )
            .with_identifier("RunMat:host:ClipboardPermissionDenied")
            .build();
        }
        self.failed(message)
    }

    // RuntimeError is the provider's error type at every call site; boxing it here alone
    // would only add a conversion at the one caller.
    #[allow(clippy::result_large_err)]
    fn validate_response(self, response: &JsValue) -> Result<(), RuntimeError> {
        if !matches!(self, Self::Clipboard) {
            return Ok(());
        }
        let invalid = || {
            self.failed("The clipboard host returned invalid Unicode text or a non-null, non-string text result".into())
        };
        let field =
            |name: &str| js_sys::Reflect::get(response, &name.into()).map_err(|_| invalid());
        if field("kind")?.as_string().as_deref() != Some("text") {
            return Ok(());
        }
        let text = field("text")?;
        if text.is_null() {
            return Ok(());
        }
        if !text.is_string() {
            return Err(invalid());
        }
        // Validate raw JavaScript UTF-16 before serde's UTF-8 conversion can
        // replace a lone surrogate. Do not include clipboard content in errors.
        let text = js_sys::JsString::from(text);
        let mut high = false;
        for index in 0..text.length() {
            let unit = text.char_code_at(index) as u16;
            if high {
                if !(0xdc00..=0xdfff).contains(&unit) {
                    return Err(invalid());
                }
                high = false;
            } else if (0xd800..=0xdbff).contains(&unit) {
                high = true;
            } else if (0xdc00..=0xdfff).contains(&unit) {
                return Err(invalid());
            }
        }
        if high {
            return Err(invalid());
        }
        Ok(())
    }
}

/// All selected presenters share the browser request/retirement owner.
/// A handler must not install a second cancellation listener or controller.
fn present_on_host<
    Request: serde::Serialize + 'static,
    Response: serde::de::DeserializeOwned + 'static,
>(
    handler: Option<js_sys::Function>,
    request: Rc<Request>,
    kind: HostRequestKind,
) -> RuntimeServiceFuture<Result<Response, RuntimeError>> {
    Box::pin(async move {
        let handler = handler.ok_or_else(|| kind.unavailable())?;
        let label = kind.label();
        let request = serde_wasm_bindgen::to_value(request.as_ref())
            .map_err(|_| kind.failed(format!("Could not encode the {label} request")))?;
        let controller = web_sys::AbortController::new()
            .map_err(|_| kind.failed(format!("The browser cannot retire {label} requests")))?;
        let mut retirement = HostRequestRetirement(Some(controller));
        let signal = retirement.0.as_ref().expect("new request").signal();
        let pending = handler
            .call2(&JsValue::UNDEFINED, &request, signal.as_ref())
            .map_err(|cause| {
                kind.failed_js(
                    format!("The browser host could not open the {label}"),
                    cause,
                )
            })?;
        let response = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&pending))
            .await
            .map_err(|cause| {
                kind.failed_js(
                    format!("The browser host could not complete the {label}"),
                    cause,
                )
            })?;
        // The host resolved the request; do not dispatch a second terminal
        // action. Drop before resolution instead aborts the host's request.
        retirement.0.take();
        kind.validate_response(&response)?;
        serde_wasm_bindgen::from_value(response).map_err(|_| {
            kind.failed(format!(
                "The browser host returned an invalid {label} response"
            ))
        })
    })
}

struct HostRequestRetirement(Option<web_sys::AbortController>);

impl Drop for HostRequestRetirement {
    fn drop(&mut self) {
        if let Some(controller) = &self.0 {
            controller.abort();
        }
    }
}

fn dialog_error(source: io::Error) -> RuntimeError {
    runmat_runtime::build_runtime_error(source.to_string())
        .with_identifier("RunMat:host:DialogFailed")
        .with_source(source)
        .build()
}
