use runmat_filesystem::{
    js::JsFsProvider, DirectoryDialogRequest, DirectoryDialogSelection, OpenFileDialogRequest,
    OpenFileDialogSelection, SaveFileDialogRequest, SaveFileDialogSelection,
};
use runmat_runtime::context::{
    HostInteraction, InputDialogRequest, InputDialogResponse, QuestionDialogRequest,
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
}

impl JsDialogHost {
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
        present_dialog(self.question_handler(), request, DialogKind::Question)
    }

    fn request_input(
        &self,
        request: Rc<InputDialogRequest>,
    ) -> RuntimeServiceFuture<Result<InputDialogResponse, RuntimeError>> {
        present_dialog(self.input_handler(), request, DialogKind::Input)
    }
}

#[derive(Clone, Copy)]
enum DialogKind {
    Question,
    Input,
}

impl DialogKind {
    fn label(self) -> &'static str {
        match self {
            Self::Question => "question dialog",
            Self::Input => "input dialog",
        }
    }

    fn unavailable(self) -> RuntimeError {
        let (message, identifier) = match self {
            Self::Question => (
                "The active host does not provide question dialogs",
                "RunMat:host:QuestionDialogUnavailable",
            ),
            Self::Input => (
                "The active host does not provide input dialogs",
                "RunMat:host:InputDialogUnavailable",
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
        };
        runmat_runtime::build_runtime_error(message)
            .with_identifier(identifier)
            .build()
    }
}

/// Both presenters share the one browser request/retirement owner. An input
/// handler must not install a second cancellation listener or controller.
fn present_dialog<
    Request: serde::Serialize + 'static,
    Response: serde::de::DeserializeOwned + 'static,
>(
    handler: Option<js_sys::Function>,
    request: Rc<Request>,
    kind: DialogKind,
) -> RuntimeServiceFuture<Result<Response, RuntimeError>> {
    Box::pin(async move {
        let handler = handler.ok_or_else(|| kind.unavailable())?;
        let label = kind.label();
        let request = serde_wasm_bindgen::to_value(request.as_ref())
            .map_err(|_| kind.failed(format!("Could not encode the {label} request")))?;
        let controller = web_sys::AbortController::new()
            .map_err(|_| kind.failed(format!("The browser cannot retire {label} requests")))?;
        let mut retirement = DialogRetirement(Some(controller));
        let signal = retirement.0.as_ref().expect("new request").signal();
        let pending = handler
            .call2(&JsValue::UNDEFINED, &request, signal.as_ref())
            .map_err(|_| kind.failed(format!("The browser host could not open the {label}")))?;
        let response = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&pending))
            .await
            .map_err(|_| kind.failed(format!("The browser host could not complete the {label}")))?;
        // The host resolved the request; do not dispatch a second terminal
        // action. Drop before resolution instead aborts the host's request.
        retirement.0.take();
        serde_wasm_bindgen::from_value(response).map_err(|_| {
            kind.failed(format!(
                "The browser host returned an invalid {label} response"
            ))
        })
    })
}

struct DialogRetirement(Option<web_sys::AbortController>);

impl Drop for DialogRetirement {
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
