use runmat_filesystem::{
    js::JsFsProvider, DirectoryDialogRequest, DirectoryDialogSelection, OpenFileDialogRequest,
    OpenFileDialogSelection, SaveFileDialogRequest, SaveFileDialogSelection,
};
use runmat_runtime::context::{
    HostInteraction, QuestionDialogRequest, QuestionDialogResponse, RuntimeHostService,
    RuntimeServiceFuture,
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
}

impl JsDialogHost {
    pub(crate) fn set_question_handler(&self, handler: Option<js_sys::Function>) {
        self.question.replace(handler);
    }

    pub(crate) fn question_handler(&self) -> Option<js_sys::Function> {
        self.question.borrow().clone()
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
        let handler = self.question_handler();
        Box::pin(async move {
            let handler = handler.ok_or_else(|| {
                runmat_runtime::build_runtime_error(
                    "The active host does not provide question dialogs",
                )
                .with_identifier("RunMat:host:QuestionDialogUnavailable")
                .build()
            })?;
            let request = serde_wasm_bindgen::to_value(request.as_ref())
                .map_err(|_| question_error("Could not encode the question dialog request"))?;
            let controller = web_sys::AbortController::new().map_err(|_| {
                question_error("The browser cannot retire question dialog requests")
            })?;
            let mut retirement = QuestionRetirement(Some(controller));
            let signal = retirement.0.as_ref().expect("new request").signal();
            let pending = handler
                .call2(&JsValue::UNDEFINED, &request, signal.as_ref())
                .map_err(|_| {
                    question_error("The browser host could not open the question dialog")
                })?;
            let response = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&pending))
                .await
                .map_err(|_| {
                    question_error("The browser host could not complete the question dialog")
                })?;
            // The host resolved the request; do not dispatch a second terminal
            // action. Drop before resolution instead aborts the host's request.
            retirement.0.take();
            serde_wasm_bindgen::from_value(response).map_err(|_| {
                question_error("The browser host returned an invalid question dialog response")
            })
        })
    }
}

struct QuestionRetirement(Option<web_sys::AbortController>);

impl Drop for QuestionRetirement {
    fn drop(&mut self) {
        if let Some(controller) = &self.0 {
            controller.abort();
        }
    }
}

fn question_error(message: &str) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:host:QuestionDialogFailed")
        .build()
}

fn dialog_error(source: io::Error) -> RuntimeError {
    runmat_runtime::build_runtime_error(source.to_string())
        .with_identifier("RunMat:host:DialogFailed")
        .with_source(source)
        .build()
}
