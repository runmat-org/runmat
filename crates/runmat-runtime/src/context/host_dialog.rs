//! Exact selected-session dialog routing.

use super::{RuntimeContext, RuntimeServiceFuture};
use crate::RuntimeError;
use std::rc::Rc;

/// The application renders this text in its own modal UI. The interpreter
/// applies only to the question, never to the labels or window title.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionDialogInterpreter {
    Plain,
    Tex,
}

#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct QuestionDialogRequest {
    pub lines: Vec<String>,
    pub title: String,
    pub buttons: Vec<String>,
    /// Zero-based index of the Enter action. None leaves Enter unbound.
    pub default_button: Option<usize>,
    pub interpreter: QuestionDialogInterpreter,
}

/// A response references the original request, rather than trusting text from
/// the host to be one of its button labels.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum QuestionDialogResponse {
    Button { index: usize },
    Dismissed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InputDialogWindowStyle {
    Modal,
    Normal,
}

#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputDialogField {
    pub prompt: String,
    pub rows: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<u32>,
    pub default_value: String,
    /// Hide typed characters (setSecret's Secret Prompt).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub masked: bool,
}

#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct InputDialogRequest {
    pub title: String,
    pub fields: Vec<InputDialogField>,
    pub defaults_provided: bool,
    pub resize: bool,
    pub window_style: InputDialogWindowStyle,
    pub interpreter: QuestionDialogInterpreter,
}

#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    from = "InputDialogWireResponse"
)]
pub enum InputDialogResponse {
    Submitted {
        values: Vec<String>,
    },
    /// The presenter closed via Return. Runtime supplies the original defaults.
    Default,
    Dismissed,
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum InputDialogWireResponse {
    Submitted { values: Vec<String> },
    Default {},
    Dismissed {},
}

impl From<InputDialogWireResponse> for InputDialogResponse {
    fn from(response: InputDialogWireResponse) -> Self {
        match response {
            InputDialogWireResponse::Submitted { values } => Self::Submitted { values },
            InputDialogWireResponse::Default {} => Self::Default,
            InputDialogWireResponse::Dismissed {} => Self::Dismissed,
        }
    }
}

/// Show plain text items in list order. The host uses zero-based indices
/// for both the initial selection and the response.
#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ListDialogRequest {
    pub title: String,
    pub prompt: Vec<String>,
    pub items: Vec<String>,
    pub multiple: bool,
    pub initial: Vec<usize>,
    /// Width and height of the list in pixels.
    pub list_size: [u32; 2],
    pub ok_label: String,
    pub cancel_label: String,
}

#[derive(Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    from = "ListDialogWireResponse"
)]
pub enum ListDialogResponse {
    Selected { indices: Vec<usize> },
    Dismissed,
}

// An empty struct variant also rejects unexpected fields on dismissal.
#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ListDialogWireResponse {
    Selected { indices: Vec<usize> },
    Dismissed {},
}

impl From<ListDialogWireResponse> for ListDialogResponse {
    fn from(response: ListDialogWireResponse) -> Self {
        match response {
            ListDialogWireResponse::Selected { indices } => Self::Selected { indices },
            ListDialogWireResponse::Dismissed {} => Self::Dismissed,
        }
    }
}

pub(crate) async fn select_list(
    runtime: &RuntimeContext,
    request: Rc<ListDialogRequest>,
) -> Result<ListDialogResponse, RuntimeError> {
    present_dialog(runtime, list_unavailable, |host| host.select_list(request)).await
}

pub(crate) fn list_unavailable() -> RuntimeError {
    crate::build_runtime_error("The active host does not provide list dialogs")
        .with_identifier("RunMat:host:ListDialogUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub(crate) async fn ask_question(
    runtime: &RuntimeContext,
    request: Rc<QuestionDialogRequest>,
) -> Result<QuestionDialogResponse, RuntimeError> {
    present_dialog(runtime, question_unavailable, |host| {
        host.ask_question(request)
    })
    .await
}

pub(crate) async fn request_input(
    runtime: &RuntimeContext,
    request: Rc<InputDialogRequest>,
) -> Result<InputDialogResponse, RuntimeError> {
    present_dialog(runtime, input_unavailable, |host| {
        host.request_input(request)
    })
    .await
}

async fn present_dialog<T>(
    runtime: &RuntimeContext,
    unavailable: fn() -> RuntimeError,
    present: impl FnOnce(
        &dyn super::RuntimeHostService,
    ) -> RuntimeServiceFuture<Result<T, RuntimeError>>,
) -> Result<T, RuntimeError> {
    runtime.require_interactive_startup()?;
    let host = runtime.service_ports().host().ok_or_else(unavailable)?;
    // The host operation is lazy. A cancelled invocation drops the request's
    // future so the owning application can retire the pending modal.
    runtime
        .cpu_cooperation()
        .await_cancellable(async { present(host.as_ref()).await })
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
}

pub(crate) fn input_unavailable() -> RuntimeError {
    crate::build_runtime_error("The active host does not provide text input dialogs")
        .with_identifier("RunMat:host:InputDialogUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub(crate) fn question_unavailable() -> RuntimeError {
    crate::build_runtime_error("The active host does not provide question dialogs")
        .with_identifier("RunMat:host:QuestionDialogUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

pub(crate) fn select_file_open(
    runtime: Option<&RuntimeContext>,
    request: runmat_filesystem::OpenFileDialogRequest,
) -> RuntimeServiceFuture<Result<Option<runmat_filesystem::OpenFileDialogSelection>, RuntimeError>>
{
    if let Some(Err(error)) = runtime.map(RuntimeContext::require_interactive_startup) {
        return Box::pin(async move { Err(error) });
    }
    let Some(host) = runtime.and_then(|runtime| runtime.service_ports().host().cloned()) else {
        return Box::pin(async { Ok(None) });
    };
    host.select_file_open(request)
}

pub(crate) fn select_file_save(
    runtime: Option<&RuntimeContext>,
    request: runmat_filesystem::SaveFileDialogRequest,
) -> RuntimeServiceFuture<Result<Option<runmat_filesystem::SaveFileDialogSelection>, RuntimeError>>
{
    if let Some(Err(error)) = runtime.map(RuntimeContext::require_interactive_startup) {
        return Box::pin(async move { Err(error) });
    }
    let Some(host) = runtime.and_then(|runtime| runtime.service_ports().host().cloned()) else {
        return Box::pin(async { Ok(None) });
    };
    host.select_file_save(request)
}

pub(crate) fn select_directory(
    runtime: Option<&RuntimeContext>,
    request: runmat_filesystem::DirectoryDialogRequest,
) -> RuntimeServiceFuture<Result<Option<runmat_filesystem::DirectoryDialogSelection>, RuntimeError>>
{
    if let Some(Err(error)) = runtime.map(RuntimeContext::require_interactive_startup) {
        return Box::pin(async move { Err(error) });
    }
    let Some(host) = runtime.and_then(|runtime| runtime.service_ports().host().cloned()) else {
        return Box::pin(async { Ok(None) });
    };
    host.select_directory(request)
}
