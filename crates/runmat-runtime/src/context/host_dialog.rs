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

pub(crate) async fn ask_question(
    runtime: &RuntimeContext,
    request: Rc<QuestionDialogRequest>,
) -> Result<QuestionDialogResponse, RuntimeError> {
    let host = runtime
        .service_ports()
        .host()
        .ok_or_else(question_unavailable)?;
    // The host operation is lazy. A cancelled invocation drops the request's
    // future so the owning application can retire the pending modal.
    runtime
        .cpu_cooperation()
        .await_cancellable(async { host.ask_question(request).await })
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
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
    let Some(host) = runtime.and_then(|runtime| runtime.service_ports().host().cloned()) else {
        return Box::pin(async { Ok(None) });
    };
    host.select_directory(request)
}
