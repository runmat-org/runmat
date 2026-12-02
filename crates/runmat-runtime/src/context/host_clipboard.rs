//! Clipboard effects belong to the selected application host, never ambient OS state.
use super::RuntimeContext;
use crate::RuntimeError;
use std::rc::Rc;

#[derive(Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", from = "ClipboardWireRequest")]
pub enum ClipboardRequest {
    ReadText,
    WriteText { text: String },
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ClipboardWireRequest {
    ReadText {},
    WriteText { text: String },
}
impl From<ClipboardWireRequest> for ClipboardRequest {
    fn from(value: ClipboardWireRequest) -> Self {
        match value {
            ClipboardWireRequest::ReadText {} => Self::ReadText,
            ClipboardWireRequest::WriteText { text } => Self::WriteText { text },
        }
    }
}

#[derive(Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "snake_case",
    from = "ClipboardWireResponse"
)]
pub enum ClipboardResponse {
    /// None is a successful host observation of no retrievable text, not a
    /// permission error, absent host or failed transport.
    Text {
        text: Option<String>,
    },
    Written,
}

#[derive(serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ClipboardWireResponse {
    Text {
        #[serde(deserialize_with = "required_text")]
        text: Option<String>,
    },
    Written {},
}
fn required_text<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    <Option<String> as serde::Deserialize<'de>>::deserialize(deserializer)
}
impl From<ClipboardWireResponse> for ClipboardResponse {
    fn from(value: ClipboardWireResponse) -> Self {
        match value {
            ClipboardWireResponse::Text { text } => Self::Text { text },
            ClipboardWireResponse::Written {} => Self::Written,
        }
    }
}

/// A session clipboard selected by a local application, such as the CLI's
/// operating-system clipboard. Installing it leaves console, interaction and
/// document services unchanged. Workers never inherit it from a session.
pub trait RuntimeClipboardService {
    /// Start on first poll. A write the platform accepted is not undone by drop.
    fn request_clipboard(
        &self,
        request: Rc<ClipboardRequest>,
    ) -> super::RuntimeServiceFuture<Result<ClipboardResponse, RuntimeError>>;
}

pub(crate) async fn request(
    runtime: &RuntimeContext,
    request: Rc<ClipboardRequest>,
) -> Result<ClipboardResponse, RuntimeError> {
    // A session port does not become worker authority through an invocation
    // clone; a worker's separately installed host still applies.
    if let Some(service) = runtime
        .service_ports()
        .clipboard()
        .filter(|_| runtime.execution_assignment().is_none())
    {
        return runtime
            .cpu_cooperation()
            .await_cancellable(async { service.request_clipboard(request).await })
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    }
    let host = runtime.service_ports().host().ok_or_else(unavailable)?;
    runtime
        .cpu_cooperation()
        .await_cancellable(async { host.request_clipboard(request).await })
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?
}

pub(crate) fn unavailable() -> RuntimeError {
    crate::build_runtime_error("The selected host does not provide clipboard access")
        .with_identifier("RunMat:host:ClipboardUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipboard_wire_rejects_extra_action_and_acknowledgement_fields() {
        assert!(serde_json::from_value::<ClipboardRequest>(
            serde_json::json!({"kind":"read_text","text":"foreign"})
        )
        .is_err());
        assert!(serde_json::from_value::<ClipboardResponse>(
            serde_json::json!({"kind":"written","text":"foreign"})
        )
        .is_err());
        assert!(
            serde_json::from_value::<ClipboardResponse>(serde_json::json!({"kind":"text"}))
                .is_err()
        );
        for value in [
            serde_json::json!({"kind":"text","text":null}),
            serde_json::json!({"kind":"text","text":""}),
        ] {
            assert!(serde_json::from_value::<ClipboardResponse>(value).is_ok());
        }
    }
}
