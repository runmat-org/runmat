//! The browser host's secret store. The page owns storage: `setSecretHandler`
//! installs one JavaScript function that receives every getSecret-family
//! request and resolves its reply.
//!
//! Requests and replies use the shared JSON form documented in
//! `runmat_runtime::context::secret_vault_wire`. A store that refuses a
//! request resolves `{error: kind}` where kind is `NotFound`, `AlreadyExists`,
//! `InvalidName`, `ValueTooLarge` or `Unavailable`; a rejected promise is a
//! host failure. Values never appear in RunMat errors or logs.

use runmat_execution::CancellationToken;
use runmat_runtime::context::secret_vault_wire::{parse_reply, request_json};
use runmat_runtime::context::{
    RuntimeSecretVault, RuntimeServiceFuture, SecretVaultError, SecretVaultReply,
    SecretVaultRequest,
};
use serde::Serialize;
use serde_json::{json, Value as Json};
use wasm_bindgen::prelude::*;

pub(crate) struct JsSecretVault {
    handler: js_sys::Function,
}

impl JsSecretVault {
    pub(crate) fn new(handler: js_sys::Function) -> Self {
        Self { handler }
    }
}

struct Retirement(Option<web_sys::AbortController>);

impl Drop for Retirement {
    fn drop(&mut self) {
        if let Some(controller) = &self.0 {
            controller.abort();
        }
    }
}

fn host_failure(cause: &JsValue) -> SecretVaultError {
    let detail = js_sys::Reflect::get(cause, &"message".into())
        .ok()
        .and_then(|message| message.as_string())
        .unwrap_or_else(|| "the browser host rejected the request".into());
    SecretVaultError::HostFailure(detail)
}

impl RuntimeSecretVault for JsSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        let handler = self.handler.clone();
        Box::pin(async move {
            if cancellation.is_cancelled() {
                return Err(SecretVaultError::HostFailure(
                    "the request was cancelled".into(),
                ));
            }
            let encoded = request_json(&request)
                .serialize(&serde_wasm_bindgen::Serializer::json_compatible())
                .map_err(|_| {
                    SecretVaultError::HostFailure("could not encode the request".into())
                })?;
            let controller =
                web_sys::AbortController::new().map_err(|cause| host_failure(&cause))?;
            let mut retirement = Retirement(Some(controller));
            let signal = retirement.0.as_ref().expect("new request").signal();
            let pending = handler
                .call2(&JsValue::UNDEFINED, &encoded, signal.as_ref())
                .map_err(|cause| host_failure(&cause))?;
            let reply = wasm_bindgen_futures::JsFuture::from(js_sys::Promise::resolve(&pending))
                .await
                .map_err(|cause| host_failure(&cause))?;
            retirement.0.take();
            let reply: Json = if reply.is_undefined() || reply.is_null() {
                json!({})
            } else {
                serde_wasm_bindgen::from_value(reply)
                    .map_err(|_| SecretVaultError::InvalidResponse)?
            };
            parse_reply(&request, &reply)
        })
    }
}
