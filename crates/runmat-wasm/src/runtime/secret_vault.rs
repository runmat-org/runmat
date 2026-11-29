//! The browser host's secret store. The page owns storage: `setSecretHandler`
//! installs one JavaScript function that receives every getSecret-family
//! request and resolves its reply.
//!
//! Request objects carry `op` and the operation's fields:
//! - `{op: "read", name}` resolves `{value: string}`
//! - `{op: "exists", name}` resolves `{exists: boolean}`
//! - `{op: "list"}` resolves `{secrets: [{name, metadata}]}`, in name order
//! - `{op: "write", name, value, overwrite}`, `{op: "remove", name}`,
//!   `{op: "rename", from, to}` and `{op: "writeMetadata", name, metadata}`
//!   resolve `{}`
//! - `{op: "readMetadata", name}` resolves `{metadata}`
//!
//! `metadata` is an array of `[key, value]` pairs with JSON values, in key
//! order. A store that refuses a request resolves `{error: kind}` where kind is
//! `NotFound`, `AlreadyExists`, `InvalidName`, `ValueTooLarge` or
//! `Unavailable`; a rejected promise is a host failure. Values never appear in
//! RunMat errors or logs.

use runmat_execution::CancellationToken;
use runmat_runtime::context::{
    RuntimeSecretVault, RuntimeServiceFuture, SecretListing, SecretMetadata, SecretName,
    SecretValue, SecretVaultError, SecretVaultReply, SecretVaultRequest,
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

fn metadata_json(metadata: &SecretMetadata) -> Json {
    Json::Array(
        metadata
            .iter()
            .map(|(key, value)| json!([key, value]))
            .collect(),
    )
}

fn parse_metadata(value: Option<&Json>) -> Result<SecretMetadata, SecretVaultError> {
    let Some(Json::Array(pairs)) = value else {
        return Err(SecretVaultError::InvalidResponse);
    };
    pairs
        .iter()
        .map(|pair| match pair.as_array().map(Vec::as_slice) {
            Some([Json::String(key), value]) => Ok((key.clone(), value.clone())),
            _ => Err(SecretVaultError::InvalidResponse),
        })
        .collect()
}

fn parse_name(value: Option<&Json>) -> Result<SecretName, SecretVaultError> {
    value
        .and_then(Json::as_str)
        .ok_or(SecretVaultError::InvalidResponse)
        .and_then(|name| SecretName::parse(name).map_err(|_| SecretVaultError::InvalidResponse))
}

/// The JSON request. A write carries the value; it lives only in this request
/// object and the JavaScript call.
fn request_json(request: &SecretVaultRequest) -> Json {
    match request {
        SecretVaultRequest::Read(name) => json!({"op": "read", "name": name.as_str()}),
        SecretVaultRequest::Exists(name) => json!({"op": "exists", "name": name.as_str()}),
        SecretVaultRequest::List => json!({"op": "list"}),
        SecretVaultRequest::Write {
            name,
            value,
            overwrite,
        } => json!({
            "op": "write",
            "name": name.as_str(),
            "value": value.expose(),
            "overwrite": overwrite,
        }),
        SecretVaultRequest::Remove(name) => json!({"op": "remove", "name": name.as_str()}),
        SecretVaultRequest::Rename { from, to } => {
            json!({"op": "rename", "from": from.as_str(), "to": to.as_str()})
        }
        SecretVaultRequest::ReadMetadata(name) => {
            json!({"op": "readMetadata", "name": name.as_str()})
        }
        SecretVaultRequest::WriteMetadata { name, metadata } => json!({
            "op": "writeMetadata",
            "name": name.as_str(),
            "metadata": metadata_json(metadata),
        }),
    }
}

fn parse_reply(
    request: &SecretVaultRequest,
    reply: &Json,
) -> Result<SecretVaultReply, SecretVaultError> {
    if let Some(kind) = reply.get("error") {
        return Err(match kind.as_str() {
            Some("NotFound") => SecretVaultError::NotFound,
            Some("AlreadyExists") => SecretVaultError::AlreadyExists,
            Some("InvalidName") => SecretVaultError::InvalidName,
            Some("ValueTooLarge") => SecretVaultError::ValueTooLarge,
            Some("Unavailable") => SecretVaultError::Unavailable,
            _ => SecretVaultError::InvalidResponse,
        });
    }
    match request {
        SecretVaultRequest::Read(_) => {
            let value = reply
                .get("value")
                .and_then(Json::as_str)
                .ok_or(SecretVaultError::InvalidResponse)?;
            Ok(SecretVaultReply::Value(SecretValue::new(value.to_owned())?))
        }
        SecretVaultRequest::Exists(_) => reply
            .get("exists")
            .and_then(Json::as_bool)
            .map(SecretVaultReply::Exists)
            .ok_or(SecretVaultError::InvalidResponse),
        SecretVaultRequest::List => {
            let Some(Json::Array(entries)) = reply.get("secrets") else {
                return Err(SecretVaultError::InvalidResponse);
            };
            let mut listing = entries
                .iter()
                .map(|entry| {
                    Ok(SecretListing {
                        name: parse_name(entry.get("name"))?,
                        metadata: match entry.get("metadata") {
                            None => Vec::new(),
                            metadata => parse_metadata(metadata)?,
                        },
                    })
                })
                .collect::<Result<Vec<_>, SecretVaultError>>()?;
            listing.sort_by(|left, right| left.name.as_str().cmp(right.name.as_str()));
            Ok(SecretVaultReply::List(listing))
        }
        SecretVaultRequest::ReadMetadata(_) => {
            parse_metadata(reply.get("metadata")).map(SecretVaultReply::Metadata)
        }
        SecretVaultRequest::Write { .. }
        | SecretVaultRequest::Remove(_)
        | SecretVaultRequest::Rename { .. }
        | SecretVaultRequest::WriteMetadata { .. } => Ok(SecretVaultReply::Done),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_and_replies_round_trip_through_json() {
        let name = SecretName::parse("Team/Api").unwrap();
        let metadata = vec![("Owner".to_string(), json!(["ops"]))];
        let request = SecretVaultRequest::WriteMetadata {
            name: name.clone(),
            metadata: metadata.clone(),
        };
        assert_eq!(
            request_json(&request),
            json!({"op": "writeMetadata", "name": "Team/Api", "metadata": [["Owner", ["ops"]]]})
        );
        let read = SecretVaultRequest::ReadMetadata(name.clone());
        match parse_reply(&read, &json!({"metadata": [["Owner", ["ops"]]]})).unwrap() {
            SecretVaultReply::Metadata(parsed) => assert_eq!(parsed, metadata),
            other => panic!("{other:?}"),
        }
        let missing = SecretVaultRequest::Read(name);
        assert_eq!(
            parse_reply(&missing, &json!({"error": "NotFound"})).unwrap_err(),
            SecretVaultError::NotFound
        );
        assert_eq!(
            parse_reply(&missing, &json!({})).unwrap_err(),
            SecretVaultError::InvalidResponse
        );
    }
}
