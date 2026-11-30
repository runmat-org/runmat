//! The JSON form of a secret vault request and reply. The browser host's page
//! handler (`RunMatWasm.setSecretHandler`) and the RunMat Server routes
//! (`/v1/orgs/{org}/secret-vault/requests` and the execution driver route) use
//! the same shape, so a host forwards a request without rewriting it:
//!
//! - `{op: "read", name}` replies `{value: string}`
//! - `{op: "exists", name}` replies `{exists: boolean}`
//! - `{op: "list"}` replies `{secrets: [{name, metadata}]}`
//! - `{op: "write", name, value, overwrite}`, `{op: "remove", name}`,
//!   `{op: "rename", from, to}` and `{op: "writeMetadata", name, metadata}`
//!   reply `{}`
//! - `{op: "readMetadata", name}` replies `{metadata}`
//!
//! `metadata` is an array of `[key, value]` pairs with JSON values, in key
//! order. A page handler refuses with `{error: kind}`; the server refuses with
//! an HTTP status and an `error.code` (see [`server_refusal`]).

use super::{
    SecretListing, SecretMetadata, SecretName, SecretValue, SecretVaultError, SecretVaultReply,
    SecretVaultRequest,
};
use serde_json::{json, Value as Json};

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

/// The JSON request. A write carries the value; the caller sends this object
/// once and drops it.
pub fn request_json(request: &SecretVaultRequest) -> Json {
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

/// Decode the reply to `request`. `{error: kind}` is a page handler refusal.
pub fn parse_reply(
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
            Some("HostFailure") => SecretVaultError::HostFailure(
                reply
                    .get("detail")
                    .and_then(Json::as_str)
                    .unwrap_or("the store gave no detail")
                    .to_owned(),
            ),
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

/// Decode a request in the [`request_json`] form. A relaying host (a local
/// worker's parent process) uses this to answer from its own store.
pub fn parse_request(request: &Json) -> Result<SecretVaultRequest, SecretVaultError> {
    let name = |key: &str| {
        request
            .get(key)
            .and_then(Json::as_str)
            .ok_or(SecretVaultError::InvalidName)
            .and_then(SecretName::parse)
    };
    match request.get("op").and_then(Json::as_str) {
        Some("read") => Ok(SecretVaultRequest::Read(name("name")?)),
        Some("exists") => Ok(SecretVaultRequest::Exists(name("name")?)),
        Some("list") => Ok(SecretVaultRequest::List),
        Some("write") => Ok(SecretVaultRequest::Write {
            name: name("name")?,
            value: SecretValue::new(
                request
                    .get("value")
                    .and_then(Json::as_str)
                    .ok_or(SecretVaultError::InvalidResponse)?
                    .to_owned(),
            )?,
            overwrite: request
                .get("overwrite")
                .and_then(Json::as_bool)
                .ok_or(SecretVaultError::InvalidResponse)?,
        }),
        Some("remove") => Ok(SecretVaultRequest::Remove(name("name")?)),
        Some("rename") => Ok(SecretVaultRequest::Rename {
            from: name("from")?,
            to: name("to")?,
        }),
        Some("readMetadata") => Ok(SecretVaultRequest::ReadMetadata(name("name")?)),
        Some("writeMetadata") => Ok(SecretVaultRequest::WriteMetadata {
            name: name("name")?,
            metadata: parse_metadata(request.get("metadata"))?,
        }),
        _ => Err(SecretVaultError::InvalidResponse),
    }
}

/// The JSON reply that [`parse_reply`] decodes, including `{error: kind}`
/// refusals. A host failure keeps its store description as `detail`.
pub fn reply_json(reply: &Result<SecretVaultReply, SecretVaultError>) -> Json {
    match reply {
        Ok(SecretVaultReply::Value(value)) => json!({"value": value.expose()}),
        Ok(SecretVaultReply::Exists(exists)) => json!({"exists": exists}),
        Ok(SecretVaultReply::List(listing)) => json!({
            "secrets": listing
                .iter()
                .map(|entry| json!({"name": entry.name.as_str(), "metadata": metadata_json(&entry.metadata)}))
                .collect::<Vec<_>>(),
        }),
        Ok(SecretVaultReply::Metadata(metadata)) => json!({"metadata": metadata_json(metadata)}),
        Ok(SecretVaultReply::Done) => json!({}),
        Err(SecretVaultError::HostFailure(detail)) => {
            json!({"error": "HostFailure", "detail": detail})
        }
        Err(error) => json!({"error": error.kind()}),
    }
}

/// The runtime error for a RunMat Server refusal, from the HTTP status and the
/// body's `error.code`. The TypeScript host's `serverSecretRefusal`
/// (bindings/ts/src/server-secret-vault.ts) applies the same table.
///
/// | code | error |
/// |---|---|
/// | `secret_vault.not_found` | NotFound |
/// | `secret_vault.already_exists` | AlreadyExists |
/// | `secret_vault.invalid_name` | InvalidName |
/// | `secret_vault.value_too_large` | ValueTooLarge |
/// | `secret_vault.disabled`, `secret_vault.key_provider_unavailable`, `secret_vault.deleted` | Unavailable |
/// | anything else | HostFailure naming the status and code |
pub fn server_refusal(status: u16, code: Option<&str>) -> SecretVaultError {
    match code {
        Some("secret_vault.not_found") => SecretVaultError::NotFound,
        Some("secret_vault.already_exists") => SecretVaultError::AlreadyExists,
        Some("secret_vault.invalid_name") => SecretVaultError::InvalidName,
        Some("secret_vault.value_too_large") => SecretVaultError::ValueTooLarge,
        Some(
            "secret_vault.disabled"
            | "secret_vault.key_provider_unavailable"
            | "secret_vault.deleted",
        ) => SecretVaultError::Unavailable,
        Some(code) => SecretVaultError::HostFailure(format!(
            "the RunMat Server refused the request (HTTP {status}, {})",
            bounded_code(code)
        )),
        None => SecretVaultError::HostFailure(format!(
            "the RunMat Server refused the request (HTTP {status})"
        )),
    }
}

/// Server codes are short ASCII identifiers; anything else is not echoed.
fn bounded_code(code: &str) -> &str {
    if code.len() <= 64
        && code
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        code
    } else {
        "unrecognized code"
    }
}

/// The `error.code` of a server error body (`{"error": {"code": ...}}`).
pub fn server_error_code(body: &[u8]) -> Option<String> {
    let body: Json = serde_json::from_slice(body).ok()?;
    body.get("error")?.get("code")?.as_str().map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relayed_requests_and_replies_decode_to_the_same_values() {
        let name = SecretName::parse("Team/Api").unwrap();
        let requests = [
            SecretVaultRequest::Read(name.clone()),
            SecretVaultRequest::List,
            SecretVaultRequest::Write {
                name: name.clone(),
                value: SecretValue::new("v-1".into()).unwrap(),
                overwrite: true,
            },
            SecretVaultRequest::Rename {
                from: name.clone(),
                to: SecretName::parse("Team/Other").unwrap(),
            },
        ];
        for request in &requests {
            let relayed = parse_request(&request_json(request)).unwrap();
            assert_eq!(request_json(&relayed), request_json(request));
        }
        let read = SecretVaultRequest::Read(name);
        let reply = reply_json(&Ok(SecretVaultReply::Value(
            SecretValue::new("v-1".into()).unwrap(),
        )));
        match parse_reply(&read, &reply).unwrap() {
            SecretVaultReply::Value(value) => assert_eq!(value.expose(), "v-1"),
            other => panic!("unexpected reply {other:?}"),
        }
        for error in [
            SecretVaultError::NotFound,
            SecretVaultError::Unavailable,
            SecretVaultError::HostFailure("keychain locked".into()),
        ] {
            let reply = reply_json(&Err(error.clone()));
            assert_eq!(parse_reply(&read, &reply).unwrap_err(), error);
        }
        assert!(parse_request(&json!({"op": "drop"})).is_err());
    }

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

    #[test]
    fn server_codes_map_to_refusals() {
        let code = |body: &str| server_error_code(body.as_bytes());
        assert_eq!(
            code(r#"{"error":{"code":"secret_vault.not_found","message":"m"}}"#).as_deref(),
            Some("secret_vault.not_found")
        );
        assert_eq!(code("not json"), None);
        for (status, text, expected) in [
            (404, "secret_vault.not_found", SecretVaultError::NotFound),
            (
                409,
                "secret_vault.already_exists",
                SecretVaultError::AlreadyExists,
            ),
            (
                400,
                "secret_vault.invalid_name",
                SecretVaultError::InvalidName,
            ),
            (
                413,
                "secret_vault.value_too_large",
                SecretVaultError::ValueTooLarge,
            ),
            (503, "secret_vault.disabled", SecretVaultError::Unavailable),
            (
                503,
                "secret_vault.key_provider_unavailable",
                SecretVaultError::Unavailable,
            ),
            (410, "secret_vault.deleted", SecretVaultError::Unavailable),
        ] {
            assert_eq!(server_refusal(status, Some(text)), expected, "{text}");
        }
        assert_eq!(
            server_refusal(500, Some("secret_vault.failed")),
            SecretVaultError::HostFailure(
                "the RunMat Server refused the request (HTTP 500, secret_vault.failed)".into()
            )
        );
        assert_eq!(
            server_refusal(401, Some("<script>")),
            SecretVaultError::HostFailure(
                "the RunMat Server refused the request (HTTP 401, unrecognized code)".into()
            )
        );
        assert_eq!(
            server_refusal(502, None),
            SecretVaultError::HostFailure(
                "the RunMat Server refused the request (HTTP 502)".into()
            )
        );
    }
}
