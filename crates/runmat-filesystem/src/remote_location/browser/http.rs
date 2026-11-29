//! Synchronous `XMLHttpRequest` for the browser storage clients. Runs execute
//! in a worker, where synchronous requests may return binary bodies.
//!
//! Signed URLs and SAS tokens are bearer credentials: errors name the object,
//! never the URL.

use std::io;

use js_sys::{ArrayBuffer, Uint8Array};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{XmlHttpRequest, XmlHttpRequestResponseType};

const TIMEOUT_MS: u32 = 120_000;

pub(super) struct Response {
    pub status: u16,
    pub body: Vec<u8>,
    xhr: XmlHttpRequest,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<String> {
        self.xhr.get_response_header(name).ok().flatten()
    }

    pub fn ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// An error for a failed response about `what` (an object or a listing),
    /// with the service's error code and message when it sent XML or JSON.
    pub fn error(&self, what: &str) -> io::Error {
        let kind = match self.status {
            404 => io::ErrorKind::NotFound,
            401 | 403 => io::ErrorKind::PermissionDenied,
            _ => io::ErrorKind::Other,
        };
        let text = self.text();
        let detail = xml_text(&text, "Code")
            .map(|code| match xml_text(&text, "Message") {
                Some(message) => format!("{code}: {message}"),
                None => code,
            })
            .or_else(|| json_message(&text))
            .map(|detail| format!(" ({detail})"))
            .unwrap_or_default();
        io::Error::new(
            kind,
            format!(
                "{what}: the storage service answered HTTP {}{detail}",
                self.status
            ),
        )
    }
}

fn xml_text(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let start = text.find(&open)? + open.len();
    let end = text[start..].find("</")? + start;
    Some(text[start..end].trim().to_string()).filter(|value| !value.is_empty())
}

pub(super) fn json_message(text: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    value
        .get("message")
        .or_else(|| value.get("error").and_then(|error| error.get("message")))
        .and_then(|message| message.as_str())
        .map(str::to_string)
}

fn js_error(op: &str, err: JsValue) -> io::Error {
    let msg = err
        .as_string()
        .or_else(|| err.dyn_ref::<js_sys::Error>().map(|e| e.message().into()))
        .unwrap_or_else(|| format!("{err:?}"));
    io::Error::other(format!("{op}: {msg}"))
}

/// Send one request and wait for the whole response. `what` names the object
/// for error messages.
pub(super) fn send(
    method: &str,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
    what: &str,
) -> io::Result<Response> {
    let xhr = XmlHttpRequest::new().map_err(|err| js_error("XMLHttpRequest", err))?;
    xhr.open_with_async(method, url, false)
        .map_err(|err| js_error("XMLHttpRequest.open", err))?;
    xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
    xhr.set_timeout(TIMEOUT_MS);
    for (name, value) in headers {
        xhr.set_request_header(name, value)
            .map_err(|err| js_error("XMLHttpRequest.setRequestHeader", err))?;
    }
    let sent = match body {
        Some(bytes) => {
            let array = Uint8Array::new_with_length(bytes.len() as u32);
            array.copy_from(bytes);
            xhr.send_with_opt_js_u8_array(Some(&array))
        }
        None => xhr.send(),
    };
    let status = xhr.status().unwrap_or(0);
    if sent.is_err() || status == 0 {
        return Err(io::Error::new(
            io::ErrorKind::ConnectionRefused,
            format!(
                "{what}: the request failed before the storage service answered \
(network error, or the bucket's CORS rules do not allow this page's origin)"
            ),
        ));
    }
    let body = match xhr.response() {
        Ok(value) if value.is_instance_of::<ArrayBuffer>() => Uint8Array::new(&value).to_vec(),
        _ => Vec::new(),
    };
    Ok(Response { status, body, xhr })
}

/// RFC 3986 encoding of one path segment or query component.
pub(super) fn encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// A key as a URL path: each segment encoded, `/` kept.
pub(super) fn encode_key(key: &str) -> String {
    key.split('/').map(encode).collect::<Vec<_>>().join("/")
}
