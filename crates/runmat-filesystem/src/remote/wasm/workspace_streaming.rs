use super::RemoteFsProvider;
use crate::{
    remote::workspace_streaming::{
        invalid_response, status_error, DownloadSink, RemoteWorkspaceTransport, CONTENT_TYPE,
        DOWNLOAD_BUFFER,
    },
    workspace::streaming::{wire, WorkspaceContentUploadHeader, MAX_WORKSPACE_CONTROL_BYTES},
};
use async_trait::async_trait;
use js_sys::{Array, Reflect, Uint8Array};
use serde::{de::DeserializeOwned, Serialize};
use std::io;
use url::Url;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    AbortController, AbortSignal, Headers, ReadableStreamDefaultReader, Request,
    RequestCredentials, RequestInit, RequestRedirect, Response, Window, WorkerGlobalScope,
};

#[async_trait(?Send)]
impl RemoteWorkspaceTransport for RemoteFsProvider {
    fn project_url(&self) -> &Url {
        &self.base
    }

    fn preferred_upload_chunk(&self) -> usize {
        self.chunk_bytes
    }

    async fn control<I: Serialize, O: DeserializeOwned>(
        &self,
        route: &'static str,
        request: &I,
        checkpoint: crate::workspace::streaming::WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<O> {
        let headers = Headers::new().map_err(web_error)?;
        header(&headers, "Accept", CONTENT_TYPE)?;
        header(&headers, "Content-Type", CONTENT_TYPE)?;
        header(&headers, "X-RunMat-Client", "remote-fs-wasm")?;
        if let Some(auth) = &self.auth_header {
            header(&headers, "Authorization", auth)?;
        }
        let url = self.endpoint(route, &[])?;
        let body = wire::encode(request)?;
        checkpoint()?;
        let response = self
            .workspace_fetch("POST", &url, headers, Some(&body), true)
            .await?;
        if response
            .response
            .headers()
            .get("content-type")
            .map_err(web_error)?
            .as_deref()
            .and_then(|value| value.split(';').next())
            .map(str::trim)
            != Some(CONTENT_TYPE)
        {
            return Err(invalid_response(
                "workspace control response must be application/cbor",
            ));
        }
        let mut bytes = Vec::new();
        let reader = BodyReader::new(&response.response)?;
        while let Some(chunk) = reader.next().await? {
            let size = bytes
                .len()
                .checked_add(chunk.length() as usize)
                .filter(|size| *size <= MAX_WORKSPACE_CONTROL_BYTES)
                .ok_or_else(|| {
                    invalid_response("workspace control response exceeds its transport budget")
                })?;
            let old = bytes.len();
            bytes.resize(size, 0);
            chunk.copy_to(&mut bytes[old..]);
        }
        wire::decode(&bytes)
    }

    async fn download(&self, url: &Url, sink: &mut DownloadSink<'_>) -> io::Result<()> {
        let headers = Headers::new().map_err(web_error)?;
        let response = self
            .workspace_fetch("GET", url.as_str(), headers, None, false)
            .await?;
        if response.response.status() != 200 {
            return Err(invalid_response(
                "workspace download did not return the full object",
            ));
        }
        let reader = BodyReader::new(&response.response)?;
        loop {
            sink.checkpoint()?;
            let Some(chunk) = reader.next().await? else {
                return Ok(());
            };
            let mut offset = 0;
            while offset < chunk.length() {
                let end = offset
                    .saturating_add(DOWNLOAD_BUFFER as u32)
                    .min(chunk.length());
                let bounded = chunk.subarray(offset, end).to_vec();
                sink.write(&bounded).await?;
                offset = end;
            }
        }
    }

    async fn upload(
        &self,
        url: &Url,
        signed_headers: &[WorkspaceContentUploadHeader],
        bytes: &[u8],
    ) -> io::Result<()> {
        let headers = Headers::new().map_err(web_error)?;
        for signed in signed_headers {
            header(&headers, &signed.name, &signed.value)?;
        }
        self.workspace_fetch("PUT", url.as_str(), headers, Some(bytes), false)
            .await?;
        Ok(())
    }
}

impl RemoteFsProvider {
    async fn workspace_fetch(
        &self,
        method: &str,
        url: &str,
        headers: Headers,
        body: Option<&[u8]>,
        project_control: bool,
    ) -> io::Result<LiveResponse> {
        let abort = AbortOnDrop(AbortController::new().map_err(web_error)?);
        let signal = AbortSignal::any(&Array::of2(
            &abort.0.signal(),
            &AbortSignal::timeout_with_u32(self.timeout_ms),
        ));
        let options = RequestInit::new();
        options.set_method(method);
        options.set_headers(headers.as_ref());
        options.set_redirect(RequestRedirect::Error);
        options.set_signal(Some(&signal));
        options.set_credentials(if project_control {
            RequestCredentials::SameOrigin
        } else {
            RequestCredentials::Omit
        });
        if let Some(bytes) = body {
            options.set_body(Uint8Array::from(bytes).as_ref());
        }
        let request = Request::new_with_str_and_init(url, &options).map_err(web_error)?;
        let global = js_sys::global();
        let future = if let Some(window) = global.dyn_ref::<Window>() {
            window.fetch_with_request(&request)
        } else if let Some(worker) = global.dyn_ref::<WorkerGlobalScope>() {
            worker.fetch_with_request(&request)
        } else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "workspace fetch needs a browser window or worker",
            ));
        };
        let response = JsFuture::from(future)
            .await
            .map_err(web_error)?
            .dyn_into::<Response>()
            .map_err(web_error)?;
        if !response.ok() {
            return Err(status_error(response.status()));
        }
        Ok(LiveResponse {
            response,
            _abort: abort,
        })
    }
}

struct AbortOnDrop(AbortController);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct LiveResponse {
    response: Response,
    _abort: AbortOnDrop,
}

struct BodyReader(Option<ReadableStreamDefaultReader>);

impl BodyReader {
    fn new(response: &Response) -> io::Result<Self> {
        Ok(Self(
            response
                .body()
                .map(|body| {
                    body.get_reader()
                        .dyn_into::<ReadableStreamDefaultReader>()
                        .map_err(|_| invalid_response("workspace response body is not readable"))
                })
                .transpose()?,
        ))
    }

    async fn next(&self) -> io::Result<Option<Uint8Array>> {
        let Some(reader) = &self.0 else {
            return Ok(None);
        };
        let item = JsFuture::from(reader.read()).await.map_err(web_error)?;
        let done = Reflect::get(&item, &JsValue::from_str("done"))
            .map_err(web_error)?
            .as_bool()
            .ok_or_else(|| invalid_response("workspace stream returned no completion state"))?;
        if done {
            Ok(None)
        } else {
            let value = Reflect::get(&item, &JsValue::from_str("value")).map_err(web_error)?;
            value
                .dyn_into::<Uint8Array>()
                .map(Some)
                .map_err(|_| invalid_response("workspace stream returned a non-byte chunk"))
        }
    }
}

fn header(headers: &Headers, name: &str, value: &str) -> io::Result<()> {
    headers.append(name, value).map_err(web_error)
}

fn web_error(_: JsValue) -> io::Error {
    // Fetch errors can contain signed URLs; never expose the raw exception.
    io::Error::other("workspace fetch failed")
}
