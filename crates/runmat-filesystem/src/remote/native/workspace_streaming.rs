use super::RemoteFsProvider;
use crate::{
    remote::workspace_streaming::{
        invalid_response, status_error, DownloadSink, RemoteWorkspaceTransport, CONTENT_TYPE,
        DOWNLOAD_BUFFER,
    },
    workspace::streaming::{
        wire, WorkspaceContentUploadHeader, WorkspaceTransferCheckpoint,
        MAX_WORKSPACE_CONTROL_BYTES,
    },
};
use async_trait::async_trait;
use reqwest::{
    blocking::{RequestBuilder, Response},
    header, StatusCode,
};
use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, ErrorKind, Read};
use url::Url;

/// One credential generation from the host's selected project auth broker.
pub struct NativeWorkspaceCredential {
    pub token: String,
    pub generation: u64,
}

/// Bearer authorization for project controls only. Refresh handles a definitive
/// authentication rejection; transport failures are returned to the caller.
#[async_trait(?Send)]
pub trait NativeWorkspaceAuth: Send + Sync {
    fn credential(&self) -> io::Result<NativeWorkspaceCredential>;
    async fn refresh(&self, rejected_generation: u64) -> io::Result<Option<String>>;
}

#[async_trait(?Send)]
impl RemoteWorkspaceTransport for RemoteFsProvider {
    fn project_url(&self) -> &Url {
        &self.inner.base
    }

    fn preferred_upload_chunk(&self) -> usize {
        self.inner.chunk_bytes
    }

    async fn control<I: Serialize, O: DeserializeOwned>(
        &self,
        route: &'static str,
        request: &I,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<O> {
        let builder = self
            .inner
            .workspace_client
            .post(self.inner.endpoint(route))
            .header(header::CONTENT_TYPE, CONTENT_TYPE)
            .header(header::ACCEPT, CONTENT_TYPE)
            .body(wire::encode(request)?);
        let response = self.send_project_request(builder, checkpoint).await?;
        let bytes = project_control_body(response, CONTENT_TYPE).await?;
        wire::decode(&bytes)
    }

    async fn download(&self, url: &Url, sink: &mut DownloadSink<'_>) -> io::Result<()> {
        sink.checkpoint()?;
        let mut response = successful(send(self.inner.workspace_client.get(url.clone())).await?)?;
        if response.status() != StatusCode::OK {
            return Err(invalid_response(
                "workspace download did not return the full object",
            ));
        }
        let mut buffer = vec![0; DOWNLOAD_BUFFER];
        loop {
            sink.checkpoint()?;
            let (next, chunk, n) = workspace_blocking(move || {
                let n = response.read(&mut buffer).map_err(|error| {
                    io::Error::new(error.kind(), "workspace object body could not be read")
                })?;
                Ok((response, buffer, n))
            })
            .await?;
            if n == 0 {
                return Ok(());
            }
            sink.write(&chunk[..n]).await?;
            response = next;
            buffer = chunk;
        }
    }

    async fn upload(
        &self,
        url: &Url,
        headers: &[WorkspaceContentUploadHeader],
        bytes: &[u8],
    ) -> io::Result<()> {
        let mut builder = self
            .inner
            .workspace_client
            .put(url.clone())
            .body(bytes.to_vec());
        for header in headers {
            builder = builder.header(&header.name, &header.value);
        }
        successful(send(builder).await?)?;
        Ok(())
    }
}

impl RemoteFsProvider {
    /// Keep the original project connection, request bytes and authority on
    /// controls. Only a definitive 401 can request a refreshed bearer.
    pub(super) async fn send_project_request(
        &self,
        builder: RequestBuilder,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Response> {
        if let Some(auth) = &self.workspace_auth {
            let credential = auth.credential()?;
            let retry = builder.try_clone();
            checkpoint()?;
            let response = send(builder.bearer_auth(credential.token)).await?;
            if response.status() == StatusCode::UNAUTHORIZED {
                checkpoint()?;
                if let Some(retry) = retry {
                    if let Some(refreshed) = auth.refresh(credential.generation).await? {
                        checkpoint()?;
                        return send(retry.bearer_auth(refreshed)).await;
                    }
                }
            }
            Ok(response)
        } else {
            let builder = match &self.inner.auth_header {
                Some(auth) => builder.header(header::AUTHORIZATION, auth),
                None => builder,
            };
            checkpoint()?;
            send(builder).await
        }
    }
}

pub(super) async fn project_control_body(
    response: Response,
    content_type: &'static str,
) -> io::Result<Vec<u8>> {
    workspace_blocking(move || control_bytes(successful(response)?, content_type)).await
}

/// Blocking HTTP also serves hosts whose evaluation thread is inside Tokio.
/// Move only the bounded network operation, never its staging handle or check.
pub(super) async fn workspace_blocking<T: Send + 'static>(
    operation: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    match tokio::runtime::Handle::try_current() {
        Ok(runtime) => runtime
            .spawn_blocking(operation)
            .await
            .map_err(io::Error::other)?,
        Err(_) => operation(),
    }
}

async fn send(request: RequestBuilder) -> io::Result<Response> {
    workspace_blocking(move || request.send().map_err(transport_error)).await
}

fn control_bytes(response: Response, content_type: &str) -> io::Result<Vec<u8>> {
    if response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|header| header.to_str().ok())
        .and_then(|value| value.split(';').next())
        .map(str::trim)
        != Some(content_type)
    {
        return Err(invalid_response(
            "workspace control response has an unexpected content type",
        ));
    }
    if response
        .content_length()
        .is_some_and(|len| len > MAX_WORKSPACE_CONTROL_BYTES as u64)
    {
        return Err(invalid_response(
            "workspace control response exceeds its transport budget",
        ));
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_WORKSPACE_CONTROL_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_WORKSPACE_CONTROL_BYTES {
        return Err(invalid_response(
            "workspace control response exceeds its transport budget",
        ));
    }
    Ok(bytes)
}

fn successful(response: Response) -> io::Result<Response> {
    if response.status().is_success() {
        Ok(response)
    } else {
        Err(status_error(response.status().as_u16()))
    }
}

fn transport_error(error: reqwest::Error) -> io::Error {
    let kind = if error.is_timeout() {
        ErrorKind::TimedOut
    } else {
        ErrorKind::Other
    };
    // Signed URLs hold credentials; preserve the cause without its URL.
    io::Error::new(kind, error.without_url())
}

#[cfg(test)]
#[path = "workspace_streaming_tests.rs"]
mod tests;
