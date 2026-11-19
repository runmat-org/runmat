use super::RemoteFsProvider;
use crate::{
    remote::workspace_streaming::{
        invalid_response, status_error, DownloadSink, RemoteWorkspaceTransport, CONTENT_TYPE,
        DOWNLOAD_BUFFER,
    },
    workspace::streaming::{wire, WorkspaceContentUploadHeader, MAX_WORKSPACE_CONTROL_BYTES},
};
use async_trait::async_trait;
use reqwest::{blocking::Response, header};
use serde::{de::DeserializeOwned, Serialize};
use std::io::{self, ErrorKind, Read};
use url::Url;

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
    ) -> io::Result<O> {
        let mut builder = self
            .inner
            .workspace_client
            .post(self.inner.endpoint(route))
            .header(header::CONTENT_TYPE, CONTENT_TYPE)
            .header(header::ACCEPT, CONTENT_TYPE)
            .body(wire::encode(request)?);
        if let Some(auth) = &self.inner.auth_header {
            builder = builder.header(header::AUTHORIZATION, auth);
        }
        let response = successful(builder.send().map_err(transport_error)?)?;
        if response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|header| header.to_str().ok())
            .and_then(|value| value.split(';').next())
            .map(str::trim)
            != Some(CONTENT_TYPE)
        {
            return Err(invalid_response(
                "workspace control response must be application/cbor",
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
        wire::decode(&bytes)
    }

    async fn download(&self, url: &Url, sink: &mut DownloadSink<'_>) -> io::Result<()> {
        let mut response = successful(
            self.inner
                .workspace_client
                .get(url.clone())
                .send()
                .map_err(transport_error)?,
        )?;
        if response.status() != reqwest::StatusCode::OK {
            return Err(invalid_response(
                "workspace download did not return the full object",
            ));
        }
        let mut buffer = vec![0; DOWNLOAD_BUFFER];
        loop {
            sink.checkpoint()?;
            let n = response.read(&mut buffer).map_err(|error| {
                io::Error::new(error.kind(), "workspace object body could not be read")
            })?;
            if n == 0 {
                return Ok(());
            }
            sink.write(&buffer[..n]).await?;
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
        successful(builder.send().map_err(transport_error)?)?;
        Ok(())
    }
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
