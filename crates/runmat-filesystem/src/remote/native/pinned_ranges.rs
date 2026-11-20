//! Small binary reads on the exact authenticated project connection. This
//! route never follows a download grant or reads a live path.
use super::{pinned_inputs, workspace_streaming::workspace_blocking, RemoteFsProvider};
use crate::{
    remote::workspace_streaming::{invalid_response, status_error},
    workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES,
    FsProvider,
};
use reqwest::{
    blocking::{RequestBuilder, Response},
    header, StatusCode,
};
use std::{
    io::{self, ErrorKind, Read},
    path::Path,
};

const BINARY: &str = "application/octet-stream";

impl RemoteFsProvider {
    fn pinned_range_request(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Option<RequestBuilder>> {
        if !self.owns_pinned_input_inventory() {
            return Err(crate::version_range_unavailable());
        }
        if !self.path_namespace().is_absolute(path) {
            return Err(invalid_range());
        }
        let path = path.to_str().ok_or_else(invalid_range)?;
        // A virtual path can have Windows separators in its PathBuf.
        #[cfg(windows)]
        let wire_path = path.replace('\\', "/");
        #[cfg(windows)]
        let path = wire_path.as_str();
        if !pinned_inputs::canonical_path(path)
            || path == "/"
            || !pinned_inputs::canonical_id(snapshot, "snap_")
            || !pinned_inputs::canonical_id(version, "fsv_")
            || i64::try_from(size).is_err()
            || length > MAX_WORKSPACE_HOST_PART_BYTES
            || offset > size
            || length as u64 > size - offset
        {
            return Err(invalid_range());
        }
        if length == 0 {
            return Ok(None);
        }
        let mut url = self.inner.endpoint("/fs/read");
        url.query_pairs_mut()
            .append_pair("path", path)
            .append_pair("versionId", version)
            .append_pair("snapshotId", snapshot)
            .append_pair("offset", &offset.to_string())
            .append_pair("length", &length.to_string())
            .append_pair("expectedSize", &size.to_string())
            .append_pair("inline", "true");
        Ok(Some(
            self.inner
                .workspace_client
                .get(url)
                .header(header::ACCEPT, BINARY),
        ))
    }

    pub(super) fn fetch_pinned_range_sync(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        let Some(builder) =
            self.pinned_range_request(path, version, size, snapshot, offset, length)?
        else {
            return Ok(Vec::new());
        };
        let builder = if let Some(auth) = &self.workspace_auth {
            builder.bearer_auth(auth.credential()?.token)
        } else if let Some(auth) = &self.inner.auth_header {
            builder.header(header::AUTHORIZATION, auth)
        } else {
            return Err(crate::version_range_unavailable());
        };
        let fetch = move || {
            let response = builder.send().map_err(|error| {
                let kind = if error.is_timeout() {
                    ErrorKind::TimedOut
                } else {
                    ErrorKind::Other
                };
                io::Error::new(kind, "immutable range request failed")
            })?;
            read_range(response, length)
        };
        if tokio::runtime::Handle::try_current().is_ok() {
            // Synchronous consumers also run inside Tokio. In that case run
            // reqwest's blocking client outside the caller's runtime.
            std::thread::scope(|scope| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, fetch)?
                    .join()
                    .map_err(|_| io::Error::other("immutable range reader panicked"))?
            })
        } else {
            fetch()
        }
    }

    pub(super) async fn fetch_pinned_range(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        let Some(builder) =
            self.pinned_range_request(path, version, size, snapshot, offset, length)?
        else {
            return Ok(Vec::new());
        };
        let response = self.send_project_request(builder, &mut || Ok(())).await?;
        workspace_blocking(move || read_range(response, length)).await
    }
}

fn invalid_range() -> io::Error {
    io::Error::new(
        ErrorKind::InvalidInput,
        "invalid pinned input version range",
    )
}

fn read_range(mut response: Response, length: usize) -> io::Result<Vec<u8>> {
    if matches!(
        response.status(),
        StatusCode::CONFLICT | StatusCode::RANGE_NOT_SATISFIABLE
    ) {
        return Err(invalid_response(
            "immutable range did not match its selected file extent",
        ));
    }
    if !response.status().is_success() {
        return Err(status_error(response.status().as_u16()));
    }
    if response.status() != StatusCode::OK
        || response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|content| content.to_str().ok())
            != Some(BINARY)
        || response
            .content_length()
            .is_some_and(|actual| actual != length as u64)
    {
        return Err(invalid_response(
            "immutable range did not return the exact binary response",
        ));
    }
    let mut bytes = vec![0; length];
    if let Err(error) = response.read_exact(&mut bytes) {
        return if error.kind() == ErrorKind::UnexpectedEof {
            Err(invalid_response("immutable range response ended early"))
        } else {
            Err(error)
        };
    }
    if response.read(&mut [0])? != 0 {
        return Err(invalid_response(
            "immutable range response exceeded its requested length",
        ));
    }
    Ok(bytes)
}
