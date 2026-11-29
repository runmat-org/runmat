use crate::data_contract::{
    DataChunkUploadRequest, DataChunkUploadTarget, DataManifestDescriptor, DataManifestRequest,
};
use crate::{
    AtomicCreateResult, DirEntry, FileHandle, FsFileType, FsMetadata, FsProvider, OpenFlags,
    PublicationDurability,
};
use async_trait::async_trait;
use js_sys::Uint8Array;
use log::{info, warn};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};
use url::Url;
use uuid::Uuid;
use wasm_bindgen::JsCast;
use wasm_bindgen::JsValue;

#[path = "wasm/workspace_streaming.rs"]
mod workspace_streaming;

const MANIFEST_HASH: &str = "manifest:v1";
const SHARD_PREFIX: &str = "/.runmat/shards";
use web_sys::{XmlHttpRequest, XmlHttpRequestResponseType};

#[derive(Clone, Debug)]
pub struct RemoteFsConfig {
    pub base_url: String,
    pub auth_token: Option<String>,
    pub chunk_bytes: usize,
    pub direct_read_threshold_bytes: u64,
    pub direct_write_threshold_bytes: u64,
    pub shard_threshold_bytes: u64,
    pub shard_size_bytes: u64,
    pub timeout_ms: u32,
    pub retry_max_attempts: usize,
    pub retry_base_delay_ms: u32,
    pub retry_max_delay_ms: u32,
}

impl Default for RemoteFsConfig {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            auth_token: None,
            chunk_bytes: 16 * 1024 * 1024,
            direct_read_threshold_bytes: 64 * 1024 * 1024,
            direct_write_threshold_bytes: 64 * 1024 * 1024,
            shard_threshold_bytes: 4 * 1024 * 1024 * 1024,
            shard_size_bytes: 512 * 1024 * 1024,
            timeout_ms: 120_000,
            retry_max_attempts: 5,
            retry_base_delay_ms: 100,
            retry_max_delay_ms: 2_000,
        }
    }
}

pub struct RemoteFsProvider {
    base: Url,
    auth_header: Option<String>,
    chunk_bytes: usize,
    direct_read_threshold_bytes: u64,
    shard_threshold_bytes: u64,
    shard_size_bytes: u64,
    timeout_ms: u32,
}

struct FsWriteChunkRequest<'a> {
    path: &'a str,
    offset: u64,
    truncate: bool,
    final_chunk: bool,
    create_new: bool,
    data: &'a [u8],
    hash: Option<&'a str>,
}

struct UploadSessionCompleteParams<'a> {
    path: &'a str,
    session_id: &'a str,
    blob_key: &'a str,
    size_bytes: u64,
    content_sha256: &'a str,
    chunk_count: usize,
    create_new: bool,
    hash: Option<&'a str>,
    expected_version_id: Option<&'a str>,
}

impl RemoteFsProvider {
    pub fn new(config: RemoteFsConfig) -> io::Result<Self> {
        if config.base_url.is_empty() {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "RemoteFsConfig.base_url must be provided",
            ));
        }
        let mut base = Url::parse(&config.base_url).map_err(map_url_err)?;
        if !base.path().ends_with('/') {
            base.set_path(&format!("{}/", base.path()));
        }
        Ok(Self {
            base,
            auth_header: config.auth_token.map(|token| format!("Bearer {token}")),
            chunk_bytes: config.chunk_bytes.max(64 * 1024),
            direct_read_threshold_bytes: config.direct_read_threshold_bytes,
            shard_threshold_bytes: config.shard_threshold_bytes,
            shard_size_bytes: config.shard_size_bytes.max(8 * 1024 * 1024),
            timeout_ms: config.timeout_ms.max(1),
        })
    }

    fn endpoint(&self, route: &str, query: &[(&str, String)]) -> io::Result<String> {
        let mut url = self
            .base
            .join(route.trim_start_matches('/'))
            .map_err(map_url_err)?;
        {
            let mut pairs = url.query_pairs_mut();
            for (k, v) in query {
                pairs.append_pair(k, v);
            }
        }
        Ok(url.into())
    }

    fn send_text(
        &self,
        method: &str,
        route: &str,
        query: &[(&str, String)],
        body: Option<&[u8]>,
        content_type: Option<&str>,
    ) -> io::Result<String> {
        let url = self.endpoint(route, query)?;
        let xhr = self.prepare_xhr(method, &url, XmlHttpRequestResponseType::Text)?;
        self.apply_headers(&xhr, content_type)?;
        self.dispatch(&xhr, body)?;
        self.read_text(&xhr, method, &url)
    }

    fn send_bytes(
        &self,
        method: &str,
        route: &str,
        query: &[(&str, String)],
        body: Option<&[u8]>,
        content_type: Option<&str>,
    ) -> io::Result<Vec<u8>> {
        let url = self.endpoint(route, query)?;
        let xhr = self.prepare_xhr(method, &url, XmlHttpRequestResponseType::Arraybuffer)?;
        self.apply_headers(&xhr, content_type)?;
        self.dispatch(&xhr, body)?;
        self.read_bytes(&xhr, method, &url)
    }

    fn fetch_download_url(&self, path: &str) -> io::Result<DownloadUrlResponse> {
        info!(
            "remote.fs.download_url.request path={} direct_read_threshold_bytes={}",
            path, self.direct_read_threshold_bytes
        );
        let text = self.send_text(
            "GET",
            "/fs/download-url",
            &[("path", path.to_string())],
            None,
            None,
        )?;
        let response: DownloadUrlResponse = serde_json::from_str(&text).map_err(map_serde_err)?;
        info!(
            "remote.fs.download_url.ok path={} signed_url={}",
            path,
            sanitize_url_for_log(&response.download_url)
        );
        Ok(response)
    }

    fn read_range_from_url(
        &self,
        source_path: &str,
        url: &str,
        offset: u64,
        length: u64,
    ) -> io::Result<Vec<u8>> {
        if length == 0 {
            return Ok(Vec::new());
        }
        let end = offset + length - 1;
        info!(
            "remote.fs.signed_url.read_range_start path={} url={} offset={} length={}",
            source_path,
            sanitize_url_for_log(url),
            offset,
            length
        );
        let xhr = self.prepare_xhr("GET", url, XmlHttpRequestResponseType::Arraybuffer)?;
        let range = format!("bytes={offset}-{end}");
        xhr.set_request_header("Range", &range)
            .map_err(|err| map_js_error("set_request_header", err))?;
        self.dispatch(&xhr, None)?;
        let bytes = self.read_bytes(&xhr, "GET", &sanitize_url_for_log(url));
        match &bytes {
            Ok(payload) => info!(
                "remote.fs.signed_url.read_range_ok path={} url={} bytes={}",
                source_path,
                sanitize_url_for_log(url),
                payload.len()
            ),
            Err(error) => warn!(
                "remote.fs.signed_url.read_range_failed path={} url={} error={}",
                source_path,
                sanitize_url_for_log(url),
                error
            ),
        }
        bytes
    }

    fn send_empty(&self, method: &str, route: &str, query: &[(&str, String)]) -> io::Result<()> {
        let url = self.endpoint(route, query)?;
        let xhr = self.prepare_xhr(method, &url, XmlHttpRequestResponseType::Text)?;
        self.apply_headers(&xhr, None)?;
        self.dispatch(&xhr, None)?;
        Ok(())
    }

    fn prepare_xhr(
        &self,
        method: &str,
        url: &str,
        response_type: XmlHttpRequestResponseType,
    ) -> io::Result<XmlHttpRequest> {
        let xhr = XmlHttpRequest::new().map_err(|err| map_js_error("XmlHttpRequest::new", err))?;
        xhr.open_with_async(method, url, false)
            .map_err(|err| map_js_error("XmlHttpRequest::open", err))?;
        xhr.set_response_type(response_type);
        xhr.set_timeout(self.timeout_ms);
        Ok(xhr)
    }

    fn apply_headers(&self, xhr: &XmlHttpRequest, content_type: Option<&str>) -> io::Result<()> {
        if let Some(auth) = &self.auth_header {
            xhr.set_request_header("Authorization", auth)
                .map_err(|err| map_js_error("XmlHttpRequest::set_request_header", err))?;
        }
        xhr.set_request_header("X-RunMat-Client", "remote-fs-wasm")
            .map_err(|err| map_js_error("XmlHttpRequest::set_request_header", err))?;
        if let Some(ct) = content_type {
            xhr.set_request_header("Content-Type", ct)
                .map_err(|err| map_js_error("XmlHttpRequest::set_request_header", err))?;
        }
        Ok(())
    }

    fn dispatch(&self, xhr: &XmlHttpRequest, body: Option<&[u8]>) -> io::Result<()> {
        match body {
            Some(bytes) => {
                let array = Uint8Array::new_with_length(bytes.len() as u32);
                array.copy_from(bytes);
                xhr.send_with_opt_js_u8_array(Some(&array))
                    .map_err(|err| map_js_error("XmlHttpRequest::send", err))?;
            }
            None => {
                xhr.send()
                    .map_err(|err| map_js_error("XmlHttpRequest::send", err))?;
            }
        }
        Ok(())
    }

    fn read_text(&self, xhr: &XmlHttpRequest, method: &str, url: &str) -> io::Result<String> {
        let status = xhr
            .status()
            .map_err(|err| map_js_error("XmlHttpRequest::status", err))?;
        if status < 200 || status >= 300 {
            return Err(self.status_error(xhr, status, method, url));
        }
        xhr.response_text()
            .map_err(|err| map_js_error("XmlHttpRequest::response_text", err))?
            .ok_or_else(|| {
                io::Error::new(
                    ErrorKind::Other,
                    "remote fs: empty text response from server",
                )
            })
    }

    fn read_bytes(&self, xhr: &XmlHttpRequest, method: &str, url: &str) -> io::Result<Vec<u8>> {
        let status = xhr
            .status()
            .map_err(|err| map_js_error("XmlHttpRequest::status", err))?;
        if status < 200 || status >= 300 {
            warn!(
                "remote.fs.http_non_success status={} method={} url={}",
                status,
                method,
                sanitize_url_for_log(url)
            );
            return Err(self.status_error(xhr, status, method, url));
        }
        let value = xhr
            .response()
            .map_err(|err| map_js_error("XmlHttpRequest::response", err))?;
        if value.is_null() || value.is_undefined() {
            return Ok(Vec::new());
        }
        let buffer = value.dyn_into::<js_sys::ArrayBuffer>().map_err(|_| {
            io::Error::new(ErrorKind::InvalidData, "remote fs: expected ArrayBuffer")
        })?;
        let view = Uint8Array::new(&buffer);
        let mut out = vec![0u8; view.length() as usize];
        view.copy_to(&mut out);
        Ok(out)
    }

    fn status_error(
        &self,
        xhr: &XmlHttpRequest,
        status: u16,
        method: &str,
        url: &str,
    ) -> io::Error {
        let message = xhr
            .response_text()
            .ok()
            .flatten()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| xhr.status_text().unwrap_or_default());
        let kind = match status {
            404 => ErrorKind::NotFound,
            401 | 403 => ErrorKind::PermissionDenied,
            409 => ErrorKind::AlreadyExists,
            400 => ErrorKind::InvalidInput,
            _ => ErrorKind::Other,
        };
        io::Error::new(
            kind,
            format!("remote fs http error ({status}) method={method} url={url}: {message}"),
        )
    }

    fn fetch_metadata(&self, path: &str) -> io::Result<MetadataResponse> {
        info!("remote.fs.metadata.request path={}", path);
        let text = self.send_text(
            "GET",
            "/fs/metadata",
            &[("path", path.to_string())],
            None,
            None,
        )?;
        let metadata: MetadataResponse = serde_json::from_str(&text).map_err(map_serde_err)?;
        info!(
            "remote.fs.metadata.ok path={} len={} file_type={}",
            path, metadata.len, metadata.file_type
        );
        Ok(metadata)
    }

    /// Reads every page of a directory listing. The Server returns at most one
    /// page per request and names the next one in `x-next-cursor`.
    fn fetch_dir(&self, path: &str) -> io::Result<Vec<DirEntryResponse>> {
        let mut entries = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let mut query = vec![("path", path.to_string())];
            if let Some(cursor) = &cursor {
                query.push(("cursor", cursor.clone()));
            }
            let url = self.endpoint("/fs/dir", &query)?;
            let xhr = self.prepare_xhr("GET", &url, XmlHttpRequestResponseType::Text)?;
            self.apply_headers(&xhr, None)?;
            self.dispatch(&xhr, None)?;
            let text = self.read_text(&xhr, "GET", &url)?;
            let next = xhr
                .get_response_header("x-next-cursor")
                .map_err(|err| map_js_error("XmlHttpRequest::get_response_header", err))?
                .filter(|value| !value.is_empty());
            let page: Vec<DirEntryResponse> = serde_json::from_str(&text).map_err(map_serde_err)?;
            if next.is_some() && (page.is_empty() || next == cursor) {
                return Err(io::Error::other("directory listing did not advance"));
            }
            entries.extend(page);
            match next {
                Some(next) => cursor = Some(next),
                None => return Ok(entries),
            }
        }
    }

    fn fetch_canonical_path(&self, path: &str) -> io::Result<String> {
        let text = self.send_text(
            "GET",
            "/fs/canonicalize",
            &[("path", path.to_string())],
            None,
            None,
        )?;
        let payload: CanonicalizeResponse = serde_json::from_str(&text).map_err(map_serde_err)?;
        Ok(payload.path)
    }

    fn download_chunk(&self, path: &str, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let response = self.send_bytes(
            "GET",
            "/fs/read",
            &[
                ("path", path.to_string()),
                ("offset", offset.to_string()),
                ("length", length.to_string()),
            ],
            None,
            None,
        );
        match &response {
            Ok(bytes) => info!(
                "remote.fs.read_chunk.ok path={} offset={} length={} received={}",
                path,
                offset,
                length,
                bytes.len()
            ),
            Err(error) => warn!(
                "remote.fs.read_chunk.failed path={} offset={} length={} error={}",
                path, offset, length, error
            ),
        }
        response
    }

    fn upload_chunk(
        &self,
        request: FsWriteChunkRequest<'_>,
    ) -> io::Result<Option<FsWriteSessionResponse>> {
        let mut query = vec![
            ("path", request.path.to_string()),
            ("offset", request.offset.to_string()),
        ];
        if request.truncate {
            query.push(("truncate", "true".into()));
        }
        if request.final_chunk {
            query.push(("final", "true".into()));
        }
        if request.create_new {
            query.push(("createNew", "true".into()));
        }
        if let Some(hash) = request.hash {
            query.push(("hash", hash.to_string()));
        }
        let text = self.send_text("PUT", "/fs/write", &query, Some(request.data), None)?;
        if text.is_empty() {
            return Ok(None);
        }
        let session: FsWriteSessionResponse = serde_json::from_str(&text).map_err(map_serde_err)?;
        Ok(Some(session))
    }

    fn upload_session_start(
        &self,
        path: &str,
        size_bytes: u64,
        content_sha256: &str,
        create_new: bool,
    ) -> io::Result<UploadSessionStartResponse> {
        let body = UploadSessionStartRequest {
            path: path.to_string(),
            size_bytes: size_bytes as i64,
            content_type: None,
            content_sha256: content_sha256.to_string(),
            create_new,
        };
        let payload = serde_json::to_vec(&body).map_err(map_serde_err)?;
        let text = self.send_text(
            "POST",
            "/fs/upload-session/start",
            &[],
            Some(&payload),
            Some("application/json"),
        )?;
        serde_json::from_str(&text).map_err(map_serde_err)
    }

    fn upload_session_chunks(
        &self,
        session_id: &str,
        blob_key: &str,
        chunks: Vec<UploadSessionChunkDescriptor>,
    ) -> io::Result<UploadSessionChunksResponse> {
        let body = UploadSessionChunksRequest {
            session_id: session_id.to_string(),
            blob_key: blob_key.to_string(),
            chunks,
        };
        let payload = serde_json::to_vec(&body).map_err(map_serde_err)?;
        let text = self.send_text(
            "POST",
            "/fs/upload-session/chunks",
            &[],
            Some(&payload),
            Some("application/json"),
        )?;
        serde_json::from_str(&text).map_err(map_serde_err)
    }

    fn upload_session_complete(
        &self,
        params: UploadSessionCompleteParams<'_>,
    ) -> io::Result<Option<String>> {
        let body = UploadSessionCompleteRequest {
            path: params.path.to_string(),
            session_id: params.session_id.to_string(),
            blob_key: params.blob_key.to_string(),
            size_bytes: params.size_bytes as i64,
            content_sha256: params.content_sha256.to_string(),
            chunk_count: params.chunk_count,
            create_new: params.create_new,
            hash: params.hash.map(ToString::to_string),
            expected_version_id: params.expected_version_id.map(ToString::to_string),
        };
        let payload = serde_json::to_vec(&body).map_err(map_serde_err)?;
        let response = self.send_text(
            "POST",
            "/fs/upload-session/complete",
            &[],
            Some(&payload),
            Some("application/json"),
        )?;
        #[derive(Deserialize)]
        struct Commit {
            version_id: Option<String>,
        }
        let commit: Commit = serde_json::from_str(&response).map_err(map_serde_err)?;
        Ok(commit.version_id)
    }

    fn upload_chunk_target(
        &self,
        method: &str,
        url: &str,
        headers: &HashMap<String, String>,
        data: &[u8],
    ) -> io::Result<()> {
        let xhr = self.prepare_xhr(method, url, XmlHttpRequestResponseType::Text)?;
        for (name, value) in headers {
            xhr.set_request_header(name, value)
                .map_err(|err| map_js_error("XmlHttpRequest::set_request_header", err))?;
        }
        self.dispatch(&xhr, Some(data))?;
        let status = xhr
            .status()
            .map_err(|err| map_js_error("XmlHttpRequest::status", err))?;
        if status < 200 || status >= 300 {
            return Err(self.status_error(&xhr, status, "PUT", &url));
        }
        Ok(())
    }

    /// Read one range of a project file's current content.
    pub(crate) fn read_live_range(
        &self,
        path: &Path,
        offset: u64,
        length: usize,
    ) -> io::Result<Vec<u8>> {
        if length == 0 {
            return Ok(Vec::new());
        }
        let normalized = self.normalize(path);
        self.download_chunk(&normalized, offset, length)
    }

    /// The metadata of a project file, synchronously.
    pub(crate) fn live_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let normalized = self.normalize(path);
        Ok(self.fetch_metadata(&normalized)?.into())
    }

    /// The content-hash sentinel of a sharded file: not a content version.
    pub(crate) fn is_manifest_hash(hash: &str) -> bool {
        hash == MANIFEST_HASH
    }

    fn normalize(&self, path: &Path) -> String {
        let mut normalized = PathBuf::new();
        normalized.push("/");
        normalized.push(path);
        normalized.to_string_lossy().replace('\\', "/").to_string()
    }

    fn ensure_parent_exists(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            self.send_json(
                "POST",
                "/fs/mkdir",
                &CreateDirRequest {
                    path: self.normalize(parent),
                    recursive: true,
                },
            )?;
        }
        Ok(())
    }

    fn download_raw_file(&self, path: &str, len: u64) -> io::Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        if should_use_direct_read(len, self.direct_read_threshold_bytes) {
            info!(
                "remote.fs.read_strategy path={} strategy=signed-url len={}",
                path, len
            );
            let url = self.fetch_download_url(path)?.download_url;
            return self.read_range_from_url(path, &url, 0, len);
        }
        info!(
            "remote.fs.read_strategy path={} strategy=fs-read len={} chunk_bytes={}",
            path, len, self.chunk_bytes
        );
        let mut buffer = Vec::with_capacity(len as usize);
        let mut offset = 0;
        while offset < len {
            let remaining = len - offset;
            let length = self.chunk_bytes.min(remaining as usize);
            let chunk = self.download_chunk(path, offset, length)?;
            buffer.extend_from_slice(&chunk);
            offset += chunk.len() as u64;
            if chunk.is_empty() {
                break;
            }
        }
        Ok(buffer)
    }

    fn download_sharded_file(&self, path: &str, len: u64) -> io::Result<Vec<u8>> {
        let manifest_bytes = self.download_raw_file(path, len)?;
        let manifest: ShardManifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|_| io::Error::new(ErrorKind::InvalidData, "invalid shard manifest"))?;
        if manifest.version != 1 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "unsupported manifest",
            ));
        }
        let mut buffer = Vec::with_capacity(manifest.total_size as usize);
        for shard in manifest.shards {
            let meta = self.fetch_metadata(&shard.path)?;
            let bytes = self.download_raw_file(&shard.path, meta.len)?;
            buffer.extend_from_slice(&bytes);
        }
        Ok(buffer)
    }

    fn download_file(&self, path: &str, metadata: &MetadataResponse) -> io::Result<Vec<u8>> {
        if metadata.hash.as_deref() == Some(MANIFEST_HASH) {
            self.download_sharded_file(path, metadata.len)
        } else {
            self.download_raw_file(path, metadata.len)
        }
    }

    fn upload_entire_file(&self, path: &str, data: &[u8], create_new: bool) -> io::Result<()> {
        if data.len() as u64 >= self.shard_threshold_bytes {
            return self.upload_sharded_file(path, data, create_new);
        }
        self.upload_unsharded_file(path, data, create_new, None)
    }

    fn upload_unsharded_file_legacy(
        &self,
        path: &str,
        data: &[u8],
        create_new: bool,
        hash: Option<&str>,
    ) -> io::Result<()> {
        if data.is_empty() {
            self.upload_chunk(FsWriteChunkRequest {
                path,
                offset: 0,
                truncate: true,
                final_chunk: true,
                create_new,
                data,
                hash,
            })?;
            return Ok(());
        }
        let mut offset = 0;
        let mut index = 0;
        while offset < data.len() {
            let end = std::cmp::min(offset + self.chunk_bytes, data.len());
            let chunk = &data[offset..end];
            let truncate = index == 0;
            let final_chunk = end == data.len();
            let session = self.upload_chunk(FsWriteChunkRequest {
                path,
                offset: offset as u64,
                truncate,
                final_chunk,
                create_new: create_new && truncate,
                data: chunk,
                hash,
            })?;
            if let Some(session) = session {
                let expected = offset as u64 + chunk.len() as u64;
                if session.next_offset as u64 != expected {
                    return Err(io::Error::new(ErrorKind::Other, "unexpected next offset"));
                }
            }
            offset = end;
            index += 1;
        }
        Ok(())
    }

    fn upload_unsharded_file(
        &self,
        path: &str,
        data: &[u8],
        create_new: bool,
        hash: Option<&str>,
    ) -> io::Result<()> {
        self.upload_unsharded_file_with_fallback(path, data, create_new, hash, true)
    }

    fn upload_unsharded_file_with_fallback(
        &self,
        path: &str,
        data: &[u8],
        create_new: bool,
        hash: Option<&str>,
        allow_legacy_fallback: bool,
    ) -> io::Result<()> {
        self.upload_versioned_file(path, data, create_new, hash, allow_legacy_fallback, None)
            .map(|_| ())
    }

    fn upload_versioned_file(
        &self,
        path: &str,
        data: &[u8],
        create_new: bool,
        hash: Option<&str>,
        allow_legacy_fallback: bool,
        expected_version_id: Option<&str>,
    ) -> io::Result<Option<String>> {
        if data.is_empty() && allow_legacy_fallback {
            return self
                .upload_unsharded_file_legacy(path, data, create_new, hash)
                .map(|_| None);
        }
        let content_sha256 = sha256_hex(data);
        let session =
            match self.upload_session_start(path, data.len() as u64, &content_sha256, create_new) {
                Ok(session) => session,
                Err(err) if err.kind() == ErrorKind::NotFound && allow_legacy_fallback => {
                    return self
                        .upload_unsharded_file_legacy(path, data, create_new, hash)
                        .map(|_| None);
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    return Err(io::Error::new(
                        ErrorKind::Unsupported,
                        "remote atomic publication requires upload-session support",
                    ));
                }
                Err(err) => return Err(err),
            };
        let chunk_size = (session.chunk_size_bytes as usize).max(1);
        let mut chunks = Vec::new();
        let mut offset = 0usize;
        let mut index = 0usize;
        while offset < data.len() {
            let end = std::cmp::min(offset + chunk_size, data.len());
            let slice = &data[offset..end];
            chunks.push(UploadSessionChunkDescriptor {
                chunk_index: index,
                offset_bytes: offset as i64,
                size_bytes: (end - offset) as i64,
                chunk_sha256: sha256_hex(slice),
            });
            offset = end;
            index += 1;
        }
        let chunk_targets =
            self.upload_session_chunks(&session.session_id, &session.blob_key, chunks.clone())?;
        let targets_by_index: HashMap<usize, UploadChunkTarget> = chunk_targets
            .targets
            .into_iter()
            .map(|target| (target.chunk_index, target))
            .collect();
        for chunk in &chunks {
            let target = targets_by_index.get(&chunk.chunk_index).ok_or_else(|| {
                io::Error::other(format!("missing target for chunk {}", chunk.chunk_index))
            })?;
            let start = chunk.offset_bytes as usize;
            let end = start + chunk.size_bytes as usize;
            self.upload_chunk_target(
                &target.method,
                &target.upload_url,
                &target.headers,
                &data[start..end],
            )?;
        }
        self.upload_session_complete(UploadSessionCompleteParams {
            path,
            session_id: &session.session_id,
            blob_key: &session.blob_key,
            size_bytes: data.len() as u64,
            content_sha256: &content_sha256,
            chunk_count: chunks.len(),
            create_new,
            hash,
            expected_version_id,
        })
    }

    fn upload_sharded_file(&self, path: &str, data: &[u8], create_new: bool) -> io::Result<()> {
        let shard_size = self.shard_size_bytes as usize;
        let mut shards = Vec::new();
        let mut offset = 0usize;
        while offset < data.len() {
            let end = std::cmp::min(offset + shard_size, data.len());
            let slice = &data[offset..end];
            let shard_path = format!("{}/{}", SHARD_PREFIX, Uuid::new_v4());
            self.upload_unsharded_file(&shard_path, slice, false, None)?;
            shards.push(ShardEntry {
                path: shard_path,
                size: slice.len() as u64,
            });
            offset = end;
        }
        let manifest = ShardManifest {
            version: 1,
            total_size: data.len() as u64,
            shard_size: self.shard_size_bytes,
            shards,
        };
        let bytes = serde_json::to_vec(&manifest)
            .map_err(|_| io::Error::new(ErrorKind::InvalidData, "invalid manifest"))?;
        self.upload_unsharded_file(path, &bytes, create_new, Some(MANIFEST_HASH))
    }
}

fn sanitize_url_for_log(url: &str) -> String {
    match Url::parse(url) {
        Ok(parsed) => {
            let mut sanitized = parsed;
            sanitized.set_query(None);
            sanitized.set_fragment(None);
            sanitized.to_string()
        }
        Err(_) => "<invalid-url>".to_string(),
    }
}

fn should_use_direct_read(length: u64, threshold: u64) -> bool {
    length >= threshold
}

/// A staged replacement: the bytes publish through one upload session,
/// whose completion commits the file in one step (as on native hosts).
struct StagedUpload {
    provider: RemoteFsProvider,
    path: String,
    data: Vec<u8>,
}

#[async_trait(?Send)]
impl crate::FsStagedOutput for StagedUpload {
    async fn write_chunk(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.data.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    async fn flush_and_sync(&mut self) -> io::Result<()> {
        Ok(())
    }

    async fn publish(self: Box<Self>) -> Result<(), crate::FsPublicationFailure> {
        self.provider
            .upload_versioned_file(&self.path, &self.data, false, None, false, None)
            .map(|_| ())
            .map_err(|error| {
                // A server without upload sessions refuses at start, before
                // anything changes; other failures may follow the commit.
                if error.kind() == ErrorKind::Unsupported {
                    crate::FsPublicationFailure::not_published(error)
                } else {
                    crate::FsPublicationFailure::new(
                        crate::FsPublicationDisposition::Indeterminate,
                        error,
                    )
                }
            })
    }
}

#[async_trait(?Send)]
impl FsProvider for RemoteFsProvider {
    fn begin_staged_replace(
        &self,
        resolved_absolute_destination: &Path,
    ) -> io::Result<Option<Box<dyn crate::FsStagedOutput>>> {
        self.ensure_parent_exists(resolved_absolute_destination)?;
        Ok(Some(Box::new(StagedUpload {
            provider: self.clone(),
            path: self.normalize(resolved_absolute_destination),
            data: Vec::new(),
        })))
    }

    fn workspace_transfer(&self) -> Option<&dyn crate::workspace::streaming::WorkspaceTransfer> {
        Some(self)
    }

    fn supports_workspace_transactions(&self) -> bool {
        true
    }
    fn path_namespace(&self) -> crate::FsPathNamespace {
        crate::FsPathNamespace::VirtualRooted
    }

    fn current_dir_override(&self) -> Option<std::path::PathBuf> {
        Some(std::path::PathBuf::from("/"))
    }

    fn open(&self, path: &Path, flags: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
        let mut data = Vec::new();
        let normalized = self.normalize(path);
        let mut exists = false;
        let mut metadata = FsMetadata::new(FsFileType::File, 0, None, false);
        let mut content_loaded = false;
        let mut metadata_hash_valid = true;

        if flags.read || flags.write || flags.append || !flags.create || flags.create_new {
            match self.fetch_metadata(&normalized) {
                Ok(meta) => {
                    if meta.file_type != "file" {
                        return Err(io::Error::new(
                            ErrorKind::Other,
                            "remote path is not a file",
                        ));
                    }
                    if flags.create_new {
                        return Err(io::Error::new(
                            ErrorKind::AlreadyExists,
                            format!("File already exists: {}", path.display()),
                        ));
                    }
                    if flags.read || flags.append {
                        data = self.download_file(&normalized, &meta)?;
                        content_loaded = true;
                    }
                    metadata = meta.into();
                    exists = true;
                }
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    exists = false;
                }
                Err(err) => return Err(err),
            }
        }

        if flags.truncate {
            data.clear();
            content_loaded = true;
            metadata_hash_valid = false;
        }

        if flags.create && !exists {
            exists = true;
        }

        if !exists && !flags.create {
            return Err(io::Error::new(
                ErrorKind::NotFound,
                format!("File not found: {}", path.display()),
            ));
        }

        let cursor = if flags.append { data.len() } else { 0 };

        let handle = RemoteFileHandle {
            provider: self.clone(),
            path: normalized,
            data,
            metadata,
            content_loaded,
            metadata_hash_valid,
            create_new_pending: flags.create_new,
            cursor,
            flags: flags.clone(),
            dirty: false,
        };
        Ok(Box::new(handle))
    }

    async fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let normalized = self.normalize(path);
        let meta = match self.fetch_metadata(&normalized) {
            Ok(meta) => meta,
            Err(error) => {
                warn!(
                    "remote.fs.read.failed path={} stage=metadata kind={:?} error={}",
                    normalized,
                    error.kind(),
                    error
                );
                return Err(error);
            }
        };
        if meta.file_type != "file" {
            return Err(io::Error::new(
                ErrorKind::Other,
                "remote path is not a file",
            ));
        }
        match self.download_file(&normalized, &meta) {
            Ok(bytes) => Ok(bytes),
            Err(error) => {
                warn!(
                    "remote.fs.read.failed path={} stage=download kind={:?} error={}",
                    normalized,
                    error.kind(),
                    error
                );
                Err(error)
            }
        }
    }

    async fn write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let normalized = self.normalize(path);
        self.ensure_parent_exists(path)?;
        self.upload_entire_file(&normalized, data, false)
    }

    async fn remove_file(&self, path: &Path) -> io::Result<()> {
        let normalized = self.normalize(path);
        self.send_empty("DELETE", "/fs/file", &[("path", normalized)])
    }

    async fn metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        let normalized = self.normalize(path);
        let resp = self.fetch_metadata(&normalized)?;
        Ok(resp.into())
    }

    async fn symlink_metadata(&self, path: &Path) -> io::Result<FsMetadata> {
        self.metadata(path).await
    }

    async fn read_dir(&self, path: &Path) -> io::Result<Vec<DirEntry>> {
        let normalized = self.normalize(path);
        let resp = self.fetch_dir(&normalized)?;
        Ok(resp
            .into_iter()
            .map(|entry| DirEntry {
                path: PathBuf::from(entry.path),
                file_name: entry.file_name.into(),
                file_type: entry.file_type.into(),
            })
            .collect())
    }

    async fn canonicalize(&self, path: &Path) -> io::Result<PathBuf> {
        let normalized = self.normalize(path);
        let canonical = self.fetch_canonical_path(&normalized)?;
        Ok(PathBuf::from(canonical))
    }

    async fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.send_json(
            "POST",
            "/fs/mkdir",
            &CreateDirRequest {
                path: self.normalize(path),
                recursive: false,
            },
        )
    }

    async fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.send_json(
            "POST",
            "/fs/mkdir",
            &CreateDirRequest {
                path: self.normalize(path),
                recursive: true,
            },
        )
    }

    async fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.send_empty(
            "DELETE",
            "/fs/dir",
            &[
                ("path", self.normalize(path)),
                ("recursive", "false".into()),
            ],
        )
    }

    async fn remove_dir_all(&self, path: &Path) -> io::Result<()> {
        self.send_empty(
            "DELETE",
            "/fs/dir",
            &[("path", self.normalize(path)), ("recursive", "true".into())],
        )
    }

    async fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.send_json(
            "POST",
            "/fs/rename",
            &RenameRequest {
                from: self.normalize(from),
                to: self.normalize(to),
            },
        )
    }

    async fn set_readonly(&self, path: &Path, readonly: bool) -> io::Result<()> {
        self.send_json(
            "POST",
            "/fs/set-readonly",
            &SetReadonlyRequest {
                path: self.normalize(path),
                readonly,
            },
        )
    }

    async fn publish_output(
        &self,
        path: &Path,
        data: &[u8],
        expected: Option<&str>,
    ) -> io::Result<String> {
        self.upload_versioned_file(
            &self.normalize(path),
            data,
            expected.is_none(),
            None,
            false,
            expected,
        )?
        .filter(|version| !version.is_empty())
        .ok_or_else(|| {
            io::Error::new(
                ErrorKind::InvalidData,
                "conditional publication returned no version",
            )
        })
    }

    async fn remove_output(&self, path: &Path, expected: &str) -> io::Result<()> {
        self.send_text(
            "DELETE",
            "/fs/file",
            &[
                ("path", self.normalize(path)),
                ("expectedVersionId", expected.to_owned()),
            ],
            None,
            None,
        )
        .map(|_| ())
    }

    async fn read_version(
        &self,
        path: &Path,
        version: &str,
        size: u64,
        snapshot: &str,
    ) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        // An empty version has no bytes to fetch; asking for one is out of range.
        if size == 0 {
            return Ok(bytes);
        }
        loop {
            let remaining = size.saturating_sub(bytes.len() as u64);
            let length = remaining.min(self.chunk_bytes as u64) as usize;
            let mut query = vec![
                ("path", self.normalize(path)),
                ("versionId", version.to_owned()),
                ("offset", bytes.len().to_string()),
                ("length", length.to_string()),
            ];
            if !snapshot.is_empty() {
                query.push(("snapshotId", snapshot.to_owned()));
            }
            let chunk = self.send_bytes("GET", "/fs/read", &query, None, None)?;
            if chunk.len() > length || (chunk.is_empty() && remaining > 0) {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "immutable version length mismatch",
                ));
            }
            bytes.extend_from_slice(&chunk);
            if bytes.len() as u64 == size {
                return Ok(bytes);
            }
        }
    }

    async fn atomic_create_new(&self, path: &Path, bytes: &[u8]) -> io::Result<AtomicCreateResult> {
        let normalized = self.normalize(path);
        match self.upload_unsharded_file_with_fallback(&normalized, bytes, true, None, false) {
            Ok(()) => Ok(AtomicCreateResult::Published {
                durability: PublicationDurability::AtomicVisibility,
            }),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                self.read(path).await.map(AtomicCreateResult::Existing)
            }
            Err(error) => Err(error),
        }
    }

    async fn data_manifest_descriptor(
        &self,
        request: &DataManifestRequest,
    ) -> io::Result<DataManifestDescriptor> {
        let mut query = vec![("path", request.path.clone())];
        if let Some(version) = &request.version {
            query.push(("version", version.clone()));
        }
        let text = self.send_text("GET", "/data/manifest", &query, None, None)?;
        serde_json::from_str(&text).map_err(map_serde_err)
    }

    async fn data_chunk_upload_targets(
        &self,
        request: &DataChunkUploadRequest,
    ) -> io::Result<Vec<DataChunkUploadTarget>> {
        #[derive(Deserialize)]
        struct DataChunkUploadTargetsResponse {
            targets: Vec<DataChunkUploadTarget>,
        }

        let payload = serde_json::to_vec(request).map_err(map_serde_err)?;
        let text = self.send_text(
            "POST",
            "/data/chunks/upload-targets",
            &[],
            Some(&payload),
            Some("application/json"),
        )?;
        let response: DataChunkUploadTargetsResponse =
            serde_json::from_str(&text).map_err(map_serde_err)?;
        Ok(response.targets)
    }

    async fn data_upload_chunk(
        &self,
        target: &DataChunkUploadTarget,
        data: &[u8],
    ) -> io::Result<()> {
        self.upload_chunk_target(&target.method, &target.upload_url, &target.headers, data)
    }
}

impl RemoteFsProvider {
    fn send_json<T: Serialize>(&self, method: &str, route: &str, body: &T) -> io::Result<()> {
        let payload =
            serde_json::to_vec(body).map_err(|err| io::Error::new(ErrorKind::Other, err))?;
        let _ = self.send_text(method, route, &[], Some(&payload), Some("application/json"))?;
        Ok(())
    }
}

impl Clone for RemoteFsProvider {
    fn clone(&self) -> Self {
        Self {
            base: self.base.clone(),
            auth_header: self.auth_header.clone(),
            chunk_bytes: self.chunk_bytes,
            direct_read_threshold_bytes: self.direct_read_threshold_bytes,
            shard_threshold_bytes: self.shard_threshold_bytes,
            shard_size_bytes: self.shard_size_bytes,
            timeout_ms: self.timeout_ms,
        }
    }
}

struct RemoteFileHandle {
    provider: RemoteFsProvider,
    path: String,
    data: Vec<u8>,
    metadata: FsMetadata,
    content_loaded: bool,
    metadata_hash_valid: bool,
    create_new_pending: bool,
    cursor: usize,
    flags: OpenFlags,
    dirty: bool,
}

impl RemoteFileHandle {
    fn flush_remote(&mut self) -> io::Result<()> {
        if !self.dirty {
            return Ok(());
        }
        self.provider
            .upload_entire_file(&self.path, &self.data, self.create_new_pending)?;
        self.dirty = false;
        self.content_loaded = true;
        self.create_new_pending = false;
        Ok(())
    }

    fn metadata_len(&self) -> u64 {
        if self.dirty || self.content_loaded {
            self.data.len() as u64
        } else {
            self.metadata.len()
        }
    }

    fn metadata_hash(&self) -> Option<String> {
        if self.metadata_hash_valid {
            self.metadata.hash().map(str::to_owned)
        } else {
            None
        }
    }
}

impl Drop for RemoteFileHandle {
    fn drop(&mut self) {
        if self.dirty {
            let _ = self.flush_remote();
        }
    }
}

impl Read for RemoteFileHandle {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if !self.flags.read {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "remote file not opened for reading",
            ));
        }
        let remaining = self.data.len().saturating_sub(self.cursor);
        let to_read = remaining.min(buf.len());
        buf[..to_read].copy_from_slice(&self.data[self.cursor..self.cursor + to_read]);
        self.cursor += to_read;
        Ok(to_read)
    }
}

impl Write for RemoteFileHandle {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if !self.flags.write && !self.flags.append {
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "remote file not opened for writing",
            ));
        }
        if self.flags.append {
            self.cursor = self.data.len();
        }
        let required = self.cursor + buf.len();
        if required > self.data.len() {
            self.data.resize(required, 0);
        }
        self.data[self.cursor..self.cursor + buf.len()].copy_from_slice(buf);
        self.cursor += buf.len();
        self.dirty = true;
        self.metadata_hash_valid = false;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_remote()
    }
}

impl Seek for RemoteFileHandle {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let new_pos = match pos {
            SeekFrom::Start(offset) => offset as i64,
            SeekFrom::End(offset) => self.data.len() as i64 + offset,
            SeekFrom::Current(offset) => self.cursor as i64 + offset,
        };
        if new_pos < 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "seek before start of file",
            ));
        }
        self.cursor = new_pos as usize;
        Ok(self.cursor as u64)
    }
}

#[async_trait(?Send)]
impl FileHandle for RemoteFileHandle {
    async fn metadata_async(&self) -> io::Result<FsMetadata> {
        Ok(FsMetadata::new_with_hash(
            self.metadata.file_type(),
            self.metadata_len(),
            self.metadata.modified(),
            self.metadata.is_readonly(),
            self.metadata_hash(),
        ))
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MetadataResponse {
    #[serde(rename = "fileType")]
    file_type: String,
    len: u64,
    modified: Option<u64>,
    readonly: bool,
    hash: Option<String>,
}

impl From<MetadataResponse> for FsMetadata {
    fn from(value: MetadataResponse) -> Self {
        FsMetadata::new_with_hash(
            value.file_type.into(),
            value.len,
            value
                .modified
                .map(|secs| UNIX_EPOCH + Duration::from_secs(secs)),
            value.readonly,
            value.hash,
        )
    }
}

#[derive(Debug, Deserialize)]
struct DirEntryResponse {
    path: String,
    #[serde(rename = "fileName")]
    file_name: String,
    #[serde(rename = "fileType")]
    file_type: String,
}

impl From<String> for FsFileType {
    fn from(value: String) -> Self {
        match value.as_str() {
            "dir" => FsFileType::Directory,
            "file" => FsFileType::File,
            "symlink" => FsFileType::Symlink,
            "other" => FsFileType::Other,
            _ => FsFileType::Unknown,
        }
    }
}

#[derive(Debug, Serialize)]
struct CreateDirRequest {
    path: String,
    recursive: bool,
}

#[derive(Debug, Serialize)]
struct RenameRequest {
    from: String,
    to: String,
}

#[derive(Debug, Serialize)]
struct SetReadonlyRequest {
    path: String,
    readonly: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct ShardManifest {
    version: u32,
    total_size: u64,
    shard_size: u64,
    shards: Vec<ShardEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct ShardEntry {
    path: String,
    size: u64,
}

#[derive(Debug, Deserialize)]
struct CanonicalizeResponse {
    path: String,
}

#[derive(Debug, Deserialize)]
struct DownloadUrlResponse {
    #[serde(rename = "downloadUrl")]
    download_url: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionStartRequest {
    path: String,
    size_bytes: i64,
    content_type: Option<String>,
    content_sha256: String,
    #[serde(default, skip_serializing_if = "is_false")]
    create_new: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionStartResponse {
    session_id: String,
    blob_key: String,
    chunk_size_bytes: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionChunkDescriptor {
    chunk_index: usize,
    offset_bytes: i64,
    size_bytes: i64,
    chunk_sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionChunksRequest {
    session_id: String,
    blob_key: String,
    chunks: Vec<UploadSessionChunkDescriptor>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionChunksResponse {
    targets: Vec<UploadChunkTarget>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadChunkTarget {
    chunk_index: usize,
    method: String,
    upload_url: String,
    headers: HashMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UploadSessionCompleteRequest {
    path: String,
    session_id: String,
    blob_key: String,
    size_bytes: i64,
    content_sha256: String,
    chunk_count: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    create_new: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    expected_version_id: Option<String>,
    hash: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FsWriteSessionResponse {
    #[serde(rename = "sessionId")]
    _session_id: String,
    #[serde(rename = "nextOffset")]
    next_offset: i64,
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[cfg(all(test, target_arch = "wasm32"))]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;
    use wasm_bindgen_test::wasm_bindgen_test_configure;

    wasm_bindgen_test_configure!(run_in_browser);

    #[wasm_bindgen_test]
    fn download_url_parses() {
        let json = r#"{"downloadUrl":"https://example.com/obj"}"#;
        let parsed: DownloadUrlResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.download_url, "https://example.com/obj");
    }

    #[wasm_bindgen_test]
    fn direct_read_threshold_checks() {
        let threshold = RemoteFsConfig::default().direct_read_threshold_bytes;
        assert!(should_use_direct_read(threshold, threshold));
        assert!(!should_use_direct_read(threshold - 1, threshold));
    }

    #[wasm_bindgen_test]
    fn sha256_hex_matches_known_value() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[wasm_bindgen_test]
    fn upload_chunk_descriptor_serializes_checksum_fields() {
        let request = UploadSessionChunksRequest {
            session_id: "session-1".to_string(),
            blob_key: "blob-key".to_string(),
            chunks: vec![UploadSessionChunkDescriptor {
                chunk_index: 3,
                offset_bytes: 512,
                size_bytes: 256,
                chunk_sha256: "deadbeef".to_string(),
            }],
        };
        let value = serde_json::to_value(&request).expect("serialize request");
        assert_eq!(value["sessionId"], "session-1");
        assert_eq!(value["blobKey"], "blob-key");
        assert_eq!(value["chunks"][0]["chunkIndex"], 3);
        assert_eq!(value["chunks"][0]["chunkSha256"], "deadbeef");
    }
}

fn map_js_error(op: &str, err: JsValue) -> io::Error {
    let msg = err
        .as_string()
        .or_else(|| err.dyn_ref::<js_sys::Error>().map(|e| e.message().into()))
        .unwrap_or_else(|| format!("{err:?}"));
    io::Error::new(ErrorKind::Other, format!("{op}: {msg}"))
}

fn map_url_err(err: url::ParseError) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, err)
}

fn map_serde_err(err: serde_json::Error) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, err)
}
