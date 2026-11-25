//! `wasbs://` (and `wasb://`) in the browser: Azure Blob Storage REST calls
//! with a shared access signature (SAS) appended to every URL. Settings:
//! `AZURE_STORAGE_SAS_TOKEN` (or `MW_WASB_SAS_TOKEN`) and, for an emulator or
//! a custom domain, `AZURE_STORAGE_BLOB_ENDPOINT` (`http://host:port/account`).
//!
//! A SAS token in the page is a bearer credential: scope it to one container
//! and give it an expiry.

use std::io;
use std::ops::Range;

use super::http::{self, encode, encode_key};
use super::listing::parse_enumeration;
use super::{ListPage, ObjectApi, ObjectHead};
use crate::remote_location::credentials::{first_setting, setting};
use crate::remote_location::{RemoteLocation, RemoteScheme};

/// Blobs above this size upload as blocks (Put Block, then Put Block List).
const BLOCK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SasContainer {
    /// `{endpoint}/{container}`
    base: String,
    /// The token without its leading `?`.
    sas: String,
    display: String,
}

impl SasContainer {
    pub(crate) fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let RemoteScheme::Wasbs { secure } = location.scheme else {
            unreachable!("SAS containers are wasbs://");
        };
        let (container, account_host) = location
            .authority
            .split_once('@')
            .expect("validated container@account");
        let display = format!("{}://{}", location.scheme.as_str(), location.authority);
        let sas = first_setting(&["MW_WASB_SAS_TOKEN", "AZURE_STORAGE_SAS_TOKEN"])
            .map(|token| token.trim_start_matches('?').to_string())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "'{display}': wasbs:// in the browser needs a SAS token; \
set AZURE_STORAGE_SAS_TOKEN (scoped to the container, with an expiry)"
                    ),
                )
            })?;
        let endpoint = setting("AZURE_STORAGE_BLOB_ENDPOINT").unwrap_or_else(|| {
            let host = if account_host.contains('.') {
                account_host.to_string()
            } else {
                format!("{account_host}.blob.core.windows.net")
            };
            format!("{}://{host}", if secure { "https" } else { "http" })
        });
        Ok(Self {
            base: format!("{}/{}", endpoint.trim_end_matches('/'), encode(container)),
            sas,
            display,
        })
    }
}

pub(crate) struct SasObjectApi {
    container: SasContainer,
}

impl SasObjectApi {
    pub(crate) fn new(container: SasContainer) -> Self {
        Self { container }
    }

    fn name(&self, key: &str) -> String {
        format!("{}/{key}", self.container.display)
    }

    fn blob_url(&self, key: &str, query: &str) -> String {
        let mut url = format!(
            "{}/{}?{}",
            self.container.base,
            encode_key(key),
            self.container.sas
        );
        if !query.is_empty() {
            url.push('&');
            url.push_str(query);
        }
        url
    }

    fn put_whole(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        let what = self.name(key);
        let mut headers = vec![("x-ms-blob-type", "BlockBlob")];
        if if_absent {
            headers.push(("If-None-Match", "*"));
        }
        let response = http::send("PUT", &self.blob_url(key, ""), &headers, Some(bytes), &what)?;
        match response.status {
            409 | 412 if if_absent => Ok(false),
            _ if response.ok() => Ok(true),
            _ => Err(response.error(&what)),
        }
    }

    fn put_blocks(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        let what = self.name(key);
        let mut ids = Vec::new();
        for (index, chunk) in bytes.chunks(BLOCK_BYTES).enumerate() {
            // Block ids: base64 of equal-length text.
            let id = base64_encode(format!("block-{index:08}").as_bytes());
            let query = format!("comp=block&blockid={}", encode(&id));
            let response = http::send("PUT", &self.blob_url(key, &query), &[], Some(chunk), &what)?;
            if !response.ok() {
                return Err(response.error(&what));
            }
            ids.push(id);
        }
        let list: String = ids
            .iter()
            .map(|id| format!("<Latest>{id}</Latest>"))
            .collect();
        let body =
            format!("<?xml version=\"1.0\" encoding=\"utf-8\"?><BlockList>{list}</BlockList>");
        let mut headers = vec![("Content-Type", "application/xml")];
        if if_absent {
            headers.push(("If-None-Match", "*"));
        }
        let response = http::send(
            "PUT",
            &self.blob_url(key, "comp=blocklist"),
            &headers,
            Some(body.as_bytes()),
            &what,
        )?;
        match response.status {
            409 | 412 if if_absent => Ok(false),
            _ if response.ok() => Ok(true),
            _ => Err(response.error(&what)),
        }
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(TABLE[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

impl ObjectApi for SasObjectApi {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        let what = self.name(key);
        let response = http::send("HEAD", &self.blob_url(key, ""), &[], None, &what)?;
        match response.status {
            404 => Ok(None),
            _ if response.ok() => Ok(Some(ObjectHead::object(
                response
                    .header("Content-Length")
                    .and_then(|len| len.trim().parse().ok())
                    .unwrap_or(0),
                response.header("ETag"),
            ))),
            _ => Err(response.error(&what)),
        }
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        let what = self.name(key);
        let range_header = range.map(|range| format!("bytes={}-{}", range.start, range.end - 1));
        let mut headers = Vec::new();
        if let Some(value) = &range_header {
            headers.push(("Range", value.as_str()));
        }
        if let Some(tag) = if_match {
            headers.push(("If-Match", tag));
        }
        let response = http::send("GET", &self.blob_url(key, ""), &headers, None, &what)?;
        match response.status {
            412 => Ok(None),
            _ if response.ok() => {
                let etag = response.header("ETag");
                Ok(Some((response.body, etag)))
            }
            _ => Err(response.error(&what)),
        }
    }

    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        if bytes.len() > BLOCK_BYTES {
            self.put_blocks(key, bytes, if_absent)
        } else {
            self.put_whole(key, bytes, if_absent)
        }
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        let what = self.name(key);
        let response = http::send("DELETE", &self.blob_url(key, ""), &[], None, &what)?;
        if response.ok() || response.status == 404 {
            Ok(())
        } else {
            Err(response.error(&what))
        }
    }

    fn list(&self, prefix: &str, delimited: bool, token: Option<&str>) -> io::Result<ListPage> {
        let what = self.name(prefix);
        let mut query = format!("restype=container&comp=list&prefix={}", encode(prefix));
        if delimited {
            query.push_str("&delimiter=%2F");
        }
        if let Some(marker) = token {
            query.push_str("&marker=");
            query.push_str(&encode(marker));
        }
        let url = format!("{}?{}&{query}", self.container.base, self.container.sas);
        let response = http::send("GET", &url, &[], None, &what)?;
        if !response.ok() {
            return Err(response.error(&what));
        }
        Ok(parse_enumeration(&response.text()))
    }

    fn missing_version_hint(&self) -> Option<&'static str> {
        Some("is ETag an exposed CORS header?")
    }
}
