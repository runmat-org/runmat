//! Internet locations (`https://host/path`) in the browser: `HEAD` and
//! ranged `GET`, read only (the shared [`ReadOnlyApi`] refuses writes and
//! listings).
//!
//! The server must allow the page's origin (CORS). A pinned read needs the
//! object's version: an exposed `ETag`, or `Last-Modified` (which browsers
//! always expose).
//!
//! [`ReadOnlyApi`]: crate::remote_location::objects::ReadOnlyApi

use std::io;
use std::ops::Range;

use super::http::{self, encode_key};
use super::http_date::parse_http_date;
use super::{ListPage, ObjectApi, ObjectHead};
use crate::remote_location::RemoteLocation;

pub(crate) struct WebObjectApi {
    /// `http(s)://host[:port]`
    origin: String,
    base: RemoteLocation,
}

impl WebObjectApi {
    pub(crate) fn new(location: &RemoteLocation) -> Self {
        Self {
            origin: format!("{}://{}", location.scheme.as_str(), location.authority),
            base: location.with_key(String::new()),
        }
    }

    fn url(&self, key: &str) -> String {
        format!("{}/{}", self.origin, encode_key(key))
    }

    fn name(&self, key: &str) -> String {
        self.base.with_key(key).to_string()
    }
}

impl ObjectApi for WebObjectApi {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        let what = self.name(key);
        let response = http::send("HEAD", &self.url(key), &[], None, &what)?;
        if response.status == 404 || response.status == 410 {
            return Ok(None);
        }
        if !response.ok() {
            return Err(response.error(&what));
        }
        let size = response
            .header("Content-Length")
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(0);
        let mut head = ObjectHead::object(size, response.header("ETag"));
        head.modified = response
            .header("Last-Modified")
            .and_then(|value| parse_http_date(&value));
        Ok(Some(head))
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        let what = self.name(key);
        let range_header = range
            .as_ref()
            .filter(|range| range.end > range.start)
            .map(|range| format!("bytes={}-{}", range.start, range.end - 1));
        let mut headers = Vec::new();
        if let Some(value) = &range_header {
            headers.push(("Range", value.as_str()));
        }
        if let Some(etag) = if_match {
            headers.push(("If-Match", etag));
        }
        let response = http::send("GET", &self.url(key), &headers, None, &what)?;
        match response.status {
            412 => return Ok(None),
            404 | 410 => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("'{what}' was not found"),
                ))
            }
            416 => return Ok(Some((Vec::new(), response.header("ETag")))),
            _ if !response.ok() => return Err(response.error(&what)),
            _ => {}
        }
        let etag = response.header("ETag");
        let mut body = response.body;
        // A server that ignores Range sends the whole object.
        if let Some(range) = range.filter(|_| response.status == 200) {
            let start = (range.start as usize).min(body.len());
            let end = (range.end as usize).min(body.len());
            body = body[start..end].to_vec();
        }
        Ok(Some((body, etag)))
    }

    fn put(&self, key: &str, _bytes: &[u8], _if_absent: bool) -> io::Result<bool> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("'{}' is read only", self.name(key)),
        ))
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("'{}' is read only", self.name(key)),
        ))
    }

    fn list(&self, prefix: &str, _delimited: bool, _token: Option<&str>) -> io::Result<ListPage> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("'{}' cannot be listed", self.name(prefix)),
        ))
    }

    fn conditional_reads(&self) -> bool {
        // If-Match is not a CORS-safelisted header; a pinned read compares
        // the version before and after the read instead.
        false
    }
}
