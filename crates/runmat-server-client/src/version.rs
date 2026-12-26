use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

/// Tells the server the version of the RunMat program that asks. A header, because servers refuse
/// a request body with a field they do not know. Requests to signed addresses do not carry it.
pub const VERSION_HEADER: HeaderName = HeaderName::from_static("x-runmat-version");

pub(crate) fn insert(headers: &mut HeaderMap) {
    let version = HeaderValue::from_static(env!("CARGO_PKG_VERSION"));
    headers.insert(VERSION_HEADER, version);
}
