//! The browser's object transports for `s3://`, `gs://` and `wasbs://`:
//! synchronous `XMLHttpRequest` in the run's worker.
//!
//! The storage clients of the native transport (`object_store`) need native
//! HTTP and a Tokio runtime, so the browser calls the services' REST APIs
//! directly. Each transport implements [`ObjectApi`]; the file semantics
//! (folders, handles, pinned reads) are the shared ones in
//! [`super::objects`]:
//! - `s3://` and `gs://`: every request is signed by the RunMat server
//!   (`POST /v1/storage/sign`) with the organization's storage connection, so
//!   the page never holds the key ([`signed`]);
//! - `wasbs://`: a shared access signature (SAS) token set by the host is
//!   appended to every URL ([`sas`]);
//! - `hdfs://`: the name node's WebHDFS REST API ([`webhdfs`]);
//! - `https://` internet locations: `HEAD` and ranged `GET` ([`web`]).
//!
//! The bucket must allow the page's origin (CORS): methods GET, HEAD, PUT and
//! DELETE; request headers `Range`, `If-Match`, `If-None-Match` and
//! `Content-Type` (plus `x-ms-*` on Azure); exposed headers `ETag`,
//! `Content-Length`, `Content-Range` and `Last-Modified`.

#[allow(unused_imports)]
pub(crate) use super::objects::{ListPage, ObjectApi, ObjectHead};

#[cfg(target_arch = "wasm32")]
mod http;
pub(crate) mod http_date;
pub(crate) mod listing;
#[cfg(target_arch = "wasm32")]
pub(crate) mod sas;
#[cfg(target_arch = "wasm32")]
pub(crate) mod signed;
#[cfg(target_arch = "wasm32")]
pub(crate) mod web;
#[cfg(target_arch = "wasm32")]
pub(crate) mod webhdfs;
