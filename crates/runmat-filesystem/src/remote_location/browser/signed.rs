//! `s3://` and `gs://` in the browser: the RunMat server signs each request
//! (`POST {RUNMAT_SERVER_URL}/v1/storage/sign`) with the storage connection
//! the project's organization keeps for the bucket, and the worker sends the
//! signed URL to the bucket. Settings: `RUNMAT_SERVER_URL`, `RUNMAT_API_KEY`
//! (the session token) and `RUNMAT_STORAGE_PROJECT` (the project id), which a
//! browser host sets with `initRunMat({ remoteLocations: { serverUrl, token,
//! projectId } })`.

use std::collections::BTreeMap;
use std::io;
use std::ops::Range;

use serde::Deserialize;
use serde_json::{json, Value};

use super::http::{self, json_message};
use super::listing::parse_list_bucket;
use super::{ListPage, ObjectApi, ObjectHead};
use crate::remote_location::credentials::setting;
use crate::remote_location::{RemoteLocation, RemoteScheme};

const DEFAULT_SERVER_URL: &str = "https://api.runmat.com";
/// Most requests one signing call carries (the server's batch limit).
const SIGN_BATCH: usize = 100;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SignedBucket {
    scheme: &'static str,
    bucket: String,
    server_url: String,
    token: Option<String>,
    project_id: String,
}

impl SignedBucket {
    pub(crate) fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let scheme = match location.scheme {
            RemoteScheme::S3 => "s3",
            RemoteScheme::Gs => "gs",
            _ => unreachable!("signed buckets are s3:// and gs://"),
        };
        let project_id = setting("RUNMAT_STORAGE_PROJECT").ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "'{location}': {scheme}:// in the browser is signed by the RunMat server for a project; \
open a project (the host passes remoteLocations.projectId) or set RUNMAT_STORAGE_PROJECT"
                ),
            )
        })?;
        Ok(Self {
            scheme,
            bucket: location.authority.clone(),
            server_url: setting("RUNMAT_SERVER_URL")
                .unwrap_or_else(|| DEFAULT_SERVER_URL.to_string())
                .trim_end_matches('/')
                .to_string(),
            token: setting("RUNMAT_API_KEY"),
            project_id,
        })
    }
}

#[derive(Deserialize)]
struct Signed {
    method: String,
    url: String,
    #[serde(default)]
    headers: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SignedBatch {
    results: Vec<Signed>,
}

pub(crate) struct SignedObjectApi {
    bucket: SignedBucket,
}

impl SignedObjectApi {
    pub(crate) fn new(bucket: SignedBucket) -> Self {
        Self { bucket }
    }

    fn name(&self, key: &str) -> String {
        format!("{}://{}/{key}", self.bucket.scheme, self.bucket.bucket)
    }

    fn item(&self, key: &str, operation: &str) -> Value {
        json!({ "location": self.name(key), "operation": operation })
    }

    /// Sign `items` (each a request object without `projectId`), in order.
    fn sign(&self, items: Vec<Value>) -> io::Result<Vec<Signed>> {
        let single = items.len() == 1;
        let mut body = if single {
            items.into_iter().next().expect("one item")
        } else {
            json!({ "requests": items })
        };
        body["projectId"] = Value::String(self.bucket.project_id.clone());
        let body = serde_json::to_vec(&body).map_err(io::Error::other)?;
        let url = format!("{}/v1/storage/sign", self.bucket.server_url);
        let authorization = self.bucket.token.as_ref().map(|t| format!("Bearer {t}"));
        let mut headers = vec![("Content-Type", "application/json")];
        if let Some(value) = &authorization {
            headers.push(("Authorization", value.as_str()));
        }
        let what = format!("{}://{}", self.bucket.scheme, self.bucket.bucket);
        let response = http::send("POST", &url, &headers, Some(&body), &what)?;
        if !response.ok() {
            let message = json_message(&response.text())
                .unwrap_or_else(|| format!("the RunMat server answered HTTP {}", response.status));
            let kind = match response.status {
                400 => io::ErrorKind::InvalidInput,
                _ => io::ErrorKind::PermissionDenied,
            };
            let hint = match response.status {
                401 => "; sign in to the RunMat server",
                404 => "; an organization admin adds the bucket under the organization's storage connections",
                _ => "",
            };
            return Err(io::Error::new(
                kind,
                format!("{what}: storage request not signed: {message}{hint}"),
            ));
        }
        if single {
            let signed: Signed =
                serde_json::from_slice(&response.body).map_err(io::Error::other)?;
            Ok(vec![signed])
        } else {
            let batch: SignedBatch =
                serde_json::from_slice(&response.body).map_err(io::Error::other)?;
            Ok(batch.results)
        }
    }

    fn sign_one(&self, item: Value) -> io::Result<Signed> {
        self.sign(vec![item])?
            .pop()
            .ok_or_else(|| io::Error::other("the RunMat server signed no request"))
    }

    fn send(
        &self,
        signed: &Signed,
        extra: &[(&str, &str)],
        body: Option<&[u8]>,
        what: &str,
    ) -> io::Result<http::Response> {
        let mut headers: Vec<(&str, &str)> = signed
            .headers
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        headers.extend_from_slice(extra);
        http::send(&signed.method, &signed.url, &headers, body, what)
    }
}

impl ObjectApi for SignedObjectApi {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        let what = self.name(key);
        let signed = self.sign_one(self.item(key, "head"))?;
        let response = self.send(&signed, &[], None, &what)?;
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
        let mut item = self.item(key, "get");
        if let Some(range) = &range {
            item["range"] = json!(format!("bytes={}-{}", range.start, range.end - 1));
        }
        if let Some(tag) = if_match {
            item["ifMatch"] = json!(tag);
        }
        let signed = self.sign_one(item)?;
        let response = self.send(&signed, &[], None, &what)?;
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
        let what = self.name(key);
        if if_absent && self.bucket.scheme == "gs" {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("'{what}': creating an object only if absent is not available for gs:// in the browser"),
            ));
        }
        let signed = self.sign_one(self.item(key, "put"))?;
        let extra: &[(&str, &str)] = if if_absent {
            &[("If-None-Match", "*")]
        } else {
            &[]
        };
        let response = self.send(&signed, extra, Some(bytes), &what)?;
        match response.status {
            409 | 412 if if_absent => Ok(false),
            _ if response.ok() => Ok(true),
            _ => Err(response.error(&what)),
        }
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        self.delete_many(&[key.to_string()])
    }

    fn delete_many(&self, keys: &[String]) -> io::Result<()> {
        for chunk in keys.chunks(SIGN_BATCH) {
            let items = chunk.iter().map(|key| self.item(key, "delete")).collect();
            let signed = self.sign(items)?;
            for (key, signed) in chunk.iter().zip(&signed) {
                let what = self.name(key);
                let response = self.send(signed, &[], None, &what)?;
                if !(response.ok() || response.status == 404) {
                    return Err(response.error(&what));
                }
            }
        }
        Ok(())
    }

    fn list(&self, prefix: &str, delimited: bool, token: Option<&str>) -> io::Result<ListPage> {
        let what = self.name(prefix);
        let mut item = self.item("", "list");
        item["prefix"] = json!(prefix);
        if !delimited {
            item["recursive"] = json!(true);
        }
        if let Some(token) = token {
            item["continuationToken"] = json!(token);
        }
        let signed = self.sign_one(item)?;
        let response = self.send(&signed, &[], None, &what)?;
        if !response.ok() {
            return Err(response.error(&what));
        }
        Ok(parse_list_bucket(&response.text()))
    }

    fn missing_version_hint(&self) -> Option<&'static str> {
        Some("is ETag an exposed CORS header?")
    }
}
