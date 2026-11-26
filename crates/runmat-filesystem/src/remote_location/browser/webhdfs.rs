//! `hdfs://` in the browser: the name node's WebHDFS REST API
//! (`/webhdfs/v1/path?op=...`). Reads and writes take two requests: the name
//! node answers with the data node's address (`noredirect=true`), and the
//! data goes to that address.
//!
//! Settings:
//! - `RUNMAT_WEBHDFS_URL`: the name node's HTTP address
//!   (`https://namenode:9871`). Without it, `hdfs://host[:port]/path` uses
//!   `http://host:9870`, the default WebHDFS port; `hdfs:/path` (the default
//!   name node) needs the setting.
//! - `HADOOP_USER_NAME`: the user for clusters with simple authentication
//!   (`user.name=`).
//!
//! The cluster must enable WebHDFS and allow the page's origin on the name
//! node and the data nodes (`hadoop.http.cross-origin.enabled`, with methods
//! GET, PUT and DELETE).

use std::io;
use std::ops::Range;
use std::time::{Duration, UNIX_EPOCH};

use serde::Deserialize;

use super::http::{self, encode, encode_key};
use super::{ListPage, ObjectApi, ObjectHead};
use crate::remote_location::credentials::setting;
use crate::remote_location::RemoteLocation;

/// The default WebHDFS (name node HTTP) port of Hadoop 3.
const DEFAULT_HTTP_PORT: u16 = 9870;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WebHdfsCluster {
    /// `http(s)://namenode:port`
    endpoint: String,
    user: Option<String>,
    /// `hdfs://authority`, for messages.
    display: String,
}

impl WebHdfsCluster {
    pub(crate) fn resolve(location: &RemoteLocation) -> io::Result<Self> {
        let display = format!("hdfs://{}", location.authority);
        let endpoint = match setting("RUNMAT_WEBHDFS_URL") {
            Some(url) => url.trim_end_matches('/').to_string(),
            None if !location.authority.is_empty() => {
                let host = match location.authority.rsplit_once(':') {
                    Some((host, port)) if port.chars().all(|c| c.is_ascii_digit()) => host,
                    _ => location.authority.as_str(),
                };
                format!("http://{host}:{DEFAULT_HTTP_PORT}")
            }
            None => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "'{location}' names the default HDFS name node; in the browser set \
RUNMAT_WEBHDFS_URL to its WebHDFS address, or write the host as hdfs://host/path"
                    ),
                ))
            }
        };
        Ok(Self {
            endpoint,
            user: setting("HADOOP_USER_NAME"),
            display,
        })
    }
}

pub(crate) struct WebHdfsApi {
    cluster: WebHdfsCluster,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FileStatus {
    #[serde(default)]
    path_suffix: String,
    length: u64,
    modification_time: u64,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct StatusReply {
    file_status: FileStatus,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct ListReply {
    file_statuses: FileStatuses,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FileStatuses {
    file_status: Vec<FileStatus>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Redirect {
    location: String,
}

impl FileStatus {
    fn folder(&self) -> bool {
        self.kind == "DIRECTORY"
    }

    fn head(&self) -> ObjectHead {
        ObjectHead {
            size: self.length,
            etag: None,
            modified: Some(UNIX_EPOCH + Duration::from_millis(self.modification_time)),
            folder: self.folder(),
        }
    }
}

impl WebHdfsApi {
    pub(crate) fn new(cluster: WebHdfsCluster) -> Self {
        Self { cluster }
    }

    fn name(&self, key: &str) -> String {
        format!("{}/{}", self.cluster.display, key.trim_end_matches('/'))
    }

    fn url(&self, key: &str, op: &str, extra: &str) -> String {
        let mut url = format!(
            "{}/webhdfs/v1/{}?op={op}",
            self.cluster.endpoint,
            encode_key(key.trim_end_matches('/'))
        );
        if let Some(user) = &self.cluster.user {
            url.push_str("&user.name=");
            url.push_str(&encode(user));
        }
        if !extra.is_empty() {
            url.push('&');
            url.push_str(extra);
        }
        url
    }

    fn json<T: for<'de> Deserialize<'de>>(&self, body: &[u8], what: &str) -> io::Result<T> {
        serde_json::from_slice(body).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{what}: unexpected WebHDFS reply ({err})"),
            )
        })
    }

    /// Ask the name node where the data goes (`noredirect=true`).
    fn data_node(&self, method: &str, url: &str, what: &str) -> io::Result<Result<String, u16>> {
        let response = http::send(method, url, &[], None, what)?;
        if !response.ok() {
            return match response.status {
                403 | 404 | 409 => Ok(Err(response.status)),
                _ => Err(response.error(what)),
            };
        }
        let redirect: Redirect = self.json(&response.body, what)?;
        Ok(Ok(redirect.location))
    }

    fn list_folder(&self, folder: &str) -> io::Result<Option<Vec<FileStatus>>> {
        let what = self.name(folder);
        let response = http::send("GET", &self.url(folder, "LISTSTATUS", ""), &[], None, &what)?;
        if response.status == 404 {
            return Ok(None);
        }
        if !response.ok() {
            return Err(response.error(&what));
        }
        let reply: ListReply = self.json(&response.body, &what)?;
        Ok(Some(reply.file_statuses.file_status))
    }

    fn walk(
        &self,
        folder: &str,
        name_prefix: &str,
        delimited: bool,
        page: &mut ListPage,
    ) -> io::Result<()> {
        let Some(entries) = self.list_folder(folder)? else {
            return Ok(());
        };
        for entry in entries {
            if !entry.path_suffix.starts_with(name_prefix) {
                continue;
            }
            let key = format!("{folder}{}", entry.path_suffix);
            if entry.folder() {
                let dir_key = format!("{key}/");
                if delimited {
                    page.prefixes.push(dir_key);
                } else {
                    page.objects.push((dir_key.clone(), 0));
                    self.walk(&dir_key, "", false, page)?;
                }
            } else {
                page.objects.push((key, entry.length));
            }
        }
        Ok(())
    }
}

impl ObjectApi for WebHdfsApi {
    fn head(&self, key: &str) -> io::Result<Option<ObjectHead>> {
        let what = self.name(key);
        let response = http::send("GET", &self.url(key, "GETFILESTATUS", ""), &[], None, &what)?;
        if response.status == 404 {
            return Ok(None);
        }
        if !response.ok() {
            return Err(response.error(&what));
        }
        let reply: StatusReply = self.json(&response.body, &what)?;
        Ok(Some(reply.file_status.head()))
    }

    fn get(
        &self,
        key: &str,
        range: Option<Range<u64>>,
        _if_match: Option<&str>,
    ) -> io::Result<Option<(Vec<u8>, Option<String>)>> {
        let what = self.name(key);
        let extra = match &range {
            Some(range) => format!(
                "noredirect=true&offset={}&length={}",
                range.start,
                range.end.saturating_sub(range.start)
            ),
            None => "noredirect=true".to_string(),
        };
        if range.as_ref().is_some_and(|range| range.end <= range.start) {
            return Ok(Some((Vec::new(), None)));
        }
        let location = match self.data_node("GET", &self.url(key, "OPEN", &extra), &what)? {
            Ok(location) => location,
            Err(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("'{what}' was not found"),
                ))
            }
        };
        // A data node's error replies carry no CORS headers, so the browser
        // reports a failed read as a network error; the name node says why.
        match http::send("GET", &location, &[], None, &what) {
            Ok(response) if response.ok() => Ok(Some((response.body, None))),
            outcome => Err(match self.head(key) {
                Ok(Some(head)) if head.folder => {
                    io::Error::new(io::ErrorKind::IsADirectory, format!("'{what}' is a folder"))
                }
                Ok(None) => {
                    io::Error::new(io::ErrorKind::NotFound, format!("'{what}' was not found"))
                }
                _ => match outcome {
                    Ok(response) => response.error(&what),
                    Err(err) => err,
                },
            }),
        }
    }

    fn put(&self, key: &str, bytes: &[u8], if_absent: bool) -> io::Result<bool> {
        let what = self.name(key);
        let extra = format!("noredirect=true&overwrite={}", !if_absent);
        let location = match self.data_node("PUT", &self.url(key, "CREATE", &extra), &what)? {
            Ok(location) => location,
            // FileAlreadyExistsException
            Err(403 | 409) if if_absent => return Ok(false),
            Err(status) => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("{what}: the name node refused the write (HTTP {status})"),
                ))
            }
        };
        // No request headers: data nodes allow few in CORS preflights.
        match http::send("PUT", &location, &[], Some(bytes), &what) {
            Ok(response) if response.ok() => Ok(true),
            // The data node refuses an existing file (FileAlreadyExists); its
            // error replies carry no CORS headers, so ask the name node.
            _ if if_absent && self.head(key)?.is_some() => Ok(false),
            Ok(response) => Err(response.error(&what)),
            Err(err) => Err(err),
        }
    }

    fn delete(&self, key: &str) -> io::Result<()> {
        let what = self.name(key);
        let response = http::send(
            "DELETE",
            &self.url(key, "DELETE", "recursive=false"),
            &[],
            None,
            &what,
        )?;
        if response.ok() || response.status == 404 {
            Ok(())
        } else {
            Err(response.error(&what))
        }
    }

    fn list(&self, prefix: &str, delimited: bool, _token: Option<&str>) -> io::Result<ListPage> {
        let (folder, name_prefix) = match prefix.rfind('/') {
            Some(index) => (&prefix[..=index], &prefix[index + 1..]),
            None => ("", prefix),
        };
        let mut page = ListPage::default();
        self.walk(folder, name_prefix, delimited, &mut page)?;
        Ok(page)
    }

    fn make_dir(&self, dir_key: &str) -> io::Result<()> {
        let what = self.name(dir_key);
        let response = http::send("PUT", &self.url(dir_key, "MKDIRS", ""), &[], None, &what)?;
        if response.ok() {
            Ok(())
        } else {
            Err(response.error(&what))
        }
    }

    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        let what = self.name(from);
        let destination = format!("destination=/{}", encode_key(to.trim_end_matches('/')));
        let response = http::send(
            "PUT",
            &self.url(from, "RENAME", &destination),
            &[],
            None,
            &what,
        )?;
        if !response.ok() {
            return Err(response.error(&what));
        }
        #[derive(Deserialize)]
        struct Done {
            boolean: bool,
        }
        let done: Done = self.json(&response.body, &what)?;
        if done.boolean {
            Ok(())
        } else {
            Err(io::Error::other(format!(
                "{what}: the name node did not move it"
            )))
        }
    }

    fn conditional_reads(&self) -> bool {
        // WebHDFS has no conditional read; a pinned read compares the
        // modification time before and after the read.
        false
    }
}
