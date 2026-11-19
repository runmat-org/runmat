//! A selected project connection can resolve committed run-input names.
//! The Server's flat inventory wire is separate from the runtime projection.
use super::{workspace_streaming::project_control_body, RemoteFsProvider};
use crate::{
    pinned::{
        PinnedContent, PinnedEntry, PinnedInputInventory, PinnedInputLookup, PinnedInputPage,
        MAX_PINNED_INPUT_PAGE_ENTRIES,
    },
    remote::workspace_streaming::invalid_response,
    workspace::streaming::MAX_WORKSPACE_CONTROL_BYTES,
};
use async_trait::async_trait;
use reqwest::{header, StatusCode};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use std::io::{self, ErrorKind};
use uuid::Uuid;

const JSON: &str = "application/json";

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LookupRequest<'a> {
    snapshot_id: &'a str,
    path: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PageRequest<'a> {
    snapshot_id: &'a str,
    parent: &'a str,
    after: Option<&'a str>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LookupResponse {
    snapshot_id: String,
    #[serde(deserialize_with = "nullable")]
    entry: Option<InputEntry>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PageResponse {
    snapshot_id: String,
    entries: Vec<InputEntry>,
    #[serde(deserialize_with = "nullable")]
    next: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum InputKind {
    File,
    Dir,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InputEntry {
    path: String,
    kind: InputKind,
    size: i64,
    #[serde(deserialize_with = "nullable")]
    version_id: Option<String>,
    #[serde(deserialize_with = "nullable")]
    document: Option<InputDocument>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputDocument {
    #[serde(rename = "entryId", deserialize_with = "uuid_from_wire")]
    _entry_id: Uuid,
    frontier: InputFrontier,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputFrontier {
    #[serde(rename = "epoch", deserialize_with = "uuid_from_wire")]
    _epoch: Uuid,
    sequence: i64,
}

impl InputEntry {
    fn into_pinned(self) -> io::Result<PinnedEntry> {
        if !canonical_path(&self.path) {
            return Err(invalid_response("noncanonical pinned input path"));
        }
        let size =
            u64::try_from(self.size).map_err(|_| invalid_response("negative pinned input size"))?;
        let content = match (self.kind, self.version_id) {
            (InputKind::Dir, None) if size == 0 && self.document.is_none() => {
                PinnedContent::Directory {}
            }
            (InputKind::File, Some(version_id))
                if self.path != "/"
                    && canonical_id(&version_id, "fsv_")
                    && self
                        .document
                        .as_ref()
                        .is_none_or(|document| document.frontier.sequence >= 0) =>
            {
                // The captured frontier is historical metadata. Reads are
                // authorized by this exact immutable version and snapshot.
                PinnedContent::File { version_id, size }
            }
            _ => return Err(invalid_response("invalid pinned input entry")),
        };
        Ok(PinnedEntry {
            path: self.path,
            content,
        })
    }
}

impl RemoteFsProvider {
    async fn pinned_input_control<I: Serialize, O: DeserializeOwned>(
        &self,
        route: &'static str,
        request: &I,
    ) -> io::Result<O> {
        if !self.owns_pinned_input_inventory() {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "remote pinned input inventory was not selected",
            ));
        }
        let bytes = serde_json::to_vec(request)?;
        if bytes.len() > MAX_WORKSPACE_CONTROL_BYTES {
            return Err(input_error(
                "pinned input control exceeds its transport budget",
            ));
        }
        let builder = self
            .inner
            .workspace_client
            .post(self.inner.endpoint(route))
            .header(header::CONTENT_TYPE, JSON)
            .header(header::ACCEPT, JSON)
            .body(bytes);
        let response = self.send_project_request(builder, &mut || Ok(())).await?;
        if response.status().is_success() && response.status() != StatusCode::OK {
            return Err(invalid_response("invalid pinned input control status"));
        }
        let bytes = project_control_body(response, JSON).await?;
        serde_json::from_slice(&bytes)
            .map_err(|error| io::Error::new(ErrorKind::InvalidData, error))
    }
}

#[async_trait(?Send)]
impl PinnedInputInventory for RemoteFsProvider {
    async fn lookup(&self, snapshot: &str, path: &str) -> io::Result<PinnedInputLookup> {
        if !canonical_id(snapshot, "snap_") || !canonical_path(path) {
            return Err(input_error("invalid pinned input lookup"));
        }
        let result: LookupResponse = self
            .pinned_input_control(
                "/collaboration/run-inputs/lookup",
                &LookupRequest {
                    snapshot_id: snapshot,
                    path,
                },
            )
            .await?;
        if result.snapshot_id != snapshot
            || result
                .entry
                .as_ref()
                .is_some_and(|entry| entry.path != path)
        {
            return Err(invalid_response(
                "pinned input lookup does not match the request",
            ));
        }
        Ok(PinnedInputLookup {
            snapshot_id: result.snapshot_id,
            entry: result.entry.map(InputEntry::into_pinned).transpose()?,
        })
    }

    async fn children(
        &self,
        snapshot: &str,
        directory: &str,
        after: Option<&str>,
    ) -> io::Result<PinnedInputPage> {
        if !canonical_id(snapshot, "snap_")
            || !canonical_path(directory)
            || after.is_some_and(|after| !canonical_path(after) || parent(after) != Some(directory))
        {
            return Err(input_error("invalid pinned input page request"));
        }
        let result: PageResponse = self
            .pinned_input_control(
                "/collaboration/run-inputs/page",
                &PageRequest {
                    snapshot_id: snapshot,
                    parent: directory,
                    after,
                },
            )
            .await?;
        if result.snapshot_id != snapshot || result.entries.len() > MAX_PINNED_INPUT_PAGE_ENTRIES {
            return Err(invalid_response("invalid pinned input directory page"));
        }
        let mut previous = after;
        for entry in &result.entries {
            if parent(&entry.path) != Some(directory)
                || previous.is_some_and(|previous| previous >= entry.path.as_str())
            {
                return Err(invalid_response("unexpected pinned input directory child"));
            }
            previous = Some(&entry.path);
        }
        if (result.entries.is_empty() && (after.is_some() || result.next.is_some()))
            || result
                .next
                .as_deref()
                .is_some_and(|next| Some(next) != previous)
        {
            return Err(invalid_response("invalid pinned input directory cursor"));
        }
        Ok(PinnedInputPage {
            snapshot_id: result.snapshot_id,
            entries: result
                .entries
                .into_iter()
                .map(InputEntry::into_pinned)
                .collect::<io::Result<_>>()?,
            next: result.next,
        })
    }
}

pub(super) fn canonical_id(value: &str, prefix: &str) -> bool {
    value.strip_prefix(prefix).is_some_and(|suffix| {
        suffix.len() == 32
            && suffix
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    })
}

pub(super) fn canonical_path(path: &str) -> bool {
    path == "/"
        || path.strip_prefix('/').is_some_and(|tail| {
            !tail.contains(['\\', '\0'])
                && tail
                    .split('/')
                    .all(|segment| !matches!(segment, "" | "." | ".."))
        })
}

fn parent(path: &str) -> Option<&str> {
    let (directory, name) = path.rsplit_once('/')?;
    (!name.is_empty()).then_some(if directory.is_empty() { "/" } else { directory })
}

fn input_error(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message)
}

fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    Option::deserialize(deserializer)
}

fn uuid_from_wire<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Uuid, D::Error> {
    Uuid::parse_str(&String::deserialize(deserializer)?).map_err(serde::de::Error::custom)
}
