//! Prepared whole-project restore against a Server that has opted in.
//!
//! The caller supplies the credential and a cancellation future owned by the
//! selected project. The client never changes credentials or uses the old
//! single-request restore. Only `finish` can change the live project.

use crate::{
    ids::{FsEntryId, ProjectId, SnapshotId},
    lease_http::LeaseHttp,
    ServerLeaseTransportError,
};
use futures::future::{select, Either};
use reqwest::{header::CONTENT_TYPE, Response, StatusCode};
use serde::{de::DeserializeOwned, Deserialize, Deserializer, Serialize};
use std::{
    fmt,
    future::Future,
    pin::{pin, Pin},
    sync::Arc,
    time::Duration,
};
use uuid::Uuid;

// The prepared restore document route uses the Server's 256-entry workspace page.
const MAX_DOCUMENTS_PER_PAGE: usize = 256;
const MAX_RESPONSE_BYTES: usize = 64 * 1024;
const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotRestoreMode {
    #[default]
    ReplaceActive,
    AppendSnapshot,
}

#[derive(Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotRestoreOptions {
    pub mode: SnapshotRestoreMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SnapshotRestoreReceipt {
    pub restore_id: Uuid,
    pub baseline_snapshot_id: SnapshotId,
    #[serde(deserialize_with = "required_nullable")]
    pub appended_snapshot_id: Option<SnapshotId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotRestoreStep {
    Start,
    Documents,
    Prepare,
    Finish,
}

impl SnapshotRestoreStep {
    fn segment(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Documents => "documents",
            Self::Prepare => "prepare",
            Self::Finish => "finish",
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SnapshotRestoreError {
    #[error("invalid RunMat Server endpoint")]
    InvalidEndpoint,
    #[error("invalid RunMat Server credential")]
    InvalidCredential,
    #[error("could not initialize the RunMat Server client")]
    ClientUnavailable,
    #[error("snapshot restore options exceed the request limit")]
    InvalidOptions,
    #[error("snapshot restore was cancelled before finalization")]
    Cancelled,
    #[error("snapshot restore request failed during {0:?}")]
    Transport(SnapshotRestoreStep),
    #[error("RunMat Server rejected snapshot restore during {step:?} (HTTP {status})")]
    Rejected {
        step: SnapshotRestoreStep,
        status: u16,
    },
    #[error("RunMat Server returned an invalid snapshot restore response during {0:?}")]
    InvalidResponse(SnapshotRestoreStep),
    #[error("snapshot restore may have completed; recover the original finish before starting another restore")]
    FinishUncertain(PendingSnapshotRestoreFinish),
}

/// One explicitly selected project, snapshot and set of restore options.
pub struct PreparedSnapshotRestore {
    target: Arc<RestoreTarget>,
}

struct RestoreTarget {
    http: LeaseHttp,
    route: String,
    snapshot: SnapshotId,
    options: SnapshotRestoreOptions,
}

/// An in-memory recovery handle that can only replay the original finish.
/// It retains the caller's original authenticated client. Reconcile it only
/// while that project selection and credential are still authorized.
pub struct PendingSnapshotRestoreFinish {
    target: Arc<RestoreTarget>,
    restore_id: Uuid,
}

impl fmt::Debug for PendingSnapshotRestoreFinish {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingSnapshotRestoreFinish")
            .finish_non_exhaustive()
    }
}

impl PreparedSnapshotRestore {
    pub fn new(
        server: &str,
        token: &str,
        project: &ProjectId,
        snapshot: &SnapshotId,
        options: SnapshotRestoreOptions,
    ) -> Result<Self, SnapshotRestoreError> {
        if token.trim().is_empty() {
            return Err(SnapshotRestoreError::InvalidCredential);
        }
        // Leave room for the restore ID and the cursor/entry in subsequent requests.
        if serde_json::to_vec(&options).map_or(true, |body| body.len() > MAX_REQUEST_BYTES - 256) {
            return Err(SnapshotRestoreError::InvalidOptions);
        }
        let http = LeaseHttp::new(server, token).map_err(|error| match error {
            ServerLeaseTransportError::Endpoint(_) => SnapshotRestoreError::InvalidEndpoint,
            ServerLeaseTransportError::Credential(_) => SnapshotRestoreError::InvalidCredential,
            _ => SnapshotRestoreError::ClientUnavailable,
        })?;
        let route = format!(
            "{}/v1/projects/{project}/fs/snapshots/{snapshot}/restore",
            http.endpoint.as_str()
        );
        Ok(Self {
            target: Arc::new(RestoreTarget {
                http,
                route,
                snapshot: snapshot.clone(),
                options,
            }),
        })
    }

    /// Drive until completion and signal cancellation through `cancel` rather
    /// than dropping the operation: a dispatched finish may already have
    /// committed. A lost finish gets at most one identical automatic replay.
    pub async fn restore(
        &self,
        cancel: impl Future<Output = ()>,
    ) -> Result<SnapshotRestoreReceipt, SnapshotRestoreError> {
        let mut cancel = pin!(cancel);
        let target = &self.target;
        let start: Started = cancellable(
            cancel.as_mut(),
            target.json(SnapshotRestoreStep::Start, &target.options),
        )
        .await
        .ok_or(SnapshotRestoreError::Cancelled)??;
        if start.restore_id.is_nil() {
            return Err(SnapshotRestoreError::InvalidResponse(
                SnapshotRestoreStep::Start,
            ));
        }
        let pend = PendingSnapshotRestoreFinish {
            target: target.clone(),
            restore_id: start.restore_id,
        };
        let mut after: Option<FsEntryId> = None;
        loop {
            let page: DocumentPage = cancellable(
                cancel.as_mut(),
                target.json(
                    SnapshotRestoreStep::Documents,
                    &DocumentsRequest {
                        restore: pend.resume(),
                        after: after.as_ref(),
                    },
                ),
            )
            .await
            .ok_or(SnapshotRestoreError::Cancelled)??;
            page.check(after.as_ref())?;
            for entry_id in &page.entry_ids {
                cancellable(
                    cancel.as_mut(),
                    target.post(
                        SnapshotRestoreStep::Prepare,
                        &PrepareRequest {
                            restore: pend.resume(),
                            entry_id,
                        },
                        StatusCode::NO_CONTENT,
                    ),
                )
                .await
                .ok_or(SnapshotRestoreError::Cancelled)??;
            }
            let Some(next) = page.next else { break };
            after = Some(next);
        }
        pend.finish(cancel).await
    }
}

impl PendingSnapshotRestoreFinish {
    fn resume(&self) -> Resume<'_> {
        Resume {
            restore_id: self.restore_id,
            options: &self.target.options,
        }
    }

    async fn finish(
        self,
        mut cancel: Pin<&mut impl Future<Output = ()>>,
    ) -> Result<SnapshotRestoreReceipt, SnapshotRestoreError> {
        let mut started = false;
        let attempt = cancellable(cancel.as_mut(), async {
            started = true;
            self.receipt().await
        })
        .await;
        match attempt {
            None if started => Err(SnapshotRestoreError::FinishUncertain(self)),
            None => Err(SnapshotRestoreError::Cancelled),
            Some(Err(error)) if error.may_have_committed() => self.reconcile_pinned(cancel).await,
            Some(result) => result,
        }
    }

    /// Replay the same write once. If the first finish did not commit, this
    /// attempt can commit it; this is not a read-only receipt lookup. Cancellation
    /// or failure leaves the outcome uncertain and returns this recovery handle.
    pub async fn reconcile(
        self,
        cancel: impl Future<Output = ()>,
    ) -> Result<SnapshotRestoreReceipt, SnapshotRestoreError> {
        self.reconcile_pinned(pin!(cancel)).await
    }

    async fn reconcile_pinned(
        self,
        cancel: Pin<&mut impl Future<Output = ()>>,
    ) -> Result<SnapshotRestoreReceipt, SnapshotRestoreError> {
        match cancellable(cancel, self.receipt()).await {
            Some(Ok(receipt)) => Ok(receipt),
            _ => Err(SnapshotRestoreError::FinishUncertain(self)),
        }
    }

    async fn receipt(&self) -> Result<SnapshotRestoreReceipt, SnapshotRestoreError> {
        let receipt: SnapshotRestoreReceipt = self
            .target
            .json(SnapshotRestoreStep::Finish, &self.resume())
            .await?;
        let appended = receipt.appended_snapshot_id.as_ref();
        if receipt.restore_id != self.restore_id
            || appended.is_some()
                != (self.target.options.mode == SnapshotRestoreMode::AppendSnapshot)
            || receipt.baseline_snapshot_id == self.target.snapshot
            || appended.is_some_and(|id| {
                *id == self.target.snapshot || *id == receipt.baseline_snapshot_id
            })
        {
            return Err(SnapshotRestoreError::InvalidResponse(
                SnapshotRestoreStep::Finish,
            ));
        }
        Ok(receipt)
    }
}

impl SnapshotRestoreError {
    fn may_have_committed(&self) -> bool {
        matches!(
            self,
            Self::Transport(SnapshotRestoreStep::Finish)
                | Self::InvalidResponse(SnapshotRestoreStep::Finish)
                | Self::Rejected {
                    step: SnapshotRestoreStep::Finish,
                    status: 500..=599
                }
        )
    }
}

impl RestoreTarget {
    async fn post(
        &self,
        step: SnapshotRestoreStep,
        input: &impl Serialize,
        expected: StatusCode,
    ) -> Result<Response, SnapshotRestoreError> {
        let body = serde_json::to_vec(input).map_err(|_| SnapshotRestoreError::InvalidOptions)?;
        if body.len() > MAX_REQUEST_BYTES {
            return Err(SnapshotRestoreError::InvalidOptions);
        }
        let response = self
            .http
            .http
            .post(format!("{}/{}", self.route, step.segment()))
            .header(CONTENT_TYPE, "application/json")
            .body(body)
            .timeout(REQUEST_TIMEOUT)
            .send()
            .await
            .map_err(|_| SnapshotRestoreError::Transport(step))?;
        let status = response.status();
        if status == expected {
            Ok(response)
        } else if status.is_success() {
            Err(SnapshotRestoreError::InvalidResponse(step))
        } else {
            // Never surface arbitrary response bodies, credentials or request URLs.
            Err(SnapshotRestoreError::Rejected {
                step,
                status: status.as_u16(),
            })
        }
    }

    async fn json<T: DeserializeOwned>(
        &self,
        step: SnapshotRestoreStep,
        input: &impl Serialize,
    ) -> Result<T, SnapshotRestoreError> {
        let mut response = self.post(step, input, StatusCode::OK).await?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| SnapshotRestoreError::Transport(step))?
        {
            if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                return Err(SnapshotRestoreError::InvalidResponse(step));
            }
            bytes.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&bytes).map_err(|_| SnapshotRestoreError::InvalidResponse(step))
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Started {
    restore_id: Uuid,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Resume<'a> {
    restore_id: Uuid,
    options: &'a SnapshotRestoreOptions,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct DocumentsRequest<'a> {
    restore: Resume<'a>,
    after: Option<&'a FsEntryId>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PrepareRequest<'a> {
    restore: Resume<'a>,
    entry_id: &'a FsEntryId,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct DocumentPage {
    entry_ids: Vec<FsEntryId>,
    #[serde(deserialize_with = "required_nullable")]
    next: Option<FsEntryId>,
}

impl DocumentPage {
    fn check(&self, after: Option<&FsEntryId>) -> Result<(), SnapshotRestoreError> {
        let invalid = || SnapshotRestoreError::InvalidResponse(SnapshotRestoreStep::Documents);
        if self.entry_ids.len() > MAX_DOCUMENTS_PER_PAGE
            || (self.entry_ids.is_empty() && (after.is_some() || self.next.is_some()))
            || (self.next.is_some() && self.next.as_ref() != self.entry_ids.last())
        {
            return Err(invalid());
        }
        let mut previous = after;
        for id in &self.entry_ids {
            if previous.is_some_and(|last| id.as_str() <= last.as_str()) {
                return Err(invalid());
            }
            previous = Some(id);
        }
        Ok(())
    }
}

fn required_nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    Option::deserialize(d)
}

async fn cancellable<C: Future<Output = ()>, F: Future>(
    cancel: Pin<&mut C>,
    request: F,
) -> Option<F::Output> {
    // Poll cancellation first so a terminal signal cannot start a new request.
    match select(cancel, pin!(request)).await {
        Either::Left(_) => None,
        Either::Right((response, _)) => Some(response),
    }
}

#[cfg(test)]
mod tests;
