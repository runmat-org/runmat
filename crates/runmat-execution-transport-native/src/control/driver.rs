use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures_util::StreamExt as _;
use runmat_server_client::public_api::{self, types};
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncWriteExt as _;

use super::clock::{
    bounded as bounded_clock, decode_id as decode_clock_id, encode_id as encode_clock_id,
    MAX_CLOCK_HEARTBEAT_ITEMS,
};
use super::driver_contract::{
    CheckpointDisposition, DriverArtifactDownload, DriverArtifactKind, DriverAuthority,
    DriverBootstrap, DriverControlPlane, DriverHeartbeat, DriverRunTarget, DriverRunTransition,
    StoreDriverArtifact, StoredDriverArtifact, WorkerRetirementLookup,
};
use super::worker_pool::{self, DriverWorkerPool};
use super::ResourceRequest;
use super::{ClockDriverHeartbeatRequestV1, ClockDriverHeartbeatResponseV1};
use crate::{TransportError, TransportResult};

#[derive(Clone)]
pub struct HttpDriverControlPlane {
    base_url: String,
    client: public_api::Client,
    http: reqwest::Client,
    /// Two renewals of one lease must not meet at the server, which refuses the later one.
    renewal: Arc<tokio::sync::Mutex<()>>,
}

#[cfg(test)]
mod clock_wire_bound_tests {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};

    #[test]
    fn complete_release_manifest_fits_one_bounded_driver_heartbeat() {
        let entry = serde_json::json!({
            "observationId": URL_SAFE_NO_PAD.encode([u8::MAX; 16]),
            "startReceiptDigest": runmat_execution::Digest::sha256([u8::MAX; 32]),
            "endReceiptDigest": runmat_execution::Digest::sha256([u8::MAX; 64]),
        });
        let entries = vec![entry; runmat_execution::security::MAX_CLOCK_OBSERVATIONS_PER_NODE];
        let body = serde_json::json!({
            "ttlSeconds": 30,
            "clockStartReservations": vec![serde_json::json!({
                "observationId": URL_SAFE_NO_PAD.encode([u8::MAX; 16]),
            }); 128],
            // A 4094-byte string occupies 4096 JSON bytes including quotes.
            "clockStartReceipts": vec!["x".repeat(4094); 128],
            "clockEndDemands": vec![serde_json::json!({
                "observationId": URL_SAFE_NO_PAD.encode([u8::MAX; 16]),
                "startReceiptDigest": runmat_execution::Digest::sha256([u8::MAX; 32]),
                "demandChallenge": URL_SAFE_NO_PAD.encode([u8::MAX; 16]),
            }); 128],
            "clockLookupIds": vec![URL_SAFE_NO_PAD.encode([u8::MAX; 16]); 128],
            "clockObservationReleaseManifest": {
                "checkpointSequence": u64::MAX,
                "checkpointArtifactId": "a".repeat(128),
                "checkpointCiphertextDigest": "b".repeat(128),
                "driverFence": u64::MAX,
                "entries": entries,
            },
        });
        let bytes = serde_json::to_vec(&body).unwrap();
        assert!(bytes.len() < 2 * 1024 * 1024);
        // The per-entry bound describes the release manifest, not the whole
        // heartbeat: its independent receipt batch alone can occupy 512 KiB.
        let manifest_bytes = serde_json::to_vec(&body["clockObservationReleaseManifest"]).unwrap();
        assert!(
            manifest_bytes.len()
                <= runmat_execution::security::MAX_CLOCK_OBSERVATIONS_PER_NODE * 232 + 64 * 1024
        );
    }
}

fn clock_heartbeat_body(
    ttl_seconds: u64,
    request: &ClockDriverHeartbeatRequestV1,
) -> serde_json::Value {
    let manifest = request.release_manifest.as_ref().map(|value| {
        serde_json::json!({
            "checkpointSequence": value.checkpoint_sequence,
            "checkpointArtifactId": value.checkpoint_artifact_id,
            "checkpointCiphertextDigest": value.checkpoint_ciphertext_digest,
            "driverFence": value.driver_fence,
            "entries": value.entries.iter().map(|entry| serde_json::json!({
                "observationId": encode_clock_id(&entry.observation_id),
                "startReceiptDigest": entry.start_receipt_digest,
                "endReceiptDigest": entry.end_receipt_digest,
            })).collect::<Vec<_>>(),
        })
    });
    serde_json::json!({
        "ttlSeconds": ttl_seconds,
        "clockStartReservations": request.start_reservations.iter().map(|id| serde_json::json!({
            "observationId": encode_clock_id(id),
        })).collect::<Vec<_>>(),
        "clockStartReceipts": request.start_receipts,
        "clockEndDemands": request.end_demands.iter().map(|demand| serde_json::json!({
            "observationId": encode_clock_id(&demand.observation_id),
            "startReceiptDigest": demand.start_receipt_digest,
            "demandChallenge": encode_clock_id(&demand.demand_challenge),
        })).collect::<Vec<_>>(),
        "clockLookupIds": request.lookup_ids.iter().map(encode_clock_id).collect::<Vec<_>>(),
        "clockObservationReleaseManifest": manifest,
    })
}

/// The longest wait for another renewal of the same lease.
const RENEWAL_TIMEOUT: Duration = Duration::from_secs(20);

/// The time for a whole request depends on its size, so the caller limits it.
fn connections() -> TransportResult<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(|error| TransportError::Unavailable(error.to_string()))
}

impl HttpDriverControlPlane {
    pub fn new(base_url: impl Into<String>) -> TransportResult<Self> {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        if base_url.is_empty() {
            return Err(TransportError::Unavailable("Server URL is empty".into()));
        }
        Ok(Self {
            client: public_api::Client::new_with_client(&base_url, connections()?),
            base_url,
            http: connections()?,
            renewal: Arc::default(),
        })
    }

    /// The same control plane with connections of its own, for use on another runtime. A
    /// connection stands still while the runtime that opened it does.
    pub fn on_its_own(&self) -> TransportResult<Self> {
        Ok(Self {
            client: public_api::Client::new_with_client(&self.base_url, connections()?),
            base_url: self.base_url.clone(),
            http: connections()?,
            renewal: Arc::clone(&self.renewal),
        })
    }

    /// Wait for a renewal under way, but not for one whose runtime stands still.
    async fn one_renewal(&self) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        tokio::time::timeout(RENEWAL_TIMEOUT, self.renewal.lock())
            .await
            .ok()
    }
}

/// A clone-cheap HTTP client for signed artifact URLs passed through an
/// authenticated driver-to-worker route. It carries no Server control-plane
/// credential and shares the exact streamed verifier with the driver.
#[derive(Clone, Default)]
pub struct SignedArtifactDownloader {
    http: reqwest::Client,
}

impl SignedArtifactDownloader {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn download_to(
        &self,
        artifact: &DriverArtifactDownload,
        writer: &mut (dyn tokio::io::AsyncWrite + Send + Unpin),
        maximum_ciphertext_bytes: u64,
    ) -> TransportResult<()> {
        download_signed_artifact_to(&self.http, artifact, writer, maximum_ciphertext_bytes).await
    }
}

/// Stream a server-signed ciphertext object into caller-owned private staging.
/// Partial output is never published by this helper.
async fn download_signed_artifact_to(
    http: &reqwest::Client,
    artifact: &DriverArtifactDownload,
    writer: &mut (dyn tokio::io::AsyncWrite + Send + Unpin),
    maximum_ciphertext_bytes: u64,
) -> TransportResult<()> {
    if artifact.method != "GET"
        || artifact.ciphertext_size_bytes == 0
        || artifact.ciphertext_size_bytes > maximum_ciphertext_bytes
    {
        return Err(TransportError::Integrity);
    }
    let mut request = http.get(&artifact.url);
    for (name, value) in &artifact.headers {
        request = request.header(name, value);
    }
    let response = request
        .send()
        .await
        .map_err(|error| TransportError::Unavailable(error.to_string()))?;
    if !response.status().is_success() {
        return Err(TransportError::Unavailable(format!(
            "artifact download returned {}",
            response.status()
        )));
    }
    let mut stream = response.bytes_stream();
    let mut hasher = Sha256::new();
    let mut received = 0_u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| TransportError::Unavailable(error.to_string()))?;
        received = received
            .checked_add(chunk.len() as u64)
            .ok_or(TransportError::Overflow)?;
        if received > artifact.ciphertext_size_bytes {
            return Err(TransportError::Integrity);
        }
        hasher.update(&chunk);
        writer
            .write_all(&chunk)
            .await
            .map_err(|error| TransportError::Unavailable(error.to_string()))?;
    }
    if received != artifact.ciphertext_size_bytes
        || format!("sha256:{}", hex::encode(hasher.finalize())) != artifact.ciphertext_digest
    {
        return Err(TransportError::Integrity);
    }
    writer
        .flush()
        .await
        .map_err(|error| TransportError::Unavailable(error.to_string()))?;
    Ok(())
}

#[async_trait]
impl DriverControlPlane for HttpDriverControlPlane {
    async fn bootstrap(&self, authority: &DriverAuthority) -> TransportResult<DriverBootstrap> {
        authority.validate()?;
        let response = answered(
            self.client
                .driver_bootstrap(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                )
                .await,
        )
        .await?
        .into_inner();
        if response.run_id != authority.run_id
            || response.org_id != authority.org_id.as_str()
            || response.project_id != authority.project_id
            || response.allocation_lease_id != authority.allocation_lease_id
            || response.driver_lease_id != authority.driver_lease_id.as_str()
            || to_u64(response.fencing_token)? != authority.fencing_token
        {
            return Err(TransportError::StaleAuthority);
        }
        let driver_resources = worker_pool::resource_from_api(response.driver_resources)?;
        // Older Direct bootstraps omit this additive field, including runs
        // with accelerator requests. Direct retains its existing execution
        // route; absence confers no concrete device grant to Graph.
        let has_driver_accelerator_grant = response.driver_accelerator_devices.is_some();
        let driver_accelerator_devices = response
            .driver_accelerator_devices
            .unwrap_or_default()
            .into_iter()
            .map(runmat_server_client::execution::accelerator_device_from_api)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        if has_driver_accelerator_grant
            && !runmat_execution::resource::accelerator_devices_exactly_satisfy(
                &driver_accelerator_devices,
                &driver_resources.accelerators,
            )
        {
            return Err(TransportError::Integrity);
        }
        Ok(DriverBootstrap {
            project_revision: response.project_revision,
            endpoint_fingerprint: response.endpoint_fingerprint,
            run_key_envelope: base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(response.run_key_envelope)
                .map_err(|_| TransportError::Integrity)?,
            artifacts: response
                .artifacts
                .into_iter()
                .map(download_from_api)
                .collect::<TransportResult<_>>()?,
            checkpoint: response.checkpoint.map(download_from_api).transpose()?,
            cancellation_requested: response.cancellation_requested,
            driver_resources,
            driver_accelerator_devices,
            desired_worker_count: u32::try_from(response.desired_worker_count)
                .map_err(|_| TransportError::Overflow)?,
            worker_resources: worker_pool::resource_from_api(response.worker_resources)?,
        })
    }

    async fn record_usage(
        &self,
        authority: &DriverAuthority,
        source_sequence: u64,
    ) -> TransportResult<bool> {
        let response = answered(
            self.client
                .record_driver_usage(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::DriverUsageRequest {
                        source_sequence: to_i64(source_sequence)?,
                    },
                )
                .await,
        )
        .await?
        .into_inner();
        Ok(response.accepted)
    }

    async fn heartbeat(
        &self,
        authority: &DriverAuthority,
        ttl_seconds: u64,
    ) -> TransportResult<DriverHeartbeat> {
        let _one = self.one_renewal().await;
        let response = answered(
            self.client
                .driver_heartbeat(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::DriverHeartbeatRequest {
                        ttl_seconds: to_i64(ttl_seconds)?,
                        clock_start_receipts: None,
                        clock_start_reservations: None,
                        clock_end_demands: None,
                        clock_lookup_ids: None,
                        clock_observation_release_manifest: None,
                    },
                )
                .await,
        )
        .await?
        .into_inner();
        Ok(DriverHeartbeat {
            run_state: response.run_state,
            cancellation_requested: response.cancellation_requested,
            expires_at_millis: response.expires_at.timestamp_millis(),
        })
    }

    async fn clock_heartbeat(
        &self,
        authority: &DriverAuthority,
        ttl_seconds: u64,
        request: ClockDriverHeartbeatRequestV1,
    ) -> TransportResult<ClockDriverHeartbeatResponseV1> {
        // Two independent 128-item lookup/echo sources can yield 256 starts
        // and 256 ends. A single 4096-entry manifest is <=232 bytes/entry;
        // 128 KiB covers demand/ID arrays and JSON envelope punctuation.
        const MAX_CLOCK_RESPONSE_BYTES: usize = 4
            * MAX_CLOCK_HEARTBEAT_ITEMS
            * runmat_execution::security::MAX_CLOCK_OBSERVATION_WIRE_BYTES
            + runmat_execution::security::MAX_CLOCK_OBSERVATIONS_PER_NODE * 232
            + 128 * 1024;
        authority.validate()?;
        for count in [
            request.start_reservations.len(),
            request.start_receipts.len(),
            request.end_demands.len(),
            request.lookup_ids.len(),
        ] {
            bounded_clock(count)?;
        }
        if request.release_manifest.as_ref().is_some_and(|manifest| {
            manifest.entries.len() > runmat_execution::security::MAX_CLOCK_OBSERVATIONS_PER_NODE
        }) {
            return Err(TransportError::Overflow);
        }
        for start in &request.start_receipts {
            start
                .validate_shape()
                .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        }
        let body = clock_heartbeat_body(ttl_seconds, &request);
        let _one = self.one_renewal().await;
        let response = self
            .http
            .post(format!(
                "{}/v1/execution/drivers/{}/heartbeat",
                self.base_url, authority.driver_lease_id
            ))
            .query(&[("fencingToken", authority.fencing_token)])
            .header("x-runmat-driver-credential", &authority.credential)
            .header("content-type", "application/json")
            .body(
                serde_json::to_vec(&body)
                    .map_err(|error| TransportError::MalformedFrame(error.to_string()))?,
            )
            .send()
            .await
            .map_err(|error| TransportError::Unreachable(error.to_string()))?;
        if !response.status().is_success() {
            return Err(refused(response, "clock heartbeat returned").await);
        }
        let mut stream = response.bytes_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| TransportError::Unavailable(error.to_string()))?;
            if bytes
                .len()
                .checked_add(chunk.len())
                .is_none_or(|total| total > MAX_CLOCK_RESPONSE_BYTES)
            {
                return Err(TransportError::FrameTooLarge);
            }
            bytes.extend_from_slice(&chunk);
        }
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Wire {
            run_state: String,
            cancellation_requested: bool,
            expires_at: chrono::DateTime<chrono::Utc>,
            #[serde(default)]
            clock_starts: Vec<runmat_execution::security::NodeClockStartV1>,
            #[serde(default)]
            clock_ends: Vec<runmat_execution::security::NodeClockEndV1>,
            #[serde(default)]
            clock_pending_end_demands: Vec<WirePendingDemand>,
            #[serde(default)]
            clock_acknowledged_start_ids: Vec<String>,
            #[serde(default)]
            clock_acked_start_ids: Vec<String>,
            #[serde(default)]
            clock_reserved_start_ids: Vec<String>,
            #[serde(default)]
            clock_release_accepted: bool,
            #[serde(default)]
            clock_latest_accepted_release_manifest: Option<WireReleaseManifest>,
        }
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct WireReleaseManifest {
            checkpoint_sequence: u64,
            checkpoint_artifact_id: String,
            checkpoint_ciphertext_digest: String,
            driver_fence: u64,
            entries: Vec<WireReleaseEntry>,
        }
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct WireReleaseEntry {
            observation_id: String,
            start_receipt_digest: runmat_execution::Digest,
            end_receipt_digest: runmat_execution::Digest,
        }
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct WirePendingDemand {
            observation_id: String,
            start_receipt_digest: runmat_execution::Digest,
            demand_challenge: String,
        }
        let wire: Wire = serde_json::from_slice(&bytes)
            .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        let acked = if wire.clock_acked_start_ids.is_empty() {
            wire.clock_acknowledged_start_ids
        } else {
            wire.clock_acked_start_ids
        };
        for count in [
            wire.clock_starts.len(),
            wire.clock_ends.len(),
            wire.clock_pending_end_demands.len(),
            acked.len(),
            wire.clock_reserved_start_ids.len(),
        ] {
            if count > 2 * MAX_CLOCK_HEARTBEAT_ITEMS {
                return Err(TransportError::Overflow);
            }
        }
        if wire
            .clock_latest_accepted_release_manifest
            .as_ref()
            .is_some_and(|manifest| {
                manifest.entries.len() > runmat_execution::security::MAX_CLOCK_OBSERVATIONS_PER_NODE
            })
        {
            return Err(TransportError::Overflow);
        }
        for value in &wire.clock_starts {
            value
                .validate_shape()
                .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        }
        for value in &wire.clock_ends {
            value
                .validate_shape()
                .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        }
        Ok(ClockDriverHeartbeatResponseV1 {
            run: DriverHeartbeat {
                run_state: wire.run_state,
                cancellation_requested: wire.cancellation_requested,
                expires_at_millis: wire.expires_at.timestamp_millis(),
            },
            reserved_start_ids: wire
                .clock_reserved_start_ids
                .iter()
                .map(|value| decode_clock_id(value))
                .collect::<TransportResult<_>>()?,
            acked_start_ids: acked
                .iter()
                .map(|value| decode_clock_id(value))
                .collect::<TransportResult<_>>()?,
            starts: wire.clock_starts,
            ends: wire.clock_ends,
            pending_end_demands: wire
                .clock_pending_end_demands
                .into_iter()
                .map(|demand| {
                    Ok(super::ClockEndDemandV1 {
                        observation_id: decode_clock_id(&demand.observation_id)?,
                        start_receipt_digest: demand.start_receipt_digest,
                        demand_challenge: decode_clock_id(&demand.demand_challenge)?,
                    })
                })
                .collect::<TransportResult<_>>()?,
            release_accepted: wire.clock_release_accepted,
            latest_accepted_release_manifest: wire
                .clock_latest_accepted_release_manifest
                .map(|manifest| {
                    Ok(super::ClockObservationReleaseManifestV1 {
                        checkpoint_sequence: manifest.checkpoint_sequence,
                        checkpoint_artifact_id: manifest.checkpoint_artifact_id,
                        checkpoint_ciphertext_digest: manifest.checkpoint_ciphertext_digest,
                        driver_fence: manifest.driver_fence,
                        entries: manifest
                            .entries
                            .into_iter()
                            .map(|entry| {
                                Ok(super::ClockObservationReleaseEntryV1 {
                                    observation_id: decode_clock_id(&entry.observation_id)?,
                                    start_receipt_digest: entry.start_receipt_digest,
                                    end_receipt_digest: entry.end_receipt_digest,
                                })
                            })
                            .collect::<TransportResult<_>>()?,
                    })
                })
                .transpose()?,
        })
    }

    async fn download(&self, artifact: &DriverArtifactDownload) -> TransportResult<Vec<u8>> {
        if artifact.method != "GET" {
            return Err(TransportError::Integrity);
        }
        let mut request = self.http.get(&artifact.url);
        for (name, value) in &artifact.headers {
            request = request.header(name, value);
        }
        let response = request
            .send()
            .await
            .map_err(|error| TransportError::Unreachable(error.to_string()))?;
        if !response.status().is_success() {
            return Err(TransportError::Unavailable(format!(
                "artifact download returned {}",
                response.status()
            )));
        }
        let bytes = response
            .bytes()
            .await
            .map_err(|error| TransportError::Unavailable(error.to_string()))?
            .to_vec();
        crate::transfer::verify_ciphertext(
            &crate::transfer::OpaqueObject {
                ciphertext_digest: artifact.ciphertext_digest.clone(),
                ciphertext_size_bytes: artifact.ciphertext_size_bytes,
            },
            &bytes,
        )?;
        Ok(bytes)
    }

    async fn execution_artifact(
        &self,
        authority: &DriverAuthority,
        artifact_id: &str,
    ) -> TransportResult<DriverArtifactDownload> {
        authority.validate()?;
        if artifact_id.is_empty()
            || artifact_id.len() > 128
            || !artifact_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(TransportError::Integrity);
        }
        let response = self
            .http
            .get(format!(
                "{}/v1/execution/drivers/{}/artifacts/{}",
                self.base_url, authority.driver_lease_id, artifact_id
            ))
            .query(&[("fencingToken", authority.fencing_token)])
            .header("x-runmat-driver-credential", &authority.credential)
            .send()
            .await
            .map_err(|error| TransportError::Unreachable(error.to_string()))?;
        if !response.status().is_success() {
            return Err(refused(response, "execution artifact authorization returned").await);
        }
        let artifact = response
            .json::<types::DriverArtifactDownloadResponse>()
            .await
            .map_err(|_| TransportError::Integrity)?;
        download_from_api(artifact)
    }

    async fn download_to(
        &self,
        artifact: &DriverArtifactDownload,
        writer: &mut (dyn tokio::io::AsyncWrite + Send + Unpin),
        maximum_ciphertext_bytes: u64,
    ) -> TransportResult<()> {
        download_signed_artifact_to(&self.http, artifact, writer, maximum_ciphertext_bytes).await
    }

    async fn store_artifact(
        &self,
        authority: &DriverAuthority,
        artifact: StoreDriverArtifact<'_>,
    ) -> TransportResult<StoredDriverArtifact> {
        let (checkpoint_sequence, recovery_disposition) = match artifact.checkpoint {
            Some((sequence, disposition)) => (
                Some(to_i64(sequence)?),
                Some(match disposition {
                    CheckpointDisposition::ResumeSafe => {
                        types::CheckpointRecoveryDispositionRequest::ResumeSafe
                    }
                    CheckpointDisposition::Indeterminate => {
                        types::CheckpointRecoveryDispositionRequest::Indeterminate
                    }
                }),
            ),
            None => (None, None),
        };
        let size = artifact.ciphertext.len() as u64;
        let response = stored(
            self.client
                .store_artifact(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::StoreDriverArtifactRequest {
                        checkpoint_sequence,
                        ciphertext: base64::engine::general_purpose::URL_SAFE_NO_PAD
                            .encode(artifact.ciphertext),
                        ciphertext_digest: artifact.ciphertext_digest,
                        kind: match artifact.kind {
                            DriverArtifactKind::Result => types::DriverArtifactKindRequest::Result,
                            DriverArtifactKind::Checkpoint => {
                                types::DriverArtifactKindRequest::Checkpoint
                            }
                            DriverArtifactKind::Diagnostic => {
                                types::DriverArtifactKindRequest::Diagnostic
                            }
                        },
                        media_type: artifact.media_type,
                        recovery_disposition,
                        retain_for_seconds: to_i64(artifact.retain_for_seconds)?,
                    },
                )
                .await,
            size,
        )
        .await?
        .into_inner();
        Ok(StoredDriverArtifact {
            artifact_id: response.artifact_id,
            kind: response.kind,
            ciphertext_size_bytes: to_u64(response.ciphertext_size_bytes)?,
        })
    }

    async fn transition(
        &self,
        authority: &DriverAuthority,
        transition: DriverRunTransition,
    ) -> TransportResult<()> {
        answered(
            self.client
                .driver_transition(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::DriverTransitionRequest {
                        diagnostic_artifact_id: transition.diagnostic_artifact_id,
                        reason_code: transition.reason_code,
                        result_artifact_id: transition.result_artifact_id,
                        target: match transition.target {
                            DriverRunTarget::Running => {
                                types::DriverTransitionTargetRequest::Running
                            }
                            DriverRunTarget::Succeeded => {
                                types::DriverTransitionTargetRequest::Succeeded
                            }
                            DriverRunTarget::Failed => types::DriverTransitionTargetRequest::Failed,
                            DriverRunTarget::Cancelled => {
                                types::DriverTransitionTargetRequest::Cancelled
                            }
                            DriverRunTarget::Indeterminate => {
                                types::DriverTransitionTargetRequest::Indeterminate
                            }
                        },
                    },
                )
                .await,
        )
        .await?;
        Ok(())
    }

    async fn resize_workers(
        &self,
        authority: &DriverAuthority,
        expected_generation: u64,
        desired_workers: u32,
        resources: ResourceRequest,
    ) -> TransportResult<DriverWorkerPool> {
        let response = resized(
            self.client
                .resize_driver_workers(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::ResizeDriverWorkersRequest {
                        expected_generation: to_i64(expected_generation)?,
                        desired_workers: i32::try_from(desired_workers)
                            .map_err(|_| TransportError::Overflow)?,
                        resources: worker_pool::resource_to_api(resources)?,
                    },
                )
                .await,
        )
        .await?
        .into_inner();
        worker_pool::from_api(response)
    }

    async fn list_workers(&self, authority: &DriverAuthority) -> TransportResult<DriverWorkerPool> {
        let response = answered(
            self.client
                .list_driver_workers(
                    authority.driver_lease_id.as_str(),
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                )
                .await,
        )
        .await?
        .into_inner();
        worker_pool::from_api(response)
    }

    async fn worker_retirement(
        &self,
        authority: &DriverAuthority,
        original: &WorkerRetirementLookup,
    ) -> TransportResult<Option<runmat_execution::security::WorkerTreeRetirementEvidenceV1>> {
        authority.validate()?;
        if original.run_id != authority.run_id
            || original.allocation_lease_id.is_empty()
            || original.allocation_fencing_token == 0
            || original.driver_fencing_token == 0
        {
            return Err(TransportError::StaleAuthority);
        }
        let mut url = reqwest::Url::parse(&self.base_url)
            .map_err(|error| TransportError::Unavailable(error.to_string()))?;
        url.path_segments_mut()
            .map_err(|_| {
                TransportError::Unavailable("driver server URL cannot hold path segments".into())
            })?
            .extend([
                "v1",
                "execution",
                "drivers",
                authority.driver_lease_id.as_str(),
                "workers",
                &original.allocation_lease_id,
                "retirement",
            ]);
        let response = self
            .http
            .get(url)
            .header("X-RunMat-Driver-Credential", &authority.credential)
            .query(&[
                ("fencingToken", authority.fencing_token.to_string()),
                (
                    "originalAllocationFencingToken",
                    original.allocation_fencing_token.to_string(),
                ),
                (
                    "originalDriverFencingToken",
                    original.driver_fencing_token.to_string(),
                ),
            ])
            .send()
            .await
            .map_err(|error| TransportError::Unreachable(error.to_string()))?;
        if !response.status().is_success() {
            return Err(refused(response, "worker retirement retrieval status").await);
        }
        // The response wraps one bounded certificate as {"evidence": ...}.
        // 64 bytes cover that fixed JSON envelope without excluding a
        // certificate at the exact shared wire limit.
        const MAX_RETIREMENT_RESPONSE_BYTES: usize =
            runmat_execution::security::MAX_RETIREMENT_WIRE_BYTES + 64;
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RETIREMENT_RESPONSE_BYTES as u64)
        {
            return Err(TransportError::MalformedFrame(
                "worker retirement response exceeds bound".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(16 * 1024);
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| TransportError::Unavailable(error.to_string()))?;
            if chunk.len() > MAX_RETIREMENT_RESPONSE_BYTES - bytes.len() {
                return Err(TransportError::MalformedFrame(
                    "worker retirement response exceeds bound".into(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct WireEvidence {
            schema_version: u16,
            org_id: String,
            cluster_id: String,
            node_id: String,
            run_id: String,
            allocation_lease_id: String,
            allocation_fencing_token: u64,
            driver_fencing_token: u64,
            process_id: u32,
            process_launch_nonce: String,
            retired_at_unix_millis: u64,
            clock_domain_nonce: String,
            retired_monotonic_ticks: u64,
            ticks_per_second: u64,
            encrypted_attempt_receipts: Vec<String>,
            identity_public_key: String,
            identity_fingerprint: String,
            signature: String,
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Response {
            evidence: Option<WireEvidence>,
        }
        let value: Response = serde_json::from_slice(&bytes)
            .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
        let evidence = value
            .evidence
            .map(|wire| {
                let decode = |value: &str| {
                    base64::engine::general_purpose::URL_SAFE_NO_PAD
                        .decode(value)
                        .map_err(|error| TransportError::MalformedFrame(error.to_string()))
                };
                let process_launch_nonce: [u8; 16] = decode(&wire.process_launch_nonce)?
                    .try_into()
                    .map_err(|_| {
                        TransportError::MalformedFrame("invalid retirement launch nonce".into())
                    })?;
                Ok::<_, TransportError>(
                    runmat_execution::security::WorkerTreeRetirementEvidenceV1 {
                        schema_version: wire.schema_version,
                        org_id: wire.org_id,
                        cluster_id: wire.cluster_id,
                        node_id: wire.node_id,
                        run_id: wire.run_id,
                        allocation_lease_id: wire.allocation_lease_id,
                        allocation_fencing_token: wire.allocation_fencing_token,
                        driver_fencing_token: wire.driver_fencing_token,
                        process_id: wire.process_id,
                        process_launch_nonce,
                        retired_at_unix_millis: wire.retired_at_unix_millis,
                        clock_domain_nonce: decode(&wire.clock_domain_nonce)?.try_into().map_err(
                            |_| {
                                TransportError::MalformedFrame(
                                    "invalid retirement clock nonce".into(),
                                )
                            },
                        )?,
                        retired_monotonic_ticks: wire.retired_monotonic_ticks,
                        ticks_per_second: wire.ticks_per_second,
                        encrypted_attempt_receipts: wire.encrypted_attempt_receipts,
                        identity_public_key: decode(&wire.identity_public_key)?,
                        identity_fingerprint: wire.identity_fingerprint,
                        signature: decode(&wire.signature)?,
                    },
                )
            })
            .transpose()?;
        if let Some(evidence) = &evidence {
            evidence
                .validate_shape()
                .map_err(|error| TransportError::MalformedFrame(error.to_string()))?;
            if evidence.run_id != original.run_id
                || evidence.allocation_lease_id != original.allocation_lease_id
                || evidence.allocation_fencing_token != original.allocation_fencing_token
                || evidence.driver_fencing_token != original.driver_fencing_token
            {
                return Err(TransportError::StaleAuthority);
            }
        }
        Ok(evidence)
    }

    async fn authorize_worker(
        &self,
        authority: &DriverAuthority,
        allocation_lease_id: &str,
        endpoint_fingerprint: &str,
        run_key_envelope: &[u8],
        ready_v1: bool,
    ) -> TransportResult<()> {
        answered(
            self.client
                .authorize_driver_worker(
                    authority.driver_lease_id.as_str(),
                    allocation_lease_id,
                    to_i64(authority.fencing_token)?,
                    &authority.credential,
                    &types::AuthorizeDriverWorkerRequest {
                        endpoint_fingerprint: endpoint_fingerprint.to_string(),
                        run_key_envelope: base64::engine::general_purpose::URL_SAFE_NO_PAD
                            .encode(run_key_envelope),
                        // An older Server rejects unknown request fields. The
                        // NodeAgent forwards an explicit support bit from a new
                        // Server's driver bootstrap; otherwise omit the field.
                        ready_v1: ready_v1.then_some(true),
                    },
                )
                .await,
        )
        .await?;
        Ok(())
    }
}

fn download_from_api(
    value: types::DriverArtifactDownloadResponse,
) -> TransportResult<DriverArtifactDownload> {
    Ok(DriverArtifactDownload {
        artifact_id: value.artifact_id,
        kind: value.kind,
        ciphertext_digest: value.ciphertext_digest,
        ciphertext_size_bytes: to_u64(value.ciphertext_size_bytes)?,
        media_type: value.media_type,
        method: value.method,
        url: value.url,
        headers: value.headers.into_iter().collect(),
    })
}

fn to_i64(value: u64) -> TransportResult<i64> {
    i64::try_from(value).map_err(|_| TransportError::Overflow)
}

fn to_u64(value: i64) -> TransportResult<u64> {
    u64::try_from(value).map_err(|_| TransportError::Overflow)
}

/// The answer to a request about an artifact of `size` bytes.
async fn stored<T, E: serde::Serialize + std::fmt::Debug>(
    answer: Result<T, public_api::Error<E>>,
    size: u64,
) -> TransportResult<T> {
    match answer {
        Err(error) if error.status() == Some(reqwest::StatusCode::PAYLOAD_TOO_LARGE) => {
            Err(TransportError::DataTooLarge(size))
        }
        answer => answered(answer).await,
    }
}

/// The server refuses workers for lack of a machine with the same status as a stale lease.
async fn resized<T, E: serde::Serialize + std::fmt::Debug>(
    answer: Result<T, public_api::Error<E>>,
) -> TransportResult<T> {
    if let Err(error) = &answer {
        let text = format!("{error:?}");
        if text.contains("execution.request_exceeds_nodes") {
            return Err(TransportError::TooLarge);
        }
        if text.contains("execution.no_eligible_node") {
            return Err(TransportError::NoFreeMachine);
        }
    }
    answered(answer).await
}

async fn answered<T, E: serde::Serialize + std::fmt::Debug>(
    answer: Result<T, public_api::Error<E>>,
) -> TransportResult<T> {
    let error = match answer {
        Ok(answer) => return Ok(answer),
        Err(error) => error,
    };
    if error
        .status()
        .is_some_and(|status| matches!(status.as_u16(), 401 | 403 | 404 | 409))
    {
        return Err(TransportError::StaleAuthority);
    }
    if matches!(error, public_api::Error::CommunicationError(_)) {
        return Err(TransportError::Unreachable(error.to_string()));
    }
    let Some(status) = error.status() else {
        return Err(TransportError::Unavailable(error.to_string()));
    };
    let code = match error {
        public_api::Error::ErrorResponse(answer) => serde_json::to_value(answer.into_inner())
            .ok()
            .and_then(|body| error_code(&body)),
        // The interface doesn't name this status for the request.
        public_api::Error::UnexpectedResponse(answer) => sent_code(answer).await,
        _ => None,
    };
    Err(no_success(status, "the server answered", code))
}

/// The refusal of a request that is sent without the generated client.
async fn refused(response: reqwest::Response, what: &str) -> TransportError {
    no_success(response.status(), what, sent_code(response).await)
}

/// The code in the body of a refusal. A proxy before the server sends pages without one.
async fn sent_code(response: reqwest::Response) -> Option<String> {
    const MAX_REFUSAL_BYTES: usize = 16 * 1024;
    const PATIENCE: Duration = Duration::from_secs(5);
    let read = async {
        let mut stream = response.bytes_stream();
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.ok()?;
            if chunk.len() > MAX_REFUSAL_BYTES - bytes.len() {
                return None;
            }
            bytes.extend_from_slice(&chunk);
        }
        error_code(&serde_json::from_slice(&bytes).ok()?)
    };
    tokio::time::timeout(PATIENCE, read).await.ok().flatten()
}

/// Only the code goes on. The sentence beside it can name what must not get into a log.
fn error_code(body: &serde_json::Value) -> Option<String> {
    let code = body.get("error")?.get("code")?.as_str()?;
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-');
    ((1..=64).contains(&code.len()) && code.bytes().all(plain)).then(|| code.to_owned())
}

/// These states come from what stands before the server while it is away or busy.
fn no_success(status: reqwest::StatusCode, what: &str, code: Option<String>) -> TransportError {
    let code = code.map_or_else(String::new, |code| format!(" ({code})"));
    let text = format!("{what} {status}{code}");
    if matches!(status.as_u16(), 429 | 502 | 503 | 504) {
        TransportError::Unreachable(text)
    } else {
        TransportError::Unavailable(text)
    }
}

#[cfg(test)]
mod streamed_download_tests {
    use std::time::Duration;

    use sha2::{Digest as _, Sha256};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::TcpListener;

    use super::{DriverArtifactDownload, SignedArtifactDownloader};
    use crate::TransportError;

    fn descriptor(url: String, size: u64, digest: &str) -> DriverArtifactDownload {
        DriverArtifactDownload {
            artifact_id: "signed-object".into(),
            kind: "program".into(),
            ciphertext_digest: digest.into(),
            ciphertext_size_bytes: size,
            media_type: "application/octet-stream".into(),
            method: "GET".into(),
            url,
            headers: Default::default(),
        }
    }

    async fn serve_once(listener: TcpListener, body: &'static [u8]) {
        let (mut stream, _) = listener.accept().await.expect("loopback request");
        let mut request = Vec::new();
        let mut buffer = [0_u8; 1024];
        while !request.ends_with(b"\r\n\r\n") {
            let count = stream.read(&mut buffer).await.expect("request read");
            assert!(count > 0 && request.len() + count < 16 * 1024);
            request.extend_from_slice(&buffer[..count]);
            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        assert!(request.starts_with(b"GET "));
        stream
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .as_bytes(),
            )
            .await
            .expect("response header");
        stream.write_all(body).await.expect("response body");
        stream.shutdown().await.expect("response close");
    }

    #[tokio::test]
    async fn signed_stream_checks_exact_size_and_digest_before_caller_publication() {
        let cases: [(&str, &'static [u8], u64, bool); 4] = [
            ("valid", b"sealed", 6, true),
            ("truncated", b"seal", 6, false),
            ("overrun", b"sealed!", 6, false),
            ("wrong_digest", b"sealed", 6, false),
        ];
        for (name, body, declared_size, succeeds) in cases {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("loopback listener");
            let url = format!("http://{}/signed", listener.local_addr().expect("address"));
            let mut server = tokio::spawn(serve_once(listener, body));
            let digest = if name == "wrong_digest" {
                format!("sha256:{}", hex::encode(Sha256::digest(b"different")))
            } else {
                format!("sha256:{}", hex::encode(Sha256::digest(b"sealed")))
            };
            let artifact = descriptor(url, declared_size, &digest);
            let (mut writer, mut reader) = tokio::io::duplex(128);
            let result = match tokio::time::timeout(
                Duration::from_secs(5),
                SignedArtifactDownloader::new().download_to(&artifact, &mut writer, 32),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => {
                    server.abort();
                    let _ = server.await;
                    panic!("{name}: signed download timed out");
                }
            };
            drop(writer);
            match tokio::time::timeout(Duration::from_secs(5), &mut server).await {
                Ok(result) => result.expect("loopback server task"),
                Err(_) => {
                    server.abort();
                    let _ = server.await;
                    panic!("{name}: loopback server did not retire");
                }
            }
            let mut staged = Vec::new();
            tokio::time::timeout(Duration::from_secs(5), reader.read_to_end(&mut staged))
                .await
                .expect("staged read timeout")
                .expect("staged bytes");
            if succeeds {
                assert_eq!(result, Ok(()), "{name}");
                assert_eq!(staged, body, "{name}");
            } else {
                assert_eq!(result, Err(TransportError::Integrity), "{name}");
                if name == "overrun" {
                    assert!(
                        staged.len() <= declared_size as usize,
                        "overrun must not write bytes past the declared bound"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn signed_stream_rejects_bound_before_any_http_request() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback listener");
        let url = format!("http://{}/signed", listener.local_addr().expect("address"));
        let artifact = descriptor(
            url,
            7,
            &format!("sha256:{}", hex::encode(Sha256::digest(b"sealed"))),
        );
        let (mut writer, _reader) = tokio::io::duplex(128);
        assert_eq!(
            SignedArtifactDownloader::new()
                .download_to(&artifact, &mut writer, 6)
                .await,
            Err(TransportError::Integrity)
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(50), listener.accept())
                .await
                .is_err()
        );
    }
}

#[cfg(test)]
mod clock_heartbeat_tests {
    use runmat_execution::security::{NodeClockOwnerV1, NodeClockStartV1};
    use runmat_execution::Digest;

    use super::super::{
        ClockEndDemandV1, ClockObservationReleaseEntryV1, ClockObservationReleaseManifestV1,
    };
    use super::*;

    /// The generated types refuse a body that the published interface does not describe.
    #[test]
    fn the_clock_heartbeat_is_the_one_the_interface_describes() {
        let digest = Digest::sha256(b"receipt");
        let owner = NodeClockOwnerV1 {
            org_id: "org".into(),
            cluster_id: "cluster".into(),
            node_id: "node".into(),
            run_id: "run".into(),
            driver_allocation_lease_id: "allocation".into(),
            driver_allocation_fence: 1,
            driver_process_launch_nonce: [1; 16],
            observation_id: [2; 16],
            clock_domain_nonce: [3; 16],
            ticks_per_second: 1_000,
            identity_public_key: vec![4; 32],
            identity_fingerprint: "fingerprint".into(),
        };
        let body = clock_heartbeat_body(
            180,
            &ClockDriverHeartbeatRequestV1 {
                start_reservations: vec![[2; 16], [5; 16]],
                start_receipts: vec![NodeClockStartV1 {
                    schema_version: 1,
                    owner,
                    started_monotonic_ticks: 7,
                    signature: vec![6; 64],
                }],
                end_demands: vec![ClockEndDemandV1 {
                    observation_id: [2; 16],
                    start_receipt_digest: digest,
                    demand_challenge: [8; 16],
                }],
                lookup_ids: vec![[2; 16]],
                release_manifest: Some(ClockObservationReleaseManifestV1 {
                    checkpoint_sequence: 1,
                    checkpoint_artifact_id: "artifact".into(),
                    checkpoint_ciphertext_digest: digest.to_string(),
                    driver_fence: 1,
                    entries: vec![ClockObservationReleaseEntryV1 {
                        observation_id: [2; 16],
                        start_receipt_digest: digest,
                        end_receipt_digest: digest,
                    }],
                }),
            },
        );
        let described: types::DriverHeartbeatRequest = serde_json::from_value(body).unwrap();
        let reserved = described.clock_start_reservations.unwrap();
        assert_eq!(
            reserved
                .iter()
                .map(|reservation| reservation.observation_id.clone())
                .collect::<Vec<_>>(),
            [encode_clock_id(&[2; 16]), encode_clock_id(&[5; 16])]
        );
    }
}

#[cfg(test)]
mod refusal_tests {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use super::*;

    /// A server that answers one request with `status` and `body`.
    async fn server(status: &str, body: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let answer = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            let length = |head: &str| {
                head.to_ascii_lowercase()
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
                    .unwrap_or(0_usize)
            };
            loop {
                let count = stream.read(&mut buffer).await.unwrap();
                request.extend_from_slice(&buffer[..count]);
                let text = String::from_utf8_lossy(&request).into_owned();
                let whole = text
                    .split_once("\r\n\r\n")
                    .is_some_and(|(head, body)| body.len() >= length(head));
                if count == 0 || whole {
                    break;
                }
            }
            stream.write_all(answer.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        });
        address
    }

    fn body(code: &str) -> String {
        format!(r#"{{"error":{{"code":"{code}","message":"secret sentence"}}}}"#)
    }

    fn authority(server_url: &str) -> DriverAuthority {
        DriverAuthority {
            server_url: server_url.into(),
            run_id: "run-1".into(),
            org_id: "org_00000000000000000000000000000001".parse().unwrap(),
            project_id: "project-1".into(),
            allocation_lease_id: "allocation-1".into(),
            driver_lease_id: DRIVER_LEASE.parse().unwrap(),
            fencing_token: 1,
            credential: "driver-secret".into(),
        }
    }

    const DRIVER_LEASE: &str = "drv_00000000000000000000000000000001";

    async fn usage(status: &str, body: &str) -> TransportError {
        let url = server(status, body).await;
        let control = HttpDriverControlPlane::new(&url).unwrap();
        control.record_usage(&authority(&url), 1).await.unwrap_err()
    }

    #[tokio::test]
    async fn a_refusal_names_the_code_of_the_server_but_not_its_sentence() {
        // The interface names 400 for this request, but neither 422 nor 500.
        for status in [
            "400 Bad Request",
            "422 Unprocessable Entity",
            "500 Internal Server Error",
        ] {
            assert_eq!(
                usage(status, &body("execution.sequence_gap")).await,
                TransportError::Unavailable(format!(
                    "the server answered {status} (execution.sequence_gap)"
                ))
            );
        }
        // The state alone decides whether the request is sent again.
        assert_eq!(
            usage("503 Service Unavailable", &body("server.busy")).await,
            TransportError::Unreachable(
                "the server answered 503 Service Unavailable (server.busy)".into()
            )
        );
        for status in [
            "401 Unauthorized",
            "403 Forbidden",
            "404 Not Found",
            "409 Conflict",
        ] {
            let error = usage(status, &body("execution.fenced")).await;
            assert_eq!(error, TransportError::StaleAuthority);
        }
    }

    #[tokio::test]
    async fn a_refusal_without_a_usable_code_names_the_state() {
        let long = "x".repeat(65);
        let large = format!("{}{}", " ".repeat(16 * 1024), body("too.far"));
        for body in [
            "<html>secret</html>".to_owned(),
            String::new(),
            body("secret sentence"),
            body(&long),
            body(""),
            large,
        ] {
            assert_eq!(
                usage("500 Internal Server Error", &body).await,
                TransportError::Unavailable("the server answered 500 Internal Server Error".into()),
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn a_request_without_the_generated_client_names_the_code_as_well() {
        let url = server("500 Internal Server Error", &body("artifact.unavailable")).await;
        let control = HttpDriverControlPlane::new(&url).unwrap();
        let error = control
            .execution_artifact(&authority(&url), "artifact-1")
            .await
            .unwrap_err();
        assert_eq!(
            error,
            TransportError::Unavailable(
                "execution artifact authorization returned 500 Internal Server Error (artifact.unavailable)".into()
            )
        );
    }

    #[tokio::test]
    async fn an_object_that_is_too_large_is_not_sent_again_and_its_size_is_named() {
        let answer = |status| {
            let answer = public_api::ResponseValue::new((), status, Default::default());
            stored::<(), ()>(Err(public_api::Error::ErrorResponse(answer)), 21_400_000)
        };
        assert_eq!(
            answer(reqwest::StatusCode::PAYLOAD_TOO_LARGE)
                .await
                .unwrap_err()
                .to_string(),
            "The run had to store 21.4 MB in one piece, which is more than the server accepts, so it was ended. Save or return less data."
        );
        assert!(matches!(
            answer(reqwest::StatusCode::BAD_GATEWAY).await,
            Err(TransportError::Unreachable(_))
        ));
    }
}

#[cfg(test)]
mod resize_error_tests {
    use super::*;

    #[tokio::test]
    async fn a_missing_machine_is_no_stale_lease() {
        let answer = |code: &str| {
            let body = serde_json::json!({"error": {"code": code, "message": "x"}});
            resized::<(), _>(Err(public_api::Error::ErrorResponse(
                public_api::ResponseValue::new(
                    body,
                    reqwest::StatusCode::CONFLICT,
                    Default::default(),
                ),
            )))
        };
        assert!(matches!(
            answer("execution.no_eligible_node").await,
            Err(TransportError::NoFreeMachine)
        ));
        assert!(matches!(
            answer("execution.request_exceeds_nodes").await,
            Err(TransportError::TooLarge)
        ));
        assert!(matches!(
            answer("execution.stale_fence").await,
            Err(TransportError::StaleAuthority)
        ));
    }
}
