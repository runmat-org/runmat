//! Requests of a driver that outlast an outage of the server.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use super::driver_contract::*;
use super::worker_pool::DriverWorkerPool;
use super::{ClockDriverHeartbeatRequestV1, ClockDriverHeartbeatResponseV1, ResourceRequest};
use crate::{TransportError, TransportResult};

const FIRST_PAUSE: Duration = Duration::from_secs(1);
const LONGEST_PAUSE: Duration = Duration::from_secs(15);
/// A request without an answer after this time counts as one that did not arrive.
const ANSWER_WITHIN: Duration = Duration::from_secs(60);
/// The slowest connection on which a result is still stored.
const SLOWEST_BYTES_PER_SECOND: u64 = 250_000;

/// Repeats a request while no answer comes from the server, so that an outage does not end the
/// run. Any answer is passed on, a refusal as well. The node agent ends the process when its
/// allocation is over.
///
/// The renewal of the lease and the report of use have their own rhythm and are sent once.
pub struct PatientControl(pub Arc<dyn DriverControlPlane>);

async fn while_unreachable<T, F, Fut>(bytes: u64, mut request: F) -> TransportResult<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = TransportResult<T>>,
{
    let limit = ANSWER_WITHIN + Duration::from_secs(bytes / SLOWEST_BYTES_PER_SECOND);
    let mut pause = FIRST_PAUSE;
    loop {
        let error = match tokio::time::timeout(limit, request()).await {
            Ok(Err(TransportError::Unreachable(error))) => error,
            Ok(answer) => return answer,
            Err(_) => format!("no answer within {} s", limit.as_secs()),
        };
        if pause == FIRST_PAUSE {
            eprintln!("the server cannot be reached, trying again: {error}");
        }
        tokio::time::sleep(pause).await;
        pause = (pause * 2).min(LONGEST_PAUSE);
    }
}

#[async_trait]
impl DriverControlPlane for PatientControl {
    async fn bootstrap(&self, authority: &DriverAuthority) -> TransportResult<DriverBootstrap> {
        while_unreachable(0, || self.0.bootstrap(authority)).await
    }

    async fn heartbeat(
        &self,
        authority: &DriverAuthority,
        ttl_seconds: u64,
    ) -> TransportResult<DriverHeartbeat> {
        self.0.heartbeat(authority, ttl_seconds).await
    }

    async fn clock_heartbeat(
        &self,
        authority: &DriverAuthority,
        ttl_seconds: u64,
        request: ClockDriverHeartbeatRequestV1,
    ) -> TransportResult<ClockDriverHeartbeatResponseV1> {
        while_unreachable(0, || {
            self.0
                .clock_heartbeat(authority, ttl_seconds, request.clone())
        })
        .await
    }

    async fn record_usage(
        &self,
        authority: &DriverAuthority,
        source_sequence: u64,
    ) -> TransportResult<bool> {
        self.0.record_usage(authority, source_sequence).await
    }

    async fn download(&self, artifact: &DriverArtifactDownload) -> TransportResult<Vec<u8>> {
        while_unreachable(artifact.ciphertext_size_bytes, || self.0.download(artifact)).await
    }

    async fn execution_artifact(
        &self,
        authority: &DriverAuthority,
        artifact_id: &str,
    ) -> TransportResult<DriverArtifactDownload> {
        while_unreachable(0, || self.0.execution_artifact(authority, artifact_id)).await
    }

    /// Sent once: the writer may have received a part of the artifact already.
    async fn download_to(
        &self,
        artifact: &DriverArtifactDownload,
        writer: &mut (dyn tokio::io::AsyncWrite + Send + Unpin),
        maximum_ciphertext_bytes: u64,
    ) -> TransportResult<()> {
        self.0
            .download_to(artifact, writer, maximum_ciphertext_bytes)
            .await
    }

    async fn store_artifact(
        &self,
        authority: &DriverAuthority,
        artifact: StoreDriverArtifact<'_>,
    ) -> TransportResult<StoredDriverArtifact> {
        while_unreachable(artifact.ciphertext.len() as u64, || {
            self.0.store_artifact(authority, artifact.clone())
        })
        .await
    }

    async fn transition(
        &self,
        authority: &DriverAuthority,
        transition: DriverRunTransition,
    ) -> TransportResult<()> {
        while_unreachable(0, || self.0.transition(authority, transition.clone())).await
    }

    async fn resize_workers(
        &self,
        authority: &DriverAuthority,
        expected_generation: u64,
        desired_workers: u32,
        resources: ResourceRequest,
    ) -> TransportResult<DriverWorkerPool> {
        while_unreachable(0, || {
            self.0.resize_workers(
                authority,
                expected_generation,
                desired_workers,
                resources.clone(),
            )
        })
        .await
    }

    async fn list_workers(&self, authority: &DriverAuthority) -> TransportResult<DriverWorkerPool> {
        while_unreachable(0, || self.0.list_workers(authority)).await
    }

    async fn worker_retirement(
        &self,
        authority: &DriverAuthority,
        original: &WorkerRetirementLookup,
    ) -> TransportResult<Option<runmat_execution::security::WorkerTreeRetirementEvidenceV1>> {
        while_unreachable(0, || self.0.worker_retirement(authority, original)).await
    }

    async fn authorize_worker(
        &self,
        authority: &DriverAuthority,
        allocation_lease_id: &str,
        endpoint_fingerprint: &str,
        run_key_envelope: &[u8],
        ready_v1: bool,
    ) -> TransportResult<()> {
        while_unreachable(0, || {
            self.0.authorize_worker(
                authority,
                allocation_lease_id,
                endpoint_fingerprint,
                run_key_envelope,
                ready_v1,
            )
        })
        .await
    }
}
