use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use runmat_execution::Digest;
use runmat_execution_runner::{AttemptRequest, WorkerSpec};
use runmat_execution_transport_native::frame::FrameLimits;

use super::quic_channel::RESPONSE_TIMEOUT;
use super::resumable_route::{
    connect_failure, connect_relay, ConnectFailure, FrameLink, PositionSession, ResumableRoute,
    RouteConnector, RouteLimits, RouteSide,
};
use super::{
    QuicRemoteWorkerChannel, RemoteAttempt, RemoteBundleReceipt, RemoteObjectReceipt,
    RemoteValueReceipt, RemoteWorkerChannel, RemoteWorkerChannelConfig,
};
use crate::{NativeExecutionError, NativeExecutionResult};

/// Allocation-scoped worker channel over the Server's opaque WebSocket relay.
///
/// The application protocol and encryption are shared with the direct QUIC
/// channel; the relay only changes the frame transport.
pub struct RelayRemoteWorkerChannel {
    protocol: Arc<QuicRemoteWorkerChannel>,
}

impl RelayRemoteWorkerChannel {
    pub async fn connect(
        url: &str,
        headers: &[(String, String)],
        config: RemoteWorkerChannelConfig,
    ) -> NativeExecutionResult<Arc<Self>> {
        Self::connect_within(
            url,
            headers,
            config,
            RouteLimits::default(),
            RESPONSE_TIMEOUT,
        )
        .await
    }

    /// Tests shorten the times.
    pub(super) async fn connect_within(
        url: &str,
        headers: &[(String, String)],
        config: RemoteWorkerChannelConfig,
        route_limits: RouteLimits,
        response_timeout: Duration,
    ) -> NativeExecutionResult<Arc<Self>> {
        let connector = DriverConnector {
            url: url.into(),
            headers: headers.to_vec(),
            limits: config.limits,
        };
        let link = connector.connect(1).await.map_err(|failure| {
            let (ConnectFailure::Retry(reason) | ConnectFailure::Final(reason)) = failure;
            protocol_error(reason)
        })?;
        let session = PositionSession::new(
            RouteSide::Driver,
            &config.run_identity,
            config.session_id,
            &config.run_key,
            config.limits,
        )
        .map_err(protocol_error)?;
        let route = ResumableRoute::start(link, Some(Box::new(connector)), session, route_limits);
        let protocol = QuicRemoteWorkerChannel::connect_route_within(
            config,
            Arc::new(route),
            response_timeout,
        )
        .await?;
        Ok(Arc::new(Self { protocol }))
    }
}

/// The main program's credential stays valid for the whole run, so every
/// connection uses the same request.
struct DriverConnector {
    url: String,
    headers: Vec<(String, String)>,
    limits: FrameLimits,
}

#[async_trait]
impl RouteConnector for DriverConnector {
    async fn connect(&self, _connection: u64) -> Result<Arc<dyn FrameLink>, ConnectFailure> {
        connect_relay(&self.url, &self.headers, self.limits)
            .await
            .map_err(connect_failure)
    }
}

fn protocol_error(reason: String) -> NativeExecutionError {
    NativeExecutionError::Protocol(reason)
}

#[async_trait]
impl RemoteWorkerChannel for RelayRemoteWorkerChannel {
    fn node_identity(&self) -> &str {
        self.protocol.node_identity()
    }

    fn worker(&self) -> &WorkerSpec {
        self.protocol.worker()
    }

    async fn describe_worker(&self) -> NativeExecutionResult<WorkerSpec> {
        self.protocol.describe_worker().await
    }

    fn verified_software_capabilities(
        &self,
    ) -> Option<std::collections::BTreeSet<runmat_execution::resource::Capability>> {
        self.protocol.verified_software_capabilities()
    }

    async fn install_bundle(
        &self,
        bundle_digest: Digest,
        bundle: &[u8],
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.protocol.install_bundle(bundle_digest, bundle).await
    }

    async fn stage_graph_program(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
        encrypted_manifest: &[u8],
        downloads: &[runmat_execution_transport_native::control::DriverArtifactDownload],
        maximum_program_bytes: u64,
    ) -> NativeExecutionResult<super::RemoteGraphProgramReceipt> {
        self.protocol
            .stage_graph_program(
                attempt_id,
                encrypted_manifest,
                downloads,
                maximum_program_bytes,
            )
            .await
    }

    async fn execute_observed(
        &self,
        attempt: RemoteAttempt,
        console_budget: Option<runmat_execution::console::ConsoleBudget>,
    ) -> NativeExecutionResult<runmat_execution_runner::port::BackendReport> {
        self.protocol
            .execute_observed(attempt, console_budget)
            .await
    }

    async fn authenticated_physical_retirement(
        &self,
        request: &AttemptRequest,
    ) -> NativeExecutionResult<Option<super::AuthenticatedPhysicalRetirement>> {
        self.protocol
            .authenticated_physical_retirement(request)
            .await
    }

    async fn acknowledge_physical_retirement(
        &self,
        request: &AttemptRequest,
    ) -> NativeExecutionResult<()> {
        self.protocol.acknowledge_physical_retirement(request).await
    }

    async fn prune_durable_checkpoint(
        &self,
        sequence: u64,
        attempts: &[super::CheckpointedAttempt],
    ) -> NativeExecutionResult<()> {
        self.protocol
            .prune_durable_checkpoint(sequence, attempts)
            .await
    }

    fn drain_progress(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
    ) -> Vec<crate::ProgramProgress> {
        self.protocol.drain_progress(attempt_id)
    }

    fn drain_collective_requests(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
    ) -> Vec<runmat_execution::CollectiveRequest> {
        self.protocol.drain_collective_requests(attempt_id)
    }

    fn drain_fea_calls(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
    ) -> Vec<crate::fea_proxy::Call> {
        self.protocol.drain_fea_calls(attempt_id)
    }

    fn drain_secret_calls(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
    ) -> Vec<crate::protocol::SecretWire> {
        self.protocol.drain_secret_calls(attempt_id)
    }

    async fn complete_secret_call(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
        reply: crate::protocol::SecretWire,
    ) -> NativeExecutionResult<()> {
        self.protocol.complete_secret_call(attempt_id, reply).await
    }

    async fn complete_fea_call(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
        sequence: u64,
        reply: crate::fea_proxy::Reply,
    ) -> NativeExecutionResult<()> {
        self.protocol
            .complete_fea_call(attempt_id, sequence, reply)
            .await
    }

    async fn complete_collective(
        &self,
        attempt_id: runmat_execution::identity::AttemptId,
        request: &runmat_execution::CollectiveRequest,
        result: crate::protocol::CollectiveProcessResult,
    ) -> NativeExecutionResult<()> {
        self.protocol
            .complete_collective(attempt_id, request, result)
            .await
    }

    async fn activate_bundle(
        &self,
        bundle_digest: Digest,
    ) -> NativeExecutionResult<RemoteBundleReceipt> {
        self.protocol.activate_bundle(bundle_digest).await
    }

    async fn transfer_value(
        &self,
        reference: runmat_execution::value::ValueRef,
        encoded: &[u8],
    ) -> NativeExecutionResult<RemoteValueReceipt> {
        self.protocol.transfer_value(reference, encoded).await
    }

    async fn transfer_object(
        &self,
        reference: runmat_execution::value::ValueRef,
        encoded: &[u8],
    ) -> NativeExecutionResult<RemoteObjectReceipt> {
        self.protocol.transfer_object(reference, encoded).await
    }

    async fn download_object(
        &self,
        reference: runmat_execution::value::ValueRef,
    ) -> NativeExecutionResult<Vec<u8>> {
        self.protocol.download_object(reference).await
    }

    async fn cancel(
        &self,
        request: &AttemptRequest,
        reason: runmat_execution::CancellationReason,
    ) -> NativeExecutionResult<()> {
        self.protocol.cancel(request, reason).await
    }

    fn stop_restoring(&self) {
        self.protocol.stop_restoring();
    }

    async fn drain(&self) -> NativeExecutionResult<()> {
        self.protocol.drain().await
    }
}
