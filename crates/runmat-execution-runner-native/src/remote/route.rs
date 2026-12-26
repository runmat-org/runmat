use std::sync::Arc;

use async_trait::async_trait;
use runmat_execution_transport_native::frame::{
    EncryptedFrameSession, FrameKind, FrameLimits, WireFrame,
};
use runmat_execution_transport_native::overlay::QuicOverlayConnection;
use tokio::sync::{watch, Mutex};

use super::resumable_route::{RouteHealth, SendPermit};
use crate::{NativeExecutionError, NativeExecutionResult};

#[async_trait]
pub(crate) trait RemoteFrameRoute: Send + Sync {
    /// Waits until the route can keep a frame of this size. A route that has
    /// no buffer returns `None`; its frames go through `send`.
    async fn reserve(&self, _plaintext_bytes: usize) -> NativeExecutionResult<Option<SendPermit>> {
        Ok(None)
    }
    async fn send(&self, frame: WireFrame) -> NativeExecutionResult<()>;
    async fn receive(&self) -> NativeExecutionResult<WireFrame>;
    /// The reader has authenticated the frame with this sequence.
    fn taken(&self, _sequence: u64) {}
    /// The other side has said that it can restore the route.
    fn peer_can_resume(&self) {}
    /// `None` for a route that can't tell.
    fn health(&self) -> Option<watch::Receiver<RouteHealth>> {
        None
    }
    /// From now on the loss of the connection is final.
    fn stop_restoring(&self) {}
    /// Delivers what is already queued and ends the route in the background.
    fn close(&self) {}
    /// As `close`, and returns when the frames are written.
    async fn finish(&self) {}
}

pub(crate) enum SealedSendError {
    /// The plaintext can't become a frame; the route is unharmed.
    Seal(NativeExecutionError),
    Route(NativeExecutionError),
}

impl From<SealedSendError> for NativeExecutionError {
    fn from(error: SealedSendError) -> Self {
        match error {
            SealedSendError::Seal(error) | SealedSendError::Route(error) => error,
        }
    }
}

/// Encrypts one message and hands it to the route. A buffering route gets its
/// frames in the order of their sequences: room is reserved first, and the
/// frame is queued before the session is released, without a point where the
/// caller could be dropped in between.
pub(crate) async fn seal_and_send(
    route: &dyn RemoteFrameRoute,
    session: &Mutex<EncryptedFrameSession>,
    limits: FrameLimits,
    kind: FrameKind,
    plaintext: &[u8],
) -> Result<(), SealedSendError> {
    let permit = route
        .reserve(plaintext.len())
        .await
        .map_err(SealedSendError::Route)?;
    let mut session = session.lock().await;
    let frame = session
        .seal(kind, plaintext, limits)
        .map_err(|error| SealedSendError::Seal(protocol(error)))?;
    match permit {
        Some(permit) => permit.send(frame).map_err(SealedSendError::Route),
        None => {
            drop(session);
            route.send(frame).await.map_err(SealedSendError::Route)
        }
    }
}

pub(crate) struct QuicFrameRoute(pub Arc<QuicOverlayConnection>);

#[async_trait]
impl RemoteFrameRoute for QuicFrameRoute {
    async fn send(&self, frame: WireFrame) -> NativeExecutionResult<()> {
        self.0.send(&frame).await.map_err(protocol)
    }

    async fn receive(&self) -> NativeExecutionResult<WireFrame> {
        self.0.receive().await.map_err(protocol)
    }
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}
