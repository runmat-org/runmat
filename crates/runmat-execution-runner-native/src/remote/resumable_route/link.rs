//! One connection of a route, and how the next one is made.

use std::sync::Arc;

use async_trait::async_trait;
use runmat_execution_transport_native::frame::{FrameLimits, WireFrame};
use runmat_execution_transport_native::overlay::{WebSocketRelayConnection, WebSocketRelayDuplex};
use runmat_execution_transport_native::{TransportError, TransportResult};

/// Errors are the text for the person who reads the route's end.
#[async_trait]
pub(crate) trait FrameLink: Send + Sync {
    async fn send(&self, frame: Arc<WireFrame>) -> Result<(), String>;
    /// May be dropped while it waits without losing a frame.
    async fn receive(&self) -> Result<WireFrame, String>;
    fn abort(&self);
    /// Writes what was handed over and closes.
    async fn finish(&self);
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ConnectFailure {
    Retry(String),
    Final(String),
}

#[async_trait]
pub(crate) trait RouteConnector: Send + Sync {
    /// Opens the connection with this number; numbers rise.
    async fn connect(&self, connection: u64) -> Result<Arc<dyn FrameLink>, ConnectFailure>;
}

struct RelayLink(WebSocketRelayDuplex);

#[async_trait]
impl FrameLink for RelayLink {
    async fn send(&self, frame: Arc<WireFrame>) -> Result<(), String> {
        self.0.send(frame).await.map_err(|error| error.to_string())
    }

    async fn receive(&self) -> Result<WireFrame, String> {
        self.0.receive().await.map_err(|error| error.to_string())
    }

    fn abort(&self) {
        self.0.abort();
    }

    async fn finish(&self) {
        self.0.finish().await;
    }
}

pub(crate) async fn connect_relay(
    url: &str,
    headers: &[(String, String)],
    limits: FrameLimits,
) -> TransportResult<Arc<dyn FrameLink>> {
    WebSocketRelayConnection::connect(url, headers, limits)
        .await
        .map(|connection| Arc::new(RelayLink(connection.into_duplex())) as Arc<dyn FrameLink>)
}

const LIMIT_REACHED: &str = "This run has sent as much data between its machines as the server allows (4 GB). Send less data between the workers, or save it to files in the script.";

pub(crate) fn connect_failure(error: TransportError) -> ConnectFailure {
    let text = error.to_string();
    match error {
        // The server can hold the place of the old connection for a while.
        TransportError::ConnectRefused {
            status: 409,
            code: Some(code),
        } if code == "execution.relay_unavailable" => ConnectFailure::Final(text),
        TransportError::ConnectRefused {
            status: 409,
            code: Some(code),
        } if code == "execution.relay_limit_reached" => ConnectFailure::Final(LIMIT_REACHED.into()),
        TransportError::ConnectRefused {
            status: 400 | 401 | 403 | 404 | 410,
            ..
        } => ConnectFailure::Final(text),
        _ => ConnectFailure::Retry(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_is_final_unless_the_place_is_only_occupied() {
        let refused = |status, code: Option<&str>| {
            connect_failure(TransportError::ConnectRefused {
                status,
                code: code.map(Into::into),
            })
        };
        for (status, code) in [
            (401, None),
            (403, None),
            (404, Some("execution.run_not_found")),
            (409, Some("execution.relay_unavailable")),
        ] {
            assert!(
                matches!(refused(status, code), ConnectFailure::Final(_)),
                "{status}"
            );
        }
        for (status, code) in [
            (409, Some("execution.relay_role_connected")),
            (409, None),
            (429, None),
            (502, None),
            (503, Some("execution.relay_unavailable")),
            (504, None),
        ] {
            assert!(
                matches!(refused(status, code), ConnectFailure::Retry(_)),
                "{status}"
            );
        }
        assert_eq!(
            refused(409, Some("execution.relay_limit_reached")),
            ConnectFailure::Final(LIMIT_REACHED.into())
        );
        assert!(matches!(
            connect_failure(TransportError::Unavailable("reset".into())),
            ConnectFailure::Retry(_)
        ));
    }
}
