//! A worker's next connection: a ticket works once, so each one needs a new
//! ticket from the agent of the node.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use runmat_execution_transport_native::control::{RelayTicketAnswer, RelayTicketFolder};
use runmat_execution_transport_native::frame::FrameLimits;
use runmat_execution_transport_native::TransportError;

use super::resumable_route::{
    connect_failure, connect_relay, ConnectFailure, FrameLink, RouteConnector,
};
use super::worker_env::{ticket_header, worker_relay_url};

const ANSWER_WITHIN: Duration = Duration::from_secs(30);
const LOOK_AGAIN: Duration = Duration::from_millis(100);

pub(super) struct TicketConnector {
    pub folder: RelayTicketFolder,
    pub server_url: String,
    pub limits: FrameLimits,
}

/// Leaves neither a request nor a ticket behind, also when the route gives up.
struct OpenRequest<'a>(&'a RelayTicketFolder, u64);

impl Drop for OpenRequest<'_> {
    fn drop(&mut self) {
        self.0.withdraw(self.1);
    }
}

#[async_trait]
impl RouteConnector for TicketConnector {
    async fn connect(&self, connection: u64) -> Result<Arc<dyn FrameLink>, ConnectFailure> {
        let retry = |error: std::io::Error| {
            ConnectFailure::Retry(format!("no ticket for a new connection: {error}"))
        };
        let open = OpenRequest(&self.folder, connection);
        self.folder.request(connection).map_err(retry)?;
        let deadline = tokio::time::Instant::now() + ANSWER_WITHIN;
        let answer = loop {
            if let Some(answer) = self.folder.take_answer(connection).map_err(retry)? {
                break answer;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(ConnectFailure::Retry(
                    "the node agent gave no ticket for a new connection".into(),
                ));
            }
            tokio::time::sleep(LOOK_AGAIN).await;
        };
        drop(open);
        let ticket = match answer {
            RelayTicketAnswer::Ticket(ticket) => ticket,
            RelayTicketAnswer::Refused(code) => {
                return Err(ConnectFailure::Final(format!(
                    "the server gives this worker no new ticket ({code})"
                )));
            }
        };
        let url = worker_relay_url(&self.server_url, &ticket.relay_path)
            .map_err(|error| ConnectFailure::Final(error.to_string()))?;
        let header = ticket_header(&ticket.relay_protocol, &ticket.relay_ticket);
        connect_relay(&url, &[header], self.limits)
            .await
            .map_err(|error| match error {
                // A ticket can expire on its way. The next one decides.
                TransportError::ConnectRefused { status: 401, .. } => {
                    ConnectFailure::Retry(error.to_string())
                }
                error => connect_failure(error),
            })
    }
}
