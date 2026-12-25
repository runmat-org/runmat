//! A relay on the loopback address that joins one worker with its driver.
use std::net::SocketAddr;

use futures::{SinkExt as _, StreamExt as _};

pub(in crate::remote) struct RelayServer {
    listener: tokio::net::TcpListener,
    address: SocketAddr,
}

impl RelayServer {
    pub(in crate::remote) async fn bind() -> Self {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        Self { listener, address }
    }

    pub(in crate::remote) fn http_base(&self) -> String {
        format!("http://{}", self.address)
    }

    pub(in crate::remote) fn ws_url(&self, path: &str) -> String {
        format!("ws://{}/{path}", self.address)
    }

    pub(in crate::remote) async fn forward_pair(self) -> Result<(), String> {
        let (first, _) = self
            .listener
            .accept()
            .await
            .map_err(|error| error.to_string())?;
        let (second, _) = self
            .listener
            .accept()
            .await
            .map_err(|error| error.to_string())?;
        let first = accept_relay_socket(first).await?;
        let second = accept_relay_socket(second).await?;
        let (mut first_sink, mut first_source) = first.split();
        let (mut second_sink, mut second_source) = second.split();
        loop {
            tokio::select! {
                message = first_source.next() => match message {
                    Some(Ok(message)) => {
                        if let Err(error) = second_sink.send(message).await {
                            if relay_closed(&error) { break; }
                            return Err(error.to_string());
                        }
                    },
                    Some(Err(error)) if relay_closed(&error) => break,
                    Some(Err(error)) => return Err(error.to_string()),
                    None => break,
                },
                message = second_source.next() => match message {
                    Some(Ok(message)) => {
                        if let Err(error) = first_sink.send(message).await {
                            if relay_closed(&error) { break; }
                            return Err(error.to_string());
                        }
                    },
                    Some(Err(error)) if relay_closed(&error) => break,
                    Some(Err(error)) => return Err(error.to_string()),
                    None => break,
                },
            }
        }
        Ok(())
    }
}

async fn accept_relay_socket(
    stream: tokio::net::TcpStream,
) -> Result<tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>, String> {
    tokio_tungstenite::accept_hdr_async(
        stream,
        |request: &tokio_tungstenite::tungstenite::handshake::server::Request,
         mut response: tokio_tungstenite::tungstenite::handshake::server::Response| {
            if let Some(protocol) = request
                .headers()
                .get(tokio_tungstenite::tungstenite::http::header::SEC_WEBSOCKET_PROTOCOL)
            {
                response.headers_mut().insert(
                    tokio_tungstenite::tungstenite::http::header::SEC_WEBSOCKET_PROTOCOL,
                    protocol.clone(),
                );
            }
            Ok(response)
        },
    )
    .await
    .map_err(|error| error.to_string())
}

fn relay_closed(error: &tokio_tungstenite::tungstenite::Error) -> bool {
    matches!(
        error,
        tokio_tungstenite::tungstenite::Error::ConnectionClosed
            | tokio_tungstenite::tungstenite::Error::AlreadyClosed
            | tokio_tungstenite::tungstenite::Error::Protocol(
                tokio_tungstenite::tungstenite::error::ProtocolError::ResetWithoutClosingHandshake
            )
    )
}
