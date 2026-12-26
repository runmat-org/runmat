use std::sync::Arc;

use super::OverlayRoute;
use crate::frame::{FrameLimits, WireFrame};
use crate::{TransportError, TransportResult};
use futures_util::{SinkExt as _, StreamExt as _};
use tokio_tungstenite::tungstenite::client::IntoClientRequest as _;
use tokio_tungstenite::tungstenite::Message;

const DUPLEX_CAPACITY: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueRelayRoute(pub OverlayRoute);

impl OpaqueRelayRoute {
    pub fn new(authority: impl Into<String>) -> Option<Self> {
        let authority = authority.into();
        (!authority.trim().is_empty()).then_some(Self(OverlayRoute::OpaqueRelay { authority }))
    }
}

pub struct WebSocketRelayConnection {
    socket: tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    limits: FrameLimits,
}

pub struct WebSocketRelayDuplex {
    outbound: std::sync::Mutex<Option<tokio::sync::mpsc::Sender<Arc<WireFrame>>>>,
    inbound: tokio::sync::Mutex<tokio::sync::mpsc::Receiver<TransportResult<WireFrame>>>,
    reader: tokio::task::AbortHandle,
    stop_writer: tokio::task::AbortHandle,
    writer: tokio::sync::Mutex<tokio::task::JoinHandle<()>>,
}

impl WebSocketRelayConnection {
    pub async fn connect_submitter(
        url: &str,
        relay_ticket: &str,
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        if relay_ticket.is_empty()
            || relay_ticket.len() > 256
            || !relay_ticket
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(TransportError::MalformedFrame(
                "relay ticket is malformed".into(),
            ));
        }
        Self::connect(
            url,
            &[(
                "Sec-WebSocket-Protocol".into(),
                format!("runmat-relay-v1, runmat-ticket.{relay_ticket}"),
            )],
            limits,
        )
        .await
    }

    pub async fn connect(
        url: &str,
        headers: &[(String, String)],
        limits: FrameLimits,
    ) -> TransportResult<Self> {
        let mut request = url.into_client_request().map_err(unavailable)?;
        for (name, value) in headers {
            let name = name
                .parse::<tokio_tungstenite::tungstenite::http::HeaderName>()
                .map_err(unavailable)?;
            let value = value
                .parse::<tokio_tungstenite::tungstenite::http::HeaderValue>()
                .map_err(unavailable)?;
            request.headers_mut().insert(name, value);
        }
        let config = tokio_tungstenite::tungstenite::protocol::WebSocketConfig {
            max_message_size: Some(limits.maximum_frame_bytes),
            max_frame_size: Some(limits.maximum_frame_bytes),
            ..Default::default()
        };
        let (socket, _) =
            tokio_tungstenite::connect_async_with_config(request, Some(config), false)
                .await
                .map_err(refused)?;
        Ok(Self { socket, limits })
    }

    pub async fn send(&mut self, frame: &WireFrame) -> TransportResult<()> {
        self.socket
            .send(Message::Binary(frame.encode(self.limits)?))
            .await
            .map_err(unavailable)
    }

    pub async fn receive(&mut self) -> TransportResult<WireFrame> {
        while let Some(message) = self.socket.next().await {
            match message.map_err(unavailable)? {
                Message::Binary(bytes) => return WireFrame::decode(&bytes, self.limits),
                Message::Ping(bytes) => self
                    .socket
                    .send(Message::Pong(bytes))
                    .await
                    .map_err(unavailable)?,
                Message::Close(_) => {
                    return Err(TransportError::Unavailable("relay closed".into()))
                }
                Message::Text(_) | Message::Pong(_) | Message::Frame(_) => {}
            }
        }
        Err(TransportError::Unavailable("relay closed".into()))
    }

    pub async fn close(mut self) -> TransportResult<()> {
        self.socket.close(None).await.map_err(unavailable)
    }

    /// Writes and reads in two tasks, so that a full socket in one direction
    /// never stops the other one.
    pub fn into_duplex(self) -> WebSocketRelayDuplex {
        let (outbound, mut outbound_rx) =
            tokio::sync::mpsc::channel::<Arc<WireFrame>>(DUPLEX_CAPACITY);
        let (inbound_tx, inbound) = tokio::sync::mpsc::channel(DUPLEX_CAPACITY);
        let (pong_tx, mut pong_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(DUPLEX_CAPACITY);
        let limits = self.limits;
        let (mut sink, mut source) = self.socket.split();
        let failure_tx = inbound_tx.clone();
        let reader = tokio::spawn(async move {
            loop {
                let result = match source.next().await {
                    Some(Ok(Message::Binary(bytes))) => WireFrame::decode(&bytes, limits),
                    Some(Ok(Message::Ping(bytes))) => {
                        // A full queue means that enough answers already wait.
                        let _ = pong_tx.try_send(bytes);
                        continue;
                    }
                    Some(Ok(Message::Pong(_)))
                    | Some(Ok(Message::Text(_)))
                    | Some(Ok(Message::Frame(_))) => continue,
                    Some(Ok(Message::Close(_))) | None => {
                        Err(TransportError::Unavailable("relay closed".into()))
                    }
                    Some(Err(error)) => Err(unavailable(error)),
                };
                let terminal = result.is_err();
                if inbound_tx.send(result).await.is_err() || terminal {
                    break;
                }
            }
        });
        let reader = reader.abort_handle();
        let stop_reader = reader.clone();
        let writer = tokio::spawn(async move {
            loop {
                let message = tokio::select! {
                    outgoing = outbound_rx.recv() => {
                        let Some(frame) = outgoing else { break; };
                        match frame.encode(limits) {
                            Ok(encoded) => Message::Binary(encoded),
                            Err(error) => {
                                let _ = failure_tx.send(Err(error)).await;
                                break;
                            }
                        }
                    }
                    pong = pong_rx.recv() => {
                        // Without a sender the reader has ended.
                        let Some(bytes) = pong else { break; };
                        Message::Pong(bytes)
                    }
                };
                if let Err(error) = sink.send(message).await {
                    let _ = failure_tx.send(Err(unavailable(error))).await;
                    break;
                }
            }
            let _ = sink.close().await;
            stop_reader.abort();
        });
        WebSocketRelayDuplex {
            outbound: std::sync::Mutex::new(Some(outbound)),
            inbound: tokio::sync::Mutex::new(inbound),
            reader,
            stop_writer: writer.abort_handle(),
            writer: tokio::sync::Mutex::new(writer),
        }
    }
}

impl WebSocketRelayDuplex {
    pub async fn send(&self, frame: impl Into<Arc<WireFrame>>) -> TransportResult<()> {
        let outbound = self.outbound.lock().expect("relay sender poisoned").clone();
        let closed = || TransportError::Unavailable("relay closed".into());
        outbound
            .ok_or_else(closed)?
            .send(frame.into())
            .await
            .map_err(|_| closed())
    }

    pub async fn receive(&self) -> TransportResult<WireFrame> {
        self.inbound
            .lock()
            .await
            .recv()
            .await
            .unwrap_or_else(|| Err(TransportError::Unavailable("relay closed".into())))
    }

    /// Ends the connection at once; frames that weren't written are lost.
    pub fn abort(&self) {
        self.stop_writer.abort();
        self.reader.abort();
    }

    /// Writes the frames already handed over and closes the connection.
    pub async fn finish(&self) {
        self.outbound.lock().expect("relay sender poisoned").take();
        let mut writer = self.writer.lock().await;
        if !writer.is_finished() {
            let _ = (&mut *writer).await;
        }
    }
}

/// Keeps the status and the error code of a refused connection, because they
/// decide whether another attempt makes sense.
fn refused(error: tokio_tungstenite::tungstenite::Error) -> TransportError {
    #[derive(serde::Deserialize)]
    struct Body {
        error: Detail,
    }
    #[derive(serde::Deserialize)]
    struct Detail {
        code: String,
    }
    let tokio_tungstenite::tungstenite::Error::Http(response) = error else {
        return unavailable(error);
    };
    let code = response
        .body()
        .as_deref()
        .and_then(|body| serde_json::from_slice::<Body>(body).ok())
        .map(|body| body.error.code)
        .filter(|code| {
            !code.is_empty()
                && code.len() <= 128
                && code
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        });
    TransportError::ConnectRefused {
        status: response.status().as_u16(),
        code,
    }
}

fn unavailable(error: impl std::fmt::Display) -> TransportError {
    TransportError::Unavailable(error.to_string())
}
