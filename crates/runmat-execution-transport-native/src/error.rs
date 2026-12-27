/// Every sentence about an object that the server does not take begins with these words.
pub const OBJECT_TOO_LARGE: &str = "The run had to store ";

#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum TransportError {
    #[error("transport frame is malformed: {0}")]
    MalformedFrame(String),
    #[error("transport frame exceeds the configured bound")]
    FrameTooLarge,
    #[error("transport frame was replayed or is outside the receive window")]
    Replay,
    #[error("transport flow-control credit is exhausted")]
    FlowControl,
    #[error("transport sequence or byte count overflowed")]
    Overflow,
    #[error("object transfer does not match its admitted identity")]
    Integrity,
    #[error("application frame encryption failed: {0}")]
    Encryption(String),
    #[error("control-plane transport is unavailable: {0}")]
    Unavailable(String),
    /// The control plane answered and refused this one request.
    #[error("control plane refused the request: {0}")]
    Refused(String),
    /// No answer came from the server; the same request may succeed later.
    #[error("control-plane transport is unavailable: {0}")]
    Unreachable(String),
    /// The size in bytes of an object that the server refused as too large.
    #[error("{}{:.1} MB in one piece, which is more than the server accepts, so it was ended. Save or return less data.", OBJECT_TOO_LARGE, *.0 as f64 / 1e6)]
    DataTooLarge(u64),
    /// The server answered a relay connection request with an HTTP error.
    #[error("control-plane transport is unavailable: HTTP error: {status}{}", .code.as_deref().map(|code| format!(" ({code})")).unwrap_or_default())]
    ConnectRefused { status: u16, code: Option<String> },
    #[error("control-plane resource is not ready")]
    NotReady,
    #[error("the cluster has no free machine now")]
    NoFreeMachine,
    #[error("No machine of this cluster is large enough for a worker of this run.")]
    TooLarge,
    #[error("credential or lease is stale")]
    StaleAuthority,
    #[error("driver authority has a malformed {0}")]
    MalformedAuthority(&'static str),
}

pub type TransportResult<T> = Result<T, TransportError>;
