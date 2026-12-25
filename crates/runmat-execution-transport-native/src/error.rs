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
    #[error("control-plane resource is not ready")]
    NotReady,
    #[error("credential or lease is stale")]
    StaleAuthority,
    #[error("driver authority has a malformed {0}")]
    MalformedAuthority(&'static str),
}

pub type TransportResult<T> = Result<T, TransportError>;
