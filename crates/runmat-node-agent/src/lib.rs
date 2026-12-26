pub mod allocation;
pub mod config;
pub mod enrollment;
pub mod inventory;
pub mod platform;
pub mod service;
pub mod service_install;
mod server_api;

#[cfg(windows)]
mod windows_service;

#[cfg(windows)]
pub use windows_service::dispatch as dispatch_windows_service;

pub use config::{AgentConfig, AgentFileConfig};

#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    #[error("agent configuration is invalid: {0}")]
    Configuration(String),
    #[error("agent Server endpoint is invalid: {0}")]
    Endpoint(#[from] runmat_server_client::endpoint::ServerEndpointError),
    #[error("node is not enrolled")]
    NotEnrolled,
    #[error("node credential file is unsafe: {0}")]
    UnsafeCredential(String),
    #[error("allocation was rejected: {0}")]
    AllocationRejected(String),
    /// It would fit this node without the allocations and files that the node holds already.
    #[error("allocation was rejected: {0}")]
    NoRoom(String),
    #[error("the node agent cannot use its own state in {0}: {1}")]
    OwnState(std::path::PathBuf, #[source] Box<AgentError>),
    #[error("agent transport failed: {0}")]
    Transport(#[from] runmat_execution_transport_native::TransportError),
    #[error("agent process failed: {0}")]
    Process(#[from] runmat_process_host::ProcessHostError),
    #[error("agent I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("agent state is malformed: {0}")]
    State(#[from] serde_json::Error),
    #[error("agent state encoding failed: {0}")]
    Encoding(#[from] runmat_canonical_codec::CanonicalCodecError),
    #[error("node registration is stored, but pending-state cleanup failed: {0}")]
    RegistrationCleanup(#[source] std::io::Error),
}

pub type AgentResult<T> = Result<T, AgentError>;

/// Name the file or directory of the node agent that `result` is about.
fn own_state<T>(path: impl Into<std::path::PathBuf>, result: AgentResult<T>) -> AgentResult<T> {
    result.map_err(|error| AgentError::OwnState(path.into(), Box::new(error)))
}
