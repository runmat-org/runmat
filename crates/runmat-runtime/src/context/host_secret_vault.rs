//! Session secret vault behind the getSecret family (R2026a getSecret,
//! setSecret, isSecret, listSecrets, removeSecret, renameSecret,
//! getSecretMetadata, setSecretMetadata, removeSecretMetadata, importSecrets).
//!
//! The host installs one vault per session on [`super::RuntimeServicePorts`].
//! Names and metadata are plain text; values cross this port only as
//! [`SecretValue`], which redacts itself in diagnostics and clears its buffer
//! when dropped. Hosts must keep values out of error text.

use super::{RuntimeContext, RuntimeServiceFuture};
use crate::RuntimeError;
use runmat_execution::CancellationToken;
use zeroize::Zeroizing;

mod memory;
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
mod server;
pub mod wire;

pub use memory::MemorySecretVault;
#[cfg(not(target_arch = "wasm32"))]
pub use native::NativeSecretVault;
#[cfg(not(target_arch = "wasm32"))]
pub use server::{ServerAccountSecretVault, ServerSecretVaultAuthority};

const MAX_VALUE_BYTES: usize = 1024 * 1024;

/// Exact, case-sensitive secret name.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SecretName(Box<str>);

impl SecretName {
    /// Maximum UTF-8 byte count for a secret name.
    pub const MAX_BYTES: usize = 1024;

    pub fn parse(name: &str) -> Result<Self, SecretVaultError> {
        if name.is_empty() || name.len() > Self::MAX_BYTES || name.chars().any(char::is_control) {
            return Err(SecretVaultError::InvalidName);
        }
        Ok(Self(name.into()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A secret value in transit between the host and the runtime.
pub struct SecretValue(Zeroizing<String>);

impl SecretValue {
    pub fn new(value: String) -> Result<Self, SecretVaultError> {
        let value = Zeroizing::new(value);
        if value.len() > MAX_VALUE_BYTES {
            return Err(SecretVaultError::ValueTooLarge);
        }
        Ok(Self(value))
    }

    /// Borrow the text for a host write. The caller must not log it.
    pub fn expose(&self) -> &str {
        &self.0
    }

    pub fn into_revealed_text(mut self) -> String {
        std::mem::take(&mut *self.0)
    }
}

impl Clone for SecretValue {
    fn clone(&self) -> Self {
        Self(Zeroizing::new(self.0.as_str().to_owned()))
    }
}

impl std::fmt::Debug for SecretValue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SecretValue([redacted])")
    }
}

/// Metadata of one secret in insertion order: string keys to JSON values.
/// The builtins store text, numeric and logical arrays (a dictionary from
/// string to cell in MATLAB).
pub type SecretMetadata = Vec<(String, serde_json::Value)>;

#[derive(Clone, Debug, PartialEq)]
pub struct SecretListing {
    pub name: SecretName,
    pub metadata: SecretMetadata,
}

#[derive(Debug)]
pub enum SecretVaultRequest {
    Read(SecretName),
    Exists(SecretName),
    /// Every name with its metadata, in name order.
    List,
    /// Store a value. Without `overwrite`, an existing name fails with
    /// [`SecretVaultError::AlreadyExists`]. Overwriting keeps the metadata.
    Write {
        name: SecretName,
        value: SecretValue,
        overwrite: bool,
    },
    Remove(SecretName),
    /// Move the value and metadata; fails when `to` exists.
    Rename {
        from: SecretName,
        to: SecretName,
    },
    ReadMetadata(SecretName),
    /// Replace the whole metadata of an existing secret.
    WriteMetadata {
        name: SecretName,
        metadata: SecretMetadata,
    },
}

#[derive(Debug)]
pub enum SecretVaultReply {
    Value(SecretValue),
    Exists(bool),
    List(Vec<SecretListing>),
    Metadata(SecretMetadata),
    Done,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SecretVaultError {
    Unavailable,
    NotFound,
    AlreadyExists,
    InvalidName,
    ValueTooLarge,
    /// Host storage failed. The text describes the store, never a value.
    HostFailure(String),
    InvalidResponse,
}

impl std::fmt::Display for SecretVaultError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => {
                formatter.write_str("no secret vault is available in this session")
            }
            Self::NotFound => formatter.write_str("the secret does not exist"),
            Self::AlreadyExists => formatter.write_str("a secret with this name already exists"),
            Self::InvalidName => {
                formatter.write_str("use a nonempty secret name without control characters")
            }
            Self::ValueTooLarge => formatter.write_str("the secret value exceeds 1 MiB"),
            Self::HostFailure(detail) => write!(formatter, "the secret vault failed: {detail}"),
            Self::InvalidResponse => {
                formatter.write_str("the secret vault returned an invalid reply")
            }
        }
    }
}

impl std::error::Error for SecretVaultError {}

impl SecretVaultError {
    fn kind(&self) -> &'static str {
        match self {
            Self::Unavailable => "Unavailable",
            Self::NotFound => "NotFound",
            Self::AlreadyExists => "AlreadyExists",
            Self::InvalidName => "InvalidName",
            Self::ValueTooLarge => "ValueTooLarge",
            Self::HostFailure(_) => "HostFailure",
            Self::InvalidResponse => "InvalidResponse",
        }
    }

    /// `RunMat:<builtin>:<Kind>` with a message naming the secret.
    pub fn into_runtime_error(self, builtin: &'static str, name: Option<&str>) -> RuntimeError {
        let message = match (&self, name) {
            (Self::NotFound, Some(name)) => format!("{builtin}: secret '{name}' does not exist"),
            (Self::AlreadyExists, Some(name)) => format!(
                "{builtin}: secret '{name}' already exists; use Overwrite=true to replace it"
            ),
            _ => format!("{builtin}: {self}"),
        };
        crate::build_runtime_error(message)
            .with_builtin(builtin)
            .with_identifier(format!("RunMat:{builtin}:{}", self.kind()))
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    }
}

/// The host's secret store. Requests for one session arrive one at a time.
pub trait RuntimeSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>>;

    /// A handle that answers this store's requests from another thread. A
    /// session that runs parfor on local worker processes answers their
    /// getSecret requests through it, so a worker reads the same store as the
    /// session. `None` when the store can only be reached from its own thread.
    fn relay(&self) -> Option<std::sync::Arc<dyn SecretVaultRelay>> {
        None
    }
}

/// A secret store reachable from any thread. `request` blocks until the store
/// answers; callers run it on a blocking thread.
pub trait SecretVaultRelay: Send + Sync {
    fn request(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError>;
}

impl RuntimeContext {
    /// Send one request to the session vault, or fail with
    /// `RunMat:<builtin>:Unavailable` when the host installed none. `name`
    /// only shapes the error message.
    pub async fn secret_vault_request(
        &self,
        builtin: &'static str,
        name: Option<&str>,
        request: SecretVaultRequest,
    ) -> Result<SecretVaultReply, RuntimeError> {
        let vault = self
            .service_ports()
            .secret_vault()
            .cloned()
            .ok_or_else(|| SecretVaultError::Unavailable.into_runtime_error(builtin, None))?;
        let cancellation = self.cancellation();
        let reply = crate::execution::await_cancellable_with_token(
            &cancellation,
            vault.request(request, cancellation.clone()),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(self)))?;
        reply.map_err(|error| error.into_runtime_error(builtin, name))
    }

    /// `getSecret(name)` as a string scalar (the interpreter's statement
    /// forms use this and [`Self::probe_secret`]).
    pub async fn read_secret(
        &self,
        name: &runmat_value::Value,
    ) -> Result<runmat_value::Value, RuntimeError> {
        crate::builtins::io::repl_fs::preferences::secrets::read_secret(self, name).await
    }

    /// Check that `name` exists without reading its value.
    pub async fn probe_secret(&self, name: &runmat_value::Value) -> Result<(), RuntimeError> {
        crate::builtins::io::repl_fs::preferences::secrets::probe_secret(self, name).await
    }
}

#[cfg(test)]
mod tests;
