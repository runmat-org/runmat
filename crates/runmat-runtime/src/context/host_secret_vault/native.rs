//! Native vault: values in the operating system credential store (service
//! `runmat`, account `secret:<name>`), names and metadata in a per-user index
//! file next to the application settings. The CLI and Desktop sessions both
//! install this vault, so a secret stored by one is visible to the other.

use super::memory::SecretTable;
use super::*;
use std::path::PathBuf;

const SERVICE: &str = "runmat";
const INDEX_VERSION: u32 = 1;

#[derive(Clone)]
pub struct NativeSecretVault {
    index_file: PathBuf,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct IndexDocument {
    version: u32,
    secrets: Vec<IndexEntry>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct IndexEntry {
    name: String,
    #[serde(default)]
    metadata: serde_json::Map<String, serde_json::Value>,
}

fn host_failure(detail: impl std::fmt::Display) -> SecretVaultError {
    SecretVaultError::HostFailure(detail.to_string())
}

fn entry(name: &SecretName) -> Result<keyring::Entry, SecretVaultError> {
    keyring::Entry::new(SERVICE, &format!("secret:{}", name.as_str()))
        .map_err(|error| host_failure(format!("credential store: {error}")))
}

fn credential_error(error: keyring::Error) -> SecretVaultError {
    match error {
        keyring::Error::NoEntry => SecretVaultError::NotFound,
        // keyring's Display for these variants names the store, never the
        // password, so the detail is safe to show.
        other => host_failure(format!("credential store: {other}")),
    }
}

impl NativeSecretVault {
    /// `index_file` holds names and metadata only; it is created on the
    /// first write.
    pub fn new(index_file: PathBuf) -> Self {
        Self { index_file }
    }

    fn load(&self) -> Result<SecretTable, SecretVaultError> {
        let text = match std::fs::read_to_string(&self.index_file) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(SecretTable::default())
            }
            Err(error) => return Err(host_failure(format!("secret index: {error}"))),
        };
        let document: IndexDocument = serde_json::from_str(&text)
            .map_err(|error| host_failure(format!("secret index: {error}")))?;
        if document.version != INDEX_VERSION {
            return Err(host_failure(format!(
                "secret index version {} is not supported",
                document.version
            )));
        }
        let mut table = SecretTable::default();
        for entry in document.secrets {
            let name = SecretName::parse(&entry.name)?;
            table.0.insert(name, entry.metadata.into_iter().collect());
        }
        Ok(table)
    }

    fn save(&self, table: &SecretTable) -> Result<(), SecretVaultError> {
        let document = IndexDocument {
            version: INDEX_VERSION,
            secrets: table
                .0
                .iter()
                .map(|(name, metadata)| IndexEntry {
                    name: name.as_str().to_owned(),
                    metadata: metadata.iter().cloned().collect(),
                })
                .collect(),
        };
        let text = serde_json::to_string_pretty(&document)
            .map_err(|error| host_failure(format!("secret index: {error}")))?;
        let directory = self
            .index_file
            .parent()
            .ok_or_else(|| host_failure("secret index has no parent directory"))?;
        std::fs::create_dir_all(directory)
            .map_err(|error| host_failure(format!("secret index: {error}")))?;
        let staged = self.index_file.with_extension("json.tmp");
        std::fs::write(&staged, text)
            .and_then(|()| std::fs::rename(&staged, &self.index_file))
            .map_err(|error| host_failure(format!("secret index: {error}")))
    }

    fn apply(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError> {
        let mut table = self.load()?;
        match request {
            SecretVaultRequest::Read(name) => {
                if !table.0.contains_key(&name) {
                    return Err(SecretVaultError::NotFound);
                }
                let value = entry(&name)?.get_password().map_err(credential_error)?;
                SecretValue::new(value).map(SecretVaultReply::Value)
            }
            SecretVaultRequest::Exists(name) => {
                Ok(SecretVaultReply::Exists(table.0.contains_key(&name)))
            }
            SecretVaultRequest::List => Ok(SecretVaultReply::List(table.listing())),
            SecretVaultRequest::Write {
                name,
                value,
                overwrite,
            } => {
                table.check_write(&name, overwrite)?;
                entry(&name)?
                    .set_password(value.expose())
                    .map_err(credential_error)?;
                table.0.entry(name).or_default();
                self.save(&table)?;
                Ok(SecretVaultReply::Done)
            }
            SecretVaultRequest::Remove(name) => {
                table.0.remove(&name).ok_or(SecretVaultError::NotFound)?;
                match entry(&name)?.delete_password() {
                    Ok(()) | Err(keyring::Error::NoEntry) => {}
                    Err(error) => return Err(credential_error(error)),
                }
                self.save(&table)?;
                Ok(SecretVaultReply::Done)
            }
            SecretVaultRequest::Rename { from, to } => {
                table.check_rename(&from, &to)?;
                if from == to {
                    return Ok(SecretVaultReply::Done);
                }
                let source = entry(&from)?;
                let value = source.get_password().map_err(credential_error)?;
                entry(&to)?
                    .set_password(&Zeroizing::new(value))
                    .map_err(credential_error)?;
                let metadata = table.0.remove(&from).unwrap_or_default();
                table.0.insert(to, metadata);
                self.save(&table)?;
                match source.delete_password() {
                    Ok(()) | Err(keyring::Error::NoEntry) => Ok(SecretVaultReply::Done),
                    Err(error) => Err(credential_error(error)),
                }
            }
            SecretVaultRequest::ReadMetadata(name) => {
                table.metadata(&name).map(SecretVaultReply::Metadata)
            }
            SecretVaultRequest::WriteMetadata { name, metadata } => {
                let slot = table.0.get_mut(&name).ok_or(SecretVaultError::NotFound)?;
                *slot = metadata;
                self.save(&table)?;
                Ok(SecretVaultReply::Done)
            }
        }
    }
}

impl RuntimeSecretVault for NativeSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        _cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        // Credential-store calls are short local IPC; the index is one small
        // file. The request completes before the future is first polled.
        let reply = self.apply(request);
        Box::pin(async move { reply })
    }

    fn relay(&self) -> Option<std::sync::Arc<dyn SecretVaultRelay>> {
        Some(std::sync::Arc::new(self.clone()))
    }
}

impl SecretVaultRelay for NativeSecretVault {
    fn request(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError> {
        self.apply(request)
    }
}
