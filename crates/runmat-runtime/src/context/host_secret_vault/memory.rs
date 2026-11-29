//! Session-memory vault for tests and hosts that keep secrets only for the
//! life of the session. Every store applies the requests the same way through
//! [`SecretTable`].

use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Secret records in name order. Stores keep names and metadata here and
/// values wherever they keep them.
#[derive(Default, Clone)]
pub(super) struct SecretTable(pub(super) BTreeMap<SecretName, SecretMetadata>);

impl SecretTable {
    pub(super) fn listing(&self) -> Vec<SecretListing> {
        self.0
            .iter()
            .map(|(name, metadata)| SecretListing {
                name: name.clone(),
                metadata: metadata.clone(),
            })
            .collect()
    }

    pub(super) fn metadata(&self, name: &SecretName) -> Result<SecretMetadata, SecretVaultError> {
        self.0.get(name).cloned().ok_or(SecretVaultError::NotFound)
    }

    pub(super) fn check_write(
        &self,
        name: &SecretName,
        overwrite: bool,
    ) -> Result<(), SecretVaultError> {
        if !overwrite && self.0.contains_key(name) {
            return Err(SecretVaultError::AlreadyExists);
        }
        Ok(())
    }

    pub(super) fn check_rename(
        &self,
        from: &SecretName,
        to: &SecretName,
    ) -> Result<(), SecretVaultError> {
        if !self.0.contains_key(from) {
            return Err(SecretVaultError::NotFound);
        }
        if from != to && self.0.contains_key(to) {
            return Err(SecretVaultError::AlreadyExists);
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct MemorySecretVault {
    table: RefCell<SecretTable>,
    values: RefCell<BTreeMap<SecretName, SecretValue>>,
}

impl MemorySecretVault {
    pub fn new() -> Self {
        Self::default()
    }

    fn apply(&self, request: SecretVaultRequest) -> Result<SecretVaultReply, SecretVaultError> {
        let mut table = self.table.borrow_mut();
        let mut values = self.values.borrow_mut();
        match request {
            SecretVaultRequest::Read(name) => values
                .get(&name)
                .cloned()
                .map(SecretVaultReply::Value)
                .ok_or(SecretVaultError::NotFound),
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
                table.0.entry(name.clone()).or_default();
                values.insert(name, value);
                Ok(SecretVaultReply::Done)
            }
            SecretVaultRequest::Remove(name) => {
                table.0.remove(&name).ok_or(SecretVaultError::NotFound)?;
                values.remove(&name);
                Ok(SecretVaultReply::Done)
            }
            SecretVaultRequest::Rename { from, to } => {
                table.check_rename(&from, &to)?;
                if from != to {
                    let metadata = table.0.remove(&from).unwrap_or_default();
                    table.0.insert(to.clone(), metadata);
                    if let Some(value) = values.remove(&from) {
                        values.insert(to, value);
                    }
                }
                Ok(SecretVaultReply::Done)
            }
            SecretVaultRequest::ReadMetadata(name) => {
                table.metadata(&name).map(SecretVaultReply::Metadata)
            }
            SecretVaultRequest::WriteMetadata { name, metadata } => {
                let slot = table.0.get_mut(&name).ok_or(SecretVaultError::NotFound)?;
                *slot = metadata;
                Ok(SecretVaultReply::Done)
            }
        }
    }
}

impl RuntimeSecretVault for MemorySecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        _cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        let reply = self.apply(request);
        Box::pin(async move { reply })
    }
}
