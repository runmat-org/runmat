//! Dedicated, explicitly selected file-based keychain for user-script names.

use super::{
    CancellationToken, RuntimeScriptSecretVault, RuntimeServiceFuture, ScriptVaultQuery,
    ScriptVaultReply,
};
use core_foundation::{
    array::CFArray,
    base::{CFType, TCFType},
    boolean::CFBoolean,
    data::CFData,
    dictionary::CFDictionary,
    string::{CFString, CFStringRef},
};
use runmat_execution::Digest;
use runmat_runtime::context::{ScriptSecretName, ScriptSecretValue, ScriptVaultError};
use security_framework::os::macos::keychain::SecKeychain;
use security_framework_sys::{
    base::{errSecItemNotFound, errSecSuccess},
    item::*,
    keychain::SecKeychainSetUserInteractionAllowed,
    keychain_item::SecItemCopyMatching,
};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use uuid::Uuid;

mod provision;
pub(super) use provision::provision_from_pipe;

const SERVICE: &str = "com.runmat.script-vault.v1";
const MAX_SECRET_BYTES: usize = 1024 * 1024;
// errSecInteractionNotAllowed in Apple's SecBase.h is not in the pinned bindings.
const ERR_SEC_INTERACTION_NOT_ALLOWED: i32 = -25308;

pub(super) struct SelectedVaultFile {
    path: PathBuf,
    namespace: Uuid,
}

impl SelectedVaultFile {
    /// Parse the common import/read selector without inspecting the filesystem.
    pub(super) fn parse(path: PathBuf) -> Result<Self, ScriptVaultError> {
        let namespace = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("runmat-script-vault-"))
            .and_then(|name| name.strip_suffix(".keychain-db"))
            .and_then(|id| Uuid::parse_str(id).ok())
            .filter(|id| matches_scope_path(&path, *id))
            .ok_or(ScriptVaultError::Denied)?;
        Ok(Self { path, namespace })
    }

    /// Open the explicitly selected keychain without creating, unlocking,
    /// enumerating or falling back to another store.
    pub(super) async fn open(
        self,
        cancellation: CancellationToken,
    ) -> Result<Rc<dyn RuntimeScriptSecretVault>, ScriptVaultError> {
        let Self { path, namespace } = self;
        let keychain = blocking(cancellation, move |cancellation| {
            let identity = selected_file_identity(&path)?;
            ensure_current(cancellation)?;
            let handle = open_selected_keychain(&path, identity)?;
            Ok(SelectedKeychain {
                handle,
                path,
                identity,
            })
        })
        .await?;
        Ok(Rc::new(MacScriptVault {
            namespace,
            keychain: Arc::new(keychain),
        }))
    }
}

type FileIdentity = (u64, u64);

fn open_selected_keychain(
    path: &Path,
    identity: FileIdentity,
) -> Result<SecKeychain, ScriptVaultError> {
    expect_selected_identity(path, identity)?;
    // Only the standalone vault commands call this function. They bypass
    // ordinary CLI initialization and keep interaction disabled until exit.
    // The file-based SecItem shim does not enforce the query's UI attribute.
    // SAFETY: this process-local Security.framework setting takes a Boolean.
    if unsafe { SecKeychainSetUserInteractionAllowed(0) } != errSecSuccess {
        return Err(ScriptVaultError::Unavailable);
    }
    let keychain = SecKeychain::open(path).map_err(|_| ScriptVaultError::Unavailable)?;
    expect_selected_identity(path, identity)?;
    Ok(keychain)
}

fn expect_selected_identity(path: &Path, identity: FileIdentity) -> Result<(), ScriptVaultError> {
    if selected_file_identity(path)? != identity {
        return Err(ScriptVaultError::Denied);
    }
    Ok(())
}

fn selected_file_identity(path: &Path) -> Result<FileIdentity, ScriptVaultError> {
    let metadata = std::fs::symlink_metadata(path).map_err(|_| ScriptVaultError::Unavailable)?;
    if !metadata.is_file()
        || metadata.nlink() != 1
        || metadata.mode() & 0o077 != 0
        || std::fs::canonicalize(path).ok().as_deref() != Some(path)
    {
        return Err(ScriptVaultError::Denied);
    }
    Ok((metadata.dev(), metadata.ino()))
}

fn matches_scope_path(path: &Path, namespace: Uuid) -> bool {
    !namespace.is_nil()
        && path.is_absolute()
        && path.file_name().and_then(|name| name.to_str())
            == Some(format!("runmat-script-vault-{namespace}.keychain-db").as_str())
}

fn account_for(namespace: Uuid, name: &ScriptSecretName) -> String {
    let account = Digest::sha256_parts([
        b"runmat-script-vault-macos-account-v1\0".as_slice(),
        namespace.as_bytes(),
        name.as_str().as_bytes(),
    ]);
    format!("v1-{account}")
}

trait Keychain: Send + Sync + 'static {
    fn probe_metadata(
        &self,
        account: &str,
        cancellation: &CancellationToken,
    ) -> Result<(), ScriptVaultError>;
    fn read_value(
        &self,
        account: &str,
        cancellation: &CancellationToken,
    ) -> Result<ScriptSecretValue, ScriptVaultError>;
}

struct MacScriptVault<K> {
    namespace: Uuid,
    keychain: Arc<K>,
}

impl<K: Keychain> RuntimeScriptSecretVault for MacScriptVault<K> {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
        let account = account_for(self.namespace, &name);
        let keychain = Arc::clone(&self.keychain);
        Box::pin(blocking(cancellation, move |cancellation| match query {
            ScriptVaultQuery::Probe => keychain
                .probe_metadata(&account, cancellation)
                .map(|()| ScriptVaultReply::Found),
            ScriptVaultQuery::Read => keychain
                .read_value(&account, cancellation)
                .map(ScriptVaultReply::Value),
        }))
    }
}

fn ensure_current(cancellation: &CancellationToken) -> Result<(), ScriptVaultError> {
    if cancellation.is_cancelled() {
        Err(ScriptVaultError::Denied)
    } else {
        Ok(())
    }
}

async fn blocking<T: Send + 'static>(
    cancellation: CancellationToken,
    operation: impl FnOnce(&CancellationToken) -> Result<T, ScriptVaultError> + Send + 'static,
) -> Result<T, ScriptVaultError> {
    ensure_current(&cancellation)?;
    let worker =
        tokio::runtime::Handle::try_current().map_err(|_| ScriptVaultError::Unavailable)?;
    let worker_cancellation = cancellation.clone();
    let mut job = worker.spawn_blocking(move || {
        ensure_current(&worker_cancellation)?;
        let result = operation(&worker_cancellation);
        // A synchronous OS operation may finish after revocation. Dropping
        // the result also drops the zeroizing value envelope.
        ensure_current(&worker_cancellation)?;
        result
    });
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => {
            job.abort();
            Err(ScriptVaultError::Denied)
        }
        result = &mut job => {
            ensure_current(&cancellation)?;
            result.map_err(|_| ScriptVaultError::HostFailure)?
        }
    }
}

struct SelectedKeychain {
    handle: SecKeychain,
    path: PathBuf,
    identity: FileIdentity,
}

impl Keychain for SelectedKeychain {
    fn probe_metadata(
        &self,
        account: &str,
        cancellation: &CancellationToken,
    ) -> Result<(), ScriptVaultError> {
        if self
            .find(account, ScriptVaultQuery::Probe, cancellation)?
            .downcast_into::<CFDictionary>()
            .is_none()
        {
            return Err(ScriptVaultError::InvalidResponse);
        }
        Ok(())
    }

    fn read_value(
        &self,
        account: &str,
        cancellation: &CancellationToken,
    ) -> Result<ScriptSecretValue, ScriptVaultError> {
        let bytes = self
            .find(account, ScriptVaultQuery::Read, cancellation)?
            .downcast_into::<CFData>()
            .ok_or(ScriptVaultError::InvalidResponse)?;
        if bytes.bytes().len() > MAX_SECRET_BYTES {
            return Err(ScriptVaultError::ValueTooLarge);
        }
        let text =
            std::str::from_utf8(bytes.bytes()).map_err(|_| ScriptVaultError::InvalidResponse)?;
        // Avoid a temporary Vec or formatting the OS's immutable buffer.
        ScriptSecretValue::new(text.to_owned())
    }
}

impl SelectedKeychain {
    fn find(
        &self,
        account: &str,
        query: ScriptVaultQuery,
        cancellation: &CancellationToken,
    ) -> Result<CFType, ScriptVaultError> {
        let search_list = CFArray::from_CFTypes(std::slice::from_ref(&self.handle));
        let options = query_options(search_list, account, query);
        let mut result = std::ptr::null();
        expect_selected_identity(&self.path, self.identity)?;
        ensure_current(cancellation)?;
        // The retained dictionary limits the query to one selected keychain.
        // The returned CF object belongs to the caller on success.
        let status = unsafe { SecItemCopyMatching(options.as_concrete_TypeRef(), &mut result) };
        if status == ERR_SEC_INTERACTION_NOT_ALLOWED {
            return Err(ScriptVaultError::Unavailable);
        }
        if status == errSecItemNotFound {
            return Err(ScriptVaultError::NotFound);
        }
        if status != errSecSuccess || result.is_null() {
            return Err(ScriptVaultError::HostFailure);
        }
        let result = unsafe { CFType::wrap_under_create_rule(result) };
        expect_selected_identity(&self.path, self.identity)?;
        ensure_current(cancellation)?;
        Ok(result)
    }
}

fn query_options(
    search_list: CFArray<SecKeychain>,
    account: &str,
    query: ScriptVaultQuery,
) -> CFDictionary<CFString, CFType> {
    let needs_data = query == ScriptVaultQuery::Read;
    // SAFETY: these Security framework constants are static CFStrings. The
    // dictionary retains all objects through the synchronous OS operation.
    unsafe {
        CFDictionary::from_CFType_pairs(&[
            (
                cf_key(kSecClass),
                cf_key(kSecClassGenericPassword).into_CFType(),
            ),
            (
                cf_key(kSecAttrService),
                CFString::new(SERVICE).into_CFType(),
            ),
            (
                cf_key(kSecAttrAccount),
                CFString::new(account).into_CFType(),
            ),
            (cf_key(kSecMatchSearchList), search_list.into_CFType()),
            (
                cf_key(kSecMatchCaseInsensitive),
                CFBoolean::false_value().into_CFType(),
            ),
            (
                cf_key(kSecReturnAttributes),
                CFBoolean::from(!needs_data).into_CFType(),
            ),
            (
                cf_key(kSecReturnData),
                CFBoolean::from(needs_data).into_CFType(),
            ),
        ])
    }
}

unsafe fn cf_key(key: CFStringRef) -> CFString {
    unsafe { CFString::wrap_under_get_rule(key) }
}

#[cfg(test)]
mod tests;
