//! Selected Linux Secret Service metadata and encrypted reads for qualification.

mod session;

use runmat_execution::CancellationToken;
use runmat_process_host::local_session_bus::LocalSessionBus;
use runmat_runtime::context::{
    RuntimeScriptSecretVault, RuntimeServiceFuture, ScriptSecretName, ScriptSecretValue,
    ScriptVaultError, ScriptVaultQuery, ScriptVaultReply,
};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    ffi::OsStr,
    future::{poll_fn, Future},
    path::Path,
    task::Poll,
};
use uuid::Uuid;
use zbus::{
    names::OwnedUniqueName,
    proxy::CacheProperties,
    zvariant::{OwnedObjectPath, OwnedValue, Value},
    Proxy,
};
use zeroize::Zeroizing;

const SERVICE: &str = "org.freedesktop.secrets";
const ROOT: &str = "/org/freedesktop/secrets";
const COLLECTION_PREFIX: &str = "/org/freedesktop/secrets/collection/";
const SERVICE_INTERFACE: &str = "org.freedesktop.Secret.Service";
const COLLECTION_INTERFACE: &str = "org.freedesktop.Secret.Collection";
const ITEM_INTERFACE: &str = "org.freedesktop.Secret.Item";
const SESSION_INTERFACE: &str = "org.freedesktop.Secret.Session";
const APPLICATION: &str = "com.runmat.script-vault.v1";
const MAX_VALUE_BYTES: usize = 1024 * 1024;
const MAX_SESSION_CONTROL_BYTES: usize = 4096;

type VaultResult<T> = Result<T, ScriptVaultError>;

#[derive(Clone)]
struct VaultCollection {
    namespace: Uuid,
    alias: String,
    collection_path: OwnedObjectPath,
}

impl VaultCollection {
    /// Use the service-assigned path from the future explicit provisioning
    /// record. It is not derived from an alias or accepted from script text.
    fn new(namespace: Uuid, collection_path: OwnedObjectPath) -> VaultResult<Self> {
        if namespace.is_nil() {
            return Err(ScriptVaultError::Denied);
        }
        match collection_path.as_str().strip_prefix(COLLECTION_PREFIX) {
            Some(name)
                if !name.is_empty()
                    && !name.contains('/')
                    && !matches!(name, "default" | "session" | "login") => {}
            _ => return Err(ScriptVaultError::Denied),
        }
        let alias = format!("runmat_script_vault_{}", namespace.simple());
        Ok(Self {
            namespace,
            alias,
            collection_path,
        })
    }

    fn validate_collection(&self, path: &str) -> VaultResult<()> {
        match path {
            "/" => Err(ScriptVaultError::Unavailable),
            path if path == self.collection_path.as_str() => Ok(()),
            _ => Err(ScriptVaultError::Denied),
        }
    }

    fn select_item<T>(&self, mut items: Vec<T>, path: impl FnOnce(&T) -> &str) -> VaultResult<T> {
        match items.len() {
            0 => return Err(ScriptVaultError::NotFound),
            1 => {}
            _ => return Err(ScriptVaultError::InvalidResponse),
        }
        let item = items.pop().ok_or(ScriptVaultError::InvalidResponse)?;
        let child = path(&item)
            .strip_prefix(self.collection_path.as_str())
            .and_then(|suffix| suffix.strip_prefix('/'))
            .ok_or(ScriptVaultError::InvalidResponse)?;
        if child.is_empty() || child.contains('/') {
            return Err(ScriptVaultError::InvalidResponse);
        }
        Ok(item)
    }
}

#[derive(Clone)]
struct LinuxScriptVault {
    selection: VaultCollection,
    bus: LocalSessionBus,
    connection: zbus::Connection,
    service_owner: OwnedUniqueName,
}

impl LinuxScriptVault {
    /// Bind only an already selected collection on a checked user bus. Do not
    /// create a collection, activate a service, or prompt to unlock anything.
    async fn bind(
        selection: VaultCollection,
        runtime_directory: &Path,
        advertised_bus: Option<&OsStr>,
        cancellation: &CancellationToken,
    ) -> VaultResult<Self> {
        require_current(cancellation)?;
        let bus = LocalSessionBus::capture(runtime_directory, advertised_bus)
            .ok_or(ScriptVaultError::Unavailable)?;
        Self::bind_selected_bus(selection, bus, cancellation).await
    }

    async fn bind_selected_bus(
        selection: VaultCollection,
        bus: LocalSessionBus,
        cancellation: &CancellationToken,
    ) -> VaultResult<Self> {
        let connection = checked_bus_call(&bus, cancellation, async {
            bus.connect()
                .await
                .map_err(|_| ScriptVaultError::Unavailable)
        })
        .await?;
        let service_owner =
            checked_bus_call(&bus, cancellation, existing_service_owner(&connection)).await?;
        let vault = Self {
            selection,
            bus,
            connection,
            service_owner,
        };
        vault.checked_collection(cancellation).await?;
        vault.require_original_owner(cancellation).await?;
        Ok(vault)
    }

    async fn require_original_owner(&self, cancellation: &CancellationToken) -> VaultResult<()> {
        let current = checked_bus_call(
            &self.bus,
            cancellation,
            existing_service_owner(&self.connection),
        )
        .await?;
        require_selected_owner(&self.service_owner, &current)
    }

    async fn checked_collection(&self, cancellation: &CancellationToken) -> VaultResult<Proxy<'_>> {
        let service = checked_bus_call(
            &self.bus,
            cancellation,
            metadata_proxy(
                &self.connection,
                &self.service_owner,
                ROOT,
                SERVICE_INTERFACE,
            ),
        )
        .await?;
        let selected = self
            .read_alias(&service, &self.selection.alias, cancellation)
            .await?;
        self.selection.validate_collection(selected.as_str())?;
        for alias in ["default", "session", "login"] {
            let other = self.read_alias(&service, alias, cancellation).await?;
            require_distinct_collection(selected.as_str(), other.as_str())?;
        }
        let collection = checked_bus_call(
            &self.bus,
            cancellation,
            metadata_proxy(
                &self.connection,
                &self.service_owner,
                self.selection.collection_path.as_str(),
                COLLECTION_INTERFACE,
            ),
        )
        .await?;
        self.require_unlocked(&collection, cancellation).await?;
        Ok(collection)
    }

    async fn read_alias(
        &self,
        service: &Proxy<'_>,
        alias: &str,
        cancellation: &CancellationToken,
    ) -> VaultResult<OwnedObjectPath> {
        checked_bus_call(&self.bus, cancellation, async {
            service
                .call("ReadAlias", &(alias,))
                .await
                .map_err(|_| ScriptVaultError::HostFailure)
        })
        .await
    }

    async fn require_unlocked(
        &self,
        resource: &Proxy<'_>,
        cancellation: &CancellationToken,
    ) -> VaultResult<()> {
        checked_bus_call(&self.bus, cancellation, async {
            require_unlocked(
                resource
                    .get_property("Locked")
                    .await
                    .map_err(|_| ScriptVaultError::HostFailure)?,
            )
        })
        .await
    }

    async fn checked_item(
        &self,
        attributes: &EntryAttributes,
        cancellation: &CancellationToken,
    ) -> VaultResult<OwnedObjectPath> {
        self.require_original_owner(cancellation).await?;
        let collection = self.checked_collection(cancellation).await?;
        let paths: Vec<OwnedObjectPath> = checked_bus_call(&self.bus, cancellation, async {
            collection
                .call("SearchItems", &(attributes.as_map(),))
                .await
                .map_err(|_| ScriptVaultError::HostFailure)
        })
        .await?;
        let item_path = self.selection.select_item(paths, |item| item.as_str())?;
        let item = checked_bus_call(
            &self.bus,
            cancellation,
            metadata_proxy(
                &self.connection,
                &self.service_owner,
                item_path.as_str(),
                ITEM_INTERFACE,
            ),
        )
        .await?;
        self.require_unlocked(&item, cancellation).await?;
        let actual = checked_bus_call(&self.bus, cancellation, async {
            item.get_property("Attributes")
                .await
                .map_err(|_| ScriptVaultError::HostFailure)
        })
        .await?;
        attributes.validate(&actual)?;
        drop(item);
        self.checked_collection(cancellation).await?;
        self.require_original_owner(cancellation).await?;
        Ok(item_path)
    }

    async fn require_same_item(
        &self,
        path: &OwnedObjectPath,
        attributes: &EntryAttributes,
        cancellation: &CancellationToken,
    ) -> VaultResult<()> {
        if &self.checked_item(attributes, cancellation).await? != path {
            return Err(ScriptVaultError::Denied);
        }
        Ok(())
    }

    async fn read(
        &self,
        attributes: &EntryAttributes,
        cancellation: &CancellationToken,
    ) -> VaultResult<ScriptSecretValue> {
        let path = self.checked_item(attributes, cancellation).await?;
        let service = checked_bus_call(
            &self.bus,
            cancellation,
            metadata_proxy(
                &self.connection,
                &self.service_owner,
                ROOT,
                SERVICE_INTERFACE,
            ),
        )
        .await?;
        require_current(cancellation)?;
        let handshake = session::Handshake::new()?;
        let public = Value::from(handshake.public_bytes());
        let (peer, session_path): (OwnedValue, OwnedObjectPath) =
            checked_bus_call(&self.bus, cancellation, async {
                let reply = service
                    .call_method("OpenSession", &(session::ALGORITHM, public))
                    .await
                    .map_err(|_| ScriptVaultError::Unavailable)?;
                let body = reply.body();
                if body.len() > MAX_SESSION_CONTROL_BYTES {
                    return Err(ScriptVaultError::InvalidResponse);
                }
                body.deserialize()
                    .map_err(|_| ScriptVaultError::InvalidResponse)
            })
            .await?;
        if session_path.as_str() == "/" {
            return Err(ScriptVaultError::InvalidResponse);
        }
        let read = async {
            let peer: Vec<u8> = peer
                .try_into()
                .map_err(|_| ScriptVaultError::InvalidResponse)?;
            require_current(cancellation)?;
            let session = handshake.complete(&peer)?;
            self.require_same_item(&path, attributes, cancellation)
                .await?;
            let item = checked_bus_call(
                &self.bus,
                cancellation,
                metadata_proxy(
                    &self.connection,
                    &self.service_owner,
                    path.as_str(),
                    ITEM_INTERFACE,
                ),
            )
            .await?;
            let wire: session::WireSecret = checked_bus_call(&self.bus, cancellation, async {
                let reply = item
                    .call_method("GetSecret", &(&session_path,))
                    .await
                    .map_err(|_| ScriptVaultError::HostFailure)?;
                let body = reply.body();
                if body.len() > MAX_VALUE_BYTES + MAX_SESSION_CONTROL_BYTES {
                    return Err(ScriptVaultError::ValueTooLarge);
                }
                body.deserialize()
                    .map_err(|_| ScriptVaultError::InvalidResponse)
            })
            .await?;
            self.require_same_item(&path, attributes, cancellation)
                .await?;
            read_exact(cancellation, || session.decrypt(&session_path, wire))
        }
        .await;
        // Close only the negotiated session on the original connection. On
        // cancellation the protected call is skipped; closing the dedicated
        // connection with the foreground vault also closes its sessions.
        let closed = self.close_session(&session_path, cancellation).await;
        let value = read?;
        closed?;
        self.require_same_item(&path, attributes, cancellation)
            .await?;
        require_current(cancellation)?;
        Ok(value)
    }

    async fn close_session(
        &self,
        session: &OwnedObjectPath,
        cancellation: &CancellationToken,
    ) -> VaultResult<()> {
        let proxy = checked_bus_call(
            &self.bus,
            cancellation,
            metadata_proxy(
                &self.connection,
                &self.service_owner,
                session.as_str(),
                SESSION_INTERFACE,
            ),
        )
        .await?;
        checked_bus_call(&self.bus, cancellation, async {
            proxy
                .call("Close", &())
                .await
                .map_err(|_| ScriptVaultError::HostFailure)
        })
        .await
    }
}

impl RuntimeScriptSecretVault for LinuxScriptVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<VaultResult<ScriptVaultReply>> {
        let vault = self.clone();
        Box::pin(async move {
            let attributes = EntryAttributes::new(vault.selection.namespace, &name);
            project_query(
                query,
                &cancellation,
                || async {
                    vault
                        .checked_item(&attributes, &cancellation)
                        .await
                        .map(|_| ())
                },
                || vault.read(&attributes, &cancellation),
            )
            .await
        })
    }
}

async fn checked_bus_call<T>(
    bus: &LocalSessionBus,
    cancellation: &CancellationToken,
    operation: impl Future<Output = VaultResult<T>>,
) -> VaultResult<T> {
    let authorize = || {
        require_current(cancellation)?;
        bus.is_current()
            .then_some(())
            .ok_or(ScriptVaultError::Unavailable)
    };
    let mut operation = std::pin::pin!(operation);
    tokio::select! {
        biased;
        _ = cancellation.cancelled() => Err(ScriptVaultError::Denied),
        result = poll_fn(|cx| {
            authorize()?;
            match operation.as_mut().poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(result) => Poll::Ready(authorize().and(result)),
            }
        }) => result,
    }
}

async fn existing_service_owner(connection: &zbus::Connection) -> VaultResult<OwnedUniqueName> {
    let dbus = zbus::fdo::DBusProxy::new(connection)
        .await
        .map_err(|_| ScriptVaultError::Unavailable)?;
    let service = SERVICE
        .try_into()
        .map_err(|_| ScriptVaultError::HostFailure)?;
    dbus.get_name_owner(service)
        .await
        .map_err(|_| ScriptVaultError::Unavailable)
}

fn require_selected_owner(
    expected: &OwnedUniqueName,
    current: &OwnedUniqueName,
) -> VaultResult<()> {
    if expected == current {
        return Ok(());
    }
    Err(ScriptVaultError::Denied)
}

fn require_distinct_collection(selected: &str, ambient: &str) -> VaultResult<()> {
    if selected == ambient {
        return Err(ScriptVaultError::Denied);
    }
    Ok(())
}

async fn metadata_proxy<'a>(
    bus: &zbus::Connection,
    owner: &'a OwnedUniqueName,
    path: &'a str,
    interface: &'static str,
) -> VaultResult<Proxy<'a>> {
    // Get only the named properties (not GetAll), and never reuse attribute data.
    let proxy = zbus::proxy::Builder::<Proxy<'a>>::new(bus)
        .destination(owner.as_str())
        .and_then(|builder| builder.path(path))
        .and_then(|builder| builder.interface(interface))
        .map_err(|_| ScriptVaultError::HostFailure)?;
    proxy
        .cache_properties(CacheProperties::No)
        .build()
        .await
        .map_err(|_| ScriptVaultError::HostFailure)
}

struct EntryAttributes {
    namespace: String,
    name_digest: String,
}

impl EntryAttributes {
    fn new(namespace: Uuid, name: &ScriptSecretName) -> Self {
        let mut digest = Sha256::new();
        digest.update(b"runmat:script-vault:secret-service:name:v1\0");
        digest.update(namespace.as_bytes());
        digest.update(name.as_str().as_bytes());
        Self {
            namespace: namespace.simple().to_string(),
            name_digest: hex::encode(digest.finalize()),
        }
    }

    fn as_map(&self) -> HashMap<&str, &str> {
        HashMap::from([
            ("application", APPLICATION),
            ("runmat-vault-namespace", self.namespace.as_str()),
            ("runmat-vault-name-v1", self.name_digest.as_str()),
        ])
    }

    fn validate(&self, actual: &HashMap<String, String>) -> VaultResult<()> {
        let expected = self.as_map();
        if actual.len() != expected.len()
            || expected
                .into_iter()
                .any(|(key, value)| actual.get(key).map(String::as_str) != Some(value))
        {
            return Err(ScriptVaultError::InvalidResponse);
        }
        Ok(())
    }
}

async fn project_query<P, R>(
    query: ScriptVaultQuery,
    cancellation: &CancellationToken,
    probe: impl FnOnce() -> P,
    read: impl FnOnce() -> R,
) -> VaultResult<ScriptVaultReply>
where
    P: Future<Output = VaultResult<()>>,
    R: Future<Output = VaultResult<ScriptSecretValue>>,
{
    require_current(cancellation)?;
    let operation = async {
        match query {
            ScriptVaultQuery::Probe => probe().await.map(|()| ScriptVaultReply::Found),
            ScriptVaultQuery::Read => read().await.map(ScriptVaultReply::Value),
        }
    };
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => Err(ScriptVaultError::Denied),
        result = operation => result,
    };
    require_current(cancellation)?;
    result
}

fn read_exact(
    cancellation: &CancellationToken,
    read: impl FnOnce() -> VaultResult<Zeroizing<Vec<u8>>>,
) -> VaultResult<ScriptSecretValue> {
    require_current(cancellation)?;
    let bytes = read()?;
    require_current(cancellation)?;
    if bytes.len() > MAX_VALUE_BYTES {
        return Err(ScriptVaultError::ValueTooLarge);
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| ScriptVaultError::InvalidResponse)?;
    ScriptSecretValue::new(text.to_owned())
}

fn require_current(cancellation: &CancellationToken) -> VaultResult<()> {
    if cancellation.is_cancelled() {
        return Err(ScriptVaultError::Denied);
    }
    Ok(())
}

fn require_unlocked(locked: bool) -> VaultResult<()> {
    if locked {
        return Err(ScriptVaultError::Denied);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
