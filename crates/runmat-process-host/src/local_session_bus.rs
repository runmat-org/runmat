//! Checked connection to an explicitly selected Linux user session bus.

use crate::local_bus_identity::{owned_runtime_directory, owned_socket_identity, selected_guid};
use std::{
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
use zbus::{
    address::{
        transport::{Unix, UnixSocket},
        Transport,
    },
    Address, AuthMechanism, Guid,
};

/// A bus selected by the host. Neither capture nor connection reads the
/// environment or falls back to another bus.
#[derive(Clone)]
pub struct LocalSessionBus {
    runtime: PathBuf,
    socket: PathBuf,
    uid: u32,
    directory_identity: (u64, u64),
    socket_identity: (u64, u64),
    address: Address,
}

impl LocalSessionBus {
    pub fn capture(runtime: &Path, advertised: Option<&OsStr>) -> Option<Self> {
        let (uid, effective) = user_ids();
        let expected = format!("/run/user/{uid}");
        if uid == 0 || uid != effective || runtime.as_os_str() != OsStr::new(&expected) {
            return None;
        }
        Self::capture_directory(runtime, advertised, uid)
    }

    /// Reuse the owning checks for an explicitly spawned, disposable test bus.
    pub fn capture_private_fixture(directory: &tempfile::TempDir) -> Option<Self> {
        let path = directory.path();
        let (uid, effective) = user_ids();
        if uid != effective
            || path.parent()? != Path::new("/tmp")
            || !path
                .file_name()?
                .to_str()?
                .starts_with("runmat-vault-fixture-")
            || fs::canonicalize(path).ok()?.as_path() != path
        {
            return None;
        }
        Self::capture_directory(path, None, uid)
    }

    fn capture_directory(runtime: &Path, advertised: Option<&OsStr>, uid: u32) -> Option<Self> {
        let directory_identity = owned_runtime_directory(runtime, uid)?;
        let socket = runtime.join("bus");
        let socket_identity = owned_socket_identity(&socket, Some(uid))?;
        let expected = format!("unix:path={}", socket.display());
        let guid = selected_guid(advertised, &expected)?;
        let transport = Transport::Unix(Unix::new(UnixSocket::File(socket.clone())));
        let mut address = Address::new(transport);
        if let Some(guid) = guid {
            address = address.set_guid(Guid::try_from(guid).ok()?).ok()?;
        }
        Some(Self {
            runtime: runtime.to_owned(),
            socket,
            uid,
            directory_identity,
            socket_identity,
            address,
        })
    }

    /// Verify that the path still identifies the exact captured user bus.
    pub fn is_current(&self) -> bool {
        user_ids() == (self.uid, self.uid)
            && owned_runtime_directory(&self.runtime, self.uid) == Some(self.directory_identity)
            && owned_socket_identity(&self.socket, Some(self.uid)) == Some(self.socket_identity)
    }

    /// Open a dedicated authenticated connection. The caller retains consent,
    /// cancellation, and the identity of the service to which it submits.
    pub async fn connect(&self) -> Result<zbus::Connection, LocalSessionBusUnavailable> {
        if !self.is_current() {
            return Err(LocalSessionBusUnavailable);
        }
        let connect = zbus::connection::Builder::address(self.address.clone())
            .map_err(|_| LocalSessionBusUnavailable)?
            .auth_mechanism(AuthMechanism::External)
            .method_timeout(Duration::from_secs(10))
            .build();
        let connection = tokio::time::timeout(Duration::from_secs(10), connect)
            .await
            .map_err(|_| LocalSessionBusUnavailable)?
            .map_err(|_| LocalSessionBusUnavailable)?;
        self.is_current()
            .then_some(connection)
            .ok_or(LocalSessionBusUnavailable)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LocalSessionBusUnavailable;

fn user_ids() -> (u32, u32) {
    // SAFETY: getuid/geteuid query process IDs without modifying state.
    unsafe { (libc::getuid(), libc::geteuid()) }
}
