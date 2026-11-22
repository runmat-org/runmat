//! Acknowledged XDG OpenURI submission over the selected local desktop bus.
use crate::LaunchOutcome;
use futures::StreamExt;
use std::{
    collections::HashMap,
    ffi::OsStr,
    fs,
    future::poll_fn,
    os::{
        fd::AsFd,
        unix::fs::{FileTypeExt, MetadataExt},
    },
    path::{Path, PathBuf},
    task::Poll,
    time::Duration,
};
use zbus::{
    address::{
        transport::{Unix, UnixSocket},
        Transport,
    },
    names::{BusName, WellKnownName},
    zvariant::{Fd, OwnedObjectPath, OwnedValue, Value},
    AuthMechanism, Proxy,
};

const PORTAL: &str = "org.freedesktop.portal.Desktop";
const DESKTOP_PATH: &str = "/org/freedesktop/portal/desktop";
const OPEN_URI: &str = "org.freedesktop.portal.OpenURI";
const REQUEST: &str = "org.freedesktop.portal.Request";
const RESPONSE_DEADLINE: Duration = Duration::from_secs(60);

/// A checked local session bus, selected with the calling application's own
/// environment and display policy. This type does not read environment variables.
#[derive(Clone)]
pub struct LocalPortal {
    runtime: PathBuf,
    bus: PathBuf,
    uid: u32,
    directory_identity: (u64, u64),
    bus_identity: (u64, u64),
}

impl LocalPortal {
    /// Bind the supplied session to the current unprivileged user's local bus.
    pub fn for_session(runtime: &Path, advertised_bus: Option<&OsStr>) -> Option<Self> {
        // SAFETY: getuid/geteuid query process IDs without modifying state.
        let (uid, effective) = unsafe { (libc::getuid(), libc::geteuid()) };
        let expected = format!("/run/user/{uid}");
        if uid == 0 || uid != effective || runtime.as_os_str() != OsStr::new(&expected) {
            return None;
        }
        let directory_identity = owned_runtime_directory(runtime, uid)?;
        let bus = runtime.join("bus");
        if !uses_local_session_bus(advertised_bus, &format!("unix:path={}", bus.display())) {
            return None;
        }
        let bus_identity = owned_socket_identity(&bus, Some(uid))?;
        Some(Self {
            runtime: runtime.to_path_buf(),
            bus,
            uid,
            directory_identity,
            bus_identity,
        })
    }

    /// Check the display addresses selected by the caller. Forwarded or
    /// non-socket display addresses cannot authorize a local portal.
    pub fn has_local_display(&self, wayland: Option<&OsStr>, x11: Option<&str>) -> bool {
        let local_wayland = wayland
            .and_then(wayland_socket_name)
            .is_some_and(|name| owned_socket(&self.runtime.join(name), Some(self.uid)));
        let local_x11 = x11
            .and_then(x11_socket_name)
            .is_some_and(|name| owned_socket(&Path::new("/tmp/.X11-unix").join(name), None));
        local_wayland || local_x11
    }

    fn is_current(&self) -> bool {
        // SAFETY: geteuid only queries the process's current effective identity.
        (unsafe { libc::geteuid() }) == self.uid
            && owned_runtime_directory(&self.runtime, self.uid) == Some(self.directory_identity)
            && owned_socket_identity(&self.bus, Some(self.uid)) == Some(self.bus_identity)
    }

    /// Submit an external URL and wait for an acknowledgement from the exact
    /// portal that accepted it. The host retains cancellation and consent.
    pub async fn open<E>(
        &self,
        target: &url::Url,
        authorize: impl Fn() -> Result<(), E>,
    ) -> Result<LaunchOutcome, PortalError<E>> {
        authorize().map_err(PortalError::Authorization)?;
        match target.scheme() {
            "http" | "https" if target.has_host() => {}
            "mailto" if target.cannot_be_a_base() => {}
            _ => return Ok(LaunchOutcome::Rejected),
        }
        self.open_request(PortalTarget::Uri(target), authorize)
            .await
    }

    /// Ask the desktop for a handler for the already opened local document.
    /// The caller supplies the original file and invocation authorization.
    pub async fn open_file<E>(
        &self,
        file: &fs::File,
        authorize: impl Fn() -> Result<(), E>,
    ) -> Result<LaunchOutcome, PortalError<E>> {
        authorize().map_err(PortalError::Authorization)?;
        if !file.metadata().is_ok_and(|metadata| metadata.is_file()) {
            return Ok(LaunchOutcome::Rejected);
        }
        self.open_request(PortalTarget::File(file), authorize).await
    }

    async fn open_request<E>(
        &self,
        target: PortalTarget<'_>,
        authorize: impl Fn() -> Result<(), E>,
    ) -> Result<LaunchOutcome, PortalError<E>> {
        if !self.is_current() {
            return Err(PortalError::Unavailable);
        }

        let authorize_effect = || {
            if !self.is_current() {
                return Err(OpenFailure::Unavailable);
            }
            authorize().map_err(OpenFailure::Authorization)
        };
        let operation = tokio::time::timeout(
            RESPONSE_DEADLINE,
            submit_to_portal(&self.bus, target, &authorize_effect),
        );
        let mut operation = std::pin::pin!(operation);
        // The host's original guard surrounds every poll. Keep the actual
        // side-effect fences in open_uri for synchronous progress in one poll.
        let result = poll_fn(|cx| {
            authorize().map_err(PortalError::Authorization)?;
            match std::future::Future::poll(operation.as_mut(), cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(result) => {
                    authorize().map_err(PortalError::Authorization)?;
                    Poll::Ready(Ok(result))
                }
            }
        })
        .await?;
        match result {
            Ok(Ok(outcome)) => Ok(outcome),
            Ok(Err(OpenFailure::Unavailable)) => Err(PortalError::Unavailable),
            Ok(Err(OpenFailure::Authorization(error))) => Err(PortalError::Authorization(error)),
            Ok(Err(OpenFailure::RequestFailed)) | Err(_) => Ok(LaunchOutcome::Rejected),
        }
    }
}

/// Distinguishes loss of the local portal or original authority from a
/// negative acknowledgement by an available portal.
pub enum PortalError<E> {
    Unavailable,
    Authorization(E),
}

enum OpenFailure<E> {
    Unavailable,
    RequestFailed,
    Authorization(E),
}

#[derive(Clone, Copy)]
enum PortalTarget<'a> {
    Uri(&'a url::Url),
    File(&'a fs::File),
}

impl PortalTarget<'_> {
    fn minimum_version(self) -> u32 {
        match self {
            Self::Uri(_) => 1,
            // OpenFile arrived in v2; v3 adds the chooser. Do not send a
            // `web -browser` file automatically to an arbitrary association.
            Self::File(_) => 3,
        }
    }
}

fn owned_runtime_directory(path: &Path, uid: u32) -> Option<(u64, u64)> {
    let metadata = fs::symlink_metadata(path).ok()?;
    (metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o077 == 0)
        .then(|| (metadata.dev(), metadata.ino()))
}

fn owned_socket_identity(path: &Path, uid: Option<u32>) -> Option<(u64, u64)> {
    let metadata = fs::symlink_metadata(path).ok()?;
    (metadata.file_type().is_socket() && uid.is_none_or(|uid| metadata.uid() == uid))
        .then(|| (metadata.dev(), metadata.ino()))
}
fn uses_local_session_bus(advertised: Option<&OsStr>, expected: &str) -> bool {
    advertised.is_none_or(|value| {
        value.to_str().is_some_and(|value| {
            value == expected
                || value
                    .strip_prefix(expected)
                    .and_then(|suffix| suffix.strip_prefix(",guid="))
                    .is_some_and(|guid| {
                        guid.len() == 32 && guid.bytes().all(|byte| byte.is_ascii_hexdigit())
                    })
        })
    })
}

fn owned_socket(path: &Path, uid: Option<u32>) -> bool {
    owned_socket_identity(path, uid).is_some()
}

fn wayland_socket_name(display: &OsStr) -> Option<&str> {
    let display = display.to_str()?;
    decimal(display.strip_prefix("wayland-")?).then_some(display)
}

fn x11_socket_name(display: &str) -> Option<String> {
    let display = display
        .strip_prefix(':')
        .or_else(|| display.strip_prefix("unix:"))?;
    let (display, screen) = display
        .split_once('.')
        .map_or((display, None), |(n, s)| (n, Some(s)));
    (decimal(display) && screen.is_none_or(decimal)).then(|| format!("X{display}"))
}

fn decimal(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

async fn submit_to_portal<E>(
    bus: &Path,
    target: PortalTarget<'_>,
    authorize: &impl Fn() -> Result<(), OpenFailure<E>>,
) -> Result<LaunchOutcome, OpenFailure<E>> {
    // The dedicated connection owns this request. Drop it on cancellation
    // or timeout; never retry an unacknowledged launch.
    let transport = Transport::Unix(Unix::new(UnixSocket::File(bus.to_path_buf())));
    let connection = zbus::connection::Builder::address(zbus::Address::new(transport))
        .map_err(|_| OpenFailure::Unavailable)?
        .auth_mechanism(AuthMechanism::External)
        .method_timeout(Duration::from_secs(10))
        .build()
        .await
        .map_err(|_| OpenFailure::Unavailable)?;
    let dbus = zbus::fdo::DBusProxy::new(&connection)
        .await
        .map_err(|_| OpenFailure::Unavailable)?;
    let name = WellKnownName::try_from(PORTAL).expect("valid XDG portal name");
    let owner = match dbus.get_name_owner(BusName::from(name.clone())).await {
        Ok(owner) => owner,
        Err(zbus::fdo::Error::NameHasNoOwner(_)) => {
            authorize()?;
            dbus.start_service_by_name(name.clone(), 0)
                .await
                .map_err(|_| OpenFailure::Unavailable)?;
            dbus.get_name_owner(BusName::from(name))
                .await
                .map_err(|_| OpenFailure::Unavailable)?
        }
        Err(_) => return Err(OpenFailure::Unavailable),
    };
    // Pin both the operation and its signal to this portal owner.
    let portal = Proxy::new(&connection, owner.as_str(), DESKTOP_PATH, OPEN_URI)
        .await
        .map_err(|_| OpenFailure::Unavailable)?;
    let version = portal
        .get_property::<u32>("version")
        .await
        .map_err(|_| OpenFailure::Unavailable)?;
    if version < target.minimum_version() {
        return Err(OpenFailure::Unavailable);
    }
    if let PortalTarget::Uri(uri) = target {
        if version >= 5 {
            let options = HashMap::<&str, Value<'_>>::new();
            let supported = portal
                .call::<_, _, bool>("SchemeSupported", &(uri.scheme(), options))
                .await
                .map_err(|_| OpenFailure::RequestFailed)?;
            if !supported {
                return Ok(LaunchOutcome::NoHandler);
            }
        }
    }
    let token = format!("runmat_{}", uuid::Uuid::new_v4().simple());
    let unique_name = connection.unique_name().ok_or(OpenFailure::RequestFailed)?;
    let sender = unique_name
        .as_str()
        .trim_start_matches(':')
        .replace('.', "_");
    let request_path = format!("{DESKTOP_PATH}/request/{sender}/{token}");
    let request = Proxy::new(&connection, owner.as_str(), request_path.as_str(), REQUEST)
        .await
        .map_err(|_| OpenFailure::RequestFailed)?;
    let mut responses = request
        .receive_signal("Response")
        .await
        .map_err(|_| OpenFailure::RequestFailed)?;
    let options = HashMap::from([("handle_token", Value::from(token.as_str()))]);
    submit(authorize, || async {
        // The method reply is only the handle. Response is the desktop's
        // acknowledgement. Subscribe first so an immediate response cannot race.
        let result: zbus::Result<OwnedObjectPath> = match target {
            PortalTarget::Uri(uri) => portal.call("OpenURI", &("", uri.as_str(), options)).await,
            PortalTarget::File(file) => {
                let mut options = options;
                options.insert("ask", Value::from(true));
                options.insert("writable", Value::from(false));
                portal
                    .call("OpenFile", &("", Fd::from(file.as_fd()), options))
                    .await
            }
        };
        let handle = result.map_err(|_| OpenFailure::RequestFailed)?;
        if handle.as_str() != request_path {
            return Err(OpenFailure::RequestFailed);
        }
        let response = responses.next().await.ok_or(OpenFailure::RequestFailed)?;
        let (code, _): (u32, HashMap<String, OwnedValue>) = response
            .body()
            .deserialize()
            .map_err(|_| OpenFailure::RequestFailed)?;
        Ok(portal_response(code))
    })
    .await
}

async fn submit<E, F>(
    authorize: impl FnOnce() -> Result<(), OpenFailure<E>>,
    issue: impl FnOnce() -> F,
) -> Result<LaunchOutcome, OpenFailure<E>>
where
    F: std::future::Future<Output = Result<LaunchOutcome, OpenFailure<E>>>,
{
    authorize()?;
    issue().await
}

fn portal_response(code: u32) -> LaunchOutcome {
    if code == 0 {
        LaunchOutcome::Submitted
    } else {
        // The portal reports both a dismissed chooser and an unsuccessful
        // request without a missing-handler reason. Never infer one from it.
        LaunchOutcome::Rejected
    }
}

#[cfg(test)]
mod tests;
