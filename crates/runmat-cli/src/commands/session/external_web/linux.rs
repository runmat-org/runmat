//! XDG OpenURI over the selected user's local desktop bus.
use futures::StreamExt;
use runmat_execution::CancellationToken;
use runmat_runtime::{
    context::{
        ExternalWebLaunch, ExternalWebTarget, RuntimeExternalWebService, RuntimeServiceFuture,
    },
    execution::ExecutionServiceError,
    RuntimeError,
};
use std::{
    collections::HashMap,
    ffi::OsStr,
    fs,
    os::unix::fs::{FileTypeExt, MetadataExt},
    path::{Path, PathBuf},
    time::Duration,
};
use zbus::{
    address::{
        transport::{Unix, UnixSocket},
        Transport,
    },
    names::{BusName, WellKnownName},
    zvariant::{OwnedObjectPath, OwnedValue, Value},
    AuthMechanism, Proxy,
};

const PORTAL: &str = "org.freedesktop.portal.Desktop";
const DESKTOP_PATH: &str = "/org/freedesktop/portal/desktop";
const OPEN_URI: &str = "org.freedesktop.portal.OpenURI";
const REQUEST: &str = "org.freedesktop.portal.Request";
const RESPONSE_DEADLINE: Duration = Duration::from_secs(60);

pub(super) struct Launcher {
    bus: PathBuf,
    uid: u32,
}

impl Launcher {
    pub(super) fn for_local_desktop() -> Option<Self> {
        // SAFETY: getuid/geteuid query process IDs without modifying state.
        let (uid, effective) = unsafe { (libc::getuid(), libc::geteuid()) };
        if uid == 0 || uid != effective {
            return None;
        }
        let runtime = PathBuf::from(format!("/run/user/{uid}"));
        if std::env::var_os("XDG_RUNTIME_DIR").as_deref() != Some(runtime.as_os_str()) {
            return None;
        }
        let directory = fs::symlink_metadata(&runtime).ok()?;
        if !directory.is_dir() || directory.uid() != uid || directory.mode() & 0o077 != 0 {
            return None;
        }
        let bus = runtime.join("bus");
        let address = format!("unix:path={}", bus.display());
        if !uses_local_session_bus(
            std::env::var_os("DBUS_SESSION_BUS_ADDRESS").as_deref(),
            &address,
        ) || !owned_socket(&bus, Some(uid))
        {
            return None;
        }
        let local_wayland = std::env::var_os("WAYLAND_DISPLAY")
            .as_deref()
            .and_then(wayland_socket_name)
            .is_some_and(|name| owned_socket(&runtime.join(name), Some(uid)));
        let local_x11 = std::env::var("DISPLAY")
            .ok()
            .as_deref()
            .and_then(x11_socket_name)
            .is_some_and(|name| owned_socket(&Path::new("/tmp/.X11-unix").join(name), None));
        (local_wayland || local_x11).then_some(Self { bus, uid })
    }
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
    fs::symlink_metadata(path).is_ok_and(|metadata| {
        metadata.file_type().is_socket() && uid.is_none_or(|uid| metadata.uid() == uid)
    })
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

impl RuntimeExternalWebService for Launcher {
    fn launch_external_web(
        &self,
        target: ExternalWebTarget,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        let bus = self.bus.clone();
        let uid = self.uid;
        Box::pin(async move {
            check_cancellation(&cancellation)?;
            let result = tokio::time::timeout(
                RESPONSE_DEADLINE,
                open_uri(&bus, uid, &target, &cancellation),
            )
            .await;
            check_cancellation(&cancellation)?;
            match result {
                Ok(Ok(outcome)) => Ok(outcome),
                Ok(Err(PortalFailure::Unavailable)) => Err(runmat_runtime::build_runtime_error(
                    "The local desktop does not provide the XDG OpenURI portal",
                )
                .with_identifier("RunMat:host:ExternalWebUnavailable")
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build()),
                Ok(Err(PortalFailure::Runtime(error))) => Err(error),
                Ok(Err(PortalFailure::RequestFailed)) | Err(_) => {
                    Ok(ExternalWebLaunch::LaunchFailed)
                }
            }
        })
    }
}

enum PortalFailure {
    Unavailable,
    RequestFailed,
    Runtime(RuntimeError),
}

async fn open_uri(
    bus: &Path,
    uid: u32,
    target: &ExternalWebTarget,
    cancellation: &CancellationToken,
) -> Result<ExternalWebLaunch, PortalFailure> {
    // A fresh connection belongs to this invocation. Closing it on drop
    // retires its request sender. We do not retry an unacknowledged launch.
    // Use a fixed local socket and kernel credentials. The environment can
    // decline this route, but cannot redirect it or pass process variables.
    // SAFETY: geteuid queries the current identity without modifying state.
    if unsafe { libc::geteuid() } != uid || !owned_socket(bus, Some(uid)) {
        return Err(PortalFailure::Unavailable);
    }
    let transport = Transport::Unix(Unix::new(UnixSocket::File(bus.to_path_buf())));
    let connection = zbus::connection::Builder::address(zbus::Address::new(transport))
        .map_err(|_| PortalFailure::Unavailable)?
        .auth_mechanism(AuthMechanism::External)
        .method_timeout(Duration::from_secs(10))
        .build()
        .await
        .map_err(|_| PortalFailure::Unavailable)?;
    let dbus = zbus::fdo::DBusProxy::new(&connection)
        .await
        .map_err(|_| PortalFailure::Unavailable)?;
    let name = WellKnownName::try_from(PORTAL).expect("valid XDG portal name");
    let owner = match dbus.get_name_owner(BusName::from(name.clone())).await {
        Ok(owner) => owner,
        Err(zbus::fdo::Error::NameHasNoOwner(_)) => {
            dbus.start_service_by_name(name.clone(), 0)
                .await
                .map_err(|_| PortalFailure::Unavailable)?;
            dbus.get_name_owner(BusName::from(name))
                .await
                .map_err(|_| PortalFailure::Unavailable)?
        }
        Err(_) => return Err(PortalFailure::Unavailable),
    };
    // Pin both the operation and its signal to this portal owner.
    let portal = Proxy::new(&connection, owner.as_str(), DESKTOP_PATH, OPEN_URI)
        .await
        .map_err(|_| PortalFailure::Unavailable)?;
    let version = portal
        .get_property::<u32>("version")
        .await
        .map_err(|_| PortalFailure::Unavailable)?;
    if version >= 5 {
        let scheme = target
            .as_str()
            .split_once(':')
            .expect("validated external URI")
            .0;
        let options = HashMap::<&str, Value<'_>>::new();
        let supported = portal
            .call::<_, _, bool>("SchemeSupported", &(scheme, options))
            .await
            .map_err(|_| PortalFailure::RequestFailed)?;
        if !supported {
            return Ok(ExternalWebLaunch::NoBrowser);
        }
    }
    let token = format!("runmat_{}", uuid::Uuid::new_v4().simple());
    let unique_name = connection
        .unique_name()
        .ok_or(PortalFailure::RequestFailed)?;
    let sender = unique_name
        .as_str()
        .trim_start_matches(':')
        .replace('.', "_");
    let request_path = format!("{DESKTOP_PATH}/request/{sender}/{token}");
    let request = Proxy::new(&connection, owner.as_str(), request_path.as_str(), REQUEST)
        .await
        .map_err(|_| PortalFailure::RequestFailed)?;
    let mut responses = request
        .receive_signal("Response")
        .await
        .map_err(|_| PortalFailure::RequestFailed)?;
    let options = HashMap::from([("handle_token", Value::from(token.as_str()))]);
    submit(cancellation, || async {
        // OpenURI's method reply is only the handle. Response is the desktop's
        // acknowledgement. Subscribe first so an immediate response cannot race.
        let handle: OwnedObjectPath = portal
            .call("OpenURI", &("", target.as_str(), options))
            .await
            .map_err(|_| PortalFailure::RequestFailed)?;
        if handle.as_str() != request_path {
            return Err(PortalFailure::RequestFailed);
        }
        let response = responses.next().await.ok_or(PortalFailure::RequestFailed)?;
        let (code, _): (u32, HashMap<String, OwnedValue>) = response
            .body()
            .deserialize()
            .map_err(|_| PortalFailure::RequestFailed)?;
        Ok(portal_response(code))
    })
    .await
}

async fn submit<F: std::future::Future<Output = Result<ExternalWebLaunch, PortalFailure>>>(
    cancellation: &CancellationToken,
    issue: impl FnOnce() -> F,
) -> Result<ExternalWebLaunch, PortalFailure> {
    check_cancellation(cancellation).map_err(PortalFailure::Runtime)?;
    issue().await
}

fn check_cancellation(cancellation: &CancellationToken) -> Result<(), RuntimeError> {
    if cancellation.is_cancelled() {
        return Err(ExecutionServiceError::Cancelled.into_runtime_error());
    }
    Ok(())
}

fn portal_response(code: u32) -> ExternalWebLaunch {
    if code == 0 {
        ExternalWebLaunch::Opened
    } else {
        // The portal reports both a dismissed chooser and an unsuccessful
        // request without a missing-handler reason. Never infer one from it.
        ExternalWebLaunch::LaunchFailed
    }
}

#[cfg(test)]
mod tests;
