use super::*;
use futures::executor::block_on;
use runmat_execution::{CancellationReason, CancellationSource};
use std::{ffi::OsStr, os::unix::net::UnixListener};

#[test]
fn linux_desktop_rejects_forwarded_displays_and_non_socket_paths() {
    assert_eq!(x11_socket_name(":0"), Some("X0".into()));
    assert_eq!(x11_socket_name("unix:22.1"), Some("X22".into()));
    for display in [
        "",
        ":1.",
        "tcp:0",
        "localhost:10.0",
        "example.test:0",
        ":../bus",
    ] {
        assert_eq!(x11_socket_name(display), None);
    }
    assert_eq!(
        wayland_socket_name(OsStr::new("wayland-1")),
        Some("wayland-1")
    );
    for display in ["wayland-foo", "wayland-", "/tmp/wayland-0", "../wayland-0"] {
        assert_eq!(wayland_socket_name(OsStr::new(display)), None);
    }
    let expected_bus = "unix:path=/run/user/1000/bus";
    assert!(uses_local_session_bus(None, expected_bus));
    assert!(uses_local_session_bus(
        Some(OsStr::new(expected_bus)),
        expected_bus
    ));
    assert!(uses_local_session_bus(
        Some(OsStr::new(
            "unix:path=/run/user/1000/bus,guid=abcdef0123456789abcdef0123456789"
        )),
        expected_bus,
    ));
    for other in [
        "unix:path=/run/user/1001/bus",
        "unix:path=/tmp/dbus",
        "unix:path=/run/user/1000/bus;tcp:host=localhost,port=12345",
        "unix:path=/run/user/1000/bus,guid=short",
    ] {
        assert!(!uses_local_session_bus(
            Some(OsStr::new(other)),
            expected_bus
        ));
    }

    let directory = tempfile::tempdir().unwrap();
    let bus = directory.path().join("bus");
    let _listener = UnixListener::bind(&bus).unwrap();
    let socket_uid = fs::symlink_metadata(&bus).unwrap().uid();
    assert!(owned_socket(&bus, Some(socket_uid)));
    assert!(!owned_socket(&bus, Some(socket_uid.wrapping_add(1))));
    let alias = directory.path().join("alias");
    std::os::unix::fs::symlink(&bus, &alias).unwrap();
    assert!(!owned_socket(&alias, None));
    assert!(!owned_socket(directory.path(), None));
}

#[test]
fn linux_portal_requires_an_acknowledgement_and_uses_original_cancellation() {
    assert_eq!(portal_response(0), ExternalWebLaunch::Opened);
    for code in [1, 2, 99] {
        assert_eq!(portal_response(code), ExternalWebLaunch::LaunchFailed);
    }
    let source = CancellationSource::new();
    let original = source.token();
    let result = block_on(submit(&original, || async { Ok(portal_response(0)) }));
    assert!(matches!(result, Ok(ExternalWebLaunch::Opened)));
    // Simulate cancellation during desktop handler lookup. Even constructing
    // the OpenURI operation would be an invalid new effect at this point.
    source.cancel(CancellationReason::User);
    let result = block_on(submit(
        &original,
        || -> std::future::Ready<Result<ExternalWebLaunch, PortalFailure>> {
            panic!("pre-submit cancellation reached the desktop");
        },
    ));
    let Err(PortalFailure::Runtime(error)) = result else {
        panic!("expected typed cancellation");
    };
    assert!(runmat_runtime::runtime_error::error_has_control_cancellation_origin(&error));
}
