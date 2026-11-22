use super::*;
use futures::executor::block_on;
use std::cell::Cell;
use std::{
    ffi::OsStr,
    os::unix::{
        fs::{MetadataExt, PermissionsExt},
        net::UnixListener,
    },
};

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

    // Model the owner-only permissions of an actual XDG runtime directory.
    let directory = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir()
        .unwrap();
    let bus = directory.path().join("bus");
    let _listener = UnixListener::bind(&bus).unwrap();
    let socket_uid = fs::symlink_metadata(&bus).unwrap().uid();
    assert!(owned_socket(&bus, Some(socket_uid)));
    assert!(!owned_socket(&bus, Some(socket_uid.wrapping_add(1))));
    let alias = directory.path().join("alias");
    std::os::unix::fs::symlink(&bus, &alias).unwrap();
    assert!(!owned_socket(&alias, None));
    assert!(!owned_socket(directory.path(), None));

    let selected = LocalPortal {
        runtime: directory.path().to_path_buf(),
        bus: bus.clone(),
        uid: socket_uid,
        directory_identity: owned_runtime_directory(directory.path(), socket_uid).unwrap(),
        bus_identity: owned_socket_identity(&bus, Some(socket_uid)).unwrap(),
    };
    assert!(selected.is_current());
    // A same-user socket at the same name is still a different bus selection.
    fs::rename(&bus, directory.path().join("original")).unwrap();
    let _replacement = UnixListener::bind(&bus).unwrap();
    assert!(!selected.is_current());
}

#[test]
fn linux_portal_requires_an_acknowledgement_and_uses_original_cancellation() {
    assert_eq!(portal_response(0), LaunchOutcome::Submitted);
    for code in [1, 2, 99] {
        assert_eq!(portal_response(code), LaunchOutcome::Rejected);
    }
    let retired = Cell::new(false);
    let authorize = || {
        if retired.get() {
            Err(OpenFailure::Authorization("original invocation retired"))
        } else {
            Ok(())
        }
    };
    let result = block_on(submit(authorize, || async { Ok(portal_response(0)) }));
    assert!(matches!(result, Ok(LaunchOutcome::Submitted)));
    // Cancellation while looking up the handler must prevent submission.
    retired.set(true);
    let result = block_on(submit(
        authorize,
        || -> std::future::Ready<Result<LaunchOutcome, OpenFailure<&str>>> {
            panic!("retired launch reached the desktop")
        },
    ));
    assert!(matches!(
        result,
        Err(OpenFailure::Authorization("original invocation retired"))
    ));
}

#[test]
fn linux_portal_file_uses_an_fd_and_a_chooser_capable_version() {
    let document = tempfile::tempfile().unwrap();
    let uri = url::Url::parse("https://example.test/").unwrap();
    assert_eq!(PortalTarget::Uri(&uri).minimum_version(), 1);
    assert_eq!(PortalTarget::File(&document).minimum_version(), 3);

    // In D-Bus, a file descriptor is a distinct type, not a numeric or
    // string spelling of an OS path.
    fn signature<T: zbus::zvariant::Type>(_: T) -> &'static zbus::zvariant::Signature {
        T::SIGNATURE
    }
    assert_eq!(signature(Fd::from(document.as_fd())).to_string(), "h");
}
