use super::*;

#[test]
fn configured_root_has_precedence() {
    assert_eq!(
        select(
            Some(PathBuf::from("configured")),
            Some(PathBuf::from("bin/runmat")),
            Some(PathBuf::from("working")),
        ),
        PathBuf::from("configured")
    );
}

#[test]
fn executable_parent_precedes_working_directory() {
    assert_eq!(
        select(
            None,
            Some(PathBuf::from("install/bin/runmat")),
            Some(PathBuf::from("working")),
        ),
        PathBuf::from("install/bin")
    );
}

#[test]
fn working_directory_and_dot_are_ordered_fallbacks() {
    assert_eq!(
        select(None, None, Some(PathBuf::from("working"))),
        PathBuf::from("working")
    );
    assert_eq!(select(None, None, None), PathBuf::from("."));
}

#[test]
fn configured_factory_root_never_substitutes_implicit_cwd() {
    use runmat_filesystem::FsPathNamespace::NativeOs;
    #[cfg(windows)]
    let cwd = Path::new("C:\\working");
    #[cfg(not(windows))]
    let cwd = Path::new("/working");
    assert_eq!(select_factory(NativeOs, None, None, cwd), None);
    assert_eq!(
        select_factory(NativeOs, Some(PathBuf::from("configured")), None, cwd),
        Some(cwd.join("configured"))
    );
}

#[test]
fn factory_root_is_admitted_only_in_its_provider_namespace() {
    use runmat_filesystem::FsPathNamespace::VirtualRooted;
    // A Windows executable folder names nothing in a virtual namespace,
    // on every host OS.
    for executable in [
        r"E:\ci\target\debug\deps\runmat.exe",
        r"\\?\E:\ci\target\debug\deps\runmat.exe",
        r"\\server\share\bin\runmat.exe",
    ] {
        assert_eq!(
            select_factory(
                VirtualRooted,
                None,
                Some(PathBuf::from(executable)),
                Path::new("/w")
            ),
            None,
            "{executable}"
        );
    }
    assert_eq!(
        select_factory(
            VirtualRooted,
            None,
            Some(PathBuf::from("/opt/runmat/bin/runmat")),
            Path::new("/w")
        ),
        Some(PathBuf::from("/opt/runmat/bin"))
    );
    assert_eq!(
        select_factory(
            VirtualRooted,
            Some(PathBuf::from("install")),
            None,
            Path::new("/w")
        ),
        Some(Path::new("/w").join("install"))
    );
}
