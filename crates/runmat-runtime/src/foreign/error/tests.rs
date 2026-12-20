use super::*;

#[test]
fn foreign_identifier_keeps_original_host_cause() {
    let error = foreign_error_with_source(
        ForeignErrorKind::LoadFailed,
        std::io::Error::new(std::io::ErrorKind::NotFound, "missing native library"),
    );
    assert_eq!(error.identifier(), Some("RunMat:Foreign:LoadFailed"));
    assert!(std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<std::io::Error>())
        .is_some());
}
