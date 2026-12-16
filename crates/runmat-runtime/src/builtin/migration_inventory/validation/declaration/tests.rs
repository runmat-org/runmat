use super::*;

#[test]
fn compiler_source_paths_are_canonical_across_host_separators() {
    assert_eq!(
        canonical_compiler_source_path(r"C:\work\runmat\crates\runmat-runtime\src\builtins\foo.rs"),
        "crates/runmat-runtime/src/builtins/foo.rs"
    );
    assert_eq!(
        canonical_compiler_source_path("src/builtins/foo.rs"),
        "crates/runmat-runtime/src/builtins/foo.rs"
    );
}

#[test]
fn declaration_paths_must_agree_after_crate_normalization() {
    let mut errors = Vec::new();
    validate_registration_provenance(
        &mut errors,
        "implementation_provenance",
        "foo",
        "crates/runmat-runtime/src/builtins/foo.rs",
        "runmat_runtime::builtins::foo",
        "crate::builtins::other",
        Some("foo_builtin"),
    );
    assert!(errors.iter().any(|error| error.message.contains("differs")));
}

#[test]
fn declaration_modules_may_live_below_the_builtin_scope() {
    let mut errors = Vec::new();
    validate_registration_provenance(
        &mut errors,
        "implementation_provenance",
        "foo",
        "crates/runmat-runtime/src/builtins/foo/implementation.rs",
        "runmat_runtime::builtins::foo::implementation",
        "crate::builtins::foo",
        Some("foo_builtin"),
    );
    assert!(errors.is_empty());
}
