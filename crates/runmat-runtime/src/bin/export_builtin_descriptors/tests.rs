use super::{exports_entry, exports_policy, validate_unique_names, BuiltinCompletionPolicy};

#[test]
fn default_export_is_public_only_and_explicit_export_includes_all_policies() {
    for (policy, publicly_exported) in [
        (BuiltinCompletionPolicy::Public, true),
        (BuiltinCompletionPolicy::MethodOnly, false),
        (BuiltinCompletionPolicy::HiddenInternal, false),
    ] {
        assert_eq!(exports_policy(policy, false), publicly_exported);
        assert!(exports_policy(policy, true));
    }
}

#[test]
fn fixture_descriptors_remain_private_even_with_non_public_export() {
    let fixture = runmat_builtins::builtin_catalog_entry_by_name("OverIdx.subsref")
        .expect("canonical fixture descriptor");
    assert!(!exports_entry(fixture, false));
    assert!(!exports_entry(fixture, true));
}

#[test]
fn duplicate_registrations_cannot_produce_an_ambiguous_catalog() {
    assert!(validate_unique_names(["dir", "fileparts"]).is_ok());
    assert_eq!(
        validate_unique_names(["dir", "fileparts", "dir"]),
        Err("duplicate builtin descriptor registration: dir".into())
    );
    assert!(validate_unique_names([]).is_ok());
}
