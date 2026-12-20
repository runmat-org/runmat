use super::*;

#[test]
fn exact_spec_owner_with_wrong_registration_path_is_invalid() {
    let mut errors = Vec::new();
    let mut findings = Vec::new();
    let callable_names = BTreeSet::from(["foo"]);
    let provenance = [ImplementationProvenanceRecord {
        name: "foo",
        binding_variant: Some("default"),
        source_file: "crates/runmat-runtime/src/builtins/math/foo.rs".into(),
        module_path: "runmat_runtime::builtins::math::foo",
        function: "foo_builtin",
        builtin_path: "builtins::math::foo",
        authority: "canonical_binding",
    }];
    let owner = SpecOwnerRecord::ExactBuiltin {
        identity: runmat_builtins::BuiltinCatalogIdentity { name: "foo" },
    };

    validate_specs(
        &mut errors,
        &mut findings,
        "gpu_spec_registry",
        [(
            "foo",
            "FOO_GPU_SPEC",
            "crates/runmat-runtime/src/builtins/math/bar.rs",
            "runmat_runtime::builtins::math::bar",
            "builtins::math::bar",
            &owner,
        )],
        &callable_names,
        &provenance,
    );

    assert!(findings.is_empty());
    assert!(errors.iter().any(|error| {
        error.identity.as_deref() == Some("foo")
            && error
                .message
                .contains("no compiled implementation provenance")
    }));
}
