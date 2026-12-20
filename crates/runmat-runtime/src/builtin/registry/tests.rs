use super::*;

#[test]
fn canonical_catalog_and_runtime_bindings_join_one_to_one() {
    let errors = validate_runtime_builtin_registry();
    assert!(errors.is_empty(), "{errors:#?}");
    assert_eq!(runtime_builtin_bindings_by_name("full").len(), 1);
    assert!(runmat_builtins::builtin_function_by_name("full").is_none());
}

#[test]
fn max_dispatch_identity_has_exactly_one_canonical_default_binding() {
    let entry = &runmat_builtins::MAX_CATALOG_ENTRY;
    assert_eq!(entry.identity.name, "max");
    assert_eq!(
        entry.bindings,
        runmat_builtins::REQUIRED_DEFAULT_BINDING.as_slice()
    );
    let bindings = runtime_builtin_bindings_by_name(entry.identity.name);
    assert_eq!(bindings.len(), 1);
    assert_eq!(
        bindings[0].identity,
        entry.binding_identity(&entry.bindings[0])
    );
    assert!(runmat_builtins::builtin_function_by_name(entry.identity.name).is_none());

    let observed =
        crate::dispatcher::call_builtin(entry.identity.name, &[runmat_value::Value::Num(5.0)])
            .expect("dispatch canonical max");
    assert_eq!(observed, runmat_value::Value::Num(5.0));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn warm_binding_lookup_borrows_without_inventory_traversal() {
    let first = with_runtime_builtin_bindings_by_name("sin", |entries| {
        assert_eq!(entries.len(), 1);
        entries.as_ptr()
    });
    let before = INVENTORY_TRAVERSALS.with(std::cell::Cell::get);
    for _ in 0..64 {
        with_runtime_builtin_bindings_by_name("SIN", |entries| {
            assert_eq!(entries.as_ptr(), first);
            assert_eq!(entries.len(), 1);
        });
    }
    assert_eq!(INVENTORY_TRAVERSALS.with(std::cell::Cell::get), before);
}

#[test]
fn binding_range_retains_duplicates_and_retry_order() {
    let binding = runtime_builtin_bindings_by_name("sin")[0];
    let mut upper = binding;
    upper.identity.builtin.name = "SIN";
    let mut other = binding;
    other.identity.builtin.name = "z_other";
    let mut entries = vec![other, upper, binding, binding];
    entries.sort_by(|left, right| {
        compare_names(left.identity.builtin.name, right.identity.builtin.name)
    });
    let found = matching_bindings(&entries, "sIn");
    assert_eq!(found.len(), 3);
    assert_eq!(found[0].identity.builtin.name, "SIN");
    assert_eq!(found[1].identity.builtin.name, "sin");
    assert!(matching_bindings(&entries, "missing").is_empty());
}

#[test]
fn late_binding_registration_refreshes_early_miss_and_duplicates() {
    let binding = runtime_builtin_bindings_by_name("sin")[0];
    let mut entries = Vec::new();
    assert!(matching_bindings(&entries, "SIN").is_empty());
    insert_binding(&mut entries, binding);
    assert_eq!(matching_bindings(&entries, "SIN").len(), 1);
    insert_binding(&mut entries, binding);
    assert_eq!(matching_bindings(&entries, "SIN").len(), 2);
}

#[test]
fn indexed_binding_lookup_matches_inventory_case_alias_and_order() {
    let inventory = runtime_builtin_bindings();
    let names = inventory
        .iter()
        .map(|entry| entry.identity.builtin.name)
        .chain(
            runmat_builtins::builtin_catalog_aliases()
                .iter()
                .map(|entry| entry.alias.name),
        );
    for name in names {
        for spelling in [name.to_owned(), name.to_ascii_uppercase()] {
            let expected: Vec<_> = inventory
                .iter()
                .filter(|entry| entry.identity.builtin.name.eq_ignore_ascii_case(&spelling))
                .collect();
            with_runtime_builtin_bindings_by_name(&spelling, |actual| {
                assert_eq!(actual.len(), expected.len(), "{spelling}");
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.identity, expected.identity);
                    assert!(std::ptr::fn_addr_eq(
                        actual.implementation,
                        expected.implementation
                    ));
                }
            });
        }
    }
}
