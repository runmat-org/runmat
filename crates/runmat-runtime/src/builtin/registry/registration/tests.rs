use super::*;

fn selected() -> RuntimeBuiltinBinding {
    crate::builtins::wasm_registry::register_all();
    super::super::runtime_builtin_bindings_by_name("strcmp")[0]
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn selected_live_registration_witness_matches_exact_binding() {
    crate::builtins::wasm_registry::register_all();
    let row = registered_runtime_builtin_bindings_by_name("strcmp")
        .into_iter()
        .next()
        .expect("compiled strcmp binding");
    assert_eq!(row.binding().identity, selected().identity);
    assert!(std::ptr::fn_addr_eq(
        row.binding().implementation,
        selected().implementation
    ));
    assert!(row.registration().is_current());
    assert!(row.registration().certifies(row.binding()));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn checked_mutation_revokes_pending_witness_even_for_same_binding() {
    let binding = selected();
    let mut index = RegistrationIndex::default();
    index.insert(binding);
    let witness = matching(&index.entries, index.generation, "strcmp")[0].registration();
    assert!(witness.is_current_in(&index.entries, index.generation));
    let before = witness.session_generation();
    index.insert(binding);
    assert!(!witness.is_current_in(&index.entries, index.generation));
    let after = matching(&index.entries, index.generation, "strcmp")[0]
        .registration()
        .session_generation();
    assert_ne!(before, after);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn duplicate_rows_have_distinct_selected_registration_witnesses() {
    let binding = selected();
    let mut index = RegistrationIndex::default();
    index.insert(binding);
    index.insert(binding);
    let rows = matching(&index.entries, index.generation, "strcmp");
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|row| row
        .registration()
        .is_current_in(&index.entries, index.generation)));
    assert_ne!(
        rows[0].registration().session_generation(),
        rows[1].registration().session_generation()
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn witness_rejects_foreign_identity_and_implementation() {
    fn other_layout() -> Result<u64, crate::context::host_allocation::HostAllocationError> {
        Ok(1)
    }
    let binding = selected();
    let row = registered_runtime_builtin_bindings_by_name("strcmp")
        .into_iter()
        .next()
        .expect("compiled strcmp binding");
    let mut other_identity = binding;
    other_identity.identity.variant = "foreign";
    assert!(!row.registration().certifies(other_identity));
    let other_implementation = super::super::runtime_builtin_bindings_by_name("strcmpi")[0];
    let mut foreign_code = binding;
    foreign_code.implementation = other_implementation.implementation;
    assert!(!row.registration().certifies(foreign_code));
    let mut foreign_layout = binding;
    foreign_layout.continuation_layout = Some(other_layout);
    assert!(!row.registration().certifies(foreign_layout));
    let mut foreign_provenance = binding;
    foreign_provenance.provenance = None;
    assert!(!row.registration().certifies(foreign_provenance));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn exhausted_generation_does_not_mutate_registration_index() {
    let binding = selected();
    let mut index = RegistrationIndex {
        entries: vec![binding],
        generation: u64::MAX,
    };
    assert!(!index.try_insert(binding));
    assert_eq!(index.generation, u64::MAX);
    assert_eq!(index.entries.len(), 1);
    assert!(std::ptr::fn_addr_eq(
        index.entries[0].implementation,
        binding.implementation
    ));
}
