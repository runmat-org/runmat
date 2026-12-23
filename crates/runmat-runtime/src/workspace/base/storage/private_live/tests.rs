use super::*;

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn empty_root_aba_rejects_stale_pair_without_changing_either_owner() {
    let mut canonical = PrivateLiveStorage::empty(None).unwrap();
    let mut projection = canonical.clone();
    let stale_projection = projection.prepare_clear(None).unwrap();
    let stale_canonical = canonical
        .prepare_adopt_pruned(None, &stale_projection)
        .unwrap();

    let created = projection
        .prepare_local(
            None,
            WorkspaceName::unbounded("x"),
            RootedWorkspaceEntry::new(Value::Num(1.0)).unwrap(),
        )
        .unwrap();
    let owner_created = canonical.prepare_adopt_pruned(None, &created).unwrap();
    drop(
        PrivateLiveStorage::install_pair_checked(
            &mut canonical,
            &mut projection,
            owner_created,
            created,
        )
        .unwrap(),
    );
    {
        let mut locals = projection.iter_local();
        assert!(matches!(locals.next(), Some(("x", Value::Num(value))) if *value == 1.0));
        assert!(locals.next().is_none());
        assert!(projection.global_names().next().is_none());
    }
    let removed = projection
        .prepare_remove(None, WorkspaceName::unbounded("x"))
        .unwrap();
    let owner_removed = canonical.prepare_adopt_pruned(None, &removed).unwrap();
    drop(
        PrivateLiveStorage::install_pair_checked(
            &mut canonical,
            &mut projection,
            owner_removed,
            removed,
        )
        .unwrap(),
    );
    assert!(canonical.tree.is_empty() && projection.tree.is_empty());
    assert!(projection.value("x").is_none());
    assert!(projection.iter_local().next().is_none());
    assert!(projection.global_names().next().is_none());
    let revision = canonical.revision();
    let epoch = canonical.epoch();

    let stale = PrivateLiveStorage::install_pair_checked(
        &mut canonical,
        &mut projection,
        stale_canonical,
        stale_projection,
    );
    assert!(stale.is_err());
    drop(stale);
    assert_eq!(canonical.revision(), revision);
    assert_eq!(projection.revision(), revision);
    assert_eq!(canonical.epoch(), epoch);
    assert_eq!(projection.epoch(), epoch);
    assert!(projection.value("x").is_none());
}
