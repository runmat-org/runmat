use super::*;

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn warm_spec_lookup_borrows_without_inventory_traversal() {
    let sample = super::super::builtin_fusion_spec_registrations()
        .next()
        .unwrap();
    let first = with_registrations(sample.builtin_path, |entries| entries.as_ptr());
    let before = INVENTORY_TRAVERSALS.with(std::cell::Cell::get);
    for _ in 0..64 {
        with_registrations(sample.builtin_path, |entries| {
            assert!(!entries.is_empty());
            assert_eq!(entries.as_ptr(), first);
        });
    }
    assert_eq!(INVENTORY_TRAVERSALS.with(std::cell::Cell::get), before);
}

#[test]
fn late_spec_registration_retains_duplicates_after_early_miss() {
    let sample = super::super::builtin_fusion_spec_registrations()
        .next()
        .unwrap();
    let mut index = Vec::new();
    assert!(matching(&index, sample.builtin_path).is_empty());
    insert(&mut index, sample);
    assert_eq!(matching(&index, sample.builtin_path).len(), 1);
    insert(&mut index, sample);
    assert_eq!(matching(&index, sample.builtin_path).len(), 2);
    assert!(matching(&index, "missing-physical-owner").is_empty());
}
