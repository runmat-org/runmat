use super::*;

#[test]
fn a_second_read_of_the_same_bytes_reuses_the_import() {
    let mut cache = ImportedAssetCache::new(2);
    let key = ImportedAssetKey::new("a.step", b"one", &1);
    assert!(cache.get(&key).is_none());
    cache.insert(key.clone(), "asset-a");
    assert_eq!(
        *cache
            .get(&ImportedAssetKey::new("a.step", b"one", &1))
            .unwrap(),
        "asset-a"
    );
}

#[test]
fn changed_bytes_or_options_import_again_and_replace_the_stale_entry() {
    let mut cache = ImportedAssetCache::new(4);
    cache.insert(ImportedAssetKey::new("a.step", b"one", &1), "old");
    assert!(cache
        .get(&ImportedAssetKey::new("a.step", b"two", &1))
        .is_none());
    assert!(cache
        .get(&ImportedAssetKey::new("a.step", b"one", &2))
        .is_none());
    cache.insert(ImportedAssetKey::new("a.step", b"two", &1), "new");
    assert_eq!(cache.len(), 1);
    assert!(cache
        .get(&ImportedAssetKey::new("a.step", b"one", &1))
        .is_none());
}

#[test]
fn the_least_recently_used_import_goes_first() {
    let mut cache = ImportedAssetCache::new(2);
    let a = ImportedAssetKey::new("a.step", b"a", &());
    let b = ImportedAssetKey::new("b.step", b"b", &());
    let c = ImportedAssetKey::new("c.step", b"c", &());
    cache.insert(a.clone(), 1);
    cache.insert(b.clone(), 2);
    assert!(cache.get(&a).is_some());
    cache.insert(c.clone(), 3);
    assert!(cache.get(&b).is_none());
    assert!(cache.get(&a).is_some() && cache.get(&c).is_some());
}
