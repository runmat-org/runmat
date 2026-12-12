//! Imported geometry kept for reuse, by file path, content digest and import options.
//!
//! An agent session selects, renders and measures the same file many times. Each call reads the
//! file's bytes again (cheap) and looks the import up here before running the CAD import and
//! tessellation (expensive). A changed file has another digest, so it imports again; an entry
//! never outlives the bytes it was made from.

use std::collections::VecDeque;
use std::sync::Arc;

/// What an imported asset was made from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedAssetKey {
    path: String,
    digest: [u8; 32],
    options: String,
}

impl ImportedAssetKey {
    /// The key of `bytes` read from `path` and imported with `options` (any value whose debug
    /// form names every option that changes the import).
    pub fn new(path: &str, bytes: &[u8], options: &impl std::fmt::Debug) -> Self {
        use sha2::{Digest as _, Sha256};
        Self {
            path: path.to_owned(),
            digest: Sha256::digest(bytes).into(),
            options: format!("{options:?}"),
        }
    }
}

/// The most recently used imports, at most `capacity` of them.
#[derive(Debug)]
pub struct ImportedAssetCache<T> {
    entries: VecDeque<(ImportedAssetKey, Arc<T>)>,
    capacity: usize,
}

impl<T> ImportedAssetCache<T> {
    pub const fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            capacity,
        }
    }

    /// The import made from `key`, now the most recently used.
    pub fn get(&mut self, key: &ImportedAssetKey) -> Option<Arc<T>> {
        let index = self.entries.iter().position(|(k, _)| k == key)?;
        let entry = self.entries.remove(index)?;
        let value = entry.1.clone();
        self.entries.push_back(entry);
        Some(value)
    }

    /// Keeps `value` as the import made from `key`, dropping the least recently used past
    /// capacity, and an older import of the same path (its file has changed).
    pub fn insert(&mut self, key: ImportedAssetKey, value: T) -> Arc<T> {
        self.entries
            .retain(|(k, _)| k.path != key.path || k.options != key.options);
        let value = Arc::new(value);
        if self.capacity == 0 {
            return value;
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((key, value.clone()));
        value
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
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
}
