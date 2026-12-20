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
mod tests;
