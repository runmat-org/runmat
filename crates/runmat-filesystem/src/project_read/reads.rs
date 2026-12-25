use std::{
    collections::BTreeSet,
    path::{Component, Path},
    sync::{Arc, Mutex, PoisonError},
};

/// The files of a project that a session read or looked for. What the session computed can be
/// different once one of them changes, appears or disappears. Clones share one list.
#[derive(Clone, Debug, Default)]
pub struct ProjectReads(Arc<Mutex<BTreeSet<String>>>);

impl ProjectReads {
    /// The paths from the project's folder, each once: `/data/lift.csv` for a file, found or not,
    /// and `/data/` for a folder whose entries were listed.
    pub fn paths(&self) -> Vec<String> {
        let paths = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        paths.iter().cloned().collect()
    }

    /// Notes the file at `inside`, a path from the project's folder.
    pub fn note_file(&self, inside: &Path) {
        self.note(steps(inside));
    }

    pub(super) fn note_listing(&self, inside: &Path) {
        let mut path = steps(inside);
        path.push('/');
        self.note(path);
    }

    fn note(&self, path: String) {
        // The project's own folder is no file.
        if !path.is_empty() {
            let mut paths = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            paths.insert(path);
        }
    }
}

/// The steps of `inside`, each after a slash on every system.
fn steps(inside: &Path) -> String {
    let mut path = String::new();
    for part in inside.components() {
        if let Component::Normal(name) = part {
            path.push('/');
            path.push_str(&name.to_string_lossy());
        }
    }
    path
}
