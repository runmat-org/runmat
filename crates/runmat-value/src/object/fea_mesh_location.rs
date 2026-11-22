//! Local-only location of a supplied mesh in a native host's filesystem.
//! Debug and portable object encodings never include the private host path.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, Weak},
};

#[derive(Clone)]
pub struct FeaMeshLocation(Arc<Origin>);

struct Origin {
    session: Weak<()>,
    provider: Weak<dyn Send + Sync>,
    provider_revision: Option<[u8; 32]>,
    descriptor: PathBuf,
    selected_path: PathBuf,
}

impl FeaMeshLocation {
    pub fn new(
        session: Weak<()>,
        provider: Weak<dyn Send + Sync>,
        provider_revision: Option<[u8; 32]>,
        descriptor: PathBuf,
        selected_path: PathBuf,
    ) -> Self {
        Self(Arc::new(Origin {
            session,
            provider,
            provider_revision,
            descriptor,
            selected_path,
        }))
    }

    pub fn descriptor(&self) -> &Path {
        &self.0.descriptor
    }

    pub fn same_location(&self, other: &Self) -> bool {
        self.0.session.ptr_eq(&other.0.session)
            && self.0.provider.ptr_eq(&other.0.provider)
            && self.0.provider_revision == other.0.provider_revision
            && self.0.descriptor == other.0.descriptor
            && self.0.selected_path == other.0.selected_path
    }

    pub fn select(
        &self,
        session: &Weak<()>,
        provider: &Weak<dyn Send + Sync>,
        provider_revision: Option<[u8; 32]>,
    ) -> Option<&Path> {
        (self.0.session.strong_count() != 0
            && self.0.session.ptr_eq(session)
            && self.0.provider.strong_count() != 0
            && self.0.provider.ptr_eq(provider)
            && self.0.provider_revision == provider_revision)
            .then_some(self.0.selected_path.as_path())
    }
}

impl fmt::Debug for FeaMeshLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FeaMeshLocation(..)")
    }
}

impl PartialEq for FeaMeshLocation {
    fn eq(&self, other: &Self) -> bool {
        self.same_location(other)
    }
}
