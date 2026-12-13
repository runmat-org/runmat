//! Grant-free identity of the workspace a provider serves.
//!
//! A host can install several provider objects over one workspace: the browser
//! reinstalls its provider when a project is resolved again, and a package-mount
//! view wraps the workspace provider with read-only package mounts. Products
//! derived from captured workspace bytes (for example a checked FEA source) are
//! keyed by this identity, so replacing the provider object over the same
//! workspace keeps them, and a different workspace never sees them.
//!
//! The identity carries no filesystem operations and never keeps a provider
//! selected or alive. It may only be compared with another identity.
use crate::FsProvider;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Weak,
};

/// A workspace token that a provider reports through
/// [`FsProvider::workspace_token`]. Every provider object over the same
/// workspace reports an equal token. Tokens are allocated once and never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceToken(pub(crate) u64);

impl WorkspaceToken {
    /// Allocate a token that no other workspace in this process holds.
    pub fn unique() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Clone)]
enum Identity {
    /// The provider names no workspace token: only this provider object
    /// identifies its workspace.
    Provider(Weak<dyn Send + Sync>),
    Token(WorkspaceToken),
}

/// Identity of the workspace behind one provider. Two identities are equal
/// when both providers report the same [`WorkspaceToken`], or, for providers
/// without a token, when they are the same provider object.
#[derive(Clone)]
pub struct WorkspaceIdentity(Identity);

impl WorkspaceIdentity {
    pub fn of(provider: &Arc<dyn FsProvider>) -> Self {
        Self(match provider.workspace_token() {
            Some(token) => Identity::Token(token),
            None => Identity::Provider(crate::provider_path::provider_identity(provider)),
        })
    }

    /// The workspace of the provider selected for the current task: a selected
    /// invocation, an entered captured scope, or the installed provider.
    pub fn current() -> Self {
        Self::of(&crate::current_provider())
    }
}

impl PartialEq for WorkspaceIdentity {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Identity::Token(left), Identity::Token(right)) => left == right,
            (Identity::Provider(left), Identity::Provider(right)) => left.ptr_eq(right),
            _ => false,
        }
    }
}

impl Eq for WorkspaceIdentity {}

impl std::fmt::Debug for WorkspaceIdentity {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Identity::Token(token) => formatter
                .debug_tuple("WorkspaceIdentity")
                .field(token)
                .finish(),
            Identity::Provider(_) => formatter.write_str("WorkspaceIdentity(provider)"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DirEntry, FileHandle, FsMetadata, MemoryFsProvider, OpenFlags};
    use std::io;
    use std::path::{Path, PathBuf};

    struct Tokened(WorkspaceToken);

    #[async_trait::async_trait(?Send)]
    impl FsProvider for Tokened {
        fn workspace_token(&self) -> Option<WorkspaceToken> {
            Some(self.0)
        }
        fn open(&self, _: &Path, _: &OpenFlags) -> io::Result<Box<dyn FileHandle>> {
            unreachable!()
        }
        async fn read(&self, _: &Path) -> io::Result<Vec<u8>> {
            unreachable!()
        }
        async fn write(&self, _: &Path, _: &[u8]) -> io::Result<()> {
            unreachable!()
        }
        async fn remove_file(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn metadata(&self, _: &Path) -> io::Result<FsMetadata> {
            unreachable!()
        }
        async fn symlink_metadata(&self, _: &Path) -> io::Result<FsMetadata> {
            unreachable!()
        }
        async fn read_dir(&self, _: &Path) -> io::Result<Vec<DirEntry>> {
            unreachable!()
        }
        async fn canonicalize(&self, _: &Path) -> io::Result<PathBuf> {
            unreachable!()
        }
        async fn create_dir(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn create_dir_all(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn remove_dir(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn remove_dir_all(&self, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn rename(&self, _: &Path, _: &Path) -> io::Result<()> {
            unreachable!()
        }
        async fn set_readonly(&self, _: &Path, _: bool) -> io::Result<()> {
            unreachable!()
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn provider_objects_over_one_workspace_share_its_identity() {
        let token = WorkspaceToken::unique();
        let first: Arc<dyn FsProvider> = Arc::new(Tokened(token));
        let second: Arc<dyn FsProvider> = Arc::new(Tokened(token));
        let other: Arc<dyn FsProvider> = Arc::new(Tokened(WorkspaceToken::unique()));
        assert_eq!(
            WorkspaceIdentity::of(&first),
            WorkspaceIdentity::of(&second)
        );
        assert_ne!(WorkspaceIdentity::of(&first), WorkspaceIdentity::of(&other));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn providers_without_a_token_are_identified_by_the_provider_object() {
        let first: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
        let second: Arc<dyn FsProvider> = Arc::new(MemoryFsProvider::new());
        assert_eq!(
            WorkspaceIdentity::of(&first),
            WorkspaceIdentity::of(&first.clone())
        );
        assert_ne!(
            WorkspaceIdentity::of(&first),
            WorkspaceIdentity::of(&second)
        );
        let tokened: Arc<dyn FsProvider> = Arc::new(Tokened(WorkspaceToken::unique()));
        assert_ne!(
            WorkspaceIdentity::of(&first),
            WorkspaceIdentity::of(&tokened)
        );
    }
}
