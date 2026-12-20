use super::*;
use runmat_filesystem::MemoryFsProvider;
use std::sync::Arc;

#[test]
fn retired_provider_entries_release_their_handles() {
    let provider = Arc::new(MemoryFsProvider::with_current_dir("/reuse"));
    let provider_dyn: Arc<dyn FsProvider> = provider;
    let provider_lease = Arc::downgrade(&provider_dyn);
    let identity = FigureArchiveIdentity {
        session: ReuseSession::Ambient,
        provider: Arc::as_ptr(&provider_dyn) as *const () as usize,
        canonical_path: PathBuf::from("/reuse/figure.fig"),
    };
    remember_figures(
        None,
        identity.clone(),
        provider_lease,
        &[FigureHandle::from(1)],
    );

    drop(provider_dyn);

    assert!(reusable_figures(&identity).is_none());
    assert!(!registry()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains_key(&identity));
}
