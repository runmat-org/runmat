use super::*;
use futures::executor::block_on;
use std::io::Read;

#[test]
fn borrowed_absolute_source_keeps_exact_provider_without_cwd_lookup() {
    let original = Arc::new(fs::MemoryFsProvider::with_current_dir("/unrelated"));
    original
        .write_project_path("/selected/numbers.csv", b"1,2\n")
        .expect("original source");
    let provider: Arc<dyn FsProvider> = original;
    let path = Path::new("/selected/numbers.csv");
    let selected = BorrowedTabularReadPath::capture_absolute_on(provider, path)
        .expect("absolute path does not consult virtual CWD");
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir("/other"));
    replacement
        .write_project_path(path, b"9,9\n")
        .expect("replacement source");
    let _lock = fs::provider_override_lock();
    let _restore = fs::replace_provider(replacement);
    let mut source = block_on(selected.open_bounded_input())
        .expect("original owner read")
        .expect("bounded source");
    let mut bytes = Vec::new();
    source.read_to_end(&mut bytes).expect("direct read");
    assert_eq!(bytes, b"1,2\n");
    assert_eq!(selected.path(), path);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn native_selected_source_retains_real_opened_extent_for_same_stage_promotion() {
    use crate::context::host_effect::{HostEffectStageReservation, ManagedHostEffectLedger};

    let directory = tempfile::tempdir().expect("isolated native fixture");
    let source_path = directory.path().join("numbers.csv");
    std::fs::write(&source_path, b"1,2\n3,4\n").expect("fixture payload");
    let provider: Arc<dyn FsProvider> = Arc::new(fs::NativeFsProvider);
    let selected = TabularFsPath {
        lease: fs::capture_resource_lease(provider.clone()),
        provider,
        path: source_path,
    };
    let ledger = ManagedHostEffectLedger::new(8);
    let stage = ledger.reserve_stage(4).expect("pre-open prefix envelope");
    let mut source = block_on(selected.open_bounded_input())
        .expect("original native owner")
        .expect("direct opened source");
    assert_eq!(source.opened_extent(), 8);
    stage
        .promote_scan_envelope(source.opened_extent())
        .expect("same authority promotes after opened extent");
    let mut content = [0; 8];
    source
        .read_exact(&mut content)
        .expect("direct bounded read");
    assert_eq!(&content, b"1,2\n3,4\n");
    assert_eq!(ledger.snapshot().live_reserved_bytes, 8);
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

fn selected_directory() -> &'static str {
    "/tabular-selected"
}

fn replacement_directory() -> &'static str {
    "/tabular-replacement"
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn path_owner_keeps_provider_and_relative_directory_across_await() {
    let _lock = fs::provider_override_lock();
    let selected = Arc::new(fs::MemoryFsProvider::with_current_dir(selected_directory()));
    selected
        .write_project_path(Path::new(selected_directory()).join("a.csv"), b"1,2\n")
        .expect("selected file");
    let replacement = Arc::new(fs::MemoryFsProvider::with_current_dir(
        replacement_directory(),
    ));
    replacement
        .write_project_path(Path::new(replacement_directory()).join("a.csv"), b"9,8\n")
        .expect("replacement file");
    let _selected = fs::replace_provider(selected);
    fs::set_current_dir(selected_directory()).expect("selected cwd");
    let owner = TabularFsOwner::capture(None).expect("capture before suspension");
    let _replacement = fs::replace_provider(replacement);
    fs::set_current_dir(replacement_directory()).expect("replacement cwd");
    let path = owner.path(PathBuf::from("a.csv")).expect("selected path");
    assert_eq!(path.path(), Path::new(selected_directory()).join("a.csv"));
    assert_eq!(
        block_on(path.metadata()).expect("selected metadata").len(),
        4
    );
    let mut opened = block_on(path.open_read()).expect("original owner");
    let mut content = Vec::new();
    opened
        .read_to_end(&mut content)
        .expect("read selected file");
    assert_eq!(content, b"1,2\n");
}
