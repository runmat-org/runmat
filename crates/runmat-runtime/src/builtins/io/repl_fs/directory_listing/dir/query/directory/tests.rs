use super::super::selection::from_text;
use super::*;
use runmat_filesystem::{self as vfs, MemoryFsProvider};
use std::sync::Arc;

#[test]
fn captured_virtual_provider_survives_global_provider_swap() {
    let _lock = runmat_filesystem::provider_override_lock();
    let memory = Arc::new(MemoryFsProvider::with_current_dir("/workspace"));
    memory
        .write_project_path("/workspace/virtual.txt", b"owned")
        .expect("virtual file");
    let captured = vfs::with_provider_override(memory, || {
        DirFilesystem::capture().expect("capture selected provider and cwd")
    });
    let records = futures::executor::block_on(from_text(&captured, "."))
        .expect("list through retained provider");
    assert!(records.iter().any(|record| record.name == "virtual.txt"));
}
