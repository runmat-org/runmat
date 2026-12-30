//! Failed cumulative cleanup admission cannot delete a prefix of an owned attempt.
use super::*;

#[test]
fn cleanup_retains_validated_paths_and_bindings_until_the_whole_attempt_is_admitted() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let root = tempfile::tempdir().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
    let identity = Digest::sha256(b"original-private-attempt");
    let attempt = directory(&store, identity);
    let records = attempt.join("runs");
    std::fs::create_dir_all(&records).unwrap();
    for ordinal in 0..256 {
        std::fs::write(records.join(format!("original_{ordinal:04}.json")), b"{}").unwrap();
    }
    let scope = store.access_with_budget(true, 16 << 20).unwrap();
    let entries = scope.fs_read_dir(&records).unwrap();
    let response_bytes: u64 = entries
        .iter()
        .map(|entry| entry.resident_bytes().unwrap())
        .sum();
    drop(entries);
    drop(scope);
    let scope = store
        .access_with_budget(true, response_bytes + 4096)
        .unwrap();
    assert_eq!(scope.fs_read_dir(&records).unwrap().len(), 256);
    assert!(matches!(
        uncommitted_roots(&scope, None).unwrap_err(),
        AnalysisPublicationError::ResourceLimit { .. }
    ));
    assert_eq!(std::fs::read_dir(&records).unwrap().count(), 256);
    drop(scope);
    let scope = store.access_with_budget(true, 16 << 20).unwrap();
    uncommitted_roots(&scope, None).unwrap();
    assert!(!attempt.exists());
}

/// A save holds its folder until it ends, so another one never sees files that are still written.
#[test]
fn a_save_waits_for_the_program_that_is_still_writing() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let root = tempfile::tempdir().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
    let stopped = directory(&store, Digest::sha256(b"attempt in progress"));
    let staged = stopped
        .join("runs")
        .join(".run.json.publish-4242-6f1c1c1e-0d5e-4c47-9f0e-3f6f3c1f0a11");
    let writer = store.access(true).unwrap();
    std::fs::create_dir_all(stopped.join("runs")).unwrap();
    std::fs::write(&staged, b"{}").unwrap();
    std::thread::scope(|scope| {
        let other = scope.spawn(|| {
            let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
            let access = store.access(true).unwrap();
            uncommitted_roots(&access, None).unwrap();
        });
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!other.is_finished());
        assert!(staged.exists());
        drop(writer);
        other.join().unwrap();
    });
    assert!(!stopped.exists());
}
