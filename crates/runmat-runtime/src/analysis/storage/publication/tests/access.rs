use super::*;

#[cfg(unix)]
mod certainty;

#[test]
fn removed_root_and_binding_cannot_resurrect_a_cached_child_as_a_standalone_run() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let run = run();
    let root = tempfile::tempdir().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
    let receipt = store
        .commit_publication(prepare(&run, &["cached_closed_child"]))
        .unwrap();
    assert!(store.load_run("cached_closed_child").unwrap().is_some());
    std::fs::remove_file(filesystem::directory(&store, receipt.identity).join("commit.json"))
        .unwrap();
    std::fs::remove_file(
        root.path()
            .join("publication-bindings/cached_closed_child.json"),
    )
    .unwrap();
    assert!(store.load_run("cached_closed_child").unwrap().is_none());
    assert!(store
        .load_run_metadata("cached_closed_child")
        .unwrap()
        .is_none());
    assert!(store.list_runs().unwrap().is_empty());
}

/// A run stopped between publishing a file and removing its staged copy leaves the copy behind.
#[test]
fn staged_files_of_stopped_runs_do_not_fail_the_runs_after_them() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let run = run();
    let root = tempfile::tempdir().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
    store
        .commit_publication(prepare(&run, &["before_the_stop"]))
        .unwrap();
    let staged = ".run.json.publish-4242-6f1c1c1e-0d5e-4c47-9f0e-3f6f3c1f0a11";
    // An attempt that never committed, so that the next one reclaims it.
    let stopped = filesystem::directory(&store, Digest::sha256(b"stopped attempt"));
    std::fs::create_dir_all(stopped.join("runs")).unwrap();
    for directory in [
        root.path().join("publication-bindings"),
        root.path().join("objects"),
        stopped.clone(),
        stopped.join("runs"),
    ] {
        std::fs::write(directory.join(staged), b"{}").unwrap();
    }
    store
        .commit_publication(prepare(&run, &["after_the_stop"]))
        .unwrap();
    for id in ["before_the_stop", "after_the_stop"] {
        assert!(store.load_run(id).unwrap().is_some(), "{id}");
    }
    assert!(!stopped.exists());
}

/// Only a leftover staged copy is skipped: a stopped attempt makes every save check all bindings.
#[test]
fn damaged_or_foreign_bindings_still_stop_the_next_save() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let run = run();
    for name in ["damaged.json", "foreign.txt", ".damaged.json.publish-12"] {
        let root = tempfile::tempdir().unwrap();
        let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
        store
            .commit_publication(prepare(&run, &["before_the_damage"]))
            .unwrap();
        let stopped = filesystem::directory(&store, Digest::sha256(b"stopped attempt"));
        std::fs::create_dir_all(stopped.join("runs")).unwrap();
        let binding = root.path().join("publication-bindings").join(name);
        std::fs::write(&binding, b"{\"Study\":").unwrap();
        assert!(
            store
                .commit_publication(prepare(&run, &["after_the_damage"]))
                .is_err(),
            "{name}"
        );
        assert!(binding.exists() && stopped.exists(), "{name}");
    }
}

#[test]
fn captured_filesystem_provider_cannot_be_redirected_by_an_ambient_override() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let run = run();
    let root = tempfile::tempdir().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(root.path().to_path_buf());
    let _override = runmat_filesystem::replace_provider(Arc::new(
        runmat_filesystem::MemoryFsProvider::with_current_dir("/"),
    ));
    let receipt = store
        .commit_publication(prepare(&run, &["captured_provider_child"]))
        .unwrap();
    assert!(store.load_run("captured_provider_child").unwrap().is_some());
    assert!(filesystem::directory(&store, receipt.identity)
        .join("commit.json")
        .is_file());
}
