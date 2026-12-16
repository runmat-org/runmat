use super::*;

#[test]
fn evidence_publication_uses_the_provider_and_cleans_refused_staging() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let _provider = runmat_filesystem::replace_provider(std::sync::Arc::new(
        runmat_filesystem::MemoryFsProvider::new(),
    ));
    let root = PathBuf::from("/evidence");
    fs_create_dir_all(root.clone()).unwrap();
    let path = root.join("study.json");
    atomic_write_bytes(&path, b"first").unwrap();
    atomic_write_bytes(&path, b"replacement").unwrap();
    assert_eq!(runmat_filesystem::read(&path).unwrap(), b"replacement");

    let directory = root.join("directory");
    fs_create_dir_all(directory.clone()).unwrap();
    assert!(atomic_write_bytes(&directory, b"refused")
        .unwrap_err()
        .contains("failed to atomically persist study evidence file"));
    assert!(runmat_filesystem::metadata(&directory).unwrap().is_dir());
    assert_eq!(runmat_filesystem::read_dir(&root).unwrap().len(), 2);
    assert_eq!(runmat_filesystem::read(&path).unwrap(), b"replacement");
}
