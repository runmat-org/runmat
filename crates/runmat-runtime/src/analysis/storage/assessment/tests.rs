use super::*;
fn read_bounded_artifact(
    path: &Path,
    maximum: u64,
) -> Result<Option<Vec<u8>>, AssessmentStoreError> {
    let root = path
        .parent()
        .ok_or_else(|| AssessmentStoreError::Invalid("artifact parent absent".into()))?;
    let store = super::super::FilesystemAnalysisArtifactStore::new(root.to_path_buf());
    let access = store.access(false).map_err(AssessmentStoreError::Invalid)?;
    super::read_bounded_artifact(&access, path, maximum)
}
#[test]
fn size_admission_counts_without_materializing_another_artifact() {
    assert!(check_encoded_size(&vec![1, 2, 3], 7).is_ok());
    assert!(matches!(
        check_encoded_size(&vec![1, 2, 3], 6),
        Err(AssessmentStoreError::ResourceLimit)
    ));
}
#[test]
fn file_admission_checks_budget_before_decoding() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("artifact.json");
    std::fs::write(&path, b"[1,2,3]").unwrap();
    assert!(matches!(
        read_bounded_artifact(&path, 6),
        Err(AssessmentStoreError::ResourceLimit)
    ));
    assert_eq!(
        read_bounded_artifact(&path, 7).unwrap(),
        Some(b"[1,2,3]".to_vec())
    );
    assert!(read_bounded_artifact(&directory.path().join("missing"), 7)
        .unwrap()
        .is_none());
}
