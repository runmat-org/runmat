use super::*;
fn path(value: &str) -> LogicalSourcePath {
    LogicalSourcePath::new(value).unwrap()
}
fn capture() -> FeaWorkspaceSnapshot {
    FeaWorkspaceSnapshot { source_root: PathBuf::from("/project"), files: vec![
        FeaWorkspaceFile { path: path("main.fea"), version: "v1".into(), bytes: b"import { steel } from \"./materials.module\"\n".to_vec() },
        FeaWorkspaceFile { path: path("materials.module"), version: "v2".into(), bytes: b"material steel = {\n elastic = { youngs_modulus = 200 GPa\n poisson_ratio = 0.3 }\n}\n".to_vec() },
    ] }
}
#[test]
fn tombstones_do_not_fall_back_to_base_imports() {
    let candidate = FeaWorkspaceCandidate::new(
        capture(),
        vec![FeaWorkspaceEdit::Remove {
            path: path("materials.module"),
        }],
    )
    .unwrap();
    assert!(candidate.read(&path("materials.module")).is_none());
    assert_eq!(
        candidate.base_version(&path("materials.module")),
        Some("v2")
    );
    let checked = candidate
        .prepare(&path("main.fea"))
        .unwrap()
        .check(Vec::new(), Vec::new())
        .unwrap();
    assert_eq!(
        checked.check_result().status,
        super::super::FeaCheckStatus::Incomplete
    );
}
#[test]
fn splitting_an_import_is_checked_as_one_candidate() {
    let candidate = FeaWorkspaceCandidate::new(
        capture(),
        vec![
            FeaWorkspaceEdit::Rename {
                from: path("materials.module"),
                to: path("shared.module"),
            },
            FeaWorkspaceEdit::Write {
                path: path("main.fea"),
                bytes: b"import { steel } from \"./shared.module\"\n".to_vec(),
            },
        ],
    )
    .unwrap();
    let checked = candidate
        .prepare(&path("main.fea"))
        .unwrap()
        .check(Vec::new(), Vec::new())
        .unwrap();
    assert_eq!(
        checked.check_result().status,
        super::super::FeaCheckStatus::Valid,
        "{:?}",
        checked.check_result().diagnostics
    );
    assert!(candidate.read(&path("materials.module")).is_none());
}
#[test]
fn capture_order_is_irrelevant_but_dependency_bytes_are_bound() {
    let first = FeaWorkspaceCandidate::new(capture(), vec![]).unwrap();
    let mut reversed = capture();
    reversed.files.reverse();
    assert_eq!(
        first.digest(),
        FeaWorkspaceCandidate::new(reversed, vec![])
            .unwrap()
            .digest()
    );
    let second = FeaWorkspaceCandidate::new(
        capture(),
        vec![FeaWorkspaceEdit::Write {
            path: path("materials.module"),
            bytes: b"material steel = { nonsense }".to_vec(),
        }],
    )
    .unwrap();
    assert_ne!(first.digest(), second.digest());
}
#[test]
fn host_mount_paths_do_not_change_portable_candidate_identity() {
    let first = FeaWorkspaceCandidate::new(capture(), vec![]).unwrap();
    let mut other = capture();
    other.source_root = PathBuf::from("/Users/alex/Projects/bracket");
    assert_eq!(
        first.digest(),
        FeaWorkspaceCandidate::new(other, vec![]).unwrap().digest()
    );
}
#[test]
fn excessive_capture_and_edit_counts_are_rejected_before_compilation() {
    let mut excessive = capture();
    excessive.files = (0..=runmat_fea_source::MAX_FEA_WORKSPACE_FILES)
        .map(|i| FeaWorkspaceFile {
            path: path(&format!("{i}.fea")),
            version: "v1".into(),
            bytes: vec![],
        })
        .collect();
    assert!(matches!(
        FeaWorkspaceCandidate::new(excessive, vec![]),
        Err(FeaWorkspaceError::CaptureLimit)
    ));
    let edits = vec![
        FeaWorkspaceEdit::Write {
            path: path("source.m"),
            bytes: vec![]
        };
        runmat_fea_source::MAX_FEA_WORKSPACE_FILES + 1
    ];
    assert!(matches!(
        FeaWorkspaceCandidate::new(capture(), edits),
        Err(FeaWorkspaceError::CaptureLimit)
    ));
}
#[test]
fn deleted_and_overwritten_base_versions_remain_in_the_attestation_identity() {
    for edit in [
        FeaWorkspaceEdit::Remove {
            path: path("materials.module"),
        },
        FeaWorkspaceEdit::Write {
            path: path("materials.module"),
            bytes: b"material steel = {}".to_vec(),
        },
    ] {
        let first = FeaWorkspaceCandidate::new(capture(), vec![edit.clone()]).unwrap();
        let mut different_base = capture();
        different_base.files[1].version = "v3".into();
        let second = FeaWorkspaceCandidate::new(different_base, vec![edit]).unwrap();
        assert_ne!(first.digest(), second.digest());
    }
}
#[test]
fn candidate_rejects_duplicate_capture_and_escape_without_any_provider_operations() {
    let mut duplicate = capture();
    duplicate.files.push(duplicate.files[0].clone());
    assert!(matches!(
        FeaWorkspaceCandidate::new(duplicate, vec![]),
        Err(FeaWorkspaceError::DuplicatePath(_))
    ));
    assert!(matches!(
        FeaWorkspaceCandidate::new(
            capture(),
            vec![FeaWorkspaceEdit::Write {
                // Logical paths are now host-root-relative, not a reserved
                // `project/` versus `packages/` namespace. The root itself
                // is never a writable file in the captured workspace.
                path: LogicalSourcePath::root(),
                bytes: vec![]
            }]
        ),
        Err(FeaWorkspaceError::OutOfScope(_))
    ));
    assert!(LogicalSourcePath::new("../outside/source.m").is_err());
}
