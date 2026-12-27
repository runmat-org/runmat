//! What each way to a saved result answers when a later version saved it. A result has three
//! numbers: the study's, its commit's and each run record's. Every test raises a number of a
//! real study and computes the checksums again, so no checksum answers in its place.
use super::*;
use crate::analysis::storage::{resolve_initial_field_references, SAVED_BY_A_NEWER_VERSION};
use crate::builtins::{common::test_support::builtin_arguments, fea::fea_results_builtin};
use futures::executor::block_on;
use runmat_analysis_core::InitialFieldArtifactRef;

const FIELD: &str = "thermal.temperature.0";
/// The refusal of a study with a known number that is damaged.
const DIFFERS: &str = "saved study publication differs from its compiled revision";

/// Changes to the parts of a saved study before their checksums are computed again.
#[derive(Default, Clone, Copy)]
struct Change {
    manifest: Option<fn(&mut Value)>,
    commit: Option<u16>,
    record: Option<&'static str>,
}

const NEWER_STUDY: Change = Change {
    manifest: Some(|manifest| manifest["schema_version"] = 2.into()),
    commit: None,
    record: None,
};
const NEWER_COMMIT: Change = Change {
    manifest: None,
    commit: Some(2),
    record: None,
};
const NEWER_RECORD: Change = Change {
    manifest: None,
    commit: None,
    record: Some("analysis_run_artifact/2099-01-001"),
};

/// Applies `change` to every study below `root` and makes all checksums fit.
fn save_again(root: &Path, change: Change) {
    for folder in folders(&root.join("publications")) {
        let path = folder.join("commit.json");
        let mut commit: PublicationDescriptor =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        if let Some(format) = change.record {
            for (run_id, digest) in &mut commit.records {
                let path = folder.join("runs").join(format!("{run_id}.json"));
                let mut record: PersistedRunArtifact =
                    serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                record.schema_version = format.into();
                fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();
                *digest =
                    record_digest(&PersistedAnalysisArtifact::Standard(Box::new(record))).unwrap();
            }
        }
        if let Some(edit) = change.manifest {
            let path = folder.join("manifest.json");
            let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            edit(&mut manifest);
            commit.manifest_digest =
                canonical_digest("analysis-publication-manifest", &manifest).unwrap();
            fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
        if let Some(number) = change.commit {
            commit.schema_version = number;
        }
        let identity = commit.identity().unwrap();
        fs::write(&path, serde_json::to_vec(&commit).unwrap()).unwrap();
        fs::rename(&folder, folder.with_file_name(digest_hex(identity))).unwrap();
        for run_id in commit.records.keys() {
            fs::write(
                root.join("publication-bindings")
                    .join(format!("{run_id}.json")),
                serde_json::json!({ "Study": { "publication": identity } }).to_string(),
            )
            .unwrap();
        }
    }
}

/// Runs `check` on the heated part of the last release, changed by `change`, with its thermal run.
fn with_study(change: Change, check: impl FnOnce(&Path, &str)) {
    let studies = studies();
    let study = studies
        .iter()
        .rfind(|study| study.name == "heat-preload-modes")
        .unwrap();
    with_copy(study, |root, _| {
        save_again(root, change);
        check(root, &study.shown[0].0);
    });
}

fn redraw(root: &Path) -> Result<AnalysisStudyRunData, String> {
    let (definition, path, _) = manifests(root).remove(0);
    read_saved_study_publication(definition, &path)
}

fn reassess(root: &Path) -> String {
    let (definition, path, _) = manifests(root).remove(0);
    reassess_saved_study(
        definition,
        &path,
        &[],
        AssessmentEvaluationLimits::default(),
        || false,
    )
    .err()
    .unwrap()
    .to_string()
}

fn result(run_id: &str) -> Result<(), String> {
    analysis_results_by_run_id_op(run_id, full_query(), context())
        .map(|_| ())
        .map_err(|error| error.message)
}

fn script(run_id: &str) -> String {
    let arguments = builtin_arguments(vec![runmat_value::Value::String(run_id.into())]);
    block_on(fea_results_builtin(arguments))
        .unwrap_err()
        .message()
        .to_owned()
}

fn field_page(run_id: &str) -> Result<(), String> {
    analysis_field_page_by_run_id_op(
        run_id,
        AnalysisFieldSelection::new(FIELD, None),
        AnalysisFieldRequestOptions {
            offset: Some(0),
            limit: Some(1),
        },
        context(),
    )
    .map(|_| ())
    .map_err(|error| error.message)
}

fn start_from_field(run_id: &str) -> String {
    let reference = InitialFieldArtifactRef {
        artifact_id: run_id.into(),
        content_digest: "copied later".into(),
        topology_digest: "copied later".into(),
        field_id: FIELD.into(),
    };
    resolve_initial_field_references([&reference].into_iter(), 1 << 30)
        .err()
        .unwrap()
        .to_string()
}

#[track_caller]
fn asks_for_an_update(refusal: String) {
    assert!(refusal.contains(SAVED_BY_A_NEWER_VERSION), "{refusal}");
}

#[test]
fn a_redraw_of_a_newer_study_asks_for_an_update() {
    let _guard = tests::analysis_test_guard();
    for change in [NEWER_STUDY, NEWER_COMMIT] {
        with_study(change, |root, _| {
            assert_eq!(redraw(root).unwrap_err(), SAVED_BY_A_NEWER_VERSION);
        });
    }
}

#[test]
fn a_reassessment_of_a_newer_study_asks_for_an_update() {
    let _guard = tests::analysis_test_guard();
    for change in [NEWER_STUDY, NEWER_COMMIT, NEWER_RECORD] {
        with_study(change, |root, _| {
            assert_eq!(reassess(root), SAVED_BY_A_NEWER_VERSION);
        });
    }
}

#[test]
fn a_newer_run_asks_for_an_update() {
    let _guard = tests::analysis_test_guard();
    for change in [NEWER_COMMIT, NEWER_RECORD] {
        with_study(change, |_, run_id| {
            asks_for_an_update(result(run_id).unwrap_err());
            asks_for_an_update(script(run_id));
        });
    }
}

#[test]
fn a_field_of_a_newer_run_asks_for_an_update() {
    let _guard = tests::analysis_test_guard();
    for change in [NEWER_COMMIT, NEWER_RECORD] {
        with_study(change, |_, run_id| {
            asks_for_an_update(field_page(run_id).unwrap_err());
        });
    }
}

#[test]
fn a_study_that_starts_from_a_newer_run_asks_for_an_update() {
    let _guard = tests::analysis_test_guard();
    for change in [NEWER_COMMIT, NEWER_RECORD] {
        with_study(change, |_, run_id| {
            asks_for_an_update(start_from_field(run_id));
        });
    }
}

/// The records of its runs have a known format, so their values stay readable.
#[test]
fn the_runs_of_a_newer_study_open_when_their_own_format_is_known() {
    let _guard = tests::analysis_test_guard();
    with_study(NEWER_STUDY, |_, run_id| {
        result(run_id).unwrap();
        field_page(run_id).unwrap();
    });
}

#[test]
fn a_study_saved_again_with_known_numbers_opens() {
    let _guard = tests::analysis_test_guard();
    let other_workloads = Change {
        manifest: Some(|manifest| {
            manifest["workload_digest"] = manifest["study_definition_digest"].clone();
        }),
        commit: Some(1),
        record: Some("analysis_run_artifact/2026-12-003"),
    };
    with_study(other_workloads, |root, run_id| {
        redraw(root).unwrap();
        result(run_id).unwrap();
        field_page(run_id).unwrap();
    });
}

#[test]
fn a_damaged_number_is_not_a_newer_one() {
    let _guard = tests::analysis_test_guard();
    let study = |edit: fn(&mut Value)| Change {
        manifest: Some(edit),
        ..Change::default()
    };
    for (change, refusal) in [
        (study(|m| m["schema_version"] = 0.into()), DIFFERS),
        (study(|m| m["schema_version"] = "2".into()), "expected u16"),
        (
            study(|m| {
                m.as_object_mut().unwrap().remove("schema_version");
            }),
            "missing field `schema_version`",
        ),
        (
            study(|m| m["public_run"]["study_id"] = "another".into()),
            DIFFERS,
        ),
        (
            Change {
                commit: Some(0),
                ..Change::default()
            },
            "malformed publication commit identity",
        ),
    ] {
        with_study(change, |root, _| {
            let shown = redraw(root).unwrap_err();
            assert!(!shown.contains(SAVED_BY_A_NEWER_VERSION), "{shown}");
            assert!(shown.contains(refusal), "{shown}");
        });
    }
}
