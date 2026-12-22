//! Exercise the real local solve in the isolated producer so the host store and
//! filesystem overrides cannot affect other tests.
use super::*;
use runmat_runtime::analysis::{self, storage, AnalysisExecutionPlan, AnalysisStudySpec};

const MODE: &str = "RUNMAT_TEST_FIRST_FREQUENCY_RUN";

pub(super) fn selected() -> bool {
    std::env::var_os(MODE).is_some()
}

fn run_producer(mode: &str) {
    let directory = tempfile::tempdir().unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([PRODUCER, "--exact", "--ignored", "--nocapture"])
        .env(ROOT_ENV, directory.path())
        .env(MODE, mode)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn fresh_cloud_project_reads_first_frequency_attempt() {
    run_producer("cloud");
}

#[test]
fn structural_frequency_run_generates_figures() {
    run_producer("figures");
}

pub(super) fn verify(result: &StructuralStudyResult, runs: &std::path::Path) {
    let publish = || {
        analysis::publish_structural_study_result(
            result,
            OperationContext::new(None, None),
            AnalysisStudyCompletionIdentity::with_attempt("local-frequency", "a001").unwrap(),
        )
    };
    if std::env::var(MODE).unwrap() == "cloud" {
        // Like a cache-backed cloud mount this provider denies direct access,
        // then commits the transaction's files without empty directories.
        let cache = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::new());
        let _mount = runmat_filesystem::replace_provider(cache.clone());
        let root = std::path::PathBuf::from("/.artifacts");
        assert!(cache.metadata_project_path(&root).is_err());
        analysis::configure_fea_runtime(FeaRuntimeConfig {
            artifact_root: Some(root.clone()),
            study_artifact_root: Some(root.join("studies")),
            ..Default::default()
        })
        .unwrap();
        let host = std::sync::Arc::new(FilesystemAnalysisArtifactStore::new(root.clone()));
        storage::replace_artifact_store(host.clone()).unwrap();
        let run = futures::executor::block_on(storage::with_artifact_access(true, |store| {
            assert_eq!(store.filesystem_scope().unwrap().0, root);
            publish()
        }))
        .unwrap()
        .unwrap()
        .data;
        assert_eq!(host.filesystem_scope().unwrap().0, root);
        let id = &run.steps[0].run_id;
        assert!(cache
            .metadata_project_path(root.join("publication-bindings").join(format!("{id}.json")))
            .is_ok());
        assert!(cache.metadata_project_path(root.join("runs")).is_err());
        let (definition, _) = analysis::split_attempt_run_id(id).unwrap();
        assert_eq!(storage::resolve_run_attempt(definition).unwrap(), *id);
        analysis::analysis_document_study_result("response.fea".into(), run.clone(), vec![])
            .unwrap();
        let step = storage::load_structural_frequency_result(definition)
            .unwrap()
            .unwrap();
        assert_eq!(step.run_id, *id);
        let sample = &match result.numerical() {
            StructuralStudyNumericalResult::StructuralFrequency(frequency) => frequency,
            _ => unreachable!(),
        }
        .publication
        .samples()[0];
        let selection = AnalysisFieldSelection::new(
            sample.fields.fields[0].definition.field_id(),
            Some(sample.coordinate),
        );
        assert!(matches!(
            storage::load_field_page(id, &selection, Default::default()).unwrap(),
            AnalysisFieldPageLookup::Page(_)
        ));
        return;
    }

    let run = publish().unwrap().data;
    let step = &run.steps[0];
    assert!(FilesystemAnalysisArtifactStore::new(runs.into())
        .load_structural_frequency(&step.run_id)
        .unwrap()
        .is_some());
    let study = AnalysisStudySpec {
        study_id: run.study_id,
        geometry: runmat_geometry_io::import_geometry(
            "face.obj",
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
            Default::default(),
        )
        .unwrap()
        .asset,
        model: result.compiled().model.clone(),
        model_source_evidence: None,
        execution: AnalysisExecutionPlan {
            steps: vec![step.execution.clone()],
        },
        meshing_settings: None,
        immutable_values: vec![],
        solver_mesh_artifact_path: None,
        meshing_evidence_artifact_path: None,
    };
    let figures =
        analysis::analysis_generate_study_run_figures(&study, &step.run_id, Default::default())
            .unwrap();
    assert_eq!(
        figures[0].kind,
        analysis::AnalysisGeneratedFigureKind::Convergence
    );
    assert_eq!(figures[0].figure.plots().count(), 1);
    assert!(figures[0].warnings.is_empty());
    assert!(
        analysis::analysis_generate_study_run_figures(&study, "missing", Default::default())
            .unwrap_err()
            .contains("was not found")
    );
}
