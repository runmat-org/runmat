//! A study's `.m` functions run in the project around the study, also for a host that names no
//! project, such as a window of the app. Without a project the study says what it needs.
use std::path::Path;
use std::sync::Arc;

use runmat_execution_runner_native::{
    execute_checked_fea_locally, LocalFeaExecution, LocalFeaExecutionOptions,
};
use runmat_runtime::analysis::storage::{AnalysisArtifactStore, FilesystemAnalysisArtifactStore};
use runmat_runtime::analysis::{FeaCheckStatus, FeaRuntimeConfig};

/// A box that starts at the temperature the function gives and keeps it.
const STUDY: &str =
    include_str!("../../../runmat-cli/tests/fixtures/typed_box_start_temperature.fea");

pub(super) async fn run() {
    let place = tempfile::tempdir().unwrap();
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", place.path().join("state"));
    let folder = place.path().join("oven");
    // One study beside `runmat.toml`, one in a folder below it, each with its files beside it.
    let studies = ["oven.fea", "simulation/oven.fea"];
    std::fs::create_dir_all(folder.join("simulation")).unwrap();
    for (name, text) in [
        ("oven.fea", STUDY),
        (
            "materials.module",
            include_str!("../../../runmat-cli/tests/fixtures/materials.module"),
        ),
        (
            "startTemperature.m",
            "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + 412.5;\nend\n",
        ),
    ] {
        for study in studies {
            std::fs::write(folder.join(study).with_file_name(name), text).unwrap();
        }
    }

    for study in studies {
        let refused = temperatures(&folder, study).await.unwrap_err();
        assert!(
            refused.contains("put a `runmat.toml` in its folder"),
            "{study}: {refused}"
        );
    }

    std::fs::write(folder.join("runmat.toml"), "[package\n").unwrap();
    let refused = temperatures(&folder, studies[0]).await.unwrap_err();
    assert!(refused.contains("runmat.toml"), "{refused}");
    assert!(!refused.contains("needs a project"), "{refused}");

    std::fs::write(
        folder.join("runmat.toml"),
        "[package]\nname = \"oven\"\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    for study in studies {
        let kelvin = temperatures(&folder, study).await.unwrap();
        assert!(!kelvin.is_empty(), "{study}");
        assert!(
            kelvin.iter().all(|value| (value - 412.5).abs() < 1e-6),
            "{study}: {kelvin:?}"
        );
    }

    // Two functions with one name and one text, each with its own helper beside it.
    let helpers = [("a", 350.0), ("b", 380.0)];
    for (part, kelvin) in helpers {
        let own = folder.join(part);
        std::fs::create_dir_all(own.join("private")).unwrap();
        std::fs::write(own.join("oven.fea"), STUDY).unwrap();
        std::fs::copy(
            folder.join("materials.module"),
            own.join("materials.module"),
        )
        .unwrap();
        std::fs::write(
            own.join("startTemperature.m"),
            "function y = startTemperature(t)\narguments\n    t (:,1) double\nend\ny = t * 0 + held();\nend\n",
        )
        .unwrap();
        std::fs::write(
            own.join("private/held.m"),
            format!("function y = held()\ny = {kelvin};\nend\n"),
        )
        .unwrap();
    }
    for (part, expected) in helpers {
        let study = format!("{part}/oven.fea");
        let kelvin = temperatures(&folder, &study).await.unwrap();
        assert!(!kelvin.is_empty(), "{study}");
        assert!(
            kelvin.iter().all(|value| (value - expected).abs() < 1e-6),
            "{study}: {kelvin:?}"
        );
    }
}

/// Runs the study as the app does: its files show under `/`, and the session has no project.
async fn temperatures(folder: &Path, study: &str) -> Result<Vec<f64>, String> {
    let results = tempfile::tempdir().unwrap();
    let store = Arc::new(FilesystemAnalysisArtifactStore::new(
        results.path().to_owned(),
    ));
    let previous = runmat_runtime::analysis::replace_fea_runtime(FeaRuntimeConfig {
        artifact_root: Some(results.path().to_owned()),
        study_artifact_root: Some(results.path().join("studies")),
        ..Default::default()
    })
    .unwrap();
    runmat_runtime::analysis::storage::replace_artifact_store(store.clone()).unwrap();
    let answer: Result<LocalFeaExecution, String> = async {
        let files = runmat_filesystem::SandboxFsProvider::new(folder.to_owned()).unwrap();
        let _files = runmat_filesystem::replace_provider(Arc::new(files));
        let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
        let checked = session
            .load_and_check_fea_source_path(&Path::new("/").join(study))
            .await?;
        let report = checked.check_result();
        assert_eq!(
            report.status,
            FeaCheckStatus::Valid,
            "{:?}",
            report.diagnostics
        );
        let options = LocalFeaExecutionOptions {
            workers: Some(1),
            ..Default::default()
        };
        execute_checked_fea_locally(&checked, options)
            .await
            .map_err(|error| error.to_string())
    }
    .await;
    runmat_runtime::analysis::replace_fea_runtime(previous).unwrap();
    runmat_runtime::analysis::storage::configure_artifact_store_from_env().unwrap();
    let LocalFeaExecution::Study(study) = answer? else {
        panic!("expected one study");
    };
    let run = store
        .load_run(&study.publication.steps[0].run_id)
        .unwrap()
        .unwrap();
    let snapshots = run.thermal_results.unwrap().temperature_snapshots;
    Ok(snapshots
        .iter()
        .flat_map(|field| field.as_host_f64().unwrap().to_vec())
        .collect())
}
