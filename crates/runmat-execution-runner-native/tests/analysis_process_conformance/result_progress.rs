//! The progress a host sees between a study's solve and its last file.
use runmat_analysis_fea::progress::rate::HEARTBEAT_METADATA;
use runmat_execution_runner_native::{
    execute_checked_fea_locally, LocalFeaExecution, LocalFeaExecutionOptions,
};
use runmat_runtime::analysis::{
    replace_fea_runtime,
    storage::{
        configure_artifact_store, configure_artifact_store_from_env, AnalysisArtifactStoreConfig,
    },
    FeaCheckStatus, FeaProgressEvent, FeaRootSelector, FeaRuntimeConfig,
};
use std::sync::{Arc, Mutex};

const STRUCTURAL: &str =
    include_str!("../../../runmat-cli/tests/fixtures/typed_box_loaded_static.fea");

const THERMAL: &str = r#"
model loaded_box {
    thermal { reference_temperature = 300 K }
    assign material.conductor to geometry.bracket.region.body
    constraint held {
        thermal.temperature { target = geometry.bracket.region.support; value = 300 K }
    }
    load heating { heat_generation on geometry.bracket.region.body = 10 W/m^3 }
}

study box_static {
    geometry = geometry.bracket
    mesh = mesh.bracket
    model = model.loaded_box
    analysis heat { thermal steady {} }
    output temperature = analysis.heat.field.node.temperature
    output peak = max(analysis.heat.field.node.temperature, over = geometry.bracket.region.body)
}
"#;

pub(super) async fn run() {
    let (geometry, _) = STRUCTURAL.split_once("model loaded_box").unwrap();
    let thermal = format!(
        "{}{THERMAL}",
        geometry.replace("{ steel }", "{ conductor }")
    );
    study("thermal", &thermal).await;
    study("structural", STRUCTURAL).await;
}

async fn study(name: &str, source: &str) {
    let directory = tempfile::tempdir().unwrap();
    let project = directory.path().canonicalize().unwrap();
    std::fs::create_dir_all(project.join("geometry")).unwrap();
    std::fs::write(
        project.join("geometry/box.brep"),
        include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep"),
    )
    .unwrap();
    std::fs::write(
        project.join("materials.module"),
        include_str!("../../../runmat-cli/tests/fixtures/materials.module"),
    )
    .unwrap();
    let path = project.join("box.fea");
    std::fs::write(&path, source).unwrap();
    let results = project.join("results");
    let previous = replace_fea_runtime(FeaRuntimeConfig {
        artifact_root: Some(results.clone()),
        study_artifact_root: Some(results.join("studies")),
        ..Default::default()
    })
    .unwrap();
    configure_artifact_store(AnalysisArtifactStoreConfig::Filesystem {
        root: results.clone(),
    })
    .unwrap();
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let checked = session.load_and_check_fea_source_path(&path).await.unwrap();
    assert_eq!(
        checked.checked().check_result().status,
        FeaCheckStatus::Valid,
        "{name}: {:?}",
        checked.checked().check_result().diagnostics
    );
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = Arc::clone(&events);
    let saved_files = Arc::new(Mutex::new(None));
    let saved = Arc::clone(&saved_files);
    let manifests = move || manifest_count(&results);
    let options = LocalFeaExecutionOptions {
        root: Some(FeaRootSelector::Study {
            id: "box_static".into(),
        }),
        workers: Some(1),
        progress_observer: Some(Arc::new(move |event: FeaProgressEvent| {
            if event.message == "Results saved" {
                *saved.lock().unwrap() = Some(manifests());
            }
            sink.lock().unwrap().push(event);
        })),
        ..Default::default()
    };
    let completed = execute_checked_fea_locally(&checked, options)
        .await
        .unwrap();
    assert!(matches!(completed, LocalFeaExecution::Study(_)));

    replace_fea_runtime(previous).unwrap();
    configure_artifact_store_from_env().unwrap();
    assert_eq!(
        *saved_files.lock().unwrap(),
        Some(1),
        "{name}: the files exist when the host hears that they are saved"
    );

    let events = events.lock().unwrap();
    // A heartbeat repeats the open step when that takes longer than its interval.
    let mut seen = events
        .iter()
        .filter(|event| !event.metadata.contains_key(HEARTBEAT_METADATA))
        .map(|event| {
            let value = serde_json::to_value(event).unwrap();
            (
                value["phase"].as_str().unwrap().to_owned(),
                value["status"].as_str().unwrap().to_owned(),
                event.message.clone(),
            )
        })
        .collect::<Vec<_>>();
    seen.dedup();
    let solved = seen
        .iter()
        .position(|(phase, status, _)| phase == "solve" && status == "completed")
        .unwrap_or_else(|| panic!("{name}: no solved event in {seen:?}"));
    let after = seen[solved..]
        .iter()
        .map(|(phase, status, message)| (phase.as_str(), status.as_str(), message.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        after,
        [
            ("solve", "completed", "The analysis is solved"),
            ("postprocess", "started", "Checking the results"),
            ("postprocess", "completed", "Results checked"),
            (
                "artifact_persistence",
                "started",
                "Preparing the results for saving"
            ),
            ("artifact_persistence", "advanced", "Saving the results"),
            ("artifact_persistence", "completed", "Results saved"),
        ],
        "{name}"
    );
    if name == "thermal" {
        // The host hears about the results before the last analysis task has finished.
        assert!(
            seen[..solved].iter().any(|(phase, _, message)| {
                phase == "postprocess"
                    && message == "Computing fields and outputs from the solution"
            }),
            "{seen:?}"
        );
    }
}

/// Publication manifests below the results folder.
fn manifest_count(directory: &std::path::Path) -> usize {
    std::fs::read_dir(directory)
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap().path())
        .map(|path| match path.is_dir() {
            true => manifest_count(&path),
            false => usize::from(path.file_name().is_some_and(|name| name == "manifest.json")),
        })
        .sum()
}
