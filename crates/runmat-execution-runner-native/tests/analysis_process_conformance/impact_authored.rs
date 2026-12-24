//! An authored drop stopped from its own progress events, the way a desktop host stops it: the
//! solve ends, says so, and publishes nothing, and the next run of the project completes.
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use runmat_execution::{cancellation::CancellationSource, CancellationReason};
use runmat_execution_runner_native::{
    execute_checked_fea_locally, LocalFeaExecution, LocalFeaExecutionOptions,
};
use runmat_runtime::analysis::{
    replace_fea_runtime, storage, FeaCheckStatus, FeaProgressPhase, FeaProgressStatus,
    FeaRootSelector, FeaRuntimeConfig,
};

const STATIC_STUDY: &str =
    include_str!("../../../runmat-cli/tests/fixtures/typed_box_loaded_static.fea");

/// The box fixture's geometry and mesh, dropped 1 m.
fn drop_source(end_time: &str) -> String {
    let start = STATIC_STUDY.find("model loaded_box").unwrap();
    format!(
        "{}model falling_box {{
    assign material.steel to geometry.bracket.region.body
}}

study falling {{
    geometry = geometry.bracket
    mesh = mesh.bracket
    model = model.falling_box
    analysis landing {{
        structural impact {{
            end_time = {end_time}
            output_interval = {end_time}
            drop {{
                height = 1 m
                down = [0, 0, -1]
            }}
        }}
    }}
    output displacement = analysis.landing.field.node.displacement
}}
",
        STATIC_STUDY[..start].replace("order = linear", "order = quadratic")
    )
}

type Events = Arc<Mutex<Vec<(FeaProgressPhase, FeaProgressStatus)>>>;

/// Runs the study at `source` and stops it at the first progress of the solve when `stop` is given.
async fn run_study(
    source: &Path,
    stop: Option<CancellationSource>,
) -> (Result<LocalFeaExecution, String>, Events) {
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let checked = session
        .load_and_check_fea_source_path(source)
        .await
        .unwrap();
    assert_eq!(
        checked.check_result().status,
        FeaCheckStatus::Valid,
        "{:?}",
        checked.check_result().diagnostics
    );
    let events = Events::default();
    let seen = events.clone();
    let _interrupt =
        runmat_runtime::interrupt::replace_interrupt(stop.as_ref().map(CancellationSource::token));
    let options = LocalFeaExecutionOptions {
        root: Some(FeaRootSelector::Study {
            id: "falling".into(),
        }),
        progress_observer: Some(Arc::new(move |event| {
            seen.lock().unwrap().push((event.phase, event.status));
            if let Some(stop) = &stop {
                if event.phase == FeaProgressPhase::Solve
                    && event.status == FeaProgressStatus::Advanced
                {
                    stop.cancel(CancellationReason::User);
                }
            }
        })),
        ..Default::default()
    };
    let result = execute_checked_fea_locally(&checked, options)
        .await
        .map_err(|error| error.to_string());
    (result, events)
}

pub(super) async fn run() {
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
    let source = project.join("falling.fea");
    let root = project.join("results");
    let previous = replace_fea_runtime(FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        ..Default::default()
    })
    .unwrap();
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: root.clone(),
    })
    .unwrap();

    // An hour of motion cannot finish, so only the stop ends this run.
    std::fs::write(&source, drop_source("3600 s")).unwrap();
    let started = Instant::now();
    let (result, events) = run_study(&source, Some(CancellationSource::new())).await;
    assert!(result.is_err(), "a stopped drop returned a result");
    assert!(started.elapsed() < Duration::from_secs(120));
    let events = events.lock().unwrap().clone();
    assert_eq!(
        events.last(),
        Some(&(FeaProgressPhase::Solve, FeaProgressStatus::Cancelled)),
        "{events:?}"
    );
    assert!(!root.join("publications").exists());

    std::fs::write(&source, drop_source("0.1 ms")).unwrap();
    let (result, _) = run_study(&source, None).await;
    assert!(
        matches!(result, Ok(LocalFeaExecution::Study(_))),
        "the run after a stop failed: {:?}",
        result.err()
    );
    assert!(root.join("publications").exists());

    replace_fea_runtime(previous).unwrap();
    storage::configure_artifact_store_from_env().unwrap();
}
