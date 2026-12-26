//! A run cancelled while its CAD file is read, or while a function of the study runs, ends as
//! cancelled within seconds and starts no later step. An assessment function has its own limit.
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use runmat_analysis_fea::progress::FeaProgressPhase;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution_runner_native::{
    execute_checked_fea_locally, LocalFeaExecution, LocalFeaExecutionOptions,
};
use runmat_runtime::analysis::FeaRootSelector;

/// A session with the project around `source`, when it has one: imported functions need it.
async fn check(source: &Path) -> runmat_core::CheckedFeaSessionSource {
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let manifest = source.with_file_name("runmat.toml");
    if manifest.exists() {
        let project = runmat_package::build_frozen_project(&manifest, Default::default()).unwrap();
        session
            .install_project_handoff(runmat_package::FrozenProjectHandoff::new(project))
            .await
            .unwrap();
    }
    let checked = session
        .load_and_check_fea_source_path(source)
        .await
        .unwrap();
    let result = checked.checked().check_result();
    assert_eq!(
        result.status,
        runmat_runtime::analysis::FeaCheckStatus::Valid,
        "{:?}",
        result.diagnostics
    );
    checked
}

/// Runs `root` of `source`, cancels it `delay` after the first event of `during` or, without a
/// phase, after its start. Returns the phases it reported and the time from the cancellation to
/// the end.
async fn cancel(
    source: &Path,
    root: FeaRootSelector,
    during: Option<FeaProgressPhase>,
    delay: Duration,
) -> (Vec<FeaProgressPhase>, Duration) {
    let checked = check(source).await;
    let stop = CancellationSource::new();
    let token = stop.token();
    let phases = Arc::new(Mutex::new(Vec::new()));
    let cancelled = Arc::new(Mutex::new(None));
    let at = Arc::clone(&cancelled);
    let press = move || {
        let (stop, at) = (stop.clone(), Arc::clone(&at));
        let press = move || {
            *at.lock().unwrap() = Some(Instant::now());
            stop.cancel(runmat_execution::CancellationReason::User);
        };
        if delay.is_zero() {
            press();
        } else {
            std::thread::spawn(move || {
                std::thread::sleep(delay);
                press();
            });
        }
    };
    if during.is_none() {
        press();
    }
    let seen = Arc::clone(&phases);
    let options = LocalFeaExecutionOptions {
        root: Some(root),
        workers: Some(1),
        progress_observer: Some(Arc::new(move |event| {
            let mut seen = seen.lock().unwrap();
            if Some(event.phase) == during && !seen.contains(&event.phase) {
                press();
            }
            seen.push(event.phase);
        })),
        ..Default::default()
    };
    let result = runmat_runtime::interrupt::with_interrupt(
        token,
        execute_checked_fea_locally(&checked, options),
    )
    .await;
    let error = result.err().expect("a cancelled run has no result");
    assert!(error.to_string().contains("cancelled"), "{error}");
    let took = cancelled
        .lock()
        .unwrap()
        .expect("the run ended before it was cancelled")
        .elapsed();
    let phases = phases.lock().unwrap().clone();
    (phases, took)
}

/// A statement that takes far longer than the test waits.
const LONG_LOOP: &str = "for k = 1:1e12\n    total = total + k;\nend\n";

pub(super) async fn run(source: &Path) {
    // The first event of this phase comes before the file is read.
    let load = FeaProgressPhase::GeometryLoad;
    let (phases, _) = cancel(source, super::study_root(), Some(load), Duration::ZERO).await;
    assert!(!phases.contains(&FeaProgressPhase::MeshPrep), "{phases:?}");

    // Functions of a study need a project around it.
    let project = &source.parent().unwrap().join("functions");
    std::fs::create_dir_all(project.join("geometry")).unwrap();
    for file in ["geometry/box.brep", "materials.module"] {
        std::fs::copy(source.with_file_name(file), project.join(file)).unwrap();
    }
    std::fs::write(
        project.join("runmat.toml"),
        "[package]\nname = \"functions\"\n\n[sources]\nroots = [\".\"]\n",
    )
    .unwrap();
    std::fs::write(
        project.join("makePart.m"),
        format!(
            "function part = makePart()\ntotal = 0;\n{LONG_LOOP}\
             part = geometry.finish(geometry.box(1 + total, 1, 1));\nend\n"
        ),
    )
    .unwrap();
    let script = project.join("script.fea");
    std::fs::write(
        &script,
        include_str!("../../../runmat-cli/tests/fixtures/typed_box_thermal.fea"),
    )
    .unwrap();
    let root = FeaRootSelector::Study {
        id: "response".into(),
    };
    // The script runs before the first event.
    let (phases, took) = cancel(&script, root, None, Duration::from_secs(5)).await;
    assert!(!phases.contains(&FeaProgressPhase::MeshPrep), "{phases:?}");
    assert!(took < Duration::from_secs(20), "geometry script: {took:?}");

    std::fs::write(
        project.join("pulse.m"),
        format!(
            "function force = pulse(time, peak)\narguments\n    time (:,1) double\n    peak (1,1) double\nend\n\
             total = 0;\n{LONG_LOOP}force = peak * time + total;\nend\n"
        ),
    )
    .unwrap();
    std::fs::write(
        project.join("verify_peak.m"),
        include_str!("../../../runmat-cli/tests/fixtures/verify_peak.m"),
    )
    .unwrap();
    let study =
        include_str!("../../../runmat-cli/tests/fixtures/typed_box_transient_assessments.fea");
    let (before, rest) = study.split_once("        samples = [").unwrap();
    let (_, after) = rest.split_once("        extrapolation = reject\n").unwrap();
    let signal = project.join("signal.fea");
    std::fs::write(
        &signal,
        format!(
            "import {{ pulse }} from \"./pulse.m\"\n{before}        generated by pulse {{\n\
             arguments {{\npeak = 1 kN\n}}\nsample from 0 s to 0.1 s at 100 Hz\ninterpolation = linear\nextrapolation = reject\n\
             tolerance = 1e-5 N\n}}\n{after}"
        ),
    )
    .unwrap();
    let root = FeaRootSelector::Study {
        id: "structural_transient".into(),
    };
    let assembly = FeaProgressPhase::ModelAssembly;
    let (phases, took) = cancel(
        &signal,
        root.clone(),
        Some(assembly),
        Duration::from_secs(5),
    )
    .await;
    assert!(!phases.contains(&FeaProgressPhase::Solve), "{phases:?}");
    assert!(took < Duration::from_secs(20), "input function: {took:?}");

    // That run left its mesh in the cache. Reading it starts no worker, and stops as well.
    let mesh = FeaProgressPhase::MeshPrep;
    let (phases, _) = cancel(&signal, root, Some(mesh), Duration::ZERO).await;
    assert!(!phases.contains(&assembly), "{phases:?}");

    // A function of an assessment has a fixed limit; the run keeps its results and says so.
    std::fs::write(
        project.join("verify_peak.m"),
        include_str!("../../../runmat-cli/tests/fixtures/verify_peak.m").replace(
            "result = struct(",
            &format!("total = 0;\n{LONG_LOOP}result = struct("),
        ),
    )
    .unwrap();
    let source = project.join("assessed.fea");
    std::fs::write(&source, study).unwrap();
    let checked = check(&source).await;
    let options = LocalFeaExecutionOptions {
        root: Some(FeaRootSelector::Study {
            id: "structural_transient".into(),
        }),
        workers: Some(1),
        ..Default::default()
    };
    let LocalFeaExecution::Study(case) = execute_checked_fea_locally(&checked, options)
        .await
        .unwrap()
    else {
        panic!("expected one study");
    };
    let published = serde_json::to_string(&case.publication).unwrap();
    assert!(
        published.contains("the assessment function took longer than 30 s"),
        "{published}"
    );
}
