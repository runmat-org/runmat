//! A checked study publishes its meshes, evidence and results in one result
//! transaction through the result store's provider, never through the
//! process's installed provider. Reruns reuse the stored mesh, and a stale
//! mesh object under the same name is replaced. After every publication the
//! results reopen the way Desktop and the agent open them, outside any artifact
//! scope: the run document, the attempt list, the results query, field values,
//! the field scene, the `fea.results` object and a reassessment.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_execution_runner_native::{
    execute_checked_fea_locally, LocalFeaExecution, LocalFeaExecutionOptions,
};
use runmat_filesystem::{FsProvider, MemoryFsProvider, SandboxFsProvider};
use runmat_runtime::analysis::{
    storage::{configure_artifact_store, AnalysisArtifactStoreConfig},
    FeaCheckStatus, FeaRootSelector, FeaRuntimeConfig,
};

#[path = "large_publication.rs"]
pub(super) mod large_publication;

#[path = "cancelled_run.rs"]
mod cancelled_run;

#[path = "transaction_server.rs"]
mod transaction_server;
use transaction_server::TransactionServer;

/// A shared cloud project: the result store's provider refuses direct access,
/// and the project server commits through scoped workspace streaming, the
/// only publication path a 0.7.3 remote provider has.
fn cloud_project(cache: PathBuf, server: Arc<MemoryFsProvider>) -> Arc<dyn FsProvider> {
    Arc::new(
        SandboxFsProvider::new(cache)
            .unwrap()
            .with_captured_io(Arc::new(TransactionServer::new(server)))
            .with_workspace_transfer_prefix("/".to_owned())
            .unwrap(),
    )
}

/// Reads and writes of the result store under test.
trait ResultFiles {
    fn list(&self, directory: &Path) -> Vec<String>;
    fn read(&self, path: &Path) -> Vec<u8>;
    fn plant(&self, path: &Path, bytes: &[u8]);
}

struct ServerFiles(Arc<MemoryFsProvider>);
impl ResultFiles for ServerFiles {
    fn list(&self, directory: &Path) -> Vec<String> {
        let mut names: Vec<_> = futures::executor::block_on(self.0.read_dir(directory))
            .unwrap_or_default()
            .into_iter()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
    fn read(&self, path: &Path) -> Vec<u8> {
        self.0.read_project_path(path).unwrap()
    }
    fn plant(&self, path: &Path, bytes: &[u8]) {
        self.0.write_project_path(path, bytes).unwrap();
    }
}

struct DiskFiles;
impl ResultFiles for DiskFiles {
    fn list(&self, directory: &Path) -> Vec<String> {
        // A native coherent scope keeps its publication journal in `.artifacts`.
        let mut names: Vec<_> = std::fs::read_dir(directory)
            .map(|entries| {
                entries
                    .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                    .filter(|name| name != ".artifacts")
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }
    fn read(&self, path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap()
    }
    fn plant(&self, path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).unwrap();
    }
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
    let source = project.join("study.fea");
    std::fs::write(
        &source,
        include_str!("../../../runmat-cli/tests/fixtures/typed_box_loaded_static.fea"),
    )
    .unwrap();
    std::fs::write(
        project.join("materials.module"),
        include_str!("../../../runmat-cli/tests/fixtures/materials.module"),
    )
    .unwrap();
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", project.join("native-state"));
    cancelled_run::run(&source).await;

    // A shared cloud project: the store's provider refuses direct access and
    // commits through the project server's transactions.
    let server = Arc::new(MemoryFsProvider::new());
    // The project folder exists on the server before the first run.
    server
        .create_dir_all(Path::new("/.artifacts"))
        .await
        .unwrap();
    let sandbox = cloud_project(project.join("sandbox-cache"), server.clone());
    exercise(
        "transaction provider",
        &source,
        Some(sandbox),
        PathBuf::from("/.artifacts"),
        &ServerFiles(server),
    )
    .await;

    // A local project folder: the same publication writes directly.
    exercise(
        "local provider",
        &source,
        None,
        project.join("local-results"),
        &DiskFiles,
    )
    .await;
    runmat_runtime::analysis::storage::configure_artifact_store_from_env().unwrap();
}

async fn exercise(
    label: &str,
    source: &Path,
    store_provider: Option<Arc<dyn FsProvider>>,
    root: PathBuf,
    files: &dyn ResultFiles,
) {
    let previous = runmat_runtime::analysis::replace_fea_runtime(FeaRuntimeConfig {
        artifact_root: Some(root.clone()),
        study_artifact_root: Some(root.join("studies")),
        ..Default::default()
    })
    .unwrap();
    // The store captures the provider installed when it is configured. The
    // run itself keeps the process's native provider installed, as Desktop
    // keeps its pinned input snapshot installed.
    match store_provider {
        Some(provider) => {
            let _store = runmat_filesystem::replace_provider(provider);
            configure_artifact_store(AnalysisArtifactStoreConfig::Filesystem {
                root: root.clone(),
            })
            .unwrap();
        }
        None => {
            configure_artifact_store(AnalysisArtifactStoreConfig::Filesystem { root: root.clone() })
                .unwrap()
        }
    }
    let meshes = root.join("meshes");

    let (first, checked) = run_study(label, source).await;
    let mut stored = files.list(&meshes);
    assert_eq!(
        stored.len(),
        2,
        "{label}: mesh and meshing evidence: {stored:?}"
    );
    let mesh_name = stored
        .iter()
        .find(|name| name.ends_with(".solver-mesh.cbor"))
        .cloned()
        .unwrap_or_else(|| panic!("{label}: no solver mesh in {stored:?}"));
    let mesh_path = meshes.join(&mesh_name);
    let mesh_bytes = files.read(&mesh_path);
    assert!(
        !files.list(&root.join("studies")).is_empty(),
        "{label}: study evidence was not committed"
    );
    // Result objects and the manifest sit beside meshes/ and studies/.
    let top = files.list(&root);
    assert!(
        top.iter().any(|name| name != "meshes" && name != "studies"),
        "{label}: result objects were not committed: {top:?}"
    );
    reopen(label, source, &checked, &first).await;

    // A rerun reuses the stored mesh object unchanged.
    let (second, checked) = run_study(label, source).await;
    // Meshing evidence records each run's own meshing (for example its
    // timing), so a rerun may add an evidence object; the mesh is reused.
    stored = files.list(&meshes);
    let meshes_stored = stored
        .iter()
        .filter(|name| name.ends_with(".solver-mesh.cbor"))
        .count();
    assert_eq!(meshes_stored, 1, "{label}: rerun added a mesh: {stored:?}");
    assert_eq!(
        files.read(&mesh_path),
        mesh_bytes,
        "{label}: rerun changed the mesh"
    );
    reopen(label, source, &checked, &second).await;

    // A stale object from an earlier failed run is replaced.
    files.plant(&mesh_path, b"stale mesh object from an earlier run");
    let (third, checked) = run_study(label, source).await;
    assert_eq!(
        files.read(&mesh_path),
        mesh_bytes,
        "{label}: the stale mesh was not replaced"
    );
    reopen(label, source, &checked, &third).await;

    // A sweep publishes one study run per case; each case reopens.
    let sweep = source.with_file_name("sweep.fea");
    std::fs::write(
        &sweep,
        sweep_source(&std::fs::read_to_string(source).unwrap()),
    )
    .unwrap();
    let cases = run_sweep(label, &sweep).await;
    assert_eq!(cases.len(), 2, "{label}: expected two sweep cases");
    for case in &cases {
        reopen_results(label, &sweep, case).await;
    }
    runmat_runtime::analysis::replace_fea_runtime(previous).unwrap();
}

async fn run_study(
    label: &str,
    source: &Path,
) -> (
    runmat_runtime::analysis::AnalysisStudyRunData,
    runmat_core::CheckedFeaSessionSource,
) {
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
    let options = LocalFeaExecutionOptions {
        root: Some(study_root()),
        workers: Some(1),
        cpu_threads_per_worker: Some(
            runmat_analysis_fea::planning::resource::LocalThreadCount::new(1).unwrap(),
        ),
        ..Default::default()
    };
    let completed = execute_checked_fea_locally(&checked, options)
        .await
        .unwrap_or_else(|error| panic!("{label}: run failed: {error}"));
    let LocalFeaExecution::Study(case) = completed else {
        panic!("{label}: expected one study");
    };
    (case.publication, checked)
}

/// The loaded box with its load as a study input, swept over two loads.
fn sweep_source(study: &str) -> String {
    let swept = study
        .replace(
            "model loaded_box {\n",
            "model loaded_box {\n    input load : force { default = 1 kN }\n",
        )
        .replace("= [0, -1, 0.5] kN", "= [0, -input.load, 0]")
        .replace(
            "study box_static {\n",
            "study box_static {\n    input load : force { default = 1 kN }\n",
        )
        .replace(
            "model = model.loaded_box\n",
            "model = model.loaded_box(load = input.load)\n",
        );
    format!(
        "{swept}\nsweep load_cases over study.box_static {{\n    axis load {{\n        light = 0.5 kN\n        heavy = 1.5 kN\n    }}\n}}\n"
    )
}

async fn run_sweep(
    label: &str,
    source: &Path,
) -> Vec<runmat_runtime::analysis::AnalysisStudyRunData> {
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let checked = session
        .load_and_check_fea_source_path(source)
        .await
        .unwrap();
    assert_eq!(
        checked.check_result().status,
        FeaCheckStatus::Valid,
        "{label}: {:?}",
        checked.check_result().diagnostics
    );
    let options = LocalFeaExecutionOptions {
        root: Some(FeaRootSelector::Sweep {
            id: "load_cases".into(),
        }),
        workers: Some(1),
        cpu_threads_per_worker: Some(
            runmat_analysis_fea::planning::resource::LocalThreadCount::new(1).unwrap(),
        ),
        ..Default::default()
    };
    let completed = execute_checked_fea_locally(&checked, options)
        .await
        .unwrap_or_else(|error| panic!("{label}: sweep failed: {error}"));
    let LocalFeaExecution::Sweep { cases, .. } = completed else {
        panic!("{label}: expected a sweep");
    };
    cases
        .into_iter()
        .map(|case| {
            case.outcome
                .unwrap_or_else(|error| panic!("{label}: case {} failed: {error}", case.case_id))
                .publication
        })
        .collect()
}

fn study_root() -> FeaRootSelector {
    FeaRootSelector::Study {
        id: "box_static".into(),
    }
}

/// Open a published run the way Desktop and the agent do: synchronous calls
/// outside any artifact scope, then a reassessment that saves its evidence.
async fn reopen(
    label: &str,
    source: &Path,
    checked: &runmat_core::CheckedFeaSessionSource,
    run: &runmat_runtime::analysis::AnalysisStudyRunData,
) {
    reopen_results(label, source, run).await;
    reassess(label, checked, run).await;
}

async fn reopen_results(
    label: &str,
    source: &Path,
    run: &runmat_runtime::analysis::AnalysisStudyRunData,
) {
    use runmat_runtime::analysis::{
        analysis_document_study_result, analysis_field_page_by_run_id_op,
        analysis_results_by_run_id_op, field_scene, storage, AnalysisFieldRequestOptions,
        AnalysisFieldSelection, AnalysisResultsQuery,
    };
    use runmat_runtime::operations::OperationContext;
    let run_id = run.steps[0].run_id.clone();

    // The run document Desktop shows when a run finishes.
    let document =
        analysis_document_study_result(source.display().to_string(), run.clone(), Vec::new())
            .unwrap_or_err(label, "run document");
    assert!(
        !document.field_bindings.is_empty(),
        "{label}: the run document has no fields"
    );

    // The results panel: committed attempts and the attempt the id resolves to.
    let attempts = storage::run_attempts(&run_id).unwrap_or_err(label, "attempt list");
    let resolved = storage::resolve_run_attempt(&run_id).unwrap_or_err(label, "attempt");
    assert!(
        attempts.is_empty() || attempts.last() == Some(&resolved),
        "{label}: {run_id} resolves to {resolved}, not the latest of {attempts:?}"
    );
    assert!(
        storage::load_run_metadata(&run_id)
            .unwrap_or_err(label, "run metadata")
            .is_some(),
        "{label}: run metadata of {run_id} is missing"
    );

    // The results query, metadata only and with field values.
    let metadata = analysis_results_by_run_id_op(
        &run_id,
        AnalysisResultsQuery::metadata_only(),
        OperationContext::new(None, None),
    )
    .map_err(|error| error.message)
    .unwrap_or_err(label, "results metadata");
    let field_id = metadata
        .data
        .field_descriptors
        .iter()
        .find(|descriptor| descriptor.field_id.contains("displacement"))
        .or_else(|| metadata.data.field_descriptors.first())
        .unwrap_or_else(|| panic!("{label}: {run_id} has no fields"))
        .field_id
        .clone();
    let values = analysis_results_by_run_id_op(
        &run_id,
        AnalysisResultsQuery {
            include_field_values: true,
            ..AnalysisResultsQuery::metadata_only()
        },
        OperationContext::new(None, None),
    )
    .map_err(|error| error.message)
    .unwrap_or_err(label, "results with field values");
    assert!(
        values
            .data
            .fields
            .iter()
            .any(|field| field.field_id == field_id),
        "{label}: the results query returned no values for {field_id}"
    );

    // One field's values, as the field inspector pages them.
    let page = analysis_field_page_by_run_id_op(
        &run_id,
        AnalysisFieldSelection::new(field_id.clone(), None),
        AnalysisFieldRequestOptions::default(),
        OperationContext::new(None, None),
    )
    .map_err(|error| error.message)
    .unwrap_or_err(label, "field page");
    assert!(page.data.count > 0, "{label}: field {field_id} is empty");

    probe_and_extrema(label, run, &metadata.data);

    // The result view: render tiles, field values and the solver mesh.
    let (scene, _, _) = field_scene::build_scene_view(
        &run_id,
        Some(&field_id),
        "true",
        1.0,
        true,
        None,
        &Default::default(),
    )
    .map_err(|error| error.to_string())
    .unwrap_or_err(label, "field scene");
    assert!(
        !scene.chunks.is_empty(),
        "{label}: the field scene has no meshes"
    );
    solver_mesh_scene_and_extrema(label, run, &field_id);

    // The `fea.results` object a script or the agent opens.
    runmat_runtime::call_builtin_async("fea.results", &[run_id.as_str().into()])
        .await
        .map_err(|error| error.to_string())
        .unwrap_or_err(label, "fea.results");
}

/// The field scene and its extrema drawn from the run's solver mesh, which the
/// study run published under the result store's root: a corner-detail scene
/// (the payload-budget scene, which reads the mesh, not the render tiles) and
/// the field-scene extrema over the mesh's nodes and elements.
fn solver_mesh_scene_and_extrema(
    label: &str,
    run: &runmat_runtime::analysis::AnalysisStudyRunData,
    field_id: &str,
) {
    use runmat_runtime::analysis::{
        field_scene::{self, extrema, legend::ScalarScale, regions::ViewRegions, SceneShape},
        AnalysisFieldSelection, SurfaceDetail,
    };
    let run_id = run.steps[0].run_id.clone();
    let mesh = run
        .solver_mesh_artifact_path
        .clone()
        .unwrap_or_else(|| panic!("{label}: the study run names no solver mesh"));
    let selection = AnalysisFieldSelection::new(field_id.to_owned(), None);
    let (scene, _, _) = field_scene::build_scene(
        &run_id,
        Some(&mesh),
        Some(&selection),
        None,
        ScalarScale::default(),
        SceneShape {
            mode: "undeformed",
            exaggeration: 1.0,
            deformation: None,
            show_undeformed_outline: false,
        },
        &ViewRegions::default(),
        SurfaceDetail::Corners,
    )
    .unwrap_or_err(label, "solver-mesh field scene");
    assert!(
        !scene.chunks.is_empty(),
        "{label}: the solver-mesh field scene has no meshes"
    );

    let (nodes, elements) =
        extrema::solver_mesh_entities(&mesh).unwrap_or_err(label, "field-scene solver mesh");
    assert!(
        !nodes.is_empty() && !elements.is_empty(),
        "{label}: the solver mesh has no nodes or elements"
    );
    let found = extrema::field_extrema(&run_id, &selection, Some(&nodes), Some(&elements))
        .unwrap_or_err(label, "field-scene extrema");
    assert!(
        found.minimum.value <= found.maximum.value,
        "{label}: field-scene extrema {} > {}",
        found.minimum.value,
        found.maximum.value
    );
}

/// The results picker's reads: the von Mises extremes, a probe at the peak element, and the
/// displacement extremes against the study's published peak output.
fn probe_and_extrema(
    label: &str,
    run: &runmat_runtime::analysis::AnalysisStudyRunData,
    metadata: &runmat_runtime::analysis::AnalysisResultsData,
) {
    use runmat_analysis_core::ObservationQuantity;
    use runmat_runtime::analysis::{
        analysis_results_extrema_by_run_id_op, analysis_results_probe_by_run_id_op,
        AnalysisFieldLocation, AnalysisResultsExtremaRequest, AnalysisResultsProbeData,
        AnalysisResultsProbeElementPoint, AnalysisResultsProbeInterpolation,
        AnalysisResultsProbeLocation, AnalysisResultsProbeNode, AnalysisResultsProbeQuantity,
        AnalysisResultsProbeRequest, AnalysisResultsProbeSlot, AnalysisResultsProbeTarget,
    };
    use runmat_runtime::operations::OperationContext;
    let run_id = run.steps[0].run_id.clone();
    let mesh = run
        .solver_mesh_artifact_path
        .clone()
        .unwrap_or_else(|| panic!("{label}: the study run names no solver mesh"));
    let field_of = |quantity: ObservationQuantity, location: AnalysisFieldLocation| {
        metadata
            .field_descriptors
            .iter()
            .find(|d| d.layout.quantity == quantity && d.location == location)
            .unwrap_or_else(|| panic!("{label}: no {quantity:?} field at {location:?}"))
            .field_id
            .clone()
    };
    let von_mises = field_of(
        ObservationQuantity::VonMisesStress,
        AnalysisFieldLocation::Element,
    );
    let extrema = |field_id: &str| {
        analysis_results_extrema_by_run_id_op(
            AnalysisResultsExtremaRequest {
                run_id: run_id.clone(),
                field_id: field_id.to_string(),
                solver_mesh_artifact_path: Some(mesh.clone()),
                component: None,
                mode: None,
                region: None,
            },
            OperationContext::new(None, None),
        )
        .map_err(|error| format!("{}: {}", error.error_code, error.message))
        .unwrap_or_err(label, "extrema")
        .data
    };
    let stress = extrema(&von_mises);
    assert!(stress.max.value > 0.0 && stress.min.value <= stress.max.value);
    let peak_element = stress
        .max
        .element
        .expect("an element field's extreme is an element");
    let probe = analysis_results_probe_by_run_id_op(
        AnalysisResultsProbeRequest {
            run_id: run_id.clone(),
            field_id: von_mises.clone(),
            solver_mesh_artifact_path: Some(mesh.clone()),
            component: None,
            mode: None,
            at: AnalysisResultsProbeTarget::Many(vec![
                AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
                    element: peak_element,
                    point_m: stress.max.position_m,
                }),
                AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
                    element: peak_element,
                    point_m: [1.0e3, 1.0e3, 1.0e3],
                }),
            ]),
        },
        OperationContext::new(None, None),
    )
    .map_err(|error| format!("{}: {}", error.error_code, error.message))
    .unwrap_or_err(label, "probe")
    .data;
    let AnalysisResultsProbeData::Batch(batch) = probe else {
        panic!("{label}: a list probe answers with slots");
    };
    match &batch.values[..] {
        [AnalysisResultsProbeSlot::Value(value), AnalysisResultsProbeSlot::Error(outside)] => {
            assert_eq!(
                value.value,
                AnalysisResultsProbeQuantity::Scalar(stress.max.value),
                "{label}: the probe at the peak element reads the peak"
            );
            assert_eq!(
                value.interpolation,
                AnalysisResultsProbeInterpolation::ElementConstant
            );
            assert_eq!(value.distance_to_element_m, 0.0);
            assert_eq!(
                outside.error.error_code,
                "RM.FEA.RESULTS_PROBE.OUTSIDE_ELEMENT"
            );
        }
        other => panic!("{label}: unexpected probe slots {other:?}"),
    }

    // The displacement magnitude extremes, against the published peak output (`max` of the
    // displacement magnitude over the only body) and a nodal probe at the peak node.
    let displacement = field_of(
        ObservationQuantity::Displacement,
        AnalysisFieldLocation::Node,
    );
    let motion = extrema(&displacement);
    let peak = run
        .assessments
        .iter()
        .filter_map(|assessment| assessment.evidence.as_ref())
        .find(|evidence| evidence.source_field_id.as_deref() == Some(displacement.as_str()))
        .unwrap_or_else(|| panic!("{label}: the study publishes no displacement peak"));
    assert!(
        (motion.max.value - peak.value).abs() <= 1.0e-12 * peak.value.abs(),
        "{label}: extrema max {} differs from the published peak {}",
        motion.max.value,
        peak.value
    );
    let at_node = analysis_results_probe_by_run_id_op(
        AnalysisResultsProbeRequest {
            run_id: run_id.clone(),
            field_id: displacement,
            solver_mesh_artifact_path: Some(mesh),
            component: None,
            mode: None,
            at: AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::Node(
                AnalysisResultsProbeNode {
                    node: motion.max.node.expect("a nodal extreme is a node"),
                },
            )),
        },
        OperationContext::new(None, None),
    )
    .map_err(|error| format!("{}: {}", error.error_code, error.message))
    .unwrap_or_err(label, "nodal probe")
    .data;
    let AnalysisResultsProbeData::One(at_node) = at_node else {
        panic!("{label}: one location answers with one value");
    };
    assert_eq!(
        at_node.value,
        AnalysisResultsProbeQuantity::Scalar(motion.max.value)
    );
}

/// A reassessment of the saved study, which saves its own evidence.
async fn reassess(
    label: &str,
    checked: &runmat_core::CheckedFeaSessionSource,
    run: &runmat_runtime::analysis::AnalysisStudyRunData,
) {
    let manifest = run
        .result_manifest_artifact_path
        .clone()
        .unwrap_or_else(|| panic!("{label}: the run has no result manifest"));
    let definition: runmat_execution::Digest =
        serde_json::from_value(serde_json::Value::String(run.study_fingerprint.clone())).unwrap();
    let runmat_runtime::analysis::ResolvedFeaRoot::Study(study) =
        checked.resolve_root(Some(&study_root())).unwrap()
    else {
        panic!("{label}: expected a study root");
    };
    let reassessed = runmat_execution_runner_native::reassess_saved_fea_locally(
        checked,
        definition,
        Path::new(&manifest),
        &study.study,
        runmat_runtime::analysis::assessment::AssessmentEvaluationLimits::default(),
        64 * 1024 * 1024,
    )
    .await
    .unwrap_or_err(label, "reassessment");
    assert!(
        !reassessed.assessments.is_empty(),
        "{label}: the reassessment has no assessments"
    );
}

trait UnwrapOrErr<T> {
    fn unwrap_or_err(self, label: &str, what: &str) -> T;
}
impl<T, E: std::fmt::Display> UnwrapOrErr<T> for Result<T, E> {
    fn unwrap_or_err(self, label: &str, what: &str) -> T {
        self.unwrap_or_else(|error| panic!("{label}: opening the {what} failed: {error}"))
    }
}
