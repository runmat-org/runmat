//! A cluster simulation from the submission to the result, without a server: the sender packs it,
//! the main program's composition runs it on a loopback worker node, and the sender reads the
//! downloaded result. Every result has the values of a run on this machine.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat::commands::fea::cluster_round_trip::{send, SavedStudy, SentSimulation};
use runmat_analysis_core::{AssessmentStatus, AuthoredStudyInputBinding};
use runmat_execution_runner_native::{
    execute_prepared_fea_study_locally, execute_study_root_on_pool, execute_sweep_root_on_pool,
    prepare_checked_fea_study, reassess_saved_fea_locally, CompletedFeaStudyResult,
    LocalFeaExecutionOptions, RemoteStudyRootOutcome,
};
use runmat_execution_transport_native::control::ResourceRequest;
use runmat_process_host::HiddenMode;
use runmat_runtime::analysis::{FeaRootSelector, ResolvedFeaRoot};

#[path = "../../runmat-execution-runner-native/tests/support/box_fixture.rs"]
mod box_fixture;
#[path = "../../runmat-execution-runner-native/tests/support/fea_admission.rs"]
mod fea_admission;
#[path = "../../runmat-execution-runner-native/tests/support/loopback_cluster.rs"]
mod loopback_cluster;
#[path = "../../runmat-execution-runner-native/tests/support/native_host.rs"]
mod native_host;

const MATERIALS: &str = r#"
material steel = {
 mass_density = 7850 kg/m^3
 elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
}
material conductor = {
 mass_density = 2 kg/m^3
 thermal = { reference_temperature = 300 K, modulus_temperature_coefficient = 0 K^-1
  conductivity = 3 W/m/K, specific_heat = 4 J/kg/K, expansion_coefficient = 0 K^-1 }
}
"#;

/// Where a run had its memory and which way it solved. A run on a cluster does not know them.
const PLACEMENT_ENTRIES: [&str; 2] = ["effective_memory_ceiling_bytes", "static_solve_path"];

/// Identities of a structural solve and of what it produced. They cover the resource plan of the
/// solve, with the CPU, memory and time of its worker, so the place of the run changes them. The
/// solved values have a digest of their own, `source_payload_digest`, and the inputs of the study
/// have the definition digest: both are compared.
const SOLVE_IDENTITIES: [&str; 6] = [
    "states/N/identity",
    "states/N/source_result",
    "steps/N/numerical_receipt/identity",
    "steps/N/numerical_receipt/source_result",
    "steps/N/numerical_receipt/source_workload",
    "steps/N/solver_result_identity",
];

/// A structural study, two sweeps over it and a thermal study of the same box. The cases of each
/// sweep have the same mesh.
const STUDIES: &str = r#"
import { steel } from "./materials.module"
import { conductor } from "./materials.module"

geometry part {
 file = "./box.brep"; units = m
 region body : solid { select id "solid_000001"; expect exactly_one }
 region cold : face { select id "face_000001"; expect exactly_one }
 region hot : face { select id "face_000002"; expect exactly_one }
}
mesh volume on geometry.part { tetrahedra { order = linear; target_size = 1.5 m; maximum_deviation = 0.02 m } }
model bar {
 input load : force { default = 1 kN }
 assign material.steel to geometry.part.region.body
 constraint support { structural.fixed { target = geometry.part.region.cold } }
 load pull { force on geometry.part.region.hot = [input.load, 0, 0] }
 load_case service { include load.pull }
}
model heat {
 thermal { reference_temperature = 300 K }
 assign material.conductor to geometry.part.region.body
 constraint cold { thermal.temperature { target = geometry.part.region.cold; value = 300 K } }
 constraint hot { thermal.temperature { target = geometry.part.region.hot; value = 350 K } }
}
study pull {
 input load : force { default = 1 kN }
 geometry = geometry.part; mesh = mesh.volume; model = model.bar(load = input.load)
 analysis solve { structural static {} }
 output displacement = analysis.solve.field.node.displacement
 output peak = max(magnitude(analysis.solve.field.node.displacement), over = geometry.part.region.body)
 assessment deflection { value = output.peak; maximum = 1 mm; evidence = authored_samples }
}
sweep loads over study.pull {
 axis load { low = 0.5 kN; high = 1.5 kN }
}
sweep four_loads over study.pull {
 axis load { a = 0.5 kN; b = 0.75 kN; c = 1.25 kN; d = 1.5 kN }
}
study warm {
 geometry = geometry.part; mesh = mesh.volume; model = model.heat
 analysis solve { thermal steady {} }
 output temperature = analysis.solve.field.node.temperature
}
"#;

fn main() {
    native_host::run(run);
}

fn run() {
    let mode = std::env::args_os().nth(1);
    let is = |hidden: HiddenMode| mode.as_deref() == Some(std::ffi::OsStr::new(hidden.marker()));
    // The runs on this machine start this program again as their worker.
    if is(HiddenMode::ExecutionWorker) {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(runmat_execution_runner_native::run_worker_stdio())
            .unwrap();
        return;
    }
    if is(HiddenMode::MeshingWorker) {
        let root = std::env::var_os(runmat_execution_runner_native::NATIVE_OBJECT_STORE_ROOT_ENV)
            .expect("meshing worker object-store root");
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(runmat_execution_runner_native::run_meshing_worker_stdio(
                Arc::new(runmat_execution_runner_native::native_meshing_kernel_dispatcher()),
                Path::new(&root),
                runmat_execution_runner_native::NativeMeshingHostLimits::default(),
            ))
            .unwrap();
        return;
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(runmat::app::EXECUTION_STACK_BYTES)
        .build()
        .unwrap()
        .block_on(fea_admission::context().run_future(round_trips()));
}

async fn round_trips() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_project(directory.path());
    runmat_runtime::analysis::configure_fea_runtime(Default::default()).unwrap();
    // Every case runs, so that one report names all that fail.
    let mut failures = Vec::new();
    for (selector, nodes) in [
        (FeaRootSelector::Study { id: "pull".into() }, 1),
        (FeaRootSelector::Study { id: "warm".into() }, 1),
        (FeaRootSelector::Sweep { id: "loads".into() }, 1),
        (
            FeaRootSelector::Sweep {
                id: "four_loads".into(),
            },
            2,
        ),
    ] {
        match round_trip(&path, &selector, nodes).await {
            Ok(cases) => println!("{selector:?}: {cases} result(s) equal the local run"),
            Err(error) => failures.push(format!("{selector:?}: {error:#}")),
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn write_project(root: &Path) -> PathBuf {
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", root.join("native-state"));
    std::env::set_var("RUNMAT_FEA_ARTIFACT_ROOT", root.join("runtime-artifacts"));
    std::env::set_var(
        "RUNMAT_FEA_STUDY_ARTIFACT_ROOT",
        root.join("study-artifacts"),
    );
    runmat_runtime::analysis::storage::configure_artifact_store_from_env().unwrap();
    let source = root.join("src");
    std::fs::create_dir_all(&source).unwrap();
    std::fs::write(
        root.join("runmat.toml"),
        "[package]\nname = \"cluster-result\"\n[sources]\nroots = [\"src\"]\n",
    )
    .unwrap();
    std::fs::write(source.join("box.brep"), box_fixture::BOX_BREP).unwrap();
    std::fs::write(source.join("materials.module"), MATERIALS).unwrap();
    let path = source.join("main.fea");
    std::fs::write(&path, box_fixture::box_selectors(STUDIES)).unwrap();
    path
}

/// Send, run and read one root.
async fn cluster_results(
    path: &Path,
    selector: &FeaRootSelector,
    nodes: u32,
) -> anyhow::Result<Vec<Result<SavedStudy, String>>> {
    let run_id = run_id(selector);
    let cli = <runmat::Cli as clap::Parser>::try_parse_from(["runmat", "main.fea"])?;
    let (sent, saved) = send(path, selector, &cli, &run_id).await?;
    assert_eq!(sent.worker_cpu_millicores, 1_000);
    let sent_revision = sent.checked_revision;
    let is_sweep = matches!(selector, FeaRootSelector::Sweep { .. });
    let outcome = run_on_cluster(sent, &run_id, is_sweep, nodes).await;
    let RemoteStudyRootOutcome::Completed { response, objects } = outcome else {
        anyhow::bail!("the run did not complete: {outcome:?}")
    };
    let results = saved.read(response, objects).await?;
    // The app shows a result as current while the check of the source has the revision of the run.
    let revision = check(path).await?.check_result().revision;
    anyhow::ensure!(
        revision == sent_revision,
        "the check has another revision after the run"
    );
    Ok(results)
}

fn run_id(selector: &FeaRootSelector) -> String {
    match selector {
        FeaRootSelector::Study { id } | FeaRootSelector::Sweep { id } => format!("run-{id}"),
    }
}

/// Compare each result of a root with a local run. Returns the number of results read.
async fn round_trip(path: &Path, selector: &FeaRootSelector, nodes: u32) -> anyhow::Result<usize> {
    let results = cluster_results(path, selector, nodes)
        .await?
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(anyhow::Error::msg)?;
    let run_id = run_id(selector);
    let local = local_results(path, selector, &run_id).await?;
    anyhow::ensure!(
        results.len() == local.len(),
        "{} results instead of {}",
        results.len(),
        local.len()
    );
    for (index, ((read, _), local)) in results.iter().zip(&local).enumerate() {
        let mut differences = Vec::new();
        differing_entries("", &values(read)?, &values(local)?, &mut differences);
        anyhow::ensure!(
            differences.is_empty(),
            "result {index} differs from the local run: {differences:#?}"
        );
        if let (
            CompletedFeaStudyResult::Structural(read),
            CompletedFeaStudyResult::Structural(local),
        ) = (read, local)
        {
            let definition = |result: &runmat_runtime::analysis::StructuralStudyResult| {
                result.definition_digest().map_err(anyhow::Error::msg)
            };
            anyhow::ensure!(definition(read)? == definition(local)?, "another study");
        }
    }
    if let [(CompletedFeaStudyResult::Structural(study), publication)] = results.as_slice() {
        reassess(path, selector, study, publication).await?;
    }
    Ok(results.len())
}

/// The sender judges the saved cluster result by a changed criterion, without a new run.
async fn reassess(
    path: &Path,
    selector: &FeaRootSelector,
    study: &runmat_runtime::analysis::StructuralStudyResult,
    publication: &runmat_runtime::analysis::AnalysisStudyRunData,
) -> anyhow::Result<()> {
    let original = std::fs::read_to_string(path)?;
    let manifest = publication.result_manifest_artifact_path.as_ref().unwrap();
    for (maximum, expected) in [
        ("maximum = 1 mm", AssessmentStatus::Passed),
        ("maximum = 1e-15 mm", AssessmentStatus::Failed),
    ] {
        std::fs::write(path, original.replace("maximum = 1 mm", maximum))?;
        let checked = check(path).await?;
        let ResolvedFeaRoot::Study(root) = checked.resolve_root(Some(selector))? else {
            anyhow::bail!("not a study")
        };
        let judged = reassess_saved_fea_locally(
            &checked,
            study.definition_digest().map_err(anyhow::Error::msg)?,
            Path::new(manifest),
            &root.study,
            Default::default(),
        )
        .await
        .map_err(anyhow::Error::msg)?;
        let status = &judged.assessments[0].result.status;
        anyhow::ensure!(*status == expected, "{maximum}: {status:?}");
    }
    std::fs::write(path, original)?;
    Ok(())
}

/// All entries of a structural result, and the digest of the values for any other physics.
fn values(result: &CompletedFeaStudyResult) -> anyhow::Result<serde_json::Value> {
    Ok(match result {
        CompletedFeaStudyResult::Structural(result) => serde_json::to_value(result.numerical())?,
        result => serde_json::to_value(result.numerical_digest().map_err(anyhow::Error::msg)?)?,
    })
}

/// The path and both values of every entry that differs, except the placement entries that the
/// cluster run leaves empty and the identities that the place of the run changes.
fn differing_entries(
    path: &str,
    cluster: &serde_json::Value,
    local: &serde_json::Value,
    differences: &mut Vec<String>,
) {
    use serde_json::Value;
    match (cluster, local) {
        (Value::Object(cluster), Value::Object(local)) => {
            for name in cluster.keys().chain(local.keys()).collect::<BTreeSet<_>>() {
                let [cluster, local] =
                    [cluster, local].map(|entries| entries.get(name).unwrap_or(&Value::Null));
                if cluster.is_null() && PLACEMENT_ENTRIES.contains(&name.as_str()) {
                    continue;
                }
                differing_entries(&format!("{path}/{name}"), cluster, local, differences);
            }
        }
        (Value::Array(cluster), Value::Array(local)) if cluster.len() == local.len() => {
            for (index, (cluster, local)) in cluster.iter().zip(local).enumerate() {
                differing_entries(&format!("{path}/{index}"), cluster, local, differences);
            }
        }
        _ if cluster == local => {}
        _ if SOLVE_IDENTITIES.contains(&&*without_positions(path)) => {}
        _ => {
            let short = |value: &Value| value.to_string().chars().take(80).collect::<String>();
            differences.push(format!(
                "{path}: {} instead of {}",
                short(cluster),
                short(local)
            ));
        }
    }
}

/// The entry's path below the kind of the result, with `N` for each position in a list.
fn without_positions(path: &str) -> String {
    path.split('/')
        .skip(2)
        .map(|name| {
            if name.parse::<usize>().is_ok() {
                "N"
            } else {
                name
            }
        })
        .collect::<Vec<_>>()
        .join("/")
}

async fn run_on_cluster(
    sent: SentSimulation,
    run_id: &str,
    is_sweep: bool,
    nodes: u32,
) -> RemoteStudyRootOutcome {
    let SentSimulation {
        bundle_archive,
        request,
        objects,
        worker_cpu_millicores,
        ..
    } = sent;
    let resources = ResourceRequest {
        cpu_millicores: worker_cpu_millicores.into(),
        memory_bytes: 4 << 30,
        scratch_bytes: 4 << 30,
        accelerators: Vec::new(),
        maximum_wall_millis: 1_800_000,
    };
    loopback_cluster::loopback_cluster(
        nodes,
        run_id,
        bundle_archive,
        worker_cpu_millicores,
        resources.memory_bytes,
        |pool| {
            let resources = &resources;
            async move {
                for object in objects {
                    pool.register_execution_object(object.reference, object.bytes)
                        .unwrap();
                }
                if is_sweep {
                    execute_sweep_root_on_pool(pool, &request, run_id, resources).await
                } else {
                    execute_study_root_on_pool(pool, &request, run_id, resources).await
                }
                .unwrap()
            }
        },
    )
    .await
}

async fn check(path: &Path) -> anyhow::Result<runmat_core::CheckedFeaSessionSource> {
    let manifest = path.ancestors().nth(2).unwrap().join("runmat.toml");
    let project = runmat_package::build_frozen_project(&manifest, BTreeSet::new())?;
    let mut session =
        runmat_core::RunMatSession::with_options(false, false).map_err(anyhow::Error::msg)?;
    session
        .install_project_handoff(runmat_package::FrozenProjectHandoff::new(project))
        .await?;
    session
        .load_and_check_fea_source_path(path)
        .await
        .map_err(anyhow::Error::msg)
}

/// The results of the same root on this machine, under the access of the same run: the results
/// name their objects, and the names contain the access.
async fn local_results(
    path: &Path,
    selector: &FeaRootSelector,
    run_id: &str,
) -> anyhow::Result<Vec<CompletedFeaStudyResult>> {
    let checked = check(path).await?;
    let (study, cases) = match checked.resolve_root(Some(selector))? {
        ResolvedFeaRoot::Study(study) => (study, vec![Vec::new()]),
        ResolvedFeaRoot::Sweep(sweep) => {
            let cases = sweep.sweep.expand_cases(&sweep.study.study)?;
            let inputs = cases.into_iter().map(|case| {
                case.bindings
                    .into_iter()
                    .map(|binding| AuthoredStudyInputBinding {
                        input_id: binding.input_id,
                        value: binding.value,
                    })
                    .collect::<Vec<_>>()
            });
            (sweep.study, inputs.collect())
        }
    };
    let options = LocalFeaExecutionOptions {
        workers: Some(1),
        ..Default::default()
    };
    let mut results = Vec::new();
    for inputs in cases {
        let prepared =
            prepare_checked_fea_study(&checked, study.clone(), &inputs, run_id, &options)
                .await
                .map_err(anyhow::Error::msg)?;
        let completed = execute_prepared_fea_study_locally(prepared, &options)
            .await
            .map_err(anyhow::Error::msg)?;
        results.push(completed.result);
    }
    Ok(results)
}
