//! A cluster simulation from the submission to the result, without a server: the sender packs it,
//! the main program's composition runs it on a loopback worker node, and the sender reads the
//! downloaded result. Every result has the values of a run on this machine.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Context as _;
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
#[path = "../../runmat-execution-runner-native/tests/support/family_studies.rs"]
mod family_studies;
#[path = "../../runmat-execution-runner-native/tests/support/fea_admission.rs"]
mod fea_admission;
#[path = "../../runmat-execution-runner-native/tests/support/loopback_cluster.rs"]
mod loopback_cluster;
#[path = "../../runmat-execution-runner-native/tests/support/native_host.rs"]
mod native_host;
#[path = "../../runmat-execution-runner-native/tests/support/same_result.rs"]
mod same_result;

const MATERIALS: &str = r#"
material steel = {
 mass_density = 7850 kg/m^3
 elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
}
material soft = {
 mass_density = 7850 kg/m^3
 elastic = { youngs_modulus = 200 GPa, poisson_ratio = 0.3 }
 plastic = { law = j2_isotropic_linear_hardening, yield_stress = 250 MPa, isotropic_hardening_modulus = 1 Pa }
}
"#;

/// The physics that have a file of their own. The structural study is in `STUDIES`. An ordinary run
/// takes the first two. With `--all-physics` it takes all of them, which is about ten minutes more.
const FAMILIES: [&str; 7] = [
    "thermal",
    "electrical",
    "magnetic",
    "maxwell",
    "acoustic",
    "fluid",
    "nonlinear",
];

/// Memory of a worker that has less than any machine that runs this test, and of one that has more.
const LESS_MEMORY: u64 = GIB;
const MORE_MEMORY: u64 = 1_024 * GIB;

/// Structural studies and sweeps over them. The cases of each sweep have the same mesh. One case of
/// `one_fails` ends within seconds, because its load overflows the balance check. One case of
/// `one_collapses` ends after all load steps that converge.
const STUDIES: &str = r#"
import { steel } from "./materials.module"
import { soft } from "./materials.module"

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
model yielding {
 input load : force { default = 1 kN }
 assign material.soft to geometry.part.region.body
 constraint support { structural.fixed { target = geometry.part.region.cold } }
 load pull { force on geometry.part.region.hot = [input.load, 0, 0] }
 load_case service { include load.pull }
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
sweep one_fails over study.pull {
 axis load { low = 0.5 kN; endless = 1e300 kN; high = 1.5 kN }
}
study collapse {
 input load : force { default = 1 kN }
 geometry = geometry.part; mesh = mesh.volume; model = model.yielding(load = input.load)
 analysis solve {
  structural nonlinear { start_load_factor = 0; end_load_factor = 1 }
  accuracy { algebraic_relative_tolerance = 1e-8 }
 }
 output displacement = analysis.solve.field.node.displacement
}
sweep one_collapses over study.collapse {
 axis load { low = 0.5 kN; endless = 1e9 kN; high = 1.5 kN }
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

const GIB: u64 = 1 << 30;

/// The workers of a run and the memory that each of them has.
#[derive(Clone, Copy)]
struct Workers {
    count: u32,
    memory_bytes: u64,
}

async fn round_trips() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_project(directory.path());
    runmat_runtime::analysis::configure_fea_runtime(Default::default()).unwrap();
    let study = |id: &str| FeaRootSelector::Study { id: id.into() };
    let sweep = |id: &str| FeaRootSelector::Sweep { id: id.into() };
    let workers = |count, memory_bytes| Workers {
        count,
        memory_bytes,
    };
    let mut roots = vec![
        (path.clone(), study("pull"), workers(1, 4 * GIB)),
        (path.clone(), sweep("loads"), workers(1, 4 * GIB)),
        (path.clone(), sweep("four_loads"), workers(2, 4 * GIB)),
    ];
    let all = std::env::args().any(|argument| argument == "--all-physics");
    let families = if all { &FAMILIES[..] } else { &FAMILIES[..2] };
    for family in families {
        let path = path.with_file_name(format!("{family}.fea"));
        roots.push((path, study("response"), workers(1, 4 * GIB)));
    }
    // A worker with less memory than this machine and one with more.
    let electrical = path.with_file_name("electrical.fea");
    for memory_bytes in [LESS_MEMORY, MORE_MEMORY] {
        let workers = workers(1, memory_bytes);
        roots.push((electrical.clone(), study("response"), workers));
    }
    // Every root runs, so that one report names all that fail.
    let mut failures = Vec::new();
    for (path, selector, workers) in roots {
        let name = run_id(&path, &selector, workers);
        let started = std::time::Instant::now();
        match round_trip(&path, &selector, workers).await {
            Ok(cases) => println!(
                "{name}: {cases} result(s) equal the local run, {:.1} s",
                started.elapsed().as_secs_f64()
            ),
            Err(error) => failures.push(format!("{name}: {error:#}")),
        }
    }
    for (sweep, reason) in [
        ("one_fails", "InvalidBalance"),
        ("one_collapses", "FEA_SOLVE_FAILED"),
    ] {
        if let Err(error) = a_failing_case(&path, sweep, reason).await {
            failures.push(format!("{sweep}: {error:#}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The case that fails says why. The others have their results or are cancelled.
async fn a_failing_case(path: &Path, sweep: &str, reason: &str) -> anyhow::Result<()> {
    let selector = FeaRootSelector::Sweep { id: sweep.into() };
    let workers = Workers {
        count: 1,
        memory_bytes: 4 * GIB,
    };
    let cases = cluster_results(path, &selector, workers).await?;
    let ends = cases
        .iter()
        .map(|case| case.as_ref().map_or_else(String::as_str, |_| "a result"))
        .collect::<Vec<_>>();
    // The cases come back in the order of their names.
    let [endless, others @ ..] = ends.as_slice() else {
        anyhow::bail!("the sweep has no cases")
    };
    anyhow::ensure!(
        endless.contains(reason)
            && others.len() == 2
            && others
                .iter()
                .all(|end| ["a result", "cancelled"].contains(end)),
        "{ends:#?}"
    );
    println!("{sweep}: {ends:#?}");
    Ok(())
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
    for (name, text) in family_studies::MODULES {
        std::fs::write(source.join(name), text).unwrap();
    }
    for family in FAMILIES {
        let study = match family {
            "thermal" => family_studies::THERMAL.to_string(),
            "electrical" => family_studies::ELECTRICAL.to_string(),
            "magnetic" => family_studies::MAGNETIC.to_string(),
            "maxwell" => family_studies::MAXWELL.to_string(),
            "acoustic" => family_studies::ACOUSTIC.to_string(),
            "fluid" => family_studies::FLUID.to_string(),
            _ => family_studies::nonlinear_source(),
        };
        let study = box_fixture::box_selectors(&study);
        std::fs::write(source.join(format!("{family}.fea")), study).unwrap();
    }
    path
}

/// Send, run and read one root.
async fn cluster_results(
    path: &Path,
    selector: &FeaRootSelector,
    workers: Workers,
) -> anyhow::Result<Vec<Result<SavedStudy, String>>> {
    let run_id = run_id(path, selector, workers);
    let cli = <runmat::Cli as clap::Parser>::try_parse_from(["runmat", "main.fea"])?;
    let (sent, saved) = send(path, selector, &cli, &run_id).await?;
    assert_eq!(sent.worker_cpu_millicores, 1_000);
    let sent_revision = sent.checked_revision;
    let is_sweep = matches!(selector, FeaRootSelector::Sweep { .. });
    let outcome = run_on_cluster(sent, &run_id, is_sweep, workers).await;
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

/// Every run has a name of its own, because it names the saved result.
fn run_id(path: &Path, selector: &FeaRootSelector, workers: Workers) -> String {
    let (FeaRootSelector::Study { id } | FeaRootSelector::Sweep { id }) = selector;
    let file = path.file_stem().unwrap().to_string_lossy();
    format!("run-{file}-{id}-{}gib", workers.memory_bytes / GIB)
}

/// Compare each result of a root with a local run. Returns the number of results read.
async fn round_trip(
    path: &Path,
    selector: &FeaRootSelector,
    workers: Workers,
) -> anyhow::Result<usize> {
    let results = cluster_results(path, selector, workers)
        .await?
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(anyhow::Error::msg)?;
    let run_id = run_id(path, selector, workers);
    let local = local_results(path, selector, &run_id).await?;
    anyhow::ensure!(
        results.len() == local.len(),
        "{} results instead of {}",
        results.len(),
        local.len()
    );
    for (index, ((read, _), local)) in results.iter().zip(&local).enumerate() {
        let differences = same_result::differences(read, local);
        anyhow::ensure!(
            differences.is_empty(),
            "result {index} differs from the local run: {differences:#?}"
        );
        if let CompletedFeaStudyResult::Structural(_) = read {
            anyhow::ensure!(definition(read)? == definition(local)?, "another study");
        }
        memory_ceilings(read, local, workers.memory_bytes)?;
    }
    if let [(study, publication)] = results.as_slice() {
        if !publication.assessments.is_empty() {
            reassess(path, selector, study, publication).await?;
            println!("the saved result was judged by two criteria");
        }
    }
    Ok(results.len())
}

/// Each step of a result has the memory ceiling that its run planned with: the memory of the
/// worker, here and on the cluster. A thermal study keeps the authored one.
fn memory_ceilings(
    cluster: &CompletedFeaStudyResult,
    local: &CompletedFeaStudyResult,
    worker_memory_bytes: u64,
) -> anyhow::Result<()> {
    if matches!(cluster, CompletedFeaStudyResult::Thermal(_)) {
        return Ok(());
    }
    let ceilings = |result: &CompletedFeaStudyResult| {
        let steps = result
            .family_compiled_study()
            .map(|study| study.model.sequence.steps.as_slice());
        steps
            .unwrap_or_default()
            .iter()
            .map(|step| step.accuracy.resources.resident_byte_budget())
            .collect::<Vec<_>>()
    };
    let (cluster, local) = (ceilings(cluster), ceilings(local));
    anyhow::ensure!(
        cluster.iter().all(|bytes| *bytes == worker_memory_bytes)
            && local
                .iter()
                .all(|bytes| (LESS_MEMORY + 1..MORE_MEMORY).contains(bytes)),
        "ceilings of the cluster run: {cluster:?}, of the local run: {local:?}"
    );
    Ok(())
}

fn definition(result: &CompletedFeaStudyResult) -> anyhow::Result<runmat_execution::Digest> {
    match result {
        CompletedFeaStudyResult::Structural(result) => {
            result.definition_digest().map_err(anyhow::Error::msg)
        }
        result => {
            let compiled = result
                .family_compiled_study()
                .context("no compiled study")?;
            Ok(compiled.definition_digest()?)
        }
    }
}

/// The sender judges the saved cluster result by a changed criterion, without a new run.
async fn reassess(
    path: &Path,
    selector: &FeaRootSelector,
    study: &CompletedFeaStudyResult,
    publication: &runmat_runtime::analysis::AnalysisStudyRunData,
) -> anyhow::Result<()> {
    let original = std::fs::read_to_string(path)?;
    let manifest = publication.result_manifest_artifact_path.as_ref().unwrap();
    let (passes, fails) = if original.contains("maximum = 3 V") {
        ("maximum = 3 V", "maximum = 1 V")
    } else {
        ("maximum = 1 mm", "maximum = 1e-15 mm")
    };
    for (maximum, expected) in [
        (passes, AssessmentStatus::Passed),
        (fails, AssessmentStatus::Failed),
    ] {
        std::fs::write(path, original.replace(passes, maximum))?;
        let checked = check(path).await?;
        let ResolvedFeaRoot::Study(root) = checked.resolve_root(Some(selector))? else {
            anyhow::bail!("not a study")
        };
        let judged = reassess_saved_fea_locally(
            &checked,
            definition(study)?,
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

async fn run_on_cluster(
    sent: SentSimulation,
    run_id: &str,
    is_sweep: bool,
    workers: Workers,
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
        memory_bytes: workers.memory_bytes,
        scratch_bytes: workers.memory_bytes,
        accelerators: Vec::new(),
        maximum_wall_millis: 1_800_000,
    };
    loopback_cluster::loopback_cluster(
        workers.count,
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
