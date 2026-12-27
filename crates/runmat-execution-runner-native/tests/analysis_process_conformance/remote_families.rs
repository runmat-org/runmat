//! Every authored family through the portable study root on a loopback multi-node cluster.
//!
//! Each study runs once locally on process-isolated workers and once through the remote driver
//! composition on QUIC loopback nodes. The client imports the remote closure, publishes it and
//! compares the solved values with the local run under the same artifact authority.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use runmat_analysis_core::AuthoredConstraintKind;
use runmat_execution::value::{ValuePayload, ValueRefKind};
use runmat_execution_artifact::archive::{write_bundle, ArchiveLimits};
use runmat_execution_artifact::cache::CacheImport;
use runmat_execution_artifact::object::ObjectInventoryLimits;
use runmat_execution_artifact::{
    ArtifactResult, ExecutionBundleBuilder, LogicalObject, ObjectNamespace,
    ProgramExecutionResponse,
};
use runmat_execution_runner_native::{
    execute_prepared_fea_study_locally, execute_study_root_on_pool, import_family_study_result,
    prepare_checked_fea_study, prepare_structural_study_root, LocalFeaExecutionOptions,
    RemoteStudyRootOutcome, StructuralStudyResultExpectation,
};
use runmat_execution_transport_native::control::ResourceRequest as AllocationResources;
use runmat_runtime::analysis::{FeaRootSelector, ResolvedFeaRoot};

use super::box_fixture::{box_selectors, BOX_BREP};
use super::family_studies::{
    nonlinear_source, ACOUSTIC, ELECTRICAL, FLUID, MAGNETIC, MAXWELL, MODULES, THERMAL,
};
use super::loopback_cluster_support::loopback_cluster;

/// Evidence for one family: local versus loopback-cluster digests and wall times.
pub(super) struct RemoteFamilyEvidence {
    pub family: &'static str,
    pub nodes: u32,
    pub local_digest: String,
    pub remote_digest: String,
    pub local_seconds: f64,
    pub remote_seconds: f64,
    /// Result bytes of the remote task that returned the most.
    pub largest_task_bytes: u64,
}

pub(super) async fn run() {
    let nodes = std::env::var("RUNMAT_REMOTE_FAMILY_NODES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(2);
    let selected = std::env::var("RUNMAT_REMOTE_FAMILY_ONLY").ok();
    // A finer mesh makes the thermal family send back results of any size.
    let thermal = match std::env::var("RUNMAT_REMOTE_FAMILY_THERMAL_SIZE") {
        Ok(size) => THERMAL
            .replace("target_size = 1.5 m", &format!("target_size = {size}"))
            .replace("order = linear", "order = quadratic"),
        Err(_) => THERMAL.into(),
    };
    let families: Vec<(&'static str, String)> = vec![
        ("thermal", box_selectors(&thermal)),
        ("electrical", box_selectors(ELECTRICAL)),
        ("magnetic", box_selectors(MAGNETIC)),
        ("maxwell", box_selectors(MAXWELL)),
        ("acoustic", box_selectors(ACOUSTIC)),
        ("fluid", box_selectors(FLUID)),
        ("nonlinear", nonlinear_source()),
    ];
    let mut evidence = Vec::new();
    for (family, source) in families {
        if selected.as_deref().is_some_and(|only| only != family) {
            continue;
        }
        eprintln!("remote family {family}: starting on {nodes} loopback nodes");
        evidence.extend(run_family(family, &source, nodes, false).await);
    }
    println!("| family | nodes | local digest | remote digest | local s | remote s | largest task bytes |");
    println!("|---|---|---|---|---|---|---|");
    for row in &evidence {
        println!(
            "| {} | {} | {} | {} | {:.2} | {:.2} | {} |",
            row.family,
            row.nodes,
            &row.local_digest[..16],
            &row.remote_digest[..16],
            row.local_seconds,
            row.remote_seconds,
            row.largest_task_bytes
        );
    }
}

/// The end of the cluster time ends a run, and the run says so.
pub(super) async fn cluster_time() {
    let evidence = run_family("fluid", &box_selectors(FLUID), 2, true).await;
    assert!(evidence.is_none());
}

/// Compares one family on both placements. With `end_early` its cluster time ends first, which
/// leaves nothing to compare.
async fn run_family(
    family: &'static str,
    source: &str,
    nodes: u32,
    end_early: bool,
) -> Option<RemoteFamilyEvidence> {
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", root.join("native-state"));
    std::env::set_var("RUNMAT_FEA_ARTIFACT_ROOT", root.join("runtime-artifacts"));
    std::env::set_var(
        "RUNMAT_FEA_STUDY_ARTIFACT_ROOT",
        root.join("study-artifacts"),
    );
    runmat_runtime::analysis::storage::configure_artifact_store_from_env().unwrap();
    std::fs::create_dir_all(root.join("src")).unwrap();
    let project_document = "[package]\nname = \"remote-family\"\n[sources]\nroots = [\"src\"]\n[runtime.language]\ncompat = \"matlab\"\n";
    std::fs::write(root.join("runmat.toml"), project_document).unwrap();
    std::fs::write(root.join("src/box.brep"), BOX_BREP).unwrap();
    for (name, text) in MODULES {
        std::fs::write(root.join("src").join(name), text).unwrap();
    }
    let path = root.join("src/main.fea");
    std::fs::write(&path, source).unwrap();
    let project =
        runmat_package::build_frozen_project(&root.join("runmat.toml"), BTreeSet::new()).unwrap();
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    session
        .install_project_handoff(runmat_package::FrozenProjectHandoff::new(project.clone()))
        .await
        .unwrap();
    let checked = session.load_and_check_fea_source_path(&path).await.unwrap();
    assert_eq!(
        checked.checked().check_result().status,
        runmat_runtime::analysis::FeaCheckStatus::Valid,
        "{family}: {:?}",
        checked.checked().check_result().diagnostics
    );
    let options = LocalFeaExecutionOptions {
        root: Some(FeaRootSelector::Study {
            id: "response".into(),
        }),
        workers: Some(nodes),
        ..Default::default()
    };
    let resolve = || {
        let ResolvedFeaRoot::Study(study) = checked.resolve_root(options.root.as_ref()).unwrap()
        else {
            panic!("{family}: expected a study root")
        };
        study
    };
    // One artifact authority for both placements: object identities then agree exactly.
    let authority = format!("remote-family-{family}");

    let started = Instant::now();
    let prepared = prepare_checked_fea_study(&checked, resolve(), &[], &authority, &options)
        .await
        .unwrap();
    let local = execute_prepared_fea_study_locally(prepared, &options)
        .await
        .unwrap_or_else(|error| panic!("{family}: local execution failed: {error}"));
    let local_seconds = started.elapsed().as_secs_f64();
    let local_digest = local.result.numerical_digest().unwrap().to_string();

    let started = Instant::now();
    let prepared = prepare_checked_fea_study(&checked, resolve(), &[], &authority, &options)
        .await
        .unwrap();
    let study_root = prepare_structural_study_root(prepared.root).unwrap();
    let expectation = study_root.result_expectation();
    let mut builder = ExecutionBundleBuilder::native(&project, prepared.revision.clone())
        .unwrap()
        .with_project_runtime_policy_object(
            runmat_core::cluster_settings::capture_project_policy(
                &runmat_config::runtime::ClusterRuntimePolicy::from_project_document(
                    project_document,
                    runmat_config::document::RunmatConfigFormat::Toml,
                )
                .unwrap(),
            )
            .unwrap(),
        )
        .unwrap()
        .with_compiled_package_closure();
    for program in study_root.required_programs() {
        builder = builder.with_materialized_program(
            program.recipe.clone(),
            program.artifact.form,
            program.artifact.executable_bytes.clone(),
        );
    }
    let mut bundle = Vec::new();
    write_bundle(
        &builder.build().unwrap(),
        &mut bundle,
        ArchiveLimits::default(),
    )
    .unwrap();
    let cpu_millicores = expectation
        .local_execution
        .checked_cpu_millicores()
        .unwrap();
    if end_early {
        cluster_time_ends_the_run(&study_root, &authority, bundle, cpu_millicores, nodes).await;
        return None;
    }
    let allocation = AllocationResources {
        cpu_millicores: cpu_millicores.into(),
        memory_bytes: 4 << 30,
        scratch_bytes: 4 << 30,
        accelerators: Vec::new(),
        maximum_wall_millis: 1_800_000,
    };
    let largest_task_bytes = std::sync::atomic::AtomicU64::new(0);
    let outcome = loopback_cluster(
        nodes,
        &authority,
        bundle,
        cpu_millicores,
        allocation.memory_bytes,
        |pool| {
            let study_root = &study_root;
            let largest_task_bytes = &largest_task_bytes;
            let allocation = &allocation;
            async move {
                for object in study_root.transport_objects().unwrap() {
                    pool.register_execution_object(object.reference, object.bytes)
                        .unwrap();
                }
                let outcome = execute_study_root_on_pool(
                    Arc::clone(&pool),
                    study_root.request(),
                    "family-study",
                    allocation,
                )
                .await
                .unwrap();
                for task in pool.snapshot().tasks.values() {
                    let bytes = task.committed.as_ref().map_or(0, |commit| {
                        let objects = commit.result.result_objects();
                        objects.iter().map(|object| object.encoded_length).sum()
                    });
                    largest_task_bytes.fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
                }
                println!("{family}: from the workers");
                print_object_sizes(
                    pool.snapshot()
                        .tasks
                        .values()
                        .filter_map(|task| task.committed.as_ref())
                        .flat_map(|commit| commit.result.result_objects()),
                );
                outcome
            }
        },
    )
    .await;
    let RemoteStudyRootOutcome::Completed { response, objects } = outcome else {
        panic!("{family}: remote study did not complete: {outcome:?}")
    };
    println!(
        "{family}: to the sender, answer of {} bytes",
        serde_json::to_vec(&response).unwrap().len()
    );
    print_object_sizes(objects.iter().map(|object| &object.reference));
    let cache = DownloadedObjects(Arc::new(
        objects
            .into_iter()
            .map(|object| (object.reference.logical_digest, object.bytes))
            .collect(),
    ));
    if family == "electrical" {
        refuses_another_study(&cache, &response, &expectation);
    }
    let remote = import_family_study_result(
        cache,
        response,
        &expectation,
        ObjectInventoryLimits::default(),
    )
    .unwrap_or_else(|error| panic!("{family}: remote import failed: {error}"));
    let remote_digest = remote.numerical_digest().unwrap();
    // The digests also cover the memory of each run. The values decide.
    let differences = super::same_result::differences(&remote, &local.result);
    assert!(differences.is_empty(), "{family}: {differences:#?}");
    assert!(
        local.result.mesh() == remote.mesh(),
        "{family}: the remote mesh differs from the local mesh"
    );
    // The imported closure publishes through the same owner as a local run.
    let publication =
        runmat_execution_runner_native::prepare_study_publication(&remote, "typed-remote")
            .unwrap_or_else(|error| panic!("{family}: remote publication failed: {error}"));
    runmat_execution_runner_native::complete_frozen_fea_assessments(publication, &[])
        .await
        .unwrap_or_else(|error| panic!("{family}: remote publication commit failed: {error}"));
    Some(RemoteFamilyEvidence {
        family,
        nodes,
        local_digest,
        remote_digest: remote_digest.to_string(),
        local_seconds,
        remote_seconds: started.elapsed().as_secs_f64(),
        largest_task_bytes: largest_task_bytes.into_inner(),
    })
}

/// A result can bring memory ceilings of its own, but no other difference. Here it claims to be the
/// study that the sender expects, and it was solved with the two potentials the other way round.
fn refuses_another_study(
    objects: &DownloadedObjects,
    response: &ProgramExecutionResponse,
    solved: &StructuralStudyResultExpectation,
) {
    let mut expected = solved.clone();
    let [low, high] = expected.study.model.constraints.as_mut_slice() else {
        panic!("the study has two potentials")
    };
    let (
        AuthoredConstraintKind::ElectricalPotential { value: low, .. },
        AuthoredConstraintKind::ElectricalPotential { value: high, .. },
    ) = (&mut low.kind, &mut high.kind)
    else {
        panic!("the study has two potentials")
    };
    std::mem::swap(low, high);
    let materials = expected
        .materials
        .iter()
        .map(|entry| (entry.reference.clone(), entry.material.clone()))
        .collect::<BTreeMap<_, _>>();
    expected.authored_study_digest =
        runmat_analysis_fea::study::structural_study_source_digest(&expected.study, &materials)
            .unwrap();

    let ProgramExecutionResponse::ExternalizedSuccess {
        outputs,
        result_objects,
    } = response
    else {
        panic!("the run returned no objects")
    };
    let [ValuePayload::Object(root)] = outputs.as_slice() else {
        panic!("the run returned no root")
    };
    // The digest is text of a fixed length, so the publication stays well formed.
    let publication = objects.0[&root.logical_digest].clone();
    let [was, claimed] = [solved, &expected].map(|study| study.authored_study_digest.to_string());
    let position = publication
        .windows(was.len())
        .position(|bytes| bytes == was.as_bytes())
        .unwrap();
    let mut bytes = publication;
    bytes[position..position + was.len()].copy_from_slice(claimed.as_bytes());
    let object = LogicalObject::new(
        ObjectNamespace::ResultValue,
        "analysis/family-study-publications",
        root.media_type.clone(),
        bytes,
    )
    .unwrap();
    let claimed_root = expected
        .artifact_access
        .reference(
            &object,
            ValueRefKind::ResultObject,
            root.value_schema.clone(),
        )
        .unwrap();
    let mut objects = objects.0.as_ref().clone();
    objects.insert(claimed_root.logical_digest, object.bytes);
    let response = ProgramExecutionResponse::ExternalizedSuccess {
        outputs: vec![ValuePayload::Object(Box::new(claimed_root.clone()))],
        result_objects: result_objects
            .iter()
            .filter(|object| object.logical_digest != root.logical_digest)
            .cloned()
            .chain([claimed_root])
            .collect(),
    };
    let error = import_family_study_result(
        DownloadedObjects(Arc::new(objects)),
        response,
        &expected,
        ObjectInventoryLimits::default(),
    )
    .expect_err("the sender accepted the result of another study")
    .to_string();
    assert!(
        error.contains("differs from the independently compiled source contract"),
        "{error}"
    );
    println!("the result of another study is refused: {error}");
}

/// Every task of an ordinary study plans the standing hour, which limits nothing. The time the
/// person chose for the cluster still ends the run.
async fn cluster_time_ends_the_run(
    study_root: &runmat_execution_runner_native::PreparedStructuralStudyRoot,
    authority: &str,
    bundle: Vec<u8>,
    cpu_millicores: u32,
    nodes: u32,
) {
    let allocation = AllocationResources {
        cpu_millicores: cpu_millicores.into(),
        memory_bytes: 4 << 30,
        scratch_bytes: 4 << 30,
        accelerators: Vec::new(),
        maximum_wall_millis: 50,
    };
    let started = Instant::now();
    let outcome = loopback_cluster(
        nodes,
        authority,
        bundle,
        cpu_millicores,
        allocation.memory_bytes,
        |pool| {
            let allocation = &allocation;
            async move {
                for object in study_root.transport_objects().unwrap() {
                    pool.register_execution_object(object.reference, object.bytes)
                        .unwrap();
                }
                execute_study_root_on_pool(pool, study_root.request(), "family-study", allocation)
                    .await
            }
        },
    )
    .await;
    let elapsed = started.elapsed();
    println!("cluster time of 50 ms: {outcome:?} after {elapsed:?}");
    let text = match outcome {
        Err(error) => error.to_string(),
        Ok(RemoteStudyRootOutcome::Failed(message)) => message,
        Ok(outcome) => panic!("the run outlived its cluster time: {outcome:?}"),
    };
    assert!(
        text.contains("the run reached the end of its cluster time"),
        "{text}"
    );
}

#[derive(Clone)]
struct DownloadedObjects(Arc<std::collections::BTreeMap<runmat_execution::Digest, Vec<u8>>>);

impl CacheImport for DownloadedObjects {
    fn read_verified(&self, digest: runmat_execution::Digest) -> ArtifactResult<Option<Vec<u8>>> {
        Ok(self.0.get(&digest).cloned())
    }

    fn read_verified_bounded(
        &self,
        digest: runmat_execution::Digest,
        maximum_bytes: u64,
    ) -> ArtifactResult<Option<Vec<u8>>> {
        match self.0.get(&digest) {
            Some(bytes) if bytes.len() as u64 > maximum_bytes => Err(
                runmat_execution_artifact::ArtifactError::Limit("object exceeds read limit".into()),
            ),
            other => Ok(other.cloned()),
        }
    }
}

/// One line for each kind of object, the largest object first.
fn print_object_sizes<'a>(objects: impl Iterator<Item = &'a runmat_execution::value::ValueRef>) {
    let mut seen = BTreeSet::new();
    let mut kinds = BTreeMap::<&str, (u64, u64, u64)>::new();
    for object in objects.filter(|object| seen.insert(object.logical_digest)) {
        let (largest, count, total) = kinds.entry(&object.media_type).or_default();
        *largest = (*largest).max(object.encoded_length);
        *count += 1;
        *total += object.encoded_length;
    }
    let mut kinds = kinds.into_iter().collect::<Vec<_>>();
    kinds.sort_by_key(|(_, sizes)| std::cmp::Reverse(*sizes));
    for (kind, (largest, count, total)) in kinds {
        println!("object kind {kind}: largest {largest}, count {count}, total {total}");
    }
}
