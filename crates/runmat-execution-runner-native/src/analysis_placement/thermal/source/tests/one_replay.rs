//! One replay per source, and every check that stays on the bytes a publication saves.
use super::standalone_publication::standalone_preparation;
use super::*;
use runmat_analysis_core::{
    AnalysisConstraint, PrescribedValue, Temperature, ThermalConstraintKind,
};
use runmat_analysis_fea::study::{plan_thermal_study, ThermalStudyPlanningPolicy};
use runmat_runtime::analysis::{
    publish_thermal_study_result, AnalysisStudyCompletionIdentity, AnalysisThermalRunOptions,
    PrecisionMode, QualityPolicy,
};
use runmat_runtime::operations::OperationContext;
use std::sync::{Arc, Mutex};

/// A provider whose stored bytes can change after they were first read.
#[derive(Clone)]
struct ChangingObjects(Arc<Mutex<BTreeMap<Digest, Vec<u8>>>>);

impl ChangingObjects {
    /// Flips one bit in the middle of an object; a second call restores it.
    fn flip(&self, digest: Digest) {
        let mut objects = self.0.lock().unwrap();
        let bytes = objects.get_mut(&digest).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
    }
}

impl CacheImport for ChangingObjects {
    fn read_verified(&self, digest: Digest) -> ArtifactResult<Option<Vec<u8>>> {
        Ok(self.0.lock().unwrap().get(&digest).cloned())
    }
    fn read_verified_bounded(&self, digest: Digest, _: u64) -> ArtifactResult<Option<Vec<u8>>> {
        CacheImport::read_verified(self, digest)
    }
}

struct Study {
    completed: CompletedThermalStudy,
    objects: ChangingObjects,
}

impl Study {
    fn source(&self) -> RetainedThermalSource<ChangingObjects> {
        RetainedThermalSource {
            inventory_limits: self.completed.output_policy().inventory_limits(),
            catalog: prepare_thermal_study_root(&self.completed).unwrap().catalog,
            completed: retained::RetainedCompletion::new(self.completed.clone()),
            store: self.objects.clone(),
            objects: BTreeMap::new(),
        }
    }
}

fn study(identity: &str) -> Study {
    study_with(identity, 0.0)
}

/// The standalone thermal study with its prescribed temperatures raised by `warmer_k`.
fn study_with(identity: &str, warmer_k: f64) -> Study {
    let mut prepared = standalone_preparation(ElementOrder::Tet4, true, identity);
    for constraint in &mut prepared.product.compiled.model.constraints {
        let AnalysisConstraint::Thermal(constraint) = constraint else {
            continue;
        };
        let ThermalConstraintKind::Prescribed { value, .. } = &mut constraint.kind else {
            continue;
        };
        let PrescribedValue::Constant(temperature) = value else {
            panic!("the fixture prescribes constant temperatures");
        };
        *temperature = Temperature::new(temperature.canonical_value() + warmer_k);
    }
    prepared.product.workload = plan_thermal_study(
        &prepared.product.compiled,
        ThermalStudyPlanningPolicy {
            backend: runmat_analysis_fea::ComputeBackend::Cpu,
            element_heat_source: None,
        },
    )
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let mut pool = RecordingPool::new(directory.path());
    let resources = ResourceRequest {
        cpu_millicores: 1000,
        memory_bytes: 64 * 1024 * 1024,
        scratch_bytes: 0,
        max_wall_millis: 60_000,
        max_artifact_bytes: 64 * 1024 * 1024,
        max_egress_bytes: 0,
        max_relay_bytes: 0,
        accelerators: Vec::new(),
        required_capabilities: Default::default(),
    };
    let completed = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(Box::pin(crate::analysis_thermal::execute_with_pool(
            &mut pool,
            prepared,
            crate::ThermalStudyExecutionPolicy {
                publication_memory_bytes: u64::MAX,
                resources,
                retry: RetryPolicy::IdempotentInfrastructure,
                deadline_unix_millis: None,
                priority: 0,
            },
        )))
        .unwrap()
        .completed;
    let root = prepare_thermal_study_root(&completed).unwrap();
    let mut objects = root
        .objects
        .into_iter()
        .map(|object| (object.descriptor.digest, object.bytes))
        .collect::<BTreeMap<_, _>>();
    for reference in &root.catalog.objects {
        objects.entry(reference.logical_digest).or_insert_with(|| {
            CacheImport::read_verified(&pool.store, reference.logical_digest)
                .unwrap()
                .unwrap()
        });
    }
    Study {
        completed,
        objects: ChangingObjects(Arc::new(Mutex::new(objects))),
    }
}

fn replays() -> usize {
    retained::REPLAYS.with(std::cell::Cell::get)
}

#[test]
fn a_published_thermal_study_is_replayed_once() {
    let identity = format!("one-replay-{}", std::process::id());
    let study = study(&identity);
    let before = replays();
    let (completion, source) =
        thermal_study_completion_from_source(study.completed.clone(), study.objects.clone())
            .unwrap();
    let mesh = study.completed.preparation().mesh;
    publish_thermal_study_result(
        &completion,
        &source,
        &mesh,
        &runmat_meshing_core::fixtures::canonical_tetrahedron_meshing_evidence(&mesh),
        &AnalysisThermalRunOptions {
            deterministic_mode: true,
            precision_mode: PrecisionMode::Fp64,
            quality_policy: QualityPolicy::Strict,
            snapshot_count: 3,
            residual_warn_threshold: completion.workload.residual_target,
            solver_mesh_artifact_path: None,
        },
        completion.compiled.definition_digest().unwrap(),
        OperationContext::new(None, None),
        AnalysisStudyCompletionIdentity::new(&identity).unwrap(),
    )
    .unwrap();
    assert_eq!(replays() - before, 1);
    // Another source of the same study, such as saved results read back, replays for itself.
    thermal_study_completion_from_source(study.completed, study.objects).unwrap();
    assert_eq!(replays() - before, 2);
}

#[test]
fn a_changed_object_is_refused_before_and_after_the_replay() {
    let study = study("changed-objects");
    let completion = completion(&study.completed).unwrap();
    let source = study.source();
    source.authenticate_original(&completion).unwrap();
    // Every stage saves its objects through this catalog: mesh, plans, solution, observations,
    // accuracy, states, publication and the root.
    assert!(completion.catalog.objects.len() > 20);
    for reference in &completion.catalog.objects {
        let kind = &reference.value_schema;
        study.objects.flip(reference.logical_digest);
        assert!(
            source.authenticate_original(&completion).is_err(),
            "changed after the replay: {kind}"
        );
        assert!(
            PublishedObjectSource::read_verified(&source, reference).is_err(),
            "changed when it is saved: {kind}"
        );
        assert!(
            thermal_study_completion_from_source(study.completed.clone(), study.objects.clone())
                .is_err(),
            "changed before the replay: {kind}"
        );
        study.objects.flip(reference.logical_digest);
    }
    source.authenticate_original(&completion).unwrap();
}

#[test]
fn a_failed_replay_leaves_no_proof() {
    let study = study("failed-replay");
    let completion = completion(&study.completed).unwrap();
    let source = study.source();
    let changed = completion
        .catalog
        .objects
        .iter()
        .find(|reference| reference.value_schema == "runmat.analysis.output-set.v1")
        .unwrap()
        .logical_digest;
    study.objects.flip(changed);
    // The replay itself fails. The catalog also lists objects it never reads, such as the root
    // and the usage records; a change in one of those is refused after a replay that matched.
    assert!(matches!(
        source.completed.replay_once(&source),
        Err(retained::ReplayFailure::Import(_))
    ));
    assert!(!source.completed.is_replayed());
    assert!(source.authenticate_original(&completion).is_err());
    assert!(!source.completed.is_replayed());
    study.objects.flip(changed);
    source.authenticate_original(&completion).unwrap();

    // A retained completion that its own objects do not reproduce is refused.
    let mut altered = study.completed;
    altered.states.swap(0, 1);
    assert!(thermal_study_completion_from_source(altered, study.objects).is_err());
}

#[test]
fn each_study_in_a_process_is_replayed_for_itself() {
    let first = study("same-study");
    // The same study solved again with other temperatures, and an unrelated study.
    for other in [study_with("same-study", 10.0), study("other-study")] {
        let (first_result, first_source) = (completion(&first.completed).unwrap(), first.source());
        let (other_result, other_source) = (completion(&other.completed).unwrap(), other.source());
        let before = replays();
        first_source.authenticate_original(&first_result).unwrap();
        assert!(first_source.completed.is_replayed());
        assert!(!other_source.completed.is_replayed());
        other_source.authenticate_original(&other_result).unwrap();
        assert_eq!(replays() - before, 2);
        // With both proofs in place, neither accepts the other's result.
        assert!(first_source.authenticate_original(&other_result).is_err());
        assert!(other_source.authenticate_original(&first_result).is_err());
        first_source.authenticate_original(&first_result).unwrap();
        other_source.authenticate_original(&other_result).unwrap();
        assert_eq!(replays() - before, 2);
    }
}

#[test]
fn a_copy_of_a_replayed_completion_has_no_proof() {
    let study = study("copied-completion");
    let source = study.source();
    source
        .authenticate_original(&completion(&study.completed).unwrap())
        .unwrap();
    // What can be copied is the completion, and a new value around it is replayed again.
    let mut copy = source.completed.clone();
    let unchanged = retained::RetainedCompletion::new(copy.clone());
    assert!(!unchanged.is_replayed());
    assert!(unchanged.replay_once(&source).is_ok());
    copy.states.swap(0, 1);
    let changed = retained::RetainedCompletion::new(copy);
    assert!(changed.replay_once(&source).is_err());
    assert!(!changed.is_replayed());
}

/// Compiles only while the proof cannot be copied and the completion cannot change behind a
/// shared reference.
#[test]
fn the_retained_completion_is_not_clone_and_has_no_interior_mutability() {
    // Ambiguous, and so a compile error, for a type that is `Clone`.
    trait NotClone<Marker> {
        fn holds() {}
    }
    struct Copied;
    impl<T: ?Sized> NotClone<()> for T {}
    impl<T: Clone> NotClone<Copied> for T {}
    <retained::RetainedCompletion as NotClone<_>>::holds();

    // `Sync` excludes cells, and `PartialEq` excludes locks and atomics, throughout the derived
    // structure. What remains are write-once memos of digests of the data beside them.
    fn unchanging<T: PartialEq + Sync>() {}
    unchanging::<CompletedThermalStudy>();
}
