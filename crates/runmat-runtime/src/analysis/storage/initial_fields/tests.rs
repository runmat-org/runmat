use super::*;
use crate::analysis::{analysis_run_linear_static_with_options, tests, AnalysisRunOptions};
use crate::operations::OperationContext;
use runmat_analysis_core::{FieldLocation, ObservationQuantity, ObservationValueShape};
use runmat_analysis_fea::{
    execution::{
        FieldRecoveryPlan, FieldRecoveryRequest, FieldRecoverySource, FieldTopologyIdentity,
        SequenceIdentity, SolverResultIdentity, StepIdentity,
    },
    results::field::{
        RecoveredFieldDefinition, RecoveredFieldEntityCounts, RecoveredFieldEntityDomain,
        RecoveredFieldNumericRepresentation, RecoveredFieldSample, RecoveredFieldSupport,
    },
    ComputeBackend,
};

const LIMIT: u64 = 128 * 1024 * 1024;
mod process;

fn source() -> (AnalysisRunResult, RecoveredFieldArtifact) {
    let mut run = analysis_run_linear_static_with_options(
        &tests::sample_model(),
        ComputeBackend::Cpu,
        AnalysisRunOptions::default(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    run.run_id = "original_field_source".into();
    let field = run
        .run
        .field(runmat_analysis_fea::FEA_FIELD_STRUCTURAL_DISPLACEMENT)
        .unwrap()
        .clone();
    let topology = Digest::sha256(b"original-field-storage-fixture-topology");
    let step = StepIdentity::new(
        SequenceIdentity::new(Digest::sha256(b"source-sequence")).unwrap(),
        Digest::sha256(b"source-step"),
    )
    .unwrap();
    let result = SolverResultIdentity::from_step_result(
        step,
        Digest::sha256(serde_json::to_vec(&run).unwrap()),
    )
    .unwrap();
    let source = FieldRecoverySource::SolverResult(result);
    let request = FieldRecoveryRequest::new(
        step,
        source,
        FieldTopologyIdentity::Structural {
            topology:
                runmat_analysis_fea::constraints::CanonicalStructuralTopologyIdentity::Explicit {
                    structural_topology_digest: topology,
                },
        },
        FieldRecoveryPlan::default(),
    )
    .unwrap();
    let definition = RecoveredFieldDefinition::new(
        &field.field_id,
        ObservationQuantity::Displacement,
        FieldLocation::Node,
        RecoveredFieldEntityDomain::Nodes,
        ObservationValueShape::Vector3,
        RecoveredFieldNumericRepresentation::Real,
    )
    .unwrap();
    let counts = RecoveredFieldEntityCounts {
        nodes: field.shape[0],
        beam_elements: 1,
        volume_elements: 0,
        volume_integration_points: 0,
        oriented_edges: 0,
        oriented_faces: 0,
        shell_elements: 0,
        connectors: 0,
        constraint_groups: 0,
    };
    let artifact = RecoveredFieldArtifact::new(
        request.identity(),
        source,
        topology,
        counts,
        vec![RecoveredField::new(definition, RecoveredFieldSample::Final, field).unwrap()],
    )
    .unwrap();
    (run, artifact)
}

fn prepare(
    run: &AnalysisRunResult,
    catalog: &RecoveredFieldArtifactManifest,
) -> PreparedAnalysisPublication {
    let definition = Digest::sha256(b"original-field-publication");
    let builder = AnalysisPublicationBuilder::new(definition, LIMIT).unwrap();
    builder.stage_run(run).unwrap();
    builder.stage_original_fields(&run.run_id, catalog).unwrap();
    assert!(builder.stage_original_fields(&run.run_id, catalog).is_err());
    builder
        .finish(serde_json::json!({"study_definition_digest": definition,
        "public_run": {"steps": [{"run_id": run.run_id}]}}))
        .unwrap()
}

#[test]
fn original_selected_field_survives_closed_publication_and_cold_bounded_read() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let (run, artifact) = source();
    let catalog = artifact.manifest().unwrap();
    let rebuilt = RecoveredFieldArtifactManifest::from_entries(
        catalog.recovery_request,
        catalog.source,
        catalog.topology_digest,
        catalog.entity_counts,
        catalog.fields.clone(),
    )
    .unwrap();
    assert_eq!(rebuilt, catalog);
    let field_id = artifact.fields()[0].definition().field_id();
    let root = std::env::temp_dir().join(format!(
        "runmat-original-field-{}",
        Utc::now().timestamp_nanos_opt().unwrap()
    ));
    let disk = FilesystemAnalysisArtifactStore::new(root.clone());
    let memory = InMemoryAnalysisArtifactStore::new();
    for store in [&memory as &dyn AnalysisArtifactStore, &disk] {
        assert!(store
            .export_initial_field(&run.run_id, field_id, LIMIT)
            .unwrap()
            .is_none());
        store.commit_publication(prepare(&run, &catalog)).unwrap();
        let binding = store
            .export_initial_field(&run.run_id, field_id, LIMIT)
            .unwrap()
            .unwrap();
        assert_eq!(
            binding.reference().content_digest,
            artifact.identity().digest().to_string()
        );
        assert_eq!(binding.artifact(), &artifact);
        assert!(store
            .export_initial_field(&run.run_id, field_id, 1)
            .is_err());
        assert!(store
            .export_initial_field(&run.run_id, "missing", LIMIT)
            .unwrap()
            .is_none());
        assert_eq!(
            store.initial_field_ids(&run.run_id, LIMIT).unwrap(),
            Some(vec![field_id.to_owned()])
        );
        assert_eq!(store.initial_field_ids("no_such_run", LIMIT).unwrap(), None);
        assert_eq!(
            store.newest_startable_runs(5, LIMIT).unwrap(),
            StartableRuns {
                run_ids: vec![run.run_id.clone()],
                saved: 1
            }
        );
    }
    let cold = FilesystemAnalysisArtifactStore::new(root.clone());
    assert_eq!(
        cold.export_initial_field(&run.run_id, field_id, LIMIT)
            .unwrap()
            .unwrap()
            .artifact(),
        &artifact
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn altered_original_values_cannot_attach_a_valid_but_foreign_catalog() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let (mut run, artifact) = source();
    let id = artifact.fields()[0].definition().field_id();
    let original = run.run.field(id).unwrap();
    let altered = AnalysisField::host_f64(
        id,
        original.layout.clone(),
        original.shape.clone(),
        vec![123.0; original.shape.iter().product()],
    );
    *run.run
        .fields
        .iter_mut()
        .find(|field| field.field_id == id)
        .unwrap() = altered;
    let builder =
        AnalysisPublicationBuilder::new(Digest::sha256(b"rejected-field"), LIMIT).unwrap();
    builder.stage_run(&run).unwrap();
    assert!(builder
        .stage_original_fields(&run.run_id, &artifact.manifest().unwrap())
        .is_err());
    // Failed attachment leaves the staged record publishable without a source claim.
    let publication = builder
        .finish(serde_json::json!({
            "study_definition_digest": Digest::sha256(b"rejected-field"),
            "public_run": {"steps": [{"run_id": run.run_id}]}
        }))
        .unwrap();
    let store = InMemoryAnalysisArtifactStore::new();
    store.commit_publication(publication).unwrap();
    assert!(store
        .export_initial_field(&run.run_id, id, LIMIT)
        .unwrap()
        .is_none());
}

#[test]
fn selected_read_ignores_unrelated_chunks_and_rejects_selected_corruption() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let (run, artifact) = source();
    let field_id = artifact.fields()[0].definition().field_id();
    let prepared = preparation::prepare_run_artifact(&run, Utc::now().to_rfc3339()).unwrap();
    let selected = prepared
        .persisted
        .fields
        .iter()
        .find(|field| field.field_id == field_id)
        .unwrap();
    let mut required = HashSet::new();
    field_reader::read_field_payload(selected, &mut |digest| {
        required.insert(digest);
        Ok(prepared.chunks.get(&digest).cloned())
    })
    .unwrap();
    let root = std::env::temp_dir().join(format!(
        "runmat-selected-source-{}",
        Utc::now().timestamp_nanos_opt().unwrap()
    ));
    let disk = FilesystemAnalysisArtifactStore::new(root.clone());
    disk.commit_publication(prepare(&run, &artifact.manifest().unwrap()))
        .unwrap();
    let mut removed = 0;
    for digest in prepared
        .chunks
        .keys()
        .filter(|digest| !required.contains(digest))
    {
        std::fs::remove_file(disk.object_path(*digest)).unwrap();
        removed += 1;
    }
    assert!(
        removed > 0,
        "fixture must contain unrelated original fields"
    );
    let cold = FilesystemAnalysisArtifactStore::new(root.clone());
    assert_eq!(
        cold.export_initial_field(&run.run_id, field_id, LIMIT)
            .unwrap()
            .unwrap()
            .artifact(),
        &artifact
    );
    assert!(cold.load_run(&run.run_id).is_err());
    let digest = *required.iter().next().unwrap();
    std::fs::write(disk.object_path(digest), b"corrupt original values").unwrap();
    assert!(cold
        .export_initial_field(&run.run_id, field_id, LIMIT)
        .is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn authored_selection_resolves_once_and_rejects_reference_substitution() {
    use runmat_analysis_core::{
        CoordinateFrame, Displacement, InitialCondition, InitialConditionTarget,
        InitialConditionValue, InitialValue, ProcedureStep,
    };
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let (run, artifact) = source();
    let store = Arc::new(InMemoryAnalysisArtifactStore::new());
    store
        .commit_publication(prepare(&run, &artifact.manifest().unwrap()))
        .unwrap();
    let binding = store
        .export_initial_field(&run.run_id, artifact.fields()[0].field_id.as_str(), LIMIT)
        .unwrap()
        .unwrap();
    set_artifact_store_for_tests(store);
    let step = ProcedureStep::structural_transient("consume");
    let mut model = tests::sample_model();
    let condition = InitialCondition::Displacement(InitialConditionValue::<Displacement> {
        initial_condition_id: "original-displacement".into(),
        target: InitialConditionTarget::WholeModel,
        frame: CoordinateFrame::Global,
        value: InitialValue::FieldArtifact(binding.reference().clone()),
        applies_before_step_id: "consume".into(),
    });
    model.initial_conditions = vec![condition.clone(), condition];
    assert_eq!(
        resolve_initial_fields(&model, &step, LIMIT).unwrap(),
        vec![binding]
    );
    let InitialCondition::Displacement(condition) = &mut model.initial_conditions[0] else {
        unreachable!()
    };
    let InitialValue::FieldArtifact(reference) = &mut condition.value else {
        unreachable!()
    };
    // A missing field or run is named, with what to write instead.
    let mut absent = reference.clone();
    absent.field_id = "displacement".into();
    let error = resolve_initial_field_references([&absent].into_iter(), LIMIT)
        .unwrap_err()
        .to_string();
    let expected = format!(
        "Run `{}` has no saved field `displacement`. Fields that can start a study: `{}`.",
        run.run_id, reference.field_id
    );
    assert!(error.contains(&expected), "{error}");
    absent.artifact_id = "no_such_run".into();
    let error = resolve_initial_field_references([&absent].into_iter(), LIMIT)
        .unwrap_err()
        .to_string();
    let expected = format!(
        "There is no saved run `no_such_run` in this project. Its saved runs: `{}`.",
        run.run_id
    );
    assert!(error.contains(&expected), "{error}");

    // Either wrong checksum stops the start, and the message gives both right ones.
    let right = reference.clone();
    let wrong = Digest::sha256(b"substituted-field").to_string();
    for (content, topology) in [
        (&wrong, &right.topology_digest),
        (&right.content_digest, &wrong),
    ] {
        let mut selected = right.clone();
        selected.content_digest = content.clone();
        selected.topology_digest = topology.clone();
        let error = resolve_initial_field_references([&selected].into_iter(), LIMIT)
            .unwrap_err()
            .to_string();
        let expected = format!(
            "The saved field `{}` of run `{}` doesn't match the checksums in the study. The right ones are: content_digest = \"{}\", topology_digest = \"{}\". If this is the result you want to start from, copy them into `field_artifact`.",
            right.field_id, run.run_id, right.content_digest, right.topology_digest
        );
        assert!(error.contains(&expected), "{error}");
    }
    reference.content_digest = wrong;
    assert!(resolve_initial_fields(&model, &step, LIMIT).is_err());
    reset_artifact_store_for_tests();
}

#[test]
fn a_long_history_is_named_by_its_first_and_last_sample() {
    let reference = runmat_analysis_core::InitialFieldArtifactRef {
        artifact_id: "heated".into(),
        content_digest: String::new(),
        topology_digest: String::new(),
        field_id: "temperature".into(),
    };
    let history = (0..12).map(|n| format!("thermal.temperature.{n}"));
    let fields = history.chain(["structural.displacement".to_owned()]);
    assert_eq!(
        resolution::missing_field(&reference, fields.collect()),
        "Run `heated` has no saved field `temperature`. Fields that can start a study: `thermal.temperature.0` to `thermal.temperature.11` (12 saved samples), `structural.displacement`."
    );
    assert_eq!(
        resolution::missing_field(&reference, Vec::new()),
        "Run `heated` has no saved field `temperature`. None of its fields can start a study."
    );
}

#[test]
fn a_missing_run_is_told_apart_from_a_project_without_runs() {
    let saved = |run_ids: &[&str], saved| {
        let run_ids = run_ids.iter().map(|id| id.to_string()).collect();
        resolution::missing_run("absent", Some(StartableRuns { run_ids, saved }))
    };
    assert_eq!(
        saved(&["later", "earlier"], 3),
        "There is no saved run `absent` in this project. Its saved runs: `later`, `earlier`."
    );
    assert_eq!(
        saved(&[], 1),
        "There is no saved run `absent` in this project. None of its saved runs has a field that can start a study."
    );
    assert_eq!(
        saved(&[], 0),
        "This project has no saved runs yet. Run a study first."
    );
    let empty = InMemoryAnalysisArtifactStore::new();
    assert_eq!(
        empty.newest_startable_runs(5).unwrap(),
        StartableRuns::default()
    );
}

#[test]
fn the_five_newest_runs_are_listed_newest_first() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let (run, artifact) = source();
    let catalog = artifact.manifest().unwrap();
    let mut newest = catalog::StartableRunsBuilder::new(5);
    for hour in [3, 0, 6, 1, 5, 2, 4] {
        let created = format!("2020-01-01T0{hour}:00:00Z");
        let prepared = preparation::prepare_run_artifact(&run, created).unwrap();
        let mut record = prepared.persisted;
        record.metadata.run_id = format!("run_{hour}");
        // A run without saved start fields is counted and not listed.
        record.original_fields = (hour != 5).then(|| catalog.clone());
        newest
            .add(&PersistedAnalysisArtifact::Standard(Box::new(record)))
            .unwrap();
    }
    assert_eq!(
        newest.finish(),
        StartableRuns {
            run_ids: ["run_6", "run_4", "run_3", "run_2", "run_1"]
                .map(String::from)
                .to_vec(),
            saved: 7
        }
    );
}

/// A run with a saved temperature on both sides of a joint, in the catalog order given.
fn joint_source(second_first: bool) -> (AnalysisRunResult, RecoveredFieldArtifact) {
    let (mut run, displacement) = source();
    let nodes = displacement.entity_counts.nodes;
    let entity = runmat_meshing_core::fixtures::fixture_entity;
    let body = entity(
        runmat_meshing_core::PersistentEntityKind::Region,
        "second_body",
    );
    let joint = entity(runmat_meshing_core::PersistentEntityKind::Face, "joint");
    let side = RecoveredFieldSupport::interface_side(vec![body], vec![joint]).unwrap();
    let mut fields = [
        (
            "thermal.temperature.0",
            RecoveredFieldSupport::Complete,
            400.0,
        ),
        ("thermal.interface_second_side_temperature.0", side, 320.0),
    ]
    .map(|(id, support, kelvin)| {
        let definition = RecoveredFieldDefinition::new(
            id,
            ObservationQuantity::Temperature,
            FieldLocation::Node,
            RecoveredFieldEntityDomain::Nodes,
            ObservationValueShape::Scalar,
            RecoveredFieldNumericRepresentation::Real,
        )
        .unwrap()
        .with_support(support)
        .unwrap();
        let values = (0..nodes).map(|node| kelvin + node as f64).collect();
        let layout = definition.layout();
        let storage = AnalysisField::host_f64(id, layout, vec![nodes], values);
        RecoveredField::new(definition, RecoveredFieldSample::Final, storage).unwrap()
    })
    .to_vec();
    if second_first {
        fields.reverse();
    }
    run.run_id = format!("joint_source_{second_first}");
    run.run.fields = fields.iter().map(|field| field.storage().clone()).collect();
    let artifact = RecoveredFieldArtifact::new(
        displacement.recovery_request,
        displacement.source,
        displacement.topology_digest,
        displacement.entity_counts,
        fields,
    )
    .unwrap();
    (run, artifact)
}

#[test]
fn a_saved_temperature_brings_the_second_side_of_its_joint() {
    let _guard = tests::analysis_test_guard();
    reset_artifact_store_for_tests();
    let root = std::env::temp_dir().join(format!(
        "runmat-joint-field-{}",
        Utc::now().timestamp_nanos_opt().unwrap()
    ));
    let disk = FilesystemAnalysisArtifactStore::new(root.clone());
    let memory = InMemoryAnalysisArtifactStore::new();
    for store in [&memory as &dyn AnalysisArtifactStore, &disk] {
        for second_first in [false, true] {
            let (run, artifact) = joint_source(second_first);
            store
                .commit_publication(prepare(&run, &artifact.manifest().unwrap()))
                .unwrap();
            let binding = store
                .export_initial_field(&run.run_id, "thermal.temperature.0", LIMIT)
                .unwrap()
                .unwrap();
            let of = |id: &str| {
                let field = artifact
                    .fields()
                    .iter()
                    .find(|field| field.definition().field_id() == id)
                    .unwrap();
                RecoveredFieldArtifact::new(
                    artifact.recovery_request,
                    artifact.source,
                    artifact.topology_digest,
                    artifact.entity_counts,
                    vec![field.clone()],
                )
                .unwrap()
            };
            let first = of("thermal.temperature.0");
            // The checksum a study names stays the one of the field it names.
            assert_eq!(
                binding.reference().content_digest,
                first.identity().digest().to_string()
            );
            let expected = InitialFieldBinding::new(binding.reference().clone(), first)
                .unwrap()
                .with_second_side(of("thermal.interface_second_side_temperature.0"))
                .unwrap();
            assert_eq!(binding, expected);
            assert_eq!(
                store.initial_field_ids(&run.run_id, LIMIT).unwrap(),
                Some(vec!["thermal.temperature.0".to_owned()])
            );
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}
