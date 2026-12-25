//! Actual solved U/V through portable source closure. CAD consumer physics is separate.
use super::*;
use runmat_analysis_core::{
    AnalysisField, AuthoredInitialCondition, AuthoredInitialConditionKind,
    AuthoredInitialConditionTarget, CoordinateFrame, FieldLocation, InitialFieldArtifactRef,
    InitialValue, ObservationQuantity, ObservationValueShape,
};
use runmat_analysis_fea::execution::{
    FieldRecoveryPlan, FieldRecoveryRequest, FieldRecoverySource, FieldTopologyIdentity,
    InitialFieldBinding, SequenceIdentity, SolverResultIdentity, StepIdentity,
};
use runmat_analysis_fea::results::field::{
    RecoveredField, RecoveredFieldArtifact, RecoveredFieldDefinition, RecoveredFieldEntityCounts,
    RecoveredFieldEntityDomain, RecoveredFieldNumericRepresentation, RecoveredFieldSample,
    RecoveredFieldSupport,
};
use runmat_meshing_core::PersistentEntityKind;

pub(crate) fn verify_original_field_transport(fields: &[InitialFieldBinding]) {
    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("main.fea");
    std::fs::write(&path, SOURCE).unwrap();
    std::fs::write(temporary.path().join("materials.module"), MATERIALS).unwrap();
    let checked =
        runmat_runtime::analysis::check_fea_path_in_root(temporary.path(), &path).unwrap();
    let resolved = checked.resolve_study("main.fea", "static").unwrap();
    let mut study = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    study.sequence = runmat_analysis_core::AnalysisSequence::from_steps(
        "original-source-consumer",
        vec![runmat_analysis_core::ProcedureStep::structural_transient(
            "consume",
        )],
    );
    study.model.initial_conditions = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let kind = match field.artifact().fields()[0].definition().quantity() {
                ObservationQuantity::Displacement => AuthoredInitialConditionKind::Displacement(
                    InitialValue::FieldArtifact(field.reference().clone()),
                ),
                ObservationQuantity::Velocity => AuthoredInitialConditionKind::Velocity(
                    InitialValue::FieldArtifact(field.reference().clone()),
                ),
                _ => panic!("original U/V fixture"),
            };
            AuthoredInitialCondition {
                initial_condition_id: format!("original-{index}"),
                target: AuthoredInitialConditionTarget::WholeModel,
                frame: CoordinateFrame::Global,
                kind,
            }
        })
        .collect();
    let access = ArtifactAccess {
        authorization_scope: "portable-original-fields".into(),
        encryption_context: Digest::sha256("portable-original-fields-key"),
    };
    let source = PreparedGeometrySource::constructed();
    let geometry_request = prepare_geometry_materialization_request(
        resolved.geometry,
        study.geometry.bindings.clone(),
        &source,
        contract_geometry_provider_profile(),
        GeometryMaterializationPreparation::default(),
    )
    .unwrap();
    let geometry = prepare_geometry_materialization_program(
        geometry_request.clone(),
        revision(),
        &access,
        &source.roots,
    )
    .unwrap();
    let geometry_meshing =
        crate::prepare_geometry_meshing_root(crate::GeometryMeshingRootPreparation {
            program_revision: revision(),
            artifact_access: access.clone(),
            geometry,
            geometry_source_objects: source.objects,
            meshing_request: crate::resolve_native_meshing_request(
                &geometry_request.import_options,
                resolved.mesh.settings,
            )
            .unwrap(),
            preferred_edges_per_partition: 8,
            preferred_faces_per_partition: 8,
        })
        .unwrap();
    let preparation = |initial_fields| StructuralStudyRootPreparation {
        program_revision: revision(),
        artifact_access: access.clone(),
        authored_study_digest: runmat_analysis_fea::study::structural_study_source_digest(
            &study,
            &resolved.material_catalog,
        )
        .unwrap(),
        frozen_project_digest: None,
        study: study.clone(),
        materials: resolved.material_catalog.clone(),
        planning: crate::StudyRootPlanning::Structural(StructuralStudyPlanningPolicy {
            backend: runmat_analysis_fea::ComputeBackend::Cpu,
            numerics: StructuralNumericalPlanningPolicy::production(),
        }),
        local_execution: runmat_analysis_fea::planning::resource::LocalExecutionPlan::serial(),
        memory_per_worker_bytes: None,
        accelerator_admission: Default::default(),
        analysis_accelerator_requests: Vec::new(),
        input_materializations: Vec::new(),
        initial_fields,
        geometry_meshing: geometry_meshing.clone(),
    };
    assert!(prepare_structural_study_root(preparation(Vec::new())).is_err());
    let prepared = prepare_structural_study_root(preparation(fields.to_vec())).unwrap();
    let mut store =
        crate::FilesystemObjectStore::open(temporary.path().join("transport"), 64 << 20).unwrap();
    prepared.write_to(&mut store).unwrap();
    let decoded = decode_structural_study_root(prepared.request(), &store).unwrap();
    assert_eq!(decoded.initial_fields, fields);
    assert_eq!(prepared.result_expectation().initial_fields, fields);
    assert_eq!(
        prepared.transport_objects().unwrap().len(),
        prepared.objects().len()
    );
    let mut missing_expectation = prepared.result_expectation();
    missing_expectation.initial_fields.clear();
    assert!(missing_expectation.validate().is_err());

    let source_inputs = super::super::initial_fields::prepare(&study, fields, &access).unwrap();
    let mut understated = source_inputs.inputs.clone();
    understated[0]
        .resources
        .decoded_resident_bytes_admission_budget
        .0 -= 1;
    assert!(super::super::initial_fields::decode(
        &study,
        &understated,
        &source_inputs.arguments,
        &access,
        &store
    )
    .is_err());
    let mut missing_argument = source_inputs.arguments.clone();
    missing_argument.pop();
    assert!(super::super::initial_fields::decode(
        &study,
        &source_inputs.inputs,
        &missing_argument,
        &access,
        &store
    )
    .is_err());
    let mut duplicate = source_inputs.arguments.clone();
    duplicate.push(duplicate[0].clone());
    assert!(super::super::initial_fields::decode(
        &study,
        &source_inputs.inputs,
        &duplicate,
        &access,
        &store
    )
    .is_err());

    let rebound = prepared
        .rebind_artifact_access(ArtifactAccess {
            authorization_scope: "rebound-original-fields".into(),
            encryption_context: Digest::sha256("rebound-original-fields-key"),
        })
        .unwrap();
    rebound.write_to(&mut store).unwrap();
    assert_eq!(
        decode_structural_study_root(rebound.request(), &store)
            .unwrap()
            .initial_fields,
        fields
    );
    let mut capped = study;
    capped.sequence.steps[0]
        .accuracy
        .resources
        .maximum_resident_bytes = Some(1);
    assert!(super::super::initial_fields::prepare(&capped, fields, &access).is_err());
}

/// One nodal temperature of a run with a joint, as its own artifact.
fn saved_side(id: &str, support: RecoveredFieldSupport, kelvin: f64) -> RecoveredFieldArtifact {
    let nodes = 6;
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
    let storage = AnalysisField::host_f64(id, definition.layout(), vec![nodes], values);
    let step = StepIdentity::new(
        SequenceIdentity::new(Digest::sha256("joint-run")).unwrap(),
        Digest::sha256("heat"),
    )
    .unwrap();
    let source = FieldRecoverySource::SolverResult(
        SolverResultIdentity::from_step_result(step, Digest::sha256("result")).unwrap(),
    );
    let mesh = Digest::sha256("mesh");
    let request = FieldRecoveryRequest::new(
        step,
        source,
        FieldTopologyIdentity::VolumeMesh {
            mesh_digest: runmat_meshing_core::StableDigest::from_bytes(*mesh.bytes()),
        },
        FieldRecoveryPlan::default(),
    )
    .unwrap();
    RecoveredFieldArtifact::new(
        request.identity(),
        source,
        mesh,
        RecoveredFieldEntityCounts {
            nodes,
            volume_elements: 1,
            oriented_faces: 0,
            volume_integration_points: 0,
            oriented_edges: 0,
            beam_elements: 0,
            shell_elements: 0,
            connectors: 0,
            constraint_groups: 0,
        },
        vec![RecoveredField::new(definition, RecoveredFieldSample::Final, storage).unwrap()],
    )
    .unwrap()
}

#[test]
fn a_saved_temperature_reaches_the_worker_with_the_second_side_of_its_joint() {
    let first = saved_side(
        "thermal.temperature.0",
        RecoveredFieldSupport::Complete,
        400.0,
    );
    let entity = runmat_meshing_core::fixtures::fixture_entity;
    let second = saved_side(
        "thermal.interface_second_side_temperature.0",
        RecoveredFieldSupport::interface_side(
            vec![entity(PersistentEntityKind::Region, "second_body")],
            vec![entity(PersistentEntityKind::Face, "joint")],
        )
        .unwrap(),
        320.0,
    );
    let reference = InitialFieldArtifactRef {
        artifact_id: "joint-run".into(),
        content_digest: first.identity().digest().to_string(),
        topology_digest: first.topology_digest.to_string(),
        field_id: "thermal.temperature.0".into(),
    };
    let one_side = InitialFieldBinding::new(reference.clone(), first).unwrap();
    let both_sides = one_side.clone().with_second_side(second).unwrap();

    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("main.fea");
    std::fs::write(&path, SOURCE).unwrap();
    std::fs::write(temporary.path().join("materials.module"), MATERIALS).unwrap();
    let checked =
        runmat_runtime::analysis::check_fea_path_in_root(temporary.path(), &path).unwrap();
    let resolved = checked.resolve_study("main.fea", "static").unwrap();
    let mut study = resolved
        .study
        .realize_with_models(&resolved.models, &resolved.geometry, &[])
        .unwrap();
    study.model.initial_conditions = vec![AuthoredInitialCondition {
        initial_condition_id: "saved".into(),
        target: AuthoredInitialConditionTarget::WholeModel,
        frame: CoordinateFrame::Global,
        kind: AuthoredInitialConditionKind::Temperature(InitialValue::FieldArtifact(reference)),
    }];
    let access = ArtifactAccess {
        authorization_scope: "saved-joint".into(),
        encryption_context: Digest::sha256("saved-joint-key"),
    };
    let mut store =
        crate::FilesystemObjectStore::open(temporary.path().join("transport"), 64 << 20).unwrap();
    for (binding, sides) in [(one_side, 1), (both_sides, 2)] {
        let fields = std::slice::from_ref(&binding);
        let sent = super::super::initial_fields::prepare(&study, fields, &access).unwrap();
        for object in &sent.objects {
            store.write_verified(object).unwrap();
        }
        let received = super::super::initial_fields::decode(
            &study,
            &sent.inputs,
            &sent.arguments,
            &access,
            &store,
        )
        .unwrap();
        assert_eq!(received, fields);

        // A field without a second side is described with the same members as before.
        let described = serde_json::to_value(&sent.inputs).unwrap();
        assert_eq!(
            described[0].get("second_side").is_some(),
            sides == 2,
            "{described:#}"
        );
        assert_eq!(described[0].as_object().unwrap().len(), 3 + sides);

        let mut foreign = sent.inputs.clone();
        if let Some(side) = &mut foreign[0].second_side {
            side.content_digest = Digest::sha256("another result");
            assert!(super::super::initial_fields::decode(
                &study,
                &foreign,
                &sent.arguments,
                &access,
                &store
            )
            .is_err());
        }
    }
}
