//! A static study's assessment names the run field it reads, and the result view lists that
//! field first.
use super::*;
use runmat_analysis_core::*;

pub(super) fn element_peak(step_id: &str, geometry_id: &str, output_id: &str) -> AuthoredOutput {
    AuthoredOutput {
        output_id: output_id.into(),
        expression: AuthoredOutputExpression::SpatialReduction {
            reduction: AuthoredSpatialReduction::Maximum,
            source: Box::new(AuthoredOutputExpression::AnalysisField {
                step_id: step_id.into(),
                quantity: ObservationQuantity::VonMisesStress,
                location: FieldLocation::Element,
            }),
            target: region_target(geometry_id),
            ties: AuthoredExtremaTiePolicy::FirstCanonical,
        },
        policy: Default::default(),
    }
}

pub(super) fn displacement_peak(step_id: &str, geometry_id: &str) -> AuthoredOutput {
    AuthoredOutput {
        output_id: "peak_displacement".into(),
        expression: AuthoredOutputExpression::SpatialReduction {
            reduction: AuthoredSpatialReduction::Maximum,
            source: Box::new(AuthoredOutputExpression::Projection {
                projection: AuthoredFieldProjection::Magnitude,
                source: Box::new(AuthoredOutputExpression::AnalysisField {
                    step_id: step_id.into(),
                    quantity: ObservationQuantity::Displacement,
                    location: FieldLocation::Node,
                }),
            }),
            target: region_target(geometry_id),
            ties: AuthoredExtremaTiePolicy::FirstCanonical,
        },
        policy: Default::default(),
    }
}

/// A solved static study with one displacement limit: the study, its limit and its run.
pub(in crate::analysis) fn solved_displacement_limit() -> (
    runmat_analysis_fea::study::CompiledAnalysisStudy,
    AuthoredAssessment,
    AnalysisRunResult,
) {
    let (_mesh_root, mesh_path) =
        write_ready_minimal_analysis_mesh_artifact("static-displacement-limit");
    let mesh = SolverMeshArtifact::canonical_decode(&fs::read(&mesh_path).unwrap()).unwrap();
    let (mut compiled, _, mut limit) = assessment::tests::fixture();
    let mut model = sample_solid_model();
    let step_id = model.sequence.steps[0].step_id.0.clone();
    compiled.outputs = vec![displacement_peak(&step_id, &model.geometry_id)];
    limit.output_id = "peak_displacement".into();
    compiled.assessments = vec![limit.clone()];
    attach_authored_outputs(&compiled.outputs, &mut model.sequence).unwrap();
    compiled.solver_mesh_digest = mesh.canonical_digest;
    compiled.properties =
        runmat_analysis_fea::properties::compile_property_map(&model, Some(&mesh)).unwrap();
    compiled.model = model;
    let run = analysis_run_linear_static_with_options(
        &compiled.model,
        ComputeBackend::Cpu,
        AnalysisRunOptions {
            deterministic_mode: true,
            precision_mode: PrecisionMode::Fp64,
            preconditioner_mode: PreconditionerMode::Auto,
            quality_policy: QualityPolicy::Balanced,
            solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
        },
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    (compiled, limit, run)
}

fn region_target(geometry_id: &str) -> AuthoredRegionSource {
    AuthoredRegionSource::Geometry(runmat_geometry_core::GeometryRegionRef {
        module_path: "study.fea".into(),
        geometry_id: geometry_id.into(),
        region_id: runmat_meshing_core::fixtures::fixture_region("region"),
        role: runmat_geometry_core::GeometryRegionRole::Solid,
    })
}

#[test]
fn static_peak_stress_evidence_names_the_element_von_mises_field_and_leads_the_field_list() {
    let _guard = analysis_test_guard();
    let (_mesh_root, mesh_path) =
        write_ready_minimal_analysis_mesh_artifact("static-assessment-source-field");
    let mesh = SolverMeshArtifact::canonical_decode(&fs::read(&mesh_path).unwrap()).unwrap();
    let (mut compiled, mut publication, _) = assessment::tests::fixture();
    let mut model = sample_solid_model();
    let step_id = model.sequence.steps[0].step_id.0.clone();
    // The displacement output is declared first, so only the assessment can move von Mises
    // ahead of it.
    compiled.outputs = vec![
        displacement_peak(&step_id, &model.geometry_id),
        element_peak(&step_id, &model.geometry_id, "peak_stress"),
    ];
    compiled.assessments = vec![AuthoredAssessment {
        assessment_id: "stress".into(),
        output_id: "peak_stress".into(),
        rule: AssessmentRule::Maximum {
            bound: AssessmentQuantity::try_from_descriptor(
                (runmat_types::PhysicalDimension::PRESSURE).into(),
                1.0e12,
            )
            .expect("checked finite assessment quantity"),
        },
        evidence: AssessmentEvidenceRequirement::AuthoredSamples,
    }];
    attach_authored_outputs(&compiled.outputs, &mut model.sequence).unwrap();
    compiled.model = model.clone();
    compiled.solver_mesh_digest = mesh.canonical_digest;
    compiled.properties =
        runmat_analysis_fea::properties::compile_property_map(&model, Some(&mesh)).unwrap();
    publication.model_id = model.model_id.0.clone();
    publication.sequence_identity =
        runmat_analysis_fea::execution::SequenceIdentity::from_solver_contract(&model.sequence)
            .unwrap();
    publication.study_fingerprint = compiled.definition_digest().unwrap().to_string();
    let options = AnalysisRunOptions {
        deterministic_mode: true,
        precision_mode: PrecisionMode::Fp64,
        preconditioner_mode: PreconditionerMode::Auto,
        quality_policy: QualityPolicy::Balanced,
        solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
    };
    let completed = analysis_run_linear_static_with_options(
        &model,
        ComputeBackend::Cpu,
        options.clone(),
        OperationContext::new(None, None),
    )
    .unwrap();
    let run = completed.data;
    assert!(run.numerically_acceptable);
    // A solid tet model has no rotational DOFs: no rotation or moment field, and no field
    // without entries.
    assert!(run.run.field(FEA_FIELD_STRUCTURAL_ROTATION).is_none());
    assert!(run
        .run
        .field(FEA_FIELD_STRUCTURAL_REACTION_MOMENT)
        .is_none());
    assert!(run.run.fields.iter().all(|field| !field.is_empty()));
    publication.steps = vec![AnalysisStudyStepRunData {
        ordinal: 0,
        procedure_step: model.sequence.steps[0].clone(),
        execution: AnalysisExecutionStep {
            step_id: model.sequence.steps[0].step_id.clone(),
            backend: ComputeBackend::Cpu,
            accelerator_admission: Default::default(),
            solver_options: AnalysisSolverOptions::StructuralLinear(options),
        },
        identity: run.run.identity.clone(),
        run_operation: completed.operation,
        run_op_version: completed.op_version,
        run_id: run.run_id.clone(),
        run_status: run.run_status,
        numerically_acceptable: run.numerically_acceptable,
        solver_convergence: run.solver_convergence,
        result_quality: run.result_quality,
        quality_reasons: run.quality_reasons.clone(),
        provenance: run.provenance.clone(),
        numerical_result: AnalysisStudyStepNumericalResultData::Standard,
        evidence_artifact_path: String::new(),
        render_topology: None,
    }];
    let store: Arc<dyn storage::AnalysisArtifactStore> =
        Arc::new(storage::InMemoryAnalysisArtifactStore::new());
    store.persist_run(&run).unwrap();
    storage::set_artifact_store_for_tests(store);

    let assessed = assessment::assess_study_results(&compiled, &publication).unwrap();
    let evidence = assessed[0].evidence.as_ref().unwrap();
    assert_eq!(
        evidence.source_field_id.as_deref(),
        Some(FEA_FIELD_STRUCTURAL_VON_MISES)
    );
    assert!(evidence.entity.is_some());
    // Publication states the element peak against its limit; the study has no display, so the
    // line reads in Pa.
    let line = assessed[0].summary_line.as_deref().unwrap();
    assert!(
        line.starts_with("Peak ") && line.contains(" Pa (element) · limit 1e12 Pa · factor "),
        "{line}"
    );

    // One element agrees with its own recovered stress: the check ran and the peak carries no
    // warning.
    assert!(evidence.recovery_difference.unwrap() < 1.0e-12);
    assert_eq!(assessed[0].unsettled_peak, None);
    assert!(!line.contains("not settled"), "{line}");

    // The same run with a peak its neighbours disagree with. The warning goes with the factor;
    // the result, the verdict and the factor stay as they were.
    let assess_with = |difference: f64| {
        let mut unsettled = run.clone();
        unsettled
            .observation_scalars
            .iter_mut()
            .find(|scalar| scalar.observation_id.0 == "peak_stress")
            .unwrap()
            .recovery_difference = Some(difference);
        let store: Arc<dyn storage::AnalysisArtifactStore> =
            Arc::new(storage::InMemoryAnalysisArtifactStore::new());
        store.persist_run(&unsettled).unwrap();
        storage::set_artifact_store_for_tests(store);
        assessment::assess_study_results(&compiled, &publication)
            .unwrap()
            .remove(0)
    };
    let unsettled = assess_with(0.71);
    assert_eq!(unsettled.result, assessed[0].result);
    assert_eq!(
        unsettled.summary_line.as_deref(),
        Some(
            line.replace(" (element) ·", " (element), not settled ·")
                .as_str()
        )
    );
    let warning = unsettled.unsettled_peak.as_ref().unwrap();
    assert_eq!(warning.stress_difference, 0.71);
    assert!(
        warning.message.starts_with("This peak isn't settled.")
            && warning.message.contains(" 71% of the peak"),
        "{}",
        warning.message
    );
    // A record without the warning, as an earlier release wrote it, still reads.
    let earlier = serde_json::to_value(&assessed[0]).unwrap();
    assert!(earlier.get("unsettled_peak").is_none());
    assert!(earlier["evidence"].get("recovery_difference").is_some());
    let mut earlier = earlier;
    earlier["evidence"]
        .as_object_mut()
        .unwrap()
        .remove("recovery_difference");
    let read: assessment::PublishedStudyAssessment = serde_json::from_value(earlier).unwrap();
    assert_eq!(read.summary_line, assessed[0].summary_line);
    assert_eq!(assess_with(0.05).unsettled_peak, None);

    // The same run with a movement warning: the assessment carries it and its line marks it
    // before the limit. The result, the verdict and the factor stay as they were.
    for (code, mark) in [
        (runmat_analysis_fea::BLOCK_MOTION_CODE, "moves as a block"),
        (runmat_analysis_fea::LARGE_MOVEMENT_CODE, "large movement"),
    ] {
        let warning = runmat_analysis_fea::diagnostics::FeaDiagnostic {
            code: code.into(),
            severity: runmat_analysis_fea::diagnostics::FeaDiagnosticSeverity::Warning,
            message: "The part moves.".into(),
        };
        let mut moving = run.clone();
        moving.run.diagnostics.push(warning);
        let store: Arc<dyn storage::AnalysisArtifactStore> =
            Arc::new(storage::InMemoryAnalysisArtifactStore::new());
        store.persist_run(&moving).unwrap();
        storage::set_artifact_store_for_tests(store);
        let marked = assessment::assess_study_results(&compiled, &publication)
            .unwrap()
            .remove(0);
        assert_eq!(
            marked.movement_warnings,
            [assessment::MovementWarning {
                code: code.into(),
                message: "The part moves.".into(),
            }]
        );
        assert_eq!(marked.result, assessed[0].result);
        assert_eq!(
            marked.summary_line,
            Some(line.replace(" (element) ·", &format!(" (element), {mark} ·")))
        );
    }
    assert_eq!(assessed[0].movement_warnings, []);
    assert!(serde_json::to_value(&assessed[0])
        .unwrap()
        .get("movement_warnings")
        .is_none());

    // The run lists declared outputs' fields first, in output order.
    let results = analysis_results_by_run_id_op(
        &run.run_id,
        AnalysisResultsQuery::metadata_only(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    let run_order = results
        .field_descriptors
        .iter()
        .map(|descriptor| descriptor.field_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        &run_order[..2],
        &[
            FEA_FIELD_STRUCTURAL_DISPLACEMENT,
            FEA_FIELD_STRUCTURAL_VON_MISES
        ]
    );

    // The study result puts the assessed field first.
    publication.assessments = assessed;
    let document =
        analysis_document_study_result("study.fea".into(), publication, Vec::new()).unwrap();
    let study_order = document
        .field_bindings
        .iter()
        .map(|binding| binding.descriptor.field_id.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        &study_order[..2],
        &[
            FEA_FIELD_STRUCTURAL_VON_MISES,
            FEA_FIELD_STRUCTURAL_DISPLACEMENT
        ]
    );
    assert_eq!(study_order.len(), run_order.len());
}

/// A field output names its source field only on its observation, which a stored run keeps
/// outside its metadata. The stored inventory carries the result order, so a metadata read and
/// a full read of the published run list the same descriptors in the same order.
#[test]
fn stored_run_lists_field_outputs_first_in_metadata_and_full_reads() {
    let _guard = analysis_test_guard();
    let (_mesh_root, mesh_path) =
        write_ready_minimal_analysis_mesh_artifact("static-field-output-order");
    let mut model = sample_solid_model();
    let step_id = model.sequence.steps[0].step_id.0.clone();
    // The field output is declared ahead of the scalar one, so only the field output's
    // observation can put von Mises first.
    let outputs = vec![
        AuthoredOutput {
            output_id: "stress".into(),
            expression: AuthoredOutputExpression::AnalysisField {
                step_id: step_id.clone(),
                quantity: ObservationQuantity::VonMisesStress,
                location: FieldLocation::Element,
            },
            policy: Default::default(),
        },
        displacement_peak(&step_id, &model.geometry_id),
    ];
    attach_authored_outputs(&outputs, &mut model.sequence).unwrap();
    let run = analysis_run_linear_static_with_options(
        &model,
        ComputeBackend::Cpu,
        AnalysisRunOptions {
            deterministic_mode: true,
            precision_mode: PrecisionMode::Fp64,
            preconditioner_mode: PreconditionerMode::Auto,
            quality_policy: QualityPolicy::Balanced,
            solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
        },
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    assert!(run.run.observations.iter().any(|observation| {
        observation.source_field_id.as_deref() == Some(FEA_FIELD_STRUCTURAL_VON_MISES)
    }));
    let live = analysis_results_op(
        &run,
        AnalysisResultsQuery::metadata_only(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data
    .field_descriptors;
    let store: Arc<dyn storage::AnalysisArtifactStore> =
        Arc::new(storage::InMemoryAnalysisArtifactStore::new());
    store.persist_run(&run).unwrap();
    storage::set_artifact_store_for_tests(store);

    let read = |query| {
        analysis_results_by_run_id_op(&run.run_id, query, OperationContext::new(None, None))
            .unwrap()
            .data
            .field_descriptors
            .into_iter()
            .map(|descriptor| descriptor.field_id)
            .collect::<Vec<_>>()
    };
    let metadata = read(AnalysisResultsQuery::metadata_only());
    let full = read(AnalysisResultsQuery::default());
    assert_eq!(
        &metadata[..2],
        &[
            FEA_FIELD_STRUCTURAL_VON_MISES,
            FEA_FIELD_STRUCTURAL_DISPLACEMENT
        ]
    );
    assert_eq!(metadata, full);
    assert_eq!(
        live.iter()
            .map(|descriptor| descriptor.field_id.as_str())
            .collect::<Vec<_>>(),
        metadata
    );
}
