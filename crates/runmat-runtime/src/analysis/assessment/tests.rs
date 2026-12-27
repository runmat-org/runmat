use super::*;
use runmat_analysis_core::*;
use runmat_geometry_core::{GeometryRegionRef, GeometryRegionRole};

pub(in crate::analysis) fn fixture() -> (
    CompiledAnalysisStudy,
    AnalysisStudyRunData,
    AuthoredAssessment,
) {
    let model = crate::analysis::tests::sample_solid_model();
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    let definition = AuthoredAssessment {
        assessment_id: "deflection".into(),
        output_id: "peak".into(),
        rule: AssessmentRule::Maximum {
            bound: AssessmentQuantity::try_from_descriptor(
                (runmat_types::PhysicalDimension::LENGTH).into(),
                0.001,
            )
            .expect("checked finite assessment quantity"),
        },
        evidence: AssessmentEvidenceRequirement::AuthoredSamples,
    };
    let output = AuthoredOutput {
        output_id: "peak".into(),
        policy: AuthoredOutputPolicy::default(),
        expression: AuthoredOutputExpression::SpatialReduction {
            reduction: AuthoredSpatialReduction::Maximum,
            source: Box::new(AuthoredOutputExpression::Projection {
                projection: AuthoredFieldProjection::Magnitude,
                source: Box::new(AuthoredOutputExpression::AnalysisField {
                    step_id: model.sequence.steps[0].step_id.0.clone(),
                    quantity: ObservationQuantity::Displacement,
                    location: FieldLocation::Node,
                }),
            }),
            target: AuthoredRegionSource::Geometry(GeometryRegionRef {
                module_path: "study.fea".into(),
                geometry_id: model.geometry_id.clone(),
                region_id: "region".into(),
                role: GeometryRegionRole::Solid,
            }),
            ties: AuthoredExtremaTiePolicy::FirstCanonical,
        },
    };
    let compiled = CompiledAnalysisStudy {
        displays: Vec::new(),
        module_path: "study.fea".into(),
        study_id: "study".into(),
        study_inputs: Vec::new(),
        outputs: vec![output],
        assessments: vec![definition.clone()],
        properties: runmat_analysis_fea::properties::compile_property_map(&model, Some(&mesh))
            .unwrap(),
        solver_mesh_digest: mesh.canonical_digest,
        model,
    };
    let published = AnalysisStudyRunData {
        assessments: Vec::new(),
        study_id: compiled.study_id.clone(),
        model_id: compiled.model.model_id.0.clone(),
        sequence_identity: runmat_analysis_fea::execution::SequenceIdentity::from_solver_contract(
            &compiled.model.sequence,
        )
        .unwrap(),
        steps: Vec::new(),
        states: Vec::new(),
        solver_mesh_artifact_path: None,
        meshing_evidence_artifact_path: None,
        regions: Vec::new(),
        study_fingerprint: compiled.definition_digest().unwrap().to_string(),
        operation_sequence: Vec::new(),
        run_status: crate::analysis::RunStatus::Completed,
        numerically_acceptable: true,
        solver_convergence: crate::analysis::QualityGate::Pass,
        result_quality: crate::analysis::QualityGate::Pass,
        evidence_artifact_path: String::new(),
        result_manifest_artifact_path: None,
        diagnostics: Vec::new(),
    };
    (compiled, published, definition)
}

#[test]
fn checked_reassessment_rejects_changed_output_meaning_under_the_same_name() {
    let (compiled, _, mut criterion) = fixture();
    criterion.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (runmat_types::PhysicalDimension::LENGTH).into(),
            0.002,
        )
        .expect("checked finite assessment quantity"),
    };
    let validate = |outputs: &[AuthoredOutput], id: &str| {
        validate_reassessment_outputs(
            &compiled,
            id,
            outputs,
            &compiled.model.sequence.steps,
            &[criterion.clone()],
        )
    };
    validate(&compiled.outputs, &compiled.study_id).unwrap();
    assert!(validate(&compiled.outputs, "different_study").is_err());
    let mut changed = compiled.outputs.clone();
    let AuthoredOutputExpression::SpatialReduction { target, .. } = &mut changed[0].expression
    else {
        unreachable!()
    };
    let AuthoredRegionSource::Geometry(region) = target else {
        unreachable!()
    };
    region.region_id = "different_region".into();
    assert!(validate(&changed, &compiled.study_id).is_err());
    let mut changed = compiled.outputs.clone();
    let AuthoredOutputExpression::SpatialReduction { reduction, .. } = &mut changed[0].expression
    else {
        unreachable!()
    };
    *reduction = AuthoredSpatialReduction::Minimum;
    assert!(validate(&changed, &compiled.study_id).is_err());
}

/// Earlier versions accepted a limit on `norm` in the unit of its field. A study saved with one
/// keeps its identity, so its result opens, but the limit is refused in a solve and an assessment.
#[test]
fn a_saved_study_with_a_limit_on_a_norm_is_read_but_not_assessed() {
    let (mut compiled, mut published, criterion) = fixture();
    let AuthoredOutputExpression::SpatialReduction { reduction, .. } =
        &mut compiled.outputs[0].expression
    else {
        unreachable!()
    };
    *reduction = AuthoredSpatialReduction::EuclideanNorm;
    published.study_fingerprint = compiled.definition_digest().unwrap().to_string();
    let refusal = "output `peak` is in m^2.5, so it can't be compared with a limit in m (length)";
    let refused = reassess_study_results(&compiled, &published, &[criterion]).unwrap_err();
    assert!(refused.contains(refusal), "{refused}");
    let mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    let solve = compiled.validate_against(&mesh).unwrap_err().to_string();
    assert!(solve.contains(refusal), "{solve}");
}

#[test]
fn reassessment_retains_new_criteria_and_original_identity_without_inventing_evidence() {
    let (compiled, published, mut criterion) = fixture();
    criterion.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (runmat_types::PhysicalDimension::LENGTH).into(),
            0.002,
        )
        .expect("checked finite assessment quantity"),
    };
    let reports = reassess_study_results(&compiled, &published, &[criterion.clone()]).unwrap();
    assert_eq!(reports[0].definition, criterion);
    assert_eq!(
        reports[0].study_definition,
        compiled.definition_digest().unwrap()
    );
    assert_eq!(
        reports[0].result.issue,
        Some(AssessmentIssue::MissingOutput)
    );
    assert_eq!(reports[0].result.status, AssessmentStatus::Indeterminate);
    assert!(reports[0].evidence.is_none());
    assert!(reports[0].run_id.is_none());
    let mut replaced = compiled.clone();
    replaced.assessments = vec![criterion];
    assert!(reassess_study_results(&replaced, &published, &replaced.assessments).is_err());
}

/// The assessment line is presentation: the study's display sets its unit, and neither the
/// study identity nor the evidence identity a receipt is checked against reads it.
#[test]
fn the_assessment_line_reads_the_display_and_enters_no_identity() {
    let (mut compiled, published, criterion) = fixture();
    let plain =
        reassess_study_results(&compiled, &published, std::slice::from_ref(&criterion)).unwrap();
    assert_eq!(plain[0].summary_line.as_deref(), Some("Limit 0.001 m"));
    let digest = compiled.definition_digest().unwrap();
    compiled.displays = vec![AuthoredOutputDisplay {
        unit: Some("mm".into()),
        ..AuthoredOutputDisplay::unit_only("displacement", DisplayUnitSource::Study)
    }];
    assert_eq!(compiled.definition_digest().unwrap(), digest);
    let shown = reassess_study_results(&compiled, &published, &[criterion]).unwrap();
    assert_eq!(shown[0].summary_line.as_deref(), Some("Limit 1 mm"));
    let mut report = shown[0].clone();
    report.run_id = Some("immutable-run".into());
    report.evidence = Some(
        runmat_analysis_fea::results::assessment::ScalarObservationEvidence {
            observation_id: ObservationId("peak".into()),
            value: 0.0004,
            source_identity: Digest::sha256("peak"),
            sample: None,
            entity: None,
            source_field_id: None,
            recovery_difference: None,
            joint_point: None,
        },
    );
    let identity =
        crate::analysis::prepared_study_publication::assessment_evidence_identity(&report).unwrap();
    report.summary_line = Some("Peak 0.4 mm · limit 1 mm · factor 2.50".into());
    assert_eq!(
        crate::analysis::prepared_study_publication::assessment_evidence_identity(&report).unwrap(),
        identity
    );
}

#[test]
fn reassessment_publication_is_immutable_and_content_addressed() {
    let _guard = crate::analysis::tests::analysis_test_guard();
    let root = tempfile::tempdir().unwrap();
    let _config = crate::analysis::tests::scoped_study_artifact_root(root.path());
    let (compiled, published, mut criterion) = fixture();
    let first = publish_study_reassessment(
        &compiled,
        &published,
        &[criterion.clone()],
        AssessmentEvaluationLimits::default(),
        || false,
    )
    .unwrap();
    let repeated = publish_study_reassessment(
        &compiled,
        &published,
        &[criterion.clone()],
        AssessmentEvaluationLimits::default(),
        || false,
    )
    .unwrap();
    let original_bytes = std::fs::read(&first.evidence_artifact_path).unwrap();
    criterion.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (runmat_types::PhysicalDimension::LENGTH).into(),
            0.002,
        )
        .expect("checked finite assessment quantity"),
    };
    let revised = publish_study_reassessment(
        &compiled,
        &published,
        &[criterion],
        AssessmentEvaluationLimits::default(),
        || false,
    )
    .unwrap();
    assert_eq!(first, repeated);
    assert_ne!(first.evidence_artifact_path, revised.evidence_artifact_path);
    assert_eq!(
        original_bytes,
        std::fs::read(&first.evidence_artifact_path).unwrap()
    );
    assert_eq!(first.study_definition, revised.study_definition);
    assert_ne!(
        first.assessments[0].definition,
        revised.assessments[0].definition
    );
}

/// The reassessment repeats the saved warnings on where an output was read; the record it saves
/// does not hold them. Movement warnings are in the assessments and are not repeated.
#[test]
fn a_reassessment_repeats_where_an_output_was_read_and_saves_the_same_record() {
    use runmat_analysis_fea::diagnostics::FeaDiagnosticSeverity::{Info, Warning};
    let _guard = crate::analysis::tests::analysis_test_guard();
    let root = tempfile::tempdir().unwrap();
    let _config = crate::analysis::tests::scoped_study_artifact_root(root.path());
    let (compiled, published, criterion) = fixture();
    let reassess = |published: &AnalysisStudyRunData| {
        publish_study_reassessment(
            &compiled,
            published,
            std::slice::from_ref(&criterion),
            AssessmentEvaluationLimits::default(),
            || false,
        )
        .unwrap()
    };
    let plain = reassess(&published);
    let plain_bytes = std::fs::read(&plain.evidence_artifact_path).unwrap();
    let plain_json = serde_json::to_value(&plain).unwrap();
    assert!(plain_json.get("diagnostics").is_none());

    let mut stated = published.clone();
    for (code, severity, message) in [
        (
            runmat_analysis_fea::LARGE_MOVEMENT_CODE,
            Warning,
            "The part moves.",
        ),
        ("FEA_POINT_ON_PART_BORDER", Warning, "Read from `steel`."),
        ("FEA_THERMAL_JOINT_SIDE", Warning, "Gives `copper`."),
        ("FEA_THERMAL_JOINT_SIDE", Info, "Mean of `copper`."),
        ("FEA_BEAM_STRESS_UNDETERMINED", Warning, "Output `s`: no."),
    ] {
        stated
            .diagnostics
            .push(runmat_analysis_fea::diagnostics::FeaDiagnostic {
                code: code.into(),
                severity,
                message: message.into(),
            });
    }
    let repeated = reassess(&stated);
    assert_eq!(
        repeated.diagnostics,
        [
            ("FEA_POINT_ON_PART_BORDER", "Read from `steel`."),
            ("FEA_THERMAL_JOINT_SIDE", "Gives `copper`."),
            ("FEA_BEAM_STRESS_UNDETERMINED", "Output `s`: no."),
        ]
        .map(|(code, message)| ReassessmentDiagnostic {
            code: code.into(),
            message: message.into(),
        })
    );
    assert_eq!(
        repeated.evidence_artifact_path,
        plain.evidence_artifact_path
    );
    assert_eq!(
        std::fs::read(&repeated.evidence_artifact_path).unwrap(),
        plain_bytes
    );
    let mut without = serde_json::to_value(&repeated).unwrap();
    without.as_object_mut().unwrap().remove("diagnostics");
    assert_eq!(without, plain_json);
}

#[test]
fn reassessment_rejects_wrong_dimensions_and_honors_limits_and_cancellation() {
    let (compiled, published, mut criterion) = fixture();
    assert!(matches!(
        reassess_study_results_with_limits(
            &compiled,
            &published,
            &[criterion.clone()],
            AssessmentEvaluationLimits {
                maximum_assessments: 0,
                maximum_runs: 1,
            },
            || false
        ),
        Err(AssessmentEvaluationError::TooManyAssessments {
            count: 1,
            maximum: 0
        })
    ));
    assert!(matches!(
        reassess_study_results_with_limits(
            &compiled,
            &published,
            &[criterion.clone()],
            AssessmentEvaluationLimits::default(),
            || true
        ),
        Err(AssessmentEvaluationError::Cancelled)
    ));
    criterion.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (runmat_types::PhysicalDimension::MASS).into(),
            1.0,
        )
        .expect("checked finite assessment quantity"),
    };
    assert!(matches!(
        reassess_study_results_with_limits(
            &compiled,
            &published,
            &[criterion],
            AssessmentEvaluationLimits::default(),
            || false
        ),
        Err(AssessmentEvaluationError::InvalidCriteria(_))
    ));
}

#[test]
fn only_a_maximum_above_the_threshold_is_reported_as_not_settled() {
    let (compiled, _, definition) = fixture();
    let producer = |reduction: AuthoredSpatialReduction| {
        let mut outputs = compiled.outputs.clone();
        let AuthoredOutputExpression::SpatialReduction {
            reduction: authored,
            ..
        } = &mut outputs[0].expression
        else {
            unreachable!()
        };
        *authored = reduction;
        lower_authored_observations(&outputs, &compiled.model.sequence.steps)
            .unwrap()
            .remove(0)
    };
    let report = |recovery_difference: Option<f64>| PublishedStudyAssessment {
        definition: definition.clone(),
        result: AssessmentResult {
            assessment_id: definition.assessment_id.clone(),
            output_id: definition.output_id.clone(),
            status: AssessmentStatus::Passed,
            measured: None,
            issue: None,
        },
        study_definition: compiled.definition_digest().unwrap(),
        run_id: None,
        evidence: Some(
            runmat_analysis_fea::results::assessment::ScalarObservationEvidence {
                observation_id: runmat_analysis_core::ObservationId("peak".into()),
                value: 1.0,
                source_identity: runmat_execution::Digest::sha256("peak"),
                sample: None,
                entity: None,
                source_field_id: Some("structural.von_mises".into()),
                recovery_difference,
                joint_point: None,
            },
        ),
        function_execution_identity: None,
        function_execution_diagnostic: None,
        summary_line: None,
        unsettled_peak: None,
        last_value_only: None,
        judged_samples: None,
        movement_warnings: Vec::new(),
        verdict_withheld: None,
    };
    let above = unsettled_peak::UNSETTLED_DIFFERENCE + 0.01;
    let maximum = producer(AuthoredSpatialReduction::Maximum);
    assert_eq!(
        unsettled_peak::of(&report(Some(above)), &maximum)
            .unwrap()
            .stress_difference,
        above
    );
    let at = unsettled_peak::UNSETTLED_DIFFERENCE;
    assert_eq!(unsettled_peak::of(&report(Some(at)), &maximum), None);
    assert_eq!(unsettled_peak::of(&report(None), &maximum), None);
    let minimum = producer(AuthoredSpatialReduction::Minimum);
    assert_eq!(unsettled_peak::of(&report(Some(above)), &minimum), None);
}

/// A value on a joint cannot pass a limit for the side it does not show; a broken limit stays
/// broken, and a value read elsewhere keeps its verdict.
#[test]
fn a_limit_on_a_joint_point_gives_no_verdict_and_says_why() {
    let (compiled, _, definition) = fixture();
    let withheld = |status, issue, on_joint: bool| {
        let mut report = PublishedStudyAssessment {
            definition: definition.clone(),
            result: AssessmentResult {
                assessment_id: definition.assessment_id.clone(),
                output_id: definition.output_id.clone(),
                status,
                measured: None,
                issue,
            },
            study_definition: compiled.definition_digest().unwrap(),
            run_id: None,
            evidence: Some(ScalarObservationEvidence {
                observation_id: runmat_analysis_core::ObservationId("wall".into()),
                value: 393.0,
                source_identity: Digest::sha256("wall"),
                sample: None,
                entity: None,
                source_field_id: Some("cht.temperature".into()),
                recovery_difference: None,
                joint_point: on_joint.then(|| {
                    runmat_analysis_fea::results::assessment::JointPoint {
                        shown: vec!["plate".into()],
                        other: vec!["coolant".into()],
                    }
                }),
            }),
            function_execution_identity: None,
            function_execution_diagnostic: None,
            summary_line: None,
            unsettled_peak: None,
            last_value_only: None,
            judged_samples: None,
            movement_warnings: Vec::new(),
            verdict_withheld: None,
        };
        joint_point::withhold(&mut report);
        (
            report.result.status,
            report.result.issue,
            report.verdict_withheld,
        )
    };
    let uncertain = Some(AssessmentIssue::ComparisonUncertain);
    let function = Some(AssessmentIssue::FunctionExecutionUnavailable);
    for (status, issue) in [
        (AssessmentStatus::Passed, None),
        (AssessmentStatus::Indeterminate, function),
    ] {
        let (status, issue, reason) = withheld(status, issue, true);
        assert_eq!(
            (status, issue),
            (AssessmentStatus::Indeterminate, uncertain)
        );
        let reason = reason.unwrap();
        assert!(reason.contains("`plate`") && reason.contains("`coolant`"));
    }
    let unavailable = Some(AssessmentIssue::NumericalEvidenceUnavailable);
    for (status, issue, on_joint) in [
        (AssessmentStatus::Failed, None, true),
        (AssessmentStatus::Indeterminate, unavailable, true),
        (AssessmentStatus::Passed, None, false),
    ] {
        assert_eq!(withheld(status, issue, on_joint), (status, issue, None));
    }
}
