use super::*;
fn assessment(evidence: AssessmentEvidenceRequirement) -> AuthoredAssessment {
    AuthoredAssessment {
        assessment_id: "displacement_limit".into(),
        output_id: "peak".into(),
        rule: AssessmentRule::Maximum {
            bound: AssessmentQuantity::try_from_descriptor(
                (PhysicalDimension::LENGTH).into(),
                0.001,
            )
            .expect("checked finite assessment quantity"),
        },
        evidence,
    }
}
fn measure(value_si: f64) -> AssessmentMeasurement {
    AssessmentMeasurement {
        value: value_si,
        dimension: Some(PhysicalDimension::LENGTH.into()),
        complete: true,
        numerically_acceptable: true,
        absolute_error_bound: None,
    }
}
#[test]
fn sampled_comparison_distinguishes_pass_fail_and_missing() {
    let definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    assert_eq!(
        evaluate_assessment(&definition, Some(measure(0.001))).status,
        AssessmentStatus::Passed
    );
    assert_eq!(
        evaluate_assessment(&definition, Some(measure(0.002))).status,
        AssessmentStatus::Failed
    );
    assert_eq!(
        evaluate_assessment(&definition, None).issue,
        Some(AssessmentIssue::MissingOutput)
    );
    let mut incomplete = measure(0.0005);
    incomplete.complete = false;
    assert_eq!(
        evaluate_assessment(&definition, Some(incomplete)).status,
        AssessmentStatus::Indeterminate
    );
}
#[test]
fn unconverged_numerical_evidence_is_indeterminate_whatever_its_value() {
    let definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    // A value inside and a value outside the criterion: neither may pass or fail when the
    // solve that produced it did not meet its numerical acceptance gates.
    for value in [0.0005, 0.002] {
        let mut unconverged = measure(value);
        unconverged.numerically_acceptable = false;
        let result = evaluate_assessment(&definition, Some(unconverged));
        assert_eq!(result.status, AssessmentStatus::Indeterminate);
        assert_eq!(
            result.issue,
            Some(AssessmentIssue::NumericalEvidenceUnavailable)
        );
    }
}
#[test]
fn function_result_requires_admitted_measurement_and_evaluated_evidence() {
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    definition.rule = AssessmentRule::Function {
        function: AssessmentFunctionReference {
            module_path: "checks.m".into(),
            symbol: "checks".into(),
            source_digest: [1; 32],
        },
        parameters: Vec::new(),
    };
    for accepted in [false, true] {
        let result = evaluate_function_assessment(
            &definition,
            Some(measure(0.001)),
            AssessmentFunctionEvaluation::Completed(AssessmentFunctionOutcome {
                evaluated: true,
                accepted,
            }),
        );
        assert_eq!(
            result.status,
            if accepted {
                AssessmentStatus::Passed
            } else {
                AssessmentStatus::Failed
            }
        );
        assert_eq!(result.issue, None);
    }
    assert_eq!(
        evaluate_function_assessment(
            &definition,
            Some(measure(0.001)),
            AssessmentFunctionEvaluation::Completed(AssessmentFunctionOutcome {
                evaluated: false,
                accepted: true
            })
        )
        .issue,
        Some(AssessmentIssue::FunctionEvidenceUnavailable)
    );
    assert_eq!(
        evaluate_function_assessment(
            &definition,
            None,
            AssessmentFunctionEvaluation::Completed(AssessmentFunctionOutcome {
                evaluated: true,
                accepted: true
            })
        )
        .issue,
        Some(AssessmentIssue::MissingOutput)
    );
    assert_eq!(
        evaluate_assessment(&definition, Some(measure(0.001))).issue,
        Some(AssessmentIssue::FunctionExecutionUnavailable)
    );
    definition.evidence = AssessmentEvidenceRequirement::CertifiedBound;
    assert_eq!(
        evaluate_function_assessment(
            &definition,
            Some(measure(0.001)),
            AssessmentFunctionEvaluation::Completed(AssessmentFunctionOutcome {
                evaluated: true,
                accepted: true
            })
        )
        .issue,
        Some(AssessmentIssue::CertifiedBoundUnavailable)
    );
}
#[test]
fn certified_bounds_never_treat_absent_or_crossing_error_as_zero() {
    let definition = assessment(AssessmentEvidenceRequirement::CertifiedBound);
    assert_eq!(
        evaluate_assessment(&definition, Some(measure(0.0009))).issue,
        Some(AssessmentIssue::CertifiedBoundUnavailable)
    );
    let mut uncertain = measure(0.0009);
    uncertain.absolute_error_bound = Some(0.0002);
    assert_eq!(
        evaluate_assessment(&definition, Some(uncertain)).issue,
        Some(AssessmentIssue::ComparisonUncertain)
    );
    uncertain.absolute_error_bound = Some(0.00005);
    assert_eq!(
        evaluate_assessment(&definition, Some(uncertain)).status,
        AssessmentStatus::Passed
    );
}
#[test]
fn incompatible_threshold_is_rejected() {
    let outputs = BTreeMap::from([(
        "peak".into(),
        AuthoredOutputType::SpatialExtremum {
            value: AuthoredOutputValue::Physical(crate::ObservationQuantity::Displacement),
        },
    )]);
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    validate_assessments(&[definition.clone()], &outputs).unwrap();
    definition.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(
            (PhysicalDimension::DIMENSIONLESS).into(),
            1.0,
        )
        .expect("checked finite assessment quantity"),
    };
    assert_eq!(
        validate_assessments(&[definition], &outputs).unwrap_err(),
        "assessment `displacement_limit`: output `peak` is in m, so it can't be compared with a \
         limit without a unit"
    );
}

/// The square root of an integral over a volume has half a power of a length. No limit fits it,
/// and a comparison that is made all the same gives no verdict.
#[test]
fn a_norm_over_a_volume_is_compared_with_no_limit() {
    let displacement = crate::ObservationQuantity::Displacement
        .quantity_descriptor()
        .unwrap();
    let norm = |measure| {
        BTreeMap::from([(
            "peak".to_string(),
            AuthoredOutputType::Reduced {
                value: AuthoredOutputValue::RegionNorm {
                    source: displacement,
                    measure,
                },
                shape: crate::ObservationValueShape::Scalar,
            },
        )])
    };
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    let volume = norm(PhysicalDimension::VOLUME);
    assert_eq!(
        validate_assessments(&[definition.clone()], &volume).unwrap_err(),
        "assessment `displacement_limit`: output `peak` is in m^2.5, so it can't be compared with \
         a limit in m (length). `norm` adds up over the region, so its value grows with the \
         region's size. Use `rms` for a typical value, or `max` for the largest. If an earlier \
         version reported passed or failed for this limit, that verdict doesn't mean anything"
    );
    // A study saved with such a limit is still read.
    validate_assessment_form(&[definition.clone()], &volume).unwrap();
    let mut measurement = measure(0.0005);
    measurement.dimension = assessment_output_descriptor(volume.get("peak"));
    assert_eq!(measurement.dimension, None);
    let result = evaluate_assessment(&definition, Some(measurement));
    assert_eq!(result.status, AssessmentStatus::Indeterminate);
    assert_eq!(result.issue, Some(AssessmentIssue::DimensionMismatch));
    assert_eq!(result.measured, None);

    let face = norm(PhysicalDimension::AREA);
    assert!(validate_assessments(&[definition.clone()], &face).is_err());
    definition.rule = AssessmentRule::Maximum {
        bound: AssessmentQuantity::try_from_descriptor(PhysicalDimension::AREA.into(), 1.0)
            .unwrap(),
    };
    validate_assessments(&[definition.clone()], &face).unwrap();
    assert!(validate_assessments(&[definition], &volume).is_err());
}

/// One value sampled at a point is assessed like a peak; a path, a vector or a complex sample is
/// not one real number, and the refusal says which form is.
#[test]
fn a_value_sampled_at_one_point_is_assessed() {
    use crate::{AuthoredFieldDomain as Domain, ObservationValueShape as Shape};
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    definition.output_id = "peak".into();
    let check = |shape: Shape, domain: Domain, points: usize| {
        let output = AuthoredOutputType::Probe {
            value: AuthoredOutputValue::Physical(crate::ObservationQuantity::Displacement),
            shape,
            domain,
            points,
        };
        validate_assessments(
            &[definition.clone()],
            &BTreeMap::from([("peak".into(), output)]),
        )
    };
    check(Shape::Scalar, Domain::Real, 1).unwrap();
    for (shape, domain, points, reason) in [
        (Shape::Scalar, Domain::Real, 3, "samples 3 points"),
        (Shape::Vector3, Domain::Real, 1, "several components"),
        (Shape::Scalar, Domain::Complex, 1, "is complex"),
    ] {
        let message = check(shape, domain, points).unwrap_err();
        assert!(message.contains(reason), "{message}");
    }
}

/// Samples over any series are refused with the reduction over that series.
#[test]
fn samples_name_their_series_and_the_reduction_over_it() {
    use crate::AuthoredSeriesDomain as Series;
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    definition.output_id = "tip".into();
    for (domain, one, over) in [
        (Series::Time, "time", "time"),
        (Series::Frequency, "frequency", "frequency"),
        (Series::Mode, "mode", "mode"),
        (Series::LoadFactor, "load factor", "load_factor"),
        (
            Series::StudyParameter {
                input_id: "gap".into(),
            },
            "gap",
            "input.gap",
        ),
    ] {
        let output = AuthoredOutputType::History {
            sample: Box::new(AuthoredOutputType::SpatialExtremum {
                value: AuthoredOutputValue::Physical(crate::ObservationQuantity::Displacement),
            }),
            domain,
        };
        let message = validate_assessments(
            &[definition.clone()],
            &BTreeMap::from([("tip".into(), output)]),
        )
        .unwrap_err();
        let reason = format!(
            "`tip` has one value per {one}, so put the limit on the largest sample, `output \
             largest = max(output.tip, over = {over})`"
        );
        assert!(message.ends_with(&reason), "{message}");
    }
}

#[test]
fn a_per_mode_output_holds_every_mode_to_the_bounds() {
    let frequency = |hz: f64| AssessmentMeasurement {
        value: hz,
        dimension: crate::ObservationQuantity::ModalFrequency.quantity_descriptor(),
        complete: true,
        numerically_acceptable: true,
        absolute_error_bound: None,
    };
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    definition.output_id = "frequencies".into();
    definition.rule = AssessmentRule::Minimum {
        bound: frequency(442.0).quantity().expect("finite frequency"),
    };
    let outputs = BTreeMap::from([(
        "frequencies".into(),
        AuthoredOutputType::Field {
            value: AuthoredOutputValue::Physical(crate::ObservationQuantity::ModalFrequency),
            shape: crate::ObservationValueShape::Scalar,
            domain: crate::AuthoredFieldDomain::Real,
            location: crate::FieldLocation::Mode,
        },
    )]);
    validate_assessments(&[definition.clone()], &outputs).unwrap();
    // Every mode clears the bound: the lowest mode governs.
    let modes = [frequency(533.0), frequency(612.0), frequency(1850.0)];
    let (result, governing) = evaluate_per_mode_assessment(&definition, &modes);
    assert_eq!(
        (result.status, governing),
        (AssessmentStatus::Passed, Some(0))
    );
    assert_eq!(result.measured, modes[0].quantity());
    assert!(result.measured.is_some());
    // One mode below the bound fails the assessment and governs.
    let modes = [frequency(433.0), frequency(612.0)];
    let (result, governing) = evaluate_per_mode_assessment(&definition, &modes);
    assert_eq!(
        (result.status, governing),
        (AssessmentStatus::Failed, Some(0))
    );
    // No modes: the output is missing.
    let (result, governing) = evaluate_per_mode_assessment(&definition, &[]);
    assert_eq!(
        (result.issue, governing),
        (Some(AssessmentIssue::MissingOutput), None)
    );
    // A function rule needs a scalar output.
    definition.rule = AssessmentRule::Function {
        function: AssessmentFunctionReference {
            module_path: "./limit.m".into(),
            symbol: "limit".into(),
            source_digest: [1; 32],
        },
        parameters: Vec::new(),
    };
    assert!(validate_assessments(&[definition], &outputs).is_err());
}

#[test]
fn invalid_values_and_overflow_remain_serializable_indeterminate_results() {
    assert!(
        AssessmentQuantity::try_from_dimension(PhysicalDimension::LENGTH, None, f64::NAN).is_err()
    );
    assert!(
        AssessmentQuantity::try_from_dimension(PhysicalDimension::LENGTH, None, f64::INFINITY)
            .is_err()
    );
    let mut overflow = measure(f64::MAX);
    overflow.absolute_error_bound = Some(f64::MAX);
    assert_eq!(
        evaluate_assessment(
            &assessment(AssessmentEvidenceRequirement::CertifiedBound),
            Some(overflow)
        )
        .issue,
        Some(AssessmentIssue::ComparisonUncertain)
    );
}

/// A strip 0.2 m wide and 10 mm thick that carries 20 kN along its length is at
/// 20 kN / (0.2 m * 10 mm) = 10 MPa.
#[test]
fn a_shell_von_mises_stress_is_compared_with_a_limit_in_pascals() {
    let stress = 20.0e3 / (0.2 * 0.01);
    let quantity = |dimension, value| {
        AssessmentQuantity::try_from_descriptor(dimension, value)
            .expect("checked finite assessment quantity")
    };
    let measured = AssessmentMeasurement {
        dimension: crate::ObservationQuantity::ShellVonMises.quantity_descriptor(),
        ..measure(stress)
    };
    let mut definition = assessment(AssessmentEvidenceRequirement::AuthoredSamples);
    let mut evaluate = |dimension: PhysicalDimension, bound| {
        definition.rule = AssessmentRule::Maximum {
            bound: quantity(dimension.into(), bound),
        };
        evaluate_assessment(&definition, Some(measured))
    };
    let pressure = PhysicalDimension::PRESSURE;
    assert_eq!(evaluate(pressure, 10.1e6).status, AssessmentStatus::Passed);
    assert_eq!(evaluate(pressure, 9.9e6).status, AssessmentStatus::Failed);
    let force_per_length = PhysicalDimension::FORCE
        .divide(PhysicalDimension::LENGTH)
        .unwrap();
    assert_eq!(
        evaluate(force_per_length, 10.1e6).issue,
        Some(AssessmentIssue::DimensionMismatch)
    );
}
