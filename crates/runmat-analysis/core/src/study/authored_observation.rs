use std::collections::BTreeMap;

use runmat_geometry_core::GeometryRegionRole;

use crate::{
    AnalysisSequence, AuthoredExtremaTiePolicy, AuthoredFieldDomain, AuthoredFieldProjection,
    AuthoredOutput, AuthoredOutputExpression, AuthoredPortReduction, AuthoredPrincipalSelection,
    AuthoredRegionSource, AuthoredSeriesReduction, AuthoredSpatialReduction,
    AuthoredVectorComponent, ComplexRepresentation, CompressionPolicy, CoordinateFrame,
    EntityDimension, ExcitationTarget, ExpectedTopology, ExtremaTiePolicy, FieldLocation,
    ObservationComponent, ObservationCostPolicy, ObservationId, ObservationPurpose,
    ObservationQuantity, ObservationRequest, ObservationSpec, ObservationStoragePolicy,
    ObservationTarget, ObservationValueShape, PartialAccessPolicy, ProcedureStep, ProcedureStepId,
    RecoveryPolicy, ReductionPolicy, RegionTarget, RetentionPolicy, SamplingPolicy,
    SeriesReduction, SignConvention, SignalPrecision, SpatialReduction, TargetCardinality,
};

use super::authored_output::field_domain;

// Serialization supports borrowed resource profiling; import remains checked lowering.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LoweredAuthoredObservation {
    pub step_id: ProcedureStepId,
    pub request: ObservationRequest,
}

impl LoweredAuthoredObservation {
    /// Whether `request` in `step_id` is this output. A realized study has bound the regions of its
    /// requests to geometry entities, which an authored output does not name.
    pub fn is_realized_as(&self, step_id: &ProcedureStepId, request: &ObservationRequest) -> bool {
        let unbind = |target: &mut RegionTarget| {
            *target = RegionTarget::new(
                target.region_id.clone(),
                target.entity_dimension,
                target.expected_topology,
                target.cardinality,
            );
        };
        let mut authored = request.clone();
        match authored.spec_mut().map(|spec| &mut spec.target) {
            Some(ObservationTarget::Spatial(ExcitationTarget::Region(target))) => unbind(target),
            Some(ObservationTarget::RegionPair { first, second }) => {
                unbind(first);
                unbind(second);
            }
            _ => {}
        }
        self.step_id == *step_id && self.request == authored
    }
}

/// Lower the checked authored output graph into the canonical executable observation contract.
///
/// This pass remains topology independent. Exact selected entities, storage sizes, transfer work,
/// and collective counts are resolved later against the admitted mesh and field catalog.
pub fn lower_authored_observations(
    outputs: &[AuthoredOutput],
    steps: &[ProcedureStep],
) -> Result<Vec<LoweredAuthoredObservation>, AuthoredObservationError> {
    let steps = steps
        .iter()
        .map(|step| (step.step_id.0.as_str(), step))
        .collect::<BTreeMap<_, _>>();
    let mut lowered = BTreeMap::<String, ObservationDraft>::new();
    let mut requests = Vec::with_capacity(outputs.len());
    for output in outputs {
        let mut draft = lower_expression(&output.expression, &steps, &lowered)?;
        draft.spec.observation_id = ObservationId(output.output_id.clone());
        draft.spec.storage = ObservationStoragePolicy {
            precision: output
                .policy
                .precision
                .unwrap_or(draft.spec.storage.precision),
            compression: output.policy.compression,
            retention: output.policy.retention.clone(),
            partial_access: output.policy.partial_access,
        };
        draft.spec.purpose = output.policy.purpose;
        let request = match draft.kind {
            ObservationKind::Field => ObservationRequest::Field(draft.spec.clone()),
            ObservationKind::Reduction => ObservationRequest::Reduction(draft.spec.clone()),
            ObservationKind::Probe => ObservationRequest::Probe(draft.spec.clone()),
            ObservationKind::History => ObservationRequest::History(draft.spec.clone()),
        };
        let step = steps
            .get(draft.step_id.as_str())
            .ok_or_else(|| AuthoredObservationError::UnknownStep(draft.step_id.clone()))?;
        crate::validate_authored_observation_request(step, &request)
            .map_err(|error| AuthoredObservationError::InvalidRequest(error.to_string()))?;
        requests.push(LoweredAuthoredObservation {
            step_id: ProcedureStepId(draft.step_id.clone()),
            request,
        });
        lowered.insert(output.output_id.clone(), draft);
    }
    Ok(requests)
}

/// Attach checked study outputs to the exact procedure steps that evaluate them.
///
/// Authored outputs remain the public declaration and identity authority. Procedure observations
/// are their executable form; keeping this bridge in analysis core prevents compilers and runtimes
/// from independently interpreting the output graph.
pub fn attach_authored_outputs(
    outputs: &[AuthoredOutput],
    sequence: &mut AnalysisSequence,
) -> Result<(), AuthoredObservationError> {
    crate::validate_authored_outputs(outputs, &sequence.steps)
        .map_err(|error| AuthoredObservationError::InvalidOutput(error.to_string()))?;
    let lowered = lower_authored_observations(outputs, &sequence.steps)?;
    let mut existing_ids = sequence
        .steps
        .iter()
        .flat_map(|step| step.observations.iter())
        .map(|request| request.observation_id().0.clone())
        .collect::<std::collections::BTreeSet<_>>();
    for output in &lowered {
        let observation_id = output.request.observation_id().0.as_str();
        if !existing_ids.insert(observation_id.to_string()) {
            return Err(AuthoredObservationError::DuplicateObservation(
                observation_id.to_string(),
            ));
        }
        let step = sequence
            .steps
            .iter_mut()
            .find(|step| step.step_id == output.step_id)
            .ok_or_else(|| AuthoredObservationError::UnknownStep(output.step_id.0.clone()))?;
        step.observations.push(output.request.clone());
    }
    crate::validate_analysis_sequence(sequence)
        .map(|_| ())
        .map_err(|error| AuthoredObservationError::InvalidRequest(error.to_string()))
}

#[derive(Clone)]
struct ObservationDraft {
    step_id: String,
    spec: ObservationSpec,
    kind: ObservationKind,
}

#[derive(Clone, Copy)]
enum ObservationKind {
    Field,
    Reduction,
    Probe,
    History,
}

/// Set a last sample just after the end of the step to the end when it is the same time in another
/// unit: `944 ms` rounds to a later time than `0.944 s`. No solver then sees a time after its end.
fn end_with_the_step(sampling: &mut SamplingPolicy, step: &ProcedureStep) {
    if let (
        crate::IndependentDomain::TimeSeconds { end, .. },
        SamplingPolicy::TimeSeconds(values),
    ) = (&step.independent_domain, sampling)
    {
        if let Some(last) = values.last_mut() {
            if *last > *end && crate::is_same_authored_time(*last, *end) {
                *last = *end;
            }
        }
    }
}

fn lower_expression(
    expression: &AuthoredOutputExpression,
    steps: &BTreeMap<&str, &ProcedureStep>,
    outputs: &BTreeMap<String, ObservationDraft>,
) -> Result<ObservationDraft, AuthoredObservationError> {
    match expression {
        AuthoredOutputExpression::AnalysisField {
            step_id,
            quantity,
            location,
        } => {
            let step = steps
                .get(step_id.as_str())
                .ok_or_else(|| AuthoredObservationError::UnknownStep(step_id.clone()))?;
            Ok(ObservationDraft {
                step_id: step_id.clone(),
                spec: base_spec(
                    *quantity,
                    *location,
                    field_domain(step.procedure, *quantity),
                ),
                kind: ObservationKind::Field,
            })
        }
        AuthoredOutputExpression::OutputReference { output_id } => outputs
            .get(output_id)
            .cloned()
            .ok_or_else(|| AuthoredObservationError::UnknownOutput(output_id.clone())),
        AuthoredOutputExpression::Projection { projection, source } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            apply_projection(&mut draft.spec, *projection)?;
            Ok(draft)
        }
        AuthoredOutputExpression::Recovery {
            source,
            output_location,
            recovery,
        } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            let projected_von_mises = draft.spec.quantity == ObservationQuantity::Stress
                && draft.spec.component == ObservationComponent::VonMises;
            let native_von_mises = draft.spec.quantity == ObservationQuantity::VonMisesStress
                && draft.spec.component == ObservationComponent::All;
            if !projected_von_mises && !native_von_mises {
                return Err(AuthoredObservationError::InvalidProjection(
                    "volume-weighted nodal recovery requires an element von_mises projection"
                        .into(),
                ));
            }
            draft.spec.quantity = ObservationQuantity::VonMisesStress;
            draft.spec.value_shape = ObservationValueShape::Scalar;
            draft.spec.component = ObservationComponent::All;
            draft.spec.output_location = *output_location;
            draft.spec.recovery = *recovery;
            Ok(draft)
        }
        AuthoredOutputExpression::SpatialReduction {
            reduction,
            source,
            target,
            ties,
        } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.kind = ObservationKind::Reduction;
            draft.spec.target =
                ObservationTarget::Spatial(ExcitationTarget::Region(region_target(target)?));
            draft.spec.reduction = Some(ReductionPolicy {
                spatial: match reduction {
                    AuthoredSpatialReduction::Integral => SpatialReduction::Integral,
                    AuthoredSpatialReduction::Mean => SpatialReduction::Average,
                    AuthoredSpatialReduction::RootMeanSquare => SpatialReduction::RootMeanSquare,
                    AuthoredSpatialReduction::EuclideanNorm => SpatialReduction::EuclideanNorm,
                    AuthoredSpatialReduction::Minimum => SpatialReduction::Minimum,
                    AuthoredSpatialReduction::Maximum => SpatialReduction::Maximum,
                    AuthoredSpatialReduction::Resultant => SpatialReduction::Resultant,
                    AuthoredSpatialReduction::Moment { about } => {
                        SpatialReduction::Moment { about: *about }
                    }
                    AuthoredSpatialReduction::NormalFlux => SpatialReduction::NormalFlux,
                },
                series: SeriesReduction::None,
                extrema_ties: match ties {
                    AuthoredExtremaTiePolicy::FirstCanonical => ExtremaTiePolicy::FirstCanonical,
                    AuthoredExtremaTiePolicy::AllLocations => ExtremaTiePolicy::AllLocations,
                },
            });
            if !matches!(
                reduction,
                AuthoredSpatialReduction::Minimum | AuthoredSpatialReduction::Maximum
            ) {
                draft.spec.output_location = FieldLocation::Global;
            }
            Ok(draft)
        }
        AuthoredOutputExpression::PortReduction {
            reduction,
            source,
            first,
            second,
        } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.kind = ObservationKind::Reduction;
            draft.spec.target = ObservationTarget::RegionPair {
                first: region_target(first)?,
                second: region_target(second)?,
            };
            draft.spec.reduction = Some(ReductionPolicy {
                spatial: match reduction {
                    AuthoredPortReduction::MeanDifference => SpatialReduction::MeanDifference,
                    AuthoredPortReduction::TransmissionLoss => SpatialReduction::TransmissionLoss,
                },
                series: SeriesReduction::None,
                extrema_ties: ExtremaTiePolicy::FirstCanonical,
            });
            draft.spec.output_location = FieldLocation::Global;
            Ok(draft)
        }
        AuthoredOutputExpression::LineParameter {
            step_id,
            quantity,
            conductor,
            signal_conductors,
        } => {
            let mut spec = base_spec(*quantity, FieldLocation::Global, AuthoredFieldDomain::Real);
            if let Some(shape) = quantity.line_parameter_shape(*signal_conductors) {
                spec.value_shape = shape;
            }
            spec.target = match conductor {
                Some(conductor) => ObservationTarget::Conductor {
                    conductor_id: conductor.clone(),
                },
                None => ObservationTarget::WholeModel,
            };
            spec.reduction = Some(ReductionPolicy {
                spatial: SpatialReduction::LineParameter,
                series: SeriesReduction::None,
                extrema_ties: ExtremaTiePolicy::FirstCanonical,
            });
            Ok(ObservationDraft {
                step_id: step_id.clone(),
                spec,
                kind: ObservationKind::Reduction,
            })
        }
        AuthoredOutputExpression::SpatialSelection { source, target } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.spec.target =
                ObservationTarget::Spatial(ExcitationTarget::Region(region_target(target)?));
            Ok(draft)
        }
        AuthoredOutputExpression::Interpolation { source, positions } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.kind = ObservationKind::Probe;
            draft.spec.target = match positions.as_slice() {
                [position] => ObservationTarget::Point {
                    position: *position,
                },
                positions => ObservationTarget::Path {
                    positions: positions.to_vec(),
                },
            };
            match (&draft.spec.target, draft.spec.source_location) {
                // An element field is piecewise per element, and a finite-volume cell field holds
                // the cell average: a point samples the native value of the element or cell that
                // contains it.
                (
                    ObservationTarget::Point { .. },
                    location @ (FieldLocation::Element | FieldLocation::Cell),
                ) => {
                    draft.spec.output_location = location;
                    draft.spec.recovery = RecoveryPolicy::Native;
                }
                _ => {
                    draft.spec.output_location = FieldLocation::Point;
                    draft.spec.recovery = RecoveryPolicy::ShapeFunctionInterpolation;
                }
            }
            Ok(draft)
        }
        AuthoredOutputExpression::Sampling {
            source, sampling, ..
        } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.kind = ObservationKind::History;
            draft.spec.sampling = sampling.clone();
            if let Some(step) = steps.get(draft.step_id.as_str()) {
                end_with_the_step(&mut draft.spec.sampling, step);
            }
            Ok(draft)
        }
        AuthoredOutputExpression::SeriesReduction {
            reduction,
            source,
            domain: _,
            ties,
        } => {
            let mut draft = lower_expression(source, steps, outputs)?;
            draft.kind = ObservationKind::History;
            let policy = draft.spec.reduction.get_or_insert(ReductionPolicy {
                spatial: SpatialReduction::None,
                series: SeriesReduction::None,
                extrema_ties: ExtremaTiePolicy::FirstCanonical,
            });
            policy.series = match reduction {
                AuthoredSeriesReduction::Minimum => SeriesReduction::Minimum,
                AuthoredSeriesReduction::Maximum => SeriesReduction::Maximum,
                AuthoredSeriesReduction::AbsoluteMaximum => SeriesReduction::AbsoluteMaximum,
                AuthoredSeriesReduction::Mean { weighting } => SeriesReduction::Mean {
                    weighting: *weighting,
                },
                AuthoredSeriesReduction::RootMeanSquare { weighting } => {
                    SeriesReduction::RootMeanSquare {
                        weighting: *weighting,
                    }
                }
                AuthoredSeriesReduction::Variance { weighting } => SeriesReduction::Variance {
                    weighting: *weighting,
                },
                AuthoredSeriesReduction::Envelope => SeriesReduction::Envelope,
            };
            policy.extrema_ties = match ties {
                AuthoredExtremaTiePolicy::FirstCanonical => ExtremaTiePolicy::FirstCanonical,
                AuthoredExtremaTiePolicy::AllLocations => ExtremaTiePolicy::AllLocations,
            };
            Ok(draft)
        }
    }
}

fn base_spec(
    quantity: ObservationQuantity,
    location: FieldLocation,
    domain: AuthoredFieldDomain,
) -> ObservationSpec {
    let precision = match domain {
        AuthoredFieldDomain::Complex => SignalPrecision::Complex128,
        AuthoredFieldDomain::Real | AuthoredFieldDomain::Statistical => SignalPrecision::Real64,
    };
    ObservationSpec {
        observation_id: ObservationId(String::new()),
        quantity,
        value_shape: quantity.canonical_value_shape(),
        target: ObservationTarget::WholeModel,
        source_location: location,
        output_location: location,
        recovery: RecoveryPolicy::Native,
        component: ObservationComponent::All,
        frame: CoordinateFrame::Global,
        sign_convention: SignConvention::Native,
        complex_representation: match domain {
            AuthoredFieldDomain::Complex => ComplexRepresentation::Complex,
            AuthoredFieldDomain::Real | AuthoredFieldDomain::Statistical => {
                ComplexRepresentation::Real
            }
        },
        sampling: SamplingPolicy::Final,
        reduction: None,
        storage: ObservationStoragePolicy {
            precision,
            compression: CompressionPolicy::Lossless,
            retention: RetentionPolicy::Canonical,
            partial_access: PartialAccessPolicy::ManifestAndChunks,
        },
        purpose: ObservationPurpose::Publication,
        cost: ObservationCostPolicy::Automatic,
    }
}

fn apply_projection(
    spec: &mut ObservationSpec,
    projection: AuthoredFieldProjection,
) -> Result<(), AuthoredObservationError> {
    match projection {
        AuthoredFieldProjection::Magnitude => {
            // The magnitude of one axis of a complex vector is that axis's amplitude.
            if spec.value_shape == ObservationValueShape::Vector3
                && spec.component == ObservationComponent::All
            {
                spec.component = ObservationComponent::Magnitude;
            }
            if spec.complex_representation == ComplexRepresentation::Complex {
                spec.complex_representation = ComplexRepresentation::Magnitude;
            }
        }
        AuthoredFieldProjection::Component(component) => {
            spec.component = match component {
                AuthoredVectorComponent::X => ObservationComponent::X,
                AuthoredVectorComponent::Y => ObservationComponent::Y,
                AuthoredVectorComponent::Z => ObservationComponent::Z,
            };
        }
        AuthoredFieldProjection::Real => spec.complex_representation = ComplexRepresentation::Real,
        AuthoredFieldProjection::Imaginary => {
            spec.complex_representation = ComplexRepresentation::Imaginary;
        }
        AuthoredFieldProjection::Phase => {
            spec.complex_representation = ComplexRepresentation::PhaseRadians;
        }
        AuthoredFieldProjection::Level => {
            if spec.quantity != ObservationQuantity::AcousticPressure
                || spec.complex_representation != ComplexRepresentation::Complex
            {
                return Err(AuthoredObservationError::InvalidProjection(
                    "level requires complex acoustic pressure".into(),
                ));
            }
            spec.complex_representation = ComplexRepresentation::SoundPressureLevel;
        }
        AuthoredFieldProjection::Principal(which) => {
            if !matches!(
                spec.quantity,
                ObservationQuantity::Stress | ObservationQuantity::Strain
            ) {
                return Err(AuthoredObservationError::InvalidProjection(
                    "principal requires stress or strain".into(),
                ));
            }
            spec.component = match which {
                AuthoredPrincipalSelection::Maximum => ObservationComponent::MaximumPrincipal,
                AuthoredPrincipalSelection::Minimum => ObservationComponent::MinimumPrincipal,
            };
        }
        AuthoredFieldProjection::VonMises => {
            if spec.quantity != ObservationQuantity::Stress {
                return Err(AuthoredObservationError::InvalidProjection(
                    "von_mises requires stress".into(),
                ));
            }
            spec.component = ObservationComponent::VonMises;
        }
    }
    spec.storage.precision = if spec.complex_representation == ComplexRepresentation::Complex {
        SignalPrecision::Complex128
    } else {
        SignalPrecision::Real64
    };
    Ok(())
}

fn region_target(source: &AuthoredRegionSource) -> Result<RegionTarget, AuthoredObservationError> {
    let AuthoredRegionSource::Geometry(region) = source else {
        return Err(AuthoredObservationError::UnrealizedRegionInput);
    };
    let cardinality = TargetCardinality::OneOrMore;
    Ok(match region.role {
        GeometryRegionRole::Vertex => RegionTarget::new(
            region.region_id.clone(),
            EntityDimension::Point,
            ExpectedTopology::MeshNode,
            cardinality,
        ),
        GeometryRegionRole::Edge => RegionTarget::new(
            region.region_id.clone(),
            EntityDimension::Edge,
            ExpectedTopology::GeometryEntity,
            cardinality,
        ),
        GeometryRegionRole::Face => RegionTarget::boundary(region.region_id.clone()),
        GeometryRegionRole::Solid => RegionTarget::volume(region.region_id.clone()),
        GeometryRegionRole::Cell => RegionTarget::new(
            region.region_id.clone(),
            EntityDimension::Volume,
            ExpectedTopology::Cell,
            cardinality,
        ),
    })
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthoredObservationError {
    #[error("output declaration is invalid: {0}")]
    InvalidOutput(String),
    #[error("output references unknown analysis step `{0}`")]
    UnknownStep(String),
    #[error("output references unknown or forward output `{0}`")]
    UnknownOutput(String),
    #[error("output observation `{0}` conflicts with an existing procedure observation")]
    DuplicateObservation(String),
    #[error("output projection is invalid: {0}")]
    InvalidProjection(String),
    #[error("output request is invalid: {0}")]
    InvalidRequest(String),
    #[error("output region model inputs must be realized before observation lowering")]
    UnrealizedRegionInput,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn displacement_output() -> AuthoredOutput {
        AuthoredOutput {
            output_id: "displacement".into(),
            expression: AuthoredOutputExpression::AnalysisField {
                step_id: "static".into(),
                quantity: ObservationQuantity::Displacement,
                location: FieldLocation::Node,
            },
            policy: crate::AuthoredOutputPolicy::default(),
        }
    }

    /// The same output whether or not its region is bound to geometry; another region is another.
    #[test]
    fn an_output_is_found_again_after_its_region_is_bound() {
        use runmat_geometry_core::{PersistentEntityId, PersistentEntityKind};
        let steps = [ProcedureStep::structural_static("static")];
        let mut output = lower_authored_observations(&[displacement_output()], &steps)
            .unwrap()
            .remove(0);
        let over = |mut target: RegionTarget, bound: bool| {
            if bound {
                target
                    .bind_resolved_entities(vec![PersistentEntityId::new(
                        PersistentEntityKind::Solid,
                        "solid_1".into(),
                        vec![],
                    )])
                    .unwrap();
            }
            ObservationTarget::Spatial(ExcitationTarget::Region(target))
        };
        output.request.spec_mut().unwrap().target = over(RegionTarget::volume("body"), false);
        let mut realized = output.request.clone();
        realized.spec_mut().unwrap().target = over(RegionTarget::volume("body"), true);
        assert_ne!(output.request, realized);
        assert!(output.is_realized_as(&steps[0].step_id, &realized));
        assert!(!output.is_realized_as(&ProcedureStepId("other".into()), &realized));
        realized.spec_mut().unwrap().target = over(RegionTarget::volume("lid"), true);
        assert!(!output.is_realized_as(&steps[0].step_id, &realized));
    }

    #[test]
    fn authored_outputs_attach_to_their_exact_procedure_step() {
        let mut sequence = AnalysisSequence::from_steps(
            "structural",
            vec![ProcedureStep::structural_static("static")],
        );

        attach_authored_outputs(&[displacement_output()], &mut sequence).unwrap();

        assert_eq!(sequence.steps[0].observations.len(), 1);
        assert_eq!(
            sequence.steps[0].observations[0].observation_id().0,
            "displacement"
        );
    }

    /// A time in another unit is the end of the step; a time before the end keeps its digits, and a
    /// time that is later by more than its rounding is refused with both times.
    #[test]
    fn a_sample_at_the_end_in_another_unit_is_the_end_of_the_step() {
        let sampled = |end: f64, time: f64| {
            let mut step = ProcedureStep::thermal_transient("heat");
            step.independent_domain = crate::IndependentDomain::TimeSeconds {
                origin: 0.0,
                start: 0.0,
                end,
                interval_count: 4,
            };
            let output = AuthoredOutput {
                output_id: "history".into(),
                expression: AuthoredOutputExpression::Sampling {
                    source: Box::new(AuthoredOutputExpression::AnalysisField {
                        step_id: "heat".into(),
                        quantity: ObservationQuantity::Temperature,
                        location: FieldLocation::Node,
                    }),
                    domain: crate::AuthoredSeriesDomain::Time,
                    sampling: SamplingPolicy::TimeSeconds(vec![0.0, time]),
                },
                policy: crate::AuthoredOutputPolicy::default(),
            };
            lower_authored_observations(&[output], &[step])
                .map(|lowered| lowered[0].request.spec().unwrap().sampling.clone())
                .map_err(|error| error.to_string())
        };
        let later = 944.0 * 1.0e-3;
        assert!(later > 0.944);
        assert_eq!(
            sampled(0.944, later).unwrap(),
            SamplingPolicy::TimeSeconds(vec![0.0, 0.944])
        );
        let earlier = 100.0 * 1.0e-6;
        assert!(earlier < 1.0e-4);
        assert_eq!(
            sampled(1.0e-4, earlier).unwrap(),
            SamplingPolicy::TimeSeconds(vec![0.0, earlier])
        );
        let refused = sampled(1.0e-4, 100.0001 * 1.0e-6).unwrap_err();
        assert!(
            refused.contains("is after the end of the step, `0.0001 s`"),
            "{refused}"
        );
    }

    #[test]
    fn authored_outputs_cannot_replace_an_existing_observation() {
        let output = displacement_output();
        let mut sequence = AnalysisSequence::from_steps(
            "structural",
            vec![ProcedureStep::structural_static("static")],
        );
        sequence.steps[0].observations = vec![
            lower_authored_observations(std::slice::from_ref(&output), &sequence.steps)
                .unwrap()
                .remove(0)
                .request,
        ];

        assert!(matches!(
            attach_authored_outputs(&[output], &mut sequence),
            Err(AuthoredObservationError::DuplicateObservation(id)) if id == "displacement"
        ));
    }

    /// `magnitude(u.x)` of a harmonic displacement is the amplitude along x, not the vector's.
    #[test]
    fn the_magnitude_of_one_axis_of_a_complex_vector_is_its_amplitude() {
        use crate::AuthoredVectorComponent;
        let along_x = AuthoredFieldProjection::Component(AuthoredVectorComponent::X);
        for (inner, component) in [
            (Some(along_x), ObservationComponent::X),
            (None, ObservationComponent::Magnitude),
        ] {
            let mut output = displacement_output();
            for projection in inner
                .into_iter()
                .chain([AuthoredFieldProjection::Magnitude])
            {
                output.expression = AuthoredOutputExpression::Projection {
                    projection,
                    source: Box::new(output.expression),
                };
            }
            let steps = [ProcedureStep::structural_harmonic("static")];
            let lowered = lower_authored_observations(&[output], &steps).unwrap();
            let spec = lowered[0].request.spec().unwrap();
            assert_eq!(spec.component, component);
            assert_eq!(
                spec.complex_representation,
                ComplexRepresentation::Magnitude
            );
        }
    }

    // witness: FEA-SHARED-OBSERVATIONS-001/quantity_location_and_cost_contract @ shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial; boundary: interpolate(...) of a finite-volume cell field at one point lowers to the containing cell's native value and passes authored validation; path sampling of cell fields is not covered
    #[test]
    fn point_interpolation_of_a_cell_field_samples_the_containing_cell() {
        let step = ProcedureStep::fluid_static("flow");
        let output = AuthoredOutput {
            output_id: "p_mid".into(),
            expression: AuthoredOutputExpression::Interpolation {
                source: Box::new(AuthoredOutputExpression::AnalysisField {
                    step_id: "flow".into(),
                    quantity: ObservationQuantity::FluidPressure,
                    location: FieldLocation::Cell,
                }),
                positions: vec![crate::Position::new([0.3, 0.0, 0.0])],
            },
            policy: crate::AuthoredOutputPolicy::default(),
        };
        let lowered =
            lower_authored_observations(std::slice::from_ref(&output), std::slice::from_ref(&step))
                .unwrap()
                .remove(0);
        let spec = lowered.request.spec().unwrap();
        assert_eq!(spec.source_location, FieldLocation::Cell);
        assert_eq!(spec.output_location, FieldLocation::Cell);
        assert_eq!(spec.recovery, RecoveryPolicy::Native);
        crate::validate_authored_observation_request(&step, &lowered.request).unwrap();
    }
}
