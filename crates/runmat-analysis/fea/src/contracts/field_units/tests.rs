use super::*;
use runmat_analysis_core::{
    CompressionPolicy, CoordinateFrame, EntityDimension, ExcitationTarget, ExpectedTopology,
    ExtremaTiePolicy, ObservationComponent, ObservationCostEstimate, ObservationCostPolicy,
    ObservationId, ObservationPurpose, ObservationStoragePolicy, ObservationTarget,
    ObservationValueShape, PartialAccessPolicy, Position, RecoveryPolicy, ReductionPolicy,
    RegionTarget, RetentionPolicy, SamplingPolicy, SeriesWeighting, SignConvention,
    SignalPrecision, TargetCardinality, SOURCE_QUANTITIES,
};
use ObservationQuantity as Q;
use SpatialReduction as S;

const STATIC: AnalysisProcedure = AnalysisProcedure::Static;

fn output(
    name: &str,
    quantity: Q,
    spatial: S,
    region: EntityDimension,
    series: SeriesReduction,
) -> ObservationSpec {
    ObservationSpec {
        observation_id: ObservationId(name.into()),
        quantity,
        value_shape: ObservationValueShape::Scalar,
        target: ObservationTarget::Spatial(ExcitationTarget::Region(RegionTarget::new(
            "region",
            region,
            ExpectedTopology::GeometryEntity,
            TargetCardinality::OneOrMore,
        ))),
        source_location: FieldLocation::Element,
        output_location: FieldLocation::Global,
        recovery: RecoveryPolicy::Native,
        component: ObservationComponent::All,
        frame: CoordinateFrame::Global,
        sign_convention: SignConvention::Native,
        complex_representation: ComplexRepresentation::Real,
        sampling: SamplingPolicy::Final,
        reduction: Some(ReductionPolicy {
            spatial,
            series,
            extrema_ties: ExtremaTiePolicy::FirstCanonical,
        }),
        storage: ObservationStoragePolicy {
            precision: SignalPrecision::Real64,
            compression: CompressionPolicy::Lossless,
            retention: RetentionPolicy::Canonical,
            partial_access: PartialAccessPolicy::ManifestAndChunks,
        },
        purpose: ObservationPurpose::Publication,
        cost: ObservationCostPolicy::UpperBound(ObservationCostEstimate {
            operation_count: 1,
            peak_resident_bytes: 1,
            stored_bytes: 1,
            transfer_bytes: 1,
            collective_count: 0,
        }),
    }
}

fn unit_of(output: &ObservationSpec, field_id: &str) -> Option<String> {
    output_unit(STATIC, [output], field_id)
}

/// The dimension of a unit, factor by factor. Study files have no symbol for the weber
/// or the decibel.
fn dimension(unit: &str) -> PhysicalDimension {
    let mut total = PhysicalDimension::DIMENSIONLESS;
    for (index, side) in unit.split('/').enumerate() {
        for factor in side.split('*') {
            let (symbol, power) = factor.split_once('^').unwrap_or((factor, "1"));
            let power: i8 = power.parse().unwrap();
            let symbol = match symbol {
                "Wb" => "T*m^2",
                "dB" => "1",
                other => other,
            };
            let factor = runmat_types::physical::parse_unit_expression(symbol)
                .unwrap_or_else(|error| panic!("unit {unit}: {error}"))
                .dimension()
                .power(if index == 0 { power } else { -power });
            total = total.multiply(factor.unwrap()).unwrap();
        }
    }
    total
}

const EDGE: EntityDimension = EntityDimension::Edge;
const FACE: EntityDimension = EntityDimension::Face;
const BODY: EntityDimension = EntityDimension::Volume;

#[test]
fn a_whole_field_has_the_unit_of_its_quantity_and_a_reduced_one_none_whatever_the_name() {
    let unit = |quantity, location, name| {
        field_unit(&AnalysisFieldLayout::canonical(quantity, location), name)
    };
    let element = FieldLocation::Element;
    for (quantity, name, expected) in [
        (Q::ElectricDisplacement, "displacement_field", "C/m^2"),
        (Q::Displacement, "temperature_drift.series.maximum", "m"),
        (Q::ShellMembraneForce, "shown", "N/m"),
    ] {
        assert_eq!(unit(quantity, element, name).as_deref(), Some(expected));
    }
    for name in ["stress_total", "displacement", "mean_stress"] {
        assert_eq!(unit(Q::Stress, FieldLocation::Global, name), None);
    }
    // One statistic over time: the layout does not say whether it is a variance.
    assert_eq!(unit(Q::Displacement, element, "displacement.series"), None);
    let solver = unit(
        Q::StrainEnergy,
        FieldLocation::Global,
        "structural.total_strain_energy",
    );
    assert_eq!(solver.as_deref(), Some("J"));
}

#[test]
fn a_reduced_output_has_the_unit_of_its_reduction_and_region() {
    let about = Position::new([0.0; 3]);
    let moment = S::Moment { about };
    for (quantity, spatial, region, expected) in [
        (Q::Stress, S::Resultant, FACE, Some("N")),
        (Q::Stress, S::Resultant, EDGE, Some("N/m")),
        (Q::Stress, moment, FACE, Some("N*m")),
        (Q::ReactionForce, S::Resultant, FACE, Some("N")),
        (Q::ReactionForce, moment, FACE, Some("N*m")),
        (Q::VonMisesStress, S::Integral, BODY, Some("N*m")),
        (Q::VonMisesStress, S::Average, BODY, Some("Pa")),
        (Q::VonMisesStress, S::Maximum, BODY, Some("Pa")),
        (Q::VonMisesStress, S::RootMeanSquare, BODY, Some("Pa")),
        (Q::VonMisesStress, S::EuclideanNorm, BODY, None),
        (Q::HeatFlux, S::NormalFlux, FACE, Some("W")),
        (Q::JoulePowerDensity, S::Integral, BODY, Some("W")),
        (Q::ElectricEnergyDensity, S::Integral, BODY, Some("J")),
        (Q::ElectricCurrentDensity, S::NormalFlux, FACE, Some("A")),
        (Q::ElectricDisplacement, S::NormalFlux, FACE, Some("C")),
        (Q::ElectricField, S::Integral, EDGE, Some("V")),
        (Q::MagneticFluxDensity, S::NormalFlux, FACE, Some("Wb")),
        (Q::MagneticFieldIntensity, S::Integral, EDGE, Some("A")),
        (Q::FluidVelocity, S::NormalFlux, FACE, Some("m^3/s")),
        (Q::AcousticIntensity, S::NormalFlux, FACE, Some("W")),
        (Q::Temperature, S::Integral, BODY, Some("K*m^3")),
        (Q::Strain, S::Integral, FACE, Some("m^2")),
        (Q::FluidPressure, S::MeanDifference, FACE, Some("Pa")),
        (Q::AcousticIntensity, S::TransmissionLoss, FACE, Some("dB")),
        (Q::LineCapacitance, S::LineParameter, FACE, Some("F/m")),
        // An integral over a point has no measure.
        (Q::Stress, S::Integral, EntityDimension::Point, None),
    ] {
        // The name states another unit each time.
        for name in ["stress_total", "displacement", "temperature"] {
            let output = output(name, quantity, spatial, region, SeriesReduction::None);
            assert_eq!(
                unit_of(&output, name).as_deref(),
                expected,
                "{name}: {quantity:?} {spatial:?} over {region:?}"
            );
        }
    }
    let known = output("known", Q::Stress, S::Average, FACE, SeriesReduction::None);
    assert_eq!(unit_of(&known, "another"), None);
}

/// Every reduction of every quantity a study can name, over an edge, a face and a body: the
/// unit measures what the study model says the result is.
#[test]
fn the_unit_of_every_reduction_has_the_dimension_of_its_result() {
    let weighting = SeriesWeighting::UniformSamples;
    let mut checked = 0;
    for quantity in SOURCE_QUANTITIES.iter().map(|row| row.quantity) {
        for spatial in [
            S::None,
            S::Integral,
            S::Average,
            S::RootMeanSquare,
            S::Minimum,
            S::Maximum,
            S::Resultant,
            S::Moment {
                about: Position::new([0.0; 3]),
            },
            S::NormalFlux,
            S::MeanDifference,
        ] {
            for region in [EDGE, FACE, BODY] {
                for (series, stored) in [
                    (SeriesReduction::None, ""),
                    (SeriesReduction::Minimum, ".series"),
                    (SeriesReduction::Maximum, ".series"),
                    (SeriesReduction::AbsoluteMaximum, ".series"),
                    (SeriesReduction::RootMeanSquare { weighting }, ".series"),
                    (SeriesReduction::Mean { weighting }, ".series"),
                    (SeriesReduction::Variance { weighting }, ".series"),
                    (SeriesReduction::Envelope, ".series.minimum"),
                    (SeriesReduction::Envelope, ".series.maximum"),
                ] {
                    let output = output("total", quantity, spatial, region, series);
                    let unit = unit_of(&output, &format!("total{stored}"));
                    let summed = matches!(
                        spatial,
                        S::Integral | S::Resultant | S::Moment { .. } | S::NormalFlux
                    );
                    let level = matches!(quantity, Q::SoundPressureLevel | Q::TransmissionLoss);
                    if level && summed {
                        assert_eq!(unit, None, "the sum of a level measures nothing");
                        checked += 1;
                        continue;
                    }
                    let Some(expected) = output.result_dimension() else {
                        // A balance and a constraint violation mix quantities.
                        assert!(matches!(quantity, Q::Balance | Q::ConstraintViolation));
                        assert!(!summed || unit.is_none(), "{quantity:?} {spatial:?}");
                        checked += 1;
                        continue;
                    };
                    let unit =
                        unit.unwrap_or_else(|| panic!("{quantity:?} {spatial:?} {region:?}"));
                    assert_eq!(
                        dimension(&unit),
                        expected,
                        "{quantity:?} {spatial:?} over {region:?} {series:?}: {unit}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, SOURCE_QUANTITIES.len() * 10 * 3 * 9);
}

#[test]
fn only_a_variance_over_time_squares_the_unit() {
    let weighting = SeriesWeighting::UniformSamples;
    let force = |series| output("load", Q::Stress, S::Resultant, FACE, series);
    let variance = force(SeriesReduction::Variance { weighting });
    assert_eq!(unit_of(&variance, "load.series").as_deref(), Some("N^2"));
    // The samples it was taken over keep their unit.
    assert_eq!(unit_of(&variance, "load").as_deref(), Some("N"));
    let mean = force(SeriesReduction::Mean { weighting });
    assert_eq!(unit_of(&mean, "load.series").as_deref(), Some("N"));
    let envelope = force(SeriesReduction::Envelope);
    for bound in ["load.series.minimum", "load.series.maximum"] {
        assert_eq!(unit_of(&envelope, bound).as_deref(), Some("N"));
    }
}

#[test]
fn angles_levels_and_mode_shapes_have_their_own_units() {
    let of = |representation, spatial| {
        let mut output = output(
            "p",
            Q::AcousticPressure,
            spatial,
            FACE,
            SeriesReduction::None,
        );
        output.complex_representation = representation;
        unit_of(&output, "p")
    };
    let phase = ComplexRepresentation::PhaseRadians;
    let level = ComplexRepresentation::SoundPressureLevel;
    assert_eq!(of(phase, S::Average).as_deref(), Some("rad"));
    assert_eq!(of(level, S::Maximum).as_deref(), Some("dB"));
    assert_eq!(of(phase, S::Integral), None);
    assert_eq!(of(level, S::Integral), None);
    assert_eq!(
        of(ComplexRepresentation::Magnitude, S::Integral).as_deref(),
        Some("N")
    );

    let shape = output(
        "shape",
        Q::Displacement,
        S::Maximum,
        BODY,
        SeriesReduction::None,
    );
    for procedure in [
        AnalysisProcedure::ModalExtraction,
        AnalysisProcedure::PrestressedModalExtraction,
        AnalysisProcedure::EigenvalueBuckling,
    ] {
        let unit = output_unit(procedure, [&shape], "shape");
        assert_eq!(unit.as_deref(), Some("1"), "{procedure:?}");
    }
    assert_eq!(unit_of(&shape, "shape").as_deref(), Some("m"));
}
