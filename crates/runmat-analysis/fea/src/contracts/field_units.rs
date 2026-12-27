//! Result-facing units of published fields.
use runmat_analysis_core::{
    AnalysisFieldLayout, AnalysisProcedure, ComplexRepresentation, FieldLocation, FieldStatistic,
    ObservationQuantity, ObservationSpec, SeriesReduction, SpatialReduction,
};
use runmat_types::PhysicalDimension;

mod expression;
use expression::{squared, times_length};

/// The SI unit of a published field's values, or `None` when its layout does not determine it.
///
/// A mode shape is normalized, and any other field has the unit of its quantity. Three solver
/// fields hold something other than their quantity (`solver_exception`). An output keeps the
/// quantity of its source in its layout but not its reduction, and an integral or a variance has
/// another unit than a maximum. A reduced output therefore has no unit here: [`output_unit`]
/// reads it from the study that defines the output.
pub fn field_unit(layout: &AnalysisFieldLayout, field_id: &str) -> Option<String> {
    if let Some(unit) = layout.normalized_unit() {
        return Some(unit.to_string());
    }
    let (name, stored) = StoredAs::of(field_id);
    if name.contains('.') {
        // A solver field: its identifier starts with the family and a period.
        return Some(
            solver_exception(field_id).map_or_else(|| declared_unit(layout), str::to_string),
        );
    }
    let whole_field = layout.location != FieldLocation::Global;
    (whole_field && stored != StoredAs::Statistic).then(|| declared_unit(layout))
}

/// The SI unit of the values an output stores under `field_id`, worked out from the output's
/// definition among the `outputs` of a step that ran `procedure`. `None` when no output has this
/// identifier or its measure is not known.
pub fn output_unit<'a>(
    procedure: AnalysisProcedure,
    outputs: impl IntoIterator<Item = &'a ObservationSpec>,
    field_id: &str,
) -> Option<String> {
    let (name, stored) = StoredAs::of(field_id);
    let output = outputs
        .into_iter()
        .find(|output| output.observation_id.0 == name)?;
    let unit = sample_unit(procedure, output)?;
    let series = output.reduction.as_ref().map(|reduction| reduction.series);
    match (stored, series) {
        (StoredAs::Statistic, Some(SeriesReduction::Variance { .. })) => Some(squared(&unit)),
        _ => Some(unit),
    }
}

/// The unit of an output at one time or frequency, after its reduction over a region.
fn sample_unit(procedure: AnalysisProcedure, output: &ObservationSpec) -> Option<String> {
    use SpatialReduction as S;
    let spatial = output.spatial_reduction();
    let angle_or_level = matches!(
        output.complex_representation,
        ComplexRepresentation::PhaseRadians | ComplexRepresentation::SoundPressureLevel
    ) || matches!(
        output.quantity,
        ObservationQuantity::SoundPressureLevel | ObservationQuantity::TransmissionLoss
    );
    let source = match output.complex_representation {
        ComplexRepresentation::PhaseRadians => "rad",
        ComplexRepresentation::SoundPressureLevel => "dB",
        _ if spatial == S::TransmissionLoss => return Some("dB".into()),
        // The scale of a mode shape is a normalization, whatever its quantity.
        _ if is_mode_shape(procedure, output) => "1",
        _ => quantity_unit(output.quantity),
    };
    match spatial {
        S::None
        | S::Average
        | S::RootMeanSquare
        | S::Minimum
        | S::Maximum
        | S::MeanDifference
        | S::LineParameter => Some(source.into()),
        // The square root of an integral over the region: over an edge or a volume its unit has
        // half a power of a length.
        S::EuclideanNorm => None,
        // The sum of an angle or a level over a region measures nothing.
        _ if angle_or_level => None,
        S::Integral | S::NormalFlux | S::Resultant | S::Moment { .. } => {
            let result = output.sample_descriptor()?.dimension();
            let quantity = output.quantity.physical_dimension();
            // An integral over an edge, face or volume, and the lever arm of a moment.
            let power = (0..=4).find(|power| {
                PhysicalDimension::LENGTH
                    .power(*power)
                    .and_then(|measure| quantity.multiply(measure))
                    == Some(result)
            })?;
            Some(times_length(source, power))
        }
        S::TransmissionLoss => Some("dB".into()),
    }
}

fn is_mode_shape(procedure: AnalysisProcedure, output: &ObservationSpec) -> bool {
    matches!(
        procedure,
        AnalysisProcedure::ModalExtraction
            | AnalysisProcedure::PrestressedModalExtraction
            | AnalysisProcedure::EigenvalueBuckling
    ) && !matches!(
        output.source_location,
        FieldLocation::Mode | FieldLocation::Global
    )
}

/// What a field identifier says its field holds of the source it names.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StoredAs {
    /// The values themselves.
    Values,
    /// A bound of an envelope over time or frequency, in the unit of its source.
    Envelope,
    /// One statistic over time or frequency.
    Statistic,
}

impl StoredAs {
    fn of(field_id: &str) -> (&str, Self) {
        let bound = field_id
            .strip_suffix(".series.minimum")
            .or_else(|| field_id.strip_suffix(".series.maximum"));
        match (bound, field_id.strip_suffix(".series")) {
            (Some(name), _) => (name, Self::Envelope),
            (None, Some(name)) => (name, Self::Statistic),
            (None, None) => (field_id, Self::Values),
        }
    }
}

/// Solver fields whose values are not in the unit of the quantity they declare.
fn solver_exception(field_id: &str) -> Option<&'static str> {
    // The recovered definition declares the strain energy quantity.
    if field_id.contains("strain_energy_density") {
        return Some("J/m^3");
    }
    // Declared as a residual, which is a ratio elsewhere; this one is in joules.
    if field_id.contains("energy_balance_residual") {
        return Some("J");
    }
    // A cavity mode's pressure is mass-normalized, so its scale carries no unit.
    if field_id == "acoustic.mode_pressure" {
        return Some("1");
    }
    None
}

/// The unit of the quantity a layout declares.
fn declared_unit(layout: &AnalysisFieldLayout) -> String {
    let unit = match layout.representation {
        ComplexRepresentation::PhaseRadians => "rad",
        ComplexRepresentation::SoundPressureLevel => "dB",
        _ => quantity_unit(layout.quantity),
    };
    if layout.statistic == Some(FieldStatistic::Variance) {
        return squared(unit);
    }
    unit.to_string()
}

/// The unit solvers publish `quantity` in. Every quantity is listed, so a new one cannot be
/// published without a unit.
pub(crate) fn quantity_unit(quantity: ObservationQuantity) -> &'static str {
    use ObservationQuantity as Q;
    match quantity {
        Q::Displacement | Q::ContactGap => "m",
        Q::Rotation => "rad",
        Q::Velocity | Q::AcousticParticleVelocity | Q::FluidVelocity => "m/s",
        Q::Acceleration => "m/s^2",
        Q::AngularVelocity => "rad/s",
        Q::AngularAcceleration => "rad/s^2",
        Q::Stress
        | Q::VonMisesStress
        | Q::BeamBendingStress
        | Q::BeamTorsionStress
        | Q::BeamNormalStress
        | Q::ShellVonMises
        | Q::AcousticPressure
        | Q::FluidPressure
        | Q::WallShearStress
        | Q::Traction
        | Q::ContactPressure => "Pa",
        Q::ReactionForce | Q::ConnectorForce | Q::BeamAxialForce | Q::BeamShearForce => "N",
        Q::ReactionMoment | Q::BeamTorsionMoment | Q::BeamBendingMoment => "N*m",
        // Shell resultants are per unit width of the shell.
        Q::ShellMembraneForce | Q::ShellTransverseShear | Q::ModalStiffness => "N/m",
        Q::ShellBendingMoment => "N*m/m",
        Q::StrainEnergy
        | Q::KineticEnergy
        | Q::ExternalWork
        | Q::SupportWork
        | Q::DampingDissipation
        | Q::AcousticEnergy
        | Q::AbsorbedEnergy => "J",
        Q::StrainEnergyDensity | Q::ElectricEnergyDensity => "J/m^3",
        Q::Temperature | Q::TemperatureJump => "K",
        Q::TemperatureGradient => "K/m",
        Q::HeatFlux | Q::AcousticIntensity | Q::AcousticPortIntensity => "W/m^2",
        Q::HeatRate => "W",
        Q::ThermalEnergyStorageRateDensity | Q::JoulePowerDensity => "W/m^3",
        Q::ElectricPotential | Q::ElectricEdgeCirculation => "V",
        Q::ElectricField => "V/m",
        Q::ElectricDisplacement => "C/m^2",
        Q::ElectricCurrent => "A",
        Q::ElectricCurrentDensity => "A/m^2",
        Q::ElectricCharge => "C",
        Q::MagneticEdgeCirculation => "Wb",
        Q::MagneticVectorPotential => "Wb/m",
        Q::MagneticFluxDensity => "T",
        Q::MagneticFieldIntensity => "A/m",
        Q::SoundPressureLevel | Q::TransmissionLoss => "dB",
        Q::Vorticity => "1/s",
        Q::MassFlowRate => "kg/s",
        Q::VolumeFlowRate => "m^3/s",
        Q::ModalFrequency | Q::Frequency => "Hz",
        Q::Eigenvalue => "rad^2/s^2",
        Q::ModalMass => "kg",
        Q::Time => "s",
        Q::LineImpedance
        | Q::DifferentialImpedance
        | Q::CommonModeImpedance
        | Q::OddModeImpedance
        | Q::EvenModeImpedance => "ohm",
        Q::LineDelay | Q::OddModeDelay | Q::EvenModeDelay => "s/m",
        Q::LineCapacitance | Q::LineVacuumCapacitance => "F/m",
        Q::LineInductance => "H/m",
        Q::Strain
        | Q::PlasticStrain
        | Q::EquivalentPlasticStrain
        | Q::MassRatio
        | Q::MassOrthogonality
        | Q::FrequencySeparation
        | Q::LoadFactor
        | Q::EquationScale
        | Q::ReynoldsNumber
        | Q::IterationCount
        | Q::ModalParticipation
        | Q::Residual
        | Q::BackwardError
        | Q::Balance
        | Q::ConstraintViolation
        | Q::LineEffectivePermittivity
        | Q::OddModeEffectivePermittivity
        | Q::EvenModeEffectivePermittivity
        | Q::NearEndCoupling
        | Q::FarEndCoupling => "1",
    }
}

#[cfg(test)]
mod tests;
