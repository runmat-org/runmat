//! Result-facing units of published fields.
use runmat_analysis_core::{
    AnalysisFieldLayout, ComplexRepresentation, FieldLocation, FieldStatistic, ObservationQuantity,
};
use runmat_types::{physical::parse_unit_expression, PhysicalDimension};

/// The SI unit of a published field's values, or `None` when the record does not determine it.
///
/// The layout decides: a mode shape is normalized, and any other field has the unit of its
/// quantity. Three solver fields hold something other than their quantity (`solver_exception`).
/// An output has the name a study gives it, which says nothing about the unit of a whole field.
/// Reduced to one value or over time, it keeps the quantity of its source in the record but not
/// the reduction, and an integral or a variance has another unit than a maximum. There the name
/// is the only statement of a unit.
pub fn field_unit(layout: &AnalysisFieldLayout, field_id: &str) -> Option<&'static str> {
    if let Some(unit) = layout.normalized_unit() {
        return Some(unit);
    }
    let whole_field = layout.location != FieldLocation::Global;
    match FieldSource::of(field_id) {
        FieldSource::Solver => solver_exception(field_id).or(declared_unit(layout)),
        FieldSource::Output | FieldSource::Envelope if whole_field => declared_unit(layout),
        FieldSource::Output => stated_unit(field_id).filter(|unit| can_reduce_to(layout, unit)),
        // A variance named after its source shows the unit of the source, not its square.
        FieldSource::Envelope | FieldSource::SeriesStatistic => stated_unit(field_id),
    }
}

/// Whether a reduction of the field over a region can be in `unit`: that of the quantity for a
/// mean, times a length, area or volume for an integral, a resultant or a moment.
fn can_reduce_to(layout: &AnalysisFieldLayout, unit: &str) -> bool {
    if matches!(
        layout.representation,
        ComplexRepresentation::PhaseRadians | ComplexRepresentation::SoundPressureLevel
    ) {
        return true;
    }
    let stated = match unit {
        "1" => PhysicalDimension::DIMENSIONLESS,
        _ => match parse_unit_expression(unit) {
            Ok(unit) => unit.dimension(),
            // A unit without a symbol in study files, such as Wb/m.
            Err(_) => return declared_unit(layout) == Some(unit),
        },
    };
    let quantity = layout.quantity.physical_dimension();
    (0..=3).any(|power| {
        PhysicalDimension::LENGTH
            .power(power)
            .and_then(|measure| quantity.multiply(measure))
            == Some(stated)
    })
}

/// What an identifier says about where its field comes from.
enum FieldSource {
    /// A solver field: its identifier starts with the family and a period.
    Solver,
    /// An output under the plain name the study gives it.
    Output,
    /// A bound of an output's envelope over time or frequency, in the unit of its source.
    Envelope,
    /// An output reduced to one statistic over time or frequency.
    SeriesStatistic,
}

impl FieldSource {
    fn of(field_id: &str) -> Self {
        let bound = field_id
            .strip_suffix(".series.minimum")
            .or_else(|| field_id.strip_suffix(".series.maximum"));
        let (name, source) = match (bound, field_id.strip_suffix(".series")) {
            (Some(name), _) => (name, Self::Envelope),
            (None, Some(name)) => (name, Self::SeriesStatistic),
            (None, None) => (field_id, Self::Output),
        };
        if name.contains('.') {
            Self::Solver
        } else {
            source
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
fn declared_unit(layout: &AnalysisFieldLayout) -> Option<&'static str> {
    let unit = match layout.representation {
        ComplexRepresentation::PhaseRadians => "rad",
        ComplexRepresentation::SoundPressureLevel => "dB",
        _ => quantity_unit(layout.quantity),
    };
    if layout.statistic == Some(FieldStatistic::Variance) {
        return squared(unit);
    }
    Some(unit)
}

fn squared(unit: &str) -> Option<&'static str> {
    Some(match unit {
        "1" => "1",
        "m" => "m^2",
        "rad" => "rad^2",
        "m/s" => "m^2/s^2",
        "rad/s" => "rad^2/s^2",
        "m/s^2" => "m^2/s^4",
        "rad/s^2" => "rad^2/s^4",
        "Pa" => "Pa^2",
        "N" => "N^2",
        "N*m" => "N^2*m^2",
        "N/m" => "N^2/m^2",
        "N*m/m" => "N^2",
        "K" => "K^2",
        _ => return None,
    })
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
        // The surface stress of the shell, not a force per length.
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

/// The unit that the words of an output's name state.
fn stated_unit(name: &str) -> Option<&'static str> {
    let name = name.to_ascii_lowercase();
    if name.contains("frequency_hz") || name.contains("frequency_response") {
        return Some("Hz");
    }
    if name.contains("eigenvalue") {
        return Some("rad^2/s^2");
    }
    if name.contains("sound_pressure_level_db") {
        return Some("dB");
    }
    if name.contains("temperature_gradient") {
        return Some("K/m");
    }
    if name.contains("temperature") {
        return Some("K");
    }
    if name.contains("electric_potential") {
        return Some("V");
    }
    if name.contains("electric_field") {
        return Some("V/m");
    }
    if name.contains("electric_flux_density") {
        return Some("C/m^2");
    }
    if name.contains("current_density") {
        return Some("A/m^2");
    }
    if name.contains("vector_potential") {
        return Some("Wb/m");
    }
    if name.contains("magnetic_flux_density") {
        return Some("T");
    }
    if name.contains("magnetic_field") {
        return Some("A/m");
    }
    if name.contains("poynting_vector")
        || name.contains("boundary_heat_flux")
        || name.contains("interface_heat_flux")
    {
        return Some("W/m^2");
    }
    if name.contains("power_loss_density")
        || name.contains("joule_power_density")
        || name.contains("joule_heat")
        || name.contains("heat_source")
        || name.contains("energy_storage_rate")
    {
        return Some("W/m^3");
    }
    if name.contains("energy_density") {
        return Some("J/m^3");
    }
    if name.contains("kinetic_energy")
        || name.contains("strain_energy")
        || name.contains("external_work")
        || name.contains("support_work")
        || name.contains("damping_dissipation")
        || name.contains("energy_balance_residual")
    {
        return Some("J");
    }
    if name.contains("modal_mass") {
        return Some("kg");
    }
    if name.contains("modal_stiffness") {
        return Some("N/m");
    }
    if name.contains("wall_shear_stress")
        || name.contains("contact_pressure")
        || name.contains("interface_pressure")
        || name.contains("fluid_pressure")
        || name.contains("stress")
        || name.contains("traction")
        || name.contains("von_mises")
    {
        return Some("Pa");
    }
    if name.contains("reaction_force")
        || name.contains("beam_axial_force")
        || name.contains("beam_shear_force")
        || name.contains("shell_membrane_force")
        || name.contains("shell_transverse_shear")
    {
        return Some("N");
    }
    if name.contains("reaction_moment")
        || name.contains("beam_torsion_moment")
        || name.contains("beam_bending_moment")
        || name.contains("shell_bending_moment")
    {
        return Some("N*m");
    }
    if name.contains("angular_velocity") {
        return Some("rad/s");
    }
    if name.contains("angular_acceleration") {
        return Some("rad/s^2");
    }
    if name.contains("rotation") {
        return Some("rad");
    }
    if name.contains("contact_gap") || name.contains("displacement") {
        return Some("m");
    }
    if name.contains("velocity") {
        return Some("m/s");
    }
    if name.contains("acceleration") {
        return Some("m/s^2");
    }
    if name.contains("strain")
        || name.contains("residual")
        || name.contains("equation_scale")
        || name.contains("load_factor")
        || name.contains("coupling_iteration_count")
        || name.contains("reynolds_number")
        || name.contains("phase")
        || name.contains("orthogonality")
        || name.contains("participation_factor")
        || name.contains("relative_frequency_separation")
    {
        return Some("1");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use ObservationQuantity as Q;

    #[test]
    fn an_authored_field_has_the_unit_of_its_quantity_whatever_its_name() {
        let unit = |quantity, name| {
            field_unit(
                &AnalysisFieldLayout::canonical(quantity, FieldLocation::Element),
                name,
            )
        };
        assert_eq!(
            unit(Q::ElectricDisplacement, "displacement_field"),
            Some("C/m^2")
        );
        assert_eq!(
            unit(Q::Displacement, "temperature_drift.series.maximum"),
            Some("m")
        );
        assert_eq!(unit(Q::ShellMembraneForce, "shown"), Some("N/m"));
    }

    #[test]
    fn a_reduced_output_keeps_the_unit_its_name_states_unless_no_reduction_gives_it() {
        let unit = |quantity, name| {
            field_unit(
                &AnalysisFieldLayout::scalar(quantity, FieldLocation::Global),
                name,
            )
        };
        assert_eq!(unit(Q::Displacement, "mean_displacement"), Some("m"));
        assert_eq!(
            unit(Q::MagneticVectorPotential, "mean_vector_potential"),
            Some("Wb/m")
        );
        // The resultant of a stress over a face is a force, and its moment a moment.
        assert_eq!(unit(Q::Stress, "reaction_force"), Some("N"));
        assert_eq!(unit(Q::Stress, "reaction_moment"), Some("N*m"));
        // The integral of a power density over a body is a power, which the name does not state.
        assert_eq!(unit(Q::JoulePowerDensity, "loss"), None);
        assert_eq!(unit(Q::ElectricDisplacement, "displacement_total"), None);
        assert_eq!(
            unit(Q::StrainEnergy, "structural.total_strain_energy"),
            Some("J")
        );
    }
}
