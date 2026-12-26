//! Which observation quantities a step's physics family produces, and at which field locations it
//! publishes them.
use super::procedure_fields::{
    structural_procedure_produces, structural_procedure_publishes, IMPACT_STEP_FIELDS,
};
use crate::{
    AnalysisProcedure, CoupledPhysicsFamily, FieldLocation, ObservationQuantity, PhysicsFamily,
    ProcedureStep,
};

pub fn quantity_supported(step: &ProcedureStep, quantity: ObservationQuantity) -> bool {
    family_supports_quantity(step.family, step.procedure, quantity)
}

/// Whether a step of `family` running `procedure` produces `quantity`: the same rule
/// [`quantity_supported`] applies to a lowered step, for a host that knows only the step's
/// physics and procedure (a study being set up, before its `.fea` exists).
pub fn family_supports_quantity(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    quantity: ObservationQuantity,
) -> bool {
    // A `line_parameters` step publishes exactly the line parameters of its cross-section.
    let line = quantity.line_parameter_scope().is_some();
    if procedure == AnalysisProcedure::LineParameters || line {
        return procedure == AnalysisProcedure::LineParameters
            && family == PhysicsFamily::Electromagnetic
            && line;
    }
    if procedure == AnalysisProcedure::Impact {
        return family == PhysicsFamily::Structural && is_impact(quantity);
    }
    (match family {
        PhysicsFamily::Structural => {
            is_structural(quantity) && structural_procedure_produces(procedure, quantity)
        }
        PhysicsFamily::Thermal => is_thermal(quantity),
        PhysicsFamily::Electromagnetic => is_electromagnetic(quantity),
        PhysicsFamily::Acoustic => is_acoustic(quantity),
        PhysicsFamily::Fluid => is_fluid(quantity),
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical) => {
            is_structural(quantity) || is_thermal(quantity)
        }
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal) => {
            is_electromagnetic(quantity) || is_thermal(quantity)
        }
        PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer) => {
            is_fluid(quantity) || is_thermal(quantity)
        }
        PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction) => {
            is_fluid(quantity) || is_structural(quantity)
        }
    }) || is_universal(quantity)
}

/// The von Mises stress a harmonic step can give. It publishes none, because the stress swings
/// through the cycle; the von Mises stress of the real part of the stress is its value at one
/// instant.
pub fn von_mises_at_one_instant(
    step: &ProcedureStep,
    quantity: ObservationQuantity,
) -> Option<String> {
    (quantity == ObservationQuantity::VonMisesStress
        && step.family == PhysicsFamily::Structural
        && matches!(
            step.procedure,
            AnalysisProcedure::HarmonicResponse | AnalysisProcedure::PrestressedHarmonicResponse
        ))
    .then(|| {
        format!(
            "Stress swings through the cycle here: \
             `von_mises(real(analysis.{}.field.element.stress))` gives the von Mises stress at \
             one instant, which may not be the largest of the cycle",
            step.step_id.as_str()
        )
    })
}

/// Why `quantity` can't be requested from `step`: the quantity, the step and the quantities the
/// step does publish, by their source-language names.
pub fn unavailable_quantity_message(step: &ProcedureStep, quantity: ObservationQuantity) -> String {
    let name = crate::SOURCE_QUANTITIES
        .iter()
        .find(|row| row.quantity == quantity)
        .map_or_else(|| format!("{quantity:?}"), |row| row.name.to_owned());
    let mut listed = Vec::new();
    let mut names = Vec::new();
    for row in crate::SOURCE_QUANTITIES {
        if !listed.contains(&row.quantity)
            && quantity_supported(step, row.quantity)
            && published_locations(step.family, row.quantity)
                .into_iter()
                .any(|location| {
                    procedure_publishes_field(step.family, step.procedure, row.quantity, location)
                })
        {
            listed.push(row.quantity);
            names.push(row.name);
        }
    }
    let procedure = crate::procedure_label(step.procedure).replace('_', " ");
    let mut message = format!(
        "`{name}` isn't available from the {procedure} step `{}`",
        step.step_id.as_str()
    );
    if let Some(instead) = von_mises_at_one_instant(step, quantity) {
        message.push_str(&format!(". {instead}"));
    }
    if !names.is_empty() {
        message.push_str(&format!(". Available: {}", names.join(", ")));
    }
    message
}

/// The field locations a step of `family` publishes `quantity` at
/// (`analysis.<step>.field.<location>.<quantity>`), read from the source-name table
/// ([`crate::SOURCE_QUANTITIES`]). A coupled family publishes what its physics
/// publish, plus the rows keyed to the coupled family itself. Empty when the family publishes no field of the quantity. The checker refuses any
/// other location, and Simulation setup offers only these. The relative residual of a whole step
/// (`global`) is a figure of its run record, which no output evaluator reads, so the residual is
/// an output per mode only.
pub fn published_locations(
    family: PhysicsFamily,
    quantity: ObservationQuantity,
) -> Vec<FieldLocation> {
    use PhysicsFamily as F;
    let physics: &[PhysicsFamily] = match family {
        F::Coupled(CoupledPhysicsFamily::Thermomechanical) => &[F::Structural, F::Thermal],
        F::Coupled(CoupledPhysicsFamily::Electrothermal) => &[F::Electromagnetic, F::Thermal],
        F::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer) => &[F::Fluid, F::Thermal],
        F::Coupled(CoupledPhysicsFamily::FluidStructureInteraction) => &[F::Fluid, F::Structural],
        _ => std::slice::from_ref(&family),
    };
    let mut locations = Vec::new();
    for row in crate::SOURCE_QUANTITIES
        .iter()
        .filter(|row| row.quantity == quantity)
    {
        for (owner, published) in row.fields {
            if *owner == family || physics.contains(owner) {
                for location in *published {
                    let run_figure = quantity == ObservationQuantity::Residual
                        && *location == FieldLocation::Global;
                    if !run_figure && !locations.contains(location) {
                        locations.push(*location);
                    }
                }
            }
        }
    }
    locations
}

/// Whether a step of `family` running `procedure` publishes `quantity` at `location`, one of the
/// locations its physics publishes the quantity at ([`published_locations`]).
/// Mode-located outputs (`field.mode.<quantity>`, one value per mode) come only from a structural
/// step that extracts modes, `modal` or `prestressed_modal`, which publishes them as its own run
/// fields. Other structural fields follow [`structural_procedure_publishes`]; the fields of every
/// other family depend on the physics alone.
pub fn procedure_publishes_field(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    quantity: ObservationQuantity,
    location: FieldLocation,
) -> bool {
    if location == FieldLocation::Mode {
        return family == PhysicsFamily::Structural
            && matches!(
                procedure,
                AnalysisProcedure::ModalExtraction | AnalysisProcedure::PrestressedModalExtraction
            );
    }
    family != PhysicsFamily::Structural
        || structural_procedure_publishes(procedure, quantity, location)
}

/// Whether `request` on `step` is a field output that the step publishes as its own run fields:
/// a mode-located field ([`procedure_publishes_field`]), or the pressure mode shapes of an
/// acoustic cavity ([`is_cavity_mode_shape`]). The observation evaluator has nothing to evaluate
/// for it: the modal pipeline writes the per-mode values directly.
pub fn published_as_step_run_field(
    step: &ProcedureStep,
    request: &crate::ObservationRequest,
) -> bool {
    matches!(request, crate::ObservationRequest::Field(spec)
    if spec.source_location == FieldLocation::Mode
        && spec.output_location == FieldLocation::Mode
        && procedure_publishes_field(
            step.family,
            step.procedure,
            spec.quantity,
            FieldLocation::Mode,
        ))
        || (step.family == PhysicsFamily::Acoustic
            && step.procedure == AnalysisProcedure::ModalExtraction
            && is_cavity_mode_shape(request))
}

/// Whether the observation evaluator has anything to evaluate for `step`: an output the step does
/// not publish as its own run fields ([`published_as_step_run_field`]).
pub fn evaluates_observations(step: &ProcedureStep) -> bool {
    !step
        .observations
        .iter()
        .all(|request| published_as_step_run_field(step, request))
}

/// Whether `request` asks for the whole nodal pressure field, which an acoustic `modal` step
/// publishes as one mode shape per mode.
pub fn is_cavity_mode_shape(request: &crate::ObservationRequest) -> bool {
    use crate::{
        ComplexRepresentation, ExcitationTarget, ObservationComponent, ObservationTarget,
        RecoveryPolicy, SamplingPolicy,
    };
    matches!(request, crate::ObservationRequest::Field(spec)
    if spec.quantity == ObservationQuantity::AcousticPressure
        && spec.source_location == FieldLocation::Node
        && spec.output_location == FieldLocation::Node
        && spec.recovery == RecoveryPolicy::Native
        && spec.component == ObservationComponent::All
        && spec.complex_representation == ComplexRepresentation::Real
        && spec.sampling == SamplingPolicy::Final
        && spec.reduction.is_none()
        && matches!(
            spec.target,
            ObservationTarget::WholeModel
                | ObservationTarget::Spatial(ExcitationTarget::WholeModel)
        ))
}

fn is_structural(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::Displacement
            | ObservationQuantity::Rotation
            | ObservationQuantity::Velocity
            | ObservationQuantity::Acceleration
            | ObservationQuantity::Strain
            | ObservationQuantity::Stress
            | ObservationQuantity::VonMisesStress
            | ObservationQuantity::ReactionForce
            | ObservationQuantity::ReactionMoment
            | ObservationQuantity::StrainEnergy
            | ObservationQuantity::BeamAxialForce
            | ObservationQuantity::BeamShearForce
            | ObservationQuantity::BeamTorsionMoment
            | ObservationQuantity::BeamBendingMoment
            | ObservationQuantity::BeamBendingStress
            | ObservationQuantity::BeamTorsionStress
            | ObservationQuantity::BeamNormalStress
            | ObservationQuantity::ShellMembraneForce
            | ObservationQuantity::ShellBendingMoment
            | ObservationQuantity::ShellTransverseShear
            | ObservationQuantity::ShellVonMises
            | ObservationQuantity::ContactGap
            | ObservationQuantity::ContactPressure
            | ObservationQuantity::ModalFrequency
            | ObservationQuantity::ModalParticipation
            | ObservationQuantity::Eigenvalue
            | ObservationQuantity::BackwardError
    )
}

/// What an impact step publishes: motion, stress and strain of the solids, and the forces of the
/// floor and the supports as reactions.
fn is_impact(quantity: ObservationQuantity) -> bool {
    IMPACT_STEP_FIELDS
        .iter()
        .any(|(published, _)| *published == quantity)
}

fn is_thermal(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::Temperature
            | ObservationQuantity::TemperatureGradient
            | ObservationQuantity::HeatFlux
            | ObservationQuantity::HeatRate
            | ObservationQuantity::ThermalEnergyStorageRateDensity
    )
}

fn is_electromagnetic(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::ElectricPotential
            | ObservationQuantity::ElectricField
            | ObservationQuantity::ElectricDisplacement
            | ObservationQuantity::ElectricEnergyDensity
            | ObservationQuantity::JoulePowerDensity
            | ObservationQuantity::ElectricCurrent
            | ObservationQuantity::ElectricCurrentDensity
            | ObservationQuantity::ElectricCharge
            | ObservationQuantity::ElectricEdgeCirculation
            | ObservationQuantity::MagneticEdgeCirculation
            | ObservationQuantity::MagneticVectorPotential
            | ObservationQuantity::MagneticFluxDensity
            | ObservationQuantity::MagneticFieldIntensity
            | ObservationQuantity::HeatRate
    )
}

fn is_acoustic(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::AcousticPressure
            | ObservationQuantity::AcousticParticleVelocity
            | ObservationQuantity::AcousticIntensity
            | ObservationQuantity::AcousticPortIntensity
            | ObservationQuantity::SoundPressureLevel
            | ObservationQuantity::TransmissionLoss
    )
}

fn is_fluid(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::FluidPressure
            | ObservationQuantity::FluidVelocity
            | ObservationQuantity::Vorticity
            | ObservationQuantity::MassFlowRate
            | ObservationQuantity::VolumeFlowRate
            | ObservationQuantity::WallShearStress
            | ObservationQuantity::HeatRate
    )
}

fn is_universal(quantity: ObservationQuantity) -> bool {
    matches!(
        quantity,
        ObservationQuantity::Residual
            | ObservationQuantity::Balance
            | ObservationQuantity::ConstraintViolation
    )
}

#[cfg(test)]
mod tests {
    use crate::{AnalysisProcedure, ObservationQuantity, ProcedureStep};

    use super::{published_locations, quantity_supported, unavailable_quantity_message};

    #[test]
    fn an_unavailable_quantity_is_refused_naming_the_step_and_what_it_publishes() {
        let step = ProcedureStep::structural_modal("modes");
        let message = unavailable_quantity_message(&step, ObservationQuantity::Velocity);
        assert!(
            message.starts_with(
                "`velocity` isn't available from the modal step `modes`. Available: \
                 displacement, rotation, strain, stress, von_mises_stress, reaction_force"
            ),
            "{message}"
        );
        let (_, available) = message.split_once("Available: ").unwrap();
        for name in available.split(", ") {
            let quantity = ObservationQuantity::from_source_name(name).unwrap();
            assert!(quantity_supported(&step, quantity), "{name}");
        }
        for name in ["velocity", "contact_pressure", "temperature"] {
            assert!(!available.split(", ").any(|listed| listed == name));
        }
    }

    #[test]
    fn a_harmonic_step_names_the_von_mises_stress_it_can_give() {
        let advice = "Stress swings through the cycle here: \
             `von_mises(real(analysis.response.field.element.stress))` gives the von Mises \
             stress at one instant, which may not be the largest of the cycle. Available: ";
        let mut step = ProcedureStep::structural_modal("response");
        for procedure in [
            AnalysisProcedure::HarmonicResponse,
            AnalysisProcedure::PrestressedHarmonicResponse,
        ] {
            step.procedure = procedure;
            let message = unavailable_quantity_message(&step, ObservationQuantity::VonMisesStress);
            assert!(message.contains(advice), "{message}");
            let other = unavailable_quantity_message(&step, ObservationQuantity::StrainEnergy);
            assert!(!other.contains("von_mises("), "{other}");
        }
    }

    #[test]
    fn published_locations_follow_the_family() {
        use crate::{
            CoupledPhysicsFamily as C, FieldLocation as L, ObservationQuantity as Q,
            PhysicsFamily as F,
        };
        assert_eq!(
            published_locations(F::Structural, Q::Displacement),
            [L::Node]
        );
        assert_eq!(
            published_locations(F::Structural, Q::VonMisesStress),
            [L::Element, L::Node]
        );
        assert_eq!(
            published_locations(F::Fluid, Q::FluidVelocity),
            [L::Node, L::Cell]
        );
        assert!(published_locations(F::Thermal, Q::Displacement).is_empty());
        let coupled = F::Coupled(C::Thermomechanical);
        assert_eq!(
            published_locations(coupled, Q::Temperature),
            [L::Node, L::Element, L::IntegrationPoint]
        );
        assert_eq!(published_locations(F::Thermal, Q::Temperature), [L::Node]);
        assert_eq!(
            published_locations(F::Coupled(C::Electrothermal), Q::Temperature),
            [L::Node]
        );
        assert_eq!(published_locations(coupled, Q::Displacement), [L::Node]);
        assert!(published_locations(F::Structural, Q::HeatRate).is_empty());
    }

    #[test]
    fn a_largest_beam_stress_has_no_harmonic_amplitude() {
        use super::procedure_publishes_field;
        use crate::{
            AnalysisProcedure, FieldLocation::Element, ObservationQuantity as Q, PhysicsFamily,
        };
        for (procedure, publishes) in [
            (AnalysisProcedure::Static, true),
            (AnalysisProcedure::ModalExtraction, true),
            (AnalysisProcedure::TransientResponse, true),
            (AnalysisProcedure::HarmonicResponse, false),
            (AnalysisProcedure::PrestressedHarmonicResponse, false),
        ] {
            let family = PhysicsFamily::Structural;
            for quantity in [Q::BeamNormalStress, Q::ShellVonMises] {
                assert_eq!(
                    procedure_publishes_field(family, procedure, quantity, Element),
                    publishes
                );
            }
            assert!(procedure_publishes_field(
                family,
                procedure,
                Q::BeamBendingStress,
                Element
            ));
        }
    }

    #[test]
    fn quantity_support_follows_physics_family() {
        let structural = ProcedureStep::structural_static("structural");
        assert!(quantity_supported(&structural, ObservationQuantity::Stress));
        for quantity in [
            ObservationQuantity::VonMisesStress,
            ObservationQuantity::BeamAxialForce,
            ObservationQuantity::BeamShearForce,
            ObservationQuantity::BeamTorsionMoment,
            ObservationQuantity::BeamBendingMoment,
            ObservationQuantity::BeamBendingStress,
            ObservationQuantity::BeamTorsionStress,
            ObservationQuantity::BeamNormalStress,
            ObservationQuantity::ShellMembraneForce,
            ObservationQuantity::ShellBendingMoment,
            ObservationQuantity::ShellTransverseShear,
            ObservationQuantity::ShellVonMises,
        ] {
            assert!(quantity_supported(&structural, quantity));
        }
        assert!(!quantity_supported(
            &structural,
            ObservationQuantity::Temperature
        ));
        assert!(quantity_supported(
            &structural,
            ObservationQuantity::Residual
        ));

        let thermal = ProcedureStep::thermal_transient("thermal");
        assert!(quantity_supported(&thermal, ObservationQuantity::HeatFlux));
        assert!(quantity_supported(
            &thermal,
            ObservationQuantity::ThermalEnergyStorageRateDensity
        ));
        assert!(!quantity_supported(
            &structural,
            ObservationQuantity::ThermalEnergyStorageRateDensity
        ));
        for family in [
            crate::PhysicsFamily::Electromagnetic,
            crate::PhysicsFamily::Acoustic,
            crate::PhysicsFamily::Fluid,
            crate::PhysicsFamily::Coupled(crate::CoupledPhysicsFamily::FluidStructureInteraction),
        ] {
            let mut nonthermal = structural.clone();
            nonthermal.family = family;
            assert!(!quantity_supported(
                &nonthermal,
                ObservationQuantity::ThermalEnergyStorageRateDensity
            ));
        }
        assert!(!quantity_supported(
            &thermal,
            ObservationQuantity::Displacement
        ));
    }
}
