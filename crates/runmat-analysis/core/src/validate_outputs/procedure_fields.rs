//! Which fields of the structural family each structural procedure publishes.
use crate::{AnalysisProcedure, FieldLocation, ObservationQuantity};

/// Fields a response-spectrum step publishes as combined peaks and a random-response step as
/// root mean squares. The solver builds its field declarations from this list, and the checker
/// admits outputs from it, so both change together.
pub const STATISTICAL_STEP_FIELDS: &[(ObservationQuantity, FieldLocation)] = &[
    (ObservationQuantity::Displacement, FieldLocation::Node),
    (ObservationQuantity::Strain, FieldLocation::Element),
    (ObservationQuantity::Stress, FieldLocation::Element),
    (ObservationQuantity::VonMisesStress, FieldLocation::Element),
];

/// Fields an impact step publishes at each of its output times.
pub(super) const IMPACT_STEP_FIELDS: &[(ObservationQuantity, FieldLocation)] = &[
    (ObservationQuantity::Displacement, FieldLocation::Node),
    (ObservationQuantity::Velocity, FieldLocation::Node),
    (ObservationQuantity::Acceleration, FieldLocation::Node),
    (ObservationQuantity::ReactionForce, FieldLocation::Node),
    (ObservationQuantity::Strain, FieldLocation::Element),
    (ObservationQuantity::Stress, FieldLocation::Element),
    (ObservationQuantity::VonMisesStress, FieldLocation::Element),
];

/// Whether a structural step running `procedure` publishes `quantity` at `location`, for a
/// quantity and location the structural family publishes at all.
///
/// The solver's declarations of the statistical and harmonic procedures are built from this
/// rule. The other procedures declare their fields beside their solvers, and a solver test
/// compares every declaration with this rule.
pub fn structural_procedure_publishes(
    procedure: AnalysisProcedure,
    quantity: ObservationQuantity,
    location: FieldLocation,
) -> bool {
    use AnalysisProcedure as P;
    use ObservationQuantity as Q;
    if matches!(procedure, P::ModalResponseSpectrum | P::RandomResponse) {
        return STATISTICAL_STEP_FIELDS.contains(&(quantity, location));
    }
    if procedure == P::Impact {
        return IMPACT_STEP_FIELDS.contains(&(quantity, location));
    }
    match quantity {
        Q::Velocity | Q::Acceleration => procedure == P::TransientResponse,
        Q::ContactGap | Q::ContactPressure => procedure == P::Nonlinear,
        // Quadratic in the response, or a largest amount, so a complex amplitude has no such phasor.
        Q::VonMisesStress | Q::ShellVonMises | Q::BeamNormalStress | Q::StrainEnergy => !matches!(
            procedure,
            P::HarmonicResponse | P::PrestressedHarmonicResponse
        ),
        // Transient steps recover reactions per node.
        Q::ReactionForce | Q::ReactionMoment => {
            location != FieldLocation::Constraint || procedure != P::TransientResponse
        }
        _ => true,
    }
}

/// Whether a structural step running `procedure` publishes `quantity` at any location.
pub(super) fn structural_procedure_produces(
    procedure: AnalysisProcedure,
    quantity: ObservationQuantity,
) -> bool {
    match procedure {
        AnalysisProcedure::ModalResponseSpectrum | AnalysisProcedure::RandomResponse => {
            STATISTICAL_STEP_FIELDS
                .iter()
                .any(|(published, _)| *published == quantity)
        }
        _ => structural_procedure_publishes(procedure, quantity, FieldLocation::Element),
    }
}
