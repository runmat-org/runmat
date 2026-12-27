//! Which accuracy evidence each solver provides. The evidence a receipt publishes and the
//! criteria a study's result is marked for both follow this one table.
use runmat_analysis_core::{
    AccuracyCriterion, AccuracyTarget, AccuracyTolerance, AnalysisProcedure, CoupledPhysicsFamily,
    ErrorContributionKind, PhysicsFamily, ProcedureStep, RequiredAccuracyEvidence, SolutionSpace,
};

use super::AccuracySourceKind;

impl AccuracySourceKind {
    /// Whether this solver's numerical receipt measures what `criterion` asks for.
    pub fn provides(self, criterion: &AccuracyCriterion) -> bool {
        use ErrorContributionKind as C;
        use RequiredAccuracyEvidence as E;
        let measured: &[(C, E)] = match self {
            Self::NonlinearSolid => &[
                (C::Nonlinear, E::ResidualBound),
                (C::Algebraic, E::ResidualBound),
            ],
            Self::Thermal => &[
                (C::Nonlinear, E::ResidualBound),
                (C::Algebraic, E::ResidualBound),
                (C::Algebraic, E::ConservationBalance),
            ],
            Self::FluidSteady
            | Self::MaxwellHarmonic
            | Self::Magnetostatic
            | Self::ElectricalStatic
            | Self::AcousticHarmonic => &[
                (C::Algebraic, E::ResidualBound),
                (C::Algebraic, E::ConservationBalance),
            ],
            Self::AcousticResponse | Self::StructuralLinear => &[(C::Algebraic, E::ResidualBound)],
            Self::StructuralModalResponseSpectrum => &[(C::ModalTruncation, E::ConvergenceStudy)],
            Self::StructuralRandomResponse => &[(C::FrequencySampling, E::ConvergenceStudy)],
        };
        let target = match self {
            Self::StructuralModalResponseSpectrum | Self::StructuralRandomResponse => {
                AccuracyTarget::NumericalResult
            }
            _ => AccuracyTarget::GlobalEquilibrium,
        };
        criterion.target == target
            && measured.contains(&(criterion.contribution, criterion.evidence))
    }
}

/// The step's mandatory criteria that its solver has no evidence for, in authored order.
pub fn unavailable_mandatory_criteria(step: &ProcedureStep) -> Vec<&AccuracyCriterion> {
    step.accuracy
        .criteria
        .iter()
        .filter(|criterion| criterion.mandatory && !step_provides(step, criterion))
        .collect()
}

fn step_provides(step: &ProcedureStep, criterion: &AccuracyCriterion) -> bool {
    // Every solver reports dimensionless measures.
    if !matches!(criterion.tolerance, AccuracyTolerance::Relative(_)) {
        return false;
    }
    match accuracy_source_kind(step) {
        Some(kind) => kind.provides(criterion),
        None => solver_check_provides(step, criterion),
    }
}

/// The accuracy source of the step's solver; `None` for a solver that checks its equations
/// itself and publishes no numerical receipt.
fn accuracy_source_kind(step: &ProcedureStep) -> Option<AccuracySourceKind> {
    use AccuracySourceKind as Kind;
    use AnalysisProcedure as P;
    match (step.family, step.procedure) {
        (
            PhysicsFamily::Structural
            | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            procedure,
        ) => match procedure {
            P::Static => Some(Kind::StructuralLinear),
            P::Nonlinear => Some(Kind::NonlinearSolid),
            P::ModalResponseSpectrum => Some(Kind::StructuralModalResponseSpectrum),
            P::RandomResponse => Some(Kind::StructuralRandomResponse),
            _ => None,
        },
        (PhysicsFamily::Thermal, _) => Some(Kind::Thermal),
        (
            PhysicsFamily::Fluid
            | PhysicsFamily::Coupled(
                CoupledPhysicsFamily::ConjugateHeatTransfer
                | CoupledPhysicsFamily::FluidStructureInteraction,
            ),
            _,
        ) => Some(Kind::FluidSteady),
        (PhysicsFamily::Acoustic, P::HarmonicResponse) => Some(Kind::AcousticHarmonic),
        (PhysicsFamily::Acoustic, _) => Some(Kind::AcousticResponse),
        (PhysicsFamily::Electromagnetic, P::HarmonicResponse) => Some(Kind::MaxwellHarmonic),
        // Electrostatic conduction and magnetostatics measure the same two quantities.
        (PhysicsFamily::Electromagnetic, P::Static) => Some(Kind::ElectricalStatic),
        _ => None,
    }
}

/// What a solver without a numerical receipt checks on its own equations. All of them check a
/// relative residual.
fn solver_check_provides(step: &ProcedureStep, criterion: &AccuracyCriterion) -> bool {
    if criterion.target != AccuracyTarget::GlobalEquilibrium
        || criterion.contribution != ErrorContributionKind::Algebraic
    {
        return false;
    }
    match criterion.evidence {
        RequiredAccuracyEvidence::ResidualBound => true,
        RequiredAccuracyEvidence::BackwardErrorBound => matches!(
            step.procedure,
            AnalysisProcedure::ModalExtraction | AnalysisProcedure::PrestressedModalExtraction
        ),
        // A modal-reduced sweep's balance measures modal truncation and is not checked.
        RequiredAccuracyEvidence::ConservationBalance => {
            matches!(
                step.procedure,
                AnalysisProcedure::HarmonicResponse
                    | AnalysisProcedure::PrestressedHarmonicResponse
            ) && step.solution_space == SolutionSpace::Direct
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
