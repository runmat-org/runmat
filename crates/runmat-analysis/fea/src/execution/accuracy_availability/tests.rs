use runmat_analysis_core::{
    ObservationQuantity, RandomExcitationId, ResponseSpectrumId, StructuralRandomResponseSettings,
};

use super::*;
use crate::execution::AccuracySourceKind;

fn criterion(
    target: AccuracyTarget,
    contribution: ErrorContributionKind,
    evidence: RequiredAccuracyEvidence,
) -> AccuracyCriterion {
    AccuracyCriterion {
        criterion_id: "demanded".into(),
        target,
        contribution,
        tolerance: AccuracyTolerance::Relative(0.01),
        evidence,
        mandatory: true,
    }
}

fn step(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    solution_space: SolutionSpace,
) -> ProcedureStep {
    let mut step = ProcedureStep::structural_static("step");
    step.family = family;
    step.procedure = procedure;
    step.solution_space = solution_space;
    step
}

fn unavailable(mut step: ProcedureStep, criterion: AccuracyCriterion) -> bool {
    step.accuracy.criteria = vec![criterion];
    !unavailable_mandatory_criteria(&step).is_empty()
}

/// Every step constructor's own plan asks only for evidence its solver provides.
#[test]
fn every_default_plan_is_provided() {
    use CoupledPhysicsFamily as Coupled;
    let steps = [
        ProcedureStep::structural_static("s"),
        ProcedureStep::structural_preload("s"),
        ProcedureStep::thermomechanical_preload("s", "p", "t"),
        ProcedureStep::structural_modal("s"),
        ProcedureStep::structural_buckling("s", "p", "t"),
        ProcedureStep::structural_prestressed_modal("s", "p", "t"),
        ProcedureStep::structural_modal_response_spectrum(
            "s",
            vec![ResponseSpectrumId("x".into())],
            "p",
            "t",
        ),
        ProcedureStep::structural_random_response(
            "s",
            RandomExcitationId("r".into()),
            StructuralRandomResponseSettings {
                modal_damping_ratio: 0.02,
                minimum_cumulative_mass_ratio: 0.9,
            },
            "p",
            "t",
        ),
        ProcedureStep::structural_transient("s"),
        ProcedureStep::structural_harmonic("s"),
        ProcedureStep::structural_prestressed_harmonic("s", "p", "t"),
        ProcedureStep::structural_modal_transient("s", "p", "t"),
        ProcedureStep::structural_modal_harmonic("s", "p", "t"),
        ProcedureStep::structural_nonlinear("s"),
        ProcedureStep::thermal_transient("s"),
        ProcedureStep::thermal_steady("s"),
        ProcedureStep::fluid_static("s"),
        ProcedureStep::fluid_transient("s"),
        ProcedureStep::acoustic_harmonic("s"),
        ProcedureStep::acoustic_modal("s", 3),
        ProcedureStep::acoustic_transient("s", 1.0, 4),
        ProcedureStep::electromagnetic_harmonic("s"),
        ProcedureStep::electromagnetic_static("s"),
        ProcedureStep::coupled("s", Coupled::Thermomechanical, AnalysisProcedure::Static),
        ProcedureStep::coupled("s", Coupled::Electrothermal, AnalysisProcedure::Static),
        ProcedureStep::coupled(
            "s",
            Coupled::ConjugateHeatTransfer,
            AnalysisProcedure::Static,
        ),
        ProcedureStep::coupled(
            "s",
            Coupled::FluidStructureInteraction,
            AnalysisProcedure::TransientResponse,
        ),
    ];
    // Line parameters and impacts take the same baseline plan as every new step.
    let baseline = [
        step(
            PhysicsFamily::Electromagnetic,
            AnalysisProcedure::LineParameters,
            SolutionSpace::Direct,
        ),
        step(
            PhysicsFamily::Structural,
            AnalysisProcedure::Impact,
            SolutionSpace::Direct,
        ),
    ];
    for step in steps.iter().chain(&baseline) {
        assert!(
            step.accuracy
                .criteria
                .iter()
                .any(|criterion| criterion.mandatory),
            "{:?}/{:?}",
            step.family,
            step.procedure
        );
        assert!(
            unavailable_mandatory_criteria(step).is_empty(),
            "{:?}/{:?}/{:?}",
            step.family,
            step.procedure,
            step.solution_space
        );
    }
}

#[test]
fn a_mesh_error_criterion_is_unavailable_for_every_procedure() {
    for family in [
        PhysicsFamily::Structural,
        PhysicsFamily::Thermal,
        PhysicsFamily::Electromagnetic,
        PhysicsFamily::Acoustic,
        PhysicsFamily::Fluid,
        PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
    ] {
        for procedure in AnalysisProcedure::ALL {
            for evidence in [
                RequiredAccuracyEvidence::APosterioriEstimator,
                RequiredAccuracyEvidence::ConvergenceStudy,
                RequiredAccuracyEvidence::ReferenceComparison,
            ] {
                assert!(unavailable(
                    step(family, procedure, SolutionSpace::Direct),
                    criterion(
                        AccuracyTarget::NumericalResult,
                        ErrorContributionKind::SpatialDiscretization,
                        evidence,
                    ),
                ));
            }
        }
    }
}

#[test]
fn an_optional_criterion_is_never_unavailable() {
    let mut step = ProcedureStep::structural_static("step");
    let mut mesh = criterion(
        AccuracyTarget::NumericalResult,
        ErrorContributionKind::SpatialDiscretization,
        RequiredAccuracyEvidence::ConvergenceStudy,
    );
    mesh.mandatory = false;
    step.accuracy.criteria.push(mesh);
    assert!(unavailable_mandatory_criteria(&step).is_empty());
}

#[test]
fn solvers_that_check_their_own_equations_provide_what_they_check() {
    use AnalysisProcedure as P;
    use RequiredAccuracyEvidence as E;
    let algebraic = |evidence| {
        criterion(
            AccuracyTarget::GlobalEquilibrium,
            ErrorContributionKind::Algebraic,
            evidence,
        )
    };
    // procedure, solution space, backward error, conservation balance
    for (procedure, space, backward, balance) in [
        (P::ModalExtraction, SolutionSpace::Direct, true, false),
        (
            P::PrestressedModalExtraction,
            SolutionSpace::Direct,
            true,
            false,
        ),
        (P::EigenvalueBuckling, SolutionSpace::Direct, false, false),
        (P::TransientResponse, SolutionSpace::Direct, false, false),
        (P::HarmonicResponse, SolutionSpace::Direct, false, true),
        (
            P::HarmonicResponse,
            SolutionSpace::ModalReduced,
            false,
            false,
        ),
        (
            P::PrestressedHarmonicResponse,
            SolutionSpace::Direct,
            false,
            true,
        ),
    ] {
        let step = || step(PhysicsFamily::Structural, procedure, space);
        assert!(!unavailable(step(), algebraic(E::ResidualBound)));
        assert_eq!(
            !unavailable(step(), algebraic(E::BackwardErrorBound)),
            backward,
            "{procedure:?}"
        );
        assert_eq!(
            !unavailable(step(), algebraic(E::ConservationBalance)),
            balance,
            "{procedure:?}/{space:?}"
        );
    }
}

#[test]
fn an_absolute_tolerance_has_no_matching_measure() {
    let mut absolute = criterion(
        AccuracyTarget::GlobalEquilibrium,
        ErrorContributionKind::Algebraic,
        RequiredAccuracyEvidence::ResidualBound,
    );
    absolute.tolerance = AccuracyTolerance::Absolute {
        quantity: ObservationQuantity::ReactionForce,
        canonical_value: 1.0,
    };
    assert!(unavailable(
        ProcedureStep::structural_static("step"),
        absolute
    ));
}

#[test]
fn the_statistical_steps_provide_only_their_whole_result_bound() {
    let truncation = criterion(
        AccuracyTarget::NumericalResult,
        ErrorContributionKind::ModalTruncation,
        RequiredAccuracyEvidence::ConvergenceStudy,
    );
    let residual = criterion(
        AccuracyTarget::GlobalEquilibrium,
        ErrorContributionKind::Algebraic,
        RequiredAccuracyEvidence::ResidualBound,
    );
    assert!(AccuracySourceKind::StructuralModalResponseSpectrum.provides(&truncation));
    assert!(!AccuracySourceKind::StructuralRandomResponse.provides(&truncation));
    assert!(!AccuracySourceKind::StructuralModalResponseSpectrum.provides(&residual));
    assert!(AccuracySourceKind::StructuralLinear.provides(&residual));
}
