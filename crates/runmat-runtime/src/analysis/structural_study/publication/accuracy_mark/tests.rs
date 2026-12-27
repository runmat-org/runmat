use runmat_analysis_core::{AccuracyTarget, AccuracyTolerance, RequiredAccuracyEvidence};

use super::*;

fn criterion(contribution: ErrorContributionKind) -> AccuracyCriterion {
    AccuracyCriterion {
        criterion_id: "mesh".into(),
        target: AccuracyTarget::NumericalResult,
        contribution,
        tolerance: AccuracyTolerance::Relative(0.01),
        evidence: RequiredAccuracyEvidence::ConvergenceStudy,
        mandatory: true,
    }
}

#[test]
fn the_message_names_the_plan_the_criterion_and_what_to_do() {
    assert_eq!(
        unavailable_evidence_message(
            "demand",
            &criterion(ErrorContributionKind::SpatialDiscretization)
        ),
        "RunMat can't prove that the mesh error is below the limit that `demand` asks for \
         (`mesh`), so the result is marked as indeterminate. Compare runs with finer meshes."
    );
    assert_eq!(
        unavailable_evidence_message("demand", &criterion(ErrorContributionKind::Temporal)),
        "RunMat can't prove that the time-step error is below the limit that `demand` asks for \
         (`mesh`), so the result is marked as indeterminate. Compare runs with smaller time steps."
    );
}
