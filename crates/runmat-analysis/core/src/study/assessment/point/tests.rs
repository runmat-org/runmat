use super::*;
use crate::ProcedureStep as Step;
use crate::{AssessmentEvidenceRequirement, AssessmentQuantity, AssessmentRule};
use runmat_types::PhysicalDimension;

fn reason_for(step: &Step, minimum: bool) -> Option<String> {
    let bound =
        AssessmentQuantity::try_from_descriptor(PhysicalDimension::LENGTH.into(), 1.0).unwrap();
    let assessment = AuthoredAssessment {
        assessment_id: "limit".into(),
        output_id: "tip".into(),
        rule: if minimum {
            AssessmentRule::Minimum { bound }
        } else {
            AssessmentRule::Maximum { bound }
        },
        evidence: AssessmentEvidenceRequirement::AuthoredSamples,
    };
    no_single_value(&assessment, step)
}

/// A point value is judged alone only where the step has one: the end time, the last frequency
/// or a mode the program picks would hide a larger value.
#[test]
fn a_step_with_several_values_at_a_point_asks_which_to_judge() {
    assert_eq!(reason_for(&Step::structural_static("s"), false), None);
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0]);
    assert_eq!(reason_for(&harmonic, false), None);
    harmonic.family = PhysicsFamily::Acoustic;
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0, 200.0]);
    let mut drop = Step::structural_transient("s");
    drop.procedure = AnalysisProcedure::Impact;
    for (step, source, over) in [
        (drop, "output.tip", "time"),
        (Step::structural_transient("s"), "output.tip", "time"),
        (Step::thermal_transient("s"), "interpolate(...)", "time"),
        (harmonic, "output.tip", "frequency"),
        (Step::structural_modal("s"), "output.tip", "mode"),
    ] {
        for (minimum, reduction) in [(false, "max"), (true, "min")] {
            let reason = reason_for(&step, minimum).unwrap();
            for part in [
                format!("one value there for every {over}"),
                format!("`output history = sample({source}, over = {over}, at = [...])`"),
                format!("`output peak = {reduction}(output.history, over = {over})`"),
            ] {
                assert!(reason.contains(&part), "{part} in {reason}");
            }
        }
    }
}

/// Where no series of samples at a point runs, the refusal suggests none.
#[test]
fn a_refusal_suggests_only_what_runs() {
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![10.0, 20.0]);
    for step in [
        Step::thermal_steady("s"),
        Step::structural_nonlinear("s"),
        harmonic,
    ] {
        let reason = reason_for(&step, false).unwrap();
        assert!(!reason.contains("sample("), "{reason}");
    }
}
