use super::*;
use crate::ProcedureStep as Step;
use crate::{AssessmentEvidenceRequirement, AssessmentFunctionReference, AssessmentQuantity};
use runmat_types::PhysicalDimension;

fn meters(value: f64) -> AssessmentQuantity {
    AssessmentQuantity::try_from_descriptor(PhysicalDimension::LENGTH.into(), value).unwrap()
}

fn maximum() -> AssessmentRule {
    AssessmentRule::Maximum { bound: meters(1.0) }
}

fn reason(step: &Step, rule: AssessmentRule) -> Option<String> {
    let assessment = AuthoredAssessment {
        assessment_id: "limit".into(),
        output_id: "tip".into(),
        rule,
        evidence: AssessmentEvidenceRequirement::AuthoredSamples,
    };
    no_single_value(&assessment, step)
}

fn function() -> AssessmentRule {
    AssessmentRule::Function {
        function: AssessmentFunctionReference {
            module_path: "verify.m".into(),
            symbol: "verify".into(),
            source_digest: [1; 32],
        },
        parameters: Vec::new(),
    }
}

fn modal_advice(rule: AssessmentRule) -> String {
    let reason = reason(&Step::structural_modal("s"), rule).unwrap();
    let start = "gives one value there for every mode. Sample it, `output history = sample(output.tip, over = mode, at = [...])`, and ";
    reason.strip_prefix(start).expect(&reason).to_owned()
}

/// A point value is judged alone only where the step has one: the end time, the last frequency
/// or a mode the program picks would hide a larger value.
#[test]
fn a_step_with_several_values_at_a_point_asks_which_to_judge() {
    assert_eq!(reason(&Step::structural_static("s"), maximum()), None);
    assert_eq!(reason(&Step::thermal_steady("s"), maximum()), None);
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0]);
    assert_eq!(reason(&harmonic, maximum()), None);
    harmonic.family = PhysicsFamily::Acoustic;
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0, 200.0]);
    for (step, source, place, over) in [
        (
            Step::thermal_transient("s"),
            "interpolate(...)",
            " in place of `tip`",
            "time",
        ),
        (harmonic, "output.tip", "", "frequency"),
        (Step::structural_modal("s"), "output.tip", "", "mode"),
    ] {
        assert_eq!(
            reason(&step, maximum()).unwrap(),
            format!("gives one value there for every {over}. Sample it, `output history = sample({source}, over = {over}, at = [...])`{place}, and put the limit on the largest sample, `output largest = max(output.history, over = {over})`")
        );
    }
}

/// The verdict judges a point at every computed time of a structural run. A function gets one
/// value, so it still has to be told which.
#[test]
fn a_structural_run_through_time_is_judged_at_every_time() {
    let mut drop = Step::structural_transient("s");
    drop.procedure = AnalysisProcedure::Impact;
    for step in [drop, Step::structural_transient("s")] {
        assert_eq!(reason(&step, maximum()), None);
        let refused = reason(&step, function()).unwrap();
        assert!(
            refused.starts_with("gives one value there for every time."),
            "{refused}"
        );
    }
}

#[test]
fn an_upper_limit_goes_on_the_largest_sample() {
    assert_eq!(
        modal_advice(maximum()),
        "put the limit on the largest sample, `output largest = max(output.history, over = mode)`"
    );
}

#[test]
fn a_lower_limit_goes_on_the_smallest_sample() {
    assert_eq!(
        modal_advice(AssessmentRule::Minimum { bound: meters(1.0) }),
        "put the limit on the smallest sample, `output smallest = min(output.history, over = mode)`"
    );
}

/// One reduction can't hold both limits of a range.
#[test]
fn a_range_becomes_two_limits() {
    let range = AssessmentRule::Range {
        minimum: meters(1.0),
        maximum: meters(2.0),
    };
    assert_eq!(
        modal_advice(range),
        "use two limits: the lower one on the smallest sample, `output smallest = min(output.history, over = mode)`, and the upper one on the largest, `output largest = max(output.history, over = mode)`"
    );
}

/// The check doesn't know which sample a function needs, so it names both.
#[test]
fn a_function_gets_the_sample_its_rule_needs() {
    assert_eq!(
        modal_advice(function()),
        "give the function the sample its rule needs, the largest, `output largest = max(output.history, over = mode)`, or the smallest, `output smallest = min(output.history, over = mode)`"
    );
}

/// Where no series of samples at a point runs, the refusal suggests none.
#[test]
fn a_refusal_suggests_only_what_runs() {
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![10.0, 20.0]);
    for (step, expected) in [
        (
            Step::structural_nonlinear("s"),
            "gives several values there, and a limit can't name one of them yet",
        ),
        (
            harmonic,
            "gives several values there, and a limit can't name one of them yet; a step with one frequency can be judged",
        ),
    ] {
        assert_eq!(reason(&step, maximum()).unwrap(), expected);
    }
}
