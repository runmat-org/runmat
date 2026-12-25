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

fn transient_advice(rule: AssessmentRule) -> String {
    let reason = reason(&Step::structural_transient("s"), rule).unwrap();
    let start = "gives one value there for every time. Sample it, `output history = sample(output.tip, over = time, at = [...])`, and ";
    reason.strip_prefix(start).expect(&reason).to_owned()
}

/// A point value is judged alone only where the step has one: the end time, the last frequency
/// or a mode the program picks would hide a larger value.
#[test]
fn a_step_with_several_values_at_a_point_asks_which_to_judge() {
    assert_eq!(reason(&Step::structural_static("s"), maximum()), None);
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0]);
    assert_eq!(reason(&harmonic, maximum()), None);
    harmonic.family = PhysicsFamily::Acoustic;
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![100.0, 200.0]);
    let mut drop = Step::structural_transient("s");
    drop.procedure = AnalysisProcedure::Impact;
    for (step, source, place, over) in [
        (drop, "output.tip", "", "time"),
        (Step::structural_transient("s"), "output.tip", "", "time"),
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

#[test]
fn an_upper_limit_goes_on_the_largest_sample() {
    assert_eq!(
        transient_advice(maximum()),
        "put the limit on the largest sample, `output largest = max(output.history, over = time)`"
    );
}

#[test]
fn a_lower_limit_goes_on_the_smallest_sample() {
    assert_eq!(
        transient_advice(AssessmentRule::Minimum { bound: meters(1.0) }),
        "put the limit on the smallest sample, `output smallest = min(output.history, over = time)`"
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
        transient_advice(range),
        "use two limits: the lower one on the smallest sample, `output smallest = min(output.history, over = time)`, and the upper one on the largest, `output largest = max(output.history, over = time)`"
    );
}

/// The check doesn't know which sample a function needs, so it names both.
#[test]
fn a_function_gets_the_sample_its_rule_needs() {
    let function = AssessmentRule::Function {
        function: AssessmentFunctionReference {
            module_path: "verify.m".into(),
            symbol: "verify".into(),
            source_digest: [1; 32],
        },
        parameters: Vec::new(),
    };
    assert_eq!(
        transient_advice(function),
        "give the function the sample its rule needs, the largest, `output largest = max(output.history, over = time)`, or the smallest, `output smallest = min(output.history, over = time)`"
    );
}

/// Where no series of samples at a point runs, the refusal suggests none.
#[test]
fn a_refusal_suggests_only_what_runs() {
    let mut harmonic = Step::structural_harmonic("s");
    harmonic.independent_domain = IndependentDomain::FrequencyHertz(vec![10.0, 20.0]);
    for (step, expected) in [
        (
            Step::thermal_steady("s"),
            "gives no value at a point in this release; assess the maximum over a region",
        ),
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
