//! Outputs that hold only the last value of a run, which a limit on the run can't be read from.
use runmat_analysis_core::{
    evaluate_assessment, AssessmentMeasurement, AssessmentResult, AssessmentRule, AssessmentStatus,
    AuthoredAssessment, IndependentDomain, LoweredAuthoredObservation, ObservationRequest,
    ProcedureStep, SamplingPolicy,
};

/// A run through time or over several frequencies whose output is published at the last one only.
/// The peak can lie at any other, so such a value can break a limit but not show that it held.
#[derive(Clone, Copy)]
pub(super) struct LastValue {
    last: &'static str,
    axis: &'static str,
}

/// Set when the assessed output is only the last value of its run. A run at one frequency is
/// covered by its value.
pub(super) fn of(producer: &LoweredAuthoredObservation, step: &ProcedureStep) -> Option<LastValue> {
    let last_only = !matches!(producer.request, ObservationRequest::History(_))
        && producer
            .request
            .spec()
            .is_some_and(|spec| spec.sampling == SamplingPolicy::Final);
    let (last, axis) = match &step.independent_domain {
        IndependentDomain::TimeSeconds { .. } => ("end time", "time"),
        IndependentDomain::FrequencyHertz(values) if values.len() > 1 => {
            ("last frequency", "frequency")
        }
        _ => return None,
    };
    last_only.then_some(LastValue { last, axis })
}

/// The verdict on the last value of a run. Beyond a bound it breaks the limit whatever the rest of
/// the run holds: a failure. Any other last value leaves the limit open.
pub(super) fn evaluate(
    definition: &AuthoredAssessment,
    mut measurement: Option<AssessmentMeasurement>,
) -> AssessmentResult {
    let result = evaluate_assessment(definition, measurement);
    if result.status == AssessmentStatus::Failed {
        return result;
    }
    if let Some(measurement) = &mut measurement {
        measurement.complete = false;
    }
    evaluate_assessment(definition, measurement)
}

/// What the last value says about the limit, `broken` or open, and how to cover the run. When the
/// saved run should have been judged but couldn't be, `unreadable` says why instead.
pub(super) fn sentence(
    definition: &AuthoredAssessment,
    LastValue { last, axis }: LastValue,
    broken: bool,
    unreadable: Option<&str>,
) -> String {
    let output = &definition.output_id;
    let verdict = if broken {
        "and it breaks the limit; the rest of the run can be further beyond it"
    } else {
        "so it can't show whether the limit held during the run"
    };
    if let Some(reason) = unreadable {
        return format!(
            "`{output}` is the value at the {last}, {verdict}. The rest of the run couldn't be \
             judged: {reason}."
        );
    }
    let smallest = format!("`output smallest = min(output.history, over = {axis})`");
    let largest = format!("`output largest = max(output.history, over = {axis})`");
    let limits = match definition.rule {
        AssessmentRule::Maximum { .. } => format!("put the limit on the largest sample, {largest}"),
        AssessmentRule::Minimum { .. } => {
            format!("put the limit on the smallest sample, {smallest}")
        }
        AssessmentRule::Range { .. } => format!(
            "set two limits: the lower one on the smallest sample, {smallest}, and the upper one \
             on the largest, {largest}"
        ),
        AssessmentRule::Function { .. } => format!(
            "give the function the sample its rule needs, the largest, {largest}, or the \
             smallest, {smallest}"
        ),
    };
    format!(
        "`{output}` is the value at the {last}, {verdict}. Sample it over {axis}, `output history = sample(output.{output}, over = {axis}, \
         at = [...])`, and {limits}."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_analysis_core::{AssessmentFunctionReference, AssessmentIssue, AssessmentQuantity};

    const END: LastValue = LastValue {
        last: "end time",
        axis: "time",
    };

    #[test]
    fn a_last_value_beyond_the_limit_fails_it_and_one_within_leaves_it_open() {
        let (_, _, mut definition) = super::super::tests::fixture();
        let AssessmentRule::Maximum { bound } = definition.rule else {
            unreachable!()
        };
        let limit = bound.canonical_value();
        let at = |value: f64| AssessmentQuantity::try_from_descriptor(bound.descriptor(), value);
        let measurement = |value: f64| AssessmentMeasurement {
            value,
            dimension: Some(bound.descriptor()),
            complete: true,
            numerically_acceptable: true,
            absolute_error_bound: None,
        };
        let verdict = |definition: &AuthoredAssessment, value: f64| {
            let result = evaluate(definition, Some(measurement(value)));
            (result.status, result.issue)
        };
        let failed = (AssessmentStatus::Failed, None);
        let open = (
            AssessmentStatus::Indeterminate,
            Some(AssessmentIssue::IncompleteOutput),
        );
        // The bound itself is within the limit, as for every other assessed value.
        for (value, expected) in [(0.5, open), (1.0, open), (1.001, failed)] {
            assert_eq!(verdict(&definition, value * limit), expected, "{value}");
        }
        definition.rule = AssessmentRule::Minimum { bound };
        for (value, expected) in [(0.999, failed), (1.0, open), (2.0, open)] {
            assert_eq!(verdict(&definition, value * limit), expected, "{value}");
        }
        definition.rule = AssessmentRule::Range {
            minimum: bound,
            maximum: at(3.0 * limit).unwrap(),
        };
        for (value, expected) in [(0.5, failed), (1.0, open), (3.0, open), (4.0, failed)] {
            assert_eq!(verdict(&definition, value * limit), expected, "{value}");
        }
        // Without a usable value there is no verdict, not even a failure.
        definition.rule = AssessmentRule::Maximum { bound };
        assert_eq!(
            evaluate(&definition, None).status,
            AssessmentStatus::Indeterminate
        );
        let mut unusable = measurement(2.0 * limit);
        unusable.numerically_acceptable = false;
        assert_eq!(
            evaluate(&definition, Some(unusable)).status,
            AssessmentStatus::Indeterminate
        );
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // A quantity that isn't finite can be refused before it reaches the comparison.
            if let Ok(quantity) = at(value) {
                let mut unusable = measurement(limit);
                unusable.quantity = quantity;
                assert_eq!(
                    evaluate(&definition, Some(unusable)).status,
                    AssessmentStatus::Indeterminate,
                    "{value}"
                );
            }
        }
    }

    #[test]
    fn a_broken_limit_names_the_value_it_was_broken_by() {
        let (_, _, definition) = super::super::tests::fixture();
        assert_eq!(
            sentence(&definition, END, true, None),
            "`peak` is the value at the end time, and it breaks the limit; the rest of the run \
             can be further beyond it. Sample it over time, `output history = sample(output.peak, \
             over = time, at = [...])`, and put the limit on the largest sample, \
             `output largest = max(output.history, over = time)`."
        );
    }

    #[test]
    fn the_sentence_names_the_output_and_the_reduction_each_rule_needs() {
        let (_, _, mut definition) = super::super::tests::fixture();
        assert_eq!(
            sentence(&definition, END, false, None),
            "`peak` is the value at the end time, so it can't show whether the limit held during \
             the run. Sample it over time, `output history = sample(output.peak, over = time, \
             at = [...])`, and put the limit on the largest sample, \
             `output largest = max(output.history, over = time)`."
        );
        let AssessmentRule::Maximum { bound } = definition.rule else {
            unreachable!()
        };
        for (rule, advice) in [
            (
                AssessmentRule::Minimum { bound },
                "put the limit on the smallest sample, `output smallest = min(output.history, \
                 over = time)`.",
            ),
            (
                AssessmentRule::Range {
                    minimum: bound,
                    maximum: bound,
                },
                "set two limits: the lower one on the smallest sample, `output smallest = \
                 min(output.history, over = time)`, and the upper one on the largest, `output \
                 largest = max(output.history, over = time)`.",
            ),
            (
                AssessmentRule::Function {
                    function: AssessmentFunctionReference {
                        module_path: "verify.m".into(),
                        symbol: "verify".into(),
                        source_digest: [1; 32],
                    },
                    parameters: Vec::new(),
                },
                "give the function the sample its rule needs, the largest, `output largest = \
                 max(output.history, over = time)`, or the smallest, `output smallest = \
                 min(output.history, over = time)`.",
            ),
        ] {
            definition.rule = rule;
            let sentence = sentence(&definition, END, false, None);
            assert!(sentence.ends_with(advice), "{sentence}");
        }
    }

    #[test]
    fn only_a_run_with_more_than_its_last_value_leaves_a_limit_open() {
        let (compiled, _, definition) = super::super::tests::fixture();
        let producer = runmat_analysis_core::lower_authored_observations(
            &compiled.outputs,
            &compiled.model.sequence.steps,
        )
        .unwrap()
        .remove(0);
        let last = |domain: IndependentDomain| {
            let mut step = compiled.model.sequence.steps[0].clone();
            step.independent_domain = domain;
            of(&producer, &step).map(|last| sentence(&definition, last, false, None))
        };
        let time = IndependentDomain::TimeSeconds {
            origin: 0.0,
            start: 0.0,
            end: 1.0,
            interval_count: 10,
        };
        assert!(last(time).unwrap().contains("the value at the end time"));
        assert!(last(IndependentDomain::FrequencyHertz(vec![20.0, 40.0]))
            .unwrap()
            .contains("the value at the last frequency"));
        assert_eq!(last(IndependentDomain::FrequencyHertz(vec![20.0])), None);
        assert_eq!(last(IndependentDomain::Static), None);
    }
}
