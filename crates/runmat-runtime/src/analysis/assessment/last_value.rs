//! Outputs that hold only the last value of a run, which a limit on the run can't be read from.
use runmat_analysis_core::{
    AssessmentRule, AuthoredAssessment, IndependentDomain, LoweredAuthoredObservation,
    ObservationRequest, ProcedureStep, SamplingPolicy,
};

/// Why the assessed output doesn't cover the run, and how to make it: set when a run through
/// time or over several frequencies publishes the output at the last one only. The peak can lie
/// at any other, so a limit on such a value has no verdict. A run at one frequency is covered.
pub(super) fn message(
    definition: &AuthoredAssessment,
    producer: &LoweredAuthoredObservation,
    step: &ProcedureStep,
) -> Option<String> {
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
    last_only.then(|| sentence(definition, last, axis))
}

fn sentence(definition: &AuthoredAssessment, last: &str, axis: &str) -> String {
    let output = &definition.output_id;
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
        "`{output}` is the value at the {last}, so it can't show whether the limit held during \
         the run. Sample it over {axis}, `output history = sample(output.{output}, over = {axis}, \
         at = [...])`, and {limits}."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_analysis_core::AssessmentFunctionReference;

    #[test]
    fn the_sentence_names_the_output_and_the_reduction_each_rule_needs() {
        let (_, _, mut definition) = super::super::tests::fixture();
        assert_eq!(
            sentence(&definition, "end time", "time"),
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
            let sentence = sentence(&definition, "end time", "time");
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
            message(&definition, &producer, &step)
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
