//! Which limits on a value sampled at a point have one value to judge.
use super::AuthoredAssessment;
use crate::{
    lower_authored_observations, AnalysisProcedure, AuthoredOutput, IndependentDomain,
    ObservationTarget, PhysicsFamily, ProcedureStep, SeriesReduction,
};

/// Refuses a limit on a point value of a step that gives several values there, one per time,
/// frequency or mode, or none. Judging one of them unnamed could pass a study whose largest value
/// breaks the limit. A series reduction over named samples states which values it judges.
pub(crate) fn validate_point_assessments(
    assessments: &[AuthoredAssessment],
    outputs: &[AuthoredOutput],
    steps: &[ProcedureStep],
) -> Result<(), String> {
    if assessments.is_empty() {
        return Ok(());
    }
    let observations = lower_authored_observations(outputs, steps).map_err(|e| e.to_string())?;
    for assessment in assessments {
        let output = &assessment.output_id;
        let Some(observation) = observations
            .iter()
            .find(|observation| observation.request.observation_id().0 == *output)
        else {
            continue;
        };
        let Some(spec) = observation.request.spec() else {
            continue;
        };
        let reduced_over_samples = spec
            .reduction
            .as_ref()
            .is_some_and(|reduction| reduction.series != SeriesReduction::None);
        if reduced_over_samples || !matches!(spec.target, ObservationTarget::Point { .. }) {
            continue;
        }
        let Some(step) = steps
            .iter()
            .find(|step| step.step_id == observation.step_id)
        else {
            continue;
        };
        if let Some(reason) = no_single_value(assessment, step) {
            return Err(format!(
                "assessment `{}` judges `{output}`, a value at a point, but step `{}` {reason}",
                assessment.assessment_id, step.step_id.0
            ));
        }
    }
    Ok(())
}

/// Why `step` has no single value at a point, and what to write instead where a series of
/// samples at a point runs.
fn no_single_value(assessment: &AuthoredAssessment, step: &ProcedureStep) -> Option<String> {
    use AnalysisProcedure::{Impact, ModalExtraction, TransientResponse};
    use PhysicsFamily::{Acoustic, Structural, Thermal};
    const NONE_IN_STEADY: &str =
        "gives no value at a point in this release; assess the maximum over a region";
    const NONE_TO_NAME: &str =
        "gives several values there, and a limit can't name one of them in this release";
    let every = match (&step.independent_domain, step.family, step.procedure) {
        (IndependentDomain::Static, Thermal, _) => return Some(NONE_IN_STEADY.into()),
        (IndependentDomain::Static, ..) => return None,
        (IndependentDomain::FrequencyHertz(values), ..) if values.len() == 1 => return None,
        (
            IndependentDomain::TimeSeconds { .. },
            Structural | Thermal,
            TransientResponse | Impact,
        ) => "time",
        (IndependentDomain::FrequencyHertz(_), Acoustic, _) => "frequency",
        (IndependentDomain::Eigenvalue { .. }, Structural, ModalExtraction) => "mode",
        _ => return Some(NONE_TO_NAME.into()),
    };
    let output = &assessment.output_id;
    // A thermal transient publishes a point only as samples, so the plain output has to go.
    let (source, place) = if step.family == Thermal {
        (
            "interpolate(...)".to_owned(),
            format!(" in place of `{output}`"),
        )
    } else {
        (format!("output.{output}"), String::new())
    };
    let (word, reduction) = match assessment.rule.bounds() {
        (Some(_), None) => ("smallest", "min"),
        _ => ("largest", "max"),
    };
    Some(format!(
        "gives one value there for every {every}. Sample it, `output history = sample({source}, over = {every}, at = [...])`{place}, and put the limit on the {word} sample, `output peak = {reduction}(output.history, over = {every})`"
    ))
}

#[cfg(test)]
mod tests;
