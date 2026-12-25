//! Which limits on a value sampled at a point have one value to judge.
use super::{AssessmentRule, AuthoredAssessment};
use crate::{
    lower_authored_observations, AnalysisProcedure, AuthoredOutput, IndependentDomain,
    ObservationTarget, PhysicsFamily, ProcedureStep, SeriesReduction,
};

/// Refuses a limit on a point value of a step that gives several values there, one per time,
/// frequency or mode, unless the verdict judges all of them. Judging one of them unnamed could pass
/// a study whose largest value breaks the limit. A series reduction over named samples states which
/// values it judges.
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
/// samples at a point runs. A study that already has an output with a suggested name needs another
/// one; the check refuses a second output of the same name.
fn no_single_value(assessment: &AuthoredAssessment, step: &ProcedureStep) -> Option<String> {
    use AnalysisProcedure::{Impact, ModalExtraction, TransientResponse};
    use PhysicsFamily::{Acoustic, Structural, Thermal};
    const NONE_TO_NAME: &str = "gives several values there, and a limit can't name one of them yet";
    const ONE_FREQUENCY: &str = "gives several values there, and a limit can't name one of them yet; a step with one frequency can be judged";
    let every = match (&step.independent_domain, step.family, step.procedure) {
        (IndependentDomain::Static, ..) => return None,
        (IndependentDomain::FrequencyHertz(values), ..) if values.len() == 1 => return None,
        // The verdict judges the point at every computed time.
        (
            IndependentDomain::TimeSeconds { .. },
            Structural | Thermal,
            TransientResponse | Impact,
        ) if !matches!(assessment.rule, AssessmentRule::Function { .. }) => return None,
        (
            IndependentDomain::TimeSeconds { .. },
            Structural | Thermal,
            TransientResponse | Impact,
        ) => "time",
        (IndependentDomain::FrequencyHertz(_), Acoustic, _) => "frequency",
        (IndependentDomain::FrequencyHertz(_), Structural, _) => return Some(ONE_FREQUENCY.into()),
        (IndependentDomain::Eigenvalue { .. }, Structural, ModalExtraction) => "mode",
        _ => return Some(NONE_TO_NAME.into()),
    };
    let output = &assessment.output_id;
    // The samples take the place of a thermal transient's plain output, which gives the last value.
    let (source, place) = if step.family == Thermal {
        (
            "interpolate(...)".to_owned(),
            format!(" in place of `{output}`"),
        )
    } else {
        (format!("output.{output}"), String::new())
    };
    let limit = limit_on_samples(&assessment.rule, "history", every);
    Some(format!(
        "gives one value there for every {every}. Sample it, `output history = sample({source}, over = {every}, at = [...])`{place}, and {limit}"
    ))
}

/// Where a limit goes when `history` holds one value per sample over `series`.
pub(super) fn limit_on_samples(rule: &AssessmentRule, history: &str, series: &str) -> String {
    let largest = format!("`output largest = max(output.{history}, over = {series})`");
    let smallest = format!("`output smallest = min(output.{history}, over = {series})`");
    match rule {
        AssessmentRule::Maximum { .. } => format!("put the limit on the largest sample, {largest}"),
        AssessmentRule::Minimum { .. } => {
            format!("put the limit on the smallest sample, {smallest}")
        }
        AssessmentRule::Range { .. } => format!(
            "use two limits: the lower one on the smallest sample, {smallest}, and the upper one on the largest, {largest}"
        ),
        AssessmentRule::Function { .. } => format!(
            "give the function the sample its rule needs, the largest, {largest}, or the smallest, {smallest}"
        ),
    }
}

#[cfg(test)]
mod tests;
