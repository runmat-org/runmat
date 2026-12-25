//! Assessments of a temperature read at a point on a joint with a thermal resistance.
use super::PublishedStudyAssessment;
use runmat_analysis_core::{AssessmentIssue, AssessmentStatus};

/// Withholds the verdict of `assessment` when its value is the temperature of one side of a
/// joint and the other side may break the limit. A limit the shown side breaks stays failed.
pub(super) fn withhold(assessment: &mut PublishedStudyAssessment) {
    let Some(point) = assessment
        .evidence
        .as_ref()
        .and_then(|evidence| evidence.joint_point.as_ref())
    else {
        return;
    };
    let undecided = match assessment.result.status {
        AssessmentStatus::Passed => true,
        AssessmentStatus::Failed => false,
        AssessmentStatus::Indeterminate => {
            assessment.result.issue == Some(AssessmentIssue::FunctionExecutionUnavailable)
        }
    };
    if !undecided {
        return;
    }
    let list = |names: &[String]| {
        let names = names.iter().map(|name| format!("`{name}`"));
        names.collect::<Vec<_>>().join(", ")
    };
    let (shown, other) = (list(&point.shown), list(&point.other));
    assessment.verdict_withheld = Some(format!(
        "No verdict: the output is read on a joint with a thermal resistance and gives the \
         temperature of {shown}; the temperature of {other} there differs and may break the \
         limit. Set the limit on a point just inside each body."
    ));
    assessment.result.status = AssessmentStatus::Indeterminate;
    assessment.result.issue = Some(AssessmentIssue::ComparisonUncertain);
}
