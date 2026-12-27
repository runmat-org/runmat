//! Marks a completed step whose accuracy plan requires evidence its solver has none of.
use runmat_analysis_core::{AccuracyCriterion, ErrorContributionKind, ProcedureStep};

use super::{worst_gate, CompletedRunFacts};
use crate::analysis::{result_policy, QualityGate, QualityReason, QualityReasonCode};

/// Marks the run indeterminate for every mandatory criterion without evidence, in the facts the
/// study reports and in the run record it saves. The run keeps its values. A run without such a
/// criterion is unchanged.
pub(super) fn mark_unavailable_evidence(step: &ProcedureStep, run: &mut CompletedRunFacts) {
    // A run with an accuracy record already carries that record's verdict.
    if run.quality_reasons.iter().any(|reason| {
        matches!(
            reason.code,
            QualityReasonCode::AccuracyEvidenceIndeterminate
                | QualityReasonCode::AccuracyLimitExceeded
        )
    }) {
        return;
    }
    let unavailable = runmat_analysis_fea::execution::unavailable_mandatory_criteria(step);
    if unavailable.is_empty() {
        return;
    }
    run.quality_reasons
        .extend(unavailable.into_iter().map(|criterion| QualityReason {
            code: QualityReasonCode::AccuracyEvidenceIndeterminate,
            detail: unavailable_evidence_message(&step.accuracy.accuracy_plan_id.0, criterion),
        }));
    run.result_quality = worst_gate(run.result_quality, QualityGate::Warn);
    run.numerically_acceptable = false;
    run.run_status =
        result_policy::classify_run_status(run.result_quality, run.numerically_acceptable);
    if let Some(record) = &mut run.standard_persistence {
        record.quality_reasons = run.quality_reasons.clone();
        record.result_quality = run.result_quality;
        record.numerically_acceptable = run.numerically_acceptable;
        record.run_status = run.run_status;
    }
}

fn unavailable_evidence_message(plan_id: &str, criterion: &AccuracyCriterion) -> String {
    use ErrorContributionKind as C;
    const FINER_MESHES: &str = "Compare runs with finer meshes.";
    const MORE_SAMPLES: &str = "Compare runs with more samples.";
    const TRUSTED_RESULT: &str = "Compare with a result you trust.";
    let (error, advice) = match criterion.contribution {
        C::SpatialDiscretization => ("the mesh error", FINER_MESHES),
        C::BoundaryApproximation => ("the error from approximating the boundary", FINER_MESHES),
        C::Recovery => ("the error in recovered stresses and fluxes", FINER_MESHES),
        C::InterfaceProjection | C::FieldTransfer => (
            "the error from transferring fields between meshes",
            FINER_MESHES,
        ),
        C::Temporal => (
            "the time-step error",
            "Compare runs with smaller time steps.",
        ),
        C::FrequencySampling => (
            "the frequency-sampling error",
            "Compare runs with more frequencies.",
        ),
        C::ModalTruncation => (
            "the error from leaving out modes",
            "Compare runs with more modes.",
        ),
        C::Nonlinear => (
            "the error of the nonlinear solve",
            "Compare runs with smaller load steps.",
        ),
        C::ObservationSampling => ("the error from sampling the output", MORE_SAMPLES),
        C::SignalInterpolation => ("the error from interpolating the signal", MORE_SAMPLES),
        C::Algebraic => (
            "the equation-solving error",
            "Ask for a relative residual bound (`residualBound`) instead.",
        ),
        C::GeometryAdmission => ("the geometry error", TRUSTED_RESULT),
        C::Stochastic => ("the statistical error", TRUSTED_RESULT),
        C::Coupling => ("the coupling error", TRUSTED_RESULT),
        C::Precision => ("the rounding error", TRUSTED_RESULT),
        C::ExecutionEquivalence => ("the difference between ways of running", TRUSTED_RESULT),
    };
    format!(
        "RunMat can't prove that {error} is below the limit that `{plan_id}` asks for (`{}`), so the result is marked as indeterminate. {advice}",
        criterion.criterion_id
    )
}

#[cfg(test)]
mod tests;
