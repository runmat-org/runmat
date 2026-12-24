use crate::FeaRunError;
use runmat_analysis_core::{
    AnalysisModel, AnalysisProcedure, CoupledPhysicsFamily, PhysicsFamily, RestartPolicy,
};

pub(crate) fn require_fixed_structural_nonlinear(model: &AnalysisModel) -> Result<(), FeaRunError> {
    let invalid = |message: &str| Err(FeaRunError::InvalidModel(message.into()));
    let [step] = model.sequence.steps.as_slice() else {
        return invalid("J2 requires one structural or thermomechanical nonlinear authored step");
    };
    if !matches!(
        step.family,
        PhysicsFamily::Structural | PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
    ) || step.procedure != AnalysisProcedure::Nonlinear
    {
        return invalid("J2 requires one structural or thermomechanical nonlinear authored step");
    }
    if step.restart != RestartPolicy::Fresh {
        return invalid("J2 restart requires an admitted equilibrated constitutive-history transition; fresh execution cannot consume a restart request");
    }
    if let Some(rule) = crate::admission::nonlinear_solid_refusal(model, step) {
        return invalid(rule.message);
    }
    if model.excitations.iter().any(|action| {
        !model
            .signals
            .iter()
            .any(|signal| signal.signal_id() == &action.excitation().signal_id)
    }) {
        return invalid("J2 dead load has no physical signal");
    }
    Ok(())
}
