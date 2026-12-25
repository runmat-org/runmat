//! The structural procedure sequences one study runs, decided on the authored sequence alone.
//! Admission, study planning and the validation of prepared workloads all read this decision.
use runmat_analysis_core::{
    validate_analysis_sequence, AnalysisProcedure, AnalysisSequence, CoupledPhysicsFamily,
    PhysicsFamily, ProcedureStep, SolutionSpace, StateKind, StateSource, StateUse,
};

/// What one step of a structural study solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructuralStepKind {
    Thermal,
    Linear,
    ModalExtraction,
    ModalTransient,
    ModalFrequency,
    ModalResponseSpectrum,
    RandomResponse,
    PrestressedModal,
    Buckling,
    PrestressedFrequencyDirect,
    PrestressedFrequencyModal,
}

impl StructuralStepKind {
    /// `None` for a step that takes part in no sequence, such as a direct transient.
    pub(crate) fn of(step: &ProcedureStep) -> Option<Self> {
        if step.family == PhysicsFamily::Thermal {
            return Some(Self::Thermal);
        }
        Some(match (step.procedure, step.solution_space) {
            (AnalysisProcedure::Static, SolutionSpace::Direct) => Self::Linear,
            (AnalysisProcedure::ModalExtraction, SolutionSpace::Direct) => Self::ModalExtraction,
            (AnalysisProcedure::PrestressedModalExtraction, SolutionSpace::Direct) => {
                Self::PrestressedModal
            }
            (AnalysisProcedure::TransientResponse, SolutionSpace::ModalReduced) => {
                Self::ModalTransient
            }
            (AnalysisProcedure::HarmonicResponse, SolutionSpace::ModalReduced) => {
                Self::ModalFrequency
            }
            (AnalysisProcedure::ModalResponseSpectrum, SolutionSpace::ModalReduced) => {
                Self::ModalResponseSpectrum
            }
            (AnalysisProcedure::RandomResponse, SolutionSpace::ModalReduced) => {
                Self::RandomResponse
            }
            (AnalysisProcedure::EigenvalueBuckling, SolutionSpace::Direct) => Self::Buckling,
            (AnalysisProcedure::PrestressedHarmonicResponse, SolutionSpace::Direct) => {
                Self::PrestressedFrequencyDirect
            }
            (AnalysisProcedure::PrestressedHarmonicResponse, SolutionSpace::ModalReduced) => {
                Self::PrestressedFrequencyModal
            }
            _ => return None,
        })
    }

    /// A response solved on a set of modes.
    pub(crate) fn reads_modes(self) -> bool {
        matches!(
            self,
            Self::ModalTransient
                | Self::ModalFrequency
                | Self::ModalResponseSpectrum
                | Self::RandomResponse
        )
    }
}

/// How a structural study is solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructuralStudyShape {
    /// Any number of linear static steps.
    LinearSequence,
    DirectTransient,
    DirectFrequency,
    Modal,
    /// Steps that hand a state from one to the next.
    Chain,
}

impl StructuralStudyShape {
    /// `None` when no solver runs the sequence.
    pub(crate) fn of(sequence: &AnalysisSequence) -> Option<Self> {
        if sequence.steps.iter().all(is_linear_static_step) {
            return Some(Self::LinearSequence);
        }
        if let [step] = sequence.steps.as_slice() {
            match (step.procedure, step.solution_space) {
                (AnalysisProcedure::TransientResponse, SolutionSpace::Direct) => {
                    return Some(Self::DirectTransient)
                }
                (AnalysisProcedure::HarmonicResponse, SolutionSpace::Direct) => {
                    return Some(Self::DirectFrequency)
                }
                (AnalysisProcedure::ModalExtraction, _) => return Some(Self::Modal),
                _ => {}
            }
        }
        let validated = validate_analysis_sequence(sequence).ok()?;
        let ordered = validated
            .topological_order()
            .iter()
            .map(|id| sequence.steps.iter().find(|step| step.step_id == *id))
            .collect::<Option<Vec<_>>>()?;
        validate_chain(sequence, &ordered)
            .is_ok()
            .then_some(Self::Chain)
    }
}

/// Linear static structural steps, including thermal stress from a prescribed temperature
/// field (a thermomechanical static step that consumes no solved thermal state).
pub(crate) fn is_linear_static_step(step: &ProcedureStep) -> bool {
    let prescribed_thermal_stress = step.family
        == PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical)
        && step.state_inputs.is_empty();
    (step.family == PhysicsFamily::Structural || prescribed_thermal_stress)
        && step.procedure == AnalysisProcedure::Static
        && step.solution_space == SolutionSpace::Direct
}

/// Accepts the structural procedures that follow an optional thermal producer, in solve order.
///
/// A thermal producer may feed a terminal preload: `thermal steady` followed by
/// `thermomechanical preload` with no consumer is a one-way thermal stress study. Without a
/// thermal producer a lone static step is a linear sequence, which is not a chain.
pub(super) fn validate_chain(
    sequence: &AnalysisSequence,
    ordered: &[&ProcedureStep],
) -> Result<(), &'static str> {
    use StructuralStepKind as Kind;
    let unsupported =
        "heterogeneous structural execution does not support this authored procedure chain";
    let kinds = ordered
        .iter()
        .map(|step| Kind::of(step))
        .collect::<Option<Vec<_>>>()
        .ok_or(unsupported)?;
    let (thermal_prefix, mechanical) = match kinds.as_slice() {
        [Kind::Thermal, Kind::Linear, ..] => {
            validate_thermal_prefix(sequence, ordered[0], ordered[1])?;
            (true, &kinds[1..])
        }
        kinds => (false, kinds),
    };
    let supported = match mechanical {
        [Kind::Linear] => thermal_prefix,
        [Kind::ModalExtraction, response] => response.reads_modes(),
        [Kind::Linear, Kind::Buckling | Kind::PrestressedModal | Kind::PrestressedFrequencyDirect]
        | [Kind::Linear, Kind::PrestressedModal, Kind::PrestressedFrequencyModal] => true,
        _ => false,
    };
    supported.then_some(()).ok_or(unsupported)
}

/// The thermal producer feeds the preload that follows it and nothing else.
fn validate_thermal_prefix(
    sequence: &AnalysisSequence,
    thermal: &ProcedureStep,
    preload: &ProcedureStep,
) -> Result<(), &'static str> {
    let [input] = preload.state_inputs.as_slice() else {
        return Err("thermal prestress prefix requires exactly one thermal state input");
    };
    if input.required_kind != StateKind::Thermal
        || input.use_as != StateUse::Prestress
        || !matches!(&input.source, StateSource::Upstream { producer_step, .. } if *producer_step == thermal.step_id)
        || sequence.transitions.iter().any(|transition| {
            transition.producer_step == thermal.step_id
                && transition.consumer_step != preload.step_id
        })
        || sequence.dependencies.iter().any(|dependency| {
            dependency.predecessor == thermal.step_id && dependency.successor != preload.step_id
        })
        || !sequence.branches.is_empty()
    {
        return Err("thermal producer must feed the exact thermomechanical prestress preload");
    }
    Ok(())
}
