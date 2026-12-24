use runmat_analysis_core::{
    AnalysisProcedure, CoupledPhysicsFamily, PhysicsFamily, ProcedureStep, SolutionSpace,
};
use runmat_analysis_fea::AnalysisRunIdentity;

use super::contracts::AnalysisExecutionStep;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum AnalysisOperation {
    LinearStatic,
    StructuralFrequency,
    StructuralResponseSpectrum,
    StructuralRandomResponse,
    Modal,
    Buckling,
    Acoustic,
    Transient,
    Thermal,
    Nonlinear,
    Electromagnetic,
    Cfd,
    Cht,
    Fsi,
    LineParameters,
    Impact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AnalysisOperationDescriptor {
    name: &'static str,
    version: &'static str,
    invalid_model_error_code: &'static str,
    cancelled_error_code: &'static str,
    assembly_error_code: &'static str,
    formulation_admission_error_code: &'static str,
}

impl AnalysisOperation {
    #[cfg(test)]
    const ALL: [Self; 16] = [
        Self::LinearStatic,
        Self::StructuralFrequency,
        Self::StructuralResponseSpectrum,
        Self::StructuralRandomResponse,
        Self::Modal,
        Self::Buckling,
        Self::Acoustic,
        Self::Transient,
        Self::Thermal,
        Self::Nonlinear,
        Self::Electromagnetic,
        Self::Cfd,
        Self::Cht,
        Self::Fsi,
        Self::LineParameters,
        Self::Impact,
    ];

    const fn descriptor(self) -> AnalysisOperationDescriptor {
        match self {
            Self::LinearStatic => AnalysisOperationDescriptor {
                name: "fea.run_linear_static",
                version: "fea.run_linear_static/v1",
                invalid_model_error_code: "RM.FEA.RUN_LINEAR_STATIC.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_LINEAR_STATIC.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_LINEAR_STATIC.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_LINEAR_STATIC.FORMULATION_NOT_ADMITTED",
            },
            Self::StructuralFrequency => AnalysisOperationDescriptor {
                name: "fea.run_structural_frequency",
                version: "fea.run_structural_frequency/v1",
                invalid_model_error_code: "RM.FEA.RUN_STRUCTURAL_FREQUENCY.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_STRUCTURAL_FREQUENCY.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_STRUCTURAL_FREQUENCY.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_STRUCTURAL_FREQUENCY.FORMULATION_NOT_ADMITTED",
            },
            Self::StructuralResponseSpectrum => AnalysisOperationDescriptor {
                name: "fea.run_structural_response_spectrum",
                version: "fea.run_structural_response_spectrum/v1",
                invalid_model_error_code:
                    "RM.FEA.RUN_STRUCTURAL_RESPONSE_SPECTRUM.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_STRUCTURAL_RESPONSE_SPECTRUM.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_STRUCTURAL_RESPONSE_SPECTRUM.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_STRUCTURAL_RESPONSE_SPECTRUM.FORMULATION_NOT_ADMITTED",
            },
            Self::StructuralRandomResponse => AnalysisOperationDescriptor {
                name: "fea.run_structural_random_response",
                version: "fea.run_structural_random_response/v1",
                invalid_model_error_code:
                    "RM.FEA.RUN_STRUCTURAL_RANDOM_RESPONSE.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_STRUCTURAL_RANDOM_RESPONSE.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_STRUCTURAL_RANDOM_RESPONSE.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_STRUCTURAL_RANDOM_RESPONSE.FORMULATION_NOT_ADMITTED",
            },
            Self::Modal => AnalysisOperationDescriptor {
                name: "fea.run_modal",
                version: "fea.run_modal/v1",
                invalid_model_error_code: "RM.FEA.RUN_MODAL.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_MODAL.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_MODAL.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_MODAL.FORMULATION_NOT_ADMITTED",
            },
            Self::Buckling => AnalysisOperationDescriptor {
                name: "fea.run_buckling",
                version: "fea.run_buckling/v1",
                invalid_model_error_code: "RM.FEA.RUN_BUCKLING.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_BUCKLING.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_BUCKLING.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_BUCKLING.FORMULATION_NOT_ADMITTED",
            },
            Self::Acoustic => AnalysisOperationDescriptor {
                name: "fea.run_acoustic",
                version: "fea.run_acoustic/v1",
                invalid_model_error_code: "RM.FEA.RUN_ACOUSTIC.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_ACOUSTIC.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_ACOUSTIC.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_ACOUSTIC.FORMULATION_NOT_ADMITTED",
            },
            Self::Transient => AnalysisOperationDescriptor {
                name: "fea.run_transient",
                version: "fea.run_transient/v1",
                invalid_model_error_code: "RM.FEA.RUN_TRANSIENT.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_TRANSIENT.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_TRANSIENT.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_TRANSIENT.FORMULATION_NOT_ADMITTED",
            },
            Self::Thermal => AnalysisOperationDescriptor {
                name: "fea.run_thermal",
                version: "fea.run_thermal/v1",
                invalid_model_error_code: "RM.FEA.RUN_THERMAL.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_THERMAL.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_THERMAL.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_THERMAL.FORMULATION_NOT_ADMITTED",
            },
            Self::Nonlinear => AnalysisOperationDescriptor {
                name: "fea.run_nonlinear",
                version: "fea.run_nonlinear/v1",
                invalid_model_error_code: "RM.FEA.RUN_NONLINEAR.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_NONLINEAR.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_NONLINEAR.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_NONLINEAR.FORMULATION_NOT_ADMITTED",
            },
            Self::Electromagnetic => AnalysisOperationDescriptor {
                name: "fea.run_electromagnetic",
                version: "fea.run_electromagnetic/v1",
                invalid_model_error_code: "RM.FEA.RUN_ELECTROMAGNETIC.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_ELECTROMAGNETIC.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_ELECTROMAGNETIC.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_ELECTROMAGNETIC.FORMULATION_NOT_ADMITTED",
            },
            Self::Cfd => AnalysisOperationDescriptor {
                name: "fea.run_cfd",
                version: "fea.run_cfd/v1",
                invalid_model_error_code: "RM.FEA.RUN_CFD.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_CFD.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_CFD.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_CFD.FORMULATION_NOT_ADMITTED",
            },
            Self::Cht => AnalysisOperationDescriptor {
                name: "fea.run_cht",
                version: "fea.run_cht/v1",
                invalid_model_error_code: "RM.FEA.RUN_CHT.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_CHT.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_CHT.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_CHT.FORMULATION_NOT_ADMITTED",
            },
            Self::Fsi => AnalysisOperationDescriptor {
                name: "fea.run_fsi",
                version: "fea.run_fsi/v1",
                invalid_model_error_code: "RM.FEA.RUN_FSI.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_FSI.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_FSI.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_FSI.FORMULATION_NOT_ADMITTED",
            },
            Self::LineParameters => AnalysisOperationDescriptor {
                name: "fea.run_line_parameters",
                version: "fea.run_line_parameters/v1",
                invalid_model_error_code: "RM.FEA.RUN_LINE_PARAMETERS.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_LINE_PARAMETERS.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_LINE_PARAMETERS.ASSEMBLY_FAILED",
                formulation_admission_error_code:
                    "RM.FEA.RUN_LINE_PARAMETERS.FORMULATION_NOT_ADMITTED",
            },
            Self::Impact => AnalysisOperationDescriptor {
                name: "fea.run_impact",
                version: "fea.run_impact/v1",
                invalid_model_error_code: "RM.FEA.RUN_IMPACT.SOLVER_MODEL_INVALID",
                cancelled_error_code: "RM.FEA.RUN_IMPACT.CANCELLED",
                assembly_error_code: "RM.FEA.RUN_IMPACT.ASSEMBLY_FAILED",
                formulation_admission_error_code: "RM.FEA.RUN_IMPACT.FORMULATION_NOT_ADMITTED",
            },
        }
    }

    pub(super) const fn name(self) -> &'static str {
        self.descriptor().name
    }

    pub(super) const fn version(self) -> &'static str {
        self.descriptor().version
    }

    pub(super) const fn invalid_model_error_code(self) -> &'static str {
        self.descriptor().invalid_model_error_code
    }

    pub(super) const fn cancelled_error_code(self) -> &'static str {
        self.descriptor().cancelled_error_code
    }

    pub(super) const fn assembly_error_code(self) -> &'static str {
        self.descriptor().assembly_error_code
    }

    pub(super) const fn formulation_admission_error_code(self) -> &'static str {
        self.descriptor().formulation_admission_error_code
    }
}

pub(super) fn execution_operation(
    execution: &AnalysisExecutionStep,
    procedure_step: &ProcedureStep,
) -> Option<AnalysisOperation> {
    if !execution.solver_options.supports(procedure_step) {
        return None;
    }
    run_operation_for_procedure(
        procedure_step.family,
        procedure_step.procedure,
        procedure_step.solution_space,
    )
}

pub(super) fn run_operation_for_identity(
    identity: &AnalysisRunIdentity,
) -> Option<AnalysisOperation> {
    run_operation_for_procedure(
        identity.family(),
        identity.procedure(),
        identity.solution_space(),
    )
}

fn run_operation_for_procedure(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    solution_space: SolutionSpace,
) -> Option<AnalysisOperation> {
    use AnalysisProcedure::{
        EigenvalueBuckling, HarmonicResponse, ModalExtraction, ModalResponseSpectrum, Nonlinear,
        PrestressedHarmonicResponse, PrestressedModalExtraction, RandomResponse, Static,
        TransientResponse,
    };
    use PhysicsFamily::{Acoustic, Coupled, Electromagnetic, Fluid, Structural, Thermal};

    match (family, procedure, solution_space) {
        (Structural, Static, SolutionSpace::Direct)
        | (Coupled(CoupledPhysicsFamily::Thermomechanical), Static, SolutionSpace::Direct) => {
            Some(AnalysisOperation::LinearStatic)
        }
        (Structural, ModalExtraction | PrestressedModalExtraction, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Modal)
        }
        (Structural, ModalResponseSpectrum, SolutionSpace::ModalReduced) => {
            Some(AnalysisOperation::StructuralResponseSpectrum)
        }
        (Structural, RandomResponse, SolutionSpace::ModalReduced) => {
            Some(AnalysisOperation::StructuralRandomResponse)
        }
        (Structural, EigenvalueBuckling, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Buckling)
        }
        (
            Structural,
            HarmonicResponse | PrestressedHarmonicResponse,
            SolutionSpace::Direct | SolutionSpace::ModalReduced,
        ) => Some(AnalysisOperation::StructuralFrequency),
        (
            Acoustic,
            HarmonicResponse | ModalExtraction | TransientResponse,
            SolutionSpace::Direct,
        ) => Some(AnalysisOperation::Acoustic),
        (Thermal, Static | TransientResponse, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Thermal)
        }
        (Structural, TransientResponse, SolutionSpace::Direct | SolutionSpace::ModalReduced) => {
            Some(AnalysisOperation::Transient)
        }
        (Fluid, Static | TransientResponse, SolutionSpace::Direct) => Some(AnalysisOperation::Cfd),
        (
            Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer),
            Static | TransientResponse,
            SolutionSpace::Direct,
        ) => Some(AnalysisOperation::Cht),
        (
            Coupled(CoupledPhysicsFamily::FluidStructureInteraction),
            Static | TransientResponse,
            SolutionSpace::Direct,
        ) => Some(AnalysisOperation::Fsi),
        (Structural, Nonlinear, SolutionSpace::Direct)
        | (Coupled(CoupledPhysicsFamily::Thermomechanical), Nonlinear, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Nonlinear)
        }
        (Electromagnetic, Static | HarmonicResponse, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Electromagnetic)
        }
        (Electromagnetic, AnalysisProcedure::LineParameters, SolutionSpace::Direct) => {
            Some(AnalysisOperation::LineParameters)
        }
        (Structural, AnalysisProcedure::Impact, SolutionSpace::Direct) => {
            Some(AnalysisOperation::Impact)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
