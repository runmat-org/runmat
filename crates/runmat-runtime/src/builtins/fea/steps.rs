use super::*;
use runmat_analysis_core::CoupledPhysicsFamily;

fn step_to_object(
    builtin: &'static str,
    class_name: &'static str,
    step: ProcedureStep,
) -> BuiltinResult<Value> {
    if step.step_id.0.is_empty() {
        return Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "procedure-step id must not be empty",
        ));
    }
    serializable_to_object(builtin, &ERROR_INTERNAL, class_name, &step)
}

pub(super) fn require_step_class(
    builtin: &'static str,
    class_name: &'static str,
    step: &ProcedureStep,
) -> BuiltinResult<()> {
    let expected = match (step.family, step.procedure, step.solution_space) {
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::Static
            | AnalysisProcedure::ModalExtraction
            | AnalysisProcedure::HarmonicResponse
            | AnalysisProcedure::TransientResponse
            | AnalysisProcedure::Nonlinear,
            SolutionSpace::Direct,
        ) => Some(FEA_STRUCTURAL_STEP_CLASS),
        (
            PhysicsFamily::Thermal,
            AnalysisProcedure::Static | AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_THERMAL_STEP_CLASS),
        (
            PhysicsFamily::Electromagnetic,
            AnalysisProcedure::HarmonicResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_ELECTROMAGNETIC_STEP_CLASS),
        (PhysicsFamily::Acoustic, AnalysisProcedure::HarmonicResponse, SolutionSpace::Direct) => {
            Some(FEA_ACOUSTIC_STEP_CLASS)
        }
        (
            PhysicsFamily::Fluid,
            AnalysisProcedure::Static | AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_FLUID_STEP_CLASS),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_THERMOMECHANICAL_STEP_CLASS),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal),
            AnalysisProcedure::TransientResponse | AnalysisProcedure::Nonlinear,
            SolutionSpace::Direct,
        ) => Some(FEA_ELECTROTHERMAL_STEP_CLASS),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer),
            AnalysisProcedure::Static | AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction),
            AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ) => Some(FEA_FLUID_STRUCTURE_STEP_CLASS),
        _ => None,
    };
    match expected {
        Some(expected) if expected == class_name => Ok(()),
        Some(expected) => Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            format!("procedure step belongs to `{expected}`, not `{class_name}`"),
        )),
        None => Err(builtin_error(
            builtin,
            &ERROR_INPUT,
            "procedure step does not describe a supported concrete FEA step",
        )),
    }
}

macro_rules! step_builtin {
    ($function:ident, $descriptor:ident, $name:literal, $class:expr, $build:expr) => {
        #[runtime_builtin(
                                                    name = $name,
                                                    binding_variant = "default",
                                                    builtin_path = "crate::builtins::fea::steps"
                                                )]
        pub async fn $function(id: Value) -> BuiltinResult<Value> {
            crate::builtins::fea::constraints::fixed_outputs(&runmat_builtins::$descriptor, $name)?;
            let id = scalar_string(&id, $name, &ERROR_INPUT)?;
            step_to_object($name, $class, ($build)(id))
        }
    };
}

step_builtin!(
    structural_static_builtin,
    FEA_STRUCTURAL_STEP_STATIC_STEP_DESCRIPTOR,
    "fea.StructuralStep.static",
    FEA_STRUCTURAL_STEP_CLASS,
    ProcedureStep::structural_static
);
step_builtin!(
    structural_modal_builtin,
    FEA_STRUCTURAL_STEP_MODAL_DESCRIPTOR,
    "fea.StructuralStep.modal",
    FEA_STRUCTURAL_STEP_CLASS,
    ProcedureStep::structural_modal
);
step_builtin!(
    structural_harmonic_builtin,
    FEA_STRUCTURAL_STEP_HARMONIC_DESCRIPTOR,
    "fea.StructuralStep.harmonic",
    FEA_STRUCTURAL_STEP_CLASS,
    ProcedureStep::structural_harmonic
);
step_builtin!(
    structural_transient_builtin,
    FEA_STRUCTURAL_STEP_TRANSIENT_DESCRIPTOR,
    "fea.StructuralStep.transient",
    FEA_STRUCTURAL_STEP_CLASS,
    ProcedureStep::structural_transient
);
step_builtin!(
    structural_nonlinear_builtin,
    FEA_STRUCTURAL_STEP_NONLINEAR_DESCRIPTOR,
    "fea.StructuralStep.nonlinear",
    FEA_STRUCTURAL_STEP_CLASS,
    ProcedureStep::structural_nonlinear
);
step_builtin!(
    thermal_steady_builtin,
    FEA_THERMAL_STEP_STEADY_DESCRIPTOR,
    "fea.ThermalStep.steady",
    FEA_THERMAL_STEP_CLASS,
    ProcedureStep::thermal_steady
);
step_builtin!(
    thermal_transient_builtin,
    FEA_THERMAL_STEP_TRANSIENT_DESCRIPTOR,
    "fea.ThermalStep.transient",
    FEA_THERMAL_STEP_CLASS,
    ProcedureStep::thermal_transient
);
step_builtin!(
    electromagnetic_harmonic_builtin,
    FEA_ELECTROMAGNETIC_STEP_HARMONIC_DESCRIPTOR,
    "fea.ElectromagneticStep.harmonic",
    FEA_ELECTROMAGNETIC_STEP_CLASS,
    ProcedureStep::electromagnetic_harmonic
);
step_builtin!(
    acoustic_harmonic_builtin,
    FEA_ACOUSTIC_STEP_HARMONIC_DESCRIPTOR,
    "fea.AcousticStep.harmonic",
    FEA_ACOUSTIC_STEP_CLASS,
    ProcedureStep::acoustic_harmonic
);
step_builtin!(
    fluid_steady_builtin,
    FEA_FLUID_STEP_STEADY_STATE_DESCRIPTOR,
    "fea.FluidStep.steadyState",
    FEA_FLUID_STEP_CLASS,
    ProcedureStep::fluid_static
);
step_builtin!(
    fluid_transient_builtin,
    FEA_FLUID_STEP_TRANSIENT_DESCRIPTOR,
    "fea.FluidStep.transient",
    FEA_FLUID_STEP_CLASS,
    ProcedureStep::fluid_transient
);

macro_rules! coupled_step_builtin {
    ($function:ident, $descriptor:ident, $name:literal, $class:expr, $family:expr, $procedure:expr) => {
        step_builtin!($function, $descriptor, $name, $class, |id| {
            ProcedureStep::coupled(id, $family, $procedure)
        });
    };
}

coupled_step_builtin!(
    thermomechanical_transient_builtin,
    FEA_THERMO_MECHANICAL_STEP_TRANSIENT_DESCRIPTOR,
    "fea.ThermoMechanicalStep.transient",
    FEA_THERMOMECHANICAL_STEP_CLASS,
    CoupledPhysicsFamily::Thermomechanical,
    AnalysisProcedure::TransientResponse
);
coupled_step_builtin!(
    electrothermal_transient_builtin,
    FEA_ELECTRO_THERMAL_STEP_TRANSIENT_DESCRIPTOR,
    "fea.ElectroThermalStep.transient",
    FEA_ELECTROTHERMAL_STEP_CLASS,
    CoupledPhysicsFamily::Electrothermal,
    AnalysisProcedure::TransientResponse
);
coupled_step_builtin!(
    electrothermal_nonlinear_builtin,
    FEA_ELECTRO_THERMAL_STEP_NONLINEAR_DESCRIPTOR,
    "fea.ElectroThermalStep.nonlinear",
    FEA_ELECTROTHERMAL_STEP_CLASS,
    CoupledPhysicsFamily::Electrothermal,
    AnalysisProcedure::Nonlinear
);
coupled_step_builtin!(
    conjugate_heat_transfer_steady_builtin,
    FEA_CONJUGATE_HEAT_TRANSFER_STEP_STEADY_STATE_DESCRIPTOR,
    "fea.ConjugateHeatTransferStep.steadyState",
    FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS,
    CoupledPhysicsFamily::ConjugateHeatTransfer,
    AnalysisProcedure::Static
);
coupled_step_builtin!(
    conjugate_heat_transfer_transient_builtin,
    FEA_CONJUGATE_HEAT_TRANSFER_STEP_TRANSIENT_DESCRIPTOR,
    "fea.ConjugateHeatTransferStep.transient",
    FEA_CONJUGATE_HEAT_TRANSFER_STEP_CLASS,
    CoupledPhysicsFamily::ConjugateHeatTransfer,
    AnalysisProcedure::TransientResponse
);
coupled_step_builtin!(
    fluid_structure_transient_builtin,
    FEA_FLUID_STRUCTURE_STEP_TRANSIENT_DESCRIPTOR,
    "fea.FluidStructureStep.transient",
    FEA_FLUID_STRUCTURE_STEP_CLASS,
    CoupledPhysicsFamily::FluidStructureInteraction,
    AnalysisProcedure::TransientResponse
);

#[cfg(test)]
mod tests;
