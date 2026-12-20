use std::collections::BTreeSet;

use super::*;

#[test]
fn operation_descriptors_have_complete_unique_boundary_identities_and_error_codes() {
    let mut names = BTreeSet::new();
    let mut versions = BTreeSet::new();
    let mut invalid_model_codes = BTreeSet::new();
    let mut cancelled_codes = BTreeSet::new();
    let mut assembly_codes = BTreeSet::new();
    let mut admission_codes = BTreeSet::new();

    for operation in AnalysisOperation::ALL {
        assert!(names.insert(operation.name()));
        assert!(versions.insert(operation.version()));
        assert_eq!(operation.version(), format!("{}/v1", operation.name()));
        let error_namespace = format!(
            "RM.FEA.{}.",
            operation
                .name()
                .strip_prefix("fea.")
                .expect("analysis operation namespace")
                .to_ascii_uppercase()
        );
        assert_eq!(
            operation.invalid_model_error_code(),
            format!("{error_namespace}SOLVER_MODEL_INVALID")
        );
        assert_eq!(
            operation.cancelled_error_code(),
            format!("{error_namespace}CANCELLED")
        );
        assert_eq!(
            operation.assembly_error_code(),
            format!("{error_namespace}ASSEMBLY_FAILED")
        );
        assert_eq!(
            operation.formulation_admission_error_code(),
            format!("{error_namespace}FORMULATION_NOT_ADMITTED")
        );
        assert!(invalid_model_codes.insert(operation.invalid_model_error_code()));
        assert!(cancelled_codes.insert(operation.cancelled_error_code()));
        assert!(assembly_codes.insert(operation.assembly_error_code()));
        assert!(admission_codes.insert(operation.formulation_admission_error_code()));
    }
}

#[test]
fn supported_canonical_procedure_tuples_select_typed_operations() {
    let direct = SolutionSpace::Direct;
    let cases = [
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::Static,
            AnalysisOperation::LinearStatic,
        ),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            AnalysisProcedure::Static,
            AnalysisOperation::LinearStatic,
        ),
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::ModalExtraction,
            AnalysisOperation::Modal,
        ),
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::PrestressedModalExtraction,
            AnalysisOperation::Modal,
        ),
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::HarmonicResponse,
            AnalysisOperation::StructuralFrequency,
        ),
        (
            PhysicsFamily::Acoustic,
            AnalysisProcedure::HarmonicResponse,
            AnalysisOperation::Acoustic,
        ),
        (
            PhysicsFamily::Thermal,
            AnalysisProcedure::TransientResponse,
            AnalysisOperation::Thermal,
        ),
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::TransientResponse,
            AnalysisOperation::Transient,
        ),
        (
            PhysicsFamily::Electromagnetic,
            AnalysisProcedure::HarmonicResponse,
            AnalysisOperation::Electromagnetic,
        ),
        (
            PhysicsFamily::Electromagnetic,
            AnalysisProcedure::Static,
            AnalysisOperation::Electromagnetic,
        ),
        (
            PhysicsFamily::Fluid,
            AnalysisProcedure::Static,
            AnalysisOperation::Cfd,
        ),
        (
            PhysicsFamily::Fluid,
            AnalysisProcedure::TransientResponse,
            AnalysisOperation::Cfd,
        ),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer),
            AnalysisProcedure::Static,
            AnalysisOperation::Cht,
        ),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::ConjugateHeatTransfer),
            AnalysisProcedure::TransientResponse,
            AnalysisOperation::Cht,
        ),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::FluidStructureInteraction),
            AnalysisProcedure::TransientResponse,
            AnalysisOperation::Fsi,
        ),
        (
            PhysicsFamily::Structural,
            AnalysisProcedure::Nonlinear,
            AnalysisOperation::Nonlinear,
        ),
        (
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            AnalysisProcedure::Nonlinear,
            AnalysisOperation::Nonlinear,
        ),
    ];
    for (family, procedure, operation) in cases {
        assert_eq!(
            run_operation_for_procedure(family, procedure, direct),
            Some(operation)
        );
    }
    assert_eq!(
        run_operation_for_procedure(
            PhysicsFamily::Structural,
            AnalysisProcedure::HarmonicResponse,
            SolutionSpace::ModalReduced,
        ),
        Some(AnalysisOperation::StructuralFrequency)
    );
}

#[test]
fn unsupported_procedure_tuples_have_no_operation_identity() {
    assert_eq!(
        run_operation_for_procedure(
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Thermomechanical),
            AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ),
        None
    );
    assert_eq!(
        run_operation_for_procedure(
            PhysicsFamily::Electromagnetic,
            AnalysisProcedure::ModalExtraction,
            SolutionSpace::Direct,
        ),
        None
    );
    assert_eq!(
        run_operation_for_procedure(
            PhysicsFamily::Coupled(CoupledPhysicsFamily::Electrothermal),
            AnalysisProcedure::TransientResponse,
            SolutionSpace::Direct,
        ),
        None
    );
    assert_eq!(
        run_operation_for_procedure(
            PhysicsFamily::Structural,
            AnalysisProcedure::Static,
            SolutionSpace::ModalReduced,
        ),
        None
    );
}
