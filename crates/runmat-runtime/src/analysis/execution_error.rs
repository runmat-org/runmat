use std::collections::BTreeMap;

use runmat_analysis_core::{AnalysisModel, AnalysisProcedure, PhysicsFamily};
use runmat_analysis_fea::planning::resource::{ResourcePlanningError, RESIDENT_MEMORY_RESOURCE};
use runmat_analysis_fea::{AnalysisRunIdentity, FeaRunError};

use crate::operations::{
    operation_error, OperationContext, OperationErrorEnvelope, OperationErrorSeverity,
    OperationErrorSpec, OperationErrorType,
};

use super::execution_dispatch::AnalysisOperation;
use super::formulation_admission::{admit_runtime_proxy, RuntimeProxyFormulation};

/// Strict accelerator placement (`accelerators = required`) could not run on the accelerator.
pub const ACCELERATOR_REQUIRED_ERROR_CODE: &str = "RM.FEA.ACCELERATOR_REQUIRED";

pub(super) fn map_fea_run_error(
    operation: AnalysisOperation,
    model: &AnalysisModel,
    context: &OperationContext,
    err: FeaRunError,
) -> OperationErrorEnvelope {
    let model_details = || {
        BTreeMap::from([
            ("analysis_model_id".to_string(), model.model_id.0.clone()),
            ("geometry_id".to_string(), model.geometry_id.clone()),
        ])
    };
    let cancelled = || {
        operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.cancelled_error_code(),
                error_type: OperationErrorType::Cancelled,
                retryable: false,
                severity: OperationErrorSeverity::Warning,
            },
            "FEA run cancelled by user",
            model_details(),
        )
    };
    match err {
        FeaRunError::Usage(cause) => super::fea_run_admission::FeaRunDenied::Accounting(cause)
            .into_operation_error(operation.name(), operation.version(), context),
        FeaRunError::Cancelled => cancelled(),
        FeaRunError::InvalidModel(message) | FeaRunError::Observation(message) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.invalid_model_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            message,
            model_details(),
        ),
        FeaRunError::FrequencyPlan(error) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.invalid_model_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            model_details(),
        ),
        FeaRunError::Resource(error) => {
            let mut details = model_details();
            if let ResourcePlanningError::AccuracyCeiling {
                resource: RESIDENT_MEMORY_RESOURCE,
                required,
                maximum,
            } = error
            {
                details.insert("required_bytes".to_string(), required.to_string());
                details.insert("maximum_bytes".to_string(), maximum.to_string());
            }
            let error_type = match error {
                ResourcePlanningError::Cancelled => return cancelled(),
                ResourcePlanningError::Accounting(cause) => {
                    return super::fea_run_admission::FeaRunDenied::Accounting(cause)
                        .into_operation_error(operation.name(), operation.version(), context);
                }
                ResourcePlanningError::CanonicalWireCapacity { .. }
                | ResourcePlanningError::MemoryBudget { .. }
                | ResourcePlanningError::AccuracyCeiling { .. }
                | ResourcePlanningError::StaticSolveCeiling { .. }
                | ResourcePlanningError::ThermalSolveCeiling { .. }
                | ResourcePlanningError::ModalSolveCeiling { .. }
                | ResourcePlanningError::ModalSubspaceCapacity { .. }
                | ResourcePlanningError::Inventory(_)
                | ResourcePlanningError::Capability(_)
                | ResourcePlanningError::Accelerator { .. } => OperationErrorType::Capacity,
                ResourcePlanningError::Invalid(_)
                | ResourcePlanningError::Overflow(_)
                | ResourcePlanningError::Identity
                | ResourcePlanningError::Encoding(_) => OperationErrorType::Contract,
            };
            operation_error(
                operation.name(),
                operation.version(),
                context,
                OperationErrorSpec {
                    error_code: "RM.FEA.RESOURCE_PLANNING_FAILED",
                    error_type,
                    retryable: false,
                    severity: OperationErrorSeverity::Error,
                },
                error.to_string(),
                details,
            )
        }
        FeaRunError::AcceleratorRequired(error) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: ACCELERATOR_REQUIRED_ERROR_CODE,
                error_type: OperationErrorType::Backend,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            model_details(),
        ),
        FeaRunError::MissingElectromagneticSource { frequency_hz } => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.invalid_model_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            format!("no nonzero electromagnetic source at {frequency_hz} Hz"),
            model_details(),
        ),
        FeaRunError::Assembly(message) | FeaRunError::Solve(message) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.assembly_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            message,
            model_details(),
        ),
        // The message says how many modes are missing, or how many the study can give.
        FeaRunError::MissingModes(_) | FeaRunError::InaccurateModes(_) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.assembly_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            err.to_string(),
            model_details(),
        ),
        FeaRunError::FormulationAdmission(error) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.formulation_admission_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            model_details(),
        ),
        FeaRunError::FormulationAvailability(error) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.formulation_admission_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            model_details(),
        ),
        FeaRunError::SolverFormulationCompatibility(error) => operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.formulation_admission_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            model_details(),
        ),
    }
}

pub(super) fn admit_runtime_proxy_for_operation(
    family: PhysicsFamily,
    procedure: AnalysisProcedure,
    branch: RuntimeProxyFormulation,
    operation: AnalysisOperation,
    model: &AnalysisModel,
    context: &OperationContext,
) -> Result<AnalysisRunIdentity, OperationErrorEnvelope> {
    admit_runtime_proxy(family, procedure, branch).map_err(|error| {
        operation_error(
            operation.name(),
            operation.version(),
            context,
            OperationErrorSpec {
                error_code: operation.formulation_admission_error_code(),
                error_type: OperationErrorType::Validation,
                retryable: false,
                severity: OperationErrorSeverity::Error,
            },
            error.to_string(),
            BTreeMap::from([
                ("analysis_model_id".to_string(), model.model_id.0.clone()),
                ("geometry_id".to_string(), model.geometry_id.clone()),
            ]),
        )
    })
}

#[cfg(test)]
mod tests;
