use crate::assembly::{
    elements::solid::response::{response_from_strain, SolidResponseError},
    RecoveryMaterialError, SolidRecoveryElementSummary,
};

use super::{StructuralFieldRecoveryError, COMPONENT_COUNT};

pub(super) fn recover_element_stress(
    element: &SolidRecoveryElementSummary,
    point: usize,
    strain: [f64; COMPONENT_COUNT],
    eigenstrain: f64,
) -> Result<[f64; COMPONENT_COUNT], StructuralFieldRecoveryError> {
    let material = element
        .material_at_recovery_point(point)
        .map_err(|error| match error {
            RecoveryMaterialError::Accounting(error) => {
                StructuralFieldRecoveryError::Accounting(error)
            }
            RecoveryMaterialError::Property(_) => {
                response_error(element, SolidResponseError::InvalidMaterial)
            }
        })?;
    response_from_strain(material, strain, eigenstrain)
        .map(|response| response.stress)
        .map_err(|error| response_error(element, error))
}

pub(super) fn response_error(
    element: &SolidRecoveryElementSummary,
    error: SolidResponseError,
) -> StructuralFieldRecoveryError {
    match error {
        SolidResponseError::Accounting(error) => StructuralFieldRecoveryError::Accounting(error),
        SolidResponseError::InvalidMaterial => StructuralFieldRecoveryError::InvalidMaterial {
            element_id: element.element_id.clone(),
        },
        SolidResponseError::InvalidInput => StructuralFieldRecoveryError::NonFiniteResult {
            element_id: element.element_id.clone(),
        },
    }
}

pub(super) fn thermal_eigenstrain_at(element: &SolidRecoveryElementSummary, point: usize) -> f64 {
    element.solved_thermal_quadrature.as_ref().map_or_else(
        || element.thermal_eigenstrain.unwrap_or(0.0),
        |field| field.eigenstrain[point],
    )
}
